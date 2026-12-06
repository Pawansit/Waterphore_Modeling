"""Alignment-aware structural ensemble and binding-site water extraction.

Implements the open-source equivalent of the structural preprocessing described
in Kumar & Mohanty (2022): C-alpha alignment to 5R8T, transfer to the reference
coordinate frame, binding-site water extraction, surface-distance/H-bond filters,
and structure-level water-site occupancy analysis.
"""
from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from collections import Counter, defaultdict
import csv
import json
import warnings

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
import os

from Bio.PDB import MMCIFParser, PDBParser, PDBIO, Superimposer, ShrakeRupley
from Bio.PDB.Polypeptide import is_aa

# Ligand chemistry (bond orders) for fragment annotation comes from the PDB
# Chemical Component Dictionary.  This is the only remaining RCSB touch-point
# (structures themselves come from ISDA).  Set WATERPHORE_CCD_URL to another
# mirror, or to an empty string to disable and always use the RDKit fallback.
CCD_URL_TEMPLATE = os.environ.get("WATERPHORE_CCD_URL",
                                  "https://files.rcsb.org/ligands/view/{comp_id}.cif")
_CCD_FAILED: set = set()   # component ids that could not be fetched this process


@dataclass
class WaterObservation:
    pdb_id: str
    residue_id: str
    xyz: np.ndarray
    hb_partner: str = ""
    surface_distance: float = float("nan")


def _is_mmcif_text(text: str) -> bool:
    return text.lstrip().startswith("data_")


def parse_structure_text(text: str, structure_id: str = "structure"):
    """Parse mmCIF (as served by ISDA) or PDB text into a Bio.PDB Structure.

    The format is detected from the content.  Raises ValueError on bad input.
    """
    if not text:
        raise ValueError(f"{structure_id}: empty structure text")
    if _is_mmcif_text(text):
        if "_atom_site." not in text:
            raise ValueError(f"{structure_id}: no _atom_site records found in mmCIF")
        try:
            return MMCIFParser(QUIET=True).get_structure(structure_id, StringIO(text))
        except Exception as exc:
            raise ValueError(f"Could not parse mmCIF {structure_id}: {exc}") from exc
    if not any(line.startswith(("ATOM  ", "HETATM")) for line in text.splitlines()):
        raise ValueError(f"{structure_id}: no ATOM/HETATM records found")
    try:
        return PDBParser(QUIET=True).get_structure(structure_id, StringIO(text))
    except Exception as exc:
        raise ValueError(f"Could not parse PDB {structure_id}: {exc}") from exc


# Backward-compatible name used by earlier scripts.
parse_pdb_text = parse_structure_text


def _choose_protein_chain(model, preferred=None, min_ca=20):
    chains = []
    for chain in model:
        cas = {res.id[1]: res["CA"] for res in chain if is_aa(res, standard=False) and "CA" in res}
        if len(cas) >= min_ca:
            chains.append((chain, cas))
    if not chains:
        raise ValueError(f"No protein chain with at least {min_ca} C-alpha atoms")
    if preferred:
        for chain, cas in chains:
            if chain.id == preferred:
                return chain, cas
    return max(chains, key=lambda item: len(item[1]))


def _ca_pairs(reference_model, moving_model, reference_chain=None, moving_chain=None, min_pairs=20):
    ref_chain, ref_ca = _choose_protein_chain(reference_model, reference_chain, min_pairs)
    mov_chain, mov_ca = _choose_protein_chain(moving_model, moving_chain, min_pairs)
    common = sorted(set(ref_ca).intersection(mov_ca))
    if len(common) < min_pairs:
        raise ValueError(f"Insufficient matching C-alpha atoms ({len(common)}); check chain/residue numbering")
    fixed = [ref_ca[n] for n in common]
    moving = [mov_ca[n] for n in common]
    return fixed, moving, ref_chain.id, mov_chain.id, len(common)


def align_structure_to_reference(moving_structure, reference_structure,
                                 reference_chain=None, moving_chain=None, min_pairs=20):
    """Superimpose moving structure onto reference using matched C-alpha atoms.

    Bio.PDB Superimposer applies a rigid-body transform to every atom in the
    moving structure, including water and ligand atoms, not just the fitted CAs.
    Returns alignment metadata (including fitted C-alpha RMSD).
    """
    ref_model = next(reference_structure.get_models())
    mov_model = next(moving_structure.get_models())
    fixed, moving, ref_id, mov_id, n_atoms = _ca_pairs(
        ref_model, mov_model, reference_chain, moving_chain, min_pairs
    )
    sup = Superimposer()
    sup.set_atoms(fixed, moving)
    sup.apply(list(moving_structure.get_atoms()))
    return {
        "reference_chain": ref_id,
        "moving_chain": mov_id,
        "n_ca_pairs": n_atoms,
        "ca_rmsd_angstrom": float(sup.rms),
        "rotation": np.asarray(sup.rotran[0]).tolist(),
        "translation": np.asarray(sup.rotran[1]).tolist(),
    }


def _binding_site_center(reference_structure, reference_chain=None):
    """Estimate site center from catalytic dyad C-alpha atoms in reference frame.

    The paper describes a binding-site center; its exact coordinate is not
    specified in the article text. This transparent default uses the HIS41 and
    CYS145 C-alpha atoms, and records the method in the output manifest. A user
    may pass an explicit center to extract_ensemble_waters instead.
    """
    model = next(reference_structure.get_models())
    chain, _ = _choose_protein_chain(model, reference_chain)
    points = []
    for res in chain:
        if res.id[0] == " " and res.resname in {"HIS", "CYS"} and res.id[1] in {41, 145} and "CA" in res:
            points.append(res["CA"].coord.astype(float))
    if len(points) < 2:
        raise ValueError("Could not find HIS41 and CYS145 C-alpha atoms; provide binding_site_center")
    return np.mean(points, axis=0)


def _surface_residues(model, probe_radius=1.4, sasa_threshold=10.0):
    """Return residue keys considered solvent-accessible by Shrake-Rupley SASA."""
    # Calculate per-residue SASA on a temporary copy is not necessary; this mutates
    # only Bio.PDB's sasa attributes on the parsed model.
    sr = ShrakeRupley(probe_radius=probe_radius, n_points=100)
    sr.compute(model, level="R")
    surface = set()
    for chain in model:
        for residue in chain:
            if is_aa(residue, standard=False) and float(getattr(residue, "sasa", 0.0)) >= sasa_threshold:
                surface.add((chain.id, residue.id))
    return surface


def _heavy_atoms(model, exclude_water=True):
    atoms = []
    for atom in model.get_atoms():
        if atom.element.upper() in {"H", "D"}:
            continue
        residue = atom.get_parent()
        if exclude_water and residue.resname in {"HOH", "WAT", "DOD"}:
            continue
        atoms.append(atom)
    return atoms


# Approximate Bondi van der Waals radii (Å), used to report oxygen-to-atomic
# surface clearance. This is an atom-surface approximation, not a triangulated
# molecular surface; the distinction is recorded in metadata and column names.
_VDW_RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80,
              "F": 1.47, "CL": 1.75, "BR": 1.85, "I": 1.98}


def _protein_atom_roles(atom):
    """Conservative residue/atom-name donor and acceptor typing for proteins.

    This is a transparent PDB-name heuristic, not a replacement for protonation-
    aware tools such as Reduce/PROPKA or a validated hydrogen-bond engine.
    """
    res = atom.get_parent()
    name = atom.name.strip().upper()
    resname = res.resname.upper()
    element = (atom.element or "").upper()
    donor = acceptor = False
    if element == "N":
        # Most backbone amide nitrogens donate; proline's backbone N does not.
        if name == "N": donor = resname != "PRO"
        donor_names = {
            "ARG": {"NE", "NH1", "NH2"}, "ASN": {"ND2"},
            "GLN": {"NE2"}, "LYS": {"NZ"}, "TRP": {"NE1"},
            "HIS": {"ND1", "NE2"},
        }
        if name in donor_names.get(resname, set()): donor = True
        acceptor_names = {"HIS": {"ND1", "NE2"}}
        if name in acceptor_names.get(resname, set()): acceptor = True
    elif element == "O":
        # Carbonyl/ carboxylate and common hydroxyl/ether oxygens can accept;
        # hydroxyl oxygens also donate. Backbone O is an acceptor.
        acceptor = True
        if name in {"OG", "OG1", "OH"} or (resname == "TYR" and name == "OH"):
            donor = True
    elif element == "S":
        if resname == "CYS" and name == "SG":
            donor = True
            # Thiolate/protonation state is uncertain from many PDB files.
            acceptor = True
    return donor, acceptor


def _angle_degrees(a, vertex, c):
    """Return angle A-vertex-C in degrees, or NaN for degenerate coordinates."""
    v1 = np.asarray(a, dtype=float) - np.asarray(vertex, dtype=float)
    v2 = np.asarray(c, dtype=float) - np.asarray(vertex, dtype=float)
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denom == 0:
        return float("nan")
    cosine = np.clip(np.dot(v1, v2) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def _explicit_hydrogens(parent_atom):
    """Find explicit H/D atoms bonded by proximity to an atom (PDB lacks bonds)."""
    residue = parent_atom.get_parent()
    result = []
    for atom in residue.get_atoms():
        if (atom.element or "").upper() not in {"H", "D"}:
            continue
        # A conservative covalent-distance window; only used to identify likely
        # attached hydrogens when explicit hydrogen coordinates are present.
        if np.linalg.norm(atom.coord - parent_atom.coord) <= 1.25:
            result.append(atom)
    return result


def _water_hbond_evidence(water_atom, protein_atoms, min_dist=2.4, max_dist=3.5,
                          min_angle=120.0):
    """Return chemically typed candidate H-bonds and evidence quality.

    Donor/acceptor roles are inferred from residue/atom names. If explicit
    hydrogens are present, the D-H···A angle is checked (>= min_angle). When
    hydrogens are absent, a complementary-role distance-only candidate is kept
    but explicitly marked as lower-confidence; no angle is fabricated.
    """
    rows = []
    water_res = water_atom.get_parent()
    water_h = _explicit_hydrogens(water_atom)
    for atom in protein_atoms:
        element = (atom.element or "").upper()
        if element not in {"N", "O", "S"}:
            continue
        distance = float(np.linalg.norm(water_atom.coord - atom.coord))
        if not min_dist <= distance <= max_dist:
            continue
        donor, acceptor = _protein_atom_roles(atom)
        roles = []
        if donor: roles.append(("protein_donor_to_water", atom, water_atom, _explicit_hydrogens(atom)))
        if acceptor: roles.append(("water_donor_to_protein", water_atom, atom, water_h))
        for direction, donor_atom, acceptor_atom, donor_hydrogens in roles:
            chain = atom.get_parent().get_parent()
            residue = atom.get_parent()
            partner = f"{chain.id}:{residue.resname}{residue.id[1]}:{atom.name.strip()}"
            if donor_hydrogens:
                angles = [_angle_degrees(acceptor_atom.coord, h.coord, donor_atom.coord)
                          for h in donor_hydrogens]
                # Angle convention is D-H-A; angle at H between H->D and H->A.
                valid_angles = [a for a in angles if np.isfinite(a)]
                best_angle = max(valid_angles) if valid_angles else float("nan")
                if not np.isfinite(best_angle) or best_angle < min_angle:
                    continue
                quality = "explicit_hydrogen_angle_checked"
            else:
                best_angle = float("nan")
                quality = "distance_only_no_explicit_hydrogen"
            rows.append({"partner": partner, "distance": distance,
                         "direction": direction, "angle_degrees": best_angle,
                         "evidence": quality})
    rows.sort(key=lambda r: (r["distance"], r["partner"]))
    return rows


def _surface_clearance(water_atom, surface_atoms):
    """Minimum water-O to approximate atomic van-der-Waals surface clearance."""
    best = float("inf")
    for atom in surface_atoms:
        element = (atom.element or "").upper()
        radius = _VDW_RADII.get(element, 1.70)
        d = float(np.linalg.norm(water_atom.coord - atom.coord))
        best = min(best, d - radius)
    return best if np.isfinite(best) else float("nan")


WATER_RESNAMES = frozenset({"HOH", "WAT", "DOD"})
WATER_OXYGEN_NAMES = frozenset({"O", "OW"})


def rmsd(a, b) -> float:
    """Root-mean-square deviation between two equally long, matched coordinate sets.

    ``a`` and ``b`` are sequences of ``Bio.PDB`` atoms (their ``.coord`` is used) or ``(n, 3)`` array-likes.
    No superposition is done: use it before/after :func:`align_structure_to_reference` to see its effect.
    """
    def coords(x):
        return np.array([getattr(item, "coord", item) for item in x], dtype=float).reshape(-1, 3)
    ca, cb = coords(a), coords(b)
    if len(ca) != len(cb):
        raise ValueError(f"rmsd needs matched sets of equal length (got {len(ca)} and {len(cb)})")
    if len(ca) == 0:
        raise ValueError("rmsd of empty coordinate sets")
    return float(np.sqrt(np.mean(np.sum((ca - cb) ** 2, axis=1))))


def residue_key(res) -> str:
    """Identifier ``"<chain>:<number>[:<insertion code>]"`` for a residue, as used in the water reports."""
    return f"{str(res.get_parent().id).strip()}:{res.id[1]}:{res.id[2].strip()}".strip(":")


def water_oxygens(model) -> list:
    """Water oxygen atoms (HOH/WAT/DOD residues, atom O or OW) of a model."""
    return [a for a in model.get_atoms()
            if a.get_parent().resname in WATER_RESNAMES and a.name.strip() in WATER_OXYGEN_NAMES]


def _protein_and_surface_atoms(model):
    """(protein heavy atoms, atoms of surface residues) of a model; surface = residue SASA >= 10 Å^2."""
    surface = _surface_residues(model)
    protein_atoms = [a for a in _heavy_atoms(model) if is_aa(a.get_parent(), standard=False)]
    surface_atoms = [a for a in protein_atoms if (a.get_parent().get_parent().id, a.get_parent().id) in surface]
    return protein_atoms, surface_atoms


def evaluate_site_waters(model, center, radius_angstrom: float = 8.0, min_surface_distance: float = 1.5,
                         hbond_max_distance: float = 3.5, protein_atoms=None, surface_atoms=None,
                         all_waters: bool = False):
    """Apply the binding-site water filters to every water of one (already aligned) model.

    This is the per-structure measurement that :func:`extract_ensemble_waters` performs, returned as a
    DataFrame so it can be inspected. For each water oxygen (by default only those within ``radius_angstrom``
    of ``center``) it reports the distance to the site centre, the surface clearance (``_surface_clearance``),
    the best hydrogen-bond partner (``_water_hbond_evidence``) and whether each filter passes.

    Parameters
    ----------
    model : ``Bio.PDB`` model, already superimposed on the reference when ``center`` is in the reference frame.
    protein_atoms, surface_atoms : optional precomputed atom lists; computed from ``model`` when omitted.
    all_waters : also return waters outside the site radius (``in_site`` is False for them).

    Columns: residue_id, center_distance, in_site, surface_clearance, surface_ok, n_hbond_candidates,
    best_partner, best_distance, evidence, hbond_ok, accepted.
    """
    import pandas as pd
    center = np.asarray(center, dtype=float)
    if protein_atoms is None or surface_atoms is None:
        protein_atoms, surface_atoms = _protein_and_surface_atoms(model)
    rows = []
    for atom in water_oxygens(model):
        center_distance = float(np.linalg.norm(atom.coord - center))
        in_site = center_distance <= radius_angstrom
        if not in_site and not all_waters:
            continue
        clearance = _surface_clearance(atom, surface_atoms)
        hbonds = _water_hbond_evidence(atom, protein_atoms, max_dist=hbond_max_distance)
        surface_ok = (not np.isfinite(clearance)) or clearance >= min_surface_distance
        best = hbonds[0] if hbonds else {}
        rows.append({
            "residue_id": residue_key(atom.get_parent()), "center_distance": center_distance, "in_site": in_site,
            "surface_clearance": clearance, "surface_ok": bool(surface_ok),
            "n_hbond_candidates": len(hbonds), "best_partner": best.get("partner", ""),
            "best_distance": best.get("distance", float("nan")), "evidence": best.get("evidence", ""),
            "hbond_ok": bool(hbonds), "accepted": bool(in_site and surface_ok and hbonds),
        })
    columns = ["residue_id", "center_distance", "in_site", "surface_clearance", "surface_ok", "n_hbond_candidates",
               "best_partner", "best_distance", "evidence", "hbond_ok", "accepted"]
    return pd.DataFrame(rows, columns=columns)


def extract_ensemble_waters(pdb_texts: dict[str, str], reference_pdb: str = "5R8T",
                            structure_ids=None, output_dir=None,
                            binding_site_center=None, radius_angstrom=8.0,
                            min_surface_distance=1.5, hbond_max_distance=3.5,
                            reference_chain=None, min_ca_pairs=20):
    """Align structures and extract filtered waters in the reference frame.

    Returns (observations, alignment_rows, center). Only successfully parsed and
    aligned structures contribute. The reference structure itself must exist.
    `structure_ids` should contain apo and fragment-bound structures only, not
    inhibitor-bound structures used for independent validation.
    """
    if reference_pdb not in pdb_texts:
        raise ValueError(f"Reference structure {reference_pdb} is missing")
    reference = parse_structure_text(pdb_texts[reference_pdb], reference_pdb)
    center = np.asarray(binding_site_center, dtype=float) if binding_site_center is not None else _binding_site_center(reference, reference_chain)
    ids = list(structure_ids) if structure_ids is not None else [x for x in pdb_texts if x != reference_pdb]
    if reference_pdb not in ids:
        ids.insert(0, reference_pdb)
    observations, alignments = [], []
    diagnostics = []  # one row per crystallographic water oxygen, including rejects
    out = Path(output_dir) if output_dir else None
    if out:
        (out / "aligned_structures").mkdir(parents=True, exist_ok=True)
        assembly_path = out / "superimposed_ensemble.pdb"
        assembly_handle = assembly_path.open("w", encoding="utf-8")
    else:
        assembly_handle = None

    try:
        for pid in ids:
            if pid not in pdb_texts:
                alignments.append({"pdb_id": pid, "status": "missing_input"})
                continue
            try:
                structure = parse_structure_text(pdb_texts[pid], pid)
                if pid == reference_pdb:
                    meta = {"reference_chain": reference_chain or "auto", "moving_chain": reference_chain or "auto",
                            "n_ca_pairs": 0, "ca_rmsd_angstrom": 0.0}
                else:
                    meta = align_structure_to_reference(structure, reference, reference_chain=reference_chain,
                                                        min_pairs=min_ca_pairs)
                model = next(structure.get_models())
                protein_atoms, surface_atoms = _protein_and_surface_atoms(model)
                water_atoms = water_oxygens(model)
                accepted = 0
                within_radius = 0
                for atom in water_atoms:
                    res = atom.get_parent()
                    resid = residue_key(res)
                    center_distance = float(np.linalg.norm(atom.coord - center))
                    in_site = center_distance <= radius_angstrom
                    if in_site:
                        within_radius += 1
                    # Compute and record all measurements for every water, including
                    # waters outside the site radius and waters later rejected.
                    surface_clearance = _surface_clearance(atom, surface_atoms)
                    hbonds = _water_hbond_evidence(
                        atom, protein_atoms, max_dist=hbond_max_distance
                    )
                    surface_ok = (not np.isfinite(surface_clearance)
                                  or surface_clearance >= min_surface_distance)
                    hbond_ok = bool(hbonds)
                    reasons = []
                    if not in_site: reasons.append("outside_binding_site_radius")
                    if not surface_ok: reasons.append("too_close_to_protein_atomic_surface")
                    if not hbond_ok: reasons.append("no_chemically_typed_hbond_candidate")
                    accepted_here = in_site and surface_ok and hbond_ok
                    primary_hbond = hbonds[0] if hbonds else {}
                    diagnostics.append({
                        "pdb_id": pid, "residue_id": resid,
                        "x": float(atom.coord[0]), "y": float(atom.coord[1]), "z": float(atom.coord[2]),
                        "center_distance_angstrom": center_distance,
                        "within_binding_site_radius": in_site,
                        "surface_clearance_angstrom": surface_clearance,
                        "surface_distance_method": "minimum water-O to solvent-accessible-residue atom vdW surface (atom-sphere approximation)",
                        "surface_filter_pass": surface_ok,
                        "hbond_candidate_count": len(hbonds),
                        "hbond_partner": primary_hbond.get("partner", ""),
                        "hbond_distance_angstrom": primary_hbond.get("distance", float("nan")),
                        "hbond_direction": primary_hbond.get("direction", ""),
                        "hbond_angle_degrees": primary_hbond.get("angle_degrees", float("nan")),
                        "hbond_evidence": primary_hbond.get("evidence", ""),
                        "hbond_partners_all": json.dumps(hbonds),
                        "hbond_filter_pass": hbond_ok,
                        "accepted": accepted_here,
                        "rejection_reason": ";".join(reasons) if reasons else "accepted",
                    })
                    if not accepted_here:
                        continue
                    observations.append(WaterObservation(
                        pdb_id=pid, residue_id=resid,
                        xyz=np.asarray(atom.coord, dtype=float).copy(),
                        hb_partner=primary_hbond.get("partner", ""),
                        surface_distance=surface_clearance,
                    ))
                    accepted += 1
                alignments.append({"pdb_id": pid, **meta, "status": "ok",
                                   "waters_total": len(water_atoms),
                                   "waters_within_radius": within_radius, "waters_after_filters": accepted})
                if out:
                    io = PDBIO()
                    io.set_structure(structure)
                    io.save(str(out / "aligned_structures" / f"{pid.lower()}_aligned.pdb"))
                if assembly_handle:
                    assembly_handle.write(f"MODEL     {len(alignments):4d}\n")
                    # Build a compact multi-model assembly by emitting original PDB
                    # lines from transformed Bio.PDB atom coordinates.
                    serial = 1
                    for atom in model.get_atoms():
                        res = atom.get_parent()
                        chain = res.get_parent()
                        x, y, z = atom.coord
                        name = atom.name[:4]
                        element = (atom.element or name.strip()[0]).upper()[:2]
                        record = "ATOM  " if is_aa(res, standard=False) else "HETATM"
                        resseq = res.id[1]
                        icode = res.id[2] if res.id[2] != " " else " "
                        line = (f"{record}{serial:5d} {name:4s} {res.resname:>3s} {chain.id[:1]:1s}"
                                f"{resseq:4d}{icode:1s}   {x:8.3f}{y:8.3f}{z:8.3f}{atom.get_occupancy() or 1.0:6.2f}"
                                f"{atom.get_bfactor() or 0.0:6.2f}          {element:>2s}\n")
                        assembly_handle.write(line)
                        serial += 1
                    assembly_handle.write("ENDMDL\n")
            except Exception as exc:
                warnings.warn(f"Skipping {pid}: {exc}")
                alignments.append({"pdb_id": pid, "status": "error", "error": str(exc)})
    finally:
        if assembly_handle:
            assembly_handle.write("END\n")
            assembly_handle.close()

    if out:
        with (out / "alignment_report.csv").open("w", newline="", encoding="utf-8") as fh:
            keys = sorted({k for row in alignments for k in row})
            writer = csv.DictWriter(fh, fieldnames=keys)
            writer.writeheader(); writer.writerows(alignments)
        diagnostic_fields = [
            "pdb_id", "residue_id", "x", "y", "z", "center_distance_angstrom",
            "within_binding_site_radius", "surface_clearance_angstrom", "surface_distance_method",
            "surface_filter_pass", "hbond_candidate_count", "hbond_partner",
            "hbond_distance_angstrom", "hbond_direction", "hbond_angle_degrees",
            "hbond_evidence", "hbond_partners_all", "hbond_filter_pass", "accepted",
            "rejection_reason",
        ]
        with (out / "binding_site_waters_aligned.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=diagnostic_fields)
            writer.writeheader()
            writer.writerows(diagnostics)
        # Backward-compatible accepted-only table, with explicit names/methods.
        with (out / "binding_site_waters_accepted.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["pdb_id", "residue_id", "x", "y", "z", "hbond_partner", "surface_clearance_angstrom"])
            writer.writeheader()
            for w in observations:
                writer.writerow({"pdb_id": w.pdb_id, "residue_id": w.residue_id,
                                 "x": w.xyz[0], "y": w.xyz[1], "z": w.xyz[2],
                                 "hbond_partner": w.hb_partner, "surface_clearance_angstrom": w.surface_distance})
        (out / "ensemble_metadata.json").write_text(json.dumps({
            "reference_pdb": reference_pdb,
            "binding_site_center_xyz_angstrom": center.tolist(),
            "binding_site_center_method": "user supplied" if binding_site_center is not None else "mean of reference HIS41/CYS145 C-alpha coordinates",
            "radius_angstrom": radius_angstrom,
            "minimum_surface_distance_angstrom": min_surface_distance,
            "surface_distance_method": "minimum water-O to vdW surface of atoms in residues with residue SASA >= 10 A^2; atomic-sphere approximation, not a triangulated molecular surface",
            "vdw_radii_angstrom": _VDW_RADII,
            "hbond_distance_range_angstrom": [2.4, hbond_max_distance],
            "hbond_min_donor_hydrogen_acceptor_angle_degrees": 120.0,
            "hbond_method": "protein atom donor/acceptor roles inferred from residue and atom names; explicit H/D angle checked when available; otherwise complementary-role distance-only candidate flagged",
            "n_structures_requested": len(ids),
            "n_water_oxygens_diagnostic": len(diagnostics),
            "n_water_observations_after_filters": len(observations),
        }, indent=2))
    return observations, alignments, center


def cluster_water_observations(observations, distance_cutoff=2.2, min_structure_occupancy=27):
    """Cluster aligned water observations; occupancy is unique structures, not atoms.

    Uses complete-linkage Euclidean clustering. The paper's text describes a
    2.2-A cutoff and a minimum occupancy in 27 of 173 structures. A cluster is
    kept only when observations originate from at least `min_structure_occupancy`
    unique structures.
    """
    if len(observations) < 2:
        return {}
    xyz = np.asarray([o.xyz for o in observations], dtype=float)
    labels = fcluster(linkage(xyz, method="complete", metric="euclidean"),
                      t=distance_cutoff, criterion="distance")
    result = {}
    for cid in np.unique(labels):
        idx = np.flatnonzero(labels == cid)
        members = [observations[i] for i in idx]
        structure_ids = sorted({m.pdb_id for m in members})
        if len(structure_ids) < min_structure_occupancy:
            continue
        points = xyz[idx]
        center = points.mean(axis=0)
        radius = float(np.sqrt(np.mean(np.sum((points - center) ** 2, axis=1))))
        result[int(cid)] = {
            "center": center,
            "radius": radius,
            "count": int(len(members)),
            "structure_occupancy": int(len(structure_ids)),
            "structure_ids": structure_ids,
            "hbond_partners": dict(sorted(Counter(m.hb_partner for m in members if m.hb_partner).items())),
        }
    return result


# Common crystallization additives and ions that should not be interpreted as
# fragment pharmacophores by default. Users can extend this list for their set.
_NON_FRAGMENT_HET = {
    "HOH", "WAT", "DOD", "GOL", "EDO", "PEG", "PG4", "PGE", "DMS",
    "ACT", "ACE", "FMT", "TRS", "MES", "HEP", "BME", "DTT", "MPD",
    "SO4", "PO4", "GTP", "GDP", "ADP", "ATP", "NA", "CL", "K", "MG",
    "CA", "ZN", "MN", "CO", "NI", "CU", "IOD", "BR", "NH4", "NO3",
}


def write_extracted_waters_pdb(observations, output_path):
    """Write all filtered water observations to a multi-model PDB.

    Each MODEL is one source structure; all coordinates are already in the
    reference frame. The file contains only accepted water oxygen atoms, which
    makes it convenient to display the complete ensemble water cloud in PyMOL,
    ChimeraX, or Mol*.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    by_structure = defaultdict(list)
    for obs in observations:
        by_structure[obs.pdb_id].append(obs)
    serial = 1
    with path.open("w", encoding="utf-8") as fh:
        fh.write("REMARK 900 FILTERED WATER OXYGENS FROM SUPERIMPOSED ENSEMBLE\n")
        fh.write("REMARK 900 ALL COORDINATES ARE IN THE REFERENCE STRUCTURE FRAME\n")
        for model_no, (pdb_id, waters) in enumerate(sorted(by_structure.items()), 1):
            fh.write(f"MODEL     {model_no:4d}\n")
            fh.write(f"REMARK 901 MODEL {model_no} SOURCE PDB {pdb_id}\n")
            for obs in waters:
                x, y, z = map(float, obs.xyz)
                resseq = (serial % 9999) or 1
                fh.write(
                    f"HETATM{serial % 100000:5d}  O   HOH W{resseq:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{obs.surface_distance if np.isfinite(obs.surface_distance) else 0.0:6.2f}          O \n"
                )
                serial += 1
            fh.write("ENDMDL\n")
        fh.write("END\n")
    return path


def write_water_cluster_pdb(clusters, output_path, feature_key="feature"):
    """Write one representative point per retained cluster to a PDB.

    Cluster centers are HETATM records. The 3-character residue name carries a
    compact feature label (HBA/HBD/HYD/RNG/AMB/UNK); occupancy is the fraction
    of requested structures represented, when that denominator is supplied
    separately by callers, or the absolute unique-structure count otherwise.
    Detailed values and feature evidence remain in the accompanying CSV/JSON.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    label_map = {"HBA": "HBA", "HBD": "HBD", "HYDROPHOBIC": "HYD",
                 "HYD": "HYD", "RING": "RNG", "AMBIGUOUS": "AMB",
                 "UNMAPPED": "UNK", "UNANNOTATED": "UNK"}
    with path.open("w", encoding="utf-8") as fh:
        fh.write("REMARK 900 WATER-CLUSTER CENTROIDS; SEE fragment_water_cluster_mapping.csv\n")
        fh.write("REMARK 900 RESNAME HBA/HBD/HYD/RNG/AMB/UNK IS THE PRIMARY MAPPED FEATURE\n")
        for serial, (cid, info) in enumerate(sorted(clusters.items()), 1):
            x, y, z = map(float, info["center"])
            feature = str(info.get(feature_key, "UNMAPPED")).upper()
            resname = label_map.get(feature, "UNK")
            occupancy = float(info.get("structure_occupancy_fraction", info.get("structure_occupancy", 0)))
            bfactor = float(info.get("radius", 0.0))
            fh.write(
                f"HETATM{serial:5d}  O   {resname:>3s} W{serial:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{bfactor:6.2f}          O \n"
            )
            fh.write(f"REMARK 901 CLUSTER {cid} STRUCTURES {int(info.get('structure_occupancy', 0))} WATERS {int(info.get('count', 0))} FEATURE {feature}\n")
        fh.write("END\n")
    return path


def _fragment_residues(model):
    """Yield plausible small-molecule HET residues, excluding common additives."""
    for chain in model:
        for residue in chain:
            if residue.id[0] == " " or residue.resname.upper() in _NON_FRAGMENT_HET:
                continue
            heavy = [a for a in residue.get_atoms() if (a.element or "").upper() not in {"H", "D"}]
            if heavy:
                yield residue, heavy


def _rdkit_features_for_residue(residue, atoms, use_ccd=True):
    """Return atom-level RDKit features using CCD chemistry when available.

    The PDB format frequently omits ligand bond orders. We first try the RCSB
    Chemical Component Dictionary (CCD), which supplies atom names, elements,
    and bond orders; matching by CCD atom name keeps feature indices tied to
    the observed PDB ligand atoms. If unavailable/offline, use RDKit's PDB
    proximity-bonding parser and explicitly mark the fallback status.
    """
    from pathlib import Path as _Path
    from rdkit import Chem, RDConfig
    from rdkit.Chem import ChemicalFeatures

    fdef = str(_Path(RDConfig.RDDataDir) / "BaseFeatures.fdef")
    factory = ChemicalFeatures.BuildFeatureFactory(fdef)
    atom_features = {a.get_id(): set() for a in atoms}
    status = "pdb_fallback"
    mol = None
    index_to_atomname = []
    comp_id = residue.resname.upper()
    try:
        if not (use_ccd and CCD_URL_TEMPLATE) or comp_id in _CCD_FAILED:
            raise ValueError("CCD lookup disabled or previously failed")
        import requests
        from Bio.PDB.MMCIF2Dict import MMCIF2Dict
        cache = _Path.home() / ".cache" / "waterphore" / "ccd"
        cache.mkdir(parents=True, exist_ok=True)
        cif_path = cache / f"{comp_id}.cif"
        if not cif_path.exists():
            try:
                response = requests.get(CCD_URL_TEMPLATE.format(comp_id=comp_id), timeout=12)
                response.raise_for_status()
            except Exception:
                _CCD_FAILED.add(comp_id)
                raise
            cif_path.write_text(response.text, encoding="utf-8")
        cif = MMCIF2Dict(str(cif_path))
        atom_ids = cif.get("_chem_comp_atom.atom_id", [])
        elements = cif.get("_chem_comp_atom.type_symbol", [])
        if isinstance(atom_ids, str): atom_ids = [atom_ids]
        if isinstance(elements, str): elements = [elements]
        if not atom_ids or len(atom_ids) != len(elements):
            raise ValueError("CCD atom table missing")
        rw = Chem.RWMol()
        name_to_index = {}
        for atom_name, element in zip(atom_ids, elements):
            atom = Chem.Atom(str(element).capitalize())
            name_to_index[str(atom_name)] = rw.AddAtom(atom)
            index_to_atomname.append(str(atom_name))
        bond_a = cif.get("_chem_comp_bond.atom_id_1", [])
        bond_b = cif.get("_chem_comp_bond.atom_id_2", [])
        bond_orders = cif.get("_chem_comp_bond.value_order", [])
        if isinstance(bond_a, str): bond_a = [bond_a]
        if isinstance(bond_b, str): bond_b = [bond_b]
        if isinstance(bond_orders, str): bond_orders = [bond_orders]
        order_map = {"SING": Chem.BondType.SINGLE, "DOUB": Chem.BondType.DOUBLE,
                     "TRIP": Chem.BondType.TRIPLE, "AROM": Chem.BondType.AROMATIC}
        for a1, a2, order in zip(bond_a, bond_b, bond_orders):
            if a1 in name_to_index and a2 in name_to_index:
                rw.AddBond(name_to_index[a1], name_to_index[a2], order_map.get(str(order).upper(), Chem.BondType.SINGLE))
        mol = rw.GetMol()
        Chem.SanitizeMol(mol)
        status = "ccd"
    except Exception:
        # The fallback below is intentionally marked as lower-confidence.
        mol = None

    if mol is None:
        try:
            lines = []
            for i, atom in enumerate(atoms, 1):
                x, y, z = map(float, atom.coord)
                name = atom.name[:4]
                element = (atom.element or name.strip()[:1]).upper()[:2]
                lines.append(
                    f"HETATM{i:5d} {name:4s} {residue.resname:>3s} A{residue.id[1]:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}{(atom.get_occupancy() or 1.0):6.2f}"
                    f"{(atom.get_bfactor() or 0.0):6.2f}          {element:>2s}"
                )
            mol = Chem.MolFromPDBBlock("\n".join(lines) + "\nEND\n", sanitize=True, removeHs=False, proximityBonding=True)
            index_to_atomname = [a.get_id() for a in atoms]
            if mol is None or mol.GetNumAtoms() == 0:
                return atom_features, "rdkit_parse_failed"
        except Exception as exc:
            return atom_features, f"annotation_failed:{type(exc).__name__}"

    family_map = {"Donor": "HBD", "Acceptor": "HBA", "Hydrophobe": "HYD",
                  "LumpedHydrophobe": "HYD", "Aromatic": "RING"}
    atom_name_to_observed = {a.get_id(): a for a in atoms}
    for feat in factory.GetFeaturesForMol(mol):
        family = family_map.get(feat.GetFamily())
        if family:
            for atom_idx in feat.GetAtomIds():
                if atom_idx < len(index_to_atomname):
                    atom_name = index_to_atomname[atom_idx]
                    if atom_name in atom_name_to_observed:
                        atom_features[atom_name].add(family)
    return atom_features, status


def map_fragments_to_water_clusters(clusters, aligned_structure_dir,
                                    fragment_structure_ids=None,
                                    displacement_cutoff=2.5,
                                    contact_cutoff=4.0,
                                    output_dir=None, use_ccd=True):
    """Map fragment ligand pharmacophore atoms onto ensemble water clusters.

    A ligand atom within `displacement_cutoff` Å of a cluster center is treated
    as an overlap/displacement observation. Pharmacophore atoms within
    `contact_cutoff` Å are also reported as nearby evidence. The primary feature
    is chosen from the most frequent overlapping feature family; ties or mixed
    evidence are marked AMBIGUOUS, and clusters without overlap are UNMAPPED.

    Returns (updated_clusters, mapping_rows, ligand_inventory). This is an
    atom-coordinate-based approximation of the fragment-guided annotation step;
    ligand chemistry/bond orders from PDB files should be validated for final
    publication-grade reproduction.
    """
    from Bio.PDB import PDBParser
    from pathlib import Path as _Path
    import csv as _csv
    base = _Path(aligned_structure_dir)
    allow = {x.upper() for x in fragment_structure_ids} if fragment_structure_ids else None
    parser = PDBParser(QUIET=True)
    mapping_rows, ligand_inventory = [], []
    family_counts = defaultdict(Counter)
    family_sources = defaultdict(lambda: defaultdict(set))
    centers = {int(cid): np.asarray(info["center"], dtype=float) for cid, info in clusters.items()}
    for pdb_path in sorted(base.glob("*_aligned.pdb")):
        pdb_id = pdb_path.stem.split("_")[0].upper()
        if allow is not None and pdb_id not in allow:
            continue
        try:
            structure = parser.get_structure(pdb_id, str(pdb_path))
            model = next(structure.get_models())
        except Exception:
            continue
        for residue, atoms in _fragment_residues(model):
            atom_features, annotation_status = _rdkit_features_for_residue(residue, atoms, use_ccd=use_ccd)
            chain_id = residue.get_parent().id
            ligand_id = f"{pdb_id}:{chain_id}:{residue.resname}{residue.id[1]}{residue.id[2].strip()}"
            ligand_inventory.append({"pdb_id": pdb_id, "ligand_id": ligand_id,
                                     "resname": residue.resname, "chain": chain_id,
                                     "residue_number": residue.id[1],
                                     "heavy_atom_count": len(atoms),
                                     "rdkit_annotation_status": annotation_status})
            for cid, center in centers.items():
                for atom in atoms:
                    distance = float(np.linalg.norm(np.asarray(atom.coord, dtype=float) - center))
                    if distance > contact_cutoff:
                        continue
                    families = sorted(atom_features.get(atom.get_id(), set()))
                    overlap = distance <= displacement_cutoff
                    row = {"cluster_id": cid, "pdb_id": pdb_id, "ligand_id": ligand_id,
                           "ligand_resname": residue.resname, "chain": chain_id,
                           "atom_name": atom.get_name(), "element": atom.element,
                           "atom_x": float(atom.coord[0]), "atom_y": float(atom.coord[1]), "atom_z": float(atom.coord[2]),
                           "distance_to_cluster_A": distance, "overlap_displacement_cutoff": overlap,
                           "feature_families": ";".join(families) if families else "NONE",
                           "rdkit_annotation_status": annotation_status}
                    mapping_rows.append(row)
                    if overlap:
                        for family in families:
                            family_counts[cid][family] += 1
                            family_sources[cid][family].add(ligand_id)
    for cid, info in clusters.items():
        counts = family_counts.get(int(cid), Counter())
        if not counts:
            info["feature"] = "UNMAPPED"
        else:
            best_count = max(counts.values())
            winners = sorted(k for k, v in counts.items() if v == best_count)
            info["feature"] = winners[0] if len(winners) == 1 else "AMBIGUOUS"
        info["fragment_feature_counts"] = dict(counts)
        info["fragment_feature_ligands"] = {k: sorted(v) for k, v in family_sources.get(int(cid), {}).items()}
        info["fragment_mapping_status"] = "mapped" if counts else "no_overlapping_fragment_feature"
    if output_dir:
        out = _Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        fields = ["cluster_id", "pdb_id", "ligand_id", "ligand_resname", "chain", "atom_name", "element",
                  "atom_x", "atom_y", "atom_z", "distance_to_cluster_A", "overlap_displacement_cutoff",
                  "feature_families", "rdkit_annotation_status"]
        with (out / "fragment_water_cluster_mapping.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = _csv.DictWriter(fh, fieldnames=fields); writer.writeheader(); writer.writerows(mapping_rows)
        with (out / "fragment_ligand_inventory.csv").open("w", newline="", encoding="utf-8") as fh:
            fields2 = ["pdb_id", "ligand_id", "resname", "chain", "residue_number", "heavy_atom_count", "rdkit_annotation_status"]
            writer = _csv.DictWriter(fh, fieldnames=fields2); writer.writeheader(); writer.writerows(ligand_inventory)
        with (out / "water_cluster_feature_summary.csv").open("w", newline="", encoding="utf-8") as fh:
            fields3 = ["cluster_id", "center_x", "center_y", "center_z", "structure_occupancy",
                       "water_observation_count", "cluster_radius_A", "primary_feature", "mapping_status",
                       "feature_counts_json", "feature_ligands_json"]
            writer = _csv.DictWriter(fh, fieldnames=fields3); writer.writeheader()
            for cid, info in sorted(clusters.items()):
                center = np.asarray(info["center"], dtype=float)
                writer.writerow({"cluster_id": cid, "center_x": center[0], "center_y": center[1], "center_z": center[2],
                                 "structure_occupancy": info.get("structure_occupancy", 0),
                                 "water_observation_count": info.get("count", 0), "cluster_radius_A": info.get("radius", 0),
                                 "primary_feature": info.get("feature", "UNMAPPED"),
                                 "mapping_status": info.get("fragment_mapping_status", "no_overlapping_fragment_feature"),
                                 "feature_counts_json": json.dumps(info.get("fragment_feature_counts", {}), sort_keys=True),
                                 "feature_ligands_json": json.dumps(info.get("fragment_feature_ligands", {}), sort_keys=True)})
    return clusters, mapping_rows, ligand_inventory
