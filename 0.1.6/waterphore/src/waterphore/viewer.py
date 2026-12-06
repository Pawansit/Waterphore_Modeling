"""3D views of the pipeline's output PDB files with MolViewSpec (rendered by Mol*).

The views read the files ``run_pipeline`` / the step-by-step notebook write into the output directory:

* ``water_cluster_sites.pdb``       - one pseudo-atom per Waterphore site (feature label, occupancy, radius)
* ``extracted_ensemble_waters.pdb`` - every accepted crystallographic water (the "water cloud")
* ``aligned_structures/<id>_aligned.pdb`` - structures superimposed on the reference
* ``superimposed_ensemble.pdb``     - all superimposed models in one multi-model file
* ``fragment_ligand_inventory.csv`` - which ligand residue is the fragment in each structure

Install the optional dependency first: ``pip install "waterphore[view]"`` (or ``pip install molviewspec``).
The viewer itself is Mol*, loaded by the browser from a CDN, so the notebook/HTML needs internet access.
Only the atoms that are drawn are embedded in the view (never whole PDB archives).
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

PathLike = Union[str, Path]

# colours for the labels written by ensemble.write_water_cluster_pdb
FEATURE_COLORS = {"HBA": "#E53935", "HBD": "#1E5FD8", "HYD": "#F2B01E", "RNG": "#2E9E5B",
                  "AMB": "#8E44AD", "UNK": "#8A8F98"}
FEATURE_NAMES = {"HBA": "H-bond acceptor", "HBD": "H-bond donor", "HYD": "hydrophobic", "RNG": "ring",
                 "AMB": "ambiguous", "UNK": "unmapped"}
PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf",
           "#bcbd22", "#7f7f7f", "#393b79", "#ad494a", "#637939", "#a55194", "#e7ba52", "#6b6ecf"]
_PROTEIN_GREY = "#C3CAD6"


def _molviewspec():
    try:
        import molviewspec as mvs
    except ImportError as exc:                      # pragma: no cover
        raise ImportError('the 3D views need MolViewSpec: pip install "waterphore[view]" (or pip install molviewspec)') from exc
    return mvs


# ─────────────────────────────────────────────────────────────────────────────────────────────
# reading the output files
# ─────────────────────────────────────────────────────────────────────────────────────────────
def read_cluster_sites(path: PathLike) -> List[Dict]:
    """Parse ``water_cluster_sites.pdb`` into one dict per Waterphore site.

    Keys: ``cluster_id``, ``name`` (``WC<id>``), ``label`` (HBA/HBD/HYD/RNG/AMB/UNK), ``feature`` (full name as
    recorded), ``xyz``, ``radius`` (B-factor column), ``occupancy`` (occupancy column: a fraction of structures
    when the notebook/pipeline supplied one, otherwise a count), ``n_structures``, ``n_waters``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run the pipeline (or step 8 of the notebook) first")
    sites: List[Dict] = []
    for line in path.read_text().splitlines():
        if line.startswith("HETATM"):
            sites.append({"index": int(line[22:26]), "label": line[17:20].strip(),
                          "xyz": (float(line[30:38]), float(line[38:46]), float(line[46:54])),
                          "occupancy": float(line[54:60]), "radius": float(line[60:66])})
        elif line.startswith("REMARK 901 CLUSTER") and sites:
            m = re.match(r"REMARK 901 CLUSTER (\d+) STRUCTURES (\d+) WATERS (\d+) FEATURE (\S+)", line)
            if m:
                sites[-1].update(cluster_id=int(m[1]), n_structures=int(m[2]), n_waters=int(m[3]), feature=m[4])
    for s in sites:
        s.setdefault("cluster_id", s["index"])
        s.setdefault("n_structures", 0)
        s.setdefault("n_waters", 0)
        s.setdefault("feature", {"HBA": "HBA", "HBD": "HBD", "HYD": "HYD", "RNG": "RING", "AMB": "AMBIGUOUS"}.get(s["label"], "UNMAPPED"))
        s["name"] = f"WC{s['cluster_id']}"
    return sites


def read_water_cloud(path: PathLike) -> Tuple[np.ndarray, List[Optional[str]]]:
    """Parse ``extracted_ensemble_waters.pdb`` -> ``(coordinates (n, 3), source structure id per water)``."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run the pipeline (or step 4 of the notebook) first")
    xyz: List[Tuple[float, float, float]] = []
    source: List[Optional[str]] = []
    current: Optional[str] = None
    for line in path.read_text().splitlines():
        if line.startswith("REMARK 901 MODEL"):
            m = re.search(r"SOURCE PDB (\S+)", line)
            current = m[1] if m else None
        elif line.startswith("HETATM"):
            xyz.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
            source.append(current)
    return np.array(xyz, dtype=float).reshape(-1, 3), source


def _pdb_text(path: PathLike) -> str:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    return path.read_text()


def _atoms_only(text: str) -> str:
    """Protein ATOM records of a PDB (drops waters, ligands and ions) to keep embedded data small."""
    return "\n".join(l for l in text.splitlines() if l.startswith(("ATOM", "MODEL", "ENDMDL"))) + "\nEND\n"


def _ligand_only(text: str, resname: str, chain: str, resseq: int) -> str:
    keep = [l for l in text.splitlines()
            if l.startswith("HETATM") and l[17:20].strip() == resname and l[21] == chain and int(l[22:26]) == resseq]
    return "\n".join(keep) + "\nEND\n"


def aligned_structure_path(output_dir: PathLike, pdb_id: str) -> Path:
    return Path(output_dir) / "aligned_structures" / f"{pdb_id.lower()}_aligned.pdb"


# ─────────────────────────────────────────────────────────────────────────────────────────────
# the view object
# ─────────────────────────────────────────────────────────────────────────────────────────────
@dataclass
class View:
    """A MolViewSpec scene plus the data files it refers to."""
    builder: object
    data: Dict[str, bytes] = field(default_factory=dict)
    title: str = "waterphore"
    info: Dict = field(default_factory=dict)

    def show(self, width: Union[int, str] = "100%", height: Union[int, str] = 600):
        """Display in a Jupyter notebook (Mol* is loaded from a CDN by the browser)."""
        mvs = _molviewspec()
        return mvs.molstar_notebook(self.builder, data=self.data, width=width, height=height,
                                    download_filename=self.title)

    def html(self) -> str:
        """Standalone HTML page of the view."""
        return _molviewspec().molstar_html(self.builder, data=self.data)

    def save_html(self, path: PathLike) -> Path:
        """Write a standalone, shareable HTML file (needs internet to load Mol* when opened)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.html(), encoding="utf-8")
        return path

    def state_json(self) -> str:
        """The MolViewSpec state (JSON), useful for debugging or other MolViewSpec viewers."""
        return self.builder.get_state().model_dump_json(exclude_none=True, indent=2)


def _new_builder(background: str = "white"):
    b = _molviewspec().create_builder()
    b.canvas(background_color=background)
    return b


def _add_protein(builder, data: Dict[str, bytes], filename: str, text: str, color: str = _PROTEIN_GREY,
                 opacity: float = 1.0, highlight_residues: Sequence[int] = ()):
    data[filename] = text.encode()
    structure = builder.download(url=filename).parse(format="pdb").model_structure()
    rep = structure.component(selector="polymer").representation(type="cartoon").color(color=color)
    if opacity < 1.0:
        rep.opacity(opacity=opacity)
    if highlight_residues:
        mvs = _molviewspec()
        for resi in highlight_residues:
            structure.component(selector=mvs.ComponentExpression(auth_seq_id=int(resi))) \
                .representation(type="ball_and_stick").color(color="#2B2B2B")
    return structure


def _add_sites(builder, sites: Sequence[Dict], opacity: float = 0.75, min_radius: float = 0.6,
               labels: bool = True, label_size: float = 1.2):
    """Spheres (radius = cluster radius, at least ``min_radius`` Å) coloured by feature, with tooltips and labels."""
    spheres = builder.primitives(opacity=opacity)
    for s in sites:
        occ = s["occupancy"]
        occ_txt = f"{occ:.0%} of structures" if occ <= 1.0 else f"{int(round(occ))} structures"
        spheres.sphere(center=s["xyz"], radius=max(min_radius, s["radius"]),
                       color=FEATURE_COLORS.get(s["label"], FEATURE_COLORS["UNK"]),
                       tooltip=f"{s['name']}: {FEATURE_NAMES.get(s['label'], s['label'])} - {occ_txt} "
                               f"({s['n_structures']} structures, {s['n_waters']} waters), radius {s['radius']:.2f} Å")
    if labels:
        text = builder.primitives(label_color="#111111", label_background_color="#FFFFFF", label_opacity=0.85)
        for s in sites:
            text.label(position=s["xyz"], text=f"{s['name']} {s['label']}", label_size=label_size,
                       label_offset=max(min_radius, s["radius"]) + 0.3)
    return spheres


def _focus_on(prims, padding: float = 8.0):
    prims.focus(radius_extent=padding)


def _assign_to_sites(xyz: np.ndarray, sites: Sequence[Dict]) -> np.ndarray:
    """Index of the site each water belongs to (within max(3 x radius, 1.5 Å) of its centre), else -1."""
    if not len(sites) or not len(xyz):
        return np.full(len(xyz), -1)
    centres = np.array([s["xyz"] for s in sites])
    limits = np.array([max(3.0 * s["radius"], 1.5) for s in sites])
    d = np.linalg.norm(xyz[:, None, :] - centres[None, :, :], axis=2)
    best = d.argmin(axis=1)
    inside = d[np.arange(len(xyz)), best] <= limits[best]
    return np.where(inside, best, -1)


# ─────────────────────────────────────────────────────────────────────────────────────────────
# views
# ─────────────────────────────────────────────────────────────────────────────────────────────
def view_sites(output_dir: PathLike, reference_pdb: str, waters: str = "none", max_waters: int = 3000,
               highlight_residues: Sequence[int] = (), protein_opacity: float = 0.7, labels: bool = True,
               min_sphere_radius: float = 0.6, seed: int = 0, background: str = "white") -> View:
    """Waterphore sites on the reference protein.

    Parameters
    ----------
    waters : ``"none"`` (sites only), ``"grey"`` (add the accepted-water cloud in grey) or ``"by_cluster"``
        (cloud coloured by the retained site each water belongs to; waters outside every site stay grey).
    max_waters : at most this many cloud waters are drawn (random sample, fixed seed) to keep the view fast.
    highlight_residues : residue numbers shown as sticks (e.g. ``(41, 145)`` for the Mpro catalytic dyad).
    """
    if waters not in ("none", "grey", "by_cluster"):
        raise ValueError("waters must be 'none', 'grey' or 'by_cluster'")
    out = Path(output_dir)
    sites = read_cluster_sites(out / "water_cluster_sites.pdb")
    builder, data = _new_builder(background), {}
    _add_protein(builder, data, "reference.pdb", _atoms_only(_pdb_text(aligned_structure_path(out, reference_pdb))),
                 opacity=protein_opacity, highlight_residues=highlight_residues)
    n_cloud = 0
    if waters != "none":
        xyz, source = read_water_cloud(out / "extracted_ensemble_waters.pdb")
        n_total = len(xyz)
        keep = np.arange(n_total)
        if n_total > max_waters:
            keep = np.sort(np.random.default_rng(seed).choice(n_total, size=max_waters, replace=False))
        which = _assign_to_sites(xyz[keep], sites) if waters == "by_cluster" else np.full(len(keep), -1)
        cloud = builder.primitives(opacity=0.5)
        for k, site_idx in zip(keep, which):
            colour = FEATURE_COLORS.get(sites[site_idx]["label"], "#8A8F98") if site_idx >= 0 else "#B8BCC4"
            cloud.sphere(center=tuple(xyz[k]), radius=0.22, color=colour, tooltip=f"water from {source[k]}")
        n_cloud = len(keep)
    spheres = _add_sites(builder, sites, min_radius=min_sphere_radius, labels=labels)
    _focus_on(spheres)
    return View(builder, data, "waterphore_sites", {"sites": len(sites), "cloud_waters_drawn": n_cloud})


def read_fragment_inventory(path: PathLike) -> List[Dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; the fragment mapping step (step 8) writes it")
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def view_fragments(output_dir: PathLike, reference_pdb: str, structure_ids: Optional[Sequence[str]] = None,
                   max_structures: int = 25, highlight_residues: Sequence[int] = (), protein_opacity: float = 0.35,
                   show_sites: bool = True, background: str = "white") -> View:
    """Fragment ligands from the aligned fragment-bound structures, drawn on the reference with the sites.

    Ligand residues are the ones listed in ``fragment_ligand_inventory.csv``; only their atoms are embedded.
    """
    out = Path(output_dir)
    inventory = read_fragment_inventory(out / "fragment_ligand_inventory.csv")
    if structure_ids is not None:
        wanted = {s.upper() for s in structure_ids}
        inventory = [r for r in inventory if r["pdb_id"].upper() in wanted]
    inventory = inventory[:max_structures]
    builder, data = _new_builder(background), {}
    _add_protein(builder, data, "reference.pdb", _atoms_only(_pdb_text(aligned_structure_path(out, reference_pdb))),
                 opacity=protein_opacity, highlight_residues=highlight_residues)
    drawn = 0
    for i, row in enumerate(inventory):
        text = _ligand_only(_pdb_text(aligned_structure_path(out, row["pdb_id"])), row["resname"], row["chain"],
                            int(row["residue_number"]))
        if text.strip() == "END":
            continue
        name = f"fragment_{row['pdb_id'].lower()}_{i}.pdb"
        data[name] = text.encode()
        lig = builder.download(url=name).parse(format="pdb").model_structure()
        lig.component(selector="all").representation(type="ball_and_stick").color(color=PALETTE[i % len(PALETTE)])
        lig.component(selector="all").tooltip(text=f"{row['pdb_id']} {row['resname']}{row['residue_number']} (fragment)")
        drawn += 1
    focus_target = None
    if show_sites:
        sites = read_cluster_sites(out / "water_cluster_sites.pdb")
        focus_target = _add_sites(builder, sites, opacity=0.35, labels=True)
    if focus_target is not None:
        _focus_on(focus_target)
    return View(builder, data, "waterphore_fragments", {"fragments_drawn": drawn, "fragments_in_inventory": len(inventory)})


def view_ensemble_overlay(output_dir: PathLike, reference_pdb: str, structure_ids: Optional[Sequence[str]] = None,
                          max_structures: int = 6, show_sites: bool = True, background: str = "white") -> View:
    """Superposition check: the reference and several aligned structures overlaid (backbone cartoons)."""
    out = Path(output_dir)
    folder = out / "aligned_structures"
    if structure_ids is None:
        ids = [p.name.rsplit("_aligned", 1)[0].upper() for p in sorted(folder.glob("*_aligned.pdb"))]
    else:
        ids = [s.upper() for s in structure_ids]
    ids = [i for i in ids if i != reference_pdb.upper()]
    if len(ids) > max_structures - 1:                       # evenly spaced subset
        ids = [ids[int(k)] for k in np.linspace(0, len(ids) - 1, max_structures - 1)]
    builder, data = _new_builder(background), {}
    _add_protein(builder, data, "reference.pdb", _atoms_only(_pdb_text(aligned_structure_path(out, reference_pdb))),
                 color="#4C566A")
    for i, pid in enumerate(ids):
        _add_protein(builder, data, f"aligned_{pid.lower()}.pdb", _atoms_only(_pdb_text(aligned_structure_path(out, pid))),
                     color=PALETTE[i % len(PALETTE)], opacity=0.55)
    target = None
    if show_sites and (out / "water_cluster_sites.pdb").exists():
        target = _add_sites(builder, read_cluster_sites(out / "water_cluster_sites.pdb"), opacity=0.5, labels=False)
    if target is not None:
        _focus_on(target, padding=25.0)
    return View(builder, data, "waterphore_overlay", {"structures": [reference_pdb.upper()] + ids})


def split_models(text: str) -> List[str]:
    """MODEL ... ENDMDL blocks of a multi-model PDB, each returned as a single-model PDB text."""
    blocks, current = [], None
    for line in text.splitlines():
        if line.startswith("MODEL"):
            current = []
        elif line.startswith("ENDMDL"):
            if current is not None:
                blocks.append("\n".join(current) + "\nEND\n")
            current = None
        elif current is not None:
            current.append(line)
    return blocks


def view_superimposed_ensemble(path: PathLike, max_models: int = 6, models: Optional[Sequence[int]] = None,
                               sites_pdb: Optional[PathLike] = None, background: str = "white") -> View:
    """Models of ``superimposed_ensemble.pdb`` overlaid (1-based ``models``, else ``max_models`` evenly spaced).

    Only the selected models are embedded, so even a 170-model file stays light.
    """
    blocks = split_models(_pdb_text(path))
    if not blocks:
        raise ValueError(f"{path}: no MODEL/ENDMDL blocks found")
    if models is None:
        idx = sorted(set(int(k) for k in np.linspace(0, len(blocks) - 1, min(max_models, len(blocks)))))
    else:
        idx = [m - 1 for m in models]
        if any(i < 0 or i >= len(blocks) for i in idx):
            raise ValueError(f"models must be between 1 and {len(blocks)}")
    builder, data = _new_builder(background), {}
    for n, i in enumerate(idx):
        _add_protein(builder, data, f"model_{i + 1}.pdb", _atoms_only(blocks[i]),
                     color="#4C566A" if n == 0 else PALETTE[n % len(PALETTE)], opacity=1.0 if n == 0 else 0.55)
    target = None
    if sites_pdb and Path(sites_pdb).exists():
        target = _add_sites(builder, read_cluster_sites(sites_pdb), opacity=0.5, labels=False)
    if target is not None:
        _focus_on(target, padding=25.0)
    return View(builder, data, "waterphore_superimposed", {"models": [i + 1 for i in idx], "models_in_file": len(blocks)})
