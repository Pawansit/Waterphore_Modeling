import numpy as np
import pytest

from waterphore.ensemble import (parse_structure_text, extract_ensemble_waters,
                                 cluster_water_observations)
from synth import HOTSPOTS, build_pdb_text, write_dataset


@pytest.fixture(scope="module")
def texts(tmp_path_factory):
    d = tmp_path_factory.mktemp("ens")
    ids, _ = write_dataset(d, n_apo=10, n_frag=8)
    return {p.name.split(".")[1].upper(): p.read_text() for p in d.glob("download.*.cif")}


def test_parse_cif_and_pdb():
    pdb = build_pdb_text("apo", 1)
    assert len(list(parse_structure_text(pdb, "x").get_atoms())) > 400
    with pytest.raises(ValueError):
        parse_structure_text("", "x")
    with pytest.raises(ValueError):
        parse_structure_text("not a structure", "x")
    with pytest.raises(ValueError):
        parse_structure_text("data_x\n_cell.length_a 1\n", "x")


def test_cif_roundtrip_matches_pdb(texts):
    cif = parse_structure_text(texts["A000"], "a")
    n_hoh = sum(1 for r in cif.get_residues() if r.resname == "HOH")
    assert n_hoh >= 10      # 10 bulk waters + hotspot waters


def test_alignment_and_water_extraction(texts, tmp_path):
    ids = ["REF1", "A000", "A001", "F000"]
    obs, rows, com = extract_ensemble_waters(texts, reference_pdb="REF1", structure_ids=ids,
                                             output_dir=tmp_path)
    assert np.allclose(com, 0, atol=1e-6)
    assert all(r["status"] == "ok" for r in rows)
    for r in rows[1:]:                                   # rigid-body copy -> ~zero RMSD
        assert r["ca_rmsd_angstrom"] < 1e-2 and r["n_ca_pairs"] >= 100
    # bulk waters (25-40 Å away) never accepted; all accepted lie near a hotspot
    for o in obs:
        assert np.min(np.linalg.norm(HOTSPOTS - o.xyz, axis=1)) < 0.5
    assert {o.pdb_id for o in obs} >= {"REF1", "A000"}
    for f in ("alignment_report.csv", "binding_site_waters_aligned.csv",
              "binding_site_waters_accepted.csv", "ensemble_metadata.json",
              "superimposed_ensemble.pdb", "aligned_structures/a000_aligned.pdb"):
        assert (tmp_path / f).exists(), f


def test_min_ca_pairs_is_honoured(texts):
    with pytest.warns(UserWarning, match="C-alpha"):
        _, rows, _ = extract_ensemble_waters(texts, reference_pdb="REF1",
                                             structure_ids=["REF1", "A000"], min_ca_pairs=500)
    assert rows[1]["status"] == "error"


def test_missing_reference_raises(texts):
    with pytest.raises(ValueError, match="Reference structure"):
        extract_ensemble_waters({"A000": texts["A000"]}, reference_pdb="REF1")


def test_clustering_counts_structures_not_atoms(texts):
    ids = [i for i in texts if i[0] in "AR"]
    obs, _, _ = extract_ensemble_waters(texts, reference_pdb="REF1", structure_ids=ids)
    cl = cluster_water_observations(obs, min_structure_occupancy=5)
    assert len(cl) == 5
    for info in cl.values():
        assert info["structure_occupancy"] == len(info["structure_ids"]) <= len(ids)
        assert info["radius"] < 0.3
    assert cluster_water_observations(obs, min_structure_occupancy=len(ids) + 1) == {}


# ── rmsd / residue_key / evaluate_site_waters ───────────────────────────────────────────────────
import pandas as pd
from Bio.PDB.Atom import Atom
from Bio.PDB.Residue import Residue
from Bio.PDB.Chain import Chain

from waterphore import ensemble as ens


def test_rmsd_values_and_inputs():
    a = np.array([[0.0, 0, 0], [1, 0, 0], [0, 2, 0]])
    assert ens.rmsd(a, a) == 0.0
    assert ens.rmsd(a, a + [3.0, 4.0, 0.0]) == pytest.approx(5.0)            # uniform shift of length 5
    atoms_a = [Atom("CA", c, 0, 1, " ", "CA", i, "C") for i, c in enumerate(a)]
    atoms_b = [Atom("CA", c + [0, 0, 2.0], 0, 1, " ", "CA", i, "C") for i, c in enumerate(a)]
    assert ens.rmsd(atoms_a, atoms_b) == pytest.approx(2.0)                   # Bio.PDB atoms accepted
    assert ens.rmsd(atoms_a, a + [0, 0, 2.0]) == pytest.approx(2.0)           # mixed atoms / arrays
    with pytest.raises(ValueError, match="equal length"):
        ens.rmsd(a, a[:2])
    with pytest.raises(ValueError, match="empty"):
        ens.rmsd([], [])


def test_residue_key():
    chain = Chain("A")
    chain.add(Residue((" ", 41, " "), "HIS", " "))
    chain.add(Residue(("W", 401, "B"), "HOH", " "))
    assert ens.residue_key(chain[(" ", 41, " ")]) == "A:41"
    assert ens.residue_key(chain[("W", 401, "B")]) == "A:401:B"               # insertion code kept
    blank = Chain(" ")
    blank.add(Residue((" ", 7, " "), "ALA", " "))
    assert ens.residue_key(blank[(" ", 7, " ")]) == "7"                       # blank chain id stripped


def test_evaluate_site_waters_matches_extract(texts, tmp_path):
    obs, rows, center = extract_ensemble_waters(texts, reference_pdb="REF1", structure_ids=["REF1", "A000"],
                                                output_dir=tmp_path)
    diag = pd.read_csv(tmp_path / "binding_site_waters_aligned.csv")
    diag = diag[diag.pdb_id == "A000"].set_index("residue_id")

    ref = parse_structure_text(texts["REF1"], "REF1")
    mov = parse_structure_text(texts["A000"], "A000")
    ens.align_structure_to_reference(mov, ref)
    model = next(mov.get_models())

    full = ens.evaluate_site_waters(model, center, all_waters=True).set_index("residue_id")
    assert set(full.index) == set(diag.index)
    assert (full["accepted"] == diag["accepted"]).all()
    assert (full["in_site"] == diag["within_binding_site_radius"]).all()
    assert np.allclose(full["center_distance"], diag["center_distance_angstrom"])
    assert np.allclose(full["surface_clearance"].astype(float), diag["surface_clearance_angstrom"].astype(float), equal_nan=True)
    assert np.allclose(full["best_distance"].astype(float), diag["hbond_distance_angstrom"].astype(float), equal_nan=True)
    assert (full["best_partner"].fillna("") == diag["hbond_partner"].fillna("")).all()
    assert set(full.index[full.accepted]) == {o.residue_id for o in obs if o.pdb_id == "A000"}

    site_only = ens.evaluate_site_waters(model, center)                       # default: waters inside the radius only
    assert site_only["in_site"].all() and len(site_only) == int(full["in_site"].sum()) < len(full)
    assert list(site_only.columns) == ["residue_id", "center_distance", "in_site", "surface_clearance", "surface_ok",
                                       "n_hbond_candidates", "best_partner", "best_distance", "evidence",
                                       "hbond_ok", "accepted"]
    # thresholds are honoured: dropping the surface filter can only accept more waters
    relaxed = ens.evaluate_site_waters(model, center, min_surface_distance=0.0)
    assert relaxed["accepted"].sum() >= site_only["accepted"].sum()
    # precomputed atom lists give the same answer
    pa, sa = ens._protein_and_surface_atoms(model)
    again = ens.evaluate_site_waters(model, center, protein_atoms=pa, surface_atoms=sa)
    assert (again["accepted"].values == site_only["accepted"].values).all()
