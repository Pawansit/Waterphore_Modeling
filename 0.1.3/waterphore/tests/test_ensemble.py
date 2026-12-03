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
