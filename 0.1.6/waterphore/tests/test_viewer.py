import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("molviewspec")
import molviewspec

from waterphore import ISDAClient, run_pipeline, viewer
from synth import HOTSPOTS, write_dataset


@pytest.fixture(scope="module")
def outputs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("viewer")
    files = tmp / "files"
    ids, csv_text = write_dataset(files)
    (tmp / "list.csv").write_text(csv_text)
    client = ISDAClient(cache_dir=tmp / "cache",
                        fetcher=lambda pid, ext: (files / f"download.{pid.lower()}.{ext}").read_text())
    res = run_pipeline(structure_list=tmp / "list.csv", output_dir=tmp / "out", reference_pdb="REF1", min_occupancy=8,
                       client=client, download_delay=0, use_ccd=False, verbose=False)
    return res, tmp / "out"


def _urls(node, found=None):
    found = [] if found is None else found
    if isinstance(node, dict):
        if "url" in node.get("params", {}):
            found.append(node["params"]["url"])
        for v in node.values():
            _urls(v, found)
    elif isinstance(node, list):
        for v in node:
            _urls(v, found)
    return found


def _check_view(view):
    molviewspec.validate_state_tree(view.state_json())               # valid MolViewSpec
    urls = _urls(json.loads(view.state_json()))
    assert urls and set(urls) <= set(view.data)                      # every file the scene loads is embedded
    assert all(isinstance(v, bytes) and v for v in view.data.values())


def test_read_cluster_sites_matches_pipeline(outputs):
    res, out = outputs
    sites = viewer.read_cluster_sites(out / "water_cluster_sites.pdb")
    assert len(sites) == len(res.clusters) == 5
    by_id = {s["cluster_id"]: s for s in sites}
    for cid, c in res.clusters.items():
        s = by_id[cid]
        assert np.allclose(s["xyz"], c["center"], atol=1e-3) and s["n_structures"] == c["structure_occupancy"]
        assert s["name"] == f"WC{cid}" and s["radius"] == pytest.approx(c["radius"], abs=0.01)
        assert s["label"] in viewer.FEATURE_COLORS
    assert all(np.min(np.linalg.norm(HOTSPOTS - np.array(s["xyz"]), axis=1)) < 0.2 for s in sites)


def test_read_water_cloud(outputs):
    res, out = outputs
    xyz, source = viewer.read_water_cloud(out / "extracted_ensemble_waters.pdb")
    assert len(xyz) == len(res.observations) == len(source) and None not in source
    assert {o.pdb_id for o in res.observations} == set(source)


def test_sites_view_variants(outputs):
    _, out = outputs
    for mode in ("none", "grey", "by_cluster"):
        v = viewer.view_sites(out, "REF1", waters=mode, highlight_residues=(41, 145))
        _check_view(v)
        assert v.info["sites"] == 5 and (v.info["cloud_waters_drawn"] > 0) == (mode != "none")
    assert set(v.data) == {"reference.pdb"}
    assert b"HOH" not in v.data["reference.pdb"] and b"HETATM" not in v.data["reference.pdb"]   # only the protein
    capped = viewer.view_sites(out, "REF1", waters="grey", max_waters=20)
    assert capped.info["cloud_waters_drawn"] == 20
    with pytest.raises(ValueError, match="waters must be"):
        viewer.view_sites(out, "REF1", waters="all")


def test_waters_assigned_to_sites_by_cluster(outputs):
    _, out = outputs
    sites = viewer.read_cluster_sites(out / "water_cluster_sites.pdb")
    xyz, _ = viewer.read_water_cloud(out / "extracted_ensemble_waters.pdb")
    which = viewer._assign_to_sites(xyz, sites)
    assert (which >= 0).all()                                          # synthetic waters all sit in a site
    assert viewer._assign_to_sites(np.array([[99.0, 99, 99]]), sites)[0] == -1
    assert len(viewer._assign_to_sites(np.zeros((0, 3)), sites)) == 0


def test_fragment_view_embeds_only_ligand_atoms(outputs):
    _, out = outputs
    v = viewer.view_fragments(out, "REF1", max_structures=5)
    _check_view(v)
    frags = {k: d for k, d in v.data.items() if k.startswith("fragment_")}
    assert v.info["fragments_drawn"] == len(frags) == 5
    for d in frags.values():
        lines = [l for l in d.decode().splitlines() if l.startswith(("ATOM", "HETATM"))]
        assert len(lines) == 6 and all(l.startswith("HETATM") and l[17:20].strip() == "FRG" for l in lines)
    only = viewer.view_fragments(out, "REF1", structure_ids=["f001", "F002"])
    assert only.info["fragments_drawn"] == 2
    assert viewer.view_fragments(out, "REF1", show_sites=False).info["fragments_drawn"] == 12


def test_overlay_and_superimposed(outputs):
    _, out = outputs
    v = viewer.view_ensemble_overlay(out, "REF1", max_structures=4)
    _check_view(v)
    assert len(v.data) == 4 and v.info["structures"][0] == "REF1"
    v2 = viewer.view_ensemble_overlay(out, "REF1", structure_ids=["A000", "F000"])
    assert v2.info["structures"] == ["REF1", "A000", "F000"]
    sup = out / "superimposed_ensemble.pdb"
    blocks = viewer.split_models(sup.read_text())
    assert len(blocks) == 25                                           # reference + 12 apo + 12 fragment
    v3 = viewer.view_superimposed_ensemble(sup, max_models=5, sites_pdb=out / "water_cluster_sites.pdb")
    _check_view(v3)
    assert len(v3.info["models"]) == 5 and v3.info["models_in_file"] == 25 and v3.info["models"][0] == 1
    assert viewer.view_superimposed_ensemble(sup, models=[2, 3]).info["models"] == [2, 3]
    with pytest.raises(ValueError, match="between 1 and 25"):
        viewer.view_superimposed_ensemble(sup, models=[26])


def test_html_export_and_errors(outputs, tmp_path):
    _, out = outputs
    v = viewer.view_sites(out, "REF1", waters="by_cluster", max_waters=50)
    path = v.save_html(tmp_path / "sub" / "sites.html")
    html = path.read_text()
    assert path.exists() and "<html" in html.lower() and len(html) > 5000
    with pytest.raises(FileNotFoundError, match="run the pipeline"):
        viewer.read_cluster_sites(tmp_path / "nope.pdb")
    with pytest.raises(FileNotFoundError):
        viewer.view_sites(out, "NOPE")
    with pytest.raises(FileNotFoundError, match="step 8"):
        viewer.read_fragment_inventory(tmp_path / "x.csv")


def test_cli_view(outputs, tmp_path, capsys):
    from waterphore.cli import main
    import shutil
    out = tmp_path / "copy"
    shutil.copytree(outputs[1], out)
    assert main(["view", str(out), "--reference", "REF1", "--highlight", "41", "145", "--max-waters", "30"]) == 0
    for name in ("sites", "sites_water_cloud", "fragments", "alignment_overlay"):
        assert (out / "views" / f"{name}.html").stat().st_size > 5000
    (out / "fragment_ligand_inventory.csv").unlink()                      # missing input: skip that view, keep the rest
    assert main(["view", str(out), "--reference", "REF1"]) == 0 and "skipped fragments" in capsys.readouterr().out
    assert main(["view", str(tmp_path / "empty"), "--reference", "REF1"]) == 1
