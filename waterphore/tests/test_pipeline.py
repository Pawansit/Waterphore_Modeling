import json

import numpy as np
import pytest

from waterphore import ISDAClient, run_pipeline, enrichment_factor, active_hit_rate
from waterphore.cli import main
from synth import HOTSPOTS


def _client(served, tmp_path):
    return ISDAClient(url_template=served["template"], cache_dir=tmp_path / "cache", retries=1)


@pytest.fixture(scope="module")
def run(served, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("run")
    csv = tmp / "list.csv"; csv.write_text(served["csv"])
    res = run_pipeline(structure_list=csv, output_dir=tmp / "out", reference_pdb="REF1",
                       min_occupancy=8, client=_client(served, tmp), download_delay=0,
                       use_ccd=False, verbose=False)
    return res, tmp / "out"


def test_end_to_end_recovers_hotspots(run):
    res, out = run
    assert res.n_aligned == 25 and not res.download_failures      # REF1 + 12 apo + 12 fragment
    assert len(res.clusters) == len(HOTSPOTS)
    centers = np.array([c["center"] for c in res.clusters.values()])
    for h in HOTSPOTS:
        assert np.min(np.linalg.norm(centers - h, axis=1)) < 0.15


def test_fragment_mapping(run):
    res, _ = run
    for c in res.clusters.values():
        d = np.linalg.norm(HOTSPOTS - c["center"], axis=1)
        k = int(np.argmin(d))
        if k in (0, 1):                      # fragment spans these two sites
            assert c["feature"] != "UNMAPPED", c
        else:
            assert c["feature"] == "UNMAPPED"
        assert c["structure_occupancy"] >= 8


def test_outputs_written(run):
    _, out = run
    for f in ("run_summary.json", "water_cluster_sites.pdb", "water_cluster_occupancy.json",
              "extracted_ensemble_waters.pdb", "fig_water_clusters.png", "alignment_report.csv",
              "fragment_water_cluster_mapping.csv", "water_cluster_feature_summary.csv"):
        assert (out / f).exists() and (out / f).stat().st_size > 0, f
    s = json.loads((out / "run_summary.json").read_text())
    assert s["n_clusters"] == 5 and "127.0.0.1" in s["structure_source_url_template"]
    assert not (out / "illustrative").exists()          # demo steps are opt-in


def test_download_failure_is_reported_and_run_continues(served, tmp_path):
    csv = tmp_path / "l.csv"
    csv.write_text(served["csv"] + "GONE,apo\n")
    res = run_pipeline(structure_list=csv, output_dir=tmp_path / "o", reference_pdb="REF1",
                       min_occupancy=8, client=_client(served, tmp_path), download_delay=0,
                       use_ccd=False, verbose=False)
    assert "GONE" in res.download_failures
    assert (tmp_path / "o" / "download_failures.json").exists()
    assert any(r["pdb_id"] == "GONE" and r["status"] == "missing_input" for r in res.alignment_rows)


def test_missing_reference_is_an_error(served, tmp_path):
    with pytest.raises(RuntimeError, match="WATERPHORE_ISDA_URL"):
        run_pipeline(output_dir=tmp_path / "o", reference_pdb="NOPE",
                     structure_list=_write(tmp_path, "pdb_id,class\nA000,apo\n"),
                     client=_client(served, tmp_path), download_delay=0, verbose=False)


def _write(tmp, text):
    p = tmp / "s.csv"; p.write_text(text); return p


def test_bad_structure_class(served, tmp_path):
    with pytest.raises(ValueError, match="Unknown structure class"):
        run_pipeline(output_dir=tmp_path / "o", structure_list=_write(tmp_path, "pdb_id,class\nA000,wat\n"),
                     client=_client(served, tmp_path), verbose=False)


def test_cli_run_and_fetch(served, tmp_path, monkeypatch, capsys):
    csv = _write(tmp_path, served["csv"])
    monkeypatch.setenv("WATERPHORE_ISDA_URL", served["template"])
    assert main(["fetch", "A000", "A001", "--cache-dir", str(tmp_path / "c")]) == 0
    assert main(["fetch", "NOPE", "--cache-dir", str(tmp_path / "c")]) == 1
    rc = main(["run", "--structure-list", str(csv), "-o", str(tmp_path / "out"), "--reference", "REF1",
               "--min-occupancy", "8", "--download-delay", "0", "--no-ccd", "--quiet",
               "--cache-dir", str(tmp_path / "c")])
    assert rc == 0 and (tmp_path / "out" / "water_cluster_sites.pdb").exists()
    rc = main(["run", "--output-dir", str(tmp_path / "o2"), "--reference", "NOPE", "--quiet",
               "--cache-dir", str(tmp_path / "c")])
    assert rc == 1 and "error:" in capsys.readouterr().err


def test_illustrative_outputs_are_labelled(tmp_path):
    from waterphore.illustrative import run_illustrative_steps
    run_illustrative_steps(tmp_path, log=lambda *a: None)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names and all(n.startswith("ILLUSTRATIVE_") for n in names)
    assert len(names) == 8


def test_metrics_sanity():
    labels = np.array([1] * 10 + [0] * 90)
    perfect = labels.astype(float)
    assert enrichment_factor(perfect, labels, 0.10) == pytest.approx(10.0)
    assert active_hit_rate(perfect, labels, score_cutoff=0.5) == 1.0


def test_pharmstring_heatmap_orientation():
    import pandas as pd
    from waterphore.plotting import pharmstring_figure
    df = pd.DataFrame([[1, 0, 1], [0, 1, 1], [1, 1, 0], [0, 0, 1]], index=list("abcd"), columns=["f1", "f2", "f3"])
    ax = pharmstring_figure(df).axes[0]
    assert ax.get_images()[0].get_array().shape == (3, 4)          # features x structures
    assert [t.get_text() for t in ax.get_yticklabels()] == ["f1", "f2", "f3"]
    assert [t.get_text() for t in ax.get_xticklabels()] == list("abcd")


def test_fetch_structures_progress_bar(served, tmp_path, capsys):
    from waterphore.pipeline import fetch_structures
    c = _client(served, tmp_path)
    ids = ["A000", "A001", "NOPE", "A002"]
    texts, failures = fetch_structures(ids, c, delay=0)
    cap = capsys.readouterr()
    err = cap.err                                                          # the bar is drawn on stderr
    assert set(texts) == {"A000", "A001", "A002"} and set(failures) == {"NOPE"}
    assert "ISDA structures" in err and "4/4" in err                       # bar ran to completion
    assert "downloaded=3" in err and "failed=1" in err
    assert "[warn] NOPE" in cap.out                                        # failure printed above the bar (stdout)
    texts2, _ = fetch_structures(["A000", "A001"], c, delay=0)             # now served from the cache
    assert "cached=2" in capsys.readouterr().err and set(texts2) == {"A000", "A001"}
    messages = []
    t3, f3 = fetch_structures(ids, c, delay=0, progress=False, log=messages.append)
    assert capsys.readouterr().err == "" and t3 == texts and set(f3) == {"NOPE"}      # silent; failure goes to log
    assert len(messages) == 1 and "NOPE" in messages[0]
