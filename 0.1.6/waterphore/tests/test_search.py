import warnings

import pandas as pd
import pytest

from waterphore import ISDAClient, filter_api_data, get_all_api_data
from waterphore.cli import main
from waterphore.isda import resolve_verify
from waterphore.pipeline import load_structure_list
from waterphore.search import (ISDASearchError, find_id_column, structure_ids_from_records,
                              write_structure_list)


def _fetch(served, **kw):
    return get_all_api_data("main protease", "protein_name", per_page=7, api_base=served["search_url"],
                            delay=0, verbose=False, **kw)


def test_pagination_collects_every_record_and_encodes_query(served):
    n0 = len(served["searches"])
    recs = _fetch(served)
    assert len(recs) == len(served["records"]) and recs == served["records"]
    sent = served["searches"][n0:]
    assert len(sent) == -(-len(served["records"]) // 7)                 # one request per page
    assert [q["page_num"] for q in sent] == [str(i) for i in range(1, len(sent) + 1)]
    assert all(q["query"] == "main protease" and q["search_type"] == "protein_name" for q in sent)


def test_filters(served):
    recs = _fetch(served)
    df = filter_api_data(recs, organism_query=" Coronavirus 2 ")
    assert len(df) < len(recs) and all("coronavirus" in str(o) for o in df["Organism"])
    xr = filter_api_data(recs, method_query="x-ray")
    assert set(xr["method"]) == {"X-RAY DIFFRACTION"}
    res = filter_api_data(recs, max_resolution=2.0)
    assert res["Resolution"].between(0, 2.0).all() and len(res) > 0       # "N/A" and None dropped
    both = filter_api_data(recs, organism_query="coronavirus", method_query="x-ray", max_resolution=1.9)
    assert set(both["Resolution"]) == {1.8}          # the 1.27 Å records in the mock set are cryo-EM


def test_filter_is_robust():
    assert filter_api_data(None).empty and filter_api_data([]).empty and filter_api_data("x").empty
    df = filter_api_data([{"Resolution": "1.0"}, {"Resolution": "3"}], max_resolution="oops")  # bad value: skipped
    assert len(df) == 2
    with pytest.warns(UserWarning, match="no 'Resolution' column"):
        assert len(filter_api_data([{"a": 1}], max_resolution=2)) == 1
    with pytest.warns(UserWarning, match="no 'Organism' column"):
        assert len(filter_api_data([{"a": 1}], organism_query="x")) == 1    # missing column: warn, don't hide
    assert len(filter_api_data([{"organism": "Homo sapiens", "RESOLUTION": "1.5"}], organism_query="homo",
                               max_resolution=2)) == 1                       # case-insensitive columns


def test_ids_and_structure_list(served, tmp_path):
    df = filter_api_data(_fetch(served), method_query="x-ray")
    assert find_id_column(df) == "PDB ID"
    ids = structure_ids_from_records(df)
    assert ids and all(i == i.upper() for i in ids) and len(ids) == len(set(ids))
    with pytest.raises(ISDASearchError, match="could not find"):
        find_id_column(pd.DataFrame({"x": [1]}))
    with pytest.raises(ISDASearchError, match="not found"):
        find_id_column(df, "nope")
    blank = write_structure_list(df, tmp_path / "blank.csv")
    with pytest.raises(ValueError, match="blank: fill in"):
        load_structure_list(blank)
    filled = write_structure_list(df, tmp_path / "apo.csv", default_class="apo")
    apo, frag, inh = load_structure_list(filled)
    assert apo == ids and not frag and not inh


def test_search_errors(served):
    with pytest.raises(ISDASearchError, match="search request failed"):
        get_all_api_data("x", api_base="http://127.0.0.1:9/isda/api/search/", delay=0, verbose=False, timeout=2)
    with pytest.raises(ISDASearchError, match="search request failed"):
        get_all_api_data("x", api_base=served["search_url"].replace("search", "missing"), delay=0, verbose=False)


def test_verify_resolution(monkeypatch, tmp_path):
    monkeypatch.delenv("WATERPHORE_ISDA_VERIFY", raising=False)
    assert resolve_verify() is True and resolve_verify(False) is False
    monkeypatch.setenv("WATERPHORE_ISDA_VERIFY", "0")
    assert resolve_verify() is False and resolve_verify(True) is True
    assert ISDAClient(cache_dir=tmp_path).verify is False
    monkeypatch.delenv("WATERPHORE_ISDA_VERIFY")
    assert ISDAClient(cache_dir=tmp_path).verify is True


def test_insecure_mode_emits_no_warning_and_ssl_error_has_hint(served, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _fetch(served, verify=False)                       # plain http: nothing to warn about, but must not raise
    c = ISDAClient(url_template="https://127.0.0.1:{port}/d.{{pdb_id}}.{{ext}}".replace("{port}", str(served["port"])),
                   cache_dir=tmp_path, retries=1, timeout=3)
    from waterphore import ISDADownloadError
    with pytest.raises(ISDADownloadError) as exc:
        c.download("A000")                                 # https against a plain-http server -> TLS error
    assert "verify=False" in str(exc.value) or "failed" in str(exc.value)


def test_cli_search(served, tmp_path, capsys):
    rc = main(["search", "main protease", "--search-url", served["search_url"], "--per-page", "9", "--delay", "0",
               "--method", "x-ray", "--max-resolution", "2.0", "-o", str(tmp_path / "r.csv"),
               "--structure-list", str(tmp_path / "s.csv"), "--default-class", "apo", "--quiet"])
    out = capsys.readouterr().out
    assert rc == 0 and "after filtering" in out
    assert len(pd.read_csv(tmp_path / "r.csv")) > 0 and list(pd.read_csv(tmp_path / "s.csv").columns) == ["pdb_id", "class"]
    rc = main(["search", "x", "--search-url", "http://127.0.0.1:9/", "--delay", "0", "--quiet"])
    assert rc == 1 and "error:" in capsys.readouterr().err


# ── apo detection ────────────────────────────────────────────────────────────────────────────
from waterphore import BUFFER_MOLECULES, has_no_ligand, select_apo_records
from waterphore.search import annotate_ligand_status, ligand_frequency, ligand_status


def test_has_no_ligand_cases():
    assert has_no_ligand(["No ligand"]) and has_no_ligand(["DMS", "gol", " EDO "]) and has_no_ligand([])
    assert has_no_ligand("No ligand") and has_no_ligand("zn, dms") and has_no_ligand("ZN;DMS|GOL")
    assert not has_no_ligand(["DMS", "N3"]) and not has_no_ligand("N3") and not has_no_ligand(["PO4"])
    assert not has_no_ligand([None, "N3"]) and has_no_ligand([None, "DMS"])
    # missing / unusable values are 'unknown', never silently apo
    for bad in (None, float("nan"), "", "   "):
        assert ligand_status(bad) == "unknown" and not has_no_ligand(bad)
    # custom buffer set replaces the default; code matching is case-insensitive
    assert has_no_ligand(["PO4", "MG"], buffer_molecules={"po4", "MG"}) and not has_no_ligand(["DMS"], buffer_molecules={"gol"})
    assert "dms" in BUFFER_MOLECULES


def test_annotate_and_select_apo(served):
    df = filter_api_data(_fetch(served))
    ann = annotate_ligand_status(df)
    assert set(ann["ligand_status"]) == {"apo", "ligand", "unknown"} and "ligand_status" not in df.columns
    apo = select_apo_records(df)
    # mock pattern k % 6: 0 [No ligand] apo, 1 [DMS,GOL] apo, 2 [N3] ligand, 3 None unknown, 4 "ZN, DMS" apo, 5 [] apo
    expected = [r["PDB ID"] for k, r in enumerate(served["records"]) if k % 6 in (0, 1, 4, 5)]
    assert list(apo["PDB ID"]) == expected
    n = ann["ligand_status"].value_counts()
    assert n["apo"] + n["ligand"] + n["unknown"] == len(df) and n["unknown"] == sum(k % 6 == 3 for k in range(len(df)))
    # case-insensitive column name; missing column is an error, not a silent empty result
    assert len(select_apo_records(df.rename(columns={"Ligand": "ligand"}))) == len(apo)
    with pytest.raises(ISDASearchError, match="ligand column"):
        select_apo_records(df.drop(columns="Ligand"))


def test_ligand_frequency(served):
    freq = ligand_frequency(filter_api_data(_fetch(served)))
    assert freq["n3"] == sum(k % 6 == 2 for k in range(len(served["records"])))
    assert freq["dms"] == sum(k % 6 in (1, 4) for k in range(len(served["records"])))
    assert list(freq) == sorted(freq, reverse=True)


def test_structure_list_with_class_column(served, tmp_path):
    df = annotate_ligand_status(filter_api_data(_fetch(served)))
    df["class"] = df["ligand_status"].map({"apo": "apo"}).fillna("")
    path = write_structure_list(df, tmp_path / "c.csv", class_column="class")
    out = pd.read_csv(path, keep_default_na=False)
    assert list(out.columns) == ["pdb_id", "class"] and set(out["class"]) == {"apo", ""}
    assert (out["class"] == "apo").sum() == (df["ligand_status"] == "apo").sum()


def test_cli_classify_apo(served, tmp_path, capsys):
    rc = main(["search", "main protease", "--search-url", served["search_url"], "--per-page", "9", "--delay", "0",
               "--classify-apo", "--structure-list", str(tmp_path / "s.csv"), "--quiet"])
    out = capsys.readouterr().out
    assert rc == 0 and "ligand status: apo=" in out
    s = pd.read_csv(tmp_path / "s.csv", keep_default_na=False)
    assert (s["class"] == "apo").sum() > 0 and (s["class"] == "").sum() > 0
    rc = main(["search", "main protease", "--search-url", served["search_url"], "--delay", "0", "--classify-apo",
               "--buffer-molecules", "dms", "--quiet", "--structure-list", str(tmp_path / "t.csv")])
    t = pd.read_csv(tmp_path / "t.csv", keep_default_na=False)
    assert (t["class"] == "apo").sum() < (s["class"] == "apo").sum()        # smaller buffer set -> fewer apo
