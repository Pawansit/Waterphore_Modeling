import pytest

from waterphore import ISDAClient, ISDADownloadError


def test_download_and_cache(served, tmp_path):
    c = ISDAClient(url_template=served["template"], cache_dir=tmp_path, retries=1)
    n0 = len(served["hits"])
    p = c.download("A000")
    assert p.name == "A000.cif" and p.read_text().lstrip().startswith("data_")
    assert len(served["hits"]) == n0 + 1
    c.download("A000")                       # cached: no new request
    assert len(served["hits"]) == n0 + 1
    c.download("A000", force=True)           # forced: new request
    assert len(served["hits"]) == n0 + 2


def test_lowercase_id_in_url(served, tmp_path):
    c = ISDAClient(url_template=served["template"], cache_dir=tmp_path)
    assert c.url("A000").endswith("/download.a000.cif")


def test_missing_structure_raises_not_none(served, tmp_path):
    c = ISDAClient(url_template=served["template"], cache_dir=tmp_path, retries=1)
    with pytest.raises(ISDADownloadError, match="404"):
        c.download("ZZZZ")


def test_invalid_content_rejected(tmp_path):
    c = ISDAClient(cache_dir=tmp_path, fetcher=lambda i, e: "<html>moved</html>")
    with pytest.raises(ISDADownloadError, match="not a valid"):
        c.download("1ABC")
    assert not list(tmp_path.glob("*.cif"))       # nothing cached


def test_template_validation():
    with pytest.raises(ValueError):
        ISDAClient(url_template="http://x/{pdb_id}")


def test_env_template(monkeypatch, tmp_path):
    monkeypatch.setenv("WATERPHORE_ISDA_URL", "http://example.org/d.{pdb_id}.{ext}")
    assert ISDAClient(cache_dir=tmp_path).url("1ABC", "cif") == "http://example.org/d.1abc.cif"


def test_local_dir_first(served, tmp_path):
    c = ISDAClient(url_template="http://127.0.0.1:9/{pdb_id}.{ext}", cache_dir=tmp_path / "c",
                   local_dir=served["root"].parent, retries=1)
    (served["root"].parent / "LOC1.cif").write_text("data_LOC1\n_atom_site.x 1\n")
    assert c.download("LOC1").name == "LOC1.cif"


def test_download_many_reports_failures(served, tmp_path):
    c = ISDAClient(url_template=served["template"], cache_dir=tmp_path, retries=1)
    res = c.download_many(["A000", "NOPE"])
    assert not isinstance(res["A000"], Exception)
    assert isinstance(res["NOPE"], ISDADownloadError)
    with pytest.raises(ISDADownloadError):
        c.download_many(["NOPE"], raise_on_error=True)


def test_default_url(monkeypatch, tmp_path):
    monkeypatch.delenv("WATERPHORE_ISDA_URL", raising=False)
    assert ISDAClient(cache_dir=tmp_path).url("5R8T") == "https://ibdc.dbt.gov.in/isda/api/download/5r8t.cif"
