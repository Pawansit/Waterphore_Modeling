"""Structure retrieval from the IBDC ISDA API (replaces RCSB downloads).

The download URL is built from a template so it can be pointed at any ISDA
deployment without code changes::

    ISDAClient(url_template="https://host/path/download/{pdb_id}.{ext}")

or via the ``WATERPHORE_ISDA_URL`` environment variable.  Failures raise
:class:`ISDADownloadError` -- nothing is silently returned as ``None``.
"""
from __future__ import annotations

import os
import tempfile
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional, Union

import requests

ENV_URL = "WATERPHORE_ISDA_URL"
ENV_CACHE = "WATERPHORE_CACHE"
ENV_VERIFY = "WATERPHORE_ISDA_VERIFY"     # set to 0/false/no to skip TLS certificate checks


def resolve_verify(verify=None) -> bool:
    """TLS verification setting: explicit argument, else $WATERPHORE_ISDA_VERIFY, else True."""
    if verify is not None:
        return bool(verify)
    return os.environ.get(ENV_VERIFY, "1").strip().lower() not in ("0", "false", "no", "off")


def ssl_hint() -> str:
    return (" If the ISDA server certificate cannot be validated from your network, pass verify=False "
            f"(CLI: --no-ssl-verify) or set {ENV_VERIFY}=0. This disables certificate checking.")

DEFAULT_URL_TEMPLATE = "https://ibdc.dbt.gov.in/isda/api/download/{pdb_id}.{ext}"


class ISDADownloadError(RuntimeError):
    """Raised when a structure cannot be retrieved or fails validation."""


def default_cache_dir() -> Path:
    env = os.environ.get(ENV_CACHE)
    return Path(env) if env else Path.home() / ".cache" / "waterphore" / "structures"


def _looks_like_structure(text: str, ext: str) -> bool:
    head = text.lstrip()[:200]
    if ext == "cif":
        return head.startswith("data_")
    if ext == "pdb":
        return any(k in text[:5000] for k in ("ATOM  ", "HETATM", "HEADER", "REMARK"))
    return bool(head)


class ISDAClient:
    """Download (and cache) structure files from ISDA.

    Parameters
    ----------
    url_template : str, optional
        Must contain ``{pdb_id}`` and ``{ext}``.  Defaults to the
        ``WATERPHORE_ISDA_URL`` environment variable, then
        :data:`DEFAULT_URL_TEMPLATE`.
    cache_dir : path, optional
        Local cache; files are never re-downloaded unless ``force=True``.
    local_dir : path, optional
        Directory of pre-downloaded ``<ID>.cif`` / ``<ID>.pdb`` files that is
        consulted before the network (offline use).
    verify : bool, optional
        Verify the server's TLS certificate. Default True (or ``$WATERPHORE_ISDA_VERIFY``).
    fetcher : callable(pdb_id, ext) -> str, optional
        Replace the HTTP layer entirely (e.g. to call another ISDA wrapper).
    """

    def __init__(
        self,
        url_template: Optional[str] = None,
        cache_dir: Union[str, Path, None] = None,
        local_dir: Union[str, Path, None] = None,
        timeout: float = 60.0,
        retries: int = 3,
        backoff: float = 2.0,
        fetcher: Optional[Callable[[str, str], str]] = None,
        session: Optional[requests.Session] = None,
        verify: Optional[bool] = None,
    ):
        self.url_template = url_template or os.environ.get(ENV_URL) or DEFAULT_URL_TEMPLATE
        for key in ("{pdb_id}", "{ext}"):
            if key not in self.url_template:
                raise ValueError(f"url_template must contain {key}")
        self.cache_dir = Path(cache_dir) if cache_dir else default_cache_dir()
        self.local_dir = Path(local_dir) if local_dir else None
        self.timeout, self.retries, self.backoff = timeout, retries, backoff
        self.fetcher = fetcher
        self.session = session or requests.Session()
        self.verify = resolve_verify(verify)

    # ------------------------------------------------------------------
    def url(self, pdb_id: str, ext: str = "cif") -> str:
        return self.url_template.format(pdb_id=pdb_id.lower(), ext=ext)

    def cache_path(self, pdb_id: str, ext: str = "cif") -> Path:
        return self.cache_dir / f"{pdb_id.upper()}.{ext}"

    def _fetch_text(self, pdb_id: str, ext: str) -> str:
        if self.fetcher is not None:
            return self.fetcher(pdb_id, ext)
        url = self.url(pdb_id, ext)
        last: Optional[Exception] = None
        for attempt in range(1, self.retries + 1):
            try:
                with warnings.catch_warnings():
                    if not self.verify:
                        warnings.simplefilter("ignore", requests.packages.urllib3.exceptions.InsecureRequestWarning)
                    r = self.session.get(url, timeout=self.timeout, verify=self.verify)
                if r.status_code == 404:
                    raise ISDADownloadError(f"{pdb_id}: not found at {url} (HTTP 404)")
                r.raise_for_status()
                return r.text
            except ISDADownloadError:
                raise
            except requests.exceptions.SSLError as exc:
                raise ISDADownloadError(f"{pdb_id}: TLS error contacting {url}: {exc}." + ssl_hint()) from exc
            except requests.RequestException as exc:
                last = exc
                if attempt < self.retries:
                    time.sleep(self.backoff ** (attempt - 1))
        raise ISDADownloadError(f"{pdb_id}: request to {url} failed after "
                                f"{self.retries} attempts: {last}")

    def download(self, pdb_id: str, ext: str = "cif", force: bool = False) -> Path:
        """Return a local path to the structure, downloading if needed."""
        ext = ext.lstrip(".").lower()
        if self.local_dir is not None:
            for name in (pdb_id.upper(), pdb_id.lower()):
                p = self.local_dir / f"{name}.{ext}"
                if p.exists():
                    return p
        dest = self.cache_path(pdb_id, ext)
        if dest.exists() and not force and dest.stat().st_size > 0:
            return dest

        text = self._fetch_text(pdb_id, ext)
        if not text or not _looks_like_structure(text, ext):
            raise ISDADownloadError(
                f"{pdb_id}: response from ISDA is empty or is not a valid .{ext} file "
                f"(check the URL template: {self.url_template})")
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".part")
        try:
            with os.fdopen(fd, "w") as fh:
                fh.write(text)
            os.replace(tmp, dest)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        return dest

    def download_many(
        self, pdb_ids: Iterable[str], ext: str = "cif", workers: int = 4,
        force: bool = False, raise_on_error: bool = False,
    ) -> Dict[str, Union[Path, ISDADownloadError]]:
        """Download several structures; failures are returned, not hidden."""
        ids = list(dict.fromkeys(i.strip().upper() for i in pdb_ids if i.strip()))

        def _one(pid):
            try:
                return pid, self.download(pid, ext, force)
            except ISDADownloadError as exc:
                return pid, exc

        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            results = dict(ex.map(_one, ids))
        if raise_on_error:
            bad = {k: v for k, v in results.items() if isinstance(v, Exception)}
            if bad:
                raise ISDADownloadError("; ".join(str(v) for v in bad.values()))
        return results
