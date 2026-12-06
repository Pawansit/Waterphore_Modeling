"""ISDA search API: collect records for a search term and filter them.

``get_all_api_data`` pages through the search endpoint; ``filter_api_data`` turns the records into a
DataFrame and filters by organism, experimental method and resolution.  The helpers at the bottom turn the
result into a PDB-id list / a structure-list CSV for :func:`waterphore.pipeline.run_pipeline`.

The record schema is whatever the ISDA API returns; column names used for filtering are ``Organism``,
``method`` and ``Resolution`` (matched case-insensitively).
"""
from __future__ import annotations

import os
import time
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Union

import pandas as pd
import requests

from .isda import resolve_verify, ssl_hint

ENV_SEARCH_URL = "WATERPHORE_ISDA_SEARCH_URL"
DEFAULT_SEARCH_URL = "https://ibdc.dbt.gov.in/isda/api/search/"
ID_COLUMN_CANDIDATES = ("pdb_id", "pdb id", "pdbid", "pdb", "entry_id", "entry id", "entry", "id")


class ISDASearchError(RuntimeError):
    """Raised when the ISDA search API cannot be queried or returns something unusable."""


def get_all_api_data(query, search_type="author_name", per_page=1000, api_base: Optional[str] = None,
                     verify: Optional[bool] = None, timeout: float = 60.0, delay: float = 0.5,
                     max_pages_limit: int = 1000, session: Optional[requests.Session] = None,
                     verbose: bool = True) -> List[Dict]:
    """Fetch all available records, across all pages, from the ISDA search API.

    Parameters
    ----------
    query, search_type : the search term and the ISDA search type (e.g. ``"author_name"``).
    per_page : records requested per page.
    api_base : endpoint; default ``$WATERPHORE_ISDA_SEARCH_URL`` then ``DEFAULT_SEARCH_URL``.
    verify : TLS certificate verification (default True, or ``$WATERPHORE_ISDA_VERIFY``).
    delay : polite pause between pages (seconds).
    max_pages_limit : safety cap on the number of pages followed.
    """
    api_base = api_base or os.environ.get(ENV_SEARCH_URL) or DEFAULT_SEARCH_URL
    verify = resolve_verify(verify)
    sess = session or requests.Session()
    records: List[Dict] = []
    current_page, max_pages = 1, 1

    while current_page <= max_pages:
        params = {"query": query, "search_type": search_type, "page_num": current_page, "per_page": per_page}
        try:
            with warnings.catch_warnings():
                if not verify:
                    warnings.simplefilter("ignore", requests.packages.urllib3.exceptions.InsecureRequestWarning)
                response = sess.get(api_base, params=params, timeout=timeout, verify=verify)
            response.raise_for_status()
            payload = response.json()
        except requests.exceptions.SSLError as exc:
            raise ISDASearchError(f"TLS error contacting {api_base}: {exc}." + ssl_hint()) from exc
        except (requests.RequestException, ValueError) as exc:
            raise ISDASearchError(f"search request failed (page {current_page}, {api_base}): {exc}") from exc
        if not isinstance(payload, dict):
            raise ISDASearchError(f"unexpected response from {api_base}: expected a JSON object with a 'data' list")

        page_data = payload.get("data", [])
        records.extend(page_data if isinstance(page_data, list) else [])
        try:
            max_pages = min(int(payload.get("max_pages", 1) or 1), max_pages_limit)
        except (TypeError, ValueError):
            max_pages = 1
        if verbose:
            print(f"Fetched page {current_page} of {max_pages}. Total records gathered so far: {len(records)}")
        current_page += 1
        if current_page <= max_pages and delay:
            time.sleep(delay)          # polite delay to prevent rate limiting
    return records


def _column(df: pd.DataFrame, name: str) -> Optional[str]:
    """Column of ``df`` matching ``name`` case-insensitively, or None."""
    lookup = {str(c).lower(): c for c in df.columns}
    return lookup.get(name.lower())


def _matches(value, query: str) -> bool:
    if isinstance(value, list):
        return any(query in str(item).lower() for item in value if item is not None)
    if isinstance(value, (list, tuple, set, dict)):
        return False
    return query in str(value).lower() if pd.notna(value) else False


def filter_api_data(data_list, organism_query=None, method_query=None, max_resolution=None) -> pd.DataFrame:
    """Convert API records to a DataFrame and filter by organism, method and resolution.

    Tolerates wrong field values, missing columns and bad datatypes. A filter whose column is missing is
    skipped **with a warning** (so an unfiltered result is never mistaken for a filtered one).
    """
    if not isinstance(data_list, list) or not data_list:
        return pd.DataFrame()
    df = pd.DataFrame(data_list)

    for label, query in (("Organism", organism_query), ("method", method_query)):
        if not query:
            continue
        col = _column(df, label)
        if col is None:
            warnings.warn(f"no '{label}' column in the records (columns: {list(df.columns)}); "
                          f"skipping that filter", UserWarning, stacklevel=2)
            continue
        q = str(query).lower().strip()
        df = df[df[col].apply(lambda v: _matches(v, q))]

    if max_resolution is not None:
        col = _column(df, "Resolution")
        if col is None:
            warnings.warn(f"no 'Resolution' column in the records; skipping the resolution filter",
                          UserWarning, stacklevel=2)
        else:
            try:
                max_res_val = float(max_resolution)
                df = df.copy()
                df[col] = pd.to_numeric(df[col], errors="coerce")
                df = df[df[col].notna() & (df[col] <= max_res_val)]
            except (ValueError, TypeError):
                print("Warning: Invalid max_resolution value provided. Skipping resolution filter.")

    return df.reset_index(drop=True)


# ── apo structures: no bound small molecule, or only common crystallisation additives ──────────────────
BUFFER_MOLECULES = frozenset({
    "no ligand", "dms", "gol", "edo", "so4", "cl", "zn", "na", "act", "fmt", "peg", "pge", "unx", "h2o", "water",
})

def _ligand_items(value):
    """Ligand entries of one record as lower-case strings; None when the value is missing/unusable.

    Accepts a list (empty list = no ligand) or a string; strings holding several entries separated by
    ``,`` ``;`` or ``|`` are split.
    """
    import re
    if isinstance(value, (list, tuple, set)):
        return [str(i).strip().lower() for i in value if i is not None and str(i).strip()]
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    text = str(value).strip().lower()
    return [t.strip() for t in re.split(r"[;,|]", text) if t.strip()] if text else None


def ligand_status(ligand_value, buffer_molecules: Optional[Iterable[str]] = None) -> str:
    """``"apo"`` (no ligand, or only buffer/additive molecules), ``"ligand"`` (any other molecule bound)
    or ``"unknown"`` (the ligand field is missing or empty text)."""
    buffers = {b.lower() for b in (BUFFER_MOLECULES if buffer_molecules is None else buffer_molecules)}
    items = _ligand_items(ligand_value)
    if items is None:
        return "unknown"
    return "apo" if all(i in buffers for i in items) else "ligand"       # empty list -> apo


def has_no_ligand(ligand_list, buffer_molecules: Optional[Iterable[str]] = None) -> bool:
    """True when a record has no bound small molecule other than crystal buffer/additive molecules."""
    return ligand_status(ligand_list, buffer_molecules) == "apo"


def annotate_ligand_status(df: pd.DataFrame, ligand_column: str = "Ligand",
                           buffer_molecules: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Copy of ``df`` with a ``ligand_status`` column (apo / ligand / unknown)."""
    col = _column(df, ligand_column)
    if col is None:
        raise ISDASearchError(f"ligand column {ligand_column!r} not found; columns: {list(df.columns)}")
    out = df.copy()
    out["ligand_status"] = out[col].apply(lambda v: ligand_status(v, buffer_molecules))
    return out


def select_apo_records(df: pd.DataFrame, ligand_column: str = "Ligand",
                       buffer_molecules: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Records with no bound small molecule apart from buffer/additive molecules (candidate apo structures)."""
    ann = annotate_ligand_status(df, ligand_column, buffer_molecules)
    return ann[ann["ligand_status"] == "apo"].reset_index(drop=True)


def ligand_frequency(df: pd.DataFrame, ligand_column: str = "Ligand", top: Optional[int] = None) -> pd.Series:
    """How many records mention each ligand (records counted once per ligand), most frequent first.
    Useful for spotting additives that should be added to the buffer set."""
    col = _column(df, ligand_column)
    if col is None:
        raise ISDASearchError(f"ligand column {ligand_column!r} not found; columns: {list(df.columns)}")
    counts: Dict[str, int] = {}
    for value in df[col]:
        for item in set(_ligand_items(value) or []):
            counts[item] = counts.get(item, 0) + 1
    ser = pd.Series(counts, dtype=int).sort_values(ascending=False)
    return ser.head(top) if top else ser


def find_id_column(df: pd.DataFrame, id_column: Optional[str] = None) -> str:
    """Name of the PDB-id column: ``id_column`` if given, else the first likely candidate."""
    if id_column:
        col = _column(df, id_column)
        if col is None:
            raise ISDASearchError(f"id column {id_column!r} not found; columns: {list(df.columns)}")
        return col
    for cand in ID_COLUMN_CANDIDATES:
        col = _column(df, cand)
        if col is not None:
            return col
    raise ISDASearchError(f"could not find a PDB-id column; pass id_column=... (columns: {list(df.columns)})")


def structure_ids_from_records(df: pd.DataFrame, id_column: Optional[str] = None) -> List[str]:
    """Unique upper-case PDB ids (original order) from a filtered records table."""
    if df.empty:
        return []
    col = find_id_column(df, id_column)
    ids = [str(v).strip().upper() for v in df[col].dropna()]
    return list(dict.fromkeys(i for i in ids if i))


def write_structure_list(df: pd.DataFrame, path: Union[str, Path], id_column: Optional[str] = None,
                         default_class: Optional[str] = None, class_column: Optional[str] = None) -> Path:
    """Write ``pdb_id,class`` CSV for the pipeline from a records table.

    Search results do not say whether a structure is apo, fragment- or inhibitor-bound, so ``class`` is
    blank unless ``default_class`` (apo | fragment | inhibitor) is given for every row, or ``class_column``
    names a column of ``df`` holding the class per record (blank where empty). Fill blanks in before running
    the pipeline; blank classes are rejected with a clear message.
    """
    if df.empty:
        ids, classes = [], []
    else:
        id_col = find_id_column(df, id_column)
        rows = df[[id_col] + ([class_column] if class_column else [])].dropna(subset=[id_col])
        ids = [str(v).strip().upper() for v in rows[id_col]]
        if class_column:
            classes = ["" if pd.isna(v) else str(v) for v in rows[class_column]]
        else:
            classes = [default_class or ""] * len(ids)
    out = pd.DataFrame({"pdb_id": ids, "class": classes}).drop_duplicates("pdb_id")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return path
