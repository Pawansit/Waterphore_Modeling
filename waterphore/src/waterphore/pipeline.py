"""End-to-end Waterphore (CWFEP) pipeline.

    ISDA download -> C-alpha alignment to the reference -> binding-site water
    extraction (surface / H-bond filters) -> structure-occupancy clustering ->
    fragment-guided pharmacophore feature annotation.

Based on Kumar & Mohanty, Mol. Inf. 2022, 41, 2100178 (doi:10.1002/minf.202100178).
Discovery Studio, GRID and Chimera are replaced by open-source equivalents, so
this reproduces the *methodology*, not the paper's exact numbers.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from . import __version__
from .ensemble import (extract_ensemble_waters, cluster_water_observations,
                       write_extracted_waters_pdb, write_water_cluster_pdb,
                       map_fragments_to_water_clusters)
from .isda import ISDAClient, ISDADownloadError

# Re-exported so code written against the original single-file script keeps working.
from .metrics import enrichment_factor, active_hit_rate                      # noqa: F401
from .chemistry import (compute_pharm_features, morgan_fp, butina_cluster_smiles,  # noqa: F401
                        DRUGBANK_HIT_SMILES)
from .illustrative import simulate_screening_dataset                         # noqa: F401
from .plotting import plot_water_clusters

# ─────────────────────────────────────────────────────────────────────────────
# Built-in demonstration structure lists (copied from the original script).
# These are a small curated subset, NOT the paper's Table S1, and some IDs
# appear in more than one class.  For a paper-faithful run pass a structure
# list CSV (columns: pdb_id,class).
# ─────────────────────────────────────────────────────────────────────────────

# Reference structure used for alignment in the paper
DEFAULT_REFERENCE_PDB = "5R8T"

# Representative apo structures (79 in paper; use 20 here)
APO_PDBS = [
    "6YB7","6XHM","6WQF","6YB4","6WQG","6WQL","6M03","7JKV","7BQY","7BRR",
    "7C8R","7BRP","7BRZ","6WNP","7ALH","7ALI","7ALJ","7C7P","7K3T","7LYN"
]

# Representative fragment-bound structures (94 in paper; use 25 here)
FRAG_PDBS = [
    "5RFA","5RFB","5RFC","5RFD","5RFE","5RFH","5RFI","5RFJ","5RFK","5RFL",
    "5RFM","5RFN","5RFO","5RFP","5RFQ","5RFR","5RFS","5RFT","5RFU","5RFV",
    "5RFW","5RFX","5RFY","5RFZ","5RG0"
]

# Representative inhibitor-bound structures (78 in paper; use 20 here)
INHIB_PDBS = [
    "6LU7","6M0K","6W63","6Y2F","6Y2G","6Y84","7BQY","7C8R","7JKV","7K3T",
    "7LYN","7BRP","7BRR","7BRZ","5R7Y","5R7Z","5R80","5R81","5R82","5R83"
]


ALL_PDBS = list(dict.fromkeys([DEFAULT_REFERENCE_PDB] + APO_PDBS + FRAG_PDBS + INHIB_PDBS))
REFERENCE_PDB = DEFAULT_REFERENCE_PDB   # backwards-compatible alias

_CLASS_ALIASES = {
    "apo": "apo",
    "frag": "fragment", "fragment": "fragment", "fragment-bound": "fragment",
    "inhib": "inhibitor", "inhibitor": "inhibitor", "ligand": "inhibitor",
    "ligand-bound": "inhibitor",
}


def load_structure_list(path):
    """Read a CSV with columns ``pdb_id,class`` -> (apo_ids, fragment_ids, inhibitor_ids)."""
    import pandas as pd
    table = pd.read_csv(path)
    if not {"pdb_id", "class"}.issubset(table.columns):
        raise ValueError("structure-list CSV must have columns: pdb_id,class")
    groups: Dict[str, List[str]] = {"apo": [], "fragment": [], "inhibitor": []}
    for _, row in table.iterrows():
        cls = _CLASS_ALIASES.get(str(row["class"]).strip().lower())
        if cls is None:
            hint = " (blank: fill in apo / fragment / inhibitor)" if pd.isna(row["class"]) else ""
            raise ValueError(f"Unknown structure class for {row['pdb_id']}: {row['class']!r}{hint}")
        groups[cls].append(str(row["pdb_id"]).strip().upper())
    return groups["apo"], groups["fragment"], groups["inhibitor"]


def fetch_structures(ids: Sequence[str], client: ISDAClient, ext: str = "cif",
                     delay: float = 0.25, log: Callable[[str], None] = lambda m: None,
                     progress: bool = True):
    """Download structures from ISDA (cached) and return ``(texts, failures)``.

    ``texts`` maps PDB id -> file text; ``failures`` maps PDB id -> error message.
    Failures are always reported, never swallowed.

    With ``progress=True`` a progress bar (``tqdm``; a graphical bar in notebooks) shows the structure being
    fetched and running counts of downloaded / cached / failed. Failure messages are printed above the bar;
    with ``progress=False`` they go to ``log`` instead.
    """
    import warnings
    with warnings.catch_warnings():            # tqdm warns when ipywidgets is missing; it then uses a text bar
        warnings.simplefilter("ignore")
        from tqdm.auto import tqdm

    ids = list(ids)
    texts: Dict[str, str] = {}
    failures: Dict[str, str] = {}
    counts = {"downloaded": 0, "cached": 0, "failed": 0}
    bar = tqdm(total=len(ids), desc="ISDA structures", unit="structure", disable=not progress)
    try:
        for pid in ids:
            bar.set_postfix_str(f"{pid}  " + " ".join(f"{k}={v}" for k, v in counts.items()), refresh=False)
            cached = client.cache_path(pid, ext).exists()
            try:
                path = client.download(pid, ext)
                texts[pid] = Path(path).read_text()
            except ISDADownloadError as exc:
                failures[pid] = str(exc)
                counts["failed"] += 1
                (bar.write if progress else log)(f"      [warn] {pid}: {exc}")
            else:
                counts["cached" if cached else "downloaded"] += 1
                if delay and not cached:
                    time.sleep(delay)
            bar.update(1)
        bar.set_postfix_str(" ".join(f"{k}={v}" for k, v in counts.items()))
    finally:
        bar.close()
    return texts, failures


def _jsonable_clusters(clusters) -> Dict:
    return {str(cid): {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in info.items()}
            for cid, info in clusters.items()}


@dataclass
class PipelineResult:
    output_dir: Path
    clusters: Dict
    observations: list
    alignment_rows: List[Dict]
    binding_site_center: np.ndarray
    download_failures: Dict[str, str] = field(default_factory=dict)
    min_occupancy: int = 0
    n_aligned: int = 0


def run_pipeline(structure_list=None, min_occupancy: Optional[int] = None,
                 output_dir="waterphore_results", download_delay: float = 0.25,
                 client: Optional[ISDAClient] = None,
                 reference_pdb: str = DEFAULT_REFERENCE_PDB,
                 reference_chain: Optional[str] = None,
                 binding_site_center=None, radius_angstrom: float = 8.0,
                 min_surface_distance: float = 1.5, hbond_max_distance: float = 3.5,
                 cluster_cutoff: float = 2.2, displacement_cutoff: float = 2.5,
                 contact_cutoff: float = 4.0, use_ccd: bool = True,
                 fetch_inhibitors: bool = True, illustrative: bool = False,
                 verbose: bool = True) -> PipelineResult:
    """Run the Waterphore workflow and write all outputs to ``output_dir``.

    Parameters mirror the original script's ``main`` plus the thresholds that
    were previously hard-coded.  ``client`` selects the ISDA endpoint/cache; by
    default one is created from ``WATERPHORE_ISDA_URL`` / the built-in default.
    """
    log = print if verbose else (lambda *a, **k: None)
    log("=" * 68)
    log("  Waterphore (CWFEP) pipeline  |  Kumar & Mohanty, Mol. Inf. 2022, 41, 2100178")
    log("=" * 68)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    client = client or ISDAClient()
    reference_pdb = reference_pdb.upper()

    # ── Step 1: structure lists + ISDA download ───────────────────────────────
    log("\n[1/3] Downloading structures from ISDA (cached after first run)…")
    if structure_list:
        apo_ids, frag_ids, inhib_ids = load_structure_list(structure_list)
    else:
        apo_ids, frag_ids, inhib_ids = list(APO_PDBS), list(FRAG_PDBS), list(INHIB_PDBS)
        log("      NOTE: using the small built-in demonstration lists, not the paper's 173 + 78 "
            "structures; supply --structure-list for a full run.")
    ids_to_fetch = list(dict.fromkeys([reference_pdb] + apo_ids + frag_ids
                                      + (inhib_ids if fetch_inhibitors else [])))
    pdb_texts, failures = fetch_structures(ids_to_fetch, client, delay=download_delay, log=log,
                                          progress=verbose)
    log(f"      Downloaded: {len(pdb_texts)} / {len(ids_to_fetch)} structures  "
        f"(source: {client.url_template})")
    if failures:
        (out_dir / "download_failures.json").write_text(json.dumps(failures, indent=2))
        log(f"      {len(failures)} failed; details in {out_dir / 'download_failures.json'}")
    if reference_pdb not in pdb_texts:
        raise RuntimeError(
            f"Reference structure {reference_pdb} is unavailable; cannot align ensemble. "
            f"Check the ISDA URL template ({client.url_template}) / set WATERPHORE_ISDA_URL."
            + (f" First error: {failures[reference_pdb]}" if reference_pdb in failures else ""))

    # ── Step 2: superimposition + binding-site water extraction ───────────────
    log(f"\n[2/3] Aligning apo/fragment structures to {reference_pdb} and extracting binding-site waters…")
    ensemble_ids = list(dict.fromkeys(apo_ids + frag_ids))
    if reference_pdb not in ensemble_ids:
        ensemble_ids.insert(0, reference_pdb)
    observations, alignment_rows, com = extract_ensemble_waters(
        pdb_texts, reference_pdb=reference_pdb, structure_ids=ensemble_ids,
        output_dir=out_dir, binding_site_center=binding_site_center,
        radius_angstrom=radius_angstrom, min_surface_distance=min_surface_distance,
        hbond_max_distance=hbond_max_distance, reference_chain=reference_chain)
    aligned_ok = sum(1 for row in alignment_rows if row.get("status") == "ok")
    log(f"      Binding-site center (reference frame): {np.round(com, 2)} Å")
    log(f"      Structures successfully aligned: {aligned_ok}/{len(ensemble_ids)}")
    for row in alignment_rows:
        if row.get("status") not in ("ok",):
            log(f"      [warn] {row.get('pdb_id')}: {row.get('status')} {row.get('error', '')}")
    log(f"      Filtered water observations: {len(observations)}")
    write_extracted_waters_pdb(observations, out_dir / "extracted_ensemble_waters.pdb")
    log(f"      Saved aligned models, assembly, water coordinates and alignment report to {out_dir}")

    # ── Step 3: structure-occupancy clustering + fragment mapping ─────────────
    log(f"\n[3/3] Clustering aligned waters (complete linkage, {cluster_cutoff} Å)…")
    if min_occupancy is None:
        # Paper: 27 of 173 structures.  Scale for smaller ensembles.
        min_occ = 27 if len(ensemble_ids) >= 173 else max(3, int(np.ceil(27 * aligned_ok / 173)))
    else:
        min_occ = int(min_occupancy)
    clusters = cluster_water_observations(observations, distance_cutoff=cluster_cutoff,
                                          min_structure_occupancy=min_occ)
    log(f"      Occupancy threshold: {min_occ} unique structures; clusters retained: {len(clusters)}")

    clusters, mapping_rows, fragment_ligands = map_fragments_to_water_clusters(
        clusters, out_dir / "aligned_structures", fragment_structure_ids=frag_ids,
        displacement_cutoff=displacement_cutoff, contact_cutoff=contact_cutoff,
        output_dir=out_dir, use_ccd=use_ccd)
    for cid, info in clusters.items():
        info["name"] = f"WC{cid}"
        info["structure_occupancy_fraction"] = float(info.get("structure_occupancy", 0)) / max(1, aligned_ok)
    write_water_cluster_pdb(clusters, out_dir / "water_cluster_sites.pdb")
    (out_dir / "water_cluster_occupancy.json").write_text(json.dumps(_jsonable_clusters(clusters), indent=2))
    if clusters:
        log("      Water clusters with fragment-derived pharmacophore annotation:")
        for cid, info in sorted(clusters.items()):
            log(f"        {info['name']:8s} feature={info.get('feature', 'UNMAPPED'):12s} "
                f"occupancy={info['structure_occupancy']:3d} structures "
                f"n_waters={info['count']:4d} radius={info['radius']:.2f} Å "
                f"center={np.round(info['center'], 2)}")
    log(f"      Fragment atom/cluster contacts: {len(mapping_rows)}; "
        f"ligand residues inspected: {len(fragment_ligands)}")
    if plot_water_clusters(clusters, out_dir / "fig_water_clusters.png"):
        log(f"      Saved: {out_dir / 'fig_water_clusters.png'}")

    (out_dir / "run_summary.json").write_text(json.dumps({
        "waterphore_version": __version__,
        "structure_source_url_template": client.url_template,
        "reference_pdb": reference_pdb,
        "structure_list": str(structure_list) if structure_list else "built-in demonstration lists",
        "n_requested": len(ids_to_fetch), "n_downloaded": len(pdb_texts),
        "n_download_failures": len(failures),
        "n_ensemble_structures": len(ensemble_ids), "n_aligned": aligned_ok,
        "n_water_observations": len(observations),
        "min_structure_occupancy": min_occ, "n_clusters": len(clusters),
        "parameters": {"radius_angstrom": radius_angstrom, "min_surface_distance": min_surface_distance,
                       "hbond_max_distance": hbond_max_distance, "cluster_cutoff": cluster_cutoff,
                       "displacement_cutoff": displacement_cutoff, "contact_cutoff": contact_cutoff,
                       "use_ccd": use_ccd, "reference_chain": reference_chain},
    }, indent=2))

    if illustrative:
        from .illustrative import run_illustrative_steps
        run_illustrative_steps(out_dir / "illustrative", log=log)

    log("\n  Outputs written to: " + str(out_dir.resolve()))
    return PipelineResult(out_dir, clusters, observations, alignment_rows, com,
                          failures, min_occ, aligned_ok)
