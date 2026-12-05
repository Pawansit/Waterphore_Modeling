"""Waterphore: Crystal Water/Fragment Ensemble-based Pharmacophore (CWFEP) tools.

Reference: Kumar & Mohanty, Mol. Inf. 2022, 41, 2100178 (doi:10.1002/minf.202100178).
Structures are retrieved from the IBDC ISDA API (see :mod:`waterphore.isda`).
"""
__version__ = "0.1.5"

from .isda import ISDAClient, ISDADownloadError                       # noqa: E402
from .ensemble import (extract_ensemble_waters, cluster_water_observations,  # noqa: E402
                       map_fragments_to_water_clusters, parse_structure_text, rmsd, residue_key,
                       evaluate_site_waters)
from .search import (get_all_api_data, filter_api_data, ISDASearchError,  # noqa: E402
                     has_no_ligand, select_apo_records, BUFFER_MOLECULES)
from .metrics import enrichment_factor, active_hit_rate               # noqa: E402
from .pipeline import run_pipeline, PipelineResult, load_structure_list  # noqa: E402

__all__ = ["ISDAClient", "ISDADownloadError", "get_all_api_data", "filter_api_data", "ISDASearchError",
           "has_no_ligand", "select_apo_records", "BUFFER_MOLECULES", "extract_ensemble_waters",
           "cluster_water_observations", "map_fragments_to_water_clusters",
           "parse_structure_text", "rmsd", "residue_key", "evaluate_site_waters", "enrichment_factor", "active_hit_rate",
           "run_pipeline", "PipelineResult", "load_structure_list", "__version__"]
