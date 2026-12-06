# waterphore

Crystal Water/Fragment Ensemble-based Pharmacophore (CWFEP, "Waterphore") workflow for
SARS-CoV-2 main protease, packaged from the analysis scripts for

> Kumar P., Mohanty D. *Development of a Novel Pharmacophore Model Guided by the Ensemble of
> Waters and Small Molecule Fragments Bound to SARS-CoV-2 Main Protease.* Mol. Inf. 2022, 41, 2100178.
> doi:10.1002/minf.202100178

Structures are downloaded from the **IBDC ISDA API** (mmCIF), not RCSB.
Discovery Studio, GRID and Chimera are replaced by open-source equivalents (Biopython, SciPy, RDKit),
so the package reproduces the *methodology*, not the paper's exact numbers.

## Install

```bash
pip install .                 # from this directory
pip install waterphore-0.1.6-py3-none-any.whl     # or from the built wheel
pip install -e ".[dev]"       # development + tests
```

Python >= 3.9. Dependencies: numpy, scipy, biopython, rdkit, requests, pandas, scikit-learn, matplotlib.

## ISDA endpoint

Structures are fetched from `https://ibdc.dbt.gov.in/isda/api/download/{pdb_id}.cif` (the PDB id is sent
in lower case). To use another deployment, set a URL template containing `{pdb_id}` and `{ext}`:

```bash
export WATERPHORE_ISDA_URL="https://<isda-host>/<path>/download/{pdb_id}.{ext}"
```

or use `--isda-url` on the CLI, or `ISDAClient(url_template=...)`. To plug in another ISDA wrapper, pass a
callable: `ISDAClient(fetcher=lambda pdb_id, ext: my_download(pdb_id))` (must return the file text).

Failures raise `ISDADownloadError` -- nothing returns `None` silently, and a response that is not a
valid mmCIF is rejected. Files are cached in `~/.cache/waterphore/structures`
(`WATERPHORE_CACHE` or `--cache-dir` to change; `--local-dir` for pre-downloaded `<ID>.cif` files).

## Searching ISDA for structures

`waterphore.get_all_api_data(query, search_type, ...)` pages through the ISDA search endpoint
(`https://ibdc.dbt.gov.in/isda/api/search/`, or `WATERPHORE_ISDA_SEARCH_URL` / `api_base=`) and
`waterphore.filter_api_data(records, organism_query=..., method_query=..., max_resolution=...)` returns a
DataFrame filtered on the `Organism`, `method` and `Resolution` fields (a filter whose column is missing is skipped
with a warning). Queries are URL-encoded, so terms with spaces work.

```python
from waterphore import get_all_api_data, filter_api_data
from waterphore.search import structure_ids_from_records, write_structure_list

records = get_all_api_data("main protease", "protein_name")      # use the search_type your ISDA API expects
df = filter_api_data(records, organism_query="coronavirus 2", method_query="x-ray", max_resolution=2.0)
ids = structure_ids_from_records(df)                              # PDB-id column is auto-detected (or id_column=...)
write_structure_list(df, "candidates.csv")                        # pdb_id,class  (class left blank)
```

Search results do not say whether a structure is apo, fragment- or inhibitor-bound, so the `class` column is blank
unless you pass `default_class`; fill it in before `waterphore run --structure-list`. The same from the shell:
`waterphore search "main protease" --search-type protein_name --organism "coronavirus 2" --method x-ray
--max-resolution 2.0 --structure-list candidates.csv`.

**Finding apo structures.** `select_apo_records(df)` (or `annotate_ligand_status(df)`, which adds a `ligand_status`
column) classifies each record from its `Ligand` field: **apo** = no ligand or only buffer/additive molecules
(`waterphore.BUFFER_MOLECULES`: No ligand, DMS, GOL, EDO, SO4, CL, ZN, NA, ACT, FMT, PEG, PGE, UNX, water),
**ligand** = anything else bound, **unknown** = missing/empty field (never assumed apo). Entries may be a list or a
comma/semicolon-separated string; codes are matched case-insensitively. `ligand_frequency(df)` lists the ligands in a
set of records, to spot additives worth adding: `annotate_ligand_status(df, buffer_molecules=BUFFER_MOLECULES | {"po4"})`.
From the shell: `waterphore search ... --classify-apo --structure-list candidates.csv` pre-fills `class=apo`.
Note the fragment typing in `waterphore.ensemble` uses a broader additive list than this one.

**TLS.** Certificates are verified by default. If your network cannot validate the ISDA certificate you get an error
explaining this; pass `verify=False` (CLI `--no-ssl-verify`) or set `WATERPHORE_ISDA_VERIFY=0` to skip the check
for both searches and downloads.

Downloads show a progress bar (`tqdm`); in Jupyter, `pip install ipywidgets` gives the graphical version, otherwise a
text bar is used. `fetch_structures(..., progress=False)` or `waterphore run --quiet` turns it off.

## Command line

```bash
waterphore fetch 5R8T 6YB7 --ids-file ids.txt            # warm the cache
waterphore run --structure-list structures.csv -o results --min-occupancy 27
python -m waterphore run --help
```

`structures.csv` has columns `pdb_id,class` with class `apo`, `fragment` or `inhibitor`
(use the paper's Table S1 for a faithful run). Without it, a small built-in demonstration list is
used; it is *not* the paper's set and some IDs appear in more than one class.

Useful options: `--reference 5R8T`, `--reference-chain A`, `--binding-site-center X Y Z`,
`--radius 8.0`, `--min-surface-distance 1.5`, `--hbond-max-distance 3.5`, `--cluster-cutoff 2.2`,
`--displacement-cutoff 2.5`, `--contact-cutoff 4.0`, `--no-ccd`, `--skip-inhibitors`, `--illustrative`.

## Walkthrough notebook

`notebooks/waterphore_analysis.ipynb` runs every step by calling the backend functions one at a time
(download, alignment, water filters, clustering, fragment annotation, inhibitor mapping, metrics), with a
cross-check against `run_pipeline`. Set the configuration cell and run it top to bottom.

## 3D views of the output files (MolViewSpec)

```bash
pip install "waterphore[view]"
waterphore view results --reference 5R8T --highlight 41 145      # writes results/views/*.html
```

```python
from waterphore import viewer
viewer.view_sites("results", "5R8T", waters="by_cluster", highlight_residues=(41, 145)).show()   # in Jupyter
viewer.view_fragments("results", "5R8T").save_html("fragments.html")
```

`view_sites` (Waterphore sites, optionally with the accepted-water cloud), `view_fragments`, `view_ensemble_overlay`
(superposition check) and `view_superimposed_ensemble` read `water_cluster_sites.pdb`, `extracted_ensemble_waters.pdb`,
`aligned_structures/`, `fragment_ligand_inventory.csv` and `superimposed_ensemble.pdb`. Only the atoms that are drawn are
embedded, and the water cloud is capped (`max_waters`). Mol* is loaded by the browser from a CDN, so viewing needs internet.

## Python API

```python
from waterphore import ISDAClient, run_pipeline

client = ISDAClient()   # default ISDA endpoint
res = run_pipeline(structure_list="structures.csv", output_dir="results", client=client)
for cid, c in res.clusters.items():
    print(cid, c["feature"], c["structure_occupancy"], c["center"])
```

Lower-level pieces: `extract_ensemble_waters`, `cluster_water_observations`,
`map_fragments_to_water_clusters`, `evaluate_site_waters` (per-structure water-filter table), `rmsd`, `residue_key`
(`waterphore.ensemble`); `enrichment_factor`, `active_hit_rate`
(`waterphore.metrics`); figure helpers (`waterphore.plotting`).

## What the run does

1. Download apo / fragment (and inhibitor) structures from ISDA.
2. Superimpose on the reference (default 5R8T) by matched C-alpha atoms; keep waters within
   8 Å of the site centre (mean of HIS41/CYS145 C-alpha) that pass the surface-clearance and
   H-bond filters.
3. Complete-linkage clustering (2.2 Å); keep clusters seen in >= N unique structures
   (27 of 173 in the paper, scaled for smaller sets); annotate each from the fragment atoms that
   overlap it.

Outputs in the output directory: `alignment_report.csv`, `binding_site_waters_aligned.csv` (every water
with its measurements and `rejection_reason`), `binding_site_waters_accepted.csv`,
`extracted_ensemble_waters.pdb`, `water_cluster_sites.pdb`, `water_cluster_occupancy.json`,
`fragment_water_cluster_mapping.csv`, `fragment_ligand_inventory.csv`,
`water_cluster_feature_summary.csv`, `fig_water_clusters.png`, `run_summary.json`,
`download_failures.json` (if any), plus `aligned_structures/` and `superimposed_ensemble.pdb`.

## Things to know

* **Surface filter.** "Clearance" is distance to the nearest surface-residue atom minus its van der
  Waals radius, and must be >= 1.5 Å. A water at the usual 2.7-2.9 Å from a surface backbone O has
  clearance 1.2-1.4 Å and is **rejected**; only waters >= ~3.0 Å from such atoms pass. If few waters
  survive on real data, inspect `rejection_reason` in `binding_site_waters_aligned.csv` and consider
  `--min-surface-distance`.
* **Ligand chemistry.** Fragment feature perception uses the Chemical Component Dictionary
  (RCSB `files.rcsb.org/ligands`) for bond orders -- the only remaining RCSB contact. Override with
  `WATERPHORE_CCD_URL`, or disable with `--no-ccd` / `WATERPHORE_CCD_URL=""` to use RDKit proximity
  bonding (lower confidence; recorded per ligand in `rdkit_annotation_status`).
* **`--illustrative`** runs the original script's demo steps (simulated screening scores, simulated MW
  values, 2D feature presence, bundled SMILES). Outputs go to `illustrative/` with an `ILLUSTRATIVE_`
  prefix. They are not results. Pharmacophore *screening* (FitValue) needs Discovery Studio; feed real
  scores to `enrichment_factor` / `active_hit_rate` / `sklearn.metrics.roc_auc_score`.

## Tests

```bash
pip install -e ".[dev]" && pytest
```

The tests use synthetic structures served from a local HTTP server that mimics the ISDA endpoint
(no network, no real PDB data).
