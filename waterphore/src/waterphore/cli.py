"""Command-line interface: ``waterphore search | fetch | run | view``."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .isda import ISDAClient, ISDADownloadError


def _client(args) -> ISDAClient:
    return ISDAClient(url_template=args.isda_url, cache_dir=args.cache_dir,
                      local_dir=args.local_dir, verify=False if args.no_ssl_verify else None)


def _add_source_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("structure source (ISDA)")
    g.add_argument("--isda-url", metavar="TEMPLATE",
                   help="download URL template containing {pdb_id} and {ext} "
                        "(default: $WATERPHORE_ISDA_URL, then the built-in ISDA URL)")
    g.add_argument("--cache-dir", help="structure cache (default: $WATERPHORE_CACHE or ~/.cache/waterphore)")
    g.add_argument("--local-dir", help="directory of pre-downloaded <ID>.cif files, used before the network")
    g.add_argument("--no-ssl-verify", action="store_true",
                   help="do not verify the ISDA server's TLS certificate (or set WATERPHORE_ISDA_VERIFY=0)")


def _cmd_fetch(args) -> int:
    ids: List[str] = list(args.ids)
    if args.ids_file:
        ids += [ln.split("#")[0].strip() for ln in Path(args.ids_file).read_text().splitlines()
                if ln.split("#")[0].strip()]
    if not ids:
        print("No PDB ids given.", file=sys.stderr)
        return 2
    results = _client(args).download_many(ids, workers=args.workers, force=args.force)
    bad = {k: v for k, v in results.items() if isinstance(v, ISDADownloadError)}
    for k, v in results.items():
        print(f"{k}\t{'FAILED: ' + str(v) if k in bad else v}")
    return 1 if bad else 0


def _cmd_search(args) -> int:
    from .search import (ISDASearchError, filter_api_data, get_all_api_data, structure_ids_from_records,
                         write_structure_list)
    try:
        records = get_all_api_data(args.query, args.search_type, per_page=args.per_page, api_base=args.search_url,
                                   verify=False if args.no_ssl_verify else None, delay=args.delay,
                                   verbose=not args.quiet)
        df = filter_api_data(records, organism_query=args.organism, method_query=args.method,
                             max_resolution=args.max_resolution)
        print(f"{len(records)} records fetched, {len(df)} after filtering")
        if args.classify_apo and len(df):
            from .search import annotate_ligand_status
            df = annotate_ligand_status(df, args.ligand_column, args.buffer_molecules)
            n = df["ligand_status"].value_counts()
            print(f"ligand status: apo={int(n.get('apo', 0))}  ligand-bound={int(n.get('ligand', 0))}  "
                  f"unknown={int(n.get('unknown', 0))}")
            df["class"] = df["ligand_status"].map({"apo": "apo"}).fillna("")
        if args.output:
            df.to_csv(args.output, index=False)
            print(f"records -> {args.output}")
        if args.structure_list:
            path = write_structure_list(df, args.structure_list, args.id_column, args.default_class,
                                        class_column="class" if args.classify_apo and len(df) else None)
            print(f"structure list -> {path}" + ("" if args.default_class else "  (fill in the 'class' column)"))
        elif len(df):
            ids = structure_ids_from_records(df, args.id_column)
            print(f"{len(ids)} ids: " + ", ".join(ids[:20]) + (" ..." if len(ids) > 20 else ""))
    except ISDASearchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_view(args) -> int:
    from . import viewer
    out = Path(args.output_dir)
    ref, hl = args.reference, tuple(args.highlight or ())
    specs = [("sites", lambda: viewer.view_sites(out, ref, waters="none", highlight_residues=hl)),
             ("sites_water_cloud", lambda: viewer.view_sites(out, ref, waters="by_cluster", max_waters=args.max_waters,
                                                             highlight_residues=hl)),
             ("fragments", lambda: viewer.view_fragments(out, ref, max_structures=args.max_structures, highlight_residues=hl)),
             ("alignment_overlay", lambda: viewer.view_ensemble_overlay(out, ref, max_structures=args.max_structures))]
    made = []
    try:
        for name, make in specs:
            try:
                made.append(make().save_html(out / "views" / f"{name}.html"))
                print(f"wrote {made[-1]}")
            except FileNotFoundError as exc:
                print(f"skipped {name}: {exc}")
    except ImportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not made:
        print("error: no views could be written (is this a waterphore output directory?)", file=sys.stderr)
        return 1
    return 0


def _cmd_run(args) -> int:
    from .pipeline import run_pipeline
    try:
        run_pipeline(
            structure_list=args.structure_list, min_occupancy=args.min_occupancy,
            output_dir=args.output_dir, download_delay=args.download_delay,
            client=_client(args), reference_pdb=args.reference,
            reference_chain=args.reference_chain,
            binding_site_center=args.binding_site_center, radius_angstrom=args.radius,
            min_surface_distance=args.min_surface_distance,
            hbond_max_distance=args.hbond_max_distance, cluster_cutoff=args.cluster_cutoff,
            displacement_cutoff=args.displacement_cutoff, contact_cutoff=args.contact_cutoff,
            use_ccd=not args.no_ccd, fetch_inhibitors=not args.skip_inhibitors,
            illustrative=args.illustrative, verbose=not args.quiet)
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="waterphore", description=__doc__.splitlines()[0])
    ap.add_argument("--version", action="version", version=f"waterphore {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    f = sub.add_parser("fetch", help="download structures from ISDA into the cache")
    f.add_argument("ids", nargs="*", help="PDB ids")
    f.add_argument("--ids-file", help="text file with one PDB id per line (# comments allowed)")
    f.add_argument("--workers", type=int, default=4)
    f.add_argument("--force", action="store_true", help="re-download even if cached")
    _add_source_args(f)
    f.set_defaults(func=_cmd_fetch)

    s = sub.add_parser("search", help="search ISDA and filter the records")
    s.add_argument("query", help="search term")
    s.add_argument("--search-type", default="author_name", help="ISDA search type (default author_name)")
    s.add_argument("--organism", help="keep records whose Organism contains this text")
    s.add_argument("--method", help="keep records whose method contains this text, e.g. 'x-ray'")
    s.add_argument("--max-resolution", type=float, help="keep records with Resolution <= this (Å)")
    s.add_argument("--per-page", type=int, default=1000)
    s.add_argument("--delay", type=float, default=0.5, help="seconds between pages (default 0.5)")
    s.add_argument("--search-url", help="search endpoint (default: $WATERPHORE_ISDA_SEARCH_URL, then the ISDA URL)")
    s.add_argument("--id-column", help="column holding the PDB id (default: auto-detect)")
    s.add_argument("-o", "--output", help="write the filtered records to this CSV")
    s.add_argument("--structure-list", help="write a pdb_id,class CSV for 'waterphore run'")
    s.add_argument("--default-class", choices=["apo", "fragment", "inhibitor"],
                   help="class to put in every row of --structure-list (default: blank, fill in by hand)")
    s.add_argument("--classify-apo", action="store_true",
                   help="flag records with no ligand (or only buffer molecules) as apo; with --structure-list "
                        "those rows get class=apo and the others stay blank")
    s.add_argument("--ligand-column", default="Ligand", help="record field listing bound ligands (default Ligand)")
    s.add_argument("--buffer-molecules", nargs="+", metavar="CODE",
                   help="replace the default buffer/additive set used for apo detection")
    s.add_argument("--no-ssl-verify", action="store_true", help="do not verify the TLS certificate")
    s.add_argument("--quiet", action="store_true")
    s.set_defaults(func=_cmd_search)

    v = sub.add_parser("view", help="write standalone 3D HTML views (MolViewSpec/Mol*) of a run's output PDB files")
    v.add_argument("output_dir", help="output directory of 'waterphore run' (or of the notebook)")
    v.add_argument("--reference", default="5R8T", help="reference PDB id used for the run (default 5R8T)")
    v.add_argument("--highlight", type=int, nargs="*", metavar="RESNUM", help="residue numbers to show as sticks, e.g. 41 145")
    v.add_argument("--max-waters", type=int, default=3000, help="water-cloud points drawn at most (default 3000)")
    v.add_argument("--max-structures", type=int, default=25, help="fragments / overlaid structures drawn at most (default 25)")
    v.set_defaults(func=_cmd_view)

    r = sub.add_parser("run", help="run the full Waterphore workflow")
    r.add_argument("--structure-list", help="CSV with columns pdb_id,class (apo|fragment|inhibitor); "
                                            "default: small built-in demonstration lists")
    r.add_argument("-o", "--output-dir", default="waterphore_results")
    r.add_argument("--reference", default="5R8T", help="reference PDB id for alignment (default 5R8T)")
    r.add_argument("--reference-chain", help="protein chain to use (default: longest)")
    r.add_argument("--min-occupancy", type=int,
                   help="min. unique structures per water cluster (default: 27 of 173, scaled for smaller sets)")
    r.add_argument("--binding-site-center", type=float, nargs=3, metavar=("X", "Y", "Z"),
                   help="site centre in the reference frame (default: mean of HIS41/CYS145 C-alpha)")
    r.add_argument("--radius", type=float, default=8.0, help="binding-site radius in Å (default 8.0)")
    r.add_argument("--min-surface-distance", type=float, default=1.5)
    r.add_argument("--hbond-max-distance", type=float, default=3.5)
    r.add_argument("--cluster-cutoff", type=float, default=2.2)
    r.add_argument("--displacement-cutoff", type=float, default=2.5)
    r.add_argument("--contact-cutoff", type=float, default=4.0)
    r.add_argument("--download-delay", type=float, default=0.25,
                   help="seconds to wait after each uncached download (default 0.25)")
    r.add_argument("--no-ccd", action="store_true",
                   help="skip the Chemical Component Dictionary lookup (RCSB) and annotate "
                        "fragments from coordinates only")
    r.add_argument("--skip-inhibitors", action="store_true",
                   help="do not download the inhibitor-bound validation structures")
    r.add_argument("--illustrative", action="store_true",
                   help="also run the synthetic/illustrative demo steps (outputs prefixed ILLUSTRATIVE_)")
    r.add_argument("--quiet", action="store_true")
    _add_source_args(r)
    r.set_defaults(func=_cmd_run)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
