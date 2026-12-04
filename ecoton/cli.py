"""Command-line interface for running the Ecoton workflow."""

import argparse
import csv
import os
import pickle
import threading
import time
from collections.abc import Mapping
from pathlib import Path

try:
    import psutil
except ImportError:
    psutil = None


def init_runtime_tracking() -> dict:
    return {
        "script_start_perf_counter": time.perf_counter(),
        "script_start_unix": time.time(),
        "steps": {},
        "memory_tracking": {
            "method": (
                "psutil.Process().memory_info().rss"
                if psutil is not None
                else "unavailable (install psutil)"
            )
        },
    }


def run_timed(runtime_tracking, step_name, func, *args, **kwargs):
    """Run a callable and record runtime + RAM usage in runtime_tracking."""
    proc = psutil.Process(os.getpid()) if psutil is not None else None

    mem_before_bytes = None
    mem_after_bytes = None
    mem_delta_bytes = None
    mem_peak_bytes = None

    stop_evt = threading.Event()

    def _sample_peak_memory():
        nonlocal mem_peak_bytes
        while not stop_evt.is_set():
            rss = proc.memory_info().rss
            if mem_peak_bytes is None or rss > mem_peak_bytes:
                mem_peak_bytes = rss
            stop_evt.wait(0.05)

    sampler = None
    if proc is not None:
        mem_before_bytes = proc.memory_info().rss
        mem_peak_bytes = mem_before_bytes
        sampler = threading.Thread(target=_sample_peak_memory, daemon=True)
        sampler.start()

    t0 = time.perf_counter()
    try:
        out = func(*args, **kwargs)
    finally:
        dt = time.perf_counter() - t0
        if proc is not None:
            stop_evt.set()
            if sampler is not None:
                sampler.join(timeout=0.2)
            mem_after_bytes = proc.memory_info().rss
            if mem_peak_bytes is None or mem_after_bytes > mem_peak_bytes:
                mem_peak_bytes = mem_after_bytes
            mem_delta_bytes = mem_after_bytes - mem_before_bytes

    runtime_tracking["steps"][step_name] = {
        "seconds": dt,
        "minutes": dt / 60.0,
        "ram_before_mb": None if mem_before_bytes is None else mem_before_bytes / (1024 ** 2),
        "ram_after_mb": None if mem_after_bytes is None else mem_after_bytes / (1024 ** 2),
        "ram_delta_mb": None if mem_delta_bytes is None else mem_delta_bytes / (1024 ** 2),
        "ram_peak_mb": None if mem_peak_bytes is None else mem_peak_bytes / (1024 ** 2),
    }
    return out


def load_library_size_genes(path):
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as f:
            rows = [row for row in csv.reader(f, strict=True) if row]
        if not rows:
            raise ValueError(f"Library-size gene CSV is empty: {path}")

        headers = {"gene", "genes", "gene_name", "gene_symbol"}
        gene_columns = [i for i, value in enumerate(rows[0]) if value.strip().lower() in headers]
        if gene_columns:
            if len(gene_columns) != 1:
                raise ValueError(f"Library-size gene CSV must have exactly one gene column: {path}")
            gene_column = gene_columns[0]
            width = len(rows[0])
            rows = rows[1:]
        else:
            gene_column = 0
            width = 1
        if any(len(row) != width for row in rows):
            raise ValueError(f"Invalid row width in library-size gene CSV: {path}")
        genes = [row[gene_column].strip() for row in rows]
    else:
        with path.open("rb") as f:
            genes = pickle.load(f)
        if isinstance(genes, (str, bytes, Mapping)):
            raise ValueError(f"Library-size gene pickle must contain a list of gene labels: {path}")
        try:
            genes = list(genes)
        except TypeError as exc:
            raise ValueError(
                f"Library-size gene pickle must contain a list of gene labels: {path}"
            ) from exc

    if not genes or any(not isinstance(gene, str) or not gene.strip() for gene in genes):
        raise ValueError(f"Library-size gene file must contain nonempty gene labels: {path}")
    return genes


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run Ecoton workflow in script mode.")
    parser.add_argument(
        "--transcripts-path",
        type=Path,
        default=Path("../spatial_5k/data/transcripts.parquet"),
        help="Path to transcripts file.",
    )
    parser.add_argument(
        "--transcripts-format",
        type=str,
        choices=["parquet", "csv"],
        default="parquet",
        help="Format of transcripts input file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("processed_data"),
        help="Directory for output artifacts.",
    )
    parser.add_argument("--mode", type=str, default="xenium_5k")
    parser.add_argument("--k", type=int, default=25)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--organism", type=str, default="Human")
    parser.add_argument("--bin-size", type=float, default=8.0)
    parser.add_argument("--smoothing-radius", type=float, default=8.0)
    parser.add_argument("--weight-threshold", type=float, default=0.3)
    parser.add_argument(
        "--normalize-by-library-size",
        action="store_true",
        help="Divide per-bin gene counts by transcript counts before smoothing.",
    )
    parser.add_argument(
        "--library-size-genes",
        nargs="+",
        metavar="GENE_OR_FILE",
        help=(
            "Gene labels or one .csv/.pkl/.pickle file to restrict the library-size "
            "denominator. Requires --normalize-by-library-size."
        ),
    )
    parser.add_argument("--min-points", "--min_points", dest="min_points", type=int, default=3)
    parser.add_argument(
        "--adaptive_min_points",
        type=lambda x: str(x).strip().lower() in ("1", "true", "t", "yes", "y"),
        default=True,
        help="Enable/disable adaptive minimum points in metatranscript binning (true/false).",
    )
    parser.add_argument(
        "--colocalization-response-pkl",
        type=Path,
        default=None,
        help=(
            "Optional path to a precomputed colocalization response pickle. "
            "If provided, this is used instead of running ProcessColocalizationGraph. "
            "The pickle can be either the colocalization_response dict itself or a workflow "
            "pickle containing key 'colocalization_response'."
        ),
    )
    parser.add_argument(
        "--niche-normalization-pkl",
        type=Path,
        default=None,
        help=(
            "Optional path to a pickled niche-map normalization stats dict. "
            "If provided, its pooled mean/std and gene set are used to normalize "
            "single-slice niche maps. The pickle can be either the stats dict itself "
            "or a workflow pickle containing key 'niche_normalization_stats'."
        ),
    )
    parser.add_argument(
        "--save-niche-normalization-pkl",
        type=Path,
        default=None,
        help="Optional path to save the niche-map normalization stats used in this run.",
    )
    parser.add_argument(
        "--save-module-plot",
        action="store_true",
        help="Save selected archetypal module plot to output dir.",
    )
    args = parser.parse_args(argv)
    if args.library_size_genes is not None and not args.normalize_by_library_size:
        parser.error("--library-size-genes requires --normalize-by-library-size")
    if args.library_size_genes is not None:
        files = [
            Path(value) for value in args.library_size_genes
            if Path(value).suffix.lower() in {".csv", ".pkl", ".pickle"}
        ]
        if files:
            if len(args.library_size_genes) != 1:
                parser.error("--library-size-genes accepts either gene labels or one file, not both")
            args.library_size_genes = load_library_size_genes(files[0])
    return args


def run_workflow(args):
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    from .analytic_metatranscripts import analytic_null_metatranscripts
    from .compute_metatranscripts import (
        ComputeMetatranscripts, prepare_transcripts, select_niche_map_transcripts,
    )
    from .compute_niche_maps import create_niche_maps_by_archetype_all_at_once
    from .plot_colocalization_modules import plot_modules
    from .process_colocalization_graph import ProcessColocalizationGraph

    args.output_dir.mkdir(exist_ok=True, parents=True)

    runtime_tracking = init_runtime_tracking()

    print(f"Loading transcripts: {args.transcripts_path}")
    if args.transcripts_format == "parquet":
        load_step = "load_transcripts_parquet"
        load_fn = pd.read_parquet
    else:
        load_step = "load_transcripts_csv"
        load_fn = pd.read_csv

    transcripts_df = run_timed(
        runtime_tracking,
        load_step,
        load_fn,
        args.transcripts_path,
    )

    if args.colocalization_response_pkl is None:
        print("Computing metatranscripts")
        results = run_timed(
            runtime_tracking,
            "compute_metatranscripts",
            ComputeMetatranscripts,
            transcripts_df,
            mode=args.mode,
            min_points=args.min_points,
            adaptive_min_points=args.adaptive_min_points,
        )
        del transcripts_df

        print("Computing analytic null metatranscripts")
        analytic_response = run_timed(
            runtime_tracking,
            "analytic_null_metatranscripts",
            analytic_null_metatranscripts,
            results["metatranscripts"],
            gene_col_meta=results["gene_name"],
            verbose=True,
        )

        print("Processing colocalization graph")
        colocalization_response = run_timed(
            runtime_tracking,
            "process_colocalization_graph",
            ProcessColocalizationGraph,
            G_ig=analytic_response[2],
            K=args.k,
            seed=args.seed,
            run_enrich=True,
            organism=args.organism,
        )
    else:
        print("Preparing transcripts (skipping ComputeMetatranscripts)")
        results = run_timed(
            runtime_tracking,
            "prepare_transcripts",
            prepare_transcripts,
            transcripts_df,
            mode=args.mode,
        )
        del transcripts_df

        analytic_response = None

        print(f"Loading custom colocalization response: {args.colocalization_response_pkl}")
        with args.colocalization_response_pkl.open("rb") as f:
            loaded = pickle.load(f)

        if isinstance(loaded, dict) and "W_df" in loaded:
            colocalization_response = loaded
        elif (
            isinstance(loaded, dict)
            and "colocalization_response" in loaded
            and isinstance(loaded["colocalization_response"], dict)
        ):
            colocalization_response = loaded["colocalization_response"]
        else:
            raise ValueError(
                "Invalid --colocalization-response-pkl contents. Expected either a dict with key 'W_df' "
                "or a workflow dict containing 'colocalization_response' with key 'W_df'."
            )

        if "W_df" not in colocalization_response:
            raise ValueError("Loaded colocalization_response is missing required key 'W_df'.")

    if args.save_module_plot and analytic_response is not None:
        print("Saving module plot")
        module_labels = np.arange(args.k).astype(str).tolist()
        nums = list(range(args.k))
        ax = plot_modules(
            analytic_response[2],
            module_labels,
            nums,
            title="Selected Archetypal Modules",
        )
        fig = ax.figure
        fig.savefig(args.output_dir / "selected_archetypal_modules.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    elif args.save_module_plot and analytic_response is None:
        print(
            "Skipping module plot: --colocalization-response-pkl was provided, "
            "so analytic graph was not computed in this run."
        )

    transcripts = select_niche_map_transcripts(results, args.normalize_by_library_size)
    coords = transcripts[[results["x_coord"], results["y_coord"]]].values.astype(np.float32)
    gene_labels = transcripts[results["gene_name"]].values
    W_df = colocalization_response["W_df"]

    niche_normalization_stats = None
    if args.niche_normalization_pkl is not None:
        print(f"Loading niche normalization stats: {args.niche_normalization_pkl}")
        with args.niche_normalization_pkl.open("rb") as f:
            loaded = pickle.load(f)

        if isinstance(loaded, dict) and all(key in loaded for key in ("genes_use", "mean_g", "std_g")):
            niche_normalization_stats = loaded
        elif (
            isinstance(loaded, dict)
            and "niche_normalization_stats" in loaded
            and isinstance(loaded["niche_normalization_stats"], dict)
        ):
            niche_normalization_stats = loaded["niche_normalization_stats"]
        else:
            raise ValueError(
                "Invalid --niche-normalization-pkl contents. Expected either a stats dict with keys "
                "'genes_use', 'mean_g', 'std_g' or a workflow dict containing 'niche_normalization_stats'."
            )

    print("Creating niche maps")
    need_niche_stats = (args.niche_normalization_pkl is not None) or (args.save_niche_normalization_pkl is not None)
    niche_map_result = run_timed(
        runtime_tracking,
        "create_niche_maps_by_archetype_all_at_once",
        create_niche_maps_by_archetype_all_at_once,
        coords=coords,
        gene_labels=gene_labels,
        W=W_df,
        bin_size=args.bin_size,
        smoothing_radius=args.smoothing_radius,
        weight_threshold=args.weight_threshold,
        normalization_stats=niche_normalization_stats,
        return_stats=need_niche_stats,
        normalize_by_library_size=args.normalize_by_library_size,
        library_size_genes=args.library_size_genes,
    )
    if need_niche_stats:
        niche_maps, niche_normalization_stats_used = niche_map_result
    else:
        niche_maps = niche_map_result
        niche_normalization_stats_used = None

    runtime_tracking["total_seconds_through_niche_maps"] = (
        time.perf_counter() - runtime_tracking["script_start_perf_counter"]
    )
    runtime_tracking["total_minutes_through_niche_maps"] = (
        runtime_tracking["total_seconds_through_niche_maps"] / 60.0
    )

    workflow_out = {
        "results": results,
        "analytic_response": analytic_response,
        "colocalization_response": colocalization_response,
        "niche_maps": niche_maps,
        "niche_map_uses_all_transcripts": args.normalize_by_library_size,
        "niche_normalization_stats": niche_normalization_stats_used,
    }

    workflow_pickle = args.output_dir / "workflow.pkl"
    runtime_pickle = args.output_dir / "runtime_tracking.pkl"

    print(f"Pickling workflow outputs: {workflow_pickle}")
    with workflow_pickle.open("wb") as f:
        pickle.dump(workflow_out, f)

    if args.save_niche_normalization_pkl is not None:
        if niche_normalization_stats_used is None:
            raise ValueError("No niche normalization stats were available to save.")
        print(f"Pickling niche normalization stats: {args.save_niche_normalization_pkl}")
        args.save_niche_normalization_pkl.parent.mkdir(exist_ok=True, parents=True)
        with args.save_niche_normalization_pkl.open("wb") as f:
            pickle.dump(niche_normalization_stats_used, f)

    print(f"Pickling runtime tracking: {runtime_pickle}")
    with runtime_pickle.open("wb") as f:
        pickle.dump(runtime_tracking, f)

    print("Done")
    return workflow_out, runtime_tracking


def main(argv=None):
    args = parse_args(argv)
    run_workflow(args)
