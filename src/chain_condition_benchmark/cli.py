from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from .io import maybe_read_json
from .runner import BenchmarkRunner
from .types import BenchmarkConfig, BenchmarkRunArgs


def _default_config_path() -> Path:
    # Prefer repo-local configs/default.json when running from the repo root.
    return Path("configs/default.json")


def main(argv: Optional[list[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Praestituta Congenita — benchmark chain conditioning generations.")
    p.add_argument(
        "--reference-csv",
        type=Path,
        default=Path("/workspace-SR006.nfs3/oas_paired/chain_cond_benchmark.csv"),
        help="Reference CSV with columns heavy_seq, light_seq, species (+ optional sample_id).",
    )
    p.add_argument("--query-csv", type=Path, required=True, help="Query CSV (long format).")
    p.add_argument("--n-generations", type=int, required=True, help="N generations per sample to evaluate.")
    p.add_argument("--target-chain", choices=["heavy", "light"], required=True, help="Which chain is generated.")
    p.add_argument(
        "--species-class",
        type=str,
        default="all",
        help="Filter reference by species: all|human|nonhuman|comma-separated list (exact match).",
    )
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory.")

    p.add_argument("--sample-id-col", type=str, default="sample_id", help="Sample id column in query CSV.")
    p.add_argument("--long-gen-idx-col", type=str, default="gen_idx", help="gen_idx column for long format.")
    p.add_argument("--long-seq-col", type=str, default="gen_seq", help="Sequence column for long format.")
    p.add_argument(
        "--light-type-col",
        type=str,
        default="light_chain_type",
        help="If present in query, use this light chain type for ImmunoMatch; else infer via ANARCI when possible.",
    )
    p.add_argument(
        "--add-light-type",
        action="store_true",
        default=False,
        help="If light type column is missing, add it via ANARCI.",
    )
    p.add_argument(
        "--immunomatch-fp-csv",
        type=Path,
        default=None,
        help=(
            "Optional FP (negative/background) per-generation CSV used to compute immunomatch percentiles "
            "(expects columns: sample_id, immunomatch_score). If omitted, the metric will try a repo-local "
            "default under results/pc_bench_v2/FP/FP_{heavy,light}.csv."
        ),
    )
    p.add_argument(
        "--config",
        type=Path,
        default=_default_config_path(),
        help="Benchmark config JSON with list of metrics (default: configs/default.json).",
    )
    p.add_argument(
        "--summary-aggregation",
        choices=["mean", "min", "max"],
        default="mean",
        help="Aggregation method for summary.json across per-sample columns.",
    )

    args = p.parse_args(argv)

    cfg_raw = maybe_read_json(args.config)
    if cfg_raw is None:
        cfg = BenchmarkConfig(metrics=[])
    else:
        cfg = BenchmarkConfig.from_dict(cfg_raw)

    run_args = BenchmarkRunArgs(
        reference_csv=args.reference_csv,
        query_csv=args.query_csv,
        out_dir=args.out_dir,
        n_generations=int(args.n_generations),
        target_chain=str(args.target_chain),
        species_class=str(args.species_class),
        sample_id_col=str(args.sample_id_col),
        long_gen_idx_col=str(args.long_gen_idx_col),
        long_seq_col=str(args.long_seq_col),
        light_type_col=str(args.light_type_col),
        summary_aggregation=str(args.summary_aggregation),
        add_light_type=args.add_light_type,
        immunomatch_fp_csv=args.immunomatch_fp_csv,
    )

    runner = BenchmarkRunner(cfg)
    outputs = runner.run(run_args)

    metrics = [m.name for m in cfg.metrics]
    print(f"Metrics: {', '.join(metrics) if metrics else '(none)'}")
    print(f"Wrote: {outputs.per_generation_csv}")
    print(f"Wrote: {outputs.per_sample_csv}")
    print(f"Wrote: {outputs.summary_json}")


