from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .io import ensure_out_dir, load_query_long, load_reference
from .registry import build_metric
from .reporting import compute_per_sample_best_worst, write_per_generation, write_summary_json
from .types import BenchmarkConfig, BenchmarkContext, BenchmarkRunArgs
from .utils import parse_species_filter
from .validation import validate_joined, validate_query_long, validate_reference


@dataclass(frozen=True)
class BenchmarkOutputs:
    per_generation_csv: Path
    per_sample_csv: Path
    summary_json: Path
    metric_notes: Dict[str, Any]


class BenchmarkRunner:
    def __init__(self, config: BenchmarkConfig):
        self.config = config

    def run(self, args: BenchmarkRunArgs) -> BenchmarkOutputs:
        out_dir = ensure_out_dir(args.out_dir)

        ref = load_reference(args.reference_csv)
        vref = validate_reference(ref)
        if not vref.ok:
            raise ValueError("Reference validation failed:\n- " + "\n- ".join(vref.errors))

        # Filter reference by species
        filt = parse_species_filter(args.species_class)
        if args.species_class.strip().lower() == "nonhuman":
            ref = ref[ref["species"] != "human"].copy()
        elif filt is not None:
            ref = ref[ref["species"].isin(filt)].copy()

        q_long = load_query_long(
            args.query_csv,
            n_generations=int(args.n_generations),
            sample_id_col=str(args.sample_id_col),
            long_gen_idx_col=str(args.long_gen_idx_col),
            long_seq_col=str(args.long_seq_col),
        )
        vq = validate_query_long(q_long)
        if not vq.ok:
            raise ValueError("Query validation failed:\n- " + "\n- ".join(vq.errors))

        df = q_long.merge(ref[["sample_id", "heavy_seq", "light_seq", "species"]], on="sample_id", how="inner")
        if df.empty:
            raise ValueError("No overlapping sample_id between query and reference after filtering.")

        if args.target_chain == "heavy":
            df["ref_target_seq"] = df["heavy_seq"]
            df["cond_seq"] = df["light_seq"]
        elif args.target_chain == "light":
            df["ref_target_seq"] = df["light_seq"]
            df["cond_seq"] = df["heavy_seq"]
        else:
            raise ValueError(f"target_chain must be 'heavy' or 'light', got {args.target_chain!r}")

        vj = validate_joined(df)
        if not vj.ok:
            raise ValueError("Joined dataframe validation failed:\n- " + "\n- ".join(vj.errors))

        ctx = BenchmarkContext(args=args)
        metric_notes: Dict[str, Any] = {}

        # Apply metrics in config order
        for spec in self.config.metrics:
            metric = build_metric(spec.name, spec.options)
            res = metric.apply(df, ctx)
            metric_notes[metric.name] = res.notes

        # Output columns (keep same core set as the original script)
        base_cols = ["sample_id", "gen_idx", "species", "gen_seq", "ref_target_seq"]
        metric_cols = [c for c in df.columns if c not in (base_cols + ["heavy_seq", "light_seq", "cond_seq"])]
        df_out = df[base_cols + metric_cols].copy()

        per_gen_path = write_per_generation(df_out, out_dir)

        per_sample = compute_per_sample_best_worst(df_out)
        per_sample_path = out_dir / "per_sample_best_worst.csv"
        per_sample.to_csv(per_sample_path, index=False)

        summary_path = write_summary_json(
            per_generation=df_out,
            out_dir=out_dir,
            metrics=[spec.name for spec in self.config.metrics],
            target_chain=str(args.target_chain),
            n_generations=int(args.n_generations),
            species_filter=str(args.species_class),
            aggregation=str(args.summary_aggregation),
        )

        return BenchmarkOutputs(
            per_generation_csv=per_gen_path,
            per_sample_csv=per_sample_path,
            summary_json=summary_path,
            metric_notes=metric_notes,
        )


