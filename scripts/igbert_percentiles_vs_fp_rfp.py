"""
Compute empirical percentiles of generated IgBert cosine distances vs FP and vs RFP baselines.

Inputs:
- Baselines: `results/igbert_pair_cosdist.csv` (contains FP and RFP cosine distances, by corrupt_chain)
- Generated: `results/igbert_pair_cosdist_generated.csv` (contains cosine distances for PigGen/Dima, by corrupt_chain)

Output:
- `results/igbert_pair_cosdist_generated_percentiles.csv`

Percentile definition:
- `percentile_vs_fp`: empirical CDF percentile = 100 * P(FP_distance <= score)
- `percentile_vs_rfp`: empirical CDF percentile = 100 * P(RFP_distance <= score)

Interpretation:
- Lower cosine distance means "more similar" to TP.
- So a *lower* percentile means "more similar than most of the baseline distribution".
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _empirical_percentile(sorted_vals: np.ndarray, x: np.ndarray) -> np.ndarray:
    """
    Returns empirical CDF percentile (0..100) using right-inclusive rank:
      p = 100 * (#vals <= x) / n
    """
    if sorted_vals.size == 0:
        raise ValueError("Empty baseline distribution.")
    idx = np.searchsorted(sorted_vals, x, side="right")
    return (idx / sorted_vals.size) * 100.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--baseline-csv",
        type=Path,
        default=Path(
            "/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/igbert_pair_cosdist.csv"
        ),
    )
    p.add_argument(
        "--generated-csv",
        type=Path,
        default=Path(
            "/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/igbert_pair_cosdist_generated.csv"
        ),
    )
    p.add_argument(
        "--out-csv",
        type=Path,
        default=Path(
            "/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/igbert_pair_cosdist_generated_percentiles.csv"
        ),
    )
    p.add_argument(
        "--per-sample-out-csv",
        type=Path,
        default=Path(
            "/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/igbert_pair_cosdist_generated_percentiles_per_sample_best.csv"
        ),
        help="Writes per-(source, corrupt_chain, sample_id) best generation (min cosine_distance).",
    )
    args = p.parse_args()

    base = pd.read_csv(args.baseline_csv, low_memory=False)
    req_base = {"neg_kind", "corrupt_chain", "cosine_distance"}
    missing = req_base - set(base.columns)
    if missing:
        raise ValueError(f"{args.baseline_csv} missing columns {sorted(missing)}; found: {list(base.columns)}")

    gen = pd.read_csv(args.generated_csv, low_memory=False)
    req_gen = {"source", "sample_id", "gen_idx", "corrupt_chain", "cosine_distance"}
    missing = req_gen - set(gen.columns)
    if missing:
        raise ValueError(f"{args.generated_csv} missing columns {sorted(missing)}; found: {list(gen.columns)}")

    # Prepare sorted baselines per (neg_kind, corrupt_chain)
    def sorted_dist(kind: str, chain: str) -> np.ndarray:
        vals = base.loc[(base["neg_kind"] == kind) & (base["corrupt_chain"] == chain), "cosine_distance"].to_numpy()
        vals = vals.astype(float, copy=False)
        vals = vals[np.isfinite(vals)]
        vals.sort()
        return vals

    fp_h = sorted_dist("FP", "heavy")
    fp_l = sorted_dist("FP", "light")
    rfp_h = sorted_dist("RFP", "heavy")
    rfp_l = sorted_dist("RFP", "light")

    gen = gen.copy()
    gen["cosine_distance"] = gen["cosine_distance"].astype(float)

    # Compute percentiles per chain
    for chain, fp_vals, rfp_vals in [
        ("heavy", fp_h, rfp_h),
        ("light", fp_l, rfp_l),
    ]:
        m = gen["corrupt_chain"] == chain
        x = gen.loc[m, "cosine_distance"].to_numpy()
        gen.loc[m, "percentile_vs_fp"] = _empirical_percentile(fp_vals, x)
        gen.loc[m, "percentile_vs_rfp"] = _empirical_percentile(rfp_vals, x)

    # Convenience: "better-than" percent (lower distance is better)
    gen["better_than_fp_pct"] = 100.0 - gen["percentile_vs_fp"]
    gen["better_than_rfp_pct"] = 100.0 - gen["percentile_vs_rfp"]

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    gen.to_csv(args.out_csv, index=False)

    print(f"Wrote: {args.out_csv} ({len(gen)} rows)")
    summary = (
        gen.groupby(["source", "corrupt_chain"])[
            ["cosine_distance", "percentile_vs_fp", "percentile_vs_rfp", "better_than_fp_pct", "better_than_rfp_pct"]
        ]
        .mean(numeric_only=True)
        .reset_index()
    )
    print(summary.to_string(index=False))

    # Per-sample best (min cosine distance) summary, aligned with benchmark-style reporting.
    gcols = ["source", "corrupt_chain", "sample_id"]
    keep = gcols + [
        "gen_idx",
        "gen_seq",
        "cosine_distance",
        "percentile_vs_fp",
        "percentile_vs_rfp",
        "better_than_fp_pct",
        "better_than_rfp_pct",
    ]
    best_idx = gen.groupby(gcols)["cosine_distance"].idxmin()
    per_sample_best = gen.loc[best_idx, keep].sort_values(gcols).reset_index(drop=True)
    per_sample_best.to_csv(args.per_sample_out_csv, index=False)
    print(f"Wrote: {args.per_sample_out_csv} ({len(per_sample_best)} rows)")


if __name__ == "__main__":
    main()


