"""
Create TP/FP "query long" CSVs for `chain_condition_benchmark`.

- **TP**: repeats the reference target sequence as-is for each sample_id.
- **FP**: uses a pool of other sequences (from a larger paired dataset) that are NOT present in the
  reference set for that chain.

Writes 4 files:
- TP heavy, TP light, FP heavy, FP light

The benchmark expects query long format with at least: `sample_id, gen_idx, gen_seq`.
Extra columns are allowed.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def norm_seq(x: object) -> Optional[str]:
    if x is None:
        return None
    if isinstance(x, float) and math.isnan(x):
        return None
    s = str(x).strip().upper()
    if not s or s in {"NAN", "NONE"}:
        return None
    s = re.sub(r"\s+", "", s)
    return s or None


def maybe_drop_unnamed_index_cols(df: pd.DataFrame) -> pd.DataFrame:
    drop = [c for c in df.columns if str(c).startswith("Unnamed:")]
    return df.drop(columns=drop) if drop else df


def _ensure_sample_id(ref: pd.DataFrame) -> pd.DataFrame:
    ref = ref.copy()
    if "sample_id" in ref.columns:
        ref["sample_id"] = pd.to_numeric(ref["sample_id"], errors="raise").astype(int)
        return ref

    unnamed = [c for c in ref.columns if str(c).startswith("Unnamed:")]
    if len(unnamed) == 1:
        cand = pd.to_numeric(ref[unnamed[0]], errors="coerce")
        if cand.notna().all():
            ref["sample_id"] = cand.astype(int)
            ref = ref.drop(columns=[unnamed[0]])
            return ref

    ref["sample_id"] = ref.index.astype(int)
    return maybe_drop_unnamed_index_cols(ref)


def _build_pool(all_seqs: pd.DataFrame, *, seq_col: str, exclude: set[str]) -> np.ndarray:
    if seq_col not in all_seqs.columns:
        raise ValueError(f"all_seqs CSV missing {seq_col!r}. Found: {list(all_seqs.columns)}")
    pool = all_seqs[seq_col].map(norm_seq).dropna().astype(str)
    pool = pool[~pool.isin(exclude)]
    # Deduplicate pool to avoid degenerate sampling.
    pool = pool.drop_duplicates()
    arr = pool.to_numpy()
    if arr.size == 0:
        raise ValueError(f"Empty pool for {seq_col!r} after excluding reference sequences.")
    return arr


def _make_tp_long(ref: pd.DataFrame, *, target_col: str, n_generations: int) -> pd.DataFrame:
    rows = []
    for sid, seq in zip(ref["sample_id"].tolist(), ref[target_col].tolist()):
        if not seq:
            continue
        for gi in range(n_generations):
            rows.append({"sample_id": int(sid), "gen_idx": int(gi), "gen_seq": seq, "ref_target_seq": seq})
    return pd.DataFrame(rows)


def _make_fp_long(
    ref: pd.DataFrame,
    *,
    target_col: str,
    pool: np.ndarray,
    n_generations: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(int(seed))
    rows = []

    # Deterministic per-sample RNG by "jumping" the global RNG.
    # (Keeps output stable given the same seed + input ordering.)
    for sid, ref_seq in zip(ref["sample_id"].tolist(), ref[target_col].tolist()):
        if not ref_seq:
            continue

        if pool.size >= n_generations:
            chosen = rng.choice(pool, size=int(n_generations), replace=False)
        else:
            chosen = rng.choice(pool, size=int(n_generations), replace=True)

        # Safety: if the reference sequence somehow survived exclusion, fix it.
        if isinstance(ref_seq, str):
            bad = chosen == ref_seq
            if np.any(bad):
                # re-draw offending positions with replacement
                chosen = chosen.copy()
                chosen[bad] = rng.choice(pool, size=int(np.sum(bad)), replace=True)

        for gi, seq in enumerate(chosen.tolist()):
            rows.append({"sample_id": int(sid), "gen_idx": int(gi), "gen_seq": seq, "ref_target_seq": ref_seq})

    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--reference-csv",
        type=Path,
        # default=Path("/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/praestituta-congenita_benchmark_100seqs.csv"),
        # default=Path("/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/biggest_clusters_bench.csv"),
        default=Path("/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/pc_bench_from_dima_test.csv"),
        
    )
    p.add_argument(
        "--all-seqs-csv",
        type=Path,
        default=Path("/workspace-SR006.nfs3/oas_paired/oas_paired_22_12_2025_filtered.csv"),
        # default=Path("/workspace-SR006.nfs3/oas_paired/praestituta-congenita_benchmark.csv"),
        help="Large paired dataset used as an FP pool.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        # default=Path("/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/"),
        # default=Path("/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/only_big_clusters_bench"),
        default=Path("/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/pc_bench_from_dima_test"),

    )
    p.add_argument("--n-generations", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    ref = pd.read_csv(args.reference_csv, low_memory=False)
    ref = _ensure_sample_id(ref)
    required = ["heavy_seq", "light_seq"]
    missing = [c for c in required if c not in ref.columns]
    if missing:
        raise ValueError(f"Reference CSV missing required columns: {missing}. Found: {list(ref.columns)}")

    ref = ref.copy()
    ref["heavy_seq"] = ref["heavy_seq"].map(norm_seq)
    ref["light_seq"] = ref["light_seq"].map(norm_seq)

    all_seqs = pd.read_csv(args.all_seqs_csv, low_memory=False)
    all_seqs = maybe_drop_unnamed_index_cols(all_seqs)
    if "heavy_seq" not in all_seqs.columns or "light_seq" not in all_seqs.columns:
        raise ValueError(f"all_seqs CSV must include 'heavy_seq' and 'light_seq'. Found: {list(all_seqs.columns)}")

    ref_heavy = set(ref["heavy_seq"].dropna().astype(str).tolist())
    ref_light = set(ref["light_seq"].dropna().astype(str).tolist())

    all_seqs = all_seqs.copy()
    all_seqs["heavy_seq"] = all_seqs["heavy_seq"].map(norm_seq)
    all_seqs["light_seq"] = all_seqs["light_seq"].map(norm_seq)
    # Drop any paired sequences that overlap the benchmark references.
    all_seqs = all_seqs[
        ~all_seqs["heavy_seq"].isin(ref_heavy) & ~all_seqs["light_seq"].isin(ref_light)
    ]
    heavy_pool = _build_pool(all_seqs, seq_col="heavy_seq", exclude=ref_heavy)
    light_pool = _build_pool(all_seqs, seq_col="light_seq", exclude=ref_light)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = args.reference_csv.stem
    n = int(args.n_generations)

    tp_heavy = _make_tp_long(ref, target_col="heavy_seq", n_generations=n)
    tp_light = _make_tp_long(ref, target_col="light_seq", n_generations=n)
    fp_heavy = _make_fp_long(ref, target_col="heavy_seq", pool=heavy_pool, n_generations=n, seed=args.seed)
    fp_light = _make_fp_long(ref, target_col="light_seq", pool=light_pool, n_generations=n, seed=args.seed + 1)

    tp_heavy_path = out_dir / f"{stem}_TP_heavy_{n}x.csv"
    tp_light_path = out_dir / f"{stem}_TP_light_{n}x.csv"
    fp_heavy_path = out_dir / f"{stem}_FP_heavy_{n}x.csv"
    fp_light_path = out_dir / f"{stem}_FP_light_{n}x.csv"

    tp_heavy.to_csv(tp_heavy_path, index=False)
    tp_light.to_csv(tp_light_path, index=False)
    fp_heavy.to_csv(fp_heavy_path, index=False)
    fp_light.to_csv(fp_light_path, index=False)

    print(f"Wrote: {tp_heavy_path} ({len(tp_heavy)} rows)")
    print(f"Wrote: {tp_light_path} ({len(tp_light)} rows)")
    print(f"Wrote: {fp_heavy_path} ({len(fp_heavy)} rows)")
    print(f"Wrote: {fp_light_path} ({len(fp_light)} rows)")


if __name__ == "__main__":
    main()
