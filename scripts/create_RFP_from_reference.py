"""
Create RFP (Random False Positive) "query long" CSVs for `chain_condition_benchmark`.

- **RFP**: for each sample_id, generate sequences of the SAME LENGTH as the reference target sequence,
  but filled with random amino acids.

Writes 2 files:
- RFP heavy, RFP light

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


def _make_rfp_long(
    ref: pd.DataFrame,
    *,
    target_col: str,
    n_generations: int,
    seed: int,
    alphabet: str,
) -> pd.DataFrame:
    """
    For each reference sequence, generate n_generations random AA sequences of equal length.
    Output is deterministic given the same seed and input ordering.
    """
    letters = np.array(list(alphabet), dtype="<U1")
    if letters.size == 0:
        raise ValueError("alphabet must contain at least 1 amino acid letter.")

    rng = np.random.default_rng(int(seed))
    rows: list[dict[str, object]] = []

    for sid, ref_seq in zip(ref["sample_id"].tolist(), ref[target_col].tolist()):
        if not ref_seq:
            continue
        if not isinstance(ref_seq, str):
            ref_seq = str(ref_seq)

        L = len(ref_seq)
        if L <= 0:
            continue

        idx = rng.integers(0, letters.size, size=(int(n_generations), int(L)), endpoint=False)
        gen_seqs = ["".join(letters[row]) for row in idx]

        for gi, seq in enumerate(gen_seqs):
            rows.append({"sample_id": int(sid), "gen_idx": int(gi), "gen_seq": seq, "ref_target_seq": ref_seq})

    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--reference-csv",
        type=Path,
        # default=Path("/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/praestituta-congenita_benchmark_100seqs.csv"),
        default=Path("/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/biggest_clusters_bench.csv"),
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        # default=Path("/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/"),
        default=Path("/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/only_big_clusters_bench/"),
    )
    p.add_argument("--n-generations", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--alphabet",
        type=str,
        default="ACDEFGHIKLMNPQRSTVWY",
        help="Amino-acid alphabet used for random generation (default: 20 canonical AAs).",
    )
    args = p.parse_args()

    alphabet = str(args.alphabet).strip().upper()
    if not alphabet:
        raise ValueError("--alphabet must be a non-empty string.")

    ref = pd.read_csv(args.reference_csv, low_memory=False)
    ref = _ensure_sample_id(ref)
    required = ["heavy_seq", "light_seq"]
    missing = [c for c in required if c not in ref.columns]
    if missing:
        raise ValueError(f"Reference CSV missing required columns: {missing}. Found: {list(ref.columns)}")

    ref = ref.copy()
    ref["heavy_seq"] = ref["heavy_seq"].map(norm_seq)
    ref["light_seq"] = ref["light_seq"].map(norm_seq)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = args.reference_csv.stem
    n = int(args.n_generations)

    rfp_heavy = _make_rfp_long(ref, target_col="heavy_seq", n_generations=n, seed=args.seed, alphabet=alphabet)
    rfp_light = _make_rfp_long(ref, target_col="light_seq", n_generations=n, seed=args.seed + 1, alphabet=alphabet)

    rfp_heavy_path = out_dir / f"{stem}_RFP_heavy_{n}x.csv"
    rfp_light_path = out_dir / f"{stem}_RFP_light_{n}x.csv"

    rfp_heavy.to_csv(rfp_heavy_path, index=False)
    rfp_light.to_csv(rfp_light_path, index=False)

    print(f"Wrote: {rfp_heavy_path} ({len(rfp_heavy)} rows)")
    print(f"Wrote: {rfp_light_path} ({len(rfp_light)} rows)")


if __name__ == "__main__":
    main()


