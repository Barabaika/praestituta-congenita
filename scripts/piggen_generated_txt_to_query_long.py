#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import pandas as pd


def _parse_line(raw: str) -> Tuple[int, str]:
    s = raw.strip()
    if not s:
        raise ValueError("Empty line")
    # Expected format from p-IgGen conditional generate: "<row_idx>, <seq>"
    parts = s.split(",", 1)
    if len(parts) != 2:
        raise ValueError(f"Expected '<row_idx>, <seq>' but got: {raw!r}")
    row_idx = int(parts[0].strip())
    seq = parts[1].strip().replace("-", "").replace(" ", "")
    return row_idx, seq


def main() -> None:
    p = argparse.ArgumentParser(
        description="Convert p-IgGen generated txt (<row_idx>, <seq>) into chain_condition_benchmark long-format query CSV."
    )
    p.add_argument("--generated-txt", type=Path, required=True, help="Output file from piggen_generate.")
    p.add_argument(
        "--sample-ids-csv",
        type=Path,
        required=True,
        help="CSV with columns row_idx,sample_id matching the conditioning input order.",
    )
    p.add_argument(
        "--n-generations",
        type=int,
        required=True,
        help="Expected N generations per sample (used for optional sanity checks only).",
    )
    p.add_argument("--out-query-csv", type=Path, required=True)
    p.add_argument(
        "--strict",
        action="store_true",
        default=False,
        help="If set, error if any sample has != n-generations outputs.",
    )
    args = p.parse_args()

    m = pd.read_csv(args.sample_ids_csv, low_memory=False)
    if "row_idx" not in m.columns or "sample_id" not in m.columns:
        raise KeyError(f"Expected columns row_idx,sample_id in {args.sample_ids_csv}")
    row_to_sample = dict(zip(m["row_idx"].astype(int).tolist(), m["sample_id"].astype(int).tolist()))

    rows: List[int] = []
    seqs: List[str] = []
    with args.generated_txt.open("r", encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            r, s = _parse_line(raw)
            rows.append(r)
            seqs.append(s)

    df = pd.DataFrame({"row_idx": rows, "gen_seq": seqs})
    df["sample_id"] = df["row_idx"].map(lambda x: row_to_sample.get(int(x), None))
    if df["sample_id"].isna().any():
        bad = sorted(set(df.loc[df["sample_id"].isna(), "row_idx"].astype(int).tolist()))
        raise ValueError(f"Found row_idx not present in sample-ids-csv: {bad[:20]}{'...' if len(bad) > 20 else ''}")

    # p-IgGen writes outputs grouped by input row (row_idx), in order of generation.
    df["gen_idx"] = df.groupby("sample_id", sort=False).cumcount().astype(int)

    # Optional sanity check against requested n_generations.
    per = df.groupby("sample_id", sort=False)["gen_idx"].max().fillna(-1).astype(int) + 1
    if args.strict and (per != int(args.n_generations)).any():
        bad = per[per != int(args.n_generations)]
        raise ValueError(
            f"Some sample_ids have != n_generations={int(args.n_generations)} outputs. "
            f"Example mismatches: {bad.head(10).to_dict()}"
        )

    out = df[["sample_id", "gen_idx", "gen_seq"]].copy()
    out_path = args.out_query_csv
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)


if __name__ == "__main__":
    main()


