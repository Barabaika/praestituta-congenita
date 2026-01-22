#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser(
        description="Create a paired VH:VL FASTA file from a chain_condition_benchmark reference CSV."
    )
    p.add_argument("--reference-csv", type=Path, required=True)
    p.add_argument("--out-fasta", type=Path, required=True)
    p.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="Optional cap on number of rows to export (0 = no cap).",
    )
    p.add_argument(
        "--sample-id-col",
        type=str,
        default="sample_id",
        help="If present, use this column for FASTA IDs; else fall back to row index.",
    )
    args = p.parse_args()

    df = pd.read_csv(args.reference_csv, low_memory=False)
    for col in ("heavy_seq", "light_seq"):
        if col not in df.columns:
            raise KeyError(f"Reference CSV missing required column {col!r}. Found: {list(df.columns)}")

    if args.max_rows and args.max_rows > 0:
        df = df.head(int(args.max_rows)).copy()

    if args.sample_id_col in df.columns:
        sample_ids = pd.to_numeric(df[args.sample_id_col], errors="raise").astype(int).tolist()
    else:
        sample_ids = list(range(len(df)))

    out_fasta = args.out_fasta
    out_fasta.parent.mkdir(parents=True, exist_ok=True)

    with out_fasta.open("w", encoding="utf-8") as f:
        for sid, h, l in zip(sample_ids, df["heavy_seq"].astype(str), df["light_seq"].astype(str)):
            h = h.strip().replace("-", "")
            l = l.strip().replace("-", "")
            f.write(f">{int(sid)}\n{h}:{l}\n")


if __name__ == "__main__":
    main()


