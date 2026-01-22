#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser(
        description=(
            "Create a single-chain FASTA file (VH-only or VL-only) from a chain_condition_benchmark reference CSV. "
            "Useful as pAbT5 inference input for chain-conditioning."
        )
    )
    p.add_argument("--reference-csv", type=Path, required=True)
    p.add_argument("--out-fasta", type=Path, required=True)
    p.add_argument("--chain", choices=["heavy", "light"], required=True, help="Which chain to export as FASTA records.")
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
    required = ["heavy_seq", "light_seq"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Reference CSV missing required columns {missing}. Found: {list(df.columns)}")

    if args.max_rows and int(args.max_rows) > 0:
        df = df.head(int(args.max_rows)).copy()

    if args.sample_id_col in df.columns:
        sample_ids = pd.to_numeric(df[args.sample_id_col], errors="raise").astype(int).tolist()
    else:
        sample_ids = list(range(len(df)))

    seq_col = "heavy_seq" if args.chain == "heavy" else "light_seq"

    out_fasta = args.out_fasta
    out_fasta.parent.mkdir(parents=True, exist_ok=True)

    with out_fasta.open("w", encoding="utf-8") as f:
        for sid, seq in zip(sample_ids, df[seq_col].astype(str)):
            seq = seq.strip().replace("-", "").replace(" ", "")
            f.write(f">{int(sid)}\n{seq}\n")


if __name__ == "__main__":
    main()


