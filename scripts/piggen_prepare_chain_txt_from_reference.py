#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _norm_seq(s: str) -> str:
    return str(s or "").strip().replace("-", "").replace(" ", "")


def main() -> None:
    p = argparse.ArgumentParser(
        description=(
            "Create a single-chain text file (one sequence per line) from a chain_condition_benchmark reference CSV. "
            "Also writes a row_idx->sample_id mapping for converting p-IgGen outputs back into benchmark query_long format."
        )
    )
    p.add_argument("--reference-csv", type=Path, required=True)
    p.add_argument("--out-txt", type=Path, required=True, help="Output text file: one AA sequence per line.")
    p.add_argument(
        "--out-sample-ids-csv",
        type=Path,
        required=True,
        help="Output CSV with columns row_idx,sample_id matching the line order of out-txt.",
    )
    p.add_argument("--chain", choices=["heavy", "light"], required=True, help="Which chain to export.")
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
        help="If present, use this column as sample_id; else fall back to row index.",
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
    seqs = [_norm_seq(s) for s in df[seq_col].astype(str).tolist()]

    out_txt = args.out_txt
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    with out_txt.open("w", encoding="utf-8") as f:
        for s in seqs:
            f.write(s + "\n")

    out_map = args.out_sample_ids_csv
    out_map.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"row_idx": list(range(len(sample_ids))), "sample_id": sample_ids}).to_csv(out_map, index=False)


if __name__ == "__main__":
    main()


