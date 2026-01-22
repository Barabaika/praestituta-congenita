#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import pandas as pd


H_ORDER = ["H-fwr1", "H-cdr1", "H-fwr2", "H-cdr2", "H-fwr3", "H-cdr3", "H-fwr4"]
L_ORDER = ["L-fwr1", "L-cdr1", "L-fwr2", "L-cdr2", "L-fwr3", "L-cdr3", "L-fwr4"]


def _join_regions(region_dict: Dict[str, str], *, chain: str) -> str:
    order = H_ORDER if chain == "heavy" else L_ORDER
    parts: List[str] = []
    for k in order:
        v = str(region_dict.get(k, "") or "")
        parts.append(v)
    return "".join(parts).replace("-", "")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Convert IgCraft inpaint output JSON into chain_condition_benchmark long-format query CSV."
    )
    p.add_argument("--inpaint-json", type=Path, required=True)
    p.add_argument("--inpaint-input-csv", type=Path, required=True, help="CSV used as sequences_csv for IgCraft.")
    p.add_argument("--target-chain", choices=["heavy", "light"], required=True)
    p.add_argument("--gen-idx", type=int, required=True)
    p.add_argument("--out-query-csv", type=Path, required=True)
    p.add_argument(
        "--region-key",
        type=str,
        required=True,
        help="Exact region key used by IgCraft (without the '-inpaint' suffix).",
    )
    p.add_argument(
        "--sample-id-col",
        type=str,
        default="sequence_id",
        help="Column in inpaint-input CSV to use as sample_id (default: sequence_id).",
    )
    args = p.parse_args()

    # Load sample ids from the inpainting input CSV (fasta_to_csv.py uses `sequence_id`).
    inp = pd.read_csv(args.inpaint_input_csv, low_memory=False)
    if args.sample_id_col in inp.columns:
        sample_ids = pd.to_numeric(inp[args.sample_id_col], errors="raise").astype(int).tolist()
    else:
        sample_ids = list(range(len(inp)))

    # IgCraft writes JSON list of dicts (one per input row).
    inpaint = pd.read_json(args.inpaint_json)
    if len(inpaint) != len(sample_ids):
        raise ValueError(
            f"Row mismatch: inpaint-json has {len(inpaint)} rows but inpaint-input-csv has {len(sample_ids)} rows."
        )

    col = f"{args.region_key}-inpaint"
    if col not in inpaint.columns:
        raise KeyError(f"Missing key {col!r} in inpaint JSON. Found: {list(inpaint.columns)}")

    gen_seqs: List[str] = []
    for d in inpaint[col].tolist():
        if not isinstance(d, dict):
            raise TypeError(f"Expected dict region map under {col!r}, got {type(d)}")
        gen_seqs.append(_join_regions(d, chain=args.target_chain))

    out_df = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "gen_idx": int(args.gen_idx),
            "gen_seq": gen_seqs,
        }
    )

    out_path = args.out_query_csv
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        prev = pd.read_csv(out_path, low_memory=False)
        out_df = pd.concat([prev, out_df], ignore_index=True)
    out_df.to_csv(out_path, index=False)


if __name__ == "__main__":
    main()


