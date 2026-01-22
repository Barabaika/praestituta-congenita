#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import pandas as pd


def _read_fasta(path: Path) -> Dict[int, str]:
    """
    Minimal FASTA reader returning {int(record_id): sequence}.
    AbBFN2 SequenceDataModeHandler writes ids as "0", "1", ... (row indices).
    """
    out: Dict[int, str] = {}
    record_id: str | None = None
    seq_parts: List[str] = []
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if record_id is not None:
                    out[int(record_id)] = "".join(seq_parts).strip().replace("-", "").replace(" ", "")
                record_id = line[1:].split()[0]
                seq_parts = []
            else:
                seq_parts.append(line)
    if record_id is not None:
        out[int(record_id)] = "".join(seq_parts).strip().replace("-", "").replace(" ", "")
    return out


def _join_regions(rows: List[int], region_maps: Dict[str, Dict[int, str]], keys: List[str]) -> List[str]:
    seqs: List[str] = []
    for i in rows:
        parts = []
        for k in keys:
            parts.append(region_maps[k][i])
        seqs.append("".join(parts))
    return seqs


def main() -> None:
    p = argparse.ArgumentParser(
        description="Convert AbBFN2 inpaint output directory (region FASTAs) into chain_condition_benchmark long-format query CSV."
    )
    p.add_argument("--abbfn2-out-dir", type=Path, required=True, help="Directory produced by AbBFN2 (contains *.fasta).")
    p.add_argument(
        "--input-sample-ids-csv",
        type=Path,
        required=True,
        help="CSV produced by abbfn2_prepare_inputs_from_reference.py (maps row_idx -> sample_id).",
    )
    p.add_argument("--gen-idx", type=int, required=True)
    p.add_argument("--target-chain", choices=["heavy", "light"], required=True)
    p.add_argument("--out-query-csv", type=Path, required=True)
    p.add_argument("--append", action="store_true", default=True)
    args = p.parse_args()

    m = pd.read_csv(args.input_sample_ids_csv, low_memory=False)
    if "row_idx" not in m.columns or "sample_id" not in m.columns:
        raise KeyError(f"Expected columns row_idx,sample_id in {args.input_sample_ids_csv}")
    m = m.sort_values("row_idx").reset_index(drop=True)
    row_idxs = m["row_idx"].astype(int).tolist()
    sample_ids = m["sample_id"].astype(int).tolist()

    # AbBFN2 run config uses these sequence_variable names (see run.yaml).
    H_KEYS = ["h_fwr1_aa", "h_cdr1_aa", "h_fwr2_aa", "h_cdr2_aa", "h_fwr3_aa", "h_cdr3_aa", "h_fwr4_aa"]
    L_KEYS = ["l_fwr1_aa", "l_cdr1_aa", "l_fwr2_aa", "l_cdr2_aa", "l_fwr3_aa", "l_cdr3_aa", "l_fwr4_aa"]

    region_maps: Dict[str, Dict[int, str]] = {}
    for k in (H_KEYS + L_KEYS):
        fasta_path = args.abbfn2_out_dir / f"{k}.fasta"
        if not fasta_path.exists():
            raise FileNotFoundError(f"Missing expected region FASTA: {fasta_path}")
        region_maps[k] = _read_fasta(fasta_path)

    heavy = _join_regions(row_idxs, region_maps, H_KEYS)
    light = _join_regions(row_idxs, region_maps, L_KEYS)

    gen = heavy if args.target_chain == "heavy" else light

    out_df = pd.DataFrame({"sample_id": sample_ids, "gen_idx": int(args.gen_idx), "gen_seq": gen})
    out_path = args.out_query_csv
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.append and out_path.exists():
        prev = pd.read_csv(out_path, low_memory=False)
        out_df = pd.concat([prev, out_df], ignore_index=True)

    out_df.to_csv(out_path, index=False)


if __name__ == "__main__":
    main()


