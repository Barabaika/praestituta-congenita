#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import pandas as pd


def _read_fasta(path: Path) -> Iterator[Tuple[str, str]]:
    """
    Minimal FASTA reader yielding (record_id, sequence) without external deps.
    """
    record_id: str | None = None
    seq_parts: List[str] = []
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if record_id is not None:
                    yield record_id, "".join(seq_parts)
                record_id = line[1:].split()[0]
                seq_parts = []
            else:
                seq_parts.append(line)
    if record_id is not None:
        yield record_id, "".join(seq_parts)


def _split_pabt5_id(record_id: str) -> Tuple[int, int]:
    """
    pAbT5 inference writes output ids as: f"{name}_{i}" where i is 1-based.
    We map that to (sample_id:int, gen_idx:int) where gen_idx is 0-based.
    """
    # Some FASTAs may use plain numeric ids (e.g. an input FASTA). Treat these as gen_idx=0.
    if "_" not in record_id:
        return int(record_id), 0
    prefix, suffix = record_id.rsplit("_", 1)
    sample_id = int(prefix)
    i = int(suffix)
    if i < 1:
        raise ValueError(f"Invalid pAbT5 suffix index in id {record_id!r}: expected 1-based integer")
    return sample_id, i - 1


def main() -> None:
    p = argparse.ArgumentParser(
        description="Convert pAbT5 generated FASTA (ids '<sample_id>_<i>') into chain_condition_benchmark long query CSV."
    )
    p.add_argument("--generated-fasta", type=Path, required=True)
    p.add_argument("--out-query-csv", type=Path, required=True)
    p.add_argument(
        "--append",
        action="store_true",
        default=False,
        help="Append to an existing out CSV instead of overwriting.",
    )
    args = p.parse_args()

    rows: List[Dict[str, object]] = []
    for rec_id, seq in _read_fasta(args.generated_fasta):
        sample_id, gen_idx = _split_pabt5_id(rec_id)
        seq = str(seq).strip().replace("-", "").replace(" ", "")
        rows.append({"sample_id": sample_id, "gen_idx": gen_idx, "gen_seq": seq})

    out_df = pd.DataFrame(rows)
    out_path = args.out_query_csv
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.append and out_path.exists():
        prev = pd.read_csv(out_path, low_memory=False)
        out_df = pd.concat([prev, out_df], ignore_index=True)

    out_df.to_csv(out_path, index=False)


if __name__ == "__main__":
    main()


