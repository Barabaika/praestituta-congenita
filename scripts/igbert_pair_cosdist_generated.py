"""
Compute IgBert embeddings for generated antibody pairs and cosine distances vs reference (TP) pairs.

Sources supported:
This script is designed to be flexible for different generators:

- **query_long format** (one chain per row):
  - required: `sample_id, gen_idx, gen_seq`
  - heavy file is paired as: (gen_heavy, ref_light)
  - light file is paired as: (ref_heavy, gen_light)

- **paired format** (both chains per row):
  - required: `sample_id, gen_idx, heavy_seq_generated, light_seq_generated`
  - optional: `target_chain` (used to set `corrupt_chain`; otherwise inferred from which file it came from)

You can provide any number of sources via repeated `--input NAME HEAVY_CSV LIGHT_CSV`.

Model card / usage reference:
  https://huggingface.co/Exscientia/IgBert
"""

from __future__ import annotations

import argparse
import math
import os
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def _norm_seq(x: object) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and math.isnan(x):
        return ""
    s = str(x).strip().upper()
    if not s or s in {"NAN", "NONE"}:
        return ""
    return re.sub(r"\s+", "", s)


def _format_igbert_pair(heavy: str, light: str) -> str:
    heavy = _norm_seq(heavy)
    light = _norm_seq(light)
    return f"{' '.join(heavy)} [SEP] {' '.join(light)}"


def _batch_iter(xs: list[str], batch_size: int) -> Iterable[list[str]]:
    for i in range(0, len(xs), batch_size):
        yield xs[i : i + batch_size]


def _load_reference(path: Path) -> pd.DataFrame:
    ref = pd.read_csv(path, low_memory=False)
    required = {"sample_id", "heavy_seq", "light_seq"}
    missing = required - set(ref.columns)
    if missing:
        raise ValueError(f"{path} missing columns {sorted(missing)}; found: {list(ref.columns)}")
    ref = ref.copy()
    ref["sample_id"] = pd.to_numeric(ref["sample_id"], errors="raise").astype(int)
    ref["heavy_seq"] = ref["heavy_seq"].map(_norm_seq)
    ref["light_seq"] = ref["light_seq"].map(_norm_seq)
    return ref[["sample_id", "heavy_seq", "light_seq"]]


def _load_query_long(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    required = {"sample_id", "gen_idx", "gen_seq"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is not query_long (missing {sorted(missing)}); found: {list(df.columns)}")
    df = df.copy()
    df["sample_id"] = pd.to_numeric(df["sample_id"], errors="raise").astype(int)
    df["gen_idx"] = pd.to_numeric(df["gen_idx"], errors="raise").astype(int)
    df["gen_seq"] = df["gen_seq"].map(_norm_seq)
    return df[["sample_id", "gen_idx", "gen_seq"]]


def _load_paired(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    required = {"sample_id", "gen_idx", "target_chain", "heavy_seq_generated", "light_seq_generated"}
    if required.issubset(df.columns):
        has_target_chain = True
    else:
        # target_chain is optional
        required = {"sample_id", "gen_idx", "heavy_seq_generated", "light_seq_generated"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{path} is not paired (missing {sorted(missing)}); found: {list(df.columns)}")
        has_target_chain = False
    df = df.copy()
    df["sample_id"] = pd.to_numeric(df["sample_id"], errors="raise").astype(int)
    df["gen_idx"] = pd.to_numeric(df["gen_idx"], errors="raise").astype(int)
    if has_target_chain:
        df["target_chain"] = df["target_chain"].astype(str).str.lower()
    df["heavy_seq_generated"] = df["heavy_seq_generated"].map(_norm_seq)
    df["light_seq_generated"] = df["light_seq_generated"].map(_norm_seq)
    cols = ["sample_id", "gen_idx", "heavy_seq_generated", "light_seq_generated"]
    if has_target_chain:
        cols.insert(2, "target_chain")
    return df[cols]


def _detect_format(path: Path) -> str:
    """Return 'query_long' or 'paired' based on CSV header."""
    df0 = pd.read_csv(path, nrows=5, low_memory=False)
    cols = set(df0.columns)
    if {"sample_id", "gen_idx", "gen_seq"}.issubset(cols):
        return "query_long"
    if {"sample_id", "gen_idx", "heavy_seq_generated", "light_seq_generated"}.issubset(cols):
        return "paired"
    raise ValueError(f"Unrecognized CSV schema for {path}. Columns: {list(df0.columns)}")


def _resolve_device(device: str | None) -> str:
    if device:
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--reference-csv",
        type=Path,
        default=Path("/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/praestituta-congenita_benchmark_100seqs.csv"),
    )
    p.add_argument(
        "--input",
        action="append",
        nargs=3,
        metavar=("NAME", "HEAVY_CSV", "LIGHT_CSV"),
        help=(
            "Add a generated source. Each CSV can be query_long (sample_id,gen_idx,gen_seq) or paired "
            "(sample_id,gen_idx,heavy_seq_generated,light_seq_generated[,target_chain]). "
            "Repeat --input to evaluate multiple sources into one output CSV."
        ),
    )
    p.add_argument(
        "--out-csv",
        type=Path,
        default=Path(
            "/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/igbert_pair_cosdist_generated.csv"
        ),
    )
    p.add_argument("--model-name", type=str, default="Exscientia/IgBert")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", type=str, default=None, help="e.g. cpu, cuda, cuda:0 (default: auto)")
    p.add_argument(
        "--max-length",
        type=int,
        default=None,
        help="Optional tokenizer max_length. If unset, no truncation is applied.",
    )
    args = p.parse_args()

    # heavy deps only at runtime
    import torch
    import torch.nn.functional as F
    from transformers import BertModel, BertTokenizer

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    device = _resolve_device(args.device)

    print(f"Loading reference: {args.reference_csv}")
    ref = _load_reference(args.reference_csv)
    ref_by_id = ref.set_index("sample_id", drop=False)

    inputs = args.input
    if not inputs:
        # Backwards-compatible defaults (so existing workflows keep working).
        inputs = [
            (
                "piggen_chain_condition_benchmark_100seqs",
                "/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/piggen_chain_condition_benchmark_100seqs/piggen_heavy/query_long.csv",
                "/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/piggen_chain_condition_benchmark_100seqs/piggen_light/query_long.csv",
            ),
            (
                "dima_cosmos_300k_tune_1000gen",
                "/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/dima_cosmos_300k_tune_1000gen/generated_pairs_heavy.csv",
                "/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/dima_cosmos_300k_tune_1000gen/generated_pairs_light.csv",
            ),
        ]

    print(f"Loading IgBert: {args.model_name} (device={device})")
    tokenizer = BertTokenizer.from_pretrained(args.model_name, do_lower_case=False)
    model = BertModel.from_pretrained(args.model_name, add_pooling_layer=False)
    model.eval()
    model.to(device)

    # Precompute TP embeddings per sample_id
    sample_ids = ref["sample_id"].tolist()
    tp_pairs = [_format_igbert_pair(ref_by_id.loc[sid, "heavy_seq"], ref_by_id.loc[sid, "light_seq"]) for sid in sample_ids]

    @torch.no_grad()
    def embed_pairs(pairs: list[str]) -> torch.Tensor:
        tok_kwargs = dict(
            add_special_tokens=True,
            padding=True,
            return_tensors="pt",
            return_special_tokens_mask=True,
        )
        if args.max_length is not None:
            tok_kwargs["truncation"] = True
            tok_kwargs["max_length"] = int(args.max_length)
        else:
            tok_kwargs["truncation"] = False

        tokens = tokenizer.batch_encode_plus(pairs, **tok_kwargs)
        input_ids = tokens["input_ids"].to(device)
        attention_mask = tokens["attention_mask"].to(device)
        special_tokens_mask = tokens["special_tokens_mask"].to(device)

        out = model(input_ids=input_ids, attention_mask=attention_mask)
        x = out.last_hidden_state  # (B, L, H)

        valid = (special_tokens_mask == 0) & (attention_mask == 1)
        x = x * valid.unsqueeze(-1).to(x.dtype)
        summed = x.sum(dim=1)
        lengths = valid.sum(dim=1).clamp(min=1).unsqueeze(-1)
        return summed / lengths.to(summed.dtype)

    print(f"Embedding TP pairs: {len(tp_pairs)}")
    tp_embs = []
    for batch in _batch_iter(tp_pairs, args.batch_size):
        tp_embs.append(embed_pairs(batch).cpu())
    tp_embs = torch.cat(tp_embs, dim=0)
    tp_emb_by_id: dict[int, torch.Tensor] = {sid: tp_embs[i] for i, sid in enumerate(sample_ids)}

    # Build unified evaluation table
    rows = []

    for name, heavy_csv, light_csv in inputs:
        heavy_csv = Path(heavy_csv)
        light_csv = Path(light_csv)
        heavy_fmt = _detect_format(heavy_csv)
        light_fmt = _detect_format(light_csv)

        print(f"Loading source={name!r}")
        print(f"  heavy: {heavy_csv} (format={heavy_fmt})")
        print(f"  light: {light_csv} (format={light_fmt})")

        # Heavy file
        if heavy_fmt == "query_long":
            df = _load_query_long(heavy_csv)
            for sid, gi, gen_seq in zip(df["sample_id"].tolist(), df["gen_idx"].tolist(), df["gen_seq"].tolist()):
                if sid not in ref_by_id.index:
                    raise ValueError(f"Found sample_id={sid} in {heavy_csv} not present in reference.")
                rows.append(
                    dict(
                        source=name,
                        sample_id=int(sid),
                        gen_idx=int(gi),
                        corrupt_chain="heavy",
                        gen_seq=gen_seq,
                        _pair_heavy=gen_seq,
                        _pair_light=ref_by_id.loc[sid, "light_seq"],
                    )
                )
        else:
            df = _load_paired(heavy_csv)
            has_target = "target_chain" in df.columns
            if has_target:
                chains = df["target_chain"].tolist()
            else:
                chains = ["heavy"] * len(df)
            for sid, gi, chain, hgen, lgen in zip(
                df["sample_id"].tolist(),
                df["gen_idx"].tolist(),
                chains,
                df["heavy_seq_generated"].tolist(),
                df["light_seq_generated"].tolist(),
            ):
                if sid not in ref_by_id.index:
                    raise ValueError(f"Found sample_id={sid} in {heavy_csv} not present in reference.")
                corrupt = "heavy" if str(chain).lower().startswith("h") else "light"
                rows.append(
                    dict(
                        source=name,
                        sample_id=int(sid),
                        gen_idx=int(gi),
                        corrupt_chain=corrupt,
                        gen_seq=hgen if corrupt == "heavy" else lgen,
                        _pair_heavy=hgen,
                        _pair_light=lgen,
                    )
                )

        # Light file
        if light_fmt == "query_long":
            df = _load_query_long(light_csv)
            for sid, gi, gen_seq in zip(df["sample_id"].tolist(), df["gen_idx"].tolist(), df["gen_seq"].tolist()):
                if sid not in ref_by_id.index:
                    raise ValueError(f"Found sample_id={sid} in {light_csv} not present in reference.")
                rows.append(
                    dict(
                        source=name,
                        sample_id=int(sid),
                        gen_idx=int(gi),
                        corrupt_chain="light",
                        gen_seq=gen_seq,
                        _pair_heavy=ref_by_id.loc[sid, "heavy_seq"],
                        _pair_light=gen_seq,
                    )
                )
        else:
            df = _load_paired(light_csv)
            has_target = "target_chain" in df.columns
            if has_target:
                chains = df["target_chain"].tolist()
            else:
                chains = ["light"] * len(df)
            for sid, gi, chain, hgen, lgen in zip(
                df["sample_id"].tolist(),
                df["gen_idx"].tolist(),
                chains,
                df["heavy_seq_generated"].tolist(),
                df["light_seq_generated"].tolist(),
            ):
                if sid not in ref_by_id.index:
                    raise ValueError(f"Found sample_id={sid} in {light_csv} not present in reference.")
                corrupt = "heavy" if str(chain).lower().startswith("h") else "light"
                rows.append(
                    dict(
                        source=name,
                        sample_id=int(sid),
                        gen_idx=int(gi),
                        corrupt_chain=corrupt,
                        gen_seq=hgen if corrupt == "heavy" else lgen,
                        _pair_heavy=hgen,
                        _pair_light=lgen,
                    )
                )

    eval_df = pd.DataFrame(rows)
    print(f"Total generated rows: {len(eval_df)}")

    # Build IgBert pair strings for each row
    pair_strings: list[str] = []
    for sid, hgen, lgen in zip(
        eval_df["sample_id"].tolist(),
        eval_df["_pair_heavy"].tolist(),
        eval_df["_pair_light"].tolist(),
    ):
        # _pair_heavy/_pair_light are always the intended pair to embed.
        pair_strings.append(_format_igbert_pair(hgen, lgen))

    # Embed in batches and compute cosine distance to TP
    print("Embedding generated pairs and computing cosine distances...")
    dists: list[np.ndarray] = []
    for i0 in range(0, len(pair_strings), args.batch_size):
        i1 = min(len(pair_strings), i0 + args.batch_size)
        batch_pairs = pair_strings[i0:i1]
        gen_emb = embed_pairs(batch_pairs)
        batch_sids = eval_df["sample_id"].iloc[i0:i1].tolist()
        pos_emb = torch.stack([tp_emb_by_id[int(sid)] for sid in batch_sids], dim=0).to(device)
        cos_sim = F.cosine_similarity(gen_emb, pos_emb, dim=1)
        cos_dist = (1.0 - cos_sim).detach().cpu().numpy()
        dists.append(cos_dist)

    eval_df["cosine_distance"] = np.concatenate(dists, axis=0)

    # Drop internal columns (kept only for building pairs)
    eval_df = eval_df.drop(columns=[c for c in eval_df.columns if c.startswith("_pair_")], errors="ignore")

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    eval_df.to_csv(args.out_csv, index=False)

    print(f"Wrote: {args.out_csv} ({len(eval_df)} rows)")
    summary = (
        eval_df.groupby(["source", "corrupt_chain"])["cosine_distance"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .reset_index()
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()


