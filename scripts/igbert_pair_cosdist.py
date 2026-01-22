"""
Compute IgBert embeddings for paired antibody sequences and cosine distances vs reference (TP) pairs.

This script:
- Loads reference paired sequences (TP): `heavy_seq`, `light_seq` keyed by `sample_id`
- Loads FP/RFP "query long" CSVs (one chain per row): `sample_id`, `gen_idx`, `gen_seq`
- Forms paired inputs for IgBert:
  - FP_heavy: (gen_heavy, ref_light)
  - FP_light: (ref_heavy, gen_light)
  - RFP_heavy: (gen_heavy, ref_light)
  - RFP_light: (ref_heavy, gen_light)
- Embeds each pair using Exscientia/IgBert and mean-pools token embeddings (excluding specials)
- Computes cosine distance between each negative-pair embedding and its sample's TP embedding
- Writes a tidy CSV of distances.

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
    """Uppercase, strip whitespace; returns empty string for null-ish values."""
    if x is None:
        return ""
    if isinstance(x, float) and math.isnan(x):
        return ""
    s = str(x).strip().upper()
    if not s or s in {"NAN", "NONE"}:
        return ""
    return re.sub(r"\s+", "", s)


def _format_igbert_pair(heavy: str, light: str) -> str:
    """
    IgBert tokenizer expects amino acids as space-separated tokens.
    Example: "V Q L ... [SEP] E V V ..."
    """
    heavy = _norm_seq(heavy)
    light = _norm_seq(light)
    return f"{' '.join(heavy)} [SEP] {' '.join(light)}"


def _load_long(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    required = {"sample_id", "gen_idx", "gen_seq"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns {sorted(missing)}; found: {list(df.columns)}")
    df = df.copy()
    df["sample_id"] = pd.to_numeric(df["sample_id"], errors="raise").astype(int)
    df["gen_idx"] = pd.to_numeric(df["gen_idx"], errors="raise").astype(int)
    df["gen_seq"] = df["gen_seq"].map(_norm_seq)
    return df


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


def _resolve_device(device: str | None) -> str:
    if device:
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _batch_iter(xs: list[str], batch_size: int) -> Iterable[list[str]]:
    for i in range(0, len(xs), batch_size):
        yield xs[i : i + batch_size]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--reference-csv",
        type=Path,
        default=Path("/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/praestituta-congenita_benchmark_100seqs.csv"),
    )
    p.add_argument(
        "--fp-heavy-csv",
        type=Path,
        default=Path(
            "/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/praestituta-congenita_benchmark_100seqs_FP_heavy_100x.csv"
        ),
    )
    p.add_argument(
        "--fp-light-csv",
        type=Path,
        default=Path(
            "/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/praestituta-congenita_benchmark_100seqs_FP_light_100x.csv"
        ),
    )
    p.add_argument(
        "--rfp-heavy-csv",
        type=Path,
        default=Path(
            "/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/praestituta-congenita_benchmark_100seqs_RFP_heavy_100x.csv"
        ),
    )
    p.add_argument(
        "--rfp-light-csv",
        type=Path,
        default=Path(
            "/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/praestituta-congenita_benchmark_100seqs_RFP_light_100x.csv"
        ),
    )
    p.add_argument(
        "--out-csv",
        type=Path,
        default=Path(
            "/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/igbert_pair_cosdist.csv"
        ),
    )
    p.add_argument("--model-name", type=str, default="Exscientia/IgBert")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", type=str, default=None, help="e.g. cpu, cuda, cuda:0 (default: auto)")
    args = p.parse_args()

    # Import heavy deps only when needed (keeps repo import-light).
    import torch
    import torch.nn.functional as F
    from transformers import BertModel, BertTokenizer

    device = _resolve_device(args.device)

    # Be a good HF citizen: don't spam parallel tokenizer warnings.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    print(f"Loading reference: {args.reference_csv}")
    ref = _load_reference(args.reference_csv)
    ref_by_id = ref.set_index("sample_id", drop=False)

    print("Loading negatives:")
    fp_h = _load_long(args.fp_heavy_csv)
    fp_l = _load_long(args.fp_light_csv)
    rfp_h = _load_long(args.rfp_heavy_csv)
    rfp_l = _load_long(args.rfp_light_csv)

    # Precompute TP (reference) pair embeddings per sample_id.
    print(f"Loading IgBert: {args.model_name} (device={device})")
    tokenizer = BertTokenizer.from_pretrained(args.model_name, do_lower_case=False)
    model = BertModel.from_pretrained(args.model_name, add_pooling_layer=False)
    model.eval()
    model.to(device)

    sample_ids = ref["sample_id"].tolist()
    tp_pairs = [_format_igbert_pair(ref_by_id.loc[sid, "heavy_seq"], ref_by_id.loc[sid, "light_seq"]) for sid in sample_ids]

    @torch.no_grad()
    def embed_pairs(pairs: list[str]) -> torch.Tensor:
        tokens = tokenizer.batch_encode_plus(
            pairs,
            add_special_tokens=True,
            padding=True,
            truncation=True,
            return_tensors="pt",
            return_special_tokens_mask=True,
        )
        input_ids = tokens["input_ids"].to(device)
        attention_mask = tokens["attention_mask"].to(device)
        special_tokens_mask = tokens["special_tokens_mask"].to(device)

        out = model(input_ids=input_ids, attention_mask=attention_mask)
        x = out.last_hidden_state  # (B, L, H)

        # mean-pool over real residue tokens (exclude specials and pads)
        valid = (special_tokens_mask == 0) & (attention_mask == 1)  # (B, L)
        valid_f = valid.unsqueeze(-1).to(x.dtype)
        x = x * valid_f
        summed = x.sum(dim=1)  # (B, H)
        lengths = valid.sum(dim=1).clamp(min=1).unsqueeze(-1)  # (B, 1)
        return summed / lengths.to(summed.dtype)

    print(f"Embedding TP pairs: {len(tp_pairs)}")
    tp_embs = []
    for batch in _batch_iter(tp_pairs, args.batch_size):
        tp_embs.append(embed_pairs(batch).cpu())
    tp_embs = torch.cat(tp_embs, dim=0)  # (N, H)
    tp_emb_by_id: dict[int, torch.Tensor] = {sid: tp_embs[i] for i, sid in enumerate(sample_ids)}

    def build_rows(df: pd.DataFrame, *, neg_kind: str, corrupt_chain: str) -> pd.DataFrame:
        df = df[["sample_id", "gen_idx", "gen_seq"]].copy()
        df["neg_kind"] = neg_kind
        df["corrupt_chain"] = corrupt_chain
        return df

    neg = pd.concat(
        [
            build_rows(fp_h, neg_kind="FP", corrupt_chain="heavy"),
            build_rows(fp_l, neg_kind="FP", corrupt_chain="light"),
            build_rows(rfp_h, neg_kind="RFP", corrupt_chain="heavy"),
            build_rows(rfp_l, neg_kind="RFP", corrupt_chain="light"),
        ],
        ignore_index=True,
    )

    # Build IgBert pair strings for negatives.
    print(f"Preparing negative pairs: {len(neg)}")
    neg_pairs: list[str] = []
    for sid, chain, gen_seq in zip(neg["sample_id"].tolist(), neg["corrupt_chain"].tolist(), neg["gen_seq"].tolist()):
        if sid not in ref_by_id.index:
            raise ValueError(f"Found sample_id={sid} in negatives not present in reference.")
        ref_h = ref_by_id.loc[sid, "heavy_seq"]
        ref_l = ref_by_id.loc[sid, "light_seq"]
        if chain == "heavy":
            neg_pairs.append(_format_igbert_pair(gen_seq, ref_l))
        else:
            neg_pairs.append(_format_igbert_pair(ref_h, gen_seq))

    # Embed negatives and compute cosine distance vs TP embedding for same sample.
    print("Embedding negatives and computing cosine distances...")
    dists: list[np.ndarray] = []
    for i0 in range(0, len(neg_pairs), args.batch_size):
        i1 = min(len(neg_pairs), i0 + args.batch_size)
        batch_pairs = neg_pairs[i0:i1]
        neg_emb = embed_pairs(batch_pairs)  # (B, H) on device

        batch_sids = neg["sample_id"].iloc[i0:i1].tolist()
        pos_emb = torch.stack([tp_emb_by_id[int(sid)] for sid in batch_sids], dim=0).to(device)

        cos_sim = F.cosine_similarity(neg_emb, pos_emb, dim=1)
        cos_dist = (1.0 - cos_sim).detach().cpu().numpy()
        dists.append(cos_dist)

    neg["cosine_distance"] = np.concatenate(dists, axis=0)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    neg.to_csv(args.out_csv, index=False)

    # Quick summary
    print(f"Wrote: {args.out_csv} ({len(neg)} rows)")
    summary = (
        neg.groupby(["neg_kind", "corrupt_chain"])["cosine_distance"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .reset_index()
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()


