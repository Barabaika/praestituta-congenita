from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import contextlib
import importlib
import re

import numpy as np
import pandas as pd
from scipy import linalg

from ..types import BenchmarkContext
from ..utils import norm_seq
from .base import Metric, MetricResult


_PLM_TOKENIZER_NAME = "Rostlab/prot_t5_xl_uniref50"
_PLM_ENCODER_NAME = "Rostlab/prot_t5_xl_half_uniref50-enc"


def _repo_root_chain_condition() -> Path:
    # <repo>/chain_condition_benchmark/src/chain_condition_benchmark/metrics/fid.py
    # parents[4] = <repo>/chain_condition
    return Path(__file__).resolve().parents[4]


def _repo_root_benchmark() -> Path:
    # parents[3] = <repo>/chain_condition_benchmark
    return Path(__file__).resolve().parents[3]


def _default_reference_csv() -> Path:
    return _repo_root_chain_condition() / "baselines" / "test.csv"


def _default_tp_csv() -> Path:
    # The user asked to ensure references are not in TP (pc_bench_2.csv).
    return _repo_root_benchmark() / "pc_bench_2.csv"


def _clean_and_pick_chain(df: pd.DataFrame, *, target_chain: str) -> List[str]:
    col = "heavy_seq" if str(target_chain).lower() == "heavy" else "light_seq"
    if col not in df.columns:
        raise ValueError(f"Expected column {col!r}; got columns={list(df.columns)}")
    seqs = [norm_seq(x) for x in df[col].tolist()]
    return [s for s in seqs if isinstance(s, str) and s]


def _load_reference_sequences(
    *,
    reference_csv: Path,
    tp_csv: Optional[Path],
    target_chain: str,
) -> Tuple[List[str], Dict[str, Any]]:
    ref_df = pd.read_csv(reference_csv, low_memory=False)
    ref_seqs_all = _clean_and_pick_chain(ref_df, target_chain=target_chain)

    tp_set: set[str] = set()
    tp_loaded = False
    tp_error: Optional[str] = None
    if tp_csv is not None:
        try:
            if tp_csv.exists():
                tp_df = pd.read_csv(tp_csv, low_memory=False)
                tp_seqs = _clean_and_pick_chain(tp_df, target_chain=target_chain)
                tp_set = set(tp_seqs)
                tp_loaded = True
        except Exception as e:  # pragma: no cover
            tp_error = str(e)

    # Filter out any reference sequences that appear in TP.
    ref_filtered = [s for s in ref_seqs_all if s not in tp_set]

    notes = {
        "reference_csv": str(reference_csv),
        "tp_csv": str(tp_csv) if tp_csv is not None else None,
        "tp_loaded": bool(tp_loaded),
        "tp_error": tp_error,
        "n_reference_total": int(len(ref_seqs_all)),
        "n_reference_filtered": int(len(ref_filtered)),
    }
    return ref_filtered, notes


def _try_import_torch_and_transformers() -> Tuple[object, object]:
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    return torch, transformers


def _resolve_device(torch: Any, requested: str) -> str:
    r = (requested or "").strip().lower()
    if r in {"cuda", "gpu"}:
        return "cuda" if bool(getattr(torch, "cuda").is_available()) else "cpu"
    if r in {"auto", ""}:
        return "cuda" if bool(getattr(torch, "cuda").is_available()) else "cpu"
    return requested


@dataclass(frozen=True)
class _PlmBundle:
    tokenizer: Any
    encoder: Any
    device: str
    torch: Any


def _load_t5_plm(torch: Any, transformers: Any, device: str) -> Tuple[Any, Any]:
    dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
    tokenizer = transformers.T5Tokenizer.from_pretrained(_PLM_TOKENIZER_NAME, torch_dtype=dtype)
    encoder = transformers.T5EncoderModel.from_pretrained(_PLM_ENCODER_NAME, torch_dtype=dtype).to(device)
    encoder.eval()
    return tokenizer, encoder


def _get_plm_bundle(ctx: BenchmarkContext, device: str) -> _PlmBundle:
    torch, transformers = _try_import_torch_and_transformers()
    resolved = _resolve_device(torch, device)
    cache_key = f"fid_plm_bundle::{resolved}"
    cached = ctx.cache.get(cache_key)
    if isinstance(cached, _PlmBundle):
        return cached
    tokenizer, encoder = _load_t5_plm(torch, transformers, resolved)
    bundle = _PlmBundle(tokenizer=tokenizer, encoder=encoder, device=resolved, torch=torch)
    ctx.cache[cache_key] = bundle
    return bundle


def _create_t5_embeds(
    *,
    bundle: _PlmBundle,
    raw_seq_list: Iterable[str],
    max_len: Optional[int],
    batch_size: int,
) -> np.ndarray:
    seq_list: List[str] = []
    for seq in raw_seq_list:
        if not isinstance(seq, str):
            continue
        init_seq = " ".join(list(re.sub(r"[UZOB]", "X", seq)))
        seq_list.append(init_seq)

    if not seq_list:
        return np.zeros((0, 1024), dtype=np.float32)

    if max_len:
        inputs = bundle.tokenizer(seq_list, return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(bundle.device)
    else:
        inputs = bundle.tokenizer(seq_list, return_tensors="pt", padding=True).to(bundle.device)

    embeddings = np.zeros((len(seq_list), 1024), dtype=np.float32)
    use_autocast = str(bundle.device).startswith("cuda")

    with bundle.torch.no_grad():
        for i in range(0, inputs.input_ids.shape[0], batch_size):
            batch = {key: inputs[key][i : i + batch_size, :].to(bundle.device) for key in inputs.keys()}
            autocast_ctx = bundle.torch.autocast("cuda") if use_autocast else contextlib.nullcontext()
            with autocast_ctx:
                batch_embeddings = bundle.encoder(**batch).last_hidden_state
            mask = batch["attention_mask"]
            batch_embeddings = bundle.torch.sum(batch_embeddings * mask[..., None], dim=1) / bundle.torch.sum(mask, dim=1)[..., None]
            embeddings[i : i + batch_size, :] = batch_embeddings.detach().cpu().numpy()

    return embeddings


def calculate_activation_statistics(batch: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    act = batch
    mu = np.mean(act, axis=0)
    sigma = np.cov(act, rowvar=False)
    return mu, sigma


def calculate_frechet_distance(mu1: np.ndarray, sigma1: np.ndarray, mu2: np.ndarray, sigma2: np.ndarray, eps: float = 1e-6) -> float:
    """Numpy implementation of the Frechet Distance."""
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)

    if mu1.shape != mu2.shape:
        raise ValueError("Training and test mean vectors have different lengths")
    if sigma1.shape != sigma2.shape:
        raise ValueError("Training and test covariances have different dimensions")

    diff = mu1 - mu2

    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * float(eps)
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError(f"Imaginary component {m}")
        covmean = covmean.real

    tr_covmean = np.trace(covmean)
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean)


def calculate_fid_for_embs(embeddings_1: np.ndarray, embeddings_2: np.ndarray) -> float:
    m1, s1 = calculate_activation_statistics(embeddings_1)
    m2, s2 = calculate_activation_statistics(embeddings_2)
    return calculate_frechet_distance(m1, s1, m2, s2)


class FIDMetric(Metric):
    """
    Run-level FID between:
    - generated sequences in the benchmark run (df['gen_seq'])
    - reference distribution from baselines/test.csv (heavy_seq or light_seq)

    Embeddings are produced by a protein language model (ProtT5), and FID is
    computed with the same realization as in `metrics`.

    IMPORTANT: reference sequences are filtered to exclude any sequences that
    appear in TP dataset `pc_bench_2.csv` (same target chain column).
    """

    name = "fid"

    def __init__(
        self,
        *,
        reference_csv: Optional[str] = None,
        tp_csv: Optional[str] = None,
        seq_col: str = "gen_seq",
        max_len: Optional[int] = None,
        device: str = "auto",
        batch_size: int = 256,
    ):
        self.reference_csv = Path(reference_csv) if reference_csv else _default_reference_csv()
        self.tp_csv = Path(tp_csv) if tp_csv else _default_tp_csv()
        self.seq_col = str(seq_col)
        self.max_len = max_len
        self.device = str(device)
        self.batch_size = int(batch_size)

    def apply(self, df: pd.DataFrame, ctx: BenchmarkContext) -> MetricResult:
        df["fid"] = None

        if self.seq_col not in df.columns:
            return MetricResult(
                added_columns=["fid"],
                notes={"error": f"missing seq_col {self.seq_col!r}"},
            )

        gen_seqs = [s for s in df[self.seq_col].tolist() if isinstance(s, str) and s]
        gen_seqs = [norm_seq(s) for s in gen_seqs]
        gen_seqs = [s for s in gen_seqs if isinstance(s, str) and s]

        # Load + cache reference sequences + embeddings
        cache_key = (
            "fid_ref_embs_plm::"
            f"{str(ctx.args.target_chain).lower()}::"
            f"{str(self.reference_csv)}::"
            f"{str(self.tp_csv)}::"
            f"{self.max_len}::"
            f"{self.batch_size}::"
            f"{self.device}"
        )
        ref_notes: Dict[str, Any] = {}
        if cache_key in ctx.cache:
            ref_embs = ctx.cache[cache_key]
        else:
            ref_seqs, ref_notes = _load_reference_sequences(
                reference_csv=self.reference_csv,
                tp_csv=self.tp_csv,
                target_chain=str(ctx.args.target_chain),
            )
            bundle = _get_plm_bundle(ctx, self.device)
            ref_embs = _create_t5_embeds(
                bundle=bundle,
                raw_seq_list=ref_seqs,
                max_len=self.max_len,
                batch_size=self.batch_size,
            )
            ctx.cache[cache_key] = ref_embs

        # Need at least 2 samples for a stable covariance estimate.
        fid_value: float
        error: Optional[str] = None
        try:
            if ref_embs is None or len(ref_embs) < 2 or len(gen_seqs) < 2:
                fid_value = float("nan")
            else:
                bundle = _get_plm_bundle(ctx, self.device)
                gen_embs = _create_t5_embeds(
                    bundle=bundle,
                    raw_seq_list=gen_seqs,
                    max_len=self.max_len,
                    batch_size=self.batch_size,
                )
                if len(gen_embs) < 2:
                    fid_value = float("nan")
                else:
                    fid_value = calculate_fid_for_embs(gen_embs, ref_embs)
        except Exception as e:  # pragma: no cover
            fid_value = float("nan")
            error = str(e)

        df["fid"] = float(fid_value)

        notes: Dict[str, Any] = {
            "fid_error": error,
            "target_chain": str(ctx.args.target_chain),
            "seq_col": self.seq_col,
            "n_gen_sequences": int(len(gen_seqs)),
            "embedding_dim": int(ref_embs.shape[1]) if hasattr(ref_embs, "shape") else None,
            "plm_tokenizer_name": _PLM_TOKENIZER_NAME,
            "plm_encoder_name": _PLM_ENCODER_NAME,
            "plm_device": self.device,
            "plm_max_len": self.max_len,
            "plm_batch_size": self.batch_size,
        }
        notes.update(ref_notes)

        return MetricResult(added_columns=["fid"], notes=notes)


