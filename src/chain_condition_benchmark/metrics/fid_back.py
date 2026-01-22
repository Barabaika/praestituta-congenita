from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import linalg
import warnings

from ..types import BenchmarkContext
from ..utils import norm_seq
from .base import Metric, MetricResult


AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"  # 20 canonical amino acids
AA_WITH_UNK = AA_ALPHABET + "X"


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


def _encode_sequences_kmer(
    sequences: Iterable[str],
    *,
    alphabet: str = AA_WITH_UNK,
) -> np.ndarray:
    """
    Simple, dependency-light embedding for protein-like sequences:
    - length (1 feature)
    - 1-mer normalized frequency (|A|)
    - 2-mer normalized frequency (|A|^2)

    Unknown characters are mapped to "X".
    """
    idx = {c: i for i, c in enumerate(alphabet)}
    unk_i = idx.get("X", len(alphabet) - 1)
    a = len(alphabet)
    d = 1 + a + (a * a)

    seqs = [s for s in sequences if isinstance(s, str) and s]
    out = np.zeros((len(seqs), d), dtype=np.float64)

    for r, s in enumerate(seqs):
        s = s.strip().upper()
        if not s:
            continue
        ids = [idx.get(ch, unk_i) for ch in s]
        L = len(ids)
        out[r, 0] = float(L)

        # 1-mers
        for i in ids:
            out[r, 1 + i] += 1.0
        out[r, 1 : 1 + a] /= float(L)

        # 2-mers
        if L >= 2:
            off = 1 + a
            for i in range(L - 1):
                bi = (ids[i] * a) + ids[i + 1]
                out[r, off + bi] += 1.0
            out[r, off : off + a * a] /= float(L - 1)

    return out


def _activation_stats(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = np.mean(x, axis=0)
    sigma = np.cov(x, rowvar=False)
    return mu, sigma


def _frechet_distance(mu1: np.ndarray, sigma1: np.ndarray, mu2: np.ndarray, sigma2: np.ndarray, eps: float = 1e-6) -> float:
    """
    Numpy/SciPy implementation of Frechet distance (FID).
    """
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)

    if mu1.shape != mu2.shape:
        raise ValueError(f"Mean vectors have different shapes: {mu1.shape} vs {mu2.shape}")
    if sigma1.shape != sigma2.shape:
        raise ValueError(f"Covariances have different shapes: {sigma1.shape} vs {sigma2.shape}")

    diff = mu1 - mu2

    # Product might be almost singular.
    cov_prod = sigma1.dot(sigma2)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        covmean, info = linalg.sqrtm(cov_prod, disp=False)
        warned = any(getattr(x, "category", None) is not None for x in w)

    if (not np.isfinite(covmean).all()) or (info is not None and int(info) != 0) or warned:
        offset = np.eye(sigma1.shape[0], dtype=np.float64) * float(eps)
        covmean, info2 = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset), disp=False)
        if (not np.isfinite(covmean).all()) or (info2 is not None and int(info2) != 0):
            # Last-resort: increase regularization slightly.
            offset = np.eye(sigma1.shape[0], dtype=np.float64) * float(eps * 100.0)
            covmean, _ = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset), disp=False)

    # Numerical error might give slight imaginary component.
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = float(np.max(np.abs(covmean.imag)))
            raise ValueError(f"Imaginary component {m}")
        covmean = covmean.real

    tr_covmean = float(np.trace(covmean))
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2.0 * tr_covmean)


class FIDMetric(Metric):
    """
    Run-level FID between:
    - generated sequences in the benchmark run (df['gen_seq'])
    - reference distribution from baselines/test.csv (heavy_seq or light_seq)

    IMPORTANT: reference sequences are filtered to exclude any sequences that appear in TP
    dataset `pc_bench_2.csv` (same target chain column).
    """

    name = "fid"

    def __init__(
        self,
        *,
        reference_csv: Optional[str] = None,
        tp_csv: Optional[str] = None,
        seq_col: str = "gen_seq",
    ):
        self.reference_csv = Path(reference_csv) if reference_csv else _default_reference_csv()
        self.tp_csv = Path(tp_csv) if tp_csv else _default_tp_csv()
        self.seq_col = str(seq_col)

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
        cache_key = f"fid_ref_embs::{str(ctx.args.target_chain).lower()}::{str(self.reference_csv)}::{str(self.tp_csv)}"
        ref_notes: Dict[str, Any] = {}
        if cache_key in ctx.cache:
            ref_embs = ctx.cache[cache_key]
        else:
            ref_seqs, ref_notes = _load_reference_sequences(
                reference_csv=self.reference_csv,
                tp_csv=self.tp_csv,
                target_chain=str(ctx.args.target_chain),
            )
            ref_embs = _encode_sequences_kmer(ref_seqs)
            ctx.cache[cache_key] = ref_embs

        # Need at least 2 samples for a stable covariance estimate.
        fid_value: float
        error: Optional[str] = None
        try:
            if ref_embs is None or len(ref_embs) < 2 or len(gen_seqs) < 2:
                fid_value = float("nan")
            else:
                gen_embs = _encode_sequences_kmer(gen_seqs)
                if len(gen_embs) < 2:
                    fid_value = float("nan")
                else:
                    m1, s1 = _activation_stats(gen_embs)
                    m2, s2 = _activation_stats(ref_embs)
                    fid_value = _frechet_distance(m1, s1, m2, s2)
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
        }
        notes.update(ref_notes)

        return MetricResult(added_columns=["fid"], notes=notes)


