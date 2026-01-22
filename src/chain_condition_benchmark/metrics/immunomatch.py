from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import tempfile

import numpy as np
import pandas as pd
from scipy.stats import percentileofscore

from ..types import BenchmarkContext
from .base import Metric, MetricResult
from .anarci import AnarciAnn, _annotate_with_anarci

from ImmunoMatch import pairing_scores_batches


def _normalize_light_chain_type(x: object) -> Optional[str]:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return None
    s = str(x).strip().upper()
    if not s:
        return None
    # Common normalizations.
    if s in {"K", "KAPPA"}:
        return "IGK"
    if s in {"L", "LAMBDA"}:
        return "IGL"
    if "IGK" in s or "KAPPA" in s:
        return "IGK"
    if "IGL" in s or "LAMBDA" in s:
        return "IGL"
    return s


def _percentile_rank(score: float, background: np.ndarray) -> float:
    """
    `scipy.stats.percentileofscore(..., kind="rank") / 100.0`.
    Returns value in [0, 1].
    """
    if background.size == 0 or score is None or (isinstance(score, float) and np.isnan(score)):
        return float("nan")
    bg = np.asarray(background, dtype=float)
    bg = bg[~np.isnan(bg)]
    if bg.size == 0:
        return float("nan")
    return float(percentileofscore(bg, float(score), kind="rank") / 100.0)


def _default_fp_csv_path(target_chain: str) -> Path:
    """
    Best-effort repo-local default:
      <repo>/results/pc_bench_v2/FP/FP_{heavy,light}.csv
    """
    # This file lives at <repo>/src/chain_condition_benchmark/metrics/immunomatch.py
    repo_root = Path(__file__).resolve().parents[3]
    name = "FP_heavy.csv" if str(target_chain).lower() == "heavy" else "FP_light.csv"
    return repo_root / "results" / "pc_bench_v2" / "FP" / name


def _load_fp_scores_by_sample(fp_csv: Path) -> Dict[int, np.ndarray]:
    fp = pd.read_csv(fp_csv)
    if "sample_id" not in fp.columns or "immunomatch_score" not in fp.columns:
        raise ValueError(
            f"FP CSV must contain columns sample_id and immunomatch_score; got columns={list(fp.columns)} from {fp_csv}"
        )
    fp["sample_id"] = pd.to_numeric(fp["sample_id"], errors="coerce")
    fp["immunomatch_score"] = pd.to_numeric(fp["immunomatch_score"], errors="coerce")
    fp = fp.dropna(subset=["sample_id", "immunomatch_score"]).copy()
    fp["sample_id"] = fp["sample_id"].astype(int)

    out: Dict[int, np.ndarray] = {}
    for sid, g in fp.groupby("sample_id", sort=False):
        out[int(sid)] = g["immunomatch_score"].to_numpy(dtype=float, copy=True)
    return out


def _try_immunomatch_scores(pairs: pd.DataFrame) -> Optional[pd.DataFrame]:
    """
    `pairs` must have columns: heavy_seq, light_seq, and optionally - light_chain_type
    returns a dataframe with `pairing_scores` column
    """

    needed = {"heavy_seq", "light_seq"}
    missing = [c for c in needed if c not in pairs.columns]
    if missing:
        raise ValueError(f"ImmunoMatch requires columns {sorted(needed)}; missing: {missing}")

    # ImmunoMatch API expects a CSV filepath, not a DataFrame.
    with tempfile.TemporaryDirectory(prefix="immunomatch_") as td:
        if "light_chain_type" not in pairs.columns:
            csv_path = f"{td}/pairs.csv"
            pairs.to_csv(csv_path, index=False)
            res = pairing_scores_batches(csv_path, "heavy_seq", "light_seq", "fraternalilab/immunomatch")
        else:
            lt = pairs["light_chain_type"].map(_normalize_light_chain_type)
            kappa_mask = lt.fillna("").str.contains("IGK")
            lambda_mask = lt.fillna("").str.contains("IGL")
            kappa_data = pairs.loc[kappa_mask].copy()
            lambda_data = pairs.loc[lambda_mask].copy()
            print('found kappa chains', kappa_data.shape[0])
            print('found lambda chains', lambda_data.shape[0])

            k_path = f"{td}/kappa.csv"
            l_path = f"{td}/lambda.csv"
            kappa_data.to_csv(k_path, index=False)
            lambda_data.to_csv(l_path, index=False)

            # IMPORTANT: preserve original indices from `pairs` when merging results.
            # ImmunoMatch returns RangeIndex starting at 0 for each CSV, so naive concat
            # creates duplicate indices (0..N) and later `reindex(...)` fails.
            parts: list[pd.DataFrame] = []
            if not kappa_data.empty:
                k_res = pairing_scores_batches(k_path, "heavy_seq", "light_seq", "fraternalilab/immunomatch-kappa")
                if len(k_res) != len(kappa_data):
                    raise ValueError(
                        f"ImmunoMatch(kappa) returned {len(k_res)} rows, expected {len(kappa_data)}."
                    )
                k_res = k_res.copy()
                k_res.index = kappa_data.index
                parts.append(k_res)
            if not lambda_data.empty:
                l_res = pairing_scores_batches(l_path, "heavy_seq", "light_seq", "fraternalilab/immunomatch-lambda")
                if len(l_res) != len(lambda_data):
                    raise ValueError(
                        f"ImmunoMatch(lambda) returned {len(l_res)} rows, expected {len(lambda_data)}."
                    )
                l_res = l_res.copy()
                l_res.index = lambda_data.index
                parts.append(l_res)

            res = pd.concat(parts, axis=0).sort_index() if parts else pd.DataFrame()

    # Align to caller's row index, for stable assignment back into the full benchmark df.
    if res is not None and len(res) == len(pairs) and not res.index.equals(pairs.index):
        res = res.copy()
        res.index = pairs.index

    return res


class ImmunoMatchMetric(Metric):
    name = "immunomatch"

    def apply(self, df: pd.DataFrame, ctx: BenchmarkContext) -> MetricResult:
        args = ctx.args

        # Human-only scoring.
        df["immunomatch_score"] = None
        df["immunomatch_percentile"] = None
        is_human = df["species"] == "human"
        if not bool(is_human.any()):
            return MetricResult(
                added_columns=["immunomatch_score", "immunomatch_percentile"],
                notes={"immunomatch_ran": False},
            )

        pairs = df[is_human].copy()
        if args.target_chain == "heavy":
            # generated heavy + conditioned light
            pairs["heavy_seq"] = pairs["gen_seq"]
            pairs["light_seq"] = pairs["cond_seq"]
        else:
            pairs["heavy_seq"] = pairs["cond_seq"]
            pairs["light_seq"] = pairs["gen_seq"]

        # Light chain type: use provided column from query if present, else try infer via ANARCI metric cache.
        if args.light_type_col in pairs.columns:
            pairs["light_chain_type"] = pairs[args.light_type_col].map(_normalize_light_chain_type)
        elif args.add_light_type:
            # Infer via ANARCI on the light sequence.
            l_seqs = [
                (f"lt::{sid}::{gi}", s)
                for sid, gi, s in zip(pairs["sample_id"], pairs["gen_idx"], pairs["light_seq"])
                if s is not None
            ]
            l_ann = _annotate_with_anarci(l_seqs)
            lt = []
            for sid, gi, s in zip(pairs["sample_id"].tolist(), pairs["gen_idx"].tolist(), pairs["light_seq"].tolist()):
                if s is None:
                    lt.append(None)
                    continue
                a = l_ann.get(f"lt::{sid}::{gi}", AnarciAnn(ok=False))
                lt.append(_normalize_light_chain_type(a.chain_type))
            pairs["light_chain_type"] = lt

        score_df = _try_immunomatch_scores(pairs)
        if score_df is not None and "pairing_scores" in score_df.columns:
            # Align back to the original benchmark df by index.
            df.loc[is_human, "immunomatch_score"] = score_df["pairing_scores"].reindex(pairs.index)

        # ---- Percentile scoring (per row) vs FP negative distribution (per sample_id) ----
        fp_csv = getattr(args, "immunomatch_fp_csv", None)
        if fp_csv is None:
            fp_csv = _default_fp_csv_path(str(args.target_chain))
        else:
            fp_csv = Path(fp_csv)

        fp_available = False
        fp_error: Optional[str] = None
        fp_map: Optional[Dict[int, np.ndarray]] = None

        try:
            cache_key = f"immunomatch_fp_map::{str(args.target_chain).lower()}::{str(fp_csv)}"
            if cache_key in ctx.cache:
                fp_map = ctx.cache[cache_key]
            else:
                if fp_csv.exists():
                    fp_map = _load_fp_scores_by_sample(fp_csv)
                    ctx.cache[cache_key] = fp_map
            fp_available = fp_map is not None
        except Exception as e:  # pragma: no cover
            fp_error = str(e)
            fp_available = False
            fp_map = None

        if fp_map is not None:
            # Compute percentile per generation row (score vs FP scores for that sample_id).
            human_idx = df.index[is_human]
            sids = pd.to_numeric(df.loc[human_idx, "sample_id"], errors="coerce").astype("Int64")
            scores = pd.to_numeric(df.loc[human_idx, "immunomatch_score"], errors="coerce")
            out = []
            for sid, sc in zip(sids.tolist(), scores.tolist()):
                if sid is None or pd.isna(sid) or sc is None or (isinstance(sc, float) and np.isnan(sc)):
                    out.append(np.nan)
                    continue
                bg = fp_map.get(int(sid))
                if bg is None:
                    out.append(np.nan)
                    continue
                out.append(_percentile_rank(float(sc), bg))
            df.loc[human_idx, "immunomatch_percentile"] = out

        return MetricResult(
            added_columns=["immunomatch_score", "immunomatch_percentile"],
            notes={
                "immunomatch_available": score_df is not None,
                "immunomatch_fp_available": fp_available,
                "immunomatch_fp_csv": str(fp_csv),
                "immunomatch_fp_error": fp_error,
            },
        )


