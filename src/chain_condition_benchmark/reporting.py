from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd


def write_per_generation(df: pd.DataFrame, out_dir: Path) -> Path:
    path = out_dir / "per_generation.csv"
    df.to_csv(path, index=False)
    return path


def _idx_of_extreme(g: pd.DataFrame, col: str, kind: str) -> Optional[int]:
    s = pd.to_numeric(g[col], errors="coerce")
    if s.isna().all():
        return None
    idx = int(s.idxmax()) if kind == "max" else int(s.idxmin())
    return int(g.loc[idx, "gen_idx"])


def write_per_sample_best_worst(df_per_gen: pd.DataFrame, out_dir: Path) -> Path:
    # Build best/worst across all numeric metric columns (except ids)
    rows = []
    ignore = {
        "sample_id",
        "gen_idx",
        "species",
        "gen_seq",
        "ref_target_seq",
    }
    if "cond_seq" in df_per_gen.columns:
        ignore.add("cond_seq")
    metric_cols = [
        c
        for c in df_per_gen.columns
        if c not in ignore
    ]

    for sid, g in df_per_gen.groupby("sample_id", sort=False):
        r: Dict[str, Any] = {"sample_id": int(sid), "species": str(g["species"].iloc[0])}
        for col in metric_cols:
            s = pd.to_numeric(g[col], errors="coerce")
            if s.isna().all():
                r[f"{col}_min"] = None
                r[f"{col}_max"] = None
                r[f"{col}_min_gen_idx"] = None
                r[f"{col}_max_gen_idx"] = None
                continue
            r[f"{col}_min"] = float(s.min(skipna=True))
            r[f"{col}_max"] = float(s.max(skipna=True))
            r[f"{col}_min_gen_idx"] = _idx_of_extreme(g, col, "min")
            r[f"{col}_max_gen_idx"] = _idx_of_extreme(g, col, "max")
        rows.append(r)

    per_sample = pd.DataFrame(rows)
    path = out_dir / "per_sample_best_worst.csv"
    per_sample.to_csv(path, index=False)
    return path


def compute_per_sample_best_worst(df_per_gen: pd.DataFrame) -> pd.DataFrame:
    ignore = {
        "sample_id",
        "gen_idx",
        "species",
        "gen_seq",
        "ref_target_seq",
    }
    if "cond_seq" in df_per_gen.columns:
        ignore.add("cond_seq")
    metric_cols = [c for c in df_per_gen.columns if c not in ignore]

    rows = []
    for sid, g in df_per_gen.groupby("sample_id", sort=False):
        r: Dict[str, Any] = {"sample_id": int(sid), "species": str(g["species"].iloc[0])}
        for col in metric_cols:
            s = pd.to_numeric(g[col], errors="coerce")
            if s.isna().all():
                r[f"{col}_min"] = None
                r[f"{col}_max"] = None
                r[f"{col}_min_gen_idx"] = None
                r[f"{col}_max_gen_idx"] = None
                continue
            r[f"{col}_min"] = float(s.min(skipna=True))
            r[f"{col}_max"] = float(s.max(skipna=True))
            r[f"{col}_min_gen_idx"] = _idx_of_extreme(g, col, "min")
            r[f"{col}_max_gen_idx"] = _idx_of_extreme(g, col, "max")
        rows.append(r)
    return pd.DataFrame(rows)


def write_summary_json(
    *,
    per_generation: pd.DataFrame,
    out_dir: Path,
    metrics: list[str],
    target_chain: str,
    n_generations: int,
    species_filter: str,
    aggregation: str,
) -> Path:
    summary: Dict[str, Any] = {
        "metrics": [str(m) for m in metrics],
        "n_samples": int(per_generation["sample_id"].nunique()),
        "target_chain": str(target_chain),
        "n_generations": int(n_generations),
        "species_filter": str(species_filter),
        "aggregation": str(aggregation),
        "agg": {},
    }

    agg = (aggregation or "mean").strip().lower()
    if agg not in {"mean", "min", "max"}:
        raise ValueError(f"summary aggregation must be one of mean|min|max, got {aggregation!r}")

    # Aggregate raw per-generation metric columns, not per-sample best/worst columns.
    ignore = {
        "sample_id",
        "gen_idx",
        "species",
        "gen_seq",
        "ref_target_seq",
    }
    metric_cols = [c for c in per_generation.columns if c not in ignore]

    for col in metric_cols:
        s = pd.to_numeric(per_generation[col], errors="coerce")
        if s.isna().all():
            continue
        if agg == "mean":
            v = s.mean(skipna=True)
        elif agg == "min":
            v = s.min(skipna=True)
        else:
            v = s.max(skipna=True)
        summary["agg"][col] = float(v)

    path = out_dir / "summary.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    return path


