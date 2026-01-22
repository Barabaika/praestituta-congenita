from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from .utils import maybe_drop_unnamed_index_cols, norm_seq


def load_reference(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    required = ["heavy_seq", "light_seq", "species"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Reference CSV missing required columns: {missing}. Found: {list(df.columns)}")

    df = df.copy()

    # Prefer an explicit sample_id column. If absent, use a single unnamed index column if present;
    # otherwise fall back to row index.
    if "sample_id" in df.columns:
        df["sample_id"] = pd.to_numeric(df["sample_id"], errors="raise").astype(int)
    else:
        unnamed = [c for c in df.columns if str(c).startswith("Unnamed:")]
        if len(unnamed) == 1:
            cand = pd.to_numeric(df[unnamed[0]], errors="coerce")
            if cand.notna().all():
                df["sample_id"] = cand.astype(int)
                df = df.drop(columns=[unnamed[0]])
            else:
                df["sample_id"] = df.index.astype(int)
                df = maybe_drop_unnamed_index_cols(df)
        else:
            df["sample_id"] = df.index.astype(int)
            df = maybe_drop_unnamed_index_cols(df)

    df["heavy_seq"] = df["heavy_seq"].map(norm_seq)
    df["light_seq"] = df["light_seq"].map(norm_seq)
    df["species"] = df["species"].astype(str).str.strip().str.lower()
    return df


def load_query_long(
    query_csv: Path,
    *,
    n_generations: int,
    sample_id_col: str,
    long_gen_idx_col: str,
    long_seq_col: str,
) -> pd.DataFrame:
    q = pd.read_csv(query_csv, low_memory=False).copy()

    if long_seq_col not in q.columns:
        raise ValueError(
            f"Query CSV must be long format and include column {long_seq_col!r}. "
            f"Found columns: {list(q.columns)[:50]}{' ...' if len(q.columns) > 50 else ''}"
        )

    # sample_id
    if sample_id_col not in q.columns:
        unnamed = [c for c in q.columns if str(c).startswith("Unnamed:")]
        if len(unnamed) == 1:
            q["sample_id"] = pd.to_numeric(q[unnamed[0]], errors="coerce").fillna(q.index).astype(int)
        else:
            q["sample_id"] = q.index.astype(int)
        sample_id_col = "sample_id"
    q["sample_id"] = pd.to_numeric(q[sample_id_col], errors="raise").astype(int)

    # gen_idx
    if long_gen_idx_col in q.columns:
        q["gen_idx"] = pd.to_numeric(q[long_gen_idx_col], errors="raise").astype(int)
    else:
        q["gen_idx"] = q.groupby("sample_id", sort=False).cumcount().astype(int)

    # gen_seq
    q["gen_seq"] = q[long_seq_col].map(norm_seq)

    # Keep only expected generations; allow extra rows in input.
    q = q[q["gen_idx"].between(0, n_generations - 1, inclusive="both")].copy()
    q = maybe_drop_unnamed_index_cols(q)

    return q[["sample_id", "gen_idx", "gen_seq"]]


def ensure_out_dir(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def maybe_read_json(path: Optional[Path]) -> Optional[dict]:
    if path is None:
        return None
    import json

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


