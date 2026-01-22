from __future__ import annotations

import math
import re
from typing import Optional

import pandas as pd


def norm_seq(x: object) -> Optional[str]:
    if x is None:
        return None
    if isinstance(x, float) and math.isnan(x):
        return None
    s = str(x).strip().upper()
    if not s or s in {"NAN", "NONE"}:
        return None
    s = re.sub(r"\s+", "", s)
    return s or None


def maybe_drop_unnamed_index_cols(df: pd.DataFrame) -> pd.DataFrame:
    drop = [c for c in df.columns if str(c).startswith("Unnamed:")]
    return df.drop(columns=drop) if drop else df


def parse_species_filter(spec: str) -> Optional[set[str]]:
    s = (spec or "").strip().lower()
    if not s or s == "all":
        return None
    if s == "human":
        return {"human"}
    if s == "nonhuman":
        return None  # handled as "not human"
    return {x.strip().lower() for x in s.split(",") if x.strip()}


