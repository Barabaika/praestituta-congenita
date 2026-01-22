from __future__ import annotations

from typing import Optional

import pandas as pd

from ..types import BenchmarkContext
from .base import Metric, MetricResult


def _levenshtein_distance_py(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            ins = cur[j - 1] + 1
            dele = prev[j] + 1
            sub = prev[j - 1] + (0 if ca == cb else 1)
            cur.append(min(ins, dele, sub))
        prev = cur
    return prev[-1]


def levenshtein_distance(a: Optional[str], b: Optional[str]) -> Optional[int]:
    if a is None or b is None:
        return None
    try:
        import Levenshtein  # type: ignore

        return int(Levenshtein.distance(a, b))
    except Exception:
        return _levenshtein_distance_py(a, b)


class LevenshteinMetric(Metric):
    name = "levenshtein"

    def apply(self, df: pd.DataFrame, ctx: BenchmarkContext) -> MetricResult:
        # Requires: ref_target_seq, gen_seq
        dists = [
            levenshtein_distance(a, b)
            for a, b in zip(df["ref_target_seq"].tolist(), df["gen_seq"].tolist())
        ]
        df["lev_dist"] = dists
        df["lev_dist_norm"] = [
            (d / len(r) if (d is not None and isinstance(r, str) and len(r) > 0) else None)
            for d, r in zip(dists, df["ref_target_seq"].tolist())
        ]
        return MetricResult(added_columns=["lev_dist", "lev_dist_norm"], notes={})


