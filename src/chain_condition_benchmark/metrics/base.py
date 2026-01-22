from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Sequence

import pandas as pd

from ..types import BenchmarkContext


@dataclass(frozen=True)
class MetricResult:
    added_columns: Sequence[str]
    notes: Dict[str, Any]


class Metric(ABC):
    """
    Metrics operate on the joined per-generation dataframe and add new columns.
    """

    name: str

    @abstractmethod
    def apply(self, df: pd.DataFrame, ctx: BenchmarkContext) -> MetricResult:  # pragma: no cover
        raise NotImplementedError


