from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class MetricSpec:
    name: str
    options: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BenchmarkConfig:
    metrics: List[MetricSpec]

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "BenchmarkConfig":
        # NOTE: `benchmark_name` used to exist but was only used as a label in summary.json.
        # It is intentionally ignored now to avoid confusion (metrics selection is controlled
        # solely by `metrics`).
        raw = d.get("metrics", [])
        if not isinstance(raw, list):
            raise TypeError("config.metrics must be a list")
        specs: List[MetricSpec] = []
        for item in raw:
            if isinstance(item, str):
                specs.append(MetricSpec(name=item))
                continue
            if isinstance(item, dict):
                metric_name = item.get("name")
                if not isinstance(metric_name, str) or not metric_name.strip():
                    raise ValueError("Each metric entry must have a non-empty string 'name'")
                opts = item.get("options", {})
                if opts is None:
                    opts = {}
                if not isinstance(opts, dict):
                    raise TypeError(f"Metric {metric_name!r} options must be a dict")
                specs.append(MetricSpec(name=metric_name, options=opts))
                continue
            raise TypeError("Each metric entry must be a string or object with {name, options?}")
        return BenchmarkConfig(metrics=specs)


@dataclass(frozen=True)
class BenchmarkRunArgs:
    reference_csv: Path
    query_csv: Path
    out_dir: Path
    n_generations: int
    target_chain: str  # "heavy" | "light"
    species_class: str
    sample_id_col: str
    long_gen_idx_col: str
    long_seq_col: str
    light_type_col: str = "light_chain_type"
    add_light_type: bool = False
    # Optional path to a "negative / background" FP per-generation CSV containing `sample_id` and
    # `immunomatch_score`. If provided, ImmunoMatch metric can compute per-row percentiles.
    immunomatch_fp_csv: Optional[Path] = None
    summary_aggregation: str = "mean"  # mean|min|max across per-sample columns in summary.json


@dataclass
class BenchmarkContext:
    """
    Mutable context shared across metrics.
    Metrics may stash intermediate results here if needed.
    """

    args: BenchmarkRunArgs
    cache: Dict[str, Any] = field(default_factory=dict)


