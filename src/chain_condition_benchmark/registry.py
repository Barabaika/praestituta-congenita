from __future__ import annotations

from typing import Any, Dict

from .metrics.base import Metric


def build_metric(name: str, options: Dict[str, Any]) -> Metric:
    n = (name or "").strip().lower()
    if n in {"fid"}:
        from .metrics.fid import FIDMetric

        return FIDMetric(
            reference_csv=options.get("reference_csv", None),
            tp_csv=options.get("tp_csv", None),
            seq_col=str(options.get("seq_col", "gen_seq")),
            max_len=options.get("max_len", None),
            device=str(options.get("device", "auto")),
            batch_size=int(options.get("batch_size", 256)),
        )
    if n in {"lev", "levenshtein"}:
        from .metrics.levenshtein import LevenshteinMetric

        return LevenshteinMetric()
    if n in {"anarci"}:
        from .metrics.anarci import AnarciMetric

        return AnarciMetric(include_vj_family_matches=bool(options.get("include_vj_family_matches", False)))
    if n in {"immunomatch", "immuno_match"}:
        from .metrics.immunomatch import ImmunoMatchMetric

        return ImmunoMatchMetric()
    if n in {"cd095", "cd_095", "cd@0.95", "cd0.95"}:
        from .metrics.cd095 import CD095Metric

        return CD095Metric(
            num_samples=int(options.get("num_samples", 512)),
            coverage=float(options.get("coverage", 0.8)),
            cov_mode=int(options.get("cov_mode", 0)),
            cluster_mode=int(options.get("cluster_mode", 1)),
            seq_col=str(options.get("seq_col", "gen_seq")),
            seed=int(options.get("seed", 0)),
        )
    if n in {"progen", "progen_ppl", "progen_perplexity", "progen-perplexity"}:
        from .metrics.progen_perplexity import ProGenPerplexityMetric

        return ProGenPerplexityMetric(
            model_name_or_path=options.get("model_name_or_path", None),
            model_type=options.get("model_type", None),
            tokenizer_name_or_path=options.get("tokenizer_name_or_path", None),
            tokenizer_json=options.get("tokenizer_json", None),
            seq_col=str(options.get("seq_col", "gen_seq")),
            batch_size=int(options.get("batch_size", 4)),
            max_length=options.get("max_length", None),
            add_special_tokens=bool(options.get("add_special_tokens", True)),
            trust_remote_code=bool(options.get("trust_remote_code", True)),
            device=str(options.get("device", "auto")),
        )
    raise ValueError(f"Unknown metric: {name!r}")


