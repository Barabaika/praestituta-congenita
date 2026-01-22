from __future__ import annotations

from dataclasses import dataclass
from typing import List

import pandas as pd


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    errors: List[str]


def validate_reference(df: pd.DataFrame) -> ValidationResult:
    errors: List[str] = []
    for c in ["sample_id", "heavy_seq", "light_seq", "species"]:
        if c not in df.columns:
            errors.append(f"reference missing column {c!r}")
    if "sample_id" in df.columns:
        if pd.to_numeric(df["sample_id"], errors="coerce").isna().any():
            errors.append("reference.sample_id contains non-numeric values")
    return ValidationResult(ok=not errors, errors=errors)


def validate_query_long(df: pd.DataFrame) -> ValidationResult:
    errors: List[str] = []
    for c in ["sample_id", "gen_idx", "gen_seq"]:
        if c not in df.columns:
            errors.append(f"query missing column {c!r}")
    if "sample_id" in df.columns and pd.to_numeric(df["sample_id"], errors="coerce").isna().any():
        errors.append("query.sample_id contains non-numeric values")
    if "gen_idx" in df.columns and pd.to_numeric(df["gen_idx"], errors="coerce").isna().any():
        errors.append("query.gen_idx contains non-numeric values")
    return ValidationResult(ok=not errors, errors=errors)


def validate_joined(df: pd.DataFrame) -> ValidationResult:
    errors: List[str] = []
    for c in ["sample_id", "gen_idx", "species", "gen_seq", "ref_target_seq", "cond_seq"]:
        if c not in df.columns:
            errors.append(f"joined df missing column {c!r}")
    return ValidationResult(ok=not errors, errors=errors)


