#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional

import pandas as pd


try:
    # Requested import style (must be at module level; Python forbids `import *` inside functions).
    from ImmunoMatch import *  # type: ignore  # noqa: F401,F403
    from ImmunoMatch import run_immunomatch_batches as _run_immunomatch_batches  # type: ignore

    _IMMUNOMATCH_IMPORT_ERROR: Optional[Exception] = None
except Exception as _e:  # pragma: no cover
    _run_immunomatch_batches = None  # type: ignore[assignment]
    _IMMUNOMATCH_IMPORT_ERROR = _e


def _try_immunomatch_scores(pairs: pd.DataFrame) -> Optional[pd.Series]:
    """
    Compute ImmunoMatch scores using the installed ImmunoMatch package.

    Expected usage (per your instruction):
      - `from ImmunoMatch import *`
      - `run_immunomatch_batches(data, hseq_col, lseq_col, ltype_col)`
    """
    if _run_immunomatch_batches is None:  # pragma: no cover
        raise RuntimeError(
            "ImmunoMatch is not installed. Install it from PyPI:\n"
            "  python -m pip install ImmunoMatch\n"
            f"Original error: {_IMMUNOMATCH_IMPORT_ERROR}"
        )

    needed = {"heavy_seq", "light_seq", "light_chain_type"}
    missing = [c for c in sorted(needed) if c not in pairs.columns]
    if missing:
        raise ValueError(f"Missing required columns for ImmunoMatch scoring: {missing}")

    try:
        res = _run_immunomatch_batches(pairs, "heavy_seq", "light_seq", "light_chain_type")
    except ValueError as e:  # pragma: no cover
        raise RuntimeError(
            "ImmunoMatch failed while scoring batches. This often happens when the input batch CSV is empty\n"
            "or when `pairing_scores_batches` couldn't tokenize sequences and returned an empty score list.\n"
            f"Original error: {e}"
        )
    if isinstance(res, pd.Series):
        return res
    if isinstance(res, pd.DataFrame):
        # PyPI ImmunoMatch returns `pairing_scores`
        if "pairing_scores" in res.columns:
            return res["pairing_scores"]
        if "score" in res.columns:
            return res["score"]
        # num_cols = [c for c in res.columns if pd.api.types.is_numeric_dtype(res[c])]
        # if num_cols:
        #     return res[num_cols[0]]
    return None


def _infer_light_chain_type_anarci(light_seqs: pd.Series, ids: pd.Series) -> list[Optional[str]]:
    """
    Infer light chain type (K/L) via ANARCI if installed.
    """
    try:
        from chain_condition_benchmark.metrics.anarci import AnarciAnn, _annotate_with_anarci
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "ANARCI inference requested but Praestituta Congenita ANARCI helpers could not be imported.\n"
            f"Original error: {e}"
        )

    ids_and_seqs = [(f"lt::{sid}", s) for sid, s in zip(ids.tolist(), light_seqs.tolist()) if isinstance(s, str)]
    ann = _annotate_with_anarci(ids_and_seqs)
    out: list[Optional[str]] = []
    for sid, s in zip(ids.tolist(), light_seqs.tolist()):
        if not isinstance(s, str):
            out.append(None)
            continue
        a = ann.get(f"lt::{sid}", AnarciAnn(ok=False))
        out.append(a.chain_type)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Compute ImmunoMatch scores for reference paired sequences.")
    p.add_argument("--reference-csv", type=Path, required=True, help="Reference CSV with heavy_seq, light_seq, species.")
    p.add_argument(
        "--out-csv",
        type=Path,
        default=None,
        help="Output CSV path (default: <out-dir>/reference_immunomatch_scores.csv).",
    )
    p.add_argument("--out-dir", type=Path, default=Path("."), help="Output directory used if --out-csv not set.")
    p.add_argument(
        "--species",
        type=str,
        default="human",
        help="Which species to score: human|all (ImmunoMatch is trained on human; default=human).",
    )
    p.add_argument(
        "--light-type-col",
        type=str,
        default="light_chain_type",
        help="Optional column in reference CSV with light chain type (K/L).",
    )
    p.add_argument(
        "--infer-light-type",
        choices=["auto", "anarci", "none"],
        default="auto",
        help="If light type column is missing, how to infer it (auto tries ANARCI).",
    )
    p.add_argument(
        "--default-light-type",
        type=str,
        default="",
        help="Fallback light chain type to use when missing (e.g. 'K' or 'L').",
    )
    args = p.parse_args()

    # Use the benchmark's loader for consistent parsing + sample_id handling.
    from chain_condition_benchmark.io import ensure_out_dir, load_reference

    out_dir = ensure_out_dir(args.out_dir)
    out_csv = args.out_csv or (out_dir / "reference_immunomatch_scores.csv")

    ref = load_reference(args.reference_csv)
    if args.species.strip().lower() != "all":
        ref = ref[ref["species"] == "human"].copy()

    if ref.empty:
        raise SystemExit("No reference rows to score after filtering.")

    pairs = ref[["sample_id", "species", "heavy_seq", "light_seq"]].copy()
    pairs = pairs.rename(columns={"heavy_seq": "heavy_seq", "light_seq": "light_seq"})

    # Light chain type: prefer explicit column; else infer.
    if args.light_type_col in ref.columns:
        pairs["light_chain_type"] = (
            ref[args.light_type_col].astype(str).str.strip().str.upper().str[:1].replace({"N": None, "": None})
        )
    else:
        pairs["light_chain_type"] = None

    if pairs["light_chain_type"].isna().any():
        mode = args.infer_light_type
        if mode == "auto":
            mode = "anarci"
        if mode == "anarci":
            try:
                inferred = _infer_light_chain_type_anarci(pairs["light_seq"], pairs["sample_id"])
                pairs["light_chain_type"] = pairs["light_chain_type"].fillna(pd.Series(inferred, index=pairs.index))
            except Exception as e:
                # If ANARCI is missing and user provided a fallback, keep going.
                if args.default_light_type:
                    pass
                else:
                    raise

        if args.default_light_type:
            dlt = args.default_light_type.strip().upper()[:1]
            pairs["light_chain_type"] = pairs["light_chain_type"].fillna(dlt)

    # ImmunoMatch (PyPI) splits κ/λ by checking whether the provided ltype column contains
    # substring "IGK" or "IGL" (see `run_immunomatch_batches`). If we inferred just "K"/"L",
    # normalize to "IGK"/"IGL" so ImmunoMatch does not drop all rows.
    def _norm_ltype(x: object) -> Optional[str]:
        if x is None:
            return None
        s = str(x).strip().upper()
        if not s or s in {"NAN", "NONE"}:
            return None
        if "IGK" in s:
            return s
        if "IGL" in s:
            return s
        if s == "K":
            return "IGK"
        if s == "L":
            return "IGL"
        return s

    pairs["light_chain_type"] = pairs["light_chain_type"].map(_norm_ltype)

    lt_str = pairs["light_chain_type"].astype(str)
    n_igk = int(lt_str.str.contains("IGK", na=False).sum())
    n_igl = int(lt_str.str.contains("IGL", na=False).sum())
    n_none = int(pairs["light_chain_type"].isna().sum())
    print(f"light_chain_type: IGK={n_igk} IGL={n_igl} missing={n_none}")

    # Stable row id so we can align scores back even if ImmunoMatch shuffles/filters.
    pairs["_row_id"] = pairs.index.astype(int)

    # Run ImmunoMatch.
    # ImmunoMatch writes intermediate `kappa_data.csv` / `lambda_data.csv` into the current working directory.
    # Put those files into out_dir (not the repo root).
    old_cwd = Path.cwd()
    os.chdir(out_dir)
    try:
        scored_df = pairs[["_row_id", "heavy_seq", "light_seq", "light_chain_type"]].copy()
        scores = _try_immunomatch_scores(scored_df)
    finally:
        os.chdir(old_cwd)
    if scores is None:
        raise SystemExit("ImmunoMatch did not return a usable score series/dataframe.")

    pairs["immunomatch_score"] = pd.NA
    # Normal case: scoring kept full row order (same length).
    if len(scores) == len(scored_df):
        pairs.loc[scored_df["_row_id"].values, "immunomatch_score"] = list(scores.values)
    else:
        print(
            f"WARNING: score length {len(scores)} does not match input rows {len(scored_df)}; "
            "leaving missing scores."
        )
    pairs.to_csv(out_csv, index=False)

    s = pd.to_numeric(pairs["immunomatch_score"], errors="coerce")
    print(f"Wrote: {out_csv}")
    print(f"n_pairs={pairs.shape[0]}  mean={float(s.mean(skipna=True)):.4f}  std={float(s.std(skipna=True)):.4f}  "
          f"min={float(s.min(skipna=True)):.4f}  max={float(s.max(skipna=True)):.4f}")


if __name__ == "__main__":
    main()


