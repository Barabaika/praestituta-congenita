#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


def _norm_seq(s: str) -> str:
    return str(s or "").strip().replace("-", "").replace(" ", "")


def _simple_species(raw: str) -> str:
    s = (raw or "").strip().lower()
    if "human" in s:
        return "human"
    if "mouse" in s or "mus" in s:
        return "mouse"
    if "rat" in s:
        return "rat"
    return "unknown"


def _load_run_cfg(run_cfg_path: Path):
    """
    Load AbBFN2 run config yaml (OmegaConf) to discover:
    - sequence_variables for region FASTAs
    - dm_key + unknown_value for properties.hdf5 fields
    """
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(str(run_cfg_path))
    if "data_mode" not in cfg:
        raise ValueError(f"Invalid run config: missing `data_mode`: {run_cfg_path}")
    return cfg


def _handler_field(dm_cfg: Any, field: str, default: Any = None) -> Any:
    try:
        return dm_cfg.get("handler", {}).get(field, default)
    except Exception:
        return default


def _collect_sequence_variables(run_cfg) -> Dict[str, str]:
    seq_vars: Dict[str, str] = {}
    for dm_name, dm_cfg in run_cfg.data_mode.items():
        seq_var = _handler_field(dm_cfg, "sequence_variable", None)
        if seq_var:
            seq_vars[str(dm_name)] = str(seq_var)
    return seq_vars


def _collect_property_specs(run_cfg) -> Dict[str, Dict[str, Any]]:
    """
    Returns mapping: dm_name -> {"dm_key": str, "unknown_value": Any, "kind": str}
    kind in {"species","light_locus","gene","gene_family","cdr_len","scalar","flag","other_discrete"}
    """
    specs: Dict[str, Dict[str, Any]] = {}
    for dm_name, dm_cfg in run_cfg.data_mode.items():
        dm_name = str(dm_name)
        handler = getattr(dm_cfg, "handler", None)
        if handler is None:
            continue

        dm_key = None
        if "dm_key" in handler:
            dm_key = str(handler.dm_key)
        elif "metric" in handler:
            # TapFlagsHandler uses metric -> dm_key = metric + "_flag"
            dm_key = str(handler.metric) + "_flag"
        elif dm_name == "species":
            # SpeciesDataModeHandler default dm_key is "species".
            dm_key = "species"
        elif dm_name == "light_locus":
            # LLocusDataModeHandler default dm_key is "l_locus" (note: DM name differs).
            dm_key = "l_locus"

        if dm_key is None:
            continue

        unknown_value = handler.get("unknown_value", None) if hasattr(handler, "get") else None

        kind = "other_discrete"
        if dm_name == "species":
            kind = "species"
        elif dm_name == "light_locus":
            kind = "light_locus"
        elif dm_name.endswith("_gene"):
            kind = "gene"
        elif dm_name.endswith("_family"):
            kind = "gene_family"
        elif dm_name.endswith("_length"):
            kind = "cdr_len"
        elif dm_name.endswith("_flag"):
            kind = "flag"
        else:
            # heuristics: scalar continuous DMs in this repo are tap_* and *_identity
            if dm_name.startswith("tap_") or dm_name.endswith("_identity"):
                kind = "scalar"

        specs[dm_name] = {"dm_key": dm_key, "unknown_value": unknown_value, "kind": kind}

    return specs


def _write_fasta(path: Path, sequences: List[str], ids: List[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for sid, seq in zip(ids, sequences):
            f.write(f">{int(sid)}\n{seq}\n")


def main() -> None:
    p = argparse.ArgumentParser(
        description=(
            "Prepare AbBFN2 inpainting inputs from a chain_condition_benchmark reference CSV. "
            "Writes region FASTAs + properties.hdf5 in an AbBFN2-loadable directory."
        )
    )
    p.add_argument("--reference-csv", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory containing input files for AbBFN2.")
    p.add_argument(
        "--run-cfg",
        type=Path,
        default=Path("/home/jovyan/shevtsov/chain_condition/baselines/AbBFN2/experiments/configs/run/run.yaml"),
        help="Path to AbBFN2 run config (to discover data mode file names).",
    )
    p.add_argument("--max-rows", type=int, default=0, help="Optional cap on number of rows to export (0 = no cap).")
    p.add_argument(
        "--sample-id-col",
        type=str,
        default="sample_id",
        help="If present, use this column as sample_id; else fall back to row index.",
    )
    p.add_argument(
        "--species-col",
        type=str,
        default="species",
        help="Reference species column (used to populate AbBFN2 'species' data mode).",
    )
    args = p.parse_args()

    df = pd.read_csv(args.reference_csv, low_memory=False)
    for col in ("heavy_seq", "light_seq"):
        if col not in df.columns:
            raise KeyError(f"Reference CSV missing required column {col!r}. Found: {list(df.columns)}")

    if args.max_rows and int(args.max_rows) > 0:
        df = df.head(int(args.max_rows)).copy()

    if args.sample_id_col in df.columns:
        sample_ids = pd.to_numeric(df[args.sample_id_col], errors="raise").astype(int).tolist()
    else:
        sample_ids = list(range(len(df)))

    heavy_seqs = [_norm_seq(x) for x in df["heavy_seq"].astype(str).tolist()]
    light_seqs = [_norm_seq(x) for x in df["light_seq"].astype(str).tolist()]
    if args.species_col in df.columns:
        species = [_simple_species(x) for x in df[args.species_col].astype(str).tolist()]
    else:
        species = ["unknown"] * len(df)

    # Split into IMGT regions using abnumber (ANARCI-backed).
    import abnumber

    regions_h: Dict[str, List[str]] = {k: [] for k in ("fwr1", "cdr1", "fwr2", "cdr2", "fwr3", "cdr3", "fwr4")}
    regions_l: Dict[str, List[str]] = {k: [] for k in ("fwr1", "cdr1", "fwr2", "cdr2", "fwr3", "cdr3", "fwr4")}

    for h, l in zip(heavy_seqs, light_seqs):
        h_num = abnumber.Chain(h, scheme="imgt", cdr_definition="imgt")
        l_num = abnumber.Chain(l, scheme="imgt", cdr_definition="imgt")

        regions_h["fwr1"].append(str(h_num.fr1_seq))
        regions_h["cdr1"].append(str(h_num.cdr1_seq))
        regions_h["fwr2"].append(str(h_num.fr2_seq))
        regions_h["cdr2"].append(str(h_num.cdr2_seq))
        regions_h["fwr3"].append(str(h_num.fr3_seq))
        regions_h["cdr3"].append(str(h_num.cdr3_seq))
        regions_h["fwr4"].append(str(h_num.fr4_seq))

        regions_l["fwr1"].append(str(l_num.fr1_seq))
        regions_l["cdr1"].append(str(l_num.cdr1_seq))
        regions_l["fwr2"].append(str(l_num.fr2_seq))
        regions_l["cdr2"].append(str(l_num.cdr2_seq))
        regions_l["fwr3"].append(str(l_num.fr3_seq))
        regions_l["cdr3"].append(str(l_num.cdr3_seq))
        regions_l["fwr4"].append(str(l_num.fr4_seq))

    # Load AbBFN2 run config to discover the canonical file names.
    run_cfg = _load_run_cfg(args.run_cfg)
    seq_vars = _collect_sequence_variables(run_cfg)
    prop_specs = _collect_property_specs(run_cfg)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save sample id manifest for downstream joining.
    pd.DataFrame({"row_idx": list(range(len(sample_ids))), "sample_id": sample_ids}).to_csv(
        out_dir / "sample_ids.csv", index=False
    )

    # Write region FASTAs for all sequence variables AbBFN2 expects.
    # We map AbBFN2 DM names to abnumber regions.
    dm_to_seq: Dict[str, List[str]] = {
        "h_fwr1_seq": regions_h["fwr1"],
        "h_cdr1_seq": regions_h["cdr1"],
        "h_fwr2_seq": regions_h["fwr2"],
        "h_cdr2_seq": regions_h["cdr2"],
        "h_fwr3_seq": regions_h["fwr3"],
        "h_cdr3_seq": regions_h["cdr3"],
        "h_fwr4_seq": regions_h["fwr4"],
        "l_fwr1_seq": regions_l["fwr1"],
        "l_cdr1_seq": regions_l["cdr1"],
        "l_fwr2_seq": regions_l["fwr2"],
        "l_cdr2_seq": regions_l["cdr2"],
        "l_fwr3_seq": regions_l["fwr3"],
        "l_cdr3_seq": regions_l["cdr3"],
        "l_fwr4_seq": regions_l["fwr4"],
    }

    for dm_name, seq_var in seq_vars.items():
        if dm_name not in dm_to_seq:
            # Sequence DMs in the shipped config are expected to be the 14 IMGT regions.
            continue
        fasta_path = out_dir / f"{seq_var}.fasta"
        _write_fasta(fasta_path, dm_to_seq[dm_name], sample_ids)

    # Build properties.hdf5 with defaults (unknown) + consistent CDR lengths.
    from abbfn2.data_mode_handler.utils import write_to_hdf5

    props: Dict[str, Any] = {}
    for dm_name, spec in prop_specs.items():
        dm_key = spec["dm_key"]
        kind = spec["kind"]
        unknown_value = spec.get("unknown_value", None)

        # Some handlers store under derived keys in properties.hdf5.
        # In particular, GeneFamilyHandler uses f"{dm_key}_family".
        store_key = f"{dm_key}_family" if kind == "gene_family" else dm_key

        if kind == "species":
            props[store_key] = species
        elif kind in {"light_locus", "gene", "gene_family", "flag"}:
            # Store as plain Python strings list; this is reliably serializable by write_to_hdf5
            # (np.ndarray with dtype=object is not).
            props[store_key] = ["unknown"] * len(sample_ids)
        elif kind == "cdr_len":
            # The handler dm_key is like "h_cdr1_len" / "l_cdr3_len"
            if dm_key.startswith("h_cdr"):
                idx = int(dm_key[len("h_cdr")])  # 1/2/3
                props[store_key] = np.array(
                    [len(regions_h[f"cdr{idx}"][i]) for i in range(len(sample_ids))], dtype=int
                )
            elif dm_key.startswith("l_cdr"):
                idx = int(dm_key[len("l_cdr")])
                props[store_key] = np.array(
                    [len(regions_l[f"cdr{idx}"][i]) for i in range(len(sample_ids))], dtype=int
                )
            else:
                props[store_key] = np.array([-1] * len(sample_ids), dtype=int)
        elif kind == "scalar":
            # Use handler-provided unknown_value if present; otherwise pick a safe default 0.0.
            val = float(unknown_value) if unknown_value is not None else 0.0
            props[store_key] = np.array([[val] for _ in sample_ids], dtype=float)
        else:
            # Other discrete labels: store as list[str] for robust h5py serialization.
            props[store_key] = ["unknown"] * len(sample_ids)

    write_to_hdf5(str(out_dir / "properties.hdf5"), props, delete_if_exists=True)


if __name__ == "__main__":
    main()


