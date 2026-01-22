from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import pandas as pd

from ..types import BenchmarkContext
from .base import Metric, MetricResult


def _deep_find_first(obj: Any, keys: Sequence[str]) -> Optional[Any]:
    if obj is None:
        return None
    if isinstance(obj, dict):
        for k in keys:
            if k in obj:
                return obj.get(k)
        for v in obj.values():
            found = _deep_find_first(v, keys)
            if found is not None:
                return found
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            found = _deep_find_first(v, keys)
            if found is not None:
                return found
    return None


def _gene_family(gene: Optional[str]) -> Optional[str]:
    if gene is None:
        return None
    s = str(gene).strip().upper()
    if not s or s in {"N/A", "NA", "NONE"}:
        return None
    m = re.match(r"^(IG[HKL][VJ]\d+)", s)
    return m.group(1) if m else None


@dataclass
class AnarciAnn:
    ok: bool
    chain_type: Optional[str] = None  # H/K/L (best-effort)
    v_gene: Optional[str] = None
    j_gene: Optional[str] = None
    v_family: Optional[str] = None
    j_family: Optional[str] = None


def _annotate_with_anarci(ids_and_seqs: Sequence[Tuple[str, str]]) -> Dict[str, AnarciAnn]:
    out: Dict[str, AnarciAnn] = {sid: AnarciAnn(ok=False) for sid, _ in ids_and_seqs}
    if not ids_and_seqs:
        return out

    try:
        from anarci import anarci as anarci_run  # type: ignore
    except Exception:
        return out

    kwargs: Dict[str, Any] = {"scheme": "imgt"}
    try:
        kwargs["assign_germline"] = True
    except Exception:
        pass

    try:
        numbering, alignment_details, hit_tables = anarci_run(list(ids_and_seqs), **kwargs)
    except TypeError:
        numbering, alignment_details, hit_tables = anarci_run(list(ids_and_seqs), scheme="imgt")
    except Exception:
        return out

    for i, (sid, _seq) in enumerate(ids_and_seqs):
        domains = numbering[i] if i < len(numbering) else None
        ok = bool(domains)
        ann = AnarciAnn(ok=ok)

        if i < len(alignment_details):
            ann.chain_type = _deep_find_first(alignment_details[i], ["chain_type", "chain", "type"])
        if ann.chain_type is None and i < len(hit_tables):
            ann.chain_type = _deep_find_first(hit_tables[i], ["chain_type", "chain", "type"])

        if i < len(hit_tables):
            ann.v_gene = _deep_find_first(hit_tables[i], ["v_gene", "v_call", "v"])
            ann.j_gene = _deep_find_first(hit_tables[i], ["j_gene", "j_call", "j"])
        if i < len(alignment_details) and (ann.v_gene is None and ann.j_gene is None):
            ann.v_gene = _deep_find_first(alignment_details[i], ["v_gene", "v_call", "v"])
            ann.j_gene = _deep_find_first(alignment_details[i], ["j_gene", "j_call", "j"])

        if ann.chain_type is not None:
            ann.chain_type = str(ann.chain_type).strip().upper()
            if ann.chain_type.startswith("HEAVY"):
                ann.chain_type = "H"
            elif ann.chain_type.startswith("KAPPA"):
                ann.chain_type = "K"
            elif ann.chain_type.startswith("LAMBDA"):
                ann.chain_type = "L"

        if ann.v_gene is not None:
            ann.v_gene = str(ann.v_gene).strip()
        if ann.j_gene is not None:
            ann.j_gene = str(ann.j_gene).strip()

        ann.v_family = _gene_family(ann.v_gene)
        ann.j_family = _gene_family(ann.j_gene)
        out[sid] = ann

    return out


class AnarciMetric(Metric):
    name = "anarci"

    def __init__(self, *, include_vj_family_matches: bool = False):
        self.include_vj_family_matches = bool(include_vj_family_matches)

    def apply(self, df: pd.DataFrame, ctx: BenchmarkContext) -> MetricResult:
        try:
            import anarci  # type: ignore  # noqa: F401

            anarci_installed = True
        except Exception:
            anarci_installed = False

        # ANARCI annotations (optional): for reference target (once per sample_id) and generated (per row).
        # Requires: sample_id, gen_idx, ref_target_seq, gen_seq

        # Reference target chain annotations
        ref_unique = (
            df[["sample_id", "ref_target_seq"]]
            .drop_duplicates(subset=["sample_id"], keep="first")
            .copy()
        )
        ref_ids_and_seqs = [
            (f"ref::{sid}", seq)
            for sid, seq in zip(ref_unique["sample_id"].tolist(), ref_unique["ref_target_seq"].tolist())
            if seq is not None
        ]
        ann_ref_raw = _annotate_with_anarci(ref_ids_and_seqs)
        ref_ann: Dict[str, AnarciAnn] = {}
        for k, ann in ann_ref_raw.items():
            try:
                sid = int(str(k).split("::", 1)[1])
                ref_ann[str(sid)] = ann
            except Exception:
                continue

        # Generated annotations
        gen_ids_and_seqs = [
            (f"gen::{sid}::{gi}", seq)
            for sid, gi, seq in zip(df["sample_id"].tolist(), df["gen_idx"].tolist(), df["gen_seq"].tolist())
            if seq is not None
        ]
        gen_ann = _annotate_with_anarci(gen_ids_and_seqs)

        def ann_for_ref(sid: int) -> AnarciAnn:
            return ref_ann.get(str(sid), AnarciAnn(ok=False))

        def ann_for_gen(sid: int, gi: int) -> AnarciAnn:
            return gen_ann.get(f"gen::{sid}::{gi}", AnarciAnn(ok=False))

        chain_match = []
        anarci_ok = []
        vfam_match = []
        jfam_match = []

        for sid, gi in zip(df["sample_id"].tolist(), df["gen_idx"].tolist()):
            ra = ann_for_ref(int(sid))
            ga = ann_for_gen(int(sid), int(gi))

            anarci_ok.append(1 if ga.ok else 0)
            if ra.chain_type and ga.chain_type:
                chain_match.append(1 if ra.chain_type == ga.chain_type else 0)
            else:
                chain_match.append(None)

            if self.include_vj_family_matches:
                if ra.v_family and ga.v_family:
                    vfam_match.append(1 if ra.v_family == ga.v_family else 0)
                else:
                    vfam_match.append(None)
                if ra.j_family and ga.j_family:
                    jfam_match.append(1 if ra.j_family == ga.j_family else 0)
                else:
                    jfam_match.append(None)

        df["anarci_ok"] = anarci_ok
        df["anarci_chain_type_match"] = chain_match

        added = ["anarci_ok", "anarci_chain_type_match"]
        if self.include_vj_family_matches:
            df["anarci_v_family_match"] = vfam_match
            df["anarci_j_family_match"] = jfam_match
            added += ["anarci_v_family_match", "anarci_j_family_match"]

        return MetricResult(added_columns=added, notes={"anarci_installed": anarci_installed})


