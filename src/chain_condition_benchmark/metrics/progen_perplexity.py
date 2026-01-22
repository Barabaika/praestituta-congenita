from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from ..types import BenchmarkContext
from .base import Metric, MetricResult


def _try_import_torch_and_transformers() -> Tuple[object, object, Optional[object]]:
    """
    Returns (torch, transformers, tokenizers_or_None).
    tokenizers is optional (only needed if using a standalone tokenizer.json).
    """

    import importlib

    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    try:
        tokenizers = importlib.import_module("tokenizers")
    except Exception:
        tokenizers = None
    return torch, transformers, tokenizers


@dataclass(frozen=True)
class _ModelBundle:
    model: Any
    tokenizer: Any  # Either a transformers tokenizer or a tokenizers.Tokenizer
    tokenizer_kind: str  # "transformers" | "tokenizers"
    device: str


def _resolve_device(torch: Any, requested: str) -> str:
    r = (requested or "").strip().lower()
    if r in {"cuda", "gpu"}:
        return "cuda" if bool(getattr(torch, "cuda").is_available()) else "cpu"
    if r in {"auto", ""}:
        return "cuda" if bool(getattr(torch, "cuda").is_available()) else "cpu"
    return requested


def _add_prefix_and_suffix(seqs: List[str]) -> List[str]:
    # ProGen2 likelihood convention: wrap as 1{seq}2
    # (see also https://github.com/enijkamp/progen2/blob/main/likelihood.py)
    out: List[str] = []
    for s in seqs:
        if not isinstance(s, str):
            continue
        s2 = s.replace(" ", "")
        if not s2.startswith("1"):
            s2 = "1" + s2
        if not s2.endswith("2"):
            s2 = s2 + "2"
        out.append(s2)
    return out


def _encode_batch(
    *,
    tokenizer: Any,
    tokenizer_kind: str,
    seqs: List[str],
    max_length: Optional[int],
    add_special_tokens: bool,
) -> Dict[str, Any]:
    if tokenizer_kind == "transformers":
        # Mirror the reference implementation: wrap sequences with 1/2 and disable tokenizer
        # special tokens handling. Also ensure padding works for tokenizers without pad token.
        if add_special_tokens:
            seqs = _add_prefix_and_suffix(seqs)
        if getattr(tokenizer, "pad_token", None) is None:
            # ProGen tokenizers commonly lack a pad token; use eos for padding.
            try:
                tokenizer.pad_token = tokenizer.eos_token
            except Exception:
                pass
        return tokenizer(
            seqs,
            return_tensors="pt",
            return_attention_mask=True,
            padding=True,
            truncation=bool(max_length),
            max_length=max_length,
            add_special_tokens=False,
        )

    # tokenizers.Tokenizer path (standalone tokenizer.json)
    # It doesn't do padding/truncation automatically in a way that's consistent across versions,
    # so we do it manually.
    if add_special_tokens:
        seqs = _add_prefix_and_suffix(seqs)

    enc = [tokenizer.encode(s) for s in seqs]
    ids = [e.ids for e in enc]
    if max_length is not None:
        ids = [x[: int(max_length)] for x in ids]
    max_len = max((len(x) for x in ids), default=0)
    pad_id = 0
    # Best-effort: try to find <|pad|> id from the vocab if available.
    try:
        pad_id = int(tokenizer.token_to_id("<|pad|>") or 0)
    except Exception:
        pad_id = 0

    input_ids = []
    attention_mask = []
    for x in ids:
        pad_n = max_len - len(x)
        input_ids.append(x + [pad_id] * pad_n)
        attention_mask.append([1] * len(x) + [0] * pad_n)
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def _load_model_bundle(
    *,
    ctx: BenchmarkContext,
    model_name_or_path: str,
    tokenizer_name_or_path: Optional[str],
    tokenizer_json: Optional[str],
    trust_remote_code: bool,
    device: str,
) -> _ModelBundle:
    torch, transformers, tokenizers = _try_import_torch_and_transformers()
    device = _resolve_device(torch, device)

    cache_key = (
        "progen_perplexity::"
        + f"model={model_name_or_path}::tok={tokenizer_name_or_path or ''}::tokjson={tokenizer_json or ''}"
        + f"::trc={int(bool(trust_remote_code))}::device={device}"
    )
    cached = ctx.cache.get(cache_key)
    if isinstance(cached, _ModelBundle):
        return cached

    # Tokenizer: prefer explicit tokenizer_json (common for ProGen2 checkpoints),
    # else use transformers AutoTokenizer.
    if tokenizer_json:
        if tokenizers is None:
            raise ImportError("tokenizers is required when using tokenizer_json")
        tok = tokenizers.Tokenizer.from_file(str(tokenizer_json))
        tokenizer_kind = "tokenizers"
    else:
        tok_src = tokenizer_name_or_path or model_name_or_path
        tok = transformers.AutoTokenizer.from_pretrained(tok_src, trust_remote_code=bool(trust_remote_code))
        tokenizer_kind = "transformers"

    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        trust_remote_code=bool(trust_remote_code),
    )
    model.eval()
    model.to(device)

    bundle = _ModelBundle(model=model, tokenizer=tok, tokenizer_kind=tokenizer_kind, device=device)
    ctx.cache[cache_key] = bundle
    return bundle


class ProGenPerplexityMetric(Metric):
    """
    Compute per-sequence perplexity under a (ProGen/ProGen2-style) causal LM.

    Adds:
    - progen_nll: mean negative log likelihood per token (natural log)
    - progen_ppl: exp(progen_nll)

    Optional dependency: torch + transformers (and optionally tokenizers if using tokenizer_json).
    """

    name = "progen_perplexity"

    def __init__(
        self,
        *,
        model_name_or_path: Optional[str] = None,
        model_type: Optional[str] = None,  # "base" | "oas" (maps to hugohrban/progen2-{type})
        tokenizer_name_or_path: Optional[str] = None,
        tokenizer_json: Optional[str] = None,
        seq_col: str = "gen_seq",
        batch_size: int = 4,
        max_length: Optional[int] = None,
        add_special_tokens: bool = True,
        trust_remote_code: bool = True,
        device: str = "auto",
    ):
        mt = None if model_type is None else str(model_type).strip().lower()
        if mt in {"", "none"}:
            mt = None
        if mt is not None and mt not in {"base", "oas"}:
            raise ValueError(f"model_type must be one of base|oas (or null), got {model_type!r}")

        # Prefer explicit model_name_or_path. Otherwise, allow a convenient base/oas switch.
        if model_name_or_path is None or not str(model_name_or_path).strip():
            if mt is None:
                mt = "base"
            resolved_model = f"hugohrban/progen2-{mt}"
        else:
            resolved_model = str(model_name_or_path).strip()

        self.model_type = mt
        self.model_name_or_path = resolved_model
        self.tokenizer_name_or_path = None if tokenizer_name_or_path is None else str(tokenizer_name_or_path)
        self.tokenizer_json = None if tokenizer_json is None else str(tokenizer_json)
        self.seq_col = str(seq_col)
        self.batch_size = int(batch_size)
        self.max_length = None if max_length is None else int(max_length)
        self.add_special_tokens = bool(add_special_tokens)
        self.trust_remote_code = bool(trust_remote_code)
        self.device = str(device)

    def apply(self, df: pd.DataFrame, ctx: BenchmarkContext) -> MetricResult:
        df["progen_nll"] = None
        df["progen_ppl"] = None

        if self.seq_col not in df.columns:
            return MetricResult(
                added_columns=["progen_nll", "progen_ppl"],
                notes={"progen_available": False, "error": f"missing seq_col {self.seq_col!r}"},
            )

        try:
            torch, _transformers, _tokenizers = _try_import_torch_and_transformers()
        except Exception as e:
            return MetricResult(
                added_columns=["progen_nll", "progen_ppl"],
                notes={
                    "progen_available": False,
                    "error": f"missing optional deps (torch/transformers): {e}",
                },
            )

        try:
            bundle = _load_model_bundle(
                ctx=ctx,
                model_name_or_path=self.model_name_or_path,
                tokenizer_name_or_path=self.tokenizer_name_or_path,
                tokenizer_json=self.tokenizer_json,
                trust_remote_code=self.trust_remote_code,
                device=self.device,
            )
        except Exception as e:
            return MetricResult(
                added_columns=["progen_nll", "progen_ppl"],
                notes={"progen_available": False, "error": f"model/tokenizer load failed: {e}"},
            )

        seqs_raw = df[self.seq_col].tolist()
        idx_and_seqs: List[Tuple[int, str]] = [
            (i, s) for i, s in enumerate(seqs_raw) if isinstance(s, str) and s.strip()
        ]
        if not idx_and_seqs:
            return MetricResult(
                added_columns=["progen_nll", "progen_ppl"],
                notes={
                    "progen_available": True,
                    "n_scored": 0,
                    "device": bundle.device,
                    "model": self.model_name_or_path,
                    "model_type": self.model_type,
                },
            )

        # Batched scoring
        try:
            import torch.nn.functional as F  # type: ignore
        except Exception:
            F = None
        n_scored = 0

        with torch.no_grad():
            for start in range(0, len(idx_and_seqs), max(1, self.batch_size)):
                batch = idx_and_seqs[start : start + max(1, self.batch_size)]
                b_idx = [i for i, _ in batch]
                b_seqs = [s for _, s in batch]

                enc = _encode_batch(
                    tokenizer=bundle.tokenizer,
                    tokenizer_kind=bundle.tokenizer_kind,
                    seqs=b_seqs,
                    max_length=self.max_length,
                    add_special_tokens=self.add_special_tokens,
                )

                # Normalize to torch tensors on device
                if bundle.tokenizer_kind == "transformers":
                    input_ids = enc["input_ids"].to(bundle.device)
                    attention_mask = enc.get("attention_mask", None)
                    if attention_mask is None:
                        attention_mask = torch.ones_like(input_ids)
                    else:
                        attention_mask = attention_mask.to(bundle.device)
                else:
                    input_ids = torch.tensor(enc["input_ids"], dtype=torch.long, device=bundle.device)
                    attention_mask = torch.tensor(enc["attention_mask"], dtype=torch.long, device=bundle.device)

                # Run model (use autocast on CUDA for speed, mirroring the reference metric).
                use_amp = str(bundle.device).startswith("cuda")
                if use_amp and hasattr(torch, "autocast"):
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        out = bundle.model(input_ids=input_ids, attention_mask=attention_mask)
                else:
                    out = bundle.model(input_ids=input_ids, attention_mask=attention_mask)
                logits = out.logits

                # Shift for causal LM loss: predict token[t] from token[t-1]
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = input_ids[:, 1:].contiguous()
                shift_mask = attention_mask[:, 1:].contiguous().to(dtype=torch.float32)

                if F is None:
                    loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
                    per_tok = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
                    per_tok = per_tok.view(shift_labels.size(0), shift_labels.size(1))
                else:
                    # Match reference shape logic: CE over [B, V, T] vs [B, T]
                    per_tok = F.cross_entropy(
                        input=shift_logits.transpose(1, 2),
                        target=shift_labels,
                        reduction="none",
                    )
                per_tok = per_tok * shift_mask

                denom = shift_mask.sum(dim=1).clamp_min(1.0)
                nll = per_tok.sum(dim=1) / denom
                ppl = torch.exp(nll)

                for row_i, nll_i, ppl_i in zip(b_idx, nll.detach().cpu().tolist(), ppl.detach().cpu().tolist()):
                    df.at[row_i, "progen_nll"] = float(nll_i)
                    df.at[row_i, "progen_ppl"] = float(ppl_i)
                    n_scored += 1

        return MetricResult(
            added_columns=["progen_nll", "progen_ppl"],
            notes={
                "progen_available": True,
                "n_scored": int(n_scored),
                "device": str(bundle.device),
                "model": str(self.model_name_or_path),
                "model_type": self.model_type,
                "tokenizer_json": self.tokenizer_json,
                "max_length": self.max_length,
                "batch_size": int(self.batch_size),
            },
        )


