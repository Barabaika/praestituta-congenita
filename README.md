# Praestituta Congenita

Benchmark antibody chain-conditioning generations against a reference paired dataset.

## What it does

- Loads a **reference CSV** with `heavy_seq`, `light_seq`, `species` (+ optional `sample_id`)
- Loads a **query CSV in long format**: one generation per row with `sample_id` and `gen_seq` (+ optional `gen_idx`)
- Joins on `sample_id`
- Runs a configurable list of metrics (optional dependencies are auto-detected)
- Writes:
  - `per_generation.csv`
  - `per_sample_best_worst.csv`
  - `summary.json`

## Install

This package is designed to run inside your existing environment.

Minimum dependency:
- `pandas`

Optional metrics:
- `python-Levenshtein` for faster Levenshtein distance
- `anarci` for chain type / germline-derived fields
- `ImmunoMatch` for ImmunoMatch score (human-only)
- `torch` + `transformers` for ProGen perplexity (`progen_perplexity`)
  - supports `options.model_type: "base"|"oas"` mapping to `hugohrban/progen2-{type}` (or set `model_name_or_path` directly)
- `torch` + `transformers` for IgBert pair cosine distances (see `scripts/igbert_pair_cosdist.py`)
- `torch` + `transformers` for IgBert cosine distances vs PigGen / Dima-Cosmos generated pairs (see `scripts/igbert_pair_cosdist_generated.py`)

## Quickstart

From this directory:

```bash
python -m chain_condition_benchmark \
  --reference-csv /path/to/chain_cond_benchmark.csv \
  --query-csv /path/to/query_long.csv \
  --n-generations 32 \
  --target-chain heavy \
  --out-dir /tmp/bench_out \
  --summary-aggregation mean \
  --config configs/default.json
```

Config controls which metrics run (see `configs/default.json`). The summary includes a `metrics` list; there is no separate "benchmark name" knob.


