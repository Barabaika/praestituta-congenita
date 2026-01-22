#!/usr/bin/env bash
set -euo pipefail

# Runs p-IgGen to generate N conditional generations per sample for:
# - target-chain=heavy (generate VH given VL)
# - target-chain=light (generate VL given VH)
# Then runs the chain_condition_benchmark in env `praestituta-congenita`.
#
# Requires two conda envs:
# - `piggen`: for running p-IgGen (transformers/torch/click)
# - `praestituta-congenita`: for running the benchmark
#
# Usage:
# bash scripts/run_piggen_chain_condition_benchmark.sh \
#   --reference-csv /abs/path/to/praestituta-congenita_benchmark_100seqs.csv \
#   --n-generations 100 \
#   --out-root /home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/piggen_chain_condition_benchmark_100seqs/

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PIGGEN_DIR="/home/jovyan/shevtsov/chain_condition/baselines/p-IgGen"

# bench v1
# REFERENCE_CSV="/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/praestituta-congenita_benchmark_100seqs.csv"
# bench v2
REFERENCE_CSV="/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/pc_bench_from_dima_test.csv"

N_GENERATIONS="100"
# OUT_ROOT="/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/piggen_chain_condition_benchmark_100seqs"
OUT_ROOT="/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/pc_bench_from_dima_test/piggen"
MAX_ROWS="0"

PIGGEN_ENV="piggen"
BENCH_ENV="praestituta-congenita"

CUDA_DEVICE="0"
DEVICE="cuda" # piggen CLI device: cuda|cpu|mps
TOP_P="0.95"
TEMP="1.2"
DEVELOPABLE="false"
CACHE_DIR=""
RESUME="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --reference-csv) REFERENCE_CSV="$2"; shift 2;;
    --n-generations) N_GENERATIONS="$2"; shift 2;;
    --out-root) OUT_ROOT="$2"; shift 2;;
    --max-rows) MAX_ROWS="$2"; shift 2;;
    --piggen-env) PIGGEN_ENV="$2"; shift 2;;
    --bench-env) BENCH_ENV="$2"; shift 2;;
    --cuda-device) CUDA_DEVICE="$2"; shift 2;;
    --device) DEVICE="$2"; shift 2;;
    --top-p) TOP_P="$2"; shift 2;;
    --temp) TEMP="$2"; shift 2;;
    --developable) DEVELOPABLE="$2"; shift 2;;
    --cache-dir) CACHE_DIR="$2"; shift 2;;
    --resume) RESUME="1"; shift 1;;
    *) echo "Unknown arg: $1" >&2; exit 2;;
  esac
done

OUT_ROOT="$(readlink -f "${OUT_ROOT}")"
WORK_DIR="${OUT_ROOT}/piggen_work"
mkdir -p "${WORK_DIR}"

echo "[0/5] Ensuring p-IgGen package is installed in env=${PIGGEN_ENV}..."
if ! conda run -n "${PIGGEN_ENV}" python -c "import piggen" >/dev/null 2>&1; then
  echo "  p-IgGen not importable; installing editable package..."
  conda run -n "${PIGGEN_ENV}" python -m pip install -e "${PIGGEN_DIR}"
fi
echo "[0/5] Ensuring benchmark deps exist in env=${BENCH_ENV} (datasets)..."
if ! conda run -n "${BENCH_ENV}" env PYTHONNOUSERSITE=1 python -c "import datasets" >/dev/null 2>&1; then
  conda run -n "${BENCH_ENV}" env PYTHONNOUSERSITE=1 PIP_NO_USER=1 python -m pip install --no-user "datasets"
fi
echo "[0/5] Ensuring benchmark deps exist in env=${BENCH_ENV} (regex)..."
if ! conda run -n "${BENCH_ENV}" env PYTHONNOUSERSITE=1 python -c "import regex" >/dev/null 2>&1; then
  conda run -n "${BENCH_ENV}" env PYTHONNOUSERSITE=1 PIP_NO_USER=1 python -m pip install --no-user "regex"
fi

run_target () {
  local TARGET_CHAIN="$1"
  local OUT_DIR="${OUT_ROOT}/piggen_${TARGET_CHAIN}"
  mkdir -p "${OUT_DIR}"

  local CONDITION_CHAIN=""
  if [[ "${TARGET_CHAIN}" == "heavy" ]]; then
    CONDITION_CHAIN="light"
  else
    CONDITION_CHAIN="heavy"
  fi

  local INPUT_TXT="${WORK_DIR}/input_condition_${CONDITION_CHAIN}.txt"
  local SAMPLE_IDS_CSV="${WORK_DIR}/sample_ids_${CONDITION_CHAIN}.csv"

  local GENERATED_TXT="${OUT_DIR}/generated.txt"
  local QUERY_CSV="${OUT_DIR}/query_long.csv"

  if [[ "${RESUME}" == "1" && -s "${INPUT_TXT}" && -s "${SAMPLE_IDS_CSV}" ]]; then
    echo "[1/5] Resume: reusing existing conditioning input (${CONDITION_CHAIN})"
  else
    echo "[1/5] Preparing conditioning chain txt (chain=${CONDITION_CHAIN})..."
    conda run -n "${BENCH_ENV}" python "${ROOT_DIR}/scripts/piggen_prepare_chain_txt_from_reference.py" \
      --reference-csv "${REFERENCE_CSV}" \
      --out-txt "${INPUT_TXT}" \
      --out-sample-ids-csv "${SAMPLE_IDS_CSV}" \
      --chain "${CONDITION_CHAIN}" \
      --max-rows "${MAX_ROWS}"
  fi

  if [[ "${RESUME}" == "1" && -s "${GENERATED_TXT}" ]]; then
    echo "[2/5] Resume: found existing ${GENERATED_TXT}; skipping generation"
  else
    echo "[2/5] p-IgGen generation for target-chain=${TARGET_CHAIN} (N=${N_GENERATIONS}) in env=${PIGGEN_ENV}..."
    local PIGGEN_ARGS=( piggen_generate
      --n_sequences "${N_GENERATIONS}"
      --top_p "${TOP_P}"
      --temp "${TEMP}"
      --output_file "${GENERATED_TXT}"
      --device "${DEVICE}"
    )
    if [[ "${DEVELOPABLE}" == "true" ]]; then
      PIGGEN_ARGS+=( --developable )
    fi
    if [[ -n "${CACHE_DIR}" ]]; then
      PIGGEN_ARGS+=( --cache_dir "${CACHE_DIR}" )
    fi
    if [[ "${TARGET_CHAIN}" == "heavy" ]]; then
      # generate heavy given light
      PIGGEN_ARGS+=( --light_chain_file "${INPUT_TXT}" )
    else
      # generate light given heavy
      PIGGEN_ARGS+=( --heavy_chain_file "${INPUT_TXT}" )
    fi

    conda run -n "${PIGGEN_ENV}" env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" "${PIGGEN_ARGS[@]}"
  fi

  echo "[3/5] Converting p-IgGen generated txt -> query_long.csv..."
  conda run -n "${BENCH_ENV}" python "${ROOT_DIR}/scripts/piggen_generated_txt_to_query_long.py" \
    --generated-txt "${GENERATED_TXT}" \
    --sample-ids-csv "${SAMPLE_IDS_CSV}" \
    --n-generations "${N_GENERATIONS}" \
    --out-query-csv "${QUERY_CSV}"

  echo "[4/5] Running chain_condition_benchmark for target-chain=${TARGET_CHAIN} in env=${BENCH_ENV}..."
  conda run -n "${BENCH_ENV}" env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" \
    python "${ROOT_DIR}/benchmark_chain_condition.py" \
      --reference-csv "${REFERENCE_CSV}" \
      --query-csv "${QUERY_CSV}" \
      --n-generations "${N_GENERATIONS}" \
      --target-chain "${TARGET_CHAIN}" \
      --out-dir "${OUT_DIR}/bench_out" \
      --config "${ROOT_DIR}/configs/default.json" \
      --summary-aggregation mean
}

run_target heavy
run_target light

echo "[5/5] Done."
echo "Outputs:"
echo "  - ${OUT_ROOT}/piggen_heavy/bench_out"
echo "  - ${OUT_ROOT}/piggen_light/bench_out"


