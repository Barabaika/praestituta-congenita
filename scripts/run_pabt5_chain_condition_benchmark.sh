#!/usr/bin/env bash
set -euo pipefail

# Runs pAbT5 to generate N conditional generations per sample for:
# - target-chain=heavy (generate VH given VL)
# - target-chain=light (generate VL given VH)
# Then runs the chain_condition_benchmark in env `praestituta-congenita`.
#
# Requires two conda envs:
# - `pabt5`: for running pAbT5 inference (transformers/torch/etc)
# - `praestituta-congenita`: for running the benchmark
#
# Usage:
# bash scripts/run_pabt5_chain_condition_benchmark.sh \
#   --reference-csv /abs/path/to/praestituta-congenita_benchmark_100seqs.csv \
#   --n-generations 100 \
#   --out-root /home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/pabt5_chain_condition_benchmark_100seqs/

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PABT5_DIR="/home/jovyan/shevtsov/chain_condition/baselines/pAbT5"

REFERENCE_CSV="/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/pc_bench_from_dima_test.csv"
N_GENERATIONS="100"
OUT_ROOT="/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/pc_bench_from_dima_test/pabt5"
MAX_ROWS="0"

PABT5_ENV="pabt5"
BENCH_ENV="praestituta-congenita"

CHECKPOINT_DIR="${PABT5_DIR}/model_ckpt"
USE_CUDA="true"
CUDA_DEVICE="1"
FULL_PRECISION="false"
TEMPERATURE="1.0"
TOP_P="0.9"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --reference-csv) REFERENCE_CSV="$2"; shift 2;;
    --n-generations) N_GENERATIONS="$2"; shift 2;;
    --out-root) OUT_ROOT="$2"; shift 2;;
    --max-rows) MAX_ROWS="$2"; shift 2;;
    --checkpoint-dir) CHECKPOINT_DIR="$2"; shift 2;;
    --pabt5-env) PABT5_ENV="$2"; shift 2;;
    --bench-env) BENCH_ENV="$2"; shift 2;;
    --temperature) TEMPERATURE="$2"; shift 2;;
    --top-p) TOP_P="$2"; shift 2;;
    --use-cuda) USE_CUDA="$2"; shift 2;;
    --cuda-device) CUDA_DEVICE="$2"; shift 2;;
    --full-precision) FULL_PRECISION="$2"; shift 2;;
    *) echo "Unknown arg: $1" >&2; exit 2;;
  esac
done

OUT_ROOT="$(readlink -f "${OUT_ROOT}")"
WORK_DIR="${OUT_ROOT}/pabt5_work"
mkdir -p "${WORK_DIR}"

run_target () {
  local TARGET_CHAIN="$1"
  local OUT_DIR="${OUT_ROOT}/pabt5_${TARGET_CHAIN}"
  mkdir -p "${OUT_DIR}"

  local CONDITION_CHAIN=""
  if [[ "${TARGET_CHAIN}" == "heavy" ]]; then
    CONDITION_CHAIN="light"
  else
    CONDITION_CHAIN="heavy"
  fi

  local INPUT_FASTA="${WORK_DIR}/input_condition_${CONDITION_CHAIN}.fasta"
  local GENERATED_FASTA="${OUT_DIR}/generated.fasta"
  local QUERY_CSV="${OUT_DIR}/query_long.csv"
  
  echo "[0/5] Ensuring benchmark deps exist in env=${BENCH_ENV} (regex)..."
  if ! conda run -n "${BENCH_ENV}" env PYTHONNOUSERSITE=1 python -c "import regex" >/dev/null 2>&1; then
    conda run -n "${BENCH_ENV}" env PYTHONNOUSERSITE=1 PIP_NO_USER=1 python -m pip install --no-user "regex"
  fi
  
  echo "[1/4] Preparing conditioning FASTA (chain=${CONDITION_CHAIN})..."
  conda run -n "${BENCH_ENV}" python "${ROOT_DIR}/scripts/pabt5_prepare_fasta_from_reference.py" \
    --reference-csv "${REFERENCE_CSV}" \
    --out-fasta "${INPUT_FASTA}" \
    --chain "${CONDITION_CHAIN}" \
    --max-rows "${MAX_ROWS}"

  echo "[2/4] pAbT5 generation for target-chain=${TARGET_CHAIN} (N=${N_GENERATIONS}) in env=${PABT5_ENV}..."
  local PABT5_ARGS=(
    python "${PABT5_DIR}/inference.py"
    --input_fasta "${INPUT_FASTA}"
    --checkpoint_dir "${CHECKPOINT_DIR}"
    --generate_fasta "${GENERATED_FASTA}"
    --temperature "${TEMPERATURE}"
    --top_p "${TOP_P}"
    --num_return_sequences "${N_GENERATIONS}"
  )
  if [[ "${USE_CUDA}" == "true" ]]; then
    PABT5_ARGS+=( --use_cuda )
  fi
  if [[ "${FULL_PRECISION}" == "true" ]]; then
    PABT5_ARGS+=( --full_precision )
  fi
  conda run -n "${PABT5_ENV}" env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" "${PABT5_ARGS[@]}"

  echo "[3/4] Converting generated FASTA -> query_long.csv..."
  conda run -n "${BENCH_ENV}" python "${ROOT_DIR}/scripts/pabt5_generated_fasta_to_query_long.py" \
    --generated-fasta "${GENERATED_FASTA}" \
    --out-query-csv "${QUERY_CSV}"

  echo "[4/4] Running chain_condition_benchmark for target-chain=${TARGET_CHAIN} in env=${BENCH_ENV}..."
  conda run -n "${BENCH_ENV}" env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" python "${ROOT_DIR}/benchmark_chain_condition.py" \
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

echo "Done."
echo "Outputs:"
echo "  - ${OUT_ROOT}/pabt5_heavy/bench_out"
echo "  - ${OUT_ROOT}/pabt5_light/bench_out"


