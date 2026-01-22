#!/usr/bin/env bash
set -euo pipefail

# Runs AbBFN2 (inpaint) to generate N conditional generations per sample for:
# - target-chain=heavy (generate VH regions given VL regions)
# - target-chain=light (generate VL regions given VH regions)
# Then runs the chain_condition_benchmark in env `praestituta-congenita`.
#
# Requires two conda envs:
# - `abbfn2`: for running AbBFN2 (jax/flax/abnumber)
# - `praestituta-congenita`: for running the benchmark
#
# Usage:
# bash scripts/run_abbfn2_chain_condition_benchmark.sh \
#   --reference-csv /abs/path/to/praestituta-congenita_benchmark_100seqs.csv \
#   --n-generations 100 \
#   --out-root /home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/abbfn2_chain_condition_benchmark_100seqs/

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ABBFN2_DIR="/home/jovyan/shevtsov/chain_condition/baselines/AbBFN2"

REFERENCE_CSV="/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/praestituta-congenita_benchmark_100seqs.csv"
N_GENERATIONS="100"
OUT_ROOT="/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/abbfn2_chain_condition_benchmark_100seqs"
MAX_ROWS="0"

ABBFN2_ENV="abbfn2"
BENCH_ENV="praestituta-congenita"
CUDA_DEVICE="1"

NUM_STEPS="300"
NUM_PARTICLES="4"
TWIST_SCALE="1.0"
BATCH_SIZE="1"
SEED_BASE="42"

# JAX runtime knobs:
# - First-call compilation happens on CPU; to make progress visible:
JAX_LOG_COMPILES="1"
# - Avoid huge up-front GPU memory reservation (helps nvtop/nvidia-smi look sane):
XLA_PYTHON_CLIENT_PREALLOCATE="false"
RESUME="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --reference-csv) REFERENCE_CSV="$2"; shift 2;;
    --n-generations) N_GENERATIONS="$2"; shift 2;;
    --out-root) OUT_ROOT="$2"; shift 2;;
    --max-rows) MAX_ROWS="$2"; shift 2;;
    --abbfn2-env) ABBFN2_ENV="$2"; shift 2;;
    --bench-env) BENCH_ENV="$2"; shift 2;;
    --cuda-device) CUDA_DEVICE="$2"; shift 2;;
    --num-steps) NUM_STEPS="$2"; shift 2;;
    --num-particles) NUM_PARTICLES="$2"; shift 2;;
    --twist-scale) TWIST_SCALE="$2"; shift 2;;
    --batch-size) BATCH_SIZE="$2"; shift 2;;
    --seed-base) SEED_BASE="$2"; shift 2;;
    --resume) RESUME="1"; shift 1;;
    *) echo "Unknown arg: $1" >&2; exit 2;;
  esac
done

OUT_ROOT="$(readlink -f "${OUT_ROOT}")"
WORK_DIR="${OUT_ROOT}/abbfn2_work"
mkdir -p "${WORK_DIR}"

INPUT_DIR="${WORK_DIR}/input_samples"
SAMPLE_IDS_CSV="${INPUT_DIR}/sample_ids.csv"

echo "[0/5] Ensuring AbBFN2 package is installed in env=${ABBFN2_ENV}..."
if ! conda run -n "${ABBFN2_ENV}" python -c "import abbfn2" >/dev/null 2>&1; then
  echo "  AbBFN2 not importable; installing editable package..."
  conda run -n "${ABBFN2_ENV}" python -m pip install -e "${ABBFN2_DIR}"
fi

echo "[0/5] Ensuring runtime deps exist in env=${ABBFN2_ENV} (msgpack)..."
if ! conda run -n "${ABBFN2_ENV}" env PYTHONNOUSERSITE=1 python -c "import msgpack" >/dev/null 2>&1; then
  # Install into the conda env (not user-site), since we run with PYTHONNOUSERSITE=1.
  # Note: conda package name is typically `msgpack-python`, not `msgpack`.
  if ! conda install -n "${ABBFN2_ENV}" -y msgpack-python >/dev/null 2>&1; then
    # Fallback: pip install into the env site-packages (not user-site).
    conda run -n "${ABBFN2_ENV}" env PYTHONNOUSERSITE=1 PIP_NO_USER=1 python -m pip install --no-user "msgpack"
  fi
fi

# AbBFN2 depends on JAX/TFP stacks that (today) are not NumPy-2 compatible in many builds.
# Also prevent user-site packages from leaking in (common source of binary/Numpy ABI mismatches).
echo "[0/5] Checking NumPy version in env=${ABBFN2_ENV}..."
NUMPY_MAJOR="$(conda run -n "${ABBFN2_ENV}" python -c 'import numpy as np; print(np.__version__.split(\".\")[0])' 2>/dev/null || echo '')"
if [[ "${NUMPY_MAJOR}" == "2" ]]; then
  echo "  Detected NumPy 2.x in env=${ABBFN2_ENV}; downgrading to numpy<2 for compatibility..."
  conda install -n "${ABBFN2_ENV}" -y "numpy<2"
fi

echo "[0/5] Ensuring benchmark deps exist in env=${BENCH_ENV} (regex)..."
if ! conda run -n "${BENCH_ENV}" env PYTHONNOUSERSITE=1 python -c "import regex" >/dev/null 2>&1; then
  conda run -n "${BENCH_ENV}" env PYTHONNOUSERSITE=1 PIP_NO_USER=1 python -m pip install --no-user "regex"
fi

# echo "[0/5] Ensuring benchmark deps exist in env=${BENCH_ENV} (datasets)..."
# if ! conda run -n "${BENCH_ENV}" env PYTHONNOUSERSITE=1 python -c "import datasets" >/dev/null 2>&1; then
#   conda run -n "${BENCH_ENV}" env PYTHONNOUSERSITE=1 PIP_NO_USER=1 python -m pip install --no-user "datasets"
# fi

if [[ "${RESUME}" == "1" && -s "${SAMPLE_IDS_CSV}" && -s "${INPUT_DIR}/properties.hdf5" ]]; then
  echo "[1/5] Resume: reusing existing AbBFN2 input_samples in ${INPUT_DIR}"
else
  echo "[1/5] Preparing AbBFN2 input samples (IMGT regions + properties.hdf5) in env=${ABBFN2_ENV}..."
  conda run -n "${ABBFN2_ENV}" env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" \
    python "${ROOT_DIR}/scripts/abbfn2_prepare_inputs_from_reference.py" \
      --reference-csv "${REFERENCE_CSV}" \
      --out-dir "${INPUT_DIR}" \
      --max-rows "${MAX_ROWS}"
fi

abbfn2_gen_done () {
  local RUN_DIR="$1"
  # The converter requires all 14 region FASTAs.
  local req=(
    "h_fwr1_aa.fasta" "h_cdr1_aa.fasta" "h_fwr2_aa.fasta" "h_cdr2_aa.fasta" "h_fwr3_aa.fasta" "h_cdr3_aa.fasta" "h_fwr4_aa.fasta"
    "l_fwr1_aa.fasta" "l_cdr1_aa.fasta" "l_fwr2_aa.fasta" "l_cdr2_aa.fasta" "l_fwr3_aa.fasta" "l_cdr3_aa.fasta" "l_fwr4_aa.fasta"
    "properties.hdf5"
  )
  for f in "${req[@]}"; do
    if [[ ! -s "${RUN_DIR}/${f}" ]]; then
      return 1
    fi
  done
  return 0
}

run_target () {
  local TARGET_CHAIN="$1"
  local OUT_DIR="${OUT_ROOT}/abbfn2_${TARGET_CHAIN}"
  mkdir -p "${OUT_DIR}"

  local QUERY_CSV="${OUT_DIR}/query_long.csv"
  local QUERY_TMP="${OUT_DIR}/query_long.tmp.csv"
  local RUNS_DIR="${OUT_DIR}/gen_runs"

  local DM_LIST=""
  if [[ "${TARGET_CHAIN}" == "heavy" ]]; then
    # condition on light chain regions + species
    DM_LIST="[species,l_fwr1_seq,l_cdr1_seq,l_fwr2_seq,l_cdr2_seq,l_fwr3_seq,l_cdr3_seq,l_fwr4_seq]"
  else
    # condition on heavy chain regions + species
    DM_LIST="[species,h_fwr1_seq,h_cdr1_seq,h_fwr2_seq,h_cdr2_seq,h_fwr3_seq,h_cdr3_seq,h_fwr4_seq]"
  fi

  if [[ "${RESUME}" == "1" ]]; then
    echo "[2/5] Resume: rebuilding ${QUERY_CSV} from existing completed generations (if any)..."
    rm -f "${QUERY_TMP}"
    mkdir -p "${RUNS_DIR}"

    local existing
    existing="$(ls -1 "${RUNS_DIR}" 2>/dev/null | grep '^gen_[0-9]\\+$' || true)"
    if [[ -n "${existing}" ]]; then
      while IFS= read -r d; do
        local g="${d#gen_}"
        local RUN_DIR="${RUNS_DIR}/${d}"
        if abbfn2_gen_done "${RUN_DIR}"; then
          conda run -n "${BENCH_ENV}" python "${ROOT_DIR}/scripts/abbfn2_output_to_query_long.py" \
            --abbfn2-out-dir "${RUN_DIR}" \
            --input-sample-ids-csv "${SAMPLE_IDS_CSV}" \
            --target-chain "${TARGET_CHAIN}" \
            --gen-idx "${g}" \
            --out-query-csv "${QUERY_TMP}" \
            --append
        fi
      done < <(printf "%s\n" "${existing}" | sed 's/^gen_//' | sort -n | sed 's/^/gen_/')
    fi
    mv -f "${QUERY_TMP}" "${QUERY_CSV}" 2>/dev/null || true
  else
    rm -f "${QUERY_CSV}"
    mkdir -p "${RUNS_DIR}"
  fi

  echo "[2/5] AbBFN2 inpainting for target-chain=${TARGET_CHAIN} (N=${N_GENERATIONS}) in env=${ABBFN2_ENV}..."
  for ((g=0; g<${N_GENERATIONS}; g++)); do
    local EXP_NAME="gen_${g}"
    local RUN_DIR="${RUNS_DIR}/${EXP_NAME}"
    mkdir -p "${RUN_DIR}"

    if [[ "${RESUME}" == "1" ]] && abbfn2_gen_done "${RUN_DIR}"; then
      echo "  - gen_${g}: found existing outputs; skipping inpainting"
      continue
    fi

    conda run -n "${ABBFN2_ENV}" env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" \
      JAX_LOG_COMPILES="${JAX_LOG_COMPILES}" \
      XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE}" \
      python "${ABBFN2_DIR}/experiments/inpaint.py" \
        "cfg.input.path=${INPUT_DIR}" \
        "cfg.input.num_input_samples=null" \
        "cfg.sampling.seed=$((SEED_BASE + g))" \
        "cfg.sampling.num_samples_per_batch=${BATCH_SIZE}" \
        "cfg.sampling.inpaint_fn.num_steps=${NUM_STEPS}" \
        "cfg.sampling.inpaint_fn.num_particles=${NUM_PARTICLES}" \
        "cfg.sampling.inpaint_fn.twist_scale=${TWIST_SCALE}" \
        "cfg.sampling.mask_fn.data_modes=${DM_LIST}" \
        "cfg.output.local_validation_dir=${RUNS_DIR}" \
        "cfg.output.exp_name=${EXP_NAME}" \
        "cfg.output.overwrite_local_if_exists=true"

    conda run -n "${BENCH_ENV}" python "${ROOT_DIR}/scripts/abbfn2_output_to_query_long.py" \
      --abbfn2-out-dir "${RUN_DIR}" \
      --input-sample-ids-csv "${SAMPLE_IDS_CSV}" \
      --target-chain "${TARGET_CHAIN}" \
      --gen-idx "${g}" \
      --out-query-csv "${QUERY_CSV}" \
      --append
  done

  echo "[3/5] Running chain_condition_benchmark for target-chain=${TARGET_CHAIN} in env=${BENCH_ENV}..."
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
echo "  - ${OUT_ROOT}/abbfn2_heavy/bench_out"
echo "  - ${OUT_ROOT}/abbfn2_light/bench_out"


