#!/usr/bin/env bash
set -euo pipefail

# Runs IgCraft (inpainting) to generate N conditional generations per sample for:
# - target-chain=heavy (generate VH given VL)
# - target-chain=light (generate VL given VH)
# Then runs the chain_condition_benchmark in env `praestituta-congenita`.
#
# Usage:
# bash scripts/run_igcraft_chain_condition_benchmark.sh \
#   --reference-csv /abs/path/to/praestituta-congenita_benchmark_100seqs.csv \
#   --n-generations 100 \
#   --out-root /home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/igcraft_chain_condition_benchmark_100seqs/

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IGCRAFT_DIR="/home/jovyan/shevtsov/chain_condition/baselines/IgCraft"
IGCRAFT_CFG_PATH="${IGCRAFT_DIR}/igcraft-model/.hydra/config.yaml"
IGCRAFT_CKPT_PATH="${IGCRAFT_DIR}/igcraft-model/checkpoints/final.ckpt"

REFERENCE_CSV="/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/pc_bench_2.csv"
N_GENERATIONS="100"
OUT_ROOT="/home/jovyan/shevtsov/chain_condition/chain_condition_benchmark/results/pc_bench_v2/igcraft"
MAX_ROWS="0"
DEVICE="cuda"
CORES="4"
RESUME="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --reference-csv) REFERENCE_CSV="$2"; shift 2;;
    --n-generations) N_GENERATIONS="$2"; shift 2;;
    --out-root) OUT_ROOT="$2"; shift 2;;
    --max-rows) MAX_ROWS="$2"; shift 2;;
    --device) DEVICE="$2"; shift 2;;
    --cores) CORES="$2"; shift 2;;
    --resume) RESUME="1"; shift 1;;
    *) echo "Unknown arg: $1" >&2; exit 2;;
  esac
done

if [[ -z "${REFERENCE_CSV}" || -z "${N_GENERATIONS}" || -z "${OUT_ROOT}" ]]; then
  echo "Missing required args: --reference-csv, --n-generations, --out-root" >&2
  exit 2
fi

# REFERENCE_CSV="$(readlink -f "${REFERENCE_CSV}")"
OUT_ROOT="$(readlink -f "${OUT_ROOT}")"

WORK_DIR="${OUT_ROOT}/igcraft_work"
mkdir -p "${WORK_DIR}"

FASTA_PATH="${WORK_DIR}/paired.fasta"
INPAINT_INPUT_CSV="${WORK_DIR}/inpaint_input.csv"

if [[ "${RESUME}" == "1" && -s "${FASTA_PATH}" && -s "${INPAINT_INPUT_CSV}" ]]; then
  echo "[1/5] Resume: reusing existing ${FASTA_PATH} and ${INPAINT_INPUT_CSV}"
else
  echo "[1/5] Preparing paired FASTA from reference CSV..."
  conda run -n praestituta-congenita python "${ROOT_DIR}/scripts/igcraft_prepare_fasta_from_reference.py" \
    --reference-csv "${REFERENCE_CSV}" \
    --out-fasta "${FASTA_PATH}" \
    --max-rows "${MAX_ROWS}"

#   echo "[2/5] Converting FASTA -> IgCraft inpainting CSV (ANARCI) in env=igcraft..."
#   conda run -n igcraft python "${IGCRAFT_DIR}/scripts/data/fasta_to_csv.py" \
#     "${FASTA_PATH}" \
#     --cores "${CORES}" \
#     --outfile "${INPAINT_INPUT_CSV}"
fi

run_target () {
  local TARGET_CHAIN="$1"
  local OUT_DIR="${OUT_ROOT}/igcraft_${TARGET_CHAIN}"
  mkdir -p "${OUT_DIR}"

  local QUERY_CSV="${OUT_DIR}/query_long.csv"
  local QUERY_TMP="${OUT_DIR}/query_long.tmp.csv"
  local RUNS_ROOT="${OUT_DIR}/inpaint_runs"

  local REGION_KEY=""
  local REGIONS_OVERRIDE=""
  if [[ "${TARGET_CHAIN}" == "heavy" ]]; then
    REGION_KEY="H-fwr1/H-cdr1/H-fwr2/H-cdr2/H-fwr3/H-cdr3/H-fwr4"
    REGIONS_OVERRIDE="[[H-fwr1,H-cdr1,H-fwr2,H-cdr2,H-fwr3,H-cdr3,H-fwr4]]"
  else
    REGION_KEY="L-fwr1/L-cdr1/L-fwr2/L-cdr2/L-fwr3/L-cdr3/L-fwr4"
    REGIONS_OVERRIDE="[[L-fwr1,L-cdr1,L-fwr2,L-cdr2,L-fwr3,L-cdr3,L-fwr4]]"
  fi

  if [[ "${RESUME}" == "1" ]]; then
    echo "[3/5] Resume: rebuilding ${QUERY_CSV} from existing completed generations (if any)..."
    rm -f "${QUERY_TMP}"
    mkdir -p "${RUNS_ROOT}"

    # Rebuild query CSV deterministically from completed gen dirs.
    # A generation is considered complete if it has inpaint_sequences.json.
    local existing
    existing="$(ls -1 "${RUNS_ROOT}" 2>/dev/null | grep '^gen_[0-9]\\+$' || true)"
    if [[ -n "${existing}" ]]; then
      while IFS= read -r d; do
        local g="${d#gen_}"
        local RUN_DIR="${RUNS_ROOT}/${d}"
        if [[ -s "${RUN_DIR}/inpaint_sequences.json" ]]; then
          conda run -n praestituta-congenita python "${ROOT_DIR}/scripts/igcraft_inpaint_json_to_query_long.py" \
            --inpaint-json "${RUN_DIR}/inpaint_sequences.json" \
            --inpaint-input-csv "${INPAINT_INPUT_CSV}" \
            --target-chain "${TARGET_CHAIN}" \
            --gen-idx "${g}" \
            --out-query-csv "${QUERY_TMP}" \
            --region-key "${REGION_KEY}"
        fi
      done < <(printf "%s\n" "${existing}" | sed 's/^gen_//' | sort -n | sed 's/^/gen_/')
    fi
    mv -f "${QUERY_TMP}" "${QUERY_CSV}" 2>/dev/null || true
  else
    rm -f "${QUERY_CSV}"
    mkdir -p "${RUNS_ROOT}"
  fi

  echo "[3/5] IgCraft inpainting for target-chain=${TARGET_CHAIN} (N=${N_GENERATIONS})..."
  for ((g=0; g<${N_GENERATIONS}; g++)); do
    local RUN_DIR="${RUNS_ROOT}/gen_${g}"
    mkdir -p "${RUN_DIR}"

    if [[ "${RESUME}" == "1" && -s "${RUN_DIR}/inpaint_sequences.json" ]]; then
      echo "  - gen_${g}: found existing inpaint_sequences.json; skipping inpainting"
      continue
    fi

    # Run IgCraft inpainting once; output is ${RUN_DIR}/inpaint_sequences.json
    conda run -n igcraft python "${IGCRAFT_DIR}/scripts/inpaint.py" \
        sequences_csv="${INPAINT_INPUT_CSV}" \
        "regions=${REGIONS_OVERRIDE}" \
        "hydra.run.dir=${RUN_DIR}" \
        "checkpoint.config_path=${IGCRAFT_CFG_PATH}" \
        "checkpoint.checkpoint_path=${IGCRAFT_CKPT_PATH}" \
        "device=${DEVICE}" \
        "seed=$((42 + g))" \
        progress_bar=true

    conda run -n praestituta-congenita python "${ROOT_DIR}/scripts/igcraft_inpaint_json_to_query_long.py" \
      --inpaint-json "${RUN_DIR}/inpaint_sequences.json" \
      --inpaint-input-csv "${INPAINT_INPUT_CSV}" \
      --target-chain "${TARGET_CHAIN}" \
      --gen-idx "${g}" \
      --out-query-csv "${QUERY_CSV}" \
      --region-key "${REGION_KEY}"
  done

  echo "[4/5] Running chain_condition_benchmark for target-chain=${TARGET_CHAIN}..."
  conda run -n praestituta-congenita python "${ROOT_DIR}/benchmark_chain_condition.py" \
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
echo "  - ${OUT_ROOT}/igcraft_heavy/bench_out"
echo "  - ${OUT_ROOT}/igcraft_light/bench_out"


