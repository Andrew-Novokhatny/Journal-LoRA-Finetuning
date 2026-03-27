#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-}"

if [[ -z "${MODE}" ]]; then
  echo "Usage: $0 {pilot|full}"
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${MODEL_DIR:-${ROOT_DIR}/models/gemma}"
DATA_DIR="${DATA_DIR:-${ROOT_DIR}/data/training_data}"
TRAIN_FILE="${TRAIN_FILE:-${DATA_DIR}/train.jsonl}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
CONFIG_PATH="${CONFIG_PATH:-${MODEL_DIR}/lora_config.yaml}"

BASE_ADAPTER_DIR="${ADAPTER_DIR:-${MODEL_DIR}/adapter_checkpoints}"
PILOT_ADAPTER="${PILOT_ADAPTER:-${BASE_ADAPTER_DIR}/journal_v2_pilot}"
FULL_ADAPTER="${FULL_ADAPTER:-${BASE_ADAPTER_DIR}/journal_v2}"

SAVE_EVERY="${SAVE_EVERY:-100}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

ENABLE_SYSTEM_LOGS="${ENABLE_SYSTEM_LOGS:-1}"
LOG_ROOT="${LOG_ROOT:-${ROOT_DIR}/logs}"
LOG_INTERVAL="${LOG_INTERVAL:-10}"
LOG_PREDICATE="${LOG_PREDICATE:-((eventMessage CONTAINS[c] \"panic\" OR eventMessage CONTAINS[c] \"watchdog\" OR eventMessage CONTAINS[c] \"IOGPU\" OR eventMessage CONTAINS[c] \"AGX\" OR eventMessage CONTAINS[c] \"GPU\" OR eventMessage CONTAINS[c] \"hang\" OR eventMessage CONTAINS[c] \"stall\" OR eventMessage CONTAINS[c] \"memorystatus\" OR eventMessage CONTAINS[c] \"jetsam\" OR eventMessage CONTAINS[c] \"memory pressure\" OR eventMessage CONTAINS[c] \"thermal\") OR subsystem == \"com.apple.memorypressure\")}"
LOG_DIR="${LOG_DIR:-}"
LOG_PIDS=()

PILOT_ITERS="${PILOT_ITERS:-60}"
EPOCHS="${EPOCHS:-3}"

if [[ ! -f "${TRAIN_FILE}" ]]; then
  echo "Train file not found: ${TRAIN_FILE}"
  exit 1
fi

TRAIN_LINES="$(wc -l < "${TRAIN_FILE}" | tr -d '[:space:]')"
if [[ -z "${TRAIN_LINES}" || "${TRAIN_LINES}" -le 0 ]]; then
  echo "Invalid train line count: ${TRAIN_LINES}"
  exit 1
fi

FULL_ITERS="${FULL_ITERS:-$((TRAIN_LINES * EPOCHS))}"

start_system_logs() {
  local run_id
  run_id="$(date +%Y%m%d_%H%M%S)"
  if [[ -z "${LOG_DIR}" ]]; then
    LOG_DIR="${LOG_ROOT}/run_${MODE}_${run_id}"
  fi
  mkdir -p "${LOG_DIR}"

  {
    echo "start_time=$(date -Iseconds)"
    echo "mode=${MODE}"
    echo "model_dir=${MODEL_DIR}"
    echo "data_dir=${DATA_DIR}"
    echo "adapter_path=${ADAPTER_PATH}"
    echo "config_path=${CONFIG_PATH}"
    echo "iters=${ITERS}"
    echo "save_every=${SAVE_EVERY}"
    echo "python_bin=$(command -v "${PYTHON_BIN}" || echo "${PYTHON_BIN}")"
    echo "host=$(hostname)"
    echo "os=$(sw_vers -productVersion 2>/dev/null || echo unknown) ($(sw_vers -buildVersion 2>/dev/null || echo unknown))"
    echo "hw_model=$(sysctl -n hw.model 2>/dev/null || echo unknown)"
    echo "hw_mem_bytes=$(sysctl -n hw.memsize 2>/dev/null || echo unknown)"
    echo "cpu=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)"
  } > "${LOG_DIR}/run_info.txt"

  if [[ -x "/usr/bin/log" ]]; then
    /usr/bin/log stream --style syslog --level=info --predicate "${LOG_PREDICATE}" > "${LOG_DIR}/system.log" 2>&1 &
    LOG_PIDS+=($!)
  fi

  if command -v vm_stat >/dev/null 2>&1; then
    (
      while true; do
        echo "== $(date -Iseconds) ==" >> "${LOG_DIR}/vm_stat.log"
        vm_stat >> "${LOG_DIR}/vm_stat.log"
        sleep "${LOG_INTERVAL}"
      done
    ) &
    LOG_PIDS+=($!)
  fi

  if command -v memory_pressure >/dev/null 2>&1; then
    (
      while true; do
        echo "== $(date -Iseconds) ==" >> "${LOG_DIR}/memory_pressure.log"
        memory_pressure >> "${LOG_DIR}/memory_pressure.log"
        sleep "${LOG_INTERVAL}"
      done
    ) &
    LOG_PIDS+=($!)
  fi

  echo "System logging enabled: ${LOG_DIR}"
}

stop_system_logs() {
  if [[ ${#LOG_PIDS[@]} -gt 0 ]]; then
    for pid in "${LOG_PIDS[@]}"; do
      kill "${pid}" 2>/dev/null || true
    done
  fi

  if [[ -n "${LOG_DIR}" ]]; then
    echo "end_time=$(date -Iseconds)" >> "${LOG_DIR}/run_info.txt"
  fi
}

if [[ "${MODE}" == "pilot" ]]; then
  ADAPTER_PATH="${PILOT_ADAPTER}"
  ITERS="${PILOT_ITERS}"
elif [[ "${MODE}" == "full" ]]; then
  ADAPTER_PATH="${FULL_ADAPTER}"
  ITERS="${FULL_ITERS}"
else
  echo "Unknown mode: ${MODE}"
  exit 1
fi

echo "Mode: ${MODE}"
echo "Model: ${MODEL_DIR}"
echo "Data: ${DATA_DIR}"
echo "Adapter: ${ADAPTER_PATH}"
echo "Config: ${CONFIG_PATH}"
echo "Train lines: ${TRAIN_LINES}"
echo "Iters: ${ITERS}"

if [[ "${ENABLE_SYSTEM_LOGS}" == "1" || "${ENABLE_SYSTEM_LOGS}" == "true" ]]; then
  start_system_logs
  trap stop_system_logs EXIT INT TERM
  "${PYTHON_BIN}" -m mlx_lm lora \
    -c "${CONFIG_PATH}" \
    --model "${MODEL_DIR}" \
    --train \
    --data "${DATA_DIR}" \
    --adapter-path "${ADAPTER_PATH}" \
    --iters "${ITERS}" \
    --save-every "${SAVE_EVERY}" \
    ${EXTRA_ARGS} 2>&1 | tee "${LOG_DIR}/train.log"
else
  "${PYTHON_BIN}" -m mlx_lm lora \
    -c "${CONFIG_PATH}" \
    --model "${MODEL_DIR}" \
    --train \
    --data "${DATA_DIR}" \
    --adapter-path "${ADAPTER_PATH}" \
    --iters "${ITERS}" \
    --save-every "${SAVE_EVERY}" \
    ${EXTRA_ARGS}
fi
