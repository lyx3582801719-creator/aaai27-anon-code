#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/path/to/project_root}"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PROJECT_ROOT PYTHON_BIN

LOG_DIR="${LOG_DIR:-./logs/eval_ssag_moe}"
mkdir -p "$LOG_DIR"

MASTER_LOG="$LOG_DIR/eval_master.log"
NOHUP_LOG="$LOG_DIR/nohup.log"

nohup bash -lc '
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/path/to/project_root}"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PROJECT_ROOT PYTHON_BIN

LOG_DIR="${LOG_DIR:-./logs/eval_ssag_moe}"
mkdir -p "$LOG_DIR"

log_master() {
  echo "[$(date "+%F %T")] $*" >> "$LOG_DIR/eval_master.log"
}

run_eval_script() {
  local step="$1"
  local name="$2"
  local script="$3"
  local log_file="$LOG_DIR/${step}_${name}.log"

  log_master "START ${step}_${name}"
  if bash "$script" > "$log_file" 2>&1; then
    log_master "DONE  ${step}_${name}"
  else
    log_master "FAILED ${step}_${name}; see $log_file"
    exit 1
  fi
}

run_eval_script 01 recognition  ./scripts/SSAG_MoE/Eval/1_eval_recognition.sh
run_eval_script 02 location     ./scripts/SSAG_MoE/Eval/2_eval_location.sh
run_eval_script 03 judge        ./scripts/SSAG_MoE/Eval/3_eval_judge.sh
run_eval_script 04 commonsense  ./scripts/SSAG_MoE/Eval/4_eval_commonsense.sh
run_eval_script 05 count        ./scripts/SSAG_MoE/Eval/5_eval_count.sh
run_eval_script 06 action       ./scripts/SSAG_MoE/Eval/6_eval_action.sh
run_eval_script 07 color        ./scripts/SSAG_MoE/Eval/7_eval_color.sh
run_eval_script 08 type         ./scripts/SSAG_MoE/Eval/8_eval_type.sh
run_eval_script 09 subcategory  ./scripts/SSAG_MoE/Eval/9_eval_subcategory.sh
run_eval_script 10 causal       ./scripts/SSAG_MoE/Eval/10_eval_causal.sh

log_master "ALL DONE"
' > "$NOHUP_LOG" 2>&1 &

echo "[eval_ssag_moe] started in background"
echo "[eval_ssag_moe] master log: $MASTER_LOG"
echo "[eval_ssag_moe] nohup log : $NOHUP_LOG"
echo "[eval_ssag_moe] task logs : $LOG_DIR"
echo "[eval_ssag_moe] pid       : $!"
