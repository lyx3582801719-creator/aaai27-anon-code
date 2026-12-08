#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/path/to/project_root}"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PROJECT_ROOT PYTHON_BIN

LOG_DIR="${LOG_DIR:-./logs/train_ssag_moe}"
mkdir -p "$LOG_DIR"

export GPU_LIST="${GPU_LIST:-1,3}"
export CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-./checkpoints/CL4VQA/SSAG_MOE_main}"
export CLMOE_ROUTER_TEMP="${CLMOE_ROUTER_TEMP:-50}"
export CLMOE_DISABLE_ID="${CLMOE_DISABLE_ID:-0}"
export CLMOE_DISABLE_ID_CONDITIONING="${CLMOE_DISABLE_ID_CONDITIONING:-1}"
export CLMOE_DISABLE_ID_ROUTING="${CLMOE_DISABLE_ID_ROUTING:-0}"
export CLMOE_SHARED_ANCHOR_TOPK="${CLMOE_SHARED_ANCHOR_TOPK:-2}"
export CLMOE_SYNC_TIMEOUT_SKIP="${CLMOE_SYNC_TIMEOUT_SKIP:-1}"
export PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-4}"
export MODEL_MAX_LENGTH="${MODEL_MAX_LENGTH:-1536}"
export DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-8}"
export CLMOE_DEBUG_BATCH="${CLMOE_DEBUG_BATCH:-0}"
export CLMOE_DEBUG_BATCH_EVERY="${CLMOE_DEBUG_BATCH_EVERY:-0}"
export CLMOE_AUX_LOG_EVERY="${CLMOE_AUX_LOG_EVERY:-0}"
export CLMOE_STEP_TIMEOUT_SECONDS="${CLMOE_STEP_TIMEOUT_SECONDS:-120}"
export FAST_TRAIN="${FAST_TRAIN:-0}"
export MASTER_PORT="${MASTER_PORT:-29641}"

MASTER_LOG="$LOG_DIR/train_ssag_moe_master.log"
NOHUP_LOG="$LOG_DIR/nohup.log"

nohup bash -lc '
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/path/to/project_root}"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PROJECT_ROOT PYTHON_BIN

LOG_DIR="${LOG_DIR:-./logs/train_ssag_moe}"
mkdir -p "$LOG_DIR"

export GPU_LIST="${GPU_LIST:-1,3}"
export CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-./checkpoints/CL4VQA/SSAG_MOE_main}"
export CLMOE_ROUTER_TEMP="${CLMOE_ROUTER_TEMP:-50}"
export CLMOE_DISABLE_ID="${CLMOE_DISABLE_ID:-0}"
export CLMOE_DISABLE_ID_CONDITIONING="${CLMOE_DISABLE_ID_CONDITIONING:-1}"
export CLMOE_DISABLE_ID_ROUTING="${CLMOE_DISABLE_ID_ROUTING:-0}"
export CLMOE_SHARED_ANCHOR_TOPK="${CLMOE_SHARED_ANCHOR_TOPK:-2}"
export CLMOE_SYNC_TIMEOUT_SKIP="${CLMOE_SYNC_TIMEOUT_SKIP:-1}"
export PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-4}"
export MODEL_MAX_LENGTH="${MODEL_MAX_LENGTH:-1536}"
export DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-8}"
export CLMOE_DEBUG_BATCH="${CLMOE_DEBUG_BATCH:-0}"
export CLMOE_DEBUG_BATCH_EVERY="${CLMOE_DEBUG_BATCH_EVERY:-0}"
export CLMOE_AUX_LOG_EVERY="${CLMOE_AUX_LOG_EVERY:-0}"
export CLMOE_STEP_TIMEOUT_SECONDS="${CLMOE_STEP_TIMEOUT_SECONDS:-120}"
export FAST_TRAIN="${FAST_TRAIN:-0}"
export MASTER_PORT="${MASTER_PORT:-29641}"

log_master() {
  echo "[$(date "+%F %T")] $*" >> "$LOG_DIR/train_ssag_moe_master.log"
}

run_task_script() {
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

run_task_script 01 recognition  ./scripts/SSAG_MoE/Train/1_recognition.sh
run_task_script 02 location     ./scripts/SSAG_MoE/Train/2_location.sh
run_task_script 03 judge        ./scripts/SSAG_MoE/Train/3_judge.sh
run_task_script 04 commonsense  ./scripts/SSAG_MoE/Train/4_commonsense.sh
run_task_script 05 count        ./scripts/SSAG_MoE/Train/5_count.sh
run_task_script 06 action       ./scripts/SSAG_MoE/Train/6_action.sh
run_task_script 07 color        ./scripts/SSAG_MoE/Train/7_color.sh
run_task_script 08 type         ./scripts/SSAG_MoE/Train/8_type.sh
run_task_script 09 subcategory  ./scripts/SSAG_MoE/Train/9_subcategory.sh
run_task_script 10 causal       ./scripts/SSAG_MoE/Train/10_causal.sh

log_master "ALL DONE"
' > "$NOHUP_LOG" 2>&1 &

echo "[train_ssag_moe] started in background"
echo "[train_ssag_moe] master log: $MASTER_LOG"
echo "[train_ssag_moe] nohup log : $NOHUP_LOG"
echo "[train_ssag_moe] task logs : $LOG_DIR"
echo "[train_ssag_moe] pid       : $!"
