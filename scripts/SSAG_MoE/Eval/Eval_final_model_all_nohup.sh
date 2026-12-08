#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/path/to/project_root}"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PROJECT_ROOT PYTHON_BIN

LOG_DIR="${LOG_DIR:-./logs/eval_ssag_moe_final_model}"
mkdir -p "$LOG_DIR"

FINAL_TASK="${FINAL_TASK:-causal}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
STAGE="${STAGE:-final_${FINAL_TASK}_model_all_tasks_${RUN_TAG}}"
MASTER_LOG="$LOG_DIR/eval_final_model_master_${RUN_TAG}.log"
NOHUP_LOG="$LOG_DIR/eval_final_model_nohup_${RUN_TAG}.log"

export FINAL_TASK
export STAGE
export RUN_TAG
export CLMOE_DELTA_FP32="${CLMOE_DELTA_FP32:-1}"
export GPU_LIST="${GPU_LIST:-0}"

nohup bash -lc '
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/path/to/project_root}"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PROJECT_ROOT PYTHON_BIN

LOG_DIR="${LOG_DIR:-./logs/eval_ssag_moe_final_model}"
mkdir -p "$LOG_DIR"

MODEL_ROOT="${MODEL_ROOT:-./checkpoints/CL4VQA/SSAG_MOE_main}"
FINAL_TASK="${FINAL_TASK:-causal}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
FINAL_MODEL_PATH="${FINAL_MODEL_PATH:-$MODEL_ROOT/$FINAL_TASK/llava-1.5-7b-lora}"
export MODEL_ROOT FINAL_TASK FINAL_MODEL_PATH
export CLMOE_ID_BANK_PATH="${CLMOE_ID_BANK_PATH:-$MODEL_ROOT/task_id_bank.pt}"
export CLMOE_DELTA_FP32="${CLMOE_DELTA_FP32:-1}"
export RESULT_ROOT="${RESULT_ROOT:-./results/SSAG_MOE_final_eval}"

log_master() {
  echo "[$(date "+%F %T")] $*" >> "$LOG_DIR/eval_final_model_master_${RUN_TAG}.log"
}

run_eval_task() {
  local step="$1"
  local task="$2"
  local question_file="$3"
  local task_log="$LOG_DIR/${step}_${task}_final_${FINAL_TASK}_model_${RUN_TAG}.log"

  log_master "START ${step}_${task} final_model=$FINAL_MODEL_PATH stage=$STAGE"
  if bash ./scripts/SSAG_MoE/Eval/run_eval_task.sh "$task" "$question_file" "$FINAL_MODEL_PATH" > "$task_log" 2>&1; then
    log_master "DONE  ${step}_${task}; log=$task_log"
  else
    log_master "FAILED ${step}_${task}; log=$task_log"
    exit 1
  fi
}

log_master "START final_model_all_tasks stage=$STAGE final_model=$FINAL_MODEL_PATH"
run_eval_task 01 recognition  ${PROJECT_ROOT}/CL4VQA/test/test_q_recognition.json
run_eval_task 02 location     ${PROJECT_ROOT}/CL4VQA/test/test_q_location.json
run_eval_task 03 judge        ${PROJECT_ROOT}/CL4VQA/test/test_q_judge.json
run_eval_task 04 commonsense  ${PROJECT_ROOT}/CL4VQA/test/test_q_commonsense.json
run_eval_task 05 count        ${PROJECT_ROOT}/CL4VQA/test/test_q_count.json
run_eval_task 06 action       ${PROJECT_ROOT}/CL4VQA/test/test_q_action.json
run_eval_task 07 color        ${PROJECT_ROOT}/CL4VQA/test/test_q_color.json
run_eval_task 08 type         ${PROJECT_ROOT}/CL4VQA/test/test_q_type.json
run_eval_task 09 subcategory  ${PROJECT_ROOT}/CL4VQA/test/test_q_subcategory.json
run_eval_task 10 causal       ${PROJECT_ROOT}/CL4VQA/test/test_q_causal.json
log_master "DONE final_model_all_tasks stage=$STAGE"
' > "$NOHUP_LOG" 2>&1 &

echo "[eval_final_model] started in background"
echo "[eval_final_model] master log: $MASTER_LOG"
echo "[eval_final_model] nohup log : $NOHUP_LOG"
echo "[eval_final_model] task logs : $LOG_DIR/*_final_${FINAL_TASK}_model_${RUN_TAG}.log"
echo "[eval_final_model] stage     : $STAGE"
echo "[eval_final_model] run_tag   : $RUN_TAG"
echo "[eval_final_model] pid       : $!"
