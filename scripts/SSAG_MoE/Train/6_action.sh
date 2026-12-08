#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/path/to/project_root}"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PROJECT_ROOT PYTHON_BIN

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-./checkpoints/CL4VQA/SSAG_MOE_main}"

bash "$SCRIPT_DIR/run_task.sh" \
  action \
  ${PROJECT_ROOT}/CL4VQA/train/train_q_action.json \
  "$CHECKPOINT_ROOT/action/llava-1.5-7b-lora" \
  "$CHECKPOINT_ROOT/count/llava-1.5-7b-lora"
