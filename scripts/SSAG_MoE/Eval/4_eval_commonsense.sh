#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/path/to/project_root}"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PROJECT_ROOT PYTHON_BIN

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_ROOT="${MODEL_ROOT:-./checkpoints/CL4VQA/SSAG_MOE_main}"

bash "$SCRIPT_DIR/run_eval_task.sh" \
  commonsense \
  ${PROJECT_ROOT}/CL4VQA/test/test_q_commonsense.json \
  "$MODEL_ROOT/commonsense/llava-1.5-7b-lora" \
  "$@"
