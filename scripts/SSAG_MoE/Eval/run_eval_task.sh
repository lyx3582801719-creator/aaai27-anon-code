#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/path/to/project_root}"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PROJECT_ROOT PYTHON_BIN

if [[ $# -lt 3 ]]; then
  echo "Usage: bash run_eval_task.sh <task_name> <question_file> <model_path>" >&2
  exit 1
fi

TASK_NAME="$1"
QUESTION_FILE="$2"
MODEL_PATH="$3"
shift 3

export USE_TF=0
export TRANSFORMERS_NO_TF=1
export USE_FLAX=0
export CLMOE_LORA_TARGET_MODULES="${CLMOE_LORA_TARGET_MODULES:-gate_proj,up_proj,down_proj}"

CLMOE_PYTHON_BIN="${CLMOE_PYTHON_BIN:-${PYTHON_BIN}}"
if [[ ! -x "$CLMOE_PYTHON_BIN" ]]; then
  echo "[eval_ssag_moe] warning: CLMOE_PYTHON_BIN is not executable: $CLMOE_PYTHON_BIN" >&2
  echo "[eval_ssag_moe] falling back to python from PATH" >&2
  CLMOE_PYTHON_BIN="python"
fi

GPU_LIST="${GPU_LIST:-0}"
IFS=',' read -ra GPULIST <<< "$GPU_LIST"
CHUNKS=${#GPULIST[@]}

STAGE="${STAGE:-IDSim_0p5_0p5}"
MODEL_BASE="${MODEL_BASE:-${PROJECT_ROOT}/checkpoint/vicuna-7b-v1.5}"
IMAGE_FOLDER="${IMAGE_FOLDER:-${PROJECT_ROOT}/data}"
DEFAULT_ID_BANK_PATH="$(dirname "$(dirname "$MODEL_PATH")")/task_id_bank.pt"
ID_BANK_PATH="${CLMOE_ID_BANK_PATH:-$DEFAULT_ID_BANK_PATH}"
RESULT_ROOT="${RESULT_ROOT:-./results/SSAG_MOE_eval}"
RESULT_DIR="$RESULT_ROOT/$TASK_NAME/$STAGE"

mkdir -p "$RESULT_DIR"

echo "[eval_ssag_moe] task=$TASK_NAME"
echo "[eval_ssag_moe] model_path=$MODEL_PATH"
echo "[eval_ssag_moe] question_file=$QUESTION_FILE"
echo "[eval_ssag_moe] id_bank_path=$ID_BANK_PATH"
echo "[eval_ssag_moe] python=$CLMOE_PYTHON_BIN"
echo "[eval_ssag_moe] fp32=${CLMOE_EVAL_FP32:-0}"
echo "[eval_ssag_moe] delta_fp32=${CLMOE_DELTA_FP32:-0}"
EVAL_SHARED_GROUP_WEIGHT="0.5"
EVAL_SPECIFIC_GROUP_WEIGHT="0.5"
EXTRA_ARGS=("$@")
for ((ARGI = 0; ARGI < ${#EXTRA_ARGS[@]}; ARGI++)); do
  case "${EXTRA_ARGS[$ARGI]}" in
    --eval-shared-group-weight)
      if (( ARGI + 1 < ${#EXTRA_ARGS[@]} )); then
        EVAL_SHARED_GROUP_WEIGHT="${EXTRA_ARGS[$((ARGI + 1))]}"
      fi
      ;;
    --eval-specific-group-weight)
      if (( ARGI + 1 < ${#EXTRA_ARGS[@]} )); then
        EVAL_SPECIFIC_GROUP_WEIGHT="${EXTRA_ARGS[$((ARGI + 1))]}"
      fi
      ;;
  esac
done
echo "[eval_ssag_moe] group_weight=shared_all:${EVAL_SHARED_GROUP_WEIGHT},specific_task_topk:${EVAL_SPECIFIC_GROUP_WEIGHT}"
echo "[eval_ssag_moe] routing=id_infer_then_stored_specific_experts_no_explicit_task_label"

for IDX in $(seq 0 $((CHUNKS - 1))); do
  CUDA_VISIBLE_DEVICES=${GPULIST[$IDX]} "$CLMOE_PYTHON_BIN" -m llava.eval.SSAG_MoE.model_vqa_ssag_moe \
    --model-path "$MODEL_PATH" \
    --model-base "$MODEL_BASE" \
    --question-file "$QUESTION_FILE" \
    --image-folder "$IMAGE_FOLDER" \
    --answers-file "$RESULT_DIR/${CHUNKS}_${IDX}.jsonl" \
    --num-chunks "$CHUNKS" \
    --chunk-idx "$IDX" \
    --temperature 0 \
    --conv-mode vicuna_v1 \
    --id_bank_path "$ID_BANK_PATH" \
    --no-require-task \
    --auto-task-router \
    --use-stored-task-router \
    --use-id-sim-router \
    --strict-task-router \
    --eval-shared-group-weight "$EVAL_SHARED_GROUP_WEIGHT" \
    --eval-specific-group-weight "$EVAL_SPECIFIC_GROUP_WEIGHT" \
    "$@" &
done

wait

MERGED_FILE="$RESULT_DIR/merge.jsonl"
> "$MERGED_FILE"
for IDX in $(seq 0 $((CHUNKS - 1))); do
  cat "$RESULT_DIR/${CHUNKS}_${IDX}.jsonl" >> "$MERGED_FILE"
done

"$CLMOE_PYTHON_BIN" llava/eval/SSAG_MoE/eval_vqav2.py \
  --annotation_file "$QUESTION_FILE" \
  --result-file "$MERGED_FILE" \
  --output-dir "$RESULT_DIR/output_result.jsonl"

echo "[eval_ssag_moe] done: $RESULT_DIR"
