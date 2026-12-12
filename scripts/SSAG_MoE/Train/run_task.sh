#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/path/to/project_root}"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PROJECT_ROOT PYTHON_BIN

if [[ $# -lt 3 ]]; then
  echo "Usage: bash run_task.sh <task_name> <data_path> <output_dir> [previous_task_model_path]" >&2
  exit 1
fi

TASK_NAME="$1"
DATA_PATH="$2"
OUTPUT_DIR="$3"
PREVIOUS_TASK_MODEL_PATH="${4:-}"

export USE_TF=0
export TRANSFORMERS_NO_TF=1
export USE_FLAX=0
export TRANSFORMERS_ATTN_IMPLEMENTATION="${TRANSFORMERS_ATTN_IMPLEMENTATION:-eager}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}"
export CLMOE_LORA_TARGET_MODULES="${CLMOE_LORA_TARGET_MODULES:-gate_proj,up_proj,down_proj}"
export CLMOE_DEBUG_BATCH="${CLMOE_DEBUG_BATCH:-0}"
export CLMOE_DEBUG_BATCH_EVERY="${CLMOE_DEBUG_BATCH_EVERY:-0}"
export CLMOE_SKIP_TIMEOUT_BATCH="${CLMOE_SKIP_TIMEOUT_BATCH:-1}"
export CLMOE_STEP_TIMEOUT_SECONDS="${CLMOE_STEP_TIMEOUT_SECONDS:-120}"
export CLMOE_SYNC_TIMEOUT_SKIP="${CLMOE_SYNC_TIMEOUT_SKIP:-1}"
export CLMOE_ROUTER_TEMP="${CLMOE_ROUTER_TEMP:-50}"
export CLMOE_AUX_LOG_EVERY="${CLMOE_AUX_LOG_EVERY:-0}"
export CLMOE_DISABLE_ID="${CLMOE_DISABLE_ID:-0}"
export CLMOE_DISABLE_ID_CONDITIONING="${CLMOE_DISABLE_ID_CONDITIONING:-1}"
export CLMOE_DISABLE_ID_ROUTING="${CLMOE_DISABLE_ID_ROUTING:-0}"
export CLMOE_SHARED_ANCHOR_TOPK="${CLMOE_SHARED_ANCHOR_TOPK:-2}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_ASYNC_ERROR_HANDLING="${NCCL_ASYNC_ERROR_HANDLING:-1}"
export TORCH_NCCL_BLOCKING_WAIT="${TORCH_NCCL_BLOCKING_WAIT:-1}"

PROMPT_VERSION="${PROMPT_VERSION:-v1}"
GPU_LIST="${GPU_LIST:-1,3}"
MASTER_PORT="${MASTER_PORT:-29641}"
TRAIN_SCRIPT="${TRAIN_SCRIPT:-llava/train/train_mem_SSAG_MoE.py}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-./scripts/zero2.json}"

BASE_MODEL_PATH="${BASE_MODEL_PATH:-${PROJECT_ROOT}/checkpoint/vicuna-7b-v1.5}"
PRETRAIN_MM_MLP_ADAPTER="${PRETRAIN_MM_MLP_ADAPTER:-${PROJECT_ROOT}/checkpoint/llava-v1.5-mlp2x-336px-pretrain-vicuna-7b-v1.5/mm_projector.bin}"
VISION_TOWER="${VISION_TOWER:-${PROJECT_ROOT}/checkpoint/clip-vit-large-patch14-336}"
IMAGE_FOLDER="${IMAGE_FOLDER:-${PROJECT_ROOT}/data}"

CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-./checkpoints/CL4VQA/SSAG_MOE_main}"
ID_BANK_PATH="${ID_BANK_PATH:-$CHECKPOINT_ROOT/task_id_bank.pt}"

FAST_TRAIN="${FAST_TRAIN:-0}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-1}"
LEARNING_RATE="${LEARNING_RATE:-2e-4}"
MM_PROJECTOR_LR="${MM_PROJECTOR_LR:-2e-5}"

if [[ "$FAST_TRAIN" == "1" ]]; then
  PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-2}"
  PER_DEVICE_EVAL_BATCH_SIZE="${PER_DEVICE_EVAL_BATCH_SIZE:-1}"
  GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
  MODEL_MAX_LENGTH="${MODEL_MAX_LENGTH:-512}"
  GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-True}"
  DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-4}"
else
  PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"
  PER_DEVICE_EVAL_BATCH_SIZE="${PER_DEVICE_EVAL_BATCH_SIZE:-1}"
  GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-4}"
  MODEL_MAX_LENGTH="${MODEL_MAX_LENGTH:-1536}"
  GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-True}"
  DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-8}"
fi

LORA_R="${LORA_R:-32}"
LORA_ALPHA="${LORA_ALPHA:-64}"
SHARED_EXPERT_NUM="${SHARED_EXPERT_NUM:-4}"
SPECIFIC_EXPERT_POOL_SIZE="${SPECIFIC_EXPERT_POOL_SIZE:-8}"
SPECIFIC_EXPERT_K="${SPECIFIC_EXPERT_K:-2}"
ID_VECTOR_DIM="${ID_VECTOR_DIM:-32}"
ID_SEP_MARGIN="${ID_SEP_MARGIN:-0.0}"
ID_INTRA_WEIGHT="${ID_INTRA_WEIGHT:-0.1}"
ID_SEP_WEIGHT="${ID_SEP_WEIGHT:-0.5}"
ID_EMA_BETA="${ID_EMA_BETA:-0.99}"
SHARED_GROUP_WEIGHT="${SHARED_GROUP_WEIGHT:-0.5}"
SPECIFIC_GROUP_WEIGHT="${SPECIFIC_GROUP_WEIGHT:-0.5}"
SHARED_ANCHOR_ALPHA="${SHARED_ANCHOR_ALPHA:-1.0}"
SPECIFIC_ANCHOR_ALPHA="${SPECIFIC_ANCHOR_ALPHA:-0.1}"
ANCHOR_BETA="${ANCHOR_BETA:-2.0}"
ANCHOR_MIN_SCALE="${ANCHOR_MIN_SCALE:-0.05}"

mkdir -p "$(dirname "$ID_BANK_PATH")" "$OUTPUT_DIR"

MODEL_LOAD_ARGS=()
if [[ -n "$PREVIOUS_TASK_MODEL_PATH" ]]; then
  if [[ ! -f "$PREVIOUS_TASK_MODEL_PATH/adapter_model.bin" ]]; then
    echo "[train_ssag_moe] ERROR: previous adapter not found: $PREVIOUS_TASK_MODEL_PATH/adapter_model.bin" >&2
    exit 1
  fi
  if [[ ! -f "$PREVIOUS_TASK_MODEL_PATH/non_lora_trainables.bin" ]]; then
    echo "[train_ssag_moe] ERROR: previous non_lora_trainables not found: $PREVIOUS_TASK_MODEL_PATH/non_lora_trainables.bin" >&2
    exit 1
  fi
  MODEL_LOAD_ARGS+=(--previous_task_model_path "$PREVIOUS_TASK_MODEL_PATH")
else
  MODEL_LOAD_ARGS+=(--pretrain_mm_mlp_adapter "$PRETRAIN_MM_MLP_ADAPTER")
fi

echo "[train_ssag_moe] task=$TASK_NAME"
echo "[train_ssag_moe] data=$DATA_PATH"
echo "[train_ssag_moe] output=$OUTPUT_DIR"
echo "[train_ssag_moe] id_bank=$ID_BANK_PATH"
echo "[train_ssag_moe] gpu_list=$GPU_LIST"
echo "[train_ssag_moe] master_port=$MASTER_PORT"
echo "[train_ssag_moe] nccl_ib_disable=$NCCL_IB_DISABLE"
echo "[train_ssag_moe] nccl_async_error_handling=$NCCL_ASYNC_ERROR_HANDLING"
echo "[train_ssag_moe] torch_nccl_blocking_wait=$TORCH_NCCL_BLOCKING_WAIT"
echo "[train_ssag_moe] fast_train=$FAST_TRAIN"
echo "[train_ssag_moe] per_device_train_batch_size=$PER_DEVICE_TRAIN_BATCH_SIZE"
echo "[train_ssag_moe] gradient_accumulation_steps=$GRADIENT_ACCUMULATION_STEPS"
echo "[train_ssag_moe] model_max_length=$MODEL_MAX_LENGTH"
echo "[train_ssag_moe] gradient_checkpointing=$GRADIENT_CHECKPOINTING"
echo "[train_ssag_moe] clmoe_cross_modal=disabled"
echo "[train_ssag_moe] clmoe_lora_target_modules=$CLMOE_LORA_TARGET_MODULES"
echo "[train_ssag_moe] clmoe_debug_batch=$CLMOE_DEBUG_BATCH"
echo "[train_ssag_moe] clmoe_debug_batch_every=$CLMOE_DEBUG_BATCH_EVERY"
echo "[train_ssag_moe] clmoe_skip_timeout_batch=$CLMOE_SKIP_TIMEOUT_BATCH"
echo "[train_ssag_moe] clmoe_step_timeout_seconds=$CLMOE_STEP_TIMEOUT_SECONDS"
echo "[train_ssag_moe] clmoe_sync_timeout_skip=${CLMOE_SYNC_TIMEOUT_SKIP:-0}"
echo "[train_ssag_moe] clmoe_router_temp=$CLMOE_ROUTER_TEMP"
echo "[train_ssag_moe] clmoe_aux_log_every=$CLMOE_AUX_LOG_EVERY"
echo "[train_ssag_moe] clmoe_disable_id=$CLMOE_DISABLE_ID"
echo "[train_ssag_moe] clmoe_disable_id_conditioning=$CLMOE_DISABLE_ID_CONDITIONING"
echo "[train_ssag_moe] clmoe_disable_id_routing=$CLMOE_DISABLE_ID_ROUTING"
echo "[train_ssag_moe] clmoe_shared_anchor_topk=$CLMOE_SHARED_ANCHOR_TOPK"
echo "[train_ssag_moe] shared_anchor_alpha=$SHARED_ANCHOR_ALPHA"
echo "[train_ssag_moe] specific_anchor_alpha=$SPECIFIC_ANCHOR_ALPHA"
echo "[train_ssag_moe] anchor_beta=$ANCHOR_BETA"
echo "[train_ssag_moe] anchor_min_scale=$ANCHOR_MIN_SCALE"
if [[ -n "$PREVIOUS_TASK_MODEL_PATH" ]]; then
  echo "[train_ssag_moe] previous=$PREVIOUS_TASK_MODEL_PATH"
else
  echo "[train_ssag_moe] previous=<pretrain_mm_projector>"
fi

deepspeed --include "localhost:${GPU_LIST}" --master_port "$MASTER_PORT" "$TRAIN_SCRIPT" \
  --deepspeed "$DEEPSPEED_CONFIG" \
  --lora_enable True \
  --lora_r "$LORA_R" \
  --lora_alpha "$LORA_ALPHA" \
  --mm_projector_lr "$MM_PROJECTOR_LR" \
  --expert_num "$SHARED_EXPERT_NUM" \
  --shared_expert_num "$SHARED_EXPERT_NUM" \
  --specific_expert_pool_size "$SPECIFIC_EXPERT_POOL_SIZE" \
  --specific_expert_k "$SPECIFIC_EXPERT_K" \
  --shared_group_weight "$SHARED_GROUP_WEIGHT" \
  --specific_group_weight "$SPECIFIC_GROUP_WEIGHT" \
  --shared_anchor_alpha "$SHARED_ANCHOR_ALPHA" \
  --specific_anchor_alpha "$SPECIFIC_ANCHOR_ALPHA" \
  --anchor_beta "$ANCHOR_BETA" \
  --anchor_min_scale "$ANCHOR_MIN_SCALE" \
  --id_vector_dim "$ID_VECTOR_DIM" \
  --id_bank_path "$ID_BANK_PATH" \
  --id_sep_margin "$ID_SEP_MARGIN" \
  --id_intra_weight "$ID_INTRA_WEIGHT" \
  --id_sep_weight "$ID_SEP_WEIGHT" \
  --id_ema_beta "$ID_EMA_BETA" \
  --model_name_or_path "$BASE_MODEL_PATH" \
  "${MODEL_LOAD_ARGS[@]}" \
  --version "$PROMPT_VERSION" \
  --data_path "$DATA_PATH" \
  --image_folder "$IMAGE_FOLDER" \
  --vision_tower "$VISION_TOWER" \
  --mm_projector_type mlp2x_gelu \
  --mm_vision_select_layer -2 \
  --mm_use_im_start_end False \
  --mm_use_im_patch_token False \
  --image_aspect_ratio pad \
  --freeze_mm_mlp_adapter True \
  --group_by_modality_length False \
  --bf16 True \
  --output_dir "$OUTPUT_DIR" \
  --num_train_epochs "$NUM_TRAIN_EPOCHS" \
  --per_device_train_batch_size "$PER_DEVICE_TRAIN_BATCH_SIZE" \
  --per_device_eval_batch_size "$PER_DEVICE_EVAL_BATCH_SIZE" \
  --gradient_accumulation_steps "$GRADIENT_ACCUMULATION_STEPS" \
  --evaluation_strategy "no" \
  --save_strategy "steps" \
  --save_steps 50000 \
  --save_total_limit 1 \
  --learning_rate "$LEARNING_RATE" \
  --weight_decay 0. \
  --warmup_ratio 0.03 \
  --lr_scheduler_type "cosine" \
  --logging_steps 1 \
  --tf32 True \
  --model_max_length "$MODEL_MAX_LENGTH" \
  --gradient_checkpointing "$GRADIENT_CHECKPOINTING" \
  --dataloader_num_workers "$DATALOADER_NUM_WORKERS" \
  --lazy_preprocess True \
  --report_to none \
  --task "$TASK_NAME"
