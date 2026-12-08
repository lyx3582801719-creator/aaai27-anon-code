# SSAG-MoE Main Experiment Code

This folder contains the anonymized code files used for the main training and evaluation experiments of SSAG-MoE.

## Scope

Included:

- Main continual training scripts for 10 VQA tasks.
- Main evaluation scripts for task-wise evaluation and final-model evaluation.
- Core modified training and evaluation entry files.
- Core MoE-LoRA, routing, ID, and anchor-related implementation files.
- DeepSpeed ZeRO-2 configuration.

Not included:

- Datasets.
- Checkpoints.
- Logs.
- Generated results.
- Debug, visualization, ablation, and baseline experiment scripts.

## Anonymous Path Variables

All machine-specific paths have been replaced by neutral variables:

- `PROJECT_ROOT`: root directory containing `checkpoint/`, `CL4VQA/`, and `data/`.
- `PYTHON_BIN`: Python executable used for training/evaluation.
- `CHECKPOINT_ROOT`: output directory for task checkpoints.
- `MODEL_ROOT`: checkpoint directory used during evaluation.

Example:

```bash
export PROJECT_ROOT=/path/to/project_root
export PYTHON_BIN=/path/to/env/bin/python
export CHECKPOINT_ROOT=./checkpoints/CL4VQA/SSAG_MOE_main
```

Expected dataset layout:

```text
${PROJECT_ROOT}/CL4VQA/train/train_q_recognition.json
${PROJECT_ROOT}/CL4VQA/test/test_q_recognition.json
${PROJECT_ROOT}/data/
${PROJECT_ROOT}/checkpoint/vicuna-7b-v1.5
${PROJECT_ROOT}/checkpoint/clip-vit-large-patch14-336
${PROJECT_ROOT}/checkpoint/llava-v1.5-mlp2x-336px-pretrain-vicuna-7b-v1.5/mm_projector.bin
```

## Training

Run the full 10-task continual training sequence:

```bash
bash scripts/SSAG_MoE/Train/Train.sh
```

Run a single task:

```bash
bash scripts/SSAG_MoE/Train/1_recognition.sh
```

The default main-experiment settings are:

- shared experts: `4`
- specific expert pool size: `8`
- selected specific experts: `2`
- shared/specific group weights: `0.5 / 0.5`
- LoRA rank: `32`
- LoRA alpha: `64`
- ID dimension: `32`
- shared anchor weight: `1.0`
- specific anchor weight: `0.1`

## Evaluation

Evaluate each task using its corresponding task checkpoint:

```bash
bash scripts/SSAG_MoE/Eval/Eval_1_to_10_nohup.sh
```

Evaluate all tasks using the final task checkpoint:

```bash
bash scripts/SSAG_MoE/Eval/Eval_final_model_all_nohup.sh
```

Run a single task evaluation:

```bash
bash scripts/SSAG_MoE/Eval/1_eval_recognition.sh
```

## Notes

The Python files are provided as the main modified files relative to the LLaVA/PEFT-based codebase. If integrating into an existing project, place them in the corresponding package locations or update imports consistently.
