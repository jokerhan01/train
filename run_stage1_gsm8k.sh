#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

ENV_NAME="${ENV_NAME:-cot-stage1}"
if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    conda create -y -n "$ENV_NAME" python=3.11
  fi
  conda activate "$ENV_NAME"
fi

python -m pip install -U pip
python -m pip install -U torch transformers datasets accelerate pandas matplotlib tqdm
if [[ "${INSTALL_VLLM:-0}" == "1" ]]; then
  python -m pip install -U vllm
fi
if [[ "${USE_DEEPSPEED:-0}" == "1" ]]; then
  python -m pip install -U deepspeed
fi

export MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-0.5B-Instruct}"
export OUTPUT_DIR="${OUTPUT_DIR:-/225010231/cot_stage1_output}"
export EVAL_OUTPUT_DIR="${EVAL_OUTPUT_DIR:-/225010231/cot_stage1_eval_results}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export BATCH_SIZE="${BATCH_SIZE:-4}"
export GRAD_ACCUM="${GRAD_ACCUM:-2}"
export EPOCHS="${EPOCHS:-2}"
export LEARNING_RATE="${LEARNING_RATE:-1e-5}"
export MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-0}"
export MODEL_PATH="$OUTPUT_DIR"
export EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"
export NUM_SAMPLES="${NUM_SAMPLES:-10}"
export EVAL_LIMIT="${EVAL_LIMIT:-0}"
export USE_VLLM="${USE_VLLM:-0}"
export USE_DEEPSPEED="${USE_DEEPSPEED:-0}"
export DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-$(pwd)/ds_config_fp16.json}"
export VLLM_TENSOR_PARALLEL_SIZE="${VLLM_TENSOR_PARALLEL_SIZE:-0}"
export VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.9}"
export VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-0}"

mkdir -p "$OUTPUT_DIR" "$EVAL_OUTPUT_DIR"

python train/stage_1.py 2>&1 | tee "$OUTPUT_DIR/stage1_train.log"
python train/stage_1_test.py 2>&1 | tee "$EVAL_OUTPUT_DIR/stage1_eval.log"
