# CoT Training Pipeline

This repository contains a multi-stage CoT training pipeline for math reasoning experiments.

## Main Features

- Stage 1 supervised fine-tuning on structured reasoning targets
- Stage 2 weighted language-model training with token importance weights
- Stage 3 DPO training through `verl`
- vLLM acceleration for generation-heavy evaluation and DPO data sampling
- Optional DeepSpeed support for Stage 1 and Stage 2
- Included GSM8K-derived artifacts and a local SVAMP snapshot

## Quick Start For 8xH200

Read the full guide:

```text
RUN_H200_GUIDE.md
```

Typical 8xH200 runtime flags:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export USE_VLLM=1
export VLLM_TENSOR_PARALLEL_SIZE=8
export USE_DEEPSPEED=1
```

Stage 1 GSM8K dry run:

```bash
MAX_TRAIN_SAMPLES=500 EVAL_LIMIT=100 EPOCHS=1 bash run_stage1_gsm8k.sh
```

## Important Files

```text
cot.py
DPO_DATA.py
train/stage_1.py
train/stage_2.py
train/stage_3.py
train/stage_1_test.py
vllm_utils.py
answer_utils.py
RUN_H200_GUIDE.md
```

## Verification

```bash
python -m unittest discover -s tests
python -m py_compile DPO_DATA.py train/stage_1.py train/stage_1_test.py train/stage_2.py vllm_utils.py
```
