# 8xH200 Experiment Run Guide

This guide runs the current CoT training pipeline on an 8xH200 machine:

- Models: Qwen2.5-0.5B, Qwen-7B, Llama-7B variants
- Datasets: GSM8K and SVAMP
- Stages: Stage 1 SFT, Stage 2 weighted LM training, Stage 3 DPO
- Ablations: full pipeline, w/o Stage 1, w/o Stage 2, w/o Stage 3
- Acceleration: vLLM for generation/evaluation/DPO sampling, optional DeepSpeed for Stage 1 and Stage 2

## 1. Hardware And Disk

Recommended minimum for the full experiment:

```bash
8xH200
CPU >= 32 cores
RAM >= 256 GB
Data disk >= 1 TB
System disk >= 100 GB
```

Do not run the full experiment on a 50 GB data disk. Model caches, checkpoints, DPO parquet files, logs, and ablation outputs will exceed that quickly.

## 2. Repository Layout

Important files:

```text
cot.py                         # CoT generation and token-weight computation
DPO_DATA.py                    # DPO pair generation; supports USE_VLLM=1
train/stage_1.py               # Stage 1 SFT; supports USE_DEEPSPEED=1
train/stage_2.py               # Stage 2 weighted training; supports USE_DEEPSPEED=1
train/stage_3.py               # Stage 3 verl DPO launcher
train/stage_1_test.py          # pass@1/pass@5/pass@10 evaluation; supports USE_VLLM=1
vllm_utils.py                  # vLLM wrapper
answer_utils.py                # final answer parser
run_stage1_gsm8k.sh            # Stage 1 + evaluation convenience runner
ds_config_fp16.json            # A800/A6000/H200-compatible fp16 DeepSpeed config
ds_config_stage2_fp16.json     # Stage 2 fp16 DeepSpeed config
datasets--ChilleD--SVAMP/      # Local SVAMP snapshot
```

Tracked dataset/artifact files currently included:

```text
dpo_dataset.csv
lpd_token_weights_10000.zip
re_resume_token_weights.csv
lpd_token_weights(1).csv
datasets--ChilleD--SVAMP/
```

GSM8K is loaded from Hugging Face by `datasets.load_dataset("gsm8k", "main")`.

## 3. Environment Setup

Use a fresh environment on the rented machine:

```bash
conda create -y -n cot-h200 python=3.11
conda activate cot-h200

python -m pip install -U pip
python -m pip install -U torch transformers datasets accelerate pandas matplotlib tqdm pyarrow
python -m pip install -U vllm deepspeed
```

If the platform provides a CUDA/PyTorch image, prefer a stable CUDA 12.x PyTorch image even when the driver is newer. New drivers are backward-compatible, while CUDA 13-era Python wheels may be less mature.

Set cache paths to the large data disk:

```bash
export WORK_ROOT=/data/cot-main
export HF_HOME=/data/hf_cache
export TRANSFORMERS_CACHE=/data/hf_cache
export HF_DATASETS_CACHE=/data/hf_datasets
export TMPDIR=/data/tmp
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$TMPDIR"
```

## 4. Common Runtime Flags

For 8xH200:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export USE_VLLM=1
export VLLM_TENSOR_PARALLEL_SIZE=8
export VLLM_GPU_MEMORY_UTILIZATION=0.90
export USE_DEEPSPEED=1
```

For DeepSpeed, default configs use fp16. H200 also supports bf16; if you want bf16, pass the original bf16 configs explicitly:

```bash
export DEEPSPEED_CONFIG="$PWD/ds_config.json"          # Stage 1
export DEEPSPEED_CONFIG="$PWD/ds_config_stage2.json"   # Stage 2
```

Use only one `DEEPSPEED_CONFIG` at a time for the script you are running.

## 5. Dry Run First

Before full runs, validate the whole stack:

```bash
export CUDA_VISIBLE_DEVICES=0,1
export MAX_TRAIN_SAMPLES=500
export EVAL_LIMIT=100
export EPOCHS=1
export INSTALL_VLLM=1
export USE_VLLM=1
export USE_DEEPSPEED=1
export VLLM_TENSOR_PARALLEL_SIZE=2

bash run_stage1_gsm8k.sh
```

Expected outputs:

```text
/225010231/cot_stage1_output/stage1_train.log
/225010231/cot_stage1_eval_results/stage1_eval.log
/225010231/cot_stage1_eval_results/eval_results.txt
```

Fix all environment issues during dry run before starting the full experiment.

## 6. Stage 1 Full Run

For GSM8K Stage 1 on 8xH200:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export MODEL_NAME=Qwen/Qwen2.5-7B-Instruct
export OUTPUT_DIR=/data/outputs/qwen7b_gsm8k/stage1
export EVAL_OUTPUT_DIR=/data/outputs/qwen7b_gsm8k/eval_stage1
export BATCH_SIZE=1
export GRAD_ACCUM=16
export EPOCHS=2
export USE_DEEPSPEED=1
export DEEPSPEED_CONFIG="$PWD/ds_config_fp16.json"
export USE_VLLM=1
export INSTALL_VLLM=1
export VLLM_TENSOR_PARALLEL_SIZE=8

bash run_stage1_gsm8k.sh
```

For Llama-7B, set `MODEL_NAME` to the exact Hugging Face model id you intend to use. If the model is gated, log in first:

```bash
huggingface-cli login
```

## 7. Stage 2 Weighted Training

Set the Stage 2 paths in `train/stage_2.py` or run with environment-specific edits before launch. For the current script, important paths are:

```text
BASE_MODEL  # Stage 1 output
OUTPUT_DIR  # Stage 2 output
df_cot input CSV  # token weights data
```

Then run:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export USE_DEEPSPEED=1
export DEEPSPEED_CONFIG="$PWD/ds_config_stage2_fp16.json"
python train/stage_2.py
```

If DeepSpeed causes problems, unset `USE_DEEPSPEED` and reduce batch size:

```bash
unset USE_DEEPSPEED
export BATCH_SIZE=1
python train/stage_2.py
```

## 8. DPO Data Generation With vLLM

After Stage 2:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export USE_VLLM=1
export VLLM_TENSOR_PARALLEL_SIZE=8
export VLLM_GPU_MEMORY_UTILIZATION=0.90
python DPO_DATA.py
```

`DPO_DATA.py` still has a transformers fallback. Disable vLLM with:

```bash
export USE_VLLM=0
python DPO_DATA.py
```

## 9. Stage 3 DPO

Stage 3 uses `verl.trainer.dpo_trainer`:

```bash
python train/stage_3.py
```

Make sure `DPO_DATASET_PATH`, `MODEL_PATH`, and `OUTPUT_DIR` in `train/stage_3.py` point to the current model/dataset run.

## 10. Final Evaluation

Use vLLM for pass@k:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export MODEL_PATH=/data/outputs/qwen7b_gsm8k/stage3
export EVAL_OUTPUT_DIR=/data/outputs/qwen7b_gsm8k/final_eval
export USE_VLLM=1
export VLLM_TENSOR_PARALLEL_SIZE=8
export NUM_SAMPLES=10
export EVAL_LIMIT=0

python train/stage_1_test.py
```

Read:

```text
$EVAL_OUTPUT_DIR/eval_results.txt
```

## 11. SVAMP Runs

The repository includes a local SVAMP snapshot under:

```text
datasets--ChilleD--SVAMP/
```

For a clean implementation, add a dataset selector around the current GSM8K loader before launching formal SVAMP experiments:

```text
DATASET_NAME=gsm8k
DATASET_NAME=svamp
```

At minimum, verify the SVAMP parquet schema first:

```bash
python - <<'PY'
import pandas as pd
from pathlib import Path
root = Path("datasets--ChilleD--SVAMP/snapshots/5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef/data")
for path in sorted(root.glob("*.parquet")):
    df = pd.read_parquet(path)
    print(path.name, df.columns.tolist(), len(df))
    print(df.head(2))
PY
```

Then adapt the question/answer parser to the actual column names.

## 12. Ablation Matrix

Run this matrix for each model and dataset:

```text
full:        Stage 1 -> Stage 2 -> DPO data -> Stage 3 -> eval
w/o Stage 1: base model -> Stage 2 -> DPO data -> Stage 3 -> eval
w/o Stage 2: Stage 1 -> DPO data -> Stage 3 -> eval
w/o Stage 3: Stage 1 -> Stage 2 -> eval
```

Reuse intermediate outputs:

- `w/o Stage 3` reuses Stage 2 output directly.
- `w/o Stage 2` reuses Stage 1 output and skips weighted training.
- `w/o Stage 1` uses base model as `BASE_MODEL`.

Do not rerun shared stages unnecessarily.

## 13. Suggested Directory Layout

Use one output root per model/dataset:

```text
/data/outputs/
  qwen7b_gsm8k/
    stage1/
    stage2/
    dpo/
    stage3/
    final_eval/
    ablations/
  qwen7b_svamp/
  llama7b_gsm8k/
  llama7b_svamp/
```

## 14. Monitoring

Useful commands:

```bash
nvidia-smi
watch -n 5 nvidia-smi
df -h
du -sh /data/outputs/* /data/hf_cache 2>/dev/null
tail -f /data/outputs/qwen7b_gsm8k/stage1/stage1_train.log
```

## 15. Failure Handling

Common issues:

- vLLM install fails: use the platform's recommended CUDA 12.x PyTorch/vLLM image.
- OOM during training: reduce `BATCH_SIZE`, increase `GRAD_ACCUM`, keep `USE_DEEPSPEED=1`.
- OOM during vLLM: lower `VLLM_GPU_MEMORY_UTILIZATION` to `0.80` or reduce `VLLM_TENSOR_PARALLEL_SIZE` only if necessary.
- Disk full: delete older checkpoints, reduce `save_total_limit`, move HF caches to `/data`.
- NCCL hangs: check `CUDA_VISIBLE_DEVICES`, driver visibility, and single-node networking.

## 16. Minimal Verification Checklist

Before expensive runs:

```bash
python -m unittest discover -s tests
python -m py_compile DPO_DATA.py train/stage_1.py train/stage_1_test.py train/stage_2.py vllm_utils.py
python -c "import json; json.load(open('ds_config_fp16.json')); json.load(open('ds_config_stage2_fp16.json'))"
```

Before reporting results, always archive:

```text
eval_results.txt
stage*_train.log
stage1_eval.log
meta json/parquet paths
git commit hash
exact model id
exact dataset split
```
