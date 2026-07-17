import os
import sys
from pathlib import Path
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1,2,3")
os.environ.setdefault("TMPDIR", "/public2/RenJinke/hanshankui/tmp")
os.environ.setdefault("TRITON_CACHE_DIR", "/public2/RenJinke/hanshankui/triton_cache")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/public2/RenJinke/hanshankui/torch_cache")
os.environ.setdefault("DS_TRITON_AUTOTUNE", "0")
os.environ.setdefault("TRITON_DISABLE", "1")
os.environ.setdefault("TORCHINDUCTOR_DISABLE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")




for d in [os.environ["TMPDIR"], os.environ["TRITON_CACHE_DIR"], os.environ["TORCHINDUCTOR_CACHE_DIR"]]:
    os.makedirs(d, exist_ok=True)


import torch
import pandas as pd
import numpy as np
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    TrainerCallback,
)
from datasets import Dataset
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')  
import matplotlib.pyplot as plt
import json

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train.stage_2_utils import align_token_weights_to_shift_labels


class LossLoggingCallback(TrainerCallback):
    def __init__(self):
        self.train_losses = []
        self.eval_losses = []
        self.steps = []
        self.eval_steps = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None:
            if 'loss' in logs:
                self.train_losses.append(logs['loss'])
                self.steps.append(state.global_step)
            if 'eval_loss' in logs:
                self.eval_losses.append(logs['eval_loss'])
                self.eval_steps.append(state.epoch)


BASE_MODEL = "/public2/RenJinke/hanshankui/stage1_output"
OUTPUT_DIR = "/public2/RenJinke/hanshankui/stage2_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)
USE_DEEPSPEED = os.environ.get("USE_DEEPSPEED", "").strip().lower() in {"1", "true", "yes", "on"}
DEEPSPEED_CONFIG = os.environ.get("DEEPSPEED_CONFIG", str(PROJECT_ROOT / "ds_config_stage2_fp16.json"))


BATCH_SIZE = 2             
GRAD_ACCUM = 8             
LEARNING_RATE = 1e-5
EPOCHS = 8
MAX_GRAD_NORM = 1.0
WEIGHT_THRESHOLD = 0.7


LAMBDA_LM = 0.6
LAMBDA_TOP = 0.4


MAX_LEN = 1536             
BF16_ENABLED = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
MODEL_DTYPE = torch.bfloat16 if BF16_ENABLED else torch.float16 if torch.cuda.is_available() else torch.float32


df_cot = pd.read_csv("/public2/RenJinke/hanshankui/qwen_cot_alpha_output/lpd_token_weights_10000.csv")
print(f"正确 CoT 样本数：{len(df_cot)}")
print("CSV 列名:", df_cot.columns.tolist())

# 列名统一
if 'cot' in df_cot.columns and 'original_cot' not in df_cot.columns:
    df_cot.rename(columns={'cot': 'original_cot'}, inplace=True)
if 'token_weights' in df_cot.columns:
    df_cot['token_weights'] = df_cot['token_weights'].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
    df_cot.rename(columns={'token_weights': 'cot_token_weights'}, inplace=True)

# 生成 token ids（如果没有）
if 'cot_token_ids' not in df_cot.columns:
    print("生成 cot_token_ids...")
    tokenizer_temp = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    df_cot['cot_token_ids'] = df_cot['original_cot'].apply(lambda x: tokenizer_temp.encode(x, add_special_tokens=False))
else:
    df_cot['cot_token_ids'] = df_cot['cot_token_ids'].apply(lambda x: json.loads(x) if isinstance(x, str) else x)

# 生成 token weights（如果没有）
if 'cot_token_weights' not in df_cot.columns:
    print("生成 cot_token_weights...")
    token_weight_df = pd.read_csv("/public2/RenJinke/hanshankui/hsk_data/token_alpha_i_table_recomputed.csv")
    token_weight_map = dict(zip(token_weight_df['ori_token'], token_weight_df['alpha_i']))
    tokenizer_temp = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    def gen_weights(row):
        tokens = tokenizer_temp.convert_ids_to_tokens(row['cot_token_ids'])
        return [token_weight_map.get(tok, 1.0) for tok in tokens]
    df_cot['cot_token_weights'] = df_cot.apply(gen_weights, axis=1)
else:
    df_cot['cot_token_weights'] = df_cot['cot_token_weights'].apply(lambda x: json.loads(x) if isinstance(x, str) else x)


tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
tokenizer.padding_side = "right"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ========== 划分训练/验证集 ==========
train_df = df_cot.sample(frac=0.9, random_state=42)
val_df = df_cot.drop(train_df.index)


SYSTEM_MESSAGE = (
    "You are a careful reasoning assistant. "
    "Reason step by step following the logical order: "
    "Decomposition -> Solving -> Verification -> Summary, "
    "then output the final answer on a new line as 'Answer: <number>'."
)


def build_user_content(question: str) -> str:
    return (
        f"Question: {question}\n"
        f"Please reason step by step following the logical order: "
        f"Decomposition -> Solving -> Verification -> Summary.\n"
        f"After reasoning, output 'Answer: <number>' on a new line."
    )


def build_samples(dataframe):
    samples = []
    eos = tokenizer.eos_token
    if eos is None:
        raise ValueError("tokenizer.eos_token is None")

    for _, row in dataframe.iterrows():
        messages = [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": build_user_content(row['question'])},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)['input_ids']

        cot_ids = row['cot_token_ids']
        answer_text = "\nAnswer: " + str(row['correct_answer']) + eos
        answer_ids = tokenizer(answer_text, add_special_tokens=False)['input_ids']

        # 权重对齐
        weights = row['cot_token_weights']
        if len(weights) != len(cot_ids):
            min_len = min(len(weights), len(cot_ids))
            weights = weights[:min_len]
            cot_ids = cot_ids[:min_len]

        top_indices = [i for i, w in enumerate(weights) if w > WEIGHT_THRESHOLD]
        global_top_indices = [len(prompt_ids) + idx for idx in top_indices]

        full_input_ids = prompt_ids + cot_ids + answer_ids

        samples.append({
            "input_ids": full_input_ids,
            "cot_token_weights": weights,
            "prompt_length": len(prompt_ids),
            "cot_length": len(cot_ids),
            "topk_global_indices": global_top_indices,
            "num_key_tokens": len(top_indices),
        })
    return samples

train_samples = build_samples(train_df)
val_samples = build_samples(val_df)

all_key_counts = [s["num_key_tokens"] for s in train_samples]
print(f"训练样本中关键 token 数量统计: min={min(all_key_counts)}, max={max(all_key_counts)}, mean={np.mean(all_key_counts):.2f}")
print(f"训练样本数：{len(train_samples)}，验证样本数：{len(val_samples)}")

# ===== 确认 chat template + EOS 拼接正确 =====
if train_samples:
    _s = train_samples[0]
    _ids = _s["input_ids"]
    _plen = _s["prompt_length"]
    print("=== 抽查格式===")
    print("[prompt 段] ", repr(tokenizer.decode(_ids[:_plen])))
    print("[response 段] ", repr(tokenizer.decode(_ids[_plen:])))
    print(f"末尾 token id={_ids[-1]}, eos_token_id={tokenizer.eos_token_id}, 匹配={_ids[-1] == tokenizer.eos_token_id}")

train_dataset = Dataset.from_list(train_samples)
val_dataset = Dataset.from_list(val_samples)

class CustomDataCollator:
    def __init__(self, tokenizer, max_length=MAX_LEN):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, features):
        batch_input_ids = [f["input_ids"] for f in features]
        max_len = min(max(len(ids) for ids in batch_input_ids), self.max_length)

        padded_input_ids = []
        attention_mask = []
        labels = []
        batch_token_weights = []
        batch_topk_positions = []

        for f in features:
            input_ids = f["input_ids"]
            trunc_ids = input_ids[:max_len]
            pad_len = max_len - len(trunc_ids)

            padded_ids = trunc_ids + [self.tokenizer.pad_token_id] * pad_len
            mask = [1] * len(trunc_ids) + [0] * pad_len

            prompt_len = min(f["prompt_length"], max_len)
            lbl = [-100] * prompt_len + trunc_ids[prompt_len:]
            lbl = lbl + [-100] * pad_len

            padded_input_ids.append(padded_ids)
            attention_mask.append(mask)
            labels.append(lbl)

            # 构建 token weights
            weights = torch.zeros(max_len, dtype=torch.float)
            start = f["prompt_length"]
            end = start + f["cot_length"]
            if start < max_len:
                end = min(end, max_len)
                weight_list = f["cot_token_weights"]
                needed = end - start
                if len(weight_list) > needed:
                    weight_list = weight_list[:needed]
                elif len(weight_list) < needed:
                    weight_list = weight_list + [0.0] * (needed - len(weight_list))
                weights[start:end] = torch.tensor(weight_list, dtype=torch.float)
            batch_token_weights.append(weights)

            # 过滤越界的 topk 位置
            valid_topk = [idx for idx in f["topk_global_indices"] if idx < max_len]
            batch_topk_positions.append(valid_topk)

        return {
            "input_ids": torch.tensor(padded_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "token_weights": torch.stack(batch_token_weights),
            "topk_positions": batch_topk_positions,
        }

# ========== 自定义 Trainer（加权损失） ==========
class Stage2Trainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = False

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        )
        logits = outputs.logits
        labels = inputs["labels"]

        # 标准语言模型损失（加权，仅 CoT 部分）
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        shift_weights = align_token_weights_to_shift_labels(inputs["token_weights"])
        loss_fct = nn.CrossEntropyLoss(reduction='none')
        per_token_loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1)
        ).view(shift_labels.shape)
        lm_loss = (per_token_loss * shift_weights).sum() / (shift_weights.sum() + 1e-8)

        # 关键 token 强化损失（权重 > 阈值）
        topk_positions_list = inputs["topk_positions"]
        topk_loss = 0.0
        total_topk = 0
        for i, positions in enumerate(topk_positions_list):
            for pos in positions:
                if 0 < pos < logits.shape[1]:
                    pred_logits = logits[i, pos-1, :]
                    target_id = labels[i, pos]
                    if target_id != -100:
                        loss = F.cross_entropy(pred_logits.unsqueeze(0), target_id.unsqueeze(0))
                        topk_loss += loss
                        total_topk += 1
        if total_topk > 0:
            topk_loss /= total_topk

        total_loss = LAMBDA_LM * lm_loss + LAMBDA_TOP * topk_loss

        # 检测 NaN
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            print("Warning: NaN/Inf loss detected, returning zero loss")
            total_loss = torch.tensor(0.0, requires_grad=True, device=total_loss.device)

        if return_outputs:
            return total_loss, outputs
        return total_loss


model_kwargs = {
    "torch_dtype": MODEL_DTYPE,
    "trust_remote_code": True,
    "use_cache": False,
}
if not USE_DEEPSPEED:
    model_kwargs.update({
        "device_map": "auto",
        "max_memory": {i: "40GB" for i in range(4)},
    })
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, **model_kwargs)
model.gradient_checkpointing_enable()   


for param in model.parameters():
    param.requires_grad = True

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total params: {total_params}, Trainable params: {trainable_params} ({100*trainable_params/total_params:.2f}%)")


training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LEARNING_RATE,
    num_train_epochs=EPOCHS,
    logging_steps=100,
    save_strategy="epoch",
    eval_strategy="epoch",
    fp16=torch.cuda.is_available() and not BF16_ENABLED,
    bf16=BF16_ENABLED,
    report_to="none",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    remove_unused_columns=False,
    dataloader_num_workers=0,   
    max_grad_norm=MAX_GRAD_NORM,
    save_total_limit=2,          
    deepspeed=DEEPSPEED_CONFIG if USE_DEEPSPEED else None,
)

loss_callback = LossLoggingCallback()
data_collator = CustomDataCollator(tokenizer, max_length=MAX_LEN)

trainer = Stage2Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator,
    callbacks=[loss_callback],
)

resume_from_checkpoint = None
if os.path.exists(OUTPUT_DIR):
    checkpoints = [d for d in os.listdir(OUTPUT_DIR) if d.startswith("checkpoint-")]
    if checkpoints:
        # 按修改时间取最新的完整 checkpoint
        latest = max(checkpoints, key=lambda x: os.path.getmtime(os.path.join(OUTPUT_DIR, x)))
        index_file = os.path.join(OUTPUT_DIR, latest, "model.safetensors.index.json")
        if os.path.exists(index_file):
            resume_from_checkpoint = os.path.join(OUTPUT_DIR, latest)
            print(f"恢复 checkpoint: {resume_from_checkpoint}")
        else:
            print(f"忽略不完整的 checkpoint: {latest}")


trainer.train(resume_from_checkpoint=resume_from_checkpoint)


if loss_callback.train_losses and loss_callback.eval_losses:
    plt.figure(figsize=(10, 6))
    plt.plot(loss_callback.steps, loss_callback.train_losses, label='Train Loss', alpha=0.7)
    total_steps = trainer.state.max_steps
    steps_per_epoch = total_steps / EPOCHS
    eval_steps_pos = [int(s * steps_per_epoch) for s in loss_callback.eval_steps]
    plt.plot(eval_steps_pos, loss_callback.eval_losses, marker='s', label='Validation Loss', linewidth=2)
    plt.xlabel('Global Steps')
    plt.ylabel('Loss')
    plt.title('Stage 2 Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(OUTPUT_DIR, 'loss_curve.png'))
    plt.close()
    print("损失曲线已保存至", os.path.join(OUTPUT_DIR, 'loss_curve.png'))
else:
    print("未捕获到损失值，请检查日志输出。")

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"阶段二训练完成，模型保存至 {OUTPUT_DIR}")
