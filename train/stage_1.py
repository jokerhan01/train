import os
import sys
from pathlib import Path
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import pandas as pd
import random
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    TrainerCallback
)
from datasets import Dataset, load_dataset
import re
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train.stage_1_utils import (
    build_stage1_steps_from_gsm8k,
    build_stage1_target,
    extract_gsm8k_final_answer,
    tokenize_prompt_target,
)


class LossLoggingCallback(TrainerCallback):
    def __init__(self):
        self.train_losses = []
        self.eval_losses = []
        self.epochs = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None:
            if 'loss' in logs:
                self.train_losses.append(logs['loss'])
                self.epochs.append(state.epoch)
            if 'eval_loss' in logs:
                self.eval_losses.append(logs['eval_loss'])


class GenerationCallback(TrainerCallback):
    def __init__(self, tokenizer, eval_dataset, num_samples=3, max_new_tokens=512):
        self.tokenizer = tokenizer
        self.eval_dataset = eval_dataset
        self.num_samples = min(num_samples, len(eval_dataset))
        self.max_new_tokens = max_new_tokens
        # 取验证集的前几个样本（固定索引，便于观察）
        self.sample_indices = list(range(self.num_samples))

    def on_evaluate(self, args, state, control, **kwargs):
        """每个 epoch 结束后自动调用"""
        model = kwargs['model']
        model.eval()
        print("\n" + "="*80)
        print(f"Epoch {state.epoch:.2f} - 模型生成示例:")
        for idx in self.sample_indices:
            sample = self.eval_dataset[idx]
            full_text = sample["text"]
            print(f"样本 {idx}: 无法自动生成（需要保留 prompt 列）")
        model.train()
        print("="*80 + "\n")



MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/225010231/cot_stage1_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "4"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "2"))
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "1e-5"))
EPOCHS = float(os.environ.get("EPOCHS", "2"))
MAX_TRAIN_SAMPLES = int(os.environ.get("MAX_TRAIN_SAMPLES", "0"))
USE_DEEPSPEED = os.environ.get("USE_DEEPSPEED", "").strip().lower() in {"1", "true", "yes", "on"}
DEEPSPEED_CONFIG = os.environ.get("DEEPSPEED_CONFIG", str(PROJECT_ROOT / "ds_config_fp16.json"))


print("加载 GSM8K 训练集...")
dataset = load_dataset("gsm8k", "main", split="train")
if MAX_TRAIN_SAMPLES > 0:
    dataset = dataset.select(range(min(MAX_TRAIN_SAMPLES, len(dataset))))
df = pd.DataFrame(dataset)
print(f"加载 GSM8K 数据，共 {len(df)} 条")


def split_cot_into_steps(cot: str) -> list:
    steps = []
    patterns = [
        (r"Decomposition[：:]?\s*(.*?)(?=Solving[：:]|Verification[：:]|Summary[：:]|$)", "Decomposition"),
        (r"Solving[：:]?\s*(.*?)(?=Verification[：:]|Summary[：:]|$)", "Solving"),
        (r"Verification[：:]?\s*(.*?)(?=Summary[：:]|$)", "Verification"),
        (r"Summary[：:]?\s*(.*?)$", "Summary"),
    ]
    for pat, _ in patterns:
        m = re.search(pat, cot, re.DOTALL | re.IGNORECASE)
        if m:
            steps.append(m.group(1).strip())
        else:
            steps.append("")
    while len(steps) < 4:
        steps.append("")
    return steps[:4]


def build_stage1_sample(question, steps, final_answer, used_keys_set, tokenizer):
    shuffled = steps.copy()
    random.shuffle(shuffled)
    do_mask = random.random() < 0.7
    if do_mask:
        num_to_mask = max(1, int(len(shuffled) * 0.15))
        mask_positions = random.sample(range(len(shuffled)), num_to_mask)
        for pos in mask_positions:
            shuffled[pos] = "<MASK>"
    steps_text = "\n".join([f"[Step {i+1}] {s}" for i, s in enumerate(shuffled)])

    user_content = f"""Question: {question}
The reasoning steps below are shuffled and some are missing. Please complete the missing steps and rearrange them into the correct logical order: Decomposition → Solving → Verification → Summary.
{steps_text}
Output the complete, correctly ordered reasoning chain (including any completed missing steps) and finally give the answer."""

    system_content = "You are a helpful assistant that solves math problems step by step."

    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content}
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    target = build_stage1_target(steps, final_answer, tokenizer.eos_token or "")

    key = (prompt, target)
    if key in used_keys_set:
        return build_stage1_sample(question, steps, final_answer, used_keys_set, tokenizer)
    used_keys_set.add(key)
    return {"prompt": prompt, "target": target}


tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer.padding_side = "right"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


train_df = df.sample(frac=0.9, random_state=42)
val_df = df.drop(train_df.index)

# 生成训练样本
used_keys_train = set()
train_samples = []
for _, row in train_df.iterrows():
    steps = build_stage1_steps_from_gsm8k(row["question"], row["answer"])
    final_answer = extract_gsm8k_final_answer(row["answer"])
    if steps is None or final_answer is None:
        continue
    for _ in range(6):
        sample = build_stage1_sample(row["question"], steps, final_answer, used_keys_train, tokenizer)
        train_samples.append(sample)

# 生成验证样本
used_keys_val = set()
val_samples = []
for _, row in val_df.iterrows():
    steps = build_stage1_steps_from_gsm8k(row["question"], row["answer"])
    final_answer = extract_gsm8k_final_answer(row["answer"])
    if steps is None or final_answer is None:
        continue
    sample = build_stage1_sample(row["question"], steps, final_answer, used_keys_val, tokenizer)
    val_samples.append(sample)

print(f"训练样本数：{len(train_samples)}，验证样本数：{len(val_samples)}")

def format_fn(example):
    return tokenize_prompt_target(example, tokenizer, max_length=2048)

train_dataset = Dataset.from_list(train_samples).map(format_fn, remove_columns=[])
val_dataset = Dataset.from_list(val_samples).map(format_fn, remove_columns=[])
bf16_enabled = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
model_dtype = torch.bfloat16 if bf16_enabled else torch.float16 if torch.cuda.is_available() else torch.float32
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=model_dtype,
    trust_remote_code=True,
)
model.use_cache = False
model.gradient_checkpointing_enable()

print("模型加载完成，所有参数可训练")

class MyDataCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        input_ids = [f["input_ids"] for f in features]
        attention_mask = [f["attention_mask"] for f in features]
        labels = [f["labels"] for f in features]

        max_len = max(len(ids) for ids in input_ids)

        def pad(seq, pad_val, max_len):
            return seq + [pad_val] * (max_len - len(seq))

        padded_input_ids = [pad(ids, self.tokenizer.pad_token_id, max_len) for ids in input_ids]
        padded_attention_mask = [pad(mask, 0, max_len) for mask in attention_mask]
        padded_labels = [pad(lbl, -100, max_len) for lbl in labels]

        return {
            "input_ids": torch.tensor(padded_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(padded_attention_mask, dtype=torch.long),
            "labels": torch.tensor(padded_labels, dtype=torch.long),
        }

data_collator = MyDataCollator(tokenizer)


class GenerationCallback(TrainerCallback):
    def __init__(self, tokenizer, eval_dataset, num_samples=3, max_new_tokens=512):
        self.tokenizer = tokenizer
        self.eval_dataset = eval_dataset
        self.num_samples = min(num_samples, len(eval_dataset))
        self.max_new_tokens = max_new_tokens
        self.sample_indices = list(range(self.num_samples))

    def on_evaluate(self, args, state, control, **kwargs):
        model = kwargs['model']
        model.eval()
        print("\n" + "="*80)
        print(f"Epoch {state.epoch:.2f} - 模型生成示例:")
        for idx in self.sample_indices:
            sample = self.eval_dataset[idx]
            prompt = sample["prompt"]
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            generated = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            # 提取生成的 CoT 部分（去掉 prompt）
            if generated.startswith(prompt):
                generated_cot = generated[len(prompt):].strip()
            else:
                generated_cot = generated.strip()
            # 尝试提取答案数字
            answer_match = re.search(r"Answer:\s*(\d+)", generated_cot)
            pred_answer = answer_match.group(1) if answer_match else "未找到"
            print(f"样本 {idx}:")
            print(f"生成 CoT (前200字符): {generated_cot[:200]}...")
            print(f"预测答案: {pred_answer}")
            print("-"*40)
        model.train()
        print("="*80 + "\n")


training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=5e-6,                     # 降低学习率
    weight_decay=0.01,                      # 添加正则化
    warmup_steps=100,                       # 预热
    lr_scheduler_type="cosine",             # 余弦退火
    num_train_epochs=EPOCHS,
    logging_steps=5,
    save_strategy="epoch",
    eval_strategy="epoch",
    fp16=torch.cuda.is_available() and not bf16_enabled,
    bf16=bf16_enabled,
    report_to="none",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    remove_unused_columns=False,
    max_grad_norm=1.0,                      # 梯度裁剪
    deepspeed=DEEPSPEED_CONFIG if USE_DEEPSPEED else None,
)

loss_callback = LossLoggingCallback()
gen_callback = GenerationCallback(tokenizer, val_dataset, num_samples=3, max_new_tokens=512)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator,
    callbacks=[loss_callback, gen_callback],
)

trainer.train()

if loss_callback.train_losses and loss_callback.eval_losses:
    plt.figure(figsize=(10, 6))
    epochs_train = loss_callback.epochs[:len(loss_callback.train_losses)]
    plt.plot(epochs_train, loss_callback.train_losses, label='Train Loss', marker='o')
    eval_epochs = list(range(1, len(loss_callback.eval_losses)+1))
    plt.plot(eval_epochs, loss_callback.eval_losses, label='Validation Loss', marker='s')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Stage 1 Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(OUTPUT_DIR, 'loss_curve.png'))
    plt.close()
    print("损失曲线已保存至", os.path.join(OUTPUT_DIR, 'loss_curve.png'))
else:
    print("未捕获到损失值，请检查日志输出")


model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print("阶段一训练完成，全参数微调模型已保存至", OUTPUT_DIR)
