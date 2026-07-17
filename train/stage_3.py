import os
import torch
import pandas as pd
import numpy as np
import random
import re
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from datasets import Dataset
from peft import PeftModel, LoraConfig, get_peft_model
from trl import DPOTrainer, DPOConfig
import matplotlib.pyplot as plt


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


BASE_MODEL = "/public2/RenJinke/Qwen2.5-72B-Instruct"
LORA_PATH = "/home/demo1/hanshankui/stage2_output"
OUTPUT_DIR = "/home/demo1/hanshankui/stage3_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

BATCH_SIZE = 1          # 每张 GPU 的 batch size
LEARNING_RATE = 5e-6
BETA = 0.3
EPOCHS = 2

# 构建 DPO 数据集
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

def build_shuffled_cot(cot: str) -> str:
    steps = split_cot_into_steps(cot)
    if len(steps) != 4:
        return cot
    shuffled = steps.copy()
    random.shuffle(shuffled)
    return f"Decomposition: {shuffled[0]}\nSolving: {shuffled[1]}\nVerification: {shuffled[2]}\nSummary: {shuffled[3]}"

def build_dpo_dataset(correct_cot_path, error_cot_path, output_csv_path, max_pairs=3000):
    df_correct = pd.read_parquet(correct_cot_path)
    df_error = pd.read_excel(error_cot_path)

    pos_pool = df_correct[['question', 'original_cot']].drop_duplicates().reset_index(drop=True)
    neg_core = df_error[['question', 'error_cot']].drop_duplicates().reset_index(drop=True)

    pairs = []
    core_grouped = neg_core.groupby('question').first().reset_index()
    for _, row in core_grouped.iterrows():
        question = row['question']
        chosen = pos_pool[pos_pool['question'] == question]['original_cot'].values
        if len(chosen) == 0:
            continue
        pairs.append({'prompt': question, 'chosen': chosen[0], 'rejected': row['error_cot']})

    for _, row in pos_pool.iterrows():
        question = row['question']
        chosen_cot = row['original_cot']
        shuffled_cot = build_shuffled_cot(chosen_cot)
        if shuffled_cot != chosen_cot:
            pairs.append({'prompt': question, 'chosen': chosen_cot, 'rejected': shuffled_cot})

    if len(pairs) > max_pairs:
        pairs = random.sample(pairs, max_pairs)
    print(f"构建了 {len(pairs)} 个 DPO 偏好对")

    df_pairs = pd.DataFrame(pairs)
    df_pairs.to_csv(output_csv_path, index=False)
    print(f"DPO 数据集已保存至 {output_csv_path}")
    return Dataset.from_pandas(df_pairs[['prompt', 'chosen', 'rejected']])

# 加载或构建数据集
csv_path = os.path.join(OUTPUT_DIR, "dpo_train.csv")
if os.path.exists(csv_path):
    print(f"加载已有 DPO 数据集: {csv_path}")
    df = pd.read_csv(csv_path)
    full_dataset = Dataset.from_pandas(df[['prompt', 'chosen', 'rejected']])
else:
    correct_cot_path = "/home/demo1/hanshankui/qwen_cot_alpha_output/gsm8k_cot_with_weights.parquet"
    error_cot_path = "/home/demo1/hanshankui/qwen_cot_alpha_output/cot_error_with_weights.xlsx"
    full_dataset = build_dpo_dataset(correct_cot_path, error_cot_path, csv_path, max_pairs=3000)

# 划分训练/验证集
dataset_dict = full_dataset.train_test_split(test_size=0.1, seed=42)
train_dataset = dataset_dict["train"]
eval_dataset = dataset_dict["test"]
print(f"训练样本数：{len(train_dataset)}，验证样本数：{len(eval_dataset)}")

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"      # DPO 训练通常需要 left padding

# 不再手动设置 device_map 和 max_memory，DeepSpeed 会接管
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
    use_cache=False,                 # 训练时关闭 KV cache
)
model = PeftModel.from_pretrained(model, LORA_PATH)
model = model.merge_and_unload()

# 添加 LoRA
lora_config = LoraConfig(
    task_type="CAUSAL_LM",
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
)
model = get_peft_model(model, lora_config)

# 启用梯度检查点（节省显存）
model.gradient_checkpointing_enable()

dpo_config = DPOConfig(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    num_train_epochs=EPOCHS,
    beta=BETA,
    logging_steps=10,
    save_strategy="epoch",
    evaluation_strategy="epoch",
    bf16=True,
    report_to="none",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    deepspeed="./ds_config_stage3.json",   # 指定 DeepSpeed 配置
)

loss_callback = LossLoggingCallback()

dpo_trainer = DPOTrainer(
    model=model,
    ref_model=None,                 # 使用隐式参考模型
    args=dpo_config,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    tokenizer=tokenizer,
    callbacks=[loss_callback],
)

# 开始训练
dpo_trainer.train()


if loss_callback.train_losses and loss_callback.eval_losses:
    plt.figure(figsize=(10, 6))
    plt.plot(loss_callback.steps, loss_callback.train_losses, label='Train Loss', alpha=0.7)
    total_steps = dpo_trainer.state.max_steps
    steps_per_epoch = total_steps / EPOCHS
    eval_steps_pos = [int(s * steps_per_epoch) for s in loss_callback.eval_steps]
    plt.plot(eval_steps_pos, loss_callback.eval_losses, marker='s', label='Validation Loss', linewidth=2)
    plt.xlabel('Global Steps')
    plt.ylabel('Loss')
    plt.title('Stage 3 DPO Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(OUTPUT_DIR, 'loss_curve.png'))
    plt.close()
    print("损失曲线已保存至", os.path.join(OUTPUT_DIR, 'loss_curve.png'))
else:
    print("未捕获到损失值，请检查日志输出。")


model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"阶段三 DPO 训练完成，模型保存至 {OUTPUT_DIR}")