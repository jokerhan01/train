import os
os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,6,7"

import torch
import pandas as pd
import re
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from datasets import load_from_disk


MODEL_PATH = "/home/demo1/hanshankui/stage1_output"
OUTPUT_DIR = "/home/demo1/hanshankui/eval_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


BATCH_SIZE = 64
MAX_NEW_TOKENS = 512
NUM_SAMPLES = 10
TEMPERATURE = 0.8
TOP_P = 0.95

print("加载 GSM8K 测试集...")
dataset = load_from_disk("/public2/RenJinke/gsm8k_data")["test"].select(range(200, 600))
df = pd.DataFrame(dataset)
df['correct_answer'] = df['answer'].apply(lambda x: int(re.findall(r'\d+', x)[-1]))
df = df[['question', 'correct_answer']].reset_index(drop=True)
print(f"测试集大小：{len(df)}")


print("加载模型...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
    device_map="auto",
    max_memory={i: "40GB" for i in range(4)},  # 后四卡
)
model.eval()
print("模型加载完成")

cot_prompt = """Reason step by step in exactly 4 labeled sections:

Decomposition:
Solving:
Verification:
Summary:

Then give the final answer on a new line: Answer:"""

def build_prompt(question):
    return f"Question: {question}\n\n{cot_prompt}\nReasoning:"

def extract_answer(text):
    # 匹配 Answer: 后面的数字
    match = re.search(r"Answer:\s*(\d+)", text)
    if match:
        return int(match.group(1))
    # 如果没有 Answer: 标签，尝试在最后找数字
    nums = re.findall(r'\d+', text)
    if nums:
        return int(nums[-1])
    return None

def generate_answers_greedy(questions, batch_size=4):
    answers = []
    for i in tqdm(range(0, len(questions), batch_size), desc="Greedy generation"):
        batch_q = questions[i:i+batch_size]
        prompts = [build_prompt(q) for q in batch_q]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
        for output, q in zip(outputs, batch_q):
            text = tokenizer.decode(output, skip_special_tokens=True)
            # 提取 "Reasoning:" 之后的部分
            if "Reasoning:" in text:
                text = text.split("Reasoning:")[-1].strip()
            ans = extract_answer(text)
            answers.append(ans if ans is not None else -1)
    return answers

def generate_answers_sample(questions, num_samples=10, batch_size=4):

    all_answers = []
    for q in tqdm(questions, desc="Sampling"):
        q_answers = []
        prompts = [build_prompt(q)] * num_samples
        for i in range(0, num_samples, batch_size):
            batch_prompts = prompts[i:i+batch_size]
            inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=True,
                    temperature=TEMPERATURE,
                    top_p=TOP_P,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                )
            for output in outputs:
                text = tokenizer.decode(output, skip_special_tokens=True)
                if "Reasoning:" in text:
                    text = text.split("Reasoning:")[-1].strip()
                ans = extract_answer(text)
                q_answers.append(ans if ans is not None else -1)
        all_answers.append(q_answers)
    return all_answers


def pass_at_k(answers_list, correct_answers, k=1):
    correct = 0
    for answers, true_ans in zip(answers_list, correct_answers):
        if true_ans in answers[:k]:
            correct += 1
    return correct / len(correct_answers)

questions = df['question'].tolist()
correct_answers = df['correct_answer'].tolist()

print("\n计算 pass@1...")
greedy_answers = generate_answers_greedy(questions, batch_size=BATCH_SIZE)
acc_greedy = sum(1 for a, t in zip(greedy_answers, correct_answers) if a == t) / len(questions)
print(f"pass@1 (greedy) = {acc_greedy:.4f}")

print(f"\n采样生成 {NUM_SAMPLES} 次...")
sampled_answers = generate_answers_sample(questions, num_samples=NUM_SAMPLES, batch_size=BATCH_SIZE)

for k in [1, 5, 10]:
    acc = pass_at_k(sampled_answers, correct_answers, k=min(k, NUM_SAMPLES))
    print(f"pass@{k} = {acc:.4f}")

results = {
    "pass@1_greedy": acc_greedy,
    f"pass@{NUM_SAMPLES}": pass_at_k(sampled_answers, correct_answers, k=NUM_SAMPLES),
}
print("\n结果已保存至:", OUTPUT_DIR)
with open(os.path.join(OUTPUT_DIR, "eval_results.txt"), "w") as f:
    for k, v in results.items():
        f.write(f"{k}: {v:.4f}\n")