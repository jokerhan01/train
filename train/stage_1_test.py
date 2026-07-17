import os
import sys
from pathlib import Path
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import torch
import pandas as pd
import re
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from answer_utils import extract_final_answer
from train.stage_1_utils import extract_gsm8k_final_answer
from vllm_utils import VLLMTextGenerator, is_vllm_enabled


MODEL_PATH = os.environ.get("MODEL_PATH", "/225010231/cot_stage1_output")
OUTPUT_DIR = os.environ.get("EVAL_OUTPUT_DIR", "/225010231/cot_stage1_eval_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)


BATCH_SIZE = int(os.environ.get("EVAL_BATCH_SIZE", "64"))
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "512"))
NUM_SAMPLES = int(os.environ.get("NUM_SAMPLES", "10"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.8"))
TOP_P = float(os.environ.get("TOP_P", "0.95"))
EVAL_START = int(os.environ.get("EVAL_START", "0"))
EVAL_LIMIT = int(os.environ.get("EVAL_LIMIT", "0"))
USE_VLLM = is_vllm_enabled()
VLLM_TENSOR_PARALLEL_SIZE = int(os.environ.get("VLLM_TENSOR_PARALLEL_SIZE", "0")) or None
VLLM_GPU_MEMORY_UTILIZATION = float(os.environ.get("VLLM_GPU_MEMORY_UTILIZATION", "0.9"))
VLLM_MAX_MODEL_LEN = int(os.environ.get("VLLM_MAX_MODEL_LEN", "0")) or None

print("加载 GSM8K 测试集...")
dataset = load_dataset("gsm8k", "main", split="test")
if EVAL_START:
    dataset = dataset.select(range(EVAL_START, len(dataset)))
if EVAL_LIMIT > 0:
    dataset = dataset.select(range(min(EVAL_LIMIT, len(dataset))))
df = pd.DataFrame(dataset)
df['correct_answer'] = df['answer'].apply(extract_gsm8k_final_answer)
df = df[['question', 'correct_answer']].reset_index(drop=True)
print(f"测试集大小：{len(df)}")


print("加载模型...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

model = None
vllm_generator = None
if USE_VLLM:
    vllm_generator = VLLMTextGenerator(
        MODEL_PATH,
        tensor_parallel_size=VLLM_TENSOR_PARALLEL_SIZE,
        gpu_memory_utilization=VLLM_GPU_MEMORY_UTILIZATION,
        max_model_len=VLLM_MAX_MODEL_LEN,
    )
    print("vLLM 模型加载完成")
else:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=(
            torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float16 if torch.cuda.is_available() else torch.float32
        ),
        trust_remote_code=True,
        device_map="auto",
    )
    model.eval()
    print("Transformers 模型加载完成")

SYSTEM_MESSAGE = "You are a careful reasoning assistant."

cot_prompt = """Reason step by step in exactly 4 labeled sections:

Decomposition:
Solving:
Verification:
Summary:

Then give the final answer on a new line: Answer:"""

def build_prompt(question):
    messages = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": f"Question: {question}\n\n{cot_prompt}\nReasoning:"},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

def extract_answer(text):
    # 评估脚本保留宽松兜底：优先取最后一个 Answer 标记，否则取最后数字。
    return extract_final_answer(text, allow_last_number=True)


def extract_answers_from_texts(texts):
    answers = []
    for text in texts:
        if "Reasoning:" in text:
            text = text.split("Reasoning:")[-1].strip()
        ans = extract_answer(text)
        answers.append(ans if ans is not None else -1)
    return answers

def generate_answers_greedy(questions, batch_size=4):
    answers = []
    for i in tqdm(range(0, len(questions), batch_size), desc="Greedy generation"):
        batch_q = questions[i:i+batch_size]
        prompts = [build_prompt(q) for q in batch_q]
        if USE_VLLM:
            generated = vllm_generator.generate(
                prompts,
                num_generations=1,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=0.0,
                top_p=1.0,
            )
            answers.extend(extract_answers_from_texts([items[0] if items else "" for items in generated]))
            continue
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
            answers.extend(extract_answers_from_texts([text]))
    return answers

def generate_answers_sample(questions, num_samples=10, batch_size=4):

    all_answers = []
    for q in tqdm(questions, desc="Sampling"):
        q_answers = []
        prompts = [build_prompt(q)] * num_samples
        if USE_VLLM:
            generated = vllm_generator.generate(
                [build_prompt(q)],
                num_generations=num_samples,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=TEMPERATURE,
                top_p=TOP_P,
            )
            all_answers.append(extract_answers_from_texts(generated[0] if generated else []))
            continue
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

sample_pass = {}
for k in [1, 5, 10]:
    acc = pass_at_k(sampled_answers, correct_answers, k=min(k, NUM_SAMPLES))
    sample_pass[k] = acc
    print(f"pass@{k} = {acc:.4f}")

results = {
    "pass@1_greedy": acc_greedy,
    "pass@1": sample_pass[1],
    "pass@5": sample_pass[5],
    "pass@10": sample_pass[10],
}
print("\n结果已保存至:", OUTPUT_DIR)
with open(os.path.join(OUTPUT_DIR, "eval_results.txt"), "w") as f:
    for k, v in results.items():
        f.write(f"{k}: {v:.4f}\n")