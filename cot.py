import os
import torch
import pandas as pd
import numpy as np
import re
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_from_disk

os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,6,7"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

MODEL_NAME = "/public2/RenJinke/Qwen2.5-72B-Instruct"
OUTPUT_DIR = "/public2/RenJinke/hanshankui/qwen_cot_alpha_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MAX_LENGTH = 2048
GEN_BATCH_SIZE = 64
INTERVENTION_BATCH_SIZE = 32

print("加载数据集...")
dataset = load_from_disk("/public2/RenJinke/gsm8k_data")["test"].select(range(100))
df = pd.DataFrame(dataset)
df['correct_answer'] = df['answer'].apply(lambda x: int(re.findall(r'\d+', x)[-1]))
df = df[['question', 'correct_answer']].reset_index(drop=True)
print(f"共 {len(df)} 个问题")

print("加载模型...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer.padding_side = "left"
mask_token_id = tokenizer.pad_token_id

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
    device_map="auto",
    max_memory={i: "40GB" for i in range(4)},
    low_cpu_mem_usage=True,
)
model.eval()
print("模型加载完成")

SYSTEM_MESSAGE = "You are a careful reasoning assistant."

cot_prompt = """Follow these 4 rules and format your reasoning in exactly 4 labeled steps:
1. Decomposition: break down the problem into sub-problems.
2. Solving: solve step by step, showing intermediate conclusions.
3. Verification: verify each step's rationality.
4. Summary: form a complete logical chain and state the final answer.

IMPORTANT: 
- DO NOT include the original question.
- DO NOT repeat the problem.
- After the Summary, output the final answer on a new line as: Answer: <number>.
- The answer must be a single number.

Reasoning:"""


def build_prompt(question, tokenizer):
    messages = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": f"Question: {question}\n\n{cot_prompt}"},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


print("生成 CoT...")
all_prompts = [build_prompt(q, tokenizer) for q in df['question'].tolist()]
all_cots = [None] * len(df)

for i in tqdm(range(0, len(all_prompts), GEN_BATCH_SIZE), desc="Generating CoTs"):
    batch_prompts = all_prompts[i:i + GEN_BATCH_SIZE]
    inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(
        model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    for j, output in enumerate(outputs):
        full_text = tokenizer.decode(output, skip_special_tokens=True)
        if "Reasoning:" in full_text:
            raw_cot = full_text.split("Reasoning:")[-1].strip()
        else:
            raw_cot = full_text.strip()
        all_cots[i + j] = raw_cot

df['raw_cot'] = all_cots
df.to_csv(os.path.join(OUTPUT_DIR, "raw_cots.csv"), index=False)


def batch_compute_answer_logprob(prompt_ids, cot_ids, answer_ids, intervene_indices=None):
    batch_size = len(intervene_indices)
    batch_input_ids = []
    for idx in intervene_indices:
        if idx is None:
            intervened_cot_ids = cot_ids
        else:
            intervened_cot_ids = cot_ids[:idx] + [mask_token_id] + cot_ids[idx + 1:]
        full_ids = prompt_ids + intervened_cot_ids + answer_ids
        batch_input_ids.append(full_ids)

    max_len = max(len(ids) for ids in batch_input_ids)
    padded_input_ids = []
    attention_masks = []
    for ids in batch_input_ids:
        pad_len = max_len - len(ids)
        padded_ids = ids + [tokenizer.pad_token_id] * pad_len
        padded_input_ids.append(padded_ids)
        attention_masks.append([1] * len(ids) + [0] * pad_len)

    input_ids = torch.tensor(padded_input_ids, device=model.device)
    attention_mask = torch.tensor(attention_masks, device=model.device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits  # (batch, max_len, vocab)
    ans_start = len(prompt_ids) + len(cot_ids)
    ans_end = ans_start + len(answer_ids)

    logprobs = []
    for b in range(batch_size):
        shift_logits = logits[b, ans_start - 1:ans_end - 1, :]
        shift_labels = torch.tensor(answer_ids, device=model.device)
        loss_fct = torch.nn.CrossEntropyLoss(reduction='sum')
        nll = loss_fct(shift_logits, shift_labels)
        logprobs.append(-nll.item())
    return logprobs


results = []
for idx, row in tqdm(df.iterrows(), total=len(df), desc="Computing LPD weights"):
    question = row['question']
    correct_answer = row['correct_answer']
    raw_cot = row['raw_cot']
    if not raw_cot or len(raw_cot) < 30:
        print(f"样本 {idx} CoT 无效，跳过")
        results.append({
            "question": question,
            "correct_answer": correct_answer,
            "cot": "",
            "token_weights": []
        })
        continue

    cot = raw_cot
    prompt = build_prompt(question, tokenizer)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)['input_ids']
    answer_text = f"\nAnswer: {correct_answer}"
    answer_ids = tokenizer(answer_text, add_special_tokens=False)['input_ids']
    cot_ids = tokenizer(cot, add_special_tokens=False)['input_ids']
    L = len(cot_ids)

    intervene_indices = [None] + list(range(L))
    all_logprobs = []
    for start in range(0, len(intervene_indices), INTERVENTION_BATCH_SIZE):
        end = min(start + INTERVENTION_BATCH_SIZE, len(intervene_indices))
        batch_indices = intervene_indices[start:end]
        batch_logprobs = batch_compute_answer_logprob(prompt_ids, cot_ids, answer_ids, batch_indices)
        all_logprobs.extend(batch_logprobs)

    P0 = all_logprobs[0]
    scores = [P0 - pi for pi in all_logprobs[1:]]
    scores = np.array(scores)
    if scores.max() > scores.min():
        token_weights = (scores - scores.min()) / (scores.max() - scores.min())
    else:
        token_weights = np.zeros_like(scores)
    token_weights = token_weights.tolist()

    results.append({
        "question": question,
        "correct_answer": correct_answer,
        "cot": cot,
        "token_weights": token_weights,
    })
    torch.cuda.empty_cache()

df_out = pd.DataFrame(results)
output_csv = os.path.join(OUTPUT_DIR, "lpd_token_weights.csv")
df_out.to_csv(output_csv, index=False)
print(f"结果已保存至 {output_csv}")