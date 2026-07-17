import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1,2,3")

import json
import random
import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

from answer_utils import extract_final_answer
from vllm_utils import VLLMTextGenerator, is_vllm_enabled


INPUT_CSV = "/public2/RenJinke/hanshankui/qwen_cot_alpha_output/lpd_token_weights_merged.csv"
MODEL_PATH = "/public2/RenJinke/hanshankui/stage2_output"
OUTPUT_PARQUET = "/public2/RenJinke/hanshankui/hsk_data/dpo_dataset_stage2.parquet"

NUM_GENERATIONS_PER_QUESTION = 5
BATCH_SIZE = 4
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.7
TOP_P = 0.9
DO_SAMPLE = True
USE_VLLM = is_vllm_enabled()
VLLM_TENSOR_PARALLEL_SIZE = int(os.environ.get("VLLM_TENSOR_PARALLEL_SIZE", "0")) or None
VLLM_GPU_MEMORY_UTILIZATION = float(os.environ.get("VLLM_GPU_MEMORY_UTILIZATION", "0.9"))
VLLM_MAX_MODEL_LEN = int(os.environ.get("VLLM_MAX_MODEL_LEN", "0")) or None

# 每个 question 最多保留的 (chosen, rejected) 对数
MAX_PAIRS_PER_QUESTION = 4
# rejected 文本最少字符数，过滤极短的废话
MIN_REJECTED_CHARS = 50
# 每多少个 batch 做一次增量落盘
FLUSH_EVERY_N_BATCHES = 50

# 与 stage_2.py一致的 chat template 内容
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


def build_prompt_with_chat_template(question: str, tokenizer) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": build_user_content(question)},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def build_verl_prompt_content(question: str) -> str:
    """Prompt content stored in DPO parquet; verl will apply the chat template."""
    return SYSTEM_MESSAGE + "\n\n" + build_user_content(question)


def extract_answer(text: str):
    """严格提取最后一行标记的 'Answer: <number>'；找不到返回 None。"""
    return extract_final_answer(text)


def is_answer_correct(generated_text: str, correct_answer) -> bool:
    pred = extract_answer(generated_text)
    if pred is None:
        return False
    try:
        return pred == int(correct_answer)
    except (ValueError, TypeError):
        return False


def generate_responses_batch_transformers(model, tokenizer, prompts, num_generations=1):
    """对每个 prompt 生成 num_generations 个回答；返回 List[List[str]]。"""
    expanded_prompts = []
    for p in prompts:
        expanded_prompts.extend([p] * num_generations)

    inputs = tokenizer(
        expanded_prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=1024,
    ).to(model.device)

    generate_kwargs = {
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": DO_SAMPLE,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }

    with torch.no_grad():
        outputs = model.generate(**inputs, **generate_kwargs)

    input_lengths = inputs.input_ids.shape[1]
    generated_texts = []
    for out in outputs:
        gen_ids = out[input_lengths:]
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        generated_texts.append(gen_text)

    result = [
        generated_texts[i * num_generations : (i + 1) * num_generations]
        for i in range(len(prompts))
    ]
    return result


def generate_responses_batch(generator, model, tokenizer, prompts, num_generations=1):
    if generator is not None:
        temperature = TEMPERATURE if DO_SAMPLE else 0.0
        top_p = TOP_P if DO_SAMPLE else 1.0
        return generator.generate(
            prompts,
            num_generations=num_generations,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=temperature,
            top_p=top_p,
        )
    return generate_responses_batch_transformers(model, tokenizer, prompts, num_generations)


def flush_to_parquet(pairs, out_path):
    if not pairs:
        return
    pd.DataFrame(pairs).to_parquet(out_path, index=False)


def main():
    print("加载 tokenizer 和模型...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    eos = tokenizer.eos_token
    if eos is None:
        raise ValueError("tokenizer.eos_token is None")

    model = None
    generator = None
    if USE_VLLM:
        generator = VLLMTextGenerator(
            MODEL_PATH,
            tensor_parallel_size=VLLM_TENSOR_PARALLEL_SIZE,
            gpu_memory_utilization=VLLM_GPU_MEMORY_UTILIZATION,
            max_model_len=VLLM_MAX_MODEL_LEN,
        )
        print("vLLM 模型加载完成")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map="auto",
            max_memory={i: "40GB" for i in range(4)},
            use_cache=True,
        )
        model.eval()
        print("Transformers 模型加载完成")

    print("读取原始 CSV...")
    df = pd.read_csv(INPUT_CSV)
    print(f"总样本数: {len(df)}")

    required_cols = ['question', 'cot', 'correct_answer']
    for col in required_cols:
        if col not in df.columns:
            raise KeyError(f"CSV 缺少必要列: {col}")

    # ===== 预处理：构造 teacher chosen 文本，并跳过脏数据 =====
    valid_rows = []
    skipped_nan = 0
    skipped_teacher_wrong = 0
    for _, row in df.iterrows():
        cot = row['cot']
        ans = row['correct_answer']
        if pd.isna(cot) or pd.isna(ans):
            skipped_nan += 1
            continue
        cot = str(cot).strip()
        if not cot:
            skipped_nan += 1
            continue

        # 与 stage_2 训练时的 response 格式完全一致： cot + "\nAnswer: ans" + eos
        chosen_text = cot + "\nAnswer: " + str(ans) + eos

        # 校验教师 CoT 自身能推出正确答案（防脏数据）
        if not is_answer_correct(chosen_text, ans):
            skipped_teacher_wrong += 1
            continue

        valid_rows.append({
            "question": row['question'],
            "correct_answer": ans,
            "chosen_text": chosen_text,
            "train_prompt": build_verl_prompt_content(row['question']),
        })

    print(f"有效样本数: {len(valid_rows)} (跳过 NaN/空 {skipped_nan}, 跳过教师 CoT 答错 {skipped_teacher_wrong})")

    print("构建 prompts...")
    prompts = [build_prompt_with_chat_template(r['question'], tokenizer) for r in valid_rows]

    all_dpo_pairs = []
    stat_all_correct = 0
    stat_all_wrong = 0
    stat_mixed = 0

    for batch_idx, batch_start in enumerate(
        tqdm(range(0, len(prompts), BATCH_SIZE), desc="生成 DPO 样本")
    ):
        batch_end = min(batch_start + BATCH_SIZE, len(prompts))
        batch_prompts = prompts[batch_start:batch_end]
        batch_rows = valid_rows[batch_start:batch_end]

        generated_batch = generate_responses_batch(
            generator, model, tokenizer, batch_prompts, NUM_GENERATIONS_PER_QUESTION
        )

        for _generation_prompt, row, gen_list in zip(batch_prompts, batch_rows, generated_batch):
            correct_ans = row['correct_answer']
            teacher_chosen = row['chosen_text']

            # 按正确性分桶（同时做基本质量过滤）
            correct_gens, wrong_gens = [], []
            for gen_text in gen_list:
                if not gen_text:
                    continue
                gen_clean = gen_text.strip()
                if len(gen_clean) < MIN_REJECTED_CHARS:
                    continue
                # response 与训练格式对齐：补一个 eos（如果没有）
                if not gen_clean.endswith(eos):
                    gen_with_eos = gen_clean + eos
                else:
                    gen_with_eos = gen_clean

                if is_answer_correct(gen_text, correct_ans):
                    correct_gens.append(gen_with_eos)
                else:
                    wrong_gens.append(gen_with_eos)

            if not wrong_gens:
                # 全对：没有 rejected，跳过
                if correct_gens:
                    stat_all_correct += 1
                continue

            # 选 chosen：优先 on-policy（模型自己生成的正确回答），否则回退教师 CoT
            if correct_gens:
                stat_mixed += 1
                chosen_pool = correct_gens
            else:
                stat_all_wrong += 1
                chosen_pool = [teacher_chosen]

            # 每个 question 最多保留 MAX_PAIRS_PER_QUESTION 对
            random.shuffle(wrong_gens)
            wrong_gens = wrong_gens[:MAX_PAIRS_PER_QUESTION]

            for r in wrong_gens:
                c = random.choice(chosen_pool)
                if c == r:
                    continue
                all_dpo_pairs.append({
                    "prompt": row["train_prompt"],
                    "chosen": c,
                    "rejected": r,
                })

        if not USE_VLLM:
            torch.cuda.empty_cache()

        # 增量保存，防止中途崩溃丢数据
        if (batch_idx + 1) % FLUSH_EVERY_N_BATCHES == 0:
            tmp_path = OUTPUT_PARQUET.replace(".parquet", f".tmp.parquet")
            flush_to_parquet(all_dpo_pairs, tmp_path)
            print(f"[增量保存] 当前累计 {len(all_dpo_pairs)} 对 -> {tmp_path}")

    print(
        f"采样统计：全对跳过 {stat_all_correct}，全错(回退教师) {stat_all_wrong}，"
        f"混合(on-policy) {stat_mixed}"
    )
    print(f"原始生成 DPO 对数量: {len(all_dpo_pairs)}")

    # 去重（基于 prompt + rejected 组合）
    unique_pairs = {}
    for pair in all_dpo_pairs:
        key = (pair["prompt"], pair["rejected"])
        if key not in unique_pairs:
            unique_pairs[key] = pair
    df_out = pd.DataFrame(list(unique_pairs.values()))
    print(f"去重后 DPO 对数量: {len(df_out)}")

    os.makedirs(os.path.dirname(OUTPUT_PARQUET), exist_ok=True)
    df_out.to_parquet(OUTPUT_PARQUET, index=False)
    print(f"DPO 数据集已保存至: {OUTPUT_PARQUET}")

    preview_csv = OUTPUT_PARQUET.replace(".parquet", "_preview.csv")
    df_out.head(100).to_csv(preview_csv, index=False)
    print(f"前 100 条预览保存至: {preview_csv}")

    meta = {
        "model_path": MODEL_PATH,
        "input_csv": INPUT_CSV,
        "num_generations_per_question": NUM_GENERATIONS_PER_QUESTION,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_new_tokens": MAX_NEW_TOKENS,
        "max_pairs_per_question": MAX_PAIRS_PER_QUESTION,
        "min_rejected_chars": MIN_REJECTED_CHARS,
        "system_message": SYSTEM_MESSAGE,
        "prompt_format": "raw instruction content for verl chat-template processing",
        "stats": {
            "valid_rows": len(valid_rows),
            "skipped_nan_or_empty": skipped_nan,
            "skipped_teacher_wrong": skipped_teacher_wrong,
            "all_correct_skipped": stat_all_correct,
            "all_wrong_fallback_teacher": stat_all_wrong,
            "mixed_on_policy": stat_mixed,
            "final_pairs": len(df_out),
        },
    }
    meta_path = OUTPUT_PARQUET.replace(".parquet", "_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"元信息已保存至: {meta_path}")


if __name__ == "__main__":
    random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    main()
