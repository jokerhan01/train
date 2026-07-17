import re


FINAL_ANSWER_PATTERN = re.compile(r"####\s*([-+]?\d[\d,]*)")


def extract_gsm8k_final_answer(answer_text):
    """Return the integer after GSM8K's final-answer marker."""
    if not answer_text:
        return None
    matches = FINAL_ANSWER_PATTERN.findall(answer_text)
    if not matches:
        return None
    return int(matches[-1].replace(",", ""))


def extract_gsm8k_solution(answer_text):
    """Return the worked solution before GSM8K's final-answer marker."""
    if not answer_text:
        return ""
    return answer_text.split("####", 1)[0].strip()


def build_stage1_steps_from_gsm8k(question, answer_text):
    final_answer = extract_gsm8k_final_answer(answer_text)
    solution = extract_gsm8k_solution(answer_text)
    if final_answer is None or not solution:
        return None

    return [
        f"Identify the quantities and relationships needed to answer: {question}",
        solution,
        "Check that the arithmetic follows the stated relationships and units.",
        f"The final answer is {final_answer}.",
    ]


def build_stage1_target(steps, final_answer, eos_token=""):
    target = "\n".join([f"[Step {i + 1}] {step}" for i, step in enumerate(steps)])
    target += f"\nAnswer: {final_answer}"
    if eos_token:
        target += eos_token
    return target


def tokenize_prompt_target(example, tokenizer, max_length=2048):
    """Tokenize prompt + target while masking prompt labels from loss."""
    prompt = example["prompt"]
    target = example["target"]
    text = prompt + target

    tokenized = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        padding=False,
        return_attention_mask=True,
    )
    prompt_ids = tokenizer(
        prompt,
        truncation=True,
        max_length=max_length,
        padding=False,
        return_attention_mask=False,
    )["input_ids"]

    prompt_len = min(len(prompt_ids), len(tokenized["input_ids"]))
    labels = tokenized["input_ids"].copy()
    labels[:prompt_len] = [-100] * prompt_len

    tokenized["labels"] = labels
    tokenized["prompt"] = prompt
    return tokenized
