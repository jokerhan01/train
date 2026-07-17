import unittest

from train.stage_1_utils import (
    build_stage1_steps_from_gsm8k,
    build_stage1_target,
    extract_gsm8k_final_answer,
    tokenize_prompt_target,
)


class DummyTokenizer:
    pad_token_id = 0

    def __call__(self, text, truncation, max_length, padding, return_attention_mask):
        ids = [ord(char) for char in text]
        ids = ids[:max_length]
        return {
            "input_ids": ids,
            "attention_mask": [1] * len(ids),
        }


class Stage1UtilsTest(unittest.TestCase):
    def test_extracts_gsm8k_final_answer(self):
        self.assertEqual(
            extract_gsm8k_final_answer("Janet sells 9 eggs.\n#### 18"),
            18,
        )
        self.assertEqual(extract_gsm8k_final_answer("Profit.\n#### -1,234"), -1234)

    def test_builds_stage1_target_from_gsm8k(self):
        steps = build_stage1_steps_from_gsm8k(
            "How much money?",
            "There are 16 - 3 - 4 = 9 eggs. 9 * 2 = 18.\n#### 18",
        )

        target = build_stage1_target(steps, 18, eos_token="<eos>")

        self.assertIn("[Step 2] There are 16 - 3 - 4 = 9 eggs.", target)
        self.assertTrue(target.endswith("Answer: 18<eos>"))

    def test_masks_prompt_labels_and_trains_only_target(self):
        tokenized = tokenize_prompt_target(
            {"prompt": "abc", "target": "XY"},
            DummyTokenizer(),
            max_length=10,
        )

        self.assertEqual(tokenized["input_ids"], [97, 98, 99, 88, 89])
        self.assertEqual(tokenized["labels"], [-100, -100, -100, 88, 89])
        self.assertEqual(tokenized["prompt"], "abc")


if __name__ == "__main__":
    unittest.main()
