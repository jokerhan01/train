from pathlib import Path
import unittest


class RuntimeBackendsTest(unittest.TestCase):
    def test_generation_scripts_have_vllm_and_transformers_paths(self):
        for path in ("DPO_DATA.py", "train/stage_1_test.py"):
            source = Path(path).read_text(encoding="utf-8")

            self.assertIn("USE_VLLM", source, path)
            self.assertIn("VLLMTextGenerator", source, path)
            self.assertIn("AutoModelForCausalLM", source, path)

    def test_stage1_and_stage2_have_optional_deepspeed_paths(self):
        for path in ("train/stage_1.py", "train/stage_2.py"):
            source = Path(path).read_text(encoding="utf-8")

            self.assertIn("USE_DEEPSPEED", source, path)
            self.assertIn("deepspeed=", source, path)


if __name__ == "__main__":
    unittest.main()
