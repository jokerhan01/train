from pathlib import Path
import unittest


class PromptTemplateUsageTest(unittest.TestCase):
    def test_generation_scripts_use_chat_template_for_prompts(self):
        for path in ("cot.py", "train/stage_1_test.py"):
            source = Path(path).read_text(encoding="utf-8")

            self.assertIn("apply_chat_template", source, path)


if __name__ == "__main__":
    unittest.main()
