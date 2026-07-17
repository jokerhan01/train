import unittest

from vllm_utils import is_vllm_enabled, normalize_vllm_outputs


class FakeCompletion:
    def __init__(self, text):
        self.text = text


class FakeRequestOutput:
    def __init__(self, texts):
        self.outputs = [FakeCompletion(text) for text in texts]


class VllmUtilsTest(unittest.TestCase):
    def test_normalizes_outputs_by_prompt(self):
        outputs = [
            FakeRequestOutput(["a1", "a2"]),
            FakeRequestOutput(["b1", "b2"]),
        ]

        self.assertEqual(normalize_vllm_outputs(outputs), [["a1", "a2"], ["b1", "b2"]])

    def test_is_vllm_enabled_accepts_truthy_values(self):
        self.assertTrue(is_vllm_enabled({"USE_VLLM": "1"}))
        self.assertTrue(is_vllm_enabled({"USE_VLLM": "true"}))
        self.assertFalse(is_vllm_enabled({"USE_VLLM": "0"}))
        self.assertFalse(is_vllm_enabled({}))


if __name__ == "__main__":
    unittest.main()
