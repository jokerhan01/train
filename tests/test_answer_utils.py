import unittest

from answer_utils import extract_final_answer


class AnswerUtilsTest(unittest.TestCase):
    def test_extracts_last_answer_marker(self):
        text = "First guess.\nAnswer: 12\nAfter checking, final result.\nAnswer: 18"

        self.assertEqual(extract_final_answer(text), 18)

    def test_extracts_negative_and_comma_separated_answer(self):
        self.assertEqual(extract_final_answer("Summary done.\nAnswer: -1,234"), -1234)

    def test_returns_none_when_answer_marker_missing(self):
        self.assertIsNone(extract_final_answer("The final number is 18."))


if __name__ == "__main__":
    unittest.main()
