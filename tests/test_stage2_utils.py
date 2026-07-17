import unittest

from train.stage_2_utils import align_token_weights_to_shift_labels


class Stage2UtilsTest(unittest.TestCase):
    def test_token_weights_align_with_shifted_labels(self):
        weights = [[0.0, 0.2, 0.7, 1.0]]

        self.assertEqual(
            align_token_weights_to_shift_labels(weights),
            [[0.2, 0.7, 1.0]],
        )


if __name__ == "__main__":
    unittest.main()
