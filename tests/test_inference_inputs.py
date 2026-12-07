"""Input failures that could silently attach a prediction to the wrong well."""

import unittest

import numpy as np

from cts_plate_ml.inference import predict_selected_wells


class InferenceInputTests(unittest.TestCase):
    def test_empty_and_duplicate_selection_rejected_before_model_load(self):
        image = np.zeros((20, 10, 3), dtype=np.uint8)
        for selected in ([], [1, 1], [37]):
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                predict_selected_wells(image, [], selected, "water", ".")

    def test_invalid_matrix_rejected(self):
        with self.assertRaises(ValueError):
            predict_selected_wells(np.zeros((20, 10, 3)), [], [1], "unknown", ".")


if __name__ == "__main__":
    unittest.main()
