"""The click target must retain physical well identity despite YOLO output order."""

import random
import unittest

from cts_plate_ml.well_geometry import number_fluorescent_wells


class WellGeometryTests(unittest.TestCase):
    def setUp(self):
        self.detections = []
        for row in range(6):
            for col in range(6):
                x, y = 100 + col * 40, 80 + row * 40
                self.detections.append({"detector_id": f"r{row}c{col}",
                                        "bbox": [x - 10, y - 10, x + 10, y + 10]})

    def test_rightmost_column_is_numbered_top_to_bottom_then_left(self):
        random.Random(42).shuffle(self.detections)
        result = number_fluorescent_wells(self.detections)
        self.assertEqual([item["well_order"] for item in result], list(range(1, 37)))
        self.assertEqual(result[0]["detector_id"], "r0c5")
        self.assertEqual(result[5]["detector_id"], "r5c5")
        self.assertEqual(result[6]["detector_id"], "r0c4")
        self.assertEqual(result[-1]["detector_id"], "r5c0")

    def test_missing_well_is_rejected_instead_of_shifting_labels(self):
        with self.assertRaisesRegex(ValueError, "Expected 36"):
            number_fluorescent_wells(self.detections[:-1])

    def test_duplicate_row_is_rejected(self):
        bad = self.detections[:-1] + [dict(self.detections[0])]
        with self.assertRaises(ValueError):
            number_fluorescent_wells(bad)


if __name__ == "__main__":
    unittest.main()
