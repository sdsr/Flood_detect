"""Regression checks for manual-label brush saves (no model required)."""

import base64
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from tools.manual_label_server import LabelStore, assert_no_mask_holes


class BrushSaveTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.dataset = Path(self.temporary.name)
        (self.dataset / "images").mkdir()
        cv2.imwrite(str(self.dataset / "images" / "frame.png"), np.zeros((100, 100, 3), np.uint8))
        self.store = LabelStore(self.dataset)
        self.existing = [{"class_id": 0, "points": [[.1, .1], [.9, .1], [.9, .9], [.1, .9]]}]
        self.store.write_labels(0, self.existing)
        self.label_path = self.dataset / "labels" / "frame.txt"

    @staticmethod
    def png(mask):
        rgba = np.zeros((*mask.shape, 4), np.uint8)
        rgba[:, :, 2] = mask  # red means class 0 in the brush API
        rgba[:, :, 3] = mask
        ok, encoded = cv2.imencode(".png", rgba)
        assert ok
        return "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")

    def test_enclosed_erase_rejects_before_overwriting_saved_labels(self):
        mask = np.zeros((100, 100), np.uint8)
        mask[10:90, 10:90] = 255
        mask[40:60, 40:60] = 0
        original = self.label_path.read_bytes()
        with self.assertRaisesRegex(ValueError, "enclosed hole"):
            self.store.write_labels(0, [], self.png(mask))
        self.assertEqual(self.label_path.read_bytes(), original)

    def test_single_pixel_hole_is_not_closed_before_validation(self):
        mask = np.zeros((100, 100), np.uint8)
        mask[10:90, 10:90] = 255
        mask[50, 50] = 0
        with self.assertRaisesRegex(ValueError, "Nothing was saved"):
            self.store.write_labels(0, [], self.png(mask))

    def test_erase_to_outer_edge_can_be_saved(self):
        mask = np.zeros((100, 100), np.uint8)
        mask[10:90, 10:90] = 255
        mask[40:60, 40:90] = 0
        result = self.store.write_labels(0, self.existing, self.png(mask))
        restored = np.zeros_like(mask)
        for label in result["labels"]:
            points = np.rint(np.array(label["points"]) * [100, 100]).astype(np.int32)
            cv2.fillPoly(restored, [points], 255)
        self.assertEqual(restored[50, 50], 0)
        self.assertEqual(restored[20, 20], 255)

    def test_empty_brush_mask_saves_empty_labels(self):
        result = self.store.write_labels(0, self.existing, self.png(np.zeros((100, 100), np.uint8)))
        self.assertEqual(result["labels"], [])
        self.assertEqual(self.label_path.read_text(), "")

    def test_narrow_erase_to_edge_is_not_closed_or_simplified_on_save(self):
        mask = np.zeros((100, 100), np.uint8)
        mask[10:90, 10:90] = 255
        mask[40:60, 40:60] = 0
        mask[49:51, 60:90] = 0
        result = self.store.write_labels(0, [], self.png(mask))
        restored = np.zeros_like(mask)
        for label in result["labels"]:
            points = np.rint(np.array(label["points"]) * [100, 100]).astype(np.int32)
            cv2.fillPoly(restored, [points], 255)
        np.testing.assert_array_equal(restored, mask)

    def test_thin_brush_region_is_rejected_without_overwriting_labels(self):
        mask = np.zeros((100, 100), np.uint8)
        mask[50, 20:80] = 255
        original = self.label_path.read_bytes()
        with self.assertRaisesRegex(ValueError, "too thin"):
            self.store.write_labels(0, [], self.png(mask))
        self.assertEqual(self.label_path.read_bytes(), original)

    def test_disconnected_regions_are_not_mistaken_for_holes(self):
        mask = np.zeros((100, 100), np.uint8)
        mask[5:40, 5:40] = 255
        mask[55:90, 55:90] = 255
        assert_no_mask_holes(mask)
        result = self.store.write_labels(0, [], self.png(mask))
        self.assertEqual(len(result["labels"]), 2)


if __name__ == "__main__":
    unittest.main()
