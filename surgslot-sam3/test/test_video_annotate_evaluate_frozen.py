"""Regression tests for isolated, offline scoring."""

import base64
import json
import tempfile
import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_annotate.evaluate_frozen import (
    collapse,
    detector_masks,
    digest,
    evaluate,
    index_manual,
    mask_counts,
    scores,
)
from video_annotate.production.detect import encode


class FrozenAssessment(unittest.TestCase):
    def test_empty_and_missed_predictions(self):
        self.assertEqual(scores(0, 0, 0), (None, None))
        self.assertEqual(scores(4, 0, 0), (0.0, 0.0))
        self.assertEqual(scores(2, 3, 1), (0.4, 0.25))

    def test_union_and_threshold(self):
        left = np.array([[1, 1, 0], [0, 0, 0]], np.uint8)
        right = np.array([[0, 1, 1], [1, 0, 1]], np.uint8)
        instances = [
            dict(
                mapped_label=label,
                confidence=s,
                area=int(m.sum()),
                mask_zlib_packbits=encode(m),
            )
            for label, s, m in (
                ("fat", 0.5, left),
                ("fat", 0.4, right),
                (None, 0.9, right),
            )
        ]
        a, b = (detector_masks(instances, 2, 3, t)["fat"] for t in (0.25, 0.5))
        self.assertEqual(mask_counts(a, b), (5, 2, 2))

    def test_one_sided_annotations(self):
        data = [
            dict(gt=4, pred=4, tp=4, dice=1, iou=1),
            dict(gt=2, pred=0, tp=0, dice=0, iou=0),
            dict(gt=0, pred=8, tp=0, dice=None, iou=None),
        ]
        result = collapse([dict(**x, flow_union=0, flow_common=0) for x in data])
        self.assertEqual(result["dice"], 0.5)
        self.assertEqual(result["misses"], 1)
        self.assertEqual(result["pred_unmarked"], 1)
        self.assertAlmostEqual(result["all_pixel_dice"], 8 / 18)
        self.assertAlmostEqual(result["positive_pixel_dice"], 8 / 10)

    def test_reject_generated_annotations_and_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            p = folder / "1.json"
            doc = dict(shapes=[], imageData=base64.b64encode(b"frame").decode())
            p.write_text(json.dumps(doc))
            self.assertIn(digest(b"frame"), index_manual(folder))
            for extra in ({"surgslot": {}}, {"flags": {"machine_generated": True}}, {}):
                (folder / "2.json").write_text(json.dumps({**doc, **extra}))
                with self.assertRaises(ValueError):
                    index_manual(folder)

    def test_reject_manual_or_unfinished_predictions_before_gt_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for status, n in (("complete", 1), ("failed", 0)):
                (root / "run_report.json").write_text(
                    json.dumps(dict(status=status, manual_json_count=n))
                )
                with self.assertRaises(ValueError):
                    evaluate(root, root / "does_not_exist", root / "out")
                self.assertFalse((root / "out").exists())
