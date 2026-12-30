"""Source review and LabelMe export regressions without a checkpoint or CUDA."""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_annotate import sam3_engine as engine
from video_annotate.correction import export_candidate, propose
from video_annotate.credibility import assess, Consensus, glare_limits, plan_checks
from video_annotate.types import YoloFrameResult
from test_video_annotate_semantics import detection, doctor, mask


def example(kind, region=None):
    if region is None:
        region = mask()
    return Consensus(
        dict(
            frame_index=1,
            label="bone",
            track_id=17,
            instance_id=0,
            confidence=0.92,
            issue=kind,
            corroborated=True,
            bidirectional_iou=0.96,
            anchors=[{"frame_index": 0}, {"frame_index": 2}],
        ),
        region.copy(),
        region.copy(),
        region.copy(),
    )


class ReviewTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)
        self.args = engine.parse_args([])
        self.args.height = self.args.width = 96
        self.image = np.zeros((96, 96, 3), np.uint8)
        self.docs = []
        self.predictions = []
        for i in range(3):
            label = "fat" if i == 1 else "bone"
            hit = dict(instance_fraction=0.9, core_fraction=0.98)
            row = dict(
                track_id=17,
                instance_id=i,
                frame_index=i,
                confidence=0.9,
                threshold=0.7,
                mapped_label="bone",
                doctor_cores={label: hit},
            )
            self.docs.append(
                {
                    "shapes": [doctor(label)],
                    "surgslot_input_evidence": {"manual_shapes": 1, "yolo": [row]},
                }
            )
            self.predictions.append(
                YoloFrameResult(i, "x.jpg", 96, 96, [detection(identity=i)])
            )
        self.tasks = engine.make_tasks(
            {"bone": [0, 2], "fat": [1]}, self.docs, self.args
        )

    def test_bracketing_reuses_real_gaps_and_honors_empty_side(self):
        before = copy.deepcopy(self.tasks)
        check = plan_checks(self.docs, self.predictions, self.tasks)[1][0]
        self.assertEqual(self.tasks, before)
        self.assertEqual(check.kind, "class_conflict")
        self.assertEqual([t[0] for t in check.sources], [0, 2])
        for index, task_id, stream in check.sources:
            file = engine.prediction_path(
                self.work, {"id": task_id}, index > 1, 1, stream
            )
            np.savez(file, probability=mask() * 255, presence=1.0)
        result = assess(check, self.image, self.work, self.args)
        self.assertTrue(result.report["corroborated"])
        np.savez(file, probability=mask() * 0, presence=0.0)
        result = assess(check, self.image, self.work, self.args)
        self.assertFalse(result.report["corroborated"])
        self.assertFalse(propose(self.docs[1], {"fat": mask()}, result))

    def test_no_manual_or_changed_track_cannot_confirm_label(self):
        for key, value in (
            ("track_id", 9),
            ("label_switch", True),
            ("mapped_label", "fat"),
        ):
            docs = copy.deepcopy(self.docs)
            docs[0]["surgslot_input_evidence"]["yolo"][0][key] = value
            self.assertFalse(plan_checks(docs, self.predictions, self.tasks))
        self.docs[1]["shapes"] = []
        self.assertFalse(plan_checks(self.docs, self.predictions, self.tasks))

    def test_extra_region_only_changes_alternative(self):
        left, right = mask(), mask(58)
        original = {"shapes": [doctor(), doctor(x=58)]}
        masks = {"bone": left | right}
        result = example("extra_region")
        changed = propose(original, masks, result)
        np.testing.assert_array_equal(changed["bone"], left)
        np.testing.assert_array_equal(masks["bone"], left | right)
        self.assertEqual(result.report["source_shape_index"], 1)
        original["shapes"][1]["flags"]["preserve"] = True
        self.assertFalse(propose(original, masks, example("extra_region")))

    def test_alternative_keeps_other_tissue_and_relative_image(self):
        original = {"shapes": [doctor("fat"), doctor("fat", x=58)]}
        before = copy.deepcopy(original)
        result = example("class_conflict")
        joint = mask() | mask(58)
        path = self.work / "sample.jpg"
        cv2.imwrite(str(path), self.image)
        output = self.work / "refined"
        export_candidate(
            original,
            original,
            {"fat": joint},
            result,
            output,
            path,
            self.image,
            {"bone": (0, 255, 255), "fat": (128, 0, 128)},
            0.35,
        )
        self.assertEqual(original, before)
        doc = json.loads((output / result.report["candidate"]).read_bytes())
        self.assertEqual((output / doc["imagePath"]).resolve(), path)
        self.assertIsNone(doc["imageData"])
        self.assertTrue(all(s["flags"]["needs_review"] for s in doc["shapes"]))
        maps = engine.class_masks(doc["shapes"], 96, 96)
        np.testing.assert_array_equal(maps["bone"], mask())
        np.testing.assert_array_equal(maps["fat"], mask(58))

    def test_no_single_candidate_when_multiple_manual_labels_cover_region(self):
        original = {"shapes": [doctor("fat"), doctor("dura")]}
        self.assertFalse(
            propose(
                original, {"dura": mask(), "fat": mask()}, example("class_conflict")
            )
        )

    def test_highlight_uses_both_directions_and_does_not_override_foreign_class(self):
        left, right = mask(), mask(24)
        self.image[right > 0] = 255
        result = example("incomplete_boundary", left | right)
        foreign = mask(42)
        original = {"shapes": [doctor(), doctor("fat", x=42)]}
        base = {"bone": left, "fat": foreign}
        limits = glare_limits([result], base, self.image)
        self.assertTrue(result.report["strong_reflection"])
        np.testing.assert_array_equal(limits[17], left | right)
        candidate = propose(original, base, result)
        self.assertGreater(candidate["bone"].sum(), left.sum())
        self.assertFalse((candidate["bone"] & foreign).any())
        result.report["corroborated"] = False
        self.assertFalse(glare_limits([result], base, self.image)[17].any())
        self.assertFalse(propose(original, base, result))

    def test_missing_class_rejects_occupied_pixels_and_preserves_layers(self):
        original = {"shapes": [doctor("disc", x=27)]}
        base = {"disc": mask(27)}
        result = example("missing_label")
        self.assertFalse((propose(original, base, result)["bone"] & base["disc"]).any())
        layered = {"shapes": [doctor("blood vessel")]}
        self.assertFalse(
            propose(layered, {"blood vessel": mask()}, example("class_conflict"))
        )

    def test_export_inherits_unrelated_review_flags(self):
        other = doctor("dura", x=58)
        other["flags"]["automatic"] = True
        doc = {
            "shapes": [doctor("fat"), other],
            "surgslot_input_evidence": {
                "manual_shapes": 2,
                "yolo": [
                    dict(
                        status="review", mapped_label="dura", track_id=2, instance_id=0
                    )
                ],
            },
        }
        frame = self.work / "sample.jpg"
        cv2.imwrite(str(frame), self.image)
        self.args.copy_images = False
        result = example("class_conflict")
        result.report["frame_index"] = 0
        visual = self.work / "visual"
        visual.mkdir()
        with patch.object(engine, "assess", return_value=result):
            engine.export_results(
                [frame],
                [doc],
                {"fat": [0], "dura": [0], "bone": []},
                [],
                self.work,
                self.work,
                visual,
                self.args,
                checks={0: [object()]},
                review_directory=self.work / "refined",
            )
        primary = json.loads(frame.with_suffix(".json").read_bytes())
        alt = self.work / "refined" / result.report["candidate"]
        candidate = json.loads(alt.read_bytes())
        untouched = next(s for s in primary["shapes"] if s["label"] == "dura")
        self.assertTrue(untouched["flags"]["needs_review"])
        self.assertIn(untouched, candidate["shapes"])

    def test_hole_splits_keep_exact_cut_edges(self):
        region = np.zeros((96, 140), np.uint8)
        region[3:91, 4:137] = 1
        region[83:85, 67:70] = 0
        region[3, 68:] = 0
        region[90, :67] = 0
        polygons, holes = engine.mask_shapes(region, "bone", 8, 2)
        self.assertTrue(holes)
        actual = engine.class_masks(polygons, *region.shape)["bone"]
        np.testing.assert_array_equal(actual, region)
        self.assertEqual(cv2.connectedComponents(actual)[0], 2)
