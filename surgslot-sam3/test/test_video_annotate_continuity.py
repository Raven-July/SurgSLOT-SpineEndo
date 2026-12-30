"""CPU contracts for localized manual label changes and detector ambiguity."""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_annotate import sam3_engine as engine
from video_annotate.continuity import (
    find_transitions,
    isolate_transitions,
    plan_transitions,
    resolve_transitions,
)
from video_annotate.lifecycle import hold_competitors, mark_competitors
from video_annotate.instance_gap import _supported_part, plan_gaps, resolve_gap
from video_annotate.tracking import Detection
from video_annotate.track_fusion import Sample, _guard_growth
from video_annotate.types import YoloFrameResult
from test_video_annotate_semantics import doctor, mask, detection


class ContinuityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.args = engine.parse_args([])
        self.args.height = self.args.width = 96
        self.docs = [
            {
                "shapes": [
                    doctor("bone", 58),
                    doctor("fat", 58, 60),
                    doctor("bone" if i == 2 else "fat"),
                ]
            }
            for i in range(5)
        ]
        self.preds = [YoloFrameResult(i, "x.jpg", 96, 96, []) for i in range(5)]

    def plans(self):
        rows = find_transitions(self.docs, self.preds, (96, 96), set())
        held = {}
        isolate_transitions(rows, self.docs, held)
        tasks = engine.make_tasks(
            {"bone": list(range(5)), "fat": list(range(5))},
            self.docs,
            self.args,
            held=held,
        )
        return plan_transitions(rows, tasks, held), held

    def resolve(self, mode="auto", empty=False):
        plans, held = self.plans()
        item, paths = plans[2][0]
        self.assertEqual((item.source, item.target), ("bone", "fat"))
        for i, key, stream in paths:
            path = engine.prediction_path(self.work, {"id": key}, i > 2, 2, stream)
            np.savez(
                path, probability=mask() * (0 if empty and i > 2 else 255), presence=1.0
            )
        doc = copy.deepcopy(self.docs[2])
        doc.update(surgslot={}, imageData=None)
        masks = engine.class_masks(doc["shapes"], 96, 96)
        records = resolve_transitions(
            plans[2],
            self.docs[2],
            doc,
            masks,
            self.work,
            self.args,
            held,
            mode,
            self.work / "refined",
            self.work / "x.jpg",
        )
        return records[0], doc

    def test_separate_same_class_sibling_and_pixel_exact_rollback(self):
        record, doc = self.resolve()
        self.assertEqual(record["tier"], "accepted")
        self.assertEqual([s["label"] for s in doc["shapes"]], ["bone", "fat", "fat"])
        self.assertTrue(doc["shapes"][2]["flags"]["needs_review"])
        path = self.work / "refined" / record["fallback"]
        baseline = json.loads(path.read_text())
        self.assertEqual(baseline["shapes"], self.docs[2]["shapes"])
        self.assertEqual(
            (path.parent / baseline["imagePath"]).resolve(), self.work / "x.jpg"
        )
        for a, b in zip(doc["shapes"], baseline["shapes"]):
            self.assertEqual(a["points"], b["points"])

    def test_conservative_candidate_preserves_source(self):
        record, doc = self.resolve("conservative")
        self.assertEqual(record["tier"], "review")
        self.assertEqual(doc["shapes"], self.docs[2]["shapes"])
        self.assertTrue((self.work / "refined" / record["candidate"]).exists())

    def test_empty_side_does_not_relabel(self):
        record, doc = self.resolve(empty=True)
        self.assertEqual(record["tier"], "insufficient")
        self.assertEqual(doc["shapes"], self.docs[2]["shapes"])

    def test_protection_missing_neighbor_and_detector_veto(self):
        self.docs[2]["shapes"][2]["flags"]["preserve"] = True
        self.assertFalse(self.plans()[0])
        self.docs[2]["shapes"][2]["flags"].clear()
        self.preds[2].instances = [detection()]
        self.assertFalse(self.plans()[0])
        self.preds[2].instances.clear()
        self.docs[3]["shapes"] = []
        self.assertFalse(self.plans()[0])

    def test_multiple_changes_keep_the_unaffected_sibling(self):
        for i, doc in enumerate(self.docs):
            doc["shapes"].append(doctor("bone" if i == 2 else "fat", 10, 58))
        plans, held = self.plans()
        self.assertEqual(held[2, "bone"]["shape_indices"], [2, 3])
        self.assertEqual(len(plans[2]), 2)
        for j, key, stream in plans[2][0][1]:
            path = engine.prediction_path(self.work, {"id": key}, j > 2, 2, stream)
            np.savez(
                path,
                probability=(mask() | np.roll(mask(), 48, axis=0)) * 255,
                presence=1.0,
            )
        doc = copy.deepcopy(self.docs[2])
        doc.update(surgslot={}, imageData=None)
        records = resolve_transitions(
            plans[2],
            self.docs[2],
            doc,
            engine.class_masks(doc["shapes"], 96, 96),
            self.work,
            self.args,
            held,
            "auto",
            self.work / "refined",
            self.work / "x.jpg",
        )
        self.assertEqual([r["tier"] for r in records], ["accepted", "accepted"])
        self.assertEqual(doc["shapes"][0], self.docs[2]["shapes"][0])
        self.assertEqual(records[0]["fallback"], records[1]["fallback"])
        for record in records:
            alt = json.loads((self.work / "refined" / record["candidate"]).read_text())
            self.assertEqual(sum(s["label"] == "bone" for s in alt["shapes"]), 2)
        self.assertEqual(sum(s["label"] == "bone" for s in doc["shapes"]), 1)

    def test_no_reused_or_current_anchor(self):
        plans, _ = self.plans()
        _, paths = plans[2][0]
        self.assertEqual([p[0] for p in paths], [1, 3])
        self.assertNotEqual(paths[0][1], paths[1][1])

    def gap_fixture(self):
        self.docs = [
            {
                "shapes": [doctor("fat", 52, 52, 38)]
                + ([doctor("fat")] if i != 1 else [])
            }
            for i in range(5)
        ]
        self.tasks = engine.make_tasks({"fat": list(range(5))}, self.docs, self.args)

    def gaps(self, blocked=()):
        return plan_gaps(
            self.docs, self.preds, (96, 96), self.tasks, set(), set(blocked)
        )

    def run_gap(self, mode, weak=False):
        gap = self.gaps()[1]
        self.assertEqual(gap.witness, 3)
        for j, key, stream in gap.paths:
            path = engine.prediction_path(self.work, {"id": key}, j > 1, 1, stream)
            np.savez(
                path, probability=mask() * 255, presence=0.4 if weak and j > 1 else 1.0
            )
        doc = copy.deepcopy(self.docs[1])
        doc.update(surgslot={}, imageData=None)
        masks = engine.class_masks(doc["shapes"], 96, 96)
        info = resolve_gap(
            gap,
            self.docs,
            doc,
            masks,
            self.work,
            self.args,
            mode,
            self.work / "refined",
            self.work / "x.jpg",
        )
        return info, doc

    def test_gap_needs_third_observation_unblocked_anchors_and_unused_area(self):
        self.gap_fixture()
        self.assertIn(1, self.gaps())
        for index in (0, 1, 2, 3):
            self.assertNotIn(1, self.gaps([(index, "fat")]))
        self.preds[1].instances = [detection()]
        self.assertNotIn(1, self.gaps())
        self.preds[1].instances.clear()
        self.docs[1]["shapes"].append(doctor("bone"))
        self.assertNotIn(1, self.gaps())

    def test_gap_ignores_tiny_secondary_hit_but_rejects_ambiguous_split(self):
        pred = mask()
        pred[10:14, :] = 0
        pred[10, 10] = 1
        result = _supported_part(mask(), pred, {})
        self.assertIsNotNone(result)
        self.assertEqual(int(result[10, 10]), 0)
        pred[21, :] = 0
        self.assertIsNone(_supported_part(mask(), pred, {}))

    def test_gap_addition_keeps_existing_shapes_and_roundtrips(self):
        self.gap_fixture()
        info, doc = self.run_gap("auto")
        self.assertEqual(info["tier"], "accepted")
        self.assertEqual(doc["shapes"][:-1], self.docs[1]["shapes"])
        shape = doc["shapes"][-1]
        self.assertTrue(shape["flags"]["needs_review"])
        np.testing.assert_array_equal(engine.shape_mask(shape, 96, 96), mask())
        before = json.loads((self.work / "refined" / info["fallback"]).read_text())
        self.assertEqual(before["shapes"], self.docs[1]["shapes"])

    def test_gap_no_addition_in_conservative_mode_or_with_low_presence(self):
        self.gap_fixture()
        for mode, weak, tier in [
            ("conservative", False, "review"),
            ("auto", True, "insufficient"),
        ]:
            info, doc = self.run_gap(mode, weak)
            self.assertEqual(info["tier"], tier)
            self.assertEqual(doc["shapes"], self.docs[1]["shapes"])

    def test_coincident_track_conflicts_bridge_only_in_same_segment(self):
        def row(i, label):
            return dict(
                frame_index=i,
                segment_id=int(i >= 4),
                mapped_label=label,
                status="accepted",
                decision="track_confirmed",
                confidence=0.94,
                instance_id=1,
                mask_pixels=int(mask().sum()),
            )

        history = [row(i, "fat") for i in range(6)]
        for i in (0, 3, 5):
            mark_competitors(
                [Detection(mask(), history[i]), Detection(mask(), row(i, "bone"))]
            )
        history[1]["decision"] = "doctor_confirmed"
        hold_competitors(history)
        self.assertEqual(
            [r["status"] for r in history],
            ["review", "accepted", "review", "review", "accepted", "review"],
        )
        other = row(7, "blood vessel")
        mark_competitors([Detection(mask(), other), Detection(mask(), row(7, "bone"))])
        self.assertNotIn("competing_instances", other)

    def test_glare_limits_growth_preserving_shared_bright_pixels(self):
        image = np.full((96, 96, 3), 255, np.uint8)
        a, b = mask(), mask(15)
        sides = {k: Sample(m * 255, {"presence": 1.0}) for k, m in [(-1, a), (1, b)]}
        info = dict(bidirectional_iou=0.85, issues=[])
        result = _guard_growth(a | b, "bone", sides, info, {}, image, self.args)
        np.testing.assert_array_equal(result, a & b)
        self.assertGreater(info["held_glare_pixels"], 0)
        result = _guard_growth(
            a | b, "bone", {}, dict(issues=[]), {"bone": a}, image, self.args
        )
        np.testing.assert_array_equal(result, a)

    def test_foreign_stream_conflict_abstains_without_editing_baseline(self):
        info = dict(issues=[])
        base = {"fat": mask()}
        result = _guard_growth(mask(), "bone", {}, info, base, None, self.args)
        self.assertFalse(result.any())
        np.testing.assert_array_equal(base["fat"], mask())
        self.assertIn("propagated_class_conflict", info["issues"])
