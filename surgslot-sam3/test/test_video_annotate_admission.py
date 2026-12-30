"""CPU-only V5 admission, rollback and track lifecycle tests."""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_annotate import sam3_engine as engine
from video_annotate.correction import apply_candidate, export_candidate
from video_annotate.credibility import Check
from video_annotate.isolation import isolate_seeds
from video_annotate.lifecycle import segment_track, validate_gap
from video_annotate.track_fusion import Sample
from test_video_annotate_semantics import detection, doctor, mask, FakeTracker
from test_video_annotate_credibility import example


def consensus(issue="class_conflict", region=None):
    result = example(issue, region)
    result.report.update(
        detector_intersection_iou=0.97,
        track_context=dict(
            witnesses=[
                dict(
                    frame_index=i,
                    confidence=0.94,
                    instance_fraction=0.95,
                    core_fraction=0.98,
                    clean=True,
                )
                for i in [0, 2]
            ],
            support_frames=[0, 2],
            semantic_fraction=1.0,
            area_ratio=1.0,
            max_gap=1,
            min_motion_iou=0.94,
            min_appearance=0.96,
        ),
    )
    for anchor in result.report["anchors"]:
        anchor.update(task_id=anchor["frame_index"], presence=1.0)
    return result


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.frame = self.root / "image.jpg"
        self.image = np.zeros((96, 96, 3), np.uint8)
        cv2.imwrite(str(self.frame), self.image)
        self.original = {"shapes": [doctor("fat"), doctor("fat", 58)]}
        self.target = self.root / "refined"
        self.held = {(1, "fat"): dict(track_id=17, shape_index=0)}

    def candidate(self, result, mode="auto", multiple=False):
        before = engine.class_masks(self.original["shapes"], 96, 96)
        return export_candidate(
            self.original,
            self.original,
            before,
            result,
            self.target,
            self.frame,
            self.image,
            {"fat": (12, 34, 56), "bone": (78, 90, 12)},
            0.3,
            mode=mode,
            held=self.held,
            multiple=multiple,
        )

    def test_relabel_with_exact_sibling_and_independent_fallback(self):
        result = consensus()
        baseline = copy.deepcopy(self.original)
        alternative = self.candidate(result)
        self.assertEqual(result.report["tier"], "accepted")
        self.assertEqual(self.original, baseline)
        final = dict(baseline, surgslot={}, imageData=None)
        actual = apply_candidate(
            final, alternative, result.report, self.target, self.frame
        )
        np.testing.assert_array_equal(actual["fat"], mask(58))
        np.testing.assert_array_equal(actual["bone"], mask())
        rollback = json.loads((self.target / result.report["fallback"]).read_text())
        self.assertEqual(rollback["shapes"], baseline["shapes"])
        self.assertEqual((self.target / rollback["imagePath"]).resolve(), self.frame)
        self.assertTrue(all(s["flags"]["needs_review"] for s in final["shapes"]))

    def test_ambiguous_or_conservative_stays_review_only(self):
        for mode, multiple in [("conservative", False), ("auto", True)]:
            result = consensus()
            self.assertIsNone(self.candidate(result, mode, multiple))
            self.assertEqual(result.report["tier"], "review")
            self.assertTrue((self.target / result.report["candidate"]).exists())

    def test_duplicate_task_self_validation_and_weak_presence_veto(self):
        for field, value in (("task_id", 0), ("frame_index", 1), ("presence", 0.6)):
            result = consensus()
            result.report["anchors"][1][field] = value
            self.assertIsNone(self.candidate(result))
            self.assertEqual(result.report["reason"], "unverified_paths")

    def test_motion_appearance_change_and_switch_veto(self):
        for field, value in [
            ("min_motion_iou", 0.2),
            ("min_appearance", 0.5),
            ("area_ratio", 3),
            ("semantic_fraction", 0.6),
            ("max_gap", 2),
        ]:
            result = consensus()
            result.report["track_context"][field] = value
            self.assertIsNone(self.candidate(result))
            self.assertEqual(result.report["tier"], "review")

    def test_removal_requires_stronger_detector_agreement(self):
        self.original = {"shapes": [doctor(), doctor(x=58)]}
        self.held = {(1, "bone"): dict(track_id=17, shape_index=1)}
        result = consensus("extra_region")
        result.report["detector_intersection_iou"] = 0.8
        self.assertIsNone(self.candidate(result))
        self.assertEqual(result.report["reason"], "uncertain_removal")
        result = consensus("extra_region")
        _, maps = self.candidate(result)
        np.testing.assert_array_equal(maps["bone"], mask())
        self.assertEqual(result.report["affected_regions"]["bone"]["added"], 0)

    def test_highlight_completion_only_inside_supported_area(self):
        self.original = {"shapes": [doctor()]}
        self.image.fill(255)
        region = mask() | mask(14)
        result = consensus("incomplete_boundary", region)
        result.report.update(strong_reflection=True, detector_intersection_iou=0.72)
        _, maps = self.candidate(result)
        np.testing.assert_array_equal(maps["bone"], region)
        broad = consensus("incomplete_boundary", mask() | mask(24))
        self.assertIsNone(self.candidate(broad))
        self.assertEqual(broad.report["reason"], "excessive_growth")

    def test_isolated_region_refined_locally_but_not_used_for_memory(self):
        docs = [None, self.original, None]
        check = Check(
            1,
            17,
            "bone",
            detection(confidence=0.96),
            "class_conflict",
            (),
            consensus().report["track_context"],
        )
        held = isolate_seeds({1: [check]}, docs, (96, 96))
        self.assertEqual(held[1, "fat"]["shape_index"], 0)
        args = engine.parse_args([])
        args.width = args.height = 96
        task = engine.make_tasks({"fat": [1]}, docs, args, held=held)[0]
        state = dict(
            video_height=96,
            video_width=96,
            num_frames=3,
            images=[0, 1, 2],
            cached_features={},
        )
        tracker = FakeTracker(np.zeros_like(mask()))
        output = engine.run_task(tracker, state, task, docs, self.root, args)
        self.assertEqual(len(output["refinements"]), 2)
        self.assertTrue(tracker.seeds)
        for seed in tracker.seeds:
            np.testing.assert_array_equal(seed, mask(58))
        self.original["shapes"].pop()
        local = engine.make_tasks({"fat": [1]}, docs, args, held=held)[0]
        self.assertFalse(local["spans"])
        self.assertFalse(local.get("temporal_spans"))
        self.original["shapes"][0]["flags"]["preserve"] = True
        self.assertFalse(isolate_seeds({1: [check]}, docs, (96, 96)))

    def test_detector_excludes_only_the_suspect_positive_prompt(self):
        doc = copy.deepcopy(self.original)
        doc["shapes"].append(doctor("bone", x=40))
        doc["shapes"].append(
            dict(
                doctor("fat"),
                flags={"yolo": True},
                source={"track_id": 17, "instance_id": 0, "confidence": 0.95},
            )
        )
        doc["surgslot_input_evidence"] = {
            "manual_shapes": 3,
            "yolo": [
                dict(status="accepted", track_id=17, instance_id=0, mapped_label="fat")
            ],
        }
        args = engine.parse_args([])
        tasks = engine.make_tasks(
            {"fat": [1], "bone": [1]}, [None, doc, None], args, held=self.held
        )
        detector = next(t for t in tasks if t["source"] == "yolo")
        cores = engine.doctor_cores(
            doc, 96, 96, exclude_index=detector["excluded_support"]
        )
        self.assertFalse((cores["fat"] & mask()).any())
        self.assertTrue((cores["fat"] & mask(58)).any())
        self.assertTrue(cores["bone"].any())
        self.assertFalse(detector["spans"])

    def test_small_foreign_patch_inside_detector_is_not_a_suspect_seed(self):
        check = Check(
            1,
            17,
            "bone",
            detection(confidence=0.96),
            "class_conflict",
            (),
            consensus().report["track_context"],
        )
        doc = {"shapes": [doctor("fat", size=8)]}
        self.assertFalse(isolate_seeds({1: [check]}, [None, doc, None], (96, 96)))

    def test_weak_or_one_sided_gap_is_unknown(self):
        for presence, directions in [(0.5, [-1, 1]), (1.0, [1])]:
            samples = {
                d: Sample(mask() * 255, dict(presence=presence)) for d in directions
            }
            info = dict(issues=[], bidirectional_iou=1.0)
            self.assertFalse(validate_gap(samples, info, mask(), 0.5).any())
            self.assertEqual(info["support"], "unknown")

    def test_reset_requires_fresh_support(self):
        history = [
            dict(
                frame_index=i,
                window_frames=list(range(5)),
                status="accepted",
                decision="track_confirmed",
                association=dict(appearance=0.9, motion_iou=0.9),
                mask_pixels=100 if i < 3 else 250,
                doctor_cores={},
                mapped_label="bone",
            )
            for i in range(5)
        ]
        segment_track(history, 7)
        self.assertEqual(history[2]["segment_end"], "restart")
        self.assertEqual(history[3]["decision"], "unconfirmed_segment")
        self.assertEqual(history[-1]["segment_end"], "lost")
        self.assertEqual(history[-1]["lifecycle"], "unknown")
