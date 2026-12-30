"""CPU regressions for YOLO semantic admission and isolated propagation."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

SAM3_ROOT = Path(__file__).resolve().parents[1]
if str(SAM3_ROOT) not in sys.path:
    sys.path.insert(0, str(SAM3_ROOT))

from video_annotate import sam3_engine as engine
from video_annotate.config import RunConfig
from video_annotate.evidence import merge_evidence
from video_annotate.io_utils import OutputLayout
from video_annotate.monitor import run_repair, sustained_frames
from video_annotate.prompts import spatial_prompt
from video_annotate.sam3_stage import run_sam3_stage
from video_annotate.track_fusion import Sample, compare_samples
from video_annotate.types import FrameInfo, YoloFrameResult, YoloInstance


def square(x=10, y=10, size=24):
    return [[x, y], [x + size, y], [x + size, y + size], [x, y + size]]


def doctor(label="bone", x=10, y=10, size=24):
    return {"label": label, "flags": {}, "points": square(x, y, size)}


def detection(label="bone", identity=0, x=10, confidence=0.9):
    names = {"bone": "Bone", "lig flavum": "LF", "fat": "Fat"}
    return YoloInstance(
        identity,
        1,
        names[label],
        confidence,
        [x, 10, x + 24, 34],
        [square(x)],
        label,
        "mapped",
    )


def mask(x=10):
    return engine.shape_mask(doctor(x=x), 96, 96)


class FakeTracker:
    def __init__(self, prediction, disappear=False):
        self.prediction = prediction
        self.disappear = disappear
        self.seeds = []

    def init_state(self, **kwargs):
        return {"cached_features": {}}

    def clear_all_points_in_video(self, state):
        pass

    def add_new_points_or_box(self, **kwargs):
        import torch

        value = torch.from_numpy(self.prediction).float()
        return None, None, None, (value * 20 - 10)[None, None]

    def add_new_mask(self, **kwargs):
        self.seeds.append(kwargs["mask"].numpy())

    def propagate_in_video(self, **kwargs):
        import torch

        seed = torch.from_numpy(self.seeds[-1])
        for offset in range(kwargs["max_frame_num_to_track"] + 1):
            yield (
                kwargs["start_frame_idx"] + offset,
                None,
                None,
                (seed * 20 - 10)[None, None],
                torch.tensor([-10.0 if self.disappear else 10.0]),
            )


class SemanticTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.frames = []
        self.args = engine.parse_args([])
        self.args.width = self.args.height = 96

    def merge(self, instances, manual=None):
        self.frames = []
        results = []
        for index, detections in enumerate(instances):
            path = self.root / f"frame{index}.png"
            Image.new("RGB", (96, 96), (70, 80, 90)).save(path)
            self.frames.append(FrameInfo(index, path, 96, 96))
            results.append(YoloFrameResult(index, path.name, 96, 96, detections))
        return merge_evidence(
            self.frames, manual or [None] * len(results), results, 0.5, 0.7
        )

    def run_stage(self, docs, tracker):
        config = RunConfig(
            images=self.root,
            manual=None,
            yolo_root=self.root,
            output_root=self.root,
            case_name="test",
            version=1,
            checkpoint=self.root / "fake",
            instrument_label="retractor",
            yolo_variant="l",
            yolo_device="cpu",
            yolo_confidence=0.25,
            yolo_seed_confidence=0.5,
            yolo_supplement_confidence=0.7,
            gpus=(0,),
            fps=10,
            image_size=672,
            keep_work=False,
            skip_sam3=False,
        )
        layout = OutputLayout.create(config.version_root)

        def launch(gpus, tasks, documents, frame_dir, work, args):
            state = {
                "video_height": 96,
                "video_width": 96,
                "num_frames": len(docs),
                "images": list(range(len(docs))),
                "cached_features": {},
            }
            results = []
            for task in tasks:
                if task["source"] == "repair":
                    result = run_repair(
                        tracker, state, task, documents, work, args, engine.refine_shape
                    )
                else:
                    result = engine.run_task(
                        tracker, state, task, documents, work, args
                    )
                results.append(result)
            return [{"results": results}]

        with patch.object(engine, "launch_workers", side_effect=launch):
            report = run_sam3_stage(config, self.frames, docs, layout)
        output = [
            json.loads((layout.sam3_json / f"frame{i}.json").read_text())
            for i in range(len(docs))
        ]
        return output, report

    def test_distant_single_source_held_only_on_annotated_frames(self):
        manual = [{"shapes": [doctor("bone", 58)]} for _ in range(5)]
        manual[0]["shapes"].append(doctor("fat"))
        docs, _ = self.merge([[]] * 6, [*manual, None])
        output, _ = self.run_stage(docs, FakeTracker(mask()))
        labels = [{s["label"] for s in doc["shapes"]} for doc in output]
        self.assertIn("fat", labels[3])
        self.assertNotIn("fat", labels[4])
        self.assertIn("fat", labels[5])
        held = [
            r
            for r in output[4]["surgslot"]["review"]
            if r["type"] == "distant_one_sided" and r["label"] == "fat"
        ]
        self.assertEqual(len(held), 1)
        self.assertGreater(held[0]["held_pixels"], 0)
        self.assertEqual(held[0]["sources"][0]["distance"], 4)

    def test_high_confidence_switch_and_reused_instance_ids(self):
        instances = []
        for index in range(5):
            label = "fat" if index == 2 else "lig flavum"
            left = detection(label, index % 2, confidence=0.99 if index == 2 else 0.85)
            right = detection("fat", 1 - index % 2, x=60)
            instances.append([left, right] if index % 2 == 0 else [right, left])
        docs, totals = self.merge(instances)
        self.assertEqual(totals["tracks"], 2)
        self.assertEqual(totals["label_switches"], 2)
        audit = [d["surgslot_input_evidence"]["yolo"] for d in docs]
        self.assertEqual(
            len({rows[i % 2]["track_id"] for i, rows in enumerate(audit)}), 1
        )
        switched = audit[2][0]
        self.assertEqual(switched["status"], "review")
        self.assertGreater(switched["association"]["motion_iou"], 0.9)
        self.assertEqual(switched["vote_counts"], {"lig flavum": 4, "fat": 1})
        self.assertEqual([s["source"]["track_id"] for s in docs[2]["shapes"]], [2])
        tasks = engine.make_tasks(
            {"lig flavum": [0, 1, 3, 4], "fat": list(range(5))}, docs, self.args
        )
        for task in tasks:
            if task["track_id"] == switched["track_id"]:
                self.assertTrue(
                    all(
                        (s["end"] - 2) * (task["anchor"] - 2) > 0 for s in task["spans"]
                    )
                )

    def test_one_missing_detection_keeps_identity_multiple_polygons_vote_once(self):
        left = detection()
        left.polygons.append(square(11, 11, 8))
        docs, report = self.merge([[left], [], [left], [left]])
        self.assertEqual(report["tracks"], 1)
        observed = docs[2]["surgslot_input_evidence"]["yolo"][0]
        self.assertEqual(observed["association"]["frame_gap"], 2)
        self.assertEqual(observed["vote_counts"], {"bone": 3})
        self.assertEqual(report["yolo_instances_accepted"], 3)
        self.assertEqual(report["yolo_shapes_accepted"], 6)

    def test_motion_compensation_tracks_disjoint_masks_across_a_label_change(self):
        flow = np.zeros((96, 96, 2), np.float32)
        flow[:, :, 0] = -40
        with patch(
            "video_annotate.tracking.cv2.calcOpticalFlowFarneback", return_value=flow
        ):
            docs, report = self.merge([[detection()], [detection("fat", x=50)]])
        self.assertEqual(report["tracks"], 1)
        self.assertEqual(report["label_switches"], 1)
        self.assertEqual(report["yolo_instances_accepted"], 0)
        item = docs[1]["surgslot_input_evidence"]["yolo"][0]
        self.assertEqual(item["association"]["motion_iou"], 1)

    def test_confidence_weighted_vote_can_veto_three_of_five(self):
        rows = [[detection(confidence=0.51)]] * 3 + [
            [detection("fat", confidence=0.99)]
        ] * 2
        docs, report = self.merge(rows)
        self.assertEqual(report["yolo_instances_accepted"], 0)
        item = docs[0]["surgslot_input_evidence"]["yolo"][0]
        self.assertEqual(item["decision"], "uncertain_vote")
        self.assertLess(item["vote_fraction"], 0.5)

    def test_manual_veto_across_track_and_multiple_cores(self):
        manual = [{"shapes": [doctor("bone")]}, None, None, None, None]
        original = copy.deepcopy(manual)
        docs, report = self.merge([[detection("fat")]] * 5, manual)
        self.assertEqual(report["yolo_instances_accepted"], 0)
        self.assertEqual(manual, original)
        self.assertEqual(report["decisions"]["doctor_conflict"], 1)
        self.assertEqual(report["decisions"]["track_doctor_conflict"], 4)
        multi = {"shapes": [doctor("bone"), doctor("blood vessel", 15, 15, 12)]}
        docs, totals = self.merge([[detection()]], [multi])
        self.assertEqual(totals["decisions"], {"multiple_doctor_cores": 1})
        self.assertEqual(docs[0]["shapes"], multi["shapes"])

    def test_low_confidence_and_empty_frames_do_not_create_votes(self):
        docs, report = self.merge([[detection()], [], [detection(confidence=0.3)]])
        self.assertEqual(report["yolo_instances_accepted"], 0)
        self.assertEqual(report["yolo_low_confidence"], 1)
        output, summary = self.run_stage(docs, FakeTracker(mask()))
        self.assertFalse(summary["sam3_executed"])
        self.assertTrue(all(not doc["shapes"] for doc in output))

    def test_separate_tasks_and_rejected_yolo_never_restored(self):
        manual = [{"shapes": [doctor()]}, None, {"shapes": [doctor()]}]
        docs, _ = self.merge([[detection(x=60)]] * 3, manual)
        tasks = engine.make_tasks({"bone": [0, 1, 2]}, docs, self.args)
        doctors = [t for t in tasks if t["source"] == "manual"]
        self.assertEqual([t["anchor"] for t in doctors], [0, 2])
        self.assertEqual([t["spans"][0]["end"] for t in doctors], [1, 1])
        tracker = FakeTracker(np.zeros_like(mask()))
        output, summary = self.run_stage(docs, tracker)
        self.assertEqual(summary["withdrawn_yolo_shapes"], 3)
        self.assertEqual(summary["anchors_1based"], {"bone": [1, 3]})
        self.assertTrue(tracker.seeds)
        self.assertTrue(all(np.array_equal(seed, mask()) for seed in tracker.seeds))
        for doc in output:
            self.assertFalse(
                engine.class_masks(doc["shapes"], 96, 96)["bone"][:, 60:].any()
            )
        refined = self.root / "test/version_1/sam3/refined/frame0.json"
        self.assertEqual(json.loads(refined.read_text())["shapes"], manual[0]["shapes"])
        final = engine.class_masks(output[0]["shapes"], 96, 96)["bone"]
        self.assertTrue(final[engine.positive_core(mask()) > 0].all())

    def test_failed_detector_only_leaves_no_seed_or_export(self):
        docs, _ = self.merge([[detection()]] * 3)
        tracker = FakeTracker(np.zeros_like(mask()))
        output, summary = self.run_stage(docs, tracker)
        self.assertFalse(tracker.seeds)
        self.assertEqual(summary["anchors_1based"], {})
        for doc in output:
            self.assertEqual(doc["shapes"], [])
            self.assertTrue(doc["surgslot"]["review"])

    def test_unverified_shape_cannot_schedule_a_detector_seed(self):
        docs, _ = self.merge([[detection()]] * 3)
        docs[1]["surgslot_input_evidence"]["yolo"][0]["status"] = "review"
        tasks = engine.make_tasks({"bone": [0, 1, 2]}, docs, self.args)
        self.assertEqual([t["anchor"] for t in tasks], [0, 2])
        self.assertFalse(any(t["spans"] for t in tasks))

    def test_offset_proposal_that_loses_its_doctor_prompt_is_withdrawn(self):
        shape = {"label": "bone", "flags": {"rough": True, "yolo": True}}
        proposal, result = engine.refine_shape(
            FakeTracker(mask(22)),
            {},
            mask(),
            shape,
            self.args,
            {"bone": mask(0) & (1 - mask(22))},
        )
        self.assertFalse(proposal.any())
        self.assertEqual(result["trials"][-1]["reason"], "lost_doctor_prompt")

    def test_no_manual_reuses_only_verified_track_across_gap(self):
        docs, _ = self.merge([[detection()], [], [detection()], [detection()]])
        output, summary = self.run_stage(docs, FakeTracker(mask()))
        self.assertEqual(summary["anchors_1based"], {"bone": [1, 3, 4]})
        source = output[1]["shapes"][0]["source"]
        self.assertEqual(source["track_id"], 1)
        self.assertEqual({s["frame_index"] for s in source["anchors"]}, {0, 2})
        self.assertTrue(all(s["presence"] > 0.9 for s in source["anchors"]))
        self.assertTrue(all(s["confidence"] == 0.9 for s in source["anchors"]))
        self.assertEqual(
            output[1]["surgslot"]["detector_tracks"][0]["bidirectional_iou"], 1
        )

    def test_spatial_prompt_and_expansion_conflict(self):
        core = mask(25)
        points, _ = spatial_prompt(mask(), "bone", {"bone": core}, self.args)
        for x, y in points[2:] * 96:
            self.assertTrue(core[round(y), round(x)])
        expanded = mask() | mask(20)
        proposal, result = engine.refine_shape(
            FakeTracker(expanded),
            {},
            mask(),
            {"label": "bone", "flags": {"yolo": True, "rough": True}},
            self.args,
            {"fat": mask(40)},
        )
        self.assertFalse(result["accepted"])
        self.assertFalse(proposal.any())
        self.assertEqual(result["trials"][-1]["reason"], "expanded_into_doctor_core")

    def test_empty_direction_is_evidence_not_a_missing_file(self):
        samples = {
            1: Sample(mask() * 255, {"weight": 0.9}),
            -1: Sample(np.zeros_like(mask()), {"weight": 0.6}),
        }
        candidate, audit = compare_samples(samples, self.args)
        self.assertEqual(audit["bidirectional_iou"], 0)
        self.assertFalse(candidate.any())
        self.assertIn("direction_disagreement", audit["issues"])

    def test_transient_lifetime_and_local_repair_gate(self):
        documents = [None] * 9
        documents[4] = {"shapes": [doctor("bubble")]}
        tasks = engine.make_tasks({"bubble": [4]}, documents, self.args)
        self.assertEqual([s["end"] for s in tasks[0]["spans"]], [2, 6])
        self.assertEqual(sustained_frames([0, 1, 1, 5]), [])
        self.assertEqual(sustained_frames([0, 2, 4, 10]), [0, 2, 4])
        self.assertEqual(sustained_frames([1, 2, 3]), [1, 2, 3])

    def test_remote_manual_conflict_and_long_detector_class_switch(self):
        manual = [{"shapes": [doctor()]}] + [None] * 9
        instances = [[detection("fat")]] * 10
        _, report = self.merge(instances, manual)
        self.assertEqual(report["yolo_instances_accepted"], 0)
        instances[:5] = [[detection("bone")]] * 5
        _, report = self.merge(instances)
        self.assertEqual(report["tracks"], 1)
        self.assertEqual(report["yolo_instances_accepted"], 0)

    def test_persistent_missing_predictions_trigger_only_local_repairs(self):
        docs, _ = self.merge([[detection()]] * 3, [{"shapes": [doctor()]}] * 3)
        tracker = FakeTracker(mask(), disappear=True)
        output, report = self.run_stage(docs, tracker)
        self.assertEqual(report["reprompt_attempts"], 3)
        self.assertEqual(report["reprompt_accepted"], 1)
        # A failed local repair never becomes a seed. The fresh manual segment
        # starts at the middle doctor anchor and runs once in each direction.
        self.assertEqual(report["manual_restart_tasks"], 1)
        self.assertEqual(report["manual_restart_accepted_frames"], 0)
        self.assertEqual(len(tracker.seeds), 6 + 2)
        for doc in output:
            self.assertTrue(engine.class_masks(doc["shapes"], 96, 96)["bone"][20, 20])
