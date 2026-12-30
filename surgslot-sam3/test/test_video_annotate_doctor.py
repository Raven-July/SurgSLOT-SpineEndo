"""CPU regressions for the doctor stream, restarts and spatial additions."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_annotate import sam3_engine as engine
from video_annotate.conflicts import hold_conflicts
from video_annotate.restart import plan_restarts, validate_restarts
from video_annotate.spatial import add_spatial, generate_spatial, spatial_support
from test_video_annotate_semantics import FakeTracker, doctor, mask


class DoctorBranchTests(unittest.TestCase):
    def setUp(self):
        self.args = engine.parse_args([])
        self.args.width = self.args.height = 96
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)

    def test_review_holds_only_unsupported_component(self):
        left, right = mask(), mask(58)
        masks = {"dura": left.copy(), "disc": left | right}
        held = hold_conflicts(masks, {"dura": left}, {"dura": left})
        np.testing.assert_array_equal(masks["dura"], left)
        np.testing.assert_array_equal(masks["disc"], right)
        self.assertEqual(held[0]["doctor_labels"], {"dura": 625})
        self.assertTrue(held[0]["candidate_polygons"])

    def test_original_overlap_layers_and_weak_contact_are_kept(self):
        left = mask()
        manual = {"dura": left, "disc": left}
        masks = {**manual, "blood vessel": left, "bubble": left, "bone": mask(32)}
        self.assertFalse(hold_conflicts(masks, manual, manual))
        self.assertTrue(all(m.any() for m in masks.values()))

    def test_conflict_gate_after_temporal_cannot_restore_removed_label(self):
        local = doctor("soft tissue", size=40)
        source = engine.shape_mask(local, 96, 96)
        proposed = doctor("retractor", size=40)
        proposed["flags"] = {"automatic": True}
        doc = {"shapes": [local, proposed], "surgslot_original_shapes": [local]}
        masks, _, info, _ = engine.improve_frame_masks(
            doc,
            {"soft tissue": source},
            {"retractor": ([(source * 255, 1)], [1])},
            self.args,
        )
        self.assertEqual(set(masks), {"soft tissue"})
        self.assertEqual(info["held_components"][0]["label"], "retractor")

    def test_segment_restart_needs_persistence_and_independent_validation(self):
        docs = [{"shapes": [doctor()]} for _ in range(5)]
        tasks = engine.make_tasks({"bone": list(range(5))}, docs, self.args)
        for anomalies in [{2}, {1, 2, 3}]:
            for task in tasks:
                for span in task.get("temporal_spans", []):
                    step = -1 if span["reverse"] else 1
                    for i in range(task["anchor"] + step, span["end"] + step, step):
                        prob = mask(58) if i in anomalies else mask()
                        path = engine.prediction_path(
                            self.work, task, span["reverse"], i, "temporal"
                        )
                        np.savez_compressed(path, probability=prob * 255)
            scheduled, events = plan_restarts(
                tasks, [], docs, self.work, self.args, offset=7
            )
            if len(anomalies) == 1:
                self.assertEqual((scheduled, events), ([], []))
        self.assertEqual({e["frame_index"] for e in events}, {1, 2, 3})
        for t in scheduled:
            self.assertGreaterEqual(t["id"], 7)
            for span in t["spans"]:
                self.assertLessEqual(abs(t["anchor"] - span["end"]), 2)
            tracker = FakeTracker(mask())
            engine.run_task(
                tracker,
                {
                    "video_height": 96,
                    "video_width": 96,
                    "images": list(range(5)),
                    "cached_features": {},
                    "num_frames": 5,
                },
                t,
                docs,
                self.work / "repairs",
                self.args,
            )
        chosen = validate_restarts(events, [], docs, self.work, self.args)
        self.assertEqual(len(chosen), 3)
        for event in events:
            i = event["frame_index"]
            path = engine.prediction_path(
                self.work / "repairs",
                {"id": event["task"]},
                i < event["restart_anchor"],
                i,
            )
            np.savez_compressed(path, probability=mask(58) * 255, presence=1.0)
        self.assertFalse(validate_restarts(events, [], docs, self.work, self.args))

    def test_ambiguous_spatial_candidate_requires_stable_semantics(self):
        history = [
            {
                "decision": "multiple_doctor_cores",
                "mapped_label": "bone",
                "track_doctor_labels": ["bone"],
                "doctor_cores": {"bone": {"instance_fraction": 0.4}, "fat": {}},
                "frame_index": i,
                "confidence": 0.9,
                "label_switch": False,
            }
            for i in range(3)
        ]
        self.assertIsNone(spatial_support(history[1], history[:2], 3))
        self.assertTrue(spatial_support(history[1], history, 3))
        history[1]["label_switch"] = True
        self.assertIsNone(spatial_support(history[1], history, 3))

    def test_completion_requires_sam_and_temporal_support_and_never_seeds(self):
        bounds = [[10, 10], [60, 10], [60, 34], [10, 34]]
        item = {
            "instance_id": 0,
            "track_id": 3,
            "mapped_label": "bone",
            "confidence": 0.9,
            "spatial": {"support_frames": [0, 1, 2], "polygons": [bounds]},
        }
        doc = {
            "shapes": [doctor(), doctor("fat", x=45)],
            "surgslot_input_evidence": {"yolo": [item]},
        }
        task = {"source": "manual", "label": "bone", "anchor": 1}
        tracker = FakeTracker(mask() | mask(20))
        records = generate_spatial(
            tracker, {}, task, doc, self.work, self.args, engine.refine_shape
        )
        self.assertTrue(records[0]["accepted"])
        self.assertFalse(tracker.seeds)
        masks = {"bone": mask(), "fat": mask(45)}
        self.assertFalse(add_spatial(doc, masks, {}, records, self.work, self.args))
        temporal = {"bone": ([((mask() | mask(20)) * 255, 1)], [1])}
        self.assertEqual(
            add_spatial(doc, masks, temporal, records, self.work, self.args), {"bone"}
        )
        self.assertTrue(masks["bone"][20, 40])
        self.assertFalse((masks["bone"] & masks["fat"]).any())
        self.assertTrue(doc["shapes"][-1]["flags"]["needs_review"])
        self.assertEqual(doc["shapes"][-1]["source"]["track_id"], 3)
        self.assertFalse(tracker.seeds)

    def test_protected_shapes_never_receive_spatial_extensions(self):
        shape = doctor()
        shape["flags"]["preserve"] = True
        doc = {
            "shapes": [shape],
            "surgslot_input_evidence": {
                "yolo": [
                    {
                        "instance_id": 1,
                        "track_id": 1,
                        "confidence": 0.95,
                        "mapped_label": "bone",
                        "spatial": {
                            "support_frames": [0, 1, 2],
                            "polygons": [shape["points"]],
                        },
                    }
                ]
            },
        }
        task = {"source": "manual", "label": "bone", "anchor": 1}
        records = generate_spatial(None, {}, task, doc, self.work, self.args, None)
        self.assertFalse(records[0]["accepted"])
