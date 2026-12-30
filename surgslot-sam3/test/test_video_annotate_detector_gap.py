"""CPU tests for isolated detector probes, repeated rivals and review selection."""

from dataclasses import replace
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np
from PIL import Image

from test_video_annotate_semantics import FakeTracker, detection, doctor, engine, mask
from video_annotate.audit import _reason, _trace, audit_run
from video_annotate.io_utils import write_json
from video_annotate.detector_gap import (
    plan_detector_gaps,
    resolve_detector_gap,
    run_probe,
)
from video_annotate.evidence import merge_evidence
from video_annotate.instrument_guard import (
    check_collapse,
    isolate_collapsed,
    write_fallback,
)
from video_annotate.track_fusion import Sample
from video_annotate.priority import missing_events, rank_episodes
from video_annotate.types import FrameInfo, YoloFrameResult


class DetectorGapTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = engine.parse_args([])
        self.args.height = self.args.width = 96

    def plan(self, levels=(0.9, 0.9, 0.9, 0.4, 0.9, 0.3, 0.3), extra=None, manual=None):
        frames = []
        predictions = []
        for i, c in enumerate(levels):
            path = self.root / f"sample{i}.png"
            Image.new("RGB", (96, 96), (50, 80, 90)).save(path)
            frames.append(FrameInfo(i, path, 96, 96))
            items = [detection(confidence=c)] + (extra or {}).get(i, [])
            predictions.append(YoloFrameResult(i, path.name, 96, 96, items))
        docs, _ = merge_evidence(
            frames, manual or [None] * len(frames), predictions, 0.5, 0.7
        )
        tasks = []
        gaps = plan_detector_gaps(docs, predictions, tasks, (96, 96))
        self.docs = docs
        return gaps

    def resolve(self, gap, mode="auto", masks=None, disappear=False, bright=False):
        self.doc = {"shapes": [], "imageData": None}
        tracker = FakeTracker(mask(), disappear)
        state = dict(
            images=list(range(len(self.docs))),
            cached_features={},
            num_frames=len(self.docs),
            video_height=96,
            video_width=96,
        )
        for task in gap.paths:
            run_probe(
                tracker,
                state,
                task,
                self.root,
                self.args,
                engine.refine_shape,
                engine.propagate_region,
            )
        return resolve_detector_gap(
            gap,
            self.doc,
            masks or {},
            self.root,
            self.args,
            mode,
            self.root,
            self.root / "img.png",
            np.full((96, 96, 3), 255 if bright else 0, np.uint8),
        )

    def test_probe_is_local_only_and_candidate_roundtrips(self):
        gap = self.plan()[3]
        self.assertEqual([t["anchor"] for t in gap.paths], [2, 4])
        self.assertFalse(self.docs[3]["shapes"])
        result = self.resolve(gap)
        self.assertEqual(result["tier"], "accepted")
        self.assertEqual(result["added_pixels"], mask().sum())
        shapes = self.doc["shapes"]
        self.assertTrue(all(s["flags"]["needs_review"] for s in shapes))
        self.assertEqual(
            json.loads((self.root / result["fallback"]).read_text())["shapes"], []
        )
        self.assertEqual(
            json.loads((self.root / result["candidate"]).read_text())["shapes"], shapes
        )
        self.assertTrue(
            np.array_equal(engine.class_masks(shapes, 96, 96)["bone"], mask())
        )
        self.assertFalse(self.docs[3]["shapes"])

    def test_conservative_and_isolated_proposals_do_not_change_primary(self):
        self.assertEqual(self.resolve(self.plan()[3], "conservative")["tier"], "review")
        self.assertFalse(self.doc["shapes"])
        result = self.resolve(self.plan((0.9, 0.4, 0.9))[1])
        self.assertEqual(result["reason"], "isolated_proposal")
        self.assertFalse(self.doc["shapes"])

    def test_same_seed_empty_presence_glare_and_existing_regions_veto(self):
        gap = self.plan()[3]
        for kwargs, reason in [
            ({"masks": {"fat": mask()}}, "occupied"),
            ({"bright": True}, "uncertain_visibility"),
            ({"disappear": True}, "weak_path"),
        ]:
            self.assertEqual(self.resolve(gap, **kwargs)["reason"], reason)
            self.assertFalse(self.doc["shapes"])
        duplicate = replace(gap, paths=(gap.paths[0], gap.paths[0]))
        self.assertEqual(self.resolve(duplicate)["reason"], "dependent_anchors")

    def test_manual_frame_or_rival_or_ambiguous_target_blocks_tasks(self):
        self.assertFalse(self.plan(manual=[None] * 3 + [{"shapes": []}] + [None] * 3))
        for label in ("fat", "bone"):
            self.assertFalse(
                self.plan(extra={3: [detection(label, 1, confidence=0.4)]})
            )
        self.assertFalse(self.plan((0.9, 0.25, 0.9)))

    def test_weak_rival_has_no_vote_and_requires_distinct_frames(self):
        competing = [
            detection("fat", 1, confidence=0.35),
            detection("fat", 2, confidence=0.39),
        ]
        self.plan((0.9,) * 5, {1: competing})
        self.assertEqual(len(self.docs[1]["shapes"]), 1)
        self.plan((0.9,) * 5, {1: competing, 3: competing})
        for doc in self.docs[1:4]:
            row = doc["surgslot_input_evidence"]["yolo"][0]
            self.assertEqual(row["decision"], "repeated_weak_rival")
            self.assertEqual(row["vote_counts"], {"bone": 5})
            self.assertFalse(doc["shapes"])
        self.assertTrue(self.docs[0]["shapes"] and self.docs[4]["shapes"])

    def test_repeated_rivals_preserve_direct_doctor_confirmation(self):
        extras = {i: [detection("fat", 1, confidence=0.3)] for i in range(3)}
        self.plan((0.95,) * 3, extras, [{"shapes": [doctor()]}] * 3)
        for doc in self.docs:
            self.assertEqual(
                doc["surgslot_input_evidence"]["yolo"][0]["decision"],
                "doctor_confirmed",
            )


class InstrumentTests(unittest.TestCase):
    def setUp(self):
        self.raw = mask()
        self.small = self.raw.copy()
        self.small[:, 20:] = 0
        self.samples = {
            key: Sample(
                (self.raw if key else self.small) * 255,
                dict(frame_index=3 - key, segment_id=1, presence=1.0, confidence=0.9),
            )
            for key in (-1, 0, 1)
        }

    def test_requires_two_strong_paths_and_coarse_agreement(self):
        self.assertIsNotNone(check_collapse(self.samples, self.raw, 0.5))
        self.assertIsNone(check_collapse(self.samples, mask(60), 0.5))
        self.samples[-1].details["frame_index"] = 2
        self.assertIsNone(check_collapse(self.samples, self.raw, 0.5))
        self.samples[-1].details.update(frame_index=4, presence=0.6)
        self.assertIsNone(check_collapse(self.samples, self.raw, 0.5))
        self.samples[-1].details.update(presence=1.0)
        self.samples[1].probability.fill(0)
        self.assertIsNone(check_collapse(self.samples, self.raw, 0.5))

    def test_moderate_witness_needs_strong_centre_and_opposite_side(self):
        self.samples[1].details["confidence"] = 0.55
        self.assertIsNotNone(check_collapse(self.samples, self.raw, 0.5))
        self.samples[0].details["confidence"] = 0.75
        self.assertIsNone(check_collapse(self.samples, self.raw, 0.5))
        self.samples[0].details["confidence"] = 0.95
        self.samples[-1].details["confidence"] = 0.61
        self.assertIsNone(check_collapse(self.samples, self.raw, 0.5))
        self.samples[-1].details["confidence"] = 0.95
        self.samples[1].details["confidence"] = 0.49
        self.assertIsNone(check_collapse(self.samples, self.raw, 0.5))

    def test_collapse_does_not_use_other_sources_or_manual_runs(self):
        self.samples[0].probability = self.raw * 255
        self.assertIsNone(check_collapse(self.samples, self.raw, 0.5))
        docs = [{"surgslot_input_evidence": {"manual_available": True}}]
        tracks = {1: {"placeholder": None}}
        self.assertEqual(
            isolate_collapsed(tracks, [], [], docs, None, None), (tracks, {})
        )

    def test_isolation_reindexes_adjacent_predictions_and_roundtrips(self):
        from video_annotate.track_fusion import index_tracks
        from video_annotate.prompts import prediction_path
        from video_annotate.instrument_guard import baseline_frame

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            args = engine.parse_args([])
            args.width = args.height = 96
            shape = dict(
                doctor(),
                source=dict(track_id=1, source_label="Instrument"),
                flags=dict(rough=True, yolo=True),
            )
            docs = [
                dict(
                    shapes=[shape], surgslot_input_evidence=dict(manual_available=False)
                )
                for _ in range(5)
            ]
            tasks = []
            refs = []
            for i in range(5):
                region = self.small if i == 2 else self.raw
                np.savez(work / f"refined_{i:05d}_00000.npz", mask=region)
                refs.append(dict(frame=i, shape_index=0, accepted=True))
                t = dict(
                    id=i,
                    source="yolo",
                    track_id=1,
                    label="bone",
                    instance_id=0,
                    segment_id=1,
                    confidence=0.9,
                    anchor=i,
                    refine=[0],
                    spans=[],
                )
                for step in (-1, 1):
                    end = max(0, min(i + 2 * step, 4))
                    if end == i:
                        continue
                    t["spans"].append(dict(reverse=step < 0, end=end))
                    for j in range(i + step, end + step, step):
                        np.savez(
                            prediction_path(work, t, step < 0, j),
                            probability=region * 255,
                            presence=1.0,
                        )
                tasks.append(t)
            original = index_tracks(tasks, refs)
            clean, affected = isolate_collapsed(original, tasks, refs, docs, work, args)
            self.assertEqual(set(affected), {1, 2, 3})
            self.assertEqual(clean[1][1, "bone"][-1]["anchor"], 3)
            self.assertNotIn(0, clean[2][1, "bone"])
            self.assertEqual(original[1][1, "bone"][-1]["anchor"], 2)
            doc = dict(shapes=[], surgslot=dict(review=[]))
            before = baseline_frame(doc, docs[2], {}, original[2], 2, work, args, None)
            self.assertFalse(before[0]["shapes"])
            result = write_fallback(
                before, doc, {"bone": self.raw}, affected[2], work / "sample.jpg", work
            )
            self.assertEqual(result["changes"]["bone"]["pixels"], self.raw.sum())
            self.assertFalse(
                json.loads((work / result["fallback"]).read_text())["shapes"]
            )


class ReviewTests(unittest.TestCase):
    def test_offline_audit_reads_only_the_run_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "predictions"
            target = Path(tmp) / "audit"
            write_json(
                run / "run_report.json",
                dict(
                    status="complete",
                    frames=3,
                    sam3=dict(sam3_executed=True),
                    label_mapping={"Bone": "bone"},
                ),
            )
            write_json(
                run / "source_sha256.json",
                dict(images={"im10.png": "x", "im1.png": "y", "im2.png": "z"}),
            )
            write_json(run / "yolo/json/track_report.json", [[], [], []])
            write_json(run / "sam3/json/refinement_report.json", [])
            for i, n in enumerate((1, 2, 10)):
                write_json(
                    run / "yolo/json" / f"im{n}.json", dict(frame_index=i, instances=[])
                )
                write_json(
                    run / "sam3/json" / f"im{n}.json",
                    dict(
                        shapes=[] if i == 1 else [doctor()],
                        surgslot=dict(
                            frame_index=i,
                            detector_tracks=[],
                            automatic={},
                            input_evidence=dict(manual_available=i != 1),
                        ),
                    ),
                )
            result = audit_run(run, target)
            self.assertEqual(result["suggested_annotations"][0]["frame"], 2)
            counts = json.loads((target / "funnel.json").read_text())
            self.assertEqual(counts["bone"]["missing_no_raw_detection"], 1)
            self.assertEqual(counts["disc"]["missing_no_mapped_source"], 3)
            before = (target / "priority_review.json").read_bytes()
            with self.assertRaises(FileExistsError):
                audit_run(run, target)
            self.assertEqual((target / "priority_review.json").read_bytes(), before)

    def test_diversity_and_minimum_distance_are_respected(self):
        events = [
            dict(
                frame=i,
                reason="semantic_competition",
                labels=[label],
                bbox_xyxy=[2, 2, 8, 8],
                track_id=i,
                evidence={},
            )
            for i, label in [(1, "fat"), (4, "bone"), (7, "fat"), (12, "bone")]
        ]
        q = rank_episodes(events, set(), 2)
        self.assertEqual([s["frame"] for s in q["suggested_annotations"]], [1, 12])

    def test_sparse_selection_excludes_annotated_and_merges_duplicates(self):
        events = list(
            missing_events(
                [{"bone": [0, 0, 10, 10]}, {}, {}, {}, {"bone": [0, 0, 12, 12]}]
            )
        )
        self.assertEqual(len(events), 3)
        q = rank_episodes(events + events, {3})
        self.assertEqual(len(q["episodes"]), 1)
        best = q["suggested_annotations"][0]
        self.assertEqual(best["span"], [2, 4])
        self.assertNotEqual(best["frame"], 3)
        self.assertIn(best["evidence"]["box_from_frame"], {1, 5})
        self.assertFalse(rank_episodes(events, {2, 3, 4})["suggested_annotations"])
        self.assertFalse(rank_episodes(events, set(), 0)["suggested_annotations"])

    def test_missing_causes_do_not_conflate_admission_and_refinement(self):
        self.assertEqual(_reason([], [], False), "no_mapped_source")
        self.assertEqual(_reason([], [], True), "no_raw_detection")
        row = dict(track_id=1, status="review", competition={"label": "fat"})
        self.assertEqual(_reason([row], [], True), "competition")
        row.update(status="accepted", refined=False, refinement_count=3)
        self.assertEqual(_reason([row], [], True), "refinement_failed")
        row["refined"] = True
        self.assertEqual(
            _reason([row], [dict(issues=["doctor_core_conflict"])], True), "conflict"
        )

    def test_gap_path_survives_without_local_observation(self):
        path = dict(
            track_id=3,
            anchors=[dict(segment_id=1)],
            label="bone",
            support="unknown",
            issues=["unverified_gap"],
            added_pixels=0,
            bidirectional_iou=None,
        )
        doc = dict(shapes=[], surgslot=dict(detector_tracks=[path]))
        observed, paths = _trace({"instances": []}, [], doc, {})
        self.assertFalse(observed)
        self.assertEqual(paths[0]["issues"], path["issues"])
