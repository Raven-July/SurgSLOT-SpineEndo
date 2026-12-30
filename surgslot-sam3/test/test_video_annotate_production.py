"""CPU-only contracts for the production video path."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_annotate.io_utils import OutputLayout
from video_annotate.labels import LabelMapper
from video_annotate.production import __main__ as cli
from video_annotate.production.detect import (
    encode,
    decode,
    compact_write,
    process_batch,
)
from video_annotate.production.export import document, evidence
from video_annotate.production.fusion import fuse
from video_annotate.production.metrics import bitset, compare, summarize
from video_annotate.production.propagate import boundaries, seeds, window_path
from video_annotate.production.source import plan, sample, read_frames
from video_annotate.types import FrameInfo


def square(x=1):
    m = np.zeros((24, 32), np.uint8)
    m[2:19, x : x + 16] = 1
    return m


def instance(m, label="fat", score=0.8):
    return dict(
        instance_id=1,
        confidence=score,
        mapped_label=label,
        area=int(m.sum()),
        mask_zlib_packbits=encode(m),
    )


def side(i, mask, label="fat"):
    return dict(
        index=5,
        anchor=i,
        distance=abs(i - 5),
        confidence=0.8,
        presence=0.96 if mask is not None else 0.01,
        label=label,
        mask=None if mask is None else encode(mask),
    )


class Production(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.layout = OutputLayout.create(self.base / "result")
        self.frame = FrameInfo(5, self.base / "frame.jpg", 32, 24)

    def fuse(self, objects, rows):
        return fuse(objects, rows, self.frame, 0.5, 10)

    def test_non_integer_fps_reference_grid(self):
        ids = plan(59.93635678955361, 49, 10, 2500, 17980)
        self.assertEqual(len(set(ids)), 2500)
        self.assertEqual([ids[1660], ids[1749]], [12886, 13420])

    def test_invalid_or_too_short_video(self):
        for args in [(9, 0, 10, 10, 90), (20, -1, 10, 10, 90), (20, 0, 10, 100, 90)]:
            with self.assertRaises(ValueError):
                plan(*args)

    def test_real_decode_relative_paths_and_integrity(self):
        p = self.base / "test.avi"
        writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 20, (32, 24))
        self.assertTrue(writer.isOpened())
        for i in range(20):
            writer.write(np.full((24, 32, 3), i * 10, np.uint8))
        writer.release()
        sample(p, self.layout.root, 0.1, 10, 7)
        actual = read_frames(self.layout.root)
        self.assertEqual(len(actual), 7)
        self.assertAlmostEqual(cv2.imread(str(actual[1].path)).mean(), 40, delta=2)
        (actual[0].path.with_suffix(".json")).write_text("not valid json")
        self.assertEqual(len(read_frames(self.layout.root)), 7)
        with self.assertRaises(FileExistsError):
            sample(p, self.layout.root, 0, 10, 3)
        actual[0].path.write_bytes(b"modified")
        with self.assertRaises(ValueError):
            read_frames(self.layout.root)

    def test_no_manual_option_and_no_reuse_by_default(self):
        with self.assertRaises(FileExistsError):
            OutputLayout.create(self.layout.root)
        with self.assertRaises(SystemExit):
            cli.arguments(
                [
                    "--video",
                    "x",
                    "--case",
                    "a",
                    "--yolo-root",
                    "m",
                    "--checkpoint",
                    "p",
                    "--manual",
                    "no",
                ]
            )

    def test_mask_with_holes_and_packed_padding(self):
        m = square()[:21, :29].copy()
        m[6:8, 7:9] = 0
        np.testing.assert_array_equal(m, decode(encode(m), 21, 29))

    def test_yolo_length_must_match(self):
        fake = SimpleNamespace(predict=lambda **kw: iter([]))
        with self.assertRaises(ValueError):
            process_batch(
                fake,
                [self.frame],
                SimpleNamespace(gpu=0, confidence=0.25),
                LabelMapper(),
                {},
                self.layout,
            )

    def test_ignored_classes_and_weak_detections_are_not_prompts(self):
        masks, _ = seeds(
            [instance(square(), None), instance(square(), score=0.4)], self.frame, 0.5
        )
        self.assertEqual(masks, {})
        self.assertEqual(self.fuse([instance(square(), None)], []).masks, {})

    def test_overlapping_prompts_do_not_depend_on_insertion_order(self):
        obs = [instance(square()), instance(square(13), "dura")]
        a, _ = seeds(obs, self.frame, 0.5)
        b, _ = seeds(obs[::-1], self.frame, 0.5)
        self.assertEqual((a["fat"] & a["dura"]).sum(), 0)
        for label in a:
            np.testing.assert_array_equal(a[label], b[label])

    def test_adaptive_boundaries_include_first_and_last(self):
        scores = [0] * 26
        scores[12] = 2
        self.assertEqual(boundaries(scores, 10), [0, 12, 20, 25])
        self.assertEqual(boundaries([1], 10), [0])

    def test_boundary_joins_two_distinct_predictions(self):
        d = self.layout.sam3_refined
        compact_write(d / "anchors.json", {"indices": [0, 5, 10]})
        for i, j, s in [(0, 5, 0), (5, 10, 10)]:
            compact_write(
                window_path(self.layout, i, j),
                dict(first=i, last=j, rows=[side(s, square())]),
            )
        rows = list(evidence(self.layout, 11))
        self.assertEqual(len(rows), 11)
        self.assertEqual([r["anchor"] for r in rows[5][1]], [0, 10])

    def test_only_agreeing_bidirectional_gap_is_filled(self):
        left, right = side(0, square()), side(10, square(2))
        result = self.fuse([], [left, right])
        np.testing.assert_array_equal(result.masks["fat"], square() & square(2))
        self.assertEqual(result.records["fat"]["mode"], "gap_consensus")
        for rows in [[left], [left, side(10, None)], [left, side(10, square(16))]]:
            self.assertFalse(self.fuse([], rows).masks)

    def test_cannot_validate_a_prompt_using_itself_or_two_same_sides(self):
        for rows in [[side(5, square())], [side(0, square()), side(1, square())]]:
            with self.assertRaises(ValueError):
                self.fuse([], rows)

    def test_propagation_cannot_overwrite_a_strong_rival(self):
        result = self.fuse(
            [instance(square(), "dura")], [side(0, square()), side(10, square())]
        )
        self.assertNotIn("fat", result.masks)
        self.assertIn("conflicting_extension", result.records["fat"]["issues"])
        np.testing.assert_array_equal(result.masks["dura"], square())

    def test_preexisting_overlap_is_reviewed_and_preserved(self):
        result = self.fuse([instance(square(), "dura"), instance(square())], [])
        self.assertEqual(len(result.conflicts), 2)
        self.assertTrue((result.masks["dura"] & result.masks["fat"]).any())

    def test_empty_votes_do_not_promote_weak_local_pixels(self):
        pred = [side(0, square()), side(10, None)]
        self.assertFalse(self.fuse([instance(square(), score=0.35)], pred).masks)

    def test_no_raw_image_or_false_manual_origin(self):
        result = self.fuse([], [side(0, square()), side(10, square())])
        self.frame.path.touch()
        doc = document(self.frame, 0.5, self.layout, result)
        self.assertTrue(
            (self.layout.sam3_json / doc["imagePath"]).samefile(self.frame.path)
        )
        self.assertIsNone(doc["imageData"])
        self.assertFalse(doc["surgslot"]["manual"])
        self.assertEqual(doc["shapes"][0]["source_frames"], [0, 10])
        self.assertTrue(doc["shapes"][0]["needs_review"])

    def test_count_disappearing_labels_in_denominator(self):
        a = bitset({"dura": square(), "fat": square()})
        b = bitset({"dura": square()})
        common, total = compare(a, b, np.ones_like(a, dtype=bool))
        self.assertGreater(common, 0)
        self.assertEqual(common * 2, total)

    def test_single_command_fake_models_and_immutable_completion(self):
        from unittest.mock import patch

        video = self.base / "input.avi"
        writer = cv2.VideoWriter(
            str(video), cv2.VideoWriter_fourcc(*"MJPG"), 20, (32, 24)
        )
        self.assertTrue(writer.isOpened())
        for i in range(12):
            writer.write(np.full((24, 32, 3), i * 10, np.uint8))
        writer.release()
        (self.base / "weights").mkdir()
        (self.base / "weights/loader.pyc").touch()
        (self.base / "stub.pt").touch()
        out = self.base / "out"
        args = [
            "--case",
            "demo",
            "--video",
            str(video),
            "--output-root",
            str(out),
            "--frames",
            "5",
            "--yolo-root",
            str(self.base),
            "--checkpoint",
            str(self.base / "stub.pt"),
        ]

        def detect(a, frames, layout):
            for f in frames:
                compact_write(
                    layout.yolo_json / f"{f.index:06d}.json",
                    {"instances": [instance(square())]},
                )
            compact_write(layout.yolo_json / "run_report.json", {})

        def propagate(a, frames, layout):
            compact_write(layout.sam3_refined / "anchors.json", {"indices": [0, 4]})
            compact_write(
                window_path(layout, 0, 4), {"first": 0, "last": 4, "rows": []}
            )
            compact_write(layout.sam3_refined / "run_report.json", {})

        with patch("video_annotate.production.detect.detect", detect), patch(
            "video_annotate.production.propagate.propagate", propagate
        ):
            cli.main(args)
        r = out / "demo/version_1"
        self.assertEqual(json.loads((r / "run_report.json").read_text())["frames"], 5)
        self.assertEqual(len(list((r / "sam3/json").glob("[0-9]*.json"))), 5)
        with self.assertRaises(ValueError):
            cli.main([*args, "--resume"])
