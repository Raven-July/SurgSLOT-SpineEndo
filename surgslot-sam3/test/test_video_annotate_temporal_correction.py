"""CPU contracts for bounded semantic correction and independent transition metrics."""

from pathlib import Path
import json
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_annotate.production.metrics import LABELS
from video_annotate.production.reversals import (
    GRID,
    Sample,
    aligned,
    correct,
    Link,
    connect,
)
from video_annotate.production.stabilize import _check, save, Output
from video_annotate.production.reversal_stream import digest
from video_annotate.transition_metrics import pair_counts, reversals
from video_annotate.io_utils import OutputLayout


def make(i, v, c=0.58):
    image = np.full(GRID[::-1], 100, np.uint8)
    mask = np.zeros_like(image)
    mask[40:80, 110:155] = v
    label = LABELS[v - 1] if v and v < 10 else None
    evidence = (
        {label: dict(area=1800, local_confidence=c, mode="local_fallback", issues=[])}
        if label
        else {}
    )
    shapes = (
        [dict(label=label, source="yolo", source_frames=[i], confidence=c)]
        if label
        else []
    )
    return Sample(
        i,
        mask,
        image,
        image,
        dict(
            shapes=shapes,
            surgslot=dict(
                target_s=i / 10, evidence=evidence, slot_decisions=dict(cut=False)
            ),
        ),
    )


def scenario(pattern, confidence=0.58):
    samples = {i: make(i, n) for i, n in enumerate(pattern)}
    samples[2] = make(2, pattern[2], confidence)
    votes = {j - 2: (s.pixels, s) for j, s in samples.items() if j != 2}
    return samples, votes


class TemporalTests(unittest.TestCase):
    def test_consensus_corrects_one_switch_without_recursion(self):
        frames, v = scenario([6, 6, 9, 6, 6])
        out, actions = correct(frames[2], v)
        self.assertEqual(out[60, 130], 6)
        self.assertEqual(frames[2].pixels[60, 130], 9)
        self.assertGreater(actions["fat"]["reassigned"], 1000)
        self.assertEqual(actions["fat"]["sources"], [0, 1, 3, 4])

    def test_protected_rare_strong_and_bidirectional_targets(self):
        for n, c in [(2, 0.52), (8, 0.52), (9, 0.8), (9, 0.52)]:
            frames, v = scenario([6, 6, n, 6, 6], c)
            if n == 9 and c < 0.78:
                frames[2].evidence["soft tissue"].update(
                    bidirectional_iou=0.9, propagation_trust=0.45
                )
            np.testing.assert_array_equal(correct(frames[2], v)[0], frames[2].pixels)

    def test_ignore_is_not_a_class(self):
        frames, v = scenario([6, 6, 255, 6, 6])
        np.testing.assert_array_equal(correct(frames[2], v)[0], frames[2].pixels)

    def test_true_transition_remains_and_no_future_is_a_noop(self):
        frames, v = scenario([6, 6, 9, 9, 9])
        np.testing.assert_array_equal(correct(frames[2], v)[0], frames[2].pixels)
        frames, v = scenario([6, 6, 9, 6, 6])
        v.pop(1)
        np.testing.assert_array_equal(correct(frames[2], v)[0], frames[2].pixels)

    def test_gap_needs_two_neighbours_and_outer_support(self):
        frames, v = scenario([6, 6, 0, 6, 6])
        self.assertEqual(correct(frames[2], v)[0][60, 130], 6)
        frames, v = scenario([9, 6, 0, 6, 9])
        self.assertFalse(correct(frames[2], v)[0].any())

    def test_weak_pulse_is_flagged_only_when_another_class_remains(self):
        frames, v = scenario([0, 0, 9, 0, 0])
        self.assertEqual(correct(frames[2], v)[0][60, 130], 9)
        frames[2].pixels[:20, :20] = 5
        self.assertEqual(correct(frames[2], v)[0][60, 130], 255)

    def test_cut_blocks_secondary_context(self):
        frames, v = scenario([6, 6, 9, 6, 6])
        frames[3].doc["surgslot"]["slot_decisions"]["cut"] = True
        self.assertEqual(connect(frames[2], frames[3]), (None, None))
        y, x = np.indices(GRID[::-1], np.float32)
        link = Link(np.stack([x, y], axis=-1), np.ones_like(x, bool))
        pairs = {j: (link, link) for j in range(4)}
        pairs[2] = (None, None)
        self.assertEqual(set(aligned(2, frames, pairs)), {-1, -2})

    def test_invalid_flow_is_not_positive_support(self):
        frames, v = scenario([6, 6, 9, 6, 6])
        for j in v:
            v[j][0][:] = 254
        np.testing.assert_array_equal(correct(frames[2], v)[0], frames[2].pixels)

    def test_directional_counts_exclude_unknown_and_occlusions(self):
        a = np.array([[6, 9, 0, 255, 6, 2, 9]], np.uint8)
        b = np.array([[9, 9, 6, 9, 0, 255, 7]], np.uint8)
        count, table, flips = pair_counts(a, b, np.array([[1, 1, 1, 1, 1, 1, 0]], bool))
        self.assertEqual(
            count, dict(switches=1, same=1, both=2, union=7, enter=2, exit=2)
        )
        self.assertEqual(table[6, 9], 1)
        self.assertEqual(flips.sum(), 1)

    def test_aba_is_separate_from_holes_and_rejections(self):
        a = np.array([[6, 6, 6, 6, 6, 6]], np.uint8)
        b = np.array([[9, 0, 255, 6, 9, 9]], np.uint8)
        c = np.array([[6, 6, 6, 6, 7, 6]], np.uint8)
        stats = reversals(a, b, c, np.array([[1, 1, 1, 1, 1, 0]], bool))
        self.assertEqual(stats, dict(bracket=4, aba=1, hole=1, rejected=1))

    def test_corrected_areas_links_and_provenance(self):
        frames, v = scenario([6, 6, 0, 6, 6])
        with tempfile.TemporaryDirectory() as d:
            o = OutputLayout.create(Path(d) / "result")
            (o.root / "frames").mkdir()
            (o.root / "sam3/masks").mkdir()
            x, actions = correct(frames[2], v)
            hashes = dict(image="x", png="y", json="z")
            row = save(
                frames[2], x, actions, frames, hashes, dest=Output(o, Path(d) / "base")
            )
            doc = json.loads((o.root / row["labelme"]).read_text())
            self.assertEqual(row["area_id_6"], int((x == 6).sum()))
            self.assertEqual(doc["shapes"][0]["source_frames"], [0, 1, 3, 4])
            self.assertEqual(
                row["mask_sha256"], digest((o.root / row["mask"]).read_bytes())
            )
            with self.assertRaises(OSError):
                save(
                    frames[2],
                    x,
                    actions,
                    frames,
                    hashes,
                    dest=Output(o, Path(d) / "base"),
                )

    def test_refuse_non_automatic_inputs_early(self):
        with tempfile.TemporaryDirectory() as d:
            r = Path(d)
            (r / "run_report.json").write_text(
                json.dumps(dict(status="complete", manual_json_count=1))
            )
            with self.assertRaises(ValueError):
                _check(r)
