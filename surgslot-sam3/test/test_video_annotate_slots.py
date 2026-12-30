"""CPU contracts for training-free semantic slots and read-only replay."""

from pathlib import Path
import sys
import json
import tempfile
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_annotate.types import FrameInfo
from video_annotate.production.detect import encode
from video_annotate.production.fusion import fuse
from video_annotate.production.replay import replay
from video_annotate.production.trust import GRID, Motion, observe, motion
from video_annotate.production.slot_stream import indexed
from video_annotate.production.slots import SlotBank, softmax


def obj(label="fat", confidence=0.8, box=(10, 60)):
    binary = np.zeros(GRID[::-1], np.uint8)
    binary[30:100, slice(*box)] = 1
    return dict(
        instance_id=1,
        mapped_label=label,
        area=int(binary.sum()),
        mask_zlib_packbits=encode(binary),
        confidence=confidence,
    )


def setup(i, items, tracks=(), level=120):
    frame = FrameInfo(i, Path("dummy.jpg"), *GRID)
    f = fuse(items, tracks, frame, 0.50, 10, retain_instances=True)
    thumb = np.full((*GRID[::-1], 3), level, np.uint8)
    return f, observe(i, thumb, f)


def identity():
    y, x = np.indices(GRID[::-1], np.float32)
    return Motion(x, y, np.ones(GRID[::-1], np.uint8))


def one(items):
    f, obs = setup(0, items)
    return SlotBank().correct(f, obs, None, None, None)


class SlotContracts(unittest.TestCase):
    def test_pixel_posterior_is_normalized(self):
        p = softmax(np.array([[1000.0, 900.0], [1002.0, 800.0], [1000.0, 900.0]]))
        np.testing.assert_allclose(p.sum(axis=0), 1)
        self.assertEqual(p[0, 1], p[2, 1])

    def test_same_confidence_abstains_and_keeps_original_inputs(self):
        f = one([obj(), obj("dura")])
        self.assertEqual(f.decisions["abstained"], 3500)
        self.assertFalse(f.masks)
        self.assertEqual(int(f.raw["fat"].sum()), 3500)
        self.assertEqual(int(f.baseline["dura"].sum()), 3500)
        self.assertTrue((indexed(f)[30:100, 10:60] == 255).all())

    def test_permutation_equivariance_and_competing_instances(self):
        items = [
            obj(confidence=0.99),
            obj(confidence=0.51, box=(70, 110)),
            obj("dura", 0.75, box=(20, 110)),
        ]
        a, b = one(items), one(items[::-1])
        self.assertTrue(a.masks["fat"][42, 30])
        self.assertTrue(a.masks["dura"][42, 86])
        self.assertFalse((a.masks["fat"] & a.masks["dura"]).any())
        np.testing.assert_array_equal(indexed(a), indexed(b))
        self.assertEqual(
            a.decisions["disputed"], a.decisions["awarded"] + a.decisions["abstained"]
        )

    def test_single_direction_area_blowup_falls_back_to_strong_instance(self):
        big = obj(confidence=0.44, box=(10, 210))
        track = dict(
            label="fat",
            index=2,
            anchor=0,
            distance=2,
            presence=0.99,
            confidence=0.92,
            mask=big["mask_zlib_packbits"],
        )
        f, _ = setup(2, [obj(), big], [track])
        self.assertIn("unsupported_expansion", f.records["fat"]["issues"])
        np.testing.assert_array_equal(f.masks["fat"], f.baseline["fat"])

    def test_short_gap_requires_both_neighbours(self):
        m = identity()
        for future in (None, m):
            bank = SlotBank()
            a, aa = setup(0, [obj()])
            b, bb = setup(1, [])
            _, cc = setup(2, [obj()])
            bank.correct(a, aa, bb, None, m)
            bank.correct(b, bb, cc, m, future)
            self.assertEqual("fat" in b.masks, future is not None)
            self.assertNotIn("fat", bb.masks)
            if future:
                self.assertEqual(b.records["fat"]["neighbour_frames"], [0, 2])
            self.assertEqual(bank.states["fat"].last, 0)

    def test_unconfirmed_detector_region_cannot_override_rival(self):
        m = identity()
        bank = SlotBank()
        a, aa = setup(0, [obj()])
        b, bb = setup(1, [obj("dura")])
        _, cc = setup(2, [obj()])
        bank.correct(a, aa, bb, None, m)
        bank.correct(b, bb, cc, m, m)
        self.assertEqual(set(b.masks), {"dura"})

    def test_prior_corrects_a_weak_detection_only_once(self):
        bank = SlotBank()
        for i, c in enumerate([0.92, 0.42, 0.42]):
            f, o = setup(i, [obj(confidence=c)])
            bank.correct(f, o, None, identity() if i else None, None)
            if i == 1:
                self.assertEqual(f.records["fat"]["mode"], "slot_supported")
            if i == 2:
                self.assertFalse(f.masks)

    def test_cross_boundary_continuity_and_reset(self):
        bank = SlotBank()
        a, aa = setup(9, [obj()])
        b, bb = setup(10, [obj()])
        f, ff = setup(11, [obj(confidence=0.4)], level=250)
        bank.correct(a, aa, bb, None, identity())
        bank.correct(b, bb, ff, identity(), None)
        self.assertEqual(b.records["fat"]["prior_frame"], 9)
        self.assertTrue(0 < b.records["fat"]["update_gate"] < 1)
        self.assertIsNone(motion(ff, bb))
        bank.correct(f, ff, None, None, None)
        self.assertFalse(f.masks)
        self.assertFalse(bank.states)
        self.assertTrue(f.decisions["cut"])
        with self.assertRaises(ValueError):
            bank.correct(b, bb, None, None, None)

    def test_memory_expires_without_detector_support(self):
        bank = SlotBank()
        for i in range(4):
            f, o = setup(i, [obj()] if not i else [])
            bank.correct(f, o, None, identity() if i else None, None)
        self.assertFalse(bank.states)

    def test_invalid_indexed_collision_is_rejected(self):
        f = one([obj()])
        f.masks["dura"] = f.masks["fat"].copy()
        with self.assertRaises(ValueError):
            indexed(f)

    def test_replay_rejects_nonblind_source_before_output(self):
        with tempfile.TemporaryDirectory() as directory:
            r = Path(directory)
            (r / "parameters.json").write_text("{}")
            (r / "run_report.json").write_text(
                json.dumps(dict(status="complete", manual_json_count=1))
            )
            with self.assertRaises(ValueError):
                replay(r, r, "case")
            self.assertFalse((r / "case").exists())
