"""Motion-aligned semantic transition metrics. No reference labels required."""

from __future__ import annotations
from collections import Counter
import cv2
import numpy as np
from .production.metrics import LABELS, SIZE, correspondence


def _active(a):
    return (a > 0) & (a <= len(LABELS))


def _rate(a, b):
    return a / b if b else None


def pair_counts(a, b, valid):
    """a is the previous label image aligned to b. Each pixel has at most one ID."""
    old = _active(a) & valid
    new = _active(b) & valid
    visible = old & new
    changed = visible & (a != b)
    same = int(visible.sum() - changed.sum())
    flip = np.bincount(10 * a[changed] + b[changed], minlength=100).reshape(10, 10)
    return (
        dict(
            switches=int(changed.sum()),
            same=same,
            both=int(visible.sum()),
            union=int(old.sum() + new.sum() - same),
            enter=int((new & ~old).sum()),
            exit=int((old & ~new).sum()),
        ),
        flip,
        changed,
    )


def reversals(a, b, c, valid):
    """Three frames in coordinates of the last. Abstentions count separately."""
    bracket = valid & _active(a) & (a == c)
    return dict(
        bracket=int(bracket.sum()),
        aba=int((bracket & _active(b) & (b != a)).sum()),
        hole=int((bracket & (b == 0)).sum()),
        rejected=int((bracket & (b == 255)).sum()),
    )


def aggregate(rows, method):
    def total(key, skip=0):
        return sum(r[method + "_" + key] for r in rows[skip:])

    mask_size = sum(r["size"] for r in rows)
    return dict(
        flow_iou=_rate(total("same", 1), total("union", 1)),
        switches=total("switches", 1),
        both=total("both", 1),
        switch_rate=_rate(total("switches", 1), total("both", 1)),
        enter=total("enter", 1),
        exit=total("exit", 1),
        aba=total("aba", 2),
        bracket=total("bracket", 2),
        aba_rate=_rate(total("aba", 2), total("bracket", 2)),
        holes=total("hole", 2),
        rejected=total("rejected", 2),
        events=total("events", 1),
        pulse=total("pulse", 2),
        gap=total("gap", 2),
        empty=total("empty"),
        coverage=total("fg") / mask_size,
        ignored=total("ignored") / mask_size,
    )


class TransitionAudit:
    def __init__(self):
        self.last = None
        self.previous = {}
        self.seen = {}
        self.ancestors = {}
        self.valid = None
        self.by_class = {k: {l: Counter() for l in LABELS} for k in ("before", "after")}
        self.pairs = {k: np.zeros((10, 10), np.int64) for k in self.by_class}
        self.rows = []

    def add(self, gray, frame_index, seconds, observations):
        if frame_index != len(self.rows):
            raise ValueError("Not sequential")
        row = dict(frame=frame_index + 1, seconds=seconds, valid=0)
        if self.last is not None:
            x, y, valid = correspondence(gray, self.last)
            row["valid"] = int(valid.sum())
            if self.valid is not None:
                stable = valid & (cv2.remap(self.valid, x, y, cv2.INTER_NEAREST) != 0)
        changes = {}
        for key, (mask, counts) in observations.items():
            row["size"] = int(counts.sum())
            present = counts[1:10] != 0
            events = np.zeros(9, bool)
            pulse = np.zeros(9, bool)
            gap = np.zeros(9, bool)
            pairs = {
                s: 0 for s in ("switches", "same", "both", "union", "enter", "exit")
            }
            triples = {s: 0 for s in ("bracket", "aba", "hole", "rejected")}
            if self.last is not None:
                prev = cv2.remap(self.previous[key], x, y, cv2.INTER_NEAREST)
                pairs, flip, changes[key] = pair_counts(prev, mask, valid)
                self.pairs[key] += flip
                events = present != self.seen[key][-1]
                if self.valid is not None:
                    first = cv2.remap(self.ancestors[key], x, y, cv2.INTER_NEAREST)
                    triples = reversals(first, prev, mask, stable)
                    pulse = ~self.seen[key][-2] & self.seen[key][-1] & ~present
                    gap = self.seen[key][-2] & ~self.seen[key][-1] & present
                self.ancestors[key] = prev
            self.previous[key] = mask
            self.seen[key] = (self.seen.get(key, []) + [present])[-2:]
            for j, name in enumerate(LABELS):
                t = self.by_class[key][name]
                t.update(
                    frames=int(present[j]),
                    pixels=int(counts[j + 1]),
                    events=int(events[j]),
                    pulse=int(pulse[j]),
                    gap=int(gap[j]),
                )
            info = dict(
                **pairs,
                **triples,
                events=int(events.sum()),
                pulse=int(pulse.sum()),
                gap=int(gap.sum()),
                empty=int(not present.any()),
                fg=int(counts[1:10].sum()),
                ignored=int(counts[255]),
            )
            row.update({key + "_" + s: v for s, v in info.items()})
        row.update(
            persisting=0, resolved_to_same=0, removed_from_foreground=0, new_switches=0
        )
        if self.last is not None:
            both = _active(self.ancestors["after"]) & _active(self.previous["after"])
            a = changes["before"]
            b = changes["after"]
            row.update(
                persisting=int((a & b).sum()),
                resolved_to_same=int((a & both & ~b).sum()),
                removed_from_foreground=int((a & ~both).sum()),
                new_switches=int((~a & b).sum()),
            )
            self.valid = valid.astype(np.uint8)
        self.last = gray
        self.rows.append(row)
        return row

    def report(self):
        rows = self.rows
        return dict(
            frames=len(rows),
            pairs=len(rows) - 1,
            triplets=max(0, len(rows) - 2),
            before=aggregate(rows, "before"),
            after=aggregate(rows, "after"),
            aligned_switch_breakdown={
                k: sum(r[k] for r in rows)
                for k in (
                    "persisting",
                    "resolved_to_same",
                    "removed_from_foreground",
                    "new_switches",
                )
            },
            by_class=self.by_class,
            settings=dict(
                flow="Farneback",
                grid=SIZE,
                forward_backward_max=1.5,
                switch_rate="different foreground IDs / both foreground on valid correspondences",
                aba_rate="A-B-A (different foreground class B) / agreeing foreground endpoints",
            ),
        )
