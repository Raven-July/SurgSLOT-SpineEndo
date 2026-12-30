"""Motion consistency on the same adjacent frame pairs, no doctor labels."""

from __future__ import annotations

from collections import Counter, defaultdict
import cv2
import numpy as np
from ..labels import DOCTOR_LABELS

LABELS = sorted(DOCTOR_LABELS)
SIZE = (384, 216)
POPCOUNT = np.asarray([i.bit_count() for i in range(1 << len(LABELS))], np.uint8)
METHODS = ("yolo_raw", "yolo_seed", "fused")


def bitset(masks):
    bits = np.zeros(SIZE[::-1], np.uint16)
    for name, mask in masks.items():
        bits |= cv2.resize(mask, SIZE, interpolation=cv2.INTER_NEAREST).astype(
            np.uint16
        ) << LABELS.index(name)
    return bits


def flow(now, prev):
    return cv2.calcOpticalFlowFarneback(now, prev, None, 0.5, 3, 15, 3, 5, 1.2, 0)


def correspondence(now, prev):
    y, x = np.indices(now.shape, dtype=np.float32)
    back = flow(now, prev)
    forward = flow(prev, now)
    xx, yy = x + back[..., 0], y + back[..., 1]
    error = back + cv2.remap(forward, xx, yy, cv2.INTER_LINEAR)
    valid = (xx >= 0) & (yy >= 0) & (xx <= now.shape[1] - 1) & (yy <= now.shape[0] - 1)
    valid &= np.sum(error**2, axis=2) <= 1.5**2
    return xx, yy, valid


def compare(a, b, valid):
    # Each (pixel, label) contributes at most one count, preserving overlaps.
    same = int(POPCOUNT[(a & b) * valid].sum())
    union = int(POPCOUNT[(a | b) * valid].sum())
    return same, union


def summarize(rows):
    out = {"frames": len(rows), "pairs": max(0, len(rows) - 1)}
    pairs = rows[1:]
    out["valid_pixel_fraction"] = sum(r["valid_pixels"] for r in pairs) / max(
        1, len(pairs) * SIZE[0] * SIZE[1]
    )
    for name in METHODS:

        def total(k):
            return sum(r[name + "_" + k] for r in pairs)

        union = total("union")
        iou = total("intersection") / union if union else None
        out[name] = dict(
            flow_iou=iou,
            intersection=total("intersection"),
            union=union,
            transitions=total("transitions"),
            coverage=sum(r[name + "_coverage"] for r in rows) / len(rows),
            overlap=sum(r[name + "_overlap"] for r in rows) / len(rows),
            empty_frames=sum(r[name + "_labels"] == 0 for r in rows),
            class_frames=sum(r[name + "_labels"] for r in rows),
        )
    return out


class Audit:
    def __init__(self):
        self.previous = None
        self.rows = []
        self.by_class = defaultdict(Counter)
        self.modes = Counter()
        self.issues = Counter()
        self.review = []
        self.decisions = Counter()

    def add(self, item):
        i = item["index"]
        row = dict(
            index=i,
            target_s=item["time"],
            valid_pixels=0,
            conflicts=len(item["conflicts"]),
            shape_count=item["shapes"],
        )
        if item.get("decisions") is not None:
            self.decisions.update(item["decisions"])
            row.update({k: int(v) for k, v in item["decisions"].items()})
        current = item["gray"]
        if self.previous is not None:
            x, y, valid = correspondence(current, self.previous["gray"])
            row["valid_pixels"] = int(valid.sum())
        for name in METHODS:
            bits = item[name]
            labels = item[name + "_classes"]
            self.by_class[name].update(labels)
            k = name + "_"
            row[k + "coverage"] = np.count_nonzero(bits) / bits.size
            row[k + "overlap"] = np.count_nonzero(POPCOUNT[bits] > 1) / bits.size
            row[k + "labels"] = len(labels)
            row[k + "intersection"] = row[k + "union"] = row[k + "transitions"] = 0
            if self.previous is not None:
                before = cv2.remap(self.previous[name], x, y, cv2.INTER_NEAREST)
                si, un = compare(before, bits, valid)
                row[k + "intersection"] = si
                row[k + "union"] = un
                row[k + "transitions"] = len(labels ^ self.previous[name + "_classes"])
        flags = []
        for label, r in item["records"].items():
            if r["area"]:
                self.modes[r["mode"]] += 1
                self.by_class[r["mode"]][label] += 1
            for issue in r["issues"]:
                self.issues[issue] += 1
                flags.append([label, issue])
        if flags or not item["fused_classes"]:
            self.review.append(
                dict(index=i, reasons=flags, empty=not item["fused_classes"])
            )
        row["flags"] = len(flags)
        self.rows.append(row)
        self.previous = item

    def report(self):
        return dict(
            metrics=summarize(self.rows),
            slot_decisions=dict(self.decisions),
            modes=dict(self.modes),
            review_issues=dict(self.issues),
            flagged_frames=len(self.review),
            by_class={
                label: {
                    k: int(self.by_class[k][label])
                    for k in sorted(set(METHODS) | set(self.modes))
                }
                for label in LABELS
            },
            metric_settings=dict(
                size=SIZE,
                forward_backward_tolerance=1.5,
                flow="Farneback",
                aggregation="sum intersection / sum union over valid label-pixels",
                transitions="class appearance/disappearance events on adjacent full-resolution frames",
            ),
        )
