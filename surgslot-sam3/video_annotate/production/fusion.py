"""Confidence-aware class fusion without a manual-positive prior."""

from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
from .detect import decode


@dataclass
class Fused:
    raw: dict
    baseline: dict
    masks: dict
    records: dict
    conflicts: list
    shape: tuple = ()
    instances: dict | None = None
    decisions: dict | None = None
    ignored: np.ndarray | None = None


def overlap(a, b):
    return cv2.countNonZero(a & b) / max(1, cv2.countNonZero(a | b))


def combine(local, strong, conf, sides, stride):
    """Sides carry an independent prompt, presence and distance (empty votes count)."""
    reasons = []
    sides = sorted(sides, key=lambda x: x[1]["anchor"])
    active = [(m, r) for m, r in sides if m is not None]
    agree = None
    if len(sides) == 2:
        agree = overlap(active[0][0], active[1][0]) if len(active) == 2 else 0.0
    if len(sides) > 2:
        raise ValueError("Expected at most one prediction from each side")
    mode = "unknown"
    mask = None
    if agree is not None and agree >= 0.35:
        left, right = [item[0] for item in active]
        common = left & right
        if local is None:
            # Unknown on one side of a cut/occlusion: no unverified extrapolation.
            mask = common
            mode = "gap_consensus"
            reasons.append("no_local_detection")
        else:
            # Weighted pixel majority. Bound dominance by requiring a second
            # independent mask for pixels that did not pass the local seed gate.
            weights = [r["weight"] for _, r in active]
            total = conf + sum(weights)
            mask = common.copy()
            for (candidate, _), weight in zip(active, weights):
                if conf + weight >= 0.5 * total:
                    mask |= candidate & local
            if strong is not None and conf > sum(weights):
                mask |= strong
            mode = "temporal_vote"
            if strong is None:
                reasons.append("weak_detection")
            elif overlap(strong, mask) < 0.20:
                mask = strong
                mode = "local_fallback"
                reasons.append("propagation_drift")
    elif local is not None:
        if len(sides) == 2:
            reasons.append("direction_disagreement" if active else "empty_tracks")
        if strong is not None:
            mask = strong.copy()
            mode = "local_fallback"
        if len(active) == 1 and len(sides) == 1:
            pred, record = active[0]
            if record["distance"] <= stride // 2 and overlap(local, pred) >= 0.25:
                supported = local & pred
                if mask is None:
                    mask = supported
                    reasons.append("weak_detection")
                else:
                    mask |= supported
                mode = "local_supported"
        if mode == "local_fallback":
            reasons.append("local_only")
    elif active:
        reasons.append("unconfirmed_gap")
    if mask is None or cv2.countNonZero(mask) < 8:
        mask = None
        mode = "unknown"
    return mask, mode, agree, reasons


def protect_local(final, strong, records):
    """Withhold new ambiguous pixels. Preserve pre-existing detector overlaps."""
    if not final:
        return
    count = sum(final.values())
    local = sum(strong.values()) if strong else np.zeros_like(count)
    for label, mask in list(final.items()):
        # An extension cannot replace a different strong detection. With no local
        # support for either label, two conflicting extensions both stay unknown.
        disputed = (count > 1) | (local > 0)
        if label in strong:
            disputed &= strong[label] == 0
        delta = mask & disputed.astype(np.uint8)
        held = cv2.countNonZero(delta)
        if held:
            record = records[label]
            record["withheld_overlap_pixels"] = held
            if held > max(32, 0.1 * record["area"]):
                record["issues"].append("conflicting_extension")
            # Do not change the detector masks shared by a fallback.
            resolved = mask ^ delta
            record["area"] = cv2.countNonZero(resolved)
            if record["area"] < 8:
                del final[label]
                record.update(area=0, mode="unknown")
            else:
                final[label] = resolved


def fuse(instances, predictions, frame, seed, stride, *, retain_instances=False):
    pixels = defaultdict(list) if retain_instances else None
    raw, strong, final, records = {}, {}, {}, {}
    confidence = defaultdict(float)
    ids = defaultdict(list)
    sides = defaultdict(list)
    for obj in instances:
        label = obj["mapped_label"]
        if not label or not obj["area"]:
            continue
        m = decode(obj["mask_zlib_packbits"], frame.height, frame.width)
        if pixels is not None:
            pixels[label].append((m, float(obj["confidence"])))
        raw[label] = m if label not in raw else raw[label] | m
        confidence[label] = max(confidence[label], obj["confidence"])
        ids[label].append(obj["instance_id"])
        if obj["confidence"] >= seed:
            strong[label] = m if label not in strong else strong[label] | m
    for row in predictions:
        if row["index"] != frame.index or row["index"] == row["anchor"]:
            raise ValueError("Incorrect temporal alignment")
        label = row["label"]
        mask = decode(row["mask"], frame.height, frame.width) if row["mask"] else None
        side = {k: v for k, v in row.items() if k != "mask"}
        side["empty"] = mask is None
        side["weight"] = (
            row["confidence"] * row["presence"] / (1 + row["distance"] / stride)
        )
        sides[label].append((mask, side))
    for label in sorted(raw.keys() | sides.keys()):
        local = raw.get(label)
        entries = sides[label]
        if len(entries) == 2 and not (
            min(r["anchor"] for m, r in entries)
            < frame.index
            < max(r["anchor"] for m, r in entries)
        ):
            raise ValueError("Evidence does not bracket this frame")
        mask, mode, agree, issues = combine(
            local, strong.get(label), confidence[label], entries, stride
        )
        if mask is not None:
            final[label] = mask
        records[label] = dict(
            mode=mode,
            local_confidence=confidence[label],
            instance_ids=ids[label],
            support=[r for _, r in entries],
            bidirectional_iou=agree,
            issues=issues,
            area=cv2.countNonZero(mask) if mask is not None else 0,
        )
    protect_local(final, strong, records)
    conflicts = []
    if len(final) > 1:
        shared = (sum(final.values()) > 1).astype(np.uint8)
        for label, m in final.items():
            count = cv2.countNonZero(m & shared)
            if count > max(32, 0.10 * records[label]["area"]):
                conflicts.append(dict(label=label, overlap_pixels=count))
                records[label]["issues"].append("overlapping_labels")
    return Fused(
        raw, strong, final, records, conflicts, (frame.height, frame.width), pixels
    )
