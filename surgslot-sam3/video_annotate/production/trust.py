"""Per-frame trust gates and independent observations for adjacent-frame support."""

from __future__ import annotations
from dataclasses import dataclass

import cv2
import numpy as np

from .fusion import Fused, overlap

# Independent of the evaluation flow, metric grid and physician annotations.
GRID = (320, 180)


def grid(mask):
    return cv2.resize(mask, GRID, interpolation=cv2.INTER_NEAREST)


def area(mask):
    return cv2.countNonZero(mask) if mask is not None else 0


def set_mask(fused, name, mask, mode=None):
    rec = fused.records[name]
    rec["area"] = area(mask)
    if rec["area"] < 8:
        fused.masks.pop(name, None)
        rec.update(area=0, mode="unknown")
    else:
        fused.masks[name] = mask
        if mode is not None:
            rec["mode"] = mode


def gate(fused):
    """Reject unreliable extrapolation before making any temporal context.

    Store the original decision for auditing. Never edit the raw detector mask.
    """
    for name, mask in list(fused.masks.items()):
        rec = fused.records[name]
        strong = fused.baseline.get(name)
        local = fused.raw.get(name)
        score = rec["local_confidence"]
        votes = [s for s in rec["support"] if not s["empty"]]
        q = min((r["weight"] for r in votes), default=0.0)
        agree = rec["bidirectional_iou"] or 0.0
        bilateral = len(votes) == 2 and agree >= 0.35
        rec.update(
            proposal_area=area(mask),
            proposal_mode=rec["mode"],
            propagation_trust=round(
                q * (0.5 + 0.5 * agree) if bilateral else q * 0.5, 6
            ),
        )
        reason = None
        if strong is not None and area(mask) > 1.55 * area(strong):
            if (
                not bilateral
                or agree < 0.60
                or q < 0.28
                or overlap(mask, strong) < 0.32
            ):
                reason = "unsupported_expansion"
        elif strong is None:
            if local is None:
                if not bilateral or q < 0.25 or agree < 0.42:
                    reason = "low_trust_gap"
            elif bilateral:
                if q < 0.24 or (overlap(mask, local) < 0.15 and agree < 0.65):
                    reason = "weak_track_mismatch"
            elif q < 0.29 or score < 0.32:
                reason = "weak_single_direction"
        if reason:
            rec["issues"].append(reason)
            set_mask(fused, name, strong, "local_fallback")


@dataclass
class Observation:
    index: int
    gray: np.ndarray
    color: np.ndarray
    masks: dict
    direct: set
    quality: dict


def observe(index, thumb, fused: Fused):
    """Freeze the uncorrected proposals. Synthesized gaps never vote on later gaps."""
    gate(fused)
    color = cv2.cvtColor(
        cv2.resize(thumb, GRID, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2YCrCb
    )
    masks = {}
    direct = set()
    quality = {}
    for name, m in fused.masks.items():
        rec = fused.records[name]
        if name in fused.baseline:
            direct.add(name)
        elif rec["mode"] != "temporal_vote" or rec["propagation_trust"] < 0.28:
            continue
        masks[name] = grid(m)
        quality[name] = max(rec["local_confidence"], rec["propagation_trust"])
    return Observation(
        index, color[:, :, 0].copy(), color.astype(np.float32), masks, direct, quality
    )


@dataclass
class Motion:
    x: np.ndarray
    y: np.ndarray
    valid: np.ndarray

    def warp(self, m):
        return cv2.remap(m, self.x, self.y, cv2.INTER_NEAREST) & self.valid


def motion(now, source):
    """Backward DIS lookup with photometric rejection and a cut reset."""
    if source is None:
        return None
    if abs(now.index - source.index) != 1:
        raise ValueError("Motion requires adjacent observations")
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    dis.setUseSpatialPropagation(True)
    uv = dis.calc(now.gray, source.gray, None)
    y, x = np.indices(now.gray.shape, np.float32)
    x += uv[..., 0]
    y += uv[..., 1]
    image = cv2.remap(source.gray, x, y, cv2.INTER_LINEAR)
    err = cv2.absdiff(now.gray, image)
    valid = (x >= 0) & (y >= 0) & (x <= GRID[0] - 1) & (y <= GRID[1] - 1) & (err <= 35)
    visible = (now.gray > 18) | (image > 18)
    if np.count_nonzero(valid & visible) < 0.55 * max(1, np.count_nonzero(visible)):
        return None
    return Motion(x, y, valid.astype(np.uint8))


def _large(mask, shape):
    # A smooth boundary for low-resolution motion support. Never upsample IDs.
    field = cv2.GaussianBlur(mask.astype(np.float32), (3, 3), 0.65)
    return (
        cv2.resize(field, shape[::-1], interpolation=cv2.INTER_LINEAR) >= 0.5
    ).astype(np.uint8)


def bridge(fused, now, prev, nxt, past, future):
    """Bracket a dropout with two independent observations, never with memory alone."""
    if past is None or future is None:
        return
    occupied = sum(fused.baseline.values()) if fused.baseline else None
    for name in sorted(prev.masks.keys() & nxt.masks.keys()):
        if name not in prev.direct and name not in nxt.direct:
            continue
        left = past.warp(prev.masks[name])
        right = future.warp(nxt.masks[name])
        agreement = overlap(left, right)
        if agreement < 0.44:
            continue
        common = left & right
        if area(common) < 12:
            continue
        old = fused.masks.get(name)
        rec = fused.records.get(name)
        local = fused.raw.get(name)
        if old is None:
            # At a true dropout, demand native evidence or two strong neighbours.
            if local is None and (
                agreement < 0.62 or name not in prev.direct & nxt.direct
            ):
                continue
            if local is not None and overlap(grid(local), common) < 0.16:
                continue
        elif overlap(grid(old), common) < 0.23:
            continue
        shape = next(iter(fused.raw.values())).shape if fused.raw else fused.shape
        if old is not None:
            # Restore only missed regions, bounded by the two neighbours.
            added = common & (1 - grid(old))
            if area(added) < max(5, 0.025 * area(common)):
                continue
            if area(common) > 1.7 * area(grid(old)):
                continue
        ext = _large(common, shape)
        if occupied is not None:
            ext &= (occupied == 0).astype(np.uint8)
        if old is not None:
            ext &= 1 - old
        if area(ext) < 32:
            continue
        if rec is None:
            rec = fused.records[name] = dict(
                mode="unknown",
                local_confidence=0.0,
                instance_ids=[],
                support=[],
                bidirectional_iou=None,
                issues=[],
                area=0,
            )
        rec.update(
            neighbour_iou=agreement,
            neighbour_frames=[prev.index, nxt.index],
            neighbour_pixels=area(ext),
            neighbour_score=agreement * min(prev.quality[name], nxt.quality[name]),
        )
        rec["issues"].append("adjacent_gap" if old is None else "adjacent_support")
        set_mask(
            fused,
            name,
            ext if old is None else old | ext,
            "adjacent_gap" if old is None else "adjacent_vote",
        )
