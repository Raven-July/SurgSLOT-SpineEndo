"""Conservative offline correction of short class reversals in blind pseudo-labels.

All four votes come from immutable proposals. A correction never becomes a vote.
A label must be observed on both sides of the current frame. Zero means no
assignment, 255 means abstention. Neither is a semantic category.
"""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from .metrics import LABELS

GRID = (480, 270)
IGNORE = 255
PROTECT = {"bone", "bubble", "disc", "retractor"}
INVALID = 254


@dataclass(frozen=True)
class Sample:
    index: int
    pixels: np.ndarray
    gray: np.ndarray
    image: np.ndarray
    doc: dict

    @property
    def evidence(self):
        return self.doc["surgslot"]["evidence"]


@dataclass(frozen=True)
class Link:
    xy: np.ndarray
    valid: np.ndarray

    def read(self, values, border=INVALID):
        result = cv2.remap(values, self.xy, None, cv2.INTER_NEAREST, borderValue=border)
        result[~self.valid] = border
        return result


def _checked(here, there, forward, backward):
    h, w = here.shape
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    xy = forward + np.stack([x, y], axis=-1)
    residual = forward + cv2.remap(backward, xy, None, cv2.INTER_LINEAR)
    target = cv2.remap(there, xy, None, cv2.INTER_LINEAR)
    valid = (
        (xy[..., 0] >= 0)
        & (xy[..., 0] <= w - 1)
        & (xy[..., 1] >= 0)
        & (xy[..., 1] <= h - 1)
    )
    valid &= np.sum(residual**2, axis=-1) <= 2.0**2
    valid &= cv2.absdiff(here, target) <= 30
    visible = (here > 18) | (target > 18)
    if np.count_nonzero(visible & valid) < max(1, 0.52 * np.count_nonzero(visible)):
        return None
    return Link(xy, valid)


def connect(a: Sample, b: Sample):
    if a.index + 1 != b.index:
        raise ValueError("Only adjacent frames may be connected")
    if b.doc["surgslot"]["slot_decisions"]["cut"]:
        return None, None
    estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    f = estimator.calc(a.gray, b.gray, None)
    g = estimator.calc(b.gray, a.gray, None)
    left = _checked(a.gray, b.gray, f, g)
    right = _checked(b.gray, a.gray, g, f)
    if left is None or right is None:
        return None, None
    return left, right


def _observe(source, links):
    values = cv2.resize(source.pixels, GRID, interpolation=cv2.INTER_NEAREST_EXACT)
    for link in reversed(links):
        values = link.read(values)
    return values


def aligned(center, frames, pairs):
    """Pull immediate and second neighbours through checked adjacent motion."""
    votes = {}
    for direction in (-1, 1):
        path = []
        for depth in [1, 2]:
            j = center + depth * direction
            if j not in frames:
                break
            key = min(j, j - direction)
            edge = pairs[key][0 if direction == 1 else 1]
            if edge is None:
                break
            path.append(edge)
            votes[direction * depth] = (_observe(frames[j], path), frames[j])
    return votes


def reliable(rec):
    return rec.get("local_confidence", 0) >= 0.78 or (
        (rec.get("bidirectional_iou") or 0) >= 0.60
        and rec.get("propagation_trust", 0) >= 0.30
    )


def _support(binary, shape):
    # Coarse flow proposes only interiors. Native silhouettes stay untouched
    # wherever the motion-aligned vote is ambiguous.
    field = cv2.GaussianBlur(binary.astype(np.float32), (3, 3), 0.65)
    return cv2.resize(field, shape[::-1], interpolation=cv2.INTER_LINEAR) > 0.60


def _votes(k, name, votes):
    near = (votes[-1][0] == k) & (votes[1][0] == k)
    if np.count_nonzero(near) < 8:
        return None
    count = np.zeros_like(near, np.uint8)
    sources = []
    for v, s in votes.values():
        if name in s.evidence and s.evidence[name]["area"]:
            count += v == k
            sources.append(s.index)
    return near, count, sorted(sources)


def correct(sample: Sample, votes):
    """Change only observed, bracketed events. Never overwrite input abstentions."""
    old = sample.pixels
    out = old.copy()
    actions = {}
    if -1 not in votes or 1 not in votes:
        return out, actions
    grid = cv2.resize(old, GRID, interpolation=cv2.INTER_NEAREST_EXACT)
    safe = np.zeros(256, bool)
    for k, name in enumerate(LABELS, 1):
        rec = sample.evidence.get(name, {})
        safe[k] = name not in PROTECT and not reliable(rec)
    # A flip requires agreement at t-1 and t+1, plus an outer observation.
    # Never change a high confidence, bidirectionally supported or protected class.
    for k, name in enumerate(LABELS, 1):
        info = _votes(k, name, votes)
        if info is None:
            continue
        near, count, sources = info
        rec = sample.evidence.get(name, {})
        seen = rec.get("area", 0) > 0
        # With only three frames, allow recovery inside a current weak detection.
        local = rec.get("local_confidence", 0)
        both_strong = all(
            votes[j][1].evidence[name]["local_confidence"] >= 0.5 for j in (-1, 1)
        )
        if not seen and not both_strong and local < 0.25:
            continue
        strong = near & (count >= 3)
        weak = near if not seen and local >= 0.25 and both_strong else strong
        allowed = ((grid == 0) & weak) | (safe[grid] & strong & (grid != k))
        if np.count_nonzero(allowed) < 6:
            continue
        # Select native background and disagreement pixels separately; a weak
        # two-sided fill cannot leak into an existing rival at a coarse border.
        add = np.zeros(old.shape, bool)
        change = np.zeros(old.shape, bool)
        if np.any((grid == 0) & weak):
            add = _support(weak, old.shape) & (old == 0)
        if np.any(safe[grid] & strong & (grid != k)):
            change = _support(strong, old.shape) & (old != k) & safe[old]
        if rec.get("area", 0) > 0:
            # Prevent a small native trace from expanding into a giant mask.
            if int(np.count_nonzero(add | change)) > max(256, rec["area"] * 1.25):
                continue
        if np.count_nonzero(add | change) < 32:
            continue
        if np.any((add | change) & (out != old)):
            raise RuntimeError("Non-exclusive motion support")
        out[add | change] = k
        actions[name] = dict(
            sources=sources, filled=int(add.sum()), reassigned=int(change.sum())
        )
    # Flag isolated low-trust flashes only when both immediate observations
    # disagree, wider context contains no instance and motion is dependable.
    if len(votes) == 4:
        valid = (votes[-1][0] < IGNORE - 1) & (votes[1][0] < IGNORE - 1)
        for k, name in enumerate(LABELS, 1):
            rec = sample.evidence.get(name, {})
            if (
                not safe[k]
                or not rec.get("area")
                or rec["local_confidence"] >= 0.68
                or rec.get("mode")
                not in {"local_fallback", "local_supported", "slot_supported"}
                or any(
                    s.evidence.get(name, {}).get("area", 0) for v, s in votes.values()
                )
            ):
                continue
            here = grid == k
            n = int(here.sum())
            if (
                n < 8
                or np.count_nonzero(valid & here) < 0.75 * n
                or rec["area"] > 0.04 * old.size
            ):
                continue
            remove = (old == k) & (out == k)
            # Do not blank an otherwise nonempty frame.
            if not np.any((out != k) & (out > 0) & (out < IGNORE)):
                continue
            number = int(remove.sum())
            if number:
                out[remove] = IGNORE
                actions[name] = dict(
                    sources=sorted(s.index for v, s in votes.values()), withheld=number
                )
    return out, actions
