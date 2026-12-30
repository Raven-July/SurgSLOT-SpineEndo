"""Training-free semantic slots. No learned SAVi weights or manual inputs.

Predict geometry with DIS, correct ownership with slot-normalized attention,
then update the visual prototype only from trusted observed support. A slot
represents one semantic class, never an instance identifier.
"""

from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np
from .trust import GRID, area, grid, bridge, set_mask
from .fusion import overlap


@dataclass
class Slot:
    support: np.ndarray
    prototype: np.ndarray
    confidence: float
    last: int


def softmax(scores):
    weights = np.exp(scores - scores.max(axis=0, keepdims=True))
    return weights / weights.sum(axis=0, keepdims=True)


def attention(tokens, query):
    # Scaled YCrCb similarity. Luminance varies more than chroma under scope motion.
    d = (tokens - query) / np.array([55.0, 24.0, 24.0], np.float32)
    return np.exp(-0.5 * (d * d).sum(axis=-1))


def _confidence(fused, name, flat):
    values = np.zeros(len(flat), np.float32)
    for m, c in (fused.instances or {}).get(name, ()):
        np.maximum(values, m.ravel()[flat] * np.float32(c), out=values)
    return values


def ownership(fused, obs, predictions, slots, future_masks):
    """Compete only on contested native pixels. A near tie goes to ignore."""
    masks = fused.masks
    names = sorted(masks)
    ignored = np.zeros(fused.shape, np.uint8)
    fused.ignored = ignored
    shared = sum(masks.values()) > 1 if len(names) > 1 else None
    flat = np.flatnonzero(shared) if shared is not None else np.empty(0, np.int64)
    stats = dict(disputed=len(flat), abstained=0, awarded=0)
    fused.decisions = stats
    if not len(flat):
        return
    h, w = ignored.shape
    y, x = np.divmod(flat, w)
    at = (y * GRID[1] // h, x * GRID[0] // w)
    tokens = obs.color[at]
    scores = np.full((len(names), len(flat)), -1e4, np.float32)
    for j, name in enumerate(names):
        active = masks[name].ravel()[flat] != 0
        if not active.any():
            continue
        rec = fused.records[name]
        local = _confidence(fused, name, flat)
        ref = predictions.get(name)
        fwd = future_masks.get(name)
        confidence = max(
            rec.get("neighbour_score", 0.0), rec.get("propagation_trust", 0.0)
        )
        # One instance cannot lend its high confidence to disjoint instances.
        score = 3.8 * local + (local == 0) * (0.8 + 1.4 * confidence)
        if ref is not None:
            q = slots[name]
            score += 1.45 * q.confidence * ref[at] + 0.70 * attention(
                tokens, q.prototype
            )
        if fwd is not None:
            score += 0.95 * fwd[at]
        if rec.get("mode") in ("temporal_vote", "adjacent_vote"):
            score += 0.45 * rec.get("propagation_trust", 0.0)
        scores[j, active] = score[active]
    weights = softmax(scores)
    top = np.argmax(weights, axis=0)
    ordered = np.partition(weights, -2, axis=0)
    unsure = (ordered[-1] < 0.57) | ((ordered[-1] - ordered[-2]) < 0.15)
    ignored.ravel()[flat[unsure]] = 1
    stats.update(abstained=int(unsure.sum()), awarded=int((~unsure).sum()))
    # Scores and winners have all been computed before modifying any class.
    for j, name in enumerate(names):
        mask = masks[name]
        hit = mask.ravel()[flat] != 0
        n = int(hit.sum())
        if not n:
            continue
        win = hit & (top == j) & ~unsure
        resolved = mask.copy()
        resolved.ravel()[flat] = win
        rec = fused.records[name]
        rec.update(
            contested=n,
            awarded=int(win.sum()),
            uncertain=int((hit & unsure).sum()),
            mean_attention=float(weights[j, hit].mean()),
        )
        if n > max(32, 0.10 * area(mask)):
            rec["issues"].append("large_competition")
            fused.conflicts.append(
                dict(
                    label=name,
                    overlap_pixels=n,
                    stage="competition",
                    action="review",
                    unresolved=rec["uncertain"],
                )
            )
        set_mask(fused, name, resolved)


class SlotBank:
    """Per-video state. Motion and neighbouring detections are external observations."""

    def __init__(self):
        self.states = {}
        self.previous = None

    def correct(self, fused, obs, nxt, past, future):
        if self.previous is not None and self.previous.index + 1 != obs.index:
            raise ValueError("State cannot skip frames or be reused across clips")
        if past is None:
            self.states.clear()
        predicted = {k: past.warp(s.support) for k, s in self.states.items()}
        future_masks = (
            {k: future.warp(m) for k, m in nxt.masks.items()}
            if future is not None
            else {}
        )
        bridge(fused, obs, self.previous, nxt, past, future)
        # Weak visibility can be maintained using the predicted state and a
        # matching current detection. Memory never generates an object by itself.
        for name in sorted((predicted.keys() & fused.raw.keys()) - fused.masks.keys()):
            state = self.states[name]
            rec = fused.records[name]
            local = fused.raw[name]
            ref = predicted[name]
            if state.last != obs.index - 1 or state.confidence < 0.50:
                continue
            if rec["local_confidence"] < 0.30 or overlap(grid(local), ref) < 0.40:
                continue
            if name not in future_masks and rec.get("bidirectional_iou") == 0:
                continue
            mask = local & cv2.resize(
                ref, fused.shape[::-1], interpolation=cv2.INTER_NEAREST
            )
            for other, strong in fused.baseline.items():
                if other != name:
                    mask &= 1 - strong
            if area(mask) >= 32:
                rec["slot_source"] = state.last
                rec["issues"].append("weak_slot_support")
                set_mask(fused, name, mask, "slot_supported")
        for row in fused.conflicts:
            row["stage"] = "proposal"
        ownership(fused, obs, predicted, self.states, future_masks)
        fused.decisions.update(
            prior_count=len(predicted), cut=self.previous is not None and past is None
        )
        self._update(fused, obs, predicted)
        self.previous = obs
        return fused

    def _update(self, fused, obs, predicted):
        updated = {}
        for name, ref in predicted.items():
            old = self.states[name]
            if obs.index - old.last <= 2 and area(ref):
                updated[name] = Slot(
                    ref, old.prototype, old.confidence * 0.65, old.last
                )
        for name in sorted(fused.masks.keys() & obs.masks.keys()):
            rec = fused.records[name]
            # Intersect with the original observed pixels so additions cannot
            # teach the recurrent appearance model or seed a second extension.
            visible = grid(fused.masks[name]) & obs.masks[name]
            if area(visible) < 4:
                continue
            old = self.states.get(name)
            seen = obs.quality[name]
            tokens = obs.color[visible != 0]
            if old is None or overlap(visible, predicted[name]) < 0.10:
                if name not in obs.direct:
                    continue
                prototype = tokens.mean(axis=0)
                gain = 1.0
                updated[name] = Slot(visible, prototype, seen, obs.index)
            else:
                w = attention(tokens, old.prototype) + 0.10
                measured = (w[:, None] * tokens).sum(axis=0) / w.sum()
                alignment = overlap(visible, predicted[name])
                gain = min(0.55, 0.10 + 0.45 * seen * alignment)
                prototype = old.prototype + gain * (measured - old.prototype)
                updated[name] = Slot(
                    visible,
                    prototype,
                    (1 - gain) * old.confidence + gain * seen,
                    obs.index,
                )
                rec["prior_frame"] = old.last
                rec["motion_iou"] = alignment
            rec["update_gate"] = gain
        self.states = updated
