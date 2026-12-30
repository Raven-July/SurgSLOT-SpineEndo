"""Validate track semantics before creating any SAM3 prompts."""

from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

from .sam3_geometry import positive_core, shape_mask, valid_source_shapes


def doctor_cores(
    document, height, width, radius=6, *, exclude_index=None, exclude_indices=()
):
    cores = {}
    for index, shape in valid_source_shapes(document):
        if index == exclude_index or index in exclude_indices:
            continue
        flags = shape.get("flags") or {}
        if flags.get("rough") or flags.get("yolo"):
            continue
        mask = shape_mask(shape, height, width)
        core = positive_core(mask, radius)
        if not core.any():
            core = mask
        cores.setdefault(shape["label"], np.zeros_like(mask))
        cores[shape["label"]] |= core
    return cores


def core_intersections(mask, cores):
    area = cv2.countNonZero(mask)
    overlaps = {}
    for label, core in cores.items():
        pixels = cv2.countNonZero(core & mask)
        if pixels:
            overlaps[label] = {
                "pixels": pixels,
                "instance_fraction": pixels / area,
                "core_fraction": pixels / cv2.countNonZero(core),
            }
    return overlaps


def _supported_label(item):
    hits = item["doctor_cores"]
    if len(hits) == 1:
        label, overlap = next(iter(hits.items()))
        if overlap["instance_fraction"] >= 0.1 or overlap["core_fraction"] >= 0.5:
            return label
    return None


def validate_track(history: list[dict], frame_count: int) -> None:
    """One observation per frame. A conflict cannot be voted away by YOLO."""
    track_weights = Counter()
    for item in history:
        item["doctor_support"] = _supported_label(item)
        label = item["mapped_label"]
        if not item["doctor_cores"] or set(item["doctor_cores"]) == {label}:
            track_weights[label] += item["confidence"]
    doctors = {r["doctor_support"] for r in history if r["doctor_support"]}
    track_total = max(sum(track_weights.values()), 1e-9)
    for item in history:
        index = item["frame_index"]
        start = max(0, min(index - 2, frame_count - 5))
        window = [r for r in history if start <= r["frame_index"] < start + 5]
        weights = Counter()
        counts = Counter()
        for row in window:
            hits = row["doctor_cores"]
            label = row["mapped_label"]
            if hits and set(hits) != {label}:
                continue
            weights[label] += row["confidence"]
            counts[label] += 1
        label = item["mapped_label"]
        ratio = weights[label] / max(sum(weights.values()), 1e-9)
        item.update(
            vote_counts=dict(counts),
            vote_weights=dict(weights),
            vote_fraction=ratio,
            track_vote_fraction=track_weights[label] / track_total,
            window_frames=[r["frame_index"] for r in window],
            track_doctor_labels=sorted(doctors),
        )
        hits = item["doctor_cores"]
        if len(hits) > 1:
            reason = "multiple_doctor_cores"
        elif hits and label not in hits:
            reason = "doctor_conflict"
        elif item["doctor_support"] == label:
            reason = "doctor_confirmed"
        elif doctors and doctors != {label}:
            reason = "track_doctor_conflict"
        elif frame_count == 1:
            reason = "single_image_proposal"
        elif counts[label] < min(3, frame_count):
            reason = "insufficient_support"
        elif ratio < 0.7 or (not doctors and item["track_vote_fraction"] < 0.7):
            reason = "uncertain_vote"
        else:
            reason = "track_confirmed"
        item["decision"] = reason
        item["status"] = (
            "accepted"
            if reason
            in {"doctor_confirmed", "track_confirmed", "single_image_proposal"}
            else "review"
        )
