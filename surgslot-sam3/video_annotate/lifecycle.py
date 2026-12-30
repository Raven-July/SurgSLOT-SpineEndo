"""Offline track segments. Unseen frames are not evidence of continued life."""

from __future__ import annotations

from itertools import combinations

import cv2

from .conflicts import LAYERED


def mark_competitors(detections):
    """Competing classifications of almost the same pixels are not two witnesses."""
    for left, right in combinations(detections, 2):
        a, b = left.audit, right.audit
        if (
            a["mapped_label"] == b["mapped_label"]
            or {a["mapped_label"], b["mapped_label"]} & LAYERED
        ):
            continue
        intersection = cv2.countNonZero(left.mask & right.mask)
        overlap = intersection / max(
            1, a["mask_pixels"] + b["mask_pixels"] - intersection
        )
        if overlap < 0.85:
            continue
        for row, other in ((a, b), (b, a)):
            row.setdefault("competing_instances", []).append(
                dict(
                    instance_id=other["instance_id"],
                    label=other["mapped_label"],
                    confidence=other["confidence"],
                    iou=overlap,
                )
            )


def hold_competitors(history):
    """Bridge at most two missing rival detections inside one physical segment."""
    last = {}
    for pos, row in enumerate(history):
        for rival in row.get("competing_instances", []):
            key = (row["segment_id"], rival["label"])
            start = last.get(key, pos)
            last[key] = pos
            if row["frame_index"] - history[start]["frame_index"] > 3:
                start = pos
            for other in history[start : pos + 1]:
                # A single image has no temporal admission. Its proposals are
                # already review-only, and should stay visible for inspection.
                if other["decision"] in {"doctor_confirmed", "single_image_proposal"}:
                    continue
                other["competition"] = dict(
                    label=rival["label"],
                    span=[history[start]["frame_index"], row["frame_index"]],
                )
                if other["status"] == "accepted":
                    other.update(
                        prior_decision=other["decision"],
                        decision="competing_semantics",
                        lifecycle="unknown",
                        status="review",
                    )


def segment_track(history, frame_count):
    """Retain physical identity but reset memory at a switch or unstable match."""
    segments = []
    previous = None
    for row in history:
        link = row.get("association")
        reason = None
        if previous is None:
            reason = "birth"
        elif row.get("label_switch"):
            reason = "class_switch"
        elif link and (
            link["appearance"] < 0.4
            or link["motion_iou"] < 0.3
            or max(row["mask_pixels"], previous["mask_pixels"])
            > 2 * min(row["mask_pixels"], previous["mask_pixels"])
        ):
            reason = "unstable_match"
        if reason:
            segments.append([])
            row["segment_start"] = reason
        segments[-1].append(row)
        previous = row
    for segment_id, rows in enumerate(segments):
        for row in rows:
            row["segment_id"] = segment_id
            if row["status"] == "accepted" and row["decision"] == "track_confirmed":
                # Confirmation cannot borrow old votes across a segment reset.
                support = [
                    r
                    for r in rows
                    if r["frame_index"] in row["window_frames"]
                    and not (set(r["doctor_cores"]) - {row["mapped_label"]})
                ]
                if len(support) < min(3, frame_count):
                    row.update(status="review", decision="unconfirmed_segment")
            row["lifecycle"] = "confirmed" if row["status"] == "accepted" else "unknown"
        last = rows[-1]
        last["segment_end"] = (
            "restart"
            if segment_id + 1 < len(segments)
            else "sequence_end" if last["frame_index"] == frame_count - 1 else "lost"
        )
    hold_competitors(history)


def validate_gap(samples, info, mask, threshold):
    """A gap may only use the intersection of two independently supported paths."""
    if 0 in samples:
        info["support"] = "local"
        return mask
    if (
        set(samples) != {-1, 1}
        or info["bidirectional_iou"] < 0.7
        or any(s.details["presence"] < 0.75 for s in samples.values())
    ):
        info["support"] = "unknown"
        info["issues"].append("unverified_gap")
        return mask * 0
    for sample in samples.values():
        mask &= sample.probability > threshold * 255
    info["support"] = "bridged" if mask.any() else "unknown"
    return mask
