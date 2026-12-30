"""Select independent, nearby manual anchors for reviewing a detector discrepancy."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .prompts import manual_document, prediction_path
from .sam3_geometry import shape_mask, valid_source_shapes
from .track_fusion import mask_iou
from .types import YoloFrameResult, YoloInstance


@dataclass(frozen=True)
class Check:
    frame: int
    track_id: int
    label: str
    instance: YoloInstance
    kind: str
    sources: tuple[tuple[int, int, str], ...]
    context: dict = field(default_factory=dict)


@dataclass
class Consensus:
    report: dict
    detector: np.ndarray
    intersection: np.ndarray
    union: np.ndarray


def _bracket(row, history, excluded):
    """Require strong same-track manual support on both sides, within three frames."""
    center, label = row["frame_index"], row["mapped_label"]
    indices = []
    for step in (-1, 1):
        for distance in range(1, 4):
            index = center + step * distance
            other = history.get(index)
            if not other:
                continue
            if other["mapped_label"] != label or other.get("label_switch"):
                break
            if (index, label) in excluded:
                continue
            hit = other.get("doctor_cores", {}).get(label, {})
            if (
                hit.get("instance_fraction", 0) >= 0.6
                and hit.get("core_fraction", 0) >= 0.75
            ):
                indices.append(index)
                break
    return indices if len(indices) == 2 else []


def _discrepancy(row, document, doctors):
    label = row["mapped_label"]
    hits = row.get("doctor_cores", {})
    if (
        not label
        or label in {"blood vessel", "bubble"}
        or row.get("label_switch")
        or row.get("competition")
        or row["confidence"] < 0.8
    ):
        return None
    if doctors - {label}:
        return None
    shapes = [s for _, s in valid_source_shapes(manual_document(document))]
    if not shapes:
        return None
    own = [s for s in shapes if s["label"] == label]
    if not own:
        return "class_conflict" if hits else "missing_label"
    if any(locked(s) for s in own):
        return None
    overlap = hits.get(label, {})
    matched = overlap.get("instance_fraction", 0)
    covered = overlap.get("core_fraction", 0)
    if len(own) > 1 and matched >= 0.6 and 0 < covered < 0.8:
        return "extra_region"
    if 0.2 <= matched < 0.7 and covered >= 0.85:
        return "incomplete_boundary"
    return None


def locked(shape):
    flags = shape.get("flags") or {}
    return any(flags.get(k) for k in ("preserve", "no_refine", "rough"))


def _stream(task, target):
    """Reuse a prediction when available. Review spans never feed normal fusion."""
    anchor = task["anchor"]
    reverse = target < anchor
    for key, stream in (
        ("spans", "prediction"),
        ("temporal_spans", "temporal"),
        ("review_spans", "review"),
    ):
        for span in task.get(key, []):
            if span["reverse"] == reverse and abs(span["end"] - anchor) >= abs(
                target - anchor
            ):
                return stream
    task.setdefault("review_spans", []).append({"reverse": reverse, "end": target})
    return "review"


def _context(row, anchors, history, documents):
    """Keep correlated observations together. Never count the target as a witness."""
    label, center = row["mapped_label"], row["frame_index"]
    left, right = anchors
    nearby = [r for i, r in history.items() if i != center and abs(i - center) <= 3]
    same = [
        r
        for r in nearby
        if r["mapped_label"] == label
        and r.get("source_label") == row.get("source_label")
    ]
    links = [
        r.get("association") or {} for i, r in history.items() if left < i <= right
    ]
    sizes = [r.get("mask_pixels", 0) for i, r in history.items() if left <= i <= right]
    witnesses = []
    for i in anchors:
        hit = history[i]["doctor_cores"][label]
        shapes = [
            s
            for _, s in valid_source_shapes(manual_document(documents[i]))
            if s["label"] == label
        ]
        witnesses.append(
            dict(
                frame_index=i,
                confidence=history[i]["confidence"],
                instance_fraction=hit["instance_fraction"],
                core_fraction=hit["core_fraction"],
                clean=bool(shapes)
                and not history[i].get("competition")
                and not any(
                    locked(s) or (s.get("flags") or {}).get("automatic") for s in shapes
                ),
            )
        )
    return dict(
        witnesses=witnesses,
        support_frames=[r["frame_index"] for r in same],
        semantic_fraction=sum(r["confidence"] for r in same)
        / max(1e-9, sum(r["confidence"] for r in nearby)),
        min_motion_iou=min(x.get("motion_iou", 0) for x in links),
        min_appearance=min(x.get("appearance", 0) for x in links),
        max_gap=max(x.get("frame_gap", 99) for x in links),
        area_ratio=max(sizes) / min(sizes) if min(sizes) > 0 else None,
    )


def plan_checks(
    documents: list[dict],
    predictions: list[YoloFrameResult],
    tasks: list[dict],
    *,
    auto=False,
    excluded=(),
) -> dict[int, list[Check]]:
    if not predictions:
        return {}
    if len(documents) != len(predictions):
        raise ValueError("Detector review frame count mismatch")
    history = defaultdict(dict)
    for i, doc in enumerate(documents):
        for row in doc.get("surgslot_input_evidence", {}).get("yolo", []):
            if row.get("track_id") is not None:
                history[row["track_id"]][i] = row
    lookup = {
        (t["anchor"], t["label"]): t for t in tasks if t.get("source") == "manual"
    }
    checks = defaultdict(list)
    for track_id, observations in history.items():
        for i, row in observations.items():
            doctors = set(row.get("track_doctor_labels", []))
            if auto and row.get("doctor_support") != row["mapped_label"]:
                doctors = {
                    r["doctor_support"]
                    for j, r in observations.items()
                    if i != j and r.get("doctor_support")
                }
            kind = _discrepancy(row, documents[i], doctors)
            if not kind:
                continue
            label = row["mapped_label"]
            anchors = _bracket(row, observations, excluded)
            if not anchors or any((j, label) not in lookup for j in anchors):
                continue
            instances = [
                ins
                for ins in predictions[i].instances
                if ins.mapped_label == label and ins.confidence >= row["threshold"]
            ]
            if len(instances) != 1 or instances[0].instance_id != row["instance_id"]:
                continue
            sources = tuple(
                (j, lookup[j, label]["id"], _stream(lookup[j, label], i))
                for j in anchors
            )
            context = _context(row, anchors, observations, documents)
            checks[i].append(
                Check(i, track_id, label, instances[0], kind, sources, context)
            )
    return dict(checks)


def detector_mask(check: Check, size):
    detector = np.zeros(size, np.uint8)
    for polygon in check.instance.polygons:
        if len(polygon) >= 3:
            detector |= shape_mask({"points": polygon}, *detector.shape)
    return detector


def assess(check: Check, image: np.ndarray, work: Path, args) -> Consensus:
    """Require two independent SAM3 paths and measure overlap with the raw detection."""
    detector = detector_mask(check, image.shape[:2])
    anchors, masks = [], []
    for j, task_id, stream in check.sources:
        path = prediction_path(
            work, {"id": task_id}, j > check.frame, check.frame, stream
        )
        with np.load(path) as data:
            masks.append(
                (data["probability"] > args.mask_threshold * 255).astype(np.uint8)
            )
            anchors.append(
                {
                    "frame_index": j,
                    "task_id": task_id,
                    "distance": abs(j - check.frame),
                    "presence": float(data["presence"]),
                    "stream": stream,
                }
            )
    left, right = masks
    common = left & right
    agreement = mask_iou(left, right)
    overlap = mask_iou(common, detector)
    supported = (
        all(a["presence"] >= args.presence_threshold for a in anchors)
        and common.any()
        and agreement >= 0.7
        and overlap >= 0.65
    )
    report = dict(
        frame_index=check.frame,
        track_id=check.track_id,
        label=check.label,
        instance_id=check.instance.instance_id,
        confidence=check.instance.confidence,
        issue=check.kind,
        anchors=anchors,
        track_context=check.context,
        bidirectional_iou=agreement,
        detector_intersection_iou=overlap,
        corroborated=bool(supported),
        action="review_only",
        needs_review=True,
    )
    return Consensus(report, detector, common, left | right)


def highlights(image):
    """Near-white saturation indicates uncertainty, never a semantic label."""
    return (cv2.inRange(image, (235, 235, 235), (255, 255, 255)) > 0).astype(np.uint8)


def glare_limits(results, originals, image):
    """In a disputed highlight, constrain spatial completion to confirmed pixels."""
    limits = {}
    for result in results:
        info = result.report
        if info["issue"] != "incomplete_boundary":
            continue
        source = originals.get(info["label"])
        if source is None:
            continue
        bright = highlights(image) & result.detector & (1 - source)
        count = cv2.countNonZero(bright)
        info["highlight_pixels_outside_manual"] = count
        if count < 0.05 * cv2.countNonZero(result.detector):
            continue
        info["strong_reflection"] = True
        limits[info["track_id"]] = (
            result.intersection if info["corroborated"] else np.zeros_like(source)
        )
    return limits
