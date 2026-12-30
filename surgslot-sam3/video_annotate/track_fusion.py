"""Fuse refined detector tracks separately from the doctor's SAM3 stream."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .prompts import prediction_path
from .lifecycle import validate_gap
from .conflicts import LAYERED
from .sam3_geometry import components, mask_shapes, shape_mask
from .semantics import core_intersections, doctor_cores


@dataclass
class Sample:
    probability: np.ndarray
    details: dict


def index_tracks(tasks, records):
    """Select the nearest successful anchor on each side after refinement."""
    accepted = {(r["frame"], r["shape_index"]) for r in records if r["accepted"]}
    entries = defaultdict(lambda: defaultdict(dict))
    for task in tasks:
        if task.get("source") != "yolo":
            continue
        anchor = task["anchor"]
        indices = [i for i in task["refine"] if (anchor, i) in accepted]
        if not indices:
            continue
        task = dict(task, accepted=indices)
        key = task["track_id"], task["label"]
        entries[anchor][key][0] = task
        for span in task["spans"]:
            step = -1 if span["reverse"] else 1
            for index in range(anchor + step, span["end"] + step, step):
                sides = entries[index][key]
                if step not in sides or (
                    abs(index - anchor) < abs(index - sides[step]["anchor"])
                ):
                    sides[step] = task
    return entries


def read_samples(work, index, sides):
    samples = {}
    for direction, task in sides.items():
        anchor = task["anchor"]
        distance = abs(index - anchor)
        presence = None
        if direction == 0:
            probability = None
            for i in task["accepted"]:
                path = Path(work) / f"refined_{index:05d}_{i:05d}.npz"
                with np.load(path) as data:
                    value = data["mask"] * 255
                probability = (
                    value if probability is None else np.maximum(probability, value)
                )
        else:
            with np.load(prediction_path(work, task, direction < 0, index)) as data:
                probability = data["probability"]
                presence = float(data["presence"])
        samples[direction] = Sample(
            probability,
            {
                "frame_index": anchor,
                "segment_id": task.get("segment_id"),
                "instance_id": task["instance_id"],
                "distance": distance,
                "confidence": task["confidence"],
                "presence": presence,
                "weight": task["confidence"] / (1 + distance),
            },
        )
    return samples


def mask_iou(left, right):
    union = cv2.countNonZero(left | right)
    return cv2.countNonZero(left & right) / union if union else 1.0


def compare_samples(samples, args):
    masks = {
        side: (s.probability > args.mask_threshold * 255).astype(np.uint8)
        for side, s in samples.items()
    }
    issues = []
    iou = None
    if -1 in masks and 1 in masks:
        iou = mask_iou(masks[-1], masks[1])
        if iou < args.disagreement_iou:
            issues.append("direction_disagreement")
    if 0 in masks:
        area = cv2.countNonZero(masks[0])
        for side in (-1, 1):
            if side not in masks:
                continue
            predicted = cv2.countNonZero(masks[side])
            if predicted > 2 * area or predicted * 2 < area:
                issues.append("area_change")
            if mask_iou(masks[0], masks[side]) < args.disagreement_iou:
                issues.append("local_drift")
    total = sum(s.details["weight"] for s in samples.values())
    probability = sum(
        s.probability.astype(np.float32) * s.details["weight"] for s in samples.values()
    ) / max(total * 255, 1e-9)
    mask = (probability > args.mask_threshold).astype(np.uint8)
    if "direction_disagreement" in issues:
        # The disputed part stays unknown until reviewed.
        mask &= masks[-1] & masks[1]
    elif "local_drift" in issues:
        mask &= masks[0]
    return mask, {
        "anchors": [s.details for s in samples.values()],
        "bidirectional_iou": iou,
        "issues": sorted(set(issues)),
        "fusion_score": float(probability[mask > 0].mean()) if mask.any() else 0.0,
    }


def _guard_growth(mask, label, samples, info, doctor_masks, image, args):
    """Require independent support for growth during saturation or a stream conflict."""
    if label in LAYERED or not mask.any():
        return mask
    area = cv2.countNonZero(mask)
    own = doctor_masks.get(label)
    new = mask if own is None else mask & (1 - own)
    for other, reference in doctor_masks.items():
        if other == label or other in LAYERED:
            continue
        conflict = cv2.countNonZero(reference & new)
        if conflict >= 0.5 * area:
            info.update(conflicting_stream=other, conflict_pixels=conflict)
            info["issues"].append("propagated_class_conflict")
            return np.zeros_like(mask)
    paired = 1 in samples and -1 in samples
    if paired:
        left, right = [
            (samples[k].probability > args.mask_threshold * 255).astype(np.uint8)
            for k in (1, -1)
        ]
        # A tiny detached artifact must be visible on at least one adjacent path.
        count, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
        for i in range(1, count):
            if stats[i, cv2.CC_STAT_AREA] >= 0.002 * area:
                continue
            part = ids == i
            if not (left[part] | right[part]).any():
                mask[part] = 0
                info["issues"].append("unsupported_island")
    if image is None:
        return mask
    bright = cv2.inRange(image, (235, 235, 235), (255, 255, 255))
    fraction = cv2.countNonZero(bright & mask) / area
    if fraction < 0.05:
        return mask
    info["highlight_fraction"] = fraction
    if own is not None and (own & mask).any():
        # The independent doctor stream survives intact in the baseline.
        mask &= own
    elif (
        paired
        and info["bidirectional_iou"] >= 0.7
        and all(samples[k].details["presence"] >= 0.75 for k in (1, -1))
    ):
        mask &= left & right
    elif 0 in samples and len(samples) > 1:
        # A short-lived reflection is not a negative mask. Keep the region
        # supported by a nearby path, withholding its unverified extension.
        support = np.zeros_like(mask)
        for k, s in samples.items():
            if k and s.details["presence"] >= 0.75:
                support |= (s.probability > args.mask_threshold * 255).astype(np.uint8)
        mask &= support
    info["held_glare_pixels"] = area - cv2.countNonZero(mask)
    if info["held_glare_pixels"]:
        info["issues"].append("glare_growth_held")
    return mask


def supplement_frame(
    document, original, masks, tracks, index, work, args, *, image=None
):
    """Only add supported pixels. Never use detector polygons as manual baseline."""
    if not tracks:
        return [], set()
    cores = doctor_cores(original, args.height, args.width, args.core_radius)
    doctor_masks = dict(masks)
    changes, reports = set(), []
    for (track_id, label), sides in sorted(tracks.items()):
        samples = read_samples(work, index, sides)
        mask, info = compare_samples(samples, args)
        mask = validate_gap(samples, info, mask, args.mask_threshold)
        correction = Path(work) / "repairs" / f"accepted_{index}_{track_id}_{label}.npz"
        if correction.exists():
            with np.load(correction) as data:
                mask = data["mask"]
                info["correction_iou"] = float(data["score"])
        elif (
            label not in cores
            and 0 in samples
            and len(samples) > 1
            and "local_drift" in info["issues"]
            and not any(
                mask_iou(
                    (samples[0].probability > args.mask_threshold * 255).astype(
                        np.uint8
                    ),
                    (s.probability > args.mask_threshold * 255).astype(np.uint8),
                )
                >= args.disagreement_iou
                for side, s in samples.items()
                if side
            )
        ):
            info["support"] = "unknown"
            info["issues"].append("unverified_local")
            mask.fill(0)
        info.update(track_id=track_id, label=label, added_pixels=0)
        reports.append(info)
        mask = _guard_growth(mask, label, samples, info, doctor_masks, image, args)
        if not mask.any():
            continue
        conflicts = set(core_intersections(mask, cores)) - {label}
        if conflicts:
            info["issues"].append("doctor_core_conflict")
            info["conflicting_labels"] = sorted(conflicts)
            continue
        if label in doctor_masks:
            matched = [
                part for part in components(doctor_masks[label]) if (part & mask).any()
            ]
            if matched:
                agreement = mask_iou(mask, np.bitwise_or.reduce(matched))
                info["doctor_stream_iou"] = agreement
                if agreement < args.disagreement_iou:
                    info["issues"].append("source_disagreement")
                    continue
        if label in masks:
            mask &= 1 - masks[label]
        polygons, holes = mask_shapes(
            mask,
            label,
            args.min_area,
            0,
            {
                "automatic": True,
                "yolo": True,
                "refined": 0 in sides,
                "source": "yolo" if 0 in sides else "sam3_propagation",
                "needs_review": True,
            },
        )
        info["holes_split"] = holes
        for polygon in polygons:
            polygon["source"] = {
                "type": "sam3",
                "origin": "yolo",
                "track_id": track_id,
                "anchors": info["anchors"],
                "score": info.get("correction_iou", info["fusion_score"]),
                "reprompted": "correction_iou" in info,
            }
            drawn = shape_mask(polygon, args.height, args.width)
            if set(core_intersections(drawn, cores)) - {label}:
                info["issues"].append("polygon_core_conflict")
                continue
            document["shapes"].append(polygon)
            changes.add(label)
            info["added_pixels"] += cv2.countNonZero(drawn)
            masks[label] = masks.get(label, np.zeros_like(mask)) | drawn
    return reports, changes
