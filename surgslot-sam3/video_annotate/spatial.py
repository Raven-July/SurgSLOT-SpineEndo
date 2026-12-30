"""Local completion only. Detector bounds never enter the anchor stream."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .prompts import is_yolo
from .sam3_geometry import mask_shapes, shape_mask, valid_source_shapes
from .semantics import doctor_cores


def spatial_support(item, history, count):
    if item.get("decision") != "multiple_doctor_cores" or item["label_switch"]:
        return None
    label = item["mapped_label"]
    if label in {"bubble", "blood vessel"}:
        return None
    if item["doctor_cores"].get(label, {}).get("instance_fraction", 0) < 0.1:
        return None
    if set(item["track_doctor_labels"]) - {label}:
        return None
    start = max(0, min(item["frame_index"] - 2, count - 5))
    nearby = [r for r in history if start <= r["frame_index"] < start + 5]
    same = [
        r for r in nearby if r["mapped_label"] == label and label in r["doctor_cores"]
    ]
    fraction = sum(r["confidence"] for r in same) / max(
        1e-9, sum(r["confidence"] for r in nearby)
    )
    if len(same) < 3 or fraction < 0.7:
        return None
    return {
        "support_frames": [r["frame_index"] for r in same],
        "weight_fraction": fraction,
    }


def _connected(mask, support):
    n, ids = cv2.connectedComponents(mask)
    keep = np.zeros(n, np.uint8)
    keep[ids[support > 0]] = 1
    keep[0] = 0
    return keep[ids]


def split_region(document, label, points, cores, args):
    """Confine geometry to one doctor class and exclude every foreign positive."""
    if label not in cores:
        return None
    source = np.zeros_like(cores[label])
    foreign = np.zeros_like(source)
    for _, shape in valid_source_shapes(document):
        if is_yolo(shape):
            continue
        if shape["label"] != label:
            foreign |= shape_mask(shape, *source.shape)
            continue
        flags = shape.get("flags") or {}
        if flags.get("preserve") or flags.get("no_refine") or flags.get("rough"):
            return None
        source |= shape_mask(shape, *source.shape)
    bound = np.zeros_like(source)
    for polygon in points:
        if len(polygon) >= 3:
            bound |= shape_mask({"points": polygon}, *source.shape)
    distance = cv2.distanceTransform(1 - source, cv2.DIST_L2, 5)
    bound &= (distance <= 3 * args.max_expand_px).astype(np.uint8)
    bound &= 1 - foreign
    region = _connected(bound, cores[label])
    if cv2.countNonZero(region & (1 - source)) < args.min_component_area:
        return None
    return region


def generate_spatial(predictor, state, task, document, work, args, refine):
    """Prompt a separate single-frame decode, never add its mask to memory."""
    if task.get("source") != "manual" or state is None:
        return []
    label = task["label"]
    items = [
        row
        for row in document.get("surgslot_input_evidence", {}).get("yolo", [])
        if row.get("spatial") and row["mapped_label"] == label
    ]
    if not items:
        return []
    cores = doctor_cores(document, args.height, args.width, args.core_radius)
    records = []
    for item in items:
        record = {
            "frame_index": task["anchor"],
            "label": label,
            "track_id": item["track_id"],
            "instance_id": item["instance_id"],
            "confidence": item["confidence"],
            "support_frames": item["spatial"]["support_frames"],
            "accepted": False,
            "reason": "no_safe_region",
            "added_pixels": 0,
        }
        records.append(record)
        region = split_region(document, label, item["spatial"]["polygons"], cores, args)
        if region is None:
            continue
        shape = {
            "label": label,
            "flags": {"yolo": True, "rough": True, "spatial_only": True},
        }
        candidate, result = refine(predictor, state, region, shape, args, cores)
        record["trials"] = result["trials"]
        if not result["accepted"]:
            record["reason"] = "refinement_failed"
            continue
        trusted = region & cores[label]
        candidate = _connected(candidate & region, trusted)
        retention = cv2.countNonZero(candidate & trusted) / max(
            1, cv2.countNonZero(trusted)
        )
        record["core_retention"] = retention
        if retention < 0.9:
            record["reason"] = "lost_doctor_support"
            continue
        record.update(accepted=True, reason="await_temporal_validation")
        np.savez_compressed(_path(work, record), mask=candidate)
    return records


def _path(work, record):
    return Path(work) / f"spatial_{record['frame_index']}_{record['track_id']}.npz"


def add_spatial(doc, masks, temporal_inputs, records, work, args, *, limits=None):
    """Only export new pixels supported by a separate pass from a doctor anchor."""
    added = set()
    for row in records:
        if not row["accepted"]:
            continue
        label = row["label"]
        if label not in temporal_inputs or label not in masks:
            row["reason"] = "missing_temporal_support"
            continue
        predictions, anchors = temporal_inputs[label]
        row["temporal_frames"] = [i - 1 for i in anchors]
        support = np.zeros_like(masks[label])
        for probability, _ in predictions:
            support |= (probability > args.mask_threshold * 255).astype(np.uint8)
        if limits and row["track_id"] in limits:
            support &= limits[row["track_id"]]
            row["reflection_guard"] = True
        with np.load(_path(work, row)) as data:
            candidate = data["mask"]
        own = masks[label]
        occupied = np.bitwise_or.reduce(list(masks.values()))
        extra = _connected(candidate & (support | own), own) & (1 - occupied)
        area = cv2.countNonZero(extra)
        row["candidate_pixels"] = area
        if area < args.min_component_area or area > cv2.countNonZero(own) * 0.5:
            row["reason"] = "insufficient_or_excessive_area"
            continue
        polygons, _ = mask_shapes(
            extra,
            label,
            args.min_area,
            0,
            {
                "automatic": True,
                "refined": True,
                "needs_review": True,
                "source": "doctor_constrained_completion",
            },
        )
        for polygon in polygons:
            drawn = shape_mask(polygon, *extra.shape)
            if (drawn & (1 - extra)).any():
                continue
            polygon["source"] = {
                "type": "sam3",
                "origin": "manual",
                "spatial_source": "yolo",
                "track_id": row["track_id"],
                "frame_index": row["frame_index"],
                "instance_id": row["instance_id"],
                "confidence": row["confidence"],
                "temporal_frames": row["temporal_frames"],
                "score": row["core_retention"],
            }
            row["added_pixels"] += cv2.countNonZero(drawn & (1 - own))
            own |= drawn
            doc["shapes"].append(polygon)
            added.add(label)
        row["reason"] = "added" if row["added_pixels"] else "contour_filtered"
    return added
