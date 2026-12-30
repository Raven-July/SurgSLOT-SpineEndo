from __future__ import annotations

import copy
from collections import Counter
from typing import Any

import numpy as np

from .labels import DOCTOR_LABELS
from .rivals import hold_repeated_rivals, weak_rivals
from .lifecycle import mark_competitors, segment_track
from .sam3_geometry import shape_mask
from .semantics import core_intersections, doctor_cores, validate_track
from .tracking import Detection, TrackAssociator
from .spatial import spatial_support
from .types import FrameInfo, YoloFrameResult, YoloInstance


def _instance_shapes(instance: YoloInstance, audit: dict) -> list[dict[str, Any]]:
    shapes = []
    for polygon_index, points in enumerate(instance.polygons):
        if len(points) < 3:
            continue
        shapes.append(
            {
                "label": instance.mapped_label,
                "points": points,
                "group_id": None,
                "shape_type": "polygon",
                "flags": {
                    "automatic": True,
                    "yolo": True,
                    "rough": True,
                    "keep_small": True,
                    "needs_review": True,
                    "yolo_confidence": instance.confidence,
                },
                "description": (
                    f"YOLO {instance.source_label} confidence={instance.confidence:.6f}; "
                    "doctor labels remain authoritative"
                ),
                "source": {
                    "type": "yolo",
                    "frame_index": audit["frame_index"],
                    "track_id": audit["track_id"],
                    "semantic_decision": audit["decision"],
                    "vote_fraction": audit["vote_fraction"],
                    "instance_id": instance.instance_id,
                    "polygon_index": polygon_index,
                    "source_label": instance.source_label,
                    "confidence": instance.confidence,
                },
            }
        )
    return shapes


def merge_evidence(
    frames: list[FrameInfo],
    manual_documents: list[dict[str, Any] | None],
    yolo_results: list[YoloFrameResult],
    seed_confidence: float,
    supplement_confidence: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build provisional prompts. The tracker processes each source separately."""
    if not (len(frames) == len(manual_documents) == len(yolo_results)):
        raise ValueError("Frame, manual and YOLO result counts differ")
    merged: list[dict[str, Any]] = []
    totals = {
        "manual_shapes": 0,
        "yolo_shapes_accepted": 0,
        "yolo_instances_accepted": 0,
        "yolo_low_confidence": 0,
        "yolo_ignored_mapping": 0,
        "yolo_without_mask": 0,
    }
    tracker = TrackAssociator()
    for frame, manual, yolo in zip(frames, manual_documents, yolo_results):
        if (
            frame.index != len(merged)
            or yolo.frame_index != frame.index
            or (yolo.width, yolo.height) != (frame.width, frame.height)
            or yolo.image_name != frame.path.name
        ):
            raise ValueError("Misaligned frame and YOLO prediction")
        document = (
            copy.deepcopy(manual)
            if manual is not None
            else {
                "version": "7.5.0",
                "flags": {},
                "shapes": [],
            }
        )
        manual_shapes = document.setdefault("shapes", [])
        unknown = sorted({shape["label"] for shape in manual_shapes} - DOCTOR_LABELS)
        if unknown:
            raise ValueError(
                f"Unknown doctor labels in {frame.path.name}: {', '.join(unknown)}"
            )
        manual_labels = {shape["label"] for shape in manual_shapes}
        totals["manual_shapes"] += len(manual_shapes)
        audit = []
        detections = []
        cores = doctor_cores(document, frame.height, frame.width)
        for instance in yolo.instances:
            threshold = (
                supplement_confidence
                if instance.mapped_label in manual_labels
                else seed_confidence
            )
            status = "pending"
            if instance.mapped_label is None:
                status = "ignored_mapping"
                totals["yolo_ignored_mapping"] += 1
            elif not any(len(p) >= 3 for p in instance.polygons):
                status = "without_mask"
                totals["yolo_without_mask"] += 1
            elif not threshold <= instance.confidence <= 1:
                status = "low_confidence"
                totals["yolo_low_confidence"] += 1
            audit.append(
                {
                    "frame_index": frame.index,
                    "track_id": None,
                    "instance_id": instance.instance_id,
                    "source_label": instance.source_label,
                    "mapped_label": instance.mapped_label,
                    "confidence": instance.confidence,
                    "threshold": threshold,
                    "status": status,
                    "manual_class_present": instance.mapped_label in manual_labels,
                }
            )
            if status == "pending":
                mask = np.zeros((frame.height, frame.width), np.uint8)
                for points in instance.polygons:
                    if len(points) >= 3:
                        mask |= shape_mask({"points": points}, *mask.shape)
                audit[-1]["doctor_cores"] = core_intersections(mask, cores)
                audit[-1]["mask_pixels"] = int(mask.sum())
                detections.append(Detection(mask, audit[-1]))
        mark_competitors(detections)
        weak_rivals(detections, yolo.instances, audit)
        tracker.update(frame, detections, single_frame=len(frames) == 1)
        document.update(
            {
                "imagePath": frame.path.name,
                "imageData": None,
                "imageWidth": frame.width,
                "imageHeight": frame.height,
                "surgslot_input_evidence": {
                    "manual_available": manual is not None,
                    "manual_labels": sorted(manual_labels),
                    "manual_shapes": len(manual_shapes),
                    "yolo": audit,
                    "policy": "doctor_first_track_validation",
                },
            }
        )
        merged.append(document)
    for history in tracker.histories.values():
        validate_track(history, len(frames))
        segment_track(history, len(frames))
        hold_repeated_rivals(history)
    decisions = Counter()
    switches = 0
    for document, prediction in zip(merged, yolo_results):
        audit = document["surgslot_input_evidence"]["yolo"]
        for item, instance in zip(audit, prediction.instances):
            decisions[item.get("decision", item["status"])] += 1
            switches += int(item.get("label_switch", False))
            if item.get("track_id") is not None:
                support = spatial_support(
                    item, tracker.histories[item["track_id"]], len(frames)
                )
                if support and not item.get("competition"):
                    item["spatial"] = dict(support, polygons=instance.polygons)
                    totals["spatial_proposals"] = totals.get("spatial_proposals", 0) + 1
            if item["status"] == "accepted":
                shapes = _instance_shapes(instance, item)
                document["shapes"].extend(shapes)
                totals["yolo_instances_accepted"] += 1
                totals["yolo_shapes_accepted"] += len(shapes)
    totals.update(
        tracks=len(tracker.histories),
        competing_observations=sum(
            "competition" in r for h in tracker.histories.values() for r in h
        ),
        segments=sum(
            "segment_start" in row
            for history in tracker.histories.values()
            for row in history
        ),
        label_switches=switches,
        raw_instances=sum(decisions.values()),
        decisions=dict(decisions),
    )
    return merged, totals
