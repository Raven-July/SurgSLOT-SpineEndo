"""Weak near-duplicates cannot vote or prompt, but can expose repeated ambiguity."""

from __future__ import annotations

import cv2

from .conflicts import LAYERED
from .sam3_geometry import shape_mask


def weak_rivals(detections, instances, audit):
    for item, instance in zip(audit, instances):
        if item["status"] != "low_confidence" or item["mapped_label"] in LAYERED:
            continue
        region = None
        for detection in detections:
            row = detection.audit
            if (
                row["mapped_label"] in LAYERED
                or row["mapped_label"] == item["mapped_label"]
            ):
                continue
            if region is None:
                for points in instance.polygons:
                    if len(points) >= 3:
                        part = shape_mask({"points": points}, *detection.mask.shape)
                        region = part if region is None else region | part
                if region is None:
                    break
                area = cv2.countNonZero(region)
            overlap = cv2.countNonZero(region & detection.mask)
            iou = overlap / max(1, area + row["mask_pixels"] - overlap)
            if iou >= 0.85:
                row.setdefault("weak_rivals", []).append(
                    dict(
                        instance_id=item["instance_id"],
                        label=item["mapped_label"],
                        confidence=item["confidence"],
                        iou=iou,
                    )
                )


def hold_repeated_rivals(history):
    """Two separate sightings of the same rival, local to one segment."""
    recent = {}
    for pos, row in enumerate(history):
        for rival in row.get("weak_rivals", []):
            key = row["segment_id"], rival["label"]
            first = recent.get(key)
            recent[key] = pos
            if first is None or first == pos:
                continue
            start, end = history[first]["frame_index"], row["frame_index"]
            if end - start > 3:
                continue
            for item in history[first : pos + 1]:
                if item["decision"] != "track_confirmed" or item.get("competition"):
                    continue
                item.update(
                    prior_decision=item["decision"],
                    decision="repeated_weak_rival",
                    status="review",
                    lifecycle="unknown",
                    competition=dict(
                        label=rival["label"], span=[start, end], weak=True
                    ),
                )
