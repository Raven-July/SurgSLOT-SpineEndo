"""Prompt scheduling and spatial constraints for independent YOLO tracks."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from .sam3_geometry import refinement_points, valid_source_shapes


def prediction_path(work, task, reverse, index, stream="prediction"):
    return Path(work) / f"{stream}_{task['id']:05d}_{int(reverse)}_{index:05d}.npz"


def is_yolo(shape):
    return bool((shape.get("flags") or {}).get("yolo"))


def manual_document(document):
    """Candidate polygons are appended after all original doctor indices."""
    if not document:
        return document
    count = document.get("surgslot_input_evidence", {}).get("manual_shapes")
    if count is None:
        return document
    return {**document, "shapes": document["shapes"][:count]}


def track_tasks(documents, offset):
    """Track at most two frames each way. Never cross a semantic veto."""
    observations = {}
    groups = defaultdict(list)
    for index, doc in enumerate(documents):
        if not doc:
            continue
        audit = doc.get("surgslot_input_evidence", {}).get("yolo", [])
        for item in audit:
            if item.get("track_id") is None:
                continue
            observations[index, item["track_id"]] = item
        for i, shape in valid_source_shapes(doc):
            if not is_yolo(shape):
                continue
            source = shape.get("source") or {}
            key = source.get("track_id")
            item = observations.get((index, key))
            if (
                item
                and item["status"] == "accepted"
                and item["mapped_label"] == shape["label"]
                and item["instance_id"] == source.get("instance_id")
            ):
                groups[index, key, shape["label"]].append(i)

    tasks = []
    for (index, key, label), indices in groups.items():
        segment = observations[index, key].get("segment_id")
        spans = []
        for step in (-1, 1):
            end = index
            for distance in (1, 2):
                target = index + step * distance
                if not 0 <= target < len(documents):
                    break
                item = observations.get((target, key))
                if not item:
                    # Only cross a miss if the same segment actually resumes.
                    continue
                if (
                    item["status"] != "accepted"
                    or item["mapped_label"] != label
                    or item.get("segment_id") != segment
                ):
                    break
                end = target
            if end != index:
                spans.append({"reverse": step < 0, "end": end})
        source = documents[index]["shapes"][indices[0]]["source"]
        tasks.append(
            {
                "id": offset + len(tasks),
                "label": label,
                "source": "yolo",
                "track_id": key,
                "segment_id": segment,
                "confidence": source["confidence"],
                "instance_id": source["instance_id"],
                "anchor": index,
                "spans": spans,
                "refine": indices,
            }
        )
    return tasks


def spatial_prompt(region, label, cores, args):
    """Use the detector's box, anchoring positive clicks in trusted interiors."""
    points, labels = refinement_points(
        region, args.box_padding, args.refine_points, args.prompt_dilate
    )
    support = cores.get(label)
    if support is not None and (region & support).any():
        positives, _ = refinement_points(region & support, 0, args.refine_points, 0)
        points = np.concatenate([points[:2], positives[2:]])
        labels = labels[: len(points)]
    return points, labels
