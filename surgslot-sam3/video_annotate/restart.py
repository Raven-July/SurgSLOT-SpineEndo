"""Detect repeated drift and restart short doctor tracks with fresh SAM3 memory."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .conflicts import incompatible_core
from .monitor import sustained_frames
from .prompts import is_yolo, prediction_path
from .sam3_geometry import fuse_predictions, shape_mask, valid_source_shapes
from .semantics import doctor_cores
from .track_fusion import mask_iou


def manual_entries(tasks, temporal=False):
    by_frame = defaultdict(list)
    for task in tasks:
        if task.get("source", "manual") != "manual":
            continue
        for span in task.get("temporal_spans" if temporal else "spans", []):
            step = -1 if span["reverse"] else 1
            for index in range(task["anchor"] + step, span["end"] + step, step):
                by_frame[index, task["label"]].append((task, span["reverse"]))
    return by_frame


def _reference(index, label, document, work, accepted, args):
    """Reconstruct the doctor-only anchor, including manual fallback."""
    mask = np.zeros((args.height, args.width), np.uint8)
    for i, shape in valid_source_shapes(document):
        if shape["label"] != label or is_yolo(shape):
            continue
        flags = shape.get("flags") or {}
        if flags.get("preserve") or flags.get("no_refine") or flags.get("rough"):
            return None
        if (index, i) in accepted:
            with np.load(Path(work) / f"refined_{index:05d}_{i:05d}.npz") as data:
                mask |= data["mask"]
        else:
            mask |= shape_mask(shape, *mask.shape)
    return mask if mask.any() else None


def _observe(entries, index, work, stream, local, foreign, args):
    candidates = []
    for task, reverse in entries:
        with np.load(prediction_path(work, task, reverse, index, stream)) as data:
            candidates.append((data["probability"], abs(index - task["anchor"])))
    mask, agreement = fuse_predictions(candidates, args.mask_threshold)
    area = cv2.countNonZero(mask)
    issues = []
    if agreement is not None and agreement < args.disagreement_iou:
        issues.append("direction_disagreement")
    iou = None
    if local is not None:
        iou = mask_iou(mask, local)
        if iou < args.disagreement_iou:
            issues.append("local_drift")
        local_area = cv2.countNonZero(local)
        if area * 2 < local_area or area > local_area * 2:
            issues.append("area_change")
    if foreign is not None and area and cv2.countNonZero(mask & foreign) * 2 >= area:
        issues.append("doctor_core_conflict")
    return {
        "frame_index": index,
        "stream": stream,
        "issues": issues,
        "baseline_iou": iou,
        "bidirectional_iou": agreement,
        "anchors": [t["anchor"] for t, _ in entries],
    }


def plan_restarts(tasks, records, documents, work, args, offset=0):
    """Monitor each doctor's class stream. Isolated conflicts go to review only."""
    temporal = manual_entries(tasks, temporal=True)
    gaps = manual_entries(tasks)
    accepted = {
        (r["frame"], r["shape_index"])
        for r in records
        if r["accepted"] and r.get("source") != "yolo"
    }
    seeds = defaultdict(set)
    excluded = {(t["anchor"], t["label"]) for t in tasks if "excluded_seed" in t}
    for task in tasks:
        if (
            task.get("source") == "manual"
            and task["refine"]
            and "excluded_seed" not in task
        ):
            seeds[task["label"]].add(task["anchor"])
    anomalies = defaultdict(dict)
    previous = None
    for index, label in sorted(temporal.keys() | gaps.keys()):
        doc = documents[index]
        if not doc or label == "bubble" or (index, label) in excluded:
            continue
        if previous != index:
            cores = doctor_cores(doc, args.height, args.width, args.core_radius)
            previous = index
        local = None
        if (index, label) in gaps:
            entries, stream = gaps[index, label], "prediction"
        else:
            entries, stream = temporal[index, label], "temporal"
            local = _reference(index, label, doc, work, accepted, args)
            if local is None:
                continue
        result = _observe(
            entries, index, work, stream, local, incompatible_core(label, cores), args
        )
        if result["issues"]:
            anomalies[label][index] = result

    planned, events = [], []
    for label, observations in anomalies.items():
        # A restart candidate needs an independent local reference to validate it.
        groups = defaultdict(list)
        for index in sustained_frames(observations):
            event = observations[index]
            event.update(label=label, action="review_only")
            events.append(event)
            if event["baseline_iou"] is None:
                continue
            choices = [
                i
                for i in seeds[label]
                if 0 < abs(index - i) <= 2 and i not in event["anchors"]
            ]
            for anchor in sorted(
                choices, key=lambda i: (i in observations, abs(i - index), i)
            ):
                seed = _reference(
                    anchor, label, documents[anchor], work, accepted, args
                )
                if seed is not None:
                    groups[anchor].append(index)
                    break
        for anchor, targets in sorted(groups.items()):
            spans = []
            if min(targets) < anchor:
                spans.append({"reverse": True, "end": min(targets)})
            if max(targets) > anchor:
                spans.append({"reverse": False, "end": max(targets)})
            task_id = offset + len(planned)
            folder = Path(work) / "repairs"
            folder.mkdir(exist_ok=True)
            np.savez_compressed(
                folder / f"seed_{task_id}.npz",
                mask=_reference(anchor, label, documents[anchor], work, accepted, args),
            )
            for target in targets:
                observations[target].update(
                    task=task_id, action="restart", restart_anchor=anchor
                )
            planned.append(
                {
                    "source": "manual_restart",
                    "anchor": anchor,
                    "label": label,
                    "id": task_id,
                    "spans": spans,
                    "refine": [],
                }
            )
    return planned, events


def validate_restarts(events, records, documents, work, args):
    """Retain the initial prediction unless a fresh segment is demonstrably better."""
    accepted = {
        (r["frame"], r["shape_index"])
        for r in records
        if r["accepted"] and r.get("source") != "yolo"
    }
    choices = {}
    for event in events:
        if event["action"] != "restart":
            continue
        index, label, anchor = (
            event["frame_index"],
            event["label"],
            event["restart_anchor"],
        )
        doc = documents[index]
        local = _reference(index, label, doc, work, accepted, args)
        cores = doctor_cores(doc, args.height, args.width, args.core_radius)
        foreign = incompatible_core(label, cores)
        path = prediction_path(
            Path(work) / "repairs", {"id": event["task"]}, index < anchor, index
        )
        with np.load(path) as data:
            mask = (data["probability"] > args.mask_threshold * 255).astype(np.uint8)
            presence = float(data["presence"])
        iou = mask_iou(local, mask)
        core = cores[label]
        retention = cv2.countNonZero(core & mask) / max(1, cv2.countNonZero(core))
        conflicts = cv2.countNonZero(mask & foreign) if foreign is not None else 0
        use = (
            iou >= args.disagreement_iou
            and iou >= event["baseline_iou"] + 0.05
            and retention >= 0.9
            and not conflicts
            and presence >= args.presence_threshold
        )
        event.update(
            accepted=use,
            restart_iou=iou,
            presence=presence,
            core_retention=retention,
            foreign_pixels=conflicts,
        )
        if use:
            choices[index, label] = event
    return choices
