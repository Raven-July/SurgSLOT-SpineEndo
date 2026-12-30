"""Withhold a collapsed local instrument prompt from its neighbours' fusion."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy

import cv2
import numpy as np

from .io_utils import relative_image_path, write_json
from .sam3_geometry import shape_mask
from .track_fusion import index_tracks, mask_iou, read_samples, supplement_frame


def check_collapse(samples, raw, threshold):
    """Neither the central refinement nor its predictions can validate it."""
    if set(samples) != {-1, 0, 1} or not raw.any():
        return None
    current = samples[0].details
    sides = [samples[d].details for d in (1, -1)]
    i = current["frame_index"]
    if (
        current["confidence"] < 0.50
        or [s["frame_index"] for s in sides] != [i - 1, i + 1]
        or any(
            s["segment_id"] != current["segment_id"]
            or s["presence"] < 0.90
            or s["confidence"] < 0.50
            for s in sides
        )
    ):
        return None
    local, left, right = [
        (samples[d].probability > 255 * threshold).astype(np.uint8) for d in (0, 1, -1)
    ]
    if not all(m.any() for m in (left, right, local)):
        return None
    bilateral = mask_iou(left, right)
    agreement = mask_iou(raw, left & right)
    # One weaker observation requires a strong centre, a strong opposite
    # endpoint and tighter agreement. No low-confidence raw prompt is used.
    weaker, stronger = sorted(s["confidence"] for s in sides)
    if weaker < 0.70 and (
        stronger < 0.70
        or current["confidence"] < 0.85
        or bilateral < 0.85
        or agreement < 0.65
    ):
        return None
    local_scores = [mask_iou(local, s) for s in (left, right)]
    if (
        bilateral < 0.80
        or agreement < 0.60
        or max(local_scores) >= 0.50
        or cv2.countNonZero(local) >= 0.60 * cv2.countNonZero(raw)
    ):
        return None
    return dict(
        frame_index=i,
        local=current,
        anchors=sides,
        bidirectional_iou=bilateral,
        raw_intersection_iou=agreement,
        local_ious=local_scores,
        reason="collapsed_instrument_refinement",
        needs_review=True,
    )


def isolate_collapsed(tracks, tasks, records, documents, work, args):
    """Use original immutable tasks for all checks, never a replacement as evidence."""
    if any(
        (doc or {}).get("surgslot_input_evidence", {}).get("manual_available", True)
        for doc in documents
    ):
        return tracks, {}
    rejected = {}
    for i, groups in tracks.items():
        for (key, label), sides in groups.items():
            if set(sides) != {-1, 0, 1} or len({t["id"] for t in sides.values()}) != 3:
                continue
            rows = [
                s
                for s in documents[i]["shapes"]
                if (s.get("source") or {}).get("track_id") == key
            ]
            if not rows or any(
                s["source"].get("source_label") != "Instrument" for s in rows
            ):
                continue
            if any(
                documents[t["anchor"]]["shapes"][t["accepted"][0]]["source"].get(
                    "source_label"
                )
                != "Instrument"
                for t in sides.values()
            ):
                continue
            if any(
                (work / "repairs" / f"accepted_{j}_{key}_{label}.npz").exists()
                for j in range(i - 2, i + 3)
            ):
                continue
            raw = np.zeros((args.height, args.width), np.uint8)
            for s in rows:
                raw |= shape_mask(s, *raw.shape)
            samples = read_samples(work, i, sides)
            info = check_collapse(samples, raw, args.mask_threshold)
            if info:
                info.update(
                    track_id=key,
                    label=label,
                    task_id=sides[0]["id"],
                    witness_tasks=[sides[d]["id"] for d in (1, -1)],
                )
                rejected[sides[0]["id"]] = info
    # A suspect witness invalidates both decisions.
    blocked = set(rejected)
    rejected = {
        k: v for k, v in rejected.items() if blocked.isdisjoint(v["witness_tasks"])
    }
    if not rejected:
        return tracks, {}
    clean = index_tracks([t for t in tasks if t["id"] not in rejected], records)
    affected = defaultdict(list)
    for i, groups in tracks.items():
        for paths in groups.values():
            for t in paths.values():
                if t["id"] in rejected:
                    affected[i].append(rejected[t["id"]])
    return clean, affected


def baseline_frame(doc, original, masks, tracks, index, work, args, image):
    before = deepcopy(doc)
    initial = dict(masks)
    reports, _ = supplement_frame(
        before, original, initial, tracks, index, work, args, image=image
    )
    return before, initial, reports


def write_fallback(baseline, doc, masks, affected, frame, directory):
    before, initial, reports = baseline
    before.update(imagePath=relative_image_path(directory, frame), imageData=None)
    before["surgslot"] = {
        **doc["surgslot"],
        "detector_tracks": reports,
        "review": [dict(type="detector_track", **r) for r in reports],
    }
    changes = {}
    for label in initial.keys() | masks.keys():
        a, b = initial.get(label, 0), masks.get(label, 0)
        delta = a ^ b
        if delta.any():
            changes[label] = dict(
                pixels=cv2.countNonZero(delta), bbox_xywh=list(cv2.boundingRect(delta))
            )
    name = f"before_isolation_{frame.stem}.json"
    write_json(directory / name, before)
    info = dict(
        type="instrument_isolation",
        excluded=affected,
        changes=changes,
        fallback=name,
        needs_review=True,
    )
    doc["surgslot"]["review"].append(info)
    return info
