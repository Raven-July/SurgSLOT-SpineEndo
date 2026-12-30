"""Check a single weak observation with two isolated detector prompts."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np

from .conflicts import LAYERED
from .io_utils import relative_image_path, write_json
from .prompts import prediction_path
from .sam3_geometry import class_masks, mask_shapes, shape_mask
from .track_fusion import mask_iou
from .types import YoloInstance


@dataclass(frozen=True)
class DetectorGap:
    frame: int
    target: YoloInstance
    paths: tuple[dict, dict]
    association: dict
    rivals: list[dict]


def _region(polygons, size):
    mask = np.zeros(size, np.uint8)
    for points in polygons:
        if len(points) >= 3:
            mask |= shape_mask({"points": points}, *size)
    return mask


def _match(rows, predictions, index, size):
    left, right = rows
    if (
        left["segment_id"] != right["segment_id"]
        or left["source_label"] != right["source_label"]
        or right["association"]["motion_iou"] < 0.70
        or right["association"]["appearance"] < 0.80
        or all(r["status"] == "accepted" for r in rows)
        or any(
            r["decision"] not in {"track_confirmed", "insufficient_support"}
            or r["confidence"] < 0.60
            or r["track_vote_fraction"] < 0.90
            or r.get("competition")
            or r.get("weak_rivals")
            or r.get("competing_instances")
            or set(r["track_doctor_labels"]) - {r["mapped_label"]}
            for r in rows
        )
    ):
        return None
    ends = [
        next(
            x
            for x in predictions[r["frame_index"]].instances
            if x.instance_id == r["instance_id"]
        )
        for r in rows
    ]
    regions = [_region(x.polygons, size) for x in ends]
    matches = []
    for x in predictions[index].instances:
        if (
            x.source_label != left["source_label"]
            or x.mapped_label != left["mapped_label"]
        ):
            continue
        target = _region(x.polygons, size)
        # Static overlap in addition to the existing motion-compensated link.
        if target.any() and min(mask_iou(target, m) for m in regions) >= 0.50:
            matches.append((x, target))
    if len(matches) != 1:
        return None
    x, target = matches[0]
    if not 0.30 <= x.confidence < min(r["threshold"] for r in rows):
        return None
    rivals = []
    for other in predictions[index].instances:
        if (
            other.mapped_label is None
            or other.mapped_label in LAYERED
            or other.mapped_label == x.mapped_label
        ):
            continue
        mask = _region(other.polygons, size)
        coverage = cv2.countNonZero(target & mask) / cv2.countNonZero(target)
        if coverage >= 0.5:
            iou = mask_iou(target, mask)
            if other.confidence >= left["threshold"] or iou >= 0.5:
                return None
            rivals.append(
                dict(
                    label=other.mapped_label,
                    instance_id=other.instance_id,
                    confidence=other.confidence,
                    coverage=coverage,
                    iou=iou,
                )
            )
    return ends, x, rivals


def plan_detector_gaps(documents, predictions, tasks, size):
    """Never insert a probe into the normal track, vote or refinement tables."""
    if not predictions:
        return {}
    previous = {}
    candidates = defaultdict(list)
    for i, doc in enumerate(documents):
        evidence = doc["surgslot_input_evidence"]
        if evidence["manual_available"]:
            previous.clear()
            continue
        for row in evidence["yolo"]:
            key = row["track_id"]
            if (
                key is None
                or row["mapped_label"] in LAYERED
                or row["source_label"] == "Instrument"
            ):
                continue
            left = previous.get(key)
            previous[key] = row
            if left is None or i - left["frame_index"] != 2:
                continue
            match = _match((left, row), predictions, i - 1, size)
            if match:
                candidates[i - 1].append((left, row, match))
    gaps = {}
    for frame, pairs in candidates.items():
        if len(pairs) != 1:
            continue
        left, right, (ends, target, rivals) = pairs[0]
        paths = []
        for row, source in zip((left, right), ends):
            task = dict(
                source="detector_probe",
                id=len(tasks),
                track_id=row["track_id"],
                segment_id=row["segment_id"],
                label=row["mapped_label"],
                anchor=row["frame_index"],
                admission=row["status"],
                confidence=row["confidence"],
                instance_id=row["instance_id"],
                polygons=source.polygons,
                spans=[dict(end=frame, reverse=row["frame_index"] > frame)],
                refine=[],
            )
            tasks.append(task)
            paths.append(task)
        gaps[frame] = DetectorGap(
            frame, target, tuple(paths), right["association"], rivals
        )
    return gaps


def run_probe(predictor, state, task, work, args, refine, propagate):
    """Start with the endpoint image alone. The weak target is never a prompt."""
    size = args.height, args.width
    anchor = task["anchor"]
    local = predictor.init_state(
        video_height=args.height,
        video_width=args.width,
        num_frames=1,
        offload_video_to_cpu=True,
        offload_state_to_cpu=True,
    )
    local["images"] = [state["images"][anchor]]
    try:
        seed, record = refine(
            predictor,
            local,
            _region(task["polygons"], size),
            dict(label=task["label"], flags=dict(yolo=True, rough=True)),
            args,
        )
    finally:
        predictor.clear_all_points_in_video(local)
    result = dict(
        task=task["id"],
        source=task["source"],
        anchor=anchor,
        components=0,
        refinements=[],
        probe_refinement=record,
    )
    if (
        not record["accepted"]
        or record["iou_with_original"] < 0.50
        or cv2.connectedComponents(seed)[0] != 2
    ):
        return result
    result["components"] = 1
    (span,) = task["spans"]
    for index, logits, presence in propagate(
        predictor, state, seed, anchor, span["end"], span["reverse"]
    ):
        if index == span["end"]:
            np.savez_compressed(
                prediction_path(work, task, span["reverse"], index, "probe"),
                probability=logits[0, 0].float().sigmoid().cpu().numpy(),
                presence=float(presence.reshape(-1)[0].sigmoid()),
            )
    return result


def _supported(gap, work, args, info):
    predictions = []
    if len({t["id"] for t in gap.paths}) != 2 or [t["anchor"] for t in gap.paths] != [
        gap.frame - 1,
        gap.frame + 1,
    ]:
        return None, "dependent_anchors"
    for task in gap.paths:
        index = task["anchor"]
        path = prediction_path(work, task, index > gap.frame, gap.frame, "probe")
        witness = dict(
            task_id=task["id"],
            frame_index=index,
            distance=1,
            confidence=task["confidence"],
            admission=task["admission"],
            instance_id=task["instance_id"],
            presence=None,
        )
        info["anchors"].append(witness)
        if path.exists():
            with np.load(path) as data:
                witness["presence"] = float(data["presence"])
                predictions.append(
                    (data["probability"] > args.mask_threshold).astype(np.uint8)
                )
    if len(predictions) != 2:
        return None, "missing_probe"
    if not all(a["presence"] >= 0.9 for a in info["anchors"]) or not all(
        m.any() for m in predictions
    ):
        return None, "weak_path"
    target = _region(gap.target.polygons, predictions[0].shape)
    shared = predictions[0] & predictions[1]
    region = shared & target
    score = mask_iou(*predictions)
    agreement = mask_iou(shared, target)
    info.update(
        bidirectional_iou=score,
        detection_iou=agreement,
        score=min(score, agreement, *(a["confidence"] for a in info["anchors"])),
    )
    if score < 0.70 or agreement < 0.50 or cv2.connectedComponents(region)[0] != 2:
        return None, "weak_consensus"
    return region, None


def resolve_detector_gap(gap, doc, masks, work, args, mode, directory, frame, image):
    first = gap.paths[0]
    label = gap.target.mapped_label
    info = dict(
        frame_index=gap.frame,
        label=label,
        track_id=first["track_id"],
        segment_id=first["segment_id"],
        anchors=[],
        association=gap.association,
        instance_id=gap.target.instance_id,
        confidence=gap.target.confidence,
        rivals=gap.rivals,
        needs_review=True,
        tier="insufficient",
        added_pixels=0,
    )
    region, reason = _supported(gap, work, args, info)
    if region is None:
        return dict(info, reason=reason)
    if any((region & m).any() for m in masks.values()):
        return dict(info, reason="occupied")
    bright = cv2.inRange(image, (235, 235, 235), (255, 255, 255))
    if cv2.countNonZero(bright & region) >= 0.05 * cv2.countNonZero(region):
        return dict(info, reason="uncertain_visibility")
    # A geometrically plausible one-frame flash is not temporal recovery.
    veto = None
    if not any(t["admission"] == "accepted" for t in gap.paths):
        veto = "isolated_proposal"
    elif gap.rivals:
        veto = "nested_rival"
    apply = mode == "auto" and not veto
    shapes, _ = mask_shapes(
        region,
        label,
        args.min_area,
        0,
        dict(
            automatic=True,
            needs_review=True,
            source="sam3_propagation",
            corrected=apply,
        ),
    )
    if not np.array_equal(region, class_masks(shapes, *region.shape).get(label)):
        return dict(info, reason="polygon_mismatch")
    pixels = cv2.countNonZero(region)
    info.update(
        tier="accepted" if apply else "review",
        reason="independent_detector_gap" if apply else veto or "review_mode",
        pixels=pixels,
        bbox_xywh=list(cv2.boundingRect(region)),
        candidate=f"detector_gap_{frame.stem}.json",
    )
    local = {**doc, "imagePath": relative_image_path(directory, frame)}
    if apply:
        info.update(fallback=f"conservative_{frame.stem}.json", added_pixels=pixels)
        write_json(directory / info["fallback"], local)
    for shape in shapes:
        shape["source"] = dict(type="sam3", origin="yolo", **info)
    result = doc["shapes"] + shapes
    write_json(
        directory / info["candidate"],
        {**local, "shapes": result, "surgslot_detector_gap": info},
    )
    if apply:
        doc["shapes"] = result
    return info
