"""Frame-local admission of a rasterized alternative, never a new prompt."""

from __future__ import annotations

import cv2
import numpy as np

from .isolation import stable_track
from .sam3_geometry import class_masks, positive_core, shape_mask, valid_source_shapes
from .track_fusion import mask_iou


def _safe_delta(original, before, after, result):
    info = result.report
    target = info["label"]
    source = info.get("source_label")
    index = info.get("source_shape_index")
    blank = np.zeros_like(result.detector)
    manual = valid_source_shapes(original)
    raw = class_masks([s for _, s in manual], *blank.shape)
    affected = {}
    for label in info["changed_pixels"]:
        old, new = before.get(label, blank), after.get(label, blank)
        added, removed = new & (1 - old), old & (1 - new)
        affected[label] = dict(
            added=int(added.sum()),
            removed=int(removed.sum()),
            bbox_xywh=list(cv2.boundingRect(added | removed)),
        )
        # A label change can preserve an existing manual overlap. Do not
        # introduce a new conflict with any unrelated trusted interior.
        for other, mask in raw.items():
            if other == label or (label == target and other == source):
                continue
            novel = added & (1 - raw.get(label, blank))
            if (novel & positive_core(mask)).any():
                return "new_core_conflict"
        for j, shape in manual:
            if j != index and shape["label"] == label:
                if (removed & shape_mask(shape, *blank.shape)).any():
                    return "other_positive_lost"
    info["affected_regions"] = affected
    old = before.get(target, blank)
    new = after.get(target, blank)
    reference = result.intersection & result.detector
    old_iou, new_iou = mask_iou(old, reference), mask_iou(new, reference)
    info.update(before_support_iou=old_iou, after_support_iou=new_iou)
    if new_iou < old_iou + 0.02:
        return "no_local_improvement"
    if index is None:
        if (old & (1 - new)).any() or ((new & (1 - old)) & (1 - reference)).any():
            return "unsupported_contour"
        if new.sum() > 1.25 * old.sum():
            return "excessive_growth"
    else:
        disputed = shape_mask(original["shapes"][index], *blank.shape)
        removed = before[source] & (1 - after.get(source, blank))
        if (removed & disputed).sum() < 0.8 * disputed.sum():
            return "little_dispute_resolved"
        if (removed & (1 - disputed)).sum() > 0.1 * disputed.sum():
            return "excessive_removal"
        if source == target:
            if (removed & reference).any() or (new & (1 - old)).any():
                return "unsupported_deletion"
        elif not np.array_equal(new, old | disputed):
            return "changed_source_contour"
    return None


def evaluate_candidate(original, before, after, result, isolated, multiple):
    """Return a veto reason, or None if all prerequisites hold."""
    info = result.report
    kind = info["issue"]
    if multiple:
        return "competing_checks"
    if kind not in {"incomplete_boundary", "class_conflict", "extra_region"}:
        return "missing_label_requires_review"
    destructive = kind != "incomplete_boundary"
    context = info.get("track_context", {})
    if not stable_track(context, destructive=destructive):
        return "unstable_track_or_witnesses"
    anchors = info["anchors"]
    center = info["frame_index"]
    if (
        len(anchors) != 2
        or not anchors[0]["frame_index"] < center < anchors[1]["frame_index"]
        or [a["frame_index"] for a in anchors]
        != [w["frame_index"] for w in context["witnesses"]]
        or len({a["task_id"] for a in anchors}) != 2
        or not all(
            a["presence"] >= 0.9 and abs(a["frame_index"] - center) <= 3
            for a in anchors
        )
    ):
        return "unverified_paths"
    if (
        not info["corroborated"]
        or info["confidence"] < (0.9 if destructive else 0.85)
        or info["bidirectional_iou"] < 0.95
    ):
        return "weak_consensus"
    if destructive:
        if not isolated or (isolated["track_id"], isolated["shape_index"]) != (
            info["track_id"],
            info["source_shape_index"],
        ):
            return "unverified_source"
        if info.get("strong_reflection"):
            return "uncertain_visibility"
        if kind == "extra_region":
            if (
                info["detector_intersection_iou"] < 0.9
                or info["region_detector_coverage"] > 0.1
                or info["region_union_coverage"] > 0.05
            ):
                return "uncertain_removal"
        elif (
            info["detector_intersection_iou"] < 0.8
            or min(info["region_detector_coverage"], info["region_bilateral_coverage"])
            < 0.95
        ):
            return "uncertain_relabel"
    elif info["detector_intersection_iou"] < (
        0.7 if info.get("strong_reflection") else 0.8
    ):
        return "weak_completion"
    return _safe_delta(original, before, after, result)
