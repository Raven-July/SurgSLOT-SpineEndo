"""Build independent alternatives and preserve the pre-correction document."""

from __future__ import annotations

import copy

import cv2
import numpy as np

from .admission import evaluate_candidate
from .credibility import Consensus, highlights, locked
from .io_utils import relative_image_path, write_json
from .sam3_geometry import (
    class_masks,
    mask_shapes,
    render_overlay,
    shape_mask,
    valid_source_shapes,
)
from .track_fusion import mask_iou


def _fraction(region, evidence):
    return cv2.countNonZero(region & evidence) / max(1, cv2.countNonZero(region))


def _disputed_region(manual, result):
    """Only suggest changing a single, unambiguous original polygon."""
    info = result.report
    target = info["label"]
    candidates = []
    for i, shape in manual:
        label = shape["label"]
        if label in {"blood vessel", "bubble"} or locked(shape):
            continue
        region = shape_mask(shape, *result.detector.shape)
        detector = _fraction(region, result.detector)
        coverage = _fraction(region, result.intersection)
        if info["issue"] == "class_conflict":
            if (
                label == target
                or min(detector, coverage) < 0.85
                or mask_iou(region, result.intersection) < 0.7
            ):
                continue
        else:
            if (
                label != target
                or detector > 0.15
                or _fraction(region, result.union) > 0.2
                or cv2.countNonZero(region) < 0.1 * cv2.countNonZero(result.detector)
            ):
                continue
        candidates.append((i, label, region, detector, coverage))
    if len(candidates) != 1:
        return None
    i, label, region, detector, coverage = candidates[0]
    if any(locked(s) and s["label"] == label for _, s in manual):
        return None
    info.update(
        source_shape_index=i,
        source_label=label,
        region_detector_coverage=detector,
        region_bilateral_coverage=coverage,
        region_union_coverage=_fraction(region, result.union),
    )
    return region


def _remaining(manual, current, result, disputed):
    """Remove the disputed polygon and its refinement margin, keeping siblings."""
    info = result.report
    other = np.zeros_like(disputed)
    for i, s in manual:
        if s["label"] == info["source_label"] and i != info["source_shape_index"]:
            other |= shape_mask(s, *other.shape)
    if (
        info["issue"] == "extra_region"
        and _fraction(other, result.intersection & result.detector) < 0.7
    ):
        return None
    margin = cv2.distanceTransform(1 - disputed, cv2.DIST_L2, 5)
    kept = cv2.distanceTransform(1 - other, cv2.DIST_L2, 5)
    remove = (margin < kept) & (margin <= 48)
    if info["issue"] == "extra_region":
        remove &= (result.intersection & result.detector) == 0
    return (current & ~remove.astype(np.uint8)) | other


def propose(original, masks, result: Consensus):
    """Return only the changed class masks, leaving uncertain pixels unassigned."""
    info = result.report
    if not info["corroborated"]:
        info["reason"] = "insufficient_agreement"
        return {}
    target = info["label"]
    manual = valid_source_shapes(original)
    supported = result.intersection & result.detector
    if info["issue"] in {"extra_region", "class_conflict"}:
        disputed = _disputed_region(manual, result)
        if disputed is None:
            info["reason"] = "no_unique_source_region"
            return {}
        label = info["source_label"]
        if label not in masks:
            return {}
        left = _remaining(manual, masks[label], result, disputed)
        if left is None:
            info["reason"] = "weak_sibling_support"
            return {}
        changes = {label: left}
        if info["issue"] == "class_conflict":
            # Keep exactly the physician's contour in this semantic alternative.
            changes[target] = masks.get(target, np.zeros_like(disputed)) | disputed
        return changes
    occupied = np.zeros_like(supported)
    for mask in masks.values():
        occupied |= mask
    for _, s in manual:
        if s["label"] != target:
            occupied |= shape_mask(s, *supported.shape)
    current = masks.get(target, np.zeros_like(supported))
    extra = supported & (1 - occupied)
    if info["issue"] == "incomplete_boundary":
        _, ids = cv2.connectedComponents(current | extra)
        touching = np.unique(ids[current > 0])
        extra &= np.isin(ids, touching).astype(np.uint8)
    if cv2.countNonZero(extra) < 0.05 * cv2.countNonZero(supported):
        info["reason"] = "little_unoccupied_support"
        return {}
    return {target: current | extra}


def export_candidate(
    original,
    document,
    masks,
    result,
    directory,
    frame,
    image,
    colors,
    alpha,
    *,
    mode="conservative",
    held=None,
    multiple=False,
):
    info = result.report
    info.update(tier="insufficient", fallback="keep_conservative", mode=mode)
    changes = propose(original, masks, result)
    if not changes:
        info.setdefault("reason", "no_change")
        return
    if mode == "auto" and info["issue"] == "extra_region":
        # A deletion must not also enlarge an unrelated sibling.
        changes[info["label"]] &= masks[info["label"]]
    shapes = [s for s in document["shapes"] if s["label"] not in changes]
    flags = {"automatic": True, "source": "sam3_review", "needs_review": True}
    alternatives = []
    for label, mask in changes.items():
        polygons, _ = mask_shapes(mask, label, 1, 0, flags)
        for shape in polygons:
            shape["source"] = {
                "type": "sam3",
                "origin": "manual",
                "frame_index": info["frame_index"],
                "track_id": info["track_id"],
                "instance_id": info["instance_id"],
                "confidence": info["confidence"],
                "anchors": info["anchors"],
                "score": info["bidirectional_iou"],
                "issue": info["issue"],
            }
        alternatives.extend(polygons)
    shapes = shapes + alternatives
    actual = class_masks(shapes, *image.shape[:2])
    blank = np.zeros(image.shape[:2], np.uint8)
    delta = {
        l: cv2.countNonZero(masks.get(l, blank) ^ actual.get(l, blank)) for l in changes
    }
    if not sum(delta.values()) or any(
        m.any() and l not in actual for l, m in changes.items()
    ):
        info["reason"] = "contour_filtered"
        return
    stem = f"correction_{frame.stem}_track_{info['track_id']}"
    info.update(action="candidate_only", candidate=stem + ".json", changed_pixels=delta)
    if "source_shape_index" in info:
        source_mask = shape_mask(
            original["shapes"][info["source_shape_index"]], *blank.shape
        )
        info["strong_reflection"] = _fraction(source_mask, highlights(image)) >= 0.05
    isolated = (held or {}).get((info["frame_index"], info.get("source_label")))
    veto = evaluate_candidate(original, masks, actual, result, isolated, multiple)
    info.update(tier="review", reason=veto or "conservative_mode")
    if mode == "auto" and veto is None:
        info.update(
            tier="accepted",
            action="applied",
            reason="verified_local_improvement",
            fallback=f"conservative_{frame.stem}.json",
        )
    candidate = {
        "version": document.get("version", "7.5.0"),
        "flags": {"needs_review": True},
        "imagePath": relative_image_path(directory, frame),
        "imageData": None,
        "imageHeight": image.shape[0],
        "imageWidth": image.shape[1],
        "shapes": shapes,
        "surgslot_correction": copy.deepcopy(info),
        "surgslot_original_shapes": original["shapes"],
    }
    write_json(directory / (stem + ".json"), candidate)
    source = class_masks(
        [s for _, s in valid_source_shapes(original)], *image.shape[:2]
    )
    views = []
    for title, layers in (
        ("Doctor", source),
        ("Conservative", masks),
        ("Review candidate", actual),
    ):
        view = render_overlay(image, layers, colors, [], alpha)
        cv2.putText(
            view, title, (18, 38), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2
        )
        views.append(view)
    if not cv2.imwrite(str(directory / (stem + ".jpg")), np.hstack(views)):
        raise RuntimeError("Could not write review comparison")
    if info["tier"] == "accepted":
        return shapes, actual


def apply_candidate(document, alternative, info, directory, frame):
    """Write a usable LabelMe fallback before replacing any final shapes."""
    baseline = {**document, "imagePath": relative_image_path(directory, frame)}
    write_json(directory / info["fallback"], baseline)
    shapes, masks = alternative
    for shape in shapes:
        if shape["label"] in info["changed_pixels"]:
            shape["flags"].update(source="sam3_correction", corrected=True)
            shape["source"].update(
                decision=info["action"],
                candidate=info["candidate"],
                fallback=info["fallback"],
                source_shape_index=info.get("source_shape_index"),
                source_label=info.get("source_label"),
                score=info["after_support_iou"],
            )
    document["shapes"] = shapes
    document["surgslot_correction"] = info
    document["surgslot"]["human_labels_authoritative"] = (
        info["issue"] == "incomplete_boundary"
    )
    return masks
