"""Exclude suspect manual prompts from outgoing memory, keeping local fallback."""

from __future__ import annotations

import cv2

from .conflicts import LAYERED
from .credibility import detector_mask, locked
from .prompts import manual_document
from .sam3_geometry import shape_mask, valid_source_shapes
from .track_fusion import mask_iou


def stable_track(context, *, destructive):
    """The detector and its motion history form one prerequisite, not votes."""
    witnesses = context.get("witnesses", [])
    if len(witnesses) != 2 or context["area_ratio"] is None:
        return False
    return (
        context["semantic_fraction"] >= 0.9
        and all(
            w["frame_index"] in context["support_frames"]
            and w["clean"]
            and w["confidence"] >= (0.8 if destructive else 0.7)
            and w["instance_fraction"] >= 0.8
            and w["core_fraction"] >= 0.9
            for w in witnesses
        )
        and context["max_gap"] <= (1 if destructive else 2)
        and context["min_motion_iou"] >= (0.7 if destructive else 0.4)
        and context["min_appearance"] >= (0.8 if destructive else 0.7)
        and context["area_ratio"] <= (1.5 if destructive else 2)
    )


def isolate_seeds(checks, documents, size):
    """Provisional isolation uses only initial observations, before SAM decoding."""
    held = {}
    for i, group in checks.items():
        if len(group) != 1:
            continue
        check = group[0]
        if (
            check.kind not in {"class_conflict", "extra_region"}
            or check.instance.confidence < 0.9
            or not stable_track(check.context, destructive=True)
        ):
            continue
        mask = detector_mask(check, size)
        manual = valid_source_shapes(manual_document(documents[i]))
        matches = []
        supported = False
        for j, shape in manual:
            label = shape["label"]
            if label in LAYERED:
                continue
            region = shape_mask(shape, *size)
            coverage = cv2.countNonZero(mask & region) / max(
                1, cv2.countNonZero(region)
            )
            if check.kind == "class_conflict":
                suspect = (
                    label != check.label
                    and coverage >= 0.95
                    and mask_iou(region, mask) >= 0.7
                )
            else:
                supported |= label == check.label and coverage >= 0.85
                suspect = (
                    label == check.label
                    and coverage <= 0.1
                    and cv2.countNonZero(region) >= 0.1 * cv2.countNonZero(mask)
                )
            if suspect:
                matches.append((j, label, coverage))
        if len(matches) != 1 or (check.kind == "extra_region" and not supported):
            continue
        j, label, coverage = matches[0]
        if any(
            locked(s) or (s.get("flags") or {}).get("automatic")
            for _, s in manual
            if s["label"] == label
        ):
            continue
        held[i, label] = dict(
            frame_index=i,
            label=label,
            shape_index=j,
            track_id=check.track_id,
            issue=check.kind,
            detector_coverage=coverage,
            confidence=check.instance.confidence,
            witnesses=check.context["witnesses"],
            action="exclude_outgoing_seed",
            fallback="retain_local_manual_until_verified",
        )
    return held
