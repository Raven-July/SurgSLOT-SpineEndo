"""Check a one-frame omission of a separate instance of a present manual class."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from .continuity import _coverage, _eligible, _overlaps
from .credibility import _stream
from .io_utils import relative_image_path, write_json
from .prompts import manual_document, prediction_path
from .sam3_geometry import class_masks, mask_shapes, shape_mask, valid_source_shapes
from .track_fusion import mask_iou


@dataclass(frozen=True)
class Gap:
    frame: int
    label: str
    indices: tuple[int, int]
    witness: int
    detections: list[dict]
    paths: list[tuple[int, int, str]]


def plan_gaps(documents, predictions, size, tasks, reserved, blocked):
    """Require two matching instances and a third observation outside the gap."""
    if not predictions:
        return {}
    h, w = size
    scale = min(1.0, 512 / max(h, w))
    small = (max(1, round(w * scale)), max(1, round(h * scale)))
    lookup = {
        (t["anchor"], t["label"]): t for t in tasks if t.get("source") == "manual"
    }

    @lru_cache(maxsize=5)
    def observations(i):
        if not 0 <= i < len(documents):
            return []
        return [
            (
                j,
                s,
                cv2.resize(shape_mask(s, h, w), small, interpolation=cv2.INTER_NEAREST),
            )
            for j, s in valid_source_shapes(manual_document(documents[i]) or {})
        ]

    def usable(i, label):
        return (
            (i, label) in lookup
            and (i, label) not in blocked
            and all(_eligible(s) for _, s, _ in observations(i) if s["label"] == label)
        )

    def pairs(i):
        current = observations(i)
        if not current:
            return
        occupied = np.bitwise_or.reduce([m for _, _, m in current])
        labels = {s["label"] for _, s, _ in current}
        for j, left, a in observations(i - 1):
            label = left["label"]
            if label not in labels or not all(
                usable(k, label) for k in (i - 1, i, i + 1)
            ):
                continue
            for k, right, b in observations(i + 1):
                if label != right["label"] or mask_iou(a, b) < 0.4:
                    continue
                shared = a & b
                if (
                    cv2.countNonZero(shared) < max(32, 0.001 * shared.size)
                    or (shared & occupied).any()
                ):
                    continue
                witness = next(
                    (
                        u
                        for u in (i - 2, i + 2)
                        if usable(u, label)
                        and any(
                            s["label"] == label and _coverage(shared, m) >= 0.7
                            for _, s, m in observations(u)
                        )
                    ),
                    None,
                )
                if witness is None:
                    continue
                region = shape_mask(left, h, w) & shape_mask(right, h, w)
                detections = _overlaps(region, predictions[i])
                if any(
                    r["label"] != label
                    and r["confidence"] >= 0.7
                    and r["coverage"] >= 0.6
                    for r in detections
                ):
                    continue
                yield label, (j, k), witness, detections

    result = {}
    for i in range(1, len(documents) - 1):
        if i in reserved:
            continue
        proposals = list(pairs(i))
        if len(proposals) != 1:
            continue
        label, indices, witness, detections = proposals[0]
        paths = [
            (j, lookup[j, label]["id"], _stream(lookup[j, label], i))
            for j in (i - 1, i + 1)
        ]
        if paths[0][1] != paths[1][1]:
            result[i] = Gap(i, label, indices, witness, detections, paths)
    return result


def _supported_part(region, prediction, record):
    """Ignore stray prediction islands only for proposals in empty space."""
    count, ids = cv2.connectedComponents(prediction)
    support = np.bincount(ids[region > 0], minlength=count)
    support[0] = 0
    total = int(support.sum())
    if not total:
        return None
    best = int(support.argmax())
    record["dominant_share"] = int(support[best]) / total
    if record["dominant_share"] < 0.98:
        return None
    return (ids == best).astype(np.uint8)


def _geometry(gap, documents, masks, work, args, info):
    h, w = args.height, args.width
    raw = []
    sides = []
    for (j, task, stream), index in zip(gap.paths, gap.indices):
        region = shape_mask(documents[j]["shapes"][index], h, w)
        raw.append(region)
        path = prediction_path(work, {"id": task}, j > gap.frame, gap.frame, stream)
        with np.load(path) as sample:
            pred = (sample["probability"] > args.mask_threshold * 255).astype(np.uint8)
            presence = float(sample["presence"])
        info["anchors"].append(
            dict(
                frame_index=j,
                source_shape_index=index,
                task_id=task,
                stream=stream,
                presence=presence,
            )
        )
        part = _supported_part(region, pred, info["anchors"][-1])
        if part is None or presence < 0.9 or mask_iou(region, part) < 0.3:
            return None, "weak_instance_support"
        sides.append(part)
    shared = raw[0] & raw[1]
    proposal = sides[0] & sides[1] & (raw[0] | raw[1])
    current = manual_document(documents[gap.frame])
    for _, s in valid_source_shapes(current):
        proposal &= 1 - shape_mask(s, h, w)
    for m in masks.values():
        proposal &= 1 - m
    pixels = cv2.countNonZero(proposal)
    score = mask_iou(*sides)
    coverage = _coverage(shared, proposal)
    info.update(
        score=score,
        bidirectional_iou=score,
        shared_coverage=coverage,
        pixels=pixels,
        bbox_xywh=list(cv2.boundingRect(proposal)),
    )
    if score < 0.5 or coverage < 0.6 or cv2.connectedComponents(proposal)[0] != 2:
        return None, "weak_bilateral_support"
    existing = masks.get(gap.label)
    if (
        existing is None
        or (cv2.dilate(existing, np.ones((3, 3), np.uint8)) & proposal).any()
    ):
        return None, "not_detached"
    if score < 0.7 or coverage < 0.85 or pixels > 0.5 * cv2.countNonZero(existing):
        return proposal, "limited_instance_support"
    return proposal, None


def resolve_gap(gap, documents, doc, masks, work, args, mode, directory, frame):
    info = dict(
        frame_index=gap.frame,
        issue="missing_instance",
        label=gap.label,
        witness_frame_index=gap.witness,
        detections=gap.detections,
        anchors=[],
        tier="insufficient",
        fallback="keep_conservative",
        needs_review=True,
    )
    region, reason = _geometry(gap, documents, masks, work, args, info)
    info["reason"] = reason
    if region is None:
        return info
    apply = mode == "auto" and not reason
    shapes, _ = mask_shapes(
        region,
        gap.label,
        args.min_area,
        0,
        dict(
            automatic=True, needs_review=True, source="sam3_continuity", corrected=apply
        ),
    )
    drawn = class_masks(shapes, *region.shape).get(gap.label)
    if drawn is None or not np.array_equal(region, drawn):
        info["reason"] = "polygon_mismatch"
        return info
    info.update(
        tier="accepted" if apply else "review",
        reason=reason or ("bracketed_missing_instance" if apply else "review_mode"),
        candidate=f"gap_{frame.stem}.json",
    )
    local = {**doc, "imagePath": relative_image_path(directory, frame)}
    if apply:
        info["fallback"] = f"conservative_{frame.stem}.json"
        write_json(directory / info["fallback"], local)
    for shape in shapes:
        shape["source"] = dict(type="sam3", origin="manual", **info)
    result = doc["shapes"] + shapes
    write_json(
        directory / info["candidate"],
        {**local, "shapes": result, "surgslot_continuity": [info]},
    )
    if apply:
        doc["shapes"] = result
    return info
