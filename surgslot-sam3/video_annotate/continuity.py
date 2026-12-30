"""Look for a single inconsistent manual region between stable local observations."""

from __future__ import annotations

import copy
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from .conflicts import LAYERED
from .credibility import _stream, locked
from .io_utils import relative_image_path, write_json
from .prompts import manual_document, prediction_path
from .sam3_geometry import shape_mask, valid_source_shapes
from .track_fusion import mask_iou


@dataclass(frozen=True)
class Transition:
    frame: int
    index: int
    source: str
    target: str
    neighbors: list[dict]
    detections: list[dict]


def _eligible(shape):
    return not (
        locked(shape)
        or (shape.get("flags") or {}).get("automatic")
        or shape["label"] in LAYERED
    )


def _coverage(region, mask):
    return cv2.countNonZero(region & mask) / max(1, cv2.countNonZero(region))


def _overlaps(region, prediction):
    records = []
    for item in prediction.instances:
        if item.mapped_label is None or item.mapped_label in LAYERED:
            continue
        mask = np.zeros_like(region)
        for pts in item.polygons:
            if len(pts) >= 3:
                mask |= shape_mask({"points": pts}, *region.shape)
        coverage = _coverage(region, mask)
        if coverage >= 0.1:
            records.append(
                dict(
                    label=item.mapped_label,
                    confidence=item.confidence,
                    instance_id=item.instance_id,
                    coverage=coverage,
                )
            )
    return records


def find_transitions(documents, predictions, size, reserved):
    """Static overlap is a cheap screen. Each hypothesis still needs fresh SAM paths."""
    if not predictions:
        return []
    h, w = size
    scale = min(1.0, 512 / max(h, w))
    small = (max(1, round(w * scale)), max(1, round(h * scale)))

    def small_mask(shape):
        return cv2.resize(
            shape_mask(shape, h, w), small, interpolation=cv2.INTER_NEAREST
        )

    @lru_cache(maxsize=5)
    def layers(frame):
        layers = {}
        for _, shape in valid_source_shapes(manual_document(documents[frame]) or {}):
            if _eligible(shape):
                label = shape["label"]
                layers.setdefault(label, np.zeros(small[::-1], np.uint8))
                layers[label] |= small_mask(shape)
        return layers

    result = []
    for i in range(2, len(documents) - 2):
        if i in reserved:
            continue
        manual = valid_source_shapes(manual_document(documents[i]) or {})
        if not manual:
            continue
        counts = Counter(s["label"] for _, s in manual)
        blocked = {s["label"] for _, s in manual if not _eligible(s)}
        nearby = [(j, layers(j)) for j in (i - 2, i - 1, i + 1, i + 2)]
        if not all(m for _, m in nearby):
            continue
        for j, shape in manual:
            src = shape["label"]
            if src in blocked or counts[src] < 2:
                continue
            region = small_mask(shape)
            if cv2.countNonZero(region) < max(32, 0.001 * region.size):
                continue
            hits = defaultdict(list)
            for k, masks in nearby:
                for label, mask in masks.items():
                    fraction = _coverage(region, mask)
                    if fraction >= 0.1:
                        hits[label].append(dict(frame_index=k, coverage=fraction))
            if src in hits:
                continue
            targets = []
            for label, rows in hits.items():
                strong = {r["frame_index"] for r in rows if r["coverage"] >= 0.4}
                if (
                    {i - 1, i + 1} <= strong
                    and len(strong) >= 3
                    and sum(r["coverage"] >= 0.7 for r in rows) >= 2
                ):
                    targets.append(label)
            if len(targets) != 1 or targets[0] in blocked or not counts[targets[0]]:
                continue
            label = targets[0]
            if any(
                r["coverage"] >= 0.35
                for k, rows in hits.items()
                if k != label
                for r in rows
            ):
                continue
            detections = _overlaps(shape_mask(shape, h, w), predictions[i])
            if any(
                r["label"] != label and r["confidence"] >= 0.7 and r["coverage"] >= 0.6
                for r in detections
            ):
                continue
            result.append(Transition(i, j, src, label, hits[label], detections))
    return result


def isolate_transitions(transitions, documents, held):
    groups = defaultdict(list)
    for item in transitions:
        groups[item.frame, item.source].append(item.index)
    for (i, label), indices in groups.items():
        # Keep at least one unaffected sibling as a propagation seed.
        if (i, label) in held or not any(
            s["label"] == label and j not in indices
            for j, s in valid_source_shapes(manual_document(documents[i]))
        ):
            continue
        held[i, label] = dict(
            frame_index=i,
            label=label,
            shape_index=indices[0],
            shape_indices=indices,
            issue="isolated_label_change",
            action="exclude_outgoing_seed",
            fallback="retain_local_manual_until_verified",
            observations=[
                vars(t) for t in transitions if t.frame == i and t.source == label
            ],
        )


def plan_transitions(transitions, tasks, held):
    lookup = {
        (t["anchor"], t["label"]): t for t in tasks if t.get("source") == "manual"
    }
    plans = defaultdict(list)
    suspicious = {(t.frame, t.source) for t in transitions} | set(held)
    for item in transitions:
        i = item.frame
        keys = [(i - 1, item.target), (i + 1, item.target)]
        if any(key not in lookup or key in suspicious for key in keys):
            continue
        paths = [
            (j, lookup[j, label]["id"], _stream(lookup[j, label], i))
            for j, label in keys
        ]
        plans[i].append((item, paths))
    return plans


def _component(region, mask):
    """Never split a component that joined another source region."""
    _, ids = cv2.connectedComponents(mask)
    labels = np.unique(ids[(region & mask) > 0])
    if len(labels) != 1:
        return None
    return (ids == labels[0]).astype(np.uint8)


def _validate(item, paths, original, masks, work, args, report):
    source = masks.get(item.source)
    if source is None or len(paths) != 2 or len({p[1] for p in paths}) != 2:
        return None, "no_independent_sources"
    region = shape_mask(original["shapes"][item.index], *source.shape)
    part = _component(region, source)
    if part is None or mask_iou(part, region) < 0.7:
        return None, "ambiguous_component"
    report.update(pixels=cv2.countNonZero(part), bbox_xywh=list(cv2.boundingRect(part)))
    for j, s in valid_source_shapes(original):
        if j == item.index:
            continue
        if (part & shape_mask(s, *part.shape)).any():
            return None, "overlapping_manual_region"
    if any((part & m).any() for label, m in masks.items() if label != item.source):
        return None, "overlapping_final_region"
    common = np.ones_like(part)
    for (j, task, stream), step in zip(paths, (-1, 1)):
        if j != item.frame + step:
            return None, "invalid_bracket"
        path = prediction_path(work, {"id": task}, step > 0, item.frame, stream)
        with np.load(path) as sample:
            support = (sample["probability"] > args.mask_threshold * 255).astype(
                np.uint8
            )
            presence = float(sample["presence"])
        report["anchors"].append(
            dict(
                frame_index=j,
                task_id=task,
                stream=stream,
                presence=presence,
                coverage=_coverage(part, support),
            )
        )
        common &= support
    score = min(_coverage(part, common), _coverage(region, common))
    report.update(
        score=score,
        raw_common_coverage=_coverage(region, common),
        component_common_coverage=_coverage(part, common),
    )
    if min(a["presence"] for a in report["anchors"]) < 0.9 or score < 0.6:
        return None, "weak_bilateral_support"
    corroborated = any(
        d["label"] == item.target and d["confidence"] >= 0.8 and d["coverage"] >= 0.85
        for d in item.detections
    )
    if any(d["label"] == item.source and d["coverage"] >= 0.6 for d in item.detections):
        return part, "detector_supports_original"
    if not corroborated and score < 0.75:
        return part, "incomplete_bilateral_support"
    return part, None


def resolve_transitions(
    plans, original, doc, masks, work, args, held, mode, directory, frame
):
    """Relabel only existing whole polygons. No added pixels or propagation feedback."""
    records = []
    replacements = {}
    for item, paths in plans:
        info = dict(
            frame_index=item.frame,
            source_shape_index=item.index,
            source_label=item.source,
            label=item.target,
            anchors=[],
            neighbors=item.neighbors,
            detections=item.detections,
            tier="insufficient",
            fallback="keep_conservative",
            needs_review=True,
        )
        records.append(info)
        part, veto = _validate(item, paths, original, masks, work, args, info)
        info["reason"] = veto
        if part is None:
            continue
        indices = []
        for j, shape in enumerate(doc["shapes"]):
            if shape["label"] != item.source:
                continue
            mask = shape_mask(shape, *part.shape)
            if (part & mask).any():
                if (mask & (1 - part)).any() or j in replacements:
                    indices = []
                    break
                indices.append(j)
        if not indices:
            info["reason"] = "ambiguous_polygons"
            continue
        isolated = held.get((item.frame, item.source), {})
        apply = (
            mode == "auto"
            and not veto
            and item.index in isolated.get("shape_indices", [])
        )
        info.update(
            tier="accepted" if apply else "review",
            reason=veto or ("bracketed_label_change" if apply else "review_mode"),
            candidate=f"transition_{frame.stem}_{item.index}.json",
        )
        if apply:
            info["fallback"] = f"conservative_{frame.stem}.json"
        candidate = copy.deepcopy(doc)
        candidate["imagePath"] = relative_image_path(directory, frame)
        candidate["surgslot_continuity"] = [info]
        for j in indices:
            s = candidate["shapes"][j]
            s["label"] = item.target
            s["flags"] = dict(
                s.get("flags") or {},
                automatic=True,
                needs_review=True,
                source="sam3_continuity",
                corrected=apply,
            )
            s["source"] = dict(type="sam3", origin="manual", **info)
            if apply:
                replacements[j] = s
        write_json(directory / info["candidate"], candidate)
    if replacements:
        backup = {**doc, "imagePath": relative_image_path(directory, frame)}
        write_json(directory / f"conservative_{frame.stem}.json", backup)
        for j, shape in replacements.items():
            doc["shapes"][j] = shape
        doc["surgslot"]["human_labels_authoritative"] = False
    doc["surgslot_continuity"] = records
    return records
