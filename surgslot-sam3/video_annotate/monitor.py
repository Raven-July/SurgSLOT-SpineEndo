"""One bounded correction pass for repeated detector-track anomalies."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from .sam3_geometry import components, shape_mask, valid_source_shapes
from .semantics import core_intersections, doctor_cores
from .track_fusion import compare_samples, index_tracks, mask_iou, read_samples


def sustained_frames(indices):
    """Union of anomalous observations in windows with three hits in five."""
    indices = sorted(set(indices))
    selected = set()
    for start in range(len(indices) - 2):
        if indices[start + 2] - indices[start] <= 4:
            selected.update(indices[start : start + 3])
    return sorted(selected)


def _reference(samples, document, cores, label, args):
    local = (samples[0].probability > args.mask_threshold * 255).astype(np.uint8)
    if label in cores:
        # Compare the proposed boundary with the full matching doctor region.
        # Its eroded core is for selecting positive clicks only.
        parts = []
        for _, shape in valid_source_shapes(document):
            flags = shape.get("flags") or {}
            if shape["label"] != label or flags.get("yolo") or flags.get("rough"):
                continue
            mask = shape_mask(shape, args.height, args.width)
            parts.extend(
                part for part in components(mask) if (part & cores[label] & local).any()
            )
        if parts:
            return np.bitwise_or.reduce(parts), "doctor"
    if 1 in samples and -1 in samples:
        left, right = [
            (samples[side].probability > args.mask_threshold * 255).astype(np.uint8)
            for side in (1, -1)
        ]
        if (
            mask_iou(left, right) >= args.disagreement_iou
            and (left & right & local).any()
        ):
            return left & right, "bidirectional"
    return None, None


def plan_repairs(tasks, records, documents, work, args):
    tracks = index_tracks(tasks, records)
    issues = defaultdict(dict)
    for index, groups in sorted(tracks.items()):
        cores = doctor_cores(
            documents[index], args.height, args.width, args.core_radius
        )
        for key, sides in groups.items():
            samples = read_samples(work, index, sides)
            _, info = compare_samples(samples, args)
            for direction, sample in samples.items():
                if not direction:
                    continue
                mask = (sample.probability > args.mask_threshold * 255).astype(np.uint8)
                if set(core_intersections(mask, cores)) - {key[1]}:
                    info["issues"].append("doctor_core_conflict")
                    break
            if info["issues"]:
                issues[key][index] = info["issues"]

    repairs, events = [], []
    for key, anomalies in issues.items():
        track_id, label = key
        for index in sustained_frames(anomalies):
            event = {
                "frame_index": index,
                "track_id": track_id,
                "label": label,
                "issues": anomalies[index],
                "action": "review_only",
            }
            events.append(event)
            sides = tracks[index][key]
            if 0 not in sides:
                continue
            if "excluded_support" in sides[0]:
                event["reason"] = "isolated_manual_reference"
                continue
            samples = read_samples(work, index, sides)
            cores = doctor_cores(
                documents[index], args.height, args.width, args.core_radius
            )
            reference, kind = _reference(samples, documents[index], cores, label, args)
            if reference is None or set(core_intersections(reference, cores)) - {label}:
                continue
            baseline, _ = compare_samples(samples, args)
            task_id = len(repairs)
            directory = Path(work) / "repairs"
            directory.mkdir(exist_ok=True)
            np.savez_compressed(
                directory / f"prompt_{task_id}.npz",
                reference=reference,
                baseline=baseline,
                local=samples[0].probability > args.mask_threshold * 255,
            )
            event.update(action="reprompt", task=task_id, support=kind)
            repairs.append(
                {
                    "id": task_id,
                    "anchor": index,
                    "track_id": track_id,
                    "source": "repair",
                    "label": label,
                    "spans": [],
                    "refine": [],
                }
            )
    return repairs, events


def run_repair(predictor, state, task, documents, work, args, refine):
    """Only export an improvement. Never feed a correction back into memory."""
    index, label, key = task["anchor"], task["label"], task["track_id"]
    with np.load(Path(work) / f"prompt_{task['id']}.npz") as data:
        reference = data["reference"]
        baseline = data["baseline"]
        local = data["local"].astype(np.uint8)
    cores = doctor_cores(documents[index], args.height, args.width, args.core_radius)
    isolated = predictor.init_state(
        video_height=args.height,
        video_width=args.width,
        num_frames=1,
        offload_video_to_cpu=True,
        offload_state_to_cpu=True,
    )
    isolated["images"] = [state["images"][index]]
    try:
        mask, record = refine(
            predictor,
            isolated,
            reference,
            {"label": label, "flags": {"yolo": True, "rough": True}},
            args,
            cores,
        )
    finally:
        predictor.clear_all_points_in_video(isolated)
    before = mask_iou(baseline, reference)
    after = mask_iou(mask, reference)
    accepted = (
        record["accepted"]
        and after > before
        and after >= args.disagreement_iou
        and mask_iou(mask, local) >= args.disagreement_iou
    )
    if accepted:
        np.savez_compressed(
            Path(work) / f"accepted_{index}_{key}_{label}.npz", mask=mask, score=after
        )
    return {
        "task": task["id"],
        "anchor": index,
        "track_id": key,
        "label": label,
        "components": record["accepted_regions"],
        "refinements": [],
        "accepted": accepted,
        "before_iou": before,
        "after_iou": after,
        "trials": record["trials"],
    }
