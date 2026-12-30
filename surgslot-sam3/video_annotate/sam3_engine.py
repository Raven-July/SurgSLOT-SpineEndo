#!/usr/bin/env python3
"""SurgSLOT-SAM3 refinement and bidirectional propagation engine.

Refine human regions by default, then propagate the accepted anchor masks.
Only rejected manual refinements may fall back to the original region.
Missing labels are never interpreted as negative labels or background.
"""
import argparse
import copy
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
import traceback

import cv2
import numpy as np
from PIL import Image

from .prompts import (
    is_yolo,
    manual_document,
    prediction_path,
    spatial_prompt,
    track_tasks,
)
from .track_fusion import index_tracks, supplement_frame
from .monitor import run_repair
from .instrument_guard import baseline_frame, isolate_collapsed, write_fallback
from .conflicts import hold_conflicts
from .credibility import assess, glare_limits
from .continuity import resolve_transitions
from .instance_gap import resolve_gap
from .detector_gap import resolve_detector_gap, run_probe
from .correction import apply_candidate, export_candidate
from .restart import manual_entries
from .spatial import add_spatial, generate_spatial
from .semantics import doctor_cores
from .sam3_geometry import (
    class_masks,
    clean_candidate,
    components,
    coordinate_boundaries,
    filter_source_shapes,
    fuse_predictions,
    mask_shapes,
    overlap_pairs,
    positive_core,
    refinement_points,
    render_overlay,
    shape_mask,
    temporal_consensus,
    valid_source_shapes,
)

ROOT = Path(__file__).resolve().parents[2]
SAM3_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "inputs/manual/example_case"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def natural_key(path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def read_sequence(input_dir, anchor_every=1, args=None):
    frames = sorted(
        (p for p in input_dir.iterdir() if p.suffix.lower() in EXTENSIONS),
        key=natural_key,
    )
    if not frames or len({p.stem for p in frames}) != len(frames):
        raise ValueError("No images, or duplicate image stems")
    documents, sizes, hashes, anchors = [], [], {}, {}
    for index, frame in enumerate(frames):
        with Image.open(frame) as image:
            width, height = image.size
        sizes.append((height, width))
        ann, doc = frame.with_suffix(".json"), None
        if ann.exists():
            raw = ann.read_bytes()
            hashes[ann.name] = hashlib.sha256(raw).hexdigest()
            original = json.loads(raw)
            # Explicitly held-out JSONs are evaluation data, never output hints.
            if index % anchor_every == 0:
                doc = original
                if (doc.get("imageHeight"), doc.get("imageWidth")) != (height, width):
                    raise ValueError(f"Image/JSON dimensions differ: {ann}")
                if args is not None:
                    filter_source_shapes(doc, height, width, args)
                for _, shape in valid_source_shapes(doc):
                    if not shape_mask(shape, height, width).any():
                        raise ValueError(
                            f"Empty/out-of-frame region in {ann}: {shape['label']}"
                        )
                    anchors.setdefault(shape["label"], set()).add(index)
        documents.append(doc)
    if len(set(sizes)) != 1 or not anchors:
        raise ValueError(
            "All frames must have equal dimensions and at least one annotated region"
        )
    return (
        frames,
        documents,
        {k: sorted(v) for k, v in sorted(anchors.items())},
        sizes[0],
        hashes,
    )


def selected_for_refinement(shape, index, args):
    flags = shape.get("flags") or {}
    return (
        args.refine
        and not (flags.get("preserve") or flags.get("no_refine"))
        and (not args.refine_label or shape["label"] in args.refine_label)
        and (not args.refine_frame or index + 1 in args.refine_frame)
    )


def make_tasks(anchors, documents, args, *, held=None):
    """Keep doctor adjacency independent of provisional detector anchors."""
    manual_docs = [manual_document(doc) for doc in documents]
    manual_anchors = {}
    for label, indices in anchors.items():
        valid = [
            i
            for i in indices
            if any(
                s["label"] == label and not is_yolo(s)
                for _, s in valid_source_shapes(manual_docs[i])
            )
        ]
        if valid:
            manual_anchors[label] = valid
    held = held or {}
    local_only = []
    for (i, label), risk in held.items():
        if not any(
            s["label"] == label
            and j not in risk.get("shape_indices", [risk["shape_index"]])
            for j, s in valid_source_shapes(manual_docs[i])
        ):
            manual_anchors[label].remove(i)
            local_only.append((i, label, risk["shape_index"]))
    tasks = _manual_tasks(manual_anchors, manual_docs, args)
    for i, label, j in local_only:
        tasks.append(dict(id=len(tasks), anchor=i, label=label, refine=[j], spans=[]))
    for task in tasks:
        task["source"] = "manual"
        risk = held.get((task["anchor"], task["label"]))
        if risk:
            task["excluded_seed"] = risk["shape_index"]
            task["excluded_indices"] = risk.get("shape_indices", [risk["shape_index"]])
        if task["label"] == "bubble":
            for span in task["spans"] + task.get("temporal_spans", []):
                distance = min(2, abs(span["end"] - task["anchor"]))
                span["end"] = task["anchor"] + (-1 if span["reverse"] else 1) * distance
    detector_tasks = track_tasks(documents, len(tasks))
    for task in detector_tasks:
        risk = held.get((task["anchor"], task["label"]))
        if risk:
            # A separate detector branch must not borrow suspect positive clicks.
            task["excluded_support"] = risk["shape_index"]
            task["excluded_indices"] = risk.get("shape_indices", [risk["shape_index"]])
    return tasks + detector_tasks


def _manual_tasks(anchors, documents, args):
    """Each missing frame receives only its adjacent same-class anchors."""
    tasks, nframes = [], len(documents)
    for label, indices in anchors.items():
        for pos, anchor in enumerate(indices):
            previous = indices[pos - 1] if pos else -1
            following = indices[pos + 1] if pos + 1 < len(indices) else nframes
            spans = []
            if anchor - previous > 1:
                spans.append({"reverse": True, "end": previous + 1})
            if following - anchor > 1:
                spans.append({"reverse": False, "end": following - 1})
            refine = [
                i
                for i, s in valid_source_shapes(documents[anchor])
                if s["label"] == label and selected_for_refinement(s, anchor, args)
            ]
            if spans or refine:
                tasks.append(
                    {
                        "id": len(tasks),
                        "label": label,
                        "anchor": anchor,
                        "spans": spans,
                        "refine": refine,
                    }
                )
    if args.refine and args.temporal_stride > 0:
        lookup = {(t["label"], t["anchor"]): t for t in tasks}
        for label, indices in anchors.items():
            if len(indices) < 2 or (
                args.refine_label and label not in args.refine_label
            ):
                continue
            keys = [indices[0]]
            for index in indices[1:]:
                if index - keys[-1] >= args.temporal_stride:
                    keys.append(index)
            if keys[-1] != indices[-1]:
                keys.append(indices[-1])
            for position, anchor in enumerate(keys):
                task = lookup.get((label, anchor))
                if task is None:
                    task = {
                        "id": len(tasks),
                        "label": label,
                        "anchor": anchor,
                        "refine": [],
                        "spans": [],
                    }
                    tasks.append(task)
                spans = []
                if position:
                    spans.append({"reverse": True, "end": keys[position - 1]})
                if position + 1 < len(keys):
                    spans.append({"reverse": False, "end": keys[position + 1]})
                task["temporal_spans"] = spans
    return tasks


def check_refinement(seed, prediction, args, rough=False):
    """Reject displacement/leakage; allow editing in a bounded neighbourhood."""
    seed = seed.astype(np.uint8)
    prediction = prediction.astype(np.uint8)
    area = int(seed.sum())
    count, ids = cv2.connectedComponents(prediction, connectivity=8)
    touched = np.unique(ids[seed.astype(bool)])
    touched = touched[touched != 0]
    candidate = (
        np.isin(ids, touched).astype(np.uint8) if len(touched) else np.zeros_like(seed)
    )
    ratio = float(candidate.sum() / area)
    metrics = {
        "seed_coverage": float((candidate & seed).sum() / area),
        "area_ratio": ratio,
        "clipped_pixels": 0,
    }
    if not prediction.any():
        return seed.copy(), False, "empty", metrics
    if not candidate.any():
        return seed.copy(), False, "displaced", metrics
    if ratio > args.max_area_ratio:
        return seed.copy(), False, "excessive_area", metrics
    ys, xs = np.nonzero(seed)
    radius = min(
        args.max_expand_px, max(2.0, 0.5 * min(np.ptp(xs) + 1, np.ptp(ys) + 1))
    )
    outside_distance = cv2.distanceTransform(1 - seed, cv2.DIST_L2, 5)
    bounded = candidate & (outside_distance <= radius).astype(np.uint8)
    metrics["clipped_pixels"] = int(candidate.sum() - bounded.sum())
    metrics["seed_coverage"] = float((bounded & seed).sum() / area)
    metrics["area_ratio"] = float(bounded.sum() / area)
    minimum = args.rough_seed_coverage if rough else args.min_seed_coverage
    if metrics["seed_coverage"] < minimum:
        return seed.copy(), False, "lost_seed", metrics
    core = positive_core(seed, args.core_radius) if not rough else np.zeros_like(seed)
    metrics["restored_core_pixels"] = int(np.count_nonzero(core & (1 - bounded)))
    bounded |= core
    metrics["seed_coverage"] = float((bounded & seed).sum() / area)
    metrics["area_ratio"] = float(bounded.sum() / area)
    return bounded, True, "accepted", metrics


def refine_shape(predictor, state, mask, shape, args, cores=None):
    """Decode in an isolated single-frame state; retry uncovered positive cores."""
    refined, trials, accepted_regions = np.zeros_like(mask), [], 0
    rough = bool((shape.get("flags") or {}).get("rough"))
    spatial_only = bool((shape.get("flags") or {}).get("spatial_only"))
    cores = cores or {}
    for region in components(mask):
        points, labels = spatial_prompt(region, shape["label"], cores, args)
        for attempt in range(args.refine_attempts):
            predictor.clear_all_points_in_video(state)
            _, _, _, logits = predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=0,
                obj_id=1,
                points=points,
                labels=labels,
                clear_old_points=True,
            )
            prediction = (
                (logits[0, 0].sigmoid() > args.mask_threshold)
                .cpu()
                .numpy()
                .astype(np.uint8)
            )
            candidate, accepted, reason, metrics = check_refinement(
                region, prediction, args, rough
            )
            if accepted and spatial_only:
                # Only the split, doctor-supported region may supply new pixels.
                metrics["outside_spatial_support"] = cv2.countNonZero(
                    candidate & (1 - region)
                )
                candidate &= region
            if (
                accepted
                and is_yolo(shape)
                and any(
                    (candidate & core).any()
                    for label, core in cores.items()
                    if label != shape["label"]
                )
            ):
                accepted, reason = False, "expanded_into_doctor_core"
            support = cores.get(shape["label"])
            if accepted and is_yolo(shape) and support is not None:
                trusted = region & support
                if trusted.any() and not (candidate & trusted).any():
                    accepted, reason = False, "lost_doctor_prompt"
            trials.append({"attempt": attempt + 1, "reason": reason, **metrics})
            if accepted:
                accepted_regions += 1
                break
            missing = region & (1 - prediction)
            if spatial_only:
                missing &= cores[shape["label"]]
            if not missing.any():
                break
            distance = cv2.distanceTransform(missing, cv2.DIST_L2, 5)
            y, x = np.unravel_index(distance.argmax(), distance.shape)
            points = np.concatenate(
                [points, [[x / mask.shape[1], y / mask.shape[0]]]]
            ).astype(np.float32)
            labels = np.append(labels, np.int32(1))
        if accepted or not is_yolo(shape):
            refined |= candidate
    if is_yolo(shape) and accepted_regions:
        polygons, _ = mask_shapes(
            refined, shape["label"], args.min_area, args.polygon_epsilon
        )
        if not polygons:
            trials.append({"reason": "contour_filtered", "clipped_pixels": 0})
            refined.fill(0)
            accepted_regions = 0
    return refined, {
        "accepted": accepted_regions > 0,
        "accepted_regions": accepted_regions,
        "trials": trials,
        "changed_pixels": int(np.count_nonzero(refined != mask)),
        "seed_coverage": float((refined & mask).sum() / mask.sum()),
        "area_ratio": float(refined.sum() / mask.sum()),
        "iou_with_original": float(
            (refined & mask).sum() / max(1, (refined | mask).sum())
        ),
    }


class ReversedFrames:
    """Index view over CPU frames; does not duplicate the image tensor."""

    def __init__(self, frames):
        self.frames = frames

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self.frames[len(self) - 1 - index]


def propagate_region(predictor, state, region, anchor, end, reverse):
    import torch

    # Native reverse=True works for short memory, but the current SurgSLOT
    # _update_long_mem_candidates uses frame_idx - 1. Reversing the frame view
    # lets the unchanged forward path update long memory in both directions.
    images = state["images"]
    nframes = state["num_frames"]
    predictor.clear_all_points_in_video(state)
    state["cached_features"].clear()  # Same index must not refer to another image.
    if reverse:
        state["images"] = ReversedFrames(images)
    model_anchor = nframes - 1 - anchor if reverse else anchor
    try:
        predictor.add_new_mask(
            inference_state=state,
            frame_idx=model_anchor,
            obj_id=1,
            mask=torch.from_numpy(region).float(),
        )
        for index, _, _, logits, presence in predictor.propagate_in_video(
            inference_state=state,
            start_frame_idx=model_anchor,
            max_frame_num_to_track=abs(end - anchor),
            reverse=False,
            propagate_preflight=True,
            tqdm_disable=True,
        ):
            index = nframes - 1 - index if reverse else index
            yield index, logits, presence
    finally:
        predictor.clear_all_points_in_video(state)
        state["images"] = images
        state["cached_features"].clear()


def run_task(predictor, state, task, documents, work, args):
    import torch

    anchor, label = task["anchor"], task["label"]
    height, width = state["video_height"], state["video_width"]
    seed, refinements = np.zeros((height, width), dtype=np.uint8), []
    detector = task.get("source") == "yolo"
    restarting = task.get("source") == "manual_restart"
    if restarting:
        with np.load(Path(work) / f"seed_{task['id']}.npz") as data:
            seed = data["mask"]
    cores = (
        doctor_cores(
            documents[anchor],
            height,
            width,
            args.core_radius,
            exclude_indices=task.get("excluded_indices", ()),
        )
        if detector
        else {}
    )
    refine_state = None
    if task["refine"]:
        # No propagation memory, reversed frame view, or frame-index cache can
        # affect anchor refinement. Reuse only this actual frame's image features.
        cached = state["cached_features"].get(anchor)
        refine_state = predictor.init_state(
            video_height=height,
            video_width=width,
            num_frames=1,
            cached_features={0: cached} if cached is not None else None,
            offload_video_to_cpu=True,
            offload_state_to_cpu=True,
        )
        refine_state["images"] = [state["images"][anchor]]
    for shape_index, shape in valid_source_shapes(documents[anchor]):
        if restarting or shape["label"] != label or is_yolo(shape) != detector:
            continue
        if detector and shape_index not in task["refine"]:
            continue
        mask = shape_mask(shape, height, width)
        if shape_index in task["refine"]:
            mask, record = refine_shape(
                predictor, refine_state, mask, shape, args, cores
            )
            record.update(
                {
                    "source": task.get("source", "manual"),
                    "track_id": task.get("track_id"),
                    "fallback": (
                        None
                        if record["accepted"]
                        else ("withdrawn" if detector else "manual")
                    ),
                    "frame": anchor,
                    "frame_1based": anchor + 1,
                    "shape_index": shape_index,
                    "label": label,
                }
            )
            refinements.append(record)
            if detector and not record["accepted"]:
                continue
            np.savez_compressed(
                Path(work) / f"refined_{anchor:05d}_{shape_index:05d}.npz", mask=mask
            )
        if shape_index not in task.get("excluded_indices", ()):
            seed |= mask
    spatial = []
    if "excluded_seed" not in task:
        spatial = generate_spatial(
            predictor, refine_state, task, documents[anchor], work, args, refine_shape
        )
    if refine_state is not None:
        cached = refine_state["cached_features"].get(0)
        if cached is not None:
            state["cached_features"] = {anchor: cached}
        predictor.clear_all_points_in_video(refine_state)
        del refine_state
    region_count = 0
    # Independent temporary components avoid both mutual exclusion and large
    # object batches. add_new_mask itself edits other overlapping mask prompts.
    for region in components(seed):
        region_count += 1
        propagation_spans = [(s, "prediction") for s in task["spans"]]
        propagation_spans += [(s, "temporal") for s in task.get("temporal_spans", [])]
        propagation_spans += [(s, "review") for s in task.get("review_spans", [])]
        for span, stream in propagation_spans:
            for index, logits, presence in propagate_region(
                predictor, state, region, anchor, span["end"], span["reverse"]
            ):
                if index == anchor:
                    continue
                probability = logits[0, 0].float().sigmoid()
                presence_score = float(presence.reshape(-1)[0].sigmoid())
                if presence_score < args.presence_threshold:
                    probability.zero_()
                probability = (probability * 255).round().to(torch.uint8).cpu().numpy()
                path = prediction_path(work, task, span["reverse"], index, stream)
                if path.exists():
                    with np.load(path) as old:
                        probability = np.maximum(probability, old["probability"])
                        presence_score = max(presence_score, float(old["presence"]))
                np.savez_compressed(
                    path, probability=probability, presence=presence_score
                )
        predictor.clear_all_points_in_video(state)
    return {
        "task": task["id"],
        "spatial": spatial,
        "source": task.get("source", "manual"),
        "track_id": task.get("track_id"),
        "confidence": task.get("confidence"),
        "label": label,
        "anchor": anchor,
        "components": region_count,
        "refinements": refinements,
    }


def gpu_worker(gpu, tasks, documents, frame_dir, work, args):
    """One unchanged SurgSLOT tracker per GPU; fresh memory per direction/region."""
    try:
        os.environ.setdefault("OMP_NUM_THREADS", "2")
        os.environ.setdefault("USE_PERFLIB", "0")
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        sys.path.insert(0, str(SAM3_ROOT))
        import torch

        torch.set_num_threads(2)
        torch.cuda.set_device(gpu)
        from sam3.model_builder import build_surgslot_sam3_predictor

        print(
            f"[GPU {gpu}] loading SurgSLOT-SAM3; {len(tasks)} anchor tasks", flush=True
        )
        predictor = (
            build_surgslot_sam3_predictor(
                checkpoint_path=str(args.checkpoint),
                image_size=args.image_size,
                use_fa3=False,
                apply_postprocessing=False,
            )
            .cuda()
            .eval()
        )
        predictor.non_overlap_masks_for_output = False
        predictor.non_overlap_masks_for_mem_enc = False
        state = predictor.init_state(
            video_path=str(frame_dir),
            offload_video_to_cpu=True,
            offload_state_to_cpu=True,
            async_loading_frames=False,
        )
        results = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for task in tasks:
                started = time.monotonic()
                if task.get("source") == "detector_probe":
                    result = run_probe(
                        predictor,
                        state,
                        task,
                        work,
                        args,
                        refine_shape,
                        propagate_region,
                    )
                elif task.get("source") == "repair":
                    result = run_repair(
                        predictor, state, task, documents, work, args, refine_shape
                    )
                else:
                    result = run_task(predictor, state, task, documents, work, args)
                results.append(result)
                print(
                    f"[GPU {gpu}] {task['label']} anchor={task['anchor'] + 1}: "
                    f"{result['components']} components, {time.monotonic() - started:.1f}s",
                    flush=True,
                )
        torch.cuda.synchronize()
        write_json(
            Path(work) / f"worker_{gpu}.json",
            {
                "gpu": gpu,
                "device": torch.cuda.get_device_name(gpu),
                "pid": os.getpid(),
                "peak_allocated_mb": round(
                    torch.cuda.max_memory_allocated() / 2**20, 1
                ),
                "results": results,
            },
        )
    except Exception:
        write_json(
            Path(work) / f"worker_{gpu}_error.json",
            {"traceback": traceback.format_exc()},
        )
        traceback.print_exc()
        raise


def launch_workers(gpus, tasks, documents, frame_dir, work, args):
    buckets, loads = [[] for _ in gpus], [0 for _ in gpus]
    groups = {}
    for task in tasks:
        groups.setdefault(task["anchor"], []).append(task)

    def cost(group):
        return sum(
            2
            + len(t["refine"])
            + sum(abs(s["end"] - t["anchor"]) for s in t["spans"])
            + sum(abs(s["end"] - t["anchor"]) for s in t.get("temporal_spans", []))
            for t in group
        )

    for group in sorted(groups.values(), key=cost, reverse=True):
        target = min(range(len(gpus)), key=lambda i: loads[i])
        buckets[target].extend(group)
        loads[target] += cost(group)
    context = mp.get_context("spawn")
    workers = [
        context.Process(
            target=gpu_worker, args=(gpu, bucket, documents, frame_dir, work, args)
        )
        for gpu, bucket in zip(gpus, buckets)
    ]
    try:
        for worker in workers:
            worker.start()
        while any(worker.is_alive() for worker in workers):
            for worker in workers:
                worker.join(timeout=0.2)
            if any(worker.exitcode not in (None, 0) for worker in workers):
                raise RuntimeError(f"GPU worker failed; see {work}/worker_*_error.json")
        if any(worker.exitcode != 0 for worker in workers):
            raise RuntimeError(f"GPU worker failed; see {work}")
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
        for worker in workers:
            if worker.pid is not None:
                worker.join()
    return [json.loads((Path(work) / f"worker_{gpu}.json").read_text()) for gpu in gpus]


def apply_refinements(document, frame_index, records, work, args):
    """Replace accepted source shapes in the actual exported candidate document."""
    doc = copy.deepcopy(document)
    selected = {(r["frame"], r["shape_index"]): r for r in records}
    shapes = []
    for index, shape in valid_source_shapes(doc):
        record = selected.get((frame_index, index))
        if is_yolo(shape) and (record is None or not record["accepted"]):
            if record is not None:
                record["export_changed"] = False
            continue
        if (
            record is None
            or not record["accepted"]
            or (not record["changed_pixels"] and not is_yolo(shape))
        ):
            shapes.append(shape)
            if record is not None:
                record["export_changed"] = False
            continue
        with np.load(Path(work) / f"refined_{frame_index:05d}_{index:05d}.npz") as data:
            polygons, holes = mask_shapes(
                data["mask"], shape["label"], args.min_area, args.polygon_epsilon
            )
        record["holes_split"] = holes
        record["export_changed"] = bool(polygons)
        record["exported_polygons"] = len(polygons)
        if not polygons:
            record["export_reason"] = "contour_filtered"
            if not is_yolo(shape):
                shapes.append(shape)
            continue
        for polygon in polygons:
            flags = dict(shape.get("flags") or {})
            flags.update(
                automatic=True,
                refined=True,
                needs_review=bool(
                    is_yolo(shape)
                    or holes
                    or any(t["clipped_pixels"] for t in record["trials"])
                ),
            )
            polygon.update(
                group_id=shape.get("group_id"),
                flags=flags,
                description=shape.get("description", ""),
                source_shape_index=index,
                source=copy.deepcopy(shape.get("source"))
                or {
                    "type": "manual",
                    "frame_index": frame_index,
                    "score": record.get("seed_coverage", 1.0),
                },
            )
        shapes.extend(polygons)
    doc["shapes"] = shapes
    if any(r["frame"] == frame_index for r in records) or doc.get(
        "surgslot_filtered_shapes"
    ):
        doc["surgslot_original_shapes"] = copy.deepcopy(document["shapes"])
        doc["surgslot_refinement"] = [r for r in records if r["frame"] == frame_index]
    return doc


def improve_frame_masks(doc, original_masks, temporal_inputs, args, frame_index=0):
    height, width = args.height, args.width
    masks = class_masks(doc["shapes"], height, width)
    before = {label: m.copy() for label, m in masks.items()}
    scores, evidence = {}, {}
    locked = {
        s["label"]
        for s in doc["shapes"]
        if (s.get("flags") or {}).get("preserve")
        or (s.get("flags") or {}).get("no_refine")
    }
    automatic = {
        s["label"] for s in doc["shapes"] if (s.get("flags") or {}).get("automatic")
    }
    removed = {r["shape_index"] for r in doc.get("surgslot_filtered_shapes", [])}
    # Conservatively lock a whole class if one of its source regions is excluded.
    # Class-level merging must not silently edit an explicitly protected polygon.
    locked.update(
        s["label"]
        for i, s in enumerate(doc.get("surgslot_original_shapes", doc["shapes"]))
        if i not in removed and not selected_for_refinement(s, frame_index, args)
    )
    trusted_masks = class_masks(
        [
            s
            for i, s in enumerate(doc.get("surgslot_original_shapes", doc["shapes"]))
            if i not in removed
            and s["label"] in original_masks
            and not (s.get("flags") or {}).get("rough")
        ],
        height,
        width,
    )
    for label in set(masks) | set(temporal_inputs):
        local = masks.get(label, np.zeros((height, width), np.uint8))
        source = original_masks.get(label, np.zeros_like(local))
        trusted = trusted_masks.get(label, np.zeros_like(local))
        if label in locked:
            continue
        if temporal_inputs.get(label):
            candidates, anchor_ids = temporal_inputs[label]
            local, scores[label], evidence[label] = temporal_consensus(
                local, source, candidates, args, trusted
            )
            evidence[label]["anchors"] = anchor_ids
            automatic.add(label)
        if label in automatic:
            local = clean_candidate(local, source, label, args)
            local |= positive_core(trusted, args.core_radius)
        masks[label] = local
    held = []
    if masks.keys() - original_masks.keys() and trusted_masks:
        cores = {
            label: positive_core(mask, args.core_radius)
            for label, mask in trusted_masks.items()
        }
        held = hold_conflicts(masks, original_masks, cores)
    coordination = {"resolved_pixels": 0, "ambiguous_pixels": 0}
    if args.coordinate_boundaries:
        masks, coordination = coordinate_boundaries(
            masks, original_masks, scores, locked
        )
    coordination["held_components"] = held
    changed = {
        label
        for label, mask in masks.items()
        if label not in before or not np.array_equal(mask, before[label])
    }
    shapes = [s for s in doc["shapes"] if s["label"] not in changed]
    for label in sorted(changed):
        source_shapes = [
            shape
            for shape in doc.get("surgslot_original_shapes", doc["shapes"])
            if shape["label"] == label
        ]
        source_types = {
            "yolo" if (shape.get("flags") or {}).get("yolo") else "manual"
            for shape in source_shapes
        }
        yolo_confidences = [
            float((shape.get("flags") or {}).get("yolo_confidence"))
            for shape in source_shapes
            if (shape.get("flags") or {}).get("yolo_confidence") is not None
        ]
        provenance = "+".join(sorted(source_types)) or "sam3_propagation"
        output_flags = {
            "automatic": True,
            "temporal": bool(evidence.get(label, {}).get("used")),
            "refined": label in original_masks,
            "needs_review": False,
            "source": provenance,
        }
        if yolo_confidences:
            output_flags["yolo_confidence_max"] = max(yolo_confidences)
        polygons, holes = mask_shapes(
            masks[label],
            label,
            args.min_area,
            args.polygon_epsilon,
            output_flags,
        )
        for polygon in polygons:
            polygon["flags"]["needs_review"] = bool(holes)
            polygon["source_shape_indices"] = [
                i
                for i, s in enumerate(doc.get("surgslot_original_shapes", []))
                if s["label"] == label
            ]
        shapes.extend(polygons)
    doc["shapes"] = shapes
    # Report the masks that LabelMe will actually draw after polygon conversion.
    return class_masks(shapes, height, width), evidence, coordination, changed


def export_results(
    frames,
    documents,
    anchors,
    tasks,
    work,
    output,
    visual,
    args,
    refinements=None,
    *,
    restarts=None,
    spatial_records=None,
    checks=None,
    review_directory=None,
    held=None,
    correction_mode="conservative",
    continuity=None,
    gaps=None,
    detector_gaps=None,
):
    refinements = refinements or []
    restarts = restarts or {}
    spatial_records = spatial_records or []
    checks = checks or {}
    continuity = continuity or {}
    gaps = gaps or {}
    detector_gaps = detector_gaps or {}
    probes = []
    transitions = []
    held = held or {}
    quality = []
    held_count = 0
    tracks = index_tracks(tasks, refinements)
    original_tracks, affected = tracks, {}
    if correction_mode == "auto" and review_directory is not None:
        tracks, affected = isolate_collapsed(
            tracks, tasks, refinements, documents, work, args
        )
    isolation_log = []
    manual_labels_in_video = {
        shape["label"]
        for document in documents
        if document
        for _, shape in valid_source_shapes(document)
        if not is_yolo(shape)
    }
    by_frame = manual_entries(tasks)
    temporal_by_frame = manual_entries(tasks, temporal=True)
    filtered_count = temporal_class_frames = boundary_resolved_pixels = 0
    local_fallback_count = 0
    final_automatic_count = final_propagated_count = 0
    extra = {g.target.mapped_label for g in detector_gaps.values()} - anchors.keys()
    palette = list(anchors) + sorted(extra)
    colors = {
        label: tuple(
            int(c)
            for c in cv2.cvtColor(
                np.uint8([[[i * 179 // len(palette), 190, 245]]]), cv2.COLOR_HSV2BGR
            )[0, 0]
        )
        for i, label in enumerate(palette)
    }
    write_json(
        visual / "legend.json", {k: {"rgb": list(v[::-1])} for k, v in colors.items()}
    )
    width, height = args.width, args.height
    writer = cv2.VideoWriter(
        str(visual / "preview.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (width + width % 2, height + height % 2),
    )
    if not writer.isOpened():
        raise RuntimeError("OpenCV MP4 writer failed to open")
    reviews, generated, preserved, hole_count, source_count, replaced = (
        [],
        0,
        0,
        0,
        0,
        0,
    )
    try:
        for index, frame in enumerate(frames):
            doc = (
                copy.deepcopy(documents[index])
                if documents[index] is not None
                else {"version": "7.5.0", "flags": {}, "shapes": []}
            )
            raw_manual = copy.deepcopy(doc.get("shapes", []))
            yolo_source_count = sum(is_yolo(s) for _, s in valid_source_shapes(doc))
            doc = manual_document(doc)
            manual = [copy.deepcopy(shape) for _, shape in valid_source_shapes(doc)]
            filtered = doc.get("surgslot_filtered_shapes", [])
            filtered_count += len(filtered)
            source_count += len(raw_manual)
            doc = apply_refinements(doc, index, refinements, work, args)
            frame_records = [r for r in refinements if r["frame"] == index]
            changed_records = [r for r in frame_records if r.get("export_changed")]
            replaced += len(changed_records)
            local_fallback_count += len(manual) - sum(
                r.get("source") != "yolo" for r in changed_records
            )
            manual_labels = {s["label"] for s in manual}
            automatic_labels = {
                s["label"] for s in doc["shapes"] if s.get("flags", {}).get("automatic")
            }
            evidence, reasons = {}, []
            for item in doc.get("surgslot_input_evidence", {}).get("yolo", []):
                if item["status"] in {"review", "insufficient_geometry"} or item.get(
                    "label_switch"
                ):
                    reasons.append(
                        {
                            "type": "semantic_review",
                            "label": item["mapped_label"],
                            "track_id": item["track_id"],
                            "instance_id": item["instance_id"],
                            "reason": item.get("decision", item["status"]),
                            "label_switch": item.get("label_switch", False),
                        }
                    )
            for record in frame_records:
                if not record["accepted"]:
                    reasons.append(
                        {
                            "type": "refinement_rejected",
                            "source": record.get("source", "manual"),
                            "track_id": record.get("track_id"),
                            "label": record["label"],
                            "shape_index": record["shape_index"],
                            "reason": record["trials"][-1]["reason"],
                        }
                    )
                elif any(t["clipped_pixels"] for t in record["trials"]):
                    reasons.append(
                        {
                            "type": "refinement_clipped",
                            "label": record["label"],
                            "shape_index": record["shape_index"],
                        }
                    )
                if record.get("holes_split"):
                    reasons.append(
                        {
                            "type": "polygon_holes_split",
                            "label": record["label"],
                            "count": record["holes_split"],
                        }
                    )
                    hole_count += record["holes_split"]
            for label in anchors:
                if label in manual_labels or label not in manual_labels_in_video:
                    continue
                entries = by_frame.get((index, label), [])
                if not entries and label == "bubble":
                    evidence[label] = {
                        "empty": True,
                        "reason": "outside_transient_window",
                    }
                    continue
                if not entries:
                    if any(name == label for _, name in held):
                        evidence[label] = {"empty": True, "reason": "no_safe_anchor"}
                        reasons.append({"type": "no_safe_anchor", "label": label})
                        continue
                    raise RuntimeError(
                        f"Missing propagation: frame={index + 1}, label={label}"
                    )
                candidates = []
                sources = []
                for task, reverse in entries:
                    with np.load(prediction_path(work, task, reverse, index)) as data:
                        candidates.append(
                            (data["probability"], abs(index - task["anchor"]))
                        )
                        sources.append(
                            {
                                "frame_index": task["anchor"],
                                "distance": abs(index - task["anchor"]),
                                "presence": (
                                    float(data["presence"])
                                    if "presence" in data
                                    else None
                                ),
                            }
                        )
                mask, iou = fuse_predictions(candidates, args.mask_threshold)
                if len(sources) == 1 and sources[0]["distance"] > 3 and manual_labels:
                    # Beyond the observed range, presence alone cannot establish
                    # that the class is still visible in an annotated frame.
                    reasons.append(
                        dict(
                            type="distant_one_sided",
                            label=label,
                            sources=sources,
                            held_pixels=int(mask.sum()),
                        )
                    )
                    mask.fill(0)
                evidence[label] = {
                    "manual_sources": sources,
                    "anchors": [t["anchor"] + 1 for t, _ in entries],
                    "bidirectional_iou": iou,
                    "empty": not bool(mask.any()),
                }
                if iou is not None and iou < args.disagreement_iou:
                    reasons.append(
                        {"type": "direction_disagreement", "label": label, "iou": iou}
                    )
                shapes, holes = mask_shapes(
                    mask,
                    label,
                    args.min_area,
                    args.polygon_epsilon,
                    {
                        "automatic": True,
                        "source": "sam3_propagation",
                        "needs_review": True,
                    },
                    "SurgSLOT-SAM3 propagation; review required",
                )
                hole_count += holes
                if holes:
                    reasons.append(
                        {"type": "polygon_holes_split", "label": label, "count": holes}
                    )
                if shapes:
                    automatic_labels.add(label)
                    for shape in shapes:
                        shape["source"] = {
                            "type": "sam3",
                            "origin": "manual",
                            "anchors": sources,
                            "bidirectional_iou": iou,
                        }
                    doc["shapes"].extend(shapes)
                    generated += len(shapes)
            masks = class_masks(doc["shapes"], height, width)
            original_masks = class_masks(manual, height, width)
            temporal_inputs = {}
            if args.refine and args.temporal_stride:
                for label in anchors:
                    entries = temporal_by_frame.get((index, label), [])
                    if not entries:
                        continue
                    candidates = []
                    for task, reverse in entries:
                        with np.load(
                            prediction_path(work, task, reverse, index, "temporal")
                        ) as data:
                            candidates.append(
                                (data["probability"], abs(index - task["anchor"]))
                            )
                    anchor_ids = [t["anchor"] + 1 for t, _ in entries]
                    restart = restarts.get((index, label))
                    if restart:
                        origin = restart["restart_anchor"]
                        path = prediction_path(
                            Path(work) / "repairs",
                            {"id": restart["task"]},
                            index < origin,
                            index,
                        )
                        with np.load(path) as data:
                            candidates.append(
                                (data["probability"], abs(index - origin))
                            )
                        anchor_ids.append(origin + 1)
                    temporal_inputs[label] = candidates, anchor_ids
            temporal_info, coordination, adjusted_labels = (
                {},
                {"resolved_pixels": 0},
                set(),
            )
            if args.refine:
                masks, temporal_info, coordination, adjusted_labels = (
                    improve_frame_masks(
                        doc, original_masks, temporal_inputs, args, index
                    )
                )
                automatic_labels |= adjusted_labels
                temporal_class_frames += sum(
                    v.get("used", False) for v in temporal_info.values()
                )
                boundary_resolved_pixels += coordination["resolved_pixels"]
                for label, info in temporal_info.items():
                    if (index, label) in restarts:
                        info["manual_restart"] = restarts[index, label]
                for conflict in coordination.pop("held_components", []):
                    label = conflict["label"]
                    held_count += 1
                    conflict["source_frames_1based"] = evidence.get(label, {}).get(
                        "anchors", []
                    )
                    reasons.append(conflict)
                    evidence.setdefault(label, {})["held_for_review"] = True
                    evidence[label]["empty"] = label not in masks
            for shape in doc["shapes"]:
                if (shape.get("flags") or {}).get("automatic") and not shape.get(
                    "source"
                ):
                    label = shape["label"]
                    temporal = temporal_info.get(label, {})
                    shape["source"] = {
                        "type": "sam3",
                        "origin": "manual",
                        "frame_index": index if label in manual_labels else None,
                        "anchors": evidence.get(label, {}).get("manual_sources", []),
                        "temporal_frames": [i - 1 for i in temporal.get("anchors", [])],
                        "score": temporal.get(
                            "local_tracking_iou",
                            evidence.get(label, {}).get("bidirectional_iou"),
                        ),
                    }
            image = cv2.imread(str(frame))
            if image is None:
                raise RuntimeError(f"Cannot read image: {frame}")
            if index in affected:
                baseline = baseline_frame(
                    doc,
                    documents[index],
                    masks,
                    original_tracks[index],
                    index,
                    work,
                    args,
                    image,
                )
            track_reports, added = supplement_frame(
                doc,
                documents[index],
                masks,
                tracks.get(index),
                index,
                work,
                args,
                image=image,
            )
            automatic_labels |= added
            observations = [
                assess(check, image, work, args) for check in checks.get(index, [])
            ]
            limits = glare_limits(observations, original_masks, image)
            proposals = [r for r in spatial_records if r["frame_index"] == index]
            automatic_labels |= add_spatial(
                doc, masks, temporal_inputs, proposals, work, args, limits=limits
            )
            for proposal in proposals:
                if proposal["added_pixels"]:
                    reasons.append({"type": "spatial_completion", **proposal})
            for report in track_reports:
                hole_count += report.get("holes_split", 0)
                if report["issues"] or report["added_pixels"]:
                    reasons.append({"type": "detector_track", **report})
            conflicts, _ = overlap_pairs(masks, automatic_labels, original_masks)
            _, manual_overlaps = overlap_pairs(original_masks, set())
            conflict_labels = {label for pair in conflicts for label in pair["labels"]}
            review_labels = conflict_labels | {r.get("label") for r in reasons}
            review_labels.update(result.report["label"] for result in observations)
            for shape in doc["shapes"]:
                if shape.get("flags", {}).get("automatic"):
                    shape["flags"]["needs_review"] = (
                        shape["flags"].get("needs_review", False)
                        or shape["label"] in review_labels
                    )
            # Alternatives must inherit the final flags of every untouched shape.
            alternative = None
            for result in observations:
                alternative = export_candidate(
                    manual_document(documents[index]),
                    doc,
                    masks,
                    result,
                    review_directory,
                    frame,
                    image,
                    colors,
                    args.alpha,
                    mode=correction_mode,
                    held=held,
                    multiple=len(observations) > 1,
                )
                if not alternative:
                    reasons.append({"type": "source_discrepancy", **result.report})
            doc.update(
                {
                    "imagePath": getattr(args, "output_image_paths", {}).get(
                        index, frame.name
                    ),
                    "imageData": None,
                    "imageHeight": height,
                    "imageWidth": width,
                }
            )
            input_evidence = copy.deepcopy(
                (documents[index] or {}).get("surgslot_input_evidence", {})
            )
            manual_source_count = sum(
                not (shape.get("flags") or {}).get("yolo") for shape in manual
            )
            quality.append(
                {
                    "frame_index": index,
                    "manual_shapes": manual_source_count,
                    "manual_available": input_evidence.get(
                        "manual_available", bool(manual)
                    ),
                    "tracks": track_reports,
                    "checks": [result.report for result in observations],
                }
            )
            doc["surgslot"] = {
                "correction_mode": correction_mode,
                "isolated_seeds": [r for (i, _), r in held.items() if i == index],
                "detector_tracks": track_reports,
                "spatial_completion": proposals,
                "frame_index": index,
                "human_labels_authoritative": input_evidence.get(
                    "manual_available", True
                ),
                "boundary_policy": (
                    "refine_with_fallback" if args.refine else "preserve"
                ),
                "automatic": evidence,
                "temporal": temporal_info,
                "boundary_coordination": coordination,
                "source_raw": len(raw_manual),
                "source_valid": len(manual) + yolo_source_count,
                "source_manual": manual_source_count,
                "source_yolo": yolo_source_count,
                "filtered_shapes": filtered,
                "input_evidence": input_evidence,
                "review": reasons,
            }
            if index in affected:
                result = write_fallback(
                    baseline, doc, masks, affected[index], frame, review_directory
                )
                isolation_log.append(dict(frame_index=index, **result))
            if (
                index in detector_gaps
                and index not in affected
                and not observations
                and index not in gaps
                and index not in continuity
                and not input_evidence.get("manual_available", True)
            ):
                probe = resolve_detector_gap(
                    detector_gaps[index],
                    doc,
                    masks,
                    work,
                    args,
                    correction_mode,
                    review_directory,
                    frame,
                    image,
                )
                doc["surgslot_detector_gap"] = probe
                probes.append(probe)
                reasons.append(dict(type="detector_gap", **probe))
                if probe["added_pixels"]:
                    masks = class_masks(doc["shapes"], height, width)
                    automatic_labels.add(probe["label"])
            if index in gaps and not observations:
                gap = resolve_gap(
                    gaps[index],
                    documents,
                    doc,
                    masks,
                    work,
                    args,
                    correction_mode,
                    review_directory,
                    frame,
                )
                doc["surgslot_continuity"] = [gap]
                transitions.append(gap)
                reasons.append(dict(type="missing_instance", **gap))
                if gap["tier"] == "accepted":
                    masks = class_masks(doc["shapes"], height, width)
                    automatic_labels.add(gap["label"])
                    conflicts, _ = overlap_pairs(
                        masks, automatic_labels, original_masks
                    )
            elif index in continuity and not observations:
                changes = resolve_transitions(
                    continuity[index],
                    manual_document(documents[index]),
                    doc,
                    masks,
                    work,
                    args,
                    held,
                    correction_mode,
                    review_directory,
                    frame,
                )
                transitions.extend(changes)
                reasons.extend(dict(type="isolated_label_change", **r) for r in changes)
                masks = class_masks(doc["shapes"], height, width)
                automatic_labels.update(
                    r["label"] for r in changes if r["tier"] == "accepted"
                )
                conflicts, _ = overlap_pairs(masks, automatic_labels, original_masks)
            if alternative:
                info = observations[0].report
                masks = apply_candidate(doc, alternative, info, review_directory, frame)
                automatic_labels.update(info["changed_pixels"])
                conflicts, _ = overlap_pairs(masks, automatic_labels, original_masks)
                reasons.append({"type": "source_discrepancy", **info})
            if conflicts:
                reasons.append({"type": "automatic_class_overlap", "pairs": conflicts})
                labels = {label for pair in conflicts for label in pair["labels"]}
                for shape in doc["shapes"]:
                    if shape["label"] in labels and (shape.get("flags") or {}).get(
                        "automatic"
                    ):
                        shape["flags"]["needs_review"] = True
            preserved += sum(shape in doc["shapes"] for shape in manual)
            automatic = [
                s for s in doc["shapes"] if (s.get("flags") or {}).get("automatic")
            ]
            final_automatic_count += len(automatic)
            final_propagated_count += sum(
                not s["flags"].get("refined") and not s["flags"].get("corrected")
                for s in automatic
            )
            write_json(output / frame.with_suffix(".json").name, doc)
            if getattr(args, "copy_images", True):
                shutil.copy2(frame, output / frame.name)
            overlay = render_overlay(
                image, masks, colors, conflicts, args.alpha, original_masks
            )
            cv2.putText(
                overlay,
                f"{index + 1}/{len(frames)} source={len(manual)} "
                f"filtered={len(filtered)} tracked={sum(v.get('used', False) for v in temporal_info.values())} "
                f"propagated={sum(s.get('flags', {}).get('automatic', False) and not s.get('flags', {}).get('refined', False) for s in doc['shapes'])} "
                f"review={len(reasons)}",
                (24, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            # All labels share this one overlay, including their original overlaps.
            if not cv2.imwrite(str(visual / f"{frame.stem}.jpg"), overlay):
                raise RuntimeError(f"Cannot write overlay for {frame}")
            writer.write(
                cv2.copyMakeBorder(
                    overlay, 0, height % 2, 0, width % 2, cv2.BORDER_CONSTANT
                )
            )
            reviews.append(
                {
                    "frame": frame.name,
                    "manual_shapes": manual_source_count,
                    "yolo_source_shapes": yolo_source_count,
                    "detector_tracks": track_reports,
                    "raw_source_shapes": len(raw_manual),
                    "filtered_shapes": filtered,
                    "temporal": temporal_info,
                    "boundary_coordination": coordination,
                    "refined_source_shapes": len(changed_records),
                    "automatic_shapes": sum(
                        s.get("flags", {}).get("automatic", False)
                        for s in doc["shapes"]
                    ),
                    "automatic": evidence,
                    "review": reasons,
                    "manual_overlaps": manual_overlaps,
                }
            )
    finally:
        writer.release()
    write_json(output / "review.json", reviews)
    write_json(output / "detector_gap_report.json", probes)
    if isolation_log:
        write_json(output / "instrument_isolation.json", isolation_log)
    write_json(output / "credibility_report.json", quality)
    write_json(output / "continuity_report.json", transitions)
    write_json(output / "spatial_report.json", spatial_records)
    return {
        "detector_gap_checks": len(probes),
        "instrument_isolation_frames": len(isolation_log),
        "detector_gap_pixels": sum(r["added_pixels"] for r in probes),
        "source_checks": sum(len(q["checks"]) for q in quality),
        "continuity_tiers": {
            tier: sum(r["tier"] == tier for r in transitions)
            for tier in ("accepted", "review", "insufficient")
        },
        "correction_tiers": {
            tier: sum(c["tier"] == tier for q in quality for c in q["checks"])
            for tier in ("accepted", "review", "insufficient")
        },
        "correction_candidates": sum(
            "candidate" in c for q in quality for c in q["checks"]
        ),
        "reflection_checks": sum(
            bool(c.get("strong_reflection")) for q in quality for c in q["checks"]
        ),
        "held_propagation_components": held_count,
        "spatial_prompts": len(spatial_records),
        "spatial_added_pixels": sum(row["added_pixels"] for row in spatial_records),
        "frames": len(frames),
        "original_shapes_recorded": source_count,
        "filtered_source_shapes": filtered_count,
        "valid_source_shapes": source_count - filtered_count,
        "local_refinement_fallback_shapes": local_fallback_count,
        "withdrawn_yolo_shapes": sum(
            r.get("source") == "yolo" and not r["accepted"] for r in refinements
        ),
        "temporally_supported_class_frames": temporal_class_frames,
        "boundary_resolved_pixels": boundary_resolved_pixels,
        "original_shapes_preserved": preserved,
        "refined_source_shapes": replaced,
        "propagated_polygons": final_propagated_count,
        "generated_polygons": final_automatic_count,
        "frames_needing_review": sum(bool(r["review"]) for r in reviews),
        "automatic_holes_split": hole_count,
    }


def export_refinements(frames, documents, workers, work, directory, args):
    records = [r for w in workers for t in w["results"] for r in t["refinements"]]
    if not records:
        return []
    directory.mkdir(parents=True, exist_ok=True)
    for index in sorted({r["frame"] for r in records}):
        doc = apply_refinements(documents[index], index, records, work, args)
        shapes = doc["shapes"]
        doc.update(
            {
                "imagePath": getattr(args, "output_image_paths", {}).get(
                    index, frames[index].name
                ),
                "imageData": None,
            }
        )
        write_json(directory / frames[index].with_suffix(".json").name, doc)
        if getattr(args, "copy_images", True):
            shutil.copy2(frames[index], directory / frames[index].name)
        image, panels = cv2.imread(str(frames[index])), []
        for regions, title in [
            (documents[index]["shapes"], "Original"),
            (shapes, "Refined proposal"),
        ]:
            panel = image.copy()
            for shape in regions:
                contours, _ = cv2.findContours(
                    shape_mask(shape, args.height, args.width),
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )
                cv2.drawContours(panel, contours, -1, (0, 255, 255), 2)
            cv2.putText(
                panel, title, (24, 34), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2
            )
            panels.append(panel)
        cv2.imwrite(
            str(directory / f"{frames[index].stem}_comparison.jpg"),
            np.concatenate(panels, axis=1),
        )
    write_json(directory / "refinement_report.json", records)
    return records


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--output-root", type=Path, default=ROOT / "outputs")
    p.add_argument("--name", help="Output subfolder name; default is input folder name")
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=SAM3_ROOT / "checkpoints/surgslot-sam3_iSurg.pt",
    )
    p.add_argument(
        "--gpus", default="0,1,2,3", help="CUDA-visible indices; one model per card"
    )
    p.add_argument("--fps", type=float, default=10)
    p.add_argument(
        "--image-size", type=int, default=672, help="Tracker input, multiple of 14"
    )
    p.add_argument("--mask-threshold", type=float, default=0.5)
    p.add_argument("--presence-threshold", type=float, default=0.5)
    p.add_argument(
        "--min-area", type=float, default=8, help="Minimum AUTOMATIC contour area"
    )
    p.add_argument(
        "--polygon-epsilon",
        type=float,
        default=1.0,
        help="Automatic contour tolerance, pixels",
    )
    p.add_argument("--disagreement-iou", type=float, default=0.5)
    p.add_argument("--alpha", type=float, default=0.35)
    p.add_argument(
        "--refine",
        action="store_true",
        default=True,
        help="Refine all human regions by default; filters can restrict selection",
    )
    p.add_argument(
        "--no-refine",
        dest="refine",
        action="store_false",
        help="Legacy mode: preserve human boundaries",
    )
    p.add_argument(
        "--refine-label",
        action="append",
        default=[],
        help="Refine this label; repeatable",
    )
    p.add_argument(
        "--refine-frame",
        type=int,
        action="append",
        default=[],
        help="Limit refinement to 1-based frame positions",
    )
    p.add_argument("--box-padding", type=float, default=0.1)
    p.add_argument(
        "--prompt-dilate",
        type=float,
        default=5,
        help="Extra box padding in original pixels, reduced for tiny regions",
    )
    p.add_argument(
        "--refine-points",
        type=int,
        default=3,
        help="Distributed positive interior points",
    )
    p.add_argument("--refine-attempts", type=int, default=2)
    p.add_argument(
        "--max-expand-px",
        type=float,
        default=32,
        help="Maximum candidate edit distance outside original mask",
    )
    p.add_argument("--min-seed-coverage", type=float, default=0.8)
    p.add_argument(
        "--rough-seed-coverage",
        type=float,
        default=0.35,
        help="Coverage required for shapes explicitly flagged rough",
    )
    p.add_argument("--max-area-ratio", type=float, default=3)
    p.add_argument("--source-min-area", type=float, default=64)
    p.add_argument("--artifact-max-area", type=float, default=1024)
    p.add_argument("--artifact-max-size", type=float, default=80)
    p.add_argument(
        "--protect-small-class", action="append", default=["bubble", "blood vessel"]
    )
    p.add_argument(
        "--core-radius",
        type=float,
        default=6,
        help="Protect trusted positive interiors from SAM cracks",
    )
    p.add_argument(
        "--temporal-stride",
        type=int,
        default=8,
        help="Keyframe spacing for tracking already annotated classes; 0 disables",
    )
    p.add_argument("--temporal-weight", type=float, default=0.65)
    p.add_argument("--boundary-smooth", type=int, default=3)
    p.add_argument("--min-component-area", type=int, default=64)
    p.add_argument(
        "--no-boundary-coordination", dest="coordinate_boundaries", action="store_false"
    )
    p.add_argument(
        "--anchor-every",
        type=int,
        default=1,
        help="Evaluation only: hold out JSON except every Nth frame",
    )
    p.add_argument(
        "--keep-work", action="store_true", help="Keep intermediate probabilities"
    )
    args = p.parse_args(argv)
    if (
        args.fps <= 0
        or args.image_size < 112
        or args.image_size % 14
        or args.anchor_every < 1
    ):
        p.error(
            "fps and anchor-every must be positive; image-size >=112 and divisible by 14"
        )
    if (
        any(not 0 < x < 1 for x in [args.mask_threshold, args.presence_threshold])
        or not 0 <= args.alpha <= 1
    ):
        p.error("thresholds must be in (0,1), alpha in [0,1]")
    if (
        args.min_area < 0
        or args.polygon_epsilon < 0
        or args.box_padding < 0
        or not 0 <= args.disagreement_iou <= 1
    ):
        p.error("area, epsilon, padding must be nonnegative; disagreement-iou in [0,1]")
    if (args.refine_label or args.refine_frame) and not args.refine:
        p.error("refine-label/refine-frame require --refine")
    if (
        args.prompt_dilate < 0
        or args.max_expand_px < 0
        or args.max_area_ratio < 1
        or not 1 <= args.refine_points <= 8
        or not 1 <= args.refine_attempts <= 4
        or not 0 < args.min_seed_coverage <= 1
        or not 0 < args.rough_seed_coverage <= 1
    ):
        p.error("Invalid refinement extent, coverage, point count or attempt count")
    if (
        min(
            args.source_min_area,
            args.artifact_max_area,
            args.artifact_max_size,
            args.core_radius,
            args.temporal_stride,
            args.boundary_smooth,
            args.min_component_area,
        )
        < 0
        or not 0 <= args.temporal_weight <= 1
    ):
        p.error("Invalid source filtering or temporal consistency parameters")
    return args


def main(argv=None):
    args = parse_args(argv)
    args.input, args.checkpoint = args.input.resolve(), args.checkpoint.resolve()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    gpus = [int(x) for x in args.gpus.split(",")]
    if not gpus or len(set(gpus)) != len(gpus) or min(gpus) < 0:
        raise ValueError("--gpus requires unique nonnegative CUDA indices")
    frames, documents, anchors, (args.height, args.width), hashes = read_sequence(
        args.input, args.anchor_every, args
    )
    if set(args.refine_label) - set(anchors):
        raise ValueError("Refinement label has no annotation anchors")
    if any(f < 1 or f > len(frames) for f in args.refine_frame):
        raise ValueError("refine-frame must be a 1-based position in sorted frames")
    tasks = make_tasks(anchors, documents, args)
    name = args.name or args.input.name
    if Path(name).name != name or name in (".", ".."):
        raise ValueError("--name must be a single folder name")
    output = args.output_root.resolve() / name
    visual, refined = output.with_name(name + "_visual"), output.with_name(
        name + "_refined"
    )
    for directory in (output, visual, refined):
        if (
            directory == args.input
            or args.input in directory.parents
            or directory in args.input.parents
        ):
            raise ValueError("Output and doctor's source directories must be separate")
        if directory.exists():
            raise FileExistsError(
                f"Output exists; choose a different --name: {directory}"
            )
    output.mkdir(parents=True)
    visual.mkdir(parents=True)
    work = Path(tempfile.mkdtemp(prefix=".work_", dir=output))
    frame_dir = work / "frames"
    frame_dir.mkdir()
    for index, frame in enumerate(frames):
        target = frame_dir / f"{index:06d}.jpg"
        if frame.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            target.symlink_to(frame)  # Existing tracker requires integer stems.
        else:
            with Image.open(frame) as image:
                image.convert("RGB").save(target)
    started = time.monotonic()
    print(
        f"{len(frames)} frames, {len(anchors)} labels, {len(tasks)} anchor tasks; GPUs={gpus}",
        flush=True,
    )
    print(f"Output: {output}\nVisual: {visual}", flush=True)
    try:
        workers = launch_workers(gpus, tasks, documents, frame_dir, work, args)
        refinements = export_refinements(
            frames, documents, workers, work, refined, args
        )
        summary = export_results(
            frames, documents, anchors, tasks, work, output, visual, args, refinements
        )
        write_json(output / "refinement_report.json", refinements)
        for filename, checksum in hashes.items():
            if (
                hashlib.sha256((args.input / filename).read_bytes()).hexdigest()
                != checksum
            ):
                raise RuntimeError(f"Source JSON changed during run: {filename}")
        summary.update(
            {
                "input": str(args.input),
                "checkpoint": str(args.checkpoint),
                "gpus": gpus,
                "reverse_implementation": "reversed frame index view + unchanged forward SurgSLOT",
                "workers": workers,
                "fps": args.fps,
                "anchors_1based": {k: [i + 1 for i in v] for k, v in anchors.items()},
                "anchor_every": args.anchor_every,
                "source_json_sha256": hashes,
                "source_json_unchanged": True,
                "refinement_attempted": len(refinements),
                "refinement_accepted": sum(r["accepted"] for r in refinements),
                "refinement_rejected": sum(not r["accepted"] for r in refinements),
                "refined_shapes": sum(
                    r.get("export_changed", False) for r in refinements
                ),
                "elapsed_seconds": round(time.monotonic() - started, 1),
                "parameters": {
                    k: str(v) if isinstance(v, Path) else v
                    for k, v in vars(args).items()
                },
                "limitations": [
                    "Only annotated interest labels; no semantic discovery",
                    "Human class labels are authoritative; anchor boundaries are refined with validated fallback",
                    "Polygon holes preserved via adjacent polygon decomposition; raw probabilities via --keep-work",
                    "Temporary components only, no persistent instance tracking; human review required",
                ],
            }
        )
        write_json(output / "run_report.json", summary)
        if not args.keep_work:
            shutil.rmtree(work)
        print(
            json.dumps(
                {
                    k: summary[k]
                    for k in [
                        "frames",
                        "original_shapes_preserved",
                        "generated_polygons",
                        "frames_needing_review",
                        "refined_shapes",
                        "elapsed_seconds",
                    ]
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    except BaseException:
        write_json(
            output / "FAILED.json",
            {"traceback": traceback.format_exc(), "work": str(work)},
        )
        raise


if __name__ == "__main__":
    main()
