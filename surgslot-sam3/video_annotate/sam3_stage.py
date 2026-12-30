from __future__ import annotations

import copy
from pathlib import Path
import shutil
import tempfile
import time
from types import ModuleType
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .config import RunConfig
from .credibility import plan_checks
from .continuity import find_transitions, isolate_transitions, plan_transitions
from .instance_gap import plan_gaps
from .detector_gap import plan_detector_gaps
from .isolation import isolate_seeds
from .io_utils import OutputLayout, relative_image_path, write_json
from . import sam3_engine
from .monitor import plan_repairs
from .restart import plan_restarts, validate_restarts
from .prompts import is_yolo
from .types import FrameInfo, YoloFrameResult


def load_sam3_engine() -> ModuleType:
    """Return the package module so multiprocessing spawn can import its workers."""
    return sam3_engine


def _engine_args(
    engine: ModuleType,
    config: RunConfig,
    frames: list[FrameInfo],
    json_directory: Path,
) -> Any:
    args = engine.parse_args([])
    args.input = config.images
    args.checkpoint = config.checkpoint
    args.output_root = config.output_root
    args.name = config.case_name
    args.gpus = ",".join(str(gpu) for gpu in config.gpus)
    args.fps = config.fps
    args.image_size = config.image_size
    args.keep_work = config.keep_work
    args.height = frames[0].height
    args.width = frames[0].width
    args.copy_images = False
    args.output_image_paths = {
        frame.index: relative_image_path(json_directory, frame.path) for frame in frames
    }
    return args


def _prepare_documents(
    engine: ModuleType, documents: list[dict[str, Any]], args: Any
) -> tuple[dict[str, list[int]], int]:
    anchors: dict[str, set[int]] = {}
    filtered = 0
    for index, document in enumerate(documents):
        filtered += len(
            engine.filter_source_shapes(document, args.height, args.width, args)
        )
        for _, shape in engine.valid_source_shapes(document):
            mask = engine.shape_mask(shape, args.height, args.width)
            if not mask.any():
                raise ValueError(
                    f"Empty/out-of-frame merged region at frame {index + 1}: "
                    f"{shape['label']}"
                )
            anchors.setdefault(shape["label"], set()).add(index)
    return {
        label: sorted(indices) for label, indices in sorted(anchors.items())
    }, filtered


def _prepare_tracker_frames(frames: list[FrameInfo], directory: Path) -> None:
    directory.mkdir()
    for frame in frames:
        target = directory / f"{frame.index:06d}.jpg"
        if frame.path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            target.symlink_to(frame.path)
        else:
            with Image.open(frame.path) as image:
                image.convert("RGB").save(target)


def _write_candidates_without_tracking(
    engine: ModuleType,
    frames: list[FrameInfo],
    documents: list[dict[str, Any]],
    layout: OutputLayout,
    args: Any,
    reason: str,
) -> dict[str, Any]:
    labels = sorted({shape["label"] for doc in documents for shape in doc["shapes"]})
    colors = {
        label: tuple(
            int(value)
            for value in cv2.cvtColor(
                np.uint8([[[index * 179 // max(1, len(labels)), 190, 245]]]),
                cv2.COLOR_HSV2BGR,
            )[0, 0]
        )
        for index, label in enumerate(labels)
    }
    writer = cv2.VideoWriter(
        str(layout.sam3_visual / "preview.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (args.width + args.width % 2, args.height + args.height % 2),
    )
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not create SAM3 candidate preview")
    try:
        for frame, source in zip(frames, documents):
            document = copy.deepcopy(source)
            document["shapes"] = [
                shape for _, shape in engine.valid_source_shapes(document)
            ]
            document.update(
                {
                    "imagePath": args.output_image_paths[frame.index],
                    "imageData": None,
                    "imageWidth": frame.width,
                    "imageHeight": frame.height,
                }
            )
            document["surgslot"] = {
                "frame_index": frame.index,
                "stage": reason,
                "input_evidence": copy.deepcopy(
                    source.get("surgslot_input_evidence", {})
                ),
                "review": [{"type": reason}],
            }
            write_json(
                layout.sam3_json / frame.path.with_suffix(".json").name, document
            )
            image = cv2.imread(str(frame.path))
            if image is None:
                raise RuntimeError(f"Cannot read image: {frame.path}")
            masks = engine.class_masks(document["shapes"], frame.height, frame.width)
            visual = engine.render_overlay(image, masks, colors, [], 0.35)
            cv2.putText(
                visual,
                reason,
                (24, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
            )
            visual_path = layout.sam3_visual / frame.path.with_suffix(".jpg").name
            cv2.imwrite(str(visual_path), visual)
            writer.write(
                cv2.copyMakeBorder(
                    visual,
                    0,
                    frame.height % 2,
                    0,
                    frame.width % 2,
                    cv2.BORDER_CONSTANT,
                )
            )
    finally:
        writer.release()
    write_json(layout.sam3_refined / "refinement_report.json", [])
    summary = {
        "frames": len(frames),
        "labels": labels,
        "stage": reason,
        "sam3_executed": False,
    }
    write_json(layout.sam3_json / "run_report.json", summary)
    return summary


def run_sam3_stage(
    config: RunConfig,
    frames: list[FrameInfo],
    documents: list[dict[str, Any]],
    layout: OutputLayout,
    *,
    yolo_results: list[YoloFrameResult] | None = None,
) -> dict[str, Any]:
    engine = load_sam3_engine()
    args = _engine_args(engine, config, frames, layout.sam3_json)
    anchors, filtered_count = _prepare_documents(engine, documents, args)
    if config.skip_sam3:
        return _write_candidates_without_tracking(
            engine, frames, documents, layout, args, "sam3_skipped"
        )
    if not anchors:
        return _write_candidates_without_tracking(
            engine, frames, documents, layout, args, "no_accepted_anchor"
        )

    tasks = engine.make_tasks(anchors, documents, args)
    auto = config.correction_mode == "auto"
    checks = plan_checks(documents, yolo_results or [], tasks, auto=auto)
    held = isolate_seeds(checks, documents, (args.height, args.width)) if auto else {}
    transitions = find_transitions(
        documents, yolo_results or [], (args.height, args.width), checks
    )
    if auto:
        isolate_transitions(transitions, documents, held)
    if held:
        tasks = engine.make_tasks(anchors, documents, args, held=held)
        checks = plan_checks(
            documents, yolo_results or [], tasks, auto=True, excluded=held
        )
    continuity = plan_transitions(transitions, tasks, held)
    gaps = plan_gaps(
        documents,
        yolo_results or [],
        (args.height, args.width),
        tasks,
        set(checks) | {t.frame for t in transitions},
        set(held) | {(t.frame, t.source) for t in transitions},
    )
    detector_gaps = plan_detector_gaps(
        documents, yolo_results, tasks, (args.height, args.width)
    )
    write_json(layout.sam3_json / "isolated_seeds.json", list(held.values()))
    work = Path(tempfile.mkdtemp(prefix=".work_", dir=layout.root))
    tracker_frames = work / "frames"
    _prepare_tracker_frames(frames, tracker_frames)
    started = time.monotonic()
    workers = engine.launch_workers(
        list(config.gpus), tasks, documents, tracker_frames, work, args
    )
    refinements = engine.export_refinements(
        [frame.path for frame in frames],
        documents,
        workers,
        work,
        layout.sam3_refined,
        args,
    )
    repairs, events = plan_repairs(tasks, refinements, documents, work, args)
    restarts, drift = plan_restarts(
        tasks, refinements, documents, work, args, offset=len(repairs)
    )
    scheduled = repairs + restarts
    corrections = []
    if scheduled:
        correction_workers = engine.launch_workers(
            list(config.gpus[: len(scheduled)]),
            scheduled,
            documents,
            tracker_frames,
            work / "repairs",
            args,
        )
        corrections = [
            result
            for worker in correction_workers
            for result in worker["results"]
            if result.get("source") != "manual_restart"
        ]
    accepted_restarts = validate_restarts(drift, refinements, documents, work, args)
    write_json(
        layout.sam3_json / "monitor_report.json",
        {
            "events": events,
            "corrections": corrections,
            "manual_events": drift,
            "manual_restarts": restarts,
        },
    )
    summary = engine.export_results(
        [frame.path for frame in frames],
        documents,
        anchors,
        tasks,
        work,
        layout.sam3_json,
        layout.sam3_visual,
        args,
        refinements,
        restarts=accepted_restarts,
        checks=checks,
        held=held,
        correction_mode=config.correction_mode,
        continuity=continuity,
        gaps=gaps,
        detector_gaps=detector_gaps,
        review_directory=layout.sam3_refined,
        spatial_records=[
            row
            for w in workers
            for task in w["results"]
            for row in task.get("spatial", [])
        ],
    )
    write_json(layout.sam3_json / "refinement_report.json", refinements)
    verified = {(r["frame"], r["shape_index"]) for r in refinements if r["accepted"]}
    active = {}
    for i, document in enumerate(documents):
        for j, shape in engine.valid_source_shapes(document):
            risk = held.get((i, shape["label"]))
            if risk and j in risk.get("shape_indices", [risk["shape_index"]]):
                continue
            if not is_yolo(shape) or (i, j) in verified:
                active.setdefault(shape["label"], set()).add(i + 1)
    summary.update(
        {
            "sam3_executed": True,
            "correction_mode": config.correction_mode,
            "isolated_seeds": len(held),
            "reprompt_attempts": len(repairs),
            "manual_restart_tasks": len(restarts),
            "manual_restart_accepted_frames": len(accepted_restarts),
            "reprompt_accepted": sum(r["accepted"] for r in corrections),
            "checkpoint": str(config.checkpoint),
            "gpus": list(config.gpus),
            "anchors_1based": {
                label: sorted(indices) for label, indices in active.items()
            },
            "provisional_anchors_1based": {
                label: [index + 1 for index in indices]
                for label, indices in anchors.items()
            },
            "merged_source_shapes_filtered": filtered_count,
            "workers": workers,
            "elapsed_seconds": round(time.monotonic() - started, 1),
        }
    )
    write_json(layout.sam3_json / "run_report.json", summary)
    if not config.keep_work:
        shutil.rmtree(work)
    return summary
