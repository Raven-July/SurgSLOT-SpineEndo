from __future__ import annotations

from collections import Counter
import importlib.machinery
import importlib.util
from pathlib import Path
import sys
from typing import Any, Iterable

import cv2
import numpy as np

from .config import RunConfig
from .io_utils import OutputLayout, write_json
from .labels import DOCTOR_LABELS, LabelMapper
from .types import FrameInfo, YoloFrameResult, YoloInstance


PALETTE = [
    (235, 86, 75),
    (57, 180, 74),
    (80, 125, 245),
    (201, 156, 55),
    (183, 78, 190),
    (67, 190, 200),
    (220, 120, 80),
    (125, 210, 115),
    (215, 90, 145),
]
LABEL_COLORS = {
    label: PALETTE[index % len(PALETTE)]
    for index, label in enumerate(sorted(DOCTOR_LABELS))
}


def load_private_yolo(yolo_root: Path, variant: str, device: str) -> Any:
    """Load the packaged model without importing or copying private weights."""
    pyc_path = yolo_root / "weights" / "loader.pyc"
    if not pyc_path.is_file():
        raise FileNotFoundError(pyc_path)
    module_name = "weights.loader"
    loader = importlib.machinery.SourcelessFileLoader(module_name, str(pyc_path))
    spec = importlib.util.spec_from_loader(module_name, loader)
    if spec is None:
        raise ImportError(f"Cannot create import spec for {pyc_path}")
    module = importlib.util.module_from_spec(spec)
    old_path = list(sys.path)
    try:
        sys.path.insert(0, str(yolo_root))
        loader.exec_module(module)
    finally:
        sys.path[:] = old_path
    if not hasattr(module, "load_yolov11_model"):
        raise AttributeError("Private loader has no load_yolov11_model")
    return module.load_yolov11_model(variant=variant, device=device)


def _mask_polygons(
    mask: np.ndarray, width: int, height: int
) -> list[list[list[float]]]:
    if mask.shape != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    binary = (mask > 0.5).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[list[list[float]]] = []
    for contour in contours:
        if cv2.contourArea(contour) < 1:
            continue
        points = contour.reshape(-1, 2)
        if len(points) < 3:
            continue
        polygons.append(points.astype(float).tolist())
    return polygons


def _tensor_value(value: Any) -> float:
    return float(value.detach().cpu().item() if hasattr(value, "detach") else value)


def _extract_result(
    result: Any, frame: FrameInfo, mapper: LabelMapper, names: dict[int, str]
) -> YoloFrameResult:
    output = YoloFrameResult(frame.index, frame.path.name, frame.width, frame.height)
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return output
    masks = getattr(result, "masks", None)
    mask_data = getattr(masks, "data", None) if masks is not None else None
    for index in range(len(boxes)):
        class_id = int(_tensor_value(boxes.cls[index]))
        confidence = _tensor_value(boxes.conf[index])
        source_label = str(names.get(class_id, class_id))
        decision = mapper.map(source_label)
        bbox = [float(value) for value in boxes.xyxy[index].detach().cpu().tolist()]
        polygons: list[list[list[float]]] = []
        if mask_data is not None and index < len(mask_data):
            mask = mask_data[index].detach().float().cpu().numpy()
            polygons = _mask_polygons(mask, frame.width, frame.height)
        output.instances.append(
            YoloInstance(
                instance_id=index,
                class_id=class_id,
                source_label=source_label,
                confidence=confidence,
                bbox_xyxy=bbox,
                polygons=polygons,
                mapped_label=decision.mapped_label,
                mapping_status=decision.status,
            )
        )
    return output


def _render(frame: FrameInfo, prediction: YoloFrameResult, target: Path) -> None:
    image = cv2.imread(str(frame.path))
    if image is None:
        raise RuntimeError(f"Cannot read image: {frame.path}")
    overlay = image.copy()
    for instance in prediction.instances:
        if instance.mapped_label is None or not instance.polygons:
            continue
        color = LABEL_COLORS[instance.mapped_label]
        contours = [np.asarray(points, np.int32) for points in instance.polygons]
        cv2.fillPoly(overlay, contours, color)
    image = cv2.addWeighted(image, 0.65, overlay, 0.35, 0)
    for instance in prediction.instances:
        if instance.mapped_label is None or not instance.polygons:
            continue
        color = LABEL_COLORS[instance.mapped_label]
        contours = [np.asarray(points, np.int32) for points in instance.polygons]
        cv2.polylines(image, contours, True, color, 2, cv2.LINE_AA)
        x, y = int(instance.bbox_xyxy[0]), int(instance.bbox_xyxy[1])
        caption = f"{instance.mapped_label} {instance.confidence:.2f}"
        cv2.putText(
            image,
            caption,
            (max(0, x), max(18, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    cv2.putText(
        image,
        f"YOLO mapped {sum(i.mapped_label is not None for i in prediction.instances)} / "
        f"raw {len(prediction.instances)}",
        (24, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    if not cv2.imwrite(str(target), image):
        raise RuntimeError(f"Cannot write YOLO visualization: {target}")


def run_yolo_inference(
    config: RunConfig,
    frames: list[FrameInfo],
    layout: OutputLayout,
    mapper: LabelMapper,
) -> tuple[list[YoloFrameResult], dict[str, Any]]:
    model = load_private_yolo(config.yolo_root, config.yolo_variant, config.yolo_device)
    names = {int(key): str(value) for key, value in dict(model.names).items()}
    raw_results: Iterable[Any] = model.predict(
        source=[str(frame.path) for frame in frames],
        device=config.yolo_device,
        conf=config.yolo_confidence,
        save=False,
        stream=True,
        retina_masks=True,
        verbose=True,
    )
    predictions: list[YoloFrameResult] = []
    status_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    mapped_counts: Counter[str] = Counter()
    writer = cv2.VideoWriter(
        str(layout.yolo_visual / "preview.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        config.fps,
        (
            frames[0].width + frames[0].width % 2,
            frames[0].height + frames[0].height % 2,
        ),
    )
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not create YOLO preview video")
    try:
        for index, result in enumerate(raw_results):
            if index >= len(frames):
                raise RuntimeError("YOLO returned more results than input frames")
            frame = frames[index]
            prediction = _extract_result(result, frame, mapper, names)
            predictions.append(prediction)
            for instance in prediction.instances:
                source_counts[instance.source_label] += 1
                status_counts[instance.mapping_status] += 1
                if instance.mapped_label is not None:
                    mapped_counts[instance.mapped_label] += 1
            write_json(
                layout.yolo_json / frame.path.with_suffix(".json").name,
                prediction.as_dict(),
            )
            visual_path = layout.yolo_visual / frame.path.with_suffix(".jpg").name
            _render(frame, prediction, visual_path)
            visual = cv2.imread(str(visual_path))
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
    if len(predictions) != len(frames):
        raise RuntimeError(
            f"YOLO returned {len(predictions)} results for {len(frames)} frames"
        )
    report = {
        "frames": len(frames),
        "model_root": str(config.yolo_root),
        "variant": config.yolo_variant,
        "device": config.yolo_device,
        "inference_confidence": config.yolo_confidence,
        "model_names": names,
        "mapping": mapper.report(),
        "raw_instances_by_label": dict(sorted(source_counts.items())),
        "mapping_status": dict(sorted(status_counts.items())),
        "mapped_instances_by_label": dict(sorted(mapped_counts.items())),
    }
    write_json(layout.yolo_json / "run_report.json", report)
    return predictions, report
