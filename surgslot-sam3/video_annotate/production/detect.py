"""Bounded YOLO calls, keeping raw instances and lossless (hole-aware) masks."""

from __future__ import annotations

import base64
from collections import Counter
import json
from pathlib import Path
import time
import zlib
import numpy as np
from ..io_utils import write_json
from ..labels import LabelMapper
from ..yolo_inference import _extract_result, load_private_yolo


def encode(binary):
    return base64.b64encode(zlib.compress(np.packbits(binary).tobytes(), 1)).decode(
        "ascii"
    )


def decode(text, height, width):
    packed = np.frombuffer(zlib.decompress(base64.b64decode(text)), dtype=np.uint8)
    return np.unpackbits(packed, count=height * width).reshape(height, width)


def compact_write(path, data):
    if path.exists():
        raise FileExistsError(path.name)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    )
    tmp.replace(path)


def detection_path(layout, i):
    return layout.yolo_json / f"{i:06d}.json"


def records(result, frame, mapper, names):
    mapped = _extract_result(result, frame, mapper, names)
    data = {
        "schema_version": 2,
        "frame_index": frame.index,
        "image_name": frame.path.name,
        "image_width": frame.width,
        "image_height": frame.height,
        "instances": [],
    }
    if not mapped.instances:
        return data
    if result.masks is None or len(result.masks.data) != len(mapped.instances):
        raise ValueError("YOLO segmentation masks are missing")
    masks = (result.masks.data > 0.5).byte().cpu().numpy()
    if masks.shape[1:] != (frame.height, frame.width):
        raise ValueError("Expected masks in native coordinates")
    for inst, mask in zip(mapped.instances, masks):
        # Outer contours for legacy readers; packed pixels preserve holes exactly.
        data["instances"].append(
            {**vars(inst), "mask_zlib_packbits": encode(mask), "area": int(mask.sum())}
        )
    return data


def process_batch(model, frames, a, mapper, names, layout):
    results = model.predict(
        source=[str(f.path) for f in frames],
        device=a.gpu,
        conf=a.confidence,
        save=False,
        stream=True,
        retina_masks=True,
        verbose=False,
    )
    for f, result in zip(frames, results, strict=True):
        if Path(result.path).name != f.path.name:
            raise ValueError("Detector returned a different image order")
        data = records(result, f, mapper, names)
        compact_write(detection_path(layout, f.index), data)


def detect(a, frames, layout):
    import torch

    torch.cuda.set_device(a.gpu)
    tic = time.monotonic()
    mapper = LabelMapper(a.instrument_label)
    model = load_private_yolo(a.yolo_root, a.yolo_variant, f"cuda:{a.gpu}")
    names = {int(k): str(v) for k, v in dict(model.names).items()}
    todo = [f for f in frames if not detection_path(layout, f.index).exists()]
    print("YOLO labels:", names, "pending:", len(todo), flush=True)
    if todo:
        process_batch(model, todo[:1], a, mapper, names, layout)
        print("YOLO single frame smoke OK", flush=True)
    for start in range(1, len(todo), a.batch):
        process_batch(model, todo[start : start + a.batch], a, mapper, names, layout)
        if (start - 1) % (25 * a.batch) == 0:
            print(
                f"YOLO {min(start+a.batch,len(todo))}/{len(todo)} in {time.monotonic()-tic:.1f}s",
                flush=True,
            )
    del model
    torch.cuda.empty_cache()
    raw, mapped, strong, rejected = Counter(), Counter(), Counter(), Counter()
    for f in frames:
        row = json.loads(detection_path(layout, f.index).read_text())
        if row["image_name"] != f.path.name or row["frame_index"] != f.index:
            raise ValueError("Detector manifest mismatch")
        for x in row["instances"]:
            raw[x["source_label"]] += 1
            label = x["mapped_label"]
            if label is None:
                rejected[x["source_label"]] += 1
            elif x["area"]:
                mapped[label] += 1
                if x["confidence"] >= a.seed:
                    strong[label] += 1
    report = dict(
        frames=len(frames),
        variant=a.yolo_variant,
        model_names=names,
        inference_confidence=a.confidence,
        seed_confidence=a.seed,
        mapping=mapper.report(),
        raw_above_inference_threshold=dict(raw),
        mapped=dict(mapped),
        ignored_or_unknown=dict(rejected),
        seed_eligible=dict(strong),
        batch=a.batch,
        gpu=a.gpu,
        elapsed_s=round(time.monotonic() - tic, 2),
    )
    write_json(layout.yolo_json / "run_report.json", report)
    print("YOLO:", report, flush=True)
