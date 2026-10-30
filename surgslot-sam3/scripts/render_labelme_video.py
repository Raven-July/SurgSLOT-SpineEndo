#!/usr/bin/env python3
"""Render existing per-frame LabelMe JSON into an MP4 in its source directory."""
import argparse
import json
import math
from pathlib import Path
import tempfile

import cv2
import numpy as np

import labelme_video_annotate as video


def render(input_dir, fps=10.0, alpha=0.35, overwrite=False):
    input_dir = Path(input_dir).resolve()
    output = input_dir / f"{input_dir.name}.mp4"
    if output.exists() and not overwrite:
        raise FileExistsError(f"Use --overwrite to replace {output}")
    if not math.isfinite(fps) or fps <= 0 or not 0 <= alpha <= 1:
        raise ValueError("fps must be positive and finite; alpha must be in [0, 1]")
    frames = sorted(
        (p for p in input_dir.iterdir() if p.suffix.lower() in video.EXTENSIONS),
        key=video.natural_key,
    )
    if not frames or len({p.stem for p in frames}) != len(frames):
        raise ValueError("No images, or duplicate image stems")
    documents, labels = [], set()
    for frame in frames:
        annotation = frame.with_suffix(".json")
        doc = json.loads(annotation.read_text(encoding="utf-8")) if annotation.exists() else None
        documents.append(doc)
        labels.update(s["label"] for s in (doc or {}).get("shapes", []))
    if not labels:
        raise ValueError("No annotated regions in the image sequence")
    # Same sorted class order and HSV palette as export_results/read_sequence.
    colors = {
        label: tuple(int(c) for c in cv2.cvtColor(
            np.uint8([[[i * 179 // len(labels), 190, 245]]]), cv2.COLOR_HSV2BGR
        )[0, 0])
        for i, label in enumerate(sorted(labels))
    }
    first = cv2.imread(str(frames[0]))
    if first is None:
        raise ValueError(f"Cannot read image: {frames[0]}")
    height, width = first.shape[:2]
    size = (width + width % 2, height + height % 2)
    # Finish and decode a temporary video before replacing an existing output.
    with tempfile.NamedTemporaryFile(
        dir=input_dir, prefix=".labelme_video_", suffix=".mp4", delete=False
    ) as handle:
        temporary = Path(handle.name)
    writer = None
    try:
        writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not writer.isOpened():
            raise RuntimeError("OpenCV MP4 writer failed to open")
        for index, (frame, doc) in enumerate(zip(frames, documents)):
            image = cv2.imread(str(frame))
            if image is None or image.shape[:2] != (height, width):
                raise ValueError(f"Unreadable image or inconsistent dimensions: {frame}")
            if doc is not None and (doc.get("imageHeight"), doc.get("imageWidth")) != (height, width):
                raise ValueError(f"Image/JSON dimensions differ: {frame.with_suffix('.json')}")
            # Draw exactly the saved shapes, including small regions and circles.
            masks = video.class_masks((doc or {}).get("shapes", []), height, width)
            masks = {label: masks[label] for label in sorted(masks)}
            overlay = video.render_overlay(image, masks, colors, [], alpha)
            writer.write(cv2.copyMakeBorder(
                overlay, 0, height % 2, 0, width % 2, cv2.BORDER_CONSTANT
            ))
            if (index + 1) % 10 == 0 or index + 1 == len(frames):
                print(f"Rendered {index + 1}/{len(frames)}", flush=True)
        writer.release()
        writer = None
        capture = cv2.VideoCapture(str(temporary))
        try:
            if not capture.isOpened() or not math.isclose(
                capture.get(cv2.CAP_PROP_FPS), fps, rel_tol=1e-5
            ):
                raise RuntimeError("Output video failed FPS validation")
            decoded = 0
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                if image.shape[1::-1] != size:
                    raise RuntimeError("Output video dimensions differ")
                decoded += 1
            if decoded != len(frames):
                raise RuntimeError(f"Decoded {decoded} frames; expected {len(frames)}")
        finally:
            capture.release()
        temporary.replace(output)
    finally:
        if writer is not None:
            writer.release()
        temporary.unlink(missing_ok=True)
    print(f"Saved {output}; {len(frames)} frames, {fps:g} fps, "
          f"{len(frames) / fps:g}s, {size[0]}x{size[1]}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=video.DEFAULT_INPUT)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--alpha", type=float, default=0.35)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    render(args.input, args.fps, args.alpha, args.overwrite)


if __name__ == "__main__":
    main()
