"""CFR sampling on the source frame grid. No manual or reference inputs."""

from __future__ import annotations

import math
import hashlib
import os
from pathlib import Path
import json
import cv2
from ..io_utils import write_json
from ..pipeline import _sha256
from ..types import FrameInfo


def plan(rate, start, fps, count, available):
    if not (
        math.isfinite(rate)
        and math.isfinite(start)
        and math.isfinite(fps)
        and start >= 0
        and 0 < fps <= rate
        and count > 0
    ):
        raise ValueError("Invalid start, frame count or frame rate")
    ids = [round((start + i / fps) * rate) for i in range(count)]
    if ids[-1] >= available or any(a >= b for a, b in zip(ids, ids[1:])):
        raise ValueError("Range exceeds the source or duplicates frames")
    return ids


def sample(path, root, start, fps, count):
    digest = _sha256(path)
    cap = cv2.VideoCapture(os.fspath(path))
    dest = root / "frames"
    try:
        if not cap.isOpened():
            raise ValueError("Cannot decode the video")
        rate = cap.get(cv2.CAP_PROP_FPS)
        available = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ids = plan(rate, start, fps, count, available)
        dest.mkdir()
        rows = []
        # Decode sequentially from the beginning. Avoid approximate keyframe seeks.
        nxt = 0
        for n in range(ids[-1] + 1):
            if not cap.grab():
                raise RuntimeError(f"Decoder stopped at source frame {n}")
            if n != ids[nxt]:
                continue
            success, bgr = cap.retrieve()
            if not success:
                raise RuntimeError(f"Could not retrieve frame {n}")
            if not rows:
                h, w = bgr.shape[:2]
            pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if bgr.shape[:2] != (h, w) or not math.isfinite(pts):
                raise ValueError("Invalid decoded image size or time")
            if (rows and pts <= rows[-1]["pts_s"]) or abs(pts - n / rate) > 1 / rate:
                raise ValueError(
                    "Not a supported constant-rate timeline. PTS drift exceeds one source frame or timestamps are unavailable."
                )
            ok, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise OSError("JPEG encode failed")
            name = f"{nxt:06d}.jpg"
            with (dest / name).open("xb") as f:
                f.write(data)
            rows.append(
                dict(
                    index=nxt,
                    file=name,
                    source_frame=n,
                    target_s=start + nxt / fps,
                    pts_s=pts,
                    source_grid_s=n / rate,
                    sha256=hashlib.sha256(data).hexdigest(),
                )
            )
            nxt += 1
            if nxt % 250 == 0 or nxt == count:
                print(f"Sampled {nxt}/{count}", flush=True)
    finally:
        cap.release()
    if _sha256(path) != digest:
        raise RuntimeError("Video changed during sampling")
    write_json(
        root / "frames.json",
        dict(
            source_sha256=digest,
            source_fps=rate,
            source_frames=available,
            width=w,
            height=h,
            fps=fps,
            start_s=start,
            jpeg_quality=95,
            index_base=0,
            frames=rows,
        ),
    )


def read_frames(root, verify=True):
    info = json.loads((root / "frames.json").read_text())
    frames = []
    for i, row in enumerate(info["frames"]):
        path = root / "frames" / f"{i:06d}.jpg"
        if (
            i != row["index"]
            or row["file"] != path.name
            or (verify and _sha256(path) != row["sha256"])
        ):
            raise ValueError(f"Frame manifest mismatch at {i}")
        frames.append(FrameInfo(i, path, info["width"], info["height"]))
    return frames
