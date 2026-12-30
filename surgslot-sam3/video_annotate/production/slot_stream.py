"""Bounded one-frame look-ahead. All recurrent updates are serialized."""

from concurrent.futures import ThreadPoolExecutor
from collections import deque
import cv2
import numpy as np
from .propagate import read_yolo
from .fusion import fuse
from .preview import SIZE
from .metrics import LABELS
from .slots import SlotBank
from .trust import motion, observe
from ..io_utils import write_json


def thumbnail(frame):
    image = cv2.imread(str(frame.path))
    if image is None or image.shape[:2] != (frame.height, frame.width):
        raise ValueError(f"Unreadable frame {frame.index}")
    return cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)


def prepare(a, layout, frame, pred):
    thumb = thumbnail(frame)
    fused = fuse(
        read_yolo(layout, frame.index),
        pred,
        frame,
        a.seed,
        a.stride,
        retain_instances=True,
    )
    observation = observe(frame.index, thumb, fused)
    return frame, fused, thumb, observation


def observations(a, layout, frames, rows, pool):
    queue = deque()
    for i, pred in rows:
        queue.append(pool.submit(prepare, a, layout, frames[i], pred))
        if len(queue) >= 5:
            yield queue.popleft().result()
    while queue:
        yield queue.popleft().result()


def ordered(a, layout, frames, rows, finish):
    bank = SlotBank()
    with ThreadPoolExecutor(3) as pool, ThreadPoolExecutor(3) as writers:
        pending = deque()
        items = observations(a, layout, frames, rows, pool)
        current = next(items, None)
        while current is not None:
            frame, fused, thumb, obs = current
            following = next(items, None)
            nxt = following[-1] if following else None
            backward = pool.submit(motion, obs, bank.previous)
            forward = motion(obs, nxt)
            bank.correct(fused, obs, nxt, backward.result(), forward)
            fused.instances = None
            pending.append(writers.submit(finish, a, layout, frame, fused, thumb))
            if len(pending) >= 5:
                yield pending.popleft().result()
            current = following
        while pending:
            yield pending.popleft().result()


def indexed(fused):
    pixels = np.zeros(fused.shape, np.uint8)
    for name, m in fused.masks.items():
        if cv2.countNonZero(cv2.bitwise_and(pixels, pixels, mask=m)):
            raise ValueError("Unresolved pixel collision")
        cv2.copyTo(np.full_like(pixels, LABELS.index(name) + 1), m, pixels)
    if cv2.countNonZero(cv2.bitwise_and(pixels, pixels, mask=fused.ignored)):
        raise ValueError("Abstention cannot be a training label")
    pixels[fused.ignored != 0] = 255
    return pixels


def palette(root):
    dest = root / "sam3" / "masks"
    dest.mkdir(exist_ok=True)
    spec = dict(
        labels={str(i + 1): k for i, k in enumerate(LABELS)},
        unassigned=0,
        ignore=255,
        verified_background=False,
        status="automatic, unverified; exclude disputed pixels",
    )
    path = dest / "labels.json"
    if not path.exists():
        write_json(path, spec)
    else:
        import json

        if json.loads(path.read_text()) != spec:
            raise ValueError("Incompatible label map")


def save_index(root, index, fused):
    pixels = indexed(fused)
    dest = root / "sam3" / "masks" / f"{index:06}.png"
    ok, encoded = cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise OSError("Cannot encode class raster")
    if dest.exists():
        if dest.read_bytes() != encoded.tobytes():
            raise ValueError("Incompatible raster at resume")
        return
    tmp = dest.with_suffix(".png.tmp")
    tmp.write_bytes(encoded.tobytes())
    tmp.replace(dest)
