"""Bounded, read-only five-frame windows for temporal correction."""

from __future__ import annotations
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from .metrics import LABELS
from .preview import SIZE as DISPLAY
from .reversals import GRID, Sample, aligned, connect, correct


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(root: Path, row: dict, shape: tuple):
    i = row["index"]
    if row["file"] != f"{i:06}.jpg":
        raise ValueError("Unexpected frame name")
    raw = (root / "frames" / row["file"]).read_bytes()
    geometry = (root / f"sam3/json/{i:06}.json").read_bytes()
    png = (root / f"sam3/masks/{i:06}.png").read_bytes()
    doc = json.loads(geometry)
    meta = doc["surgslot"]
    if (
        digest(raw) != row["sha256"]
        or meta["manual"]
        or meta["frame_index"] != i
        or "slot_decisions" not in meta
        or doc["imageData"] is not None
        or any(x.get("source") not in ("sam3", "yolo") for x in doc["shapes"])
    ):
        raise ValueError("Expected aligned automatic slot output")
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    pixels = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    if (
        image is None
        or pixels is None
        or pixels.dtype != np.uint8
        or pixels.shape != shape
        or image.shape[:2] != shape
    ):
        raise ValueError("Mismatched native images")
    if np.any((pixels > len(LABELS)) & (pixels != 255)):
        raise ValueError("Unknown semantic ID")
    thumb = cv2.resize(image, DISPLAY, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(
        cv2.resize(thumb, GRID, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
    )
    return Sample(i, pixels, gray, thumb, doc), dict(
        image=row["sha256"], png=digest(png), json=digest(geometry)
    )


def _edge(a, b):
    return connect(a.result()[0], b.result()[0])


def _process(i, readers, links, finish):
    samples = {j: f.result()[0] for j, f in readers.items()}
    links = {j: f.result() for j, f in links.items()}
    votes = aligned(i, samples, links)
    current = samples[i]
    out, actions = correct(current, votes)
    return finish(current, out, actions, samples, readers[i].result()[1])


def process(root, rows, shape, finish, workers=3):
    """All directions read original masks. Only the writer receives revisions."""
    todo = deque()
    readers = {}
    links = {}
    n = len(rows)
    with ThreadPoolExecutor(3) as inputs, ThreadPoolExecutor(
        2
    ) as motion, ThreadPoolExecutor(workers) as pool:
        for i in range(n):
            if rows[i]["index"] != i:
                raise ValueError("Frame order changed")
            lo = max(0, i - 2)
            hi = min(n, i + 3)
            for j in range(lo, hi):
                if j not in readers:
                    readers[j] = inputs.submit(read, root, rows[j], shape)
                if j > lo and j - 1 not in links:
                    links[j - 1] = motion.submit(_edge, readers[j - 1], readers[j])
            readers.pop(lo - 1, None)
            links.pop(lo - 1, None)
            todo.append(pool.submit(_process, i, readers.copy(), links.copy(), finish))
            if len(todo) >= workers + 3:
                yield todo.popleft().result()
        while todo:
            yield todo.popleft().result()
