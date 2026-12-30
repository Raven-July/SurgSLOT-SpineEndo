from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

from PIL import Image

from .types import FrameInfo


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def natural_key(path: Path) -> list[int | str]:
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def discover_frames(directory: Path) -> list[FrameInfo]:
    paths = sorted(
        (
            path
            for path in directory.iterdir()
            if path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=natural_key,
    )
    if not paths:
        raise ValueError(f"No supported images in {directory}")
    if len({path.stem for path in paths}) != len(paths):
        raise ValueError(f"Duplicate image stems in {directory}")
    frames = []
    expected_size = None
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            width, height = image.size
        if expected_size is None:
            expected_size = (width, height)
        elif (width, height) != expected_size:
            raise ValueError("All video frames must have the same dimensions")
        frames.append(FrameInfo(index, path.resolve(), width, height))
    return frames


def load_manual_documents(
    frames: list[FrameInfo], manual_directory: Path | None
) -> tuple[list[dict[str, Any] | None], dict[str, str]]:
    if manual_directory is None:
        return [None for _ in frames], {}
    documents: list[dict[str, Any] | None] = []
    hashes: dict[str, str] = {}
    for frame in frames:
        path = manual_directory / f"{frame.path.stem}.json"
        if not path.is_file():
            documents.append(None)
            continue
        raw = path.read_bytes()
        document = json.loads(raw)
        if (document.get("imageWidth"), document.get("imageHeight")) != (
            frame.width,
            frame.height,
        ):
            raise ValueError(f"Image/JSON dimensions differ: {path}")
        if not isinstance(document.get("shapes", []), list):
            raise ValueError(f"Invalid LabelMe shapes: {path}")
        documents.append(copy.deepcopy(document))
        hashes[path.name] = hashlib.sha256(raw).hexdigest()
    return documents, hashes


@dataclass(frozen=True)
class OutputLayout:
    root: Path
    yolo_visual: Path
    yolo_json: Path
    sam3_visual: Path
    sam3_refined: Path
    sam3_json: Path

    @classmethod
    def create(cls, root: Path) -> "OutputLayout":
        if root.exists():
            raise FileExistsError(f"Output version already exists: {root}")
        layout = cls(
            root=root,
            yolo_visual=root / "yolo" / "visual",
            yolo_json=root / "yolo" / "json",
            sam3_visual=root / "sam3" / "visual",
            sam3_refined=root / "sam3" / "refined",
            sam3_json=root / "sam3" / "json",
        )
        for directory in (
            layout.yolo_visual,
            layout.yolo_json,
            layout.sam3_visual,
            layout.sam3_refined,
            layout.sam3_json,
        ):
            directory.mkdir(parents=True, exist_ok=False)
        return layout


def relative_image_path(json_directory: Path, image: Path) -> str:
    return Path(os.path.relpath(image, start=json_directory)).as_posix()
