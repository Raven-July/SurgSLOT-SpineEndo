from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class FrameInfo:
    index: int
    path: Path
    width: int
    height: int


@dataclass
class YoloInstance:
    instance_id: int
    class_id: int
    source_label: str
    confidence: float
    bbox_xyxy: list[float]
    polygons: list[list[list[float]]]
    mapped_label: str | None
    mapping_status: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class YoloFrameResult:
    frame_index: int
    image_name: str
    width: int
    height: int
    instances: list[YoloInstance] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "frame_index": self.frame_index,
            "image_name": self.image_name,
            "image_width": self.width,
            "image_height": self.height,
            "instances": [instance.as_dict() for instance in self.instances],
        }
