"""CLI for raw-video production. Inputs and successful stages are immutable."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import time
from pathlib import Path
import cv2
from ..io_utils import OutputLayout, write_json
from ..labels import LabelMapper
from ..pipeline import _sha256
from .source import sample, read_frames


@dataclass(frozen=True)
class ProductionConfig:
    video: Path
    case: str
    output_root: Path
    version: int
    start: float
    fps: float
    frames: int
    yolo_root: Path
    yolo_variant: str
    checkpoint: Path
    instrument_label: str
    confidence: float
    seed: float
    batch: int
    stride: int
    gpu: int
    until: str
    follow: bool
    resume: bool
    fusion: str = "slots"


def arguments(argv=None) -> ProductionConfig:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fusion", choices=("slots", "legacy"), default="slots")
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--case", required=True, help="De-identified output ID")
    p.add_argument("--output-root", type=Path, default=Path("outputs"))
    p.add_argument("--version", type=int, default=1)
    p.add_argument("--start", type=float, default=0)
    p.add_argument("--fps", type=float, default=10)
    p.add_argument("--frames", type=int, default=2500)
    p.add_argument("--yolo-root", type=Path, required=True)
    p.add_argument("--yolo-variant", choices=list("nsml"), default="l")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--instrument-label", default="retractor")
    p.add_argument("--confidence", type=float, default=0.25)
    p.add_argument("--seed", type=float, default=0.50)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--stride", type=int, default=10)
    p.add_argument(
        "--gpu", type=int, default=0, help="CUDA index within visible devices"
    )
    p.add_argument(
        "--until", choices=["sample", "detect", "propagate", "export"], default="export"
    )
    p.add_argument(
        "--follow",
        action="store_true",
        help="Export an existing propagation job as windows finish",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Verify and resume an unfinished matching version",
    )
    a = p.parse_args(argv)
    if a.follow and (not a.resume or a.until != "export"):
        p.error("--follow requires --resume and the export stage")
    if not a.case.strip() or Path(a.case).name != a.case or a.case in {".", ".."}:
        p.error("Use a single directory name for --case")
    if (
        a.version < 1
        or a.gpu < 0
        or not 0 < a.confidence <= a.seed <= 1
        or not 2 <= a.stride <= 30
        or a.batch < 1
    ):
        p.error("Invalid version, GPU, confidence, batch or stride")
    if (
        not (a.yolo_root / "weights" / "loader.pyc").is_file()
        or not a.checkpoint.is_file()
        or not a.video.is_file()
    ):
        p.error("Video, YOLO package or checkpoint missing")
    LabelMapper(a.instrument_label)
    return ProductionConfig(**vars(a))


def sources(a):
    weights = a.yolo_root / "weights"
    return dict(
        checkpoint=_sha256(a.checkpoint),
        yolo_weights={
            f.relative_to(weights).as_posix(): _sha256(f)
            for f in sorted(weights.rglob("*"))
            if f.is_file()
        },
    )


def main(argv=None):
    a = arguments(argv)
    cv2.setNumThreads(2)
    root = a.output_root.resolve() / a.case / f"version_{a.version}"
    params = {
        k: (str(v.resolve()) if isinstance(v, Path) else v)
        for k, v in vars(a).items()
        if k not in ("video", "resume", "until", "gpu", "batch", "follow")
    }
    if a.resume:
        if (root / "run_report.json").exists() or json.loads(
            (root / "parameters.json").read_text()
        ) != params:
            raise ValueError("Finished or incompatible version, choose a new --version")
        layout = OutputLayout(
            root,
            root / "yolo/visual",
            root / "yolo/json",
            root / "sam3/visual",
            root / "sam3/refined",
            root / "sam3/json",
        )
        manifest = json.loads((root / "frames.json").read_text())
        if manifest["source_sha256"] != _sha256(a.video):
            raise ValueError("Source video changed")
    else:
        layout = OutputLayout.create(root)
        write_json(root / "parameters.json", params)
    stage = "sample"
    try:
        if not a.resume:
            sample(a.video, root, a.start, a.fps, a.frames)
        if a.until == "sample":
            return
        frames = read_frames(root)
        if len(frames) != a.frames:
            raise ValueError("Unexpected sample size")
        stage = "detect"
        hashes = sources(a)
        marker = root / "source_sha256.json"
        if marker.exists():
            if json.loads(marker.read_text()) != hashes:
                raise ValueError("Model sources changed")
        else:
            write_json(marker, hashes)
        if a.follow and not (layout.sam3_refined / "anchors.json").is_file():
            raise ValueError("No active propagation plan")
        from .detect import detect

        if not (layout.yolo_json / "run_report.json").exists():
            detect(a, frames, layout)
        if a.until == "detect":
            return
        stage = "propagate"
        from .propagate import propagate

        if not a.follow and not (layout.sam3_refined / "run_report.json").exists():
            propagate(a, frames, layout)
        if a.until == "propagate":
            return
        stage = "export"
        from .export import export

        report = export(a, frames, layout)
        if (
            sources(a) != hashes
            or _sha256(a.video)
            != json.loads((root / "frames.json").read_text())["source_sha256"]
        ):
            raise RuntimeError("Source changed during inference")
        read_frames(root)
        write_json(
            root / "run_report.json",
            dict(
                status="complete",
                parameters=params,
                frames=len(frames),
                manual_json_count=0,
                source_manifest="frames.json",
                models="source_sha256.json",
                sources_unchanged=True,
                label_mapping=LabelMapper(a.instrument_label).report(),
                sam3=report,
            ),
        )
    except BaseException as e:
        failed = root / "FAILED.json"
        if failed.exists():
            failed = root / f"FAILED_{time.time_ns()}.json"
        write_json(failed, dict(stage=stage, error=type(e).__name__))
        raise


if __name__ == "__main__":
    main()
