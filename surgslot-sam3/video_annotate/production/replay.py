"""Replay fusion from immutable blind YOLO and SurgSLOT evidence (CPU only)."""

from __future__ import annotations
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path

import cv2

from ..io_utils import OutputLayout, write_json
from ..labels import LabelMapper
from ..pipeline import _sha256
from .export import export
from .source import read_frames


@dataclass(frozen=True)
class Replay:
    start: float
    fps: float
    stride: int
    seed: float
    instrument_label: str
    fusion: str
    follow: bool = False


def link(path, source):
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    path.symlink_to(
        os.path.relpath(source, path.parent), target_is_directory=source.is_dir()
    )


def frozen(root, frames):
    """Fingerprint only inputs, never consume previous fused output as evidence."""
    fixed = [
        "frames.json",
        "parameters.json",
        "source_sha256.json",
        "yolo/json/run_report.json",
        "sam3/refined/anchors.json",
        "sam3/refined/run_report.json",
    ]
    ids = json.loads((root / "sam3/refined/anchors.json").read_text())["indices"]
    fixed.extend(
        f"sam3/refined/window_{i:06d}_{j:06d}.json" for i, j in zip(ids, ids[1:])
    )
    for frame in frames:
        fixed.append("frames/" + frame.path.name)
        fixed.append(f"yolo/json/{frame.index:06d}.json")
    return {f: _sha256(root / f) for f in fixed}


def replay(origin, output_root, case, version=1, fusion="slots"):
    origin = origin.resolve()
    if (
        not case.strip()
        or Path(case).name != case
        or case in {".", ".."}
        or version < 1
    ):
        raise ValueError("Invalid output case or version")
    if fusion not in {"slots", "legacy"}:
        raise ValueError("Unsupported fusion")
    record = json.loads((origin / "run_report.json").read_text())
    params = json.loads((origin / "parameters.json").read_text())
    if (
        record.get("manual_json_count") != 0
        or record.get("status") != "complete"
        or record.get("parameters") != params
        or not record.get("sources_unchanged")
    ):
        raise ValueError("Replay requires a completed blind production run")
    frames = read_frames(origin)
    if len(frames) != record["frames"] or len(frames) != params["frames"]:
        raise ValueError("Frame count mismatch")
    if record["label_mapping"] != LabelMapper(params["instrument_label"]).report():
        raise ValueError("Source mapping changed")
    config = Replay(
        **{
            k: params[k] for k in ("start", "fps", "stride", "seed", "instrument_label")
        },
        fusion=fusion,
    )
    hashes = frozen(origin, frames)
    root = output_root.resolve() / case / f"version_{version}"
    layout = OutputLayout.create(root)
    try:
        # Only use these links as inputs. No call to detect(), propagate() or sample().
        for name in ("frames", "frames.json", "source_sha256.json"):
            link(root / name, origin / name)
        for file in hashes:
            if file.startswith(("yolo/json/", "sam3/refined/")):
                link(root / file, origin / file)
        params.update(
            case=case,
            version=version,
            output_root=str(output_root.resolve()),
            fusion=fusion,
            replay_of=os.path.relpath(origin, root),
        )
        write_json(root / "parameters.json", params)
        write_json(root / "frozen_inputs.json", hashes)
        report = export(config, read_frames(root), layout)
        if frozen(origin, frames) != hashes:
            raise RuntimeError("Input changed during replay")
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
                stages_reused=["sample", "detect", "propagate"],
                frozen_evidence="frozen_inputs.json",
                label_mapping=record["label_mapping"],
                sam3=report,
            ),
        )
        return report
    except BaseException as e:
        write_json(root / "FAILED.json", dict(stage="replay", error=type(e).__name__))
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--origin", type=Path, required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--output-root", type=Path, default=Path("outputs"))
    p.add_argument("--version", type=int, default=1)
    p.add_argument("--fusion", choices=("slots", "legacy"), default="slots")
    cv2.setNumThreads(1)
    replay(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
