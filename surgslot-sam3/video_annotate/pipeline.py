from __future__ import annotations

from dataclasses import asdict
import hashlib
from pathlib import Path
import time
import traceback
from typing import Any

from .config import RunConfig
from .evidence import merge_evidence
from .io_utils import OutputLayout, discover_frames, load_manual_documents, write_json
from .labels import LabelMapper
from .sam3_stage import run_sam3_stage
from .yolo_inference import run_yolo_inference


def _json_parameters(config: RunConfig) -> dict[str, Any]:
    return {
        key: (
            [str(item) for item in value]
            if isinstance(value, tuple)
            else str(value) if isinstance(value, Path) else value
        )
        for key, value in asdict(config).items()
    }


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_hashes(config, frames):
    sources = {"images": {f.path.name: _sha256(f.path) for f in frames}}
    weights = config.yolo_root / "weights"
    sources["yolo_weights"] = {
        p.relative_to(weights).as_posix(): _sha256(p)
        for p in sorted(weights.rglob("*"))
        if p.is_file()
    }
    if not config.skip_sam3:
        sources["checkpoint"] = _sha256(config.checkpoint)
    return sources


def _verify_manual_hashes(config: RunConfig, hashes: dict[str, str]) -> None:
    if config.manual is None:
        return
    for filename, expected in hashes.items():
        actual = hashlib.sha256((config.manual / filename).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Source doctor JSON changed during run: {filename}")


def run_pipeline(config: RunConfig) -> dict[str, Any]:
    mapper = LabelMapper(config.instrument_label)
    frames = discover_frames(config.images)
    manual_documents, manual_hashes = load_manual_documents(frames, config.manual)
    layout = OutputLayout.create(config.version_root)
    started = time.monotonic()
    try:
        sources = _source_hashes(config, frames)
        write_json(layout.root / "source_sha256.json", sources)
        yolo_results, yolo_report = run_yolo_inference(config, frames, layout, mapper)
        merged_documents, evidence_report = merge_evidence(
            frames,
            manual_documents,
            yolo_results,
            config.yolo_seed_confidence,
            config.yolo_supplement_confidence,
        )
        write_json(layout.yolo_json / "evidence_report.json", evidence_report)
        write_json(
            layout.yolo_json / "track_report.json",
            [doc["surgslot_input_evidence"]["yolo"] for doc in merged_documents],
        )
        for document in merged_documents:
            evidence = document["surgslot_input_evidence"]
            evidence["yolo"] = [
                row for row in evidence["yolo"] if row["mapped_label"] is not None
            ]
        sam3_report = run_sam3_stage(
            config, frames, merged_documents, layout, yolo_results=yolo_results
        )
        _verify_manual_hashes(config, manual_hashes)
        if _source_hashes(config, frames) != sources:
            raise RuntimeError("Input image or model changed during inference")
        report = {
            "status": "complete",
            "frames": len(frames),
            "images": str(config.images),
            "manual": str(config.manual) if config.manual else None,
            "manual_json_count": len(manual_hashes),
            "manual_json_sha256": manual_hashes,
            "manual_source_unchanged": True,
            "source_sha256": "source_sha256.json",
            "images_and_models_unchanged": True,
            "parameters": _json_parameters(config),
            "label_mapping": mapper.report(),
            "yolo": yolo_report,
            "evidence": evidence_report,
            "sam3": sam3_report,
            "elapsed_seconds": round(time.monotonic() - started, 1),
        }
        write_json(layout.root / "run_report.json", report)
        return report
    except BaseException:
        write_json(
            layout.root / "FAILED.json",
            {
                "status": "failed",
                "parameters": _json_parameters(config),
                "traceback": traceback.format_exc(),
            },
        )
        raise
