"""Optional anti-flicker stage for a completed blind production run."""

from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import dataclass
from functools import partial
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
from ..io_utils import OutputLayout, relative_image_path, write_json
from ..sam3_geometry import mask_shapes
from .detect import compact_write
from .metrics import LABELS
from .reversal_stream import digest, process
from .reversals import IGNORE


@dataclass(frozen=True)
class Output:
    layout: OutputLayout
    origin: Path


def _geometry(sample, pixels, actions, window, dest):
    i = sample.index
    path = dest.layout.root / f"frames/{i:06d}.jpg"
    doc = copy.deepcopy(sample.doc)
    doc["imagePath"] = relative_image_path(dest.layout.sam3_json, path)
    info = doc["surgslot"]
    evidence = info["evidence"]
    info["temporal_correction"] = dict(
        actions=actions, prior_run=os.path.relpath(dest.origin, dest.layout.root)
    )
    if not actions:
        return doc
    shapes = []
    for code, label in enumerate(LABELS, 1):
        old = sample.pixels == code
        mask = (pixels == code).astype(np.uint8)
        if np.array_equal(old, mask):
            shapes.extend(x for x in doc["shapes"] if x["label"] == label)
            continue
        details = actions.get(label, {})
        # Track the origin of every retained or newly supplied class.
        sources = set()
        observations = []
        for j in [i, *details.get("sources", [])]:
            for part in window[j].doc["shapes"]:
                if part["label"] == label:
                    sources.update(part["source_frames"])
                    sources.add(j)
                    observations.append(part)
        rec = evidence.setdefault(
            label,
            dict(
                area=0,
                local_confidence=0.0,
                mode="unknown",
                support=[],
                issues=[],
                instance_ids=[],
                bidirectional_iou=None,
            ),
        )
        rec.update(
            before_temporal_area=rec["area"],
            before_temporal_mode=rec["mode"],
            area=cv2.countNonZero(mask),
            mode="temporal_correction" if mask.any() else "unknown",
        )
        rec["issues"].append("temporal_correction")
        if not rec["area"]:
            continue
        if not observations or not sources:
            raise ValueError("Corrected mask has no recorded supporting evidence")
        source = "sam3" if any(s["source"] == "sam3" for s in observations) else "yolo"
        score = min(x["confidence"] for x in observations)
        parts, holes = mask_shapes(
            mask,
            label,
            8,
            0.8,
            flags={
                "automatic": True,
                "needs_review": True,
                source: True,
                "temporal_correction": True,
            },
            description="Motion-supported pseudo-label, unverified",
        )
        rec["hole_splits"] = holes
        if not parts:
            # Small residual clipping fragments cannot be represented as polygons.
            pixels[mask != 0] = IGNORE
            rec.update(mode="unknown", area=0)
            rec["issues"].append("unexportable_fragment")
            continue
        for part in parts:
            part.update(
                source=source,
                source_frames=sorted(sources),
                confidence=score,
                needs_review=True,
            )
        shapes.extend(parts)
    doc["shapes"] = shapes
    return doc


def save(sample, pixels, actions, window, hashes, *, dest):
    i = sample.index
    root = dest.layout.root
    doc = _geometry(sample, pixels, actions, window, dest)
    if np.any((sample.pixels == IGNORE) & (pixels != IGNORE)):
        raise ValueError("Input abstention was overwritten")
    counts = np.bincount(pixels.ravel(), minlength=256)
    if sum(counts[10:255]) or any(
        counts[k] != doc["surgslot"]["evidence"].get(name, {}).get("area", 0)
        for k, name in enumerate(LABELS, 1)
    ):
        raise ValueError("Area or palette mismatch")
    png = root / f"sam3/masks/{i:06}.png"
    ok, b = cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok or png.exists():
        raise OSError("Cannot save PNG")
    tmp = png.with_suffix(".tmp")
    tmp.write_bytes(b.tobytes())
    tmp.replace(png)
    compact_write(root / f"sam3/json/{i:06}.json", doc)
    t = doc["surgslot"]["target_s"]
    row = dict(
        index=i,
        seconds=t,
        image=f"frames/{i:06}.jpg",
        mask=f"sam3/masks/{i:06}.png",
        labelme=f"sam3/json/{i:06}.json",
        image_sha256=hashes["image"],
        mask_sha256=digest(b),
        input_png_sha256=hashes["png"],
        input_json_sha256=hashes["json"],
        ignore_px=int(counts[IGNORE]),
        empty=int(not counts[1:10].any()),
    )
    row.update({f"area_id_{k}": int(counts[k]) for k in range(1, 10)})
    row["filled"] = int(
        np.count_nonzero((sample.pixels == 0) & (pixels > 0) & (pixels < IGNORE))
    )
    row["reassigned"] = int(
        np.count_nonzero(
            (sample.pixels != pixels) & (sample.pixels > 0) & (pixels < IGNORE)
        )
    )
    row["withheld"] = int(counts[IGNORE]) - cv2.countNonZero(
        (sample.pixels == IGNORE).astype(np.uint8)
    )
    return row


def _check(origin):
    old = json.loads((origin / "run_report.json").read_text())
    if (
        old.get("status") != "complete"
        or old.get("manual_json_count") != 0
        or old.get("parameters", {}).get("fusion") != "slots"
        or not old.get("sources_unchanged")
    ):
        raise ValueError("Expected completed automatic slots production")
    manifest = json.loads((origin / "frames.json").read_text())
    table = json.loads((origin / "sam3/masks/labels.json").read_text())
    if (
        table.get("ignore") != 255
        or table.get("unassigned") != 0
        or table["labels"] != {str(k): name for k, name in enumerate(LABELS, 1)}
    ):
        raise ValueError("Incompatible indexed labels")
    if len(manifest["frames"]) != old["frames"] or not old["frames"]:
        raise ValueError("Incompatible frame count")
    for i, row in enumerate(manifest["frames"]):
        if (
            i != row["index"]
            or abs(row["target_s"] - manifest["start_s"] - i / manifest["fps"]) > 1e-5
        ):
            raise ValueError("Unexpected timeline")
    return old, manifest, table


def stabilize(origin, output_root, case, version=1, workers=3):
    if (
        not case.strip()
        or Path(case).name != case
        or case in (".", "..")
        or version < 1
        or not 1 <= workers <= 8
    ):
        raise ValueError("Invalid case, version or worker count")
    origin = origin.resolve()
    old, manifest, table = _check(origin)
    root = output_root.resolve() / case / f"version_{version}"
    layout = OutputLayout.create(root)
    tick = time.monotonic()
    try:
        dest = Output(layout, origin)
        for name in ("frames", "frames.json", "source_sha256.json"):
            (root / name).symlink_to(
                os.path.relpath(origin / name, root),
                target_is_directory=name == "frames",
            )
        (root / "sam3/masks").mkdir()
        write_json(root / "sam3/masks/labels.json", table)
        params = {
            **old["parameters"],
            "fusion": "stabilized",
            "case": case,
            "version": version,
            "output_root": str(output_root.resolve()),
            "origin": os.path.relpath(origin, root),
            "radius": 2,
            "correction_flow": "DIS 480x270",
            "iteration_count": 1,
        }
        params.pop("replay_of", None)
        write_json(root / "parameters.json", params)
        shape = manifest["height"], manifest["width"]
        rows = []
        for r in process(
            origin, manifest["frames"], shape, partial(save, dest=dest), workers
        ):
            if r["index"] != len(rows):
                raise ValueError("Ordering violation")
            rows.append(r)
            if len(rows) % 100 == 0 or len(rows) == old["frames"]:
                print(
                    "Corrected",
                    len(rows),
                    "/",
                    old["frames"],
                    round(time.monotonic() - tick, 1),
                    "s",
                    flush=True,
                )
        if len(rows) != old["frames"]:
            raise ValueError("Incomplete correction")
        tmp = root / "downstream_pairs.csv.tmp"
        with tmp.open("x", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        tmp.replace(root / "downstream_pairs.csv")
        summary = {
            k: sum(t[k] for t in rows)
            for k in ("filled", "reassigned", "withheld", "ignore_px", "empty")
        }
        summary["changed_frames"] = sum(
            bool(t["filled"] or t["reassigned"] or t["withheld"]) for t in rows
        )
        write_json(layout.sam3_json / "run_report.json", summary)
        write_json(
            root / "run_report.json",
            dict(
                status="complete",
                frames=len(rows),
                parameters=params,
                manual_json_count=0,
                label_mapping=old["label_mapping"],
                source_manifest="frames.json",
                models="source_sha256.json",
                upstream="origin",
                source_checks="input hashes in downstream_pairs.csv",
                output_type="automatic_pseudo_labels",
                correction=summary,
            ),
        )
        print(summary, flush=True)
    except BaseException as e:
        write_json(
            root / "FAILED.json", dict(stage="stabilize", error=type(e).__name__)
        )
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--origin", required=True, type=Path)
    p.add_argument("--case", required=True)
    p.add_argument("--output-root", default=Path("outputs"), type=Path)
    p.add_argument("--version", default=1, type=int)
    p.add_argument("--workers", default=3, type=int)
    cv2.setNumThreads(1)
    stabilize(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
