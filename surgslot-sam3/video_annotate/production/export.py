"""Stream bounded propagation windows to LabelMe, review logs and paired video."""

from __future__ import annotations

from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import time

import cv2
from ..io_utils import relative_image_path, write_json
from ..sam3_geometry import mask_shapes
from .detect import compact_write
from .propagate import read_yolo, window_path
from .fusion import fuse
from .slot_stream import ordered, palette, save_index, thumbnail
from .metrics import Audit, SIZE, bitset
from .preview import paint, panel, SIZE as DISPLAY


def wait_for(path, follow):
    deadline = time.monotonic() + 600
    while not path.exists():
        if not follow or time.monotonic() > deadline:
            raise RuntimeError(f"Missing stage output {path.name}")
        time.sleep(1)


def evidence(layout, count, follow=False):
    ids = json.loads((layout.sam3_refined / "anchors.json").read_text())["indices"]
    if ids[0] != 0 or ids[-1] != count - 1 or ids != sorted(set(ids)):
        raise ValueError("Invalid window boundaries")
    pending = defaultdict(list)
    for lo, hi in zip(ids, ids[1:]):
        path = window_path(layout, lo, hi)
        wait_for(path, follow)
        data = json.loads(path.read_text())
        if (data["first"], data["last"]) != (lo, hi):
            raise ValueError("Window metadata does not match its filename")
        for row in data["rows"]:
            if not lo <= row["index"] <= hi or row["anchor"] not in (lo, hi):
                raise ValueError("Out-of-window support")
            pending[row["index"]].append(row)
        for i in range(lo, hi):
            yield i, pending.pop(i, [])
    yield ids[-1], pending.pop(ids[-1], [])
    if pending:
        raise ValueError("Unconsumed evidence")


def document(frame, t, layout, fused):
    shapes = []
    for label, mask in list(fused.masks.items()):
        rec = fused.records[label]
        use_tracker = rec["mode"] != "local_fallback"
        sources = (
            [r["anchor"] for r in rec["support"] if not r["empty"]]
            if use_tracker
            else []
        )
        if rec["instance_ids"]:
            sources.append(frame.index)
        sources.extend(rec.get("neighbour_frames", []))
        if "slot_source" in rec:
            sources.append(rec["slot_source"])
        src = (
            "sam3"
            if use_tracker and any(not r["empty"] for r in rec["support"])
            else "yolo"
        )
        if fused.decisions is None:
            src = "sam3" if use_tracker else "yolo"
        score = (
            rec["local_confidence"]
            or rec.get("neighbour_score")
            or min(r["weight"] for r in rec["support"])
        )
        parts, holes = mask_shapes(
            mask,
            label,
            min_area=8,
            epsilon=0.8,
            flags={"automatic": True, "needs_review": True, src: True},
            description="Unverified automatic candidate",
        )
        rec["hole_splits"] = holes
        if not parts:
            rec["area"] = 0
            rec["issues"].append("unexportable_fragment")
            del fused.masks[label]
            continue
        for part in parts:
            part.update(
                source=src,
                source_frames=sorted(set(sources)),
                confidence=score,
                needs_review=True,
            )
        shapes.extend(parts)
    return dict(
        version="5.5.0",
        flags={"automatic": True, "needs_review": True},
        shapes=shapes,
        imagePath=relative_image_path(layout.sam3_json, frame.path),
        imageData=None,
        imageHeight=frame.height,
        imageWidth=frame.width,
        surgslot=dict(
            frame_index=frame.index,
            target_s=t,
            manual=False,
            evidence=fused.records,
            conflicts=fused.conflicts,
            **(
                {"slot_decisions": fused.decisions}
                if fused.decisions is not None
                else {}
            ),
        ),
    )


def process(a, layout, frame, predictions):
    fused = fuse(read_yolo(layout, frame.index), predictions, frame, a.seed, a.stride)
    return finish(a, layout, frame, fused, thumbnail(frame))


def finish(a, layout, frame, fused, thumb):
    i = frame.index
    t = a.start + i / a.fps
    doc = document(frame, t, layout, fused)
    path = layout.sam3_json / f"{i:06d}.json"
    if path.exists():
        if json.loads(path.read_text()) != doc:
            raise RuntimeError(f"Incompatible export at {i}")
    else:
        compact_write(path, doc)
    if fused.decisions is not None:
        save_index(layout.root, i, fused)
    gray = cv2.cvtColor(
        cv2.resize(thumb, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
    )
    item = dict(
        index=i,
        time=t,
        records=fused.records,
        conflicts=fused.conflicts,
        shapes=len(doc["shapes"]),
        gray=gray,
        decisions=fused.decisions,
    )
    for key, masks in (
        ("yolo_raw", fused.raw),
        ("yolo_seed", fused.baseline),
        ("fused", fused.masks),
    ):
        item[key] = bitset(masks)
        item[key + "_classes"] = set(masks)
    raw = paint(thumb, fused.raw)
    local = paint(thumb, fused.baseline)
    final = paint(thumb, fused.masks)
    return item, raw, final, panel(local, final, i, t, a.seed, a.instrument_label)


def stream(a, frames, layout):
    if a.fusion == "slots":
        palette(layout.root)
        yield from ordered(
            a, layout, frames, evidence(layout, len(frames), a.follow), finish
        )
        return
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = deque()
        for i, pred in evidence(layout, len(frames), a.follow):
            tasks.append(pool.submit(process, a, layout, frames[i], pred))
            if len(tasks) >= 6:
                yield tasks.popleft().result()
        while tasks:
            yield tasks.popleft().result()


def export(a, frames, layout):
    audit = Audit()
    targets = [
        layout.yolo_visual / "preview.mp4",
        layout.sam3_visual / "preview.mp4",
        layout.sam3_visual / "comparison.mp4",
    ]
    writers = []
    start = time.monotonic()
    try:
        for path, size in zip(
            targets, [DISPLAY, DISPLAY, (DISPLAY[0] * 2, DISPLAY[1] + 116)]
        ):
            writer = cv2.VideoWriter(
                str(path.with_suffix(".partial.mp4")),
                cv2.VideoWriter_fourcc(*"mp4v"),
                a.fps,
                size,
            )
            if not writer.isOpened():
                raise OSError("Preview codec unavailable")
            writers.append(writer)
        for n, (item, *images) in enumerate(stream(a, frames, layout), 1):
            if n != item["index"] + 1:
                raise RuntimeError("Nonsequential output")
            audit.add(item)
            for w, image in zip(writers, images, strict=True):
                w.write(image)
            if n % 100 == 0 or n == len(frames):
                print(
                    f"Exported {n}/{len(frames)} in {time.monotonic()-start:.1f}s",
                    flush=True,
                )
    finally:
        for writer in writers:
            writer.release()
    if len(audit.rows) != len(frames):
        raise RuntimeError("Incomplete frame export")
    wait_for(layout.sam3_refined / "run_report.json", a.follow)
    for path in targets:
        partial = path.with_suffix(".partial.mp4")
        cap = cv2.VideoCapture(str(partial))
        length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if length != len(frames):
            raise OSError(f"Incorrect preview length {length}")
        partial.replace(path)
    report = audit.report()
    report["fusion"] = a.fusion
    report["videos"] = [str(p.relative_to(layout.root)) for p in targets]
    with (layout.root / "per_frame.csv.tmp").open("w", newline="") as f:
        csvout = csv.DictWriter(f, fieldnames=list(audit.rows[0]))
        csvout.writeheader()
        csvout.writerows(audit.rows)
    (layout.root / "per_frame.csv.tmp").replace(layout.root / "per_frame.csv")
    write_json(layout.sam3_json / "review.json", audit.review)
    write_json(layout.sam3_json / "run_report.json", report)
    print("SS metrics:", report["metrics"], flush=True)
    return report
