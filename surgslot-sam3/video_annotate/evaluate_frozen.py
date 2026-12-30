"""CPU-only comparison of completed production predictions to independent LabelMe.

No model initialization and no predictor calls. The reference must have an
embedded original image. Pair by byte hash, never by position or just frame name.
"""

from __future__ import annotations

import argparse
import base64
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean

import cv2
import numpy as np

from .labels import DOCTOR_LABELS
from .sam3_geometry import class_masks
from .production.detect import decode
from .production.metrics import bitset, correspondence, compare, SIZE
from .io_utils import write_json

LABELS = sorted(DOCTOR_LABELS)
METHODS = ("yolo_raw", "yolo_seed", "fused")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_bytes().decode("utf-8-sig"))


def index_manual(directory):
    found = {}
    for p in sorted(directory.glob("*.json")):
        obj = load(p)
        if "shapes" not in obj:
            continue
        if (
            any(key.startswith("surgslot") for key in obj)
            or any(
                (obj.get("flags") or {}).get(k)
                for k in ("automatic", "machine_generated", "generated")
            )
            or any(
                s.get("source") in ("sam3", "yolo")
                or (s.get("flags") or {}).get("automatic")
                for s in obj["shapes"]
            )
        ):
            raise ValueError("Reference includes machine-generated annotations")
        if not obj.get("imageData"):
            raise ValueError("A reference lacks embedded image bytes")
        key = digest(base64.b64decode(obj["imageData"]))
        if key in found:
            raise ValueError("Duplicate reference image")
        if any(s["label"] not in DOCTOR_LABELS for s in obj["shapes"]):
            raise ValueError("Unknown ground truth label")
        found[key] = (p, digest(p.read_bytes()))
    return found


def frame_pair(root, row, refs):
    i = row["index"]
    p = root / "frames" / row["file"]
    if p.name != f"{i:06d}.jpg" or digest(p.read_bytes()) != row["sha256"]:
        raise ValueError(f"Incorrect sampled image at {i}")
    file, sha = refs[row["sha256"]]
    gt = load(file)
    det = load(root / "yolo/json" / f"{i:06d}.json")
    pred = load(root / "sam3/json" / f"{i:06d}.json")
    if (
        det["frame_index"] != i
        or det["image_name"] != p.name
        or pred["surgslot"]["frame_index"] != i
    ):
        raise ValueError("Prediction frame mismatch")
    if (
        pred["surgslot"]["manual"]
        or pred["imageData"] is not None
        or (root / "sam3/json" / pred["imagePath"]).resolve() != p.resolve()
    ):
        raise ValueError("Unexpected manual source or image pointer")
    size = (gt["imageHeight"], gt["imageWidth"])
    if size != (det["image_height"], det["image_width"]) or size != (
        pred["imageHeight"],
        pred["imageWidth"],
    ):
        raise ValueError("Dimension mismatch")
    if any(
        s["label"] not in DOCTOR_LABELS or s.get("source") not in ("yolo", "sam3")
        for s in pred["shapes"]
    ):
        raise ValueError("Unexpected shape or label")
    return p, gt, det, pred, sha


def detector_masks(instances, h, w, threshold):
    masks = {}
    for inst in instances:
        name = inst["mapped_label"]
        if not name or inst["confidence"] < threshold or not inst["area"]:
            continue
        if name not in DOCTOR_LABELS:
            raise ValueError("Unknown prediction class")
        arr = decode(inst["mask_zlib_packbits"], h, w)
        if cv2.countNonZero(arr) != inst["area"]:
            raise ValueError("Invalid native mask")
        if name in masks:
            masks[name] |= arr
        else:
            masks[name] = arr
    return masks


def mask_counts(ref, pred):
    g = cv2.countNonZero(ref) if ref is not None else 0
    p = cv2.countNonZero(pred) if pred is not None else 0
    tp = cv2.countNonZero(ref & pred) if g and p else 0
    return g, p, tp


def scores(g, p, tp):
    if not g + p:
        return None, None
    return 2 * tp / (g + p), tp / (g + p - tp)


def collapse(rows):
    positive = [r for r in rows if r["gt"]]
    result = {
        "positive_frames": len(positive),
        "pred_frames": sum(r["pred"] > 0 for r in rows),
        "misses": sum(not r["pred"] for r in positive),
        "pred_unmarked": sum(r["pred"] > 0 and not r["gt"] for r in rows),
    }
    for m in ("dice", "iou"):
        result[m] = mean(r[m] for r in positive) if positive else None
    flow_union = sum(r["flow_union"] for r in rows)
    result["temporal_iou"] = (
        sum(r["flow_common"] for r in rows) / flow_union if flow_union else None
    )
    for prefix, subset in [("positive_pixel", positive), ("all_pixel", rows)]:
        g, p, t = [sum(r[k] for r in subset) for k in ("gt", "pred", "tp")]
        result[prefix + "_dice"], result[prefix + "_iou"] = scores(g, p, t)
        result[prefix + "_pred"] = p
    result["gt_area"] = sum(r["gt"] for r in rows)
    result["tp"] = sum(r["tp"] for r in rows)
    return result


def tabulate(rows):
    groups = {}
    for label in LABELS:
        groups[label] = {}
        for m in METHODS:
            vals = [r for r in rows if r["label"] == label and r["method"] == m]
            groups[label][m] = collapse(vals)
    return groups


def macro(table, active):
    fields = [
        "dice",
        "iou",
        "all_pixel_dice",
        "all_pixel_iou",
        "positive_pixel_dice",
        "positive_pixel_iou",
    ]
    return {
        m: {k: mean(table[l][m][k] for l in active) for k in fields} for m in METHODS
    }


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(root, manual, out, callback=None):
    report = load(root / "run_report.json")
    if report.get("status") != "complete" or report.get("manual_json_count") != 0:
        raise ValueError("Only completed blind predictions are eligible")
    params = report["parameters"]
    manifest = load(root / "frames.json")
    timeline = manifest["frames"]
    hashes = {r["sha256"] for r in timeline}
    if len(hashes) != len(timeline) or len(timeline) != report["frames"]:
        raise ValueError("Duplicate or missing frames")
    refs = index_manual(manual)
    if set(refs) != hashes:
        raise ValueError(
            f"Reference matching failed: {len(hashes & set(refs))}/{len(timeline)}"
        )
    out.mkdir(parents=True, exist_ok=False)
    previous = None
    rows, areas, pairs = [], [], []
    h, w = manifest["height"], manifest["width"]
    flow = {m: [0, 0] for m in (*METHODS, "doctor")}
    counts = Counter()
    for i, row in enumerate(timeline):
        if i != row["index"]:
            raise ValueError("Frames must be in order")
        p, gt, det, pred, sha = frame_pair(root, row, refs)
        image = cv2.imread(str(p))
        if image.shape[:2] != (h, w):
            raise ValueError("Wrong decoded shape")
        pairs.append(
            dict(
                frame=i + 1,
                index=i,
                time=row["target_s"],
                source_index=row["source_frame"],
                image_sha256=row["sha256"],
                doctor_sha256=sha,
            )
        )
        counts.update(s["shape_type"] for s in gt["shapes"])
        maps = {
            "doctor": class_masks(gt["shapes"], h, w),
            "yolo_raw": detector_masks(det["instances"], h, w, params["confidence"]),
            "yolo_seed": detector_masks(det["instances"], h, w, params["seed"]),
            "fused": class_masks(pred["shapes"], h, w),
        }
        bits = {k: bitset(v) for k, v in maps.items()}
        gray = cv2.cvtColor(
            cv2.resize(
                cv2.resize(image, (768, 432), interpolation=cv2.INTER_AREA),
                SIZE,
                interpolation=cv2.INTER_AREA,
            ),
            cv2.COLOR_BGR2GRAY,
        )
        if previous is not None:
            x, y, valid = correspondence(gray, prev_gray)
            warped = {k: cv2.remap(previous[k], x, y, cv2.INTER_NEAREST) for k in maps}
            for k in maps:
                inter, union = compare(warped[k], bits[k], valid)
                flow[k][0] += inter
                flow[k][1] += union
        for key, masks in maps.items():
            layer = np.zeros((h, w), np.uint8)
            for mask in masks.values():
                layer += mask
            areas.append(
                dict(
                    frame=i + 1,
                    method=key,
                    coverage=cv2.countNonZero(layer) / layer.size,
                    overlap=int(np.count_nonzero(layer > 1)) / layer.size,
                )
            )
        for j, label in enumerate(LABELS):
            for m in METHODS:
                g, n, t = mask_counts(maps["doctor"].get(label), maps[m].get(label))
                d, u = scores(g, n, t)
                a, b = 0, 0
                if previous is not None:
                    a, b = compare(warped[m] & (1 << j), bits[m] & (1 << j), valid)
                mode = (
                    pred["surgslot"]["evidence"].get(label, {}).get("mode", "absent")
                    if m == "fused"
                    else ""
                )
                rows.append(
                    dict(
                        frame=i + 1,
                        time_s=row["target_s"],
                        label=label,
                        method=m,
                        mode=mode,
                        gt=g,
                        pred=n,
                        tp=t,
                        dice=d if g else None,
                        iou=u if g else None,
                        flow_common=a,
                        flow_union=b,
                    )
                )
        if callback is not None:
            callback(i, row["target_s"], image, maps)
        previous, prev_gray = bits, gray
    if not all(digest(p.read_bytes()) == sig for p, sig in refs.values()):
        raise RuntimeError("Reference files changed during scoring")
    table = tabulate(rows)
    active = [l for l in LABELS if table[l]["fused"]["positive_frames"]]
    supported = [l for l in active if l in report["label_mapping"].values()]
    clip = {}
    for k in flow:
        clip[k] = {
            v: mean(r[v] for r in areas if r["method"] == k)
            for v in ("overlap", "coverage")
        }
        clip[k]["temporal_iou"] = flow[k][0] / flow[k][1] if flow[k][1] else None
    result = dict(
        frames=len(timeline),
        raster=[w, h],
        matches=len(refs),
        shape_counts=dict(counts),
        labels=active,
        supported=supported,
        by_class=table,
        macro=macro(table, active),
        mapped_macro=macro(table, supported),
        clip=clip,
        temporal_size=list(SIZE),
        production_metrics=report["sam3"]["metrics"],
        thresholds=[params["confidence"], params["seed"]],
        definition="Frame mean on GT-positive frames per class; macro equally weights annotated labels.",
    )
    write_csv(
        out / "metrics_by_class.csv",
        [dict(label=l, method=m, **table[l][m]) for l in LABELS for m in METHODS],
    )
    write_csv(out / "frame_class.csv", rows)
    write_csv(out / "coverage.csv", areas)
    write_csv(out / "pairs.csv", pairs)
    write_json(out / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "manual", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    print(evaluate(args.run, args.manual, args.out)["macro"])
