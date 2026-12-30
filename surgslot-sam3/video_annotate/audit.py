"""Read one complete run without opening input images, doctor files or other runs."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .io_utils import natural_key, write_json
from .labels import DOCTOR_LABELS
from .priority import frame_events, missing_events, rank_episodes


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _trace(raw, rows, doc, refinements):
    stage = doc["surgslot"]
    fusion = {r["track_id"]: r for r in stage["detector_tracks"]}
    final = Counter()
    for s in doc["shapes"]:
        source = s.get("source") or {}
        if source.get("origin") == "yolo":
            final[source["track_id"], s["label"]] += 1
    evidence = []
    instances = {r["instance_id"]: r for r in raw["instances"]}
    if len(instances) != len(rows):
        raise ValueError("Raw detections and track report differ")
    for item in rows:
        obj = instances[item["instance_id"]]
        if any(
            obj[k] != item[k] for k in ("mapped_label", "source_label", "confidence")
        ):
            raise ValueError("Mismatched detector provenance")
        key, label = item["track_id"], item["mapped_label"]
        records = refinements.get(key, [])
        accepted = sum(x["accepted"] for x in records)
        why = Counter(
            x["trials"][-1]["reason"] if x["trials"] else "no_trial"
            for x in records
            if not x["accepted"]
        )
        evidence.append(
            dict(
                source_label=item["source_label"],
                class_id=obj["class_id"],
                instance_id=obj["instance_id"],
                label=label,
                mapping=obj["mapping_status"],
                confidence=item["confidence"],
                threshold=item["threshold"],
                status=item["status"],
                decision=item.get("decision", item["status"]),
                competition=item.get("competition"),
                weak_rivals=item.get("weak_rivals", []),
                competing_instances=item.get("competing_instances", []),
                track_id=key,
                segment_id=item.get("segment_id"),
                refinement_count=len(records),
                refined=bool(accepted),
                accepted_polygons=accepted,
                failures=dict(why),
                final_polygons=final[key, label],
            )
        )
    # Include unobserved frames reached by propagation. A track can have no
    # current-frame detector row, and a failed refinement can still be bridged.
    paths = []
    for key, r in fusion.items():
        paths.append(
            dict(
                track_id=key,
                segment_id=r["anchors"][0]["segment_id"],
                label=r["label"],
                anchors=r["anchors"],
                support=r["support"],
                bidirectional_iou=r["bidirectional_iou"],
                issues=r["issues"],
                added_pixels=r["added_pixels"],
                final_polygons=final[key, r["label"]],
            )
        )
    return evidence, paths


def _reason(rows, paths, available):
    if not available:
        return "no_mapped_source"
    if not rows:
        return "no_raw_detection"
    if not any(x["track_id"] is not None for x in rows):
        return (
            "below_threshold"
            if all(x["status"] == "low_confidence" for x in rows)
            else "invalid_geometry"
        )
    accepted = [x for x in rows if x["status"] == "accepted"]
    if not accepted:
        return "competition" if any(x["competition"] for x in rows) else "admission"
    if not any(x["refined"] for x in accepted):
        return (
            "refinement_failed"
            if any(x["refinement_count"] for x in accepted)
            else "no_refinement"
        )
    if any(
        "conflict" in issue or issue == "source_disagreement"
        for p in paths
        for issue in p["issues"]
    ):
        return "conflict"
    return "fusion_or_contour"


def _update(counts, rows, paths):
    counts.update(
        raw_instances=len(rows),
        threshold_passed=sum(r["track_id"] is not None for r in rows),
        competing=sum(bool(r["competition"]) for r in rows),
        admitted=sum(r["status"] == "accepted" for r in rows),
        refined=sum(r["refined"] for r in rows),
        fusion=len(paths),
        bilateral=sum(p["bidirectional_iou"] is not None for p in paths),
        unknown=sum(p["support"] == "unknown" for p in paths),
        added=sum(p["added_pixels"] > 0 for p in paths),
        exported_tracks=sum(p["final_polygons"] > 0 for p in paths),
    )
    for p in paths:
        counts.update("issue_" + k for k in set(p["issues"]))


def audit_run(run: Path, output: Path, budget: int = 3):
    report = _read(run / "run_report.json")
    if report["status"] != "complete" or not report["sam3"]["sam3_executed"]:
        raise ValueError("A complete SAM3 run is required")
    stage = run / "sam3/json"
    yolo = run / "yolo/json"
    names = sorted(
        map(Path, _read(run / "source_sha256.json")["images"]), key=natural_key
    )
    if any(path.is_absolute() or len(path.parts) != 1 for path in names):
        raise ValueError("Expected frame filenames")
    tracks = _read(yolo / "track_report.json")
    if len(tracks) != len(names) or len(names) != report["frames"]:
        raise ValueError("Mismatched frame count")
    refs = defaultdict(lambda: defaultdict(list))
    for r in _read(stage / "refinement_report.json"):
        if r["source"] == "yolo":
            refs[r["frame"]][r["track_id"]].append(r)
    lengths = Counter(
        (x["track_id"], x["segment_id"])
        for row in tracks
        for x in row
        if x["track_id"] is not None
    )
    short = {k for k, v in lengths.items() if v <= 2}
    annotated = set()
    timeline, events, boxes = [], [], []
    segments = defaultdict(list)
    counts = defaultdict(Counter)
    for i, (name, rows) in enumerate(zip(names, tracks)):
        name = name.with_suffix(".json")
        raw = _read(yolo / name)
        doc = _read(stage / name)
        meta = doc["surgslot"]
        if raw["frame_index"] != i or meta["frame_index"] != i:
            raise ValueError("Frame order mismatch")
        if meta["input_evidence"]["manual_available"]:
            annotated.add(i + 1)
        observed, paths = _trace(raw, rows, doc, refs[i])
        risks, bounds = frame_events(i, doc, raw, rows, short)
        events.extend(risks)
        boxes.append(bounds)
        stages = {}
        for label in sorted(DOCTOR_LABELS):
            items = [r for r in observed if r["label"] == label]
            routes = [r for r in paths if r["label"] == label]
            reason = (
                None
                if label in bounds
                else _reason(items, routes, label in report["label_mapping"].values())
            )
            stages[label] = dict(present=label in bounds, missing=reason)
            c = counts[label]
            _update(c, items, routes)
            c.update(
                raw_frames=bool(items),
                passed_frames=any(x["track_id"] is not None for x in items),
                admitted_frames=any(x["status"] == "accepted" for x in items),
                refined_frames=any(x["refined"] for x in items),
                final_frames=label in bounds,
                detector_frames=any(x["final_polygons"] for x in routes),
            )
            if reason:
                c["missing_" + reason] += 1
        for r in observed + paths:
            if r["track_id"] is not None:
                segments[r["track_id"], r["segment_id"], r["label"]].append((i + 1, r))
        timeline.append(
            dict(
                frame=i + 1,
                annotated=i + 1 in annotated,
                instances=observed,
                paths=paths,
                detector_gap=doc.get("surgslot_detector_gap"),
                doctor_propagation=meta["automatic"],
                labels=stages,
            )
        )
    tracks_summary = []
    for (key, segment, label), records in sorted(segments.items()):
        c = Counter()
        items = [r for _, r in records if "decision" in r]
        paths = [r for _, r in records if "support" in r]
        _update(c, items, paths)
        tracks_summary.append(
            dict(
                track_id=key,
                segment_id=segment,
                label=label,
                span=[records[0][0], records[-1][0]],
                decisions=Counter(r["decision"] for r in items),
                counts=c,
            )
        )
    events.extend(missing_events(boxes))
    queue = rank_episodes(events, annotated, budget)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "trace.json", timeline)
    write_json(output / "segments.json", tracks_summary)
    write_json(output / "funnel.json", counts)
    write_json(output / "priority_review.json", queue)
    return queue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=3)
    options = parser.parse_args()
    if options.budget < 0:
        parser.error("budget must be nonnegative")
    queue = audit_run(options.run, options.out, options.budget)
    print(len(queue["episodes"]), "review episodes")
    for row in queue["suggested_annotations"]:
        print(row["frame"], row["labels"], row["reason"], row["span"])


if __name__ == "__main__":
    main()
