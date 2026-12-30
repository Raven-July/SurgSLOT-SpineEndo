"""Rank local review episodes using only the evidence of the current run."""

from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np

# Ordinal review costs, not probabilities.
PRIORITY = {
    "semantic_competition": 90,
    "propagated_class_conflict": 85,
    "glare": 83,
    "instrument_isolation": 82,
    "correction": 80,
    "detector_gap": 78,
    "direction_disagreement": 68,
    "class_switch": 65,
    "doctor_conflict": 63,
    "missing_interval": 58,
    "short_track": 55,
    "one_sided": 50,
    "refinement_failed": 45,
    "unknown": 40,
}


def _box(shapes):
    points = [np.asarray(s["points"]) for s in shapes if s.get("points")]
    if not points:
        return None
    x, y, w, h = cv2.boundingRect(np.vstack(points).astype(np.float32))
    return [x, y, x + w, y + h]


def _overlap(a, b):
    if a is None or b is None:
        return 0
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = sum((r[2] - r[0]) * (r[3] - r[1]) for r in (a, b))
    return w * h / max(1, area - w * h)


def frame_events(index, document, raw, rows, short_tracks):
    final = defaultdict(list)
    for shape in document["shapes"]:
        final[shape["label"]].append(shape)
    bounds = {k: _box(v) for k, v in final.items()}
    events = []
    stage = document["surgslot"]

    def add(reason, labels, box, track=None, **evidence):
        events.append(
            dict(
                frame=index + 1,
                reason=reason,
                labels=sorted(set(labels)),
                bbox_xyxy=box,
                track_id=track,
                evidence=evidence,
            )
        )

    boxes = {x["instance_id"]: x["bbox_xyxy"] for x in raw["instances"]}
    tracked = {}
    for r in rows:
        track = r["track_id"]
        if track is None:
            continue
        label = r["mapped_label"]
        box = boxes[r["instance_id"]]
        tracked[track] = box
        details = dict(
            instance_id=r["instance_id"],
            confidence=r["confidence"],
            decision=r["decision"],
            segment_id=r["segment_id"],
        )
        rivals = {other["label"] for other in r.get("competing_instances", [])}
        if r.get("competition"):
            rivals.add(r["competition"]["label"])
        if rivals:
            add("semantic_competition", [label, *rivals], box, track, **details)
        elif r.get("label_switch") or r["decision"] == "uncertain_vote":
            add(
                "class_switch",
                [label, *r.get("vote_counts", {})],
                box,
                track,
                **details,
            )
        elif r["decision"] in {"doctor_conflict", "track_doctor_conflict"}:
            add(
                "doctor_conflict",
                [label, *r["doctor_cores"], *r["track_doctor_labels"]],
                box,
                track,
                **details,
            )
        elif (track, r["segment_id"]) in short_tracks and r["status"] == "review":
            add("short_track", [label], box, track, **details)
    for r in stage.get("detector_tracks", []):
        track, label = r["track_id"], r["label"]
        box = tracked.get(track, bounds.get(label))
        if r.get("highlight_fraction", 0) >= 0.05:
            add(
                "glare",
                [label],
                box,
                track,
                fraction=r["highlight_fraction"],
                held_pixels=r.get("held_glare_pixels", 0),
            )
        if r.get("conflicting_stream"):
            add(
                "propagated_class_conflict",
                [label, r["conflicting_stream"]],
                box,
                track,
                pixels=r["conflict_pixels"],
            )
        elif r["support"] == "unknown":
            add("unknown", [label], box, track, issues=r["issues"])
    for label, info in stage.get("automatic", {}).items():
        anchors = info.get("anchors", [])
        score = info.get("bidirectional_iou")
        if score is not None and score < 0.5:
            add(
                "direction_disagreement",
                [label],
                bounds.get(label),
                anchors_1based=anchors,
                iou=score,
            )
        elif len(anchors) == 1 and abs(index + 1 - anchors[0]) > 3 and label in bounds:
            add("one_sided", [label], bounds[label], anchors_1based=anchors)
    for r in stage.get("review", []):
        if r["type"] == "instrument_isolation":
            for name, delta in r["changes"].items():
                x, y, w, h = delta["bbox_xywh"]
                add(
                    r["type"],
                    [name],
                    [x, y, x + w, y + h],
                    changed_pixels=delta["pixels"],
                    fallback=r["fallback"],
                    excluded_frames=[q["frame_index"] + 1 for q in r["excluded"]],
                )
            continue
        label = r.get("label")
        if not label:
            continue
        track = r.get("track_id")
        box = tracked.get(track, bounds.get(label))
        if r.get("bbox_xywh"):
            x, y, w, h = r["bbox_xywh"]
            box = [x, y, x + w, y + h]
        kind = r["type"]
        if kind == "detector_gap":
            add(
                kind,
                [label, *[q["label"] for q in r["rivals"]]],
                box,
                track,
                tier=r["tier"],
                reason_code=r["reason"],
                candidate=r.get("candidate"),
            )
        elif kind in {
            "isolated_label_change",
            "missing_instance",
            "source_discrepancy",
        }:
            add(
                "correction",
                [label, r.get("source_label") or label],
                box,
                track,
                tier=r.get("tier"),
                issue=r.get("issue"),
                reason_code=r.get("reason"),
            )
        elif kind == "distant_one_sided":
            add("one_sided", [label], box, pixels=r["held_pixels"])
        elif kind == "refinement_rejected" and label not in bounds:
            add("refinement_failed", [label], box, track, reason_code=r.get("reason"))
        elif kind == "propagation_doctor_conflict":
            add(
                "propagated_class_conflict",
                [label, *r["doctor_labels"]],
                _box([{"points": p} for p in r["candidate_polygons"]]),
            )
    return events, bounds


def missing_events(boxes):
    """Bounded absences only. A neighbouring box is a search hint, not a mask."""
    last = {}
    for i, frame in enumerate(boxes):
        for label, box in frame.items():
            left = last.get(label)
            last[label] = i
            if left is None or left == i - 1:
                continue
            for j in range(left + 1, i):
                ref = left if j - left <= i - j else i
                yield dict(
                    frame=j + 1,
                    reason="missing_interval",
                    labels=[label],
                    bbox_xyxy=boxes[ref][label],
                    track_id=None,
                    evidence=dict(box_from_frame=ref + 1, bracket=[left + 1, i + 1]),
                )


def _related(a, b):
    if b["frame"] - a["frame"] > 2 or a["labels"] != b["labels"]:
        return False
    if a["reason"] != b["reason"]:
        return False
    if a["reason"] == "missing_interval":
        return a["evidence"]["bracket"] == b["evidence"]["bracket"]
    if a["track_id"] is not None and a["track_id"] == b["track_id"]:
        return True
    return _overlap(a["bbox_xyxy"], b["bbox_xyxy"]) >= 0.35 or (
        a["track_id"] is b["track_id"] is None
        and not (a["bbox_xyxy"] and b["bbox_xyxy"])
    )


def rank_episodes(events, annotated, budget=3):
    groups = []
    for event in sorted(events, key=lambda r: r["frame"]):
        group = next((g for g in reversed(groups) if _related(g[-1], event)), None)
        if group is None:
            group = []
            groups.append(group)
        group.append(event)
    episodes = []
    for group in groups:
        frames = sorted({e["frame"] for e in group})
        mid = (frames[0] + frames[-1]) / 2
        best = min(
            group,
            key=lambda r: (
                r["frame"] in annotated,
                not r["bbox_xyxy"],
                -r["evidence"].get("held_pixels", 0),
                abs(r["frame"] - mid),
                r["frame"],
            ),
        )
        episodes.append(
            dict(
                score=PRIORITY[best["reason"]] + min(12, 2 * (len(frames) - 1)),
                frame=best["frame"],
                span=[frames[0], frames[-1]],
                labels=best["labels"],
                reason=best["reason"],
                bbox_xyxy=best["bbox_xyxy"],
                evidence=best["evidence"],
                already_annotated=best["frame"] in annotated,
                observations=group,
            )
        )
    episodes.sort(key=lambda e: (-e["score"], e["frame"], e["labels"]))
    suggestions = []
    for rank, e in enumerate(episodes, 1):
        e["rank"] = rank
    # Spread a small annotation budget across different label sets first.
    for diverse in (True, False):
        for e in episodes:
            if len(suggestions) >= budget:
                break
            if e["already_annotated"] or not e["bbox_xyxy"]:
                continue
            if any(
                abs(e["frame"] - p["frame"]) < 4
                or (diverse and e["labels"] == p["labels"])
                for p in suggestions
            ):
                continue
            suggestions.append({k: v for k, v in e.items() if k != "observations"})
    return dict(
        frame_base=1,
        event_count=len(events),
        episodes=episodes,
        suggested_annotations=suggestions,
    )
