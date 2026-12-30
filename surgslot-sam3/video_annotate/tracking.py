"""Class-independent, one-to-one short-gap association of cached instance masks."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .types import FrameInfo


@dataclass
class Detection:
    mask: np.ndarray
    audit: dict


@dataclass
class _Region:
    mask: np.ndarray
    centroid: np.ndarray
    area: int
    appearance: np.ndarray


@dataclass
class _Track:
    track_id: int
    last_seen: int
    region: _Region


def _region(mask, image, appearance=None):
    moments = cv2.moments(mask, binaryImage=True)
    area = int(moments["m00"])
    if not area:
        return None
    centroid = np.array([moments["m10"], moments["m01"]]) / area
    if appearance is None:
        hist = cv2.calcHist([image], [0, 1, 2], mask, [8] * 3, [0, 256] * 3)
        appearance = np.sqrt(hist.ravel() / area)
    return _Region(mask, centroid, area, appearance)


def _compare(previous, current):
    intersection = cv2.countNonZero(previous.mask & current.mask)
    iou = intersection / (previous.area + current.area - intersection)
    distance = np.linalg.norm(previous.centroid - current.centroid)
    proximity = float(np.exp(-distance / np.sqrt(max(previous.area, current.area))))
    similarity = float(np.clip(previous.appearance @ current.appearance, 0, 1))
    if iou < 0.2 or proximity < 0.35 or (iou < 0.5 and similarity < 0.25):
        return None
    return {
        "motion_iou": iou,
        "proximity": proximity,
        "appearance": similarity,
        "score": 0.65 * iou + 0.2 * proximity + 0.15 * similarity,
    }


class TrackAssociator:
    """Keep the last observation for one missed frame, warping at each step."""

    def __init__(self):
        self._tracks: dict[int, _Track] = {}
        self._previous = None
        self.histories: dict[int, list[dict]] = {}

    def _warp(self, gray, index):
        if not self._tracks:
            return
        # Backwards flow samples the previous mask at each current pixel.
        flow = cv2.calcOpticalFlowFarneback(
            gray, self._previous, None, 0.5, 3, 21, 3, 5, 1.2, 0
        )
        y, x = np.indices(gray.shape, dtype=np.float32)
        flow[:, :, 0] += x
        flow[:, :, 1] += y
        for key, track in list(self._tracks.items()):
            if index - track.last_seen > 2:
                del self._tracks[key]
                continue
            mask = cv2.remap(track.region.mask, flow, None, cv2.INTER_NEAREST)
            region = _region(mask, None, track.region.appearance)
            if region is None:
                del self._tracks[key]
            else:
                track.region = region

    def update(self, frame: FrameInfo, detections: list[Detection], single_frame=False):
        scale = min(1.0, 512 / max(frame.width, frame.height))
        size = (max(1, round(frame.width * scale)), max(1, round(frame.height * scale)))
        # Single-image proposals require no flow or appearance comparison.
        if single_frame:
            image = np.zeros((*size[::-1], 3), np.uint8)
        else:
            image = cv2.imread(str(frame.path))
            if image is None:
                raise ValueError(f"Cannot read tracking frame {frame.index + 1}")
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        self._warp(gray, frame.index)
        self._previous = gray
        tracks = list(self._tracks.values())
        regions = []
        for detection in detections:
            mask = cv2.resize(detection.mask, size, interpolation=cv2.INTER_NEAREST)
            region = _region(mask, image)
            if region is None:
                detection.audit["status"] = "insufficient_geometry"
                continue
            regions.append((region, detection.audit))
        scores = np.zeros((len(tracks), len(regions)))
        metrics = {}
        for i, track in enumerate(tracks):
            for j, (region, _) in enumerate(regions):
                match = _compare(track.region, region)
                if match:
                    gap = frame.index - track.last_seen
                    metrics[i, j] = {**match, "frame_gap": gap}
                    scores[i, j] = match["score"] / gap
        rows, cols = linear_sum_assignment(scores, maximize=True)
        matches = {j: i for i, j in zip(rows, cols) if scores[i, j] > 0}
        for j, (region, audit) in enumerate(regions):
            if j in matches:
                i = matches[j]
                key = tracks[i].track_id
                audit["association"] = metrics[i, j]
                last = self.histories[key][-1]
                audit["label_switch"] = last["mapped_label"] != audit["mapped_label"]
            else:
                key = len(self.histories) + 1
                self.histories[key] = []
                audit["association"] = None
                audit["label_switch"] = False
            self._tracks[key] = _Track(key, frame.index, region)
            audit["track_id"] = key
            self.histories[key].append(audit)
