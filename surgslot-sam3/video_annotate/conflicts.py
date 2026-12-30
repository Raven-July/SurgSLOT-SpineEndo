"""Hold out unsupported components that contradict local doctor positives."""

from __future__ import annotations

import cv2
import numpy as np

from .sam3_geometry import components, mask_shapes

# Overlap alone cannot resolve these layered or transient structures.
LAYERED = frozenset({"blood vessel", "bubble"})


def incompatible_core(label, cores):
    if label in LAYERED:
        return None
    foreign = [
        m for other, m in cores.items() if other != label and other not in LAYERED
    ]
    if not foreign:
        return None
    union = np.bitwise_or.reduce(foreign)
    if label in cores:
        union &= 1 - cores[label]
    return union


def hold_conflicts(masks, originals, cores):
    """Inspect after temporal fusion, before boundary coordination.

    Only missing-label propagation is eligible. Preserve the entire disputed
    component for review instead of slicing a prediction along a doctor contour.
    """
    held = []
    for label in sorted(masks.keys() - originals.keys()):
        foreign = incompatible_core(label, cores)
        if foreign is None or not (foreign & masks[label]).any():
            continue
        for part in components(masks[label]):
            pixels = cv2.countNonZero(part)
            overlap = cv2.countNonZero(part & foreign)
            if 2 * overlap < pixels:
                continue
            hits = {
                other: cv2.countNonZero(core & part)
                for other, core in cores.items()
                if other not in LAYERED and (core & part).any()
            }
            polygons, _ = mask_shapes(part, label, min_area=0, epsilon=0)
            held.append(
                {
                    "type": "propagation_doctor_conflict",
                    "label": label,
                    "action": "review_only",
                    "area": pixels,
                    "foreign_core_pixels": overlap,
                    "foreign_core_fraction": overlap / pixels,
                    "doctor_labels": hits,
                    "candidate_polygons": [p["points"] for p in polygons],
                }
            )
            masks[label] = masks[label] & (1 - part)
    return held
