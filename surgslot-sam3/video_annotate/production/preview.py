"""Fixed, shared colours for the detector and the propagated candidates."""

from __future__ import annotations

import cv2
import numpy as np
from ..labels import LabelMapper

LABEL_COLORS = {
    "blood vessel": (84, 90, 248),
    "bone": (205, 233, 255),
    "dura": (232, 211, 54),
    "fat": (39, 198, 255),
    "lig flavum": (89, 213, 101),
    "retractor": (251, 120, 68),
    "soft tissue": (208, 99, 211),
    "disc": (126, 141, 179),
    "bubble": (201, 197, 160),
}

SIZE = (768, 432)
INK = (29, 23, 14)
WHITE = (244, 244, 237)
ACCENT = (195, 225, 100)
MUTED = (189, 177, 157)


def paint(image, masks):
    layer = image.copy()
    contours = []
    for name in sorted(masks):
        small = cv2.resize(masks[name], SIZE, interpolation=cv2.INTER_NEAREST)
        color = LABEL_COLORS[name]
        layer[small != 0] = color
        borders, _ = cv2.findContours(small, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours.append((borders, color))
    out = cv2.addWeighted(image, 0.61, layer, 0.39, 0)
    for borders, color in contours:
        cv2.drawContours(out, borders, -1, color, 1, cv2.LINE_AA)
    return out


def caption(img, text, x, y, size=0.55, color=WHITE, thick=1):
    cv2.putText(
        img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thick, cv2.LINE_AA
    )


def panel(left, right, index, t, seed, instrument_label="retractor"):
    w, h = SIZE
    out = np.empty((h + 116, 2 * w, 3), np.uint8)
    out[:] = INK
    out[58 : 58 + h, :w] = left
    out[58 : 58 + h, w:] = right
    out[58 : 58 + h, w - 1 : w + 1] = INK
    caption(out, "YOLO", 24, 37, 0.73, WHITE, 2)
    caption(out, f"Single frame   /   conf >= {seed:.2f}", 110, 36, 0.52, MUTED)
    caption(out, f"{t:06.1f} s", w - 124, 36, 0.58, WHITE)
    caption(out, "SurgSLOT", w + 24, 37, 0.73, ACCENT, 2)
    caption(out, "Bidirectional fusion", w + 155, 36, 0.52, MUTED)
    caption(out, f"Frame  {index+1:04d}", 2 * w - 156, 36, 0.56, WHITE)
    x = 28
    for label in sorted(set(LabelMapper(instrument_label).report().values()) - {None}):
        cv2.rectangle(out, (x, h + 80), (x + 14, h + 94), LABEL_COLORS[label], -1)
        caption(out, label, x + 24, h + 93, 0.54)
        x += int(90 + 10 * len(label))
    caption(out, "AUTO LABELS   /   REVIEW REQUIRED", 2 * w - 340, h + 93, 0.51, MUTED)
    return out
