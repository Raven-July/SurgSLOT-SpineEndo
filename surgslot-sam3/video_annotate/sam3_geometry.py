"""Pure mask, polygon and temporal-fusion helpers for video annotation."""

import cv2
import numpy as np
from PIL import Image, ImageDraw


def shape_mask(shape, height, width):
    """Match LabelMe/PIL rasterization, including circles in the source data."""
    points = [tuple(point) for point in shape["points"]]
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    kind = shape.get("shape_type", "polygon")
    if kind == "polygon" and len(points) >= 3:
        draw.polygon(points, fill=1)
    elif kind == "circle" and len(points) == 2:
        (x, y), (x2, y2) = points
        radius = float(np.hypot(x2 - x, y2 - y))
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=1)
    elif kind == "rectangle" and len(points) == 2:
        (x, y), (x2, y2) = points
        draw.rectangle((min(x, x2), min(y, y2), max(x, x2), max(y, y2)), fill=1)
    else:
        raise ValueError(
            f"Unsupported/invalid LabelMe region: {kind}, {len(points)} points"
        )
    return np.asarray(canvas, dtype=np.uint8).copy()


def filter_source_shapes(document, height, width, args):
    """Record tool speckles without altering source geometry or its indices."""
    info = []
    for index, shape in enumerate(document.get("shapes", [])):
        mask = shape_mask(shape, height, width)
        ys, xs = np.nonzero(mask)
        info.append(
            (
                index,
                shape,
                int(mask.sum()),
                int(np.ptp(xs)) + 1 if len(xs) else 0,
                int(np.ptp(ys)) + 1 if len(ys) else 0,
            )
        )
    largest = {}
    for _, shape, area, _, _ in info:
        if (shape.get("flags") or {}).get("yolo"):
            continue
        largest[shape["label"]] = max(largest.get(shape["label"], 0), area)
    removed = []
    for index, shape, area, width_, height_ in info:
        flags = shape.get("flags") or {}
        if area and (
            flags.get("keep_small") or flags.get("preserve") or flags.get("no_refine")
        ):
            continue
        protected = shape["label"] in args.protect_small_class
        tiny = area < args.source_min_area and not protected
        speckle = (
            not protected
            and area <= args.artifact_max_area
            and max(width_, height_) <= args.artifact_max_size
            and largest[shape["label"]] >= 4096
            and area <= largest[shape["label"]] * 0.02
        )
        if area == 0 or tiny or speckle:
            removed.append(
                {
                    "shape_index": index,
                    "label": shape["label"],
                    "area": area,
                    "size": [width_, height_],
                    "reason": "empty" if not area else "tool_speckle",
                }
            )
    if removed:
        document["surgslot_filtered_shapes"] = removed
    return removed


def valid_source_shapes(document):
    removed = {
        record["shape_index"] for record in document.get("surgslot_filtered_shapes", [])
    }
    return [
        (index, shape)
        for index, shape in enumerate(document.get("shapes", []))
        if index not in removed
    ]


def components(mask):
    count, ids = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    for index in range(1, count):
        yield (ids == index).astype(np.uint8)


def positive_core(mask, radius=6):
    if not mask.any():
        return mask.copy()
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    radius = min(radius, max(1.0, float(distance.max()) * 0.4))
    return (distance > radius).astype(np.uint8)


def refinement_points(mask, padding, num_points=3, dilate=5):
    """Return an expanded box and distributed interior positive points."""
    height, width = mask.shape
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    radius = min(dilate, max(1, int(np.sqrt(len(xs)) * 0.03)))
    px = max(2, (x1 - x0) * padding) + radius
    py = max(2, (y1 - y0) * padding) + radius
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    interior = distance[ys, xs] >= max(1, float(distance.max()) * 0.3)
    candidates = np.column_stack((xs[interior], ys[interior]))
    candidates = candidates[:: max(1, len(candidates) // 4096)]
    depth = distance[candidates[:, 1], candidates[:, 0]]
    selected = [candidates[int(depth.argmax())]]
    nearest = np.full(len(candidates), np.inf)
    for _ in range(min(num_points, len(candidates)) - 1):
        nearest = np.minimum(nearest, ((candidates - selected[-1]) ** 2).sum(axis=1))
        selected.append(candidates[int((nearest * depth).argmax())])
    points = np.array(
        [
            [max(0, x0 - px), max(0, y0 - py)],
            [min(width - 1, x1 + px), min(height - 1, y1 + py)],
            *selected,
        ],
        dtype=np.float32,
    ) / [width, height]
    return points.astype(np.float32), np.array(
        [2, 3] + [1] * len(selected), dtype=np.int32
    )


def fuse_predictions(candidates, threshold=0.5):
    """Distance-weighted probability fusion, including empty predictions."""
    weights = np.array([1.0 / max(1, distance) for _, distance in candidates])
    probability = sum(
        probability.astype(np.float32) * float(weight) / 255
        for (probability, _), weight in zip(candidates, weights)
    ) / float(weights.sum())
    iou = None
    if len(candidates) == 2:
        left, right = (
            probability.astype(np.float32) / 255 > threshold
            for probability, _ in candidates
        )
        union = np.count_nonzero(left | right)
        iou = float(np.count_nonzero(left & right) / union) if union else 1.0
    return (probability > threshold).astype(np.uint8), iou


def mask_shapes(mask, label, min_area=8, epsilon=1.0, flags=None, description=""):
    """Split hole-bearing masks into ordinary polygons while preserving holes."""
    shapes, holes = [], 0

    def collect(part, xoffset=0, yoffset=0):
        nonlocal holes
        if not part.any():
            return
        contours, hierarchy = cv2.findContours(
            part, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
        )
        inner = [
            index for index in range(len(contours)) if hierarchy[0, index, 3] != -1
        ]
        if inner:
            contour = contours[
                max(inner, key=lambda index: cv2.contourArea(contours[index]))
            ]
            x, y, width, height = cv2.boundingRect(contour)
            holes += 1
            if part.shape[1] >= part.shape[0] and part.shape[1] > 2:
                cut = min(part.shape[1] - 1, max(1, x + width // 2))
                collect(part[:, :cut].copy(), xoffset, yoffset)
                collect(part[:, cut:].copy(), xoffset + cut, yoffset)
            else:
                cut = min(part.shape[0] - 1, max(1, y + height // 2))
                collect(part[:cut].copy(), xoffset, yoffset)
                collect(part[cut:].copy(), xoffset, yoffset + cut)
            return
        for contour in contours:
            if cv2.contourArea(contour) < min_area:
                continue
            # Simplifying the two sides of a hole cut independently can move an
            # entire edge by one pixel. Keep the exact run endpoints on slices.
            if part.shape == mask.shape and epsilon:
                contour = cv2.approxPolyDP(contour, epsilon, True)
            polygon = contour.reshape(-1, 2)
            if len(polygon) < 3:
                continue
            polygon = polygon + [xoffset, yoffset]
            shapes.append(
                {
                    "label": label,
                    "points": polygon.astype(float).tolist(),
                    "group_id": None,
                    "shape_type": "polygon",
                    "flags": dict(flags or {}),
                    "description": description,
                    "mask": None,
                }
            )

    collect(mask.astype(np.uint8))
    return shapes, holes


def class_masks(shapes, height, width):
    masks = {}
    for shape in shapes:
        masks.setdefault(shape["label"], np.zeros((height, width), dtype=np.uint8))
        masks[shape["label"]] |= shape_mask(shape, height, width)
    return masks


def overlap_pairs(masks, automatic_labels, original_masks=None):
    conflicts, manual = [], []
    labels = sorted(masks)
    for index, left in enumerate(labels):
        for right in labels[index + 1 :]:
            overlap = masks[left] & masks[right]
            if (
                original_masks is not None
                and left in original_masks
                and right in original_masks
            ):
                overlap &= 1 - (original_masks[left] & original_masks[right])
            pixels = int(np.count_nonzero(overlap))
            if pixels:
                item = {"labels": [left, right], "pixels": pixels}
                (conflicts if {left, right} & automatic_labels else manual).append(item)
    return conflicts, manual


def clean_candidate(mask, seed, label, args):
    result = mask.astype(np.uint8).copy()
    if label not in args.protect_small_class and args.boundary_smooth:
        radius = args.boundary_smooth
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1)
        )
        result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel)
        result = cv2.medianBlur(result, 3)
    count, ids, stats, _ = cv2.connectedComponentsWithStats(result, connectivity=8)
    minimum = (
        args.min_area if label in args.protect_small_class else args.min_component_area
    )
    for component in range(1, count):
        if stats[component, cv2.CC_STAT_AREA] < minimum and not np.any(
            seed[ids == component]
        ):
            result[ids == component] = 0
    return result


def temporal_consensus(local, seed, candidates, args, trusted_seed=None):
    weights = np.array([1.0 / max(1, distance) for _, distance in candidates])
    probability = sum(
        value.astype(np.float32) / 255 * float(weight)
        for (value, _), weight in zip(candidates, weights)
    ) / float(weights.sum())
    target = probability > args.mask_threshold
    union = np.count_nonzero(target | local.astype(bool))
    agreement = float(np.count_nonzero(target & local.astype(bool)) / max(1, union))
    info = {"local_tracking_iou": agreement, "used": True}
    if seed.any() and (not target.any() or agreement < 0.1):
        info.update(used=False, reason="tracking_disagrees_with_positive_anchor")
        return local.copy(), local.astype(np.float32), info
    score = (1 - args.temporal_weight) * local + args.temporal_weight * probability
    result = (score > args.mask_threshold).astype(np.uint8)
    if local.any():
        support = cv2.dilate(
            local | seed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        )
        result &= support
    result |= positive_core(
        seed if trusted_seed is None else trusted_seed, args.core_radius
    )
    return result, score, info


def coordinate_boundaries(masks, source_masks, scores, locked_labels=()):
    """Resolve only new narrow boundary conflicts using joint evidence."""
    labels = sorted(masks)
    if len(labels) < 2:
        return masks, {"resolved_pixels": 0, "ambiguous_pixels": 0}
    occupancy = sum(mask.astype(np.int16) for mask in masks.values())
    original_count = (
        sum(mask.astype(np.int16) for mask in source_masks.values())
        if source_masks
        else np.zeros_like(occupancy)
    )
    editable = (occupancy > 1) & (original_count < 2)
    for index, left in enumerate(labels):
        for right in labels[index + 1 :]:
            overlap = masks[left] & masks[right]
            if (
                left in locked_labels
                or right in locked_labels
                or "blood vessel" in (left, right)
                or overlap.sum()
                > 0.5 * max(1, min(masks[left].sum(), masks[right].sum()))
            ):
                editable &= ~overlap.astype(bool)
    ranks = []
    for label in labels:
        source = source_masks.get(label, np.zeros_like(masks[label]))
        if source.any():
            distance = cv2.distanceTransform(1 - source, cv2.DIST_L2, 5)
            proximity = np.exp(-distance / 12)
        else:
            proximity = np.zeros_like(source, dtype=np.float32)
        rank = (
            scores.get(label, masks[label].astype(np.float32)) * 0.45
            + proximity * 0.45
            + source * 0.75
            + positive_core(source) * 0.75
        )
        ranks.append(np.where(masks[label].astype(bool), rank, -100))
    rank_array = np.stack(ranks)
    maximum = rank_array.max(axis=0)
    winners = rank_array >= maximum[None] - 0.03
    unique = winners.sum(axis=0) == 1
    resolved = editable & unique
    result = {
        label: mask & (~resolved | winners[index]).astype(np.uint8)
        for index, (label, mask) in enumerate((label, masks[label]) for label in labels)
    }
    return result, {
        "resolved_pixels": int(resolved.sum()),
        "ambiguous_pixels": int((editable & ~unique).sum()),
    }


def render_overlay(frame, masks, colors, conflicts, alpha, original_masks=None):
    """Render order-independent class overlays and conflict hatching."""
    color_sum = np.zeros_like(frame, dtype=np.float32)
    count = np.zeros(frame.shape[:2], dtype=np.float32)
    for label, mask in masks.items():
        color_sum += mask[:, :, None] * np.array(colors[label], dtype=np.float32)
        count += mask
    active = count > 0
    overlay = frame.copy()
    overlay[active] = (
        frame[active] * (1 - alpha) + color_sum[active] / count[active, None] * alpha
    ).astype(np.uint8)
    for label, mask in masks.items():
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, colors[label], 2)
    for row, label in enumerate(masks):
        x, y = max(12, frame.shape[1] - 200), 62 + row * 25
        cv2.rectangle(overlay, (x, y - 12), (x + 14, y + 2), colors[label], -1)
        cv2.putText(
            overlay,
            label,
            (x + 22, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    yy, xx = np.indices(count.shape)
    for conflict in conflicts:
        left, right = conflict["labels"]
        overlap = masks[left] & masks[right]
        if (
            original_masks is not None
            and left in original_masks
            and right in original_masks
        ):
            overlap &= 1 - (original_masks[left] & original_masks[right])
        hatch = overlap.astype(bool) & ((xx + yy) % 14 < 2)
        overlay[hatch] = (255, 255, 255)
    return overlay
