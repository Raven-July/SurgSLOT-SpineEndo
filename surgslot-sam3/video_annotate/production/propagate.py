"""SurgSLOT-SAM3, with bounded per-interval memory and independent directions."""

from __future__ import annotations

import json
import time
import numpy as np
import cv2
from ..io_utils import write_json
from .detect import compact_write, decode, detection_path, encode


def read_yolo(layout, i):
    return json.loads(detection_path(layout, i).read_text())["instances"]


def quality(instances, threshold):
    best = {}
    for obj in instances:
        label = obj["mapped_label"]
        if label and obj["confidence"] >= threshold and obj["area"] >= 32:
            best[label] = max(best.get(label, 0), obj["confidence"])
    return sum(best.values())


def boundaries(scores, stride):
    """Keep shared endpoints; prefer nearby frames with many strong classes."""
    n = len(scores)
    indices = [0]
    radius = min(2, stride // 4)
    for center in range(stride, n - 1, stride):
        lo = max(indices[-1] + 1, center - radius)
        hi = min(n - 2, center + radius)
        if lo <= hi:
            indices.append(
                max(range(lo, hi + 1), key=lambda i: scores[i] - 0.08 * abs(i - center))
            )
    if n > 1:
        indices.append(n - 1)
    return indices


def seeds(instances, frame, threshold):
    merged = {}
    info = {}
    for x in instances:
        label = x["mapped_label"]
        if not label or x["confidence"] < threshold or x["area"] < 32:
            continue
        mask = decode(x["mask_zlib_packbits"], frame.height, frame.width)
        if label not in merged:
            merged[label] = mask
            info[label] = dict(instances=[], confidence=0.0)
        else:
            merged[label] |= mask
        info[label]["instances"].append(x["instance_id"])
        info[label]["confidence"] = max(info[label]["confidence"], x["confidence"])
    if not merged:
        return {}, {}
    # add_new_mask gives the last object priority at overlaps. Do not encode
    # arbitrary label order as anatomical ground truth. Local masks stay intact.
    ambiguous = sum(merged.values()) > 1
    usable = {}
    for label, mask in merged.items():
        original = cv2.countNonZero(mask)
        mask[ambiguous] = 0
        kept = cv2.countNonZero(mask)
        info[label].update(
            area=original,
            ambiguous=original - kept,
            used=kept >= max(32, original * 0.5),
        )
        if info[label]["used"]:
            usable[label] = mask
    return usable, info


def make_predictor(a):
    import torch
    from sam3.model_builder import build_surgslot_sam3_predictor

    torch.set_num_threads(2)
    torch.cuda.set_device(a.gpu)
    model = (
        build_surgslot_sam3_predictor(
            checkpoint_path=str(a.checkpoint),
            image_size=672,
            use_fa3=False,
            apply_postprocessing=False,
        )
        .cuda()
        .eval()
    )
    model.non_overlap_masks_for_output = False
    model.non_overlap_masks_for_mem_enc = False
    return model


def load_image(frame):
    from sam3.model.utils.sam2_utils import _load_img_as_tensor

    image, h, w = _load_img_as_tensor(str(frame.path), 672)
    if (h, w) != (frame.height, frame.width):
        raise ValueError("Frame dimensions changed")
    return image.float().sub_(0.5).div_(0.5)


def track(predictor, features, ordered, masks, info):
    """Reverse the feature order, not the tracker clock: long memory uses t-1."""
    import torch

    if not masks:
        return []
    start = ordered[0]
    state = predictor.init_state(
        video_height=start.height,
        video_width=start.width,
        num_frames=len(ordered),
        offload_video_to_cpu=True,
        offload_state_to_cpu=True,
    )
    state["cached_features"] = {j: features[f.index] for j, f in enumerate(ordered)}
    names = sorted(masks)
    for i, label in enumerate(names, 1):
        predictor.add_new_mask(
            inference_state=state,
            frame_idx=0,
            obj_id=i,
            mask=torch.from_numpy(masks[label]).float(),
        )
    rows = []
    for n, ids, _, logits, presence in predictor.propagate_in_video(
        inference_state=state,
        start_frame_idx=0,
        max_frame_num_to_track=len(ordered) - 1,
        reverse=False,
        propagate_preflight=True,
        tqdm_disable=True,
    ):
        if n == 0:  # a copied prompt cannot be independent evidence
            continue
        if list(ids) != list(range(1, len(names) + 1)):
            raise RuntimeError("Unexpected tracker object mapping")
        scores = presence.flatten().float().sigmoid().cpu().tolist()
        binary = (logits[:, 0] > 0).byte().cpu().numpy()
        for label, score, mask in zip(names, scores, binary, strict=True):
            valid = score >= 0.5 and bool(mask.any())
            rows.append(
                dict(
                    index=ordered[n].index,
                    anchor=start.index,
                    label=label,
                    presence=score,
                    distance=n,
                    confidence=info[label]["confidence"],
                    mask=encode(mask) if valid else None,
                )
            )
    if len(rows) != (len(ordered) - 1) * len(names):
        raise RuntimeError("Incomplete temporal window")
    return rows


def interval(predictor, frames, layout, threshold, images):
    # Cache backbone outputs for this short interval only. Never reuse object memory.
    left, li = seeds(read_yolo(layout, frames[0].index), frames[0], threshold)
    right, ri = seeds(read_yolo(layout, frames[-1].index), frames[-1], threshold)
    rows = []
    if left or right:
        features = {}
        for f, future in zip(frames, images, strict=True):
            tensor = future.result().cuda().unsqueeze(0)
            features[f.index] = (tensor, predictor.forward_image(tensor))
        rows.extend(track(predictor, features, frames, left, li))
        rows.extend(track(predictor, features, frames[::-1], right, ri))
    return dict(
        first=frames[0].index,
        last=frames[-1].index,
        left_seeds=li,
        right_seeds=ri,
        rows=rows,
    )


def window_path(layout, lo, hi):
    return layout.sam3_refined / f"window_{lo:06d}_{hi:06d}.json"


def propagate(a, frames, layout):
    import torch
    from concurrent.futures import ThreadPoolExecutor

    tic = time.monotonic()
    target = layout.sam3_refined / "anchors.json"
    if target.exists():
        ids = json.loads(target.read_text())["indices"]
    else:
        scores = [quality(read_yolo(layout, f.index), a.seed) for f in frames]
        ids = boundaries(scores, a.stride)
        write_json(
            target, dict(indices=ids, scores=scores, threshold=a.seed, stride=a.stride)
        )
    windows = list(zip(ids, ids[1:]))
    pending = [
        (lo, hi) for lo, hi in windows if not window_path(layout, lo, hi).exists()
    ]
    print("SurgSLOT intervals:", len(windows), "remaining:", len(pending), flush=True)
    if pending:
        predictor = make_predictor(a)
        with ThreadPoolExecutor(
            max_workers=3
        ) as pool, torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):

            def preload(pair):
                lo, hi = pair
                return [pool.submit(load_image, f) for f in frames[lo : hi + 1]]

            futures = preload(pending[0])
            for j, (lo, hi) in enumerate(pending):
                current = futures
                if j + 1 < len(pending):
                    futures = preload(pending[j + 1])
                data = interval(predictor, frames[lo : hi + 1], layout, a.seed, current)
                compact_write(window_path(layout, lo, hi), data)
                if j == 0 or (j + 1) % 10 == 0 or j + 1 == len(pending):
                    print(
                        f"Window {j+1}/{len(pending)} [{lo},{hi}] {len(data['rows'])} predictions, {time.monotonic()-tic:.1f}s, peak {torch.cuda.max_memory_allocated()/2**20:.0f} MiB",
                        flush=True,
                    )
        del predictor
        torch.cuda.empty_cache()
    write_json(
        layout.sam3_refined / "run_report.json",
        dict(
            windows=len(windows),
            new_windows=len(pending),
            image_size=672,
            elapsed_s=time.monotonic() - tic,
            gpu=a.gpu,
            mode="independent forward and reverse SurgSLOT",
            first_prompt_excluded=True,
            mask_logit_threshold=0,
            presence_threshold=0.5,
        ),
    )
