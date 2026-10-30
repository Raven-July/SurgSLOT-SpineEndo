#!/usr/bin/env python3
"""Generate sparse LabelMe machine anchors from mask-conditioned visual cases.

Matches mask-conditioned SurgSLOT image features to localize target regions,
then decodes each reference's point/box prompts independently with SAM.
No detector weights, text prompts, training or changes to video propagation.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import cv2
import numpy as np
from PIL import Image

import labelme_video_annotate as video


def image_files(directory):
    frames = sorted(
        (p for p in directory.iterdir() if p.suffix.lower() in video.EXTENSIONS),
        key=video.natural_key,
    )
    if not frames or len({p.stem for p in frames}) != len(frames):
        raise ValueError(f"No images or duplicate stems: {directory}")
    return frames


def human_shapes(document):
    """A manual folder can contain earlier automatic additions; exclude those."""
    return [
        s
        for s in document.get("shapes", [])
        if not (s.get("flags") or {}).get("automatic")
    ]


def matching_source(manual, directory, hashes):
    """Accept byte-identical JSON, or unchanged doctor regions AND original image."""
    if not hashes:
        return False
    for name, digest in hashes.items():
        source, result = manual / name, directory / name
        if not source.is_file() or not result.is_file():
            return False
        current, previous = json.loads(source.read_text()), json.loads(
            result.read_text()
        )
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            if (
                human_shapes(current)
                != human_shapes(
                    {"shapes": previous.get("surgslot_original_shapes", [])}
                )
                or not human_shapes(current)
                or any(
                    current.get(k) != previous.get(k)
                    for k in ("imageWidth", "imageHeight")
                )
            ):
                return False
        # Unchanged JSON does not prove that the images were left unchanged.
        source_image = manual / current.get("imagePath", "")
        previous_image = directory / previous.get("imagePath", "")
        if (
            not source_image.is_file()
            or not previous_image.is_file()
            or hashlib.sha256(source_image.read_bytes()).digest()
            != hashlib.sha256(previous_image.read_bytes()).digest()
        ):
            return False
    return True


def tracked_run(manual, outputs_root, explicit=None):
    """Reuse a tracked run only when its doctor regions still match this source."""
    if explicit:
        directories = [Path(explicit)]
    else:
        directories = [p.parent for p in outputs_root.rglob("run_report.json")]
    matches = []
    for directory in directories:
        report_path = directory / "run_report.json"
        if not report_path.is_file():
            continue
        report = json.loads(report_path.read_text())
        if Path(report.get("input", "")).name != manual.name:
            continue
        hashes = report.get("source_json_sha256", {})
        if not matching_source(manual, directory, hashes):
            continue
        score = report.get("temporally_supported_class_frames", 0)
        if score:
            matches.append((score, report_path.stat().st_mtime_ns, str(directory)))
    if explicit and not matches:
        raise ValueError(
            f"No compatible tracked run with matching doctor regions/images: {explicit}"
        )
    return Path(max(matches)[2]) if matches else None


def select_cases(candidates, count):
    """Tracked first; prefer distinct source videos and temporally separated views."""
    pool = [c for c in candidates if c["tracked"]] or candidates
    selected = [max(pool, key=lambda c: (c["area"], str(c["image"])))]
    remaining = [c for c in pool if c is not selected[0]]
    while remaining and len(selected) < count:

        def rank(case):
            same = [c for c in selected if c["sequence"] == case["sequence"]]
            separation = (
                min(abs(case["index"] - c["index"]) for c in same) if same else 10**9
            )
            return separation, case["area"], str(case["image"])

        choice = max(remaining, key=rank)
        selected.append(choice)
        remaining.remove(choice)
    return selected


def build_case_bank(manual_root, outputs_root, count=3, explicit=None, strict=False):
    sources = (
        [manual_root]
        if any(manual_root.glob("*.json"))
        else sorted(
            (p for p in manual_root.iterdir() if p.is_dir()), key=video.natural_key
        )
    )
    if explicit and len(sources) != 1:
        raise ValueError("--reference-results requires one --manual sequence directory")
    candidates, runs = {}, {}
    filter_args = video.parse_args([])
    for source in sources:
        frames = image_files(source)
        run = tracked_run(source, outputs_root, explicit)
        runs[source.name] = str(run) if run else None
        for index, frame in enumerate(frames):
            ann = frame.with_suffix(".json")
            if not ann.is_file():
                continue
            doc = json.loads(ann.read_text())
            with Image.open(frame) as image:
                width, height = image.size
            if (doc.get("imageHeight"), doc.get("imageWidth")) != (height, width):
                raise ValueError(f"Image/JSON size mismatch: {ann}")
            doctor = {"shapes": human_shapes(doc)}
            video.filter_source_shapes(doctor, height, width, filter_args)
            manual_masks = video.class_masks(
                [s for _, s in video.valid_source_shapes(doctor)], height, width
            )
            result_path = run / ann.name if run else None
            result = (
                json.loads(result_path.read_text())
                if result_path and result_path.is_file()
                else {}
            )
            evidence = result.get("surgslot", {}).get("temporal", {})
            tracked = video.class_masks(result.get("shapes", []), height, width)
            for label, original in manual_masks.items():
                if not original.any():
                    continue
                # Exclude tracked components without any manual support on this frame.
                mask = np.zeros_like(original)
                if evidence.get(label, {}).get("used"):
                    for component in video.components(tracked.get(label, mask)):
                        if (component & original).any():
                            mask |= component
                is_tracked = bool(mask.any())
                candidates.setdefault(label, []).append(
                    {
                        "label": label,
                        "sequence": source.name,
                        "index": index,
                        "image": str(frame.resolve()),
                        "image_sha256": hashlib.sha256(frame.read_bytes()).hexdigest(),
                        "annotation": str(
                            (result_path if is_tracked else ann).resolve()
                        ),
                        "manual_annotation": str(ann.resolve()),
                        "annotation_sha256": hashlib.sha256(
                            (result_path if is_tracked else ann).read_bytes()
                        ).hexdigest(),
                        "tracked": is_tracked,
                        "area": int(mask.sum() if is_tracked else original.sum()),
                        "source_json_sha256": hashlib.sha256(
                            ann.read_bytes()
                        ).hexdigest(),
                    }
                )
    if not candidates:
        raise ValueError("No valid annotated visual cases")
    bank = {
        label: select_cases(cases, count) for label, cases in sorted(candidates.items())
    }
    fallback = [label for label, cases in bank.items() if not cases[0]["tracked"]]
    if strict and fallback:
        raise ValueError(
            f"No tracked cases for classes: {fallback}; run manual propagation first"
        )
    return bank, {"tracked_runs": runs, "manual_fallback_labels": fallback}


def case_mask(case):
    if (
        case.get("image_sha256")
        and hashlib.sha256(Path(case["image"]).read_bytes()).hexdigest()
        != case["image_sha256"]
    ):
        raise ValueError(f"Visual case image changed during run: {case['image']}")
    with Image.open(case["image"]) as image:
        width, height = image.size
    path = Path(case["annotation"])
    if (
        case.get("annotation_sha256")
        and hashlib.sha256(path.read_bytes()).hexdigest() != case["annotation_sha256"]
    ):
        raise ValueError(f"Visual case changed during run: {path}")
    doc = json.loads(path.read_text())
    args = video.parse_args([])
    regions = {
        "shapes": doc.get("shapes", []) if case["tracked"] else human_shapes(doc)
    }
    video.filter_source_shapes(regions, height, width, args)
    mask = video.class_masks(
        [s for _, s in video.valid_source_shapes(regions)], height, width
    )[case["label"]]
    if case["tracked"]:
        manual_path = Path(case["manual_annotation"])
        if (
            case.get("source_json_sha256")
            and hashlib.sha256(manual_path.read_bytes()).hexdigest()
            != case["source_json_sha256"]
        ):
            raise ValueError(f"Manual visual case changed during run: {manual_path}")
        original = json.loads(manual_path.read_text())
        doctor = {"shapes": human_shapes(original)}
        video.filter_source_shapes(doctor, height, width, args)
        source = video.class_masks(
            [s for _, s in video.valid_source_shapes(doctor)], height, width
        )
        supported = np.zeros_like(mask)
        for component in video.components(mask):
            if (component & source.get(case["label"], supported)).any():
                supported |= component
        mask = supported
    if not mask.any():
        raise ValueError(f"Visual case became empty: {case}")
    return mask


def anchor_indices(length, stride):
    return sorted(set(range(0, length, stride)) | {length - 1})


class CaseTransfer:
    """Fresh two-frame memory for every case; no target masks are fed back."""

    def __init__(self, predictor, directory):
        self.predictor, self.directory = predictor, Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def predict(self, case, mask, target):
        with Image.open(target) as image:
            size = image.size
            image.convert("RGB").save(self.directory / "000001.jpg", quality=95)
        with Image.open(case["image"]) as image:
            image.convert("RGB").resize(size, Image.Resampling.BILINEAR).save(
                self.directory / "000000.jpg", quality=95
            )
        seed = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
        state = self.predictor.init_state(
            video_path=str(self.directory),
            offload_video_to_cpu=True,
            offload_state_to_cpu=True,
            async_loading_frames=False,
        )
        try:
            for index, logits, presence in video.propagate_region(
                self.predictor, state, seed, 0, 1, False
            ):
                if index == 1:
                    return (
                        logits[0, 0].sigmoid().float().cpu().numpy(),
                        float(presence.sigmoid().max().item()),
                    )
            raise RuntimeError("Reference transfer did not return the query frame")
        finally:
            self.predictor.clear_all_points_in_video(state)
            state["cached_features"].clear()


def feature_probability(query, reference, foreground, args):
    """Mask-conditioned cosine matching, contrasted against this reference's exterior.

    All descriptors are L2 normalized. No target geometry or target labels enter
    the match; a high absolute similarity AND a foreground advantage are needed.
    """
    import torch

    positive = reference[foreground]
    negative = reference[~foreground]
    if not len(positive) or not len(negative):
        raise ValueError("Reference features need both mask interior and exterior")
    # Bound matching memory for large custom image-size settings.
    positive = positive[:: max(1, (len(positive) + 511) // 512)]
    negative = negative[:: max(1, (len(negative) + 1023) // 1024)]
    pos = (query @ positive.T).float().max(dim=1).values
    neg = (query @ negative.T).float().max(dim=1).values
    probability = torch.sigmoid(
        (pos - args.similarity_threshold) / args.match_temperature
    )
    probability *= torch.sigmoid(
        (pos - neg - args.match_margin) / args.match_temperature
    )
    return probability, {
        "max_similarity": float(pos.max()),
        "max_foreground_margin": float((pos - neg).max()),
    }


class FeatureTransfer:
    """Reference-mask feature localization followed by independent SAM decoding.

    Reuses only image features between cases, never prompts or target masks.
    The existing video propagator is not used or changed by this method.
    """

    def __init__(self, predictor, args):
        self.predictor, self.args = predictor, args
        self.references = {}
        self.target_path, self.target = None, None
        self.last_match = {}

    def encode(self, path):
        import torch.nn.functional as F
        from sam3.model.io_utils import load_image_as_single_frame_video

        images, height, width = load_image_as_single_frame_video(
            str(path), self.args.image_size, offload_video_to_cpu=False
        )
        backbone = self.predictor.forward_image(images.float())
        maps = backbone.get("tracker_backbone_out", backbone)["backbone_fpn"][-1][0]
        descriptors = F.normalize(maps.flatten(1).T.float(), dim=-1)
        return images, backbone, descriptors, maps.shape[-2:], (height, width)

    def predict(self, case, mask, target):
        import torch
        import torch.nn.functional as F

        key = case["image"]
        if key not in self.references:
            _, _, descriptors, grid_size, _ = self.encode(key)
            self.references[key] = descriptors.cpu(), grid_size
        reference, ref_size = self.references[key]
        weights = F.adaptive_avg_pool2d(
            torch.as_tensor(mask, device=self.predictor.device, dtype=torch.float32)[
                None, None
            ],
            ref_size,
        ).flatten()
        if not weights.max() > 0:
            raise ValueError(f"Empty visual reference mask: {key}")
        foreground = weights >= max(0.05, float(weights.max()) * 0.3)
        if self.target_path != str(target):
            self.target = None  # Release previous GPU image features before encoding.
            self.target = self.encode(target)
            self.target_path = str(target)
        image, backbone, query, size, (height, width) = self.target
        probability, self.last_match = feature_probability(
            query, reference.to(query.device), foreground, self.args
        )
        coarse = probability.reshape(*size).float().cpu().numpy()
        confidence = float(coarse.max())
        self.last_match["confidence_kind"] = "visual_similarity_heuristic"
        result = np.zeros((height, width), np.float32)
        if confidence < self.args.presence_threshold:
            return result, confidence
        regions = sorted(
            video.components((coarse >= self.args.mask_threshold).astype(np.uint8)),
            key=lambda r: float((coarse * r).sum()),
            reverse=True,
        )
        # Validate whole SAM components against visual support. Pixelwise cropping
        # by the low-resolution match would turn coherent tissue into patchy islands.
        support = (
            cv2.resize(coarse, (width, height), interpolation=cv2.INTER_LINEAR) >= 0.35
        )
        state = self.predictor.init_state(
            video_height=height,
            video_width=width,
            num_frames=1,
            cached_features={0: (image, backbone)},
            offload_state_to_cpu=True,
        )
        try:
            for region in regions[: self.args.max_match_regions]:
                points, labels = video.refinement_points(
                    region, 0, num_points=3, dilate=0
                )
                # Match cells represent their centers in the target image.
                points[2:] += np.array([0.5 / size[1], 0.5 / size[0]], np.float32)
                self.predictor.clear_all_points_in_video(state)
                _, _, _, logits = self.predictor.add_new_points_or_box(
                    inference_state=state,
                    frame_idx=0,
                    obj_id=1,
                    points=points,
                    labels=labels,
                    clear_old_points=True,
                )
                decoded = logits[0, 0].sigmoid().float().cpu().numpy()
                seed = cv2.resize(
                    region, (width, height), interpolation=cv2.INTER_NEAREST
                )
                for component in video.components(
                    (decoded >= self.args.mask_threshold).astype(np.uint8)
                ):
                    coverage = float(
                        np.count_nonzero(component & support) / component.sum()
                    )
                    if (
                        component & seed
                    ).any() and coverage >= self.args.min_feature_support:
                        result = np.maximum(result, decoded * component)
            return result, confidence
        finally:
            self.predictor.clear_all_points_in_video(state)
            state["cached_features"].clear()


def combine_cases(predictions, args):
    """Absent references cast empty votes; a single strong hallucination cannot win."""
    presence_threshold = (
        max(args.presence_threshold, args.single_case_presence)
        if len(predictions) == 1
        else args.presence_threshold
    )
    votes = np.stack(
        [
            (
                (prob >= args.mask_threshold)
                if presence >= presence_threshold
                else np.zeros(prob.shape, bool)
            )
            for prob, presence in predictions
        ]
    )
    required = len(predictions) // 2 + 1
    mask = (votes.sum(axis=0) >= required).astype(np.uint8)
    cleaned = np.zeros_like(mask)
    for component in video.components(mask):
        if component.sum() >= args.min_component_area:
            cleaned |= component
    if cleaned.mean() > args.max_area_fraction:
        cleaned.fill(0)
        status = "rejected_excessive_area"
    else:
        status = "accepted" if cleaned.any() else "empty_or_no_consensus"
    return cleaned, {
        "status": status,
        "required_votes": required,
        "confidence_threshold": presence_threshold,
        "presence": [p for _, p in predictions],
        "area": int(cleaned.sum()),
    }


def generate_sequence(source, destination, bank, transfer, args):
    frames = image_files(source)
    sizes = set()
    for frame in frames:
        with Image.open(frame) as image:
            sizes.add(image.size)
    if len(sizes) != 1:
        raise ValueError(f"All frames must have equal dimensions: {source}")
    if any(frame.with_suffix(".json").exists() for frame in frames):
        raise ValueError(
            f"Raw input must contain images only, found frame JSON: {source}"
        )
    if destination.exists():
        raise FileExistsError(f"Generated output already exists: {destination}")
    if (
        destination == source
        or source in destination.parents
        or destination in source.parents
    ):
        raise ValueError("Raw and generated directories must be separate")
    destination.mkdir(parents=True)
    started, records, found = time.monotonic(), [], set()
    try:
        for frame in frames:
            shutil.copy2(frame, destination / frame.name)
        masks = {
            label: [case_mask(case) for case in cases] for label, cases in bank.items()
        }
        width, height = next(iter(sizes))
        for index in anchor_indices(len(frames), args.anchor_stride):
            frame, shapes, evidence = frames[index], [], {}
            for label, cases in bank.items():
                predictions, matches = [], []
                for case, mask in zip(cases, masks[label]):
                    predictions.append(transfer.predict(case, mask, frame))
                    matches.append(dict(getattr(transfer, "last_match", {})))
                mask, info = combine_cases(predictions, args)
                info["case_matches"] = matches
                polygons, holes = video.mask_shapes(
                    mask,
                    label,
                    args.min_area,
                    args.polygon_epsilon,
                    {
                        "automatic": True,
                        "generated": True,
                        "rough": True,
                        "needs_review": True,
                    },
                    "Machine visual-case anchor; review required",
                )
                if polygons:
                    found.add(label)
                for polygon in polygons:
                    polygon["visual_case_ids"] = [
                        f"{label}:{i}" for i in range(len(cases))
                    ]
                shapes.extend(polygons)
                evidence[label] = {**info, "polygons": len(polygons), "holes": holes}
            # No empty JSON: absence is not a negative/background annotation.
            if shapes:
                video.write_json(
                    destination / frame.with_suffix(".json").name,
                    {
                        "version": "7.5.0",
                        "flags": {"machine_generated": True},
                        "shapes": shapes,
                        "imagePath": frame.name,
                        "imageData": None,
                        "imageHeight": height,
                        "imageWidth": width,
                        "surgslot_generated": {
                            "method": args.method,
                            "frame_index": index,
                            "classes": evidence,
                            "case_bank": "visual_case_report.json",
                        },
                    },
                )
            records.append(
                {"frame": frame.name, "classes": evidence, "polygons": len(shapes)}
            )
            print(
                f"{source.name} {index + 1}/{len(frames)}: {len(shapes)} polygons",
                flush=True,
            )
        report = {
            "method": args.method,
            "input": str(source),
            "machine_generated": True,
            "case_bank": bank,
            "frames": records,
            "detected_labels": sorted(found),
            "unseeded_labels": sorted(set(bank) - found),
            "parameters": {
                k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
            },
            "elapsed_seconds": round(time.monotonic() - started, 1),
            "limitations": [
                "Visual matching scores are heuristics, not calibrated semantic confidence",
                "Reference coverage does not imply target class presence or recall",
                "Machine anchors require review; absent classes are not negatives",
            ],
        }
        video.write_json(destination / "visual_case_report.json", report)
        if not found:
            raise RuntimeError(
                f"No accepted machine anchors: {destination}; see visual_case_report.json"
            )
        return report
    except BaseException as error:
        video.write_json(destination / "FAILED.json", {"error": str(error)})
        raise


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--round-root", type=Path, default=video.ROOT / "inputs/round_1")
    p.add_argument(
        "--manual", type=Path, help="Manual root or a single manual sequence"
    )
    p.add_argument("--input", type=Path, help="Raw root or a single image sequence")
    p.add_argument("--output-root", type=Path, help="Defaults to round-root/generated")
    p.add_argument("--reference-output-root", type=Path, default=video.ROOT / "outputs")
    p.add_argument(
        "--reference-results", type=Path, help="Exact tracked LabelMe result directory"
    )
    p.add_argument(
        "--method",
        choices=("feature", "memory"),
        default="feature",
        help="Visual feature matching + SAM (default), or experimental two-frame memory transfer",
    )
    p.add_argument("--similarity-threshold", type=float, default=0.55)
    p.add_argument("--match-margin", type=float, default=0.02)
    p.add_argument("--match-temperature", type=float, default=0.05)
    p.add_argument("--max-match-regions", type=int, default=4)
    p.add_argument(
        "--min-feature-support",
        type=float,
        default=0.35,
        help="Minimum visually supported fraction of a whole SAM component",
    )
    p.add_argument(
        "--require-tracked", action="store_true", help="Fail instead of manual fallback"
    )
    p.add_argument("--examples-per-class", type=int, default=3)
    p.add_argument("--anchor-stride", type=int, default=4)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=video.SAM3_ROOT / "checkpoints/surgslot-sam3_iSurg.pt",
    )
    p.add_argument("--image-size", type=int, default=672)
    p.add_argument("--mask-threshold", type=float, default=0.6)
    p.add_argument("--presence-threshold", type=float, default=0.7)
    p.add_argument(
        "--single-case-presence",
        type=float,
        default=0.9,
        help="Stronger confidence floor when a class has only one visual case",
    )
    p.add_argument("--max-area-fraction", type=float, default=0.85)
    p.add_argument("--min-component-area", type=int, default=64)
    p.add_argument("--min-area", type=float, default=8)
    p.add_argument("--polygon-epsilon", type=float, default=1)
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print case bank and targets without loading model or writing files",
    )
    args = p.parse_args(argv)
    if min(args.examples_per_class, args.anchor_stride) < 1 or args.gpu < 0:
        p.error("examples/stride must be positive; gpu must be nonnegative")
    if args.image_size < 112 or args.image_size % 14:
        p.error("image-size must be >=112 and divisible by 14")
    if not all(
        0 < x < 1
        for x in (
            args.mask_threshold,
            args.presence_threshold,
            args.single_case_presence,
            args.max_area_fraction,
        )
    ):
        p.error("thresholds and max-area-fraction must be in (0,1)")
    if (
        not -1 <= args.similarity_threshold <= 1
        or not 0 <= args.match_margin <= 2
        or args.match_temperature <= 0
        or args.max_match_regions < 1
        or not 0 < args.min_feature_support <= 1
    ):
        p.error("Invalid feature similarity, margin, temperature or region count")
    if min(args.min_area, args.min_component_area, args.polygon_epsilon) < 0:
        p.error("area and polygon-epsilon must be nonnegative")
    args.manual = (args.manual or args.round_root / "manual").resolve()
    args.input = (args.input or args.round_root / "raw").resolve()
    args.output_root = (args.output_root or args.round_root / "generated").resolve()
    return args


def main(argv=None):
    args = parse_args(argv)
    bank, metadata = build_case_bank(
        args.manual,
        args.reference_output_root,
        args.examples_per_class,
        args.reference_results,
        args.require_tracked,
    )
    sequences = (
        [args.input]
        if any(p.suffix.lower() in video.EXTENSIONS for p in args.input.iterdir())
        else sorted(
            (p for p in args.input.iterdir() if p.is_dir()), key=video.natural_key
        )
    )
    if not sequences:
        raise ValueError(f"No raw sequences: {args.input}")
    plan = {
        **metadata,
        "case_bank": bank,
        "targets": {
            s.name: {
                "output": str(args.output_root / s.name),
                "anchor_frames_1based": [
                    i + 1
                    for i in anchor_indices(len(image_files(s)), args.anchor_stride)
                ],
            }
            for s in sequences
        },
    }
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    for source in sequences:
        destination = args.output_root / source.name
        if destination.exists():
            raise FileExistsError(destination)
        if (
            destination == source
            or source in destination.parents
            or destination in source.parents
            or args.manual == destination
            or args.manual in destination.parents
            or destination in args.manual.parents
        ):
            raise ValueError(
                "Generated outputs must be separate from raw/manual inputs"
            )
    sys.path.insert(0, str(video.SAM3_ROOT))
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("USE_PERFLIB", "0")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from sam3.model_builder import build_surgslot_sam3_predictor

    torch.set_num_threads(2)
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    torch.cuda.set_device(args.gpu)
    predictor = (
        build_surgslot_sam3_predictor(
            checkpoint_path=str(args.checkpoint),
            image_size=args.image_size,
            use_fa3=False,
            apply_postprocessing=False,
        )
        .cuda()
        .eval()
    )
    predictor.non_overlap_masks_for_output = False
    predictor.non_overlap_masks_for_mem_enc = False
    with tempfile.TemporaryDirectory(prefix="visual_cases_") as work:
        transfer = (
            FeatureTransfer(predictor, args)
            if args.method == "feature"
            else CaseTransfer(predictor, Path(work) / "pair")
        )
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            failures = {}
            for source in sequences:
                try:
                    report = generate_sequence(
                        source, args.output_root / source.name, bank, transfer, args
                    )
                    print(
                        json.dumps(
                            {
                                "sequence": source.name,
                                "detected_labels": report["detected_labels"],
                                "unseeded_labels": report["unseeded_labels"],
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
                except Exception as error:
                    failures[source.name] = str(error)
                    print(
                        json.dumps(
                            {"sequence": source.name, "error": str(error)},
                            ensure_ascii=False,
                        ),
                        file=sys.stderr,
                        flush=True,
                    )
            if failures:
                raise RuntimeError(
                    f"Initial annotation failed for {len(failures)} sequence(s): {failures}"
                )


if __name__ == "__main__":
    main()
