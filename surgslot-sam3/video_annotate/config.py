from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


SAM3_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = SAM3_ROOT.parent


@dataclass(frozen=True)
class RunConfig:
    images: Path
    manual: Path | None
    yolo_root: Path
    output_root: Path
    case_name: str
    version: int
    checkpoint: Path
    instrument_label: str
    yolo_variant: str
    yolo_device: str
    yolo_confidence: float
    yolo_seed_confidence: float
    yolo_supplement_confidence: float
    gpus: tuple[int, ...]
    fps: float
    image_size: int
    keep_work: bool
    skip_sam3: bool
    correction_mode: str = "conservative"

    @property
    def version_root(self) -> Path:
        return self.output_root / self.case_name / f"version_{self.version}"


def _bounded_probability(
    parser: argparse.ArgumentParser, name: str, value: float
) -> None:
    if not 0.0 <= value <= 1.0:
        parser.error(f"{name} must be in [0, 1]")


def parse_args(argv: list[str] | None = None) -> RunConfig:
    parser = argparse.ArgumentParser(
        description="Doctor-first YOLO + SurgSLOT-SAM3 video annotation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--images", type=Path, required=True, help="Image sequence")
    parser.add_argument(
        "--manual",
        type=Path,
        help="Optional LabelMe JSON directory; may be the same as --images",
    )
    parser.add_argument(
        "--yolo-root",
        type=Path,
        required=True,
        help="Private YOLO package containing weights/loader.pyc",
    )
    parser.add_argument("--output-root", type=Path, default=REPOSITORY_ROOT / "outputs")
    parser.add_argument(
        "--case", help="Output case name; defaults to image folder name"
    )
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=SAM3_ROOT / "checkpoints/surgslot-sam3_iSurg.pt",
    )
    parser.add_argument(
        "--instrument-label",
        default="retractor",
        help="Doctor label for YOLO Instrument, or 'ignore'",
    )
    parser.add_argument("--yolo-variant", choices=("n", "s", "m", "l"), default="l")
    parser.add_argument("--yolo-device", default="cuda")
    parser.add_argument("--yolo-confidence", type=float, default=0.25)
    parser.add_argument("--yolo-seed-confidence", type=float, default=0.50)
    parser.add_argument("--yolo-supplement-confidence", type=float, default=0.70)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--image-size", type=int, default=672)
    parser.add_argument("--keep-work", action="store_true")
    parser.add_argument(
        "--correction-mode",
        choices=("conservative", "auto"),
        default="conservative",
        help="Opt in to suspect seed isolation and verified frame-local corrections",
    )
    parser.add_argument(
        "--skip-sam3",
        action="store_true",
        help="YOLO/merge smoke test only; writes merged LabelMe candidates",
    )
    args = parser.parse_args(argv)

    images = args.images.resolve()
    manual = args.manual.resolve() if args.manual else None
    yolo_root = args.yolo_root.resolve()
    checkpoint = args.checkpoint.resolve()
    if not images.is_dir():
        parser.error(f"--images is not a directory: {images}")
    if manual is not None and not manual.is_dir():
        parser.error(f"--manual is not a directory: {manual}")
    if not (yolo_root / "weights" / "loader.pyc").is_file():
        parser.error(f"YOLO loader not found: {yolo_root / 'weights/loader.pyc'}")
    if not args.skip_sam3 and not checkpoint.is_file():
        parser.error(f"SAM3 checkpoint not found: {checkpoint}")
    if args.version < 1:
        parser.error("--version must be positive")
    case_name = args.case or images.name
    if Path(case_name).name != case_name or case_name in (".", ".."):
        parser.error("--case must be a single folder name")
    for name in (
        "yolo_confidence",
        "yolo_seed_confidence",
        "yolo_supplement_confidence",
    ):
        _bounded_probability(parser, f"--{name.replace('_', '-')}", getattr(args, name))
    if args.yolo_seed_confidence < args.yolo_confidence:
        parser.error("--yolo-seed-confidence must be >= --yolo-confidence")
    if args.yolo_supplement_confidence < args.yolo_seed_confidence:
        parser.error("--yolo-supplement-confidence must be >= --yolo-seed-confidence")
    try:
        gpus = tuple(int(value) for value in args.gpus.split(","))
    except ValueError:
        parser.error("--gpus must be comma-separated integers")
    if not gpus or len(set(gpus)) != len(gpus) or min(gpus) < 0:
        parser.error("--gpus requires unique nonnegative CUDA indices")
    if args.fps <= 0 or args.image_size < 112 or args.image_size % 14:
        parser.error("fps must be positive; image-size >=112 and divisible by 14")

    return RunConfig(
        images=images,
        manual=manual,
        yolo_root=yolo_root,
        output_root=args.output_root.resolve(),
        case_name=case_name,
        version=args.version,
        checkpoint=checkpoint,
        instrument_label=args.instrument_label,
        yolo_variant=args.yolo_variant,
        yolo_device=args.yolo_device,
        yolo_confidence=args.yolo_confidence,
        yolo_seed_confidence=args.yolo_seed_confidence,
        yolo_supplement_confidence=args.yolo_supplement_confidence,
        gpus=gpus,
        fps=args.fps,
        image_size=args.image_size,
        keep_work=args.keep_work,
        skip_sam3=args.skip_sam3,
        correction_mode=args.correction_mode,
    )
