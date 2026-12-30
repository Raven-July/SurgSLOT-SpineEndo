"""CPU contract tests for the refactored video annotation pipeline."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image


SAM3_ROOT = Path(__file__).resolve().parents[1]
if str(SAM3_ROOT) not in sys.path:
    sys.path.insert(0, str(SAM3_ROOT))

from video_annotate.config import RunConfig
from video_annotate.evidence import merge_evidence
from video_annotate.io_utils import OutputLayout
from video_annotate.labels import LabelMapper
from video_annotate.sam3_stage import run_sam3_stage
from video_annotate.types import FrameInfo, YoloFrameResult, YoloInstance
from video_annotate.yolo_inference import _extract_result


def instance(
    index: int,
    source: str,
    mapped: str | None,
    confidence: float,
    status: str = "mapped",
) -> YoloInstance:
    return YoloInstance(
        instance_id=index,
        class_id=index,
        source_label=source,
        confidence=confidence,
        bbox_xyxy=[2, 2, 16, 16],
        polygons=[[[2, 2], [16, 2], [16, 16], [2, 16]]],
        mapped_label=mapped,
        mapping_status=status,
    )


def polygon(label: str) -> dict:
    return {
        "label": label,
        "points": [[20, 20], [40, 20], [40, 40], [20, 40]],
        "group_id": None,
        "shape_type": "polygon",
        "flags": {},
        "description": "doctor",
    }


class RefactoredPipelineTests(unittest.TestCase):
    def test_doctor_vocabulary_mapping_policy(self):
        mapper = LabelMapper()
        expected = {
            "Instrument": "retractor",
            "Bone": "bone",
            "LF": "lig flavum",
            "SoftTissue": "soft tissue",
            "Vessel": "blood vessel",
            "Dura": "dura",
            "Fat": "fat",
        }
        for source, target in expected.items():
            self.assertEqual(mapper.map(source).mapped_label, target)
        for source in ("BF", "Care"):
            decision = mapper.map(source)
            self.assertIsNone(decision.mapped_label)
            self.assertEqual(decision.status, "ignored")
        self.assertEqual(LabelMapper("disc").map("Instrument").mapped_label, "disc")
        self.assertIsNone(LabelMapper("ignore").map("Instrument").mapped_label)
        with self.assertRaises(ValueError):
            LabelMapper("new accidental class")

    def test_confidence_and_doctor_presence_control_yolo_supplements(self):
        frame = FrameInfo(0, Path("frame.jpg"), 64, 64)
        manual = {
            "version": "7.5.0",
            "flags": {},
            "shapes": [polygon("bone")],
            "imageWidth": 64,
            "imageHeight": 64,
        }
        yolo = YoloFrameResult(
            0,
            "frame.jpg",
            64,
            64,
            [
                instance(0, "Bone", "bone", 0.65),
                instance(1, "Dura", "dura", 0.55),
                instance(2, "Instrument", "retractor", 0.80),
                instance(3, "BF", None, 0.99, "ignored"),
            ],
        )
        documents, report = merge_evidence(
            [frame], [manual], [yolo], seed_confidence=0.5, supplement_confidence=0.7
        )
        labels = [shape["label"] for shape in documents[0]["shapes"]]
        self.assertEqual(labels, ["bone", "dura", "retractor"])
        self.assertEqual(report["manual_shapes"], 1)
        self.assertEqual(report["yolo_instances_accepted"], 2)
        self.assertEqual(report["yolo_low_confidence"], 1)
        self.assertEqual(report["yolo_ignored_mapping"], 1)
        audit = documents[0]["surgslot_input_evidence"]["yolo"]
        self.assertEqual(audit[0]["status"], "low_confidence")
        self.assertEqual(audit[1]["status"], "accepted")

    def test_ultralytics_result_keeps_ignored_instances_for_audit(self):
        import torch

        class Boxes:
            cls = torch.tensor([0, 7])
            conf = torch.tensor([0.8, 0.9])
            xyxy = torch.tensor([[1, 1, 6, 6], [8, 8, 14, 14]])

            def __len__(self):
                return 2

        class Masks:
            data = torch.zeros((2, 16, 16))

        Masks.data[0, 1:7, 1:7] = 1
        Masks.data[1, 8:15, 8:15] = 1
        result = type("Result", (), {"boxes": Boxes(), "masks": Masks()})()
        frame = FrameInfo(0, Path("frame.jpg"), 16, 16)
        output = _extract_result(
            result, frame, LabelMapper(), {0: "Instrument", 7: "BF"}
        )
        self.assertEqual(output.instances[0].mapped_label, "retractor")
        self.assertGreater(len(output.instances[0].polygons), 0)
        self.assertIsNone(output.instances[1].mapped_label)
        self.assertEqual(output.instances[1].mapping_status, "ignored")

    def test_skip_sam3_writes_relative_image_path_without_copy(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_dir = root / "images"
            image_dir.mkdir()
            image_path = image_dir / "frame.jpg"
            Image.new("RGB", (64, 64), (40, 50, 60)).save(image_path)
            frame = FrameInfo(0, image_path.resolve(), 64, 64)
            layout = OutputLayout.create(root / "outputs" / "case" / "version_1")
            config = RunConfig(
                images=image_dir,
                manual=image_dir,
                yolo_root=root / "private_yolo",
                output_root=root / "outputs",
                case_name="case",
                version=1,
                checkpoint=root / "model.pt",
                instrument_label="retractor",
                yolo_variant="l",
                yolo_device="cpu",
                yolo_confidence=0.25,
                yolo_seed_confidence=0.5,
                yolo_supplement_confidence=0.7,
                gpus=(0, 1),
                fps=10,
                image_size=672,
                keep_work=False,
                skip_sam3=True,
            )
            document = {
                "version": "7.5.0",
                "flags": {},
                "shapes": [polygon("bone")],
                "imageWidth": 64,
                "imageHeight": 64,
            }
            summary = run_sam3_stage(config, [frame], [document], layout)
            self.assertFalse(summary["sam3_executed"])
            json_path = layout.sam3_json / "frame.json"
            import json

            actual = json.loads(json_path.read_text())
            self.assertEqual(
                (json_path.parent / actual["imagePath"]).resolve(), image_path.resolve()
            )
            self.assertFalse((layout.sam3_json / image_path.name).exists())
            with self.assertRaises(FileExistsError):
                OutputLayout.create(layout.root)


if __name__ == "__main__":
    unittest.main()
