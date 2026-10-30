"""Reference selection, independent memory, abstention and LabelMe handoff."""
import json
from pathlib import Path
import sys
import tempfile
import shutil
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import labelme_video_annotate as video
import visual_case_annotate as app


def polygon(label):
    return {"label": label, "points": [[8, 8], [30, 8], [30, 30], [8, 30]],
            "shape_type": "polygon", "flags": {}}


class VisualCaseTests(unittest.TestCase):
    def test_tracked_priority_diversity_and_rare_class_fallback(self):
        def case(index, tracked=True, area=100, sequence="A"):
            return dict(index=index, tracked=tracked, area=area, sequence=sequence, image=str(index))
        cases = [case(0), case(1), case(80), case(40, False, 10000)]
        selected = app.select_cases(cases, 2)
        self.assertTrue(all(c["tracked"] for c in selected))
        self.assertEqual({c["index"] for c in selected}, {0, 80})
        self.assertEqual(app.select_cases([case(3, False)], 3)[0]["index"], 3)
        self.assertEqual(app.anchor_indices(90, 16), [0, 16, 32, 48, 64, 80, 89])

    def test_feature_match_requires_absolute_similarity_and_foreground_advantage(self):
        import torch
        args = app.parse_args([])
        reference = torch.tensor([[1., 0.], [0., 1.]])
        query = torch.tensor([[1., 0.], [0., 1.], [2**-.5, 2**-.5], [-1., 0.]])
        probability, evidence = app.feature_probability(
            query, reference, torch.tensor([True, False]), args)
        self.assertGreater(float(probability[0]), .99)
        self.assertLess(float(probability[1]), .01)
        self.assertLess(float(probability[2]), .5)  # ambiguous reference match
        self.assertLess(float(probability[3]), .01)
        self.assertEqual(evidence["max_similarity"], 1.)

    def test_feature_transfer_localizes_from_target_features_and_resets_prompts(self):
        import torch
        class Predictor:
            device = torch.device("cpu")
            def __init__(self):
                self.states = []
            def init_state(self, **kwargs):
                state = dict(kwargs)
                self.states.append(state)
                return state
            def clear_all_points_in_video(self, state):
                pass
            def add_new_points_or_box(self, **kwargs):
                logits = torch.full((1, 1, 64, 64), -10.)
                logits[:, :, :, 30:] = 10.  # whole decoded region extends past the coarse match
                return 0, [1], None, logits
        model = Predictor()
        transfer = app.FeatureTransfer(model, app.parse_args([]))
        ref = np.zeros((4, 4), np.uint8)
        ref[:2] = 1
        query = np.zeros_like(ref)
        query[:, 2:] = 1
        def encode(path):
            mask = ref if path == "reference" else query
            descriptors = torch.tensor(np.stack([mask, 1-mask], axis=-1).reshape(-1, 2)).float()
            return torch.zeros((1, 3, 4, 4)), {}, descriptors, (4, 4), (64, 64)
        with patch.object(transfer, "encode", side_effect=encode) as encoder:
            for _ in range(2):
                prediction, confidence = transfer.predict({"image": "reference"}, ref, "target")
                self.assertGreater(confidence, .99)
                self.assertFalse(prediction[:, :24].any())
                self.assertGreater(float(prediction[:, 40:].mean()), .9)
                self.assertGreater(float(prediction[:, 30:32].mean()), .9)
            self.assertEqual(encoder.call_count, 2)  # reference and target cached
        self.assertEqual(len(model.states), 2)
        self.assertIsNot(model.states[0], model.states[1])
        self.assertTrue(all(not state["cached_features"] for state in model.states))

    def test_absent_cases_vote_and_single_hallucination_is_rejected(self):
        args = app.parse_args([])
        mask = np.zeros((64, 64), np.float32)
        mask[10:30, 10:30] = 1
        result, _ = app.combine_cases([(mask, 1), (mask, 0), (mask * 0, 1)], args)
        self.assertFalse(result.any())
        result, _ = app.combine_cases([(mask, 1), (mask, 1), (mask * 0, 1)], args)
        self.assertEqual(int(result.sum()), 400)
        result, info = app.combine_cases([(mask, .8)], args)
        self.assertFalse(result.any())
        self.assertEqual(info["confidence_threshold"], .9)
        result, info = app.combine_cases([(np.ones_like(mask), 1)], args)
        self.assertFalse(result.any())
        self.assertEqual(info["status"], "rejected_excessive_area")

    def test_tracked_evidence_and_interior_centers_handle_holes_and_multiple_regions(self):
        mask = np.zeros((64, 64), np.uint8)
        mask[2:35, 2:35] = 1
        mask[8:29, 8:29] = 0
        mask[45:50, 45:50] = 1
        selected = video.tracked_masks({"A": mask, "B": mask}, {"A": {"used": True}, "B": {"used": False}})
        self.assertEqual(set(selected), {"A"})
        centers = video.mask_centers(mask)
        self.assertEqual(len(centers), 2)
        for x, y in centers:
            self.assertEqual(mask[y, x], 1)
        image = np.zeros((64, 64, 3), np.uint8)
        overlay = video.render_filtered(image, selected, {"A": (255, 0, 0)}, 0.4)
        for x, y in centers:
            np.testing.assert_array_equal(overlay[y, x], [255, 255, 255])

    def test_source_hashes_control_tracked_run_selection_and_fallback(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manual, outputs = root / "manual", root / "outputs"
            manual.mkdir()
            outputs.mkdir()
            Image.new("RGB", (64, 64)).save(manual / "001.jpg")
            shutil.copy2(manual / "001.jpg", outputs / "001.jpg")
            doc = {"imagePath": "001.jpg", "imageHeight": 64, "imageWidth": 64,
                   "shapes": [polygon("A"), polygon("rare")]}
            video.write_json(manual / "001.json", doc)
            result = dict(doc, surgslot={"temporal": {"A": {"used": True}}},
                          surgslot_original_shapes=doc["shapes"])
            video.write_json(outputs / "001.json", result)
            report = {"input": str(manual), "source_json_sha256": {"001.json":
                      hashlib.sha256((manual / "001.json").read_bytes()).hexdigest()},
                      "temporally_supported_class_frames": 1}
            video.write_json(outputs / "run_report.json", report)
            bank, info = app.build_case_bank(manual, outputs)
            self.assertTrue(bank["A"][0]["tracked"])
            self.assertEqual(info["manual_fallback_labels"], ["rare"])
            self.assertTrue(app.case_mask(bank["A"][0]).any())
            with self.assertRaisesRegex(ValueError, "No tracked cases"):
                app.build_case_bank(manual, outputs, strict=True)
            # Identical JSON with replaced pixels must not reuse old tracking.
            Image.new("RGB", (64, 64), "white").save(manual / "001.jpg")
            self.assertIsNone(app.tracked_run(manual, outputs))
            shutil.copy2(outputs / "001.jpg", manual / "001.jpg")
            # A copied manual sequence may include older machine additions.
            # Unchanged doctor regions plus identical image bytes can still match.
            shutil.copy2(manual / "001.jpg", outputs / "001.jpg")
            result["imagePath"] = "001.jpg"
            video.write_json(outputs / "001.json", result)
            doc["imagePath"] = "001.jpg"
            automatic = polygon("old_machine")
            automatic["flags"]["automatic"] = True
            doc["shapes"].append(automatic)
            video.write_json(manual / "001.json", doc)
            self.assertEqual(app.tracked_run(manual, outputs), outputs)
            bank, _ = app.build_case_bank(manual, outputs)
            self.assertNotIn("old_machine", bank)
            # An actual doctor geometry edit invalidates the tracked result.
            doc["shapes"][0]["points"][0][0] += 1
            video.write_json(manual / "001.json", doc)
            self.assertIsNone(app.tracked_run(manual, outputs))

    def test_machine_anchors_roundtrip_to_existing_reader_and_missing_classes_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, destination = root / "raw", root / "generated"
            source.mkdir()
            for index in range(4):
                Image.new("RGB", (64, 64)).save(source / f"{index:03d}.jpg")
            ann = {"imageHeight": 64, "imageWidth": 64, "shapes": [polygon("A")]}
            video.write_json(root / "case.json", ann)
            case = {"image": str(source / "000.jpg"), "annotation": str(root / "case.json"),
                    "label": "A", "tracked": False}
            bank = {"A": [case], "absent": [dict(case, label="absent")]}
            ann["shapes"].append(polygon("absent"))
            video.write_json(root / "case.json", ann)
            class Transfer:
                def predict(self, case, mask, frame):
                    return (mask.astype(np.float32), 1 if case["label"] == "A" else 0)
            report = app.generate_sequence(source, destination, bank, Transfer(), app.parse_args(["--anchor-stride", "2"]))
            self.assertEqual(report["unseeded_labels"], ["absent"])
            frames, docs, anchors, _, _ = video.read_sequence(destination, args=video.parse_args([]))
            self.assertEqual(anchors, {"A": [0, 2, 3]})
            self.assertEqual(len(frames), 4)
            self.assertIsNone(docs[1])
            self.assertTrue(docs[0]["shapes"][0]["flags"]["rough"])
            for frame in frames:
                self.assertEqual(frame.read_bytes(), (source / frame.name).read_bytes())
            with self.assertRaises(FileExistsError):
                app.generate_sequence(source, destination, bank, Transfer(), app.parse_args([]))

    def test_filtered_media_and_comparison_only_refined_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame = root / "001.jpg"
            Image.new("RGB", (64, 64)).save(frame)
            args = video.parse_args([])
            args.height = args.width = 64
            doc = {"shapes": [polygon("A")]}
            mask = video.shape_mask(doc["shapes"][0], 64, 64)
            record = {"frame": 0, "shape_index": 0, "label": "A", "accepted": True,
                      "changed_pixels": 0, "trials": [{"clipped_pixels": 0}]}
            np.savez_compressed(root / "refined_00000_00000.npz", mask=mask)
            refined = root / "refined"
            workers = [{"results": [{"refinements": [record]}]}]
            video.export_refinements([frame], [doc], workers, root, refined, args)
            self.assertEqual([p.name for p in refined.iterdir()], ["001_comparison.jpg"])
            output, visual, filtered = [root / n for n in ("out", "visual", "filtered")]
            output.mkdir()
            visual.mkdir()
            video.export_results([frame], [doc], {"A": [0]}, [], root, output, visual,
                                 args, filtered_dir=filtered)
            self.assertEqual({p.suffix for p in filtered.iterdir()}, {".jpg", ".mp4"})
            capture = cv2.VideoCapture(str(filtered / "preview.mp4"))
            ok, _ = capture.read()
            capture.release()
            self.assertTrue(ok)

    def test_filtered_export_excludes_rejected_tracking_and_marks_machine_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames = [root / f"{i:03d}.jpg" for i in range(2)]
            for frame in frames:
                Image.new("RGB", (64, 64)).save(frame)
            a, b = polygon("A"), polygon("B")
            b["points"] = [[40, 40], [60, 40], [60, 60], [40, 60]]
            docs = [{"shapes": [a, b], "flags": {"machine_generated": True}}
                    for _ in frames]
            args = video.parse_args([])
            args.height = args.width = 64
            tasks = []
            for index, shape in enumerate((a, b)):
                task = {"id": index, "label": shape["label"], "anchor": 0, "spans": [],
                        "temporal_spans": [{"reverse": False, "end": 1}]}
                probability = video.shape_mask(shape, 64, 64) * (255 if index == 0 else 0)
                np.savez_compressed(video.prediction_path(root, task, False, 1, "temporal"),
                                    probability=probability)
                tasks.append(task)
            output, visual, filtered = [root / n for n in ("out", "visual", "filtered")]
            output.mkdir()
            visual.mkdir()
            with patch.object(video, "render_filtered", wraps=video.render_filtered) as render:
                video.export_results(frames, docs, {"A": [0, 1], "B": [0, 1]}, tasks,
                                     root, output, visual, args, filtered_dir=filtered)
            self.assertEqual(set(render.call_args_list[0].args[1]), set())
            self.assertEqual(set(render.call_args_list[1].args[1]), {"A"})
            result = json.loads((output / "001.json").read_text())
            self.assertEqual(result["surgslot"]["tracked_labels"], ["A"])
            self.assertFalse(result["surgslot"]["temporal"]["B"]["used"])
            self.assertFalse(result["surgslot"]["human_labels_authoritative"])
            self.assertEqual(result["surgslot"]["source_annotation_kind"], "machine_generated")

    def test_main_nests_original_output_names_under_video_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "sequence"
            source.mkdir()
            Image.new("RGB", (64, 64)).save(source / "001.jpg")
            video.write_json(source / "001.json", {
                "imageWidth": 64, "imageHeight": 64, "shapes": [polygon("A")]})
            checkpoint = root / "model.pt"
            checkpoint.touch()
            with patch.object(video, "launch_workers", return_value=[]):
                video.main(["--input", str(source), "--checkpoint", str(checkpoint),
                            "--output-root", str(root / "outputs"), "--name", "run", "--gpus", "1"])
            parent = root / "outputs" / "sequence"
            self.assertEqual({p.name for p in parent.iterdir()},
                             {"run", "run_visual", "run_refined", "run_filtered"})
            self.assertTrue((parent / "run" / "001.json").is_file())
            self.assertTrue((parent / "run_filtered" / "preview.mp4").is_file())
            self.assertEqual(list((parent / "run_refined").iterdir()), [])

    def test_transfer_resets_independent_reference_memories_and_preserves_target_size(self):
        import torch
        class Predictor:
            def __init__(self):
                self.states = []
            def init_state(self, **kwargs):
                with Image.open(Path(kwargs["video_path"]) / "000001.jpg") as im:
                    width, height = im.size
                state = dict(images=[0, 1], num_frames=2, cached_features={}, width=width, height=height)
                self.states.append(state)
                return state
            def clear_all_points_in_video(self, state):
                pass
            def add_new_mask(self, **kwargs):
                kwargs["inference_state"]["mask"] = kwargs["mask"]
            def propagate_in_video(self, **kwargs):
                state = kwargs["inference_state"]
                self.last_size = tuple(state["mask"].shape)
                for i in (0, 1):
                    yield i, None, None, state["mask"][None, None] * 20 - 10, torch.tensor([10.])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (48, 32)).save(root / "ref.jpg")
            Image.new("RGB", (64, 40)).save(root / "query.jpg")
            model = Predictor()
            transfer = app.CaseTransfer(model, root / "pair")
            for _ in range(2):
                prob, presence = transfer.predict({"image": str(root / "ref.jpg")},
                                                  np.ones((32, 48), np.uint8), root / "query.jpg")
                self.assertEqual(prob.shape, (40, 64))
                self.assertGreater(presence, .9)
            self.assertIsNot(model.states[0], model.states[1])
            self.assertEqual(model.last_size, (40, 64))


if __name__ == "__main__":
    unittest.main()
