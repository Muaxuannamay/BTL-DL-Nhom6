"""Unit tests cho các bản sửa lỗi bảo mật, logic và validation của pipeline YOLO / Faster R-CNN / CNN."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "faster_rcnn"))
sys.path.insert(0, str(ROOT / "yolo" / "scripts"))

import cnn_dataset  # noqa: E402
import dataset as frcnn_dataset  # noqa: E402
import prepare_data as yolo_prepare  # noqa: E402
import prepare_zalo_data  # noqa: E402


class PipelineAuditTests(unittest.TestCase):
    def test_safe_extract_zip_blocks_zip_slip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            evil_zip = tmp_path / "evil.zip"
            with zipfile.ZipFile(evil_zip, "w") as zf:
                zf.writestr("../escape.txt", "pwned")
            with zipfile.ZipFile(evil_zip) as zf:
                with self.assertRaises(ValueError):
                    yolo_prepare.safe_extract_zip(zf, tmp_path / "out")

            good_zip = tmp_path / "good.zip"
            with zipfile.ZipFile(good_zip, "w") as zf:
                zf.writestr("train/images/a.txt", "ok")
            with zipfile.ZipFile(good_zip) as zf:
                yolo_prepare.safe_extract_zip(zf, tmp_path / "good_out")
            self.assertTrue((tmp_path / "good_out" / "train" / "images" / "a.txt").is_file())

    def test_frcnn_dataset_valid_fallback_filters_and_load_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds_root = Path(tmp)
            img_dir = ds_root / "valid" / "images"
            lbl_dir = ds_root / "valid" / "labels"
            img_dir.mkdir(parents=True)
            lbl_dir.mkdir(parents=True)

            Image.new("RGB", (100, 100), color=(10, 20, 30)).save(img_dir / "0001.jpg")
            (lbl_dir / "0001.txt").write_text(
                "\n".join(
                    [
                        "0 0.5 0.5 0.2 0.2",      # hợp lệ -> label 1
                        "5 0.5 0.5 0.001 0.001",  # < 1px -> bị lọc
                        "bad line here x y",      # lỗi định dạng -> bỏ qua không crash
                        "2 nan 0.5 0.2 0.2",      # NaN -> bỏ qua
                        "999 0.5 0.5 0.2 0.2",    # ngoài num_classes -> bỏ qua
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            Image.new("RGB", (100, 100)).save(img_dir / "0002.jpg")
            (lbl_dir / "0002.txt").write_text("", encoding="utf-8")

            ds = frcnn_dataset.TrafficSignDataset(ds_root, split="val", num_classes=82)
            self.assertEqual(len(ds), 2)

            img_t, tgt = ds[0]
            tgt_fast = ds.load_target(0)
            self.assertEqual(tuple(img_t.shape), (3, 100, 100))
            self.assertEqual(tgt["labels"].tolist(), [1])
            self.assertTrue(torch.equal(tgt["boxes"], tgt_fast["boxes"]))
            self.assertTrue(torch.equal(tgt["labels"], tgt_fast["labels"]))

            _, empty_tgt = ds[1]
            self.assertEqual(tuple(empty_tgt["boxes"].shape), (0, 4))
            self.assertEqual(tuple(empty_tgt["labels"].shape), (0,))

    def test_checkpoint_weights_only_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "best.pt"
            payload = {
                "model": {"w": torch.ones(2, 2)},
                "num_classes": 181,
                "small_anchors": True,
                "metrics": {"mAP50": 0.75, "mAP50_95": 0.52},
            }
            torch.save(payload, ckpt_path)
            loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            self.assertEqual(loaded["num_classes"], 181)
            self.assertTrue(loaded["small_anchors"])
            self.assertTrue(torch.equal(loaded["model"]["w"], payload["model"]["w"]))

    def test_yolo_rfs_handles_malformed_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds_root = Path(tmp)
            img_dir = ds_root / "train" / "images"
            lbl_dir = ds_root / "train" / "labels"
            img_dir.mkdir(parents=True)
            lbl_dir.mkdir(parents=True)
            Image.new("RGB", (64, 64)).save(img_dir / "a.jpg")
            (lbl_dir / "a.txt").write_text("0 0.5 0.5 0.2 0.2\nnot_an_int 0.1 0.1 0.1 0.1\n", encoding="utf-8")

            out_txt, count = yolo_prepare.build_balanced_train_list(ds_root)
            self.assertTrue(out_txt.is_file())
            self.assertGreaterEqual(count, 1)

    def test_zalo_remap_idempotent_and_polygon_bbox(self) -> None:
        names = ["A", "W- 207d", "B", "W-207d"]
        new_names, remap = prepare_zalo_data.build_class_remap(names)
        self.assertEqual(new_names, ["A", "W-207d", "B"])
        self.assertEqual(remap[1], remap[3])
        # Chạy lần 2 phải bất biến (idempotent)
        new_names_2, remap_2 = prepare_zalo_data.build_class_remap(new_names)
        self.assertEqual(new_names_2, new_names)
        self.assertTrue(all(k == v for k, v in remap_2.items()))

        xc, yc, w, h = prepare_zalo_data.polygon_to_bbox([-0.1, 0.2, 0.5, 0.2, 0.5, 1.2])
        self.assertAlmostEqual(xc, 0.25)
        self.assertAlmostEqual(yc, 0.6)
        self.assertAlmostEqual(w, 0.5)
        self.assertAlmostEqual(h, 0.8)

    def test_cnn_dataset_validates_split_and_num_classes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "train").mkdir()
            Image.new("RGB", (32, 32)).save(root / "train" / "s.jpg")
            with open(root / "metadata.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["split", "filepath", "class_id"])
                w.writeheader()
                w.writerow({"split": "train", "filepath": "train/s.jpg", "class_id": 100})

            with self.assertRaises(ValueError):
                cnn_dataset.TrafficSignCNNDataset(root, split="valid")
            with self.assertRaises(ValueError):
                cnn_dataset.TrafficSignCNNDataset(root, split="val")

            ds = cnn_dataset.TrafficSignCNNDataset(root, split="train")
            with self.assertRaises(ValueError):
                cnn_dataset.compute_class_weights(ds, num_classes=82)
            weights = cnn_dataset.compute_class_weights(ds, num_classes=181)
            self.assertEqual(tuple(weights.shape), (181,))
            self.assertGreater(weights[100].item(), 0.0)


if __name__ == "__main__":
    unittest.main()
