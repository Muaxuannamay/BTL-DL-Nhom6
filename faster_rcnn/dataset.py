"""Đọc dataset định dạng YOLO cho Faster R-CNN (nhãn dịch +1 vì 0 là background)."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_dataset_dir(data_dir: Path | None = None) -> Path:
    """Tìm thư mục chứa train/val/test (dùng chung với nhánh YOLO)."""
    repo = Path(__file__).resolve().parent.parent
    candidates = [data_dir] if data_dir else [
        repo / "yolo" / "data" / "dataset",
        repo / "yolo" / "data",
        repo / "Traffic-sign-detection-VietNam" / "data" / "dataset",
    ]
    for p in candidates:
        if p and (p / "train" / "images").is_dir():
            return p.resolve()
    raise FileNotFoundError("Không thấy dataset. Hãy chạy `python yolo/scripts/prepare_data.py` trước.")


def yolo_to_xyxy(xc: float, yc: float, w: float, h: float, img_w: int, img_h: int) -> list[float]:
    """Đổi box YOLO chuẩn hóa (xc, yc, w, h) sang tọa độ pixel [x1, y1, x2, y2]."""
    return [
        max(0.0, (xc - w / 2) * img_w),
        max(0.0, (yc - h / 2) * img_h),
        min(float(img_w), (xc + w / 2) * img_w),
        min(float(img_h), (yc + h / 2) * img_h),
    ]


class TrafficSignDataset(Dataset):
    def __init__(self, dataset_dir: Path, split: str = "train", augment: bool = False, num_classes: int = 82):
        if num_classes <= 0:
            raise ValueError(f"num_classes phải > 0, nhận được {num_classes}")
        # Hỗ trợ cả quy ước thư mục `val/` (bộ gốc) lẫn `valid/` (Roboflow/Zalo).
        split_dir = dataset_dir / split
        if split == "val" and not (split_dir / "images").is_dir() and (dataset_dir / "valid" / "images").is_dir():
            split_dir = dataset_dir / "valid"

        self.images_dir = split_dir / "images"
        self.labels_dir = split_dir / "labels"
        if not self.images_dir.is_dir():
            raise FileNotFoundError(f"Không tìm thấy thư mục ảnh: {self.images_dir}")

        self.num_classes = num_classes
        self.image_paths = sorted(
            p for p in self.images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        if not self.image_paths:
            raise ValueError(f"Không có ảnh hợp lệ trong {self.images_dir}")

        # Không dùng RandomHorizontalFlip vì biển báo chỉ hướng (rẽ trái/phải) sẽ bị đổi nghĩa.
        tfms = [T.ColorJitter(0.25, 0.25, 0.2, 0.02)] if augment else []
        self.transform = T.Compose([*tfms, T.ToImage(), T.ToDtype(torch.float32, scale=True)])

    def __len__(self) -> int:
        return len(self.image_paths)

    def _read_target(self, img_path: Path, img_w: int, img_h: int) -> dict[str, torch.Tensor]:
        boxes, labels = [], []
        label_path = self.labels_dir / f"{img_path.stem}.txt"
        if label_path.is_file():
            for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                try:
                    cls_id = int(parts[0])
                    xc, yc, w, h = map(float, parts[1:])
                except ValueError:
                    continue
                if not all(math.isfinite(v) for v in (xc, yc, w, h)):
                    continue
                if 0 <= cls_id < self.num_classes and w > 0 and h > 0:
                    box = yolo_to_xyxy(xc, yc, w, h, img_w, img_h)
                    if box[2] - box[0] >= 1.0 and box[3] - box[1] >= 1.0:
                        boxes.append(box)
                        labels.append(cls_id + 1)  # +1 vì lớp 0 là background

        return {
            "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4)),
            "labels": torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64),
        }

    def load_target(self, idx: int) -> dict[str, torch.Tensor]:
        """Đọc ground-truth mà chỉ đọc kích thước từ header ảnh (tránh decode pixel 2 lần)."""
        img_path = self.image_paths[idx]
        with Image.open(img_path) as img:
            img_w, img_h = img.size
        return self._read_target(img_path, img_w, img_h)

    def __getitem__(self, idx: int):
        img_path = self.image_paths[idx]
        with Image.open(img_path) as img:
            img = img.convert("RGB")
            img_w, img_h = img.size
            img_tensor = self.transform(img)
        return img_tensor, self._read_target(img_path, img_w, img_h)


def collate_fn(batch):
    return tuple(zip(*batch))
