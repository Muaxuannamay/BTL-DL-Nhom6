from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from PIL import Image

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def load_class_map(csv_path: Path) -> dict[int, dict[str, str]]:
    class_map: dict[int, dict[str, str]] = {}
    if not csv_path.exists():
        return class_map
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cls_id = int(row["ID"].strip())
            class_map[cls_id] = {
                "en": row.get("classes-en", "").strip(),
                "vn": row.get("classes-vn", "").strip(),
            }
    return class_map


def yolo_to_pixel_box(
    xc: float,
    yc: float,
    w: float,
    h: float,
    img_w: int,
    img_h: int,
    pad_ratio: float = 0.05,
) -> tuple[int, int, int, int]:
    bw = w * img_w
    bh = h * img_h
    pad_w = bw * pad_ratio
    pad_h = bh * pad_ratio

    x1 = max(0, int(round(xc * img_w - bw / 2.0 - pad_w)))
    y1 = max(0, int(round(yc * img_h - bh / 2.0 - pad_h)))
    x2 = min(img_w, int(round(xc * img_w + bw / 2.0 + pad_w)))
    y2 = min(img_h, int(round(yc * img_h + bh / 2.0 + pad_h)))
    return x1, y1, x2, y2


def find_image_for_label(images_dir: Path, stem: str) -> Path | None:
    for ext in IMAGE_EXTS:
        candidate = images_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def process_split(
    dataset_dir: Path,
    output_dir: Path,
    split: str,
    pad_ratio: float,
    min_size: int,
    max_class_id: int,
) -> tuple[list[dict[str, object]], dict[str, int]]:
    images_dir = dataset_dir / split / "images"
    labels_dir = dataset_dir / split / "labels"
    split_out_dir = output_dir / split

    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục {images_dir} hoặc {labels_dir}")

    records: list[dict[str, object]] = []
    stats = Counter(
        {
            "images_total": 0,
            "images_empty": 0,
            "crops_saved": 0,
            "boxes_skipped_small": 0,
            "boxes_skipped_invalid": 0,
        }
    )
    classes_seen: set[int] = set()

    label_files = sorted(labels_dir.glob("*.txt"))
    for label_path in label_files:
        img_path = find_image_for_label(images_dir, label_path.stem)
        if img_path is None:
            continue

        stats["images_total"] += 1
        lines = [
            line.strip()
            for line in label_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not lines:
            stats["images_empty"] += 1
            continue

        with Image.open(img_path) as img:
            img = img.convert("RGB")
            img_w, img_h = img.size

            for obj_idx, line in enumerate(lines):
                parts = line.split()
                if len(parts) != 5:
                    stats["boxes_skipped_invalid"] += 1
                    continue

                try:
                    cls_id = int(parts[0])
                    xc, yc, w, h = map(float, parts[1:])
                except ValueError:
                    stats["boxes_skipped_invalid"] += 1
                    continue

                if not (
                    all(math.isfinite(v) for v in (xc, yc, w, h))
                    and 0 <= cls_id <= max_class_id
                    and 0.0 <= xc <= 1.0
                    and 0.0 <= yc <= 1.0
                    and w > 0
                    and h > 0
                ):
                    stats["boxes_skipped_invalid"] += 1
                    continue

                x1, y1, x2, y2 = yolo_to_pixel_box(
                    xc, yc, w, h, img_w, img_h, pad_ratio=pad_ratio
                )
                crop_w = x2 - x1
                crop_h = y2 - y1
                if crop_w < min_size or crop_h < min_size:
                    stats["boxes_skipped_small"] += 1
                    continue

                cls_dir = split_out_dir / f"{cls_id:02d}"
                cls_dir.mkdir(parents=True, exist_ok=True)

                crop_name = f"{label_path.stem}_obj{obj_idx:02d}.jpg"
                crop_path = cls_dir / crop_name
                img.crop((x1, y1, x2, y2)).save(crop_path, format="JPEG", quality=95)

                rel_path = crop_path.relative_to(output_dir).as_posix()
                records.append(
                    {
                        "split": split,
                        "filepath": rel_path,
                        "class_id": cls_id,
                        "orig_image": img_path.name,
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "width": crop_w,
                        "height": crop_h,
                    }
                )
                stats["crops_saved"] += 1
                classes_seen.add(cls_id)

    stats["num_classes_present"] = len(classes_seen)
    return records, dict(stats)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cắt ảnh biển báo từ dữ liệu YOLO để train CNN phân loại (PyTorch)."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("Traffic-sign-detection-VietNam/data/dataset"),
        help="Thư mục dataset YOLO (chứa train/val/test).",
    )
    parser.add_argument(
        "--class-csv",
        type=Path,
        default=Path("Traffic-sign-detection-VietNam/classid.csv"),
        help="Đường dẫn tới file classid.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Traffic-sign-detection-VietNam/data_cnn"),
        help="Thư mục lưu dữ liệu ảnh crop đầu ra.",
    )
    parser.add_argument(
        "--pad-ratio",
        type=float,
        default=0.05,
        help="Tỷ lệ mở rộng viền quanh bounding box (mặc định 0.05 = 5%%).",
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=10,
        help="Kích thước cạnh tối thiểu (pixel) để giữ lại ảnh crop (mặc định 10).",
    )
    args = parser.parse_args()
    if args.pad_ratio < 0 or args.min_size <= 0:
        raise SystemExit("--pad-ratio phải >= 0 và --min-size phải > 0.")

    class_map = load_class_map(args.class_csv)
    max_class_id = max(class_map.keys()) if class_map else 81

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if class_map:
        (args.output_dir / "classes.json").write_text(
            json.dumps(class_map, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    all_records: list[dict[str, object]] = []
    print(f"Đọc dữ liệu YOLO từ : {args.dataset_dir.resolve()}")
    print(f"Xuất dữ liệu CNN tới: {args.output_dir.resolve()}")
    print(f"Padding: {args.pad_ratio * 100:.1f}% | Min size: {args.min_size}px\n")

    for split in ("train", "val", "test"):
        records, stats = process_split(
            dataset_dir=args.dataset_dir,
            output_dir=args.output_dir,
            split=split,
            pad_ratio=args.pad_ratio,
            min_size=args.min_size,
            max_class_id=max_class_id,
        )
        all_records.extend(records)
        print(
            f"[{split:5s}] Ảnh gốc: {stats['images_total']:4d} "
            f"(trống: {stats['images_empty']:2d}) | "
            f"Crop lưu: {stats['crops_saved']:5d} | "
            f"Bỏ quá nhỏ: {stats['boxes_skipped_small']:3d} | "
            f"Số lớp có mặt: {stats['num_classes_present']}/{max_class_id + 1}"
        )

    metadata_path = args.output_dir / "metadata.csv"
    fieldnames = [
        "split",
        "filepath",
        "class_id",
        "orig_image",
        "x1",
        "y1",
        "x2",
        "y2",
        "width",
        "height",
    ]
    with open(metadata_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_records)

    print(f"\nHoàn tất! Đã lưu {len(all_records)} mẫu vào {metadata_path}")


if __name__ == "__main__":
    main()
