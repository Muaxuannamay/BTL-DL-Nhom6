"""
Làm sạch và chuẩn bị đầu vào cho cả YOLO và CNN (PyTorch) từ bộ dữ liệu
`ZALO CHALLENGE 2025 - UPDATED-2.v1i.yolov11` (tách biệt hoàn toàn với bộ cũ).

Các bước thực hiện:
1. Chuẩn hóa nhãn YOLO (idempotent - chạy lại nhiều lần vẫn an toàn):
   - Chuyển đổi toàn bộ nhãn dạng polygon (>5 cột) về bounding box 5 cột chuẩn YOLO.
   - Gộp lớp trùng do lỗi gõ `W- 207d` (ID 123) vào `W-207d` (ID 144) và đánh lại ID liên tục 0..180 (181 lớp).
   - Chuẩn hóa đường dẫn trong `data.yaml` (`train/images`, `valid/images`, `test/images`) để YOLO đọc trực tiếp.
2. Cắt ảnh biển báo cho CNN (tương thích hoàn toàn với `src/cnn_dataset.py`):
   - Xuất vào `<zalo_dir>/data_cnn/{train,val,test}/{cls_id:03d}/` (đổi tên split `valid` -> `val`).
   - Xuất `classes.json` và `metadata.csv` để nạp trực tiếp bằng `create_dataloaders(..., num_classes=181)`.

Chạy:
    python src/prepare_zalo_data.py
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import re
from collections import Counter
from pathlib import Path

from PIL import Image

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SPLIT_MAP = (("train", "train"), ("valid", "val"), ("test", "test"))
METADATA_FIELDS = (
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
)


def parse_data_yaml_names(yaml_path: Path) -> list[str]:
    """Đọc danh sách `names` từ data.yaml mà không cần cài thêm PyYAML."""
    text = yaml_path.read_text(encoding="utf-8")
    match = re.search(r"^names:\s*(\[.*\])\s*$", text, flags=re.MULTILINE)
    if not match:
        raise ValueError(f"Không đọc được trường `names` trong {yaml_path}")
    return list(ast.literal_eval(match.group(1)))


def write_clean_data_yaml(yaml_path: Path, names: list[str]) -> None:
    """Ghi lại data.yaml sạch, chuẩn đường dẫn cho Ultralytics YOLOv8/v11."""
    content = (
        f"path: {yaml_path.parent.resolve().as_posix()}\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n\n"
        f"nc: {len(names)}\n"
        f"names: {names!r}\n"
    )
    yaml_path.write_text(content, encoding="utf-8")


def polygon_to_bbox(coords: list[float]) -> tuple[float, float, float, float]:
    """Chuyển chuỗi tọa độ polygon [x1, y1, x2, y2, ...] chuẩn hóa về (xc, yc, w, h)."""
    xs = coords[0::2]
    ys = coords[1::2]
    x_min = max(0.0, min(1.0, min(xs)))
    x_max = max(0.0, min(1.0, max(xs)))
    y_min = max(0.0, min(1.0, min(ys)))
    y_max = max(0.0, min(1.0, max(ys)))
    xc = (x_min + x_max) / 2.0
    yc = (y_min + y_max) / 2.0
    w = x_max - x_min
    h = y_max - y_min
    return xc, yc, w, h


def yolo_to_pixel_box(
    xc: float,
    yc: float,
    w: float,
    h: float,
    img_w: int,
    img_h: int,
    pad_ratio: float = 0.05,
) -> tuple[int, int, int, int]:
    """Chuyển tọa độ YOLO [0, 1] sang tọa độ pixel (x1, y1, x2, y2) có đệm viền."""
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


def build_class_remap(names: list[str]) -> tuple[list[str], dict[int, int]]:
    """
    Gộp các tên lớp trùng sau khi chuẩn hóa khoảng trắng quanh dấu gạch nối
    (ví dụ `W- 207d` -> `W-207d`), trả về (new_names, old_id -> new_id).
    """
    canonical_to_new_id: dict[str, int] = {}
    new_names: list[str] = []
    remap: dict[int, int] = {}

    for old_id, raw_name in enumerate(names):
        clean_name = re.sub(r"\s*-\s*", "-", raw_name.strip())
        if clean_name not in canonical_to_new_id:
            canonical_to_new_id[clean_name] = len(new_names)
            new_names.append(clean_name)
        remap[old_id] = canonical_to_new_id[clean_name]

    return new_names, remap


def _clean_label_file(
    label_path: Path,
    remap: dict[int, int],
    num_classes: int,
    need_remap: bool,
    stats: Counter,
) -> list[tuple[int, float, float, float, float]]:
    raw_lines = [
        line.strip()
        for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if line.strip()
    ]
    cleaned_lines: list[str] = []
    parsed_boxes: list[tuple[int, float, float, float, float]] = []
    file_changed = False

    for line in raw_lines:
        parts = line.split()
        if len(parts) < 5:
            stats["invalid_lines"] += 1
            file_changed = True
            continue

        old_cid = int(parts[0])
        cid = remap.get(old_cid, old_cid)
        if cid != old_cid:
            file_changed = True

        if len(parts) == 5:
            xc, yc, w, h = map(float, parts[1:])
        else:
            coords = list(map(float, parts[1:]))
            if len(coords) < 6 or len(coords) % 2 != 0:
                stats["invalid_lines"] += 1
                file_changed = True
                continue
            xc, yc, w, h = polygon_to_bbox(coords)
            stats["polygons_converted"] += 1
            file_changed = True

        if not (0 <= cid < num_classes and w > 0 and h > 0):
            stats["invalid_lines"] += 1
            file_changed = True
            continue

        cleaned_lines.append(f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
        parsed_boxes.append((cid, xc, yc, w, h))

    if file_changed or need_remap:
        label_path.write_text("\n".join(cleaned_lines) + ("\n" if cleaned_lines else ""), encoding="utf-8")
        if file_changed:
            stats["label_files_updated"] += 1

    return parsed_boxes


def _crop_image_boxes(
    img_path: Path,
    stem: str,
    parsed_boxes: list[tuple[int, float, float, float, float]],
    dst_split: str,
    split_cnn_dir: Path,
    cnn_out_dir: Path,
    pad_ratio: float,
    min_size: int,
    stats: Counter,
    classes_seen: set[int],
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    with Image.open(img_path) as raw_img:
        img = raw_img.convert("RGB")
        img_w, img_h = img.size

        for obj_idx, (cid, xc, yc, w, h) in enumerate(parsed_boxes):
            x1, y1, x2, y2 = yolo_to_pixel_box(xc, yc, w, h, img_w, img_h, pad_ratio=pad_ratio)
            crop_w, crop_h = x2 - x1, y2 - y1
            if crop_w < min_size or crop_h < min_size:
                stats["boxes_skipped_small"] += 1
                continue

            cls_dir = split_cnn_dir / f"{cid:03d}"
            cls_dir.mkdir(parents=True, exist_ok=True)
            crop_path = cls_dir / f"{stem}_obj{obj_idx:02d}.jpg"
            img.crop((x1, y1, x2, y2)).save(crop_path, format="JPEG", quality=95)

            records.append(
                {
                    "split": dst_split,
                    "filepath": crop_path.relative_to(cnn_out_dir).as_posix(),
                    "class_id": cid,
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
            classes_seen.add(cid)
    return records


def _write_metadata_csv(metadata_path: Path, records: list[dict[str, object]]) -> None:
    with open(metadata_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(METADATA_FIELDS))
        writer.writeheader()
        writer.writerows(records)


def clean_yolo_labels_and_crop(
    zalo_dir: Path,
    cnn_out_dir: Path,
    remap: dict[int, int],
    num_classes: int,
    pad_ratio: float,
    min_size: int,
) -> list[dict[str, object]]:
    """Chuẩn hóa toàn bộ file nhãn YOLO và cắt ảnh đầu vào cho CNN trong một lượt duyệt."""
    all_records: list[dict[str, object]] = []
    need_remap = any(k != v for k, v in remap.items())

    for src_split, dst_split in SPLIT_MAP:
        images_dir = zalo_dir / src_split / "images"
        labels_dir = zalo_dir / src_split / "labels"
        split_cnn_dir = cnn_out_dir / dst_split

        if not images_dir.exists() or not labels_dir.exists():
            raise FileNotFoundError(f"Không tìm thấy {images_dir} hoặc {labels_dir}")

        stats = Counter()
        classes_seen: set[int] = set()

        for label_path in sorted(labels_dir.glob("*.txt")):
            parsed_boxes = _clean_label_file(label_path, remap, num_classes, need_remap, stats)
            img_path = find_image_for_label(images_dir, label_path.stem)
            if img_path is None:
                continue

            stats["images_total"] += 1
            if not parsed_boxes:
                stats["images_empty"] += 1
                continue

            all_records.extend(
                _crop_image_boxes(
                    img_path, label_path.stem, parsed_boxes, dst_split,
                    split_cnn_dir, cnn_out_dir, pad_ratio, min_size, stats, classes_seen,
                )
            )

        print(
            f"[{dst_split:5s}] Ảnh gốc: {stats['images_total']:5d} | "
            f"Polygon->BBox: {stats['polygons_converted']:3d} | "
            f"Crop CNN: {stats['crops_saved']:5d} | "
            f"Bỏ <{min_size}px: {stats['boxes_skipped_small']:4d} | "
            f"Số lớp: {len(classes_seen)}/{num_classes}"
        )

    return all_records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chuẩn hóa YOLO và tạo dữ liệu CNN cho bộ Zalo Challenge 2025."
    )
    parser.add_argument(
        "--zalo-dir",
        type=Path,
        default=Path("ZALO CHALLENGE 2025 - UPDATED-2.v1i.yolov11"),
        help="Thư mục gốc bộ dữ liệu Zalo đã giải nén.",
    )
    parser.add_argument(
        "--cnn-out-dir",
        type=Path,
        default=Path("ZALO CHALLENGE 2025 - UPDATED-2.v1i.yolov11/data_cnn"),
        help="Thư mục xuất ảnh cắt cho CNN.",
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
        help="Kích thước cạnh tối thiểu (pixel) giữ lại cho CNN (mặc định 10).",
    )
    args = parser.parse_args()

    yaml_path = args.zalo_dir / "data.yaml"
    old_names = parse_data_yaml_names(yaml_path)
    new_names, remap = build_class_remap(old_names)

    merged_count = len(old_names) - len(new_names)
    print(f"Thư mục Zalo   : {args.zalo_dir.resolve()}")
    print(f"Thư mục CNN out: {args.cnn_out_dir.resolve()}")
    print(
        f"Số lớp         : {len(old_names)} -> {len(new_names)} "
        f"(đã gộp {merged_count} lớp trùng tên)"
    )
    print(f"Padding: {args.pad_ratio * 100:.1f}% | Min size: {args.min_size}px\n")

    args.cnn_out_dir.mkdir(parents=True, exist_ok=True)
    all_records = clean_yolo_labels_and_crop(
        zalo_dir=args.zalo_dir,
        cnn_out_dir=args.cnn_out_dir,
        remap=remap,
        num_classes=len(new_names),
        pad_ratio=args.pad_ratio,
        min_size=args.min_size,
    )

    write_clean_data_yaml(yaml_path, new_names)

    classes_json = {i: {"code": name} for i, name in enumerate(new_names)}
    (args.cnn_out_dir / "classes.json").write_text(
        json.dumps(classes_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    metadata_path = args.cnn_out_dir / "metadata.csv"
    _write_metadata_csv(metadata_path, all_records)

    print(f"\nHoàn tất!")
    print(f"- Đầu vào YOLO sẵn sàng tại : {yaml_path}")
    print(f"- Đầu vào CNN sẵn sàng tại  : {metadata_path} ({len(all_records)} mẫu)")


if __name__ == "__main__":
    main()
