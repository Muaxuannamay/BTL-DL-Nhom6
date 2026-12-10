"""Đánh giá YOLO theo chuẩn COCO: mAP@0.5, mAP@0.5:0.95 và phân tích riêng biển báo nhỏ/vừa/lớn (hỗ trợ --tile)."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import cv2
import torch
import yaml
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from tqdm import tqdm
from ultralytics import YOLO

from predict import IMG_EXTS, predict_frame

ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = ROOT / "configs" / "dataset.yaml"
IMGSZ, CONF = 640, 0.05


def load_gt(label_path: Path, img_w: int, img_h: int) -> tuple[torch.Tensor, torch.Tensor]:
    boxes, labels = [], []
    if label_path.is_file():
        for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            try:
                cid = int(parts[0])
                xc, yc, w, h = map(float, parts[1:])
            except ValueError:
                continue
            if not all(math.isfinite(v) for v in (xc, yc, w, h)) or w <= 0 or h <= 0:
                continue
            x1, y1 = max(0.0, (xc - w / 2) * img_w), max(0.0, (yc - h / 2) * img_h)
            x2, y2 = min(float(img_w), (xc + w / 2) * img_w), min(float(img_h), (yc + h / 2) * img_h)
            if x2 - x1 >= 1.0 and y2 - y1 >= 1.0:
                boxes.append([x1, y1, x2, y2])
                labels.append(cid)
    return (
        torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4)),
        torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64),
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Đánh giá YOLO (COCO mAP + phân tích biển báo nhỏ).")
    p.add_argument("--weights", type=Path, default=ROOT / "best.pt")
    p.add_argument("--data", type=Path, default=DATA_YAML, help="Đường dẫn file dataset.yaml / data.yaml.")
    p.add_argument("--imgsz", type=int, default=IMGSZ)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--tile", action="store_true", help="Bật tiling ảnh độ phân giải cao.")
    args = p.parse_args()

    if not args.weights.is_file():
        raise SystemExit(f"Không tìm thấy weights: {args.weights}")
    if not args.data.is_file():
        raise SystemExit(f"Không tìm thấy config dataset: {args.data}")

    cfg = yaml.safe_load(args.data.read_text(encoding="utf-8")) or {}
    base = Path(cfg.get("path", args.data.parent))
    if not base.is_absolute():
        base = (args.data.parent / base).resolve()
    split_rel = cfg.get(args.split, f"{args.split}/images")
    imgs_dir = Path(split_rel) if Path(split_rel).is_absolute() else base / split_rel
    if not imgs_dir.is_dir():
        raise SystemExit(f"Không tìm thấy thư mục ảnh đánh giá: {imgs_dir}")
    lbls_dir = imgs_dir.parent / "labels"
    img_paths = sorted(x for x in imgs_dir.iterdir() if x.is_file() and x.suffix.lower() in IMG_EXTS)
    if not img_paths:
        raise SystemExit(f"Không có ảnh hợp lệ trong {imgs_dir}")

    device = "0" if torch.cuda.is_available() else "cpu"
    model = YOLO(str(args.weights))
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")
    size_cnt = {"small": 0, "medium": 0, "large": 0}
    infer_sec = 0.0

    for img_p in tqdm(img_paths, desc=f"Eval YOLO ({args.split}{'+tile' if args.tile else ''})"):
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_b, gt_l = load_gt(lbls_dir / f"{img_p.stem}.txt", w, h)
        if len(gt_b):
            areas = (gt_b[:, 2] - gt_b[:, 0]) * (gt_b[:, 3] - gt_b[:, 1])
            size_cnt["small"] += int((areas < 32**2).sum())
            size_cnt["medium"] += int(((areas >= 32**2) & (areas < 96**2)).sum())
            size_cnt["large"] += int((areas >= 96**2).sum())

        if device != "cpu":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        boxes, scores, labels = predict_frame(model, img, args.imgsz, CONF, device=device, tile=args.tile)
        if device != "cpu":
            torch.cuda.synchronize()
        infer_sec += time.perf_counter() - t0

        metric.update(
            [{"boxes": torch.from_numpy(boxes), "scores": torch.from_numpy(scores), "labels": torch.from_numpy(labels)}],
            [{"boxes": gt_b, "labels": gt_l}],
        )

    res = metric.compute()
    fps = len(img_paths) / max(infer_sec, 1e-6)
    print(f"\n=== YOLO ({args.split}, n={len(img_paths)}, tile={args.tile}) ===")
    print(f"  mAP@0.5       : {float(res['map_50']):.4f}")
    print(f"  mAP@0.5:0.95  : {float(res['map']):.4f}")
    print(f"  mAP_small     : {float(res['map_small']):.4f}  (< 32x32 px, GT={size_cnt['small']})")
    print(f"  mAP_medium    : {float(res['map_medium']):.4f}  (32..96 px,  GT={size_cnt['medium']})")
    print(f"  mAP_large     : {float(res['map_large']):.4f}  (> 96x96 px, GT={size_cnt['large']})")
    print(f"  FPS           : {fps:.2f}")


if __name__ == "__main__":
    main()
