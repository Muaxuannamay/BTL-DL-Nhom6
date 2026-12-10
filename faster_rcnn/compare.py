"""Đánh giá Faster R-CNN và so sánh trực diện với YOLOv8 trên cùng tập test & thước đo COCO."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from tqdm import tqdm

from dataset import TrafficSignDataset, collate_fn, find_dataset_dir
from train import build_model, evaluate_frcnn


@torch.inference_mode()
def evaluate_yolo(weights: Path, dataset: TrafficSignDataset, device: torch.device, imgsz: int = 640):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    dev = 0 if device.type == "cuda" else "cpu"
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")
    infer_sec = 0.0

    for idx in tqdm(range(len(dataset)), desc="Eval YOLO", leave=False):
        img_path = dataset.image_paths[idx]
        tgt = dataset.load_target(idx)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = model.predict(source=str(img_path), imgsz=imgsz, conf=0.05, device=dev, verbose=False)[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        infer_sec += time.perf_counter() - t0

        boxes = res.boxes.xyxy.cpu() if res.boxes is not None else torch.zeros((0, 4))
        scores = res.boxes.conf.cpu() if res.boxes is not None else torch.zeros((0,))
        labels = res.boxes.cls.cpu().to(torch.int64) if res.boxes is not None else torch.zeros((0,), dtype=torch.int64)
        metric.update(
            [{"boxes": boxes, "scores": scores, "labels": labels}],
            [{"boxes": tgt["boxes"], "labels": tgt["labels"] - 1}],
        )

    out = metric.compute()
    return {
        "mAP50": float(out["map_50"]),
        "mAP50_95": float(out["map"]),
        "mAP_small": float(out["map_small"]),
        "mAP_medium": float(out["map_medium"]),
        "mAP_large": float(out["map_large"]),
        "fps": round(len(dataset) / max(infer_sec, 1e-6), 2),
        "params_M": round(sum(p.numel() for p in model.model.parameters()) / 1e6, 2),
    }


def print_table(results: dict[str, dict[str, float]]):
    print("\n| Model | mAP@0.5 | mAP@0.5:0.95 | mAP_small | mAP_medium | mAP_large | FPS | Params (M) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, m in results.items():
        print(
            f"| {name} | {m['mAP50']:.4f} | {m['mAP50_95']:.4f} | {m['mAP_small']:.4f} "
            f"| {m['mAP_medium']:.4f} | {m['mAP_large']:.4f} | {m['fps']:.2f} | {m['params_M']:.2f} |"
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frcnn-weights", type=Path, required=True, help="Đường dẫn best.pt của Faster R-CNN.")
    p.add_argument("--yolo-weights", type=Path, default=None, help="(Tùy chọn) best.pt của YOLOv8 để so sánh.")
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--yolo-imgsz", type=int, default=640)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not args.frcnn_weights.is_file():
        raise SystemExit(f"Không tìm thấy checkpoint Faster R-CNN: {args.frcnn_weights}")
    if args.yolo_weights is not None and not args.yolo_weights.is_file():
        raise SystemExit(f"Không tìm thấy checkpoint YOLO: {args.yolo_weights}")

    ckpt = torch.load(args.frcnn_weights, map_location=device, weights_only=True)
    num_classes = int(ckpt.get("num_classes", 82))
    ds = TrafficSignDataset(find_dataset_dir(args.data_dir), split=args.split, augment=False, num_classes=num_classes)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2, collate_fn=collate_fn)

    fr_model = build_model(
        num_classes=num_classes, small_anchors=ckpt.get("small_anchors", False), pretrained=False
    ).to(device)
    fr_model.load_state_dict(ckpt["model"])

    results = {"Faster R-CNN": evaluate_frcnn(fr_model, loader, device)}
    if args.yolo_weights is not None:
        results["YOLOv8"] = evaluate_yolo(args.yolo_weights, ds, device, imgsz=args.yolo_imgsz)

    print_table(results)


if __name__ == "__main__":
    main()
