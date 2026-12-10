"""Huấn luyện Faster R-CNN (ResNet50-FPN-v2) với TensorBoard và đánh giá COCO mAP."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torchvision
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from tqdm import tqdm

from dataset import TrafficSignDataset, collate_fn, find_dataset_dir

ROOT = Path(__file__).resolve().parent


def build_model(num_classes: int = 82, small_anchors: bool = False, pretrained: bool = True):
    """Tạo Faster R-CNN 83 lớp (82 biển báo + 1 nền), tùy chọn anchor nhỏ cho biển báo xa."""
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(
        weights="DEFAULT" if pretrained else None
    )
    if small_anchors:
        sizes = ((16,), (32,), (64,), (128,), (256,))
        model.rpn.anchor_generator = AnchorGenerator(sizes=sizes, aspect_ratios=((0.5, 1.0, 2.0),) * 5)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes + 1)
    return model


@torch.inference_mode()
def evaluate_frcnn(model, loader: DataLoader, device: torch.device, score_thresh: float = 0.05) -> dict[str, float]:
    """Tính mAP@0.5, mAP@0.5:0.95, mAP_small/medium/large và FPS trên 1 DataLoader."""
    model.eval()
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")
    n_imgs, infer_sec = 0, 0.0

    for images, targets in tqdm(loader, desc="Eval", leave=False):
        images_dev = [img.to(device) for img in images]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast(device.type, enabled=device.type == "cuda"):
            outputs = model(images_dev)
        if device.type == "cuda":
            torch.cuda.synchronize()
        infer_sec += time.perf_counter() - t0
        n_imgs += len(images_dev)

        preds = [
            {
                "boxes": o["boxes"][o["scores"] >= score_thresh].cpu(),
                "scores": o["scores"][o["scores"] >= score_thresh].cpu(),
                "labels": (o["labels"][o["scores"] >= score_thresh] - 1).cpu(),  # về nhãn 0..81
            }
            for o in outputs
        ]
        gts = [{"boxes": t["boxes"], "labels": t["labels"] - 1} for t in targets]
        metric.update(preds, gts)

    res = metric.compute()
    return {
        "mAP50": float(res["map_50"]),
        "mAP50_95": float(res["map"]),
        "mAP_small": float(res["map_small"]),
        "mAP_medium": float(res["map_medium"]),
        "mAP_large": float(res["map_large"]),
        "fps": round(n_imgs / max(infer_sec, 1e-6), 2),
        "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--num-classes", type=int, default=82)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--small-anchors", action="store_true")
    p.add_argument("--name", default="frcnn_baseline")
    args = p.parse_args()

    if args.epochs <= 0 or args.batch <= 0 or args.lr <= 0 or args.num_classes <= 0:
        raise SystemExit("--epochs, --batch, --lr và --num-classes đều phải > 0.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    data_dir = find_dataset_dir(args.data_dir)
    run_dir = ROOT / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(run_dir / "tb"))

    train_loader = DataLoader(
        TrafficSignDataset(data_dir, "train", augment=True, num_classes=args.num_classes),
        batch_size=args.batch, shuffle=True, num_workers=2, collate_fn=collate_fn, pin_memory=use_amp,
    )
    val_loader = DataLoader(
        TrafficSignDataset(data_dir, "val", augment=False, num_classes=args.num_classes),
        batch_size=args.batch, shuffle=False, num_workers=2, collate_fn=collate_fn, pin_memory=use_amp,
    )

    model = build_model(num_classes=args.num_classes, small_anchors=args.small_anchors).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    best_map = -1.0
    try:
        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss = 0.0
            valid_batches = 0
            skipped_batches = 0
            for images, targets in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False):
                images = [img.to(device) for img in images]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, enabled=use_amp):
                    loss_dict = model(images, targets)
                    loss = sum(loss_dict.values())

                if not torch.isfinite(loss):
                    skipped_batches += 1
                    continue

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total_loss += float(loss.item())
                valid_batches += 1

            if skipped_batches:
                print(f"[WARN] Epoch {epoch:02d}: bỏ qua {skipped_batches} batch có loss NaN/Inf.")

            scheduler.step()
            avg_loss = (total_loss / valid_batches) if valid_batches else float("nan")
            val_m = evaluate_frcnn(model, val_loader, device)

            writer.add_scalar("train/loss", avg_loss, epoch)
            for k in ("mAP50", "mAP50_95", "mAP_small"):
                writer.add_scalar(f"val/{k}", val_m[k], epoch)

            mark = ""
            if val_m["mAP50_95"] > best_map:
                best_map = val_m["mAP50_95"]
                torch.save(
                    {
                        "model": model.state_dict(),
                        "num_classes": args.num_classes,
                        "small_anchors": args.small_anchors,
                        "metrics": val_m,
                    },
                    run_dir / "best.pt",
                )
                mark = " [BEST]"
            print(
                f"Epoch {epoch:02d} | loss={avg_loss:.4f} | mAP50={val_m['mAP50']:.4f} "
                f"| mAP50-95={val_m['mAP50_95']:.4f} | mAP_small={val_m['mAP_small']:.4f}{mark}"
            )
    finally:
        writer.close()


if __name__ == "__main__":
    main()
