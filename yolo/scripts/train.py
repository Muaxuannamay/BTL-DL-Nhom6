"""Train a YOLO model on the Vietnam Traffic Sign Detection dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def verify_dataset_ready(data_yaml: Path) -> None:
    """Ensure dataset.yaml exists and its configured train images folder is present."""
    if not data_yaml.is_file():
        raise SystemExit(f"Dataset config not found: {data_yaml}")

    with data_yaml.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    base_path = Path(cfg.get("path", data_yaml.parent))
    if not base_path.is_absolute():
        base_path = (data_yaml.parent / base_path).resolve()

    train_rel = cfg.get("train", "train/images")
    train_dir = Path(train_rel) if Path(train_rel).is_absolute() else base_path / train_rel
    if not train_dir.is_dir():
        raise SystemExit(
            f"Training images directory not found: {train_dir}\n"
            "Please run `python scripts/prepare_data.py` first."
        )


def parse_args() -> argparse.Namespace:
    default_device = "0" if torch.cuda.is_available() else "cpu"
    parser = argparse.ArgumentParser(
        description="Train YOLO on the Vietnam Traffic Sign Detection dataset."
    )
    parser.add_argument("--model", default="yolo11n.pt", help="Pretrained model or checkpoint path.")
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "configs" / "dataset.yaml",
        help="Path to YOLO dataset YAML config.",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (8 fits 4GB VRAM well).")
    parser.add_argument(
        "--device",
        default=default_device,
        help="Training device ('0' for first GPU, 'cpu' for CPU).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="DataLoader worker processes (keep low on Windows).",
    )
    parser.add_argument("--name", default="vn_traffic_sign", help="Run name under runs/detect.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the checkpoint passed to --model.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_yaml = args.data.resolve()
    verify_dataset_ready(data_yaml)

    model = YOLO(args.model)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(ROOT / "runs" / "detect"),
        name=args.name,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
