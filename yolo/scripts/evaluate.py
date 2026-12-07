"""Evaluate a trained YOLO model on the validation or test split."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = ROOT / "runs" / "detect" / "vn_traffic_sign" / "weights" / "best.pt"


def verify_inputs(weights: Path, data_yaml: Path, split: str) -> None:
    """Verify model weights, dataset YAML, and target split directory exist."""
    if not weights.is_file():
        raise SystemExit(
            f"Model weights not found: {weights}\n"
            "Train a model first with `python scripts/train.py` or pass --weights."
        )
    if not data_yaml.is_file():
        raise SystemExit(f"Dataset config not found: {data_yaml}")

    with data_yaml.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    base_path = Path(cfg.get("path", data_yaml.parent))
    if not base_path.is_absolute():
        base_path = (data_yaml.parent / base_path).resolve()

    split_rel = cfg.get(split, f"{split}/images")
    split_dir = Path(split_rel) if Path(split_rel).is_absolute() else base_path / split_rel
    if not split_dir.is_dir():
        raise SystemExit(
            f"Split images directory not found: {split_dir}\n"
            "Please run `python scripts/prepare_data.py` first."
        )


def parse_args() -> argparse.Namespace:
    default_device = "0" if torch.cuda.is_available() else "cpu"
    parser = argparse.ArgumentParser(description="Evaluate YOLO on Traffic-sign-detection-VietNam.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help="Path to trained weights (.pt).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "configs" / "dataset.yaml",
        help="Path to YOLO dataset YAML config.",
    )
    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="test",
        help="Dataset split to evaluate.",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size.")
    parser.add_argument(
        "--device",
        default=default_device,
        help="Evaluation device ('0' for first GPU, 'cpu' for CPU).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights = args.weights.resolve()
    data_yaml = args.data.resolve()
    verify_inputs(weights, data_yaml, args.split)

    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data_yaml),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(ROOT / "runs" / "eval"),
        name=args.split,
    )

    print(f"\nEvaluation summary ({args.split} split):")
    print(f"  mAP50     : {metrics.box.map50:.4f}")
    print(f"  mAP50-95  : {metrics.box.map:.4f}")
    print(f"  Precision : {metrics.box.mp:.4f}")
    print(f"  Recall    : {metrics.box.mr:.4f}")


if __name__ == "__main__":
    main()
