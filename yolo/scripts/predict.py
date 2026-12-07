"""Run YOLO traffic sign inference on images, folders, videos, or webcam."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = ROOT / "runs" / "detect" / "vn_traffic_sign" / "weights" / "best.pt"
CLASSID_CSV = ROOT / "data" / "classid.csv"


def load_bilingual_labels(csv_path: Path) -> dict[int, tuple[str, str]]:
    """Load mapping class_id -> (classes-en, classes-vn) if classid.csv exists."""
    if not csv_path.is_file():
        return {}
    mapping: dict[int, tuple[str, str]] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            class_id = int(row["ID"].strip())
            mapping[class_id] = (row["classes-en"].strip(), row["classes-vn"].strip())
    return mapping


def resolve_weights_arg(weights_str: str) -> str:
    """Validate local weight paths while allowing bare Ultralytics model names."""
    weights_path = Path(weights_str)
    if len(weights_path.parts) > 1 or weights_path.is_absolute():
        resolved = weights_path.resolve()
        if not resolved.is_file():
            raise SystemExit(
                f"Weights file not found: {resolved}\n"
                "Train a model first with `python scripts/train.py` or pass --weights yolo11n.pt."
            )
        return str(resolved)
    return weights_str


def parse_args() -> argparse.Namespace:
    default_device = "0" if torch.cuda.is_available() else "cpu"
    parser = argparse.ArgumentParser(description="Run YOLO inference on traffic sign media.")
    parser.add_argument(
        "--weights",
        default=str(DEFAULT_WEIGHTS),
        help="Path to model weights (.pt) or pretrained model name (e.g. yolo11n.pt).",
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Image path, directory, video path, or '0' for webcam.",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument(
        "--device",
        default=default_device,
        help="Inference device ('0' for first GPU, 'cpu' for CPU).",
    )
    parser.add_argument("--show", action="store_true", help="Display annotated results in a window.")
    parser.add_argument(
        "--save",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save annotated outputs under runs/predict (use --no-save to disable).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights = resolve_weights_arg(args.weights)
    source = int(args.source) if args.source.isdigit() else args.source
    bilingual = load_bilingual_labels(CLASSID_CSV)

    model = YOLO(weights)
    results = model.predict(
        source=source,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        show=args.show,
        save=args.save,
        project=str(ROOT / "runs" / "predict"),
        name="exp",
        stream=True,
    )

    for idx, result in enumerate(results, start=1):
        source_label = getattr(result, "path", f"frame_{idx}")
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            print(f"[{source_label}] No detections")
            continue

        print(f"[{source_label}] {len(boxes)} detection(s):")
        for cls_tensor, conf_tensor in zip(boxes.cls, boxes.conf):
            cls_id = int(cls_tensor.item())
            conf = float(conf_tensor.item())
            if cls_id in bilingual:
                en_name, vn_name = bilingual[cls_id]
                print(f"  - [{cls_id}] {en_name} | {vn_name} ({conf:.2%})")
            else:
                name = result.names.get(cls_id, str(cls_id))
                print(f"  - [{cls_id}] {name} ({conf:.2%})")


if __name__ == "__main__":
    main()
