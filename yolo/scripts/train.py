"""Huấn luyện YOLO (YOLO11/YOLOv8) trên bộ dữ liệu biển báo Việt Nam (hỗ trợ cân bằng lớp RFS)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

from prepare_data import build_balanced_train_list

ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = ROOT / "configs" / "dataset.yaml"
IMGSZ, WORKERS, RUN_NAME = 640, 2, "vn_traffic_sign"


def prepare_balanced_yaml(data_yaml: Path) -> Path:
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    ds_root = Path(cfg.get("path", data_yaml.parent))
    if not ds_root.is_absolute():
        ds_root = (data_yaml.parent / ds_root).resolve()
    bal_txt, n_entries = build_balanced_train_list(ds_root)
    cfg["train"] = bal_txt.resolve().as_posix()
    bal_yaml = data_yaml.with_name(f"{data_yaml.stem}_balanced.yaml")
    bal_yaml.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"[Balanced] RFS train list: {bal_txt} ({n_entries} mẫu)")
    return bal_yaml


def main() -> None:
    p = argparse.ArgumentParser(description="Huấn luyện YOLO biển báo giao thông.")
    p.add_argument("--model", default="yolo11n.pt", help="Model checkpoint (mặc định yolo11n.pt).")
    p.add_argument("--data", type=Path, default=DATA_YAML, help="Đường dẫn tới file dataset.yaml / data.yaml.")
    p.add_argument("--imgsz", type=int, default=IMGSZ, help="Kích thước ảnh đầu vào (640 bộ gốc, 512 bộ Zalo).")
    p.add_argument("--name", default=RUN_NAME, help="Tên thư mục lưu kết quả dưới runs/detect.")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--balanced", action="store_true", help="Bật RFS oversampling + copy_paste cho lớp hiếm.")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    if args.epochs <= 0 or args.batch <= 0 or args.imgsz <= 0:
        raise SystemExit("--epochs, --batch và --imgsz đều phải > 0.")

    data_yaml_path = args.data.resolve()
    if not data_yaml_path.is_file():
        raise SystemExit(f"Không thấy {data_yaml_path}. Hãy chạy `python yolo/scripts/prepare_data.py` trước.")

    data_yaml = prepare_balanced_yaml(data_yaml_path) if args.balanced else data_yaml_path
    YOLO(args.model).train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device="0" if torch.cuda.is_available() else "cpu",
        workers=WORKERS,
        project=str(ROOT / "runs" / "detect"),
        name=args.name,
        resume=args.resume,
        cos_lr=True,
        close_mosaic=15,
        patience=20,
        hsv_h=0.01,
        degrees=5.0,
        scale=0.5,
        fliplr=0.0,  # Không lật ngang vì biển rẽ trái/phải đổi nghĩa
        copy_paste=0.1 if args.balanced else 0.0,
    )


if __name__ == "__main__":
    main()
