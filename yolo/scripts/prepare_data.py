"""Tải dataset star092304/Traffic-sign-detection-VietNam, đồng bộ dataset.yaml và tạo danh sách cân bằng lớp (RFS)."""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
REPO_ID = "star092304/Traffic-sign-detection-VietNam"
DATA_DIR = ROOT / "data"
CONFIG_PATH = ROOT / "configs" / "dataset.yaml"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_dataset_root(out_dir: Path) -> Path | None:
    if (out_dir / "train" / "images").is_dir():
        return out_dir
    return next((p for p in out_dir.iterdir() if p.is_dir() and (p / "train" / "images").is_dir()), None)


def safe_extract_zip(zf: zipfile.ZipFile, target_dir: Path) -> None:
    """Giải nén an toàn, chặn lỗ hổng Zip Slip (đường dẫn thoát ra ngoài target_dir)."""
    root = target_dir.resolve()
    for member in zf.infolist():
        dest = (root / member.filename).resolve()
        if not dest.is_relative_to(root):
            raise ValueError(f"Đường dẫn không hợp lệ trong file nén (Zip Slip): {member.filename}")
    zf.extractall(root)


def build_balanced_train_list(dataset_root: Path, threshold: float = 0.02, max_repeat: int = 5) -> tuple[Path, int]:
    """Tạo train_balanced.txt bằng Repeat Factor Sampling (RFS) để xử lý mất cân bằng lớp."""
    imgs_dir, lbls_dir = dataset_root / "train" / "images", dataset_root / "train" / "labels"
    if not imgs_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục ảnh train: {imgs_dir}")
    img_paths = sorted(p for p in imgs_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)

    img_classes: list[tuple[Path, set[int]]] = []
    cls_img_cnt: Counter[int] = Counter()
    for img_p in img_paths:
        lbl_p = lbls_dir / f"{img_p.stem}.txt"
        classes: set[int] = set()
        if lbl_p.is_file():
            for line in lbl_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if not parts:
                    continue
                try:
                    classes.add(int(parts[0]))
                except ValueError:
                    continue
        img_classes.append((img_p, classes))
        cls_img_cnt.update(classes)

    n_imgs = max(len(img_paths), 1)
    r_cls = {c: max(1.0, math.sqrt(threshold / (cnt / n_imgs))) for c, cnt in cls_img_cnt.items()}

    lines: list[str] = []
    for img_p, classes in img_classes:
        rep = min(max_repeat, math.ceil(max((r_cls[c] for c in classes), default=1.0)))
        lines.extend([img_p.resolve().as_posix()] * max(1, rep))

    out_txt = dataset_root / "train_balanced.txt"
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_txt, len(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Chuẩn bị dữ liệu YOLO từ Hugging Face.")
    p.add_argument("--lang", choices=["en", "vn"], default="en")
    p.add_argument("--skip-extract", action="store_true")
    p.add_argument("--balanced", action="store_true", help="Tạo thêm train_balanced.txt (RFS).")
    args = p.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    local_csv = DATA_DIR / "classid.csv"
    if not args.skip_extract or not local_csv.is_file():
        shutil.copy2(hf_hub_download(REPO_ID, "classid.csv", repo_type="dataset"), local_csv)

    ds_root = find_dataset_root(DATA_DIR)
    if not args.skip_extract and ds_root is None:
        zip_path = Path(hf_hub_download(REPO_ID, "traffic-sign-detection-vietnam.zip", repo_type="dataset"))
        with zipfile.ZipFile(zip_path) as zf:
            safe_extract_zip(zf, DATA_DIR)
        ds_root = find_dataset_root(DATA_DIR)

    if ds_root is None:
        raise SystemExit(f"Không thấy train/images trong {DATA_DIR}. Chạy lại không có --skip-extract.")

    col = "classes-en" if args.lang == "en" else "classes-vn"
    with local_csv.open("r", encoding="utf-8-sig", newline="") as f:
        names = dict(sorted((int(r["ID"].strip()), r[col].strip()) for r in csv.DictReader(f)))

    cfg = {
        "path": ds_root.resolve().as_posix(),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(names),
        "names": names,
    }
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    print(f"Config: {CONFIG_PATH} | Classes: {len(names)}")
    for split in ("train", "val", "test"):
        img_dir, lbl_dir = ds_root / split / "images", ds_root / split / "labels"
        n_img = sum(1 for x in img_dir.iterdir() if x.is_file() and x.suffix.lower() in IMG_EXTS) if img_dir.is_dir() else 0
        n_lbl = sum(1 for _ in lbl_dir.glob("*.txt")) if lbl_dir.is_dir() else 0
        print(f"  {split:<5}: {n_img} images, {n_lbl} labels")

    if args.balanced:
        txt, n_entries = build_balanced_train_list(ds_root)
        print(f"Balanced train list: {txt} ({n_entries} entries)")


if __name__ == "__main__":
    main()
