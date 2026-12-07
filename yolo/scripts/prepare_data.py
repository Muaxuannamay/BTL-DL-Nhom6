"""Download and prepare the Vietnam Traffic Sign Detection dataset for YOLO."""

from __future__ import annotations

import argparse
import csv
import shutil
import zipfile
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO_ID = "star092304/Traffic-sign-detection-VietNam"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_dataset_root(output_dir: Path) -> Path | None:
    """Return the directory containing `train/images`, checking nested folders too."""
    if (output_dir / "train" / "images").is_dir():
        return output_dir
    for candidate in output_dir.iterdir():
        if candidate.is_dir() and (candidate / "train" / "images").is_dir():
            return candidate
    return None


def safe_extract_zip(zip_path: Path, target_dir: Path) -> None:
    """Extract a zip archive into target_dir while preventing path traversal."""
    resolved_target = target_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = (resolved_target / member.filename).resolve()
            if resolved_target not in member_path.parents and member_path != resolved_target:
                raise ValueError(f"Unsafe zip entry path: {member.filename}")
        zf.extractall(resolved_target)


def load_class_names(csv_path: Path, lang: str) -> dict[int, str]:
    """Read class IDs and names from classid.csv."""
    column = "classes-en" if lang == "en" else "classes-vn"
    names: dict[int, str] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            class_id = int(row["ID"].strip())
            names[class_id] = row[column].strip()
    return dict(sorted(names.items()))


def write_dataset_yaml(config_path: Path, dataset_root: Path, names: dict[int, str]) -> None:
    """Write Ultralytics dataset YAML config."""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "path": dataset_root.resolve().as_posix(),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(names),
        "names": names,
    }
    with config_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, allow_unicode=True, sort_keys=False)


def count_split_files(dataset_root: Path, split: str) -> tuple[int, int]:
    """Return (image_count, label_count) for a dataset split."""
    images_dir = dataset_root / split / "images"
    labels_dir = dataset_root / split / "labels"
    image_count = (
        sum(1 for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if images_dir.is_dir()
        else 0
    )
    label_count = (
        sum(1 for p in labels_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt")
        if labels_dir.is_dir()
        else 0
    )
    return image_count, label_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and prepare star092304/Traffic-sign-detection-VietNam for YOLO."
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Hugging Face dataset repo ID.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data",
        help="Directory to store downloaded and extracted dataset files.",
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=ROOT / "configs" / "dataset.yaml",
        help="Output path for the generated YOLO dataset YAML.",
    )
    parser.add_argument(
        "--lang",
        choices=["en", "vn"],
        default="en",
        help="Class name language to write into dataset.yaml.",
    )
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="Skip downloading/extracting the zip and only re-sync dataset.yaml and validate.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-extraction even if train/images already exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    local_csv = output_dir / "classid.csv"

    if not args.skip_extract or not local_csv.is_file():
        print(f"Downloading classid.csv from {args.repo_id}...")
        cached_csv = Path(
            hf_hub_download(repo_id=args.repo_id, filename="classid.csv", repo_type="dataset")
        )
        shutil.copy2(cached_csv, local_csv)

    dataset_root = find_dataset_root(output_dir)
    if args.skip_extract:
        print("Skipping zip download/extraction (--skip-extract).")
    elif dataset_root is not None and not args.force:
        print(f"Dataset already extracted at {dataset_root} (use --force to re-extract).")
    else:
        print(f"Downloading traffic-sign-detection-vietnam.zip from {args.repo_id}...")
        zip_path = Path(
            hf_hub_download(
                repo_id=args.repo_id,
                filename="traffic-sign-detection-vietnam.zip",
                repo_type="dataset",
            )
        )
        print(f"Extracting archive into {output_dir}...")
        safe_extract_zip(zip_path, output_dir)
        dataset_root = find_dataset_root(output_dir)

    if dataset_root is None:
        raise SystemExit(
            f"Could not find 'train/images' under {output_dir}. "
            "Run without --skip-extract to download and extract the dataset."
        )

    names = load_class_names(local_csv, args.lang)
    write_dataset_yaml(args.config_path, dataset_root, names)

    print(f"\nDataset config written to: {args.config_path.resolve()}")
    print(f"Dataset root: {dataset_root.resolve()}")
    print(f"Classes ({args.lang}): {len(names)}")
    for split in ("train", "val", "test"):
        img_cnt, lbl_cnt = count_split_files(dataset_root, split)
        print(f"  {split:<5}: {img_cnt} images, {lbl_cnt} labels")


if __name__ == "__main__":
    main()
