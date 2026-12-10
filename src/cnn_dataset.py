from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_transforms(img_size: int = 128, is_train: bool = True) -> transforms.Compose:

    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
                transforms.RandomRotation(degrees=12),
                transforms.RandomAffine(
                    degrees=0,
                    translate=(0.08, 0.08),
                    scale=(0.9, 1.1),
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class TrafficSignCNNDataset(Dataset):
    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        transform: transforms.Compose | None = None,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"split phải thuộc ('train', 'val', 'test'), nhận được {split!r}")

        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform

        metadata_path = self.data_dir / "metadata.csv"
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy {metadata_path}. Hãy chạy `python src/prepare_cnn_data.py` trước."
            )

        self.samples: list[tuple[Path, int]] = []
        with open(metadata_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["split"] == split:
                    img_path = self.data_dir / row["filepath"]
                    label = int(row["class_id"])
                    self.samples.append((img_path, label))

        if not self.samples:
            raise ValueError(f"Không có mẫu nào cho split={split!r} trong {metadata_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        with Image.open(img_path) as img:
            img = img.convert("RGB")
            if self.transform is not None:
                img = self.transform(img)
        return img, label


def compute_class_weights(
    dataset: TrafficSignCNNDataset, num_classes: int = 82
) -> torch.Tensor:
    if num_classes <= 0:
        raise ValueError(f"num_classes phải > 0, nhận được {num_classes}")
    counts = Counter(label for _, label in dataset.samples)
    out_of_range = [c for c in counts if not (0 <= c < num_classes)]
    if out_of_range:
        raise ValueError(
            f"Phát hiện class_id ngoài [0, {num_classes - 1}]: {sorted(out_of_range)[:5]}. "
            f"Hãy truyền đúng num_classes (ví dụ 82 cho bộ gốc, 181 cho bộ Zalo)."
        )
    total = sum(counts.values())
    weights = torch.zeros(num_classes, dtype=torch.float32)
    for cls_id in range(num_classes):
        cnt = counts.get(cls_id, 0)
        weights[cls_id] = (total / (num_classes * cnt)) if cnt > 0 else 0.0
    return weights


def create_dataloaders(
    data_dir: str | Path = "Traffic-sign-detection-VietNam/data_cnn",
    img_size: int = 128,
    batch_size: int = 64,
    num_workers: int = 2,
    use_weighted_sampler: bool = False,
    num_classes: int = 82,
) -> tuple[DataLoader, DataLoader, DataLoader, torch.Tensor]:
    """Khởi tạo train/val/test DataLoader và vector class_weights cho PyTorch."""
    train_ds = TrafficSignCNNDataset(
        data_dir, split="train", transform=get_transforms(img_size, is_train=True)
    )
    val_ds = TrafficSignCNNDataset(
        data_dir, split="val", transform=get_transforms(img_size, is_train=False)
    )
    test_ds = TrafficSignCNNDataset(
        data_dir, split="test", transform=get_transforms(img_size, is_train=False)
    )

    class_weights = compute_class_weights(train_ds, num_classes=num_classes)

    if use_weighted_sampler:
        sample_weights = [class_weights[label].item() for _, label in train_ds.samples]
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader, test_loader, class_weights


if __name__ == "__main__":
    train_loader, val_loader, test_loader, class_weights = create_dataloaders(
        img_size=128, batch_size=32, num_workers=0
    )
    images, labels = next(iter(train_loader))
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples  : {len(val_loader.dataset)}")
    print(f"Test samples : {len(test_loader.dataset)}")
    print(f"Batch shape  : images={tuple(images.shape)}, labels={tuple(labels.shape)}")
    print(f"Labels sample: {labels[:10].tolist()}")
    print(f"Class weights: shape={tuple(class_weights.shape)}, min={class_weights[class_weights > 0].min():.3f}, max={class_weights.max():.3f}")
