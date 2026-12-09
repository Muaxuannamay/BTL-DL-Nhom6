# BTL-DL-Nhom6

## Chuẩn bị dữ liệu (dữ liệu không đưa lên Git, mỗi người tự tải về thư mục gốc repo)

### Bộ 1: Traffic-sign-detection-VietNam (82 lớp)
```bash
python yolo/scripts/prepare_data.py   # tải bộ 82 lớp cho YOLO và Faster R-CNN
python src/prepare_cnn_data.py        # tạo Traffic-sign-detection-VietNam/data_cnn/ cho CNN
```

### Bộ 2: ZALO CHALLENGE 2025 - UPDATED-2 (181 lớp sau làm sạch)
1. Tải từ https://universe.roboflow.com/tin-vo/zalo-challenge-2025-updated-2-duarp (định dạng YOLOv11), giải nén vào `ZALO CHALLENGE 2025 - UPDATED-2.v1i.yolov11/`.
2. Chạy (đổi polygon -> bbox, gộp lớp trùng `W- 207d`, sửa `data.yaml`, cắt ảnh cho CNN):
   ```bash
   python src/prepare_zalo_data.py
   ```

### Dùng cho mô hình
- YOLO: `python yolo/scripts/train.py --data "ZALO CHALLENGE 2025 - UPDATED-2.v1i.yolov11/data.yaml" --imgsz 512 --name zalo`
- Faster R-CNN (`ResNet50-FPN-v2`, cài `pip install -r faster_rcnn/requirements.txt`):
  ```bash
  python faster_rcnn/train.py --name frcnn_baseline --epochs 20 --batch 4
  python faster_rcnn/train.py --name frcnn_small --epochs 15 --batch 4 --small-anchors   # ablation biển báo nhỏ
  tensorboard --logdir faster_rcnn/runs
  python faster_rcnn/compare.py --frcnn-weights <frcnn_best.pt> --yolo-weights <yolo_best.pt> --split test --yolo-imgsz 640
  ```
- CNN (PyTorch):
  ```python
  from src.cnn_dataset import create_dataloaders
  train_loader, val_loader, test_loader, class_weights = create_dataloaders(
      data_dir="ZALO CHALLENGE 2025 - UPDATED-2.v1i.yolov11/data_cnn", num_classes=181)
  ```

Môi trường: `torch` và `torchvision` phải cùng bản (ví dụ `torch 2.11` + `torchvision 0.26`), nếu lệch sẽ báo `operator torchvision::nms does not exist`. Trọng số huấn luyện (`*.pt`, `faster_rcnn/runs/`) không đưa lên Git.

## Kết quả so sánh trên tập `test` (Bộ 1 — 82 lớp, 1.016 ảnh)

Đánh giá công bằng trên cùng tập `test` và cùng thước đo COCO (`torchmetrics.detection.mean_ap.MeanAveragePrecision`, `conf >= 0.05`, GPU T4):

| Mô hình | mAP@0.5 | mAP@0.5:0.95 | mAP_small | mAP_medium | mAP_large | FPS (T4) | Params (M) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Faster R-CNN** *(ResNet50-FPN-v2, 20 ep)* | 0.9835 | **0.8358** | 0.7601 | **0.8650** | **0.9345** | 16.72 | 43.67 |
| **YOLO11s** *(balanced, 80 ep, imgsz=640)* | **0.9851** | 0.8294 | **0.7605** | 0.8531 | 0.9058 | **60.70** | **9.46** |

- **Hội tụ Faster R-CNN**: Đạt đỉnh ở Epoch 16/20 (`train/loss = 0.0241`, `val mAP@0.5:0.95 = 0.8377`, `val mAP_small = 0.7639`), lệch `val` vs `test` chỉ `0.0019` (không overfit).
- **Đánh đổi Two-Stage vs One-Stage**: Faster R-CNN định vị chặt hơn ở `mAP@0.5:0.95` (`+0.64%`), biển vừa (`+1.19%`) và biển lớn (`+2.87%`); YOLO11s nhanh gấp **3.63×** và nhẹ hơn **4.62×**, nhỉnh nhẹ ở `mAP@0.5` (`+0.16%`).
- **Biển báo nhỏ (`mAP_small`)**: Cả hai mô hình đều dừng quanh `~0.760`, thấp hơn 15–17 điểm % so với biển báo lớn (`0.906–0.935`).
