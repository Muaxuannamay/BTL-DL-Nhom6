# BTL-DL-Nhom6

## Chuẩn bị dữ liệu (dữ liệu không đưa lên Git, mỗi người tự tải về thư mục gốc repo)

### Bộ 1: Traffic-sign-detection-VietNam (82 lớp)
```bash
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
- CNN (PyTorch):
  ```python
  from src.cnn_dataset import create_dataloaders
  train_loader, val_loader, test_loader, class_weights = create_dataloaders(
      data_dir="ZALO CHALLENGE 2025 - UPDATED-2.v1i.yolov11/data_cnn", num_classes=181)
  ```

Môi trường: `torch` và `torchvision` phải cùng bản (ví dụ `torch 2.11` + `torchvision 0.26`), nếu lệch sẽ báo `operator torchvision::nms does not exist`.
