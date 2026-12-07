# Phát hiện biển báo giao thông Việt Nam với YOLO

Khung dự án phát hiện biển báo giao thông sử dụng Ultralytics YOLO và bộ dữ liệu [`star092304/Traffic-sign-detection-VietNam`](https://huggingface.co/datasets/star092304/Traffic-sign-detection-VietNam) trên Hugging Face (82 lớp biển báo, tổng cộng 10.157 ảnh chia theo `train`, `val`, `test`).

## Cấu trúc dự án

```text
Bienbao/
├── configs/
│   └── dataset.yaml          # Cấu hình dataset chuẩn YOLO (82 lớp)
├── data/                     # Nơi lưu dữ liệu tải về (git-ignored)
│   └── .gitkeep
├── scripts/
│   ├── prepare_data.py       # Tải, giải nén từ Hugging Face và đồng bộ dataset.yaml
│   ├── train.py              # Huấn luyện mô hình YOLO
│   ├── evaluate.py           # Đánh giá trên tập val/test
│   └── predict.py            # Dự đoán trên ảnh, thư mục, video hoặc webcam
├── .gitignore
├── requirements.txt
└── README.md
```

## Cài đặt môi trường

Trên máy hiện tại đã kiểm tra sẵn Python 3.13, PyTorch CUDA (`torch 2.11.0+cu126`), `ultralytics`, `huggingface_hub`, `opencv-python` và `pyyaml`.

Nếu chạy trên môi trường mới, cài PyTorch hỗ trợ CUDA phù hợp tại [pytorch.org](https://pytorch.org/get-started/locally/), sau đó cài các thư viện còn lại:

```powershell
pip install -r requirements.txt
```

## Quy trình sử dụng

### 1. Tải và chuẩn bị dữ liệu (~905 MB)

```powershell
python scripts/prepare_data.py
```

Tùy chọn hữu ích:
- Dùng tên lớp tiếng Việt trong `configs/dataset.yaml`:
  ```powershell
  python scripts/prepare_data.py --lang vn
  ```
- Chỉ đồng bộ lại `configs/dataset.yaml` và kiểm tra số lượng ảnh/nhãn khi dữ liệu đã giải nén sẵn:
  ```powershell
  python scripts/prepare_data.py --skip-extract
  ```

### 2. Huấn luyện mô hình

```powershell
python scripts/train.py --model yolo11n.pt --epochs 50 --imgsz 640 --batch 8
```

Kết quả huấn luyện (`best.pt`, `last.pt`, biểu đồ loss/mAP) được lưu trong `runs/detect/vn_traffic_sign/`.

### 3. Đánh giá mô hình

```powershell
python scripts/evaluate.py --split test
```

### 4. Dự đoán (ảnh / thư mục / video / webcam)

```powershell
python scripts/predict.py --source "path/to/image.jpg"
```

Hoặc chạy thử với webcam (`--source 0`):

```powershell
python scripts/predict.py --source 0 --show
```

Nếu đã chạy `prepare_data.py` (có `data/classid.csv`), script sẽ in cả tên tiếng Anh và tiếng Việt của biển báo phát hiện được.

## Gợi ý cho GPU RTX 3050 Laptop (4GB VRAM) trên Windows

- Khởi đầu với `yolo11n.pt` (hoặc `yolov8n.pt`) cùng `--batch 8 --imgsz 640`. Nếu gặp lỗi thiếu VRAM (`CUDA out of memory`), giảm xuống `--batch 4`.
- Giữ `--workers 2` (mặc định của `train.py`) để ổn định DataLoader trên Windows.
- Có thể thử `yolo11s.pt` với `--batch 4` sau khi đã kiểm tra pipeline chạy ổn định với bản `n`.
