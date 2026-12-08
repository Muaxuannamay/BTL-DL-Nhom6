# Faster R-CNN — Phát hiện Biển báo Giao thông Việt Nam (Phân công 3)

Bản tối giản gồm 3 file (`dataset.py`, `train.py`, `compare.py`, tổng ~320 dòng) đủ toàn bộ yêu cầu đề bài: huấn luyện **Faster R-CNN (`ResNet50-FPN-v2`)**, ghi log **TensorBoard**, đánh giá COCO `mAP@0.5`, `mAP@0.5:0.95`, `mAP_small` và so sánh công bằng với **YOLOv8**.

## 1. Cài đặt môi trường (RTX 4060 8GB / Windows)

```powershell
D:\Python\python.exe -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r faster_rcnn/requirements.txt
pip install -r yolo/requirements.txt
```

## 2. Tải dữ liệu (dùng chung với nhánh YOLO)

```powershell
python yolo/scripts/prepare_data.py
```

## 3. Huấn luyện Faster R-CNN & xem TensorBoard

```powershell
# Baseline
python faster_rcnn/train.py --name frcnn_baseline --epochs 20 --batch 4

# Ablation: anchor nhỏ cho biển báo xa (< 32x32 px)
python faster_rcnn/train.py --name frcnn_small --epochs 20 --batch 4 --small-anchors

# Mở TensorBoard xem biểu đồ loss & mAP
tensorboard --logdir faster_rcnn/runs
```

## 4. Đánh giá trên tập `test` & so sánh với YOLOv8

```powershell
# Đánh giá riêng Faster R-CNN
python faster_rcnn/compare.py --frcnn-weights faster_rcnn/runs/frcnn_baseline/best.pt

# So sánh trực tiếp Faster R-CNN vs YOLOv8 (cùng tập test, cùng thước đo COCO)
python faster_rcnn/compare.py `
  --frcnn-weights faster_rcnn/runs/frcnn_baseline/best.pt `
  --yolo-weights yolo/runs/detect/vn_traffic_sign/weights/best.pt
```
