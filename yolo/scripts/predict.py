"""Dự đoán YOLO (ảnh/thư mục/video/webcam): nhãn tiếng Việt, chống chồng nhãn, tiling, ByteTrack + Vote và phát 1x real-time."""

from __future__ import annotations

import argparse
import csv
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.ops import batched_nms, nms
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMGSZ, IOU, TILE_SIZE, OVERLAP, VOTE_WINDOW, MIN_HITS = 640, 0.45, 640, 0.2, 15, 2
FONT_PATH = Path("C:/Windows/Fonts/arial.ttf")


def load_names(csv_path: Path, fallback: dict[int, str]) -> dict[int, str]:
    if not csv_path.is_file():
        return fallback
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        return {int(r["ID"]): r["classes-vn"].strip() for r in csv.DictReader(f)}


def predict_frame(
    model: YOLO, img_bgr: np.ndarray, imgsz: int = IMGSZ, conf: float = 0.25,
    iou: float = IOU, device: str = "0", tile: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dự đoán 1 khung hình BGR; bật `tile=True` để cắt ô chồng lấn (batch 1 lần trên GPU)."""
    h, w = img_bgr.shape[:2]
    patches = [(0, 0, img_bgr)]
    if tile and (h > TILE_SIZE or w > TILE_SIZE):
        step = max(1, int(TILE_SIZE * (1 - OVERLAP)))
        ys = sorted({*range(0, max(1, h - TILE_SIZE), step), max(0, h - TILE_SIZE)})
        xs = sorted({*range(0, max(1, w - TILE_SIZE), step), max(0, w - TILE_SIZE)})
        patches += [(x, y, img_bgr[y : y + TILE_SIZE, x : x + TILE_SIZE]) for y in ys for x in xs]

    res_list = model.predict([p for _, _, p in patches], imgsz=imgsz, conf=conf, iou=iou, device=device, half=(device != "cpu"), verbose=False)
    bs, ss, cs = [], [], []
    for (ox, oy, _), r in zip(patches, res_list):
        if r.boxes is not None and len(r.boxes):
            b = r.boxes.xyxy.cpu()
            b[:, [0, 2]] += ox; b[:, [1, 3]] += oy
            bs.append(b); ss.append(r.boxes.conf.cpu()); cs.append(r.boxes.cls.cpu().to(torch.int64))
    if not bs:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64)

    boxes, scores, labels = torch.cat(bs), torch.cat(ss), torch.cat(cs)
    if len(patches) > 1:
        k = batched_nms(boxes, scores, labels, iou)
        boxes, scores, labels = boxes[k], scores[k], labels[k]
    return boxes.numpy(), scores.numpy(), labels.numpy()


def dedup(boxes, scores, labels, ids=None, iou: float = 0.5):
    if len(boxes) <= 1:
        return boxes, scores, labels, ids
    k = nms(torch.as_tensor(boxes, dtype=torch.float32), torch.as_tensor(scores, dtype=torch.float32), iou).numpy()
    return boxes[k], scores[k], labels[k], (ids[k] if ids is not None else None)


def draw_frame(img: np.ndarray, dets, names: dict[int, str], font, hud: str = "") -> np.ndarray:
    boxes, scores, labels, ids = dets
    out = img.copy()
    h, w = out.shape[:2]
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 220, 0), 2)
    if len(boxes) == 0 and not hud:
        return out

    pil = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    placed: list[tuple[int, int, int, int]] = []
    for i in sorted(range(len(boxes)), key=lambda idx: boxes[idx][1]):
        x1, y1, _, y2 = map(int, boxes[i])
        tid = f"#{int(ids[i])} " if ids is not None and ids[i] >= 0 else ""
        text = f"{tid}{names.get(int(labels[i]), labels[i])} {scores[i]:.0%}"
        tb = draw.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0] + 8, tb[3] - tb[1] + 6
        lx1, ly1 = max(0, min(x1, w - tw)), max(0, y1 - th - 2)
        rect, step = (lx1, ly1, lx1 + tw, ly1 + th), -(th + 3)
        for _ in range(10):
            if not any(not (rect[2] <= r[0] or rect[0] >= r[2] or rect[3] <= r[1] or rect[1] >= r[3]) for r in placed):
                break
            ny1 = rect[1] + step
            if ny1 < 0:
                step, ny1 = th + 3, min(h - th, y2 + 2)
            elif ny1 + th > h:
                break
            rect = (lx1, ny1, lx1 + tw, ny1 + th)
        placed.append(rect)
        draw.rectangle(rect, fill=(0, 140, 0))
        draw.text((rect[0] + 4, rect[1] + 2), text, font=font, fill=(255, 255, 255))

    if hud:
        tb = draw.textbbox((0, 0), hud, font=font)
        draw.rectangle((8, 8, tb[2] + 20, tb[3] + 18), fill=(0, 0, 0))
        draw.text((14, 12), hud, font=font, fill=(255, 230, 0))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def run_video(model: YOLO, source: int | str, names: dict[int, str], out_dir: Path, device: str, args) -> None:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Không mở được nguồn video/webcam: {source}")

    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if w <= 0 or h <= 0:
        cap.release()
        raise SystemExit(f"Không đọc được kích thước khung hình hợp lệ ({w}x{h}) từ {source}")
    raw_fps = cap.get(cv2.CAP_PROP_FPS)
    src_fps = raw_fps if (raw_fps and 1.0 <= raw_fps <= 240.0) else 30.0
    out_path = out_dir / (f"{Path(str(source)).stem}_pred.mp4" if isinstance(source, str) else "webcam_pred.mp4")
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))
    if not writer.isOpened():
        cap.release()
        raise SystemExit(f"Không khởi tạo được VideoWriter tại {out_path}")
    font = ImageFont.truetype(str(FONT_PATH), max(16, int(h * 0.02))) if FONT_PATH.is_file() else ImageFont.load_default()
    votes: dict[int, deque[tuple[int, float]]] = defaultdict(lambda: deque(maxlen=VOTE_WINDOW))
    last_seen: dict[int, int] = {}
    detect_step = 0
    empty = (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64), None)

    def detect(frame: np.ndarray):
        nonlocal detect_step
        detect_step += 1
        if args.tile:
            return dedup(*predict_frame(model, frame, IMGSZ, args.conf, IOU, device, tile=True))
        r = model.track(frame, imgsz=IMGSZ, conf=args.conf, iou=IOU, device=device, half=(device != "cpu"), persist=True, tracker="bytetrack.yaml", verbose=False)[0]
        if r.boxes is None or not len(r.boxes):
            return empty
        rb, rs, rc = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)
        rid = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else np.full(len(rb), -1)
        out_rows = []
        for box, sc, cid, tid in zip(rb, rs, rc, rid):
            if tid >= 0:
                last_seen[tid] = detect_step
                votes[tid].append((int(cid), float(sc)))
                if len(votes[tid]) < MIN_HITS:
                    continue
                tot = defaultdict(float)
                for c, s in votes[tid]:
                    tot[c] += s
                cid = max(tot, key=tot.get)
            out_rows.append((box, sc, cid, tid))
        # Giải phóng track ID cũ tránh memory leak trên video/stream chạy dài.
        if detect_step % (VOTE_WINDOW * 4) == 0:
            stale = [t for t, seen in last_seen.items() if detect_step - seen > VOTE_WINDOW * 4]
            for t in stale:
                last_seen.pop(t, None)
                votes.pop(t, None)
        if not out_rows:
            return empty
        b, s, c, i = zip(*out_rows)
        return dedup(np.array(b), np.array(s), np.array(c), np.array(i))

    lock, stop_evt = threading.Lock(), threading.Event()
    state = {"frame": None, "frame_seq": 0, "dets": empty, "inf_fps": 0.0}

    def worker():
        last_seq = 0
        while not stop_evt.is_set():
            with lock:
                frm, seq = state["frame"], state["frame_seq"]
            if frm is None or seq == last_seq:
                time.sleep(0.002); continue
            last_seq, t0 = seq, time.perf_counter()
            try:
                dets = detect(frm)
            except Exception as exc:
                print(f"[WARN] Lỗi suy luận frame #{seq}: {exc}")
                continue
            fps = 1.0 / max(time.perf_counter() - t0, 1e-6)
            with lock:
                state["dets"], state["inf_fps"] = dets, (fps if state["inf_fps"] == 0 else 0.85 * state["inf_fps"] + 0.15 * fps)

    th = threading.Thread(target=worker, daemon=True) if args.show else None
    if th:
        th.start()

    is_stream = isinstance(source, str) and source.startswith(("rtsp://", "rtmp://", "http://", "https://"))
    is_file = isinstance(source, str) and not is_stream
    t_start, cur_idx, n_frames = time.perf_counter(), 0, 0
    try:
        while True:
            if args.show and is_file:
                target = int((time.perf_counter() - t_start) * src_fps)
                while cur_idx < target and cap.grab():
                    cur_idx += 1
            ok, frame = cap.read()
            if not ok:
                break
            cur_idx += 1; n_frames += 1

            if args.show:
                with lock:
                    state["frame"] = frame
                    state["frame_seq"] = n_frames
                    dets, inf_fps = state["dets"], state["inf_fps"]
                hud = f"Video: {src_fps:.0f} FPS | Model: {inf_fps:.1f} FPS"
            else:
                t0 = time.perf_counter()
                dets = detect(frame)
                fps = 1.0 / max(time.perf_counter() - t0, 1e-6)
                state["inf_fps"] = fps if n_frames == 1 else 0.9 * state["inf_fps"] + 0.1 * fps
                hud = f"Model: {state['inf_fps']:.1f} FPS"

            vis = draw_frame(frame, dets, names, font, hud)
            writer.write(vis)
            if args.show:
                disp = cv2.resize(vis, (1280, int(1280 * h / w))) if w > 1280 else vis
                cv2.imshow("Traffic Sign Real-Time (q de thoat)", disp)
                wait_ms = max(1, int((cur_idx / src_fps - (time.perf_counter() - t_start)) * 1000)) if is_file else 1
                if cv2.waitKey(wait_ms) & 0xFF == ord("q"):
                    break
    finally:
        stop_evt.set()
        if th:
            th.join(timeout=1.0)
        cap.release(); writer.release(); cv2.destroyAllWindows()
    print(f"Xong {n_frames} frames | Model FPS: {state['inf_fps']:.1f} | Lưu tại: {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Dự đoán YOLO (ảnh / thư mục / video real-time / tiling).")
    p.add_argument("--source", required=True, help="Ảnh, thư mục ảnh, file video hoặc '0' cho webcam.")
    p.add_argument("--weights", default=str(ROOT / "best.pt"))
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--tile", action="store_true", help="Bật tiling cho ảnh/video độ phân giải cao.")
    p.add_argument("--show", action="store_true", help="Hiển thị cửa sổ kết quả.")
    args = p.parse_args()

    if not (0.0 < args.conf < 1.0):
        raise SystemExit(f"--conf phải nằm trong (0, 1), nhận được {args.conf}")
    if not Path(args.weights).is_file():
        raise SystemExit(f"Không tìm thấy weights: {args.weights}")

    device = "0" if torch.cuda.is_available() else "cpu"
    model = YOLO(args.weights)
    names = load_names(ROOT / "data" / "classid.csv", model.names)
    out_dir = ROOT / "runs" / "predict"

    if args.source.isdigit() or Path(args.source).suffix.lower() in VIDEO_EXTS or args.source.startswith(("rtsp://", "rtmp://", "http://", "https://")):
        run_video(model, int(args.source) if args.source.isdigit() else args.source, names, out_dir, device, args)
        return

    src = Path(args.source)
    if not src.exists():
        raise SystemExit(f"Không tìm thấy nguồn ảnh: {src}")
    imgs = sorted(x for x in src.iterdir() if x.is_file() and x.suffix.lower() in IMG_EXTS) if src.is_dir() else [src]
    if not imgs:
        raise SystemExit(f"Không có file ảnh hợp lệ trong {src}")
    out_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype(str(FONT_PATH), 18) if FONT_PATH.is_file() else ImageFont.load_default()
    for img_p in imgs:
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        dets = dedup(*predict_frame(model, img, IMGSZ, args.conf, IOU, device, args.tile))
        vis = draw_frame(img, dets, names, font)
        cv2.imwrite(str(out_dir / img_p.name), vis)
        if args.show:
            cv2.imshow(img_p.name, vis); cv2.waitKey(0)
        print(f"[{img_p.name}] {len(dets[0])} dets: " + (", ".join(f"{names.get(int(c), c)}({s:.0%})" for c, s in zip(dets[2], dets[1])) or "none"))
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
