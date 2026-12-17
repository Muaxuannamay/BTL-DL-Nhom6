"""Demo Faster R-CNN trên ảnh / thư mục / video / webcam (nhãn tiếng Việt, AMP FP16)."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from train import build_model

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FONT_PATH = Path(r"C:\Windows\Fonts\arialbd.ttf")


def load_vn_names(csv_path: Path) -> dict[int, str]:
    if not csv_path.is_file():
        return {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        return {int(r["ID"].strip()): r["classes-vn"].strip() for r in csv.DictReader(f)}


def _place_label_rect(
    x1: int, y1: int, y2: int, tw: int, th: int, w: int, h: int, placed: list[tuple[int, int, int, int]]
) -> tuple[int, int, int, int]:
    lx1, ly1 = max(0, min(x1, w - tw)), max(0, y1 - th - 2)
    rect, step = (lx1, ly1, lx1 + tw, ly1 + th), -(th + 3)
    for _ in range(8):
        overlaps = any(not (rect[2] <= r[0] or rect[0] >= r[2] or rect[3] <= r[1] or rect[1] >= r[3]) for r in placed)
        if not overlaps:
            break
        ny1 = rect[1] + step
        if ny1 < 0:
            step, ny1 = th + 3, min(h - th, y2 + 2)
        elif ny1 + th > h:
            break
        rect = (lx1, ny1, lx1 + tw, ny1 + th)
    return rect


def draw_frame(frame_bgr: np.ndarray, boxes, labels, scores, names: dict[int, str], font, hud: str = "") -> np.ndarray:
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), (5, 59, 246), 2)
    if len(boxes) == 0 and not hud:
        return out

    pil = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    placed: list[tuple[int, int, int, int]] = []
    for i in sorted(range(len(boxes)), key=lambda idx: boxes[idx][1]):
        x1, y1, _, y2 = map(int, boxes[i])
        text = f"{names.get(int(labels[i]), str(int(labels[i])))} {scores[i]:.0%}"
        tb = draw.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0] + 10, tb[3] - tb[1] + 6
        rect = _place_label_rect(x1, y1, y2, tw, th, w, h, placed)
        placed.append(rect)
        draw.rectangle(rect, fill=(246, 59, 5))
        draw.text((rect[0] + 5, rect[1] + 2), text, font=font, fill=(255, 255, 255))

    if hud:
        tb = draw.textbbox((0, 0), hud, font=font)
        draw.rectangle((10, 10, tb[2] + 24, tb[3] + 20), fill=(11, 15, 23))
        draw.rectangle((10, 10, 15, tb[3] + 20), fill=(246, 59, 5))
        draw.text((22, 14), hud, font=font, fill=(255, 250, 229))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


@torch.inference_mode()
def predict_frame(model, frame_bgr: np.ndarray, device: torch.device, conf: float):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).to(device=device, dtype=torch.float32) / 255.0
    with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
        out = model([tensor])[0]
    mask = out["scores"] >= conf
    return (
        out["boxes"][mask].cpu().numpy(),
        (out["labels"][mask] - 1).cpu().numpy(),
        out["scores"][mask].cpu().numpy(),
    )


def run_video(model, source: int | str, names: dict[int, str], out_dir: Path, device: torch.device, args) -> None:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Không mở được nguồn video/webcam: {source}")

    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out_path = out_dir / (f"{Path(str(source)).stem}_pred.mp4" if isinstance(source, str) else "webcam_pred.mp4")
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))
    font = ImageFont.truetype(str(FONT_PATH), max(16, int(h * 0.025))) if FONT_PATH.is_file() else ImageFont.load_default()

    n_frames, infer_sec = 0, 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            boxes, labels, scores = predict_frame(model, frame, device, args.conf)
            if device.type == "cuda":
                torch.cuda.synchronize()
            infer_sec += time.perf_counter() - t0
            n_frames += 1

            hud = f"Faster R-CNN  |  {n_frames / max(infer_sec, 1e-6):.1f} FPS  |  Biển báo: {len(boxes)}"
            vis = draw_frame(frame, boxes, labels, scores, names, font, hud)
            writer.write(vis)
            if args.show:
                disp = cv2.resize(vis, (1280, int(1280 * h / w))) if w > 1280 else vis
                cv2.imshow("Faster R-CNN Demo (nhan q de thoat)", disp)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()
    print(f"Xong {n_frames} frames | Avg FPS: {n_frames / max(infer_sec, 1e-6):.2f} | Lưu tại: {out_path}")


def _is_video_source(source: str) -> bool:
    return source.isdigit() or Path(source).suffix.lower() in VIDEO_EXTS or source.startswith("rtsp://")


def _run_images(model, src: Path, names: dict[int, str], out_dir: Path, device: torch.device, args) -> None:
    imgs = sorted(x for x in src.iterdir() if x.suffix.lower() in IMG_EXTS) if src.is_dir() else [src]
    out_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype(str(FONT_PATH), 18) if FONT_PATH.is_file() else ImageFont.load_default()
    for img_p in imgs:
        frame = cv2.imread(str(img_p))
        if frame is None:
            continue
        boxes, labels, scores = predict_frame(model, frame, device, args.conf)
        vis = draw_frame(frame, boxes, labels, scores, names, font)
        cv2.imwrite(str(out_dir / img_p.name), vis)
        if args.show:
            cv2.imshow(img_p.name, vis)
            cv2.waitKey(0)
        print(f"[{img_p.name}] {len(boxes)} biển: " + (", ".join(f"{names.get(int(c), c)} ({s:.0%})" for c, s in zip(labels, scores)) or "không có"))
    cv2.destroyAllWindows()


def main() -> None:
    p = argparse.ArgumentParser(description="Demo Faster R-CNN trên ảnh / thư mục / video / webcam.")
    p.add_argument("--source", required=True, help="Đường dẫn ảnh, thư mục ảnh, file video hoặc '0' cho webcam.")
    p.add_argument("--weights", type=Path, default=ROOT / "runs" / "frcnn_baseline" / "best.pt")
    p.add_argument("--conf", type=float, default=0.50)
    p.add_argument("--show", action="store_true", help="Mở cửa sổ xem trực tiếp (nhấn q để thoát).")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.weights, map_location=device, weights_only=False)
    model = build_model(small_anchors=ckpt.get("small_anchors", False), pretrained=False).to(device).eval()
    model.load_state_dict(ckpt["model"])

    names = load_vn_names(REPO / "yolo" / "data" / "classid.csv")
    out_dir = ROOT / "runs" / "predict"

    if _is_video_source(args.source):
        run_video(model, int(args.source) if args.source.isdigit() else args.source, names, out_dir, device, args)
        return
    _run_images(model, Path(args.source), names, out_dir, device, args)


if __name__ == "__main__":
    main()
