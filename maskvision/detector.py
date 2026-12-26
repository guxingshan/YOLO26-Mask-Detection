# -*- coding: utf-8 -*-
"""推理封装：图片、视频、摄像头统一接口。"""
import time
from pathlib import Path

import cv2

from .visualizer import draw_frame

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class Detector:
    def __init__(self, weights, conf=0.5, iou=0.45, imgsz=640, device=None):
        from ultralytics import YOLO

        w = Path(weights)
        if not w.is_file():
            raise FileNotFoundError(
                f"权重不存在: {w}\n请先训练（python main.py train）或指定已有的 best.pt"
            )
        self.model = YOLO(str(w))
        self.names = {int(k): v for k, v in self.model.names.items()}
        self.conf, self.iou, self.imgsz = conf, iou, imgsz
        self.device = device or None

    def infer(self, frame):
        """返回 (boxes, counts)。boxes = [(坐标, 类别, 置信度)]"""
        r = self.model.predict(frame, conf=self.conf, iou=self.iou,
                               imgsz=self.imgsz, device=self.device, verbose=False)[0]
        boxes, counts = [], {}
        if r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.cpu().numpy().astype(int)
            cls = r.boxes.cls.cpu().numpy().astype(int)
            conf = r.boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), c, p in zip(xyxy, cls, conf):
                boxes.append(((int(x1), int(y1), int(x2), int(y2)), int(c), float(p)))
                counts[int(c)] = counts.get(int(c), 0) + 1
        return boxes, counts


def run_images(detector, paths, out_dir: Path, save=True, show=False):
    """批量处理图片。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            print(f"[跳过] 无法读取: {p}")
            continue
        boxes, counts = detector.infer(img)
        frame = draw_frame(img, boxes, detector.names, counts)
        if save:
            dst = out_dir / f"{Path(p).stem}_pred.jpg"
            cv2.imwrite(str(dst), frame)
            saved.append(dst)
            print(f"[保存] {dst}  目标{len(boxes)} {counts}")
        if show:
            cv2.imshow("MaskVision", frame)
            if cv2.waitKey(0) & 0xFF == ord("q"):
                break
    if show:
        cv2.destroyAllWindows()
    return saved


def run_video(detector, source, out_path: Path, show=False, save=True,
              max_frames=0, log_every=30):
    """处理视频文件或摄像头，返回统计信息。"""
    if str(source).isdigit():
        cap = cv2.VideoCapture(int(source), cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频源: {source}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or -1

    writer = None
    if save and w and h:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
        print(f"[输出] {out_path}")

    idx, t_prev, fps_now = 0, time.time(), 0.0
    peak = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        boxes, counts = detector.infer(frame)
        peak = max(peak, len(boxes))
        now = time.time()
        fps_now = 0.9 * fps_now + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now
        frame = draw_frame(frame, boxes, detector.names, counts, fps_now)

        if writer is not None:
            writer.write(frame)
        if show:
            cv2.imshow("MaskVision", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                shot = out_path.parent / f"shot_{idx}.jpg"
                cv2.imwrite(str(shot), frame)
        if log_every and idx % log_every == 0:
            done = f"{idx}/{total}" if total > 0 else str(idx)
            print(f"  帧 {done} | 目标 {len(boxes)} {counts} | {fps_now:.1f} FPS")
        if max_frames and idx >= max_frames:
            break

    cap.release()
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()
    print(f"[完成] 处理 {idx} 帧，单帧最多检出 {peak} 个目标")
    return {"frames": idx, "peak": peak, "fps": fps_in, "output": str(out_path) if save else None}
