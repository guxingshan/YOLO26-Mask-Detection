# -*- coding: utf-8 -*-
"""
检测程序（模块四 + 模块五）
--------------------------
模块四：视频推理与检测  -> ModelRunner.infer()
模块五：结果可视化与保存 -> draw_frame() / VideoWriter

用法：
    python detect.py --source 0                       # 摄像头
    python detect.py --source test.mp4 --show         # 视频 + 实时显示
    python detect.py --source test.mp4 --conf 0.5     # 指定置信度阈值
    python detect.py --source imgs/ --save-img        # 批量图片

快捷键（显示窗口内）：q 退出，s 保存当前帧
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# 类别配色（B, G, R）：戴口罩=绿，未戴=红
COLORS = {0: (80, 200, 80), 1: (60, 60, 235)}
DEFAULT_COLOR = (255, 180, 0)


def draw_frame(frame, boxes, names, counts, fps=None):
    """模块五核心：绘制检测框、类别标签、置信度与顶部统计。"""
    h, w = frame.shape[:2]
    scale = max(1.0, w / 1280)

    for (x1, y1, x2, y2), cls_id, conf in boxes:
        color = COLORS.get(cls_id, DEFAULT_COLOR)
        label = f"{names.get(cls_id, str(cls_id))} {conf:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, max(2, int(2 * scale)))

        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, 2)
        ty = y1 - th - base if y1 - th - base > 0 else y1 + th + base
        cv2.rectangle(frame, (x1, ty - th - base), (x1 + tw, ty + base), color, -1)
        cv2.putText(frame, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6 * scale, (255, 255, 255), max(1, int(2 * scale)), cv2.LINE_AA)

    # 顶部统计条
    mask_on, mask_off = counts.get(0, 0), counts.get(1, 0)
    bar = f"People: {mask_on + mask_off}  WithMask: {mask_on}  NoMask: {mask_off}"
    if fps is not None:
        bar += f"  FPS: {fps:.1f}"
    cv2.rectangle(frame, (0, 0), (w, int(38 * scale)), (0, 0, 0), -1)
    cv2.putText(frame, bar, (int(10 * scale), int(26 * scale)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, (255, 255, 255),
                max(1, int(2 * scale)), cv2.LINE_AA)
    return frame


class ModelRunner:
    """模块四：把 ultralytics 的推理结果整理成本程序需要的结构。"""

    def __init__(self, weight, conf=0.5, iou=0.45, imgsz=640, device=""):
        from ultralytics import YOLO

        self.model = YOLO(str(weight))
        self.conf, self.iou, self.imgsz = conf, iou, imgsz
        self.device = device or None
        self.names = {int(k): v for k, v in self.model.names.items()}

    def infer(self, frame):
        results = self.model.predict(
            source=frame, conf=self.conf, iou=self.iou,
            imgsz=self.imgsz, device=self.device, verbose=False,
        )
        boxes, counts = [], {}
        r = results[0]
        if r.boxes is not None:
            xyxy = r.boxes.xyxy.cpu().numpy().astype(int)
            cls = r.boxes.cls.cpu().numpy().astype(int)
            conf = r.boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), c, p in zip(xyxy, cls, conf):
                boxes.append(((int(x1), int(y1), int(x2), int(y2)), int(c), float(p)))
                counts[int(c)] = counts.get(int(c), 0) + 1
        return boxes, counts


def open_source(source: str):
    """返回 (capture 或 None, 图片列表, 标签说明)。"""
    if source.isdigit():
        cap = cv2.VideoCapture(int(source), cv2.CAP_DSHOW)
        return cap, [], f"camera {source}"
    p = Path(source)
    if p.is_dir():
        return None, sorted(q for q in p.rglob("*") if q.suffix.lower() in IMG_EXT), p.name
    if p.suffix.lower() in IMG_EXT:
        return None, [p], p.name
    if not p.is_file():
        sys.exit(f"[错误] 输入源不存在: {source}")
    return cv2.VideoCapture(str(p)), [], p.name


def main():
    ap = argparse.ArgumentParser(description="YOLO26 人脸口罩佩戴检测 —— 视频推理")
    ap.add_argument("--weights", default=str(ROOT / "runs" / "train" / "mask_yolo26n" / "weights" / "best.pt"))
    ap.add_argument("--source", default="0", help="摄像头编号 / 视频 / 图片 / 目录")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="")
    ap.add_argument("--no-show", action="store_true", help="不弹窗（后台批量处理）")
    ap.add_argument("--no-save", action="store_true", help="不保存结果")
    ap.add_argument("--out", default=str(ROOT / "runs" / "detect"))
    args = ap.parse_args()

    w = Path(args.weights)
    if not w.is_file():
        sys.exit(f"[错误] 找不到权重 {w}\n       请先运行 python train.py 完成训练。")

    runner = ModelRunner(w, args.conf, args.iou, args.imgsz, args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap, images, tag = open_source(args.source)
    show = not args.no_show
    stamp = time.strftime("%Y%m%d_%H%M%S")

    # ---------- 图片 / 目录 ----------
    if images:
        for img_path in images:
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"[跳过] 读取失败: {img_path}")
                continue
            boxes, counts = runner.infer(img)
            frame = draw_frame(img, boxes, runner.names, counts)
            if not args.no_save:
                dst = out_dir / f"{img_path.stem}_{stamp}.jpg"
                cv2.imwrite(str(dst), frame)
                print(f"[保存] {dst}  目标 {len(boxes)} 个 {counts}")
            if show:
                cv2.imshow("Mask Detection", frame)
                if cv2.waitKey(0) & 0xFF == ord("q"):
                    break
        if show:
            cv2.destroyAllWindows()
        return

    # ---------- 视频 / 摄像头 ----------
    if cap is None or not cap.isOpened():
        sys.exit("[错误] 无法打开视频源（摄像头被占用或路径无效）")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or -1
    writer = None
    if not args.no_save and width and height:
        dst = out_dir / f"{Path(str(tag)).stem if tag else 'camera'}_{stamp}.mp4"
        writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (width, height))
        print(f"[输出] 结果视频 -> {dst}")

    # 先预热模型，避免首帧包含 CUDA 初始化时间导致 FPS 显示异常。
    warm = np.zeros((args.imgsz, args.imgsz, 3), dtype=np.uint8)
    for _ in range(2):
        runner.infer(warm)
    idx, t_prev, fps_now = 0, time.time(), 0.0
    print(f"[开始] 源={tag} 分辨率={width}x{height} fps={fps_in:.1f} 帧数={total}")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        boxes, counts = runner.infer(frame)
        now = time.time()
        instant = 1.0 / max(now - t_prev, 1e-6)
        fps_now = instant if fps_now == 0.0 else 0.9 * fps_now + 0.1 * instant
        t_prev = now
        frame = draw_frame(frame, boxes, runner.names, counts, fps_now)

        if writer is not None:
            writer.write(frame)
        if show:
            cv2.imshow("Mask Detection", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                shot = out_dir / f"shot_{idx}_{stamp}.jpg"
                cv2.imwrite(str(shot), frame)
                print(f"[截图] {shot}")
        if idx % 30 == 0:
            done = f"{idx}/{total}" if total > 0 else str(idx)
            print(f"  帧 {done} | 目标 {len(boxes)} {counts} | {fps_now:.1f} FPS")

    cap.release()
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()
    print(f"[结束] 共处理 {idx} 帧")


if __name__ == "__main__":
    main()
