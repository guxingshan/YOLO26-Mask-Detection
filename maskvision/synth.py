# -*- coding: utf-8 -*-
"""合成样例数据集与演示视频。

用途：在没有实拍数据时，生成结构正确的人脸口罩样例，用于打通
“数据 → 训练 → 推理 → 视频”全流程；真实作业演示时应替换为实拍数据。
"""
import random
from pathlib import Path

import cv2
import numpy as np

W, H = 640, 480
SKIN_TONES = [(140, 170, 200), (120, 150, 178), (158, 186, 214), (104, 130, 158)]  # BGR 肤色
MASK_COLORS = [(180, 90, 60), (200, 120, 80), (150, 80, 70), (215, 215, 215)]   # BGR


def _background(rng):
    """浅灰蓝竖向渐变背景，接近室内墙面。"""
    top = (rng.randint(150, 180), rng.randint(160, 190), rng.randint(170, 200))
    bottom = tuple(max(40, c - rng.randint(40, 70)) for c in top)
    chans = [np.linspace(top[i], bottom[i], H).astype(np.uint8)[:, None] for i in range(3)]
    grad = cv2.merge([np.repeat(c, W, axis=1) for c in chans])
    noise = np.random.randint(0, 6, (H, W, 3), dtype=np.uint8)
    return cv2.add(grad, noise)


def _draw_face(img, cx, cy, rw, rh, skin, masked, rng):
    """画一张简笔人脸：椭圆脸 + 眼睛 + 口罩或嘴。"""
    cv2.ellipse(img, (cx, cy), (rw, rh), 0, 0, 360, skin, -1)
    # 头发
    cv2.ellipse(img, (cx, cy - int(rh * 0.75)), (int(rw * 1.02), int(rh * 0.42)),
                0, 180, 360, (40, 40, 45), -1)
    # 眼睛
    eye_dx, eye_y = int(rw * 0.42), cy - int(rh * 0.18)
    for sx in (-1, 1):
        cv2.circle(img, (cx + sx * eye_dx, eye_y), max(3, int(rw * 0.09)), (255, 255, 255), -1)
        cv2.circle(img, (cx + sx * eye_dx, eye_y), max(2, int(rw * 0.045)), (30, 30, 30), -1)

    if masked:
        color = rng.choice(MASK_COLORS)
        cy2 = cy + int(rh * 0.30)
        cv2.ellipse(img, (cx, cy2), (int(rw * 0.92), int(rh * 0.52)),
                    0, 0, 180, color, -1)
        # 口罩褶皱
        for k in range(1, 3):
            y = cy2 - int(rh * 0.12) + k * int(rh * 0.16)
            cv2.line(img, (cx - int(rw * 0.7), y), (cx + int(rw * 0.7), y), (110, 110, 110), 1)
    else:
        cv2.ellipse(img, (cx, cy + int(rh * 0.45)), (int(rw * 0.34), int(rh * 0.14)),
                    0, 0, 360, (60, 60, 210), -1)


def synth_frame(rng, n_faces=None):
    """生成一帧图像与标签框。返回 (img, [(cls, x1, y1, x2, y2)])。"""
    img = _background(rng)
    labels = []
    n = n_faces if n_faces is not None else rng.randint(1, 3)
    occupied = []

    for _ in range(n):
        for _try in range(20):
            rw = rng.randint(45, 80)
            rh = int(rw * rng.uniform(1.15, 1.35))
            cx = rng.randint(rw + 8, W - rw - 8)
            cy = rng.randint(rh + 8, H - rh - 8)
            box = (cx - rw - 6, cy - rh - 6, cx + rw + 6, cy + rh + 6)
            if all(not (box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3])
                   for b in occupied):
                occupied.append(box)
                skin = rng.choice(SKIN_TONES)
                masked = rng.random() < 0.5
                _draw_face(img, cx, cy, rw, rh, skin, masked, rng)
                labels.append((0 if masked else 1, *box))
                break
    return img, labels


def _write_label(path: Path, labels):
    lines = []
    for cls, x1, y1, x2, y2 in labels:
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W - 1, x2), min(H - 1, y2)
        cx = (x1 + x2) / 2 / W
        cy = (y1 + y2) / 2 / H
        bw = (x2 - x1) / W
        bh = (y2 - y1) / H
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    path.write_text("\n".join(lines), encoding="utf-8")


def make_dataset(root, n_train=240, n_val=60, n_test=30, seed=42):
    """生成 YOLO 标准结构的样例数据集。"""
    root = Path(root)
    rng = random.Random(seed)
    counts = {}
    for split, n in (("train", n_train), ("val", n_val), ("test", n_test)):
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            img, labels = synth_frame(rng)
            stem = f"{split}_{i:04d}"
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            _write_label(lbl_dir / f"{stem}.txt", labels)
        counts[split] = n
        print(f"[合成] {split}: {n} 张 -> {img_dir}")
    print(f"[合成] 完成，共 {sum(counts.values())} 张")
    return counts


def make_demo_video(path, frames=240, seed=7):
    """生成一段人脸左右移动的演示视频。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H))

    people = []
    positions = [(150, 195), (320, 265), (492, 205)]
    for x, y in positions:
        people.append({
            "phase": rng.uniform(0, 6.28),
            "speed": rng.uniform(0.02, 0.04),
            "amp": rng.randint(18, 38),
            "base_x": x,
            "y": y,
            "rw": rng.randint(44, 58),
            "skin": rng.choice(SKIN_TONES),
            "masked": rng.random() < 0.5,
        })

    for f in range(frames):
        img = _background(rng)
        for p in people:
            rh = int(p["rw"] * 1.25)
            cx = int(p["base_x"] + p["amp"] * np.sin(f * p["speed"] + p["phase"]))
            cx = max(p["rw"] + 10, min(W - p["rw"] - 10, cx))
            cy = p["y"]
            _draw_face(img, cx, cy, p["rw"], rh, p["skin"], p["masked"], rng)
        writer.write(img)
    writer.release()
    print(f"[视频] 演示素材 -> {path}（{frames} 帧）")
    return path
