# -*- coding: utf-8 -*-
"""检测结果可视化：检测框、类别标签、置信度与统计条。"""
import cv2

DEFAULT_COLORS = {0: (80, 200, 80), 1: (60, 60, 235)}
FALLBACK_COLOR = (0, 180, 255)


def draw_frame(frame, boxes, names, counts=None, fps=None, colors=None):
    """在帧上绘制检测结果。

    boxes: [(x1, y1, x2, y2), cls_id, conf]
    names: {cls_id: 类别名}
    """
    colors = colors or DEFAULT_COLORS
    h, w = frame.shape[:2]
    scale = max(1.0, w / 1280.0)
    thickness = max(2, int(2 * scale))

    for (x1, y1, x2, y2), cls_id, conf in boxes:
        color = tuple(colors.get(cls_id, FALLBACK_COLOR))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        label = f"{names.get(cls_id, str(cls_id))} {conf:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55 * scale, thickness)
        ty = y1 - th - base if y1 - th - base > 0 else y1 + th + base + 2
        cv2.rectangle(frame, (x1, ty - th - base), (x1 + tw + 4, ty + base), color, -1)
        cv2.putText(frame, label, (x1 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55 * scale, (255, 255, 255), thickness, cv2.LINE_AA)

    if counts is not None:
        counts = dict(counts)
        on = counts.get(0, 0)
        off = counts.get(1, 0)
        bar = f"People {on + off} | Mask {on} | NoMask {off}"
        if fps is not None:
            bar += f" | {fps:.1f} FPS"
        cv2.rectangle(frame, (0, 0), (w, int(34 * scale)), (0, 0, 0), -1)
        cv2.putText(frame, bar, (int(10 * scale), int(24 * scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65 * scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return frame
