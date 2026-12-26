# -*- coding: utf-8 -*-
"""模型选择与版本自适应。

YOLO26 自 ultralytics 8.4.0 起提供；低版本环境自动回退到 yolo11n，
保证同一套代码在新旧机器上都能跑通。
"""
import ultralytics

MIN_YOLO26 = (8, 4, 0)
FALLBACK = "yolo11n.pt"


def version_tuple():
    parts = []
    for x in ultralytics.__version__.split(".")[:3]:
        digits = "".join(ch for ch in x if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def supports_yolo26():
    return version_tuple() >= MIN_YOLO26


def resolve_model_name(name):
    """返回实际可用的模型名，并给出说明。"""
    want26 = str(name).lower().startswith("yolo26")
    if want26 and not supports_yolo26():
        print(f"[模型] 当前 ultralytics {ultralytics.__version__} 不支持 YOLO26（需 ≥ 8.4.0），"
              f"已回退 {FALLBACK}")
        print("[模型] 需要 YOLO26 时执行：pip install -U ultralytics")
        return FALLBACK
    print(f"[模型] ultralytics {ultralytics.__version__} | 使用 {name}")
    return name


def build_model(name, weights=None):
    """加载模型：weights 优先，否则按模型名加载预训练权重。"""
    from ultralytics import YOLO

    target = resolve_model_name(weights or name)
    return YOLO(target)
