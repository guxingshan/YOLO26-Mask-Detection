# -*- coding: utf-8 -*-
"""配置加载与默认参数。"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
DATASETS = ROOT / "datasets"

DEFAULT_CONFIG = {
    "model": "yolo26n.pt",
    "data": str(ROOT / "configs" / "mask.yaml"),
    "epochs": 30,
    "imgsz": 640,
    "batch": 16,
    "device": "",                     # 空 = 自动
    "workers": 0,                     # Windows 建议 0
    "patience": 15,
    "project": str(RUNS / "train"),
    "name": "mask_yolo26n",
    "conf": 0.5,
    "iou": 0.45,
    "classes": {0: "with_mask", 1: "without_mask"},
    "colors": {0: [80, 200, 80], 1: [60, 60, 235]},   # BGR
}


def load_config(path=None):
    """读取 yaml 配置，与默认值合并。"""
    cfg = dict(DEFAULT_CONFIG)
    if path:
        p = Path(path)
        if p.is_file():
            with open(p, "r", encoding="utf-8") as f:
                cfg.update(yaml.safe_load(f) or {})
        else:
            raise FileNotFoundError(f"配置文件不存在: {p}")
    return cfg
