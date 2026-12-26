# -*- coding: utf-8 -*-
"""训练与评估封装。"""
from pathlib import Path

from .dataset import resolve_data_yaml
from .model import build_model, resolve_model_name


def train(cfg, data=None, model=None, epochs=None, imgsz=None, batch=None, name=None):
    """训练模型，返回 best.pt 路径。"""
    data = str(resolve_data_yaml(data or cfg["data"]))
    model_name = resolve_model_name(model or cfg["model"])
    net = build_model(model_name)

    results = net.train(
        data=str(Path(data).resolve()),
        epochs=epochs or cfg["epochs"],
        imgsz=imgsz or cfg["imgsz"],
        batch=batch or cfg["batch"],
        device=cfg.get("device") or None,
        workers=cfg.get("workers", 0),
        patience=cfg.get("patience", 15),
        project=cfg.get("project"),
        name=name or cfg.get("name", "mask"),
        exist_ok=True,
        pretrained=True,
        plots=True,
        val=True,
        verbose=True,
    )
    best = Path(results.save_dir) / "weights" / "best.pt"
    print(f"\n[训练完成] 结果目录 {results.save_dir}")
    print(f"[训练完成] 最优权重 {best}  存在={best.is_file()}")
    return best


def evaluate(weights, data, split="val"):
    """在指定划分上评估，返回指标字典。"""
    from ultralytics import YOLO

    metrics = YOLO(str(weights)).val(data=str(resolve_data_yaml(data)), split=split,
                                     batch=4, workers=0, plots=True)
    box = metrics.box
    result = {
        "precision": float(box.mp),
        "recall": float(box.mr),
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "per_class_ap50": {metrics.names[int(i)]: round(float(v), 4)
                           for i, v in enumerate(box.ap50)},
    }
    print(f"[评估] P={result['precision']:.4f} R={result['recall']:.4f} "
          f"mAP50={result['map50']:.4f} mAP50-95={result['map50_95']:.4f}")
    print(f"[评估] 各类 AP50: {result['per_class_ap50']}")
    return result
