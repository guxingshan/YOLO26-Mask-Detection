# -*- coding: utf-8 -*-
"""数据集配置解析、完整性检查与统计。"""
from collections import Counter
from pathlib import Path

import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def labels_dir_of(img_dir: Path) -> Path:
    """images/train -> labels/train，保持相对层级不变。"""
    parts = list(img_dir.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            parts[i] = "labels"
            return Path(*parts)
    return img_dir.parent.parent / "labels" / img_dir.name


def load_data_yaml(data_yaml) -> dict:
    p = Path(data_yaml).resolve()
    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = (p.parent / str(cfg.get("path", "."))).resolve()
    cfg["_base"] = base
    return cfg


def split_dirs(cfg) -> dict:
    base = cfg["_base"]
    return {k: (base / str(cfg[k])) for k in ("train", "val", "test") if cfg.get(k)}


def scan_split(img_dir: Path) -> dict:
    """统计一个划分的图像、标签、缺失、空标签与类别分布。"""
    images = sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in IMG_EXT) if img_dir.is_dir() else []
    lbl_dir = labels_dir_of(img_dir)
    missing, empty = [], []
    cls_counter = Counter()

    for img in images:
        lbl = lbl_dir / f"{img.stem}.txt"
        if not lbl.is_file():
            missing.append(img.name)
            continue
        lines = [ln for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            empty.append(img.name)
        for ln in lines:
            parts = ln.split()
            if parts:
                cls_counter[int(float(parts[0]))] += 1

    return {
        "images": len(images),
        "labels": len(images) - len(missing),
        "missing": missing,
        "empty": empty,
        "instances": dict(cls_counter),
    }


def resolve_data_yaml(data_yaml, out_dir=None) -> Path:
    """把 data.yaml 中的相对 path 展开为绝对路径，另存一份供 ultralytics 使用。

    ultralytics 会把相对 path 解释为全局 datasets 目录，而不是 yaml 所在目录，
    因此必须先把 path 固定成绝对路径。
    """
    cfg = load_data_yaml(data_yaml)
    payload = {k: v for k, v in cfg.items() if not k.startswith("_")}
    payload["path"] = str(cfg["_base"])

    target = Path(out_dir) if out_dir else Path(data_yaml).resolve().parent.parent / "runs"
    target.mkdir(parents=True, exist_ok=True)
    out = target / "_data_abs.yaml"
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, allow_unicode=True, sort_keys=False)
    return out


def check_dataset(data_yaml, verbose=True) -> dict:
    cfg = load_data_yaml(data_yaml)
    names = cfg.get("names", {})
    if verbose:
        print(f"[数据集] 配置: {data_yaml}")
        print(f"[数据集] 根目录: {cfg['_base']}")
        print(f"[数据集] 类别({cfg.get('nc')}): {names}")

    summary = {}
    for split, d in split_dirs(cfg).items():
        s = scan_split(d)
        summary[split] = s
        if verbose:
            print(f"[{split:5s}] 图像 {s['images']:5d} | 标签 {s['labels']:5d} | "
                  f"缺标签 {len(s['missing']):3d} | 空标签 {len(s['empty']):3d} | 目标 {s['instances']}")
            if s["missing"][:5]:
                print(f"         缺标签示例: {s['missing'][:5]}")

    train_n = summary.get("train", {}).get("images", 0)
    val_n = summary.get("val", {}).get("images", 0)
    if verbose:
        if train_n == 0:
            print("\n[提示] 训练集为空：先运行 `python main.py synth` 生成演示数据，或放入实拍数据。")
        if val_n == 0:
            print("[提示] 验证集为空：训练后无法自动评估。")
    return summary
