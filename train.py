# -*- coding: utf-8 -*-
"""
训练程序（模块一 + 模块二 + 模块三）
------------------------------------
模块一：数据集配置与加载  -> check_dataset()
模块二：YOLO26 模型训练   -> train()
模块三：模型验证与评估    -> validate()

用法：
    python train.py                          # 使用 data.yaml 中默认配置训练
    python train.py --epochs 100 --batch 16
    python train.py --model yolo11n.pt       # 环境不支持 YOLO26 时回退
    python train.py --check-only             # 只做数据集体检，不训练
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import yaml

# Windows 控制台中文输出
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data.yaml"
MIN_ULTRALYTICS = (8, 4, 0)          # YOLO26 自 8.4.0 起提供
FALLBACK_MODEL = "yolo11n.pt"        # 低版本环境的等价轻量模型


# ---------------------------------------------------------------- 模块一
def labels_dir_of(img_dir: Path) -> Path:
    """images/train -> labels/train，保持相对层级不变。"""
    parts = list(img_dir.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            parts[i] = "labels"
            return Path(*parts)
    return img_dir.parent.parent / "labels" / img_dir.name


def check_dataset(data_yaml: Path) -> dict:
    """检查数据集目录、图像与标签的配对情况、类别分布。"""
    with open(data_yaml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    base = (data_yaml.parent / str(cfg.get("path", "."))).resolve()
    splits = {k: (base / str(cfg[k])) for k in ("train", "val", "test") if cfg.get(k)}
    names = cfg.get("names", {})
    print(f"[数据集] 根目录: {base}")
    print(f"[数据集] 类别({cfg.get('nc')}): {names}")

    summary = {}
    for split, img_dir in splits.items():
        images = sorted(
            p for p in img_dir.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        ) if img_dir.is_dir() else []
        lbl_dir = labels_dir_of(img_dir)
        missing_lbl, empty_lbl = [], []
        cls_counter = Counter()

        for img in images:
            lbl = lbl_dir / f"{img.stem}.txt"
            if not lbl.is_file():
                missing_lbl.append(img.name)
                continue
            lines = [ln for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                empty_lbl.append(img.name)
            for ln in lines:
                cls_counter[int(float(ln.split()[0]))] += 1

        summary[split] = {
            "images": len(images),
            "labels": len(images) - len(missing_lbl),
            "missing": len(missing_lbl),
            "empty": len(empty_lbl),
            "instances": dict(cls_counter),
        }
        print(f"[{split:5s}] 图像 {len(images):5d} 张 | 标签 {len(images) - len(missing_lbl):5d} 个 "
              f"| 缺标签 {len(missing_lbl):3d} | 空标签 {len(empty_lbl):3d} | 目标框 {dict(cls_counter)}")
        if missing_lbl[:5]:
            print(f"        缺标签示例: {missing_lbl[:5]}")

    if summary.get("train", {}).get("images", 0) == 0:
        print("\n[警告] 训练集为空。请按 data.yaml 的目录约定放置训练图像与对应 .txt 标签。")
    if summary.get("val", {}).get("images", 0) == 0:
        print("[警告] 验证集为空。训练结束后将无法自动评估 best.pt。")
    return summary


# ---------------------------------------------------------------- 模块二
def train(args) -> Path:
    from ultralytics import YOLO

    model = YOLO(args.model)
    results = model.train(
        data=str(Path(args.data).resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device or None,
        workers=args.workers,
        project=str(ROOT / "runs" / "train"),
        name=args.name,
        exist_ok=True,
        patience=args.patience,
        pretrained=True,
        plots=True,
        verbose=True,
    )
    best = Path(results.save_dir) / "weights" / "best.pt"
    print(f"\n[训练完成] 结果目录: {results.save_dir}")
    print(f"[训练完成] 最优权重: {best}  (存在: {best.is_file()})")
    return best


# ---------------------------------------------------------------- 模块三
def validate(weight: Path, data_yaml: Path, split: str = "val") -> None:
    from ultralytics import YOLO

    print(f"\n[验证] 权重 {weight} | 数据 {data_yaml} | split={split}")
    metrics = YOLO(str(weight)).val(data=str(data_yaml), split=split, batch=4,
                                    device=None, workers=0, plots=True)
    box = metrics.box
    print(f"[验证] Precision : {box.mp:.4f}")
    print(f"[验证] Recall    : {box.mr:.4f}")
    print(f"[验证] mAP50     : {box.map50:.4f}")
    print(f"[验证] mAP50-95  : {box.map:.4f}")
    print(f"[验证] 各类别 AP50: {dict(zip(metrics.names.values(), [round(x, 4) for x in box.ap50]))}")


def ensure_ultralytics(model_name: str) -> str:
    """检查 ultralytics 版本是否满足所选模型。"""
    import ultralytics

    ver = tuple(int(x) for x in ultralytics.__version__.split(".")[:3])
    if model_name.startswith("yolo26") and ver < MIN_ULTRALYTICS:
        print(f"[环境] 当前 ultralytics {ultralytics.__version__} 不支持 YOLO26（需 ≥ 8.4.0）。")
        print(f"[环境] 已自动回退到 {FALLBACK_MODEL}；如需 YOLO26 请执行：pip install -U ultralytics")
        return FALLBACK_MODEL
    print(f"[环境] ultralytics {ultralytics.__version__} | 模型 {model_name}")
    return model_name


def parse_args():
    p = argparse.ArgumentParser(description="YOLO26 人脸口罩佩戴检测 —— 训练与评估")
    p.add_argument("--data", default=str(DEFAULT_DATA), help="数据集配置文件")
    p.add_argument("--model", default="yolo26n.pt", help="预训练权重")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--patience", type=int, default=30, help="早停轮数")
    p.add_argument("--workers", type=int, default=0, help="Windows 建议 0")
    p.add_argument("--device", default="", help="cpu / 0 / 空=自动")
    p.add_argument("--name", default="mask_yolo26n")
    p.add_argument("--check-only", action="store_true", help="只检查数据集")
    p.add_argument("--skip-val", action="store_true", help="训练后不单独验证")
    return p.parse_args()


def main():
    args = parse_args()
    data_yaml = Path(args.data)
    if not data_yaml.is_file():
        sys.exit(f"[错误] 找不到数据配置文件: {data_yaml}")

    check_dataset(data_yaml)
    if args.check_only:
        return

    args.model = ensure_ultralytics(args.model)
    best = train(args)
    if not args.skip_val and best.is_file():
        validate(best, data_yaml)


if __name__ == "__main__":
    main()
