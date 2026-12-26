# -*- coding: utf-8 -*-
"""MaskVision 统一入口。

用法：
    python main.py check                     # 检查数据集
    python main.py synth                     # 生成演示数据集
    python main.py train                     # 训练
    python main.py eval --weights ...        # 评估
    python main.py detect --source 0         # 摄像头检测
    python main.py detect --source test.mp4  # 视频检测
    python main.py demo                      # 一键：数据→训练→演示视频
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from maskvision.config import load_config, RUNS, DATASETS   # noqa: E402
from maskvision.dataset import check_dataset                # noqa: E402
from maskvision.synth import make_dataset, make_demo_video  # noqa: E402


def cmd_check(args):
    check_dataset(args.data)


def cmd_synth(args):
    make_dataset(ROOT / "datasets" / "mask",
                 n_train=args.train, n_val=args.val, n_test=args.test)


def cmd_train(args):
    from maskvision.trainer import train

    cfg = load_config(args.config)
    if args.data:
        cfg["data"] = args.data
    if args.model:
        cfg["model"] = args.model
    best = train(cfg, epochs=args.epochs, imgsz=args.imgsz,
                 batch=args.batch, name=args.name)
    if not args.skip_eval and best.is_file():
        from maskvision.trainer import evaluate
        evaluate(best, cfg["data"])


def cmd_eval(args):
    from maskvision.trainer import evaluate

    cfg = load_config(args.config)
    evaluate(args.weights or (RUNS / "train" / "mask_yolo26n" / "weights" / "best.pt"),
             args.data or cfg["data"], split=args.split)


def cmd_detect(args):
    from maskvision.detector import Detector, run_images, run_video

    cfg = load_config(args.config)
    weights = args.weights or (RUNS / "train" / "mask_yolo26n" / "weights" / "best.pt")
    det = Detector(weights, conf=args.conf, iou=args.iou, imgsz=args.imgsz)
    out_dir = Path(args.out) if args.out else (RUNS / "detect")

    src = str(args.source)
    if src.isdigit():
        run_video(det, src, out_dir / "camera.mp4", show=not args.no_show,
                  save=not args.no_save)
        return
    p = Path(src)
    if p.is_dir():
        imgs = sorted(q for q in p.rglob("*")
                      if q.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
        run_images(det, imgs, out_dir, save=not args.no_save, show=not args.no_show)
    elif p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        run_images(det, [p], out_dir, save=not args.no_save, show=not args.no_show)
    elif p.is_file():
        run_video(det, str(p), out_dir / f"{p.stem}_pred.mp4",
                  show=not args.no_show, save=not args.no_save)
    else:
        sys.exit(f"[错误] 输入源不存在: {src}")


def cmd_demo(args):
    """一键演示：数据 → 训练 → 生成演示视频 → 推理输出。"""
    data_dir = DATASETS / "mask"
    if not (data_dir / "images" / "train").is_dir() or args.regenerate:
        print("[演示] 生成样例数据集")
        make_dataset(data_dir, n_train=args.train, n_val=args.val, n_test=args.test)

    best = RUNS / "train" / "mask_yolo26n" / "weights" / "best.pt"
    if not best.is_file() or args.retrain:
        from maskvision.trainer import train
        cfg = load_config(args.config)
        cfg["model"] = args.model or cfg["model"]
        best = train(cfg, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, name="mask_yolo26n")

    assets = ROOT / "assets"
    src = assets / "real_demo_input.mp4"
    if not src.is_file():
        src = assets / "demo_input.mp4"
        make_demo_video(src, frames=args.frames)

    from maskvision.detector import Detector, run_video
    det = Detector(best, conf=args.conf, imgsz=args.imgsz)
    out = RUNS / "demo.mp4"
    run_video(det, str(src), out, show=False, save=True, log_every=0)
    print(f"[演示] 输出视频: {out}")


def build_parser():
    ap = argparse.ArgumentParser(prog="maskvision", description="人脸口罩佩戴检测系统")
    ap.add_argument("--config", default=str(ROOT / "configs" / "mask.yaml"))
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("check", help="检查数据集")
    p.add_argument("--data", default=str(ROOT / "configs" / "mask.yaml"))
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("synth", help="生成样例数据集")
    p.add_argument("--train", type=int, default=240)
    p.add_argument("--val", type=int, default=60)
    p.add_argument("--test", type=int, default=30)
    p.set_defaults(func=cmd_synth)

    p = sub.add_parser("train", help="训练模型")
    p.add_argument("--data")
    p.add_argument("--model")
    p.add_argument("--epochs", type=int)
    p.add_argument("--imgsz", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--name", default="mask_yolo26n")
    p.add_argument("--skip-eval", action="store_true")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval", help="评估模型")
    p.add_argument("--weights")
    p.add_argument("--data")
    p.add_argument("--split", default="val")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("detect", help="图片 / 视频 / 摄像头检测")
    p.add_argument("--weights")
    p.add_argument("--source", required=True)
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--out")
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--no-save", action="store_true")
    p.set_defaults(func=cmd_detect)

    p = sub.add_parser("demo", help="一键演示")
    p.add_argument("--model")
    p.add_argument("--train", type=int, default=240)
    p.add_argument("--val", type=int, default=60)
    p.add_argument("--test", type=int, default=30)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--frames", type=int, default=240)
    p.add_argument("--regenerate", action="store_true")
    p.add_argument("--retrain", action="store_true")
    p.set_defaults(func=cmd_demo)
    return ap


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.func(args)
