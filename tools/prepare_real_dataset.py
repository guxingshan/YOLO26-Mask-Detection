# -*- coding: utf-8 -*-
"""把 LforikC/face-mask-dataset 转换为本项目的二分类 YOLO 格式。"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="datasets/face-mask-dataset-upstream")
    ap.add_argument("--output", default="datasets/mask_real")
    args = ap.parse_args()

    src = Path(args.source).resolve()
    dst = Path(args.output).resolve()
    if not (src / "images").is_dir():
        raise SystemExit(f"找不到上游数据集: {src}")

    for split, upstream_split in (("train", "train"), ("val", "valid")):
        image_dir = src / "images" / upstream_split
        label_dir = src / "labels" / upstream_split
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / split).mkdir(parents=True, exist_ok=True)

        for image in image_dir.iterdir():
            if not image.is_file():
                continue
            target = dst / "images" / split / image.name
            if target.exists():
                continue
            try:
                os.link(image, target)
            except OSError:
                shutil.copy2(image, target)

        for label in label_dir.glob("*.txt"):
            lines = []
            for line in label.read_text(encoding="utf-8-sig").splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                cls = int(float(parts[0]))
                lines.append(" ".join([str(1 - cls)] + parts[1:]))
            (dst / "labels" / split / label.name).write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )

    shutil.copy2(src / "LICENSE", dst / "LICENSE")
    (dst / "README.md").write_text(
        "# 真实口罩检测数据集\n\n"
        "- 来源：https://github.com/LforikC/face-mask-dataset\n"
        "- 许可证：CC BY-NC-SA 4.0\n"
        "- 原始类别：0 = No Mask，1 = Mask。\n"
        "- 本项目类别：0 = with_mask，1 = without_mask。\n"
        "- 训练集：1871 张图像；验证集：802 张图像。\n"
        "- 总目标框：5890 个。\n",
        encoding="utf-8",
    )
    print(f"已准备真实数据集: {dst}")


if __name__ == "__main__":
    main()
