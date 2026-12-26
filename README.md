# YOLO26 人脸口罩佩戴检测系统

基于 YOLO26n 的人脸口罩佩戴检测项目，覆盖数据集整理、模型训练、指标验证、图片/视频/摄像头推理和结果可视化。

训练集与验证集共 2673 张图像、5890 个目标框，类别为 `with_mask` 和 `without_mask`。仓库只包含源代码和配置，不包含数据集、训练产物、模型权重及课程报告。

## 实验结果

在 `ultralytics 8.4.240`、`RTX 4060 Laptop GPU` 上训练 30 轮：

| Precision | Recall | mAP50 | mAP50-95 |
| ---: | ---: | ---: | ---: |
| 0.9066 | 0.8584 | 0.9150 | 0.6015 |

## 功能

- 检查图像和 YOLO 标签是否一一对应，并统计类别分布
- 训练、验证 YOLO26n，输出权重、损失曲线和混淆矩阵
- 支持图片、视频和摄像头实时检测
- 在画面中显示检测框、置信度、人数、戴口罩人数、未戴口罩人数和 FPS
- 检测到旧版 `ultralytics` 时自动回退到 `yolo11n.pt`

## 环境

- Python 3.8+
- `ultralytics >= 8.4.0`
- PyTorch、OpenCV、NumPy、PyYAML

```bash
python -m pip install -r requirements.txt
```

## 准备数据集

项目使用 [LforikC/face-mask-dataset](https://github.com/LforikC/face-mask-dataset)，许可证为 CC BY-NC-SA 4.0。

```bash
git clone https://github.com/LforikC/face-mask-dataset datasets/face-mask-dataset-upstream
python tools/prepare_real_dataset.py
python train.py --check-only
```

转换后的目录结构：

```text
datasets/mask_real/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

上游原始类别为 `0=No Mask / 1=Mask`，转换脚本将其交换为本项目使用的 `0=with_mask / 1=without_mask`，图像和边界框坐标保持不变。

## 训练与验证

```bash
python train.py \
  --model yolo26n.pt \
  --epochs 30 \
  --imgsz 640 \
  --batch 16 \
  --name mask_yolo26n \
  --workers 0 \
  --device 0
```

训练结果保存在 `runs/train/mask_yolo26n/`。

也可以使用统一入口：

```bash
python main.py check
python main.py train --epochs 30 --batch 16
python main.py eval --weights runs/train/mask_yolo26n/weights/best.pt
```

## 推理

```bash
python detect.py --source 0
python detect.py --source path/to/video.mp4 --show
python detect.py --source path/to/images/ --conf 0.6 --no-show
```

默认权重为 `runs/train/mask_yolo26n/weights/best.pt`。结果默认输出到 `runs/detect/`；检测窗口内按 `q` 退出，按 `s` 保存当前帧。

使用 `main.py`：

```bash
python main.py detect --source 0
python main.py detect --source path/to/video.mp4
```

## 项目结构

```text
.
├── configs/mask.yaml
├── maskvision/
│   ├── config.py
│   ├── dataset.py
│   ├── detector.py
│   ├── model.py
│   ├── synth.py
│   ├── trainer.py
│   └── visualizer.py
├── tools/prepare_real_dataset.py
├── data.yaml
├── detect.py
├── main.py
├── train.py
└── requirements.txt
```

## 第三方素材

数据集与演示素材的来源、许可证和使用限制见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
