# -*- coding: utf-8 -*-
"""MaskVision —— 人脸口罩佩戴检测系统。"""

__version__ = "1.0.0"

from .config import load_config, DEFAULT_CONFIG      # noqa: F401
from .model import build_model, resolve_model_name   # noqa: F401
