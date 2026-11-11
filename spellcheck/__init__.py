"""中文拼写纠错期末项目 —— 公共 API。"""
from .config import (ROOT, DataConfig, ModelConfig, TrainConfig,
                     CKPT_DIR, RESULT_DIR, MODEL_DIR)
from .predictor import SpellCorrector

__all__ = [
    "ROOT", "DataConfig", "ModelConfig", "TrainConfig",
    "CKPT_DIR", "RESULT_DIR", "MODEL_DIR", "SpellCorrector",
]
