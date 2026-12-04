"""项目全局配置。

所有路径由 ROOT 推导，不依赖当前工作目录，方便从任意位置运行脚本。
超参数集中在 TrainConfig，命令行可覆盖（见 scripts/02_train.py）。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_CONFUSION = ROOT / "data" / "confusion"
MODEL_DIR = ROOT / "models" / "bert-base-chinese"
CHINESE_BERT_DIR = ROOT / "models" / "chinese-bert-base"
ELECTRA_DIR = ROOT / "models" / "chinese-electra-180g-base-discriminator"
CKPT_DIR = ROOT / "outputs" / "checkpoints"
RESULT_DIR = ROOT / "outputs" / "results"
FIGURE_DIR = ROOT / "outputs" / "figures"
WEB_DIR = ROOT / "web"

for _d in (DATA_RAW, DATA_PROCESSED, DATA_CONFUSION, MODEL_DIR,
           CKPT_DIR, RESULT_DIR, FIGURE_DIR, WEB_DIR):
    _d.mkdir(parents=True, exist_ok=True)

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")

# SIGHAN 三个年份的 train/test 原始文件
SIGHAN_FILES = {
    "s13_train": DATA_RAW / "sighan13_train.txt",
    "s13_test": DATA_RAW / "sighan13_test.txt",
    "s14_train": DATA_RAW / "sighan14_train.txt",
    "s14_test": DATA_RAW / "sighan14_test.txt",
    "s15_train": DATA_RAW / "sighan15_train.txt",
    "s15_test": DATA_RAW / "sighan15_test.txt",
}

# 特殊 token，与字表统一编号
PAD_ID, UNK_ID, MASK_ID, CLS_ID, SEP_ID = 0, 1, 2, 3, 4
SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[MASK]", "[CLS]", "[SEP]"]

SEED = 100


@dataclass
class DataConfig:
    """数据构建参数。"""
    max_len: int = 96                # 超过则丢弃（等长替换任务，无需截断）
    clean_ratio: float = 0.20        # 保留的无错句（负例）比例
    max_errors: int = 6              # 单句最多错误数
    dev_ratio: float = 0.10          # 从训练集中划出的验证集比例
    synthetic_n: int = 3000          # 合成数据条数（真实语料不可用时兜底）
    oov_n: int = 300                 # 混淆集外错字测试集条数


@dataclass
class ModelConfig:
    """模型结构参数。"""
    encoder: str = "bert"            # bert | tiny | chinese_bert
    hidden: int = 768                # bert-base 的 hidden；tiny 会覆盖
    tiny_hidden: int = 256
    tiny_layers: int = 1
    share_encoder: bool = False      # True = 检测/纠正共用一个编码器（省显存）
    det_gru_layers: int = 1
    use_pinyin: bool = False         # 拼音通道
    use_shape: bool = False          # 字形通道
    feat_dim: int = 64               # 每路特征的 embedding 维度
    hard_mask: bool = False          # E3：软掩码 -> 硬掩码
    det_threshold: float = 0.5       # 硬掩码与推理时的判错阈值
    dropout: float = 0.1
    tie_output_emb: bool = True      # 输出头是否绑定输入 embedding。
                                     # 标准 BERT 有效（MLM 权重共享）；ChineseBERT 的 word
                                     # embedding 只是三路输入之一，与其 fusion 输出空间不对齐，
                                     # 故 ChineseBERT 应设 False 用独立输出头。


@dataclass
class TrainConfig:
    """训练参数。"""
    epochs: int = 6
    batch_size: int = 16
    lr: float = 2e-5
    head_lr_mult: float = 10.0       # 随机初始化头（GRU/分类层）用更大学习率
    weight_decay: float = 0.01
    lambda_det: float = 0.5          # 联合损失中检测分支权重
    det_pos_weight: float = 8.0      # 检测 BCE 的正样本权重（错误位置极稀疏）
    max_grad_norm: float = 1.0
    num_workers: int = 0
    max_train: int = -1              # -1 = 全量；>0 用于快速冒烟
    max_eval: int = -1
    device: str = "auto"             # auto | cuda | cpu
    fp16: bool = False
    seed: int = SEED
    run_name: str = "main"
    patience: int = 3                # 早停轮数（按 dev 句级 F1）
    log_every: int = 50


def resolve_device(pref: str = "auto") -> str:
    import torch
    if pref == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if pref == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def cfg_dict(obj) -> dict:
    """dataclass -> 可序列化 dict。"""
    return {k: str(v) if isinstance(v, Path) else v for k, v in asdict(obj).items()}
