"""下载并本地化 ShannonAI/ChineseBERT-base 权重与配置资产。

ChineseBERT 与 bert-base-chinese 不同：
  - 词表 23236（非 21128），必须用它自己的 vocab.txt；
  - embedding = word + pinyin + glyph(3 种字体的字形图片) 融合；
  - 依赖 config/ 下的字体 npy 与拼音映射表。

用法：
    python scripts/00b_setup_chinesebert.py
产物：models/chinese-bert-base/（pytorch_model.bin、config.json、vocab.txt、config/*）
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from huggingface_hub import hf_hub_download  # noqa: E402

REPO = "ShannonAI/ChineseBERT-base"
TARGET = Path(__file__).resolve().parent.parent / "models" / "chinese-bert-base"
# 核心资产：pytorch_model.bin 里已含 glyph embedding 权重，npy 仅官方初始化用，可选。
CORE = [
    "config.json",
    "vocab.txt",
    "pytorch_model.bin",
    "config/id2pinyin.json",
    "config/pinyin2tensor.json",
    "config/pinyin_map.json",
]
OPTIONAL_NPY = [
    "config/STFANGSO.TTF24.npy",
    "config/STXINGKA.TTF24.npy",
    "config/方正古隶繁体.ttf24.npy",
]


def main() -> int:
    TARGET.mkdir(parents=True, exist_ok=True)
    for f in CORE + OPTIONAL_NPY:
        dst = TARGET / f
        if dst.exists() and dst.stat().st_size > 0:
            print(f"[skip] {f} ({dst.stat().st_size:,})", flush=True)
            continue
        print(f"[download] {f} -> {dst}", flush=True)
        try:
            hf_hub_download(repo_id=REPO, filename=f, local_dir=str(TARGET),
                            local_dir_use_symlinks=False,
                            endpoint="https://hf-mirror.com")
            print(f"[ok] {f}", flush=True)
        except Exception as e:
            if f in CORE:
                raise
            print(f"[warn] 可选字形文件下载失败（不影响训练）：{f}: {e}", flush=True)
    print("完成：ChineseBERT 资产已就位", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
