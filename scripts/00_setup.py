"""00_setup.py —— 环境与资产准备（幂等，可反复运行）。

    python scripts/00_setup.py               # 检查 + 补齐缺失资产
    python scripts/00_setup.py --force       # 强制重新下载语料

网络策略：仅使用 hf-mirror.com（国内可达），不依赖 github / huggingface.co。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from spellcheck.config import DATA_RAW, MODEL_DIR, SIGHAN_FILES, HF_ENDPOINT  # noqa: E402
from spellcheck.utils import get_logger  # noqa: E402

log = get_logger()

MIRROR = "https://hf-mirror.com"
DATASET_BASE = f"{MIRROR}/datasets/AnonymousSubmissionOnly"


def check_deps() -> bool:
    import importlib.util as u
    need = ["torch", "numpy", "transformers", "pypinyin"]
    missing = [m for m in need if u.find_spec(m) is None]
    if missing:
        log.error(f"缺少依赖: {missing}")
        log.error('安装: uv pip install --python "D:/grade_3/.venv/Scripts/python.exe" '
                  '--index-url https://pypi.tuna.tsinghua.edu.cn/simple '
                  'transformers pypinyin gradio')
        return False
    log.info("核心依赖齐备")
    return True


def fetch(url: str, dest: Path, timeout: int = 180) -> bool:
    import urllib.request
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r, dest.open("wb") as f:
            f.write(r.read())
        return dest.stat().st_size > 100
    except Exception as e:
        log.warning(f"下载失败 {url}: {e}")
        if dest.exists():
            dest.unlink()
        return False


def fetch_corpora(force: bool = False) -> int:
    n = 0
    for name, path in SIGHAN_FILES.items():
        if path.exists() and path.stat().st_size > 1000 and not force:
            continue
        year = name.split("_")[0].replace("s", "")
        split = name.split("_")[1]
        url = f"{DATASET_BASE}/sighan{year}/resolve/main/{split}.txt"
        log.info(f"下载 {name} ...")
        if fetch(url, path):
            log.info(f"  -> {path.name} {path.stat().st_size} bytes")
            n += 1
    log.info(f"语料文件: {sum(1 for p in SIGHAN_FILES.values() if p.exists())}/{len(SIGHAN_FILES)} 就绪")
    return n


def fetch_bert(force: bool = False) -> bool:
    cfg, w = MODEL_DIR / "config.json", MODEL_DIR / "model.safetensors"
    vocab = MODEL_DIR / "vocab.txt"
    if not force and cfg.exists() and vocab.exists() and w.exists():
        log.info(f"BERT 权重已存在: {MODEL_DIR}")
        return True
    # 小文件先补齐，保证字表即使在权重下载失败时也与 BERT 对齐
    if not cfg.exists():
        fetch(f"{MIRROR}/google-bert/bert-base-chinese/resolve/main/config.json", cfg)
    if not vocab.exists():
        fetch(f"{MIRROR}/google-bert/bert-base-chinese/resolve/main/vocab.txt", vocab)

    from spellcheck.download import parallel_download
    sources = [
        # 国内 ModelScope 的 API 直链支持 Range，通常比镜像站快
        ("https://www.modelscope.cn/api/v1/models/tiansz/bert-base-chinese/repo"
         "?Revision=master&FilePath=model.safetensors", 411553788),
        (f"{MIRROR}/google-bert/bert-base-chinese/resolve/main/model.safetensors", None),
    ]
    for url, size in sources:
        try:
            log.info(f"开始下载 bert-base-chinese 权重（约 400MB，8 段并发）\n  {url}")
            parallel_download(url, w, workers=8, total_size=size)
            log.info("BERT 权重下载完成")
            return True
        except Exception as e:
            log.warning(f"该源失败: {e}，尝试下一个源")
    log.warning("BERT 权重下载失败：不影响项目运行，可用 --encoder tiny 全程跑通；"
                "联网后重新执行本脚本即可补齐。")
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="强制重新下载")
    ap.add_argument("--no-bert", action="store_true", help="跳过权重下载（离线模式）")
    args = ap.parse_args()

    log.info(f"HF_ENDPOINT = {HF_ENDPOINT}")
    ok = check_deps()
    fetch_corpora(args.force)
    if not args.no_bert:
        fetch_bert(args.force)
    log.info("准备完成。下一步：python scripts/01_build_data.py")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
