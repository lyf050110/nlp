"""00c_setup_electra.py —— 下载 ELECTRA 中文判别式预训练模型。

只用 hf-mirror 的直链 curl 方式（xet 传输后端在本环境会失败，见 00b 的教训）。
ELECTRA 的预训练目标是「逐 token 判断是否被替换」，与拼写纠错检测任务同构，
因此作为 BERT 的替换 backbone 做对照。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "models" / "chinese-electra-180g-base-discriminator"
REPO = "hfl/chinese-electra-180g-base-discriminator"
BASE = f"https://hf-mirror.com/{REPO}/resolve/main"

FILES = ["config.json", "vocab.txt", "pytorch_model.bin", "tokenizer_config.json"]


def fetch(name: str) -> bool:
    dst = TARGET / name
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[skip] {name} ({dst.stat().st_size:,})", flush=True)
        return True
    print(f"[download] {name}", flush=True)
    r = subprocess.run(
        ["curl", "-sL", "--retry", "3", "--max-time", "900",
         f"{BASE}/{name}", "-o", str(dst),
         "-w", "%{http_code} %{size_download}"],
        capture_output=True, text=True)
    ok = r.returncode == 0 and dst.exists() and dst.stat().st_size > 0
    print(f"[{'ok' if ok else 'fail'}] {name} -> {r.stdout.strip()}", flush=True)
    return ok


def main() -> int:
    TARGET.mkdir(parents=True, exist_ok=True)
    bad = [f for f in FILES if not fetch(f)]
    if bad:
        print(f"失败：{bad}", flush=True)
        return 1
    print(f"完成：{TARGET}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
