"""correct.py —— 命令行纠错，供批处理与脚本调用。

    python scripts/correct.py "据说过年的时侯要放鞭炮"
    python scripts/correct.py --file input.txt --json out.json
    echo "今天气很好" | python scripts/correct.py --stdin
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from spellcheck.predictor import SpellCorrector  # noqa: E402
from spellcheck.utils import get_logger  # noqa: E402

log = get_logger()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="*", help="待纠错句子")
    ap.add_argument("--file", type=str, default=None)
    ap.add_argument("--stdin", action="store_true")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threshold", type=float, default=None,
                    help="不指定则使用 checkpoint 中调优过的阈值")
    ap.add_argument("--json", type=str, default=None, help="把结果写成 JSON 文件")
    ap.add_argument("--no-rerank", dest="rerank", action="store_false",
                    help="关闭 top-k 音形+bigram 候选重排（默认启用）")
    ap.set_defaults(rerank=True)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    texts = list(a.text)
    if a.file:
        texts += [l.strip() for l in Path(a.file).read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.stdin:
        texts += [l.strip() for l in sys.stdin.read().splitlines() if l.strip()]
    if not texts:
        ap.error("请提供句子（位置参数 / --file / --stdin）")

    from spellcheck.config import CKPT_DIR
    if a.run_name:
        ck = CKPT_DIR / f"{a.run_name}.pt"
    else:
        # 正式模型 main_v4_py_v3.pt（BERT+拼音+重排，SIGHAN15 句级 0.553）；
        # ChineseBERT 实验版 main_cb_v4.pt 句级仅 0.185，需用 --run-name 显式指定
        cand = [CKPT_DIR / "main_v4_py_v3.pt",
                CKPT_DIR / "main_v3c.pt", CKPT_DIR / "main_v2.pt", CKPT_DIR / "main.pt"] + sorted(
            CKPT_DIR.glob("*.pt"), key=lambda x: -x.stat().st_mtime)
        ck = next((p for p in cand if p.exists()), None)
    if ck is None or not ck.exists():
        log.error("没有可用 checkpoint，请先运行 scripts/02_train.py")
        return 2

    engine = SpellCorrector(ck, device=a.device, threshold=a.threshold,
                            use_rerank=a.rerank)
    res = engine.correct_batch(texts)
    if not a.quiet:
        for r in res:
            print(f"{r['original']}  ->  {r['corrected']}")
            for e in r["errors"]:
                p = "" if e["p_error"] is None else f"  p={e['p_error']}"
                print(f"    pos={e['pos']:>2}  {e['wrong']} -> {e['correct']}{p}")
    if a.json:
        Path(a.json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        log.info(f"结果已写入 {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
