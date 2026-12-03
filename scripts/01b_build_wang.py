"""01b_build_wang.py —— 解析 Wang271K 语料，转成项目统一 jsonl。

用法：
    python scripts/01b_build_wang.py                  # 全量解析
    python scripts/01b_build_wang.py --limit 50000     # 只取前 N 条（快速验证）

输入：data/raw/wang271k.sgml（下载自 wdimmy/Automatic-Corpus-Generation）
输出：data/processed/wang271k.jsonl
      {"id": "wang_000001", "src": 错句, "tgt": 正确句, "errors": [{"pos","wrong","correct"}]}

Wang271K 的 LOCATION 是 1-based 字符下标；本项目统一用 0-based，转换后逐条校验
「src[pos] == wrong」，不匹配的直接丢弃，避免位置错位污染的脏样本进入训练。
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spellcheck.config import DATA_RAW, DATA_PROCESSED  # noqa: E402
from spellcheck.data import dump_split  # noqa: E402
from spellcheck.utils import get_logger  # noqa: E402

log = get_logger()

SENT_RE = re.compile(r"<SENTENCE>(.*?)</SENTENCE>", re.S)
TEXT_RE = re.compile(r"<TEXT>(.*?)</TEXT>", re.S)
MIS_RE = re.compile(
    r"<MISTAKE>\s*<LOCATION>\s*(\d+)\s*</LOCATION>\s*<WRONG>(.*?)</WRONG>\s*"
    r"<CORRECTION>(.*?)</CORRECTION>\s*</MISTAKE>", re.S)

ENTITIES = {"&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"', "&apos;": "'"}


def unescape(s: str) -> str:
    for k, v in ENTITIES.items():
        s = s.replace(k, v)
    return s.strip()


def parse(path: Path, limit: int = -1) -> list[dict]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    rows, bad_pos, bad_len = [], 0, 0
    for m in SENT_RE.finditer(raw):
        if limit > 0 and len(rows) >= limit:
            break
        block = m.group(1)
        tm = TEXT_RE.search(block)
        if not tm:
            continue
        src = unescape(tm.group(1))
        mistakes = MIS_RE.findall(block)
        if not src or not mistakes:
            continue
        tgt_chars = list(src)
        errors = []
        ok = True
        for loc, wrong, corr in mistakes:
            pos = int(loc) - 1
            wrong, corr = unescape(wrong), unescape(corr)
            if pos < 0 or pos >= len(src) or len(wrong) != 1 or len(corr) != 1:
                bad_pos += 1
                ok = False
                break
            if src[pos] != wrong:
                bad_pos += 1
                ok = False
                break
            if wrong == corr:
                continue
            tgt_chars[pos] = corr
            errors.append({"pos": pos, "wrong": wrong, "correct": corr})
        if not ok or not errors:
            continue
        if len(tgt_chars) != len(src):
            bad_len += 1
            continue
        rows.append({"id": f"wang_{len(rows) + 1:06d}", "src": src,
                     "tgt": "".join(tgt_chars), "errors": errors})
    log.info(f"解析完成：保留 {len(rows)} 条；位置校验失败 {bad_pos} 处；长度异常 {bad_len} 条")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=-1, help="只取前 N 条，用于快速验证")
    ap.add_argument("--out", default="wang271k", help="输出到 processed/<name>.jsonl")
    ap.add_argument("--keep-oov", action="store_true",
                    help="保留含字表外字符的样本（默认过滤，与主训练集口径一致）")
    a = ap.parse_args()

    src = DATA_RAW / "wang271k.sgml"
    if not src.exists():
        log.error(f"缺少 {src}，请先下载 Wang271K 的 train.sgml")
        return 2
    rows = parse(src, a.limit)
    if not rows:
        log.error("没有解析出可用样本")
        return 2

    # 字表过滤：与 01_build_data.py 保持一致，避免训练时大量 [UNK]
    if not a.keep_oov:
        from spellcheck.features import CharVocab  # noqa: E402
        vocab = CharVocab.from_file(DATA_PROCESSED / "char_vocab.json")
        kept = [r for r in rows
                if all(c in vocab.stoi for c in r["src"] + r["tgt"])]
        log.info(f"字表过滤：剔除 {len(rows) - len(kept)} 条含字表外字符的样本，保留 {len(kept)} 条")
        rows = kept
        if not rows:
            log.error("字表过滤后无样本")
            return 2

    n_err = sum(len(r["errors"]) for r in rows)
    lens = [len(r["src"]) for r in rows]
    log.info(f"平均句长 {sum(lens) / len(lens):.1f} 字，平均错误 {n_err / len(rows):.2f} 处/句，"
             f"单错句占比 {sum(1 for r in rows if len(r['errors']) == 1) / len(rows):.1%}")
    p = dump_split(rows, a.out)
    log.info(f"写出 {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
