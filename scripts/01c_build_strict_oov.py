"""01c_build_strict_oov.py —— 构建严格 OOV 泛化测试集。

与 01_build_data.py 生成的 oov.jsonl 区别：
    原 OOV 只排除了 train.jsonl 的错误对；
    本脚本同时排除 train / train_synth / wang271k 三个训练来源的全部
    (wrong, correct) 对，确保错误对在所有训练数据中都未出现过。

源句仍取 test14/test15 的正确句（与模型训练集无句子重叠），不覆盖原 oov.jsonl。
输出：data/processed/oov_strict.jsonl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spellcheck.config import DATA_PROCESSED, SEED  # noqa: E402
from spellcheck.data import read_jsonl, dump_split  # noqa: E402
from spellcheck.features import load_assets  # noqa: E402
from spellcheck.data import make_synthetic  # noqa: E402
from spellcheck.utils import get_logger  # noqa: E402

log = get_logger()

TRAIN_SOURCES = ["train", "train_synth", "wang271k"]
N_STRICT = 300


def collect_pairs(path: Path) -> set[tuple[str, str]]:
    """逐行读取，避免把 260k 条 Wang 数据整体载入内存。"""
    out: set[tuple[str, str]] = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            for e in r.get("errors", []):
                out.add((e["wrong"], e["correct"]))
    return out


def main() -> int:
    assets = load_assets()
    if assets is None:
        log.error("缺少拼音/字形资产，请先运行 01_build_data.py")
        return 2

    seen: set[tuple[str, str]] = set()
    for name in TRAIN_SOURCES:
        p = DATA_PROCESSED / f"{name}.jsonl"
        if not p.exists():
            log.error(f"缺少训练来源 {p}")
            return 2
        pairs = collect_pairs(p)
        seen |= pairs
        log.info(f"{name}: {len(pairs)} 个错误对，累计排除 {len(seen)}")
    log.info(f"共排除 {len(seen)} 个训练中已出现的 (wrong, correct) 对")

    src_sents = [r["tgt"] for name in ["test14", "test15"]
                 for r in read_jsonl(DATA_PROCESSED / f"{name}.jsonl")
                 if 6 <= len(r["tgt"]) <= 60]
    if len(src_sents) < 50:
        log.error("可用的测试集正确句不足 50 条")
        return 2

    # 与原 OOV 用同一 seed，保证源句/位置尽量一致，只换掉被污染的错字对
    rows = make_synthetic(src_sents, N_STRICT, assets,
                          seed=SEED + 2, exclude_pairs=seen)
    for i, r in enumerate(rows):
        r["id"] = f"oov_strict_{i:05d}"

    path = dump_split(rows, "oov_strict")
    log.info(f"写出 {len(rows)} 条到 {path}")

    # 严格校验：错误对与三个训练来源必须零重叠
    got = collect_pairs(path)
    overlap = got & seen
    if overlap:
        log.error(f"校验失败：仍有 {len(overlap)} 个错误对出现在训练数据中，例如 {sorted(overlap)[:5]}")
        return 3
    log.info(f"校验通过：{len(got)} 个错误对与训练数据重叠为 0")

    # 位置合法性校验
    for r in rows:
        for e in r["errors"]:
            pos = e["pos"]
            if r["src"][pos] != e["wrong"] or r["tgt"][pos] != e["correct"]:
                log.error(f"位置校验失败：{r['id']} {e}")
                return 3
    log.info("位置校验通过：src[pos]==wrong 且 tgt[pos]==correct")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
