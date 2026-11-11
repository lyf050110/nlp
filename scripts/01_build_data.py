"""01_build_data.py —— 清洗 SIGHAN、构建混淆集/字表、生成全部数据划分。

    python scripts/01_build_data.py

产物（全部落到 data/ 下，可随时重建）：
    processed/train.jsonl  dev.jsonl  test14.jsonl  test15.jsonl
    processed/train_synth.jsonl   —— 合成增强集（可选加入训练）
    processed/oov.jsonl           —— 训练集中未见过的混淆对，用于 E4 泛化测试
    confusion/*.json              —— 拼音表、形近表、同音表、错误对统计
    char_vocab.json               —— 字表（与 BERT vocab 对齐）
    manifest.json                 —— 数据统计，写报告时直接引用
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spellcheck.config import DataConfig, DATA_PROCESSED, DATA_CONFUSION  # noqa: E402
from spellcheck.data import (load_split, collect_clean_sentences, make_synthetic,  # noqa: E402
                             dump_split)
from spellcheck.features import CharVocab, build_assets  # noqa: E402
from spellcheck.utils import save_json, get_logger  # noqa: E402

log = get_logger()

# 完全没有原始语料时的兜底干净句（也可用于快速冒烟测试）
FALLBACK_SENTENCES = [
    "下个星期我打算和朋友一起去法国旅行。",
    "听说你找到了新的工作，我真的很高兴。",
    "今天天气很好，我们一起去公园散步吧。",
    "老师提醒我们复习的时候要注意重点内容。",
    "这本书的内容非常有意思，值得一读再读。",
    "他每天早上都会喝一杯牛奶再去上课。",
    "妈妈做的饭菜总是让我想起小时候的味道。",
    "会议将在明天上午九点准时开始，请勿迟到。",
    "我们应该尊重每一个人的意见和选择。",
    "春天来了，校园里的樱花开得特别茂盛。",
    "请把这份文件打印出来交给办公室的负责人。",
    "学习外语最重要的是坚持每天练习。",
    "虽然没有准备充分，他还是顺利完成了演讲。",
    "这家餐厅的招牌菜是糖醋排骨和清蒸鱼。",
    "医生建议病人多休息，按时服药并定期复查。",
    "城市的公共交通越来越方便，出行节省了很多时间。",
    "同学们在图书馆里安静地复习期末考试。",
    "我非常喜欢这部电影的结局，令人回味无穷。",
    "请把窗户关好，外面好像快要下雨了。",
    "科学研究需要严谨的态度和反复的验证。",
    "他把自己的想法清楚地写在报告里面。",
    "这次活动得到了很多志愿者的热情帮助。",
    "阅读可以开阔眼界，也能让人变得更加沉稳。",
    "手机电量不足，记得带上充电器再出门。",
    "新年的时候，全家人一起吃了一顿丰盛的晚饭。",
    "这个软件的操作界面简洁，新手也很容易上手。",
    "运动员们在赛场上拼尽全力，观众看得十分激动。",
    "为了保护环境，我们应该尽量减少一次性用品。",
    "历史告诉我们，和平与发展来之不易。",
    "她把桌上的书本整理好，然后关灯离开了教室。",
] * 12  # 重复以形成足够的可替换组合


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--clean-ratio", type=float, default=0.20)
    ap.add_argument("--dev-ratio", type=float, default=0.10)
    ap.add_argument("--synthetic-n", type=int, default=3000)
    ap.add_argument("--oov-n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=100)
    a = ap.parse_args()

    cfg = DataConfig(max_len=a.max_len, clean_ratio=a.clean_ratio,
                     dev_ratio=a.dev_ratio, synthetic_n=a.synthetic_n, oov_n=a.oov_n)
    random.seed(a.seed)
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    raw = {n: load_split(n, cfg) for n in
           ["s13_train", "s14_train", "s15_train", "s13_test", "s14_test", "s15_test"]}

    train_all = raw["s13_train"] + raw["s14_train"] + raw["s15_train"]
    test14, test15 = raw["s14_test"], raw["s15_test"]
    clean_sents = collect_clean_sentences(
        train_all + test14 + test15 + raw["s13_test"])

    offline = len(train_all) < 50
    if offline:
        log.warning("原始语料为空，启用内置兜底语料（合成数据模式）")

    # ---- 特征资产（需要错误对，先用真实训练语句） ----
    assets = build_assets(train_all, extra_corpora=clean_sents)

    if offline:
        # 无真实语料时，先造一批合成句充当训练集，再重建资产
        base = make_synthetic(FALLBACK_SENTENCES, 2000, assets, seed=a.seed)
        train_all = base
        clean_sents = FALLBACK_SENTENCES
        assets = build_assets(train_all, extra_corpora=clean_sents)

    # ---- 合成增强集（可按需加入训练） ----
    synth = make_synthetic(clean_sents, cfg.synthetic_n, assets, seed=a.seed + 1)
    log.info(f"合成增强句 {len(synth)} 条")

    # ---- OOV：双重泛化测试 ----
    # (1) 句子必须是模型没训练过的：取 test14/test15 的正确句；
    # (2) 错误对必须是训练集中没出现过的 (wrong, correct)。
    seen_pairs = {(e["wrong"], e["correct"]) for r in train_all for e in r["errors"]}
    oov_sents = [r["tgt"] for r in test14 + test15 if 6 <= len(r["tgt"]) <= 60]
    if len(oov_sents) < 50:
        oov_sents = clean_sents
    oov = make_synthetic(oov_sents, cfg.oov_n, assets,
                         seed=a.seed + 2, exclude_pairs=seen_pairs)
    for i, r in enumerate(oov):
        r["id"] = f"oov_{i:05d}"

    # ---- 切分 train / dev ----
    idx = list(range(len(train_all)))
    random.Random(a.seed).shuffle(idx)
    n_dev = max(1, int(len(idx) * cfg.dev_ratio))
    dev = [train_all[i] for i in idx[:n_dev]]
    train = [train_all[i] for i in idx[n_dev:]]

    # ---- 字表 ----
    corpora = [r["src"] for r in train_all + test14 + test15 + synth + oov] + \
              [r["tgt"] for r in train_all + test14 + test15 + synth + oov]
    vocab = CharVocab.load_or_build(corpora)
    vocab.save(DATA_PROCESSED / "char_vocab.json")

    # 剔除含字表外字符的样本（繁体/异体字、全角字母等），保证 BERT 与 Tiny 输入完全对齐
    def keep(r):
        return all(ch in vocab.stoi for ch in r["src"] + r["tgt"])

    splits = [("train", train), ("dev", dev), ("test14", test14),
              ("test15", test15), ("train_synth", synth), ("oov", oov)]
    dropped = {}
    filtered = {}
    for name, rows in splits:
        kept = [r for r in rows if keep(r)]
        dropped[name] = len(rows) - len(kept)
        filtered[name] = kept
        p = dump_split(kept, name)
        log.info(f"写出 {p.name}: {len(kept)} 条（剔除字表外字符 {dropped[name]} 条）")

    manifest = {
        "seed": a.seed,
        "offline_synthetic_mode": offline,
        "counts": {k: len(v) for k, v in filtered.items()},
        "dropped_out_of_vocab": dropped,
        "with_errors": {k: sum(1 for r in filtered[k] if r["errors"])
                        for k in ["train", "dev", "test14", "test15"]},
        "vocab_size": len(vocab),
        "mask_id": vocab.mask_id,
        "n_pinyin": len(assets["py2id"]),
        "n_shape_groups": len(assets["sh2id"]),
        "n_confusion_pairs": len(assets["pairs"]),
        "cfg": {"max_len": cfg.max_len, "clean_ratio": cfg.clean_ratio,
                "dev_ratio": cfg.dev_ratio, "synthetic_n": cfg.synthetic_n,
                "oov_n": cfg.oov_n},
    }
    save_json(manifest, DATA_PROCESSED / "manifest.json")
    log.info(f"完成：{manifest['counts']}，字表 {manifest['vocab_size']}，"
             f"混淆对 {manifest['n_confusion_pairs']}")
    log.info("下一步：python scripts/02_train.py --encoder tiny --epochs 3（快速验证）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
