"""字表、拼音/字形特征、混淆集构建。

设计原则：不依赖任何外部词表或 GitHub 资源。
  - 字表优先复用 bert-base-chinese 的 vocab.txt（30KB），缺失时从语料自建；
  - 同音关系由 pypinyin 在线生成；
  - 形近关系 = 内置常用形近字组 + 从训练语料 (wrong, correct) 对中自动挖掘；
  - 所有产物落盘到 data/confusion/，可被后续迭代直接替换成更大的外部混淆集。
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from .config import (DATA_CONFUSION, MODEL_DIR, PAD_ID, UNK_ID, MASK_ID,
                     CLS_ID, SEP_ID, SPECIAL_TOKENS)
from .utils import save_json, load_json, get_logger

log = get_logger()

# 只保留 CJK 汉字、常见中英文标点、字母数字；用于过滤语料中的乱码字符
_CJK = r"\u4e00-\u9fff\u3400-\u4dbf"
_ALLOWED = re.compile(rf"^[{_CJK}\u3000-\u303f\uff00-\uffef" r"a-zA-Z0-9 ,.!?;:'\"()\-—…、。，！？；：（）《》〈〉“”‘’]+$")

# 常用形近字组（每组内任意两字互为形近候选）
SHAPE_GROUPS = [
    "己已巳", "戊戌戍戎", "未末", "土士", "日曰", "人入八", "大太犬", "天夫",
    "干千于", "王玉主", "贝见", "爪瓜", "母毋", "乌鸟", "今令", "住往",
    "准淮", "木本术", "白自百", "田由甲申", "目且", "石右", "左在", "斤斥",
    "刀力刃", "又叉", "弋戈", "巾币", "广厂", "尸户", "兀元无", "儿几",
    "己已", "侯候", "竞竟", "折析拆", "拆折", "哀衰衷", "赢羸赢", "祟崇",
    "洒酒", "待侍", "特持", "徒徙", "微微", "辩辨辫", "戊戍", "戌戍",
    "暖缓", "缓援", "燥躁", "噪澡", "练炼", "拣栋", "销消", "稍梢",
    "陪培", "赔倍", "部陪", "栽裁载", "裁载", "拨拔", "泼拨", "低底",
    "抵低", "纸低", "孤狐", "狐弧", "即既", "概慨", "溉概", "厉历",
    "励厉", "历厉", "蓝篮", "篮蓝", "篷蓬", "蓬篷", "幕暮墓慕", "暮墓",
    "捐损", "损捐", "惜借", "借错", "错措", "措错", "俊梭", "峻竣",
    "扰拢", "拢扰", "忧犹", "犹优", "优忧", "坏环", "怀坏", "杯怀",
]

_PINYIN_FILE = DATA_CONFUSION / "pinyin_vocab.json"
_SHAPE_FILE = DATA_CONFUSION / "shape_vocab.json"
_SAME_PY_FILE = DATA_CONFUSION / "same_pinyin.json"
_SAME_SH_FILE = DATA_CONFUSION / "same_shape.json"
_PAIRS_FILE = DATA_CONFUSION / "confusion_pairs.json"


def is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf"


def is_clean_line(s: str) -> bool:
    """过滤含乱码/非法字符的行。"""
    return bool(s) and _ALLOWED.match(s) is not None


class CharVocab:
    """字级词表。

    若 bert-base-chinese/vocab.txt 存在，**逐行按原顺序**载入全部 token：
    这样 char id 与 BERT 预训练词表完全一致（[MASK]=103 等），可以直接喂给 BertModel。
    权重没下载时退化为「特殊 token + 语料汉字」的小词表，TinyEncoder 仍可完整运行。
    """

    def __init__(self, tokens: list[str]):
        self.itos = list(tokens)
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.pad_id = self.stoi.get("[PAD]", PAD_ID)
        self.unk_id = self.stoi.get("[UNK]", UNK_ID)
        self.mask_id = self.stoi.get("[MASK]", MASK_ID)
        self.cls_id = self.stoi.get("[CLS]", CLS_ID)
        self.sep_id = self.stoi.get("[SEP]", SEP_ID)
        self.oov_chars: set[str] = set()

    @classmethod
    def load_or_build(cls, corpora: Iterable[str], path: Path | None = None,
                      bert_size: int | None = None) -> "CharVocab":
        """bert_size: config.json 的 vocab_size，用来裁掉 vocab.txt 末尾越界的 token。"""
        f = Path(path) if path else MODEL_DIR / "vocab.txt"
        cfg = MODEL_DIR / "config.json"
        if f.exists():
            tokens = [line.rstrip("\n") for line in f.read_text(encoding="utf-8").splitlines()]
            if bert_size is None and cfg.exists():
                bert_size = json.loads(cfg.read_text(encoding="utf-8")).get("vocab_size")
            if bert_size and len(tokens) > bert_size:
                log.info(f"vocab.txt 有 {len(tokens)} 行，按 config.vocab_size 裁到 {bert_size}")
                tokens = tokens[:bert_size]
            log.info(f"字表来源: {f}（{len(tokens)} 个 token，与 BERT 完全对齐）")
            vocab = cls(tokens)
        else:
            log.warning(f"未找到 {f}，改为从语料自建字表（仅 TinyEncoder 可用）")
            vocab = cls(list(SPECIAL_TOKENS))
        # BERT 模式下**不扩容**：新增 id 会超出预训练 embedding 行数。
        # 词表外的罕见字统一记为 oov_chars，由 01_build_data.py 过滤掉相关样本。
        missing = set()
        for text in corpora:
            for ch in text:
                if ch not in vocab.stoi and (is_cjk(ch) or ch.isalnum()):
                    missing.add(ch)
        vocab.oov_chars = missing
        if missing:
            log.warning(f"语料中有 {len(missing)} 个字不在字表内（将被过滤）："
                        f"{''.join(sorted(missing))[:60]}...")
        return vocab

    def encode(self, s: str) -> list[int]:
        return [self.stoi.get(ch, self.unk_id) for ch in s]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] if 0 <= i < len(self.itos) else "" for i in ids)

    def __len__(self) -> int:
        return len(self.itos)

    def save(self, path: Path) -> None:
        save_json({"itos": self.itos}, path)

    @classmethod
    def from_file(cls, path: Path) -> "CharVocab":
        return cls(load_json(path)["itos"])


def _build_pinyin(chars: set[str]) -> tuple[dict, dict]:
    """返回 (char->pinyin, pinyin->[chars])。"""
    from pypinyin import lazy_pinyin, Style
    ch2py = {}
    for ch in sorted(chars):
        if is_cjk(ch):
            py = lazy_pinyin(ch, style=Style.NORMAL)[0]
            ch2py[ch] = py
    py2ch = defaultdict(list)
    for ch, py in ch2py.items():
        py2ch[py].append(ch)
    return ch2py, dict(py2ch)


def _build_shape(ch2py: dict[str, str]) -> dict[str, list[str]]:
    """形近表：内置常用形近字组 + 语料挖掘的非同音错误对。"""
    groups = [set(g) for g in SHAPE_GROUPS]
    # 从训练语料挖掘：(wrong, correct) 且不同音的对，视为经验形近/易混对
    if _PAIRS_FILE.exists():
        for w, c, cnt in load_json(_PAIRS_FILE):
            if w == c or not (is_cjk(w) and is_cjk(c)):
                continue
            if ch2py.get(w) == ch2py.get(c):
                continue  # 同音的交给拼音通道
            if cnt < 2:  # 出现至少 2 次才采信，压噪
                continue
            placed = False
            for g in groups:
                if w in g or c in g:
                    g.update([w, c])
                    placed = True
                    break
            if not placed:
                groups.append({w, c})
    out = defaultdict(set)
    for g in groups:
        for ch in g:
            for other in g:
                if other != ch and is_cjk(other):
                    out[ch].add(other)
    return {k: sorted(v) for k, v in out.items()}


def build_assets(rows: list[dict], extra_corpora: Iterable[str] = ()) -> dict:
    """从清洗后的训练数据构建全部特征资产。

    rows: 统一格式样本，含 src/tgt/errors
    """
    chars: set[str] = set()
    pairs = defaultdict(int)
    for r in rows:
        chars.update(r["src"])
        chars.update(r["tgt"])
        for e in r["errors"]:
            pairs[(e["wrong"], e["correct"])] += 1
    for text in extra_corpora:
        chars.update(text)

    DATA_CONFUSION.mkdir(parents=True, exist_ok=True)
    save_json([[w, c, n] for (w, c), n in sorted(pairs.items(), key=lambda x: -x[1])], _PAIRS_FILE)

    ch2py, py2ch = _build_pinyin(chars)
    shape = _build_shape(ch2py)

    py_vocab = sorted({v for v in ch2py.values()})
    py2id = {"<PAD>": PAD_ID, "<UNK>": UNK_ID} | {p: i + 2 for i, p in enumerate(py_vocab)}
    sh_vocab = sorted({c for c in shape})
    sh2id = {"<PAD>": PAD_ID, "<UNK>": UNK_ID} | {c: i + 2 for i, c in enumerate(sh_vocab)}

    save_json({"ch2py": ch2py, "py2id": py2id}, _PINYIN_FILE)
    save_json({"shape": shape, "sh2id": sh2id}, _SHAPE_FILE)
    save_json(py2ch, _SAME_PY_FILE)
    save_json(shape, _SAME_SH_FILE)

    assets = {
        "ch2py": ch2py, "py2id": py2id, "shape": shape, "sh2id": sh2id,
        "same_pinyin": py2ch, "same_shape": shape,
        "pairs": [[w, c, n] for (w, c), n in pairs.items()],
    }
    log.info(f"特征资产: 汉字 {len(chars)}, 拼音 {len(py_vocab)}, "
             f"形近字 {len(shape)}, 错误对 {len(pairs)}")
    return assets


def load_assets() -> dict | None:
    if not (_PINYIN_FILE.exists() and _SHAPE_FILE.exists()):
        return None
    pin = load_json(_PINYIN_FILE)
    shp = load_json(_SHAPE_FILE)
    return {
        "ch2py": pin["ch2py"], "py2id": pin["py2id"],
        "shape": shp["shape"], "sh2id": shp["sh2id"],
        "same_pinyin": load_json(_SAME_PY_FILE),
        "same_shape": load_json(_SAME_SH_FILE),
    }


class FeatureEncoder:
    """把一句中文转成拼音 id / 形近组 id 序列，与字级输入等长。"""

    def __init__(self, assets: dict):
        self.ch2py = assets["ch2py"]
        self.py2id = assets["py2id"]
        self.sh2id = assets["sh2id"]

    def pinyin_ids(self, s: str) -> list[int]:
        return [self.py2id.get(self.ch2py.get(ch, ""), UNK_ID) for ch in s]

    def shape_ids(self, s: str) -> list[int]:
        return [self.sh2id.get(ch, UNK_ID) for ch in s]

    @property
    def n_pinyin(self) -> int:
        return len(self.py2id)

    @property
    def n_shape(self) -> int:
        return len(self.sh2id)
