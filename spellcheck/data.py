"""数据清洗、统一格式、合成语料、Dataset 与 collate。

统一样本格式（jsonl 每行）：
    {"id": str, "src": str, "tgt": str,
     "errors": [{"pos": int, "wrong": str, "correct": str}, ...]}

约定：src 与 tgt **等长**，任务只做字级替换；pos 为 0-based 字符下标。
所有下游模块（训练/评测/推理/Demo）只认这一份格式，替换数据集不需要改模型代码。
"""
from __future__ import annotations

import random
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from torch.utils.data import Dataset

from .config import DataConfig, SIGHAN_FILES, DATA_PROCESSED, PAD_ID
from .features import CharVocab, FeatureEncoder, is_cjk, is_clean_line
from .utils import get_logger, read_jsonl, write_jsonl, save_json

log = get_logger()


# ---------------------------------------------------------------- 清洗
def parse_line(line: str, cfg: DataConfig) -> dict | None:
    """解析 '错误句\\t正确句'，返回统一格式；不合法返回 None。"""
    parts = line.rstrip("\n").split("\t")
    if len(parts) < 2:
        return None
    src, tgt = parts[0].strip(), parts[1].strip()
    if not src or not tgt or len(src) != len(tgt):
        return None
    if len(src) > cfg.max_len or len(src) < 4:
        return None
    if not (is_clean_line(src) and is_clean_line(tgt)):
        return None
    if not any(is_cjk(c) for c in src):
        return None
    errors = []
    for i, (w, c) in enumerate(zip(src, tgt)):
        if w != c:
            # 只保留「汉字 -> 汉字」的替换，标点/字母差异属于噪声
            if not (is_cjk(w) and is_cjk(c)):
                return None
            errors.append({"pos": i, "wrong": w, "correct": c})
    if len(errors) > cfg.max_errors:
        return None
    return {"src": src, "tgt": tgt, "errors": errors}


def load_split(name: str, cfg: DataConfig) -> list[dict]:
    f = SIGHAN_FILES.get(name)
    if f is None or not f.exists():
        log.warning(f"缺少原始语料 {name}，跳过")
        return []
    rows, seen = [], set()
    has_err, no_err, kept_clean = 0, 0, 0
    with f.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            r = parse_line(line, cfg)
            if r is None:
                continue
            key = (r["src"], r["tgt"])
            if key in seen:
                continue
            seen.add(key)
            if r["errors"]:
                has_err += 1
            else:
                no_err += 1
                # 无错句是重要负例，按 clean_ratio 抽样保留，避免模型乱改
                if random.random() > cfg.clean_ratio:
                    continue
                kept_clean += 1
            r["id"] = f"{name}_{len(rows):05d}"
            rows.append(r)
    log.info(f"{name:10s} -> {len(rows):5d} 条 (有错 {has_err}, 无错原始 {no_err}, 保留负例 {kept_clean})")
    return rows


def collect_clean_sentences(rows: list[dict]) -> list[str]:
    """从所有样本里取出干净句子（tgt），供合成数据使用。"""
    out, seen = [], set()
    for r in rows:
        s = r["tgt"]
        if s not in seen and 6 <= len(s) <= 60:
            seen.add(s)
            out.append(s)
    return out


# ---------------------------------------------------------------- 合成
def make_synthetic(clean_sents: list[str], n: int, assets: dict,
                   seed: int = 100, max_errors: int = 2,
                   exclude_pairs: set[tuple[str, str]] | None = None) -> list[dict]:
    """按同音/形近混淆集随机替换生成错误句。

    exclude_pairs: 生成 OOV 测试集时排除训练集中出现过的 (wrong, correct)。
    """
    rng = random.Random(seed)
    same_py = assets["same_pinyin"]
    same_sh = assets["same_shape"]
    ch2py = assets["ch2py"]
    out = []
    guard = 0
    while len(out) < n and guard < n * 60:
        guard += 1
        s = rng.choice(clean_sents)
        positions = [i for i, ch in enumerate(s) if is_cjk(ch)]
        if len(positions) < 4:
            continue
        k = rng.randint(1, max_errors)
        picked = rng.sample(positions, min(k, len(positions)))
        chars = list(s)
        errors = []
        for i in picked:
            correct = chars[i]
            py = ch2py.get(correct)
            cand = list(same_py.get(py, [])) if py else []
            cand += list(same_sh.get(correct, []))
            cand = [c for c in dict.fromkeys(cand)
                    if c != correct and is_cjk(c)
                    and (exclude_pairs is None or (c, correct) not in exclude_pairs)]
            if not cand:
                continue
            wrong = rng.choice(cand)
            chars[i] = wrong
            errors.append({"pos": i, "wrong": wrong, "correct": correct})
        if not errors:
            continue
        errors.sort(key=lambda e: e["pos"])
        out.append({"id": f"syn_{len(out):05d}", "src": "".join(chars),
                    "tgt": s, "errors": errors})
    return out


# ---------------------------------------------------------------- Dataset
class SpellDataset(Dataset):
    def __init__(self, rows: list[dict], vocab: CharVocab,
                 feat: FeatureEncoder | None = None, max_len: int = 128,
                 cb_py=None):
        self.rows = rows
        self.vocab = vocab
        self.feat = feat
        self.max_len = max_len
        # ChineseBERT 的拼音 id builder（可选）：产出每字 8 个字母 id
        self.cb_py = cb_py

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        r = self.rows[idx]
        src, tgt = r["src"], r["tgt"]
        ids = self.vocab.encode(src)[: self.max_len]
        tgt_ids = self.vocab.encode(tgt)[: self.max_len]
        det = [0.0] * len(ids)
        for e in r["errors"]:
            if e["pos"] < len(det):
                det[e["pos"]] = 1.0
        item = {
            "input_ids": ids,
            "tgt_ids": tgt_ids,
            "det_labels": det,
            "attention_mask": [1] * len(ids),
            "src": src, "tgt": tgt, "id": r["id"],
        }
        if self.feat is not None:
            item["py_ids"] = self.feat.pinyin_ids(src)[: self.max_len]
            item["sh_ids"] = self.feat.shape_ids(src)[: self.max_len]
        if self.cb_py is not None:
            item["cb_pinyin_ids"] = self.cb_py.encode(src)[: self.max_len]
        return item


def collate(batch: list[dict]) -> dict:
    L = max(len(x["input_ids"]) for x in batch)
    keys = ["input_ids", "tgt_ids", "det_labels", "attention_mask", "py_ids", "sh_ids"]
    out = {}
    for k in keys:
        if k not in batch[0]:
            continue
        pad = 0.0 if k == "det_labels" else PAD_ID
        out[k] = torch.tensor([x[k] + [pad] * (L - len(x[k])) for x in batch],
                              dtype=torch.float if k == "det_labels" else torch.long)
    # ChineseBERT 拼音 id：每个字是长度 8 的列表 -> [B, L, 8]
    if "cb_pinyin_ids" in batch[0]:
        out["cb_pinyin_ids"] = torch.tensor([
            x["cb_pinyin_ids"] + [[0] * 8] * (L - len(x["cb_pinyin_ids"]))
            for x in batch], dtype=torch.long)
    out["src"] = [x["src"] for x in batch]
    out["tgt"] = [x["tgt"] for x in batch]
    out["id"] = [x["id"] for x in batch]
    return out


def build_dataloader(rows, vocab, feat, batch_size, shuffle, num_workers=0, max_len=128,
                     cb_py=None):
    from torch.utils.data import DataLoader
    return DataLoader(SpellDataset(rows, vocab, feat, max_len, cb_py=cb_py), batch_size=batch_size,
                      shuffle=shuffle, num_workers=num_workers, collate_fn=collate)


def dump_split(rows: list[dict], name: str) -> Path:
    p = DATA_PROCESSED / f"{name}.jsonl"
    write_jsonl(rows, p)
    return p
