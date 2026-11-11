"""三档基线，输出与主模型一致的 predictions 格式，可直接送进 metrics.evaluate_predictions。

B0 混淆集 + 字级 bigram 语言模型   —— 纯规则，零外部依赖，任何环境都能跑
B1 MLM 逐字掩码取 top-1           —— 无检测阶段，展示"敢乱改"的过纠正问题（需 BERT 权重）
B2 BERT/GRU 直接序列标注           —— 在 models.DirectTagger 中定义，训练流程与主模型相同
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable

import torch

from .config import MODEL_DIR
from .features import is_cjk
from .models import has_bert_weights
from .utils import get_logger

log = get_logger()


# ------------------------------------------------------------------ B0
class BigramConfusionBaseline:
    """混淆集约束 + 字级 bigram 打分。

    score(c) = log P(c | prev) + log P(next | c)，P 用加一平滑的 bigram 计数估计。
    只在同音/形近候选里挑，且要求相对原字的得分增益超过 delta，否则不动。
    """

    def __init__(self, vocab, assets: dict, train_rows: list[dict],
                 delta: float = 0.8, alpha: float = 0.1):
        self.vocab = vocab
        self.assets = assets
        self.delta = delta
        self.alpha = alpha
        self.bg = defaultdict(int)
        self.uni = defaultdict(int)
        self.v = 0
        for r in train_rows:
            s = r["tgt"]
            for a, b in zip(s, s[1:]):
                self.bg[(a, b)] += 1
                self.uni[a] += 1
            if s:
                self.uni[s[-1]] += 1
        self.total_bg = sum(self.bg.values()) or 1
        self.V = max(len(self.uni), 1)

    def _logp(self, a: str, b: str) -> float:
        # P(b|a) 加一平滑
        return math.log((self.bg.get((a, b), 0) + self.alpha) /
                        (self.uni.get(a, 0) + self.alpha * self.V))

    def predict(self, rows: list[dict]) -> list[dict]:
        ch2py = self.assets["ch2py"]
        same_py = self.assets["same_pinyin"]
        same_sh = self.assets["same_shape"]
        preds = []
        for r in rows:
            src = r["src"]
            chars = list(src)
            det_pos = set()
            for i, ch in enumerate(chars):
                if not is_cjk(ch):
                    continue
                py = ch2py.get(ch)
                cand = set(same_py.get(py, []) if py else [])
                cand.update(same_sh.get(ch, []))
                cand = {c for c in cand if is_cjk(c) and c != ch}
                if not cand:
                    continue
                prev = chars[i - 1] if i > 0 else "^"
                nxt = chars[i + 1] if i + 1 < len(chars) else "$"
                base = self._logp(prev, ch) + self._logp(ch, nxt)
                best, best_score = ch, base
                for c in cand:
                    s = self._logp(prev, c) + self._logp(c, nxt)
                    if s > best_score:
                        best, best_score = c, s
                if best != ch and best_score - base > self.delta:
                    chars[i] = best
                    det_pos.add(i)
            preds.append({"id": r["id"], "sentence": "".join(chars), "det_pos": det_pos})
        return preds


# ------------------------------------------------------------------ B1
class MLMTop1Baseline:
    """逐字掩码，取 MLM 全词表 top-1 汉字；没有任何检测门控。"""

    def __init__(self, vocab, device: str = "cuda", alpha: float = 1.0,
                 chunk: int = 12):
        if not has_bert_weights():
            raise FileNotFoundError("B1 需要 bert-base-chinese 权重，请先运行 scripts/00_setup.py")
        from transformers import BertForMaskedLM
        self.vocab = vocab
        self.device = device
        self.alpha = alpha
        self.chunk = chunk
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model = BertForMaskedLM.from_pretrained(str(MODEL_DIR), torch_dtype=dtype).to(device)
        self.model.eval()
        self.cjk_ids = torch.tensor(
            [i for i, t in enumerate(vocab.itos) if len(t) == 1 and is_cjk(t)],
            device=device)

    @torch.no_grad()
    def predict(self, rows: list[dict]) -> list[dict]:
        preds = []
        for r in rows:
            src = r["src"]
            ids = self.vocab.encode(src)
            positions = [i for i, ch in enumerate(src) if is_cjk(ch)]
            chars = list(src)
            det_pos = set()
            for s in range(0, len(positions), self.chunk):
                ps = positions[s: s + self.chunk]
                batch = []
                for i in ps:
                    t = ids.copy()
                    t[i] = self.vocab.mask_id
                    batch.append(t)
                x = torch.tensor(batch, device=self.device)
                attn = torch.ones_like(x)
                logits = self.model(input_ids=x, attention_mask=attn).logits
                for j, i in enumerate(ps):
                    dist = torch.softmax(logits[j, i].float(), dim=-1)
                    sub = dist[self.cjk_ids]
                    top = int(sub.argmax().item())
                    cand = self.vocab.itos[int(self.cjk_ids[top].item())]
                    orig_prob = dist[self.vocab.stoi.get(src[i], self.vocab.unk_id)].item()
                    if cand != src[i] and float(sub[top]) > self.alpha * (orig_prob + 1e-9):
                        chars[i] = cand
                        det_pos.add(i)
                del logits
            preds.append({"id": r["id"], "sentence": "".join(chars), "det_pos": det_pos})
        return preds
