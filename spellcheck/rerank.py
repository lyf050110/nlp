"""候选重排：在模型 top-k 候选上用「音形先验 + bigram 语言模型」重打分。

动机
----
Soft-Masked BERT 的纠正头用 argmax 取字，但正确字常常落在 top-k 里却不是 top1
（见 scripts/09_probe_topk.py：test15 判错位置 top1 命中 0.907、top10 命中 0.991）。
重排只在检测网络判错的位置启用，把 top-k 候选按下面综合分重新排序：

    score(c) = log P_model(c) + w_lm * [log P(c|prev) + log P(next|c)]
               + w_form * 1[c 与原字同音或形近]

原字始终作为候选参与打分，只有综合分领先原字超过 margin 才改写，
从而保留检测门控的低过纠正率。bigram LM 只从训练集 tgt 统计，不碰测试集。
"""
from __future__ import annotations

import math
import functools
from collections import defaultdict

import torch

from .features import is_cjk


def torch_no_grad(fn):
    """轻量装饰器，避免在函数体内重复写 no_grad 上下文。"""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with torch.no_grad():
            return fn(*args, **kwargs)
    return wrapper


class NgramLM:
    """字级 bigram 语言模型，加一平滑。只喂训练语料的 tgt，避免测试泄漏。"""

    def __init__(self, rows: list[dict], alpha: float = 0.1):
        self.alpha = alpha
        self.bg: dict[tuple[str, str], int] = defaultdict(int)
        self.uni: dict[str, int] = defaultdict(int)
        for r in rows:
            s = r["tgt"]
            for a, b in zip(s, s[1:]):
                self.bg[(a, b)] += 1
                self.uni[a] += 1
            if s:
                self.uni[s[-1]] += 1
        self.V = max(len(self.uni), 1)

    def logp(self, a: str, b: str) -> float:
        return math.log((self.bg.get((a, b), 0) + self.alpha) /
                        (self.uni.get(a, 0) + self.alpha * self.V))

    def context_score(self, chars: list[str], i: int, cand: str) -> float:
        prev = chars[i - 1] if i > 0 else "^"
        nxt = chars[i + 1] if i + 1 < len(chars) else "$"
        return self.logp(prev, cand) + self.logp(cand, nxt)


class CandidateReranker:
    """对检测判错位置做 top-k 重排。

    logprobs: [B, L, V] 模型 log-softmax 后的对数概率（调用方算好）
    """

    def __init__(self, vocab, assets: dict | None, lm: NgramLM,
                 topk: int = 8, w_lm: float = 0.35, w_form: float = 0.8,
                 margin: float = 0.5):
        self.vocab = vocab
        self.assets = assets or {}
        self.lm = lm
        self.topk = topk
        self.w_lm = w_lm
        self.w_form = w_form
        self.margin = margin
        self.ch2py = self.assets.get("ch2py", {})
        self.same_py = self.assets.get("same_pinyin", {})
        self.same_sh = self.assets.get("same_shape", {})

    def _is_form_compatible(self, cand: str, orig: str) -> bool:
        py = self.ch2py.get(orig)
        if py and cand in self.same_py.get(py, []):
            return True
        return cand in self.same_sh.get(orig, [])

    @torch_no_grad
    def rerank(self, logprobs, det, batch: dict, threshold: float) -> list[dict]:
        """返回与 decode_batch 一致的 predictions（此处只产出字级纠正结果）。

        logprobs: [B, L, V] torch.Tensor on device
        det: [B, L] torch.Tensor or None
        batch["src"]: 原句列表
        """
        import torch
        B, L, _ = logprobs.shape
        k = min(self.topk, logprobs.shape[-1])
        top_logp, top_id = torch.topk(logprobs, k, dim=-1)
        preds = []
        for b, src in enumerate(batch["src"]):
            chars = list(src)
            det_pos = set()
            for i, ch in enumerate(chars):
                if i >= L or not is_cjk(ch):
                    continue
                if det is not None and det[b, i].item() < threshold:
                    continue  # 只在判错位置重排
                det_pos.add(i)
                orig_id = self.vocab.stoi.get(ch, self.vocab.unk_id)
                # 候选 = top-k + 原字（去重）
                ids = top_id[b, i].tolist()
                if orig_id not in ids:
                    ids = ids[: k - 1] + [orig_id]
                cand = [x for x in ids if len(self.vocab.itos[x]) == 1
                        and is_cjk(self.vocab.itos[x])]
                if not cand:
                    continue
                scored = []
                for cid in cand:
                    c = self.vocab.itos[cid]
                    lp = float(logprobs[b, i, cid].item())
                    s = lp + self.w_lm * self.lm.context_score(chars, i, c)
                    if c != ch and self._is_form_compatible(c, ch):
                        s += self.w_form
                    scored.append((s, c, cid))
                best_s, best_c, _ = max(scored, key=lambda x: x[0])
                orig_s = next((s for s, c, _ in scored if c == ch), None)
                if orig_s is None:
                    orig_s = float(logprobs[b, i, orig_id].item()) + \
                             self.w_lm * self.lm.context_score(chars, i, ch)
                if best_c != ch and best_s - orig_s > self.margin:
                    chars[i] = best_c
            preds.append({"id": batch["id"][b], "sentence": "".join(chars),
                          "det_pos": det_pos})
        return preds
