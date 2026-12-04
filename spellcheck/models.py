"""模型定义：Soft-Masked BERT 主模型 + 直接标注基线 + 可替换编码器。

设计要点
--------
1. 字级等长建模：输入 char_ids，输出逐位置字表 logits，天然对齐 src/tgt；
2. 编码器可插拔：BertEncoder（复现论文）与 TinyEncoder（纯 torch，无权重也能跑通全流程）；
3. 软掩码按论文实现：p_i * e_[MASK] + (1 - p_i) * e_i，E3 可一键切成硬掩码；
4. 拼音/字形双通道以「拼接 + 线性投影回 H」融入软掩码后的表示，可分别消融；
5. share_encoder=True 时检测/纠正共用一份编码器权重，显存减半，便于笔记本 GPU 迭代。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig, MODEL_DIR
from .utils import get_logger

log = get_logger()


# ------------------------------------------------------------------ 编码器
class BertEncoder(nn.Module):
    def __init__(self, path: Path | str):
        super().__init__()
        from transformers import BertModel
        self.bert = BertModel.from_pretrained(str(path))
        self.out_dim = int(self.bert.config.hidden_size)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.bert.get_input_embeddings()(ids)

    def embedding_weight(self) -> torch.Tensor:
        return self.bert.get_input_embeddings().weight

    def forward(self, input_ids: torch.Tensor | None = None,
                inputs_embeds: torch.Tensor | None = None,
                attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        out = self.bert(input_ids=input_ids, inputs_embeds=inputs_embeds,
                        attention_mask=attention_mask)
        return out.last_hidden_state


class ElectraEncoder(nn.Module):
    """ELECTRA 判别式编码器。

    ELECTRA 的预训练任务是「逐 token 判断该位置是否被 generator 替换过」，
    与拼写纠错的检测任务（判断每个字是否写错）同构，故作为 BERT 的替换
    backbone 做对照。注意：其 word embedding 未经 MLM 训练，不是「可解码」
    的字义空间，输出层不应与之绑定（tie_output_emb 需为 False）。
    """

    def __init__(self, path: Path | str):
        super().__init__()
        from transformers import ElectraModel
        self.enc = ElectraModel.from_pretrained(str(path))
        self.out_dim = int(self.enc.config.hidden_size)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.enc.get_input_embeddings()(ids)

    def embedding_weight(self) -> torch.Tensor:
        return self.enc.get_input_embeddings().weight

    def forward(self, input_ids: torch.Tensor | None = None,
                inputs_embeds: torch.Tensor | None = None,
                attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        out = self.enc(input_ids=input_ids, inputs_embeds=inputs_embeds,
                       attention_mask=attention_mask)
        return out.last_hidden_state


class TinyEncoder(nn.Module):
    """无预训练权重时的替身：Embedding + BiGRU，输出形状与 BERT 一致。"""

    def __init__(self, vocab_size: int, hidden: int = 256, layers: int = 1):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden, padding_idx=0)
        self.gru = nn.GRU(hidden, hidden // 2, num_layers=layers,
                          batch_first=True, bidirectional=True)
        self.out_dim = hidden

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.emb(ids)

    def embedding_weight(self) -> torch.Tensor:
        return self.emb.weight

    def forward(self, input_ids: torch.Tensor | None = None,
                inputs_embeds: torch.Tensor | None = None,
                attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = inputs_embeds if inputs_embeds is not None else self.emb(input_ids)
        h, _ = self.gru(x)
        return h


def has_bert_weights() -> bool:
    d = Path(MODEL_DIR)
    return (d / "config.json").exists() and (
        (d / "model.safetensors").exists() or (d / "pytorch_model.bin").exists())


def build_encoder(mcfg: ModelConfig, vocab_size: int) -> nn.Module:
    if mcfg.encoder == "bert":
        if not has_bert_weights():
            raise FileNotFoundError(
                f"未找到 BERT 权重：{MODEL_DIR}。请先运行 `python scripts/00_setup.py`，"
                f"或改用 --encoder tiny（无需下载权重）")
        enc = BertEncoder(MODEL_DIR)
        mcfg.hidden = enc.out_dim
    elif mcfg.encoder == "chinese_bert":
        from .chinese_bert import ChineseBertEncoder
        from .config import CHINESE_BERT_DIR
        if not (CHINESE_BERT_DIR / "pytorch_model.bin").exists():
            raise FileNotFoundError(
                f"未找到 ChineseBERT 权重：{CHINESE_BERT_DIR}。"
                f"请先运行 `python scripts/00b_setup_chinesebert.py`")
        enc = ChineseBertEncoder(CHINESE_BERT_DIR)
        mcfg.hidden = enc.out_dim
    elif mcfg.encoder == "electra":
        from .config import ELECTRA_DIR
        if not (ELECTRA_DIR / "pytorch_model.bin").exists():
            raise FileNotFoundError(
                f"未找到 ELECTRA 权重：{ELECTRA_DIR}。"
                f"请先运行 `python scripts/00c_setup_electra.py`")
        enc = ElectraEncoder(ELECTRA_DIR)
        mcfg.hidden = enc.out_dim
    elif mcfg.encoder == "tiny":
        enc = TinyEncoder(vocab_size, mcfg.tiny_hidden, mcfg.tiny_layers)
        mcfg.hidden = enc.out_dim
    else:
        raise ValueError(f"未知编码器 {mcfg.encoder}")
    return enc


# ------------------------------------------------------------------ 主模型
class SoftMaskedSpell(nn.Module):
    """检测网络 + 软掩码 + 纠正网络（Soft-Masked BERT, ACL 2020）。"""

    def __init__(self, vocab, mcfg: ModelConfig, assets: dict | None = None):
        super().__init__()
        self.vocab = vocab
        self.mcfg = mcfg
        self.det_enc = build_encoder(mcfg, len(vocab))
        self.cor_enc = self.det_enc if mcfg.share_encoder else build_encoder(mcfg, len(vocab))
        H = mcfg.hidden
        self.is_chinese_bert = mcfg.encoder == "chinese_bert"

        self.det_gru = nn.GRU(H, H // 2, num_layers=mcfg.det_gru_layers,
                              batch_first=True, bidirectional=True)
        self.det_clf = nn.Sequential(nn.Dropout(mcfg.dropout), nn.Linear(H, 1))
        # 初始倾向「不判错」：软掩码接近恒等映射，纠正网络先学稳，再逐步学检测
        with torch.no_grad():
            self.det_clf[1].bias.fill_(-2.0)

        self.use_pinyin = mcfg.use_pinyin and assets is not None
        self.use_shape = mcfg.use_shape and assets is not None
        fused = H
        if self.use_pinyin:
            self.py_emb = nn.Embedding(len(assets["py2id"]), mcfg.feat_dim, padding_idx=0)
            fused += mcfg.feat_dim
        if self.use_shape:
            self.sh_emb = nn.Embedding(len(assets["sh2id"]), mcfg.feat_dim, padding_idx=0)
            fused += mcfg.feat_dim
        self.fuse = nn.Linear(fused, H) if fused != H else nn.Identity()

        # 输出层：标准 BERT 绑定输入 embedding（与 MLM head 一致，收敛快）；
        # ChineseBERT 的 word embedding 只是 word/pinyin/glyph 三路输入之一，与其 fusion
        # 后的隐状态空间不对齐，绑定会显著拖慢收敛，故用独立输出头并从 embedding 初始化。
        self.cor_clf = nn.Linear(H, len(vocab), bias=False)
        if getattr(mcfg, "tie_output_emb", True):
            self.cor_clf.weight = self.det_enc.embedding_weight()
        else:
            with torch.no_grad():
                self.cor_clf.weight.copy_(self.det_enc.embedding_weight())

    def forward(self, batch: dict) -> dict:
        ids = batch["input_ids"]
        attn = batch["attention_mask"].float()

        # ChineseBERT 的拼音 id（[B,L,8]），由 Dataset 提供；旧编码器忽略该字段
        py_ids = batch.get("cb_pinyin_ids")

        # (1) 检测网络
        if self.is_chinese_bert:
            h_det = self.det_enc(input_ids=ids, attention_mask=attn, pinyin_ids=py_ids)
        else:
            h_det = self.det_enc(input_ids=ids, attention_mask=attn)
        g, _ = self.det_gru(h_det)
        p = torch.sigmoid(self.det_clf(g)).squeeze(-1) * attn     # [B, L]

        # (2) 软掩码（E3：hard_mask 时退化为 0/1 硬替换）
        e = self.det_enc.embed(ids)
        mask_vec = self.det_enc.embed(torch.full_like(ids, self.vocab.mask_id))
        w = (p > self.mcfg.det_threshold).float() if self.mcfg.hard_mask else p
        e_soft = w.unsqueeze(-1) * mask_vec + (1 - w).unsqueeze(-1) * e

        # (3) 拼音 / 字形双通道
        extras = []
        if self.use_pinyin:
            extras.append(self.py_emb(batch["py_ids"]))
        if self.use_shape:
            extras.append(self.sh_emb(batch["sh_ids"]))
        if extras:
            e_soft = self.fuse(torch.cat([e_soft, *extras], dim=-1))

        # (4) 纠正网络
        if self.is_chinese_bert:
            # 软掩码替换 word 部分；pinyin/glyph 仍用原输入（音形先验来自原字）
            h_cor = self.cor_enc(input_ids=ids, pinyin_ids=py_ids,
                                 inputs_embeds=e_soft, attention_mask=attn)
        else:
            h_cor = self.cor_enc(inputs_embeds=e_soft, attention_mask=attn)
        logits = self.cor_clf(h_cor)
        return {"det_prob": p, "logits": logits}


class DirectTagger(nn.Module):
    """B2 基线：把纠正直接当序列标注，无检测分支、无软掩码。"""

    def __init__(self, vocab, mcfg: ModelConfig):
        super().__init__()
        self.vocab = vocab
        self.enc = build_encoder(mcfg, len(vocab))
        self.clf = nn.Linear(mcfg.hidden, len(vocab), bias=False)
        self.clf.weight = self.enc.embedding_weight()  # 与主模型同等条件，保证对比公平
        self.is_chinese_bert = mcfg.encoder == "chinese_bert"

    def forward(self, batch: dict) -> dict:
        if self.is_chinese_bert:
            h = self.enc(input_ids=batch["input_ids"],
                         pinyin_ids=batch.get("cb_pinyin_ids"),
                         attention_mask=batch["attention_mask"].float())
        else:
            h = self.enc(input_ids=batch["input_ids"],
                         attention_mask=batch["attention_mask"].float())
        return {"logits": self.clf(h)}


# ------------------------------------------------------------------ 损失
def compute_loss(out: dict, batch: dict, lambda_det: float = 0.5,
                 det_pos_weight: float = 8.0) -> tuple[torch.Tensor, dict]:
    """联合损失。两处类别不平衡处理是收敛的关键：

    - 纠正分支：错误位置占比不足 5%，对错误位置加权；
    - 检测分支：正负样本约 1:20，用 pos_weight 防止网络退化成「全部不判错」。
    """
    m = batch["attention_mask"].bool()
    tgt = batch["tgt_ids"][m]
    lbl = batch["det_labels"][m] if "det_labels" in batch else None
    per_token = F.cross_entropy(out["logits"][m], tgt, reduction="none")
    if lbl is not None:
        w = 1.0 + 2.0 * lbl
        cor = (per_token * w).sum() / w.sum()
    else:
        cor = per_token.mean()
    parts = {"correction": float(cor.detach())}
    if "det_prob" in out and lbl is not None:
        per_det = F.binary_cross_entropy(out["det_prob"][m], lbl, reduction="none")
        dw = torch.where(lbl > 0, det_pos_weight, 1.0)
        det = (per_det * dw).sum() / dw.sum()
        parts["detection"] = float(det.detach())
        loss = lambda_det * det + cor
    else:
        loss = cor
    parts["total"] = float(loss.detach())
    return loss, parts


# ------------------------------------------------------------------ 解码
@torch.no_grad()
def decode_batch(model: nn.Module, batch: dict, apply_det: bool = True,
                 threshold: float = 0.5, topk: int = 1,
                 out: dict | None = None, reranker=None) -> list[dict]:
    """把模型输出转成统一预测格式。

    apply_det=True：只在检测网络判错的位置应用改动（压低过纠正）；
    apply_det=False：全句直接取 argmax（B2 基线使用）。
    out：可传入预先算好的模型输出，用于在同一批 logits 上扫描多个阈值。
    reranker：可选 CandidateReranker；给定时用 top-k 音形+bigram 重排替代 top1，
              只在检测判错位置生效，默认 None 保持原解码行为不变。
    """
    model.eval()
    if out is None:
        out = model(batch)
    logits = out["logits"]
    if reranker is not None:
        det = out.get("det_prob")
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        return reranker.rerank(logprobs, det, batch, threshold)
    probs = torch.softmax(logits, dim=-1)
    top_prob, top_id = probs.topk(topk, dim=-1)
    ids = batch["input_ids"]
    det = out.get("det_prob")
    preds = []
    for b, src in enumerate(batch["src"]):
        chars = list(src)
        det_pos = set()
        for i, ch in enumerate(chars):
            if i >= ids.shape[1]:
                break
            if det is not None and det[b, i].item() >= threshold:
                det_pos.add(i)
            if (det is None or not apply_det or i in det_pos):
                cand = model.vocab.itos[top_id[b, i, 0].item()]
                # 只接受单个汉字（避免 [unused] / 符号被写进句子）
                if len(cand) == 1 and ("\u4e00" <= cand <= "\u9fff"):
                    chars[i] = cand
        preds.append({"id": batch["id"][b], "sentence": "".join(chars),
                      "det_pos": det_pos if det is not None else
                      {i for i, (a, c) in enumerate(zip(src, "".join(chars))) if a != c},
                      "confidence": float(top_prob[b, :, 0].max().item())})
    return preds
