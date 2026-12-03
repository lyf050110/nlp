"""适配 transformers 5.x 的 ChineseBERT 编码器（ShannonAI/ChineseBERT-base, ACL2021）。

官方实现依赖 `transformers.modeling_bert.BertEncoder`（旧路径，5.x 已迁移），
这里复刻其核心：

    word = word_emb(input_ids)                # [B,L,H]
    pinyin = Conv1d(MaxPool(emb(pinyin_ids)))  # [B,L,H]，每字 8 个拼音字母 id
    glyph  = glyph_map(glyph_emb(input_ids))   # [B,L,H]，字形图片展平 1728 维
    fusion = map_fc(concat[word, pinyin, glyph])
    fusion = LayerNorm(fusion + pos + token_type)
    out = BertEncoder(fusion)

对外接口与 BertEncoder 完全一致：embed() / embedding_weight() / forward()，
可直接替换 SoftMaskedSpell 的 det_enc / cor_enc，软掩码作用在 word embedding 上，
pinyin/glyph 两路是 ChineseBERT 自带的音形先验，与本项目的外挂拼音通道互补。

权重来源：ShannonAI/ChineseBERT-base/pytorch_model.bin（键带 `bert.` 前缀）。
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CHINESE_BERT_DIR
from .utils import get_logger

log = get_logger()

_BUILDER_CACHE: dict[tuple, "PinyinIdBuilder"] = {}


def get_pinyin_builder(cfg_dir: Path | str | None = None) -> "PinyinIdBuilder":
    """带缓存的 PinyinIdBuilder，避免每个 batch/每处重复读取 json。"""
    key = (str(cfg_dir),) if cfg_dir else ("default",)
    if key not in _BUILDER_CACHE:
        _BUILDER_CACHE[key] = PinyinIdBuilder(cfg_dir)
    return _BUILDER_CACHE[key]


def maybe_cb_py(mcfg):
    """若编码器是 ChineseBERT，返回拼音 id builder；否则 None（不改旧行为）。"""
    return get_pinyin_builder() if getattr(mcfg, "encoder", "") == "chinese_bert" else None


def load_vocab(payload):
    """按 checkpoint 输出层行数裁剪词表，避免 vocab.txt 尾部空行造成的虚假 id 越界。"""
    from .features import CharVocab
    itos = list(payload["vocab_itos"])
    out_w = payload.get("model_state", {}).get("cor_clf.weight")
    if out_w is not None and len(itos) > out_w.shape[0]:
        itos = itos[:out_w.shape[0]]
    return CharVocab(itos)


# TONE3 -> 8 个字母 id 的官方映射（pypinyin.Style.TONE3 + heteronym）
def _load_json(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


class PinyinIdBuilder:
    """把汉字串转成 ChineseBERT 需要的 pinyin_ids: [L, 8]。

    pinyin2tensor.json 覆盖 1376 个常用 TONE3 音节；未覆盖时按字母表逐字编码，
    非汉字/未知字符填 8 个 0（官方 padding）。
    """

    def __init__(self, cfg_dir: Path | str | None = None):
        d = Path(cfg_dir) if cfg_dir else Path(CHINESE_BERT_DIR) / "config"
        self.pinyin2tensor = _load_json(d / "pinyin2tensor.json")
        pm = _load_json(d / "pinyin_map.json")
        self.char2idx = pm["char2idx"]
        try:
            from pypinyin import pinyin, Style
            self._pinyin, self._style = pinyin, Style.TONE3
        except ImportError as e:
            raise ImportError("ChineseBERT 需要 pypinyin，请先 pip install pypinyin") from e

    def encode(self, s: str) -> list[list[int]]:
        # heteronym=True + 取第一个读音，与官方 dataset 一致
        plist = self._pinyin(s, style=self._style, heteronym=True,
                             errors=lambda x: [["not chinese"] for _ in x])
        out: list[list[int]] = []
        for item in plist:
            py = item[0] if item else "not chinese"
            if py == "not chinese":
                out.append([0] * 8)
            elif py in self.pinyin2tensor:
                out.append(self.pinyin2tensor[py])
            else:
                ids = [0] * 8
                for i, ch in enumerate(py[:8]):
                    if ch not in self.char2idx:
                        ids = [0] * 8
                        break
                    ids[i] = self.char2idx[ch]
                out.append(ids)
        return out


class PinyinEmbedding(nn.Module):
    def __init__(self, embedding_size: int, pinyin_out_dim: int, char2idx: dict):
        super().__init__()
        self.embedding = nn.Embedding(len(char2idx), embedding_size)
        self.conv = nn.Conv1d(embedding_size, pinyin_out_dim, kernel_size=2, stride=1)

    def forward(self, pinyin_ids: torch.Tensor) -> torch.Tensor:
        # pinyin_ids: [B, L, 8]
        e = self.embedding(pinyin_ids)              # [B,L,8,E]
        B, L, P, E = e.shape
        v = e.view(-1, P, E).permute(0, 2, 1)      # [B*L, E, P]
        c = self.conv(v)                            # [B*L, H, P-1]
        c = F.max_pool1d(c, c.shape[-1])            # [B*L, H, 1]
        return c.view(B, L, -1)


class GlyphEmbedding(nn.Module):
    """字形 embedding：直接从权重加载 23236x1728，不依赖 npy 文件（权重里已含）。"""

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(input_ids)


class FusionEmbeddings(nn.Module):
    def __init__(self, config, char2idx: dict):
        super().__init__()
        H, V = config.hidden_size, config.vocab_size
        self.word_embeddings = nn.Embedding(V, H, padding_idx=0)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, H)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, H)
        self.pinyin_embeddings = PinyinEmbedding(128, H, char2idx)
        self.glyph_embeddings = GlyphEmbedding(V, 1728)
        self.glyph_map = nn.Linear(1728, H)
        self.map_fc = nn.Linear(H * 3, H)
        self.LayerNorm = nn.LayerNorm(H, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.register_buffer("position_ids",
                             torch.arange(config.max_position_embeddings).expand((1, -1)))

    def forward(self, input_ids=None, pinyin_ids=None, inputs_embeds=None,
                attention_mask=None, token_type_ids=None, position_ids=None):
        B, L = (input_ids if input_ids is not None else inputs_embeds).shape[:2]
        if position_ids is None:
            position_ids = self.position_ids[:, :L]
        if token_type_ids is None:
            token_type_ids = torch.zeros(B, L, dtype=torch.long,
                                         device=self.position_ids.device)
        word = self.word_embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        py = self.pinyin_embeddings(pinyin_ids)
        gl = self.glyph_map(self.glyph_embeddings(input_ids))
        fusion = self.map_fc(torch.cat([word, py, gl], dim=-1))
        fusion = fusion + self.position_embeddings(position_ids) + \
            self.token_type_embeddings(token_type_ids)
        return self.dropout(self.LayerNorm(fusion))


class ChineseBertEncoder(nn.Module):
    """与 BertEncoder 同接口的 ChineseBERT 编码器。"""

    def __init__(self, path: Path | str | None = None):
        super().__init__()
        from transformers import BertConfig
        from transformers.models.bert.modeling_bert import BertEncoder
        d = Path(path) if path else Path(CHINESE_BERT_DIR)
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        bc = BertConfig(**{k: v for k, v in cfg.items()
                           if k in BertConfig.__dataclass_fields__})
        # 单独使用 BertEncoder 时显式指定 eager attention，避免 5.x 的 interface 警告
        bc._attn_implementation = "eager"
        self.config = bc
        pm = _load_json(d / "config" / "pinyin_map.json")
        self.embeddings = FusionEmbeddings(bc, pm["char2idx"])
        self.encoder = BertEncoder(bc)
        self.out_dim = bc.hidden_size

        sd = torch.load(d / "pytorch_model.bin", map_location="cpu", weights_only=True)
        # 官方 ckpt 键为 bert.embeddings.* / bert.encoder.layer.*；去掉 bert. 前缀
        emb_keys = {}
        enc_keys = {}
        for k, v in sd.items():
            if k.startswith("bert.embeddings."):
                # 官方键 bert.embeddings.word_embeddings.* -> 本类 word_embeddings.*
                # 注意 pinyin_embeddings/glyph_embeddings 在本类里是子模块，键要带前缀
                sub = k[len("bert.embeddings."):]
                if sub.startswith("pinyin_embeddings.") or sub.startswith("glyph_embeddings."):
                    emb_keys[sub] = v
                elif sub.startswith("glyph_map.") or sub.startswith("map_fc.") \
                        or sub.startswith("LayerNorm.") or sub.startswith("position_embeddings.") \
                        or sub.startswith("token_type_embeddings.") or sub.startswith("word_embeddings.") \
                        or sub == "position_ids":
                    emb_keys[sub] = v
            elif k.startswith("bert.encoder."):
                # 新版 BertEncoder 期望 layer.*（无 encoder. 前缀）
                enc_keys[k[len("bert.encoder."):]] = v
        r1 = self.embeddings.load_state_dict(emb_keys, strict=False)
        r2 = self.encoder.load_state_dict(enc_keys, strict=False)
        log.info(f"ChineseBERT 权重加载：embeddings missing={len(r1.missing_keys)} "
                 f"unexpected={len(r1.unexpected_keys)}; encoder missing={len(r2.missing_keys)} "
                 f"unexpected={len(r2.unexpected_keys)}")
        if r1.missing_keys or r2.missing_keys:
            log.warning(f"missing: {r1.missing_keys[:3]} {r2.missing_keys[:3]}")

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        """只取 word embedding，供软掩码替换（复现论文的 e_i / e_[MASK]）。"""
        return self.embeddings.word_embeddings(ids)

    def embedding_weight(self) -> torch.Tensor:
        return self.embeddings.word_embeddings.weight

    def forward(self, input_ids: torch.Tensor | None = None,
                inputs_embeds: torch.Tensor | None = None,
                attention_mask: torch.Tensor | None = None,
                pinyin_ids: torch.Tensor | None = None,
                token_type_ids: torch.Tensor | None = None) -> torch.Tensor:
        fusion = self.embeddings(input_ids=input_ids, pinyin_ids=pinyin_ids,
                                 inputs_embeds=inputs_embeds,
                                 attention_mask=attention_mask,
                                 token_type_ids=token_type_ids)
        # transformers 5.x 的 BertEncoder 直接吃 [B,1,1,L] 的加法 mask（0 / -inf），
        # 不再像旧版那样内部把 0/1 转成 extended。这里手动转换。
        ext_mask = None
        if attention_mask is not None:
            if attention_mask.dim() == 2:
                ext_mask = (1.0 - attention_mask[:, None, None, :].to(fusion.dtype)) * \
                    torch.finfo(fusion.dtype).min
            else:
                ext_mask = attention_mask
        out = self.encoder(fusion, attention_mask=ext_mask)
        return out.last_hidden_state
