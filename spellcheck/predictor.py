"""对外推理接口：加载 checkpoint，提供单句/批量的结构化纠错结果。

上层（CLI / Gradio / Flask）只依赖这个类，模型实现细节可以后续迭代替换。
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import torch

from .config import ModelConfig, CKPT_DIR, resolve_device
from .data import SpellDataset, collate
from .features import CharVocab, FeatureEncoder, load_assets
from .models import SoftMaskedSpell, DirectTagger, decode_batch
from .utils import get_logger

log = get_logger()


def _rows_from_texts(texts: Iterable[str]) -> list[dict]:
    return [{"id": f"q_{i:05d}", "src": t, "tgt": t, "errors": []}
            for i, t in enumerate(texts)]


class SpellCorrector:
    def __init__(self, ckpt: str | Path, device: str = "auto",
                 threshold: float | None = None, apply_det: bool = True):
        self.device = resolve_device(device)
        path = Path(ckpt)
        if not path.exists():
            raise FileNotFoundError(f"找不到 checkpoint: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.vocab = CharVocab(payload["vocab_itos"])
        mcfg = ModelConfig(**payload["model_cfg"])
        self.mcfg = mcfg
        # 未显式指定时沿用 checkpoint 里调优过的阈值
        self.threshold = threshold if threshold is not None else mcfg.det_threshold
        self.apply_det = apply_det
        assets = load_assets()
        self.feat = FeatureEncoder(assets) if (mcfg.use_pinyin or mcfg.use_shape) and assets else None
        kind = payload.get("model_kind", "softmasked")
        if kind == "tagger":
            self.model = DirectTagger(self.vocab, mcfg)
        else:
            self.model = SoftMaskedSpell(self.vocab, mcfg,
                                         assets if (mcfg.use_pinyin or mcfg.use_shape) else None)
        self.model.load_state_dict(payload["model_state"])
        self.model.to(self.device).eval()
        log.info(f"已加载 {path.name}（epoch {payload.get('epoch', '?')}, 编码器 {mcfg.encoder}）")

    @classmethod
    def auto(cls, run_name: str = "main", **kw) -> "SpellCorrector":
        return cls(CKPT_DIR / f"{run_name}.pt", **kw)

    @torch.no_grad()
    def correct_batch(self, texts: list[str], batch_size: int = 16) -> list[dict]:
        from torch.utils.data import DataLoader
        rows = _rows_from_texts(texts)
        dl = DataLoader(SpellDataset(rows, self.vocab, self.feat),
                        batch_size=batch_size, shuffle=False, collate_fn=collate)
        out = []
        for batch in dl:
            b = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
            preds = decode_batch(self.model, b, apply_det=self.apply_det,
                                 threshold=self.threshold)
            # 再取一次 det/logits 用于置信度展示
            raw = self.model(b)
            for j, (p, src) in enumerate(zip(preds, batch["src"])):
                det = raw.get("det_prob")
                changes = []
                for i, (a, c) in enumerate(zip(src, p["sentence"])):
                    if a != c:
                        changes.append({
                            "pos": i, "wrong": a, "correct": c,
                            "p_error": round(float(det[j, i].item()), 4) if det is not None else None,
                        })
                out.append({
                    "original": src,
                    "corrected": p["sentence"],
                    "errors": changes,
                    "n_changes": len(changes),
                    "det_pos": sorted(p["det_pos"]),
                })
        return out

    def correct(self, text: str) -> dict:
        return self.correct_batch([text])[0]
