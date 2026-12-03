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
                 threshold: float | None = None, apply_det: bool = True,
                 use_rerank: bool = False):
        self.device = resolve_device(device)
        path = Path(ckpt)
        if not path.exists():
            raise FileNotFoundError(f"找不到 checkpoint: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        from .chinese_bert import load_vocab
        self.vocab = load_vocab(payload)
        mcfg = ModelConfig(**payload["model_cfg"])
        self.mcfg = mcfg
        # 未显式指定时沿用 checkpoint 里调优过的阈值
        self.threshold = threshold if threshold is not None else mcfg.det_threshold
        self.apply_det = apply_det
        assets = load_assets()
        self.assets = assets
        self.feat = FeatureEncoder(assets) if (mcfg.use_pinyin or mcfg.use_shape) and assets else None
        from .chinese_bert import maybe_cb_py
        self.cb_py = maybe_cb_py(mcfg)
        kind = payload.get("model_kind", "softmasked")
        if kind == "tagger":
            self.model = DirectTagger(self.vocab, mcfg)
        else:
            self.model = SoftMaskedSpell(self.vocab, mcfg,
                                         assets if (mcfg.use_pinyin or mcfg.use_shape) else None)
        self.model.load_state_dict(payload["model_state"])
        self.model.to(self.device).eval()
        # 候选重排：top-k 音形 + bigram 重打分，默认关闭
        self.reranker = None
        if use_rerank and assets:
            import json as _json
            from .rerank import NgramLM, CandidateReranker
            from .data import read_jsonl
            from .config import DATA_PROCESSED
            train_rows = read_jsonl(DATA_PROCESSED / "train.jsonl")
            res_dir = Path(__file__).resolve().parent.parent / "outputs" / "results"
            # 优先用该模型专属的重排配置，回退到通用配置
            best_path = res_dir / f"rerank_config_{path.stem}.json"
            if not best_path.exists():
                best_path = res_dir / "rerank_config.json"
            if best_path.exists():
                cfg = _json.loads(best_path.read_text(encoding="utf-8"))["best"]
                w_lm, w_form, margin = cfg["w_lm"], cfg["w_form"], cfg["margin"]
            else:
                w_lm, w_form, margin = 0.6, 0.2, 0.5
            self.reranker = CandidateReranker(
                self.vocab, assets, NgramLM(train_rows), topk=8,
                w_lm=w_lm, w_form=w_form, margin=margin)
            log.info(f"已启用候选重排（w_lm={w_lm}, w_form={w_form}, margin={margin}）")
        log.info(f"已加载 {path.name}（epoch {payload.get('epoch', '?')}, 编码器 {mcfg.encoder}）")

    @classmethod
    def auto(cls, run_name: str = "main", **kw) -> "SpellCorrector":
        return cls(CKPT_DIR / f"{run_name}.pt", **kw)

    @torch.no_grad()
    def correct_batch(self, texts: list[str], batch_size: int = 16) -> list[dict]:
        from torch.utils.data import DataLoader
        rows = _rows_from_texts(texts)
        dl = DataLoader(SpellDataset(rows, self.vocab, self.feat, cb_py=self.cb_py),
                        batch_size=batch_size, shuffle=False, collate_fn=collate)
        out = []
        for batch in dl:
            b = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
            preds = decode_batch(self.model, b, apply_det=self.apply_det,
                                 threshold=self.threshold, reranker=self.reranker)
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
