"""批量推理与评测封装。"""
from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from .data import SpellDataset, collate
from .metrics import evaluate_predictions, score_of
from .models import decode_batch
from .utils import get_logger

log = get_logger()


def predict_rows(model, rows, vocab, feat=None, batch_size: int = 16,
                 device: str = "cpu", apply_det: bool = True,
                 threshold: float = 0.5, max_n: int = -1,
                 reranker=None, cb_py=None) -> list[dict]:
    """对统一格式的 rows 做推理，返回 predictions。"""
    if max_n > 0:
        rows = rows[:max_n]
    if cb_py is None and getattr(getattr(model, "mcfg", None), "encoder", "") == "chinese_bert":
        from .chinese_bert import maybe_cb_py
        cb_py = maybe_cb_py(model.mcfg)
    ds = SpellDataset(rows, vocab, feat, cb_py=cb_py)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
    model.eval()
    preds = []
    with torch.no_grad():
        for batch in dl:
            b = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
            preds.extend(decode_batch(model, b, apply_det=apply_det, threshold=threshold,
                                      reranker=reranker))
    return preds


def evaluate_model(model, rows, vocab, feat=None, assets=None,
                   batch_size: int = 16, device: str = "cpu",
                   apply_det: bool = True, threshold: float = 0.5,
                   max_n: int = -1, reranker=None, cb_py=None) -> dict:
    preds = predict_rows(model, rows, vocab, feat, batch_size, device,
                         apply_det, threshold, max_n, reranker, cb_py=cb_py)
    return evaluate_predictions(rows[:max_n] if max_n > 0 else rows, preds, assets)
