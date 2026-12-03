"""在验证集上自动搜索检测阈值。

固定 0.5 并不合理：检测分支输出的概率分布随编码器、训练轮次变化很大，
而阈值直接决定「哪些位置允许被改」，对句级 F1 与过纠正率影响极大。
本模块只做一次前向，然后在同一批 logits 上扫描阈值，开销很小。

只按 F1 选阈值会系统性偏低：SIGHAN 的 dev 几乎全是错句，优化目标偏向召回，
放到真实场景（大多数输入本来就是对的）就会频繁误改。
因此先用「所有真实正确字符位置」的 p_error 分位数定一个下限，
保证被判错的正确字不超过 0.5%，再在候选里按 F1 选。
"""
from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from .data import SpellDataset, collate
from .metrics import evaluate_predictions, score_of
from .models import decode_batch
from .utils import get_logger

log = get_logger()

DEFAULT_CANDIDATES = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
                      0.55, 0.60, 0.65, 0.70, 0.75, 0.80]


@torch.no_grad()
def tune_threshold(model, rows: list[dict], vocab, feat, assets, device: str,
                   batch_size: int = 16, apply_det: bool = True,
                   candidates=None, max_rows: int = -1,
                   clean_calibrate: bool = True, cb_py=None) -> tuple[float, dict]:
    """返回 (最优阈值, 该阈值下的完整评测结果)。

    clean_calibrate=False 时退回「只按 dev F1 选阈值」的旧口径，
    供 E1~E5 消融实验保持历史数字可复现。
    """
    if not apply_det or not rows:
        return 0.5, {}
    if cb_py is None and getattr(getattr(model, "mcfg", None), "encoder", "") == "chinese_bert":
        from .chinese_bert import maybe_cb_py
        cb_py = maybe_cb_py(model.mcfg)
    rows = rows[:max_rows] if max_rows > 0 else rows
    dl = DataLoader(SpellDataset(rows, vocab, feat, cb_py=cb_py), batch_size=batch_size,
                    shuffle=False, collate_fn=collate)
    model.eval()
    cached = []
    for batch in dl:
        b = {k: v.to(device) if isinstance(v, torch.Tensor) else v
             for k, v in batch.items()}
        with torch.no_grad():
            out = model(b)
        # 正确字符位置的掩码（含「有错句里的正确字」），放到 CPU 供分位数统计
        clean_mask = None
        if "det_labels" in b:
            clean_mask = (b["attention_mask"].bool() &
                          (b["det_labels"] == 0)).detach().cpu()
        # logits 是 [B, L, 21128]，全部留在 GPU 会占数 GB；挪到 CPU 只存一次
        cached.append((b, {k: (v.detach().float().cpu() if torch.is_tensor(v) else v)
                           for k, v in out.items()}, clean_mask))

    def clean_quantile(q: float = 0.995) -> float:
        vals = [out["det_prob"][cm] for _, out, cm in cached
                if cm is not None and "det_prob" in out]
        vals = [v.flatten() for v in vals if v.numel() > 0]
        if not vals:
            return 0.5
        return float(torch.quantile(torch.cat(vals), q))

    if clean_calibrate:
        q995 = clean_quantile()
        # 上限 0.80：校准值过高时仍保留可纠错的空间；下限 0.50：不过度压低老模型
        lower = min(max(q995, 0.50), 0.80)
        pool = [t for t in (candidates or DEFAULT_CANDIDATES) if t >= lower - 1e-6]
        if not pool:
            pool = [max(candidates or DEFAULT_CANDIDATES)]
        log.info(f"干净位置 p_error 的 99.5% 分位数={q995:.3f} -> 候选阈值下限 {lower:.2f}")
    else:
        pool = list(candidates or DEFAULT_CANDIDATES)
        log.info("阈值口径：仅按 dev F1 选（消融实验，不做干净位置校准）")

    best_t, best_score, best_res = 0.5, -1e9, {}
    for t in pool:
        preds = []
        for b, out, _ in cached:
            preds.extend(decode_batch(model, b, apply_det=apply_det,
                                      threshold=t, out=out))
        res = evaluate_predictions(rows, preds, assets)
        s = score_of(res)
        if s > best_score:
            best_t, best_score, best_res = t, s, res
    log.info(f"阈值调优: {len(pool)} 个候选 -> "
             f"t={best_t:.2f} (dev 句级 F1 {best_res['sentence']['f1']:.4f}, "
             f"过纠正 {best_res['over_correction_rate']:.4f})")
    return best_t, best_res
