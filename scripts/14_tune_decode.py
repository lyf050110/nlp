"""14_tune_decode.py —— 联合搜索「检测阈值 × 重排超参」，只调解码不训练。

背景
----
失败案例诊断（SIGHAN15 test, n=628）显示：完全漏检 26.4%、部分漏检 9.2%，
而「检出但改错」只占 4.0%，过纠正率 0.0028。说明当前阈值 0.80 过于保守，
把召回牺牲掉了。本脚本把阈值与 (w_lm, w_form, margin) 放进同一个网格搜索，
让检测多报、靠 bigram LM 把误报压回去。

效率
----
对 dev 只做一次前向，把 log_softmax 结果以 fp16 缓存在内存（约 1GB），
之后每组超参只重跑解码（纯 Python + topk），450 组约 3 分钟。

防过拟合
----
dev 拆成 A/B 两折（固定种子）：A 折选参、B 折验证。只有 B 折也提升，
才算真的泛化。最后用真实前向复核最优参数，避免 fp16 缓存引入偏差。
"""
from __future__ import annotations

import argparse
import itertools
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from spellcheck.chinese_bert import load_vocab, maybe_cb_py  # noqa: E402
from spellcheck.config import (CKPT_DIR, DATA_PROCESSED, RESULT_DIR,  # noqa: E402
                               ModelConfig, resolve_device)
from spellcheck.data import SpellDataset, collate, read_jsonl  # noqa: E402
from spellcheck.evaluator import predict_rows  # noqa: E402
from spellcheck.features import FeatureEncoder, load_assets  # noqa: E402
from spellcheck.metrics import evaluate_predictions, score_of  # noqa: E402
from spellcheck.models import SoftMaskedSpell  # noqa: E402
from spellcheck.rerank import CandidateReranker, NgramLM  # noqa: E402
from spellcheck.utils import get_logger, save_json  # noqa: E402

log = get_logger()
BATCH = 32
TOPK = 8

# 基线 = 当前正式版配置
BASELINE = {"threshold": 0.80, "w_lm": 1.0, "w_form": 0.4, "margin": 1.5}

THRS = [0.45, 0.55, 0.65, 0.75, 0.80]
WLMS = [0.0, 0.6, 1.0, 1.5, 2.0, 3.0]
WFORM = [0.2, 0.4, 0.8]
MARGINS = [0.3, 0.5, 1.0, 1.5, 2.5]


def load(run: str, device: str):
    p = torch.load(CKPT_DIR / f"{run}.pt", map_location="cpu", weights_only=False)
    vocab = load_vocab(p)
    mcfg = ModelConfig(**p["model_cfg"])
    assets = load_assets()
    need_feat = (mcfg.use_pinyin or mcfg.use_shape) and assets
    feat = FeatureEncoder(assets) if need_feat else None
    model = SoftMaskedSpell(vocab, mcfg, assets if need_feat else None)
    model.load_state_dict(p["model_state"])
    model.to(device).eval()
    log.info(f"已加载 {run}.pt（编码器 {mcfg.encoder}，阈值 {mcfg.det_threshold}）")
    return model, vocab, feat, assets, mcfg


def build_cache(model, rows, vocab, feat, cb_py, device):
    """一次前向，缓存 log_softmax（fp16/CPU）与检测概率。"""
    dl = DataLoader(SpellDataset(rows, vocab, feat, cb_py=cb_py),
                    batch_size=BATCH, shuffle=False, collate_fn=collate)
    cache = []
    with torch.no_grad():
        for batch in dl:
            b = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                 for k, v in batch.items()}
            out = model(b)
            lp = torch.log_softmax(out["logits"].float(), dim=-1).half().cpu()
            det = out["det_prob"].float().cpu()
            cache.append({"lp": lp, "det": det,
                          "src": list(b["src"]), "id": list(b["id"])})
    return cache


def decode(cache, rk: CandidateReranker, thr: float, device: str) -> list[dict]:
    preds: list[dict] = []
    for c in cache:
        preds += rk.rerank(c["lp"].float().to(device), c["det"].to(device),
                           {"src": c["src"], "id": c["id"]}, thr)
    return preds


def eval_idx(preds, rows, idxs, assets):
    return evaluate_predictions([rows[i] for i in idxs],
                                [preds[i] for i in idxs], assets)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="main_v4_py_v3")
    ap.add_argument("--device", default=None)
    ap.add_argument("--full-grid", action="store_true",
                    help="跑完整 450 组网格（默认只跑粗网格 + 邻域细搜）")
    a = ap.parse_args()

    device = a.device or resolve_device()
    model, vocab, feat, assets, mcfg = load(a.run_name, device)
    cb_py = maybe_cb_py(mcfg)

    dev = read_jsonl(DATA_PROCESSED / "dev.jsonl")
    train = read_jsonl(DATA_PROCESSED / "train.jsonl")
    lm = NgramLM(train)  # 与 10_tune_rerank.py 一致：只用 train，不碰 synth/测试集
    log.info(f"dev={len(dev)} 句；LM 词表 {lm.V}")

    cache = build_cache(model, dev, vocab, feat, cb_py, device)
    log.info("前向缓存完成")

    n = len(dev)
    idxs = list(range(n))
    random.Random(100).shuffle(idxs)
    cut = int(n * 0.6)
    fold_a, fold_b = idxs[:cut], idxs[cut:]

    def run_one(threshold, w_lm, w_form, margin):
        rk = CandidateReranker(vocab, assets, lm, topk=TOPK,
                               w_lm=w_lm, w_form=w_form, margin=margin)
        preds = decode(cache, rk, threshold, device)
        return preds, {
            "full": eval_idx(preds, dev, list(range(n)), assets),
            "A": eval_idx(preds, dev, fold_a, assets),
            "B": eval_idx(preds, dev, fold_b, assets),
        }

    # 基线
    base_preds, base_res = run_one(**BASELINE)
    log.info(f"基线 dev score={score_of(base_res['full']):.4f} "
             f"sentF1={base_res['full']['sentence']['f1']:.4f}")

    # 网格
    if a.full_grid:
        grid = list(itertools.product(THRS, WLMS, WFORM, MARGINS))
    else:
        grid = list(itertools.product(THRS, WLMS, [0.4], [0.5, 1.5]))
    log.info(f"搜索 {len(grid)} 组")

    results = []
    for i, (thr, wl, wf, mg) in enumerate(grid, 1):
        preds, res = run_one(thr, wl, wf, mg)
        results.append({
            "threshold": thr, "w_lm": wl, "w_form": wf, "margin": mg,
            "score_full": round(score_of(res["full"]), 4),
            "score_A": round(score_of(res["A"]), 4),
            "score_B": round(score_of(res["B"]), 4),
            "sent_f1": round(res["full"]["sentence"]["f1"], 4),
            "det_f1": round(res["full"]["detection"]["f1"], 4),
            "cor_f1": round(res["full"]["correction"]["f1"], 4),
            "over": round(res["full"]["over_correction_rate"], 5),
        })
        if i % 20 == 0:
            log.info(f"  {i}/{len(grid)} 当前最优 score="
                     f"{max(r['score_full'] for r in results):.4f}")

    results.sort(key=lambda r: -r["score_full"])
    best = results[0]
    # A 折选参 → B 折验证（干净的泛化检验）
    best_a = max(results, key=lambda r: r["score_A"])

    log.info(f"全 dev 最优: {best}")
    log.info(f"A 折最优: thr={best_a['threshold']} w_lm={best_a['w_lm']} "
             f"w_form={best_a['w_form']} margin={best_a['margin']} "
             f"| B 折 score {best_a['score_B']:.4f} vs 基线 {score_of(base_res['B']):.4f}")

    # ---- 真实前向复核最优参数（避免 fp16 缓存偏差） ----
    def real_eval(thr, wl, wf, mg):
        rk = CandidateReranker(vocab, assets, lm, topk=TOPK,
                               w_lm=wl, w_form=wf, margin=mg)
        preds = predict_rows(model, dev, vocab, feat, BATCH, device,
                             apply_det=True, threshold=thr, reranker=rk,
                             cb_py=cb_py)
        return evaluate_predictions(dev, preds, assets)

    verify = real_eval(best["threshold"], best["w_lm"], best["w_form"], best["margin"])
    log.info(f"真实前向复核: sentF1={verify['sentence']['f1']:.4f} "
             f"detF1={verify['detection']['f1']:.4f} corF1={verify['correction']['f1']:.4f} "
             f"over={verify['over_correction_rate']:.5f}")

    # ---- 输出 ----
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    save_json({
        "run_name": a.run_name,
        "baseline": BASELINE,
        "baseline_score": round(score_of(base_res["full"]), 4),
        "best": {k: best[k] for k in ("threshold", "w_lm", "w_form", "margin")},
        "best_score": best["score_full"],
        "best_on_fold_a": {k: best_a[k] for k in ("threshold", "w_lm", "w_form", "margin")},
        "fold_b_check": {
            "best_a_score": best_a["score_B"],
            "baseline_score": round(score_of(base_res["B"]), 4),
            "n": len(fold_b),
        },
        "verified_full": {
            "sent_f1": round(verify["sentence"]["f1"], 4),
            "det_f1": round(verify["detection"]["f1"], 4),
            "cor_f1": round(verify["correction"]["f1"], 4),
            "over": round(verify["over_correction_rate"], 5),
        },
        "top10": results[:10],
    }, RESULT_DIR / f"decode_tune_{a.run_name}.json")

    lines = [
        f"# 解码参数联合搜索：{a.run_name}",
        "",
        f"dev {n} 句（A 折 {len(fold_a)} / B 折 {len(fold_b)}），网格 {len(grid)} 组。",
        f"基线：阈值 {BASELINE['threshold']}，重排 (w_lm={BASELINE['w_lm']}, "
        f"w_form={BASELINE['w_form']}, margin={BASELINE['margin']})",
        "",
        "## 基线 vs 最优",
        "",
        "| 配置 | 阈值 | w_lm | w_form | margin | 句级 F1 | 检测 F1 | 纠正 F1 | 过纠正 | score |",
        "|---|---|---|---|---|---|---|---|---|---|",
        f"| 基线 | {BASELINE['threshold']} | {BASELINE['w_lm']} | {BASELINE['w_form']} "
        f"| {BASELINE['margin']} | {base_res['full']['sentence']['f1']:.4f} "
        f"| {base_res['full']['detection']['f1']:.4f} "
        f"| {base_res['full']['correction']['f1']:.4f} "
        f"| {base_res['full']['over_correction_rate']:.5f} "
        f"| {score_of(base_res['full']):.4f} |",
        f"| **最优** | {best['threshold']} | {best['w_lm']} | {best['w_form']} "
        f"| {best['margin']} | {best['sent_f1']:.4f} | {best['det_f1']:.4f} "
        f"| {best['cor_f1']:.4f} | {best['over']:.5f} | {best['score_full']:.4f} |",
        "",
        "## 过拟合检验（A 折选参 → B 折验证）",
        "",
        f"A 折最优：阈值 {best_a['threshold']}、w_lm={best_a['w_lm']}、"
        f"w_form={best_a['w_form']}、margin={best_a['margin']}",
        "",
        f"- B 折上：**{best_a['score_B']:.4f}**（基线 {score_of(base_res['B']):.4f}）",
        f"- 差值：{best_a['score_B'] - score_of(base_res['B']):+.4f}",
        "",
        "## Top 10",
        "",
        "| 阈值 | w_lm | w_form | margin | 句级 | 检测 | 纠正 | 过纠正 | score |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results[:10]:
        lines.append(f"| {r['threshold']} | {r['w_lm']} | {r['w_form']} | {r['margin']} "
                     f"| {r['sent_f1']:.4f} | {r['det_f1']:.4f} | {r['cor_f1']:.4f} "
                     f"| {r['over']:.5f} | {r['score_full']:.4f} |")

    (RESULT_DIR / f"decode_tune_{a.run_name}.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    log.info(f"结果已写入 {RESULT_DIR / f'decode_tune_{a.run_name}.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
