"""15_eval_ensemble.py —— 多模型集成：平均检测概率与纠正概率分布。

思路
----
失败诊断显示瓶颈是「漏检 37%」，而解码参数（14_tune_decode.py 的 450 组网格）
已证明无法修复——放宽阈值只会把不确定的位置改错。集成的价值在于**降方差**：
多个独立训练的模型在同一位置同时漏检的概率，低于任一单模型。

集成方式
--------
1. 检测：p_error 取各模型平均（直接降低漏检方差）；
2. 纠正：各模型 softmax 概率平均后再重排（比平均 logits 更稳，避免某一模型
   过度自信主导结果）；
3. 阈值在 dev 上重新校准——概率被平均后分布变窄，旧阈值不再适用。

对比口径与正式版一致：重排超参取 rerank_config_<主模型>.json，四个测试集全报。
"""
from __future__ import annotations

import argparse
import json
import os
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
from spellcheck.features import FeatureEncoder, load_assets  # noqa: E402
from spellcheck.metrics import evaluate_predictions, score_of  # noqa: E402
from spellcheck.models import SoftMaskedSpell  # noqa: E402
from spellcheck.rerank import CandidateReranker, NgramLM  # noqa: E402
from spellcheck.utils import get_logger, save_json  # noqa: E402

log = get_logger()
SPLITS = ["test15", "test14", "oov", "oov_strict"]
THRS = [round(0.40 + 0.05 * i, 2) for i in range(11)]  # 0.40 ~ 0.90


def load_model(run: str, device: str):
    p = torch.load(CKPT_DIR / f"{run}.pt", map_location="cpu", weights_only=False)
    vocab = load_vocab(p)
    mcfg = ModelConfig(**p["model_cfg"])
    assets = load_assets()
    need = (mcfg.use_pinyin or mcfg.use_shape) and assets
    model = SoftMaskedSpell(vocab, mcfg, assets if need else None)
    model.load_state_dict(p["model_state"])
    model.to(device).eval()
    return model, vocab, mcfg, need


def rerank_cfg(run: str) -> dict:
    """读该 run 的重排超参（文件结构为 {"best": {...}}）；回退到通用配置。"""
    for name in (f"rerank_config_{run}.json", "rerank_config.json"):
        p = RESULT_DIR / name
        if p.exists():
            d = json.load(open(p, encoding="utf8"))
            src = d.get("best", d)
            cfg = {k: src[k] for k in ("w_lm", "w_form", "margin") if k in src}
            if len(cfg) == 3:
                return cfg
    return {"w_lm": 1.0, "w_form": 0.4, "margin": 1.5}


def predict(models, rows, vocab, feat, assets, lm, rcfg, threshold, device, batch=8):
    # batch 取 8：4 个模型同时驻留显存，8G 卡上 batch 16 容易触顶
    dl = DataLoader(SpellDataset(rows, vocab, feat), batch_size=batch,
                    shuffle=False, collate_fn=collate)
    rk = CandidateReranker(vocab, assets, lm, topk=8, **rcfg)
    preds: list[dict] = []
    for raw in dl:
        b = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
             for k, v in raw.items()}
        dets, probs = [], []
        with torch.no_grad():
            for m in models:
                out = m(b)
                dets.append(out["det_prob"])
                probs.append(torch.softmax(out["logits"].float(), dim=-1))
        det = torch.stack(dets).mean(0) if len(models) > 1 else dets[0]
        prob = torch.stack(probs).mean(0) if len(models) > 1 else probs[0]
        logprobs = torch.log(prob + 1e-9)
        preds += rk.rerank(logprobs, det, {"src": list(b["src"]),
                                           "id": list(b["id"])}, threshold)
    return preds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="main_v4_py_v3",
                    help="逗号分隔；第一个为主模型（其重排超参作为全组配置）")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="ensemble_eval")
    a = ap.parse_args()

    runs = [r.strip() for r in a.runs.split(",") if r.strip()]
    device = a.device or resolve_device()
    log.info(f"集成 {len(runs)} 个模型：{runs}")

    models, vocab, assets, feat = [], None, load_assets(), None
    for r in runs:
        m, v, cfg, need = load_model(r, device)
        models.append(m)
        vocab = v
        if feat is None:
            feat = FeatureEncoder(assets) if need and assets else None
        log.info(f"  加载 {r}（encoder={cfg.encoder}, tie={cfg.tie_output_emb}）")

    cb_py = maybe_cb_py(models[0].mcfg)
    lm = NgramLM(read_jsonl(DATA_PROCESSED / "train.jsonl"))
    rcfg = rerank_cfg(runs[0])
    log.info(f"重排超参 {rcfg}")

    dev = read_jsonl(DATA_PROCESSED / "dev.jsonl")
    # ---- dev 上校准阈值 ----
    best_t, best_s = 0.5, -1.0
    scan = []
    for t in THRS:
        preds = predict(models, dev, vocab, feat, assets, lm, rcfg, t, device)
        res = evaluate_predictions(dev, preds, assets)
        s = score_of(res)
        scan.append({"threshold": t, "score": round(s, 4),
                     "sent_f1": round(res["sentence"]["f1"], 4)})
        if s > best_s:
            best_t, best_s = t, s
    log.info(f"校准阈值 {best_t}（dev score {best_s:.4f}）")
    for x in scan:
        log.info(f"   t={x['threshold']:.2f} score={x['score']:.4f} sent={x['sent_f1']:.4f}")

    # ---- 四个测试集 ----
    out = {}
    for sp in SPLITS:
        rows = read_jsonl(DATA_PROCESSED / f"{sp}.jsonl")
        preds = predict(models, rows, vocab, feat, assets, lm, rcfg, best_t, device)
        r = evaluate_predictions(rows, preds, assets)
        out[sp] = {
            "sent_f1": round(r["sentence"]["f1"], 4),
            "det_f1": round(r["detection"]["f1"], 4),
            "cor_f1": round(r["correction"]["f1"], 4),
            "over": round(r["over_correction_rate"], 5),
            "score": round(score_of(r), 4),
        }
        log.info(f"[{sp}] 句级 {out[sp]['sent_f1']:.4f} 检测 {out[sp]['det_f1']:.4f} "
                 f"纠正 {out[sp]['cor_f1']:.4f} 过纠正 {out[sp]['over']:.5f}")

    save_json({"runs": runs, "threshold": best_t, "rerank": rcfg,
               "threshold_scan": scan, "results": out},
              RESULT_DIR / f"{a.out}.json")

    lines = [f"# 多模型集成评测（{len(runs)} 个模型）", "",
             "模型：" + " + ".join(f"`{r}`" for r in runs), "",
             f"集成方式：检测概率与纠正 softmax 平均；阈值在 dev 上重新校准为 **{best_t}**；"
             f"重排超参 {rcfg}", "",
             "| 测试集 | 句级 F1 | 检测 F1 | 纠正 F1 | 过纠正率 |",
             "|---|---|---|---|---|"]
    for sp in SPLITS:
        r = out[sp]
        lines.append(f"| {sp} | **{r['sent_f1']:.4f}** | {r['det_f1']:.4f} "
                     f"| {r['cor_f1']:.4f} | {r['over']:.5f} |")
    (RESULT_DIR / f"{a.out}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info(f"写入 {RESULT_DIR / f'{a.out}.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
