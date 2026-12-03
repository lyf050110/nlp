"""10_tune_rerank.py —— 在 dev 上为候选重排搜索 (w_lm, w_form, margin)。

口径与项目一致：句级 F1*0.6 + 纠正 F1*0.4 - 过纠正*0.5（metrics.score_of）。
只在 dev 上搜索，测试集完全不参与，避免调参泄漏。输出最优超参到
outputs/results/rerank_config.json，供 11_eval_rerank.py 复用。
"""
from __future__ import annotations

import itertools
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch  # noqa: E402

from spellcheck.config import (CKPT_DIR, DATA_PROCESSED, RESULT_DIR,  # noqa: E402
                               ModelConfig, resolve_device)
from spellcheck.data import read_jsonl  # noqa: E402
from spellcheck.features import CharVocab, load_assets, FeatureEncoder  # noqa: E402
from spellcheck.models import SoftMaskedSpell  # noqa: E402
from spellcheck.rerank import NgramLM, CandidateReranker  # noqa: E402
from spellcheck.evaluator import predict_rows  # noqa: E402
from spellcheck.metrics import evaluate_predictions, score_of  # noqa: E402
from spellcheck.utils import save_json, get_logger  # noqa: E402

log = get_logger()
BATCH = 32


def load(run: str, device: str):
    p = torch.load(CKPT_DIR / f"{run}.pt", map_location="cpu", weights_only=False)
    from spellcheck.chinese_bert import load_vocab
    vocab = load_vocab(p)
    mcfg = ModelConfig(**p["model_cfg"])
    assets = load_assets()
    feat = FeatureEncoder(assets) if (mcfg.use_pinyin or mcfg.use_shape) and assets else None
    model = SoftMaskedSpell(vocab, mcfg, assets if (mcfg.use_pinyin or mcfg.use_shape) else None)
    model.load_state_dict(p["model_state"])
    model.to(device).eval()
    return model, vocab, feat, assets, mcfg.det_threshold


def main() -> int:
    device = resolve_device("auto")
    run = sys.argv[1] if len(sys.argv) > 1 else "main_v3c"
    model, vocab, feat, assets, threshold = load(run, device)
    dev = read_jsonl(DATA_PROCESSED / "dev.jsonl")
    train = read_jsonl(DATA_PROCESSED / "train.jsonl")
    lm = NgramLM(train)

    base_preds = predict_rows(model, dev, vocab, feat, BATCH, device,
                              apply_det=True, threshold=threshold)
    base_res = evaluate_predictions(dev, base_preds, assets)
    base_score = score_of(base_res)
    log.info(f"{run} 基础解码: score={base_score:.4f} sentF1={base_res['sentence']['f1']:.4f} "
             f"corF1={base_res['correction']['f1']:.4f} over={base_res['over_correction_rate']:.4f}")

    grid = list(itertools.product(
        [0.6, 1.0, 1.5, 2.0],   # w_lm
        [0.2, 0.4, 0.8],        # w_form
        [0.5, 1.0, 1.5],        # margin
    ))
    best = {"score": base_score, "w_lm": None, "w_form": None, "margin": None,
            "sent_f1": base_res["sentence"]["f1"],
            "cor_f1": base_res["correction"]["f1"],
            "over": base_res["over_correction_rate"]}
    rows_out = []
    for w_lm, w_form, margin in grid:
        rr = CandidateReranker(vocab, assets, lm, topk=8,
                               w_lm=w_lm, w_form=w_form, margin=margin)
        preds = predict_rows(model, dev, vocab, feat, BATCH, device,
                             apply_det=True, threshold=threshold, reranker=rr)
        res = evaluate_predictions(dev, preds, assets)
        s = score_of(res)
        rec = {"w_lm": w_lm, "w_form": w_form, "margin": margin,
               "score": round(s, 4), "sent_f1": round(res["sentence"]["f1"], 4),
               "cor_f1": round(res["correction"]["f1"], 4),
               "over": round(res["over_correction_rate"], 4)}
        rows_out.append(rec)
        if s > best["score"] + 1e-6:
            best.update(rec)
        log.info(f"  w_lm={w_lm} w_form={w_form} margin={margin}: "
                 f"score={s:.4f} sent={res['sentence']['f1']:.4f} "
                 f"cor={res['correction']['f1']:.4f} over={res['over_correction_rate']:.4f}")

    log.info(f"最优: {best}")
    out = {"run": run, "base": {"score": round(base_score, 4),
                                "sent_f1": round(base_res["sentence"]["f1"], 4),
                                "cor_f1": round(base_res["correction"]["f1"], 4),
                                "over": base_res["over_correction_rate"]},
           "best": best, "grid": rows_out}
    name = "rerank_config.json" if run == "main_v3c" else f"rerank_config_{run}.json"
    save_json(out, RESULT_DIR / name)
    # Markdown 摘要
    md = [f"# 候选重排超参搜索（{run}，dev）", "",
          f"基础解码：score {base_score:.4f} / 句级 {base_res['sentence']['f1']:.4f} / "
          f"纠正 {base_res['correction']['f1']:.4f} / 过纠正 {base_res['over_correction_rate']:.4f}", "",
          "| w_lm | w_form | margin | score | 句级F1 | 纠正F1 | 过纠正 |",
          "|---:|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(rows_out, key=lambda x: -x["score"]):
        md.append(f"| {r['w_lm']} | {r['w_form']} | {r['margin']} | {r['score']} | "
                  f"{r['sent_f1']} | {r['cor_f1']} | {r['over']} |")
    (RESULT_DIR / f"rerank_tune_{run}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
