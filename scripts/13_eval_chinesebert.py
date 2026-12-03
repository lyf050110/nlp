"""13_eval_chinesebert.py —— ChineseBERT 版最终评测：重排开关 × 各测试集。

口径与全项目一致：阈值用各自 checkpoint 校准值；重排超参在 dev 搜索。
输出 outputs/results/chinesebert_eval.md 与 .json。
"""
from __future__ import annotations

import json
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
from spellcheck.metrics import evaluate_predictions  # noqa: E402
from spellcheck.utils import save_json, get_logger  # noqa: E402

log = get_logger()
BATCH = 16
SPLITS = ["test15", "test14", "oov", "oov_strict"]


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


def rr_cfg(run: str) -> dict:
    p = RESULT_DIR / f"rerank_config_{run}.json"
    if not p.exists():
        p = RESULT_DIR / "rerank_config.json"
    best = json.loads(p.read_text(encoding="utf-8"))["best"]
    return dict(topk=8, w_lm=best["w_lm"], w_form=best["w_form"], margin=best["margin"])


def main() -> int:
    device = resolve_device("auto")
    run = sys.argv[1] if len(sys.argv) > 1 else "main_cb_v1"
    if not (CKPT_DIR / f"{run}.pt").exists():
        log.error(f"找不到 {run}.pt")
        return 2
    model, vocab, feat, assets, threshold = load(run, device)
    lm = NgramLM(read_jsonl(DATA_PROCESSED / "train.jsonl"))
    cfg = rr_cfg(run)
    log.info(f"{run} 阈值={threshold:.2f} 重排超参={cfg}")

    rows_map = {s: read_jsonl(DATA_PROCESSED / f"{s}.jsonl") for s in SPLITS}
    results = {}
    for label, use_rr in [("ChineseBERT (无重排)", False), ("ChineseBERT (重排)", True)]:
        rr = CandidateReranker(vocab, assets, lm, **cfg) if use_rr else None
        results[label] = {}
        for split in SPLITS:
            rows = rows_map[split]
            if not rows:
                continue
            preds = predict_rows(model, rows, vocab, feat, BATCH, device,
                                 apply_det=True, threshold=threshold, reranker=rr)
            res = evaluate_predictions(rows, preds, assets)
            results[label][split] = res
            log.info(f"{label:22s}/{split:11s}: sent {res['sentence']['f1']:.4f} | "
                     f"det {res['detection']['f1']:.4f} | cor {res['correction']['f1']:.4f} | "
                     f"over {res['over_correction_rate']:.4f}")

    lines = ["# ChineseBERT 编码器评测（拼音通道 + 候选重排）", "",
             f"模型 `{run}.pt`，阈值 {threshold:.2f}；重排超参 dev 搜索：{cfg}。", "",
             "| 测试集 | 组合 | 句级F1 | 检测F1 | 纠正F1 | 过纠正率 |",
             "| --- | --- | --- | --- | --- | --- |"]
    for split in SPLITS:
        for label, res in results.items():
            if split not in res:
                continue
            r = res[split]
            lines.append(f"| {split} | {label} | {r['sentence']['f1']:.4f} | "
                         f"{r['detection']['f1']:.4f} | {r['correction']['f1']:.4f} | "
                         f"{r['over_correction_rate']:.4f} |")
    (RESULT_DIR / "chinesebert_eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_json({"run": run, "threshold": threshold, "rerank_cfg": cfg, "results": results},
              RESULT_DIR / "chinesebert_eval.json")
    log.info("已写出 chinesebert_eval.md / .json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
