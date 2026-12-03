"""11_eval_rerank.py —— 统一对比 4 种组合：基础 / 重排 / 拼音模型 / 拼音+重排。

口径：各模型用各自 checkpoint 校准过的阈值；重排用 dev 搜索出的同一组超参
（outputs/results/rerank_config.json）。测试集：test15 / test14 / oov / oov_strict。
结果写入 outputs/results/rerank_compare.json / .md，不覆盖任何现有评估文件。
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
from spellcheck.metrics import evaluate_predictions, score_of  # noqa: E402
from spellcheck.utils import save_json, get_logger  # noqa: E402

log = get_logger()
BATCH = 32
SPLITS = ["test15", "test14", "oov", "oov_strict"]
# (标签, run-name, 是否重排)
COMBOS = [
    ("v3c", "main_v3c", False),
    ("v3c+重排", "main_v3c", True),
    ("拼音模型", "main_v4_py_v3", False),
    ("拼音+重排", "main_v4_py_v3", True),
]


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
    assets = load_assets()
    lm = NgramLM(read_jsonl(DATA_PROCESSED / "train.jsonl"))
    def rr_cfg_for(run: str) -> dict:
        p = RESULT_DIR / f"rerank_config_{run}.json"
        if not p.exists():
            p = RESULT_DIR / "rerank_config.json"
        cfg = json.loads(p.read_text(encoding="utf-8"))["best"]
        return dict(topk=8, w_lm=cfg["w_lm"], w_form=cfg["w_form"], margin=cfg["margin"])

    log.info(f"v3c 重排超参: {rr_cfg_for('main_v3c')}")
    log.info(f"拼音模型重排超参: {rr_cfg_for('main_v4_py_v3')}")

    split_rows = {s: read_jsonl(DATA_PROCESSED / f"{s}.jsonl") for s in SPLITS}
    all_res: dict[str, dict] = {}
    cache: dict[str, tuple] = {}

    for label, run, use_rr in COMBOS:
        if not (CKPT_DIR / f"{run}.pt").exists():
            log.warning(f"{run}.pt 尚不存在，跳过 {label}")
            continue
        if run not in cache:
            cache[run] = load(run, device)
        model, vocab, feat, assets, threshold = cache[run]
        rr = CandidateReranker(vocab, assets, lm, **rr_cfg_for(run)) if use_rr else None
        all_res[label] = {}
        for split in SPLITS:
            rows = split_rows[split]
            if not rows:
                continue
            preds = predict_rows(model, rows, vocab, feat, BATCH, device,
                                 apply_det=True, threshold=threshold, reranker=rr)
            res = evaluate_predictions(rows, preds, assets)
            all_res[label][split] = res
            log.info(f"{label:10s}/{split:11s}: sent {res['sentence']['f1']:.4f} | "
                     f"det {res['detection']['f1']:.4f} | cor {res['correction']['f1']:.4f} | "
                     f"over {res['over_correction_rate']:.4f}")

    # Markdown 对比表
    lines = ["# 候选重排 × 拼音通道 交叉对比", "",
             "阈值用各自 checkpoint 校准值；重排超参在 dev 上搜索（不碰测试集）。", "",
             "| 测试集 | 组合 | 句级F1 | 检测F1 | 纠正F1 | 过纠正率 |",
             "|---|---|---:|---:|---:|---:|"]
    present = [(lab, run, rr) for lab, run, rr in COMBOS if lab in all_res]
    for split in SPLITS:
        for label, _, _ in present:
            r = all_res[label][split]
            lines.append(f"| {split} | {label} | {r['sentence']['f1']:.4f} | "
                         f"{r['detection']['f1']:.4f} | {r['correction']['f1']:.4f} | "
                         f"{r['over_correction_rate']:.4f} |")
    lines += ["", "## 关键结论（句级 F1）", ""]
    for split in SPLITS:
        vals = {label: all_res[label][split]["sentence"]["f1"] for label, _, _ in present}
        best = max(vals, key=vals.get)
        lines.append(f"- {split}: 最优 **{best}** = {vals[best]:.4f}；" +
                     " / ".join(f"{k} {v:.4f}" for k, v in vals.items()))

    (RESULT_DIR / "rerank_compare.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_json({"rerank_config": {"main_v3c": rr_cfg_for("main_v3c"),
                                 "main_v4_py_v3": rr_cfg_for("main_v4_py_v3")},
               "results": all_res}, RESULT_DIR / "rerank_compare.json")
    log.info("结果已写入 outputs/results/rerank_compare.{md,json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
