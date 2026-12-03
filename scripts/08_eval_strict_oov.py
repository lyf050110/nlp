"""08_eval_strict_oov.py —— 用同一阈值对比 v2 / v3c 在旧 OOV 与严格 OOV 上的表现。

不覆盖 03_evaluate.py 产出的 {run}_eval.json，结果单独写入：
    outputs/results/strict_oov_compare.json
    outputs/results/strict_oov_compare.md
"""
from __future__ import annotations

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
from spellcheck.models import SoftMaskedSpell, DirectTagger  # noqa: E402
from spellcheck.evaluator import predict_rows  # noqa: E402
from spellcheck.metrics import evaluate_predictions  # noqa: E402
from spellcheck.utils import save_json, get_logger  # noqa: E402

log = get_logger()
RUNS = ["main_v2", "main_v3c"]
SPLITS = ["oov", "oov_strict"]
BATCH_SIZE = 16


def load_model(run: str, device: str):
    p = torch.load(CKPT_DIR / f"{run}.pt", map_location="cpu", weights_only=False)
    from spellcheck.chinese_bert import load_vocab
    vocab = load_vocab(p)
    mcfg = ModelConfig(**p["model_cfg"])
    assets = load_assets()
    feat = FeatureEncoder(assets) if (mcfg.use_pinyin or mcfg.use_shape) and assets else None
    kind = p.get("model_kind", "softmasked")
    model = (DirectTagger(vocab, mcfg) if kind == "tagger"
             else SoftMaskedSpell(vocab, mcfg,
                                  assets if (mcfg.use_pinyin or mcfg.use_shape) else None))
    model.load_state_dict(p["model_state"])
    model.to(device).eval()
    return model, vocab, feat, assets, mcfg.det_threshold, kind


def main() -> int:
    device = resolve_device("auto")
    assets = load_assets()
    all_results: dict[str, dict] = {}
    thresholds: dict[str, float] = {}

    for run in RUNS:
        model, vocab, feat, assets, threshold, kind = load_model(run, device)
        thresholds[run] = threshold
        log.info(f"{run}: 阈值 {threshold}, kind {kind}")
        all_results[run] = {}
        for split in SPLITS:
            rows = read_jsonl(DATA_PROCESSED / f"{split}.jsonl")
            if not rows:
                log.warning(f"{split} 为空，跳过")
                continue
            preds = predict_rows(model, rows, vocab, feat, BATCH_SIZE, device,
                                 apply_det=(kind == "softmasked"), threshold=threshold)
            res = evaluate_predictions(rows, preds, assets)
            all_results[run][split] = res
            log.info(f"{run}/{split}: 句级 {res['sentence']['f1']:.4f} | "
                     f"检测 {res['detection']['f1']:.4f} | "
                     f"纠正 {res['correction']['f1']:.4f} | "
                     f"过纠正 {res['over_correction_rate']:.4f}")

    def m(run: str, split: str, key: str) -> float:
        return all_results[run][split][key]["f1"]

    lines = [
        "# 旧 OOV vs 严格 OOV 对比",
        "",
        f"阈值：main_v2 = {thresholds['main_v2']}, main_v3c = {thresholds['main_v3c']}",
        "",
        "| 测试集 | 模型 | 句级 F1 | 检测 F1 | 纠正 F1 | 过纠正率 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for split in SPLITS:
        for run in RUNS:
            r = all_results[run][split]
            lines.append(
                f"| {split} | {run} | {r['sentence']['f1']:.4f} | "
                f"{r['detection']['f1']:.4f} | {r['correction']['f1']:.4f} | "
                f"{r['over_correction_rate']:.4f} |"
            )
    lines += [
        "",
        "## v3c 相对 v2 的变化（句级 F1）",
        "",
        f"- 旧 OOV：{m('main_v2', 'oov', 'sentence'):.4f} → "
        f"{m('main_v3c', 'oov', 'sentence'):.4f}",
        f"- 严格 OOV：{m('main_v2', 'oov_strict', 'sentence'):.4f} → "
        f"{m('main_v3c', 'oov_strict', 'sentence'):.4f}",
        "",
        "## 严格 OOV 错误类型正确率",
        "",
    ]
    for run in RUNS:
        by_type = all_results[run]["oov_strict"].get("by_error_type", {})
        parts = [f"{k}: {v.get('correct_rate', 0):.4f}" for k, v in by_type.items()]
        lines.append(f"- {run}: " + " | ".join(parts))

    payload = {
        "description": "严格 OOV 排除 train/train_synth/wang271k 全部错误对；旧 OOV 仅排除 train",
        "thresholds": thresholds,
        "results": all_results,
    }
    save_json(payload, RESULT_DIR / "strict_oov_compare.json")
    (RESULT_DIR / "strict_oov_compare.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("结果已写出到 outputs/results/strict_oov_compare.{}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
