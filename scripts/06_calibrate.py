"""06_calibrate.py —— 对已训练模型重新校准检测阈值，并把结果写回 checkpoint。

训练时只按 dev F1 选阈值会偏向召回，真实输入中「本来就正确」的句子占比更高，
容易出现误改（例如把「散步」改成「三步」）。本脚本用「真实正确字符位置」的
p_error 分位数加一道下限，再重新选阈值、重新评测三个测试集。

    python scripts/06_calibrate.py --run-name main
    python scripts/06_calibrate.py --run-name main --dry-run     # 只看结果，不写回
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch  # noqa: E402

from spellcheck.config import (CKPT_DIR, DATA_PROCESSED, RESULT_DIR,  # noqa: E402
                               ModelConfig, cfg_dict, resolve_device)
from spellcheck.data import read_jsonl  # noqa: E402
from spellcheck.features import CharVocab, load_assets, FeatureEncoder  # noqa: E402
from spellcheck.models import SoftMaskedSpell, DirectTagger  # noqa: E402
from spellcheck.evaluator import evaluate_model  # noqa: E402
from spellcheck.tune import tune_threshold  # noqa: E402
from spellcheck.metrics import main_table  # noqa: E402
from spellcheck.utils import save_json, get_logger  # noqa: E402

log = get_logger()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="main")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--splits", nargs="+", default=["test15", "test14", "oov"])
    ap.add_argument("--dry-run", action="store_true", help="不写回 checkpoint")
    a = ap.parse_args()

    ck = CKPT_DIR / f"{a.run_name}.pt"
    if not ck.exists():
        log.error(f"找不到 {ck}")
        return 2
    device = resolve_device(a.device)
    payload = torch.load(ck, map_location="cpu", weights_only=False)
    old_t = float(payload["model_cfg"].get("det_threshold", 0.5))
    mcfg = ModelConfig(**payload["model_cfg"])
    vocab = CharVocab(payload["vocab_itos"])
    assets = load_assets()
    feat = FeatureEncoder(assets) if (mcfg.use_pinyin or mcfg.use_shape) and assets else None
    kind = payload.get("model_kind", "softmasked")
    model = (DirectTagger(vocab, mcfg) if kind == "tagger"
             else SoftMaskedSpell(vocab, mcfg,
                                  assets if (mcfg.use_pinyin or mcfg.use_shape) else None))
    model.load_state_dict(payload["model_state"])
    model.to(device).eval()

    dev = read_jsonl(DATA_PROCESSED / "dev.jsonl")
    best_t, dev_res = tune_threshold(model, dev, vocab, feat, assets, device,
                                     a.batch_size, apply_det=(kind == "softmasked"))
    log.info(f"阈值 {old_t:.2f} -> {best_t:.2f}")

    reports = {}
    for split in a.splits:
        rows = read_jsonl(DATA_PROCESSED / f"{split}.jsonl")
        if not rows:
            continue
        before = evaluate_model(model, rows, vocab, feat, assets,
                                batch_size=a.batch_size, device=device,
                                apply_det=(kind == "softmasked"), threshold=old_t)
        after = evaluate_model(model, rows, vocab, feat, assets,
                               batch_size=a.batch_size, device=device,
                               apply_det=(kind == "softmasked"), threshold=best_t)
        reports[split] = {"before": before, "after": after}
        log.info(f"[{split}] 句级 F1 {before['sentence']['f1']:.4f} -> "
                 f"{after['sentence']['f1']:.4f} | 过纠正 "
                 f"{before['over_correction_rate']:.4f} -> "
                 f"{after['over_correction_rate']:.4f}")

    out = {"run_name": a.run_name, "old_threshold": old_t, "new_threshold": best_t,
           "dev_at_best_threshold": dev_res, "reports": reports}
    save_json(out, RESULT_DIR / f"{a.run_name}_calibration.json")

    lines = [f"# {a.run_name} 阈值校准（{old_t:.2f} -> {best_t:.2f}）", "",
             "| 测试集 | 阈值 | 句级 F1 | 检测 F1 | 纠正 F1 | 过纠正率 |",
             "|---|---|---|---|---|---|"]
    for split, r in reports.items():
        for tag, d in [("校准前", r["before"]), ("校准后", r["after"])]:
            lines.append(f"| {split} | {tag} | {d['sentence']['f1']:.4f} | "
                         f"{d['detection']['f1']:.4f} | "
                         f"{d['correction']['f1']:.4f} | "
                         f"{d['over_correction_rate']:.4f} |")
    (RESULT_DIR / f"{a.run_name}_calibration.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")

    if not a.dry_run and abs(best_t - old_t) > 1e-6:
        mcfg.det_threshold = best_t
        payload["model_cfg"] = cfg_dict(mcfg)
        payload["dev_at_best_threshold"] = dev_res
        torch.save(payload, ck)
        log.info(f"已把新阈值写回 {ck.name}；CLI / Demo 会自动读取")
    else:
        log.info("dry-run 或阈值未变，checkpoint 未修改")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
