"""03_evaluate.py —— 对已训练 checkpoint 做完整评测与错误案例导出。

    python scripts/03_evaluate.py --run-name main
    python scripts/03_evaluate.py --run-name enhanced --splits test15 oov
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
                               ModelConfig, resolve_device)
from spellcheck.data import read_jsonl  # noqa: E402
from spellcheck.features import CharVocab, load_assets, FeatureEncoder  # noqa: E402
from spellcheck.models import SoftMaskedSpell, DirectTagger  # noqa: E402
from spellcheck.evaluator import predict_rows  # noqa: E402
from spellcheck.metrics import evaluate_predictions, main_table  # noqa: E402
from spellcheck.utils import save_json, get_logger  # noqa: E402

log = get_logger()


def load_ckpt(path: Path, device: str):
    p = torch.load(path, map_location="cpu", weights_only=False)
    from spellcheck.chinese_bert import load_vocab
    vocab = load_vocab(p)
    mcfg = ModelConfig(**p["model_cfg"])
    assets = load_assets()
    feat = FeatureEncoder(assets) if (mcfg.use_pinyin or mcfg.use_shape) and assets else None
    model = (DirectTagger(vocab, mcfg) if p.get("model_kind") == "tagger"
             else SoftMaskedSpell(vocab, mcfg, assets if (mcfg.use_pinyin or mcfg.use_shape) else None))
    model.load_state_dict(p["model_state"])
    model.to(device).eval()
    return model, vocab, feat, assets, mcfg, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="main")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--splits", nargs="+", default=["test14", "test15", "oov"])
    ap.add_argument("--max-n", type=int, default=-1)
    ap.add_argument("--cases", type=int, default=20, help="导出的错误案例数")
    a = ap.parse_args()

    ck = CKPT_DIR / f"{a.run_name}.pt"
    if not ck.exists():
        log.error(f"找不到 {ck}，请先运行 02_train.py")
        return 2
    device = resolve_device(a.device)
    model, vocab, feat, assets, mcfg, payload = load_ckpt(ck, device)
    is_sm = payload.get("model_kind", "softmasked") == "softmasked"

    all_results, cases = {}, []
    for split in a.splits:
        rows = read_jsonl(DATA_PROCESSED / f"{split}.jsonl")
        if not rows:
            continue
        if a.max_n > 0:
            rows = rows[: a.max_n]
        preds = predict_rows(model, rows, vocab, feat, a.batch_size, device,
                             apply_det=is_sm, threshold=mcfg.det_threshold)
        res = evaluate_predictions(rows, preds, assets)
        all_results[split] = res
        log.info(f"[{split}] 句级 F1 {res['sentence']['f1']:.4f} | "
                 f"检测 {res['detection']['f1']:.4f} | 纠正 {res['correction']['f1']:.4f} | "
                 f"过纠正 {res['over_correction_rate']:.4f}")
        for r, p in zip(rows, preds):
            if p["sentence"] != r["tgt"] and len(cases) < a.cases:
                cases.append({"split": split, "src": r["src"], "gold": r["tgt"],
                              "pred": p["sentence"],
                              "gold_errors": r["errors"],
                              "det_pos": sorted(p["det_pos"])})

    out = {"run_name": a.run_name, "checkpoint": str(ck),
           "epoch": payload.get("epoch"), "model_cfg": payload.get("model_cfg"),
           "results": all_results, "markdown_table": main_table(all_results),
           "failure_cases": cases}
    save_json(out, RESULT_DIR / f"{a.run_name}_eval.json")
    (RESULT_DIR / f"{a.run_name}_table.md").write_text(
        f"# {a.run_name} 评测结果\n\n" + main_table(all_results) + "\n", encoding="utf-8")
    log.info(f"结果已写出到 {RESULT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
