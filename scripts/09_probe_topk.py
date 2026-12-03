"""09_probe_topk.py —— 诊断候选重排的天花板：正确字是否落在模型 top-k 候选里。

对每条样本、每个真实错误位置，检查正确字在纠正网络 logits 的排名：
  - top1_hit：argmax 已经正确（当前解码能纠正的）
  - topk_hit(k)：正确字落在 top-k（重排有机会救回的）
  - 同时按检测概率分组（det>=阈值 / det<阈值），因为重排只在判错位置启用。

只读，不写任何 checkpoint / 结果表。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from spellcheck.config import CKPT_DIR, DATA_PROCESSED, resolve_device  # noqa: E402
from spellcheck.data import read_jsonl, SpellDataset, collate  # noqa: E402
from spellcheck.features import CharVocab, load_assets, FeatureEncoder  # noqa: E402
from spellcheck.models import SoftMaskedSpell  # noqa: E402
from spellcheck.utils import get_logger  # noqa: E402

log = get_logger()
KS = [1, 5, 10, 20]
SPLITS = ["test15", "oov", "oov_strict"]


def main() -> int:
    device = resolve_device("auto")
    p = torch.load(CKPT_DIR / "main_v3c.pt", map_location="cpu", weights_only=False)
    from spellcheck.chinese_bert import load_vocab
    vocab = load_vocab(p)
    from spellcheck.config import ModelConfig
    mcfg = ModelConfig(**p["model_cfg"])
    assets = load_assets()
    feat = FeatureEncoder(assets) if (mcfg.use_pinyin or mcfg.use_shape) and assets else None
    model = SoftMaskedSpell(vocab, mcfg, assets if (mcfg.use_pinyin or mcfg.use_shape) else None)
    model.load_state_dict(p["model_state"])
    model.to(device).eval()
    threshold = mcfg.det_threshold
    log.info(f"main_v3c 阈值={threshold}")

    for split in SPLITS:
        rows = read_jsonl(DATA_PROCESSED / f"{split}.jsonl")
        if not rows:
            continue
        ds = SpellDataset(rows, vocab, feat)
        dl = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate)
        stats = {k: 0 for k in KS}
        by_det = {k: {"flagged": 0, "hit": 0} for k in KS}
        total = 0
        offset = 0
        with torch.no_grad():
            for batch in dl:
                b = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
                out = model(b)
                logits = out["logits"]
                det = out.get("det_prob")
                ranks = logits.argsort(dim=-1, descending=True)
                batch_rows = rows[offset:offset + len(batch["src"])]
                offset += len(batch["src"])
                for j, r in enumerate(batch_rows):
                    src = r["src"]
                    for e in r["errors"]:
                        i = e["pos"]
                        if i >= ranks.shape[1]:
                            continue
                        correct_id = vocab.stoi.get(e["correct"], vocab.unk_id)
                        order = ranks[j, i].tolist()
                        rank = order.index(correct_id) + 1 if correct_id in order else 10**9
                        total += 1
                        for k in KS:
                            if rank <= k:
                                stats[k] += 1
                        flagged = det is not None and det[j, i].item() >= threshold
                        for k in KS:
                            if flagged:
                                by_det[k]["flagged"] += 1
                                if rank <= k:
                                    by_det[k]["hit"] += 1
        print(f"\n=== {split}  真实错误位置 {total} ===")
        for k in KS:
            print(f"  top{k:<2} 全局命中 {stats[k]:4d}/{total} = {stats[k]/total:.3f}")
        for k in KS:
            f = by_det[k]["flagged"]
            h = by_det[k]["hit"]
            print(f"  判错位置 top{k:<2}: {h:4d}/{f} = {h/f:.3f}" if f else
                  f"  判错位置 top{k:<2}: 无判错")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
