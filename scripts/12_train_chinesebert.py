"""12_train_chinesebert.py —— 换 ChineseBERT 做编码器，接上拼音通道 + 候选重排。

设计
----
- 编码器：det_enc / cor_enc 均为 ChineseBERT（word+pinyin+glyph 融合，ACL2021）；
- 拼音通道：保留本项目外挂 py_emb（use_pinyin=True），与 ChineseBERT 内置音形先验互补；
- 词表：ChineseBERT 23236（是 bert-base 21128 的超集，数据无需重建）；
- 继承：从 main_v4_py_v3 继承 GRU/检测头/fuse（形状一致的部分），
  cor_clf 因词表维度变化必须重绑新的 embedding，随机初始化后由训练学习。

用法：
    python scripts/12_train_chinesebert.py --epochs 2 --batch-size 16 --lr 5e-6
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch  # noqa: E402

from spellcheck.config import (ModelConfig, TrainConfig, CKPT_DIR, DATA_PROCESSED,  # noqa: E402
                               RESULT_DIR, CHINESE_BERT_DIR, resolve_device, cfg_dict)
from spellcheck.chinese_bert import maybe_cb_py  # noqa: E402
from spellcheck.data import read_jsonl  # noqa: E402
from spellcheck.features import CharVocab, load_assets, FeatureEncoder  # noqa: E402
from spellcheck.models import SoftMaskedSpell  # noqa: E402
from spellcheck.trainer import train  # noqa: E402
from spellcheck.evaluator import evaluate_model  # noqa: E402
from spellcheck.tune import tune_threshold  # noqa: E402
from spellcheck.utils import save_json, get_logger  # noqa: E402

log = get_logger()


def build_chinesebert_vocab() -> CharVocab:
    """从 ChineseBERT 的 vocab.txt 构造字表，严格裁到 config.vocab_size（23236）。

    vocab.txt 含 3 个空行，splitlines 会得 23238 项；权重只有 23236 行，
    不裁会导致词表尾部出现越界 id（encode 出的 id ≥ 23236 会触发 embedding 越界）。
    """
    import json
    cfg = json.loads((CHINESE_BERT_DIR / "config.json").read_text(encoding="utf-8"))
    size = cfg["vocab_size"]
    tokens = [line.rstrip("\n") for line in
              (CHINESE_BERT_DIR / "vocab.txt").read_text(encoding="utf-8").splitlines()]
    if len(tokens) > size:
        tokens = tokens[:size]
    return CharVocab(tokens)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="main_cb_v1")
    ap.add_argument("--src", default="main_v4_py_v3",
                    help="继承检测头/GRU/fuse 的起点 checkpoint（可为空字符串表示不继承）")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--head-lr-mult", type=float, default=5.0)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--synthetic", action="store_true", default=True)
    ap.add_argument("--no-synthetic", dest="synthetic", action="store_false")
    ap.add_argument("--wang", action="store_true", default=True)
    ap.add_argument("--no-wang", dest="wang", action="store_false")
    ap.add_argument("--use-pinyin", action="store_true", default=True,
                    help="外挂拼音通道（默认开，与 ChineseBERT 内置音形互补）")
    ap.add_argument("--no-pinyin", dest="use_pinyin", action="store_false")
    ap.add_argument("--max-train", type=int, default=-1)
    ap.add_argument("--fresh-output-head", action="store_true",
                    help="跳过 cor_clf 继承（从 word embedding 重新初始化独立输出头）")
    a = ap.parse_args()

    device = resolve_device("auto")
    if not (CHINESE_BERT_DIR / "pytorch_model.bin").exists():
        log.error("未找到 ChineseBERT 权重，请先运行 scripts/00b_setup_chinesebert.py")
        return 2

    vocab = build_chinesebert_vocab()
    assets = load_assets()
    if assets is None or not a.use_pinyin:
        assets_for_model = None
        use_py = False
    else:
        assets_for_model = assets
        use_py = True
    feat = FeatureEncoder(assets) if (use_py and assets) else None

    mcfg = ModelConfig(encoder="chinese_bert", hidden=768,
                       share_encoder=True,          # 检测/纠正共用一份编码器，显存减半
                       use_pinyin=use_py, use_shape=False,
                       tie_output_emb=False)        # ChineseBERT 用独立输出头（见 config 注释）
    model = SoftMaskedSpell(vocab, mcfg, assets_for_model)

    # ---- 结构扩展式继承 ----
    if a.src:
        sp = CKPT_DIR / f"{a.src}.pt"
        if sp.exists():
            src = torch.load(sp, map_location="cpu", weights_only=False)
            old = src["model_state"]
            new = model.state_dict()
            kept, skip = [], []
            for k, v in new.items():
                # 独立输出头需要从 embedding 重新初始化，不继承旧值
                if a.fresh_output_head and k == "cor_clf.weight":
                    skip.append(k)
                    continue
                # 形状不一致的（如旧 bert 词表 21128 vs 23236）跳过
                if k in old and old[k].shape == v.shape:
                    new[k] = old[k]
                    kept.append(k)
                else:
                    skip.append(k)
            model.load_state_dict(new)
            log.info(f"继承 {len(kept)} 个权重（{a.src}）；重新初始化 {len(skip)} 个：{skip[:5]}")
        else:
            log.warning(f"起点 {sp} 不存在，从 ChineseBERT 预训练权重从头训练检测/纠正头")

    # ---- 训练数据 ----
    train_rows = read_jsonl(DATA_PROCESSED / "train.jsonl")
    if a.synthetic:
        train_rows += read_jsonl(DATA_PROCESSED / "train_synth.jsonl")
    if a.wang:
        wang = read_jsonl(DATA_PROCESSED / "wang271k.jsonl")
        if wang:
            train_rows += wang
            log.info(f"加入 Wang271K {len(wang)} 条")
    dev_rows = read_jsonl(DATA_PROCESSED / "dev.jsonl")
    log.info(f"训练 {len(train_rows)} 条 / 验证 {len(dev_rows)} 条")

    tcfg = TrainConfig(epochs=a.epochs, batch_size=a.batch_size, lr=a.lr,
                       head_lr_mult=a.head_lr_mult, device=device, seed=100,
                       patience=a.patience, run_name=a.run_name,
                       max_train=a.max_train, lambda_det=0.5, log_every=200)

    # 起点分数保底
    cb_py = maybe_cb_py(mcfg)
    model.to(device).eval()
    base = evaluate_model(model, dev_rows, vocab, feat, assets_for_model,
                          batch_size=a.batch_size, device=device,
                          apply_det=True, threshold=mcfg.det_threshold, cb_py=cb_py)
    from spellcheck.metrics import score_of
    init_score = score_of(base)
    log.info(f"起点 dev score={init_score:.4f}")
    _ck0 = CKPT_DIR / f"{a.run_name}.pt"
    torch.save({"model_state": model.state_dict(), "model_cfg": cfg_dict(mcfg),
                "train_cfg": cfg_dict(tcfg), "vocab_itos": vocab.itos,
                "epoch": 0, "dev": base, "model_kind": "softmasked"}, _ck0)

    info = train(model, train_rows, dev_rows, vocab, feat, assets_for_model,
                 tcfg, mcfg, out_dir=CKPT_DIR, apply_det=True, init_score=init_score)

    ck = CKPT_DIR / f"{a.run_name}.pt"
    payload = torch.load(ck, map_location="cpu", weights_only=False)
    payload["model_kind"] = "softmasked"
    torch.save(payload, ck)

    # 阈值校准
    model.load_state_dict(payload["model_state"])
    model.to(device).eval()
    best_t, dev_res = tune_threshold(model, dev_rows, vocab, feat, assets_for_model,
                                     device, a.batch_size, apply_det=True, cb_py=cb_py)
    mcfg.det_threshold = best_t
    payload = torch.load(ck, map_location="cpu", weights_only=False)
    payload["model_cfg"] = cfg_dict(mcfg)
    payload["dev_at_best_threshold"] = dev_res
    torch.save(payload, ck)
    log.info(f"校准阈值 {best_t}")

    reports = {}
    for split in ["test15", "test14", "oov", "oov_strict"]:
        rows = read_jsonl(DATA_PROCESSED / f"{split}.jsonl")
        if not rows:
            continue
        r = evaluate_model(model, rows, vocab, feat, assets_for_model,
                           batch_size=a.batch_size, device=device,
                           apply_det=True, threshold=best_t, cb_py=cb_py)
        reports[split] = r
        log.info(f"[{split}] sentF1 {r['sentence']['f1']:.4f} | "
                 f"detF1 {r['detection']['f1']:.4f} | corF1 {r['correction']['f1']:.4f} | "
                 f"over {r['over_correction_rate']:.4f}")
    save_json({"run_name": a.run_name, "src": a.src, "args": vars(a), "train": info,
               "best_threshold": best_t, "test": reports},
              RESULT_DIR / f"{a.run_name}_train_report.json")
    log.info(f"完成，模型在 {ck}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
