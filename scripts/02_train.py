"""02_train.py —— 训练入口。

快速验证（无需 BERT 权重，约几分钟）：
    python scripts/02_train.py --encoder tiny --epochs 5 --max-train 1500
正式复现（需先运行 00_setup.py 下载权重）：
    python scripts/02_train.py --encoder bert --epochs 6
增强模型（双通道）：
    python scripts/02_train.py --encoder bert --use-pinyin --use-shape --run-name enhanced
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch  # noqa: E402

from spellcheck.config import (ModelConfig, TrainConfig, DataConfig,  # noqa: E402
                               DATA_PROCESSED, RESULT_DIR, CKPT_DIR, resolve_device, cfg_dict)
from spellcheck.data import read_jsonl  # noqa: E402
from spellcheck.features import CharVocab, load_assets, FeatureEncoder  # noqa: E402
from spellcheck.models import SoftMaskedSpell, DirectTagger, has_bert_weights  # noqa: E402
from spellcheck.trainer import train  # noqa: E402
from spellcheck.evaluator import evaluate_model  # noqa: E402
from spellcheck.metrics import score_of  # noqa: E402
from spellcheck.utils import save_json, get_logger, set_seed  # noqa: E402

log = get_logger()


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="main")
    ap.add_argument("--encoder", choices=["bert", "tiny", "electra"], default="tiny")
    ap.add_argument("--model-kind", choices=["softmasked", "tagger"], default="softmasked")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None, help="默认 bert=2e-5, tiny=1e-3")
    ap.add_argument("--max-train", type=int, default=-1)
    ap.add_argument("--max-eval", type=int, default=-1)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--fp16", action="store_true")
    # 结构与消融开关
    ap.add_argument("--share-encoder", action="store_true")
    ap.add_argument("--use-pinyin", action="store_true")
    ap.add_argument("--use-shape", action="store_true")
    ap.add_argument("--hard-mask", action="store_true", help="E3：软掩码换成硬掩码")
    ap.add_argument("--lambda-det", type=float, default=0.5)
    ap.add_argument("--head-lr-mult", type=float, default=10.0,
                    help="随机初始化头相对 BERT 主体的学习率倍数")
    ap.add_argument("--det-threshold", type=float, default=0.5)
    ap.add_argument("--independent-head", action="store_true",
                    help="纠正头与字嵌入解绑；ELECTRA / ChineseBERT 等非 MLM 预训练模型必须开启")
    ap.add_argument("--synthetic", action="store_true", help="把合成增强集加入训练")
    ap.add_argument("--wang", action="store_true",
                    help="把 Wang271K 大规模合成语料加入训练（需先跑 01b_build_wang.py）")
    ap.add_argument("--tiny-hidden", type=int, default=256)
    ap.add_argument("--resume", default="",
                    help="从已有 run-name 的 checkpoint 续训；模型结构沿用该 checkpoint，"
                         "命令行只需给新的训练超参（建议把 --lr 调小）")
    return ap


def main():
    a = build_parser().parse_args()
    set_seed(a.seed)
    device = resolve_device(a.device)

    if a.encoder == "bert" and not has_bert_weights():
        log.error("未找到 BERT 权重。请先运行 python scripts/00_setup.py，或改用 --encoder tiny")
        return 2
    if a.encoder == "electra":
        from spellcheck.config import ELECTRA_DIR
        if not (ELECTRA_DIR / "pytorch_model.bin").exists():
            log.error(f"未找到 ELECTRA 权重：{ELECTRA_DIR}。"
                      f"请先运行 python scripts/00c_setup_electra.py")
            return 2

    train_rows = read_jsonl(DATA_PROCESSED / "train.jsonl")
    dev_rows = read_jsonl(DATA_PROCESSED / "dev.jsonl")
    if a.synthetic:
        syn = read_jsonl(DATA_PROCESSED / "train_synth.jsonl")
        train_rows += syn
        log.info(f"加入合成增强 {len(syn)} 条 -> 训练共 {len(train_rows)} 条")
    if a.wang:
        wang = read_jsonl(DATA_PROCESSED / "wang271k.jsonl")
        if not wang:
            log.error("找不到 wang271k.jsonl，请先运行 scripts/01b_build_wang.py")
            return 2
        train_rows += wang
        log.info(f"加入 Wang271K {len(wang)} 条 -> 训练共 {len(train_rows)} 条")
    if not train_rows:
        log.error("没有训练数据，请先运行 python scripts/01_build_data.py")
        return 2

    vocab = CharVocab.from_file(DATA_PROCESSED / "char_vocab.json")
    assets = load_assets()
    need_feat = a.use_pinyin or a.use_shape
    feat = FeatureEncoder(assets) if need_feat and assets else None
    if need_feat and assets is None:
        log.warning("未找到特征资产，双通道开关自动关闭")

    mcfg = ModelConfig(
        encoder=a.encoder, share_encoder=a.share_encoder,
        use_pinyin=bool(need_feat and assets) and a.use_pinyin,
        use_shape=bool(need_feat and assets) and a.use_shape,
        hard_mask=a.hard_mask, det_threshold=a.det_threshold,
        tiny_hidden=a.tiny_hidden,
        tie_output_emb=not a.independent_head,
    )
    # ---- 断点续训：结构完全沿用起点 checkpoint，命令行只控制训练超参 ----
    resume_payload = None
    kind = a.model_kind
    if a.resume:
        rp = CKPT_DIR / f"{a.resume}.pt"
        if not rp.exists():
            log.error(f"找不到续训起点 {rp}")
            return 2
        resume_payload = torch.load(rp, map_location="cpu", weights_only=False)
        mcfg = ModelConfig(**resume_payload["model_cfg"])
        kind = resume_payload.get("model_kind", a.model_kind)
        feat = FeatureEncoder(assets) if (mcfg.use_pinyin or mcfg.use_shape) and assets else None
        if mcfg.encoder == "bert" and not has_bert_weights():
            log.error("续训目标需要 BERT 权重，请先运行 00_setup.py")
            return 2
        log.info(f"续训：结构沿用 {a.resume}.pt（encoder={mcfg.encoder}, "
                 f"阈值={mcfg.det_threshold}, kind={kind}），命令行结构开关被忽略")

    lr = a.lr if a.lr is not None else (2e-5 if a.encoder == "bert" else 1e-3)
    tcfg = TrainConfig(epochs=a.epochs, batch_size=a.batch_size, lr=lr,
                       max_train=a.max_train, max_eval=a.max_eval,
                       device=device, fp16=a.fp16, seed=a.seed,
                       patience=a.patience, run_name=a.run_name,
                       lambda_det=a.lambda_det, head_lr_mult=a.head_lr_mult)

    if kind == "tagger":
        model = DirectTagger(vocab, mcfg)
    else:
        model = SoftMaskedSpell(vocab, mcfg, assets if (mcfg.use_pinyin or mcfg.use_shape) else None)

    init_score = None
    if resume_payload is not None:
        model.load_state_dict(resume_payload["model_state"])
        model.to(device)
        base = evaluate_model(model, dev_rows, vocab, feat, assets,
                              batch_size=a.batch_size, device=device,
                              apply_det=(kind == "softmasked"),
                              threshold=mcfg.det_threshold)
        init_score = score_of(base)
        # 先把起点权重完整写入新 run-name，保证「续训若变差」也不会丢失可用模型
        torch.save({
            "model_state": resume_payload["model_state"],
            "model_cfg": cfg_dict(mcfg), "train_cfg": cfg_dict(tcfg),
            "vocab_itos": vocab.itos, "epoch": resume_payload.get("epoch", 0),
            "dev": base, "model_kind": kind,
        }, CKPT_DIR / f"{a.run_name}.pt")
        log.info(f"续训起点 dev score={init_score:.4f}，已预置为 {a.run_name}.pt")

    info = train(model, train_rows, dev_rows, vocab, feat, assets,
                 tcfg, mcfg, out_dir=CKPT_DIR,
                 apply_det=(kind == "softmasked"), init_score=init_score)

    # 把模型种类写进 checkpoint，供 SpellCorrector 还原
    ck = CKPT_DIR / f"{a.run_name}.pt"
    payload = torch.load(ck, map_location="cpu", weights_only=False)
    payload["model_kind"] = kind
    torch.save(payload, ck)

    # 训练结束后：在 dev 上调检测阈值，再用最优阈值跑全部测试集
    from spellcheck.tune import tune_threshold  # noqa: E402
    best = torch.load(ck, map_location="cpu", weights_only=False)
    model.load_state_dict(best["model_state"])
    is_sm = kind == "softmasked"
    dev_rows = read_jsonl(DATA_PROCESSED / "dev.jsonl")
    best_t, dev_res = tune_threshold(model, dev_rows, vocab, feat, assets, device,
                                     a.batch_size, apply_det=is_sm)
    mcfg.det_threshold = best_t
    payload = torch.load(ck, map_location="cpu", weights_only=False)
    payload["model_cfg"] = cfg_dict(mcfg)
    payload["dev_at_best_threshold"] = dev_res
    torch.save(payload, ck)

    reports = {}
    for split in ["test15", "test14", "oov"]:
        rows = read_jsonl(DATA_PROCESSED / f"{split}.jsonl")
        if not rows:
            continue
        r = evaluate_model(model, rows, vocab, feat, assets,
                           batch_size=a.batch_size, device=device,
                           apply_det=is_sm, threshold=best_t)
        reports[split] = r
        log.info(f"[{split}] sentF1 {r['sentence']['f1']:.4f} | "
                 f"detF1 {r['detection']['f1']:.4f} | corF1 {r['correction']['f1']:.4f}")
    save_json({"run_name": a.run_name, "args": vars(a), "train": info,
               "best_threshold": best_t, "test": reports},
              RESULT_DIR / f"{a.run_name}_train_report.json")
    log.info(f"完成，模型在 {ck}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
