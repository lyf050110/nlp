"""02c_train_pinyin.py —— 从 main_v3c 结构扩展续训出「拼音通道」模型。

与 02_train.py --resume 的区别：
  普通续训要求结构完全一致；本脚本从 v3c 继承全部 409 个旧权重，
  只新增并随机初始化拼音通道参数（py_emb.weight + fuse 线性层），
  这样不必从头训练 BERT，几十分钟即可收敛。

产物：outputs/checkpoints/main_v4_py.pt（不覆盖任何现有权重）
流程沿用 02_train.py：训练 -> dev 阈值校准 -> test15/test14/oov/oov_strict 评估。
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
                               RESULT_DIR, resolve_device, cfg_dict)
from spellcheck.data import read_jsonl  # noqa: E402
from spellcheck.features import CharVocab, load_assets, FeatureEncoder  # noqa: E402
from spellcheck.models import SoftMaskedSpell  # noqa: E402
from spellcheck.trainer import train  # noqa: E402
from spellcheck.evaluator import evaluate_model  # noqa: E402
from spellcheck.tune import tune_threshold  # noqa: E402
from spellcheck.utils import save_json, get_logger  # noqa: E402

log = get_logger()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="main_v3c", help="起点 checkpoint run-name")
    ap.add_argument("--run-name", default="main_v4_py")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--head-lr-mult", type=float, default=10.0)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--wang", action="store_true", default=True,
                    help="默认加入 Wang271K；--no-wang 只用 train+synth 做轻量训练")
    ap.add_argument("--no-wang", dest="wang", action="store_false")
    ap.add_argument("--synthetic", action="store_true", default=True)
    ap.add_argument("--max-train", type=int, default=-1, help=">0 用于冒烟测试")
    a = ap.parse_args()

    device = resolve_device("auto")
    src = torch.load(CKPT_DIR / f"{a.src}.pt", map_location="cpu", weights_only=False)
    vocab = CharVocab(src["vocab_itos"])
    assets = load_assets()
    if assets is None:
        log.error("缺少拼音特征资产，请先运行 01_build_data.py")
        return 2

    # 结构：沿用起点，但打开拼音通道
    mcfg = ModelConfig(**src["model_cfg"])
    mcfg.use_pinyin = True
    mcfg.use_shape = False   # E2 消融结论：仅拼音优于双通道
    model = SoftMaskedSpell(vocab, mcfg, assets)

    # 继承旧权重：键存在且形状一致才加载；新增层（py_emb/fuse）保持随机初始化
    old = src["model_state"]
    new = model.state_dict()
    kept, added, skipped = 0, [], []
    for k, v in new.items():
        if k in old and old[k].shape == v.shape:
            new[k] = old[k]
            kept += 1
        elif k in old:
            skipped.append(k)
        else:
            added.append(k)
    model.load_state_dict(new)
    # 关键：fuse 随机初始化会破坏 v3c 的表示（起点 score 崩溃）。
    # 用「近似恒等」初始化 fuse：原来 H 维部分=I，拼音拼接维=0，
    # 这样启用拼音通道的瞬间模型行为≈v3c，再训练可平滑引入拼音信息。
    if model.use_pinyin and not isinstance(model.fuse, torch.nn.Identity):
        H = mcfg.hidden
        with torch.no_grad():
            model.fuse.weight.zero_()
            model.fuse.bias.zero_()
            model.fuse.weight[:, :H].copy_(torch.eye(H))
        log.info("fuse 初始化为近似恒等（原 H 维=I，拼音维=0），起点行为≈v3c")
    # 冻结已训练好的检测头：v3c 的 detF1 已 0.607，高倍 lr 会把它带偏
    #（冒烟时 detF1 冲到 0.67 但 corF1 崩到 0.026）。只让拼音层 + 纠正分支微调。
    for name in ("det_gru", "det_clf"):
        for p in getattr(model, name).parameters():
            p.requires_grad_(False)
    log.info("检测头 det_gru/det_clf 已冻结，仅训练拼音层与纠正分支")
    model.to(device).eval()
    log.info(f"继承 {kept} 个权重；新增 {len(added)} 个：{added}；形状不符跳过 {skipped}")

    # 训练数据：与 v3c 一致（train + synth + wang）
    train_rows = read_jsonl(DATA_PROCESSED / "train.jsonl")
    if a.synthetic:
        train_rows += read_jsonl(DATA_PROCESSED / "train_synth.jsonl")
    if a.wang:
        train_rows += read_jsonl(DATA_PROCESSED / "wang271k.jsonl")
    dev_rows = read_jsonl(DATA_PROCESSED / "dev.jsonl")
    log.info(f"训练样本 {len(train_rows)}，验证 {len(dev_rows)}")

    feat = FeatureEncoder(assets)
    tcfg = TrainConfig(epochs=a.epochs, batch_size=a.batch_size, lr=a.lr,
                       head_lr_mult=a.head_lr_mult, device=device, seed=100,
                       patience=a.patience, run_name=a.run_name,
                       max_train=a.max_train, lambda_det=0.5, log_every=200)
    # 起点 dev 分数作为保底：续训若整体变差则保留起点权重
    base = evaluate_model(model, dev_rows, vocab, feat, assets,
                          batch_size=a.batch_size, device=device,
                          apply_det=True, threshold=mcfg.det_threshold)
    from spellcheck.metrics import score_of
    init_score = score_of(base)
    log.info(f"起点（加拼音层未训练）dev score={init_score:.4f}")
    # 先预置起点权重，保证即使本轮都不如起点，checkpoint 也存在且至少等于 start
    _ck0 = CKPT_DIR / f"{a.run_name}.pt"
    torch.save({"model_state": model.state_dict(), "model_cfg": cfg_dict(mcfg),
                "train_cfg": cfg_dict(tcfg), "vocab_itos": vocab.itos,
                "epoch": 0, "dev": base, "model_kind": "softmasked"}, _ck0)
    log.info(f"已预置起点权重到 {_ck0.name}")

    info = train(model, train_rows, dev_rows, vocab, feat, assets,
                 tcfg, mcfg, out_dir=CKPT_DIR, apply_det=True, init_score=init_score)

    ck = CKPT_DIR / f"{a.run_name}.pt"
    payload = torch.load(ck, map_location="cpu", weights_only=False)
    payload["model_kind"] = "softmasked"
    torch.save(payload, ck)

    # 自检：保存后立刻重新加载，确认 checkpoint 与内存模型一致
    probe = torch.load(ck, map_location="cpu", weights_only=False)
    m_probe = SoftMaskedSpell(vocab, mcfg, assets)
    m_probe.load_state_dict(probe["model_state"])
    m_probe.to(device).eval()
    chk = evaluate_model(m_probe, dev_rows, vocab, feat, assets,
                         batch_size=a.batch_size, device=device,
                         apply_det=True, threshold=mcfg.det_threshold)
    log.info(f"[自检] 重载后 dev sentF1={chk['sentence']['f1']:.4f} "
             f"corF1={chk['correction']['f1']:.4f}（应≈训练末尾）")
    del m_probe

    model.load_state_dict(payload["model_state"])
    model.to(device).eval()
    best_t, dev_res = tune_threshold(model, dev_rows, vocab, feat, assets, device,
                                     a.batch_size, apply_det=True)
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
        r = evaluate_model(model, rows, vocab, feat, assets,
                           batch_size=a.batch_size, device=device,
                           apply_det=True, threshold=best_t)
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
