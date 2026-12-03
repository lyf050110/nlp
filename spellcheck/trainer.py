"""训练循环：按 dev 句级综合分保存最优 checkpoint，支持早停与 fp16。"""
from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import TrainConfig, ModelConfig, CKPT_DIR, cfg_dict
from .data import SpellDataset, collate
from .evaluator import evaluate_model
from .metrics import score_of
from .models import compute_loss
from .utils import set_seed, save_json, get_logger, count_params

log = get_logger()


def _make_optimizer(model, tcfg: TrainConfig, is_bert: bool):
    """分组学习率：预训练 BERT 用小 lr，随机初始化的检测/纠正头用 10 倍 lr。

    否则新加的 GRU 与分类层在 2e-5 下几乎学不动，检测分支会一直输出 0。
    Tiny 编码器没有预训练部分，全部参数统一用 tcfg.lr。
    """
    pre_decay, pre_no, head_decay, head_no = [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_pretrained = is_bert and "bert" in n.lower()
        no_decay = p.ndim < 2 or "bias" in n or "LayerNorm" in n
        if is_pretrained:
            (pre_no if no_decay else pre_decay).append(p)
        else:
            (head_no if no_decay else head_decay).append(p)
    head_lr = tcfg.lr * (tcfg.head_lr_mult if is_bert else 1.0)
    groups = []
    for params, lr, wd in [
        (pre_decay, tcfg.lr, tcfg.weight_decay),
        (pre_no, tcfg.lr, 0.0),
        (head_decay, head_lr, tcfg.weight_decay),
        (head_no, head_lr, 0.0),
    ]:
        if params:
            groups.append({"params": params, "lr": lr, "weight_decay": wd})
    return torch.optim.AdamW(groups, lr=tcfg.lr)


def train(model, train_rows, dev_rows, vocab, feat, assets,
          tcfg: TrainConfig, mcfg: ModelConfig,
          out_dir: Path = CKPT_DIR, apply_det: bool = True,
          init_score: float | None = None) -> dict:
    """init_score：续训时传入「起点模型」的 dev 分数，避免续训反而变差却覆盖权重。"""
    set_seed(tcfg.seed)
    device = tcfg.device
    model.to(device)
    out_dir.mkdir(parents=True, exist_ok=True)

    from .chinese_bert import maybe_cb_py
    cb_py = maybe_cb_py(mcfg)
    tr = train_rows[: tcfg.max_train] if tcfg.max_train > 0 else train_rows
    dl = DataLoader(SpellDataset(tr, vocab, feat, cb_py=cb_py), batch_size=tcfg.batch_size,
                    shuffle=True, num_workers=tcfg.num_workers, collate_fn=collate)
    opt = _make_optimizer(model, tcfg, is_bert=(mcfg.encoder == "bert"))
    scaler = torch.amp.GradScaler("cuda", enabled=tcfg.fp16 and device.startswith("cuda"))
    total_steps = tcfg.epochs * max(1, len(dl))
    # 只做温和衰减：从 1.0 到 0.5。衰减到 0.1 会让 BERT 微调后期几乎停滞。
    scheduler = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0,
                                                  end_factor=0.5, total_iters=total_steps)

    log.info(f"训练样本 {len(tr)} / 验证样本 {len(dev_rows)} / 可训练参数 {count_params(model):,}")
    best_score = init_score if init_score is not None else -1e9
    best_epoch = 0 if init_score is not None else -1
    no_improve = 0
    history = []
    ckpt_path = out_dir / f"{tcfg.run_name}.pt"

    for ep in range(1, tcfg.epochs + 1):
        model.train()
        running, n_batches = 0.0, 0
        for step, batch in enumerate(dl, 1):
            b = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=tcfg.fp16 and device.startswith("cuda")):
                out = model(b)
                loss, parts = compute_loss(out, b, tcfg.lambda_det, tcfg.det_pos_weight)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.max_grad_norm)
                scaler.step(opt); scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.max_grad_norm)
                opt.step()
            scheduler.step()
            running += parts["total"]; n_batches += 1
            if step % tcfg.log_every == 0:
                log.info(f"  epoch {ep} step {step}/{len(dl)} loss {running / n_batches:.4f}")

        dev = evaluate_model(model, dev_rows, vocab, feat, assets,
                             batch_size=tcfg.batch_size, device=device,
                             apply_det=apply_det, threshold=mcfg.det_threshold,
                             max_n=tcfg.max_eval)
        s = score_of(dev)
        rec = {"epoch": ep, "train_loss": round(running / max(n_batches, 1), 4),
               "dev_sentence_f1": dev["sentence"]["f1"],
               "dev_correction_f1": dev["correction"]["f1"],
               "dev_detection_f1": dev["detection"]["f1"],
               "dev_over_correction": dev["over_correction_rate"],
               "score": round(s, 4)}
        history.append(rec)
        log.info(f"epoch {ep}: loss {rec['train_loss']:.4f} | "
                 f"sentF1 {rec['dev_sentence_f1']:.4f} detF1 {rec['dev_detection_f1']:.4f} "
                 f"corF1 {rec['dev_correction_f1']:.4f} overcor {rec['dev_over_correction']:.4f}")

        if s > best_score + 1e-5:
            best_score, best_epoch, no_improve = s, ep, 0
            torch.save({
                "model_state": model.state_dict(),
                "model_cfg": cfg_dict(mcfg),
                "train_cfg": cfg_dict(tcfg),
                "vocab_itos": vocab.itos,
                "epoch": ep,
                "dev": dev,
            }, ckpt_path)
            log.info(f"  -> 保存最优模型 epoch {ep} ({ckpt_path.name})")
        else:
            no_improve += 1
            if no_improve >= tcfg.patience:
                log.info(f"早停：连续 {no_improve} 轮无提升")
                break

    save_json({"run_name": tcfg.run_name, "best_epoch": best_epoch,
               "best_score": best_score, "history": history,
               "model_cfg": cfg_dict(mcfg), "train_cfg": cfg_dict(tcfg)},
              out_dir / f"{tcfg.run_name}_history.json")
    return {"best_epoch": best_epoch, "best_score": best_score,
            "history": history, "ckpt": str(ckpt_path)}
