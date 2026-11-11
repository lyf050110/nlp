"""04_experiments.py —— 一键跑完开题报告里的 E1~E5，并生成图表与结果表。

    python scripts/04_experiments.py                 # quick：tiny 编码器，几分钟跑完全部实验
    python scripts/04_experiments.py --preset bert  # 正式：bert 编码器（需权重，耗时较长）
    python scripts/04_experiments.py --only E1_softmasked E3_hard_mask

E1 基线对比 / E2 双通道消融 / E3 软掩码 vs 硬掩码 / E4 OOV 泛化 / E5 错误类型归因
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from spellcheck.config import (ModelConfig, TrainConfig, CKPT_DIR,  # noqa: E402
                               DATA_PROCESSED, RESULT_DIR, FIGURE_DIR, resolve_device)
from spellcheck.data import read_jsonl  # noqa: E402
from spellcheck.features import CharVocab, load_assets, FeatureEncoder  # noqa: E402
from spellcheck.models import SoftMaskedSpell, DirectTagger, has_bert_weights  # noqa: E402
from spellcheck.trainer import train  # noqa: E402
from spellcheck.evaluator import predict_rows  # noqa: E402
from spellcheck.metrics import evaluate_predictions, main_table  # noqa: E402
from spellcheck.baselines import BigramConfusionBaseline, MLMTop1Baseline  # noqa: E402
from spellcheck.utils import save_json, get_logger, set_seed  # noqa: E402

log = get_logger()
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def build(model_kind, vocab, assets, mcfg):
    if model_kind == "tagger":
        return DirectTagger(vocab, mcfg)
    return SoftMaskedSpell(vocab, mcfg, assets if (mcfg.use_pinyin or mcfg.use_shape) else None)


def run_one(name: str, opts: dict, common: dict, train_rows, dev_rows,
            vocab, feat, assets, device: str) -> tuple[object, ModelConfig, dict]:
    """训练一个配置，返回 (最优模型, 配置, 训练信息)。"""
    set_seed(common["seed"])
    cfg = dict(common); cfg.update(opts)
    mcfg = ModelConfig(
        encoder=cfg["encoder"], share_encoder=cfg.get("share_encoder", False),
        use_pinyin=cfg.get("use_pinyin", False) and assets is not None,
        use_shape=cfg.get("use_shape", False) and assets is not None,
        hard_mask=cfg.get("hard_mask", False),
        det_threshold=cfg.get("det_threshold", 0.5),
        tiny_hidden=cfg.get("tiny_hidden", 256),
    )
    tcfg = TrainConfig(epochs=cfg["epochs"], batch_size=cfg["batch_size"], lr=cfg["lr"],
                       max_train=cfg["max_train"], max_eval=cfg["max_eval"],
                       device=device, seed=cfg["seed"], patience=cfg["patience"],
                       run_name=name, lambda_det=cfg.get("lambda_det", 0.5),
                       log_every=cfg.get("log_every", 100))
    kind = cfg.get("model_kind", "softmasked")
    model = build(kind, vocab, assets, mcfg)
    log.info(f"\n===== {name} =====")
    info = train(model, train_rows, dev_rows, vocab, feat, assets, tcfg, mcfg,
                 out_dir=CKPT_DIR, apply_det=(kind == "softmasked"))
    # 回填模型种类，并恢复最优权重
    ck = CKPT_DIR / f"{name}.pt"
    payload = torch.load(ck, map_location="cpu", weights_only=False)
    payload["model_kind"] = kind
    torch.save(payload, ck)
    model.load_state_dict(payload["model_state"])
    model.to(device).eval()

    # 在 dev 上自动找检测阈值，避免各实验被固定 0.5 不公平地拖累
    from spellcheck.tune import tune_threshold  # noqa: E402
    from spellcheck.config import cfg_dict  # noqa: E402
    is_sm = kind == "softmasked"
    best_t, dev_res = tune_threshold(model, dev_rows, vocab, feat, assets, device,
                                     cfg["batch_size"], apply_det=is_sm,
                                     clean_calibrate=False)
    mcfg.det_threshold = best_t
    payload = torch.load(ck, map_location="cpu", weights_only=False)
    payload["model_cfg"] = cfg_dict(mcfg)
    payload["dev_at_best_threshold"] = dev_res
    torch.save(payload, ck)
    return model, mcfg, {"train": info, "kind": kind, "opts": cfg,
                         "threshold": best_t}


def evaluate(model, mcfg, rows, vocab, feat, assets, device, batch_size, apply_det):
    preds = predict_rows(model, rows, vocab, feat, batch_size, device,
                         apply_det=apply_det, threshold=mcfg.det_threshold)
    return evaluate_predictions(rows, preds, assets)


def make_figures(results: dict, table: dict, outdir=FIGURE_DIR):
    outdir.mkdir(parents=True, exist_ok=True)
    # 图 1：E1 主实验三项 F1
    e1 = {k: v for k, v in table.items() if k.startswith("E1") or k.startswith("B")}
    if e1:
        names = list(e1)
        x = range(len(names))
        w = 0.26
        fig, ax = plt.subplots(figsize=(10, 4.6))
        for j, (key, color) in enumerate([("sentence", "#c0392b"),
                                          ("detection", "#2980b9"),
                                          ("correction", "#27ae60")]):
            ax.bar([i + (j - 1) * w for i in x], [e1[n][key]["f1"] for n in names],
                   w, label={"sentence": "句级 F1", "detection": "检测级 F1",
                             "correction": "纠正级 F1"}[key], color=color)
        ax.set_xticks(list(x)); ax.set_xticklabels(names, rotation=18, ha="right")
        ax.set_ylim(0, 1); ax.set_ylabel("F1"); ax.set_title("E1 基线与主模型对比")
        ax.legend(); ax.grid(axis="y", alpha=0.3)
        fig.tight_layout(); fig.savefig(outdir / "e1_main.png", dpi=140); plt.close(fig)

    # 图 2：消融（含软/硬掩码）
    abl = {k: v for k, v in table.items() if k.startswith(("E1_softmasked", "E1_enhanced", "E2", "E3"))}
    if abl:
        names = list(abl)
        fig, ax = plt.subplots(figsize=(9, 4))
        vals = [abl[n]["sentence"]["f1"] for n in names]
        colors = ["#7f8c8d"] + ["#2980b9"] * (len(names) - 2) + ["#c0392b"]
        ax.barh(names, vals, color=colors[:len(names)])
        ax.set_xlim(0, 1); ax.set_xlabel("句级 F1")
        ax.set_title("E2/E3 消融：双通道与软掩码的贡献")
        for i, v in enumerate(vals):
            ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=9)
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout(); fig.savefig(outdir / "e2_e3_ablation.png", dpi=140); plt.close(fig)

    # 图 3：错误类型纠正率
    base = table.get("E1_enhanced") or table.get("E1_softmasked")
    if base and base.get("by_error_type"):
        types = base["by_error_type"]
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ks = list(types)
        ax.bar(ks, [types[k]["correct_rate"] for k in ks], color="#8e44ad", width=0.5)
        ax.set_ylim(0, 1); ax.set_ylabel("纠正准确率")
        ax.set_title("E5 分错误类型的纠正能力")
        for i, k in enumerate(ks):
            ax.text(i, types[k]["correct_rate"] + 0.02,
                    f"{types[k]['correct_rate']:.3f}\n(n={types[k]['total']})",
                    ha="center", fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout(); fig.savefig(outdir / "e5_error_types.png", dpi=140); plt.close(fig)
    log.info(f"图表已输出到 {outdir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["quick", "bert"], default="quick")
    ap.add_argument("--only", nargs="*", default=None, help="只跑指定实验名")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--max-eval", type=int, default=-1)
    ap.add_argument("--eval-max-n", type=int, default=-1, help="评测时每个 split 取前 N 条")
    ap.add_argument("--skip-mlm", action="store_true", help="跳过耗时的 B1 MLM 基线")
    a = ap.parse_args()

    device = resolve_device(a.device)
    if a.preset == "bert" and not has_bert_weights():
        log.error("bert 预设需要权重，请先运行 00_setup.py；或改用 --preset quick")
        return 2

    train_rows = read_jsonl(DATA_PROCESSED / "train.jsonl")
    dev_rows = read_jsonl(DATA_PROCESSED / "dev.jsonl")
    test15 = read_jsonl(DATA_PROCESSED / "test15.jsonl")
    oov = read_jsonl(DATA_PROCESSED / "oov.jsonl")
    if not train_rows or not test15:
        log.error("数据未构建，请先运行 01_build_data.py")
        return 2
    vocab = CharVocab.from_file(DATA_PROCESSED / "char_vocab.json")
    assets = load_assets()
    feat = FeatureEncoder(assets) if assets else None

    common = (dict(encoder="bert", lr=2e-5, epochs=6, batch_size=16,
                   max_train=-1, patience=2, tiny_hidden=256, seed=100,
                   max_eval=a.max_eval, log_every=100, share_encoder=True)
              if a.preset == "bert" else
              dict(encoder="tiny", lr=1e-3, epochs=10, batch_size=24,
                   max_train=-1, patience=10, tiny_hidden=256, seed=100,
                   max_eval=a.max_eval, log_every=120, share_encoder=False))
    if a.epochs is not None:
        common["epochs"] = a.epochs
    if a.max_train is not None:
        common["max_train"] = a.max_train

    tag = "bert" if a.preset == "bert" else "quick"
    experiments = [
        ("E1_B2_tagger", dict(model_kind="tagger")),
        ("E1_softmasked", dict(model_kind="softmasked")),
        ("E1_enhanced", dict(model_kind="softmasked", use_pinyin=True, use_shape=True)),
        ("E2_pinyin_only", dict(model_kind="softmasked", use_pinyin=True)),
        ("E2_shape_only", dict(model_kind="softmasked", use_shape=True)),
        ("E3_hard_mask", dict(model_kind="softmasked", hard_mask=True)),
    ]
    if a.only:
        experiments = [e for e in experiments if e[0] in a.only]

    def _rows(name, limit):
        src = oov if name == "oov" else test15
        return src[:limit] if limit > 0 else src

    table: dict[str, dict] = {}
    oov_table: dict[str, dict] = {}
    meta: dict[str, dict] = {}

    # ---- B0：纯规则基线（不训练） ----
    if a.only is None or "B0_rule" in a.only:
        log.info("\n===== B0_rule（混淆集 + bigram）=====")
        b0 = BigramConfusionBaseline(vocab, assets, train_rows)
        for split, rows in [("test15", _rows("test15", a.eval_max_n)),
                            ("oov", _rows("oov", a.eval_max_n))]:
            res = evaluate_predictions(rows, b0.predict(rows), assets)
            (oov_table if split == "oov" else table)["B0_rule"] = res
        log.info(f"B0 句级 F1 {table['B0_rule']['sentence']['f1']:.4f}")

    # ---- B1：MLM top-1（可选，只取小样本控制耗时） ----
    if not a.skip_mlm and has_bert_weights() and (a.only is None or "B1_mlm" in a.only):
        try:
            log.info("\n===== B1_mlm（逐字掩码 top-1）=====")
            b1 = MLMTop1Baseline(vocab, device=device, chunk=8)
            n = a.eval_max_n if a.eval_max_n > 0 else 200
            rows = test15[:n]
            table["B1_mlm"] = evaluate_predictions(rows, b1.predict(rows), assets)
        except Exception as e:
            log.warning(f"B1 跳过：{e}")

    # ---- 训练类实验 ----
    for name, opts in experiments:
        model, mcfg, info = run_one(f"{tag}_{name}", opts, common,
                                    train_rows, dev_rows, vocab, feat, assets, device)
        meta[name] = info
        apply_det = info["kind"] == "softmasked"
        table[name] = evaluate(model, mcfg, _rows("test15", a.eval_max_n),
                               vocab, feat, assets, device, common["batch_size"], apply_det)
        oov_table[name] = evaluate(model, mcfg, _rows("oov", a.eval_max_n),
                                   vocab, feat, assets, device, common["batch_size"], apply_det)
        log.info(f"{name}: test15 句级 F1 {table[name]['sentence']['f1']:.4f} | "
                 f"oov {oov_table[name]['sentence']['f1']:.4f}")
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    md = ("# 实验结果（%s 预设）\n\n" % tag +
          "## E1 主表 · SIGHAN15 test\n\n" + main_table(table) + "\n\n" +
          "## E4 泛化 · 未见混淆对 OOV 测试集\n\n" + main_table(oov_table) + "\n\n" +
          "## E5 错误类型归因（增强模型）\n\n")
    et = (table.get("E1_enhanced") or table.get("E1_softmasked") or {}).get("by_error_type", {})
    md += "| 类型 | 数量 | 检出率 | 纠正率 |\n|---|---|---|---|\n"
    for k, v in et.items():
        md += f"| {k} | {v['total']} | {v['detect_rate']:.3f} | {v['correct_rate']:.3f} |\n"

    (RESULT_DIR / f"experiments_{tag}.md").write_text(md, encoding="utf-8")
    save_json({"preset": tag, "generated_at": datetime.now().isoformat(),
               "common": {**{k: str(v) if isinstance(v, Path) else v
                             for k, v in common.items()},
                          "threshold_policy": "dev_f1_only（不做干净位置校准）"},
               "test15": table, "oov": oov_table, "meta": meta},
              RESULT_DIR / f"experiments_{tag}.json")
    make_figures({}, table)
    log.info(f"\n{md}")
    log.info(f"结果已保存到 {RESULT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
