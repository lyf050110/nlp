"""生成报告用「图 1-1 系统功能模块图」（五层结构）。

用法： python scripts/make_fig1.py
输出： outputs/figures/fig1_architecture.png（1500x560 px，按 15.3cm 宽插入 Word 约 1.5 倍密度）
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).resolve().parent.parent / "outputs" / "figures" / "fig1_architecture.png"

# (层名, 层内模块, 底色, 边框色)
LAYERS = [
    ("数据层", ["SIGHAN 13/14/15 语料", "清洗：去字表外字符", "统一 jsonl\n（src/tgt/errors）",
                "合成增强 / OOV 测试集"], "#DCE9F7", "#4A7EBB"),
    ("特征层", ["字表 21128\n（对齐 BERT）", "拼音表 392 类", "形近字组 573 组",
                "真实混淆对 3207 个"], "#E4F0DA", "#6A9E4F"),
    ("模型层", ["编码器 BERT-base / Tiny", "检测网络 BiGRU → p_i", "软掩码 e_i′ 插值",
                "纠正网络（权重绑定）"], "#FBE3D2", "#D0803C"),
    ("评测层", ["句级 / 检测级 / 纠正级 F1", "过纠正率", "阈值校准（分位数）",
                "错误类型归因\n/ 失败案例"], "#EAE2F4", "#7B62A8"),
    ("应用层", ["SpellCorrector API", "correct.py 命令行", "Flask 网页 Demo",
                "续训 / 校准脚本"], "#FFF3D0", "#C9A227"),
]

FIG_W, FIG_H = 6.0, 2.62          # inch ≈ 15.24 × 6.65 cm
LEFT, RIGHT = 0.085, 0.995        # 层带左右边界（轴坐标）
LABEL_W = 0.072                   # 左侧层名标签宽度
ROW_H, GAP = 0.163, 0.045         # 层高、层间距
TOP = 0.975


def main() -> int:
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=250)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    n = len(LAYERS)
    for idx, (name, mods, fc, ec) in enumerate(LAYERS):
        y_top = TOP - idx * (ROW_H + GAP)
        y_bot = y_top - ROW_H
        y_mid = (y_top + y_bot) / 2

        # 层名标签
        ax.add_patch(FancyBboxPatch(
            (LEFT, y_bot), LABEL_W, ROW_H,
            boxstyle="round,pad=0,rounding_size=0.012",
            linewidth=1.1, edgecolor=ec, facecolor=ec, alpha=0.95, zorder=3))
        # 浅底（应用层的金色）用深色字，保证对比度
        tcolor = "#3D2B00" if name == "应用层" else "white"
        ax.text(LEFT + LABEL_W / 2, y_mid, name, ha="center", va="center",
                fontsize=9.6, color=tcolor, fontweight="bold", zorder=4)

        # 层内模块
        x0 = LEFT + LABEL_W + 0.012
        x1 = RIGHT - 0.004
        k = len(mods)
        inner_gap = 0.010
        box_w = (x1 - x0 - inner_gap * (k - 1)) / k
        for j, m in enumerate(mods):
            bx = x0 + j * (box_w + inner_gap)
            ax.add_patch(FancyBboxPatch(
                (bx, y_bot + 0.012), box_w, ROW_H - 0.024,
                boxstyle="round,pad=0,rounding_size=0.010",
                linewidth=1.0, edgecolor=ec, facecolor=fc, zorder=3))
            ax.text(bx + box_w / 2, y_mid, m, ha="center", va="center",
                    fontsize=6.6, color="#1A1A1A", zorder=4, linespacing=1.45)

        # 层间向下箭头
        if idx < n - 1:
            ax.add_patch(FancyArrowPatch(
                (LEFT + LABEL_W / 2, y_bot - 0.002), (LEFT + LABEL_W / 2, y_bot - GAP + 0.002),
                arrowstyle="-|>", mutation_scale=7, linewidth=1.0,
                color="#666666", zorder=5))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=250, facecolor="white", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", OUT, OUT.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
