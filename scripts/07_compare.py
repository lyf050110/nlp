"""07_compare.py —— 对比两个 run 的评测结果，输出 Markdown 对照表。

用法：
    python scripts/07_compare.py --a main --b main_v2
    python scripts/07_compare.py --a main --b main_v2 --out outputs/results/compare_main_v2.md

读取 outputs/results/{run}_eval.json（由 03_evaluate.py 生成），
按「测试集 × 指标」列出改前 / 改后 / 差值，并在末尾汇总一句话结论。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spellcheck.config import RESULT_DIR  # noqa: E402

METRICS = [("sentence", "句级 F1"), ("detection", "检测 F1"),
           ("correction", "纠正 F1"), ("over_correction_rate", "过纠正率")]
SPLIT_NAME = {"test15": "SIGHAN15", "test14": "SIGHAN14", "oov": "OOV"}


def load(run: str) -> dict:
    p = RESULT_DIR / f"{run}_eval.json"
    if not p.exists():
        raise SystemExit(f"缺少 {p}，请先运行 03_evaluate.py --run-name {run}")
    return json.loads(p.read_text(encoding="utf-8"))


def get(res: dict, split: str, key: str) -> float:
    r = res["results"].get(split, {})
    if key == "over_correction_rate":
        return float(r.get("over_correction_rate", 0.0))
    return float(r.get(key, {}).get("f1", 0.0))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="main", help="改前 run-name")
    ap.add_argument("--b", default="main_v3c", help="改后 run-name")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    ra, rb = load(a.a), load(a.b)
    lines = [f"# {a.a} → {a.b} 对照", ""]
    lines.append(f"- {a.a}: epoch {ra.get('epoch')}, 阈值 {ra.get('model_cfg', {}).get('det_threshold')}")
    lines.append(f"- {a.b}: epoch {rb.get('epoch')}, 阈值 {rb.get('model_cfg', {}).get('det_threshold')}")
    lines.append("")
    lines.append("| 测试集 | 指标 | 改前 | 改后 | 差值 |")
    lines.append("|---|---|---|---|---|")

    deltas: list[float] = []
    for split in [s for s in ("test15", "test14", "oov") if s in ra["results"]]:
        for key, label in METRICS:
            va, vb = get(ra, split, key), get(rb, split, key)
            d = vb - va
            if key != "over_correction_rate":
                deltas.append(d)
            # 过纠正率越低越好，用 ↓ 提示
            arrow = "" if key == "over_correction_rate" else ("↑" if d > 0 else ("↓" if d < 0 else ""))
            lines.append(f"| {SPLIT_NAME.get(split, split)} | {label} | {va:.4f} | {vb:.4f} | "
                         f"**{d:+.4f}** {arrow} |")

    mean_d = sum(deltas) / len(deltas) if deltas else 0.0
    lines += ["", f"三项 F1 平均变化：**{mean_d:+.4f}**", ""]
    if mean_d > 0.01:
        lines.append("结论：续训有明显收益，建议采用新模型并同步更新报告数字。")
    elif mean_d > 0:
        lines.append("结论：有微弱提升，是否替换取决于报告修改成本。")
    else:
        lines.append("结论：续训未见收益（可能已过拟合或 lr 偏大），建议保留原模型，"
                     "在报告中把「续训」写入后续工作。")

    text = "\n".join(lines)
    print(text)
    if a.out:
        out = Path(a.out)
        if not out.is_absolute():
            out = RESULT_DIR / out
        out.write_text(text + "\n", encoding="utf-8")
        print(f"\n已写出 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
