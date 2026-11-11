"""评测口径：句级 / 检测级 / 纠正级 F1 + 过纠正率 + 错误类型分析。

三项 F1 必须分开报告：只报句级会掩盖模型"能发现错但改不对"或"到处乱改"的问题。
本模块与模型解耦，任何基线（规则、MLM、序列标注）只要输出 corrected 句子与判错位置即可评测。
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from .utils import prf


def _gold_positions(row: dict) -> set[int]:
    return {e["pos"] for e in row["errors"]}


def evaluate_predictions(rows: list[dict], predictions: list[dict],
                         assets: dict | None = None) -> dict:
    """评估。

    predictions[i] = {"id": ..., "sentence": 纠正后的句子,
                      "det_pos": 判为错误的位置集合（可为空表示用句子差异推断）}
    """
    assert len(rows) == len(predictions), "样本数与预测数不一致"
    det = [0, 0, 0]      # tp fp fn
    cor = [0, 0, 0]
    sent = [0, 0, 0]
    clean_changed = 0
    clean_total = 0
    by_type = defaultdict(lambda: {"total": 0, "correct": 0, "detected": 0})

    ch2py = assets.get("ch2py", {}) if assets else {}
    same_sh = assets.get("same_shape", {}) if assets else {}

    for r, p in zip(rows, predictions):
        src, tgt = r["src"], r["tgt"]
        out = p["sentence"]
        if len(out) != len(src):
            # 长度不一致时按位置尽量对齐，剩余位置视为未改
            out = (out + src[len(out):])[: len(src)]
        gold = _gold_positions(r)
        det_pos = set(p.get("det_pos") or {i for i, (a, b) in enumerate(zip(src, out)) if a != b})

        # --- 检测级（逐位置） ---
        for i in range(len(src)):
            is_err = i in gold
            flagged = i in det_pos
            if is_err and flagged:
                det[0] += 1
            elif is_err and not flagged:
                det[2] += 1
            elif (not is_err) and flagged:
                det[1] += 1

        # --- 纠正级（逐位置） ---
        changed_all = {i for i, (a, b) in enumerate(zip(src, out)) if a != b}
        for i in range(len(src)):
            is_err = i in gold
            changed = i in changed_all
            if is_err:
                if changed and out[i] == tgt[i]:
                    cor[0] += 1
                else:
                    cor[2] += 1
            else:
                clean_total += 1
                if changed:
                    cor[1] += 1
                    clean_changed += 1

        # --- 句级（只对含错句统计，遵循 SIGHAN 惯例） ---
        if gold:
            perfect = (out == tgt) and (det_pos == gold)
            if perfect:
                sent[0] += 1
            else:
                sent[2] += 1
                if changed_all or det_pos:
                    sent[1] += 1

        # --- 错误类型归因 ---
        for e in r["errors"]:
            i, w, c = e["pos"], e["wrong"], e["correct"]
            if ch2py.get(w) and ch2py.get(w) == ch2py.get(c):
                tp = "同音"
            elif w in same_sh.get(c, []):
                tp = "形近"
            else:
                tp = "其它"
            by_type[tp]["total"] += 1
            if i in det_pos:
                by_type[tp]["detected"] += 1
            if i < len(out) and out[i] == c:
                by_type[tp]["correct"] += 1

    result = {
        "n_samples": len(rows),
        "n_with_errors": sum(1 for r in rows if r["errors"]),
        "detection": prf(*det),
        "correction": prf(*cor),
        "sentence": prf(*sent),
        "over_correction_rate": round(clean_changed / clean_total, 6) if clean_total else 0.0,
        "by_error_type": {
            k: {**v, "detect_rate": round(v["detected"] / v["total"], 4) if v["total"] else 0.0,
                "correct_rate": round(v["correct"] / v["total"], 4) if v["total"] else 0.0}
            for k, v in by_type.items()
        },
    }
    return result


def score_of(result: dict) -> float:
    """模型选择用的单一标量：句级 F1 为主，兼顾纠正级与过纠正惩罚。"""
    return (result["sentence"]["f1"] * 0.6 + result["correction"]["f1"] * 0.4
            - result["over_correction_rate"] * 0.5)


def main_table(results: dict[str, dict]) -> str:
    """把多组实验结果打成 Markdown 表，便于直接贴进报告。"""
    head = ("| 方法 | 句级 P/R/F1 | 检测 P/R/F1 | 纠正 P/R/F1 | 过纠正率 |\n"
            "|---|---|---|---|---|\n")
    lines = []
    for name, r in results.items():
        def s(k):
            x = r[k]
            return f"{x['p']:.3f}/{x['r']:.3f}/**{x['f1']:.3f}**"
        lines.append(f"| {name} | {s('sentence')} | {s('detection')} | {s('correction')} "
                     f"| {r['over_correction_rate']:.4f} |")
    return head + "\n".join(lines)
