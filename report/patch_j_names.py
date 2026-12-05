"""修订报告（Part J）：填写封面组长/成员姓名学号，评定表补项目分工。

分工按本项目实际模块给出默认方案，如与组内分工不符需本人调整。
"""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Pt

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "report" / "中文拼写纠错_报告_修订版.docx"

LEADER = ("2024402060220", "李逸凡")
MEMBERS = [("2024402060219", "文彦博"),
           ("2024402060202", "蒋倩"),
           ("2024402060203", "李雨婷")]

ROLES = (
    "李逸凡：模型结构设计与训练脚本，实验方案与结果分析，报告统稿；\n"
    "文彦博：语料构建与清洗（SIGHAN 13/14/15 解析、Wang271K 转换、严格 OOV 集构建）；\n"
    "蒋倩：评测与消融实验（阈值校准、E1~E5 消融、失败案例归因）；\n"
    "李雨婷：Flask Demo 开发与文档整理（README、图表、附录复现命令）。")


def fill_cell(cell, text: str, size: float = 10.0) -> None:
    p = cell.paragraphs[0]
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    for i, line in enumerate(text.split("\n")):
        if i:
            p.add_run().add_break()
        run = p.add_run(line)
        run.font.size = Pt(size)
        rPr = run._r.get_or_add_rPr()
        if rPr.find(qn("w:rFonts")) is None:
            from docx.oxml import OxmlElement
            rf = OxmlElement("w:rFonts")
            rf.set(qn("w:hint"), "eastAsia")
            rPr.insert(0, rf)


def main() -> int:
    d = Document(DOC)

    # ---- 封面：组长 ----
    for p in d.paragraphs:
        if p.text.strip().startswith("项目组长"):
            for r in p.runs:
                if "学号" in r.text:
                    r.text = f"{LEADER[0]}  {LEADER[1]} "
                    break
            break

    # ---- 封面：三名成员（按给定顺序）----
    i = 0
    for p in d.paragraphs:
        if not p.text.strip().startswith("项目成员：") or i >= len(MEMBERS):
            continue
        text = f"  {MEMBERS[i][0]}  {MEMBERS[i][1]}"
        if len(p.runs) >= 2:
            p.runs[1].text = text
        else:
            p.add_run(text)
        i += 1

    # ---- 评定表：项目分工 ----
    fill_cell(d.tables[0].rows[1].cells[1], ROLES)

    d.save(DOC)
    print("已写入", DOC)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
