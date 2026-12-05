"""修订报告（Part I）：填写封面与成绩评定表中可确定的内容。

只填能确定的：项目名称、日期、心得体会草稿。
组长/成员姓名学号、专业、班级、项目分工需本人提供，保持空白。
"""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Pt

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "report" / "中文拼写纠错_报告_修订版.docx"

PROJECT = "基于 Soft-Masked BERT 的中文拼写纠错系统"
DATE_RUNS = ("2026 年", "12 月", "5 日")

REFLECTION = (
    "一、遇到的问题与解决方法\n"
    "1. 测试集存在数据泄漏。最初构建的 OOV 集与合成训练集有 71% 的错误对重叠，泛化能力被高估；"
    "重建与 train、train_synth、wang271k 三者零重叠的严格 OOV 集后，句级 F1 从 0.150 降到 0.010，"
    "才看到真实水平。\n"
    "2. 训练配置与数据规模不匹配。在 26 万条 Wang271K 上续训时，头部学习率倍数只给了 3，"
    "编码器被新语料推走而检测头没跟上，dev 指标跌到 0.018；对照此前的成功配方"
    "（倍数 20、只训 1 轮）才定位到原因。\n"
    "3. 指标之间会互相背离。换编码器、联合搜索解码阈值、多模型集成三种尝试都能把 token 级 F1 "
    "提上去，句级 F1 却反而下降；后来想明白，句级指标要求整句全对，一处误改就抵消多处正确修复。\n"
    "二、心得\n"
    "最深的体会是「评测口径决定优化方向」——只看单项 F1 容易做出自以为在进步、实际在退步的改动。"
    "另外不要假定更复杂的模型一定更好：ChineseBERT 带音形先验、ELECTRA 的预训练目标与检测任务"
    "同构，两者听上去都该更合适，实测却都不如同条件的 BERT，真正起作用的是预训练是否保留了"
    "字符级信息。"
)


def rewrite_para(p, text: str, size=None) -> None:
    """清空段落所有 run，写入单段文本，保持字号。"""
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    run = p.add_run(text)
    if size:
        run.font.size = Pt(size)
    rPr = run._r.get_or_add_rPr()
    if rPr.find(qn("w:rFonts")) is None:
        from docx.oxml import OxmlElement
        rf = OxmlElement("w:rFonts")
        rf.set(qn("w:hint"), "eastAsia")
        rPr.insert(0, rf)


def main() -> int:
    d = Document(DOC)

    # ---- 封面：项目名称 ----
    for p in d.paragraphs:
        if p.text.strip().startswith("项目名称："):
            rewrite_para(p, f"项目名称：{PROJECT}", size=15)
            break

    # ---- 封面：日期 ----
    for p in d.paragraphs:
        if p.text.strip().startswith("年") and "电子科技大学成都学院" in p.text:
            runs = p.runs
            for i, txt in zip((0, 1, 2, 3, 4), ("2026 年 ", "", "12 月 ", "", "5 日")):
                if i < len(runs):
                    runs[i].text = txt
            break

    # ---- 评定表：项目名称 ----
    t = d.tables[0]
    cell = t.rows[0].cells[1]
    rewrite_para(cell.paragraphs[0], PROJECT, size=11)
    for extra in cell.paragraphs[1:]:
        for r in list(extra.runs):
            r._r.getparent().remove(r._r)

    # ---- 评定表：心得体会（替换模板提示语）----
    cell = t.rows[2].cells[1]
    p = cell.paragraphs[0]
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    lines = REFLECTION.split("\n")
    for i, line in enumerate(lines):
        if i:
            p.add_run().add_break()
        run = p.add_run(line)
        run.font.size = Pt(10)
        rPr = run._r.get_or_add_rPr()
        if rPr.find(qn("w:rFonts")) is None:
            from docx.oxml import OxmlElement
            rf = OxmlElement("w:rFonts")
            rf.set(qn("w:hint"), "eastAsia")
            rPr.insert(0, rf)

    d.save(DOC)
    print("已写入", DOC)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
