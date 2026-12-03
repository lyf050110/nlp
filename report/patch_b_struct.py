"""修订报告：结构、页眉、插图、题注、高亮（Part B）。

只改副本 `report/中文拼写纠错_报告_修订版.docx`，须在 patch_a_text.py 之后运行。
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "report" / "中文拼写纠错_报告_修订版.docx"
FIG = ROOT / "outputs" / "figures" / "fig1_architecture.png"

SUMMARY_3 = (
    "本章把任务形式化为等长字符替换，并给出唯一的数据格式约定与主模型的前向计算过程；"
    "结构上采用数据层、特征层、模型层、评测层、应用层五层划分，层间只通过统一 jsonl 与配置对象传递状态，"
    "所有消融开关暴露在命令行，使对照实验不必复制代码。下一章说明这些模块在代码中如何落地。"
)


def find_para(d, text: str, start: int = 0, prefix: bool = False):
    for i, p in enumerate(d.paragraphs[start:], start=start):
        t = p.text.strip()
        if (t.startswith(text) if prefix else t == text):
            return i, p
    raise KeyError(text)


def main() -> int:
    d = Document(DOC)

    # ---------- 1. 第 3 章补 3.2 / 3.3 / 3.4 ----------
    i, p = find_para(d, "本章小结")           # 实际是「总体设计」内容上方的错位标题
    p.runs[0].text = "总体设计"
    for r in p.runs[1:]:
        r.text = ""
    print("[3 章] 「本章小结」-> 「总体设计」")

    i, p_mod = find_para(d, "模块间通过配置对象传递状态：DataConfig 管理", start=100, prefix=True)
    # 找到该段的起始段落（正文可能被拆成多段，这里取包含关键字的整段）
    p_mod.insert_paragraph_before("模块设计", style="一级节标题")
    print("[3 章] 插入「3.3 模块设计」标题")

    # 在 4 章之前插入本章小结
    i4, p_ch4 = find_para(d, "项目实现")
    body = p_ch4.insert_paragraph_before(SUMMARY_3)
    body.style = d.styles["Normal"]
    title = body.insert_paragraph_before("本章小结", style="一级节标题")
    print("[3 章] 补「3.4 本章小结」标题与小结正文")

    # ---------- 2. 第 4 章标题与 4.1 层级 ----------
    p_ch4.runs[0].text = "算法实现"
    for r in p_ch4.runs[1:]:
        r.text = ""
    print("[4 章] 标题「项目实现」-> 「算法实现」")

    i, p41 = find_para(d, "代码逻辑分析")
    if p41.style is not None and p41.style.name == "二级节标题":
        p41.style = d.styles["一级节标题"]
        print("[4 章] 「代码逻辑分析」样式 二级节标题 -> 一级节标题（编号 4.1.1 -> 4.1）")

    # ---------- 3. 页眉 ----------
    fixes = {
        "开源云平台Hadoop": "算法设计",
        "系统的实现": "算法实现",
        "XXX 系统（算法）的测试": "实验结果分析和讨论",
        "XXX系统（算法）的测试": "实验结果分析和讨论",
    }
    seen = set()
    for sec in d.sections:
        for hdr in (sec.header, sec.first_page_header, sec.even_page_header):
            if hdr is None or not hdr.paragraphs:
                continue
            key = id(hdr._element)
            if key in seen:
                continue
            seen.add(key)
            for p in hdr.paragraphs:
                for r in p.runs:
                    for bad, good in fixes.items():
                        if bad in r.text:
                            r.text = r.text.replace(bad, good)
                            print(f"[页眉] {bad} -> {good}")
    print(f"[页眉] 共检查 {len(seen)} 个页眉部件")

    # ---------- 4. 替换图 1-1 ----------
    for p in d.paragraphs:
        drawings = p._p.findall(qn("w:r"))
        if p._p.xpath(".//w:drawing"):
            for r in list(p.runs):
                r._element.getparent().remove(r._element)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(str(FIG), width=Cm(15.3))
            print("[图 1-1] 空白画布已替换为 fig1_architecture.png")
            break

    # ---------- 5. 表题注 ----------
    cap_tpl = None
    for p in d.paragraphs:
        if p.text.strip().startswith("图 1-1"):
            cap_tpl = p._p
            break
    captions = [
        ("表 5-1  数据集划分与规模"),
        ("表 5-2  主模型在三个测试集上的结果（检测阈值 0.80）"),
        ("表 5-3  E1~E5 消融结果（tiny 编码器，SIGHAN15 test，F1）"),
    ]
    for tbl, cap in zip(d.tables[1:4], captions):
        new_p = deepcopy(cap_tpl)
        # 只保留一个 run 并写入题注文字
        runs = new_p.findall(qn("w:r"))
        for r in runs[1:]:
            new_p.remove(r)
        for t in runs[0].findall(qn("w:t")):
            runs[0].remove(t)
        t = runs[0].makeelement(qn("w:t"), {})
        t.text = cap
        runs[0].append(t)
        tbl._tbl.addprevious(new_p)
        print(f"[题注] {cap}")

    # ---------- 6. 清高亮 ----------
    n_hl = 0
    for p in d.paragraphs:
        for r in p.runs:
            if r.font.highlight_color is not None:
                r.font.highlight_color = None
                n_hl += 1
    for t in d.tables:
        for row in t.rows:
            for c in row.cells:
                for p in c.paragraphs:
                    for r in p.runs:
                        if r.font.highlight_color is not None:
                            r.font.highlight_color = None
                            n_hl += 1
    print(f"[高亮] 清除 {n_hl} 处黄色底纹")

    # ---------- 7. 参考文献 / 致谢 / 附录 另起页 ----------
    for title in ("参考文献", "致谢", "附录 A  运行环境与复现命令"):
        i, p = find_para(d, title)
        p.paragraph_format.page_break_before = True
        print(f"[分页] 「{title}」另起页")

    d.save(DOC)
    print("saved", DOC)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
