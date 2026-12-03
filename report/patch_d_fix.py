"""修订报告：修正被误改的第 2 章小结标题、第 3 章小节标题与位置（Part D）。"""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "report" / "中文拼写纠错_报告_修订版.docx"


def set_title(p, text: str) -> None:
    p.runs[0].text = text
    for r in p.runs[1:]:
        r.text = ""


def main() -> int:
    d = Document(DOC)
    paras = d.paragraphs

    # ---------- 1. 第 2 章小结标题被误改，恢复 ----------
    p103 = paras[103]
    if p103.text.strip() == "总体设计":
        set_title(p103, "本章小结")
        print("[2 章] P103「总体设计」-> 「本章小结」（第 2.5 节恢复）")

    # ---------- 2. 第 3 章错位标题改为「总体设计」 ----------
    p112 = paras[112]
    if p112.text.strip() == "本章小结":
        set_title(p112, "总体设计")
        print("[3 章] P112「本章小结」-> 「总体设计」（3.2 节）")

    # ---------- 3. 3.4 本章小结 移到第 3 章分节符之前 ----------
    paras = d.paragraphs
    moved = False
    for i, p in enumerate(paras):
        pPr = p._p.find(qn("w:pPr"))
        if pPr is None or pPr.find(qn("w:sectPr")) is None or p.text.strip():
            continue
        if i + 2 >= len(paras):
            continue
        if paras[i + 1].text.strip() != "本章小结":
            continue
        body = paras[i + 2]
        if not body.text.strip().startswith("本章把任务形式化"):
            continue
        p._p.addprevious(paras[i + 1]._p)
        p._p.addprevious(body._p)
        moved = True
        print(f"[3 章] 3.4 本章小结 + 正文已移到 P{i} 分节符之前")
        break
    if not moved:
        print("[3 章] 警告：未找到需要移动的 3.4 小节")

    # ---------- 4. 删除第 6 章后的空段 ----------
    removed = 0
    paras = d.paragraphs
    idx = next(i for i, p in enumerate(paras)
               if p.text.strip().startswith("本项目的第一次迭代"))
    for p in list(d.paragraphs[idx + 1:]):
        if p.text.strip():
            continue
        pPr = p._p.find(qn("w:pPr"))
        if pPr is not None and pPr.find(qn("w:sectPr")) is not None:
            break
        p._p.getparent().remove(p._p)
        removed += 1
    print(f"[空白页] 删除第 6 章后空段 {removed} 个")

    # ---------- 5. 参考文献已有分节符，取消重复分页 ----------
    for p in d.paragraphs:
        if p.text.strip() == "参考文献":
            if p.paragraph_format.page_break_before:
                p.paragraph_format.page_break_before = False
                print("[分页] 取消「参考文献」重复分页")
            break

    # ---------- 6. 尾节页眉残留 ----------
    sec = d.sections[-1]
    for hp in sec.even_page_header.paragraphs:
        for r in hp.runs:
            if "成绩评定表" in r.text:
                r.text = r.text.replace("成绩评定表", "电子科技大学成都学院项目设计报告")
                print("[页眉] 偶数页「成绩评定表」-> 统一页眉")
    for hp in sec.first_page_header.paragraphs:
        for r in hp.runs:
            if "外文资料原文" in r.text:
                r.text = ""
                print("[页眉] 清除首页残留「外文资料原文」")

    # ---------- 7. 封面标题不进目录 ----------
    for p in d.paragraphs:
        if p.text.strip().startswith("《自然语言处理（NLP）》"):
            pPr = p._p.get_or_add_pPr()
            for old in pPr.findall(qn("w:outlineLvl")):
                pPr.remove(old)
            lvl = OxmlElement("w:outlineLvl")
            lvl.set(qn("w:val"), "9")
            pPr.append(lvl)
            print("[目录] 封面标题移出目录大纲")
            break

    d.save(DOC)
    print("saved", DOC)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
