"""修订报告：分节位置、空白页、尾页页眉、目录收录（Part C）。"""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "report" / "中文拼写纠错_报告_修订版.docx"


def find(d, text, prefix=False):
    for i, p in enumerate(d.paragraphs):
        t = p.text.strip()
        if (t.startswith(text) if prefix else t == text):
            return i, p
    raise KeyError(text)


def main() -> int:
    d = Document(DOC)

    # ---------- 1. 把 3.4 本章小结 移回第 3 章（分节符之前） ----------
    sect_para = None
    for p in d.paragraphs:
        pPr = p._p.find(qn("w:pPr"))
        if pPr is not None and pPr.find(qn("w:sectPr")) is not None and not p.text.strip():
            # 3 章末尾的分节空段：紧随其后的标题应为「本章小结」
            nxt = p._p.getnext()
            if nxt is not None and "".join(nxt.itertext()).strip() == "本章小结":
                sect_para = p
                break
    if sect_para is None:
        raise SystemExit("未找到第 3 章末尾的分节段")

    i_t, p_title = find(d, "本章小结")
    i_b, p_body = find(d, "本章把任务形式化", prefix=True)
    sect_para._p.addprevious(p_title._p)
    sect_para._p.addprevious(p_body._p)
    print("[3 章] 3.4 本章小结已移到分节符之前")

    # ---------- 2. 删除第 6 章后的空段（消除空白页） ----------
    removed = 0
    for p in list(d.paragraphs):
        if p.text.strip():
            continue
        pPr = p._p.find(qn("w:pPr"))
        if pPr is not None and pPr.find(qn("w:sectPr")) is not None:
            continue
        prev = p._p.getprevious()
        nxt = p._p.getnext()
        # 仅删除夹在正文段与分节段之间的纯空段
        if prev is not None and nxt is not None:
            prev_txt = "".join(prev.itertext()).strip()
            if prev_txt.startswith("本项目的第一次迭代") and nxt.find(qn("w:pPr")) is not None \
                    and nxt.find(qn("w:pPr")).find(qn("w:sectPr")) is not None:
                p._p.getparent().remove(p._p)
                removed += 1
    print(f"[空白页] 删除第 6 章后空段 {removed} 个")

    # ---------- 3. 分节符已分页，取消参考文献的额外分页 ----------
    i, p_ref = find(d, "参考文献")
    if p_ref.paragraph_format.page_break_before:
        p_ref.paragraph_format.page_break_before = False
        print("[分页] 取消「参考文献」的重复分页（该处已有分节符）")

    # ---------- 4. 尾部节页眉残留 ----------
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

    # ---------- 5. 封面标题不进目录 ----------
    i, p_cover = find(d, "《自然语言处理（NLP）》工程项目报告")
    pPr = p_cover._p.get_or_add_pPr()
    for old in pPr.findall(qn("w:outlineLvl")):
        pPr.remove(old)
    lvl = OxmlElement("w:outlineLvl")
    lvl.set(qn("w:val"), "9")
    pPr.append(lvl)
    print("[目录] 封面标题设为正文大纲级别，不再收录进目录")

    d.save(DOC)
    print("saved", DOC)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
