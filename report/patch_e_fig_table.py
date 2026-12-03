"""修订报告：替换插图、固定表格列宽、表 5-2 不跨页、尾节页码（Part E）。"""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.shared import Cm
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "report" / "中文拼写纠错_报告_修订版.docx"
FIG = ROOT / "outputs" / "figures" / "fig1_architecture.png"


def set_col_widths(tbl, widths_cm):
    tbl.autofit = False
    # 表格总宽
    tblPr = tbl._tbl.tblPr
    for old in tblPr.findall(qn("w:tblW")):
        tblPr.remove(old)
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:type"), "dxa")
    tblW.set(qn("w:w"), str(int(sum(widths_cm) * 567)))
    tblPr.append(tblW)
    grid = tbl._tbl.find(qn("w:tblGrid"))
    if grid is not None:
        for gc, w in zip(grid.findall(qn("w:gridCol")), widths_cm):
            gc.set(qn("w:w"), str(int(w * 567)))
    for row in tbl.rows:
        for cell, w in zip(row.cells, widths_cm):
            cell.width = Cm(w)
    for col, w in zip(tbl.columns, widths_cm):
        col.width = Cm(w)


def main() -> int:
    d = Document(DOC)

    # ---------- 1. 替换插图 ----------
    for p in d.paragraphs:
        if p._p.xpath(".//w:drawing"):
            for r in list(p.runs):
                r._element.getparent().remove(r._element)
            p.add_run().add_picture(str(FIG), width=Cm(15.3))
            print("[图 1-1] 已替换为放大字号版")
            break

    # ---------- 2. 表格列宽 ----------
    t1, t2, t3 = d.tables[1], d.tables[2], d.tables[3]
    set_col_widths(t1, [2.6, 2.0, 2.0, 8.8])
    set_col_widths(t2, [3.0, 3.1, 3.1, 3.1, 3.1])
    set_col_widths(t3, [5.2, 2.4, 2.6, 2.6, 2.6])
    print("[表格] 列宽已固定（表 5-1/5-2/5-3）")

    # ---------- 3. 表 5-2 整表不跨页 ----------
    rows = t2.rows
    for i, row in enumerate(rows):
        trPr = row._tr.get_or_add_trPr()
        if trPr.find(qn("w:cantSplit")) is None:
            trPr.append(OxmlElement("w:cantSplit"))
        if i < len(rows) - 1:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.keep_with_next = True
    # 题注与表格首行同页
    for p in d.paragraphs:
        if p.text.strip().startswith("表 5-2"):
            p.paragraph_format.keep_with_next = True
            print("[表格] 表 5-2 设为整体不跨页")
            break

    # ---------- 4. 尾节继承页码 ----------
    sec = d.sections[-1]
    if not sec.footer.is_linked_to_previous:
        sec.footer.is_linked_to_previous = True
        print("[页码] 参考文献/致谢/附录 页脚改为继承前节（恢复页码）")

    d.save(DOC)
    print("saved", DOC)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
