"""修订报告（Part H）：5.4 扩写为三编码器对比，新增 5.5 解码与集成实验。

依据：outputs/results/{electra_v1,main_cb_v4,main_v2,main_v4_py_v3}_train_report.json、
      decode_tune_main_v4_py_v3.{json,md}、ensemble_eval.{json,md}
"""
from __future__ import annotations

import copy
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "report" / "中文拼写纠错_报告_修订版.docx"

SEC_TITLE_54 = "换编码器实验：ChineseBERT 与 ELECTRA"

P_ELECTRA = (
    "在此基础上又替换为 ELECTRA-base 做第二个对照。选它的理由是预训练目标与检测任务"
    "在形式上完全同构：ELECTRA 训练判别器逐 token 判断该位置是否被 generator 替换过，"
    "这正是拼写纠错检测网络要做的事。实验条件与 BERT 版对齐（1.26 万条训练句、10 轮、"
    "独立输出头、同一检测头结构）。结果却相反：test15 句级 F1 仅 0.1667、检测 F1 0.3194，"
    "不到同轮次 BERT（0.3548 / 0.4412）的一半。两个对照合起来指向同一个原因——重要的不是"
    "「预训练任务形式是否像检测」，而是预训练是否强制模型保留字符级身份信息：BERT 的 MLM "
    "必须精确重建被掩码的那个字，字符级表征因此得以保留；ELECTRA 只需输出真/假，"
    "字级细节反而被压缩。三个编码器的同轮次对比如表 5-5 所示。")

CAP_55 = "表 5-5  三种编码器在同一训练条件（1.26 万条、无 Wang271K、无候选重排）下的对比"
TAB_55 = [
    ["编码器", "预训练任务", "轮次", "句级 F1", "检测 F1"],
    ["BERT-base", "MLM 掩码重建", "10", "0.3548", "0.4412"],
    ["ELECTRA-base", "替换检测（二分类）", "10", "0.1667", "0.3194"],
    ["ChineseBERT", "MLM + 音形融合", "16", "0.1552", "0.3662"],
]

P_CONCLUSION_54 = (
    "三个编码器的对比说明，替换 backbone 在本任务上不能带来收益：ChineseBERT 引入了音形先验，"
    "但其融合嵌入破坏了「输入字向量 ↔ 输出字」的对应关系；ELECTRA 的预训练目标虽与检测同构，"
    "却缺少字符级监督。标准 BERT 的 MLM 恰好兼顾两者——既有字符级的精确重建，"
    "又有干净的输入输出对应。这也解释了为什么在 SIGHAN 这类字级替换任务上，"
    "bert-base-chinese 至今仍是难以替代的基线。")

SEC_TITLE_55 = "解码策略与集成实验"

P_DIAG = (
    "在考虑换范式之前，先定位现有系统的失败构成。对正式版在 SIGHAN15 test（628 句）上逐句归因："
    "完全正确 42.4%，完全漏检 26.4%，部分漏检 9.2%，检出但改错 4.0%，额外误改 3.3%。"
    "漏检合计 35.6%，是最大的失败来源；而「多改」类错误合计仅 7.3%。这一分布指向一个"
    "直观的推断：既然主要问题是漏检，那么放宽检测阈值、提高召回应当能提升句级 F1。")

P_GRID = (
    "为验证该推断，把检测阈值与重排三参数（w_lm、w_form、margin）放进同一个网格"
    "（5×6×3×5 共 450 组）在 dev 上搜索，并用 A/B 分折（前 60% 选参、后 40% 验证）"
    "检查过拟合。结果与推断相反：阈值从 0.80 降到 0.75，检测 F1 从 0.5778 升到 0.6281，"
    "句级 F1 却从 0.4286 降到 0.4147；450 组中没有任何配置的句级 F1 超过基线，"
    "见表 5-6。")

CAP_56 = "表 5-6  解码参数联合搜索（dev，450 组网格）的基线与最优配置"
TAB_56 = [
    ["配置", "阈值", "句级 F1", "检测 F1", "纠正 F1"],
    ["正式版基线", "0.80", "0.4286", "0.5778", "0.5312"],
    ["网格综合分最优", "0.75", "0.4147", "0.6281", "0.6005"],
]

P_EXPLAIN = (
    "这一反常现象由句级指标的定义决定：一句话中只要有一个字被改错，整句即判为错误。"
    "放宽阈值新抓出来的位置，恰恰是模型最没把握的那些，改错的概率高——一处误改就抵消了"
    "多处正确修复；而漏检只是少改一个字，在多错句里本来也不会判对。因此在句级口径下，"
    "「多改」的边际收益为负。0.80 这个保守阈值不是调参不足，而是句级 F1 这一指标下的"
    "合理选择，过纠正率 0.0028 也是该权衡的自然结果。")

P_ENS = (
    "最后尝试多模型集成：从正式版出发，用三个不同随机种子各微调 2 轮，再对检测概率与"
    "纠正 softmax 概率取平均，阈值在 dev 上重新校准为 0.75。集成确实提升了 token 级指标——"
    "检测 F1 从 0.7082 升到 0.7277、纠正 F1 从 0.6853 升到 0.7082，OOV 句级从 0.2930 升到 "
    "0.3166、严格 OOV 从 0.1010 升到 0.1143；但标准测试集句级反而下降（SIGHAN15 由 0.5592 "
    "降至 0.5333，SIGHAN14 由 0.4224 降至 0.3938），见表 5-7。原因与前一段相同：概率平均后"
    "分布更平滑，校准阈值降到 0.75，改动随之增多。集成的增益本质是「更愿意改」，"
    "与句级指标偏好的「少改但改准」方向相反。")

CAP_57 = "表 5-7  四模型集成与单模型对比（阈值各自在 dev 上校准）"
TAB_57 = [
    ["系统", "SIGHAN15", "SIGHAN14", "OOV", "严格 OOV"],
    ["正式版单模型", "0.5592", "0.4224", "0.2930", "0.1010"],
    ["四模型集成", "0.5333", "0.3938", "0.3166", "0.1143"],
]

P_CONCLUSION_55 = (
    "至此三条路线——替换编码器、调整解码参数、多模型集成——都未能超过 0.553。可以认为，"
    "在公开可用语料规模与 12 层 BERT 的容量下，本框架在 SIGHAN15 上的上限就在 0.55 附近。"
    "继续提升需要更换任务范式（例如序列标注 + CRF 的检测端、或生成式纠错），"
    "或引入规模更大、质量更高的真实纠错语料，而不是在现有结构上继续微调超参。")

HEAD = ["编码器", "预训练任务", "轮次", "句级 F1", "检测 F1"]


def fill_cell(cell, text: str, bold: bool) -> None:
    p = cell.paragraphs[0]
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    run = p.add_run(text)
    run.font.bold = bold
    rPr = run._r.get_or_add_rPr()
    if rPr.find(qn("w:rFonts")) is None:
        from docx.oxml import OxmlElement
        rf = OxmlElement("w:rFonts")
        rf.set(qn("w:hint"), "eastAsia")
        rPr.insert(0, rf)


def clone_table(doc: Document, src_idx: int, n_rows: int) -> Table:
    """复制一张 5 列表格，裁成 n_rows 行并填入内容。"""
    tbl = copy.deepcopy(doc.tables[src_idx]._tbl)
    trs = tbl.findall(qn("w:tr"))
    while len(trs) > n_rows:
        tbl.remove(trs.pop())
    return Table(tbl, doc._body)


def find(doc, prefix: str):
    for p in doc.paragraphs:
        if p.text.strip().startswith(prefix):
            return p
    raise LookupError(prefix)


def main() -> int:
    doc = Document(DOC)

    p2 = find(doc, "词表由 21128 扩到 23236")
    p_old_concl = find(doc, "在与正式版可比的训练条件下")
    sec54 = find(doc, "换编码器实验：ChineseBERT")
    ch6 = find(doc, "总结与展望")

    # 5.4 标题改名
    for r in sec54.runs:
        if "ChineseBERT" in r.text:
            r.text = SEC_TITLE_54
            break

    src_idx = next(i for i, t in enumerate(doc.tables)
                   if len(t.rows) == 5 and len(t.columns) == 5)

    cur = doc.tables[src_idx]._tbl   # 锚在表 5-4 之后，保证「表 5-4 → ELECTRA 段 → 表 5-5」顺序
    # (1) ELECTRA 段
    p = doc.add_paragraph(P_ELECTRA, style="Normal")
    cur.addnext(p._p); cur = p._p
    # (2) 表 5-5 题注 + 表
    p = doc.add_paragraph(CAP_55, style="Normal")
    cur.addnext(p._p); cur = p._p
    tbl55 = clone_table(doc, src_idx, len(TAB_55))
    for i, row in enumerate(TAB_55):
        for j, v in enumerate(row):
            fill_cell(tbl55.rows[i].cells[j], v, bold=(i == 0))
    cur.addnext(tbl55._tbl); cur = tbl55._tbl
    # (3) 替换原结论段
    for r in list(p_old_concl.runs):
        r._r.getparent().remove(r._r)
    run = p_old_concl.add_run(P_CONCLUSION_54)
    rPr = run._r.get_or_add_rPr()
    from docx.oxml import OxmlElement
    rf = OxmlElement("w:rFonts"); rf.set(qn("w:hint"), "eastAsia"); rPr.insert(0, rf)

    # (4) 新增 5.5 节（插在第 6 章之前）
    blocks = []
    p = doc.add_paragraph(SEC_TITLE_55, style="一级节标题"); blocks.append(p._p)
    for text in (P_DIAG, P_GRID):
        p = doc.add_paragraph(text, style="Normal"); blocks.append(p._p)
    p = doc.add_paragraph(CAP_56, style="Normal"); blocks.append(p._p)
    tbl56 = clone_table(doc, src_idx, len(TAB_56))
    for i, row in enumerate(TAB_56):
        for j, v in enumerate(row):
            fill_cell(tbl56.rows[i].cells[j], v, bold=(i == 0))
    blocks.append(tbl56._tbl)
    for text in (P_EXPLAIN, P_ENS):
        p = doc.add_paragraph(text, style="Normal"); blocks.append(p._p)
    p = doc.add_paragraph(CAP_57, style="Normal"); blocks.append(p._p)
    tbl57 = clone_table(doc, src_idx, len(TAB_57))
    for i, row in enumerate(TAB_57):
        for j, v in enumerate(row):
            fill_cell(tbl57.rows[i].cells[j], v, bold=(i == 0))
    blocks.append(tbl57._tbl)
    p = doc.add_paragraph(P_CONCLUSION_55, style="Normal"); blocks.append(p._p)

    for el in blocks:
        ch6._p.addprevious(el)

    # (5) 目录域标记 dirty
    for it in doc.element.body.iter(qn("w:instrText")):
        if "TOC" in (it.text or ""):
            prev = it.getparent().getprevious()
            while prev is not None:
                fc = prev.find(".//" + qn("w:fldChar"))
                if fc is not None and fc.get(qn("w:fldCharType")) == "begin":
                    fc.set(qn("w:dirty"), "true")
                    break
                prev = prev.getprevious()
            break

    doc.save(DOC)
    print("已写入", DOC)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
