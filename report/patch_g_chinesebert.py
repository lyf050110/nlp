"""修订报告（Part G）：插入 5.4「换编码器实验：ChineseBERT」一节，更新目录域与总结章。

依据：outputs/results/chinesebert_eval.md、chinesebert_eval.json、
      rerank_config_main_cb_v4.json、main_cb_v4_train_report.json
"""
from __future__ import annotations

import copy
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "report" / "中文拼写纠错_报告_修订版.docx"

SEC_TITLE = "换编码器实验：ChineseBERT"

P1 = ("第 5.2 节的拼音信息是通过外挂通道 py_emb 注入的。为进一步验证音形先验的作用方式，"
      "本节把编码器由 bert-base-chinese 换成 ChineseBERT，使拼音与字形信息在预训练阶段"
      "就已融入字表示。ChineseBERT 把每个汉字表示为字向量、拼音向量与字形向量的融合结果："
      "拼音按 TONE3 展开为 8 个字母 id，字形由三种字体渲染的 24×24 图像经卷积编码。"
      "官方实现依赖旧版 transformers 的建模路径，在本项目的 transformers 5.x 环境下不能"
      "直接加载，因此重写了融合嵌入层，只复用新版 BertEncoder 作为编码主体，官方权重零缺失载入。")

P2 = ("词表由 21128 扩到 23236，是原词表的严格超集，训练数据无需重建；但 vocab.txt 末尾含"
      "3 个空行，需按输出层行数裁剪，否则会产生 2 个越界 id。训练中还发现一个必须处理的"
      "问题：标准 BERT 把纠正头与输入字嵌入绑定（与 MLM 头权重共享）能显著加速收敛，"
      "而 ChineseBERT 的字嵌入只是三路输入之一，与融合后的隐状态空间并不对齐。对照实验显示，"
      "沿用绑定头训练 8 轮后 SIGHAN15 句级 F1 仅 0.092、纠正 F1 0.114；改为独立输出头"
      "（仍由字嵌入初始化但独立更新）后，4 轮即达 0.127 与 0.171，因此该版本采用独立输出头。")

P3 = ("在与正式版可比的训练条件下（1.26 万条训练句、未引入 Wang271K、累计 16 轮），"
      "ChineseBERT 版的句级 F1 明显低于标准 BERT 版（0.185 对 0.553）。原因有三："
      "其一，融合嵌入打破了输入字向量与输出字之间的直接对应，纠正头需要远多于此的语料才能收敛；"
      "其二，本轮数据规模约为正式版的 1/20；其三，12 层编码器叠加字形查表使单轮耗时约为"
      "标准 BERT 的两倍，同等时间下训练轮数偏少。但检测 F1 与 OOV 表现并不差（OOV 检测 0.620），"
      "且候选重排在该版本上的增益更大（SIGHAN15 +0.030、严格 OOV +0.059），说明独立输出头的"
      "候选分布更适合重排。该结果与 Sun 等在原文中报告的 SIGHAN 成绩并不矛盾——原文使用了"
      "远大于本项目的训练语料。故本节定位为一次受数据规模限制的对照实验，正式版本仍采用"
      "5.2 节的「BERT + 拼音通道 + 候选重排」配置。")

CAPTION = "表 5-4  ChineseBERT 版在四个测试集上的结果（检测阈值 0.80）"
HEAD = ["测试集", "句级（无重排）", "句级（重排）", "检测 F1", "纠正 F1"]
ROWS = [
    ["SIGHAN15 test", "0.155", "0.185", "0.366", "0.264"],
    ["SIGHAN14 test", "0.098", "0.126", "0.276", "0.193"],
    ["OOV", "0.189", "0.240", "0.620", "0.500"],
    ["严格 OOV", "0.017", "0.076", "0.425", "0.150"],
]

CH6 = ("在此之上还完成了一组换编码器对照实验：把编码器替换为预训练阶段即融合字形与拼音的"
       "ChineseBERT，重写了兼容新版 transformers 的融合嵌入层，并验证了「纠正头须与字嵌入解绑」"
       "这一结论。受训练语料规模限制，该版本句级 F1 为 0.185，低于 BERT 版本，定位为对照实验分支；"
       "但其检测 F1 与 OOV 表现接近正式版，候选重排增益更大，说明音形先验在定位错字上仍有价值，"
       "值得在更大语料下继续验证。")


def fill_cell(cell, text: str, bold: bool) -> None:
    p = cell.paragraphs[0]
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    run = p.add_run(text)
    run.font.bold = bold


def build_table(doc: Document) -> Table:
    """复制表 5-3（4 行 5 列）的结构，扩为 5 行后填入表 5-4 数据。"""
    src = doc.tables[2]._tbl
    tbl = copy.deepcopy(src)
    trs = tbl.findall(qn("w:tr"))
    trs[-1].addnext(copy.deepcopy(trs[-1]))
    t = Table(tbl, doc._body)

    data = [HEAD] + ROWS
    for i, row in enumerate(data):
        cells = t.rows[i].cells
        for j, val in enumerate(row):
            fill_cell(cells[j], val, bold=(i == 0))
    return t


def mark_toc_dirty(doc: Document) -> None:
    for it in doc.element.body.iter(qn("w:instrText")):
        if "TOC" not in (it.text or ""):
            continue
        prev = it.getparent().getprevious()
        while prev is not None:
            fc = prev.find(".//" + qn("w:fldChar"))
            if fc is not None and fc.get(qn("w:fldCharType")) == "begin":
                fc.set(qn("w:dirty"), "true")
                return
            prev = prev.getprevious()


def main() -> int:
    doc = Document(DOC)

    # 定位：第 151 段（5.3 消融结论之后）之前插入新的 5.4
    # 第 6 章的锚点必须提前取，否则插入 5.4 后索引会错位
    anchor = doc.paragraphs[150]._p
    ch6_anchor = doc.paragraphs[154]._p

    cur = anchor
    for text, style in [(SEC_TITLE, "一级节标题"), (P1, "Normal"), (P2, "Normal"),
                        (CAPTION, "Normal")]:
        p = doc.add_paragraph(text, style=style)
        cur.addnext(p._p)
        cur = p._p

    tbl = build_table(doc)
    cur.addnext(tbl._tbl)
    cur = tbl._tbl

    p = doc.add_paragraph(P3, style="Normal")
    cur.addnext(p._p)

    # 第 6 章：原第 154 段（迭代记录）之后补一段换编码器实验
    p6 = doc.add_paragraph(CH6, style="Normal")
    ch6_anchor.addnext(p6._p)

    mark_toc_dirty(doc)
    doc.save(DOC)
    print("已写入", DOC)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
