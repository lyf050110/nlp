"""修订报告：文本与表格数字、结构标题（Part A）。

只改副本 `report/中文拼写纠错_报告_修订版.docx`。
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from docx import Document

DOC = Path(__file__).resolve().parent.parent / "report" / "中文拼写纠错_报告_修订版.docx"


def set_text(p, text: str) -> None:
    """整段替换文字，保留首个 run 的字符格式。"""
    runs = p.runs
    if not runs:
        p.add_run(text)
        return
    runs[0].text = text
    for r in runs[1:]:
        r.text = ""


def replace(p, old: str, new: str) -> bool:
    """run 级优先，跨 run 时退化为整段替换。"""
    for r in p.runs:
        if old in r.text:
            r.text = r.text.replace(old, new)
            return True
    if old in p.text:
        set_text(p, p.text.replace(old, new))
        return True
    return False


SUMMARY = (
    "中文拼写纠错（Chinese Spelling Correction, CSC）是中文文本校对、搜索查询纠错与 OCR/ASR 后处理的基础环节，"
    "其典型错误是同音字、形近字造成的等长字符替换。本项目以 ACL 2020 提出的 Soft-Masked BERT 为复现对象，"
    "构建了一套“可运行、可复现、可评测、可迭代”的中文拼写纠错工程。系统采用检测—纠正两级结构：双向 GRU 检测网络"
    "给出每个字符位置的判错概率 p_i，软掩码按 e_i′ = p_i·e_[MASK] + (1−p_i)·e_i 对输入嵌入加权插值，"
    "再由 BERT 纠正网络逐位置预测正确字符，联合损失为 L = 0.5·L_detect + L_correct。在此之上引入拼音与形近字"
    "两路特征，并配合检测阈值门控抑制“见字就改”的过纠正。工程层面统一了样本格式（等长 jsonl，含错误位置标注），"
    "完成 SIGHAN 2013/2014/2015 语料清洗、划分、混淆集挖掘与合成增强，并分开报告句级、检测级、纠正级三项 F1 与"
    "过纠正率。主模型经两阶段训练（首轮 6 轮 + 续训 10 轮至收敛），在 SIGHAN15 测试集取得句级 F1 0.352、"
    "检测 F1 0.441、纠正 F1 0.393，过纠正率 0.0022；续训使三项 F1 平均提升 0.062。E1~E5 消融表明检测门控把"
    "过纠正率压至约 1/13、软掩码显著优于硬掩码（纠正 F1 0.312 对 0.210）、拼音通道贡献最大（0.312→0.389）。"
    "报告还给出阈值校准中的精确率—召回率权衡、错误类型归因与能力边界分析，并附续训前后的对照与阈值敏感性分析。"
)

ABSTRACT = (
    "Chinese Spelling Correction (CSC) addresses character-level substitution errors, most of which are caused by "
    "phonologically or graphically similar characters. This project reproduces Soft-Masked BERT (ACL 2020) as a "
    "complete, runnable and evaluable engineering pipeline. A BiGRU detection network estimates an error probability "
    "p_i for each position; a soft-masking module then interpolates the input embedding as "
    "e_i′ = p_i·e_[MASK] + (1−p_i)·e_i, and a BERT-based correction network predicts the target character position "
    "by position under the joint loss L = 0.5·L_detect + L_correct. Pinyin and shape-similarity features are further "
    "injected, and detection threshold gating is applied at inference to suppress over-correction. All samples are "
    "normalised into an equal-length jsonl format, and sentence-level, detection-level and correction-level F1 are "
    "reported separately together with the over-correction rate. After a two-stage schedule (6 epochs followed by 10 "
    "continued epochs), the model achieves sentence-level F1 0.352, detection F1 0.441 and correction F1 0.393 on "
    "SIGHAN15 with an over-correction rate of 0.0022; continued training improves the average of the three F1 scores "
    "by 0.062. Ablations E1–E5 confirm that the detection gate reduces over-correction to about 1/13, soft masking "
    "clearly outperforms hard masking (correction F1 0.312 vs 0.210), and the pinyin channel contributes the most "
    "(0.312→0.389). The report also discusses the precision–recall trade-off in threshold calibration, error-type "
    "attribution, the boundary of this character-level approach, and a before/after comparison of continued training."
)

SETTINGS = (
    "字表与 bert-base-chinese 的 vocab.txt 严格对齐，共 21128 个 token；特征资产由 pypinyin 生成 392 类拼音、"
    "573 组形近字组、3207 个带频次的真实混淆对。构建过程共剔除字表外字符样本 729 条（train 151 / dev 16 / "
    "test14 19 / test15 14 / synth 514 / oov 15），全部记入 manifest.json。主模型正式设置为 bert-base-chinese + "
    "合成增强：首轮训练 6 epoch（batch 24、BERT 学习率 5e-5、头部 20 倍学习率、检测/纠正共享编码器），"
    "再以 2e-5 学习率续训 10 轮至收敛，最优为第 9 轮；消融实验为控制变量统一使用 tiny 编码器（1 层 BiGRU、"
    "256 维）、10 epoch、不加合成数据，只用于验证机制差异，绝对数值不与主模型横向比较。"
)

MAIN_ANALYSIS = (
    "三个集合上精确率仍高于召回率（纠正 P 0.73~0.85，R 0.23~0.32）：模型偏保守，改出来的字基本可信，"
    "但漏掉部分错误，这与 0.80 的高检测阈值一致。阈值校准对照更能说明问题：首轮模型 test15 从 0.65 提到 0.70 后，"
    "句级 F1 由 0.266 升到 0.300、过纠正率由 0.0049 减半到 0.0024，而检测 F1 由 0.456 降到 0.396、"
    "纠正 F1 由 0.405 降到 0.339——这是一次典型的精确率—召回率权衡，三项指标分开报告的价值正在于此。"
    "续训后模型的最优阈值进一步抬到 0.80（干净位置 p_error 的 99.5% 分位数为 0.768）：dev 上 0.75 的句级 F1 "
    "略高（0.362 对 0.358），但过纠正率翻倍（0.0033 对 0.0016），仍取 0.80。校准后“时侯→时候”（p=0.837）、"
    "“朋唷→朋友”（p=0.838）仍能正确纠正，而“中国的首都是北京”“今天天气很好，我们一起去公园散步”等正确句子"
    "保持不变。错误类型归因（SIGHAN15 test）显示：形近错误 103 处纠正率 0.437、同音 446 处 0.285、"
    "其它（语义/搭配类）130 处仅 0.031，说明模型依靠音形相似性工作，对不使用音形线索的错误几乎无能为力，"
    "正好界定了“只做字级替换错误”的能力边界。"
)

ABLATION = (
    "由此得到四条结论：① 检测门控把过纠正率从 0.0631 压到 0.005 量级（约 1/13），规则基线一旦把常见字判错就会"
    "连锁误改，检测网络把改动限制在高置信位置；② 软掩码显著优于硬掩码（纠正 F1 0.312 对 0.210），硬掩码检测 F1 "
    "虽最高（0.487），但把可疑位置彻底换成 [MASK] 会丢掉原字的音形与语义信息，纠正网络失去“原字是什么”这一最"
    "关键线索，与论文设计动机吻合；③ 仅拼音把纠正 F1 从 0.312 提到 0.389，单项贡献最大，而双通道 0.376 未超过"
    "仅拼音，说明两路特征直接拼接会互相干扰，需要门控或注意力做自适应融合，这是一个诚实的负结果；④ OOV 集上 "
    "tiny 系列纠正 F1 几乎为 0（0.004~0.093），BERT + 合成增强主模型达 0.466，说明预训练与数据增强是未见错误"
    "泛化的关键，但 OOV 集与 B0 规则使用同一份混淆集，B0 的 0.629 属先验优势，不能用于跨方法排名。与论文指标的"
    "差距可定位为：真实标注仅 5.1k 句而未引入 Wang271K 等大规模合成语料、仅用 bert-base 且未做音形预训练、"
    "默认阈值偏精确；首轮 6 轮训练的欠拟合问题已通过续训解决（dev 综合分 0.046→0.283→0.353 并收敛），"
    "剩余差距主要来自数据规模与编码器。上述数字来自项目 outputs/results/ 下随工程提供的真实运行产物："
    "数据构建、BERT 首轮训练（6 轮）、续训（10 轮）、阈值校准、批量评测与命令行纠错均在本机 RTX 4060 上实跑。"
)

FUTURE = (
    "本项目的第一次迭代已经完成：用 --resume 从 main.pt 续训 10 轮至收敛（最优第 9 轮），三项 F1 平均提升 0.062，"
    "句级 F1 由 0.300 升到 0.352，检测阈值随之重校准为 0.80。后续工作按性价比排序：① 在 BERT 上跑正式版双通道，"
    "验证“双通道不如仅拼音”的负结果在更强编码器上是否依然成立；② 修正 OOV 评测口径，从 SIGHAN13/14 真实标注中"
    "抽取训练集未出现过的错误对，避免与混淆集同源；③ 解码阶段加入“候选字须与原字同音或形近”约束，或用 top-k + "
    "N-gram 重打分，在保住低过纠正率的同时提升召回；④ 接入 Wang271K 等大规模合成语料，只需转成统一 jsonl 放入 "
    "data/processed/ 即可复用现有管线；⑤ 把音形特征从拼接升级为 PLOME 式预训练目标，或更换 MacBERT / "
    "ChineseBERT 编码器；⑥ 固定 3~5 个随机种子报告均值±方差，并为清洗、指标、解码三个纯函数补充单元测试。"
    "上述迭代路径均已在工程中预留开关与接口，不需要重构代码。"
)

APPENDIX = (
    "环境：Windows 11 / Python 3.12.12（虚拟环境 D:\\grade_3\\.venv）、torch 2.7.1+cu118（CUDA 可用，"
    "NVIDIA GeForce RTX 4060 Laptop）、transformers、pypinyin、numpy、matplotlib、flask。"
    "工程根目录：D:\\grade_3\\nlp\\final_work；代码托管于 https://github.com/lyf050110/nlp。"
    "复现命令均在工程根目录执行：\n"
    "python scripts/00_setup.py                 # 下载 bert-base-chinese 权重与字表\n"
    "python scripts/01_build_data.py            # 清洗语料、构建混淆集与全部数据划分\n"
    "python scripts/02_train.py --encoder bert --synthetic --epochs 6 --batch-size 24 --lr 5e-5 "
    "--head-lr-mult 20 --share-encoder --run-name main\n"
    "python scripts/02_train.py --resume main --run-name main_v2 --encoder bert --synthetic --epochs 10 "
    "--lr 2e-5 --batch-size 24 --head-lr-mult 20 --patience 5\n"
    "python scripts/06_calibrate.py --run-name main_v2   # 校准检测阈值\n"
    "python scripts/03_evaluate.py --run-name main_v2    # 正式评测与失败案例\n"
    "python scripts/07_compare.py --a main --b main_v2   # 续训前后对照\n"
    "python scripts/04_experiments.py --preset quick     # E1~E5 消融\n"
    "python scripts/correct.py \"据说过年的时侯要放鞭炮\"\n"
    "python scripts/05_demo.py                           # Flask Demo：127.0.0.1:7860"
)

REF10 = ("本项目复现工程与实验产物（README、实验结果与结论.md、评测 JSON、消融表格与 E1/E2/E3/E5 图表）："
         "https://github.com/lyf050110/nlp。")


def main() -> int:
    d = Document(DOC)
    paras = d.paragraphs

    # ---- 整段替换 ----
    whole = {
        24: SUMMARY,
        30: ABSTRACT,
        133: SETTINGS,
        137: MAIN_ANALYSIS,
        141: ABLATION,
        148: FUTURE,
        183: REF10,
        187: APPENDIX,
    }
    for idx, text in whole.items():
        old_len = len(paras[idx].text)
        set_text(paras[idx], text)
        print(f"[段落 {idx}] {old_len} -> {len(text)} 字")

    # ---- 局部替换 ----
    edits = [
        (136, "校准为 0.70 后的正式结果如下。", "校准为 0.80 后的正式结果如下。"),
    ]
    for idx, old, new in edits:
        ok = replace(paras[idx], old, new)
        print(f"[段落 {idx}] 替换 {'成功' if ok else '未命中'}：{old[:24]}")

    # ---- 表格数字 ----
    t1, t2 = d.tables[1], d.tables[2]
    for row in t1.rows:
        for cell in row.cells:
            if cell.text.strip() == "2790":
                set_text(cell.paragraphs[0], "7486")
                print("[表 1] train_synth 2790 -> 7486")
    new_main = {
        "SIGHAN15 test": ["0.352", "0.441", "0.393", "0.0022"],
        "SIGHAN14 test": ["0.262", "0.412", "0.350", "0.0021"],
        "OOV 未见混淆对": ["0.259", "0.566", "0.466", "0.0025"],
    }
    for row in t2.rows[1:]:
        key = row.cells[0].text.strip()
        if key in new_main:
            for j, v in enumerate(new_main[key], start=1):
                set_text(row.cells[j].paragraphs[0], v)
            print(f"[表 2] {key} -> {' | '.join(new_main[key])}")

    d.save(DOC)
    print("saved", DOC)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
