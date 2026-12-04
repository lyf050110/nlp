# 中文拼写纠错期末项目（Soft-Masked BERT 复现 + 拼音/字形增强）

第 5 组 · 自然语言处理期末项目。目标是**可运行、可复现、可评测、可迭代**的完整工程，
不是一次性 notebook。所有实验都有统一指标口径，所有数据/特征/模型/结果都落盘可追溯。

---

## 1. 这个项目做什么

输入一句可能含错别字的中文，输出**错字位置**与**正确字**：

```
据说过年的时侯要放鞭炮。  ->  据说过年的时侯要放鞭炮。
                  ^ 侯 -> 候
```

只做**字级替换错误**（等长），不处理语法/语序错误、不做篇章级、不做 OCR 图像端到端。

核心复现对象是 ACL 2020 的 **Soft-Masked BERT**：检测网络给出每个位置的判错概率 `p_i`，
用它对 `[MASK]` 向量做加权插值得到软掩码表示，再送进纠正网络逐位置预测正确字：

```
e_i' = p_i · e_[MASK] + (1 - p_i) · e_i
L    = 0.5 · L_detect + L_correct
```

改进点是把**拼音**（pypinyin）与**字形**（形近字组）两路特征拼进软掩码后的表示；
推理时只在检测网络判错概率超过阈值的位置应用改动（检测门控），以此压低过纠正率。
进一步实现了**候选重排**：在检测判错位置取纠正网络 top-k，用「音形先验 + 字级 bigram
语言模型」重打分，把「正确字在 top-k 却没被 argmax 选中」的情况救回来（见第 8 节）。

---

## 2. 快速开始

> ⚠️ **GitHub 仓库不包含模型权重和训练好的 checkpoint**（单文件超过 100MB 上限）。
> clone 后先跑 `00_setup.py` 下载 `bert-base-chinese` 权重、再跑 `02_train.py` 训练；
> 只想看结果的话，`outputs/results/` 的 JSON/Markdown 与 `outputs/figures/` 图表已随仓库提供，
> 用 `--encoder tiny` 也可以在完全没有权重的情况下跑通工程闭环。

环境：`D:/grade_3/.venv`（Python 3.12 + torch 2.7.1+cu118，RTX 4060 可用）。
以下命令都在 `D:/grade_3/nlp/final_work` 下执行。

```bash
PY="D:/grade_3/.venv/Scripts/python.exe"

# 0) 装依赖（已装可跳过）
uv pip install --python "$PY" --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
    transformers pypinyin gradio

# 1) 准备资产：SIGHAN 语料、BERT 字表、bert-base-chinese 权重
#    权重约 400MB，8 段并发下载；下载失败也不影响后续，可先用 tiny 编码器
$PY scripts/00_setup.py

# 2) 清洗语料、构建混淆集与字表、生成全部数据划分
$PY scripts/01_build_data.py

# 2b) 可选：解析 Wang271K 大规模合成语料（需先下载 train.sgml 到 data/raw/）
$PY scripts/01b_build_wang.py

# 2c) 严格 OOV 测试集：错误对排除 train / train_synth / wang271k 全部训练来源
$PY scripts/01c_build_strict_oov.py

# 3) 训练（不需要权重的最快路径）
$PY scripts/02_train.py --encoder tiny --epochs 10 --run-name tiny_main

#    有 BERT 权重后的首轮训练（main.pt 就是这条命令的产物，6 轮）
$PY scripts/02_train.py --encoder bert --synthetic --epochs 6 --batch-size 24 \
    --lr 5e-5 --head-lr-mult 20 --share-encoder --run-name main --patience 6

# 4) 历史正式版 main_v2.pt：从 main.pt 再训 10 轮
$PY scripts/02_train.py --resume main --run-name main_v2 --encoder bert \
    --synthetic --epochs 10 --lr 2e-5 --batch-size 24 --head-lr-mult 20 --patience 5

# 4b) 历史版 main_v3c.pt：Wang271K 续训链的最后一步
#     完整链：main_v3(1轮) → main_v3b(续训2轮，实际保存第1轮) → main_v3c(补跑第2轮)
$PY scripts/02_train.py --resume main_v3b --run-name main_v3c --synthetic --wang \
    --epochs 1 --batch-size 24 --lr 2e-5 --head-lr-mult 20 --share-encoder --patience 2

# 4c) ★ 当前正式版：拼音通道扩展 + 温和微调（两阶段）
$PY scripts/02d_train_pinyin_ft.py --run-name main_v4_py_v2 --epochs 3 \
    --batch-size 24 --lr 5e-6 --head-lr-mult 1 --patience 2 --no-wang
$PY scripts/02_train.py --resume main_v4_py_v2 --run-name main_v4_py_v3 \
    --synthetic --epochs 2 --batch-size 24 --lr 5e-6 --head-lr-mult 1 --patience 2

# 4d) ★ 最新正式版：ChineseBERT 编码器 + 拼音通道 + 候选重排
#     下载权重与字形/拼音配置（约 1GB，用 hf-mirror；npy 可选，失败会跳过）
$PY scripts/00b_setup_chinesebert.py
# 分 4 阶段续训（独立输出头），从 bert 版继承检测头：
#   v1: 从 main_v4_py_v3 起 3 轮；v2: 续 5 轮；v3: 独立头续 4 轮；v4: 续 4 轮（最终版）
$PY scripts/12_train_chinesebert.py --run-name main_cb_v1 --epochs 3 \
    --batch-size 16 --lr 5e-6 --head-lr-mult 5 --no-wang
$PY scripts/12_train_chinesebert.py --run-name main_cb_v2 --src main_cb_v1 --epochs 5 \
    --batch-size 16 --lr 5e-6 --head-lr-mult 3 --no-wang
$PY scripts/12_train_chinesebert.py --run-name main_cb_v3 --src main_cb_v2 \
    --fresh-output-head --epochs 4 --batch-size 16 --lr 6e-6 --head-lr-mult 5 --no-wang
$PY scripts/12_train_chinesebert.py --run-name main_cb_v4 --src main_cb_v3 --epochs 4 \
    --batch-size 16 --lr 5e-6 --head-lr-mult 4 --no-wang
$PY scripts/10_tune_rerank.py main_cb_v4          # dev 上为该模型搜重排超参
$PY scripts/13_eval_chinesebert.py main_cb_v4     # 重排开关 × 各测试集

# 5) 评测 / 对照 / 消融 / 命令行纠错 / 网页 Demo
$PY scripts/03_evaluate.py --run-name main_v3c    # 历史版结果 + 失败案例
$PY scripts/08_eval_strict_oov.py                 # 旧 OOV vs 严格 OOV 对比
$PY scripts/07_compare.py --a main --b main_v3c   # 首轮 → 历史版逐指标对照
$PY scripts/04_experiments.py --preset quick      # E1~E5 消融
$PY scripts/correct.py "据说过年的时侯要放鞭炮"   # 默认加载 main_v4_py_v3.pt + 重排
$PY scripts/correct.py "据说过年的时侯要放鞭炮" --run-name main_cb_v4   # ChineseBERT 对照版
$PY scripts/05_demo.py                 # Flask，浏览器打开 http://127.0.0.1:7860

# 6) 候选重排（top-k 音形 + bigram 重打分，dev 调参 → 交叉评测）
$PY scripts/09_probe_topk.py                        # 诊断：正确字是否落在 top-k
$PY scripts/10_tune_rerank.py main_v3c               # dev 上搜 w_lm/w_form/margin
$PY scripts/10_tune_rerank.py main_v4_py_v3          # 拼音模型有自己的最优超参
$PY scripts/11_eval_rerank.py                        # 基础/重排/拼音/拼音+重排 交叉对比
$PY scripts/correct.py "据说过年的时侯要放鞭炮"       # 默认已启用重排
$PY scripts/correct.py --no-rerank "..."             # 关闭重排（命令行默认开）
```

结构扩展脚本说明：`02c_train_pinyin.py` 是**冻结检测头**的失败尝试（保留作对照）；
成功的是 `02d_train_pinyin_ft.py`（温和整体微调），两者的差异和原因见
`实验结果与结论.md` 第 2.6 节。

Demo 默认用 **Flask + `web/index.html`**（本地可直接访问，无外网依赖）；
`--backend gradio` 是可选后端，部分离线环境下 Gradio 6.x 启动会卡住，此时用默认后端即可。

**最小可验证路径**（完全离线、约 1 分钟）：
`01_build_data.py` → `02_train.py --encoder tiny --epochs 2 --max-train 400 --run-name smoke`。
如果原始语料缺失，`01_build_data.py` 会自动用内置句子合成训练数据，不会中断。

---

## 3. 目录结构

```
final_work/
├── 实验结果与结论.md            ★ 可直接贴进期末报告的实验章节（真实数字 + 结论）
├── spellcheck/                 核心 Python 包（与脚本解耦，可单独 import）
│   ├── config.py               全部路径与超参（DataConfig / ModelConfig / TrainConfig）
│   ├── utils.py                种子、日志、JSON、PRF
│   ├── features.py             字表、拼音表、形近表、混淆对挖掘
│   ├── data.py                 清洗 / 统一格式 / 合成语料 / Dataset / collate
│   ├── models.py               编码器、SoftMaskedSpell、DirectTagger、损失、解码
│   ├── baselines.py            B0 规则+bigram、B1 MLM top-1
│   ├── metrics.py              三项 F1、过纠正率、错误类型归因、Markdown 表
│   ├── trainer.py              训练循环、最优 checkpoint、早停、续训起点保护
│   ├── tune.py                 阈值搜索（干净位置分位数 + dev F1 双约束）
│   ├── rerank.py               ★ 候选重排：NgramLM + top-k 音形/bigram 重打分
│   ├── evaluator.py            批量推理与评测（支持 reranker）
│   ├── predictor.py            SpellCorrector 对外推理 API（use_rerank 开关）
│   └── download.py             大文件分段并发下载
├── scripts/                    可执行入口（00~11 + correct.py + make_fig1.py）
│   ├── 01b_build_wang.py       解析 Wang271K，转成统一 jsonl
│   ├── 01c_build_strict_oov.py 构建严格 OOV（排除所有训练来源的错误对）
│   ├── 02c_train_pinyin.py     拼音通道失败尝试（冻结检测头，保留作对照）
│   ├── 02d_train_pinyin_ft.py  ★ 拼音通道成功版：温和整体微调（继承权重+新增拼音层）
│   ├── 06_calibrate.py         对已有 checkpoint 重新校准阈值并重新评测
│   ├── 07_compare.py           两个 run 的逐指标对照（如 main → main_v3c）
│   ├── 08_eval_strict_oov.py   旧 OOV 与严格 OOV 的并排对比
│   ├── 09_probe_topk.py        ★ 诊断：正确字是否落在纠正网络 top-k
│   ├── 10_tune_rerank.py       ★ dev 上搜索重排超参 w_lm/w_form/margin
│   ├── 11_eval_rerank.py       ★ 基础/重排/拼音/拼音+重排 交叉评测
│   └── make_fig1.py            生成报告用的五层结构图（fig1_architecture.png）
├── data/
│   ├── raw/                    SIGHAN 13/14/15 的 train/test（原始，勿改）
│   ├── processed/              统一 jsonl：train/dev/test14/test15/train_synth/oov/oov_strict/wang271k
│   │   ├── char_vocab.json     字表（与 BERT vocab 严格对齐，21128）
│   │   └── manifest.json       数据统计，写报告时直接引用
│   └── confusion/              pinyin_vocab / shape_vocab / same_pinyin / same_shape
│                               / confusion_pairs（可直接替换成更大的外部混淆集）
├── models/bert-base-chinese/   预训练权重（vocab.txt 必须有，权重可选）
├── outputs/
│   ├── checkpoints/            *.pt + *_history.json
│   ├── results/                评测 JSON、实验 Markdown 表、失败案例
│   └── figures/                E1/E2/E3/E5 图表
└── web/index.html              Demo 前端（HTML/CSS/JS，可直接改样式，不动 Python）
```

**统一样本格式**（所有模块只认这一种，换数据集不用改模型代码）：

```json
{"id": "s15_test_0001",
 "src": "下个星期，我跟我朋唷打算去法国玩儿。",
 "tgt": "下个星期，我跟我朋友打算去法国玩儿。",
 "errors": [{"pos": 9, "wrong": "唷", "correct": "友"}]}
```

`src` 与 `tgt` 等长，`pos` 为 0-based 字符下标。含 BERT 词表外字符（繁体/异体字、全角字母）的样本
在 `01_build_data.py` 中被剔除，剔除数量记录在 `data/processed/manifest.json`。

---

## 4. 数据与资产

| 项 | 内容 |
|---|---|
| 语料 | SIGHAN 2013/2014/2015 train + test，经 hf-mirror 获取（不依赖 GitHub） |
| 划分 | train 约 5.1k / dev 约 0.57k / test14 约 0.59k / test15 约 0.63k |
| 无错句 | 按 20% 抽样保留为负例，防止模型「见字就改」 |
| 拼音资产 | 对语料全部汉字用 pypinyin 生成 392 个拼音类，落盘 `same_pinyin.json` |
| 字形资产 | 内置常用形近字组 + 从训练集 (wrong, correct) 对自动挖掘非同音易混对，573 组 |
| 混淆对 | 从训练集挖掘 3207 个真实错误对，`confusion_pairs.json` 带频次 |
| 合成增强 | `train_synth.jsonl` 7486 条，可选 `--synthetic` 加入训练 |
| 大规模语料 | `wang271k.jsonl` 260,982 条（Wang271K 经字表过滤与位置校验），可选 `--wang` 加入训练 |
| OOV 测试集 | `oov.jsonl`：仅排除 `train.jsonl` 的错误对（历史口径） |
| 严格 OOV | `oov_strict.jsonl`：300 句、251 个错误对，同时排除 train / train_synth / wang271k，三者重叠为 0 |

> 数据完全自洽：即使 `data/raw/` 为空，也会用内置句子合成，保证工程永远能跑通。

---

## 5. 模型与实验

| 编号 | 方法 | 说明 |
|---|---|---|
| B0 | 混淆集 + 字级 bigram LM | 纯规则，零依赖，随时可跑 |
| B1 | MLM 逐字掩码 top-1 | 无检测门控，用来展示「过纠正」；需 BERT 权重 |
| B2 | DirectTagger | BERT/GRU 直接序列标注，无检测分支、无软掩码 |
| 主模型 | SoftMaskedSpell | 检测网络 + 软掩码 + 纠正网络 |
| 增强 | + 拼音 / 字形双通道 | 拼接后线性投影回 H，可分别消融 |
| 最新主模型 | **ChineseBERT 编码器 + 拼音通道 + 重排** | word/pinyin/glyph 三路融合预训练编码器（ACL2021），词表 23236 |

**评测口径（三项必须分开报）**：句级 F1（整句全对）、检测级 F1（逐位置判错）、
纠正级 F1（错误位置改对），外加**过纠正率**（正确位置被改动的比例）与错误类型归因。
实现见 `metrics.py`，与 SIGHAN 惯例一致：句级只对含错句统计。

**E1~E5 与开题报告的对应**：

| 实验 | 内容 | 产物 |
|---|---|---|
| E1 | B0/B1/B2/主模型/增强版 主表对比 | `outputs/figures/e1_main.png` |
| E2 | 去掉拼音 / 去掉字形 的消融 | `outputs/figures/e2_e3_ablation.png` |
| E3 | 软掩码换成硬掩码 | 同上 |
| E4 | 在 OOV 未见混淆对上评测 | `experiments_*.md` 第二张表 |
| E5 | 同音/形近/其它错误的检出率与纠正率 | `outputs/figures/e5_error_types.png` |

`04_experiments.py` 一键生成 `outputs/results/experiments_quick.md`（可直接贴进报告）与
`experiments_quick.json`（含每个实验的完整指标）。

**两个对收敛至关重要的实现细节**（写报告时值得强调）：
1. 输出层与输入 embedding **绑定**（与 BERT 的 MLM head 一致），否则 21128 维随机分类头很难收敛；
2. 检测 BCE 与纠正 CE 都做了**类别不平衡加权**（错误位置占比不足 5%），否则网络会退化成「全部不判错」。

**ChineseBERT 编码器适配要点**（`spellcheck/chinese_bert.py`）：官方 `GlyceBertModel` 依赖
transformers 4.x 的 `modeling_bert` 路径，5.x 已迁移，因此手写兼容层 =
新版 `BertEncoder` + 自写融合 embedding（word + 拼音卷积 + 字形 npy 查表，
`map_fc` 投影回 H）。关键差异：① 词表 23236（bert-base 21128 的超集，数据无需重建）；
② 每字 8 个拼音字母 id（`cb_pinyin_ids`，pypinyin TONE3）；③ 5.x 的 attention mask
须手动转成 `[B,1,1,L]` 加法形式；④ glyph 权重已在 bin 内，字体 npy 仅初始化备用；
⑤ **输出头不绑定 word embedding**（`tie_output_emb=False`）——ChineseBERT 的 word embedding
只是三路输入之一，与其 fusion 隐状态空间不对齐，绑定会让纠正头收敛极慢，改用独立输出头
（从 embedding 初始化但独立更新）。该编码器与本项目的外挂拼音通道（`py_emb`）、候选重排三者可同时启用。

---

## 6. 结果（真实运行，非占位）

当前正式主模型 **`main_v4_py_v3.pt` + 候选重排**：bert-base-chinese + Soft-Masked 结构，
在 `main_v3c` 基础上扩展**拼音通道**（`py_emb` + `fuse`）并温和微调得到，
检测阈值 **0.80**，解码默认启用 top-8 音形 + bigram 候选重排。
完整数据与结论见 **`实验结果与结论.md`**（第 2.5/2.6 节）。

| 测试集 | 句级 F1 | 检测 F1 | 纠正 F1 | 过纠正率 |
|---|---|---|---|---|
| SIGHAN15 test | **0.553** | 0.708 | 0.679 | 0.0028 |
| SIGHAN14 test | **0.422** | 0.579 | 0.561 | 0.0029 |
| OOV（历史口径） | **0.293** | 0.617 | 0.548 | 0.0031 |
| 严格 OOV | **0.101** | 0.514 | 0.180 | 0.0026 |

注：SIGHAN15 单看拼音模型（不重排）为 0.559，略高于默认重排的 0.553；
其余三项重排均正向。完整四组交叉对比见 `outputs/results/rerank_compare.md`。

**相对历史正式版 `main_v3c.pt` 的提升**（句级 F1）：
SIGHAN15 0.485 → **0.553**、SIGHAN14 0.371 → **0.422**、
OOV 0.150 → **0.293**、严格 OOV 0.010 → **0.101**。
拼音通道让检测 F1 在 SIGHAN15 从 0.606 升到 0.708，候选重排进一步提解码精度，
两者正交互补。

**对照实验分支：ChineseBERT 编码器 `main_cb_v4.pt` + 重排**（阈值 0.80，
`tie_output_emb=False`，重排 `w_lm=1.0, w_form=0.8, margin=0.5`）。该分支需用
`--run-name main_cb_v4` 显式调用，**不作为默认模型**：

| 测试集 | 句级 F1（重排后） | 检测 F1 | 纠正 F1（重排后） | 过纠正率 |
|---|---|---|---|---|
| SIGHAN15 test | **0.185** | 0.366 | 0.264 | 0.0060 |
| SIGHAN14 test | **0.126** | 0.276 | 0.193 | 0.0044 |
| OOV | **0.240** | 0.620 | 0.500 | 0.0047 |
| 严格 OOV | **0.076** | 0.425 | 0.150 | 0.0056 |

换编码器后句级 F1 明显低于标准 BERT 版（0.185 对 0.553），主要受训练语料规模限制
（1.26 万条，未用 Wang271K）。有价值的部分是两条：**输出头必须与字嵌入解绑**（绑定头
训 8 轮仅 0.092，独立头 4 轮即 0.127），以及**重排在标准测试集上增益更大**
（SIGHAN15 0.155→0.185，而正式版因超参为 OOV 优化而微降 0.006）。OOV 检测 F1 0.620
与正式版的 0.617 基本持平，严格 OOV 则不如正式版。完整结论见
`实验结果与结论.md` 第 2.7 节、`outputs/results/chinesebert_eval.md`。

**编码器与解码的进一步验证**（三路尝试均未超过正式版，详见 `实验结果与结论.md` 2.8）：

| 尝试 | 条件 | SIGHAN15 句级 | 结论 |
|---|---|---|---|
| 换 ELECTRA 编码器 | 10 轮、1.26 万条，同 BERT 条件 | 0.1667（BERT 0.3548） | 判别式预训练缺少字符级监督 |
| 解码参数联合搜索 | 450 组（阈值 × w_lm × w_form × margin） | dev 0.4286 → 0.4147 | 降阈值提召回，句级反降 |
| 四模型集成 | 主模型 + 3 个随机种子 | 0.5333 | token 级提升、句级下降 |

三条路线失败的原因相同：句级 F1 要求整句全对，**任何一处多改都会让整句作废**。集成把检测
F1 从 0.7082 提到 0.7277、纠正从 0.6853 提到 0.7082，但句级反而掉 0.026。因此 0.553 是
「BERT + 当前语料规模」下这套框架的上限，继续提升需要换任务范式或更大规模真实语料。

```bash
$PY scripts/00c_setup_electra.py                  # 可选：ELECTRA 对照实验
$PY scripts/02_train.py --encoder electra --independent-head --share-encoder \
    --synthetic --epochs 10 --batch-size 24 --lr 2e-5 --head-lr-mult 10 --run-name electra_v1
$PY scripts/14_tune_decode.py                     # 阈值 × 重排超参联合搜索（不训练）
$PY scripts/15_eval_ensemble.py --runs main_v4_py_v3,ens_s101,ens_s202,ens_s303
```

**必须说明的口径问题**：历史 `oov.jsonl` 只排除了 `train.jsonl` 的错误对，
其中 71.4% 的错误对其实出现在 `train_synth.jsonl`、32.6% 出现在 `wang271k.jsonl`，
并不是严格的「未见错误对」。新建的 `oov_strict.jsonl` 把三个训练来源全部排除；
早期两版在该集都接近失效（`main_v2` 0.066、`main_v3c` 0.010），
当前正式版通过拼音+重排提升到 0.101。详见 `outputs/results/strict_oov_compare.md`
与 `rerank_compare.md`。

历史正式版 `main_v2.pt`（阈值 0.80，由 `main.pt` 续训 10 轮得到）的结果：

| 测试集 | 句级 F1 | 检测 F1 | 纠正 F1 | 过纠正率 |
|---|---|---|---|---|
| SIGHAN15 test | 0.352 | 0.441 | 0.393 | 0.0022 |
| SIGHAN14 test | 0.262 | 0.412 | 0.350 | 0.0021 |
| OOV（历史口径） | 0.259 | 0.566 | 0.466 | 0.0025 |

首轮 `main.pt` → `main_v2.pt` 的逐指标差异见 `outputs/results/compare_main_v2.md`，
三项 F1 平均 +0.062。首轮 6 轮 dev 单调上升（欠拟合），续训 10 轮后 dev 升至 0.353 并震荡收敛。
阈值校准用 dev 中真实正确字符位置的 `p_error` 99.5% 分位数作下限，0.80 的过纠正率仅 0.0016；
dev 最优的 0.75 虽句级略高（0.3623 vs 0.3584）但过纠正率翻倍，故取 0.80。

E1~E5 消融（`outputs/results/experiments_quick.md`）用 tiny 编码器做机制验证，
三条主结论：**软掩码显著优于硬掩码**（纠正 F1 0.312 vs 0.210）、
**拼音通道贡献最大**（0.312 → 0.389）、**检测门控把过纠正率压到约 1/13**。
消融用 tiny 编码器跑，是为了在控制变量的前提下把 7 组实验压到几分钟内，
绝对数值不与 BERT 主模型横向比较。

产物清单：`rerank_compare.json` / `.md`（**当前正式版**四组交叉对比）、
`main_v4_py_v3_train_report.json`（当前正式版训练报告）、
`rerank_config.json` / `rerank_config_main_v4_py_v3.json`（各模型重排超参 dev 搜索）、
`main_v3c_train_report.json`（历史正式版）、`main_v2_eval.json` / `main_v2_table.md`（更早版本 + 失败案例）、
`strict_oov_compare.json` / `.md`（新旧 OOV 口径对比）、`compare_main_v2.md`（首轮→历史版对照）、
`main_v2_threshold_scan.md`（阈值敏感性）、`experiments_quick.json` / `.md`（消融）、
`outputs/figures/e1_main.png`、`e2_e3_ablation.png`、`e5_error_types.png`、
`fig1_architecture.png`（报告图 1-1）。

快速路径 `tiny` 的作用只是**验证工程闭环**，不是刷指标；正式数字见上表。

---

## 7. 后续迭代路线（按性价比排序）

**已经具备、可直接使用迭代工具**（不需要改代码）：

- `--resume <run-name>`：从任意 checkpoint 续训，结构自动沿用，起点权重先落盘，
  变差不会覆盖好模型；见 `实验结果与结论.md` 第 5 节的完整命令。
- `06_calibrate.py`：模型换了/继续训练后，重新校准检测阈值并重评测。
- `--synthetic`、`--use-pinyin`、`--use-shape`、`--hard-mask`、`--model-kind`：
  所有消融开关都在命令行，不用动 Python。
- 换数据集只需产出统一 jsonl 放进 `data/processed/`，再跑 `01_build_data.py`。

1. **换更强编码器**：`ModelConfig.encoder` 加一个分支即可接 macbert / roberta-wwm-ext / ChineseBERT；
   `build_encoder()` 是唯一入口，模型其余部分不用动。
2. **换更大混淆集**：直接覆盖 `data/confusion/same_pinyin.json` 与 `same_shape.json`，
   `FeatureEncoder` 会自动按新表建 embedding；外部词表（如 Wang271K 的混淆集）可无缝接入。
3. **解码策略**：**候选重排已实现**（`spellcheck/rerank.py`，`correct.py --rerank`），
   在 top-k 上用音形先验 + bigram LM 重打分；进一步可把检测阈值做成按句自适应。
4. **真正提升未见错误泛化**：Wang271K 已接入并显著提升标准测试集；
   **拼音通道 + 候选重排**进一步把旧 OOV 句级 F1 从 0.15 提到 0.26、
   严格 OOV 从 0.01 提到 0.07（见 `实验结果与结论.md` 第 2.6 节），
   但严格 OOV 绝对值仍偏低——正确字往往不在 top-k 里（见 `09_probe_topk.py`）。
   下一步可换 ChineseBERT 等音形预训练编码器，或接入 OCR/ASR 真实错字子集，
   统一转成 jsonl 放进 `data/processed/`。
5. **预训练知识注入**：把拼音/字形特征从「拼接」升级为 PLOME 式的 MLM 预训练目标，
   或换成 SCOPE 的细粒度语音/视觉特征。
6. **工程化**：`SpellCorrector` 已是独立 API，`05_demo.py` 用 Flask 暴露 `/api/correct`；
   可换 FastAPI、加缓存与批量异步，或直接改 `web/index.html` 定制界面。
7. **可靠性**：补单元测试（清洗、指标、解码三个纯函数最容易测）、
   固定多随机种子跑均值±方差（SIGHAN 数据小，方差不可忽略）。
8. **报告向**：`03_evaluate.py` 已导出失败案例，可按「同音 / 形近 / 漏检 / 过纠正」四类做定性分析。

---

## 8. 常见问题

- **没有 BERT 权重 / 下载慢**：`--encoder tiny` 全流程可跑；`00_setup.py` 用 8 段并发下载，
  失败会自动切换镜像源；`vocab.txt` 会单独先下载，保证字表始终与 BERT 对齐。
- **显存不足**：加 `--share-encoder`（检测/纠正共用编码器）、减小 `--batch-size`、
  或 `--fp16`；`--encoder tiny` 在 CPU 上也能跑。
- **换数据集后字表不匹配**：必须重新运行 `01_build_data.py`，再重新训练；
  已有 checkpoint 的 `vocab_itos` 会与数据不一致。
- **指标全是 0**：检查 `det_pos_weight`（默认 8）与 `--lambda-det`，以及是否误用了
  `--model-kind tagger` 却按 `apply_det=True` 解码。
- **正确的句子被误改**：默认阈值写在 checkpoint 的 `model_cfg.det_threshold` 里。
  先跑 `06_calibrate.py --run-name <name> --dry-run` 看校准建议；临时加
  `--threshold 0.75` 可直接更保守。校准只动阈值，不重新训练。
- **中文字体**：脚本画图用 `Microsoft YaHei`，Linux 上可在 `04_experiments.py` 顶部换成 `SimHei` / `Noto Sans CJK SC`。
