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

改进点是把**拼音**（pypinyin）与**字形**（形近字组）两路特征拼进软掩码后的表示，
并用「候选字须与原字同音或形近」约束解码，压低过纠正率。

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

# 3) 训练（不需要权重的最快路径）
$PY scripts/02_train.py --encoder tiny --epochs 10 --run-name main

#    有 BERT 权重后的正式复现（本仓库 main.pt 就是这条命令的产物）
$PY scripts/02_train.py --encoder bert --synthetic --epochs 6 --batch-size 24 \
    --lr 5e-5 --head-lr-mult 20 --share-encoder --run-name main --patience 6

# 4) 阈值校准 / 评测 / 一键跑完 E1~E5 / 命令行纠错 / 网页 Demo
$PY scripts/06_calibrate.py --run-name main      # 校准检测阈值并写回 checkpoint
$PY scripts/03_evaluate.py --run-name main       # 生成正式结果表 + 失败案例
$PY scripts/04_experiments.py --preset quick     # E1~E5 消融
$PY scripts/correct.py "据说过年的时侯要放鞭炮"
$PY scripts/05_demo.py                 # Flask，浏览器打开 http://127.0.0.1:7860

# 5) 从第 6 轮继续训练（迭代用，结构自动沿用 main.pt）
$PY scripts/02_train.py --resume main --run-name main_v2 --encoder bert \
    --synthetic --epochs 10 --lr 2e-5 --head-lr-mult 10 --patience 8
```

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
│   ├── evaluator.py            批量推理与评测
│   ├── predictor.py            SpellCorrector 对外推理 API
│   └── download.py             大文件分段并发下载
├── scripts/                    可执行入口（00~06 + correct.py）
│   ├── 06_calibrate.py         对已有 checkpoint 重新校准阈值并重新评测
├── data/
│   ├── raw/                    SIGHAN 13/14/15 的 train/test（原始，勿改）
│   ├── processed/              统一 jsonl：train/dev/test14/test15/train_synth/oov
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
| 拼音资产 | 对语料全部汉字用 pypinyin 生成 390 个拼音类，落盘 `same_pinyin.json` |
| 字形资产 | 内置常用形近字组 + 从训练集 (wrong, correct) 对自动挖掘非同音易混对，571 字 |
| 混淆对 | 从训练集挖掘 3207 个真实错误对，`confusion_pairs.json` 带频次 |
| 合成增强 | `train_synth.jsonl`，可选 `--synthetic` 加入训练 |
| OOV 测试集 | `oov.jsonl`：排除训练中出现过的混淆对，只测「未见错误类型」的泛化能力 |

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

---

## 6. 结果（真实运行，非占位）

正式主模型 `main.pt`：bert-base-chinese + Soft-Masked 结构 + 合成增强，6 epoch，
检测阈值经校准为 0.70。完整数据与结论见 **`实验结果与结论.md`**。

| 测试集 | 句级 F1 | 检测 F1 | 纠正 F1 | 过纠正率 |
|---|---|---|---|---|
| SIGHAN15 test | **0.300** | 0.396 | 0.339 | 0.0024 |
| SIGHAN14 test | **0.199** | 0.329 | 0.272 | 0.0017 |
| OOV 未见混淆对 | **0.225** | 0.494 | 0.391 | 0.0022 |

阈值校准（`06_calibrate.py`，0.65 → 0.70）让句级 F1 从 0.266 升到 0.300、
过纠正率减半，但字符级 F1 因召回下降而走低——三项指标必须分开报，
详见 `outputs/results/main_calibration.md`。校准前会把"散步"误改成"三步"，
校准后已消除，真错（时侯→时候、朋唷→朋友）仍能正确纠正。

E1~E5 消融（`outputs/results/experiments_quick.md`）用 tiny 编码器做机制验证，
三条主结论：**软掩码显著优于硬掩码**（纠正 F1 0.312 vs 0.210）、
**拼音通道贡献最大**（0.312 → 0.389）、**检测门控把过纠正率压到约 1/13**。

产物清单：`main_eval.json` / `main_table.md`（正式结果 + 20 条失败案例）、
`main_calibration.json` / `.md`（阈值前后对比）、`experiments_quick.json` / `.md`（消融）、
`outputs/figures/e1_main.png`、`e2_e3_ablation.png`、`e5_error_types.png`。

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
3. **解码策略**：`models.decode_batch` 目前是 top-1；可加候选约束重排、top-k + N-gram 重打分、
   或把检测阈值做成按句自适应，直接降低过纠正率。
4. **加数据**：`--synthetic` 已能加入合成集；下一步可接 Wang271K、OCR/ASR 子集，
   只要转成统一 jsonl 格式丢进 `data/processed/` 即可。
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
