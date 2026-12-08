# nlp-defense - Design Spec

## I. Project Information

| Item | Value |
| ---- | ----- |
| **Project Name** | 中文拼写纠错项目答辩（nlp-defense） |
| **Canvas Format** | PPT 16:9 (1280×720) |
| **Page Count** | 11 |
| **Design Style** | glassmorphism（玻璃拟态）× pyramid（结论先行） |
| **Target Audience** | 课程答辩评委（NLP 任课教师与同学）：熟悉自然语言处理，但不了解本课题细节 |
| **Use Case** | 8-10 分钟课程项目答辩汇报 + 现场提问 |
| **Created Date** | 2026-12-08 |

---

## II. Canvas Specification

| Property | Value |
| -------- | ----- |
| **Format** | PPT 16:9 |
| **Dimensions** | 1280×720 |
| **viewBox** | `0 0 1280 720` |
| **Margins** | 左右 64px，上下 56px |
| **Content Area** | 1152×608（x 64–1216，y 56–664） |

---

## III. Visual Theme

### Theme Style

- **Mode**: pyramid — 每页标题即结论，数据必带对比
- **Visual style**: glassmorphism — 半透明磨砂面板、柔和边缘、浅色场上的浮层层次
- **Theme**: Light theme
- **Tone**: 克制、专业、数据优先；玻璃层次用于分组而非炫技

### Color Scheme

| Role | HEX | Purpose |
| ---- | --- | ------- |
| **Background** | `#FFFFFF` | 页面底色 |
| **Secondary bg** | `#F4F6F9` | 卡片/分区底 |
| **Primary** | `#1E4FA8` | 标题、结构线、主图标 |
| **Accent** | `#C8963E` | 关键数字、结论强调 |
| **Secondary accent** | `#4A7BB5` | 次级强调、渐变过渡 |
| **Body text** | `#1A2230` | 正文 |
| **Secondary text** | `#4A5568` | 说明、注释 |
| **Tertiary text** | `#7B8794` | 页脚、页码、来源 |
| **Border/divider** | `#D6DCE5` | 卡片描边、分隔线 |
| **Success** | `#2E7D32` | 提升/正确标记 |
| **Warning** | `#C62828` | 下降/失败标记 |
| **Scrim** | `#0F2544` | 封面文字压图遮罩 |
| **Glass fill** | `#FFFFFF` @ 0.62–0.78 | 玻璃面板填充（用 fill-opacity） |

### AI Image Strategy

- **Image Rendering**: glassmorphism
- **Image Palette**: cool-corporate

### Gradient Scheme

```xml
<linearGradient id="titleGradient" x1="0%" y1="0%" x2="100%" y2="100%">
  <stop offset="0%" stop-color="#1E4FA8"/>
  <stop offset="100%" stop-color="#4A7BB5"/>
</linearGradient>

<radialGradient id="bgDecor" cx="82%" cy="14%" r="52%">
  <stop offset="0%" stop-color="#1E4FA8" stop-opacity="0.13"/>
  <stop offset="100%" stop-color="#1E4FA8" stop-opacity="0"/>
</radialGradient>
```

---

## IV. Typography System

### Font Plan

**Typography direction**: modern CJK sans（全雅黑，字重对比）

| Role | Chinese | English | Fallback tail |
| ---- | ------- | ------- | ------------- |
| **Title** | `"Microsoft YaHei"` | `Arial` | `sans-serif` |
| **Body** | `"Microsoft YaHei"` | `Arial` | `sans-serif` |
| **Emphasis** | `"Microsoft YaHei"` | `Arial` | `sans-serif` |
| **Code** | — | `Consolas, "Courier New"` | `monospace` |

**Per-role font stacks**:

- Title: `"Microsoft YaHei", Arial, sans-serif`
- Body: `"Microsoft YaHei", Arial, sans-serif`
- Emphasis: same as Body
- Code: `Consolas, "Courier New", monospace`

### Font Size Hierarchy

**Baseline**: Body = 22px

| Purpose | Size | Weight |
| ------- | ---- | ------ |
| Cover title | 60px | 700 |
| Page title | 36px | 700 |
| Subtitle / lead | 26px | 600 |
| Hero number | 54px | 700 |
| **Body** | **22px** | 400 |
| Annotation | 16px | 400 |
| Page number | 12px | 400 |

### Formula Rendering Policy

`mixed` — 两处公式渲染为 PNG（软掩码插值、候选重打分），其余数学符号用 Unicode 文本。

---

## V. Layout Principles

### Page Structure

- **Header area**: y 56–120（页标题 36px + 顶部 4px 主色短线）
- **Content area**: y 132–620
- **Footer area**: y 640–672（左侧"电子科技大学成都学院 · NLP 项目答辩"，右侧页码）

### Layout Pattern Library

封面 full-bleed + 浮层；目录 单列编号列表；P03/P10 三栏并列；P04 横向三步；P05 五层堆叠；P06 2×2 卡；P07 表 + 侧栏；P08 四数字卡；P09/P11 编号要点。

### Spacing Specification

| Element | Value |
| ------- | ----- |
| Safe margin | 64px（左右）/ 56px（上下） |
| Content block gap | 28px |
| Card gap | 24px |
| Card padding | 26px |
| Card border radius | 16px |

---

## VI. Icon Usage Specification

### Source

- **Built-in icon library**: `templates/icons/tabler-outline`（线性，stroke-width 2）

### Recommended Icon List

| Purpose | Icon Path | Page |
| ------- | --------- | ---- |
| 任务定义 | `tabler-outline/target` | P03 |
| 方法流程 | `tabler-outline/route` | P04 |
| 数据层 | `tabler-outline/database` | P05 |
| 架构层次 | `tabler-outline/stack-2` | P05 |
| 权重绑定 | `tabler-outline/link` | P06 |
| 类别加权 | `tabler-outline/scale` | P06 |
| 阈值校准 | `tabler-outline/adjustments` | P06 |
| 数据校验 | `tabler-outline/shield-check` | P06 |
| 结果指标 | `tabler-outline/chart-bar` | P08 |
| 警示 | `tabler-outline/alert-triangle` | P10 |

---

## VII. Visualization Reference List

Catalog read: 71 templates

| Page | Template | Path | Summary-quote (verbatim from `charts_index.json`) | Usage |
| ---- | -------- | ---- | ------------------------------------------------- | ----- |
| P02 | agenda_list | `templates/charts/agenda_list.svg` | "Pick for table of contents, meeting agendas, or presentation roadmap — numbered items + brief description + duration / owner per row. Skip for substantive content lists (use vertical_list) or single-page section dividers (use a cover layout)." | 五章目录 |
| P03 | vertical_pillars | `templates/charts/vertical_pillars.svg` | "Pick for 1×3 / 1×4 / 1×5 vertical column layout where each pillar = one independent category with title + bullets — PEST (Political/Economic/Social/Technological), four-pillar strategy overview, side-by-side independent categories. Skip for 2×2 quadrant (use quadrant_text_bullets), pricing tiers (use comparison_columns), or 2×2 parallel aspects (use labeled_card)." | 任务定义 / 为什么难 / 基线痛点 三栏 |
| P04 | numbered_steps | `templates/charts/numbered_steps.svg` | "Pick for 3-6 horizontal sequential steps with numeric emphasis — how-it-works section, getting-started guide, methodology overview, implementation phases. Skip if steps need connector arrows (use process_flow) or named output artifacts (use pipeline_with_stages)." | 检测→软掩码→纠正 三步 |
| P05 | layered_architecture | `templates/charts/layered_architecture.svg` | "Pick for 3-4 horizontal architecture layers (presentation/service/data), 2-4 module cards per layer, each card = title + 1-line description (description required, even if source brief). Skip if no per-module descriptions (use icon_grid) or no horizontal layering (use module_composition)." | 五层架构 |
| P06 | icon_grid | `templates/charts/icon_grid.svg` | "Pick for 4-9 parallel features/capabilities/services as icon cards — feature grid, service lineup, benefits matrix, brand values, product highlights. Skip for sequential ordering (use numbered_steps) or hierarchical layers (use pyramid_chart)." | 四个工程细节 |
| P07 | basic_table | `templates/charts/basic_table.svg` | "Pick for plain tabular text/number grid, 3-8 columns. Skip if cells need visual bars (use consulting_table) or qualitative scores (use harvey_balls_table)." | 数据集规模表 |
| P08 | kpi_cards | `templates/charts/kpi_cards.svg` | "Pick for 4-8 standalone numeric metrics shown as overview cards (2x2 or 1x4) — exec summary opener, dashboard headline, quarterly recap, results-at-a-glance. Skip if metrics have target baselines (use bullet_chart) or single hero number (use gauge_chart)." | 四个主指标 |
| P09 | vertical_list | `templates/charts/vertical_list.svg` | "Pick for 3-6 numbered key points each with a short description — design principles, core tenets, action items, key takeaways, recommendations, executive summary points. Skip for icon-style cards (use icon_grid) or sequential steps (use numbered_steps)." | 三条消融结论 |
| P10 | vertical_pillars | `templates/charts/vertical_pillars.svg` | "Pick for 1×3 / 1×4 / 1×5 vertical column layout where each pillar = one independent category with title + bullets — PEST (Political/Economic/Social/Technological), four-pillar strategy overview, side-by-side independent categories. Skip for 2×2 quadrant (use quadrant_text_bullets), pricing tiers (use comparison_columns), or 2×2 parallel aspects (use labeled_card)." | 三条提升路线并列 |
| P11 | vertical_list | `templates/charts/vertical_list.svg` | "Pick for 3-6 numbered key points each with a short description — design principles, core tenets, action items, key takeaways, recommendations, executive summary points. Skip for icon-style cards (use icon_grid) or sequential steps (use numbered_steps)." | 后续迭代路线 |

**Runners-up considered**:

- `process_flow` | rejected for P04: 本项目三段是「同一前向过程的三个环节」，不需要箭头连接器，numbered_steps 的数字序号更能体现阶段感。
- `module_composition` | rejected for P05: 五层是水平堆叠且每层有独立模块描述，layered_architecture 的分层语义更准确。
- `bullet_chart` | rejected for P08: 四个指标没有目标基线（target + actual），只有实测值，kpi_cards 更合适。
- `consulting_table` | rejected for P07: 数据集表是纯文本与计数，无需内嵌微型条形。

---

## VIII. Image Resource List

| Filename | Dimensions | Ratio | Purpose | Type | Layout pattern | Acquire Via | Status | Reference | text_policy | page_role |
| -------- | --------- | ----- | ------- | ---- | -------------- | ----------- | ------ | --------- | ----------- | --------- |
| cover_bg.png | 1280x720 | 1.78 | 封面背景，左侧留出标题浮层空间 | Background | #1 full-bleed background with floating title + #29 two-stop scrim | ai | Pending | 抽象信息层叠结构：半透明玻璃薄片在浅色空间中错落悬浮，暗示字符序列与上下文关系；右侧偏重、左侧留出大片平静区域用于标题；冷蓝与暖金微光 | none | hero_page |

---

## IX. Content Outline

### Part 1: 开场与问题

#### Slide 01 - Cover

- **Layout**: Full-bleed 背景 + 左侧浮层标题
- **Title**: 基于 Soft-Masked BERT 的中文拼写纠错系统
- **Subtitle**: Chinese Spelling Correction · 课程项目答辩
- **Info**: 李逸凡 · 文彦博 · 蒋倩 · 李雨婷｜人工智能 · 20244 人工智能实验班｜2026 年 12 月

#### Slide 02 - 目录

- **Layout**: 单列编号列表（agenda_list）
- **Title**: 汇报提纲
- **Core message**: 五部分：问题、方法、工程、结果、结论。
- **Visualization**: agenda_list
- **Content**:
  - 01 项目概述 — 任务定义、纠错难点、为什么选 Soft-Masked BERT
  - 02 核心方法 — 检测网络、软掩码插值、纠正与门控
  - 03 数据与工程 — 五层架构、统一格式、音形特征与严格 OOV
  - 04 实验结果 — 主指标、消融、三条提升路线
  - 05 结论与展望 — 能力边界与后续迭代

### Part 2: 方法与工程

#### Slide 03 - 项目概述

- **Layout**: 三栏并列（vertical_pillars）
- **Title**: 中文纠错难在「该不该改」，不在「改什么」
- **Core message**: 任务本身是字级等长替换，但错误位置未知，模型必须同时判断位置与正字。
- **Visualization**: vertical_pillars
- **Content**:
  - 任务定义：输入含错句，输出错误位置与正确字符；严格限定字级等长替换，不处理语法、语序、篇章级错误。形式化为 x=(x₁,…,xₙ) → y=(y₁,…,yₙ)，E 为错误位置集合。
  - 为什么更难：中文无天然词界、字符集庞大，一个字的变化就可能改变整句语义；纠错必须同时依赖上下文语义与字符的音形相似性。
  - 基线痛点：直接用 BERT 的 MLM 逐字掩码取 top-1 是强基线，但 MLM 目标不区分「该不该改」，对干净句子同样给出替换建议，过纠正突出。

#### Slide 04 - 核心方法

- **Layout**: 横向三步（numbered_steps）+ 底部关键细节条
- **Title**: 把「是否纠错」显式建模成一个可学习的概率
- **Core message**: 检测概率先调制输入表示，再驱动纠正，两段网络端到端联合训练。
- **Visualization**: numbered_steps
- **Content**:
  - 检测网络：BiGRU + sigmoid 输出每个位置的判错概率 pᵢ；错误占比不足 5%，BCE 正样本权重默认 8。
  - 软掩码插值：e′ᵢ = pᵢ·e_[MASK] + (1−pᵢ)·eᵢ，既提示可疑位置，又保留原字信息。
  - 纠正与门控：L = 0.5·L_detect + L_correct；推理时仅在 pᵢ 高于阈值处应用纠正。
  - 关键细节：输出分类层与输入 embedding 权重绑定，与 BERT 的 MLM head 一致，是 21128 维输出头能收敛的前提。

#### Slide 05 - 五层架构

- **Layout**: 五层横向堆叠（layered_architecture）
- **Title**: 五层解耦：换数据、换特征、换解码都不牵动其他层
- **Core message**: 层间只通过统一 jsonl 与配置对象耦合，因此实验可以逐层切分。
- **Visualization**: layered_architecture
- **Content**:
  - 数据层：SIGHAN 清洗 · 统一 jsonl · 合成增强 · OOV 测试集
  - 特征层：pypinyin 同音表 · 形近字组 573 组 · 混淆对挖掘 3207 对
  - 模型层：B0/B1/B2 基线 · 检测—软掩码—纠正主模型 · 音形双通道
  - 评测层：三项 F1 · 过纠正率 · 阈值校准 · 错误类型归因
  - 应用层：推理 API · 命令行脚本 · Flask 网页 Demo

#### Slide 06 - 四个工程细节

- **Layout**: 2×2 图标卡（icon_grid）
- **Title**: 四个细节决定模型能不能收敛、指标可不可信
- **Core message**: 这些不是调参技巧，而是让训练可收敛、评测不失真的必要条件。
- **Visualization**: icon_grid
- **Content**:
  - 输出头权重绑定：与输入 embedding 共享；否则 21128 维随机分类头在数千条语料上几乎无法收敛。
  - 类别不平衡加权：错误位置不足 5%，检测与纠正两个损失都加权，否则网络退化为「全部不判错」。
  - 阈值校准：初版按 dev 综合分选 0.65，会误改「中国的首都是北京」；改用干净位置 p_error 的 99.5% 分位数作下限，最终定在 0.80。
  - 严格 OOV 重建：初版与合成训练集有 71% 错误对重叠；重建零重叠集后，句级 F1 从 0.150 降到 0.010。

#### Slide 07 - 数据与特征

- **Layout**: 左表 + 右栏（basic_table）
- **Title**: 数据规模不大，但口径干净
- **Core message**: 标准测试集与严格 OOV 分开报告，避免「背下混淆集」式虚高。
- **Visualization**: basic_table
- **Content**:
  - 表格：train 5,118 / dev 569 / test14 592 / test15 628 / oov 285 / oov_strict 300 / wang271k 260,982
  - 特征资产：拼音 392 类 · 形近 573 组 · 真实混淆对 3,207
  - 训练配方：6 轮首训 + 10 轮续训；Wang271K 1 轮到 0.489；拼音扩展与微调 5 轮达 0.553

### Part 3: 结果与结论

#### Slide 08 - 主结果

- **Layout**: 四数字卡（kpi_cards）
- **Title**: SIGHAN15 句级 F1 0.553，过纠正率压到千分之三
- **Core message**: 精确率显著高于召回率，模型偏保守——这是阈值选择的结果，不是缺陷。
- **Visualization**: kpi_cards
- **Content**:
  - 0.553 句级 F1（较续训版 +0.201）
  - 0.708 检测 F1
  - 0.679 纠正 F1
  - 0.0028 过纠正率
  - 说明：纠正 P 0.88 / R 0.56；典型用例「时侯→时候」「朋唷→朋友」正确纠正，干净句保持不变。

#### Slide 09 - 消融

- **Layout**: 三条编号要点（vertical_list）
- **Title**: 每个模块贡献多少，可以逐项量化
- **Core message**: 检测门控与软掩码是机制核心，拼音通道贡献最大但双通道拼接存在冗余。
- **Visualization**: vertical_list
- **Content**:
  - ① 检测门控把过纠正率从 0.0631 压到 0.005 量级（约 1/13），把改动限制在高置信位置。
  - ② 软掩码纠正 F1 0.312 对硬掩码 0.210；硬掩码检测分最高，但换成 [MASK] 丢掉了原字信息。
  - ③ 拼音贡献最大：0.312→0.389；双通道 0.376 未超过仅拼音，说明直接拼接存在冗余。
  - 口径：统一 tiny 编码器（1 层 BiGRU、256 维）、10 epoch、不加合成数据，仅验证机制差异。

#### Slide 10 - 三条提升路线

- **Layout**: 三栏并列（vertical_pillars）+ 底部结论条
- **Title**: 换编码器、调解码、做集成，三条路都没突破 0.55
- **Core message**: token 级指标可以提上去，但句级要求整句全对，多改是负收益。
- **Visualization**: vertical_pillars
- **Content**:
  - 换编码器：ChineseBERT 0.1552、ELECTRA 0.1667，同条件 BERT 0.3548。关键是预训练是否保留字符级身份信息，而非任务形式是否相似。
  - 解码搜索：450 组网格，检测 F1 0.578→0.628，句级反而 0.429→0.415。放宽阈值抓出的正是最没把握的位置。
  - 多模型集成：检测 0.708→0.728，句级 0.559→0.533。集成增益本质是「更愿意改」。
  - 失败构成：漏检 35.6%（最大来源），多改仅 7.3%。

#### Slide 11 - 结论与展望

- **Layout**: 左右两栏（vertical_list）
- **Title**: 0.553 是当前框架与语料规模下的上限
- **Core message**: 三条路线都已证否，继续提升需要换任务范式而非调超参。
- **Visualization**: vertical_list
- **Content**:
  - 已完成：统一 jsonl 与音形特征、B0/B1/B2 与主模型、三项 F1 口径与阈值校准、E1~E5 消融与 Demo。
  - 能力边界：语义型错误几乎无法纠正，严格 OOV 句级仅 0.101。
  - 后续（按性价比）：解码加音形约束 → 修正 OOV 评测口径 → PLOME 式两阶段预训练 → BIO+CRF 检测端 → 生成式纠错 → 多种子方差与单测。

---

## X. Speaker Notes Requirements

- 文件名与 SVG 同名（`01_cover.svg` → `notes/01_cover.md`）
- 总时长 8-10 分钟，正式但口语化，每页 60-90 秒
- 每页含：一句话结论、支撑数据、过渡句

---

## XI. Technical Constraints Reminder

1. viewBox: `0 0 1280 720`
2. 背景用 `<rect>`；文字换行用 `<tspan>`（禁 `foreignObject`）
3. 透明度用 `fill-opacity` / `stroke-opacity`（禁 `rgba()`）
4. 禁 `mask`、`<style>`、`class`、`foreignObject`、`textPath`、`animate*`、`script`
5. 文字用原始 Unicode（`—`、`→`、`≤`）；XML 保留字符转义 `&amp;` `&lt;` `&gt;`
6. `<g opacity>` 禁用，透明度逐元素设置
7. 玻璃面板用「半透明白色矩形 + 细描边」模拟，不用滤镜
