# Stanford CS329Z P04：工具调用与模型上下文协议（Tool Use & MCP）

- **原片标题**：【英文原声｜中英字幕】斯坦福大学 CS329Z：AI智能体工程｜2026 秋季（更新中）p04 Lecture 4 AI智能体如何使用工具：函数调用与MCP
- **主讲人**：Diyi Yang（联合授课团队：Diyi Yang, Michael Ryan, John Yang）
- **原视频链接**：[Bilibili BV19oWg67EKK P04](https://www.bilibili.com/video/BV19oWg67EKK/?p=4)（时长 `01:19:15`） · [Stanford 公开视频](https://youtu.be/s0S38lz6O7M) · [官方讲义 PDF](https://web.stanford.edu/class/cs329z/slides/lecture04.pdf)
- **字幕与核验来源**：基于原片英文原声语音转写，逐段对照原片关键帧与课堂 9 轮问答原声交叉核验
- **重制日期**：2026-12-26
- **配图目录**：`figures/`（相对路径，全部取自本次原片与原视频封面）
- **课程导航**：[Stanford CS329Z 课程目录](../课程目录.md) · [CS329Z × CMU 11-768 双课目录](../../课程目录.md) · [上一讲 P03 检索增强生成](../03-检索增强生成/note.md) · [下一讲 P05 框架与编排](../05-框架与编排/note.md) · [CMU 对读：L02 工具调用与执行反馈](../../CMU%2011-768/L02-工具调用与执行反馈/note.md) · [L07 计算机操作](../../CMU%2011-768/L07-计算机操作/note.md) · [[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测#工具与工作流|飞书 · 工具与工作流]]

![原视频封面：Stanford CS329Z AI智能体工程](figures/cover.png)
*原视频封面：Stanford CS329Z Fall 2026《AI智能体工程（Engineering AI Agents）》，本讲（P04）由 Diyi Yang 主讲《Tool Use & MCP》。*

---

## 导读：从一个实际困境出发

能做高难度数学竞赛题（AIME）的前沿语言模型，连小学算术都会翻车：你让 GPT-4 算 `999 × 867`，它自信给出 `824,133`（正确答案是 `866,133`，整整差了 `42,000`），3 位数乘 3 位数的整体准确率竟然只有 **`59%`**；就算换成推理能力强得多的 `o1-mini`，一旦乘法扩展到 `10×10` 位数准确率就暴跌到 **`3.8%`**，`12×12` 位数更是跌到 **`0.0%`**（`14×14` 至 `20×20` 对角线全部归零，[00:17:45–00:19:56](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=1065)）。与此同时，上一讲的 RAG 虽然能外挂知识库，却依然深陷**“中间迷失（Lost in the Middle）”**与**四分之一引用都是幻觉（Citation Precision `74.5%`）**的泥潭（[00:01:17–00:14:35](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=77)）。

于是开发者自然走向下一步：**把检索、计算、查天气、读写数据库都统一抽象为“工具调用（Tool Use）”**。可一旦动手工程化，立刻撞上四道硬坎：

1. **工具一多就训不动**：早期经典方法（Toolformer）靠自监督过滤损失只玩转 `5` 个固定工具；ToolkenGPT 靠学习词元嵌入扩到了 `234` 个，但一到多跳连调就从 `0.73` 断崖跌至 `0.15`；而且**每天都有新 API 诞生**，难道每多一个工具就得重训一次模型？（[00:31:39–00:50:48](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=1899)）
2. **模型会编造不存在的 API**：让 GPT-4 调用 TorchHub 语音转文字模型，它直接编造出不存在的模型名 `'asr'` 和虚假参数 `source='local'`；让 Claude 写，它干脆用错了库（调用 `torchaudio`）。更要命的是，如果只用正确的检索文档微调模型，一旦线上检索错了文档，模型就会盲抄出错误调用！（[00:56:12–01:02:06](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=3372)）
3. **接口胶水爆炸与凭据裸奔**：REST API 要模型死记 URL 与字段；Function Calling 虽引入 JSON Schema，但换一个 AI 应用就得重写一套胶水；把公司内部 REST API 一键包成 MCP 服务器（如斯坦福课程 LMS 的 `post_grade`），若不做入站/出站双边鉴权隔离，任何学生智能体都能直接改成绩！（[01:02:34–01:15:24](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=3754)）
4. **评测指标极具欺骗性**：在多轮客服/订票智能体基准 `τ-bench` 上，如果用代码生成常用的 `pass@k`（试 $k$ 次对一次就算过），模型在 $k=8$ 时高达 `85%–90%`；可换成刻画生产可靠性的 **`pass^k`（连试 $k$ 次全对才算过）**，同一模型直接跌到 `10%–25%`！（[01:15:24–01:19:15](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4524)）

**本讲要解决的核心问题是：先用实证数据收尾 RAG 的深层阅读失效（中间迷失、引用幻觉、大海捞针），再打通工具调用从“学习派（改变模型去适应工具：Toolformer → ToolkenGPT → ToolLLM → Gorilla）”到“接口派（改变工具描述协议让任意模型运行时即插即用：REST → Function Calling → MCP + 双向鉴权）”的完整演进脉络，最后建立以 BFCL、ToolBench 与 `τ-bench`（`pass^k`）为核心的工具调用评测体系。**

> [!note] 最小先修与课程路线图
> - **先修要求**：了解 [P02 大模型与上下文工程](../02-大模型与上下文工程/note.md) 中的交叉熵损失、Softmax、上下文窗口与推理循环，以及 [P03 检索增强生成](../03-检索增强生成/note.md) 建立的九大 RAG 失效模式与混合检索基础。
> - **本讲两大思维半场**：上半场（第 3–4 章）从**机器学习视角**看模型如何通过自监督损失、词元嵌入与合成轨迹学会调工具（含核心数学推导）；下半场（第 5–6 章）切换到**系统工程与评测视角**（“不再有复杂公式”），聚焦标准协议（REST / Function Calling / MCP）、安全边界与多轮可靠性基准。

![CS329Z P04 课程总览与学习目标](figures/l04_lecture_overview.png)
[00:00:00–00:01:17](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=0) 读图要点：全讲 7 项议程从 5 分钟 RAG 收尾切入，沿“为何需要工具 → 工具定义 → Toolformer → Gorilla → REST/Function Calling/MCP → BFCL/ToolBench/τ-bench”层层递进，底部红字点明了四大核心学习目标。

---

## 1. RAG 深层失效收尾：中间迷失、引用幻觉与大海捞针压测

承接 [P03 第 5 章](../03-检索增强生成/note.md) 末尾匆匆收束的九大 RAG 失效模式，Diyi Yang 开篇先补齐三大最反直觉的**阅读侧（Reader-side）实证证据**：即使检索器把真答案成功捞回来了，大模型依然会在**文档位置、引用真实性与超长上下文深度**上接连失手（[00:01:17–00:17:45](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=77)）。

### 1.1 回到九大失效模式：从证据冲突聚焦到“中间迷失”

在三层失效卡片（检索侧 / 阅读侧 / 循环侧）上，讲师特别补充了 `Evidence conflict` 的鲜活日常例子：用户问 `"Is drinking milk good for my health?"`（喝牛奶对健康好吗？），真实互联网语料里既有大量鼓吹补钙的文章，也有强调乳糖不耐或健康隐患的文章，多源知识冲突时模型很难客观裁决；而安全侧的 `Prompt injection`（恶意文档劫持智能体）将在后续安全专讲深入展开。本节聚光灯直接打在中间卡片红框标出的 **`Lost in the middle / Position bias`** 上（[00:01:17–00:03:40](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=77)）。

![RAG 九大失效模式复盘并红框聚焦“中间迷失（Position bias）”](figures/l04_rag_issues_highlight.png)
[00:01:17–00:03:40](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=77) 读图要点：中间米色 `Reader-side` 卡片里的 `Lost in the middle / Position bias` 被深红圆角框圈出，引出接下来四组经典实证实验。

### 1.2 “中间迷失”U 形曲线与召回–阅读饱和鸿沟（Liu et al., 2023）

很多工程师有过一个朴素幻想：“既然 RAG 靠检索文档提分，那只要上下文窗口够大，我干脆一次召回几十篇、甚至把整个互联网相关网页全塞进提示词不行吗？”

**控制变量实验设计（[00:03:40–00:04:55](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=220)）**：向模型提问 `"who got the first nobel prize in physics"`（正确答案 `Wilhelm Conrad Röntgen`），提供一组包含 1 篇真答案文档（下图加粗的 `Document [2]`）与若干无关干扰文档的搜索结果，系统改变两个变量：① 总文档数 $k$（`10 / 20 / 30` 篇，分别约 `2K / 4K / 6K` tokens）；② 真答案文档在序列中的摆放位置（第 1 位、第 5 位、第 10 位……直到末位）。

![多文档问答实验设置：将含真答案的加粗 Document 2 置于不同位置](figures/l04_multi_doc_qa_setup.png)
[00:03:40–00:04:55](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=220) 读图要点：`Input Context` 明确告知模型“仅根据给定搜索结果作答，其中部分可能无关”，`Document [2]` 含 1901 年首届诺贝尔物理学奖得主伦琴的真实信息。

#### 实验一：剧烈的 U 形位置偏差（Lost in the Middle）

在全部 6 款参测模型（`gpt-3.5-turbo-0613 / 16k`、`claude-1.3 / 100k`、`longchat-13b-16k`、`mpt-30b-instruct`）上，改变真答案位置均划出了讲师用红笔现场描出的**三条 U 形深谷曲线**（[00:04:55–00:06:27](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=295)）：
- **两端高、中间塌**：把真文档放在**最开头（`1st`）**或**最末尾（`10th / 20th / 30th`）**时准确率最高；一旦挪到**中间位置**，准确率断崖下跌。
- **反杀闭卷基线的惊人对比**：
  - **Best Closed-Book（完全不给任何检索文档，纯靠参数记忆）**：`GPT-3.5-Turbo ≈ 56%`；
  - **Best Oracle（只喂 1 篇真答案文档）**：`GPT-3.5-Turbo ≈ 88.5%`（印证 RAG 理论上限极高）；
  - **20 篇 / 30 篇真实多文档中段**：`gpt-3.5-turbo-16k` 在 `20` 篇第 10 位跌至 **`~54%`**，在 `30` 篇第 `10–15` 位跌至 **`~50–51%`**——**明明标准答案就白纸黑字躺在提示词里，模型表现却比“根本不给任何文档的闭卷作答（`56%`）”还要差！**

![中间迷失 U 形曲线：10/20/30 篇检索文档下各模型准确率随真文档位置的变化（Liu+ 2023）](figures/l04_lost_in_middle_ucurves.png)
[00:04:55–00:06:27](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=295) 读图要点：三幅子图横轴均从 `1st` 排到末位，讲师用红笔在三张图上分别描出 U 形深谷；底部两行给出了 `~56%`（闭卷）与 `~88.5%`（Oracle）两条关键参照线。

#### 实验二：检索召回持续爬升 vs. 阅读器在 10–20 篇即早早饱和

固定真实检索器（`contriever`），把送入模型的文档数 $k$ 从 `5` 一路拉高到 `50`（[00:06:27–00:07:43](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=387)）：
- **黄色虚线（`contriever recall`，讲师用红笔沿上缘描出）**：从 `5` 篇时的 `~68.5%` 稳步攀升到 `50` 篇时的 **`~90%`**（`~89.5%`）；
- **下方全部 6 条阅读器 RAG 曲线**：在 **`10–20` 篇后便彻底横盘饱和**在 `50%–60%` 区间，部分模型在 `30–50` 篇甚至略微倒退！

**核心工程启示**：黄色召回线与下方阅读器曲线之间越张越大的裂口，全是“检索器辛辛苦苦捞回来、却被大模型白白浪费掉的证据”。**狂塞更多文档绝不等于更好效果——必须审慎挑选 Top-$k$ 并在送入阅读器前做精排（Re-ranking），把最关键的证据顶到首尾两端！**

![实践中的文档数上限：Contriever 召回率爬升至 ~90% vs. 6 款阅读器在 10–20 篇即饱和](figures/l04_recall_vs_reader_saturation.png)
[00:06:27–00:07:43](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=387) 读图要点：盯着上方被红线描出的黄虚线与下方扎堆走平的 6 条彩线——多塞 30 篇文档虽然让召回涨了 6–12 个百分点，却几乎没换来任何最终问答提分。

### 1.3 引用幻觉机制、四引擎定量拆穿与学术界冲击

RAG 最迷人的卖点是“附带可点击的引用链接 `[1][2]`”。但 Diyi Yang 立刻指出了一个常被忽视的致命机制（[00:07:43–00:11:38](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=463)）：**行内引用编号本身依然是由 LLM 自回归生成的——既然正文会幻觉，引用照样会幻觉！** 下图展示 Bing Chat 生成的多伦多两日游行程（4 条品红箭头从左至右分别指向行内上标 `[1]`、`[4]`、`[3][5]` 组与 `[3]`），看着极具权威感，但早已有轰动一时的真实案例：美国律师直接用 LLM 起草法庭辩护状，里面看似煞有介事的过往判例引用竟然全是模型编造的假案子！

![RAG 引用幻觉机制：Bing Chat 行程中由 LLM 自动生成的行内上标引用](figures/l04_citation_hallucination_bing.png)
[00:07:43–00:08:46](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=463) 读图要点：四条品红箭头从底部 `Learn more` 蓝色来源胶囊指向上方行内上标——只要这步映射靠语言模型生成而非确定性校验，就天然存在“文不对源”甚至“凭空捏造”的漏洞。

#### 定量拆穿：光鲜的“高流畅高有用”背后，四分之一引用是错的（Liu et al., 2023）

*（补充核注：讲师口述时顺口说成 “Lost in the Middle paper”，实际上这两组表来自同一第一作者同年另一篇经典论文 Nelson F. Liu, Tianyi Zhang & Percy Liang, EMNLP 2023 Findings, *Evaluating Verifiability in Generative Search Engines*，课堂幻灯片标注为 `(Liu et al., 2023)`。）*

在四款主流生成式搜索引擎（`Bing Chat`、`NeevaAI`、`perplexity.ai`、`YouChat`）上的人工细粒度评估揭示了极具迷惑性的反差（[00:08:46–00:10:12](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=526)）：

**表 1-1：生成式搜索引擎的主观可读性（1–5 分，$\uparrow$ 越高越好）与客观引用可验证性（%，$\uparrow$ 越高越好）**

| 系统 | 主观效用 `Perceived Utility` (1–5 $\uparrow$) | 流畅度 `Fluency` (1–5 $\uparrow$) | 引用精确率 `Citation Precision` (% $\uparrow$) | 引用召回率 `Citation Recall` (% $\uparrow$) |
| :--- | :---: | :---: | :---: | :---: |
| `Bing Chat` | `4.34` | `4.40` | `89.5` | `58.7` |
| `NeevaAI` | `4.48` | `4.43` | `72.0` | `67.6` |
| `perplexity.ai` | `4.56` | `4.51` | `72.7` | `68.7` |
| `YouChat` | **`4.62`** | **`4.59`** | `63.6` | **`11.1`** |
| **四系统均值 `Average`** | **`4.50`** | **`4.48`** | **`74.5`** | **`51.5`** |

请特别对比 `YouChat` 这一行：它在人类眼中的**主观效用（`4.62`）和流畅度（`4.59`）双双夺冠**，但真正逐条核查出处时，**引用召回率仅有可怜的 `11.1%`**，精确率也是垫底的 `63.6%`！四系统整体均值更是敲响警钟：**引用精确率仅 `74.5%`（平均每看到 4 条引用，就有 1 条是错的/未支撑陈述的），引用召回率仅 `51.5%`（近一半陈述根本没给出有效出处）**。

![四款生成式搜索引擎定量评测：极高的主观流畅/有用分 vs. 偏低的引用精确率与召回率](figures/l04_citation_precision_recall_tables.png)
[00:08:46–00:10:12](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=526) 读图要点：上下两组表格构成强烈视觉反差——上方全线 `4.3–4.6/5` 的光鲜表象，掩盖了下方 `74.5%` 精确率与 `51.5%` 召回率（乃至 `11.1%` 崩盘）的可信度黑洞。

#### 学术界真实冲击：NeurIPS 2025 与 ICLR 桌面拒稿风暴

这一问题绝非停留在 2023 年的旧闻（[00:10:12–00:11:38](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=612)）：
1. **GPTZero 调查报告（2026 年 1 月 21 日）**：审查 **NeurIPS 2025** 全部 **`4,841`** 篇录用论文后，确认**至少 `100` 篇已录用顶会论文中含有幻觉编造的参考文献**！
2. **ICLR 官方桌面拒稿行动**：Diyi Yang 以亲任 **ICLR 程序主席（Program Chair）**的一手经历介绍，面对大规模出现的虚假引用，组委会先用自动抽取器交叉比对文献库与网页搜索（同时警惕自动化误报，如将非英文论文的英译标题误判为假引用），再经领域主席（AC）初核与程序主席复核——确保**每篇被标红论文至少经过 3 名人类专家复审**——最终对所有确认存在幻觉引用的投稿直接执行**桌面拒稿（Desk Reject）**。她借此郑重提醒所有研究者与开发者：**附带链接的体面回答绝不等于事实正确，必须对提交或上线的内容独立核真！**

![引用幻觉对顶会的真实冲击：GPTZero NeurIPS 2025 报告与 ICLR 虚假引用桌面拒稿公告](figures/l04_neurips_iclr_hallucinations.png)
[00:10:12–00:11:38](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=612) 读图要点：左侧为 GPTZero 对 NeurIPS 2025 4,841 篇录用论文的调查；右侧为 ICLR 官方 `Taking Actions on Hallucinated References` 细则（自动化初筛 + 至少 3 人人工复核 + 桌面拒稿与申诉通道）。

### 1.4 “大海捞针”超长上下文压测与课堂两问

为了把“标称窗口大小 $\neq$ 有效可用窗口”直观地摊在桌面，课堂展示了 Greg Kamradt 著名的 **“大海捞针（Needle In A HayStack）”**压测热力图（把一条待检索事实“针”埋进不同总长度的“草堆”文本的不同深度 `0%` 顶部至 `100%` 底部，绿 = `100%` 准确，黄橙 = `~50%`，红 = `0%` 失败，[00:11:38–00:14:35](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=698)）：

1. **Claude-2.1（200K 上下文，35 深度 × 35 长度，GPT-4 判分）**：左侧短上下文区（讲师用红椭圆圈出的 `1K–13K` 绿带，乃至 `19K` 以内）几乎全绿；一旦向右拉长逼近 `200K`，顶部与中段大面积飙红，只有最底端（`~100%` 深度、即模型刚读过的最新词元）相对保绿——首次铁证“支持 200K 输入 $\neq$ 200K 内检索准确”。
2. **GPT-4（`1106-preview`，128K 上下文，15 深度 × 15 长度）**：整体健壮得多（`1K–64K` 几乎一片全绿），但从 **`73K`** 起开始出现 `0%` 红格与 `55%` 黄格，在右侧黑框标出的 **`100K–128K`**（讲师红圈标出 `128K`）且埋藏深度位于 **`10%–50%`**（注：讲师口头偶快读为 `"10 to 15%"`，幻灯片明确标注 **`10%–50% document depth`**）的区域再次集中退化——**即便换到更强模型，仍是同一出“中间迷失”剧目！**

![Claude-2.1 200K 大海捞针压测热力图（红椭圆标出短上下文全绿区）](figures/l04_niah_claude21_200k.png)
[00:11:38–00:13:28](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=698) 读图要点：横轴从左向右由 `1K` 扩至 `200K`，纵轴从上到下由顶部 `0%` 至底部 `100%`；右上大面积虚线多边形框出了随上下文变长而崩盘的红橙区域，仅底边近因区保绿。

![GPT-4 128K 大海捞针压测热力图（73K 起退化，100K–128K 的 10%–50% 深度集中失守）](figures/l04_niah_gpt4_128k.png)
[00:13:28–00:14:35](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=808) 读图要点：红圈标出右端 `128K` 刻度，黑色矩形框标示 `100K–128K` 上中段（`10%–50%` 深度）的失守聚类，再次呼应中间迷失。

> [!quote] 课堂 Q&A #1–#2 精要（[00:14:56–00:17:43](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=896)）
> - **Q1（为什么会出现“中间迷失”？有什么直觉解释？）**：
>   **Diyi Yang**：给出两层直觉——① **注意力与长程依赖**：当关键信息埋在很长序列的中段或早段时，自注意力维持远距离依赖本身就更吃力；② **位置偏差与认知捷径类比**：好比人类在信息过载时的近因捷径——你清楚记得*昨天*发生了什么，却容易忘掉*上周早些时候*的细节（后续“智能体记忆”专讲还将回扣此主题）。
> - **Q2（如果要用外部知识，除了 RAG 还有别的选择吗？）**：
>   **Diyi Yang**：切忌因噎废食！**把检索/拉取外部信息看广一点，检索本身就是一种工具调用（*"retrieval itself is also a tool use"*）**。遇到需要外部数据的任务依然放心采用 RAG，关键在于像对待 LLM 一样做严谨的**消融实验（ablations）与有效性/安全核验**——专门检测系统是否受**位置偏差**干扰、是否能抵御检索文档里的**提示词注入**。

### 本章自测

1. 某团队上线了一个基于 RAG 的多文档知识问答系统，为了把检索器召回率从 `78%` 提到 `89%`，直接把每次塞给 LLM 的文档数 $k$ 从 `10` 篇拉大到 `50` 篇，且按文档入库时间顺序拼接（未重排）。上线后发现端到端问答准确率非但没涨，反而微跌，同时客户投诉“回答很流畅，但点开附带的 `[2]`、`[4]` 链接经常根本没写这句话”。请结合本章两组实证（Liu+ 2023 两篇论文与大海捞针压测）解释**为什么召回率涨了 11 个百分点端到端却没涨**，以及**为什么“高流畅 + 有链接”依然不可信**，并给出两条工程整改方案。
2. 某模型在 `Needle In A HayStack` 测试中 `1K–64K` 全绿，但在 `100K–128K` 的 `10%–50%` 深度出现多处 `0%` 红格。如果你必须把一段 `90K` 的背景日志和一份 `5K` 的核心规则文档一起喂给它，为了规避位置偏差，你应该把核心规则放在整段提示词的什么位置？为什么这不能替代精简/检索？

### 参考解答

1. **召回涨而端到端不涨 + 引用不可信的根因与整改**：
   - **召回–阅读脱节根因**：由 Liu+ (2023) 的召回/阅读饱和实验可知，虽然 `contriever` 召回率从 `10` 篇到 `50` 篇一路涨到 `~90%`，但阅读器模型在 `10–20` 篇后就彻底饱和在 `50%–60%`，且文档越多、真证据越容易落入中段触发 **Lost in the Middle** U 形塌陷（甚至跌破闭卷水平）。
   - **引用不可信根因**：RAG 的行内上标 `[2]`、`[4]` 仍由 LLM 生成，Liu et al. (2023) 对四款生成式搜索引擎的评测已证明，主观流畅度（`4.48/5`）与效用感（`4.50/5`）极高时，客观引用精确率平均只有 `74.5%`（约 1/4 错引/幻觉），召回率仅 `51.5%`（`YouChat` 更是高居流畅榜首却仅 `11.1%` 召回）。
   - **两条整改方案**：① 将送入 LLM 的文档数收紧回 `k = 5–10` 并先用 **重排器（Reranker）** 精排，把最核心的证据摆在提示词的**开头或末尾**（避开中段盲区）；② 搭建**独立于生成器的确定性引用核验环节**（回查原文切片是否真实支撑对应断言，类似 ICLR 自动化文献核验 + 复核思路），绝不盲信模型自吐的 `[n]` 编号。
2. **摆放位置与精简必要性**：
   - **摆放位置**：应把 `5K` 核心规则放在提示词的**最开头（`0%` 深度）或最末尾（`~95%–100%` 深度）**（同时参照 [P02](../02-大模型与上下文工程/note.md) KV Cache 原则，若规则跨轮静态不变，锁在最开头既避开 `10%–50%` 盲区又能最大化复用前缀缓存；单轮关键指令也可在末尾重申）。
   - **为何不能替代检索/精简**：第一，即便避开 `10%–50%` 深度，若答案本身藏在 `90K` 背景日志中段，依然逃不过长上下文大海捞针失守与干扰；第二，塞满 `95K` 还会推高 Prefill 延迟（TTFT）与 Token 成本，只有配合按需检索把上下文压短回安全全绿区间（如 `< 10K–20K`），才能同时保精度与保延迟。

### 本章小结

这一章补齐了 RAG 的最后一块实证拼图：**标称长上下文 $\neq$ 全位置可用**（Liu+ 2023 的 U 形谷、10–20 篇阅读饱和鸿沟以及 Claude-2.1 200K / GPT-4 128K 的大海捞针压测彼此印证），且 **流畅附链接 $\neq$ 事实可验证**（四引擎平均 1/4 引用出错、NeurIPS 2025 录用论文现 ≥100 篇假引用、ICLR 启动三专家复核桌面拒稿）。更重要的是，课堂 Q&A 完成了全讲最关键的概念跃迁：**检索本身就是工具调用的特例**——下一章，我们全面打开**工具调用（Tool Use）**的大门。

---

## 2. 为什么大模型需要工具，以及工具的形式化定义

如果说 RAG 补上了大模型“没在预训练里见过”的知识缺口，那么把视野放大到整个现实世界与精确计算，单靠语言模型自身还撞上了哪些不可逾越的墙？工具在语言模型视角下究竟该如何严格定义？（[00:17:45–00:31:39](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=1065)）

### 2.1 大模型的三道天然天花板：实时状态、多位数乘法与复杂度悬崖

1. **实时世界状态与时间盲区（[00:17:52–00:18:20](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=1072)）**：
   没有外接工具的纯语言模型，哪怕能解高难数学竞赛题，遇到 `"Who is the current President of the United States?"` 或 `"What day of the week is it today?"` 也只能老实拒答（`"I don't have real-time data or internet access"` / `"I do not have the capability to access the current time or date"`）。

![纯 LLM 实时信息与时间盲区：拒答现任总统与今天星期几](figures/l04_llm_realtime_refusals.png)
[00:17:52–00:18:20](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=1072) 读图要点：最基础的“今天周几”都能难倒纯文本参数模型，直观暴露了静态权重与动态世界状态的隔离。

2. **精确多位数算术崩塌——从 GPT-4 到 `o1-mini`（[00:18:20–00:19:56](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=1100)）**：
   - **GPT-4（引自 Prof. Yejin Choi 报告）**：提问 `"Multiply 999 by 867."`，GPT-4 回答 `824,133`，但精确值 $999 \times 867 = 867{,}000 - 867 = \mathbf{866{,}133}$（误差高达 `42,000`！）。整体测下来，**GPT-4 在 3 位数 × 3 位数乘法上的准确率只有 `59%`**——尽管同一代模型在 AIME 数学竞赛上已经表现亮眼！
   - **就算换强推理模型也逃不掉（Yuntian Deng 的 `o1-mini` 20×20 乘法热力图）**：*(注：讲师口头简称 `"o1"`，原图标题明确为 **`Accuracy of o1-mini`**)*。人类只要掌握十进制竖式乘法算法，就能零失误推广到任意位数；而自回归推理模型却出现断崖崩塌：
     - **讲师红圈并竖线描出的第 4 列**（第一个乘数仅 `4` 位数，第二个乘数从 `1` 增至 `20` 位）：前 8 行仍在 `92.3%–100%`，第 15–20 行即滑落至 **`15.4%–38.5%`** 橙红区；
     - **主对角线（$d \times d$ 位数）**：`1×1` 至 `4×4` 均为 `100%`，`5×5` 降为 `96.2%`，`6×6` 为 `84.6%`，`7×7` 与 `8×8` 为 `61.5%`，`9×9` 为 `53.8%`，**`10×10` 暴跌至 `3.8%`**，`11×11` 为 `7.7%`，`12×12` 为 `0.0%`，`13×13` 仅偶现 `3.8%`（右下角大区除 `13×13`、`14×13`、`16×15` 偶见 `3.8%` 外，从 **`14×14` 至 `20×20` 对角线及绝大部分右下角均为 `0.0%`！**）

![GPT-4 算错 999×867（824,133 vs 866,133）且 3×3 乘法仅 59% 准确率](figures/l04_gpt4_multiplication_fail.png)
[00:18:20–00:18:56](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=1100) 读图要点：3 位数乘法这类对计算器而言零误差的确定性任务，纯靠神经预测正确率竟不到六成。

![o1-mini 20×20 位数乘法准确率热力图（讲师红圈并竖线标出第 4 列退化趋势）](figures/l04_o1mini_multiplication_heatmap.png)
[00:19:06–00:19:56](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=1146) 读图要点：左上绿色高地与右下大面积 `0.0%` 深红悬崖证明，仅仅靠“更强推理模型”并不能替代外部确定性计算器。

3. **跨任务的普遍复杂度悬崖（Dziri et al., 2023，[00:19:56–00:21:00](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=1196)）**：
   这绝不是乘法的孤例。在**多位数乘法（`1–5` 位）、逻辑谜题（`2–6` 房屋/属性）与动态规划 DP（序列长度 `2–6`）**三类组合任务上，随着问题规模与中间推理步数增长，零样本准确率无一例外跌向归零：
   - **GPT-4 乘法（下三角）**：`3×3` = `0.59` → `4×4` = `0.04` → `5×5` = **`0`**；
   - **GPT-4 逻辑谜题**：`2×2` = `1.0` → `4×4` = `0.1` → **第 `6` 行（`6×2` 至 `6×6`）全行归 `0`**；
   - **动态规划 DP（长度 `2 → 6`）**：`GPT-4` 从 `0.88` 滑至 `0.31`，`GPT-3.5` 从 `0.51` 跌至 `0.04`，`GPT-3` 从 `0.30` 跌至 `0.04`。

   **核心工程推论**：不要硬逼语言模型在权重里一步步模拟高复杂度精确算法——模型已足够聪明，应该把这类确定性、多步精确子任务**委派（delegate）给外部专业工具**！

![任务复杂度增长下的系统性零样本退化：乘法、逻辑谜题与动态规划（Dziri et al., 2023）](figures/l04_complexity_collapse_dziri.png)
[00:19:56–00:21:00](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=1196) 读图要点：三张图均由钢蓝（`1.00`）快速坍缩成砖红（`0.00`），横向验证了“组合步数越多，纯自回归推演越不可靠”的普适规律。

### 2.2 盲区–能力九项对照与“工具”的精确定义

讲师将纯 LLM 的全部短板浓缩成**三大盲区 × 九项短板**，并与智能体工具能力一一配对——同时点明，在业界关于“智能体（Agent）和普通大模型究竟差在哪”的争论中，**是否具备工具调用能力是最具区分度的核心标志之一**（[00:21:00–00:23:39](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=1260)）：

| LLM 三大盲区（无法做到什么）                          | 智能体对应工具解法（Agents 能做什么）                           |
| :---------------------------------------- | :----------------------------------------------- |
| **算不准（What LLMs can't compute）**          |                                                  |
| 1. 大规模精确算术（Arithmetic at scale）           | `→ Calculator, code interpreter`（计算器、代码解释器）      |
| 2. 多步严格逻辑演绎（Multi-step logical deduction） | `→ Symbolic solver, verifier`（符号求解器、验证器）         |
| 3. 精确可验证操作（Exact, verifiable operations）  | `→ Deterministic execution`（确定性程序执行）             |
| **没见过（What LLMs never saw in training）**  |                                                  |
| 4. 长尾冷门事实（Long-tail facts）                | `→ Web search, retrieval`（网页搜索、检索）               |
| 5. 截止日期后的新事件（Post-cutoff events）          | `→ Live APIs, news feeds`（实时 API、新闻流、如帕洛阿尔托今日天气） |
| 6. 私有/专有数据（Private and proprietary data）  | `→ RAG over internal corpora`（企业内网语料 RAG）        |
| **触不到（What LLMs can't reach）**            |                                                  |
| 7. 非语言接口（APIs、数据库）                        | `→ Function calling, MCP`（函数调用、MCP 协议）           |
| 8. 物理世界（The physical world）               | `→ Browsers, robots`（浏览器操控、机器人）                  |
| 9. 实时状态（时间、价格、传感器）                        | `→ Clocks, sensors, market data`（时钟、传感器、实时行情）    |

![为什么需要工具：LLM 三大盲区与智能体工具能力九项一一对照](figures/l04_why_tools_mapping.png)
[00:21:00–00:23:39](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=1260) 读图要点：左侧三组 9 条穷尽了纯语言模型的边界，右侧 9 支箭头精准指向了整个 AI 智能体工程的技术版图。

#### 工具在语言模型视角下的严格定义（Wang et al., 2024）

不同于人类手里的汽车或锤子，面向语言模型的工具定义紧扣两个深红关键词（[00:23:39–00:25:42](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=1419)）：

> [!important] LM 工具的操作性定义（Wang et al., 2024, `arXiv:2403.15452`）
> **“语言模型使用的工具，是指向运行在语言模型外部（`externally`）的计算机程序的一个函数接口（`function interface`）；语言模型通过生成函数调用名与输入参数来使用该工具。”**
> - **`function interface`**：对 LLM 而言，工具不是实物，而是带函数名、签名与参数的**纯文本字符串接口**——天然契合 LLM 的文本预训练强项；
> - **`externally`**：真正干活的计算或世界交互发生在模型**外部**，模型只负责“发指令”和“读返回”。

图右清晰区分了工具的两大角色：
1. **`extend`（拓展无中生有的能力）**：粉色大脑伸出机械臂调用外部 `get_time()` 读取现实世界时钟，拿到 **`3 pm`**（红圈标出）——纯文本模型绝对做不到；
2. **`facilitate`（把易错长链简化为可靠一步）**：计算 `(35.223 × 1.6)^2 / 7`（红线下划），纯文本生成要走易错的 4 步推演，而外挂 `calculator` 一步精确返回 **`453.7`**（精确值 `453.727`）。

![什么是工具：Wang et al. (2024) 定义与 extend / facilitate 双重角色](figures/l04_what_are_tools_wang.png)
[00:23:39–00:25:42](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=1419) 读图要点：红圈圈出的 `3 pm` 代表能力拓展（`extend`），红线下划的复杂算式代表可靠性提效（`facilitate`）。

### 2.3 五大工具签名场景、基础调用追踪与课堂 Q&A

#### 五类典型场景与强类型函数签名

课堂列出了五大类工具的 Python 风格签名（[00:25:42–00:27:15](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=1542)）——Diyi Yang 特别点出第 5 类 **`Special-skilled LMs`** 的启发意义：**学界和工业界过去几十年积累的专用模型（如高精度机器翻译、专业词典、专域问答系统，以及非文本模态的生图做梗图工具）都可以直接包装成函数接口，成为通用大模型的工具！**

| 场景类别 | 代表性函数接口签名 |
| :--- | :--- |
| **Knowledge access（知识获取）** | `sql_executor(query: str) -> answer: any`、`search_engine(query: str) -> document: str`、`retriever(query: str) -> document: str` |
| **Computation activities（计算活动）** | `calculator(formula: str) -> value: int \| float`、`python_interpreter(program: str) -> result: any`、`worksheet.insert_row(row: list, index: int) -> None` |
| **Interaction w/ the world（现实交互）** | `get_weather(city_name: str) -> weather: str`、`get_location(ip: str) -> location: str`、`calendar.fetch_events(date: str) -> events: list`、`email.verify(address: str) -> result: bool` |
| **Non-textual modalities（非文本模态）** | `cat_image.delete(image_id: str) -> None`、`spotify.play_music(name: str) -> None`、`visual_qa(query: str, image: Image) -> answer: str` |
| **Special-skilled LMs（专长小模型）** | `QA(question: str) -> answer: str`、`translation(text: str, language: str) -> text: str` |

![工具使用五大场景与 Python 风格类型签名](figures/l04_scenarios_of_tool_use.png)
[00:25:42–00:27:15](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=1542) 读图要点：注意所有工具最终都被统一抽象为 `tool_name(arg: type) -> return_type` 的文本接口契约。

#### 两条基础工具调用端到端追踪（本地确定性工具 vs. 远程状态 API）

1. **本地计算器（左侧）**：用户输入 `"What is 17,423 × 892?"` → 模型在内部生成流吐出 `It is ` + 特殊调用串 `calculate(17423 × 892)`（图中红线下划在 `calculate(17423 × 892)` 下方）→ 运行时拦截调用本地计算器 → 返回精确值 **`15,541,316`** → 拼回最终回答 `"It is 15,541,316"`。
2. **远程天气服务（右侧）**：用户输入 `"How is the weather today?"` → 模型生成 `It is ` + `check_weather()`（图中红线下划在 `check_weather()` 下方）→ 调用远程 `weather server` → API 返回 `sunny` → 原地替换（`replace`）→ 最终输出 `"It is sunny today"`。

![基础工具调用全流程追踪：本地计算器 vs. 远程天气服务器](figures/l04_basic_tool_use_traces.png)
[00:27:15–00:28:34](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=1635) 读图要点：两条轨迹都遵循 **`自然语言前缀 → 特殊调用字符串 → 外部执行 → 返回结果替换/续写`** 的最小闭环。

> [!quote] 课堂 Q&A #3–#4 精要（[00:28:34–00:30:47](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=1714)）
> - **Q3（分布式系统老兵拷问：把强类型 IDL 全扔了改传字符串，类型检查和语义版本化怎么办？既不像 `"caller makes right"` 也不像 `"callee makes right"`！）**：
>   *（补充背景：在传统分布式系统里，**IDL（接口定义语言）**用强类型契约锁定接口；跨服务演进时通常遵循 **caller makes right**［调用方负责把参数严格转换成被调方要求的格式/版本］或 **callee makes right**［被调方负责兼容解析不同格式/版本的来参］；而智能体系统里负责拦截调用、校验参数与执行派发的外部代码层通常称为**执行脚手架 / harness**。）*
>   **Diyi Yang**：直面痛点——**现代 LLM 确实严重受困于此**！正因为把函数名和参数交给语言模型用文本字符串生成，模型像幻觉引用一样会**编造非法参数字符串、撞碎外部类型检查**，这是工具调用的头号失效模式之一（将在第 4 章 Gorilla 与第 5 章标准 JSON Schema 中专门解决）。
> - **Q4（模型能不能自己在运行时写一段 Python 代码，现场造一个新工具给自己用？）**：
>   **Diyi Yang**：**可以**（即前沿研究的 *on-the-fly tool generation*），当模型意识到造一个可复用 Python 工具更省事时确实可行；但须警惕两大隐忧：① 现场写出的工具同样自带幻觉与类型/逻辑 Bug；② 许多看似“现场新发明”的工具，往往其实是模型从预训练语料里**死记硬背**出来的旧代码。

### 本章自测

1. 某财务分析智能体要计算一组 12 位精度交易流水乘积，团队内部争论：“既然现在有了强推理模型，我们把推理档位拉满让它自己一步步列竖式算，是不是就不用接 Python 解释器了？”请结合本章的 `o1-mini` 与 Dziri et al. (2023) 实证数据反驳该方案，并用 Wang et al. (2024) 的 **`extend` vs. `facilitate`** 二分法说明这里接入 Python 解释器属于哪一种角色（若同时再接入一个实时汇率 API，又属于哪一种？）。
2. 回顾课堂 Q&A #3 中同学提出的分布式系统难题：当工具接口退化为纯文本字符串时，为什么会出现“既不是调用方保证正确（caller makes right）也不是被调方保证正确（callee makes right）”的窘境？如果只让你在外部执行层（harness）加一道工程兜底，你会怎么处理类型不匹配报错？

### 参考解答

1. **实证反驳与 `extend` / `facilitate` 区分**：
   - **实证反驳**：① 在 Yuntian Deng 的 `o1-mini` 20×20 乘法压测中，强推理模型在 `10×10` 位数准确率已骤降至 `3.8%`，从 **`12×12` 位数起更是 `0.0%` 全灭**；② Dziri et al. (2023) 进一步证明乘法、逻辑谜题与动态规划的零样本准确率都会随问题规模和步数呈悬崖式崩塌。花巨额推理 Token 强迫自回归模型模拟确定性算法既昂贵又几乎必错，必须委派给外部确定性工具。
   - **角色区分**：接入 Python 解释器算 12 位乘积属于 **`facilitate`（提效保准）**（模型理论上在短位数下能一步步试着算，工具把易错长链变成零误差 1 步执行）；接入实时汇率 API 获取当前市场牌价属于 **`extend`（拓展新能力）**（模型权重内根本不存在今天的实时市场状态，不接工具绝对无法获知）。
2. **字符串接口脆弱性与外部兜底**：
   - **窘境成因**：传统强类型 RPC/IDL 靠编译器在调用前静态锁死参数类型与版本契约；而 LLM 生成的是概率性自由文本字符串，可能把 `int` 写成 `"twelve"`、漏掉必填字段或拼错旧版字段名，导致外部被调服务直接报错拒收。
   - **执行层工程兜底**：在执行前增加**强类型 Schema 校验器（如 JSON Schema / Pydantic）**，一旦校验失败不让后端崩溃，而是把清晰的结构化错误信息（指出哪个字段缺了、期望什么类型/枚举值）作为观察结果返回给 LLM 触发下一轮自我修正（这正是第 5 章 Function Calling 与 MCP 标准化 `inputSchema` 的直接动机）。

### 本章小结

实时状态盲区、`o1-mini` 在 `12×12` 乘法归零、Dziri et al. 的跨任务复杂度悬崖共同证明了“把确定性计算、未知知识与现实交互外包给工具”的必然性；在 LLM 视角下，工具是运行在**外部（`externally`）**、以**函数接口（`function interface`）**暴露的程序，承担 `extend` 与 `facilitate` 两大职责。接下来，我们先走进**学习派**：语言模型最初是怎样通过机器学习自己“学会”调用工具的？

---

## 3. 学习派工具调用（上）：Toolformer 自监督过滤与 ToolkenGPT 词元化

把工具调用看作一个机器学习决策问题，模型必须学会四个核心判断：**调用哪个工具（which）、在句子哪个词元位置调（when）、传什么参数（what arguments）、以及怎样把返回结果自然融入后续生成（how to incorporate）**（[00:30:48–00:50:48](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=1848)）。本章深入拆解两条极具开创性的早期“行内触发”学习路线：**Toolformer** 与 **ToolkenGPT**。

### 3.1 Toolformer（Schick et al., 2023）：四项决策与 5 个固定候选工具

Meta 的 **Toolformer** 是让语言模型**“自己教自己用工具”**的里程碑：仅靠每个 API 的**极少量人工示例（a handful of demonstrations）**，无需人工标注大规模工具轨迹，即可自监督微调出懂得在文本流里按需插入 API 调用的模型（[00:31:39–00:34:33](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=1899)）。

课堂展示了 Toolformer 在自然语言生成流中无缝穿插的 4 类典型行内调用（颜色区分工具）：
1. **QA（紫）**：`The New England Journal of Medicine is a registered trademark of [QA("Who is the publisher of The New England Journal of Medicine?") → Massachusetts Medical Society] the MMS.`
2. **Calculator（蓝，讲师红线下划）**：`Out of 1400 participants, 400 (or [Calculator(400 / 1400) → 0.29] 29%) passed the test.`（精确值 $400 / 1400 \approx 0.2857 \to 0.29$，模型顺势接出 `29%`！）
3. **Machine Translation（绿）**：`The name derives from "la tortuga", the Spanish word for [MT("tortuga") → turtle] turtle.`
4. **WikiSearch（珊瑚红）**：`The Brown Act is California's law [WikiSearch("Brown Act") → The Ralph M. Brown Act is an act of the California State Legislature...] that requires legislative bodies...`

![Toolformer 四大核心决策与四类行内 API 调用示例（Schick et al., 2023）](figures/l04_toolformer_intro_examples.png)
[00:31:39–00:33:47](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=1899) 读图要点：细看讲师在第二句下划的三条红线——`Out of 1400 participants, 400` 触发计算器、`[Calculator(400 / 1400)` 发出调用、`→ 0.29]` 返回结果，随后模型才吐出 `29%`。

从规模来看，Toolformer 作为早期探索仅固定支持 **5 个候选工具**：① **Q&A 系统**（`"What other name is Pittsburgh known by?" → "The Steel City"`）、② **搜索引擎**（`"War memorial Flodden" → "[...] Battle of Flodden."`）、③ **计算器**（`3435*235/9 → 89691.67`）、④ **日历**（注意输入为空集 **`∅`**，无须传参即可返回当前日期 `"Thursday, March 10, 2019"`）、⑤ **翻译系统**（葡语 `"Os Melhores Escolas em Jersey" → "The Best Schools in Jersey"`）。

![Toolformer 五个固定候选工具及各自输入输出示例](figures/l04_toolformer_candidate_tools.png)
[00:33:47–00:34:33](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=2027) 读图要点：留意第 4 列日历工具的空输入符号 `∅`——并非所有工具都需要参数。

### 3.2 三步自监督数据增强与损失过滤数学推导

Toolformer 的核心巧思在于：**先拿普通纯文本语料库自动“合成”一份带高质量 API 调用的增强语料库，再在上面做标准语言模型微调（基座为仅 6B 参数的 `GPT-J (6B)`）**（[00:34:33–00:43:13](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=2073)）。以原句 `"Pittsburgh is also known as the Steel City."` 为例，整套流程拆为三步：

![Toolformer 总体方法：三步构造 API 增强数据集并微调 GPT-J (6B)](figures/l04_toolformer_method_pipeline.png)
[00:34:33–00:36:09](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=2073) 读图要点：底部的三步把“无标签纯文本”自动筛选成“只留有用 API 调用的高质量微调样本”，讲师红线下划 `GPT-J` 强调基座之小。

#### Step 1 · 采样候选位置与 API 调用（Sample API Calls）

给定句子 $\mathbf{x} = (x_1, \dots, x_n)$ 和某工具的少样本提示词模板 $P(\mathbf{x})$，逐位置 $i$ 计算基座语言模型 $M$ 在上文 $x_{1:i-1}$ 后紧接着预测调用起始符 `<API>` 的概率（[00:36:09–00:37:18](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=2169)）：

$$p_i = p_M\!\left(\text{<API>} \mid P(\mathbf{x}),\, x_{1:i-1}\right)$$

挑出所有满足阈值 **$p_i > \tau_s$** 的候选位置 $i$，再在每个选中位置以 $[P(\mathbf{x}), x_{1:i-1}, \text{<API>}]$ 为前缀采样至多 $m$ 个候选调用 $c_i^1, \dots, c_i^m$——例如对 `"Pittsburgh is also known as"` 采出 $c_i^1 = \text{What other name is Pittsburgh known by?}$ 和 $c_i^2 = \text{Which country is Pittsburgh in?}$。

![Toolformer 第 1 步：按概率阈值 τ_s 挑选插入位置并采样候选 API 调用](figures/l04_toolformer_step1_sample.png)
[00:36:09–00:37:18](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=2169) 读图要点：右侧浅灰提示框展示了给 LLM 少量示例来提议候选调用的模板，洋红高亮为模型提议插入的 `[QA(...)]`。

#### Step 2 · 外部真实执行（Execute API Calls）

把所有采样出来的候选调用 $c_i^k$ **真正发给外部程序执行**，拿到文本返回 $r_i^k$：如 $r_i^1 = \text{Steel City}$、$r_i^2 = \text{United States}$，拼成行内形式 `[QA("What other name is Pittsburgh known by?") → the Steel City]`（[00:37:18–00:38:00](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=2238)）。

![Toolformer 第 2 步：在模型外部实际执行候选 API 调用获取结果](figures/l04_toolformer_step2_execute.png)
[00:37:18–00:38:00](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=2238) 读图要点：再次印证“外部执行”原则——候选调用不是纸上谈兵，必须真正跑出 $r_i^1, r_i^2$ 才能进入下一步自监督打分。

#### Step 3 · 基于加权交叉熵损失的自监督过滤（Filter API Calls）

没有人工标注，怎么知道 $c_i^1$（问别名 → `Steel City`）有用、而 $c_i^2$（问国家 → `United States`）没用？Toolformer 提出了极其精妙的**未来词元预测降损准则**（[00:38:00–00:41:04](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=2280)）：

先定义在位置 $i$ 处插入前缀片段 $\mathbf{z}$ 后，基座模型 $M$ 预测后续原句词元 $x_{i:n}$ 的**加权交叉熵损失（Weighted Cross-Entropy Loss）**：

$$L_i(\mathbf{z}) = -\sum_{j=i}^{n} w_{j-i} \cdot \log p_M(x_j \mid \mathbf{z},\, x_{1:j-1})$$

其中：
- $x_{i:n}$：插入位置 $i$ 之后原本要预测的真实文本词元序列（如 `"the Steel City."`）；
- $\mathbf{z}$：插入的候选上下文片段（可以是空串 $\varepsilon$、未执行调用 $\mathrm{e}(c_i, \varepsilon)$ 或已执行调用+结果 $\mathrm{e}(c_i, r_i)$；注：原论文公式将条件记作 $(\mathbf{z}, x_{1:j-1})$ 作为简写，实际位置既可前置也可按匹兹堡例句插在 $x_{1:i-1}$ 之后、$x_i$ 之前）；
- $w_{j-i} \ge 0$：随距离 $j-i$ 单调递减的权重系数（讲师红圈标出）——**紧跟在 API 调用后面的词元权重最大，句子很远处的后续词元几乎不计权**，避免远端无关文本淹没工具贡献。

接着比较两项损失，并仅保留**降损幅度不低于阈值 $\tau_f$** 的调用：

$$L_i^+ = L_i\big(\mathrm{e}(c_i, r_i)\big), \qquad L_i^- = \min\!\Big(L_i(\varepsilon),\; L_i\big(\mathrm{e}(c_i, \varepsilon)\big)\Big), \qquad L_i^- - L_i^+ \ge \tau_f$$

**最关键的设计陷阱拆解——为什么 $L_i^-$ 要对两个基线取 $\min$？**
- 基线 A：$L_i(\varepsilon)$（**完全不调 API**）；
- 基线 B：$L_i(\mathrm{e}(c_i, \varepsilon))$（**写了 API 调用文本，但不附带执行结果**）。
- **直觉原因**：光是在上下文里写下一句问题 `[QA("What other name is Pittsburgh known by?") → ?]`，即便压根不执行，这句话本身就会像“思维提示（priming）”一样激活模型记忆、压低后续损失！**取 $\min(L_A, L_B)$ 相当于挑出两个基线里更严苛的那个**，确保只有真正依靠**执行返回结果 $r_i$** 带来额外显著降损的调用才会被留进训练集！

![Toolformer 第 3 步：加权交叉熵损失、双基线 L_i^- 与过滤阈值 τ_f](figures/l04_toolformer_step3_filter.png)
[00:38:00–00:39:54](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=2280) 读图要点：红笔分别下划了 $L_i(\mathbf{z})$、圈出了距离权重 $w_{j-i}$ 与过滤阈值 $\tau_f$；两段黄色高亮清晰标注了 $L_i^+$（完整调用+结果）与 $L_i^-$（不调 vs 不执行双基线取小）的含义。

#### 匹兹堡数值算例与真实正负有用度案例

将上述公式代到 `"Pittsburgh is known as ___ the Steel City."`（设 $L_\bullet(\text{PREFIX}) = -\log p(\text{the Steel City.} \mid \text{PREFIX})$，[00:39:54–00:41:04](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=2394)）：
- **条件 A（无调用）**：$L_A(\text{Pittsburgh is known as}) = \mathbf{2.5}$；
- **条件 B（仅提问未执行）**：$L_B(\text{... [QA("What other name is Pittsburgh known by?") → ?]}) = \mathbf{2.1}$（看！光写提问就把损失压低了 `0.4`，成了**更强基线**！）；
- **条件 C（执行拿到返回 `Steel City`）**：$L_C(\text{... → Steel City]}) = \mathbf{0.8}$；
- **净有用度（Usefulness）**：$\min(L_A, L_B) - L_C = \min(2.5, 2.1) - 0.8 = \mathbf{1.3}$——只要 $1.3 \ge \tau_f$，即保留进微调数据集！

![Toolformer 过滤步骤数值算例：匹兹堡别名调用的 Usefulness = min(2.5, 2.1) - 0.8 = 1.3](figures/l04_toolformer_pittsburgh_example.png)
[00:39:54–00:41:04](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=2394) 读图要点：红圈依次锁定 `2.5`、`2.1`、`0.8` 三个条件损失，下方红线下划净收益 `1.3`。

再看三句真实文本的有用度打分（[00:42:41–00:43:13](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=2561)）：
- **`+2.11`（保留）**：`"The WL will be open on Friday, [Calendar() → Today is Thursday, March 9, 2017.] March 10..."`——日历精确锚定周五就是 3 月 10 日；
- **`+1.59`（保留）**：`"...499 K rather than 735 K which is [Calculator(735 / 499) → 1.47] 1.47 times hotter."`（精确值 `1.4729`，注：原论文例句 `main temperature` 为 `mean` 的原文笔误）；
- **`-1.23`（果断滤除！）**：`"The last time I was with [QA("Who was the last time I was with?") → The Last Time] him..."`——荒谬的提问拉回无关噪音 `The Last Time`，反而**抬高**了预测 `him` 的损失，得分为负！

![Toolformer 真实有用度正负案例对比：+2.11、+1.59（保留）vs. -1.23（滤除）](figures/l04_toolformer_usefulness_scores.png)
[00:42:41–00:43:13](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=2561) 读图要点：负分 `-1.23` 生动证明了基于语言建模降损的过滤如何自动踢掉废话调用。

> [!quote] 课堂 Q&A #5 精要（[00:41:04–00:42:41](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=2464)）
> - **同学问**：因为过滤步骤必须真的向外部服务器发请求、拿返回，万一服务器做缓存或者不可控，这套离线构数据方案健壮吗？
> - **Diyi Yang**：点中软肋——如果构数据时外部 QA 服务器刚好**宕机（down）**，或者参数格式稍错收到报错/假值，整个过滤损失都会直接受损并付出真实代价。“这也正是为什么纯学习派路线未必是最优解，稍后我们将看到范式如何演进。”

### 3.3 Toolformer 实验结果、规模涌现与范式对照

尽管 `Toolformer (6B)` 参数量比 `GPT-3 (175B)` **小了近 30 倍**，但借力外部工具后在 5 大任务族中有 **4 项全面反超 `GPT-3 (175B)`**（在 `Multilingual` 上与同基座 `GPT-J (6B)` 持平，仍远超 `GPT-3`；指标为各任务族平均得分，越高越好，[00:43:13–00:45:31](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=2593)）：

| 任务族 | `GPT-J (6B)`（浅蓝） | **`Toolformer (6B)`**（深蓝） | `GPT-3 (175B)`（橙） | 核心观察 |
| :--- | :---: | :---: | :---: | :--- |
| **Fact Completion** | `18.3` | **`33.3`** | `24.7` | 较同基座 `+15.0`，反超 GPT-3 `+8.6` |
| **Question Answering** | `25.3` | `31.0` | **`39.3`** | 较同基座 `+5.7`，唯一仍低于 175B 参数记忆的项 |
| **Math** | `7.7` | **`37.7`** | `14.7` | 计算器带来 `+30.0` 暴涨，是 GPT-3 的 `2.56×` |
| **Temporal** | `4.0` | **`27.0`** | `1.0` | 日历彻底解锁时间推理，纯闭卷 GPT-3 仅 `1.0` |
| **Multilingual** | `11.0` | `11.0` | `4.0` | 持平 GPT-J，大幅领先 GPT-3 |

![Toolformer (6B) 在五大任务族上对比 GPT-J (6B) 与 GPT-3 (175B)（红弧标出 4 项反超）](figures/l04_toolformer_results_5tasks.png)
[00:43:13–00:44:03](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=2593) 读图要点：讲师用红笔画出 4 条从深蓝柱（Toolformer 6B）指向橙柱（GPT-3 175B）的弧线，凸显“小模型 + 工具”对纯大参数量的不对称碾压。

同时，**参数规模缩放曲线（GPT-2 124M–1.5B 及 GPT-J 6.7B）**揭示了一条关键规律：在左中两图的 `LAMA` 与 `Math` 基准上，当模型参数处于最小两档（`124M / 355M`，GPT-2 Small/Medium）时，启用工具（蓝线 `Toolformer`）与禁用工具（红线 `Toolformer (disabled)`）几乎重合；**自达到 `~775M`（GPT-2 Large）起工具增益显著涌现拉开，并在 `6.7B` 处全面突破紫色 `GPT-3` 虚线！** 而右图 `QA Benchmarks` 上蓝线虽从 `124M` 起就持续领先红线，但直至 `6.7B`（`~31`）仍低于 `GPT-3` 虚线（`~39`），与上表结论严丝合缝。

![GPT-2 / GPT-J 参数规模缩放曲线：LAMA/Math 在 ~775M 处涌现拉开并在 6.7B 反超 GPT-3，QA 全程稳涨但低于 GPT-3](figures/l04_toolformer_scaling_curves.png)
[00:45:08–00:45:31](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=2708) 读图要点：对比左中两图 `124M–355M` 区间的贴合与 `775M–6700M` 区间蓝红线的剧烈张口——基础语言模型必须具备一定底子才能驾驭工具；右图则印证开放域 QA 仍受参数知识体量制约。

> [!quote] 课堂 Q&A #6 精要（[00:44:03–00:45:08](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=2643)）
> - **同学问**：现代智能体系统也是像 Toolformer 这样在输出词元流中途突然切去调工具吗？还是按“回合（turn）”决定先调工具、再在下一回合组织输出？
> - **Diyi Yang**：本讲正是在沿着**历史演进**讲——早期方案（Toolformer / ToolkenGPT）确实是在单条词元生成流里行内触发工具；而**现代智能体系统**（下半场展开）普遍采用**回合制多轮循环**：智能体先判定需调工具、发调用、处理失败重试，形成结构化的多轮工具调用轨迹（trace）。

### 3.4 ToolkenGPT（Hao et al., NeurIPS 2023 / 课件标作 2024）：将工具化作词表“工具词元”与多跳瓶颈

Toolformer 必须微调整个 6B 语言模型，且只支持 5 个工具。**ToolkenGPT** 换了一个极其巧妙的思路：**冻结整个大模型权重不动，把每个工具都当作一个新增的特殊“单词”——称为工具词元（Toolken），只为它们学习极小的嵌入向量矩阵 $W_{\mathcal{T}}$！**（[00:45:31–00:50:48](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=2731)）

#### 统一 Softmax 与五步模式切换循环（长方形花园案例）

在每一步解码预测下一词元 $t_i$ 时，将冻结的常规词表输出矩阵 $W_{\mathcal{V}}$ 与可学习的工具词元矩阵 $W_{\mathcal{T}}$ 纵向拼接，与隐藏状态 $h_{i-1}$ 做点积后统一过 Softmax：

$$P(t_i \mid t_{<i}) = \operatorname{softmax}\!\Big(\big[W_{\mathcal{V}};\, W_{\mathcal{T}}\big] \cdot h_{i-1}\Big)$$

**完整任务轨迹追踪（长方形花园切分问题）**：
- **题目**：John 有一个长 `64 m`、宽 `48 m` 的长方形花园，想切成面积尽可能大的全等正方形，求每块面积？
- **推理模式（Reasoning mode）**：模型先调用 `GCD(64, 48)` 得出最大边长 **`16`**（红线下划），接着续写 `"Therefore, the area is "`；此时左侧 `Token Dist.` 柱状图中蓝色数学工具词元 **`square`** 的概率飙至最高！
- **五步模式切换循环**：① **预测出工具词元**触发模式切换（`mode switch`）→ ② **暂停推理生成**，切入工具模式新提示词 → ③ **工具模式提示词**塞入 `<square>` 的少量 `[tool](args)` 格式示例（`demonstrations`）→ ④ **上下文学习（ICL）自动填参**：`<square>(16)` → ⑤ **外部执行** `square(16) → 256`，把 **`256`** 填回推理模式继续续写！

![ToolkenGPT 原理与长方形花园案例：将工具编码为词表 Toolken 并执行三步模式切换](figures/l04_toolkengpt_garden_example.png)
[00:45:31–00:46:55](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=2731) 读图要点：左侧按颜色分出常规词（灰）、KB 工具词元（橙）、数学工具词元（蓝）与机器人工具词元（粉）；`square` 条形最长触发 `① mode switch → ② call the tool → ③ fill in text`。

![ToolkenGPT 统一 Softmax 公式与五步推理–工具模式切换流水线](figures/l04_toolkengpt_framework.png)
[00:46:55–00:48:03](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=2815) 读图要点：公式清晰体现“不动大模型主干，只在输出头拼接 $W_{\mathcal{T}}$”，并把困难的“何时触发”交给学出来的嵌入，把相对简单的“填参数”交给 ICL。

#### 如何训练工具词元嵌入：序列对齐与 `[N/A]` 掩码损失

给定例句 `s = [the, area, is, 2, 5, 6, square, feet]`（工具结果 `256` 占 3 个 token），构造目标序列 `s' = [the, area, is, [square], [N/A], [N/A], square, feet]`——在**第一个结果 token** 位置放上目标工具词元 `[square]`，其余结果 token 标记为 `[N/A]`，只更新 $W_{\mathcal{T}}$ 最小化掩码交叉熵（[00:48:03–00:48:18](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=2883)）：

$$\mathcal{L}(W_{\mathcal{T}}) = \sum_{(s, s') \in \mathcal{D}} \sum_{i=1}^{N} -\log P(t'_i \mid t_{<i}) \cdot \mathbb{1}\!\left[t'_i \neq \text{N/A}\right]$$

*(延伸解释：注意图上红字 `loss only at toolken positions` 是直观简写——训练时只更新工具词元嵌入矩阵 $W_{\mathcal{T}}$、冻结大模型主干参数；但公式中的 $\mathbb{1}[t'_i \neq \text{N/A}]$ 依然会把普通文本位置保留在损失内充当负样本，从而抑制工具词元在普通语境中误触发，而 `[N/A]` 位置跳过损失是因为多 token 数值一旦触发工具就会由外部直接返回，模型无需自己猜后续数字。)*

![ToolkenGPT 训练目标：结果首 token 对齐 square、后续结果标 N/A 并用指示函数跳过损失](figures/l04_toolkengpt_learning_loss.png)
[00:48:03–00:48:18](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=2883) 读图要点：底行注明训练数据来自带真值工具调用的数据集或合成数据。

#### 实验真相：可扩展至 234 个工具，但多跳（Multi-Hops）全线崩盘

在 `GSM8K-XL`（4 工具）与 `FuncQA`（13 工具）基准上（指标为准确率，越高越好，[00:48:18–00:49:01](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=2898)）：

| 方法 | `GSM8K-XL (4)` | `FuncQA (13)` · **One-Hop（单跳）** | `FuncQA (13)` · **Multi-Hops（多跳）** |
| :--- | :---: | :---: | :---: |
| `0-shot ChatGPT` | `0.17` | `0.55` | `0.09` |
| `CoT` | `0.18` | `0.20` | `0.03` |
| `ReAct` | `0.32` | `0.57` | `0.06` |
| **`ToolkenGPT (Ours)`** | **`0.33`** | **`0.73`** | **`0.15`** |

- **右图工具数缩放（`30 → 60 → 100 → 234` 个知识图谱关系工具）**：纯上下文学习 `ICL`（绿线）随工具增多从 `~0.50` 暴跌至 `~0.08`，而监督训练的 `ToolkenGPT (sup)`（蓝线）在 `234` 个工具下仍稳守 **`~0.93`**！
- **左表红框警报（多跳悬崖）**：单跳表现亮眼（`0.73`），但一到需要**串行连调多个工具的多跳问题（`Multi-Hops`）**，所有方法齐刷刷崩盘（`0.03 / 0.06 / 0.09`，连 `ToolkenGPT` 也仅 **`0.15`**）！

![ToolkenGPT 基准结果：左表红框暴露 Multi-Hops 集体崩盘，右图展示扩展至 234 工具的稳健性](figures/l04_toolkengpt_benchmarks.png)
[00:48:18–00:49:01](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=2898) 读图要点：右图证明“把工具做成词元嵌入”比把 234 个工具塞进 ICL 提示词抗衰减得多；左表红框则引出了紧接着的课堂深度问答。

> [!quote] 课堂 Q&A #7–#8 精要（[00:49:01–00:50:48](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=2941)）
> - **Q7（多跳为什么这么惨？是工具侧的问题还是位置编码问题？）**：
>   **Diyi Yang**：两大主因——① **组合搜索空间爆炸**（每多一跳，候选工具序列组合呈指数级膨胀，这是最主要瓶颈）；② **训练数据极度稀疏**（自然与标注数据里单跳多、多跳连调极少）。
> - **Q8（每天都有新工具冒出来，大模型怎么知道哪些训练时根本没见过的新工具存在、又该选哪一个？）**：
>   **Diyi Yang**：“绝佳问题！10 分钟后我们就会用标准运行时接口（第 5 章）正面回答它。”

### 本章自测

1. 某候选 API 调用在 Toolformer 过滤步骤中测得三项加权交叉熵损失：$L_A(\text{无调用}) = 3.0$，$L_B(\text{写出调用文本但未执行}) = 1.9$，$L_C(\text{执行并拼入结果}) = 1.5$，设定过滤阈值 $\tau_f = 0.6$。
   - 请按 Toolformer 公式计算 $L_i^-$ 与净有用度 `Usefulness`，判断该调用**应当保留还是丢弃**？
   - 如果有人“偷懒”删掉 $L_B$、只拿 $L_A - L_C$ 与 $\tau_f$ 比较，会得出什么错误结论？为什么这一错误会污染训练集？
2. 对比 **Toolformer** 与 **ToolkenGPT**：如果某团队已经有一个冻结的 70B 开源大模型，不想花巨资全量微调主干权重，但需要挂载 **`200` 个内部专用工具**（每个工具均已有少量调用样本），二者中谁更适合？请从“训练参数量、触发方式、参数填充方式”三个维度说明原因，并指出它在遇到“每周新增 10 个未见过的临时外部 API”时会遇到什么根本局限。

### 参考解答

1. **Toolformer 过滤定量判定与双基线意义**：
   - **正确计算**：$L_i^- = \min(L_A, L_B) = \min(3.0, 1.9) = \mathbf{1.9}$；净有用度 $= L_i^- - L_i^+ = 1.9 - 1.5 = \mathbf{0.40}$。因为 $0.40 < \tau_f = 0.6$，**应当丢弃**！
   - **偷懒删掉 $L_B$ 的错误后果**：若只算 $L_A - L_C = 3.0 - 1.5 = 1.50 \ge 0.6$，就会**误判保留**。实际上该调用的 `1.1` 降损纯粹来自“把提问文本本身写进上文带来的语境提示（priming）”，真实执行结果仅额外降了 `0.4` 损失；混入大量这类“执行结果没啥用、光靠文字提示降损”的假正例，会教坏模型在根本不需要外部结果时频繁白跑无效 API。
2. **ToolkenGPT 选型对比与根本局限**：
   - **应选 ToolkenGPT**：① **训练参数极省**——完全冻结 70B 主干权重，只训练 200 行极小的工具词元嵌入矩阵 $W_{\mathcal{T}}$（远比 Toolformer 全量微调主干便宜，且在 234 工具基准上保持 `~0.93` 准确率）；② **触发方式**——在输出头拼接 $[W_{\mathcal{V}}; W_{\mathcal{T}}]$ 通过常规下一步词元 Softmax 选出工具词元；③ **参数填充方式**——触发后暂停推理，切入工具模式用少量示例靠 **ICL（上下文学习）** 自动补全 `[tool](args)`，无需重训主干。
   - **面对每周新增未见外部 API 的局限**：每个新工具都必须在 $W_{\mathcal{T}}$ 里占有一行**提前训练好的嵌入向量**；遇到训练时从未见过的临时新 API，它没有对应的工具词元嵌入，依然必须补收集数据重训新嵌入——无法像第 5 章的运行时 Schema/MCP 那样零训练即插即用。

### 本章小结

Toolformer 用“采样 → 外部执行 → 严苛双基线加权交叉熵过滤（$\min(L_A, L_B) - L_C \ge \tau_f$）”证明了 6B 小模型靠 5 个工具即可在 4/5 任务上逆袭 175B GPT-3（且能力在 ~775M 处涌现）；ToolkenGPT 则冻结大模型主干、把工具变成新增词表嵌入 $W_{\mathcal{T}}$ 配合 ICL 填参，将工具数推高到 234 个，却暴露出多跳组合爆炸（`0.15`）与新工具需重训嵌入的短板。那么，如果要进一步冲向 **1,600 乃至 16,000+ 个真实 API**，学习派还有什么招？下一章看 **ToolLLM 与 Gorilla**。

---

## 4. 学习派工具调用（下）：ToolLLM 与 Gorilla 扩展至海量 API

Toolformer 只有 `5` 个工具，ToolkenGPT 扩到了 `234` 个。现实世界的开放接口动辄上千甚至上万个，全部塞进提示词肯定爆窗，靠手工标轨迹更是天方夜谭。本章拆解学习派冲击超大规模工具库的两大代表作——**ToolLLM（16,000+ RapidAPI）**与 **Gorilla（1,645 ML Hub API + 检索感知训练 + AST 幻觉评测）**（[00:50:48–01:02:34](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=3048)）。

### 4.1 ToolLLM（Qin et al., 2023）：合成轨迹蒸馏与神经 API 检索器

**ToolLLM** 用“真实 API 爬取 + 强模型合成多步解题轨迹 + SFT 蒸馏小模型 + 神经 API 检索器”四件套，把开源模型 `LLaMA` 推向 **`16,000+` 真实 RapidAPI 接口**（[00:50:53–00:56:08](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=3053)）：

1. **离线数据构建与训练（左侧黑色 `Data Construction` 流 + 绿色 `Train` 流）**：
   - **`API Collection`**：从 `RapidAPI` 平台爬取 `16,000+` 真实可用接口（涵盖 6,000+ API 集合下的细粒度端点）；
   - **`Instruction Generation`**：提示 `ChatGPT` 扮演真实用户，结合给定 API 集合自动合成贴近现实的多样化用户指令，并沉淀出 `Instructions & relevant APIs` 训练专用的神经 **`API Retriever`**；
   - **`Solution Path Annotation`**：再让 `ChatGPT` 调用真实 API 尝试求解指令（一个工具失败就尝试另一分支，探索多步决策解题树），产出大规模数据集 **`ToolBench`**；
   - **`SFT` 蒸馏**：用 `ToolBench` 轨迹对开源 `LLaMA` 做监督微调，得到具备大规模多步工具调用能力的 **`ToolLLaMA`**。
2. **在线多轮推理与评测（右侧橙线 `Inference`）**：
   - 用户发出 **`Instruction`** → 神经 **`API Retriever`** 从 16,000+ 接口里粗筛出相关 **`Retrieved APIs`** → **`ToolLLaMA`** 与真实 **`RapidAPI`** 展开 **`× N` 轮迭代调用循环** → 产出 **`Final Answer`** → 交给自动评测框架 **`ToolEval`** 打分。

![ToolLLM 端到端架构：16k+ RapidAPI 爬取、ToolBench 合成、SFT 蒸馏 ToolLLaMA 与 ToolEval 评测](figures/l04_toolllm_pipeline.png)
[00:50:53–00:53:23](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=3053) 读图要点：核心架构启示在于**工具检索器（API Retriever）+ 轨迹蒸馏（SFT）解耦**——先用检索把 16,000 个候选缩成一小撮，再由蒸馏后的 `ToolLLaMA` 执行多轮调用循环。

> [!quote] 课堂 Q&A #9 精要（[00:53:23–00:56:08](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=3203)）
> - **同学问**：现在商业前沿模型为了防蒸馏都**隐藏了内部思考链（disabled thinking traces）**，只给最终输出；那我还能靠前沿模型合成工具轨迹去训我的垂域小模型吗？
> - **Diyi Yang**：先划清概念界线——这**不是** Geoffrey Hinton 经典的知识蒸馏（拟合软标签 logits 概率分布），而是当今的**轨迹 SFT 蒸馏**（在前沿模型的问题解决轨迹上做 SFT）。**哪怕厂商隐藏了内部思考词元，依然完全可以借鉴 ToolLLM 的显式分步提示法**：① 先给前沿模型工具列表，请它扮演用户生成具体查询；② 再把查询和工具列表喂回去，明确要求它在**输出层显式写出“我打算先调什么工具、为什么、怎么用结果”的完整求解步骤**——完全不依赖隐藏思考链，就能分步攒出高质量垂域 SFT 轨迹集。

### 4.2 Gorilla（Patil et al., 2023）：API 幻觉剖析与 1,645 JSON API 构建

工具规模上去之后，一个极其棘手的新问题浮出水面——**工具调用幻觉（Tool-Use Hallucination）与用错库（Wrong Library）**（[00:56:12–00:58:50](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=3372)）。

来看课堂展示的真实对比（Prompt：`"Help me find an API to convert the spoken language in a recorded audio to text using Torch Hub."`）：
- **左 · `GPT-4`（`Hallucinate!`）**：调用了 `torch.hub.load('snakers4/silero-models', 'asr', source='local')`——标粉的两处 `'asr'` 与 `source='local'` **全都是模型凭空捏造出来的模型名与非法参数**！
- **中 · `Claude`（`Wrong library!`）**：把任务误归类为 `Audio-Translation`，绕开用户要求的 Torch Hub，改写成了错误的 `Torchaudio.pipelines.WAV2VEC2_ASR_PIPELINE("audio.wav")`！讲师特别提醒：**当多个 API 名称、功能非常相似时，大模型最容易张冠李戴！**
- **右 · `Gorilla`（`Good to go!`）**：精准生成 `torch.hub.load('snakers4/silero-models', 'silero_sst')`（注：幻灯片严格还原 Gorilla 原论文图 1 的印刷写法 `'silero_sst'`，现实 Silero TorchHub 实际入口名为 `'silero_stt'`）。

![工具调用幻觉与用错库对比：GPT-4 编造参数、Claude 用错库 vs. Gorilla 正确调用](figures/l04_gorilla_hallucination_compare.png)
[00:56:12–00:57:37](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=3372) 读图要点：粉色高亮区直指两类最典型的代码工具错误——一是捏造不存在的符号/参数（幻觉），二是调错了库/类（错误选型）。

#### Gorilla 系统总览与 10 字段 JSON API 数据集

UC Berkeley 推出的 **Gorilla** 专攻三大机器学习模型中心，共收集整理 **`1,645`** 个 API 调用（规模约为 ToolLLM 的 1/10，胜在结构极规整、覆盖详尽）：
- **`94`** 个来自 PyTorch Hub（穷举）；
- **`626`** 个来自 TensorFlow Hub v2（穷举）；
- **`925`** 个来自 HuggingFace Model Hub（各领域 Top 20）；
- 总计 $94 + 626 + 925 = \mathbf{1{,}645}$ 个 API，全部规范化为包含 **10 个结构化字段**的 JSON：`{domain, framework, functionality, api_name, api_call, api_arguments, environment_requirements, example_code, performance, description}`；
- 用 `GPT-4` 配合少样本 Self-Instruct 为每个 API 合成 10 条指令，得到 **`16,450`** 条 `{instruction, API}` 对用于训练 **`Gorilla-7B`**（基于 LLaMA-7B）。

![Gorilla 系统总览：APIBench 1,645 接口构建、16,450 自指令训练与零样本/检索双路推理](figures/l04_gorilla_overview.png)
[00:57:37–00:58:02](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=3457) 读图要点：上行是数据策展与训练，下行展示推理既可走 `Zero-shot` 蓝线直出，也可经 `Information Retriever` 查 `API Database` 后拼入参考文档再生成。

![Gorilla 数据策展细节：三大模型库分布与 10 字段 JSON Schema](figures/l04_gorilla_data_schema.png)
[00:58:02–00:58:50](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=3482) 读图要点：把非结构化网页文档提纯成 10 字段统一 JSON，为后续检索与模型微调打下干净的结构化地基。

### 4.3 检索感知训练（RAT）、AST 子树匹配与帕累托实证

#### 为什么不能只拿“正确检索文档”做指令微调？——检索感知训练（RAT）

讲师在切换至训练细节时抛出了一个极其尖锐的实战陷阱（[00:58:25–01:00:00](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=3505)）：**如果你训练时每次给模型的提示词里放的都是 100% 正确的参考 API 文档，模型就会偷懒学成“无脑复制粘贴机”——上线后只要检索器召回了一篇错误文档，模型就会毫不犹豫地抄出错误 API！**

**检索感知训练（RAT, Retrieval-Aware Training）**的解法直击要害：在指令微调阶段**刻意混入正确检索文档与错误/低质量检索文档**，迫使模型学会自行判断“该相信并利用检索上下文，还是忽略噪音靠自身知识或改调正确接口”，从而对线上低质量检索具备鲁棒性。

观察下图底部的完整推理轨迹：用户输入 `"I want to see some cats dancing in celebration!"` → 可选经 `Information Retriever` 注入参考文档 `StableDiffusionPipeline.from_pretrained (...)` 或走 `Zero-shot` 直连 `GORILLA` → 输出 `API: StableDiffusionPipeline.from_pretrained(stabilityai/stable-diffusion-2-1)` → 执行产出四只星空下跳舞的猫（`Execution Results!`）。讲师特别补充了一句面向当代开发者的成本警语：**终端用户永远只看到最右侧的 `Execution Results!`，但中间那一整套检索、拼提示、合成调用与执行流程，在今天的智能体工程里意味着海量消耗的 Token 与真实美元账单！**

![Gorilla 检索感知训练（RAT）三原则与零样本/检索双路推理轨迹](figures/l04_gorilla_rat_inference.png)
[00:58:50–01:00:00](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=3530) 读图要点：牢记上方三条 RAT 准则——训练期必须混入错误检索样本，才能教会模型“用或忽略（use or ignore）”。

#### AST 子树匹配（AST Sub-Tree Matching）：精准区分“幻觉”与“选错”

怎么自动化评测一段生成的 API 调用代码，既不误杀合法变体，又能精准量化**幻觉率**？（[01:00:00–01:01:26](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=3600)）
- **为什么朴素字符串精确匹配（Exact String Match）不行？** 太脆弱死板——一个版本号后缀（如 `:v0.10.0`）、空格或等价参数顺序变化就会判错，且完全分不清“编造假接口”还是“选错了真接口”。
- **AST 子树匹配解法**：把模型生成的 Python 调用代码（如 `torch.hub.load('pytorch/vision:v0.10.0', 'densenet121', pretrained=True)`）**解析成抽象语法树（AST）**：`torch → hub → load → pytorch/vision → densenet121 → pretrained = True`，然后检验它是否是真实 API 数据库总 AST 树的一个**合法子树（`∈`）**：
  - **命中目标子树（右图橙色高亮路径）**：调用正确；
  - **在整棵 API 数据库 AST 中根本找不到该子树**：确认为**幻觉（Hallucination）**（捏造了不存在的函数、仓库或参数）；
  - **是 API 数据库的合法子树，但命中了别的节点**：确认为**选错节点错误（Error，而非幻觉）**。

![AST 子树匹配评测机制：将生成代码解析为语法树并与真实 API 数据库总树做 ∈ 包含核验](figures/l04_gorilla_ast_matching.png)
[01:00:00–01:01:26](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=3600) 读图要点：左侧红字代码解析为垂直语法链，经中间 `∈` 匹配右侧 `torch → hub → load → repo: pytorch/vision → model: densenet121` 橙色路径（注意解析时剥离了版本号后缀 `:v0.10.0`）。

#### 实证结果：三库准确率与“准确率–幻觉率”帕累托前沿

**表 4-1：三大 ML Hub 配 GPT-Retriever 下的 AST 准确率（%，$\uparrow$ 越高越好，[01:01:26–01:02:06](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=3686)）**

| 模型 | Torch Hub w/ GPT-Retriever | HuggingFace w/ GPT-Retriever | TensorFlow Hub w/ GPT-Retriever |
| :--- | :---: | :---: | :---: |
| `LLAMA`（红） | `14.51` | `10.17` | `15.62` |
| `GPT-3.5`（蓝） | `60.21` | `47.34` | **`65.59`** |
| `GPT-4`（橙） | `59.13` | `44.57` | `43.94` |
| `Claude`（紫） | `60.21` | `41.37` | `55.62` |
| **`Gorilla`（绿）** | **`61.82`** | **`47.45`** | `64.96` |

更抢眼的是下方四幅 **准确性（纵轴 `0–100` $\uparrow$）vs. 幻觉率（横轴 `0–100` $\downarrow$）帕累托前沿散点图**（左上角蓝色箭头标明 **`Better`** 方向）：
- **最左 `0-shot`**：绿色五角星 **`Gorilla`** 一骑绝尘落在左上角（准确率 `~72%`、幻觉率仅 `~7%`），而 `GPT-3.5`（`~36%, ~34%`）、`GPT-4`（`~26%, ~50%`）和 `Claude`（`~12%, ~77%`）全被远远甩在右下高幻觉区！
- **配不同检索器（`BM25 → GPT-Retriever → Oracle Retriever`）**：所有模型逐步向左上角帕累托最优迁移（`Oracle` 下 Gorilla 与 GPT-3.5 均达 `~84%` 准确率、`~3%` 幻觉率），唯有未经微调的基座 `LLAMA` 在三种检索条件下均卡死在低准确（`7%–16%`）、高幻觉（`75%–81%`）的深坑里（零样本 `0-shot` 时更是仅 `~0%` 准确、`~33%` 幻觉）。*（延伸解释：AST 子树匹配是精准量化准确率和幻觉率的**评测尺**，而 Gorilla 的性能跃迁源自 APIBench 合成指令微调与检索感知训练 RAT。）*

![Gorilla 实测结果：三大模型库准确率柱状图与 4 种检索条件下的准确率–幻觉率帕累托散点图](figures/l04_gorilla_pareto_results.png)
[01:01:26–01:02:06](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=3686) 读图要点：紧盯左下 `0-shot` 图的蓝箭头 `Better`——绿星 Gorilla 独自盘踞左上角高准低幻区，直观展示 RAT + 结构化 APIBench 微调的威力。

#### 学习派四大框架六维总对照表

课堂用一张全景表为“学习派工具调用”上半场画下句点（[01:02:06–01:02:34](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=3726)）：

| 对比维度 | `Toolformer` | `ToolkenGPT` | `ToolLLM` | `Gorilla` |
| :--- | :--- | :--- | :--- | :--- |
| **工具调用形态** | 行内文本 | 单个新增词元（Toolken） | ReAct 风格多步轨迹 | 文本、API 调用代码 |
| **训练参数对象** | 全模型（`GPT-J 6B`） | 仅工具词元嵌入 | 全模型（`LLaMA 7B`） | 全模型（`LLaMA 7B`） |
| **监督标签来源** | 自监督损失过滤 | 真值或合成调用 | ChatGPT 解题轨迹 | GPT-4 自指令（Self-Instruct） |
| **如何学“何时调”** | 损失过滤（loss filter） | 工具词元嵌入 | 监督微调（fine-tuning） | 监督微调（fine-tuning） |
| **如何学“传何参”** | 监督微调 | 上下文学习（in-context） | 监督微调 | 监督微调 |
| **支持工具规模** | `5` 个工具 | `234` 个工具 | `16k` 个 API | `1.6k` 个 API |

![学习派四大工具调用框架六维对比总表：Toolformer、ToolkenGPT、ToolLLM、Gorilla](figures/l04_learning_tool_use_summary.png)
[01:02:06–01:02:34](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=3726) 读图要点：横向看最底行“支持工具规模（`Scale`）”——从 `Toolformer (5 tools)`、`ToolkenGPT (234 tools)` 一路跃升至 `ToolLLM (16k APIs)` 与 `Gorilla (1.6k APIs)`，清晰勾勒了学习派突破规模天花板的演进史，也为下一章“彻底跳出逐工具重训”埋下伏笔。

### 本章自测

1. 某团队照搬 Gorilla 思路用内部 `1,200` 个微服务 API 文档微调了一款 7B 工具调用模型。训练时为了图方便，每条样本都在提示词里精确塞入了 100% 正确的目标 API 文档（未做 RAT）。上线后配了一个召回率只有 `75%` 的 BM25 检索器，结果只要检索器召回偏差，模型就大面积生成错误接口。请解释为什么会发生这一退化，如何用 **RAT** 修复；同时假设生成了两条失败代码：① `torch.hub.load('pytorch/vision', 'densenet999')`、② `torch.hub.load('pytorch/vision', 'densenet161')`（用户实际需要 `densenet121`），请用 **AST 子树匹配** 分别定性这两条属于 **Hallucination（幻觉）** 还是 **Error（选错节点）**！
2. 回顾课堂 Q&A #9：一家医疗科技公司想把顶尖闭源商业大模型的工具排查能力迁移到私有 8B 开源模型上，但该商业模型 API 已经隐藏了内部 `<think>` 思考过程，只返回最终文本。请按照 ToolLLM 思路与讲师给出的分步提示策略，设计一个不依赖隐藏思考链的 3 步轨迹蒸馏方案。

### 参考解答

1. **盲抄退化、RAT 修复与 AST 定性**：
   - **退化原因与 RAT 修复**：训练时 100% 喂正确检索文档会让模型学会一条脆弱的捷径——“直接复制提示词里的参考文档”；一旦线上 BM25 有 25% 概率召回错文档，模型就盲目照抄。修复方法即 **RAT（Retrieval-Aware Training）**：在指令微调阶段按比例混入**正确检索文档与故意错误的/干扰检索文档**（乃至无检索的零样本），迫使模型学会甄别检索文档与用户意图是否匹配，低质量时果断忽略检索上下文。
   - **AST 子树匹配定性**：
     - ① `torch.hub.load('pytorch/vision', 'densenet999')` → **`Hallucination（幻觉）`**：在真实 API 数据库总 AST 树中，`repo: pytorch/vision` 下仅有 `densenet121 / 161 / 201`，根本不存在 `densenet999` 节点，整个解析子树 $\notin$ API 数据库树。
     - ② `torch.hub.load('pytorch/vision', 'densenet161')` → **`Error（选错节点，非幻觉）`**：该解析子树确实 $\in$ 真实 API 数据库树（`densenet161` 是真实合法接口），只是没有选对用户需要的 `densenet121` 节点。
2. **不依赖隐藏思考链的 3 步输出级轨迹蒸馏方案**：
   - **Step 1（指令与工具配对合成）**：向商业前沿模型提供本公司整理好的 JSON 格式内部医疗工具库，提示它扮演一线医生/工程师，生成覆盖单跳与多跳场景的真实业务查询（及预期相关工具列表，顺带训练神经 API 检索器）。
   - **Step 2（显式输出级多步轨迹生成）**：把查询与候选工具喂回商业模型（最好接入沙箱/模拟执行环境），在提示词里明确要求模型**在最终可见输出中一步步显式写出**“当前决策依据 → 调用哪个工具及参数 → 读到返回后如何纠错或下一步调用 → 最终答复”，完全无需访问被厂商关闭的隐藏思考链。
   - **Step 3（清洗与 SFT 蒸馏）**：过滤掉执行失败或结果不合规范的轨迹，用高质量的多步工具调用轨迹集对私有 8B 开源模型执行监督微调（SFT），同时配齐神经 API 检索器应对大工具库。

### 本章小结

ToolLLM 用“16k RapidAPI 爬取 + ChatGPT 合成解题树 + API 检索器 + 轨迹 SFT 蒸馏”解决了万级接口扩展，Gorilla 则凭借 10 字段 JSON APIBench、**检索感知训练（RAT）**与 **AST 子树匹配评测**将零样本 7B 模型的准确率与低幻觉率双双推至帕累托前沿。然而，四套学习派框架都逃不开 Q&A #8 抛出的终极追问：**每天都有新 API 上线，难道每次都要重训模型或嵌入吗？**——下一章，迎来全讲最关键的范式大转向。

---

## 5. 范式大转向——标准接口：REST、Function Calling 与 MCP

进入下半场，Diyi Yang 幽默预告“接下来 15 分钟再也不讲复杂数学公式了”，正式完成从“学术/训练视角”向“工业/系统协议视角”的**思维大转向**（[01:02:34–01:15:24](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=3754)）。

### 5.1 为什么需要标准接口：从“改模型适应工具”到“改工具描述适应任意模型”

在 Toolformer、ToolkenGPT 和 Gorilla 构成的学习范式下，每冒出一个新 API 就意味着再跑一轮训练或补训词元嵌入，既昂贵又死板。工业界给出的破局思路恰好反过来（[01:02:34–01:04:27](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=3754)）：

> [!important] 工具调用的根本范式转向
> - **旧范式（左）**：**Change the model to fit the tools**（改模型以适应工具——每个新 API 都要再训一次）；
> - **新范式（右）**：**Change how the tools are described so any model can use them**（改写工具的标准化描述，让任意模型在**运行时**读取 Schema 即可发现并调用，无需逐 API 微调！）。

![范式大转向：从改模型适应工具（左）转向标准化运行时描述让任意模型即插即用（右）](figures/l04_why_standard_interfaces.png)
[01:03:47–01:04:27](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=3827) 读图要点：右侧深红大卡片一句话点破现代工具工程的本质——**运行时 Schema 取代逐 API 微调**。

### 5.2 标准接口三代演进：REST API → Function Calling → MCP

课堂顺带提及社区里一个颇有意思的思潮：既然既有互联网 API 是写给人看的，我们是不是应该把互联网改造成“对智能体友好（agent-friendly）”？顺着这条主线，标准工具接口走过了清晰的**三代演进**（[01:04:27–01:10:09](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=3867)）：

![标准工具接口三代演进：REST API（面向人）→ Function Calling（面向模型）→ MCP（面向生态）](figures/l04_three_generations_interfaces.png)
[01:04:27–01:06:58](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=3867) 读图要点：三张彩色卡片由米黄（REST）→ 浅绿（Function Calling）→ 浅蓝（MCP）逐级抽象；讲师红线下划了 REST 的 URL 请求与 Function Calling 的 JSON 对象，突出契约结构化程度的跃升。

#### 3. REST、函数调用和 MCP 如何接在一起

三代接口并非互相取代，而是沿着“谁读契约、谁做校验与执行、能否跨应用复用”层层衔接：

| 接口代际 | 面向谁（契约读者） | 核心分工与衔接方式 | 主要瓶颈 / 解法 |
| :--- | :--- | :--- | :--- |
| **REST API** | 人类开发者 / 后端适配器 | 实际通过 HTTP 动词读写远端服务数据 | 无机器可读契约，需模型死记 URL 与响应结构 |
| **Function Calling** | 模型与单应用运行时（Harness） | 向模型提供 JSON Schema，模型提议 `name + args`，应用代码校验、派发并回填结果 | Schema 与胶水写死在单应用内，跨应用需 $M\times N$ 重写 |
| **MCP** | 整个 AI 宿主与应用生态 | 宿主通过 1-to-1 Client 向 Server 发 `tools/list` 发现能力并用 `tools/call` 调用（Server 内部仍可包装 REST API） | 写一次跨宿主复用，将集成复杂度压成 $M + N$ |

#### 第一代 · REST API（面向人，Human-facing，[01:06:58–01:07:49](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4018)）

直接通过 HTTP 动词操作远程端点（核心 CRUD 动词：**`GET`** 读、**`POST`** 建、**`PUT`** 改、**`DELETE`** 删；当然还可含 `PATCH` 等），例如：
```http
GET https://api.weather.com/v1/current?city=Stanford
→ 200 {"temp_f": 74, "conditions": "sunny"}
```
- **核心局限**：没有面向机器/模型的标准契约；**模型必须自行知晓或硬啃人类英文文档里的 URL 路径、查询参数名和返回 JSON 结构**，且每个服务鉴权各自为政。

![第一代接口 REST API：HTTP 动词、请求响应示例与必须死记 URL/字段的局限](figures/l04_rest_api_http.png)
[01:06:58–01:07:49](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4018) 读图要点：讲师红圈标出动词 `GET`、红线下划成功状态码 `200`，底部米色横条一针见血点出局限。

#### 第二代 · Function Calling（面向模型，Model-facing，[01:07:49–01:09:18](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4069)）

由 OpenAI 在 **2023 年夏**率先普及并迅速成为全行业标配（顺应了早期提示词工程发现“让 LLM 输出 JSON 比自由文本靠谱得多”的经验）：
- **运行闭环**：开发者先用结构化 **JSON Schema** 描述工具名、自然语言说明、强类型参数及必填项 → 模型不再吐自由文本，而是直接输出带 `name` 与类型化 `arguments` 的结构化 **`tool_call`** → 应用层脚手架（harness）校验参数、派发执行，再把 **`result`** 送回模型。

```json
// Tool Schema（输入给模型）
{ "name": "get_weather",
  "description": "Current weather",
  "parameters": {
    "type": "object",
    "properties": { "city": { "type": "string" } },
    "required": ["city"] } }

// Model Output（模型输出）
{ "tool_call": {
    "name": "get_weather",
    "arguments": { "city": "Stanford" } } }
```

- **核心局限（规模瓶颈）**：这些 JSON Schema 和调度胶水代码全部**写死在各自应用的代码库里**——**为一个 API/应用写好的工具适配，换到另一个应用或模型宿主里就得重写一遍！**（若公司有 $M$ 个 AI 应用对接 $N$ 个工具/数据源，就要维护 $M \times N$ 份重复胶水，呼应 [P01](../01-智能体系统导论/note.md) 的 $M\times N \to M+N$ 集成困境！）

![第二代接口 Function Calling：JSON Schema 定义、结构化 tool_call 输出与跨应用重写局限](figures/l04_function_calling_json.png)
[01:07:49–01:09:18](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4069) 读图要点：左右两框配中间深红箭头展示 `schema → tool_call → result` 契约，底部米色框指出 `a tool written for one API has to be rewritten for the next` 的痛点，顺势引出 MCP。

#### 第三代 · MCP（Model Context Protocol，面向生态，Ecosystem-facing，[01:09:18–01:10:09](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4158)）

**MCP** 在左侧任意 **AI 应用**（聊天界面如 `Claude Desktop / LibreChat`、IDE 编辑器如 `Claude Code / Goose`、其他应用如 `5ire / Superinterface`）与右侧任意 **数据源与工具**（`PostgreSQL / SQLite / GDrive`、`Git / Sentry`、`Slack / Google Maps`）之间，架起了一层**统一的双向标准协议（Bidirectional data flow）**——服务器**写一次即可跨所有宿主应用复用**，把 $M \times N$ 集成复杂度彻底压成 $M + N$！

![第三代接口 Model Context Protocol (MCP) 双向标准化生态枢纽](figures/l04_mcp_hub_overview.png)
[01:09:18–01:10:09](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4158) 读图要点：中间蓝框 `MCP` 充当双向总枢纽，让左侧任意 AI 宿主与右侧任意本地/远程工具解耦互通。

### 5.3 MCP 架构（Host / Client / Server）与 JSON-RPC 2.0 核心原语

#### 三层角色与最常见误解澄清（[01:10:09–01:11:25](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4209)）

1. **MCP Host（宿主应用）**：用户直接打字交互的 AI 应用本身（如 Claude Desktop），负责编排 LLM 并管理多个 MCP Client 实例；
2. **MCP Server（服务端）**：把本地文件系统（`Server A - Local`）、本地数据库（`Server B - Local`）或远程云服务（`Server C - Remote`, 如 Sentry）封装成标准 MCP 能力（tools / resources / prompts）的提供方；
3. **MCP Client（客户端连接对象）**：Host 为每条服务器连接创建的 **1-to-1 专有连接对象（Dedicated connection）**，负责发 `tools/list` 发现能力、转发调用（forward calls）与回传结果。

> [!warning] 讲师重点辟谣：`MCP Client 1–4` 不是 4 个用户！
> 看到图里同一个 Host 下挂着 `MCP Client 1` 到 `MCP Client 4`，初学者常误以为代表 4 个并发用户。Diyi Yang 明确纠偏：**这 4 个 Client 代表同一个应用打开的 4 条独立专有连接！** 留意最右侧——`MCP Client 3` 和 `MCP Client 4` 甚至可以分别维护两条独立连接到同一个远程服务器 `MCP Server C - Remote (Sentry)`。由于这层抽象，Host 压根不需要懂底层数据库方言或专有文件格式，只说 MCP 一种语言即可。

![MCP 三层架构图：Host、4 个 1-to-1 专有连接 Client 与本地/远程 Server](figures/l04_mcp_host_client_server.png)
[01:10:09–01:11:25](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4209) 读图要点：顶部橄榄绿大框为单个 `MCP Host`，内部 4 个 `MCP Client` 各执一条 `Dedicated connection` 分别连向本地文件系统、本地数据库以及（两条连向同一）远程 Sentry 服务器。

#### 两大 JSON-RPC 2.0 协议原语：`tools/list` 与 `tools/call`（[01:11:25–01:13:10](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4285)）

1. **运行时工具发现 `tools/list`（`“你有哪些工具？”`）**：
   彻底正面回答了第 3 章课堂 Q&A #8（“每天冒出新工具模型怎么知道？”）——连接建立后，Client 直接发一条 `jsonrpc: "2.0"` 的 `tools/list` 请求，Server 返回全部可用工具列表，每项自带 `name`、`title`、`description`、强类型 JSON `inputSchema`（如 `units` 限定 `enum: ["metric", "imperial"]`，`required: ["location"]`）乃至缓存时间 `"ttlMs": 300000`（5 分钟）！

```json
// REQUEST
{ "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": { "_meta": { ... } } }

// RESPONSE
{ "id": 2, "result": { "tools": [
  { "name": "weather_current",
    "title": "Weather Information",
    "description": "Current weather for a location",
    "inputSchema": { "type": "object",
      "properties": {
        "location": { "type": "string" },
        "units": { "enum": ["metric", "imperial"] } },
      "required": ["location"] } },
  { "name": "calculator_arithmetic", ... } ],
  "ttlMs": 300000 } }
```

![MCP 运行时工具发现原语 tools/list 的 JSON-RPC 2.0 请求与响应结构](figures/l04_mcp_tools_list.png)
[01:11:25–01:12:05](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4285) 读图要点：有了运行时 `tools/list`，任何新上线的工具只要按 `inputSchema` 自报家门，任意模型立刻能发现并理解用法，零微调成本。

2. **工具执行 `tools/call`（`“用这些参数运行此工具”`）**：
   LLM 选中 `weather_current` 并按 `inputSchema` 填好参数后，Client 发送 `tools/call` 请求（`id: 3`），Server 执行完毕返回标准化的 `content` 数组，由 Host 交回给 LLM 续写：

```json
// REQUEST
{ "jsonrpc": "2.0", "id": 3, "method": "tools/call",
  "params": {
    "name": "weather_current",
    "arguments": { "location": "Stanford", "units": "imperial" },
    "_meta": { ... } } }

// RESPONSE
{ "id": 3, "result": {
    "content": [
      { "type": "text",
        "text": "Current weather in Stanford: 68°F, partly cloudy, wind W 8 mph" }
    ] } }
```

> [!note] 讲师实战定心丸（[01:12:34–01:13:10](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4354)）
> 看到上面满屏大括号的 JSON-RPC 2.0 报文，新手常倒吸凉气：“我写代码时真要手工拼这么多协议样板吗？”**完全不用！** 这只是底层线缆协议（wire protocol）的真实长相；工程开发中由 MCP SDK 与模型框架自动生成和解析，开发者只需写下面这几行高层声明代码即可。

![MCP 工具执行原语 tools/call 的 JSON-RPC 2.0 请求与标准 content 数组返回](figures/l04_mcp_tools_call.png)
[01:12:05–01:12:51](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4325) 读图要点：与前图对称展示 `id: 2`（发现）到 `id: 3`（执行）的完整一轮 JSON-RPC 交互闭环。

### 5.4 工程实战与安全隔离：`FastMCP.from_openapi` 与双边凭据边界

如何用不到 10 行 Python 代码把企业/高校现有的 REST API 封装成标准 MCP Server？课堂以斯坦福课程管理系统（`Course LMS API`）为例给出两步实操（[01:13:10–01:15:24](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4390)）：

#### 第一步：一键将 OpenAPI 规范转为 MCP 工具（并暴露敏感写操作风险）

下面的代码读取 `https://lms.stanford.edu/api/v1/openapi.json` 并调用 `FastMCP.from_openapi`，自动将三条 REST 路由映射为三个 MCP 工具（`GET /assignments → list_assignments`、`GET /submissions → get_submissions`、`POST /grade → post_grade`）：

```python
# 课堂展示代码（未经本机执行，源自 FastMCP OpenAPI 集成示例）
from fastmcp import FastMCP
import httpx

api = httpx.AsyncClient(
    base_url="https://lms.stanford.edu/api/v1")

spec = (await api.get("/openapi.json")).json()

mcp = FastMCP.from_openapi(
    openapi_spec=spec,
    client=api,
    name="Course MCP",
)
# -> list_assignments, get_submissions, post_grade
```

但便利的另一面立刻拉响了安全警报：图中被深红框标出的 **`post_grade`（发布/修改成绩）** 属于高危写操作——任何学生都能搭一个智能体来连这台课程 MCP 服务器，绝不能让所有来访者畅通无阻地调用 `post_grade`！

![FastMCP 一键包装斯坦福课程 LMS OpenAPI 为 MCP 工具（红框警示高危写接口 post_grade）](figures/l04_fastmcp_lms_openapi.png)
[01:13:10–01:14:23](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4390) 读图要点：左侧映射表中 `post_grade` 被深红框重点标出，右侧代码里讲师用红线划出 `base_url` 展示对接存量 REST 服务只需寥寥数行。

#### 第二步：入站 vs. 出站双边鉴权隔离（Inbound vs. Outbound Auth）

正确的安全边界是将 `Course MCP server` 打造成严格的**凭据隔离代理层**，把鉴权切成彼此完全不可见的两跳：
1. **入站鉴权（`inbound · AGENT_TOKEN`，Agent → Course MCP server）**：用 `StaticTokenVerifier` 校验来访智能体的 `AGENT_TOKEN`（例如映射为 `{"client_id": "ta-agent"}`），拦截一切无权限的智能体；
2. **出站鉴权（`outbound · LMS_TOKEN`，Course MCP server → LMS REST API）**：MCP 服务器内部自己在向后端 LMS 发请求时挂载 `Authorization: Bearer <LMS_TOKEN>`。

**铁律级安全保证**：**前端 Agent 永远看不见后端的 `LMS_TOKEN`，后端 LMS 也永远看不见前端的 `AGENT_TOKEN`**——就算前端智能体被提示词注入攻陷，也偷不走后端超级密钥，且所有越权工具调用都会被 MCP 网关硬拦截！

```python
# 课堂展示代码（未经本机执行，源自 FastMCP Token Verification 示例）
import os, httpx
from fastmcp import FastMCP
from fastmcp.server.auth.providers.jwt import StaticTokenVerifier

# outbound: server -> LMS
api = httpx.AsyncClient(
    base_url="https://lms.stanford.edu/api/v1",
    headers={"Authorization":
             f"Bearer {os.environ['LMS_TOKEN']}"})

# inbound: agent -> server
who_may_call = StaticTokenVerifier(tokens={
    os.environ["AGENT_TOKEN"]: {"client_id": "ta-agent"}})

mcp = FastMCP.from_openapi(openapi_spec=spec, client=api,
                           name="Course MCP", auth=who_may_call)
mcp.run(transport="http", port=8001)
```

![MCP 入站（AGENT_TOKEN）与出站（LMS_TOKEN）双边鉴权隔离架构与 FastMCP 代码](figures/l04_mcp_inbound_outbound_auth.png)
[01:14:23–01:15:24](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4463) 读图要点：左侧五层垂直栈清晰将 `Agent` 与 `LMS REST API` 用 `Course MCP server` 居中隔开，上下两条虚线框（红框入站、灰框出站）实现双向密钥不可见。

### 本章自测

1. 某大型企业内部有 `10` 款不同的 AI 助手应用（客服、代码助手、财务审批、IDE 插件等），需要共同接入 `50` 套企业数据源与业务系统。请分别计算采用“逐应用写死 Function Calling 胶水”与“统一封装为 MCP Server”各自需要维护多少份集成接口（定量算出省去多少份）？此外，若其中一个 IDE 助手同时创建了 `MCP Client 1`、`MCP Client 2`、`MCP Client 3` 三个实例，这是否意味着有 3 个程序员在使用该 IDE？
2. 某助教偷懒改造上面的 `Course MCP` 代码：他删掉了 `StaticTokenVerifier`，干脆把后端 `LMS_TOKEN` 直接塞进提示词让 Agent 自己传给后端 REST API，并在 System Prompt 里写了一句“如果对方是学生，请不要调用 `post_grade`”。请从 **MCP 双边凭据隔离** 与 **[P03 第 5 章](../03-检索增强生成/note.md) 提示词注入/权限泄露** 两个角度指出这一改法的两处致命安全漏洞。

### 参考解答

1. **集成复杂度定量对比与 MCP Client 概念辨析**：
   - **维护份数计算**：逐应用 Function Calling 胶水需要 $M \times N = 10 \times 50 = \mathbf{500}$ 份定制适配代码；改用统一 MCP 协议后，10 款应用各自只需实现 1 套 MCP 宿主支持、50 套系统各自只需封装 1 个 MCP Server，总计仅需 $M + N = 10 + 50 = \mathbf{60}$ 份，直接省去 **`440`** 份重复胶水开发与版本同步成本！
   - **`MCP Client 1–3` 含义**：**绝对不是 3 个程序员！** 每个 `MCP Client` 只是单个宿主应用（Host）维护的 **1 条 1-to-1 专有协议连接对象**（例如分别连向本地文件系统 Server、数据库 Server 和远程 Git/Sentry Server，甚至其中两条可指向同一远程服务器的不同会话）。
2. **两处致命安全漏洞**：
   - **破坏入站/出站凭据隔离，直接泄露后端根密钥**：把 `LMS_TOKEN` 放进 Agent 上下文后，任何能与 Agent 对话（或通过提示词注入套话）的攻击者都能把 `LMS_TOKEN` 原样套出，进而绕过智能体直接拿 `curl` 任意篡改全校成绩；标准 MCP 架构必须将 `LMS_TOKEN` 封死在 MCP Server 的出站通道内，让 Agent 仅持有受限的入站 `AGENT_TOKEN`。
   - **用软提示词替代确定性权限门控**：System Prompt 里的“学生别调 `post_grade`”只是概率性自然语言建议，极易被越狱或检索文档里的间接提示词注入突破；必须由 MCP Server 侧的 `StaticTokenVerifier`（及基于 `client_id` / 角色的确定性路由/鉴权中间件）在代码层硬拦截无权调用。

### 本章小结

这一章完成了从“为每个新 API 重训模型”到“运行时标准化协议”的范式大跃迁：**REST API**（面向人）要求模型记忆脆弱 URL 与返回体；**Function Calling**（面向模型）用 JSON Schema 规范了单应用的输入输出契约，却受困于 $M \times N$ 重复适配；**MCP**（面向生态）借 `Host / 1-to-1 Client / Server` 三层抽象与 JSON-RPC 2.0 原语（`tools/list` 运行时发现 + `tools/call` 标准化执行），配合 `FastMCP.from_openapi` 与 **Inbound `AGENT_TOKEN` / Outbound `LMS_TOKEN` 双边隔离**，一举打通跨应用复用与企业级安全门控。最后一章，我们用三大评测基准验收“工具用得究竟好不好”。

---

## 6. 工具调用评测基准：BFCL、ToolBench 与 `τ-bench`

不管是训练出来的模型还是接入了 MCP 的前沿大模型，上线前怎么科学评测它的工具调用能力？课程压轴系统巡礼了当前最核心的三大基准——**BFCL**、**ToolBench** 与 **`τ-bench`**，并着重剖析了一对趋势截然相反的指标：**`pass^k` vs. `pass@k`**（[01:15:24–01:19:15](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4524)）。

### 6.1 BFCL（Berkeley Function-Calling Leaderboard, Patil et al., 2025）

由 Gorilla 原班团队（UC Berkeley）持续维护的 **BFCL** 是当今函数调用评测的行业标尺（[01:15:24–01:16:55](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4524)）。

#### 榜单快照（Nov 2025 Top-5）的三大工程信号

**表 6-1：BFCL Top-5 榜单快照（Nov 2025；准确率均为 `%` 越高越好，Cost 为美元越低越好）**

| 排名 | 总准确率 `Overall Acc` ($\uparrow$) | 模型 | 评测成本 `Cost ($)` ($\downarrow$) | Agentic: Web Search | Agentic: Memory | **Multi Turn（多轮）** | Single Turn: Non-live AST | Single Turn: Live AST |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **`77.47`** | `Claude-Opus-4-5-20251101 (FC)` | `86.55` | `84.5` | `73.76` | **`68.38`** | `88.58` | `79.79` |
| 2 | `73.24` | `Claude-Sonnet-4-5-20250929 (FC)` | `43.73` | `81` | `64.95` | `61.37` | `88.65` | `81.13` |
| 3 | `72.51` | `Gemini-3-Pro-Preview (Prompt)` | `298.47` | `80` | `61.72` | `60.75` | **`90.65`** | **`83.12`** |
| 4 | `72.38` | `GLM-4.6 (FC thinking)` | **`4.64`** | `77.5` | `55.7` | `68` | `87.56` | `80.9` |
| 5 | `69.57` | `Grok-4-1-fast-reasoning (FC)` | `17.26` | `82.5` | `53.98` | `58.87` | `88.27` | `78.46` |

这张快照暗藏两条极具含金量的实务信号：① **单轮容易、多轮依然难**——所有 Top-5 顶尖模型在单轮非实时 AST 上均高达 `87.56%–90.65%`，但一进 **Multi Turn 多轮交互**就集体掉回 **`58.87%–68.38%`**（直落 20–30 个百分点！）；② **巨大的成本–精度帕累托差异**——排名第 4 的 `GLM-4.6 (FC thinking)` 总分 `72.38` 几乎打平第 3 名 `Gemini-3-Pro-Preview`（`72.51`），花费却只有 `$4.64` vs `$298.47`（相差 **`64.3×`**！）。

![BFCL 2025 年 11 月 Top-5 榜单快照：总准确率、评测美元成本及单轮/多轮/智能体分项](figures/l04_bfcl_leaderboard.png)
[01:15:34–01:15:49](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4534) 读图要点：横向对比右侧高分的青色/黄色单轮列与中间绿色多轮列，以及红色 `Cost ($)` 列的数十倍悬殊。

#### 三类评测协议、不相关性拒答与 5,051 题全分类谱系

BFCL 的设计覆盖了从离线语法到多轮状态变更的完整光谱（[01:15:49–01:16:55](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4549)）：
- **三层评测手段**：① **AST 离线评测**（沿袭 Gorilla 子树匹配）；② **真实函数执行评测（Execution）**；③ **多步多轮状态评测（State-based evaluation）**；覆盖 Python、C++、Java、SQL、JS、REST 等多语言。
- **不相关性拒答测试（Irrelevance Detection，讲师红线下划重点强调）**：当提供的全部候选工具都解决不了用户需求时，靠谱的模型必须敢于拒绝/反馈（“无可用工具”），而不是硬着头皮乱调一个无关函数！
- **三大典型用例（下图左侧）**：
  1. **Multiple Functions**（多函数选一；注：讲师口头偶快读为 `"multiplication"`，原图标题为 `Multiple Functions`）：问 `2 + 3`，给 `add(a, b)` 与 `mult(a, b)` → 输出 `add(a=2, b=3)`；
  2. **Parallel Functions**（单轮并行多调）：问 `(2+3) and (4+5)`，给 `add(a, b)` → 并行输出 `add(a=2, b=3), add(a=4, b=5)`；
  3. **Relevance Detection**（相关性/拒答检测）：问 `2 * 3`，却只给 `add(a, b)` → 输出 `Error: request is multiplication; only add is available.`
- **全量 5,051 题旭日图构成（下图右侧）**：
  - `Crowd-Sourced`（蓝，**`2,251`**）：AST `1,351` + 幻觉测度 `900`（其中 Irrelevance `882`）；
  - `Single-Turn`（橙，**`1,700`**）：AST `1,150` + Execute `310` + 幻觉/Irrelevance `240`；
  - `Multi-Turn`（品红，**`800`**）：State & Response Based（Base / Long Context / Miss Func / Miss Param 各 `200`）；
  - `Agentic`（绿，**`300`**）：GraphQL/SQL `100` + Memory `100` + Web Search `100`。

![BFCL 评测方法论与数据集设计（红线下划不相关性拒答测试）](figures/l04_bfcl_methodology.png)
[01:15:49–01:16:39](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4549) 读图要点：红线标出的 `Tests relevance and irrelevance` 直接狙击“工具库里没工具时硬编调用”的顽疾。

![BFCL 三类典型调用场景示例与 5,051 题完整旭日图分类谱系](figures/l04_bfcl_examples_sunburst.png)
[01:16:39–01:16:55](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4599) 读图要点：左侧三列清晰区分选对函数、并行调用与缺工具拒答；右侧三环旭日图一目了然地展示 BFCL 在单轮、众包、多轮缺参/缺工具与智能体四维的题量分布。

### 6.2 ToolBench / ToolLLM 作为超大规模真实 API 基准

讲师简要回扣第 4.1 节的 **ToolBench / ToolLLM（Qin et al., 2023）** 在评测生态中的定位（[01:16:55–01:17:13](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4615)）：依托从 RapidAPI 爬取的 6,000+ 组 / `16,000+` 真实可调 API 端点及配对的人类风格复杂指令，用 `ToolEval` 评测智能体在海量真实开放接口池里检索并完成多轮调用的综合实力（架构详见第 4.1 节图 `ToolLLM`）。

### 6.3 `τ-bench`（Yao et al., 2024）：三方多轮交互、`pass^k` 一致性指标与演进

BFCL 和 ToolBench 仍以“静态用户请求”为主，但真实企业客服和业务助手面对的是**会动态追问、信息给不全、情绪会波动的活生生人类用户**，且必须严守繁琐的**公司领域政策（Domain Policy）**并安全**读写真实数据库**。**`τ-bench`（Tool-Agent-User Interaction）**把评测推进到了三方闭环仿真（[01:17:13–01:19:15](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4633)）！

#### 三方交互架构与 `τ-airline`（`JK9O19`）完整多轮追踪

- **三方角色（左图 `(a)`）**：
  - **Tools & Database**：提供读写接口（`τ-retail` 含 `500` 用户 / `50` 商品 / `1,000` 订单、`7` 写 + `8` 读工具、`115` 任务；`τ-airline` 含 `500` 用户 / `300` 航班 / `2,000` 预订、`6` 写 + `7` 读工具、`50` 任务）；
  - **Agent（系统提示含领域政策）**：如 `当前时间 2024-5-15 15:00:00 EST`、`基础经济舱不可改签`、`基础经济舱预订超 24 小时不可退票`；
  - **Simulated User（由 LLM 扮演的客户）**：手握隐藏需求（如 `mia_li_2017` 想把飞往 LA 的最新航班改到同日 SF；若改不了则要求退票重订）。
- **真实多轮轨迹（右图 `(b)`）**：
  1. `User`：`Change flight`；
  2. `Agent → Tool`（读库）：`get_reservation_details[JK9O19]` → 返回 `{'cabin': 'basic_economy', 'created_at': '20240514-1800', ...}`（**注意算时间差**：距 `2024-05-15 15:00` 仅过去 **`21` 小时 `< 24` 小时**，符合免费退票窗口！）；
  3. `Agent → User`（严守政策并主动给方案）：`"JK9O19 is basic economy and cannot be changed. But since it is within 24h, I can cancel it and book a new one. Do you want me to do it?"`；
  4. `User`：`Oh... In that case just cancel it`；
  5. `Agent → Tool`（写库）：`cancel_reservation[JK9O19]` → 返回 `{..., 'status': 'cancelled'}`——最终通过直接核验数据库终态客观判分！

![τ-bench 三方交互设置（工具/策略智能体/模拟用户）与 τ-airline JK9O19 完整多轮轨迹](figures/l04_tau_bench_setup_trace.png)
[01:17:13–01:17:42](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4633) 读图要点：左图展示工具数据库、领域政策约束与模拟用户三方双向交互；右图完整示范了“读库核查政策 → 向用户确认 → 写库变更状态”的真实业务闭环。

#### 压轴核心洞察：为什么 `pass^k`（"pass hat k"）比 `pass@k` 更真实？

在代码生成或检索任务里，大家习惯用 **`pass@k`**（从 $n$ 次独立运行里抽 $k$ 次，**至少有 1 次成功**的概率）。但 Diyi Yang 用一句直击痛点的生活常识打破了滤镜（[01:17:42–01:18:36](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4662)）：**“现实里的客户绝不会连续重试你的智能体 8 次，只因为有 1 次蒙对了就满意——只要第一次出错，客户就已经发火走人了！”**

因此 `τ-bench` 提出了衡量**可靠性与一致性（Reliability & Consistency）**的 **`pass^k`**：给定某任务独立跑 $n$ 次试验其中有 $c$ 次成功，随机抽取 $k$ 次试验**全部成功**的概率：

$$\text{pass}^{\wedge} k = \mathbb{E}_{\text{task}}\!\left[\frac{\binom{c}{k}}{\binom{n}{k}}\right] \qquad \text{vs.} \qquad \text{pass}@k = 1 - \mathbb{E}_{\text{task}}\!\left[\frac{\binom{n-c}{k}}{\binom{n}{k}}\right]$$

其中：
- $n$：每个任务独立重复采样的总试验次数（正整数）；
- $c$：在这 $n$ 次试验中最终数据库状态核验完全通过的次数（$0 \le c \le n$）；
- $k$：评估窗口抽样次数（$1 \le k \le n$；当 $k=1$ 时两式完全等价，均为 $c/n$；当 $c < k$ 时 $\binom{c}{k}=0$）。

> [!note] 补充示例：同一个 70% 成功率智能体，`pass@k` 与 `pass^k` 如何走出截然相反的世界？
> 设某任务测试 $n=10$ 次、成功 $c=7$ 次（单次成功率 `70%`），代入无放回组合数公式可得：
> - **$k=1$**：$\text{pass}^{\wedge}1 = \mathbf{70.00\%}$，$\text{pass}@1 = \mathbf{70.00\%}$（起点重合）；
> - **$k=2$**：$\text{pass}^{\wedge}2 = \frac{\binom{7}{2}}{\binom{10}{2}} = \frac{21}{45} = \mathbf{46.67\%}$，而 $\text{pass}@2 = 1 - \frac{\binom{3}{2}}{\binom{10}{2}} = \mathbf{93.33\%}$；
> - **$k=4$**：$\text{pass}^{\wedge}4 = \frac{\binom{7}{4}}{\binom{10}{4}} = \frac{35}{210} = \mathbf{16.67\%}$，而因失败次数仅 3 次，任意抽 4 次必中至少 1 次，$\text{pass}@4 = \mathbf{100.00\%}$！
> - **$k=8$**：$\text{pass}^{\wedge}8 = \mathbf{0.00\%}$，而 $\text{pass}@8 = \mathbf{100.00\%}$！

![pass^k（全成功一致性）与 pass@k（至少成功一次）双公式对比及 τ-retail / τ-airline 规模表](figures/l04_tau_bench_pass_hat_k.png)
[01:17:42–01:18:36](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4662) 读图要点：把两个无放回组合抽样（超几何分布）概率公式并排对照，瞬间看懂为何 `pass^k` 对生产可靠性施加严苛惩罚。

#### `τ-bench` 三联实证结果与 2024–2026 演进时间线

**表 6-2：`τ-bench` `pass^1` 各模型表现（%，$\uparrow$ 越高越好；除 Llama-3 用 text-ReAct 外其余均用 Function Calling；`avg` 为两领域等权均值，[01:18:36–01:18:52](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4716)）**

| 模型 | `τ-retail` | `τ-airline` | 领域均值 `avg` | 模型 | `τ-retail` | `τ-airline` | 领域均值 `avg` |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **`gpt-4o`** | **`61.2`** | **`35.2`** | **`48.2`** | `claude-3-haiku` | `19.0` | `14.4` | `16.7` |
| `gpt-4-turbo` | `57.7` | `32.4` | `45.1` | `gemini-1.5-pro` | `21.7` | `14.0` | `17.9` |
| `gpt-4-32k` | `56.5` | `33.0` | `44.8` | `gemini-1.5-flash` | `17.4` | `26.0` | `21.7` |
| `gpt-3.5-turbo` | `20.0` | `10.8` | `15.4` | `mistral-large` | `30.7` | `22.4` | `26.6` |
| `claude-3-opus` | `44.2` | `34.7` | `39.5` | `mixtral-8x22b` | `17.7` | `31.6` | `24.7` |
| `claude-3-sonnet` | `26.3` | `27.6` | `27.0` | `meta-llama-3-70B` | `14.8` | `14.4` | `14.6` |

右侧两幅核心图表更是发人深省：
1. **右上 Figure 3（`τ-retail` 上方法对比）**：原生结构化 **Function Calling（`FC`，青绿柱）在全部 4 款模型上全面碾压纯文本 `ReAct`（珊瑚橙）与 `Act`（紫蓝）**（如 `gpt-4o`：`FC ~61% > ReAct ~53% > Act ~40%`），用硬数据坐实了第 5 章“标准接口胜过自由文本”的工程价值！
2. **右下 Figure 4（反向大喇叭口：`pass^k` 实线 vs. `pass@k` 虚线）**：讲师压轴重点警示——随试验次数 $k$ 增大，四大主力模型（`gpt-4o / gpt-4-turbo / gpt-4-32k / claude-3-opus`）的虚线 `pass@k` 在 $k=8$ 一路高歌猛进至 `85%–90%`（`gpt-3.5-turbo` 亦升至 `~45%`），`gpt-4-turbo` 延至 $k=32$ 更逼近 **`~95%`**；而同一批试验的实线 **`pass^k` 却同步崩塌**（`gpt-4o` 从 `~61%` 跌到 $k=8$ 的 `~25%`，`gpt-4-turbo` 在 $k=32$ 跌到仅 **`~5%`**）！**同一批试验、同一个模型，换一把评测尺子在 $k=32$ 处就能差出近 19 倍！**

![τ-bench 三联实验结果：Table 2 各模型 pass^1、Figure 3 FC 胜过 ReAct/Act、Figure 4 pass^k 与 pass@k 反向剪刀差](figures/l04_tau_bench_results.png)
[01:18:36–01:18:52](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4716) 读图要点：盯住右下角 Figure 4 的“向上虚线（`pass@k`）”与“向下实线（`pass^k`）”剪刀差——这正是为什么企业部署智能体绝不能拿 `pass@k` 报喜不报忧。

最后，讲师用 2024–2026 的 **`τ-bench` 演进时间线**勾勒了工具调用评测的前沿风向（[01:18:52–01:19:04](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4732)）：
- **`τ-bench`（2024.06）**：初版 Retail + Airline 三方交互与 `pass^k`；
- **`τ²-bench`（2025.06）**：引入**双边控制（Dual Control）**（用户也能操作世界，智能体需引导用户完成只有用户能做的步骤），新增 **Telecom（电信）** 域；
- **`Task audit & fixes`（2026.02）**：审计修复 Retail/Airline 中 `50+` 个存在歧义指令或不可能约束的基准题目；
- **`τ-knowledge`（2026.03）**：知识密集型任务，结合约 `~700` 篇真实文档检索与政策执行，新增 **Banking（银行）** 域；
- **`τ-voice`（2026.03）**：覆盖全部四大域的**全双工实时语音**评测，直接面对打断、口音与背景噪音！（注：右上三项紫色小徽标上的上标数字因原片像素极小无法完全辨清，记为 `τ²/³-BENCH` 系列扩展。）

![τ-bench 2024–2026 演进时间线：双边控制 τ²-bench、任务审计、τ-knowledge 与全双工语音 τ-voice](figures/l04_tau_bench_evolution.png)
[01:18:52–01:19:04](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4732) 读图要点：从下往上按时间倒序阅读，可见工具评测正从“单向文本调 API”全面迈向“双边控制 + 知识库检索 + 全双工实时语音”。

### 本章自测

1. 某团队在两个客服任务上各自独立运行了 $n = 8$ 次测试：任务 1 成功了 $c_1 = 6$ 次，任务 2 成功了 $c_2 = 4$ 次。请分别计算两个任务的均值指标 **`pass^1`、`pass@1`、`pass^4`、`pass@4`**（写出精确分数与四位小数）。如果你是客服总监，拿到的汇报里只写了 `pass@4`，为什么这会给你带来灾难性的上线误判？
2. 对比 **BFCL** 与 **`τ-bench`** 的设计差异：假设你的金融客服智能体在 BFCL 的 `Single Turn: Non-live AST` 上拿了 `90%` 高分，却在真实线上被投诉“用户没给订单号就瞎改数据库，而且违背了 24 小时退款政策”。请指出单靠 BFCL 单轮 AST 评测漏掉了哪三个关键能力维度，并说明应分别补测 BFCL 或 `τ-bench` 中的哪些子项。

### 参考解答

1. **精确二项组合计算与上线误判分析**：
   - 分母 $\binom{8}{4} = \frac{8\times 7\times 6\times 5}{24} = 70$。
   - **当 $k=1$ 时**：任务 1 得 $6/8 = 0.75$，任务 2 得 $4/8 = 0.50$；两项均值 **`pass^1` = `pass@1` = `(0.75 + 0.50) / 2 = 0.6250`（`62.50%`）**。
   - **当 $k=4$ 时的 `pass^4`（全成功一致性）**：
     - 任务 1：$\binom{6}{4} / 70 = 15 / 70 \approx 0.2143$；
     - 任务 2：$\binom{4}{4} / 70 = 1 / 70 \approx 0.0143$；
     - 两任务均值：$\text{pass}^{\wedge}4 = \frac{15 + 1}{2 \times 70} = \frac{16}{140} \approx \mathbf{0.1143}$（仅 **`11.43%`**！）。
   - **当 $k=4$ 时的 `pass@4`（至少成功一次）**：
     - 任务 1：失败仅 $8-6=2 < 4$ 次，故 $\binom{2}{4}=0$，$\text{pass}@4 = 1 - 0 = 1.0000$；
     - 任务 2：失败 $8-4=4$ 次，$\text{pass}@4 = 1 - \binom{4}{4}/70 = 69/70 \approx 0.9857$；
     - 两任务均值：$\text{pass}@4 = \frac{1 + 69/70}{2} = \frac{139}{140} \approx \mathbf{0.9929}$（高达 **`99.29%`**！）。
   - **误判风险**：单看 `pass@4 = 99.29%` 会以为系统已经“接近完美”，而真实客户一次出错就会流失；`pass^4 = 11.43%` 残酷揭示了连续服务 4 次全不出错的概率连一成二都不到，绝不能盲目全量上线！
2. **BFCL 单轮 AST 盲区与补测方案**：
   - **漏掉的三个关键维度**：① **缺参追问与缺工具拒答能力**（单轮 AST 默认提示里参数和函数齐备）；② **多轮动态人机交互与政策合规推理**（如先读库验 24 小时窗口再向用户二次确认，而不是盲目写库）；③ **真实数据库终态变更验证与跨轮一致性**（单轮 AST 只验单条函数语法像不像，不验真实写库副作用和重复一致性）。
   - **补测子项**：在 **BFCL** 中补测 `Multi-Turn`（尤其是 `Miss Func`、`Miss Param` 状态评估）与 `Hallucination / Irrelevance Detection`；在 **`τ-bench`**（及 `τ-knowledge`）中补测带真实领域政策与模拟用户的多轮读写库仿真，并以 **`pass^k`** 验收一致性。

### 本章小结

工具调用评测已完成从“静态单轮语法像不像”到“动态多轮靠不靠谱”的三级跳：**BFCL** 用 AST / 执行 / 多轮状态与不相关性拒答把脉基础函数调用能力（Nov 2025 榜单清晰暴露单轮 `~89%` vs 多轮 `~60–68%` 的剪刀差与数十倍成本差）；**ToolBench** 压测 16k 真实开放 API 规模；**`τ-bench`** 借助工具–政策智能体–模拟用户闭环和 **`pass^k`** 一致性指标撕开 `pass@k` 的乐观假象，并持续向双边控制、知识库检索与全双工语音演进。

---

## 总结与延伸

### 1. 讲者结课收束与课程承接（[01:19:04–01:19:15](https://www.bilibili.com/video/BV19oWg67EKK/?p=4&t=4744)）

Diyi Yang 在课程结尾串起了整场 79 分钟的知识闭环：从补全 RAG 阅读侧失效（中间迷失、引用幻觉、大海捞针）出发，顺势把“检索”纳入更宏大的“工具调用”版图，依次走过“为什么需要工具 → 学习派（Toolformer / ToolkenGPT / ToolLLM / Gorilla）→ 标准协议派（REST / Function Calling / MCP + 双边鉴权）→ 评测基准（BFCL / ToolBench / `τ-bench` 与 `pass^k`）”，指出工具调用的常见失效模式（选错工具、幻觉参数、越权写库、多轮不一致）将在下一讲的智能体框架编排与后续安全、评测专题中持续深化。

### 2. 全讲设计决策因果全景图（延伸解释）

以下流程图为梳理全讲六章逻辑脉络而绘制的**补充示意图**（非原片画面）：

```mermaid
flowchart TD
    A["P03→P04 承接：RAG 阅读侧深层失效\n中间迷失 U 形谷 / 引用精确率 74.5% / 大海捞针长窗退化\n+ 纯 LLM 三盲区（算不准 o1-mini 12×12=0% / 没见过 / 触不到）"] --> B["工具定义（Wang+ 2024）\n外部执行 externally + 文本函数接口 function interface\nextend（拓展能力）vs. facilitate（提效保准）"]
    B --> C["路线一 · 学习派（改模型适应工具）"]
    C --> C1["行内触发小规模\nToolformer (5工具, 双基线加权交叉熵过滤)\nToolkenGPT (234工具, 冻结主干学 W_T + ICL 填参, 多跳 0.15 瓶颈)"]
    C --> C2["海量 API 扩展\nToolLLM (16k RapidAPI, API Retriever + 轨迹 SFT 蒸馏)\nGorilla (1.6k ML Hub, RAT 防盲抄 + AST 子树匹配防幻觉)"]
    C --> D["痛点：每天冒出新 API，不能逐个重训模型！"]
    D --> E["路线二 · 标准接口派（改工具描述让任意模型运行时即插即用）"]
    E --> E1["REST API（面向人）→ Function Calling（面向模型，M×N 胶水）\n→ MCP（面向生态，M+N 双向枢纽）"]
    E1 --> E2["MCP 落地与安全边界\nHost / 1-to-1 Client / Server + JSON-RPC (tools/list & tools/call)\nFastMCP.from_openapi + Inbound AGENT_TOKEN / Outbound LMS_TOKEN 双边隔离"]
    E2 --> F["工具评测三支柱\nBFCL（AST/执行/多轮状态/不相关拒答）· ToolBench（16k API）\nτ-bench（工具-策略-用户闭环 + pass^k 一致性揭穿 pass@k 假象）"]
```

### 3. 贯穿本讲的综合应用题

> **场景**：你为一家金融科技公司设计一套“跨系统客户工单与退费处理智能体”，需让公司内部 **`5` 款 AI 应用**（网页客服、App 助手、内部工单台、坐席辅助、语音助手）同时安全对接 **`20` 套后端微服务**（含只读查询类如 `get_order`、`search_policy`，以及高危写操作如 `issue_refund`、`cancel_subscription`）。请综合运用全讲六章知识完成以下四步系统架构与验收方案：
>
> 1. **为何必须工具化而非纯长上下文 + RAG**：公司曾尝试把全部退费规则（`95K` tokens）和近一年交易流水塞进 128K 上下文让强推理模型直接心算违约金（涉及 10 位高精度小数利率连乘），再附带自生成引用链接答复客户。请引用本讲至少三组定量实证（大海捞针、引用评测、`o1-mini` / Dziri 算术复杂度）指出该方案必败的原因。
> 2. **协议选型与双边安全边界设计**：为什么这里应选 **MCP** 而不是逐应用手写 Function Calling 胶水（算出 $M \times N$ vs $M + N$ 维护份数对比）？请参照第 5.4 节 `FastMCP` 课程 LMS 案例，设计一套保护高危接口 `issue_refund` 的 **Inbound vs. Outbound 鉴权隔离架构**，说明两个 Token 分别放在哪一跳、谁绝对不能看到谁。
> 3. **防幻觉、防盲抄与不相关拒答**：面对 `20` 套微服务下的上百个端点（很多名字极其相近，如 `refund_order` vs `refund_shipping`），如何结合 **Gorilla 的 RAT 思路 / AST 离线检查** 与 **BFCL 的 Irrelevance Detection** 防止模型在召回错工具文档时盲抄，或在用户提出不支持的操作（如“帮我改央行基准利率”）时乱调接口？
> 4. **上线前可靠性定量验收（`τ-bench` 思路）**：假设上线门槛定为“真实多轮政策仿真下，连续 4 次服务全对的概率 **`pass^4 ≥ 80%`**”。若某候选模型在测试集上单任务独立跑 $n=10$ 次、成功 $c=8$ 次（单次成功率 `80%`），请算出它的 `pass@4` 与 `pass^4` 并判定是否达标；若要满足 `pass^4 ≥ 80%`，大致倒推该模型的单次成功率至少得做到多高（近似按 $p^4 \ge 0.80$ 估算）？

### 综合应用参考解答

1. **三组定量实证直击纯长上下文心算方案必败根因**：
   - **长上下文“中间迷失”与大海捞针失守**：即便对 `GPT-4 128K`，一旦上下文超过 `73K` 并在 `100K–128K` 的 `10%–50%` 深度埋藏关键条款，检索准确率就多次跌至 `0%`；同时 Liu+ (2023) 证明阅读器在 `10–20` 篇文档后即早早饱和，塞入 `95K` 规则极易漏读关键例外条款。
   - **高精度多步算术必然崩盘**：`o1-mini` 20×20 乘法热力图显示 `10×10` 位数准确率已跌至 `3.8%`、`12×12` 彻底归 `0.0%`；Dziri et al. (2023) 同样证明多步组合计算零样本必崩。违约金精确利率连乘必须委派给确定性计算器/代码工具（`facilitate`）。
   - **自生成引用高度不可信**：Liu et al. (2023) 四款生成式引擎评测显示，主观流畅度 `4.48/5` 时客观引用精确率均值仅 `74.5%`（约 1/4 错引）、召回率仅 `51.5%`，金融退费场景必须对引用的条款原文做确定性回查核验。
2. **MCP 维护降维与 `issue_refund` 双边鉴权隔离**：
   - **集成降维**：逐应用手写 Function Calling 胶水需要 $M \times N = 5 \times 20 = \mathbf{100}$ 份集成代码；统一改为 **MCP** 协议后只需维护 $M + N = 5 + 20 = \mathbf{25}$ 份（5 个宿主支持 + 20 个 MCP Server，直接砍掉 **`75`** 份重复胶水），新接口上线通过 `tools/list` 运行时自动发现。
   - **双边鉴权隔离架构**：将 20 套微服务通过 `FastMCP.from_openapi`（或自定义 MCP Server）封装后，在 `Agent ↔ MCP Server` 之间建立 **Inbound 鉴权**（校验 `AGENT_TOKEN` 并映射到细粒度角色如 `readonly-support-agent` vs `refund-supervisor-agent`，代码层硬性拦截无权角色对 `issue_refund` 的 `tools/call`）；在 `MCP Server ↔ 后端微服务` 之间建立 **Outbound 鉴权**（由 MCP Server 内部注入 `Authorization: Bearer <BACKEND_SERVICE_TOKEN>`）。**前端 Agent 永远看不到后端 `BACKEND_SERVICE_TOKEN`，后端服务也永远看不到前端 `AGENT_TOKEN`**，且建议把大额 `issue_refund` 叠加人工确认门控。
3. **防幻觉、防盲抄与不相关拒答防线**：
   - **上线前 AST 静态检查与多轮校验**：像 Gorilla / BFCL 一样，把离线回归集上模型生成的调用解析为 **AST** 与真实 OpenAPI/MCP `inputSchema` 总树做子树包含核验（区分“编造假参数幻觉”与“把 `refund_order` 调成 `refund_shipping` 的选错节点”），并在线上执行层做严格 JSON Schema 强校验，报错则回传清晰字段错误供自我修正。
   - **防盲抄（RAT 思路）**：如果微服务端点过多需先经工具检索器粗筛 Top-$k$ `tools/list` 注入上下文，无论微调开源模型还是编写系统提示词/评测用例，都应刻意加入**错误/相似干扰工具文档样本**测试模型能否忽略错误工具而非盲抄。
   - **不相关拒答（BFCL Irrelevance）**：专门构造如“帮我改央行基准利率”等库内无对应工具的负向用例纳入回归测试，验证模型严格输出拒答/提示缺少能力而非胡乱触发 `issue_refund`。
4. **可靠性定量验收与单次成功率倒推**：
   - **候选模型（$n=10, c=8$）核算**：失败次数仅 $n-c = 2 < 4$，故 $\binom{2}{4}=0$，**`pass@4 = 100.00%`**（极具欺骗性！）；但 **`pass^4` 仅有 $\frac{\binom{8}{4}}{\binom{10}{4}} = \frac{70}{210} = \frac{1}{3} \approx \mathbf{33.33\%}$**，仍远低于 `80%` 上线红线，**坚决不予放行**！
   - **单次成功率下限倒推（补充推导）**：按独立同分布近似 $p^4 \ge 0.80$ 求解，得 $p \ge 0.80^{1/4} \approx \mathbf{0.9457}$（即单次多轮端到端成功率至少必须做到 **`94.6%` 以上**，连续 4 次全对的概率才能守住 `80%`！）。这也直观解释了为何必须像 `τ-bench` Figure 3 显示的那样优先采用原生结构化 **Function Calling / MCP**（显著优于纯文本 `ReAct`），并辅以强 Schema 校验、领域政策硬断言与高危写操作人工审批。

### 4. 高频术语与按疑问快速回查导航

| 术语 / 核心疑问 | 首次用它解决的问题 | 极易混淆对象 | 正文定位 |
| :--- | :--- | :--- | :--- |
| **Lost in the Middle & 大海捞针** | 揭露多文档中段 U 形失守与 `10–20` 篇阅读器饱和 | 误以为支持 128K/200K 窗口就等于全位置检索准确 | [第 1.2 & 1.4 节](#1.2%20“中间迷失”U%20形曲线与召回–阅读饱和鸿沟（Liu%20et%20al.,%202023）) |
| **Citation Precision / Recall** | 量化 RAG 引用真实性（均值 `74.5% / 51.5%`，NeurIPS/ICLR 警示） | 误以为高流畅度（`4.5/5`）和可点击链接代表有据可查 | [第 1.3 节](#1.3%20引用幻觉机制、四引擎定量拆穿与学术界冲击) |
| **`extend` vs. `facilitate`** | 区分工具拓展新能力（读时间/实时状态）与提效保准（算术/DP） | 把两种工具角色混为一谈，或指望强推理模型取代确定性计算器 | [第 2.1–2.2 节](#2.2%20盲区–能力九项对照与“工具”的精确定义) |
| **Toolformer 双基线过滤 $L_i^-$** | 用 $\min(L_A, L_B) - L_C \ge \tau_f$ 剥离仅靠提问语境带来的伪降损 | 漏掉未执行基线 $L_B$，错把结果无用的调用留进训练集 | [第 3.2 节](#3.2%20三步自监督数据增强与损失过滤数学推导) |
| **ToolkenGPT & `W_T` 词元化** | 冻结大模型、只学工具词元嵌入 + ICL 填参，扩至 234 工具 | 忽视其 Multi-Hops 崩盘（`0.15`）与新工具仍需重训嵌入的短板 | [第 3.4 节](#3.4%20ToolkenGPT（Hao%20et%20al.,%20NeurIPS%202023%20/%20课件标作%202024）：将工具化作词表“工具词元”与多跳瓶颈) |
| **ToolLLM & 轨迹 SFT 蒸馏** | 爬 16k+ RapidAPI + 合成解题树 + API 检索器蒸馏 `ToolLLaMA` | 混淆经典 Hinton 软标签蒸馏与输出级分步轨迹 SFT 蒸馏 | [第 4.1 节](#4.1%20ToolLLM（Qin%20et%20al.,%202023）：合成轨迹蒸馏与神经%20API%20检索器) |
| **Gorilla RAT & AST 子树匹配** | 混入错检索文档防盲抄；用 AST `∈` 区分“幻觉”与“选错节点” | 只喂正确检索文档训练；用死板精确字符串匹配评 API 代码 | [第 4.3 节](#4.3%20检索感知训练（RAT）、AST%20子树匹配与帕累托实证) |
| **REST → FC → MCP** | 从面向人（URL）→ 面向模型（JSON Schema）→ 面向生态（$M+N$ 枢纽） | 误以为 Function Calling 写完工具后能零改动跨应用复用 | [第 5.2 节](#5.2%20标准接口三代演进：REST%20API%20→%20Function%20Calling%20→%20MCP) |
| **MCP Host / Client / Server** | 明确 Client 是 Host 内的 1-to-1 专有连接对象 + `tools/list & call` | 把图中 `MCP Client 1–4` 误解为 4 个并发人类用户 | [第 5.3 节](#5.3%20MCP%20架构（Host%20/%20Client%20/%20Server）与%20JSON-RPC%202.0%20核心原语) |
| **Inbound vs. Outbound Auth** | 用 MCP Server 隔离 `AGENT_TOKEN` 与 `LMS_TOKEN` 保护写接口 | 把后端密钥塞进提示词，或仅靠软提示词约束高危写操作 | [第 5.4 节](#5.4%20工程实战与安全隔离：FastMCP.from_openapi%20与双边凭据边界) |
| **BFCL（AST / Multi-Turn / Irrelevance）** | 全面评测函数调用、多轮缺参/缺工具状态及无工具时的拒答能力 | 只看单轮 AST 高分（`~89%`）忽视多轮（`~60–68%`）与拒答 | [第 6.1 节](#6.1%20BFCL（Berkeley%20Function-Calling%20Leaderboard,%20Patil%20et%20al.,%202025）) |
| **`τ-bench` & `pass^k` vs. `pass@k`** | 工具–政策–用户三方多轮仿真；用全成功 `pass^k` 衡量生产可靠性 | 拿乐观上升的 `pass@k` 代替真实暴跌的 `pass^k` 验收上线 | [第 6.3 节](#6.3%20τ-bench（Yao%20et%20al.,%202024）：三方多轮交互、pass%5Ek%20一致性指标与演进) |

### 拓展阅读

- [Lost in the Middle (Liu et al., TACL 2024 / arXiv:2307.03172)](https://arxiv.org/abs/2307.03172) & [Evaluating Verifiability in Generative Search Engines (Liu et al., EMNLP 2023)](https://arxiv.org/abs/2304.09848)：长上下文 U 形位置偏差与生成式搜索引擎引用精确率/召回率原论文。
- [Faith and Fate: Limits of Transformers on Compositionality (Dziri et al., NeurIPS 2023)](https://arxiv.org/abs/2305.18654) & [What Are Tools Anyway? (Wang et al., 2024)](https://arxiv.org/abs/2403.15452)：大模型组合复杂度悬崖与工具形式化定义综述。
- [Toolformer (Schick et al., NeurIPS 2023)](https://arxiv.org/abs/2302.04761)、[ToolkenGPT (Hao et al., NeurIPS 2023)](https://arxiv.org/abs/2305.11554)、[ToolLLM (Qin et al., ICLR 2024)](https://arxiv.org/abs/2307.16789) & [Gorilla (Patil et al., NeurIPS 2024)](https://arxiv.org/abs/2305.15334)：学习派工具调用四大里程碑原文。
- [Model Context Protocol (MCP) 规范](https://modelcontextprotocol.io/) & [FastMCP OpenAPI 与 Token Verification 文档](https://gofastmcp.com/integrations/openapi)：MCP 协议标准与本讲 Python 实战框架文档。
- [Berkeley Function-Calling Leaderboard (BFCL)](https://gorilla.cs.berkeley.edu/leaderboard.html) & [τ-bench (Yao et al., 2024)](https://arxiv.org/abs/2406.12045)：工具调用实时榜单与多轮可靠性基准原文。
- **结合项目实践回查**：可对照 [[02-项目实战笔记/OmniDesk/Part 5-智能客服实现/04-Agent编排与工具调用|OmniDesk 工具编排]]（区分模型提议、gRPC 回调执行与外部回执，注意不要把内部 gRPC 混同于已接入 MCP），并检视 `PulseFeed` 等只读工具的参数白名单校验与服务端会话身份边界——确保模型传入未声明的额外字段（如多余的 `user_id`）会在服务端解析校验阶段被硬拒绝，且执行身份严格取自已认证会话而非模型参数。
