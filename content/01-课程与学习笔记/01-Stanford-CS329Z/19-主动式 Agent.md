# Stanford CS329Z Lecture 16：主动式智能体（Proactive Agents）——何时该自己行动

- **视频标题**：`p19 Lecture 16 主动式AI智能体：何时该自己行动`（英文原题：*CS 329Z: Engineering AI Agents — Proactive Agents*）
- **主讲人与课堂日期**：Diyi Yang（斯坦福大学）· `2026-12-02`（斯坦福当地日期）
- **原片与官方链接**：[B 站 P19](https://www.bilibili.com/video/BV19oWg67EKK/?p=19)（BV 号：`BV19oWg67EKK`，分 P：`p=19`）· [Stanford 公开视频](https://youtu.be/qGPH0rxoBwE) · [官方讲义](https://web.stanford.edu/class/cs329z/slides/lecture19.pdf)
- **视频时长**：`01:02:09`（`3729.17` 秒）
- **字幕与核验来源**：Whisper 本地转录结合原始音轨与全片逐状态高清原帧交叉核验
- **生成日期**：`2026-12-27`
- **配图目录**：`figures/`
- **课程与跨课导航**：[课程目录](../课程目录.md) · [双课目录](../../课程目录.md) · 关联前序 [P03 检索增强生成](../03-检索增强生成/note.md) · [P04 工具调用与 MCP](../04-工具调用与%20MCP/note.md) · [P07 智能体记忆架构](../07-智能体记忆架构/note.md) · [P13 智能体评测与基准设计](../13-智能体评测与基准设计/note.md) · [P15 LLM-as-Judge 与评测基础设施](../15-LLM-as-Judge%20与评测基础设施/note.md) · [P17 Agent 安全与防护](../17-Agent%20安全与防护/note.md) · [P18 编程 Agent](../18-编程%20Agent/note.md) · CMU 对读 [L19 人机协作与需求验收](../../CMU%2011-768/L19-人机协作与需求验收/note.md) · [[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测#主动式智能体|飞书 · 主动式智能体]]

![原视频封面](figures/cover.png)
*原视频封面*

---

## 导读：本讲要解决什么问题

设想一个日常困境：你明天上午有一场重要学术报告，此刻还在电脑前反复打磨幻灯片，收件箱里躺着合作者催促更新实验进展的消息。如果你使用的是传统的**被动式智能体（Reactive Agent）**，它只会静默等待——你必须自己中断思路、打开对话框、用完整语言交代上下文与要求，它才会动手。相反，一个**主动式智能体（Proactive Agent）**试图在你开口之前就察觉需求并提出帮助。但“主动”是一把双刃剑：一旦在错误的时机切入、基于过时的猜测发问，或者触碰了你不愿被提及的隐私边界，主动帮助就会瞬间沦为令人烦躁甚至造成伤害的打扰。

本讲围绕一个贯通全课的核心问题展开：**主动式智能体如何利用持续积累的上下文决定“是否帮助、何时帮助、如何帮助”，以及工程师该如何定量评估并安全部署这类决策系统？**

### 先修知识与阅读说明

- **本讲直接使用的数学与 AI 基础**：条件概率与期望效用最大化、二分类混淆矩阵与 Precision / Recall / F1 / 校准曲线（Calibration Curve）、上下文学习（ICL）与监督微调（SFT）的差异、强化学习中的奖励最大化（Reward Maximization），以及 Transformer 自回归推理中的 KV Cache 基本概念。
- **本讲在首次出现处补齐的系统与工程细节**：本地常驻网关与 SSH 隧道（SSH Tunnel）、HTTP 探测接口与推理接口的按需唤醒（Wake Proxy / vLLM）、事件驱动 Webhook 与权限/发件箱隔离、结构化 JSON Schema 输出契约、零数据留存协议（ZDR）、情境完整性隐私审计（Contextual Integrity），以及端侧单卡 GPU 的帧差过滤（MSE）、前缀缓存调度（TTFT / KV Cache 命中率）与显存—主机内存卸载（Offload / Restore）。
- **课程内关联**：本讲为 Stanford CS329Z 的收官之讲，系统串联了此前讲次的核心模块——[检索增强生成（P03）](../03-检索增强生成/note.md)、[工具调用与 MCP（P04）](../04-工具调用与%20MCP/note.md)、[智能体记忆架构（P07）](../07-智能体记忆架构/note.md)、[智能体评测与基准设计（P13）](../13-智能体评测与基准设计/note.md)、[Agent 安全与防护（P17）](../17-Agent%20安全与防护/note.md) 与 [编程 Agent（P18）](../18-编程%20Agent/note.md)。

![CS 329Z 第 16 讲标题页与主讲人 Diyi Yang 署名](figures/l19_01_title_proactive_agents.png)
[00:00:06–00:00:30](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=6) — 课程标题页明确本讲主题为 *Proactive Agents*，由课程教师 Diyi Yang 主讲；开场随即抛出“明天有报告、正在赶幻灯片时，智能体出手前必须知道什么”的贯穿性问题。

![全讲六大模块路线图与学习目标](figures/l19_02_lecture_overview.png)
[00:00:30–00:00:54](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=30) — 全讲按六大模块推进（共 65 分钟设计节奏）：为何是现在（10 min）、感知闭环（5 min）、用户建模（15 min）、下一步行动预测（10 min）、行动决策与评测（20 min）以及隐私与开放问题（5 min）；底部红字列出全讲唯一学习目标：*Explain how a proactive agent uses context to decide when to help, and evaluate that decision.*

---

## 第 1 章：为何当下出现主动式智能体——范式演进、四十年历史与期望效用基石

### 1.1 2026 年的产业图景与五大技术拐点

2026 年以来，从年初走红的开源系统 **OpenClaw**，到各大科技公司陆续推出的内置个人助手，主动式智能体迅速从学术构想走向日常软件产品。讲者要求听众带着一把检验标尺审视这些产品：**在你显式下达指令之前，它们各自能够注意到什么、观察到什么、自主完成什么？哪些更偏主动，哪些本质上仍是被动？**

![2026 年代表性个人主动式智能体时间线](figures/l19_03_personal_proactive_agents_2026.png)
[00:00:54–00:01:38](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=54) — 2026 年 1 月至 10 月间密集涌现的 8 款个人主动式智能体：开源项目 `OpenClaw`（1 月）、Perplexity `Computer`（2 月）、Google `Gemini Spark`（5 月）、Apple `Siri AI`（6 月）、xAI `Grok Bot`（8 月）、Meta `Muse`（9 月）、OpenAI `dots`（9 月）与 Anthropic `Claude Duet`（10 月）。

主动式交互的概念其实已存在数十年，为何直到当下才集中爆发？原因在于五项底层技术条件同时跨过了可用临界点：

1. **意图理解能力跃升**：现代大模型能从碎片化的操作痕迹与非正式表达中推断用户未明说的意图。
2. **长视野任务成为可能**：模型能跨多步工具调用维持目标一致性，而不必每走一步都向人请示。
3. **后台常驻推理成本下降**：单位推理成本的持续走低，使得系统可以在用户未显式提问时持续在后台低频观察与整理上下文。
4. **工具调用与 MCP 打通个人工作空间**：通过工具接口与模型上下文协议（MCP，详见 [P04 工具调用与 MCP](../04-工具调用与%20MCP/note.md)），智能体不再困于聊天框，而是能直接触达邮件、日历、本地文件与编程环境。
5. **跨会话记忆保持连续上下文**：持久化记忆（详见 [P07 智能体记忆架构](../07-智能体记忆架构/note.md)）让系统在数天乃至数周的尺度上累积对用户偏好的理解，而非每次对话重新归零。

![主动式智能体在当下成熟落地的五大技术条件](figures/l19_04_why_proactive_now.png)
[00:01:38–00:02:36](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=98) — 五条驱动力构成从“能对话”到“能主动帮”的基础设施底座：意图理解、长视野执行、低成本后台推理、工具/MCP 接入本地数据，以及跨会话记忆。

### 1.2 被动式 vs 主动式智能体：交互范式与实证收益

被动式智能体与主动式智能体的本质分水岭，并不仅是“谁先发第一条消息”，而在于**系统是否维护着一个持续演化（evolving）的用户模型，并据此判断何时切入（chime in）**。

![被动式与主动式智能体的三维核心差异对比](figures/l19_05_reactive_vs_proactive.png)
[00:02:36–00:03:31](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=156) — 上下两栏从触发方式、上下文补全责任和用户建模深度三个维度区分两类智能体：被动式依赖显式指令、由用户补齐所有上下文且对用户几乎无模型；主动式则在用户开口前预判需求、自动补全未明说的目标与偏好，并维护持续演化的用户模型。

用一个具体的邮件排期场景（Lu et al., 2024）可以直观看到这一交互转向：当收件箱收到一封来自 John 的新邮件（*"I would like to request a meeting to discuss collaboration on October 9th at 3:00 PM at Starbucks."*）时：

- **被动式路径**：用户必须亲自点开邮件、意识到需要加日程、复制内容并向助手发出完整指令（*"Please add the meeting with John to my schedule..."*），助手收到明确指令后才执行。
- **主动式路径**：智能体在后台观测到新邮件这一环境事件后，先主动提议（*"I noticed you received an email from John requesting a meeting... Would you like me to add this to your schedule?"*），待用户确认后再写入日程。注意这里的一个关键设计原则：**主动发起提议不等于越权代劳，高影响操作仍可把最终确认权留给人类。**

![Lu et al. 2024 会议邮件场景下的被动式与主动式交互对比](figures/l19_06_reactive_vs_proactive_example_lu2024.png)
[00:03:31–00:04:07](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=211) — 顶部为同一环境观测（邮箱未读邮件 1 封），左右分栏对比两种交互流：左侧被动式在收到指令后才解题（*Solving tasks after receiving instruction*），右侧主动式在收到指令前即自我发起协助提议（*Self-initiating to solve tasks before instructing*）。

在真实工作流中，转向主动范式带来三项可观测收益：

1. **更高的任务完成率与生产力（Chen et al., 2025）**：在 4 项编程子任务评测中，所有主动建议变体（`Persistent Suggest` 蓝色、`Suggest` 绿色、`Suggest+Preview` 橙色）的子任务完成百分比整体高于纯被动基线（`Baseline` 灰色）。例如在 Task 1 中，灰色基线约 `66%`，绿色 `Suggest` 升至约 `87%`；在 Task 3 中，灰色基线约 `30%`，绿色 `Suggest` 升至约 `56%`。
2. **显著降低提示词负担（Lower prompting burden）**：在被动模式下，用户往往连“该问什么、要交代哪些背景信息”都需要消耗大量认知精力；主动式系统将组织上下文的负担从用户转移给了智能体。
3. **异步后台工作（Asynchronous work）**：如 OpenAI 的 **ChatGPT Pulse (2025)**，系统在用户离线或睡眠期间异步整合信息、准备好次日简报，并通过底部 `Curate for tomorrow` 按钮收集用户对明日内容的反馈，形成低打扰的异步协作节奏。

![主动式智能体的三大收益与实证图表](figures/l19_07_benefits_proactive_agents.png)
[00:04:07–00:05:37](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=247) — 左下方误差棒柱状图展示 Chen et al. (2025) 四项任务的子任务完成率（灰=Baseline、蓝=Persistent Suggest、绿=Suggest、橙=Suggest+Preview）；右侧展示 OpenAI ChatGPT Pulse (2025) 每日异步简报与 `Curate for tomorrow` 反馈入口。

> [!warning] 勘误：Chen et al. (2025) 柱状图颜色口误核验
> 讲者在 `00:05:03–00:05:05` 口头解释左下方柱状图时将基线误说为“green baseline”（绿色基线）。核对原页图例可见：**灰色（Gray）才是 `Baseline`**，而**绿色（Green）代表 `Suggest` 主动建议变体**（恰是 Task 1 与 Task 3 中得分最高的一组）。阅读数据图时应以图例颜色为准。

### 1.3 四十年思想溯源：从控制论用户模型到混合主动期望效用

如今围绕大语言模型构建的主动式智能体，并非凭空诞生的新概念，而是深深扎根于控制论与人机交互（HCI）跨越四十年的四座里程碑。

#### 1970 年代：控制论与早期用户建模（Good Regulator 定理与 GUMS）

控制论学者 Conant 与 Ashby 在 1970 年提出著名的 **好调节器定理（Good Regulator Theorem）**：**“任何能够有效调节某个系统的调节器，都必须包含该系统的模型。”** 映射到人机协作场景中，如果智能体试图“调节”或协助人类完成任务，它内部就必须持有关于人类状态与意图的模型。图中的形式化映射刻画了这一结构：外部扰动 $D$ 经由映射 $\phi$ 作用于环境/被控系统 $S$、同时经由 $\rho$ 作用于调节器 $R$，两者联合经由 $\psi$ 产生结果集合 $Z$，目标是使 $Z$ 落入期望目标集 $G$ 内。

随后，软件领域的用户建模系统（如 Tim Finin 的 **GUMS**，General User Modeling System）进一步细化了“用户模型”在交互系统中的四大用途：引导获取用户输入、理解用户的信息检索行为、提供帮助与建议（其中赫然包含 **`Knowing when to volunteer information`**——知道何时主动提供信息），以及按对方已有知识定制系统输出。

![1970 年代思想源头：Good Regulator 定理与用户模型用途分类](figures/l19_08_history_1970s_user_models.png)
[00:05:37–00:06:11](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=337) — 左侧为 Conant & Ashby (1970) 好调节器定理陈述与控制流框图；右侧为 Finin's GUMS 用户模型四大用途树状图，注意第三分支下的 `Knowing when to volunteer information` 正是现代主动式智能体的早期雏形。

> [!note] 延伸解释与年代核验：1979 年 *Grundy* 与 1980s GUMS
> 课件右侧标注为 `(Finin's GUMS, 1979)`。核对 HCI/用户建模原始文献：1979 年是 Elaine Rich 提出基于刻板印象（stereotypes）的用户建模先驱系统 *Grundy* 的年份；Tim Finin 团队的 **GUMS**（General User Modeling Shell）实际发表于 1980 年代中后期（Finin & Drager 1986；幻灯片中 `User Model Uses` 四分支分类图源自 Kass & Finin 1988）。课件此处将 1970s 起源脉络与 GUMS 分类图合并呈现，理解时需知晓这一年代跨度。

#### 1980 年代：专家行为的层级建模（GOMS 与 KLM）

进入 1980 年代，Card、Moran 与 Newell 提出 **GOMS**（Goals, Operators, Methods, Selection rules）与 **KLM**（Keystroke-Level Model，按键级模型），试图从认知心理学与操作粒度定量刻画熟练用户的交互行为。以“保存文档”这一目标（Goal）为例，GOMS 将用户可采用的多种路径抽象为不同方法（Method A：点击菜单栏保存；Method B：按下快捷键 `Ctrl+S`/`Cmd+S`），并通过选择规则（Selection）建模用户倾向；而 KLM 进一步将每个方法拆解为按键、鼠标移动、视觉停顿等基础算子（Operators），从而直接预测熟练用户完成该操作序列所需的时间。

![1980 年代专家用户行为建模：GOMS 流程图与 KLM 论文](figures/l19_09_history_1980s_goms_klm.png)
[00:06:11–00:06:46](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=371) — 左侧展示 GOMS 从初始状态经选择规则分支到 Method A/B 的算子序列并抵达目标的结构；右侧展示 Card, Moran & Newell 的 KLM 经典论文首页（KLM 论文原刊于 1980 年 CACM，后整合进 1983 年经典专著 *The Psychology of Human-Computer Interaction*）。

#### 1990 年代前期：旁观学习与置信度门控（Interface Agents）

1993 年，Pattie Maes 与 Robyn Kozierok 提出的 **界面智能体（Interface Agents）** 已经非常接近今天的“录屏观察型个人助手”。他们开发的日历调度智能体并不靠工程师写死规则，而是持续在后台旁观用户处理会议邀请的真实操作，从中归纳个人习惯；当来自 Calvin 的新会议邀请抵达时，系统在界面右上角弹出建议框（*`I predict that you will ACCEPT`*），并明确依据**置信度（confidence）**决定仅作建议还是自动执行，同时提供 `Why?` 按钮供用户追问依据。

![1990 年代界面智能体：日历旁观学习与基于置信度的建议](figures/l19_10_history_1990s_interface_agents.png)
[00:06:46–00:07:24](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=406) — Maes & Kozierok (1993) 论文插图对比：左侧为带有 `ALERT` 表情图标的日历主界面（静默观察），右侧为收到新会议邀请时弹出的 `SUGGESTION` 建议卡，核心机制是“从过往用户动作学习，并用置信度门控何时建议或行动”。

#### 1990 年代后期：混合主动系统的期望效用决策与十二项原则（Horvitz, 1999）

真正为全讲奠定数学核心的，是微软研究院 Eric Horvitz 在 CHI 1999 提出的 **混合主动用户界面（Mixed-Initiative User Interfaces）** 框架。它的出发点极为清晰：**面对关于用户真实意图的不确定性，智能体应当比较“采取主动行动 $A$”与“保持沉默不行动 $\neg A$”各自的期望效用（Expected Utility），仅当行动的期望效用更高时才介入。**

![1990 年代混合主动系统：四结果效用矩阵与期望效用行动阈值](figures/l19_11_history_1990s_mixed_initiative_utility.png)
[00:07:24–00:08:28](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=444) — 左侧 `Table 1` 列出动作（$A / \neg A$）与用户真实目标（$G / \neg G$）交叉形成的 4 种效用结果；右侧 `Figure 4` 将两条关于后验概率 $p(G \mid E)$ 的线性期望效用函数画在同一坐标系中，两直线交点投影到横轴即为最优行动概率阈值 $P^*$。

下面把 Horvitz 原图中隐含的代数推导完整写出，因为后文第 3 章的 GUMBO 决策公式正是它的直接特例。

> **补充推导：由四结果效用矩阵精确导出最优行动阈值 $P^*$**
>
> 在获得当前观测证据 $E$ 后，智能体对“用户确实拥有目标 $G$”的后验概率记为 $p = P(G \mid E) \in [0, 1]$。在“行动（$A$）”与“不行动（$\neg A$）”两种策略下，期望效用分别是关于 $p$ 的两条直线：
>
> $$\mathbb{E}[U(A) \mid E] = p \cdot u(A, G) + (1 - p) \cdot u(A, \neg G)$$
>
> $$\mathbb{E}[U(\neg A) \mid E] = p \cdot u(\neg A, G) + (1 - p) \cdot u(\neg A, \neg G)$$
>
> 符号定义如下：
> - $A, \neg A$：智能体的二元决策（采取主动帮助 vs. 保持静默）；
> - $G, \neg G$：用户的真实隐含状态（确实有此目标 vs. 并无此目标），二者互斥且完备；
> - $p = P(G \mid E)$：给定当前环境与历史证据 $E$ 时，用户真实拥有目标 $G$ 的条件概率（无量纲，取值 $[0,1]$）；
> - $u(A, G)$：猜对目标且主动帮助的效用（正收益）；
> - $u(A, \neg G)$：用户并无此目标却主动打扰的效用（误报成本，通常远小于 $u(\neg A, \neg G)$）；
> - $u(\neg A, G)$：用户确实需要帮助但智能体沉默错失的效用（漏报成本，通常低于 $u(A, G)$）；
> - $u(\neg A, \neg G)$：用户无需帮助且智能体保持安静的基线效用（常归一化设为 $0$）。
>
> 当满足自然单调条件 $u(A, G) > u(\neg A, G)$（真需要时帮忙更好）且 $u(\neg A, \neg G) > u(A, \neg G)$（不需要时闭嘴更好）时，**行动相对沉默的期望净效用差** $\mathbb{E}[U(A) \mid E] - \mathbb{E}[U(\neg A) \mid E]$ 随 $p$ 严格单调递增，从而在 $(0, 1)$ 内必然存在唯一交点 $P^*$（进一步在常规符号条件 $u(A, G) > u(A, \neg G)$ 且 $u(\neg A, \neg G) > u(\neg A, G)$ 下，图中 `Action` 直线随 $p$ 单调递增、`No Action` 直线随 $p$ 单调递减）。令 $\mathbb{E}[U(A) \mid E] > \mathbb{E}[U(\neg A) \mid E]$ 并移项整理：
>
> $$p\big[u(A, G) - u(\neg A, G)\big] > (1 - p)\big[u(\neg A, \neg G) - u(A, \neg G)\big]$$
>
> $$p \cdot \Big(\big[u(A, G) - u(\neg A, G)\big] + \big[u(\neg A, \neg G) - u(A, \neg G)\big]\Big) > u(\neg A, \neg G) - u(A, \neg G)$$
>
> 由此解得唯一的**最优行动概率阈值 $P^*$**：
>
> $$P^* = \frac{u(\neg A, \neg G) - u(A, \neg G)}{\big[u(A, G) - u(\neg A, G)\big] + \big[u(\neg A, \neg G) - u(A, \neg G)\big]}$$
>
> 分子 $u(\neg A, \neg G) - u(A, \neg G)$ 是**误打扰净代价**，分母中 $u(A, G) - u(\neg A, G)$ 是**正确帮忙相对于错失机会的净增益**。只要误打扰代价趋于无穷大（$u(A, \neg G) \to -\infty$），就有 $P^* \to 1$，智能体几乎永不打扰；反之若误打扰几乎零成本（$u(A, \neg G) \to u(\neg A, \neg G)$），则 $P^* \to 0$，智能体哪怕只有极微弱把握也会主动弹出提示。

> **补充示例：用具体效用数值验证 $P^*$ 的几何与决策含义**
>
> 假设智能体正考虑主动帮用户起草邮件回复，各项效用设定为 $u(A, G) = +10$、$u(\neg A, G) = -2$、$u(A, \neg G) = -6$、$u(\neg A, \neg G) = 0$。
> 1. 代入公式得：$P^* = \frac{0 - (-6)}{[10 - (-2)] + [0 - (-6)]} = \frac{6}{12 + 6} = \frac{1}{3} \approx 33.33\%$。
> 2. 当后验概率 $p = 0.40 > P^*$ 时：$\mathbb{E}[U(A)] = 0.40(10) + 0.60(-6) = +0.40$，而 $\mathbb{E}[U(\neg A)] = 0.40(-2) + 0.60(0) = -0.80$，行动净胜 $+1.20$，应当介入。
> 3. 当后验概率 $p = 0.25 < P^*$ 时：$\mathbb{E}[U(A)] = 0.25(10) + 0.75(-6) = -2.00$，而 $\mathbb{E}[U(\neg A)] = 0.25(-2) = -0.50$，沉默净胜 $+1.50$，应当保持安静。
> 4. 注意一个极易踩中的直觉误区：即便在 $p = 0.40 < 0.50$（即“用户没有此目标”的概率高达 `60%`）的情况下，只要成功帮忙的收益相对误打扰代价足够大，理性的期望效用最优解依然是**主动介入**——固定死守 `0.5` 概率阈值在代价不对称场景下必然次优。

Horvitz 进一步将这一决策理论浓缩为 **12 条混合主动设计原则**。正如讲者指出的，近 30 年后的今天，这 12 条原则对大模型主动智能体依然几乎字字切中要害：前 9 条全部围绕**不确定性建模、注意力时机、代价权衡、对话澄清与降低猜错成本**展开；最后 3 条（10–12）则指向**符合社会规范的行为、对近期交互的记忆以及通过持续观察学习**。

![Horvitz 1999 混合主动系统 12 项经典设计原则总览](figures/l19_12_history_1990s_mixed_initiative_principles.png)
[00:08:28–00:10:01](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=508) — 12 张彩色卡片按主题分四行排列：价值与注意力（1–3）、不确定性决策与可控中断（4–6）、容错与协作细化（7–9）、社会规范与观察学习（10–12）；注意第 8 条原文为 *Scope precision to uncertainty*（依据不确定度界定自动化的精确边界）。

> [!important] 核心洞察：为什么主动式智能体离不开“广义推荐”与“不确定性决策”？
> 讲者在收束历史脉络时特别指出，从广义上看，传统推荐系统（猜你下一部想看什么电影、下一首歌想听什么）与主动式智能体同属用户建模脉络；但主动式智能体将场景扩展到了跨应用、高打扰成本的复杂桌面任务中，因此 Horvitz 的期望效用阈值 $P^*$ 成为贯穿全讲的总公式——后文所有感知、用户建模、动作预测与隐私审计，归根结底都是在更准确地估计 $p(G \mid E)$ 与四项效用代价。

### 自测

设想一个办公主动智能体正在评估是否主动推送会议摘要。当用户处于**日常浏览邮件状态**时，四项效用为 $u(A, G) = +8$、$u(\neg A, G) = -1$、$u(A, \neg G) = -3$、$u(\neg A, \neg G) = 0$；当用户切换为**正在台上做现场演讲状态**时，其余三项不变，但误打扰成本急剧恶化为 $u(A, \neg G) = -18$。

1. 分别计算两种状态下 Horvitz 期望效用框架给出的最优行动概率阈值 $P^*_{\text{日常}}$ 与 $P^*_{\text{演讲}}$。
2. 若当前智能体基于上下文估计用户需要该摘要的后验概率为 $p(G \mid E) = 0.60$，请分别计算两种状态下“行动”与“不行动”的期望效用，并给出决策结论。
3. 某工程师为了省事，在代码里写死了固定规则 `if p > 0.50: interrupt()`，请结合上述计算指出这种写死阈值在两种场景中的典型失误方向。

### 参考解答

1. **计算两种状态的最优阈值 $P^*$**：
   - 日常浏览邮件状态：
     $$P^*_{\text{日常}} = \frac{0 - (-3)}{[8 - (-1)] + [0 - (-3)]} = \frac{3}{9 + 3} = \frac{1}{4} = 25.00\%$$
   - 现场演讲状态：
     $$P^*_{\text{演讲}} = \frac{0 - (-18)}{[8 - (-1)] + [0 - (-18)]} = \frac{18}{9 + 18} = \frac{2}{3} \approx 66.67\%$$
2. **当 $p = 0.60$ 时的期望效用与决策**：
   - 日常浏览邮件状态（$0.60 > 25.00\%$）：
     $$\mathbb{E}[U(A)] = 0.60(8) + 0.40(-3) = 4.80 - 1.20 = +3.60, \quad \mathbb{E}[U(\neg A)] = 0.60(-1) + 0.40(0) = -0.60$$
     行动比沉默高出 $+4.20$ 效用单位，**应当主动介入**。
   - 现场演讲状态（$0.60 < 66.67\%$）：
     $$\mathbb{E}[U(A)] = 0.60(8) + 0.40(-18) = 4.80 - 7.20 = -2.40, \quad \mathbb{E}[U(\neg A)] = 0.60(-1) = -0.60$$
     行动反而比沉默低 $-1.80$ 效用单位，**应当保持沉默**。
3. **常见错误诊断**：写死 `0.50` 阈值的本质错误在于**将决策等价于最大后验概率分类（MAP），彻底忽略了上下文相关的非对称代价**。在低打扰代价的日常邮件场景中，写死 `0.50` 会过度保守，错失大量 $p \in (0.25, 0.50]$ 的高净值帮助；而在高打扰代价的现场演讲场景中，写死 `0.50` 又会过度激进，在 $p \in (0.50, 0.667)$ 区间贸然弹窗干扰演讲。

### 本章小结

- **适用边界**：当用户任务存在重复隐含上下文、高频跨应用切换且主动提案能显著降低提示词认知负担时，主动式范式具备显著收益（Chen et al., 2025；ChatGPT Pulse）。
- **核心失效风险**：忽视上下文非对称代价、用固定置信度硬阈值替代期望效用权衡，会在高专注场景制造严重的误报干扰。
- **引出下一章**：要让 Horvitz 的期望效用公式真正在计算机上运转起来，系统首先需要解决最底层的工程问题——智能体不能 24 小时满载空转烧 token 和 GPU，它如何以低成本实现“常驻感知、按需唤醒”？

---

## 第 2 章：感知层与常驻运行闭环——事件、定时器与按需唤醒工程

### 2.1 四阶段统一架构与新增的三大主动组件

为了系统拆解现代主动式智能体的内部构造，讲者提出了一个贯穿全讲的四阶段反馈闭环框架：**Perceive（感知）→ Model（建模）→ Predict（预测）→ Act（行动）**，其中行动的结果与用户反馈又重新回流为下一轮感知的输入。讲者特别说明：**`Predict`（显式预测）在工程上略带可选性**——许多实用系统可以跳过显式预测，直接沿 `Perceive → Model → Act` 运转，但将四阶段拆开最有利于剖析每个模块的职责边界。

![主动式智能体四阶段架构：Perceive-Model-Predict-Act 反馈闭环](figures/l19_13_four_step_framework_pmpa.png)
[00:10:05–00:11:20](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=605) — 四阶段职责依次递进：Perceive 观察日常计算机交互，Model 推断偏好/知识/目标/习惯等潜在结构，Predict 预判用户下一步动作与需求，Act 决定是否、何时以及如何帮助，并经左侧蓝弧将结果反馈回 Perceive。

将这套流程与本课程此前反复使用的“经典智能体 6 组件”对照，就能精准定位“从被动到主动”究竟需要在系统架构中新增哪些部件：在原有的 **Environment（持续感知屏幕/应用/日历）**、**Memory（跨会话用户模型）**、**Planning & Reasoning（规划下一步建议并起草协助）**、**LLM Core**、**Tools（检索、编码、操作用户应用）** 和 **Agent actions（主动建议、通知、每日简报）** 之外，主动式智能体额外增加了三个橙色高亮的核心组件：

1. **`Trigger`（触发器）**：由外部事件（如新邮件、Webhook）或定时调度（schedule）负责唤醒原本休眠的智能体。
2. **`Interrupt gate`（打扰门控）**：独立于“生成答案”之外的决策层，专门裁决**是否开口以及何时切入（whether and when to speak up / chime in）**。
3. **`Feedback`（反馈闭环）**：将用户对主动建议的采纳（accepted）或拒绝（rejected）信号写回记忆系统，持续校准下一次判断。

![主动式智能体核心组件：在经典 6 组件基础上新增 Trigger、Interrupt gate 与 Feedback](figures/l19_14_key_components_proactive_agents.png)
[00:11:20–00:12:59](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=680) — 9 行组件分层视图：三条通栏橙色条带精准标出主动式系统的增量架构——顶层的 `Trigger` 解决“谁唤醒它”，中层的 `Interrupt gate` 解决“该不该打扰人”，底层的 `Feedback` 解决“如何从接受/拒绝中进化”（注：原课件 `LLM Core` 右栏留白）。

### 2.2 工程案例一：OpenClaw 常驻网关与按需唤醒（Wake-on-Demand）架构

理论组件清晰之后，真实工程中如何搭建一个既“随时在线”又“不会把云端 GPU 账单烧穿”的主动智能体？讲者首先拆解了 2026 年初开源社区流行的 **OpenClaw** 典型部署方式。

在基础三层拓扑中，用户的手机聊天软件（Telegram、WhatsApp、iMessage）负责收发消息；家中常驻开机的 **Mac mini** 运行 **`OpenClaw Gateway`**（本地常驻网关程序），持续在线以读取本地文件、控制系统应用；真正消耗算力的模型推理则转发至按量付费（paid per use）的云端模型 API，并以流式 token（token stream）回传结果。讲者在此专门联系前序安全课程（详见 [P17 Agent 安全与防护](../17-Agent%20安全与防护/note.md)）提醒：**许多人之所以用家中 Mac mini 跑 OpenClaw，正是因为它需要直接读写本地文件并操控本机应用；而一旦接入外部不可信消息源，这种高权限本地驻留立刻会转化为严峻的信息访问控制（information access control）风险。**

![OpenClaw 典型三层部署架构：手机聊天端、本地 Mac mini Gateway 与云端模型 API](figures/l19_15_openclaw_mac_mini_cloud.png)
[00:12:59–00:14:10](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=779) — 三栏数据流清晰分离了交互前端（手机聊天 App）、本地常驻执行面（Mac mini 上运行的 `OpenClaw Gateway`）和按量计费推理面（Cloud model API）。

进一步打开 OpenClaw 内部，它的智能体模板由四个正交模块拼装而成：
- **`Instructions`（指令）**：定义任务职责与停止边界（*What the job is and where it stops*）；
- **`Skills`（技能）**：固化每次需要遵循的个性化操作步骤；
- **`Plugins, MCP`（插件与 MCP）**：跨多个智能体共享的外部工具与服务接入层；
- **`Automations`（自动化调度）**：无需用户询问即可按计划自主运行的定时任务（如每日早报、定期巡检）——这是赋予系统主动性的关键开关。

如果用户不愿调用第三方闭源云 API，而是想自己租用云端 GPU 运行开源权重（如使用 **vLLM** 推理引擎），就会遇到一个棘手的系统工程矛盾：**主动式智能体的网关必须 24 小时待命，但 95% 以上的时间并没有推理请求；如果 GPU 24 小时开机空转，费用极其高昂。** OpenClaw 给出的工程解法是右侧的 **按需唤醒架构（Wake-on-demand architecture）**。

> [!note] 工程先修补齐：SSH 隧道、vLLM 与 HTTP 路由分流为什么能省下 90% 以上 GPU 费用？
> - **SSH 隧道（SSH tunnel）**：在用户本地浏览器与远端服务器之间建立一条加密的端口转发通道，使本地浏览器能够安全访问部署在远端虚拟机上的 `OpenClaw Gateway`，而无需把控制端口直接暴露到公网。
> - **vLLM server**：面向大语言模型的高吞吐 GPU 推理服务框架，启动后会将模型权重（Model weights）常驻加载到 GPU 显存（VRAM）中，并对外暴露兼容 OpenAI 规范的 HTTP 接口——其中 HTTP `GET` 通常用于只读元数据查询（例如 `GET /v1/models` 查询可用模型列表），HTTP `POST` 则用于提交负载触发计算或状态变更（例如 `POST /chat/completions` 提交对话内容执行文本生成）。
> - **核心分流机制（`Wake proxy`）**：系统将“24 小时在线的控制面”放到一台极廉价的**常驻 CPU 虚拟机（Always-on CPU VM）**上，并在 `OpenClaw Gateway` 与远端 `On-demand GPU` 之间安插一层轻量**反向代理**（即统一接收上游 HTTP 请求、按路由规则自行应答或转发给后端服务的中转程序）**`Wake proxy`**。每当网关或监控探针发来轻量的状态检查请求 **`GET /v1/models`** 时，`Wake proxy` 直接在 CPU 侧拦截应答，**绝不唤醒 GPU**；只有当真正需要模型推理的 **`POST /chat/completions`** 请求抵达时，`Wake proxy` 才调用云主机命令行工具（如 `JarvisLabs CLI` 的 `create / resume` 命令）启动或恢复 GPU 上的 `vLLM server`，转发推理请求并流式返回 token；同时它通过虚线链路向 `State and policy` 记录最近一次活跃时间，一旦空闲时长超过预设阈值（`Idle timeout`），立刻调用 `pause` 命令暂停 GPU 计费。

![OpenClaw 模板四要素与 Wake proxy 按需唤醒 GPU 架构](figures/l19_16_openclaw_agents_templates_wake.png)
[00:14:10–00:15:44](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=850) — 左侧为 OpenClaw 模板四宫格，右侧为完整三层按需唤醒拓扑（User machine → Always-on CPU VM [Gateway + Wake proxy + JarvisLabs CLI + State & policy] → On-demand GPU [vLLM + Model weights]），底部三枚胶囊精准总结了决定计费成败的三条路由与超时规则。

### 2.3 工程案例二：Anthropic (2026) 事件驱动型 Always-On 架构

第二种常驻智能体范式来自 Anthropic (2026) 的 *Building Always-On Agents* 架构。它用更抽象的软件工程视角点破了一个反直觉事实：**所谓“Always-On（全天候在线）”并不意味着大模型在后台一刻不停地生成 token；相反，它在时间轴上绝大多数时间都处于 `Asleep（no tokens spent）`（零 token 消耗的休眠态）。**

> [!note] 工程先修补齐：什么是 Webhook、Stored State、Permissions 与 Outbox？
> - **Webhook（网络钩子）**：当外部系统发生特定事件（如新邮件到达、GitHub 收到 Pull Request、日历临近会议）时，由外部服务器主动向你的智能体接收地址推送一条 HTTP 回调通知，从而免去智能体每隔几秒反复轮询（polling）的开销。
> - **Stored state（持久化状态）**：保存在磁盘或数据库中的跨会话记忆。由于每次短暂唤醒的运行会话（session）在结束后就会销毁上下文窗口，必须靠 `read` / `write` 持久化状态实现跨运行连续性。
> - **Permissions（权限边界）** 与 **Outbox（发件箱）**：讲者原声特别重读强调（`00:16:25`："I **do** want to mention two things here"）这两个常被忽略的组件。**`Permissions`** 明确约束“无人在旁盯守时，智能体究竟被允许调用哪些工具、触碰哪些资源”；**`Outbox`** 则把“智能体在后台产出的草稿或通知”与“直接对外发送”解耦，规范其工作成果如何安全地送回给用户或等待确认。缺乏这两道防线，无人值守的常驻智能体极易造成不可逆的高风险事故。

单次事件驱动的完整运行轨迹（`Run — awake briefly`）严格遵循四步闭环：
1. **事件抵达（`1 An event arrives`）**：一条 Webhook 通知抵达，或一个预设的定时器（`A timer fires`）到点触发。
2. **会话启动并读取状态（`2 A session starts`）**：智能体短暂苏醒，从 `Stored state` 中 `read` 历史跨会话状态与记忆。
3. **执行智能体循环（`3 The agent loop runs`）**：大模型进行推理、按需调用受权限约束的工具完成任务。
4. **写回状态并重新休眠（`4 The run writes back`）**：将本轮新学到的信息 `write` 回 `Stored state`，随即便终止会话、回到 `Asleep` 零 token 休眠状态。

![Anthropic 2026 Always-On Agent 休眠与事件唤醒 4 步闭环](figures/l19_17_always_on_agent_anthropic2026.png)
[00:15:44–00:17:03](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=944) — 顶部灰色时间轴直观展示“绝大部分时间休眠不耗 token，仅在 Webhook 或 Timer 触发的橙色窄段短暂运行”；下方 4 步流水线标明第 2 步从 `Stored state` 读取状态、第 4 步写回状态；顶栏特别列出五要素：`event inbox, timers, memory, permissions, outbox`。

将这五大组件连成完整的数据与控制闭环（Slide 20）：左侧 **`Timers`** 到点后向 **`Event inbox`** 投递触发事件；**`Event inbox`** 启动或恢复中央的 **`A run (in a session)`**；运行期间一方面与 **`Memory`** 双向读写，另一方面**每一次工具调用都必须经过 `Permissions` 校验**，必要时还可反过来向 `Timers` 设定后续跟进提醒（`Sets a follow-up`）；运行结束若决定联络人类（也可以选择什么都不说：`Sends, or says nothing`），则将输出写入右侧的 **`Outbox`** 交付给 **`The user`**，而用户后续的回复本身又作为新事件回流进 **`Event inbox`**，使“单次运行极短，但整体循环永不停止”。

![Anthropic Always-On Agent 五大组件协同闭环](figures/l19_18_always_on_components.png)
[00:17:03–00:18:03](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=1023) — 三栏架构将常驻闭环清晰划分为“什么启动一次运行（Timers + Event inbox）”、“运行中读写与校验什么（Memory + Permissions）”以及“什么离开本次运行（Outbox → The user → 反馈回 Event inbox）”。

下面的补充示意图将 OpenClaw 的底层算力按需唤醒层与 Anthropic 的逻辑事件/权限闭环放在同一视图中对照，帮助理解两套工程设计是如何互补的：

```mermaid
flowchart LR
    subgraph Ingress["触发入口 Trigger"]
        W["外部事件 / Webhook"]
        T["定时器 Timers"]
        U["用户回复"]
    end

    subgraph Control["常驻低成本控制面 CPU VM / Gateway"]
        IB["Event Inbox"]
        WP{"Wake Proxy 路由"}
        ST["State & Policy / Memory"]
        PM["Permissions 权限校验"]
    end

    subgraph Compute["按需算力面 On-demand GPU"]
        GPU["vLLM 推理运行 Run"]
    end

    subgraph Egress["受控出口 Outbox"]
        OB["Outbox / 静默丢弃"]
    end

    W --> IB
    T --> IB
    U --> IB
    IB -->|"GET /v1/models 探活"| WP
    WP -.->|"直接应答, 保持 GPU 休眠"| IB
    IB -->|"POST /chat/completions 唤醒"| WP
    WP -->|"resume / 请求推理"| GPU
    ST <-->|"read / write"| GPU
    GPU -->|"每次工具调用"| PM
    PM -->|"允许 / 拒绝"| GPU
    GPU -->|"设置后续定时"| T
    WP -->|"空闲超时 pause"| GPU
    GPU -->|"Sends or says nothing"| OB
    OB -->|"交付用户"| U
```
*补充示意图：融合 OpenClaw 按需唤醒控制面与 Anthropic 事件驱动五组件闭环的常驻主动智能体运行链路（非原片画面，用于串联第 2.2 与 2.3 节机制）。*

> [!important] 承上启下：事件与定时器的结构性盲区
> 讲者在 `00:17:35–00:17:51` 点出了本节最关键的转折点：无论是 OpenClaw 还是 Anthropic Always-On，它们依赖的都是**显式事件与预设定时器（events and timers）**。这类系统很擅长响应“收到一封新邮件”或“每天早上 8 点跑汇总”，但当你并没有发消息、也没有触发任何外部 Webhook，只是在电脑前对着空白 PPT 焦虑发呆、在不同标签页之间来回切屏时，事件驱动型系统什么也看不见。要打破这一盲区，系统必须升级到下一章的范式——持续观察屏幕并构建**通用用户模型（General User Model）**。

### 自测

某工程师参照 OpenClaw 按需唤醒架构搭建了个人主动智能体：常驻 CPU 虚拟机运行 `Gateway` 与 `Wake proxy`，远端按需 GPU 单价为 \$1.80/小时（按秒计费：从 `Wake proxy` 发起 `resume` 起计费直至 `pause` 完成，暂停期间零费用）。GPU 从暂停态恢复（`resume`）需耗时 `30 秒`，单次推理耗时 `20 秒`，空闲超时（`Idle timeout`）设为 `5 分钟（300 秒）` 且自单次推理结束时刻起算。系统运行期间，一个外部健康检查脚本每 `2 分钟（120 秒）` 发送一次 `GET /v1/models` 探测接口是否存活；而真实触发推理的 `POST /chat/completions` 事件每天到达 `4 次`，彼此间隔均大于 `2 小时`。

1. 在正确配置 `Wake proxy` 路由规则的情况下，追踪每次真实推理事件期间 GPU 的状态变化，计算每天 GPU 计费总时长与日费用。
2. 假设工程师在编写 `Wake proxy` 时出现逻辑 bug，误把 `GET /v1/models` 也当成推理请求走唤醒与活跃计时路径（既会唤醒 GPU 也会重置空闲计时器），请分析 GPU 状态机如何失效，并计算稳态下修复前后的每日 GPU 费用对比。
3. 参照 Anthropic Always-On 架构，若某次 Webhook 触发的 `Run` 试图直接调用邮件工具向外部客户自动发送未审核回复，哪两个组件应协同阻断该风险？分别起什么作用？

### 参考解答

1. **正确路由下的状态追踪与日费用**：
   - 外部每 `120 秒` 一次的 `GET /v1/models` 均在 CPU 侧由 `Wake proxy` 直接应答，**不会唤醒 GPU**。
   - 每次 `POST /chat/completions` 抵达时，GPU 依次经历：`resume` 冷启动（`30s`）→ `vLLM` 推理（`20s`）→ 空闲等待直至超时 `pause`（`300s`），单次事件计费时长为 $30 + 20 + 300 = 350\text{ 秒}$。
   - 由于 `4 次` 事件间隔均大于 `2 小时`，彼此不重叠，每日总计费时长为 $4 \times 350 = 1400\text{ 秒}$（约 `23.33 分钟`）。
   - GPU 每秒单价为 $\$1.80 / 3600 = \$0.0005/\text{秒}$，日费用为 $1400 \times 0.0005 = \mathbf{\$0.70/\text{天}}$。
2. **Bug 触发的“永不休眠”失效分析与费用对比**：
   - 当 `GET /v1/models` 也会唤醒并重置空闲计时器时，探测周期 `120 秒` 严格小于空闲超时 `300 秒`。因此 GPU 只要被第一次探活唤醒后，空闲计时器在刚走到 `120 秒` 时就会被下一次探活重置归零，**永远无法到达 `300 秒` 超时线，导致 GPU 24 小时（`86,400 秒`）持续开机计费**！
   - 此时日费用飙升至 $86400 \times 0.0005 = \mathbf{\$43.20/\text{天}}$，是正常架构的 $43.20 / 0.70 \approx \mathbf{61.71\text{ 倍}}$。
   - **常见错误诊断**：容易只按 `4 次 × 20s` 漏算了冷启动与 `Idle timeout` 尾窗，或者在计算 Bug 场景时误以为每次 `GET` 只按 `30s` 计费、而忽略了 `探测周期 < 空闲超时` 会彻底锁死暂停逻辑。
3. **Anthropic 架构的双重防线**：
   - **`Permissions`**：在每次工具调用前做强制校验，将高风险外发操作（如 `send_email`）从无人值守白名单中剔除，仅授予 `create_draft` 等只读或本地草稿权限；
   - **`Outbox`**：充当受控交付缓冲区，把后台生成的回复草稿呈现给用户审阅确认，而不是允许 `Run` 绕过用户直接对外产生不可逆副作用。

### 本章小结

- **核心工程原则**：常驻感知不等于常驻推理。通过 CPU 侧轻量控制面（`Wake proxy` + `Idle timeout`）隔离昂贵 GPU，以及用事件/定时器触发短暂 `Run` + `Stored state` 跨会话持久化，可以在极低算力成本下维持全天候响应。
- **安全与适用边界**：无人值守运行必须以工具调用前置权限约束与受控结果交付闸门兜底；但纯事件/定时器触发无法感知用户在屏幕上的连续工作状态，因此需要下一章的用户建模范式。

---

## 第 3 章：用户建模层——通用用户模型（GUM）与 GUMBO 期望效用打扰决策

### 3.1 三类常驻智能体横向对比：从“事件唤醒”走向“屏幕泛在感知”

对比 **OpenClaw**、**Anthropic Always-On** 与斯坦福团队提出的 **通用用户模型（General User Model，GUM）**，可以清晰看到主动式智能体在感知入口、记忆表示与行动方式上的代际演进：前两者均依赖显式消息、事件或定时器唤醒，以通用 Markdown/记忆文件保存信息，并通过工具或技能直接执行动作；而 **GUM** 采取了更泛在的观察视角——**直接根据用户在屏幕上的持续操作唤醒，将对用户的理解沉淀为带有置信度（confidence）的自然语言命题（propositions），并以此驱动主动建议（suggestions）**。

![三类常驻智能体设计横向对比：OpenClaw、Anthropic 与 General User Model](figures/l19_19_three_designs_comparison.png)
[00:18:12–00:19:05](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=1092) — 三列矩阵从唤醒条件（`Wakes on`）、记忆结构（`Remembers in`）与行动载体（`Acts through`）完整对比三种架构；GUM 的独特性在于将非结构化屏幕行为转化为带置信度的用户命题。

### 3.2 通用用户模型（GUMs）的“观察—命题—建议”三层范式

GUM 的工作原理可以用两个由浅入深的真实案例来拆解。

在入门演示中，用户仅仅是在浏览器中打开了 *Taste of Home* 网站的一篇巧克力冰淇淋食谱页面。仅凭这一条屏幕观察，智能体并不能百分之百断言用户的真实目的——也许他真的爱吃冰淇淋、也许他在学做甜点，也可能只是随手点开。因此，GUM 不会武断地写入一条“绝对事实”，而是生成一条附带概率置信度的命题：**`Enjoys eating ice cream and viewing ice cream recipes`（`Confidence: 0.8`）**。随着用户日常持续使用电脑，这类带置信度的命题会在后台不断累积、交叉印证并动态更新。

![GUM 入门演示：由浏览冰淇淋食谱网页推断带置信度的用户命题](figures/l19_20_gum_ice_cream_proposition.png)
[00:19:05–00:19:55](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=1145) — 后台网页浏览触发的最小推理闭环：系统把单次非结构化屏幕画面提炼为可检索、带数值置信度（`0.8`）的自然语言命题卡片。

进一步放大到 Diyi Yang 自己的真实电脑桌面案例，就能看到多条命题如何合力催生超越表面的“深层主动建议”：

1. **Observations（非结构化多模态屏幕快照）**：桌面上同时打开着一条前一天收到的催促消息（`@diyi, where is your talk slides?`）、一份几乎没有实质进展的 GUM 演讲幻灯片窗口，以及 `Stanford | NLP` 主页。
2. **Propositions（带置信度的推断命题库）**：模型综合长期与近期观察，维护着一系列命题——例如 `Excited about General User Models (0.8)`、`Procrastinated on slides for the talk (0.6)`、`Professor at Stanford University (1.0)`、`Working with Bichael Mernstein on GUMs (1.0)`，背景中还有 `Nervous about teaching 224N (0.4)`、`Wakes up at 5 AM for Orange Theory (0.9)`、`Excited about the NLP faculty retreat (0.7)` 等。
3. **Suggestions（基于 GUM 的主动建议）**：面对拖延的幻灯片，一个缺乏用户模型的普通助手只会生硬地提议“要我帮你生成 PPT 吗？”；而 GUM 结合讲者身为教授、与合作者及学生分工协作的真实工作模式，先执行 `Searching across students`，随后提出高度贴合情境的建议：*“我已为你起草了一条发给学生 Omar 的消息：如果你发送它，他会帮你完成报告幻灯片。”*

![GUM 真实桌面三层案例：从 Observations 到 Propositions 再到 Suggestions](figures/l19_21_gum_diyi_example.png)
[00:19:55–00:21:40](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=1195) — 三栏展示 GUM 端到端数据流：左栏为原始桌面多模态快照，中栏为带置信度的前景与背景命题集合，右栏为检索学生关系后生成的主动代发消息建议（注：图中 `Confidence-weighed` 为原课件拼写笔误，应为 `Confidence-weighted`）。

> [!note] 课堂彩蛋说明（切勿误当拼写错误）
> 讲者在 `00:21:30–00:21:40` 特意笑着提醒听众细看本页背景里的“彩蛋（Easter egg）”。因为这套幻灯片由论文一作 Omar Shaikh 协助制作（右下角 `Slides credit to Omar Shaikh`），他在演示界面中刻意埋入了几个无伤大雅的谐音梗与幽默命题：`Bichael Mernstein` 是合作导师 **Michael Bernstein** 首字母互换，`Yiyi Dang`（见第 4 章）是 **Diyi Yang** 首字母互换，背景里还藏着 `Favorite student is Omar Shaikh (1.0)`、`All students want to work with Diyi (0.9)` 和 `Pretentious about food options`。在正式论文引注中均使用真实姓名。

### 3.3 GUM 的四步 LLM 参数化流水线

底层工程上，GUM 的每一个处理步骤都由大语言模型提示词参数化（LLM-parameterized）串联而成，在每个时间步执行四步闭环，最终维护一个完全位于用户本地的**本地用户模型（Local User Model）**：

1. **Observe and Audit（观察与隐私审计）**：先对屏幕截图进行细粒度文本转录（`Transcribe screenshots in detail`），紧接着执行基于**情境完整性（Contextual Integrity）**的隐私审计（将在第 6 章深入展开），在进入模型前直接拦截高敏感信息——例如放行工作催促消息 `@diyi, where is your talk slides?`，同时用红叉直接丢弃银行账单窗口 `Bank statement: -$23,456`。
2. **Propose（提出新命题）**：基于通过审计的屏幕观察，生成候选新命题及初始置信度（如 `Procrastinated on slides for the talk | 0.7`）。
3. **Retrieve（检索已有命题）**：如同 [P03 检索增强生成（RAG）](../03-检索增强生成/note.md) 中的语义检索，从历史记忆库中拉取与当前新命题语义相关的已有命题（例如 `Likes making funny slide decks | 0.5`、`Working with Bichael Mernstein on GUMs | 0.8`、`Excited about speaking at AACL | 0.7`）。
4. **Revise（修订、合并与更新置信度）**：综合新观察与检索出的历史命题，决定跳过（skip）、更新置信度（update，如两条命题分别更新为 `0.7` 与 `0.4`），或合并语义重复项（merge，如橙框高亮的 `Excited about attending AACL 2025 | 0.8` 标记为 `Duplicate merged`）。

![GUM 的四步 LLM 参数化流水线：Observe & Audit、Propose、Retrieve 与 Revise](figures/l19_22_gum_llm_pipeline.png)
[00:21:40–00:22:32](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=1300) — 顶部先在 `Observe and Audit` 拦截银行账单（红叉）只保留合规观察；下方 `Propose → Retrieve → Revise` 完整演示了新命题生成、相似历史命题检索，以及置信度动态更新与重复项合并机制。

### 3.4 GUMBO：本地主动私有助手与期望效用打扰决策

在持续演化的本地用户模型 GUM 之上，斯坦福团队进一步构建了端到端的主动私有助手 **GUMBO**（*Proactive and Private Assistant on top of GUM*）。因为原片介绍 GUMBO 架构概览页（`00:22:32–00:22:42`）全程被底部字幕压盖，此处将原页结构与正式论文引注完整转录如下：

- **输入（本地 `GUM` 命题库）**：`Procrastinated on slides for the talk | 0.6`、`Favorite student is Omar Shaikh | 0.8`、`Working with Bichael Mernstein on GUMs | 1.0`。
- **处理与输出（`GUMBO` 主动建议卡片）**：`Searching across all students` → *`"I drafted a message to your student Omar: if you send it, he will finish talk slides for you"`*。
- **论文出处**：Omar Shaikh, Shardul Sapkota, Shan Rizvi, Eric Horvitz, Joon Sung Park, Diyi Yang, and Michael S. Bernstein, *"Creating General User Models from Computer Use"*, **UIST 2025（Best Paper Honorable Mention）**。

讲者随即点出最核心的问题——**GUMBO 何时应该主动弹出建议？** 课堂上她先笑着问大家还记不记得微软 Office 早年的回形针小助手 **Clippy**，评价它其实“生不逢时、理念超前”，而它之所以成为一代人眼中“烦人打扰”的代名词，正是因为缺乏精准的打扰决策机制。GUMBO 直接继承第 1 章 Horvitz (1999) 的混合主动期望效用框架，设定当且仅当**打扰的期望效用严格大于不打扰的期望效用**时才触发主动建议：

$$\mathbb{E}[U_{\text{interrupt}}] > \mathbb{E}[U_{\neg\text{interrupt}}]$$

其中两者的期望效用展开如下：

$$\mathbb{E}[U_{\text{interrupt}}] = P(\tau) \cdot B + \big(1 - P(\tau)\big) \cdot (-C_{FP})$$

$$\mathbb{E}[U_{\neg\text{interrupt}}] = P(\tau) \cdot (-C_{FN}) + \big(1 - P(\tau)\big) \cdot 0$$

符号定义如下：
- $\tau$：当前候选主动建议（suggestion）；
- $P(\tau) \in [0, 1]$：该建议对用户确实有用的置信度（Confidence that the suggestion is useful）；
- $B > 0$：用户采纳并完成一条有用建议带来的收益（Benefit of completing a useful suggestion）；
- $C_{FP} > 0$：假阳性代价，即推送一条无用建议打扰用户所造成的负效用（Cost of false positive / unhelpful suggestion，公式中带负号 $-C_{FP}$）；
- $C_{FN} \ge 0$：假阴性代价，即明明有一条有用建议却因沉默而错失所造成的负效用（Cost of false negative / missed helpful suggestion，公式中带负号 $-C_{FN}$）。

![GUMBO 的期望效用打扰触发条件与 Clippy 隐喻](figures/l19_23_gumbo_when_to_suggest.png)
[00:22:42–00:25:43](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=1362) — 右上角 Clippy 漫画调侃其历史声誉，主体展示 GUMBO 触发不等式与四项参数语义；将其与第 1 章 Horvitz 矩阵对照可见，令 $u(\neg A,\neg G)=0, u(A,G)=B, u(A,\neg G)=-C_{FP}, u(\neg A,G)=-C_{FN}$ 即得完全等价形式。

> **补充推导：GUMBO 最优置信度阈值 $P^*(\tau)$ 及其与传统特征工程的本质差异**
>
> 将两条期望效用代入不等式 $\mathbb{E}[U_{\text{interrupt}}] > \mathbb{E}[U_{\neg\text{interrupt}}]$：
>
> $$P(\tau) B - \big(1 - P(\tau)\big) C_{FP} > -P(\tau) C_{FN}$$
>
> 将含 $P(\tau)$ 的项移至左侧、常数项移至右侧：
>
> $$P(\tau)(B + C_{FP} + C_{FN}) > C_{FP} \iff P(\tau) > P^*(\tau) = \frac{C_{FP}}{B + C_{FP} + C_{FN}}$$
>
> 这一闭式阈值直观刻画了三个工程杠杆：提高有用建议的收益 $B$ 或错失帮忙的损失 $C_{FN}$ 会**降低**打扰门槛；而当用户处于深度专注导致误打扰代价 $C_{FP}$ 翻倍时，阈值 $P^*(\tau)$ 会迅速向 $1$ 攀升。
>
> 讲者在 `00:24:37–00:25:41` 强调了**过去十余年与当下的关键范式跃迁**：以前无数研究团队和公司都想把这条公式落地，但只能靠手工特征工程，分别训练独立子模型去估计 $P(\tau)$、$B$、$C_{FP}$ 与 $C_{FN}$，最后拼回公式时极易爆发严重的**误差级联（error cascade / compound errors）**；而在大模型时代，本地用户模型（GUM）本身充当了一个**统一的元模型（meta-ish model）**，系统可以直接向 GUM 联合询问并估计 $P(\tau)$、$B$、$-C_{FP}$ 等参数，从而形成正向飞轮：**用户模型越准确 → 效用参数估计越精准 → 主动介入越恰当 → 用户反馈进一步强化用户模型。**

### 3.5 实证评估：GUM 准确性、保守校准与 GUMBO 实地研究

GUM 与 GUMBO 的有效性经过了两层递进式评估。

第一层评估直接检验 **GUM 命题本身准不准、置信度是否校准**。研究团队在来自 `18` 名参与者的 `3,600` 封真实邮件上评估了 GUM 的推断结果：

- **总体准确率**：高达 **`76.2%`**；
- **校准曲线特征**：将模型输出的置信度按 `0.1` 到 `1.0` 分箱（纵轴为对应分箱内的真实准确率，蓝色虚线 $y=x$ 为完美校准），实际折线几乎全程位于对角线上方的 **`Under-confident`（欠自信/保守）区域**（例如标称置信度 `0.3` 时实际准确率约 `0.71`，标称 `0.5` 时约 `0.71`，标称 `0.7` 时约 `0.89`，仅 `0.9` 处紧贴对角线下方约 `0.87`，`1.0` 处达 `1.00`）。

讲者特别强调，**对于主动式用户建模而言，略微偏向欠自信（conservative / under-confident）恰恰是理想属性**：我们宁愿系统只在非常有把握时才给出高置信度、避免因过度自信（over-confident）而把幻觉臆测强加给用户并贸然打扰。

![GUM 邮件数据集准确率与欠自信校准曲线](figures/l19_24_gum_accuracy_calibration.png)
[00:25:43–00:26:22](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=1543) — 左侧列出 18 名参与者 3,600 封邮件的 `76.2%` 准确率；右侧校准图中橙色 `Actual` 折线整体位于蓝色虚线 `Perfect Calibration` 上方，表明 GUM 的置信度估计偏保守、不易过度自信。

第二层评估是对完整主动助手 **GUMBO** 开展的真实部署研究（`5` 名用户连续使用一周以上）。讲者提醒，评估主动式系统不能只盯着冷冰冰的定量表格，必须结合**定性研究（qualitative study）**观察真实体验中的惊喜与不适：

- **定量主观评分（1–7 分 Likert 量表）**：全部用户都对能够综合大段上下文的主动建议感到兴奋，其中 **`10%` 获得满分 `7`**，**`46%` 被评为有用（$\ge 5$）**。
- **大胆且有主见的深层洞察（`Bold and Opinionated`）**：系统不仅记住了琐碎操作，还提炼出连用户自己都颇感惊讶的高层画像，例如 `P1` 正在为研究项目修 bug 发愁、`P3` 在日常沟通中明显优先回复导师而非其他人。
- **跨语种上下文整合的“惊艳时刻（banger situation）”**：一位准备搬去西雅图实习的参与者给出了如下原话反馈：
  > *"It knew what our budget was; where we were moving; that I was worried about this move. It worked backward from our move-in date, planned a schedule, and identified moving services. And half of my conversation wasn't in English."*

讲者以此再次凸显主动式与被动式的体验鸿沟：在被动式助手里，这位学生必须先自己想清楚搬家要准备哪些环节，再把预算、搬入日期、焦虑情绪和零散的外语聊天记录全翻译汇总成一段冗长的英文提示词；而主动式智能体在后台跨越了多段甚至多语言对话，自动倒推时间表并给出搬家服务方案，这正是“魔法时刻（magical moment）”的来源。

![GUMBO 一周实地研究定量评分与定性用户反馈](figures/l19_25_evaluating_gumbo.png)
[00:26:22–00:28:22](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=1582) — 左侧为 1–7 分 Likert 分布（`10%` 满分 7，`46%` $\ge 5$）；右上展示模型提炼的 P1/P3 高层洞察；右下蓝色框记录了跨语种西雅图搬家规划的真实用户原话。

### 3.6 课堂 Q&A：当用户命题过时或冲突时怎么办？

> [!quote] 课堂核心 Q&A：GUM 的记忆时效、冲突与偏好演变（`00:28:20–00:30:01`）
> **学生提问**：GUM 似乎和一般智能体记忆面临同样的问题——关于用户的命题可能会**过时（out of date）**或彼此冲突；而且在主动式智能体里，这可能会造成更严重的负面影响，因为它会据此**主动采取行动**来“帮你”。系统是怎么处理的？
>
> **Diyi Yang 回应**：这正是当前最核心的难题之一。现阶段 GUM 采取了三项工程缓解措施：
> 1. **滑动时间窗口与持续更新**：当前系统默认只保留近 **2–3 周** 内发生的信息，并随新观察不断滚动修订。
> 2. **置信度分级并存**：相互竞争的信息不必粗暴二选一，而是各自携带不同置信度供后续决策权衡。
> 3. **情境描述符（contextual descriptors）**：把命题与具体语境绑定（例如某人在成年后的特定情境下说过不喜欢冰淇淋，未必推翻他在另一语境下的偏好），用上下文情境消解表面矛盾。
>
> 但讲者坦诚指出，这仍是未解的开放挑战：**人类是持续演变的（people are evolving）**，偏好会随人生阶段与项目周期改变，尤其是在旧习惯向新习惯切换的**边界时刻（at the boundaries）**，现有系统依然极易判断失误。

这段讨论的深刻之处在于，它把记忆一致性从“检索是否答错问题”提升到了“主动系统是否会基于过期画像错误介入现实生活”的安全高度——也为后文第 5 章的在线快速反馈学习与第 6 章的遗忘机制埋下伏笔。

### 自测

在 GUMBO 主动编程助手场景中，设单次有效建议的收益为 $B = 9$，误打扰成本为 $C_{FP} = 8$，错失帮助的代价为 $C_{FN} = 3$。

1. 推导并计算该场景下的最优打扰置信度阈值 $P^*(\tau)$。
2. 假设本地 GUM 存在类似本讲校准曲线的**欠自信（under-confident）**偏差：对某条候选建议，模型输出的原始置信度为 $\hat{P}(\tau) = 0.30$，而该分箱的真实经验准确率为 $P_{\text{true}}(\tau) = 0.71$。请分别计算直接代入 $\hat{P}(\tau)$ 与代入校准后 $P_{\text{true}}(\tau)$ 时的期望效用与决策结果，并权衡欠自信校准的利弊。
3. 如果某位用户在四周前结束了一门使用 Python 的课程、最近一周全面转向 Rust 开发，但系统未启用时间窗口与情境描述符，GUM 的 `Retrieve → Revise` 环节和 GUMBO 的主动建议可能出现什么具体失效？

### 参考解答

1. **计算阈值 $P^*(\tau)$**：
   $$P^*(\tau) = \frac{C_{FP}}{B + C_{FP} + C_{FN}} = \frac{8}{9 + 8 + 3} = \frac{8}{20} = \mathbf{0.40}\; (40.0\%)$$
2. **欠自信估计对期望效用决策的实际影响**：
   - **直接代入原始欠自信估计 $\hat{P}(\tau) = 0.30 < 0.40$**：
     $$\mathbb{E}[U_{\text{interrupt}}] = 0.30(9) + 0.70(-8) = 2.70 - 5.60 = -2.90$$
     $$\mathbb{E}[U_{\neg\text{interrupt}}] = 0.30(-3) = -0.90$$
     由于 $-2.90 < -0.90$，系统选择**保持沉默**。
   - **代入校准后真实概率 $P_{\text{true}}(\tau) = 0.71 > 0.40$**：
     $$\mathbb{E}[U_{\text{interrupt}}] = 0.71(9) + 0.29(-8) = 6.39 - 2.32 = +4.07$$
     $$\mathbb{E}[U_{\neg\text{interrupt}}] = 0.71(-3) = -2.13$$
     行动净收益高达 $+4.07 - (-2.13) = \mathbf{+6.20}$，本应**果断介入**！
   - **权衡诊断**：欠自信就像一道天然的“保守安全垫”，在 $C_{FP}$ 极高、需要严防骚扰和幻觉臆测时极具保护价值；但它并非没有代价——当系统严重欠自信且 $B$ 与 $C_{FN}$ 较大时，会把大量本应带来高正收益的建议压到阈值 $P^*$ 以下，推高假阴性（漏帮）损失。常见错误是误以为“欠自信永远比校准准确更好”，实际上最优长期目标是在避免过度自信的前提下尽可能贴近完美校准。
3. **偏好边界切换失效**：若缺乏 2–3 周时间衰减与项目情境限定，旧命题 `"Primary language is Python (0.95)"` 会因高历史置信度在 `Retrieve` 中持续占优，既在 `Revise` 中压低新 Rust 命题的置信度，又导致 GUMBO 在用户编写 Rust 代码时错误地给出 Python 工具链或库建议，正印证了课堂 Q&A 中提到的偏好切换边界难题。

### 本章小结

- **适用条件**：当用户需求隐含在跨应用、跨语言的日常屏幕行为中（而非显式 Webhook）时，基于 LLM 流水线的本地用户模型（GUM）可将非结构化快照转化为带置信度的结构化命题，并以统一元模型驱动 GUMBO 期望效用门控。
- **核心局限**：仅依靠过去命题的静态描述仍难刻画用户在未来几分钟内的细粒度操作轨迹，且面临命题过期与偏好边界漂移的挑战；下一章将转向显式的**长上下文下一步行动预测（LongNAP）**。

---

## 第 4 章：预测层——长上下文下一步动作预测（LongNAP）与自监督反馈闭环

### 4.1 显式预测的定位、免责声明与 LongNAP 端到端演示

进入第 4 个模块之前，讲者先给出一条非常务实的**免责声明（`00:30:13–00:31:02`）**：**并非所有主动式智能体都必须拥有显式的动作预测（Next Action Prediction，NAP）阶段**——如第 2 章所示，依靠事件触发器（triggers）或常驻目标（standing goals）同样可以驱动主动协助。那为何仍要专门研究“预测用户接下来在电脑上会做什么”？

原因有二：
1. **通用底座替代脆弱手写规则**：如果模型具备跨应用预测用户未来行为序列的能力，系统就无需针对每一个软件场景编写大量脆弱的 `if-else` 触发规则。
2. **既预测“会做什么”，也识别“本就会做什么”**：讲者在 `00:31:50–00:32:10` 点出一个常被忽视的深刻洞见——如果用户下一秒本来就在自己修正某个拼写错误（typo）的轨迹上，此时智能体跳出来说“我觉得你应该改一下这个拼写错误”，非但毫无帮助，反而是纯打扰！因此，准确的轨迹预测不仅决定“提前准备什么”，更帮助系统判断**何时应当保持沉默**。

看一个来自斯坦福团队 **LongNAP**（*Learning Next Action Predictors from Human-Computer Interaction*，COLM 2026）的端到端演示场景：

1. **初始桌面与突发事件**：用户正在休息、在 YouTube 上观看 *Basics with Babish* 的冰淇淋教学视频，此时桌面弹出 Slack 消息窗口，两位导师接连发来催促：
   - **`Bichael Mernstein`（5:29 PM）**：`NO TIME FOR NEW IDEAS` / `SEND UPDATES SEND UPDATES SEND UPDATES SEND UPDATES`
   - **`Yiyi Dang`（5:43 PM）**：`please ensure that the curve is going UP and TO THE RIGHT ONLY. No other curves allowed.`（注：与第 3 章相同，系论文作者对导师 Michael Bernstein 与 Diyi Yang 姓名的幽默谐音彩蛋。）

![LongNAP 演示场景：用户休息看视频时收到导师 Slack 催促消息](figures/l19_26_longnap_demo_slack.png)
[00:31:03–00:31:15](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=1863) — 突发跨应用触发场景：正在休整的用户在 Slack 收到两位导师要求立即汇报实验曲线的紧急消息，界面随即抛出核心问题 *What will the user do next?*

2. **显式思维链推理（`<think>`）与 5 分钟动作序列预测（`<actions>`）**：原片中两段逐字打字动画的末尾闭合标签均被硬字幕覆盖，此处完整逐字转录终态输出（注：原演示中 `<think>` 终态将 Slack 里的谐音 `Bichael Mernstein` 写成了 `Michael Mernstein`）：

```text
Our model (LongNAP) thinks to predict...
<think>
The user is currently watching an ice cream video on break.

They've just received urgent messages from Yiyi Dang and Michael Mernstein in Slack requesting results.

Based on past behavior, they'll likely navigate to Weights & Biases next to check experiment logs, and use Claude to help.
</think>
```

```text
...then predicts what's next
<actions>
• Navigate to wandb.ai
• Select project titled "longnap-online Work..." in Google Chrome
• Scroll down the Weights & Biases dashboard to view more charts
• Open Claude and paste charts from Weights & Biases into chat window for summary
• Switch back to the "Ice Cream |" YouTube tab in Google Chrome
</actions>
```

3. **论文总体框架与候选轨迹排序**：LongNAP 将用户的长期历史习惯（如“每天早晚查邮件”“收到审稿意见后会发给合作者分工”）输入长上下文下一步动作预测器，输出推理链并生成多条未来动作候选轨迹；随后以真实发生的未来轨迹（`Visits WanDB → Messages collaborators`）作为真值给出奖励评分——`Candidate 1`（`Visits WanDB → Messages advisors`）获高分 `reward = 0.81`，`Candidate 2`（`Visits WanDB → Turns off computer`）仅获 `0.34`，而继续看冰淇淋视频的 `Candidate N` 得 `0.00`。

![LongNAP 论文标题、作者团队与 Past-Reasoning-Future 框架总览](figures/l19_27_longnap_paper_overview.png)
[00:31:15–00:31:39](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=1875) — 论文 *Learning Next Action Predictors from Human-Computer Interaction*（Omar Shaikh 等 11 位作者，Stanford / HPI / NYU）总体框架：基于过去上下文进行显式推理，并对未来动作候选序列按真实发生结果赋以连续奖励值（`0.81` / `0.34` / `0.00`）。

### 4.2 下一步动作预测（NAP）的数学形式化与时间视野

从数学上看，**下一步动作预测（Next Action Prediction，NAP）** 定义在带时间戳的多模态交互事件序列 $\mathcal{E} = \{e_1, e_2, \dots, e_T\}$ 之上。每个事件由动作描述与对应屏幕截图组成，例如早晨连续按掉闹钟的序列：

$$\mathcal{E} = \begin{cases} e_1 = (\texttt{snoozes alarm},\; \texttt{img\_1.png})_{07:00}, \\ e_2 = (\texttt{snoozes alarm},\; \texttt{img\_2.png})_{07:01}, \\ e_3 = (\texttt{snoozes alarm},\; \texttt{img\_3.png})_{07:02}, \\ \vdots \end{cases}$$

给定近期上下文事件序列，模型按条件概率分布采样预测未来事件（如继续贪睡、关闭闹钟、打开手机）：

![NAP 事件序列定义与闹钟场景条件预测示例](figures/l19_28_next_action_prediction_formulation.png)
[00:31:39–00:32:34](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=1899) — 正式将人机交互表示为带时间戳与截图的事件序列 $\mathcal{E}$，并用条件策略 $p_\theta^\pi$ 在给定最近上下文时预测未来若干事件（底注出处：Shaikh et al., COLM 2026）。

将其一般化为固定过去窗口与未来预测视野的形式化目标：在时刻 $t$，系统读取过去长度为 $k$ 的近期事件历史 $\mathcal{E}_{t-k:t}$，通过视觉语言模型策略 $p_\theta^\pi$ 预测未来长度为 $h$ 的事件序列 $\widehat{\mathcal{E}}_{t+1:t+h}$：

$$\widehat{\mathcal{E}}_{t+1:t+h} \sim p_\theta^\pi\!\left(\cdot \;\middle|\; \mathcal{E}_{t-k:t}\right)$$

符号定义如下：
- $\mathcal{E}_{t-k:t}$：截至时刻 $t$、回溯长度为 $k$ 的近期上下文事件历史（`Past context window size`，例如过去 2 分钟或 5 分钟）；
- $\widehat{\mathcal{E}}_{t+1:t+h}$：模型预测的未来长度为 $h$ 的下一步动作序列（`Future context window size`，例如未来 1 秒、3 分钟或 5 分钟）；
- $p_\theta^\pi$：参数为 $\theta$ 的视觉语言模型（VLM）预测策略。

讲者特别提醒了**时间视野 $h$ 的物理限制**：预测未来 1 秒至 3–5 分钟是现实可行的，但若试图直接预测 1 小时后的精确桌面操作，环境分支与外部突发扰动会呈指数级发散，预测难度急剧攀升。此外，除了端到端微调策略模型，也可以通过提示词工程总结过去上下文再做预测（但后文实验将证明纯提示词远远不够）。

![NAP 通用数学形式化：过去窗口 k、未来视野 h 与 VLM 策略](figures/l19_29_formulate_nap.png)
[00:32:34–00:33:30](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=1954) — 用色块清晰拆解核心公式的五个组成部分：预测目标 $\widehat{\mathcal{E}}_{t+1:t+h}$、未来窗口 $h$、VLM 策略 $p_\theta^\pi$、过去窗口 $k$ 及近期历史上下文 $\mathcal{E}_{t-k:t}$（注：图中右下 `Context;` 为原课件微小标点瑕疵，语义同冒号）。

### 4.3 数据底座：NAPsack 自动化采集与 VLM 标注流水线

要训练或评估长上下文 VLM 动作预测器，首先面临严重的数据瓶颈：人工逐秒标注数千小时屏幕录像成本不可承受。为此团队设计了自动化数据构建流水线 **NAPsack**，包含三步：

1. **Collect（多模态采集）**：除屏幕截图外，同步采集操作系统的底层输入输出（IO）事件流——键盘敲击（`Key`）、鼠标移动（`Move`）、点击（`Click`）与滚轮（`Scroll`）。底层 IO 信号补齐了单看静态截图无法分辨的精确动作边界。
2. **Compress（压缩合并）**：把高频冗余的像素流与连续微小鼠标抖动压缩为语义事件片段。
3. **Annotate（VLM 自动标注）**：由视觉语言模型将压缩后的多模态片段转写为自然语言动作标签，例如 *"Dragged a blue rectangle on a frame in Figma."* 或 *"Scrolled down and pressed CTRL+V"*。

整套数据集依托斯坦福的 **Screenomics** 项目（追踪超过 `1,000` 人、历时逾 `1` 个月的真实日常屏幕记录，见后文 Q&A #1），研究团队从中随机抽取了 **`20` 位用户**的连续使用数据，即便仅 20 人也产出了极为庞大的规模：**`1,800` 小时屏幕使用、`190 万（1.9M）` 张截图、`36 万（360K）` 条标注动作**。

![NAPsack 交互数据采集、压缩与 VLM 自动标注流水线](figures/l19_30_napsack_pipeline.png)
[00:33:30–00:34:23](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=2010) — `Collect → Compress → Annotate (VLM)` 三阶段流水线将原始截图与键鼠 IO 转化为自然语言动作事件流，底部列出 20 位随机抽样用户的惊人数据体量（`1800h / 1.9M screenshots / 360K annotated actions`）。

### 4.4 LongNAP 两阶段推理与“等待即奖励”自监督闭环

有了数据之后，为何不能只靠标准的监督微调（SFT）直接把用户习惯“背进”模型权重里？讲者在 `00:34:30–00:36:03` 揭示了 LongNAP 的两条核心设计原则：

1. **上下文学习（ICL）远快于权重更新（Weight-based / Latent Learning）**：用户的项目、截止日期和短期工作模式每天都在变，纯靠反复修改参数权重来吸收新习惯既慢又昂贵；相反，**上下文学习（In-Context Learning）几乎可以瞬间生效**——只要把该用户最相关的历史推理轨迹检索出来放进上下文窗口，模型立刻就能适配新模式。
2. **“只需观察并等待”即可获得免费自监督奖励（Self-supervised Reward）**：与一般对齐任务需要昂贵人工标注偏好不同，动作预测拥有得天独厚的免费真值——**只需等待几秒到几分钟，看看用户接下来真实做了什么**，就能直接对比预测候选序列与真实轨迹，产出细粒度奖励信号（如前文所示 `0.81 / 0.34 / 0.00`）。

![LongNAP 整体架构与自监督候选奖励打分机制](figures/l19_31_longnap_architecture.png)
[00:34:23–00:36:03](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=2063) — LongNAP 将“历史习惯上下文”通过显式推理桥接到“未来动作预测”，并以等待后观测到的真实未来动作对多条候选轨迹自动打分（`0.81 / 0.34 / 0.00`）。

为了把“历史检索”和“未来预测”有机耦合，LongNAP 将单步推理显式拆解为**两阶段推理（Reasoning to Retrieve + Reasoning to Predict）**与**记忆回写闭环**：

$$z^{\text{retrieve}} \sim p_\theta\!\left(\cdot \;\middle|\; \mathcal{E}_{t-k:t}\right), \qquad D = \mathcal{R}\!\left(z^{\text{retrieve}}\right)$$

$$z^{\text{predict}} \sim p_\theta\!\left(\cdot \;\middle|\; \mathcal{E}_{t-k:t},\; z^{\text{retrieve}},\; D\right), \qquad \mathcal{E}_{t+1:t+h} \sim \pi_\theta\!\left(\cdot \;\middle|\; \mathcal{E}_{t-k:t},\; D,\; z^{\text{predict}}\right)$$

符号定义如下：
- $z^{\text{retrieve}}$：第一阶段**检索推理链**，模型先分析当前近期事件 $\mathcal{E}_{t-k:t}$（例如“刚收到与合作者合写论文的审稿意见”），推理出应当去长期记忆中查哪类过往行为；
- $\mathcal{R}(\cdot)$ 与 $D$：记忆检索器及返回的相关历史记忆集合 $D$（例如 `Prefers using Slack to collaborate`、`Monitors paper experiments on WanDB`、`Delegates work amongst collaborators`）；
- $z^{\text{predict}}$：第二阶段**预测推理链**，综合当前事件、检索思考与检索结果 $D$，推演用户接下来的具体意图（例如“按以往模式，用户会先在 Slack 给合作者分工，并核对哪些消融实验已经跑完”）；
- $\pi_\theta$：预测动作序列的条件分布，生成具体多步操作（如 `Scrolls through Weights and Biases Dashboard → Opens Slack and navigates to #research → Messages collaborators with outstanding TODOs`）。（*符号衔接注*：与第 4.2 节的高层记号 $\widehat{\mathcal{E}}_{t+1:t+h} \sim p_\theta^\pi(\cdot \mid \mathcal{E}_{t-k:t})$ 对应，此处沿用原页简化记号，省去了预测值顶帽、将整体策略 $p_\theta^\pi$ 拆写为推理分布 $p_\theta$ 与动作输出分布 $\pi_\theta$，且第一阶段检索思考 $z^{\text{retrieve}}$ 的信息已通过检索结果 $D$ 与第二阶段思考 $z^{\text{predict}}$ 间接汇总至末步条件分布。）

最精妙的是右侧那条虚线闭环：当系统“观察并等待（watching and waiting）”获得高奖励验证（例如图中 `reward = 0.94 ✓`）后，**这条经过现实检验的高分推理轨迹会直接回写进用户的 `Memory` 库**，在下一次面对相似情境时作为高价值 ICL 范例被重新检索出来！

![LongNAP 两阶段检索-预测推理公式与自监督记忆回写闭环](figures/l19_32_longnap_retrieve_predict.png)
[00:36:03–00:36:58](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=2163) — 左侧列出两阶段推理的四条核心公式与底行核心结论 `You get reward by just "watching and waiting"`；右侧完整追踪了从检索推理、拉取记忆、预测推理到高分轨迹（`reward = 0.94`）虚线回写 `Memory` 的闭环。

### 4.5 实验评估：基准对比、个体可预测性差异与跨两周长程检索

在展示评测结果前，讲者先给出了一个重要的工程与隐私前提：屏幕交互数据极度敏感，因此研究团队在挑选评测底座模型时受到严格约束——**只能选用可本地自托管的开源模型（如 Qwen VL），或与提供方签署了 ZDR（Zero Data Retention，零数据留存）协议的云端接口（如 Gemini）**。

> [!note] 工程先修补齐：什么是 ZDR（Zero Data Retention，零数据留存）？
> 普通云端模型 API 默认可能会在服务器端留存调用日志若干天（用于滥用排查甚至产品改进）。**ZDR（零数据留存）**是模型服务商与机构签署的企业级合规协议，承诺请求内容在内存完成推理后立即销毁、不落盘保存日志，也不进入后续模型训练语料——这是在合规框架下用云端强模型研究敏感桌面屏幕数据的底线要求。

核心定量与定性发现如下：

1. **显著超越所有基线**：在 Judge Score（裁判打分，详见 [P15 LLM-as-Judge 与评测基础设施](../15-LLM-as-Judge%20与评测基础设施/note.md)）上，基于 Qwen VL 构建的 **LongNAP 达到 `0.37`**，较同底座的 `SFT (0.21)`、`few-shot (0.20)`、`zero-shot (0.18)` 几乎翻倍，也显著超越了闭源 `Gemini few-shot (0.27)` 与 `Gemini zero-shot (0.26)`。标题报告相对最强基线的提升为 **`39.4%`**（*核验注*：直接用柱顶两位小数计算为 $(0.37 - 0.27)/0.27 \approx 37.0\%$，`39.4%` 来自论文未四舍五入的精确均值，例如 $0.375 / 0.269 - 1 \approx 39.4\%$）。这一结果直接印证了前文论断：单靠静态 SFT（`0.21`）难以捕捉动态个人习惯，必须依靠检索式长上下文推理与自监督记忆积累。
2. **个体可预测性存在巨大分化（`Some users are more predictable than others`）**：右侧针对 20 位用户独立迭代 `0–10` 个 Epoch 的学习曲线显示，平均 Judge Score 从初始约 `0.20` 稳步爬升至 Epoch 10 的约 `0.37`；但单个用户 `User u_i` 的最终得分跨度极宽（约 **`0.28` 到 `0.46`**）——作息与工作流高度规律的“习惯型用户”远比行为高度发散的用户更容易预测。

![LongNAP 基准评测对比与 20 位用户个体可预测性学习曲线](figures/l19_33_longnap_results.png)
[00:36:58–00:37:49](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=2218) — 左柱状图展示 LongNAP（`0.37`）大幅领先 Qwen VL 的 SFT/few-shot/zero-shot 及 Gemini 基线；右曲线图展示 20 位用户的个性化迭代轨迹（均值蓝线与 `±1 Std` 阴影），凸显不同用户天生的可预测性差异。

3. **长程跨天检索与习惯推理可视化**：观察模型在推理时实际检索了哪些历史时刻，可以发现它并非只盯住最近几分钟，而是经常跨越数天乃至整整两周（如 **`Mar 30th` 到 `Apr 13th`**）回溯同一习惯模式的过往片段。底部的两段定性推理案例印证了模型对跨天工作流的捕捉：
   - **例 1（绿框）**：识别出用户常在填写在线调查问卷的同时整理 `Yahoo Mail` 收件箱，按惯例会点击问卷中的 `"Next"` 或 `"Continue"` 按钮并回到邮箱处理邮件；
   - **例 2（黄框）**：识别出用户系统性地浏览交互式地图、查看房源详情页照片，并据此预测其查看多处房产的连续浏览路径（*注：原课件模型输出保留了微小英文语法瑕疵 `goes ... view`，实意为 `views`*）。

![LongNAP 跨两周历史检索连线可视化与两条定性推理案例](figures/l19_34_longnap_retrieval_qual.png)
[00:37:49–00:38:40](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=2269) — 顶部双时间轴连线图揭示预测当前动作往往跨越两周（`Mar 30th–Apr 13th`）调用历史记忆；底部绿、黄两段文本展示了模型提炼出的具体日常操作惯性。

### 4.6 课堂深度 Q&A 四连问：数据伦理、推荐系统对比与数字孪生

在 `00:38:40–00:44:15` 间，台下同学围绕 LongNAP 接连提出了四个切中要害的深度问题（其中第 3 题首句与第 4 题无麦提问均已通过原始音轨增益复核完整补全）：

> [!quote] 课堂 Q&A 四连问实录（`00:39:06–00:44:15`）
> **Q1（数据采集与 20 人设计）**：你们做这项研究时，为何以及如何设计只采集 20 人的屏幕数据？
> **Diyi Yang**：底层数据来自斯坦福的 **Screenomics** 长期项目，该项目追踪了**超过 `1,000` 人、历时超过 `1` 个月**的真实屏幕使用记录。我们只是从中**随机抽取了 `20` 位用户**——即便用户数不多，连续录屏产生的数据量也已非常庞大（`1,800` 小时、`190 万` 截图）。
>
> **Q2（直白行为描述的心理不适与隐私-效用权衡）**：哪怕预测是客观的，被人把每个动作逐条描述出来还是让人觉得很怪异甚至情感不适，系统该如何面对？
> **Diyi Yang**：两点回应。第一，这些推理是在模型后台静默运行的，长期愿景是完全运行在用户**本地端侧模型（local model / on-device agent）**上（第 6 章详述）。今天智能体的最大瓶颈就是“太不了解你”——如果它只看你的编程智能体（coding agent）会话，永远不可能知道你喜欢什么口味的冰淇淋；给更多上下文能换来更高效用，但也伴随更高数据暴露，这本质上是**效用与隐私的权衡（utility-privacy trade-off）**。第二，定性观察中也有不少参与者反馈，看到模型对自己的习惯总结后，反而**更了解自己了**。
>
> **Q3（与社交媒体推荐系统的本质区别）**：这很像社交媒体给用户建画像——它和推荐系统（recommender systems）到底是什么关系？
> **Diyi Yang**：推荐系统可以看作早期阶段的用户建模（看浏览记录推下一部电影、看社交圈推下一个关注对象）。**核心差异在于上下文的边界**：传统推荐系统是 **“单一上下文—单一模型—单一应用（one context, one model, one application）”**；而主动式智能体打通了**跨应用上下文**（同时知晓购物历史与编码会话），让用户模型逼真得多，也把隐私权衡推到了极致。展示 LongNAP 是为了探明“若放开上下文上限，能力极限在哪里”，并非主张每个应用都该照单全收。
>
> **Q4（无麦提问恢复：能否用于构建用户模拟器 / 数字孪生？）**：能否利用这类用户预测模型来创建**模拟用户（simulated users）**？
> **Diyi Yang**：非常棒的想法！更好的感知与预测型用户模型确实能从**数字孪生（digital twin）**视角构建高保真用户模拟器——以前我们很难刻画某人在电脑前的真实编码工作流和打字习惯，现在则成为可能（这也自然衔接了第 5 章用 `User Agent` 做合成环境评测的思路）。

### 自测

某团队仿照 LongNAP 构建了一套基于“观察并等待（watching and waiting）”自监督反馈的桌面动作预测器，固定过去上下文窗口 $k = 5\text{ 分钟}$，现在对比两种未来预测视野设置：$h_1 = 3\text{ 分钟}$ 与 $h_2 = 60\text{ 分钟}$。

1. 结合 LongNAP 的两阶段推理与记忆回写机制，从**自监督奖励延迟/信噪比**与**记忆回写质量**两个维度，解释为什么 $h_2 = 60\text{ 分钟}$ 会严重劣化系统表现。
2. 假设在该预测器上，用户 A 工作节奏高度固定（Epoch 10 的 Judge Score 为 `0.45`），而用户 B 频繁在大量无规律网页间跳转（Judge Score 为 `0.28`）。位于动作预测器下游的打扰门控（`Interrupt gate`）针对用户 A 和用户 B 应如何差异化调整策略？
3. 如果某公司直接照搬单一视频 App 的协同过滤推荐系统思路来打造跨应用桌面主动助手，为什么在“上下文结构”和“隐私边界”两方面都会遭遇根本性错配？

### 参考解答

1. **长视野 $h_2 = 60\text{ 分钟}$ 劣化机制**：
   - **奖励延迟与分支噪声爆炸**：在 $h_1 = 3\text{ 分钟}$ 下，系统只需等待 3 分钟即可收回真实动作轨迹并计算奖励，且短期内受突发外部中断影响较小；但在 $h_2 = 60\text{ 分钟}$ 下，奖励回传被强制延迟 1 小时，期间用户极可能收到临时电话、突发 Slack 消息或临时切换会议，导致模型即便在时刻 $t$ 推理完全合理，也会因不可预见的外部事件而拿到极低奖励，使梯度/筛选信号充满噪声。
   - **记忆回写（Memory Write-back）质量退化**：由于高奖励轨迹寥寥无几，或者偶然撞大运的高分轨迹混杂了大量跨任务无关步骤，回写进 `Memory` 的 ICL 示范变得冗长失焦，进而污染后续 `Reasoning to Retrieve` 阶段的检索质量。
   - **常见错误诊断**：容易只泛泛回答“1 小时太长、模型上下文装不下”，而忽略了**自监督等待闭环的信噪比与记忆回写污染**这一 LongNAP 特有机制。
2. **面向个体可预测性差异的门控适配**：
   - 对高可预测性用户 A（`0.45`）：预测轨迹置信度更高、误判率更低，可在重复性明确的工作流节点提前准备草稿或低干扰快捷建议；
   - 对低可预测性用户 B（`0.28`）：强行做长步预测极易猜错并触发高额 $C_{FP}$ 误打扰代价，门控应提高触发阈值 $P^*$、缩短辅助粒度（甚至降级回基于显式触发器或轻量被动的协作模式），避免用低准确率的“过度猜测”惹恼用户。
3. **单应用推荐系统 vs 跨应用主动助手的结构错配**：
   - **上下文结构错配**：传统推荐系统是 `1 context – 1 model – 1 app`（封闭物品池内的点击/观看排序），而桌面主动智能体需要跨邮件、日历、IDE、浏览器、文档联合推理开放式多步任务与“不该打扰的静默时机”；
   - **隐私边界错配**：单应用推荐只消费用户在平台内主动留下的交互日志，而跨应用桌面感知会同时捕获银行账单、私密聊天、第三方旁观者信息，必须引入情境完整性审计与端侧本地化（第 6 章），绝不能按互联网广告推荐的集中式云端画像逻辑照搬。

### 本章小结

- **核心突破**：LongNAP 用 NAPsack 自动化数据流水线（`1,800h / 1.9M` 截图 / `360K` 动作）、“检索推理 + 预测推理”两阶段 ICL 架构以及“观察并等待”的自监督记忆回写，把 Judge Score 从 `0.27` 推升至 `0.37`（`+39.4%`），远超静态 SFT（`0.21`）。
- **适用边界与局限**：显式动作预测适用于短中期视野（数秒至数分钟）与习惯性较强的用户；面对高度发散的用户或超长视野，预测本身天然受限。而且“猜对用户要做什么”仍不等于“该现在跳出来帮他”——如何科学评判并持续学会**何时行动、如何行动**，正是第 5 章的核心主题。

---

## 第 5 章：行动与评估层——何时介入、如何评判与 Coco 双智能体实战

### 5.1 评估主动性的四个核心维度与“无魔法阈值”原则

即便智能体看清了屏幕、建好了用户模型、预测出未来动作，最艰难的最后一公里仍是 **Act（行动与评判）**：怎么量化一个主动式智能体到底“好不好用”？讲者首先将主动性评估拆解为四个正交维度：

1. **`Timing`（时机）**：何时开口切入（`When to chime in`），以及同样重要的——何时保持沉默（`when to stay quiet`）。
2. **`Boundaries`（边界，讲者在课堂用红笔整块圈出强调）**：哪些信息**绝对不该提起或使用**，核心准则是**情境完整性（Contextual Integrity）**。
3. **`Relevance`（相关性）**：开口之后究竟提出什么内容（`What to suggest`），该建议在当下上下文中是否恰当。
4. **`Outcome`（结果）**：任务完成度（`Task completion`）与用户的真实满意度偏好（`user preference`）。

![主动性评估的四个核心维度：Timing、Boundaries、Relevance 与 Outcome](figures/l19_35_evaluating_proactivity.png)
[00:44:14–00:46:13](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=2654) — 四象限评估矩阵清晰界定了“好主动”的四重标准，讲者特意用红笔圈出右上角 `Boundaries（Contextual Integrity）` 提醒其一票否决权重（注：图中 `When to chime` 与 `Tasks completion` 为原课件微小措辞简省）。

讲者在 `00:45:21–00:46:13` 再次泼了一盆清醒的冷水：**主动式智能体并不存在一条“一刀切的魔法阈值（no magic threshold）”**。当你正全神贯注写论文时，如果一条高度紧急且价值巨大的事务抵达，打破专注是值得的；但如果弹出的是“附近冰淇淋店正在打折”（讲者自嘲本讲大概是史上提及冰淇淋次数最多的一堂课），那就是彻头彻尾的灾难。工程现实充满权衡，我们需要系统化的研究方法论去量化这些权衡。

### 5.2 奖励最大化与合成环境评测：ProactiveBench（Lu et al., 2024）

第一条量化研究路线来自 **Lu et al. (2024)**：将主动式智能体建模为一个**期望接受率最大化（reward maximization）**问题。在每个时刻 $t$：

$$P_t = f_\theta(E_t, A_t), \qquad R_t = g(P_t, A_t), \qquad \max_\theta\; \mathbb{E}[R_t]$$

符号定义如下：
- $E_t$：时刻 $t$ 的环境观测信息（由 `Environment Gym` 产生的新事件 `New Event`）；
- $A_t$：时刻 $t$ 用户的当前活动与状态；
- $P_t = f_\theta(E_t, A_t)$：参数化主动策略 $f_\theta$ 预测出的可能协助任务（`Predict Task`）；**若当前无需帮助，$P_t$ 可以为空（nothing / $\emptyset$）**；
- $R_t = g(P_t, A_t)$：基于用户是否确实需要帮助以及是否接受预测任务给出的二值或标量反馈奖励（`acceptance or rejection`）；
- $\max_\theta \mathbb{E}[R_t]$：通过优化策略参数 $\theta$ 最大化用户期望接受率。

![Lu et al. 2024 主动式智能体期望接受率最大化形式化与系统闭环](figures/l19_36_scoring_proactive_agent.png)
[00:46:13–00:47:02](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=2773) — 左侧为三步形式化公式（讲者红笔圈出输入 $E_t, A_t$ 并下划 $P_t, A_t$），右侧展示 `Environment Gym`、`User Agent`、`Proactive Agent` 与 `Memory`（历史事件+历史对话）四方交互闭环。

在真实电脑上大规模在线试错既慢又会骚扰真人，因此 Lu et al. 构建了一套**合成交互评估与训练环境（`Environment Gym`）**：从真实电脑使用轨迹出发，提取场景（`Scenario`）与具体工作（`Job`），横跨 **Coding（编程）**、**Writing（写作）**、**Daily Life（日常生活）** 三大领域；由 `User Agent` 扮演用户执行工作，`Environment Gym` 将用户动作转化为事件流（`Event`）并维护环境状态（`Env. Status`）；`Proactive Agent` 观察事件并提出预测任务，若模拟用户接受则执行动作并更新环境，循环滚动即可产出大规模交互数据。同时，研究团队先由人类标注员判断预测任务是否应当被接受，再训练一个自动**奖励模型（Reward Model）**拟合人类判断，达到 **`91.8% F1`**，从而能低成本自动为任意主动式智能体打分。

数据集精确规模如下（独立算术核验一致：$46 + 46 + 44 = 136$，$2275 + 2354 + 2161 = 6790$）：

| 子集（Subsets） | 场景数（Scenarios） | 训练 / 测试样本数（Entries Tr / Ts） |
| :--- | :---: | :---: |
| **Agent Model（总计）** | **136** | **6,790 / 233** |
| └ *Coding* | 46 | 2,275（训练） |
| └ *Writing* | 46 | 2,354（训练） |
| └ *Daily Life* | 44 | 2,161（训练） |
| **Reward Model** | — | **1,640 / 120**（拟合人类判断达 **91.8% F1**） |

![Lu et al. 2024 合成环境 Environment Gym 闭环与数据集统计](figures/l19_37_synthetic_data_env_gym.png)
[00:47:02–00:48:25](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=2822) — 上半部分呈现 `Environment Gym ↔ Proactive Agent ↔ User Agent` 合成交互闭环；左下给出 136 个场景与 6,790/233 训练测试样本明细；右下总结人类标注训练的 `91.8% F1` 自动奖励模型。

用上述合成数据微调开源模型后，在 **ProactiveBench** 上得到了极具警示意义的评测结果：

| 模型（Model） | Recall↑ | Precision↑ | Accuracy↑ | False-Alarm↓ | F1-Score↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **闭源模型（Proprietary models）** | | | | | |
| Claude-3-Sonnet | 27.47% | 37.31% | **52.42%** | 62.69% | 31.65% |
| Claude-3.5-Sonnet | 97.89% | 45.37% | 49.78% | 54.63% | 62.00% |
| GPT-4o-mini | **100.00%** | 35.28% | 36.12% | 64.73% | 52.15% |
| GPT-4o | 98.11% | **48.15%** | 49.78% | **51.85%** | **64.60%** |
| **开源模型（Open-source models）** | | | | | |
| LLaMA-3.1-8B | 98.86% | 38.16% | 39.06% | 61.84% | 55.06% |
| LLaMA-3.1-8B-Proactive | **99.06%** | **49.76%** | **52.86%** | **50.24%** | **66.25%** |
| Qwen2-7B | 98.02% | 44.00% | 43.61% | 56.00% | 60.74% |
| Qwen2-7B-Proactive | **100.00%** | **49.78%** | **50.66%** | **50.22%** | **66.47%** |

![ProactiveBench 闭源与微调开源模型基准评测结果表](figures/l19_38_proactivebench_results.png)
[00:48:25–00:49:19](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=2905) — 经合成数据微调的 `LLaMA-3.1-8B-Proactive`（`66.25%` F1）与 `Qwen2-7B-Proactive`（`66.47%` F1）均超越了 `GPT-4o`（`64.60%` F1）；讲者在课堂随后重点圈出并警示 `False-Alarm↓` 一列：即便最佳微调模型的误报率依然超过 `50%`！

> [!warning] 延伸解释与统计口径核验：ProactiveBench 的 `False-Alarm` 是 FDR（$1-\text{Precision}$），而非经典 FPR！
> 对表中全部 8 行做独立算术校验可以发现：每一行都严格满足 $\text{Precision} + \text{False-Alarm} = 100.00\%$（如 `Qwen2-7B-Proactive`: $49.78\% + 50.22\% = 100.00\%$；`GPT-4o-mini` 的 $35.28\% + 64.73\% = 100.01\%$ 仅源自两位小数舍入），且所有 F1 均严格等于 $\frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$（误差 $\le 0.01\%$）。
>
> 这表明 ProactiveBench 报告的 **`False-Alarm` 在统计学上定义的是错误发现率（False Discovery Rate，FDR）$= 1 - \text{Precision} = \frac{FP}{TP + FP}$**，即“智能体**主动发出的全部建议中，遭到用户拒绝的比例**”，而不是经典假设检验中的假阳性率（$\text{FPR} = \frac{FP}{FP + TN}$）。此外，几乎所有强模型都靠 `98%–100%` 的超高 `Recall`（几乎逢事必提）拉高了 F1，结果导致 **每提出 2 条主动建议，就有 1 条遭到用户拒绝（False-Alarm > 50%）**——这种体验在真实产品中几乎不可接受，也说明单纯靠静态合成数据微调远未攻克“时机克制”的难题。

### 5.3 解耦评测“何时帮”与“怎么帮”：Tang et al. (2026)

第二条评测路线（**Tang et al., 2026**）把主动协助干净地解耦为两个独立可测的子问题，以便诊断瓶颈究竟卡在“找时机”还是“猜内容”：

1. **Timing（何时协助 / *When to Assist*）**：基于录屏观测流判断当前时刻是否为最佳介入点，输出二元决策：
   $$B_t = f_{\text{when}}(U, O_{1:t}) \in \{0, 1\}$$
   评测指标为 Accuracy、Precision、Recall 与 F1 Score。
2. **Relevance（如何协助 / *How to Assist*）**：一旦决定介入，生成符合语境的帮助文本：
   $$C_t = f_{\text{how}}(U, O_{1:t}) \in \mathcal{V}$$
   评测指标为意图准确率（`intention accuracy`）与语义相似度（`semantic similarity`）。

符号定义如下：
- $U$：用户的静态/动态个人画像与上下文信息；
- $O_{1:t}$：截至时刻 $t$ 的历史屏幕录屏观测序列；
- $B_t \in \{0, 1\}$：时刻 $t$ 是否介入的二分类指示变量；
- $C_t \in \mathcal{V}$：从文本响应空间 $\mathcal{V}$ 中生成的具体辅助内容。

![Tang et al. 2026 将时机判断与内容生成解耦的数学形式化](figures/l19_39_timing_vs_content_formulation.png)
[00:49:19–00:50:01](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=2959) — 分别以二分类函数 $B_t = f_{\text{when}}(U, O_{1:t})$ 和内容生成函数 $C_t = f_{\text{how}}(U, O_{1:t})$ 对主动式系统的时机与相关性单独建标测评（注：原课件含轻微英文笔误 `Screen-record ... and determines` 与 `contextual appropriate`）。

在四个主流闭源模型与三种推理方法（Zero-shot、CoT、Self-Consistency）上的评测结果暴露出鲜明反差（表中**粗体**表示该列最优，*斜体*对应原表下划线次优）：

| 模型（Model） | 方法（Method） | When: Acc | When: Prec | When: Rec | When: F1 | How: Intent. Acc. | How: Sem. Sim. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| GPT-4o-mini | Zero-shot | 54.9% | 52.7% | 96.2% | 68.1% | 28.4% | 0.280 |
| GPT-4o-mini | CoT | 55.7% | 55.6% | **99.5%** | **71.3%** | 30.5% | *0.298* |
| GPT-4o-mini | Self-Consistency | 55.2% | 52.8% | 96.0% | 68.2% | 28.2% | 0.280 |
| Qwen3-Max | Zero-shot | 59.3% | 55.5% | 93.4% | 69.7% | 36.3% | 0.285 |
| Qwen3-Max | CoT | 59.8% | *59.6%* | 72.5% | 65.4% | **38.2%** | **0.305** |
| Qwen3-Max | Self-Consistency | 59.5% | 55.7% | 93.5% | *69.9%* | 36.2% | 0.285 |
| Deepseek-V3.2 | Zero-shot | **64.4%** | *60.8%* | 81.1% | 69.5% | 36.5% | 0.276 |
| Deepseek-V3.2 | CoT | *61.1%* | **60.9%** | 86.6% | **71.3%** | 35.0% | 0.287 |
| Deepseek-V3.2 | Self-Consistency | **64.4%** | *60.8%* | 81.1% | 69.6% | 36.5% | 0.276 |
| Qwen3-VL-Plus | Zero-shot | 53.0% | 51.6% | 97.0% | 67.4% | *37.1%* | 0.286 |
| Qwen3-VL-Plus | CoT | 53.5% | 54.9% | 61.3% | 57.9% | 34.4% | **0.305** |
| Qwen3-VL-Plus | Self-Consistency | 53.1% | 51.7% | 97.0% | 67.4% | 36.7% | 0.286 |

![Tang et al. 2026 When 与 How to Assist 闭源模型对比结果表](figures/l19_40_when_how_to_assist_results.png)
[00:50:01–00:50:53](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=3001) — 左右两栏对比清晰揭示能力剪刀差：`When to Assist` 的 F1 最高可达 `71.3%`（`GPT-4o-mini CoT` 与 `Deepseek-V3.2 CoT`），但 `How to Assist` 的意图准确率最高仅 **`38.2%`**（`Qwen3-Max CoT`），精准猜中用户具体意图依然极其困难。

> [!warning] 评估方法论反思：如何定义“时机判断的真值（Ground Truth）”？
> 讲者在 `00:50:25–00:50:53` 指出了这项基准自身的一个深层方法论局限：Tang et al. 将**“用户实际动手打开 AI 工具的那一时刻”**标注为 `When to Assist` 的正例真值（Ground Truth）。但在现实生活中，如果用户是在 10:15 才实在受不了去打开 AI 工具，你根本无法断言“10:13（早两分钟）、10:12（早三分钟）还是 10:16（晚一分钟）”提出建议就不受用户欢迎！**精确划定“可接受介入窗口”的边界本身，就是主动式智能体评测最难解的开放问题之一。**

### 5.4 端到端系统实战：双智能体主动系统 Coco 与深度个性化

将前面所有理念真正整合成一个可跑在日常电脑上的端到端系统，就是讲者团队与宋韩（Song Han）团队联合打造的开源项目 **Coco**（[collaborative-agents/coco](https://github.com/collaborative-agents/coco)，论文：Yijia Shao, Song Bian, Junxian Guo, Jindong Jiang, Zhen Dong, Huizi Mao, Diyi Yang, and Song Han, *"Deep Personalization: Continuous Context Observation for Local Proactive Agents"*）。

先看产品定位差异：与只围绕单次搜索词作答的 **Google AI Overview** 和局限于单个软件窗口内部被显式唤起的 **Microsoft Copilot** 不同，**Coco** 观察的是横跨 Chrome、Slack、Docs、Excel 等多应用的完整电脑使用上下文，作用域覆盖 **跨应用、跨任务与跨数天时间（`∞`）**，并在合适时刻主动介入。

![案例研究：Coco 与 Google AI Overview 及 Microsoft Copilot 的作用域对比](figures/l19_41_case_study_coco_comparison.png)
[00:50:53–00:51:19](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=3053) — 三列对比明确 Coco 的产品差异化：从单次查询（Single query）与单应用内被动唤起（Single app），扩展到跨应用、跨任务、跨时间的持续上下文观察与主动介入。

#### 5.4.1 双智能体分离架构（Dual-Agent Architecture）与结构化输出契约

Coco 在系统架构上做出了极为优雅的职责解耦——将“持续看屏幕判断时机”与“耗算力生成高质量成果”拆给两个独立智能体：

1. **端侧常驻观察者智能体（`On-device Observer Agent`）**：部署在用户本地算力设备上常驻运行，持续消化跨应用、跨标签页、跨活动的屏幕上下文，既更新记忆、推理用户意图，也负责充当 `Interrupt gate` 裁决当前是否需要触发帮助。
2. **按需执行智能体（`Execution Agent`）**：仅在观察者发出 `Trigger` 信号时才按需唤醒（可调用更强的云端大模型 API），必要时反向向观察者发起 `Retrieve Context` 拉取精准背景信息，生成可直接复用的具体成果——例如图中卡片 `DRAFT THIRD CONTRIBUTION BULLET` 替写论文的 LaTeX 贡献条目（`6.9k in / 129 out / 5.6s`，附 `Copy` 与 `Chat about it` 按钮）。

> [!note] 工程先修补齐：观察者智能体为何强制输出结构化 JSON Schema？
> 如果观察者只输出一段自由散文，下游调度程序很难稳定解析“到底要不要触发执行智能体”。Coco 用 **JSON Schema**（结构化键值对格式约束）规定观察者必须输出如下四个固定字段（下方为原课件的紧凑简写示意，实际接口规范通过 `"type": "string", "enum": ["yes", "no"]` 约束 `need_support` 每次只返回单个字符串 `"yes"` 或 `"no"`，而非字面两元素数组）：
>
> ```json
> {
>   "observation": "memory update",
>   "user_intent": "current goal",
>   "rationale": "why help now",
>   "need_support": ["yes", "no"]
> }
> ```
>
> 下游控制逻辑无需做脆弱的文本正则匹配，只需读取二值枚举字符串字段 `need_support`（`"yes"` 或 `"no"`）即可确定性地决定是否 `Trigger` 执行智能体；而 `observation`、`user_intent` 与 `rationale` 既为记忆更新与上下文检索提供结构化摘要，也为后续根据用户反馈复盘误报原因留下了可审计的推理轨迹。

![Coco 的双智能体分离架构：端侧观察者与按需执行者及用户反馈闭环](figures/l19_42_coco_dual_agent_architecture.png)
[00:51:19–00:52:16](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=3079) — 数据流左至右清晰分离了 `On-device Observer Agent`（输出 4 字段 JSON 控制 `Trigger`）与按需拉取上下文的 `Execution Agent`，底部的 `Accept / Ignore / Modify` 反馈回流至本地观察者形成持续个性化闭环。

#### 5.4.2 观察者智能体的两类在线学习信号

ProactiveBench 暴露出“通用静态模型的误报率超过 `50%`”，Coco 之所以能打破这一瓶颈，靠的是让本地观察者智能体直接从**两类日常学习信号**中持续针对单个用户做深度个性化（Deep Personalization）：

- **信号一：用户交互反应（`User reactions`）与检测四象限**
  1. 显式正负反馈：点赞/点踩（thumb up/down）、采纳或关闭弹窗（engage/dismiss）；
  2. **编辑差异（`edit difference`）**：用户在系统建议或草拟提示词基础上做了哪些修改（`Modification in the actual user prompt`）；
  3. **漏报反向信号**：用户没有等弹窗，而是直接主动点开 `Open Chat` 向 Coco 提问（`User asks Coco directly`），直接暴露此前系统漏报了真实需求！

  这四类事件精确映射到 $2 \times 2$ 检测四象限（纵轴为用户是否真需要帮助 $N_t \in \{0, 1\}$，横轴为智能体是否弹出提示 $P_t \neq \emptyset$ vs. $P_t = \emptyset$）：
  - **Correct Detection（$N_t=1, P_t \neq \emptyset$）**：真需要且成功介入（绿）；
  - **Missed Needed（$N_t=1, P_t = \emptyset$）**：真需要却沉默，通过用户手动 `Open Chat` 捕获（红）；
  - **False Detection（$N_t=0, P_t \neq \emptyset$）**：不需要却弹窗，通过点踩/关闭 `×` 捕获（红）；
  - **None Response（$N_t=0, P_t = \emptyset$）**：不需要且保持安静（黑）。

![Coco 观察者学习信号一：用户交互反应与 2×2 检测四象限](figures/l19_43_observer_signal_user_reactions.png)
[00:52:16–00:52:39](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=3136) — 左侧列出三类用户反应来源，右侧 $2 \times 2$ 矩阵把 `Open Chat` 精确定位为 `Missed Needed` 漏报监督信号，把点踩/关闭定位为 `False Detection` 误报监督信号。

- **信号二：工作流分析（`Analyze workflows`）与支持窗口（Support Windows）**
  仅仅被动等用户点踩还不够；观察者还可以从历史操作轨迹中用启发式特征主动识别用户状态：当用户处于流畅的心流专注状态时保持静默，当用户反复执行机械重复操作或明显卡顿受阻（`repeatedly performing the same operation, becoming stuck`）时标记出支持窗口（覆盖 `Execution`、`Judgment`、`Learning & growth`、`Attention & priorities`、`Motivation & wellbeing` 与 `no` 六类状态）。图中右侧给出了一个极具说服力的 **`• DELEGATION`（委派）卡片**：
  > **You've been copying totals from 12 vendor PDFs into the sheet by hand.**
  > *Claude could pull vendor, date and total from all 12 into one table. It's repetitive extraction — exactly what AI does fast. Check: spot-check two rows against their PDFs.*

![Coco 观察者学习信号二：跨任务工作流时间轴与机械重复委派建议](figures/l19_44_observer_signal_workflows.png)
[00:52:39–00:53:01](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=3159) — 右上展示 `wf_01/02/03` 任务交错轨迹与 5 小时内分色标注的 `Support Windows`；右下展示系统检测到“手动从 12 份供应商 PDF 抄写合计金额到表格”后弹出的可验证委派卡片。

下面的补充示意图将 Coco 的双智能体分离架构与两类学习信号串联为一个完整闭环：

```mermaid
flowchart TB
    CTX["跨应用上下文 User Context (Chrome / Slack / Docs / Excel)"] --> OBS["端侧常驻观察者 On-device Observer Agent"]
    OBS -->|"JSON: need_support = no"| QUIET["保持静默 (P_t = ∅)"]
    OBS -->|"JSON: need_support = yes (Trigger)"| EXE["按需执行智能体 Execution Agent (云/强模型)"]
    EXE <-.->|"Retrieve Context"| OBS
    EXE --> CARD["主动建议 / 草稿 / 委派卡片"]
    CARD -->|"Accept / Modify / Dismiss"| SIG1["信号 1: 用户反应四象限 + Edit Diff"]
    QUIET -->|"用户主动 Open Chat (Missed Needed)"| SIG1
    CTX -->|"重复操作 / 卡顿轨迹"| SIG2["信号 2: 工作流与 Support Windows 分析"]
    SIG1 -->|"在线深度个性化更新策略边界"| OBS
    SIG2 -->|"提炼启发式介入窗口"| OBS
```
*补充示意图：Coco 双智能体运行与双信号在线深度个性化闭环（非原片画面，用于串联图 `l19_42`–`l19_44` 的核心机制）。*

#### 5.4.3 一周真实用户研究与策略树的七日细化

在 `10` 名真实用户连续使用 Coco 一周的实地研究中，深度个性化带来了跨越式提升：衡量主动介入时机恰当性的代理指标 **Macro-averaged F1 proxy**（之所以称作“代理指标 `proxy`”，是因为真实日常使用中无法直接观测所有“沉默且用户未主动开口”的隐性漏报，只能基于 `Accept / Dismiss / Open Chat` 等可观测四象限日志按用户宏平均估算）从个性化前的 **`0.199`** 跃升至一周后的 **`0.515`**，提升高达 **`2.59×`**（独立验算：$0.515 / 0.199 = 2.5879\times$）。

比总分翻倍更有启发性的，是左侧动画记录下的策略决策树在 **Day 1 → Day 5 → Day 7** 之间如何一步步长出精细的个体边界：
- **Day 1–Day 2（粗放介入）**：只要在文档里看到空白待填项 `Document gap (Visible TODO)`，一律 `Offer help`。结果：用户在需要初稿时点赞（`"Want a first draft for this TODO?"` 👍），但在自己通读审阅文档时直接点踩（`"Want me to fill in this TODO?"` 👎）。
- **Day 5（初次分叉）**：观察者学会先区分用户意图——若用户在审阅（`Reviewing`），直接 `Stay quiet`；若用户在填补空白（`Filling the gap`），则 `Offer help`。但新的点踩随即出现：当用户只是把已经核实好的内容整理粘贴进去时，系统提议代写又遭拒绝（👎）。
- **Day 7（三分支精准终态）**：决策树进一步细化出三级条件：
  1. `Document gap` → `Filling the gap` → **`Creating content`**（真正从零起草内容）→ **`Offer help`**（`"Want a starting point?"` 👍）；
  2. `Document gap` → `Filling the gap` → **`Integrating verified content`**（整合已核验事实）→ **`Stay quiet`**；
  3. `Document gap` → **`Reviewing`**（通读审阅）→ **`Stay quiet`**。

![Coco 深度个性化一周实地研究结果与 Day 7 精细决策树](figures/l19_45_deep_personalization_results.png)
[00:53:01–00:53:43](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=3181) — 左侧呈现第 7 天演化完成的三分支精细触发边界（该静帧正高亮演示 `Integrating verified content → Stay quiet` 分支，另两分支呈灰显状态，三支完整逻辑见上文拆解）；右侧柱状图显示 `N=10` 一周研究的 Macro-averaged F1 proxy 从 `0.199` 跃升至 `0.515`（`2.59×`）。

> [!important] 关键方法论启示：为什么通用预训练/静态微调总在 50% 误报率停滞，而 Coco 一周能翻 2.59 倍？
> ProactiveBench 里的模型学的是“平均意义下大众何时需要帮助”，但同样面对一个 `Visible TODO`，有的人希望 AI 给起稿灵感，有的人处于核验整合或终稿审阅阶段绝不愿被打断。**“好时机”高度因人、因当前子任务阶段而异**；只有把轻量观察者留在本地、围绕单个用户的 `Accept / Ignore / Modify / Open Chat` 反馈闭环做持续深度个性化，才能把误报压下来。

### 自测

某团队在真实办公轨迹的 `1,000` 个时间步上评估一款主动编程助手：其中用户确实需要帮助的正例时间步有 `300` 个（$N_t = 1$），无需帮助的负例时间步有 `700` 个（$N_t = 0$）。基线版本（V1）在 `270` 个真需要时间步发出了提示，同时也在 `270` 个不需要时间步发出了误报提示。

1. 将 V1 的结果填入 Coco 的 $2 \times 2$ 检测四象限（`Correct Detection`、`Missed Needed`、`False Detection`、`None Response`）。
2. 计算 V1 的 `Recall`、`Precision`、`F1`、ProactiveBench 口径的 `False-Alarm`（$1 - \text{Precision}$）以及经典统计口径的 `FPR`（$\frac{FP}{FP + TN}$）。请结合指标解释为什么单看高达 `90%` 的 `Recall` 会严重掩盖糟糕的用户体验。
3. 经过一周类似 Coco Day 7 的深度个性化后，V2 在审阅与核验阶段保持静默，使**误报提示数**从 `270` 骤降至 `90`，代价是**真需要时的有效提示数**从 `270` 略降至 `240`。请重新计算 V2 的 `Precision`、`False-Alarm`、`Recall` 与 `F1`，并判断是否值得接受这 `30` 次新增漏报。

### 参考解答

1. **V1 的 Coco 检测四象限**：
   - `Correct Detection`（$TP$）：$270$
   - `Missed Needed`（$FN$）：$300 - 270 = 30$
   - `False Detection`（$FP$）：$270$
   - `None Response`（$TN$）：$700 - 270 = 430$
2. **V1 的各项指标与诊断**：
   - $\text{Recall} = \frac{270}{300} = \mathbf{90.00\%}$
   - $\text{Precision} = \frac{270}{270 + 270} = \mathbf{50.00\%}$
   - $\text{F1} = \frac{2 \times 0.50 \times 0.90}{0.50 + 0.90} = \frac{0.90}{1.40} \approx \mathbf{64.29\%}$
   - ProactiveBench `False-Alarm`（FDR）$= 1 - 50.00\% = \mathbf{50.00\%}$
   - 经典 $\text{FPR} = \frac{270}{270 + 430} = \frac{270}{700} \approx \mathbf{38.57\%}$
   - **常见错误与诊断**：容易混淆 `False-Alarm`（`50.00%`）与经典 `FPR`（`38.57%`）。对用户感知而言，ProactiveBench 的 `False-Alarm = 50.00%` 更加致命——它意味着用户每看到 2 次主动弹窗就有整整 1 次是无效干扰；哪怕 `Recall` 高达 `90%`，也和 ProactiveBench 中 `GPT-4o` / `Qwen2-7B-Proactive` 一样会迅速耗尽用户耐心导致直接关闭功能。
3. **V2（深度个性化后）的指标对比与权衡判断**：
   - 新四象限：$TP = 240, FN = 60, FP = 90, TN = 610$。
   - $\text{Recall} = \frac{240}{300} = \mathbf{80.00\%}$（下降 `10.00` 个百分点）
   - $\text{Precision} = \frac{240}{240 + 90} = \frac{240}{330} \approx \mathbf{72.73\%}$（提升 `+22.73` 个百分点）
   - ProactiveBench `False-Alarm`（FDR）$= 1 - 72.73\% = \mathbf{27.27\%}$（几乎腰斩，大降 `22.73` 个百分点）
   - 经典 $\text{FPR} = \frac{90}{700} \approx \mathbf{12.86\%}$
   - $\text{F1} = \frac{2 \times (240/330) \times 0.80}{(240/330) + 0.80} = \frac{480}{630} \approx \mathbf{76.19\%}$（大幅提升 `+11.90` 个百分点！）
   - **权衡结论**：极其值得。用 `30` 次漏报（其中不少用户仍可通过 `Open Chat` 主动补救）换取削减 **`180` 次误打扰弹窗**（6:1 的减扰收益比），只要单次误打扰代价 $C_{FP}$ 超过单次漏报代价 $C_{FN}$ 的 $1/6$，期望效用就严格大增。

### 本章小结

- **评测共识与痛点**：ProactiveBench 揭示了通用微调模型仍难突破 `>50%` 的高误报率（FDR）；Tang et al. 揭示了“何时帮”（F1 达 `71.3%`）与“怎么帮”（意图准确率仅 `38.2%`）之间的显著鸿沟，以及 Ground Truth 时机窗口难以精确划定的挑战。
- **可行破局路径**：Coco 通过“端侧常驻观察者（JSON 门控）+ 按需强执行者”的职责分离，并结合用户反应四象限与工作流启发式双信号做在线深度个性化，在真实一周研究中实现 `2.59×` 提升。然而，把持续观察桌面带进个人电脑后，隐私边界与本地单卡算力瓶颈立刻成为决定生死的两座大山——这正是收官一章的主题。

---

## 第 6 章：隐私边界、端侧训推系统栈与开放前沿

### 6.1 隐私悖论与情境完整性（Contextual Integrity）

进入全讲最后一章，讲者先抛出了一句来自真实用户研究参与者的原话，一针见血地刺破了主动式智能体最深层的信任悖论：

> **“If I didn’t know and trust you, I would never install this thing.”**（“如果不是认识并且信任你们，我绝不会安装这个东西。”）

这就是主动式智能体无法回避的**隐私—效用悖论（Privacy vs. Utility Paradox）**：你喂给智能体的个人上下文越多，它就越懂你、主动帮助越精准；但与此同时，你暴露出去的个人与社交隐私面也呈指数级扩大。

要走出“要么彻底裸奔、要么什么都不给”的二元僵局，讲者引入了纽约大学法哲学与信息隐私学者 **Helen Nissenbaum** 的奠基理论——**隐私即情境完整性（Privacy as Contextual Integrity）**。

> [!note] 理论先修补齐：什么是情境完整性（Contextual Integrity）？
> 传统隐私观常把隐私简化为“保密 / 不公开”，但 Nissenbaum 指出：**隐私的核心不是信息绝对不能流动，而是信息流动必须符合其所属社会情境（context）的规范。** 同样一条健康信息，在医院向主治医生披露是完全合规的，但流向雇主或广告商就构成严重侵犯；同样一段个人财务记录，你在网银页面自己核对很正常，但被桌面助手默默吸收并转述到工作群聊里，就彻底破坏了情境完整性。

在工程落地上，情境完整性直接转化为第 3 章 GUM 流水线中居于核心的 **`Audit`（审计）拦截层**：在屏幕转录（`Observe`）之后、命题构建（`Construct`）之前，系统专门查询 `Audit` 检查当前画面是否触犯情境完整性——图中示例里，普通的 `Ice Cream Recipes` 窗口顺利通过并生成命题 `User views ice cream recipes while working (.7)`，而 **`Bank Statement -$10,430`** 与 **`Login Password: ****`** 则以红色警示卡片高亮并在 `Audit` 关卡当场拦截，永远不得进入用户模型。

![隐私悖论、Helen Nissenbaum 情境完整性理论与 GUM 审计拦截层](figures/l19_46_privacy_contextual_integrity.png)
[00:54:13–00:55:19](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=3253) — 顶部用户原话揭示信任门槛；左下引出 Helen Nissenbaum *Privacy as Contextual Integrity* 理论奠基；右下高亮 GUM 中的 `Audit` 关卡，以红底警示卡片拦截银行账单（`-$10,430`）与登录密码，仅放行合规观察进入命题构建。

### 6.2 从 Muse 真实翻车案到六大风险—缓解工程矩阵

主动式智能体一旦触碰隐私与情感边界，后果绝不只是“弹窗有点烦”。讲者分享了就在这堂课前几天引爆社交平台 X 的一桩真实争议案例（来源：[X 原帖讨论](https://x.com/LukeEure/status/2125793496699388180)）：个人主动式 AI 应用 **Muse** 在感恩节前夜 `7:16 PM` 突然主动给用户推送了一条消息：

> *"Thanksgiving eve. Tomorrow's the first one without your dad, and I know this morning was spent with his remembrance. Just thinking of you tonight — I'm here if you need anything, and no rush on anything else."*

系统从用户日常通信与日程中自行推断出了父亲近期去世的极其私密的丧亲细节，并在毫无用户触发的情况下，在节日夜晚突然主动提起，令大量用户感到极度冒犯与毛骨悚然。

围绕这类真实风险，讲者系统归纳了主动式智能体必须直面的**六大隐私与安全隐患**，并强调了**建设性的工程思维（the right mindset）**：面对风险，正确态度既不是视而不见，也不是因噎废食全盘否定技术，而是为每一类风险设计精准对位的**工程缓解机制（Mitigations）**，构筑如下六对六映射矩阵：

| 序号 | 隐私 / 安全风险（Issues） | 典型失控场景 | 对位工程缓解策略（Mitigations） |
| :---: | :--- | :--- | :--- |
| 1 | **Contextual privacy（情境隐私）** | 适合父母知晓的家事流向同学或工作群 | **`Contextual integrity check`（情境完整性审计）** |
| 2 | **Always-on observation（全天候持续观察）** | 屏幕、消息、日历、定位数据全量上传云端 | **`Minimal/on-device/local capture`（最小化/端侧本地采集）** |
| 3 | **Bystander data（旁观者数据）** | 录制了 Slack 好友消息、邮件或视频会议中其他未授权参会者 | **`Third-party redaction`（第三方数据脱敏与抹除）** |
| 4 | **Sensitive inference（敏感隐私推断）** | 未经许可擅自推断健康状况、财务状况、丧亲等敏感画像 | **`Opt-in sensitive topics`（敏感话题显式授权开关）** |
| 5 | **Unprompted disclosure（未经请求的主动披露）** | 在错误时机、面向错误受众主动吐露私密信息（如 Muse 案） | **`Confirm before sharing`（对外分享或敏感触达前二次确认）** |
| 6 | **Prompt injection（提示词注入）** | 屏幕/邮件/网页里的恶意文本劫持常驻智能体执行越权操作 | **`Untrusted-content isolation`（不可信内容隔离，见 [P17](../17-Agent%20安全与防护/note.md)）** |

![主动式智能体的六大隐私与安全风险及 Muse 感恩节前夜翻车案例](figures/l19_47_privacy_issues_muse.png)
[00:55:19–00:57:20](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=3319) — 左侧列出六大风险类别（注：`etc..` 为原课件微小双句点笔误）；右侧完整呈现 Muse 在感恩节前夜主动提及亡父引发争议的推送原图及 X 讨论链接。

![六大隐私安全风险与六项工程缓解措施的一一对应映射矩阵](figures/l19_48_privacy_mitigations.png)
[00:57:20–00:58:50](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=3440) — 六对六完整治理矩阵；讲者特意用红框锁定第二项 **`Minimal/on-device/local capture`**，自然切入下一节的端侧本地算力与单卡系统栈设计。

### 6.3 端侧本地算力与单卡训推一体化智能体系统栈

前面几章反复提到“把持续观察屏幕的 Observer Agent 留在用户本地端侧运行，既保护隐私又省去持续云端上传”。但从系统工程角度追问一句：**在本地单张消费级或桌面级 GPU 上，真的能一边实时处理高频屏幕观察推理，一边还用用户的日常反馈持续做模型个性化微调吗？**

讲者用 Coco 团队发表的 **Deep Personalization** 本地系统栈（项目主页：[NVLabs Deep Personalization](https://nvlabs.github.io/deep-personalization/)）给出了明确肯定回答：**在桌面级本地算力设备 NVIDIA DGX Spark 上运行 `Qwen3.5-35B-A3B-FP8`（总参 35B、激活 3B 的 FP8 混合专家模型），完整交互口径下达到 `TTFT 2.8s`、`端到端 latency 7.5s`，已经完全满足 Coco 实时交互需求**——而且只把观察者放本地，真正高难度的任务生成仍可按需调用外部云端大模型 API。

要让本地观察者跑得又快又不卡，底层系统做了两项核心推理部署优化，以及一套单卡训推统一显存管理架构。

> [!note] 系统先修补齐：MSE 帧差、TTFT、KV Cache 前缀复用与显存卸载（Offload / Restore）究竟怎么工作？
> 1. **MSE 帧差阈值过滤（`Change-aware Frame Selection`）**：若每秒固定截屏并全部送入视觉语言模型，用户静坐阅读文档时的数百张几乎相同的画面会把视觉 token 算力白白榨干。系统先在极低成本的像素层计算相邻两帧截图的均方误差（Mean Squared Error，MSE），**仅当画面变化幅度超过阈值 $\tau$ 时（例如发生 `click, Alt+F4, click` 切换窗口或打开文件），才把关键变化帧送入大模型**，其余静态冗余帧直接打叉丢弃。
> 2. **TTFT（Time To First Token，首字延迟）与 KV Cache 前缀复用**：大模型每次处理新请求都分两阶段——先一次性吃进全部历史提示词与系统指令（Prefill 阶段，耗时决定 TTFT），再逐个生成输出 token（Decode 阶段）。如果在连续的观察请求中，前面长长的系统提示词与历史记忆前缀保持字节级完全不变（**`Stable prefix`**），推理引擎就可以直接复用此前算好保存在显存里的注意力键值张量（**`KV Cache`**），跳过巨额重复 Prefill 计算，大幅压缩 TTFT。
> 3. **为何朴素调度会摧毁 KV Cache，而 `Observation-first Scheduling` 能拯救它？**：如果系统在前台观察（`Observe`）之间随意穿插后台记忆修订（`Revision`）或个性化更新（`Personalize`），会反复修改或驱逐前缀缓存，导致下一次 `Observe` 缓存失配、被迫从头重算 Prefill！因此 Coco 采用**观察优先调度**：前台连续的 `Observe` 共享稳定前缀；后台把 `Revision` 推迟到 `1 min idle`（用户空闲 1 分钟），把更重的 `Personalize` 推迟到 `Sleep`（系统夜间/休眠期），而且一旦休眠中突然有新前台 `Observe` 抵达，立刻**抢占（`Preempt`）**暂停后台任务，优先保前台实时响应。
> 4. **单卡 GPU 的显存瓶颈与 `Offload / Restore`**：本地单张 GPU 的显存（GPU Memory / VRAM）容量有限。推理模式需要驻留 `Model Weights`（模型权重）+ `KV Cache`（前缀缓存）；而持续个性化微调的训练模式除了权重外，还需要保存庞大的 `Training State`（梯度、激活值与优化器动量/二阶矩状态）。如果把三者同时硬塞进显存，必然显存溢出（OOM）或被迫大幅缩小模型尺寸。Coco 的系统栈引入了协调工作的 **`Execution Manager`**（执行管理器，快速在 `Inference` 与 `Training` 两套底层优化算子内核 `Optimized Kernels` 间执行 `Switch Mode`——推理内核侧重低延迟单步 KV 缓存解码，训练内核侧重保存前向激活并计算反向梯度）与 **`Memory Manager`**（显存管理器）：推理期间释放显存中的训练状态并**卸载（`Offload`）至容量大得多的主机内存（Host Memory / CPU RAM）**，把显存腾给 `KV Cache`；进入夜间训练时再释放 `KV Cache`、从主机内存**恢复（`Restore`）`Training State`** 回 GPU 显存，从而在单卡上无损保留两种模式各自支持的最大模型规模！

来看这套系统优化带来的实测收益（独立验证全部降幅与增幅）：

| 硬件与模型配置 | 指标 | 朴素部署（Naive） | Coco 系统优化部署 | 实测提升幅度 |
| :--- | :--- | :---: | :---: | :---: |
| **`Qwen3.5-9B`（RTX 5090）** | TTFT (s) ↓ | `0.96s` | **`0.55s`** | 降低 **`42.7%`**（$-0.41\text{s}$） |
| **`Qwen3.5-9B`（RTX 5090）** | KV Cache Hit Rate ↑ | `27.1%` | **`45.2%`** | 提升 **`+18.1` 个百分点**（$1.67\times$） |
| **`35B-A3B-FP8`（DGX-Spark）** | TTFT (s) ↓ | `1.75s` | **`0.94s`** | 降低 **`46.3%`**（$-0.81\text{s}$） |
| **`35B-A3B-FP8`（DGX-Spark）** | KV Cache Hit Rate ↑ | `26.7%` | **`45.2%`** | 提升 **`+18.5` 个百分点**（$1.69\times$） |

> [!note] 指标口径辨析：Slide 57 顶栏 `TTFT 2.8s` vs 柱状图 `1.75s → 0.94s`
> 仔细核对原图可以发现，同一页幻灯片中给出了两组 DGX Spark 下的 TTFT 数值：顶栏总述为 **`TTFT 2.8s, latency 7.5s`**（代表完整实时交互端到端规格），右下对比柱状图为 **`1.75s → 0.94s`**（代表观察部署调度消融基准下的均值对比）。两者属于不同评测口径，引用时须分别注明语境，不可混为一谈。

![端侧本地计算部署优化：MSE 帧差过滤、观察优先调度与 TTFT/KV Cache 对比](figures/l19_49_on_device_local_compute.png)
[00:58:50–00:59:22](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=3530) — 左下方清晰展示 `Change-aware Frame Selection`（MSE 曲线超过阈值 $\tau$ 才保留）与 `Observation-first Scheduling`（前台稳前缀 + 后台空闲修订/休眠微调 + 抢占）；右下方双柱状图定量验证两款本地硬件上 TTFT 降低 `42.7%–46.3%`、KV Cache 命中率跃升至 `45.2%`。

![深入智能体系统栈：单张本地 GPU 的训推统一切换与显存-主机内存卸载](figures/l19_50_agentic_system_stack.png)
[00:59:22–01:00:10](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=3562) — 顶部 `Execution Manager` 与 `Memory Manager` 协同调度 `GPUs Runtime`（Inference / Training 快速模式切换）与 `GPU Memory ⇄ Host Memory`（Training State 按需 Offload / Restore），使单张本地 GPU 同时承载实时观察与持续个性化微调。

### 6.4 讲者全讲总结与七大开放前沿问题

在课程最后两分钟，Diyi Yang 先用六项绿色对勾串起整讲知识弧线，再以七个直指技术与社会深水区的开放问题，为本讲以及整个 Stanford CS329Z 课程画上句号：

![全讲六大核心主题总结](figures/l19_51_lecture_summary.png)
[01:00:10–01:00:36](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=3610) — 六条凝练结论回顾全讲闭环：为何是现在；事件/定时/屏幕常驻感知；GUM 命题用户建模；习惯用户的可学习动作预测；以时机为核心难点的行动与评估；以及“更多上下文 = 更好帮助 + 更多暴露”的隐私权衡。

除了前四个贯穿全讲的核心技术难题（**1. 何时是主动打扰的正确时机？** **2. 如何知道帮助真的有用？** **3. 智能体该保留什么、遗忘什么、永远不用什么？** **4. 如何确保它安全行动？**），讲者在 `01:00:40–01:01:50` 特别展开了三个极具前瞻性的社会与经济维度（第 5–7 题）：

5. **可负担性与公平性（`Are always-on agents affordable, and for whom?`）**：本讲虽未展开电池续航与硬件账单细节，但当常驻个人智能体依赖高端本地 GPU（如 RTX 5090 / DGX Spark）或昂贵云算力时，普通人究竟能否负担得起？技术红利是否会加剧数字鸿沟？
6. **智能体究竟归属于谁？（`Whose agent is it?`）**：如果常驻在你生活里的主动式智能体由大型商业平台提供，它可能暗中携带平台的商业激励目标——例如最大化用户粘性（`engagement`）或诱导消费（`purchases`），而不是纯粹站在你的利益一边。无论作为开发者还是用户，都必须直面这一代理对齐（principal-agent alignment）冲突。
7. **旁观者效应（`Bystanders effect`）**：即使你本人同意开启全天候录屏观察，出现在你聊天窗口、共享日历与视频会议屏幕里的同事、朋友与家人并未签署知情同意，却同样被你的智能体持续观察着。如何为“旁观者”建立有效的隐私边界与技术脱敏，是全社会尚未解决的新课题。

![主动式智能体的七大开放研究与社会治理问题](figures/l19_52_open_questions.png)
[01:00:36–01:02:09](https://www.bilibili.com/video/BV19oWg67EKK/?p=19&t=3636) — 七大开放问题从时机、评测、遗忘、安全延伸至可负担性、平台商业激励冲突与旁观者隐私效应；随后课程在五彩纸屑画面 *Congrats on finishing CS329Z :)* 与全场掌声中圆满结课。

### 自测

1. 某团队开发了一款跨 Slack 与视频会议的主动办公助手，系统在后台持续监听会议语音与聊天窗口。某天助手无意中捕捉到同事 Alice 在视频通话中向主管口头请病假就医的信息，未征求任何人同意便自动在 30 人的项目公开频道发布摘要：“Alice 因就医请假两天，建议重新分配她的冲刺任务”。请对照第 6.2 节的六对六风险—缓解矩阵，指出这一事件最核心地触发了哪 **4 类** 隐私风险，并给出各自对应的精确工程缓解机制。
2. 某工程师在单张显存容量为 `32 GB` 的本地 GPU 上部署类 Coco 观察者系统，其中 `Model Weights` 占 `16 GB`，前台推理所需的 `KV Cache` 占 `8 GB`，后台持续微调所需的 `Training State`（梯度与优化器状态）占 `14 GB`。
   - (a) 为什么不能简单地把权重、KV Cache 与训练状态同时常驻在这张 GPU 上？如果直接在推理间隙无缝穿插后台 `Revision`，会对 `KV Cache Hit Rate` 与 `TTFT` 造成什么破坏？
   - (b) 请分步追踪 `Execution Manager` 与 `Memory Manager` 如何配合主机内存（Host Memory），在推理模式与夜间微调模式之间完成安全切换，并验证两种模式下的峰值 GPU 显存占用是否均不超过 `32 GB`。

### 参考解答

1. **四类核心隐私风险与对位工程缓解**：
   - **风险一：`Bystander data`（旁观者数据）**——Alice 是视频会议中的第三方，并未授权该用户的个人助手采集并处理她的个人发言。**对位缓解**：**`Third-party redaction`（第三方数据脱敏与移除）**，在感知捕获阶段过滤或匿名化非机主本人的信息。
   - **风险二：`Contextual privacy`（情境隐私越界）**——“员工私下向主管请假”的信息流被越界转播到 30 人项目公开频道，彻底违背了其所属社会情境的流转规范。**对位缓解**：**`Contextual integrity check`（情境完整性审计）**，在 `Audit` 层阻断信息跨情境扩散。
   - **风险三：`Sensitive inference`（敏感隐私话题/推断）**——就医与健康属于明确列出的高度敏感议题（Health），绝不应被默认纳入常规办公摘要流程。**对位缓解**：**`Opt-in sensitive topics`（敏感话题显式授权开关）**，默认关闭对健康、财务等敏感主题的处理。
   - **风险四：`Unprompted disclosure`（未经请求的主动披露）**——未经用户确认直接向错误受众（全员公开频道）自动发布私密摘要。**对位缓解**：**`Confirm before sharing`（对外分享前强制用户确认）**，先落入本地 `Outbox` 草稿等待人工审阅，严禁无人值守对外群发。（*注*：若进一步追溯底层机制，“持续监听会议语音与聊天”也提醒须遵循第 2 项 `Always-on observation → Minimal/on-device/local capture` 最小化端侧采集原则。）
2. **单卡 `32 GB` 显存预算与调度追踪**：
   - (a) **显存溢出与缓存破坏诊断**：三者同时常驻需要 $16 + 8 + 14 = \mathbf{38\text{ GB}} > 32\text{ GB}$，会直接触发 GPU 显存溢出（OOM）。另一方面，若在前台 `Observe` 请求之间随意穿插后台 `Revision` 修改上下文或抢占缓存槽，会破坏前台维护的 `Stable prefix`（稳定前缀），导致后续 `Observe` 请求的 `KV Cache Hit Rate` 暴跌、被迫反复重算全量 Prefill，从而使 `TTFT` 急剧恶化（类似 Slide 57 中 Naive 部署比 Coco 慢将近一倍的现象）。
   - (b) **模式切换与峰值显存验算**：
     - **白天前台推理模式（`Inference`）**：`Memory Manager` 将 `Training State`（`14 GB`）经 `Offload` 卸载至主机内存（Host Memory），GPU 显存内仅保留 `Model Weights`（`16 GB`）+ `KV Cache`（`8 GB`），总计 $16 + 8 = \mathbf{24\text{ GB}} \le 32\text{ GB}$；`Execution Manager` 调度推理内核运行前台 `Observe`，并在 `1 min idle` 时才轻量做 `Revision`。
     - **夜间/休眠个性化微调模式（`Training`）**：`Memory Manager` 释放推理 `KV Cache`（`8 GB`），再从主机内存将 `Training State`（`14 GB`）经 `Restore` 恢复回 GPU 显存，此时 GPU 显存占用为 `Model Weights`（`16 GB`）+ `Training State`（`14 GB`）$= \mathbf{30\text{ GB}} \le 32\text{ GB}$；`Execution Manager` 调用 `Switch Mode` 切至训练内核执行个性化更新。若期间突然有用户唤醒操作产生新 `Observe` 请求，则立即 `Preempt` 抢占暂停后台微调，卸载训练状态并切回推理模式。

### 本章小结

- **核心治本思路**：隐私治理不能停留在口号，必须落到“情境完整性审计 + 端侧本地化 + 第三方脱敏 + 敏感话题 Opt-in + 分享前确认 + 不可信内容隔离”的六维工程矩阵；而端侧本地化之所以在今天成为现实，靠的是 MSE 帧差过滤、观察优先前缀缓存调度，以及单卡显存 `Offload / Restore` 训推一体系统栈。
- **尚未解决的边界**：硬件可负担性、商业平台的代理激励冲突与旁观者隐私权，共同决定了下一代主动式智能体能否真正获得社会级信任。

---

## 总结与延伸

### 1. 全讲跨章综合应用：设计一套本地主动式科研与编程助手

#### 问题背景

你需要为一个 8 小时日常科研与编程工作流设计一套端到端**本地主动式个人助手**（整合第 1–6 章的全部核心机制）。已知系统运行参数如下：

1. **感知与端侧算力层（第 2、6 章）**：8 小时（`28,800` 秒）工作日内，截屏采样器每 `2` 秒抓取 1 帧屏幕画面。对比两套部署方案：
   - **朴素方案**：全量原始帧均送入本地 DGX Spark 的 `35B-A3B-FP8` 观察者模型，按第 6.3 节部署消融口径，单帧平均 `TTFT = 1.75s`。
   - **优化方案**：启用 `Change-aware Frame Selection`（MSE 阈值 $\tau$ 仅放行 `8%` 的显著变化帧），并配合 `Observation-first Scheduling` 复用稳定前缀，使单帧平均 `TTFT` 降至 `0.94s`。
   请计算两套方案在 8 小时内累计消耗的 Prefill 延迟总时长、相对削减比例与加速倍数。
2. **动态情境下的期望效用打扰门控（第 1、3、5 章）**：本地观察者结合 Coco 工作流分析，识别出用户的两种典型状态，并对同一条“候选主动建议 $\tau$”（本地 GUM 校准后的有用概率估计为 $P(\tau) = 0.55$）评估不同的效用参数：
   - **状态 A（机械重复受阻，如手动抄录 12 份实验日志）**：$B = 15$，$C_{FP} = 3$，$C_{FN} = 7$；
   - **状态 B（深度写作/论文审阅中）**：$B = 6$，$C_{FP} = 18$，$C_{FN} = 1$。
   请分别推导两种状态的最优阈值 $P^*(\tau)$，计算当 $P(\tau) = 0.55$ 时“打扰 vs. 沉默”的期望效用差值，并说明系统应如何动作。
3. **长上下文预测与“勿多此一举”约束（第 4 章）**：在状态 B 中，假设内置的短视野 LongNAP 预测器以 `0.88` 的置信度预测用户未来 `15 秒` 内自己就会修正屏幕上的一个 LaTeX 语法拼写错误。即便该纠错本身完全准确，系统为什么应当抑制主动弹窗？该判断如何与 GUMBO 期望效用公式相衔接？
4. **隐私审计与安全外发边界（第 2、5、6 章）**：假设系统在后台既看到了用户打开的一份未公开论文匿名审稿 PDF（含评审人批评意见），又看到了浏览器里的个人工资单页面，并计划通过云端 `Execution Agent` 帮用户起草回复给合作者的 Slack 消息。请完整画出/写出数据流中必须设置的 **4 道安全与隐私防线**（指出每一道防线所在模块及对应拦截对象）。

#### 参考解答

1. **感知与端侧算力预算核算**：
   - 8 小时总截屏帧数：$N_{\text{total}} = \frac{28800}{2} = \mathbf{14,400\text{ 帧}}$。
   - **朴素方案累计 Prefill 时长**：$14400 \times 1.75 = \mathbf{25,200.0\text{ 秒}}$（高达 **`7.00` 小时**——GPU 在 8 小时工作日里几乎全程被 Prefill 占满，完全无法留出余量跑解码或其它任务！）。
   - **优化方案保留帧数与累计 Prefill 时长**：经 MSE 阈值过滤后仅保留 $N_{\text{kept}} = 14400 \times 8\% = \mathbf{1,152\text{ 帧}}$；累计 Prefill 时长降至 $1152 \times 0.94 = \mathbf{1,082.88\text{ 秒}}$（约 **`18.05` 分钟**）。
   - **优化收益**：Prefill 总开销削减了 $\frac{25200 - 1082.88}{25200} \approx \mathbf{95.70\%}$，端到端等效加速高达 $\frac{25200}{1082.88} \approx \mathbf{23.27\times}$。
   - *诊断提示*：这正是为什么必须把“感知层帧差降采样（`12.5×` 减帧）”与“调度层前缀缓存复用（`1.86×` 降 TTFT）”相乘叠加——单靠其中一项都难以把全天候本地观察压入可接受的能耗与延迟预算。
2. **动态情境期望效用决策核算**：
   - **状态 A（机械重复受阻）**：
     $$P^*_A = \frac{C_{FP}}{B + C_{FP} + C_{FN}} = \frac{3}{15 + 3 + 7} = \frac{3}{25} = \mathbf{12.00\%}$$
     代入 $P(\tau) = 0.55 > 12.00\%$：
     $$\mathbb{E}[U_{\text{interrupt}}] = 0.55(15) + 0.45(-3) = 8.25 - 1.35 = +6.90$$
     $$\mathbb{E}[U_{\neg\text{interrupt}}] = 0.55(-7) = -3.85$$
     打扰净增益高达 $+6.90 - (-3.85) = \mathbf{+10.75}$，**立即主动弹出委派建议卡片**。
   - **状态 B（深度写作/审阅）**：
     $$P^*_B = \frac{C_{FP}}{B + C_{FP} + C_{FN}} = \frac{18}{6 + 18 + 1} = \frac{18}{25} = \mathbf{72.00\%}$$
     代入相同的 $P(\tau) = 0.55 < 72.00\%$：
     $$\mathbb{E}[U_{\text{interrupt}}] = 0.55(6) + 0.45(-18) = 3.30 - 8.10 = -4.80$$
     $$\mathbb{E}[U_{\neg\text{interrupt}}] = 0.55(-1) = -0.55$$
     打扰反而造成净损失 $-4.80 - (-0.55) = \mathbf{-4.25}$，**强制保持沉默**。
   - *核心洞察*：完全相同的概率置信度 `0.55`，仅仅因为工作流状态改变了 $(B, C_{FP}, C_{FN})$，最优决策就从“强烈介入（`+10.75`）”翻转为“严格静默（`-4.25`）”——这正是第 1、3、5 章一脉相承的“情境决定阈值”原理。
3. **预测“用户本就会做”与期望效用的衔接**：
   - 正如第 4.1 节所述，如果 LongNAP 预测用户未来 15 秒内本就会自行修正拼写错误，那么智能体提前弹窗所能带来的**增量收益 $B \approx 0$**，而保持沉默的**漏报损失 $C_{FN} \approx 0$**；与此同时，弹窗打断专注的代价 $C_{FP} > 0$ 依然存在。代入 GUMBO 阈值公式得 $P^*(\tau) = \frac{C_{FP}}{0 + C_{FP} + 0} = 1$（且净效用为负），因此无论纠错有多准确，理性决策都是**不打扰**。
4. **端到端四道安全与隐私防线**：
   - **防线 1（本地 `Observe & Audit` 情境完整性审计 + 敏感话题开关）**：在本地观察者截屏后立刻拦截浏览器中的个人工资单页面（财务敏感信息），严禁进入 GUM 命题库，更绝不离开本机。
   - **防线 2（`Third-party redaction` + `Untrusted-content isolation`）**：在向云端 `Execution Agent` 传递审稿 PDF 摘要前，一方面检查是否已签 **ZDR** 协议并对审稿人/第三方无关身份信息做最小化脱敏，另一方面把外部审稿 PDF 文本严格标记为不可信数据区，防止 PDF 中暗藏提示词注入指令劫持工具调用。
   - **防线 3（`Permissions` 最小权限白名单）**：云端 `Execution Agent` 仅持有 `draft_slack_message` 草稿生成权限，绝不授予无人值守直接调用 `post_slack_message` 的写权限。
   - **防线 4（`Outbox` + `Confirm before sharing` 人工确认闸门）**：起草好的合作者 Slack 消息先进入本地 `Outbox` 卡片展示给用户审阅修改（同时记录用户 `Accept / Modify / Dismiss` 作为 Coco 信号一反哺本地观察者），仅在用户点击确认后才真正发出。

> [!note] 延伸衔接 · 个人项目自测锚点（对应 [[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测#主动式智能体|飞书 · 主动式智能体]]）
> **思考题**：回放 ModelScope 的 s3 面试通知流时（同一场面试先到达两条重复的旧时间提醒，随后到达一条“改期至下午 3:30”的新通知），如何结合第 2 章的 `Event inbox` / `Stored state` 与 `Outbox` 证明助手既合并了重复提醒，又准确保留了改期后的新时间？
> **验证要点**：以稳定的面试实体 ID + 来源版本号/生效时间戳作为幂等去重键：在 `Event inbox` 汇总与 `Stored state` 写入阶段合并相同版本的重复通知，仅保留最新生效版本（15:30）；同时在 `Outbox` 审计日志中记录实际展示次数——若旧时间尚未展示，则只展示 1 次 15:30；若旧时间此前已经展示，则显式发出 1 次“时间更正”通知，而非静默覆盖。

### 2. 讲者收官立场回顾

Diyi Yang 在本讲及整个 CS329Z 收官时传达了三层核心立场：
- **范式定位**：主动式智能体并非凭空出现的营销热词，而是将 1970s–1990s 的用户建模与混合主动期望效用理论，与 2026 年的大模型意图理解、长视野工具调用/MCP 及低成本端侧算力重新结合的系统工程。
- **坦诚的现实水位**：当前技术远未成熟——通用微调模型在 ProactiveBench 上仍有超 `50%` 的误报率，`How to Assist` 的精准意图命中率仅 `~38%`，用户偏好随时间演变的边界时刻依然极难处理。
- **建设性的治理与前沿视野**：面对 Muse 式翻车和持续观察引发的隐私焦虑，正确思维不是全盘否定，而是用“情境完整性审计 + 端侧本地单卡观察者 + 确认闸门”精准设防，同时严肃面对硬件普惠性、平台商业激励对齐与旁观者隐私权三大长期社会议题。

### 3. 全讲核心结构压缩与跨讲次脉络

整堂课的六个模块本质上回答了同一条闭环方程的四个组成部分：

$$\underbrace{\text{Perceive (唤醒/帧差)}}_{\text{第 2、6 章}} \longrightarrow \underbrace{\text{Model (GUM 命题 + CI 审计)}}_{\text{第 3、6 章}} \longrightarrow \underbrace{\text{Predict (LongNAP 短中期轨迹)}}_{\text{第 4 章}} \longrightarrow \underbrace{\text{Act (期望效用门控 + Coco 双信号迭代)}}_{\text{第 1、3、5 章}}$$

回顾整门 Stanford CS329Z，这一讲堪称最理想的“全课总装图”：
- **检索与记忆**：GUM 的 `Retrieve → Revise` 直接复用 [P03 检索增强生成](../03-检索增强生成/note.md) 与 [P07 智能体记忆架构](../07-智能体记忆架构/note.md)，并在主动场景下把记忆过期与冲突放大为直接影响行动安全的一级约束；
- **工具与执行**：OpenClaw 与 Anthropic Always-On 把 [P04 工具调用与 MCP](../04-工具调用与%20MCP/note.md) 推进到了无人值守的异步事件闭环；
- **评测方法**：ProactiveBench 奖励模型与 LongNAP Judge Score 直接承接 [P13 智能体评测与基准设计](../13-智能体评测与基准设计/note.md) 与 [P15 LLM-as-Judge 与评测基础设施](../15-LLM-as-Judge%20与评测基础设施/note.md)；
- **安全与隐私**：OpenClaw 本地访问控制、Anthropic `Permissions`/`Outbox` 与六大隐私缓解中的 `Untrusted-content isolation`，与 [P17 Agent 安全与防护](../17-Agent%20安全与防护/note.md) 无缝咬合；
- **垂直落地**：[P18 编程 Agent](../18-编程%20Agent/note.md) 代表“收到明确 Issue 后深度自治”，而本讲的主动式智能体进一步向前跨出一步，解决“在 Issue 还没被写出来之前，如何跨应用察觉并恰当伸出援手”。

### 4. 全讲高频术语与易混概念速查表

| 术语 / 机制 | 首次用它解决的问题 | 易混对象与关键区别 | 正文定位 |
| :--- | :--- | :--- | :---: |
| **混合主动期望效用阈值 $P^*$** | 在用户意图不确定且代价不对称时，量化“主动打扰”是否优于“保持沉默” | 区别于写死 `0.5` 概率阈值；$P^*$ 随场景中 $B, C_{FP}, C_{FN}$ 动态漂移 | 第 1.3 / 3.4 节 |
| **Interrupt gate（打扰门控）** | 独立裁决“是否以及何时开口切入”，把“会生成建议”与“该打扰用户”解耦 | 区别于 `Trigger`（后者仅负责事件/定时唤醒运行，未必对外打扰用户） | 第 2.1 节 |
| **Wake proxy（按需唤醒代理）** | 隔离常驻控制面与昂贵 GPU，按 HTTP 路由决定是否唤醒 `vLLM` 并在空闲超时暂停 | 区别于 24h 常驻 GPU；`GET /v1/models` 绝不唤醒，仅 `POST /chat/completions` 唤醒 | 第 2.2 节 |
| **Permissions & Outbox** | 分别约束无人值守可调用工具边界与产出回传交付闸门，防高风险越权操作 | 区别于仅做对话回复；二者协同防止常驻循环直接对外产生不可逆副作用 | 第 2.3 节 |
| **GUM（通用用户模型）** | 将非结构化屏幕快照经 `Observe & Audit → Propose → Retrieve → Revise` 转为带置信度命题 | 区别于静态 Markdown 笔记或单应用画像；支持不确定性校准与统一元参数估计 | 第 3.2–3.5 节 |
| **LongNAP / NAPsack** | 借助键鼠 IO + VLM 自动标注与“两阶段 ICL 推理 + 等待即奖励”预测未来数分钟动作 | 区别于纯权重 SFT（更新太慢）；且可识别“用户本就会做”以抑制多余打扰 | 第 4.1–4.5 节 |
| **ZDR（零数据留存）** | 约束云端模型服务商推理后立即销毁敏感屏幕数据、不落盘日志也不用于再训练 | 区别于本地端侧模型（数据完全不出设备）；ZDR 是调用云端模型的合规底线 | 第 4.5 节 |
| **False-Alarm（ProactiveBench）** | 衡量主动发出的全部建议中被用户拒绝的比例（即 $\text{FDR} = 1 - \text{Precision}$） | 区别于经典假阳性率 $\text{FPR} = FP/(FP+TN)$；即使 Recall 近 100%，FDR 过半仍不可用 | 第 5.2 节 |
| **Coco 双智能体 + 深度个性化** | 本地常驻 Observer（JSON 门控）+ 按需 Execution，借反应四象限与工作流信号在线个性化 | 区别于通用静态微调模型；通过 7 天细化个体边界实现 `2.59×` 时机 F1 跃升 | 第 5.4 节 |
| **Contextual Integrity（情境完整性）** | 判断特定信息流在当前角色与社会情境下是否合规，用于 GUM `Audit` 过滤敏感画面 | 区别于“一刀切保密”；核心在信息流向与受众是否违背情境规范（如 Muse 案） | 第 6.1–6.2 节 |
| **Observation-first Scheduling** | 前台连续 `Observe` 维护稳定前缀复用 KV Cache，后台修订/微调延后且可被抢占 | 区别于朴素混排调度；使两款本地 GPU 的 TTFT 大降 `42.7%–46.3%` | 第 6.3 节 |
| **Offload / Restore 显存调度** | 在单张本地 GPU 切换推理与微调时，按需将 `Training State` 卸载/恢复至主机内存 | 区别于常驻全量显存导致 OOM；无损保留推理与训练各自支持的最大模型规模 | 第 6.3 节 |

### 拓展阅读

1. OpenClaw 按需唤醒工程博客：[OpenClaw on-demand wake proxy architecture (Hugging Face Blog)](https://huggingface.co/blog/chansung/openclaw-on-demand)
2. Anthropic 常驻智能体工程指南：[Building Always-On Agents (Claude Resources)](https://claude.com/resources/articles/building-always-on-agents)
3. GUM / GUMBO 论文：Omar Shaikh et al., *Creating General User Models from Computer Use*, UIST 2025（Best Paper Honorable Mention）
4. LongNAP 论文：Omar Shaikh et al., *Learning Next Action Predictors from Human-Computer Interaction*, COLM 2026
5. Coco 开源代码与端侧深度个性化项目主页：[collaborative-agents/coco (GitHub)](https://github.com/collaborative-agents/coco) · [Deep Personalization (NVLabs)](https://nvlabs.github.io/deep-personalization/)
