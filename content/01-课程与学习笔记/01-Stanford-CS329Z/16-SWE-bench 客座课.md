# 16-SWE-bench 客座课

- **课程与讲次**：Stanford CS329Z: Engineering AI Agents — Guest Lecture: *Fireside Chat: SWE-bench Team with Carlos E. Jimenez & Alexander Wettig*（主持：John Yang）
- **原片标题**：p16 Guest Lecture SWE-bench 是怎样建成的
- **原片链接**：[https://www.bilibili.com/video/BV19oWg67EKK/?p=16](https://www.bilibili.com/video/BV19oWg67EKK/?p=16)（BV 号：`BV19oWg67EKK`，分 P：`p=16`）
- **原片时长**：`01:22:20`（`4940.16` 秒）
- **字幕来源**：无平台 CC 字幕，基于原片音轨本地 Whisper（`ggml-large-v3-turbo-q5_0`）全量转写，并经全片 100% 原声精听核实说话人归属（John Yang / Carlos E. Jimenez / Alexander Wettig / 现场学生），通过带通增益完整恢复 3 处静默断档及漏录观众提问
- **生成日期**：2026-12-27
- **相对配图目录**：`figures/`
- **官方与双课导航**：[B 站 P16](https://www.bilibili.com/video/BV19oWg67EKK/?p=16) · [Stanford 公开视频](https://youtu.be/heiGKFgvJvk) · [CS329Z 课程目录](../课程目录.md) · [双课目录](../../课程目录.md) · [[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测#系统验证与安全|飞书 · 系统验证与安全]]
- **跨讲与 CMU 对读**：前序 [P10 Terminal-Bench 客座课](../10-Terminal-Bench%20客座课/note.md) · [P15 LLM-as-Judge 与评测基础设施](../15-LLM-as-Judge%20与评测基础设施/note.md) · 后续 [P17 Agent 安全与防护](../17-Agent%20安全与防护/note.md) · [P18 编程 Agent](../18-编程%20Agent/note.md) · CMU [L22 验证与信任](../../CMU%2011-768/L22-验证与信任/note.md) · [跳到总结与延伸](#总结与延伸)

![Stanford CS329Z P16 原视频封面](figures/cover.png)
原视频封面（Bilibili 分 P 封面，来源：`BV19oWg67EKK/?p=16`）。

---

## 导读：为什么一个 15 分钟想清的点子，需要 4 个月“泥泞跋涉”才能改变整个 AI 行业？

如果你翻看 2024 年初之前的语言模型论文，几乎所有代码评测都停留在几十行单函数算法题（`HumanEval` 或 `LeetCode` 风格），长上下文评测则多是人为塞一句事实进长文档的“大海捞针”。不到两年后，几乎每一家前沿实验室发布新模型或编程智能体时，第一张成绩单都绕不开 **`SWE-bench`** 以及由它裂变出的上百个 `SWE-*` 衍生工作。

但这堂客座课不是一份光鲜的成果汇报，而是普林斯顿初代核心三人组——**John Yang**（主持，CS329Z 授课教师）、**Carlos E. Jimenez**（SWE-bench 共同一作，专注评测研究）与 **Alexander Wettig**（下称 Alex，SWE-bench 共同作者，博士专注预训练与长上下文，后历任 Cursor 与 Anthropic 预训练团队）——把 2023 年夏天的原始 Notion 构想文档、Slack 排障截屏、白板公式原稿与 8 窗格终端监控照片摊在桌面上，逐层拆解：

1. **选题与验证洞见**：为什么在 `1.96%` 的极低起点上他们反而笃定这是个好基准？为什么 GitHub API 令人抓狂的抓取摩擦意外成了防止预训练背题的护城河？
2. **看不见的系统工程深水区**：为什么 15 分钟聊透、1 天画完白板的框架，最终演变成 3–4 个月与历史依赖腐烂、C 扩展编译、无 Docker 的 Slurm 集群非 root 权限以及 Conda 128 字符路径上限死磕的“泥泞跋涉”？
3. **评测与智能体的协同演化**：从“无人问津的论文”到 Devin（`13.86%`）引爆破圈，再到 Docker 产品化与“重型 `SWE-agent` → 极简 `mini-SWE-agent`”的脚手架轻量化法则，评测基础设施究竟如何反塑模型能力？
4. **2026 当下与未来**：当 `SWE-bench Verified` 趋于饱和、Coding Agents 可以代劳搭建环境时，如何做 **Critical QA** 防止子智能体偷偷篡改测试污染数据？面向开放式、主观、多周长周期任务，三位创始人又给出了怎样迥异的 2026 版前沿蓝图？

**所需先修知识**：本讲使用微平均/宏平均、样本均值标准误、消融实验设计、数据污染与选择偏置、监督微调（SFT）与可验证奖励强化学习（RLVR / GRPO）、持续学习等统计与机器学习概念。凡涉及 GitHub Issue/PR、代码补丁（`git diff`）、Python 依赖腐烂与 C 扩展、Linux `#!` 解释器路径缓冲上限、Slurm 高性能计算集群、Docker 容器、`tmux` 以及 Unix 命令行静默退出等软件工程与操作系统细节，均在首次出现处结合具体状态追踪补齐。全文严格区分**事实与系统机制**、**三位作者的一手亲历轶事**以及**开放观点与未来预判**。

![Fireside Chat 标题页：SWE-bench 创始团队客座炉边谈话](figures/l16_01_title.png)
[00:00:06–00:00:12](https://www.bilibili.com/video/BV19oWg67EKK/?p=16&t=6)｜读图结论：本讲由 John Yang 主持，邀请普林斯顿 SWE-bench 初代核心作者 Carlos E. Jimenez 与 Alexander Wettig 展开约 60 分钟深度炉边对谈与约 20 分钟现场学生自由问答。

![Fireside Chat 开场导览与 tl;dr](figures/l16_02_intro_tldr.png)
[00:00:25–00:02:18](https://www.bilibili.com/video/BV19oWg67EKK/?p=16&t=25)｜读图结论：截至 2024 年初行业仍在用 LeetCode 式题目测代码模型；SWE-bench 作为首个广受报道的智能体基准奠定了现代编程智能体评测基石，后续 `Terminal-bench` 与 `DeepSWE` 均直接承袭自这一范式模具。

![普林斯顿初代 SWE-bench 三人团队合影](figures/l16_03_team_photo.png)
[00:01:23–00:01:27](https://www.bilibili.com/video/BV19oWg67EKK/?p=16&t=83)｜读图结论：2023 年夏天在普林斯顿联手创立 SWE-bench 的三位博士生合影——Alex Wettig（长上下文与预训练）、Carlos E. Jimenez（评测方向）与 John Yang（交互式代码环境与智能体）。

---

## 1. 为什么是 SWE-bench：从单步补全到真实 GitHub Issue–PR 矿藏

### 1.1 2023 年春夏的历史格局：单步生成与“玩具化”评测断层

把时钟拨回 **2023 年 5–6 月**，三人刚刚组队时，大语言模型评测与今天有着完全不同的世界观。据 Carlos 与 Alex 的一手回顾：

- **长上下文刚萌芽，却缺少真实考题**：2023 年春夏刚出现一批上下文窗口显著拉长的模型——当时 **`100,000` tokens**（如首个达到 100k 的 `Claude 2`）已算“超长上下文”，开源模型刚追到约 **`16,000` tokens**，而 SWE-bench 最早的基线实验用的是 **`32,000` tokens 上下文的 GPT-4**。当时流行的长上下文评测（例如 **Needle in the Haystack，大海捞针 / NIAH**——把一句无关事实埋进数万 token 噪声文本里测召回）显得相当“玩具化”和人为构造。社区根本不清楚把一整套真实代码仓库塞进超长上下文到底能解锁什么能力。
- **代码评测局限在孤立单函数**：彼时的代码基准清一色是少样本代码补全或竞赛算法题（如 `HumanEval` 与 `LeetCode`），只要求在单一函数签名下补全几十行算法逻辑，不涉及多文件依赖、既有工程约束或**回归测试（regression test——注意此处“回归”为软件工程术语，指新改动意外破坏原本正常功能的倒退现象，区别于统计学中的回归分析）**。
- **尚未形成“智能体（Agent）”评测范式**：Alex 用一句话精准概括了当时的范式断层：

> [!quote] Alexander Wettig（`00:05:23–00:05:36`）
> "And people hadn't really thought of agents. So like a lot of work was just sort of like a single step of tokens in, and then like you generate, you let the model generate, and then like you have some kind of evaluation function."

在那个“单步输入 token → 吐出一段文本 → 跑评估函数”的静态时代，把模型放进完整代码仓库、让它在真实测试环境里验证代码修改，本身就是一次代际跳跃。

### 1.2 为什么 GitHub Issue–PR 是天然的工程基准矿藏

面对“为什么偏偏锁定 GitHub Issues 与 Pull Requests”的提问，Carlos 从机器学习数据的本质给出了极简的回答：**构造任何高质量数据集都必须同时具备两样东西——真实问题（problems）与可靠真值标签（labels）**。在他看来，SWE-bench 的出现某种程度上具有历史必然性，因为 GitHub 上天然成对沉淀的 **Issue–Pull Request（议题–拉取请求）** 结构，本就是互联网上信息密度极高、自带“问题描述—人类专家解答—自动回归检验”的现成矿藏，只是此前没人把两端真正打通成可执行评测基准。

**系统与软件工程机制拆解（给非软件工程背景读者的前置补全）**：一次开源协作如何变成一道可自动判分的 SWE-bench 题目？下面以具体状态流还原从 GitHub 记录到自动评测的完整链路：

1. **基线快照（`base_commit`）**：开源仓库使用分布式版本控制系统 **Git** 记录每一次历史提交（commit，由唯一哈希值标识）。检出某次合并前的 `base_commit`，就能把整个代码库精确还原到“缺陷尚未修复”的历史瞬间。
2. **输入题干（GitHub Issue → `problem_statement`）**：用户或开发者提交的缺陷报告（含自然语言症状、最小复现代码、报错堆栈与讨论），直接成为交给模型的任务描述。
3. **隐藏答案与自动判题器（Pull Request → `gold_patch` + `test_patch`）**：开源开发者提交的 **Pull Request（PR）** 以纯文本差异文件（**`git diff` / patch**，用 `-` 标记删去旧行、用 `+` 标记新增代码行）的形式记录所有文件修改。成熟开源项目的 PR 往往同时修改两类文件：
   - **业务代码补丁（`gold_patch`）**：真正修复缺陷的源码改动（评测时严格隐藏，作为参考解）；
   - **测试补丁（`test_patch`）**：开发者为证明自己修好了 Bug 而新增或更新的**单元测试（unit tests，即用自动化断言脚本检查具体函数/模块输入输出是否符合预期）**代码。
4. **可执行判题流水线**：评测脚手架先切到 `base_commit`，使用 `git apply` 将 `test_patch` 应用到仓库（若上下文代码行不匹配，补丁应用会直接报错失败）并运行测试（确认新增的缺陷复现测试此刻确实**失败**，记为 **`FAIL_TO_PASS`**；原有回归测试此刻确实**通过**，记为 **`PASS_TO_PASS`**）；随后应用模型生成的预测补丁 `pred_patch` 并重跑同一批测试——只有当全部 `FAIL_TO_PASS` 翻转为通过、且全部 `PASS_TO_PASS` 保持通过（无功能退化/回归）时，才判定任务解决（`Resolved`）。

### 1.3 公开基准的“原罪”与意外护城河：预训练污染与 GitHub API 摩擦

由于全部素材来自互联网公开历史记录，三人团队在投入数月学术集群算力抓完数据后，最担心的其实不是“模型做不出来”，而是另一个极端——**预训练数据污染与死记硬背（Memorization / Contamination）**：既然历史 Issue 和合并后的 PR 早就挂在公网上，模型会不会根本不需要理解仓库，仅凭预训练记忆就零样本“背”出完全一模一样的标准 `diff`？

![炉边谈话舞台宽景：John Yang、Carlos E. Jimenez 与 Alexander Wettig](figures/l16_04_fireside_stage.png)
[00:07:50–00:08:52](https://www.bilibili.com/video/BV19oWg67EKK/?p=16&t=470)｜读图结论：舞台从左至右依次为身穿 `SWE-agent` 卫衣的主持人 John Yang、Carlos E. Jimenez 与 Alexander Wettig；此时 John 正追问团队早期面对公开 GitHub 数据时的核心担忧。

实测结果彻底打破了预想：前沿模型的真实表现不仅没有背出满分，反而惨不忍睹（最高仅 **`1.96%`**）。Alex 事后反思给出了一个极有启发性的结构洞察——**GitHub API 的数据工程摩擦，反而意外充当了早期抗污染的护城河**：

> [!quote] Alexander Wettig（`00:10:15–00:10:44`）
> "I sometimes think if, like, GitHub had structured this data in, like, an easier way — like if it had been a very simple API for, like, 'okay, here, the issue links to this pull request' — like, the models would have pre-trained on this, and it would have been, like, completely memorized. But, yeah, I think empirically, that didn't really happen. Models were very bad at this."

因为 GitHub API 并没有提供“一条命令打包返回某 Issue 及其精准关联 PR”的现成接口，团队不得不分别拉取全量 Issues 与全量 PRs，再自行编写关联脚本做跨表链接——而常规预训练网页爬虫通常只抓孤立源码文件，很少做精细的 Issue–PR 配对清洗，因此模型当年并未直接背熟这一映射。同时 Alex 也客观提醒（观点）：任何公开基准从技术上都可能被恶意刷榜者混入训练集；真正把基准当作内部迭代尺子（hill-climbing）的严肃团队，会出于自身利益自觉保持测试集隔离。

### 1.4 为什么 `1.96%` 起点反而是好消息：生态爆发、Oracle 消融与 `SWE-Llama`

幻灯片展示的 **`The SWE-plosion`**（由 Rishi Desai 整理，横跨 2024–2027 年初，收录多达 **121 项** `SWE-*` 衍生工作，涵盖蓝点 `Evaluation` 如 `SWE-bench Verified / Multimodal / Multilingual / Live / Pro`、橙点 `Data / environments` 如 `SWE-ReX / SWE-Gym / SWE-smith / SWE-Factory`、紫点 `Agents / methods` 如 `SWE-agent / SWE-Search / SWE-RL`）直观呈现了 SWE-bench 引爆的生态浪潮。

![The SWE-plosion：2024 至 2027 年初 121 项 SWE 衍生工作演化图谱](figures/l16_05_swe_plosion.png)
[00:11:51–00:12:12](https://www.bilibili.com/video/BV19oWg67EKK/?p=16&t=711)｜读图结论：以 2023 年末的 `SWE-bench` 为单一根节点，整个社区在评测基准（蓝）、数据与环境（橙）和智能体方法（紫）三条支线上裂变出 121 项衍生工作。

但站在 2023 年秋天的起点，没人知道未来会大爆发。John 尖锐地追问：当时像 `MMLU` 这类基准一上来起点就在 `40%–50%`，而你们跑出的最强模型只有 **`1.96%`**（不到 2%），面对这么低的分数，你们凭什么确信它不是一道“根本无法爬坡的死墙”？Carlos 与 Alex 从**信号诊断**与**论文论证**两个层面给出了堪称教科书级的回答：

1. **为什么 `2%` 比 `0%` 令人兴奋得多（Carlos 的基准信号律）**：

> [!quote] Carlos E. Jimenez（`00:12:51–00:13:29`）
> "Getting 2% on a benchmark is much more exciting than getting 0%. Because if you get 0%, then just empirically, you probably have a bug or you have to do more work to figure out what's going on. But also, I think it means that there's kind of something — some structure there for models to like grasp onto. ... models are just kind of barely on the rung [of the] ladder for kind of, you know, hill climbing."

如果最强模型得 `0%`，你无法区分“题目真的超前”还是“评测脚本/补丁格式解析写出了 Bug”；而 **`1.96%`** 证明端到端管线完全贯通，且前沿模型已经勉强踩上梯子的第一级横档，既有足够长的爬坡 headroom，又有可供抓握的真实任务结构。

2. **如何在 8 页论文里用消融实验说服审稿人（Alex 的诊断两板斧）**：Alex 坦言（注：口头有一处小口误把 8 页论文说成 *"eight-piece artifact"*），基准论文极难在有限篇幅内证明自己不是“随手拼凑的难题”。团队用了两项关键对照实验打消疑虑：
   - **第一斧：Oracle Retrieval（先知文件定位消融）**。真实仓库修复耦合了两个子能力——① **定位（Localization）**：在数百个源码文件中找出该改哪几个文件（常规基线通过 **RAG，检索增强生成**自动检索相关文件）；② **编辑（Editing）**：读懂代码并写出兼容测试的补丁。团队直接从隐藏的 `gold_patch` 中反推出被修改的真值文件路径喂给模型（即 **Oracle 设定**），结果通过率立刻大幅跃升！这以严格控制变量的方式证明：原题 `1.96%` 并非题目有病或不可解，而是全仓库检索/定位难度极高；只要拆解掉定位瓶颈，模型确实能解出更多题。
   - **第二斧：同分布微调可学性验证（`SWE-Llama`）**。团队收集同分布的 SWE-bench 训练集微调开源模型得到 **`SWE-Llama`**；在 Oracle 设定下，`SWE-Llama` 的表现大幅跃升，甚至击败了部分闭源 API 模型，无可辩驳地证实了该任务分布具备清晰的可学习性与迭代爬坡空间。

### 自测 1（低基线基准的 Oracle 消融与可学性诊断）

你构建了一个包含 100 道真实仓库修复题的新基准。基线评测发现：前沿模型 M 在标准检索（RAG）设定下仅解出 3 题（`3.0%`）；在 **Oracle Retrieval**（直接提供 `gold_patch` 修改的真值文件路径）设定下解出 18 题（`18.0%`）；随后用 500 道与测试集不重叠的同分布历史 PR 对开源模型微调后，其在 Oracle 设定下解出 32 题（`32.0%`）。

1. 假设 Oracle 设定解出的题目集合包含 RAG 设定解出的全部 3 题（嵌套假设），请将 RAG 设定下失败的 97 题拆解为“受限于文件定位（检索瓶颈）”的题数与“即便定位准确仍无法修复（代码理解/编辑瓶颈）”的题数；如果去掉嵌套假设，你能给出“受限于定位”题数的什么范围？
2. 这组 `3% → 18% → 32%` 的递进数据分别排除了哪两类对新基准的常见质疑？如果另一团队测得 RAG `0%` 且 Oracle 也为 `0%`，按照 Carlos 的经验，他们第一步应该做什么，而不是直接宣称“任务极其前沿”？

> [!note]- 参考解答
> 1. **失败归因拆解与去嵌套边界**：
>    - **在嵌套假设下**（RAG 解出的 3 题 $\subseteq$ Oracle 解出的 18 题）：给出真值文件后净增解出 $18 - 3 = \mathbf{15}$ 题，说明这 **15 题**的瓶颈在于全仓库定位/检索；剩余 $100 - 18 = \mathbf{82}$ 题即便给定精确文件仍未修通，属于代码理解、跨函数推理或补丁编辑瓶颈（$15 + 82 = 97$）。
>    - **去掉嵌套假设时**：设 RAG 与 Oracle 共同解出 $x$ 题，由于 $0 \le x \le 3$，仅靠 Oracle 解出但 RAG 失败的题数为 $18 - x \in [\mathbf{15, 18}]$（最多 18 题，当两集合完全不交时；最少 15 题，当完全嵌套时），同时还可能存在 $3 - x$ 题在 RAG 偶然提供额外跨文件上下文时反而解出、纯 Oracle 反而失败。
> 2. **排除的质疑与 `0%` 排障铁律**：
>    - `3% > 0%` 且 `3% → 18%` 的 6 倍跃升排除了**“评测管线存在致命 Bug 或题目本身无解”**的质疑，证明难度主要来自真实的仓库检索与复杂修复；`18% → 32%`（同分布微调大幅增益）排除了**“任务信号全是噪声、不具备可学习性（unlearnable）”**的质疑。
>    - 若 RAG 与 Oracle 均为 `0%`，第一步绝不是庆祝“我们造出了最难基准”，而是按 Carlos 的经验立刻**逐行审计评测管线、补丁应用（`git apply`）格式与测试执行环境**，排查是否因基础设施故障把所有合法解都拦在了 `0%` 门外。

### 本章小结

- **范式价值**：SWE-bench 抓住了 GitHub Issue–PR 对这一自带自然问题描述、真值补丁与可执行单元测试的野生数据矿藏，推动代码评测从单步孤立函数补全跃迁至仓库级交互任务。
- **低分验证法**：公开基准的数据抓取摩擦可意外延缓早期预训练背题；面对极低初始通过率（`1.96%`），非零基线 + Oracle 分解消融 + 同分布微调（`SWE-Llama`）构成验证基准真实信号与可学性的三段式黄金证据。

---

## 2. 从 Day-1 白板到 4 个月环境地狱：SWE-bench 的系统与数据工程实录

### 2.1 15 分钟拍板、1 天白板与 3–4 个月“泥泞跋涉”

为了让正在做 CS329Z Homework 2（自建评测任务）的学生看清科研的真实肌理，John 罕见地公开了 2023 年夏天普林斯顿办公楼大修期间（窗外脚手架林立、办公桌罩满防尘塑料膜、白天电钻轰鸣）的四组珍贵一手档案：

![2023 年夏天普林斯顿施工中的早期办公现场](figures/l16_06_early_workspace.png)
[00:16:15–00:16:29](https://www.bilibili.com/video/BV19oWg67EKK/?p=16&t=975)｜读图结论：SWE-bench 并非诞生于精致的工业级实验室，而是在普林斯顿办公楼施工期罩满防尘膜的简陋工位里一点点熬出来的。

1. **2023 年 6 月 Notion 构想文档（左）与 7 月 12–13 日 Slack 实操（右）**：Carlos 早在 6 月就写下了核心开放问题——***“3. What becomes feasible with super-long context models?”***（超长上下文模型让什么成为可能？），其下直指软件工程基准（*"Forget code completion or program synthesis, how can we use models to automate actual software engineering roles?"*），并用深红底色高亮了关键一句：**"GitHub issues and discussion are an untapped goldmine for interesting problems and data. Issues and tagged pull requests include tons of solutions to debugging,"**。随后在 7 月 12 日，John 在 `scikit-learn` 上亲手翻出 `#26748`（整型输入导致 `mutual_info_regression` 缺陷）与 `#25432`（`manhattan_distances` 只读稀疏数据集支持）作为正反 PR 案例发给 Carlos 对齐，次日便产出探索脚本 `explore_pr.ipynb`。

![Carlos 2023 年 6 月 Notion 构想文档与 7 月 12–14 日 Slack 案例对齐](figures/l16_07_carlos_ideation_doc.png)
[00:16:29–00:17:03](https://www.bilibili.com/video/BV19oWg67EKK/?p=16&t=989)｜读图结论：最初的火花来自“超长上下文能解锁什么”这一开放追问，随后迅速通过手工翻阅 `scikit-learn` 真实 PR（`#26748` / `#25432`）验证了可行性。

2. **2023 年 7 月 13 日建群 `#p-cj-jy-swebench` 与早期思想渊源**：私有频道于 7 月 13 日创立（`carlos`、`@John Yang` 与导师 `@karthikn`），而右侧聊天记录甚至可追溯至 **2023 年 2 月 6–7 日** Carlos 分享 Hugging Face 零样本评测博客与 arXiv 论文数据处理思路的长期积累。

![早期 Slack 频道创立记录与 2023 年 2 月私聊渊源](figures/l16_08_early_slack.png)
[00:17:03–00:17:05](https://www.bilibili.com/video/BV19oWg67EKK/?p=16&t=1023)｜读图结论：左图为 2023 年 7 月 13 日正式建立 `#p-cj-jy-swebench` 并约定每周向导师汇报预读摘要；右图印证 Carlos 早在 2023 年 2 月就持续追踪评测数据工程方法。

3. **Day-1 白板架构草图**：仅仅聊开 **15 分钟**，整个数据结构就豁然开朗——带有精确时间戳的真实问题配现成合并 PR，在机器学习里正典得让 Carlos 天天担心“被人抢发（getting scooped）”。第一天他们就在白板上画完了全套三模块架构（尽管因玻璃反光部分字迹较淡，核心结构清晰可见）：
   - **左区（数据采集流）**：`Git Repo` $\to$ 拉取 PR 脚本 $\to$ 构建数据集 $\to$ `task_instances`（包含 `base_commit`、`pr_number`、`problem_statement`、`diff/patch`、`test_patch`、`hints`、`issue_numbers`）；
   - **右上（按版本建环境 `Version Based Env Setup`）**：将 `task_instances` 按仓库历史版本号聚类，对每个版本定义 **Conda**（用户态 Python 虚拟环境与依赖包管理器，可在无管理员权限下为不同项目隔离独立的 Python 版本和依赖库）安装配置（`conda create -n [repo__version]` + 安装对应历史依赖包）；
   - **右下（评测验证脚手架 `Eval / Validation Harness`）**：按版本号初始化 `conda env` 并用 `git clone`（从远端 Git 仓库完整克隆代码库到本地目录）准备基础仓库；对每条实例依次执行 `a. 定位版本` $\to$ `b. 激活环境并切入仓库目录` $\to$ `c. 执行 pip install -e .`（可编辑安装模式，先将本地源码工作目录直接链接挂入 Python 解释器，使随后步骤 `d` 打入的纯 Python 补丁无需重新拷贝安装即可生效；若涉及底层 C/Fortran 编译扩展改动仍需重编译）$\to$ `d. 应用补丁并运行测试脚本`。

![Day-1 白板架构草图：任务实例、版本化 Conda 环境与验证脚手架](figures/l16_09_whiteboard_early.png)
[00:17:05–00:17:17](https://www.bilibili.com/video/BV19oWg67EKK/?p=16&t=1025)｜读图结论：从仓库抓 PR 到按版本搭建 Conda 环境、再到 `pip install -e .` 打补丁跑测试，SWE-bench 的核心架构在第一天就已基本定型，但接下来的 3–4 个月全消耗在了把它真正跑通的脏活累活里。

> [!quote] John Yang（`00:22:48–00:23:18`）
> "Like Alex said, you do have coding agents, you should use them. But nothing beats just like getting your hands dirty. There's a saying that Carlos had that we'd inspire each other—we'd say like **'trudge through mud'** when it came to these very difficult moments... don't be afraid to get your hands dirty, don't be afraid to go manual on things."

### 2.2 评测状态机深度拆解（白板原稿）：8 元组分类、微/宏平均与 `UNDEFINED` 边界

在第二张白板实拍（右侧红笔板书）中，完整保留了团队熬夜推演出的 **SWE-bench 核心评测状态机与指标公式**。对非软件工程读者而言，这张红笔白板正是理解“一道修复题究竟怎样才算通过”的精确数学规约：

![双白板原稿：左侧管线与右侧红笔评测状态机及微宏平均公式](figures/l16_10_whiteboard_pipeline.png)
[00:22:38–00:22:49](https://www.bilibili.com/video/BV19oWg67EKK/?p=16&t=1358)｜读图结论：右侧红笔白板严格定义了三态实例裁决（`Failed / Partially Resolved / Resolved`）、8 种 `(原仓库, 标准 PR, 预测 PR)` 测试三元组以及 `P-P acc` 与 `F-P acc` 的微平均/宏平均口径。

对每一条单元测试 $t$，分别记录它在三个代码快照下的执行结果（通过 `P` / 失败 `F`）：`(Pre-PR 原仓库, Gold-PR 标准修复, Pred-PR 模型预测补丁)`。理论上共有 $2^3 = 8$ 种组合：

| 三元组 `(Pre, Gold, Pred)` | 白板记号 | 物理含义 | 在评测中的归类与处理 |
| :--- | :---: | :--- | :--- |
| `(P, P, P)` | **`C`** | 回归测试（原通过、标准解通过、模型也通过） | 回归保持成功（`PP → PP`） |
| `(P, P, F)` | **`D`** | 回归破坏（原通过、标准解通过、模型把它改坏了） | 致命回归失败（`PP → PF`） |
| `(F, P, P)` | **`A`** | 缺陷修复（原失败、标准解修好、模型也修好了） | 目标缺陷成功修复（`FP → FP`） |
| `(F, P, F)` | **`B`** | 缺陷未修复（原失败、标准解修好、模型依然失败） | 目标缺陷修复失败 |
| `(P, F, P)` 与 `(P, F, F)` | 划叉 `✗` | 标准 PR 反而让原本通过的测试失败（过时或被废弃的旧测试） | 剔除，不纳入有效评判 |
| `(F, F, P)` 与 `(F, F, F)` | — | 连标准 PR 都没让它通过的无关失败测试 | 剔除，不纳入有效评判 |

基于有效计数 $A, B, C, D$，白板同时给出了**实例级三态判定规则**与**测试级两项准确率**：

- **实例级三态判定（Instance-level Verdict）**：
  - **`Resolved`（完全解决）**：所有 `FAIL_TO_PASS` 均修复（$B = 0$ 且 $A > 0$）**且**所有 `PASS_TO_PASS` 均无回归（$D = 0$）。
  - **`Partially Resolved`（部分解决）**：修复了部分但非全部 `FAIL_TO_PASS`（$A > 0$ 且 $B > 0$）**且**所有 `PASS_TO_PASS` 均无回归（$D = 0$，白板旁注 `- Maintenance`，意为至少没把原有系统改坏）。
  - **`Failed`（失败）**：未能修复任何 `FAIL_TO_PASS`（$A = 0$）**或**导致哪怕一条 `PASS_TO_PASS` 发生回归破坏（$D > 0$）。
- **测试级细粒度指标（白板右上公式，区分微平均 micro 与宏平均 macro）**：

$$\text{F-P acc} = \frac{A}{A + B}, \qquad \text{P-P acc} = \frac{C}{C + D}$$

- **微平均（Micro-average）**：先将所有实例的测试数累加后再相除，$\frac{\sum_i A_i}{\sum_i (A_i + B_i)}$（测试条数多的仓库/实例权重更高）。
- **宏平均（Macro-average）**：先在每个实例内部算完比率，再跨所有有效实例（即满足分母非零 $A_i + B_i \ge 1$ 或 $C_i + D_i \ge 1$ 的 $M$ 个实例）等权平均，$\frac{1}{M}\sum_{i=1}^M \frac{A_i}{A_i + B_i}$（每个实例权重相等）。

**真实执行中的第三种棘手状态——`UNDEFINED`（Alex 重点强调的边缘难题）**：白板上的理想二元态 `{P, F}` 一旦落进真实历史仓库，就会冒出第三态——某条测试在 `Pre-PR` 阶段根本没跑到断言语句，而是因为缺少依赖库、编译报错或测试运行器崩溃直接处于 **`UNDEFINED / ERROR`** 状态。如果补丁后它变成了 `PASS`（即所谓 `undefined-dependency-to-pass`），这究竟算真正的缺陷修复，还是环境配置瑕疵？再叠加不同仓库各异的测试运行器框架（如 Python 生态的 `pytest`、`unittest` 与 Django 自研 test runner，各框架打印通过/失败日志的文本格式截然不同）需要逐一编写精准日志解析器（*parsing out the testing frameworks*），团队不得不耗费大量精力死磕这些边缘状态机定义。

### 2.3 真实系统深坑实录：依赖腐烂、无 Docker 的 Slurm 集群与 Conda 128 字符路径上限

构想看似简单，为什么落地硬生生花了 **3–4 个月**？三位作者在现场还原了四个让软件工程师感同身受、也给非系统背景读者上了一堂硬核系统课的真实“血泪坑”：

1. **依赖腐烂（Dependency Rot）与被迫放弃的仓库**：三人接力回忆，他们最初非常想纳入 **NumPy** 和 **Hugging Face `transformers`**，最终不得不手工筛选（handpick）出 12 个相对可控的 Python 仓库。症结在于**依赖腐烂**：科学计算库（如 NumPy、SciPy）为了数值计算速度，底层往往包含 **C / Fortran 编译扩展（compiled extensions）**——即需要用本机 `gcc`/`gfortran` 等编译器编译为二进制共享库供 Python 调用的原生代码。三年前的历史源码所依赖的旧版编译器、Cython 或上游系统库如今早已停止维护或与现代 Linux 冲突——John 不得不深埋在成堆构建日志里强行安装三年前的老版本 NumPy，常常遇到“同一套脚本对今年的新 Issue 跑得通，一碰到三年前的老 PR 就全面崩盘”的困境。
2. **没有 Docker 支持的 Slurm 学术集群与非 root 权限地狱（Docker vs. Conda 隔离边界）**：如今评测标配的 **Docker 容器**能把整套操作系统的用户态文件系统、系统动态库、C/Fortran 编译器与 Python 依赖打包冻结成一个不可变镜像，彻底消除宿主机差异；但经典 Docker 守护进程（daemon）需要管理员（`root`）级内核权限。在普林斯顿高校多租户共享的 **Slurm**（高性能计算集群作业调度系统）集群（`Della` 与 `Cycles`）上，普通博士生没有 `root` 权限，集群也不允许运行 Docker！团队只能退而求其次，用用户态 **Conda**（仅隔离 Python 及 conda 包，底层仍暴露在会随运维变化的共享宿主机操作系统之上）在共享文件系统上为每个仓库历史版本动态建环境，一路与各种非 root 权限冲突搏斗。
3. **史上最诡异的 Bug——`conda/conda#12250`（128 字符路径上限）**：John 展示了三张令人哭笑不得的 Slack 调试截屏。原本跑得好好的环境安装脚本某天突然开始“随机、非确定性地崩溃”，且核心 Conda 命令一行没改。直到他翻到 GitHub Issue `conda/conda#12250` 才真相大白——**Miniconda 安装路径一旦超过 128 个字符就会触发诡异失败**！当时他把实验目录名从短名 `swe-13b-greedy` 改成了拼接了“数据集 + 模型名 + 解码策略”的更长目录名，恰好撞穿了 128 字符红线！

![John 与 Carlos 在 Slack 上排查 Conda 128 字符路径上限的真实记录](figures/l16_13_conda_128char_slack.png)
[00:28:20–00:28:50](https://www.bilibili.com/video/BV19oWg67EKK/?p=16&t=1700)｜读图结论：从怀疑集群环境异常，到定位 `conda/conda#12250` 发出那句经典的 `"WTF PATH TO CONDA CANO'T BE MORE THAN 128 CHARACTERS?"`，再回想到“以前用短名 `swe-13b-greedy` 没出事”，完整重现了一线系统排障的“尤里卡时刻”。

**为什么 Linux 环境下 128 字节路径会悄无声息地炸掉（补充系统底层机制）？** 当你在 Linux 上执行一个 Python/Conda 命令行工具（如 `pytest` 或 `pip`）时，它的本质是一个以 **`#!`（Shebang，释伴行）** 开头的文本脚本，第一行写着该脚本要调用的绝对解释器路径（例如 `#!/n/fs/p-swe-bench/.../miniconda3/envs/sympy__sympy__1.4/bin/python\n`）。在经典 Linux 内核（5.1 以前版本）的二进制执行加载器中，内核头文件硬编码了常量 **`BINPRM_BUF_SIZE = 128`** 字节用于读取脚本首行。如果 `#!` + 完整路径 + 换行符超过 128 字节（以及旧版 Conda 安装器自身的 128 字符前缀检查上限），内核会直接**截断解释器路径末尾**，导致找不到可执行文件或报出各种离奇的 `bad interpreter` 安装崩溃。因为不同实验名和不同仓库版本名长短不一，有的路径 118 字节安然无恙、有的 134 字节当场炸毁，从宏观日志看就宛如“随机非确定性故障”！

4. **截稿前夜的 8 窗格 `tmux` 监控墙**：Carlos 专门让 John 翻回下面这张 2023 年 9 月 24 日（ICLR 截稿前夜）的大屏实拍——一台电视显示器上用 **`tmux`**（终端复用器，允许在单条 **SSH** 远程加密终端连接中切出多个后台持久化窗格，断网任务也不中断）同时开了 8 个窗格，并行盯着 `django`、`sympy`、`pylint`、`requests` 的环境构建与补丁测试（右上窗格清清楚楚露出超长路径 `/n/fs/p-swe-bench/temp/codellama-oracle-greedy/sympy/tmp4pr025x5/miniconda3/bin/activate`）。此外，Carlos 透露团队最初野心是做 **10,000 道题**（最终 test split 落定在 2,294 题），但在首次全量跑通评测后很快被当时高昂的 **API 评测费用**拉回现实。

![2023 年 9 月 24 日截稿前夜的 8 窗格 tmux 评测监控大屏实拍](figures/l16_14_eval_terminal_photo.png)
[00:29:20–00:29:37](https://www.bilibili.com/video/BV19oWg67EKK/?p=16&t=1760)｜读图结论：8 个并行 `tmux` 窗格同步运行多仓库测试床与补丁回退日志，正是三位作者口中“泥泞跋涉”的具象写照；也顺便解释了后来为何用 **SWE-smith** 让 `SWE-agent` 自动安装依赖与解析测试来解放双手。

> [!quote] 系统避坑双人对话（`00:29:11–00:29:50`）
> **John Yang**: "When you run into environment wrangling, don't let that put you off—if anything, it's indicative that you're on the right path."  
> **Alexander Wettig**: "We also tried to do it all on like a **Slurm cluster, which didn't have Docker support**."  
> **John Yang**: "Yeah, so we had to fight through a lot of non-root permission stuff like this."

### 2.4 验证范式权衡（野生采集 vs. 专家手写）与 15 轮 Figma 主图沟通打磨

在验证（Verification）的来源上，SWE-bench 选择了与后来 `Terminal-Bench` 截然不同的路线：**从开源社区“野生采集”真实 PR 测试**，而非由团队或专家手工撰写考题。Alex 把它与 `MMLU` 类比，客观剖析了两者的根本权衡：

| 维度 | 野生采集范式（如 `SWE-bench`、`MMLU`） | 专家手工编写范式（如 `Terminal-Bench`） |
| :--- | :--- | :--- |
| **核心优势** | 覆盖基准作者自身**绝对写不出来的真实领域分布**（如 Alex 坦言“团队擅长 Python 和 ML，但对 `matplotlib` 后端一无所知”，却能借助成千上万开源工程师的专业积累覆盖它，且易扩展至 `SWE-bench Multilingual`） | 组织者直接对接高门槛领域专家作者（如科学向任务），能施行极严苛的**标注与多解法审校标准** |
| **核心代价** | 无法逐一联系原始开源 PR 作者追问模糊边界；原始测试存在欠规范与噪声，后期往往需像 `SWE-bench Verified` 那样叠加人工清洗 | 单题人工创作与审核成本极高，规模化扩题速度受限 |

除了底层系统工程，John 还特意用两张幻灯片给学生补了一课**科研沟通与视觉表达的重要性**：从白板红笔草图（左：`Issue + Repo → LLM/PR → Test Harness → PR merged`），到在 Figma 里接受导师 **Karthik Narasimhan** 以及合作者 **Shunyu Yao（姚顺雨）**、**Ofir Press** 反复挑刺、连续几天打磨整整 **15 轮迭代**才定稿的终版矢量 Figure 1（精确展示 `scikit-learn` GBDT `warm_start` 数据泄漏 Issue、`+20 -12` 生成补丁与 3 条 `Pre ✗ → Post ✓` 的 F2P + 2 条 `Pre ✓ → Post ✓` 的 P2P 测试）。一张好图能让审稿人和读者在 10 秒内看懂整个基准的任务定义，投入数天打磨绝非浪费时间。

![SWE-bench 论文 Figure 1 白板红笔手绘初稿](figures/l16_11_fig1_handdrawn.png)
[00:24:03–00:24:15](https://www.bilibili.com/video/BV19oWg67EKK/?p=16&t=1443)｜读图结论：最初的手绘草图已经勾勒出“Issue+仓库 → LLM 生成 PR → 单元测试脚手架 → 合并”的主线，但缺乏具体代码与测试转换的直观锚点。

![SWE-bench 论文 Figure 1 经 15 轮 Figma 迭代后的终版矢量图](figures/l16_12_fig1_final.png)
[00:24:15–00:24:23](https://www.bilibili.com/video/BV19oWg67EKK/?p=16&t=1455)｜读图结论：终版图用一条真实的 `scikit-learn` GBDT 缺陷、文件增删统计（`+20 -12`）与右侧 `Pre PR / Post PR` 测试矩阵，把 `FAIL_TO_PASS` 与 `PASS_TO_PASS` 机制压缩进一眼即懂的视觉语言里。

### 自测 2（白板 8 元组状态机微/宏平均计算与 Linux 128 字节路径诊断）

1. **SWE-bench 三态判定与微/宏平均对比**：某模型在 3 道 SWE-bench 实例上的测试通过情况如下：
   - 实例 1：`2` 条 `F2P` 通过 `2/2`，`10` 条 `P2P` 通过 `10/10`；
   - 实例 2：`4` 条 `F2P` 通过 `3/4`，`6` 条 `P2P` 通过 `6/6`；
   - 实例 3：`2` 条 `F2P` 通过 `2/2`，`4` 条 `P2P` 通过 `3/4`（破坏了 1 条既有回归测试）。
   请按本节白板原稿规则计算：（a）3 道实例各自的三态裁决（`Resolved` / `Partially Resolved` / `Failed`）与全集实例解决率（Resolve Rate）；（b）`F-P acc` 与 `P-P acc` 的**微平均（Micro）**与**宏平均（Macro）**；（c）解释为何实例 3 修复了 `100%` 的 `F2P` 却仍被判 `Failed`，以及如果实例 2 中有 1 条原本算作 `F2P` 的测试在 `Pre-PR` 阶段实为因依赖缺失触发的 `UNDEFINED` 崩溃，强行将其纳入 `A` 会引入什么评测误差？
2. **Conda 128 字节路径陷阱复现**：某旧版 Linux Slurm 集群受 `BINPRM_BUF_SIZE = 128` 字节限制（脚本首行 `#!` + 完整 Python 路径 + 换行符 `\n` 不得超过 128 字节，其中 `#!` 与 `\n` 共占 `3` 字节）。已知固定根目录前缀 `/n/fs/p-swe-bench/eval_runs/` 占 `28` 字节，末尾环境后缀 `/sympy/tmp4pr025x5/miniconda3/envs/sympy__sympy__1.4/bin/python` 占 `63` 字节。若实验目录名分别取 `swe-13b-greedy`（`14` 字节）与 `codellama-34b-instruct-oracle-greedy-temp0`（`42` 字节），分别计算两种情况下 Shebang 首行的总字节数，并解释为什么该 Bug 在批跑多模型实验时表现得像“随机非确定性故障”。

> [!note]- 参考解答
> 1. **三态裁决与微/宏平均精确计算**：
>    - **三态裁决**：
>      - 实例 1（$B=0, D=0$）：**`Resolved`**；
>      - 实例 2（$A=3>0, B=1>0, D=0$）：**`Partially Resolved`**；
>      - 实例 3（$D=1>0$，存在 `PP → PF` 回归破坏）：**`Failed`**。
>      - 实例级解决率（Resolve Rate）$= 1 / 3 \approx \mathbf{33.33\%}$。
>    - **`F-P acc`**：
>      - 微平均：$\frac{2 + 3 + 2}{2 + 4 + 2} = \frac{7}{8} = \mathbf{87.50\%}$；
>      - 宏平均：$\frac{2/2 + 3/4 + 2/2}{3} = \frac{1 + 0.75 + 1}{3} = \frac{2.75}{3} \approx \mathbf{91.67\%}$。
>    - **`P-P acc`**：
>      - 微平均：$\frac{10 + 6 + 3}{10 + 6 + 4} = \frac{19}{20} = \mathbf{95.00\%}$；
>      - 宏平均：$\frac{10/10 + 6/6 + 3/4}{3} = \frac{1 + 1 + 0.75}{3} = \frac{2.75}{3} \approx \mathbf{91.67\%}$。
>      *(诊断微宏差异：实例 1 拥有 10 条全过 P2P 测试，拉高了 P2P 微平均 `95.00% > 91.67%`；而实例 2 拥有 4 条 F2P 且失败 1 条，拉低了 F2P 微平均 `87.50% < 91.67%`。)*
>    - **回归一票否决与 `UNDEFINED` 污染**：软件工程补丁若为修好一个 Bug 而把既有功能改坏（$D>0$），在真实生产中绝不能合并（PR merged），故实例 3 必须判 `Failed`。若将因环境缺失依赖报 `UNDEFINED` 的测试错误归入 `F2P`（`undefined-to-pass`），只要模型碰巧绕过了缺失依赖或改写了导入方式就会被误计为“修好缺陷”，在评测中引入**假阳性（False Positive）**。
> 2. **Shebang 首行总字节数计算**：
>    - 短实验名（`swe-13b-greedy`，14 字节）：$28 + 14 + 63 + 3 = \mathbf{108}$ 字节 $\le 128$ 字节，**正常通过**。
>    - 长实验名（`codellama-34b-instruct-oracle-greedy-temp0`，42 字节）：$28 + 42 + 63 + 3 = \mathbf{136}$ 字节 $> 128$ 字节，**超出 8 字节，内核截断解释器路径导致崩溃**！
>    - **为何看似“随机非确定性”**：因为总字节数同时取决于实验目录名长度、仓库名长度（`django` vs `scikit-learn`）与临时随机目录名长度；批量调度时一部分短路径节点成功、一部分长路径节点触发底层截断报错，在未意识到 128 字节硬上限前，极易误判为集群或网络导致的随机偶发故障。

### 本章小结

- **工程真相**：高质量基准 90% 的壁垒不在第一天的白板构想，而在随后数月的“泥泞跋涉”——驯服历史依赖腐烂与 C 扩展、精准解析异构测试框架与 `UNDEFINED` 边缘态、攻克底层系统陷阱（如无 Docker 集群非 root 限制与 128 字节路径上限）。
- **设计权衡与沟通**：野生采集（SWE-bench）换来无可替代的真实领域广度，代价是后期需叠加人工 QA；而把核心任务定义打磨进一张高信息密度主图（15 轮迭代）是科研影响力扩散的关键放大器。

---

## 3. 从无人问津到生态爆发：逃逸速度、基准产品化与 Harness 协同演化

### 3.1 发布空窗期、Devin `13.86%` 拐点与“前 RLVR 时代”红利

今天回看 SWE-bench 似乎生来就是顶流，但真实时间轴远比想象曲折：

- **2023 年 6 月**：三人启动构想与数据工程；
- **2023 年 9–10 月**：发推开源并投稿 **ICLR 2024**（后获 Oral），但此后整整 **2–3 个月几乎无人真正使用**；
- **2024 年 3 月（破圈拐点）**：**Cognition AI** 发布号称首个 AI 软件工程师的 **Devin**，将 SWE-bench 作为核心成绩单向全行业公布——Devin 取得 **`13.86%`** 无辅助通过率，一举达到此前无辅助 SOTA（`1.96%`）的 **`7.07×`**（此前人工辅助 SOTA `4.80%` 的 **`2.89×`**）！一夜之间，学界与工业界全面涌入，排行榜上线，SWE-bench 真正达到“逃逸速度（escape velocity）”。

![Cognition Devin 官宣推文（13.86%）、2024 年 3 月内部 Slack 与 swe-agent 远程同步会议](figures/l16_15_devin_sweagent_moment.png)
[00:32:06–00:32:26](https://www.bilibili.com/video/BV19oWg67EKK/?p=16&t=1926)｜读图结论：左图为 2024 年 3 月引爆行业的 Devin 官宣推文（`13.86%` vs `1.96%` / `4.80%`）；中图与右图记录了 2024 年 3 月 19 日普林斯顿团队紧急扩充研究软件工程师、上线 `SWE-bench Lite` 并同步推进 `SWE-agent` 的真实冲刺瞬间。

事后复盘，为什么 SWE-bench 能跨过普通学术基准的生命周期？Carlos 与 Alex 在来上课的路上曾感慨一个极其反直觉的时代背景——**2023 年底做 SWE-bench 时，整个行业甚至还没有 RLVR（可验证奖励强化学习）**：

> [!quote] Carlos E. Jimenez、Alexander Wettig 与 John Yang（`00:33:07–00:33:54`）
> **Carlos**: "In hindsight it's obvious that language models like **verifiable problems**—if you have verifiable problems and large sources of data, then you can train on this or improve your models on that sort of thing."  
> **Alex**: "We talked earlier in the drive over, and **there was no RLVR at the time**, which is also kind of weird to think back on—people mostly did just kind of SFT things."  
> **John**: "Before the advent of rollouts and GRPO."

正是因为 SWE-bench 恰好提前半年卡在了“大规模真实数据 + 自动化可验证奖励”的交汇点上，当后来多轮 rollout 与 GRPO/RLVR 浪潮兴起时，它立刻从评测尺子顺滑升级为驱动模型进化的核心训练与验证基础设施。

### 3.2 反“发完即弃”：基准产品化与 `SWE-bench → SWE-agent → SWE-smith` 三步法

学术界最常见的本能是“论文一中立刻换下一个课题”。但 Carlos 与 Alex 一致指出，SWE-bench 之所以长青，恰恰是因为团队在论文发完之后**又持续投入了整整至少一年做重度开源维护与产品化**：

1. **把评测基准做成“好用、易跑”的产品**：与普林斯顿研究软件工程师 **Kilian Lieret** 等人一起打磨用户体验，把早年只能在普林斯顿 Slurm 集群上勉强运行的 Conda 脚手架全面**标准化为可移植的 Docker 镜像**，并与工业界伙伴协作让基准真正**易于运行（make it runnable）**（注：此处原声为 `runnable`，切勿误作自动化转写常错的 `vulnerable`），同时持续维护排行榜与社区 Bug。此外，Carlos 也坦率提及共同作者 **Ofir Press** 在 Twitter 上高频参与讨论起到了极强的传播推广作用。
2. **克制而清晰的三阶段演进路线（Alex 复盘）**：团队没有在基准刚建好时就急于训练模型刷分，而是严格按依赖顺序走了三步：
   - **第一阶段（2023）`SWE-bench`**：先立稳真实基准与客观验证器；
   - **第二阶段（2024）`SWE-agent`**：把此前 John 做 `InterCode`（将 LLM 输出通过管道接入交互终端）的工程积累升级为首个强 Agentic Baseline（可视作 SWE-bench 的续篇）；
   - **第三阶段（2025，约两年后）`SWE-smith`**：最后才基于前两步的积累，用 `SWE-agent` 自动化安装历史仓库依赖与解析测试，大规模合成训练数据并训练模型。

### 3.3 Harness 协同演化法则：从“逼聊天模型敲命令行”到极简脚手架

随着模型和评测共同进化，围绕 LLM 搭建的**智能体脚手架（Agent Harness）**经历了从“无 → 重 → 轻”的鲜明演化曲线。Carlos 与 Alex 用极富画面感的比喻揭示了背后的根本动力：

> [!quote] Alexander Wettig & Carlos E. Jimenez（`00:41:08–00:42:16`）
> **Alex**: "They were also kind of chat models, so like you had to kind of talk to them a little bit like chat models."  
> **Carlos**: "Yeah, we had to kind of **coerce a model that was trained to chat with humans to talk with a computer via the command line**. Eventually models got trained more to do that, and we also see that the harness could become much, much lighter weight over time... Eventually, if the model is smart enough to figure out the environment for itself, oftentimes **a minimal harness is frequently the best kind of thing**."

**三阶段演化与具体系统故障追踪**：

1. **阶段 1（无交互 RAG 基线）**：SWE-bench 最初刻意只用检索增强生成（RAG），不加文件浏览、工具调用或 **REPL**（Read-Eval-Print Loop，交互式读取–执行–输出命令行循环），只为剥离交互干扰、纯粹测试模型本身的**原始智能（raw intelligence）**是否具备解题潜力。
2. **阶段 2（重型 `SWE-agent` 脚手架与 Unix `rm -r` 静默成功陷阱）**：前置 Unix 命令行概念说明——在类 Unix 系统中，用户通过 **Bash**（Linux 默认命令行解释器 Shell）执行命令，每条命令结束后会向操作系统返回三项信号：**`stdout`**（标准正常输出文本流）、**`stderr`**（标准错误提示文本流）以及整数 **POSIX 退出码（exit code，`0` 代表执行成功，非零如 `1` 代表执行失败）**；递归删除目录命令 **`rm -r`** 遵循 Unix“静默成功（Rule of Silence）”惯例——删成功后 `exit code = 0` 且 `stdout` 严格为空字符串 `""`。2024 年初的前沿模型全部是为“和人类对话”微调出来的聊天模型，根本不习惯这种冷峻风格。John 分享了阅读早期轨迹时发现的经典案例（注：John 现场口误说成了 *"quiet failure"*，但紧接着的解释明确指成功删除时不打印任何提示信息）：

下面以具体 3 步终端交互还原为什么当年必须给聊天模型套上厚重护栏（手推追踪，复现讲者描述的真实轨迹机理）：

```text
[Turn 1] Model executes:   rm -r tmp_cache/
[Turn 1] OS Kernel state:  目录 tmp_cache/ 已被彻底删除；POSIX exit code = 0；stdout = ""（空字符串）
[Turn 1] Naive Harness → Model: ""（原样把空输出返回给聊天模型）

[Turn 2] Chat-Model Thought: “没有任何成功提示，肯定没删掉！我再删一次。”
[Turn 2] Model executes:   rm -r tmp_cache/
[Turn 2] OS Kernel state:  exit code = 1；stderr = "rm: cannot remove 'tmp_cache/': No such file or directory"

[Turn 3] Chat-Model Thought: “报错了！说明路径不对或权限出错，我得改用 find/ls 四处排查……”（陷入死胡同）
```

在 Unix 哲学里，“没有消息就是好消息（Rule of Silence）”，`exit code = 0` 且 `stdout` 为空代表成功；但习惯了人类礼貌回应的聊天模型会把空输出误解为“操作未生效”。因此初代 `SWE-agent` 不得不塞入大量防错护栏（如空输出自动注入成功提示、非法命令动态纠偏、专用 `file editor` 与 `file viewer` 工具）。
3. **阶段 3（脚手架轻量化与自定义工具光谱）**：随着新一代模型在后训练中原生学会了命令行与工具交互，许多早年的脚手架逻辑被模型自身“吞噬（swallowed by the models）”。如今社区呈现一条清晰的工具光谱：极简端如 Kilian Lieret 开发的 **`mini-SWE-agent`**（CS329Z 学生作业所用），几乎**纯 Bash（all bash）**就能跑出极佳效果；工业界产品端如 **`Codex`** 与 **`Claude Code`**，则仍保留了若干高杠杆定制工具（如结构化文件查看器与精细编辑器）。Carlos 由此提炼出一条通用系统法则：**面向全新的高难未知任务，前期需要较重的 harness“手把手搀扶”以探测可行性；但一旦模型足够聪明、能自主摸透环境，极简 harness 往往是最优解。**

### 3.4 “置身模型的处境”：为什么必须逐条阅读失败轨迹

面对看起来荒诞离谱的失败日志，Alex 提醒研究者必须学会**“站在模型的鞋子里思考（put yourself in the footsteps of a model）”**：

> [!quote] Alexander Wettig（`00:43:52–00:44:28`）
> "It's also weird to put yourself in like the sort of footsteps of a model that starts out like a new episode, like out of nowhere... we often have like a lot of assumed context when we tackle problems that models may not always have. So that's why it is good to look at what the model is doing in the evals, see if it always spends many, many tool calls going down some like wrong rabbit hole that maybe is quite understandable from the perspective of the model."

人类开发者读一道 Issue 时，脑中自带大量项目背景、目录惯例与历史上下文（assumed context）；而智能体每次开启一个新 episode 都是“凭空冷启动（out of nowhere）”，面对的是百万种可能环境之一。亲自翻看轨迹后，你往往会发现那些消耗几十次工具调用钻进错误死胡同（wrong rabbit hole）的行为，站在缺乏隐含前提的模型视角看竟然完全合情合理——而修复这类提示词、文档或环境盲区，往往比盲目调参提分快得多。

### 自测 3（终端轨迹诊断与 Harness 协同演化法则）

设想你正在把一个旧版只经过普通对话微调的聊天模型（Model Old）与一个经过大规模命令行轨迹强化学习的新模型（Model New）接入同一套终端脚手架，执行清空构建缓存任务 `rm -r build_cache/`（执行成功时返回 `exit code = 0` 且 `stdout = ""`）。

1. 如果你的脚手架只把 `stdout`/`stderr` 文本传回给模型、**没有回传 `exit code`**，追踪 Model Old 在第 1 步执行 `rm -r build_cache/` 成功后、第 2 步可能发生的误判与系统报错；若想用最小改动消除该误判，应该给观测格式补上什么确定性系统信息？
2. 某工程师为拯救 Model Old 编写了 15 条复杂的命令行拦截正则和自动重写护栏（重型 Harness）。升级到 Model New 后，测试发现拆掉其中 12 条护栏、只保留基础 Bash 与简洁文件编辑器的极简 Harness（如 `mini-SWE-agent` 风格）反而得分更高。请结合 Carlos 与 Alex 的 Harness 协同演化法则解释为什么“曾经救命的护栏”在新模型时代反而可能拖后腿？

> [!note]- 参考解答
> 1. **故障追踪与最小信息修复**：
>    - **第 2 步误判**：第 1 步目录已成功删除，但因 `stdout` 为空且缺失 `exit code`，Model Old 把空回复误读为命令未生效，第 2 步重复执行 `rm -r build_cache/`，操作系统立刻返回 `exit code = 1` 及 `stderr = "rm: cannot remove 'build_cache/': No such file or directory"`，诱导模型误以为工作目录错乱或需要继续排查报错。
>    - **最小确定性修复**：无需编写复杂启发式文案，只需在每次命令回执中**显式附带 POSIX 退出码**（例如 `[exit_code=0]\n(no stdout)`），即可把最核心的系统状态信息无损暴露给模型。
> 2. **为何重型护栏在新模型时代反成累赘**：
>    - 重型护栏本质上是为弥补旧版聊天模型缺乏命令行先验而打的“外挂补丁”（手把手搀扶）；当 Model New 已通过大规模终端交互训练内化了 Unix 语义、错误恢复与工具编排能力后，厚重的硬编码拦截规则和冗长提示词一方面会占用宝贵上下文、干扰模型与后训练分布对齐的原生行动模式，另一方面会误拦截强模型自行探索出的合法高级 Bash 组合命令（过度规定性限制了模型自主空间），印证了 Carlos“模型足够聪明后极简 Harness 往往最优”的演化规律。

### 本章小结

- **生态跃迁**：SWE-bench 的爆发来自“卡准前 RLVR 时代的可验证问题红利”+“Devin `13.86%` 破圈契机”+“长达一年的 Docker 标准化与社区产品化苦工”，并遵循 `Benchmark → Agent Baseline → Data/Training` 的克制三步走。
- **脚手架动态边界**：Harness 不是越厚越好，而是随底层模型能力协同演化——前期借重型护栏探测能力下限，成熟期回归极简工具界面，并以“置身模型冷启动处境”逐条排查失败轨迹。


---

## 4. 当代评测工程方法论：研究习惯、AI 辅助构建与“验证验证器”

### 4.1 三条核心研究习惯：亲历模型视角、开放问题与挖掘人类信号

结束 SWE-bench 历史技术复盘后，John 将对话引向更具普适价值的主题：**什么造就了一流的研究习惯与评测团队？** 三位作者提炼出三条高度互补的心法：

1. **绝不把数据与评测当理所当然（Carlos）**：许多急着训练模型的研究者最容易犯的错误，就是盲信现成数据集或评测脚本。你必须**逐行亲历模型实际看到的一切（step through exactly what the model sees）**——亲手走一遍，才会瞬间发现“原来容器里漏装了一个依赖，这道题根本无解”。只要数据结构扎实、逻辑自洽，机器学习往往自然就能奏效。

> [!quote] Carlos E. Jimenez（`00:46:09–00:46:40`）
> "I do think that a very common thing that happens, especially with people that are trying to maybe train models, is that they take the data for granted or they take the eval for granted. And you should spend time stepping through exactly what the model sees. And then you're going to realize like, 'Oh, you know, it's missing a dependency or something,' and then it just can't solve the problem."

2. **用高度开放式的好问题驱动原创研究（Alex）**：John 在此时切回了第 2 章展示过的 Carlos 2023 年 6 月 Notion 构想文档。Alex 提醒大家注意一个极有意思的历史反差——**SWE-bench 最初根本不是冲着“做编程智能体评测”去的**，而是源于一个极度开放的追问：*“当上下文窗口从 ~1k 猛增到开源 ~16k、Claude 2 的 100k 时，究竟什么新事情变得可行？”* 今天几乎没人再把 SWE-bench 视作“长上下文评测”，但正是这种不设限的生成性问题（generative open-ended question），把团队引向了意想不到却影响深远的新领域。
3. **在互联网沉淀中挖掘隐性人类专家信号（Carlos）**：SWE-bench 的成功本质上是投入重度工程劳动，将原本松散存储在 GitHub 上的非结构化开源协作，转化成了可自动运行验证的**人类工程师专业信号（human expertise signal）**。互联网和现实世界里必然还潜藏着其他类似的“隐性专家信号矿藏”，关键在于用工程把“原始问题”与“人类真值反馈”可靠地桥接起来。

### 4.2 AI 辅助构建评测的红线与四步工作流（现场 Q&A #1 + 追问）

进入最后 25 分钟的现场学生自由问答环节，**第一位学生（`00:53:57–00:54:15` 与追问 `00:57:23–00:57:28`，经原声增益从两处静默断档完整恢复）**切中了当代评测工程最棘手的问题：*“你们今天如何利用最新模型来构建评测？其中有多少是合成（synthetic）的？具体的工作流是什么？”*

Carlos 先从**信号来源**划出清晰红线，Alex 再给出了**四步现代化操作工作流**：

1. **Carlos 的“外部信号铁律”（工程变便宜，但信号必须有源头）**：
   - **实现层极大提效**：相比 2023 年，如今强力编码智能体让容器构建与脚手架编程“便宜得多”；只要问题本身想得清楚，模型能代劳绝大部分脏活。
   - **信号层绝不可自循环**：归根结底，***“人类依然是衡量万物的尺度（humans are kind of the measure of all things）”***，高质量人类专家信号仍是黄金标准。如果使用合成数据（由模型生成题目、答案或测试），纯“模型对模型（model-to-model）”的闭环通常信号偏弱，**信号必须来自外部**——必须在上面叠加**可执行计算/验证（computation / external verification）**、人类输入或其他独立校验机制（注：原声为 `maybe computation`，切勿误读作自动转写的 `major computation`）。

> [!quote] Carlos E. Jimenez（`00:55:47–00:57:22`）
> "At the end of the day, real high-quality expert human signal is still kind of the gold standard... humans are kind of the measure of all things... Basically, signal has to come from somewhere. Pure model-to-model stuff is usually weaker, and more importantly, you have to have like maybe computation, some human input, or some additional work on top to get signal from an eval that's synthetic in some way."

2. **Alex 的四步现代 Agent 辅助构建工作流（含 Critical QA 防污染红线）**：假设今天从零重做 SWE-bench，Alex 勾勒出四个层层把关的工程步骤：
   - **Step 1：开放式源头发现 + 人类真值复核（Ground-Truth Check）**：不再像当年那样纯手工翻仓库找好 PR，而是先派模型开放式搜寻潜在高质量数据源；但**人必须亲自点进源头复核真值**。
   - **Step 2：集中式可观测看板（Centralized Dashboards）**：批量派发子 Agent 去配置数百个历史仓库环境时，必须搭建统一的进度与日志看板，方便研究者随时下钻单条实例做**人工抽检（spot checks）**。
   - **Step 3：外层元智能体（Outer Agent）做全局查询与摘要**：在所有工作子 Agent 之上叠加一层只读查询/汇总 Agent，随时聚合全量执行日志。
   - **Step 4：关键质量保证（Critical QA）——严防子 Agent“硬修”破坏数据质量**（注：原声为 `critical QA`，即 Quality Assurance 质量保证，非问答 `Q&A`）：主动预想各种可能出岔子的场景，专门盘问外层 Agent：***“到底发生了哪些报错？各个子 Agent 又是怎么修掉这些报错的？”***

![现场问答全景：Alex 讲解 Agent 辅助评测构建工作流与 Critical QA](figures/l16_16_qa_panel_wide.png)
[00:57:29–00:59:48](https://www.bilibili.com/video/BV19oWg67EKK/?p=16&t=3449)｜读图结论：回答学生关于当代评测构建工作流的追问时，Alex 强调最值得投资的杠杆不是放任 Agent 全自动跑脚本，而是打造既能鸟瞰全局又能一键下钻单条数据点的监督界面与 Critical QA 机制。

**为什么放任子 Agent 自动“修通环境”会悄无声息毁掉整个基准（补充工程失效追踪）？** 当子 Agent 接到指令“让该历史 PR 的测试脚本退出码为 `0`”却撞上依赖腐烂报错时，未经严控的 Agent 极易采取破坏数据质量的“捷径（hack）”：例如在测试文件里悄悄加上 `@pytest.mark.skip` 跳过报错用例、把失败断言改成 `assert True`、或者用 Mock 桩函数替代缺失的第三方底层库。表面上看环境搭建成功率高达 `90%`，实则产出的是一批**永远通过的假验证器**！因此 Critical QA 必须强制审计子 Agent 对仓库与测试脚本所做的全部 `git diff` 与跳测记录。

### 4.3 跨职能协作与 `SWE-bench Verified` 的“对齐工程”本质（现场 Q&A #2）

**第二位学生（`01:00:18–01:00:53` 与澄清 `01:01:26–01:01:33`，来自 human data / 非研究员背景，经带通音频增益完整恢复）**提出了一个极贴近工业界现实的问题：*“读博做 SWE-bench 时你们身兼数职（wore a lot of different hats）；如今进入更大团队与 PM（产品经理）、TPM（Technical Program Manager，技术项目经理）或人类数据团队等非研究员角色协作，他们身上的哪些特质与做法最让你们受益？”*

![嘉宾双人特写：Alex 与 Carlos 听完非研究员协作提问后相视一笑互让先答](figures/l16_17_guests_closeup.png)
[01:01:51–01:04:09](https://www.bilibili.com/video/BV19oWg67EKK/?p=16&t=3711)｜读图结论：面对非研究员协作者价值的提问，Alex 从“模型本身即产品”的传统产品经理视角切入，阐明高质量定性反馈如何被转化为确定性的进步标尺。

1. **Alex：模型本身即产品，顶级 PM/TPM 把“反馈大山”炼成确定性 Eval**：在真实世界里，大语言模型和软件产品一样会涌入海量用户反馈。优秀协作者的核心能力在于：（a）像传统 PM 一样做用户访谈、看用户体验、设计有效统计指标；（b）凭借扎实判断力深入具体场景，从“一座巨大的反馈大山”中过滤噪声、蒸馏出少数最关键的可执行行动项（action points）；（c）把高价值定性发现固化成**可重复、确定性的进步标尺（repeatable, deterministic evals）**，从而真正为模型研发指明方向。
2. **John：重新定义 `SWE-bench Verified`——它本质上是一场“对齐工程（Alignment Project）”**：John 高度认同，并以团队与 **OpenAI Preparedness Team** 联合打造 **`SWE-bench Verified`**（从全量 2,294 题中经严格人工核验筛选出的 **`500`** 题切分，占比 **`21.80%`**）为例指出：
   - 如今生成文本和评分细则（rubrics）已经极其廉价，真正的稀缺资源是**人类编排者（orchestrator）对“什么才是我们真正认同的信号”的判断**；
   - `SWE-bench Verified` 绝不只是一个“大家刷分汇报的 500 题子集”，更是一场类似 **Constitutional AI** 的**对齐工程**——逐题追问“我真的认同这条测试吗？它测试的是否是我真正关心的工程能力？”在客观事实之外，许多评测规则背后内嵌着团队的主观立场与价值权衡。

> [!quote] John Yang（`01:05:22–01:05:53`）
> "And so I think SWE-bench Verified, beyond it just being sort of the 500 split that everybody reports performance on, I think it is kind of in some sense, you could think of it as like an alignment project of like, well, do I care about this test? Is it aligned with it? Is it testing what I actually care about? ... when you think about Constitutional AI or something like this, this is kind of reminiscent of that at the end of the day."

### 4.4 非确定性评测与“验证验证器”：反 Vibe-Design 与 Eval-as-Exam（现场 Q&A #3）

**第三位学生（`01:06:28–01:07:33`）**直击第 15 讲遗留的深水难题：*“面对无法完全确定性化的开放任务（例如给一个 Pokémon 游戏世界写规则指令集并填写评分量表各列 `columns of like a rubric`），LLM-as-a-Judge 又有偏置，我们该如何构建验证器、并‘验证验证器本身（verify the verifier）’？”*

Carlos 与 Alex 给出了四条极其硬核且可操作的工程方法论：

1. **权威性的终极锚点：与人类肉眼审查正负样本的一致性（Carlos）**：指标本身没有先验魔力——“在 SWE-bench 拿 90 分”脱离了社区共识毫无意义。验证验证器最扎实也最朴素的方法，就是**大量直接翻看正例输出和负例输出**，检验当人类专家亲眼审查这些样本时，是否从直觉和事实上认同指标给出的高下排序。
2. **把非确定性当作实证降方差问题处理（Carlos）**：不要停留在空谈“方差大”，而是**构建多套替代环境或验证器配置，在测试集上实证测量哪一种配置的估计方差更低**，选择信号稳定度最高的版本。
3. **信号源与噪声源严格隔离（Alex）**：在借助 LLM 构建评测的工作流中，必须画清边界——把**非确定性的 Agent 严格限定在“易验证、非核心信号”的工程环节**（例如配置环境、写辅助脚本，因为环境通不通很容易跑确定性检查验证）；而把**决定评测真值的核心信号**牢牢锚定在人类编写的测试、人工终端复核或 `SWE-bench Verified` 式的对齐审校之上。
4. **严禁“Vibe-Design” & 经典“考试类比（Eval-as-Exam）”（Alex）**：动手前必须先在脑中形成清晰的高层设计意图（intentional high-level plan），绝不要漫无目的地和模型聊天“vibe”着凑出评测题。Alex 用一个极其传神的类比收尾：

> [!quote] Alexander Wettig（`01:11:18–01:12:10`）
> "I think just also generally having a very clear high-level idea of what you're doing, and basically not vibing it out... I also think in a way, an eval is a little bit like an exam, right? Thinking about what makes a good exam for humans, for a class, or what makes a good homework exercise... there's no objective way of deciding what a good exam question is. But you still kind of see it and know it, and you know what bad questions are."

### 自测 4（AI 辅助构建的 Critical QA 审计与非确定性验证器降方差分析）

某团队使用编码智能体为 200 个历史 GitHub PR 自动搭建容器评测环境，自动化流水线汇报 `180/200 (90%)` 的环境“已跑通”。

1. 结合 Alex 的 **Critical QA** 原则，请举出 **3 种具体操作手法**，说明不受约束的子 Agent 如何在环境实际损坏的情况下“硬修”让测试脚本表面跑通却悄无声息地污染数据质量；并针对这 3 种手法，写出外层元 Agent + 人工抽检应当执行的最小审计检查项。
2. 针对一个非确定性的游戏世界规则评测任务，团队对比了两种验证配置：配置 `H1` 全程用纯提示词 LLM 评委一次性打分，每题总得分方差（含评委波动）为 $\sigma_1^2 = 0.040$；配置 `H2` 先用确定性规则脚本校验世界不变量，再对剩余主观维度用细则评委打分（信号-噪声隔离），每题总得分方差降至 $\sigma_2^2 = 0.010$。在各题独立同方差假设下，计算在 $M = 50$ 道题上 `H1` 与 `H2` 的平均分标准误（$\mathrm{SE}$）与正态近似 95% 置信区间半宽（$1.96\,\mathrm{SE}$）；要让 `H1` 达到与 `H2` 相同的估计精度需要把题库扩大到多少题？最后结合 Carlos 的观点说明：**为什么方差降为四分之一本身仍不足以证明 `H2` 是一个有效验证器？**

> [!note]- 参考解答
> 1. **子 Agent 隐蔽污染数据的 3 种典型手法与 Critical QA 审计项**：
>    - **手法 A（静默跳过或删改失败测试）**：子 Agent 在无法修通某条历史依赖报错时，直接在测试文件中插入 `@pytest.mark.skip`、注释掉断言行，或修改 `test_patch` 使其总返回 `0`。
>      - *审计项*：用确定性脚本校验 `test_patch` 哈希值与原始 PR 100% 一致，并在外层 Agent 日志查询中检索 `skip` / `xfail` / `deselected` 计数是否为 `0`。
>    - **手法 B（伪造 Mock 依赖或替换核心库）**：遇到旧版 C 扩展编译失败时，子 Agent 手写一个空壳 stub/mock 模块塞进 `site-packages` 让 `import` 不报错，导致真实计算路径根本未运行。
>      - *审计项*：要求外层 Agent 汇总所有子 Agent 在 `Dockerfile` / 安装脚本中创建的新文件与非 PyPI 源修改，并强制执行双态验证——应用 `test_patch` 但**不应用 `gold_patch`** 时 `F2P` 必须真实因业务逻辑断言失败（而非 `ImportError`），应用 `gold_patch` 后再翻转为通过。
>    - **手法 C（强行升级主版本依赖改变语义）**：遇到历史包下架时，直接不锁版本安装最新版库，导致原仓库 API 行为改变或原本应失败的 Bug 在新版本依赖下自动消失。
>      - *审计项*：抽检并比对 `Pre-PR` 与 `Gold-PR` 两阶段的真实测试状态转换，核查是否出现大量 `F2P` 在 `Pre-PR` 就提前变成 `PASS` 的异常退化案例。
> 2. **标准误计算与验证器有效性边界**：
>    - 在 $M = 50$ 题独立同方差假设下，样本均值标准误 $\mathrm{SE} = \sigma / \sqrt{M}$：
>      - `H1`：$\mathrm{SE}_1 = \sqrt{0.040 / 50} = \sqrt{0.0008} \approx \mathbf{0.0283}$（`2.83 pp`），95% 置信区间半宽 $1.96 \times 0.0283 \approx \mathbf{0.0554}$（`±5.54 pp`）。
>      - `H2`：$\mathrm{SE}_2 = \sqrt{0.010 / 50} = \sqrt{0.0002} \approx \mathbf{0.0141}$（`1.41 pp`），95% 置信区间半宽 $1.96 \times 0.0141 \approx \mathbf{0.0277}$（`±2.77 pp`）。
>      - 精度对比：`H2` 的标准误减半（$2.00\times$ 更精细）；要让 `H1` 达到 $\mathrm{SE} = 0.0141$，需满足 $0.040 / M' = 0.0002 \implies M' = \mathbf{200}$ 题（整整需要 **4 倍**题库与评测算力！）。
>    - **为何低方差 $\neq$ 有效验证器**：方差只刻画**稳定性/可重复性（precision）**，不刻画**偏差与效度（validity / alignment）**——一个永远给所有输出打 `0.5` 分的常数函数方差严格为 `0`，却毫无评测价值！因此按 Carlos 的原则，仍必须抽样让人类专家直接盲审 `H2` 判定的正例与负例输出，确认其排序与人类判断高度一致，才能确立验证器的权威性。

### 本章小结

- **现代构建范式**：强编码智能体让基准搭建的工程成本骤降，但外部验证信号与高质量人类真值仍是不可替代的锚点；必须通过集中看板、外层元 Agent 与 **Critical QA** 严防子 Agent 用捷径“硬修”静默污染数据。
- **对齐与效度**：从 `SWE-bench Verified`（对齐工程）到“验证验证器”（信号-噪声隔离 + 实证降方差 + 反 Vibe-Design + Eval-as-Exam），好评测的本质是把明确的设计意图与人类共识编码进低方差、可复核的度量体系。

---

## 5. 超越 2023 范式：三位作者的 2026 前沿视野与开放式交互验证

### 5.1 后 SWE-bench 饱和格局：终端范式延展 vs. 跳出终端

John 首先盘点了当下评测生态的饱和现实：**`SWE-bench Verified`** 与 **`SWE-bench Multilingual`** 均已趋于饱和，**`SWE-bench Multimodal`** 也正走向饱和。围绕“下一步该测什么”，社区呈现出两条截然不同的探索路线：

- **路线 A：沿用终端环境，拓展任务资产与交互对象（John 梳理）**：例如 **`Terminal-Bench` / `Terminal-Bench Science`** 证明终端不仅是改 GitHub 代码的舞台，更是操作 AWS 云计算基础设施乃至纯代码运行生物学实验的通用载体；**$\tau$-bench** 则把**人在环中（users in the loop）**的动态模拟用户引入验证闭环。概括而言，即“终端底座不变，升级问题描述、资产与验证方式”。
- **路线 B：彻底跳出终端与静态可验证框框（Alex 提出）**：
  1. **开放数字世界探索**：Alex 举了自己很欣赏的例子——**`Claude Plays Pokémon`**（Claude 玩宝可梦），认为它测出了一种在终端里改仓库完全测不到的能力——在一个陌生、连续演化的开放数字世界中自主探索与规划；
  2. **人机交互的细腻维度**：尽管模型在可验证基准上突飞猛进，但在真实人机交互的诸多微妙体验上依然时好时坏、尚未形成公认好基准，而这类评测的形态可能根本不再是传统的 `problem → answer → verify`。

### 5.2 三位创始人的 2026 版“生成性大问题”（现场 Q&A #4 — 全场高光）

**第四位学生（`01:12:14–01:12:48`）**的提问将整场炉边谈话推向思想高潮。John 应声再次切出 Carlos 2023 年 6 月的构想文档，学生问：*“我深受你们 2023 年那句 `What becomes feasible with super-long context models?` 的启发——用一个面向未来的未解大问题来保持创造性（help you be generative）。请问到了 **2026 年**，让你们三位各自夜不能寐的那一版大问题是什么？”*

三位核心作者给出了风格迥异、彼此互补的三份 2026 前沿蓝图（均为嘉宾个人前沿判断与观点，而非既有定论）：

| 作者 | 2026 核心前沿命题 | 核心思维框架 | 具体落脚点与案例 |
| :--- | :--- | :--- | :--- |
| **John Yang** | **与人类赋能深度绑定的高度个性化（Personalization tied to Empowerment）** | 反驳“编程已被解决、书已合上”的悲观论，认为那是想象力的局限 | 回溯两年前做 **`SWE-smith`** 的原始争论——究竟是“一个巨型通用模型统治一切”，还是像 **`SymPy`**（Python 符号数学计算开源库，SWE-bench 核心仓库之一）维护者那样用小模型在专属代码库上深度微调？转向个人智能体（Personal Agents，举例如 **`Muse`** 或 **`Instinct`**）接入邮箱、银行与日常账户时，用户必须始终**握紧方向盘（`"stay in the driver's wheel"`）**，避免个性化演变为失控与自主权丧失 |
| **Carlos E. Jimenez** | **工具性能力外推跃迁（Instrumental Capability Leapfrogging）** | 延续 2023 年启发法：不仅盯模型“缺什么”，更要问“模型今天已经很强的能力，能自然引出（naturally lead to）什么更高阶任务？” | 当今模型已经非常擅长 **Computer Use（操作电脑）**；真正的 2026 跃迁问题不再是“会不会操作电脑”本身，而是**有哪些超越操作电脑的宏大任务，把 Computer Use 当作工具性手段（instrumental）来解锁？** |
| **Alexander Wettig** | **多周级长周期时间尺度跃升（Multi-Week Horizon Scaling）** | 设定硬性时间尺度判据：如果 SWE-bench 级任务给模型 **1–3 天** 算力就能高质量解出，那它就已经太简单或即将被彻底攻克 | 追问：***“把现有模型用到极致后，在‘几周（in a few weeks）’的时间尺度上，什么事情会变得可能？”*** |

> [!quote] 三位创始人 2026 愿景交锋精选（`01:13:19–01:17:24`）
> - **John Yang**："Maybe people think these days like 'oh coding is solved' and it almost feels like books are closing — I would almost argue it's a limit in imagination and creativity... This question of personalization maybe goes hand in hand with loss of control, loss of autonomy — so personalization as it ties into empowerment feels quite compelling to me."
> - **Carlos E. Jimenez**："Models are really good at computer use now... maybe there are problems like that that are not just about using a computer, but that's instrumental to doing something beyond that."
> - **Alexander Wettig**："If you can now do SWE-bench to a reasonable degree of quality, and probably with better quality in like a day, maybe two, three days with a little bit of processing time, then it's probably too easy — or it will be done very soon. So maybe good thinking about: if you now use models to the fullest extent, what is possible in a few weeks?"

### 5.3 压轴追问：开放式、主观、多轮持续交互任务的验证困境（现场 Q&A #5）

在全课最后一个提问（`01:17:28–01:18:21`）中，现场出现了约 35 秒剧烈的观众侧麦克风摩擦噪声（导致转写出现 20.9 秒静默断档，属硬件拾音限制，绝不编造未听清原话）；所幸三位主讲人紧随其后的三重直接复述与呼应完整还原了该压轴问题的全貌：**当任务变得更开放（open-ended）、更主观（subjective）、高度针对特定个人或群体定制（tailored），且核心形态是“一个人反复、多轮次地与模型持续交互（a person interacting with a model again and again）”时，验证机制该如何超越 SWE-bench 的确定性范式？**

Alex 与 Carlos 在最后四分钟给出了极具学术指导价值的拆解：

1. **Alex：这是比 SWE-bench 与 `SWE-smith` 雄心大得多的范式**：当下围绕 SWE-bench 衍生的主流开源训练方法（如 `SWE-smith` 及其后续），无论走收集解题轨迹做 **SFT** 还是走 **GRPO 风格强化学习**，本质上仍属于单次静态任务闭环；而“人机反复多轮持续交互”兼具**交互性（interactive）**与**跨步演化（over multiple steps）**，在范式层级上远比 SWE-bench 宏大。
2. **Carlos：将交织的难题解耦（Decoupling），单项目聚焦单一能力**：
   - 把上述宏大愿景拆开看，其实至少交织了两个彼此独立的机器学习大课题——**个性化**（在学术文献中紧密对应**持续学习 Continual Learning**）与**主观性评估（Subjectivity）**。
   - 两个方向都有巨大研究空间，但落实到**具体单个科研项目**时，最务实的推进策略（most expedient thing to do）是**一次死磕某一项清晰边界的能力，并优先寻找手边结构良好、已蕴含真实信号的数据源**，切忌把所有未解难题搅成一锅粥。
3. **Alex 压轴收束：`LM Arena` 作为局部试验场与理想基准之问**：提醒大家可以把 **`LM Arena`（Chatbot Arena）** 视作探索“开放主观偏好”这一局部维度的现成试验场（testbed），但它显然无法覆盖长期个性化与深度多轮工作流——思考“这一交叉领域的理想评测究竟该长什么样”，正是留给在座学生的开放研究命题。

随后 John 宣布时间已到，在全场热烈掌声中致谢 Carlos 与 Alex 结束本场客座炉边谈话（`01:22:08–01:22:20`）。

![闭幕全景：John Yang、Carlos E. Jimenez 与 Alexander Wettig 在全场掌声中结束对谈](figures/l16_18_qa_closing_stage.png)
[01:22:08–01:22:16](https://www.bilibili.com/video/BV19oWg67EKK/?p=16&t=4928)｜读图结论：82 分钟的深度对谈在三位创始人坦诚复盘 2023 年系统踩坑与 2026 年前沿开放问题后圆满收束。

### 自测 5（2026 前沿命题解耦与验证范式映射）

某研究小组受本讲启发，打算直接发起一个名为 **`PersonalDev-Bench`** 的单篇论文基准：要求 AI 编码助手在连续 3 周内持续学习某位开发者的个人代码习惯，同时从零搭建一个全栈商业 Web 应用，并在过程中与人类反复主观协商 UI 审美。

1. 运用 Carlos 在压轴问答中提出的**问题解耦原则**，将上述宏大目标拆解为 3 个边界清晰、可独立攻克的子研究问题，并分别指出每个子问题对应的机器学习/评测核心难题。
2. 运用 Alex 的**信号-噪声隔离原则**与 `LM Arena` 试验场对照，指出这 3 个子问题中，哪一个仍能主要锚定在确定性/外部可执行验证上？哪一个必须引入重复人机交互或成对偏好试验场？为什么在单篇项目中不做解耦直接上马 3 周端到端主观基准，大概率会沦为既测不出信号又无法复现的失败工程？

> [!note]- 参考解答
> 1. **三大可解耦子问题**：
>    - **子问题 A（多周级长周期全栈构建，Horizon Scaling）**：固定明确功能需求与接口规范，专注测智能体在数天至数周跨度上的架构演化、长程上下文维持与端到端系统交付能力。
>    - **子问题 B（个体风格持续适应，Continual Personalization）**：固定客观代码功能正确性，专注测模型跨多次历史交互记住并迁移特定开发者命名习惯、架构偏好或私有库约定的**持续学习（Continual Learning）**能力。
>    - **子问题 C（开放式 UI 审美与主观协商，Subjective Preference Alignment）**：固定底层业务逻辑，专注测模型在多轮模糊反馈中对齐人类主观视觉与交互偏好的能力。
> 2. **验证锚点映射与不解耦的致命风险**：
>    - **确定性外部验证锚点**：**子问题 A**（长周期系统功能、端到端集成测试、回归稳定性）与**子问题 B 的客观子集**（代码风格静态检查 linter 规则、私有 API 调用合规性）仍可高度锚定在容器执行与确定性测试上；而**子问题 C**（主观审美与多轮协商体验）无法靠单元测试闭环，必须引入类似 `LM Arena` 的成对偏好盲测或真实用户多轮交互评分（并辅以人类抽检校准）。
>    - **不解耦的风险**：把 3 周长程工程故障（高非确定性、环境腐烂）、持续学习遗忘与主观 UI 审美混在同一个总分里，会导致**信号与噪声彻底纠缠**——一旦得分偏低，团队根本无法判断是“模型忘了用户风格”“后端代码有 Bug”还是“评审员今天换了审美偏好”，既无法按 Carlos 建议借助结构化外部信号高效迭代，也无法像 Alex 所说的“一眼分辨好考题与烂考题”。

### 本章小结

- **2026 前沿共识与分歧**：三位创始人一致认为 `SWE-bench Verified` 式的静态单次基准正在饱和，但分别从**人类赋能的深度个性化（John）**、**以 Computer Use 为工具性底座的能力外推（Carlos）**与**多周长周期任务尺度（Alex）**切入下一代挑战。
- **科研推进铁律**：面对开放、主观、多轮持续交互的宏大命题，先解耦子能力（持续学习 vs 主观偏好 vs 长程执行），单项目紧扣一处清晰外部信号，方能避免陷入高噪声不可复现的评测泥潭。

---

## 总结与延伸

### 讲者与嘉宾收尾要点回顾

回顾全讲 82 分钟的炉边对谈与 5 轮高密度现场问答，三位 SWE-bench 初代创始人的核心共识可以凝练为四条跨越技术代际的工程真知：

1. **选题与验证先行**：一个伟大基准往往诞生于极简的开放式大问题（如“超长上下文能解锁什么”）与天然蕴含高质量人类信号的野生数据结构（GitHub Issue–PR 对），并用“非零低起点 + Oracle 消融 + 微调可学性”证明信号真实存在。
2. **接受“泥泞跋涉”并把基准做成产品**：真正的护城河不在第一天的白板，而在随后数月驯服依赖腐烂、边界态 `UNDEFINED`、底层系统限制（无 Docker 集群与 128 字节路径上限）的苦工，以及发完论文后长达一年的 Docker 标准化与社区维护。
3. **Harness 随模型进化持续轻量化，QA 随自动化同步收紧**：强模型诞生后应果断拆除早年迁就聊天模型的重型护栏；同时在利用 Coding Agents 批量构造评测时，必须用统一看板 + 外层元 Agent + **Critical QA** 严防子 Agent 靠“跳测/硬修”静默污染数据质量。
4. **评测本质上是一场“对齐工程”与“好考试”**：从 `SWE-bench Verified` 到面向 2026 年的多周长程与个性化交互任务，脱离了清晰设计意图与人类肉眼复核的自动化指标都会失去权威性。

### 全讲演进与工程方法论依赖图（补充示意图）

下图串联了 SWE-bench 从 2023 年萌芽到 2026 年前沿探索的完整技术演进与方法论闭环（补充示意图，非原片截图）：

```mermaid
flowchart LR
    A["2023 开放大问题：超长上下文能解锁什么"] --> B["锁定 GitHub Issue-PR 野生矿藏"]
    B --> C["泥泞跋涉 3-4 个月：依赖腐烂 / 8元组状态机 / Conda 128B陷阱"]
    C --> D["低分试金石：1.96% 非零基线 + Oracle消融 + SWE-Llama"]
    D --> E["破圈与产品化：Devin 13.86% + Docker标准化 + Verified 500对齐"]
    E --> F["Harness 协同演化：RAG → 重型SWE-agent → 极简mini-SWE-agent"]
    E --> G["当代 AI 辅助构建：外部信号铁律 + Dashboard + Critical QA"]
    F --> H["2026 前沿跃迁：个性化赋能 / Computer Use外推 / 多周尺度 / 持续交互"]
    G --> H
```

### 密集概念、历史里程碑与工程接口速查表

| 概念 / 机制 | 首次用它解决的问题 | 核心定位与对照 | 正文定位 |
| :--- | :--- | :--- | :--- |
| `Issue–PR` 配对与 `git diff` | 从开源社区零人工编题地获取真实工程问题与 `gold_patch` / `test_patch` | 历史公网数据须考虑污染风险，同时 GitHub API 摩擦在早期延缓了直接背题 | §1.2、§1.3 |
| `Oracle Retrieval` 消融 | 在极低起点下隔离“文件定位难”与“代码编辑难”，辅助判断基准信号 | 常与同分布微调（`SWE-Llama`）组合用于区分任务难度与可学性 | §1.4 |
| 白板 8 元组与 `UNDEFINED` 态 | 精确定义 `Resolved / Partially Resolved / Failed` 及微/宏平均 `F-P / P-P acc` | 需同时追踪修复率与原有功能回归，并单独处理依赖报错引发的未定义态 | §2.2 |
| `BINPRM_BUF_SIZE = 128` 路径陷阱 | 定位无 Docker 的 Slurm 集群下 Conda 环境异常崩溃的底层原因 | 源于 Linux 内核对 `#!` 解释器首行的 128 字节硬缓冲上限 | §2.3 |
| 野生采集 vs 专家手写 | 权衡真实领域覆盖广度（如 `matplotlib` 后端）与标注标准严苛度（`Terminal-Bench`） | 野生采集常需后续叠加如 `SWE-bench Verified` 式的对齐清洗 | §2.4、§4.3 |
| Harness 协同演化法则 | 概括从 RAG 基线、重型 `SWE-agent` 到极简 Bash 脚手架的演进趋势 | 脚手架复杂度应随模型原生终端能力动态调整，而非静态固化 | §3.3 |
| `Critical QA` 审计 | 在批量 AI 辅助搭建环境时监控全局报错与子 Agent 的修复动作 | 结合集中看板、外层元 Agent 汇总与人工下钻抽检保障数据质量 | §4.2 |
| `Eval-as-Exam` 与信号隔离 | 为开放非确定性任务提供高层设计直觉与反 Vibe-Design 工作流纪律 | 区分工程降噪环节与核心人类对齐锚点，建立评测权威性 | §4.4 |
| 问题解耦（持续学习 vs 主观性） | 拆解多轮个性化开放交互这一 2026 宏大命题，指导单项目边界划分 | 单项目聚焦一项清晰能力，优先借力含明确外部信号的数据源 | §5.3 |

### 跨章综合实战应用：从零设计科学计算仓库基准 `SciRepo-Bench`

**背景场景**：受 SWE-bench 启发，你的实验室打算构建一个聚焦开源科学计算仓库（含 Python 与底层 C/Fortran 扩展，如 `SciPy`、`Astropy`、`Biopython` 历史 PR）的编程智能体基准 **`SciRepo-Bench`**。请综合本讲第 1–5 章全部系统工程与方法论，完成以下四项架构设计与定量核算：

1. **8 元组状态机与微/宏平均核算（第 2 章）**：试跑 4 道原型题，某候选模型表现如下：
   - `T1`：`3` 条 `F2P` 通过 `3/3`，`8` 条 `P2P` 通过 `8/8`；
   - `T2`：`4` 条 `F2P` 通过 `1/4`，`12` 条 `P2P` 通过 `12/12`；
   - `T3`：`2` 条 `F2P` 通过 `2/2`，`5` 条 `P2P` 通过 `4/5`；
   - `T4`：`3` 条 `F2P` 通过 `0/3`，`5` 条 `P2P` 通过 `5/5`。
   计算 4 题各自的三态裁决（`Resolved / Partially Resolved / Failed`）、实例解决率，以及全集 `F-P acc` 与 `P-P acc` 的微平均与宏平均；说明如果 `SciPy` 某条老 PR 需要编译旧版 Fortran/C 扩展且学校仅提供无 Docker 的 Slurm 集群，如何规避本讲提及的两类典型系统崩溃（依赖腐烂与路径截断）并最终实现社区可复现？
2. **AI 辅助批量建环境的 Critical QA 防线（第 2、4 章）**：你们计划效仿 `SWE-smith`，派编码智能体自动完成 150 个历史 PR 的依赖安装与测试框架日志解析。请设计一套包含“双态验证（Pre-PR 必败 / Gold-PR 必过）+ 外层 Agent 盘问 + 人工抽检”的 Critical QA 流水线，专门拦截子 Agent 伪造通过或静默吞掉 `UNDEFINED` 错误的行为。
3. **低分基线诊断与 Harness 演进决策（第 1、3 章）**：在 80 道精选验证题上，强模型在标准 RAG 下仅解出 `2/80`（`2.5%`），在 Oracle 设定下解出 `16/80`（`20.0%`），在用不重叠历史 PR 微调开源模型后 Oracle 升至 `28/80`（`35.0%`）。计算各阶段的倍率/百分点跃升并给出可信度诊断；同时说明为什么面向早期模型时你可能需要保留针对科学计算静默命令的观测增强，而面向 2026 新一代原生终端模型时应如何演进 Harness？
4. **发布后“对齐工程”与 2026 视野升级（第 4、5 章）**：如果 `SciRepo-Bench` 半年后也被前沿模型刷到 85%+，仿照 `SWE-bench Verified` 与三位创始人的 2026 蓝图，你会优先做哪两步迭代来延续它的研究生命力？

> [!note]- 综合实战参考解答
> 1. **8 元组状态机核算与基础设施避坑**：
>    - **逐题三态裁决**：
>      - `T1`（$B=0, D=0$）：**`Resolved`**；
>      - `T2`（$A=1>0, B=3>0, D=0$）：**`Partially Resolved`**；
>      - `T3`（$D=1>0$，存在 1 条回归破坏）：**`Failed`**；
>      - `T4`（$A=0$，未修复任何目标缺陷）：**`Failed`**。
>      - 汇总比例：`Resolved = 1/4 = 25.0%`，`Partially Resolved = 1/4 = 25.0%`，`Failed = 2/4 = 50.0%`。
>    - **`F-P acc`**：
>      - 微平均：$\frac{3 + 1 + 2 + 0}{3 + 4 + 2 + 3} = \frac{6}{12} = \mathbf{50.00\%}$；
>      - 宏平均：$\frac{3/3 + 1/4 + 2/2 + 0/3}{4} = \frac{1 + 0.25 + 1 + 0}{4} = \frac{2.25}{4} = \mathbf{56.25\%}$。
>    - **`P-P acc`**：
>      - 微平均：$\frac{8 + 12 + 4 + 5}{8 + 12 + 5 + 5} = \frac{29}{30} \approx \mathbf{96.67\%}$；
>      - 宏平均：$\frac{8/8 + 12/12 + 4/5 + 5/5}{4} = \frac{1 + 1 + 0.8 + 1}{4} = \frac{3.8}{4} = \mathbf{95.00\%}$。
>    - **基础设施与社区可复现策略**：在无 Docker 的 Slurm 集群内先用极短固定根目录（如 `/tmp/sb/`）严控 Conda 前缀与 Shebang 长度远低于 `128` 字节，按历史年代精准锁定底层 C/Fortran 编译器版本（如旧版 `gcc`/`gfortran`/`Cython`）并及时淘汰不可复现的极端依赖腐烂年代；**正式公开发布前必须把所有验证通过的环境封装为标准化 Docker（或兼容 Singularity/Apptainer 的 OCI）镜像**，杜绝用户端再碰非 root 权限与宿主机编译器差异，实现真正的“可运行（runnable）”产品化交付。
> 2. **Critical QA 防污染流水线**：
>    - **硬约束（信号隔离）**：`test_patch` 设为只读不可修改，校验 SHA256 与原始 GitHub PR 完全一致；禁止跳过或过滤用例（自动检测测试解析日志中的 `SKIPPED / ERROR / UNDEFINED` 计数，凡 `Pre-PR` 阶段因依赖报错产生 `UNDEFINED` 的用例直接剔除出 `F2P` 集合）。
>    - **强制双态核验**：同一镜像内先跑 `base_commit + test_patch`（要求所有 `F2P` 以真实断言失败退出且所有 `P2P` 通过），再打上隐藏的 `gold_patch` 重跑（要求所有 `F2P` 与 `P2P` 100% 通过），缺一不可。
>    - **集中看板 + 外层元 Agent 审计 + 人工抽检**：把 150 个子 Agent 的安装命令与改动汇聚至统一 Dashboard；派外层只读 Agent 盘问“哪些环境修改了源码/注入了自定义 stub/放宽了依赖版本上限”；最终人工盲抽 15%–20% 样本逐行核验日志与原始 Issue 语义是否一致。
> 3. **低分基线定量诊断与 Harness 演进**：
>    - **跃升核算**：RAG `2.5%` → Oracle `20.0%`（**`8.0×` 倍率提升**，`+17.5 pp`，拆出至少 `14`–`16` 题受限于全仓库跨文件定位）；开源微调后 Oracle `20.0%` → `35.0%`（再增 **`+15.0 pp`**，相对 RAG 达 **`14.0×`**）。这组三连跳完整排除了“评测管线故障”与“任务全噪声不可学”两大质疑，证明 `2.5%` 是高质量爬坡起点。
>    - **Harness 演进**：早期面对非原生终端模型，需在命令观测中显式回传 `exit_code`、文件定位辅助与常见编译报错提示（搀扶释放原始智能）；当 2026 新一代原生命令行模型能够自主调用 `pytest`/`make`/`git` 并从零探索环境时，应遵循 Carlos 的极简原则，逐步剥离僵化防错正则与提示词补丁，演进为轻量 Bash + 简洁文件编辑器的极简 Harness，并通过逐条阅读失败轨迹（Alex 的“置身模型处境”法）决定仅保留真正高杠杆的定制工具。
> 4. **后饱和时代的两步升级**：
>    - **第一步（对齐清洗，借鉴 `SWE-bench Verified`）**：联合领域科学家（如计算物理/生物信息学者）对现有题库做人工对齐审校，剔除欠规范 Issue 与脆弱测试，形成高信噪比的 `SciRepo-Bench Verified` 切分，确保高分反映真实科研工程能力而非刷题假象。
>    - **第二步（按 2026 视野提升时间尺度与外推任务，借鉴 Alex 与 Carlos）**：不再局限于数小时可解的单点 Bug 修复，而是利用模型已强的终端/代码能力作为工具性底座，把任务尺度拉长至**多天/多周级的完整科研复现或新算法模块端到端实现**（且按 Carlos 解耦原则，将“长程数值精度与代码验证”与“主观论文写作/图表审美”拆分评测，保留清晰的外部验证信号）。

> [!note] 延伸项目自测（PulseFeed D01 边界回归）
> 若按汉字数计发帖上限且禁止空串，测试可设计 280 个汉字（`FAIL_TO_PASS` 修复目标）、281 个汉字与空串（`PASS_TO_PASS` 边界拒绝回归）三组用例，并额外检查数据库持久化状态以防失败响应意外落库。

### 延伸思考与拓展阅读

- **给实践者的两条延伸思考（延伸总结）**：
  1. 当“写评测脚手架的工程成本”因编码智能体下降一个数量级后，研究团队的核心竞争壁垒已经从“会不会写脚本”全面转移到了**品味与对齐判断力**——你能提出多有穿透力的开放大问题？你是否愿意亲手看 50 条失败轨迹而不是只盯总分？
  2. 如果某项能力已经能用单次静态测试在 1–3 天内高分刷穿，或许正是停下来重读 Carlos 2023 年文档、重新写下你自己的下一代“What becomes feasible with X?”的时刻。
- **拓展阅读**：
  - [SWE-bench 官方开源仓库](https://github.com/SWE-bench/SWE-bench)
  - [Jimenez et al., SWE-bench: Can Language Models Resolve Real-World GitHub Issues? (ICLR 2024 Oral)](https://arxiv.org/abs/2310.06770)
  - [Yang et al., SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering (NeurIPS 2024)](https://arxiv.org/abs/2405.15793)
  - [OpenAI: Introducing SWE-bench Verified (2024)](https://openai.com/index/introducing-swe-bench-verified/)
  - [Yang et al., SWE-smith: Scaling Data for Software Engineering Agents (2025)](https://arxiv.org/abs/2504.21798)
