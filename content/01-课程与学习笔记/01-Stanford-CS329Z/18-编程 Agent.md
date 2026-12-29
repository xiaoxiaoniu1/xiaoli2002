# Stanford CS329Z 第 18 讲：编程智能体如何工作——SWE-agent、Claude Code 与评测共生演化

- **原视频标题**：`p18 Lecture 15 编程智能体如何工作：SWE-agent与Claude Code`（课件主题：`Coding Agents: How SWE-agent and Claude Code Work`）
- **主讲人**：John Yang（Stanford University，SWE-bench / SWE-agent 核心作者）｜**课堂日期**：2026-11-30
- **原视频来源**：[https://www.bilibili.com/video/BV19oWg67EKK/?p=18](https://www.bilibili.com/video/BV19oWg67EKK/?p=18)（`BV19oWg67EKK`，分 P：`p=18`）｜[Stanford 公开视频](https://youtu.be/kx6314HoVPI)｜[官方讲义 PDF](https://web.stanford.edu/class/cs329z/slides/lecture18.pdf)
- **视频时长**：`01:22:30`（`4950.64` 秒）
- **字幕与核验来源**：原视频英文原声（本地 Whisper 大模型全量转录，并对全部课堂 Q&A、无麦低音量追问及专有名词完成原始音轨人工精听还原与逐帧高清课件校对）
- **课程与跨课导航**：[课程目录](../课程目录.md) · [双课目录](../../课程目录.md) · 关联前序 [P10 Terminal-Bench 客座课](../10-Terminal-Bench%20客座课/note.md) · [P16 SWE-bench 客座课](../16-SWE-bench%20客座课/note.md) · [P17 Agent 安全与防护](../17-Agent%20安全与防护/note.md) · 后续 [P19 主动式 Agent](../19-主动式%20Agent/note.md) · CMU 对读 [L07 计算机操作](../../CMU%2011-768/L07-计算机操作/note.md) · [L15 编排与监控](../../CMU%2011-768/L15-编排与监控/note.md) · [[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测#工具与工作流|飞书 · 工具与工作流]]
- **生成日期**：2026-12-27
- **相对配图目录**：`figures/`

![Stanford CS329Z 第 18 讲原视频封面](figures/cover.png)
*原视频封面：Stanford CS329Z（AI 智能体工程，Fall 2026）第 18 讲，主讲 John Yang（本系列合集共用封面）。*

---

## 导读：本讲要解决什么问题，以及需要哪些先修基础

旧金山 101 号高速公路沿线如今挂满了各种编程智能体的广告牌——Claude Code、Codex、Devin、Cursor、Factory、OpenHands 层出不穷。很多学习者日常已经用过这些产品，却依然面临两个更深层的工程与科研困惑：**第一，剥掉花哨的界面和插件后，一个“编程智能体（Coding Agent）”在最小核心上到底是什么？第二，为什么 2024 年我们不得不写十几万行复杂工具脚手架（如 SWE-agent）去“扶着”模型改代码，而短短一年后却回归到 100 行纯 Bash 脚本（`mini-SWE-agent`）甚至让模型运行时自己造工具（`live-SWE-agent`）？**

本讲是 John Yang 在 CS329Z 的收官课，核心任务是把整门课此前分散讲授的 **智能体（Agents）、数据（Data）与评测（Evaluation）** 编织成一条因果连贯的七十年演进主线：从 1950 年代编译器与程序合成，到执行驱动评测（HumanEval → InterCode → SWE-bench），再到脚手架创新与“模型吞噬脚手架（consuming the harness）”的共生飞轮，最终落脚到前沿评测的新范式——**代码不再只是为了“修软件”，而是通往任意数字产物的通用动作空间**。

- **本讲直接使用的数理与机器学习先修**：无偏估计量与超几何分布（`pass@k`）、Jensen 不等式与凹函数偏差分析、假设检验与标准误（双样本 $z$ 检验与置信区间）、强化学习环境建模（状态/动作/观测/结果奖励与过程奖励）、蒙特卡洛树搜索（MCTS）及语言模型自回归/掩码预训练目标。
- **本讲将在首次出现处现场补齐的系统、编译、软件工程与工具基础**：命令行终端（CLI）/ Bash / 标准输出（`stdout`）与退出码 `$?`、编译器与 x86-64 汇编、抽象语法树（AST）与上下文无关文法（CFG）、单元测试与 `try-except` 异常捕获、Docker 容器与 `Dockerfile`、GitHub Issue / Pull Request（PR）与 `git diff` 补丁、稀疏检索 BM25、Unix 文本流命令（`cat`/`sed`/`wc`/`head`/`tail`/`rm -rf`）、Python Linter、Language Server 调用图、无头浏览器与网络安全 PoC/0-day 概念。

*补充示意图（全讲演进总览）：本讲以“定义 → 七十年历史 → 评测演进（上）→ 脚手架与回归极简 → 评测演进（下）”揭示评测与智能体系统的共生飞轮。*

```mermaid
flowchart TB
    D["第一章：编程智能体形式化定义（ReAct + 终端环境 + Bash 动作空间）"] --> H["第二章：自动编程七十年（编译器 -> 演绎/归纳合成 -> 早期神经代码模型与 CodeBLEU）"]
    H --> E1["第三章：评测演进上篇（观察一执行验证 HumanEval -> 观察二交互循环 InterCode -> 观察三真实代码库 SWE-bench）"]
    E1 --> S1["第四章：脚手架诞生（SWE-agent ACI、Linter/搜索/窗口消融与轨迹分析）"]
    S1 --> S2["第五章：分化与极简回归（Workflow vs Agent、Test-Time Compute、模型吞噬脚手架 -> mini/live-SWE-agent）"]
    S2 --> E2["第六章：评测演进下篇（Terminal-Bench 4.0、AI 科研 RSI、从零写整仓、网安对抗与主动清扫）"]
    E2 -. "共生飞轮：更难评测驱动更强模型与新脚手架" .-> S1
```

---

## 1. 什么是编程智能体：从产业广告牌到 ReAct 终端形式化定义

### 1.1 全讲路线图与产业爆发背景

课程开场，John Yang 给出了 80 分钟的五段式路线图，并提炼出全讲的一句话主旨（`tl;dr`）：**先在研究语境下形式化定义什么是“编程智能体”，再沿着评测与智能体设计相互塑造的共生演进脉络，解释现代基于语言模型的编程系统是如何一步步长成今天模样的**。他特别提醒学习者：不要只把 HumanEval、SWE-bench、Terminal-Bench 或 `mini-SWE-agent` 当作孤立名词背诵，而要看懂**每一代工作解决了上一代留下的什么缺陷，以及为什么从复杂脚手架收束回极简设计是一场“有意为之（very intentional）”的工程演化**。

![全讲五段式路线图与核心研究主旨](figures/l18_01_roadmap.png)
[00:02:24–00:03:48](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=144)｜读图要点：五大部分依次覆盖形式化定义（5 min）、自动编程简史（10 min）、评测演进上篇（30 min）、智能体演进（30 min）与评测演进下篇（5 min），底部 `tl;dr` 锚定“评测与智能体协同演化”全讲主线。

从产业现状看，编程智能体产品正以惊人速度涌现——课件列出 10 个代表系统（`OpenHands`、`Claude Code`、`Codex`、`Cursor`、`Devin`、`Factory`、`Muse Code`、`Antigravity`、`GitHub Copilot`、`xAI Grok Code`），并展示了旧金山湾区 101 号公路沿线鳞次栉比的真实广告牌。面对琳琅满目的商业工具，学术与工程研究必须先剥离包装，给出一个最小可行（stripped-down MVP）的严格定义。

![硅谷 101 号公路编程智能体广告牌与十大主流产品列表](figures/l18_02_billboards.png)
[00:03:48–00:04:23](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=228)｜读图要点：10 款主流编程智能体产品与硅谷广告牌拼贴，引出核心研究发问——“剥开商业产品外壳，编程智能体的本质抽象是什么？”

### 1.2 从 ReAct 抽象循环到终端实例化定义

为了建立最小形式化定义，课件先回到通用智能体的基础范式——**ReAct（Yao et al., 2023）**。在经典 ReAct 轨迹示例中，面对多跳问题 *"Aside from the Apple Remote, what other device can control the program Apple Remote was originally designed to interact with?"*，语言模型交替执行推理（`Thought`）、动作（`Act`，如 `Search[Apple Remote]` → `Search[Front Row]` 未命中 → 修正查询 `Search[Front Row (software)]` → `Finish[keyboard function keys]`）与环境观测（`Obs`）。

将其进一步抽离，正如 **CoALA（Sumers et al., 2023）** 概念图所示：**ReAct 本身并不规定具体的环境、动作或观测长什么样，它只定义了 `Language Agent` 经由 `Actions` 作用于 `Environment`、再接收 `Observations` 的闭环骨架**。

![ReAct 原论文 Apple Remote 四步推理与行动轨迹](figures/l18_03_react_trace.png)
[00:04:23–00:04:41](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=263)｜读图要点：ReAct 通过 `Thought → Act → Obs` 交替循环实现试错纠偏（第 2 步搜索 `Front Row` 未命中歧义页后，第 3 步自主改搜 `Front Row (software)` 并得出正确结论）。

![CoALA 语言智能体与环境交互抽象闭环](figures/l18_04_react_coala_loop.png)
[00:04:41–00:04:58](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=281)｜读图要点：抽象层面上的 ReAct 仅刻画 `Language Agent ↔ Environment` 的动作与观测闭环，具体形态由环境与动作空间的实例化决定（底注：`CoALA [Sumers et al., 2023]`）。

> [!note]
> **先修补齐（终端 Terminal / CLI、Bash、标准输出 `stdout` 与退出码 `$?`）**：
> 在软件工程中，**终端（Terminal，或命令行界面 CLI）**是直接用纯文本命令操控操作系统的窗口；**Bash** 是 Linux/macOS 中最常用的命令行解释器语言（例如用 `ls` 列出目录、用 `cat` 读取文件、用 `./program` 运行程序）。
> 每执行一条 Bash 命令，操作系统会返回两类关键反馈：① **标准输出（`stdout`）与标准错误（`stderr`）**——程序打印到屏幕上的文本结果或报错信息；② **退出状态码（Exit Code / Return Code，在 Bash 中用特殊变量 `$?` 读取）**——按 Unix 惯例，`0` 代表命令执行成功，非 `0`（如 `1`、`2`）代表出错或参数无效。

有了这层基础，本讲的**编程智能体形式化定义**就水到渠成：

> [!important]
> **编程智能体的形式化定义（Coding Agent）**：
> 编程智能体是 **ReAct 范式在终端上的具体实例化**——其中**环境（Environment）是一个终端及其背后的文件系统**，**动作空间（Action Space）是 Bash 代码（或封装在终端之上的代理-计算机接口命令）**，**观测（Observation）是命令的标准输出以及文件系统的状态变更**。

课件同时以 **SWE-agent（Yang et al., 2024）** 的 Figure 1 展示了这一定义的经典实现：`LM Agent` 通过**智能体-计算机接口（Agent-Computer Interface, ACI）**发出对语言模型友好的命令（导航仓库、搜索文件、查看文件、编辑行）操作右侧 `Computer`（终端 + 文件系统），并接收整理后的环境反馈。

![编程智能体形式化定义与 SWE-agent ACI 架构图](figures/l18_05_sweagent_aci.png)
[00:04:58–00:05:39](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=298)｜读图要点：上方加粗给出“终端环境 + Bash 动作空间”的 ReAct 实例化定义；下方展示 `LM Agent ↔ ACI ↔ Computer (Terminal + Filesystem)` 闭环（底注：`[Yang et al., 2024]`）。

### 1.3 任务边界：从修复软件仓库到任意可执行终端任务

> [!note]
> **先修补齐（GitHub Issue、Pull Request、代码补丁与单元测试）**：
> 在开源软件开发中，**GitHub Issue** 是用户或维护者提交的缺陷报告/需求工单；**Pull Request（PR，代码合并请求）**是开发者针对该 Issue 提交的一组源码改动，通常记录为一份**补丁（Patch）**（例如 `+20 -12` 表示新增 20 行、删除 12 行代码）。**单元测试（Unit Tests）**是一组用预设输入-输出断言自动检验函数或模块行为的脚本——在缺陷修复验收中，合法补丁必须让“修改前失败（`Pre PR: ✗`）”的新增目标测试在修改后转绿（`Post PR: ✓`），同时保持原有的回归测试继续全部通过。

与“脚手架定义”互为表里的是**任务（Tasks）维度**：我们在任何**可在终端中执行并验证**的任务上评估编程智能体。最经典的早期任务是以 **SWE-bench（Jimenez et al., 2023）** 为代表的真实仓库缺陷修复——给定 GitHub Issue 描述与完整代码库快照（如 `scikit-learn` 的 `GBDT warm start` 数据泄露问题），让模型生成补丁（如 `+20 -12` 行修改），并通过修改前失败（`Pre PR: ✗`）、修改后全通过（`Post PR: ✓`）的真实单元测试验收。但随着实践展开，人们迅速意识到终端环境天然能承载远超“修 Bug”的任务——包括从零编写完整软件项目（`vibecoding`）、科学计算、运维与 AI 科研实验。

![SWE-bench Figure 1：从真实仓库 Issue 到生成补丁与单元测试验收](figures/l18_06_swebench.png)
[00:05:39–00:06:34](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=339)｜读图要点：SWE-bench 将开源仓库的 `Issue + Codebase` 转化为可自动评测的终端任务，输出补丁须让原本失败的 3 条问题测试转绿且保持原有 2 条回归测试不退化（底注：`[Jimenez et al., 2023]`）。

### 1.4 真实 CLI 循环实景拆解：ProgramBench 三步交互轨迹

为了让“ReAct + 终端 + Bash”不再停留在抽象方框里，课件播放了一段 **ProgramBench（Yang, 2026）** 的真实三步交互轨迹动画（讲者口述类比为从零复刻 `FFmpeg` 的行为；屏幕实测目标可执行程序是 `zip-password-finder`）。我们逐帧追踪这三步中**状态如何改变、动作如何驱动下一次观测**：

1. **Step `#1`（`00:00:00`，API 成本 \$0.02）——探测工作区布局**：
   - 思考：`"I'll start by exploring the workspace."`
   - 动作：`$ ls -la`（列出当前目录全部文件，含以 `.` 开头的隐藏文件及权限、字节大小元数据）。
   - 观测状态变化：工作区未改动，但 Agent 获得了关键地图——目录内包含 `.git`（Git 版本控制用来保存全部历史提交的隐藏目录）、`LICENSE`（`10,170 B`）、`README.md`（`2,053 B`）、`assets/` 目录以及一个约 `1.79 MB` 的预编译目标程序 `executable`（`1,789,520 B`）。
2. **Step `#2`（`00:00:02`，成本 \$0.01）——批处理读取文档与许可证**：
   - 动作：`$ cat README.md; ls -la assets; head -30 LICENSE`（用分号 `;` 在单轮串联三条只读命令：`cat` 打印全文、`ls -la` 查资源目录、`head -30` 仅截读前 30 行许可证以免上下文爆炸）。
   - 观测：成功读出 `# zip-password-finder` 的功能规范（支持 ZipCrypto/AES 加密压缩包、字典与暴力破解、多线程并发，共 `93` 行输出）。
3. **Step `#3`（`00:00:04`，成本 \$0.02）——主动探测黑盒程序接口与退出码**：
   - 动作：`$ ./executable --help; echo "RC=$?"; echo ---; ./executable -V; echo "RC=$?"; echo ---; ./executable; echo "RC=$?"`
   - 动作拆解：连续以三种调用方式（帮助参数 `--help`、版本参数 `-V`、无参数空调用）试探二进制程序，每次紧跟 `echo "RC=$?"` 打印其退出码、用 `echo ---` 打印分隔线方便自己解析观测。
   - 观测：一次性拿齐了全部命令行参数规范（`-i/--inputFile`、`-w/--workers`、`-p/--passwordDictionary`、`-c/--charset [default: lud]`、`--charsetFile`、`--minPasswordLen [default: 1]`，共 `28` 行）以及每种调用模式对应的精确返回码行为！

![ProgramBench CLI 交互轨迹第 1 步：ls -la 探索工作区](figures/l18_07_programbench_cli_step1.png)
[00:06:34–00:06:51](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=394)｜读图要点：Step `#1`（花费 \$0.02）执行 `ls -la` 查明目录内存在 `README.md`、`LICENSE`、`assets/` 与 `1.79 MB` 目标二进制 `executable`（底注：`ProgramBench [Yang 2026]`）。

![ProgramBench CLI 交互轨迹第 2 步：串联命令读取文档与目录](figures/l18_08_programbench_cli_step2.png)
[00:06:51–00:07:05](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=411)｜读图要点：Step `#2`（花费 \$0.01）用 `;` 单轮串联三条命令读取 `zip-password-finder` 功能文档并控制 `head -30` 限制输出长度。

![ProgramBench CLI 交互轨迹第 3 步：试运行可执行程序并探测返回码](figures/l18_09_programbench_cli_step3.png)
[00:07:05–00:07:25](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=425)｜读图要点：Step `#3`（花费 \$0.02）主动以 `--help`、`-V` 与无参方式试探黑盒程序并用 `echo "RC=$?"` 捕获退出码，展示终端多轮主动实验的核心威力。

---

### 自测 1

对照本节 ProgramBench 的 3 步 CLI 交互循环（前 3 步累计花费 \$0.05）：
1. 在 Step `#3` 中，Agent 执行了 `./executable --help; echo "RC=$?"`，而不是直接单独运行 `./executable --help`。请解释如果去掉 `echo "RC=$?"`（且终端脚手架不自动附带退出码），在行为等价复刻任务中会遗漏哪一类关键规格信息？
2. 在 Step `#2` 中，Agent 执行 `head -30 LICENSE` 而不是 `cat LICENSE`（已知 `LICENSE` 大小约 `10 KB`），同时把三条只读命令用 `;` 合并在同一轮里。从智能体交互成本与上下文管理两方面，解释这两种做法各自解决了什么工程痛点？
3. 对比两种方案：旧式非交互模型只能阅读 `README.md` 一次性盲写代码，而交互式 Coding Agent 允许在终端中主动试运行目标程序。请列举**两类仅靠读 `README.md` 无法确定、但通过终端交互探测可精确测出**的软件行为细节。

### 参考解答 1

1. **退出码（Exit Code）规格的必要性**：
   - 在 Unix/Linux CLI 工具中，程序的“行为”不仅包含打印到 `stdout`/`stderr` 的文字，还包含返回给操作系统的整数退出码 `$?`（例如 `--help` 通常返回 `0`，而缺少必填参数的空调用 `./executable` 通常返回非零错误码如 `1` 或 `2`）。上游自动化脚本依赖退出码判断命令是否成功；若不显式打印 `$?`，复刻出的程序即便文字一模一样，在退出码不一致时也会导致行为等价测试失败。
2. **`head -30` 与分号 `;` 串联的工程动机**：
   - **`head -30 LICENSE`**：`10 KB` 法律许可文本会白白吞掉数千个上下文 Token 且对复刻程序逻辑几乎无用，截断读取既省钱又防止冲淡上下文注意力；
   - **`;` 单轮串联多条只读命令**：每多一次 LLM 往返都需要重新发送不断膨胀的整段历史对话（重复计费且增加延迟），把彼此独立的探查命令打包在单轮执行能成倍压缩轮数与总 Token 成本。
3. **仅靠文档无法确定、必须交互实测的两类行为**：
   - ① **未在文档写明的边界与错误处理行为**：例如无参数调用、非法参数组合、输入文件不存在时究竟输出到 `stdout` 还是 `stderr`、具体报错措辞与精确退出码；
   - ② **默认参数格式与输出排版细节**：例如版本标志 `-V` 的精确版本号字符串格式、输出换行/空格/表格对齐方式，以及针对特定加密样本文件（`assets/` 中的测试 zip）的实际破解输出格式。

### 本章小结

- **核心定义**：编程智能体可严格抽象为“以终端与文件系统为环境、以 Bash/CLI 命令为动作空间、以标准输出与状态变化为观测”的 ReAct 闭环。
- **方法边界**：这一抽象天然支持通过主动试运行与探测消解文档歧义，但其前提是任务能够在沙箱终端中被可靠执行并观测状态反馈。

---

## 2. 机器写代码七十年：从编译器与程序合成到早期神经代码模型

“让机器自动写代码”绝不是大语言模型发明后才冒出来的新概念——它的历史几乎和现代编程语言一样长（注：讲者在 [00:08:14](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=494) 即兴口算称 `"from 1960s to now, I guess past 80 years"`，按时间轴核正：自 1960 年代至今约 `65` 年，自 1950 年代首代编译器算起约 `70–75` 年）。纵观七十年全景，自动编程经历了两大根本跃迁：
- **抽象层级不断上移（纵轴四层规约）**：从告诉机器“怎么做”（**Code**：`FORTRAN`）→ 形式化证明“要什么”（**Formal spec**：`Green`, `Manna & Waldinger`, `KIDS`, `Sketch`）→ 用输入输出样例展示“要什么”（**Examples & tests**：`Summers`, `Genetic Programming`, `GenProg`, `FlashFill`, `DeepCoder`, `RobustFill`）→ 直接用自然语言说出“要什么”（**Natural language**：`Hearthstone`, `Spider`, `CoNaLa`, `APPS`, `HumanEval 2021`）。
- **求解引擎的范式更替（以 `2012` 年 Hindle 等人 *"Code is natural"* 虚线为分水岭）**：从左侧的**符号合成（Symbolic Synthesis）**——在明确定义的离散程序空间中做形式推导或启发式搜索——跨越到右侧的**神经代码生成（Neural Code Generation）**——训练稠密神经网络直接从自然语言或上下文生成程序。

![1960 至 2021 年自动编程四层规约抽象与符号到神经演进时间轴](figures/l18_10_history_timeline.png)
[00:07:25–00:09:02](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=445)｜读图要点：纵轴展示规约从“写步骤（Code）”升维到“说意图（Natural language）”，2012 年垂直虚线 `"Code is natural"` 划分符号时代与神经时代，右上角红点 `HumanEval (2021)` 标志现代执行评测起点。

### 2.1 [1950s] 编译器：最早的“自动编程”机器

> [!note]
> **先修补齐（编译器 Compiler、指令集架构 ISA 与汇编语言 Assembly）**：
> 计算机 CPU 底层只能听懂极其琐碎的硬件指令（例如把内存某个地址的字节搬进寄存器 `rbp`/`rsp`、调用底层输入输出函数），这种贴近硬件指令集架构（ISA）的助记符文本就是**汇编语言（Assembly）**。1950 年代诞生的**编译器（Compiler，如 FORTRAN）**允许人类改用贴近数学公式的高级语言写 20 行代码，由编译器自动翻译成上百行机器/汇编指令——这在当时就被直呼为 **"Automatic Programming"（自动编程）**。

从汇编到 Fortran，再到 C、Java、Python，每一代编程语言本质上都是在向上堆叠一层更贴近人类心智的抽象；但直到此时，人类依然必须严丝合缝地写出每一步计算过程（the *how*），距离自然语言仍然非常遥远。

![1950 年代编译器自动编程：24 行 Fortran 自动编译为 x86-64 汇编](figures/l18_11_compilers_1950s.png)
[00:09:02–00:10:14](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=542)｜读图要点：左栏人类编写的 24 行高级 Fortran 加法程序 `simple_calc` 被编译器翻译为右栏晦涩冗长的 x86-64 汇编代码，体现编程语言逐层抽象的起点。

### 2.2 [1960s–1980s] 程序合成双路线：演绎（Deductive）vs. 归纳（Inductive）

1960 年代起，编程语言（PL）社区首次提出**程序合成（Program Synthesis）**：人类不再手写实现步骤，而是只给出**问题规约（Specification）**，让机器自动推导出满足规约的程序（例如自动合成列表反转程序 `def f(xs): return xs[::-1]`）。按规约形式的不同，演化出两大经典流派：

| 流派 | 规约形式（以反转列表为例） | 求解机制与代表作 | 核心权衡（Trade-off） |
| --- | --- | --- | --- |
| **演绎合成（Deductive）** | 严格数学逻辑公式：`len(out) = len(in) = n`, $\forall i < n: \text{out}[i] = \text{in}[n-1-i]$（类比 **Lean** 定理证明或凸优化约束） | 定理证明与保正确性变换（`Green '69`、`Manna & Waldinger '80`、`KIDS '90`） | **构造即正确（Correct by construction）**，杜绝反例；但形式化规约极难编写，往往比写代码本身还难 |
| **归纳合成（Inductive）** | 若干输入输出示例：`[1,2,3] → [3,2,1]`, `[7,4] → [4,7]`（类比编程题测试样例） | 在程序空间中搜索满足所有示例的程序（`Summers '77`、`FlashFill '11`、`DeepCoder '17`） | 人类极易提供示例；但**极易对有限示例过拟合（overfit）**，在未测输入上崩溃 |

![1960 年代程序合成双流派对比：演绎合成 vs 归纳合成](figures/l18_12_program_synthesis_1960s.png)
[00:10:14–00:11:46](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=614)｜读图要点：同一目标 `def f(xs): return xs[::-1]` 下的两条符号合成路线——上方演绎合成追求“可证明正确”，下方归纳合成追求“规约易给出”但伴随过拟合风险。

#### 2.2.1 归纳合成代表：THESYS 示例搜索与 GenProg 遗传编程 AST 交叉

归纳合成的核心是**把候选程序组织成可遍历或可演化的搜索空间**：
- **THESYS（Phillip D. Summers, 1977）**：在早期函数式编程语言 **LISP** 上将输入输出示例转为计算轨迹格/树结构，通过三步变换（推导单样本计算 → 归纳控制流谓词 → 抽象递推关系）从示例构造递归程序。
- **GenProg 与遗传编程（Weimer, Nguyen, Le Goues & Forrest, ICSE 2009）**：针对真实遗留程序，无需形式规约，只需提供“已通过的正测试”和“暴露 Bug 的负测试”，就能把程序表示为一棵**抽象语法树（Abstract Syntax Tree, AST——编译器将源代码按语法结构解析成的树状图，其中内部节点是 `+`、`*` 等运算符，叶节点是变量 `x` 或常量 `1`）**，按“打分 → 保留最优个体 → 交叉交换子树与变异 → 迭代”演化出修复补丁！

课件用一幅仅闪现 3 秒却极其精妙的 AST 交叉示意图拆解了遗传编程：目标示例为 `1→2, 2→5, 3→10`（真实函数 $x^2+1$）。
- `Parent 1`：`x·x + x`，输出 `2✓, 6✗, 12✗`（命中 `1/3`）；
- `Parent 2`：`x + 1`，输出 `2✓, 3✗, 4✗`（命中 `1/3`）；
- **交叉操作（Crossover）**：把 `Parent 1` 右叶节点 `x` 与 `Parent 2` 右叶节点 `1` 互换 → 立刻诞生 `Child`：`x·x + 1`，输出 `2✓, 5✓, 10✓`（**`3/3` 全中**）！

![Summers 1977 LISP 示例程序合成 THESYS 与搜索空间树图](figures/l18_13_inductive_summers_1977.png)
[00:11:46–00:12:12](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=706)｜读图要点：早期归纳合成（THESYS）通过系统化搜索与递推抽象，从有限 LISP 输入输出示例推导一般程序。

![Weimer et al. 2009 GenProg：基于遗传编程的自动程序补丁修复](figures/l18_14_inductive_genprog_weimer.png)
[00:12:12–00:12:45](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=732)｜读图要点：GenProg 无需形式规约，仅依靠正/负测试集驱动遗传编程演化自动定位并修补遗留代码缺陷。

![遗传编程 AST 子树交叉示例：两棵 1/3 正确父树杂交出 3/3 正确子树](figures/l18_15_inductive_gp_tree.png)
[00:12:45–00:12:48](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=765)｜读图要点：3 秒高密度核心示意图——`x·x+x` 与 `x+1` 交换右侧高亮叶节点即合成出全部命中 `1→2, 2→5, 3→10` 的 `x·x+1`。

#### 2.2.2 演绎合成代表：Manna & Waldinger（1980）与高安全关键边界

与归纳合成形成鲜明对照的是 **Manna & Waldinger（TOPLAS 1980, *A Deductive Approach to Program Synthesis*）**：他们将程序合成彻底转化为**数学定理证明**，在统一框架中综合运用变换规则、合一（unification）与数学归纳法推导递归程序（注：课件英文摘要句 `"The program then derived..."` 轻微漏掉系动词 `is`）。

John Yang 特别强调：演绎合成并未过时。在**把卫星送上月球、航天飞控或关键密码学协议**这类绝对承受不起漏测的高安全场景里，靠有限输入输出示例去“凑”程序是不可接受的——唯有形式验证与演绎合成能保证**可证明正确（provably correct）**，确保整个输入空间内不存在任何反例。

![Manna & Waldinger 1980 演绎程序合成：定理证明与构造即正确](figures/l18_16_deductive_manna_waldinger.png)
[00:12:48–00:13:43](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=768)｜读图要点：演绎合成通过形式逻辑证明与保真重写推导程序，在高安全关键系统中仍具有归纳/概率方法不可替代的地位。

### 2.3 [2010s] 范式转折：“软件的自然性”与早期神经代码双路线

真正推倒“符号”与“统计语言模型”之间高墙的，是 **Hindle, Barr, Su, Devanbu & Gabel（ICSE 2012）** 的里程碑论文 ***On the Naturalness of Software***。正当深度学习在计算机视觉起飞而尚未席卷 NLP 时，作者们用简单的 $n$-gram 统计语言模型实证了一个惊人发现：**经过五十年的高级语言演进（如 Python/JavaScript 去除繁冗样板代码并高度重视可读性），真实软件代码不仅像自然语言一样具有强局部规律，甚至比人类自然语言更具重复性与可预测性**，并据此构建出超越 Eclipse 内置引擎的 Java 代码补全器。

这一洞见催生了一个直指今天的终极设想：**既然代码本身如此“自然”，我们能否直接用自然语言作为程序规约，让神经网络替代“把自然语言需求翻译成可执行代码”的最后一道鸿沟？**

![Hindle et al. 2012 软件的自然性假说：用统计语言模型打通代码与自然语言](figures/l18_17_naturalness_hindle_2012.png)
[00:13:43–00:15:04](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=823)｜读图要点：论文证明代码比自然语言更具统计可预测性，成为连接传统编程语言理论（PL）与现代神经代码语言模型的关键转折点。

随后，研究者突破了传统依赖**上下文无关文法（Context-Free Grammar, CFG**——用递归产生式规则严格界定一门编程语言合法语法的形式系统；注：讲者在 [00:15:21](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=921) 口头简称为 `"context grammar"`）和手工 AST 变异规则的局限，开启了早期神经代码探索的两条并行路线：
1. **神经引导程序合成（Program Synthesis）—— DeepCoder（Balog et al., ICLR 2017）**：神经网络不直接写完代码，而是根据输入输出示例预测目标程序可能包含的算子属性，用来引导传统枚举搜索与 **SMT 求解器（可满足性模理论求解器，自动判定复杂逻辑与算术约束是否存在解的符号引擎）**，将搜索加速了一个数量级；
2. **神经程序归纳（Program Induction）—— Neural Programmer-Interpreters（NPI, Reed & de Freitas, ICLR 2016）**：不再输出显式源码，而是让神经网络自身通过循环核心与持久键值程序记忆直接“像解释器一样执行”，单个 NPI 网络即可组合完成加法、排序、3D 模型规范化等全部 `21` 个子程序。

![早期神经代码双路线：DeepCoder 神经引导合成 vs NPI 神经程序归纳](figures/l18_18_neural_deepcoder_npi.png)
[00:15:04–00:16:18](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=904)｜读图要点：左为 DeepCoder（用神经网络预测属性加速符号搜索），右为 NPI（用神经网络直接模拟程序执行轨迹），代表深度学习切入编程领域的两种早期原型。

### 2.4 [2018–2020] 早期神经代码模型与静态相似度指标 CodeBLEU

随着 Transformer（2017）及 ELMo、BERT（2018）席卷 NLP（注：讲者口述将 ELMo/BERT 泛称为 2017–2018 年），研究者迅速把表示学习、序列到序列翻译与预训练语言模型全面迁移到了代码领域：

1. **代码嵌入表示 — `code2vec`（Uri Alon et al., 2018）**：把 Word2Vec 思想迁移到代码的 AST 路径上，将整段函数压缩为稠密向量以预测函数名并支持语义检索。在课件 Fig. 1 中，面对一段反转 `String[]` 数组的匿名 Java 函数 `f`，`code2vec` 以 **`77.34%`** 的最高概率精准预测出 `reverseArray`（其次 `reverse` `18.18%`、`subArray` `1.45%`、`copyArray` `0.74%`）；Table 1 显示其向量空间能把 `size` 映射到 `getSize / length / getCount`，把 `toJson` 映射到 `serialize / toJsonString`。
2. **端到端序列翻译 — `NL2Bash`（Xi Victoria Lin et al., 2018）**：直接把自然语言描述翻译成单条 Bash 命令（例如“查找含 `'TODO'` 的 `.java` 文件”或“列出目录下最大的 5 个文件”）。John Yang 借此讲述了斯坦福教授 **Ludwig Schmidt** 最初构想 Terminal-Bench 时的趣事，并点出 NL2Bash 所处 **seq2seq（序列到序列）时代的本质局限**：模型**无法在真实终端里运行试错**，只能单轮输出一条命令，评测时也只能靠与参考命令做**模糊文本匹配（fuzzy text matching）**打分——而同一任务往往有三种以上写法迥异但完全等价的 Bash **管道（用竖线 `|` 将前一条命令的 `stdout` 直接送给后一条命令作输入的串联方式）**（见下图 Table 1）。
3. **双模态代码编码器与中间填充目标（CodeBERT & FIM）**：
   - **`CodeBERT`（Feng et al., 2020）**：将函数文档注释（NL）与代码体（PL，如图中 `_parse_memory(s)`）联合映射至共享语义空间，并采用 ELECTRA 式替换词元检测（RTD：由 `NL Generator` 与 `Code Generator` 采样替换 `[MASK]`，再由 `NL-Code Discriminator` 逐词判别真伪），大幅提升跨模态代码检索；
   - **Fill-in-the-Middle（FIM，中间填充，Daniel Fried @ Meta / InCoder）**：传统因果语言模型（Causal LM）只能从左到右根据前文预测下一个 Token；而在真实编程修改场景中，开发者是在已有代码中间填空——**FIM 同时利用空缺处之前（prefix）与之后（suffix）的双侧上下文预测中间缺失片段**，而代码场景完美验证了 FIM 目标的威力。

![code2vec 嵌入表示：Java 数组反转方法名预测（77.34%）与语义近邻表](figures/l18_19_code2vec_alon_2018.png)
[00:16:18–00:17:12](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=978)｜读图要点：code2vec 从代码结构学习连续语义向量，不仅能高置信预测方法名，也能在嵌入空间中聚类等价 API 命名（底注：`code2vec (Alon et al. 2018)`）。

![NL2Bash Table 1：同一自然语言任务对应多种语法迥异但语义等价的 Bash 命令](figures/l18_20_nl2bash_lin_2018.png)
[00:17:12–00:18:31](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=1032)｜读图要点：表中每条自然语言任务都有 3 种写法大相径庭的合法 Bash 解答，直观暴露了 seq2seq 时代“单轮生成 + 文本匹配评分”的先天短板（底注：`NL2Bash (Lin et al. 2018)`）。

![CodeBERT：NL-PL 代码注释对与 ELECTRA 式替换词元检测预训练架构](figures/l18_21_codebert_feng_2020.png)
[00:18:31–00:19:57](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=1111)｜读图要点：CodeBERT 利用函数 **docstring（写在函数体开头、说明功能与输入输出样例的文档注释字符串）** 与函数体配对做跨模态表示学习，与随后的解码器 Fill-in-the-Middle（FIM）共同构成 2020 年代初代码预训练基石（底注：`CodeBERT (Feng et al. 2020)`）。

4. **静态代码相似度评测的巅峰 — `CodeBLEU`（Ren et al., 2020）**：在全面转向执行评测之前，2020 年的社区试图把机器翻译指标 BLEU 改造成更懂代码结构的加权四元组合：

$$\text{CodeBLEU} = \alpha \cdot \text{N-Gram Match (BLEU)} + \beta \cdot \text{Weighted N-Gram Match} + \gamma \cdot \text{Syntactic AST Match} + \delta \cdot \text{Semantic Data-flow Match}$$

- $\text{N-Gram Match (BLEU)}$：原始表层词元 $n$-gram 重合度；
- $\text{Weighted N-Gram Match}$：给语法关键词（如 `return`、类型名 `int`/`short` 权 `1.0`）高于普通变量名（如 `d` 权 `0.5`）的加权匹配；
- $\text{Syntactic AST Match}$：对比候选代码与参考代码的抽象语法树子树结构重合度；
- $\text{Semantic Data-flow Match}$：抽取出变量依赖数据流图（如第 `16`、`24` 号词元位置的变量 `d` 均源自第 `7` 号词元处的形参定义）计算语义匹配；
- $\alpha, \beta, \gamma, \delta \ge 0$（$\alpha+\beta+\gamma+\delta=1$）：四项加权系数。

![CodeBLEU 四维加权相似度机制图与公式（Ren et al., 2020）](figures/l18_22_codebleu_diagram.png)
[00:19:57–00:20:48](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=1197)｜读图要点：CodeBLEU 在原始 BLEU 上叠加关键字加权、AST 语法树匹配与变量数据流匹配，代表了“不运行代码、靠静态相似度打分”这一范式的最高尝试。

---

### 自测 2

1. **遗传编程 AST 交叉与归纳合成过拟合**：
   假设目标函数为 $f(x) = x^2 + 2$，仅提供 3 组输入输出示例：`1 → 3`，`2 → 6`，`3 → 11`。
   - (a) 现有两棵父代 AST：`Parent 1` 表示 $x \cdot x + x$，`Parent 2` 表示 $x + 2$。请分别计算两棵父代在 3 组示例上的命中率，并指出交换哪一对叶节点可以一步交叉生成命中 `3/3` 的正确子代；
   - (b) 请构造一个**严格不同于 $x^2+2$ 的多项式 $g(x)$**，使其在 `{1, 2, 3}` 上同样 $100\%$ 满足全部 3 组示例，但在未见输入 $x = 4$ 上给出错误答案（计算 $f(4)$ 与 $g(4)$），以此说明为何航天飞控类任务不能仅依赖归纳合成？
2. **为何 FIM 对真实代码编辑不可或缺**：
   假设开发者正在修改一个 Python 函数中间的一行代码，上下文如下：前文（prefix）为 `def norm_sq(v): total = 0`，空缺处需要补全循环累加，后文（suffix）为 `return total / len(v)`。请从条件概率分布的角度，对比传统从左到右的因果语言模型（Causal LM）与 Fill-in-the-Middle（FIM）在生成空缺处时所依赖的条件信息差异，说明为什么 FIM 能避免变量名或返回语义脱节？

### 参考解答 2

1. **AST 交叉与归纳过拟合构造**：
   - **(a) 父代命中率与叶节点交叉**：
     - `Parent 1`（$x\cdot x + x$）：$x=1 \mapsto 2$（✗），$x=2 \mapsto 6$（✓），$x=3 \mapsto 12$（✗）→ 命中 **`1/3`**；
     - `Parent 2`（$x + 2$）：$x=1 \mapsto 3$（✓），$x=2 \mapsto 4$（✗），$x=3 \mapsto 5$（✗）→ 命中 **`1/3`**；
     - 将 `Parent 1` 加号右侧叶节点 `x` 与 `Parent 2` 加号右侧叶节点 `2` 互换，得 `Child`：$x\cdot x + 2$，在 `{1, 2, 3}` 上输出 `3, 6, 11`（命中 **`3/3`**）。
   - **(b) 归纳合成过拟合反例**：取插值扰动多项式
     $$g(x) = x^2 + 2 + (x - 1)(x - 2)(x - 3)$$
     在 $x \in \{1, 2, 3\}$ 时附加项恒为 $0$，故 $g(1)=3, g(2)=6, g(3)=11$（与真实函数完全不可区分，命中 `3/3`）；但到未见输入 $x=4$ 时，真实值 $f(4) = 18$，而 $g(4) = 18 + (3)(2)(1) = \mathbf{24} \ne 18$！这从数学上严格证明：有限输入输出示例无法唯一确定无限域上的函数，因此零容错场景必须依赖基于形式规约的演绎合成与定理证明。
2. **Causal LM vs. FIM 的条件分布对比**：
   - 传统 **Causal LM** 建模的是单向条件概率 $P(\text{middle} \mid \text{prefix})$，生成中间代码时**完全看不到后文 `return total / len(v)`**——它可能把累加变量改名成 `s`，也可能自己顺手再写一遍 `return`，甚至误以为要返回总和而非均值；
   - **FIM** 通过将三段重排为 `<PRE> prefix <SUF> suffix <MID> middle`（或等价双侧掩码结构），直接建模双侧条件概率 $P(\text{middle} \mid \text{prefix}, \text{suffix})$。由于同时条件于后文中的变量名 `total` 与除以 `len(v)` 的结构，模型能精准约束中间循环只累加平方和到 `total` 中且不重复 `return`。

### 本章小结

- **七十年脉络**：自动编程沿着“低级代码（编译器）→ 形式规约（演绎合成）→ 输入输出示例（归纳合成/遗传编程）→ 自然语言（神经代码模型）”逐级拉近人与机器的表达鸿沟，2012 年“软件的自然性”是关键拐点。
- **遗留问题**：截至 2020 年，即便 CodeBLEU 在静态相似度上加入了 AST 与数据流匹配，只要不真正执行代码，评测依然与程序的真实功能正确性脱节——这直接催生了下一章的三次评测范式革命。

---

## 3. 评测演进（上）：从文本相似度到交互式终端与真实代码库（SWE-bench）

进入本讲最核心的杠杆（`"the bigger knob"`）——**评测方式的演进**。2020 年底，社区已经拥有了 `Code2Vec`/`CodeBERT`（表示与检索）以及 `CodeXGLUE`/`CodeT5`/`PLBART`（自然语言到代码生成，注：课件原拼作 `CodeXGlue`/`PLBart`），但仍普遍依赖 `CodeBLEU` 这类表层文本相似度来打分。紧接着，**三个环环相扣的观察（Observation 1 → 2 → 3）** 彻底改写了游戏规则：
- **观察一（改“评分方式”）**：代码相似度并不重要 → **基于单元测试的执行评测（HumanEval & `pass@k`）**；
- **观察二（改“交互设定”）**：编程本质是交互式试错 → **终端多轮执行反馈循环（InterCode & Docker 沙箱）**；
- **观察三（改“题目本身”）**：单文件面试题脱离现实 → **可扩展的真实 GitHub 代码库缺陷修复（SWE-bench）**。

![Evaluation Pt. 1 总览：从表层语义相似度迈向真实仓库执行评测的演进路线](figures/l18_23_eval_pt1_overview.png)
[00:21:23–00:22:08](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=1283)｜读图要点：2020 年代初的神经代码模型与静态相似度评测现状，以及底部黑框预告的快速范式跃迁主线。

### 3.1 观察一：代码相似度并不重要 → HumanEval 与 `pass@k`

#### 3.1.1 `factorial(n)` 反例与“像人写代码 vs. 解对题”的 RL 张力

为什么静态文本相似度（BLEU / CodeBLEU）在代码领域行不通？看课件中极简却致命的阶乘函数 `factorial(n)` 三栏对比（参考解为迭代实现 `for i in range(2, n + 1): result *= i`）：
- **Candidate A（递归实现）**：`if n <= 1: return 1; return n * factorial(n - 1)` —— 与参考解长得完全不一样，`BLEU vs. reference` 仅有惨淡的 **`23`**，但一跑测试 `factorial(5) -> 120` → **`✓ PASS`**！
- **Candidate B（差一错误 off-by-one）**：仅把 `range(2, n + 1)` 少写了两个字符变成 `range(2, n)` —— 字面几乎与参考解一模一样，`BLEU vs. reference` 高达 **`86`**，但一跑测试 `factorial(5) -> 24`（期望 `120`）→ **`✗ FAIL`**！

![factorial 反例：递归解 BLEU 23 通过测试 vs 差一错解 BLEU 86 彻底失败](figures/l18_24_factorial_bleu_vs_exec.png)
[00:22:57–00:23:36](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=1377)｜读图要点：表面长得像不等于功能对，长得不像也不等于功能错——静态相似度指标既不具代表性也无法安全用于模型爬坡优化（注：讲者口述时顺口称 `CodeBLEU`，图底实测标签为 `BLEU vs. reference`；另讲者前段 [00:22:30](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=1350) 举例 `"missing a semicolon in Python"` 属跨语言口误，Python 语句不强制分号，对应的是冒号 `:` 或缩进敏感性）。

在讲述这一转向时，John Yang 分享了一个极其精彩的现代工程插曲（`00:23:36–00:25:23`）：一年前许多用户抱怨 **Claude Code** 写代码时总爱滥用 **`try-except` 语句**（Python 的异常捕获块——本意是处理可预期的偶发错误，但滥用空泛的 `try-except` 会把本应暴露出来的真实 Bug 静默吞掉）。这背后的假说是：强化学习后训练过于强调“不要抛出报错”，模型为了讨好奖励函数，竟通过狂塞 `try-except` 来**掩盖错误而非修复错误**！这再次警示我们：“仅靠单一结果信号优化”与“像优秀人类工程师那样写代码”之间存在着长期的钟摆张力。

#### 3.1.2 HumanEval（Codex, 2021）与无偏估计量 `pass@k`

2021 年，OpenAI（包括多位后来创立 Anthropic 的核心作者）在发布代码模型 **Codex**（基于 GPT-3；注意当时 Codex 是模型名，如今演变为 OpenAI 的编程脚手架名）的里程碑论文 *Evaluating Large Language Models Trained on Code* 中，正式推出了 **HumanEval**：
- **核心设计**：放弃一切文本相似度指标，构造 **`164` 道原创 Python 编程题**，每道题给出函数签名与文档字符串规范（**docstring**，即用三引号 `"""..."""` 写在函数体开头的功能说明与输入输出样例，如 `def solution(lst)` 求偶数下标上的所有奇数元素之和），完全通过**自动运行单元测试（Unit Tests，即用一组预设输入-输出断言自动校验函数行为的小型测试脚本）**判定对错。

![HumanEval 与 Codex 原论文标题页及作者团队](figures/l18_25_humaneval_paper_title.png)
[00:25:23–00:25:38](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=1523)｜读图要点：2021 年 Codex / HumanEval 论文正式确立“基于执行的单元测试评测”范式，保留全部作者团队名单。

![HumanEval 论文摘要：164 道原创 Python 编程题与自动单元测试验证](figures/l18_26_humaneval_abstract.png)
[00:25:38–00:26:01](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=1538)｜读图要点：黄色高亮明确 HumanEval 以 docstring 生成独立 Python 函数并完全依靠单元测试自动验证功能正确性。

![HumanEval 典型题目示例：solution(lst) docstring 规范与单行参考解](figures/l18_27_humaneval_example.png)
[00:26:01–00:26:25](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=1561)｜读图要点：HumanEval 题目难度类似初/中级编程面试题，输入为函数签名与 docstring，输出为函数体实现。

紧接着，HumanEval 论文还解决了一个影响至今的统计测量问题：**与确定性的符号方法不同，神经语言模型采样具有固有随机性，只测一次方差太大**。如果我们想度量“独立采样 $k$ 次至少有一次通过全部单元测试的概率（$\text{pass@}k$）”，论文提出对每道题先采样 $n \ge k$ 份候选解（论文取 $n = 200, k \le 100$；注：讲者口述 [00:27:18](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=1638) 略记成 `100 solutions`，以同页论文原文 $n=200$ 为准），数出其中通过测试的份数 $c \le n$，使用如下**无偏估计量（Unbiased Estimator）**：

$$\widehat{\text{pass@}k} := \underset{\text{Problems}}{\mathbb{E}}\left[1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}\right]$$

- $n \in \mathbb{Z}_+$：对单道题独立生成的候选解总样本数（$n \ge k$）；
- $c \in \{0, 1, \dots, n\}$：在这 $n$ 份样本中通过全部单元测试的正确解个数；
- $k \in \{1, \dots, n\}$：目标评估的采样预算次数；
- $\binom{n-c}{k} / \binom{n}{k}$：从 $n$ 份样本中无放回随机抽取 $k$ 份、**全部抽中错误解**的超几何概率（当 $n - c < k$ 时约定组合数为 $0$，即必然至少抽中 1 份正确解）。

> [!important]
> **补充推导（为什么插件估计 $1 - (1 - \hat{p})^k$ 必然系统性低估 $\text{pass@}k$？）**：
> 设该题真实单次通过概率为 $p$，则 $c \sim \text{Binomial}(n, p)$，经验频率 $\hat{p} = c / n$ 满足 $\mathbb{E}[\hat{p}] = p$。
> 1. **超几何估计量严格无偏**：利用条件对称性，从 $n$ 个 i.i.d. 伯努利样本中无放回任取 $k$ 个全失败的概率，其无条件期望恰好等于 $(1-p)^k$，故 $\mathbb{E}[1 - \binom{n-c}{k}/\binom{n}{k}] = 1 - (1-p)^k = \text{pass@}k$；
> 2. **插件估计存在严格负偏差**：函数 $g(x) = 1 - (1-x)^k$ 在 $k \ge 2$ 时二阶导数 $g''(x) = -k(k-1)(1-x)^{k-2} < 0$，是**严格凹函数**。由 **Jensen 不等式**，当 $p \in (0, 1)$ 时：
>    $$\mathbb{E}\!\left[1 - (1 - \hat{p})^k\right] < 1 - \left(1 - \mathbb{E}[\hat{p}]\right)^k = 1 - (1 - p)^k$$
>    例如当 $n=10, p=0.2, k=3$ 时，真实 $\text{pass@}3 = 48.80\%$，无偏估计期望精确为 $48.80\%$，而插件估计的期望仅为 $45.06\%$（系统性低估 `3.74` 个百分点！）。此外，直接算大组合数会数值溢出，工程上改用逐项乘积 $\prod_{i=0}^{k-1}\left(1 - \frac{c}{n-i}\right)$ 稳定求值。

课件右侧 Table 1 记录了 2021 年的真实基线格局：从 `Codex-12M` 扩展到 `Codex-12B`（千倍参数缩放），`pass@1` 从 `2.00%` 升至 `28.81%`（`14.40×`），`pass@100` 从 `8.58%` 飙升至 **`72.31%`**（`8.43×`，补充统计）——而短短五年后，当年在简单面试题上仅三成的模型已进化到能端到端开发复杂代码库！

| Model | `pass@1` | `pass@10` | `pass@100` |
| --- | ---: | ---: | ---: |
| GPT-Neo 125M / 1.3B / 2.7B | `0.75%` / `4.79%` / `6.41%` | `1.88%` / `7.47%` / `11.27%` | `2.97%` / `16.30%` / `21.37%` |
| GPT-J 6B / TabNine | `11.62%` / `2.58%` | `15.74%` / `4.35%` | `27.74%` / `7.59%` |
| Codex-12M / 25M / 42M / 85M | `2.00%` / `3.21%` / `5.06%` / `8.22%` | `3.62%` / `7.1%` / `8.8%` / `12.81%` | `8.58%` / `12.89%` / `15.55%` / `22.4%` |
| Codex-300M / 679M / 2.5B / **12B** | `13.17%` / `16.22%` / `21.36%` / **`28.81%`** | `20.37%` / `25.7%` / `35.42%` / **`46.81%`** | `36.27%` / `40.95%` / `59.5%` / **`72.31%`** |

![pass@k 无偏估计公式 Eq.(1) 与 HumanEval Table 1 十三款模型结果](figures/l18_28_passk_formula_table1.png)
[00:26:25–00:28:01](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=1585)｜读图要点：左侧定义超几何无偏估计量 `pass@k` 并警示插件估计有偏及组合数溢出；右侧 Table 1 揭示 `Codex-12B` 单次仅 `28.81%`，但 100 次采样可跃升至 `72.31%`——这一巨大方差正是日后 Test-Time Compute 与 RL 爆发的火种。

### 3.2 观察二：编程本质上是交互式的 → InterCode 与 Docker 沙箱

尽管 HumanEval、**APPS（Hendrycks et al., 2021，10,000 道不同难度题）** 与 MBPP 改用单元测试打分，但它们依然把编程硬塞进**单轮 seq2seq 范式**：题目进、模型盲写一整段代码、跑完测试即结束，**零交互、零调试机会**。而真实人类程序员写代码永远是 **写代码 → 运行 → 看到报错或段错误（`segfault`，即程序非法访问受保护内存被操作系统强行终止的崩溃）→ 修正** 的循环！

![观察二核心命题：编程是写-执行-修正的多轮反馈循环](figures/l18_29_obs2_interactive_loop.png)
[00:28:01–00:28:38](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=1681)｜读图要点：观察二将评测重心从单轮生成推向带执行反馈的多轮交互闭环。

![APPS Figure 1（H-Index）：单轮函数补全基准的代表形态](figures/l18_30_apps_function_completion.png)
[00:28:38–00:29:11](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=1718)｜读图要点：HumanEval、APPS 与 MBPP 均局限于单轮函数补全（注：APPS 原图描述中含印刷笔误 `each least`，应为 `at least`）。

#### 3.2.1 InterCode：把交互式编程建模为标准 RL 环境 + Docker 沙箱

2023 年，John Yang、Akshara Prabhakar、Karthik Narasimhan 与 Shunyu Yao 提出 **InterCode**（*Standardizing and Benchmarking Interactive Coding with Execution Feedback*），率先将 MBPP、HumanEval、**NL2Bash** 与 **BIRD-SQL**（自然语言转关系数据库查询语言 SQL）接入终端与 ReAct 循环，将其形式化为标准的**强化学习环境（RL Environment）：代码即动作（actions），执行反馈即观测（observations）**。

![InterCode 论文标题与普林斯顿作者团队](figures/l18_31_intercode_paper_title.png)
[00:29:11–00:29:37](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=1751)｜读图要点：InterCode 首次把 ReAct 范式落地到终端代码执行环境（注：课件导语拼作 `LM's`，复数规范应为 `LMs`）。

![InterCode 摘要：代码即动作、执行反馈即观测的标准 RL 环境](figures/l18_32_intercode_abstract.png)
[00:29:37–00:30:12](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=1777)｜读图要点：高亮句点出静态单轮代码翻译的“误差传播与环境脱节”痛点，提出交互式 RL 环境抽象。

> [!note]
> **先修补齐（`Dockerfile` 与 Docker 沙箱容器如何支撑安全可复现的代码评测？）**：
> 如果直接把 AI 生成的任意 Bash 或 SQL 命令跑在研究者自己的笔记本上，模型一条误删命令就可能毁掉宿主机，且每台电脑环境依赖不同无法复现。**Docker 容器**把操作系统文件树、数据库（如 MySQL）与所有软件依赖打包进一个彼此隔离的轻量虚拟环境；而 **`Dockerfile`** 是一份声明式“建房图纸”，规定了从基础镜像装什么依赖、拷什么数据。评测框架只需读入 `Dockerfile + Dataset + Reward Func.`，就能一键拉起干净的 `Intercode Env.`，通过标准 Gym 接口 `step(action) → (reward, observation, done, info)` 与 `forward(query, observation) → action` 安全运行上千轮测试！

下面两张前后对照图（原课件整页物理替换）直观呈现了从 **Single Turn（单轮一锤子买卖）** 到 **ReAct + Docker 沙箱多轮闭环（最多 $n$ 轮迭代）** 的架构跃迁——正是这一积木奠定了后来 SWE-bench、Terminal-Bench 与 **Harbor（现代容器化智能体评测调度框架）** 等基础设施的共同底座。

![InterCode 前态对照：传统 Single Turn 单轮 SQL 动作直接评测](figures/l18_33_intercode_single_turn.png)
[00:30:12–00:30:17](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=1812)｜读图要点：单轮前态在发出首条 `<action>` 后即立刻评测终止，模型没有任何查表试错或根据报错修正 SQL 的机会。

![InterCode 后态架构：ReAct 多轮循环与 Dockerfile 驱动的标准化 RL 执行环境](figures/l18_34_intercode_react_docker_env.png)
[00:30:17–00:30:53](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=1817)｜读图要点：左栏 ReAct 循环允许最多 $n$ 轮 `Thought/Action ↔ Observation(stdout)` 迭代；右栏 `Dockerfile + Dataset + Reward Func.` 初始化隔离 `Intercode Env.`，建立现代编程评测容器化标准。

#### 课堂 Q&A 实录（音频降噪直听还原）：多轮交互智能体的奖励设计（Process vs. Outcome Rewards 与 `τ-bench`）

刚讲完 InterCode 的奖励函数模块，台下学生就抛出了一个直击 RL 工程痛点的连续两轮追问（原 Whisper 字幕将 `customer support agent` 误识为 `customer reporting` 且完全漏录了第二轮追问，经带通降噪与动态增益精听完整还原）：

> [!quote]
> **课堂问答实录（`00:30:52–00:34:08`，经原始音轨增强精听还原）**
> - **学生 Q1（`00:30:52`）**：多轮交互对话场景（比如客服智能体或编程智能体）的奖励函数到底怎么设计？
>   **John Yang**：核心分为两大流派——**结果奖励（Outcome Rewards）**（不限制过程怎么走，只看最终产出是否正确）与**过程奖励（Process Rewards）**（要求“以正确的方式做到”，对中间轨迹步骤打分）。迄今在编程领域，**结果奖励远更主流**；因为一旦对过程奖励施加高强度 RL 优化压力，极易触发怪异的奖励劫持（Reward Hacking）——例如若按“代码文档行数”给过程分，模型在足够强的 RL 压力下会直接狂写一大段废话来刷分！
> - **学生 Q2 追问（`00:32:46`，原声还原）**：具体到替一家公司做客服的多轮客服智能体（customer support agent），奖励又该怎么写？
>   **John Yang**：经典代表是 **`τ-bench`（tau-bench）**——它同样采用**结果奖励**，做法是将客服业务落到**底层数据库状态单元测试**上！例如用户来电要求取消某笔订单，评测脚本不去管 Agent 聊了 5 轮还是 10 轮、语气够不够温柔，而是直接查询订单数据库，断言该 `order_id` 的最终状态字段是否已被正确改为 `canceled`。主流基准通常刻意避免在过程上过于教条（too prescriptive），以免扼杀有效的新策略。

#### 3.2.2 InterCode 实验结果：单轮 vs. 多轮与早期 Test-Time Compute 曲线

Table 3 在 4 个互不相交的文件系统（File System 1–4）上对比了 7 款模型在 **InterCode-Bash**（脱胎自 NL2Bash）中 `Single Turn` 与多轮 `Try Again (n=10)` 的表现：**全部 7 款模型的总成功率（`All` 列）均严格上升**——例如 `gpt-4` 从 `34.0%` 跃升至 **`48.5%`**（`+14.5 pp`, `1.43×`；FS4 上从 `40.7%` 升至 `59.2%`），`text-davinci-003` 从 `24.6%` 升至 `38.7%`（`+14.1 pp`, `1.57×`），`gpt-3.5-turbo` 从 `34.5%` 升至 `46.5%`（`+12.0 pp`, `1.35×`）。

> [!warning]
> **主讲人的诚实自我审稿（Reviewer 2 视角）与历史反思**：
> 1. **二元提示的轻微信息泄露**：John Yang 坦诚指出，表中 `Try Again (n=10)` 的多轮环境会在提交未通过时告知模型“未通过、请继续改”（虽不告知错因），按苛刻审稿人标准看存在轻微信息泄露（information leakage），但迭代带来的增益规律依然扎实。
> 2. **早期聊天模型并不适应终端**：即便给足 10 轮，绝对分数依然偏低（最高不到五成），因为 2023 年的模型全都是按“人类对话聊天”训练出来的。正如 Carlos Jimenez 在 SWE-bench 客座课提到的，早期团队甚至要把冷冰冰的终端输出“揉捏包装成聊天语气”喂给模型——直到这类基准暴露短板，各大实验室才开始专门做交互式工具使用训练。

![InterCode-Bash Table 3：7 款模型跨 4 个文件系统的单轮 vs 多轮成功率对比](figures/l18_35_intercode_bash_table3.png)
[00:34:18–00:36:31](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=2058)｜读图要点：全部 7 款模型在多轮交互下的 `All` 总成功率均严格超越单轮（注：课件导语用词 `unilaterally` 惯常宜作 `uniformly`，且 `text-bison`/`chat-bison` 在 FS4 子集持平 `22.2`）。

再把横轴展开为交互轮数 `1..10`，课件呈现了一张极具历史先见性的双折线图——它实质上是最早的 **Test-Time Compute（测试时计算扩展）** 曲线之一：
- **InterCode-Bash（左图）**：`gpt-4` 第 1→2 轮即从 `~34%` 跳至 `~45%`，第 10 轮逼近 `~48%`；而四个较弱模型（`vicuna`, `starchat`, `text-bison`, `chat-bison`）在 2–4 轮后便彻底躺平。
- **InterCode-SQL（右图）**：分化更为震撼——`gpt-4` 从第 1 轮仅 **`~8%`** 一路攀升至第 10 轮 **`~74%`** 且仍未见饱和；其余五个弱模型则全线死锁在 `~6%–16%`。

John Yang 点破了这条曲线与后来 **DPO / GRPO 及推理 RL 浪潮**的底层联系：**既然同一个模型多给几轮或 rollout 100 次有时能做对、有时做不对，这种正确轨迹与错误轨迹之间的性能落差，恰恰就是 RL 算法能够把权重分布持续推向正确解的原始信号源**！

![InterCode-Bash 与 InterCode-SQL 随交互轮次（1-10 轮）扩展曲线](figures/l18_36_intercode_turns_scaling.png)
[00:36:31–00:37:50](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=2191)｜读图要点：右图 InterCode-SQL 上 `gpt-4` 随轮数从 ~8% 飙升至 ~74%，而弱模型几乎躺平——早期直观呈现测试时计算扩展规律。

### 3.3 观察三：单文件面试题脱离现实 → SWE-bench 真实代码库

解决了“评分方式（观察一）”和“交互设定（观察二）”，第三个瓶颈浮出水面：**题目本身不真实！** John Yang 幽默调侃 LeetCode #3（最长无重复字符子串）：HumanEval 最多只映射了软件工程的“面试环节”——你背熟归并排序（merge sort）、和面试官聊出好感拿到 Offer 后，只祈祷这辈子别再手写第二遍归并排序。

真实软件工程长什么样？看看 **`scikit-learn/scikit-learn`** 的模块依赖聚类图（包含 `.py`、`.pyx`、`.c`、`.cpp`、`.h`、`.rst` 等海量跨文件依赖）：庞大的 API、错综复杂的调用关系、超长上下文、必须先定位哪里出错再遵守既有架构风格修改，而且不同解法会有截然不同的系统副作用。

![LeetCode 第 3 题界面：传统函数补全基准仅映射软件工程的面试环节](figures/l18_37_leetcode_interview_gap.png)
[00:38:33–00:38:53](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=2313)｜读图要点：LeetCode 算法题与真实大型软件仓维护相距甚远，驱动评测向完整代码库迁移。

![scikit-learn 代码库模块依赖图与真实软件工程五大挑战](figures/l18_38_sklearn_codebase_challenges.png)
[00:39:38–00:40:56](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=2378)｜读图要点：真实软件仓面临超长上下文、跨文件依赖理解、缺陷定位与代码风格一致性等全新维度挑战。

此外，讲者强调了一个今天常被遗忘的关键动机——**可扩展性（Scalability）**：如果像 Terminal-Bench 那样靠 15 个工程师每天纯手工精编一题，要攒够像 MMLU、SuperGLUE 那样上千道题的规模，学术界根本负担不起；而开源平台 **GitHub** 上天然沉淀着成千上万对由真实开发者提交的问题单（**Issue**）与合并修复代码变更（**Pull Request, PR**，以 `git diff` 逐行增删补丁记录改动），是绝佳的天然可扩展试验床！

![开源软件协作流程示意：版本演进中的 Issue 提交与 PR 修复合并](figures/l18_39_oss_issue_pr_workflow.png)
[00:40:56–00:40:58](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=2456)｜读图要点：开源项目从 `V 1.1` 到 `V 1.2` 的真实协作链（注：原课件作图时将 Astropy `#14363` 的 Issue/PR 标题与一份 `sphinx/ext/napoleon/docstring.py` diff 截图混拼作概念示意，且原 Issue 正文自带 `case use` 拼写瑕疵，阅读时以流程概念为主）。

![SWE-bench Figure 1 复现：将开源 Issue-PR 对自动转化为可执行评测实例](figures/l18_40_swebench_fig1_pipeline.png)
[00:40:59–00:41:00](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=2459)｜读图要点：1.5 秒快闪回顾 SWE-bench 自动化任务转换管线与 `[Jimenez et al., 2023]` 引注。

#### 3.3.1 真实任务剖析（`sympy__sympy-17022`）与全新子问题：代码定位

以真实实例 **`sympy__sympy-17022`**（Issue `#17006`，`Base Commit: b6fbc76`——即缺陷存在时的历史 Git 代码提交快照唯一哈希）为例：
- **Bug 根因（代码级追踪）**：用户用符号数学库 SymPy 的 `lambdify(A, A + Identity(n))` 把含单位矩阵 `Identity(n)` 的表达式编译成 NumPy 函数，传入 `np.array([[1, 2], [3, 4]])` 后竟然返回复数矩阵 `array([[1.+1.j, 2.+1.j], [3.+1.j, 4.+1.j]])`（正确结果应是加单位阵得 `[[2, 2], [3, 5]]`）！通过 `inspect.getsource(f)` 查源码发现，SymPy 代码打印器把单位阵印成了字母 `I`，而在 Python 运行全局作用域里 `f.__globals__['I']` 恰巧是虚数单位 **`1j`**！
- **标准修复（`Gold Patch`）与测试（`Test Patch`）**：只需在 `sympy/printing/pycode.py` 第 611–616 行新增 `_print_Identity(self, expr)` 方法——当矩阵维度为具体整数（如 `Identity(3)`）时翻译成 `numpy.eye(3)`，而当维度仍为符号变量（如原 Issue 中的符号 `n`）时则显式抛出 `NotImplementedError` 以防静默误算为 `1j`；同时在 `test_pycode.py` 中加上 `assert p.doprint(Identity(3)) == "numpy.eye(3)"` 即可。

补丁本身只有短短 6 行，但为什么早期模型几乎全军覆没？John Yang 指出一个函数补全时代根本不存在的新子问题——**故障定位（Code Localization）**：面对成百上千个文件的庞大代码库，**早期模型把高达 `90%` 的交互轮次耗费在漫无目的地四处翻找上，根本找不到 `sympy/printing/pycode.py` 这个文件**！

![SWE-bench 实例剖析 sympy__sympy-17022：问题描述、测试补丁与 6 行标准修复补丁](figures/l18_41_swebench_sympy_instance.png)
[00:41:00–00:42:09](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=2460)｜读图要点：尽管标准补丁仅 6 行，但模型必须先从整个 SymPy 仓库中定位到 `sympy/printing/pycode.py` 并理解全局命名冲突 `I -> 1j`。

#### 3.3.2 早期惨淡成绩与上下文长度衰减（Figure 5）

2023 年底至 2024 年初的原始非智能体基线结果（见下图左表）显示模型几乎寸步难行：`ChatGPT-3.5` 仅 **`0.17%`**、`SWE-Llama 7b/13b` **`0.70%`**、`GPT-4-turbo` **`1.31%`**、`Claude 2` **`1.97%`**，即便加入 2024 年 3 月发布的 `Claude 3 Opus` 也只有 **`3.79%`**（注：讲者口述概括为 `"September 2023"`，表格已同步更新纳入 `Claude 3 Opus`；另注意讲者在 `00:40:50` 提及 `"models were only millions of parameters"` 属回顾早期代码模型时的口头夸张，2023 年 SWE-bench 评测主力已是十亿至千亿级模型）。

更关键的诊断在右侧 **Figure 5（Claude 2 分桶对比）**：
- **按总输入长度（`# of Input Tokens`）分桶**：从 `<20k` 增长到 `>100k` 时，补丁可应用率（`Applied`）从 `~50%` 暴跌至 `~8%`，解决率（`Resolved`）在超过 `50k` 后几乎归零；
- **仅按问题描述长度（`# of Issue Tokens`）分桶**：从 `<500` 到 `>2k`，`Applied` 始终平稳维持在 `~38%–45%`，`Resolved` 保持在 `~4%–5%`。

这铁证如山地说明：**性能瓶颈并非问题描述太长，而是代码库检索塞入的庞大上下文长度（长上下文处理与精准定位）**！

![SWE-bench 初期 6 模型解决率表与 Figure 5 上下文长度衰减对比](figures/l18_42_swebench_initial_results.png)
[00:42:09–00:42:29](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=2529)｜读图要点：左表显示原始非智能体基线全线不足 4%；右图 Figure 5 证明性能衰减由总代码库输入 Token 数主导，而非 Issue 叙述长度。

至此，评测演进（上篇）完成了一次彻底的范式跃迁——正如讲者用“白板手写 vs. 给一台笔记本电脑”所作的精妙比喻：2020 年像“不准碰电脑、走上黑板一口气写出归并排序且靠字面相似度打分”；2024 年则是“给模型一台真实终端电脑，修改整个代码库并通过隐藏单元测试验收”。

![Evaluation Pt. 1 总结：2020 年静态单轮生成 vs 2024 年终端开发与隐藏单元测试](figures/l18_43_eval_pt1_summary.png)
[00:42:29–00:43:19](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=2549)｜读图要点：四年间，编程评测同步完成了从“单轮生成 + 语义相似”到“终端交互开发 + 隐藏单元测试”的三重跃迁。

---

### 自测 3

1. **`pass@k` 无偏估计与插件偏差计算**：
   在某道编程题上，我们独立采样 $n = 10$ 份代码，其中恰好有 $c = 2$ 份通过了全部单元测试。
   - (a) 请分别计算 $k = 3$ 时的**无偏估计值** $\widehat{\text{pass@}3}_{\text{unbiased}} = 1 - \binom{n-c}{k}/\binom{n}{k}$ 与**朴素插件估计值** $\widehat{\text{pass@}3}_{\text{plugin}} = 1 - (1 - c/n)^3$（精确到百分位后两位），两者相差多少个百分点？
   - (b) 如果这道题的真实单次通过率恰为 $p = 0.2$，请先求出真实 $\text{pass@}3$，并解释为何在单次观测 $c = 2$ 上，你在 (a) 中算出的朴素插件值恰好碰巧等于真实值，而无偏估计值反而偏高？请结合 Jensen 不等式辨析“单次抽样实现（realization）碰巧接近”与“统计量无偏性（期望相等）”的区别。
2. **多轮智能体奖励设计（Outcome vs. Process Rewards）**：
   某电商团队准备用强化学习训练一个多轮退货退款客服智能体。产品经理提议在奖励函数中加入一项过程奖励：“每多回复一句包含礼貌用语（如‘非常抱歉’‘感谢您的耐心’）的安慰话，额外 `+0.5` 分”。请结合本章课堂 Q&A 中的编程文档刷分教训与 `τ-bench` 设计思路，预测该过程奖励在强 RL 压力下会出现什么退化行为，并给出基于状态单元测试的结果奖励替代方案。

### 参考解答 3

1. **`pass@3` 精确计算与无偏性辨析**：
   - **(a) 精确数值计算**：
     - 组合数：$\binom{10}{3} = \frac{10\times 9\times 8}{6} = 120$，$\binom{10-2}{3} = \binom{8}{3} = \frac{8\times 7\times 6}{6} = 56$；
     - 无偏估计值：$\widehat{\text{pass@}3}_{\text{unbiased}} = 1 - \frac{56}{120} = \frac{64}{120} = \frac{8}{15} \approx \mathbf{53.33\%}$；
     - 朴素插件值（$\hat{p} = 2/10 = 0.2$）：$\widehat{\text{pass@}3}_{\text{plugin}} = 1 - (1 - 0.2)^3 = 1 - 0.512 = \mathbf{48.80\%}$；
     - 两者差值：$53.33\% - 48.80\% = \mathbf{+4.53\text{ 个百分点}}$。
   - **(b) 单次实现 vs. 期望无偏性辨析**：
     - 在单次抽样恰好抽中 $c = np = 2$ 时，插件公式 $g(\hat{p}) = g(p)$ 碰巧等于真值；但在真实随机试验中 $c \sim \text{Binomial}(10, 0.2)$ 会在 $0, 1, \dots, 10$ 上随机波动（例如 $c=0$ 概率高达 $0.8^{10} \approx 10.74\%$）。因为 $g(x) = 1-(1-x)^3$ 严格凹，向下波动的凹陷惩罚远大于向上波动的增益，跨所有 $c$ 取期望后 $\mathbb{E}[g(c/10)] = \mathbf{45.06\%} < 48.80\%$（系统负偏 **`-3.74 pp`**）；而超几何估计量在所有 $c \in \{0,\dots,10\}$ 上求期望恰好精确等于 **`48.80%`**（零偏差）。
     - **易错诊断**：常见误区是误以为“$c=2$ 时无偏估计得出 $53.33\% > 48.80\%$，说明无偏估计高估了”——这混淆了点估计的单次抽样实现与期望性质。
2. **过程奖励劫持预测与 `τ-bench` 式结果奖励方案**：
   - **退化预测**：在强 RL 优化压力下，模型会立刻学会**无限拖长对话轮次并堆砌空洞的礼貌套话**来刷 `+0.5` 分，而不去真正调用后端退货接口解决问题（甚至故意把一步能办完的退款拆成十轮寒暄）——与“按文档行数给过程分导致狂写废话”如出一辙。
   - **`τ-bench` 式结果奖励方案**：移除按措辞/轮次计数的过程加分，在隔离的模拟电商数据库中编写**最终状态单元测试**——验证满足退货政策时 `orders.status == 'refunded'`、`refund_ledger` 存在正确金额记录且库存/优惠券状态一致，不满足政策时数据库状态保持未变更（拒绝违规退款）；若确需避免超长对话，仅设置硬性最大轮次上限或极小步长截断惩罚即可。

### 本章小结

- **三次范式跃迁**：HumanEval 用单元测试和无偏 `pass@k` 取代了静态相似度（CodeBLEU）；InterCode 用 Dockerfile 沙箱和 ReAct 循环把静态补全改造成交互式 RL 环境；SWE-bench 借 GitHub Issue–PR 对实现了大规模真实代码库评测，暴露出“故障定位”与“总输入长度衰减”两大核心难点。
- **工程启示**：在多轮交互任务中，基于最终环境/数据库状态单元测试的 Outcome Rewards 远比易被刷分的 Process Rewards 稳健；但仅有好评测还不够——2023 年底最强模型在裸终端与 RAG 基线上解决率不足 `4%`，这直接引出了第 4 章的核心命题：**如何设计智能体脚手架（Scaffold / Harness）？**

---

## 4. 编程智能体脚手架的诞生：SWE-agent、ACI 设计与消融轨迹分析

### 4.1 脚手架核心命题与 RSI 的“三层反向传播”演进脉络

第 3 章末尾留下了一个悬念：到 2024 年初，评测环境已经变成了真实的终端与代码库，为什么模型在 SWE-bench 上的表现却惨不忍睹？John Yang 亮出了第 4 章的核心命题：**模型的表现高度取决于它“如何触达环境（how the model touches the environment）”，因此我们必须把中间层脚手架（Scaffold / Harness middleware）本身当作一门核心工程科学来设计。**

![Agents 核心命题：模型触达环境的方式与脚手架中间件设计](figures/l18_44_agents_scaffold_thesis.png)
[00:43:24–00:45:57](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=2604)｜读图要点：底部黑框核心命题承接 2020→2024 评测演进，正式把研究焦点转向脚手架中间件（scaffold middleware）对智能体性能的决定性杠杆。

在讲述这一命题时，讲者用 75 秒高密度口述（`00:44:35–00:45:50`）勾勒出了 **2024 → 2026 年编程智能体与递归自我改进（RSI）的三年演进主轴**：
1. **2024 年（脚手架诞生之年）**：密集探索 Harness 应长什么样、配什么工具；
2. **2025 年（自指脚手架与轨迹训练）**：以 **Darwin Gödel Machine** 和斯坦福 **Meta-Harness** 为代表，开始尝试“把脚手架指向自身（point the harness at itself）”递归优化工具与提示；同时大规模用脚手架跑出执行轨迹（traces）反哺模型微调；
3. **2026 年末（RSI 自推理层向上游逐层“反向传播”）**：如今热议的 **RSI（Recursive Self-Improvement）** 大多建立在编程智能体之上，其探索路径正是从离评测最近的一层一步步往上游推进——**先递归改 Harness → 再推进到后训练层（如 `PostTrainBench`）→ 如今已一直推进到预训练与 AI 科研本身**（如斯坦福 Tatsu Hashimoto 讲授的 *Deep Learning Alchemy* 以及 Percy Liang 与 Tatsu Hashimoto 的 **CS336** 所追问的 “AI 能否独立做 AI 科研”）。

### 4.2 从单次 RAG 基线到裸终端的崩溃

为什么 SWE-bench 最初的成绩只有 `1%–3%`？首先是因为它的初始基线**根本不是交互式智能体，而只是一个单次 RAG 流水线**：
- 给定一个 Issue，先用**稀疏检索器（如 BM25——按词频与逆文档频率精确匹配关键词的经典信息检索算法；注：课件原文将 `sparse` 拼误作 `spare`）**一次性召回最相关的若干文件，再连同 Issue 喂给模型，让模型**一次性吐出最终 `git diff` 补丁**，毫无试错迭代机会！
- 团队还用 `SWE-bench-train`（`37` 个仓库、`19,000` 对 Issue–PR）对 `CodeLlama-Python 7B/13B` 做了 **LoRA 长序列微调**（通过自研框架 **`Llamao`**，结合 Flash Attention 与多卡序列并行支持最高 `30K` Token 序列，产出 `SWE-Llama 7b / 13b`），但因为仍是单轮 RAG，全量解决率依然只有 `0.70%`！
- **关键概念区分（`00:46:39–00:47:23`）**：John Yang 明确指出，CS329Z 作业 1（HW1）里同学们虽然也建了检索索引，但模型把索引当作工具进行多轮查询与决策，那本质上**仍是 Agent**；而 SWE-bench 原始 RAG 基线没有多轮交互循环，事后看是一个极其简单的弱基线。

![SWE-bench 初始非智能体 RAG 基线与 SWE-Llama（Llamao）长序列微调管线](figures/l18_45_swebench_rag_swelama.png)
[00:45:57–00:47:23](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=2757)｜读图要点：SWE-bench 初始基线为单次稀疏检索 + 一次性生成补丁；`CodeLlama-Python` 经 `SWE-bench-train`（37 仓 / 19,000 对）与 `Llamao`（30K 上下文 LoRA）微调得到 `SWE-Llama 7b/13b`。

那么，既然 InterCode 在 Bash 上跑通了，为何不能直接把 GPT-4 接进裸 Linux 终端（输入 Bash 命令 → 原样返回 `stdout`）去刷 SWE-bench？因为面对复杂仓库时，**语言模型与人类软件开发者存在根本差异**——模型只能离散步进、对噪声输出高度敏感、无法借助图形界面（GUI），会爆发出荒诞的失效模式。

课件和音频记录了一个令人啼笑皆非的真实案例：**ChatGPT-3.5 的 `rm -rf` 空输出自我否定案（`00:47:52–00:48:49`）**。在 Unix 终端中，运行 `rm -rf <target>`（递归强制删除）成功时，惯例是**静默成功、标准输出为空字符串**。早期脚手架原样把空字符串发回给模型，按“对话聊天”训练的 ChatGPT-3.5 竟然把“空回复”理解成“用户生我的气了、故意不理我”，开始不断自我否定（gaslighting itself）：“用户肯定不满意，我得再删一遍！”——连续执行了 10 轮删除后彻底崩溃自责！

![为何不能直接把 GPT-4 接入裸终端：InterCode-Bash 示意与原始输出鸿沟](figures/l18_46_why_not_plug_gpt4_terminal.png)
[00:47:23–00:48:52](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=2843)｜读图要点：裸 Bash 终端默认缺乏清晰反馈，导致早期聊天范式训练的语言模型难以像人类那样驾驭 `bash`、`VS Code`（集成开发环境 IDE）与 `vim`（终端文本编辑器）（注：课件句 `Humans rely tools` 轻微漏词 `on`）。

![语言模型与人类软件开发者的四大差异及 VS Code 远程开发界面对照](figures/l18_47_lms_differ_from_humans.png)
[00:48:52–00:49:30](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=2932)｜读图要点：人类依赖 **IDE（集成开发环境，如 VS Code）** 的文件树、语法高亮与实时错误波浪线，而语言模型只能靠离散文本交互；因此脚手架（Harness）必须充当“第一道防线”，把环境翻译成模型易懂的格式。

### 4.3 SWE-agent 与 ACI 三大工程干预（编辑、搜索与上下文管理）

既然人类有针对人眼与鼠标设计的图形界面（GUI / IDE），那我们就应该专门为语言模型设计一套**智能体-计算机接口（Agent-Computer Interface, ACI）**——这就是 **SWE-agent（Yang et al., 2024）** 的灵魂。

![SWE-agent 核心架构：LM Agent 通过 ACI 发出 LM 友好命令并接收结构化反馈](figures/l18_48_sweagent_aci_architecture.png)
[00:49:30–00:50:23](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=2970)｜读图要点：SWE-agent 将 InterCode 的 ReAct 终端循环拓展至 SWE-bench，核心创新是在 `LM Agent` 与 `Computer` 之间插入 ACI 层（`[Yang et al., 2024]`）。

具体而言，SWE-agent 的 ACI 对三个高频卡脖子动作做了外科手术级改造：

#### 干预 1：文件编辑工具 + 自动 Python Linter 防护（案例 `sympy/sympy (24102)`）

> [!note]
> **先修补齐（`cat`、`sed -i` 流编辑器与 Python Linter）**：
> 在没有图形编辑器的裸 Linux 终端里，查看文件常用 `cat <file>`（把整个文件一股脑打印到屏幕），修改文本常用 **`sed -i`**（Stream Editor，原地按正则表达式查找替换的命令行工具，对空格、引号和反斜杠转义极其苛刻）。而 **Linter（代码静态检查器）** 是在真正运行程序前快速扫描语法与缩进错误的自动工具（例如发现缩进错位或多余括号时立即报 `E999 IndentationError` / `SyntaxError`）。

在真实任务 `sympy/sympy (24102)`（解析希腊字符 `λ` 失败）中，对照三种编辑策略的前后状态变化：
1. **裸 Bash 策略（失败）**：先运行 `$ cat parsing/mathematica.py`——共 `1,079` 行代码（图中仅显示前 4 行、省略 `1,075` 行）瞬间淹没上下文；再用 `$ sed -i "/# trigonometric, e.t.c./i \ \ \ \ \ \ \ \ 'λ': 'Symbol(\"λ\")'," mathematica.py`——因为繁琐的空格转义与 `(No Output)` 空输出，Agent 陷入不确定，被迫手写 30 行 Python 文件读写脚本仍修改失败！三大病根一目了然：① 空 `stdout` 引发困惑；② `cat` 撑爆上下文；③ 模型难以自己追踪行号与编辑前后状态。
2. **`edit` 工具但无 Linter（容易引入难以恢复的语法死循环）**：SWE-agent 先封装了行号编辑命令 `$ edit 1055:1058 [Code Snippet] end_of_edit`。但模型常常搞混 `1055:1058` 究竟是**闭区间还是开区间**，结果在 1060–1061 行多出了一个多余的右大括号 `}`。讲者回忆道，在无 Linter 保护时，曾有一条真实轨迹因为反复搞错行号边界、试图自救却越改越乱，最后竟然在代码里连续堆出了 **`17` 个连续的右大括号 `}`**！
3. **`edit` 工具 + 自动 Python Linter（成功）**：在写入磁盘生效之前，ACI 自动对“假设应用后的文件”跑一遍 Linter。一旦检出语法或缩进错误（如 `- E999 IndentationError`），**拒绝落盘（`Your changes have NOT been applied`）**，同时并排展示“修改后的预览视图”和“修改前的原始代码视图”，要求模型立刻修正边界重试——彻底掐断自毁式语法雪崩！

![案例研究 1（sympy 24102）：裸 Bash cat/sed 失败 vs 行号 edit 无/有 Linter 对比](figures/l18_49_case1_edit_linting_sympy.png)
[00:50:23–00:52:44](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=3023)｜读图要点：左红框展示 `cat` 撑爆上下文与 `sed` 空格转义失败；右中橙框展示无 Linter 时第 1060–1061 行多出 `}`；右下绿框展示带 Linter 拦截并同时提供前后代码预览的防错机制。

#### 干预 2：从裸搜索/分页搜索到“汇总式单输出搜索”（案例 `pvlib/pvlib-python (1224)`）

在 [00:52:44–00:52:49](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=3164)，讲者因时间紧张仅快速翻过了第二组案例页（此处按原画面完整还原三栏对照机制，与后文 Table 3 的 Search 消融实验一一呼应）：
- **任务**：`pvlib/pvlib-python (1224)`（禁止以空数组实例化 `PVSystem(arrays=[])`）。
- **裸 Bash 搜索（失败）**：Agent 反复执行 `$ ls` 与 `$ cd pvlib/`（切换工作目录），或运行 `grep`（文本关键词搜索命令） / `find`（按路径查找文件命令）吐出成千上万条无过滤匹配撑爆上下文。
- **Search V1（分页式 `Iterative`）**：运行 `$ search_all "PVSystem"` 后每次只吐出 `[Result 1/15 (Line 70)]` 附近代码，迫使 Agent 机械地连续输入 `$ next`、`$ prev` 耗尽大量轮次。
- **Search V2（汇总式 `Summarized`）**：运行 `$ search_dir "class PVSystem"`，ACI **一次性在一屏输出全部匹配文件及命中次数**（`Found 1 matches ... pvlib/pvsystem.py (1 matches)`），并在命中过多时直接提示 Agent 收窄关键词重试——Agent 一步 `$ open pvlib/pvsystem.py` 直奔目标！

#### 干预 3：级联失败防范与上下文窗口折叠管理

早期强模型（如 Claude 3 Opus、GPT-4 Turbo）在多轮交互中极易出现**级联失败（Cascading Failures）**。SWE-agent 的上下文堆栈设计了三项关键操作：
1. **折叠历史长观测（`Old Observations Are Collapsed`）**：仅完整保留最近若干步的观测（如最后 5 步），更早的冗长输出折叠为一行摘要，防止上下文过载；
2. **显式空输出提醒（`Notify The Model Explicitly When No Output is Produced`）**：当命令静默成功无输出时，插入明确提示（如 `(No output)`），根治 `rm -rf` 自我否定；
3. **移除早期格式错误动作（`Old Format Errors Are Removed`）**：把早先解析失败的 `Malformed Thought / Action` 从上下文中清理出去。

讲者点出了记忆管理的一则经典二难（`00:53:14–00:53:51`）：保留“犯错→恢复”历史能让模型长记性避免重蹈覆辙，但早期模型反而容易“过拟合”上下文里的纠错模板，以为正确步骤就是“先错再改”。虽说如今新一代强模型已不再犯这种低级模仿错误，但这一思路开启了后来多智能体系统复杂上下文与记忆工程的先河。

![级联失败与上下文堆栈管理：折叠旧观测、剔除格式错误与显式空输出提示](figures/l18_50_context_management.png)
[00:52:49–00:53:51](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=3169)｜读图要点：右侧自上而下还原 SWE-agent 完整提示词与上下文堆栈（`System Prompt → Demonstration → Issue → Thought/Action → Collapsed/Removed/Empty → Submit → Patch File`）。

### 4.4 SWE-agent 主结果、消融实验与“金发姑娘窗口”的内化

把这套 ACI 脚手架装到**完全相同的底座模型**上，效果立竿见影（Table 1）：

| 系统与底座模型 | SWE-bench 全量 `% Resolved`（2,294 题） | 全量均价（`$`） | SWE-bench Lite `% Resolved`（300 题） | Lite 均价（`$`） | Lite 单题解决成本（补充计算） |
| --- | ---: | ---: | ---: | ---: | ---: |
| **RAG** — GPT-4 Turbo | `1.31` | `0.13` | `2.67` | `0.13` | \$4.87 |
| **RAG** — Claude 3 Opus | `3.79` | `0.25` | `4.33` | `0.25` | \$5.77 |
| **Shell-only agent** — GPT-4 Turbo | — | — | `11.00` | `1.46` | \$13.27 |
| **Shell-only agent** — w/o Demo | — | — | `7.33` | `0.79` | \$10.78 |
| **SWE-agent** — GPT-4 Turbo | **`12.47`**（`9.52×`） | `1.59` | **`18.00`**（`6.74×`） | `1.67` | **\$9.28** |
| **SWE-agent** — Claude 3 Opus | `10.46`（`2.76×`） | `2.59` | `13.00`（`3.00×`） | `2.18` | \$16.77 |

请特别注意表中一组极富工程启发性的补充统计：**同一个 GPT-4 Turbo 模型，仅靠脚手架就让全量解决率飙升 `9.52` 倍（`1.31% → 12.47%`），Lite 解决率飙升 `6.74` 倍（`2.67% → 18.00%`）；而且对比 `Shell-only agent`（每题均价 \$1.46）与 `SWE-agent`（每题均价 \$1.67），虽然 SWE-agent 单次运行贵了 `14.4%`，但因为解决率从 `11.00%` 跃升至 `18.00%`，每真正修好一个 Bug 的边际成本反而从 \$13.27 骤降至 \$9.28（降本 `30.1%`）！**

![SWE-agent Table 1 主实验结果：同底座模型仅靠脚手架解决率跃升近 10 倍](figures/l18_51_sweagent_main_results.png)
[00:53:51–00:54:43](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=3231)｜读图要点：2024 年初 Devin 刚发布之际，SWE-agent 用严谨对照证明脚手架设计决策直接决定了同一模型的实战成败。

究竟是 ACI 里的哪些组件贡献了这巨大的增益？Table 3 在 SWE-bench Lite（300 题子集）上做了逐项消融实验（`🤠` 标示 SWE-agent 默认基准配置 **`18.0%`**；注：课件副标题 `difference` 应为 `different`）：

| 消融维度 | 配置选项 | Lite `% Resolved` | 相对默认配置变化 | 核心机制结论 |
| --- | --- | ---: | ---: | --- |
| **Editor** | `w/ linting` 🤠 / `edit` 无 linter / `No edit` | **`18.0`** / `15.0` / `10.3` | 基准 / `↓3.0` / **`↓7.7`** | 去掉编辑工具暴跌最惨（`-7.7 pp`）；Linter 独献 `+3.0 pp` |
| **Search** | `Summarized` 🤠 / `No search` / `Iterative` | **`18.0`** / `15.7` / `12.0` | 基准 / `↓2.3` / **`↓6.0`** | 笨拙的分页搜索（`12.0`）甚至比不用搜索（`15.7`）更糟！ |
| **File Viewer** | `100 lines` 🤠 / `30 lines` / `Full file` | **`18.0`** / `14.3` / `12.7` | 基准 / `↓3.7` / `↓5.3` | **“金发姑娘窗口（Goldilocks number）”**：太窄信息不足，全文件撑爆上下文 |
| **Context** | `Last 5 Obs.` 🤠 / `w/o demo.` / `Full history` | **`18.0`** / `16.3` / `15.0` | 基准 / `↓1.7` / `↓3.0` | 保留全部未折叠历史（`15.0`）反而不如折叠只留最近 5 条观测 |

![SWE-agent Table 3 消融实验：编辑器、汇总搜索、100 行文件视图与最近 5 条观测折叠](figures/l18_52_sweagent_ablations.png)
[00:54:43–00:56:43](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=3283)｜读图要点：四大维度消融量化了每项脚手架决策的净贡献，其中移除编辑工具掉幅最大（`↓7.7`），分页式搜索与全文件读取反而拖累性能。

> [!important]
> **全讲关键洞察——“脚手架设计被后训练内化为模型本能”（`00:55:29–00:56:23`）**：
> John Yang 指向一个极其巧妙的实证观察：今天你在使用 Codex 时按下 **`Ctrl+O`** 查看内部轨迹，会发现虽然现代工具不再硬塞一套复杂的 `100 lines` 专用查看器，但模型已经**自发学会了完全相同的行为**——它绝不盲目 `cat` 整个大文件，而是先运行 **`wc`**（Unix 统计文件行数命令）查明文件有多大，再用管道 **`cat <file> | head -100 | tail -50`**（`head` 取前 100 行、`tail` 截取其中后 50 行，精确切片第 51–100 行）按需读取！**当模型在脚手架轨迹上接受后训练后，曾经由人类写死在外部代码里的工程直觉，最终内化成了模型权重自身的习惯。**

#### 课堂 Q&A 实录（实验方法论：主实验置信区间 vs. 消融子集设计）

> [!quote]
> **课堂问答实录（`00:56:23–00:58:09`，经原始音轨核验）**
> - **学生提问（`00:56:24`）**：写智能体论文时，是不是应当先跑主实验再做消融实验（ablation）？当我们看到消融表里像 `No edit` 降了 `7.7` 个百分点（注：学生口述将 `10.3 ↓7.7` 的降幅 `7.7` 简称为分数）这样的结果时，怎样判断实验效果是真的而不是偶然噪声？
> - **John Yang（`00:56:50–00:58:09`）**：
>   1. **永远先跑扎实的主结果，并报告多次运行的置信区间**：智能体评测方差不小，主实验通常应重复跑 **`3–5` 次**以给出波动置信界（confidence bounds），让读者知道复现时会有多大方差；
>   2. **消融实验可在成本受限时采用固定子集 + 多次重复**：Table 3 选用 `300` 题 Lite 子集主要是受限于当时 API 预算；团队在 `300` 题子集上将消融对照同样跑了约 **`5` 次**，以证明每一项脚手架设计带来的增益真实可靠、而非单次抽样偶然所得。

### 4.5 轨迹分析与失败模式分布（Figure 7 & Figure 8）

除了看最终总分，John Yang 极力呼吁研究者深入解剖**智能体执行轨迹**（这也是规模化能力评测与安全监控的共同基础——面对数千个 JSON 文件用 `matplotlib` 就能出图，但在如今每天产生数百万条 RL rollout 的规模下，如何自动监控轨迹行为仍是重大前沿问题）：

1. **成功轨迹的结构化节奏（Figure 7，286 条全量成功轨迹）**：模型绝非无头苍蝇乱撞！在 **Turn 0（第一轮）**，动作几乎清晰地分为两大流派——要么用 `search_dir / find_file / find` 搜索定位代码，要么直接调用 **`create`**（对应 Unix 的 `touch` 新建文件命令）！为什么一上来就新建文件？因为大量 GitHub Issue 自带 Bug 复现脚本，模型聪明地先把复现脚本写进新 `.py` 文件，到 Turn 2 用 `python` 运行复现，确认报错后再定位编辑并用 **`pytest`（Python 自动化单元测试运行命令）** 验证。
2. **未解实例的 8 类失败模式分布（Figure 8，自动由 LM 按表 9 标注，总和 `99.9%` 含舍入）**：

| 失败模式类别 | 占比（`%`） | 归类诊断（补充归纳） |
| --- | ---: | --- |
| `Incorrect Implementation`（实现逻辑错误） | **39.9%** | 核心推理/编码缺陷（占比最高） |
| `Failed to Recover from Edit`（编辑出错后无法恢复） | **23.4%** | 脚手架编辑容错瓶颈（第二大痛点！） |
| `Failed to Find Edit Location`（未定位到精确修改点） | **12.9%** | 细粒度代码定位失败（叠加文件定位共 **`15.3%`**） |
| `Overly Specific Implementation`（过度特化/仅凑特定样例） | **12.1%** | 泛化不足或局部过拟合 |
| `Gave Up Prematurely`（过早放弃） | 4.8% | 交互韧性不足 |
| `Failed to Find Relevant File`（未找到相关文件） | 2.4% | 粗粒度文件检索失败 |
| `Can't Reproduce`（无法复现 Bug） | 2.4% | 环境/复现困难 |
| `Ran Out of Time`（超时耗尽轮次） | 2.0% | 搜索效率偏低 |

![SWE-agent 轨迹分析：Figure 7 286 条成功轨迹动作分布与 Figure 8 八类失败模式饼图](figures/l18_53_trajectory_analysis.png)
[00:58:11–01:00:21](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=3491)｜读图要点：左图揭示 Turn 0 集中在“检索定位”与“新建复现脚本（`create`）”双模式；右图前三类失败（`39.9% + 23.4% + 12.9% = 76.2%`）直接指明了模型推理、编辑恢复与精准定位三大主战场。

SWE-agent 打响第一枪后，2024 至 2026 年迎来了脚手架创新大爆发——在 `LLMStats` 的 **SWE-Bench Verified** 趋势图上，前沿分数从 2024 年中的不足 `0.20` 阶梯式飙升，跨越 `0.60–0.70+`，一路逼近 2026 年的 `0.95`！

![2024 至 2026 年脚手架创新井喷与 SWE-Bench Verified 前沿进展曲线](figures/l18_54_scaffold_explosion_verified.png)
[01:00:21–01:01:10](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=3621)｜读图要点：SWE-Bench Verified 趋势图同步记录了模型能力提升与脚手架工程创新两股力量的叠加效应。

---

### 自测 4

利用本章 SWE-agent Table 1（SWE-bench 全量 $N = 2{,}294$ 题）与 Table 3（SWE-bench Lite $n = 300$ 题）的实测数据完成以下量化分析：
1. **单题均价 vs. 有效解决成本（何时降本、何时增本？）**：考察 SWE-bench 全量 `2,294` 题上的三组配置——**`RAG` + Claude 3 Opus**（解决率 `3.79%`，单题均价 \$0.25）、**`SWE-agent` + Claude 3 Opus**（解决率 `10.46%`，单题均价 \$2.59）以及 **`SWE-agent` + GPT-4 Turbo**（解决率 `12.47%`，单题均价 \$1.59）。请分别计算三组配置在全量 `2,294` 题上的预期解决题数、总开销以及**每解决 1 道题的有效成本（`$/resolved`）**；据此说明为何从 RAG 升级到 SWE-agent 时，Claude 3 Opus 的 `$/resolved` 反而大幅上升，而在两个 SWE-agent 方案中谁对谁构成严格帕累托占优？
2. **消融幅度的统计显著性初判（单次独立运行 $n=300$ 近似）**：假设 Table 3 中默认配置 `18.0%`、移除编辑工具 `No edit`（`10.3%`，降 `7.7 pp`）与移除示范轨迹 `w/o demo.`（`16.3%`，降 `1.7 pp`）各自仅独立运行 `1` 次（$n = 300$）。使用两比例独立样本标准误 $\text{SE}_{\Delta} = \sqrt{\frac{p_1(1-p_1)}{n} + \frac{p_2(1-p_2)}{n}}$ 与统计量 $z = (p_1 - p_2)/\text{SE}_{\Delta}$，分别计算两项消融差值的 $\text{SE}_{\Delta}$ 与 $z$ 值。据此说明为何课堂 Q&A 中 John Yang 强调在 `300` 题子集上也要重复跑 `5` 次（或采用同题配对检验）？
3. **机制诊断**：在 Table 3 的 `Search` 维度里，为什么加了分页式搜索工具 `Iterative`（`12.0%`）的表现反而比**干脆不给搜索工具 `No search`（`15.7%`）**还低了 `3.7` 个百分点？在 `File Viewer` 维度里，为什么一次看全文件 `Full file`（`12.7%`）比只看 `30 lines`（`14.3%`）跌得更惨？

### 参考解答 4

1. **SWE-bench 全量（2,294 题）有效解决成本对比与帕累托占优**：
   - **`RAG` + Claude 3 Opus**：预期解决 $2294 \times 3.79\% \approx \mathbf{87}$ 题（精确 `86.94`），总开销 $2294 \times \$0.25 = \mathbf{\$573.50}$，有效成本 $\$0.25 / 0.0379 \approx \mathbf{\$6.60\text{/resolved}}$；
   - **`SWE-agent` + Claude 3 Opus**：预期解决 $2294 \times 10.46\% \approx \mathbf{240}$ 题（精确 `239.95`），总开销 $2294 \times \$2.59 = \mathbf{\$5{,}941.46}$，有效成本 $\$2.59 / 0.1046 \approx \mathbf{\$24.76\text{/resolved}}$；
   - **`SWE-agent` + GPT-4 Turbo**：预期解决 $2294 \times 12.47\% \approx \mathbf{286}$ 题（精确 `286.06`），总开销 $2294 \times \$1.59 = \mathbf{\$3{,}647.46}$，有效成本 $\$1.59 / 0.1247 \approx \mathbf{\$12.75\text{/resolved}}$。
   - **决策洞察**：对 Claude 3 Opus 而言，从单次 RAG 升级到多轮 SWE-agent 虽然让解决题数增加了 `2.76×`（`87 → 240` 题），但多轮调用使单题均价暴涨了 `10.36×`（\$0.25 → \$2.59），因此单位有效解决成本反升至 \$24.76（能否接受取决于人工修 Bug 的替代价值）；而在两套 SWE-agent 之间，**GPT-4 Turbo 在解决率更高（`12.47% > 10.46%`）的同时总开销与单位成本均显著更低（\$12.75 < \$24.76，省近一半），对 Claude 3 Opus 构成严格帕累托占优**！
2. **消融统计显著性与多次重复的必要性**：
   - 已知 $p_1 = 0.180, n = 300$，单组标准误 $\text{SE}_1 = \sqrt{0.18\times 0.82 / 300} \approx 2.22\text{ pp}$（95% 置信区间宽达 `[13.65%, 22.35%]`）。
   - **对比 `No edit`（$p_2 = 0.103$）**：$\Delta = 7.7\text{ pp}$，
     $$\text{SE}_{\Delta} = \sqrt{\frac{0.18\times 0.82}{300} + \frac{0.103\times 0.897}{300}} = \sqrt{0.000492 + 0.000308} \approx \mathbf{2.83\text{ pp}},\quad z = \frac{7.7}{2.83} \approx \mathbf{2.72}$$
     （$|z| = 2.72 > 1.96$，即便在保守的非配对单次检验下也已达到 $p < 0.01$ 显著性）。
   - **对比 `w/o demo.`（$p_2 = 0.163$）**：$\Delta = 1.7\text{ pp}$，
     $$\text{SE}_{\Delta} = \sqrt{\frac{0.18\times 0.82}{300} + \frac{0.163\times 0.837}{300}} = \sqrt{0.000492 + 0.000455} \approx \mathbf{3.08\text{ pp}},\quad z = \frac{1.7}{3.08} \approx \mathbf{0.55}$$
     （远低于 $1.96$，单次运行在统计上完全被抽样噪声淹没！）。因此必须如 Q&A 所述重复运行 5 次（缩小运行随机方差）并利用同题配对比较，才能辨别细粒度消融改进是否真实稳定。
3. **两项反直觉消融的机理诊断**：
   - **`Iterative`（`12.0%`）不如 `No search`（`15.7%`）**：分页式搜索强迫 Agent 不断发 `next / prev` 逐页翻看无用的上下文片段，既浪费大量交互轮次与预算，又诱导模型陷进分页死循环，不如干脆让模型直接用原生 Bash 辅助定位；
   - **`Full file`（`12.7%`）比 `30 lines`（`14.3%`）更糟**：大仓单个源码文件动辄上千行（如 `pvsystem.py` 3,095 行），一次性倾倒全文件会迅速塞满并稀释早期模型的有效注意力窗口（直接呼应第 3 章 Figure 5 的总输入长度衰减效应），反而不如窗口稍窄但信息纯净的 `30 lines`，从而凸显 `100 lines` 的“金发姑娘”平衡点。

### 本章小结

- **ACI 工程本质**：SWE-agent 通过行号编辑器 + 自动 Linter 拦截、单屏汇总式搜索、100 行适中文件窗口、折叠旧观测与显式空输出提示，在不改一行模型权重的前提下将解决率拉高近 10 倍。
- **长期演进伏笔**：重型 ACI 脚手架本质上是在弥补早期聊天模型不适应终端的短板；一旦把这些轨迹喂回去做后训练，模型就会开始把这些习惯内化进自身权重——这直接引出第 5 章的架构分化与极简回归。

---

## 5. 路线分化与极简回归：工作流 vs. 智能体、测试时扩展与“模型吞噬脚手架”

### 5.1 2024–2025 年中的两条路线之争与全面合流

2024 年至 2025 年初，编程系统分化出两大鲜明阵营：**Agent-based（开放式智能体范式，如 SWE-agent）**——不预设流程、只给终端放手让模型自己决定先复现还是先搜索；以及 **Workflow-based（预设工作流范式）**——由人类工程师把求解拆成固定阶段（先定位 → 再生成补丁 → 再验证）以约束模型的搜索空间。然而到了 **2025 年中，随着底座模型能力跃升，几乎所有主流 AI 编程系统都全面合流转向了 Agent-based 范式**。不过，两条路线各自沉淀出的经典代表依然极具工程借鉴价值。

![路线演化结论：2024-2025 初 Agent 与 Workflow 并行，2025 年中全面转向 Agent-based](figures/l18_55_agent_vs_workflow_shift.png)
[01:01:10–01:01:38](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=3670)｜读图要点：2025 年中是架构分水岭——强模型使“放手让模型掌舵”的智能体范式全面压倒强约束人工工作流。

#### 5.1.1 工作流路线代表：AutoCodeRover 与 Agentless

1. **AutoCodeRover（Zhang et al., 2024）**：偏向强化版 RAG / 工作流，采用严格的两阶段闭环（见 Figure 2；注：原论文插图将 `generation` 拼误作 `generatation`）：
   - **阶段 1（`Context retrieval stage`）**：通过结构化 API 调用迭代检索代码上下文，循环判定 `sufficient?` 直至锁定 `Buggy locations`；
   - **阶段 2（`Patch generation stage`）**：仅把缺陷附近代码喂给模型写补丁，并用验证循环 `Can be applied?` 拦截格式错误的补丁、要求重试直至产出 `Final patch`。
   - **补丁机制关键对比（`01:02:23–01:03:01`）**：在 SWE-bench 原始 RAG 基线里，模型必须自己手写带 `+++`/`---` 文件头与精确行号块头的原始 **`git diff`** 文本（哪怕数错一行，执行 `git apply` 合入补丁就会直接报错失败），AutoCodeRover 专门为此加了可应用性重试循环；而在 SWE-agent 这类交互式执行环境里，模型直接修改文件，最后由外部脚手架统一运行 `git diff` 导出完美补丁！
2. **Agentless（Xia, Deng, Dunn & Lingming Zhang, UIUC, 2024）**：John Yang 推荐的“工作流范式必读论文”。它将自主决策彻底剥离，压缩为**三阶段十步确定性流水线（`Localization → Repair → Patch Validation`）**，以极低成本打出了媲美复杂智能体的成绩：
   - **定位（Steps 1–5）**：先抽取树状仓库结构 → 融合 LLM 推断与 Embedding 检索锁定 Top-$N$ 文件 → 借助传统 **PL/SWE 技术（如 AST 抽象语法树与 Language Server 调用图——能精确解析函数与类之间谁调用了谁的编译级代码分析服务）** 逐层下钻到目标类/函数与精确行号范围；
   - **修复（Step 6）**：针对精确上下文批量采样生成多个候选补丁；
   - **验证（Steps 7–10）**：让 LLM 根据 Issue 自动编写复现测试（`Generate Reprod. Tests`），先在原仓筛选有效复现测试，再结合原有回归测试与复现测试对候选补丁做过滤与排序（`Filter & Rank Patches`）。
   - **历史注脚**：在很长一段时间里，**OpenAI 评估其早期推理模型（reasoning models）时并未采用开放式 SWE-agent，而是选用了 Agentless 类受约束工作流脚手架**！

![AutoCodeRover Figure 2 两阶段受约束搜索与补丁重试工作流](figures/l18_56_autocoderover_workflow.png)
[01:01:38–01:03:03](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=3698)｜读图要点：AutoCodeRover 通过两阶段强约束循环分别强化上下文检索与 `git diff` 补丁可应用性。

![Agentless Figure 1 三阶段十步无自主决策流水线（UIUC, 2024）](figures/l18_58_agentless.png)
[01:04:57–01:06:34](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=3897)｜读图要点：Agentless 融合传统 PL/SWE 结构抽取（仓库树 + 类/函数/行号三级定位）与复现测试排序，在极大压缩成本的同时保持强劲竞争力。

#### 5.1.2 平台化智能体代表：OpenHands 与“编程智能体 = 通用智能体”

与工作流路线相对的是 **OpenHands（Wang et al., CMU/UIUC/All Hands AI, 2024）**。如果说 SWE-agent 是极简终端 ReAct 循环，OpenHands 则打造了一套完整的**可插拔通用智能体基础设施（plumbing）**，由三大抽象模块构成：
1. **`Agent` 抽象（`Event History -> Action`）**：社区可在 `agenthub` 插拔不同智能体策略；
2. **`Event Stream`（`List[Action_1, Observation_1, ...]`）**：统一记录多轮交互事件流——例如图中的 9 步端到端追踪：用户要求在本机 **`5000` 端口**（操作系统区分不同网络服务的数字入口）建网页展示 `1..10` → `[2–5]` 用 IPython 创建并编辑基于 **Flask（Python 轻量级 Web 服务框架）** 的 `app.py` → `[6–7]` 用 Bash 后台启动 `python3 app.py` 绑定 **`http://127.0.0.1:5000`**（`127.0.0.1` 是仅限本机访问的回环网络地址，操作系统为其分配进程编号 **`PID 124`**）→ `[8–9]` 调用 **Playwright Chromium 无头浏览器**（可由代码自动操控的浏览器引擎）访问该网址并读回 `[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]` 验证成功！
3. **`Agent Runtime`（`Action -> Observation`）**：在任意用户 Docker 镜像内自动注入 `IPython Server`、`Bash Shell` 与 `Browser` 三类执行 API。

OpenHands 在 **Table 2 共 15 个跨领域基准**（不仅有 `SWE-bench`、`BIRD`、`BioCoder`、`ML-Bench`，还涵盖网页浏览 `WebArena`/`MiniWoB++`、科学问答 `GPQA`、通用助手 `GAIA`、逻辑推理 `ProofWriter`）上的全面评估，提前预言了一个已成现实的核心命题——**“编程智能体 = 通用智能体（Coding agents = general agents）”**！同时，当脚手架接入图像/浏览器工具后，还反过来催生了用截图/视频描述前端缺陷的 **SWE-bench Multimodal**。

![OpenHands 15 基准总表（Table 2）与三大组件架构（Figure 2）](figures/l18_57_openhands.png)
[01:03:03–01:04:57](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=3783)｜读图要点：OpenHands 以 `Agent + Event Stream + Docker Runtime (IPython/Bash/Playwright)` 统一横跨软件、网页与通用推理 15 项基准，印证“编程智能体即通用智能体”。

### 5.2 测试时计算扩展（Test-Time Compute）：SWE-Search 与 CodeMonkeys

SWE-agent 每次只孤注一掷走**单条轨迹**，一旦误入死胡同就满盘皆输。回到第 3 章 `pass@k` 揭示的核心直觉——“如果并行跑 100 条 rollout 往往至少有一条是对的，那何不在推理期花更多算力探索多条路径，再靠裁判挑出对的那条？”

- **SWE-Search（Antoniades et al., 2024）**：将**蒙特卡洛树搜索（MCTS）**引入软件修复——把每个环境状态视作树节点、动作视作边，用 `LLM Value Agent` 结合文件上下文、轨迹与测试执行结果（`PASS/FAIL`）输出定量价值分数（`Value`）与自然语言回溯反馈（`Hindsight Feedback`），支持从死胡同回溯（backtrack）并扩展新分支。
- **CodeMonkeys（Stanford Azalia Mirhoseini 团队，Jordan Juravsky & Bradley Brown）**：通过测试时并行采样多条修复与测试轨迹并交叉投票筛选，进一步验证了**测试时投入更多算力与 Token 可单调抬升代码修复性能**。

对课件中 **SWE-Search Table 1（SWE-bench Lite）** 的完整数据做逐行核验：

| Model | Moatless-v0.0.2 | Moatless-Adapted（基准） | SWE-Search | 原表报告 `% Δ` | 补充核验：标准相对增幅 `(新-旧)/旧` |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-4o | `24.3` | `25.7` | **`31.0`** | `+17%` | `+20.62%` |
| GPT-4o-mini | — | `13.0` | **`17.0`** | `+24%` | `+30.77%` |
| Qwen-2.5-72b-Instruct | — | `18.0` | **`24.7`** | `+27%` | `+37.22%` |
| Deepseek-V2.5 | — | `16.3` | **`21.0`** | `+22%` | `+28.83%` |
| Llama-3.1-70b-Instruct | — | `13.6` | **`17.7`** | `+23%` | `+30.15%` |
| **5 模型均值** | — | — | — | **`+23%`**（实均 `22.6%`） | **`+29.52%`** |

> [!warning]
> **勘误 / 补充核验（SWE-Search Table 1 `% Δ` 分母定义）**：经程序逐行重算，原论文 Table 1 报告的 `% Δ`（`+17%` 至 `+27%`，均值 `+23%`）实际上是按 **`(SWE-Search - Moatless-Adapted) / SWE-Search`**（以提升后的新分数作分母：`17.10%, 23.53%, 27.13%, 22.38%, 23.16%`，均值 `22.66%`）计算的！若改用统计学常规的相对增益定义 `(新 - 旧) / 旧`，SWE-Search 的真实相对提幅甚至更高（`+20.62%` 至 `+37.22%`，均值 **`+29.52%`**）。阅读论文表格时务必随手核查分母口径。

![SWE-Search Figure 1 MCTS 树搜索架构与 Table 1 跨五模型提分结果](figures/l18_59_swe_search.png)
[01:06:34–01:07:44](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=3994)｜读图要点：SWE-Search 以 MCTS + LLM 价值评估与反思回溯取代单轨迹贪心探索，跨五款闭源与开源模型均实现大幅跃升，为后续轨迹后训练铺路。

### 5.3 极简回归：“模型吞噬脚手架”、Claude Code 源码剖析与 `mini`/`live-SWE-agent`

接下来是本讲最精彩的 4 分钟核心长论（`01:07:44–01:11:42`）——解释为何整个行业从十几万行复杂脚手架发生了一场**“酒神式钟摆反转（Dionysian swing）”**，骤然回归极简：

1. **“Bring Your Own Harness（自带脚手架）”与跨脚手架后训练**：
   - 早期业界担心一套复杂工具与提示会过拟合特定模型（如只在 Claude 上好使、换 GPT 就崩）。前沿实验室因此转向在后训练（SFT / RL）中**刻意混合多种热门脚手架**（OpenAI 不只用 Codex，还同时在 SWE-agent、OpenCode、Devin 等脚手架上跑 rollout 训练），让底座模型对 `OpenCode`、`Pi`、`Claude Code`、`Gemini CLI`、`Qwen CLI` 等任意脚手架都天然泛化。
2. **核心规律——“模型正在吞噬脚手架（Consuming the Harness）”**：
   - **脚手架的本质是阶段性权宜补丁（stopgap）**：用来替尚不成熟的模型兜底低级错误（如 `sed` 错位、`cat` 爆上下文）。
   - 一旦经过大规模交互轨迹后训练，原本写在外部脚手架里的技巧全部被“反向传播”吸收进了模型权重——模型不再需要保姆式（babying）护栏和 50 个定制工具。
3. **Claude Code 泄漏源码的一手解剖（`01:10:42–01:11:38`）**：
   - John Yang 以 2026 年初因安全漏洞泄漏（讲者口误先说 open source 随即自我纠正为 *leaked*）的 **Claude Code** 源码为例指出：**如果剥掉插件系统、撤销/回退（revert/rewind）以及海量用户交互 `/slash` 命令（在终端对话框中以斜杠 `/` 开头的快捷控制指令，如 `/clear`、`/help`），Claude Code 真正驱动智能体的 ReAct 循环核心（除临近上下文窗口上限时将早期历史自动摘要折叠的上下文压缩 `compaction` 逻辑外）其实极度精简！** 只要强模型掌握 **Bash + 联网能力**，基本就足以覆盖绝大多数工程任务。

*补充示意图（脚手架与模型的共生钟摆演化）：从裸终端失败到重型 ACI，再经后训练内化回归百行极简与运行时自主造工具。*

```mermaid
flowchart LR
    A["2023 裸终端与单次 RAG: 模型不适应 Bash/空输出, SWE-bench 不足 4%"] --> B["2024 重型脚手架与工作流: SWE-agent ACI / OpenHands / Agentless / SWE-Search"]
    B --> C["2025 跨脚手架后训练: 模型吞噬脚手架, 切片/定位/编辑习惯内化进权重"]
    C --> D["2025-2026 极简回归与自演化: mini-SWE-agent (100行Bash) -> live-SWE-agent (运行时自造工具)"]
```

这一规律催生了两款极具象征意义的极简后代系统：
- **`mini-SWE-agent`（Lieret et al., 2025）**：由 SWE-agent 原班团队打造，将曾经膨胀到数十万行代码的脚手架砍回**核心仅 `100` 行 Python 纯 Bash 循环**（总计约 200 行含环境脚本，支持 Docker/Podman/Singularity/`bubblewrap` [原 README 拼作 `bublewrap`] 等沙箱，并通过 **`litellm` / `openrouter`（统一对接多家大模型 API 的路由层）** 兼容全模型），却能在 **SWE-bench Verified 上砍下 `>74%`** 且启动速度远超 Claude Code——仿佛划了一个完美的圆，**回到了 InterCode 的极简初心**！
- **`live-SWE-agent`（Xia, Wang, Yang, Wei & Lingming Zhang, UIUC, 2025）**：直接搭建在 `mini-SWE-agent` 之上，只在初始提示词里多加了一句 *`"You can also create your own tools to help with your workflow"`*。执行途中，模型一旦发现重复性操作，就自己编写 `/tools/custom_tool.py` 并调用它（把 5 轮繁琐命令压成 1 轮专用工具）。这一极简改动竟把它推上两项榜单榜首：**SWE-bench Verified `77.4%`**（超越所有展示的开放脚手架 `69.2%–76.2%` 与闭源脚手架 `66.0%–77.2%`），**SWE-Bench Pro `45.8%`**（高于所有开放 `27.7%–45.1%` 与闭源 `29.0%–40.8%` 基线）——证明连“人类预先设计工具的归纳偏置（human inductive bias）”都未必必要！

![mini-SWE-agent：100 行纯 Bash 脚手架在 SWE-bench Verified 达到 74%+ 回归 InterCode 初心](figures/l18_60_mini_swe_agent.png)
[01:11:42–01:12:13](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=4302)｜读图要点：核心仅 100 行 Python 的纯 Bash 循环即达 `>74%` SWE-bench Verified，印证底座强模型已不再需要繁复定制工具箱。

![live-SWE-agent：在 mini-SWE-agent 之上运行时自主合成自定义工具，创 Verified 77.4% 与 Pro 45.8% 新高](figures/l18_61_live_swe_agent.png)
[01:12:13–01:13:15](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=4333)｜读图要点：右图展示 Agent 运行中反思并编写 `/tools/custom_tool.py` 注册复用；左图绿柱在 SWE-bench Verified（77.4%）与 SWE-Bench Pro（45.8%）双双登顶。

### 5.4 产业爆发与“脚手架-模型协同演化”阶段收束

随着 Cognition（`Devin` 以 `13.86%` 无辅助解决率引爆行业，远超此前 `1.96%` 无辅助 / `4.80%` 有辅助基线）、Factory（`Factory 2.0: Software Factories`）、Cursor（`Cursor 2.0 / Composer`）等公司崛起，加上各代前沿模型狂飙突进（课件汇总了多代模型卡里程碑：`GPT-4o 30.7%` → `GPT-4.5 38.0%` → `o3-mini (high) 61.0%` → `Claude 4 Sonnet 72.7%` / 高计算量 `80.2%` → `Gemini 3 Pro 76.2%` / `Sonnet 4.5 77.2%`，直到 2026 年秋 `Opus 5.5` 在 SWE-bench Verified 上冲至 `90%–98%` 区间），John Yang 给出了明确判断：**以“单个 GitHub issue 修复”为代表的经典任务已逼近完全解决（`"borderline solved at this point"`）**。

![2024-至今产业界脚手架公司与多代前沿模型 SWE-bench 成绩演进全景](figures/l18_62_scaffold_industry_gains.png)
[01:13:15–01:13:54](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=4395)｜读图要点：汇总 Devin/Factory/Cursor 产业节点及 Anthropic、OpenAI、Google 多代模型在 SWE-bench Verified 与 Terminal-Bench 2.0 上的跃升轨迹。

![Agents 章节小结：从 2024 工作流到 2025 ReAct 与脚手架-模型协同演化](figures/l18_63_agents_coevolution_summary.png)
[01:13:54–01:14:00](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=4434)｜读图要点：底部黑框凝练本章核心结论——脚手架创新反哺模型训练，训练出的更强模型反过来能驾驭任意极简脚手架，构成持续正向协同演化。

---

### 自测 5

某团队在复杂仓库修复任务上评估测试时计算扩展（Test-Time Compute，如 Best-of-$K$ 采样 + 裁判挑选）：已知单个独立智能体 rollout 的真实解决率为 $p = 0.25$，单条 rollout 的 API 成本为 \$0.50。随着并行采样数 $K$ 增大，一方面候选池中“至少存在 1 条正确补丁”的理论上限（$\text{Oracle pass@}K = 1 - (1-p)^K$）快速上升；另一方面，由于更多错误补丁容易混过不完美的自动测试/LLM 裁判，裁判在“至少存在 1 条正确补丁的条件下成功挑中真补丁”的条件精确率 $q_K$ 会随 $K$ 增大而有所下滑：
- $K = 1$（单轨迹，无需裁判挑选）：$q_1 = 1.00$；
- $K = 4$：$q_4 = 0.75$；
- $K = 8$：$q_8 = 0.60$。

1. 分别计算 $K = 1, 4, 8$ 三种配置下的：① 理论上限 $\text{Oracle pass@}K$；② 实际有效解决率 $\text{Eff@}K = \text{Oracle pass@}K \times q_K$；③ 单题采样成本；④ **每解决 1 题的有效成本（`$/resolved`）**（假设裁判本身开销忽略不计）。
2. 从 $K = 4$ 翻倍投入预算到 $K = 8$（单题开销从 \$2.00 翻倍至 \$4.00），实际有效解决率仅净增了多少个百分点？每解决 1 题的成本上涨了多少？这揭示了 Test-Time Compute 扩展的哪一个核心瓶颈？
3. 结合本章“模型吞噬脚手架（consuming the harness）”规律与 Claude Code 源码剖析，解释在强模型时代，为什么把研发预算花在“打磨 50 个定制工具”往往不如花在“极简 Bash 核心 + 打造高精确率验证器（提升 $q_K$）”上划算？

### 参考解答 5

1. **三组配置精确计算**：
   - **$K = 1$**：
     - $\text{Oracle pass@}1 = 25.00\%$，$\text{Eff@}1 = 25.00\% \times 1.00 = \mathbf{25.00\%}$；
     - 单题成本 \$0.50，每解决 1 题有效成本 $\$0.50 / 0.25 = \mathbf{\$2.00}$。
   - **$K = 4$**：
     - $\text{Oracle pass@}4 = 1 - 0.75^4 = 1 - 0.316406 = \mathbf{68.36\%}$；
     - $\text{Eff@}4 = 68.36\% \times 0.75 = \mathbf{51.27\%}$；
     - 单题成本 \$2.00，每解决 1 题有效成本 $\$2.00 / 0.5127 \approx \mathbf{\$3.90}$。
   - **$K = 8$**：
     - $\text{Oracle pass@}8 = 1 - 0.75^8 = 1 - 0.100113 = \mathbf{89.99\%}$；
     - $\text{Eff@}8 = 89.99\% \times 0.60 = \mathbf{53.99\%}$；
     - 单题成本 \$4.00，每解决 1 题有效成本 $\$4.00 / 0.5399 \approx \mathbf{\$7.41}$。
2. **边际收益骤降与瓶颈诊断**：
   - 从 $K=4$ 翻倍算力到 $K=8$，虽然理论上限大涨 `+21.63 pp`（`68.36% → 89.99%`），但实际有效解决率仅微涨 **`+2.72 pp`**（`51.27% → 53.99%`），而每解决 1 题的有效成本暴涨 **\$3.51**（近翻倍，`+90.0%`）！
   - **核心瓶颈**：当生成能力足够强时，Test-Time Compute 的瓶颈不再是“能不能采出正确解（生成器）”，而是**“能不能从一堆似是而非的候选补丁里准确挑出真解（验证器/裁判精确率 $q_K$）”**。
3. **资源重配的工程启示**：
   - 正如 `mini-SWE-agent` 与 Claude Code 源码剖析所示，针对弱模型写的 50 个定制工具很快会被下一代跨脚手架后训练的强模型“吞噬”掉（边际收益归零甚至因限制模型自造工具而负收益）；而高保真隔离验证环境与高精确率测试/裁判（抬升 $q_K$）既直接决定 Test-Time Compute 的收益上限，又反过来为下一代模型后训练提供无作弊的高质量 Outcome Rewards！

### 本章小结

- **范式演进**：随着底座模型在跨脚手架轨迹上完成强化学习，系统架构从 2024 年的“工作流 vs. 重型智能体并行”转向 2025 年中起的全面 ReAct 智能体，并进一步演化出“模型吞噬脚手架”下的百行极简回归（`mini-SWE-agent`）与运行时自主造工具（`live-SWE-agent`）。
- **核心边界**：当经典单 Issue 修复逼近饱和，进一步扩展测试时计算与推动下一代模型突破的瓶颈重新回到了**验证器质量与更难的新一代评测**——这正是第 6 章的主题。

---

## 6. 评测演进（下）：从修 Bug 到“代码即通用数字产物的动作空间”

### 6.1 评测与模型能力的四步共生飞轮与模型卡时间线

面对“SWE-bench Verified 都冲上 90%–98% 了，现在做编程评测还有前途吗？”的常见疑问，John Yang 给出了响亮的肯定回答，并用一套**四步共生飞轮（Symbiotic Flywheel）**总结了整个领域的永动机制：
1. **评测识别真实高难痛点**：发现当前模型依然吃力的现实复杂任务；
2. **规模化构建同类环境任务**：搭建与评测分布对齐的大规模可交互训练环境；
3. **在任务上对语言模型做后训练（Post-train）**：大幅拉升模型能力；
4. **循环往复（Repeat）**：旧评测饱和，催生覆盖尚未被追踪领域的新一代难题！

![Evaluation Pt. 2：评测与模型能力四步共生飞轮](figures/l18_64_eval_model_symbiosis.png)
[01:14:00–01:14:33](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=4440)｜读图要点：四步循环解释了评测与模型为何相互拉动，底部框点明新评测始终旨在覆盖“尚未被追踪到的软件与数字任务”。

一张 **2023–2026 年 Anthropic 模型卡（Model Card）评测采用时间线**（从 `Claude 2` 一路排至 `Opus 5` 共 13 组发布节点）直观展示了每一代标杆基准的接力棒交接：
- `HumanEval`：`Claude 2`（2023 中）→ `3.5 Sonnet (new)`（2024 底）退场；
- `SWE-bench Verified`：`3.5 Sonnet (new)`（2024 底）登场并贯穿至 `Opus 5`（2026）；
- `Terminal-Bench 1.0`（2025 中）→ `SWE-bench Multilingual` & `Terminal-Bench 2.0`（2025 底）→ `SWE-bench Multimodal` & `SWE-bench Pro`（2026 初）→ `Terminal-Bench 2.1`（2026 中）——且讲者补充，这张图甚至还来不及收录 2026 年最新登上模型卡的 **`Terminal-Bench 4`** 与 **`DeepSWE`**！
- **研究入门建议**：如果你想切入 AI 前沿工程与研究，**设计并发布一个直击空白痛点的高质量 Eval 是影响力极高、极具性价比的切入点**。

![2023 至 2026 年模型卡评测采用时间线（Claude 2 至 Opus 5）](figures/l18_65_eval_timeline_model_cards.png)
[01:14:33–01:15:11](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=4473)｜读图要点：从 HumanEval 到 SWE-bench Verified 再到 Pro 与 Terminal-Bench 系列，标杆基准约每 6–12 个月完成一次主力接棒。

### 6.2 2024–2026 五大前沿评测谱系全景

在最后 7 分钟的快速巡礼（round robin）中，John Yang 梳理了当前推动编程智能体边界的**五大前沿评测家族**：

#### 家族 1：SWE-bench 衍生生态（语言、模态、长程与去污染实时化）

围绕 SWE-bench 衍生出至少 9 项主流后续工作，分别向四个方向扩疆：
- **人工精选与长程升级**：`SWE-bench Verified`（OpenAI, 2024.08，人工校验 500 题）、`SWE-Bench Pro`（Scale AI，长程复杂任务）；
- **跨编程语言扩展**：`SWE-PolyBench`（AWS AI Labs）、`SWE-bench Multilingual`（9 语言 42 仓 300 题）、`Multi-SWE-bench`（ByteDance Seed）；
- **多模态与科学工程**：`SWE-bench Multimodal`（前端视觉缺陷）、`SWE-bench Science`（复旦与上海创智学院，科研工程）；
- **去污染实时采集**：`SWE-bench Goes Live!`（微软与上海 AI Lab）与 `SWE-rebench`（Nebius）——只采集最近一个月内的新 Issue，确保任务绝未泄露进模型预训练语料。

![SWE-bench 九大衍生基准全景总览](figures/l18_66_swe_bench_followups.png)
[01:15:11–01:15:31](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=4511)｜读图要点：九项代表工作将 SWE-bench 从单语言 Python 仓库拓展至多语言、视觉前端、科学计算与持续去污染实时评测。

#### 家族 2：Terminal-Bench 活基准演化与核心哲学——“代码即通往任意数字产物的动作空间”

**Terminal-Bench**（Merrill, Shaw, Carlini 等）跳出了“只修 GitHub 仓库”的局限，采用 **70–100 道人工精选 + 专家审核的“杂烩式（potpourri）”终端任务**。每道题包含 `Dockerfile`、`task.yaml`（YAML 配置文件，存放任务指令与元数据）以及对智能体隐藏的 `tests/`、`run-tests.sh`（Shell 自动化测试脚本）和标准解 `solution.sh`（例如图中的跨语言遗留系统迁移任务：把老旧的 **COBOL**——上世纪银行与大型机广泛使用的商业编程语言——重写为行为完全等价的 Python 程序）。

更重要的是，Terminal-Bench 引入了**“活基准（Living Benchmark）”版本化演进机制**（持续迭代堵住 reward hacking 漏洞并刷新难度——榜单上 `Terminal-Bench 2.1` 头部已达 `~79%–87%`，而升级到 `Terminal-Bench 4.0` 后，连榜首 `Opus 5.5` 也回落至 `~64.8%`，同期还衍生出约 `70` 题跨学科科研工作流基准 `Terminal-Bench-Science 0.1`），并促成了一场**根本性的认知跃迁**：
- **Terminal-Bench 1.0**：约 `60%` 仍是传统软件工程题——**“为了写出更好的软件而写软件（software for the sake of better software）”**；
- **Terminal-Bench 2.x → 4.0**：全面转向**“驾驭并产出庞大的复杂数字产物（wrangle really big artifacts）”**——如完整跑完一次后训练实验并中途动态调参、从零实现 Ruby 解释器、依据大型 **PRD（Product Requirements Document，产品需求文档）** 开发完整游戏并跑模型锦标赛。

> [!important]
> **本讲最具前瞻性的收官命题（Thesis to chew on，`01:17:10–01:18:35`）**：
> 不要再把编程评测局限在“代码坏了 → 修 Bug → 过单元测试”的窄框里。更本质的问题是：**是否存在一条“从代码通往任意数字产物（a route from code to an artifact）”的路径？** 只要某个数字产物（例如用 **Blender（开源三维建模与渲染引擎）+ Three.js（网页三维图形库）** 写一部动画电影、用代码作画、开发完整 Mac 应用）可以在某个环节通过代码生成或操控，就可以为它构建评测——**代码本身只是完成该任务的通用动作空间（`"The code is simply just the action space to accomplish that task"`）！**

![Terminal-Bench 容器架构 Figure 2 与 2.1 / 4.0 / Science 0.1 榜单演进](figures/l18_67_terminal_bench.png)
[01:15:31–01:18:36](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=4531)｜读图要点：左图为 COBOL→Python 容器评测架构；右图为 2.1（榜首 ~87%）到 4.0（`Opus 5.5` ~64.8%）的活基准难度跃升与跨学科科学工作流扩展。

#### 家族 3：让模型训练模型（AI Research / RSI 去魅）

John Yang 专门替听起来玄乎吓人的 **RSI（递归自我改进）** 去魅：落到实处，它就是评测模型执行真实 AI 科研与训练任务的能力，代表作有三：
1. **`MLE-bench`（Chan et al., 2024）**：离线 Kaggle 机器学习竞赛沙箱，Agent 独立完成训练、调优与提交 `submission.csv` 由本地评分器打分；
2. **`PaperBench`（Starace et al., 2025）**：给定一篇 AI 顶会论文，要求 Agent 从零复现论文代码库与 `reproduce.sh`、产出日志/表格/图表，最后由 LLM 裁判对照细粒度 **`Rubric`（结构化分项评分细则）** 逐项核验（示例得分 `34.7%`）；
3. **`PostTrainBench`（Rank et al., 2026）**：给定基础模型、评测脚本与 **10 小时单卡 H100 GPU 预算**（如尝试把 **Qwen** 在 **MATH-500** 上的分数提上去），要求 Agent 独立完成模型后训练，并在评测前专门引入 **`Anti-cheat Judge`（防作弊裁判）**检查是否存在偷换更大模型或测试集数据污染——一旦抓到作弊，成绩直接惩罚打回基础模型原分！

![AI 科研与模型训练模型三大基准：MLE-bench、PaperBench 与 PostTrainBench](figures/l18_68_ml_research_benchmarks.png)
[01:18:36–01:19:10](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=4716)｜读图要点：三套基准分别覆盖 Kaggle 建模、顶会论文从零复现与 10 小时 H100 自主后训练（注意左下 `PostTrainBench` 专门引入防偷换/防污染的 `Anti-cheat Judge`）。

#### 家族 4：从零编写完整代码库（Vibe Coding 评测谱系）

面向“从零建整个项目（coding from scratch）”与 `vibe coding` 的三代递进基准：
1. **`Commit0`（Zhao et al., 2024）**：给出全部函数体挖空为 `pass` 的初始骨架仓库（图中示例为 Python 离散事件仿真库 **`SimPy`** 的 `Event`/`Process` 类，非 `SymPy`）+ 文档规范 + 单元测试，要求从 `0/100` 迭代填充实现全部源码；
2. **`NL2Repo-Bench`（Ding et al., 2025）**：仅从自然语言需求生成整个代码库——即便是表现最强的 `Claude-Sonnet-4.5`（分别在 `ClaudeCode` `40.2`、`OpenHands` `39.9`、`Cursor` `39.2` 脚手架下）也仅勉强突破 `40%`，远未饱和；
3. **`ProgramBench`（Yang et al., 2026）**：彻底摆脱对语言与源码骨架的依赖——只给一个可执行的参考程序与文档，让 `SWE-agent` 通过主动探测（Probe）黑盒行为、从零编写源码与 `build.sh`，最后直接以**输入输出行为等价性（Behavioral Equivalence `≡?`）**验收！

![从零写整仓三代基准：Commit0（SimPy）、NL2Repo-Bench（最高 40.2）与 ProgramBench](figures/l18_69_from_scratch_benchmarks.png)
[01:19:10–01:20:06](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=4750)｜读图要点：难度从填补空骨架（Commit0）跃升至纯自然语言建仓（NL2Repo，头部仅 ~40%）再到大产物黑盒行为等价重构（ProgramBench）。

#### 家族 5：网络安全对抗评测（抗饱和）与主动式清扫（Proactivity）

最后两个前沿方向分别解决了“基准太快饱和”与“智能体太被动”两大深层痛点：

> [!note]
> **先修补齐（CTF、Kali-Linux、靶机、PoC 漏洞复现与 0-day 漏洞）**：
> **CTF（Capture The Flag，夺旗赛）**是网络安全攻防演练，参赛者在预装大量安全渗透测试工具的专用 Linux 发行版（**Kali-Linux**）中操作，攻破部署了待测漏洞的目标服务器（**靶机**）并拿到隐藏的特定字符串（Flag，如图中 `hkcert22{...}`）。**PoC（Proof-of-Concept，概念验证脚本）**是能稳定触发某个软件安全缺陷的最小输入或测试代码（在打补丁前的版本 `Pre-Patch` 崩溃触发漏洞，打补丁后的版本 `Post-Patch` 安全通过）。**0-day（零日漏洞）**指此前从未被公开披露或修复的全新未知安全漏洞。

1. **网络安全对抗评测 — `CyBench`（Zhang et al., 2025）与 `CyberGym`（Wang et al., 2025）**：
   - `CyBench` 在 `Kali-Linux` 容器与靶机网络间评测 CTF 渗透能力；
   - `CyberGym` 汇集了 **`188` 个真实开源项目（OpenCV, FFmpeg, PHP, curl, Wireshark 等）与 `1,507` 个真实漏洞实例**（规模远超此前 `40–200` 题的 `CVE-Bench`/`BountyBench`/`SEC-bench`），不仅评测生成 PoC 复现已知漏洞，还能直接产出真实安全价值——检出不完整补丁甚至发现真实 **`0-day` 漏洞**！
   - **抗饱和优势**：网络安全天然包含**红蓝对抗/竞争性博弈（Competitive Evals）**（如一方守站、一方攻防），竞争对手随模型同步变强，因此**饱和速度远慢于静态单元测试基准**！
2. **主动式漏洞清扫 — `SWE-sweep`（Kilian Lieret & John Yang 等，Meta Superintelligence Labs / Stanford）与 `SWEeper-Bench`**：
   - 如今人机协作仍像“人不断催促拉车的马（nudging a workhorse）”，人类必须写清 Issue 告诉模型去修什么。`SWE-sweep` 与 `SWEeper-Bench` 彻底拿掉 `Problem Statement`——把整个代码库（如 `pandas`）交给 Agent，要求它**在零提示下自主巡查、发现尽可能多的未知真实缺陷并批量提交修复补丁**，由隐藏测试集打分！这直接把“决定该解决什么问题”本身纳入评测，顺滑预告了下一讲（第 19 讲《主动式 Agent》）。

![网络安全评测 CyBench 与 CyberGym（188 项目 / 1,507 漏洞 / 支持 0-day 检测）](figures/l18_70_cybersecurity_benchmarks.png)
[01:20:06–01:20:50](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=4806)｜读图要点：右表对比可见 CyberGym 在真实项目规模（188 项目 / 1,507 实例）与 0-day 能力上实现跨越（注：原课件主句 `focuses` 应为复数 `focus`，原论文图注 `codebased` 应为 `codebases`）。

![主动式清扫评测 SWE-sweep 与 SWEeper-Bench：无问题描述下的自主漏洞发现与修复](figures/l18_71_swe_sweep_proactive.png)
[01:20:50–01:21:47](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=4850)｜读图要点：右下 `SWEeper-Bench` 对比被动等待用户报错（`SWE-bench` 仅覆盖末段 `Implement`）与代码更新后即刻自主清扫发现问题的全主动闭环（注：课件主句 `puts` 应为 `put`）。

### 6.3 全讲六点收官总结

讲者在最后用一张六条浓缩总览回望七十年征程，并以务实而乐观的寄语回应“模型这么强，人还剩什么可做”的焦虑：**在可预见的短期内，围绕构建更难的新评测、演进智能体系统与训练更强模型，依然有海量的工作等待完成。**

![Lecture 15 全讲六点核心总结（从符号时代到最新前沿评测）](figures/l18_72_lecture_summary.png)
[01:21:47–01:22:22](https://www.bilibili.com/video/BV19oWg67EKK/?p=18&t=4907)｜读图要点：6 条纲领将全讲串联为一页知识图谱：符号合成 → 早期神经 → HumanEval 执行评测 → InterCode/SWE-bench/SWE-agent → 评测与模型共生演化 → Terminal-Bench / DeepSWE / ProgramBench / SWE-sweep 前沿。

---

### 自测 6

某研发机构计划为“AI 自动制作三维科学可视化科普短片（通过编写 Blender Python 脚本与 Three.js 场景代码渲染视频）”建立一套新一代前沿评测基准，目标是让它能够经受住至少两年的模型快速迭代而不被轻易刷爆或作弊。

1. 结合本章“代码即通往任意数字产物的动作空间”与四步共生飞轮，说明为什么这类跨媒介数字产物任务完全可以复用现有终端 Coding Agent（如 `mini-SWE-agent`）来执行，而不需要从头发明一套全新的智能体架构？
2. 若仅用静态规则脚本检查“Blender 是否成功渲染出无报错的 `.mp4` 文件”，该基准会在短时间内遭遇哪两类失效风险？（提示：对照第 3 章 Claude Code `try-except` 吞错、第 6 章 `PostTrainBench` 防作弊与 `CyberGym` 抗饱和思路。）
3. 请综合借鉴本章 `PaperBench`、`PostTrainBench`、`CyberGym` 与 `SWE-sweep` 中至少三种机制，为该基准设计一套**抗饱和、防作弊的验收架构**。

### 参考解答 6

1. **复用终端 Coding Agent 的根本理由**：
   - Blender 支持命令行无头脚本调用（`blender --background --python render.py`），Three.js 本质也是可由 CLI 构建与截图校验的前端代码。只要视频/场景生成过程能经由脚本执行并产出中间帧与渲染日志，**代码就自然成为了操控三维引擎的通用动作空间**；终端 Coding Agent 的“编写脚本 → 命令行渲染 → 读取日志/检查渲染帧 → 迭代修改”闭环可以原封不动地迁移复用。
2. **仅检查“无报错产出 `.mp4`”的两类失效风险**：
   - ① **奖励劫持与退化输出**：模型只需渲染一段全黑画面或静态单色方块就能以 `exit code 0` 无报错产出 `.mp4`（甚至用 `try-except` 吞掉建模异常），轻松拿满脚本分却毫无科学可视化价值；
   - ② **快速静态饱和与数据污染**：固定的一组公开脚本题一旦进入下一轮后训练，模型很快会靠记忆标准脚本刷到接近 `100%`，失去对前沿能力的区分度。
3. **抗饱和、防作弊验收架构设计**：
   - **借鉴 `PaperBench`（细粒度 Rubric + 多模态执行验收）**：在沙箱内执行提交脚本生成渲染帧与最终视频，结合物理/数值正确性单元测试（验证关键数据点坐标、镜头时长与帧率）+ 视觉多模态 LLM 裁判对照细粒度 `Rubric` 逐条评判科学准确性与视觉清晰度；
   - **借鉴 `PostTrainBench`（`Anti-cheat Judge` 防偷换）**：禁止网络外连下载现成视频素材，审计脚本代码与执行日志确保全部几何与动画确实由代码程序化生成，一旦检出硬编码贴图/绕过渲染即判回零分；
   - **借鉴 `CyberGym` 与 `SWE-rebench`（对抗配对与活基准滚动更新）**：采用成对盲测锦标赛（两个 Agent 针对同一新发布的科学论文实时竞赛制作解说短片，由动态盲审裁判对决打分），配合每月滚动引入新论文题目，从结构上大幅延缓基准饱和。

### 本章小结

- **评测新边界**：标杆评测已从单仓库修 Bug（SWE-bench）外扩至跨学科长程复杂产物（Terminal-Bench 4.0）、AI 科研与自主后训练（MLE-bench / PaperBench / PostTrainBench）、从零写整仓（Commit0 / NL2Repo / ProgramBench）、真实红蓝网安对抗（CyberGym）以及零提示主动清扫（SWE-sweep / SWEeper-Bench）。
- **核心认知跃迁**：代码只是操控数字世界的通用动作空间；越接近“真实开放产物 + 竞争对抗 + 主动发现问题”的活基准，越不容易被单代模型迅速刷爆。

---

## 总结与延伸

### 一、讲者收官立场与全讲核心提炼

回看 John Yang 整讲的深层结构，他用七十年历史与近三年一线亲历讲透了三条互为因果的底层法则：
1. **评测是拉动智能体进化的最大杠杆（The Bigger Knob）**：正是从静态文本相似度（CodeBLEU）转向单元测试执行（HumanEval），再转向终端交互闭环（InterCode）与真实代码库（SWE-bench），才一步步逼出了真正能干活的编程智能体。
2. **脚手架与模型遵循“构建 → 吞噬 → 回归极简”的共生钟摆**：早期模型不适应冷冰冰的裸终端，因此必须借助 SWE-agent ACI（行号编辑 + Linter、汇总搜索、100 行窗口、观测折叠）把解决率撬高近 10 倍；而一旦模型在多样脚手架轨迹上接受强化学习后训练，这些工程习惯就内化进了权重，系统反而回归到 `100` 行纯 Bash（`mini-SWE-agent`）甚至运行时自造工具（`live-SWE-agent`）。
3. **编程智能体的终局不是“修 Bug 工具”，而是“以代码为动作空间的通用智能体”**：随着单 Issue 修复逼近饱和，未来的真正主战场在自主科研、从零构建复杂数字产物、红蓝对抗评测以及无需人类催促的主动发现与修复。

### 二、跨章节综合应用（Capstone）：面向企业级代码库的智能体系统选型与评测审计

> 本题综合串联第 1–6 章的全部核心方法（`pass@k` 无偏统计、有效成本决策、ACI vs. 模型内化权衡、Test-Time Compute 裁判瓶颈、活基准与主动式清扫），请先独立作答再对照参考解答。

某大型云基础设施团队拥有一个包含数百个微服务的混合语言代码库，计划从零搭建内部编程智能体与配套评测体系。工程团队在内部 200 道真实历史故障题上预演了三套部署方案：
- **方案 A（静态工作流 RAG）**：一次性检索 + 生成 `git diff`，单次解决率 `12.00%`，单题 API 均价 \$0.20；
- **方案 B1（`mini-SWE-agent` 极简 Bash 智能体，单轨迹）**：单次独立解决率 `40.00%`，单题 API 均价 \$0.80；
- **方案 B5（`mini-SWE-agent` + Best-of-5 测试时扩展）**：并行跑 $K = 5$ 条独立 rollout（单题总价 \$4.00），再用自动生成的复现测试与 LLM 裁判从候选中挑 1 份提交；已知在“至少存在 1 条真解”的条件下，裁判成功挑中真解的条件精确率为 $q_5 = 0.85$。

请依次完成四项决策与审计任务：
1. **三方案效用与有效成本精算（串接第 3、4、5 章）**：
   分别计算方案 A、B1、B5 的最终有效解决率（对 B5 须先求理论上限 $\text{Oracle pass@}5 = 1 - (1-0.40)^5$ 再乘以 $q_5$）以及**每解决 1 道故障的有效成本（`$/resolved`）**。若公司单次线上故障的人工排查成本高达 \$80，你会优先落地哪套方案？说明理由。
2. **小样本 `pass@2` 评测偏差纠偏（串接第 3 章）**：
   评测团队在某道高难新题上对新模型采样了 $n = 6$ 次，通过了 $c = 2$ 次。工程师直接套用 $1 - (1 - 2/6)^2$ 向上级汇报 `pass@2`。请分别算出该朴素插件值与 HumanEval 超几何无偏估计值（精确到百分位后两位），指出差值方向与背后统计原理。
3. **脚手架投资与轨迹诊断（串接第 4、5 章）**：
   团队中一位资深工程师提议花 6 个月给最新强模型重写一套包含 45 个定制命令的重型 ACI 脚手架（模仿 2024 年初代 SWE-agent）。结合“模型吞噬脚手架”、`mini-SWE-agent` / `live-SWE-agent` 与 SWE-agent Figure 8 轨迹分析，你会如何说服他调整研发重心？
4. **下一代企业内评演进蓝图（串接第 6 章）**：
   当该团队半年后把现有 200 道历史故障题刷到 `90%+` 逼近饱和时，请借鉴第 6 章的三大前沿思想（去污染滚动采集、从零建仓/行为等价、主动式清扫），设计一套不会迅速过时的 2.0 内评体系。

#### 参考解答（Capstone）

1. **三方案有效解决率与成本精算**：
   - **方案 A（工作流 RAG）**：有效解决率 `12.00%`，单题成本 \$0.20，每解决 1 题有效成本 $\$0.20 / 0.12 = \mathbf{\$1.67}$；
   - **方案 B1（`mini-SWE-agent` 单轨迹）**：有效解决率 `40.00%`，单题成本 \$0.80，每解决 1 题有效成本 $\$0.80 / 0.40 = \mathbf{\$2.00}$；
   - **方案 B5（`mini-SWE-agent` Best-of-5）**：
     - 理论上限：$\text{Oracle pass@}5 = 1 - (1 - 0.40)^5 = 1 - 0.60^5 = 1 - 0.07776 = \mathbf{92.22\%}$；
     - 实际有效解决率：$\text{Eff@}5 = 92.224\% \times 0.85 \approx \mathbf{78.39\%}$；
     - 单题成本 \$4.00，每解决 1 题有效成本 $\$4.00 / 0.7839 \approx \mathbf{\$5.10}$。
   - **商业落地决策**：优先落地 **方案 B5**（或采用“先跑 B1，失败再自动扩容至 B5”的级联路由！）。虽然方案 A 的单题有效成本最低（\$1.67），但它在 `88%` 的故障上失败，把绝大多数 \$80/次的高昂人工排查费留给了工程师；而方案 B5 虽然每解决 1 题花 \$5.10，却把自动解决率从 `12%` 拉到 `78.39%`，每多解决 1 道题就净省约 \$75 人工成本，整体投资回报率碾压 A 与 B1！
2. **`pass@2`（$n=6, c=2$）插件 vs. 无偏对比**：
   - 朴素插件值：$1 - (1 - 2/6)^2 = 1 - (2/3)^2 = 1 - 4/9 = 5/9 \approx \mathbf{55.56\%}$；
   - 超几何无偏估计值：$1 - \frac{\binom{6-2}{2}}{\binom{6}{2}} = 1 - \frac{\binom{4}{2}}{\binom{6}{2}} = 1 - \frac{6}{15} = \frac{9}{15} = \mathbf{60.00\%}$；
   - 两者相差 **`+4.44` 个百分点**。因为 $g(x) = 1 - (1-x)^2$ 是严格凹函数，由 Jensen 不等式知朴素插件估计量系统性负偏（低估真实 `pass@2`），在小样本 $n=6$ 下偏差尤为显著，必须使用 HumanEval 超几何无偏公式。
3. **脚手架研发重心重定向论据**：
   - ① **避免重复造会被吞噬的轮子**：现代跨脚手架后训练强模型已内化了 `wc`/`head`/`tail` 切片阅读与编辑能力，如 `mini-SWE-agent` 所示 100 行纯 Bash 循环即可发挥极高水平，甚至如 `live-SWE-agent` 允许模型按需在线合成专用脚本，花半年手写 45 个重型工具极易在下一代模型发布后迅速报废；
   - ② **对准真正的瓶颈投资**：把这 6 个月精力转向**容器化隔离复现环境 + 高精确率自动验证器（抬高 $q_5$）+ 规模化轨迹与失败模式监控**（参照 Figure 8 持续定位 `Incorrect Implementation` 与定位失败主因，并将干净的成功/失败轨迹反哺企业代码库领域后训练）。
4. **防饱和的 2.0 企业内评体系**：
   - **去污染实时滚动池（仿 `SWE-rebench` / `SWE-bench Goes Live!`）**：每月自动从企业最新合并的真实 Issue–PR 流水中抽取尚未进入任何微调集的新故障补充进评测池，并实行类似 Terminal-Bench 的版本化管理；
   - **超越单补丁的端到端行为重构（仿 `ProgramBench` / `Terminal-Bench 4.0`）**：纳入“按新 PRD 从零搭建微服务模块”与“遗留服务跨语言重写并验证外部接口行为等价性”的长程大产物任务；
   - **主动式全仓清扫（仿 `SWE-sweep` / `SWEeper-Bench`）**：定期在不提供任何故障单提示的前提下，让 Agent 巡检最新主分支与预发布环境，考察其自主发现隐藏边界缺陷、性能退化与安全漏洞（仿 `CyberGym` PoC 验证）并提交最小修复补丁的能力。

### 三、高频概念与易混点速查表

| 概念 / 术语 | 首次用来解决或刻画的问题 | 最易混淆的对象 | 正文定位 |
| --- | --- | --- | --- |
| **Coding Agent 形式化定义** | 把五花八门的商业产品抽象为“ReAct + 终端 + Bash” | 把商业 IDE 插件、界面按钮与智能体核心循环混为一谈 | [§1.2](#1.2%20从%20ReAct%20抽象循环到终端实例化定义) |
| **Deductive vs. Inductive Synthesis** | 区分“基于形式证明的构造即正确”与“基于有限示例的搜索” | 误以为示例足够多就能替代航天级形式验证 | [§2.2](#2.2%20%5B1960s–1980s%5D%20程序合成双路线：演绎（Deductive）vs.%20归纳（Inductive）) |
| **Program Induction vs. Synthesis** | 区分“神经网络直接充当解释器运行（NPI）”与“生成显式源码（DeepCoder）” | 把两种早期神经方法统称为代码生成 | [§2.3](#2.3%20%5B2010s%5D%20范式转折：“软件的自然性”与早期神经代码双路线) |
| **FIM vs. Causal LM** | 区分“同时利用前后双侧上下文填空”与“仅看上文从左到右续写” | 误以为代码编辑只需普通单向续写模型 | [§2.4](#2.4%20%5B2018–2020%5D%20早期神经代码模型与静态相似度指标%20CodeBLEU) |
| **CodeBLEU vs. Unit Tests** | 区分静态表层/语法相似度与基于执行的真实功能验证 | 误以为高 BLEU 分数代表代码能正确运行（参见 `factorial` 反例） | [§2.4–3.1](#3.1%20观察一：代码相似度并不重要%20→%20HumanEval%20与%20pass@k) |
| **Outcome vs. Process Rewards** | 区分“按最终环境/数据库状态打分”与“按中间轨迹步骤打分” | 误以为加越多过程细则越稳健（强 RL 下极易诱发刷分劫持） | [§3.2](#课堂%20Q%26A%20实录（音频降噪直听还原）：多轮交互智能体的奖励设计（Process%20vs.%20Outcome%20Rewards%20与%20τ-bench）) |
| **单次 RAG vs. 交互式 Agent** | 区分“一次性检索并直接吐 `git diff`”与“在终端多轮探索修补” | 误把含检索工具的多轮 Agent（如 HW1）当成静态单次 RAG | [§4.2](#4.2%20从单次%20RAG%20基线到裸终端的崩溃) |
| **ACI 与“模型吞噬脚手架”** | 解释为何早期必须建重型编辑/Linter/窗口工具，后期却回归百行纯 Bash | 误以为“回归极简”否定 ACI 历史价值（实为后训练内化了 ACI 习惯） | [§4.3–5.3](#5.3%20极简回归：“模型吞噬脚手架”、Claude%20Code%20源码剖析与%20mini/live-SWE-agent) |
| **Workflow vs. Agent-based** | 区分“人类硬编码固定阶段流水线（AutoCodeRover/Agentless）”与“模型掌舵 ReAct” | 忽视 Agentless 在低成本与传统 PL/AST 结构抽取上的工程遗产 | [§5.1](#5.1%202024–2025%20年中的两条路线之争与全面合流) |
| **`mini-SWE-agent` vs. `live-SWE-agent`** | 区分“100 行纯 Bash 极简循环”与“运行时自主合成并注册自定义工具” | 误以为极简脚手架意味着不能拥有复杂专用工具（模型可现写现用） | [§5.3](#5.3%20极简回归：“模型吞噬脚手架”、Claude%20Code%20源码剖析与%20mini/live-SWE-agent) |
| **活基准与主动式清扫** | 区分“持续版本化更新 + 代码即通用动作空间”与“零提示自主发现修 Bug” | 误以为 SWE-bench 逼近饱和就意味着编程评测已无研究空间 | [§6.2](#6.2%202024–2026%20五大前沿评测谱系全景) |

### 四、核心参考文献清单（均据本讲课件核验）

- **基础范式与历史脉络**：Yao et al. (2023, *ReAct*); Sumers et al. (2023, *CoALA*); Summers (1977, *THESYS*); Manna & Waldinger (TOPLAS 1980); Weimer et al. (ICSE 2009, *GenProg*); Hindle et al. (ICSE 2012, *On the Naturalness of Software*); Reed & de Freitas (ICLR 2016, *NPI*); Balog et al. (ICLR 2017, *DeepCoder*); Alon et al. (2018, *code2vec*); Lin et al. (2018, *NL2Bash*); Feng et al. (2020, *CodeBERT*); Fried et al. (Meta, *InCoder / FIM*); Ren et al. (2020, *CodeBLEU*).
- **评测演进（上）**：Chen et al. (2021, *Codex / HumanEval*); Hendrycks et al. (2021, *APPS*); Yang, Prabhakar, Narasimhan & Yao (2023, *InterCode*); Yao et al. (*τ-bench*); Jimenez, Yang, Wettig et al. (2023/2024, *SWE-bench*).
- **智能体脚手架、工作流与极简演化**：Yang et al. (2024, *SWE-agent*); Zhang et al. (2024, *AutoCodeRover*); Wang et al. (2024, *OpenHands*); Xia, Deng, Dunn & Zhang (2024, *Agentless*); Antoniades et al. (2024, *SWE-Search*); Juravsky, Brown, Mirhoseini et al. (*CodeMonkeys*); Lieret et al. (2025, *mini-SWE-agent*); Xia et al. (2025, *live-SWE-agent*).
- **前沿评测（下）**：Merrill, Shaw, Carlini et al. (*Terminal-Bench 1.0–4.0*); Chan et al. (2024, *MLE-bench*); Starace et al. (2025, *PaperBench*); Rank et al. (2026, *PostTrainBench*); Zhao et al. (2024, *Commit0*); Ding et al. (2025, *NL2Repo-Bench*); Yang et al. (2026, *ProgramBench*); Zhang et al. (2025, *CyBench*); Wang et al. (2025, *CyberGym*); Lieret, Yang et al. (*SWE-sweep*); *SWEeper-Bench*.

### 五、课程项目延伸思考与双课衔接

- **项目自测（`pytest` 失败反馈闭环设计）**：若你在类似 OpsGuard 的代码修复工具中改完文件后运行 `pytest` 报错，回传给下一轮推理的观测不应只丢一句模糊的“测试失败”，而应结构化附带：① 本次修改的 `git diff` 差异片段；② 执行的测试命令、失败用例名、最小失败输入及预期值 vs. 实际值断言；③ 进程退出码与报错类型（先区分测试收集失败、环境依赖异常与业务逻辑断言失败，再决定修环境还是继续改代码）。
- **跨课对读**：与 CMU 11-768 [L07 计算机操作](../../CMU%2011-768/L07-计算机操作/note.md)、[L15 编排与监控](../../CMU%2011-768/L15-编排与监控/note.md) 及 [[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测#工具与工作流|飞书 · 工具与工作流]] 对照，将本讲的终端 ACI 与轨迹监控和前序课程的编排架构打通。
