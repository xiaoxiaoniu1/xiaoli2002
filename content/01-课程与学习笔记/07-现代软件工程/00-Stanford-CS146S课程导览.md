# CS146S The Modern Software Developer

Stanford University · Fall 2026 · 中文学习笔记。资料核对日期 2026-12-23（北京时间）。

**本期共 10 个教学周、19 次授课。** 11 月 3 日停课，12 月 3 日为最后一讲。第 11 周只有期末项目提交与展演安排。教师在[12 月 21 日（斯坦福当地）的公告](https://x.com/mihail_eric/status/2135127481699205304)中说明讲义与阅读已上线。官网仍以 2026 秋季班为当前版本，未发现新增授课或第 7 份作业。 [课程主页](https://themodernsoftware.dev/) · [官方日历](https://docs.google.com/document/d/1W11sWBigWIsi9wVIhhFx3wajIEnP0Qfb-ei8Ecf5VKU/edit?usp=sharing) · [教师展演预告](https://x.com/mihail_eric/status/2127829378617020738) · [作业仓库](https://github.com/mihail911/modern-software-dev-assignments/tree/f4f9d18834e1cd2f6d011c8931cf2ad50bcb0079)

## 从哪里继续学

- **上次已经读到第 10 周**，直接看[期末项目与开源贡献](每周笔记/11%20期末项目与开源贡献.md)。用 CacheLens、ComputeQuote 和 Playmur 的材料判断哪些改进有证据，哪些还需要验证。
- **想把方法用在 Agent 后端**，从第 1、2 周的六份提示词和六个 Skill 入手，第 3 周做有无 Skill 的对照。第 4 周用一次真实的会话恢复故障练回归测试。
- **想做 AIOps 评测**，先看第 6 周怎样隔离历史答案，再看第 8 周的迟到结果、第 9 周 A6 计分和并行成本，最后用第 10 周的设计练习审一遍方案。

**材料覆盖。** 16 次授课已有对应课件或讲者幻灯，另有两次可按教师复盘学习，分别是 Boris Cherny 和 Michele Catasta。剩余一次是 Silas Alberti，现阶段仅核实到教师和讲者预告，已在第 6 周把团队研究标成课外阅读。其中 15 场的课件在官网课表内，Isaac Evans 的幻灯由授课教师另行分享。逐字稿和录像与部分课件对应同一讲。

## 每周学习笔记

| 周次 | 笔记 | 上课时间（斯坦福当地） | 笔记所用的资料 |
|---|---|---|---|
| 01 | [Coding Agent 的内部机制](%E6%AF%8F%E5%91%A8%E7%AC%94%E8%AE%B0/01%20Coding%20Agent%20%E7%9A%84%E5%86%85%E9%83%A8%E6%9C%BA%E5%88%B6.md) | 9 月 22 日、24 日 | 两讲课件、9 月 24 日逐字稿、六份提示词文件与 A1。另附 2025 年讲师演示。 |
| 02 | [上下文工程与 MCP](%E6%AF%8F%E5%91%A8%E7%AC%94%E8%AE%B0/02%20%E4%B8%8A%E4%B8%8B%E6%96%87%E5%B7%A5%E7%A8%8B%E4%B8%8E%20MCP.md) | 9 月 29 日、10 月 1 日 | 两讲课件和逐字稿、六个 Skill 原件、账单跨页验证与 A2。 |
| 03 | [Skills 与常驻 Agent](%E6%AF%8F%E5%91%A8%E7%AC%94%E8%AE%B0/03%20Skills%20%E4%B8%8E%E5%B8%B8%E9%A9%BB%20Agent.md) | 10 月 6 日、8 日 | Skills 讲义与教师复盘、A3 对照练习，Lee Robinson 客座讲义及录像。 |
| 04 | [Agent 与仓库配置](%E6%AF%8F%E5%91%A8%E7%AC%94%E8%AE%B0/04%20Agent%20%E4%B8%8E%E4%BB%93%E5%BA%93%E9%85%8D%E7%BD%AE.md) | 10 月 13 日、15 日 | 主讲课件和 A4，Boris Cherny 客座的教师回顾、讲者新文与故障复盘。 |
| 05 | [面向 Agent 的代码库](%E6%AF%8F%E5%91%A8%E7%AC%94%E8%AE%B0/05%20%E9%9D%A2%E5%90%91%20Agent%20%E7%9A%84%E4%BB%A3%E7%A0%81%E5%BA%93.md) | 10 月 20 日、22 日 | 两讲课件、Eno Reyes 客座的教师回顾、快检查算例与 A4/A5。 |
| 06 | [Agent 代码审查](%E6%AF%8F%E5%91%A8%E7%AC%94%E8%AE%B0/06%20Agent%20%E4%BB%A3%E7%A0%81%E5%AE%A1%E6%9F%A5.md) | 10 月 27 日、29 日 | 主讲课件与指定阅读，Silas Alberti 客座预告，另附 FrontierCode 盲评练习。 |
| 07 | [安全与权限边界](%E6%AF%8F%E5%91%A8%E7%AC%94%E8%AE%B0/07%20%E5%AE%89%E5%85%A8%E4%B8%8E%E6%9D%83%E9%99%90%E8%BE%B9%E7%95%8C.md) | 11 月 5 日 | 11 月 5 日 Isaac Evans 正式课件与教师摘要。11 月 3 日停课。 |
| 08 | [后台 Agent](%E6%AF%8F%E5%91%A8%E7%AC%94%E8%AE%B0/08%20%E5%90%8E%E5%8F%B0%20Agent.md) | 11 月 10 日、12 日 | 主讲课件、Rajesh Bhatia 客座幻灯与教师复盘、任务 41 时序练习。 |
| 09 | [Software Factory](%E6%AF%8F%E5%91%A8%E7%AC%94%E8%AE%B0/09%20Software%20Factory.md) | 11 月 17 日、19 日 | 主讲课件、Michele Catasta 课堂对谈复盘、Replit 实测对照和 A6 手算题。 |
| 10 | [团队治理与软件判断力](每周笔记/10%20团队治理与软件判断力.md) | 12 月 1 日、3 日 | 两讲正式课件、软件判断力的教师复盘、投入回报阅读与 ID 迁移练习。 |
| 11 · 期末 | [期末项目与开源贡献](每周笔记/11%20期末项目与开源贡献.md) | 12 月 10 日 | 项目考核与开源规则、三份学生项目材料、OpsGuard 综合练习。 |

课件页码与课堂时间分别对应原始幻灯和逐字稿。学生项目的结果来自作者报告，所有自拟练习独立标明。目录链接进入第 10 周正式稿，旧预习稿保留供对照。

## 可核实的课堂录像

Lee Robinson 的 10 月 8 日客座课《常驻 Agent 的工作原理》有讲者公开视频。YouTube 原片用作身份、封面和来源核对，下载与抽帧使用同场 B 站回放。回放无可下载 CC，按 `bilibili-render-pdf` 和 `youtube-render-pdf` 的流程，用 Whisper 转写并按 B 站时间标注截图。 [讲者原片](https://www.youtube.com/watch?v=L1OBRtfPS34) · [B 站回放](https://www.bilibili.com/video/BV1Kwpg6wEyy/)

- [图文 PDF](课堂录像/常驻Agent的工作原理/note.pdf)
- [Markdown](课堂录像/常驻Agent的工作原理/note.md) · [LaTeX](课堂录像/常驻Agent的工作原理/note.tex) · [截图时间记录](课堂录像/常驻Agent的工作原理/figures/截图来源.json)

第 1 周的指定材料还包括 Mihail Eric 的《约 200 行实现 Coding Agent》。这是讲师于 2025 年发布的配套演示，回放、笔记和第 1 周的链接放在一起方便对照。 [演示 PDF](视频补充/约200行实现CodingAgent/note.pdf) · [Markdown](视频补充/约200行实现CodingAgent/note.md) · [LaTeX](视频补充/约200行实现CodingAgent/note.tex) · [讲师原片](https://www.youtube.com/watch?v=s7ZzkdvCMDY) · [B 站原声回放](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2)

本次检索 YouTube 和 B 站后，能核实的本学期公开同场录像仍只有 10 月 8 日这一场。配音版和转载按原课去重，中文讲解与其他学期材料另计。官网列有三份逐字稿。 [9 月 24 日逐字稿](https://themodernsoftware.dev/materials/9-24-26-transcript.txt) · [9 月 29 日逐字稿](https://themodernsoftware.dev/materials/9-29-26-transcript.txt) · [10 月 1 日逐字稿](https://themodernsoftware.dev/materials/10-1-26-transcript.txt)

## 作业与工作应用

作业对照包括 Stanford A1–A6、开源贡献与期末项目里程碑，以及南大 Lab1–Lab3 的公开原题。面向工作，A6 与 Lab2 对应 AIOps 诊断质量和成本实验。A4、A3 对应仓库说明、可复用 Skill 与验收。A2 对应 Agent 后端工具接口。 [两门课的作业与工作应用](两门课的作业与工作应用.md) · [南大课程与实验](https://jyywiki.cn/GSE/2026/) · [南大课程笔记](../生成式软件工程/课程目录.md)
