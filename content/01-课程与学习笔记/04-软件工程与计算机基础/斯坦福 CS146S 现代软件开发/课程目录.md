# CS146S The Modern Software Developer

Stanford University · Fall 2026 · 中文学习笔记。资料核对日期 2026-12-11（北京时间）。

**秋季班的官方课程日程已走完。** 12 月 1 日、3 日两讲已有正式课件，12 月 10 日为期末项目截止日，项目展原定斯坦福当地 19:00–22:00。课程组预告了学生项目，公开材料目前能核实活动安排和教师预告。课程官网仍列 3 份课堂逐字稿，官方仓库最新为第 6 份作业。 [课程主页](https://themodernsoftware.dev/) · [官方日历](https://docs.google.com/document/d/1W11sWBigWIsi9wVIhhFx3wajIEnP0Qfb-ei8Ecf5VKU/edit?usp=sharing) · [教师展演预告](https://x.com/mihail_eric/status/2127829378617020738) · [作业仓库](https://github.com/mihail911/modern-software-dev-assignments/tree/f4f9d18834e1cd2f6d011c8931cf2ad50bcb0079)

## 每周学习笔记

| 周次 | 笔记 | 上课时间（斯坦福当地） | 笔记所用的资料 |
|---|---|---|---|
| 01 | [Coding Agent 的内部机制](%E6%AF%8F%E5%91%A8%E7%AC%94%E8%AE%B0/01%20Coding%20Agent%20%E7%9A%84%E5%86%85%E9%83%A8%E6%9C%BA%E5%88%B6.md) | 9 月 22 日、24 日 | 两讲正式课件、9 月 24 日官方逐字稿、A1。第 1 周另附 2025 年讲师演示。 |
| 02 | [上下文工程与 MCP](%E6%AF%8F%E5%91%A8%E7%AC%94%E8%AE%B0/02%20%E4%B8%8A%E4%B8%8B%E6%96%87%E5%B7%A5%E7%A8%8B%E4%B8%8E%20MCP.md) | 9 月 29 日、10 月 1 日 | 两讲正式课件、两份官方逐字稿、指定阅读和 A2。 |
| 03 | [Skills 与常驻 Agent](%E6%AF%8F%E5%91%A8%E7%AC%94%E8%AE%B0/03%20Skills%20%E4%B8%8E%E5%B8%B8%E9%A9%BB%20Agent.md) | 10 月 6 日、8 日 | 10 月 6 日 Skills 课件与 A3，10 月 8 日客座讲义及课堂录像。 |
| 04 | [Agent 与仓库配置](%E6%AF%8F%E5%91%A8%E7%AC%94%E8%AE%B0/04%20Agent%20%E4%B8%8E%E4%BB%93%E5%BA%93%E9%85%8D%E7%BD%AE.md) | 10 月 13 日、15 日 | 10 月 13 日正式课件和 A4。10 月 15 日客座部分参考指定阅读。 |
| 05 | [面向 Agent 的代码库](%E6%AF%8F%E5%91%A8%E7%AC%94%E8%AE%B0/05%20%E9%9D%A2%E5%90%91%20Agent%20%E7%9A%84%E4%BB%A3%E7%A0%81%E5%BA%93.md) | 10 月 20 日、22 日 | 10 月 20 日主讲与 10 月 22 日 Eno Reyes 正式课件，以及 A4/A5。 |
| 06 | [Agent 代码审查](%E6%AF%8F%E5%91%A8%E7%AC%94%E8%AE%B0/06%20Agent%20%E4%BB%A3%E7%A0%81%E5%AE%A1%E6%9F%A5.md) | 10 月 27 日、29 日 | 10 月 27 日正式课件。10 月 29 日客座部分参考指定工程阅读。 |
| 07 | [安全与权限边界](%E6%AF%8F%E5%91%A8%E7%AC%94%E8%AE%B0/07%20%E5%AE%89%E5%85%A8%E4%B8%8E%E6%9D%83%E9%99%90%E8%BE%B9%E7%95%8C.md) | 11 月 5 日 | 11 月 5 日 Isaac Evans 正式课件与教师摘要。11 月 3 日停课。 |
| 08 | [后台 Agent](%E6%AF%8F%E5%91%A8%E7%AC%94%E8%AE%B0/08%20%E5%90%8E%E5%8F%B0%20Agent.md) | 11 月 10 日、12 日 | 11 月 10 日正式课件、11 月 12 日 Rajesh Bhatia 客座课件、指定工程阅读。 |
| 09 | [Software Factory](%E6%AF%8F%E5%91%A8%E7%AC%94%E8%AE%B0/09%20Software%20Factory.md) | 11 月 17 日、19 日 | 11 月 17 日正式课件、指定阅读和 A6。11 月 19 日客座部分参考 Replit 的公开工程材料。 |
| 10 | [团队治理与软件判断力](每周笔记/10%20团队治理与软件判断力.md) | 12 月 1 日、3 日 | 两讲正式课件的页码、示例和练习。 |

按周进入正文后，先看对应课堂，再按页打开讲义复核。12 月 11 日补齐第 10 周两讲的课件笔记，并给第 1–9 周补入原始课件中的案例。尚缺可核实的同场资料时，正文会注明公开技术文章或教师摘要所覆盖的范围。

## 可核实的课堂录像

Lee Robinson 的 10 月 8 日客座课《常驻 Agent 的工作原理》有讲者公开视频。YouTube 原片用作身份、封面和来源核对，下载与抽帧使用同场 B 站回放。回放无可下载 CC，按 `bilibili-render-pdf` 和 `youtube-render-pdf` 的流程，用 Whisper 转写并按 B 站时间标注截图。 [讲者原片](https://www.youtube.com/watch?v=L1OBRtfPS34) · [B 站回放](https://www.bilibili.com/video/BV1Kwpg6wEyy/)

- [图文 PDF](课堂录像/常驻Agent的工作原理/note.pdf)
- [Markdown](课堂录像/常驻Agent的工作原理/note.md) · [LaTeX](课堂录像/常驻Agent的工作原理/note.tex) · [截图时间记录](课堂录像/常驻Agent的工作原理/figures/截图来源.json)

第 1 周的指定材料还包括 Mihail Eric 的《约 200 行实现 Coding Agent》。这是讲师于 2025 年发布的配套演示，回放、笔记和第 1 周的链接放在一起方便对照。 [演示 PDF](视频补充/约200行实现CodingAgent/note.pdf) · [Markdown](视频补充/约200行实现CodingAgent/note.md) · [LaTeX](视频补充/约200行实现CodingAgent/note.tex) · [讲师原片](https://www.youtube.com/watch?v=s7ZzkdvCMDY) · [B 站原声回放](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2)

截至 12 月 11 日，仍核实到 10 月 8 日一场同学期公开课堂录像。现有三份官方逐字稿如下。其余笔记把可读的正式课件与指定公开工程材料一起列在开头，新增的课件精读可按页定位。 [9 月 24 日逐字稿](https://themodernsoftware.dev/materials/9-24-26-transcript.txt) · [9 月 29 日逐字稿](https://themodernsoftware.dev/materials/9-29-26-transcript.txt) · [10 月 1 日逐字稿](https://themodernsoftware.dev/materials/10-1-26-transcript.txt)

## 作业与工作应用

作业对照包括 Stanford A1–A6、开源贡献与期末项目里程碑，以及南大 Lab1–Lab3 的公开原题。面向工作，A6 与 Lab2 对应 AIOps 诊断质量和成本实验。A4、A3 对应仓库说明、可复用 Skill 与验收。A2 对应 Agent 后端工具接口。 [两门课的作业与工作应用](两门课的作业与工作应用.md) · [南大课程与实验](https://jyywiki.cn/GSE/2026/) · [南大课程笔记](../生成式软件工程/课程目录.md)
