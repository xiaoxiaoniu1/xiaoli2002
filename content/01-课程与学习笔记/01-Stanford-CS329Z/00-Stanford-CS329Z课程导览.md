# Stanford CS329Z 课程目录

[返回双课目录，按主题找 CMU 互补笔记](../课程目录.md)

**选查方式**　先在 [[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测|飞书知识地图]] 选主题。需要课堂案例时，点 [[01-课程与知识笔记/LLM/Agent/CS329Z × CMU 11-768/00-双课总体知识地图|双课总体知识地图]] 或下表的讲名，读页首导读。原 PDF 保留原版。

**2026-12-15 图文版**　19 讲的 139 个精读时间段都配了图。点击讲名读笔记，点「课件」打开完整原版，点「PDF」看可按时间跳转的图文笔记。

表中 P 编号沿用 B 站分集。Stanford 的 Lecture 编号会跳过客座与对谈，例如 P15 在 Stanford 录像中是 Lecture 13，P19 是 Lecture 16，配套课件分别为 lecture15.pdf 和 lecture19.pdf。

[Stanford 官网日程](https://cs329z.stanford.edu/) · [B 站合集](https://www.bilibili.com/video/BV19oWg67EKK/) · [[00-学习路线与求职/03-LLM与Agent/04-Agent系统与工程#从一个问题开始|我的 Agent 学习路线]]

## 已有录像的 19 节课

| 分 P | 斯坦福上课日期 | 中文课堂笔记 | 这讲要学会什么 |
| --- | --- | --- | --- |
| [P01](https://www.bilibili.com/video/BV19oWg67EKK/?p=1) | 09-23 | [智能体系统导论](01-智能体系统导论/note.md) · [PDF](01-智能体系统导论/note.pdf) · [课件](01-智能体系统导论/sources/lecture01.pdf) | Agent 的组成、控制循环、数据与评测 |
| [P02](https://www.bilibili.com/video/BV19oWg67EKK/?p=2) | 09-28 | [大模型与上下文工程](02-大模型与上下文工程/note.md) · [PDF](02-大模型与上下文工程/note.pdf) · [课件](02-大模型与上下文工程/sources/lecture02.pdf) | 推理、结构化输出和上下文取舍 |
| [P03](https://www.bilibili.com/video/BV19oWg67EKK/?p=3) | 09-30 | [检索增强生成](03-检索增强生成/note.md) · [PDF](03-检索增强生成/note.pdf) · [课件](03-检索增强生成/sources/lecture03.pdf) | 索引、召回、重排、引用和失败定位 |
| [P04](https://www.bilibili.com/video/BV19oWg67EKK/?p=4) | 10-05 | [工具调用与 MCP](04-工具调用与%20MCP/note.md) · [PDF](04-工具调用与%20MCP/note.pdf) · [课件](04-工具调用与%20MCP/sources/lecture04.pdf) | 函数调用的运行链、MCP、工具评测 |
| [P05](https://www.bilibili.com/video/BV19oWg67EKK/?p=5) | 10-07 | [框架与编排](05-框架与编排/note.md) · [PDF](05-框架与编排/note.pdf) · [课件](05-框架与编排/sources/lecture05.pdf) | DSPy、LangGraph、持久执行 |
| [P06](https://www.bilibili.com/video/BV19oWg67EKK/?p=6) | 10-12 | [智能体设计模式](06-智能体设计模式/note.md) · [PDF](06-智能体设计模式/note.pdf) · [课件](06-智能体设计模式/sources/lecture06.pdf) | 固定工作流、ReAct、CodeAct、上下文隔离 |
| [P07](https://www.bilibili.com/video/BV19oWg67EKK/?p=7) | 10-14 | [智能体记忆架构](07-智能体记忆架构/note.md) · [PDF](07-智能体记忆架构/note.pdf) · [课件](07-智能体记忆架构/sources/lecture07.pdf) | 不同记忆类型、写入、检索与维护 |
| [P08](https://www.bilibili.com/video/BV19oWg67EKK/?p=8) | 10-19 | [多智能体系统](08-多智能体系统/note.md) · [PDF](08-多智能体系统/note.pdf) · [课件](08-多智能体系统/sources/lecture08.pdf) | 编排、通信、分工与成本 |
| [P09](https://www.bilibili.com/video/BV19oWg67EKK/?p=9) | 10-21 | [提示词与权重优化](09-提示词与权重优化/note.md) · [PDF](09-提示词与权重优化/note.pdf) · [课件](09-提示词与权重优化/sources/lecture09.pdf) | 上下文优化、GEPA、SFT 与 RL 的选择 |
| [P10](https://www.bilibili.com/video/BV19oWg67EKK/?p=10) | 10-26 | [Terminal-Bench 客座课](10-Terminal-Bench%20客座课/note.md) · [PDF](10-Terminal-Bench%20客座课/note.pdf) · [课件](10-Terminal-Bench%20客座课/sources/lecture10.pdf) | 任务环境、验证器和 Harbor |
| [P11](https://www.bilibili.com/video/BV19oWg67EKK/?p=11) | 10-28 | [智能体需要什么数据](11-智能体需要什么数据/note.md) · [PDF](11-智能体需要什么数据/note.pdf) · [课件](11-智能体需要什么数据/sources/lecture11.pdf) | 示范、轨迹、交互环境、验证反馈 |
| [P12](https://www.bilibili.com/video/BV19oWg67EKK/?p=12) | 11-02 | [数据筛选与质量](12-数据筛选与质量/note.md) · [PDF](12-数据筛选与质量/note.pdf) · [课件](12-数据筛选与质量/sources/lecture12.pdf) | 有效性、可学性、筛选与标注 |
| [P13](https://www.bilibili.com/video/BV19oWg67EKK/?p=13) | 11-04 | [智能体评测与基准设计](13-智能体评测与基准设计/note.md) · [PDF](13-智能体评测与基准设计/note.pdf) · [课件](13-智能体评测与基准设计/sources/lecture13.pdf) | 请求、环境、停止条件和评分器 |
| [P14](https://www.bilibili.com/video/BV19oWg67EKK/?p=14) | 11-09 | [吴恩达对谈](14-吴恩达对谈/note.md) · [PDF](14-吴恩达对谈/note.pdf) | 吴恩达与 Diyi Yang 谈 Agent 工程 |
| [P15](https://www.bilibili.com/video/BV19oWg67EKK/?p=15) | 11-11 | [LLM-as-Judge 与评测基础设施](15-LLM-as-Judge%20与评测基础设施/note.md) · [PDF](15-LLM-as-Judge%20与评测基础设施/note.pdf) · [课件](15-LLM-as-Judge%20与评测基础设施/sources/lecture15.pdf) | 评分器、偏差与校准、pass@k 和 pass^k |
| [P16](https://www.bilibili.com/video/BV19oWg67EKK/?p=16) | 11-16 | [SWE-bench 客座课](16-SWE-bench%20客座课/note.md) · [PDF](16-SWE-bench%20客座课/note.pdf) | 真实修复任务、验收与基准演进 |
| [P17](https://www.bilibili.com/video/BV19oWg67EKK/?p=17) | 11-18 | [Agent 安全与防护](17-Agent%20安全与防护/note.md) · [PDF](17-Agent%20安全与防护/note.pdf) · [课件](17-Agent%20安全与防护/sources/lecture17.pdf) | 信任边界、隐私、权限与防护 |
| [P18](https://www.bilibili.com/video/BV19oWg67EKK/?p=18) | 11-30 | [编程 Agent](18-编程%20Agent/note.md) · [PDF](18-编程%20Agent/note.pdf) · [课件](18-编程%20Agent/sources/lecture18.pdf) | 编码代理接口、测试反馈、系统与评测 |
| [P19](https://www.bilibili.com/video/BV19oWg67EKK/?p=19) | 12-02 | [主动式 Agent](19-主动式%20Agent/note.md) · [PDF](19-主动式%20Agent/note.pdf) · [课件](19-主动式%20Agent/sources/lecture19.pdf) | 用户模型、下一动作预测与触发边界 |

Stanford 日程还列出 12 月 9 日的 Final Project Demo Day。截至核对日，日程没有为它附上公开录像。

## 笔记怎么用

P01–P15 可从笔记顶部跳到「课堂逐段精读」。P16–P19 按课堂顺序展开。每段先看原图和读图提示，再读推导和例子。点图下的「回看本段」从 B 站相应分集的段落起点播放。

17 讲附完整的 Stanford 课件。页码对应 PDF 文件的页序，可能与幻灯片角标不同。「本页画面」定位到该页在录像中出现的一个时刻，跨段引用标为「前文画面」或「后文画面」。P05 现场演示和 P10 课件版式有差异的地方，另附课堂截图链接。

P14 吴恩达对谈和 P16 SWE-bench 客座课在 Stanford 日程里没有单独的课件链接，配图来自课堂录像。每讲保留 note.tex 和所需素材，可重新编译图文笔记。
