# Stanford CS329Z 课程目录

[返回双课目录，按主题找 CMU 互补笔记](../课程目录.md)

**主线读法**　想理解工具调用，先看 P01 的执行循环和 P04 的工具接口，再对照 CMU 11-768 L02 检查执行反馈。其他问题可从 [[00-学习路线与求职/03-LLM与Agent/01-并行学习总表#Agent 系统与工程|Agent 自测]] 选读。系统学习可按 [[#模块主线与跨讲依赖导航|下方四条模块主线]] 通读。需要更多失败案例时，从 [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/00-双课总体知识地图|双课总体知识地图]] 跳到对应的 CMU 11-768 讲次。[[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测|飞书大模型研习社]] 供中文速查。

点击讲名阅读图文笔记，点「课件」查阅原版。自测先独立作答，再对照参考解答。最后用综合题检验能否迁移到不同场景。

表中 P 编号沿用 B 站分集。Stanford 的 Lecture 编号会跳过客座与对谈，例如 P15 在 Stanford 录像中是 Lecture 13，P19 是 Lecture 16，配套课件分别为 lecture15.pdf 和 lecture19.pdf。

[Stanford 官网日程](https://cs329z.stanford.edu/) · [B 站合集](https://www.bilibili.com/video/BV19oWg67EKK/) · [[00-学习路线与求职/03-LLM与Agent/04-Agent系统与工程#从一个问题开始|我的 Agent 学习路线]]

## 已有录像的 19 节课

| 分 P | 斯坦福上课日期 | 中文课堂笔记 | 这讲要学会什么 |
| --- | --- | --- | --- |
| [P01](https://www.bilibili.com/video/BV19oWg67EKK/?p=1) | 09-23 | [智能体系统导论](01-智能体系统导论/note.md) · [课件](https://web.stanford.edu/class/cs329z/slides/lecture01.pdf) | Agent 的组成、控制循环、数据与评测 |
| [P02](https://www.bilibili.com/video/BV19oWg67EKK/?p=2) | 09-28 | [大模型与上下文工程](02-大模型与上下文工程/note.md) · [课件](https://web.stanford.edu/class/cs329z/slides/lecture02.pdf) | 推理、结构化输出和上下文取舍 |
| [P03](https://www.bilibili.com/video/BV19oWg67EKK/?p=3) | 09-30 | [检索增强生成](03-检索增强生成/note.md) · [课件](https://web.stanford.edu/class/cs329z/slides/lecture03.pdf) | 索引、召回、重排、引用和失败定位 |
| [P04](https://www.bilibili.com/video/BV19oWg67EKK/?p=4) | 10-05 | [工具调用与 MCP](04-工具调用与%20MCP/note.md) · [课件](https://web.stanford.edu/class/cs329z/slides/lecture04.pdf) | 函数调用的运行链、MCP、工具评测 |
| [P05](https://www.bilibili.com/video/BV19oWg67EKK/?p=5) | 10-07 | [框架与编排](05-框架与编排/note.md) · [课件](https://web.stanford.edu/class/cs329z/slides/lecture05.pdf) | DSPy、LangGraph、持久执行 |
| [P06](https://www.bilibili.com/video/BV19oWg67EKK/?p=6) | 10-12 | [智能体设计模式](06-智能体设计模式/note.md) · [课件](https://web.stanford.edu/class/cs329z/slides/lecture06.pdf) | 固定工作流、ReAct、CodeAct、上下文隔离 |
| [P07](https://www.bilibili.com/video/BV19oWg67EKK/?p=7) | 10-14 | [智能体记忆架构](07-智能体记忆架构/note.md) · [课件](https://web.stanford.edu/class/cs329z/slides/lecture07.pdf) | 不同记忆类型、写入、检索与维护 |
| [P08](https://www.bilibili.com/video/BV19oWg67EKK/?p=8) | 10-19 | [多智能体系统](08-多智能体系统/note.md) · [课件](https://web.stanford.edu/class/cs329z/slides/lecture08.pdf) | 编排、通信、分工与成本 |
| [P09](https://www.bilibili.com/video/BV19oWg67EKK/?p=9) | 10-21 | [提示词与权重优化](09-提示词与权重优化/note.md) · [课件](https://web.stanford.edu/class/cs329z/slides/lecture09.pdf) | 上下文优化、GEPA、SFT 与 RL 的选择 |
| [P10](https://www.bilibili.com/video/BV19oWg67EKK/?p=10) | 10-26 | [Terminal-Bench 客座课](10-Terminal-Bench%20客座课/note.md) · [课件](https://web.stanford.edu/class/cs329z/slides/lecture10.pdf) | 任务环境、验证器和 Harbor |
| [P11](https://www.bilibili.com/video/BV19oWg67EKK/?p=11) | 10-28 | [智能体需要什么数据](11-智能体需要什么数据/note.md) · [课件](https://web.stanford.edu/class/cs329z/slides/lecture11.pdf) | 示范、轨迹、交互环境、验证反馈 |
| [P12](https://www.bilibili.com/video/BV19oWg67EKK/?p=12) | 11-02 | [数据筛选与质量](12-数据筛选与质量/note.md) · [课件](https://web.stanford.edu/class/cs329z/slides/lecture12.pdf) | 有效性、可学性、筛选与标注 |
| [P13](https://www.bilibili.com/video/BV19oWg67EKK/?p=13) | 11-04 | [智能体评测与基准设计](13-智能体评测与基准设计/note.md) · [课件](https://web.stanford.edu/class/cs329z/slides/lecture13.pdf) | 请求、环境、停止条件和评分器 |
| [P14](https://www.bilibili.com/video/BV19oWg67EKK/?p=14) | 11-09 | [吴恩达对谈](14-吴恩达对谈/note.md) | 吴恩达与 Diyi Yang 谈 Agent 工程 |
| [P15](https://www.bilibili.com/video/BV19oWg67EKK/?p=15) | 11-11 | [LLM-as-Judge 与评测基础设施](15-LLM-as-Judge%20与评测基础设施/note.md) · [课件](https://web.stanford.edu/class/cs329z/slides/lecture15.pdf) | 评分器、偏差与校准、pass@k 和 pass^k |
| [P16](https://www.bilibili.com/video/BV19oWg67EKK/?p=16) | 11-16 | [SWE-bench 客座课](16-SWE-bench%20客座课/note.md) | 真实修复任务、验收与基准演进 |
| [P17](https://www.bilibili.com/video/BV19oWg67EKK/?p=17) | 11-18 | [Agent 安全与防护](17-Agent%20安全与防护/note.md) · [课件](https://web.stanford.edu/class/cs329z/slides/lecture17.pdf) | 信任边界、隐私、权限与防护 |
| [P18](https://www.bilibili.com/video/BV19oWg67EKK/?p=18) | 11-30 | [编程 Agent](18-编程%20Agent/note.md) · [课件](https://web.stanford.edu/class/cs329z/slides/lecture18.pdf) | 编码代理接口、测试反馈、系统与评测 |
| [P19](https://www.bilibili.com/video/BV19oWg67EKK/?p=19) | 12-02 | [主动式 Agent](19-主动式%20Agent/note.md) · [课件](https://web.stanford.edu/class/cs329z/slides/lecture19.pdf) | 用户模型、下一动作预测与触发边界 |

Stanford 日程还列出 12 月 9 日的 Final Project Demo Day。截至核对日，日程没有为它附上公开录像。

## 模块主线与跨讲依赖导航

全课 19 讲按四条主线递进，便于按依赖复习或跨讲对照：

1. **底座能力与交互回路（P01–P04）**：[P01 导论](01-智能体系统导论/note.md) 建立智能体 6 组件与级联失败直觉 → [P02 上下文工程](02-大模型与上下文工程/note.md) 解析解码、KV Cache 与长上下文 → [P03 RAG](03-检索增强生成/note.md) 与 [P04 工具调用与 MCP](04-工具调用与%20MCP/note.md) 打通外部知识与可执行动作。
2. **系统编排、记忆与优化（P05–P09）**：[P05 框架与编排](05-框架与编排/note.md) 与 [P06 设计模式](06-智能体设计模式/note.md) 拆解工作流、ReAct/CodeAct 与持久执行 → [P07 记忆架构](07-智能体记忆架构/note.md) 与 [P08 多智能体系统](08-多智能体系统/note.md) 扩展到跨会话状态与协作拓扑 → [P09 提示词与权重优化](09-提示词与权重优化/note.md) 统一对比 GEPA、SFT、GRPO 与 OPD 成本收益。
3. **数据、环境与评测基础设施（P10–P16）**：[P10 Terminal-Bench](10-Terminal-Bench%20客座课/note.md) 与 [P16 SWE-bench](16-SWE-bench%20客座课/note.md) 深入真实容器与软件工程验证器 → [P11 轨迹数据](11-智能体需要什么数据/note.md) 与 [P12 数据筛选](12-数据筛选与质量/note.md) 聚焦可学性与防作弊过滤 → [P13 基准设计](13-智能体评测与基准设计/note.md)、[P14 吴恩达对谈](14-吴恩达对谈/note.md) 与 [P15 LLM-as-Judge](15-LLM-as-Judge%20与评测基础设施/note.md) 系统构建误差分析、偏差校准与 `pass@k` / `pass^k` 统计评测。
4. **安全治理与垂直系统总装（P17–P19）**：[P17 Agent 安全与防护](17-Agent%20安全与防护/note.md) 建立提示注入、权限隔离与数据流防线 → [P18 编程 Agent](18-编程%20Agent/note.md) 剖析真实仓库自治修复与终端脚手架 → [P19 主动式 Agent](19-主动式%20Agent/note.md) 串联感知唤醒、GUM 用户建模、LongNAP 预测、Coco 双智能体与端侧隐私系统栈，收束全课。

## 笔记怎么用

全套 19 讲均基于 B 站原片、本地转写与原始音轨复听及逐状态零字幕高清原帧独立重制，并完成数学/系统复算与独立盲审验收。每讲包含：
- **页首导航与导读**：保留 B 站分集链接、Stanford 公开视频/讲义、CMU 对读与飞书锚点，并列出本讲先修知识与首次补齐的工程前提。
- **正文图文与精准跳转**：每张教学截图紧跟对应的原片时间区间链接与读图结论；课堂问答、讲者口误与原课件笔误均标明核验依据与勘误说明。
- **分章自测与跨章综合应用**：各实质章节末均提供需独立推理/计算的“自测”与“参考解答”，全讲末提供串联多章机制的跨章综合应用与高频术语速查表。

P14 吴恩达对谈和 P16 SWE-bench 客座课在 Stanford 日程里没有单独的课件 PDF，配图全部取自原课堂录像。
