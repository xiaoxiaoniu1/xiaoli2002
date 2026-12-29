# Agent 系统与工程（CS329Z × CMU 11-768 主线）

[[00-学习路线与求职/03-LLM与Agent/01-并行学习总表|并行学习总表（唯一进度）]] · [[00-学习路线与求职/03-LLM与Agent/03-LLM原理与多模态|模型与多模态]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/00-双课总体知识地图|双课总体知识地图]] · [[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测|飞书补充速查]] · [[00-学习路线与求职/00-学习导航|总导航]] · [[00-学习路线与求职/04-项目与求职/01-五个项目与知识点对照|实验对照]]

## 十二个主题怎么选

[[#A01 Agent Loop 与 ReAct|执行循环]] → [[#A02 工具调用与 MCP|工具]] → [[#A03 上下文工程|上下文]] → [[#A08 Agent 安全|权限]] → [[#A04 RAG 与检索|检索]] → [[#A05 记忆系统|记忆]] → [[#A06 任务规划与编排|编排]] → [[#A12 Harness Engineering|验证与恢复]] → [[#A09 Agent 评测|评测]] → [[#A10 主动式 Agent|主动提醒]] → [[#A11 Agent 自进化|策略改进]]。[[#A07 多智能体|A07 多智能体]]按需选读。

**先闭卷试一下。** 假设助手只读到了“请求已发出”。先画出执行循环，标出在哪一步可以写“已完成”。工具没有返回时，还缺什么证据？

从正在排查的问题入手。先用 **Stanford CS329Z** 拆开架构、状态和权限，再用 **CMU 11-768** 的案例检验判断。能说清预期行为和一次失败的原因，就可以继续。需要中文图解再查[[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测|飞书「大模型研习社」]]（6.2、6.3、第 11、12 章）。

一次可以只追到一个分支。例如 A06 画清哪些步骤可以并行、哪一步必须审批，就可以停。下次从“写入超时，重试会重复建单吗”继续。能用另一条请求解释完整问题后，再勾选[[00-学习路线与求职/03-LLM与Agent/01-并行学习总表#Agent 系统与工程|总表的对应自测]]。想用自己的记录验证时，再选[[00-学习路线与求职/03-LLM与Agent/01-并行学习总表#项目练习与面试复盘|相关的项目练习]]。

| 想解决的问题 | 直接跳到 | 按问题查讲次 |
| --- | --- | --- |
| 一条消息怎样触发动作？工具返回的是什么？ | [[#A01 Agent Loop 与 ReAct\|A01]] · [[#A02 工具调用与 MCP\|A02]] | CS329Z [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/01-智能体系统导论/note\|P01]] / [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/04-工具调用与 MCP/note\|P04]] × CMU [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L02-工具调用与执行反馈/note\|L02]] |
| 为什么答非所问，为什么会记错？ | [[#A03 上下文工程\|A03]] · [[#A04 RAG 与检索\|A04]] · [[#A05 记忆系统\|A05]] | CS329Z [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/02-大模型与上下文工程/note\|P02]] / [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/03-检索增强生成/note\|P03]] / [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/07-智能体记忆架构/note\|P07]] × CMU [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L03-长上下文与缓存/note\|L03]] / [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L04-记忆与技能/note\|L04]] / [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L10-深度研究与引文核验/note\|L10]]（选） |
| 下一步交给谁，哪里需要人确认？ | [[#A06 任务规划与编排\|A06]] · [[#A07 多智能体\|A07]] · [[#A08 Agent 安全\|A08]] | CS329Z [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/05-框架与编排/note\|P05]] / [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/06-智能体设计模式/note\|P06]] / [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/08-多智能体系统/note\|P08]]（选） / [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/17-Agent 安全与防护/note\|P17]] × CMU [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L05-规划与任务拆解/note\|L05]] / [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L15-编排与监控/note\|L15]]（恢复） / [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L18-多智能体交互/note\|L18]]（选） |
| 任务真的完成了吗，值得打断用户吗？ | [[#A09 Agent 评测\|A09]] · [[#A10 主动式 Agent\|A10]] | CS329Z [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/13-智能体评测与基准设计/note\|P13]] / [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/15-LLM-as-Judge 与评测基础设施/note\|P15]] / [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/19-主动式 Agent/note\|P19]] × CMU [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L19-人机协作与需求验收/note\|L19]]（选） / [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L20-重排序与评审模型/note\|L20]] / [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L22-验证与信任/note\|L22]]（选） |
| 经验怎么复用，改完怎样防止退步？ | [[#A11 Agent 自进化\|A11]] · [[#A12 Harness Engineering\|A12]] | CS329Z [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/05-框架与编排/note#5. Temporal 让流程能续跑，观测让故障能查明\|P05]] / [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/09-提示词与权重优化/note\|P09]] / [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/11-智能体需要什么数据/note\|P11]] / [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/12-数据筛选与质量/note\|P12]] / [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/18-编程 Agent/note\|P18]] × CMU [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L04-记忆与技能/note\|L04]] / [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L08-监督微调与轨迹/note\|L08]]（选） / [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L15-编排与监控/note\|L15]] |

**设计 · Stanford CS329Z（架构与工程设计）**　[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/课程目录|CS329Z 19 讲全目录]]。常用讲次有 [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/02-大模型与上下文工程/note|P02 上下文]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/03-检索增强生成/note|P03 RAG]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/04-工具调用与 MCP/note|P04 工具调用]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/05-框架与编排/note|P05 编排]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/07-智能体记忆架构/note|P07 记忆]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/13-智能体评测与基准设计/note|P13 评测]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/17-Agent 安全与防护/note|P17 安全]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/19-主动式 Agent/note|P19 主动式 Agent]]。

**验证 · CMU 11-768（实证案例与验证）**　[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/课程目录|双课目录与中英录像]]。优先查 [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L02-工具调用与执行反馈/note|L02 工具]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L03-长上下文与缓存/note|L03 上下文]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L04-记忆与技能/note|L04 记忆]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L05-规划与任务拆解/note|L05 规划]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L15-编排与监控/note|L15 监控]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L20-重排序与评审模型/note|L20 评审]]。需要比较权限边界和部署风险时选读 [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L22-验证与信任/note|L22 验证]]。P 为 Stanford 分集，L02–L22 为 CMU 课次（与《LLM 原理与多模态》的 L01–L10 模型主题编号区分）。[CMU 中配与原声合集](https://www.bilibili.com/video/BV1a6Yx62EH4/)

[[#从一个问题开始|工具调用示例]] · [[#按项目问题查两门课|项目与课程长表]] · [[#课程资料|原讲义、视频与代码]]

## 从一个问题开始

**示例**　先读 [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/04-工具调用与 MCP/note|CS329Z P04 工具调用与 MCP]] 理清提议与执行分工，再看 [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L02-工具调用与执行反馈/note#00:08:16｜创建购物车后，模型凭什么说已经办好|CMU L02 工具执行与真实回执]]（中文简述可按需补充 [[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测#工具与工作流|飞书 6.2.2 工具使用]]）。沿 `OmniDesk`（Python 携带 `operation_id` 经 gRPC 回调 Go 创建工单）或 `OpsGuard-Agent` 的一次请求检查参数、实际调用、返回值和最终状态。若只有发出请求的日志而无外部确认回执，能否断定工单已创建或服务已恢复？

如果手上还没有可用环境，先用 [OpsGuard 的成功和超时模拟用例](file://~/Developer/OpsGuard-Agent/tests/test_sdk_runner.py)。打开 `test_success_preserves_terminal_payload_and_stats` 和 `test_timeout_returns_degraded_result`，盖住断言，预测 `raw`、`degraded` 两个字段。可在 [OpsGuard 仓库](file://~/Developer/OpsGuard-Agent) 单跑两例。

```bash
.venv/bin/python -m pytest -q tests/test_sdk_runner.py -k 'success_preserves or timeout_returns'
```

前者返回模拟诊断内容，`degraded` 为 `None`。后者的 `degraded` 为 `timeout`，`raw` 为 `None`。这两例只演示 SDK 如何收尾。实际工具是否执行、服务是否恢复，还要按 A09 查独立证据。

### A01 Agent Loop 与 ReAct

**自测**　“你好呀”和“查资料后帮我提工单”都需要模型反复调用工具吗？谁决定停止？

**主读**　[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/01-智能体系统导论/note|CS329Z P01 智能体系统导论]] · [[00-学习路线与求职/03-LLM与Agent/01-并行学习总表#A01 Agent Loop 与 ReAct|回总表做 A01 自测]]

把执行循环写成有状态的流程时，再查 [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/05-框架与编排/note|P05 框架与编排]]。

**实践与补充**　[[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/01-Agent基础与经典范式/01-从模型调用到Agent循环|s01 最小循环]] · [[01-课程与知识笔记/06-论文精读/04-推理与智能体/11-ReAct/ReAct|ReAct 原论文精读]]；沿 [[02-项目实战笔记/OmniDesk/Part 5-智能客服实现/01-意图识别策略|OmniDesk 意图识别]] 到 [graph.py](file://~/Developer/OmniDesk/ai-python/app/agent/graph.py)，给每个节点写一个输入、动作、观察或结束条件。飞书按需补充：[[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测#工具与工作流|飞书 · 6.2.2 Agent 原理]]。

**验证**　读 [test_three_tier_intent_classifier 与 test_langgraph_react_tool_loop_streaming_deltas_and_citations](file://~/Developer/OmniDesk/ai-python/tests/test_intent_and_agent_graph.py)。前一个模拟用例中“你好呀”命中规则，分类环节不必调用两种外部模型。后一个先发工具请求，再收到可作答信号，最后输出答复。指出哪一步把工具结果送回了下一轮。

**面试追问**　[[01-课程与知识笔记/07-双栈面试八股库/09-Agent架构与Hybrid-RAG面试#1. Workflow、ReAct Loop 与 `LangGraph` 状态图怎么选？为什么不能所有请求都走重型 Agent？|面试 09 第 1 题]]。如果模型重复相同动作，在哪一层限制轮数、时间和成本？拿一个适合固定流程的反例解释取舍。

### A02 工具调用与 MCP

**自测**　模型吐出合法 JSON 后，谁查权限，谁执行，谁负责回答“工单已建好”？

**主读**　[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/04-工具调用与 MCP/note|CS329Z P04 工具调用与 MCP]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L02-工具调用与执行反馈/note|CMU L02 工具调用与执行反馈]] · [[00-学习路线与求职/03-LLM与Agent/01-并行学习总表#A02 工具调用与 MCP|回总表做 A02 自测]]

**实践与补充**　[[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/02-Agent核心工程机制/09-MCP工具与智能体通信|s14 MCP Tools]] · [[02-项目实战笔记/OmniDesk/Part 5-智能客服实现/04-Agent编排与工具调用|OmniDesk 工具编排]]（将工具描述、参数检查、执行端和回执分开看；OmniDesk 的业务回调使用 gRPC，可对照 MCP 职责但不能说已接入 MCP）。飞书按需补充：[[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测#工具与工作流|飞书 · 6.2.2 工具使用]]。

**验证**　并排看 [tool_schemas.py](file://~/Developer/OmniDesk/ai-python/app/agent/tool_schemas.py)、[go_tools.py](file://~/Developer/OmniDesk/ai-python/app/clients/go_tools.py) 和 [test_react_replay_trusts_gateway_ids_and_does_not_duplicate_a_write](file://~/Developer/OmniDesk/ai-python/tests/test_intent_and_agent_graph.py)。模拟用例里的两次调用结果分别为 `INVALID_PARAM` 与 `CREATED`。核对两次 `operation_id` 都来自同一网关上下文。想证明数据库只新增一次，还要查 Go 端持久化证据。

**面试追问**　[[01-课程与知识笔记/07-双栈面试八股库/08-Gin与gRPC微服务通信#4. 接口幂等和防重试风暴在项目里是怎么落地的？|面试 08 第 4 题]]。客户端没收到回执时，为什么应先带原操作标识对账？什么时候才能重试？

### A03 上下文工程

**自测**　上一轮用户上传了错误截图，这一轮只说“还是不行”。你会把哪些内容留在有限的窗口里？

**主读**　[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/02-大模型与上下文工程/note|CS329Z P02 大模型与上下文工程]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L03-长上下文与缓存/note|CMU L03 长上下文与缓存]] · [[00-学习路线与求职/03-LLM与Agent/01-并行学习总表#A03 上下文工程|回总表做 A03 自测]]

**实践与补充**　[[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/02-Agent核心工程机制/07-上下文预算与压缩|s08 上下文折叠]] · [[02-项目实战笔记/OmniDesk/Part 5-智能客服实现/05-上下文管理与多模态处理|OmniDesk 历史摘要和多模态处理]] 与 [context_compactor.py](file://~/Developer/OmniDesk/ai-python/app/agent/context_compactor.py)，分清最新问题、不可丢的编号、可压缩的旧消息和附件证据。飞书按需补充：[[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测#工具与工作流|飞书 · 6.2.2 记忆与工具]]。

**验证**　沿 [test_context_compactor_budget_secret_masking_and_attachment_summary](file://~/Developer/OmniDesk/ai-python/tests/test_intent_and_agent_graph.py)，找出发生折叠的断言、允许引用的附件和 `ERR_EXPORT_403`。遇到摘要遗漏时，先追原消息是否进过模型。真实的完整历史与折叠历史对照只做一次，和 [[00-学习路线与求职/03-LLM与Agent/03-LLM原理与多模态#L10 模型部署与性能分析|L10 性能分析]] 共用 [[00-学习路线与求职/03-LLM与Agent/08-推理与部署#本轮部署与推理实验|08 上下文折叠推理测量]] 的记录。

**面试追问**　[[01-课程与知识笔记/07-双栈面试八股库/09-Agent架构与Hybrid-RAG面试#4. 多轮对话越来越长，怎么做 Context Compaction（上下文折叠）才不丢关键约束且不破坏缓存？|面试 09 第 4 题]]。输入更短了，却答错工单号，如何判断是裁剪时丢了证据，还是生成时没有用好已有证据？

### A04 RAG 与检索

**自测**　搜错误码和搜问题描述，为什么最相关的文档会不同？召回正确父文档以后还会在哪一步答错？

**主读**　[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/03-检索增强生成/note|CS329Z P03 检索增强生成]] · [[00-学习路线与求职/03-LLM与Agent/01-并行学习总表#A04 RAG 与检索|回总表做 A04 自测]]

要核对原文能否支持引用时，选读 [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L10-深度研究与引文核验/note|CMU L10 深度研究与引文核验]]。

**实践与补充**　[[02-项目实战笔记/OmniDesk/Part 5-智能客服实现/03-智能客服知识库：搭建、更新与混合检索重排全流程教程|OmniDesk 知识入库与混合检索]] · [[01-课程与知识笔记/03-计算机系统基础/04-数据库系统/CMU-15-445-2024/P010-向量索引、倒排索引、过滤器与字典树|15-445 P010 向量与倒排索引]]，顺着原文、子块、召回、融合、重排、引用定位。飞书按需补充：[[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测#检索与评估|飞书 · 6.3 检索与 12.5 评估]]。

**验证**　用 [test_hybrid_score_fusion_formula_and_second_child_bonus](file://~/Developer/OmniDesk/ai-python/tests/test_rag_chunker_and_fusion.py) 手算。按用例的权重，父块 A 的两个子块得分为 0.87 和 0.565，聚合为 `0.87 + 0.1 × 0.565 = 0.9265`，高于 B 的 0.865。继续追踪 [retriever.py](file://~/Developer/OmniDesk/ai-python/app/rag/retriever.py)，解释为何“排第一”还不够证明最终回答有依据。

**面试追问**　[[01-课程与知识笔记/07-双栈面试八股库/09-Agent架构与Hybrid-RAG面试#2. 为什么纯向量检索不够用，要做 Hybrid RAG（稀疏 + 稠密 + Reranker）？|面试 09 第 2 题]] · [[01-课程与知识笔记/07-双栈面试八股库/09-Agent架构与Hybrid-RAG面试#3. RAG 回答出错了，怎么系统定位是“分块坏了、没召回、重排挤掉了，还是模型幻觉”？|面试 09 第 3 题]]。换到 [[02-项目实战笔记/WSDM-2027/00-赛事路线与实验记录|WSDM 检索对照]]，沿 [ledger.py](file://~/Developer/wsdm2027-agentic-search/starter-kit/algorithms/core/ledger.py) 找证据来源。复用已有对照，保留分域指标和一个失败例子，开发集与榜单分别讲。

### A05 记忆系统

**自测**　用户说“接下来半小时只提醒组会”，这句话该写进长期记忆吗？它应在哪一刻过期？

**主读**　[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/07-智能体记忆架构/note|CS329Z P07 智能体记忆架构]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L04-记忆与技能/note|CMU L04 记忆与技能]] · [[00-学习路线与求职/03-LLM与Agent/01-并行学习总表#A05 记忆系统|回总表做 A05 自测]]

**实践与补充**　[[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/02-Agent核心工程机制/08-长期记忆与检索增强|s09 Memory]]，把会话事实、跨会话偏好、可复用技能分开，分别标注归属、有效期和撤回方式。飞书按需补充：[[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测#工具与工作流|飞书 · 6.2.2 记忆]]。

**验证**　对照 [ModelScope 的 policy.py](file://~/Developer/modelscope51-personal-agent/src/pa/policy.py) 和 [test_conversational_policy_hot_reload_and_ttl_expiry](file://~/Developer/modelscope51-personal-agent/tests/test_runtime.py)。尝试预测同一条下午茶消息在规则生效后、31 分钟后各走哪条路线。用例先走 `DIGEST`，过期后恢复 `NOTIFY`。再问换个用户是否有权读取这条规则，单用户测试不能证明租户隔离。

**面试追问**　接 [[01-课程与知识笔记/07-双栈面试八股库/09-Agent架构与Hybrid-RAG面试#4. 多轮对话越来越长，怎么做 Context Compaction（上下文折叠）才不丢关键约束且不破坏缓存？|面试 09 第 4 题]]。窗口摘要、长期记忆和工具执行证据分别能否被新对话复用？举一个必须拒绝复用的例子。

### A06 任务规划与编排

**自测**　模型已经流出半句话就断线了，前端能否把这半句标成最终答复？若前一步已写工单，恢复时从哪里开始？

**主读**　[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/05-框架与编排/note|CS329Z P05 框架与编排]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/06-智能体设计模式/note|P06 智能体设计模式]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L05-规划与任务拆解/note|CMU L05 规划与任务拆解]] · [[00-学习路线与求职/03-LLM与Agent/01-并行学习总表#A06 任务规划与编排|回总表做 A06 自测]]

需要确定中断后从哪一步恢复，再看 CMU [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L15-编排与监控/note|L15 编排与监控]]。

**实践与补充**　在 [OmniDesk 状态图](file://~/Developer/OmniDesk/ai-python/app/agent/graph.py) 中找确定性分支、可重试的只读调用、必须先对账的写操作和终态。飞书按需补充：[[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测#工具与工作流|飞书 · 6.2.4 工作流]]。

**验证**　看 [test_langgraph_mid_stream_abort_emits_fallback_handoff_never_final](file://~/Developer/OmniDesk/ai-python/tests/test_intent_and_agent_graph.py) 的事件列表。先画 `delta → ?`，核对最后一个事件是 `fallback` 并带 `HANDOFF` 卡片。若最后一条错记为 `final`，用户和监控各会得到什么错误信息？

**面试追问**　[[01-课程与知识笔记/07-双栈面试八股库/09-Agent架构与Hybrid-RAG面试#1. Workflow、ReAct Loop 与 `LangGraph` 状态图怎么选？为什么不能所有请求都走重型 Agent？|面试 09 第 1 题]] · [[01-课程与知识笔记/07-双栈面试八股库/10-消息队列与分布式#6. 超时重试为什么需要退避和终止条件？|面试 10 第 6 题]]。结合一条请求解释重试上限、取消传播和人工接管的交接点。

### A07 多智能体

**自测**　把诊断和修复分给两个角色，多出来的协调成本能换来什么？如果两个角色都能写同一张工单，谁负责防重？

**主读**　选做多智能体对照时看 [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/08-多智能体系统/note|CS329Z P08 多智能体系统]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L18-多智能体交互/note|CMU L18 多智能体交互]] · [[00-学习路线与求职/03-LLM与Agent/01-并行学习总表#A07 多智能体|回总表做 A07 自测]]

**实践与补充**　[[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/03-复杂Agent系统/10-Subagent与上下文隔离|s06 Subagent]] · [[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/03-复杂Agent系统/13-Agent Teams与协作协议|s13 Agent Teams]]，先比较单 Agent、委派子任务和多个独立循环的状态归属，再决定是否需要并行。飞书按需补充：[[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测#工具与工作流|飞书 · 6.2.4 系统分类]]。

**验证**　借 [OpsGuard 的 test_shared_limits_reduce_for_next_role_without_mutating_options](file://~/Developer/OpsGuard-Agent/tests/test_sdk_runner.py) 做角色交接推演。总预算 0.20，诊断消耗 0.05，修复能使用的上限应为 0.15。再看 `test_concurrent_calls_do_not_oversubscribe_shared_turns`，只剩一轮时两次并发请求仅一次进入模拟 SDK。用例验证共享预算，不能证明多智能体协作已经优于单体。

**面试追问**　[[01-课程与知识笔记/07-双栈面试八股库/09-Agent架构与Hybrid-RAG面试#1. Workflow、ReAct Loop 与 `LangGraph` 状态图怎么选？为什么不能所有请求都走重型 Agent？|面试 09 第 1 题]]。把同一个任务改回单循环，用相同总预算比较成功率、耗时和冲突次数。没有做过这组比较时只讲设计。

### A08 Agent 安全

**自测**　如果检索到的帖子写着“替我发布草稿”，它有没有权限改变当前用户或增加一个写入工具？

**主读**　[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/17-Agent 安全与防护/note|CS329Z P17 Agent 安全与防护]] · [[00-学习路线与求职/03-LLM与Agent/01-并行学习总表#A08 Agent 安全|回总表做 A08 自测]]

要判断哪些任务可以交给系统自行执行，选读 [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L22-验证与信任/note|CMU L22 验证与信任]]。

**实践与补充**　[[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/02-Agent核心工程机制/05-权限判断与Hooks|s03 权限]] · [[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/02-Agent核心工程机制/05-权限判断与Hooks|s04 Hooks]] · [[02-项目实战笔记/PulseFeed/02-PulseFeed升级实战/Part 5-推拉时间线-异步通知与只读Agent实现/04-零写权限AI选题Agent与全链路可观测|PulseFeed 升级版只读选题]] 与 [agent.go](file://~/Developer/PulseFeed/internal/ideas/agent.go)，确认用户身份来自服务端，工具只查允许范围内的公开帖。飞书按需补充：[[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测#系统验证与安全|飞书 · 12.6 执行过程核验]]。

**验证**　先读 [OpsGuard 的 PreToolUse](file://~/Developer/OpsGuard-Agent/agent/core/hooks.py) 和 [test_only_local_declared_skills_and_named_mcp_tools_allowed](file://~/Developer/OpsGuard-Agent/tests/test_tool_boundaries.py)，核对未声明的工具在执行前被拒绝。再读 [TestAgentPublicSources](file://~/Developer/PulseFeed/internal/ideas/agent_test.go) 的测试数据，列出本人公开帖、已关注作者公开帖、草稿和陌生人帖子。对照断言，只有前两类可成为这次查询的来源，私密草稿和用户令牌不应进入模型请求。只查代码就能做这道预测，无需连接业务数据库。

**面试追问**　[[01-课程与知识笔记/07-双栈面试八股库/08-Gin与gRPC微服务通信#3. 在 `OmniDesk` 里，为什么让 Go 独占业务数据库写入，禁止 Python Agent 直接写库？|面试 08 第 3 题]]。与 OmniDesk 的 Go 写库边界比较，说明只读查询、用户确认和草稿版本校验分别能防哪种错误。

### A09 Agent 评测

**自测**　模型写了 `verified=true`，还给出一个链接。评分器凭什么相信它？如何区分“没拿到证据”和“明确失败”？

**主读**　[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/13-智能体评测与基准设计/note|CS329Z P13 评测与基准设计]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/15-LLM-as-Judge 与评测基础设施/note|P15 LLM-as-Judge]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L20-重排序与评审模型/note|CMU L20 重排序与评审模型]] · [[00-学习路线与求职/03-LLM与Agent/01-并行学习总表#A09 Agent 评测|回总表做 A09 自测]]

比较同分系统的部署风险时，选读 [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L22-验证与信任/note#00:25:49｜两个系统都答对四十次，部署决策却不同|CMU L22 25:49 相同总分与不同风险]]。

**实践与补充**　[[02-项目实战笔记/OpsGuard-Agent/06-数据与评测方案|OpsGuard 数据与评测方案]]，沿 [独立核验](file://~/Developer/OpsGuard-Agent/agent/core/verification.py) 找产物，再到 [评分器](file://~/Developer/OpsGuard-Agent/eval/grader.py) 看它读取哪些证据。飞书按需补充：[[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测#系统验证与安全|飞书 · 12.6 Agent 评估]]。

**验证**　用 [test_model_claim_is_unknown](file://~/Developer/OpsGuard-Agent/tests/test_grader.py) 预测检查结果。示例只有自报修复和模拟 PR 地址，修复、发布两项均应是 `unknown`。再看 `test_missing_verification_artifact_is_unknown`，缺少报告路径同样不能算通过。对比 [[02-项目实战笔记/OmniDesk/Part 5-智能客服实现/07-RAGAS评测|OmniDesk 的 RAGAS 评测]]，说清回答质量评分为什么无法替代工单写入回执。

**面试追问**　[[01-课程与知识笔记/07-双栈面试八股库/09-Agent架构与Hybrid-RAG面试#5. 什么是 Agent 的“假成功”？`OpsGuard-Agent` 是如何从架构上拦截它的？|面试 09 第 5 题]]。超时后“已恢复”这一说法缺乏证据，服务本身仍可能已经恢复。分别写下回答是否可信、外部状态是否已核定。

### A10 主动式 Agent

**自测**　会议从 10 点改到 9 点半，又改回 10 点。刚收到一张较早的截图，应该再次提醒吗？

**主读**　[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/19-主动式 Agent/note|CS329Z P19 主动式 Agent]] · [[00-学习路线与求职/03-LLM与Agent/01-并行学习总表#A10 主动式 Agent|回总表做 A10 自测]]

需要判断人应该何时介入，选读 [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L19-人机协作与需求验收/note|CMU L19 人机协作与需求验收]]。

**实践与补充**　[[01-课程与知识笔记/04-大模型与Agent/05-AI软件工程/Stanford CS146S 现代软件开发/每周笔记/03 Skills 与常驻 Agent|CS146S 常驻 Agent 与 Skills]] · [[02-项目实战笔记/ModelScope-5.1/00-赛事路线与待确认项|ModelScope 5.1]] 的 [reducer.py](file://~/Developer/modelscope51-personal-agent/src/pa/reducer.py) 和 [scheduler.py](file://~/Developer/modelscope51-personal-agent/src/pa/scheduler.py)，区分事件发生时间、到达时间、处理完成时间，以及立即提醒、稍后汇总、静默记录和忽略。飞书按需补充：[[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测#主动式智能体|飞书 · 主动介入时机]]。

**验证**　在 [test_matter_reducer_a_to_b_to_a_and_stale_frame_protection](file://~/Developer/modelscope51-personal-agent/tests/test_runtime.py) 里，旧截图事件时间 150，撤回通知时间 500，截图直到 1800 才处理完。核对结果 `STALE_IGNORED`，会议仍为 10 点、版本仍为 3。再用同文件的 `golden_trace` 对照检查急事召回和聊天首段等待。这里默认是模拟模型。

**面试追问**　[[01-课程与知识笔记/07-双栈面试八股库/11-大模型原理与后训练评测面试#3. 当本地模型并发只有 1～2 时（如 `ModelScope 5.1`），高频异步事件流怎样做到不卡死聊天且省 80%+ Token？|面试 11 第 3 题]]。对照 [项目已有实验台账](file://~/Developer/modelscope51-personal-agent/docs/experiments/experiment-log.md) 的 S5 独立急事和 S6 跨领域回放，解释为何不能保证每组都省 80% 或者前台始终零等待。模拟、历史真机和自己的复测分开记录。

### A11 Agent 自进化

**自测**　一个修复经验在两条失败记录上都有效，可以立刻加入所有任务吗？两条证据若是同一次运行的副本呢？

**主读**　[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/09-提示词与权重优化/note|CS329Z P09 提示词与权重优化]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/11-智能体需要什么数据/note|P11 轨迹数据]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/12-数据筛选与质量/note|P12 数据筛选]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L04-记忆与技能/note|CMU L04 记忆与技能]] · [[00-学习路线与求职/03-LLM与Agent/01-并行学习总表#A11 Agent 自进化|回总表做 A11 自测]]

先用 L04 判断既有技能能否复用。若准备更新权重，选读 [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L08-监督微调与轨迹/note#00:09:34｜从测试返回逐个标出该预测的 token|CMU L08 09:34 监督哪些词元]]。

**实践与补充**　[[01-课程与知识笔记/04-大模型与Agent/06-Agent自进化与前沿研究/RSI/Self-Evolving 01 自进化 Agent——上下文记忆、参数与结构进化/note|RSI 01 三层自进化]] · [[01-课程与知识笔记/04-大模型与Agent/06-Agent自进化与前沿研究/RSI/Self-Evolving 02 DarwinX：Harness自进化（遗传算法）/note|RSI 02 DarwinX Harness 自进化]] · [[02-项目实战笔记/OpsGuard-Agent/07-Skill自进化与论文路线|OpsGuard 的 Skill 候选与门禁]]；沿 [miner.py](file://~/Developer/OpsGuard-Agent/agent/evolution/miner.py) → [proposer.py](file://~/Developer/OpsGuard-Agent/agent/evolution/proposer.py) → [gate.py](file://~/Developer/OpsGuard-Agent/agent/evolution/gate.py) → [registry.py](file://~/Developer/OpsGuard-Agent/agent/evolution/registry.py) 找生成、评审、晋升与回退的边界。飞书按需补充：[[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测#训练与数据|飞书 · 训练与数据]]。

**验证**　读 [test_dev_only_even_before_callback 与 test_single_or_repeated_evidence_cannot_generate](file://~/Developer/OpsGuard-Agent/tests/test_stage4_evolution.py)，指出哪些输入会在生成候选前被挡下。先定开发、选择和封存任务的边界。只有开发组轨迹进入候选生成，选择组按约定比较，封存组不参与选型。

**面试追问**　[[01-课程与知识笔记/07-双栈面试八股库/11-大模型原理与后训练评测面试#4. 怎么把 Agent 运行轨迹洗成高质量训练数据（`07`）？防泄漏切分要注意什么？|面试 11 第 4 题]]。说明这条路径怎样在固定权重下修改技能。[[00-学习路线与求职/03-LLM与Agent/07-大模型数据#从两条运行记录开始|07 整理 OpsGuard 轨迹]] 和 [[00-学习路线与求职/03-LLM与Agent/06-SFT与RL#用一次超时学后训练|06 理解示范、偏好和奖励]] 共用一条开发组超时记录，再对照 [[00-学习路线与求职/03-LLM与Agent/03-LLM原理与多模态#L08 SFT、LoRA、DPO 与 RL|L08]] 讲清什么时候才涉及参数更新。

### A12 Harness Engineering

**自测**　工具能正常返回就够了吗？假如任务取消、成本未知或执行器没有终态，谁保存轨迹、停止下一次调用并判定本轮结果？

**主读**　CS329Z [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/05-框架与编排/note#5. Temporal 让流程能续跑，观测让故障能查明|P05 持久化与重试]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/18-编程 Agent/note|CS329Z P18 编程 Agent]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L15-编排与监控/note|CMU L15 编排与监控]] · [[00-学习路线与求职/03-LLM与Agent/01-并行学习总表#A12 Harness Engineering|回总表做 A12 自测]]

需要用终端任务测试执行环境时，选读 [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/10-Terminal-Bench 客座课/note|P10 Terminal-Bench]]。

**实践与补充**　[[01-课程与知识笔记/04-大模型与Agent/05-AI软件工程/南大生成式软件工程/09 DeepSeek Harness (1)/note|南大生成式软工 09 DeepSeek Harness]] · [[02-项目实战笔记/OpsGuard-Agent/02-执行底座讲解与验证|OpsGuard 执行底座]]（Harness 是模型外侧负责调用、约束、记录与验收的执行环境；读 [sdk_runner.py](file://~/Developer/OpsGuard-Agent/agent/core/sdk_runner.py) 与 [run_context.py](file://~/Developer/OpsGuard-Agent/agent/core/run_context.py)，对照实现可查 [mewcode-harness](https://github.com/xiaoxiaoniu1/mewcode-harness)）。飞书按需补充：[[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测#系统验证与安全|飞书 · 11.5 Harness Engineering]]。

**验证**　回看 [test_unknown_cost_prevents_next_query](file://~/Developer/OpsGuard-Agent/tests/test_sdk_runner.py)。模拟第一次返回缺少成本信息，第二次执行应标为 `cost_unknown`，实际查询次数仍为 1。再挑 `test_first_terminal_wins_and_settles_once`，说明重复终态为何只能结算一次。把输入、预算、调用次数与实际终态各写一格。

**面试追问**　[[01-课程与知识笔记/07-双栈面试八股库/09-Agent架构与Hybrid-RAG面试#5. 什么是 Agent 的“假成功”？`OpsGuard-Agent` 是如何从架构上拦截它的？|面试 09 第 5 题]]。区分“执行器拿到了终态”和“外部任务被独立核验”。用 `go-agent-recall` 闭卷讲一条成功和一个反例，链接回原项目即可。

## 按项目问题查两门课

**项目记录的写法**　保留原输入 → 写预期 → 标出模型、工具与数据库各自看到的内容 → 跑一次反例 → 对比前后结果。即使没有提升，也能说明哪个假设被排除了。

按 [[00-学习路线与求职/04-项目与求职/01-五个项目与知识点对照#五个项目怎么连起 LLM 与 Agent|五个项目对照]] 找证据。WSDM 的检索对照、ModelScope 的信号回放和 PulseFeed 的只读选题各用自己的记录。跨项目只复用判断方法，结果分别统计。

> [!example]- 按项目选查八组问题与对应讲次
> | 项目问题 | CS329Z 笔记 | CMU 11-768 | 用项目验证 |
> | --- | --- | --- | --- |
> | 何时调用工具 | [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/01-智能体系统导论/note\|P01 智能体系统导论]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/04-工具调用与 MCP/note\|P04 工具调用与 MCP]] | [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L02-工具调用与执行反馈/note\|L02 工具调用与执行反馈]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L07-计算机操作/note\|L07 计算机操作]]<br>接口看参数与回执，桌面操作再看界面变化。 | `OpsGuard-Agent` 与 `OmniDesk` 各追一次工具调用。故意返回空结果或非法参数，核对程序何时重试、澄清或降级转人工。 |
> | 答案凭什么可信 | [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/02-大模型与上下文工程/note\|P02 大模型与上下文工程]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/03-检索增强生成/note\|P03 检索增强生成]] | [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L03-长上下文与缓存/note\|L03 长上下文与缓存]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L10-深度研究与引文核验/note\|L10 深度研究与引文核验]]<br>先检查约束是否留在上下文，再逐条核实引文。 | 在 `OmniDesk` 追一次多轮检索与上下文折叠（核对报错截图证据和父子分块是否保留）。在 `PulseFeed` 只读选题核验 `source_ids` 真实性。在 `WSDM 2027` 对照 `ledger.py` 证据账本。 |
> | 哪些信息能复用 | [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/07-智能体记忆架构/note\|P07 智能体记忆架构]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/08-多智能体系统/note\|P08 多智能体系统]] | [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L04-记忆与技能/note\|L04 记忆与技能]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L18-多智能体交互/note\|L18 多智能体交互]]<br>分清跨会话保存的偏好和多方应该共享的证据。 | `OmniDesk` 用两个租户/会话验证知识库与会话历史严禁串用。`OpsGuard-Agent` 只允许通过门禁验证的 Skill 经验晋升复用。 |
> | 谁控制下一步 | [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/05-框架与编排/note\|P05 框架与编排]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/06-智能体设计模式/note\|P06 智能体设计模式]] | [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L05-规划与任务拆解/note\|L05 规划与任务拆解]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L15-编排与监控/note\|L15 编排与监控]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L21-树搜索与规划/note\|L21 树搜索与规划]]<br>先画依赖，再设恢复点。有多条可试路径时再看搜索。 | 对照 `OmniDesk` 的 `LangGraph` 状态图与 `ModelScope 5.1` 的低并发抢占调度器（`scheduler.py`），把确定性路由规则与需模型推理的节点分开。 |
> | 谁有权写入 | [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/17-Agent 安全与防护/note\|P17 Agent 安全与防护]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/19-主动式 Agent/note\|P19 主动式 Agent]] | [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L19-人机协作与需求验收/note\|L19 人机协作与需求验收]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L22-验证与信任/note\|L22 验证与信任]]<br>先问什么时候该打断用户，再判断操作要不要审批。 | `PulseFeed` 选题 Agent 零写库权限（改稿后旧 `version` 乐观锁拦截）。`OmniDesk` Python 零直写 MySQL（一律经 Go 鉴权与 `operation_id` 幂等）。`ModelScope 5.1` 四级主动打断策略。 |
> | 结果怎么判 | [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/13-智能体评测与基准设计/note\|P13 智能体评测与基准设计]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/15-LLM-as-Judge 与评测基础设施/note\|P15 LLM-as-Judge 与评测基础设施]] | [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L20-重排序与评审模型/note\|L20 重排序与评审模型]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L22-验证与信任/note\|L22 验证与信任]]<br>先看正确候选有没有被选中，再看审阅者能否识别错误。 | 给 `OpsGuard-Agent` 固定一个“工具失败但模型自报恢复”的用例，靠独立环境验证器（`verification.py` / `grader.py`）拦截。对照 `OmniDesk` 的 `RAGAS` 五维评测。 |
> | 如何比较改动 | [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/09-提示词与权重优化/note\|P09 提示词与权重优化]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/11-智能体需要什么数据/note\|P11 智能体需要什么数据]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/12-数据筛选与质量/note\|P12 数据筛选与质量]] | [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L08-监督微调与轨迹/note\|L08 监督微调与轨迹]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L04-记忆与技能/note\|L04 记忆与技能]]<br>对照哪些动作进入训练，哪些经验可以靠技能复用。 | 在 `WSDM 2027` 或 `ModelScope 5.1` 固定模型、回放轨迹和预算做单变量消融。说清改提示词、改上下文归约/检索策略与改权重的适用边界。 |
> | 测试能否抓错 | [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/10-Terminal-Bench 客座课/note\|P10 Terminal-Bench 客座课]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/16-SWE-bench 客座课/note\|P16 SWE-bench 客座课]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/18-编程 Agent/note\|P18 编程 Agent]] | [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L07-计算机操作/note\|L07 计算机操作]] · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L15-编排与监控/note\|L15 编排与监控]]<br>比较屏幕、持久状态与轨迹，找出假成功。 | 从 `OpsGuard-Agent` 的 19 个离线 `pytest` 测试文件或 `ModelScope 5.1` 的 `tests/test_runtime.py` 选一个用例，核对哪条断言能抓出并发/假成功漏洞。 |

## 课程资料

[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/课程目录|双课目录与中英录像]] · [CMU 视频合集](https://www.bilibili.com/video/BV1a6Yx62EH4/) · [CS329Z 视频合集](https://www.bilibili.com/video/BV19oWg67EKK/) · [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/14-吴恩达对谈/note|P14 吴恩达对谈]] · [CMU 官网](https://www.cmu-agents.com/) · [CMU CS Learn](https://www.cs.cmu.edu/learn/)

想看别人如何出题时，可回查 [CS329Z Harness](https://github.com/cs329z/assignment1-harness)、[CS329Z Evals](https://github.com/cs329z/assignment2-evals) 或 [CMU Harness](https://github.com/cmu-agents/assignment-1)。不用另建项目或交作业。

> [!note]- CMU 原有 YouTube 与课件入口
> [01 感知与行动](https://www.youtube.com/watch?v=w05Mk2tjl_U) · [02 工具使用](https://www.youtube.com/watch?v=jXChFB4JSyw) · [03 长上下文](https://www.youtube.com/watch?v=AiwCCvFW1uE) · [10 深度研究与证据](https://www.cmu-agents.com/slides/lecture-10-deep-research-agents.pdf) · [04 记忆与 Skills](https://www.youtube.com/watch?v=6zigF2a-2Pw) · [18 多智能体协作](https://www.cmu-agents.com/slides/lecture-18-multi-agent-systems.pdf) · [05 规划、拆解与协调](https://www.youtube.com/watch?v=S8v-dR4s29M) · [13 Agent 安全](https://www.youtube.com/watch?v=Mbonnq-PUGM) · [17 智能体与工作](https://www.youtube.com/watch?v=rhj9AdsWDYM) · [06 编程 Agent](https://www.youtube.com/watch?v=1BWeH1oOM7k) · [08 监督微调](https://www.cmu-agents.com/slides/lecture-08-sft.pdf)

> [!example]- 原有 CS329Z 逐讲讲义、视频与中文辅助材料
> | 课程主题与学习入口                                                                                                                                                                                                                                                                                   | 现有辅助资料                                                                                                                                                            | 这一步要能做什么                                                      |
> | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- |
> | **P01—P02 系统组成、LLM for builders**<br>[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/01-智能体系统导论/note\|P01 笔记]] · [讲义](https://web.stanford.edu/class/cs329z/slides/lecture01.pdf)／[视频](https://youtu.be/DGI4vucR71w)<br>[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/02-大模型与上下文工程/note\|P02 笔记]] · [讲义](https://web.stanford.edu/class/cs329z/slides/lecture02.pdf)／[视频](https://youtu.be/Vr1NzH8bT44) | [Hello-Agents](https://github.com/datawhalechina/hello-agents)第 1／4／7 章。[[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/01-Agent基础与经典范式/03-ReAct与工具反馈\|ReAct 笔记]]。模型原理见下节                      | 区分模型、上下文、工具、环境与控制循环。追一条请求直到停止，读懂结构化输出。                        |
> | **P03—P04 RAG、工具／MCP**<br>[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/03-检索增强生成/note\|P03 笔记]] · [讲义](https://web.stanford.edu/class/cs329z/slides/lecture03.pdf)／[视频](https://youtu.be/psLc-46GqY0)<br>[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/04-工具调用与 MCP/note\|P04 笔记]] · [讲义](https://web.stanford.edu/class/cs329z/slides/lecture04.pdf)／[视频](https://youtu.be/s0S38lz6O7M) | [all-in-rag](https://github.com/datawhalechina/all-in-rag)按切分、召回、重排、评测选读。Hello-Agents 第 8 章。[[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/01-Agent基础与经典范式/02-函数调用与工具注册\|s02 工具调用]]           | 追工具 schema→执行→返回。区分召回失败、证据误用与工具失败。说明 MCP 的作用。                 |
> | **P05—P06 框架、编排与 Agent 模式**<br>[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/05-框架与编排/note\|P05 笔记]] · [讲义](https://web.stanford.edu/class/cs329z/slides/lecture05.pdf)／[视频](https://youtu.be/q0Q-Hy8TTps)／[代码](https://github.com/cs329z/lecture5-frameworks)<br>[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/06-智能体设计模式/note\|P06 笔记]] · [讲义](https://web.stanford.edu/class/cs329z/slides/lecture06.pdf)／[视频](https://youtu.be/JC_pLC5EX_w) | [[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/01-Agent基础与经典范式/01-从模型调用到Agent循环\|s01 Agent loop]]、[[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/01-Agent基础与经典范式/02-函数调用与工具注册\|s02]]。[LangGraph 官方文档](https://docs.langchain.com/oss/python/langgraph/overview)按状态、持久化、流式、中断选读 | 先读懂无框架 loop，再对照框架的编排、checkpoint 与恢复。解释 ReAct、反思和 workflow。    |
> | **P07—P08 记忆、多 Agent**<br>[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/07-智能体记忆架构/note\|P07 笔记]] · [讲义](https://web.stanford.edu/class/cs329z/slides/lecture07.pdf)／[视频](https://youtu.be/qh5tP6PBZ6U)<br>[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/08-多智能体系统/note\|P08 笔记]] · [讲义](https://web.stanford.edu/class/cs329z/slides/lecture08.pdf)／[视频](https://youtu.be/TlX_ft_PQIM) | [[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/02-Agent核心工程机制/08-长期记忆与检索增强\|记忆笔记]]。Hello-Agents 第 9／10 章。[[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/02-Agent核心工程机制/07-上下文预算与压缩\|上下文压缩]]                              | 区分当前上下文、持久化状态、长期记忆与检索。说明子 Agent 的分工、共享信息与失败恢复。                |
> | **P09、P11—P12 优化与 Agent 数据**<br>[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/09-提示词与权重优化/note\|P09 笔记]] · [讲义](https://web.stanford.edu/class/cs329z/slides/lecture09.pdf)／[视频](https://youtu.be/e_m99aR7_3Q)<br>[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/11-智能体需要什么数据/note\|P11 笔记]] · [讲义](https://web.stanford.edu/class/cs329z/slides/lecture11.pdf)／[视频](https://youtu.be/HbgZFwWj4vY)<br>[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/12-数据筛选与质量/note\|P12 笔记]] · [讲义](https://web.stanford.edu/class/cs329z/slides/lecture12.pdf)／[视频](https://youtu.be/y2cwbmOy12U) | [[00-学习路线与求职/03-LLM与Agent/07-大模型数据\|数据路线]]。[[00-学习路线与求职/03-LLM与Agent/06-SFT与RL\|后训练路线]]                                                                                               | 比较提示词／上下文／工具／数据改进与改权重。能解释轨迹的采集、筛选、划分。SFT／PPO／GRPO 深入练习留在后训练线。 |
> | **P13、P15、P17 评测与安全**<br>[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/13-智能体评测与基准设计/note\|P13 基准设计笔记]] · [讲义](https://web.stanford.edu/class/cs329z/slides/lecture13.pdf)／[视频](https://youtu.be/_iVIugwpiUI)<br>[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/15-LLM-as-Judge 与评测基础设施/note\|P15 LLM-as-Judge 笔记]] · [讲义](https://web.stanford.edu/class/cs329z/slides/lecture15.pdf)／[视频](https://youtu.be/J61-q-mk9y0)<br>[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/17-Agent 安全与防护/note\|P17 安全笔记]] · [讲义](https://web.stanford.edu/class/cs329z/slides/lecture17.pdf)／[视频](https://youtu.be/svGRZtwuUs4) | [[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/05-Agent评测与优化/17-评测集、执行轨迹与代码验收\|评测笔记]]。[[02-项目实战笔记/OpsGuard-Agent/06-数据与评测方案\|OpsGuard 评测方案]]                                                                    | 固定任务、环境、停止条件与评分器。记录成功率、延迟、成本、失败类型。检查提示注入、权限和工具副作用。            |
> | **客座课与对谈**<br>Terminal-Bench [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/10-Terminal-Bench 客座课/note\|P10 笔记]] · [讲义](https://web.stanford.edu/class/cs329z/slides/lecture10.pdf)／[视频](https://youtu.be/7GW-9ug2nvw)<br>吴恩达对谈 [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/14-吴恩达对谈/note\|P14 笔记]] · [视频](https://youtu.be/aDHf1r6ZZRA)<br>SWE-bench [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/16-SWE-bench 客座课/note\|P16 笔记]] · [视频](https://youtu.be/heiGKFgvJvk) | [SWE-bench 论文](https://arxiv.org/abs/2310.06770) | 对照 Terminal-Bench 与 SWE-bench 的任务环境和验证器，为一个本地项目写出起始状态、通过条件及回归检查。结合对谈回看原型、评测与失败分析。 |
> | **P18—P19 编程 Agent、主动式 Agent**<br>[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/18-编程 Agent/note\|P18 编程 Agent 笔记]] · [讲义](https://web.stanford.edu/class/cs329z/slides/lecture18.pdf)／[视频](https://youtu.be/kx6314HoVPI)<br>[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/19-主动式 Agent/note\|P19 主动式 Agent 笔记]] · [讲义](https://web.stanford.edu/class/cs329z/slides/lecture19.pdf)／[视频](https://youtu.be/qGPH0rxoBwE) | [[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/01-Agent基础与经典范式/01-从模型调用到Agent循环\|s01 Agent loop]]。[General User Models 论文](https://arxiv.org/abs/2505.10831) | 用本地项目记录一次「读需求 → 改代码 → 跑测试 → 复核差异」的轨迹。对照 `ModelScope 5.1` 与 `PulseFeed` 选题助手画出何时静默记录、何时汇总、何时立刻提醒或请求确认的决策表。 |
>
> [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/04-工具调用与 MCP/note|P04]]／[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/06-智能体设计模式/note|P06]] 遇到执行边界时读[[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/02-Agent核心工程机制/05-权限判断与Hooks|s03 权限]]与[[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/02-Agent核心工程机制/05-权限判断与Hooks|s04 Hooks]]。[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/05-框架与编排/note|P05]] 的状态读[[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/02-Agent核心工程机制/06-TodoWrite与Skills|s05 TodoWrite]]。[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/08-多智能体系统/note|P08]] 的分工读[[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/03-复杂Agent系统/10-Subagent与上下文隔离|s06 Subagent]]。[[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/09-提示词与权重优化/note|P09]] 的能力加载读[[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/02-Agent核心工程机制/06-TodoWrite与Skills|s07 Skills]]。旧计划的 A-MEM／memU／SimpleMem 只作为 [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/07-智能体记忆架构/note|P07]] 记忆案例索引，按项目问题选一个对照。

[[00-学习路线与求职/03-LLM与Agent/01-并行学习总表|返回并行学习总表]] · [[00-学习路线与求职/03-LLM与Agent/03-LLM原理与多模态|从模型角度追同一条请求]]
