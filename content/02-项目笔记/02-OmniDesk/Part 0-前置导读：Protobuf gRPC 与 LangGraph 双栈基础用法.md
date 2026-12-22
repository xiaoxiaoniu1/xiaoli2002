---
tags:
  - 学习/项目路线
  - 项目/OmniDesk
  - Go后端
  - LangGraph
---

# Part 0 前置导读：Protobuf gRPC 与 LangGraph 双栈基础用法

[[02-项目实战笔记/OmniDesk/00-学习路线与进度|返回总导读]] · [[02-项目实战笔记/OmniDesk/Part 1-项目概览与运行环境/01-项目定位与业务流程|下一篇：项目定位与业务流程]]

在阅读 `Part 4` 与 `Part 5` 的源码之前，先用 15 分钟建立整个 OmniDesk 最核心的一条架构直觉：**为什么我们要把系统拆成 `Go（网关与业务事务） + Python（AI 编排、向量检索与评测）`，以及这两个进程是如何通过 Protobuf gRPC 和 `LangGraph` 无缝配合的？**

---

## 一、 为什么采用 `Go + Python` 异构微服务，而不是单一语言一把梭？

在真实的互联网大厂 AI 应用后端中，客服系统同时面临两种截然不同的技术诉求：
1. **高并发有状态连接与严苛事务一致性**：数万条 WebSocket 长连接保活、分片广播、断线按 `seq` 补拉、本地消息表（Transactional Outbox）+ Kafka 削峰、多级缓存 `singleflight` 防击穿、分布式锁与工单乐观锁状态机——这些是 **Go 语言（Goroutine 轻量并发、静态类型、极低内存开销、`CGO_ENABLED=0` 单二进制部署）** 的绝对主场。
2. **快速演进的 Agent 状态图、深度学习检索与 AI 评测生态**：多步 ReAct 状态图编排（`LangGraph`）、PostgreSQL `pgvector` 稠密+稀疏混合检索策略实验、多模态视觉提示词工程，以及行业标准的 **`RAGAS 0.4.4`** 五维自动化评测——这些在 **Python 原生 AI 生态** 中拥有最成熟的一手官方库支持。

因此，OmniDesk 采用清晰的**六边形端口隔离 + 双栈职责物理隔离**：

| 维度 | `backend-go/`（Go 1.24+ 核心后端） | `ai-python/`（Python 3.11+ AI 引擎） |
| :--- | :--- | :--- |
| **核心定位** | **唯一业务写库事实源**与实时接入网关 | **无状态 / 轻状态**智能编排、检索与评测引擎 |
| **监听端口** | `:8091`（Gin HTTP）、`:8092`（WebSocket）、`:50052`（内部 Tool gRPC） | `:50051`（异步 `grpc.aio` AI 引擎服务） |
| **直连存储** | **独占 MySQL 31 张业务表**、**独占 Redis**、连接 Kafka | **独占 PostgreSQL + `pgvector` 向量库**、本地/七牛知识缓存 |
| **铁律边界** | 通过 `internal/port.AiEnginePort` 接口调 AI，不绑死具体语言实现 | **严禁直连 MySQL 修改任何会话或工单表**，写操作必须经 gRPC 回调 Go `:50052` |

> [!tip] 预留纯 Go 演进插槽（路线 A $\rightarrow$ 路线 B）
> 在 `backend-go/internal/port/ports.go` 中，Go 业务层只依赖抽象接口 `AiEnginePort`（当前由 `internal/adapter/pygrpc/client.go` 实现）。未来若想尝试纯 Go 大模型编排框架（如字节开源的 `cloudwego/eino` + `pgx`），只需并列新增一个 Go Adapter 实现 `AiEnginePort`，网关、Outbox、WebSocket 和工单代码**一行都不用改**。

---

## 二、 跨语言通信契约：两份 `.proto` 文件定乾坤

所有跨语言调用统一收敛在仓库根目录的 `proto/omnidesk/` 下，通过 `make proto` 一键生成 Go（`backend-go/api/gen/`）与 Python（`ai-python/app/proto_gen/`）双端强类型桩代码，彻底杜绝手写 HTTP JSON 字段拼写不一致。

### 1. 正向调用：Go 调 Python（`proto/omnidesk/ai/v1/ai_engine.proto`）
定义了 `AiEngineService`（监听 `:50051`）的 9 个 RPC：
- **`StreamAgentReply(AgentReplyRequest) returns (stream AgentReplyEvent)`（最核心的 Server-Streaming 流式 RPC）**：
  - Go 把本轮合并后的用户提问、最近历史消息、七牛云私有附件临时签名 URL、Go FAQ 引擎筛出的 Top-3 灰区桥接候选（`FaqBridgeCandidate`）和当前激活的 System Prompt 版本一次性发给 Python。
  - Python 边推理边通过 `oneof payload` 流式吐回三类事件：
    1. `StreamDelta`：携带递增 `chunk_seq`、累计思考链 `cumulative_reasoning` 与剥离引用标记后的累计正文 `cumulative_text`。Go 收到后立刻封装成 WebSocket `ai.message.delta` 帧推给前端，实现丝滑打字机效果。
    2. `FinalReplyResult`：仅当大模型**完整正常结束（`finish_reason == stop`）** 时才发送，包含最终正文、命中的结构化引用文献 `sources`、工单/转人工卡片 `card` 及完整可观测快照 `TraceSnapshot`。
    3. `FallbackHandoff`：一旦中途大模型断流、超时或检索不可用，**严禁把半截残缺文本当正式回复落库**，而是发送 `FallbackHandoff` 降级事件并附带转人工引导卡片。
- **知识库与评测 Unary RPC**：`ListKnowledgeDocuments`、`GetKnowledgeDocument`、`SaveKnowledgeDocument`（带 `expected_etag` 乐观并发校验）、`TriggerKnowledgeRefresh`、`GetKnowledgeRefreshStatus`、`SearchKnowledge`、`ScoreRagBatch`。

### 2. 反向回调：Python 调 Go（`proto/omnidesk/tool/v1/business_tool.proto`）
定义了 `BusinessToolService`（监听 `:50052`）的 4 个内部业务工具 RPC：
- `CreateWorkOrder`（创建 7 类发票工单，或创建/更新 `bug.general` 工单）
- `CancelWorkOrder`（客户主动取消可编辑态的 Bug 工单）
- `QueryWorkOrders`（查询客户近期工单进度）
- `RequestHumanHandoff`（登记转人工卡片意图）

> [!important] 确定性幂等单号 `operation_id`
> 每次写工具回调都强制携带 `ToolOperationContext`，其中 `operation_id = "{agent_task_id}:{step_no}:{tool_call_id}"`、`customer_id` 由服务端从可信会话上下文注入（绝不采信大模型幻觉编造的用户 ID）。Go 侧在执行业务事务前先写入 `agent_operation` 预写日志（WAL），从根源上防止网络抖动引发重复建单。

---

## 三、 HTTP/2 流式级联取消（Context Cascade Cancellation）是怎么工作的？

面试高频必问：**“客户在 AI 思考到一半时关掉网页、点了转人工、或者又补发了一句新消息，后台怎么立刻停掉昂贵的大模型推理？”**

整条取消链路基于 gRPC 底层 HTTP/2 `RST_STREAM` 帧与双端协程上下文自动传导：
1. **Go 侧发起取消**（`backend-go/internal/eventbus/` 的 `ai_handler.go` / `stream.go` & `internal/adapter/pygrpc/client.go`）：
   - `ai_handler.go` 与 `stream.go` 为每轮回复派生带超时的 `replyCtx`，并监听 Watchdog 锁的 `<-lease.Lost()`；同时每次收到 `StreamDelta` 都检查小会话 `current_generation_id` 是否已被新消息或转人工覆盖。
   - 一旦发现轮次失效，回调立即返回 `context.Canceled`，`pygrpc.Client` 随即调用 `cancel()` 发送 HTTP/2 流取消信号。
2. **Python 侧即时响应**（`ai-python/app/grpc_servicer.py`）：
   - `StreamAgentReply` 通过 `context.add_done_callback` 监听 gRPC 客户端断开信号，一旦触发立刻调用 `producer_task.cancel()` 向正在运行 `LangGraph` 和 `AsyncOpenAI` SSE 流式读取的协程注入 `asyncio.CancelledError`，毫秒级掐断下游大模型连接，节省 Token 配额。

---

## 四、 Python 侧原生 `LangGraph` 六大核心部件速览

在 `ai-python/app/agent/`（`graph.py` 编排入口 + `state.py`、`nodes.py`、`tools.py`、`vision.py`、`business.py`、`streaming.py`）中，我们使用官方 `langgraph.graph.StateGraph` 编排智能体，读代码时只需抓住以下六个概念：

1. **`AgentGraphState`（显式类型化状态字典）**：保存单轮运行期内的 `intent`、`sub_intent`、`step`、`loop_messages`、`final_raw_text`、`reply_status` 与 `step_traces`。注意它**只存活于当前这次 gRPC 请求内存中**，长期聊天历史永远以 Go 侧 MySQL `im_message` 表为准，避免双数据源冲突。
2. **7 个职责单一的图节点（Nodes）**：
   - `intent_router`：执行「规则 `0ms` $\rightarrow$ 本地 BERT $\rightarrow$ 轻量 LLM」三级路由，以及纯图片/视频工单草稿粘性路由（`WO_MEDIA_STICKY`）。
   - `direct_reply`：闲聊（`CHITCHAT`）与通用常识（`GENERAL`）直接流式作答，不挂载重型工具 Schema。
   - `handoff_card`：明确转人工意图（`HANDOFF_HUMAN`）零模型调用，直接产出转人工确认卡片。
   - `react_reason`：知识问答与工单办理的核心规划节点（规划阶段关闭 `thinking` 提速降耗，工具列表顺序固定以命中大模型 KV Cache 前缀缓存；接近步数上限时自动卸载工具收敛总结）。
   - `execute_tools`：执行 `search_knowledge`、`inspect_attachment` 及工单 gRPC 工具，为每条知识证据分配跨步唯一递增编号 `[资料 1], [资料 2]...`。
   - `synthesize`：基于已收集证据流式生成最终回答（知识作答阶段按配置开启深度思考 `reasoning_content`），校验引用编号真实性。
   - `fallback_handoff`：统一异常兜底出口，确保任何模型报错或中途截断都安全转化为引导卡片。
3. **`StreamDeltaFlusher`（`200ms` / `40` 字符节流器）**：大模型每吐 1 个 Token 就发一次 gRPC + WS 帧会造成极高的系统调用开销；节流器按 **“首包立发，后续每满 `200ms` 或新增 `40` 个字符刷新一次，流正常结束再刷尾部”** 的策略平衡实时感与吞吐，并在流式阶段实时剥离未闭合的 `[资料 1]` 角标防止前端闪烁。

---

## 五、 读完自测（能顺畅答出即可进入 Part 1）

1. `backend-go` 和 `ai-python` 各自直连哪些数据库？如果 Python Agent 想创建一张工单，数据流是怎么走的？
2. `StreamAgentReply` 返回的三种 `oneof` 事件分别代表什么语义？为什么不能把流式收到一半断开的 `StreamDelta` 直接当成最终答案存入 MySQL？
3. 当用户在前端连发第二句话抢占了 `current_generation_id` 时，Go 端和 Python 端分别发生了什么？
