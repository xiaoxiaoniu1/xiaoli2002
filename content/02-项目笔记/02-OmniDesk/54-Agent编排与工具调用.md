---
tags:
  - 学习/项目路线
  - 项目/OmniDesk
  - LangGraph
  - gRPC
---

# 04-Agent 编排与工具调用（LangGraph + gRPC 幂等回调）

[[02-项目实战笔记/OmniDesk/00-学习路线与进度|返回总导读]] · [[02-项目实战笔记/OmniDesk/Part 5-智能客服实现/03-智能客服知识库：搭建、更新与混合检索重排全流程教程|上一篇：03-智能客服知识库]] · [[02-项目实战笔记/OmniDesk/Part 5-智能客服实现/05-上下文管理与多模态处理|下一篇：05-上下文管理与多模态处理]]

---

## 一、 双栈协同职责：为什么“Python 负责思考规划，Go 负责锁、接力与写库”？

在 OmniDesk 中，一轮智能体回复由 Go `internal/eventbus/`（`ai_handler.go`、`history.go`、`stream.go`、`reply.go`）与 Python `ai-python/app/agent/`（`graph.py`、`state.py`、`nodes.py`、`intent.py`、`context_compactor.py`、`history.py`、`vision.py`、`prompts.py`、`tools.py`、`tool_schemas.py`、`business.py`、`streaming.py`）接力完成：

1. **Go `eventbus` AI 调度层（会话并发总控与最终事实落库）**：
   - 持带 `ttl/3` 自动续期的 **`im:agent:lock:{convId}` Watchdog 分布式锁**，保证同一客户同一时刻绝不会有两个 AI 协程并发乱序生成；
   - 通过 `buildRequest` + `coalesce` 自动合并同会话末尾连续未回复的客户消息与媒体附件；
   - 维护 `agent_task`（`RUNNING -> SUCCEEDED / FAILED / ABANDONED`）生命周期；
   - 若流式途中客户插话产生新 `generation_id`，立即取消当前 gRPC 流，并在**不释放会话锁的前提下原地 `0ms` 接力（`runRelay` + `findPendingRelayTurn`，最多接力 `5` 次）**直接处理最新一轮！
2. **Python `AgentOrchestrator`（基于原生 `langgraph.graph.StateGraph`）**：
   - 驱动 8 节点有向状态图完成多模态预摘要、意图分流、多步工具规划与带溯源流式合成；
   - 需要修改工单或转人工时，携带确定性幂等单号 `operation_id` 经 `:50052` gRPC 回调 Go `BusinessToolService`。

---

## 二、 `LangGraph` 8 节点状态图流转与两阶段思考（Thinking）调优

```mermaid
stateDiagram-v2
    [*] --> intent_router
    intent_router --> direct_reply: CHITCHAT / GENERAL
    intent_router --> handoff_card: HANDOFF_HUMAN
    intent_router --> react_reason: DOMAIN_KNOWLEDGE / WORK_ORDER

    react_reason --> react_act: 模型发出 tool_calls
    react_act --> handoff_card: 调用了 transfer_to_human
    react_act --> react_reason: step < limit (观察写入 loop_messages 继续规划)
    react_act --> synthesize: step >= limit (标记 forced_synthesize 强制收敛)
    react_reason --> final_answer: 模型输出 READY 或已产出完整非思考草稿
    synthesize --> final_answer: 卸载工具进入最终作答

    direct_reply --> [*]
    handoff_card --> [*]
    final_answer --> [*]
    direct_reply --> fallback_handoff: 模型报错或断流截断
    react_reason --> fallback_handoff: 规划调用异常
    final_answer --> fallback_handoff: 检索底层不可用 或 finish_reason != stop (拒绝半截残文!)
    fallback_handoff --> [*]
```

### 三大性能与稳定性巧思
1. **规划与终答分离控制 `thinking`（提速 50%+）**：
   - 在 `react_reason` 选工具阶段（限制 `PLANNING_MAX_TOKENS = 512` 并启用纯文本早停）以及整个 `WORK_ORDER` 工单槽位收集阶段，显式关闭 `thinking`、`temperature = 0.1`——让模型干脆利落地输出 JSON 工具调用，不在“该不该查知识库”上空耗十几秒推理链；
   - 仅在 `DOMAIN_KNOWLEDGE` 进入最后 `final_answer` 综合多篇文档作答时，按配置开启深度思考（`temperature = 0.3`），将 `reasoning_content` 实时流式推送给前端展示思考过程（若非思考模式下 `react_reason` 已直接给出完整非 `READY` 草稿，则在 `final_answer` 直接复用，省去二次生成）。
2. **固定工具 Schema 顺序命中大模型 KV Cache 前缀缓存**：
   - `FIXED_TOOL_SCHEMAS` 的 6 个工具定义顺序严格固定，配合稳定的 System Prompt 前缀，使同一轮多步 ReAct 往返能够最大化命中 DeepSeek / 方舟服务端的 Prefix KV Cache，显著降低首 Token 延迟与输入计费。
3. **严苛的 `finish_reason` 完整性守卫（绝不存半截话）**：
   - 在 `ai-python/app/clients/llm.py` 中，如果流式 SSE 连接中途网络断开、触发敏感词截断或未收到显式 `STOP / TOOL_CALLS` 结束标志，即使前面已经流式推出了 200 个字，也**严禁发出 `FinalReplyResult`**，必须转入 `fallback_handoff` 节点发出 `FallbackHandoff` 降级卡片，保证写入 MySQL 永久历史的每一条回答都是完整可信的。

---

## 三、 六大工具清单、防提示词注入与全局证据编号

| 工具名 | 类型 | 执行位置 | 关键安全与幂等约束 |
| :--- | :--- | :--- | :--- |
| `search_knowledge` | 只读 | Python 直查 PGVector | 支持 `DIRECT / DECOMPOSE / STEP_BACK / HYDE`；返回文本包裹**不可信参考资料防注入声明**，严禁执行文档内伪造指令 |
| `inspect_attachment` | 只读 | Python 调火山方舟视觉 | **强制校验 `attachment_id` 必须在当前会话 `allowed_attachments` 白名单内**，防模型猜 ID 越权读他人图片 |
| `create_work_order` | **写副作用** | gRPC 回调 Go `:50052` | 覆盖 `bug.general`（建/改）与 7 类 `invoice.*`（仅新建）；写前登记 Go `agent_operation` WAL，`customer_id` 由服务端强制注入 |
| `cancel_work_order` | **写副作用** | gRPC 回调 Go `:50052` | 仅允许取消本人 `SUBMITTED / PROCESSING` 状态的 `bug.general` 工单，发票单硬拦截拒绝 |
| `query_work_orders` | 只读 | gRPC 回调 Go `:50052` | 仅查询当前可信 `customer_id` 名下近期工单，自动附带工单状态卡片 |
| `transfer_to_human` | **状态引导** | gRPC 回调 Go `:50052` | 产出转人工确认卡片并立即结束本轮状态图，交由客户点击确认进入排队 |

### 跨步唯一证据池与 `[资料 N]` 引用核验
当 Agent 连续执行 2~3 步 `search_knowledge` 时，`Evidence` 注册表会按 `(doc_id + 正文指纹)` 自动去重，并分配从 `1` 开始的全局单调编号 `[资料 1], [资料 2]...`。
- 模型作答时必须在句末标注 `[资料 N]`；
- 收尾时系统用正则提取正文中实际引用过的编号集合 `used_sources`（过滤掉模型瞎编的不存在编号），**只在消息底部的参考来源栏展示真正被回答引用到的权威文档链接**，随后剥离正文中的 `[资料 N]` 纯文本标记，既干净又可追溯！

---

## 四、 超时递增律与多模型冷却故障切换（Cooldown Rotation）

1. **分布式超时递增律**：
   - 单次工具调用超时（`8s`） $<$ 整轮 Agent 回复超时（**`60s`**） $<$ Watchdog 会话锁与 Outbox AI 租约保护窗口（**`120s`**）。
   - 如果把 Outbox 租约设得比 AI 回复超时还短，就会出现“第一个节点还在等大模型第 45 秒的回复，第二个节点以为它死了又抢走任务再调一次大模型”的灾难。严格递增的时间阶梯配合 Watchdog 续期从根本上消灭了并发重入。
2. **主备模型节点冷却轮询（`llm.py` `_ChatCandidate`）**：
   - 支持配置主模型（DeepSeek）+ 多个备用模型/多 API Key 候选池；
   - 一旦主模型在尚未吐出任何有效 chunk 前发生连接失败、`429` 限流或 `5xx` 故障，立即将该候选标记冷却（默认 `120s` 内自动排到队尾）并在本轮**零感知无缝切到下一个健康备用节点继续流式生成**；一旦恢复成功吐字则立即清除冷却标记。
