---
tags:
  - 学习/项目路线
  - 项目/OmniDesk
  - 工单状态机
  - WAL分布式补偿
---

# 06-客服工单系统从零读懂：发票工单 + Bug 工单完整教程

[[02-项目实战笔记/OmniDesk/00-学习路线与进度|返回总导读]] · [[02-项目实战笔记/OmniDesk/Part 5-智能客服实现/05-上下文管理与多模态处理|上一篇：05-上下文管理与多模态处理]] · [[02-项目实战笔记/OmniDesk/Part 5-智能客服实现/07-RAGAS评测|下一篇：07-RAGAS 评测]]

工单模块（`backend-go/internal/service/ticket/`、`service/agentgov/` 与 `grpcserver/tool_server.go`）是整个项目最能体现 **Go 后端事务功底、状态机并发控制与 AI 写操作一致性治理** 的王牌模块。

---

## 一、 两大业务域（8 个场景）为什么要设计截然不同的准入策略？

OmniDesk 用一套统一的 `work_order` + `work_order_event` 双表架构承载 **7 类财务发票工单** 与 **1 类产品 Bug 反馈工单**，但按业务风险等级实施差异化管控：

| 对比维度 | 发票域（7 个 `invoice.*` 场景） | 故障域（`bug.general` 场景） |
| :--- | :--- | :--- |
| **包含场景编码** | `invoice.reissue`（重开）、`invoice.resend`（重发邮箱）、`invoice.vat_special`（专票申请）、`invoice.public_transfer`（对公转账开票）、`invoice.harmonyos`（鸿蒙订单开票）、`invoice.merge`（多笔合并开票）、`invoice.stuck`（开票卡住催办） | `bug.general`（通用产品故障与异常反馈） |
| **建单准入原则** | **严进严审**：各场景独立必填白名单（如 15~20 位大写税号、两位小数正金额、合并流水号去重 $\ge 2$ 条），且默认开启 `require_confirm` 要求向客户二次确认后才落库 | **宽进快建**：只需标题摘要与问题现象描述即可快速建单安抚客户，环境信息与复现附件均可后续补充 |
| **客户修改与撤回** | **硬拦截禁止**：一旦创建，仅允许查询进度，**不可通过对话修改，也不可由客户撤回取消**（定义为 `IRREVERSIBLE` 不可逆财务单据） | **支持多轮演进**：在 `SUBMITTED / PROCESSING` 状态下支持携带 `work_order_id` 更新字段/追加去重附件，也支持客户主动取消（定义为 `REVERSIBLE`） |

---

## 二、 五态工单状态机与悲观/乐观并发控制

```mermaid
stateDiagram-v2
    [*] --> SUBMITTED: 客户经 Agent 创建工单 (写 CREATED 流水)
    SUBMITTED --> PROCESSING: 后台坐席点击 ACCEPT (受理)
    SUBMITTED --> COMPLETED: 后台坐席直接办结 COMPLETE
    SUBMITTED --> CANCELLED: 客户主动撤回 或 WAL 孤儿自动回滚 (仅 bug.general)
    PROCESSING --> PROCESSING: 客户补充 Bug 信息 或 坐席 UPDATE_PROGRESS
    PROCESSING --> COMPLETED: 坐席办结 COMPLETE (记录 finished_at)
    PROCESSING --> CANCELLED: 客户主动撤回 (仅 bug.general)
    COMPLETED --> CLOSED: 坐席归档关单 CLOSE
```

*(注：坐席后台的 `ADD_NOTE` 追加备注动作在包括 `CLOSED / CANCELLED` 在内的所有状态均可执行，仅写 `work_order_event` 流水并清除坐席未读标记，不改变工单主状态。)*

### 并发更新为什么同时用 `FOR UPDATE` 与乐观锁 `version`？
- 当客户在前端发消息补充 Bug 截图的同时，后台坐席恰好点“办结（`COMPLETE`）”或“关闭（`CLOSE`）”：
  - Go `ticket.Service` 在事务内先按主键锁定工单行读取当前 `status` 与 `version`，校验状态仍属于可编辑集（`SUBMITTED / PROCESSING`），随后在 `UPDATE work_order SET ..., version = version + 1 WHERE id = ? AND version = ? AND status IN ('SUBMITTED','PROCESSING')` 上施加双重条件；
  - 若后台坐席每次打开详情页提交动作时携带了旧 `version`，一旦期间客户刚刚补充过新截图使 `version + 1`，坐席的旧版本覆盖请求会因 `RowsAffected == 0` 被精准拦截提示刷新，绝不会把客户刚补的证据静默抹掉！

---

## 三、 大模型调工具最容易闯的三个祸，服务端怎么硬兜底？

**铁律：永远不要把数据合法性与权限安全寄托在大模型的 System Prompt 上！**

1. **防越权身份伪造（可信上下文注入）**：
   - 工具入参 Schema 中根本不让大模型自由决定操作谁的工单；`customer_id`、`conversation_id`、`session_id`、`generation_id` 全部由服务端从已鉴权的会话运行时注入 `ToolOperationContext`。查单、改单、撤单、关联附件统统强制核对 `row.CustomerID == actor.CustomerID`。
2. **防模型拿“未知 / 暂无 / N/A”瞎凑必填项（18 个占位词硬拦截）**：
   - 大模型没问出客户税号时，极喜欢自己填 `"tax_no": "未知"` 或 `"暂无"` 强行调建单接口。
   - `ticket/validator.go`、`rules.go` 与 `values.go` 内置了 18 个中英文占位词黑名单（`未知/无/暂无/不清楚/不知道/待补充/未提供/null/none/n/a/na/nil/undefined/tbd/todo/-/--//`）及有序场景字段白名单：必填项填占位词直接判为 `missing_fields`，选填项填占位词判为 `invalid_fields`；
   - **关键交互闭环**：校验未通过时，gRPC **不抛网络异常，而是返回结构化业务结果（`ok=false`，附带具体缺失/非法字段说明）**，大模型读到这条清晰的 Tool Observation 后就会自然地向客户开口追问缺失的税号或订单号！
3. **三道幂等防重墙（杜绝重复建单）**：
   - **第一道（同轮重试幂等）**：`idempotency_key = "{generation_id}:{scene_code}"`，模型或网络在同一轮回复内重复调用直接幂等返回已建工单；
   - **第二道（跨轮短窗指纹防重）**：对归一化后的核心业务字段计算 SHA-256 `biz_dedup_hash`，默认 **10 分钟窗口内**同一客户在同一场景存在未结单（`SUBMITTED / PROCESSING`）的相同内容工单时，返回 `DUPLICATE_ACTIVE_ORDER` 友好提示已有单号；
   - **第三道（数据库唯一索引兜底）**：`uk_work_order_idempotency` 与 `uk_work_order_ticket_no` 唯一约束防止极端并发穿透。

---

## 四、 写工具 WAL 预写日志、只读对账与孤儿工单自动补偿（`agentgov`）

试想这样一个极端分布式故障：
> Python Agent 调 Go `:50052` `CreateWorkOrder` 创建了一张 Bug 工单，Go 数据库其实已经提交成功生成了工单 `#108`，但在回传 gRPC 响应的瞬间网络闪断超时，或者紧接着大模型在 `synthesize` 流式总结时崩溃了——结果客户屏幕上只看到“系统繁忙请重试”，**客户根本不知道后台已经偷偷帮他建了一张 `#108` 孤儿工单**！

OmniDesk 在 `backend-go/internal/service/agentgov/`（`wal.go`、`task.go`、`reconcile.go`、`compensate.go`）中用 **`agent_task` + `agent_operation` 双表 WAL 与后台对账补偿状态机** 彻底闭环了这个问题：

```mermaid
flowchart TD
    CALL["Python 携带 operation_id = taskId:stepNo:toolCallId\n回调 Go :50052 写工具"] --> WAL["1. 执行前先写 agent_operation (status = PENDING)\n若已 SUCCESS 直接 REPLAY；若 UNKNOWN 阻断盲目重试!"]
    WAL --> EXEC["2. 执行 ticket.Service 建单/撤单事务"]
    EXEC -->|"明确成功"| OK["更新 operation = SUCCESS\n记录 external_ref = work_order_id"]
    EXEC -->|"明确业务校验失败"| FAIL["更新 operation = FAILED"]
    EXEC -->|"超时 / 进程崩溃遗留"| UNK["保持 PENDING(超时) / UNKNOWN"]

    UNK --> REC["3. 后台 Reconcile 定时对账 (只读查库，严禁重放工具!)\n按 customer_id + source_message_id + scene_code 核验业务事实"]
    REC -->|"库中未建单"| SAFE_FAIL["改标 FAILED (可安全重试)"]
    REC -->|"库中确已建单"| REC_OK["改标 SUCCESS (补齐 external_ref)"]

    OK & REC_OK --> CHECK{"4. 后台 Compensate 孤儿副作用巡检:\n① 所属 agent_task 为 FAILED 或 ABANDONED\n② user_visible == 0 (客户从未看见结果!)\n③ 已过宽限期且 side_effect == REVERSIBLE"}
    CHECK -->|"三项全满足 (新建的孤儿 Bug 单)"| ROLLBACK["自动调用 ticket.CancelForAgentRollback\n以 SYSTEM / agent_rollback 撤销孤儿工单 -> COMPENSATED"]
    CHECK -->|"不可逆发票单 或 已结单"| MANUAL["标记 MANUAL 转后台运营人工审计核实"]
```

> [!warning] 面试必背的两条红线规则
> 1. **对账协程只做只读事实核验，绝不重放 Agent 工具**：如果超时未确认就直接重放工具，可能触发二次副作用或发出乱序卡片；先查 `work_order` 真实落库结果才能把 `UNKNOWN` 收敛为确定的 `SUCCESS` 或 `FAILED`。
> 2. **一旦 `user_visible == 1`，永不自动回滚**：在 `eventbus/reply.go`（`persistReply` -> `finishTurn`）最终把 AI 回复消息写入 MySQL 的同一个事务里，会将 `agent_task.user_visible` 置为 `1`（`MarkUserVisible` 还会把任何尚未执行的待补偿项直接锁死为 `MANUAL`）。**客户已经亲眼看到“工单 #108 创建成功”后，系统绝不能在后台悄悄把它撤掉！**
