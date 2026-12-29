# 05　一次工具调用，谁有权让它停下？

设模型打算给工单 17 追加一条内部备注。用户只要求「帮我整理一份草稿」。即使工具名称、参数和内容都正确，写入仍超出了这次请求。先弄清调用的实际效果，才能决定能否运行。

## 从 s03 的权限检查走到 s04 的 Hook

s03 在循环里判断权限，s04 将这类逻辑挂到执行前后。读代码时要分清 `register_hook` 和 `trigger_hooks`。前者保存函数引用，后者在指定时机按顺序执行。若某个 Hook 返回值会导致短路，注册顺序就会影响后续 Hook 能否看到这次请求。

```mermaid
flowchart TD
  A[收到调用] --> B[核实主体 目标 参数]
  B --> C{执行前裁决}
  C -->|不允许| D[记录拒绝]
  C -->|缺少授权| E[停下并展示拟执行效果]
  C -->|可执行| F[实际执行]
  F --> G[记录成功或失败]
  D --> H[返回状态]
  E --> H
  G --> H
```

三个问题必须分开。用户是否表达了写入意图？当前身份是否有权修改这条工单？请求里最终要写的内容是否与已确认版本一致？任一层的肯定都不能替代其他层。文本提醒可以帮助模型少犯错，最终裁决由持有资源的一方执行。

## 实验：确认后悄悄换了目标怎么办

```python
def scope(req):
    if req[0] != "add_note" or req[1] not in {17, 18}:
        return "deny"

def consent(req):
    if req != ("add_note", 17, "请补充时间"):
        return "ask"

before = [scope, consent]
audit, notes = [], []

def invoke(req):
    verdict = "allow"
    for check in before:
        answer = check(req)
        if answer is not None:
            verdict = answer
            break
    if verdict == "allow":
        notes.append(req)
    audit.append((req[0], req[1], verdict))
    return verdict

assert invoke(("add_note", 17, "请补充时间")) == "allow"
assert invoke(("add_note", 18, "请补充时间")) == "ask"
assert invoke(("add_note", 19, "请补充时间")) == "deny"
assert len(notes) == 1 and len(audit) == 3
print(audit)
```

三条记录分别是 allow、ask、deny。这里用固定元组模拟单次已确认内容，写入只追加到内存。若把审计逻辑注册成最后一个普通的执行前 Hook，前两道检查触发短路时，最值得排查的两条记录反而消失了。因此最终裁决的记录应放在汇合点。实际系统还要绑定操作人、授权时效和请求编号，并在业务服务核验权限。

## 排查三个容易误读的现象

- **执行前被拒绝**。可返回「未执行」，再决定是否改成给用户展示草稿。
- **工具调用超时**。写入结果未知，需要按请求编号核对。此时立即重试可能产生第二条备注。
- **执行后日志写入失败**。工具的业务效果可能已经发生，不能因为日志缺失就断言操作没发生。

**自测**　生成一条完整的审核记录需要保存客户原话吗？本例只需工具名、目标、裁决、请求标识和时间等必要字段。确有复核内容的需求时，使用受控证据引用，减少日志中的敏感信息。

---

[[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/00-Agent原理与工程实践总目录|课程地图]]  · 上一讲 [[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/01-Agent基础与经典范式/04-Plan-and-Solve与Reflection|04-Plan-and-Solve与Reflection]]  · 下一讲 [[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/02-Agent核心工程机制/06-TodoWrite与Skills|06-TodoWrite与Skills]]

