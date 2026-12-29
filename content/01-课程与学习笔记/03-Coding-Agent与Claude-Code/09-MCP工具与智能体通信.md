# 09　两个服务都叫 search，模型究竟调用了谁？

工单系统和手册系统都提供 `search`。一个接受工单号，一个接受关键词。把它们简单合并进同一个字典，后注册的函数会覆盖前者。这个问题把三件经常混在一起的事分开了。

- **模型的工具调用**表达「想调用哪个能力，参数是什么」。本地纯函数也能被模型选择。
- **MCP 客户端**负责从特定服务发现能力、发起请求、接收结果。模型通常不需要知道连接细节。
- **宿主程序**决定向模型展示哪些能力、使用什么名称、如何执行权限检查，以及如何把结果写回对话。

```mermaid
flowchart LR
  M[模型请求 docs_search] --> H[宿主核对权限与映射]
  H --> C[手册客户端]
  C --> S[手册服务 search]
  S --> C
  C --> H
  H --> R[回填原调用号]
  H -.另一个命名空间.-> T[工单客户端]
```

## s14 的模拟客户端到底验证了什么

`MOCK_SERVERS` 提供预定义数据，`connect_mcp` 获取清单，`assemble_tool_pool` 组装模型可见工具，`make_mcp_handler` 把本地名字绑定到远端名字。逐行读这部分时，可以先把网络请求抽掉，单独验证路由。

```python
servers = {
    "tickets": {"search": lambda value: f"工单 {value}"},
    "docs": {"search": lambda value: f"手册 {value}"},
}

def bind(server, remote):
    def call(value):
        return servers[server][remote](value)
    return call

handlers = {}
for server, tools in servers.items():
    for remote in tools:
        local = f"{server}_{remote}"
        if local in handlers:
            raise ValueError("工具名冲突")
        handlers[local] = bind(server, remote)

assert handlers["tickets_search"]("17") == "工单 17"
assert handlers["docs_search"]("退款") == "手册 退款"
print(sorted(handlers))
```

为什么用 `bind`？若直接在循环里写一个引用 `server` 和 `remote` 的匿名函数，调用时它们可能已经指向最后一组值。这里每次调用 `bind` 都保留独立参数。两条断言刻意使用同名远端工具，能发现后者覆盖前者的问题。这个实验没有建立网络连接，也没有验证协议兼容性。

## 真正连接时，要看协议版本

[2025-11-25 生命周期](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle)中的初始化流程包含 `initialize` 和 `notifications/initialized`。读旧课的时序图时要看清版本。[2026-07-28 基础规范](https://modelcontextprotocol.io/specification/2026-07-28/basic)采用无状态设计，请求需要自带必要的元数据，不能依赖同一连接上的前一个请求建立隐含上下文。

按[工具规范](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)，`tools/list` 发现工具，`tools/call` 调用工具。列表可能分页、变更或因调用者可见范围不同而不同。缓存至少要区分服务及授权范围，过期后重新发现。网络层请求号用于配对一次往返，业务请求号用于辨认一次需要去重的写入，两者不能混用。

## 第十章里的 A2A 和 ANP 放在哪里

当目标变成「委托另一个智能体核查本次退款并回传材料」，需要表达任务状态、补充输入和产物归属。[A2A 的概念说明](https://a2a-protocol.org/latest/topics/key-concepts/)把 Agent Card、消息、任务和产物分开。若关注跨组织的智能体身份与服务发现，可以继续读 [ANP 项目说明](https://github.com/agent-network-protocol/AgentNetworkProtocol)。同一套系统可以先委托任务，再由接收方调用工具，不必三选一。

**排错题**　手册服务能返回工具列表，但模型看不到 `docs_search`。先对照原始列表、权限过滤结果和送给模型的最终清单。若三处都存在，再排查模型选取问题。

---

[[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/00-Agent原理与工程实践总目录|课程地图]]  · 上一讲 [[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/02-Agent核心工程机制/08-长期记忆与检索增强|08-长期记忆与检索增强]]  · 下一讲 [[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/03-复杂Agent系统/10-Subagent与上下文隔离|10-Subagent与上下文隔离]]

