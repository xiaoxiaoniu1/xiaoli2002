# 15　LangGraph 的条件边为什么只负责选路？

旧笔记最后留了一个空的「代码分析」标题。前面写到三步问答的关键词提取，但还没有把查询、证据判断、重新查询和最终回答接成闭环。下面直接完成这个例子，并用本地小词典替代联网搜索，专门观察状态变化。

## 先写出状态的寿命

| 字段 | 写入者 | 何时改变 |
|---|---|---|
| question | 调用方 | 这次执行内保持原样 |
| query | 准备或改写节点 | 关键词重写时 |
| attempts | 检索节点 | 每查一次加一 |
| evidence | 检索节点 | 仅保留本次命中的条款 |
| answer | 回答节点 | 命中或预算用尽时 |

```mermaid
flowchart LR
  A[开始] --> B[准备关键词]
  B --> C[检索]
  C --> D{有证据或已查两次}
  D -->|否| E[重写关键词]
  E --> C
  D -->|是| F[给出证据或明确未知]
  F --> G[结束]
```

## 完整实验：命中、改写后命中、最终未命中

使用 Python 3.13 和 LangGraph 1.3.3 验证。运行环境需要安装 `langgraph`，无需模型密钥。条款和数字全部是练习数据。

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict, total=False):
    question: str
    query: str
    attempts: int
    evidence: str
    answer: str

def prepare(s):
    return {"query": s["question"].strip(), "attempts": 0}

def search(s):
    docs = {"退款期限": "第 4 条，14 天"}
    return {"evidence": docs.get(s["query"], ""),
            "attempts": s["attempts"] + 1}

def route(s):
    if s["evidence"] or s["attempts"] >= 2:
        return "answer"
    return "retry"

def rewrite(s):
    aliases = {"几天能退": "退款期限"}
    return {"query": aliases.get(s["query"], s["query"] + "规定")}

def answer(s):
    return {"answer": s["evidence"] or "未找到条款，需要人工核实"}

g = StateGraph(State)
g.add_node("prepare", prepare)
g.add_node("search", search)
g.add_node("rewrite", rewrite)
g.add_node("respond", answer)
g.add_edge(START, "prepare")
g.add_edge("prepare", "search")
g.add_conditional_edges("search", route,
                        {"retry": "rewrite", "answer": "respond"})
g.add_edge("rewrite", "search")
g.add_edge("respond", END)
app = g.compile()

for q, expected, steps in [
    ("退款期限", "第 4 条，14 天", 1),
    ("几天能退", "第 4 条，14 天", 2),
    ("能否补发", "未找到条款，需要人工核实", 2),
]:
    out = app.invoke({"question": q})
    assert (out["answer"], out["attempts"]) == (expected, steps)
    print(q, out["query"], out["attempts"], out["answer"])
```

## 沿着第二个输入逐节点检查

| 节点刚执行完 | query | attempts | evidence |
|---|---|---:|---|
| prepare | 几天能退 | 0 | 尚未写入 |
| search | 几天能退 | 1 | 空 |
| rewrite | 退款期限 | 1 | 空 |
| search | 退款期限 | 2 | 第 4 条，14 天 |
| respond | 退款期限 | 2 | 第 4 条，14 天 |

第一次查询后，`route` 返回 `retry`，映射表找到 `rewrite` 节点。第二次之后，`route` 返回 `answer`，实际写入 `answer` 字段的是 `respond` 节点。**路由函数返回标签，节点返回状态更新**。这就是为什么不应在路由里顺手修改最终答案。

## 三个容易藏起来的问题

1. **按消息数停止**。一轮工具调用可能产生多条消息。直接计数检索次数，才能精确限制外部请求。
2. **原地追加列表**。默认状态更新会替换对应字段。若希望多次更新累积消息，需明确指定合并规则，并返回增量，避免重复加入旧历史。
3. **只看最后一句**。首次未命中、改写未触发和改写后仍未命中都可能导致「未知」。同时记录查询词和尝试次数，才能定位是哪一条边走错了。

这里是显式工作流，词典改写可以替换成模型生成的候选词。无论改写由谁提出，次数上限和无证据时的退出条件都保留在图里。可查阅 [LangGraph 图 API](https://docs.langchain.com/oss/python/langgraph/graph-api) 与[工作流和 Agent 对比](https://docs.langchain.com/oss/python/langgraph/workflows-agents)。

**自测**　若查询「能否补发」时把 `attempts` 重置为 0，为什么流程无法沿预期路径停止？每次搜索后计数最多达到 1，且词典没有新词条，停止条件始终为假。系统级递归限制只能兜底，无法给用户正常的无证据答复。

---

[[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/00-Agent原理与工程实践总目录|课程地图]]  · 上一讲 [[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/04-主流Agent框架/14-手写Agent框架与接口设计|14-手写Agent框架与接口设计]]  · 下一讲 [[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/04-主流Agent框架/16-AutoGen、AgentScope与CAMEL|16-AutoGen、AgentScope与CAMEL]]

