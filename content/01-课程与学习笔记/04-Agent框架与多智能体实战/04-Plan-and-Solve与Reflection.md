# 04　先列计划，再用反例修正结果

一个客服团队想知道「本周工单的解决率」。若直接让模型写查询，最容易遗漏的是分母。统计创建于本周的工单，还是统计本周曾经处于待处理状态的工单？这两组记录可以完全不同。

## 计划应该暴露可检查的中间产物

[Plan-and-Solve](https://arxiv.org/abs/2305.04091)将制订计划和执行计划拆开。Hello-agent 进一步让执行器接收原问题、完整计划、已完成步骤和当前步骤。把这个做法放到业务里，可以把每步写成一份明确的输入输出约定。

1. **确认口径**。按本周新建的唯一工单计数，按周末最后状态判断是否已解决。得到时区与截止时间。
2. **筛选工单**。产出工单号集合。工单 A 和 B 属于本周，C 来自上周。
3. **重放事件**。按事件发生顺序更新每个工单的最终状态。需要处理关闭后再次打开的情况。
4. **汇总并验算**。没有工单时显示「无样本」，有工单时同时给出分子和分母。

若第二步发现创建时间缺失，就要回到第一步澄清替代口径。后续执行器不能擅自将最后更新时间当成创建时间。原来 `Plan-and-Slove` 笔记的异常处理分支少一级缩进，修复后还要让上游能区分「计划确实为空」和「计划解析失败」。

## 把列表形式的计划变成可以执行的步骤

原稿要求规划器输出一个列表。拿到列表后，还需要确认每一步都有对应能力、依赖顺序正确、最终结果存在。观察下面两个排列。

```python
def execute(plan, rows):
    state = {}
    for step in plan:
        if step == "分组":
            state["ids"] = {k for k, created_this_week in rows if created_this_week}
        elif step == "计数" and "ids" in state:
            state["total"] = len(state["ids"])
        else:
            return "需要重新规划"
    return state.get("total", "缺少最终结果")

source = [("A", True), ("A", True), ("C", False)]
assert execute(["分组", "计数"], source) == 1
assert execute(["计数", "分组"], source) == "需要重新规划"
assert execute([], source) == "缺少最终结果"
print(execute(["分组", "计数"], source))
```

两次计划都包含相同的操作，只有一种顺序能产出分母。这里用显式分支演示两个已支持的动作。动作变多后，可以复用[[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/01-Agent基础与经典范式/02-函数调用与工具注册|工具注册表]]，避免直接执行模型生成的任意文本。

## 用一条反例驱动 Reflection

```mermaid
flowchart LR
  P[确定统计口径] --> D[先实现]
  D --> V{能通过反例吗}
  V -->|失败| E[给出输入 实际值 期望值]
  E --> D
  V -->|通过| R[保留回归用例]
```

```python
cohort = {"A", "B"}
events = [("A", "closed"), ("B", "closed"),
          ("A", "open"), ("C", "closed")]

def first_try(ids, log):
    ever_closed = {i for i, s in log if i in ids and s == "closed"}
    return len(ever_closed) / len(ids)

def revised(ids, log):
    last = {i: s for i, s in log if i in ids}
    if not ids:
        return None
    return sum(last.get(i) == "closed" for i in ids) / len(ids)

print(first_try(cohort, events), revised(cohort, events))
assert revised(cohort, events) == 0.5
assert revised(set(), []) is None
assert revised({"A"}, [("A", "closed"), ("A", "closed")]) == 1
```

第一次结果 1.0，修订后 0.5。反馈可以精确到「A 又打开了，最终状态应为 open」。如果评审只说「你可能算错了」，下一轮很难定位是哪一步。这个实验假定日志已经排序并截断到周末。现实中要先按业务时间和稳定序号确定先后。

## 什么情况下值得多跑一轮

模型自评可能重复最初的偏见。让外部测试、数据库约束或独立样本提供反馈，保留每次失败的最小反例。若连续两次反馈没有新增证据，且候选答案相同，应当停止并交代不确定性。

[Reflexion](https://arxiv.org/abs/2303.11366)还讨论了把反馈写成语言记忆，供后续尝试使用。这里的示例只做一次结果修订，权重没有变化；更新策略参数属于[[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/05-Agent评测与优化/18-Agentic RL从示范到组内优势|强化学习]]。

**换个条件**　用户改问「本周至少解决过一次的比例」。第一次实现还错吗？对这批已限定时间和人群的数据，第一次实现恰好符合新口径。测例和验收口径必须一起变。

---

[[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/00-Agent原理与工程实践总目录|课程地图]]  · 上一讲 [[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/01-Agent基础与经典范式/03-ReAct与工具反馈|03-ReAct与工具反馈]]  · 下一讲 [[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/02-Agent核心工程机制/05-权限判断与Hooks|05-权限判断与Hooks]]

