# 14　把一个循环拆成框架，哪些接口值得保留？

第 1 讲用一个函数跑通了查询。假设又来一个要求「有明确工单号就查，没有就先请用户补充」。若每次改业务策略都要复制整段循环，权限修复和日志修复很快会散落在多个版本里。这里尝试保留统一执行顺序，只替换决定下一步的策略。

## 重读 Hello-agent 第七章

```mermaid
flowchart TD
  U[输入] --> R[统一运行循环]
  R --> M[本次会话消息]
  M --> P[可替换的决策策略]
  P -->|给出答案| F[结束]
  P -->|提出动作| X[权限和工具注册表]
  X --> M
```

原稿中的 `Message` 让消息可以带角色、内容和元数据。`Config` 集中轮次、超时等运行约束。`HelloAgentsLLM` 负责适配不同模型，`Agent` 负责组织一次执行。这里缩到两个类，消息先用不可变的二元组表示，方便看清状态归属。

```python
from abc import ABC, abstractmethod

class Agent(ABC):
    @abstractmethod
    def decide(self, history):
        """返回动作名及参数，finish 表示提供候选答案。"""

    def run(self, question, tools, budget=3):
        history = [("user", question)]
        for _ in range(budget):
            name, arg = self.decide(tuple(history))
            history.append((name, arg))
            if name == "finish":
                return arg, history
            if name not in tools:
                return "工具不可用", history
            history.append(("result", tools[name](arg)))
        return "已达到轮次上限", history

class Lookup(Agent):
    def decide(self, history):
        kind, value = history[-1]
        if kind == "result":
            return "finish", value
        if not (value.isascii() and value.isdecimal()):
            return "finish", "请提供工单号"
        return "find", int(value)

toolbox = {"find": lambda n: {17: "小林"}.get(n, "未查到")}
agent = Lookup()
first, log1 = agent.run("17", toolbox)
second, log2 = agent.run("谁负责", toolbox)
assert first == "小林" and second == "请提供工单号"
assert len(log1) == 4 and len(log2) == 2
assert agent.run("17", {})[0] == "工具不可用"
assert agent.run("17", toolbox, 1)[0] == "已达到轮次上限"
print(log1)
```

这次 `run` 把原先「有无工具调用」的判断具体化为一个动作名。`Lookup` 只接受纯数字字符串，作为无需模型的测试替身。`toolbox` 里只有一个事先允许的只读函数。真实写操作还需要逐次核实参数和授权，见[[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/02-Agent核心工程机制/05-权限判断与Hooks|执行前裁决]]。

## 抽象类解决了什么

原稿花了很长篇幅讲装饰器。这里可以只抓一个事实，根据 [Python 的抽象基类文档](https://docs.python.org/3/library/abc.html)，继承 `ABC` 并用 `@abstractmethod` 标记方法后，尚未补齐抽象方法的子类无法实例化。它不能替你判断返回值是否符合业务要求。即使 `decide` 每次都返回同一个动作，类照样能实例化，所以仍需要最后那个预算测试。

把 `history` 放在 `run` 里面，每个问题从新列表开始。若要多轮跟进，应该显式传入会话历史，按会话隔离。单纯复制一个列表只会复制最外层；内部若是可变字典，对副本中的字典赋值仍可能修改原对象。

## 哪些差异值得保留在策略里

| 范式 | 每次决定下一步时需要的状态 |
|---|---|
| SimpleAgent | 当前输入和已有对话 |
| ReActAgent | 当前缺口与上一次工具观察 |
| PlanAndSolveAgent | 整体计划、当前步骤、各步产物 |
| ReflectionAgent | 候选答案、评审证据、剩余修订次数 |
| FunctionCallAgent | 工具声明、调用编号、待返回的结果 |

**扩展练习**　给 `tools["find"]` 换一个会记录次数的测试函数，先跑「谁负责」再跑「17」。应只看到一次调用。如果两个问题都调用了工具，先查 `decide`；若两个问题拿到同一段历史，先查 `run`。

---

[[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/00-Agent原理与工程实践总目录|课程地图]]  · 上一讲 [[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/03-复杂Agent系统/13-Agent Teams与协作协议|13-Agent Teams与协作协议]]  · 下一讲 [[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/04-主流Agent框架/15-LangGraph与条件路由|15-LangGraph与条件路由]]

