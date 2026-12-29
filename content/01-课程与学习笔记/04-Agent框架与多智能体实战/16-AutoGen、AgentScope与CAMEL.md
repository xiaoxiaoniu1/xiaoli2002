# 16　轮到谁发言，哪些人能听到，谁负责验收？

把同一项任务交给一个小组「根据两份材料写一页产品说明，不能加入没有来源的数字」。团队架构首先改变信息怎么走，其次才影响调用多少个模型。原稿里的三个框架各有一个适合拆开的例子。

## AutoGen：开发团队按什么条件停下

原稿把产品经理、工程师、审查员和用户代理放在一起。按 [AutoGen Teams 教程](https://microsoft.github.io/autogen/stable/user-guide/agentchat-user-guide/tutorial/teams.html)，`RoundRobinGroupChat` 让参与者依次发言。想象产品经理写规格，工程师交付，审查员发现缺项。此时即使完成一轮，规格仍未满足。

```mermaid
flowchart LR
 A[产品经理列要求] --> B[工程师交付]
 B --> C[审查员给出证据]
 C --> D{验收通过}
 D -->|否| B
 D -->|是| F[交付]
```

为对话设置消息上限来限制成本，再单独运行验收检查。仅靠文本包含某个终止词容易误判，因为审查意见也可能引用那个词。原稿的完整代码在 `create_openai_model_client` 等函数处丢失缩进，复现时应先把函数体、检查分支和异常处理分别恢复到正确层级。

## AgentScope：狼人杀里的消息该发给谁

原稿用狼人杀来说明角色协作。公开发言所有玩家都能看到，夜间查验只有指定玩家知道。[AgentScope 的 MsgHub 教程](https://doc.agentscope.io/tutorial/task_pipeline.html)描述了同一广播范围内的消息分发。若把全体玩家加入一个范围，再把查验结果发进去，角色提示写得再细也来不及。先在宿主层分开收件人。

原稿中 `SeerModelCN` 和 `HunterModelCN` 的类说明字符串应放到各自类体中。结构化输出可以限制目标为合法玩家，游戏主持还要检查这个动作是否发生在允许的阶段、发起者是否拥有相应角色。

## CAMEL：让一个角色提出要求，另一个角色负责解决

[CAMEL 的角色扮演示例](https://docs.camel-ai.org/cookbooks/advanced_features/agents_with_tools_from_Composio)可以与旧笔记里作家和心理学家的科普电子书案例对读。把「受众是初中生、只用提供的资料」交给提问方，写作方产出草稿，提问方再针对术语和出处追问。要防止二者约好一个双方都满意、却偏离原始任务的新目标。最终验收仍使用最早的任务说明。

## 实验：只改变收件人，能否重现信息泄露

下面只模拟消息分发和验收规则，不依赖这三个框架，也不启动模型。

```python
def deliver(members, audience, text):
    return {m: text for m in members if m in audience}

members = {"主持", "预言家", "村民"}
private = "查验结果已返回"
wrong = deliver(members, members, private)
right = deliver(members, {"主持", "预言家"}, private)
assert "村民" in wrong and "村民" not in right

def approved(author, result, checks):
    return author == "审查员" and result == "通过" and checks == {"来源", "受众"}

assert not approved("工程师", "通过", {"来源", "受众"})
assert not approved("审查员", "尚未通过", {"来源", "受众"})
assert approved("审查员", "通过", {"来源", "受众"})
print(sorted(right))
```

输出 `['主持', '预言家']`。这里把身份当作宿主已确认的输入，真实程序不能让发送者自己填一个「审查员」就获得审批权。

## 两个容易复制错的 Python 结构

把 AutoGen 示例里的客户端检查和 AgentScope 示例里的动态类型先缩到纯 Python。这样可以先排除缩进和作用域问题，再接入实际框架。

```python
def build_client(settings, factory):
    if not settings.get("model"):
        raise ValueError("缺少模型名")
    return factory(settings["model"])

def make_vote(available):
    choices = tuple(available)

    class Vote:
        """每次生成的类只认创建时的候选名单。"""
        def __init__(self, target):
            if target not in choices:
                raise ValueError("目标不在名单中")
            self.target = target

    return Vote

assert build_client({"model": "demo"}, str) == "demo"
RoundOne = make_vote(["甲", "乙"])
RoundTwo = make_vote(["乙"])
assert RoundOne("甲").target == "甲"
try:
    RoundTwo("甲")
except ValueError as e:
    assert str(e) == "目标不在名单中"
else:
    raise AssertionError("上一轮名单不应沿用")
```

构造客户端的 `return` 在函数体内、条件分支外。动态类的文档字符串和方法都在类体内，`return Vote` 则在类体外、函数体内。现场名单变了就重新创建这一轮的约束，并在动作提交时回到主持人的当前状态再确认一次。

**选型练习**　如果所有节点、条件和退出路径都能提前列清，可用[[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/04-主流Agent框架/15-LangGraph与条件路由|显式状态图]]。若角色需要持续交流，先确定轮次、可见性与验收，再挑满足这些规则的实现。仅凭角色数量无法判断哪种方法效果更好。

---

[[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/00-Agent原理与工程实践总目录|课程地图]]  · 上一讲 [[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/04-主流Agent框架/15-LangGraph与条件路由|15-LangGraph与条件路由]]  · 下一讲 [[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/05-Agent评测与优化/17-评测集、执行轨迹与代码验收|17-评测集、执行轨迹与代码验收]]

