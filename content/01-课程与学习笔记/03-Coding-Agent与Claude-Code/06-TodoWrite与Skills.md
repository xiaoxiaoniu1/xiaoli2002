# 06　TodoWrite 只是一个普通工具，为什么会改变执行过程？

原稿用批量修改命名风格说明长任务的困难。模型改了三个文件，测试报错，随后一直修那两个失败用例，忘了最初还有哪些模块要处理。即使历史里还保存着用户要求，当前这轮最显眼的也可能只是报错。

## 一条清单怎样重新进入决策

s05 的 `TodoManager.update` 先校验整份清单，再替换内存里的旧值。渲染后的清单作为工具结果进入下一轮。该课示例中，连续三个工具调用轮次没有更新待办时，宿主会附加提醒。三个轮次是样例参数，任务短或工具昂贵时不一定值得采用。

```mermaid
flowchart LR
  G[剩余目标] --> T[更新清单]
  T --> M[展示当前步骤和待办]
  M --> W[执行实际工具]
  W --> E[测试或业务证据]
  E --> G
```

注意这个循环有两份状态。清单记录模型声称做到哪一步，代码、文件和测试结果记录真实进度。清单中出现勾号只说明状态字段变了。

## 实验：拒绝一次错误更新，保住之前的进度

```python
def update(previous, proposed, evidence):
    if proposed.keys() != previous.keys():
        return previous
    if list(proposed.values()).count("doing") > 1:
        return previous
    for job, status in proposed.items():
        if status not in {"todo", "doing", "done"}:
            return previous
        if status == "done" and job not in evidence:
            return previous
    return proposed.copy()

state = {"改名": "doing", "测试": "todo"}
claim = {"改名": "done", "测试": "doing"}
assert update(state, claim, set()) == state
state = update(state, claim, {"改名"})
assert update(state, {"测试": "done"}, {"测试"}) == state
print(state)
```

这是一个任务集合固定的练习，额外加入了证据门槛，原稿的通用管理器允许整表替换。第三个断言保护了「改名」这一项。若真的要改变目标，最好把取消或新增任务作为显式操作，保留变更理由。

## 什么时候需要 Skill

假定团队反复处理同类发布检查。清单写「确认数据库变更」，Skill 记录怎么做，例如先识别迁移脚本，再核对兼容性，最后验证回滚方案。s07 先放入名称和简短用途，选中后再读正文。这样可以把长期可复用的操作说明和本次目标拆开。

| 常见疑问 | 需要的对象 | 最小内容 |
|---|---|---|
| 这次还漏了哪一步 | Todo | 任务及当前状态 |
| 同类问题通常怎么处理 | Skill | 触发条件、步骤、校验方法 |
| 谁真正读取文件 | Tool | 参数与执行函数 |
| 谁独立调查迁移风险 | Subagent | 委派目标、能力范围和返回结果 |

若 20 份技能正文各 800 个 token，全部加入约占 16,000。每份描述 30 个 token，只加载一份正文则约为 1,400。节省的前提是描述足以选对技能，且本次确实只用其中一份。若描述都叫「代码助手」，模型可能先后打开十几份正文才找到正确步骤。

**反问**　上下文压缩后只剩「已加载发布检查技能」，能直接继续操作吗？不能。还要保留来源、版本和当前步骤，必要时重新加载具体要求。技能中的操作说明也不自动赋予工具权限。

---

[[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/00-Agent原理与工程实践总目录|课程地图]]  · 上一讲 [[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/02-Agent核心工程机制/05-权限判断与Hooks|05-权限判断与Hooks]]  · 下一讲 [[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/02-Agent核心工程机制/07-上下文预算与压缩|07-上下文预算与压缩]]

