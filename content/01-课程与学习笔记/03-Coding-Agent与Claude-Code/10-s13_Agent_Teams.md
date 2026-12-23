
_“一个 Agent 装不下整项工作时，就让队友分头完成。”_ — 持久队友、共享任务认领、可选 worktree 与协作协议。

**Harness 层**：Team（团队）— 多个 Agent 如何分工、共享状态，同时接受 Lead 控制。

这段代码是 learn-claude-code 的 **s13：Agent Teams（智能体团队）**。

这一节的核心是将原本单个 Agent Loop 的架构，扩展成多个可以独立运行、相互通信、持续领取任务的 Agent Loop。

这也正好对应你之前在 s12 中问过的问题：如何只启动一个 Python 程序，却让多个 Agent 并发执行任务。

# 问题

假设我们让 Agent 重构整个后端，工作涉及配置加载、认证和测试。一个 Agent 可以依次处理，但总耗时更长，早期细节也会逐渐离开上下文。

这类工作适合并行，可用户通常只描述目标，不会替运行时设计团队：

```
重构这个示例后端。清理配置加载、认证和测试，
保持现有接口，并确保测试通过。
```

Harness 需要回答一组相互关联的问题：

1. 谁判断并行是否有用，新增 Agent 又由谁确认？
2. 每个队友如何跨任务保留身份和上下文？
3. 结果如何自动返回 Lead，而不是让模型轮询收件箱？
4. 空闲队友能否直接接手 ready task，不再等待 Lead 逐项派发？
5. 并行修改可能冲突时，任务应该使用哪个工作目录？
6. 关机和计划审批如何成为可追踪、可执行的协议？

# 解决方案


![Agent Teams Overview|700](https://github.com/shareAI-lab/learn-claude-code/raw/main/s13_agent_teams/images/agent-teams-overview.svg)

s13 复用 s10 的基础工具、Hooks、Permission 和 Task System，并增加一套由 Lead 管理的团队运行时：

- **Lead** 负责用户对话，提出分工方案并等待确认。
- **队友** 运行独立 Agent Loop，在 WORK 和 IDLE 之间切换。
- **MessageBus** 通过文件收件箱传递普通消息、结果和控制事件。
- **运行时投递** 消费 Lead 的收件箱，把团队事件注入下一轮对话。
- **共享任务板** 让空闲队友发现 ready task，并在锁内完成认领。
- **可选 worktree** 在需要时把任务绑定到另一个工作目录；未绑定任务仍使用仓库目录。
- **类型化协议和计划闸门** 显式记录关机与审批状态，并在计划获批前阻止修改型工具。

任务图继续采用 s10 的两阶段契约。Lead 先为所有节点调用 `create_task`，再使用返回的运行时 ID 调用 `update_task(addBlockedBy=...)`，最后才分配 ready task。只有 Lead 能使用 `update_task`；队友只能列举、认领和完成任务，团队运行期间不能改写任务图结构。

s11 的后台任务和 s12 的定时任务没有被带入本章。它们不参与队友通信、任务认领或计划审批。

这些机制都属于 Team 这一层。任务发现不需要另一套 Agent Loop，worktree 也不会产生另一种 Agent。

# 工作原理

## 整体架构

![700](data:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system-body%2C%20ui-sans-serif%2C%20-apple-system%2C%20system-ui%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20Helvetica%2C%20%26quot%3BApple%20Color%20Emoji%26quot%3B%2C%20Arial%2C%20sans-serif%2C%20%26quot%3BSegoe%20UI%20Emoji%26quot%3B%2C%20%26quot%3BSegoe%20UI%20Symbol%26quot%3B%22%20font-weight%3D%22400%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(13%2C%2013%2C%2013\)%22%20viewBox%3D%220%200%20340%20318%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Crect%20x%3D%223%22%20y%3D%223%22%20width%3D%22334%22%20height%3D%22310%22%20rx%3D%2212%22%20fill%3D%22none%22%20stroke%3D%22%23888888%22%20stroke-dasharray%3D%225%204%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2220%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E5%90%8C%E4%B8%80%E4%B8%AA%20Python%20%E8%BF%9B%E7%A8%8B%3C%2Ftext%3E%3Crect%20x%3D%22125%22%20y%3D%2231%22%20width%3D%2290%22%20height%3D%2228%22%20rx%3D%226%22%20fill%3D%22%23888888%22%20fill-opacity%3D%22.12%22%20stroke%3D%22%23888888%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2249%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E7%94%A8%E6%88%B7%20%2F%20CLI%3C%2Ftext%3E%3Cpath%20d%3D%22M170%2059%20V76%22%20stroke%3D%22currentColor%22%20opacity%3D%22.6%22%2F%3E%3Cpath%20d%3D%22M166%2070%20L170%2076%20L174%2070%22%20fill%3D%22none%22%20stroke%3D%22currentColor%22%20opacity%3D%22.6%22%2F%3E%3Crect%20x%3D%2290%22%20y%3D%2277%22%20width%3D%22160%22%20height%3D%2251%22%20rx%3D%227%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.12%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2296%22%20font-size%3D%2213%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3ELead%20Agent%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%22113%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E4%B8%BB%E7%BA%BF%E7%A8%8B%20%C2%B7%20agent_loop\(\)%3C%2Ftext%3E%3Cpath%20d%3D%22M170%20128%20V144%20M58%20144%20H282%20M58%20144%20V163%20M170%20144%20V163%20M282%20144%20V163%22%20stroke%3D%22%23888888%22%20fill%3D%22none%22%2F%3E%3Cpath%20d%3D%22M54%20157%20L58%20163%20L62%20157%22%20fill%3D%22none%22%20stroke%3D%22%23888888%22%2F%3E%3Cpath%20d%3D%22M166%20157%20L170%20163%20L174%20157%22%20fill%3D%22none%22%20stroke%3D%22%23888888%22%2F%3E%3Cpath%20d%3D%22M278%20157%20L282%20163%20L286%20157%22%20fill%3D%22none%22%20stroke%3D%22%23888888%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22140%22%20font-size%3D%229%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%20stroke%3D%22none%22%3E%E5%88%9B%E5%BB%BA%E7%BA%BF%E7%A8%8B%3C%2Ftext%3E%3Crect%20x%3D%229%22%20y%3D%22164%22%20width%3D%2298%22%20height%3D%2266%22%20rx%3D%227%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.09%22%20stroke%3D%22%230d9488%22%2F%3E%3Ctext%20x%3D%2258%22%20y%3D%22183%22%20font-size%3D%2211%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E5%89%8D%E7%AB%AF%20Agent%3C%2Ftext%3E%3Ctext%20x%3D%2258%22%20y%3D%22200%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E7%8B%AC%E7%AB%8B%E7%BA%BF%E7%A8%8B%3C%2Ftext%3E%3Ctext%20x%3D%2258%22%20y%3D%22216%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E7%8B%AC%E7%AB%8B%20messages%3C%2Ftext%3E%3Cpath%20d%3D%22M58%20230%20V248%22%20stroke%3D%22%230d9488%22%20fill%3D%22none%22%2F%3E%3Crect%20x%3D%22121%22%20y%3D%22164%22%20width%3D%2298%22%20height%3D%2266%22%20rx%3D%227%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.09%22%20stroke%3D%22%230d9488%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22183%22%20font-size%3D%2211%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E5%90%8E%E7%AB%AF%20Agent%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%22200%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E7%8B%AC%E7%AB%8B%E7%BA%BF%E7%A8%8B%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%22216%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E7%8B%AC%E7%AB%8B%20messages%3C%2Ftext%3E%3Cpath%20d%3D%22M170%20230%20V248%22%20stroke%3D%22%230d9488%22%20fill%3D%22none%22%2F%3E%3Crect%20x%3D%22233%22%20y%3D%22164%22%20width%3D%2298%22%20height%3D%2266%22%20rx%3D%227%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.09%22%20stroke%3D%22%230d9488%22%2F%3E%3Ctext%20x%3D%22282%22%20y%3D%22183%22%20font-size%3D%2211%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E6%B5%8B%E8%AF%95%20Agent%3C%2Ftext%3E%3Ctext%20x%3D%22282%22%20y%3D%22200%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E7%8B%AC%E7%AB%8B%E7%BA%BF%E7%A8%8B%3C%2Ftext%3E%3Ctext%20x%3D%22282%22%20y%3D%22216%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E7%8B%AC%E7%AB%8B%20messages%3C%2Ftext%3E%3Cpath%20d%3D%22M282%20230%20V248%22%20stroke%3D%22%230d9488%22%20fill%3D%22none%22%2F%3E%3Crect%20x%3D%2212%22%20y%3D%22248%22%20width%3D%22316%22%20height%3D%2253%22%20rx%3D%227%22%20fill%3D%22%23888888%22%20fill-opacity%3D%22.06%22%20stroke%3D%22%23888888%22%2F%3E%3Cpath%20d%3D%22M117%20248%20V301%20M223%20248%20V301%22%20stroke%3D%22%23888888%22%20stroke-opacity%3D%22.4%22%2F%3E%3Ctext%20x%3D%2265%22%20y%3D%22269%22%20font-size%3D%2212%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E.tasks%2F%3C%2Ftext%3E%3Ctext%20x%3D%2265%22%20y%3D%22286%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E5%85%B1%E4%BA%AB%E4%BB%BB%E5%8A%A1%E6%9D%BF%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%22269%22%20font-size%3D%2212%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E.mailboxes%2F%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%22286%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E6%B6%88%E6%81%AF%E9%80%9A%E4%BF%A1%3C%2Ftext%3E%3Ctext%20x%3D%22275%22%20y%3D%22269%22%20font-size%3D%2212%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E.worktrees%2F%3C%2Ftext%3E%3Ctext%20x%3D%22275%22%20y%3D%22286%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E5%8F%AF%E9%80%89%E7%8B%AC%E7%AB%8B%E5%B7%A5%E4%BD%9C%E7%9B%AE%E5%BD%95%3C%2Ftext%3E%3C%2Fsvg%3E)

整个代码主要增加了以下机制：

![[Pasted image 20261202164048.png|700]]


## 如何实现多个 Agent Loop 并发

这是整个 s13 最重要的代码。

在 `spawn_teammate_thread()` 函数中：

```python
runtime = TeammateRuntime(
    name, role, prompt, task_id, require_plan
)

thread = threading.Thread(
    target=runtime.run,
    daemon=True
)

thread.start()
```

这里实际上只做了三件事：

- 创建一个新的 Agent 实例 `runtime`。
- 创建一个新的线程，让它负责执行 `runtime.run()`。
- 启动这个线程。

假设 Lead 连续调用三次 `spawn_teammate`，那么一个 Python 程序中就会存在一个主线程和三个 Teammate 线程。

![700](data:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system-body%2C%20ui-sans-serif%2C%20-apple-system%2C%20system-ui%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20Helvetica%2C%20%26quot%3BApple%20Color%20Emoji%26quot%3B%2C%20Arial%2C%20sans-serif%2C%20%26quot%3BSegoe%20UI%20Emoji%26quot%3B%2C%20%26quot%3BSegoe%20UI%20Symbol%26quot%3B%22%20font-weight%3D%22400%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(13%2C%2013%2C%2013\)%22%20viewBox%3D%220%200%20340%20178%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Ctext%20x%3D%2294%22%20y%3D%2214%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E6%97%B6%E9%97%B4%3C%2Ftext%3E%3Cpath%20d%3D%22M122%2011%20H325%20M320%207%20L325%2011%20L320%2015%22%20stroke%3D%22currentColor%22%20stroke-opacity%3D%22.5%22%20fill%3D%22none%22%2F%3E%3Ctext%20x%3D%224%22%20y%3D%2243%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3ELead%20%E4%B8%BB%E7%BA%BF%E7%A8%8B%3C%2Ftext%3E%3Cpath%20d%3D%22M83%2039%20H332%22%20stroke%3D%22%23888888%22%20stroke-opacity%3D%22.18%22%2F%3E%3Ctext%20x%3D%224%22%20y%3D%2277%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3E%E5%89%8D%E7%AB%AF%E7%BA%BF%E7%A8%8B%3C%2Ftext%3E%3Cpath%20d%3D%22M83%2073%20H332%22%20stroke%3D%22%23888888%22%20stroke-opacity%3D%22.18%22%2F%3E%3Ctext%20x%3D%224%22%20y%3D%22111%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3E%E5%90%8E%E7%AB%AF%E7%BA%BF%E7%A8%8B%3C%2Ftext%3E%3Cpath%20d%3D%22M83%20107%20H332%22%20stroke%3D%22%23888888%22%20stroke-opacity%3D%22.18%22%2F%3E%3Ctext%20x%3D%224%22%20y%3D%22145%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3E%E6%B5%8B%E8%AF%95%E7%BA%BF%E7%A8%8B%3C%2Ftext%3E%3Cpath%20d%3D%22M83%20141%20H332%22%20stroke%3D%22%23888888%22%20stroke-opacity%3D%22.18%22%2F%3E%3Crect%20x%3D%2284%22%20y%3D%2227%22%20width%3D%2264%22%20height%3D%2224%22%20rx%3D%224%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.2%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22116%22%20y%3D%2243%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E5%88%9B%E5%BB%BA%E5%9B%A2%E9%98%9F%3C%2Ftext%3E%3Crect%20x%3D%22252%22%20y%3D%2227%22%20width%3D%2278%22%20height%3D%2224%22%20rx%3D%224%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.2%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22291%22%20y%3D%2243%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E5%A4%84%E7%90%86%E7%BB%93%E6%9E%9C%3C%2Ftext%3E%3Crect%20x%3D%22152%22%20y%3D%2227%22%20width%3D%2296%22%20height%3D%2224%22%20rx%3D%224%22%20stroke%3D%22%23888888%22%20stroke-dasharray%3D%223%203%22%20fill%3D%22%23888888%22%20fill-opacity%3D%22.04%22%2F%3E%3Ctext%20x%3D%22200%22%20y%3D%2243%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E7%AD%89%E5%BE%85%E4%BA%8B%E4%BB%B6%3C%2Ftext%3E%3Crect%20x%3D%22110%22%20y%3D%2261%22%20width%3D%22121%22%20height%3D%2224%22%20rx%3D%224%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.15%22%20stroke%3D%22%230d9488%22%2F%3E%3Ctext%20x%3D%22170.5%22%20y%3D%2277%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E5%BC%80%E5%8F%91%E5%89%8D%E7%AB%AF%3C%2Ftext%3E%3Crect%20x%3D%22128%22%20y%3D%2295%22%20width%3D%22124%22%20height%3D%2224%22%20rx%3D%224%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.15%22%20stroke%3D%22%230d9488%22%2F%3E%3Ctext%20x%3D%22190%22%20y%3D%22111%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E5%BC%80%E5%8F%91%E5%90%8E%E7%AB%AF%3C%2Ftext%3E%3Crect%20x%3D%22146%22%20y%3D%22129%22%20width%3D%22130%22%20height%3D%2224%22%20rx%3D%224%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.15%22%20stroke%3D%22%230d9488%22%2F%3E%3Ctext%20x%3D%22211%22%20y%3D%22145%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E7%BC%96%E5%86%99%E6%B5%8B%E8%AF%95%3C%2Ftext%3E%3Ctext%20x%3D%22208%22%20y%3D%22171%22%20font-size%3D%2210%22%20fill%3D%22%230d9488%22%20text-anchor%3D%22middle%22%3E%E5%A4%9A%E4%B8%AA%20Agent%20%E7%9A%84%E6%89%A7%E8%A1%8C%E6%97%B6%E9%97%B4%E5%8F%AF%E4%BB%A5%E9%87%8D%E5%8F%A0%3C%2Ftext%3E%3C%2Fsvg%3E)

你不需要打开四个终端，也不需要启动四个 Python 程序。

由于 Agent 的主要耗时来自 LLM API 请求和工具执行，因此即使 Python 存在 GIL，多线程也可以有效实现这种 I/O 密集型任务的并发。

## 每个 Agent 如何独立运行

核心是 `TeammateRuntime` 类。

**独立的上下文**

```python
class TeammateRuntime:

    def __init__(self, name, role, prompt, ...):
        self.name = name
        self.system = ...
        self.messages = [
            {"role": "user", "content": prompt}
        ]
```

每个 Agent 都有自己的 `system prompt` 和 `messages`。

调用 LLM 时：

```python
response = client.messages.create(
    model=MODEL,
    system=self.system,
    messages=self.messages,
    tools=TEAMMATE_TOOLS,
    max_tokens=8000,
)
```

也就是说，虽然所有 Agent 使用相同的模型和 API Client，但是它们拥有不同的上下文。

![[Pasted image 20261202165312.png]]

它们并不直接共享完整的 `messages`。

**持续运行的 Agent Loop**

```python
def run(self):
    try:
        state = "continue"

        while state != "stop":
            if state == "idle" and not self.wait_for_work():
                break

            state = self.work()
```

这里的 `self.work()` 就相当于普通 Agent Loop 中的一次 LLM 请求及相应的工具执行。

区别在于，以前的 Agent Loop 没有工具调用就直接结束，而这里可以进入 `idle` 状态继续等待。

![700](data:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system-body%2C%20ui-sans-serif%2C%20-apple-system%2C%20system-ui%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20Helvetica%2C%20%26quot%3BApple%20Color%20Emoji%26quot%3B%2C%20Arial%2C%20sans-serif%2C%20%26quot%3BSegoe%20UI%20Emoji%26quot%3B%2C%20%26quot%3BSegoe%20UI%20Symbol%26quot%3B%22%20font-weight%3D%22400%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(13%2C%2013%2C%2013\)%22%20viewBox%3D%220%200%20340%20285%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Cdefs%3E%3Cmarker%20id%3D%22teamarrow%22%20markerWidth%3D%227%22%20markerHeight%3D%227%22%20refX%3D%226%22%20refY%3D%223%22%20orient%3D%22auto%22%3E%3Cpath%20d%3D%22M0%200%20L6%203%20L0%206%22%20fill%3D%22%23888888%22%2F%3E%3C%2Fmarker%3E%3C%2Fdefs%3E%3Crect%20x%3D%22112%22%20y%3D%225%22%20width%3D%22116%22%20height%3D%2232%22%20rx%3D%226%22%20fill%3D%22%23888888%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%23888888%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2225%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E5%88%9B%E5%BB%BA%20Teammate%3C%2Ftext%3E%3Cpath%20d%3D%22M170%2037%20V57%22%20stroke%3D%22%23888888%22%20marker-end%3D%22url\(%23teamarrow\)%22%2F%3E%3Crect%20x%3D%2296%22%20y%3D%2259%22%20width%3D%22148%22%20height%3D%2242%22%20rx%3D%226%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%230d9488%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2276%22%20font-weight%3D%22bold%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3EWORK%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%2291%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E8%B0%83%E7%94%A8%20LLM%20%E5%92%8C%E5%B7%A5%E5%85%B7%3C%2Ftext%3E%3Cpath%20d%3D%22M96%2079%20H30%20V46%20H170%20V58%22%20stroke%3D%22%23888888%22%20fill%3D%22none%22%20marker-end%3D%22url\(%23teamarrow\)%22%2F%3E%3Ctext%20x%3D%2265%22%20y%3D%2268%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E7%BB%A7%E7%BB%AD%E8%B0%83%E7%94%A8%3C%2Ftext%3E%3Cpath%20d%3D%22M170%20101%20V152%22%20stroke%3D%22%23888888%22%20marker-end%3D%22url\(%23teamarrow\)%22%2F%3E%3Ctext%20x%3D%22179%22%20y%3D%22119%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E6%9C%AC%E8%BD%AE%E6%97%A0%E5%B7%A5%E5%85%B7%E8%B0%83%E7%94%A8%3C%2Ftext%3E%3Ctext%20x%3D%22179%22%20y%3D%22132%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E5%8F%91%E9%80%81%E7%BB%93%E6%9E%9C%E6%88%96%E7%AD%89%E5%BE%85%E5%AE%A1%E6%89%B9%3C%2Ftext%3E%3Crect%20x%3D%2296%22%20y%3D%22154%22%20width%3D%22148%22%20height%3D%2248%22%20rx%3D%226%22%20fill%3D%22%23d97706%22%20fill-opacity%3D%22.09%22%20stroke%3D%22%23d97706%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22173%22%20font-size%3D%2212%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3EIDLE%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%22189%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E7%AD%89%E5%BE%85%E6%B6%88%E6%81%AF%20%2F%20%E6%89%AB%E6%8F%8F%E4%BB%BB%E5%8A%A1%E6%9D%BF%3C%2Ftext%3E%3Cpath%20d%3D%22M96%20178%20H35%20V90%20H95%22%20stroke%3D%22%230d9488%22%20fill%3D%22none%22%20marker-end%3D%22url\(%23teamarrow\)%22%2F%3E%3Ctext%20x%3D%2265%22%20y%3D%22142%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22%230d9488%22%3E%E6%96%B0%E4%BB%BB%E5%8A%A1%3C%2Ftext%3E%3Ctext%20x%3D%2265%22%20y%3D%22154%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22%230d9488%22%3E%E6%88%96%E6%B6%88%E6%81%AF%3C%2Ftext%3E%3Cpath%20d%3D%22M244%2080%20H301%20V253%20H230%20M170%20202%20V233%22%20stroke%3D%22%23888888%22%20fill%3D%22none%22%20marker-end%3D%22url\(%23teamarrow\)%22%2F%3E%3Ctext%20x%3D%22179%22%20y%3D%22221%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E6%94%B6%E5%88%B0%E5%85%B3%E9%97%AD%E8%AF%B7%E6%B1%82%3C%2Ftext%3E%3Crect%20x%3D%22112%22%20y%3D%22235%22%20width%3D%22116%22%20height%3D%2236%22%20rx%3D%226%22%20stroke%3D%22%23888888%22%20fill%3D%22%23888888%22%20fill-opacity%3D%22.1%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22250%22%20font-size%3D%2212%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3ESTOP%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%22263%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E7%BA%BF%E7%A8%8B%E9%80%80%E5%87%BA%3C%2Ftext%3E%3C%2Fsvg%3E)

**完成一轮对话，并不意味着这个 Agent 被销毁。** 这是 s13 最关键的设计。

## Agent之间如何通信？

代码实现了一个 `MessageBus`（消息总线）。

每个 Agent 都有自己的邮箱文件：

```python
.mailboxes/
├── lead.jsonl
├── frontend.jsonl
├── backend.jsonl
└── tester.jsonl
```

假设前端 Agent 想询问后端接口，它可以调用：

```python
send_message(
    to="backend",
    content="登录接口的返回格式是什么？"
)
```

底层会执行 `BUS.send()`，将消息写入 `backend.jsonl`。

消息大致如下：

```JSON
{
    "from": "frontend",
    "to": "backend",
    "content": "登录接口的返回格式是什么？",
    "type": "message"
}
```

后端 Agent 读取邮箱之后，会将消息加入自己的上下文：

```python
self.messages.append({
    "role": "user",
    "content": "[Message from frontend] ..."
})
```

这样下一次调用 LLM 时，模型就能看到前端 Agent 发来的问题。

![700](data:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system-body%2C%20ui-sans-serif%2C%20-apple-system%2C%20system-ui%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20Helvetica%2C%20%26quot%3BApple%20Color%20Emoji%26quot%3B%2C%20Arial%2C%20sans-serif%2C%20%26quot%3BSegoe%20UI%20Emoji%26quot%3B%2C%20%26quot%3BSegoe%20UI%20Symbol%26quot%3B%22%20font-weight%3D%22400%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(13%2C%2013%2C%2013\)%22%20viewBox%3D%220%200%20340%20157%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Crect%20x%3D%224%22%20y%3D%229%22%20width%3D%2284%22%20height%3D%2236%22%20rx%3D%226%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%2246%22%20y%3D%2231%22%20font-size%3D%2212%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3EFrontend%3C%2Ftext%3E%3Cpath%20d%3D%22M46%2045%20V94%22%20stroke%3D%22%23888888%22%20stroke-dasharray%3D%223%203%22%2F%3E%3Crect%20x%3D%22128%22%20y%3D%229%22%20width%3D%2284%22%20height%3D%2236%22%20rx%3D%226%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2231%22%20font-size%3D%2212%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3ELead%3C%2Ftext%3E%3Cpath%20d%3D%22M170%2045%20V94%22%20stroke%3D%22%23888888%22%20stroke-dasharray%3D%223%203%22%2F%3E%3Crect%20x%3D%22252%22%20y%3D%229%22%20width%3D%2284%22%20height%3D%2236%22%20rx%3D%226%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22294%22%20y%3D%2231%22%20font-size%3D%2212%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3EBackend%3C%2Ftext%3E%3Cpath%20d%3D%22M294%2045%20V94%22%20stroke%3D%22%23888888%22%20stroke-dasharray%3D%223%203%22%2F%3E%3Cpath%20d%3D%22M46%2045%20V70%20H294%20V94%22%20stroke%3D%22%230d9488%22%20stroke-width%3D%221.8%22%20fill%3D%22none%22%2F%3E%3Cpath%20d%3D%22M290%2087%20L294%2094%20L298%2087%22%20stroke%3D%22%230d9488%22%20fill%3D%22none%22%2F%3E%3Crect%20x%3D%22110%22%20y%3D%2260%22%20width%3D%22120%22%20height%3D%2220%22%20rx%3D%224%22%20fill%3D%22%23e2f3ee%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2273%22%20font-size%3D%2210%22%20fill%3D%22%2312634e%22%20text-anchor%3D%22middle%22%3E%E7%9B%B4%E6%8E%A5%E5%8F%91%E9%80%81%E6%B6%88%E6%81%AF%3C%2Ftext%3E%3Crect%20x%3D%224%22%20y%3D%2295%22%20width%3D%2284%22%20height%3D%2242%22%20rx%3D%226%22%20fill%3D%22%23888888%22%20fill-opacity%3D%22.06%22%20stroke%3D%22%23888888%22%2F%3E%3Ctext%20x%3D%2246%22%20y%3D%22111%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3Efrontend.jsonl%3C%2Ftext%3E%3Ctext%20x%3D%2246%22%20y%3D%22126%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E9%82%AE%E7%AE%B1%3C%2Ftext%3E%3Crect%20x%3D%22128%22%20y%3D%2295%22%20width%3D%2284%22%20height%3D%2242%22%20rx%3D%226%22%20fill%3D%22%23888888%22%20fill-opacity%3D%22.06%22%20stroke%3D%22%23888888%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22111%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3Elead.jsonl%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%22126%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E9%82%AE%E7%AE%B1%3C%2Ftext%3E%3Crect%20x%3D%22252%22%20y%3D%2295%22%20width%3D%2284%22%20height%3D%2242%22%20rx%3D%226%22%20fill%3D%22%23888888%22%20fill-opacity%3D%22.06%22%20stroke%3D%22%23888888%22%2F%3E%3Ctext%20x%3D%22294%22%20y%3D%22111%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3Ebackend.jsonl%3C%2Ftext%3E%3Ctext%20x%3D%22294%22%20y%3D%22126%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E9%82%AE%E7%AE%B1%3C%2Ftext%3E%3C%2Fsvg%3E)

## Agent如何自动领取新任务

这一部分是将 s10 的 Task System 和 Agent Teams 结合起来。

Lead 创建任务并记录在 `.tasks/` 中。

例如：

![[Pasted image 20261202171137.png]]

当某个 Teammate 进入空闲状态后，会执行：

```python
def wait_for_work(self):
    while True:
        inbox = BUS.wait_for_messages(
            self.name, IDLE_SCAN_INTERVAL
        )

        # 省略消息处理

        task = resumable_task(self.name)

        if not task:
            task = claim_next_task(self.name)

        # 省略后续处理
```

其中：

```python
IDLE_SCAN_INTERVAL = 2.0
```

也就是说，空闲 Agent 会等待消息，如果等待两秒没有收到消息，就检查任务板。

它会优先继续自己尚未完成的任务，否则领取一个满足依赖条件的新任务。

为了防止两个 Agent 同时领取同一个任务，代码使用了 `threading.RLock()` 和文件锁 `fcntl.flock()`，对任务领取等操作进行加锁。


## Lead如何被自动唤醒

这个机制与你之前学习的 s12 定时调度非常类似，不过这里的触发条件不是时间，而是消息

主程序中有：

```python
while True:
    kind, payload = wait_for_cli_event()

    if kind == "user":
        # 将用户输入加入 history
        ...
    else:
        # 将团队消息加入 history
        ...

    agent_loop(history)
```

而 `wait_for_cli_event()` 会不断检查：

```python
if BUS.peek("lead"):
    return "wake", None
```

并通过 `select.select()` 每隔最多 0.25 秒重新检查邮箱，同时监听用户输入。

![[Pasted image 20261203091329.png]]

整个过程不需要用户再次输入内容，就能自动触发 Lead 的新一轮对话。

## Agent Teams 和 Sub-agent 的区别

两者底层其实都是 Agent Loop，并没有模型层面的本质区别。**真正的区别在于 Harness 对这些 Agent 的组织和管理方式。**

这里以常见的一次性 Sub-agent 架构为例进行比较。

![[Pasted image 20261203091431.png]]

![[Pasted image 20261203091549.png]]

举个简单例子，假设你要求开发一个网站。

**Sub-agent 模式：** 主 Agent 找一个子 Agent 开发前端，找另一个子 Agent 开发后端，分别收集结果。如果发现接口不一致，通常需要主 Agent 再次协调、委托。

**Agent Teams 模式：** Lead 创建前端和后端 Agent。两者可以一边开发，一边通过邮箱沟通接口格式，完成后还可以继续领取测试任务，而不需要重新创建 Agent。

需要注意，并发不是 Agent Teams 独有的能力，Sub-agent 同样可以被设计成并发执行。

## 局限性

这份 s13 代码已经实现了基本的多智能体协作，但还不是完整的生产级架构。

- **上下文没有真正持久化**：Teammate 的 `messages` 保存在内存中，关闭 Python 程序后不会自动恢复。
    
- **上下文可能越来越长**：长期工作的 Teammate 不断追加历史消息，但这份代码没有上下文压缩机制。
    
- **代码冲突没有完全解决**：Worktree 可以提供独立工作目录，但不是安全沙箱，代码中也没有自动合并分支的机制。
    
- **Lead 仍然是串行的**：团队成员可以并发，但 Lead 不会因为收到新消息就在当前 Agent Loop 执行过程中再启动一个 Lead Loop。

# 在生产中的应用

## Claude Code

Claude Code 官方的 Agent Teams 架构与我们正在学习的 s13 非常接近。

![355](data:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system-body%2C%20ui-sans-serif%2C%20-apple-system%2C%20system-ui%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20Helvetica%2C%20%26quot%3BApple%20Color%20Emoji%26quot%3B%2C%20Arial%2C%20sans-serif%2C%20%26quot%3BSegoe%20UI%20Emoji%26quot%3B%2C%20%26quot%3BSegoe%20UI%20Symbol%26quot%3B%22%20font-weight%3D%22400%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(13%2C%2013%2C%2013\)%22%20viewBox%3D%220%200%20340%20222%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Crect%20x%3D%22108%22%20y%3D%224%22%20width%3D%22124%22%20height%3D%2230%22%20rx%3D%226%22%20stroke%3D%22%23888%22%20fill%3D%22%23888%22%20fill-opacity%3D%22.07%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2223%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3E%E7%94%A8%E6%88%B7%E7%BB%88%E7%AB%AF%3C%2Ftext%3E%3Cpath%20d%3D%22M170%2034%20V51%22%20stroke%3D%22%23888%22%2F%3E%3Crect%20x%3D%22101%22%20y%3D%2252%22%20width%3D%22138%22%20height%3D%2240%22%20rx%3D%226%22%20stroke%3D%22%2364748b%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2269%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%3ETeam%20Lead%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%2283%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3EClaude%20Code%20Session%3C%2Ftext%3E%3Cpath%20d%3D%22M170%2092%20V108%20M56%20108%20H284%20M56%20108%20V123%20M170%20108%20V123%20M284%20108%20V123%22%20stroke%3D%22%23888%22%20fill%3D%22none%22%2F%3E%3Crect%20x%3D%223%22%20y%3D%22124%22%20width%3D%22106%22%20height%3D%2245%22%20rx%3D%226%22%20stroke%3D%22%230d9488%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.08%22%2F%3E%3Ctext%20x%3D%2256%22%20y%3D%22141%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%3ETeammate%20A%3C%2Ftext%3E%3Ctext%20x%3D%2256%22%20y%3D%22157%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E7%8B%AC%E7%AB%8B%20Session%3C%2Ftext%3E%3Cpath%20d%3D%22M56%20169%20V187%22%20stroke%3D%22%23888%22%2F%3E%3Crect%20x%3D%22117%22%20y%3D%22124%22%20width%3D%22106%22%20height%3D%2245%22%20rx%3D%226%22%20stroke%3D%22%230d9488%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.08%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22141%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%3ETeammate%20B%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%22157%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E7%8B%AC%E7%AB%8B%20Session%3C%2Ftext%3E%3Cpath%20d%3D%22M170%20169%20V187%22%20stroke%3D%22%23888%22%2F%3E%3Crect%20x%3D%22231%22%20y%3D%22124%22%20width%3D%22106%22%20height%3D%2245%22%20rx%3D%226%22%20stroke%3D%22%230d9488%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.08%22%2F%3E%3Ctext%20x%3D%22284%22%20y%3D%22141%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%3ETeammate%20C%3C%2Ftext%3E%3Ctext%20x%3D%22284%22%20y%3D%22157%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E7%8B%AC%E7%AB%8B%20Session%3C%2Ftext%3E%3Cpath%20d%3D%22M284%20169%20V187%22%20stroke%3D%22%23888%22%2F%3E%3Crect%20x%3D%223%22%20y%3D%22188%22%20width%3D%22163%22%20height%3D%2229%22%20rx%3D%225%22%20stroke%3D%22%23888%22%20fill%3D%22%23888%22%20fill-opacity%3D%22.07%22%2F%3E%3Crect%20x%3D%22174%22%20y%3D%22188%22%20width%3D%22163%22%20height%3D%2229%22%20rx%3D%225%22%20stroke%3D%22%23888%22%20fill%3D%22%23888%22%20fill-opacity%3D%22.07%22%2F%3E%3Ctext%20x%3D%2284%22%20y%3D%22206%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3EShared%20Task%20List%3C%2Ftext%3E%3Ctext%20x%3D%22255%22%20y%3D%22206%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3EMailbox%3C%2Ftext%3E%3C%2Fsvg%3E)

Claude Code官方实验与 s13 的对应关系如下

![[Pasted image 20261203092455.png]]

Claude Code 也会将团队状态和任务信息保存在本地：

```
~/.claude/
├── teams/
│   └── {team-name}/
│       └── config.json
└── tasks/
    └── {team-name}/
```

如果你想实际体验，可以在 `settings.json` 中添加：

```JSON
{
  "env": {
    "CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS": "1"
  }
}
```

## Codex:Multi-Agent V2

Codex 的多 Agent 架构已经不局限于传统的单次 Sub-agent 调用。

我查看了 Codex 官方 GitHub 仓库中的 `multi_agents_spec.rs` 和相关 Rust 源码，其 V2 架构提供以下工具：

![[Pasted image 20261203092714.png]]

Codex 还允许子 Agent 创建自己的子 Agent，因此可以形成树状的协作结构。

![355](data:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system-body%2C%20ui-sans-serif%2C%20-apple-system%2C%20system-ui%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20Helvetica%2C%20%26quot%3BApple%20Color%20Emoji%26quot%3B%2C%20Arial%2C%20sans-serif%2C%20%26quot%3BSegoe%20UI%20Emoji%26quot%3B%2C%20%26quot%3BSegoe%20UI%20Symbol%26quot%3B%22%20font-weight%3D%22400%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(13%2C%2013%2C%2013\)%22%20viewBox%3D%220%200%20340%20215%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Crect%20x%3D%22115%22%20y%3D%225%22%20width%3D%22110%22%20height%3D%2237%22%20rx%3D%226%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.12%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2220%22%20font-size%3D%2212%22%20font-weight%3D%22bold%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%2Froot%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%2234%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E4%B8%BB%20Agent%3C%2Ftext%3E%3Cpath%20d%3D%22M170%2042%20V58%20M82%2058%20H258%20M82%2058%20V76%20M258%2058%20V76%22%20stroke%3D%22%23888%22%20fill%3D%22none%22%2F%3E%3Crect%20x%3D%229%22%20y%3D%2277%22%20width%3D%22146%22%20height%3D%2242%22%20rx%3D%226%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.09%22%20stroke%3D%22%230d9488%22%2F%3E%3Crect%20x%3D%22185%22%20y%3D%2277%22%20width%3D%22146%22%20height%3D%2242%22%20rx%3D%226%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.09%22%20stroke%3D%22%230d9488%22%2F%3E%3Ctext%20x%3D%2282%22%20y%3D%2294%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%2Froot%2Fbackend%3C%2Ftext%3E%3Ctext%20x%3D%2282%22%20y%3D%22109%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E5%90%8E%E7%AB%AF%20Agent%3C%2Ftext%3E%3Ctext%20x%3D%22258%22%20y%3D%2294%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%2Froot%2Ffrontend%3C%2Ftext%3E%3Ctext%20x%3D%22258%22%20y%3D%22109%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E5%89%8D%E7%AB%AF%20Agent%3C%2Ftext%3E%3Cpath%20d%3D%22M156%2098%20H184%20M161%2094%20L156%2098%20L161%20102%20M179%2094%20L184%2098%20L179%20102%22%20stroke%3D%22%230d9488%22%20fill%3D%22none%22%2F%3E%3Cpath%20d%3D%22M82%20119%20V141%20M41%20141%20H154%20M41%20141%20V157%20M154%20141%20V157%22%20stroke%3D%22%23888%22%20fill%3D%22none%22%2F%3E%3Crect%20x%3D%223%22%20y%3D%22158%22%20width%3D%22109%22%20height%3D%2237%22%20rx%3D%226%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.07%22%20stroke%3D%22%230d9488%22%2F%3E%3Crect%20x%3D%22122%22%20y%3D%22158%22%20width%3D%22109%22%20height%3D%2237%22%20rx%3D%226%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.07%22%20stroke%3D%22%230d9488%22%2F%3E%3Ctext%20x%3D%2257%22%20y%3D%22173%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EDatabase%20Agent%3C%2Ftext%3E%3Ctext%20x%3D%2257%22%20y%3D%22187%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E6%95%B0%E6%8D%AE%E5%BA%93%3C%2Ftext%3E%3Ctext%20x%3D%22176%22%20y%3D%22173%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EAPI%20Agent%3C%2Ftext%3E%3Ctext%20x%3D%22176%22%20y%3D%22187%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E6%8E%A5%E5%8F%A3%E5%BC%80%E5%8F%91%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%22211%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22%23888%22%3E%E6%94%AF%E6%8C%81%E5%B5%8C%E5%A5%97%E5%A7%94%E6%89%98%E4%B8%8E%20Agent%20%E9%97%B4%E9%80%9A%E4%BF%A1%3C%2Ftext%3E%3C%2Fsvg%3E)

这一点甚至比 s13 更进一步，因为 s13 的 Teammate 没有创建其他 Teammate 的工具。

## Pi:通过 Extension 实现

Pi 官方明确表示，核心架构有意不内置 Sub-agent，而是允许用户通过扩展、SDK 或启动多个 Pi 实例来实现多 Agent 协作。

目前社区已经有 `pi-agent-teams` 扩展，其设计直接参考 Claude Code Agent Teams。

![355](data:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system-body%2C%20ui-sans-serif%2C%20-apple-system%2C%20system-ui%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20Helvetica%2C%20%26quot%3BApple%20Color%20Emoji%26quot%3B%2C%20Arial%2C%20sans-serif%2C%20%26quot%3BSegoe%20UI%20Emoji%26quot%3B%2C%20%26quot%3BSegoe%20UI%20Symbol%26quot%3B%22%20font-weight%3D%22400%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(13%2C%2013%2C%2013\)%22%20viewBox%3D%220%200%20340%20210%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Crect%20x%3D%22102%22%20y%3D%224%22%20width%3D%22136%22%20height%3D%2233%22%20rx%3D%226%22%20stroke%3D%22%23888%22%20fill%3D%22%23888%22%20fill-opacity%3D%22.08%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2225%22%20font-size%3D%2212%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EPi%20%E4%B8%BB%E4%BC%9A%E8%AF%9D%3C%2Ftext%3E%3Cpath%20d%3D%22M170%2037%20V53%22%20stroke%3D%22%23888%22%2F%3E%3Crect%20x%3D%2277%22%20y%3D%2254%22%20width%3D%22186%22%20height%3D%2240%22%20rx%3D%226%22%20stroke%3D%22%23d97706%22%20fill%3D%22%23d97706%22%20fill-opacity%3D%22.09%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2270%22%20font-size%3D%2212%22%20font-weight%3D%22bold%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EAgent%20Teams%20Extension%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%2284%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E6%89%A9%E5%B1%95%E5%B1%82%E8%B4%9F%E8%B4%A3%E5%9B%A2%E9%98%9F%E8%B0%83%E5%BA%A6%3C%2Ftext%3E%3Cpath%20d%3D%22M170%2094%20V108%20M56%20108%20H284%20M56%20108%20V122%20M170%20108%20V122%20M284%20108%20V122%22%20stroke%3D%22%23888%22%20fill%3D%22none%22%2F%3E%3Crect%20x%3D%223%22%20y%3D%22123%22%20width%3D%22106%22%20height%3D%2235%22%20rx%3D%225%22%20stroke%3D%22%230d9488%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.08%22%2F%3E%3Ctext%20x%3D%2256%22%20y%3D%22145%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3EPi%20%E5%AE%9E%E4%BE%8B%20A%3C%2Ftext%3E%3Cpath%20d%3D%22M56%20158%20V175%22%20stroke%3D%22%23888%22%2F%3E%3Crect%20x%3D%22117%22%20y%3D%22123%22%20width%3D%22106%22%20height%3D%2235%22%20rx%3D%225%22%20stroke%3D%22%230d9488%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.08%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22145%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3EPi%20%E5%AE%9E%E4%BE%8B%20B%3C%2Ftext%3E%3Cpath%20d%3D%22M170%20158%20V175%22%20stroke%3D%22%23888%22%2F%3E%3Crect%20x%3D%22231%22%20y%3D%22123%22%20width%3D%22106%22%20height%3D%2235%22%20rx%3D%225%22%20stroke%3D%22%230d9488%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.08%22%2F%3E%3Ctext%20x%3D%22284%22%20y%3D%22145%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3EPi%20%E5%AE%9E%E4%BE%8B%20C%3C%2Ftext%3E%3Cpath%20d%3D%22M284%20158%20V175%22%20stroke%3D%22%23888%22%2F%3E%3Crect%20x%3D%223%22%20y%3D%22176%22%20width%3D%22334%22%20height%3D%2230%22%20rx%3D%225%22%20stroke%3D%22%23888%22%20fill%3D%22%23888%22%20fill-opacity%3D%22.06%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22195%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3EShared%20Task%20List%20%2B%20Mailbox%3C%2Ftext%3E%3C%2Fsvg%3E)

这个扩展已经实现了：

- 独立 Pi 子进程并发运行。
- 长生命周期的 Teammate。
- 共享任务板与任务依赖。
- 基于本地文件的 Mailbox。
- 自动检查任务和团队通信。

与 s13 的主要区别在于：s13 使用 Python 多线程，而这个 Pi 扩展使用多个 Pi 子进程。

## DSH：官方原生Agent Teams

DSH 的官方仓库已经存在两个专门的 Team 模块：

```
packages/
├── subagent/
│   └── ...
└── team/
    ├── agent-team/
    └── tool-agent-team/
```

其中，`agent-team` 负责团队任务状态管理，`tool-agent-team` 负责向 LLM 提供团队任务工具。

![355](data:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system-body%2C%20ui-sans-serif%2C%20-apple-system%2C%20system-ui%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20Helvetica%2C%20%26quot%3BApple%20Color%20Emoji%26quot%3B%2C%20Arial%2C%20sans-serif%2C%20%26quot%3BSegoe%20UI%20Emoji%26quot%3B%2C%20%26quot%3BSegoe%20UI%20Symbol%26quot%3B%22%20font-weight%3D%22400%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(13%2C%2013%2C%2013\)%22%20viewBox%3D%220%200%20340%20235%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Crect%20x%3D%22105%22%20y%3D%224%22%20width%3D%22130%22%20height%3D%2232%22%20rx%3D%226%22%20stroke%3D%22%23888%22%20fill%3D%22%23888%22%20fill-opacity%3D%22.07%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2224%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3ERoot%20Agent%3C%2Ftext%3E%3Cpath%20d%3D%22M170%2036%20V51%20M85%2051%20H255%20M85%2051%20V65%20M255%2051%20V65%22%20stroke%3D%22%23888%22%20fill%3D%22none%22%2F%3E%3Crect%20x%3D%2217%22%20y%3D%2266%22%20width%3D%22136%22%20height%3D%2246%22%20rx%3D%226%22%20stroke%3D%22%230d9488%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.08%22%2F%3E%3Ctext%20x%3D%2285%22%20y%3D%2284%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%3ESub-agent%20A%3C%2Ftext%3E%3Ctext%20x%3D%2285%22%20y%3D%22100%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E5%8F%AF%E7%BB%A7%E7%BB%AD%E6%89%A7%E8%A1%8C%E7%9A%84%20Session%3C%2Ftext%3E%3Crect%20x%3D%22187%22%20y%3D%2266%22%20width%3D%22136%22%20height%3D%2246%22%20rx%3D%226%22%20stroke%3D%22%230d9488%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.08%22%2F%3E%3Ctext%20x%3D%22255%22%20y%3D%2284%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%3ESub-agent%20B%3C%2Ftext%3E%3Ctext%20x%3D%22255%22%20y%3D%22100%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E5%8F%AF%E7%BB%A7%E7%BB%AD%E6%89%A7%E8%A1%8C%E7%9A%84%20Session%3C%2Ftext%3E%3Cpath%20d%3D%22M153%2088%20H187%20M158%2084%20L153%2088%20L158%2092%20M182%2084%20L187%2088%20L182%2092%22%20stroke%3D%22%230d9488%22%20fill%3D%22none%22%2F%3E%3Cpath%20d%3D%22M85%20112%20V132%20M255%20112%20V132%22%20stroke%3D%22%23888%22%2F%3E%3Crect%20x%3D%223%22%20y%3D%22133%22%20width%3D%22334%22%20height%3D%2242%22%20rx%3D%226%22%20stroke%3D%22%2364748b%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.09%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22150%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%3ESubagent%20Runtime%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%22165%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E5%88%9B%E5%BB%BA%E3%80%81%E9%80%9A%E4%BF%A1%E3%80%81%E7%AD%89%E5%BE%85%E3%80%81%E6%81%A2%E5%A4%8D%3C%2Ftext%3E%3Cpath%20d%3D%22M170%20175%20V188%22%20stroke%3D%22%23888%22%2F%3E%3Crect%20x%3D%223%22%20y%3D%22189%22%20width%3D%22334%22%20height%3D%2242%22%20rx%3D%226%22%20stroke%3D%22%23d97706%22%20fill%3D%22%23d97706%22%20fill-opacity%3D%22.08%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22206%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%3EAgent%20Team%20Service%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%22221%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E5%85%B1%E4%BA%AB%E4%BB%BB%E5%8A%A1%E6%9D%BF%E3%80%81%E4%BE%9D%E8%B5%96%E3%80%81%E6%89%80%E6%9C%89%E6%9D%83%E3%80%81%E6%8C%81%E4%B9%85%E5%8C%96%3C%2Ftext%3E%3C%2Fsvg%3E)

DSH 提供的相关工具包括：

![[Pasted image 20261203093303.png|355]]

这里有一个值得注意的架构设计：**DSH 并没有为 Agent Teams 重新实现一套 Agent Runtime，而是直接复用 Sub-agent Runtime，再增加团队任务管理层。**

不过，DSH 原生任务板的状态变化不会自动唤醒空闲 Agent，需要通过消息触发。这一点与 s13 每隔两秒自动扫描任务板不同。

社区的 [dsh-agent-teams](https://github.com/NanmiCoder/dsh-agent-teams?utm_source=chatgpt.com) 插件则进一步实现了自动任务调度、空闲成员复用、可视化任务 DAG 等功能。

![[Pasted image 20261203093428.png]]

## 从架构设计角度看

我认为 DSH 的设计尤其值得你参考，因为它将 Agent Teams 拆解成了三个可独立复用的模块：

![[Pasted image 20261203093516.png]]

Sub-agent 负责执行，Message System 负责通信，Task System 负责协作。

而 Pi 的设计理念更进一步：核心只提供基础能力，至于如何组织多个 Agent，完全交给扩展层。

这也是学习 Harness 时值得关注的一个方向：**不是不断向 Agent Loop 中添加功能，而是将功能设计为可以自由组合、替换的独立模块。**