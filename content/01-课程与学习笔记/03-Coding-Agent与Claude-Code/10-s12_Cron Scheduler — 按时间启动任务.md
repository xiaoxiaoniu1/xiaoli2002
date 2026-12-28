
## 问题

[](https://github.com/shareAI-lab/learn-claude-code/blob/main/s12_cron_scheduler/README.zh.md#%E9%97%AE%E9%A2%98)

S11 解决的是命令开始后的执行方式：耗时的 Bash 命令可以在后台运行。但它不会记录某项工作应该在什么时间开始，也没有组件持续检查当前时间。

对于“每天早上 9 点跑测试”或“每 30 分钟检查 CI 状态”这样的请求，如果只依靠当前的 Agent Loop，用户仍要在每次到点后重新发送 prompt。Harness 需要保存执行时间，到点后把对应的 prompt 加入待执行队列，再在 Agent 空闲时交给 Agent Loop。

# 解决方案

![Cron Scheduler Overview|700](https://github.com/shareAI-lab/learn-claude-code/raw/main/s12_cron_scheduler/images/cron-scheduler-overview.svg)

假设 Agent 注册了下面这项任务：

```
cron:   0 9 * * *
prompt: run tests
```

调度线程在本地时间 09:00 匹配到这项任务，把 `[Scheduled] run tests` 放进 `cron_queue`。队列处理线程等到 Agent 空闲后启动一轮 Agent Loop，模型随后可以调用 Bash 执行测试。

S12 的代码保留 S04 的五个基础工具和 Hooks，再增加 `schedule_cron`、`list_crons`、`cancel_cron`。它不包含 S11 的后台命令，因为这里传递的是一条待执行的 prompt，而不是某个后台命令的执行结果。

# 工作原理

**并不是 LLM 自己在后台观察时间，而是 Python 程序在后台观察时间，到时间后替用户向 LLM 发送一条消息。**

## 什么是进程、线程和调度进程

![[Pasted image 20261202151411.png]]

![[Pasted image 20261202151445.png]]

当前代码并没有为了定时任务额外创建一个 Python 进程，而是在同一个 Python 进程中，让三个线程并发工作，并共享变量。

## 为什么需要线程

假设你现在只会基础 Python，你可能会这样写 Agent：

```python
while True:
    query = input("请输入你的问题：")
    agent_loop(query)
```

但是这里有一个问题：`input()` 是一个阻塞操作。

当用户没有输入时，程序会一直停留在 `input()` 这一行，不会继续向下执行。

此时即使已经到了定时任务的执行时间，程序也无法主动检查时间。

线程就是为了解决这个问题。

例如下面这段简单的 Python 代码：

```python
import threading
import time

def check_time():
    while True:
        print("正在检查时间")
        time.sleep(1)

thread = threading.Thread(
    target=check_time,
    daemon=True
)

thread.start()

while True:
    query = input("请输入：")
```

这里需要认识三个东西：

- `target=check_time`：指定这个线程负责执行哪个函数。
- `thread.start()`：启动线程，使其独立于主线程执行。
- `daemon=True`：将其设为守护线程，整个程序退出时，不需要等待这个线程执行结束。

这样，即使主线程一直卡在 `input()`，另一个线程仍然可以每秒检查一次时间。

这就是整个 s12 能够自动运行定时任务的基础。

## s12是如何启动线程的

在代码的最下方：

```python
if __name__ == "__main__":
    start_runtime_threads()

    while True:
        query = input("s12 >> ")

        with agent_lock:
            run_agent_turn_locked(query)
```

这里省略了部分退出和异常处理逻辑。

在进入用户交互之前，首先执行了 `start_runtime_threads()`。

这个函数的核心代码是：

```python
runtime_threads.extend([
    threading.Thread(
        target=cron_scheduler_loop,
        name="cron-scheduler",
        daemon=True,
    ),
    threading.Thread(
        target=queue_processor_loop,
        name="cron-queue-processor",
        daemon=True,
    ),
])

for thread in runtime_threads:
    thread.start()
```

他创建并启动了两个额外的线程

![[Pasted image 20261202151844.png]]

这两个线程启动后，就一直循环运行，不再需要用户主动调用。

## Agent如何创建一个定时任务

假设你给 Agent 发送一条消息：

> 每天早上九点帮我运行项目的测试代码。

LLM 会调用新增加的工具 `schedule_cron`，传入类似下面的参数：

```python
{
    "cron": "0 9 * * *",
    "prompt": "运行项目的测试代码",
    "recurring": True,
    "durable": True
}
```

其中 Cron 是一种描述任务执行时间的格式。

![[Pasted image 20261202152017.png]]

随后，`schedule_job()` 函数会把任务保存到这个字典中：

```python
scheduled_jobs: dict[str, CronJob] = {}
```

你可以暂时把它理解成：

```python
scheduled_jobs = {
    "cron_001": {
        "cron": "0 9 * * *",
        "prompt": "运行项目的测试代码",
        "recurring": True,
        "durable": True
    }
}
```

注意，**此时只是登记了一个未来需要执行的任务，并没有真正开始执行任务。**

LLM 可以结束当前轮对话，主线程重新回到 `input()`，等待下一次用户输入。

## 调度线程怎么知道时间到了

来看第一个后台线程对应的函数：

```python
def cron_scheduler_loop(stop_event=RUNTIME_STOP):
    while not stop_event.wait(1.0):
        poll_due_jobs(datetime.now())
```

这里的 `stop_event.wait(1.0)` 可以暂时理解为等待一秒，同时检查程序是否发出了停止信号。

如果没有停止，就执行：

```python
poll_due_jobs(datetime.now())
```

`datetime.now()` 是获取当前系统时间。

而 `poll_due_jobs()` 的核心逻辑是：

```python
def poll_due_jobs(moment):
    for job in scheduled_jobs.values():
        if cron_matches(job.cron, moment):
            _enqueue_due_job(job)
```

这里为了便于理解，我省略了原代码中的线程锁、重复触发检查和异常处理。

它实际上就是不断遍历所有已经登记的任务，判断当前时间是否满足任务的 Cron 表达式。

当时间到达 09:00 时：

```python
cron_matches("0 9 * * *", moment)
```

就会返回 `True`。

随后 `_enqueue_due_job()` 会执行：

```python
job.pending_delivery = True
cron_queue.append(job)
```

也就是把这个任务放入待执行任务队列。

但是这个线程只负责判断时间、添加任务，**它不会直接调用 LLM。**

## 队列处理线程如何让 Agent 自动启动

这就是第二个线程的作用。

原代码：

```python
def queue_processor_loop(stop_event=RUNTIME_STOP):
    while not stop_event.wait(0.2):
        if not has_cron_queue() or not agent_lock.acquire(blocking=False):
            continue

        try:
            if has_cron_queue():
                run_agent_turn_locked()
        finally:
            agent_lock.release()
```

这段代码虽然看起来比较复杂，但是实际上只是在每隔约 0.2 秒检查两个条件：

1. `cron_queue` 中有没有需要执行的任务？
2. Agent 当前是不是空闲的？

如果两个条件都满足，就执行：

```
run_agent_turn_locked()
```

而这个函数内部会调用：

```
agent_loop(session_history)
```

也就是说，**队列处理线程直接替代了用户触发 Agent Loop 的过程。**

## **没有用户输入，LLM 从哪里获得 Prompt？**

这是整个 s12 最关键的代码。

在 `agent_loop()` 的最开始：

```python
def agent_loop(messages, context=None):
    fired = consume_cron_queue()

    for job in fired:
        messages.append({
            "role": "user",
            "content": f"[Scheduled] {job.prompt}"
        })
```

首先，它会从任务队列中取出任务。

然后，直接在 LLM 的上下文中添加一条 `role` 为 `user` 的消息：

```python
{
    "role": "user",
    "content": "[Scheduled] 运行项目的测试代码"
}
```

随后正常调用 LLM：

```python
response = client.messages.create(
    model=MODEL,
    system=SYSTEM,
    messages=messages,
    tools=TOOLS,
    max_tokens=8000,
)
```

从 LLM 的角度看，这和用户主动发送了一条消息非常相似。

![[Pasted image 20261202153516.png]]

它们使用的是同一个 Agent Loop、同一套工具和同一个 `session_history`。

区别仅仅在于是谁触发了这一轮对话，以及消息是如何被添加进去的。

## **如果到时间时 Agent 正在执行其他任务呢？**

这里就涉及代码中的线程锁（Lock）。

```
agent_lock = threading.Lock()
```

你可以把这个锁理解成一把办公室钥匙，只有拿到钥匙的线程才能使用 Agent。

如果用户正在与 Agent 对话，主线程会持有这个锁：

```python
with agent_lock:    
	run_agent_turn_locked(query)
```

而队列处理线程会尝试获取锁：

```python
agent_lock.acquire(blocking=False)
```

`blocking=False` 表示如果拿不到锁，不要一直等待，而是立即返回失败，之后再重新尝试。

![[Pasted image 20261202154049.png]]

这意味着，虽然有多个线程，但当前架构不允许同时执行两个 Agent Loop。

代码里还有一个 `cron_lock`，它与 `agent_lock` 的职责不同：

![[Pasted image 20261202154418.png]]
## 接下来

调度器可以在指定时间启动一轮 Agent Loop，但这一轮仍由一个 Agent 处理。面对需要同时调查多个模块、并行修改并汇总结果的任务，Harness 还需要把工作分给多个 Agent，并收集各自的执行结果。

s13 Agent Teams → Lead 分配任务，队友独立执行，再通过收件箱返回结果。