
s01 → ... → s09 → s10 → `s11` → [s12](https://github.com/shareAI-lab/learn-claude-code/blob/main/s12_cron_scheduler) → s13 → ... → s16 → s17

> _"慢操作放后台，Agent Loop 继续运行"_ — 后台线程执行命令，后续轮次收集完成结果。
> 
> **Harness 层**: 后台 — 异步执行, 不阻塞主循环。

## 问题

[](https://github.com/shareAI-lab/learn-claude-code/blob/main/s11_background_tasks/README.zh.md#%E9%97%AE%E9%A2%98)

读取文件或运行 `git status` 通常很快，同步执行时等待并不明显。但安装依赖、执行完整测试或构建项目可能持续几分钟。在命令返回前，Harness 无法处理当前响应中的下一个工具调用，也不能进入下一轮。

如果后续工作并不依赖这个命令，继续等待就没有必要。例如，Agent 启动完整测试后，本来还可以检查文档或整理其他文件，但同步执行会让整个 Agent Loop 停在这次 Bash 调用上。

S11 要解决的问题是：让耗时的 Bash 命令在后台执行，使 Agent Loop 可以继续处理其他工作，并在后续轮次收集完成结果。

# 解决方案

![Background Tasks Overview|700](https://github.com/shareAI-lab/learn-claude-code/raw/main/s11_background_tasks/images/background-tasks-overview.svg)

本章把慢操作放入后台线程。当前工具调用先返回一个占位 `tool_result`，Agent Loop 可以继续运行；后续轮次开始时再收集已经完成的结果，以通知形式加入对话。

同步 vs 后台：

|            | 同步 (s04)  | 后台 (s11)                      |
| ---------- | --------- | ----------------------------- |
| 慢操作        | 当前工具调用被阻塞 | 后台线程执行                        |
| Agent Loop | 等待命令返回    | 收到占位结果后继续运行                   |
| 结果         | 命令结束后返回   | 先返回 `bg_id`，后续轮次收集结果          |
| 判断标准       | —         | bash 的 `run_in_background` 参数 |

# 工作原理

## 整体架构
![700](data:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system-body%2C%20ui-sans-serif%2C%20-apple-system%2C%20system-ui%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20Helvetica%2C%20%26quot%3BApple%20Color%20Emoji%26quot%3B%2C%20Arial%2C%20sans-serif%2C%20%26quot%3BSegoe%20UI%20Emoji%26quot%3B%2C%20%26quot%3BSegoe%20UI%20Symbol%26quot%3B%22%20font-weight%3D%22400%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(13%2C%2013%2C%2013\)%22%20viewBox%3D%220%200%20340%20370%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Cdefs%3E%3Cmarker%20id%3D%22ar11%22%20markerWidth%3D%227%22%20markerHeight%3D%227%22%20refX%3D%226%22%20refY%3D%223%22%20orient%3D%22auto%22%3E%3Cpath%20d%3D%22M0%200L6%203L0%206Z%22%20fill%3D%22%2389929e%22%2F%3E%3C%2Fmarker%3E%3C%2Fdefs%3E%3Crect%20x%3D%226%22%20y%3D%228%22%20width%3D%22151%22%20height%3D%22343%22%20rx%3D%229%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.05%22%20stroke%3D%22%2389929e%22%20stroke-dasharray%3D%224%203%22%2F%3E%3Crect%20x%3D%22181%22%20y%3D%228%22%20width%3D%22153%22%20height%3D%22343%22%20rx%3D%229%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.05%22%20stroke%3D%22%230d9488%22%20stroke-dasharray%3D%224%203%22%2F%3E%3Ctext%20x%3D%2281%22%20y%3D%2229%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%20font-weight%3D%22600%22%3E%E4%B8%BB%E7%BA%BF%E7%A8%8B%3C%2Ftext%3E%3Ctext%20x%3D%22257%22%20y%3D%2229%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%20font-weight%3D%22600%22%3E%E5%90%8E%E5%8F%B0%E7%BA%BF%E7%A8%8B%3C%2Ftext%3E%3Crect%20x%3D%2216%22%20y%3D%2243%22%20width%3D%22131%22%20height%3D%2245%22%20rx%3D%226%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.13%22%20stroke%3D%22%2364748b%22%20stroke-opacity%3D%22.5%22%2F%3E%3Ctext%20x%3D%2281%22%20y%3D%2260%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%20font-size%3D%2211%22%20font-weight%3D%22600%22%3ELLM%3C%2Ftext%3E%3Ctext%20x%3D%2281%22%20y%3D%2276%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%20font-size%3D%2210%22%3E%E5%86%B3%E5%AE%9A%E8%B0%83%E7%94%A8%20bash%3C%2Ftext%3E%3Crect%20x%3D%2216%22%20y%3D%22105%22%20width%3D%22131%22%20height%3D%2245%22%20rx%3D%226%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.13%22%20stroke%3D%22%2364748b%22%20stroke-opacity%3D%22.5%22%2F%3E%3Ctext%20x%3D%2281%22%20y%3D%22122%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%20font-size%3D%2211%22%20font-weight%3D%22600%22%3Eexecute_tool\(\)%3C%2Ftext%3E%3Ctext%20x%3D%2281%22%20y%3D%22138%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%20font-size%3D%2210%22%3E%E5%88%A4%E6%96%AD%E5%90%8E%E5%8F%B0%E6%89%A7%E8%A1%8C%3C%2Ftext%3E%3Crect%20x%3D%2216%22%20y%3D%22167%22%20width%3D%22131%22%20height%3D%2245%22%20rx%3D%226%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.13%22%20stroke%3D%22%2364748b%22%20stroke-opacity%3D%22.5%22%2F%3E%3Ctext%20x%3D%2281%22%20y%3D%22184%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%20font-size%3D%2211%22%20font-weight%3D%22600%22%3E%E8%BF%94%E5%9B%9E%20bg_id%3C%2Ftext%3E%3Ctext%20x%3D%2281%22%20y%3D%22200%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%20font-size%3D%2210%22%3E%E4%B8%8D%E7%AD%89%E5%BE%85%E6%89%A7%E8%A1%8C%E5%AE%8C%E6%88%90%3C%2Ftext%3E%3Crect%20x%3D%2216%22%20y%3D%22229%22%20width%3D%22131%22%20height%3D%2245%22%20rx%3D%226%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.13%22%20stroke%3D%22%2364748b%22%20stroke-opacity%3D%22.5%22%2F%3E%3Ctext%20x%3D%2281%22%20y%3D%22246%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%20font-size%3D%2211%22%20font-weight%3D%22600%22%3EAgent%20Loop%3C%2Ftext%3E%3Ctext%20x%3D%2281%22%20y%3D%22262%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%20font-size%3D%2210%22%3E%E7%BB%A7%E7%BB%AD%E6%8E%A8%E7%90%86%E5%92%8C%E8%B0%83%E7%94%A8%E5%B7%A5%E5%85%B7%3C%2Ftext%3E%3Crect%20x%3D%2216%22%20y%3D%22291%22%20width%3D%22131%22%20height%3D%2245%22%20rx%3D%226%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.13%22%20stroke%3D%22%2364748b%22%20stroke-opacity%3D%22.5%22%2F%3E%3Ctext%20x%3D%2281%22%20y%3D%22308%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%20font-size%3D%2211%22%20font-weight%3D%22600%22%3Einject_results%3C%2Ftext%3E%3Ctext%20x%3D%2281%22%20y%3D%22324%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%20font-size%3D%2210%22%3E%E6%B3%A8%E5%85%A5%E5%B7%B2%E5%AE%8C%E6%88%90%E4%BB%BB%E5%8A%A1%E7%BB%93%E6%9E%9C%3C%2Ftext%3E%3Cpath%20d%3D%22M81%2088V103%22%20stroke%3D%22%2389929e%22%20fill%3D%22none%22%20marker-end%3D%22url\(%23ar11\)%22%2F%3E%3Cpath%20d%3D%22M81%20150V165%22%20stroke%3D%22%2389929e%22%20fill%3D%22none%22%20marker-end%3D%22url\(%23ar11\)%22%2F%3E%3Cpath%20d%3D%22M81%20212V227%22%20stroke%3D%22%2389929e%22%20fill%3D%22none%22%20marker-end%3D%22url\(%23ar11\)%22%2F%3E%3Cpath%20d%3D%22M81%20274V289%22%20stroke%3D%22%2389929e%22%20fill%3D%22none%22%20marker-end%3D%22url\(%23ar11\)%22%2F%3E%3Crect%20x%3D%22191%22%20y%3D%22105%22%20width%3D%22133%22%20height%3D%2245%22%20rx%3D%226%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.11%22%20stroke%3D%22%230d9488%22%20stroke-opacity%3D%22.7%22%2F%3E%3Ctext%20x%3D%22257%22%20y%3D%22122%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%20font-size%3D%2210.5%22%20font-weight%3D%22600%22%3EBackgroundManager%3C%2Ftext%3E%3Ctext%20x%3D%22257%22%20y%3D%22138%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%20font-size%3D%2210%22%3E%E5%88%9B%E5%BB%BA%E7%BA%BF%E7%A8%8B%3C%2Ftext%3E%3Crect%20x%3D%22191%22%20y%3D%22167%22%20width%3D%22133%22%20height%3D%2245%22%20rx%3D%226%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.11%22%20stroke%3D%22%230d9488%22%20stroke-opacity%3D%22.7%22%2F%3E%3Ctext%20x%3D%22257%22%20y%3D%22184%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%20font-size%3D%2210.5%22%20font-weight%3D%22600%22%3Esubprocess.Popen%3C%2Ftext%3E%3Ctext%20x%3D%22257%22%20y%3D%22200%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%20font-size%3D%2210%22%3E%E6%89%A7%E8%A1%8C%20Shell%20%E5%91%BD%E4%BB%A4%3C%2Ftext%3E%3Crect%20x%3D%22191%22%20y%3D%22229%22%20width%3D%22133%22%20height%3D%2245%22%20rx%3D%226%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.11%22%20stroke%3D%22%230d9488%22%20stroke-opacity%3D%22.7%22%2F%3E%3Ctext%20x%3D%22257%22%20y%3D%22246%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%20font-size%3D%2210.5%22%20font-weight%3D%22600%22%3Eresults%20%2F%20_ready%3C%2Ftext%3E%3Ctext%20x%3D%22257%22%20y%3D%22262%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%20font-size%3D%2210%22%3E%E4%BF%9D%E5%AD%98%E7%BB%93%E6%9E%9C%E5%8F%8A%E5%AE%8C%E6%88%90%E7%8A%B6%E6%80%81%3C%2Ftext%3E%3Cpath%20d%3D%22M147%20127H187%22%20stroke%3D%22%2389929e%22%20fill%3D%22none%22%20marker-end%3D%22url\(%23ar11\)%22%2F%3E%3Cpath%20d%3D%22M257%20150V164M257%20212V226%22%20stroke%3D%22%2389929e%22%20fill%3D%22none%22%20marker-end%3D%22url\(%23ar11\)%22%2F%3E%3Cpath%20d%3D%22M257%20274V313H150%22%20stroke%3D%22%230d9488%22%20stroke-dasharray%3D%224%203%22%20fill%3D%22none%22%20marker-end%3D%22url\(%23ar11\)%22%2F%3E%3Ctext%20x%3D%22235%22%20y%3D%22305%22%20font-size%3D%2210%22%20fill%3D%22%230d9488%22%3E%E4%B8%BB%E5%8A%A8%E6%94%B6%E9%9B%86%3C%2Ftext%3E%3C%2Fsvg%3E)

### should_run_background: 显式请求

[](https://github.com/shareAI-lab/learn-claude-code/blob/main/s11_background_tasks/README.zh.md#should_run_background-%E6%98%BE%E5%BC%8F%E8%AF%B7%E6%B1%82)

模型通过 bash 工具的 `run_in_background` 参数请求后台执行。只有参数明确为 `true`，并且工具是 bash 时，才会进入后台执行路径。其他调用仍然同步执行。

```python
def should_run_background(tool_name: str, tool_input: dict) -> bool:
    return (
        tool_name == "bash"
        and tool_input.get("run_in_background") is True
    )
```

不再根据 `install`、`build` 或 `test` 等关键词猜测。是否进入后台由工具调用明确决定。

### BackgroundManager: 后台执行与生命周期

[](https://github.com/shareAI-lab/learn-claude-code/blob/main/s11_background_tasks/README.zh.md#backgroundmanager-%E5%90%8E%E5%8F%B0%E6%89%A7%E8%A1%8C%E4%B8%8E%E7%94%9F%E5%91%BD%E5%91%A8%E6%9C%9F)

`BackgroundManager` 保存任务状态和完成队列。`start()` 先登记任务，再启动 daemon 线程，并立即返回 `bg_id`：

```python
class BackgroundManager:
    def __init__(self):
        self.tasks = {}
        self.results = {}
        self._ready = []
        self._lock = threading.Lock()

    def start(self, block) -> str:
        # Register task, then run _run() in a daemon thread.
        ...

    def _run(self, task_id: str, command: str):
        output, exit_code = _run_bash_process(command)
        status = "completed" if exit_code == 0 else "failed"
        with self._lock:
            self.tasks[task_id]["status"] = status
            self.results[task_id] = _format_bash_result(output, exit_code)
            self._ready.append(task_id)
```

命令以非零状态退出或 worker 抛出异常时，任务会进入 `failed`。Shell 会在独立的进程组中启动；命令完成、超时，或 Agent 经正常路径、`SIGTERM` 退出时，运行时会停止原进程组。这只是生命周期清理，并不是沙箱；另建 session 的进程仍可能离开该进程组。

### collect_background_results: 通知收集

[](https://github.com/shareAI-lab/learn-claude-code/blob/main/s11_background_tasks/README.zh.md#collect_background_results-%E9%80%9A%E7%9F%A5%E6%94%B6%E9%9B%86)

后续轮次开始时，`collect()` 从完成队列中取出结果，并格式化为 `<task_notification>` 通知：

```python
def collect_background_results() -> list[str]:
    return BACKGROUND.collect()
```

通知不复用原始 `tool_use_id`。原始 tool call 已经用占位 `tool_result` 回复了；后续收集完成结果时，会用 `task_notification` 格式把它作为独立事件加入对话。一个 `tool_use` 仍然只对应一个 `tool_result`。

### 循环中的集成

[](https://github.com/shareAI-lab/learn-claude-code/blob/main/s11_background_tasks/README.zh.md#%E5%BE%AA%E7%8E%AF%E4%B8%AD%E7%9A%84%E9%9B%86%E6%88%90)

每次调用 LLM 前，Agent Loop 先收集已经完成的后台结果。`execute_tool()` 仍然在主线程执行 `PreToolUse`，然后再选择同步或后台执行：

```python
while True:
    inject_background_results(messages)
    response = client.messages.create(...)

def execute_tool(block) -> str:
    blocked = trigger_hooks("PreToolUse", block)
    if blocked is not None:
        return str(blocked)
    if should_run_background(block.name, block.input):
        task_id = start_background_task(block)
        output = f"[Background task {task_id} started]"
    else:
        output = call_tool(block)
    trigger_hooks("PostToolUse", block, output)
    return output
```

慢操作先返回一个带 `bg_id` 的占位 tool_result。后台结果不会主动唤醒 Agent；下一次进入 Agent Loop 时，`inject_background_results()` 才会收集已经完成的结果。

 合起来跑

[](https://github.com/shareAI-lab/learn-claude-code/blob/main/s11_background_tasks/README.zh.md#%E5%90%88%E8%B5%B7%E6%9D%A5%E8%B7%91)

```
Turn 1:
  LLM → bash "npm install" (run_in_background=true)
  → start_background_task → bg_0001
  → tool_result: "[Background task bg_0001 started]..."
  → LLM: "OK, I'll check later. Let me also read the config."

Turn 2:
  LLM → read_file "package.json" (fast, sync)
  → tool_result: file content

Turn 3:
  → collect bg_0001 as <task_notification>
  → LLM sees: config file + install notification in one message
```

npm install 在后台运行时，Agent Loop 继续执行了 read_file。

## 代码详解

### **① 让 LLM 决定是否后台执行**

首先，在 `bash` 工具的 Schema 中增加了一个参数：

```python
"properties": {
    "command": {"type": "string"},
    "run_in_background": {"type": "boolean"}
}
```

同时在 System Prompt 中告诉模型：

```
"Set run_in_background to true only for independent Bash commands."
```

因此，LLM 可以生成这样的工具调用：

```
{
    "command": "pytest",
    "run_in_background": true
}
```

这里需要注意：**是否适合后台执行，是由 LLM 决定的，而不是由 Harness 自动分析任务依赖关系。**

### **② 在 execute_tool 中进行任务分流**

```python
def execute_tool(block):
    blocked = trigger_hooks("PreToolUse", block)
    if blocked is not None:
        return str(blocked)

    if should_run_background(block.name, block.input):
        task_id = start_background_task(block)
        output = f"[Background task {task_id} started]"
    else:
        output = call_tool(block)

    trigger_hooks("PostToolUse", block, output)
    return output
```

以上省略了部分异常处理代码。
![700](data:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system-body%2C%20ui-sans-serif%2C%20-apple-system%2C%20system-ui%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20Helvetica%2C%20%26quot%3BApple%20Color%20Emoji%26quot%3B%2C%20Arial%2C%20sans-serif%2C%20%26quot%3BSegoe%20UI%20Emoji%26quot%3B%2C%20%26quot%3BSegoe%20UI%20Symbol%26quot%3B%22%20font-weight%3D%22400%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(13%2C%2013%2C%2013\)%22%20viewBox%3D%220%200%20320%20195%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Cdefs%3E%3Cmarker%20id%3D%22ar12%22%20markerWidth%3D%227%22%20markerHeight%3D%227%22%20refX%3D%226%22%20refY%3D%223%22%20orient%3D%22auto%22%3E%3Cpath%20d%3D%22M0%200L6%203L0%206Z%22%20fill%3D%22%2389929e%22%2F%3E%3C%2Fmarker%3E%3C%2Fdefs%3E%3Crect%20x%3D%2290%22%20y%3D%224%22%20width%3D%22140%22%20height%3D%2230%22%20rx%3D%225%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.14%22%20stroke%3D%22%2389929e%22%2F%3E%3Ctext%20x%3D%22160%22%20y%3D%2223%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EPreToolUse%20%E6%9D%83%E9%99%90%E6%A3%80%E6%9F%A5%3C%2Ftext%3E%3Cpath%20d%3D%22M160%2034V47%22%20stroke%3D%22%2389929e%22%20marker-end%3D%22url\(%23ar12\)%22%2F%3E%3Cpath%20d%3D%22M160%2050L250%2080L160%20110L70%2080Z%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.09%22%20stroke%3D%22%2389929e%22%2F%3E%3Ctext%20x%3D%22160%22%20y%3D%2277%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3Erun_in_background%3C%2Ftext%3E%3Ctext%20x%3D%22160%22%20y%3D%2290%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E6%98%AF%E5%90%A6%E4%B8%BA%20true%3F%3C%2Ftext%3E%3Cpath%20d%3D%22M70%2080H56V128M250%2080H264V128%22%20stroke%3D%22%2389929e%22%20fill%3D%22none%22%20marker-end%3D%22url\(%23ar12\)%22%2F%3E%3Ctext%20x%3D%2243%22%20y%3D%22103%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E5%90%A6%3C%2Ftext%3E%3Ctext%20x%3D%22271%22%20y%3D%22103%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E6%98%AF%3C%2Ftext%3E%3Crect%20x%3D%224%22%20y%3D%22130%22%20width%3D%22135%22%20height%3D%2252%22%20rx%3D%226%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%2389929e%22%2F%3E%3Ctext%20x%3D%2271%22%20y%3D%22149%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3Ecall_tool\(\)%3C%2Ftext%3E%3Ctext%20x%3D%2271%22%20y%3D%22168%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E7%AD%89%E5%BE%85%E5%B9%B6%E8%BF%94%E5%9B%9E%E6%89%A7%E8%A1%8C%E7%BB%93%E6%9E%9C%3C%2Ftext%3E%3Crect%20x%3D%22181%22%20y%3D%22130%22%20width%3D%22135%22%20height%3D%2252%22%20rx%3D%226%22%20fill%3D%22%230d9488%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%230d9488%22%2F%3E%3Ctext%20x%3D%22248%22%20y%3D%22149%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3Estart_background_task%3C%2Ftext%3E%3Ctext%20x%3D%22248%22%20y%3D%22168%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E7%AB%8B%E5%8D%B3%E8%BF%94%E5%9B%9E%E4%BB%BB%E5%8A%A1%20ID%3C%2Ftext%3E%3C%2Fsvg%3E)


这里保留了 s04 的 Hooks 机制，因此后台任务同样需要经过权限检查。

不过，后台任务的 `PostToolUse` 是在任务启动后触发的，而不是实际执行完成后触发。

### **③ BackgroundManager 管理后台任务**

```python
class BackgroundManager:
    def __init__(self):
        self.tasks = {}
        self.results = {}
        self._ready = []
        self._counter = 0
        self._lock = threading.Lock()
```

这五个变量分别负责：
![[Pasted image 20261202142402.png]]

在 `start()` 方法中，最核心的是以下代码：

```python
thread = threading.Thread(
    target=self._run,
    args=(task_id, command),
    daemon=True,
)

thread.start()
return task_id
```

这里创建了一个新的 Python 线程，让它负责执行 `_run()`，而主线程直接返回 `task_id`，不再等待。

需要区分两个概念：

- `threading.Thread`：创建后台线程，负责管理命令执行。
- `subprocess.Popen`：创建真正执行 Shell 命令的子进程。

所以这里并不是启动了一个新的 Agent，而是启动了一个后台工具执行任务。

**④ 后台执行并保存结果**

```python
def _run(self, task_id, command):
    output, exit_code = _run_bash_process(command)

    result = _format_bash_result(output, exit_code)
    status = "completed" if exit_code == 0 else "failed"

    with self._lock:
        self.tasks[task_id]["status"] = status
        self.results[task_id] = result
        self._ready.append(task_id)
```

以上是简化后的代码。

假设后台执行的是 `pytest`，那么整个后台管理器中的数据变化如下：
![[Pasted image 20261202142606.png]]

这里的 `Lock` 是因为主线程可能正在读取结果，而后台线程正在写入结果，需要保证共享数据的一致性。

### **⑤ 将后台任务结果注入上下文**

这是我认为这一节最值得关注的部分。

之前我们知道，LLM 本身并不知道外部环境发生了什么，它只能看到 Harness 传入的 `messages`。

所以，即使后台任务执行完成了，也必须将结果传递给 LLM。

在 `agent_loop` 中增加了一行代码：

```python
def agent_loop(messages):
    while True:

        inject_background_results(messages)  # 新增

        response = client.messages.create(
            model=MODEL,
            system=SYSTEM,
            messages=messages,
            tools=TOOLS,
            max_tokens=8000,
        )
```

每次调用 LLM 之前，Harness 都会检查后台任务有没有执行完成。

如果完成，就通过 `collect()` 将执行结果封装成如下格式：

```XML
<task_notification>
  <task_id>bg_0001</task_id>
  <status>completed</status>
  <command>pytest</command>
  <summary>10 passed</summary>
</task_notification>
```

然后通过 `inject_background_results()` 将其追加到 `messages` 中最近的 user message。

LLM 在下一次推理时，就能够知道之前启动的后台任务已经完成了。
# 本章新增了什么

| 组件          | S04 Kernel | S11                                                                                                         |
| ----------- | ---------- | ----------------------------------------------------------------------------------------------------------- |
| 执行模型        | 全部同步       | 慢操作后台线程 + 通知注入                                                                                              |
| bash schema | `command`  | `command` + `run_in_background`                                                                             |
| 新函数         | —          | `should_run_background`, `start_background_task`, `collect_background_results`, `inject_background_results` |
| 新类型         | —          | `BackgroundManager`                                                                                         |
| 通知格式        | —          | `<task_notification>`（不复用 tool_use_id）                                                                      |
| 循环行为        | 工具同步执行     | 显式后台执行，后续轮次收集完成结果                                                                                           |
| 工具          | 5          | 5（bash schema 增加一个参数）                                                                                       |

# 还可以改进的方向

![[Pasted image 20261202144949.png]]
![[Pasted image 20261202145013.png]]
![[Pasted image 20261202145023.png]]
![[Pasted image 20261202145127.png]]
![[Pasted image 20261202145141.png]]
![[Pasted image 20261202145201.png]]

# 接下来

后台任务解决了"慢操作不阻塞"。但如果想定时做某件事呢？比如"每天早上 9 点跑测试"、"每 5 分钟检查一次服务器状态"。

s12 Cron Scheduler → 给 Agent 装一个闹钟。