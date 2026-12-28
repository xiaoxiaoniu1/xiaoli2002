
s01 → s02 → s03 → s04 → `s05` → [s06](https://github.com/shareAI-lab/learn-claude-code/blob/main/s06_subagent) → s07 → ... → s16 → s17

> _"没有计划的 agent 走哪算哪"_ — 先列步骤再动手，长任务更不容易漏项。
> 
> **Harness 层**: 规划 — 让 Agent 在动手之前先想清楚。

---
# 问题

给 Agent 一个复杂任务："把所有 Python 文件改成 snake_case 命名，然后跑测试，修好失败。"

Agent 开始干活，改了 3 个文件，跑了个测试，发现 2 个失败，开始修。修着修着，它忘了最初是"改成 snake_case"，测试失败把注意力全吸走了。

对话越长越严重：工具结果不断填满上下文，系统提示的影响力被稀释。一个 10 步重构，做完 1-3 步就开始即兴发挥，因为 4-10 步已经被挤出注意力了。

---

# 解决方案

![Todo Overview|681](https://github.com/shareAI-lab/learn-claude-code/raw/main/s05_todo_write/images/todo-overview.svg)

S05 保留 S04 的工具分发、权限检查和 Hooks，再加入 `todo_write` 与 reminder 计数器。`todo_write` 只更新计划状态，实际工作仍由原有工具完成。

新工具仍通过 `TOOL_HANDLERS[block.name]` 分发。连续三个工具调用轮次没有使用 `todo_write` 时，Harness 会把 reminder 追加到第三轮的工具结果中。

---

# 工作原理

**TodoManager** 持有内存中的任务列表，负责校验更新，并把渲染结果返回给模型。`run_todo_write` 同时把这份状态打印到终端：

```python
class TodoManager:
    def __init__(self):
        self.items = []

    def update(self, todos: list | str) -> str:
        # Parse and validate before replacing the current list.
        validated = []
        ...
        self.items = validated
        return self.render()

    def render(self) -> str:
        # [ ] pending, [>] in progress, [x] completed
        ...


TODO = TodoManager()

def run_todo_write(todos: list | str) -> str:
    output = TODO.update(todos)
    print(output)
    return output
```

一次更新最多包含 20 项；每项都必须有非空的 `content`；同一时间只能有一个 `in_progress`。字符串输入可以是 JSON，也可以是 Python 列表表示，解析过程不使用 `eval`。

工具定义和其他 5 个工具一起加入 dispatch map：

```python
TOOLS = [
    {"name": "bash",       ...},
    {"name": "read_file",  ...},
    {"name": "write_file", ...},
    {"name": "edit_file",  ...},
    {"name": "glob",       ...},
    # s05: 新增一条
    {"name": "todo_write", "description": "Create and manage a task list ...",
     "input_schema": {
         "type": "object",
         "properties": {
             "todos": {
                 "type": "array",
                 "items": {
                     "type": "object",
                     "properties": {
                         "content": {"type": "string"},
                         "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]},
                     },
                 },
             },
         },
     },
    },
]

TOOL_HANDLERS["todo_write"] = run_todo_write
```

**Reminder**：连续三个工具调用轮次没有使用 `todo_write` 时，reminder 会追加到第三轮的结果中，随后计数器清零：

```python
rounds_since_todo = 0 if used_todo else rounds_since_todo + 1
if rounds_since_todo >= 3:
    results.append({
        "type": "text",
        "text": "<reminder>Update your todos.</reminder>",
    })
    rounds_since_todo = 0
```

Agent 收到任务后的典型流程：先调 `todo_write` 列出所有步骤（全 `pending`）→ 做一个步骤，改成 `in_progress` → 做完改成 `completed` → 看下一个 `pending` → 继续。

**关键洞察**：todo_write 不给 Agent 增加任何**执行能力**。它增加的是**规划能力**。

---

# 相对于s04的变更

| 组件        | 之前 (s04)                          | 之后 (s05)                                  |
| --------- | --------------------------------- | ----------------------------------------- |
| 工具数量      | 5 (bash, read, write, edit, glob) | 6 (+todo_write)                           |
| 规划能力      | 无                                 | 带状态的 TODO 列表 + reminder                   |
| SYSTEM 提示 | 通用提示                              | 加入 "先计划再执行" 引导                            |
| 循环        | 工具分发与 Hooks                       | 保留分发路径，加入 rounds_since_todo 和 reminder 注入 |

---
# 试一下


```shell
cd learn-claude-code
python s05_todo_write/code.py
```

试试这些 prompt：

1. `Refactor s05_todo_write/example/hello.py: add type hints, docstrings, and a main guard`（先列 3 步再执行）
2. `Create a Python package under s05_todo_write/example/demo_pkg with __init__.py, utils.py, and tests/test_utils.py`
3. `Review Python files under s05_todo_write/example and fix any style issues`

观察重点：第一次工具调用是不是 `todo_write`？TODO 列了几步？执行过程中状态有没有从 `pending` 变成 `in_progress` / `completed`？

---
# 接下来

[](https://github.com/shareAI-lab/learn-claude-code/blob/main/s05_todo_write/README.zh.md#%E6%8E%A5%E4%B8%8B%E6%9D%A5)

Agent 能计划了。但如果一个任务太大，比如"重构整个认证模块"，光靠 TODO 列表不够。这个任务本身就是几十个小任务的集合，放在同一个对话里会被上下文淹没。

s06 Subagent → 把大任务拆成子任务，每个子任务派一个独立的 Agent。它们有自己的干净上下文，不会互相污染。

---

# 源码

```python
#!/usr/bin/env python3
"""
s05_todo_write.py - TodoWrite

The model tracks its progress through a TodoManager. After three rounds
without an update, the harness adds a reminder alongside the tool results.

    +----------+      +-------+      +--------------+
    |   User   | ---> |  LLM  | ---> | Tools        |
    |  prompt  |      |       |      | + todo_write |
    +----------+      +---^---+      +------+-------+
                          |                 | update
                          |          +------v----------+
                          |          | TodoManager     |
                          |          | [ ] pending     |
                          |          | [>] in progress |
                          |          | [x] completed   |
                          |          +------+----------+
                          | tool_result     |
                          +-----------------+

              rounds_since_todo >= 3 -> add <reminder>
"""

import ast
import json
import os
import re
import subprocess
from pathlib import Path

try:
    import readline
    readline.parse_and_bind('set bind-tty-special-chars off')
except ImportError:
    pass

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv(override=True)
if os.getenv("ANTHROPIC_BASE_URL"):
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)

WORKDIR = Path.cwd()
client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))
MODEL = os.environ["MODEL_ID"]

# s05 change: SYSTEM prompt adds planning guidance
SYSTEM = (
    f"You are a coding agent at {WORKDIR}. "
    "Before starting any multi-step task, use todo_write to plan your steps. "
    "Update status as you go."
)


# -- Tool implementations from s02-s04 --

def run_bash(command: str) -> str:
    try:
        r = subprocess.run(command, shell=True, cwd=WORKDIR,
                           capture_output=True, text=True, errors="replace", timeout=120)
        out = (r.stdout + r.stderr).strip()
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"

def run_read(path: str, limit: int | None = None) -> str:
    try:
        lines = (WORKDIR / path).resolve().read_text(encoding="utf-8").splitlines()
        if limit and limit < len(lines):
            lines = lines[:limit] + [f"... ({len(lines) - limit} more lines)"]
        return "\n".join(lines)
    except Exception as e:
        return f"Error: {e}"

def run_write(path: str, content: str) -> str:
    try:
        file_path = (WORKDIR / path).resolve()
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} bytes to {path}"
    except Exception as e:
        return f"Error: {e}"

def run_edit(path: str, old_text: str, new_text: str) -> str:
    try:
        file_path = (WORKDIR / path).resolve()
        text = file_path.read_text(encoding="utf-8")
        if old_text not in text:
            return f"Error: text not found in {path}"
        file_path.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
        return f"Edited {path}"
    except Exception as e:
        return f"Error: {e}"

def run_glob(pattern: str) -> str:
    import glob as g
    try:
        matches = sorted({
            match for match in g.glob(
                pattern, root_dir=WORKDIR, recursive=True)
            if (WORKDIR / match).resolve().is_relative_to(WORKDIR)
        })
        shown = matches[:200]
        if len(matches) > 200:
            shown.append("... (more matches omitted; narrow the pattern)")
        return "\n".join(shown) if shown else "(no matches)"
    except Exception as e:
        return f"Error: {e}"


# -- New in s05: structured state the model updates --

class TodoManager:
    def __init__(self):
        self.items: list[dict] = []

    def update(self, todos: list | str) -> str:
        if isinstance(todos, str):
            try:
                todos = json.loads(todos)
            except json.JSONDecodeError:
                try:
                    todos = ast.literal_eval(todos)
                except (SyntaxError, ValueError) as e:
                    raise ValueError("todos must be a list or JSON array string") from e

        if not isinstance(todos, list):
            raise ValueError("todos must be a list")
        if len(todos) > 20:
            raise ValueError("Max 20 todos allowed")

        validated = []
        in_progress_count = 0
        for index, todo in enumerate(todos):
            if not isinstance(todo, dict):
                raise ValueError(f"todos[{index}] must be an object")

            content = str(todo.get("content", "")).strip()
            status = str(todo.get("status", "pending")).lower()
            if not content:
                raise ValueError(f"todos[{index}] requires content")
            if status not in ("pending", "in_progress", "completed"):
                raise ValueError(f"todos[{index}] has invalid status '{status}'")
            if status == "in_progress":
                in_progress_count += 1
            validated.append({"content": content, "status": status})

        if in_progress_count > 1:
            raise ValueError("Only one todo can be in_progress at a time")

        self.items = validated
        return self.render()

    def render(self) -> str:
        if not self.items:
            return "No todos."

        lines = []
        for todo in self.items:
            marker = {
                "pending": "[ ]",
                "in_progress": "[>]",
                "completed": "[x]",
            }[todo["status"]]
            lines.append(f"{marker} {todo['content']}")

        done = sum(todo["status"] == "completed" for todo in self.items)
        lines.append(f"\n({done}/{len(self.items)} completed)")
        return "\n".join(lines)


TODO = TodoManager()


def run_todo_write(todos: list | str) -> str:
    try:
        output = TODO.update(todos)
    except ValueError as e:
        return f"Error: {e}"
    print(f"\n\033[33m## Current Tasks\033[0m\n{output}")
    return output

TOOLS = [
    {"name": "bash", "description": "Run a shell command.",
     "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
    {"name": "read_file", "description": "Read file contents.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"]}},
    {"name": "write_file", "description": "Write content to a file.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
    {"name": "edit_file", "description": "Replace exact text in a file once.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}}, "required": ["path", "old_text", "new_text"]}},
    {"name": "glob", "description": "Find files matching a glob pattern; ** matches recursively.",
     "input_schema": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}},
    # s05: new tool
    {"name": "todo_write", "description": "Create and manage a task list for your current coding session.",
     "input_schema": {"type": "object", "properties": {"todos": {"type": "array", "maxItems": 20, "items": {"type": "object", "properties": {"content": {"type": "string", "minLength": 1}, "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]}}, "required": ["content", "status"]}}}, "required": ["todos"]}},
]

TOOL_HANDLERS = {
    "bash": run_bash, "read_file": run_read, "write_file": run_write,
    "edit_file": run_edit, "glob": run_glob, "todo_write": run_todo_write,
}


# -- Hook system from s04 --

HOOKS = {"UserPromptSubmit": [], "PreToolUse": [], "PostToolUse": [], "Stop": []}

def register_hook(event: str, callback):
    HOOKS[event].append(callback)

def trigger_hooks(event: str, *args):
    for callback in HOOKS[event]:
        result = callback(*args)
        if result is not None:
            return result
    return None

DENY_LIST = ["rm -rf /", "sudo", "shutdown", "reboot", "mkfs", "dd if="]
DESTRUCTIVE_COMMAND_WORD = re.compile(
    r"(?i)(?:^|[;&|()\n])\s*(?:rm|del)(?=\s|$|[;&|()])"
)
DESTRUCTIVE = ["rm ", "> /etc/", "chmod 777"]


def contains_destructive_command(command: str) -> bool:
    return bool(DESTRUCTIVE_COMMAND_WORD.search(command))


def permission_hook(block):
    """PreToolUse: s03 permission logic, registered as an s04 hook."""
    if block.name == "bash":
        command = block.input.get("command", "")
        for pattern in DENY_LIST:
            if pattern in command:
                print(f"\n\033[31m[blocked] '{pattern}'\033[0m")
                return "Permission denied by deny list"
        if contains_destructive_command(command) or any(
            keyword in command for keyword in DESTRUCTIVE
        ):
            print(f"\n\033[33m[permission] Potentially destructive command\033[0m")
            print(f"   Tool: {block.name}({block.input})")
            choice = input("   Allow? [y/N] ").strip().lower()
            if choice not in ("y", "yes"):
                return "Permission denied by user"
    if block.name in ("read_file", "write_file", "edit_file"):
        path = block.input.get("path", "")
        if not (WORKDIR / path).resolve().is_relative_to(WORKDIR):
            print(f"\n\033[33m[permission] Access outside workspace\033[0m")
            print(f"   Tool: {block.name}({block.input})")
            choice = input("   Allow? [y/N] ").strip().lower()
            if choice not in ("y", "yes"):
                return "Permission denied by user"
    return None

def log_hook(block):
    """PreToolUse: log every tool call."""
    args_preview = str(list(block.input.values())[:2])[:60]
    print(f"\033[90m[HOOK] {block.name}({args_preview})\033[0m")
    return None

def large_output_hook(block, output):
    """PostToolUse: warn on large output."""
    if len(str(output)) > 100000:
        print(f"\033[33m[HOOK] Large output from {block.name}: {len(str(output))} chars\033[0m")
    return None

def context_inject_hook(query: str):
    """UserPromptSubmit: log working directory."""
    print(f"\033[90m[HOOK] UserPromptSubmit: working in {WORKDIR}\033[0m")
    return None

def summary_hook(messages: list):
    """Stop: print tool call count."""
    tool_count = sum(1 for m in messages
                     for b in (m.get("content") if isinstance(m.get("content"), list) else [])
                     if isinstance(b, dict) and b.get("type") == "tool_result")
    print(f"\033[90m[HOOK] Stop: session used {tool_count} tool calls\033[0m")
    return None

register_hook("UserPromptSubmit", context_inject_hook)
register_hook("PreToolUse", permission_hook)
register_hook("PreToolUse", log_hook)
register_hook("PostToolUse", large_output_hook)
register_hook("Stop", summary_hook)


# -- Agent loop with the reminder counter --

def agent_loop(messages: list):
    rounds_since_todo = 0
    while True:
        response = client.messages.create(
            model=MODEL, system=SYSTEM, messages=messages,
            tools=TOOLS, max_tokens=8000,
        )
        messages.append({"role": "assistant", "content": response.content})

        tool_calls = [
            block for block in response.content if block.type == "tool_use"
        ]
        if not tool_calls:
            force = trigger_hooks("Stop", messages)
            if force:
                messages.append({"role": "user", "content": force})
                continue
            return

        results = []
        used_todo = False
        for block in tool_calls:
            blocked = trigger_hooks("PreToolUse", block)
            if blocked:
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": str(blocked)})
                continue

            handler = TOOL_HANDLERS.get(block.name)
            try:
                output = handler(**block.input) if handler else f"Unknown: {block.name}"
            except Exception as e:
                output = f"Error: {e}"

            trigger_hooks("PostToolUse", block, output)

            if block.name == "todo_write":
                used_todo = True

            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": str(output)})

        rounds_since_todo = 0 if used_todo else rounds_since_todo + 1
        if rounds_since_todo >= 3:
            results.append({"type": "text",
                            "text": "<reminder>Update your todos.</reminder>"})
            rounds_since_todo = 0

        messages.append({"role": "user", "content": results})


if __name__ == "__main__":
    print("s05: TodoWrite - plan before execution")
    print("Enter a question, press Enter to send. Type q to quit.\n")

    history = []
    while True:
        try:
            # \001/\002 tell Readline the ANSI escapes have zero display width.
            query = input("\001\033[36m\002s05 >> \001\033[0m\002")
        except (EOFError, KeyboardInterrupt):
            break
        if query.strip().lower() in ("q", "exit", ""):
            break
        trigger_hooks("UserPromptSubmit", query)
        history.append({"role": "user", "content": query})
        agent_loop(history)
        for block in history[-1]["content"]:
            if getattr(block, "type", None) == "text":
                print(block.text)
        print()
```

---

新增的函数顺序
```
1. TodoManager.__init__()
        ↓
2. TodoManager.update()
        ↓
3. TodoManager.render()
        ↓
4. TODO = TodoManager()
        ↓
5. run_todo_write()
        ↓
6. TOOLS 中注册 todo_write
        ↓
7. TOOL_HANDLERS 中绑定 run_todo_write
        ↓
8. agent_loop() 中检测 todo_write 是否被调用
        ↓
9. 连续 3 轮没调用 → reminder
```

其中真正新增的函数/方法是：

```python
TodoManager.__init__()
TodoManager.update()
TodoManager.render()
run_todo_write()
```

---


## 新增部分

### 1. `TodoManager.__init__()`

代码：

```
class TodoManager:
    def __init__(self):
        self.items: list[dict] = []
```

先看第一行：

```
class TodoManager:
```

这是定义一个类。

可以理解成：

```
TodoManager
    ↓
专门管理 Todo 列表的对象
```

之前 s04 没有专门的任务管理对象。

---

然后：

```
def __init__(self):
```

`__init__` 是 Python 类的初始化方法。

当执行：

```
TODO = TodoManager()
```

Python 实际会自动执行：

```
TodoManager.__init__(TODO)
```

也就是说你不需要手动写：

```
TODO.__init__()
```

创建对象时自动运行。

---

 `self` 是什么意思

```
def __init__(self):
```

这里的 `self` 表示：

> 当前这个 TodoManager 对象自己。

例如：

```
TODO = TodoManager()
```

这里：

```
self ≈ TODO
```

所以：

```
self.items = []
```

基本可以理解成：

```
TODO.items = []
```

---

 这一行：

```
self.items: list[dict] = []
```

可以拆成三部分：

```
self.items
```

对象的一个属性。

```
list[dict]
```

类型提示，表示：

> `items` 应该是一个列表，列表里的每一项都是字典。

例如：

```
[
    {
        "content": "读取代码",
        "status": "completed"
    },
    {
        "content": "修改代码",
        "status": "in_progress"
    }
]
```

最后：

```
= []
```

初始化为空列表。

所以刚创建：

```
TODO = TodoManager()
```

的时候：

```
TODO.items
```

就是：

```
[]
```

---

### 2.`update()`：TodoManager 最核心的方法

```python
def update(self, todos: list | str) -> str:
        if isinstance(todos, str):
            try:
                todos = json.loads(todos)
            except json.JSONDecodeError:
                try:
                    todos = ast.literal_eval(todos)
                except (SyntaxError, ValueError) as e:
                    raise ValueError("todos must be a list or JSON array string") from e

        if not isinstance(todos, list):
            raise ValueError("todos must be a list")
        if len(todos) > 20:
            raise ValueError("Max 20 todos allowed")

        validated = []
        in_progress_count = 0
        for index, todo in enumerate(todos):
            if not isinstance(todo, dict):
                raise ValueError(f"todos[{index}] must be an object")

            content = str(todo.get("content", "")).strip()
            status = str(todo.get("status", "pending")).lower()
            if not content:
                raise ValueError(f"todos[{index}] requires content")
            if status not in ("pending", "in_progress", "completed"):
                raise ValueError(f"todos[{index}] has invalid status '{status}'")
            if status == "in_progress":
                in_progress_count += 1
            validated.append({"content": content, "status": status})

        if in_progress_count > 1:
            raise ValueError("Only one todo can be in_progress at a time")

        self.items = validated
        return self.render()
```

完整结构：

```
def update(self, todos: list | str) -> str:
```

这里有几个新语法。

---

 **`todos: list | str`**

意思是：

```
todos 可以是：

list
或者
str
```

例如都允许：

```
todos = [
    {"content": "读代码", "status": "pending"}
]
```

也允许：

```
todos = '[{"content":"读代码","status":"pending"}]'
```

这里：

```
list | str
```

就是 Python 的 Union 类型写法。

相当于以前：

```
Union[list, str]
```

---

 **`-> str`**

```
def update(...) -> str:
```

表示这个函数预期返回一个字符串。

最终：

```
return self.render()
```

返回的就是：

```
[>] 读代码
[ ] 修改代码

(0/2 completed)
```

---

**** `update()` 第一阶段：判断输入是不是字符串

```
if isinstance(todos, str):
```

`isinstance()` 是 Python 内置函数：

```
isinstance(变量, 类型)
```

例如：

```
isinstance("abc", str)
```

返回：

```
True
```

所以这里意思是：

> 如果模型传进来的 todos 是字符串，就先把它转换成 Python 对象。

---

**第一种解析方式**：`json.loads()`

```
try:
    todos = json.loads(todos)
```

例如：

```
todos = """
[
    {"content": "读代码", "status": "pending"}
]
"""
```

经过：

```
json.loads(todos)
```

变成真正的：

```
[
    {"content": "读代码", "status": "pending"}
]
```

也就是：

```
字符串
 ↓
Python list
```

---

**** `except json.JSONDecodeError`

```
except json.JSONDecodeError:
```

意思是：

如果：

```
json.loads(todos)
```

解析失败，不让程序直接崩掉，而是进入这里。

例如：

```
"[{'content': '读代码'}]"
```

这不是标准 JSON，因为 JSON 要求双引号。

所以：

```
json.loads()
```

可能失败。

---

**** 第二层解析：`ast.literal_eval()`

```
try:
    todos = ast.literal_eval(todos)
```

它可以解析 Python 字面量。

例如：

```
"[{'content': '读代码', 'status': 'pending'}]"
```

虽然不是标准 JSON，但属于合法 Python 表达式。

于是：

```
ast.literal_eval()
```

可以把它转换成：

```
[
    {
        "content": "读代码",
        "status": "pending"
    }
]
```

所以逻辑是：

```
字符串输入
   ↓
先 json.loads()
   ↓
成功 → 继续

失败
   ↓
ast.literal_eval()
   ↓
成功 → 继续
失败 → 报错
```

---

**为什么不用 `eval()`**

这里特意用了：

```
ast.literal_eval()
```

而不是：

```
eval()
```

因为 `eval()` 可以执行任意 Python 代码，风险很高。

例如：

```
eval("__import__('os').system('rm ...')")
```

可能真的执行。

而：

```
ast.literal_eval()
```

主要只解析：

```
字符串
数字
列表
字典
tuple
布尔值
None
```

这种字面量。

安全很多。

---

**两次解析都失败**

```
except (SyntaxError, ValueError) as e:
```

这个语法：

```
except (A, B) as e:
```

表示：

> 捕获 A 或 B 两种异常。

然后：

```
raise ValueError(
    "todos must be a list or JSON array string"
) from e
```

这里的：

```
raise
```

表示主动抛出错误。

而：

```
from e
```

表示：

> 这个新的 ValueError 是由原来的异常 `e` 引起的。

---

**第二阶段：确认最终一定是 list**

```
if not isinstance(todos, list):
    raise ValueError("todos must be a list")
```

例如用户传：

```
{"content": "读代码"}
```

这是：

```
dict
```

不是：

```
list
```

所以直接报错。

正确结构必须是：

```
[
    {...},
    {...}
]
```

---

**限制最大任务数量**

```
if len(todos) > 20:
    raise ValueError("Max 20 todos allowed")
```

这里：

```
len(todos)
```

返回 Todo 数量。

比如：

```
todos = [A, B, C]
```

那么：

```
len(todos)
```

等于：

```
3
```

如果超过 20：

```
raise ValueError(...)
```

拒绝更新。

---

**创建两个临时变量**

```
validated = []
in_progress_count = 0
```

它们作用不同。

****`validated`

用于保存已经验证合法的 Todo。

一开始：

```
[]
```

之后慢慢变成：

```
[
    {"content": "...", "status": "..."},
    ...
]
```

---

**** `in_progress_count`

用于统计：

```
有几个 Todo 当前处于 in_progress
```

初始：

```
0
```

---

**** `enumerate(todos)`

```
for index, todo in enumerate(todos):
```

这是很重要的 Python 写法。

如果：

```
todos = ["A", "B", "C"]
```

普通：

```
for todo in todos:
```

只能获得：

```
A
B
C
```

而：

```
for index, todo in enumerate(todos):
```

获得：

```
0 A
1 B
2 C
```

所以这里：

```
index
```

是当前第几个 Todo。

```
todo
```

是当前 Todo 内容。

---

**** 判断每一个 todo 是否是 dict

```
if not isinstance(todo, dict):
    raise ValueError(
        f"todos[{index}] must be an object"
    )
```

正确：

```
{
    "content": "读文件",
    "status": "pending"
}
```

错误：

```
"读文件"
```

错误：

```
["读文件", "pending"]
```

---

**** 提取 `content`

```
content = str(todo.get("content", "")).strip()
```

这一行可以拆成三步。

第一步：

```
todo.get("content", "")
```

假设：

```
todo = {
    "content": "  修改代码  ",
    "status": "pending"
}
```

得到：

```
"  修改代码  "
```

如果没有 `"content"`：

```
{}
```

则得到默认值：

```
""
```

---

第二步：

```
str(...)
```

强制转换成字符串。

例如：

```
{"content": 123}
```

会变成：

```
"123"
```

---

第三步：

```
.strip()
```

删除字符串两边空格。

```
"  修改代码  ".strip()
```

得到：

```
"修改代码"
```

---

**提取 `status`**

```
status = str(
    todo.get("status", "pending")
).lower()
```

逻辑类似。

如果没有 status：

```
todo.get("status", "pending")
```

默认：

```
"pending"
```

然后：

```
.lower()
```

转成小写。

例如：

```
"COMPLETED".lower()
```

得到：

```
"completed"
```

---

**** content 不能为空

```
if not content:
    raise ValueError(
        f"todos[{index}] requires content"
    )
```

Python 中：

```
""
```

作为布尔值是：

```
False
```

所以：

```
not content
```

为 True。

因此这种 Todo：

```
{
    "content": "",
    "status": "pending"
}
```

不合法。

---

**status 必须属于三种之一**

```
if status not in (
    "pending",
    "in_progress",
    "completed"
):
```

这里：

```
not in
```

就是判断“不属于”。

例如：

```
status = "running"
```

那么：

```
status not in (...)
```

返回：

```
True
```

于是报错：

```
raise ValueError(...)
```

---

**** 统计 `in_progress`

```
if status == "in_progress":
    in_progress_count += 1
```

这里：

```
+= 1
```

等价于：

```
in_progress_count =
    in_progress_count + 1
```

例如：

```
0
↓
发现一个 in_progress
↓
1
```

---

**** 保存清洗后的 Todo

```
validated.append({
    "content": content,
    "status": status
})
```

这里的：

```
.append()
```

表示在列表最后加入一个元素。

例如：

```
validated = []
```

执行：

```
validated.append({
    "content": "读代码",
    "status": "pending"
})
```

结果：

```
[
    {
        "content": "读代码",
        "status": "pending"
    }
]
```

注意这里没有直接保存原来的 `todo`。

而是重新构造：

```
{
    "content": content,
    "status": status
}
```

这是为了只保留经过清洗和验证的数据。

---

**为什么最多只能一个 `in_progress`**

循环结束后：

```
if in_progress_count > 1:
    raise ValueError(
        "Only one todo can be in_progress at a time"
    )
```

例如：

```
[
    {"content": "读代码", "status": "in_progress"},
    {"content": "修代码", "status": "in_progress"}
]
```

此时：

```
in_progress_count == 2
```

于是报错。

设计目的就是：

> 当前只能明确执行一个任务。

---

**整体替换当前 Todo**

```
self.items = validated
```

这是 `update()` 最重要的一句。

例如原本：

```
self.items = [
    {"content": "旧任务", "status": "pending"}
]
```

现在：

```
validated = [
    {"content": "新任务", "status": "in_progress"}
]
```

执行：

```
self.items = validated
```

之后旧任务完全被替换。

所以 `update()` 不是“改单条 Todo”。

而是：

> **提交一个新的完整 Todo 状态。**

---

**最后调用render()**

```
return self.render()
```

这里：

```
self.render()
```

就是调用同一个对象里的另一个方法。

相当于：

```
TODO.render()
```

所以：

```
update()
负责更新数据
   ↓
render()
负责把数据变成文字
```

---

### 3.render()方法
`
```python

    def render(self) -> str:
        if not self.items:
            return "No todos."

        lines = []
        for todo in self.items:
            marker = {
                "pending": "[ ]",
                "in_progress": "[>]",
                "completed": "[x]",
            }[todo["status"]]
            lines.append(f"{marker} {todo['content']}")

        done = sum(todo["status"] == "completed" for todo in self.items)
        lines.append(f"\n({done}/{len(self.items)} completed)")
        return "\n".join(lines)

```

定义：

```
def render(self) -> str:
```

它不接收额外参数。

因为它直接读取：

```
self.items
```

---

首先：

```
if not self.items:
    return "No todos."
```

如果：

```
self.items = []
```

空列表等价于 False。

所以返回：

```
No todos.
```

---

**创建输出行**

```
lines = []
```

之后会逐行添加：

```
[x] xxx
[>] xxx
[ ] xxx
```

---

**遍历todo**

```
for todo in self.items:
```

假设：

```
self.items = [
    {"content": "读代码", "status": "completed"},
    {"content": "改代码", "status": "in_progress"}
]
```

第一次：

```
todo =
{
    "content": "读代码",
    "status": "completed"
}
```

第二次：

```
todo =
{
    "content": "改代码",
    "status": "in_progress"
}
```

---

**状态映射做法**

```
marker = {
    "pending": "[ ]",
    "in_progress": "[>]",
    "completed": "[x]",
}[todo["status"]]
```

这一段第一次看可能比较奇怪。

其实分成两步就是：

```
markers = {
    "pending": "[ ]",
    "in_progress": "[>]",
    "completed": "[x]"
}
```

然后：

```
marker = markers[todo["status"]]
```

假设：

```
todo["status"] == "completed"
```

那么：

```
marker = "[x]"
```

如果：

```
todo["status"] == "pending"
```

得到：

```
marker = "[ ]"
```

---

**拼接todo显示文本**

```
lines.append(
    f"{marker} {todo['content']}"
)
```

例如：

```
marker = "[>]"
todo["content"] = "修改代码"
```

结果：

```
[>] 修改代码
```

加入：

```
lines
```

---

**sum()统计完成数量**

```
done = sum(
    todo["status"] == "completed"
    for todo in self.items
)
```

这是一个生成器表达式。

假设：

```
self.items = [
    {"status": "completed"},
    {"status": "in_progress"},
    {"status": "completed"}
]
```

里面：

```
todo["status"] == "completed"
```

依次产生：

```
True
False
True
```

Python 中：

```
True == 1
False == 0
```

所以：

```
sum([True, False, True])
```

结果：

```
2
```

因此：

```
done = 2
```

---

**添加进度统计**

```
lines.append(
    f"\n({done}/{len(self.items)} completed)"
)
```

例如：

```
done = 2
len(self.items) = 3
```

得到：

```
(2/3 completed)
```

---

**"\n".join(lines)**

```
return "\n".join(lines)
```

假设：

```
lines = [
    "[x] 读代码",
    "[>] 改代码",
    "[ ] 测试"
]
```

执行：

```
"\n".join(lines)
```

得到：

```
[x] 读代码
[>] 改代码
[ ] 测试
```

也就是用换行符把每一个字符串连接起来。

---

### 4.创建TodoManager实例

类定义结束之后：

```
TODO = TodoManager()
```

这里才真正创建对象。

运行：

```
TodoManager()
```

自动执行：

```
__init__()
```

于是：

```
TODO.items = []
```

从这里开始：

```
TodoManager
是类/模板

TODO
才是真正工作的对象
```

---

### 5.run_todo_write()

```python
def run_todo_write(todos: list | str) -> str:
    try:
        output = TODO.update(todos)
    except ValueError as e:
        return f"Error: {e}"
    print(f"\n\033[33m## Current Tasks\033[0m\n{output}")
    return output
```

代码：

```
def run_todo_write(todos: list | str) -> str:
```

这是把 `TodoManager` 接到 Agent Tool 系统里的关键函数。

它相当于中间适配层：

```
Claude
 ↓
todo_write tool
 ↓
run_todo_write()
 ↓
TODO.update()
```

---

首先：

```
try:
    output = TODO.update(todos)
```

调用刚才讲的：

```
TodoManager.update()
```

---

如果 update 报：

```
ValueError
```

就：

```
except ValueError as e:
    return f"Error: {e}"
```

这里非常重要。

它不是继续：

```
raise
```

而是把错误转换为普通字符串：

```
Error: xxx
```

原因是工具执行错误最好返回给 LLM，让 LLM 自己修正，而不是直接让整个 Python Agent 崩掉。

例如 Claude 错误地创建两个：

```
in_progress
```

返回：

```
Error: Only one todo can be in_progress at a time
```

下一轮模型就可以重新调用 `todo_write`。

---

**输出Todo给终端用户**

```
print(
    f"\n\033[33m## Current Tasks\033[0m\n{output}"
)
```

这里：

```
\033[33m
```

表示终端黄色。

```
\033[0m
```

恢复默认颜色。

所以用户会看到类似：

```
## Current Tasks

[x] 读代码
[>] 修改代码
[ ] 测试
```

---

最后：

```
return output
```

为什么既：

```
print(output)
```

又：

```
return output
```

因为两者对象不同：

```
print
 ↓
给人看

return
 ↓
给 Agent / LLM 看
```

这一点非常重要。


## todo_write怎么真正变成工具

光定义：

```
run_todo_write()
```

还没有用。

必须加入：

```
TOOLS
```

这里：

```
{    "name": "todo_write",    ...}
```

这一步是告诉 Claude：

> 你现在拥有一个叫 `todo_write` 的工具。

---

然后：

```
TOOL_HANDLERS = {    ...    "todo_write": run_todo_write,}
```

这是告诉 Python：

> Claude 如果调用 `todo_write`，实际运行 `run_todo_write()`。

所以两个地方职责不同：

```
TOOLS
    ↓
告诉模型工具长什么样

TOOL_HANDLERS
    ↓
告诉程序工具怎么执行
```

```
SYSTEM
告诉 Claude 要规划
        ↓
todo_write
Claude 发起规划
        ↓
run_todo_write()
工具入口
        ↓
TodoManager.update()
验证并保存状态
        ↓
TodoManager.render()
把状态转成人类可读文本
        ↓
agent_loop
监督多久没更新
        ↓
reminder
提醒 Claude 继续维护计划
```

# 疑问

## `todo_write` 明明只是一个普通 Tool，为什么它却能让 Agent 表现出“规划能力”

核心原因是：todo_write 本身没有规划能力，真正负责规划的是 LLM。todo_write 只是让 LLM 的规划变得结构化、可保存、可更新。
换句话说，s05 并不是给 Agent 安装了一个新的规划算法，而是通过 SYSTEM + todo_write + TodoManager + reminder，让模型能够持续执行自己的计划。
### 1. s04 的 LLM 本来就有规划能力
假设用户输入：
帮我找到项目中的 Bug，修改代码，然后运行测试。

即使在 s04，LLM 也能够理解任务存在三个步骤：
1. 查找 Bug。
2. 修改代码。
3. 运行测试。
但是 s04 中，LLM 可能直接执行：

LLM
 ↓
read_file
 ↓
edit_file
 ↓
bash
 ↓
完成


问题不是 LLM 不会规划，而是没有一个专门的机制记录和维护计划。
例如执行了很多轮以后，模型可能遗漏某个步骤，也可能没有检查之前制定的目标是否已经完成。
### 2. s05 的 todo_write 让计划成为显式状态
s05 增加了：
```python
SYSTEM = (    f"You are a coding agent at {WORKDIR}. "    "Before starting any multi-step task, "    "use todo_write to plan your steps. "    "Update status as you go.")
```

这段提示词引导模型先拆解任务。

于是 Claude 可能首先调用：

```python
todo_write(
    todos=[
        {"content": "查找 Bug", "status": "in_progress"},
        {"content": "修改代码", "status": "pending"},
        {"content": "运行测试", "status": "pending"}
    ]
)
```

随后：

```python
def run_todo_write(todos):
    output = TODO.update(todos)
    return output
```

最终将任务保存到：
TODO.items

形成一份真正存在于 Python 程序中的任务状态。
这时候就发生了关键变化：
s04 的计划主要隐含在模型的推理和对话上下文中；s05 则把计划额外保存为结构化数据。

### 3. 最关键的是：形成一个持续反馈循环

具体而言，第一次调用 todo_write，模型制定计划：
[>] 查找 Bug
[ ] 修改代码
[ ] 运行测试

模型随后调用 read_file 找到 Bug。
下一轮，它可以再次调用 todo_write：
[x] 查找 Bug
[>] 修改代码
[ ] 运行测试

然后执行 edit_file。
修改完成后：
[x] 查找 Bug
[x] 修改代码
[>] 运行测试


整个过程中，模型不只是执行下一步操作，还会不断维护任务状态。
这种“规划 → 执行 → 更新状态 → 继续执行”的循环，让 Agent 的行为表现出更稳定的规划性。
### 4. 为什么还需要 reminder？
因为模型不一定每次都记得更新 Todo。
所以 s05 增加：

```python
if rounds_since_todo >= 3:
    results.append({
        "type": "text",
        "text": "<reminder>Update your todos.</reminder>"
    })
    rounds_since_todo = 0
```

当连续三轮没有调用 todo_write，程序就通过 messages 提醒模型更新计划。
这里有两个不同层次：
- SYSTEM：引导模型开始规划。
- reminder：引导模型持续维护规划。
但二者都只是提示，不会强制模型必须按照计划执行。
### 5. TodoManager 其实根本不理解任务
这一点尤其重要。
看代码：
```python
def update(self, todos: list | str) -> str:
```

update() 只是：
- 验证任务列表格式。
- 检查任务状态是否合法。
- 确保最多只有一个 in_progress。
- 保存任务列表。
- 返回任务的文本表示。
它没有分析 Bug，也不知道应该先读哪个文件，更不知道修改代码以后是否真的修复了问题。
例如 Claude 调用：

```
todo_write(todos=[    {"content": "修复 Bug", "status": "completed"}])
```

即使 Bug 实际没有修复，TodoManager 也会接受这个状态，只要它符合格式要求。
因此，Todo 状态是模型报告的进度，不是执行结果的自动验证。

### 6. 最终理解
![[Pasted image 20261010124542.png]]所以 s05 的规划能力来自：

LLM 自身的任务分解能力 + 外部结构化状态 + 持续反馈与提醒。

你可以把它和 s04 作一个本质上的区分：

- s04： 模型知道下一步应该做什么，然后执行。
- s05： 模型先明确整个任务有哪些步骤，再根据当前进度决定下一步做什么。
    

这也解释了为什么只增加一个看起来很普通的 `todo_write` 工具，就能显著改变 Agent 的行为模式：工具没有让模型变得更聪明，而是改变了模型组织和管理工作的方式。