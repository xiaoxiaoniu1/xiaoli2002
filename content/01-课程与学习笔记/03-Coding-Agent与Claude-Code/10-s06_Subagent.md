
Subagent 从全新的 `messages[]` 开始。最终文本返回父循环，中间对话不会进入父上下文。

**Harness 层**: 委派 — 在另一段对话上下文中处理一个明确的子任务。

# 问题

Agent 在修一个 bug。为了追踪调用链，它读取了许多文件；每次工具调用和结果都会留在父循环的 `messages[]` 中。调用链已经弄清以后，多数中间细节不再需要，却仍然占用上下文。

# 解决方案

![Subagent Overview|700](https://github.com/shareAI-lab/learn-claude-code/raw/main/s06_subagent/images/subagent-overview.svg)

调用 `task` 时，会同步运行一个使用全新 `messages[]` 的嵌套 Agent Loop。循环结束后，它的最终文本会成为父对话中的工具结果。

这里隔离的是消息，不是进程或文件系统。父 Agent 与子 Agent 共享 `WORKDIR`，写文件和命令仍会影响同一个工作区。子 Agent 拥有五个基础工具，但没有 `task`；它的工具调用与父 Agent 使用同一组权限和生命周期 Hooks。


# 工作原理

**run_subagent** 创建新的消息列表，运行嵌套循环，并返回最终文本：

```python
SUB_TOOLS = list(BASE_TOOLS)  # no task tool

def run_subagent(prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]

    for _ in range(30):
        response = client.messages.create(
            model=MODEL, system=SUB_SYSTEM,
            messages=messages, tools=SUB_TOOLS, max_tokens=8000,
        )
        messages.append({"role": "assistant", "content": response.content})
        tool_calls = [
            block for block in response.content if block.type == "tool_use"
        ]
        if not tool_calls:
            return extract_text(response.content) or "(no summary)"

        results = []
        for block in tool_calls:
            output = execute_tool(block, SUB_HANDLERS)
            results.append({... "content": output})
        messages.append({"role": "user", "content": results})

    return "Subagent stopped after 30 turns without a final answer."
```

主 Agent 调用时，跟调其他工具一样：

```python
TASK_TOOL = {
    "name": "task",
    "description": "Run a subagent with fresh conversation context and return its final text.",
    "input_schema": {
        "type": "object",
        "properties": {"prompt": {"type": "string"}},
        "required": ["prompt"],
    },
}

TOOLS = [*BASE_TOOLS, TASK_TOOL]
TOOL_HANDLERS = {**BASE_HANDLERS, "task": run_subagent}
```

![[Pasted image 20261010132909.png|700]]

# 源码

```python
#!/usr/bin/env python3
"""
s06_subagent.py - Subagents

The task tool runs a second agent loop with a fresh message list. Both
loops share the working directory, but only the final text returns to
the parent conversation.

    Parent agent                    Subagent
    +------------------+            +------------------+
    | messages=[...]   |            | messages=[prompt]|
    |                  |   task     |                  |
    | tool: task       | ---------> | own agent loop   |
    |                  |            | base tools only  |
    | tool_result      | <--------- | final text       |
    +------------------+            +------------------+

The subagent has no task tool, so it cannot delegate again.
"""

import os
import re
import subprocess
from pathlib import Path

try:
    import readline
    readline.parse_and_bind('set bind-tty-special-chars off')
    readline.parse_and_bind('set input-meta on')
    readline.parse_and_bind('set output-meta on')
    readline.parse_and_bind('set convert-meta off')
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

ENVIRONMENT_PROMPT = (
    "Windows: the bash tool runs through cmd.exe; use cmd.exe syntax, not Unix "
    "Bash or PowerShell syntax, and prefer dedicated file tools for file operations"
    if os.name == "nt"
    else "Unix-like: the bash tool runs the system shell"
)
SYSTEM = (
    f"You are a coding agent at {WORKDIR}. Environment: {ENVIRONMENT_PROMPT}. "
    "Use task for focused exploration or a self-contained subtask."
)
SUB_SYSTEM = (
    f"You are a coding agent at {WORKDIR}. Environment: {ENVIRONMENT_PROMPT}. "
    "Complete the given task, then return a concise final answer."
)


# -- Base tools --

def run_bash(command: str) -> str:
    try:
        result = subprocess.run(
            command, shell=True, cwd=WORKDIR,
            capture_output=True, text=True, errors="replace", timeout=120,
        )
        output = (result.stdout + result.stderr).strip()
        return output[:50000] if output else "(no output)"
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
    import glob
    try:
        matches = sorted({
            match for match in glob.glob(
                pattern, root_dir=WORKDIR, recursive=True)
            if (WORKDIR / match).resolve().is_relative_to(WORKDIR)
        })
        shown = matches[:200]
        if len(matches) > 200:
            shown.append("... (more matches omitted; narrow the pattern)")
        return "\n".join(shown) if shown else "(no matches)"
    except Exception as e:
        return f"Error: {e}"


BASE_TOOLS = [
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
]

BASE_HANDLERS = {
    "bash": run_bash,
    "read_file": run_read,
    "write_file": run_write,
    "edit_file": run_edit,
    "glob": run_glob,
}


# -- Hooks --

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
    """PreToolUse: block denied operations and ask about risky ones."""
    if block.name == "bash":
        command = block.input.get("command", "")
        for pattern in DENY_LIST:
            if pattern in command:
                print(f"\n\033[31m[blocked] '{pattern}'\033[0m")
                return "Permission denied by deny list"
        if contains_destructive_command(command) or any(
            keyword in command for keyword in DESTRUCTIVE
        ):
            print("\n\033[33m[permission] Potentially destructive command\033[0m")
            print(f"   Tool: {block.name}({block.input})")
            choice = input("   Allow? [y/N] ").strip().lower()
            if choice not in ("y", "yes"):
                return "Permission denied by user"

    if block.name in ("read_file", "write_file", "edit_file"):
        path = block.input.get("path", "")
        if not (WORKDIR / path).resolve().is_relative_to(WORKDIR):
            print("\n\033[33m[permission] Access outside workspace\033[0m")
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
    """UserPromptSubmit: log the working directory."""
    print(f"\033[90m[HOOK] UserPromptSubmit: working in {WORKDIR}\033[0m")
    return None


def summary_hook(messages: list):
    """Stop: print the number of tool results in this message list."""
    tool_count = sum(
        1
        for message in messages
        for block in (
            message.get("content")
            if isinstance(message.get("content"), list)
            else []
        )
        if isinstance(block, dict) and block.get("type") == "tool_result"
    )
    print(f"\033[90m[HOOK] Stop: session used {tool_count} tool calls\033[0m")
    return None


register_hook("UserPromptSubmit", context_inject_hook)
register_hook("PreToolUse", permission_hook)
register_hook("PreToolUse", log_hook)
register_hook("PostToolUse", large_output_hook)
register_hook("Stop", summary_hook)


def execute_tool(block, handlers: dict) -> str:
    blocked = trigger_hooks("PreToolUse", block)
    if blocked:
        return str(blocked)

    handler = handlers.get(block.name)
    try:
        output = handler(**block.input) if handler else f"Unknown: {block.name}"
    except Exception as e:
        output = f"Error: {e}"

    trigger_hooks("PostToolUse", block, output)
    return str(output)


# -- New in s06: a nested agent loop with fresh messages --

SUB_TOOLS = list(BASE_TOOLS)
SUB_HANDLERS = dict(BASE_HANDLERS)


def extract_text(content) -> str:
    if not isinstance(content, list):
        return str(content)
    return "\n".join(
        getattr(block, "text", "")
        for block in content
        if getattr(block, "type", None) == "text"
    )


def run_subagent(prompt: str) -> str:
    print("\n\033[35m[Subagent started]\033[0m")
    messages = [{"role": "user", "content": prompt}]

    for _ in range(30):
        response = client.messages.create(
            model=MODEL,
            system=SUB_SYSTEM,
            messages=messages,
            tools=SUB_TOOLS,
            max_tokens=8000,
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
            print("\033[35m[Subagent done]\033[0m")
            return extract_text(response.content) or "(no summary)"

        results = []
        for block in tool_calls:
            output = execute_tool(block, SUB_HANDLERS)
            print(f"  \033[90m[sub] {block.name}: {output[:100]}\033[0m")
            results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": output,
            })
        messages.append({"role": "user", "content": results})

    print("\033[35m[Subagent stopped]\033[0m")
    return "Subagent stopped after 30 turns without a final answer."


TASK_TOOL = {
    "name": "task",
    "description": "Run a subagent with fresh conversation context and return its final text.",
    "input_schema": {
        "type": "object",
        "properties": {"prompt": {"type": "string", "minLength": 1}},
        "required": ["prompt"],
    },
}

TOOLS = [*BASE_TOOLS, TASK_TOOL]
TOOL_HANDLERS = {**BASE_HANDLERS, "task": run_subagent}


# -- Parent agent loop --

def agent_loop(messages: list):
    while True:
        response = client.messages.create(
            model=MODEL,
            system=SYSTEM,
            messages=messages,
            tools=TOOLS,
            max_tokens=8000,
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
        for block in tool_calls:
            output = execute_tool(block, TOOL_HANDLERS)
            results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": output,
            })
        messages.append({"role": "user", "content": results})


if __name__ == "__main__":
    print("s06: Subagent - fresh messages, final text returns")
    print("Enter a question, press Enter to send. Type q to quit.\n")

    history = []
    while True:
        try:
            # \001/\002 tell Readline the ANSI escapes have zero display width.
            query = input("\001\033[36m\002s06 >> \001\033[0m\002")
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

## 一.初始化与system prompt

### 为什么要有两个SYSTEM

首先看源码

```python
SYSTEM = (
    f"You are a coding agent at {WORKDIR}. "
    f"Environment: {ENVIRONMENT_PROMPT}. "
    "Use task for focused exploration or a self-contained subtask."
)

SUB_SYSTEM = (
    f"You are a coding agent at {WORKDIR}. "
    f"Environment: {ENVIRONMENT_PROMPT}. "
    "Complete the given task, then return a concise final answer."
)
```

这里定义了两个系统提示词。

1. `SYSTEM`：主 Agent 的系统提示词

最重要的是：

```
"Use task for focused exploration or a self-contained subtask."
```

意思是：对于适合独立探索或者独立完成的任务，可以使用 `task` 工具。

例如用户要求分析整个项目，主 Agent 就可能选择 `task`。

2. `SUB_SYSTEM`：子 Agent 的系统提示词

核心是：

```
"Complete the given task, then return a concise final answer."
```

意思是：完成分配给你的任务，然后返回简洁的最终答案。

它不需要负责整个用户任务，只需要完成主 Agent 分配的子任务。

3. 两个 SYSTEM 是怎么生效的？

主 Agent 调用 LLM 时：

```python
response = client.messages.create(
    model=MODEL,
    system=SYSTEM,
    messages=messages,
    tools=TOOLS,
    max_tokens=8000,
)
```

子 Agent 调用 LLM 时：

```python
def run_subagent(prompt: str) -> str:
    messages = [
        {"role": "user", "content": prompt}
    ]

    response = client.messages.create(
        model=MODEL,
        system=SUB_SYSTEM,
        messages=messages,
        tools=SUB_TOOLS,
        max_tokens=8000,
    )
```

注意python中的局部作用于，上面的主agent也是这样的，在一个run_agentloop下创建

所以，虽然两个 Agent 使用同一个模型，但因为系统提示词、可用工具和对话历史不同，它们承担不同职责。

还需要注意，这里仅仅定义了两套提示词，并没有启动两个 Agent。

只有主 Agent 真正调用 `task` 时，才会执行 `run_subagent()`，进而启动子 Agent 的循环

## 二.SUB_TOOLS和SUB_HANDLERS

这部分代码的作用是：规定子 Agent 可以调用哪些工具，以及工具调用后实际执行哪个 Python 函数。

### 1.先看 SUB_TOOLS

```
SUB_TOOLS = list(BASE_TOOLS)
```

你在 s02 已经学过 `BASE_TOOLS`，它是用于描述工具的列表。

这里有五个工具：

```
BASE_TOOLS = [    bash,    read_file,    write_file,    edit_file,    glob]
```

上面是省略了工具详细定义的示意写法。实际源码中每个工具都是包含 `name`、`description` 和 `input_schema` 的字典。

那么：

```
SUB_TOOLS = list(BASE_TOOLS)
```

是什么意思？

`list()` 是 Python 的内置函数，这里会创建一个新的列表，包含 `BASE_TOOLS` 的全部元素。

例如：

```
a = [1, 2, 3]
b = list(a)
```

结果：

```
a = [1, 2, 3]
b = [1, 2, 3]
```

两个列表内容相同，但不是同一个列表对象。

这里是浅拷贝，所以其中嵌套的工具定义字典仍然被共享。

### 2. 再看 SUB_HANDLERS

```
SUB_HANDLERS = dict(BASE_HANDLERS)
```

先回顾 `BASE_HANDLERS`：

```
BASE_HANDLERS = {    
"bash": run_bash,    
"read_file": run_read,    
"write_file": run_write,    
"edit_file": run_edit,    
"glob": run_glob,}
```

它是一个字典，负责将工具名称映射到实际执行函数。

例如：

```
"read_file": run_read
```

表示 LLM 请求调用 `read_file` 时，由 Python 执行 `run_read()`。

`dict(BASE_HANDLERS)` 则创建了一个新的字典，保留相同的工具名称与函数映射关系。

所以两句代码：

```
SUB_TOOLS = list(BASE_TOOLS)
SUB_HANDLERS = dict(BASE_HANDLERS)
```

可以理解为：

- `SUB_TOOLS`：告诉子 Agent 的 LLM 有哪些工具可以选择。
- `SUB_HANDLERS`：告诉 Python 应该怎样执行这些工具。

### 3. 为什么要单独创建这两个变量？

因为主 Agent 和子 Agent 的工具权限不同。

![[Pasted image 20261012102712.png]]

后面你会看到：

```
TOOLS = [*BASE_TOOLS, TASK_TOOL]
```

这给主 Agent 增加了 `task` 工具。

但子 Agent 的 `SUB_TOOLS` 没有增加 `task`。

因此，子 Agent 不可以继续创建新的子 Agent。

### 4. 它们在什么时候真正发挥作用？

当子 Agent 调用 LLM：

```python
response = client.messages.create(    
model=MODEL,    
system=SUB_SYSTEM,    
messages=messages,    
tools=SUB_TOOLS,    
max_tokens=8000,)
```

`tools=SUB_TOOLS` 告诉 LLM 可以使用哪些工具。

假设 LLM 选择 `read_file`，接下来 Python 执行：

```
output = execute_tool(block, SUB_HANDLERS)
```

再通过：

```
handler = handlers.get(block.name)
```

找到 `run_read()`，最后执行它。

所以 `SUB_TOOLS` 负责向模型声明工具，`SUB_HANDLERS` 负责在 Python 中找到工具实现。

## 三.extract_text()——提取 Subagent 的最终回答

这一节我们学习 s06 新增的第二个函数：

```python
def extract_text(content) -> str:
    if not isinstance(content, list):
        return str(content)
    return "\n".join(
        getattr(block, "text", "")
        for block in content
        if getattr(block, "type", None) == "text"
    )
```

这个函数的作用：从 LLM 返回的内容中提取纯文本，作为 Subagent 的最终结果返回给主 Agent。

### 1.为什么需要extract_text()

先回顾前面学过的：

```python
response = client.messages.create(...)
```

调用 LLM 后，得到的 `response.content` 不一定是一个简单的字符串，而通常是一个由多个内容块组成的列表。

例如：

```python
response.content = [
    TextBlock(type="text", text="数据库模块分析完成"),
    TextBlock(type="text", text="发现3个潜在问题")
]
```

但是，Subagent 完成任务以后，我们只想把最终的文本结论返回给主 Agent。

因此需要 `extract_text()`。

### 2.逐行学习函数语法

#### 1. 函数定义

```python
def extract_text(content) -> str:
```

- `def`：定义函数。
- `extract_text`：函数名称。
- `content`：传入的参数，通常是 `response.content`。
- `-> str`：返回值类型注解，表示预期返回字符串。

#### 2. 判断 content 是否为列表

```python
if not isinstance(content, list):    
	return str(content)
```

这里有两个知识点。

`isinstance(content, list)`：判断 `content` 是否属于 `list` 类型。

`not`：逻辑取反。

例如：

```python
content = "任务完成"
isinstance(content, list)  # False
```

那么：

```python
not isinstance(content, list)  # True
```

执行：

```python
return str(content)
```

直接返回字符串。

如果 `content` 是列表，则跳过这两行，继续执行下面的代码。

#### 3. getattr()：读取对象属性

```
getattr(block, "text", "")
```

语法是：

```
getattr(对象, 属性名, 默认值)
```

例如：

```
block.text
```

可以写成：

```
getattr(block, "text", "")
```

两者的区别在于：如果 `block` 没有 `text` 属性，前者会报错，而后者会返回默认值 `""`。

代码中还有：

```
getattr(block, "type", None)
```

意思是获取 `block` 的 `type` 属性，如果不存在，就返回 `None`。

#### 4. for ... if ...：筛选文本块

这是整个函数最关键的部分：

```python
getattr(block, "text", "")
for block in content
if getattr(block, "type", None) == "text"
```

它使用 Python 的生成器表达式（Generator Expression）。

为了更容易理解，可以先改写为普通循环：

```python
texts = []

for block in content:
    if getattr(block, "type", None) == "text":
        texts.append(getattr(block, "text", ""))
```

执行过程：

1. 遍历 `content` 中的每一个 `block`
2. 判断当前块的 `type` 是否为 `"text"`
3. 如果是，就取出 `block.text`。
4. 如果不是，就忽略这个块。

例如：

```python
content = [
    TextBlock(type="text", text="发现3个问题"),
    ToolUseBlock(type="tool_use", ...),
    TextBlock(type="text", text="建议修复")
]
```

筛选后得到：

```
texts = [    "发现3个问题",    "建议修复"]
```

其中的 `tool_use` 被过滤掉。

#### 5. "\n".join()：拼接字符串

```
return "\n".join(...)
```

其中：

- `"\n"` 表示换行符。
- `.join()` 将多个字符串连接起来。
- `return` 将拼接结果返回给函数调用者。

例如：

```python
texts = ["发现3个问题", "建议修复"]
result = "\n".join(texts)
```

最终：

```
发现3个问题
建议修复
```

这样就完成了从多个内容块到一个字符串的转换。

### 3.它是## 如何与 run_subagent() 配合工作的？

回到 s06 源码：

```python
if not tool_calls:
    force = trigger_hooks("Stop", messages)
    if force:
        messages.append({"role": "user", "content": force})
        continue

    print("\033[35m[Subagent done]\033[0m")
    return extract_text(response.content) or "(no summary)"
```

注意最后一句：

它的含义是：

- `extract_text(response.content)` 提取子 Agent 当前最终响应中的文本。
- 如果提取结果是空字符串，就返回 `"(no summary)"`。
- 否则返回提取出的文本。

这里还有一个重要细节：`extract_text()` 只处理传入的 `response.content`，不会读取 Subagent 的整个 `messages` 历史。

子 Agent 内部可能进行了十几轮文件读取和分析，但返回给主 Agent 的通常只有最后一轮生成的文本总结。

### 4.完整的数据流

![[Pasted image 20261012104647.png]]

## 四.run_subagent()——子 Agent 如何独立运行

这是 s06 最核心的函数。我们分两部分学习：

- 上半部分：创建独立上下文、调用 LLM、判断任务是否完成。
- 下半部分：执行工具、保存工具结果、继续循环。

先学习上半部分，把子 Agent 是怎么启动的弄清楚。

### 一.先看run_subagent()的整体结构

这是源码的简化结构：

```python
def run_subagent(prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]

    for _ in range(30):
        # 1. 调用 LLM
        response = client.messages.create(...)

        # 2. 保存模型响应
        messages.append(...)

        # 3. 提取工具调用
        tool_calls = [...]

        # 4. 没有工具调用：结束并返回
        if not tool_calls:
            ...
            return extract_text(response.content)

        # 5. 有工具调用：执行工具
        results = []
        for block in tool_calls:
            ...

        # 6. 保存工具结果
        messages.append(...)

    return "Subagent stopped after 30 turns without a final answer."
```

它其实就是你在 s01 学过的 Agent Loop，只不过变成了主 Agent 内部调用的另一个 Agent Loop。

### 二.逐行分析

#### 1.创建子 Agent 的独立 messages

```python
def run_subagent(prompt: str) -> str:
    print("\n\033[35m[Subagent started]\033[0m")
    messages = [{"role": "user", "content": prompt}]
```

第一行：

```
def run_subagent(prompt: str) -> str:
```

含义：

- `prompt: str`：接收字符串形式的子任务。
- `-> str`：函数最终返回一个字符串

第二行 `print()` 只是打印紫色的启动提示，不参与 Agent 的决策。

第三行最重要：

```
messages = [{"role": "user", "content": prompt}]
```

假设主 Agent 调用了：

```
task(prompt="分析数据库模块")
```

那么子 Agent 新建的 `messages` 就是：

```python
messages = [
    {
        "role": "user",
        "content": "分析数据库模块"
    }
]
```

这里没有复制主 Agent 的历史。

所以，两个 Agent 的上下文隔离，本质上是使用了两个独立的 Python 消息列表，并分别发送给 LLM。

#### 2. for 循环：限制最大运行轮数

```
for _ in range(30):
```

这里有两个语法知识点。

`range(30)` 表示循环 30 次，计数从 0 到 29。

`_` 表示循环变量不需要使用，因此用下划线命名。

为什么要限制 30 次？

假设子 Agent 一直在读取文件、修改代码，却始终没有结束。如果没有限制，它可能持续调用 LLM。

因此这里设置最大调用次数。

注意：30 次是最多调用 30 轮 LLM，而不是最多执行 30 次工具。 一轮 LLM 可以返回多个工具调用。

#### 3. 子 Agent 调用 LLM

```python

response = client.messages.create(
    model=MODEL,
    system=SUB_SYSTEM,
    messages=messages,
    tools=SUB_TOOLS,
    max_tokens=8000,
)
```

这部分与主 Agent 非常相似，但要注意：

![[Pasted image 20261012154004.png]]

这里尤其要理解：每执行一次 `client.messages.create()`，就是向 LLM 发起一次新请求。

它不是创建一个新的模型，而是使用已有模型处理子 Agent 自己的对话上下文。

#### 4. 将 LLM 的回答存入 messages

```python
messages.append({
    "role": "assistant",
    "content": response.content
})
```

以后每次调用 LLM，都可以携带前面保存的消息。

因此，子 Agent 虽然不共享主 Agent 的历史，但它自己也会逐渐积累对话历史。

#### 5. 判断 LLM 有没有调用工具

```python
tool_calls = [
    block for block in response.content
    if block.type == "tool_use"
]
```

这是列表推导式。

它遍历 `response.content`，只筛选类型为 `tool_use` 的内容块。

可以理解为：

```python
tool_calls = []

for block in response.content:
    if block.type == "tool_use":
        tool_calls.append(block)
```

这时候会出现两种情况：

![[Pasted image 20261012154204.png]]

#### 6.没有工具调用时，如何结束子Agent？

```python
if not tool_calls:
    force = trigger_hooks("Stop", messages)
    if force:
        messages.append({"role": "user", "content": force})
        continue

    print("\033[35m[Subagent done]\033[0m")
    return extract_text(response.content) or "(no summary)"
```

第一句：

```
if not tool_calls:
```

表示工具调用列表为空，也就是当前模型响应没有请求执行工具。

接下来：

```python
force = trigger_hooks("Stop", messages)
```

触发 s04 学过的 Stop Hook。

如果 Hook 返回需要继续处理的内容，就通过：

```python
messages.append({"role": "user", "content": force})
	continue
```

将内容追加到历史，并使用 `continue` 进入下一轮循环。

不过在当前 s06 中，注册的 `summary_hook()` 返回的是 `None`，所以正常情况下不会触发这个 `continue`。

最后：

```python
return extract_text(response.content) or "(no summary)"
```

使用第三节学过的 `extract_text()` 提取最终文本并返回。

这里还有一个重要问题：

没有工具调用，不等于任务一定成功。 这份代码只是以 LLM 不再调用工具为主要结束条件，并没有额外验证任务是否真正完成。

#### 7.如果 LLM 决定调用工具，子 Agent 是怎样执行工具、保存结果，再次调用 LLM 的？

先看完整代码

```python
results = []
for block in tool_calls:
    output = execute_tool(block, SUB_HANDLERS)
    print(f"  \033[90m[sub] {block.name}: {output[:100]}\033[0m")
    results.append({
        "type": "tool_result",
        "tool_use_id": block.id,
        "content": output,
    })
messages.append({"role": "user", "content": results})
```

这段代码主要完成三件事：执行工具、收集工具结果、将结果添加进子 Agent 的上下文。

##### 1. results = []：创建工具结果列表

```python
results = []
```

这里定义了一个空列表，用来保存当前这一轮 LLM 发起的全部工具调用结果。

为什么要用列表？

因为 LLM 一次返回的 `response.content` 中可能有多个工具调用。

例如：

```python
tool_calls = [
    read_file("main.py"),
    read_file("database.py")
]
```

这里是示意写法，表示一次模型响应中包含两个 `read_file` 工具调用块。

代码需要分别执行它们，再把两个结果保存到 `results` 中。

##### 2.for block in tool_calls：遍历工具调用

```python
for block in tool_calls:
```

这里的 `block` 是一个工具调用对象。

例如，假设 LLM 返回：

```python
block.name = "read_file"
block.input = {"path": "database.py"}
block.id = "toolu_123"
```

![[Pasted image 20261012155512.png|700]]

其中 `block.id` 很重要，后面返回工具结果时需要用它来对应原来的请求。

##### 3.execute_tool()：真正执行工具

```python
output = execute_tool(block, SUB_HANDLERS)
```

这是整段代码最关键的一行。

回顾 s04 的 `execute_tool()`：

```python
def execute_tool(block, handlers: dict) -> str:
    blocked = trigger_hooks("PreToolUse", block)
    if blocked:
        return str(blocked)

    handler = handlers.get(block.name)
    try:
        output = handler(**block.input) if handler else f"Unknown: {block.name}"
    except Exception as e:
        output = f"Error: {e}"

    trigger_hooks("PostToolUse", block, output)
    return str(output)
```

执行顺序：

1. 触发 `PreToolUse` Hook，检查权限。
2. 通过 `handlers.get(block.name)` 查找工具对应的 Python 函数。
3. 使用 `handler(**block.input)` 执行这个函数。
4. 如果正常进入执行阶段，完成后触发 `PostToolUse` Hook。
5. 把工具结果转换为字符串返回。

例如：

```python
block.name = "read_file"
block.input = {"path": "database.py"}
```

对应：

```
handler = SUB_HANDLERS.get("read_file")
```

得到：

```
handler = run_read
```

然后：

```
output = run_read(path="database.py")
```

最终 `output` 就是文件内容，或者文件读取失败时返回的错误信息。

注意：如果前置 Hook 拒绝操作，`execute_tool()` 会直接返回拒绝原因，而不会执行工具或触发后置 Hook。

##### 4. print()：输出子 Agent 的执行日志

```python
print(f"  \033[90m[sub] {block.name}: {output[:100]}\033[0m")
```

这里有三个知识点。

`f"..."` 是 f-string，可以把 Python 变量嵌入字符串。

`\033[90m` 和 `\033[0m` 是终端颜色控制代码，分别用于设置灰色和恢复默认颜色。

`output[:100]` 是字符串切片，表示只取前 100 个字符。

例如：

```
[sub] read_file: import sqlite3...
```

这里限制 100 个字符只是为了避免终端输出太长。

它不会截断真正传给 LLM 的工具结果。

##### 5.results.append()：保存工具执行结果

```python
results.append({
    "type": "tool_result",
    "tool_use_id": block.id,
    "content": output,
})
```

这一步是把工具执行结果组织成 Anthropic API 需要的格式。

假设：

```python
block.id = "toolu_123"
output = "数据库代码内容..."
```

那么执行后：

```python
results = [
    {
        "type": "tool_result",
        "tool_use_id": "toolu_123",
        "content": "数据库代码内容..."
    }
]
```

特别注意：

```python
"tool_use_id": block.id
```

它的作用是让 LLM 知道，这个工具结果对应之前的哪一次工具调用。

如果一次响应请求了两个工具，就会得到两个分别带有对应 `tool_use_id` 的结果。

##### 6.messages.append()：将结果添加到子 Agent 的上下文

```python
messages.append({
    "role": "user",
    "content": results
})
```

这里是另一个关键点。

工具执行完毕后，Python 必须把结果添加到子 Agent 的历史消息中。

为什么是 `"role": "user"`，而不是 `"role": "tool"`？

因为Anthropic Messages API 使用 `user` 消息中的 `tool_result` 内容块来传递工具结果。

这不代表用户真的输入了一条消息，而是 API 所要求的工具结果格式。


### 三.两个容易忽略的细节

第一：为什么 `messages.append()` 放在 `for block in tool_calls` 循环外？

因为程序会先执行这一轮全部工具调用，将结果收集到 `results`，再统一添加进消息历史。

例如 LLM 一次返回三个工具调用，程序会依次执行三个工具，产生三个 `tool_result`，最后统一追加一条包含这三个结果的 `user` 消息。

这里采用的是顺序执行，不是并行执行。

第二：30 次循环都没有完成怎么办？

源码最后还有：

```python
print("\033[35m[Subagent stopped]\033[0m")
return "Subagent stopped after 30 turns without a final answer."
```

如果 30 次模型调用结束后仍没有最终答案，`run_subagent()` 就返回这个提示字符串。

它不会自动开启第 31 次循环，也不会自动验证或撤销之前的文件修改。

## 五.TASK_TOOL-如何把Subagent封装成工具

上一节我们已经学完了 `run_subagent()`，知道它可以创建独立的 `messages`，运行自己的 Agent Loop。

但还有一个关键问题：`run_subagent()` 只是普通的 Python 函数，LLM 为什么能够调用它？

答案就在下面三段代码中。

### 一、TASK_TOOL：向 LLM 声明工具

首先看源码：

```python
TASK_TOOL = {
    "name": "task",
    "description": "Run a subagent with fresh conversation context and return its final text.",
    "input_schema": {
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "minLength": 1
            }
        },
        "required": ["prompt"],
    },
}
```

和 s02 的 `read_file`、`bash` 一样，这里使用一个 Python 字典定义工具。

逐个解释：

![[Pasted image 20261012194533.png|700]]


重点是：

```python
"properties": {
    "prompt": {
        "type": "string",
        "minLength": 1
    }
}
```

意思是：调用 `task` 必须传入一个非空字符串 `prompt`。

例如，LLM 可以生成这样的工具调用请求：

```python
task(prompt="分析数据库模块的代码结构")
```

但注意：这里仅仅定义了工具接口，并没有真正执行 `run_subagent()`。

### 二、TOOLS：把task提供给主Agent

接着看：

```python
TOOLS = [*BASE_TOOLS, TASK_TOOL]
```

这涉及 Python 的 `*` 解包语法。

假设：

```python
BASE_TOOLS = ["bash", "read_file", "glob"]
TASK_TOOL = "task"
```

那么：

```python
TOOLS = [*BASE_TOOLS, TASK_TOOL]
```

相当于：

```python
TOOLS = ["bash", "read_file", "glob", "task"]
```

在实际 s06 中，`BASE_TOOLS` 包含五个基础工具的完整字典定义

因此：

- 主 Agent：`TOOLS`，共有六个工具。
- 子 Agent：`SUB_TOOLS`，共有五个基础工具。

然后主 Agent 在这里将工具列表发送给 LLM：

```python
response = client.messages.create(
    model=MODEL,
    system=SYSTEM,
    messages=messages,
    tools=TOOLS,
    max_tokens=8000,
)
```

从这里开始，LLM 才知道自己有一个名为 `task` 的工具可以使用。

至于是否调用它，由 LLM 根据用户任务、系统提示词和工具说明决定。

### 三、TOOL_HANDLERS：将工具与执行函数关联

这是最重要的一句：

```python
TOOL_HANDLERS = {    
**BASE_HANDLERS,    
"task": run_subagent}
```

`**` 是字典解包。

假设原来的字典是：

```python
BASE_HANDLERS = {    
"bash": run_bash,    
"read_file": run_read,}
```

那么新字典相当于：

```python
TOOL_HANDLERS = {    
"bash": run_bash,    
"read_file": run_read,    
"task": run_subagent,}
```

其中：

```python
"task": run_subagent
```

表示当 Python 工具执行器收到名为 `task` 的请求时，应调用 `run_subagent` 函数。

这里需要注意一个 Python 语法细节：

```python
"task": run_subagent    # 保存函数引用
"task": run_subagent()  # 立即调用函数
```

源码使用的是第一种。

所以注册工具的时候并不会启动 Subagent，只有真正执行 `task` 时才会调用函数。

### 四、最重要：从LLM选择task到真正启动Subagent

假设用户输入：

> 分析整个项目，重点检查数据库模块。

下面是实际调用流程。

![[Pasted image 20261012195636.png|700]]

![[Pasted image 20261012195707.png]]

我们重点展开第四步。

源码中的 `execute_tool()` 包含

```python
handler = handlers.get(block.name)

output = handler(**block.input)
```

假设：

```python
block.name = "task"
block.input = {"prompt": "分析数据库模块"}
```

那么第一句：

```python
handler = handlers.get("task")
```

根据 `TOOL_HANDLERS` 字典找到：

```python
handler = run_subagent
```

第二句：

```python
output = handler(**block.input)
```

这里 `**block.input` 是将字典解包成关键字参数。

因此等价于：

```python
output = run_subagent(    
prompt="分析数据库模块"
)
```

至此，Python 才真正启动 Subagent。

子 Agent 执行完成后，`output` 保存它返回的字符串，随后主 Agent 会将它包装成 `tool_result`。

### 五、这里要重点区分两个概念

![[Pasted image 20261012195951.png]]

所以，一个完整的 Tool Use 机制需要两部分配合：

LLM 负责决定调用什么工具，Python 负责找到相应函数并执行。

这与 s02 的 Tool Use 是同一个原理。s06 的创新在于：把一个完整的 Agent Loop 作为工具的执行函数。

## 六、agent_loop()——主 Agent 如何调用 Subagent 并接收结果？

上一节我们学习了如何通过 `TASK_TOOL` 和 `TOOL_HANDLERS` 将 Subagent 注册为工具。

这一节重点解决三个问题：主 Agent 如何调用 Subagent？Subagent 的结果如何返回？主 Agent 拿到结果后如何继续工作？

### 一、先看主Agent的完整源码

```python
def agent_loop(messages: list):
    while True:
        response = client.messages.create(
            model=MODEL,
            system=SYSTEM,
            messages=messages,
            tools=TOOLS,
            max_tokens=8000,
        )
        messages.append({
            "role": "assistant",
            "content": response.content
        })

        tool_calls = [
            block for block in response.content
            if block.type == "tool_use"
        ]

        if not tool_calls:
            force = trigger_hooks("Stop", messages)
            if force:
                messages.append({
                    "role": "user",
                    "content": force
                })
                continue
            return

        results = []
        for block in tool_calls:
            output = execute_tool(block, TOOL_HANDLERS)
            results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": output,
            })

        messages.append({
            "role": "user",
            "content": results
        })
```

你应该已经发现：主 Agent 的 `agent_loop()` 和子 Agent 的 `run_subagent()`，结构几乎完全一样。

真正不同的地方主要有以下几处。

![[Pasted image 20261012200527.png]]

### 二、逐段分析代码

#### 1.主Agent 的 messages 从哪里来？

```python
def agent_loop(messages: list):
```

注意，这里并没有创建 `messages`，而是接收外部传入的列表。

它来自最下方的主程序：

```python
history = []

while True:
    query = input("s06 >> ")
    history.append({
        "role": "user",
        "content": query
    })
    agent_loop(history)
```

这段是主程序的简化版本。

执行：

```python
agent_loop(history)
```

意味着函数内部的 `messages` 指向主程序中的 `history` 列表。

因此，主 Agent 在函数内使用 `messages.append()`，也会修改外部的 `history`。

而 Subagent 是通过：

```python
messages = [{"role": "user", "content": prompt}]
```

创建新列表的。

这就是两个 Agent 上下文的根本区别：主 Agent 接收已有历史，Subagent 创建新的历史。

#### 2.调用 LLM，由模型决定是否使用 task

```python
response = client.messages.create(
    model=MODEL,
    system=SYSTEM,
    messages=messages,
    tools=TOOLS,
    max_tokens=8000,
)
```

这里：

```
tools=TOOLS
```

意味着 LLM 可以调用基础工具，也可以调用 `task`。

假设用户提出：

> 分析项目的代码结构，重点检查数据库模块。

LLM 可能返回一个 `task` 工具调用：

```python
block.name = "task"

block.input = {
    "prompt": "分析数据库模块的代码结构"
}
```

程序首先把这次模型响应加入主 Agent 的 `messages`：

```
messages.append({    
	"role": "assistant",    
	"content": response.content
	})
```

然后通过：

```
tool_calls = [    
	block for block in response.content    
	if block.type == "tool_use"]
```

提取需要执行的工具。

这里与上一节的 Subagent Loop 完全一致。

#### 3.execute_tool()：真正启动 Subagent

这是整个主循环中最关键的一行：

```python
output = execute_tool(block, TOOL_HANDLERS)
```

回顾之前注册的映射：

```python
TOOL_HANDLERS = {    
	**BASE_HANDLERS,    
	"task": run_subagent}
```

如果 `block.name == "task"`，那么调用过程就是：

```python
execute_tool(block, TOOL_HANDLERS)
```

进入 `execute_tool()` 内部：

```python
handler = handlers.get(block.name)
output = handler(**block.input)
```

实际等价于调用：

```python
output = run_subagent(    
prompt="分析数据库模块的代码结构"
)
```

此时，主 Agent 会等待 `run_subagent()` 执行完成。

Subagent 随后创建自己的 `messages`，不断调用 LLM 和基础工具。

注意：这份代码采用同步执行。主 Agent 必须等待 Subagent 返回结果，才能继续往下执行。

#### 4.Subagent 的结果如何返回主 Agent？

假设 Subagent 分析完成，返回：

```
return "数据库模块存在3个潜在问题"
```

那么主 Agent 的：

```python
output = execute_tool(block, TOOL_HANDLERS)
```

最终得到：

```python
output = "数据库模块存在3个潜在问题"
```

接下来：

```python
results.append({    
	"type": "tool_result",    
	"tool_use_id": block.id,    
	"content": output,
})
```

会构造一个工具结果，例如：

```python
results = [    {        
	"type": "tool_result",        
	"tool_use_id": "toolu_123",        
	"content": "数据库模块存在3个潜在问题"    
}]
```

然后：

```python
messages.append({    
	"role": "user",   
	"content": results
})
```

把这个结果加入主 Agent 的 messages。

这里要特别注意：

Subagent 返回的是 `task` 工具的执行结果，而不是直接向用户输出最终答案。

#### 5.主Agent如何继续执行？

程序执行完：

```python
messages.append({
    "role": "user",
    "content": results
})
```

之后，当前 `while True` 迭代结束，进入下一轮。

再次调用：

```python
response = client.messages.create(
    model=MODEL,
    system=SYSTEM,
    messages=messages,
    tools=TOOLS,
    max_tokens=8000,
)
```

但这一次，主 Agent 的上下文里已经包含 Subagent 返回的结论。

因此，LLM 可以根据这个结果决定：

继续调用其他工具，或者直接回答用户。

当没有新的 `tool_use` 时：

```python
if not tool_calls:
    force = trigger_hooks("Stop", messages)
    if force:
        messages.append({"role": "user", "content": force})
        continue
    return
```

在当前代码的 Stop Hook 没有返回继续执行指令的情况下，函数通过 `return` 退出。

主程序随后从 `history[-1]["content"]` 中提取文本，打印给用户。

### 三、完整执行流程：两个 Agent Loop 如何衔接？

![[Pasted image 20261012202539.png]]

### 四、还有一个关键问题：为什么主 Agent 不直接 return Subagent 的结果？因为主 Agent 和 Subagent 的任务职责不同。

例如用户要求：

> 分析数据库模块和 API 模块，找出它们之间的设计问题。

主 Agent 可以先通过 `task` 委托数据库分析，再通过另一次 `task` 委托 API 分析，最后综合两部分信息。

注意：这是可能的执行方式，并非源码强制规定的顺序。

所以主 Agent 在获取第一个 Subagent 结果后，并不会自动结束，而是继续调用 LLM，让模型判断下一步。

## 七、用四句话记住 s06

1. LLM 决策：主 Agent 的 LLM 决定是否调用 `task`。
2. 工具分发：`execute_tool()` 通过 `TOOL_HANDLERS` 找到 `run_subagent()`。
3. 独立执行：`run_subagent()` 创建自己的 `messages`，运行一个新的 Agent Loop。
4. 结果回传：子 Agent 返回最终文本，主 Agent 将其加入历史并继续执行。

还有一个值得记住的结论：

Subagent 的本质不是一个全新的 AI 模型，而是“独立上下文 + 独立 Agent Loop + 受限工具集合”。

# s06 补充笔记：业界 Subagent 的实现方案与架构差异

你的代码采用的是 **Agent-as-Tool，即“把一个 Agent 封装成主 Agent 可以调用的工具”**：

`主 Agent → task(prompt) → 子 Agent 独立执行 → 返回结果 → 主 Agent 继续决策`

这仍然是业界使用的基础模式。LangChain 的 Subagents 文档也直接采用“主 Agent 通过工具调用子 Agent，再接收结果”的结构，而不是要求必须建立一个复杂的多 Agent 团队。

你这份 s06 的具体选择是：


![[Pasted image 20261014202905.png]]

这些都是**你这份教学代码的实现选择，不是 Subagent 的定义要求**。

业界方案主要围绕这些位置扩展：**子 Agent 配置、上下文初始化、运行控制、权限边界、结果协议。**

## Claude Code：可配置的专业子 Agent，加上上下文分叉

### 1. 从“一个通用函数”变成“多种可复用的角色配置”

s06 只有一套 `SUB_SYSTEM` 和 `SUB_TOOLS`，所以每次启动的子 Agent，在能力配置上基本一样。

Claude Code 可以定义不同类型的子 Agent，每种类型配置自己的名称、描述、系统提示词、模型和工具范围。主 Agent 根据任务和子 Agent 的 `description` 选择委派对象，实际通过 `Agent` 工具启动。

这里最值得理解的是：

**`description` 面向负责分配任务的主 Agent，说明“什么时候找我”；系统提示词面向子 Agent，说明“接到任务后怎么做”。**

例如，你可以这样设计两个角色：

![[Pasted image 20261014203109.png]]

这是配置层面的专业化，**不意味着训练了两个专门模型**。两个角色完全可以使用同一个模型，但使用不同指令和工具。

还要区分：

**角色配置不是正在运行的实例。**“代码审查者”是一份可复用配置；一次针对数据库的审查和一次针对登录模块的审查，可以是两个不同实例、两份不同上下文。
### 2. 上下文不只有“新建一个空 messages”这一条路线

当前 Claude Code 区分普通子 Agent 和 Fork 子 Agent。

**普通子 Agent：重新建立上下文。**

它不自动继承主 Agent 的完整对话与工具结果，而是根据自身配置、环境信息和委派任务启动。主 Agent 已经知道的文件位置、报错和关键决定，需要明确传过去。

这与你的 s06 最接近，但不能简单说“它只收到一句 prompt”，因为运行系统还会加入必要的工具定义和其他配置内容。

**Fork 子 Agent：继承创建时的上下文，再独立运行。**

当前文档说明，Fork 会继承主会话当时的对话历史、系统提示词、工具和模型。它不是重新组织一份完全独立的角色提示词，而是在已有上下文基础上开展分支工作。

这里的关键区别是：

> **新上下文启动：不带走父对话。**  
> **Fork 启动：带走父对话的起点，但后续工作分别进行。**

例如，主 Agent 已经和用户讨论了十轮重构约束：

“保留旧接口、兼容两个版本、不能修改数据库结构……”

此时让一个普通子 Agent 工作，需要把必要约束重新整理给它；Fork 则适合直接继承这些背景，再单独研究一个方案。

对应的设计取舍是：

![[Pasted image 20261014203615.png]]

这不是“Fork 一定更高级”，而是两种不同的输入组织策略。

### 3. 子 Agent 不再只有“启动后等一个字符串”

Claude 的 Subagent 机制支持前台和后台执行。前台调用等待结果；后台调用允许主 Agent 在子任务运行时继续处理其他工作。可恢复的子 Agent 还可以通过实例标识接收后续任务，而不必每次重新读取之前处理过的信息。

例如，第一次委派：

> 审查数据库事务处理，返回问题位置。

随后继续同一个实例：

> 对刚才发现的第二个问题，检查现有测试是否覆盖。

这里不是“再次启动同名角色”，而是**继续原来的子 Agent 上下文**。

不过当前 SDK 文档明确区分：内置的 **Explore 和 Plan 是一次性的，不返回可恢复的 `agentId`**；需要后续继续处理时，应使用支持恢复的自定义或通用子 Agent。

### 4. 嵌套委派是可配置能力，不再是绝对禁止

你的 s06 通过不给子 Agent `task` 来阻止继续委派。

**当前 Claude Code 已支持受限的嵌套子 Agent，默认最多到主会话下面三层。**这一点已经与一些旧资料中的“子 Agent 不能创建子 Agent”不同，具体默认值也有过版本变化。

但不要理解为可以无限递归。对子 Agent 树，需要控制的不只是深度，还有同时运行的数量和消耗。

例如：

“主 Agent → 数据库审查者 → SQL 查询检查者”

只有当下一级任务确实形成独立边界时，这一层委派才有意义。否则只是增加上下文传递和汇总成本。

### 5. 文件隔离需要另外配置

Claude Code 可以通过 `isolation: worktree` 给子 Agent 独立的 Git 工作目录，而不是默认让每个子 Agent 都拥有自己的文件副本。Worktree 本身仍然与主仓库共享部分 Git 元数据，不能当作完整的操作系统安全沙箱。

**Claude Code 这条路线的核心，是把 s06 的通用子循环，扩展成“有角色配置、上下文策略和运行控制的委派机制”。**

## Codex：把子 Agent 当作可管理的独立会话

### 1. 核心区别：子 Agent 有身份和生命周期

s06 的调用方式是：

`调用函数 → 函数内部运行 → 返回字符串`

Codex 更强调把子 Agent 作为独立的 **Agent thread** 管理。这里的 thread 指工作会话，不能直接等同于 Python 线程或操作系统线程。

主 Agent 可以启动子 Agent、发送后续指令、等待结果和关闭会话；客户端也可以展示这些子会话的进度和结果。

可以把两种接口思路理解为：

![[Pasted image 20261014204033.png]]

### 2. “什么时候委派”不仅取决于模型能力，也取决于产品策略

你在 s06 中给 LLM 提供 `task`，并通过系统提示词鼓励其自行使用。

当前本地 Codex 文档的表述更具体：**用户直接要求委派，或者适用的 `AGENTS.md`、Skill 指令要求委派时，Codex 才按这些要求开展子 Agent 工作。**不能把其他产品或运行模式的主动委派行为直接套到本地 Codex。[OpenAI Developers](https://developers.openai.com/codex/subagents)

因此，面试时“由 LLM 决定什么时候开子 Agent”这句话不算错，但不完整。更准确的是：

> **LLM 在运行系统允许的策略范围内选择任务拆分、子 Agent 类型和调用时机。**

产品可以鼓励自动委派，也可以要求用户明确授权，还可以由固定程序流程决定启动时机。

### 3. Codex 也支持不同的上下文启动方式，但要注意接口版本

当前公开 `main` 源码同时包含不同版本的多 Agent 工具协议，不能把其中一个版本的参数默认值当作所有客户端的统一行为：

![[Pasted image 20261014204147.png]]

这是开发分支源码中可核实的差异，不代表所有已安装客户端都已启用 V2。

从架构上应该记住的是：

**子 Agent 的“独立会话”与“是否继承父上下文”是两个不同问题。**

一个子 Agent 即使继承完整父历史，后续仍然可以有自己的消息、状态和任务边界。

### 4. 管理消息与执行任务可以进一步分开

当前 V2 源码还区分了“给已有 Agent 发消息”和“要求它继续执行一个任务”：发送消息本身不一定启动新一轮工作，后续任务接口则明确处理继续执行。[GitHub](https://raw.githubusercontent.com/openai/codex/main/codex-rs/core/src/tools/handlers/multi_agents_spec.rs)

这个区别值得理解：

“补充一个事实：数据库版本是 8.0。”

和：

“根据数据库版本重新检查刚才的结论。”

前者是更新信息，后者是要求行动。简单的 s06 把所有事情都塞进一个 `prompt`，会话式控制则可以把这些操作分得更清楚。

### 5. 权限和工作目录从运行环境继承，而不是因委派自动扩大

Codex 的公开实现会从父任务的有效运行配置出发，继承审批策略、沙箱、工作目录等状态，再应用相应角色配置。[GitHub](https://raw.githubusercontent.com/openai/codex/main/codex-rs/core/src/tools/handlers/multi_agents.rs)

因此，**创建子 Agent 不等于创建新沙箱，也不等于自动获得独立代码副本**。

对子 Agent 做只读配置、给它单独 Worktree、让它运行在特定沙箱，是不同层面的决策。尤其是并行修改代码时，仅有独立对话并不能防止文件冲突。

**Codex 这条路线最值得学习的是：从“调用子函数”，升级为“管理一个有标识、可继续交互的子任务会话”。**

## Pi：核心不固定 Subagent 体系，由扩展实现

### 1. 必须先区分 Pi 核心与 Pi 的 Subagent 扩展

**Pi 核心没有内置一套固定的 Subagent 工作方式。**官方仓库明确把这类能力留给扩展或扩展包。[GitHub](https://github.com/earendil-works/pi)

所以，不能看到某个演示就总结：

“Pi 的 Subagent 架构就是这样。”

更准确的说法应该是：

“这个 Pi 扩展采用了这种 Subagent 架构。”

下面以 **Pi 官方仓库中的 Subagent 示例扩展**为例。它很适合与你的 s06 对照，因为源码中的执行边界比较明确。

### 2. 官方示例采用“子进程式委派”

s06 是在同一个 Python 进程里调用另一个函数。

Pi 官方示例则会启动一个**独立的 `pi` 子进程**，为它传入任务、系统提示词以及工具和模型配置。子进程通过 JSON 事件输出自己的执行过程，父扩展负责收集和展示。[GitHub](https://raw.githubusercontent.com/earendil-works/pi/main/packages/coding-agent/examples/extensions/subagent/README.md)

这里可以把它理解为：

**s06：复用当前程序里的 Agent Loop。**

**Pi 示例：启动一个新的 Pi 执行实例，再用进程通信把它接回来。**

这个例子说明：

> Subagent 不要求一定在主进程内实现，也不要求一定在独立进程里实现。关键是委派关系和上下文边界。

### 3. 一个委派工具提供三种组合方式

官方示例提供三种模式：

![[Pasted image 20261014204558.png|700]]

其中 Chain 使用上一阶段结果作为后续任务的输入；Parallel 也设有批量和并发限制。这些都是**该示例扩展的设计，不是 Pi 核心统一规定的工作流**。[GitHub](https://raw.githubusercontent.com/earendil-works/pi/main/packages/coding-agent/examples/extensions/subagent/README.md)

对 s06 来说，这是一种直接的扩展思路：不改变“Agent 作为工具”的外层形式，但让工具内部能够组合多个子执行者。

### 4. 一个容易混淆的重点：子 Agent 并行，不等于主 Agent 不等待

Pi 示例虽然可以同时运行多个子进程，但其实现会等待并发任务完成，再返回这次工具调用的结果。[GitHub](https://raw.githubusercontent.com/earendil-works/pi/main/packages/coding-agent/examples/extensions/subagent/index.ts)

因此需要分开两个问题：

**子任务之间是否同时运行？**

**主 Agent 是否必须等这些子任务结束？**

完全可能出现：

> 子 Agent A、B、C 同时工作，但主 Agent 仍然在等待这一次工具调用返回。

这叫**并行执行、统一等待汇总**，并不等于主 Agent 已经获得后台任务能力。

同理，代码里出现 `async`、`await` 或 `Promise.all`，也不能单凭这些语法断言“主 Agent 可以继续调用 LLM”。要看工具是否已经向主循环返回。

### 5. 它的工程增强集中在过程观测与子进程控制

官方示例支持流式展示子 Agent 的工具调用、执行进度和使用量，并把取消信号传递到子进程。[GitHub](https://raw.githubusercontent.com/earendil-works/pi/main/packages/coding-agent/examples/extensions/subagent/README.md)

这里有一个很重要的架构区别：

**父程序能够观察完整执行过程，不等于主 LLM 的上下文包含完整执行过程。**

宿主程序可以保留事件用于日志和界面，但只把最终结果或受限长度的输出交回主模型。这既保留了可观察性，又避免把大量过程消息全部塞进主对话。

### 6. 这个示例不是“可持续恢复的子会话系统”

源码启动参数包含 `--no-session`。因此，不能因为 Pi 本身具有会话能力，就推断这个示例中的每个子 Agent 都会保存成一个可用 ID 恢复的独立会话。该示例的默认工作方式更接近一次性子任务执行。[GitHub](https://raw.githubusercontent.com/earendil-works/pi/main/packages/coding-agent/examples/extensions/subagent/index.ts)

另外，**独立进程不是安全沙箱**。Pi 官方说明，核心默认使用启动它的用户和进程权限，没有内置限制文件、进程、网络和凭据访问的完整权限系统；强隔离需要额外的沙箱或容器。[GitHub](https://github.com/earendil-works/pi)

**Pi 这条路线的核心，是把 Subagent 编排留在可替换的扩展层，而不是要求所有用户接受同一套主从 Agent 机制。**

## 另外三种有代表性的处理方案

### 1. OpenCode V2：显式的子会话，加上两层权限控制

这里说的是 **OpenCode V2 文档**，不能混用 V1 的配置字段和工具名称。

V2 的 `subagent` 工具创建一个新的子会话。调用时提供角色标识、简短描述和完整任务；前台调用等待结果，后台调用立即返回，并在完成后通知父会话。还可以传入返回的 `sessionID`，继续原来的子会话。当前文档记录的默认嵌套深度是一层。[OpenCode](https://opencode.ai/v2/docs/tools/)

它值得注意的是两个权限问题分开处理：

**第一层：主 Agent 是否允许启动某种子 Agent。**

例如，只允许调用代码探索者，不允许调用具有修改能力的执行者。

**第二层：启动之后，这个子 Agent 自己允许做什么。**

例如，只能读取 `src/`，不能编辑文件，也不能执行任意 Shell 命令。OpenCode 通过子 Agent 配置与相应权限规则表达这些约束。[OpenCode](https://opencode.ai/v2/docs/agents/)

这对应两个不同的判断：

“你可以找谁帮忙？”

“这个帮手可以做什么？”

OpenCode V2 对运行上限也有一个具体处理：达到配置的最后一步时，移除工具并要求模型总结，而不是继续允许无限调用。**这是结束策略，不是对任务完成质量的证明。**[OpenCode](https://opencode.ai/v2/docs/agents/)

### 2. LangChain Deep Agents：把 Subagent 做成可组合的接口

Deep Agents 保留了与你的 s06 接近的 `task` 委派方式，但在子 Agent 的实现和返回格式上提供更多选择。

**首先，子 Agent 不一定只有一个普通的自由循环。**

通过 `CompiledSubAgent`，一个已经编译好的 LangGraph 图也能作为子 Agent 被调用。对主 Agent 来说，它仍然是一个可委派对象；内部却可以有明确的步骤和分支。[Docs by LangChain](https://docs.langchain.com/oss/python/deepagents/subagents)

例如，一个“代码检查子 Agent”可以在内部按预设顺序执行：

“读取差异 → 静态检查 → 针对性分析 → 汇总结果”。

这说明 **Subagent 是外部协作接口，不限定内部一定怎样实现**。

**其次，结果不必只是自由文本。**

Deep Agents 可以为子 Agent 配置 `response_format`，把结构化结果序列化为 JSON 返回父 Agent，而不是直接返回最后一句自然语言。[Docs by LangChain](https://docs.langchain.com/oss/python/deepagents/subagents)

例如，你可以自行设计这样的结果结构：

```
status：完成／部分完成／失败
findings：问题列表
evidence：文件、行号或测试输出
changes：实际修改的文件
unresolved：仍未解决的问题
```

这比一个“检查完成，发现三个问题”的字符串更容易让主 Agent和程序继续处理。但**符合结构，不代表结论真实**。

**最后，同步子 Agent 和异步子 Agent 是明确分开的机制。**

其 Async Subagents 方案通过启动、查询、更新、取消等接口管理任务，使用独立的有状态子会话；主 Agent 可以先获得任务标识，而不用一直等子任务完成。运行服务需要符合对应的 Agent Protocol，也可以采用自托管部署。[Docs by LangChain](https://docs.langchain.com/oss/python/deepagents/async-subagents)

这里体现的不是“把函数改成 `async def`”，而是改变了**启动和获取结果的协议**。

### 3. OpenHands SDK：同步也可以拥有完整的子任务身份

OpenHands SDK 的 `TaskToolSet` 是一个很好的反例：

**它明确采用同步阻塞委派，但支持通过任务 ID 恢复子 Agent 的完整对话上下文。**所以“同步”不等于“只能像 s06 一样每次重新开始”。[OpenHands Docs](https://docs.openhands.dev/sdk/guides/task-tool-set)

它返回的 `TaskObservation` 包含：

`task_id`、`subagent`、`status`、`text`。

也就是把任务身份、执行者类型、完成或错误状态与实际内容分开。[OpenHands Docs](https://docs.openhands.dev/sdk/guides/task-tool-set)

相较 s06，它没有必须先引入复杂后台调度，而是先把一次委派变成**可识别、可续接、可报告状态的任务**。

![[Pasted image 20261014210253.png]]

## 从这些实现中，应该提炼哪些 Subagent 设计原则？

下面是基于前述方案的设计归纳，不是某个产品的统一接口规范。

### 1. 委派的关键不是“任务大”，而是“边界是否清楚”

“这个项目很复杂，所以开十个 Agent”不是充分的设计理由。

更合理的判断是：

**子任务能否明确说明输入、范围、产出和结束条件？它与其他任务的依赖是否足够少？**

例如，“分别检查三个相互独立模块的错误处理”适合拆开。

但“连续修改同一个函数，每一步都依赖前一步的中间判断”，通常不适合机械拆成多个并行子 Agent。

Anthropic 的多 Agent 研究系统也强调，应明确分配目标、任务边界和输出要求，避免多个执行者重复工作或遗漏关键部分。[Anthropic](https://www.anthropic.com/engineering/multi-agent-research-system)

### 2. 任务 Prompt 应该像一份交接说明，而不是一句模糊命令

你的 s06 只有 `prompt` 一个参数，但这个字符串仍然可以承载完整的任务交接。

例如，下面是一份**建议的委派内容**，不是某个 Harness 的固定语法：

```
目标：检查数据库模块中的事务处理问题。

范围：src/db/ 和对应测试，不分析 API 层。

已知背景：当前失败发生在批量写入异常时。

约束：只读分析，不修改文件，不连接生产数据库。

产出：返回问题位置、调用路径、证据和修复建议。
未验证的推测必须单独标明。

结束条件：完成范围内检查，或者明确说明阻塞原因。
```

这比“帮我看看数据库”更容易建立可靠的工作边界。

但“只读”写在 Prompt 中只是行为要求。需要强制执行时，仍应配合工具和运行环境权限。


### 3.四种“隔离”不能混为一谈 

![[Pasted image 20261014210833.png]]

Claude 的 Worktree 文档和 Pi 的权限说明都体现了这些边界的区别。[Claude Code](https://code.claude.com/docs/en/worktrees)

**s06 已经做到上下文分开，但没有因此获得另外三种隔离。**

### 4. “只返回最终结果”是上下文策略，不是禁止观察内部过程

至少要分清三类接收者：

**主 LLM**需要用于后续决策的结果。

**Harness**需要状态、日志、错误、成本和取消控制。

**用户界面**可能需要展示进度和具体工具调用。

它们不必接收同样的信息。Pi 的流式子进程事件与最终工具结果就是这种分离的一个例子。[GitHub](https://raw.githubusercontent.com/earendil-works/pi/main/packages/coding-agent/examples/extensions/subagent/README.md)
因此，好的输出边界不是“把所有东西都删掉”，而是：

**给主模型的是必要结论和证据；完整过程另外保留供检查。**

### 5. 结束、成功、正确是三个不同判断

子 Agent 不再调用工具，只能说明它进入了结束分支。

返回 `completed`，通常说明运行流程按协议结束。

至于“它真的找到了问题、修复有效、没有引入新错误”，还需要检查证据。

对子任务结果，可以要求包含实际修改、测试结果、未解决事项，而不能只接受“任务已完成”。结构化输出有助于表达这些信息，但本身不能验证真假。

### 6. 更多子 Agent 不一定更快，也不一定更省

子 Agent 隔离了主上下文，并不代表其模型调用免费。Codex 文档明确提醒，多 Agent 工作会增加 Token 消耗，且并行写代码会带来冲突和协调成本。

从执行路径上也能推导：

如果 A、B、C 能独立运行，并行可能缩短等待时间。

如果 B 必须等 A、C 必须等 B，多开 Agent 并不能消除依赖，反而多了任务交接和结果汇总。

因此，**上下文隔离、并行加速和专业分工是三种可能收益，不是每次委派都会同时获得的收益。**

Subagent 是主 Agent 按明确任务边界委派出去的执行单元。它具有自己的执行上下文；上下文可以从新任务建立，也可以从父上下文分叉。Harness 负责决定它能使用什么能力、怎样运行、怎样继续或停止，以及结果以什么形式交回。