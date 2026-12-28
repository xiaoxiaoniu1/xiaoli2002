
>"挂在循环上, 不写进循环里"_ — hook 在工具执行前后注入扩展逻辑。
>
   **Harness 层**: hook — 扩展点不侵入循环。

---

# 问题

s03 的 Agent 有权限检查了。但每次加一个新检查，比如"记录每次 bash 调用"、"操作后自动 git add"，都要修改 `agent_loop` 函数。

循环很快就变成了这样：

```python
def agent_loop(messages):
    while True:
        # ... LLM call ...
        for block in response.content:
            if block.type != "tool_use":
                continue
            log_to_file(block)          # 加一行
            check_permission(block)     # 加一行
            notify_slack(block)         # 又加一行
            output = execute(block)
            auto_git_add(block)         # 再加一行
            # ... 很快循环就认不出来了
```

你想扩展的是 Agent 的行为，但你改的却是循环本身。循环应该是一个稳定的核心，扩展应该挂在外面。

---

# 解决方案

![Hooks Overview|700](https://github.com/shareAI-lab/learn-claude-code/raw/main/s04_hooks/images/hooks-overview.svg)

s03 的循环和权限逻辑完全保留。唯一的变动是把 `check_permission()` 从循环体内移到了 hook 上，循环不再直接调用任何检查函数，改为 `trigger_hooks("PreToolUse", block)`，由注册表决定跑什么。

四个事件，覆盖一个完整的 agent cycle：

|事件|触发时机|典型用途|
|---|---|---|
|UserPromptSubmit|用户输入提交后、进入 LLM 前|输入验证、注入上下文|
|PreToolUse|工具执行前|权限检查、日志记录|
|PostToolUse|工具执行后|副作用（自动 git add 等）、输出检查|
|Stop|循环即将退出时|收尾清理、决定是否继续循环|

扩展通过 `register_hook()` 添加，循环只调用 `trigger_hooks()`。

---

# 工作原理

**hook 注册表**：一个字典，事件名映射到回调列表。

```python
HOOKS = {
    "UserPromptSubmit": [],
    "PreToolUse": [],
    "PostToolUse": [],
    "Stop": [],
}

def register_hook(event: str, callback):
    HOOKS[event].append(callback)

def trigger_hooks(event: str, *args):
    for callback in HOOKS[event]:
        result = callback(*args)
        if result is not None:   # 返回值 ≠ None → hook 说"停"
            return result
    return None
```

`PreToolUse` 返回非 `None` 时，本次工具执行被阻止；`Stop` 返回非 `None` 时，循环继续。`UserPromptSubmit` 和 `PostToolUse` 的返回值不参与控制流。

**UserPromptSubmit** 在用户输入提交后、进入 LLM 前触发。以下 hook 记录当前工作目录：

```python
def context_inject_hook(query: str) -> str | None:
    """Inject current working directory info into every prompt."""
    print(f"\033[90m[HOOK] UserPromptSubmit: working in {WORKDIR}\033[0m")
    return None   # return None = no modification, let prompt through

register_hook("UserPromptSubmit", context_inject_hook)
```

在主循环中，用户输入后立即触发：

```python
query = input("s04 >> ")
trigger_hooks("UserPromptSubmit", query)   # ← 进入 LLM 之前
history.append({"role": "user", "content": query})
agent_loop(history)
```

**PreToolUse / PostToolUse**，工具执行前后的 hook。s03 的权限检查逻辑现在包装成 PreToolUse hook，再加一个日志 hook 和一个大输出提醒：

```python
# PreToolUse: 权限检查（s03 的逻辑，从循环移到 hook）
def permission_hook(block):
    if block.name == "bash":
        for pattern in DENY_LIST:
            if pattern in block.input.get("command", ""):
                return "Permission denied by deny list"
    if block.name in ("read_file", "write_file", "edit_file"):
        path = block.input.get("path", "")
        if not (WORKDIR / path).resolve().is_relative_to(WORKDIR):
            choice = input("   Allow? [y/N] ").strip().lower()
            if choice not in ("y", "yes"):
                return "Permission denied by user"
    return None

# PreToolUse: 日志
def log_hook(block):
    print(f"[HOOK] {block.name}(...)")

# PostToolUse: 大文件提醒
def large_output_hook(block, output):
    if len(str(output)) > 100000:
        print(f"[HOOK] ⚠ Large output from {block.name}")

register_hook("PreToolUse", permission_hook)
register_hook("PreToolUse", log_hook)
register_hook("PostToolUse", large_output_hook)
```

**Stop** 在循环即将退出时触发。以下 hook 打印收尾统计：

```python
def summary_hook(messages: list) -> str | None:
    """Print a summary when the loop is about to stop."""
    tool_count = sum(1 for m in messages
                     for b in (m.get("content") if isinstance(m.get("content"), list) else [])
                     if isinstance(b, dict) and b.get("type") == "tool_result")
    print(f"\033[90m[HOOK] Stop: session used {tool_count} tool calls\033[0m")
    return None   # return None = allow stop, return string = force continuation

register_hook("Stop", summary_hook)
```

在 agent_loop 中，退出前触发：

```python
tool_calls = [
    block for block in response.content if block.type == "tool_use"
]
if not tool_calls:
    force = trigger_hooks("Stop", messages)   # ← 退出之前
    if force:
        # hook returned a message → inject it and continue
        messages.append({"role": "user", "content": force})
        continue
    return
```

**循环里只改了一处**：s03 直接调用 `check_permission(block)`，s04 改为 `trigger_hooks("PreToolUse", block)`：

```python
for block in tool_calls:
    # s03: if not check_permission(block): ...
    # s04: hook 替代硬编码
    blocked = trigger_hooks("PreToolUse", block)
    if blocked:
        results.append({"type": "tool_result", "tool_use_id": block.id,
                        "content": str(blocked)})
        continue

    handler = TOOL_HANDLERS.get(block.name)
    output = handler(**block.input) if handler else f"Unknown: {block.name}"

    trigger_hooks("PostToolUse", block, output)

    results.append({"type": "tool_result", "tool_use_id": block.id,
                    "content": output})
```

四个 hook 覆盖了 agent cycle 的关键节点：输入→执行前→执行后→退出。循环只负责调用 trigger_hooks()，具体逻辑全在 hook 回调里。

---

# 相对于s03的变更

| 组件      | 之前 (s03)                   | 之后 (s04)                                                                        |
| ------- | -------------------------- | ------------------------------------------------------------------------------- |
| 扩展方式    | check_permission() 硬编码在循环里 | HOOKS 注册表 + trigger_hooks()                                                     |
| 新函数     | —                          | register_hook, trigger_hooks                                                    |
| hook 回调 | —                          | context_inject_hook, permission_hook, log_hook, large_output_hook, summary_hook |
| 循环      | 直接调用 check_permission()    | 调用 trigger_hooks("PreToolUse", ...)                                             |
| 退出控制    | 无                          | trigger_hooks("Stop", ...) 可阻止退出                                                |
| 输入拦截    | 无                          | trigger_hooks("UserPromptSubmit", ...) 可注入上下文                                   |

---

# 试一下

```shell
cd learn-claude-code
python s04_hooks/code.py
```

试试这些 prompt：

1. `Read the file README.md`（应该直接通过，观察 hook 日志）
2. `Create a file called test.txt`（通过后观察 PostToolUse 是否触发）
3. `Delete all temporary files in /tmp`（bash + rm 触发权限 hook）

观察重点：每次工具执行前，是否出现了 `[HOOK]` 日志？权限被拒时，是 hook 拦截的还是循环里硬编码的？

---

## 接下来

[](https://github.com/shareAI-lab/learn-claude-code/blob/main/s04_hooks/README.zh.md#%E6%8E%A5%E4%B8%8B%E6%9D%A5)

Agent 现在能安全执行操作了。但它有没有停下来想过"我应该先做什么，再做什么"？给它一个复杂任务，它是一上来就动手，还是先列个计划？

s05 TodoWrite → 给 Agent 一个计划工具。先列清单，再做。

---

# 源码

```python
#!/usr/bin/env python3
"""
s04_hooks.py - Hooks

Hooks run callbacks at fixed points in the agent loop:

    User prompt
         |
         v
    UserPromptSubmit
         |
         v
    +----------+      +-------+      +------------+      +-------+
    | messages | ---> |  LLM  | ---> | PreToolUse | ---> | Tool  |
    +----------+      +---+---+      | permission |      +---+---+
         ^                | stop     | log        |          |
         |                v          +------------+          v
         |            Stop hook                         PostToolUse
         |                                               |
         +---------------- tool_result ------------------+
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

SYSTEM = f"You are a coding agent at {WORKDIR}. Use tools to solve tasks. Act, don't explain."


# -- From s02-s03: tool implementations --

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
        file_path = (WORKDIR / path).resolve()
        lines = file_path.read_text(encoding="utf-8").splitlines()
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
]

TOOL_HANDLERS = {
    "bash": run_bash, "read_file": run_read, "write_file": run_write,
    "edit_file": run_edit, "glob": run_glob,
}


# -- New in s04: hook system (s03 permission logic now uses hooks) --

HOOKS = {"UserPromptSubmit": [], "PreToolUse": [], "PostToolUse": [], "Stop": []}

def register_hook(event: str, callback):
    HOOKS[event].append(callback)

def trigger_hooks(event: str, *args):
    for callback in HOOKS[event]:
        result = callback(*args)
        if result is not None:  # A hook result blocks this tool call.
            return result
    return None


# s03 permission check logic, now wrapped as a hook
DENY_LIST = ["rm -rf /", "sudo", "shutdown", "reboot", "mkfs", "dd if="]
DESTRUCTIVE_COMMAND_WORD = re.compile(
    r"(?i)(?:^|[;&|()\n])\s*(?:rm|del)(?=\s|$|[;&|()])"
)
DESTRUCTIVE = ["rm ", "> /etc/", "chmod 777"]


def contains_destructive_command(command: str) -> bool:
    return bool(DESTRUCTIVE_COMMAND_WORD.search(command))


def permission_hook(block):
    """PreToolUse: s03 check_permission() logic moved here."""
    if block.name == "bash":
        command = block.input.get("command", "")
        for pattern in DENY_LIST:
            if pattern in command:
                print(f"\n\033[31m[blocked] '{pattern}'\033[0m")
                return "Permission denied by deny list"
        if contains_destructive_command(command) or any(
            kw in command for kw in DESTRUCTIVE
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

# UserPromptSubmit hook: log user input before it reaches the LLM
def context_inject_hook(query: str):
    print(f"\033[90m[HOOK] UserPromptSubmit: working in {WORKDIR}\033[0m")
    return None

# Stop hook: print summary when loop is about to exit
def summary_hook(messages: list):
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


# -- Agent loop: same structure as s03, but no hard-coded check --
# s03: if not check_permission(block): ...
# s04: if trigger_hooks("PreToolUse", block): ...

def agent_loop(messages: list):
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
        for block in tool_calls:
            # s04 change: hook replaces hard-coded check_permission()
            blocked = trigger_hooks("PreToolUse", block)
            if blocked:
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": str(blocked)})
                continue

            handler = TOOL_HANDLERS.get(block.name)
            output = handler(**block.input) if handler else f"Unknown: {block.name}"

            trigger_hooks("PostToolUse", block, output)  # s04: post hook

            results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})

        messages.append({"role": "user", "content": results})


if __name__ == "__main__":
    print("s04: Hooks - extension logic on hooks, loop stays clean")
    print("Enter a question, press Enter to send. Type q to quit.\n")

    history = []
    while True:
        try:
            # \001/\002 tell Readline the ANSI escapes have zero display width.
            query = input("\001\033[36m\002s04 >> \001\033[0m\002")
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

```python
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

SYSTEM = f"You are a coding agent at {WORKDIR}. Use tools to solve tasks. Act, don't explain."


# -- From s02-s03: tool implementations --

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
        file_path = (WORKDIR / path).resolve()
        lines = file_path.read_text(encoding="utf-8").splitlines()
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
]

TOOL_HANDLERS = {
    "bash": run_bash, "read_file": run_read, "write_file": run_write,
    "edit_file": run_edit, "glob": run_glob,
}
```

这部分代码和前面的s03相同

---
## 1.HOOKS：保存所有Hook

```python
HOOKS = {
    "UserPromptSubmit": [],
    "PreToolUse": [],
    "PostToolUse": [],
    "Stop": []
}
```

可以把它理解成 4 个插槽：

```
HOOKS
│
├── UserPromptSubmit   用户输入后
│
├── PreToolUse         工具执行前
│
├── PostToolUse        工具执行后
│
└── Stop               Agent 准备结束时
```

一开始都是空的：

```
"PreToolUse": []
```

意思就是：

> 工具执行前，目前没有额外函数需要运行。

---

## 2.register_hook():把函数“挂”上去

```python
def register_hook(event: str, callback):
    HOOKS[event].append(callback)
```

这个函数只有一个作用：

> 把某个函数注册到某个 Hook 位置。

例如：

```
register_hook("PreToolUse", permission_hook)
```

原来：

```
HOOKS["PreToolUse"]
```

是：

```
[]
```

注册后变成：

```
[
    permission_hook
]
```

再执行：

```
register_hook("PreToolUse", log_hook)
```

就变成：

```
[
    permission_hook,
    log_hook
]
```

所以这里：

```
register_hook("UserPromptSubmit", context_inject_hook)

register_hook("PreToolUse", permission_hook)
register_hook("PreToolUse", log_hook)

register_hook("PostToolUse", large_output_hook)

register_hook("Stop", summary_hook)
```

实际上建立的是：

```
UserPromptSubmit
    └── context_inject_hook

PreToolUse
    ├── permission_hook
    └── log_hook

PostToolUse
    └── large_output_hook

Stop
    └── summary_hook
```

注意：

> `register_hook()` 不执行这些函数，只是登记它们。

---
## 3.trigger_hooks():真正执行Hook

这是整个Hook系统最核心的函数：

```python
def trigger_hooks(event: str, *args):

    for callback in HOOKS[event]:

        result = callback(*args)

        if result is not None:
            return result

    return None
```

例如：

```
trigger_hooks("PreToolUse", block)
```

首先找到：

```
HOOKS["PreToolUse"]
```

里面是：

```
[
    permission_hook,
    log_hook
]
```

于是实际上就是依次：

```
permission_hook(block)
log_hook(block)
```

所以：

```
trigger_hooks("PreToolUse", block)

          ↓

permission_hook(block)

          ↓

log_hook(block)
```

---

### args是什么

这里：

```
def trigger_hooks(event: str, *args):
```

`*args` 表示：

> 接收任意数量的位置参数。

比如：

```
trigger_hooks("PreToolUse", block)
```

那么：

```
args = (block,)
```

执行：

```
callback(*args)
```

就相当于：

```
callback(block)
```

而这里：

```
trigger_hooks("PostToolUse", block, output)
```

那么：

```
args = (block, output)
```

于是：

```
callback(*args)
```

相当于：

```
large_output_hook(block, output)
```

所以这样写，是因为不同 Hook 需要的参数数量不同。

---

### 为什么Hook返回非None就停止？

这里：

```
result = callback(*args)

if result is not None:
    return result
```

定义了一条规则：

```
返回 None
   ↓
这个 Hook 没有阻止流程
   ↓
继续执行下一个 Hook


返回字符串等其他东西
   ↓
立即停止
   ↓
把这个结果返回
```

例如：

```
permission_hook(block)
```

正常：

```
return None
```

继续执行 `log_hook`。

如果危险：

```
return "Permission denied by user"
```

那么 `trigger_hooks()` 直接返回：

```
"Permission denied by user"
```

后面的 Hook 都不执行了。

---

## 4.contains_destructive_command()

```python
def contains_destructive_command(command: str) -> bool:
    return bool(DESTRUCTIVE_COMMAND_WORD.search(command))
```

作用：

> 检查 Bash 命令中有没有独立出现的 `rm` 或 `del` 这样的删除命令。

例如：

```
contains_destructive_command("rm test.txt")
```

结果：

```
True
```

而：

```
contains_destructive_command("echo normal")
```

结果：

```
False
```

它只是一个辅助函数，真正使用它的是：

```
permission_hook()
```

---

## 5.`permission_hook()`：权限检查 Hook

这个是最重要的 Hook。

```
def permission_hook(block):
```

它原本就是 s03 的：

```
check_permission()
```

到了 s04，只是把它包装成一个 `PreToolUse Hook`。

注册：

```
register_hook(
    "PreToolUse",
    permission_hook
)
```

意味着：

> 每次工具真正执行之前，都先运行权限检查。

---

### 第一部分：检查Bash

```
if block.name == "bash":
```

只有 Bash 工具才进入这里。

例如模型请求：

```
bash({
    "command": "rm test.txt"
})
```

取出 command：

```
command = block.input.get("command", "")
```

得到：

```
"rm test.txt"
```

---

#### 第一层：DENY_LIST

```
for pattern in DENY_LIST:
    if pattern in command:
```

比如：

```
DENY_LIST = [
    "rm -rf /",
    "sudo",
    "shutdown",
    ...
]
```

如果：

```
sudo reboot
```

命中：

```
"sudo"
```

直接：

```
return "Permission denied by deny list"
```

所以：

```
sudo reboot
     ↓
DENY_LIST
     ↓
直接拒绝
     ↓
不询问用户
```

---

#### 第二层：危险操作询问用户

```
if contains_destructive_command(command) or any(
    kw in command for kw in DESTRUCTIVE
):
```

例如：

```
rm test.txt
```

然后：

```
choice = input("Allow? [y/N] ")
```

如果输入：

```
y
```

不会 return，继续往下走。

如果：

```
n
```

执行：

```
return "Permission denied by user"
```

所以：

```
rm test.txt
     ↓
危险操作
     ↓
询问用户
     ↓
 y         n
 ↓         ↓
执行      拒绝
```

---

### 第二部分：文件路径检查

```
if block.name in (
    "read_file",
    "write_file",
    "edit_file"
):
```

例如：

```
read_file("../../password.txt")
```

通过：

```
(WORKDIR / path).resolve()
```

得到真实路径。

然后：

```
.is_relative_to(WORKDIR)
```

判断是不是还在项目目录里面。

如果跑出项目目录：

```
WORKDIR
│
├── main.py        ← 正常
│
└── src
    └── a.py       ← 正常

../password.txt    ← workspace 外
```

就询问用户：

```
Access outside workspace
Allow? [y/N]
```

---

### 最后的return None

```
return None
```

意思是：

> 所有权限检查都通过，没有理由阻止工具。

因此：

```
permission_hook 返回 None
                ↓
             允许执行
```

---

## 6.log_hook():记录工具调用

```python
def log_hook(block):

    args_preview = str(
        list(block.input.values())[:2]
    )[:60]

    print(
        f"[HOOK] {block.name}({args_preview})"
    )

    return None
```

它就是打印日志。

例如调用：

```
read_file({
    "path": "main.py"
})
```

可能显示：

```
[HOOK] read_file(['main.py'])
```

这行：

```
list(block.input.values())[:2]
```

表示：

> 最多只拿前两个参数。

然后：

```
[:60]
```

表示：

> 最多显示 60 个字符。

防止日志太长。

最后：

```
return None
```

说明它只是记录，不阻止工具。

---
## 7.`large_output_hook()`：检查工具输出

```python
def large_output_hook(block, output):
    """PostToolUse: warn on large output."""
    if len(str(output)) > 100000:
        print(f"\033[33m[HOOK] Large output from {block.name}: {len(str(output))} chars\033[0m")
    return None
```

```
def large_output_hook(block, output):
```

这个和前面的两个不同。

它注册的是：

```
PostToolUse
```

也就是说：

```
Tool 已经执行完成
      ↓
得到 output
      ↓
large_output_hook
```

代码：

```
if len(str(output)) > 100000:
```

如果输出超过 10 万字符：

```
print(
    f"[HOOK] Large output from ..."
)
```

只是警告。

不会阻止。

所以：

```
PreToolUse
   ↓
检查“能不能执行”

Tool
   ↓

PostToolUse
   ↓
检查“执行后的结果”
```

这是两个 Hook 最根本的区别。

---

## 8.context_inject_hook()

```python
def context_inject_hook(query: str):

    print(
        f"[HOOK] UserPromptSubmit: "
        f"working in {WORKDIR}"
    )

    return None
```

它发生在用户提交 Prompt 以后。

例如：

```
用户：
帮我读取 main.py

        ↓

UserPromptSubmit Hook

        ↓

LLM
```

目前这个函数其实非常简单，只打印：

```
working in 当前工作目录
```

虽然名字叫：

```
context_inject_hook
```

但是当前代码实际上没有真正“inject context”。

所以这里主要是为了展示：

> 用户输入进入 Agent 之前，也可以预留 Hook。

以后可以做：

```
添加项目上下文
检查用户输入
记录 Prompt
修改 Prompt
加入额外说明
```

---

·## 9.`summary_hook()`：Agent 结束时统计


```
def summary_hook(messages: list):
```

它注册到：

```
register_hook("Stop", summary_hook)
```

什么时候触发？

当：

```
if not tool_calls:
```

即：

> LLM 已经不再要求调用工具，Agent 准备结束。

代码主要在统计：

```
tool_count
```

也就是历史消息里有多少个：

```
"type": "tool_result"
```

最后打印：

```
[HOOK] Stop: session used 5 tool calls
```

所以：

```
Agent 完成任务
      ↓
准备退出
      ↓
Stop Hook
      ↓
summary_hook
      ↓
打印使用了多少次工具
```

---

## 10.这些Hook是怎么和agent_loop连起来的

你重点看三行。

第一行：

```
blocked = trigger_hooks(
    "PreToolUse",
    block
)
```

含义：

```
Tool 执行前
    ↓
运行 permission_hook
    ↓
运行 log_hook
```

如果权限 Hook 返回拒绝信息：

```
if blocked:
```

则：

```
continue
```

跳过工具执行。

---

第二行：

```
output = handler(**block.input)
```

真正执行工具。

---

第三行：

```
trigger_hooks(
    "PostToolUse",
    block,
    output
)
```

工具执行完之后，再执行：

```
large_output_hook(block, output)
```

所以这三行可以直接记成：

```
trigger_hooks("PreToolUse", block)

output = 执行工具()

trigger_hooks("PostToolUse", block, output)
```

即：

```
执行前 Hook
    ↓
真正执行
    ↓
执行后 Hook
```

## 11.最后用一个完整例子串起来

用户说：

```
删除 test.txt
```

LLM 返回：

```
bash({
    "command": "rm test.txt"
})
```

Agent：

```
blocked = trigger_hooks(
    "PreToolUse",
    block
)
```

然后：

```
PreToolUse
     ↓
permission_hook
     ↓
发现 rm
     ↓
Allow? [y/N]
```

假设用户输入：

```
y
```

于是：

```
permission_hook
→ None
```

继续：

```
log_hook
     ↓
打印：
[HOOK] bash(['rm test.txt'])
     ↓
return None
```

于是：

```
blocked = None
```

不会进入：

```
if blocked:
```

继续真正执行：

```
output = run_bash("rm test.txt")
```

执行完成后：

```
trigger_hooks(
    "PostToolUse",
    block,
    output
)
```

执行：

```
large_output_hook(block, output)
```

输出没超过 10 万字符：

```
return None
```

最后把工具结果放回：

```
results.append(...)
```

再给 LLM。

完整链路就是：

```
用户
 ↓
UserPromptSubmit
 ↓
LLM
 ↓
tool_use: rm test.txt
 ↓
PreToolUse
 ├─ permission_hook
 └─ log_hook
 ↓
run_bash()
 ↓
PostToolUse
 └─ large_output_hook
 ↓
tool_result
 ↓
LLM
 ↓
Stop
 └─ summary_hook
```

最核心的理解是：

```
Hook 不是新的 Agent Loop。

Hook 是 Agent Loop 中预留的“扩展插口”。
```

而这段代码中：

```
register_hook()
```

负责“把函数挂上去”，

```
trigger_hooks()
```

负责“运行挂在这里的函数”。

其他的 `permission_hook`、`log_hook` 等，只是具体挂上去的功能。