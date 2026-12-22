
_"加一个工具, 只加一个 handler"_ — 循环不用动, 新工具注册进 dispatch map 就行。

**Harness 层**: 工具分发 — 扩展模型能触达的边界

---

# 全局视角：工具分发

![Tool Dispatch|700](https://github.com/shareAI-lab/learn-claude-code/raw/main/s02_tool_use/images/tool-dispatch.svg)

s01 的循环完全保留（LLM 调用、`tool_use` block 判断、消息追加）。唯一的变动在工具执行那 1 行：`run_bash()` 替换为 `TOOL_HANDLERS[block.name]()` 查表分发。

给 Agent 加一个工具只需要做两件事：

1. **定义工具**：在 `TOOLS` 数组里加一条描述
2. **注册处理函数**：在 `TOOL_HANDLERS` 字典里加一个映射

---

# 从1个工具到5个工具

s01 只有一个 bash：

```python
TOOLS = [{"name": "bash", ...}]

def run_bash(command): ...
```

s02 加到 5 个，每个工具都是独立定义：

```python
TOOLS = [
    {"name": "bash",       "description": "Run a shell command.", ...},
    {"name": "read_file",  "description": "Read file contents.",  ...},
    {"name": "write_file", "description": "Write content to file.", ...},
    {"name": "edit_file",  "description": "Replace text in file once.", ...},
    {"name": "glob",       "description": "Find files by pattern.", ...},
]
```

每个工具有自己的实现函数：

```python
def run_read(path, limit=None):
    lines = safe_path(path).read_text(encoding="utf-8").splitlines()
    if limit:
        lines = lines[:limit]
    return "\n".join(lines)

def run_write(path, content):
    safe_path(path).write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} bytes to {path}"

def run_edit(path, old_text, new_text):
    text = safe_path(path).read_text(encoding="utf-8")
    if old_text not in text:
        return "Error: text not found"
    safe_path(path).write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
    return f"Edited {path}"

def run_glob(pattern):
    import glob as g
    matches = sorted(set(g.glob(
        pattern, root_dir=WORKDIR, recursive=True)))
    shown = matches[:200]
    if len(matches) > 200:
        shown.append("... (more matches omitted; narrow the pattern)")
    return "\n".join(shown)
```

---
# 工具分发

```python
TOOL_HANDLERS = {
    "bash":       run_bash,
    "read_file":  run_read,
    "write_file": run_write,
    "edit_file":  run_edit,
    "glob":       run_glob,
}

# 循环里只改了一行——从硬编码 run_bash 变成查表：
for block in tool_calls:
    handler = TOOL_HANDLERS[block.name]    # 查表
    output = handler(**block.input)         # 调用
    results.append(...)
```

加一个工具 = 在 `TOOLS` 数组加一条 + 在 `TOOL_HANDLERS` 字典加一行。循环不变。

---
# 多个工具调用

模型经常一次返回多个 tool_use："读一下 a.py 和 b.py，然后列出所有 .py 文件"。

这些调用按照 `response.content` 中的原始顺序逐个执行。

---

# 速查

| 概念            | 一句话                           |     |
| ------------- | ----------------------------- | --- |
| TOOL_HANDLERS | 工具名 → 处理函数的字典。加工具 = 加一行映射     |     |
| 工具定义          | 告诉模型"我能做什么"的 JSON schema      |     |
| 多工具调用         | 模型可一次返回多个 tool_use，并按原始顺序逐个执行 |     |
| 循环不变          | s01 的 `while True` 循环一行都没改    |     |

---

# 相对于s01的变更

|组件|之前 (s01)|之后 (s02)|
|---|---|---|
|工具数量|1 (bash)|5 (+read, write, edit, glob)|
|工具执行|硬编码 `run_bash()`|TOOL_HANDLERS 查表分发|
|路径安全|无|safe_path 校验（仅 file tools）|
|循环|`while True` + `tool_use` block|与 s01 完全一致|

---

# 试一下

试试这些 prompt：

1. `Read the file README.md and tell me what this project is about`
2. `Create a file called test.py that prints "hello", then read it back`
3. `Find all Python files in this directory`
4. `Read both README.md and requirements.txt, then create a summary file`

观察重点：模型什么时候只调一个工具，什么时候一次调多个？多个工具调用的顺序和结果是否正确？


---

# 接下来

现在 Agent 有 5 个专用工具。file tools 受 `safe_path` 保护，但 bash 不受限制，`rm -rf /` 还是能跑。

s03 Permission → 在工具执行之前加一道门：这个操作安全吗？需要用户批准吗？


---

# 源码

```python
#!/usr/bin/env python3
"""
s02_tool_use.py - Tools

The agent loop from s01 does not change. This lesson adds four tools
and a dispatch map:

    +----------+      +-------+      +--------------------------+
    |   User   | ---> |  LLM  | ---> | Tool Dispatch            |
    |  prompt  |      |       |      | bash       -> run_bash   |
    +----------+      +---+---+      | read_file  -> run_read   |
                          ^          | write_file -> run_write  |
                          |          | edit_file  -> run_edit   |
                          +----------+ glob       -> run_glob   |
                          tool_result+--------------------------+

  + run_read / run_write / run_edit / run_glob
  + TOOL_HANDLERS instead of a hard-coded run_bash call
  + safe_path to keep file tools inside the workspace

Key insight: the loop stays the same; only tool registration and dispatch grow.
"""

import os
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


# -- From s01 (unchanged) --

def run_bash(command: str) -> str:
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    if any(d in command for d in dangerous):
        return "Error: Dangerous command blocked"
    try:
        r = subprocess.run(command, shell=True, cwd=WORKDIR,
                           capture_output=True, text=True, errors="replace",
                           timeout=120)
        out = (r.stdout + r.stderr).strip()
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"
    except (FileNotFoundError, OSError) as e:
        return f"Error: {e}"


# -- New in s02: four tools --

def safe_path(p: str) -> Path:
    path = (WORKDIR / p).resolve()
    if not path.is_relative_to(WORKDIR):
        raise ValueError(f"Path escapes workspace: {p}")
    return path


def run_read(path: str, limit: int | None = None) -> str:
    try:
        lines = safe_path(path).read_text(encoding="utf-8").splitlines()
        if limit and limit < len(lines):
            lines = lines[:limit] + [f"... ({len(lines) - limit} more lines)"]
        return "\n".join(lines)
    except Exception as e:
        return f"Error: {e}"


def run_write(path: str, content: str) -> str:
    try:
        file_path = safe_path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} bytes to {path}"
    except Exception as e:
        return f"Error: {e}"


def run_edit(path: str, old_text: str, new_text: str) -> str:
    try:
        file_path = safe_path(path)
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


# -- New in s02: tool definitions (one tool in s01, five in s02) --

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

# -- New in s02: dispatch map (replaces s01's hard-coded run_bash call) --

TOOL_HANDLERS = {
    "bash": run_bash, "read_file": run_read, "write_file": run_write,
    "edit_file": run_edit, "glob": run_glob,
}


# -- The agent loop keeps the same shape as s01; only dispatch changes --
# s01: output = run_bash(block.input["command"])
# s02: output = TOOL_HANDLERS[block.name](**block.input)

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
            return

        results = []
        for block in tool_calls:
            print(f"\033[33m> {block.name}\033[0m")
            handler = TOOL_HANDLERS.get(block.name)
            output = handler(**block.input) if handler else f"Unknown: {block.name}"
            print(str(output)[:200])
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})

        messages.append({"role": "user", "content": results})


if __name__ == "__main__":
    print("s02: Tool Use - four tools added to s01")
    print("Enter a question, press Enter to send. Type q to quit.\n")

    history = []
    while True:
        try:
            # \001/\002 tell Readline the ANSI escapes have zero display width.
            query = input("\001\033[36m\002s02 >> \001\033[0m\002")
        except (EOFError, KeyboardInterrupt):
            break
        if query.strip().lower() in ("q", "exit", ""):
            break
        history.append({"role": "user", "content": query})
        agent_loop(history)
        for block in history[-1]["content"]:
            if getattr(block, "type", None) == "text":
                print(block.text)
        print()
```

---

```python
override = True
#.env > 当前环境变量

override = False
#当前环境变量 > .env
```

---

```python
if os.getenv("ANTHROPIC_BASE_URL"):
	os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)
```

如果设置了自定义的 `ANTHROPIC_BASE_URL`，就把环境变量里的 `ANTHROPIC_AUTH_TOKEN` 删除掉，避免它干扰认证。

拆开看。

`os.getenv("ANTHROPIC_BASE_URL")` 是读取环境变量：

```
ANTHROPIC_BASE_URL
```

比如你的 `.env` 里可能写了：

```
ANTHROPIC_BASE_URL=https://xxx.com
```

如果这个变量存在且不为空，那么：

```
if os.getenv("ANTHROPIC_BASE_URL"):
```

条件就成立。

然后执行：

```
os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)
```

`os.environ` 可以理解成：

```
{
    "ANTHROPIC_API_KEY": "...",
    "ANTHROPIC_AUTH_TOKEN": "...",
    "ANTHROPIC_BASE_URL": "..."
}
```

`pop()` 就是把某个环境变量删掉：

```
os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)
```

相当于：

```
删除 ANTHROPIC_AUTH_TOKEN
```

后面的 `None` 是为了防止它本来就不存在时报错。

---

```python
WORKDIR = Path.cwd()
client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))
MODEL = os.environ["MODEL_ID"]
```

这三行分别是在设置工作目录、创建 Anthropic 客户端、读取模型名。

os.environ可以理解为一个保存环境变量的字典

---

```python
def safe_path(p: str) -> Path:
    path = (WORKDIR / p).resolve()
    if not path.is_relative_to(WORKDIR):
        raise ValueError(f"Path escapes workspace: {p}")
    return path
```

```
def safe_path(p: str) -> Path:
    path = (WORKDIR / p).resolve()
```

假设：

```
WORKDIR = /Users/me/project
p = "src/main.py"
```

那么：

```
WORKDIR / p
```

得到：

```
/Users/me/project/src/main.py
```

`.resolve()` 会把路径规范化。

比如：

```
src/../data/a.txt
```

会变成类似：

```
/Users/me/project/data/a.txt
```

然后：

```
if not path.is_relative_to(WORKDIR):
    raise ValueError(f"Path escapes workspace: {p}")
```

检查最终路径是不是还在 `WORKDIR` 里面。

例如：

```
p = "../../etc/passwd"
```

解析后可能变成：

```
/etc/passwd
```

它不属于：

```
/Users/me/project
```

于是报错。

所以这就是你之前问的“路径沙箱”：

```
WORKDIR
┌──────────────────────────┐
│ project                  │
│ ├── a.py        ✓        │
│ ├── src/         ✓        │
│ └── data/        ✓        │
└──────────────────────────┘

/etc/passwd          ✗
../other_project     ✗
```

---

```python
def run_read(path: str, limit: int | None = None) -> str:
    try:
        lines = safe_path(path).read_text(encoding="utf-8").splitlines()
        if limit and limit < len(lines):
            lines = lines[:limit] + [f"... ({len(lines) - limit} more lines)"]
        return "\n".join(lines)
    except Exception as e:
        return f"Error: {e}"

```

`run_read()` 是读文件：

```
def run_read(path: str, limit: int | None = None) -> str:
```

这里：

```
path: str
```

表示 `path` 应该是字符串。

```
limit: int | None = None
```

表示 `limit` 可以是：

```
整数
或者 None
```

例如：

```
run_read("a.txt")
run_read("a.txt", 20)
```

然后：

```
lines = safe_path(path).read_text(
    encoding="utf-8"
).splitlines()
```

相当于三步：

```
file_path = safe_path(path)
text = file_path.read_text(encoding="utf-8")
lines = text.splitlines()
```

假设文件内容：

```
hello
world
abc
```

那么：

```
splitlines()
```

得到：

```
["hello", "world", "abc"]
```

接着：

```
if limit and limit < len(lines):
```

例如：

```
limit = 2
len(lines) = 10
```

那么只保留前 2 行：

```
lines = lines[:limit]
```

然后额外添加：

```
... (8 more lines)
```

最后：

```
return "\n".join(lines)
```

重新拼成字符串。

所以：

```
run_read("a.txt", 2)
```

可能返回：

```
hello
world
... (8 more lines)
```

---

```python
def run_write(path: str, content: str) -> str:
    try:
        file_path = safe_path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} bytes to {path}"
    except Exception as e:
        return f"Error: {e}"
```

`run_write()` 是写文件：

```
def run_write(path: str, content: str) -> str:
```

首先：

```
file_path = safe_path(path)
```

保证不能写到工作区外。

然后：

```
file_path.parent.mkdir(
    parents=True,
    exist_ok=True
)
```

这个很重要。

假设你要写：

```
src/utils/test.txt
```

但是：

```
src/utils/
```

还不存在。

这句代码就会自动创建目录。

其中：

```
parents=True
```

表示父目录也一起创建。

```
exist_ok=True
```

表示目录已经存在也不要报错。

然后：

```
file_path.write_text(
    content,
    encoding="utf-8"
)
```

把内容写进去。

注意：`write_text()` 默认是覆盖文件。

例如原来：

```
hello
```

执行：

```
run_write("a.txt", "abc")
```

之后文件就只剩：

```
abc
```

不是追加。

---

```python
def run_edit(path: str, old_text: str, new_text: str) -> str:
    try:
        file_path = safe_path(path)
        text = file_path.read_text(encoding="utf-8")
        if old_text not in text:
            return f"Error: text not found in {path}"
        file_path.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
        return f"Edited {path}"
    except Exception as e:
        return f"Error: {e}"

```

`run_edit()` 是局部修改：

```
def run_edit(
    path: str,
    old_text: str,
    new_text: str
) -> str:
```

先读文件：

```
text = file_path.read_text(encoding="utf-8")
```

然后检查：

```
if old_text not in text:
```

如果找不到要替换的文字，就返回错误。

否则：

```
text.replace(old_text, new_text, 1)
```

注意最后这个：

```
1
```

表示：

> 只替换第一次出现的内容。

例如文件：

```
hello
hello
hello
```

执行：

```
run_edit(
    "a.txt",
    "hello",
    "world"
)
```

结果：

```
world
hello
hello
```

而不是全部替换。

---

```python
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

```

最后是 `run_glob()`：

```
def run_glob(pattern: str) -> str:
```

作用是：

> 根据通配符搜索文件。

例如：

```
run_glob("*.py")
```

找当前工作目录下的 Python 文件。

```
run_glob("src/*.py")
```

找 `src` 里的 Python 文件。

```
run_glob("**/*.py")
```

递归搜索所有目录中的 Python 文件。

这里：

```
import glob as g
```

就是把 `glob` 模块改名成 `g`：

```
g.glob(...)
```

等价于：

```
glob.glob(...)
```

核心搜索：

```
g.glob(
    pattern,
    root_dir=WORKDIR,
    recursive=True
)
```

表示：

```
从 WORKDIR 开始
按照 pattern 搜索
允许递归搜索
```

然后这一段：

```
if (WORKDIR / match).resolve().is_relative_to(WORKDIR)
```

又做了一次安全检查，保证搜索结果仍然在工作目录内。

之后：

```
shown = matches[:200]
```

最多展示 200 个。

因为如果 Agent 执行：

```
run_glob("**/*")
```

可能一下找到几万个文件，全部返回给 LLM 会非常浪费 token。

```text

safe_path
    ↓
负责安全检查

run_read
    ↓
读取文件

run_write
    ↓
创建/覆盖文件

run_edit
    ↓
局部修改文件

run_glob
    ↓
搜索文件

先 glob 找文件
↓
read 看代码
↓
edit 修改代码
↓
write 创建新文件
```

---

```python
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
```

这 5 个工具的定义，本质上都需要 3 类信息：

```
{
    "name": "...",
    "description": "...",
    "input_schema": {...}
}
```

其中：

- `name`：工具名，LLM 调用时用它区分工具。
- `description`：告诉 LLM 这个工具是干什么的。
- `input_schema`：告诉 LLM 调用这个工具时，要传哪些参数、参数是什么类型。

`input_schema` 里又主要有：

```
{
    "type": "object",
    "properties": {...},
    "required": [...]
}
```

`properties` 定义“有哪些参数”，`required` 定义“哪些参数必须提供”。

具体这几个工具：

|工具|作用|参数|必填|
|---|---|---|---|
|`bash`|执行 shell 命令|`command: string`|`command`|
|`read_file`|读取文件|`path: string`, `limit: integer`|`path`|
|`write_file`|写文件|`path: string`, `content: string`|`path`, `content`|
|`edit_file`|替换文件中的文本|`path: string`, `old_text: string`, `new_text: string`|全部|
|`glob`|按模式搜索文件|`pattern: string`|`pattern`|

例如 `read_file`：

```
{
    "name": "read_file",
    "description": "Read file contents.",
    "input_schema": {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "limit": {"type": "integer"}
        },
        "required": ["path"]
    }
}
```

意思就是：

> 如果 LLM 要调用 `read_file`，必须给一个字符串类型的 `path`，`limit` 可以给，也可以不给。

比如合法调用可以是：

```
{
    "path": "main.py",
    "limit": 100
}
```

也可以：

```
{
    "path": "main.py"
}
```

因为 `limit` 不在：

```
"required": ["path"]
```

里面。

你可以把整个 `TOOLS` 理解为：**给 LLM 的“工具说明书”**。真正执行功能的是你前面写的 `run_read()`、`run_write()`、`run_edit()` 等函数；这里的 `TOOLS` 只是告诉模型“你有哪些工具、每个工具应该怎么传参数”。


---

```python
# -- New in s02: dispatch map (replaces s01's hard-coded run_bash call) --

TOOL_HANDLERS = {
    "bash": run_bash, "read_file": run_read, "write_file": run_write,
    "edit_file": run_edit, "glob": run_glob,
}

```

这一段是在建立一个“工具名 → 实际执行函数”的映射表。

```
TOOL_HANDLERS = {
    "bash": run_bash,
    "read_file": run_read,
    "write_file": run_write,
    "edit_file": run_edit,
    "glob": run_glob,
}
```

可以把它理解成：

```
LLM 请求的工具名        Python 真正执行的函数

"bash"          →      run_bash
"read_file"     →      run_read
"write_file"    →      run_write
"edit_file"     →      run_edit
"glob"          →      run_glob
```

例如模型返回：

```
tool_name = "read_file"
```

程序就可以：

```
handler = TOOL_HANDLERS[tool_name]
```

这时候：

```
handler
```

其实就是：

```
run_read
```

然后再执行：

```
handler(**tool_input)
```

假设：

```
tool_input = {
    "path": "main.py",
    "limit": 20
}
```

那实际上等价于：

```
run_read(
    path="main.py",
    limit=20
)
```

这里最重要的是：字典里存的不是函数执行结果，而是“函数本身”。

例如：

```
"read_file": run_read
```

注意没有括号。

如果写成：

```
"read_file": run_read()
```

那就是立即执行函数了，这是完全不同的。

这也是注释里说的：

```
# dispatch map
```

`dispatch` 就是“分发”。

以前 s01 可能写死成：

```
if tool_name == "bash":
    result = run_bash(...)
```

现在可以统一写成类似：

```
handler = TOOL_HANDLERS[tool_name]
result = handler(**tool_input)
```

这样以后新增工具时，只需要：

```
TOOL_HANDLERS["new_tool"] = run_new_tool
```

不用写一堆：

```
if ...
elif ...
elif ...
```

所以这段代码本质上就是一个“工具路由表”。

---
```python
# -- The agent loop keeps the same shape as s01; only dispatch changes --
# s01: output = run_bash(block.input["command"])
# s02: output = TOOL_HANDLERS[block.name](**block.input)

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
            return

        results = []
        for block in tool_calls:
            print(f"\033[33m> {block.name}\033[0m")
            handler = TOOL_HANDLERS.get(block.name)
            output = handler(**block.input) if handler else f"Unknown: {block.name}"
            print(str(output)[:200])
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})

        messages.append({"role": "user", "content": results})
```

这段就是整个 Agent 的核心循环。可以先看成：

```
messages
   ↓
发给 Claude
   ↓
Claude 返回内容
   ↓
有没有调用工具？
   ├─ 没有 → 结束
   └─ 有
       ↓
    执行工具
       ↓
    把工具结果追加进 messages
       ↓
    再发给 Claude
       ↓
    循环
```

先看函数：

```
def agent_loop(messages: list):
```

表示传入一整个对话历史 `messages`。

比如：

```
messages = [
    {"role": "user", "content": "帮我看看 main.py"}
]
```

然后：

```
while True:
```

表示不断循环，直到模型不再调用工具。

第一步，调用 Claude：

```
response = client.messages.create(
    model=MODEL,
    system=SYSTEM,
    messages=messages,
    tools=TOOLS,
    max_tokens=8000,
)
```

这里传进去：

```
model      → 用哪个模型
system     → 系统提示词
messages   → 当前对话历史
tools      → 模型可以使用哪些工具
max_tokens → 最大输出长度
```

模型返回结果放到：

```
response
```

然后：

```
messages.append({
    "role": "assistant",
    "content": response.content
})
```

把 Claude 刚刚的回答加入对话历史。

这是很重要的，因为下一轮 Claude 需要知道自己上一轮说过什么、调用过什么工具。

接着：

```
tool_calls = [
    block
    for block in response.content
    if block.type == "tool_use"
]
```

这段是在 Claude 的回答中筛选所有“工具调用”。

因为 `response.content` 里面可能同时存在：

```
text
tool_use
text
tool_use
```

例如模型可能返回：

```
我要先读取 main.py

tool_use:
    name = "read_file"
    input = {"path": "main.py"}
```

这里只把：

```
block.type == "tool_use"
```

的部分拿出来。

所以：

```
tool_calls
```

最终可能是：

```
[
    read_file 调用,
    glob 调用
]
```

然后：

```
if not tool_calls:
    return
```

如果模型这一轮没有要求调用任何工具，说明它已经准备给最终答案了。

于是退出：

```
没有 tool_use
↓
agent_loop 结束
```

如果有工具调用，就进入：

```
results = []
```

这个列表专门保存所有工具执行结果。

然后：

```
for block in tool_calls:
```

依次处理每一个工具调用。

例如某个 `block` 可能是：

```
name = "read_file"
input = {
    "path": "main.py",
    "limit": 100
}
id = "toolu_123"
```

这一句：

```
print(f"\033[33m> {block.name}\033[0m")
```

只是往终端打印工具名。

例如：

```
> read_file
```

其中：

```
\033[33m
```

表示黄色，

```
\033[0m
```

表示恢复默认颜色。

真正关键的是：

```
handler = TOOL_HANDLERS.get(block.name)
```

例如：

```
block.name = "read_file"
```

那么：

```
TOOL_HANDLERS.get("read_file")
```

得到：

```
run_read
```

因为前面定义了：

```
TOOL_HANDLERS = {
    "read_file": run_read
}
```

接下来：

```
output = handler(**block.input) if handler else f"Unknown: {block.name}"
```

这是整个 s02 最关键的一句。

假设：

```
handler = run_read
```

同时：

```
block.input = {
    "path": "main.py",
    "limit": 20
}
```

那么：

```
handler(**block.input)
```

就等价于：

```
run_read(
    path="main.py",
    limit=20
)
```

这里的：

```
**
```

叫“字典解包”。

也就是说：

```
{"path": "main.py", "limit": 20}
```

会展开成：

```
path="main.py", limit=20
```

如果模型传来了一个不存在的工具名：

```
block.name = "abc"
```

那么：

```
handler = None
```

于是返回：

```
Unknown: abc
```

而不是让程序崩掉。

然后：

```
print(str(output)[:200])
```

在终端打印工具执行结果的前 200 个字符。

主要是方便你调试，不影响 Agent 的逻辑。

接下来：

```
results.append({
    "type": "tool_result",
    "tool_use_id": block.id,
    "content": output
})
```

这是把工具结果包装成 Anthropic API 能识别的格式。

例如模型之前发出了：

```
tool_use
id = toolu_123
name = read_file
```

现在程序返回：

```
{
    "type": "tool_result",
    "tool_use_id": "toolu_123",
    "content": "main.py 的内容..."
}
```

`tool_use_id` 非常重要，它是在告诉模型：

> 这个结果对应你刚才发出的哪一次工具调用。

如果模型一口气调用了两个工具：

```
toolu_001 → read_file
toolu_002 → glob
```

就需要：

```
tool_result(toolu_001)
tool_result(toolu_002)
```

一一对应。

最后：

```
messages.append({
    "role": "user",
    "content": results
})
```

把工具结果加入对话历史。

为什么是：

```
"role": "user"
```

因为在 Anthropic 的消息协议里，`tool_result` 是作为下一条 user message 发回模型的。

于是现在 `messages` 可能变成：

```
user
"帮我看看 main.py"

assistant
"我要读取 main.py"
tool_use: read_file

user
tool_result:
"main.py 内容是..."
```

然后因为外面还有：

```
while True:
```

程序再次调用：

```
client.messages.create(...)
```

Claude 就能看到刚刚的工具结果，然后继续思考。

所以完整流程其实是：

```
用户：
帮我检查 main.py
        ↓
Claude：
我要先读取 main.py
tool_use("read_file")
        ↓
Python：
TOOL_HANDLERS["read_file"]
        ↓
run_read("main.py")
        ↓
拿到文件内容
        ↓
tool_result
        ↓
重新发送给 Claude
        ↓
Claude：
我发现第 10 行有问题，
我再修改它
tool_use("edit_file")
        ↓
run_edit(...)
        ↓
tool_result
        ↓
Claude：
修改完成
        ↓
没有 tool_use
        ↓
return
```

而注释中这两行：

```
# s01: output = run_bash(block.input["command"])
# s02: output = TOOL_HANDLERS[block.name](**block.input)
```

就是 s01 和 s02 最大区别。

s01 只能写死：

```
run_bash(...)
```

所以只有一个工具。

s02 改成：

```
TOOL_HANDLERS[block.name]
```

之后，模型调用哪个工具，就动态找到哪个函数：

```
bash       → run_bash
read_file  → run_read
write_file → run_write
edit_file  → run_edit
glob       → run_glob
```

所以 s02 的核心升级就是：从“固定调用一个 bash 函数”变成了“通用工具分发机制”。

---

```python
if __name__ == "__main__":
    print("s02: Tool Use - four tools added to s01")
    print("Enter a question, press Enter to send. Type q to quit.\n")

    history = []
    while True:
        try:
            # \001/\002 tell Readline the ANSI escapes have zero display width.
            query = input("\001\033[36m\002s02 >> \001\033[0m\002")
        except (EOFError, KeyboardInterrupt):
            break
        if query.strip().lower() in ("q", "exit", ""):
            break
        history.append({"role": "user", "content": query})
        agent_loop(history)
        for block in history[-1]["content"]:
            if getattr(block, "type", None) == "text":
                print(block.text)
        print()
```

这段不是一个函数，而是整个程序的“命令行入口”。它负责和用户交互：读取你的问题、调用 `agent_loop()`、最后打印模型回答。

先看第一句：

```
if __name__ == "__main__":
```

意思是：

> 只有当这个 `.py` 文件被直接运行时，下面的代码才执行。

例如：

```
python code.py
```

会执行。

但如果它被别的文件：

```
import code
```

导入，就不会执行下面这部分。

---

然后：

```
print("s02: Tool Use - four tools added to s01")
print("Enter a question, press Enter to send. Type q to quit.\n")
```

只是打印提示信息。

---

接着：

```
history = []
```

创建对话历史。

比如你连续问两句话：

```
你好
帮我看看 main.py
```

`history` 会不断保存：

```
[
    {"role": "user", "content": "你好"},
    ...
    {"role": "user", "content": "帮我看看 main.py"},
    ...
]
```

这样模型才能记住前面的上下文。

---

然后：

```
while True:
```

进入无限循环，也就是：

> 不断等用户输入问题。

---

这一句：

```
query = input("\001\033[36m\002s02 >> \001\033[0m\002")
```

就是在终端显示：

```
s02 >>
```

然后等待你输入。

其中：

```
\033[36m
```

表示把文字变成青色。

```
\033[0m
```

恢复默认颜色。

而：

```
\001
\002
```

是告诉 `readline`：

> 中间这些 ANSI 颜色控制字符不占实际屏幕宽度。

否则 readline 可能算错光标位置，导致退格、左右移动异常。

---

然后：

```
except (EOFError, KeyboardInterrupt):
    break
```

如果你按：

```
Ctrl+D
```

产生 `EOFError`，

或者：

```
Ctrl+C
```

产生 `KeyboardInterrupt`，

就退出循环。

---

接着：

```
if query.strip().lower() in ("q", "exit", ""):
    break
```

对你的输入做处理：

```
query.strip()
```

去掉前后空格。

```
.lower()
```

变成小写。

所以这些都会退出：

```
q
Q
exit
EXIT
空输入
```

---

然后：

```
history.append({
    "role": "user",
    "content": query
})
```

把你刚刚输入的问题加入历史记录。

例如：

```
s02 >> 帮我看看 main.py
```

就添加：

```
{
    "role": "user",
    "content": "帮我看看 main.py"
}
```

---

接下来最关键：

```
agent_loop(history)
```

把整个对话历史交给你前面讲的 Agent Loop。

里面会：

```
调用 Claude
↓
Claude 可能调用 read_file / bash / edit_file
↓
执行工具
↓
把结果再发给 Claude
↓
直到 Claude 不再调用工具
```

而 `agent_loop()` 会直接修改这个 `history` 列表。

---

之后：

```
for block in history[-1]["content"]:
```

`history[-1]` 表示：

> 对话历史中的最后一条消息。

因为 `agent_loop()` 最后通常已经把 Claude 的最终回答追加进去了。

然后：

```
if getattr(block, "type", None) == "text":
```

检查这个 block 是不是普通文本。

因为 Claude 的 content 可能有：

```
text
tool_use
```

这里只想打印最终文字，不想打印工具调用对象。

最后：

```
print(block.text)
```

把 Claude 的回答打印到终端。

所以整体流程就是：

```
启动程序
   ↓
显示 s02 >>
   ↓
用户输入问题
   ↓
加入 history
   ↓
agent_loop(history)
   ↓
Claude 调工具、执行、继续思考
   ↓
获得最终文本回答
   ↓
打印回答
   ↓
再次显示 s02 >>
```

本质上，这段代码就是整个 Agent 的“命令行聊天界面”。前面的 `agent_loop()` 是大脑，这一段负责接收用户输入和显示结果。