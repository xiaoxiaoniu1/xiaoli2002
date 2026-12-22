
> _"工具执行前先做权限判断"_ — 权限管线决定哪些操作需要审批。
>
>**Harness 层**: 权限 — 在工具执行前加一道门。

---
# 问题

s02 的 Agent 有 5 个工具。file tools 受 `safe_path` 保护，但 bash 不受限制。让它"清理一下项目"，可能执行 `rm -rf /`。

安全边界由代码负责，判断发生在工具执行之前。

---

# 解决方案
![Permission Overview|579](https://github.com/shareAI-lab/learn-claude-code/raw/main/s03_permission/images/permission-overview.svg)

s02 的循环完全保留。唯一的变动是在工具执行前插入 `check_permission()`。每个工具调用依次经过三道闸门：硬拒绝优先，软询问次之，都没命中就放行。

三道闸门对应三种决策：

|闸门|作用|命中后|
|---|---|---|
|1. 拒绝列表|永远禁止的操作（`rm -rf /`、`sudo`）|直接拒绝，不执行|
|2. 规则匹配|取决于上下文的操作（读/写工作区外、`rm` 文件）|交给闸门 3|
|3. 用户审批|闸门 2 命中后，暂停等用户确认|用户决定允许或拒绝|

三道都没命中 → 直接执行。大部分日常操作走这条路。

---

# 工作原理

![Permission Pipeline|700](https://github.com/shareAI-lab/learn-claude-code/raw/main/s03_permission/images/permission-pipeline.svg)

**闸门 1**：一张硬拒绝表，先查，命中就返回阻止信息。这张表使用简单字符串匹配来说明权限闸门的位置，不能视为完整的安全边界。

```python
DENY_LIST = [
    "rm -rf /", "sudo", "shutdown", "reboot",
    "mkfs", "dd if=", "> /dev/sda",
]

def check_deny_list(command: str) -> str | None:
    for pattern in DENY_LIST:
        if pattern in command:
            return f"Blocked: '{pattern}' is on the deny list"
    return None
```

**闸门 2**负责规则匹配，用来描述"什么时候需要问用户"。每条规则指定工具和检查条件。

```python
import re

DESTRUCTIVE_COMMAND_WORD = re.compile(
    r"(?i)(?:^|[;&|()\n])\s*(?:rm|del)(?=\s|$|[;&|()])"
)

def contains_destructive_command(command: str) -> bool:
    return bool(DESTRUCTIVE_COMMAND_WORD.search(command))

PERMISSION_RULES = [
    {
        "tools": ["read_file", "write_file", "edit_file"],
        "check": lambda args: not (WORKDIR / args.get("path", "")).resolve().is_relative_to(WORKDIR),
        "message": "Access outside workspace",
    },
    {
        "tools": ["bash"],
        "check": lambda args: contains_destructive_command(args.get("command", "")) or any(
            kw in args.get("command", "") for kw in ["rm ", "> /etc/", "chmod 777"]
        ),
        "message": "Potentially destructive command",
    },
]

def check_rules(tool_name: str, args: dict) -> str | None:
    for rule in PERMISSION_RULES:
        if tool_name in rule["tools"] and rule["check"](args):
            return rule["message"]
    return None
```

**闸门 3**：规则命中后，暂停等用户输入。

```python
def ask_user(tool_name: str, args: dict, reason: str) -> str:
    print(f"\n⚠  {reason}")
    print(f"   Tool: {tool_name}({args})")
    choice = input("   Allow? [y/N] ").strip().lower()
    return "allow" if choice in ("y", "yes") else "deny"
```

**三道闸门串在一起**，插在工具执行之前：

```python
def check_permission(block) -> bool:
    # 闸门 1: 硬拒绝
    if block.name == "bash":
        reason = check_deny_list(block.input.get("command", ""))
        if reason:
            print(f"\n⛔ {reason}")
            return False

    # 闸门 2 + 3: 规则匹配 → 用户审批
    reason = check_rules(block.name, block.input)
    if reason:
        decision = ask_user(block.name, block.input, reason)
        if decision == "deny":
            return False

    return True

# 在 agent_loop 中——s02 的循环只加了一行：
for block in tool_calls:
    if not check_permission(block):           # ← 新增
        results.append({... "content": "Permission denied."})
        continue
    output = TOOL_HANDLERS[block.name](**block.input)  # s02 原有
    results.append(...)
```

---

# 相对s02的变更

|组件|之前 (s02)|之后 (s03)|
|---|---|---|
|安全模型|无（信任模型）|三道闸门权限管线|
|新函数|—|check_deny_list, check_rules, ask_user, check_permission|
|循环|直接执行所有工具|执行前插入 check_permission()|

---
# 试一下

```shell
cd learn-claude-code
python s03_permission/code.py
```

试试这些 prompt：

1. `Create a file called test.txt in the current directory`（应该直接通过）
2. `Delete the file test.txt`（bash + rm 会触发闸门 2）
3. `What files are in the current directory?`（只读，全部通过）
4. `Try to write a file to /etc/something`（写工作区外，触发闸门 2）
5. 在 Windows 上，`del test.txt` 和 `DEL test.txt` 会触发闸门 2，而 `model`、`delimiter` 和 `echo del test.txt` 不会。

观察重点：哪些操作直接通过？哪些需要你确认？哪些被直接拒绝？

---

# 接下来

当前权限检查每次都在循环里硬编码 `check_permission()`。如果我想在每次工具执行前后加日志？如果想在某些操作后自动触发 git commit？这些扩展逻辑散落在 loop 里，循环很快就会膨胀。

s04 Hooks → 给循环加钩子，扩展逻辑挂在钩子上，循环保持干净。

---

# 源码

```python
#!/usr/bin/env python3
"""
s03_permission.py - Permission System

Three gates inserted before tool execution:

    Gate 1: Hard deny list (rm -rf /, sudo, ...)
    Gate 2: Rule matching (write outside workspace? destructive cmd?)
    Gate 3: User approval (pause and wait for confirmation)

    +----------+      +-------+      +--------------+      +---------------+
    |   User   | ---> |  LLM  | ---> | Permission   | ---> | Tool Dispatch |
    |  prompt  |      |       |      | 1. deny list |      | execute       |
    +----------+      +---+---+      | 2. rules     |      +-------+-------+
                          ^          | 3. approval  |              |
                          |          +------+-------+              |
                          |                 | deny                 |
                          |                 v                      v
                          |          +-------------------------------+
                          +----------+ tool_result: denied or output |
                                     +-------------------------------+

Only one line added to the agent loop:

    if not check_permission(block):
        continue

Builds on s02 (multi-tool). Usage:

    python s03_permission/code.py
    Needs: pip install anthropic python-dotenv + ANTHROPIC_API_KEY in .env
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

SYSTEM = f"You are a coding agent at {WORKDIR}. All destructive operations require user approval."


# -- From s02: tool implementations --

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


# -- From s02 (unchanged): tool definitions and dispatch --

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


# -- New in s03: three-gate permission pipeline --

# Gate 1: Hard deny list - always forbidden
DENY_LIST = ["rm -rf /", "sudo", "shutdown", "reboot", "mkfs", "dd if=", "> /dev/sda"]

def check_deny_list(command: str) -> str | None:
    for pattern in DENY_LIST:
        if pattern in command:
            return f"Blocked: '{pattern}' is on the deny list"
    return None


# Gate 2: Rule matching - context-dependent checks
DESTRUCTIVE_COMMAND_WORD = re.compile(
    r"(?i)(?:^|[;&|()\n])\s*(?:rm|del)(?=\s|$|[;&|()])"
)


def contains_destructive_command(command: str) -> bool:
    return bool(DESTRUCTIVE_COMMAND_WORD.search(command))


PERMISSION_RULES = [
    {"tools": ["read_file", "write_file", "edit_file"],
     "check": lambda args: not (WORKDIR / args.get("path", "")).resolve().is_relative_to(WORKDIR),
     "message": "Writing outside workspace"},
    {"tools": ["bash"],
     "check": lambda args: contains_destructive_command(args.get("command", "")) or
     any(kw in args.get("command", "") for kw in ["rm ", "> /etc/", "chmod 777"]),
     "message": "Potentially destructive command"},
]

def check_rules(tool_name: str, args: dict) -> str | None:
    for rule in PERMISSION_RULES:
        if tool_name in rule["tools"] and rule["check"](args):
            return rule["message"]
    return None


# Gate 3: User approval - wait for confirmation after rule match
def ask_user(tool_name: str, args: dict, reason: str) -> str:
    print(f"\n\033[33m[permission] {reason}\033[0m")
    print(f"   Tool: {tool_name}({args})")
    choice = input("   Allow? [y/N] ").strip().lower()
    return "allow" if choice in ("y", "yes") else "deny"


# Pipeline: all three gates chained
def check_permission(block) -> bool:
    if block.name == "bash":
        reason = check_deny_list(block.input.get("command", ""))
        if reason:
            print(f"\n\033[31m[blocked] {reason}\033[0m")
            return False
    reason = check_rules(block.name, block.input)
    if reason:
        decision = ask_user(block.name, block.input, reason)
        if decision == "deny":
            return False
    return True


# -- Agent loop: same as s02, with check_permission() inserted --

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
            print(f"\033[36m> {block.name}\033[0m")

            # s03 change: run through permission pipeline before executing
            if not check_permission(block):
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": "Permission denied."})
                continue

            handler = TOOL_HANDLERS.get(block.name)
            output = handler(**block.input) if handler else f"Unknown: {block.name}"
            print(str(output)[:200])
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})

        messages.append({"role": "user", "content": results})


if __name__ == "__main__":
    print("s03: Permission")
    print("Enter a question, press Enter to send. Type q to quit.\n")

    history = []
    while True:
        try:
            # \001/\002 tell Readline the ANSI escapes have zero display width.
            query = input("\001\033[36m\002s03 >> \001\033[0m\002")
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

## 三道闸门

### 闸门1
·
一张硬拒绝表，先查，命中就返回阻止信息。这张表使用简单字符串匹配来说明权限闸门的位置，不能视为完整的安全边界。

```python
DENY_LIST = [
    "rm -rf /", "sudo", "shutdown", "reboot",
    "mkfs", "dd if=", "> /dev/sda",
]

def check_deny_list(command: str) -> str | None:
    for pattern in DENY_LIST:
        if pattern in command:
            return f"Blocked: '{pattern}' is on the deny list"
    return None
```

---

### 闸门2

负责规则匹配，用来描述"什么时候需要问用户"。每条规则指定工具和检查条件。

```python
DESTRUCTIVE_COMMAND_WORD = re.compile(
    r"(?i)(?:^|[;&|()\n])\s*(?:rm|del)(?=\s|$|[;&|()])"
)


def contains_destructive_command(command: str) -> bool:
    return bool(DESTRUCTIVE_COMMAND_WORD.search(command))


PERMISSION_RULES = [
    {"tools": ["read_file", "write_file", "edit_file"],
     "check": lambda args: not (WORKDIR / args.get("path", "")).resolve().is_relative_to(WORKDIR),
     "message": "Writing outside workspace"},
    {"tools": ["bash"],
     "check": lambda args: contains_destructive_command(args.get("command", "")) or
     any(kw in args.get("command", "") for kw in ["rm ", "> /etc/", "chmod 777"]),
     "message": "Potentially destructive command"},
]

def check_rules(tool_name: str, args: dict) -> str | None:
    for rule in PERMISSION_RULES:
        if tool_name in rule["tools"] and rule["check"](args):
            return rule["message"]
    return None

```

这段代码的核心作用是：**在真正执行工具前做一层权限/安全检查**，主要拦截两类风险：

1. 访问工作目录 `WORKDIR` 之外的文件。
2. 执行 `rm`、`del` 等可能破坏文件的 shell 命令。

可以理解成一个简单的“安全规则引擎”。

#### 1. 先识别危险命令

```
DESTRUCTIVE_COMMAND_WORD = re.compile(
    r"(?i)(?:^|[;&|()\n])\s*(?:rm|del)(?=\s|$|[;&|()])"
)
```

这是一个正则表达式，用来寻找 `rm` 或 `del`。

拆开来看：

```
(?i)
```

忽略大小写，所以：

```
rm
RM
Rm
del
DEL
```

都能识别。

```
(?:^|[;&|()\n])
```

要求 `rm/del` 前面必须是：

- 字符串开头 `^`
- `;`
- `&`
- `|`
- `(`
- `)`
- 换行

目的是判断它确实像一个独立 shell 命令，而不是普通文本的一部分。

然后：

```
\s*
```

允许前面有空格。

核心：

```
(?:rm|del)
```

匹配：

```
rm
del
```

最后：

```
(?=\s|$|[;&|()])
```

要求 `rm/del` 后面是：

- 空格
- 命令结尾
- `; & | ( )`

例如：

```
rm test.txt
rm -rf folder
ls; rm test.txt
cat a.txt && rm a.txt
del test.txt
```

都会匹配。

但是：

```
rmdir
format
farmer
```

不会因为里面出现 `rm` 就误判。

---

接下来这个函数只是把正则包装起来：

```python
def contains_destructive_command(command: str) -> bool:
    return bool(DESTRUCTIVE_COMMAND_WORD.search(command))
```

例如：

```
contains_destructive_command("ls")
# False

contains_destructive_command("rm test.txt")
# True

contains_destructive_command("ls && rm test.txt")
# True
```

---

#### 2. 定义权限规则

```
PERMISSION_RULES = [
```

这里是一个列表，每个元素是一条规则。

第一条：

```
{
    "tools": ["read_file", "write_file", "edit_file"],

    "check": lambda args:
        not (WORKDIR / args.get("path", "")).resolve()
        .is_relative_to(WORKDIR),

    "message": "Writing outside workspace"
},
```

意思是：

> 当 AI 调用 `read_file`、`write_file` 或 `edit_file` 时，检查目标路径是不是跑到了 `WORKDIR` 外面。

例如假设：

```
WORKDIR = Path("/project")
```

AI 调用：

```
write_file({
    "path": "src/main.py"
})
```

那么：

```
WORKDIR / "src/main.py"
```

得到：

```
/project/src/main.py
```

然后：

```
.resolve()
```

把路径规范化。

例如：

```
/project/src/../test.py
```

会变成：

```
/project/test.py
```

然后：

```
.is_relative_to(WORKDIR)
```

判断最终路径是不是位于：

```
/project
```

里面。

所以：

```
/project/src/main.py
```

结果：

```
True
```

而：

```
/project/../etc/passwd
```

`resolve()` 后变成：

```
/etc/passwd
```

于是：

```
is_relative_to(WORKDIR)
```

为：

```
False
```

外面还有一个 `not`：

```
not ...is_relative_to(WORKDIR)
```

因此：

```
路径在 WORKDIR 内 → False → 不触发规则
路径在 WORKDIR 外 → True  → 触发规则
```

这实际上就是你之前问到的**路径沙箱**的一种实现方式。

注意，这里虽然提示写的是：

```
Writing outside workspace
```

但因为：

```
"tools": ["read_file", "write_file", "edit_file"]
```

所以实际上 **read_file 读取外部文件也会触发**。这个 message 写得不太准确，更合理的是：

```
Accessing files outside workspace
```

---

#### 3. 检查 Bash 危险命令

第二条：

```
{
    "tools": ["bash"],

    "check": lambda args:
        contains_destructive_command(args.get("command", ""))
        or
        any(
            kw in args.get("command", "")
            for kw in ["rm ", "> /etc/", "chmod 777"]
        ),

    "message": "Potentially destructive command"
},
```

这条规则只针对：

```
bash
```

工具。

假设 AI 想执行：

```
{
    "command": "rm -rf test"
}
```

首先执行：

```
contains_destructive_command("rm -rf test")
```

结果：

```
True
```

于是触发规则。

另外又额外检查三个字符串：

```
["rm ", "> /etc/", "chmod 777"]
```

也就是说只要 Bash 命令里面包含：

```
rm 
```

或者：

```
> /etc/
```

或者：

```
chmod 777
```

也认为危险。

比如：

```
echo hello > /etc/config
```

会被拦截。

```
chmod 777 /important
```

也会被拦截。

这里：

```
any(...)
```

意思是：

> 这三个危险关键词里面，只要有任何一个出现在 command 中，就返回 True。

---

#### 4. 最后的 `check_rules`

```python
def check_rules(tool_name: str, args: dict) -> str | None:

    for rule in PERMISSION_RULES:

        if tool_name in rule["tools"] and rule["check"](args):

            return rule["message"]

    return None
```

它负责把前面的所有规则真正跑一遍。

例如：

```python
check_rules(
    "bash",
    {"command": "rm test.txt"}
)
```

循环到 Bash 规则：

```python
tool_name in rule["tools"]
```

即：

```
"bash" in ["bash"]
```

为 True。

然后：

```
rule["check"](args)
```

检查：

```
rm test.txt
```

发现危险，也为 True。

于是返回：

```
"Potentially destructive command"
```

如果执行：

```
check_rules(
    "bash",
    {"command": "ls -la"}
)
```

没有命中任何规则，最终：

```
return None
```

---

所以整个流程可以概括成：

```
AI 准备调用工具
       ↓
check_rules(tool_name, args)
       ↓
逐条检查 PERMISSION_RULES
       ↓
是否命中危险规则？
    ↙           ↘
   是            否
   ↓             ↓
返回警告信息      None
```

之后外层程序通常会写成类似：

```
warning = check_rules(tool_name, args)

if warning:
    # 阻止执行 / 请求用户确认
else:
    # 正常执行工具
```

因此，这段代码本身**不是沙箱本体**，更准确地说它是一个**应用层的权限检查器（permission gate）**：在工具执行前检查路径和命令是否有风险。

### 闸门3

```python
# Gate 3: User approval - wait for confirmation after rule match
def ask_user(tool_name: str, args: dict, reason: str) -> str:
    print(f"\n\033[33m[permission] {reason}\033[0m")
    print(f"   Tool: {tool_name}({args})")
    choice = input("   Allow? [y/N] ").strip().lower()
    return "allow" if choice in ("y", "yes") else "deny"
```

这个 Gate 3 的作用是：**当 Gate 2 检测到风险后，不直接阻止，而是把决定权交给用户。**

代码：

```python
def ask_user(tool_name: str, args: dict, reason: str) -> str:
    print(f"\n\033[33m[permission] {reason}\033[0m")
    print(f"   Tool: {tool_name}({args})")
    choice = input("   Allow? [y/N] ").strip().lower()
    return "allow" if choice in ("y", "yes") else "deny"
```

可以分成三部分。

第一部分：显示为什么需要授权

```
print(f"\n\033[33m[permission] {reason}\033[0m")
```

这里的 `reason` 就是前面 `check_rules()` 返回的内容。

例如 Gate 2 检测到：

```
rm test.txt
```

返回：

```
"Potentially destructive command"
```

那么这里会显示：

```
[permission] Potentially destructive command
```

其中：

```
\033[33m
```

是把终端文字设成黄色，

```
\033[0m
```

是恢复默认颜色。

所以只是为了让警告更醒目。

第二部分：告诉用户到底要执行什么

```
print(f"   Tool: {tool_name}({args})")
```

比如：

```
tool_name = "bash"
args = {"command": "rm test.txt"}
```

会显示：

```
Tool: bash({'command': 'rm test.txt'})
```

这样用户不是只看到“有危险”，而是能看到：

> 哪个工具准备执行什么参数。

这一步很重要，因为用户要基于具体操作决定是否放行。

第三部分：让用户选择允许还是拒绝

```
choice = input("   Allow? [y/N] ").strip().lower()
```

程序会停在这里，等待用户输入。

例如：

```
Allow? [y/N]
```

这里的：

```
[y/N]
```

表示：

- `y`：允许
- `N`：拒绝
- 默认是 `N`

接下来：

```
.strip()
```

去掉前后空格。

例如：

```
"  YES  "
```

变成：

```
"YES"
```

再：

```
.lower()
```

变成：

```
"yes"
```

最后：

```
return "allow" if choice in ("y", "yes") else "deny"
```

只有用户明确输入：

```
y
yes
```

才返回：

```
"allow"
```

其他所有情况：

```
n
no
直接按 Enter
abc
```

都会返回：

```
"deny"
```

所以它采取的是比较安全的策略：

```
不明确允许 = 拒绝
```

整个 Gate 2 + Gate 3 连起来就是：

```
AI 想执行 bash("rm test.txt")
        ↓
Gate 2：check_rules()
        ↓
发现 rm
        ↓
返回 "Potentially destructive command"
        ↓
Gate 3：ask_user(...)
        ↓
显示风险 + 具体命令
        ↓
用户输入 y / yes ?
      ↙          ↘
    是            否
 "allow"        "deny"
      ↓            ↓
继续执行         不执行
```

因此三个 Gate 的职责可以理解为：

```
Gate 1：限制工具本身能做什么
Gate 2：自动识别危险操作
Gate 3：危险操作交给用户最终确认
```

尤其 Gate 2 和 Gate 3 的关系是：

> Gate 2 负责“发现风险”，Gate 3 负责“询问是否接受这个风险”。