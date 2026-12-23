
_"One loop & Bash is all you need"_ — 一个工具 + 一个循环 = 一个 Agent。

**Harness 层**: 循环 — 模型与真实世界的第一道连接。

# 问题

你提出了一个问题给大模型：“帮我读取下我的目录下有哪些文件，并且执行XXX.py”。

模型能输出一条 bash 命令，但输出完了就停了，它不会自己跑，也不会看到结果后继续推理。

你可以手动跑一遍，把输出粘贴回对话框，让它接着干。下一个命令出来，你再跑一遍、再贴回去。

每一个来回，你都在做中间层。而把它自动化，就是这一章要做的事。

# 解决方案

![Agent Loop](https://github.com/shareAI-lab/learn-claude-code/raw/main/s01_agent_loop/images/agent-loop.svg)

一个 `while True` 循环，模型调用工具就继续，不调用就停。循环直接检查响应里的内容块

|信号|含义|循环动作|
|---|---|---|
|包含 `tool_use` block|模型要求调用工具|执行 → 结果喂回去 → 继续|
|不包含 `tool_use` block|模型没有调用工具|退出循环|

# 工作原理

将这个过程翻译成代码。分步来看：

**第 1 步**：把用户的问题作为第一条消息。

```python
messages = [{"role": "user", "content": query}]
```

**第 2 步**：将消息和工具定义一起发给 LLM。

```python
response = client.messages.create(
    model=MODEL, system=SYSTEM, messages=messages,
    tools=TOOLS, max_tokens=8000,
)
```

**第 3 步**：追加模型回答，检查它是否调了工具。没调 → 结束。

```python
messages.append({"role": "assistant", "content": response.content})
tool_calls = [
    block for block in response.content if block.type == "tool_use"
]
if not tool_calls:
    return
```

只有实际存在的 `tool_use` block 才会进入执行阶段，因此不会追加空的工具结果消息。

**第 4 步**：执行模型要求的工具，收集结果。

```python
results = []
for block in tool_calls:
    output = run_bash(block.input["command"])
    results.append({
        "type": "tool_result",
        "tool_use_id": block.id,
        "content": output,
    })
```

**第 5 步**：把工具结果作为新消息追加，回到第 2 步。

```python
messages.append({"role": "user", "content": results})
```

组装为一个完整函数

```python
def agent_loop(messages):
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
            output = run_bash(block.input["command"])
            results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": output,
            })
        messages.append({"role": "user", "content": results})
```

三十多行，这就是最小可运行的 agent harness 内核。它为模型提供持续行动的最小运行框架：模型负责决策（要不要调工具、调哪个），harness 负责执行（调用工具，把结果作为新消息追加）。后面 16 个章节都在这个循环上叠加机制，循环本身始终不变。

# 代码实现

```python
import os
import subprocess

try:
    import readline
    # #143 UTF-8 backspace fix for macOS libedit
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

client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))
MODEL = os.environ["MODEL_ID"]

SYSTEM = f"You are a coding agent at {os.getcwd()}. Use bash to solve tasks. Act, don't explain."

# -- Tool definition: just bash --
TOOLS = [{
    "name": "bash",
    "description": "Run a shell command.",
    "input_schema": {
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    },
}]


# -- Tool execution --
def run_bash(command: str) -> str:
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    if any(d in command for d in dangerous):
        return "Error: Dangerous command blocked"
    try:
        r = subprocess.run(command, shell=True, cwd=os.getcwd(),
                           capture_output=True, text=True, errors="replace", timeout=120)
        out = (r.stdout + r.stderr).strip()
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"
    except (FileNotFoundError, OSError) as e:
        return f"Error: {e}"
```

## 环境和模型初始化

```python
import os
import subprocess
```

os主要负责和操作系统交互
subprocess负责让让 Python 真正在终端里执行 shell/bash 命令。
例如模型决定调用：

```
ls
```

Python 最终就是通过：

```
subprocess.run(...)
```

真的执行这个命令。

```python
try:
    import readline

    readline.parse_and_bind('set bind-tty-special-chars off')
    readline.parse_and_bind('set input-meta on')
    readline.parse_and_bind('set output-meta on')
    readline.parse_and_bind('set convert-meta off')
except ImportError:
    pass
```

这一块主要是在处理终端输入体验
尤其是 macOS 下中文、UTF-8、退格键之类的问题。

也就是说它和：

```
LLM
Tool Calling
Agent Loop
```

基本没关系。
## 告诉LLM有哪些工具

```python
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv(override=True)

if os.getenv("ANTHROPIC_BASE_URL"):
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)

client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))
MODEL = os.environ["MODEL_ID"]

SYSTEM = f"You are a coding agent at {os.getcwd()}. Use bash to solve tasks. Act, don't explain."

# -- Tool definition: just bash --
TOOLS = [{
    "name": "bash",
    "description": "Run a shell command.",
    "input_schema": {
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    },
}]
```

## 实现真正执行工具的函数run_bash()

```python
# -- Tool execution --
def run_bash(command: str) -> str:
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    if any(d in command for d in dangerous):
        return "Error: Dangerous command blocked"
    try:
        r = subprocess.run(command, shell=True, cwd=os.getcwd(),
                           capture_output=True, text=True, errors="replace", timeout=120)
        out = (r.stdout + r.stderr).strip()
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"
    except (FileNotFoundError, OSError) as e:
        return f"Error: {e}"
```

### 安全检查

```python
dangerous = [
    "rm -rf /",
    "sudo",
    "shutdown",
    "reboot",
    "> /dev/"
]
```

这里定义了一些危险命令，然后：
```python
if any(d in command for d in dangerous):#注意这个循环的写法
    return "Error: Dangerous command blocked"
```

此时会直接拒绝执行，这是一个安全机制

### 真正执行shell

核心就是：
```python
r = subprocess.run(
    command,
    shell=True,
    cwd=os.getcwd(),
    capture_output=True,
    text=True,
    errors="replace",
    timeout=120
)
```

command就是要实行的mingling
shell=TRUE意思是让shell解释这个字符串
cwd=os.getcwd()表示在当前项目目录运行命令
 capture_output=True：
 正常情况下ls会直接打印在终端，但是agent需要这个输出，然后重新交给LLM，所以这个表示不直接丢掉输出而是保存下来，之后可以用
 ```python
 r.stdout r.stderr
 ```
访问

text = True默认 subprocess 得到的是 bytes。
例如可能是b'hello\n'，设置text=True之后就是"hello\n"普通 Python 字符串。
errors="replace" 如果终端输出中有无法正常解码的字符，不要让程序崩溃，而是用替代字符处理，也是兼容性设计。
timeout=120意思是一个shell命令最多运行120s，如果模型运行python超过120s会直接终止。

### 获取bash输出

```python
out = (r.stdout + r.stderr).strip()#strip是删除空白字符
```

把标准输出 stdout + 错误输出 stderr和在一起

```python
return out[:50000] if out else "(no output)"
```

意思如果有输出最多返回前50000个字符，没有就返回no output

### 两个异常处理
```python
except subprocess.TimeoutExpired:
    return "Error: Timeout (120s)"
```

超过120s告诉LLM超时了

```python
except (FileNotFoundError, OSError) as e:
    return f"Error: {e}"
```

如果操作系统执行命令出问题，把错误返回LLM，这样agent指导LLM下一轮才能自动纠错



## agent_loop()负责调度LLM↔Tool

将这个过程翻译成代码。分步来看：

**第1步：将用户的问题作为第一条消息

```python
messages=[{"role":"user","content":"query"}]
```

**第2步：将消息和工具定义一起发给LLM

```python
response = client.mseeages.create(
	model = MODEL, system = SYSTEM , messages = messages,
	tools = TOOLS, max_tokens = 8000)
```

**第3步：追加模型回答，检查它是否调用了工具。没调➡️结束

```python
messages.append({"role":"assistant","content":response.content})
tool_calls = [
block for block in response.content if block.type == "tool_use"
]
if not tool_calls:
	return
```

只有实际存在的tool_use block才会进入执行阶段，因此不会追加空的工具结果消息。

**第4步：执行模型要求的工具，收集结果

```python
results = []
for block in tool_calls:
	output = run_bash(block.input["command"])
	results.append({
        "type": "tool_result",
        "tool_use_id": block.id,
        "content": output,
    })
```

**第5步：把工具结果作为新消息追加，回到第2步。

```python
messages.append({"role": "user", "content": results})
```

组装为一个完整函数：

```python
def agent_loop(messages):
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
            output = run_bash(block.input["command"])
            results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": output,
            })
        messages.append({"role": "user", "content": results})
```

三十多行，这就是最小可运行的 agent harness 内核。它为模型提供持续行动的最小运行框架：模型负责决策（要不要调工具、调哪个），harness 负责执行（调用工具，把结果作为新消息追加）。后面 16 个章节都在这个循环上叠加机制，循环本身始终不变。


