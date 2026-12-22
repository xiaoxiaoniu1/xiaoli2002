
system prompt 保存技能目录；`load_skill` 返回完整的 `SKILL.md`。

**Harness 层**：知识加载 — 让模型先知道有哪些技能，再按名称读取内容

# 问题

假设某个项目有一套 React 组件规范、一份 SQL 风格指南和一份 API 设计文档。我们希望 Agent 在开发过程中遵守这些规范，最直接的做法就是把它们全部放进 system prompt：

```
SYSTEM = (
    f"You are a coding agent. "
    + open("docs/react-style.md").read()
    + open("docs/sql-style.md").read()
    + open("docs/api-design.md").read()
)
```

这种做法能让 Agent 读到所有规范，但问题在于，三份文档被固定放进了 system prompt，无法根据当前任务只选择需要的那一份。每次调用 LLM 时，三份文档的全文都会一起发送给模型。当前任务只修改 React 组件时，实际需要的只有 React 组件规范；SQL 风格指南和 API 设计文档与任务无关，却仍然占用输入 token 和上下文窗口，留给代码、对话和工具结果的空间也会变少。

# 解决方案

![Skill Overview|700](https://github.com/shareAI-lab/learn-claude-code/raw/main/s07_skill_loading/images/skill-overview.svg)

启动时，`SkillLoader` 扫描 `skills/*/SKILL.md`，读取 YAML frontmatter 中的 `name` 和 `description`，并把这份目录加入 system prompt。模型需要完整说明时，调用 `load_skill(name)`；返回的 `SKILL.md` 作为 `tool_result` 追加到消息列表。

![[Pasted image 20261015153548.png]]

#  工作原理

每个技能是一个包含 `SKILL.md` 的目录：

```
skills/
  agent-builder/SKILL.md
  code-review/SKILL.md
  mcp-builder/SKILL.md
  pdf/SKILL.md
```

## 扫描技能

[](https://github.com/shareAI-lab/learn-claude-code/blob/main/s07_skill_loading/README.zh.md#%E6%89%AB%E6%8F%8F%E6%8A%80%E8%83%BD)

```python
class SkillLoader:
    def scan(self):
        self.skills.clear()
        skills_root = self.skills_dir.resolve()
        for manifest in sorted(self.skills_dir.glob("*/SKILL.md")):
            if (not manifest.is_file()
                    or not manifest.resolve().is_relative_to(skills_root)):
                continue
            content = manifest.read_text(encoding="utf-8")
            metadata, body = self.parse_frontmatter(content)
            raw_name = metadata.get("name")
            name = raw_name.strip() if isinstance(raw_name, str) else ""
            name = name or manifest.parent.name
            raw_description = metadata.get("description")
            description = (raw_description.strip()
                           if isinstance(raw_description, str) else "")
            description = description or body.split("\n", 1)[0]
            description = " ".join(str(description).lstrip("# ").split())
            self.skills[name] = {
                "name": name,
                "description": description,
                "content": content,
            }
```

`catalog()` 只输出名称和描述：

```
- code-review: Perform thorough code reviews...
- pdf: Process PDF files...
```

## 组装 system prompt

```python
ENVIRONMENT_PROMPT = (
    "Windows: the bash tool runs through cmd.exe; use cmd.exe syntax, not Unix "
    "Bash or PowerShell syntax, and prefer dedicated file tools for file operations"
    if os.name == "nt"
    else "Unix-like: the bash tool runs the system shell"
)

def build_system_prompt() -> str:
    return (
        f"You are a coding agent at {WORKDIR}. Environment: {ENVIRONMENT_PROMPT}. "
        "Use tools to solve tasks. "
        "Act, don't explain.\n\n"
        f"Skills available:\n{SKILL_LOADER.catalog()}\n\n"
        "Use load_skill to read the full instructions when a skill applies."
    )
```

固定的 Agent 指令和扫描得到的技能目录在这里组成实际传给模型的 system prompt。

##  加载完整内容

```python
def load(self, name: str) -> str:
    skill = self.skills.get(name)
    if skill:
        return skill["content"]
    available = ", ".join(self.skills) or "none"
    return f"Error: Unknown skill '{name}'. Available: {available}"
```

`name` 用于查询启动时建立的注册表，不会被当作文件路径。工具返回后，原有 Agent Loop 会把内容作为新的 `tool_result` 消息追加。

# 源码

```python
#!/usr/bin/env python3
"""
s07_skill_loading.py - Skill Loading

The system prompt contains a catalog of skill names and descriptions.
The model loads the full SKILL.md only when it calls load_skill.

    skills/                    Startup
    +------------------+       +------------------+
    | code-review/     | ----> | SkillLoader      |
    |   SKILL.md       |       | name + summary   |
    | pdf/             |       +--------+---------+
    |   SKILL.md       |                |
    +------------------+                v
                                 system prompt catalog

    LLM -- load_skill(name) --> full SKILL.md
     ^                              |
     +--------- tool_result --------+
"""

import os
import re
import subprocess
from pathlib import Path

import yaml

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
SKILLS_DIR = WORKDIR / "skills"
client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))
MODEL = os.environ["MODEL_ID"]
ENVIRONMENT_PROMPT = (
    "Windows: the bash tool runs through cmd.exe; use cmd.exe syntax, not Unix "
    "Bash or PowerShell syntax, and prefer dedicated file tools for file operations"
    if os.name == "nt"
    else "Unix-like: the bash tool runs the system shell"
)


# -- Skill catalog --

class SkillLoader:
    def __init__(self, skills_dir: Path):
        self.skills_dir = skills_dir
        self.skills: dict[str, dict[str, str]] = {}
        self.scan()

    @staticmethod
    def parse_frontmatter(text: str) -> tuple[dict, str]:
        lines = text.splitlines(keepends=True)
        if not lines or lines[0].rstrip("\r\n") != "---":
            return {}, text

        closing_index = next(
            (index for index, line in enumerate(lines[1:], start=1)
             if line.rstrip("\r\n") == "---"),
            None,
        )
        if closing_index is None:
            return {}, text

        frontmatter = "".join(lines[1:closing_index])
        body = "".join(lines[closing_index + 1:]).strip()
        try:
            metadata = yaml.safe_load(frontmatter) or {}
        except yaml.YAMLError:
            metadata = {}
        if not isinstance(metadata, dict):
            metadata = {}
        return metadata, body

    def scan(self):
        self.skills.clear()
        if not self.skills_dir.exists():
            return

        skills_root = self.skills_dir.resolve()
        for manifest in sorted(self.skills_dir.glob("*/SKILL.md")):
            if (not manifest.is_file()
                    or not manifest.resolve().is_relative_to(skills_root)):
                continue
            content = manifest.read_text(encoding="utf-8")
            metadata, body = self.parse_frontmatter(content)
            raw_name = metadata.get("name")
            name = raw_name.strip() if isinstance(raw_name, str) else ""
            name = name or manifest.parent.name
            raw_description = metadata.get("description")
            description = (raw_description.strip()
                           if isinstance(raw_description, str) else "")
            description = description or body.split("\n", 1)[0]
            description = " ".join(str(description).lstrip("# ").split())
            self.skills[name] = {
                "name": name,
                "description": description,
                "content": content,
            }

    def catalog(self) -> str:
        if not self.skills:
            return "(no skills found)"
        return "\n".join(
            f"- {skill['name']}: {skill['description']}"
            for skill in self.skills.values()
        )

    def load(self, name: str) -> str:
        skill = self.skills.get(name)
        if skill:
            return skill["content"]
        available = ", ".join(self.skills) or "none"
        return f"Error: Unknown skill '{name}'. Available: {available}"


SKILL_LOADER = SkillLoader(SKILLS_DIR)


def build_system_prompt() -> str:
    return (
        f"You are a coding agent at {WORKDIR}. Environment: {ENVIRONMENT_PROMPT}. "
        "Use tools to solve tasks. "
        "Act, don't explain.\n\n"
        f"Skills available:\n{SKILL_LOADER.catalog()}\n\n"
        "Use load_skill to read the full instructions when a skill applies."
    )


SYSTEM = build_system_prompt()


# -- Tools --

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
    {"name": "load_skill", "description": "Load the full SKILL.md content by skill name.",
     "input_schema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
]

TOOL_HANDLERS = {
    "bash": run_bash,
    "read_file": run_read,
    "write_file": run_write,
    "edit_file": run_edit,
    "glob": run_glob,
    "load_skill": SKILL_LOADER.load,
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


def execute_tool(block) -> str:
    blocked = trigger_hooks("PreToolUse", block)
    if blocked:
        return str(blocked)

    handler = TOOL_HANDLERS.get(block.name)
    try:
        output = handler(**block.input) if handler else f"Unknown: {block.name}"
    except Exception as e:
        output = f"Error: {e}"

    trigger_hooks("PostToolUse", block, output)
    return str(output)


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
            output = execute_tool(block)
            results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": output,
            })
        messages.append({"role": "user", "content": results})


if __name__ == "__main__":
    print("s07: Skill Loading - catalog first, full content on demand")
    print("Enter a question, press Enter to send. Type q to quit.\n")

    history = []
    while True:
        try:
            # \001/\002 tell Readline the ANSI escapes have zero display width.
            query = input("\001\033[36m\002s07 >> \001\033[0m\002")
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

s07 的核心是给 Agent 增加 Skill 机制（技能系统），让 Agent 能够根据任务需要，动态获取专业的操作流程和知识，而不必在启动时把所有指令塞进 System Prompt。

与之前的章节相比：

- s02 Tool Use：解决 Agent 能执行什么操作。
- s04 Hooks：解决工具执行前后如何控制和检查。
- s05 Todo：解决 Agent 如何管理任务计划。
- s06 Subagent：解决如何将任务交给其他 Agent。
- s07 Skills：解决 Agent 如何按需获取执行任务所需的专业指导。

这里有一个必须区分的概念：

Tool 是执行能力，Skill 是指导 Agent 如何使用这些能力的说明。

例如，`read_file` 是工具，而 `code-review` 可以是一个 Skill，告诉 Agent 应该按照什么标准、什么顺序进行代码审查。

## 一、整体架构

![[Pasted image 20261015170018.png]]

这里的“按需加载”不是每次临时从硬盘读取文件，而是：

1. Python 启动时扫描所有 `SKILL.md`，把完整内容缓存在 `SkillLoader` 对象中。
2. 只将 Skill 的名称和描述放进 System Prompt。
3. LLM 判断某个 Skill 适用时，调用 `load_skill`。
4. Python 从内存中取出完整内容，通过 `tool_result` 返回给 LLM。

这种设计通常称为 Progressive Disclosure（渐进式披露），是一种上下文管理方案。

## 二、s07 新增的核心：SkillLoader 类

这一部分是 s07 最重要的代码。

### 1. `__init__()`：初始化技能管理器

```python
class SkillLoader:    
	def __init__(self, skills_dir: Path):        
		self.skills_dir = skills_dir        
		self.skills: dict[str, dict[str, str]] = {}        
		self.scan()
```

逐行理解：

- `skills_dir: Path`：接收存放技能文件的目录。
- `self.skills_dir = skills_dir`：保存目录位置。
- `self.skills = {}`：建立一个字典，用于保存所有技能。
- `self.scan()`：初始化时立即扫描技能目录。

主程序中：

```python
WORKDIR = Path.cwd()
SKILLS_DIR = WORKDIR / "skills"

SKILL_LOADER = SkillLoader(SKILLS_DIR)
```

`Path.cwd()` 获取 Python 当前工作目录，因此 Skill 文件预期存放在：

```python
项目根目录/
├── s07_skill_loading.py
└── skills/
    ├── code-review/
    │   └── SKILL.md
    └── pdf/
        └── SKILL.md
```

这只是源码注释中展示的目录示例，上传的文件并没有包含实际的 `SKILL.md`。

### 2. `parse_frontmatter()`：解析 SKILL.md

```python
@staticmethoddef 
parse_frontmatter(text: str) -> tuple[dict, str]:
```

它负责将一个 Skill 文件分为两部分：

- Metadata（元数据）：技能名称、用途描述。
- Body（正文）：技能的详细执行指导。

例如，假设有一个这样的 `SKILL.md`：

```m
---
name: code-review
description: Review code for quality and security
---

# Code Review

When reviewing code:
1. Identify relevant source files.
2. Check logic and error handling.
3. Identify potential security issues.
4. Report findings with file locations.
```

调用：

```
metadata, body = SkillLoader.parse_frontmatter(text)
```

会得到：

```
metadata = {    
"name": "code-review",    
"description": "Review code for quality and security"
}
```

而 `body` 就是从 `# Code Review` 开始的正文。

重点解释三段语法。

**第一段：寻找 YAML 分隔符**

```
lines = text.splitlines(keepends=True)
```

将文件按行拆开，`keepends=True` 表示保留换行符。

```
if not lines or lines[0].rstrip("\r\n") != "---":    
	return {}, text
```

检查文件是否以 `---` 开头，没有就把整个文件作为正文。

**第二段：寻找 YAML 结束位置**

```
closing_index = next(    
	(index for index, line in enumerate(lines[1:], start=1)     
		if line.rstrip("\r\n") == "---"),    
		None,
)
```

这里有两个关键语法：

- `enumerate(..., start=1)`：从索引 1 开始遍历。
    
- `next(..., None)`：取第一个满足条件的结果；没有找到则返回 `None`。
    

因此它找到的是第二个 `---` 的位置。

**第三段：解析 YAML**

```
metadata = yaml.safe_load(frontmatter) or {}
```

`yaml.safe_load()` 把 YAML 文本解析为 Python 对象。代码还会检查是否为字典；如果格式无效，则使用空字典。

最终：

```
return metadata, body
```

这样就获得了 Skill 的元数据和正文。

### 3. `scan()`：扫描并注册全部 Skill

```
def scan(self):    
	self.skills.clear()    
	if not self.skills_dir.exists():        
		return
```

先清空旧的 Skill 字典，然后检查目录是否存在。

核心代码：

```
for manifest in sorted(self.skills_dir.glob("*/SKILL.md")):
```

这里：

- `glob("*/SKILL.md")`：寻找一级子目录中的所有 `SKILL.md`。
- `sorted()`：让遍历顺序保持稳定。
- 后续的 `resolve().is_relative_to()`：检查文件实际路径是否仍在技能根目录内。

找到文件后：

```python
content = manifest.read_text(encoding="utf-8")
metadata, body = self.parse_frontmatter(content)
```

读取全文并解析元数据。

最后注册：

```python
self.skills[name] = {    
"name": name,    
"description": description,    
"content": content,}
```

最终，内存里的 `self.skills` 结构大致是：

```python
{
    "code-review": {
        "name": "code-review",
        "description": "Review code for quality and security",
        "content": "完整的 SKILL.md 文本"
    },
    "pdf": {
        "name": "pdf",
        "description": "PDF processing instructions",
        "content": "完整的 SKILL.md 文本"
    }
}
```

注意：这里已经读取了完整的 Skill 文件，只是还没有将它们全部发送给 LLM。

### 4. `catalog()`：生成技能目录

```python
def catalog(self) -> str:
    if not self.skills:
        return "(no skills found)"
    return "\n".join(
        f"- {skill['name']}: {skill['description']}"
        for skill in self.skills.values()
    )
```

这个函数只提取技能名称和描述，最终返回：

```
- code-review: Review code for quality and security
- pdf: PDF processing instructions
```

它不会返回技能正文。

这就是节省上下文 Token 的关键：只让 LLM 知道有哪些 Skill，而不是提前知道每个 Skill 的所有内容。

### 5. `load()`：按名称获取完整 Skill

```python
def load(self, name: str) -> str:
    skill = self.skills.get(name)
    if skill:
        return skill["content"]

    available = ", ".join(self.skills) or "none"
    return f"Error: Unknown skill '{name}'. Available: {available}"
```

例如：

```python
SKILL_LOADER.load("code-review")
```

会返回完整的 `code-review/SKILL.md` 文本。

如果传入不存在的名称，就返回错误信息以及当前可用的技能列表。

需要注意：`load()` 不会重新读取硬盘，它读取的是此前 `scan()` 保存到内存中的内容。

## 三、Skill 如何进入 Agent 的 System Prompt？

```python
def build_system_prompt() -> str:
    return (
        f"You are a coding agent at {WORKDIR}. Environment: {ENVIRONMENT_PROMPT}. "
        "Use tools to solve tasks. "
        "Act, don't explain.\n\n"
        f"Skills available:\n{SKILL_LOADER.catalog()}\n\n"
        "Use load_skill to read the full instructions when a skill applies."
    )

SYSTEM = build_system_prompt()
```

这段代码做了两件事。

第一，调用 `SKILL_LOADER.catalog()`，把所有 Skill 的名称、描述加入系统提示词。

第二，通过下面这句话指导模型

```
Use load_skill to read the full instructions when a skill applies.
```

意思是：当某项技能适用时，调用 `load_skill` 获取完整说明。

这里要明确一点：

模型是否调用 Skill，是 LLM 根据任务和提示词作出的判断，不是 Python 程序自动进行的关键词匹配。

另外，`SYSTEM` 只在初始化时构建一次。如果程序运行过程中修改或增加了 `SKILL.md`，这份实现不会自动更新技能目录。

## 四、新增的工具：`load_skill`

首先看工具声明：

```python
{
    "name": "load_skill",
    "description": "Load the full SKILL.md content by skill name.",
    "input_schema": {
        "type": "object",
        "properties": {
            "name": {"type": "string"}
        },
        "required": ["name"]
    }
}
```

这段和 s02 中定义工具的方法一样。

它告诉 LLM：

这个工具叫 `load_skill`，需要传入一个字符串参数 `name`。

然后看工具映射：

```python
TOOL_HANDLERS = {
    "bash": run_bash,
    "read_file": run_read,
    "write_file": run_write,
    "edit_file": run_edit,
    "glob": run_glob,
    "load_skill": SKILL_LOADER.load,
}
```

重点是最后一行：

```python
"load_skill": SKILL_LOADER.load
```

这表示当 LLM 调用 `load_skill` 时，Python 实际执行的是 `SkillLoader` 对象的 `load()` 方法。

这里没有新建一个 Agent，也没有执行 Skill 中的代码。

`load_skill` 只是一个普通 Tool，其返回值恰好是一份指导 LLM 行为的 Markdown 文档。

## 五、结合 `agent_loop()` 理解完整执行过程

假设用户提出：

> 帮我检查这个项目有没有安全问题。

并且系统中已经注册了 `code-review` Skill。

执行过程如下：

![[Pasted image 20261015171921.png]]

![[Pasted image 20261015171936.png]]

![[Pasted image 20261015172007.png]]

这里需要理解：整个过程仍然在同一个 `agent_loop()` 中完成。

s07 没有修改最基础的 Agent Loop 架构，只是增加了一个可以在循环中调用的新工具。

原有的 Hooks、权限检查以及工具结果回传机制仍然保留。

## 六、为什么要采用 Skill，而不是全部放进 System Prompt？

假设一个 Agent 有 30 个 Skill，每个 Skill 的完整说明平均占用 3,000 Token。

两种方案的差异：

![[Pasted image 20261015172215.png]]

如果全部放入 System Prompt，仅 Skill 内容就需要约 90,000 Token。

而按需加载时，如果一项任务只需要两个 Skill，就只需要加载这两个 Skill 的完整说明，再加上较短的目录。

但是这里存在两个重要限制：

第一，`load_skill` 返回的完整内容会写入 `messages`，因此它只解决初次加载问题，并没有实现自动卸载或上下文压缩。

第二，目录本身也占用 Token，而且 Skill 加载需要额外的模型交互，不是没有成本。

## 七、Skill、Tool、Subagent 到底有什么区别？

![[Pasted image 20261015172251.png]]

举一个例子。

用户要求：

> 检查项目代码、修复漏洞并生成一份 PDF 报告。

在同时支持这些机制的 Agent 中，可以这样分工：

- Subagent：把代码检查、修复验证分配给不同的执行单元。
- Skill：提供代码审查规范、漏洞检查步骤、PDF 报告制作规范。
- Tool：实际读取文件、修改代码、运行测试、生成文件。

但是注意，这只是三种机制能够组合使用的架构示例。

你上传的 s07 源码没有包含 s06 的 Subagent 调用机制，也没有 `todo_write`。因此不能认为这份 s07 代码已经整合了前面所有章节的功能

## 八、这份实现还有哪些需要注意的地方？

这份源码主要用于展示 Skill 的基本机制，尚不是完整的生产级 Skill 系统。

1. Skill 不会自动重新加载

`SKILL_LOADER = SkillLoader(SKILLS_DIR)` 只执行一次初始化扫描，之后没有文件变更监听或重新扫描机制。

2. Skill 不等于强制执行规则

LLM 可以根据描述选择调用，也可能不调用；读取 Skill 后也不保证严格遵循每一步。需要严格执行的约束，应在代码或权限系统中实现。

3. 缺少上下文生命周期管理

Skill 内容进入 `history` 后，会随历史消息继续发送给模型，没有自动过期、去重、压缩机制。

4. Skill 文件本身不提供新工具

即使一个 Skill 写了“生成 PDF”，模型也必须使用当前系统真实提供的工具来完成。Skill 只能指导行为，不能凭空增加执行能力。

5. 安全隔离仍然有限

虽然读取文件时有路径检查和部分权限 Hook，但 `bash` 仍通过 `shell=True` 执行；现有规则不能视为完整的文件系统沙箱。Skill 内容也应当视为可能包含不可信指令的数据。

# s07补充笔记

**三者都采用 s07 的“目录先行、正文按需加载”，但在技能来源、调用入口、执行控制和上下文生命周期上，工程化程度不同。**

以下依据 **2026 年 10 月 15 日可查的官方文档与开源主分支**整理；主分支实现不一定与某个已安装版本完全一致。Claude Code 部分以官方公开行为为准，不把推测当作内部源码事实。


## 一、先明确：s07 已经实现了什么

你的 s07 主线是：

```
启动：扫描 SKILL.md → 缓存全文 → 名称和描述进入 SYSTEM
调用：模型选择 → load_skill(name) → 全文进入 tool_result
执行：当前 Agent 按指导调用已有工具
```

它已经完成了 Skill 的基本闭环，但没有独立处理显式调用、资源路径、重复加载和压缩后的恢复。

业界通常进一步区分三层：

![[Pasted image 20261018173405.png]]

**因此，生产级 Skill 不只是“一段很长的 Prompt”，而是一个带入口说明的资源包。**脚本可以由已有 shell 工具执行，不必先把脚本源码全部交给模型。

## 二、Codex：多来源技能目录＋显式注入＋按需读取

### 1. 技能发现：不是只扫描一个 `skills/`

Codex 当前支持仓库级、用户级、管理员级和内置技能。常见位置是：

```
项目：.agents/skills/
用户：~/.agents/skills/
```

在仓库中，会从当前目录向上查找，直到仓库根目录。因此，在某个子模块启动 Codex，也能发现上层共享技能。官方文档还说明支持自动检测技能文件变化。[OpenAI Developers](https://developers.openai.com/codex/skills)

与 s07 相比，这解决的是：**团队共享、个人配置和模块级工作流如何同时存在。**

### 2. 调用：区分“模型选择”和“用户已经选好”

**隐式调用**：模型根据任务与 `description` 判断相关性。

**显式调用**：用户通过 `/skills` 选择，或在输入中使用 $skill-name。这不是单纯向模型建议“你最好去读一下”。[OpenAI Developers](https://developers.openai.com/codex/skills)

当前开源实现中，显式选择有宿主程序直接处理的路径：

```
用户选择技能
    ↓
collect_explicit_skill_mentions()
    ↓
read_main_prompt()
    ↓
构造 SkillInstructions
    ↓
随本轮输入交给模型
```

也就是说，**用户已经明确选择时，可以由 harness 直接加载正文，不必等模型先发出一次 `load_skill` 工具调用。**[raw.githubusercontent.com](https://raw.githubusercontent.com/openai/codex/main/codex-rs/ext/skills/src/extension.rs)

这里还有一个比 s07 更精细的设计：当前这条实现路径把技能目录组织成 `developer` 角色的上下文片段，把选中技能正文组织成 `user` 角色的片段。不能统一描述为“把所有技能内容追加到 System Prompt”。[GitHub](https://raw.githubusercontent.com/openai/codex/main/codex-rs/ext/skills/src/fragments.rs)

### 3. 当前实现已经不只是“用 shell 读取 Markdown”

Codex 的 `SkillsExtension` 区分不同技能来源，包括宿主、执行环境和云端，并通过相应的读取接口取得内容。源码还提供了**按环境条件启用**的技能列举、读取工具，并不是所有运行形态都只有同一条加载路径。[GitHub](https://raw.githubusercontent.com/openai/codex/main/codex-rs/ext/skills/src/extension.rs)

可以概括为：

```
不同来源的技能
    ↓
统一目录与选择逻辑
    ↓
根据来源读取正文或资源
    ↓
注入当前任务上下文
```

**所以，“Codex 没有 Skill 运行时，只会执行 cat”已经是不充分的概括。**

### 4. 技能说明与宿主配置分开

除了 `SKILL.md`，Codex 还支持：

```
my-skill/
├── SKILL.md
├── scripts/
├── references/
└── agents/
    └── openai.yaml
```

`agents/openai.yaml` 面向 harness，可以配置界面信息、调用策略和 MCP 工具依赖。例如：

```
policy:
  allow_implicit_invocation: false
```

表示不让模型自动选择，但保留显式 $skill 调用。**这里的 `agents/openai.yaml` 不是“定义一个 Subagent”，而是宿主识别的技能配置。**[GitHub](https://raw.githubusercontent.com/openai/codex/main/codex-rs/skills/src/assets/samples/skill-creator/references/openai_yaml.md)

此外，Codex 连目录本身也有上下文预算：当前文档给出的默认值是模型上下文窗口的 2%；技能过多时会缩短描述，必要时省略部分条目并提示。**按需加载不代表目录无限大也没有成本。**[OpenAI Developers](https://developers.openai.com/codex/skills)

**对照 s07：Codex 重点增加了多来源发现、显式注入、宿主配置和目录预算管理。**

## 三、Pi：复用普通文件工具，保持 Skill 层简单

### 1. 自动加载路径：直接使用 `read`

Pi 的核心加载路径非常接近 s07，但通常不需要专门的 `load_skill` 工具。

源码中的 `formatSkillsForPrompt()` 把技能的名称、描述和文件路径提供给模型，并指导模型在任务匹配时使用 `read` 读取对应文件；也支持根据可用工具改为使用 `bash`。[GitHub](https://raw.githubusercontent.com/earendil-works/pi/main/packages/coding-agent/src/core/skills.ts)

```
s07：
目录 → load_skill("review") → 缓存中的正文

Pi：
目录＋文件路径 → read(".../review/SKILL.md") → 文件正文
```

这说明：**实现 Skill 的关键不是工具必须叫 `load_skill`，而是模型能发现技能，并在需要时获得其指导。**

### 2. 内存中主要保留“索引”，而不是正文缓存

Pi 的 `Skill` 数据结构包含：

```
name
description
filePath
baseDir
sourceInfo
disableModelInvocation
```

没有 s07 那样的 `content` 字段。需要注意，扫描过程中仍会读取文件来解析元数据；准确说法是：**扫描后保留元数据和位置，正文在使用时再获取，而不是启动阶段完全不读文件。**[GitHub](https://raw.githubusercontent.com/earendil-works/pi/main/packages/coding-agent/src/core/skills.ts)

`baseDir` 很重要。例如技能正文写：

```
运行 scripts/check.py
```

Pi 会明确告诉模型：相对路径应以技能目录为基准，而不是默认以项目当前目录为基准。你的 s07 没有专门把这个信息包装进加载结果。

### 3. 显式调用：宿主展开命令

用户可以输入：

```
/skill:code-review 检查 src/auth
```

Pi 的 `_expandSkillCommand()` 会查找技能、读取文件、去掉 YAML frontmatter，再将正文与技能位置包装到输入中，并把后面的参数附加进去。[GitHub](https://raw.githubusercontent.com/earendil-works/pi/main/packages/coding-agent/src/core/agent-session.ts)

因此，两条路径不同：

```
自动：模型决定 → 调用读文件工具
手动：Pi 解析命令 → 直接展开为带技能正文的输入
```

Pi 还支持 `disable-model-invocation: true`，将技能从自动选择目录中隐藏；修改技能后可以用 `/reload` 刷新。除 Pi 自身目录外，当前还兼容用户级和项目级 `.agents/skills/`。[GitHub](https://raw.githubusercontent.com/earendil-works/pi/main/packages/coding-agent/docs/skills.md)

### 4. 复杂执行能力交给 Extension

Pi 的架构把两件事分开：

**Skill 提供工作方法；Extension 提供可执行集成和生命周期控制。**

需要增加模型可调用的操作时，Extension 可以使用 `pi.registerTool()`；需要控制工具调用或修改上下文时，可以使用对应事件接口。不要把“安装一个 Skill”与“注册了一套新工具”混为一谈。[GitHub](https://raw.githubusercontent.com/earendil-works/pi/main/packages/coding-agent/docs/extensions.md)

**对照 s07：Pi 展示的是更轻的实现路线——保留技能索引，复用文件读取工具，把复杂行为留给扩展系统。**

## 四、Claude Code：技能入口与执行配置结合得更紧

### 1. 发现与调用：专门的 `Skill` 入口

Claude Code 会发现用户级、项目级等位置的技能元数据，相关时再加载正文。用户也可以通过 `/skill-name` 直接调用；模型侧有专门的 `Skill` 工具入口。[Claude Platform](https://platform.claude.com/docs/en/agent-sdk/skills)

这里与 s07 类似的地方是“加载技能也是一次可调度操作”；不同点是，Claude Code 不只返回 Markdown，还识别技能的执行配置。

### 2. 调用控制与动态内容

两个字段需要区分：

![[Pasted image 20261018173747.png]]

技能还支持 $ARGUMENTS 参数替换，以及本地技能中的动态命令注入：harness 可以先执行指定命令，再把结果替换到正文中。**这一步是宿主预处理，不是模型读完说明后才决定执行。**

因此，“Skill 加载就是原样读取文本”在这里也不完整。

### . 与 s06 的衔接：Skill 与 Subagent 可以组合

Claude Code 提供两种不同组合方式。

**第一种：从 Skill 出发，指定独立执行上下文。**

例如技能 frontmatter：

```
---
name: security-review
description: Review authentication code for security issues
context: fork
agent: Explore
---
```

此时技能正文成为子 Agent 的任务指导，在独立上下文中执行，再把结果返回主对话。这种 Skill 启动的子 Agent 不自动看到主对话历史。

**第二种：从 Subagent 出发，预加载它需要的技能。**

例如子 Agent 配置中：

```
skills:
  - api-conventions
  - security-review-rules
```

这些技能的全文会在子 Agent 启动时注入，而不是等它自行发现。这个字段控制的是**预加载哪些技能**，不是它只能访问哪些技能。[Claude](https://code.claude.com/docs/en/sub-agents)

两者分别是：

```
Skill → 选择执行它的 Subagent

Subagent → 预装需要使用的 Skills
```

这也修正了一个容易过度简化的说法：

**Skill 本身不是 Agent，但 harness 可以把 Skill 作为启动 Agent 工作流的入口。**

### 4. 权限与上下文生命周期

`allowed-tools` 表示技能调用当轮的工具预授权，**不是“只有这些工具能用”的白名单**；没有列出的工具仍受常规权限规则管理。[Claude](https://code.claude.com/docs/en/skills)

正文加载后会跨轮保留。重复调用时，若渲染后的内容相同，会避免重复插入全文；若参数或动态输出变了，则可能重新插入。压缩时也有按预算重新附加已调用技能的处理，但不保证所有技能全文永久保留。[Claude](https://code.claude.com/docs/en/skills)

**对照 s07：Claude Code 增加了调用策略、正文预处理、Subagent 组合，以及技能内容的生命周期管理。**

## 五、三者最值得记住的差别

下面是基于上述实现的架构归纳，不是性能排名：

![[Pasted image 20261018174019.png]]

## 六、结合你的 s07，面试重点不是背配置路径

真正需要讲清楚的是以下三个问题。

**第一，为什么不把全部技能写进 System Prompt？**  
因为目录负责选择，正文负责指导，资源负责具体执行；应该按阶段披露，而不是一次性注入全部内容。技能加载也不必依赖向量数据库，目录加模型判断就能形成有效机制。[Agent Skills](https://agentskills.io/integrate-skills)

**第二，Skill 是否等于新增工具或新增 Agent？**  
都不等于。Skill 可以携带脚本，通过现有工具执行；也可以被 harness 放进独立 Agent 中运行。需要分别讨论“指导内容”“执行接口”和“执行上下文”。[Claude Platform](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview)

**第三，按需加载后，是否就解决了上下文问题？**  
没有。还要处理重复注入、历史压缩，以及技能指导在长任务中被丢失的问题。Pi 本身也有通用的上下文压缩机制，不能因为它的 Skill 加载简单，就误认为整个 harness 没有上下文管理。[Agent Skills](https://agentskills.io/integrate-skills)

对你的代码，最有价值的下一步不是继续增加 Skill 数量，而是补齐：

**多目录发现 → 显式调用 → 返回技能基准路径 → 配套资源分层读取 → 去重与压缩后恢复。**

这条升级路线，才是从 s07 的教学实现走向实际 Skill 系统的关键。