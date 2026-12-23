![[Pasted image 20260908163240.png]]

---

# USB的故事

![[Pasted image 20260908163353.png]]

![[Pasted image 20260908163446.png]]

![[Pasted image 20260908163501.png]]


---

# MCP由哪些部分构成

![[Pasted image 20260908163610.png]]

![[Pasted image 20260908163637.png]]

---
# MCP双方各提供什么

![[Pasted image 20260908164325.png]]

![[Pasted image 20260908164343.png]]

![[Pasted image 20260908164419.png]]
![[Pasted image 20260908164501.png]]

![[Pasted image 20260908164518.png]]

---

# 传输层：stdio和Streamble HTTP

![[Pasted image 20260909161902.png]]

![[Pasted image 20260909162123.png]]

---

## stdio传输：没有网络，没有端口

![[Pasted image 20260909162312.png]]

![[Pasted image 20260909162552.png]]

---

### stdio传输是怎么做的？

对。`stdio` 其实非常简单，它不是一种复杂的网络技术，而是利用操作系统给每个进程自带的两个“管道”：

```
stdin   = standard input  标准输入
stdout  = standard output 标准输出
stderr  = standard error  标准错误
```

在 MCP 里，`stdio transport` 的基本做法就是：

```
你的 Coding Agent / MCP Client
        │
        │ 启动一个子进程
        ▼
GitHub MCP Server
```

然后把两个程序的输入输出接起来：

```
Client                         Server
  │                              │
  │──── Server 的 stdin ────────►│
  │                              │
  │◄─── Server 的 stdout ────────│
  │                              │
```

官方 SDK 的 `StdioClientTransport` 本质上就是：**启动 Server 子进程，然后通过它的 stdin/stdout 与之通信。**

比如你有一个 MCP Server：

```
github_server.py
```

你的 Coding Agent 可以启动它：

```
subprocess.Popen(
    ["python", "github_server.py"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE
)
```

于是产生两个进程：

```
进程 A
coding_agent.py

进程 B
github_server.py
```

操作系统帮它们建立管道：

```
coding_agent.py
     │
     │ write()
     ▼
┌───────────────┐
│ OS Pipe       │
└───────┬───────┘
        ▼
github_server.py
     stdin
```

反过来：

```
github_server.py
     stdout
        │
        ▼
┌───────────────┐
│ OS Pipe       │
└───────┬───────┘
        ▼
coding_agent.py
```

这就是 `stdio transport`。

关键是：**stdio 只负责“怎么把字节送过去”；MCP 决定“这些字节代表什么意思”。**

例如 Client 想调用：

```
read_file("main.py")
```

实际上会把 MCP 的 JSON-RPC 消息写入 Server 的 stdin，大致类似：

```
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/call",
  "params": {
    "name": "read_file",
    "arguments": {
      "path": "main.py"
    }
  }
}
```

流程就是：

```
MCP Client
   │
   │ 把 JSON 写入
   ▼
Server stdin
   │
   │ MCP Server 读取 JSON
   ▼
发现：
method = tools/call
name = read_file
   │
   ▼
执行 read_file("main.py")
   │
   ▼
得到文件内容
   │
   │ 把 JSON Result 写入
   ▼
Server stdout
   │
   ▼
MCP Client
```

所以你可以明确区分两个概念：

```
MCP Protocol
=
“说什么”

例如：
tools/list
tools/call
resources/read
参数格式
返回格式
```

而：

```
stdio Transport
=
“这些消息怎么送过去”
```

类似于：

```
一封信的内容、格式       → MCP Protocol
快递公司怎么把信送过去   → Transport
```

MCP 还可以用网络：

```
              MCP Protocol
                    │
        ┌───────────┴───────────┐
        │                       │
      stdio                   HTTP
        │                       │
    本地进程通信              网络通信
```

例如本地：

```
Coding Agent
     │
     │ stdio
     ▼
Filesystem MCP Server
```

通常是：

```
你的电脑
├── coding_agent.py
└── filesystem_server.py
```

两个本地进程。

而远程 Server：

```
Coding Agent
     │
     │ HTTP
     ▼
https://xxx.com/mcp
```

Server 可以运行在另一台服务器上。

还有一个非常重要的 stdio 规则：

```
stdout
只能用于 MCP 协议消息
```

比如你的 Server 里面不能随便：

```
print("正在调用 GitHub...")
```

因为默认 `print()` 会写入 stdout，Client 可能把它当成 MCP 消息。

因此日志通常写：

```
stderr
```

也就是：

```
stdin   ← 接收 MCP 请求

stdout  → 返回 MCP 消息

stderr  → debug / log
```

官方 SDK 文档也明确要求 stdio Server 不要把调试信息写进 stdout；stdout 是协议通信通道，日志应走 stderr。

你可以把完整结构记成这一张：

```
┌──────────── Coding Agent / Host ──────────┐
│                                           │
│ LLM                                       │
│  ↓                                        │
│ Agent Loop                                │
│  ↓                                        │
│ MCP Client                                │
│                                           │
└───────────────┬───────────────────────────┘
                │
        启动 Server 子进程
                │
                ▼
       ┌────────────────────┐
       │ GitHub MCP Server  │
       │                    │
       │ stdin  ◄── request │
       │ stdout ──► result  │
       │ stderr ──► logs    │
       └────────────────────┘
```

所以 `stdio` 的核心你只需要记一句：

> **MCP Client 启动 MCP Server 作为本地子进程，然后 Client 向 Server 的 stdin 写 MCP 消息，Server 从 stdout 把 MCP 消息返回。**

这里其实已经开始涉及你之前问的“**MCP 为什么叫传输层无关**”了：同一个 `tools/call`，上面完全可以不变，下面既可以走 `stdio`，也可以走 HTTP。

---

### 为什么说stdio不需要网络也不需要端口

不是。你这里把“Server”理解成了“部署在网络上的服务器”，但在 MCP 里，**Server 指的是协议角色，不代表一定运行在网络上**。

比如最常见的本地 `stdio` 模式：

```
你的电脑
│
├── coding_agent.py        ← MCP Client / Host
│
└── github_mcp_server      ← MCP Server
```

这两个程序都运行在你自己的电脑上。

Client 启动 Server：

```
Coding Agent
    │
    │ 启动子进程
    ▼
MCP Server
```

然后操作系统直接给这两个进程建立管道：

```
MCP Client
   │
   │ OS Pipe
   ▼
Server stdin

Server stdout
   │
   │ OS Pipe
   ▼
MCP Client
```

这里完全没有：

```
IP 地址
TCP
端口
HTTP
网络请求
```

所以才说 `stdio`：

> 不需要网络，也不需要监听端口。

因为它使用的是**操作系统进程间通信 IPC**，具体就是标准输入/输出管道。

你可以把它和 HTTP 模式直接对比：

```
stdio 模式

同一台电脑：

Coding Agent
     │
     │ stdin/stdout pipe
     ▼
MCP Server

不需要：
IP
端口
网络
```

而远程 MCP Server：

```
HTTP 模式

你的电脑                      云服务器
Coding Agent
     │
     │ HTTP
     │ Internet
     ▼
https://example.com/mcp
                     │
                     ▼
                 MCP Server
```

这时候当然就需要：

```
网络
IP / 域名
TCP
端口，例如 443
HTTP
```

所以 MCP Server 实际上有两种很典型的形态：

|类型|Server 在哪里|通信方式|网络/端口|
|---|---|---|---|
|本地 MCP Server|你的电脑|stdio|不需要|
|远程 MCP Server|另一台服务器|HTTP|需要|

再举 GitHub 的例子，你可能会觉得：

> GitHub 明明在互联网上，那 GitHub MCP Server 为什么可以本地运行？

因为这里其实有两段通信：

```
你的 Coding Agent
        │
        │ stdio
        ▼
本地 GitHub MCP Server
        │
        │ HTTPS
        ▼
GitHub API
```

这里：

```
Agent ↔ MCP Server
```

可以完全不用网络，用 `stdio`。

但是：

```
MCP Server ↔ GitHub API
```

需要网络。

所以“stdio 不需要网络”指的是：

> **MCP Client 和 MCP Server 之间的通信不需要网络。**

并不是说这个 MCP Server 内部永远不会访问互联网。

例如 GitHub MCP Server 可能运行在你 Mac 上：

```
Mac
│
├── coding_agent
│      │
│      │ stdio
│      ▼
│   github-mcp-server
│      │
│      │ HTTPS
│      ▼
└──── github.com
```

而 Filesystem MCP Server 就连第二段网络都没有：

```
Coding Agent
      │
      │ stdio
      ▼
Filesystem MCP Server
      │
      ▼
/Users/xxx/project/main.py
```

全程都在本地。

最重要的是区分这两个词：

```
Server
≠
网络服务器
```

在 MCP 语境里：

```
Server
=
“提供 MCP 能力的一方”
```

它可以只是：

```
python my_mcp_server.py
```

这样一个普通本地进程。

所以以后你看到：

```
MCP Server
```

不要自动脑补成：

```
192.168.1.1:8080
```

应该理解成：

```
一个实现了 MCP Server 协议的程序
```

至于它是：

```
本地进程 + stdio
```

还是：

```
远程服务 + HTTP
```

这是 **Transport 层**决定的。

一句话总结：

> **MCP Server 是“角色”，不是“网络服务器”；stdio 模式下 Server 就是本地子进程，所以 Client 和 Server 之间不需要网络和端口。**

---

## Streamable HTTP传输：远程Server怎么接

![[Pasted image 20260909162947.png]]

![[Pasted image 20260909163331.png]]

---

# JSON-RPC（Remote Procedure Call） 2.0:消息格式

![[Pasted image 20260909163425.png]]

![[Pasted image 20260909163434.png]]

![[Pasted image 20260909163444.png]]

![[Pasted image 20260909163529.png]]

![[Pasted image 20260909163731.png]]

![[Pasted image 20260909163749.png]]

## 为什么MCP要用JSON-RPC

现在回到 MCP。

MCP 想解决的是：

```
Client：

“Server，你有什么工具？”

“帮我调用这个工具。”

“给我读取这个 Resource。”
```

这其实天然就是一种 RPC 场景。

所以 MCP 没有重新发明一套最底层的消息格式，而是在 JSON-RPC 2.0 上定义自己的 method。

例如：

```
JSON-RPC 本身规定：

{
  "jsonrpc": "2.0",
  "id": ...,
  "method": ...,
  "params": ...
}
```

MCP 再规定：

```
method 可以是：

tools/list
tools/call
resources/list
resources/read
prompts/list
...
```

所以：

```
JSON-RPC
      ↓
提供“消息骨架”

MCP
      ↓
规定这个骨架里面具体说什么
```

例如 MCP Client 想：

> Server，你有哪些 Tools？

就可以发送类似：

```
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/list"
}
```

Server 返回：

```
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "tools": [
      {
        "name": "read_file",
        "description": "Read a file"
      }
    ]
  }
}
```

注意这里：

```
JSON-RPC 规定：
jsonrpc
id
method
result
```

而：

```
MCP 规定：

tools/list 是什么意思
tools 应该是什么结构
Tool 有哪些字段
```

这是两个不同层次。

---

## MCP的tools/call

假设 Server 有：

```
read_file
```

LLM 想读取：

```
main.py
```

MCP Client 最终可能发类似：

```
{
  "jsonrpc": "2.0",
  "id": 20,
  "method": "tools/call",
  "params": {
    "name": "read_file",
    "arguments": {
      "path": "main.py"
    }
  }
}
```

这里可以分两层来看。

JSON-RPC 看的是：

```
jsonrpc = 2.0

id = 20

method = tools/call

params = {...}
```

MCP 再解释：

```
tools/call
        ↓
我要调用一个 MCP Tool

name = read_file
        ↓
调用哪个 Tool

arguments
        ↓
Tool 的参数
```

Server 返回：

```
{
  "jsonrpc": "2.0",
  "id": 20,
  "result": {
    "content": [
      {
        "type": "text",
        "text": "print('hello')"
      }
    ]
  }
}
```

于是整个链条就是：

```
LLM：

我要使用 read_file(path="main.py")
             │
             ▼
Host
             │
             ▼
MCP Client
             │
             │ 转成 MCP + JSON-RPC
             ▼

{
  method: "tools/call",
  params: {
      name: "read_file",
      arguments: {...}
  }
}

             │
             │ stdio / HTTP
             ▼
MCP Server
             │
             ▼
read_file("main.py")
```

---

## JSON-RPC和HTTP的区别

这个地方一定要分清楚。

很多初学者会觉得：

> JSON-RPC 是不是类似 HTTP？

不是。

HTTP 是：

> 怎么通信。

JSON-RPC 是：

> 通信内容按照什么结构表达“调用”。

例如同一条：

```
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/list"
}
```

可以通过：

```
stdio
```

发送：

```
Client
 ↓
OS Pipe
 ↓
Server
```

也可以通过：

```
HTTP
```

发送：

```
Client
 ↓
POST /mcp
 ↓
Server
```

消息本身可以基本不变。

所以：

```
            MCP
             │
             ▼
        JSON-RPC 2.0
      消息格式和语义
             │
             ▼
      Transport Layer
        /          \
     stdio    Streamable HTTP
```

这个分层非常重要。

---

# 一次完整的MCP会话长什么样

理解了消息格式，我们来看一个完整的MCP会话是怎么进行的，整个过程分为三个阶段

## 第一阶段：初始化握手

![[Pasted image 20260910090314.png]]

![[Pasted image 20260910090416.png]]

![[Pasted image 20260910090654.png]]

## 第二阶段：工具发现

![[Pasted image 20260913110309.png]]

## 第三阶段：工具调用

![[Pasted image 20260913110344.png]]

![[Pasted image 20260913110358.png]]

---

# 请求-响应的异步匹配

![[Pasted image 20260913110509.png]]


![[Pasted image 20260913110622.png]]

---

# 工具包装器：让MCP工具融入MewCode

![[Pasted image 20260913110727.png]]

![[Pasted image 20260913110742.png]]

---

# 配置：让用户告诉我MewCode该连哪些Server

![[Pasted image 20260913110839.png]]

![[Pasted image 20260913110913.png]]

![[Pasted image 20260913110927.png]]

---

# 完整流程：从配置到调用
![[Pasted image 20260913120149.png]]

![[Pasted image 20260913120259.png]]

![[Pasted image 20260913120317.png]]

![[Pasted image 20260913120331.png]]

---

# 工具延迟加载：80个工具塞不进上下文

![[Pasted image 20260913120452.png]]

![[Pasted image 20260913120522.png]]

![[Pasted image 20260913120542.png]]

![[Pasted image 20260913120642.png]]

![[Pasted image 20260913120733.png]]

![[Pasted image 20260913120920.png]]

![[Pasted image 20260913121255.png]]

![[Pasted image 20260913121402.png]]

![[Pasted image 20260913121436.png]]

![[Pasted image 20260913121507.png]]

---
# 安全考量：信任边界

![[Pasted image 20260913121629.png]]

---
# 本章小结

![[Pasted image 20260913121707.png]]