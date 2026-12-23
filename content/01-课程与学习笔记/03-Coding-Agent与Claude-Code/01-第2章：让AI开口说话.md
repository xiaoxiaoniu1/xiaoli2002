
![[Pasted image 20260908154011.png]]

# 概念有了，但MewCode还不会思考

![[Pasted image 20260908154100.png]]

# 先看看API长什么样
![[Pasted image 20260908154218.png]]

## Claude开发者文档网站
https://platform.claude.com/docs/en/api/messages

这是 **Anthropic 的 Claude 官方开发者文档网站**。你发的这一页是 **Messages API 的接口说明书**，主要教你：**怎样用程序调用 Claude，以及发送、接收的数据应该是什么格式。** 不是日常聊天页面，也不是模型训练教程。

### 1. 它是用来解决什么问题的？

例如你要写一个 Python 程序，让 Claude 分析代码，就需要知道：

**请求发到哪里 → 传哪些参数 → 怎么读取回答。**

这个网站提供这些规则。你发的页面对应的核心接口是：

```
POST /v1/messages
```

意思是：向这个接口发送消息，让 Claude 生成下一条回复。既可以用于一次提问，也可以用于多轮对话。

### 2. 这一页具体告诉你什么？

主要是**请求参数**和**返回数据的结构**。例如，下面这些就是你写调用代码时需要理解的字段：

|字段|你可以怎么理解|
|---|---|
|`model`|使用哪个 Claude 模型|
|`messages`|发给模型的消息，包括问题和需要提供的对话历史|
|`system`|给模型的总体要求，例如“你是一名编程助手”|
|`max_tokens`|本次最多生成多少 token，不是输入长度上限|
|`tools`|告诉模型有哪些工具可用，以及工具接收什么参数|

其中，`messages` 里的每条消息包含 `role` 和 `content`，分别表示“谁说的”和“说了什么”。**Claude 的 `system` 是单独的顶层参数，不是放在 `messages` 里的一个角色。**

你看到的 `string`、`array`、`object` 等，是在说明字段的数据类型；也就是你之前问的 **Schema：规定数据应该长什么样**。

### 3. 和你正在学的 agent 有什么关系？

**这份文档解释的是：你的 agent 程序如何与 Claude 通信。**

例如，你给自己的 coding agent 提供一个“读取文件”工具，典型过程是：

```
你的程序：把任务和工具定义发给 Claude
    ↓
Claude：返回 tool_use，说明要调用哪个工具、传什么参数
    ↓
你的程序：真正执行读取文件
    ↓
你的程序：把结果作为 tool_result 发回 Claude
    ↓
Claude：根据文件内容继续分析
```

**对于这种由你实现的工具，API 返回的是调用请求，真正执行工具的是你的程序。** 这也是“模型输出工具调用”和“agent 执行工具”的区别。官方另外也有由服务端执行的工具，不能与这种情况混为一谈。

还有一点很重要：**普通 Messages API 是无状态的多轮接口，不会自动替你的程序续上之前的对话。你需要维护消息历史，并在后续请求中提供所需上下文。**

**对你来说，把它当作写 agent 时的“接口字典”即可：先看懂 `messages`、`tools`、`tool_use`、`tool_result`，再对照代码查其他参数，不需要从头背完整个网站。**

![[Pasted image 20260908155237.png]]

---

# Message格式

![[Pasted image 20260908155354.png]]

![[Pasted image 20260908155419.png]]

![[Pasted image 20260908155451.png]]

---

# 流式响应

![[Pasted image 20260908155548.png]]

![[Pasted image 20260908155659.png]]

## 不同语言的流式处理模式

![[Pasted image 20260908155817.png]]

---

# Claude API请求

![[Pasted image 20260908155857.png]]

![[Pasted image 20260908155951.png]]

---

# Token消耗

![[Pasted image 20260908160044.png]]

![[Pasted image 20260908160116.png]]

---

# Extended Thinking

![[Pasted image 20260908160325.png]]

![[Pasted image 20260908160516.png]]

# 封装的核心原则

![[Pasted image 20260908160554.png]]

![[Pasted image 20260908160626.png]]

# 从单轮到多轮

![[Pasted image 20260908161151.png]]

![[Pasted image 20260908161208.png]]

---

# 对话管理器

![[Pasted image 20260908161239.png]]

---

# 流式更新与多轮协作

![[Pasted image 20260908161424.png]]

---

# 终端界面

![[Pasted image 20260908161516.png]]

---

# 本章小结

![[Pasted image 20260908161540.png]]