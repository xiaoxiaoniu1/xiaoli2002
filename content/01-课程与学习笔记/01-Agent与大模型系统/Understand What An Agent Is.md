# Understand What An Agent Is

> 阅读来源：
> - Anthropic Engineering, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)
> - OpenAI, [A practical guide to building agents](https://openai.com/business/guides-and-resources/a-practical-guide-to-building-ai-agents/)
>
> 阅读日期：2026-06-03
>
> 我的使用假设：这是一份理解 agent 概念的学习笔记，不是某个框架的教程。下面的图是根据两篇文章的重要架构图重画的 Mermaid 版本，方便在 Obsidian 里直接阅读。

---

## 0. 一句话结论

**Agent 不是“会聊天的 LLM”。Agent 的关键是：LLM 不只是生成文本，而是在工具、环境反馈、停止条件和安全边界内，自己决定下一步怎么推进任务。**

更具体地说：

- chatbot 主要负责对话回复；
- workflow 主要负责按照预先写好的步骤执行；
- agent 让 LLM 动态决定流程和工具调用；
- multi-agent 把不同职责拆给多个 agent 协作，但它不是默认选择。

Anthropic 和 OpenAI 的共同观点很一致：**先用最简单的方案，只有当固定流程无法覆盖任务的不确定性时，才值得上 agent。**

---

## 1. 先区分四个概念

| 类型 | 核心控制者 | 是否能使用工具 | 流程是否固定 | 典型例子 | 是否算 agent |
|---|---|---|---|---|---|
| Chatbot | 用户输入 + 模型回复 | 可以没有，也可以有简单检索 | 通常没有完整任务流程 | 问答助手、单轮总结、客服 FAQ | 通常不是 |
| Workflow | 程序代码 / 预定义图 | 可以 | 固定或半固定 | 先分类 -> 再检索 -> 再总结 -> 再写入数据库 | 不一定是 agent |
| Agent | LLM | 有，而且会动态选择 | 不固定，取决于观察结果 | coding agent、复杂客服处理、研究代理 | 是 |
| Multi-agent | 多个 agent + 编排规则 | 有 | 局部动态，整体有协作结构 | manager agent 分派给 research/writing/review agent | 是 agent 系统的一种 |

### 1.1 Chatbot

Chatbot 的重点是**对话界面**，它不一定拥有任务执行能力。

例如：

- 用户问：“什么是 Transformer？”
- 模型回答一段解释。

这只是 LLM 应用，不是 agent。即使它接了 RAG，只要模型没有控制任务流程、没有持续执行多步动作，也更像是“增强版问答系统”。

### 1.2 Workflow

Workflow 是**预先设计好的步骤序列**。它可以调用 LLM，但 LLM 通常只负责某一步的判断或生成，整体路径由代码控制。

Anthropic 的定义很清楚：workflow 是 LLM 和工具沿着预定义代码路径被编排。

例如：

```text
输入用户问题
-> 分类意图
-> 根据类别选择固定 prompt
-> 检索知识库
-> 生成答案
-> 返回用户
```

这里 LLM 可能参与“分类”和“生成”，但它没有决定整个流程怎么走。

### 1.3 Agent

Agent 的关键变化是：**LLM 成为流程控制者之一，甚至是主要控制者。**

OpenAI 把 agent 的核心特征概括为：

- LLM 管理 workflow 的执行和决策；
- 能判断任务是否完成；
- 失败时能纠正、停止，或把控制权交还给用户；
- 能使用工具获取上下文或执行动作；
- 在 guardrails 内动态选择下一步。

所以 agent 不是一个固定 pipeline，而更像一个带工具的执行循环：

```mermaid
flowchart LR
    User[用户目标] --> Agent[Agent: LLM + instructions]
    Agent --> Think[判断当前状态和下一步]
    Think --> Tool[调用工具或执行动作]
    Tool --> Env[环境返回结果]
    Env --> Agent
    Agent --> Done{是否完成 / 失败 / 需要人类?}
    Done -- 继续 --> Think
    Done -- 完成 --> Output[最终结果]
    Done -- 不确定或高风险 --> Human[请求用户或人工介入]
```

### 1.4 Multi-agent

Multi-agent 是把一个大 agent 系统拆成多个专门 agent。

它通常有两种模式：

```mermaid
flowchart TB
    subgraph ManagerPattern[Manager pattern: 中央管理者]
        U1[用户] --> M[Manager agent]
        M --> R[Research agent]
        M --> W[Writing agent]
        M --> C[Review agent]
        R --> M
        W --> M
        C --> M
        M --> O1[统一输出]
    end

    subgraph HandoffPattern[Decentralized pattern: agent 之间交接]
        U2[用户] --> T[Triage agent]
        T --> A[Sales agent]
        T --> B[Support agent]
        T --> D[Order agent]
        D --> O2[由接手 agent 输出]
    end
```

OpenAI 的建议很实用：**先尽量把单 agent 做好，再考虑 multi-agent。**

什么时候需要拆？

- 单个 prompt 里 if/else 太多，模型经常漏条件；
- 工具太多或太像，模型经常选错工具；
- 不同子任务需要完全不同的上下文、工具、评估标准；
- 需要一个 manager 汇总多个专家结果；
- 或者需要像客服分流一样，把任务直接 handoff 给专门 agent。

---

## 2. Agent 的基本循环：observe -> think -> act -> observe

最小形式的 agent 可以理解为一个 while loop。

```mermaid
flowchart LR
    O1[Observe<br/>观察用户输入、上下文、工具结果] --> T[Think<br/>理解目标、判断状态、选择下一步]
    T --> A[Act<br/>调用工具、修改文件、搜索、发消息、询问用户]
    A --> O2[Observe<br/>读取动作结果]
    O2 --> E{Exit condition?<br/>完成 / 失败 / 达到最大轮数 / 需人工介入}
    E -- 否 --> T
    E -- 是 --> F[Final output]
```

四个环节分别是：

| 环节 | 含义 | 例子 |
|---|---|---|
| Observe | 获取当前环境真实反馈 | 读文件、看测试结果、读取 API 返回、接收用户新消息 |
| Think | 基于目标和反馈决定下一步 | 判断 bug 是否复现、决定查哪个文件、是否需要搜索 |
| Act | 对环境采取动作 | 改代码、运行测试、调用数据库、发邮件、创建 PR |
| Observe | 再看动作结果 | 测试是否通过、工具是否报错、用户是否确认 |

这也是 agent 和普通 chatbot 的根本差异：

- chatbot 主要是 `input -> response`；
- agent 是 `goal -> loop -> action -> feedback -> next action -> final result`。

OpenAI 提到，agent 的 run 通常会一直执行到某个退出条件，比如产生最终结构化输出、没有更多 tool call、出错、或者达到最大轮数。Anthropic 也强调，agent 执行时必须不断从环境里拿 ground truth，例如工具调用结果或代码执行结果，否则它只是在“想象自己做完了”。

---

## 3. Agent 的最小组成：model、tools、instructions、guardrails

OpenAI 把 agent 的基础拆成三部分：

| 组件           | 作用               | 学习时怎么理解         |
| ------------ | ---------------- | --------------- |
| Model        | 负责推理、判断、生成下一步    | agent 的“大脑”     |
| Tools        | 连接外部系统，获取信息或执行动作 | agent 的“手”和“眼睛” |
| Instructions | 规定目标、边界、流程、语气和约束 | agent 的“岗位说明书”  |

生产系统里还需要 guardrails：

- relevance classifier：防止偏离任务范围；
- safety classifier：防止 jailbreak / prompt injection；
- PII filter：减少隐私泄露；
- moderation：内容安全；
- tool safeguards：根据工具风险决定是否允许自动执行、是否需要人工确认。

一个实用结构可以画成：

```mermaid
flowchart TB
    Input[Input] --> Agent[Agent]
    Agent --> Model[Model]
    Agent --> Instructions[Instructions]
    Agent --> Tools[Tools]
    Agent --> Guardrails[Guardrails]
    Tools --> DataTools[Data tools<br/>搜索、读文件、查数据库]
    Tools --> ActionTools[Action tools<br/>写数据库、发邮件、改代码]
    Tools --> OrchestrationTools[Orchestration tools<br/>调用其他 agent]
    Guardrails --> Human[高风险时人工介入]
    Agent --> Output[Output]
```

Anthropic 还提出一个很重要的 building block：**augmented LLM**。

```mermaid
flowchart LR
    LLM[LLM] --> R[Retrieval]
    LLM --> T[Tools]
    LLM --> M[Memory]
    R --> LLM
    T --> LLM
    M --> LLM
```

这说明：很多时候你不需要一上来就做 agent，只要把 LLM 增强为“能检索、能用工具、能记忆”的模块，再放进一个清晰 workflow，已经够用。

---

## 4. Workflow 的常见模式

Anthropic 总结了几种常见 workflow。它们都比完全 autonomous agent 更可控，适合先尝试。

### 4.1 Prompt chaining

把任务拆成固定步骤，前一步输出给后一步。

```mermaid
flowchart LR
    A[Step 1: 生成大纲] --> G{Gate<br/>检查是否合格}
    G -- 通过 --> B[Step 2: 写正文]
    G -- 不通过 --> A
    B --> C[Step 3: 润色]
```

适合：

- 任务能被清晰拆分；
- 每一步目标明确；
- 希望用更多延迟换更高质量。

例如：先写文章大纲，再检查大纲，再写全文。

### 4.2 Routing

先分类，再进入不同流程。

```mermaid
flowchart LR
    Q[用户请求] --> Router[分类器]
    Router --> A[退款流程]
    Router --> B[技术支持流程]
    Router --> C[普通问答流程]
```

适合：

- 输入类型明显不同；
- 每类任务有专门 prompt、工具或模型；
- 分类本身比较可靠。

### 4.3 Parallelization

多个 LLM 调用并行处理，再汇总。

```mermaid
flowchart LR
    X[输入] --> A[检查安全问题]
    X --> B[检查事实错误]
    X --> C[检查表达质量]
    A --> D[汇总]
    B --> D
    C --> D
```

适合：

- 子任务相互独立；
- 需要多角度检查；
- 需要投票或降低漏检风险。

### 4.4 Orchestrator-workers

一个 LLM 动态拆任务，再交给 worker。

```mermaid
flowchart TB
    Task[复杂任务] --> O[Orchestrator]
    O --> W1[Worker 1]
    O --> W2[Worker 2]
    O --> W3[Worker 3]
    W1 --> S[汇总]
    W2 --> S
    W3 --> S
```

这已经比普通固定 workflow 更接近 agent。它适合你无法提前知道子任务数量和类型的场景，例如：

- 修改一个真实代码仓库；
- 多来源搜索和分析；
- 处理开放式研究问题。

### 4.5 Evaluator-optimizer

一个模型生成，一个模型评价，循环改进。

```mermaid
flowchart LR
    G[Generator] --> Draft[草稿]
    Draft --> E[Evaluator]
    E -->|反馈| G
    E -->|通过| Final[最终版本]
```

适合：

- 有明确评价标准；
- 迭代能稳定改善结果；
- 模型能给出有用反馈。

例如：翻译、代码审查、复杂搜索总结。

---

## 5. 什么时候不该用 agent

一个很重要的判断：**agent 不是越多越高级，agent 是在付出成本换灵活性。**

不要用 agent 的场景：

| 场景 | 为什么不适合 |
|---|---|
| 任务可预测 | 固定代码路径更稳定、更便宜、更容易测试 |
| 流程稳定 | workflow 已经足够，agent 只会增加随机性 |
| 普通脚本能解决 | 没必要让 LLM 自主决策 |
| 规则简单清晰 | if/else、SQL、正则、传统分类器更可靠 |
| 高风险动作不可回滚 | agent 可能误调用工具，必须先加人工确认 |
| 没有可验证反馈 | agent 容易循环自信地犯错 |
| 成本/延迟敏感 | 多轮 LLM + tool call 会更慢、更贵 |

判断句：

> 如果我能提前写出稳定步骤，并且每一步的输入输出都清楚，那它优先是 workflow，不是 agent。

例如：

- 每天定时拉取报表并发邮件：脚本就够；
- 把 CSV 中某列按规则清洗：脚本就够；
- 固定 FAQ 匹配：检索 + 回答就够；
- 固定审批流：workflow 更合适；
- 明确的接口调用顺序：普通后端服务更合适。

Anthropic 的提醒很关键：agentic system 往往用更高延迟和更高成本换更好的任务表现。只有当这个 tradeoff 值得时，才应该上复杂系统。

---

## 6. 为什么有些场景需要 agent，而不是普通 workflow？

核心原因：**普通 workflow 要求你提前知道路径；agent 适合路径无法提前写死的任务。**

### 6.1 子步骤数量无法预测

例如 coding agent：

- 可能只改一个文件；
- 也可能要读 20 个文件；
- 可能先要复现 bug；
- 可能测试失败后要重新定位；
- 可能需要查文档或补测试。

如果用 workflow，你必须提前定义所有分支：

```text
读哪个文件？
失败后怎么办？
测试报错有几种情况？
是否需要新增测试？
是否需要回滚方案？
```

这些路径爆炸后，固定 workflow 很难维护。Agent 的优势是能在每一步观察结果后重新规划。

### 6.2 输入是非结构化的

例如：

- 用户用自然语言描述一个客服问题；
- 一份保险理赔材料包含图片、PDF、聊天记录；
- vendor security review 需要读安全文档、合同、政策、问卷；
- 研究任务要跨多个网页、论文、代码仓库综合判断。

如果输入很整齐，workflow 可以处理。如果输入很杂，agent 更有价值，因为它可以动态决定：

- 先读哪个材料；
- 是否需要调用搜索；
- 是否需要让用户补信息；
- 是否可以进入下一步。

### 6.3 需要根据环境反馈纠错

Agent 特别适合有 feedback loop 的任务：

- 代码可以跑测试；
- 搜索可以继续补证据；
- 工具调用失败可以换方法；
- 用户可以在关键节点确认。

例如 coding agent 的循环：

```mermaid
flowchart LR
    Goal[修复 bug] --> Read[读代码和报错]
    Read --> Patch[修改代码]
    Patch --> Test[运行测试]
    Test --> Pass{通过?}
    Pass -- 否 --> Read
    Pass -- 是 --> Final[提交解释和结果]
```

这比普通 workflow 强，是因为下一步不是提前写死的，而是由测试结果决定的。

### 6.4 需要“判断”而不只是“执行”

OpenAI 举了类似欺诈分析的例子：传统规则引擎像 checklist，只能检查预设条件；agent 更像调查员，可以结合上下文判断异常模式。

这类场景的共同点：

- 有例外；
- 有上下文；
- 有模糊边界；
- 有大量自然语言材料；
- 规则会越来越复杂，维护成本很高。

这时 agent 的价值不是“自动化步骤”，而是“在不确定性中做决策”。

---

## 7. Agent 与 workflow 的选择标准

可以用下面这张表快速判断：

| 问题 | 如果答案是“是” | 倾向 |
|---|---|---|
| 我能不能提前写出完整步骤？ | 能 | Workflow / script |
| 分支数量是否少且稳定？ | 是 | Workflow |
| 输入是否结构化？ | 是 | Workflow |
| 任务是否需要多轮观察环境？ | 是 | Agent |
| 是否经常出现例外和模糊判断？ | 是 | Agent |
| 子任务数量是否每次都不同？ | 是 | Agent / orchestrator-workers |
| 工具调用是否有高风险？ | 是 | Agent + guardrails + human-in-the-loop |
| 单 agent 是否经常选错工具或漏条件？ | 是 | 考虑 multi-agent |

更简单的决策树：

```mermaid
flowchart TD
    A[任务来了] --> B{普通脚本能解决?}
    B -- 能 --> Script[写脚本]
    B -- 不能 --> C{流程能提前固定?}
    C -- 能 --> Workflow[做 workflow]
    C -- 不能 --> D{需要 LLM 动态选择工具/步骤?}
    D -- 否 --> Workflow
    D -- 是 --> E{有反馈、停止条件和安全边界?}
    E -- 否 --> Prep[先补 evals / guardrails / human review]
    E -- 是 --> Agent[做 agent]
    Agent --> F{单 agent 是否足够?}
    F -- 是 --> Single[单 agent + tools]
    F -- 否 --> Multi[multi-agent]
```

---

## 8. Multi-agent 不要过早使用

Multi-agent 很吸引人，但它带来的不是免费能力，而是新的复杂度：

- agent 之间可能传错上下文；
- manager 可能分派错误；
- handoff 后责任边界不清；
- 调试难度上升；
- 成本和延迟增加；
- 评估变复杂。

优先顺序应该是：

1. 单次 LLM 调用 + 好 prompt；
2. LLM + retrieval / tools / memory；
3. 固定 workflow；
4. orchestrator-workers 或 evaluator-optimizer；
5. 单 agent；
6. multi-agent。

只有当单 agent 真的难以维护或表现不稳定时，再拆成多个 agent。

---

## 9. 对我学习 coding agent 的理解

结合我现在学习 coding agent，可以这样映射：

| coding agent 能力 | 对应 agent 概念 |
|---|---|
| 读用户需求 | observe |
| 搜索仓库、读文件 | observe + data tools |
| 制定修改计划 | think |
| 改代码 | act + action tools |
| 跑测试 | observe ground truth |
| 根据失败信息继续修 | think -> act |
| 遇到权限/高风险操作时询问用户 | guardrails + human-in-the-loop |
| 把任务交给子 agent | multi-agent / orchestration |

所以 coding agent 的核心不是“会写代码”，而是：

> 它能围绕一个目标，在真实代码环境里反复观察、行动、验证，直到完成或主动停下。

这也解释了为什么 coding agent 比普通代码生成器更像 agent：

- 普通代码生成器：给我一段代码；
- coding workflow：按固定步骤生成、格式化、测试；
- coding agent：自己读仓库，决定查哪里、改哪里、跑什么测试，失败后继续迭代。

---

## 10. 记忆卡片

### Agent 的必要条件

- 有目标；
- 有工具；
- 有环境反馈；
- LLM 能决定下一步；
- 有停止条件；
- 有 guardrails；
- 能在人类需要介入时停下来。

### Workflow 和 agent 的最大区别

> Workflow 是代码控制路径；agent 是 LLM 根据环境反馈动态控制路径。

### 不该用 agent 的一句话判断

> 如果任务可预测、流程稳定、脚本能解决，agent 只会增加不确定性、成本和调试难度。

### 该用 agent 的一句话判断

> 如果任务开放、多步、依赖非结构化输入，需要根据环境反馈不断调整下一步，而且有清晰的验证或人工介入机制，就可以考虑 agent。

---

## 11. 原文给我的关键启发

Anthropic 的重点：

- 不要为了“看起来先进”而上 agent；
- 从简单 prompt、RAG、工具增强开始；
- workflow 适合固定任务；
- agent 适合无法预测步骤的开放任务；
- agent 必须从环境获得 ground truth；
- 简单、透明、工具接口清晰，比复杂框架更重要。

OpenAI 的重点：

- agent 是能代表用户独立完成任务的系统；
- agent 至少由 model、tools、instructions 组成；
- run loop / while loop 是 agent 的核心；
- tools 分为 data、action、orchestration；
- guardrails 是生产 agent 的必要组件；
- multi-agent 主要有 manager pattern 和 decentralized handoff pattern；
- 先最大化单 agent 能力，再考虑拆多 agent。

---

## 12. 我自己的最终定义

**Agent 是一个由 LLM 驱动的循环执行系统：它接收目标，观察环境，思考下一步，调用工具行动，再根据真实反馈继续调整，直到完成、失败、触发停止条件或请求人类介入。**

它和 chatbot 的区别在于：agent 不只是回答。

它和 workflow 的区别在于：agent 的路径不是完全预先写死的。

它和 multi-agent 的关系是：multi-agent 是 agent 系统的一种扩展形式，不是默认起点。
