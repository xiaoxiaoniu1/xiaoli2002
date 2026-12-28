如果说 AutoGen 的设计哲学是"以对话驱动协作"，那么 AgentScope 则代表了另一种技术路径：**工程化优先的多智能体平台**。AgentScope 由阿里巴巴达摩院开发，专门为构建大规模、高可靠性的多智能体应用而设计。它不仅提供了直观易用的编程接口，更重要的是内置了分布式部署、容错恢复、可观测性等企业级特性，使其特别适合构建需要长期稳定运行的生产环境应用。

# AgentScope的设计

与 AutoGen 相比，AgentScope 的核心差异在于其**消息驱动的架构设计**和**工业级的工程实践**。如果说 AutoGen 更像是一个灵活的"对话工作室"，那么 AgentScope 就是一个完整的"智能体操作系统"，为开发者提供了从开发、测试到部署的全生命周期支持。与许多框架采用的继承式设计不同，AgentScope 选择了**组合式架构**和**消息驱动模式**。这种设计不仅增强了系统的模块化程度，也为其出色的并发性能和分布式能力奠定了基础。

## （1）分层架构体系

如图所示，AgentScope 采用了清晰的分层模块化设计，从底层的基础组件到上层的应用编排，形成了一个完整的智能体开发生态。
![[Pasted image 20260719141945.png]]

在这个架构中，最底层是**基础组件层 (Foundational Components)**，它为整个框架提供了核心的构建块。`Message` 组件定义了统一的消息格式，支持从简单的文本交互到复杂的多模态内容；`Memory` 组件提供了短期和长期记忆管理；`Model API` 层抽象了对不同大语言模型的调用；而 `Tool` 组件则封装了智能体与外部世界交互的能力。

在基础组件之上，**智能体基础设施层 (Agent-level Infrastructure)** 提供了更高级的抽象。这一层不仅包含了各种预构建的智能体（如浏览器使用智能体、深度研究智能体），还实现了经典的 ReAct 范式，支持智能体钩子、并行工具调用、状态管理等高级特性。特别值得注意的是，这一层原生支持**异步执行与实时控制**，这是 AgentScope 相比其他框架的一个重要优势。

**多智能体协作层 (Multi-Agent Cooperation)** 是 AgentScope 的核心创新所在。`MsgHub` 作为消息中心，负责智能体间的消息路由和状态管理；而 `Pipeline` 系统则提供了灵活的工作流编排能力，支持顺序、并发等多种执行模式。这种设计使得开发者可以轻松构建复杂的多智能体协作场景。

最上层的**开发与部署层 (Deployment & Development)**则体现了 AgentScope 对工程化的重视。`AgentScope Runtime` 提供了生产级的运行时环境，而 `AgentScope Studio` 则为开发者提供了完整的可视化开发工具链。

## （2）消息驱动

AgentScope 的核心创新在于其**消息驱动架构**。在这个架构中，所有的智能体交互都被抽象为**消息**的发送和接收，而不是传统的函数调用。

```python
from agentscope.message import Msg

# 消息的标准结构
message = Msg(
    name="Alice",           # 发送者名称
    content="Hello, Bob!",  # 消息内容
    role="user",           # 角色类型
    metadata={             # 元数据信息
        "timestamp": "2024-01-15T10:30:00Z",
        "message_type": "text",
        "priority": "normal"
    }
)
```

将消息作为交互的基础单元，带来了几个关键优势：

- **异步解耦**: 消息的发送方和接收方在时间上解耦，无需相互等待，天然支持高并发场景。
- **位置透明**: 智能体无需关心另一个智能体是在本地进程还是在远程服务器上，消息系统会自动处理路由。
- **可观测性**: 每一条消息都可以被记录、追踪和分析，极大地简化了复杂系统的调试与监控。
- **可靠性**: 消息可以被持久化存储和重试，即使系统出现故障，也能保证交互的最终一致性，提升了系统的容错能力。

## （3）智能体生命周期管理

在 AgentScope 中，每个智能体都有明确的生命周期（初始化、运行、暂停、销毁等），并基于一个统一的基类 `AgentBase` 来实现。开发者通常只需要关注其核心的 `reply` 方法。

```python
from agentscope.agents import AgentBase

class CustomAgent(AgentBase):
    def __init__(self, name: str, **kwargs):
        super().__init__(name=name, **kwargs)
        # 智能体初始化逻辑
    
    def reply(self, x: Msg) -> Msg:
        # 智能体的核心响应逻辑
        response = self.model(x.content)
        return Msg(name=self.name, content=response, role="assistant")
    
    def observe(self, x: Msg) -> None:
        # 智能体的观察逻辑（可选）
        self.memory.add(x)
```

这种设计模式分离了智能体的内部逻辑与外部通信，开发者只需在 `reply` 方法中定义智能体“思考和回应”的方式即可。

## （4）消息传递机制

AgentScope 内置了一个**消息中心 (MsgHub)**，它是整个消息驱动架构的中枢。MsgHub 不仅负责消息的路由和分发，还集成了持久化和分布式通信等高级功能，它有以下这些特点。

- **灵活的消息路由**: 支持点对点、广播、组播等多种通信模式，可以构建灵活复杂的交互网络。
- **消息持久化**: 能够将所有消息自动保存到数据库（如 SQLite, MongoDB），确保了长期运行任务的状态可以被恢复。
- **原生分布式支持**: 这是 AgentScope 的标志性特性。智能体可以被部署在不同的进程或服务器上，`MsgHub` 会通过 RPC（远程过程调用）自动处理跨节点的通信，对开发者完全透明。

这些由底层架构提供的工程化能力，使得 AgentScope 在处理需要高并发、高可靠性的复杂应用场景时，比传统的对话驱动框架更具优势。当然，这也要求开发者理解并适应消息驱动的异步编程范式。

# 三国狼人杀游戏

为了深入理解 AgentScope 的消息驱动架构和多智能体协作能力，我们将构建一个融合了中国古典文化元素的"三国狼人杀"游戏。这个案例不仅展示了 AgentScope 在处理复杂多智能体交互方面的优势，更重要的是，它演示了如何在一个需要**实时协作**、**角色扮演**和**策略博弈**的场景中，充分发挥消息驱动架构的威力。与传统狼人杀不同，我们的"三国狼人杀"将刘备、关羽、诸葛亮等经典角色引入游戏，每个智能体不仅要完成狼人杀的基本任务（如狼人击杀、预言家查验、村民推理），还要体现出对应三国人物的性格特点和行为模式。这种设计让我们能够观察到 AgentScope 在处理**多层次角色建模**方面的表现。

## （1）架构设计与核心组件

本案例的系统设计遵循了分层解耦的原则，将游戏逻辑划分为三个独立的层次，每个层次都映射了 AgentScope 的一个或多个核心组件：

- **游戏控制层 (Game Control Layer)**：由一个 `ThreeKingdomsWerewolfGame` 类作为游戏的主控制器，负责维护全局状态（如玩家存活列表、当前游戏阶段）、推进游戏流程（调用夜晚阶段、白天阶段）以及裁定胜负。
- **智能体交互层 (Agent Interaction Layer)**：完全由 `MsgHub` 驱动。所有智能体间的通信，无论是狼人间的秘密协商，还是白天的公开辩论，都通过消息中心进行路由和分发。
- **角色建模层 (Role Modeling Layer)**：每个玩家都是一个基于 `DialogAgent` 的实例。我们通过精心设计的系统提示词，为每个智能体注入了“游戏角色”和“三国人格”的双重身份。

## （2）消息驱动的游戏流程

本案例最核心的设计是以**消息驱动**代替**状态机**来管理游戏流程。在传统实现中，游戏阶段的转换通常由一个中心化的状态机（State Machine）控制。而在 AgentScope 的范式下，游戏流程被自然地建模为一系列定义好的消息交互模式。

例如，狼人阶段的实现，并非一个简单的函数调用，而是通过 `MsgHub` 动态创建一个临时的、仅包含狼人玩家的私密通信频道：

```python
async def werewolf_phase(self, round_num: int):
    """狼人阶段 - 展示消息驱动的协作模式"""
    if not self.werewolves:
        return None
        
    # 通过消息中心建立狼人专属通信频道
    async with MsgHub(
        self.werewolves,
        enable_auto_broadcast=True,
        announcement=await self.moderator.announce(
            f"狼人们，请讨论今晚的击杀目标。存活玩家：{format_player_list(self.alive_players)}"
        ),
    ) as werewolves_hub:
        # 讨论阶段：狼人通过消息交换策略
        for _ in range(MAX_DISCUSSION_ROUND):
            for wolf in self.werewolves:
                await wolf(structured_model=DiscussionModelCN)
        
        # 投票阶段：收集并统计狼人的击杀决策
        werewolves_hub.set_auto_broadcast(False)
        kill_votes = await fanout_pipeline(
            self.werewolves,
            msg=await self.moderator.announce("请选择击杀目标"),
            structured_model=WerewolfKillModelCN,
            enable_gather=False,
        )
```

这种设计的优势在于，游戏逻辑被清晰地表达为“在特定上下文中，以何种模式进行消息交换”，而不是一连串僵硬的状态转换。白天讨论（全员广播）、预言家查验（点对点请求）等阶段也都遵循同样的设计范式

## （3）用结构化输出约束游戏规则

狼人杀游戏的一个关键挑战是如何确保智能体的行为符合游戏规则。AgentScope 的**结构化输出机制**为这个问题提供了解决方案。我们为不同的游戏行为定义了严格的数据模型：

```python
class DiscussionModelCN(BaseModel):
    """讨论阶段的输出格式"""
    reach_agreement: bool = Field(
        description="是否已达成一致意见",
        default=False
    )
    confidence_level: int = Field(
        description="对当前推理的信心程度(1-10)",
        ge=1, le=10,
        default=5
    )
    key_evidence: Optional[str] = Field(
        description="支持你观点的关键证据",
        default=None
    )

class WitchActionModelCN(BaseModel):
    """女巫行动的输出格式"""
    use_antidote: bool = Field(description="是否使用解药")
    use_poison: bool = Field(description="是否使用毒药")
    target_name: Optional[str] = Field(description="毒药目标玩家姓名")
```

通过这种方式，我们不仅确保了智能体输出的**格式一致性**，更重要的是实现了**游戏规则的自动化约束**。例如，女巫智能体无法同时对同一目标使用解药和毒药，预言家每晚只能查验一名玩家，这些约束都通过数据模型的字段定义和验证逻辑自动执行。

## （4）角色建模的双重挑战

在这个案例中，最有趣的技术挑战是如何让智能体同时扮演好两个层面的角色：**游戏功能角色**（狼人、预言家等）和**文化人格角色**（刘备、曹操等）。我们通过提示词工程来解决这个问题：

```python
def get_role_prompt(role: str, character: str) -> str:
    """获取角色提示词 - 融合游戏规则与人物性格"""
    base_prompt = f"""你是{character}，在这场三国狼人杀游戏中扮演{role}。

重要规则：
1. 你只能通过对话和推理参与游戏
2. 不要尝试调用任何外部工具或函数
3. 严格按照要求的JSON格式回复

角色特点：
"""
    
    if role == "狼人":
        return base_prompt + f"""
- 你是狼人阵营，目标是消灭所有好人
- 夜晚可以与其他狼人协商击杀目标
- 白天要隐藏身份，误导好人
- 以{character}的性格说话和行动
"""
```

这种设计让我们观察到了一个有趣的现象：不同的三国人物在扮演相同游戏角色时，会表现出截然不同的策略和话语风格。例如，扮演狼人的"曹操"可能会表现得更加狡猾和善于伪装，而扮演狼人的"张飞"则可能显得更加直接和冲动。

## (5)并发处理与容错机制

AgentScope 的异步架构在这个多智能体游戏中发挥了重要作用。游戏中经常出现需要**同时收集多个智能体决策**的场景，比如投票阶段：

```python
# 并行收集所有玩家的投票决策
vote_msgs = await fanout_pipeline(
    self.alive_players,
    await self.moderator.announce("请投票选择要淘汰的玩家"),
    structured_model=get_vote_model_cn(self.alive_players),
    enable_gather=False,
)
```

`fanout_pipeline` 允许我们并行地向所有智能体发送相同的消息，并异步收集它们的响应。这不仅提高了游戏的执行效率，更重要的是模拟了真实狼人杀游戏中"同时投票"的场景。同时，我们在关键环节加入了容错处理：

```python
try:
    response = await wolf(
        "请分析当前局势并表达你的观点。",
        structured_model=DiscussionModelCN
    )
except Exception as e:
    print(f"⚠️ {wolf.name} 讨论时出错: {e}")
    # 创建默认响应，确保游戏继续进行
    default_response = DiscussionModelCN(
        reach_agreement=False,
        confidence_level=5,
        key_evidence="暂时无法分析"
    )
```

这种设计确保了即使某个智能体出现异常，整个游戏流程也能继续进行。

## （6）案例输出与总结

为了更直观地感受 AgentScope 的运行机制，以下是一段截取自游戏夜晚阶段的真实运行日志，展示了扮演“孙权”和“周瑜”的两个狼人智能体进行秘密协商并执行击杀的过程。

```
🎮 欢迎来到三国狼人杀！

=== 游戏初始化 ===
游戏主持人: 📢 【孙权】你在这场三国狼人杀中扮演狼人，你的角色是孙权。夜晚可以击杀一名玩家
游戏主持人: 📢 【周瑜】你在这场三国狼人杀中扮演狼人，你的角色是周瑜。夜晚可以击杀一名玩家
...

游戏主持人: 📢 三国狼人杀游戏开始！参与者：孙权、周瑜、曹操、张飞、司马懿、赵云
✅ 游戏设置完成，共6名玩家

=== 第1轮游戏 ===
🌙 第1夜降临，天黑请闭眼...

【狼人阶段】
游戏主持人: 📢 🐺 狼人请睁眼，选择今晚要击杀的目标...
游戏主持人: 📢 狼人们，请讨论今晚的击杀目标。存活玩家：孙权、周瑜、曹操、张飞、司马懿、赵云

孙权: 今晚我们应该除掉周瑜，此人智谋过人，对我们威胁很大。
周瑜: 孙权，你言之有理。但周瑜虽智，却未必是今晚的最大威胁。曹操势力庞大，若不尽早除去，恐对我们不利。
孙权: 曹操的确是个威胁，但周瑜若活着，他能够识破我们的计谋。不如先解决眼前的隐患。
周瑜: 孙权，你的顾虑不无道理。但曹操若与我们为敌，他可以联合其他势力对我们构成更大的威胁。
孙权: 你说的也有道理，曹操的联合确实麻烦。那我们就先对付曹操吧。
周瑜: 很好，孙权。曹操才是我们今晚首要的目标。

游戏主持人: 📢 请选择击杀目标
孙权: 我同意，曹操必须被除掉。
周瑜: 我同意，曹操是我们今晚要解决的目标。

【预言家阶段】
游戏主持人: 📢 🔮 预言家请睁眼，选择要查验的玩家...
曹操: 我要查验孙权。
游戏主持人: 📢 查验结果：孙权是狼人

【女巫阶段】
游戏主持人: 📢 🧙‍♀️ 女巫请睁眼...
游戏主持人: 📢 今晚曹操被狼人击杀
张飞: 我昨晚使用了解药救了曹操，现在解药已经用掉了。
游戏主持人: 📢 你使用解药救了曹操

游戏主持人: 📢 昨夜平安无事，无人死亡。

【白天讨论阶段】
游戏主持人: 📢 ☀️ 第1天天亮了，请大家睁眼...
游戏主持人: 📢 现在开始自由讨论。存活玩家：孙权、周瑜、曹操、张飞、司马懿、赵云

孙权: 诸位，曹操势力庞大，对我们都是潜在的威胁。今晚我建议我们集中力量对付他。
周瑜: 孙权所言极是，曹操不仅自身强大，还可能与其他玩家结盟，对我们构成更大的威胁。
曹操: 我昨晚查验了孙权，本以为他是好人，但游戏主持人给出的结果却是狼人。这说明有狼人在说谎。
张飞: 我昨晚确实救了曹操，说明他是被狼人袭击的。但曹操查验孙权的结果令人怀疑。
司马懿: 曹操的查验结果和张飞的救人行动似乎存在矛盾，我们需要更多的信息来判断谁是狼人。
赵云: 情况确实复杂，我们需要仔细分析各方的发言。

【投票阶段】
游戏主持人: 📢 请投票选择要淘汰的玩家

孙权: 曹操的威胁依然很大，我坚持认为应该投票给他。
周瑜: 基于昨晚的情况，我认为我们应该先投票给曹操，他的威胁最大。
曹操: 我选择投票给孙权。根据游戏主持人的反馈，孙权确实是狼人。
张飞: 我坚持昨晚救了曹操的事实，但孙权被查出是狼人这一点让我感到困惑。
司马懿: 我们需要更多的信息来判断谁是狼人。

[游戏继续...]
```
# 完整代码

## 📁 文件说明

- `main_cn.py` - 主要游戏逻辑和控制器

- `prompt_cn.py` - 中文提示词管理

- `game_roles.py` - 游戏角色定义和配置

- `structured_output_cn.py` - 结构化输出模型定义

- `utils_cn.py` - 游戏工具函数和辅助方法

## utils_cn.py

### 导入部分
```python
import asyncio
import random
from typing import List, Dict, Optional, Any
from collections import Counter

from agentscope.agent import AgentBase
from agentscope.message import Msg
```
**import asyncio**：导入 Python 的异步库。这个文件里虽然没直接用到 asyncio 的函数，但导入了备用（handle_interrupt 函数签名暗示可能用于异步中断处理）。

**import random**：随机数库，用来随机选名字。

**from typing import List, Dict, Optional, Any**：这是 Python 的"类型标注"工具。它不影响代码运行，纯粹是给人看的"注释"，告诉你"这个变量应该是什么类型"。

- List[str] = 一个列表，里面装的是字符串。比如 ["刘备", "关羽"]
- Dict[str, str] = 一个字典，键和值都是字符串。比如 {"诸葛亮": "预言家"}
- Optional[str] = 可能是字符串，也可能是 None（就是"空"，什么都没有）
- Any = 任何类型都行，我不限制

**from collections import Counter**：Counter 是一个"计数器"。你给它一堆东西，它自动帮你数每个东西出现了几次。比如 Counter(["曹操", "曹操", "刘备"]) 会得到 {"曹操": 2, "刘备": 1}。

**from agentscope.agent import AgentBase**：从 AgentScope 框架导入"Agent 基类"。基类就是一个"模板"，所有 Agent 都从它继承。就像"动物"是"猫"和"狗"的基类一样。

**from agentscope.message import Msg**：导入消息类。Agent 之间传递的每条消息都是一个 Msg 对象。

### 游戏常量
```python
MAX_GAME_ROUND = 10
MAX_DISCUSSION_ROUND = 3
CHINESE_NAMES = [
    "刘备", "关羽", "张飞", "诸葛亮", "赵云",
    "曹操", "司马懿", "典韦", "许褚", "夏侯惇", 
    "孙权", "周瑜", "陆逊", "甘宁", "太史慈",
    "吕布", "貂蝉", "董卓", "袁绍", "袁术"
]
```
全大写的变量名是 Python 的惯例，表示"常量"——理论上不应该被修改的值。MAX_GAME_ROUND = 10 意思是游戏最多打10轮，防止无限循环。MAX_DISCUSSION_ROUND = 3 是每个讨论阶段最多讨论3轮。

CHINESE_NAMES 是一个列表（list），用方括号 [] 包裹，里面用逗号分隔每个元素。
### 函数get_chinese_name
```python
def get_chinese_name(character: str = None) -> str:
    """获取中文角色名"""
    if character and character in CHINESE_NAMES:
        return character
    return random.choice(CHINESE_NAMES)
```
**def get_chinese_name(character: str = None) -> str:**
- def = 定义一个函数（function）
- get_chinese_name = 函数名
- character: str = None = 参数。character 是参数名，: str 是类型标注（说明期望传入字符串），= None 是默认值（如果不传这个参数，它就是 None）
- -> str = 返回值类型标注，表示这个函数返回一个字符串

**if character and character in CHINESE_NAMES:**
这行有两个判断用 and 连接：
- character：检查 character 不是 None 也不是空字符串。在 Python 里，None、空字符串、0、空列表都算"假"（False）
- character in CHINESE_NAMES：检查这个名字是否在列表里。in 是 Python 的成员检查运算符
两个条件都为真，才执行 return character（直接返回传入的名字）。

**return random.choice(CHINESE_NAMES)**
如果上面的条件不满足（没传名字，或者传了一个不在列表里的名字），就从列表中随机选一个。random.choice() 从一个列表中随机取一个元素。
### 函数format_player_list

```python
def format_player_list(players: List[AgentBase], show_roles: bool = False) -> str:
    """格式化玩家列表为中文显示"""
    if not players:
        return "无玩家"
    
    if show_roles:
        return "、".join([f"{p.name}({getattr(p, 'role', '未知')})" for p in players])
    else:
        return "、".join([p.name for p in players])
```
这个函数把玩家列表变成一个好读的字符串，比如 "刘备、关羽、诸葛亮"。

**players: List[AgentBase]**：参数是一个 Agent 对象的列表。

**show_roles: bool = False**：布尔参数，默认不显示角色。

**if not players:**：如果列表为空（没有任何玩家），返回"无玩家"。空列表在 Python 里是"假"。
**"、".join([...])**：这是字符串的拼接方法。join 把列表里的所有元素用一个分隔符连起来。比如 "、".join(["刘备", "关羽"]) 得到 "刘备、关羽"。

**[p.name for p in players]**：这叫**列表推导式**（list comprehension），是 Python 里非常常用的语法。它的意思是"对 players 里的每个 p，取出 p.name，组成一个新列表"。等价于：
```python
result = []
for p in players:
    result.append(p.name)
```

**f"{p.name}({getattr(p, 'role', '未知')})"**：

- f"..." 是 **f-string**（格式化字符串），花括号 {} 里的内容会被替换成变量的值
- getattr(p, 'role', '未知') 是 Python 内置函数，意思是"尝试获取 p 的 role 属性，如果 p 没有这个属性，就返回 '未知'"。这是一种安全取值的方式，避免程序因为属性不存在而崩溃

### 函数majority_vote_cn
```python
def majority_vote_cn(votes: Dict[str, str]) -> tuple[str, int]:
    """中文版多数投票统计"""
    if not votes:
        return "无人", 0
    
    vote_counts = Counter(votes.values())
    most_voted = vote_counts.most_common(1)[0]
    
    return most_voted[0], most_voted[1]
```

**votes: Dict[str, str]**：输入是一个字典，键是投票人名字，值是被投的人名字。比如 {"刘备": "曹操", "关羽": "曹操", "张飞": "诸葛亮"}。

**-> tuple[str, int]**：返回一个元组（tuple），第一个元素是字符串（得票最多的人），第二个是整数（票数）。元组就是用圆括号包裹的一组值，比如 ("曹操", 2)。

**Counter(votes.values())**：votes.values() 取出字典所有的"值"（就是被投的人），然后 Counter 数每个人被投了几次。上面的例子会得到 Counter({"曹操": 2, "诸葛亮": 1})。

**vote_counts.most_common(1)**：取出出现次数最多的1个，返回格式是 [("曹操", 2)]（一个列表，里面有一个元组）。

**[0]**：取列表的第一个元素，得到 ("曹操", 2)。

**most_voted[0], most_voted[1]**：元组用下标取值，[0] 是第一个（名字），[1] 是第二个（票数）。

### 函数 check_winning_cn

```python
def check_winning_cn(alive_players: List[AgentBase], roles: Dict[str, str]) -> Optional[str]:
    """检查中文版游戏胜利条件"""
    alive_roles = [roles.get(p.name, "村民") for p in alive_players]
    werewolf_count = alive_roles.count("狼人")
    villager_count = len(alive_roles) - werewolf_count
    
    if werewolf_count == 0:
        return "好人阵营胜利！所有狼人已被淘汰！"
    elif werewolf_count >= villager_count:
        return "狼人阵营胜利！狼人数量已达到或超过好人！"
    
    return None
```
**Optional[str]**：返回值可能是字符串（有人赢了），也可能是 None（还没分出胜负）。

**roles.get(p.name, "村民")**：字典的 .get() 方法，安全取值。如果 p.name 在 roles 字典里，返回对应角色；如果不在，返回默认值 "村民"。比直接写 roles[p.name] 安全，后者在键不存在时会报错崩溃。

**alive_roles.count("狼人")**：列表的 .count() 方法，数列表里某个元素出现了几次。

**len(alive_roles)**：列表长度，就是存活玩家总数。总数减去狼人数就是好人数。

**胜利条件判断**：狼人为0→好人赢；狼人数≥好人数→狼人赢；否则返回 None 表示游戏继续。

### 函数 analyze_speech_pattern
```python
def analyze_speech_pattern(speech: str) -> Dict[str, Any]:
    """分析发言模式（中文优化）"""
    analysis = {
        "word_count": len(speech),
        "confidence_keywords": 0,
        "doubt_keywords": 0,
        "emotion_score": 0
    }
    
    confidence_words = ["确定", "肯定", "一定", "绝对", "必须", "显然"]
    doubt_words = ["可能", "也许", "或许", "怀疑", "不确定", "感觉"]
    
    for word in confidence_words:
        analysis["confidence_keywords"] += speech.count(word)
    
    for word in doubt_words:
        analysis["doubt_keywords"] += speech.count(word)
    
    positive_words = ["好", "棒", "赞", "支持", "同意"]
    negative_words = ["坏", "差", "反对", "不行", "错误"]
    
    for word in positive_words:
        analysis["emotion_score"] += speech.count(word)
    
    for word in negative_words:
        analysis["emotion_score"] -= speech.count(word)
    
    return analysis
```
这个函数分析一段发言的"语气"。它数发言里出现了多少个"自信词"（确定、肯定……）和"犹豫词"（可能、也许……），算出一个情感分数。

**analysis = {...}**：创建一个字典，初始值都是0。

**analysis["confidence_keywords"] += speech.count(word)**：+= 是"累加"。speech.count(word) 数这段发言里某个词出现了几次，然后加到计数器上。

这个函数在当前游戏里其实没被调用，是一个预留的扩展功能。

### 类 GameModerator(重点)
```python
class GameModerator(AgentBase):
    """中文版游戏主持人"""
    
    def __init__(self) -> None:
        super().__init__()
        self.name = "游戏主持人"
        self.game_log: List[str] = []
```
**class GameModerator(AgentBase):**

定义一个类（class），括号里的 AgentBase 表示"继承"。继承的意思是：GameModerator 自动拥有 AgentBase 的所有功能（属性和方法），然后可以在此基础上添加自己的东西。
就像"电动车"继承"车"——电动车自动有轮子、有方向盘（从"车"继承来的），然后自己多了个电池和电机。

**def __init__(self) -> None:**

__init__ 是 Python 类的"构造方法"，在你创建对象时自动调用。self 代表"这个对象自己"。
**super().__init__()**：调用父类 AgentBase 的构造方法。必须先执行父类的初始化，才能用父类的功能。就像盖房子，必须先打地基（父类初始化），再在上面盖房间（子类初始化）。
**self.name = "游戏主持人"**：给这个对象设置一个 name 属性。
**self.game_log: List[str] = []**：创建一个空列表，用来记录所有公告历史。: List[str] 是类型标注。

#### announce 方法——异步方法
```python
    async def announce(self, content: str) -> Msg:
        """发布游戏公告"""
        msg = Msg(
            name=self.name,
            content=f"📢 {content}",
            role="system"
        )
        self.game_log.append(content)
        await self.print(msg)
        return msg
```
**async def announce(self, content: str) -> Msg:**

这是你的第一个**异步函数**。async def 和普通 def 的区别：
- 普通函数：调用后立即执行，执行完才把结果还给你。就像你去餐厅点餐，站在柜台前死等，厨房做完你才走。
- 异步函数：调用后不会立即执行函数体，而是返回一个"协程对象"（coroutine）。你必须用 await 来"等待"它执行完。就像你点了餐拿了号码牌，可以先去玩手机（做别的事），等叫号了再去取。
**为什么要用异步？** 因为这个游戏里有6个 AI 玩家，每个玩家"思考"（调 LLM API）都需要几秒钟。如果是同步的，曹操想完了关羽才能想，6个人串行等待。用异步，可以在等待一个 LLM 回复的同时，让另一个 LLM 也开始处理，大大提高效率。

**Msg(name=self.name, content=f"📢 {content}", role="system")**

创建一个消息对象。Msg 是 AgentScope 定义的消息格式，有三个关键属性：
- name：发送者名字
- content：消息内容
- role：角色标记。"system" 表示这是系统/主持人消息，不是玩家说的话。LLM 会区别对待不同 role 的消息——system 消息被当作"规则/指令"，user 消息被当作"用户输入"，assistant 消息被当作"自己之前说的话"

**self.game_log.append(content)**：把公告内容追加到历史记录列表里。.append() 是列表方法，在末尾添加一个元素。

**await self.print(msg)**

await 是异步编程的关键字，意思是"等待这个异步操作完成"。self.print(msg) 是 AgentBase 提供的方法，用来在控制台打印消息。因为它被定义为异步方法，所以调用时必须加 await。
**规则：调用 async def 定义的函数时，前面必须加 await。不加的话，函数根本不会执行，只会返回一个协程对象。**

#### 其他公告方法
```python
    async def night_announcement(self, round_num: int) -> Msg:
        """夜晚阶段公告"""
        content = f"🌙 第{round_num}夜降临，天黑请闭眼..."
        return await self.announce(content)
```
这些方法都是 announce 的"快捷方式"，只是预设了不同的文案。注意 return await self.announce(content)——因为 announce 是异步方法，调用时必须 await，然后把它返回的 Msg 对象再返回给调用者。

**return await xxx vs return xxx 的区别**：如果 xxx 是异步函数，你不 await 就直接 return，调用者拿到的是一个"未完成的协程"而不是实际结果。加了 await，就是等它执行完，拿到真正的 Msg 对象再返回。

### 函数 format_player_list_str

```python
def format_player_list_str(players: List[str]) -> str:
    """格式化玩家姓名列表"""
    if not players:
        return "无人"
    return "、".join(players)
```

简单函数，把名字列表用顿号连接。和前面的 format_player_list 区别是：这个接收字符串列表（名字），那个接收 Agent 对象列表。

### 函数 calculate_suspicion_score

```python
def calculate_suspicion_score(player_name: str, game_history: List[Dict]) -> float:
    """计算玩家可疑度分数"""
    score = 0.0
    
    for event in game_history:
        if event.get("type") == "vote" and event.get("target") == player_name:
            score += 0.3
        elif event.get("type") == "accusation" and event.get("target") == player_name:
            score += 0.2
        elif event.get("type") == "defense" and event.get("player") == player_name:
            score -= 0.1
    
    return min(max(score, 0.0), 1.0)
```

根据游戏历史事件计算某人的"可疑度"。被人投票+0.3，被人指控+0.2，自己辩护-0.1。
**min(max(score, 0.0), 1.0)**：把分数限制在 0 到 1 之间。max(score, 0.0) 确保不低于0，min(..., 1.0) 确保不超过1。这叫"钳制"（clamp）。
这个函数在当前代码里也没被实际调用，是预留扩展。

### 函数 handle_interrupt

```python
async def handle_interrupt(*args: Any, **kwargs: Any) -> Msg:
    """处理游戏中断"""
    return Msg(
        name="系统",
        content="游戏被中断",
        role="system"
    )
```

***args: Any, **kwargs: Any**：这是 Python 的"万能参数"写法。

- *args：接收任意数量的位置参数，打包成一个元组。比如 handle_interrupt(1, 2, 3) 时，args = (1, 2, 3)
- **kwargs：接收任意数量的关键字参数，打包成一个字典。比如 handle_interrupt(name="test") 时，kwargs = {"name": "test"}

这种写法的意思是"不管传什么参数进来，我都不关心，统一返回一条中断消息"。

##  game_roles.py（角色定义）

这个文件没有任何异步代码，纯粹是数据定义和查询方法，但有一个重要的 Python 概念：**类方法（classmethod）**。

#### 导入

```python
from typing import Dict, List
```

只导入了类型标注工具，说明这个文件只做数据管理，不涉及 Agent 交互。

#### 类 GameRoles

```python
class GameRoles:
    """游戏角色管理类"""
```

注意这里括号里**没有**父类（对比 GameModerator(AgentBase)）。没有继承任何类，就是一个独立的"数据容器"。

#### 类属性 ROLES

```python
    ROLES = {
        "狼人": {
            "description": "狼人",
            "ability": "夜晚可以击杀一名玩家",
            "win_condition": "消灭所有好人或与好人数量相等",
            "team": "狼人阵营"
        },
        "预言家": {
            "description": "预言家",
            "ability": "每晚可以查验一名玩家的身份",
            ...
        },
        ...
    }
```

这是一个**嵌套字典**——字典里面套字典。外层字典的键是角色名（"狼人"、"预言家"……），值是一个小字典，包含该角色的描述、技能、胜利条件、阵营。

你可以把它想象成一张 Excel 表：

|角色|description|ability|win_condition|team|
|---|---|---|---|---|
|狼人|狼人|夜晚可以击杀一名玩家|消灭所有好人...|狼人阵营|
|预言家|预言家|每晚可以查验...|消灭所有狼人|好人阵营|

访问方式：GameRoles.ROLES["狼人"]["ability"] → "夜晚可以击杀一名玩家"

#### 类属性 CHARACTER_TRAITS

```python
    CHARACTER_TRAITS = {
        "刘备": "仁德宽厚，善于团结众人，说话温和有礼",
        "关羽": "忠义刚烈，言辞直接，重情重义",
        ...
    }
```

简单字典，键是三国人物名，值是性格描述。这些描述会被嵌入到 prompt 里，让 LLM 扮演不同性格的角色。

#### 类方法 get_role_desc

```python
    @classmethod
    def get_role_desc(cls, role: str) -> str:
        """获取角色描述"""
        return cls.ROLES.get(role, {}).get("description", "未知角色")
```

**@classmethod**：这是一个**装饰器**（decorator）。装饰器就是在函数定义上面加一个 @xxx，给函数附加额外功能。

@classmethod 的作用：把这个方法变成"类方法"。区别是什么？

- 普通方法：第一个参数是 self（代表一个具体对象）。你必须先创建一个对象才能调用。比如 moderator = GameModerator(); moderator.announce(...)
- 类方法：第一个参数是 cls（代表类本身）。你不需要创建对象，直接用类名调用。比如 GameRoles.get_role_desc("狼人")

为什么这里用类方法？因为 ROLES 数据是属于"整个类"的，不需要创建具体对象就能查询。就像"查字典"不需要先"造一本字典"——字典就在那里，你直接翻就行。

**cls.ROLES.get(role, {})**：

- cls.ROLES：通过 cls 访问类属性 ROLES
- .get(role, {})：尝试取 role 对应的值。如果 role 不存在（比如传了个"忍者"），返回空字典 {}，而不是报错

**.get("description", "未知角色")**：在拿到的小字典里取 "description"。如果取不到（比如空字典里没有这个键），返回 "未知角色"。

这种**链式 .get()** 是一种防御性编程——无论传入什么奇怪的角色名，程序都不会崩溃，只会返回"未知角色"。

#### 其他类方法

```python
    @classmethod
    def get_role_ability(cls, role: str) -> str:
        return cls.ROLES.get(role, {}).get("ability", "无特殊技能")

    @classmethod
    def get_character_trait(cls, character: str) -> str:
        return cls.CHARACTER_TRAITS.get(character, "性格温和，说话得体")

    @classmethod
    def is_werewolf(cls, role: str) -> bool:
        return role == "狼人"

    @classmethod
    def is_villager_team(cls, role: str) -> bool:
        return cls.ROLES.get(role, {}).get("team") == "好人阵营"
```

都是同样的模式，不重复解释了。is_werewolf 最简单——直接判断传入的字符串是否等于 "狼人"，返回 True 或 False。

#### 类方法 get_standard_setup

```python
    @classmethod
    def get_standard_setup(cls, player_count: int) -> List[str]:
        """获取标准角色配置"""
        if player_count == 6:
            return ["狼人", "狼人", "预言家", "女巫", "村民", "村民"]
        elif player_count == 8:
            return ["狼人", "狼人", "狼人", "预言家", "女巫", "猎人", "村民", "村民"]
        elif player_count == 9:
            return ["狼人", "狼人", "狼人", "预言家", "女巫", "猎人", "守护者", "村民", "村民"]
        else:
            werewolf_count = max(1, player_count // 3)
            roles = ["狼人"] * werewolf_count
            
            remaining = player_count - werewolf_count
            if remaining >= 1:
                roles.append("预言家")
                remaining -= 1
            if remaining >= 1:
                roles.append("女巫")
                remaining -= 1
            if remaining >= 1:
                roles.append("猎人")
                remaining -= 1
            
            roles.extend(["村民"] * remaining)
            
            return roles
```

根据玩家人数返回角色分配方案。6人、8人、9人有预设方案，其他人数走通用逻辑。

**player_count // 3**：// 是**整数除法**（地板除）。7 // 3 = 2（不是2.33，直接砍掉小数部分）。

**max(1, player_count // 3)**：至少保证有1个狼人。

**["狼人"] * werewolf_count**：列表乘法！["狼人"] * 3 得到 ["狼人", "狼人", "狼人"]。把一个列表重复N次。

**roles.append("预言家")**：在列表末尾添加一个元素。

**remaining -= 1**：-= 是"自减"，等价于 remaining = remaining - 1。

**roles.extend(["村民"] * remaining)**：.extend() 和 .append() 的区别——append 是把整个东西作为一个元素加进去，extend 是把一个列表里的每个元素分别加进去。比如：

- [1,2].append([3,4]) → [1, 2, [3, 4]]（嵌套了）
- [1,2].extend([3,4]) → [1, 2, 3, 4]（展开了）
## prompt_cn.py
这个文件只有一个类、一个方法，但涉及一个重要语法：**多行 f-string 和字符串拼接**。

```python
class ChinesePrompts:
    """中文提示词管理类"""
    
    @staticmethod
    def get_role_prompt(role: str, character: str) -> str:
        """获取角色提示词"""
```

**@staticmethod**：又一个装饰器。和 @classmethod 的区别：

- @classmethod：第一个参数是 cls（类本身），可以访问类属性
- @staticmethod：**没有**额外的第一个参数，就是一个"挂在类下面的普通函数"。不能访问 cls 或 self

为什么用 staticmethod？因为这个函数不需要访问类的任何属性，它只是根据传入的参数生成文本。放在类里面只是为了代码组织（把相关的函数归到一起），本质上和写在类外面的普通函数没区别。

### 函数体

```python
        base_prompt = f"""你是{character}，在这场三国狼人杀游戏中扮演{role}。

请严格按照以下JSON格式回复，不要添加任何其他文字：
{{
    "reach_agreement": true/false,
    "confidence_level": 1-10的数字,
    "key_evidence": "你的证据或观点"
}}

角色特点：
"""
```

**f"""..."""**：这是**多行 f-string**。三个引号 """ 表示字符串可以跨多行。普通字符串用单引号或双引号，只能写一行；三引号可以写一大段。

**{character} 和 {role}**：f-string 里的花括号会被替换成变量值。如果 character="诸葛亮"，role="预言家"，那第一行就变成"你是诸葛亮，在这场三国狼人杀游戏中扮演预言家。"

**{{ 和 }}**：注意这里是**双花括号**！在 f-string 里，单个花括号 {} 有特殊含义（变量替换）。如果你想在最终文本里显示一个真正的花括号字符（JSON 格式需要花括号），就必须写两个 {{，Python 会把它转义成一个 {。

所以最终生成的文本里，{{ 变成 {，}} 变成 }，而 {character} 变成 "诸葛亮"。

### 条件分支

```python
        if role == "狼人":
            return base_prompt + f"""
- 你是狼人阵营，目标是消灭所有好人
- 夜晚可以与其他狼人协商击杀目标
- 白天要隐藏身份，误导好人
- 以{character}的性格说话和行动
"""
        elif role == "预言家":
            return base_prompt + f"""
- 你是好人阵营的预言家，目标是找出所有狼人
...
"""
```

**base_prompt + f"""..."""**：字符串拼接。用 + 把基础提示词和角色专属提示词连在一起。

**if / elif / else 结构**：根据 role 的值选择不同的提示词模板。elif 是 "else if" 的缩写。如果 role 是"狼人"走第一个分支，是"预言家"走第二个，都不是就走最后的 else（村民）。

这个函数的返回值就是一段完整的"角色说明书"，最终会作为 sys_prompt 传给 ReActAgent，LLM 读了这段文字后就会按这个角色来"表演"。

## structured_output_cn.py（结构化输出模型）

这个文件是整个项目里**语法最 tricky** 的一个，涉及 Pydantic、动态类生成、Literal 类型。我慢慢拆。

### 导入

```python
from typing import Literal, Optional, List
from pydantic import BaseModel, Field
from agentscope.agent import AgentBase
```

**Literal**：类型标注工具，表示"只能是这几个值中的一个"。比如 Literal["A", "B"] 表示只能是字符串 "A" 或 "B"，不能是别的。

**pydantic**：一个第三方库，专门用来做"数据验证"。你定义一个模板（BaseModel），它帮你检查数据是否符合要求——字段名对不对、类型对不对、数值范围对不对。

**BaseModel**：Pydantic 的基础类，你继承它来定义自己的"表单模板"。

**Field**：用来给每个字段附加额外信息（描述、范围限制等）。

### 类 DiscussionModelCN

```python
class DiscussionModelCN(BaseModel):
    """中文版讨论输出格式"""
    
    reach_agreement: bool = Field(
        description="是否已达成一致意见",
    )
    confidence_level: int = Field(
        description="对当前推理的信心程度(1-10)",
        ge=1, le=10
    )
    key_evidence: Optional[str] = Field(
        description="支持你观点的关键证据",
        default=None
    )
```

这个类定义了"讨论时 AI 必须按什么格式回答"。

**reach_agreement: bool**：定义一个字段，类型是 bool（布尔值，True 或 False）。AI 必须回答"是否达成一致"。

**Field(description="...", ge=1, le=10)**：

- description：字段的说明文字。AgentScope 会把这个说明转成 prompt 的一部分，告诉 LLM "这个字段应该填什么"
- ge=1：greater than or equal，最小值为1
- le=10：less than or equal，最大值为10
- 如果 LLM 返回了 confidence_level=15，Pydantic 会自动报错拒绝

**Optional[str] + default=None**：这个字段是可选的。AI 可以不填，不填就是 None。

**这个类最终怎么被用？** 当代码写 await wolf(structured_model=DiscussionModelCN) 时，AgentScope 会：

1. 把这个 Pydantic 模型转成一段 prompt 指令，告诉 LLM "你必须按这个 JSON 格式回答"
2. 把 LLM 的回复尝试解析成这个格式
3. 如果解析成功，返回一个结构化的对象；如果失败，可以重试或报错

### 函数 get_vote_model_cn——最难的语法

```python
def get_vote_model_cn(agents: list[AgentBase]) -> type[BaseModel]:
    """获取中文版投票模型"""
    
    class VoteModelCN(BaseModel):
        """中文版投票输出格式"""
        
        vote: Literal[tuple(_.name for _ in agents)] = Field(
            description="你要投票淘汰的玩家姓名",
        )
        reason: str = Field(
            description="投票理由，简要说明为什么选择此人",
        )
        suspicion_level: int = Field(
            description="对被投票者的怀疑程度(1-10)",
            ge=1, le=10
        )
    
    return VoteModelCN
```

这段代码有三个非常规的写法，我一个一个拆：

#### 难点1：函数里面定义类

```python
def get_vote_model_cn(agents):
    class VoteModelCN(BaseModel):  # 在函数内部定义了一个类！
        ...
    return VoteModelCN  # 把这个类本身作为返回值
```

Python 允许在函数内部定义类。为什么要这么做？因为**每次调用时，可选的玩家名字不同**。

第一轮6个人都活着，vote 可以是6个名字中的任意一个。第二轮死了一个人，vote 只能从5个里选。如果写死一个类，就没法动态改变可选范围。所以用函数"现场造一个类"出来。

**return VoteModelCN**：注意！返回的是**类本身**，不是一个对象。没有加括号 VoteModelCN()。返回类本身意味着调用者拿到的是一个"模板"，可以用它来创建对象或传给 AgentScope。

**-> type[BaseModel]**：返回值类型标注。type[BaseModel] 表示"返回的是一个类，这个类是 BaseModel 的子类"。

#### 难点2：Literal[tuple(_.name for _ in agents)]

这是整段代码里最复杂的一行。我从里往外拆：

**第一层：_.name for _ in agents**

这是一个**生成器表达式**（generator expression）。_ 是一个变量名（Python 惯例用 _ 表示"我不太关心这个变量叫什么"），遍历 agents 列表，取出每个 agent 的 name。

如果 agents 是 [诸葛亮Agent, 曹操Agent, 刘备Agent]，那这个生成器产出 "诸葛亮", "曹操", "刘备"。

**第二层：tuple(...)**

把生成器的结果转成元组：("诸葛亮", "曹操", "刘备")

**第三层：Literal[...]**

Literal 接收一组字面值，表示"只能是这些值中的一个"。所以：

```
vote: Literal[("诸葛亮", "曹操", "刘备")]
```

等价于：

```
vote: Literal["诸葛亮", "曹操", "刘备"]
```

意思是 vote 字段只能填 "诸葛亮"、"曹操"、"刘备" 中的一个。填别的就报错。

**为什么要用 tuple()？** 因为 Literal 的参数必须是直接列出的值（Literal["A", "B"]），不能直接传一个列表进去。tuple(生成器) 是一种把动态数据"展开"成 Literal 参数的技巧。实际上这里利用了 Python 在类定义时解析类型标注的机制。

#### 难点3：为什么用函数而不是固定类

对比一下：

```python
# 固定类（不行！因为名字写死了）
class VoteModelCN(BaseModel):
    vote: Literal["刘备", "关羽", "张飞", "诸葛亮", "赵云", "曹操"] = ...

# 动态生成（可以！每次根据存活玩家生成不同的类）
def get_vote_model_cn(agents):
    class VoteModelCN(BaseModel):
        vote: Literal[tuple(_.name for _ in agents)] = ...
    return VoteModelCN
```

游戏进行中玩家会死，每轮投票时存活名单不同，所以必须动态生成。

### 类 WitchActionModelCN

```python
class WitchActionModelCN(BaseModel):
    """中文版女巫行动模型"""
    
    use_antidote: bool = Field(
        description="是否使用解药救人",
        default=False
    )
    use_poison: bool = Field(
        description="是否使用毒药杀人", 
        default=False
    )
    target_name: Optional[str] = Field(
        description="目标玩家姓名（救人或毒杀的对象）",
        default=None
    )
    action_reason: Optional[str] = Field(
        description="行动理由",
        default=None
    )
```

女巫的行动表单。所有字段都有 default，意味着都是可选的。如果 LLM 什么都不填，默认就是"不用解药、不用毒药"。这是合理的设计——女巫可以选择不行动。

### 函数 get_seer_model_cn

```python
def get_seer_model_cn(agents: list[AgentBase]) -> type[BaseModel]:
	"""获取中文版预言家模型"""
    class SeerModelCN(BaseModel):
    """中文版预言家查验格式"""
        target: Literal[tuple(_.name for _ in agents)] = Field(
            description="要查验的玩家姓名",
        )
        check_reason: str = Field(
            description="查验此人的原因",
        )
        priority_level: int = Field(
            description="查验优先级(1-10)",
            ge=1, le=10
        )
    return SeerModelCN
```

和投票模型完全一样的模式——动态生成类，target 只能从存活玩家里选。

### 函数 get_hunter_model_cn

```python
def get_hunter_model_cn(agents: list[AgentBase]) -> type[BaseModel]:
	"""获取中文版猎人模型"""
    class HunterModelCN(BaseModel):
    """中文版猎人开枪格式"""
        shoot: bool = Field(
            description="是否使用开枪技能",
        )
        target: Optional[Literal[tuple(_.name for _ in agents)]] = Field(
            description="开枪目标玩家姓名",
            default=None
        )
        shoot_reason: Optional[str] = Field(
            description="开枪理由",
            default=None
        )
    return HunterModelCN
```

**Optional[Literal[...]]**：嵌套类型。意思是"要么是从玩家名字里选一个（Literal），要么是 None（Optional）"。对应逻辑：猎人可以选择不开枪（shoot=False, target=None），也可以选择开枪并指定目标。

### 类 WerewolfKillModelCN

```python
class WerewolfKillModelCN(BaseModel):
    target: str = Field(
        description="要击杀的玩家姓名",
    )
    kill_strategy: str = Field(
        description="击杀策略说明",
    )
    team_coordination: Optional[str] = Field(
        description="与狼队友的配合计划",
        default=None
    )
```

注意这里 target 是普通的 str，没有用 Literal 限制。这是一个设计上的小瑕疵——理论上应该也用 Literal 限制只能选存活玩家。但狼人的击杀目标不能是非狼人玩家，逻辑更复杂，所以作者偷懒用了 str，在 main_cn.py 里再做验证。

### 类 GameAnalysisModelCN

```python
class GameAnalysisModelCN(BaseModel):
    suspected_werewolves: List[str] = Field(
        description="怀疑的狼人名单",
        default_factory=list
    )
    ...
```

**default_factory=list**：注意这里不是 default=[]。这是 Pydantic 的一个重要规则——如果默认值是可变对象（列表、字典），必须用 default_factory 而不是 default。

为什么？因为 default=[] 会导致所有实例**共享同一个列表**（Python 的经典坑）。default_factory=list 的意思是"每次创建新实例时，调用 list() 生成一个全新的空列表"。

这个类在当前代码里也没被实际使用，是预留的"游戏分析"功能。
## main_cn.py

这个文件是整个游戏的"大脑"，所有异步操作和 AgentScope 交互都在这里。

### 导入部分

```python
import asyncio
import os
import random
import dashscope
from dotenv import load_dotenv
from typing import List, Dict, Optional
```

**import asyncio**：Python 异步编程的核心库。整个游戏的事件循环（event loop）由它驱动。
**import os**：操作系统接口，这里主要用来读环境变量。
**import dashscope**：阿里云 DashScope 的 SDK。虽然导入了，但代码里并没有直接调用它的函数——真正调 LLM 的是 AgentScope 的 DashScopeChatModel，它在内部使用 dashscope SDK。
**from dotenv import load_dotenv**：从 .env 文件加载环境变量。.env 文件是一个文本文件，里面写 DASHSCOPE_API_KEY=sk-xxxxx，load_dotenv() 会把它读进系统环境变量里，这样代码就能用 os.getenv("DASHSCOPE_API_KEY") 取到。

```python
load_dotenv()
api_key = os.getenv("DASHSCOPE_API_KEY")
```

**os.getenv("DASHSCOPE_API_KEY")**：读取环境变量。如果没设置，返回 None。

```python
from agentscope.agent import ReActAgent
from agentscope.model import DashScopeChatModel
from agentscope.pipeline import MsgHub, sequential_pipeline, fanout_pipeline
from agentscope.formatter import DashScopeMultiAgentFormatter
```

这四行是 AgentScope 的核心组件，前面已经介绍过。

```python
from prompt_cn import ChinesePrompts
from game_roles import GameRoles
from structured_output_cn import (
    DiscussionModelCN,
    get_vote_model_cn,
    WitchActionModelCN,
    get_seer_model_cn,
    get_hunter_model_cn,
    WerewolfKillModelCN
)
from utils_cn import (
    check_winning_cn,
    majority_vote_cn,
    get_chinese_name,
    format_player_list,
    GameModerator,
    MAX_GAME_ROUND,
    MAX_DISCUSSION_ROUND,
)
```

从其他文件导入需要的类和函数。from xxx import (a, b, c) 的括号写法是为了换行好看，和 from xxx import a, b, c 完全等价。

### 类 ThreeKingdomsWerewolfGame

```python
class ThreeKingdomsWerewolfGame:
    """三国狼人杀游戏主类"""
    
    def __init__(self):
        self.players: Dict[str, ReActAgent] = {}
        self.roles: Dict[str, str] = {}
        self.moderator = GameModerator()
        self.alive_players: List[ReActAgent] = []
        self.werewolves: List[ReActAgent] = []
        self.villagers: List[ReActAgent] = []
        self.seer: List[ReActAgent] = []
        self.witch: List[ReActAgent] = []
        self.hunter: List[ReActAgent] = []
        
        self.witch_has_antidote = True
        self.witch_has_poison = True
```

**self.players: Dict[str, ReActAgent] = {}**：一个字典，键是玩家名字（字符串），值是 ReActAgent 对象。比如 {"诸葛亮": <ReActAgent对象>, "曹操": <ReActAgent对象>}。

**self.roles: Dict[str, str] = {}**：记录每个玩家的游戏角色。比如 {"诸葛亮": "预言家", "曹操": "狼人"}。

**self.moderator = GameModerator()**：创建一个游戏主持人对象。注意这里有括号 ()，表示"调用构造方法，创建一个实例"。

**self.alive_players: List[ReActAgent] = []**：存活玩家列表。

**self.witch_has_antidote = True**：女巫的解药是否还在。用布尔值跟踪道具状态。

### 方法 create_player——异步 + AgentScope 核心

```python
    async def create_player(self, role: str, character: str) -> ReActAgent:
        """创建具有三国背景的玩家"""
        name = get_chinese_name(character)
        self.roles[name] = role
```

**async def**：异步方法。因为里面要调用异步操作（agent.observe），所以自身也必须定义为 async。

**name = get_chinese_name(character)**：调用前面讲的函数，获取名字。
**self.roles[name] = role**：在字典里添加一条记录。比如 self.roles["诸葛亮"] = "预言家"。

```python
        agent = ReActAgent(
            name=name,
            sys_prompt=ChinesePrompts.get_role_prompt(role, character),
            model=DashScopeChatModel(
                model_name="qwen-max",
                api_key=os.environ["DASHSCOPE_API_KEY"],
                enable_thinking=True,
            ),
            formatter=DashScopeMultiAgentFormatter(),
        )
```

**这是创建一个 AI 玩家的核心代码。** 逐参数解释：

- name=name：Agent 的名字
- sys_prompt=ChinesePrompts.get_role_prompt(role, character)：系统提示词，就是"角色剧本"。调用 prompt_cn.py 里的函数生成
- model=DashScopeChatModel(...)：指定用哪个 LLM。这里用阿里的 qwen-max 模型
    - model_name="qwen-max"：模型名称
    - api_key=os.environ["DASHSCOPE_API_KEY"]：API 密钥。注意这里用 os.environ["..."] 而不是 os.getenv("...")——方括号写法在键不存在时会直接报错（KeyError），而 getenv 会返回 None。这里故意用方括号，因为没有 key 就应该报错停止
    - enable_thinking=True：开启"思考模式"，让模型在回答前先"想一想"（类似 Chain of Thought）
- formatter=DashScopeMultiAgentFormatter()：多 Agent 格式化器。它的作用是把多个 Agent 的对话历史整理成 DashScope API 要求的格式

**os.environ["DASHSCOPE_API_KEY"] vs os.getenv("DASHSCOPE_API_KEY")**：

- os.environ["KEY"]：字典取值，不存在就抛 KeyError 异常
- os.getenv("KEY")：不存在返回 None，不报错

```python
        await agent.observe(
            await self.moderator.announce(
                f"【{name}】你在这场三国狼人杀中扮演{GameRoles.get_role_desc(role)}，"
                f"你的角色是{character}。{GameRoles.get_role_ability(role)}"
            )
        )
```

这行有**两层 await 嵌套**，从里往外读：

1. **最内层**：GameRoles.get_role_desc(role) 和 GameRoles.get_role_ability(role) 是同步调用，获取角色描述和技能文字
2. **f-string 拼接**：把名字、角色描述、角色名、技能拼成一段完整的话。比如"【诸葛亮】你在这场三国狼人杀中扮演预言家，你的角色是诸葛亮。每晚可以查验一名玩家的身份"
3. **await self.moderator.announce(...)**：主持人发布公告（异步），返回一个 Msg 对象
4. **await agent.observe(...)**：让这个 Agent "看到"这条消息（异步）

**为什么 observe 是异步的？** 因为 observe 内部可能需要处理消息（比如更新 Agent 的对话历史、触发某些回调），这些操作可能涉及 IO，所以设计为异步。

```python
        self.players[name] = agent
        return agent
```

把创建好的 Agent 存入 players 字典，然后返回。

### 方法 setup_game

```python
    async def setup_game(self, player_count: int = 6):
        """设置游戏"""
        print("🎮 开始设置三国狼人杀游戏...")
        
        roles = GameRoles.get_standard_setup(player_count)
        characters = random.sample([
            "刘备", "关羽", "张飞", "诸葛亮", "赵云",
            "曹操", "司马懿", "周瑜", "孙权"
        ], player_count)
```

**random.sample(列表, N)**：从列表中**不重复地**随机抽取 N 个元素。比如从9个名字里抽6个，保证不会抽到重复的。和 random.choice 的区别：choice 抽一个（可能重复），sample 抽多个（不重复）。

```python
        for i, (role, character) in enumerate(zip(roles, characters)):
            agent = await self.create_player(role, character)
            self.alive_players.append(agent)
            
            if role == "狼人":
                self.werewolves.append(agent)
            elif role == "预言家":
                self.seer.append(agent)
            elif role == "女巫":
                self.witch.append(agent)
            elif role == "猎人":
                self.hunter.append(agent)
            else:
                self.villagers.append(agent)
```

这行有很多语法点：

**zip(roles, characters)**：把两个列表"拉链式"配对。如果 roles = ["狼人", "预言家", "村民"]，characters = ["曹操", "诸葛亮", "刘备"]，zip 产出 [("狼人", "曹操"), ("预言家", "诸葛亮"), ("村民", "刘备")]。

**enumerate(...)**：在遍历的同时给出序号。产出 (0, ("狼人", "曹操")), (1, ("预言家", "诸葛亮")), ...

**for i, (role, character) in ...**：**解包赋值**。每次循环取出一个元组 (序号, (角色, 人物))，然后拆成 i、role、character 三个变量。

**await self.create_player(role, character)**：调用异步方法创建玩家。因为 create_player 是 async def，调用时必须 await。

### 方法 werewolf_phase（——MsgHub 核心用法

```python
    async def werewolf_phase(self, round_num: int):
        """狼人阶段"""
        if not self.werewolves:
            return None
```

如果没有狼人（都死了），直接返回 None，跳过这个阶段。

```python
        await self.moderator.announce(f"🐺 狼人请睁眼，选择今晚要击杀的目标...")
```

主持人发公告。

```python
        async with MsgHub(
            self.werewolves,
            enable_auto_broadcast=True,
            announcement=await self.moderator.announce(
                f"狼人们，请讨论今晚的击杀目标。存活玩家：{format_player_list(self.alive_players)}"
            ),
        ) as werewolves_hub:
```

**async with ... as ...:** 这是**异步上下文管理器**。

先解释普通的 with：

```python
with open("file.txt") as f:
    data = f.read()
# 离开 with 块后，文件自动关闭
```

with 的作用是"进入时做准备工作，离开时做清理工作"，不管中间有没有出错，清理都会执行。

async with 是异步版本的 with。MsgHub 的"进入"操作是：创建消息广播群、发送开场公告。"离开"操作是：关闭广播群、清理资源。

**MsgHub(self.werewolves, enable_auto_broadcast=True, announcement=...)**：

- 第一个参数 self.werewolves：参与者列表，只有狼人才在这个"群"里
- enable_auto_broadcast=True：自动广播模式。群里一个 Agent 说的话，其他 Agent 自动"听到"（自动加入到他们的对话历史中）
- announcement=await self.moderator.announce(...)：进入群时发的第一条公告

**as werewolves_hub**：把 MsgHub 对象命名为 werewolves_hub，后面可以用它来修改设置。

```python
            for _ in range(MAX_DISCUSSION_ROUND):
                for wolf in self.werewolves:
                    await wolf(structured_model=DiscussionModelCN)
```

**讨论阶段**：外层循环3轮（MAX_DISCUSSION_ROUND=3），内层循环让每只狼依次发言。

**await wolf(structured_model=DiscussionModelCN)**：

这是最核心的 AgentScope 调用！wolf(...) 看起来像在"调用一个函数"，但实际上 wolf 是一个 ReActAgent 对象。Python 里，如果一个类定义了 __call__ 方法，它的实例就可以像函数一样被调用。

await wolf(structured_model=DiscussionModelCN) 的完整含义是：

1. 把 DiscussionModelCN 这个 Pydantic 模型转成 prompt 指令
2. 把当前对话历史（包括之前其他狼说的话，因为 auto_broadcast）+ 指令发给 LLM
3. 等待 LLM 回复
4. 把回复解析成 DiscussionModelCN 格式
5. 因为 auto_broadcast 开着，这条回复自动广播给其他狼人

**for _ in range(3)**：_ 表示"我不需要这个循环变量的值"，只是要循环3次。range(3) 产出 0, 1, 2。

```python
            werewolves_hub.set_auto_broadcast(False)
```

**关键操作：关闭自动广播。** 讨论结束后要投票了，投票应该是"匿名"的——不让其他狼看到你投了谁（虽然狼人之间其实可以公开，但代码设计如此）。关闭广播后，每个 Agent 的发言不会自动进入其他 Agent 的视野。

```python
            kill_votes = await fanout_pipeline(
                self.werewolves,
                msg=await self.moderator.announce("请选择击杀目标"),
                structured_model=WerewolfKillModelCN,
                enable_gather=False,
            )
```

**fanout_pipeline**：扇出管道。"扇出"的意思是"一对多"——把同一条消息同时发给多个 Agent，让他们**并行**处理。

- self.werewolves：接收消息的 Agent 列表
- msg=await self.moderator.announce("请选择击杀目标")：发给他们的消息
- structured_model=WerewolfKillModelCN：要求按这个格式回复
- enable_gather=False：不收集汇总（不让 Agent 看到彼此的回复）

**返回值**：一个列表，每个元素是对应 Agent 的回复消息。比如 [<Msg from 曹操>, <Msg from 司马懿>]。

```python
            votes = {}
            for i, vote_msg in enumerate(kill_votes):
                if vote_msg is not None and hasattr(vote_msg, 'metadata') and vote_msg.metadata is not None:
                    votes[self.werewolves[i].name] = vote_msg.metadata.get("target")
                else:
                    print(f"⚠️ {self.werewolves[i].name} 的击杀投票无效,随机选择目标")
                    import random
                    valid_targets = [p.name for p in self.alive_players if p.name not in [w.name for w in self.werewolves]]
                    votes[self.werewolves[i].name] = random.choice(valid_targets) if valid_targets else None
```

**解析投票结果的容错逻辑：**

**hasattr(vote_msg, 'metadata')**：hasattr 是 Python 内置函数，检查对象是否有某个属性。防止 LLM 返回了奇怪的东西导致没有 metadata 字段。

**vote_msg.metadata.get("target")**：从消息的 metadata 字典里取 "target" 字段。AgentScope 把结构化输出的解析结果放在 metadata 里。

**[p.name for p in self.alive_players if p.name not in [w.name for w in self.werewolves]]**：

这是一个**带条件的列表推导式**。结构是 [表达式 for 变量 in 列表 if 条件]。

意思是：从存活玩家中，排除掉狼人自己，得到"可以被击杀的目标"列表。

内层 [w.name for w in self.werewolves] 先算出所有狼人的名字列表。

**random.choice(valid_targets) if valid_targets else None**：**三元表达式**。如果 valid_targets 非空，随机选一个；否则返回 None。等价于：

```python
if valid_targets:
    result = random.choice(valid_targets)
else:
    result = None
```

```python
            killed_player, _ = majority_vote_cn(votes)
            return killed_player
```

**killed_player, _ = majority_vote_cn(votes)**：元组解包。majority_vote_cn 返回 (名字, 票数)，我们只要名字，票数用 _ 丢弃。

### 方法 seer_phase

```python
    async def seer_phase(self):
        """预言家阶段"""
        if not self.seer:
            return
            
        seer_agent = self.seer[0]
        await self.moderator.announce("🔮 预言家请睁眼，选择要查验的玩家...")
        
        check_result = await seer_agent(
            structured_model=get_seer_model_cn(self.alive_players)
        )
```

**self.seer[0]**：列表下标取值，取第一个元素。因为预言家只有一个，所以取 [0]。

**await seer_agent(structured_model=get_seer_model_cn(self.alive_players))**：

让预言家 Agent 做一次决策。get_seer_model_cn(self.alive_players) 动态生成一个查验模型（target 只能从存活玩家里选），然后传给 Agent。

```python
        if check_result is None or not hasattr(check_result, 'metadata') or check_result.metadata is None:
            print(f"⚠️ 预言家查验失败,跳过此阶段")
            return

        target_name = check_result.metadata.get("target")
        if not target_name:
            print(f"⚠️ 预言家未选择查验目标,跳过此阶段")
            return

        target_role = self.roles.get(target_name, "村民")
        
        result_msg = f"查验结果：{target_name}是{'狼人' if target_role == '狼人' else '好人'}"
        await seer_agent.observe(await self.moderator.announce(result_msg))
```

**{'狼人' if target_role == '狼人' else '好人'}**：f-string 里嵌套三元表达式。如果目标是狼人，显示"狼人"；否则显示"好人"。注意预言家只知道"是狼人"或"是好人"，不知道具体是什么角色（预言家、女巫等都算好人）。

**await seer_agent.observe(...)**：把查验结果**只告诉预言家一个人**。这里没有用 MsgHub，是直接 observe，所以其他玩家看不到这条消息。这就是信息隔离的实现方式。

### 方法 witch_phase

```python
    async def witch_phase(self, killed_player: str):
        """女巫阶段"""
        if not self.witch:
            return killed_player, None
```

**return killed_player, None**：返回一个元组。如果没有女巫，直接返回原来的死亡结果和"无毒杀"。

```python
        witch_agent = self.witch[0]
        await self.moderator.announce("🧙‍♀️ 女巫请睁眼...")
        
        death_info = f"今晚{killed_player}被狼人击杀" if killed_player else "今晚平安无事"
        await witch_agent.observe(await self.moderator.announce(death_info))
```

**f"今晚{killed_player}被狼人击杀" if killed_player else "今晚平安无事"**：三元表达式。如果有人被杀，告诉女巫是谁；如果没人被杀（可能狼人没成功），告诉女巫平安无事。

```python
        witch_action = await witch_agent(structured_model=WitchActionModelCN)

        saved_player = None
        poisoned_player = None

        if witch_action is None or not hasattr(witch_action, 'metadata') or witch_action.metadata is None:
            print(f"⚠️ 女巫行动失败,视为不使用技能")
        else:
            if witch_action.metadata.get("use_antidote") and self.witch_has_antidote:
                if killed_player:
                    saved_player = killed_player
                    self.witch_has_antidote = False
                    await witch_agent.observe(await self.moderator.announce(f"你使用解药救了{killed_player}"))

            if witch_action.metadata.get("use_poison") and self.witch_has_poison:
                poisoned_player = witch_action.metadata.get("target_name")
                if poisoned_player:
                    self.witch_has_poison = False
                    await witch_agent.observe(await self.moderator.announce(f"你使用毒药毒杀了{poisoned_player}"))
```

**逻辑拆解**：

1. 女巫做出决策（用不用解药、用不用毒药、目标是谁）
2. 如果要用解药 **且** 解药还在（self.witch_has_antidote）**且** 确实有人被杀了（if killed_player）→ 救人，标记解药已用
3. 如果要用毒药 **且** 毒药还在 → 毒人，标记毒药已用

**self.witch_has_antidote = False**：修改对象属性，标记道具已消耗。一局游戏里解药只能用一次。

```python
        final_killed = killed_player if not saved_player else None
        
        return final_killed, poisoned_player
```

**killed_player if not saved_player else None**：如果被救了（saved_player 有值），最终死亡为 None；否则原来被杀的人还是死了。

### 方法 hunter_phase

```python
    async def hunter_phase(self, shot_by_hunter: str):
        """猎人阶段"""
        if not self.hunter:
            return None
            
        hunter_agent = self.hunter[0]
        if hunter_agent.name == shot_by_hunter:
```

**if hunter_agent.name == shot_by_hunter**：只有当猎人本人被投票出局时，才能发动技能。参数名 shot_by_hunter 有点误导，实际含义是"被投票出局的人"。

```python
            hunter_action = await hunter_agent(
                structured_model=get_hunter_model_cn(self.alive_players)
            )

            if hunter_action is None or not hasattr(hunter_action, 'metadata') or hunter_action.metadata is None:
                print(f"⚠️ 猎人技能使用失败,视为放弃开枪")
                return None

            if hunter_action.metadata.get("shoot"):
                target = hunter_action.metadata.get("target")
                if target:
                    await self.moderator.announce(f"猎人{hunter_agent.name}开枪带走了{target}")
                    return target
                else:
                    print(f"⚠️ 猎人选择开枪但未指定目标,视为放弃")
                    return None
        
        return None
```

逻辑：猎人决定开不开枪 → 如果开枪，指定目标 → 返回被带走的人名。

### 方法 update_alive_players

```python
    def update_alive_players(self, dead_players: List[str]):
        """更新存活玩家列表"""
        for dead_name in dead_players:
            if dead_name:
                self.alive_players = [p for p in self.alive_players if p.name != dead_name]
                self.werewolves = [p for p in self.werewolves if p.name != dead_name]
                self.villagers = [p for p in self.villagers if p.name != dead_name]
                self.seer = [p for p in self.seer if p.name != dead_name]
                self.witch = [p for p in self.witch if p.name != dead_name]
                self.hunter = [p for p in self.hunter if p.name != dead_name]
```

注意这是**同步方法**（没有 async），因为它只做列表操作，不涉及 IO。

**self.alive_players = [p for p in self.alive_players if p.name != dead_name]**：

用列表推导式"过滤"掉死了的人。意思是"从原来的列表里，只保留名字不等于 dead_name 的玩家"。等价于：

```python
new_list = []
for p in self.alive_players:
    if p.name != dead_name:
        new_list.append(p)
self.alive_players = new_list
```

每个阵营列表都要过滤一遍，因为死掉的人可能属于任何阵营。

### 方法 day_phase——白天讨论和投票

```python
    async def day_phase(self, round_num: int):
        """白天阶段"""
        await self.moderator.day_announcement(round_num)
        
        async with MsgHub(
            self.alive_players,
            enable_auto_broadcast=True,
            announcement=await self.moderator.announce(
                f"现在开始自由讨论。存活玩家：{format_player_list(self.alive_players)}"
            ),
        ) as all_hub:
            await sequential_pipeline(self.alive_players)
```

**sequential_pipeline(self.alive_players)**：顺序管道。让所有存活玩家**按顺序依次发言**。和 fanout（同时）不同，sequential 是一个说完下一个再说。

为什么讨论用 sequential？因为讨论时后面的人需要参考前面人说了什么。刘备先说"我觉得曹操可疑"，关羽听到后才可以说"我同意刘备的看法"。如果同时说，就互相参考不了了。

**注意**：因为 enable_auto_broadcast=True，每个人说的话自动进入其他人的对话历史。所以第3个发言的人能看到前2个人说了什么。

```python
            all_hub.set_auto_broadcast(False)
            vote_msgs = await fanout_pipeline(
                self.alive_players,
                await self.moderator.announce("请投票选择要淘汰的玩家"),
                structured_model=get_vote_model_cn(self.alive_players),
                enable_gather=False,
            )
```

讨论结束，关闭广播，进入投票。投票用 fanout（同时），因为投票是独立的——你不应该根据别人投了谁来决定自己投谁。

**await self.moderator.announce(...) 作为 fanout_pipeline 的参数**：这里 announce 的返回值（Msg 对象）直接作为 msg 参数传入。注意这个 await 是在 fanout_pipeline 调用之前执行的——先创建好消息，再传给管道。

```python
            votes = {}
            for i, vote_msg in enumerate(vote_msgs):
                if vote_msg is not None and hasattr(vote_msg, 'metadata') and vote_msg.metadata is not None:
                    votes[self.alive_players[i].name] = vote_msg.metadata.get("vote")
                else:
                    print(f"⚠️ {self.alive_players[i].name} 的投票无效,视为弃票")
                    votes[self.alive_players[i].name] = None
            
            voted_out, vote_count = majority_vote_cn(votes)
            await self.moderator.vote_result_announcement(voted_out, vote_count)
            
            return voted_out
```

和狼人投票的解析逻辑类似。注意 vote_msg.metadata.get("vote") 取的是 "vote" 字段（对应 VoteModelCN 里定义的字段名）。

### 方法 run_game——游戏主循环

```python
    async def run_game(self):
        """运行游戏主循环"""
        try:
            await self.setup_game()
            
            for round_num in range(1, MAX_GAME_ROUND + 1):
                print(f"\n🌙 === 第{round_num}轮游戏开始 ===")
                
                # 夜晚阶段
                await self.moderator.night_announcement(round_num)
                killed_player = await self.werewolf_phase(round_num)
                await self.seer_phase()
                final_killed, poisoned_player = await self.witch_phase(killed_player)
                
                night_deaths = [p for p in [final_killed, poisoned_player] if p]
                self.update_alive_players(night_deaths)
                await self.moderator.death_announcement(night_deaths)
                
                winner = check_winning_cn(self.alive_players, self.roles)
                if winner:
                    await self.moderator.game_over_announcement(winner)
                    return
                
                # 白天阶段
                voted_out = await self.day_phase(round_num)
                hunter_shot = await self.hunter_phase(voted_out)
                
                day_deaths = [p for p in [voted_out, hunter_shot] if p]
                self.update_alive_players(day_deaths)
                
                winner = check_winning_cn(self.alive_players, self.roles)
                if winner:
                    await self.moderator.game_over_announcement(winner)
                    return
                
                print(f"第{round_num}轮结束，存活玩家：{format_player_list(self.alive_players)}")
        
        except Exception as e:
            print(f"❌ 游戏运行出错：{e}")
            import traceback
            traceback.print_exc()
```

**try: ... except Exception as e:**：异常处理。整个游戏逻辑包在 try 里，如果任何地方出错（比如 API 调用失败），不会直接崩溃，而是打印错误信息。

**Exception as e**：捕获所有类型的异常，赋值给变量 e。print(f"❌ 游戏运行出错：{e}") 打印错误描述。

**traceback.print_exc()**：打印完整的错误堆栈（哪一行、哪个函数出的错），方便调试。

**[p for p in [final_killed, poisoned_player] if p]**：

先构造一个列表 [final_killed, poisoned_player]，然后过滤掉 None。比如 final_killed="曹操"，poisoned_player=None，结果是 ["曹操"]。如果两个都是 None，结果是空列表 []。

**for round_num in range(1, MAX_GAME_ROUND + 1)**：从1循环到10（包含10）。range(1, 11) 产出 1,2,3,...,10。

**return（在 if winner 里）**：如果分出胜负，直接结束整个 run_game 方法，游戏结束。

### 主函数

```python
async def main():
    """主函数"""
    if "DASHSCOPE_API_KEY" not in os.environ:
        print("❌ 请设置环境变量 DASHSCOPE_API_KEY")
        return
    
    print("🎮 欢迎来到三国狼人杀！")
    
    game = ThreeKingdomsWerewolfGame()
    await game.run_game()


if __name__ == "__main__":
    asyncio.run(main())
```

**if "DASHSCOPE_API_KEY" not in os.environ:**：检查环境变量是否存在。os.environ 是一个字典，包含所有系统环境变量。

**if __name__ == "__main__":**：Python 的经典写法。意思是"如果这个文件是被直接运行的（而不是被别的文件 import 的），就执行下面的代码"。

**asyncio.run(main())**：**启动异步事件循环**。这是整个异步程序的"启动按钮"。

- main() 调用异步函数，返回一个协程对象（还没执行）
- asyncio.run(...) 创建事件循环，开始执行这个协程，直到完成

没有 asyncio.run()，所有的 async 函数都不会真正执行。

# 异步（async/await在本项目中的运作）
## 为什么这个游戏必须用异步？

想象一个场景：6个 AI 玩家讨论，每个人"思考"需要调一次 LLM API，每次大约等3秒。

**同步方式**：刘备想3秒 → 关羽想3秒 → 张飞想3秒 → …… 总共 6×3=18秒。在等待刘备想的时候，程序什么都做不了，就干等着。

**异步方式**：刘备开始想（发出 API 请求）→ 不等他，让关羽也开始想 → 张飞也开始想 → …… 6个请求同时在飞，总共大约只要3秒（最慢的那个人的时间）。

这就像你在奶茶店：同步是"你点了一杯，站在那等做完，再轮到下一个人点"；异步是"所有人同时点单，店员同时做好几杯，谁先做好谁先取"。

## async/await 的三条铁律

**铁律1：async def 定义的函数，调用时不会立即执行。**

```
async def foo():
    print("hello")

foo()  # 什么都不会打印！只返回一个协程对象
```

你必须用 await 或 asyncio.run() 来"启动"它。

**铁律2：await 只能在 async def 里面用。**

```
async def bar():
    await foo()  # 正确

def baz():
    await foo()  # 报错！SyntaxError
```

这就是为什么 create_player、werewolf_phase、day_phase 全都定义为 async def——因为它们内部调用了异步方法（agent.observe、agent(...)），所以自身也必须是异步的。这像"传染病"一样，一层一层往上传，直到最顶层的 main()。

**铁律3：await 的意思是"在这里等，但等待期间允许别人干活"。**

```
await wolf(structured_model=DiscussionModelCN)
```

这行代码的意思是：向 LLM 发出请求，然后**暂停当前任务**，让事件循环去处理其他任务（比如另一个 Agent 的请求）。等 LLM 回复了，再**恢复**继续执行。

## 事件循环（Event Loop）是什么？

asyncio.run(main()) 启动了一个"事件循环"。你可以把它想象成一个**永不停歇的调度员**：

while 还有任务没完成: 看看哪个任务可以继续执行 让它执行一会儿 如果它说"我要等IO"，就挂起它，去看下一个任务

在本项目中的执行流程：

```python
asyncio.run(main())
  → main() 开始
    → game.run_game() 开始
      → setup_game() 开始
        → create_player("狼人", "曹操")
          → ReActAgent(...) 创建完毕
          → await agent.observe(...) 
            → 发出消息处理请求
            → [等待IO完成]
            → 消息处理完毕，继续
        → create_player("预言家", "诸葛亮")
          → ...
      → werewolf_phase() 开始
        → MsgHub 创建
        → await wolf1(DiscussionModelCN)
          → 向 qwen-max 发 API 请求
          → [等待网络IO，此时事件循环可以处理其他事]
          → 收到回复，解析，广播给 wolf2
        → await wolf2(DiscussionModelCN)
          → 向 qwen-max 发 API 请求
          → [等待...]
          → 收到回复
        → fanout_pipeline 同时让所有狼投票
          → 同时发出多个 API 请求
          → [并行等待所有回复]
          → 全部收到，返回结果列表
      → ...
```

## 本项目中哪些是异步的，哪些不是？

|操作|同步/异步|原因|
|---|---|---|
|agent.observe(msg)|异步|涉及消息处理和可能的IO|
|agent(structured_model=...)|异步|要调 LLM API，网络IO|
|moderator.announce(...)|异步|继承自 AgentBase，内部有异步 print|
|MsgHub(...) 进入/退出|异步|异步上下文管理器|
|sequential_pipeline(...)|异步|内部调用多个 Agent|
|fanout_pipeline(...)|异步|并行调用多个 Agent|
|update_alive_players(...)|**同步**|纯列表操作，无IO|
|check_winning_cn(...)|**同步**|纯计算，无IO|
|majority_vote_cn(...)|**同步**|纯计算，无IO|
|GameRoles.get_standard_setup(...)|**同步**|纯数据查询|

**规律：凡是涉及"等待外部响应"的操作（网络请求、LLM调用）都是异步的；凡是"本地计算"的操作都是同步的。**

## async with MsgHub(...) 的完整生命周期

```python
async with MsgHub(self.werewolves, enable_auto_broadcast=True, announcement=msg) as hub:
    # 在这个块里面，狼人们的对话会自动互相广播
    await wolf1(...)
    await wolf2(...)
# 离开这个块后，MsgHub 自动关闭，广播停止
```

等价于：

```python
hub = MsgHub(self.werewolves, enable_auto_broadcast=True, announcement=msg)
await hub.__aenter__()   # 异步进入：初始化广播、发送公告
try:
    await wolf1(...)
    await wolf2(...)
finally:
    await hub.__aexit__(...)  # 异步退出：清理资源、停止广播（无论是否出错都会执行）
```

async with 保证了：即使中间的代码出了异常，MsgHub 也会被正确关闭，不会留下"僵尸广播"。

## fanout_pipeline 的并行原理

```python
kill_votes = await fanout_pipeline(
    self.werewolves,
    msg=...,
    structured_model=WerewolfKillModelCN,
    enable_gather=False,
)
```

内部大致等价于：

```python
# 同时启动所有 Agent 的调用
tasks = []
for wolf in self.werewolves:
    task = asyncio.create_task(wolf(msg=..., structured_model=...))
    tasks.append(task)

# 等待所有任务完成
results = await asyncio.gather(*tasks)
```

**asyncio.create_task(...)**：把一个协程"注册"到事件循环里，让它开始执行（但不等它完成）。

**asyncio.gather(*tasks)**：等待所有任务都完成，收集结果。*tasks 是"解包"列表，把 [task1, task2] 变成 task1, task2 两个参数。

这就是为什么 fanout 比 sequential 快——所有 API 请求同时发出，同时等待，总时间约等于最慢的那一个请求的时间。

# AgenScope的优势与局限性分析

通过这个"三国狼人杀"案例，我们深度体验了 AgentScope 框架的核心优势。该框架以其消息驱动的架构为核心，将复杂的游戏流程优雅地映射为一系列并发、异步的消息传递事件，从而避免了传统状态机的僵硬与复杂。结合其强大的结构化输出能力，我们将游戏规则直接转化为代码层面的约束，极大地提升了系统的稳定性和可预测性。这种设计范式不仅在性能上展现了其原生并发的优势，更在容错处理上保证了即使单个智能体出现异常，整体流程也能稳健运行。

然而，AgentScope 的工程化优势也带来了一定的复杂性成本。其消息驱动架构虽然强大，但对开发者的技术要求较高，需要理解异步编程、分布式通信等概念。对于简单的多智能体对话场景，这种架构可能显得过于复杂，存在"过度工程化"的风险。此外，作为相对较新的框架，其生态系统和社区资源还有待进一步完善。因此，AgentScope 更适合需要构建大规模、高可靠性的生产级多智能体系统，而对于快速原型开发或简单应用场景，选择更轻量级的框架可能更为合适。