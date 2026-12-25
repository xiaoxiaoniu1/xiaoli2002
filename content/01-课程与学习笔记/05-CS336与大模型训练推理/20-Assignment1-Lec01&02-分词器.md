# CS336课程总览与学习路线

---
video_title: "【CS336 2026】lec01-从零训练语言模型：课程总览与 Tokenization [中英字幕] p02 中英字幕"
bilibili_url: "https://www.bilibili.com/video/BV1WZ5M6iE42?p=2"
bv_number: "BV1WZ5M6iE42_p2"
source_youtube_id: "JuoVZkPBiKk"
duration: "1:19:21"
speaker_course: "Stanford CS336 Language Modeling from Scratch, Spring 2026"
subtitle_source: "YouTube 官方 en-US SRT；Bilibili 侧仅暴露 danmaku，未使用弹幕；Whisper 仅用于样本语种检查"
generated_date: "2026-06-03"
local_asset_directory: "CS336 2026 lec01 课程总览与 Tokenization p02.assets"
latex_pdf_directory: "~/学习内容/LLM/笔记/CS336/CS336 2026 lec01 课程总览与 Tokenization p02"
---

![](<01-课程与知识笔记/LLM/CS336/课程/Lec01-课程总览与Tokenization_attachment/cover.jpg>)

这节课做两件事：先解释为什么 CS336 要求学生从 tokenizer、模型、优化器、系统、数据到对齐都“从零”理解；再进入第一个技术单元 tokenization。课程的主线不是“追最新模型技巧”，而是训练一种工程研究判断：当资源、数据、架构和系统互相牵制时，怎样知道瓶颈在哪里、怎样设计可扩展的实验、怎样避免只会调用黑盒模型。

## 一、为什么要从零构建语言模型

课程的出发点是：研究者越来越容易被高层抽象包住。十年前，做 AI 研究往往意味着自己实现和训练模型；后来大家下载 BERT 等预训练模型再 fine-tune；今天很多任务甚至只需要 prompt。抽象层提高当然有价值，但抽象也会漏水：当模型不能按你的意图工作时，只会 prompt 的人往往没有可操作的下探路径。

CS336 的答案是用“构建”获得理解。这里的构建不是为了和前沿实验室拼训练规模，而是为了把整个栈拆开：输入如何变成 token，Transformer 为什么这样算，训练中的 FLOPs 和显存花在哪里，为什么某些 scaling recipe 能外推，数据清洗为什么会变成模型质量的一部分。

![](<frontier_flops_shift.jpg>)

来源时间：00:05:58--00:06:08。图中用不同规模模型的 FLOPs 分配说明：小模型里显著的计算项，到大模型里未必仍占主导。

前沿模型的现实限制也很直接：训练成本可能达到数亿美元甚至更高，公开论文往往不会给出完整工程细节；而课堂里训练的小模型虽然能学习机制，却不能自动代表前沿模型。教师用 FLOPs 分配和 emergent behavior 的例子提醒：规模改变后，计算构成、行为模式和经验判断都可能变化。

> [!important]
> 这门课真正可迁移的不是“我也训练了一个大模型”，而是三类能力：机制理解、系统化工程心态、以及通过实验慢慢建立的直觉。前两者可以在课堂规模上较好迁移，第三者必须谨慎，因为小规模经验不一定能外推。

课程把可学习内容分成三类：

- **Mechanics**：Transformer、并行、kernel、tokenizer 等东西到底怎样工作。
- **Mindset**：如何 profile、benchmark、认真对待 scaling，并在资源受限时优化效率。
- **Intuitions**：哪些数据和建模选择会带来更好效果。这类直觉最依赖实验规模，不能轻易从小模型推出前沿模型。

![](<bitter_lesson.jpg>)

来源时间：00:09:54--00:10:13。这里把 bitter lesson 解释成“能随规模扩展的算法重要”，而不是“算法不重要”。

教师对 bitter lesson 的纠偏很关键：错误理解是“规模才重要，算法不重要”；正确理解是“能随规模扩展的算法重要”。可以把效果粗略写成：

$$
\text{accuracy}=\text{efficiency}\times\text{resources}
$$

- **accuracy**：最终模型表现，可以是 perplexity、benchmark 分数或某个任务成功率。
- **efficiency**：单位资源能换来多少效果，来自架构、优化、数据、系统等设计。
- **resources**：训练和推理可用的计算、显存、数据、人力和时间。

资源越大，效率越重要。小实验多跑一倍时间可能只是多等一会儿；大规模训练多浪费一倍计算，可能就是巨额预算。

### 本章小结

从零构建的目的不是复刻 GPT-4，而是建立一条下探路径：当黑盒模型或现成框架不够用时，你知道输入、模型、训练、系统和数据各层如何相互作用。课程强调的核心判断是效率：同样资源下，怎样得到更好的模型。

## 二、课程结构、作业与 AI 使用边界

CS336 由五个模块组成，对应五个作业：basics、systems、scaling laws、data、alignment。前两个星期的 basics 目标是把语言模型训练链路跑通：tokenize 数据，定义模型，写 optimizer，然后训练。后续模块逐步回答“为什么这还不够”：模型要跑得快，要能扩展，要吃到高质量数据，还要经过偏好或弱监督方式对齐。

![](<assignments_policy.jpg>)

来源时间：00:24:50--00:25:08。作业强调无脚手架代码、通过单元测试和 adapter 接口检查正确性，并允许 AI 辅助但要求遵守课程政策。

作业设计故意重：没有完整 scaffolding code，而是给单元测试、adapter 接口和 leaderboard。学生要先在本地实现并验证正确性，再在集群上跑 benchmarking。这样做的目的不是制造困难，而是让实现、调试、资源管理和实验解释都进入学习范围。

> [!warning]
> 这门课不适合所有目标。如果你只是想快速把某个应用做出好结果，优先 prompt、fine-tune 或使用现成模型。预训练自己的模型是昂贵且痛苦的“最后手段”，适合需要理解整个栈的人。

AI policy 的重点也很有意思：coding agents 可能可以把作业做出来，但如果学生只是把题交给代理，就学不到关键能力。AI 可以用于答疑、辅导和检查，但必须服务于理解。

### 本章小结

五个作业组成一条完整训练栈：基础实现、系统优化、扩展规律、数据工程、对齐。课程的作业策略是“少脚手架，多验证”，逼迫学生形成独立调试和资源判断能力。

## 三、从 tokenizer 到训练栈：效率视角

Tokenization 是模型接触数据的第一步。课程给出的形式定义很朴素：tokenizer 在原始输入和 token index 序列之间做可逆转换。概念上，它是在切分文本；效率上，它把长 byte 序列压缩成更短的 token 序列。

> [!important]
> Tokenization 的效率意义有两层：第一，减少序列长度，降低注意力计算成本；第二，让常见片段被压缩成单个 token，让罕见或细粒度片段保留更多 token，从而形成一种 adaptive computation。

课堂把 tokenization 放进更大的训练栈里看。Assignment 1 里，学生会对 FLOPs 和显存做 resource accounting，并在 TinyStories、OpenWebText 等数据上训练模型，目标是在给定训练预算下尽快降低 perplexity。

基础训练链路看似分成 tokenizer、model、training 三块，但教师强调它们共同服务于三种平衡：

- **表达能力**：模型要足够强，能表示数据中的复杂结构。
- **稳定性**：参数和梯度范数要处在合适范围，不能爆炸也不能消失。
- **效率**：同样硬件上跑得更快、浪费更少。

这里的稳定性尤其重要。很多语言模型训练并不是“会不会写出 Transformer”这么简单，而是训练过程中怎样让梯度、初始化、学习率和归一化共同处在可控区域。

### 本章小结

Tokenization 不是孤立预处理，而是训练效率的一部分。它影响序列长度、注意力成本、词表大小、稀疏性和下游训练稳定性。课程从第一讲就把 tokenizer 放进“表达能力、稳定性、效率”的三角里理解。

## 四、系统、并行与推理：资源怎么花掉

系统模块的目标是“榨干硬件”。首先要做 resource accounting：训练一个 $N$ 参数模型、跑 $D$ 个 token，大致训练 FLOPs 是：

$$
\text{training FLOPs}\approx 6ND
$$

- **$N$**：模型参数量。
- **$D$**：训练 token 数。
- **系数 6**：来自前向、反向和梯度计算的粗略合计，是课堂后续会拆解的近似。

教师强调：硬件里的 compute 和 memory 不在同一个地方。参数和 activation 要从 HBM 搬到计算单元，算完再搬回去；很多时候瓶颈不是“算不动”，而是“搬数据太慢”。

![](<kernels_gpu.jpg>)

来源时间：00:39:50--00:40:12。Kernel 优化的核心原则是组织计算以减少数据移动。

Kernel 是运行在 GPU 上的函数。普通 PyTorch primitive 也会启动标准 kernel；写 custom kernel 的意义，是在特定计算模式下减少中间读写。例如 operator fusion 可以把“读 HBM、算 A、写回；再读 HBM、算 B、写回”变成“读一次，算 A 和 B，写一次”。FlashAttention 里的 tiling 也是同一类思想：把数据移动变成显式优化对象。

![](<parallelism_inference.jpg>)

来源时间：00:41:50--00:42:10。并行和推理都围绕数据移动、状态切分和序列生成成本展开。

多 GPU 训练时，数据移动更贵。参数、activation、gradient、optimizer state 都可能要在 GPU 间切分；数据并行、张量并行、流水线并行、序列并行、专家并行分别对应不同的切分方式和通信代价。

推理也不是训练的附属品。聊天、RL rollout、test-time compute、合成数据生成、评估都需要推理。推理通常分成 prefill 和 decode：prefill 把 prompt 一次性前向并建立 KV cache；decode 逐 token 生成，很快变成 memory-bound。服务场景还要处理请求到达时间不同、动态 batching、KV cache 管理等问题。

### 本章小结

系统部分的统一原则是减少无效数据移动。Kernel、并行训练和推理服务虽然表面不同，但都在解决“数据在哪里、什么时候移动、移动多少、移动后能做多少有效计算”。

## 五、Scaling Laws：把小实验外推到大模型

Scaling laws 模块从一个高压问题开始：如果你有 $10^{25}$ FLOPs 的预算，应该训练什么模型？这个预算可能意味着千万美元级别的计算；如果超参数选错，不能像小实验一样随便重跑。

关键概念转变是：不要只想“一个模型”，而要想 **scaling recipe**。它是从 FLOP budget 到超参数配置的映射，例如参数量、训练 token 数、batch size、learning rate schedule 等。对某个 recipe，可以在小规模上跑实验、拟合 loss 曲线，再预测目标规模的 loss。

![](<scaling_recipe.jpg>)

来源时间：00:47:50--00:48:08。Scaling recipe 先在小规模计算 loss，再拟合 scaling law 去预测目标规模。

> [!important]
> Scaling laws 不是自然定律，不会自动出现。它们需要被“构造”出来：模型参数化、学习率、batch size、数据规模等必须让小规模实验具有可预测性。

教师特别强调 predictability 不低于 optimality。平时做小实验时，我们习惯把每个规模都调到最优；但如果每个规模最优超参数跳来跳去，就很难预测大规模要用什么。可扩展训练需要的是小规模超参数和大规模超参数之间存在可预测关系，也就是 hyperparameter transfer。

![](<compute_optimal_scaling.jpg>)

来源时间：00:50:45--00:51:05。Compute-optimal scaling 通过多个 FLOP budget 下的最优参数量，外推目标规模的参数和 token 配比。

经典 compute-optimal scaling 问的是：给定 FLOPs，应该把预算放到更大的模型，还是更多 token？课堂给出一个粗略经验：

$$
D \approx 20N
$$

- **$N$**：模型参数量。
- **$D$**：训练 token 数。
- **$20N$**：Chinchilla 风格经验下的粗略 compute-optimal token 数，例如 70B 参数模型约对应 1.4T token。

但这个规则不是绝对答案。推理成本会改变选择：很多现代模型为了部署更便宜，会选择比 compute-optimal 更小的模型，并用更多 token 训练。

### 本章小结

Scaling laws 的核心不是画漂亮 log-log 曲线，而是在资源不可重来的情况下让大规模训练可预测。真正的对象是 scaling recipe：一套能随 FLOPs 扩展、能从小实验外推到大实验的超参数生成方法。

## Unicode 与 tokenizer 的可逆转换

文本首先是 Unicode string，而语言模型建模的是 token index 序列。因此 tokenizer 必须提供两个方向：

- **encode**：把 string 编成 token indices。
- **decode**：把 token indices 还原成 string。

如果 round-trip 不成立，tokenizer 就有严重问题。

![](<unicode_round_trip.jpg>)

来源时间：01:08:50--01:09:12。字符级 tokenizer 可以 round-trip，但词表利用率和压缩率都不好。

最直接的方案是字符级 tokenizer：每个 Unicode 字符用一个整数 code point 表示，Python 里可以用 `ord()` 和 `chr()`。它的好处是概念简单、可以还原；问题是 Unicode 字符大约有 15 万个，很多字符非常罕见，词表空间浪费明显，压缩率也不好。

![](<utf8_bytes.jpg>)

来源时间：01:09:50--01:10:12。UTF-8 字节级 tokenizer 词表很小，但序列很长。

另一种方案是 byte tokenizer：把 Unicode string 用 UTF-8 编码成 0 到 255 的 byte 序列。它的词表天然只有 256 个，任何字符串都能表示；但压缩率差，序列长度会很长。对 Transformer 来说，序列越长，attention 成本越高。

课程还讨论了 word tokenizer：按空格或正则切词。词通常有语义，压缩率也高；但词表大小可能无界，测试时遇到训练中没见过的新词就要引入 UNK token，既不优雅，也会干扰 perplexity 计算。

压缩率可以写成：

$$
\text{compression ratio}=\frac{\text{number of bytes}}{\text{number of tokens}}
$$

- **number of bytes**：原始字符串用 UTF-8 表示时的字节数。
- **number of tokens**：tokenizer 输出的 token 数。
- **compression ratio**：越大表示同一文本被压得越短；但靠无限增大词表提高压缩率会带来稀疏性问题。


字符级、字节级、词级 tokenizer 各有明显缺陷：字符级词表浪费，字节级序列太长，词级词表可能无界且需要 UNK。现代 tokenizer 要在“任何文本都能表示”“序列尽量短”“词表不要过大”之间折中。

## BPE：数据驱动的可变粒度切分

BPE 的思想来自数据压缩，后来进入神经机器翻译，再被 GPT-2 用于语言模型。它的目标是训练一个贴合数据分布的词表：常见序列合成更大的 token，罕见序列退回更小单元，因此不需要 UNK。

> [!important]
> BPE 的核心机制：从 byte 序列开始，每一步找出现次数最多的相邻 token pair，把它合并成一个新 token。重复这个过程时，序列长度逐渐变短，词表逐渐变大。

用 `the cat in the hat` 做玩具例子，字符 byte `t` 和 `h` 对应的相邻 pair 最常出现，就先合并成新 token；之后可能继续把 `th` 和 `e` 合成 `the`。这个过程把频繁片段压缩成单个 token，同时保留 byte 级 fallback。

```mermaid
flowchart LR
    A["原始文本<br/>the cat in the hat"] --> B["UTF-8 bytes<br/>116 104 101 ..."]
    B --> C["统计相邻 pair<br/>(116,104) 出现最多"]
    C --> D["创建新 token 256<br/>256 = 116 + 104"]
    D --> E["替换所有 th<br/>序列变短"]
    E --> F["重复合并<br/>词表变大，序列变短"]
```

BPE 训练可以写成一个简化伪代码：

```python
def train_bpe(text: str, num_merges: int):
    tokens = list(text.encode("utf-8"))
    merges = {}
    vocab = {i: bytes([i]) for i in range(256)}

    for i in range(num_merges):
        pair = most_frequent_adjacent_pair(tokens)
        new_id = 256 + i
        merges[pair] = new_id
        vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
        tokens = replace_pair(tokens, pair, new_id)

    return merges, vocab
```

真正作业不会停在“能跑”。课堂指出这个简化实现会很慢，因为 encode 如果每次遍历所有 merge，就会随着词表变大而变慢。作业要求优化：只处理当前字符串里相关的 merge，处理 special tokens，使用 pre-tokenization，例如 GPT-2 tokenizer regex，并尽量让实现更快。

![](<tokenization_summary.jpg>)

来源时间：01:17:50--01:18:10。总结页强调：tokenizer 是 string 与 token indices 的双向转换，BPE 是有效的数据驱动启发式。

教师最后补充了一个更抽象的观点：即使未来端到端 byte 模型替代显式 tokenizer，也仍然需要某种“把低层单位提升为更有信息密度的抽象”的机制。文本、视频、DNA 都有低层单位，但逐 byte 或逐像素建模通常信噪比低、计算浪费大；好的表示应该允许 variable chunks 和 adaptive computation。


### UTF-8

注意UTF-8本身不代表8进制，这里的8指的是8个2进制位。
8 bit 可以组成 1 个字节，能表示：

```
00000000 ～ 11111111
```

也就是十进制：

```
0 ～ 255
```

所以一个 byte 有 **256 种可能状态**。

UTF-8 使用一个或多个 **8 bit 字节**来表示一个 Unicode 字符：

```
1 字节：0xxxxxxx2 字节：110xxxxx 10xxxxxx3 字节：1110xxxx 10xxxxxx 10xxxxxx4 字节：11110xxx 10xxxxxx 10xxxxxx 10xxxxxx
```

例如英文字母 `A`：

```
Unicode 码点：U+0041UTF-8 字节：01000001十六进制：41十进制：65
```

汉字 `你`：

```
Unicode 码点：U+4F60UTF-8 字节：11100100 10111101 10100000
```

通常写成十六进制：

```
E4 BD A0
```

这里的 `E4 BD A0` 是**十六进制表示的三个字节**，不是 UTF-8 本身是十六进制。UTF-8 本质上只规定这些 bit 如何排列。

可以理解为：

```
UTF-8：字节应该怎么组织二进制、十进制、十六进制：这些字节如何展示给人看
```

因此，同一个 UTF-8 字节 `11100100` 可以写成：

```
二进制：11100100十进制：228十六进制：E4八进制：344
```

它们表示的是一个数，知识进制写法不同
### 例子：“你好”

**原始字符串**

在python中，它是两个Unicode字符（但一般我们不直接用Unicode字符，因为这一套有15w个字符，太多了）

Uncode码分别是：
你 → U+4F60
好 → U+597D

**转换为UTF-8字节**


```
"你好".encode("utf-8")
```

结果是：

```
b'\xe4\xbd\xa0\xe5\xa5\xbd'
```

分开来看：

```
你 → E4 BD A0好 → E5 A5 BD
```

十进制形式是：

```
你 → 228, 189, 160好 → 229, 165, 189
```

所以最初的 byte 序列是：

```
[E4] [BD] [A0] [E5] [A5] [BD]
```

如果完全不做 BPE 合并，那么 `"你好"` 会被编码成 6 个 token：

```
228, 189, 160, 229, 165, 189
```

这里暂时假设 token ID 直接等于字节值。实际 tokenizer 中，ID 分配可能不同。

BPE 的核心思想是：

> 不断找到训练语料中出现次数最多的相邻 token 对，将它们合并成一个新 token。

假设训练语料中 `"你好"` 出现了很多次。

最开始每次都表示为：

```
[E4] [BD] [A0] [E5] [A5] [BD]
```

假设训练过程中依次学习到了下面这些合并规则。

**第一次合并**

```
(E4, BD) → E4BD
```

原来的：

```
[E4] [BD] [A0]
```

变成：

```
[E4BD] [A0]
```

于是 `"你好"` 变成：

```
[E4BD] [A0] [E5] [A5] [BD]
```

注意：

```
E4BD
```

还不是一个完整的 UTF-8 字符，它只是 `"你"` 的前两个字节。

这没有问题。Byte-level BPE 的中间 token 不要求自己能够单独解码成合法字符。

---

**第二次合并**

继续学习：

```
(E4BD, A0) → E4BDA0
```

现在：

```
[E4BD] [A0]
```

变成：

```
[E4BDA0]
```

而：

```
E4 BD A0
```

正好是完整字符 `"你"` 的 UTF-8 编码。

于是序列变成：

```
[你的三个字节] [E5] [A5] [BD]
```

---

**第三、四次合并**

类似地：

```
(E5, A5) → E5A5(E5A5, BD) → E5A5BD
```

最终得到：

```
[E4BDA0] [E5A5BD]
```

这两个 token 分别对应：

```
[你] [好]
```

此时 `"你好"` 从最初的 6 个 byte token，缩短成了 2 个 token。

---

**还可以继续合并**

如果 `"你好"` 在训练语料中出现得非常频繁，还可能学习：

```
(E4BDA0, E5A5BD) → E4BDA0E5A5BD
```

这样整个 `"你好"` 就变成了一个 token：

```
[你好]
```

因此，同一个字符串可能有三种情况：

```
没有学到合并：[E4] [BD] [A0] [E5] [A5] [BD]      6 个 token
学到了单字合并：[你] [好]                         2 个 token
学到了词语合并：[你好]                            1 个 token
```

具体是哪一种，取决于：

- 训练语料中出现频率
- 词表大小
- BPE 合并次数
- 预分词规则
- 合并规则的先后顺序
#### 新文本是怎样被编码的
假设 tokenizer 已经训练好了以下 merge 规则：

```
1. E4 + BD       → E4BD
2. E4BD + A0     → E4BDA0
3. E5 + A5       → E5A5
4. E5A5 + BD     → E5A5BD
5. E4BDA0 + E5A5BD → E4BDA0E5A5BD
```

现在输入：

```
你好你
```

##### 第一步：UTF-8 编码

```
你      好      你E4 BD A0 E5 A5 BD E4 BD A0
```

初始 token 序列：

```
[E4] [BD] [A0] [E5] [A5] [BD] [E4] [BD] [A0]
```

##### 第二步：应用 merge 规则

先把 `"你"` 和 `"好"` 的字节分别合并：

```
[E4BDA0] [E5A5BD] [E4BDA0]
```

再应用 `"你" + "好" → "你好"`：

```
[E4BDA0E5A5BD] [E4BDA0]
```

最终相当于：

```
[你好] [你]
```

假设词表中：

```
ID 4210 → E4BDA0E5A5BD → "你好"ID 672  → E4BDA0       → "你"
```

编码结果就是：

```
[4210, 672]
```

注意，这些 ID 是假设的。token ID 本身没有语义，只是词表中的编号。

#### 解码过程

解码恰好反过来。

假设模型输出：

```
[4210, 672]
```

首先查词表：

```
4210 → E4 BD A0 E5 A5 BD
672  → E4 BD A0
```

把字节拼接：

```
E4 BD A0 E5 A5 BD E4 BD A0
```

再用 UTF-8 解码：

```
bytes(...).decode("utf-8")
```

得到：

```
你好你
```

所以解码过程不是：

```
token ID → 字符
```

严格来说是：

```
token ID  
↓
一段字节序列
↓
拼接所有字节
↓
UTF-8 解码
↓
字符串
```

### GPT-2为什么还要做预分词

GPT-2 并不是直接对整篇文章的所有字节随意合并。

它通常先用正则表达式进行 pre-tokenization：

```
GPT2_PRETOKENIZE_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
```

例如：

```
你好 world!
```

可能先被切成：

```
"你好"" world""!"
```

注意 `" world"` 前面带有空格。

然后分别对每一块执行 UTF-8 编码和 BPE：

```
"你好"    → byte-level BPE" world"  → byte-level BPE"!"       → byte-level BPE
```

通常不会跨越这些预分词边界做合并。

也就是说，正常情况下不会把：

```
"你好" 的结尾 + " world" 的开头
```

合成一个 token。

预分词的作用包括：

- 控制 BPE 搜索范围
- 防止出现跨越任意单词和标点的奇怪 token
- 降低训练和编码复杂度
- 让空格、单词、数字、标点形成更合理的结构
### BPE和其他分词方法的区别

#### 1. Word-level：按完整单词分词

例如：

```
I love artificial intelligence
```

分成：

```
[I] [love] [artificial] [intelligence]
```

 优点

完整单词语义明确，序列短。

问题

词表会非常大，而且会遇到未登录词。

例如词表里有：

```
playplayer
```

但没有：

```
players
```

那么 `"players"` 可能直接变成：

```
[UNK]
```

对于中文还需要先确定怎么切词：

```
南京市长江大桥
```

可能切成：

```
南京市 / 长江大桥
```

也可能产生歧义。

---

#### 2. Character-level：按 Unicode 字符分词

例如：

```
你好AI
```

分成：

```
[你] [好] [A] [I]
```

一共 4 个 token。

 优点

- 不需要判断词语边界
- 中文处理直观
- 比 word-level 更少出现未登录词

 问题

Unicode 字符数量巨大。

除了中英文，还有：

```
𠮷😀𝕬éअم
```

如果字符没有出现在训练词表中，仍然可能出现 `[UNK]`。

此外，英文会被拆得很碎：

```
unbelievable
```

会变成很多字符 token，序列较长。

---

#### 3. 普通字符级 BPE

字符级 BPE 最开始以 Unicode 字符作为基本单位。

例如：

```
你好
```

初始就是：

```
[你] [好]
```

如果 `"你好"` 很高频，再合并成：

```
[你好]
```

它不会出现：

```
[E4] [BD]
```

这种半个 UTF-8 字符的 token。

**和 Byte-level BPE 的核心区别**

字符级 BPE：

```
初始词表 = 训练语料中出现的 Unicode 字符
```

Byte-level BPE：

```
初始词表 = 全部 256 个字节
```

因此 Byte-level BPE 可以表示任何合法 UTF-8 文本，而字符级 BPE 对没见过的字符可能无法处理。

---

#### 4. WordPiece

BERT 通常使用 WordPiece。

例如：

```
unbelievable
```

可能分成：

```
[un] [##believ] [##able]
```

WordPiece 和 BPE 都属于 subword tokenizer，但训练和编码方法不同。

**BPE**

训练时不断合并最高频相邻 token 对：

```
a + b → ab
```

编码时根据学习到的 merge 顺序执行合并。

**WordPiece**

训练目标通常更关注合并后的统计价值，而不只是原始频率。

编码时一般使用最长匹配：

```
优先寻找词表中最长的可匹配子串
```

例如先尝试完整单词，不行再逐渐缩短。

---

#### 5. Unigram tokenizer

Unigram LM 的思路和 BPE 相反。

BPE 是：

```
从小词表开始，不断合并
```

Unigram 是：

```
从较大的候选词表开始，不断删除不重要的 token
```

对一句话，Unigram 可能存在多种切法：

```
[你好] [世界][你] [好世界][你] [好] [世] [界]
```

然后根据概率模型选择整体概率较高的一种。

T5、部分 SentencePiece 模型会使用 Unigram。

---

#### 6. SentencePiece 是什么

SentencePiece 严格来说不是单独的一种分词算法，而是一个 tokenizer 训练框架。

它可以实现：

- BPE
- Unigram

它通常直接处理原始文本，并用特殊符号表示空格，例如：

```
▁hello
```

其中：

```
▁
```

表示单词前的空格或词边界。

现代 SentencePiece 也可以配置 byte fallback，在遇到未知 Unicode 字符时退化为字节表示。

### 为什么初始词表要定义为256个

因为 **byte-level BPE 把“字节”当作最小不可再分的基本单位**，而一个字节有 8 位：

28=2562^8 = 25628=256

所以一个字节一共有 256 种可能的取值：

```
00000000 ～ 11111111
```

也就是：

```
十进制：0 ～ 255十六进制：0x00 ～ 0xFF
```

因此初始词表必须包含这 256 种字节。

---

#### 1. 初始词表的含义

初始词表可以写成：

```
vocab = {    0: b"\x00",    1: b"\x01",    2: b"\x02",    ...    255: b"\xff",}
```

这里每个 token 对应一个单独字节：

```
token 65  → b"\x41" → A
token 97  → b"\x61" → a
token 228 → b"\xe4"
```

注意：

```
b"\xe4"
```

单独不是一个完整的中文字符，它只是某些 UTF-8 字符的一个组成字节。

例如：

```
你 → UTF-8 字节 E4 BD A0
```

在没有任何 BPE 合并的情况下：

```
"你" → [E4] [BD] [A0]
```

也就是由初始词表中的三个 token 表示。

---

#### 2. 为什么不能少于 256 个

如果初始词表少了某个字节，就可能无法表示某些文本。

假设初始词表只有：

```
0 ～ 127
```

这只是 ASCII 字节范围。

那么英文可以正常表示：

```
A → 0x41
```

但是中文 `"你"` 的 UTF-8 是：

```
E4 BD A0
```

十进制是：

```
228, 189, 160
```

这些值都超过了 127。

如果词表里没有这些基础字节，就无法表示 `"你"`。

同样，emoji：

```
😀 → F0 9F 98 80
```

也会因为缺少这些字节而无法编码。

所以包含全部 256 个字节，可以保证：

> 任何能够编码成字节序列的文本，都可以被 tokenizer 表示。

---

#### 3. 这 256 个 token 相当于“字母表”

可以把 byte-level BPE 类比为拼积木。

初始的 256 个字节 token 是最基础的积木：

```
0x00, 0x01, 0x02, ..., 0xFF
```

所有文本最终都可以拆成这些积木。

例如：

```
hello
```

UTF-8 字节为：

```
68 65 6C 6C 6F
```

最开始表示成：

```
[h] [e] [l] [l] [o]
```

BPE 训练后可能逐渐合并：

```
[h] [e] → [he][l] [l] → [ll][he] [ll] → [hell][hell] [o] → [hello]
```

初始基础积木仍然存在，只是在它们之上增加了更大的组合积木。

---

#### 4. 为什么不是直接把所有字符放进初始词表

一种直觉是：既然中文有 `"你"`、`"好"`，为什么不直接把所有 Unicode 字符放进初始词表？

因为 Unicode 字符非常多。

Unicode 码点范围最高到：

```
U+10FFFF
```

理论范围超过 100 万个码点。虽然并非全部已分配，但已分配字符仍远远超过 256 个，包括：

- 中文
- 英文
- 日文
- 韩文
- 阿拉伯文
- emoji
- 数学符号
- 生僻字
- 各种特殊符号

如果全部作为初始 token：

```
初始词表大小可能达到十几万甚至更多
```

这会带来几个问题：

1. 模型的 embedding 矩阵变大
2. 输出层变大
3. 许多极少见字符占用词表位置
4. 仍需处理组合字符和未来新增字符

而使用 256 个字节：

```
只用固定的 256 个基本单位
```

就能覆盖全部 UTF-8 文本。

---

#### 5. 为什么 256 个字节可以覆盖所有 Unicode 字符

因为 UTF-8 的作用就是：

> 把 Unicode 字符转换成由 0～255 组成的字节序列。

例如：

```
A  → 41
你 → E4 BD A0
😀 → F0 9F 98 80
```

无论字符多复杂，UTF-8 编码结果中的每一项都一定处于：

```
00 ～ FF
```

也就是十进制：

```
0 ～ 255
```

因此只要初始词表包含这 256 种字节，就能表达任意 UTF-8 字符串。

---

#### 6. 256 个初始 token 并不等于最终词表只有 256 个

256 只是初始大小。

假设目标词表大小是：

```
vocab_size = 10000
```

最开始：

```
256 个单字节 token
```

每执行一次 BPE merge，就产生一个新 token：

```
第 1 次合并 → 新增 token 256第 2 次合并 → 新增 token 257第 3 次合并 → 新增 token 258
```

如果没有特殊 token，那么需要执行：

10000−256=974410000 - 256 = 974410000−256=9744

次合并，最终得到 10000 个 token。

最终词表可能包括：

```
单字节 token：[E4][BD][A0]多字节 token：[E4 BD][E4 BD A0]       → 你[E4 BD A0 E5 A5 BD] → 你好英文组合：[th][ing][ hello]
```

所以 BPE 的意义不是替换掉原来的 256 个字节，而是在它们上面增加常见组合。

---

#### 7. 为什么保留原始 256 个 token

即使已经有了 `"你"` 这个完整 token，也不能删除：

```
E4、BD、A0
```

这些基础字节。

因为同一个字节还可能参与组成其他字符，而且还需要处理训练时没有见过的新字符。

假设训练数据里从未出现过某个生僻字：

```
𠮷
```

即使词表没有完整的 `"𠮷"` token，它仍然可以退化为 UTF-8 字节：

```
𠮷 → F0 A0 AE B7
```

于是 tokenizer 至少能编码成：

```
[F0] [A0] [AE] [B7]
```

这就是 byte-level tokenizer 几乎不会产生未知字符 `[UNK]` 的根本原因。

---

#### 8. 为什么不是 255 个或 257 个

因为一个 byte 的取值范围是：

```
0 ≤ byte ≤ 255
```

这里包括 0，所以数量是：

255−0+1=256255 - 0 + 1 = 256255−0+1=256

不是 255 个。

对应关系是：

```
第 1 种值：0第 2 种值：1...第 256 种值：255
```

257 个也没有必要，因为单个 byte 不存在第 257 种取值。

不过实际 tokenizer 的初始词表可能大于 256，因为还会额外加入特殊 token，例如：

```
<|endoftext|><pad><bos><eos>
```

例如：

```
256 个 byte token+ 1 个结束 token= 初始词表 257 个 token
```

这时额外 token 不是字节，而是人为定义的控制符号。

---

#### 9. 最核心的意义

初始词表设置为 256 个，主要有三个意义。

 **完备性**

任何字节序列都可以表示，不容易出现未知字符：

```
任意文本 → UTF-8 bytes → 256 个基础 token 的组合
```

**紧凑性**

不需要把十几万个 Unicode 字符全部加入初始词表。

**可扩展性**

BPE 可以在这 256 个基础单位上，学习高频字符、单词和短语：

```
基础字节 → 常见字符 → 常见词 → 高频字符串
```

可以概括成一句话：

> **256 个 byte token 是保证所有文本都“至少能被拆开表示”的底座，BPE merge 则负责让常见文本“表示得更短、更高效”。**

## 总结与延伸

这节课的收束点仍然是效率。Tokenization 是 compute efficiency：减少序列长度、让注意力更便宜；systems 是 compute/memory efficiency：减少数据搬运，让 GPU 更有效；data filtering 是 data efficiency：别把预算浪费在低质量或重复数据上；scaling laws 是 experiment efficiency：用小规模实验推断大规模设置；alignment 也会变成系统和数据效率问题，因为 rollout、打分和训练要协调。

可以把整节课压缩成一条路径：

1. **从零构建不是为了炫技**：它是为了在抽象失效时能下探到底层。
2. **训练语言模型是资源分配问题**：参数、token、FLOPs、显存、通信、数据质量都在互相竞争。
3. **tokenizer 是第一个效率折中**：它把原始文本切成模型可处理的单位，同时影响序列长度和词表稀疏性。
4. **BPE 是可逆、数据驱动、可 fallback 的折中**：常见片段合并，罕见片段拆细，不需要 UNK。
5. **未来即使去掉显式 tokenization，也不会去掉抽象需求**：模型仍需要把低层单位组织成更有计算价值的 chunk。

### 对自学 CS336 的建议

- 先把 `encode/decode` 的 round-trip 写对，再谈优化。
- 学 BPE 时手算一次 `the cat in the hat` 的 merge 过程，不要只背“合并最高频 pair”。
- 学 systems 前先接受一个事实：很多训练优化不是数学公式，而是减少数据移动。
- 学 scaling laws 时把对象从“单次模型配置”换成“随预算变化的 recipe”。
- 看作业时优先理解测试接口和资源约束，因为这门课的学习目标就是在约束下做正确工程判断。

### 拓展阅读

- Andrej Karpathy, Tokenization video：课程推荐的 tokenizer 入门材料。
- CS336 course website / Spring 2026 materials：配合作业看，会比单看视频更容易把机制落到代码。

![[Pasted image 20260607163951.png]]
![[Pasted image 20260607164005.png]]
![[Pasted image 20260607164025.png]]
![[Pasted image 20260607164039.png]]

![[Pasted image 20260607164618.png]]
