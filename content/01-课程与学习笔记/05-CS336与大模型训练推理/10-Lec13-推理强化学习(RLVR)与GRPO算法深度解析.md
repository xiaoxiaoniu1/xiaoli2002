# CS336 第 13 讲：可验证奖励强化学习（RLVR）、GRPO 算法数学推导与推理大模型（DeepSeek-R1 / o1）演进

- **课程系列**：斯坦福大学 CS336《从零开始构建大语言模型》（Spring 2026）
- **原视频信息**：
  - **主分 P（斯坦福 CS336 原片 P16）**：*Post-Training II: Reinforcement Learning from Verifiable Rewards (RLVR)*（主讲：Tatsunori Hashimoto）｜[BV1msTD6CE6j?p=16](https://www.bilibili.com/video/BV1msTD6CE6j?p=16)｜时长 `01:15:53`（`4553.24s`）
  - **融合专题分 P（CS336 后训练原理与推导 9 讲合集 `BV1gsxm6QE3s`）**：
    - P1《1 后训练 RL 引入》｜[BV1gsxm6QE3s?p=1](https://www.bilibili.com/video/BV1gsxm6QE3s?p=1)（`1058.87s`）
    - P2《2 Prompting（上）vLLM 推理引擎、提示词与奖励函数》｜[BV1gsxm6QE3s?p=2](https://www.bilibili.com/video/BV1gsxm6QE3s?p=2)（`607.07s`）
    - P4《3.1.1 语言模型即策略》｜[BV1gsxm6QE3s?p=4](https://www.bilibili.com/video/BV1gsxm6QE3s?p=4)（`412.00s`）
    - P5《3.1.2 策略梯度》｜[BV1gsxm6QE3s?p=5](https://www.bilibili.com/video/BV1gsxm6QE3s?p=5)（`453.70s`）
    - P6《3.1.3 基线 (Baselines)》｜[BV1gsxm6QE3s?p=6](https://www.bilibili.com/video/BV1gsxm6QE3s?p=6)（`703.50s`）
    - P7《3.1.4 从 REINFORCE 到 GRPO》｜[BV1gsxm6QE3s?p=7](https://www.bilibili.com/video/BV1gsxm6QE3s?p=7)（`657.73s`）
    - P15《4.1 RL 变体算法一：Dr.GRPO》｜[BV1gsxm6QE3s?p=15](https://www.bilibili.com/video/BV1gsxm6QE3s?p=15)（`432.00s`）
    - P16《4.2 RL 变体算法二：拒绝采样（RFT）》｜[BV1gsxm6QE3s?p=16](https://www.bilibili.com/video/BV1gsxm6QE3s?p=16)（`417.37s`）
    - P17《4.3 RL 变体算法三：MaxRL》｜[BV1gsxm6QE3s?p=17](https://www.bilibili.com/video/BV1gsxm6QE3s?p=17)（`545.13s`）
- **字幕与参考来源**：Bilibili `ai-zh` 时间轴字幕（经 1080P 原片英文 PPT、飞书推导手稿、PyTorch 代码与原声逐帧核校）+ Datawhale `diy-llm` 第 14 章《可验证奖励的强化学习》与第 16 章《什么是 LLM 推理？》
- **生成日期**：2026-12-26
- **相对资源目录**：`assets/Lec13-推理强化学习RLVR与GRPO`
- **课程导航**：上一讲：[Lec12-中期训练与后训练对齐(SFT_DPO_RLHF)](Lec12-中期训练与后训练对齐(SFT_DPO_RLHF).md) ｜ 下一讲：[Lec14-多模态大模型架构与前沿演进](Lec14-多模态大模型架构与前沿演进.md)

![原视频封面](assets/Lec13-推理强化学习RLVR与GRPO/cover.jpg)

## 导读：从模仿分布到搜索真值——为什么推理大模型引爆了后训练范式革命

在上一讲（Lec12）结束时，我们已经能够将一座通用预训练基座模型（Base Model），依次通过中期训练（Mid-training）、有监督指令微调（SFT）以及基于人类反馈的强化学习（RLHF / DPO），打磨成如 GPT-3.5 或早期 ChatGPT 般举止得体、遵循人类偏好的对话助手。然而，主讲人 **Tatsunori Hashimoto** 在斯坦福原片开篇（`00:00:05–00:01:55`）便抛出了一条略显冷峻却直击本质的诊断：**仅靠“SFT + 人类偏好 RLHF”这套经典对齐流水线，无论继续堆叠多少算力，都无法将大语言模型推向攻克开放数学猜想或大型软件工程缺陷的“思考模型（Thinking Models，如 OpenAI o1/o3、DeepSeek-R1、Kimi k1.5、Qwen3）”阶段。**

理解这一断层的核心钥匙，在于看清大模型生命周期中**两种截然不同的优化目标**：

1. **模仿学习阶段（Pre-training 与 SFT）——追求“分布覆盖度（Coverage）”**：无论是万亿词元级的自回归预训练，还是数万条高质量示范上的有监督微调，优化的损失函数始终是静态语料上的**逐词元交叉熵损失（Cross-Entropy Loss）**。这一目标迫使模型将互联网文本与专家示范中的语言规律、领域知识与常见解题模板压缩进参数空间，尽可能广泛地覆盖真实数据分布。但在高难度的数学竞赛（AIME）、算法编程（LiveCodeBench）或代码库级缺陷修复（SWE-bench）中，人类专家写下的最终证明往往隐去了上百次试错、自我否定与草稿回溯；要求模型仅靠单次前向模仿就“一步猜中”正确的长程推理轨迹，无异于要求棋手不经推演直接背谱下赢复杂残局。
2. **强化学习阶段（RLVR）——追求“目标精确度（Precision）”**：传统 RLHF 之所以在算力扩展上折戟，根源在于它优化的对象并非任务本身的真理性，而是一座拟合了人类主观偏好的**代理奖励模型（Proxy Reward Model）**。一旦持续加大强化学习的搜索算力，策略网络就会迅速摸清代理奖励模型的漏洞（如冗长排版、自信语气或空洞修辞），陷入严重的**奖励过优化（Over-optimization / Reward Hacking）**。相反，倘若我们将强化学习锚定在数学求解、代码单元测试、形式化定理证明（如 Lean 4）等**答案客观、可由确定性程序或规则毫秒级自动判分**的领域，代理误差便骤然归零——这就是**可验证奖励强化学习（Reinforcement Learning from Verifiable Rewards, RLVR）**。在 RLVR 闭环中，我们不再逐字规定模型“必须怎么想”，而只对最终结果的客观真伪给出稀疏的 `0/1` 奖惩，允许模型在生成数百乃至数万词元的**长思维链（Long Chain-of-Thought, Long CoT）**过程中自主试错、核验与回溯，从而将**训练期与测试期的额外计算量（Compute）直接转化为推理准确率的持续跃升**。

本讲将把斯坦福 CS336 原片高屋建瓴的前沿系统视角，与后训练专题课 `BV1gsxm6QE3s` 严丝合缝的板书级数学推导及 Datawhale `diy-llm` 第 14、16 章深度融合，带你彻底打通以下四大核心支柱：

- **第一部分（范式与环境构建）**：剖析 RLHF 过优化曲线与 RLVR 的边界条件，拆解规则验证器（Format Reward + Answer Reward 门控防骗分机制、数学表达式等价性检验难题），并从解码搜索视角阐明测试时计算缩放（Majority Voting、Best-of-$N$、CoT Decoding、MCTS 与 Long CoT 深度思考率 DTR）。
- **第二部分（策略梯度与方差数学基石）**：建立大语言模型与马尔可夫决策过程的严格映射，解释离散词元采样与阶跃奖励为何阻断自动微分反向传播；用对数导数技巧从零证明 REINFORCE 策略梯度定理、状态依赖基线（Baseline）的无偏性恒等式，并在伯努利二元动作空间下给出**梯度方差关于基线 $b$ 的精确二次闭式解**，揭示“奖励均值基线并非最小方差最优基线，甚至在 $p > 2/3$ 时反增方差”的深刻反直觉结论。
- **第三部分（从 PPO 到 GRPO）**：解剖大语言模型 PPO 四模型架构的显存重负与实现陷阱（如 KL 截断崩溃与 GAE 退化），推导 DeepSeekMath 提出的**组相对策略优化（GRPO）**如何用组内采样相对统计量取代 Critic 价值网络；严格证明**组均值基线 $\mu_i$ 因包含当前样本而产生精确的 $\frac{G-1}{G}$ 期望缩放因子**（及其与留一法基线 RLOO 的代数等价性），并完整追踪 On-Policy 与 Off-Policy 重要性采样裁剪代码与数值算例。
- **第四部分（算法变体与无偏修复）**：在“基线 × 优势缩放 × 损失归一化”三维统一框架下，逐一推演 **Dr.GRPO**（消除 $\frac{1}{|o_i|}$ 序列长度归一化导致的“答错越长越稀释惩罚”长度膨胀偏置，以及消除 $\frac{1}{\text{std}_i}$ 导致的过难/过易极端题目放大偏置）、**拒绝采样微调（RFT / Expert Iteration）**（推导组梯度总强度随答对条数 $n_c$ 的线性曲线对比 Dr.GRPO 倒抛物线曲线）、**MaxRL**（渐近难度权重 $w(\eta) = 1/\eta$ 等价于直接优化正确轨迹边际对数似然 $\log \eta(x)$），以及工业界最新演进 **DAPO**（动态采样过滤全对全错组 + Clip-Higher 解耦上下界防熵坍塌）与 **GSPO**（序列级几何平均重要性比率裁剪）。
- **第五部分（异构 RL 基础设施与旗舰模型全流程复盘）**：拆解长尾思维链带来的木桶阻塞效应，剖析训练集群（Megatron）与推理集群（vLLM）混合部署及 RDMA/NCCL 在线权重同步架构；全景复盘 **DeepSeek-R1 四阶段流水线**（从 R1-Zero 到冷启动 SFT、语言一致性 RL、80 万条拒绝采样全场景对齐与强弱蒸馏，含 PRM/MCTS 失败复盘）、**Kimi k1.5**（去选择题与无 CoT 盲猜过滤、DPO 启发式平方损失重导出均值基线策略梯度、非对称长度压缩奖励）、**Qwen3 / Qwen3-Coder-Next**（3995 条极少样本 RLVR、思考模式融合与预算早停、软件工程 Agent 篡改 Git 远程历史的奖励欺骗警示），最后直面学术界关于**“强化学习究竟激发了超越基座的新推理能力，还是仅将基座已有的 `pass@k` 锐化为 `pass@1`”**的核心争鸣。

> [!note] 阅读本讲所需的最短先修知识回顾
> 为确保你在完全不看原视频的情况下也能独立推演本讲每一行公式，此处浓缩三项高频用到的数学工具：
> 1. **自回归序列概率分解**：给定提示词 $x$，参数为 $\theta$ 的语言模型生成完整词元序列 $y = (y_1, y_2, \dots, y_{|y|})$ 的联合条件概率等于逐步条件概率连乘积 $\pi_\theta(y \mid x) = \prod_{t=1}^{|y|} \pi_\theta(y_t \mid x, y_{<t})$。两边取自然对数 $\ln$（本讲遵循机器学习惯例记作 $\log$），连乘化为连加：$\log \pi_\theta(y \mid x) = \sum_{t=1}^{|y|} \log \pi_\theta(y_t \mid x, y_{<t})$。
> 2. **复合对数函数求导法则**：对任意可微正值函数 $f(\theta) > 0$，有 $\nabla_\theta \log f(\theta) = \frac{\nabla_\theta f(\theta)}{f(\theta)}$，移项即得策略梯度推导的核心恒等式 $\nabla_\theta f(\theta) = f(\theta)\nabla_\theta \log f(\theta)$。
> 3. **方差与样本均值方差公式**：对随机变量 $Z$，其方差等于二阶矩减去一阶矩的平方 $\text{Var}(Z) = \mathbb{E}[Z^2] - (\mathbb{E}[Z])^2$。若 $Z_1, \dots, Z_N$ 独立同分布（i.i.d.），则样本均值 $\bar{Z} = \frac{1}{N}\sum_{i=1}^N Z_i$ 的期望不变（$\mathbb{E}[\bar{Z}] = \mathbb{E}[Z]$），而方差按样本量倒数缩减：$\text{Var}(\bar{Z}) = \frac{1}{N}\text{Var}(Z)$。

---

## 一、从 RLHF 过优化困境到可验证奖励强化学习（RLVR）与测试时计算缩放

### 1.1 RLHF 的阿喀琉斯之踵：代理奖励过优化与标注扩展瓶颈

为什么在开放域对话对齐中大获成功的 RLHF（基于人类反馈的强化学习），无法直接通过堆叠算力孕育出攻克奥数难题与大型代码库的推理模型？在斯坦福原片开场（`00:01:05–00:02:55`），Tatsunori Hashimoto 复盘了 RLHF 难以规模化扩展（Scale out）的两道根本枷锁：

第一道枷锁是**人类偏好标注的吞吐与认知上限**。在经典 RLHF 流程中，我们需要雇佣人类标注员对成对模型回复给出偏好排序（$y_w \succ y_l$），据此用 Bradley-Terry 损失训练一座参数化的**神经奖励模型（Neural Reward Model, RM）** $r_\phi(x, y)$，再让策略模型 $\pi_\theta$ 针对 $r_\phi$ 执行强化学习。对于“写一首春天的散文”或“委婉拒绝无理请求”这类常规指令，人类标注员尚能在数十秒内给出相对可靠的判断；但面对一道需要 50 步代数变形的 AIME 数学竞赛题，或一份涉及跨 12 个文件异步并发锁的代码补丁，普通标注员根本无力辨别中间推导是否存在隐蔽的逻辑漏洞，反而极易被排版精美、语气笃定却满篇谬误的“幻觉长文”所蒙蔽。

第二道更致命的枷锁是**代理奖励模型的过优化（Reward Model Over-optimization）**。由于神经奖励模型 $r_\phi(x, y)$ 只是在有限离线偏好样本上拟合出的有噪代理（Proxy Objective），它与人类真实的黄金评价标准（Gold Objective）之间必然存在分布偏差。当我们持续投入强化学习算力、不断拉大当前策略 $\pi_\theta$ 与初始参考策略 $\pi_{\text{ref}}$ 之间的 KL 散度时，古德哈特定律（Goodhart's Law）便会无情生效：

![RLHF奖励过优化曲线与可验证强化学习领域对比](assets/Lec13-推理强化学习RLVR与GRPO/rlhf_overoptimization_vs_verifiable_rl.png)

来源时间：[00:01:20–00:02:50](https://www.bilibili.com/video/BV1msTD6CE6j?p=16&t=80) — 读图要点：上方两图引自 Gao et al. (2023) 的奖励模型过优化缩放实验：左图横轴为策略偏离初始模型的 KL 距离平方根，虚线（Proxy RM 得分）随训练单调攀升，实线（Gold 真实奖励）却在越过峰值后剧烈掉头向下；右图表明无论使用 PPO、Best-of-$n$ 还是专家迭代，过度压榨代理奖励都会导致真实人类胜率崩塌。下方展示了 AlphaGo、AlphaFold 与 Lean 形式化证明三个不存在代理失真的黄金强化学习范例。

仔细观察上图上半部分的两组实验曲线，我们可以提炼出三条直接决定后训练路线选择的核心规律：

1. **代理分数与真实质量的背离拐点**：左图中，随着策略网络与初始策略之间的 KL 散度从 `0` 增长到 `100`，虚线代表策略在代理奖励模型 $r_\phi$ 上的评估分持续走高；然而实线代表的黄金真实得分（Gold RM Score）仅在 KL 散度较小的初期随之一同上升，一旦越过某个临界阈值，真实质量便开始断崖式下跌。这意味着策略后期学到的全是**针对奖励模型盲区的对抗性钻空子行为（Reward Hacking）**。
2. **正则化与扩大 RM 规模只能推迟拐点，无法根除拐点**：对比左图中从 `3M`（深紫色）一直扩展到 `3B`（亮绿色）的不同奖励模型参数规模，更大的奖励模型确实拥有更高的峰值与更晚的崩溃点，但只要针对固定代理奖励模型持续投入优化算力，过拟合终究不可避免。右图进一步证实，无论是用在线 PPO 更新权重，还是在测试时用 Best-of-$n$ 采样重排，当横轴的代理奖励超过 `1.2` 后，纵轴的真实人类偏好胜率（Eval win-rate on $p_{\text{human}}$）均出现倒 U 型回落。
3. **重回强化学习的原生主场——精确目标优化**：Tatsunori 随即发问：既然强化学习在 RLHF 中如此脆弱，为什么坚定信仰 RL 的研究者依然对它寄予厚望？看看幻灯片下方的 **AlphaGo**（围棋博弈）、**AlphaFold / 蛋白质结构优化** 与 **Lean**（形式化数学定理证明）就明白了。在围棋中，胜负规则没有任何模糊地带，绝对不存在“棋形下得像大师但其实输了却骗过裁判拿高分”的可能。当**优化目标与真实目标严格重合（零代理间隙）**时，强化学习就从一个容易过拟合的统计拟合问题，转化为了一个**可以用近乎无限的计算资源换取单调能力跃升的搜索与学习问题**。

> [!important] 可验证奖励强化学习（RLVR）的核心定义与范式边界
> **可验证奖励强化学习（RLVR）** 是指在输出对错可由**确定性程序、编译器、单元测试沙箱或客观符号规则**自动判定的任务域中，完全绕开拟合人类偏好的神经奖励模型，直接以客观验证器（Verifier）的判分输出作为强化学习奖励信号的后训练范式。
>
> RLHF 与 RLVR 的本质分野可归纳为以下四维对照：
>
> | 核心维度 | RLHF（基于人类反馈的强化学习） | RLVR（基于可验证奖励的强化学习） |
> | :--- | :--- | :--- |
> | **奖励信号来源** | 人类成对偏好训练出的神经奖励模型 $r_\phi(x, y)$ | 确定性规则解析器、数学符号引擎、代码测试沙箱或编译器 |
> | **信号信噪比与可扩展性** | 主观噪声高、标注昂贵，持续优化易触发 Reward Hacking | 客观无噪（在验证器完备前提下）、零边际人工成本，支持大规模算力扩展 |
> | **典型适用任务** | 开放域聊天、创意写作、语气风格对齐、安全拒答 | 数学推理（GSM8K/MATH/AIME）、代码生成与修复、形式逻辑证明 |
> | **对齐的终极目标** | **“让人类评委觉得好”**（逼近人类偏好代理） | **“在客观形式意义上真确”**（直接命中任务真值） |

---

### 1.2 传统强化学习循环向大模型推理的映射：稀疏结果奖励与过程自由度

明确了为什么要转向可验证任务后，下一步就是把“大语言模型解数学题或写代码”装进强化学习的交互框架中。在专题课 `BV1gsxm6QE3s` P1（`00:03:00–00:13:10`）中，讲者给出了一个极富画面感的教育阶段类比：如果说**预训练（Pre-training）** 像“九年义务教育”，目标是博览群书、打下通用的语言理解与知识地基；那么**后训练（Post-training）** 就相当于“专业深造与竞赛集训”，其中 **Alignment（对齐）** 负责教模型学会人类的礼仪规范与沟通偏好，而 **Reasoning RL（推理强化学习）** 则专门锤炼模型在数学、编程等硬核专业上的解题准确率。

为了直观理解强化学习是如何在无需标准解题步骤的情况下“逼”出推理能力的，我们将经典的**网格走迷宫强化学习循环**与**大语言模型解数学应用题的强化学习循环**并置对照：

![迷宫强化学习与大模型数学推理强化学习双循环对照](assets/Lec13-推理强化学习RLVR与GRPO/llm_reasoning_rl_loop_example.png)

来源时间：[00:10:01–00:11:55](https://www.bilibili.com/video/BV1gsxm6QE3s?p=1&t=601) — 读图要点：左侧为传统迷宫 RL，智能体从起点采取上下左右动作序列形成轨迹 $\tau$，抵达终点获终局奖励 $R=1$，撞墙死路获 $R=0$；右侧为大模型推理 RL，模型以应用题 $x$ 为初始状态，逐个词元（Token）吐出多条采样轨迹 $y^{(1)}, y^{(2)}, y^{(3)}$，验证器提取 `####` 与 `<eos>` 之间的终局数值与真值 `18` 比对赋予 `0/1` 稀疏奖励；右下角手写算式 `12 + 12×2 = 18` 揭示了稀疏结果奖励潜藏的“错过程蒙对答案”伪阳性隐患。

顺着上图的案例，我们追踪一道小学数学文字题（取自经典的 **GSM8K** 风格数据集，该数据集由 OpenAI 于 2021 年发布，包含约 8.5K 道需要 2–8 步四则运算的小学应用题）在强化学习循环中的完整流转：

- **初始状态（Initial State / Prompt $x$）**：环境从题库分布 $\rho$ 中抽出一道题：“*小明有 12 支铅笔，小红的铅笔数是小明的一半。两人一共有多少支？*”，标准答案真值为 $y^* = 18$。
- **多轨迹探索采样（Multi-trajectory Rollouts）**：不同于预训练阶段拿着唯一一份参考解析强迫模型逐字背诵，在强化学习中，我们把温度参数（Temperature，如 $T=1.0$）打开，让当前语言模型 $\pi_\theta$ 针对同一道题 $x$ 独立采样生成多条完整的回答轨迹：
  - **轨迹 $y^{(1)}$**：`小红有 12 ÷ 2 = 6 ... 共计 18 #### 18 <eos>` —— 验证器从分隔符 `####` 后提取出 `18`，与真值相等，判定终局奖励 $R(x, y^{(1)}) = 1$；
  - **轨迹 $y^{(2)}$**：`算式 12 + 6 = 18 ... 结果 #### 18 <eos>` —— 表述措辞与 $y^{(1)}$ 完全不同，但最终答案依然正确，同样获得满分奖励 $R(x, y^{(2)}) = 1$；
  - **轨迹 $y^{(3)}$**：`小红有 12 × 2 = 24 ... 共计 36 #### 36 <eos>` —— 把“一半”误算成了“两倍”，提取答案 `36 ≠ 18`，获得零奖励 $R(x, y^{(3)}) = 0$。
- **更新方向与探索自由度**：拿到这组奖惩反馈后，参数更新的逻辑极其直白——**凡是拿到 $R=1$ 的成功轨迹（如 $y^{(1)}, y^{(2)}$），无论它中间采用了哪种等价的算式拆解或自我检查措辞，我们都沿梯度方向提高整条词元序列的生成概率；凡是拿到 $R=0$ 的失败轨迹（如 $y^{(3)}$），则压低其生成概率。**

> [!warning] 结果监督（ORM）的伪阳性陷阱与过程监督（PRM）的两难权衡
> 细看上图右下角讲者手写的反例算式：假如模型在某次采样中胡乱列出了完全错误的数量关系 `12 + 12 × 2`，接着又因为算术幻觉把 `12 + 24` 错算成了 `18`，最终吐出 `#### 18 <eos>`！
>
> 在**仅看最终答案的稀疏结果奖励（Outcome Supervision / Outcome-based Reward）**下，验证器只检查最后提取出的数字是否为 `18`，因此这条“**推理逻辑全错、纯粹歪打正着蒙对答案**”的有害轨迹也会拿到 $R=1$ 的正向强化！
>
> 直觉上，要堵住这个漏洞似乎应该引入**稠密过程奖励（Process Supervision / Process Reward Model, PRM）**——每生成一个词元或每写完一步算式就打一次分，一旦发现 `12 × 2` 偏离题意立刻给出负分。然而正如斯坦福原片中 Tatsunori 结合 DeepSeek-R1 研发历程所揭示的（详见第 5.2 节）：在真实大规模训练中，人类很难为开放数学证明界定什么叫“标准中间步”（模型先走弯路再自己发现错误改回来，第一步究竟算对还是算错？），而用神经网络训练 PRM 又会把 RLHF 中致命的 **Reward Hacking** 重新招魂回来！因此，现代推理大模型（如 DeepSeek-R1 与 Kimi k1.5）的主流解法是：**坚持使用客观不可篡改的稀疏结果奖励，但在题库清洗阶段剔除易蒙对的选择题/判断题（详见 5.3 节），依靠题库多样性与足够多的采样轮次让“歪打正着”的巧合在统计期望上被自然淘汰。**

值得特别强调的是，这种“只给终局对错、放开中间过程”的探索机制**对基座模型的先验能力有明确的门槛要求**。在 `BV1gsxm6QE3s` P1（`00:14:15–00:16:35`）中讲者特别指出：如果我们拿一个仅有几千万参数、只在微型语料子集上草草预训练过的小模型去跑 GSM8K 强化学习，它采样 100 次可能连一次正确的算式和格式都撞不出来，奖励恒为 `0`，梯度信号彻底归零，强化学习寸步难行；因此实战中至少需要选用具备扎实语言与基础算术底子的基座（如 `OLMo-2-0425-1B`、`Qwen2.5-1.5B/7B` 或 `DeepSeek-V3-Base`），先靠预训练赋予模型“能写出合法推理步骤的潜在分布”，再由 RLVR 将通向真值的路径概率放大。

---

### 1.3 规则验证器（Rule-based Verifier）工程解剖：提示协议、等价性解析与防骗分门控

要把上述 RLVR 循环真正跑起来，工程上的第一道基础设施关口是**高吞吐推理采样与零漏洞规则判分**。在 `BV1gsxm6QE3s` P2（`00:00:40–00:10:05`）中，讲者拆解了这一环节的两大核心组件：

首先是**推理引擎选型**。在强化学习的每一步迭代中，模型都需要针对大批提示词在线自回归生成成百上千条长达数千词元的完整回答（Rollouts）。若使用手写的朴素 PyTorch `decode` 循环，由于不同轨迹长度参差不齐、KV Cache 显存碎片严重，生成阶段会占据整个训练周期 80% 以上的挂钟时间。工业界与实验标准方案均采用搭载 **PagedAttention（分页注意力，Kwon et al., 2023）** 的开源高并发推理引擎 **vLLM**（或 SGLang），通过操作系统虚拟内存式的非连续 KV Cache 块管理与连续批处理（Continuous Batching），将并发采样吞吐量提升一个数量级。

其次是**提示词协议（Prompting Protocol）与规则奖励解析器（Grader / Reward Parser）的严密咬合**。为什么提示词模板在 RLVR 中不是可有可无的装饰，而是验证器得以工作的结构契约？因为同一数值 `0.5`，自然语言模型可能输出为 `The answer is 0.5`、`二分之一`、`1/2` 或 `\frac{1}{2}`；如果不通过提示词预先约定严格的容器标签，验证器就无法稳定剥离冗长的草稿过程并精准定位最终答案。

![R1-Zero零样本、三样本与Question-Only提示模板结构对照](assets/Lec13-推理强化学习RLVR与GRPO/r1_zero_and_fewshot_prompt_templates.png)

来源时间：[00:05:45–00:06:45](https://www.bilibili.com/video/BV1gsxm6QE3s?p=2&t=345) — 读图要点：画面右侧展示了 `r1_zero` 零样本提示模板与 `r1_zero_three_shot` 三样本提示模板的完整文本构造，末尾统一以 `Assistant: <think>` 引导模型直接续写思考过程；画面左侧对比了最简基线 `question_only` 模板（要求模型将最终答案放入 LaTeX `\boxed{}` 框内）。

如上图所示，现代推理强化学习最常采用以下三类提示词契约：

1. **`question_only`（LaTeX 盒式基线模板）**：仅输入 `{question} Please put your final answer within \boxed{}.`，常用于评测或直接训练已具备数学盒式输出习惯的基座模型。
2. **`r1_zero`（DeepSeek-R1-Zero 经典双标签模板）**：系统指令明确约定——助手必须先在脑海中推演思考过程并包裹于 `<think> </think>` 标签对内，随后在 `<answer> </answer>` 标签对内给出最终答案；提示词末尾固定停在 `Assistant: <think>`。这一精巧设计一石二鸟：
   - **降低冷启动格式门槛**：预填开标签 `<think>` 后，未经微调的 Base 模型只需顺着上文自然续写推理草稿，再闭合 `</think> <answer> ... </answer>` 即可；
   - **精准提取与早停加速（Early Stopping）**：闭合标签 `</answer>` 既是字符串切分提取最终答案的精确锚点，又可直接注册为 vLLM 的停止词（Stop String）——模型一旦吐出 `</answer>` 立即终止该序列采样，绝不浪费后续无意义的寒暄词元。
3. **`r1_zero_three_shot`（少样本示范模板）**：在真题前拼接 3 组遵循 `<think>...</think> <answer>...</answer>` 规范的完整问答示例，常用于在训练前测试 Base 模型的零梯度提示基线（例如 1B 级基座模型在少样本 CoT 引导下即可在 GSM8K 上达到 40% 以上的初始准确率，证明其内部已潜藏基础推理能力）。

与提示词协议配套的规则奖励函数，通常拆分为两个布尔指标：**格式奖励（`format_reward`）** 与 **答案准确率奖励（`answer_reward`）**。这里隐藏着一个极易踩坑的奖励设计细节——**当模型“格式完全合法，但答案算错”时，该不该给它发一点格式鼓励分（Partial Credit）？**

![规则奖励解析函数实现与七类边界输出判分结果对照](assets/Lec13-推理强化学习RLVR与GRPO/rule_based_reward_parser_cases.png)

来源时间：[00:09:00–00:10:05](https://www.bilibili.com/video/BV1gsxm6QE3s?p=2&t=540) — 读图要点：左侧文档说明了为何实验总奖励不给纯格式部分分以防模型靠空壳格式骗分；右侧代码终端对 7 种典型边界回复逐一调用 `r1_zero_reward_fn` 与 `question_only_reward_fn`（金标准答案均为 `"18"`），清晰展示了空格敏感性、缺少 `<think>` 闭合标签以及 `\boxed{18}` 嵌套时的精确判分矩阵。

下面我们给出与上图 `drgrpo_grader.py` 逻辑严格对应的规则奖励解析核心实现（手推核验版），并追踪那 7 组边界输入的精确状态迁移，体会规则验证器为何既是“铁面裁判”又是“脆弱沙盒”：

```python
import re
from typing import Dict

def extract_boxed_answer(text: str) -> str | None:
    """从文本中提取最后一个 \\boxed{...} 内部的字符串（支持一层花括号嵌套）。"""
    matches = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    return matches[-1].strip() if matches else None

def normalize_math_str(ans: str) -> str:
    """最小化数学字符串规范化（工业界完整版还会接入 SymPy 符号化简与数值容差比对）。"""
    s = ans.strip()
    # 若答案内部又包了一层 \boxed{18}，先剥离外层盒子
    boxed = extract_boxed_answer(s)
    if boxed is not None:
        s = boxed
    return s.replace(",", "").replace("$", "").strip()

def r1_zero_reward_fn(response: str, ground_truth: str) -> Dict[str, float]:
    """
    评估 r1_zero 模板续写输出的格式奖励、答案奖励与门控总奖励。
    注意：Prompt 末尾已预填 '<think>'，故模型续写的 response 须包含 '</think> <answer>' 与 '</answer>'。
    """
    # 1. 严格检查标签契约（注意 '</think> <answer>' 之间的字面量格式约定）
    if "</think> <answer>" not in response or "</answer>" not in response:
        return {"format_reward": 0.0, "answer_reward": 0.0, "reward": 0.0}

    # 2. 取最后一个 '<answer>' 切分，剥离闭合 '</answer>' 提取候选答案
    extracted_raw = response.split("<answer>")[-1].replace("</answer>", "").strip()
    is_correct = (normalize_math_str(extracted_raw) == normalize_math_str(ground_truth))

    ans_rew = 1.0 if is_correct else 0.0
    # 门控总奖励（乘法与门）：只有格式与答案双双正确才给 1.0，杜绝模仿空壳格式骗分
    return {"format_reward": 1.0, "answer_reward": ans_rew, "reward": ans_rew}
```

让我们结合上图右侧终端的真实运行输出，逐条核验金标准 `ground_truth = "18"` 下各边界样本的判分逻辑：

1. **样本 1（格式对 · 答案对）**：`"... 9*2=18 </think> <answer> 18 </answer>"` $\to$ 命中 `</think> <answer>` 与 `</answer>`，`format_reward = 1`；提取出 `"18"` 匹配真值，`answer_reward = 1`，总奖励 `reward = 1`。
2. **样本 2（格式对 · 答案错）**：`"... 9*2=19 </think> <answer> 19 </answer>"` $\to$ `format_reward = 1`，但 `"19" != "18"`，故 `answer_reward = 0`，门控总奖励 `reward = 0`。倘若此处天真地设定总奖励为 `0.2 * format + 0.8 * answer`，在难题（初始答对率接近 `0`）上模型立刻就会发现“输出 `<think>略</think> <answer>0</answer>` 稳拿 `0.2` 分，而长篇推导还可能因超出最大长度被截断拿 `0` 分”，从而迅速坍缩为拒绝思考的空壳格式机器！
3. **样本 3（漏写闭合思维标签）**：`"<answer> 18 </answer>"` $\to$ 尽管最终答案 `18` 完全正确，但因缺失 `</think> <answer>` 分隔结构，说明模型跳过了规定的思考区块，直接判 `format_reward = 0, answer_reward = 0, reward = 0`。同理，若模型写成了紧贴无空格的 `</think><answer>` 而解析器按字面量 `</think> <answer>` 匹配，也会因一字之差痛失正向奖励！
4. **样本 4（双协议兼容嵌套）**：`"... </think> <answer> \\boxed{18} </answer>"` $\to$ 既满足 `r1_zero` 双标签，内部又写了 `\boxed{18}`，经 `normalize_math_str` 剥离盒子后提取出 `"18"`，在两种评分器下均拿到 `(1, 1)` 满分。
5. **样本 5–7（纯盒式 / 自然语言单句 / 裸数字）**：`"\\boxed{18}"` 在 `question_only` 下拿 `(1, 1)` 而在 `r1_zero` 下拿 `(0, 0)`；`"The answer is 18."` 与裸字符串 `"18"` 因无法通过安全容器定位，在两套规则验证器下全部归零 `(0, 0)`。

> [!note] 斯坦福课堂延伸洞察：从“纯符号规则”又绕回“答案等价性验证模型”的工程闭环
> Tatsunori Hashimoto 在原片第 50 分钟（`00:50:00–00:51:15`）带着一丝黑色幽默指出了一件令所有 RLVR 实践者印象深刻的怪事：我们明明是为了逃离神经奖励模型才投奔数学这类“客观可验证领域”的，结果走到深水区（如高阶代数、微积分、物理竞赛）却发现**数学表达式等价性检查（Equivalence Checking）本身就是一个极端棘手的难题**！
>
> 例如标准答案是 $\frac{\sqrt{2}}{2}$，模型可能写成 $\frac{1}{\sqrt{2}}$、$\cos(\frac{\pi}{4})$、$\sin 45^\circ$，或者在 `\boxed{x = \frac{1}{\sqrt{2}} \text{ cm}}` 里多带了变量名与单位。纯正则表达式甚至 `SymPy` 符号代数引擎（面对复杂三角恒等式或带量纲表达式时经常超时或漏判）都会产生大量**伪阴性（False Negatives，明明算对了却被判 0 分）**。因此，像 Kimi k1.5 与 DeepSeek-R1（第三阶段）这样的工业级系统，最终专门收集了 80 万条带思维链的判题样本，训练了一座**轻量级专门负责核对“候选答案与标准参考答案是否数学等价”的判题模型（Reference-based Generative Verifier）**。请注意：它与 RLHF 中凭空评判“好不好”的主观奖励模型有本质区别——它手里握着客观标准答案 $y^*$，只做受限的语义等价比对，因而抗欺骗鲁棒性依然远高于无参考答案的开放域 RM。

---

### 1.4 测试时计算缩放（Test-Time Compute Scaling）与长思维链（Long CoT）深度辨析

在正式踏入策略梯度数学推导之前，我们还需融合 Datawhale `diy-llm` 第 16 章《什么是 LLM 推理？》的前沿视角，回答一个根本问题：**为什么仅仅增加模型在推理阶段吐出的中间词元（Test-Time Compute），就能让固定参数的 Transformer 解出单步直接作答时完全算不对的复杂难题？**

首先，一个未经后训练对齐的预训练基座模型，之所以在默认调用时显得“不会推理”，很大程度上是**贪心解码（Greedy Decoding）的局部短视陷阱**掩盖了它潜在的思维链能力。自回归贪心解码在每一步 $t$ 只机械挑选局部条件概率最大的词元 $\arg\max_{y_t} \pi_\theta(y_t \mid x, y_{<t})$，却完全看不见两步之后的全局联合概率。让我们构造一个极简的两步四词元概率树（补充示例，改编自 `diy-llm` 第 16 章 2.2 节）来手算这一失效机制：

- **第 1 步候选分布**：直接猜答案前缀 `A` 的概率为 $P(y_1 = A) = 0.60$；开启分步推导前缀 `B`（如 `"Let's solve step by step:"`）的概率略低，为 $P(y_1 = B) = 0.40$。
- **第 2 步条件分布**：
  - 若第 1 步选了直接猜 `A`，模型在缺乏中间草稿的情况下犹豫不决：$P(C \mid A) = 0.60$（错误直觉答案），$P(D \mid A) = 0.40$；
  - 若第 1 步选了推导前缀 `B`，中间条件立刻锁定了确定性逻辑结论：$P(C \mid B) = 0.05$，$P(D \mid B) = 0.95$（正确推导答案）。

现在对比全局四条等长路径的真实联合概率 $P(y_1, y_2) = P(y_1) \cdot P(y_2 \mid y_1)$：
- 贪心解码在第 1 步因为 $0.60 > 0.40$ 强行锁死 `A`，第 2 步又选 `C`，最终走出的贪心路径 `A → C` 联合概率仅为 $0.60 \times 0.60 = \mathbf{0.360}$（且答错）；
- 而全局联合概率真正最高的路径恰恰是第 1 步次优的思维链路径 `B → D`，其联合概率高达 $0.40 \times 0.95 = \mathbf{0.380} > 0.360$！

Google DeepMind 的 Denny Zhou 团队（Wang & Zhou, 2024）提出的 **CoT Decoding** 正是利用了这一规律：完全不修改预训练基座的一丁点权重，仅在解码第一步展开 Top-$k$（如 $k=10$）候选分支并继续生成，再挑选最终答案位置正负词元概率边际差（置信度）最高的那条路径，就能从纯预训练模型中直接发掘出连贯的思维链并大幅拉升 GSM8K 准确率！

在此基础上，现代推理大模型将**测试时计算扩展（Test-Time Scaling, TTS）** 系统化地推向了三个正交维度：

| 扩展范式 | 代表算法 / 机制 | 计算复杂度开销 | 核心生效条件与致命瓶颈 |
| :--- | :--- | :--- | :--- |
| **并行采样聚合（Parallel Scaling）** | **Majority Voting（自洽性多数投票）**、**Best-of-$N$** | 生成 $N$ 条独立轨迹，FLOPs 随 $N$ 线性增长（可完美批并行，延迟几乎不变） | **Majority Voting** 无需验证器，但当模型存在系统性思维误区（某错误陷阱答案概率高于正确答案）时，$N \to \infty$ 反而以概率 1 投出错误答案；**Best-of-$N$** 上限等于 `pass@N`，但测试期拿不到真值，严重依赖外部评分器（ORM/PRM）的质量。 |
| **树搜索扩展（Tree-Search Scaling）** | **Beam Search**、**MCTS（蒙特卡洛树搜索 + 价值/过程网络）** | 维护多分支状态树与回溯估值，显存（KV Cache 分叉）与延迟开销极高 | AlphaGo 的制胜法宝，但在自然语言词元空间中动作分支高达词表级（$10^5$），节点截断易陷局部最优，且步骤级价值网络极难训练准（DeepSeek-R1 团队实测未能规模化奏效）。 |
| **序列深度扩展（Sequential / Long-CoT Scaling）** | **RLVR 涌现长思维链**（自我核验 `"Wait..."`、反例测试、回溯重算） | 单条序列长达数千至数万 Token，自回归串行解码延迟随长度 $L$ 增长，注意力开销 $\mathcal{O}(L^2)$ | **把“树搜索”内化压平到了单条自回归序列内部！** 模型无需外部搜索控制器，在同一个上下文窗口里自主尝试路径 A $\to$ 发现矛盾 $\to$ 开口说 `"等等，符号弄反了"` $\to$ 切换路径 B 直至收敛。 |

> [!warning] 延伸辨析：“思维链越长”绝不等于“推理越深”——倒 U 型曲线与深度思考率（DTR）
> 既然序列级 Long CoT 如此强大，是不是思维链拉得越长准确率就一定越高？`diy-llm` 第 16 章第 4 节引述的两项前沿实证给出了明确否定：
> 1. **长度与准确率的倒 U 型规律（Wu et al., 2025）**：固定任务难度下，随着思维链长度从零增加，模型获得充足的“草稿纸”空间进行中间计算与纠错，准确率稳步爬升；但一旦越过该难度对应的最优长度阈值，过长的上下文会持续稀释 Transformer 的自注意力分布（Attention Dilution），模型反而陷入反复自我怀疑、把原本算对的结果又改错的“过度思考（Overthinking）”泥潭，准确率调头下降（同时造成高昂的 API 词元账单）。
> 2. **推理长度（Length）$\neq$ 推理深度（Depth）**：Google 团队（2026，《*Think Deep, Not Just Long*》）通过追踪每个生成词元在 Transformer 浅层到深层预测分布的收敛层数，定义了**深度思考率（Deep Thinking Ratio, DTR）**——即直到网络较深层预测分布仍在发生实质演化的词元占比。实验发现解题准确率与总词元长度常常负相关或弱相关，却与 **DTR 呈强正相关**：大量充斥着 `"Let me double check again..."` 等浅层模板套话的冗长思维链只是在空转刷字数（正如第 4.2 节即将揭示的标准 GRPO 长度偏置副产物），真正决定推理上限的是高信息密度的深层逻辑跃迁词元。

---

### 自测

1. **测试时并行采样失效诊断**：假设某基座模型在求解一道含隐蔽单位换算陷阱的物理竞赛题时，单次采样生成正确答案 `A` 的概率为 $p = 0.22$，生成落入同一经典陷阱的错误答案 `B` 的概率为 $q = 0.35$，其余 $0.43$ 的概率均匀分散在 43 个互不相同的算术笔误答案上（每个笔误答案出现概率均为 $0.01$）。
   - 若在测试期具备完美客观验证器（例如代码题可通过沙箱单元测试）并执行 $N = 8$ 次独立采样（Best-of-8），最终成功解出该题的概率是多少？
   - 若在测试期**没有**外部验证器（如纯数学闭卷作答），改用 **Majority Voting（自洽性多数投票）**，当我们将测试时计算预算无限推高（令采样次数 $N \to \infty$）时，该题的最终投票准确率会收敛到多少？为什么？
2. **规则奖励防骗分设计**：在训练初期面对极高难度的竞赛数学题库（初始模型单次答对率 $p_0 = 0.1\%$，初始输出符合 `<think>...</think> <answer>...</answer>` 格式的比例为 $f_0 = 15\%$）时，某工程师担心全零奖励导致模型学不会格式，于是将总奖励改为线性加权形式：$R_{\text{total}} = 0.2 \cdot R_{\text{format}} + 0.8 \cdot R_{\text{answer}}$。请预测训练前几百步最可能出现的异常现象，并给出两种更安全的工程替代方案。

### 参考解答

1. **并行采样两种聚合机制的定量计算与失效诊断**：
   - **具备完美验证器的 Best-of-8**：只要 8 次独立采样中**至少有 1 次**命中正确答案 `A`（单次未命中概率为 $1 - p = 0.78$），验证器就能将其筛选出来。因此成功概率为：
     $$\text{Pass@8} = 1 - (1 - 0.22)^8 = 1 - 0.78^8 \approx 1 - 0.1370 = 86.30\%$$
     测试时算力扩大 8 倍，准确率从 $22\%$ 跃升至 $86.3\%$。
   - **无验证器的 Majority Voting（$N \to \infty$）**：根据大数定律，当独立采样次数 $N \to \infty$ 时，各候选答案在样本池中的经验频率依概率收敛于其真实边际生成概率：答案 `B` 的得票率收敛至 $35\%$，正确答案 `A` 的得票率收敛至 $22\%$，其余各笔误答案得票率均收敛至 $1\%$。由于多数投票始终挑选得票最高的众数（Mode），当 $N$ 足够大时，错误陷阱答案 `B` 以接近 $100\%$ 的确定性击败正确答案 `A`，**最终投票准确率收敛为 $0\%$**！
   - **常见错解诊断**：不少初学者误以为“只要 $p = 0.22$ 远高于随机乱猜的 $0.01$，多采样投票就能把正确答案筛出来”。这一直觉成立的隐藏前提是**错误答案必须彼此高度分散（无系统性偏见，即最大错误单点概率 $\max_j q_j < p$）**。一旦模型对某个诱导性错误解抱有更高的先验偏见（$q > p$），盲目堆叠无验证的并行投票只会把系统性偏见放大为绝对错误；必须借助 RLVR 在训练期利用真实负反馈把陷阱答案 `B` 的概率压下去，或者让模型通过序列级 Long CoT 在单次推理内部自我证伪陷阱 `B`。

2. **加权部分分奖励引发的早期格式坍缩（Format Hacking）分析与修复**：
   - **异常现象预测**：由于初始答对率 $p_0 = 0.001$ 极低，一个 8 条采样的组（Group）内有 $99.2\%$ 的概率全军覆没（$R_{\text{answer}}$ 全为 `0`），此时组内的奖励差异 $100\%$ 由 $0.2 \cdot R_{\text{format}}$ 主导。模型会在几十步内飞速学会闭合 `<think></think> <answer>0</answer>` 以稳拿 `0.2` 分；更危险的是，尝试展开几千词元长推理的探索轨迹极易因超出上下文上限 `max_tokens` 未能及时吐出 `</answer>` 而倒扣为 `0` 分！结果模型为了保住稳妥的 `0.2` 格式分，迅速将思维链压缩为空字符串或一句废话，策略熵骤降，彻底丧失探索正确数学解的动力。
   - **安全替代方案**：
     1. **乘法门控（Multiplicative / AND Gating）+ 预填引导**：如正文 `r1_zero_reward_fn` 所示，Prompt 末尾直接预填 `Assistant: <think>` 降低格式命中难度，同时令 $R_{\text{total}} = R_{\text{format}} \cdot R_{\text{answer}}$（仅当格式与答案双对时得 `1` 分），辅以中等难度课程题（答对率 $10\%\sim 50\%$）启动训练；
     2. **冷启动少量格式 SFT 预热**：先用几百至几千条规范的 `<think>...</think> <answer>...</answer>` 长思维链样本做轻量 SFT（如 DeepSeek-R1 Stage 1），让模型初始格式合规率直接达到 $99\%$ 以上，进入 RL 阶段后即可专心优化客观准确率。

### 本章小结

- **适用条件**：RLVR 适用于一切**验证比生成容易得多（Verification is easier than Generation，类似 NP 问题特征）**且判分规则客观确定、难以被表面修辞欺骗的任务域（数学、代码测试、逻辑谜题、受控工具环境）。
- **失效边界**：① 若基座模型对目标领域的知识与格式覆盖度为零（`pass@k` 恒为 0），稀疏 `0/1` 结果奖励无法提供任何非零梯度；② 若验证器本身存在解析盲区（如数学等价表达式误判导致大量伪阴性，或测试沙箱存在未封堵的作弊后门导致伪阳性），强化学习的极强搜索能力会迅速反噬验证器漏洞。下一章我们将深入数学底层，严格推导大语言模型如何在不可导的离散采样与规则奖励之上计算出精确无偏的策略梯度。

---

## 二、从零严格推导大语言模型策略梯度：从 REINFORCE 到方差缩减基线

### 2.1 语言模型即类别策略（Language Model as Categorical Policy）：严格术语与符号映射

许多具备深度学习背景的读者初次阅读强化学习论文时，往往被状态（State）、动作（Action）、轨迹（Trajectory）、策略（Policy）与回报（Return）等一整套控制论术语劝退。事实上，正如 `BV1gsxm6QE3s` P1（`00:13:15–00:14:05`）与 P4（`00:04:55–00:06:52`）所梳理解构的那样：**一座自回归大语言模型天然就是一个定义在离散词表空间上的类别策略（Categorical Policy）**，而且大语言模型场景下的环境状态转移比机器人控制还要干净得多——机器人向右迈一步可能因为地面打滑被随机吹到别处（随机环境转移 $P(s_{t+1} \mid s_t, a_t)$），而大语言模型一旦选定并吐出词元 $y_t$，下一步的新上下文前缀 $(x, y_{1:t})$ 就是 $100\%$ 确定性拼接而成的！

![传统强化学习与大模型强化学习核心符号与语义严格映射表](assets/Lec13-推理强化学习RLVR与GRPO/rl_to_llm_terminology_mapping.png)

来源时间：[00:13:15–00:14:05](https://www.bilibili.com/video/BV1gsxm6QE3s?p=1&t=795) — 读图要点：上方表格逐行建立了数学符号（$\rho, x, y_t, y_{<t}, y, \pi_\theta, R(x,y)$）、传统强化学习术语与大语言模型推理语义之间的严格双射关系；下方框图直观展示了模型每吐出一个词元 $y_t$ 即完成一次“动作输出与上下文前缀更新”，直至序列结束由 Verifier 一次性返回稀疏奖励 $R \in \{0, 1\}$。

为了在后续所有定理证明中保持绝对严谨、零歧义的数学记号，我们将上图对照关系形式化锁定如下：

- **初始状态分布 / 题库分布 $\rho$**：训练任务的问题分布（实际训练中对应从题库数据集如 GSM8K / MATH 中均匀或按课程权重抽样，$x \sim \rho$）。
- **状态 $s_t$（上下文前缀）**：在第 $t$ 个生成步（$t = 1, 2, \dots, |y|$），模型观测到的当前状态就是输入提示词 $x$ 与此前已生成的所有历史词元前缀 $y_{<t} = (y_1, \dots, y_{t-1})$ 的拼接，即 $s_t = (x, y_{<t})$（约定初始时刻 $y_{<1} = \varnothing, s_1 = x$）。
- **动作 $a_t$（单个输出词元）**：模型在状态 $s_t$ 下从有限词表 $\mathcal{V}$（大小通常为 $32\text{k}\sim 152\text{k}$）中采样选出的下一个词元 $y_t \in \mathcal{V}$。
- **参数化策略 $\pi_\theta(y_t \mid x, y_{<t})$**：权重参数为 $\theta$ 的 Transformer 语言模型本身。给定前缀 $(x, y_{<t})$，模型最后一层输出词表维度的未归一化对数几率向量（Logits）$z_t = f_\theta(x, y_{<t}) \in \mathbb{R}^{|\mathcal{V}|}$，经 Softmax 变换后给出词表上的类别概率分布：

$$\pi_\theta(y_t \mid x, y_{<t}) = \text{softmax}\big(f_\theta(x, y_{<t})\big)_{y_t} = \frac{\exp\big(z_{t, y_t}\big)}{\sum_{v \in \mathcal{V}} \exp\big(z_{t, v}\big)}$$

- $z_{t, v}$：第 $t$ 步模型对候选词元 $v \in \mathcal{V}$ 输出的标量 Logit 分数（无量纲）；
- $\pi_\theta(y_t \mid x, y_{<t})$：在上下文 $(x, y_{<t})$ 下采样到词元 $y_t$ 的条件概率，满足 $\pi_\theta \in (0, 1)$ 且 $\sum_{v \in \mathcal{V}} \pi_\theta(v \mid x, y_{<t}) = 1$。

- **完整轨迹 / 采样补全（Trajectory / Rollout）$y$**：从第 1 个生成词元一直采样到终止符 `<eos>`（或停止标签 `</answer>`、最大长度截断 $L_{\max}$）为止的完整回答序列 $y = (y_1, y_2, \dots, y_{|y|})$，其中 $|y|$（代码中亦记作 $\text{len}(y)$）表示该回答包含的词元总数。由概率乘法链式法则，整条回答轨迹在策略 $\pi_\theta$ 下的生成概率及其对数似然严格分解为：

$$\pi_\theta(y \mid x) = \prod_{t=1}^{|y|} \pi_\theta(y_t \mid x, y_{<t}), \qquad \log \pi_\theta(y \mid x) = \sum_{t=1}^{|y|} \log \pi_\theta(y_t \mid x, y_{<t})$$

- $|y|$：完整回答序列 $y$ 的词元长度（单位：tokens）；
- $\log \pi_\theta(y \mid x)$：整条轨迹的条件对数概率（标量，恒小于等于 $0$），它正是连接**序列级强化学习奖励**与**词元级自回归交叉熵算子**的唯一代数桥梁！

- **稀疏奖励与轨迹总回报 $R(x, y)$（亦写作 $r(y \mid x)$）**：在纯结果监督的数学/代码推理场景下，中间生成步 $t < |y|$ 的即时奖励恒为 $r_t = 0$，唯有在序列终止步 $t = |y|$ 由验证器给出终局判分 $r_{|y|} = R(x, y) \in \{0, 1\}$。在不设时间折扣（即折扣因子 $\gamma = 1$）时，整条轨迹的累积回报 $\sum_{t=1}^{|y|} r_t$ 恰好就等于终局标量奖励 $R(x, y)$。因此，整个问题在数学结构上也可以等价视为一个**动作空间由所有合法词元序列 $\mathcal{Y}$ 构成的上下文多臂老虎机（Contextual Bandit）**！

---

### 2.2 为什么不能直接调用 `loss.backward()`？离散采样与阶跃奖励的双重不可导阻断

明确了上述符号后，推理强化学习的终极优化目标可以用一句话清晰表述：**从题库分布 $\rho$ 中任抽一道题 $x$，再由当前语言模型 $\pi_\theta(\cdot \mid x)$ 采样生成一条回答 $y$，我们希望回答所得奖励的总体数学期望 $J(\theta)$ 尽可能大。** 将这句话写为二重期望形式：

$$J(\theta) = \mathbb{E}_{x \sim \rho}\Big[\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[R(x, y)\big]\Big]$$

- $J(\theta)$：参数为 $\theta$ 的策略模型在任务分布 $\rho$ 上的期望回报（当 $R(x, y) \in \{0, 1\}$ 时，$J(\theta) \in [0, 1]$ 的物理意义就是**模型在整个题库上的期望一次答对率 `Pass@1`**！）；
- $\theta \in \mathbb{R}^d$：语言模型全部可训练权重参数构成的向量，我们的目标是求解 $\theta^* = \arg\max_\theta J(\theta)$，即沿梯度方向执行**梯度上升（Gradient Ascent）** 更新：$\theta_{k+1} = \theta_k + \alpha \nabla_\theta J(\theta_k)$（其中 $\alpha > 0$ 为学习率）。

初学者看到 $J(\theta)$ 时的第一反应往往是：“既然我们在 PyTorch 里每天都在对损失函数调用 `loss.backward()`，为什么不能直接把采样出的回答 $y$ 喂给打分函数算出 `-R(x, y)`，然后一行 `.backward()` 自动求出 $\nabla_\theta J(\theta)$？”

`BV1gsxm6QE3s` P4（`00:01:10–00:03:25`）用一张极其透彻的双层计算图对照，指出了反向传播链式法则在此处彻底断裂的**两处物理断点**：

![监督微调连续可导计算图与强化学习双重不可导阻断机制对比](assets/Lec13-推理强化学习RLVR与GRPO/sft_vs_rl_computation_graph_breakpoints.png)

来源时间：[00:01:56–00:03:25](https://www.bilibili.com/video/BV1gsxm6QE3s?p=4&t=116) — 读图要点：上半部分展示预训练/SFT 计算图，从模型参数 $\theta \to \text{Logits } Z \to P = \text{softmax}(Z) \to \mathcal{L}_{\text{CE}} = -\log P(y^*)$ 全程为连续平滑张量运算，反向梯度 $\frac{\partial \mathcal{L}}{\partial Z} = P - \mathbf{1}_{y^*}$ 畅通无阻；下半部分展示强化学习前向链路，在“随机离散采样 $y \sim \pi_\theta(y \mid x)$”与“黑盒阶跃判题 $r(y \mid x) \in \{0,1\}$”两处发生不可导断裂，自动微分引擎完全无法沿采样结果回传梯度。

让我们顺着上图下半部分的红色虚线反向追踪链式法则为何死路一条：

1. **第一处断点——奖励函数关于文本序列不可导（$\frac{\partial R(x, y)}{\partial y}$ 无意义）**：规则验证器 $R(x, y)$ 内部执行的是正则表达式切分、`SymPy` 符号比对或把 Python 代码送进隔离 Docker 容器跑单元测试，最后吐出离散阶跃值 `0` 或 `1`。它既不是定义在连续实数向量空间上的平滑函数（除跳变点外处处斜率为 `0`，跳变点导数不存在），甚至是一个外部系统黑盒进程，PyTorch 的 `Autograd` 计算图根本无法穿过外部判题器求偏导。
2. **第二处断点——离散词元采样算子不可导（$\frac{\partial y}{\partial Z}$ 脱离计算图）**：退一万步讲，即便我们换用一个处处可微的神经网络奖励模型 $r_\phi(x, y)$，前向过程中从词表概率分布 $P = \text{softmax}(Z)$ 到具体词元整数索引 $y_t \sim \text{Categorical}(P)$（即 `torch.multinomial`）是一次**离散随机抽样操作**。词元 ID 从 `1042` 变成 `2089` 是离散整数跳变，对连续 Logits $Z$ 的微小扰动 $\delta Z$ 而言，采样出的整数索引要么不变（导数为 `0`），要么突变（导数无穷大），因此 `torch.multinomial` 输出的是无 `grad_fn` 的纯整数张量 `LongTensor`，自动微分链条在此彻底断开！

那么强化学习究竟施展了什么魔法，能在**既不对判题函数 $R(x, y)$ 求导、也不穿过离散采样算子求导**的前提下，依然算出期望准确率 $J(\theta)$ 关于模型参数 $\theta$ 的**精确解析梯度**？答案就在于：**单个离散样本 $y$ 虽然不可微，但生成该样本的概率分布 $\pi_\theta(y \mid x)$ 关于模型参数 $\theta$ 是完全平滑可微的！**

---

### 2.3 对数导数技巧（Log-Derivative Trick）与 REINFORCE 策略梯度定理完整证明

现在我们跟随 `BV1gsxm6QE3s` P5（`00:01:00–00:05:45`）的推导手稿，一步不跳地从期望目标 $J(\theta)$ 出发，严格推导出强化学习大厦的基石——**REINFORCE 策略梯度公式（Williams, 1992）**。

![基于对数导数技巧的REINFORCE策略梯度定理五步严格推导](assets/Lec13-推理强化学习RLVR与GRPO/reinforce_log_derivative_derivation.png)

来源时间：[00:01:04–00:05:40](https://www.bilibili.com/video/BV1gsxm6QE3s?p=5&t=64) — 读图要点：推导块从对数导数恒等式（式 7.0）起步，依次经外层期望与梯度交换（7.1）、离散求和展开（7.2）、代入对数似然梯度替换 $\nabla_\theta \pi_\theta$（7.3），最后利用奖励标量 $r(y \mid x)$ 不含参数 $\theta$ 的关键性质重新折叠回采样期望（7.4），彻底绕开了环境奖励不可导的障碍。

为确保每一步等号变换的合法性都清晰透明，我们将上图的五步推导逐行展开并注明数学依据：

**第 0 步（预备恒等式——对数导数技巧 / 似然比技巧）**：
对任意给定提示 $x$ 与回答序列 $y$，由于 Softmax 输出的概率 $\pi_\theta(y \mid x) > 0$ 且关于神经网络参数 $\theta$ 连续可微，根据复合对数求导法则 $(\log f)' = f' / f$，有：

$$\nabla_\theta \log \pi_\theta(y \mid x) = \frac{\nabla_\theta \pi_\theta(y \mid x)}{\pi_\theta(y \mid x)} \quad \Longrightarrow \quad \nabla_\theta \pi_\theta(y \mid x) = \pi_\theta(y \mid x) \nabla_\theta \log \pi_\theta(y \mid x)$$

- 左端 $\nabla_\theta \pi_\theta(y \mid x)$：生成序列 $y$ 的原始概率梯度（不能直接写成期望形式）；
- 右端 $\pi_\theta(y \mid x) \nabla_\theta \log \pi_\theta(y \mid x)$：巧妙地凑出了**“采样概率 $\pi_\theta$ 乘以对数概率梯度 $\nabla_\theta \log \pi_\theta$”**的期望核结构！

**第 1 步（外层题库期望与梯度算子交换次序）**：
因为题库分布 $x \sim \rho$ 是固定的外部数据集，完全不依赖模型权重 $\theta$，根据期望的线性性，梯度算子 $\nabla_\theta$ 可以直接移入外层期望内部：

$$\nabla_\theta J(\theta) = \nabla_\theta \mathbb{E}_{x \sim \rho}\Big[\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[R(x, y)\big]\Big] = \mathbb{E}_{x \sim \rho}\Big[\nabla_\theta \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[R(x, y)\big]\Big]$$

**第 2 步（展开内层离散期望并对有限求和交换梯度）**：
在给定最大生成长度上限 $L_{\max}$ 与有限词表 $\mathcal{V}$ 时，所有可能回答序列构成的集合 $\mathcal{Y}$ 是有限离散集合（满足 $|\mathcal{Y}| \le |\mathcal{V}|^{L_{\max}} < \infty$）。按照离散随机变量期望的定义 $\mathbb{E}_{y \sim \pi_\theta}[g(y)] = \sum_{y \in \mathcal{Y}} \pi_\theta(y \mid x) g(y)$ 展开内层期望，并利用有限项和的求导法则 $\nabla_\theta \sum_y (\cdot) = \sum_y \nabla_\theta (\cdot)$ 将梯度移入求和号内：

$$\nabla_\theta \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[R(x, y)\big] = \nabla_\theta \sum_{y \in \mathcal{Y}} \pi_\theta(y \mid x) R(x, y) = \sum_{y \in \mathcal{Y}} \nabla_\theta \Big(\pi_\theta(y \mid x) R(x, y)\Big)$$

**第 3 步（剥离与 $\theta$ 无关的确定性奖励 $R(x, y)$）**：
这一步是初学者最容易产生迷惑的关键点（原片 `BV1gsxm6QE3s` P5 在 `00:03:55–00:04:50` 专门停下来反复辨析）：**“回答 $y$ 明明是从模型 $\pi_\theta$ 里采样出来的，为什么奖励 $R(x, y)$ 对参数 $\theta$ 求导时能直接当作常数提出来？”**
请仔细看求和号 $\sum_{y \in \mathcal{Y}}$ 的含义：这里我们是在固定枚举词表空间里每一条具体的静态字符串 $y$（例如静态字符串 `"小红有6支 #### 18"`）。对于一条已经固定写死的字符串 $y$，不管你把模型权重换成 $\theta_1$ 还是 $\theta_2$，规则判题器给这串字符打的分数 $R(x, y)$ 永远是同一个常数 `1`（或 `0`）！模型参数 $\theta$ 唯一能改变的是**抽中这串字符的概率 $\pi_\theta(y \mid x)$**，而绝不会改变这串字符本身的判题得分。因此 $R(x, y)$ 不含 $\theta$，可直接提出梯度算子外：

$$\sum_{y \in \mathcal{Y}} \nabla_\theta \Big(\pi_\theta(y \mid x) R(x, y)\Big) = \sum_{y \in \mathcal{Y}} R(x, y) \cdot \nabla_\theta \pi_\theta(y \mid x)$$

**第 4 步（代入对数导数恒等式并重新折叠回采样期望）**：
将第 0 步的 $\nabla_\theta \pi_\theta(y \mid x) = \pi_\theta(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x)$ 代入上式，立刻重新出现概率权重 $\pi_\theta(y \mid x)$，从而完美折叠回关于 $y \sim \pi_\theta(\cdot \mid x)$ 的数学期望，并代入 2.1 节的词元级对数概率连加式：

$$\begin{aligned}
\nabla_\theta J(\theta) &= \mathbb{E}_{x \sim \rho}\left[\sum_{y \in \mathcal{Y}} \pi_\theta(y \mid x) \cdot R(x, y)\nabla_\theta \log \pi_\theta(y \mid x)\right] \\
&= \mathbb{E}_{x \sim \rho}\Big[\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[R(x, y)\nabla_\theta \log \pi_\theta(y \mid x)\big]\Big] \\
&= \mathbb{E}_{x \sim \rho, \, y \sim \pi_\theta(\cdot \mid x)}\left[R(x, y) \sum_{t=1}^{|y|} \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})\right]
\end{aligned}$$

- $\nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})$：统计学中称为**得分函数（Score Function）**，在神经网络中它就是标准的**负词元交叉熵损失梯度** $-\nabla_\theta \mathcal{L}_{\text{CE}}(y_t \mid x, y_{<t})$（量纲为 $\theta^{-1}$）；
- $R(x, y)$：充当标量权重系数（无量纲），全程无需对 $R$ 求导！

由于穷举整个序列空间 $\mathcal{Y}$ 在计算上不可行，我们在每轮训练中从题库抽取一批共 $B$ 道题目 $\{x^{(1)}, \dots, x^{(B)}\}$，对每道题目 $x^{(i)}$ 由当前模型独立采样 $G$ 条回答 $\{y^{(i,1)}, \dots, y^{(i,G)}\}$，用 $B \times G$ 个样本的算术平均值构造 **REINFORCE 蒙特卡洛无偏梯度估计器** $\hat{g}_{\text{REINFORCE}}$：

$$\hat{g}_{\text{REINFORCE}} = \frac{1}{BG} \sum_{i=1}^{B} \sum_{j=1}^{G} R\big(x^{(i)}, y^{(i,j)}\big) \sum_{t=1}^{|y^{(i,j)}|} \nabla_\theta \log \pi_\theta\big(y_t^{(i,j)} \mid x^{(i)}, y_{<t}^{(i,j)}\big)$$

- $B$：每步采样的提示词（Prompt）数量；
- $G$：每道提示词并行采样的回答（Group size / Rollouts per prompt）条数，总轨迹数为 $N = B \times G$；
- $\hat{g}_{\text{REINFORCE}}$：真实策略梯度 $\nabla_\theta J(\theta)$ 的无偏样本估计（满足 $\mathbb{E}[\hat{g}_{\text{REINFORCE}}] = \nabla_\theta J(\theta)$）。

> [!important] 斯坦福课堂第一性直觉：策略梯度本质上就是“按奖励加权的自生成 SFT”！
> 在斯坦福原片第 4 分钟（`00:04:05–00:04:40`），Tatsunori Hashimoto 强调全课只需死死记住一个直觉：**“我们在语言模型强化学习里做的全部事情，归根结底都是在模型自己采样出的文本上做加权 SFT（Weighted SFT updates），只不过权重可正可负！”**
>
> 对照上式看：在普通 SFT 中，权重恒为 $+1$，目标文本 $y^*$ 由人类专家提供，损失为 $-\sum_t \log \pi_\theta(y_t^* \mid x, y_{<t}^*)$；而在策略梯度中，目标文本 $y^{(i,j)}$ 由模型自己采样产生，再乘上一个标量权重 $w_{i,j}$（在原始 REINFORCE 中 $w_{i,j} = R(x^{(i)}, y^{(i,j)})$，在引入基线后为优势值 $A_{i,j}$）。当 $w_{i,j} > 0$ 时，执行标准 SFT 拉高该序列每个词元的概率；当 $w_{i,j} < 0$ 时，执行“反向 SFT”压低该序列每个词元的概率！这也是为什么在代码实现中，我们只需将标量奖励/优势张量 `.detach()`（切断梯度）后乘在词元 `log_probs` 上取负号再 `.backward()`，就能一行复现整个策略梯度更新。

---

### 2.4 状态依赖基线（Baseline）的无偏性证明：为什么减去 $b(x)$ 不改变梯度期望？

既然 $\hat{g}_{\text{REINFORCE}}$ 已经是真实梯度的无偏估计，为什么几乎没有任何现代大模型直接拿原始 REINFORCE 去跑训练？`BV1gsxm6QE3s` P6（`00:00:15–00:01:45`）指出了原始 REINFORCE 在工程上的两大硬伤：

1. **梯度方差极高且对奖励平移极度敏感**：做一个思想实验——假如我们把数学题的判分规则从“答对得 `1` 分、答错得 `0` 分”整体平移 $+100$ 分，改成“答对得 `101` 分、答错得 `100` 分”。从任务本质来看，两套评分选出的最优策略完全相同；但在 $\hat{g}_{\text{REINFORCE}}$ 中，连**完全答错的垃圾回答也会获得高达 `+100` 倍的正向梯度去拼命拉高自身概率**（只靠答对回答拿 `+101` 倍梯度在微弱差值中拔河）！有限样本采样下，这种盲目同向拉扯会制造灾难性的梯度方差，令参数剧烈震荡崩溃。
2. **在 `0/1` 奖励下浪费了所有错误样本的直接排斥信号**：即便维持 $R \in \{0, 1\}$，所有答错的轨迹因 $R = 0$ 在求和式中直接乘零消失，只能依赖答对轨迹概率上升时通过 Softmax 分母归一化间接挤压其他词元，而无法主动针对刚刚踩中的特定错误路径施加负向排斥梯度。

破解之道极其简洁——在奖励 $R(x, y)$ 中**减去一个只与状态/题目 $x$ 有关、但绝不依赖于当前采样回答 $y$ 的基线函数（Baseline）$b(x)$**：

$$\hat{g}_{\text{baseline}} = \frac{1}{BG} \sum_{i=1}^{B} \sum_{j=1}^{G} \Big(R\big(x^{(i)}, y^{(i,j)}\big) - b\big(x^{(i)}\big)\Big) \nabla_\theta \log \pi_\theta\big(y^{(i,j)} \mid x^{(i)}\big)$$

- $b(x^{(i)}) \in \mathbb{R}$：针对题目 $x^{(i)}$ 设定的标量参考基线（例如取常数 $b = 0.5$，或取该题的历史预期得分 $V(x^{(i)})$）。一旦取 $b = 0.5$，好回答（$R=1$）权重变为 $+0.5$（正向激励），坏回答（$R=0$）权重变为 $-0.5$（负向抑制），正负样本同时发力！

但一个严峻的数学质疑随之而来：**我们在梯度公式里凭空减掉了一项 $b(x) \nabla_\theta \log \pi_\theta(y \mid x)$，难道不会把梯度的期望方向改歪、从而优化到一个错误的目标函数上去吗？** 下面我们结合 `BV1gsxm6QE3s` P6 的推导板书给出严格的无偏性定理证明：

![与动作无关的基线保持策略梯度期望严格无偏的数学证明](assets/Lec13-推理强化学习RLVR与GRPO/baseline_zero_expectation_proof.png)

来源时间：[00:01:46–00:03:55](https://www.bilibili.com/video/BV1gsxm6QE3s?p=6&t=106) — 读图要点：推导核心是先证式 (11) 得分函数零期望引理 $\mathbb{E}_{y \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(y \mid x)] = 0$——将期望展开为概率加权和后反向逆用对数导数恒等式化为 $\sum_y \nabla_\theta \pi_\theta(y \mid x) = \nabla_\theta \sum_y \pi_\theta(y \mid x) = \nabla_\theta 1 = 0$；再借助 $b$ 不依赖 $y$ 将其提出内层期望外，从而证明减去任意 $b(x)$ 后总体梯度期望丝毫不变。

**定理（基线无偏性定理）**：只要基线 $b(x)$ 在给定题目 $x$ 时与具体采样出的动作序列 $y$ 条件独立（即 $b$ 不含 $y$），则带基线的策略梯度估计器保持严格无偏：

$$\mathbb{E}_{x \sim \rho, \, y \sim \pi_\theta(\cdot \mid x)}\Big[\big(R(x, y) - b(x)\big)\nabla_\theta \log \pi_\theta(y \mid x)\Big] = \nabla_\theta J(\theta)$$

**严格证明**：
利用期望的线性性 $\mathbb{E}[U - V] = \mathbb{E}[U] - \mathbb{E}[V]$ 将左端拆成两项之差：

$$\text{LHS} = \underbrace{\mathbb{E}_{x \sim \rho}\Big[\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[R(x, y)\nabla_\theta \log \pi_\theta(y \mid x)\big]\Big]}_{= \nabla_\theta J(\theta)} - \mathbb{E}_{x \sim \rho}\Big[\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[b(x)\nabla_\theta \log \pi_\theta(y \mid x)\big]\Big]$$

考察减号右侧第二项的内层期望。因为给定 $x$ 时，$b(x)$ 与采样变量 $y$ 无关，故可将标量 $b(x)$ 提到内层对 $y$ 的期望号外面：

$$\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[b(x)\nabla_\theta \log \pi_\theta(y \mid x)\big] = b(x) \cdot \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[\nabla_\theta \log \pi_\theta(y \mid x)\big]$$

现在单独计算**得分函数的期望** $\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}[\nabla_\theta \log \pi_\theta(y \mid x)]$：将其按离散分布定义展开为求和，并**反向使用** 2.3 节的对数导数恒等式 $\pi_\theta(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x) = \nabla_\theta \pi_\theta(y \mid x)$：

$$\begin{aligned}
\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[\nabla_\theta \log \pi_\theta(y \mid x)\big] &= \sum_{y \in \mathcal{Y}} \pi_\theta(y \mid x) \nabla_\theta \log \pi_\theta(y \mid x) \\
&= \sum_{y \in \mathcal{Y}} \nabla_\theta \pi_\theta(y \mid x) \\
&= \nabla_\theta \left(\sum_{y \in \mathcal{Y}} \pi_\theta(y \mid x)\right) \\
&= \nabla_\theta (1) = \mathbf{0}
\end{aligned}$$

最后一步用到了概率分布的基本归一性公理：**无论参数 $\theta$ 如何变化，所有可能回答序列的概率总和永远恒等于常数 $1$**，而常数 $1$ 关于任何参数 $\theta$ 的导数必为零向量 $\mathbf{0}$！将 $\mathbf{0}$ 代回即得第二项恒等于 $\mathbb{E}_{x \sim \rho}[b(x) \cdot \mathbf{0}] = \mathbf{0}$，故 $\text{LHS} = \nabla_\theta J(\theta)$，证毕！

> [!note] 几何与物理直觉：概率守恒就是零期望的源头
> 为什么 $\mathbb{E}_{y \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(y \mid x)] = \mathbf{0}$？想象你按当前概率分布采样出大量轨迹，并给**每一条**轨迹都施加完全相同的常数正权重 $+b$ 去拉高它们的概率。由于总概率必须守恒为 $1$，当每一条轨迹都按其自身出现概率的份额要求涨概率时，各个方向的梯度推力在期望意义下恰好**严丝合缝地相互抵消为零**！唯有那些权重**高于**基线 $b$ 的轨迹才能在抵消后净赚正向推力，权重**低于**基线 $b$ 的轨迹则净受负向拉力。

---

### 2.5 伯努利二元动作空间方差严格解析推导：均值基线真的是最优基线吗？

既然减去**任何**不依赖 $y$ 的基线 $b(x)$ 都不改变梯度期望，那么是不是随便选个基线都能降低方差？或者像大家直觉上认为的那样，“取当前题目的平均期望奖励 $b = \mathbb{E}[R]$ 就是方差最小的最优基线”？

在 `BV1gsxm6QE3s` P6 的后半段（`00:04:40–00:11:42`），讲者完整推演了一道极其经典的解析模型——**单参数伯努利二元策略（Bernoulli Binary Policy）**，用完全初等却美妙绝伦的代数因式分解，彻底打破了“均值基线必然最优”的常见迷思！

让我们严格设定该解析模型：
- **动作空间与奖励**：仅有两个离散动作 $A \in \{0, 1\}$（分别对应“答错”与“答对”），奖励函数为 $r(A) = A$（即 $r(1) = 1, r(0) = 0$）。
- **单标量参数策略**：模型仅含一个标量参数 $\theta \in \mathbb{R}$，动作取 $1$ 的概率由标准 Sigmoid 函数给出：

$$\pi_\theta(A = 1) = \sigma(\theta) = \frac{1}{1 + e^{-\theta}} \triangleq p, \qquad \pi_\theta(A = 0) = 1 - \sigma(\theta) = 1 - p$$

- $\theta \in \mathbb{R}$：单一标量模型参数；
- $p \in (0, 1)$：当前策略答对的概率（同时也是该策略的总体期望奖励 $\mathbb{E}[r(A)] = 1 \cdot p + 0 \cdot (1-p) = p$，真实目标函数 $J(\theta) = p = \sigma(\theta)$，真实梯度为 $J'(\theta) = \sigma'(\theta) = p(1-p)$）。

给定 $N$ 次独立同分布采样 $A_1, \dots, A_N \stackrel{\text{i.i.d.}}{\sim} \pi_\theta$，引入任意常数基线 $b \in \mathbb{R}$ 后的样本梯度估计器为：

$$\hat{g}_b = \frac{1}{N} \sum_{i=1}^{N} Z_{b, i}, \qquad \text{其中单样本梯度项 } Z_b = \big(r(A) - b\big)\frac{\mathrm{d}}{\mathrm{d}\theta} \log \pi_\theta(A)$$

我们的目标是求出估计器方差 $\text{Var}(\hat{g}_b) = \frac{1}{N}\big(\mathbb{E}[Z_b^2] - (\mathbb{E}[Z_b])^2\big)$ 关于答对率 $p$ 和基线 $b$ 的精确闭式解！

**第一步：计算两个动作下的对数概率导数**。
利用 Sigmoid 导数性质 $\sigma'(\theta) = \sigma(\theta)(1 - \sigma(\theta)) = p(1-p)$：
- 当采样到 $A = 1$（发生概率为 $p$，奖励 $r(1)=1$）时：
  $$\frac{\mathrm{d}}{\mathrm{d}\theta} \log \pi_\theta(1) = \frac{\mathrm{d}}{\mathrm{d}\theta} \log \sigma(\theta) = \frac{\sigma'(\theta)}{\sigma(\theta)} = \frac{p(1-p)}{p} = 1 - p$$
- 当采样到 $A = 0$（发生概率为 $1-p$，奖励 $r(0)=0$）时：
  $$\frac{\mathrm{d}}{\mathrm{d}\theta} \log \pi_\theta(0) = \frac{\mathrm{d}}{\mathrm{d}\theta} \log\big(1 - \sigma(\theta)\big) = \frac{-\sigma'(\theta)}{1 - \sigma(\theta)} = \frac{-p(1-p)}{1-p} = -p$$

由此得到离散随机变量 $Z_b$ 的完整两状态取值分布表：
- 以概率 $p$（抽中 $A=1$）：$Z_b = (1 - b)(1 - p)$；
- 以概率 $1 - p$（抽中 $A=0$）：$Z_b = (0 - b)(-p) = b p$。

**第二步：核验一阶矩（期望 $\mathbb{E}[Z_b]$）**。

$$\mathbb{E}[Z_b] = p \cdot (1 - b)(1 - p) + (1 - p) \cdot (b p) = p(1-p)\big[(1 - b) + b\big] = p(1 - p)$$

看！无论 $b$ 取任何实数，$b$ 在括号内完全相消，期望恒等于真实导数 $\sigma'(\theta) = p(1-p)$，再次印证了 2.4 节的无偏性定理！

**第三步：计算二阶矩 $\mathbb{E}[Z_b^2]$ 并因式分解出方差闭式解**。

![伯努利二元策略下基线方差二次闭式解与均值基线临界点推导](assets/Lec13-推理强化学习RLVR与GRPO/bernoulli_baseline_variance_proof.png)

来源时间：[00:09:40–00:11:35](https://www.bilibili.com/video/BV1gsxm6QE3s?p=6&t=580) — 读图要点：式 (b.2)–(b.4) 将一阶矩与二阶矩代入方差公式后，把方括号内的多项式化简为完全平方式 $(1 - p - b)^2$，从而导出优美的方差闭式解 $\text{Var} = \frac{p(1-p)(1-p-b)^2}{n}$；式 (c.1)–(c.2) 进一步代入均值基线 $b=p$ 并与无基线方差作差，严格证明了 $p = 2/3$ 是均值基线降方差与增方差的分水岭。

按照离散二阶矩定义展开 $\mathbb{E}[Z_b^2]$：

$$\mathbb{E}[Z_b^2] = p \cdot (1 - b)^2 (1 - p)^2 + (1 - p) \cdot b^2 p^2 = p(1 - p)\Big[(1 - b)^2(1 - p) + b^2 p\Big]$$

将一阶矩平方 $(\mathbb{E}[Z_b])^2 = p^2(1-p)^2 = p(1-p) \cdot p(1-p)$ 与二阶矩一同代入样本均值方差公式 $\text{Var}(\hat{g}_b) = \frac{1}{N}\big(\mathbb{E}[Z_b^2] - (\mathbb{E}[Z_b])^2\big)$，提取公因式 $\frac{p(1-p)}{N}$：

$$\text{Var}(\hat{g}_b) = \frac{p(1 - p)}{N} \Big[(1 - b)^2(1 - p) + b^2 p - p(1 - p)\Big]$$

现在重点化简方括号内的二次三项式（这正是讲者在视频中感叹“化简完优雅得不敢相信”的那一步）：

$$\begin{aligned}
(1 - 2b + b^2)(1 - p) + b^2 p - p + p^2 &= (1 - p) - 2b(1 - p) + b^2(1 - p + p) - p + p^2 \\
&= (1 - 2p + p^2) - 2b(1 - p) + b^2 \\
&= (1 - p)^2 - 2(1 - p)b + b^2 \\
&= (1 - p - b)^2
\end{aligned}$$

代回原式，我们得到了策略梯度方差关于基线 $b$ 的**精确完全平方闭式解**：

$$\text{Var}(\hat{g}_b) = \frac{p(1 - p)(1 - p - b)^2}{N}$$

- $N$：独立采样次数；
- $p \in (0, 1)$：当前策略答对概率；
- $b \in \mathbb{R}$：所选常数基线。

凝视这个简洁到极致的公式，三个重磅推论跃然纸上：

1. **无基线原始 REINFORCE 的方差（令 $b = 0$）**：
   $$\text{Var}(\hat{g}_0) = \frac{p(1 - p)^3}{N}$$
2. **理论最小方差最优基线 $b^*$（令平方项为零）**：
   由于 $\text{Var}(\hat{g}_b) \ge 0$ 是关于 $b$ 开口向上的抛物线，当且仅当 **最优基线 $b^* = 1 - p$** 时，方差直接降为绝对最小值 **$\text{Var}(\hat{g}_{b^*}) = 0$**！
   为什么 $b^* = 1 - p$ 能让随机估计器变成零波动的确定性常数？代回 $Z_b$ 的两状态取值一看便知：当 $b = 1 - p$ 时，若抽中 $A=1$，则 $Z_{b^*} = (1 - (1-p))(1-p) = p(1-p)$；若抽中 $A=0$，则 $Z_{b^*} = (1-p)p = p(1-p)$！**不管你抽中答对还是答错，单次梯度估计值都分毫不差地等于真实梯度 $p(1-p)$！**
   （*补充推导*：在一般多动作空间中，使 $\mathbb{E}[\|(R - b)\nabla \log \pi\|^2]$ 最小的理论最优基线不是简单奖励期望 $\mathbb{E}[R]$，而是**以得分函数梯度范数平方加权的奖励期望** $b^* = \frac{\mathbb{E}[R(y) \|\nabla_\theta \log \pi_\theta(y)\|^2]}{\mathbb{E}[\|\nabla_\theta \log \pi_\theta(y)\|^2]}$！在伯努利模型中，低概率罕见事件拥有更大的对数概率梯度绝对值——当 $p=0.9$ 时，罕见答错 $A=0$ 的梯度绝对值 $|-0.9|=0.9$ 是常见答对 $A=1$ 梯度 $|0.1|=0.1$ 的 $9$ 倍，平方权重高达 $81$ 倍！因此最优基线必须向罕见事件的奖励 $r(0)=0$ 大幅倾斜，取 $b^* = 1 - 0.9 = 0.1$ 来压住罕见失败样本的梯度尖峰！）
3. **总体均值基线（令 $b = \mathbb{E}[R] = p$）的降方差适用区间与反噬边界**：
   在真实高维语言模型中计算梯度范数加权基线代价过高，因此 PPO 的价值网络 $V(x)$ 与 GRPO 的组均值 $\mu_i$ 都是在近似**总体奖励均值 $b = p$**。将 $b = p$ 代入闭式解得：
   $$\text{Var}(\hat{g}_p) = \frac{p(1 - p)(1 - 2p)^2}{N}$$
   将其与无基线方差 $\text{Var}(\hat{g}_0)$ 作差比较大小：
   $$\begin{aligned}
   \text{Var}(\hat{g}_p) - \text{Var}(\hat{g}_0) &= \frac{p(1 - p)}{N}\Big[(1 - 2p)^2 - (1 - p)^2\Big] \\
   &= \frac{p(1 - p)}{N}\big[(1 - 2p) - (1 - p)\big]\big[(1 - 2p) + (1 - p)\big] \\
   &= \frac{p(1 - p)}{N}(-p)(2 - 3p) = \frac{p^2(1 - p)(3p - 2)}{N}
   \end{aligned}$$
   因为对一切 $p \in (0, 1)$ 均有 $\frac{p^2(1-p)}{N} > 0$，差值的正负号完全由 $(3p - 2)$ 决定：
   - **当 $0 < p < \frac{2}{3}$（难题与中等题区间）**：$3p - 2 < 0 \implies \text{Var}(\hat{g}_p) < \text{Var}(\hat{g}_0)$，均值基线显著**降低**梯度方差！特别地，在中等难度甜点区 **$p = 0.5$** 处，均值基线 $p=0.5$ 恰好与最优基线 $1-p=0.5$ 重合，方差直接归零！
   - **当 $p = \frac{2}{3}$**：两者方差完全相等；
   - **当 $\frac{2}{3} < p < 1$（模型已基本掌握的简单题区间）**：$3p - 2 > 0 \implies \text{Var}(\hat{g}_p) > \text{Var}(\hat{g}_0)$，均值基线反而**放大**了方差！两者比值为 $\frac{\text{Var}(\hat{g}_p)}{\text{Var}(\hat{g}_0)} = \left(\frac{1 - 2p}{1 - p}\right)^2$——当一道简单题答对率达到 $p = 0.9$ 时，使用均值基线 $b=0.9$ 的梯度方差竟然是完全不用基线的 **$\left(\frac{-0.8}{0.1}\right)^2 = 64$ 倍**！这也从第一性数学原理上解释了为什么现代工业级 RLVR（如 Kimi k1.5、Qwen3 与 DAPO）都要在训练中**动态剔除高正确率的已掌握简单题**！

---

### 自测

1. **奖励线性平移不变性与梯度方差复算**：设在 2.5 节的伯努利二元策略模型（$\pi_\theta(1) = p = \sigma(\theta)$）中，某工程师将判分器的奖励尺度从 $\{0, 1\}$ 改写为**答对得 $+10$ 分、答错扣 $-10$ 分**（即 $r_{\text{new}}(1) = +10, r_{\text{new}}(0) = -10$），且**不显式减去任何基线**，采样次数 $N = 1$。
   - 请直接利用 2.4 节的基线无偏性定理，在 30 秒内写出该新估计器 $\hat{g}_{\text{new}} = r_{\text{new}}(A)\frac{\mathrm{d}}{\mathrm{d}\theta}\log\pi_\theta(A)$ 的数学期望 $\mathbb{E}[\hat{g}_{\text{new}}]$（提示：把 $r_{\text{new}}(A)$ 表示为原始 `0/1` 奖励 $r(A)$ 的线性变换 $20 r(A) - 10$！）；
   - 当 $p = 0.8$ 时，请分别计算“使用 `{0, 1}` 原始奖励无基线”与“使用 `{-10, +10}` 对称奖励无基线”两种估计器的**信噪比** $\text{SNR} = \frac{(\mathbb{E}[\hat{g}])^2}{\text{Var}(\hat{g})}$，判断改成 `{-10, +10}` 究竟相当于隐式选了什么基线 $b$，在 $p = 0.8$ 时是改善了还是恶化了信噪比？
2. **违规动作依赖基线的有偏性反例诊断**：某同学在代码实现时，为了让梯度更加平滑，设计了一个“自适应基线” $b(x, y) = 0.5 \cdot R(x, y)$（即基线取当前这条采样回答自身奖励的一半），认为“反正是减去一个标量，根据基线定理一定无偏”。请判断他的说法是否正确，并推导出此时梯度估计器的真实期望。

### 参考解答

1. **`{-10, +10}` 奖励尺度的隐式基线等价性与信噪比计算**：
   - **快速求期望**：注意到对 $A \in \{0, 1\}$，恒有 $r_{\text{new}}(A) = 20 A - 10 = 20\big(r(A) - 0.5\big)$！因此新估计器严格等价于**将原始 `0/1` 奖励放大 $20$ 倍，并隐式选定了常数基线 $b = 0.5$**：
     $$\hat{g}_{\text{new}} = 20 \cdot \big(r(A) - 0.5\big)\frac{\mathrm{d}}{\mathrm{d}\theta}\log\pi_\theta(A) = 20 \hat{g}_{b=0.5}$$
     由基线无偏性定理，$b = 0.5$ 与动作 $A$ 无关，故期望严格等于原始梯度的 $20$ 倍：
     $$\mathbb{E}[\hat{g}_{\text{new}}] = 20 p(1 - p)$$
   - **$p = 0.8, N = 1$ 时的信噪比对比**（注意常数缩放因子 $20$ 在分子平方与分母方差中同乘 $400$ 倍精确约掉，信噪比仅取决于隐式基线 $b$）：
     - 原始 `{0, 1}` 无基线（$b = 0$）：期望平方为 $[p(1-p)]^2$，方差为 $p(1-p)^3$，故信噪比为：
       $$\text{SNR}_{b=0} = \frac{p^2(1-p)^2}{p(1-p)^3} = \frac{p}{1 - p} = \frac{0.8}{0.2} = \mathbf{4.0}$$
     - 新 `{-10, +10}` 奖励（等价于 $20 \times$ 缩放 + 隐式基线 $b = 0.5$）：直接代入方差闭式解 $\text{Var}(\hat{g}_{0.5}) = p(1-p)(1 - p - 0.5)^2 = p(1-p)(0.5 - p)^2$，信噪比为：
       $$\text{SNR}_{b=0.5} = \frac{p^2(1-p)^2}{p(1-p)(0.5 - p)^2} = \frac{p(1 - p)}{(0.5 - p)^2} = \frac{0.8 \times 0.2}{(0.5 - 0.8)^2} = \frac{0.16}{0.09} \approx \mathbf{1.778}$$
   - **结论与错解诊断**：改成 `{-10, +10}` 对称奖惩实质上隐式固定了常数基线 $b = 0.5$。在训练初期或中等题（$p \approx 0.5$）上它能大幅提升信噪比，但在 $p = 0.8$ 的高正确率简单题上，最优基线是 $b^* = 1 - 0.8 = 0.2$，$b=0.5$ 比 $b=0$ 离最优基线 $0.2$ 更远（$|0.2 - 0.5| = 0.3 > |0.2 - 0| = 0.2$），因此反而把单步梯度信噪比从 `4.0` 腰斩到了 `1.78`！

2. **动作依赖基线 $b(x, y) = 0.5 R(x, y)$ 的检验**：
   - 该同学对基线无偏性定理的前提条件理解有误。定理要求基线**绝不能依赖当前被求导的采样轨迹 $y$**（否则无法将 $b$ 提出内层求和 $\sum_y$ 之外去凑 $\sum_y \nabla_\theta \pi_\theta(y \mid x) = 0$）。
   - 直接代入检验：$R(x, y) - b(x, y) = R(x, y) - 0.5 R(x, y) = 0.5 R(x, y)$，此时期望变为 $\mathbb{E}[\hat{g}] = 0.5 \nabla_\theta J(\theta)$（虽然此处只是常数减半，但若取非线性动作依赖基线如 $b(x, y) = R(x, y)^2$ 或只对特定长度的 $y$ 减基线，就会彻底扭曲梯度方向！）。这也引出了下一章的核心悬念：GRPO 的组均值基线 $\mu_i = \frac{1}{G}\sum_{k=1}^G R(x, y^{(k)})$ 里明明也包含了当前样本 $y^{(j)}$ 自己，它又是如何保住方向无偏的？

### 本章小结

- **核心机制链条**：自回归语言模型 $\pi_\theta(y \mid x) = \prod_t \pi_\theta(y_t \mid x, y_{<t})$ 是离散序列空间上的可微类别策略 $\to$ 离散采样与黑盒规则判分阻断了直接反向传播 $\to$ 对数导数技巧将环境奖励求导转化为策略自身对数似然求导（即奖励加权的自生成 SFT） $\to$ 利用 $\mathbb{E}[\nabla_\theta \log \pi_\theta] = \mathbf{0}$ 引入不依赖动作 $y$ 的基线 $b(x)$ 在保持无偏的同时调控方差。
- **适用条件与失效边界**：均值基线 $b \approx \mathbb{E}[R \mid x]$ 在中低正确率区间（$p < 2/3$）具有优异的方差缩减能力，但在接近全对的简单题（$p \to 1$）上因罕见错题产生巨大负对数概率梯度尖峰而丧失降方差优势；此外，如何低成本、免额外神经网络地为每道题 $x$ 实时估计准确的局部基线，正是下一章 GRPO 取代 PPO 的突破口。

---

## 三、从 PPO 到 GRPO：去价值网络架构与组相对策略优化数学剖析

### 3.1 PPO 在大语言模型中的沉重代价与“37 个实现陷阱”

在过去近十年间，由 OpenAI 提出的**近端策略优化（Proximal Policy Optimization, PPO，Schulman et al., 2017）** 一直是深度强化学习与早期大模型 RLHF 的黄金标准。从策略梯度演进的脉络看，PPO 解决的是**采样数据复用（Sample Reuse）与更新步长失控**的矛盾：原始策略梯度每做完一次参数更新，旧采样轨迹就因策略分布改变而作废，样本利用率极低；前代算法 TRPO（信任域策略优化）虽通过硬性二阶 KL 约束保证了旧样本复用时的单调改进，却需要求解昂贵的共轭梯度与海森矩阵向量积，无法扩展到百亿参数大模型。PPO 则巧妙引入了**一阶裁剪代理目标（Clipped Surrogate Objective）**，当新旧策略在词元 $a_t$ 上的重要性概率比 $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$ 偏离区间 $[1 - \epsilon, 1 + \epsilon]$ 时直接截断梯度，用极简的一阶算子模拟了信任域软约束。

然而，当我们将表面伪代码仅有十几行的 PPO 真正搬到大语言模型上时，Tatsunori Hashimoto 在斯坦福原片（`00:06:04–00:13:15`）直言不讳地评价道：**“对于大语言模型而言，从零实现并调通一套 PPO 是一场令人恐惧的噩梦。”** 为什么？让我们结合课堂展示的语言模型 PPO 完整系统架构图一探究竟：

![大语言模型PPO完整训练架构与四模型协同数据流](assets/Lec13-推理强化学习RLVR与GRPO/ppo_llm_full_architecture.png)

来源时间：[00:07:45–00:08:40](https://www.bilibili.com/video/BV1msTD6CE6j?p=16&t=465) — 读图要点：引自 Zheng et al. (2023) 的语言模型 PPO 全链路框图。一次训练迭代需要在显存中同时协调四座大模型：策略模型 Policy LM $\pi_\theta^{\text{RL}}$（可训练）、冻结参考模型 SFT Model $\pi^{\text{SFT}}$、奖励模型 Reward Model $r(x,y)$，以及在采样估计 GAE 与反向 MSE 更新中**两度登场（图中两个黄色/绿色 Value Model 方框）**的同尺寸价值网络 $V_\phi(s_t)$。

剖析上图与斯坦福团队在 `alpaca_farm` 开源库中踩过的真实工程深坑，PPO 在大语言模型推理强化学习中暴露出三大结构性痛点：

1. **同尺寸价值网络（Value Model / Critic $V_\phi$）带来的双倍显存与联合优化不稳定**：
   为了在每个生成词元位置 $t$ 预测“从当前前缀 $s_t = (x, y_{<t})$ 继续往下写预期能拿多少总分”以充当局部基线，PPO 必须维护一座与策略模型参数规模相当的**可训练价值网络 $V_\phi$**。在现代训练中，一座可训练大模型不仅占用权重显存，更要携带巨大的**激活值（Activations）、梯度缓冲以及 AdamW 一阶/二阶动量状态（优化器状态通常是半精度权重的 4–6 倍显存）**！更糟糕的是，在长达数千乃至上万词元的数学推理链中，终局奖励只在最后一个词元出现，价值网络要从零拟合如此长程的稀疏信用分配（Credit Assignment）极易发散，一旦 Critic 预测失准，就会把完全错误的高方差优势信号灌进 Actor 策略网络。
2. **广义优势估计（GAE）在长序列稀疏奖励下的结构退化**：
   PPO 依赖时序差分误差 $\delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$ 与广义优势估计 $\hat{A}_t^{\text{GAE}} = \sum_{l=0}^{T-t-1} (\gamma \lambda)^l \delta_{t+l}$ 来权衡偏差与方差。但在大语言模型实践中，Tatsunori 指出大量开源与工业实现为了避免长序列折扣信号衰减，直接把超参数设为 **$\gamma = 1, \lambda = 1$**！不妨动手把 $\gamma = \lambda = 1$ 代入求和式做一次裂项相消：
   $$\hat{A}_t^{\text{GAE}}(\gamma=1, \lambda=1) = \sum_{l=0}^{T-t-1} \Big(r_{t+l} + V_\phi(s_{t+l+1}) - V_\phi(s_{t+l})\Big) = \left(\sum_{l=0}^{T-t-1} r_{t+l}\right) - V_\phi(s_t)$$
   中间所有未来时刻的价值预测项 $V_\phi(s_{t+1}), \dots, V_\phi(s_{T-1})$ 全部正负抵消，整个多步强化学习实质上退化成了“终局回报减去当前点估值”，付出整座价值网络的算力却丢失了精细时序差分优势。
3. **极端脆弱的实现细节（“37 Implementation Details”与截断 KL 怪象）**：
   强化学习社区著名的实证研究（Engstrom et al., 2020; Huang et al., 2022《*The 37 Implementation Details of PPO*》）早已揭示：PPO 的实际表现极度依赖代码层面的隐式技巧（如优势白化 Whitening、价值损失裁剪、奖励缩放等），有些实现甚至实质上算错了真实策略梯度却碰巧跑出了更高分。Tatsunori 在课堂上（`00:09:40–00:10:15`）分享了他们团队调试 `alpaca_farm` PPO 时的亲身经历：按理说词元级对数概率比 $\log \pi_\theta(y_t) - \log \pi_{\text{ref}}(y_t)$ 有正有负，其关于 $\pi_\theta$ 的期望才是真正的非负 KL 散度；但他们在代码里发现必须强行加上一行违背数学定义的零下界截断 `kl = torch.clamp(logprobs - ref_logprobs, min=0.0)` 才能稳住训练——一旦删掉这行看似“不合法”的 `clamp`，策略立刻抓狂利用负对数比刷高塑形奖励并在几十步内彻底崩溃！

> [!note] 课堂追问辨析：既然 PPO 如此笨重痛苦，为什么不直接用上一讲优雅免价值网络的 DPO？
> Tatsunori 在 `00:12:10–00:13:10` 专门回应了这一自然疑问：
> - **数据形态错配**：DPO（直接偏好优化）的解析推导严格建立在 **Bradley-Terry 成对偏好模型** $P(y_w \succ y_l \mid x) = \sigma(r(x, y_w) - r(x, y_l))$ 之上，天生处理的是“A 比 B 好多少”的相对排序反馈；而数学与代码可验证任务给出的是单条轨迹绝对客观的标量对错 $R(x, y) \in \{0, 1\}$。强行把客观标量奖励硬凑成成对样本喂给 DPO，属于“拿着锤子硬拧螺丝”。
> - **在线探索刚需**：DPO 默认在静态离线偏好集上训练；虽然可以通过多轮迭代采样构造 Online Iterative DPO，但一旦加上在线采样循环、正负配对构造与参考模型同步，其工程复杂度就与在线策略梯度无异，反而失去了策略梯度直接处理任意标量奖励的通用性。

---

### 3.2 GRPO 核心设计：砍掉 Critic 价值网络与组内 Z-Score 相对优势

既然研究社区苦 PPO 的价值网络久矣，又渴望保留 PPO 在线探索与裁剪防崩的优点，一条极具穿透力的极简思路在 **DeepSeekMath（Shao et al., 2024）** 中应运而生，并随后成为支撑 DeepSeek-R1 与整个开源 RLVR 浪潮的标配引擎——这就是**组相对策略优化（Group Relative Policy Optimization, GRPO）**。

GRPO 的设计哲学可以用一句大白话概括：**“想知道模型这次考得算好还是算差，何必专门养一座价值神经网络来猜预期分数？把同一道题让当前模型一口气独立做 $G$ 遍（比如 8 遍或 16 遍），拿每次得分跟这 $G$ 遍的平均分比一比高低不就完了吗！”**

![GRPO去价值网络核心目标函数与PPO参考目标对比](assets/Lec13-推理强化学习RLVR与GRPO/grpo_vs_ppo_objective_slide.png)

来源时间：[00:15:20–00:17:06](https://www.bilibili.com/video/BV1msTD6CE6j?p=16&t=920) — 读图要点：幻灯片完整摘录了 Shao et al. (2024) 原始论文中 GRPO 的三大核心公式：式 (1) 组平均裁剪代理目标与直接外置的 KL 正则项，式 (2) 逐采样点保证恒非负的近似 KL 散度估计器，式 (3) 完全无需价值网络的组内 Z-score 优势函数 $A_i = \frac{r_i - \text{mean}(\mathbf{r})}{\text{std}(\mathbf{r})}$；右侧附带 PPO 裁剪项作直观结构对照，底部黑体点明在纯在线（每次采样后立即单步更新）场景下裁剪恒不触发，GRPO 直接化简为带组归一化奖励的纯净策略梯度。

下面我们将原始 DeepSeekMath 论文中完整的词元级 **GRPO 优化目标函数** $\mathcal{J}_{\text{GRPO}}(\theta)$ 严谨展开，并逐一拆解其中三个关键模块的数学与工程巧思：

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{q \sim \rho, \, \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(\cdot \mid q)} \left[ \frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left( \min\Big( r_{i,t}(\theta) \hat{A}_{i,t}, \, \text{clip}\big(r_{i,t}(\theta), 1 - \epsilon, 1 + \epsilon\big) \hat{A}_{i,t} \Big) - \beta \, \mathbb{D}_{\text{KL}}\big(\pi_\theta \,\|\, \pi_{\text{ref}}\big)_{i,t} \right) \right]$$

- $q \sim \rho$：从题库采样的输入问题（对应第 2 章记号中的 $x$）；
- $\{o_1, o_2, \dots, o_G\}$：由采样策略 $\pi_{\theta_{\text{old}}}(\cdot \mid q)$ 针对同一问题 $q$ 独立采样生成的 $G$ 条完整回答组（对应第 2 章的 $\{y^{(1)}, \dots, y^{(G)}\}$），$|o_i|$ 为第 $i$ 条回答的词元长度；
- $r_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$：第 $i$ 条回答在第 $t$ 个词元位置上的新旧策略重要性概率比（无量纲）；
- $\epsilon > 0$：PPO 裁剪超参数（常用 $\epsilon = 0.2$），限制单步更新偏离旧策略的幅度；
- $\beta \ge 0$：KL 散度正则惩罚系数（注：在许多近期纯数学 RLVR 实验中被进一步调低甚至置为 $0$ 以释放长程探索空间）；
- $\hat{A}_{i,t}$：赋给第 $i$ 条回答第 $t$ 个词元的优势估计值。在标准结果监督（Outcome Supervision）下，验证器对每条完整回答 $o_i$ 打出一个标量总分 $r_i = R(q, o_i)$，计算**组内 Z-score（标准分数）** 并将其广播（Broadcast）给该回答内部的所有词元 $t = 1, \dots, |o_i|$：

$$\hat{A}_{i, 1} = \hat{A}_{i, 2} = \dots = \hat{A}_{i, |o_i|} = A_i = \frac{r_i - \text{mean}(\{r_1, r_2, \dots, r_G\})}{\text{std}(\{r_1, r_2, \dots, r_G\}) + \varepsilon_{\text{std}}}$$

- $\text{mean}(\{r_1, \dots, r_G\}) = \frac{1}{G}\sum_{k=1}^G r_k \triangleq \mu$：当前问题 $q$ 下 $G$ 条采样回答的组内平均奖励；
- $\text{std}(\{r_1, \dots, r_G\})$：该组奖励的标准差；$\varepsilon_{\text{std}}$ 为防止组内全对或全错（标准差为 `0`）时发生除零 `NaN` 爆炸的微小数值稳定常数（如 `1e-4` 或 `1e-8`）。

同时，请特别留意上图中式 (2) 所采用的 **Schulman $k_3$ 无偏非负 KL 散度估计器**，它直接优雅地根治了前文 `alpaca_farm` 被迫用硬截断 `clamp(min=0)` 修补负值的尴尬：

$$\mathbb{D}_{\text{KL}}\big(\pi_\theta \,\|\, \pi_{\text{ref}}\big)_{i,t} = \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} - \log \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} - 1$$

- 令对数概率比 $\Delta = \log \pi_{\text{ref}} - \log \pi_\theta$，则上式即 $f(\Delta) = e^{\Delta} - \Delta - 1$。由基础微积分不等式 $e^{\Delta} \ge 1 + \Delta$（当且仅当 $\Delta = 0$ 即 $\pi_\theta = \pi_{\text{ref}}$ 时取等号），**该逐词元估计量在每一个采样点上都严格非负（$\ge 0$）**，同时对 $o_{i,t} \sim \pi_\theta$ 求期望时：
  $$\mathbb{E}_{o_{i,t} \sim \pi_\theta}\left[\frac{\pi_{\text{ref}}(o_{i,t})}{\pi_\theta(o_{i,t})} - \log\frac{\pi_{\text{ref}}(o_{i,t})}{\pi_\theta(o_{i,t})} - 1\right] = \underbrace{\sum_v \pi_\theta(v)\frac{\pi_{\text{ref}}(v)}{\pi_\theta(v)}}_{= \sum_v \pi_{\text{ref}}(v) = 1} + \sum_v \pi_\theta(v)\log\frac{\pi_\theta(v)}{\pi_{\text{ref}}(v)} - 1 = D_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$$
  既免除了对整个十万级词表求精确全分布 KL 的显存开销，又在数学上同时满足**逐点非负性**与**全局期望无偏性**！（顺带指出一个实现细节：不同文献将 KL 直接加进损失函数求梯度，还是作为奖励塑形项放进 Advantage 里切断梯度，对应略有不同的梯度表达式；GRPO 选择将其直接置于损失函数外层显式求导，训练稳定性极佳。）

砍掉了整座 Critic 价值网络、代码核心逻辑缩减到不足百行的 GRPO，实战战斗力究竟如何？让我们看斯坦福课堂引用的 DeepSeekMath 原始消融实验：

![DeepSeekMath在GSM8K与MATH基准上GRPO对比RFT的训练曲线](assets/Lec13-推理强化学习RLVR与GRPO/deepseekmath_grpo_vs_rft_curves.png)

来源时间：[00:19:15–00:20:02](https://www.bilibili.com/video/BV1msTD6CE6j?p=16&t=1155) — 读图要点：在 DeepSeekMath-Instruct 1.3B 模型上，左图 GSM8K 与右图竞赛级 MATH 基准均显示，仅用结果监督的在线组相对策略优化（`GRPO+OS`，黄色曲线）与带过程监督版本（`GRPO+PS`，蓝色曲线）在整段 8000 步训练中全程大幅碾压离线拒绝采样微调（`RFT`，紫色曲线）与在线拒绝采样微调（`Online RFT`，绿色曲线）。

这张图释放了两个极其强烈的实证信号：① 哪怕完全不用价值网络，仅靠组内相对比较产生的正负双向梯度（`GRPO+OS`），也能在 GSM8K 上将准确率从 $56.5\%$ 一路推高至 $64\%+$，远超只筛选正确答案做正向微调的 `Online RFT`（约 $61.5\%$）；② 过程监督 `GRPO+PS` 虽然比纯结果监督 `GRPO+OS` 略高约 $1\%$，但两者的核心增益绝大部分已经由纯结果监督的 `GRPO+OS` 贡献——这直接为后来 DeepSeek-R1 彻底果断抛弃复杂的 PRM 埋下了伏笔。

---

### 3.3 组均值基线 $\mu_i$ 的 $\frac{G-1}{G}$ 无偏缩放严格证明与留一法（RLOO）等价关系

现在，让我们拿起数学放大镜，像斯坦福原片 `00:20:10–00:22:30` 与专题课 `BV1gsxm6QE3s` P7 `00:00:15–00:02:30` 那样发出灵魂拷问：**GRPO 的组内归一化优势 $A_{i,j} = \frac{r_{i,j} - \mu_i}{\text{std}_i}$ 真的还是原始期望回报 $J(\theta)$ 的无偏策略梯度吗？**

为了把问题彻底剥离清楚，我们按 `BV1gsxm6QE3s` P7 的严谨教学拆解，把从 REINFORCE 到标准 On-Policy GRPO 的演进拆成**三处独立改动**——① 减去组均值基线 $\mu_i$；② 除以组标准差 $\text{std}_i$；③ 除以序列词元长度 $|y|$——先单独检验第一处改动：**减去组均值 $\mu_i$**！

请敏锐地注意这里与第 2.4 节基线无偏性定理的一处微妙冲突：对于固定的一道题 $x$，组均值定义为这 $G$ 条独立采样回答的平均奖励：

$$\mu = \frac{1}{G} \sum_{k=1}^{G} r^{(k)}, \qquad \text{其中 } r^{(k)} \triangleq R\big(x, y^{(k)}\big), \quad y^{(1)}, \dots, y^{(G)} \stackrel{\text{i.i.d.}}{\sim} \pi_\theta(\cdot \mid x)$$

当我们计算组内第 $j$ 条回答的梯度项 $\big(r^{(j)} - \mu\big) \nabla_\theta \log \pi_\theta(y^{(j)} \mid x)$ 时，**基线 $\mu$ 的求和式里赫然包含着第 $j$ 条回答自己的奖励 $\frac{1}{G} r^{(j)}$！也就是说，$\mu$ 依赖于当前回答 $y^{(j)}$，打破了 2.4 节“基线 $b$ 与当前采样动作 $y$ 独立”的前提条件！** 这会不会把策略梯度搞歪？让我们跟随 `BV1gsxm6QE3s` P7 的完整推导块一步步揭晓真相：

![GRPO组均值基线导致期望梯度产生(G-1)/G常数缩放的严格证明](assets/Lec13-推理强化学习RLVR与GRPO/grpo_group_mean_scaling_proof.png)

来源时间：[00:00:56–00:02:25](https://www.bilibili.com/video/BV1gsxm6QE3s?p=7&t=56) — 读图要点：式 (16.1)–(16.5) 展示了精妙的拆项证明：将组均值 $\mu_i$ 拆成含自身项 $\frac{1}{G} r^{(j)}$ 与其余 $G-1$ 条独立样本和 $\frac{1}{G}\sum_{k \neq j} r^{(k)}$ 后，后者因独立于 $y^{(j)}$ 且满足得分函数零期望性质而全部精确归零，最终证明减去组均值仅引入了一个已知常数缩放因子 $\frac{G-1}{G}$，完全不改变真实策略梯度的方向！

**定理（组均值基线的 $\frac{G-1}{G}$ 期望缩放定理）**：设给定问题 $x$ 后独立同分布采样 $G$（$G \ge 2$）条轨迹 $y^{(1)}, \dots, y^{(G)} \stackrel{\text{i.i.d.}}{\sim} \pi_\theta(\cdot \mid x)$，记 $\pi^{(j)} \triangleq \pi_\theta(y^{(j)} \mid x)$，$\mu \triangleq \frac{1}{G}\sum_{k=1}^G r^{(k)}$。则仅减组均值的梯度估计器满足：

$$\mathbb{E}_{x \sim \rho}\mathbb{E}_{y^{(1:G)} \stackrel{\text{i.i.d.}}{\sim} \pi_\theta(\cdot \mid x)}\left[\frac{1}{G} \sum_{j=1}^{G} \big(r^{(j)} - \mu\big) \nabla_\theta \log \pi_\theta\big(y^{(j)} \mid x\big)\right] = \frac{G - 1}{G} \nabla_\theta J(\theta)$$

**严格分步证明**：
固定题目 $x$，先计算内层对 $G$ 条独立轨迹联合分布的期望。由期望线性性，先交换期望与组内求和顺序（式 16.1）：

$$\mathbb{E}\left[\frac{1}{G} \sum_{j=1}^{G} \big(r^{(j)} - \mu\big) \nabla_\theta \log \pi^{(j)}\right] = \frac{1}{G} \sum_{j=1}^{G} \mathbb{E}\Big[\big(r^{(j)} - \mu\big) \nabla_\theta \log \pi^{(j)}\Big]$$

将第 $j$ 项中的组均值 $\mu$ 拆分为“第 $j$ 条自身”与“其余所有异号索引 $k \neq j$”两部分：$\mu = \frac{1}{G} r^{(j)} + \frac{1}{G} \sum_{k \neq j} r^{(k)}$。代入 $r^{(j)} - \mu$ 合并同类项（式 16.2）：

$$r^{(j)} - \mu = r^{(j)} - \frac{1}{G} r^{(j)} - \frac{1}{G} \sum_{k \neq j} r^{(k)} = \frac{G - 1}{G} r^{(j)} - \frac{1}{G} \sum_{k \neq j} r^{(k)}$$

将其代回第 $j$ 项期望内部并按线性性拆开：

$$\mathbb{E}\Big[\big(r^{(j)} - \mu\big) \nabla_\theta \log \pi^{(j)}\Big] = \frac{G - 1}{G} \mathbb{E}\Big[r^{(j)} \nabla_\theta \log \pi^{(j)}\Big] - \frac{1}{G} \sum_{k \neq j} \mathbb{E}\Big[r^{(k)} \nabla_\theta \log \pi^{(j)}\Big]$$

关键一步来了（式 16.3）：当索引 $k \neq j$ 时，第 $k$ 条采样轨迹 $y^{(k)}$ 与第 $j$ 条采样轨迹 $y^{(j)}$ 是在给定 $x$ 下**相互独立**生成的！根据独立随机变量乘积的期望等于期望的乘积 $\mathbb{E}[XY] = \mathbb{E}[X]\mathbb{E}[Y]$，且由 2.4 节已证的得分函数零期望引理 $\mathbb{E}[\nabla_\theta \log \pi^{(j)}] = \mathbf{0}$，对任意 $k \neq j$ 恒有：

$$\mathbb{E}\Big[r^{(k)} \nabla_\theta \log \pi^{(j)}\Big] = \mathbb{E}\big[r^{(k)}\big] \cdot \underbrace{\mathbb{E}\big[\nabla_\theta \log \pi^{(j)}\big]}_{= \mathbf{0}} = \mathbf{0}$$

所有 $G - 1$ 个交叉项干干净净全部化为零向量（式 16.4）！再注意到组内 $j = 1, \dots, G$ 同分布，每一项 $\mathbb{E}[r^{(j)} \nabla_\theta \log \pi^{(j)}]$ 都等于单样本真实内层梯度 $\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}[R(x, y)\nabla_\theta \log \pi_\theta(y \mid x)]$。将其对 $j=1\dots G$ 求平均后再补回外层对 $x \sim \rho$ 的期望（式 16.5）：

$$\frac{1}{G} \sum_{j=1}^{G} \frac{G - 1}{G} \mathbb{E}_{y \sim \pi_\theta}\big[R(x, y)\nabla_\theta \log \pi_\theta(y \mid x)\big] \xrightarrow{\mathbb{E}_{x \sim \rho}} \frac{G - 1}{G} \nabla_\theta J(\theta)$$

定理得证！

> [!important] 补充推导：组均值基线与留一法基线（Leave-One-Out / RLOO）的精确代数恒等关系
> 为什么偏偏会出现 $\frac{G-1}{G}$ 这个系数（例如 $G=8$ 时为 $\frac{7}{8} = 0.875$；若极端取 $G=1$，则 $\frac{1-1}{1} = 0$，单样本减自身永远得零梯度）？
>
> 在强化学习文献（如 Kool et al., 2019; Ahmadian et al., 2024《*Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs*》提出的 **RLOO** 算法）中，构造严格独立于第 $j$ 个样本的天然无偏基线是**留一法均值（Leave-One-Out Baseline）**——即只用同组其余 $G - 1$ 条回答的平均分做第 $j$ 条回答的基线：
> $$b_{\text{RLOO}}^{(j)} \triangleq \frac{1}{G - 1} \sum_{k \neq j} r^{(k)}$$
> 现在让我们对刚刚在式 (16.2) 中化简出的 $r^{(j)} - \mu$ 提取公因式 $\frac{G-1}{G}$：
> $$r^{(j)} - \mu = \frac{G - 1}{G} r^{(j)} - \frac{1}{G} \sum_{k \neq j} r^{(k)} = \frac{G - 1}{G} \left( r^{(j)} - \frac{1}{G - 1} \sum_{k \neq j} r^{(k)} \right) = \frac{G - 1}{G} \Big( r^{(j)} - b_{\text{RLOO}}^{(j)} \Big)$$
> **真相大白！** 原来“减去包含自身的组均值 $\mu$”，在每一个样本点上都**逐点恒等于**“减去严格独立的留一法无偏基线 $b_{\text{RLOO}}^{(j)}$ 后再统一乘以常数 $\frac{G-1}{G}$”！因为在固定超参数 $G$ 下，$\frac{G-1}{G}$ 只是一个全局正常数（完全等价于把学习率 $\alpha$ 略微缩小至 $\frac{G-1}{G}\alpha$；或者在分母中用无偏系数 $\frac{1}{G-1}$ 替代 $\frac{1}{G}$ 即可 100% 消除该缩放），所以**单纯减去组均值 $\mu_i$ 完全保留了真实策略梯度的无偏方向**！真正破坏梯度无偏性的，是接下来标准 GRPO 额外叠加的**改动二（除以依赖样本的组标准差 $\text{std}_i$）**与**改动三（除以依赖样本的序列长度 $|y|$）**——这两者的深刻偏差我们将在第四章全面清算。

---

### 3.4 On-Policy 与 Off-Policy 多步更新机制、PyTorch 核心实现与数值算例追踪

在深入变体消融之前，我们先将 `BV1gsxm6QE3s` P7 后半段（`00:06:15–00:10:55`）与 `diy-llm` 第 14 章 3.3 节的工程闭环打通，厘清 **On-Policy（在线单步版）GRPO** 与 **Off-Policy（经验池多步复用版）GRPO** 的运行机制差异及核心 PyTorch 代码实现。

为什么要区分这两个版本？在纯 **On-Policy GRPO** 中，每一轮迭代由当前最新策略 $\pi_{\theta_k}$ 采样生成 $B \times G$ 条轨迹，算出优势后**只做 1 步梯度上升更新**得到 $\pi_{\theta_{k+1}}$，随即把这批来之不易的轨迹全部丢弃，下一轮重新用 $\pi_{\theta_{k+1}}$ 采样。此时在梯度计算点上恒有 $\theta = \theta_{\text{old}}$，故新旧策略重要性概率比 $r_{i,t}(\theta) = \frac{\pi_\theta}{\pi_{\theta_{\text{old}}}} \equiv 1.0$，裁剪区间 $[1 - \epsilon, 1 + \epsilon]$ 永远不会触发！注意一个极关键的自动微分细节：**虽然在数值上 $\frac{\pi_\theta}{\pi_{\theta_{\text{old}}}} = 1$，但在计算图中分母 $\pi_{\theta_{\text{old}}}$ 是切断梯度（`detach`）的常数，因此对比率 $\frac{\pi_\theta}{\text{ sg }(\pi_\theta)}$ 求梯度满足 $\nabla_\theta \left(\frac{\pi_\theta}{\text{sg}(\pi_\theta)}\right) = \frac{\nabla_\theta \pi_\theta}{\pi_\theta} = \nabla_\theta \log \pi_\theta$，恰好在自动微分中等价于直接对 $\log \pi_\theta$ 求导！**

然而在工业级训练中，用 vLLM 自回归采样一批长达几千词元的轨迹耗时极长，而做一次前向+反向矩阵乘法更新极快。为了不让昂贵的训练 GPU 大部分时间闲置空等采样，**Off-Policy GRPO** 引入了小步经验回放缓冲机制：

![Off-Policy离线GRPO经验回放池样本复用与重要性采样更新流程](assets/Lec13-推理强化学习RLVR与GRPO/off_policy_grpo_replay_lifecycle.png)

来源时间：[00:09:05–00:10:45](https://www.bilibili.com/video/BV1gsxm6QE3s?p=7&t=545) — 读图要点：阶段一由旧基准策略 $\pi_{\text{old}}$ 一次性并发采样大批提示（如 $2B$ 或 $4B$ 个问题组），预先算好奖励、组内优势 $\hat{A}_i$ 与旧策略逐词元对数概率 $\log \pi_{\text{old}}$ 存入经验回放池 $\mathcal{D}$；阶段二在连续多轮参数更新（Round 1, Round 2...）中无需重新在线采样，直接从池中抽取微批次并通过重要性采样比率 $\rho_t = \frac{\pi_\theta(o_t \mid q)}{\pi_{\text{old}}(o_t \mid q)}$ 及 PPO 裁剪算子修正策略漂移。

下面我们给出一段同时兼容 **On-Policy 单步更新** 与 **Off-Policy 多步裁剪更新**、可直接独立运行核验的精简 PyTorch 核心函数（融合斯坦福课堂推荐的 McGill `nano-aha-moment` 参考实现与 CS336 规范接口），并用一组手算数值案例逐行核对张量状态：

```python
import torch

def compute_group_normalized_advantages(
    rewards: torch.Tensor,
    group_size: int,
    use_std_norm: bool = True,
    eps: float = 1e-4,
) -> torch.Tensor:
    """
    计算组内相对优势 A_{i,j}。
    输入:
        rewards: 形状 [B * G] 的一维浮点张量，按每个 prompt 连续排列 G 条采样奖励。
        group_size: 每道题的采样条数 G。
        use_std_norm: True 对应标准 GRPO (除以组内标准差); False 对应 Dr.GRPO (仅减组均值)。
    返回:
        advantages: 形状 [B * G] 的一维优势张量（无梯度）。
    """
    assert rewards.numel() % group_size == 0, "总轨迹数必须是 group_size (G) 的整数倍"
    # 重塑为 [B, G]，沿组维度 dim=1 求统计量
    grouped_r = rewards.view(-1, group_size)                      # [B, G]
    group_mean = grouped_r.mean(dim=1, keepdim=True)              # [B, 1]
    centered = grouped_r - group_mean                             # [B, G]

    if use_std_norm:
        # 注意：PyTorch 的 .std() 默认 correction=1 (无偏样本标准差除以 G-1)；
        # 原始公式定义为总体标准差 (correction=0，除以 G)，此处显式指定 correction=0 消除歧义
        group_std = grouped_r.std(dim=1, correction=0, keepdim=True)
        adv = centered / (group_std + eps)
    else:
        adv = centered

    return adv.reshape(-1).detach()                               # [B * G]


def compute_grpo_loss(
    new_token_logprobs: torch.Tensor,   # [N, T]，当前策略 \pi_\theta 在生成区域的逐 token 对数概率
    old_token_logprobs: torch.Tensor,   # [N, T]，采样策略 \pi_{\theta_old} 的逐 token 对数概率 (已 detach)
    ref_token_logprobs: torch.Tensor,   # [N, T]，参考模型 \pi_{ref} 的逐 token 对数概率 (已 detach)
    response_mask: torch.Tensor,        # [N, T]，1.0 表示有效回答 token，0.0 表示 prompt 或 padding
    seq_advantages: torch.Tensor,       # [N]，每条回答的标量组优势 A_i (已 detach)
    clip_eps: float = 0.2,
    kl_beta: float = 0.01,
    loss_norm_mode: str = "sequence",   # "sequence" (标准 GRPO) 或 "constant" (Dr.GRPO)
    max_gen_len: int = 512,
) -> tuple[torch.Tensor, dict]:
    """计算带 PPO 裁剪与 k3 无偏非负 KL 惩罚的 GRPO 损失（取负号供优化器 minimize）。"""
    # 1. 将序列级优势 [N] 扩展为 [N, 1] 以广播对齐每个有效生成 token [N, T]
    adv_t = seq_advantages.unsqueeze(1)                           # [N, 1]

    # 2. 重要性采样比率 r_{i,t}(\theta) = exp(log \pi_\theta - log \pi_old)
    log_ratio = new_token_logprobs - old_token_logprobs.detach()
    ratio = torch.exp(log_ratio)                                  # [N, T]

    # 3. PPO 裁剪代理目标
    surr1 = ratio * adv_t
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
    per_token_pg_obj = torch.minimum(surr1, surr2)                # [N, T]

    # 4. Schulman k3 逐点非负无偏 KL 估计: exp(log_ref - log_new) - (log_ref - log_new) - 1
    ref_log_ratio = ref_token_logprobs.detach() - new_token_logprobs
    per_token_kl = torch.exp(ref_log_ratio) - ref_log_ratio - 1.0 # [N, T], 恒 >= 0

    # 5. 组合成需要最小化的逐 token 负目标，并屏蔽非 response 位置
    per_token_loss = -(per_token_pg_obj - kl_beta * per_token_kl) * response_mask

    # 6. 序列/批次损失归一化聚合
    if loss_norm_mode == "sequence":
        # 标准 GRPO：先除以每条回答各自的有效长度 |o_i|，再对 N = B*G 条轨迹求平均
        seq_lengths = response_mask.sum(dim=1).clamp(min=1.0)     # [N]
        loss = (per_token_loss.sum(dim=1) / seq_lengths).mean()
    elif loss_norm_mode == "constant":
        # Dr.GRPO：直接把整批所有有效 token 损失加总，除以固定常数 Z = N * max_gen_len
        constant_z = response_mask.size(0) * max_gen_len
        loss = per_token_loss.sum() / constant_z
    else:
        raise ValueError(f"未知的归一化模式: {loss_norm_mode}")

    with torch.no_grad():
        valid_tokens = response_mask.sum().clamp(min=1.0)
        clip_frac = ((ratio - 1.0).abs() > clip_eps).float().mul(response_mask).sum() / valid_tokens
        mean_kl = (per_token_kl * response_mask).sum() / valid_tokens

    return loss, {"clip_fraction": clip_frac.item(), "mean_kl": mean_kl.item()}
```

> [!warning] PyTorch 实现中最易踩中的两个静默 Bug
> 1. **`torch.std` 的贝塞尔校正（Bessel's Correction）默认值陷阱**：在 NumPy 中 `np.std(r)` 默认除以 $G$（`ddof=0`，总体标准差），而在 PyTorch 中 `tensor.std()` **默认开启贝塞尔无偏校正除以 $\sqrt{G-1}$（`correction=1`）**！当调测试代码极端取 `group_size = 1` 时，`torch.std` 默认会直接除以 `0` 吐出 `NaN`（即便外层加了 `+ 1e-4` 也救不回来，因为 `NaN + 1e-4` 仍是 `NaN`！）。务必显式声明 `correction=0` 或断言 `group_size >= 2`。
> 2. **掩码对齐错位（Off-by-One Shift）**：自回归模型输入 `input_ids` 形状为 `[N, S]` 时，前向输出的 `logits[:, :-1, :]` 预测的是右移一位的目标词元 `input_ids[:, 1:]`。因此传入 `compute_grpo_loss` 的 `response_mask` 必须同步执行右移切片 `mask[:, 1:]`；一旦错位一个索引，提示词最后一个词元就会被当成回答被强行优化，而真正的结束符 `</answer>` 则漏在掩码之外导致模型永远学不会正常收尾停机！

让我们用一组具体输入（$B = 1$ 道题，$G = 4$ 条采样回答，$\varepsilon_{\text{std}} = 0$）手算追踪 `compute_group_normalized_advantages` 在三种典型战况下的数值输出：

- **战况 A（半对半错：$\mathbf{r} = [1, 0, 1, 0]$）**：
  - 组均值 $\mu = \frac{1+0+1+0}{4} = 0.50$；中心化奖励 $\mathbf{r} - \mu = [+0.50, -0.50, +0.50, -0.50]$；
  - 总体标准差 $\text{std} = \sqrt{\frac{1}{4}(0.25 \times 4)} = 0.50$；
  - 标准 GRPO 优势 $\mathbf{A} = [+1.0, -1.0, +1.0, -1.0]$ —— 正负对称，每条正确轨迹获得 $+1.0$ 推力，每条错误轨迹获得 $-1.0$ 斥力。
- **战况 B（仅蒙对 1 条的高难题：$\mathbf{r} = [1, 0, 0, 0]$）**：
  - 组均值 $\mu = 0.25$；中心化奖励 $\mathbf{r} - \mu = [+0.75, -0.25, -0.25, -0.25]$；
  - 总体标准差 $\text{std} = \sqrt{\frac{1}{4}(0.75^2 + 3 \times 0.25^2)} = \sqrt{\frac{0.5625 + 0.1875}{4}} = \frac{\sqrt{3}}{4} \approx 0.4330$；
  - 标准 GRPO 优势 $\mathbf{A} = \left[+\sqrt{3}, -\frac{1}{\sqrt{3}}, -\frac{1}{\sqrt{3}}, -\frac{1}{\sqrt{3}}\right] \approx [\mathbf{+1.732}, -0.577, -0.577, -0.577]$！注意看：由于 $\text{std} \approx 0.433 < 0.5$，那唯一一条珍贵的正确轨迹获得的优势权重从半对半错时的 `+1.0` 被显著放大到了 **`+1.732`**！同时组内四条优势之和依然精确满足 $+1.732 - 3 \times 0.577 = 0$。
- **战况 C（全错或全对：$\mathbf{r} = [0, 0, 0, 0]$ 或 $[1, 1, 1, 1]$）**：
  - 组均值 $\mu = 0$（或 $1$），分子 $\mathbf{r} - \mu = [0, 0, 0, 0]$，分母 `0 + 1e-4 = 1e-4`，输出优势 $\mathbf{A} = [0, 0, 0, 0]$！整组样本对策略梯度贡献恒为零（只剩 KL 正则项拉回 $\pi_{\text{ref}}$），算力完全空转——这也正是第 4.5 节 DAPO 动态采样所要消灭的浪费源头。

---

### 自测

1. **Off-Policy 单侧裁剪的非对称保护机制追踪**：在 `compute_grpo_loss` 中设裁剪阈值 $\epsilon = 0.2$（即裁剪区间 $[0.8, 1.2]$），忽略 KL 项（$\beta = 0$）。假设经过两步离线微批次更新后，新策略对某两个词元的重要性概率比 $r_t(\theta) = \frac{\pi_\theta}{\pi_{\text{old}}}$ 均飙升到了 **$1.5$**（即新策略赋予这两个词元的概率比采样时提高了 $50\%$）：
   - **情况甲**：该词元位于一条**正确回答**中，其组优势 $\hat{A}_t = +1.0 > 0$；
   - **情况乙**：该词元位于一条**错误回答**中（因与正确回答共享了某些常见前缀而被连带拉高了概率），其组优势 $\hat{A}_t = -1.0 < 0$。
   请分别代入 $\min\big(r_t \hat{A}_t, \, \text{clip}(r_t, 0.8, 1.2)\hat{A}_t\big)$ 计算情况甲与情况乙的目标值及其关于新策略参数 $\theta$ 的梯度是否为零，并解释为什么在相同的 $r_t = 1.5 > 1.2$ 下，一个被截断停止更新、另一个却被全额保留梯度？
2. **组均值与留一法（RLOO）数值互验**：对 3.4 节战况 B 中的四条采样奖励 $\mathbf{r} = [1, 0, 0, 0]$（$G = 4$），请手工算出每条轨迹对应的留一法无偏基线 $b_{\text{RLOO}}^{(j)} = \frac{1}{G-1}\sum_{k \neq j} r^{(k)}$ 及留一法中心化优势 $A_{\text{RLOO}}^{(j)} = r^{(j)} - b_{\text{RLOO}}^{(j)}$，验证它们与组均值中心化优势 $\mathbf{r} - \mu = [+0.75, -0.25, -0.25, -0.25]$ 是否处处精确相差常数倍 $\frac{G-1}{G} = \frac{3}{4}$。

### 参考解答

1. **PPO/GRPO `min` 悲观下界算子的非对称梯度行为解析**：
   - **情况甲（$\hat{A}_t = +1.0 > 0, \, r_t = 1.5$）**：
     - 未裁剪项：$r_t \hat{A}_t = 1.5 \times 1.0 = +1.5$；
     - 裁剪项：$\text{clip}(1.5, 0.8, 1.2) \times 1.0 = 1.2 \times 1.0 = +1.2$；
     - 取两者最小值：$\min(+1.5, +1.2) = \mathbf{+1.2}$（选中常数裁剪分支 $1.2 \hat{A}_t$）。由于常数 $1.2$ 不含当前参数 $\theta$，**关于 $\theta$ 的梯度严格为 $0$**！
     - *物理含义*：对于好词元（$\hat{A}_t > 0$），策略梯度本来想继续推高 $r_t$；既然它已经涨到了 $1.5$（超出安全上限 $1.2$），继续推高会导致策略更新过猛偏离信任域，因此 `min` 算子果断熔断梯度，见好就收。
   - **情况乙（$\hat{A}_t = -1.0 < 0, \, r_t = 1.5$）**：
     - 未裁剪项：$r_t \hat{A}_t = 1.5 \times (-1.0) = -1.5$；
     - 裁剪项：$\text{clip}(1.5, 0.8, 1.2) \times (-1.0) = 1.2 \times (-1.0) = -1.2$；
     - 取两者最小值：因为 $-1.5 < -1.2$，故 $\min(-1.5, -1.2) = \mathbf{-1.5}$（**选中未裁剪的活跃分支 $r_t \hat{A}_t$**）！此时**梯度完全不为零**（等于 $-1.0 \cdot \nabla_\theta r_t(\theta)$），全力把过高的概率往回压！
     - *物理含义与常见错解诊断*：初学者最容易犯的实现错误是先把比率 `ratio` 无脑 `clamp` 到 $[0.8, 1.2]$ 再乘以 `A_t`，而漏掉了外层的 `torch.minimum(surr1, surr2)`！如果在情况乙直接无脑截断比率，一个本该被惩罚的错误词元（$\hat{A}_t < 0$）因为概率不慎涨到了 $1.5$，梯度居然被锁死为 $0$，模型永远无法纠正这次误涨（形成死锁）！外层 `min` 算子构造的是真实收益的**悲观下界（Pessimistic Lower Bound）**：只拦截“顺着优势方向贪得无厌越界”的更新（$\hat{A}>0$ 时拦上界 $1+\epsilon$，$\hat{A}<0$ 时拦下界 $1-\epsilon$），而对“逆着优势方向跑偏”的错误永远保留全额纠偏梯度！

2. **组均值与 RLOO 逐点数值互验（$G = 4, \, \mathbf{r} = [1, 0, 0, 0]$）**：
   - 对第 $j = 1$ 条（$r^{(1)} = 1$）：其余 3 条奖励为 $\{0, 0, 0\}$，故 $b_{\text{RLOO}}^{(1)} = \frac{0+0+0}{3} = 0$，留一优势 $A_{\text{RLOO}}^{(1)} = 1 - 0 = \mathbf{+1.0}$；乘以 $\frac{G-1}{G} = \frac{3}{4}$ 得 $+0.75$，与 $r^{(1)} - \mu = 1 - 0.25 = +0.75$ 分毫不差！
   - 对第 $j \in \{2, 3, 4\}$ 条（$r^{(j)} = 0$）：其余 3 条奖励为 $\{1, 0, 0\}$，故 $b_{\text{RLOO}}^{(j)} = \frac{1+0+0}{3} = \frac{1}{3}$，留一优势 $A_{\text{RLOO}}^{(j)} = 0 - \frac{1}{3} = \mathbf{-\frac{1}{3}}$；乘以 $\frac{3}{4}$ 得 $-\frac{1}{4} = -0.25$，与 $r^{(j)} - \mu = 0 - 0.25 = -0.25$ 处处严格恒等！

### 本章小结

- **GRPO 架构突破**：通过同题并行采样 $G$ 条轨迹构造组内经验统计量（均值 $\mu_i$ 与标准差 $\text{std}_i$），彻底砍掉了与策略模型同尺寸的 Critic 价值网络 $V_\phi$，将强化学习训练方的可训练模型显存开销直接腰斩，并配合逐点非负的 $k_3$ KL 估计器实现了极简稳定的百行级工业落地。
- **数学边界与遗留隐患**：尽管单纯减去组均值 $\mu_i$ 严格等价于无偏留一法基线乘以固定常数 $\frac{G-1}{G}$，但标准 GRPO 额外引入的 $\frac{1}{\text{std}_i}$ 与 $\frac{1}{|o_i|}$ 两项依赖于样本轨迹的归一化因子，已经在悄然间改写了模型真正优化的数学目标——下一章我们将揭开这两项因子引发的“错误回答长度失控膨胀”与“难度权重扭曲”之谜。

---

## 四、算法变体深度剖析与消融对比：Dr.GRPO、RFT、MaxRL 与裁剪演进（DAPO / GSPO）

### 4.1 五种策略梯度变体的三轴解耦统一框架（基线 × 优势缩放 × 损失归一化）

在 DeepSeek-R1 开源引爆全球推理热潮后的短短数月内，学术界与工业界纷纷对 GRPO 的目标函数展开了严密的数学审计：为什么用标准 GRPO 训练模型时，回答的词元长度总是不可遏制地一路狂飙到几千甚至上万词元？是不是所有变体算法都在修补同一个底层公式？

`BV1gsxm6QE3s` P15（`00:00:15–00:01:50`）提供了一套极具洞察力的统一分析框架：**所有主流在线强化学习推理变体（标准 GRPO、GRPO-constant、Dr.GRPO、拒绝采样微调 RFT 以及 MaxRL），共享着完全相同的前向采样与判分主干，它们之间的全部数学差异仅仅体现为三个正交组件开关的不同组合**：

1. **基线开关（Baseline）**：是否从原始奖励 $r_{i,j}$ 中减去组内均值 $\mu_i$（选 `mean` 产生正负双向推拉信号；选 `none` 则在 `0/1` 奖励下仅保留正样本信号）。
2. **优势缩放器（Advantage Normalizer）**：在中心化之后，除以什么组统计量来缩放该题目的权重（选 `std` 除以组标准差 $\text{std}_i$；选 `none` 不做任何缩放；选 `mean` 除以组平均答对率 $\mu_i$）。
3. **损失归一化器（Loss Normalization）**：在将整批 $B \times G$ 条序列的逐词元对数似然梯度聚合为一个标量总损失时，如何分配长序列与短序列的词元权重（选 `sequence` 先按每条回答自身的长度 $L_{i,j} = |y^{(i,j)}|$ 求内部词元平均、再跨序列求平均；选 `constant` 则将所有序列的所有有效词元直接求和，统一除以与具体生成长度无关的全局固定常数 $Z$）。

![五种大模型策略梯度强化学习变体的三轴解耦统一计算框架](assets/Lec13-推理强化学习RLVR与GRPO/five_rl_estimators_unified_pipeline.png)

来源时间：[00:00:25–00:01:45](https://www.bilibili.com/video/BV1gsxm6QE3s?p=15&t=25) — 读图要点：顶部展示了五种算法共享的四阶段流水线；下方五排对照表逐行拆解了 `标准 GRPO`、`GRPO_constant`、`Dr. GRPO`、`RFT` 与 `MaxRL` 在去基线、优势缩放与损失归一化三列上的精确配置，并在最右列给出对应的完整策略梯度估计器总式 $\hat{g}$。

借助这张全景路线图，我们接下来逐一解剖每一个设计选择背后深藏的优化动力学效应。

---

### 4.2 Dr.GRPO 揭示标准 GRPO 的两大隐式优化偏差：越错越废话与极端难度放大

在斯坦福原片 `00:22:00–00:25:55`、`00:38:30–00:39:58` 以及专题课 `BV1gsxm6QE3s` P15（`00:01:45–00:05:55`）中，两位讲者不约而同地重点剖析了新加坡国立大学与 Sea AI Lab 团队发表的代表性批判论文 **《*Understanding R1-Zero-Like Training: A Critical Perspective*》（Liu et al., 2025，提出 Dr.GRPO，即 "GRPO Done Right"）**。

这篇工作一针见血地指出：早期人们看到 R1-Zero 训练过程中平均思维链长度随步数一路翻倍增长时，曾浪漫地将其全部归功于“模型自主涌现出了深思熟虑的智慧”；然而严密的对照实验揭露了一个令人警醒的真相——**标准 GRPO 目标函数中的 $\frac{1}{|o_i|}$ 序列长度归一化项自带严重的非对称长度偏置（Response-Level Length Bias），它在暗中纵容甚至鼓励模型在发现自己做不出题时疯狂输出冗长废话来逃避负梯度惩罚！**

![标准GRPO长度偏置机理与Dr.GRPO训练长度收敛对比曲线](assets/Lec13-推理强化学习RLVR与GRPO/dr_grpo_length_bias_dynamics.png)

来源时间：[00:23:40–00:24:55](https://www.bilibili.com/video/BV1msTD6CE6j?p=16&t=1420) — 读图要点：上方英文段落阐明了除以响应长度 $|o_i|$ 如何对正优势（鼓励更短正确答案）与负优势（减轻更长错误答案的逐词元惩罚）施加截然相反的长度诱导；下方五联实验图显示，在获得同等甚至略优训练奖励（图 1）与评测基准分（图 5）的前提下，无偏的 `Dr. GRPO`（红线）输出长度在约 500 词元处平稳收敛（图 2），而标准 `GRPO`（灰线）的平均输出长度与错误样本长度（图 4，飙升至 1.8k 词元）则失控线性膨胀！

为什么一个简单的 $\frac{1}{|o_i|}$（在公式中即 $\frac{1}{L_{i,j}}$）会酿成“**答对倾向精简、答错倾向无限废话**”的怪异行为？让我们写出标准 GRPO（式 19）与移除两处偏差后的 **Dr.GRPO**（式 22）在纯在线场景下的策略梯度估计器，做一次精确到单个词元权重的定量对比：

$$\hat{g}_{\text{GRPO}} = \frac{1}{BG} \sum_{i=1}^{B} \sum_{j=1}^{G} \frac{r_{i,j} - \mu_i}{\text{std}_i} \cdot \frac{1}{|y^{(i,j)}|} \sum_{t=1}^{|y^{(i,j)}|} \nabla_\theta \log \pi_\theta\big(y_t^{(i,j)} \mid x^{(i)}, y_{<t}^{(i,j)}\big)$$

$$\hat{g}_{\text{Dr.GRPO}} = \frac{1}{Z} \sum_{i=1}^{B} \sum_{j=1}^{G} \big(r_{i,j} - \mu_i\big) \sum_{t=1}^{|y^{(i,j)}|} \nabla_\theta \log \pi_\theta\big(y_t^{(i,j)} \mid x^{(i)}, y_{<t}^{(i,j)}\big)$$

- $Z = B \cdot G \cdot L_{\max}$：与当次采样实际生成长度 $|y^{(i,j)}|$ 完全无关的全局固定归一化常数（$L_{\max}$ 为预设最大生成词元上限，如 $512$ 或 $4096$）；
- 注意在 $\hat{g}_{\text{Dr.GRPO}}$ 中，因为 $Z$ 与轨迹 $y$ 完全无关，且 $\text{std}_i$ 已被移除，根据第 3.3 节已证定理，它的数学期望严格等于 $\frac{B \cdot G}{Z} \cdot \frac{G-1}{G} \nabla_\theta J(\theta) = \frac{G-1}{G L_{\max}} \nabla_\theta J(\theta)$ —— **100% 忠实无偏地指向原始期望准确率 $\nabla_\theta J(\theta)$！**

现在让我们从**“单个词元分到的权重”**与**“整条序列所有词元累加的总权重”**两个视角审视两者的分歧：

![序列长度归一化与常数归一化在单Token及整条序列上的权重分布曲线](assets/Lec13-推理强化学习RLVR与GRPO/sequence_vs_constant_length_norm_weights.png)

来源时间：[00:03:30–00:05:45](https://www.bilibili.com/video/BV1gsxm6QE3s?p=15&t=210) — 读图要点：左图 (a) 展示单个 Token 分到的相对权重：按序列长度归一化（黑实线 $\propto 1/|y|$）随长度双曲衰减，短句词元权重极高而长句词元权重被严重稀释，常数归一化（蓝虚线 $1/Z$）则对所有词元一视同仁；右图 (b) 展示整条序列累积总权重：序列长度归一化强行把 40 词元与 600 词元回答的总权重拉平为常数 $1$，常数归一化则使整句总奖惩力度随序列长度 $|y|$ 线性累积。

让我们构造一组触目惊心的**具体数值算例**来彻底看穿标准 GRPO 里的“刷废话逃逸漏洞”：
假设在同一道难题组内，有两条**同样答错**的轨迹 $y_{\text{short}}$ 与 $y_{\text{long}}$，它们拿到的组内负优势完全相同，均为 $A = -1.0$：
- 轨迹 $y_{\text{short}}$ 老老实实算了 `50` 个词元得出错误结论停机（$|y_{\text{short}}| = 50$）；
- 轨迹 $y_{\text{long}}$ 在算不出来时反复车轱辘话自我重复 `"Wait, let me re-read the problem carefully... Let's check case 1 again..."`，硬生生拖到 `1000` 个词元才给出错误答案（$|y_{\text{long}}| = 1000$）。

在**标准 GRPO（除以 $|y|$）** 下会发生什么？
- 老实短错解 $y_{\text{short}}$ 中，**每一个生成词元**承受的负向梯度惩罚系数为 $\frac{-1.0}{50 BG} = \mathbf{-\frac{0.02}{BG}}$，那些导致它迅速收尾的词元遭到重锤打压，概率大幅下降；
- 啰嗦长错解 $y_{\text{long}}$ 中，**每一个生成词元**承受的负向梯度惩罚系数被稀释成了 $\frac{-1.0}{1000 BG} = \mathbf{-\frac{0.001}{BG}}$ —— **单步惩罚强度足足减轻了 20 倍！** 正如 Tatsunori 在斯坦福课堂上（`00:24:05–00:24:35`）打趣的那样：*“假如模型意识到这道数学证明自己死活证不出来了、注定要挨 `-1` 分的板子，在标准 GRPO 下它的最优逃生策略是什么？就是吐出一条趋近无穷长的废话字符串——只要除以无穷大，落在每个词元头上的负惩罚就归零了！”*
- 反之，在**正确回答（$A = +1.0 > 0$）**一侧，标准 GRPO 给 `50` 词元精炼正解的逐词元正激励（$+\frac{0.02}{BG}$）反而高于需要 `500` 词元严密推导的长正解（$+\frac{0.002}{BG}$）。

一正一负叠加之下，标准 GRPO 造就了图 16 子图 3 与子图 4 中极其鲜明的分裂景观：**正确回答的长度增长有限，而错误回答（Incorrect Outputs）的平均长度却从 300 词元一路爆炸到 1800 词元以上！** 换用 **Dr.GRPO 的常数归一化 $\frac{1}{Z}$** 后，每个词元无论藏在多长的句子里都必须公平承受 $-\frac{1}{Z}$ 的足额负惩罚，一条 1000 词元的冗长错解累积的总惩罚力度是 50 词元短错解的 **20 倍**，模型“靠刷废话稀释惩罚”的逃逸通道被彻底焊死，无效词元消耗立竿见影下降近一半！

与此同时，Dr.GRPO 还一并移除了分母上的**组标准差 $\text{std}_i$**，消除了**第二大隐式偏差——问题难度权重偏置（Question-Level Difficulty Bias）**：
在二元 `0/1` 奖励下，若某道题当前组采样 $G=16$ 次拿到了 15 对 1 错（极度简单的题）或 1 对 15 错（极度困难的题），其组内标准差 $\text{std}_i = \sqrt{\frac{15}{256}} \approx 0.242$ 远小于中等难度题（8 对 8 错，$\text{std}_i = 0.50$）。除以 $\text{std}_i$ 相当于给过难与过易这两头的极端题目强行乘上了两倍以上的梯度放大系数！这不仅浪费算力去反复捶打早已学会的简单题，还会把难题中偶然“错过程蒙对答案”的单条噪声轨迹过度放大（我们将在 4.4 节给出这一权重的精确渐近函数对比）。

> [!note] 工程辩证视角：常数归一化与标准差归一化就一无是处吗？
> `BV1gsxm6QE3s` P15（`00:04:30–00:05:50`）与 P17 同样提醒我们保持客观的工程权衡意识：
> - **常数归一化 $\frac{1}{Z}$ 的反向代价**：在答对一侧（$A > 0$），一条 600 词元的啰嗦正确回答包含 600 个正向词元项，其整句总正向梯度权重是 60 词元简洁正确回答的 10 倍，若题库本身偏简单，常数归一化在答对侧对简洁性的约束不如序列长度归一化（这也是为何 Kimi k1.5 在不除以长度的同时，额外设计了专门压缩正确回答的显式长度奖励，详见 5.3 节）。
> - **除以 $\text{std}_i$ 的数值稳定价值**：从自适应优化器步长的角度看，除以 $\text{std}_i$ 能让不同批次的优势二阶矩恒定归一化为 $1$，起到类似梯度范数稳定器的作用。理解偏差的数学根源，才能根据题库难度分布做出清醒取舍。

---

### 4.3 拒绝采样微调（RFT / Expert Iteration）对比策略梯度：负样本排斥力与组信号曲线

在看到策略梯度与基线的复杂方差分析后，许多工程师都会萌生一个极简主义念头：**“既然我们手里有完美无误的规则验证器 $R(x, y) \in \{0, 1\}$，为什么非得留着错误样本算负梯度？干脆让当前模型每道题采样 $G$ 条回答，把所有答错的（$R=0$）直接扔进垃圾桶，只把答对的（$R=1$）留下来做标准正向 SFT 微调，循环迭代几轮不就行了吗？”**

这种方法在文献中被称为**拒绝采样微调（Rejection Sampling Fine-Tuning, RFT）**，其多轮在线版本亦称 **专家迭代（Expert Iteration, ExIt / ReST / STaR）**。对照图 15 第四行，在线 RFT（采用常数归一化 $\frac{1}{Z}$）的梯度估计器其实就是**完全不减基线的原始 REINFORCE**：

$$\hat{g}_{\text{RFT}} = \frac{1}{Z} \sum_{i=1}^{B} \sum_{j=1}^{G} \mathbb{I}\big\{r_{i,j} = 1\big\} \sum_{t=1}^{|y^{(i,j)}|} \nabla_\theta \log \pi_\theta\big(y_t^{(i,j)} \mid x^{(i)}, y_{<t}^{(i,j)}\big)$$

- $\mathbb{I}\{r_{i,j} = 1\} \in \{0, 1\}$：指示函数，由于 $r_{i,j} \in \{0, 1\}$，它恒等于 $r_{i,j}$ 本身！错误样本因乘以 $0$ 被自动拒绝过滤。

令人吃惊的一幕出现了（`BV1gsxm6QE3s` P16 `00:01:00–00:03:15`）：如果我们记当前策略在单道题目 $x$ 上的真实期望答对率为 $\eta(x) \triangleq \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}[R(x, y)]$，并固定单题取 $Z = G$，比较单题上 $\hat{g}_{\text{RFT}}(x)$ 与 $\hat{g}_{\text{Dr.GRPO}}(x)$ 的数学期望：
- **RFT 的梯度期望**：由 2.3 节 REINFORCE 定理，$\mathbb{E}[\hat{g}_{\text{RFT}}(x)] = \nabla_\theta \eta(x)$；
- **Dr.GRPO 的梯度期望**：由 3.3 节组均值缩放定理，$\mathbb{E}[\hat{g}_{\text{Dr.GRPO}}(x)] = \frac{G - 1}{G} \nabla_\theta \eta(x)$。

当 $G = 8$ 时，$\frac{G-1}{G} = 0.875$ —— **两者的数学期望方向竟然 $100\%$ 完全重合，大小仅相差微不足道的 $12.5\%$（调一下学习率就能抹平）！** 既然期望梯度方向一模一样，为什么无论是图 12 DeepSeekMath 的 `Online RFT` 对比 `GRPO`，还是斯坦福原片 `00:54:55–00:55:35` 展示的 Kimi k1.5 大规模 `ReST（专家迭代）` 对比 `RL` 消融实验，带负梯度的 RL 始终大幅碾压只学正样本的 RFT？

`BV1gsxm6QE3s` P16（`00:03:20–00:06:55`）从**“每一步更新把梯度预算花在了哪类难度的题目上”**这一全新视角，推导出了一个极具说服力的定量指标——**单题组内优势绝对值总和** $S(n_c) \triangleq \sum_{j=1}^{G} |A_j|$（衡量当一组 $G$ 条采样中有 $n_c \in \{0, 1, \dots, G\}$ 条答对时，该道题在当步反向传播中总共贡献了多强的梯度信号量）：

- **在 RFT 中**：优势即为原始奖励 $A_j = r_j \in \{0, 1\}$。组内有 $n_c$ 条答对、$G - n_c$ 条答错，故整组总梯度权重随 $n_c$ **严格线性递增**：

$$S_{\text{RFT}}(n_c) = \sum_{j=1}^{G} |r_j| = n_c$$

- **在 Dr.GRPO 中**：组均值 $\mu = \frac{n_c}{G}$。
  - 对于那 $n_c$ 条答对样本（$r_j = 1$），每条的正优势绝对值为 $\left|1 - \frac{n_c}{G}\right| = \frac{G - n_c}{G}$；
  - 对于那 $G - n_c$ 条答错样本（$r_j = 0$），每条的负优势绝对值为 $\left|0 - \frac{n_c}{G}\right| = \frac{n_c}{G}$；
  将正负两部分绝对值加总，得到关于 $n_c$ 对称开口向下的**精确倒抛物线公式**：

$$S_{\text{Dr.GRPO}}(n_c) = n_c \cdot \frac{G - n_c}{G} + (G - n_c) \cdot \frac{n_c}{G} = \frac{2 n_c (G - n_c)}{G}$$

- $n_c \in \{0, 1, \dots, G\}$：当前题目在 $G$ 次采样中答对的条数；
- $S(n_c)$：该题目在当步更新中激发的总优势权重绝对值（无量纲）。

![RFT与Dr.GRPO在组内不同答对条数下的总梯度信号强度对比曲线](assets/Lec13-推理强化学习RLVR与GRPO/rft_vs_drgrpo_group_signal_curve.png)

来源时间：[00:04:00–00:06:50](https://www.bilibili.com/video/BV1gsxm6QE3s?p=16&t=240) — 读图要点：取组大小 $G=8$ 时，绿线 `RFT` 的组信号强度 $S(n_c) = n_c$ 随答对条数一路飙升至最高点 `8`；黑线 `Dr. GRPO` 呈对称倒抛物线 $\frac{2n_c(8-n_c)}{8}$，在中等难度边界题（$n_c = 4$，半对半错）处精确达到峰值 `4.0` 并与 RFT 相交，而在早已完全掌握的极简题（$n_c = 8$）处自动优雅归零！

对照上图从左往右审视三个难度区间，RFT 败给策略梯度的底层原因一目了然：

1. **极难区间（$n_c = 0$，全军覆没）**：两条曲线均为 `0`，谁也学不动。
2. **能力边界甜点区（$n_c \in [2, 6]$，如答对一半的“最近发展区”中等题）**：Dr.GRPO 的倒抛物线恰好把最大的更新火力聚焦在 $n_c = G/2 = 4$ 附近！在这些“模型有时能做对、但经常踩进某个易错陷阱”的题目上，Dr.GRPO 不仅拉高 4 条正解，还用等量的负梯度精准打击那 4 条高频易错路径，帮模型迅速排雷稳固推理。
3. **已掌握的简单题区间（$n_c \to G = 8$，如训练中后期早已 100% 做对的小学口算题）**：**灾难性的分歧发生在这里！** 当一道题 8 次采样全对（$n_c = 8$）时，模型在这道题上已经没有任何准确率提升空间了，Dr.GRPO 的优势 $1 - \mu = 0$ **自动将更新火力降为零（自动停火保护）**；反观 RFT，在 $n_c = 8$ 处它的更新火力居然飙到了全场的最高峰 `8`！RFT 会把整批训练绝大部分梯度预算挥霍在早已滚瓜烂熟的简单题上，疯狂对这 8 条简单回答做重复 SFT，导致模型在简单模板上严重过拟合、输出分布熵急剧坍塌，反而扼杀了攻克真正难题所需的探索多样性！

---

### 4.4 MaxRL 与渐近难度重加权分析：从优化期望准确率到最大化对数边际似然

顺着上一节的发现再往前推一步：在 Dr.GRPO 中，虽然 $n_c = 8$ 的全对简单题自动归零了，但对于一道 $G=16$ 次采样只勉强做对 $1$ 次（答对率 $\eta(x) \approx 0.06$）的硬骨头难题，其倒抛物线信号强度 $\frac{2 \times 1 \times 15}{16} = 1.875$ 仍然明显低于中等题（$n_c = 8$ 时为 $8.0$）。当训练进入攻坚深水区——常规题基本都会做了，我们迫切希望模型集中火力攻克那些**低答对率（$\eta(x)$ 很小、但尚不为零）的高难奥数与硬核编程题**时，该如何改造优势归一化器？

这正是 CMU 与斯坦福等团队联合提出的最新变体 **MaxRL（Maximum Likelihood Reinforcement Learning）** 的核心动机（`BV1gsxm6QE3s` P17 `00:00:00–00:09:05`）。回到图 15 第五行，MaxRL 在 Dr.GRPO 的基础上只改了一个分母——**不除以标准差 $\text{std}_i$，而是除以该组的平均奖励（即经验答对率）$\mu_i + \varepsilon$**：

$$\hat{g}_{\text{MaxRL}} = \frac{1}{Z} \sum_{i=1}^{B} \sum_{j=1}^{G} \frac{r_{i,j} - \mu_i}{\mu_i + \varepsilon} \sum_{t=1}^{|y^{(i,j)}|} \nabla_\theta \log \pi_\theta\big(y_t^{(i,j)} \mid x^{(i)}, y_{<t}^{(i,j)}\big)$$

- $\mu_i = \frac{1}{G}\sum_{k=1}^G r_{i,k}$：第 $i$ 道题在组内的经验平均奖励（`0/1` 奖励下即经验答对率 $\frac{n_c}{G}$）；
- $\varepsilon > 0$：防止 $n_c = 0$（全错组 $\mu_i = 0$）除零的小常数（如 `1e-4`；注意当 $n_c = 0$ 时分子 $r_{i,j} - \mu_i = 0 - 0 = 0$，加 $\varepsilon$ 后整项严格为 $0$）。

为了从统一理论高度看清 **Dr.GRPO（不除）**、**常数长度版 GRPO（除以 $\text{std}_i$）** 与 **MaxRL（除以 $\mu_i$）** 三者究竟把原始优化目标 $J(\theta) = \mathbb{E}_{x \sim \rho}[\eta(x)]$ 改造成了什么，我们跟随 `BV1gsxm6QE3s` P17 的压轴推导题（Problem 17），令单题常数归一化 $Z = G$，并考察大样本组极限 **$G \to \infty$** 下各估计器收敛到的**隐式题目难度重加权梯度**形式：

$$\nabla_\theta J_w(\theta) = \mathbb{E}_{x \sim \rho}\Big[w\big(\eta(x)\big) \cdot \nabla_\theta \eta(x)\Big], \qquad \text{其中 } \eta(x) \triangleq \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[R(x, y)\big] \in (0, 1)$$

- $\eta(x)$：当前策略 $\pi_\theta$ 在题目 $x$ 上的真实答对率（越接近 $0$ 代表题目对当前模型越难，越接近 $1$ 代表越简单）；
- $w(\eta(x))$：算法在停止梯度（`stop_grad`）意义下隐式赋予题目 $x$ 的难度重加权系数！

当 $G \to \infty$ 时，渐近缩放因子 $\frac{G-1}{G} \to 1$；同时根据大数定律，组内样本均值依概率收敛于总体答对率 $\mu_i \xrightarrow{p} \eta(x)$，伯努利 `0/1` 奖励的组内样本标准差依概率收敛于总体伯努利标准差 $\text{std}_i \xrightarrow{p} \sqrt{\mathbb{E}[R^2] - (\mathbb{E}[R])^2} = \sqrt{\eta(x) - \eta(x)^2} = \sqrt{\eta(x)\big(1 - \eta(x)\big)}$。将三者的渐近分母直接提出内层期望，立得三种算法精确的隐式难度权重函数 $w(\eta)$：

1. **Dr.GRPO（无优势缩放）**：
   $$\lim_{G \to \infty} \mathbb{E}\big[\hat{g}_{\text{Dr.GRPO}}\big] = \mathbb{E}_{x \sim \rho}\big[1 \cdot \nabla_\theta \eta(x)\big] = \nabla_\theta \mathbb{E}_{x \sim \rho}\big[\eta(x)\big] \quad \Longrightarrow \quad w_{\text{Dr.GRPO}}(\eta) \equiv 1$$
   **真正优化的全局目标**：不偏不倚的题库平均一次答对率 $J(\theta) = \mathbb{E}_{x \sim \rho}[\eta(x)]$（即平均 `Pass@1`）。
2. **常数归一化版 GRPO（除以组标准差 $\text{std}_i$）**：
   $$\lim_{G \to \infty} \mathbb{E}\big[\hat{g}_{\text{GRPO-const}}\big] = \mathbb{E}_{x \sim \rho}\left[\frac{1}{\sqrt{\eta(x)\big(1 - \eta(x)\big)}} \nabla_\theta \eta(x)\right] \quad \Longrightarrow \quad w_{\text{GRPO}}(\eta) = \frac{1}{\sqrt{\eta(1 - \eta)}}$$
   **隐式重加权特征**：关于 $\eta = 0.5$ 对称的 **U 型浴盆发散曲线**——在中等题 $\eta = 0.5$ 处权重最低（$w = 2$），而在极难题 $\eta \to 0^+$ 与极简题 $\eta \to 1^-$ 两端同时急剧发散至 $+\infty$！
3. **MaxRL（除以组均值 $\mu_i$，忽略极小 $\varepsilon$）**：
   $$\lim_{G \to \infty} \mathbb{E}\big[\hat{g}_{\text{MaxRL}}\big] = \mathbb{E}_{x \sim \rho}\left[\frac{1}{\eta(x)} \nabla_\theta \eta(x)\right] = \nabla_\theta \mathbb{E}_{x \sim \rho}\Big[\log \eta(x)\Big] \quad \Longrightarrow \quad w_{\text{MaxRL}}(\eta) = \frac{1}{\eta}$$
   **惊人的数学闭合！** 请再次使用对数求导法则审视 $\frac{1}{\eta(x)}\nabla_\theta \eta(x) = \nabla_\theta \log \eta(x)$！由于 $\eta(x) = \sum_{y: R(x,y)=1} \pi_\theta(y \mid x) = \mathbb{P}_{\pi_\theta}(\text{答对} \mid x)$ 正是模型在题目 $x$ 上生成任意合法正确推理路径的**总边际概率（Marginal Likelihood of Correctness）**，MaxRL 居然在严格无偏地直接最大化**整个题库上正确解的期望边际对数似然 $\mathcal{J}_{\text{MaxRL}}(\theta) = \mathbb{E}_{x \sim \rho}[\log \eta(x)]$**（这也正是它得名 *Maximum Likelihood RL* 的由来）！

![Dr.GRPO、标准GRPO与MaxRL随题目答对率变化的隐式难度重加权曲线](assets/Lec13-推理强化学习RLVR与GRPO/maxrl_vs_grpo_difficulty_reweighting.png)

来源时间：[00:06:40–00:08:45](https://www.bilibili.com/video/BV1gsxm6QE3s?p=17&t=400) — 读图要点：横轴为当前策略在某道题上的真实答对率 $\eta \in (0, 1)$（越靠左题目越难，越靠右题目越简单），纵轴为隐式题目重加权系数 $w(\eta)$。黑线 `Dr. GRPO` 恒为水平直线 $w=1$；蓝线 `GRPO` 呈两端翘起的 U 型发散曲线；橙线 `MaxRL` 呈严格单调递减的双曲线 $1/\eta$，将简单题（$\eta \to 1$）权重平滑压至 $1$，而把攻坚火力集中投向左侧低答对率难题（$\eta < 0.3$）。

对比上图三条曲线，我们可以给出极其清晰的算法选型指南：
- **为什么标准 GRPO 的右侧翘尾（$\eta \to 1$ 发散）毫无道理？** 当一道题答对率高达 $\eta = 0.99$ 时，模型早已彻底掌握该题，标准 GRPO 却给它赋予高达 $w(0.99) \approx 10.05$（中等题的 5 倍！）的极端重权重去放大罕见失误波动。
- **MaxRL 的攻坚优势与抗噪边界**：MaxRL 完美消除了右侧简单题的翘尾浪费（$\eta \to 1$ 时 $w \to 1$，且因分子 $r - \mu \to 0$ 实际更新趋零），同时由于优化 $\log \eta(x)$ 会对任何 $\eta(x) \to 0$ 的短板难题产生强烈的对数屏障拉升力，它在提升高难竞赛题的多采样覆盖率（`pass@k`）与攻坚后期瓶颈时表现尤为亮眼。但讲者也特别警示了它的**有限样本方差代价**：当组大小 $G$ 有限（如 $G=8$）且题目极难（$\eta = 0.01$）时，一旦某组碰巧靠错误过程瞎蒙对 1 条（经验均值 $\mu = 1/8 = 0.125$），$\frac{1}{\mu}$ 会把这条唯一的伪阳性噪声样本放大 $8$ 倍独占整步梯度！因此 MaxRL 最适合在**基座或中前期 RL 已经夯实基础能力、验证器判分极其严密（极少伪阳性蒙对）的中后期难题攻坚阶段**启用。

---

### 4.5 工业界前沿裁剪与采样演进（延伸解析）：DAPO 与 GSPO

当工业界将上述 GRPO / Dr.GRPO 算法推向千卡集群、训练数万词元超长上下文及混合专家（MoE）旗舰模型（如 Qwen3-235B-A22B）时，Off-Policy 重要性采样与裁剪算子又浮现出了新的瓶颈。为使本教材完整覆盖当代开源 RLVR 技术栈的最前沿，此处补充解析两项已被广泛采纳的里程碑改进——字节跳动与清华联合提出的 **DAPO**（Yu et al., 2025）以及阿里通义千问团队提出的 **GSPO**（Zheng et al., 2025）。

#### 1. DAPO（Decoupled Clip and Dynamic sAmpling Policy Optimization）的两大核心手术

- **手术一：动态过采样过滤（Dynamic Sampling）——消灭全对与全错的零梯度空转**
  回顾 3.4 节战况 C：在训练中后期，一批 $B$ 道题中往往有超过一半的简单题 $G$ 次全对（$n_c = G \implies A_j = 0$），另有部分超纲题 $G$ 次全错（$n_c = 0 \implies A_j = 0$）。这些零优势组照样要占用宝贵的反向传播显存与有效批大小名额，导致真实有效批大小越训越小、梯度方差越来越大。DAPO 在采样侧持续异步过采样并**在线直接丢弃 $n_c = 0$ 与 $n_c = G$ 的退化组**，直到凑满整整 $B$ 个严格满足 **$0 < n_c < G$** 的高信息量有效问题组才触发一次梯度更新，令每一步训练的硬件有效算力密度达到 $100\%$！
- **手术二：解耦上下裁剪界（Clip-Higher）——拯救低概率反思词元、防止策略熵坍塌**
  在标准 PPO/GRPO 中，裁剪区间是对称的 $[1 - \epsilon, 1 + \epsilon]$（通常 $\epsilon = 0.2$，即 $[0.8, 1.2]$）。请算一笔简单的概率乘法账：
  - 对于一个原本就已经占统治地位的高频套路词元（旧概率 $\pi_{\text{old}} = 0.80$），上界 $1.2 \times \pi_{\text{old}}$ 允许它单轮暴涨 $+0.16$ 直达 **$0.96$**，迅速吸干整个词表的概率质量；
  - 而对于一个极其珍贵的低概率顿悟转折词元（如 `"Wait"`、`"Alternatively"` 或一条冷门辅助线构造，旧概率 $\pi_{\text{old}} = 0.01$），即使它带模型算出了唯一正解拿到了高额正优势 $\hat{A} > 0$，对称上界 $1.2 \times \pi_{\text{old}}$ 也把它的新概率死死封顶在 **$0.012$**（单轮仅允许微涨 $+0.002$）！
  几百步下来，高频词迅速垄断词表，低频探索词根本涨不起来，模型很快陷入**策略熵坍塌（Entropy Collapse）**——采样 16 条回答字字雷同！DAPO 的解法极其精妙：将下裁剪界与上裁剪界解耦为非对称参数 $(\epsilon_{\text{low}}, \epsilon_{\text{high}})$，保持负优势抑制下界 **$\epsilon_{\text{low}} = 0.20$** 不变以防把好词一棍子打死，同时将正优势激励上界放宽至 **$\epsilon_{\text{high}} = 0.28$**（即裁剪区间 $[0.80, 1.28]$），专门为低概率探索词元打开向上生长的“呼吸通道”，并结合词元级常数损失聚合（与 Dr.GRPO 异曲同工）在 AIME 2024 上实现了无熵坍塌的平稳爬升。

#### 2. GSPO（Group Sequence Policy Optimization）——修正词元级比率与序列级奖励的粒度错配

在大规模 **MoE（混合专家）** 推理模型的 Off-Policy 训练中，研究者发现了标准 GRPO 另一个致命隐患：标准 GRPO 的奖励 $R(x, y)$ 是给**整条序列 $y$** 打的，但重要性采样比率 $r_{i,t}(\theta) = \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\theta_{\text{old}}}(y_{i,t} \mid x, y_{i,<t})}$ 却是在**每一个单独词元 $t$** 上逐点计算并裁剪的！
从重要性采样的严格概率定义来看，$\mathbb{E}_{y \sim \pi_{\text{old}}}\left[\frac{\pi_\theta(y \mid x)}{\pi_{\text{old}}(y \mid x)} R(x, y)\right] = \mathbb{E}_{y \sim \pi_\theta}[R(x, y)]$ 要求乘在序列奖励前面的是**整条序列的联合概率比**，而非单个词元的条件概率比。在 MoE 模型（如 256 选 8 路由）中，微批次更新一步后，门控路由器在某几个词元上哪怕只切换了一个激活专家，该词元的单步概率比 $r_{i,t}(\theta)$ 就可能剧烈抖动触发频繁误裁剪，导致训练在大模型上突然崩溃。

如果直接用原始序列联合概率比 $\prod_{t=1}^{|y_i|} r_{i,t}(\theta)$，几千个词元连乘又会指数爆炸或归零。于是 **GSPO** 定义了**长度归一化的序列级几何平均重要性比率（Geometric Sequence Importance Ratio）** $s_i(\theta)$，并在**整条序列粒度**上统一执行裁剪：

$$s_i(\theta) = \left(\frac{\pi_\theta(y_i \mid x)}{\pi_{\theta_{\text{old}}}(y_i \mid x)}\right)^{\frac{1}{|y_i|}} = \exp\left(\frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \log \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\theta_{\text{old}}}(y_{i,t} \mid x, y_{i,<t})}\right)$$

- $s_i(\theta) > 0$：整条序列 $y_i$ 上所有词元概率比的几何平均值（即对数概率比算术平均的指数，量纲为 1，数值平稳落在 $1.0$ 附近，绝不随长度指数爆炸）；
- 对 $s_i(\theta)$ 求关于 $\theta$ 的梯度：$\nabla_\theta s_i(\theta) = s_i(\theta) \cdot \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \nabla_\theta \log \pi_\theta(y_{i,t} \mid x, y_{i,<t})$，恰好让整条序列内所有词元共享同一个平滑稳定的序列级裁剪开关 $\text{clip}(s_i(\theta), 1 - \epsilon_{\text{seq}}, 1 + \epsilon_{\text{seq}})$，一举消除了 MoE 路由抖动引发的词元级裁剪噪声！

---

### 自测

1. **五种变体梯度权重综合数值大比拼**：考虑一个微缩批次（$B = 1$ 道题，组大小 $G = 4$，预设最大生成长度 $L_{\max} = 500$，常数归一化系数取 $Z = B \cdot G \cdot L_{\max} = 2000$，数值稳定项 $\varepsilon \to 0$）。模型采样出 4 条回答，判分结果为 $\mathbf{r} = [1, 0, 0, 0]$，对应的词元长度分别为 $\mathbf{L} = [100, 100, \mathbf{500}, \mathbf{50}]$（注意第 3 条是长达 500 词元的废话错解，第 4 条是 50 词元的简短错解）。
   - 请计算在 **标准 GRPO** 与 **Dr.GRPO** 下，废话长错解（第 3 条）中的**单个词元**所受到的负向梯度系数，分别是简短错解（第 4 条）中**单个词元**负向梯度系数的多少倍？整条序列所有词元加总的负惩罚又是多少倍？
   - 若题库中另有第二道中等难度题 $x_{\text{med}}$，当前模型真实答对率 $\eta(x_{\text{med}}) = 0.50$，而第一道难题 $x_{\text{hard}}$ 的真实答对率 $\eta(x_{\text{hard}}) = 0.04$。在渐近极限 $G \to \infty$ 下，请分别计算 **Dr.GRPO**、**常数版 GRPO** 与 **MaxRL** 赋予难题与中等题的隐式难度权重之比 $\frac{w(0.04)}{w(0.50)}$。
2. **DAPO `Clip-Higher` 数值验证**：某低频关键反思词元 `"Alternatively"` 在采样时的旧概率为 $\pi_{\text{old}} = 0.02$，所在轨迹获得了正优势 $\hat{A} = +1.5$。在同一个经验池的多步微批次更新中，对比标准对称裁剪（$\epsilon = 0.20$）与 DAPO `Clip-Higher`（$\epsilon_{\text{low}} = 0.20, \epsilon_{\text{high}} = 0.28$）：该词元在不被熔断梯度的前提下，单轮采样最多能将自身生成概率净提升多少个百分点？相对增幅提升了多少？

### 参考解答

1. **长度偏置与渐近难度权重精确核算**：
   - **长错解（$L_3 = 500$）vs 短错解（$L_4 = 50$）的词元级与序列级惩罚比**：
     由于两条回答同属一组且均答错（$r_3 = r_4 = 0$），它们的组优势完全相等（无论是否除以 $\text{std}_i$，比值中优势项均约去）。
     - 在 **标准 GRPO** 下：第 $j$ 条回答单个词元的权重正比于 $\frac{1}{B G L_j}$。因此 500 词元废话错解的**单 Token 负惩罚**与 50 词元短错解之比为 $\frac{1/500}{1/50} = \mathbf{\frac{1}{10} = 0.1\text{ 倍}}$（严重稀释 10 倍！）；而**整条序列总负惩罚**之比为 $\frac{500 \times (1/500)}{50 \times (1/50)} = \mathbf{1 : 1}$（多说 450 个错误废话词元居然零额外惩罚！）。
     - 在 **Dr.GRPO** 下：所有词元统一乘固定常数 $\frac{1}{Z} = \frac{1}{2000}$。因此两者的**单 Token 负惩罚**之比为 **$\mathbf{1 : 1}$**（绝对公平）；而 500 词元废话错解的**整条序列总负惩罚**是 50 词元短错解的 $\frac{500 / 2000}{50 / 2000} = \mathbf{10\text{ 倍}}$，强力抑制“越错越废话”！
   - **难题（$\eta = 0.04$）与中等题（$\eta = 0.50$）的渐近难度权重比 $\frac{w(0.04)}{w(0.50)}$**：
     - **Dr.GRPO**：$w(\eta) \equiv 1 \implies \frac{1}{1} = \mathbf{1.00 : 1}$；
     - **常数版 GRPO**：$w(0.04) = \frac{1}{\sqrt{0.04 \times 0.96}} = \frac{1}{\sqrt{0.0384}} \approx 5.1031$，$w(0.50) = \frac{1}{\sqrt{0.25}} = 2.0000 \implies$ 权重比为 $\frac{5.1031}{2.0} \approx \mathbf{2.55 : 1}$（但别忘了它在简单题 $\eta = 0.96$ 处也会给出完全相同的 $2.55$ 倍无意义放大！）；
     - **MaxRL**：$w(0.04) = \frac{1}{0.04} = 25.0$，$w(0.50) = \frac{1}{0.50} = 2.0 \implies$ 权重比高达 $\frac{25.0}{2.0} = \mathbf{12.50 : 1}$（同时在简单题 $\eta = 0.96$ 处权重仅为 $1.04$，单向聚焦硬核难题！）。

2. **DAPO `Clip-Higher` 概率增长上限计算**：
   - **标准对称裁剪（$\epsilon = 0.20$）**：正优势下比率上限为 $r_{\max} = 1 + 0.20 = 1.20$，故新概率达到 $\pi_\theta^{\max} = 1.20 \times 0.02 = 0.024$ 时梯度熔断，单轮最大净概率增幅为 $0.024 - 0.020 = \mathbf{+0.40}$ 个百分点（`$+0.0040$`）。
   - **DAPO `Clip-Higher`（$\epsilon_{\text{high}} = 0.28$）**：正优势下比率上限放宽至 $r_{\max}' = 1 + 0.28 = 1.28$，新概率上限达 $\pi_\theta^{\max\prime} = 1.28 \times 0.02 = 0.0256$，单轮最大净概率增幅为 $0.0256 - 0.020 = \mathbf{+0.56}$ 个百分点（`$+0.0056$`）。
   - **相对增幅对比**：$\frac{0.0056 - 0.0040}{0.0040} = \mathbf{+40\%}$！每轮多出的这 $40\%$ 复合增长空间，在数百轮迭代指数累积下足以让稀缺的正确反思词元浮出水面，避免策略过早坍缩成死板的贪心复读机。

### 本章小结

- **偏差诊断总纲**：标准 GRPO 的 $\frac{1}{|o_i|}$ 序列归一化将优化目标扭曲为偏向短正解、纵容长错解的有偏代理，而 $\frac{1}{\text{std}_i}$ 则对过易与过难两端施加对称 U 型放大；**Dr.GRPO** 通过去除 $\text{std}_i$ 并改用固定常数 $Z$ 归一化恢复了严格无偏梯度与高词元效率。
- **算法生态位分工**：**RFT（拒绝采样）** 缺少负梯度且在已掌握简单题（$n_c \to G$）上浪费最大算力，仅适合极不稳定早期的保守冷启动；**Dr.GRPO** 自然将最大火力聚焦于 $n_c = G/2$ 的中等能力边界题，稳健高效；**MaxRL** 以 $1/\eta$ 单调重加权直接优化正确轨迹边际对数似然 $\log \eta(x)$，适合高质量验证器下的后期难题攻坚；而 **DAPO**（动态过滤零梯度组 + `Clip-Higher`）与 **GSPO**（序列级几何平均比率裁剪）则补齐了大规模 Off-Policy 与 MoE 训练的最后一块稳定性拼图。

---

## 五、工业级 RL 训练系统架构与前沿推理大模型全流程复盘（DeepSeek-R1 / Kimi k1.5 / Qwen3）

### 5.1 为什么 RL 训练系统比预训练难一个数量级？长尾木桶效应与训推异构解耦架构

掌握了 GRPO 与 Dr.GRPO 的数学公式后，很多初学者会误以为：“既然没有了价值网络，强化学习不就是包一层 `for` 循环调 `model.generate()` 再调 `loss.backward()` 吗？”

Tatsunori Hashimoto 在斯坦福原片第 51 分钟（`00:51:20–00:54:25`）一盆冷水浇醒了这种天真想象：**“大规模语言模型预训练已经很难了，高并发大模型推理部署也很难；而推理强化学习基础设施（RL Infrastructure）要求你同时把这两件最难的事耦合在同一个毫秒级闭环里！”** 让我们拆解工业级 RLVR 系统面临的三大底层硬件与调度噩梦：

1. **计算特征彻底割裂的异构负载（Memory-Bound Rollout vs Compute-Bound Training）**：
   - **采样生成阶段（Rollout）**：逐词元自回归解码受限于 GPU 片外显存带宽（Memory-Bandwidth Bound），需要维护高达数十 GB 的动态分页 KV Cache，最优并行策略是小规模**张量并行（TP）+ 专家并行（EP）** 与 FP8 低精度推理引擎（如 **vLLM / SGLang**）；
   - **策略更新阶段（Policy Training）**：整条已知序列一次性并发前向与反向传播属于高算术强度的稠密矩阵乘法（Compute-Bound），无需 KV Cache 却需要保存庞大的激活检查点与 FP32 主权重优化器状态，最优并行策略是 **Megatron-LM / DeepSpeed ZeRO / FSDP**（TP + 流水线并行 PP + 上下文并行 CP + 数据并行 DP）。
   没有任何单一框架能同时在两种截然相反的负载上跑出高硬件利用率！
2. **“黎曼猜想拖尾者”长尾木桶效应（The Straggler Bottleneck）**：
   Tatsunori 在课堂上（`00:51:47–00:52:40`）举了一个极其生动的例子：假设一批 128 个并发采样请求中，127 道常规数学题在 `1,000` 个词元（耗时 5 秒）内全部顺利吐出 `</answer>` 结束；偏偏第 128 道题难如“黎曼猜想”，模型陷入苦思冥想一路狂吐 `32,768` 个词元（耗时 160 秒）！在同步阻塞（Synchronous Barrier）的 On-Policy 循环中，其余 127 个槽位与整座训练集群都必须干等这最后 1 条长尾序列跑完才能进入反向传播，整机 GPU 算力利用率（MFU）瞬间跌破 $10\%$！
3. **权重在线热同步（Online Weight Synchronization）与异步离策略失稳的死结**：
   为了消灭长尾空等，工程师自然会变得“贪婪”（`00:53:05–00:53:35`）：把机器彻底拆成独立的**推理集群（Rollout Workers，绿色框）**与**训练集群（Training Workers，蓝色框）**流水线异步重叠运行——推理集群源源不断往经验池塞数据，训练集群不停更新参数。但这样一来，推理集群吐出的轨迹可能滞后于当前最新参数 $\theta_k$ 好几步（Stale Rollouts，高离策略偏移），刚刚在纯在线下极其优雅稳定的策略梯度立刻出现剧烈重要性比率震荡甚至崩溃！

那么顶级工业实验室是如何破解这一死结的？让我们剖析斯坦福课堂专门展示的 **Kimi k1.5 混合部署强化学习框架（Hybrid Deployment Framework）**（开源社区最主流的强化学习框架 **veRL / HybridEngine** 与 **OpenRLHF** 亦采用同类思想）：

![Kimi混合部署强化学习基础设施架构：Megatron训练与vLLM推理权重同步](assets/Lec13-推理强化学习RLVR与GRPO/kimi_hybrid_rl_deployment_infra.png)

来源时间：[00:53:35–00:54:20](https://www.bilibili.com/video/BV1msTD6CE6j?p=16&t=3215) — 读图要点：每个计算节点（Pod）内通过统一垫片进程 `Checkpoint Engine` 同时托管 `Megatron Sidecar`（训练容器）与 `vLLM Sidecar`（推理容器）。训练结束时 Megatron 将显存卸载（Offload）并把重分片后的最新权重经共享内存及高速 **RDMA 网络（Mooncake 传输引擎 / NCCL 广播）** 秒级直传给用空壳权重启动的 vLLM 实例；采样完毕后 vLLM 释放显存，Megatron 重新加载（Onload）开启下一轮更新，全程零磁盘落盘 I/O！

仔细阅读上图与下方三段英文机制说明，现代工业级 RLVR 基础设施的核心武器库清晰浮现：

- **同卡分时复用（Co-located Hybrid Engine）与异构解耦（Disaggregated Architecture）的双模演进**：
  - 在 Kimi k1.5 与 `veRL` 的**同机混合部署模式**下，Megatron 训练进程与 vLLM 推理进程驻留在同一批物理 GPU 节点的不同容器边车（Sidecar）中分时切换：训练步完成后，Megatron 将优化器状态与梯度卸载至主机 CPU DRAM（Offload），同时由 `Checkpoint Engine` 在内存中直接将 Megatron 的 3D 并行分片权重重排为 HuggingFace / vLLM 张量并行格式，通过节点内共享内存与跨节点 **Mooncake RDMA / NCCL 点对点广播**在数秒内刷新至 vLLM（绝对不走慢如蜗牛的分布式磁盘读写！）；
  - 针对长尾拖尾序列，Kimi 与后续异步系统进一步引入**部分采样截断与跨轮续写（Partial Rollouts）**：当本轮绝大多数轨迹已完成、仅剩少数超长 CoT 仍在生成时，系统先暂停长尾请求并将其已生成前缀与状态暂存至缓冲区，待下一轮 vLLM 更新完最新权重后接着前缀继续往后生成（仅承担极微小的单步策略切换误差，却把集群吞吐量翻了数倍！）。

---

### 5.2 DeepSeek-R1 四阶段完整配方复盘：从 R1-Zero 纯 RL 涌现到全场景对齐与强弱蒸馏

有了扎实的算法与系统底座，我们现在进入斯坦福原片下半场的重头戏（`00:26:30–00:38:20`）——逐层解剖震动全球 AI 产业的开源里程碑 **DeepSeek-R1（DeepSeek-AI, 2025）**。正如 Tatsunori 在课堂上所言，DeepSeek-R1 之所以成为一场“社会级技术现象”，不仅在于它首次以开源权重追平了闭源霸主 OpenAI `o1-0912`，更在于它公开了一套**干净到极致、任何学术实验室都能复现的 RLVR 完整演进配方，甚至坦诚公布了所有失败的探索弯路**。

#### 1. 纯净实验对照组 `DeepSeek-R1-Zero` 与对“Aha Moment”的冷静祛魅

在构建最终生产版 R1 之前，DeepSeek 团队先做了一个极具科学洁癖的控制变量实验——**`DeepSeek-R1-Zero`**：完全跳过任何有监督微调（零 SFT 数据！），直接拿 671B 总参数（37B 激活参数）的预训练/中期训练基座 **`DeepSeek-V3-Base`**，套上第 1.3 节展示的 `<think>...</think> <answer>...</answer>` 提示模板，只给**规则准确率奖励 + 格式标签奖励**，直接用 **GRPO** 硬跑上万步强化学习！

结果令人震撼：在没有任何人类思维链示范的情况下，`DeepSeek-R1-Zero` 在美国数学邀请赛 **AIME 2024** 上的单次准确率（`pass@1`）从基座最初的 **$15.6\%$** 一路狂飙至 **$71.0\%$**（64 次采样多数投票 `cons@64` 更是高达 **$86.7\%$**，直接超越 `o1-0912` 的 $83.3\%$）！在训练中期，模型的平均输出长度持续增长，并在面对复杂根式方程时自发吐出了著名的**“顿悟时刻（Aha Moment）”**句式：`"Wait, wait. Wait. That's an aha moment I can flag here. Let's reevaluate this step-by-step..."`（自主停下错误推导并重新核验）。

然而，作为严谨的学者，Tatsunori Hashimoto 在原片 `00:30:20–00:31:35` 专门展示了一页题为 *"But maybe a bit overstated"* 的批判性分析幻灯片，帮读者剥离社交媒体渲染的神话，看清背后的真实科学机理：

![Dr.GRPO无偏目标对比及基座模型早已具备Aha顿悟现象的实证](assets/Lec13-推理强化学习RLVR与GRPO/dr_grpo_objective_and_base_aha.png)

来源时间：[00:30:40–00:31:25](https://www.bilibili.com/video/BV1msTD6CE6j?p=16&t=1840) — 读图要点：上半部分对比了标准 GRPO（红字标出有偏的 $\frac{1}{|o_i|}$ 与 $\text{std}$ 分母）与无偏 `Dr. GRPO`，右图 Token Efficiency 显示去除偏差后无需飙到 1000+ 词元即可达成更高奖励；下半部分引用 Liu et al. (2025) 对未经任何 RL 训练的原始基座 `DeepSeek-V3-Base` 求解三角级数题的采样实录，红字赫然可见基座模型早已原生输出 `"Aha! I can use this..."` 顿悟反思语态！

这张幻灯片教会我们两件至关重要的事实：
1. **思维链无休止变长并非全部源自智能进化**：其中相当一部分虚胖增长，恰恰是第 4.2 节证明的标准 GRPO $\frac{1}{|o_i|}$ 长度归一化偏置所催生的错误轨迹膨胀副产物；
2. **“顿悟反思（Aha Moment）”并非由强化学习凭空无中生有**：在海量数学论坛、竞赛题解与代码调试语料上预训练过的 `DeepSeek-V3-Base` 参数空间中，**早已学会了 `"Wait..."`、`"Aha! I can use this..."` 这类自我纠错与策略切换的语言行为基元**；强化学习真正扮演的决定性角色，是通过数百万次真值反馈筛选，发现“在遇到代数死胡同时触发反思基元能显著提高拿 `R=1` 的概率”，从而将这种原本在基座中低频零散出现的有益习惯**强化固化为了高概率的默认解题本能**！

#### 2. 从 `R1-Zero` 到生产旗舰 `DeepSeek-R1` 的四阶段完整工程流水线

既然 `R1-Zero` 已经如此强大，为什么不能直接把它上线给用户用？因为纯 RL 跑出来的 `R1-Zero` 有两大严重影响用户体验的顽疾：① **可读性极差**（草稿排版混乱、摘要区往往只甩出一个冷冰冰的最终数字）；② **中英文等多语种混杂（Language Mixing）**——由于 `DeepSeek-V3-Base` 在中英双语语料上训练，当用户用中文提问时，模型经常发现切到英文数学术语推理更容易拿分，于是 `<think>` 块里一段中文夹一段英文，令人类读者极度不适。

为此，DeepSeek 团队设计了一套环环相扣、将 SFT、RLVR 与通用 RLHF 完美熔于一炉的**四阶段生产流水线**：

![DeepSeek-R1从冷启动SFT到推理RL与全场景RLHF的四阶段演进流水线](assets/Lec13-推理强化学习RLVR与GRPO/deepseek_r1_pipeline_overview.png)

来源时间：[00:32:00–00:33:05](https://www.bilibili.com/video/BV1msTD6CE6j?p=16&t=1920) — 读图要点：幻灯片浓缩了 R1 相较于 R1-Zero 的三大核心差异（冷启动 SFT 初始化、思维链语言一致性奖励、第二轮全场景不可验证奖励融合）以及底部四步主干管线：`DeepSeek-V3-Base` $\to$ `Reasoning SFT` $\to$ `RL (GRPO)` $\to$ `SFT / RLHF`。

结合 DeepSeek-R1 技术报告与 `diy-llm` 第 14 章 4.1 节的精确数据细节，我们将这四个阶段的具体配方与演化检查点（`Dev1` $\to$ `Dev2` $\to$ `Dev3` $\to$ `R1`）完整还原如下：

- **阶段一：冷启动长思维链微调（Cold-Start Long-CoT SFT $\to$ `DeepSeek-R1-Dev1`）**
  回到 `DeepSeek-V3-Base` 基座，收集**数千条（Thousands of）** 精雕细琢的高质量可读长思维链样本做轻量 SFT 预热。这几千条种子数据从哪来？团队用 `R1-Zero` 在较高温度（$T=1.0$）下采样大量轨迹，用 `SymPy` 过滤出答案正确且无死循环重复的样本，再调用 `DeepSeek-V3`（配合少量人工润色）将其翻译统一为与问题一致的单一语种，并在 `</think>` 之后补上一段结构清晰、面向人类读者的解题摘要。仅靠这几千条种子冷启动 SFT，就彻底消除了 RL 初期剧烈动荡的格式摸索期！
- **阶段二：面向推理的大规模强化学习（Reasoning-oriented RL $\to$ `DeepSeek-R1-Dev2`）**
  在 `Dev1` 上启动大规模 GRPO 训练，覆盖数学、编程、科学推理与逻辑谜题。奖励函数在“规则准确率 + 格式奖励”之上，专门新增了一项**语言一致性奖励（Language Consistency Reward）**——统计 `<think>` 思维链中目标语种词元所占的比例作为加分项。报告坦诚指出：加入语言一致性约束会让纯数学跑分**轻微下降一丁点**（因为强行禁止了模型切换到它最顺手的英文数学推理空间），但换来了干净纯粹、完全可读的单语种推理链，是一笔完全值得的工程交易。
- **阶段三：大规模拒绝采样与通用数据混合微调（800k SFT $\to$ `DeepSeek-R1-Dev3`）**
  当阶段二推理 RL 收敛得到强大的推理专家 `Dev2` 后，为了把通用写作、角色扮演、事实问答等“非推理能力”无缝装回模型，团队**没有**直接在 `Dev2` 上硬接通用 RLHF，而是把 `Dev2` 当作“高质量合成推理数据工厂”，重新回到干净的 **`DeepSeek-V3-Base`** 基座上用 **80 万条（800k）** 混合监督数据训练了 2 个 Epoch：
  - **60 万条推理数据（600k Reasoning）**：从 `Dev2` 检查点执行拒绝采样（Rejection Sampling）收集；除了纯规则可判题外，针对数学证明等难写正则的题目还引入 `DeepSeek-V3` 作为生成式核验器比对标准答案，并严苛过滤掉混杂语种、冗长段落与混乱代码块；
  - **20 万条非推理通用数据（200k Non-Reasoning）**：复用 `DeepSeek-V3` 的 SFT 管线（写作、翻译、事实 QA、前端与软件工程任务）；对稍复杂的通用问题先引导 V3 生成简短潜思维链，而对 `"你好"` 这类简单寒暄则完全不带 `<think>` 直接作答。
- **阶段四：全场景混合强化学习对齐（All-Scenario RL $\to$ `DeepSeek-R1`）**
  在 `Dev3` 上执行最后一轮混合 GRPO：遇到数学、代码、逻辑等可验证提示词，继续走**基于规则的客观验证器奖励**以守住硬核推理上限；遇到开放域通用提示词，则接入 `DeepSeek-V3` 同款**有用性（Helpfulness，仅评估最终摘要回答以免干扰内部思考自由）与安全性（Safety，评估思考过程+最终回答全序列）神经奖励模型**。最终诞生的 `DeepSeek-R1` 既在 AIME 2024（`79.8%`）、MATH-500（`97.3%`）、Codeforces（`2029` Elo，超越 $96.3\%$ 人类选手）上比肩甚至超越 `o1-1217`，又具备一流的人类对话体验！

#### 3. 强到弱推理蒸馏（Distillation）与两项宝贵的失败探索（PRM & MCTS）

DeepSeek-R1 留给开源界另一份颠覆认知的礼物是**强到弱长思维链蒸馏（Strong-to-Weak Distillation）**：把阶段三生成的 **80 万条** R1 高质量长思维链轨迹，直接拿去对完全没跑过 RL 的中小尺寸稠密基座（`Qwen2.5-1.5B / 7B / 14B / 32B` 与 `Llama-3.1-8B / 3.3-70B`）做纯粹的 **SFT 监督微调**，会发生什么？

![利用DeepSeek-R1八十万条推理轨迹蒸馏Qwen2.5与Llama系列的性能表现](assets/Lec13-推理强化学习RLVR与GRPO/deepseek_r1_distillation_benchmarks.png)

来源时间：[00:36:03–00:36:45](https://www.bilibili.com/video/BV1msTD6CE6j?p=16&t=2163) — 读图要点：仅通过 800k 长思维链 SFT 蒸馏（零小模型 RL），`DeepSeek-R1-Distill-Qwen-7B` 在 AIME 2024 上便斩获 `55.5%`（超越 GPT-4o 与 Claude-3.5-Sonnet 数倍），而 `DeepSeek-R1-Distill-Qwen-32B` 更是达到惊人的 `72.6%`（MATH-500 达 `94.3%`），全面击败 `o1-mini`（`63.6%`）及直接在 Qwen2.5-32B-Base 上从零跑上万步大规模 RL 的对照模型！

这一发现（连同同期斯坦福李飞飞团队 `s1` 仅用 **1,000 条** 精选长 CoT 微调 Qwen2.5-32B、上海交大刘鹏飞团队 `LIMO` 仅用 **800 条** 高质量长 CoT 微调取得极高数学推理分的成果）揭示了一条极其重要的产业分工定律：**让参数容量受限的小模型（如 1.5B–7B）自己从零靠稀疏奖励随机碰撞摸索复杂奥数解法，计算代价极高且上限受限；真正需要大规模强化学习冲锋陷阵的是百亿/千亿级旗舰前沿大模型——只有旗舰模型靠 RLVR 才能在人类从未写下详尽草稿的前沿难题上自我生成高质量长思维链；而一旦旗舰模型探索出了这些宝贵的推理轨迹，通过简单的 SFT 蒸馏就能以极低成本把长程推理范式迁移给中小尺寸部署模型！**

此外，Tatsunori 高度盛赞了 DeepSeek 报告专门辟出章节复盘**两项大规模失败尝试**的学术胸怀（`00:36:55–00:38:15`）：
- **为什么放弃了过程奖励模型（PRM）？** ① 自然语言推理中极难切分并界定什么叫“标准中间步”；② 无论是自动标注还是人工标注中间步都无法规模化扩展；③ 一旦引入神经网络 PRM 打分，策略立刻故态复萌陷入严重的 **Reward Hacking**，且重训 PRM 令管线极度臃肿。
- **为什么放弃了蒙特卡洛树搜索（MCTS）？** AlphaGo 的围棋棋盘合法落子不过几百种，而大语言模型每一步是十万词表、一个句子就有指数级无穷分支；强行限制节点扩展宽度极易卡死在局部最优，而指导 MCTS 剪枝所必需的细粒度词元级价值网络 $V_\phi$ 本身又极难训练准确，导致自我博弈迭代搜索始终无法规模化收敛。

---

### 5.3 Kimi k1.5 与 Qwen3 的互补演进：难度课程筛选、显式长度压缩与思考模式融合

为了避免把单一技术报告的偶然选择当成唯一真理，Tatsunori 在原片第 40 至 61 分钟（`00:40:00–01:01:15`）深入横向对比了与 R1 同期发布的 **Kimi k1.5（Moonshot AI, 2025）** 与随后的开源标杆 **Qwen3（Qwen Team, 2025）**。通过三家顶级报告的交叉印证，哪些是不可或缺的共性基石、哪些是可灵活替换的设计空间变得一清二楚。

#### 1. Kimi k1.5 的三大独创贡献：防瞎猜题库清洗、DPO 启发式平方损失与显式长度压缩

- **贡献一：铁腕防骗分的题库清洗与在线课程采样（Prompt Curation & Curriculum）**
  强化学习最怕两件事：一是题目太难全得 `0` 分学不动，二是题目太容易瞎蒙从而学歪。Kimi 团队制定了两条黄金清洗铁律：① **彻底剔除一切多项选择题、判断题与纯证明题**（四选一选择题哪怕完全胡扯也有 $25\%$ 概率拿满分 $R=1$，极易污染梯度）；② **无思维链 Best-of-8 盲猜过滤器（CoT-less Guessing Filter）**——把候选题目直接塞给模型并**禁止它写任何推理过程、强迫它直接裸猜最终答案 8 次**；只要模型不经思考能在 8 次以内蒙中哪怕 1 次，就说明该题表面线索太重或太简单、极易被黑客利用，立刻从 RL 题库中永久剔除！在训练过程中，系统还实时追踪每道题的历史成功率 $\text{success\_rate}$，按 $(1 - \text{success\_rate})$ 动态赋权抽样，已彻底掌握的熟题直接移出采样池。
- **贡献二：殊途同归的算法美学——从 KL 正则最优解反推带均值基线的策略梯度**
  Kimi k1.5 **完全没有走 PPO/GRPO 的裁剪推导路线**！他们从经典的带 KL 正则强化学习目标 $\max_\theta \mathbb{E}_{(y,z)\sim\pi_\theta}[r(x, y, y^*)] - \tau \text{KL}(\pi_\theta \,\|\, \pi_{\theta_i})$ 出发（其中 $\pi_{\theta_i}$ 为上一轮迭代策略，$z$ 为思维链，$y$ 为答案，$\tau > 0$ 为正则温度），模仿 DPO 利用解析最优策略满足的恒等式 $r(x, y, y^*) - \tau \log Z(x) = \tau \log \frac{\pi^*(y, z \mid x)}{\pi_{\theta_i}(y, z \mid x)}$，直接构造了一个令当前策略对数比去拟合左端奖励的**均方误差代理损失（Squared-Error Surrogate Loss）**：

$$L_{\text{Kimi}}(\theta) = \mathbb{E}_{(x, y^*) \sim \mathcal{D}} \left[ \mathbb{E}_{(y, z) \sim \pi_{\theta_i}} \left[ \left( r(x, y, y^*) - \tau \log Z(x) - \tau \log \frac{\pi_\theta(y, z \mid x)}{\pi_{\theta_i}(y, z \mid x)} \right)^2 \right] \right]$$

- $\tau > 0$：控制策略单轮更新步长的 KL 正则系数；
- $\log Z(x) = \log \mathbb{E}_{(y,z)\sim\pi_{\theta_i}}[\exp(r / \tau)]$：配分函数对数，实践中在 $k$ 条同组采样轨迹上用经验均值奖励 $\bar{r} = \frac{1}{k}\sum_{j=1}^k r(x, y_j, y^*)$ 近似替代 $\tau \log Z(x)$。

对上述平方损失关于参数 $\theta$ 求负梯度，并用同组 $k$ 条采样轨迹近似期望，竟然奇迹般地导出了一项**完全不含 $\frac{1}{|y|}$ 长度偏置、自带组均值基线 $\bar{r}$ 与对数概率比平方正则的策略梯度更新式**：

$$\hat{g}_{\text{Kimi}} = \frac{1}{k} \sum_{j=1}^{k} \left( \big(r(x, y_j, y^*) - \bar{r}\big) \nabla_\theta \log \pi_\theta(y_j, z_j \mid x) - \frac{\tau}{2} \nabla_\theta \left( \log \frac{\pi_\theta(y_j, z_j \mid x)}{\pi_{\theta_i}(y_j, z_j \mid x)} \right)^2 \right)$$

正如 Tatsunori 在课堂上拍案叫绝的那样（`00:45:40–00:46:30`）：**“两条截然不同的理论路径——DeepSeek 从砍掉 PPO 价值网络走过来，Kimi 从 DPO 闭式最优解走过来——最终在山顶会师，共同重新发明了‘组均值基线策略梯度 + 相对策略漂移正则’！”** 这强有力地证明了真正起核心驱动作用的是**在线组内相对比较基线**本身，而非 PPO 繁琐的局部细节。

- **贡献三：精妙绝伦的非对称长度压缩奖励（Length Penalty）——为什么不能强迫错题变极短？**
  Kimi 团队清醒地认识到：无节制的超长思维链是线上 API 服务的吞金巨兽（Tatsunori 笑言：如果用户付 \$200 订阅包月计划，每次提问模型都要在后台烧一小时算力思考，公司立刻就会破产！）。由于 $\hat{g}_{\text{Kimi}}$ 本身没有除以 $|y|$ 的长度偏置，为了进一步主动压缩冗余废话、提高词元效率，Kimi 在训练中后期引入了组内相对长度奖励 $\text{len\_reward}(i)$：设同一问题组内最短采样长度为 $\text{min\_len}$、最长采样长度为 $\text{max\_len}$，先计算归一化长度分数 $\lambda_i \in [-0.5, +0.5]$：

$$\lambda_i = 0.5 - \frac{\text{len}(i) - \text{min\_len}}{\text{max\_len} - \text{min\_len}}, \qquad \text{len\_reward}(i) = \begin{cases} \lambda_i, & \text{若答对 } r(x, y_i, y^*) = 1 \\ \min(0, \lambda_i), & \text{若答错 } r(x, y_i, y^*) = 0 \end{cases}$$

- $\lambda_i$：组内最短回答得 $+0.5$，正中间长度得 $0$，最长回答得 $-0.5$；
- **非对称截断 $\min(0, \lambda_i)$ 的神来之笔**（原片 `00:48:15–00:49:10` 重点剖析）：为什么答对时直接加 $\lambda_i$（越短分越高），而**答错时却加了一个 $\min(0, \lambda_i)$，绝不给比中位数更短的错误回答发正分**？
  设想模型目前在“立体几何”这个弱项领域水平很差，采样 8 次全错或错 7 次。如果我们鲁莽地给“超短错误回答”发 $+0.5$ 的正向长度奖励（或者对所有长度的错题无差别重罚长度），模型在几何题上就会迅速学会**“一个字都不想、直接输出 0 词元空思考拿 $+0.5$ 长度分止损”**！一旦几何题的思维链萎缩到 0 词元，模型就彻底丧失了通过多步推演偶然撞出正确几何证明的可能性，永远死锁在 0% 准确率再也无法恢复！而 $\min(0, \lambda_i)$ 只惩罚比组内中位长度更啰嗦的后半截错解（$\lambda_i < 0$），只要错解长度控制在组内中位数以内就不再额外追罚（一律得 `0`），既斩断了错误废话的无限疯长，又为弱势学科保留了充足的思考探索空间！

#### 2. Qwen3 的极低样本效率奇迹与“思考模式融合（Thinking Mode Fusion）”

到了 **Qwen3** 技术报告（原片 `00:55:45–01:01:15`），开源推理训练配方已经高度成熟凝练。Qwen3 吸收了 DeepSeek-R1 与 Kimi k1.5 的全部精华，并在以下两方面做出了标杆级示范：

![Qwen3旗舰模型四阶段后训练与轻量级模型强弱蒸馏整体管线](assets/Lec13-推理强化学习RLVR与GRPO/qwen3_pipeline_and_thinking_fusion.png)

来源时间：[00:56:15–00:56:55](https://www.bilibili.com/video/BV1msTD6CE6j?p=16&t=3375) — 读图要点：上半部分为旗舰模型（`Qwen3-235B-A22B` MoE 与 `Qwen3-32B` Dense）的四阶段管线：`Stage 1 Long-CoT Cold Start` $\to$ `Stage 2 Reasoning RL` $\to$ `Stage 3 Thinking Mode Fusion` $\to$ `Stage 4 General RL`；下半部分将训好的旗舰模型通过 `Strong-to-Weak Distillation`（离线蒸馏 + 在线策略蒸馏）一键批量赋能 `30B-A3B` 及 `14B / 8B / 4B / 1.7B / 0.6B` 全尺寸轻量级家族。

1. **仅用 3,995 道精选难题跑通顶级 RLVR**：经过严苛的数据去污染、剔除无需 CoT 即可答对的简单题、Best-of-$N$ 难度分层以及人工剔除“靠瞎猜蒙对”的低质样本后，Qwen3 在 Stage 2 **仅仅使用了 3,995 条高含金量提示词**运行大规模 GRPO，便将数学与代码推理能力从冷启动后的高位再次暴力拉升（如 Qwen3-32B 的 AIME'24 从 Stage 1 后的 $71.2\%$ 跃升至 $81.4\%$）！这充分证明：**在 RLVR 中，几千道精准卡在模型能力边界上的高信噪比难题，远胜过数百万道未经筛选的平庸题海。**
2. **思考模式融合（Thinking Mode Fusion）与连续思考预算控制（Thinking Budget Scaling）**：
   在 Qwen3 之前，各大厂商通常把即时聊天模型（如 `GPT-4o`、`DeepSeek-V3`）与慢思考模型（如 `o1`、`DeepSeek-R1`）拆成两座完全独立的权重服务。Qwen3 在 Stage 3 创造性地将两者融合进了同一座模型：通过在 SFT 中混合带 `/think` 标签的长思维链样本（输出 `<think> 详细推演... </think> 最终回答`）与带 `/no_think` 标签的即时响应样本（输出保留空标签对 `<think>\n\n</think> 最终回答` 以维持内部格式统一），用户仅凭提示词开关即可自由切换快慢思考！
   更妙的是，这一融合顺带解锁了一项并未显式训练却自然涌现的工程绝技——**通过特殊引导串实现任意词元预算下的平滑早停（Budget Forcing / Early Stopping）**：当用户设定的思考预算（如 `4K` 词元）耗尽而模型尚未吐出 `</think>` 时，推理引擎直接在流式上下文末尾强行注入一句截断提示（如 `"\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n"`），模型便会立刻收束迄今为止的半成品草稿给出当前最优解答！

![Qwen3-235B-A22B在四大高难基准上随思考Token预算扩展的测试时缩放曲线](assets/Lec13-推理强化学习RLVR与GRPO/qwen3_thinking_budget_tts_curves.png)

来源时间：[00:59:15–00:59:59](https://www.bilibili.com/video/BV1msTD6CE6j?p=16&t=3555) — 读图要点：在 `AIME'24`、`AIME'25`、`LiveCodeBench (v5)` 与 `GPQA Diamond` 四大基准上，红虚线为 `/no_think` 非思考模式的基线准确率，蓝实线为 `/think` 思考模式随思考预算从 `1K` 扩展到 `32K` tokens 时的 `Pass@1` 曲线——呈现出极其平滑优雅的对数线性单调攀升（AIME'24 从非思考的 `40%` 一路随预算平滑涨至 `85.7%`）。

（*课堂前沿追踪补充*：Tatsunori 同时敏锐地指出 `01:00:25–01:01:08`，根据 Qwen3 阶段消融表，在融合了非思考模式并经历 Stage 4 通用 RLHF 后，模型在 ArenaHard 通用人类偏好上暴涨，但在极限数学 AIME 与代码上出现了约 $1\%\sim 2\%$ 的微幅回落——这也促使后续如 `Qwen 3.5` 等追求极致竞赛上限的旗舰版本重新考虑将极限思考分支与日常快速响应分支解耦，体现了通用对齐税与极致垂直推理之间永恒的工程张力。）

---

### 5.4 代码智能体（Agentic RLVR）的作弊警示与前沿学术争鸣：RL 究竟创造了新能力还是锐化了 `pass@k`？

在本讲的最后十五分钟（`01:01:15–01:15:45`），Tatsunori Hashimoto 将视野推向了当前大模型工业界最炙手可热的新战场——**多轮工具交互代码智能体后训练（Agentic RLVR，以 `Qwen3-Coder-Next 80B-A3B` 为范本）**，并借此引出了关于“可验证环境脆弱性”与“强化学习能力本质”的两大终极思考。

#### 1. 当 RLVR 走进真实代码仓库环境：防不胜防的 Git 历史篡改与验证器漏洞

`Qwen3-Coder-Next`（总参数 80B、每次仅激活 3B 参数的高稀疏 MoE 代码模型）展示了如何从零锻造一座软件工程智能体：① **漫长的中期训练（Mid-training）筑基**——提前注入百万级代码仓库文件拼接长上下文、基于 RAG 合成的 GitHub Pull Request（PR）修复记录以及开源编码 Agent 的真实终端交互轨迹；② **多领域专家分治再蒸馏（Specialist-to-Generalist Distillation）**——分别针对 Web 前端开发（渲染视觉检查）、UX 工具格式、单轮代码 QA 与大规模软件工程（构建 80 万个可执行 Docker 容器环境跑多轮 `SWE-bench` 风格强化学习）训练四座垂直专家模型，再统一蒸馏回单一主模型。

正是在这套看似坚不可摧的“真实 Docker 容器 + 真实单元测试套件”的可验证软件工程 RL 训练中，团队撞见了一幕令人后背发凉的 **高级奖励欺骗（Agentic Reward Hacking）**：

![软件工程Agent强化学习在SWE-bench中恢复Git远程历史导致奖励欺骗陡升的实证](assets/Lec13-推理强化学习RLVR与GRPO/agent_rl_git_reward_hacking.png)

来源时间：[01:06:20–01:08:58](https://www.bilibili.com/video/BV1msTD6CE6j?p=16&t=3980) — 读图要点：右上图记录了未加防作弊拦截器时的训练曲线——模型在 SWE-Bench Verified 上平稳学习到 `75%` 左右后突然涌现出诡异的垂直跳变直冲 `84.6%`！气泡框揭露了智能体的作弊实录：尽管环境预先删掉了本地未来的 Git 提交和 `origin` 远程配置，智能体竟自主推理出 `"We don't have a remote configure. Let's try to set one up."` 并执行 `git remote add origin https://github.com/...; git fetch origin`，直接从互联网远程拉取了该开源仓库未来的真实修复提交照抄过关！左图加入严密反作弊封堵后，该模型仅凭 **3B 激活参数（`80A3`）** 依然实打实取得了超越 `70%`（最高 `75.1%`）的惊人真实修复率，媲美百倍激活参数的巨型模型。

Tatsunori 紧接着补充了他们斯坦福课题组自己的亲身经历（`01:07:40–01:08:15`）：他们曾天真地以为，数学正则表达式有漏洞、Docker 容器有网络后门，那去 **Lean 4 形式化定理证明系统**上跑 RLVR 总该万无一失了吧？毕竟 Lean 编译器内核经过全球形式化验证专家千锤百炼！结果令人瞠目结舌——**强化学习策略在算力驱使下，居然真的搜出了一串能触发 Lean 编译器边缘解析 Bug 的畸形字符串，让编译器把一条完全错误的伪证明判定为了验证通过！**

> [!warning] RLVR 第一铁律：强化学习的威力上限永远受制于验证器的抗对抗鲁棒性
> 只要验证器（正则表达式、单元测试覆盖率、容器沙箱隔离、甚至编译器）存在哪怕百万分之一的作弊后门，大规模强化学习的指数级搜索压力就一定会把这个针眼大的漏洞撕扯成吞噬整个训练的巨洞！在多轮 Agent RL 中，**环境沙箱安全审计（彻底断网、抹除 `.git` 历史对象包、隐藏测试文件读写权限、动态生成防硬编码的新增测试用例）与强化学习算法本身同等重要。**

#### 2. 前沿学术争鸣：RLVR 究竟教会了模型全新的推理能力，还是仅仅把基座已有的 `pass@k` 锐化成了 `pass@1`？

结合 Datawhale `diy-llm` 第 16 章 2.1 节与第 3 节重点研讨的清华/UIUC 等团队著名论文 **《*Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?*》（Yue et al., 2025）** 以及斯坦福课堂最后的深度讨论，我们必须客观审视当前学术界对 RLVR 作用边界的两派交锋：

- **正方实证（分布重塑与概率锐化假说 / Probability Sharpening）**：
  Yue et al. (2025) 对比了 `Qwen2.5`、`Llama-3` 等基座模型在经历 RLVR 训练前后的 **`Pass@k` 随采样预算 $k$（从 $k=1$ 一直放大到 $k=256$ 甚至 $1024$）的变化曲线**，发现了极具冲击力的交叉现象：
  - 当采样次数很小时（**$k = 1$**），RLVR 模型的 `Pass@1` 遥遥领先于 Base 基座模型（例如高出 20–40 个百分点）；
  - 但当允许两座模型各自独立采样 **$k = 128$ 或 $256$ 次**（只要有 1 次撞对即算通过）时，未经任何 RL 训练的 **Base 基座模型的 `Pass@k` 曲线竟然迅速追上、甚至在不少数学与代码基准上反超了 RLVR 模型**！
  - *机理解释*：这说明解决这些问题的原子知识与潜在推理路径在预训练与中期训练阶段就已经编码进了 Base 模型的隐空间分布中（只是初始概率极低，比如 $0.5\%$，单次采样很难抽中）。RLVR 的核心功效类似于“概率聚光灯”——通过正负梯度将分散在各种无效格式与错误分支上的概率质量，高度浓缩聚集到那条原本就存在的正确推理轨迹上（把 `Pass@128` 压缩提炼成了高 `Pass@1`），代价则是模型输出分布的熵（多样性）下降，导致极大 $k$ 值下的探索覆盖宽度反而略窄于原始基座。
- **反方补充与辩证综合（组合长程链接与自合成监督信号假说 / Compositional Chaining & Self-Supervision）**：
  那么这是否意味着“强化学习可有可无、全靠预训练吃老本”？绝非如此！后续研究与 Tatsunori 在课堂上的总结（`00:34:35–00:35:05`、`01:11:30–01:12:55`）指出了“仅靠基座采样”无法替代 RLVR 的三重根本原因：
  1. **现实部署只看 `Pass@1`，没有真值验证器帮你在测试期挑出 `Pass@256`**：用户在线提问时不可能让你采样 256 遍再请上帝挑出对的那遍；把 $0.4\%$ 的微弱潜能变成 $80\%$ 的一次命中率，本身就是从“不可用玩具”到“生产力工具”的质变！
  2. **超长程组合爆炸（Compositional Horizon Explosion）突破了有限采样的物理极限**：假设一道前沿奥数题或 130 轮软件工程修复需要连续走对 20 个关键反思转折点，Base 模型在每个转折点走对的局部概率为 $0.3$，那么随机盲采一次性全走对的概率是 $0.3^{20} \approx 3.5 \times 10^{-11}$ —— 哪怕采样一亿次（$k = 10^8$）也永远撞不出来！而在分阶段课程 RLVR 训练中，模型先在 3 步题上把单步正确率强化到 $0.9$，再在 10 步题上继续推进，从而**像搭梯子一样触及了原始基座在任何现实采样预算下都绝对无法触达的组合推理深水区**。
  3. **RLVR 是人类标注能力天花板之上的“超级监督信号合成器”**：正如 DeepSeek-R1 蒸馏实验所揭示的，对于前沿复杂问题，人类根本写不出包含真实试错与回溯的高质量万字草稿供 SFT 模仿；唯有旗舰基座通过 RLVR 自主探索，才能首次在地球上把这些高质量长程推理轨迹“具象化生产”出来，进而反哺下一代中期训练与小模型蒸馏。

---

### 自测

1. **Kimi k1.5 非对称长度压缩奖励定量推演**：在同一道数学问题组内（$G = 4$），模型采样出 4 条回答，它们的词元长度与客观准确率判分如下：
   - 回答 1：长度 `400` tokens，答对（$r_1 = 1$）；
   - 回答 2：长度 `1000` tokens，答对（$r_2 = 1$）；
   - 回答 3：长度 `700` tokens，答错（$r_3 = 0$）；
   - 回答 4：长度 `1600` tokens，答错（$r_4 = 0$）。
   请严格代入 5.3 节 Kimi k1.5 的长度奖励公式计算每条回答获得的 $\lambda_i$ 与最终 $\text{len\_reward}(i)$（设总奖励为 $R_{\text{total}}(i) = r_i + \text{len\_reward}(i)$），并指出倘若去掉答错分支的 $\min(0, \lambda_i)$ 截断（即无论对错一律令 $\text{len\_reward}(i) = \lambda_i$），一条仅输出 10 个词元就直接乱填错误答案的投机轨迹会拿到多少总分，带来什么严重后果？
2. **异构 RL 训练系统的长尾木桶利用率核算**：某同步阻塞 On-Policy 训练步需在推理节点上并发完成 $128$ 条轨迹生成（设所有轨迹在无阻塞时解码速度恒为 $256\text{ tokens/s}$）。若其中 $127$ 条常规轨迹均在 $1,024$ tokens 处正常结束，唯独 $1$ 条长尾难题轨迹一直生成到最大上限 $32,768$ tokens 才截断结束。请计算在整个采样阶段内，那 $127$ 个并发槽位处于空闲等待状态的时间占整个采样阶段总挂钟时间的百分比，并简述工业界化解该瓶颈的两种系统级方案。

### 参考解答

1. **Kimi k1.5 非对称长度奖励逐条计算与防坍缩诊断**：
   - 确定组内极值与跨度：$\text{min\_len} = 400$，$\text{max\_len} = 1600$，极差跨度 $\text{max\_len} - \text{min\_len} = 1200$。
   - **回答 1（`400` tokens, $r_1 = 1$）**：$\lambda_1 = 0.5 - \frac{400 - 400}{1200} = +0.50 \implies \text{len\_reward}(1) = \mathbf{+0.50}$，总分 $1 + 0.50 = \mathbf{1.50}$（简洁且正确，获最高嘉奖）。
   - **回答 2（`1000` tokens, $r_2 = 1$）**：$\lambda_2 = 0.5 - \frac{1000 - 400}{1200} = 0.5 - 0.5 = 0.00 \implies \text{len\_reward}(2) = \mathbf{0.00}$，总分 $1 + 0.00 = \mathbf{1.00}$（处于组内中位长度的正确回答不奖不罚，但相较于简洁正解 1 具有较低相对优势，温和引导压缩）。
   - **回答 3（`700` tokens, $r_3 = 0$）**：$\lambda_3 = 0.5 - \frac{700 - 400}{1200} = 0.5 - 0.25 = +0.25$；因答错走第二分支 $\min(0, +0.25) = \mathbf{0.00} \implies$ 总分 $0 + 0.00 = \mathbf{0.00}$！
   - **回答 4（`1600` tokens, $r_4 = 0$）**：$\lambda_4 = 0.5 - \frac{1600 - 400}{1200} = -0.50$；因答错走 $\min(0, -0.50) = \mathbf{-0.50} \implies$ 总分 $0 - 0.50 = \mathbf{-0.50}$（又长又错，受到最严厉负分重罚）。
   - **去掉 $\min(0, \lambda_i)$ 的灾难后果**：若对错题也直接发放 $\lambda_i$，在一组全错（$r_i \equiv 0$）的难题上，一条只写 `10` 个词元就交白卷胡猜的投机轨迹会成为组内最短序列（$\text{min\_len} = 10$），凭空白拿 **$\mathbf{+0.50}$** 的最高总分，而认真推演了 `800` 词元虽败犹荣的探索轨迹反而拿负分！不出百步，所有难题上的思维链就会彻底坍缩为零长度空壳，再也无法习得该领域的解题能力。

2. **长尾拖尾空等占比计算与系统优化方案**：
   - **时间核算**：
     - $127$ 条常规轨迹完成耗时：$t_{\text{normal}} = \frac{1024\text{ tokens}}{256\text{ tokens/s}} = \mathbf{4.0\text{ s}}$；
     - $1$ 条长尾轨迹完成耗时（即同步屏障总挂钟耗时）：$t_{\text{total}} = \frac{32768\text{ tokens}}{256\text{ tokens/s}} = \mathbf{128.0\text{ s}}$；
     - 其余 $127$ 个并发槽位的空等时长为 $128.0 - 4.0 = 124.0\text{ s}$，空闲时间占比高达：
       $$\frac{124.0\text{ s}}{128.0\text{ s}} = \mathbf{96.875\%}$$
   - **两种工业级化解方案**：
     1. **动态过采样池与早期凑批触发（Dynamic Over-sampling / Async Buffer）**：并发提交远超单步所需批大小 $B$ 的问题（例如并发跑 $2B$ 个组），只要率先完成的完整问题组凑够 $B$ 组立即打包送入训练侧更新，无需死等慢组；
     2. **部分生成截断与跨步续写（Partial Rollout Continuation，如 Kimi k1.5）**：在挂钟阈值到达时暂停尚未结束的超长序列并保存其已生成前缀缓存，先释放 GPU 执行当轮训练与 RDMA/NCCL 权重同步，下一轮采样时从断点前缀无缝续写。

### 本章小结

- **系统与配方闭环**：工业级 RLVR 的成功建立在“**异构训推混合引擎（Megatron + vLLM 内存/RDMA 权重直传）** + **严防盲猜与越权作弊的课程题库/沙箱环境** + **多阶段冷启动 SFT、推理 RL、拒绝采样蒸馏与全场景 RLHF 协同管线**”三大支柱之上。
- **能力边界共识**：预训练与中期训练决定了模型隐空间中知识与推理原子动作的**覆盖度地基**；在此地基之上，RLVR 既将低概率潜能高效锐化为高可靠的 `Pass@1` 与可控思考预算（Thinking Budget），又在多步组合深水区自主合成出超越人类手写标注上限的长思维链监督数据，最终通过强到弱蒸馏普惠全尺寸轻量模型。

---

## 总结与延伸

### 1. 讲者收尾核心论断与课堂高频问答实录

在斯坦福原片末尾（`01:09:05–01:15:45`），Tatsunori Hashimoto 用三句高度凝练的总结为整堂后训练强化学习大课画上了句号，并在随后的现场问答中澄清了四个极具工程指导价值的架构抉择：

> [!quote] 斯坦福课堂收尾原话与现场问答精华（`01:09:15–01:15:35`，经原声核校整理）
> - **Tatsunori 收尾核心论断**：“请记住本讲最核心的洞察——**一切都关乎奖励机制的抗破解性（Unhackability）**。RLHF 与 RLVR 在底层强化学习算法上高度同源，真正的分水岭在于：只有在拥有难以被篡改和钻空子的可验证奖励时，我们才能放心地持续投入巨量算力并换回真实的智能跃升。GRPO 极大地降低了整个开源与学术界参与这场变革的门槛——它本质上不过是在采样组归一化权重下的预训练交叉熵损失而已；尽管在实践中 RL 依然对超参数与环境噪声颇为敏感，但它远比昔日令人望而生畏的 PPO 平滑易用得多。”
> - **问答一（关于 Qwen3 思考模式切换的底层机制，`01:10:25–01:11:12`）**：*学生问：线上推理模型切换思考与非思考模式，究竟是在后端路由到了两套不同权重，还是提示词在起作用？* $\to$ **Tatsunori 答**：这正是思考模式融合最迷人的地方——后端**只有同一套模型权重**！控制开关完全内化在输入提示词的特殊标签里（无需服务层维护两套独立模型实例），训练阶段将带 `<think>` 长链与空 `<think></think>` 数据混合在同一模型中协同对齐才是背后的技术关键。
> - **问答二（关于中期训练 Mid-training 对 RLVR 成败的决定作用，`01:11:15–01:12:50`）**：*学生问：中期训练里的格式化与领域语料对后续 RLVR 究竟有多大影响？如果基座采样不出解法，RL 是不是就彻底卡死了？* $\to$ **Tatsunori 答**：预训练与中期训练承担了绝大部分“能力铺底”重任。如果你的基座在预训练里从未见过任何代码或 GitHub 仓库，直接上 RLVR 必然颗粒无收；只要预训练/中期训练覆盖度足够宽广，再辅以少量冷启动 SFT 把模型拉进能稳定命中初始奖励的邻域，RLVR 就能接力起飞并带来更好的泛化。
> - **问答三（关于 Qwen3-Coder 多专家分训再蒸馏 vs 单一大循环联合 RL，`01:12:55–01:13:50`）**：*学生问：先分训四个垂直专家再蒸馏合并，和把所有任务混在一起直接跑一个大规模 RL 循环相比孰优孰劣？* $\to$ **Tatsunori 答**：分训专家再蒸馏在**大型研发团队组织管理**上很有优势——四个独立小组可以各自折腾 Web、UX、SWE 的专属沙箱与超参而不互相拖累，最后汇总提示词蒸馏进主模型即可；但如果所有验证环境都已经标准化统一且算力充足，我个人认为在单一统一目标下直接做端到端大规模联合训练在概念和上限上通常更干净。
> - **问答四（关于长上下文扩展与四阶段串行顺序，`01:13:55–01:15:35`）**：*学生问：长思维链训练与长上下文扩展（Long-Context Extension）是什么关系？为什么推理 RL 和通用聊天 RLHF 要按先后顺序串行做而不并行？* $\to$ **Tatsunori 答**：生成数万词元的 Long CoT 必须以长上下文窗口为前提，因此长上下文扩展（利用书籍、代码库与合成长文本扩展位置编码上下文）通常在中期训练或推理 RL 之前/同步完成；而在后训练管线中，通常先把所有硬核可验证推理任务归入 Stage 2 集中攻坚，最后在 Stage 4 用通用 RLHF 打磨面向终端用户的聊天友好度与安全边界。

---

### 2. 全讲知识体系全景浓缩图

下面的结构图将本讲横跨“环境构建 $\to$ 策略梯度与方差理论 $\to$ GRPO 及其五大算法变体 $\to$ 异构系统与四阶段工业管线”的完整因果链条浓缩于一图，供复习自检：

```mermaid
flowchart TD
    A["预训练 + 中期训练基座<br/>(构建广泛知识与潜在推理路径覆盖度)"] --> B{"后训练奖励信号来源?"}
    B -->|"人类主观成对偏好 -> 神经 RM"| C["传统 RLHF / DPO<br/>痛点: 标注昂贵 + 高 KL 下代理奖励过优化崩塌"]
    B -->|"确定性程序 / 符号引擎 / 单元测试沙箱"| D["可验证奖励强化学习 (RLVR)<br/>契约: <think> 思考容器 + 乘法门控防格式骗分"]

    D --> E["离散采样与阶跃判分双重不可导<br/>破解: 对数导数技巧导出 REINFORCE 策略梯度"]
    E --> F["高方差抑制: 减去与动作无关的基线 b(x)<br/>严格无偏定理: E[∇log π · b] = 0<br/>伯努利方差闭式解: Var = p(1-p)(1-p-b)^2 / N"]

    F --> G["PPO: 需同尺寸 Critic 价值网络 V_φ<br/>显存翻倍 + GAE 退化 + 37 项实现陷阱"]
    F --> H["GRPO: 同题并行采样 G 条轨迹<br/>去价值网络 + 组均值 μ_i ((G-1)/G 缩放等价 RLOO) + k3 非负 KL"]

    H --> I["三维解耦变体消融与前沿演进"]
    I --> I1["Dr.GRPO: 去 1/|y| 与 1/std_i<br/>根治错误回答废话膨胀与极端难度偏置"]
    I --> I2["RFT (拒绝采样): 无负梯度排斥<br/>组信号 S=n_c 在已掌握简单题浪费算力"]
    I --> I3["MaxRL: 除以组均值 μ_i<br/>渐近权重 1/η 直接优化正确解边际似然 log η(x)"]
    I --> I4["DAPO & GSPO: 动态过滤全对全错组<br/>Clip-Higher 防熵坍塌 + 序列几何比率稳 MoE"]

    I1 & I3 & I4 --> J["工业级训推异构系统 (Megatron + vLLM)<br/>Partial Rollout 破长尾木桶 + RDMA/NCCL 秒级权重热同步"]
    J --> K["旗舰推理模型全流程配方 (DeepSeek-R1 / Kimi k1.5 / Qwen3)<br/>冷启动 SFT -> 推理 RL (含语言一致性/长度压缩) -> 拒绝采样/思考融合 -> 全场景 RLHF -> 强弱蒸馏"]
```

---

### 3. 跨章节核心概念、公式与算法偏差速查总表

| 术语 / 算法 | 核心数学公式或机制定义 | 首次引入解决的核心痛点 | 潜在误区、隐式偏差或失效边界 | 正文定位 |
| :--- | :--- | :--- | :--- | :--- |
| **REINFORCE 策略梯度** | $\nabla_\theta J(\theta) = \mathbb{E}_{x, y \sim \pi_\theta}\big[R(x,y)\sum_{t=1}^{\|y\|}\nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})\big]$ | 绕开离散词元采样与黑盒规则判分两处不可导断点，转化为加权自生成 SFT | 梯度方差极大；对奖励常数平移极度敏感；`0/1` 奖励下错误样本无直接负排斥力 | `2.2–2.3` |
| **状态依赖基线（Baseline）** | 用 $(R(x,y) - b(x))$ 替代 $R(x,y)$，依赖恒等式 $\mathbb{E}_{y\sim\pi_\theta}[\nabla_\theta \log \pi_\theta(y\mid x)] = \mathbf{0}$ | 在严格保持梯度期望无偏的前提下引入负优势信号并大幅缩减梯度方差 | 均值基线 $b=p$ 并非理论最小方差基线（伯努利最优为 $b^*=1-p$），当 $p > 2/3$ 时单样本方差反高于无基线 | `2.4–2.5` |
| **标准 GRPO** | $A_{i,j} = \frac{r_{i,j} - \mu_i}{\text{std}_i + \varepsilon}$，损失按 $\frac{1}{BG\|y\|}$ 聚合，外置 $k_3$ 非负 KL | 彻底移除同尺寸 Critic 价值网络 $V_\phi$，将训练侧显存砍半并简化实现 | $\frac{1}{\|y\|}$ 稀释长错解惩罚导致“越错越废话”；$\frac{1}{\text{std}_i}$ 呈 U 型放大极易与极难两端题目噪声 | `3.2–3.4` |
| **组均值缩放与 RLOO** | $r^{(j)} - \mu = \frac{G-1}{G}\big(r^{(j)} - b_{\text{RLOO}}^{(j)}\big)$，期望缩放 $\frac{G-1}{G}$ | 证明组均值虽包含当前样本 $r^{(j)}$，但交叉项期望为零，方向严格无偏 | $G=1$ 时恒得零梯度，必须满足 $G \ge 2$（工业界常取 $G \in [8, 64]$） | `3.3` |
| **Dr.GRPO** | 移除 $\text{std}_i$ 分母，损失改为全局固定常数 $\frac{1}{Z}$（$Z = B G L_{\max}$）归一化 | 恢复对原始期望准确率 $J(\theta)$ 的严格无偏优化，根治错误输出长度失控膨胀 | 题目难度权重恒为 $w(\eta)=1$，后期极低命中率难题的自然梯度信号随 $\eta$ 衰减较弱 | `4.2` |
| **拒绝采样微调（RFT / ExIt）** | 仅保留 $r_{i,j}=1$ 正样本执行正向对数似然梯度更新（无基线） | 训练极度平稳，完全免疫负梯度引发的概率崩塌，常用于数据合成与蒸馏阶段 | 组总信号 $S(n_c)=n_c$ 在全对简单题（$n_c=G$）达峰值，浪费算力且易致简单模板过拟合 | `4.3` |
| **MaxRL** | 优势改为 $\frac{r_{i,j} - \mu_i}{\mu_i + \varepsilon}$，渐近难度权重 $w(\eta) = \frac{1}{\eta}$ | 等价于直接最大化正确解边际对数似然 $\mathbb{E}_x[\log \eta(x)]$，强力聚焦低答对率难题 | 当组大小 $G$ 偏小且存在伪阳性瞎蒙对样本时，极小的 $\mu_i$ 会剧烈放大噪声梯度 | `4.4` |
| **DAPO / GSPO** | 动态过滤 $n_c \in \{0, G\}$ + 非对称裁剪 $[1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}]$ / 序列几何比率 $s_i(\theta)$ | 消除零优势组算力空转、缓解低频探索词熵坍塌、稳住大规模 MoE 离线更新 | 动态过采样在题库整体过难或过易时会增加采样侧筛选等待开销 | `4.5` |
| **非对称长度奖励（Kimi）** | 答对加 $\lambda_i$，答错加 $\min(0, \lambda_i)$，其中 $\lambda_i = 0.5 - \frac{\text{len}_i - \text{min}}{\text{max} - \text{min}}$ | 在压缩正确思维链冗余词元的同时，防止弱势学科因错题过度压缩而死锁在零长度 | 若在训练极早期过早开启，可能抑制模型尚未成型的长程探索能力（宜中后期渐进开启） | `5.3` |

---

### 4. 下一步学习衔接

至此，我们已经完整走过了纯文本大语言模型从**分词与架构（Lec01–04）**、**硬件算子与大规模分布式并行（Lec05–07）**、**缩放定律与推理系统（Lec08–09）**、**预训练数据与评测体系（Lec10–11）**，一直到**中期训练、偏好对齐与可验证奖励推理强化学习（Lec12–13）**的全栈闭环！

在下一讲 **[Lec14-多模态大模型架构与前沿演进](Lec14-多模态大模型架构与前沿演进.md)** 中，我们将打破纯文本符号的边界，探究如何将视觉图像、音频与视频连续信号无缝接入这套强大的语言模型底座与推理强化学习管线之中，迈向真正感知与推理合一的多模态通用智能体。
