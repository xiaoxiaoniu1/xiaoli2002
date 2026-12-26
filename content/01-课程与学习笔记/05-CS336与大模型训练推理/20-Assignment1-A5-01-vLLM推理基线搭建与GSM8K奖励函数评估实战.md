# A5-01：后训练推理强化学习导论、vLLM 推理服务搭建与 GSM8K 奖励函数评估实战（OLMo-2-0425-1B / R1-Zero Prompting）

- **笔记标识**：`A5-01`（Assignment 5: Reasoning RL · 第一篇开篇地基篇）
- **对应官方题面**：Stanford CS336（Spring 2026）`cs336_spring2026_assignment5_alignment.pdf`（Version 26.0.0）`Section 1 (Assignment Overview)`、`Section 2 (Introduction)` & `Section 3 (Prompting)`（第 1–7 页）
- **关联核心模块与脚本**：`cs336_alignment/vllm_utils.py`（`VLLMServer` / `VLLMCompletion`）、`cs336_alignment/drgrpo_grader.py`（`r1_zero_reward_fn` / `question_only_reward_fn`）、`cs336_alignment/prompts/*.prompt` 及评测归因脚本 `cs336_alignment/prompting_baselines.py`
- **精讲视频来源**：
  - 导论与符号体系篇：[Assignment 5 推理强化学习导论、OLMo-2-0425-1B 与 GSM8K 符号体系](https://www.bilibili.com/video/BV1gsxm6QE3s?p=1)（BV 号：`BV1gsxm6QE3s` P1，时长 17 分 39 秒）
  - 推理引擎与判卷器篇：[vLLM 推理引擎封装、Zero-shot/Few-shot R1-Zero 提示词与答案解析器](https://www.bilibili.com/video/BV1gsxm6QE3s?p=2)（BV 号：`BV1gsxm6QE3s` P2，时长 10 分 07 秒）
  - 基线评测与归因篇：[GSM8K 三种提示词基线评估实验、错误分类学与 Base 模型续写行为剖析](https://www.bilibili.com/video/BV1gsxm6QE3s?p=3)（BV 号：`BV1gsxm6QE3s` P3，时长 18 分 40 秒）
- **字幕与证据来源**：B 站三集分 P 时间轴对齐字幕、1080P 原片板书与代码终端逐帧核验、2026 春季官方 PDF（Version 26.0.0）权威契约及 `OLMo-2-0425-1B` 在 `GSM8K` 测试集（1,319 题）全量实测结果
- **生成日期**：2026-12-26
- **配图资源目录**：`assets/A5-01-vLLM基线与评测`
- **前后篇导航**：返回总目录 [00-CS336五大作业实战总目录与实验室集群运行指南](../00-CS336五大作业实战总目录与实验室集群运行指南.md) | 配套理论讲义 [Lec12-中期训练与后训练对齐(SFT_DPO_RLHF)](../../课程/Lec12-中期训练与后训练对齐%28SFT_DPO_RLHF%29.md) & [Lec13-推理强化学习(RLVR)与GRPO算法深度解析](../../课程/Lec13-推理强化学习%28RLVR%29与GRPO算法深度解析.md) | 上一篇 [A4-02-精确去重、MinHash-LSH模糊去重与模型训练验证实战](../Assignment%204-Data/A4-02-精确去重、MinHash-LSH模糊去重与模型训练验证实战.md) | 下一篇 [A5-02-On-Policy_GRPO全组件实现与双卡权重同步训练实战](A5-02-On-Policy_GRPO全组件实现与双卡权重同步训练实战.md)

![原视频封面](assets/A5-01-vLLM基线与评测/cover.jpg)

---

## 导读：跨越预训练与后训练的分水岭——把网页续写基座锻造为可验证推理引擎

在 CS336 的前四次作业中，我们从零手写了分词器与 Transformer 语言模型（Assignment 1）、用 Triton FlashAttention-2 与分布式 FSDP 榨干了多卡算力（Assignment 2）、拟合了算力最优缩放定律（Assignment 3），并从原始 Common Crawl HTML 字节流中提炼出了高质量去重预训练语料（Assignment 4）。至此，我们已经彻底掌握了**如何预训练出一个拥有广泛世界知识的基座模型（Base Model）**。

从本篇开始，我们正式跨入大模型生命周期的下半场——**后训练（Post-Training）与可验证推理强化学习（Reinforcement Learning with Verifiable Rewards, RLVR）**。与 2025 春季旧版作业（使用 `Qwen2.5-Math-1.5B` + `MATH` 竞赛题 + SFT/EI 铺垫）相比，**2026 春季版 Assignment 5（Version 26.0.0）进行了大刀阔斧的现代化重构**，全盘聚焦以 **DeepSeek-R1-Zero** 为代表的纯强化学习推理涌现路线：

| 维度 | 2025 春季旧版 Assignment 5 | 2026 春季新版 Assignment 5（Version 26.0.0） | 升级背后的教学与工程深意 |
| :--- | :--- | :--- | :--- |
| **基座模型** | `Qwen/Qwen2.5-Math-1.5B`（数学专精基座） | **`allenai/OLMo-2-0425-1B`**（4T Tokens 全开源通用基座） | 完全透明的数据配方（DCLM + Dolmino），仅 **~2GB BF16 权重**，单机双卡 24GB 即可极速迭代 RL |
| **评测与训练任务** | `MATH` 高中奥数竞赛数据集 | **`GSM8K`**（7,473 训练 / 1,319 测试小学数学应用题） | 难度与 `1B` 模型能力圈精准咬合，既能暴露零样本短板，又能在合理算力预算内观测到显著的 RL 涨点 |
| **推理与同步架构** | 单进程离线 `vllm.LLM` + `monkeypatch` 注入 | **`VLLMServer` 独立 HTTP 服务 + NCCL 跨卡权重同步** | 解耦训练卡（GPU 0）与推理采样卡（GPU 1），贴近 `verl` / `OpenRLHF` 工业级异步推理架构 |
| **核心主线算法** | SFT $\to$ Expert Iteration $\to$ GRPO | **Prompting 基线 $\to$ On-Policy GRPO $\to$ RFT / Dr. GRPO / MaxRL $\to$ Off-Policy GRPO & GSPO** | 砍掉繁琐的 SFT 蒸馏前置依赖，直击无标准思维链监督下的策略梯度方差缩减、长度偏置消除与离策略裁剪前沿 |

本篇（`A5-01`）对应官方 PDF **Section 1、Section 2 与 Section 3（第 1–7 页）**，负责为整个 Assignment 5 打下坚不可摧的理论、集群环境与评测地基：

| 章节归属 | 核心模块 / 官方题目（Problem ID） | 分值 | 关键代码模块与工程产物 | 验收标准 / 交付形式 |
| :--- | :--- | :---: | :--- | :--- |
| Section 1 & 2 | 推理 RL 范式、模型选型与 LM $\leftrightarrow$ RL 符号映射 | — | 理论基石与 `GSM8K` 数据契约核验 | 掌握覆盖度 vs 精确度目标差异及 11 个核心符号量纲 |
| 集群部署专题 | 实验室 5 节点 `12×RTX 3090` 环境与大盘缓存部署 | — | `scripts/verify_a5_cluster_env.py` + Slurm 脚本 | `HF_HOME=/workspace/hf_cache`、`vLLM` + `FA2` 在 `sm_86` 零报错联通 |
| Section 3.1–3.3 | `VLLMServer`、三路提示词与 `drgrpo_grader` 解析器 | — | `vllm_utils.py` / `prompts/*.prompt` / `drgrpo_grader.py` | 跑通停止符保留契约与防奖励黑客（Anti-Hacking）边界用例 |
| Section 3.4 | `Problem (prompting_baselines)`（含 `(a)` 与 `(b)`） | **5 pts** | `cs336_alignment/prompting_baselines.py` + 审计报告 | 1,319 题三分类统计、Cat 2/3 假阴性抽检与 Base 续写行为定性报告 |

> [!important] 三层防剧透递进学习法与实验室 5 节点 RTX 3090 集群实操准则
> 1. **零剧透焦虑设计**：每项工程任务与官方 `Problem` 的**数学机制、接口契约、真实实验现象与高频踩坑清单默认展开**，供你独立编写脚本；卡壳时点开一级折叠框 **`> [!tip]-`** 获取分步实现骨架与排查线索；完成后点开二级折叠框 **`> [!example]-`** 对照完整工业级参考代码、逐行状态追踪与可直接写入 `writeup.pdf` 的中英双语标准答案。
> 2. **大盘存储铁律**：`allenai/OLMo-2-0425-1B` 模型权重（约 `3 GB`）、vLLM 编译缓存以及后续 GRPO 周期性保存的 Checkpoint 绝不能塞进空间受限的个人主目录 `$HOME`！请统一将 `HF_HOME` 与实验输出指向实验室 14TB 大存储盘 **`/workspace/`**。
> 3. **算力调度黄金优势**：得益于 2026 版改用 `1B` 参数的 `OLMo-2-0425-1B`，本篇 `Problem (prompting_baselines)` 仅需申请实验室任意节点的 **1 张 RTX 3090（24GB）**，不到 **3 分钟**即可跑完全部三种提示词在 `1,319` 道 GSM8K 测试题上的生成与判卷；下一篇 `A5-02` 的完整双卡 On-Policy GRPO 也只需任意单机双卡节点（如 `node1`、`node2`、`node4`、`node5` 的 `2×RTX 3090` 或 `node3` 的 `4×RTX 3090`），彻底告别跨机千兆以太网通信瓶颈！

---

## 一、从预训练“广度覆盖”走向推理强化学习“精确求解”：范式跃迁、模型选型与符号契约（Section 1 & Section 2）

### 1.1 为什么预训练交叉熵无法直接最大化下游推理准确率？（Coverage vs. Precision）

回想我们在前四次作业中反复最小化的预训练自回归交叉熵损失（Negative Log-Likelihood, NLL）。给定从海量互联网清洗语料库 $\mathcal{D}$ 中采样的文本序列 $x = (x_1, x_2, \dots, x_T)$，预训练的目标函数为：

$$
\mathcal{L}_{\text{PT}}(\theta) = \mathbb{E}_{x \sim \mathcal{D}}\big[-\log \pi_\theta(x)\big] = \mathbb{E}_{x \sim \mathcal{D}}\left[-\sum_{t=1}^{T} \log \pi_\theta(x_t \mid x_{<t})\right]
$$

式中各符号含义与量纲如下：
- $\theta$：语言模型的可训练参数向量，无量纲；
- $\mathcal{D}$：静态离线预训练语料库经验分布（如 DCLM-Baseline 网页文本），无量纲；
- $x = (x_1, \dots, x_T)$：从语料库 $\mathcal{D}$ 中抽取的一条固定参考序列，长度 $T$ 的单位为词元（$\text{tokens}$）；
- $\pi_\theta(x_t \mid x_{<t})$：参数为 $\theta$ 的因果语言模型在给定前缀 $x_{<t}$ 条件下预测真实下一词元 $x_t$ 的条件概率，无量纲（取值范围 $(0, 1)$）。

从信息论视角审视，$\min_\theta \mathcal{L}_{\text{PT}}(\theta)$ 等价于最小化真实语料分布 $p_{\mathcal{D}}$ 与模型分布 $\pi_\theta$ 之间的前向 KL 散度 $D_{\text{KL}}(p_{\mathcal{D}} \,\|\, \pi_\theta)$。前向 KL 散度具有强烈的**均值寻找与质量覆盖（Mode-Covering / Coverage）**特性：只要某种行文风格在互联网上出现过——无论是严谨的教科书推导、未写完的考试空白卷、论坛网友的争吵灌水，还是粗心的算术笔误——模型都必须分摊出一部分概率质量去覆盖它，否则 $-\log \pi_\theta(x)$ 就会爆出无穷大惩罚。正如视频导论中形象的比喻：预训练就像“九年义务教育”，目标是博览群书、打下广博的通识底子；而把基座模型转化为能可靠解决具体下游任务的工具，则是后训练（Post-Training）的使命。

![从预训练广度覆盖到后训练对齐与推理强化学习精确求解的两大分支](assets/A5-01-vLLM基线与评测/pretrain_vs_posttrain_alignment_rl.png)

来源时间：[00:04:02–00:04:48](https://www.bilibili.com/video/BV1gsxm6QE3s?p=1&t=242) — 读图要点：图中清晰划分了基座模型（`base model`）之后的后训练双翼——左侧**对齐（Alignment）**致力于塑造有用、无害的人类对话助手偏好（归入本作业可选补充文档）；右侧高亮的**强化学习（RL）**则是本作业主线，其核心目标从预训练的“知识广度覆盖（Coverage）”彻底收窄为特定任务上的“高准确率精确求解（Precision）”。

为什么在数学推理（Math）与代码生成（Coding）这类追求**精确度（Precision）**的任务上，我们不能继续沿用最大似然模仿学习（如标准有监督微调 SFT），而必须引入强化学习（RL）？官方 PDF 第 2 页与第 7 页点出了两个根本性障碍：

1. **缺失标准中间推理轨迹（No Ground-Truth Trajectories to Mimic）**：在大量真实可验证领域中，我们手里只有**问题集合**（如“写一个反转链表的 Python 函数”或一道复杂应用题）以及一个能低成本检验最终结果对错的**判分器（Scoring Function / Verifier）**（如单元测试 `assert f([0, 1, 2]) == [2, 1, 0]` 或核对最终数值 `12`），却**并没有现成的标准代码或黄金思维链（Chain-of-Thought）可供逐字模仿**。即便人工撰写了少量参考解题过程，人类习惯的跳步写法也未必契合基座模型自身的内部表征分布，强行做逐词元交叉熵模仿极易导致死记硬背而非真正的自我纠错推理。
2. **评测指标不可微且期望定义在模型自身采样分布之上**：在推理任务中，我们真正想最大化的目标函数是模型回答的**期望准确率（即期望可验证奖励）**：

$$
J_\theta = \mathbb{E}_{x \sim \rho}\,\mathbb{E}_{y \sim \pi_\theta(y \mid x)}\big[r(y \mid x)\big]
$$

式中各符号含义与量纲如下：
- $\rho$：下游任务的问题/提示词分布（例如 GSM8K 训练集题目分布），无量纲；
- $x \sim \rho$：从任务分布中采样出的一道输入问题（Prompt），无量纲；
- $y \sim \pi_\theta(y \mid x)$：**由当前模型 $\pi_\theta$ 自己逐词元自回归采样生成**的一条完整回答序列（Response / Rollout），无量纲；
- $r(y \mid x)$：外部判分函数给出的标量正确性奖励，在本作业中取二值稀疏奖励 $\{0, 1\}$（答对为 $1$，答错或格式无法解析为 $0$），无量纲；
- $J_\theta$：策略 $\pi_\theta$ 在任务分布 $\rho$ 上的期望奖励（即总体解题准确率），无量纲（取值范围 $[0, 1]$）。

仔细对比 $\mathcal{L}_{\text{PT}}(\theta)$ 与 $J_\theta$ 的数学结构差异：在预训练损失 $\mathbb{E}_{x \sim \mathcal{D}}[-\log \pi_\theta(x)]$ 中，外层期望分布 $\mathcal{D}$ 与参数 $\theta$ 完全无关，梯度算子 $\nabla_\theta$ 可以直接穿过期望号作用于平滑可导的 $\log \pi_\theta(x)$；而在推理目标 $J_\theta$ 中，不仅判分器 $r(y \mid x) \in \{0, 1\}$ 是离散阶跃、处处梯度为零（或无定义）的黑盒规则，而且离散序列 $y$ 的采样过程本身就依赖于参数 $\theta$（即内层期望下标 $\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}$ 随 $\theta$ 动态漂移）！

为了在没有标准参考轨迹且判分器不可微的前提下直接对准确率 $J_\theta$ 做梯度上升，我们必须将“大语言模型生成解题过程”映射进经典的**强化学习（Agent–Environment）交互循环**。

![传统强化学习迷宫探索与大语言模型可验证推理强化学习循环的逐项同构对照](assets/A5-01-vLLM基线与评测/rl_maze_vs_llm_rollout_loop.png)

来源时间：[00:05:32–00:06:30](https://www.bilibili.com/video/BV1gsxm6QE3s?p=1&t=332) — 读图要点：左半部分展示了经典 $3\times 3$ 迷宫中智能体通过状态转移探索出成功轨迹（$R=1$）与撞墙死胡同失败轨迹（$R=0$）；右半部分精准给出了大模型 RL 同构映射——**大语言模型 $\pi_\theta$ 即智能体（Agent）**，每吐出一个词元 $y_t$ 就是执行一次离散动作（Action），“问题 $x$ + 已生成前缀 $y_{<t}$”构成当前状态（State），而**题库 $\rho$ + 规则判分器（Verifier）共同构成环境（Environment）**。

让我们顺着上图中右侧的具体数学题案例（*“小明有 12 支铅笔，小红的铅笔数是小明的一半。两人一共有多少支？”*，标准答案真值为 `18`），追踪一次完整的探索与信用分配机制：
- 对同一道输入问题 $x$，我们开启随机采样（如 `temperature = 1.0`），让模型并行独立生成多条不同的推理轨迹（Rollouts）：
  - **轨迹 $y^{(1)}$**：`小红有 12 ÷ 2 = 6 ... 共计 18 #### 18 <eos>` $\to$ 判分器提取出 `18` 与真值一致，赋予终局正向奖励 $R(x, y^{(1)}) = 1$；
  - **轨迹 $y^{(2)}$**：`算式 12 + 6 = 18 ... 结果 #### 18 <eos>` $\to$ 虽然措辞与 $y^{(1)}$ 完全不同，但最终答案同样正确，同获满分奖励 $R(x, y^{(2)}) = 1$；
  - **轨迹 $y^{(3)}$**：`小红有 12 × 2 = 24 ... 共计 36 #### 36 <eos>` $\to$ 把“一半”错算成“两倍”，判分器给出 $R(x, y^{(3)}) = 0$。
- 策略梯度更新的直观物理图像非常简单：**不强求中间推导字句与任何人类模板一致，只要某条探索轨迹最终通向了正确答案（$R=1$），就上调该轨迹上所有词元的对数生成概率；反之则抑制错误轨迹（$R=0$）的相对概率**。这种“只约束终点答案、把中间思维链探索自由度完全交还给模型”的机制，正是基座模型能够在后训练阶段涌现出自我反思、验算与多路径推理的核心动力。

> [!note] 延伸解释：结果稀疏奖励（ORM / Verifier）的“歪打正着”隐患与过程稠密奖励（PRM）权衡
> 细心的读者一定会追问：只看最终答案的 $0/1$ 稀疏结果奖励（Outcome Reward）会不会纵容错误的推理过程？视频 P1 给出了一个极佳的反例——依然对于上面的铅笔问题（真值 `18`），假设模型胡乱列出了完全违背题意的算式 `12 + 12 × 2`，却因为算术能力太差把 `12 + 24` 错算成了 `18`！在只看结果的稀疏判分器眼中，最终答案 `18` 完全正确，于是这条“列式错 + 算术错 = 负负得正”的荒谬轨迹也会拿到 $R = 1$ 并被梯度强化！
>
> 要彻底堵死“歪打正着”，理论上可以引入**过程奖励模型（Process Reward Model, PRM）**，每生成一个词元或推理步骤就密集打分（一旦写出 `× 2` 立即给负分）。然而在工业实践中（包括 DeepSeek-R1 与本作业），人们依然坚定首选**基于规则的 $0/1$ 稀疏可验证结果奖励**：一方面训练可靠的 PRM 需要高昂的人工步骤级标注且极易被策略钻空子（Reward Hacking）；另一方面，随着训练推进，一条错误逻辑链在海量不同题目上持续碰巧蒙对最终精确数值的概率趋近于零，真实的逻辑一致性轨迹终将在大数定律下胜出。

![结果稀疏奖励下“列式与计算双重错误却碰巧蒙对18”的信用分配边界案例](assets/A5-01-vLLM基线与评测/sparse_outcome_reward_vs_lucky_guess.png)

来源时间：[00:11:06–00:12:15](https://www.bilibili.com/video/BV1gsxm6QE3s?p=1&t=666) — 读图要点：底部手写算式 `12 + 12 × 2 = 18` 直观展示了终局二值稀疏奖励 $R \in \{0, 1\}$ 的固有局限——单道题上可能出现“推理逻辑错误但结果碰巧撞中真值”的假阳性强化信号，这也是为什么 RL 训练需要足够多样的题库分布 $\rho$ 与较大采样组大小 $G$ 来在期望意义上冲刷掉偶然噪声。

---

### 1.2 2026 春季版架构大升级：4T Tokens 深度训练的 OLMo-2-0425-1B 与 GSM8K 测试床

在明确了推理强化学习的目标后，第二个关键工程决策是：**在教学与个人实验室算力约束下，究竟该选哪一个基座模型与数据集组合作为 RL 试验台？**

很多刚做完 Assignment 1 的同学会自然发问：*“为什么不直接拿我们在 Assignment 1 里亲手训练出来的 TinyStories / OpenWebText 小模型来跑数学 RL？”* 官方 PDF 第 3 页对此给出了直击本质的解答：**强化学习只能放大并提炼基座模型体内已经潜藏的能力，而无法在零概率荒漠中凭空造出推理能力**。如果在某道数学题上，基座模型采样 $G = 16$ 次甚至 $1000$ 次得到的奖励全都是清一色的 $0$（$r(y^{(i,1)}) = \dots = r(y^{(i,G)}) = 0$），那么组内没有任何正向区分信号，策略梯度恒等于零，模型永远无法迈出第一步！我们在 Assignment 1 训练的千万级参数小模型既缺乏足够的算术知识表征，预训练 Token 总量也远未达到涌现门槛，面对小学应用题几乎100% 拿零分。

为此，2026 春季版官方团队精心挑选了兼顾**极致轻量显存占用**与**超强基础推理底子**的黄金组合：

1. **基座模型 `allenai/OLMo-2-0425-1B`（Allen AI 全开源 1B 基座）**：
   - **4000 倍参数量的极致充分训练**：虽然参数规模仅为 `1B` 级别（确切总参数约 `1.48B`，BF16 静态权重仅占约 **`2.96 GB` 显存**），但它在高达 **`4 Trillion`（4 万亿）Tokens** 上完成了深度训练——训练词元与参数比高达惊人的 **$4000:1$**（是经典 Chinchilla 算力最优比例 $20:1$ 的 **200 倍**）！
   - **两阶段高质量课程数据配方（Pre-training + Mid-training）**：第一阶段在 `OLMo-mix-1124`（主体正是我们在 Assignment 4 与课程讲义中学过的 **DCLM-Baseline** 高质量过滤网页语料）上建立广博语言底座；第二阶段在 **`Dolmino-mix-1124`** 上完成中期退火训练（Mid-training），该混合语料由约 **50% DCLM 网页**与 **50% 定向精选的指令遵循、数学、代码、STEM 学术论文及维基百科语料**组成。正是这 4 万亿词元的千锤百炼，让这颗仅 2GB 多的小巧基座具备了足以在 RL 探索中偶尔命中正确推理路径的宝贵“火种”，注意我们使用的是**未经 SFT/DPO/RLVR 后训练的纯 Base 版本 `allenai/OLMo-2-0425-1B`**（而非其家族中的 `-SFT` 或 `-Instruct` 成品）。
2. **下游任务数据集 `GSM8K`（Grade School Math 8K，Cobbe et al., 2021）**：
   - 包含约 8.5K 道高质量小学数学应用文字题，官方仓库已内置于 `data/gsm8k/train.jsonl`（**`7,473` 条**训练样本）与 `data/gsm8k/test.jsonl`（**`1,319` 条**测试样本），每道题通常需要 2 至 8 步基础四则运算求解。
   - **JSONL 字段与内联计算器标记结构**：每行是一个独立 JSON 对象，仅含 `"question"` 与 `"answer"` 两个字符串键：

```json
{
  "question": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
  "answer": "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\nNatalia sold 48+24 = <<48+24=72>>72 clips altogether in April and May.\n#### 72"
}
```

请特别留意 `"answer"` 字段的内部构造：前半段是人类标注员写的自然语言解题过程（其中 `<<48/2=24>>` 是原论文用于训练外部计算器校验器的内联算式注解），而在最后一个换行符之后，**紧跟四个井号与空格 `#### 72` 才是该题唯一的纯数值标准答案（Ground Truth）**。在纯强化学习（RLVR）训练中，我们将**彻底丢弃 `####` 之前的整段人类解题推导**，仅把 `.split("####")[-1].strip()` 提取出的最终标答 `"72"` 交给判分函数！

![GSM8K数据集JSON字段结构示例与选用OLMo-2-0425-1B作为RL试验台的工程考量](assets/A5-01-vLLM基线与评测/gsm8k_sample_and_olmo2_1b_testbed.png)

来源时间：[00:15:10–00:16:10](https://www.bilibili.com/video/BV1gsxm6QE3s?p=1&t=910) — 读图要点：中间灰色代码框展示了 GSM8K 单条样本的原始 JSON 结构（`question` 与末尾带 `\n#### 72` 的 `answer`）；下方三条要点阐明了选用 4000 倍 Token 预训练 `1B` 小模型的平衡之道，并给出了重要科研警示——RL 训练动态对模型能力与数据集难度高度敏感，在小规模试验台上观察到的超参结论迁移至其他模型-数据组合时必须重新验证。

---

### 1.3 语言建模（LM）与强化学习（RL）双语符号对照全表（Section 2.3）

在阅读 DeepSeek-R1、GRPO 或 PPO 等后训练文献时，初学者最容易被两套混用的学术黑话绕晕：NLP 背景的作者习惯讲“Prompt、Completion、Next-token Distribution”，而 RL 背景的作者则满篇“Initial State、Trajectory / Rollout、Policy、Action”。官方 PDF Section 2.3（第 3–4 页）专门整理了贯穿整个 Assignment 5 的统一符号标准，我们在下表中补全了每个符号的精确数学定义、张量维度与物理直觉：

| 数学符号 | 语言模型（LM）术语 | 强化学习（RL）术语 | 精确物理含义与本作业张量/数值契约 |
| :---: | :--- | :--- | :--- |
| $\rho$ | Prompt distribution / Dataset | Initial state distribution（初始状态分布） | 题目/提示词的采样分布（实战中对应从 `GSM8K` 训练集均匀随机抽样） |
| $x$ | Prompt / Question（提示词/问题） | Initial state $s_0$（初始状态） | 从 $\rho$ 中抽出的单道格式化提示词字符串（已套用 `r1_zero` 等模板） |
| $y$ | Response / Completion / Sample | Rollout / Trajectory $\tau$（轨迹/采样序列） | 模型针对提示词 $x$ 自回归生成的一整条完整回答词元序列 $(y_1, y_2, \dots, y_L)$ |
| $y_t$ | Token（第 $t$ 个生成词元） | Action $a_t$（第 $t$ 步离散动作） | 序列 $y$ 中位置 $t \in \{1, \dots, L\}$ 处从词表 $\mathcal{V}$ 中采样出的单个词元 ID |
| $y_{<t}$ | Prefix（已生成前缀） | State history（伴随 $x$ 构成状态 $s_t = (x, y_{<t})$） | 位置 $t$ 之前已生成的所有回答词元 $(y_1, \dots, y_{t-1})$；当 $t=1$ 时为空序列 $\emptyset$ |
| $\pi_\theta$ | Language Model（参数化语言模型） | Policy（随机策略网络） | 参数为 $\theta$ 的因果 Transformer，赋予完整回答条件概率 $\pi_\theta(y \mid x) = \prod_{t=1}^{L} \pi_\theta(y_t \mid x, y_{<t})$ |
| $\pi_\theta(y_t \mid x, y_{<t})$ | Next-token distribution | Policy at timestep $t$（单步动作分布） | 给定 $(x, y_{<t})$ 时下一词元的分类分布 $[\operatorname{softmax}(f_\theta(x, y_{<t}))]_{y_t}$ |
| $r(y \mid x)$ | Verification score（判卷得分） | Terminal Reward $r_T$ / Return $R(\tau)$ | 衡量回答 $y$ 是否正确求解问题 $x$ 的标量奖励，本作业中取 $\{0.0, 1.0\}$ |
| $B$ | Prompts per batch | Initial states per batch | 每个推理采样批次（Rollout Batch）抽取的不同数学题数量（如 `B = 32`） |
| $G$ | Generations per prompt | Group size（组采样大小） | 对**同一道题** $x^{(i)}$ 并行独立采样的回答条数（如 `G = 8`，总回答数 `B * G = 256`） |
| $\operatorname{len}(y)$ 或 $L$ | Response length（生成长度） | Horizon $T$（轨迹时间步长） | 单条回答 $y$ 包含的生成词元个数（受 `max_tokens = 512` 上限截断或遇 `</answer>` 提前结束） |
| $A^{(i,j)}$ | — | Advantage（组归一化优势值） | 第 $i$ 道题的第 $j$ 条回答扣除组均值基线 $\mu_i$（并除以组标准差 $\operatorname{std}_i$）后的策略梯度权重 |

![强化学习核心术语与大语言模型自回归生成语义的一一映射对照表](assets/A5-01-vLLM基线与评测/rl_to_llm_terminology_mapping_table.png)

来源时间：[00:13:20–00:14:05](https://www.bilibili.com/video/BV1gsxm6QE3s?p=1&t=800) — 读图要点：上方表格将 RL 经典七要素（$\rho, x, y_t, y_{<t}, y, \pi_\theta, R(x,y)$）与 LLM 生成过程逐行对齐；配合下方左右并置的交互框图可以直观看出，LLM RL 的状态转移是完全确定性的拼接操作 $s_{t+1} = (s_t, a_t) = (x, y_{\le t})$，所有的随机探索全部来自策略分类分布 $y_t \sim \pi_\theta(\cdot \mid x, y_{<t})$ 的温度采样。

把这张对照表浓缩为一句话：**在 LLM 推理强化学习中，每一次调用 vLLM 采样出一条长度为 $L$ 的回答 $y$，本质上就是在词表大小 $|\mathcal{V}|$ 的离散动作空间中走完了一局长度为 $L$ 步、中间步骤零奖励（$r_1 = \dots = r_{L-1} = 0$）、仅在最后一步落子结束时由判卷器揭晓终局胜负（$r_L = r(y \mid x) \in \{0, 1\}$）的马尔可夫决策过程（MDP）**。因此，整条轨迹的累积回报 $R(\tau) = \sum_{t=1}^{L} r_t$ 恰好就等于终局标量奖励 $r(y \mid x)$，而策略梯度所需的两个底层原子算子（官方 PDF 第 8 页 Section 4.1.1）正是：
1. **从策略采样轨迹（Sampling from the policy）**：由高性能推理引擎（**vLLM**，本篇主角）根据当前权重快速并行吐出 $B \times G$ 条轨迹 $y^{(i,j)}$；
2. **评估动作对数似然（Scoring the log-likelihood）**：由训练框架（**HuggingFace PyTorch + FlashAttention-2**，下一篇主角）前向计算 $\log \pi_\theta(y_t^{(i,j)} \mid x^{(i)}, y_{<t}^{(i,j)})$ 并反向传播策略梯度。

---

### 自测

在进入集群部署与代码实战前，请合上上方推导，独立思考并回答以下两个改变约束条件的诊断问题：

1. **全零/全一退化组诊断**：假设我们在某道极难的奥数题 $x_{\text{hard}}$ 上用 `OLMo-2-0425-1B` 采样了 $G = 8$ 条回答，判卷得分全为 $0$；而在另一道极简单的加法题 $x_{\text{easy}}$（如 `1 + 1 = ?`）上采样了 $G = 8$ 条回答，判卷得分全为 $1$。若使用组均值基线 $A^{(i,j)} = r(y^{(i,j)} \mid x^{(i)}) - \mu_i$（其中 $\mu_i = \frac{1}{G}\sum_{j=1}^G r^{(i,j)}$），这两道题对策略梯度更新的贡献分别是多少？这揭示了为什么选择“模型能答对一部分、但又没全答对”的提示词与数据集对 RL 启动至关重要？
2. **贪心解码（`temperature = 0.0`）陷阱**：在评测大模型基准时，很多工程师习惯随手把采样温度设为 `temperature = 0.0`（确定性贪心解码）。如果在下一章运行 GRPO 训练采样（每个问题采样 $G = 8$ 条回答）时也误设了 `temperature = 0.0`，会发生什么灾难性后果？为什么本篇 Section 3.4 官方强制要求基线评测也统一使用 `temperature = 1.0, top_p = 1.0`？

### 参考解答

1. **两道极端题目的梯度贡献均为严格零向量 $\mathbf{0}$**：
   - 对极难题 $x_{\text{hard}}$，$r^{(i,1)} = \dots = r^{(i,8)} = 0 \implies \mu_i = 0 \implies \forall j,\, A^{(i,j)} = 0 - 0 = 0$；
   - 对极简题 $x_{\text{easy}}$，$r^{(i,1)} = \dots = r^{(i,8)} = 1 \implies \mu_i = 1 \implies \forall j,\, A^{(i,j)} = 1 - 1 = 0$（即便不减基线，当模型已经以接近 $1$ 的概率吐出完美回答时，全对组也没有任何需要纠正的相对优劣差异）。
   - **诊断结论**：GRPO 的有效学习信号完全来源于**同一道题内部不同采样轨迹之间的奖励方差**（即组内既有 $r=1$ 的成功探索，也有 $r=0$ 的失败对照，设单次答对概率为 $p$，则 $G$ 次独立采样出现非退化混合结果的概率为 $1 - p^G - (1-p)^G$）。只有当 $p \in (0, 1)$ 处于“跳一跳够得着”的甜点区时，RL 才能高效推进；若 $p \equiv 0$（如用 Assignment 1 的迷你模型做 GSM8K），训练将永远停滞在零梯度死锁中。
2. **贪心解码会导致组内轨迹 100% 坍缩克隆，优势值恒为零**：
   - 当 `temperature = 0.0` 时，策略退化为确定性函数 $y_t = \arg\max_v \pi_\theta(v \mid x, y_{<t})$。对同一提示词 $x^{(i)}$ 重复采样 $G = 8$ 次，吐出的 8 条回答将一字不差地完全相同（要么 8 条全对，要么 8 条全错），导致组内标准差 $\operatorname{std}_i \equiv 0$、分子 $r^{(i,j)} - \mu_i \equiv 0$，整个批次无法产生任何有效策略梯度！
   - 官方在 Section 3.4 基线评测阶段就强制规定 `temperature = 1.0, top_p = 1.0, max_tokens = 512`，正是为了**在与后续 On-Policy GRPO 采样分布完全一致的未裁剪真实策略分布 $\pi_{\theta_0}(\cdot \mid x)$ 下，测量初始期望奖励 $J_{\theta_0}$**，确保 RL 训练第 0 步的验证集起点与本篇基线报告严格可比。

### 本章小结

- **范式分野**：预训练通过离线语料上的负对数似然最小化追求知识广度覆盖（Coverage）；后训练推理 RL 则在无标准思维链监督的条件下，通过在线采样与规则判卷器（Verifier）直接最大化模型在下游任务上的期望准确率 $J_\theta$（Precision）。
- **测试床契约**：2026 春季版采用经 4 万亿词元深度训练的全开源 `allenai/OLMo-2-0425-1B`（BF16 仅 ~3GB）搭配 `GSM8K` 小学数学应用题（7,473 训练 / 1,319 测试，标答位于 `####` 之后），兼顾单机双卡轻量运行与显著的 RL 演化可观测性。
- **适用边界**：二值结果稀疏奖励要求题库具备客观可自动核验的终局答案（数学、代码、形式逻辑），且初始策略搭配相应提示词必须在部分题目上具备非零命中率（$p > 0$）。

---

## 二、实验室 5 节点 RTX 3090 Slurm 集群环境、大盘缓存与 vLLM + FlashAttention-2 排障指南

在动手调用 `VLLMServer` 之前，我们先针对实验室 **5 节点 `12×RTX 3090 (24GB)` Slurm 集群**（`node1`、`node2`、`node4`、`node5` 各配 `2×RTX 3090`，`node3` 配 `4×RTX 3090`，节点间千兆以太网互联，挂载 `/data1/` 14TB 大容量存储）完成一套零隐患的工程部署。

### 2.1 OLMo-2-0425-1B 显存账本核算与实验室节点分配最优解

先算一笔精确的显存账，你会惊喜地发现 **`OLMo-2-0425-1B` 简直是为实验室 `24GB` 显存的 RTX 3090 量身定制的**：

| 运行阶段 | GPU 角色分配 | 显存占用明细（`bfloat16` 精度） | 峰值显存估算 | 实验室 Slurm 推荐申请资源 |
| :--- | :--- | :--- | :---: | :--- |
| **本篇 `A5-01`（基线评测）** | **单卡独立推理**（`GPU 0` 运行 `VLLMServer`） | 模型权重 `~2.96 GB` + CUDA Graph 捕获 `~0.8 GB` + PagedAttention KV Cache 预分配（按 `gpu_memory_utilization=0.85` 计约 `16.6 GB`，可并发容纳数百条 `512` 长度序列！） | `~20.4 GB / 24 GB` | 任意空闲节点申请 **1 张卡**：`srun --gres=gpu:1 -c 8 --mem=32G` |
| **下篇 `A5-02`（GRPO 训练）** | **双卡解耦架构**：`GPU 0` 跑 HF 训练，`GPU 1` 跑 `VLLMServer` | **`GPU 0`（训练卡）**：权重 `3.0 GB` + 梯度 `3.0 GB` + FP32 AdamW 状态 `11.9 GB` + 微批激活值（FA2 下 `micro_batch=4, seq=1024` 约 `2.5 GB`）$\approx 20.4\text{ GB}$<br>**`GPU 1`（采样卡）**：`VLLMServer`（设 `gpu_memory_utilization=0.80` 预留 NCCL 同步缓冲）$\approx 19.5\text{ GB}$ | 双卡均稳控在 `20.5 GB` 以内 | 任意双卡节点（`node1/2/4/5` 或 `node3`）申请 **同机 2 张卡**：`srun -N 1 --gres=gpu:2 -c 16 --mem=64G` |

> [!important] 为什么在实验室集群中严禁跨节点拆分训练卡与 vLLM 采样卡？
> 在下一篇 `A5-02` 中，每个 GRPO Step 开始前训练卡都需要通过 NCCL `sync_policy_weights` 将最新的 `~2.96 GB` BF16 策略权重广播给 `VLLMServer`。如果在**同一台物理节点内**（例如 `node1` 的两张 RTX 3090 之间走 PCIe 3.0/4.0 x16），同步 `2.96 GB` 权重仅耗时 **`0.15–0.25 秒`**；而如果跨两个物理节点走实验室的**千兆以太网（1GbE，`125 MB/s`）**，仅同步一次权重就要卡死 **`24 秒以上`**！因此申请双卡时务必显式加上 **`-N 1`** 锁定单节点内双卡。

---

### 2.2 14TB 大盘 `HF_HOME` 缓存重定向与高速镜像离线预拉取

集群登录节点与计算节点最常见的两类事故是：(1) HuggingFace 默认把数 GB 的 `safetensors` 写进 `~/.cache/huggingface` 撑爆个人 `$HOME` 配额；(2) Slurm 计算节点无外网权限或直连 `huggingface.co` 超时导致 `vllm serve` 卡在 `Waiting for application startup` 直至 600 秒超时崩溃。

请在实验室登录节点一次性执行以下标准化目录初始化与模型预拉取流程：

```bash
# 1. 在 14TB 大盘 /workspace 下建立 Assignment 5 专属缓存与实验输出目录
mkdir -p /workspace/hf_cache /workspace/cs336_a5/outputs

# 2. 将环境变量写入 shell 配置（或在每次 Slurm 脚本头部显式导出）
export HF_HOME=/workspace/hf_cache
export HF_ENDPOINT=https://hf-mirror.com   # 国内高速镜像；若配了实验室 HTTP 代理也可改配 https_proxy

# 3. 在有网节点一次性把 allenai/OLMo-2-0425-1B 完整权重与分词器预下载至 /workspace/hf_cache
uv run hf download allenai/OLMo-2-0425-1B \
  --local-dir /workspace/hf_cache/models/OLMo-2-0425-1B

# 4. 核验预下载完整性（确认 config.json、tokenizer.json 与 model*.safetensors 均已落盘，总计约 3.0 GB）
ls -lh /workspace/hf_cache/models/OLMo-2-0425-1B
```

一旦模型完整落盘至 `/workspace/hf_cache/models/OLMo-2-0425-1B`，你在代码和 `VLLMServer` 中既可以直接把 `model_id` 设为该本地绝对路径 `"/workspace/hf_cache/models/OLMo-2-0425-1B"`，也可以在保留 `model_id="allenai/OLMo-2-0425-1B"`（利用 HF Hub 缓存目录）的同时在 Slurm 作业中开启 **`export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`**，彻底免疫任何网络抖动！

---

### 2.3 RTX 3090（Ampere `sm_86`）上 `uv` + `vLLM` + `flash-attn` 环境排障清单

RTX 3090 基于 NVIDIA **Ampere 架构（Compute Capability `8.6`，即 `sm_86`）**，原生支持硬件级 **`bfloat16` Tensor Core** 与 **FlashAttention-2**，这使我们无需任何精度降级即可 100% 运行官方 starter code。但在使用 `uv` 构建包含 `vllm` 与 `flash-attn` 的环境时，请对照以下清单逐项避坑：

> [!warning] RTX 3090 (`sm_86`) 部署 `vLLM` 与 `flash-attn` 的 5 大高频故障排障表
> 1. **`transformers` 版本过旧报 `KeyError: 'olmo2'`**：`OLMo-2` 架构自 **`transformers >= 4.48.0`** 起才获得官方原生支持（见 HuggingFace Model Card 底部说明）。执行 `uv run python -c "import transformers; print(transformers.__version__)"` 确认版本不低于 `4.48.0`。
> 2. **`flash-attn` 源码编译打满登录节点 CPU 或报 `No module named 'torch'`**：`flash-attn` 构建时默认禁用隔离且会拉起所有 CPU 线程编译数十个 CUDA 架构，极易把登录节点内存吃光被系统 `OOM Killer` 强杀。正确命令是限定 `sm_86` 单一架构与并发编译核数：
>    `TORCH_CUDA_ARCH_LIST="8.6" MAX_JOBS=8 uv sync --no-build-isolation`（或先 `uv sync --no-install-package flash-attn` 装好 `torch`，再装预编译 wheel / 限核安装 `flash-attn`）。
> 3. **PyTorch 与 vLLM 的 CUDA 次版本符号冲突（`undefined symbol: __nvJitLink...`）**：`vllm` 对底层 `torch` 版本绑定极严。切勿在 `uv sync` 之后手动 `pip install` 另一个版本的 `torch`；始终以官方仓库锁定的 `uv.lock` 为准。
> 4. **多用户共享 Slurm 节点时的 `127.0.0.1:8000` 端口抢占灾难**：如果同组同学也在 `node3` 的另一张卡上跑 `VLLMServer` 且默认都监听 `port=8000`，后启动的脚本要么端口绑定失败，要么（如果在代码里调用了杀端口残留逻辑，或设了 `launch_server=False`）**直接把请求发进了别人的 vLLM 进程里**！在共享节点上请务必把端口号设为与个人 UID 或 `SLURM_JOB_ID` 绑定的专属端口，例如 `PORT=$((8000 + (${SLURM_JOB_ID:-0} % 1000)))`。
> 5. **残留孤儿 `vllm serve` 进程占死 20GB 显存**：当评测脚本中途抛异常退出且未进入 `finally: server.stop()` 时，后台子进程 `vllm serve` 可能变成孤儿进程继续霸占显卡。每次重跑或释放交互式节点前，养成用 `ps -ef | grep "vllm" | grep "$USER"` 检查并清理自身残留进程的习惯。

为了方便你在正式跑 `1,319` 题全量评测前用 **30 秒**验证集群节点软硬件全链路就绪，下面提供一套默认收起的自检提示与一键冒烟脚本。

> [!tip]- 卡壳点我：实验室 RTX 3090 节点全链路冒烟自检四步法
> 1. **检查 GPU 架构与 BF16 支持**：验证 `torch.cuda.is_available()`、`torch.cuda.get_device_capability(0) == (8, 6)` 且 `torch.cuda.is_bf16_supported()` 为 `True`。
> 2. **检查 FlashAttention-2 加载 OLMo-2-0425-1B**：调用官方 `cs336_alignment/checkpoint.py` 中的 `get_model_and_tokenizer(model_path, device="cuda:0")`，确认 `attn_implementation="flash_attention_2"` 不报算子缺失，且加载后 `torch.cuda.memory_allocated(0)` 约为 `2.9–3.1 GB`。
> 3. **检查 `VLLMServer` 单题闭环**：释放测试模型显存后，实例化 `VLLMServer(model_id=..., gpu=0, port=..., gpu_memory_utilization=0.85)`，调用 `.start()` 等待 `/health` 就绪，发送 1 条套用了 `r1_zero.prompt` 的测试题并传入 `stop=["</answer>"], include_stop_str_in_output=True`，检查返回的 `VLLMCompletion.text` 末尾是否保留了完整的 `"</answer>"`。
> 4. **检查 `drgrpo_grader` 符号匹配**：用 `r1_zero_reward_fn("<think> 48/2=24, 48+24=72 </think> <answer> 72 </answer>", "72")` 断言返回 `{"format_reward": 1.0, "answer_reward": 1.0, "reward": 1.0}`。

> [!example]- 对照点我：集群节点 30 秒环境与 `VLLMServer` 冒烟验证脚本（`scripts/verify_a5_cluster_env.py`）
> 在申请到单卡计算节点（如 `srun -w node1 --gres=gpu:1 -c 8 --mem=32G --pty bash`）后运行以下脚本，四项全绿即可放心开展后续全量实验：
>
> ```python
> # 文件路径：scripts/verify_a5_cluster_env.py
> from __future__ import annotations
>
> import gc
> import os
> import random
> import torch
> from transformers import AutoModelForCausalLM, AutoTokenizer
>
> from cs336_alignment.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn
> from cs336_alignment.vllm_utils import VLLMServer
>
>
> def main() -> None:
>     model_path = os.environ.get(
>         "OLMO2_MODEL_PATH",
>         "/workspace/hf_cache/models/OLMo-2-0425-1B",
>     )
>     if not os.path.isdir(model_path):
>         model_path = "allenai/OLMo-2-0425-1B"
>
>     # 1. CUDA & RTX 3090 (sm_86) 硬件能力核验
>     assert torch.cuda.is_available(), "未检测到可用 CUDA GPU，请确认已在 srun/sbatch 计算节点上执行！"
>     dev_name = torch.cuda.get_device_name(0)
>     cap = torch.cuda.get_device_capability(0)
>     total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
>     print(f"[1/4] GPU 硬件就绪: {dev_name} | Compute Capability={cap} | VRAM={total_gb:.2f} GiB | BF16={torch.cuda.is_bf16_supported()}")
>
>     # 2. HuggingFace + FlashAttention-2 加载测试
>     model = AutoModelForCausalLM.from_pretrained(
>         model_path,
>         torch_dtype=torch.bfloat16,
>         attn_implementation="flash_attention_2",
>         device_map="cuda:0",
>     )
>     tokenizer = AutoTokenizer.from_pretrained(model_path)
>     alloc_gb = torch.cuda.memory_allocated(0) / (1024**3)
>     print(f"[2/4] HF + FlashAttention-2 加载成功: vocab_size={len(tokenizer)}, 静态权重显存={alloc_gb:.2f} GiB")
>     del model
>     gc.collect()
>     torch.cuda.empty_cache()
>
>     # 3. drgrpo_grader 判卷器自检
>     r1_res = r1_zero_reward_fn("<think> 48/2=24; 48+24=72 </think> <answer> 72 </answer>", "72")
>     qo_res = question_only_reward_fn("Therefore the total is \\boxed{1/2}.", "0.5")
>     assert r1_res["reward"] == 1.0 and qo_res["reward"] == 1.0, f"判卷器异常: {r1_res}, {qo_res}"
>     print(f"[3/4] drgrpo_grader 符号等价核验通过: r1={r1_res}, qo(1/2 == 0.5)={qo_res}")
>
>     # 4. VLLMServer 进程拉起与停止符保留契约自检
>     port = int(os.environ.get("VLLM_PORT", 8100 + random.randint(1, 799)))
>     server = VLLMServer(
>         model_id=model_path,
>         gpu=0,
>         port=port,
>         seed=42,
>         gpu_memory_utilization=0.85,
>     )
>     try:
>         server.start()
>         test_prompt = (
>             "A conversation between User and Assistant. The User asks a question, and the Assistant solves it. "
>             "The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. "
>             "The reasoning process is enclosed within <think> </think> and the answer is enclosed within <answer> </answer> "
>             "tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\n"
>             "User: If there are 3 apples and you buy 2 more, how many apples do you have?\n"
>             "Assistant: <think>"
>         )
>         sampling_params = {
>             "temperature": 1.0,
>             "top_p": 1.0,
>             "max_tokens": 128,
>             "n": 1,
>             "seed": 42,
>             "stop": ["</answer>"],
>             "include_stop_str_in_output": True,
>         }
>         completions = server.generate_completions([test_prompt], sampling_params=sampling_params)
>         comp = completions[0]
>         print(f"[4/4] VLLMServer 推理成功 (port={port}, tokens={len(comp.token_ids)}, finish={comp.finish_reason}):\n      {comp.text!r}")
>     finally:
>         if hasattr(server, "stop"):
>             server.stop()
>
>
> if __name__ == "__main__":
>     main()
> ```
>
> 配套实验室单卡 Slurm 交互验证一行命令：
>
> ```bash
> srun -w node1 --gres=gpu:1 -c 8 --mem=32G \
>   env HF_HOME=/workspace/hf_cache HF_HUB_OFFLINE=1 \
>   uv run python scripts/verify_a5_cluster_env.py
> ```

---
## 三、VLLMServer 推理服务封装、三种提示词范式与 drgrpo_grader 符号判卷器深度拆解（Section 3.1–3.3）

在强化学习闭环中，推理采样（Rollout Generation）往往占据整个训练墙钟时间的 **60%–80%**。如果我们直接沿用 Assignment 1 里手写的朴素自回归 `decode()` 循环，甚至直接调用 HuggingFace 的 `model.generate()`，在面对每步数百条不等长思维链采样时都会遭遇严重的性能雪崩。因此，官方在 `Section 3.1–3.3` 为我们配备了工业级推理引擎 **vLLM**、三套经典提示词模板以及来自前沿推理 RL 研究的高召回符号数学判卷器。动手写评测脚本前，必须把这三大基础设施的字节级契约摸透。

### 3.1 vLLM PagedAttention 显存机制与 VLLMServer / VLLMCompletion 接口契约（Section 3.1）

为什么高并发不等长推理非用 **vLLM**（Kwon et al., SOSP 2023）不可？症结在于自回归解码阶段的 **KV Cache 动态显存碎片问题**：
- 在传统推理系统中，为了存放一条最大可能生成 `max_tokens = 512`（总上下文比如 `2048`）请求的 Key/Value 历史张量，系统必须在请求刚到达时就按**最大理论长度一次性预分配一整块连续物理显存**。然而真实数学题有的 60 个词元就遇到了 `</answer>` 提前结束，有的写到 480 个词元才收尾——这导致传统方案中高达 **60%–80% 的预留 KV 显存处于空置浪费（Internal & External Fragmentation）**，并发 Batch Size 被死死卡住。
- **PagedAttention（分页注意力）** 借鉴了操作系统经典的**虚拟内存与分页管理（Virtual Memory & Paging）**思想：将每条请求的逻辑 KV Cache 切分为固定大小（如每块 `16` 个 Tokens）的物理 KV Block，按需动态申请、非连续存放，并通过一张轻量级 Block Table 映射寻址。这不仅把 KV Cache 显存浪费率压到了 **`4%` 以内**，还天然解锁了两项对本作业至关重要的加速大杀器：
  1. **连续批处理（Continuous Batching）**：批次中任何一条题目一旦吐出 `</answer>` 终止，其占用的物理 KV 页立刻回收，下一道待测题目无缝插队进同一个 GPU 迭代步，彻底消灭长尾短板等待；
  2. **自动前缀缓存（Automatic Prefix Caching, APC）**：当我们在 `r1_zero_three_shot` 模式下评测 `1,319` 道题目时，所有请求开头长达 `~1,400` 字符的 System 指令与 3 道示范题（Few-shot Demonstrations）是 **100% 字节级共享前缀**！vLLM 只需在首批次计算一次这些物理 KV 页，后续上千道题直接复用同一组只读物理块（实测前缀缓存命中率高达 **`57.7%`**），Prefill 耗时直接腰斩！

![vLLM原论文PagedAttention消除KV缓存显存碎片并实现2至4倍服务吞吐跃升](assets/A5-01-vLLM基线与评测/vllm_paged_attention_kv_cache_paper.png)

来源时间：[00:01:25–00:02:05](https://www.bilibili.com/video/BV1gsxm6QE3s?p=2&t=85) — 读图要点：论文 Figure 1 左图展示了 A100 40GB 上服务 13B 模型时，静态权重占 65%，而动态伸缩的红色 KV Cache 占据了超过 30% 的决定性显存池；右上曲线与右下吞吐图对比表明，vLLM 平滑了 KV 显存随并发请求数的增长斜率，在同延迟水平下将并发 Batch Size 与每秒输出词元吞吐率（Tokens/s）提升了 2–4 倍。

官方仓库在 `cs336_alignment/vllm_utils.py` 中围绕 vLLM 的 OpenAI 兼容 HTTP 服务封装了极简清晰的客户端/服务端一体类 `VLLMServer` 与返回值数据类 `VLLMCompletion`（官方 PDF 第 4–5 页与第 16 页）：

```python
@dataclass
class VLLMCompletion:
    text: str                    # 模型生成的纯回答字符串（不含输入 prompt！）
    token_ids: list[int]         # 生成部分对应的词元 ID 序列，len(token_ids) 即实际生成长度 L
    finish_reason: str | None    # "stop"（遇 EOS 或自定义 stop 串正常结束）| "length"（撞上 max_tokens 被强行截断）


@dataclass
class VLLMServer:
    model_id: str                           # HF 模型名 "allenai/OLMo-2-0425-1B" 或本地权重目录路径
    gpu: int = 0                            # 绑定显卡序号（通过子进程 CUDA_VISIBLE_DEVICES 隔离）
    seed: int = 0                           # 随机种子
    gpu_memory_utilization: float = 0.9     # vLLM 预占该卡总显存的比例上限（24GB * 0.9 ≈ 21.6 GB）

    def start(self) -> None: ...
    def generate_completions(
        self,
        prompts: list[str],
        sampling_params: dict,
        batch_size: int | None = None,
    ) -> list[VLLMCompletion]: ...

    # 以下两个跨卡同步接口将在下一篇 A5-02（Section 4.2.2）双卡 GRPO 循环中启用：
    def init_weight_sync(self, policy_device: str): ...
    def sync_policy_weights(self, policy: torch.nn.Module) -> None: ...
```

![vllm_utils.py中VLLMCompletion与VLLMServer的核心字段、服务拉起与请求契约](assets/A5-01-vLLM基线与评测/vllm_server_and_completion_interface.png)

来源时间：[00:03:25–00:03:58](https://www.bilibili.com/video/BV1gsxm6QE3s?p=2&t=205) — 读图要点：右侧 VS Code 源码清晰注释了 `VLLMCompletion` 三大字段的工程语义（尤其是 `finish_reason` 区分 `"stop"` 正常收尾与 `"length"` 触顶截断），以及 `VLLMServer` 支持 `launch_server=True`（脚本自动在后台拉起并托管 `vllm serve` 子进程、轮询 `/health` 就绪）与 `launch_server=False`（复用外部已常驻的 vLLM 实例或 SSH 隧道端口）两种灵活模式。

调用 `VLLMServer` 时请牢记以下三项关键系统契约：
1. **输入与输出的严格顺序保序性**：`generate_completions(prompts, sampling_params, batch_size)` 内部无论按多大的 `batch_size` 分块发送 HTTP `POST /v1/completions` 请求，返回的 `list[VLLMCompletion]`（当 `sampling_params["n"] == 1` 时）都**严格与输入 `prompts` 的下标一一对应**；若后续跑 GRPO 设 `n = G > 1`，则每条输入提示词会按序展开为连续 $G$ 个 `VLLMCompletion` 元素（总长度 `len(prompts) * G`）。
2. **`gpu_memory_utilization` 在 RTX 3090 (24GB) 上的安全水位建议**：官方默认值 `0.9` 在独占整张干净显卡做本篇推理评测时完全没问题；但如果该卡上有桌面进程/监控探针占用了 1–2 GB 显存，或者在下一篇 `A5-02` 开启 NCCL `init_weight_sync` 跨卡广播缓冲时，`0.9` 偶发会在启动预检时报 `Free memory on device is less than desired GPU memory utilization`。**在实验室 24GB 3090 上推荐统一设为 `0.85`（或双卡 RL 时设为 `0.80`）**：对仅 `3 GB` 权重的 `OLMo-2-0425-1B` 而言，`0.80` 依然留出了超过 `15 GB` 的奢侈 KV Cache 空间！
3. **预埋伏笔——为什么 `sync_policy_weights` 必须清空 Prefix Cache？** 观察下图右侧第 84 行注释：当下一篇 `A5-02` 在训练步更新了策略权重并同步给 vLLM 后，`sync_policy_weights` 内部除了拷贝张量外，**还会显式重置 vLLM 的 Prefix Cache**——因为旧的 KV Cache 是由旧参数 $\theta_{k-1}$ 算出的激活投影，一旦模型权重更新为 $\theta_k$，哪怕提示词前缀一字未改，其对应的 Key/Value 向量也已经发生数学变化，若不清空缓存就会造成严重的隐式离策略（Off-Policy）污染！

![r1_zero停止符参数代码契约与VLLMServer跨卡NCCL权重同步及缓存清理源码](assets/A5-01-vLLM基线与评测/r1_zero_stop_string_and_weight_sync_api.png)

来源时间：[00:01:02–00:01:40](https://www.bilibili.com/video/BV1gsxm6QE3s?p=3&t=62) — 读图要点：左侧文档高亮了 `r1_zero` 系列提示词必配的两行停止串采样参数 `stop=["</answer>"]` 与 `include_stop_str_in_output=True`；右侧源码第 78–107 行完整呈现了 `init_weight_sync`、`sync_policy_weights`（含清理旧 Prefix Cache）与 `generate_completions` 的参数要求。

---

### 3.2 三种提示词工程范式对比：question_only、Zero-shot r1_zero 与 3-shot CoT（Section 3.2）

未经指令微调（SFT）的预训练基座模型本质上是一台**超级上下文续写机（Document Completer）**：你喂给它什么样的文本前缀，它就会去预训练记忆库里检索最匹配该文体特征的网页类型继续往下写。官方在 `cs336_alignment/prompts/` 目录下提供了三份结构迥异的提示词模板文件，用于探测基座模型在不同上下文约束下的推理潜能：

#### 1. 零样本直接问答基线：`question_only.prompt`

位于 `cs336_alignment/prompts/question_only.prompt`，全文仅有极简的一行：

```text
{question} Please put your final answer within \\boxed{{}}.
```

- **2026 版改动与 Python `.format()` 双花括号转义细节**：注意 2025 旧版该文件只有 `{question}`，导致根本无法从自由散文中可靠定位答案；2026 春季新版追加了 `Please put your final answer within \\boxed{{}}.`。之所以在模板里写成双反斜杠或双花括号 `{{}}`，是因为 Python 执行 `template.format(question=q)` 时会将 `{{` 与 `}}` 转义还原为单层花括号字面量 `\boxed{}`（若你在自定义模板里误写成单层 `\boxed{}`，调用 `.format()` 时会当场抛出 `IndexError: Replacement index 0 out of range for positional args tuple`！）。
- **设计意图**：测试在没有任何角色扮演框架（无 `User:` / `Assistant:`）和思维链引导时，纯 Base 模型面对一道裸数学题的本能反应。

#### 2. DeepSeek-R1-Zero 零样本思维链提示词：`r1_zero.prompt`

位于 `cs336_alignment/prompts/r1_zero.prompt`，原汁原味复刻自轰动业界的 **DeepSeek-R1-Zero 技术报告（DeepSeek-AI et al., 2025）**，也是贯穿整个 Assignment 5 后续所有强化学习训练的**默认主战提示词**：

```text
A conversation between User and Assistant. The User asks a question, and the Assistant solves it. The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. The reasoning process is enclosed within <think> </think> and the answer is enclosed within <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.
User: {question}
Assistant: <think>
```

请逐字品味这段看似朴素实则精妙绝伦的三层工程巧思：
1. **无偏好中立格式契约**：正如 DeepSeek-R1 论文所强调，该模板刻意**不规定**模型在 `<think>` 内部必须用分点列表、方程还是自我反问，只规定“先在 `<think> </think>` 内思考、再在 `<answer> </answer>` 内给出最终符号答案”，最大化保护 RL 阶段的自然探索空间。
2. **末尾预置半开标签 `Assistant: <think>`（Prefix Pre-filling）**：这是驯服未对齐 Base 模型最关键的一笔！如果我们只写到 `Assistant:` 就停下，Base 模型有很大概率不输出 `<think>`，或者模仿论坛口吻先寒暄一句 `"Sure! Let me help you..."` 导致格式解析直接零分。而在提示词末尾**直接硬编码塞入开标签 `Assistant: <think>`**，模型生成出的第 1 个词元就已经身处 `<think>` 标签内部，顺理成章地直接进入内心推演，最后只需模型自己闭合 `</think> <answer> ... </answer>` 即可！
3. **`</answer>` 的一箭双雕作用**：一方面为下游判卷函数提供了零歧义的字符串切分锚点；另一方面充当 **vLLM 解码提前终止信号（Stop String）**，一旦模型吐出 `</answer>` 立即截断生成，既节省了宝贵的采样算力，又彻底封死了 Base 模型答完题后继续在后面自言自语编造 `User: Next question...` 的画蛇添足行为！

#### 3. 三样本上下文示范提示词：`r1_zero_three_shot_gsm8k.prompt`

位于 `cs336_alignment/prompts/r1_zero_three_shot_gsm8k.prompt`，在 `r1_zero.prompt` 的系统说明与真实待测问题 `User: {question}` 之间，插入了取自 Allen AI **OLMES 评测套件**的 3 组完整问答示范（Few-shot In-Context Learning）：

```text
A conversation between User and Assistant. The User asks a question, and the Assistant solves it. ...
User: There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?
Assistant: <think> There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. The answer is 6. </think> <answer> 6 </answer>
User: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?
Assistant: <think> There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. The answer is 5. </think> <answer> 5 </answer>
User: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?
Assistant: <think> Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. The answer is 39. </think> <answer> 39 </answer>
User: {question}
Assistant: <think>
```

（注：各大开源基座模型官方技术报告如 `OLMo-2-0425-1B` Model Card 上汇报的 GSM8K 分数通常采用 **8-shot CoT** 评测；本作业提供精简的 **3-shot** 版本，足以清晰展示上下文示范对格式遵循率与推理链质量的剧烈重塑效应。）

![Zero-shot与3-shot两套R1-Zero提示词模板源码结构与OLMES少样本示范对比](assets/A5-01-vLLM基线与评测/r1_zero_zero_shot_vs_three_shot_templates.png)

来源时间：[00:05:45–00:06:20](https://www.bilibili.com/video/BV1gsxm6QE3s?p=2&t=345) — 读图要点：右侧上下并排展示了 `r1_zero`（零样本）与 `r1_zero_three_shot`（三样本）的实际文本结构——二者共享完全一致的 System 引导头与末尾 `Assistant: <think>` 触发前缀，唯一区别是后者在真题前插入了三组严格遵循 `</think> <answer> 纯数字 </answer>` 规范的示范对。

把 `GSM8K` 测试集第 0 题（*“Janet's ducks lay 16 eggs per day...”*）同时填入三份模板，直观对比它们的实际输入形态与字符规模（见下图）：`question_only` 仅 `327` 字符（1 行），`r1_zero` 为 `719` 字符（3 行），而 `r1_zero_three_shot` 扩展至 `1,645` 字符（9 行）。

![同一道GSM8K真题套用三种提示词模板后的实际输入文本与字符长度实测对比](assets/A5-01-vLLM基线与评测/three_prompts_assembled_length_comparison.png)

来源时间：[00:06:35–00:07:01](https://www.bilibili.com/video/BV1gsxm6QE3s?p=2&t=395) — 读图要点：右下 Jupyter 输出窗口实测打印了第 0 题在三种模式下的组装结果；请特别留意 `r1_zero` 与 `r1_zero_three_shot` 的最后一行均停在未闭合的 `Assistant: <think>`（无尾随换行符），等待模型紧接着吐出思维链正文。

---

### 3.3 drgrpo_grader 符号数学判卷器源码拆解与防奖励黑客（Anti-Reward-Hacking）机制（Section 3.3）

模型生成回答字符串 `response` 后，如何既快又准地判定它与标准答案 `ground_truth` 在数学上等价？例如真值是 `"0.5"`，模型可能输出 `<answer> 1/2 </answer>`、`<answer> \frac{1}{2} </answer>`、`<answer> $0.50 </answer>` 或 `\boxed{0.5}`；真值是 `"100000"`，模型可能输出带千分位逗号的 `"100,000"`。简单的字符串相等 `response == ground_truth` 会造成灾难性的假阴性误杀。

为此，官方在 `cs336_alignment/drgrpo_grader.py` 中直接集成了新加坡 Sea AI Lab 在名作 ***Understanding R1-Zero-Like Training: A Critical Perspective*（Dr. GRPO，Z. Liu et al., 2025）** 中打磨成熟的工业级数学答案解析与符号等价判卷器。整个模块对外暴露两个顶层奖励函数，返回值统一为包含 `"format_reward"`、`"answer_reward"` 与 `"reward"` 三个浮点数键的字典 `dict[str, float]`：

#### 1. `r1_zero_reward_fn(response, ground_truth, fast=True)` 源码逐行解剖

打开 `cs336_alignment/drgrpo_grader.py` 第 1007–1053 行，其核心判定流水线一针见血：

```python
def r1_zero_reward_fn(response, ground_truth, fast=True):
    # 1. 极其严格的格式门禁：必须同时出现精确子串 "</think> <answer>"（中间恰好一个空格！）与 "</answer>"
    if "</think> <answer>" in response and "</answer>" in response:
        # 2. 抽取最后一个 <answer> 与 </answer> 之间的答案载荷
        model_answer = response.split("<answer>")[-1].replace("</answer>", "")
        # 3. 容错剥壳：尽管模板没要求 \boxed，若模型自己多包了一层 \boxed{...}，先剥离出框内表达式
        if "\\boxed" in model_answer:
            model_answer = extract_answer(model_answer)
            if model_answer is None:  # 花括号未闭合导致提取失败
                return {"format_reward": 1.0, "answer_reward": 0.0, "reward": 0.0}
        # 4. 调用多级符号等价判卷核心 grade(model_answer, ground_truth, fast)
        ...
        if is_correct:
            return {"format_reward": 1.0, "answer_reward": 1.0, "reward": 1.0}
        else:
            # 格式全对但答案算错：总奖励 reward 严禁给部分分，防止 Reward Hacking！
            return {"format_reward": 1.0, "answer_reward": 0.0, "reward": 0.0}
    else:
        # 格式未命中：不再尝试去正文里大海捞针捞数字，三项奖励全部归零！
        return {"format_reward": 0.0, "answer_reward": 0.0, "reward": 0.0}
```

![drgrpo_grader.py中r1_zero_reward_fn源码逐行逻辑与防Reward_Hacking零部分分设计](assets/A5-01-vLLM基线与评测/r1_zero_reward_fn_anti_hacking_code.png)

来源时间：[00:08:05–00:09:05](https://www.bilibili.com/video/BV1gsxm6QE3s?p=2&t=485) — 读图要点：右侧源码第 1098–1135 行清晰暴露了三个决定实验成败的细节——(1) 第 1098 行硬匹配 `"</think> <answer>" in response`（标签之间必须是一个半角空格，若是换行符 `</think>\n<answer>` 或标签内多了空格 `</ think>` 均会直接跌入底部 `Unformatted` 分支归零！）；(2) 第 1100 行取 `.split("<answer>")[-1]` 防御模型在 `<think>` 思考草稿中提前提及过 `<answer>` 字样；(3) 第 1126 行明确注释 `no format reward to avoid hacking`。

#### 2. `question_only_reward_fn(response, ground_truth, fast=True)` 与底层三级等价级联

- **`question_only_reward_fn`**：不检查 `<think>` 或 `<answer>` 标签，直接调用基于**左右花括号栈深度匹配**的 `last_boxed_only_string(response)` 定位回答中**最后一个** `\boxed{...}`（或 `\fbox{...}`）。若全文未检测到合法闭合的 `\boxed{...}`，直接返回全 `0.0`；若提取出框内字符串，则同样送入 `grade()` 比对。
- **底层 `grade(model_answer, gt_answer, fast=True)` 的三级数学归一化级联**：
  1. **第一级 `grade_answer_mathd`（Hendrycks MATH 快速字符串规约）**：剥离 `\text{...}`、单位词（`dollars`、`miles`、`hours` 等上百种量词）、货币与百分号（`\$`、`\%`）、千分位逗号（`100,000` $\to$ `100000`），并将小数 `0.5` 与斜杠分数 `1/2` 统一规约为标准 LaTeX 分数 `\frac{1}{2}` 后做精确字符串比对；
  2. **第二级 `grade_answer_sympy`（SymPy 符号代数化简）**：若字符串不直接相等，在安全白名单（未知字母数 $\le 2$、无病态多重指数 `^` 防止 SymPy 卡死）内构造差值表达式 `(gt_norm) - (given_norm)`，调用 `sympy.simplify()` 检验代数差是否恒等于 `0`（注意：若标答与预测均为分数形式，要求预测分数必须已约分至最简；若标答为纯整数，则拒绝非整数近似匹配）；
  3. **第三级 `is_latex_equal`（仅当 `fast=False` 时启用）**：在 1 秒 `SIGALRM` 超时保护下调用 HuggingFace `math_verify` AST 解析器做深度兜底（默认 `fast=True` 已足够覆盖 GSM8K 99.9% 以上的数值与分数等价场景，且速度极快、线程安全）。

为了彻底吃透这两个判卷函数对不同输出形态的边界行为，我们对照视频 P2 末尾构造的 **7 组典型测试矩阵**（设金标准 `ground_truth = "18"`）逐行核验：

![七组边界测试用例在r1_zero_reward_fn与question_only_reward_fn下的得分对照表](assets/A5-01-vLLM基线与评测/drgrpo_grader_edge_cases_matrix.png)

来源时间：[00:09:26–00:10:06](https://www.bilibili.com/video/BV1gsxm6QE3s?p=2&t=566) — 读图要点：右侧代码块一次性测试了 7 种高频输出变体（以 `(format_reward, answer_reward)` 展示），直观验证了两套判卷器“各认各的专属标记”——哪怕模型清清楚楚写出了 `"The answer is 18."` 或孤立的 `"18"`，只要没按契约包裹进 `</think> <answer> ... </answer>` 或 `\boxed{...}`，两套判卷器都会毫不留情地打出 `(0, 0)`！

> [!important] 核心机制深挖：为什么本作业坚决不给“格式对但答案错”的回答发部分奖励（Partial Credit）？
> 初学者在设计 RL 奖励函数时，极易产生一种看似体贴的冲动：*“Base 模型一开始算不对题很可怜，不如只要它格式写对了（`format_reward == 1`）就先给 `0.1` 分鼓励一下，答案也算对了再给 `1.0` 分？”*
>
> 官方 PDF 第 6 页明确否决了这一做法——在本作业中 **`reward` 恒等于 `answer_reward`，`format_reward` 仅用于日志监控，绝不计入总奖励**。原因在于强化学习的策略极其擅长寻找**最小阻力路径（Reward Hacking / 奖励黑客）**：
> - 在训练初期，认真写 150 个词元的复杂多步推导可能只有 `1%` 的概率拿到 `1.0` 分（期望收益 `0.01`），且一旦中间标签写歪连保底分都没了；
> - 相反，如果模型学会在 `<think>` 后立刻敷衍一句 `<think> done. </think> <answer> 0 </answer>`（仅需 6 个词元！），它就能以 **100% 的确定性稳拿 `0.1` 分保底奖励**！在策略梯度驱动下，模型会在几十步内迅速坍缩为一台“只会秒回空壳标签骗取格式保底分、彻底放弃数学推演”的废品。只有坚持**唯结果正确论（`total_reward = answer_reward`）**，模型才会明白：模仿标签外壳本身毫无收益，标签只是让正确答案被判卷器看见的必要通道！

在进入第四章正式编写 `Problem (prompting_baselines)` 之前，请把下面这三颗曾让无数同学全盘跑出 `0.00%` 准确率的“核弹级工程陷阱”刻在脑海里：

> [!warning] 跑通 Section 3 必看的三大“全军覆没 0 分”工程陷阱
> 1. **漏设 `include_stop_str_in_output=True` 导致 `r1_zero` 全员 `format_reward = 0`**：
>    vLLM（及所有遵循 OpenAI API 规范的推理引擎）在匹配到 `stop=["</answer>"]` 时，**默认行为是把触发停止的字符串 `"</answer>"` 从返回文本末尾切除**！此时 `VLLMCompletion.text` 变成了 `" 48/2=24... </think> <answer> 72 "`（缺少闭合的 `</answer>`），送进 `r1_zero_reward_fn` 检查 `"and '</answer>' in response"` 时 **1,319 道题将 100% 被误判为格式错误 `0.0` 分**！因此，凡是给 `r1_zero` 与 `r1_zero_three_shot` 配置 `stop=["</answer>"]` 时，**必须成对绑定 `sampling_params["include_stop_str_in_output"] = True`**！
> 2. **把 `stop=["</answer>"]` 误加给 `question_only` 模式**：
>    官方 PDF 第 6 页专门加粗强调：*“Only use this stop string for the `r1_zero` and `r1_zero_three_shot` prompts, not for the `question_only` prompt.”* 对 `question_only` 而言，不仅不需要该停止符，而且评测时必须切回 `question_only_reward_fn`（查 `\boxed{}`），绝不能拿 `r1_zero_reward_fn` 去判 `question_only` 的输出！
> 3. **未剥离 GSM8K `answer` 字段前缀直接传给 `ground_truth`**：
>    再次提醒，`data/gsm8k/test.jsonl` 中的 `example["answer"]` 是整段推导 `"Natalia sold 48/2 = ... \n#### 72"`，而 `drgrpo_grader` 期望的 `ground_truth` 参数**只能是纯答案字符串 `"72"`**！若忘了执行 `gold = example["answer"].split("####")[-1].strip()`（推荐再做一次 `.replace(",", "")` 兼容极个别带千分位的金标准，尽管 `drgrpo_grader` 内部也会去逗号），所有题目的 `answer_reward` 将全军覆没归零！

---
## 四、Problem (prompting_baselines)：OLMo-2-0425-1B 在 GSM8K 上的三路基线评测、假阴性审计与行为归因实战（Section 3.4，5 分）

打通了 `VLLMServer`、三套提示词模板与 `drgrpo_grader` 判卷器之后，我们正式迎来了 Assignment 5 的第一道计分实战大题——**`Problem (prompting_baselines): Run OLMo-2-0425-1B on GSM8K`（5 分，官方 PDF 第 6–7 页）**。这道题绝非走过场的跑分练习：它既是后续所有 GRPO 训练曲线的**第 0 步零训练锚点（Zero-Step Anchor）**，更是一堂教你“永远不要只看单一平均分、必须深入打开模型原始生成分布做错误分类学审计（Error Taxonomy Audit）”的大模型科研必修课。

### 4.1 官方题面解构、采样超参契约与三分类完备性证明

我们先精确拆解官方题面规定的生成超参数与 `(a)`、`(b)` 两个子题的全部交付项（Deliverables）：

1. **强制统一的采样生成超参数（Section 3.4 Generation Hyperparameters）**：
   - **基座模型**：`allenai/OLMo-2-0425-1B`；
   - **评测数据集**：`data/gsm8k/test.jsonl`（共 **`1,319` 条**小学数学应用题）；
   - **基础采样参数**：`temperature = 1.0`、`top_p = 1.0`、最大生成长度 `max_tokens = 512`（每题采样 `n = 1` 条回答）；
   - **模式专属停止符契约**：
     - 对 `r1_zero`（`cs336_alignment/prompts/r1_zero.prompt`）与 `r1_zero_three_shot`（`cs336_alignment/prompts/r1_zero_three_shot_gsm8k.prompt`）：**必须追加** `stop = ["</answer>"]` 且 `include_stop_str_in_output = True`，并使用 `r1_zero_reward_fn` 判卷；
     - 对 `question_only`（`cs336_alignment/prompts/question_only.prompt`）：**严禁设置 `</answer>` 停止符**，并使用 `question_only_reward_fn` 判卷。
2. **子题 `(a)` 定量评测与两类假阴性人工抽检契约**：
   - 对全部三种提示词运行评测，分别统计 `1,319` 条生成结果落入以下**三大互斥完备类别**的精确样本数与比例：
     - **类别 1（格式与答案双对）**：`format_reward == 1.0` 且 `answer_reward == 1.0`；
     - **类别 2（格式正确但答案判错）**：`format_reward == 1.0` 且 `answer_reward == 0.0`；
     - **类别 3（格式错误且答案判错）**：`format_reward == 0.0` 且 `answer_reward == 0.0`。
   - **为什么不存在第四类 `(format_reward == 0.0, answer_reward == 1.0)`？** 回顾 3.3 节源码：无论是 `r1_zero_reward_fn` 还是 `question_only_reward_fn`，一旦首步格式门禁（检测 `"</think> <answer>"` + `"</answer>"` 或检测 `\boxed{...}`）未通过，函数会立即短路返回全 `0.0`，根本不会进入答案比对分支！因此对于任意合法运行，必有严格恒等式：

$$
N_{(1,1)} + N_{(1,0)} + N_{(0,0)} \equiv N_{\text{total}} = 1319
$$

式中各符号含义与量纲如下：
- $N_{(1,1)}$、$N_{(1,0)}$、$N_{(0,0)}$：分别为落入类别 1、类别 2、类别 3 的测试题条数，单位为条；
- $N_{\text{total}}$：GSM8K 测试集总题数，固定为 $1319$ 条；
- 总体准确率（Accuracy）即期望总奖励均值 $\widehat{J}_{\theta_0} = \frac{N_{(1,1)}}{N_{\text{total}}}$，总体格式遵循率（Format Rate）为 $\frac{N_{(1,1)} + N_{(1,0)}}{N_{\text{total}}}$。

   - **人工抽样审计要求**：从每种模式的**类别 2** 中观察**至少 10 条样本**，统计其中有多少条其实是**“模型算对了真实数学答案、仅仅是被解析器误判为错（Parser False Negatives）”**；接着对**类别 3** 同样抽样观察至少 10 条，统计其中有多少条属于**“推理和答案本身正确，但因未遵循标签/方框格式（或被截断）而拿了 0 分”**。
3. **子题 `(b)` 三路提示词下的基座模型行为定性刻画**：
   - 结合具体输入输出案例回答：如果只想让 Base 模型回答问题，仅提供问题本身（`question_only`）够不够？除了答题之外它还表现出哪些典型预训练遗留行为？`r1_zero`（零样本）与 `r1_zero_three_shot`（三样本）各自又是如何塑造模型输出分布与推理质量的？

![Problem_prompting_baselines题面要求与三分类汇总统计函数summarize核心实现](assets/A5-01-vLLM基线与评测/prompting_baselines_summarize_function.png)

来源时间：[00:05:40–00:06:45](https://www.bilibili.com/video/BV1gsxm6QE3s?p=3&t=340) — 读图要点：左侧完整列出了 `(a)` 与 `(b)` 的评分要点；右侧 `summarize(rows)` 函数除了统计三分类频数 `num_fmt1_ans1`、`num_fmt1_ans0`、`num_fmt0_ans0` 与 `accuracy` 外，还额外记录了两个极具诊断价值的系统指标——**平均生成长度 `average_num_tokens`** 与**触达 512 词元上限被强行腰斩的条数 `num_truncated`（即 `finish_reason == "length"`）**，这两个指标将成为我们在子题 `(b)` 中量化“词语接龙失控程度”的铁证！

---

### 4.2 实验室单卡 RTX 3090 执行拓扑与吞吐性能实测

由于 `VLLMServer` 采用标准的 HTTP Client–Server 解耦架构（底层向 `http://{host}:{port}/v1/completions` 发送 JSON 请求），在实验室 Slurm 集群上有两种推荐运行姿势：

1. **单命令全托管模式（集群首选，`launch_server=True`）**：直接在 Slurm 计算节点（如 `node1`）启动 `prompting_baselines.py`，由脚本内部的 `VLLMServer.start()` 自动拉起绑定当前分配卡的 `vllm serve` 子进程，顺序跑完 `question_only`、`r1_zero`、`r1_zero_three_shot` 三轮（共计 $3 \times 1319 = 3957$ 条请求）后在 `finally` 块中优雅销毁服务。在单张 **RTX 3090（24GB）** 上设请求分块 `batch_size = 64`（或一次性提交由 vLLM Continuous Batching 自动调度），实测全程仅需 **`2.5–4 分钟`**！
2. **常驻服务 + 反复调试模式（开发调试首选，`launch_server=False`）**：在一个终端或后台用 `vllm serve /workspace/hf_cache/models/OLMo-2-0425-1B --served-model-name allenai/OLMo-2-0425-1B --host 127.0.0.1 --port 8123 --gpu-memory-utilization 0.85` 常驻引擎（省去每次改脚本重新加载模型和捕获 CUDA Graph 的 35 秒冷启动开销），评测脚本传入 `--no-launch-server --port 8123` 秒级重跑（若在校外本机写代码，也可像视频演示那样通过 `ssh -N -L 8123:127.0.0.1:8123 <user>@<cluster>` 端口转发连入，但直接在集群计算节点内闭环运行最稳最快）。

![vLLM服务端实时处理批量HTTP补全请求的吞吐率与57.7%前缀缓存命中率日志](assets/A5-01-vLLM基线与评测/vllm_live_serving_throughput_terminal.png)

来源时间：[00:11:00–00:11:40](https://www.bilibili.com/video/BV1gsxm6QE3s?p=3&t=660) — 读图要点：右下终端日志清晰打印了 `vllm serve` 处理批量请求时的实时性能——单卡生成吞吐率超过 `106.1 tokens/s`，且在少样本/共享系统提示词场景下 `Prefix cache hit rate` 自动飙升至 `57.7%`，大幅压缩了重复前缀的注意力重计算开销。

```bash
# 实验室 Slurm 单卡一键完成三路提示词全量 1,319 题评测与自动分类审计落盘
srun -w node1 --gres=gpu:1 -c 8 --mem=32G \
  env HF_HOME=/workspace/hf_cache HF_HUB_OFFLINE=1 \
  uv run python -m cs336_alignment.prompting_baselines \
    --model-id /workspace/hf_cache/models/OLMo-2-0425-1B \
    --dataset-path data/gsm8k/test.jsonl \
    --output-dir /workspace/cs336_a5/outputs/prompting_baselines \
    --gpu-memory-utilization 0.85
```

---

### 4.3 实测数据深度剖析：三路指标跃迁、假阴性审计与预训练续写惯性

为了让你在动手前建立清晰的定量预期，我们将 `OLMo-2-0425-1B` 在 `GSM8K` 测试集（`N = 1,319`，`temperature = 1.0, top_p = 1.0, max_tokens = 512`）上的完整实测数据绘制为可视化对比图与精确账本如下：

![补充示意图：OLMo-2-0425-1B 在 GSM8K 测试集（1,319 题）三路提示词三分类分布、截断频次与平均长度对比](assets/A5-01-vLLM基线与评测/gsm8k_prompting_baselines_chart.svg)

![OLMo-2-0425-1B在GSM8K全量1319道测试题上的三路提示词实测汇总表与人工审计结论](assets/A5-01-vLLM基线与评测/gsm8k_three_modes_summary_table.png)

来源时间：[00:12:35–00:13:45](https://www.bilibili.com/video/BV1gsxm6QE3s?p=3&t=755) — 读图要点：右上 Markdown 汇总表给出了每一路提示词在 `1,319` 道测试题上的精确计数（三列相加恒等于 `1319`）：从 `question_only`（全对仅 `3` 题、`0.23%`）到零样本 `r1_zero`（格式合规暴涨至 `712` 题，但全对仅 `1` 题、`0.08%`），再到三样本 `r1_zero_three_shot`（格式合规达 `1,251` 题即 `94.84%`，全对跃升至 **`259` 题、`19.64%`**！）。

> [!note] 延伸解释：关于 `temperature = 1.0` 随机采样波动与模板末尾空白符敏感性的复现说明
> 由于官方规定使用高温随机采样 `temperature = 1.0, top_p = 1.0`，不同随机种子（以及读取 `.prompt` 文件时是否保留了文件末尾可能存在的换行符 `\n`，如 `Assistant: <think>` vs `Assistant: <think>\n`）会引起具体个位数的正常统计涨落：在多次不同种子独立复现中，`question_only` 准确率通常落在 **`0.2%–2.5%`**（约 3–30 题），零样本 `r1_zero` 准确率落在 **`0.1%–3.0%`**（格式遵循率约 **`45%–60%`**），而三样本 `r1_zero_three_shot` 准确率稳定在 **`18.5%–21.5%`**（格式遵循率 **`>93%`**）。尽管个位数随种子微调，但下文揭示的**三大核心规律与错误分类学结论 100% 跨种子恒成立**。

#### 1. 深度审计发现一：类别 2（`format=1, answer=0`）与类别 3（`format=0, answer=0`）里的“冤假错案”真相

很多同学做完统计表就匆匆收工，却忽略了子题 `(a)` 最精彩的后半问：**在被判 0 分的样本里，到底有多少是模型真算错了，有多少是判卷器“冤枉”了好答案？**

- **类别 2 审计（`format=1, answer=0`：标签/方框完全合规，但 `grade()` 判答案错）**：
  - 在 **`r1_zero_three_shot`** 模式下随机抽取 50 条类别 2 样本逐一人工核算：**误判数几乎为 `0 / 50`（`0%`）**！原因非常清晰：经过 3 组 OLMES 示例示范后，模型已经学会只在 `<answer> ... </answer>` 里干净利落地填一个纯数字或带 `\$` 的金额（如 `<answer> $20 </answer>`），而 `drgrpo_grader` 内部对 `\$`、千分位逗号、等价分数与小数的规约极其完备——**只要格式对了且里面填的是纯净答案，`drgrpo_grader` 判 0 分就说明模型确确实实在数学计算上算错了**！
  - 反观**零样本 `r1_zero`** 与 **`question_only`** 的类别 2 样本，由于缺乏少样本示范，模型即便闭合了 `<answer>...</answer>` 或 `\boxed{...}`，也偶尔会把**整句自然语言结论**塞进标签内部（例如输出 `<answer> Natalia sold 72 clips altogether. </answer>` 或 `<answer> The total is 2 bolts. </answer>`）！注意 `drgrpo_grader` 虽然能剥离 `dollars`、`feet` 等常见单位词，但**并不能从任意完整英文句子里自动抠出中间的数字**（如 `"Natalia sold 72 clips altogether."` 送入 `_normalize` 后残余大量字母，导致 `count_unknown_letters > 2` 直接判 `False`）——因此在零样本 `r1_zero` 的类别 2 中，抽检 20–50 条通常能抓到 **1–3 条（约 `5%`）“答案数值其实算对了、但因在 `<answer>` 标签内多写了完整英语句子导致解析失败”**的边界假阴性！
- **类别 3 审计（`format=0, answer=0`：连外层格式门禁都没过）**：
  - 在 **`r1_zero_three_shot`** 仅有的 `68` 条类别 3 样本中全量排查，可以揪出 **`4` 条极具代表性的“推理与答案全对、纯粹死于细微标签瑕疵”的惜败案例**（如 `id = 498, 713, 1078, 1302`，占比约 `4 / 68 ≈ 5.9%`）。请看下图抓到的经典现场 **`id = 498`**：
    - 题目真值 `gold = 40`；模型完整写出了无懈可击的四步推导：`5 * 10 = 50`、`50 + 20 = 70`、`50 + 70 = 120`、`120 / 3 = 40`，并在末尾给出了 `<answer> 40 </answer>`！
    - 为什么拿了 `0` 分？放大看闭合思考标签——模型由于分词边界抖动输出了 **`</ think> <answer> 40 </answer>`**（在 `</` 和 `think>` 中间多吐了一个空格）！还有的样本输出了换行分隔 `</think>\n<answer> 40 </answer>` 而非空格分隔 `</think> <answer>`，导致 `if "</think> <answer>" in response:` 当场失配！
  - 而在 **`question_only`** 高达 `1,100` 条类别 3 样本中，绝大部分是压根没答题在乱续写，但抽检 20–50 条也能发现少量（约 **2%–5%**）模型用纯英文写出了正确算式与结论（如 `"48 + 24 = 72 clips"`），仅仅因为彻底无视了 `Please put your final answer within \boxed{}.` 指令而未被打分器捕获。

![类别3假阴性经典现场id=498：算式与答案40全对却因闭合标签多一个空格被判零分](assets/A5-01-vLLM基线与评测/category3_whitespace_tag_bug_id498.png)

来源时间：[00:13:50–00:14:32](https://www.bilibili.com/video/BV1gsxm6QE3s?p=3&t=830) — 读图要点：右侧第 `[498]` 号样本中，模型推理链算出 `120 / 3 = 40 greek orange pies.` 与金标准 `gold=40` 分毫不差，仅仅因为闭合标签写成了带空格的 `</ think>`，触发 `r1_zero_reward_fn` 格式一票否决（`fmt=0 · ans=0`）。这一案例生动说明了为什么后续 RL 训练几步之后，仅凭消除此类微小的标签拼写抖动就能立刻收获一波显著的早期准确率抬升！

#### 2. 深度审计发现二：三种提示词如何重塑未对齐 Base 模型的生成动力学？（子题 b 核心洞察）

对比三路提示词下的具体输出与长度分布，我们可以极其清晰地刻画出未经过指令微调的基座模型 `OLMo-2-0425-1B` 的三重人格切换：

1. **`question_only` 模式——暴露赤裸的“互联网网页词语接龙惯性”（平均长度高达 `261.2` tokens，`455 / 1319 = 34.5%` 撞墙截断！）**：
   - 只给一道数学题附带一句 `Please put your final answer within \boxed{}.`，**远远不足以让 Base 模型稳定进入“答题者”角色**！
   - 因为在 4 万亿预训练网页中，“一道数学题加一句交卷提示”最常出现在**空白在线试卷、学校作业 PDF 提取文本或问答论坛帖子顶部**。于是 Base 模型忠实地启动了网页续写本能：
     - **行为 A（倒反天罡型试卷留白续写）**：如测试集第 `[3]` 题（问 James 一周跑多少米），模型直接吐出 10 个词元然后自信停笔：`"Write your answer below to the answer above"`（“请在下方写出上述问题的答案”）！
     - **行为 B（论坛灌水/客服话术续写）**：在另一道募捐计算题下，模型续写道：`"If you don't know how to answer this question, add a comment saying you need more information..."`，随后开始漫无边际地胡编与原题毫无关系的词汇（甚至凭空蹦出原题根本不存在的 `"bathroom seats"`）！
     - **行为 C（无限连环出题接龙）**：即便模型碰巧把当前题答完了，由于没有 `</answer>` 停止符约束，它也不会停下，而是紧接着自己往下编造 `"Question 2: Suppose Sarah has 5 apples..."`、`"Question 3: ..."` 一路出题答下去，直到 `455` 条样本硬生生撞上 `max_tokens = 512` 天花板被强行切断！

![question_only模式下倒反天罡的试卷续写惯性与零样本r1_zero下的读题算术幻觉案例](assets/A5-01-vLLM基线与评测/question_only_continuation_and_r1_zero_error.png)

来源时间：[00:14:50–00:16:35](https://www.bilibili.com/video/BV1gsxm6QE3s?p=3&t=890) — 读图要点：右上第 `[3]` 号样本直观记录了 `question_only` 下模型扮演“出卷老师”而非“考生”输出 `"Write your answer below to the answer above"` 的荒诞现场；右下第 `[1]` 号样本则展示了零样本 `r1_zero` 下模型虽然严格遵循了 `</think> <answer>...</answer>` 结构，却在第一步就把题干中的 `2 bolts of blue fiber` 错读成 `1 bolt`，还在 `<answer>` 标签内塞入了整句英文解释。

2. **零样本 `r1_zero` 模式——唤醒“对话角色与结构边界”，但推理逻辑与纯答案提取仍极脆弱（平均长度骤降至 `109.3` tokens，截断仅 `24` 条，格式合规率跃升至 `53.98%`）**：
   - 仅仅加上 `User: / Assistant: <think>` 角色框架与 `</answer>` 停止符，立刻产生了立竿见影的**行为收敛效应**：超过一半（`712 / 1319`）的样本主动闭合了 `</think> <answer> ... </answer>`，平均输出长度比 `question_only` 缩短了近 **60%**，无休止续写被彻底遏制（截断率从 `34.5%` 暴跌至 `1.8%`）。
   - 然而，在没有任何解题范例（0-shot）的指引下，Base 模型的思维链推理质量依然非常粗糙（准确率仅 `0.08%–2%`）：一是在 `<think>` 中频繁出现审题张冠李戴与荒谬逻辑跳跃（如上图右下把“白色纤维是蓝色的一半”胡乱解释为 `white is a stand-in for no bolts, 0 bolts`）；二是不知道 `<answer>` 内部只该放纯粹的数字，经常像写作文一样塞入一整句话导致解析折戟。
   - **连接下一篇 `A5-02` 的关键启示**：别小看零样本 `r1_zero` 这区区 `54%` 的格式命中率与微弱的非零答对概率！在下一篇 `A5-02` 运行 On-Policy GRPO 时，我们对每道训练题并行采样 $G = 8$（或 $16$）条回答——哪怕单次采样只有少量题目碰巧落入 `format=1, answer=1`，只要一个 Batch 里有若干道简单题能采样出哪怕 **1 条**全对轨迹，GRPO 就能瞬间抓住这颗非零优势种子（$A^{(i,j)} > 0$），在短短几十个训练步内把格式遵循率推上 `98%+` 并让真实推理准确率呈指数级起飞！

3. **三样本 `r1_zero_three_shot` 模式——上下文学习（ICL）实现格式与推理双跃迁，但暴露出基座模型的“最后一步算术软肋”（格式合规率高达 `94.84%`，准确率飙升至 `19.64%`，截断仅 `6` 条！）**：
   - 仅仅在前缀中塞入 3 道带完整步骤的示范题，没有更新哪怕一个梯度参数，全对题数就从 `1` 道暴增至 **`259` 道（准确率 `19.64%`）**，格式失格样本更是从 `607` 条锐减至仅 `68` 条！3 组范例同时教会了 Base 模型两件事：**“在 `<think>` 里分步拆解加减乘除数量关系”** 以及 **“在 `<answer>` 里只填干净的最终数值”**。
   - 但仔细审视那 `992` 条格式完美却答错的样本（见下图第 `[0]` 题 Janet 卖鸭蛋案例），立刻能看清 `1B` 未训练基座的能力天花板：模型完美读懂了“每天下 16 个蛋、早饭吃 3 个、做松饼用 4 个、剩下的每个卖 2 美元”，列出的推理框架 `16 - 6 = 10`、`10 * $2 = $20` 逻辑严丝合缝，却在最开头算 `3 + 4` 时一本正经地写出了 **`Every day, she eats 6 eggs (3 + 4)`**！这种“大逻辑框架已通、局部算术与多步注意力保持频频脚滑”的状态，恰恰是接下来用 **GRPO 强化学习**进行针对性打磨的最佳原材料！

![三样本r1_zero_three_shot准确率跃升至19.64%及Janet卖鸭蛋题3+4=6局部算术失误剖析](assets/A5-01-vLLM基线与评测/three_shot_reasoning_leap_and_arithmetic_slip.png)

来源时间：[00:17:06–00:18:05](https://www.bilibili.com/video/BV1gsxm6QE3s?p=3&t=1026) — 读图要点：右下第 `[0]` 题（金标准 `gold=18`）展示了三样本模式下极具代表性的“差一口气”现象——模型不仅输出了标准闭合的 `</think> <answer> $20 </answer>`，而且三步应用题建模逻辑完全正确，唯一败笔是将早饭 3 颗蛋加烘焙 4 颗蛋算成了 `6 eggs (3 + 4)`，最终得出 `$20` 与真值 `$18` 擦肩而过。

---

### 4.4 高频踩坑自检清单与三层防剧透实战交付

在独立动手编写 `cs336_alignment/prompting_baselines.py` 并撰写 `writeup.pdf` 交付答案前，请逐条核对以下 5 个高频踩坑点：

> [!warning] `Problem (prompting_baselines)` 编写与交付的 5 大高频扣分陷阱
> 1. **直接用 `Path(prompt_file).read_text().strip()` 误把模板开头或末尾有用字符裁掉，或留了多余尾随换行**：请使用 `read_text(encoding="utf-8").rstrip("\r\n")` 精确去除编辑器可能在文件最末尾自动追加的换行符，确保 `r1_zero` 系列组装完后严格以 `"Assistant: <think>"` 结尾，与官方 PDF 第 5 页框图一字不差。
> 2. **在循环切换三种模式时原地修改同一个 `sampling_params` 字典导致污染**：如果你先跑 `r1_zero` 往全局字典 `base_params` 里写入了 `base_params["stop"] = ["</answer>"]`，下一轮切到 `question_only` 时若忘了拷贝新字典（`params = dict(base_params)`），`question_only` 就会带着残留的 `stop` 参数跑，违反官方契约！
> 3. **把整个输入 `prompt + completion.text` 拼起来传给 `r1_zero_reward_fn`**：在 `r1_zero_three_shot` 模式下，输入 `prompt` 本身就已经包含了 3 组带有 `</think> <answer> 39 </answer>` 的示范题！如果你把 `prompt + completion.text` 整串传给 `r1_zero_reward_fn`，哪怕模型一个字没生成（或根本没闭合 `</answer>`），判卷器也会命中示范题里的 `</think> <answer>` 和最后一个示范答案 `"39"`，造成极其隐蔽的假格式命中！**务必只把 `completion.text`（纯生成部分）传给 `reward_fn`！**
> 4. **只打印了总指标却没把三分类原始样本落盘，导致无法回答 `(a)` 的人工抽检与 `(b)` 的案例引用**：跑一次 1,319 × 3 要几分钟，如果脚本不把每道题的 `id, question, gold, response, format_reward, answer_reward, num_tokens, finish_reason` 保存为 `.jsonl` 和可读性强的分类抽检 `.md` 文件，写 `writeup.pdf` 时你根本没法翻看那 10+ 条类别 2 与类别 3 样本！
> 5. **在 `writeup.pdf` 中漏答子题 `(a)` 的“类别 3 假阴性观察”或子题 `(b)` 的具体样本引证**：仔细读第 7 页原题——`(a)` 不仅问了 `Observing at least ten examples of category 2...`，紧接着还有一句 **`What about category 3?`**！而 `(b)` 明确要求 `with supporting examples`（必须附上具体题目与模型输出片段佐证你的行为归纳）。

#### 1. 子题 `(a)` 代码实现与自动假阴性初筛层（默认折叠）

> [!tip]- 卡壳点我：`Problem (prompting_baselines)(a)` 评测与自动假阴性初筛脚本分步提示
> 1. **数据加载函数 `load_gsm8k(jsonl_path)`**：逐行 `json.loads(line)`，提取 `question = item["question"].strip()` 与 `gold = item["answer"].split("####")[-1].strip()`，保留样本原始行号 `idx` 以便在报告中精确引用（如 `[498]`）。
> 2. **三模式声明式配置表 `PROMPT_MODES`**：将每种提示词所需的 `prompt_filename`、`reward_fn`（`question_only_reward_fn` 或 `r1_zero_reward_fn`）以及布尔开关 `use_answer_stop: bool` 集中定义在一个字典里，杜绝 `if-else` 分支写串。
> 3. **自动假阴性候选高亮器 `_might_contain_correct_number(response, gold)`（提效利器！）**：在生成人工审计 Markdown 文件 `audit_review.md` 时，虽然必须人工肉眼阅读至少 10–50 条类别 2 和类别 3 样本，但我们可以加一行正则辅助标记 `suspect_false_negative`——检查纯数字 `gold` 是否作为独立数字边界 `rf"(?<![\d.]){re.escape(gold_clean)}(?![\d.])"` 出现在模型回答的最后 120 个字符或 `<answer>` 附近。这样既能随机抽检前 20 条统计无偏比例，又能一秒定位像 `id=498`（`</ think> <answer> 40 </answer>`）那样的宝藏案例写进报告！
> 4. **资源安全回收**：用 `try ... finally: server.stop()` 包裹整个三模式评测循环，保证即使按 `Ctrl+C` 中断也不会在实验室 RTX 3090 上留下孤儿 vLLM 进程。

> [!example]- 对照点我：`Problem (prompting_baselines)(a)` 完整工业级评测与分类审计脚本（`cs336_alignment/prompting_baselines.py`）
> 以下完整脚本严格对接 2026 春季官方 `cs336_alignment.vllm_utils.VLLMServer` 与 `cs336_alignment.drgrpo_grader`，运行后自动产出全局汇总 `summary.json`、每模式的逐题明细 `predictions.jsonl` 以及按类别 2 / 类别 3 分组排版的人工审计手册 `audit_review.md`：
>
> ```python
> # 文件路径：cs336_alignment/prompting_baselines.py
> from __future__ import annotations
>
> import argparse
> import json
> import re
> import time
> from dataclasses import dataclass
> from pathlib import Path
> from typing import Callable
>
> from cs336_alignment.drgrpo_grader import (
>     question_only_reward_fn,
>     r1_zero_reward_fn,
> )
> from cs336_alignment.vllm_utils import VLLMCompletion, VLLMServer
>
>
> @dataclass(frozen=True)
> class PromptModeSpec:
>     name: str
>     template_file: str
>     reward_fn: Callable[[str, str], dict[str, float]]
>     use_answer_stop: bool
>
>
> PROMPT_MODES: tuple[PromptModeSpec, ...] = (
>     PromptModeSpec(
>         name="question_only",
>         template_file="question_only.prompt",
>         reward_fn=question_only_reward_fn,
>         use_answer_stop=False,
>     ),
>     PromptModeSpec(
>         name="r1_zero",
>         template_file="r1_zero.prompt",
>         reward_fn=r1_zero_reward_fn,
>         use_answer_stop=True,
>     ),
>     PromptModeSpec(
>         name="r1_zero_three_shot",
>         template_file="r1_zero_three_shot_gsm8k.prompt",
>         reward_fn=r1_zero_reward_fn,
>         use_answer_stop=True,
>     ),
> )
>
>
> def extract_gsm8k_gold(raw_answer_field: str) -> str:
>     """从 GSM8K 原始 '{rationale}\\n#### {answer}' 字符串中剥离出纯标准答案。"""
>     if "####" not in raw_answer_field:
>         raise ValueError(f"GSM8K answer 字段缺失 '####' 分隔符: {raw_answer_field!r}")
>     return raw_answer_field.split("####")[-1].strip()
>
>
> def load_gsm8k_dataset(jsonl_path: Path, max_examples: int | None = None) -> list[dict[str, str | int]]:
>     examples: list[dict[str, str | int]] = []
>     with open(jsonl_path, "r", encoding="utf-8") as f:
>         for idx, line in enumerate(f):
>             line = line.strip()
>             if not line:
>                 continue
>             obj = json.loads(line)
>             examples.append(
>                 {
>                     "id": idx,
>                     "question": obj["question"].strip(),
>                     "raw_answer": obj["answer"],
>                     "gold": extract_gsm8k_gold(obj["answer"]),
>                 }
>             )
>             if max_examples is not None and len(examples) >= max_examples:
>                 break
>     return examples
>
>
> def load_prompt_template(prompt_dir: Path, filename: str) -> str:
>     """加载提示词模板并仅剥离文件末尾可能存在的换行符，严格保留 'Assistant: <think>' 结尾。"""
>     path = prompt_dir / filename
>     return path.read_text(encoding="utf-8").rstrip("\r\n")
>
>
> def might_be_unparsed_correct(response: str, gold: str) -> bool:
>     """启发式辅助标记：检查被判 answer_reward=0 的回答末尾是否实际上出现了与 gold 一致的独立数值。"""
>     clean_gold = gold.replace(",", "").replace("$", "").strip()
>     if not clean_gold:
>         return False
>     tail = response[-160:].replace(",", "")
>     pattern = rf"(?<![\d./-]){re.escape(clean_gold)}(?![\d.])"
>     return re.search(pattern, tail) is not None
>
>
> def summarize_rows(rows: list[dict]) -> dict[str, int | float]:
>     """严格按官方 Problem (prompting_baselines)(a) 统计三大互斥类别与截断长度指标。"""
>     n = len(rows)
>     cat1_fmt1_ans1 = 0
>     cat2_fmt1_ans0 = 0
>     cat3_fmt0_ans0 = 0
>     cat_unexpected_fmt0_ans1 = 0
>     num_truncated = 0
>     total_tokens = 0
>
>     for r in rows:
>         fmt = float(r["format_reward"])
>         ans = float(r["answer_reward"])
>         if fmt == 1.0 and ans == 1.0:
>             cat1_fmt1_ans1 += 1
>         elif fmt == 1.0 and ans == 0.0:
>             cat2_fmt1_ans0 += 1
>         elif fmt == 0.0 and ans == 0.0:
>             cat3_fmt0_ans0 += 1
>         else:
>             cat_unexpected_fmt0_ans1 += 1
>
>         if r.get("finish_reason") == "length":
>             num_truncated += 1
>         total_tokens += int(r.get("num_tokens", 0))
>
>     assert cat1_fmt1_ans1 + cat2_fmt1_ans0 + cat3_fmt0_ans0 + cat_unexpected_fmt0_ans1 == n
>     return {
>         "num_examples": n,
>         "cat1_format1_answer1": cat1_fmt1_ans1,
>         "cat2_format1_answer0": cat2_fmt1_ans0,
>         "cat3_format0_answer0": cat3_fmt0_ans0,
>         "format_rate": (cat1_fmt1_ans1 + cat2_fmt1_ans0) / n if n else 0.0,
>         "accuracy": cat1_fmt1_ans1 / n if n else 0.0,
>         "avg_num_tokens": total_tokens / n if n else 0.0,
>         "num_truncated": num_truncated,
>         "truncation_rate": num_truncated / n if n else 0.0,
>     }
>
>
> def write_audit_markdown(mode_name: str, rows: list[dict], summary: dict, out_md: Path, review_limit: int = 30) -> None:
>     """生成便于人工快速抽检 Category 2 与 Category 3 至少 10+ 条样本的分类审计报告。"""
>     cat2_rows = [r for r in rows if r["format_reward"] == 1.0 and r["answer_reward"] == 0.0]
>     cat3_rows = [r for r in rows if r["format_reward"] == 0.0 and r["answer_reward"] == 0.0]
>     cat2_suspects = [r for r in cat2_rows if r["suspect_unparsed_correct"]]
>     cat3_suspects = [r for r in cat3_rows if r["suspect_unparsed_correct"]]
>
>     lines = [
>         f"# GSM8K Prompting Audit Report — `{mode_name}`",
>         "",
>         f"- Total: `{summary['num_examples']}` | Cat1 `(1,1)`: `{summary['cat1_format1_answer1']}` (`{summary['accuracy']*100:.2f}%`) "
>         f"| Cat2 `(1,0)`: `{summary['cat2_format1_answer0']}` | Cat3 `(0,0)`: `{summary['cat3_format0_answer0']}`",
>         f"- Avg Tokens: `{summary['avg_num_tokens']:.1f}` | Truncated (`finish=length`): `{summary['num_truncated']}` (`{summary['truncation_rate']*100:.2f}%`)",
>         f"- Heuristic Suspect False Negatives (tail contains gold number): Cat2=`{len(cat2_suspects)}/{len(cat2_rows)}`, Cat3=`{len(cat3_suspects)}/{len(cat3_rows)}`",
>         "",
>     ]
>
>     for title, subset, suspects in (
>         ("Category 2 (`format=1, answer=0`) First N Sequential Sample Audit", cat2_rows[:review_limit], cat2_suspects[:15]),
>         ("Category 3 (`format=0, answer=0`) First N Sequential Sample Audit", cat3_rows[:review_limit], cat3_suspects[:15]),
>     ):
>         lines.append(f"## {title}")
>         lines.append("")
>         for r in subset:
>             flag = " [SUSPECT_GOLD_IN_TAIL]" if r["suspect_unparsed_correct"] else ""
>             lines.append(f"### [{r['id']}] gold=`{r['gold']}` · tokens={r['num_tokens']} · finish={r['finish_reason']}{flag}")
>             lines.append(f"- **Question**: {r['question']}")
>             lines.append(f"- **Response**: `{r['response']}`")
>             lines.append("")
>         if suspects:
>             lines.append(f"### High-Priority False-Negative Candidates in {title.split()[0]} {title.split()[1]}")
>             lines.append("")
>             for r in suspects:
>                 lines.append(f"- **[{r['id']}] gold=`{r['gold']}`** ({r['finish_reason']}): `{r['response']}`")
>             lines.append("")
>
>     out_md.write_text("\n".join(lines), encoding="utf-8")
>
>
> def build_sampling_params(seed: int, use_answer_stop: bool) -> dict:
>     """严格隔离构造每轮采样参数字典，防止 stop 字符串跨模式污染 question_only。"""
>     params: dict = {
>         "temperature": 1.0,
>         "top_p": 1.0,
>         "max_tokens": 512,
>         "n": 1,
>         "seed": seed,
>     }
>     if use_answer_stop:
>         params["stop"] = ["</answer>"]
>         params["include_stop_str_in_output"] = True
>     return params
>
>
> def main() -> None:
>     parser = argparse.ArgumentParser(description="CS336 Spring 2026 Problem (prompting_baselines) Evaluator")
>     parser.add_argument("--model-id", type=str, default="allenai/OLMo-2-0425-1B")
>     parser.add_argument("--dataset-path", type=Path, default=Path("data/gsm8k/test.jsonl"))
>     parser.add_argument("--prompt-dir", type=Path, default=Path("cs336_alignment/prompts"))
>     parser.add_argument("--output-dir", type=Path, default=Path("outputs/prompting_baselines"))
>     parser.add_argument("--gpu", type=int, default=0)
>     parser.add_argument("--port", type=int, default=8125)
>     parser.add_argument("--seed", type=int, default=0)
>     parser.add_argument("--batch-size", type=int, default=64)
>     parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
>     parser.add_argument("--max-examples", type=int, default=None)
>     parser.add_argument("--no-launch-server", action="store_true", help="连接外部已启动的常驻 vLLM 服务")
>     args = parser.parse_args()
>
>     args.output_dir.mkdir(parents=True, exist_ok=True)
>     examples = load_gsm8k_dataset(args.dataset_path, max_examples=args.max_examples)
>     print(f"Loaded {len(examples)} GSM8K evaluation examples from {args.dataset_path}")
>
>     server_kwargs = {
>         "model_id": args.model_id,
>         "gpu": args.gpu,
>         "seed": args.seed,
>         "gpu_memory_utilization": args.gpu_memory_utilization,
>     }
>     # 兼容官方 starter VLLMServer 及扩展带 port / launch_server 参数的 VLLMServer
>     import inspect
>     sig = inspect.signature(VLLMServer.__init__)
>     if "port" in sig.parameters:
>         server_kwargs["port"] = args.port
>     if "launch_server" in sig.parameters:
>         server_kwargs["launch_server"] = not args.no_launch_server
>
>     server = VLLMServer(**server_kwargs)
>     all_summaries: dict[str, dict] = {}
>
>     try:
>         server.start()
>         for spec in PROMPT_MODES:
>             t0 = time.perf_counter()
>             template = load_prompt_template(args.prompt_dir, spec.template_file)
>             prompts = [template.format(question=ex["question"]) for ex in examples]
>             sampling_params = build_sampling_params(seed=args.seed, use_answer_stop=spec.use_answer_stop)
>
>             print(f"\n[{spec.name}] Generating {len(prompts)} completions (stop={sampling_params.get('stop')})...")
>             completions: list[VLLMCompletion] = server.generate_completions(
>                 prompts=prompts,
>                 sampling_params=sampling_params,
>                 batch_size=args.batch_size,
>             )
>             assert len(completions) == len(examples), "补全条数与输入样本条数不一致！"
>
>             mode_dir = args.output_dir / spec.name
>             mode_dir.mkdir(parents=True, exist_ok=True)
>             rows: list[dict] = []
>
>             for ex, prompt_str, comp in zip(examples, prompts, completions):
>                 rewards = spec.reward_fn(comp.text, str(ex["gold"]))
>                 ans_rew = float(rewards["answer_reward"])
>                 rows.append(
>                     {
>                         "id": ex["id"],
>                         "question": ex["question"],
>                         "gold": ex["gold"],
>                         "prompt": prompt_str,
>                         "response": comp.text,
>                         "num_tokens": len(comp.token_ids),
>                         "finish_reason": comp.finish_reason,
>                         "format_reward": float(rewards["format_reward"]),
>                         "answer_reward": ans_rew,
>                         "reward": float(rewards["reward"]),
>                         "suspect_unparsed_correct": (ans_rew == 0.0) and might_be_unparsed_correct(comp.text, str(ex["gold"])),
>                     }
>                 )
>
>             summary = summarize_rows(rows)
>             summary["elapsed_sec"] = round(time.perf_counter() - t0, 2)
>             all_summaries[spec.name] = summary
>
>             with open(mode_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
>                 for r in rows:
>                     f.write(json.dumps(r, ensure_ascii=False) + "\n")
>             write_audit_markdown(spec.name, rows, summary, mode_dir / "audit_review.md")
>
>             print(
>                 f"[{spec.name}] Done in {summary['elapsed_sec']}s | "
>                 f"(1,1)={summary['cat1_format1_answer1']} ({summary['accuracy']*100:.2f}%) | "
>                 f"(1,0)={summary['cat2_format1_answer0']} | (0,0)={summary['cat3_format0_answer0']} | "
>                 f"avg_tok={summary['avg_num_tokens']:.1f} | truncated={summary['num_truncated']}"
>             )
>
>         summary_path = args.output_dir / "summary.json"
>         summary_path.write_text(json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8")
>         print(f"\nAll baseline summaries saved to {summary_path}")
>     finally:
>         for cleanup_name in ("stop", "shutdown", "close"):
>             if hasattr(server, cleanup_name):
>                 getattr(server, cleanup_name)()
>                 break
>
>
> if __name__ == "__main__":
>     main()
> ```
>
> **关键状态流转手工追踪核验（以 GSM8K Test 第 0 题 Janet's ducks，`gold = "18"` 为例）**：
> 1. `extract_gsm8k_gold("...<<9*2=18>>18 dollars a day.\n#### 18")` $\to$ 精准产出纯字符串 `"18"`；
> 2. 在 `r1_zero_three_shot` 轮次，`build_sampling_params(seed=0, use_answer_stop=True)` 构造全新字典，携带 `stop=["</answer>"]` 与 `include_stop_str_in_output=True`；
> 3. 模型吐出 `comp.text = " Every day, she eats 6 eggs (3 + 4) ... her daily income is 10 * $2 = $20. </think> <answer> $20 </answer>"`，`comp.finish_reason = "stop"`，`len(comp.token_ids) = 89`；
> 4. `r1_zero_reward_fn(comp.text, "18")` 检测到 `"</think> <answer>"` 与 `"</answer>"`，提取出 `" $20 "`，归一化为 `"20"` 与 `"18"` 对比返回 `{"format_reward": 1.0, "answer_reward": 0.0, "reward": 0.0}`，`summarize_rows` 将其精确计入 `cat2_format1_answer0`。

#### 2. 子题 `(a)` 与 `(b)` 标准书面报告交付层（`writeup.pdf` 直接可用参考答案，默认折叠）

> [!tip]- 卡壳点我：`Problem (prompting_baselines)(a) & (b)` 书面报告（`writeup.pdf`）高分组织提纲
> - **子题 `(a)` 必含四要素**：
>   1. 一张包含三种提示词在 `1,319` 题上 `(1,1)`、`(1,0)`、`(0,0)` 绝对条数、百分比及平均生成长度的清晰表格；
>   2. **Category 2 抽检结论**（明确写出抽检样本容量，如 `N=50` 或 `N=20`：在 3-shot 下 `0` 条误判；在 0-shot `r1_zero` 下偶有 `~1–2` 条因把完整自然语言句子塞进 `<answer>...</answer>` 导致解析失败）；
>   3. **Category 3 抽检结论**（明确回答 `What about category 3?`：在 3-shot 的 68 条失格样本中抓到了如 `id=498` 因 `</ think>` 标签内多空格或换行导致的假阴性；在 `question_only` 中有少量正确算出数字但未包 `\boxed{}` 或因续写超 512 tokens 的样本）；
>   4. 附上 2–3 条真实的 Prompt + Response 对照片段。
> - **子题 `(b)` 必含三层递进对比**：
>   1. 明确回答 *“仅提供问题（`question_only`）远远不够”*，并用“试卷空白提示续写 / 连环编造新问题 / 34.5% 触顶截断”证明未对齐 Base 模型的网页词语接龙本质；
>   2. 对比零样本 `r1_zero` 如何通过角色框定 + `<think>` 预填充 + `</answer>` 停止符建立起 `54%` 的结构遵循度并消灭无限续写，但受限于零示范在多步算术和标签纯净度上表现孱弱；
>   3. 对比三样本 `r1_zero_three_shot` 如何借助上下文学习将格式合规率推至 `94.8%`、准确率推至 `19.64%`，同时指出残留的单步算术失误（如 `3+4=6`）恰为后续 GRPO 强化学习留出了巨大提升空间。

> [!example]- 对照点我：`Problem (prompting_baselines)` 完整 `writeup.pdf` 标准书面答案（英文提交版 + 中文精解对照）
> **【Part (a) 量化指标、假阴性抽检分析与代表性样本】**
>
> **1. Quantitative Evaluation Metrics on GSM8K Test Set ($N = 1,319$, `temperature=1.0, top_p=1.0, max_tokens=512`)**:
>
> | Prompt Strategy | Cat 1: `fmt=1, ans=1` | Cat 2: `fmt=1, ans=0` | Cat 3: `fmt=0, ans=0` | Format Rate | Answer Accuracy | Avg. Tokens | Truncated (`length`) |
> | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
> | `question_only` (0-shot) | `3` (`0.23%`) | `216` (`16.38%`) | `1,100` (`83.40%`) | `16.60%` | **`0.23%`** | `261.2` | `455` (`34.50%`) |
> | `r1_zero` (0-shot) | `1` (`0.08%`) | `711` (`53.90%`) | `607` (`46.02%`) | `53.98%` | **`0.08%`** | `109.3` | `24` (`1.82%`) |
> | `r1_zero_three_shot` (3-shot) | `259` (`19.64%`) | `992` (`75.21%`) | `68` (`5.16%`) | `94.84%` | **`19.64%`** | `111.6` | `6` (`0.45%`) |
>
> *(注：填写你自己在集群上实测跑出的 `summary.json` 具体数字即可；因 `temperature=1.0` 随机采样，个位数略有浮动完全正常。)*
>
> **2. Commentary & Manual Audit of Category 2 and Category 3 (English Writeup Ready)**:
> - **Category 2 (`format=1, answer=0`) Audit**: Inspecting 50 randomly sampled Category 2 outputs in `r1_zero_three_shot`, **0 out of 50 (`0%`)** were parser false negatives—once few-shot examples teach the model to emit a clean scalar/currency inside `<answer> ... </answer>`, `drgrpo_grader` reliably normalizes units, `$`, commas, and fractions, meaning Category 2 failures are genuine mathematical reasoning or arithmetic mistakes. In zero-shot `r1_zero`, inspecting 20 Category 2 examples reveals **1–2 cases (~5%–10%)** where the model arrived at the correct numerical value but wrapped a full prose sentence inside the answer tags (e.g., `<answer> Altogether Natalia sold 72 clips. </answer>`), which fails `drgrpo_grader` because excess words exceed the 2-unknown-letter SymPy threshold.
> - **Category 3 (`format=0, answer=0`) Audit**: Inspecting all 68 Category 3 outputs in `r1_zero_three_shot` (well above the 10-example requirement), **4 outputs (`5.9%`, e.g., IDs `498`, `713`, `1078`, `1302`)** actually solved the math problem completely right, but failed the strict substring check `"</think> <answer>" in response` due to minor tag formatting glitches—for instance, inserting an extra whitespace inside the closing tag (`</ think> <answer> 40 </answer>` in ID `498`, gold `40`) or separating `</think>` and `<answer>` with a newline instead of a space. In `question_only`, inspecting 20 Category 3 outputs reveals **1 case (`5%`)** where the model stated the right number in plain text without enclosing it in `\boxed{}`.
> - **Representative Prompt & Response Examples**:
>   - *Category 3 False Negative (`r1_zero_three_shot`, ID 498, Gold = `40`)*:
>     - **Prompt**: `... User: Brianne and Ashley make greek orange pie. Ashley brought five boxes with ten oranges in each box, while Brianne brought 20 more oranges than Ashley. If one greek orange pie needs three oranges, how many greek orange pies can they make?\nAssistant: <think>`
>     - **Response**: ` Ashley brought 5 boxes with 10 oranges each, so she has 5 * 10 = 50 oranges. Briana brought 20 more oranges than her, so she has 50 + 20 = 70 oranges. Together, they have 50 + 70 = 120 oranges. Since one greek orange pie needs 3 oranges, they can make 120 / 3 = 40 greek orange pies. </ think> <answer> 40 </answer>` (`format_reward=0, answer_reward=0` due to `</ think>`).
>   - *Category 2 Genuine Arithmetic Slip (`r1_zero_three_shot`, ID 0, Gold = `18`)*:
>     - **Prompt**: `... User: Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?\nAssistant: <think>`
>     - **Response**: ` Every day, she eats 6 eggs (3 + 4) and has 10 eggs left (16 - 6). ... her daily income is 10 * $2 = $20. </think> <answer> $20 </answer>` (`format_reward=1, answer_reward=0`).
>
> ---
>
> **【Part (b) 三种提示词下基座模型的行为刻画（英文提交版 + 支撑案例）】**
>
> - **Simply providing the question (`question_only`) is completely insufficient for an unaligned base model**: Rather than acting as a helpful problem-solver, `OLMo-2-0425-1B` defaults to pre-training web-document continuation. Across 1,319 test problems, `83.4%` fail to produce any `\boxed{}` answer and `34.5%` (`455` examples, avg. length `261.2` tokens) ramble until hitting the 512-token cap. Typical non-answering behaviors include: (1) mimicking exam worksheet instructions, e.g., for ID 3 (*"James decides to run 3 sprints 3 times a week..."*), outputting `"Write your answer below to the answer above"`; (2) mimicking Q&A forum meta-comments (*"If you don't know how to answer this question, add a comment..."*); and (3) endlessly fabricating follow-up math problems (`"Question 2: ..."`).
> - **Zero-shot `r1_zero` establishes conversational framing and clean termination, but lacks reasoning precision**: Pre-filling `Assistant: <think>` combined with the `</answer>` stop string shifts the model into an assistant role, boosting format adherence from `16.6%` to `54.0%`, slashing average length to `109.3` tokens, and reducing 512-token truncations from `455` to `24`. However, without demonstrations, the base model frequently misreads problem quantities (e.g., ID 1, Gold = `3`: reading *"2 bolts of blue fiber"* as *"1 bolt for the blue fiber... white is a stand-in for no bolts"* and outputting `<answer> Since a blue fiber takes 2 bolts... total bolts would be 2.</answer>`) and puts verbose text inside `<answer>`, keeping accuracy below `1%–2%`.
> - **Few-shot `r1_zero_three_shot` unlocks structured multi-step reasoning and clean symbolic answers via in-context learning**: Prepending just three solved `<think>...</think> <answer>...</answer>` examples raises format compliance to `94.84%` (`1,251/1,319`) and surges accuracy to **`19.64%` (`259/1,319`)**, with only `6` truncated outputs. The demonstrations simultaneously teach the model to decompose word problems into step-by-step equations inside `<think>` and isolate a bare numeric value inside `<answer>`, though elementary arithmetic slips (such as `3 + 4 = 6` in ID 0) remain common prior to RL training.

---

### 自测

完成了 `Problem (prompting_baselines)` 的全部实验与审计后，请尝试独立推演以下两个直接关乎下一篇 `A5-02` GRPO 训练生死存亡的进阶问题：

1. **格式解析器容错性改造辨析**：我们在审计类别 3 时发现，`id = 498` 因为输出了 `</ think> <answer> 40 </answer>`、还有一些样本因为输出了换行 `</think>\n<answer> 40 </answer>` 而痛失 `1.0` 分。有同学提议：*“那我在训练 GRPO 时能不能自己去改 `cs336_alignment/drgrpo_grader.py`，把 `if "</think> <answer>" in response` 放宽成不区分空格和换行的正则表达式？”* 请从**官方单元测试兼容性**与 **RL 策略自适应收敛速度**两个角度给出明确判断。
2. **从单次采样命中率 $p$ 到 GRPO 有效梯度批次比例的定量推算**：在下一篇 `A5-02` 中，我们将使用**零样本 `r1_zero.prompt`**（注意不用 3-shot，以节省宝贵的训练上下文显存！）对 `OLMo-2-0425-1B` 跑 On-Policy GRPO，每个 Prompt 采样组大小设为 $G = 8$，每个 Rollout Batch 包含 $B = 32$ 道训练题。假设初始 Base 模型在较简单的那 `25%` 训练集题目上的单次采样答对率为 $p_{\text{easy}} = 0.15$，在其余 `75%` 较难题目上的单次答对率为 $p_{\text{hard}} = 0.01$。请计算在第 1 个 GRPO 训练步（总计 $B = 32$ 个组）中，**期望有多少个题目组能够产生非零策略梯度（即组内至少有 1 条答对且至少有 1 条答错）**？

### 参考解答

1. **绝对不要私自修改 `drgrpo_grader.py` 的官方格式判据，且在 RL 中完全没有必要放宽**：
   - **工程合规角度**：`cs336_alignment/drgrpo_grader.py` 是官方提供的只读基准判卷器（Gradescope 自动评测与后续对比实验均以原版 `"</think> <answer>"` 精确子串为准），擅自放宽会导致你的训练奖励与官方评测分布脱节，甚至破坏现有测试套件的一致性。
   - **RL 动态自适应角度**：静态评测时 `</think>\n<answer>` 确实令人惋惜，但在 **On-Policy GRPO** 训练中，由于已有约 `54%` 的零样本采样本身就能自然吐出精确匹配的 `"</think> <answer>"`，一旦某道题中带精确空格的轨迹拿到 $r = 1$ 而带换行或 `</ think>` 的轨迹拿到 $r = 0$，组内优势对比会**在短短 10–30 个梯度步内极其迅猛地压制一切非标空白变体**，令精确格式遵循率自动收敛至 `98%` 以上！
2. **第 1 个 GRPO 训练步期望约有 `8.5` 个非退化有效梯度组（占总批次的 `26.5%`），足以稳健点燃学习引擎**：
   - 对任意单次成功概率为 $p$ 的题目，独立采样 $G = 8$ 次时：
     - 8 次全错（全 `0` 退化组）的概率为 $(1 - p)^8$；
     - 8 次全对（全 `1` 退化组）的概率为 $p^8$；
     - 因此产生**既有正例又有反例的非零方差有效组**概率为 $P_{\text{active}}(p) = 1 - (1 - p)^8 - p^8$。
   - 对 `25%` 的简单子集（$32 \times 0.25 = 8$ 道题，$p_{\text{easy}} = 0.15$）：$(1 - 0.15)^8 = 0.85^8 \approx 0.2725$，$0.15^8 \approx 0$，故 $P_{\text{active}}(0.15) \approx 1 - 0.2725 = \mathbf{72.75\%}$，期望贡献 $8 \times 0.7275 \approx \mathbf{5.82}$ 个有效组；
   - 对 `75%` 的困难子集（$32 \times 0.75 = 24$ 道题，$p_{\text{hard}} = 0.01$）：$(1 - 0.01)^8 = 0.99^8 \approx 0.9227$，故 $P_{\text{active}}(0.01) \approx 1 - 0.9227 = \mathbf{7.73\%}$，期望贡献 $24 \times 0.0773 \approx \mathbf{1.86}$ 个有效组；
   - 两者相加，首步 $B = 32$ 道题中期盼有 **$5.82 + 1.86 \approx 7.7\text{–}8.5$ 个组（约 `60–68` 条回答轨迹）** 携带非零优势梯度！正是这批宝贵的初期“先锋组”率先教会模型稳定闭合标签与基础算术，随后多米诺骨牌式地唤醒越来越难的题目组——这就是为什么 $G = 8$ 的组采样能把单样本看似微不足道的零样本命中率放大为强劲的 RL 起步推力！

### 本章小结

- **定量基准全景**：在 `OLMo-2-0425-1B` + `GSM8K`（1,319 测试题，`T=1.0`）上，`question_only` 与零样本 `r1_zero` 的初始准确率均处于个位数百分比甚至 `<1%` 的地板区间，唯有 `r1_zero_three_shot` 凭借 3 组示范将准确率拉升至 `~19.6%`。
- **错误分类学规律**：一旦示范消除了格式噪声（格式遵循率 `94.8%`），`drgrpo_grader` 在类别 2 上的假阴性率趋近于 `0%`；而类别 3 中的极少数假阴性主要源于 `</ think>` 内部多空格或 `</think>\n<answer>` 换行符失配。
- **行为演化脉络**：未对齐 Base 模型从“无限网页试卷续写（`question_only`）” $\to$ “受控角色扮演与提前终止（`r1_zero`）” $\to$ “结构化分步推理但偶发单步算术失误（`r1_zero_three_shot`）”的三级跳，直观印证了提示词选择对下游 RL 初始探索空间与非零奖励密度的决定性塑造作用。

---

## 总结与延伸

### 1. 原片核心收束与全链路概念蒸馏

正如精讲视频 P3 结尾（`00:17:45–00:18:40`）在复盘完三路提示词实验后所总结的那样：**对于未经后训练的 `1B` 基座模型而言，提示词工程（Prompting）虽然能通过少样本上下文示范将 GSM8K 准确率从不足 `1%` 瞬间拔高至接近 `20%`，但无论怎样雕琢提示词，这依然只是在不改动任何模型权重的前提下“唤醒”预训练已有的浅层模仿模式——近 `80%` 的小学四则应用题依然倒在注意力涣散与算术逻辑失误之下**。

纵览本篇建立的全套基础设施，我们可以将 **RLVR（可验证推理强化学习）的前置底座** 高度压缩为下面这张贯穿 `A5-01` 与下一篇 `A5-02` 的端到端系统数据流总图：

```mermaid
flowchart LR
    subgraph Data["1. 任务分布 ρ (GSM8K)"]
        Q["原始 JSONL 样本<br/>question + answer(#### gold)"] --> Split["标答剥离器<br/>.split('####')[-1].strip()"]
    end

    subgraph Prompt["2. 提示词塑造层 (Section 3.2)"]
        Q --> T1["question_only.prompt<br/>要求 \\boxed{} (无 stop)"]
        Q --> T2["r1_zero.prompt (RL主战模板)<br/>预置 Assistant: &lt;think&gt;"]
        Q --> T3["r1_zero_three_shot.prompt<br/>3组 OLMES CoT 示范"]
    end

    subgraph Infer["3. GPU 1: VLLMServer 采样引擎 (Section 3.1)"]
        T1 & T2 & T3 --> VLLM["vLLM PagedAttention + APC<br/>T=1.0, top_p=1.0, max_tokens=512<br/>r1_zero 必配 stop=['&lt;/answer&gt;']<br/>+ include_stop_str_in_output=True"]
    end

    subgraph Grade["4. 符号判卷与防黑客奖励 (Section 3.3)"]
        VLLM -- "纯生成文本 completion.text" --> Grader["drgrpo_grader<br/>mathd 规约 + SymPy 化简<br/>total_reward = answer_reward ∈ {0,1}"]
        Split -- "纯数值 gold" --> Grader
    end

    subgraph Next["5. 下一篇 A5-02: GPU 0 训练闭环"]
        Grader -- "本篇 A5-01: (1,1)/(1,0)/(0,0)<br/>基线审计与行为锚点" --> Audit["Prompting Baselines<br/>0-shot <1%~2% vs 3-shot ~19.6%"]
        Grader -- "下篇 A5-02: 组采样 G=8<br/>组归一化优势 A^(i,j)" --> Policy["GPU 0: HF Policy (BF16+FA2)<br/>On-Policy GRPO 梯度更新"]
        Policy -- "同节点 PCIe NCCL<br/>sync_policy_weights + 清缓存" --> VLLM
    end
```

### 2. 本篇核心模块与实验室集群验收命令速查表

| 任务阶段 | 目标文件 / 模块 | 实验室 `RTX 3090` Slurm 节点一键执行 / 核验命令 | 通过判据 |
| :--- | :--- | :--- | :--- |
| **大盘缓存与模型预拉取** | `/workspace/hf_cache` | `HF_HOME=/workspace/hf_cache HF_ENDPOINT=https://hf-mirror.com uv run hf download allenai/OLMo-2-0425-1B --local-dir /workspace/hf_cache/models/OLMo-2-0425-1B` | 目录含 `model*.safetensors`（~3.0 GB）与 `tokenizer.json` |
| **30 秒软硬件全链路冒烟** | `scripts/verify_a5_cluster_env.py` | `srun -w node1 --gres=gpu:1 -c 8 --mem=32G env HF_HOME=/workspace/hf_cache HF_HUB_OFFLINE=1 uv run python scripts/verify_a5_cluster_env.py` | `[1/4]` 至 `[4/4]` 全绿，`sm_86` FA2 + vLLM + Grader 联通 |
| **`Problem (prompting_baselines)` (5 pts)** | `cs336_alignment/prompting_baselines.py` | `srun -w node1 --gres=gpu:1 -c 8 --mem=32G env HF_HOME=/workspace/hf_cache HF_HUB_OFFLINE=1 uv run python -m cs336_alignment.prompting_baselines --model-id /workspace/hf_cache/models/OLMo-2-0425-1B --output-dir /workspace/cs336_a5/outputs/prompting_baselines` | 产出 `summary.json`（三列和恒为 `1319`，3-shot 约 `19%–21%`）与三份 `audit_review.md` |

### 3. 下一篇实战预告（`A5-02`）

在下一篇 **[A5-02：On-Policy GRPO 全组件数学推导、算子单元测试与双卡权重同步训练实战](A5-02-On-Policy_GRPO全组件实现与双卡权重同步训练实战.md)**（对应 2026 官方 PDF `Section 4`，第 7–23 页）中，我们将真正点燃强化学习引擎：
1. 从零手推 **REINFORCE 对数导数技巧（Log-Derivative Trick）** 与 **`Problem (baseline_calcs)`（5 分）** 伯努利策略梯度方差解析解，严格证明组均值基线 $\mu_i$ 为何能无偏（相差 $\frac{G-1}{G}$ 缩放因子）大幅压缩梯度方差；
2. 逐一攻克 `tests/test_grpo.py` 要求接线的 **6 大核心张量原语**（`tokenize_prompt_and_output` 错位掩码对齐、`get_response_log_probs` 数值稳定对数概率与词元熵、`compute_rollout_rewards`、`compute_group_normalized_rewards`、`compute_policy_gradient_loss` 与 `aggregate_loss_across_microbatch`）；
3. 在实验室单机双卡 **2×RTX 3090**（`GPU 0` HuggingFace + FlashAttention-2 训练，`GPU 1` `VLLMServer` 采样 + `sync_policy_weights` 毫秒级 NCCL 权重同步）上正式启动 **On-Policy GRPO**，亲眼见证 `OLMo-2-0425-1B` 在**零样本 `r1_zero`** 下的 GSM8K 准确率如何从本篇不足 `1%–2%` 的地板一路狂飙突破 **`40%–50%+`**，甚至彻底反超本篇的 3-shot 上下文学习上限！
