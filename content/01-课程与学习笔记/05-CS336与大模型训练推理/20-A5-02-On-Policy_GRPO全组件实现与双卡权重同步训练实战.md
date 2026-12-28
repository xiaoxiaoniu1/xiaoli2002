# A5-02：On-Policy GRPO 数学推导、全组件实现与双卡权重同步训练实战（REINFORCE / 方差缩减 / 梯度累积 / GSM8K 实训）

- **原视频标题**：斯坦福 CS336 大模型对齐与强化学习（Assignment 5: Alignment & Reasoning RL）全流程精讲（On-Policy GRPO 数学推导、七大核心算子手写实现、vLLM 双卡权重热同步与 GSM8K 多随机种子实验复盘）
- **视频来源**：
  - [BV1gsxm6QE3s P4（语言模型作为随机策略、有限视野轨迹与终端验证奖励）](https://www.bilibili.com/video/BV1gsxm6QE3s?p=4)（时长 `06:52`，内置时间轴字幕 + 1080P 计算图板书核验）
  - [BV1gsxm6QE3s P5（REINFORCE 策略梯度与对数导数技巧 Log-Derivative Trick 推导）](https://www.bilibili.com/video/BV1gsxm6QE3s?p=5)（时长 `07:34`，内置时间轴字幕 + 1080P 公式推导块核验）
  - [BV1gsxm6QE3s P6（基线方差缩减数学证明、baseline_calcs 与均值基线增方差悖论）](https://www.bilibili.com/video/BV1gsxm6QE3s?p=6)（时长 `11:44`，内置时间轴字幕 + 1080P 闭式解推导核验）
  - [BV1gsxm6QE3s P7（组均值 G-1/G 缩放、优势标准差归一化、序列长度归一化与 On-Policy GRPO 算法）](https://www.bilibili.com/video/BV1gsxm6QE3s?p=7)（时长 `10:58`，内置时间轴字幕 + 1080P 生命周期流程图核验）
  - [BV1gsxm6QE3s P8（Prompt+Output 独立分词掩码与逐 Token 对数概率及词元熵实现）](https://www.bilibili.com/video/BV1gsxm6QE3s?p=8)（时长 `21:38`，内置时间轴字幕 + 1080P 张量切片图解核验）
  - [BV1gsxm6QE3s P9（双 GPU 训练推理分离架构与 VLLMServer NCCL 在线权重同步机制）](https://www.bilibili.com/video/BV1gsxm6QE3s?p=9)（时长 `02:05`，内置时间轴字幕 + 1080P 双卡拓扑图核验）
  - [BV1gsxm6QE3s P10（GRPO 四大算子组件手写实现：打分、组归一化、代理损失与序列聚合）](https://www.bilibili.com/video/BV1gsxm6QE3s?p=10)（时长 `18:37`，内置时间轴字幕 + 1080P 张量追踪核验）
  - [BV1gsxm6QE3s P11（微批次梯度累积精确序列重加权与 grpo_train_step 单步更新实现）](https://www.bilibili.com/video/BV1gsxm6QE3s?p=11)（时长 `12:21`，内置时间轴字幕 + 1080P 梯度累积图解核验）
  - [BV1gsxm6QE3s P12（完整 GRPO 主训练脚本架构与多随机种子实验工程骨架）](https://www.bilibili.com/video/BV1gsxm6QE3s?p=12)（时长 `12:19`，内置时间轴字幕 + 1080P 代码工程核验）
  - [BV1gsxm6QE3s P13（On-Policy GRPO 四随机种子实跑指标演化与突破 25% 准确率案例复盘）](https://www.bilibili.com/video/BV1gsxm6QE3s?p=13)（时长 `20:52`，内置时间轴字幕 + 1080P 实验看板核验）
  - [BV1gsxm6QE3s P14（GRPO 学习率对数扫描与提示词消融 question_only vs r1_zero vs 3-shot 实验）](https://www.bilibili.com/video/BV1gsxm6QE3s?p=14)（时长 `18:41`，内置时间轴字幕 + 1080P 消融曲线核验）
- **权威题面与测试契约依据**：Stanford CS336 Spring 2026 *Assignment 5 (alignment): Alignment and Reasoning RL* 官方 PDF（**Version 26.0.0**，Section 4 Group Relative Policy Optimization，pp. 7–26）及官方测试契约 `tests/adapters.py`、`tests/test_grpo.py`
- **交付模式**：A · 仅 Markdown（题面深度导读、数学闭式解框架与高频踩坑清单默认展开 + 分步实现提示与完整参考实现代码 Obsidian 折叠框默认收起）
- **生成日期**：2026-12-26
- **配图目录**：`assets/A5-02-OnPolicy_GRPO实战`
- **前后篇导航**：返回总目录 [00-CS336五大作业实战总目录与实验室集群运行指南](../00-CS336五大作业实战总目录与实验室集群运行指南.md) | 配套理论讲义 [Lec13-推理强化学习(RLVR)与GRPO算法深度解析](../../课程/Lec13-推理强化学习%28RLVR%29与GRPO算法深度解析.md) | 上一篇 [A5-01-vLLM推理基线搭建与GSM8K奖励函数评估实战](A5-01-vLLM推理基线搭建与GSM8K奖励函数评估实战.md) | 下一篇 [A5-03-RL算法消融实战：Dr.GRPO、拒绝采样RFT、MaxRL与Off-Policy裁剪](A5-03-RL算法消融实战：Dr.GRPO、拒绝采样RFT、MaxRL与Off-Policy裁剪.md)

![原视频封面](assets/A5-02-OnPolicy_GRPO实战/cover.jpg)

---

## 导读：从“零样本提示评估”跨越到“自我博弈式推理强化学习”

在上一篇 `A5-01` 中，我们为 `allenai/OLMo-2-0425-1B` 预训练基座搭建了高并发 `vLLM` 评估管线与数学符号判题器 `r1_zero_reward_fn`。实测基线揭示了一个耐人寻味的断层：在零样本 `r1_zero` 提示词下，1B 基座模型虽然在约 $40\%$ 的题目上能模仿 `<think>...</think> <answer>...</answer>` 的外壳格式，但**最终算术准确率（Answer Accuracy）却不足 $1\%$**；即便喂入精心编写的 `r1_zero_three_shot` 少样本思维链示例，准确率也仅停留在约 $19.6\%$。

这引出了大模型后训练（Post-Training）领域最激动人心的核心命题：**在不喂入任何外部更强大模型蒸馏出的 SFT 思维链标注数据的前提下，仅凭模型自身采样生成的候选轨迹（Rollouts）与一个只会判“对（$1$）/ 错（$0$）”的终端规则验证器（Verifiable Reward），能否让 1B 基座模型自己学会多步数学推理，将 GSM8K 准确率推升至 $25\%$ 乃至接近 $50\%$？**

这正是 DeepSeekMath 与 DeepSeek-R1-Zero 引爆业界的 **可验证奖励强化学习（RLVR）与组相对策略优化（Group Relative Policy Optimization, GRPO）** 范式，也是 **CS336 2026 春季版 Assignment 5 Section 4（pp. 7–26，共 11 道任务、总计 31.5 分）** 的全部实战内核：

1. **数学灵魂（Section 4.1，5 分）**：彻底打通从离散自回归采样不可微困境、对数导数技巧（Log-Derivative Trick）、REINFORCE 策略梯度、基线无偏性恒等式，到 **`Problem (baseline_calcs)` 反直觉方差悖论（为何总体均值基线 $b=p$ 在 $p > \frac{2}{3}$ 时反而比无基线方差暴增数十倍？）**，再到 GRPO 组均值 $\frac{G-1}{G}$ 期望缩放、标准差归一化与序列长度归一化如何偏离原始目标梯度的完整数学链条。
2. **七大核心工程原语（Section 4.2，10.5 分）**：逐个击破 `tokenize_prompt_and_output`（独立无特殊符分词与右填充错位掩码）、`get_response_log_probs`（FP32 升维 `gather` 与零 `NaN` 低显存逐词元香农熵）、`compute_rollout_rewards`、`compute_group_normalized_rewards`（PyTorch 默认贝塞尔无偏标准差契约）、`compute_policy_gradient_loss`（代理损失负号与梯度阻断）、`aggregate_loss_across_microbatch`（序列级两步掩码均值）与 `grpo_train_step`（**非整除安全微批次重加权 $\frac{B_k}{B}$ 逐位等价梯度累积**），100% 原生通过 `tests/test_grpo.py` 全部官方单元测试。
3. **双卡 RTX 3090 在线权重热同步与三大实训实验（Section 4.3，16 分）**：针对官方题面按 `B200 (192GB)` 设计的默认批次配置，详解如何在我们实验室 **双卡 RTX 3090 (2×24GB) Slurm 节点（`GPU 0` 跑 BF16 Policy + AdamW，`GPU 1` 跑 `VLLMServer` + KV Cache，每步经 NCCL 毫秒级热更新权重并清空旧 Prefix Cache）** 零 OOM 稳定跑满 200 步 4 随机种子实验，深度复盘 50 步嗅探验证、4 种子置信区间 $\mu \pm 1.96 \frac{\sigma}{\sqrt{n}}$ 绘图、学习率崩溃边界（`1e-4` 单步打崩格式契约）以及 `question_only` vs `r1_zero` vs `3-shot` 提示词如何重塑探索天花板与 KV Cache 吞吐耗时。

> [!important] 三层防剧透阅读约定与代码仓库安全边界
> - **第一层（默认展开）**：完整呈现 2026 官方题面动机、严密数学分析框架、高清板书/实验截图、`tests/adapters.py` 精确接口契约、实验室 Slurm 集群运行指南以及 **高频挂单测踩坑清单（`> [!warning]`）**，绝不直接暴露最终答案代码。
> - **第二层（`> [!tip]-` 默认收起）**：当你动手卡壳时，点击展开查看关键张量维度变换步骤与算法伪代码骨架。
> - **第三层（`> [!example]-` 默认收起）**：写完代码或推完公式后，点击展开核对工业级完整参考实现、具体张量数值逐行状态追踪及标准书面交付答卷。

---

## 第一章 策略梯度、基线方差悖论与 On-Policy GRPO 数学推导（Section 4.1）

### 1.1 语言模型作为随机策略：为什么准确率目标无法直接调用 `loss.backward()`？

在预训练（Assignment 1）或监督微调（SFT）阶段，我们的训练数据来自静态语料库 $\mathcal{D}$ 中的标注样本对 $(x, y^*)$，优化目标是最小化交叉熵损失 $\mathcal{L}_{\text{CE}}(\theta) = \mathbb{E}_{(x, y^*) \sim \mathcal{D}}[-\log \pi_\theta(y^* \mid x)]$。在这个前向计算图中，从输入词嵌入、Transformer 各层矩阵乘法、输出层 Logits $Z$，到 $\text{softmax}(Z)$ 与 $-\log$ 运算，**每一步都是关于模型参数 $\theta$ 的连续可微变换**，因此 PyTorch 的 Autograd 引擎可以畅通无阻地沿链式法则回传精确梯度 $\nabla_\theta \mathcal{L}_{\text{CE}}$。

然而，当我们进入推理强化学习（Section 4，式 1），优化目标变成了最大化模型在任务题目分布 $\rho$ 下**自采样回答**的期望判题准确率（即期望回报）：

$$
J_\theta = \mathbb{E}_{x \sim \rho} \mathbb{E}_{y \sim \pi_\theta(y \mid x)} \big[ r(y \mid x) \big]
$$

- $J_\theta$：策略参数为 $\theta$ 时模型在目标任务上的期望奖励（在二值判题下等价于期望答对准确率，无量纲标量，$J_\theta \in [0, 1]$）；
- $\theta$：因果语言模型的全部可训练权重参数向量（维度为模型参数量 $P$，如 `OLMo-2-0425-1B` 约为 $1.48 \times 10^9$）；
- $\rho$：数学题目提示词 $x$ 的任务分布（实践中为训练集如 GSM8K `train.jsonl` 上的均匀经验分布）；
- $x$：输入给模型的完整提示词 Token 序列（包含系统格式指令与具体数学题面）；
- $y = (y_1, y_2, \dots, y_T)$：由当前语言模型按自回归条件概率完整采样生成的一条输出回答序列，长度为 $T$ 个词元；
- $\pi_\theta(y \mid x)$：模型在给定提示词 $x$ 下生成整条回答序列 $y$ 的联合条件概率，$\pi_\theta(y \mid x) = \prod_{t=1}^{T} \pi_\theta(y_t \mid x, y_{<t}) \in (0, 1]$；
- $r(y \mid x)$：外部验证器给出的终端标量奖励（在 GSM8K 验证任务中，格式合法且答案数值等价时为 $1$，否则为 $0$）。

用强化学习的语言（Section 4.1.1–4.1.3）来重新审视这一自回归生成过程，因果语言模型天然就是一个**有限视野离散类别随机策略（Finite-Horizon Categorical Stochastic Policy）**：

| 强化学习（RL）标准概念 | 大语言模型数学推理（RLVR）精确映射 | 符号与终止/边界条件 |
| :--- | :--- | :--- |
| **初始状态** $s_0 \sim \rho$ | 格式化后的数学题提示词 $x$（可含零样本 CoT 或 Few-Shot 示例） | 长度记为 $\lvert x \rvert$，对应模型条件上下文起点 |
| **时刻 $t$ 状态** $s_t$ | 提示词与目前已生成的部分解答前缀拼接 $(x, y_{<t})$ | 确定性状态转移：$s_{t+1} = (s_t, a_t)$ |
| **时刻 $t$ 动作** $a_t \sim \pi_\theta(\cdot \mid s_t)$ | 从词表 $\mathcal{V}$ 的分布 $\text{softmax}(f_\theta(s_t))$ 中抽取的下一个词元 $y_t$ | 动作空间维度 $\lvert \mathcal{V} \rvert$（OLMo-2 词表约 $100,278$） |
| **轨迹 / 采样（Trajectory / Rollout）** $\tau$ | 完整问答对 $\tau = (s_0, a_0, \dots, s_T, a_T) \equiv (x, y_1, \dots, y_T)$ | 命中 `<\|end_of_text\|>`、`</answer>` 或达预算上限 `max_tokens` 时终止 |
| **即时奖励与总回报** $r_t, R(\tau)$ | 中间推理词元零奖励（$r_t = 0, \forall t < T$）；仅终止步获判题奖励 $r_T \in \{0, 1\}$ | 轨迹总回报简化为终端验证得分：$R(\tau) = r_T = r(y \mid x)$ |

为什么我们不能把“输入 $x \to$ 模型输出 Logits $Z \to$ 采样生成 $y \to$ 判题器算出 $r(y \mid x)$”连成一条前向链，然后直接对 $-r(y \mid x)$ 调用 `.backward()`？原片 P4 用一张极具穿透力的上下对照图指出了**反向传播链条上的两处硬性断裂**：

![预训练连续可微计算图 vs 强化学习离散采样与黑盒规则打分计算图阻断对比](assets/A5-02-OnPolicy_GRPO实战/pretrain_vs_rl_comp_graph.png)

来源时间：[00:02:00–00:03:35](https://www.bilibili.com/video/BV1gsxm6QE3s?p=4&t=120) — 读图要点：对比上半部分预训练计算图（全程绿色实线，链式法则畅通）与下半部分强化学习计算图中的两处红色虚线叉号——右侧第一处断裂在于规则判题器 $r(y \mid x) \in \{0, 1\}$ 是包含正则提取与 `sympy` 符号比对的阶跃黑盒函数，$\frac{\partial r}{\partial y}$ 处处为零或无定义；中间第二处断裂在于从 $\text{softmax}(Z)$ 到离散词元 ID $y$ 的多项式随机采样（Multinomial Sampling）是不可微的离散跳变，$\frac{\partial y}{\partial Z}$ 根本不存在，导致自动微分链条在 Logits 出口处彻底脱落。

### 1.2 对数导数技巧（Log-Derivative Trick）与 REINFORCE 策略梯度定理

既然无法穿过离散采样动作 $y$ 对单个样本的奖励 $r(y \mid x)$ 求导，强化学习的破局神来之笔在于：**虽然单次采样不可导，但采样分布本身的概率质量函数 $\pi_\theta(y \mid x)$ 关于模型参数 $\theta$ 是完全光滑可导的！** 只要把期望符号 $\mathbb{E}_{y \sim \pi_\theta}$ 展开成对所有离散轨迹的求和，我们就能绕开对奖励函数求导，转而对概率密度 $\pi_\theta(y \mid x)$ 求导。

回忆微积分中的复合对数函数求导法则 $(\ln f(\theta))' = \frac{f'(\theta)}{f(\theta)}$，将 $f(\theta)$ 替换为严格正的轨迹生成概率 $\pi_\theta(y \mid x) > 0$ 并把分母移到等号同侧，即得到策略梯度算法的基石——**对数导数恒等式（Log-Derivative Trick，官方 PDF 式 10）**：

$$
\nabla_\theta \pi_\theta(y \mid x) = \pi_\theta(y \mid x) \nabla_\theta \log \pi_\theta(y \mid x)
$$

- $\nabla_\theta \pi_\theta(y \mid x)$：回答序列 $y$ 的联合生成概率对参数向量 $\theta$ 的梯度（与 $\theta$ 同维度的 $P$ 维向量）；
- $\nabla_\theta \log \pi_\theta(y \mid x)$：对数似然关于参数 $\theta$ 的梯度，统计学中称为**得分函数（Score Function）**；利用自回归条件概率乘法公式，它可进一步拆解为回答区间内逐个词元条件对数概率梯度之和 $\sum_{t=1}^{\text{len}(y)} \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})$。

将该恒等式代入期望回报目标 $J_\theta$ 的梯度表达式，分四步完成恒等变换（官方 PDF 式 11–13）：

![对数导数技巧与 REINFORCE 策略梯度期望恒等变形五步完整推导](assets/A5-02-OnPolicy_GRPO实战/reinforce_log_derivative_derivation.png)

来源时间：[00:01:05–00:03:35](https://www.bilibili.com/video/BV1gsxm6QE3s?p=5&t=65) — 读图要点：循着图中式 `(7.0)` 至 `(7.4)` 的推导链核验三次关键算子交换——`(7.1)` 利用题目分布 $\rho(x)$ 与模型参数 $\theta$ 无关，将 $\nabla_\theta$ 移入外层期望内部；`(7.2)` 将内层离散期望展开为有限长度轨迹空间上的加权和 $\sum_y \pi_\theta(y \mid x) r(y \mid x)$ 并利用求导线性性移入求和号；`(7.3)` 用对数导数恒等式把 $\nabla_\theta \pi_\theta$ 替换为 $\pi_\theta \nabla_\theta \log \pi_\theta$，同时注意**一旦给定具体的文本序列 $y$，标量得分 $r(y \mid x)$ 就只是关于字符串的确定性常数（与生成它的参数 $\theta$ 完全无关）**；`(7.4)` 重新将 $\sum_y \pi_\theta(y \mid x)[\cdot]$ 折叠回期望算子，彻底消除穷举全空间求和！

由此，我们正式得到 **REINFORCE 策略梯度定理（Williams, 1992；官方 PDF 式 9）**：

$$
\nabla_\theta J_\theta = \nabla_\theta \mathbb{E}_{x \sim \rho} \mathbb{E}_{y \sim \pi_\theta(y \mid x)} \big[ r(y \mid x) \big] = \mathbb{E}_{x \sim \rho} \mathbb{E}_{y \sim \pi_\theta(y \mid x)} \big[ r(y \mid x) \nabla_\theta \log \pi_\theta(y \mid x) \big]
$$

这一公式在工程上的价值堪称点石成金：等号右边再次变成了一个**关于当前策略采样分布 $\pi_\theta(y \mid x)$ 的期望**！我们完全不需要遍历指数级爆炸的所有文本 $y$，只需用蒙特卡洛（Monte Carlo）采样近似期望——先从训练集独立同分布抽取 $B$ 道数学题 $x^{(1)}, \dots, x^{(B)} \stackrel{\text{iid}}{\sim} \rho$，再让当前模型对每道题独立采样 $G$ 条回答 $y^{(i,1)}, \dots, y^{(i,G)} \stackrel{\text{iid}}{\sim} \pi_\theta(\cdot \mid x^{(i)})$，就能构造出无偏的样本均值梯度估计器（官方 PDF 式 14）：

$$
\hat{g}_{\text{REINFORCE}} = \frac{1}{BG} \sum_{i=1}^{B} \sum_{j=1}^{G} r\big(y^{(i,j)} \mid x^{(i)}\big) \nabla_\theta \log \pi_\theta\big(y^{(i,j)} \mid x^{(i)}\big)
$$

- $B$：单轮采样批次中包含的不同提示词（数学题）数量（官方实验推荐值为 $B = 32$）；
- $G$：针对每一道提示词 $x^{(i)}$ 并行采样的回答条数，即**组大小（Group Size）**（官方实验推荐值为 $G = 8$，故总采样轨迹数 $N = BG = 256$）；
- $\hat{g}_{\text{REINFORCE}}$：基于 $BG$ 条在线轨迹估算出的策略梯度向量（满足无偏性 $\mathbb{E}[\hat{g}_{\text{REINFORCE}}] = \nabla_\theta J_\theta$）。

从几何直觉上看，沿着 $+\alpha \hat{g}_{\text{REINFORCE}}$ 执行梯度上升，无异于**用标量奖励 $r(y^{(i,j)} \mid x^{(i)})$ 加权的极大似然训练**：凡是拿到高分（$r=1$）的推理轨迹，其每一个输出词元的对数概率都会被向上推高；凡是答错（$r=0$）的轨迹，乘数为 $0$，不产生任何梯度信号。

### 1.3 基线（Baselines）的无偏性证明：为什么减去状态相关常数不改变梯度期望？

朴素 REINFORCE 估计器虽然期望绝对无偏，但在二值或非负奖励下存在两个致命软肋：
1. **单向信号盲区**：当 $r \in \{0, 1\}$ 时，答错的轨迹权重为 $0$，模型无法从高达 $90\%$ 的错误尝试中获得“压低错误路径概率”的负向排斥力；更极端地，假如我们给所有奖励人为加上常数 $+100$（即答对得 $101$ 分、答错得 $100$ 分），朴素 REINFORCE 竟然会把错误回答的概率也拼命往上推（只是比正确回答推得慢 $1\%$）！
2. **极高的蒙特卡洛方差**：高方差会导致每次采样的梯度方向剧烈摇摆，在语言模型庞大的参数空间内极易一步迈崩格式能力。

为了把单向奖励改造为有正有负的相对强弱信号，我们从奖励中减去一个**基线（Baseline）** $b$，构造带基线的策略梯度估计量 $(r(y \mid x) - b) \nabla_\theta \log \pi_\theta(y \mid x)$。例如当 $r \in \{0, 1\}$ 且取 $b = 0.5$ 时，答对轨迹获得 $+0.5$ 的正向拉升，答错轨迹则获得 $-0.5$ 的反向抑制！

**关键数学问题**：凭空减去一个 $b$，会不会把梯度方向搞偏？**定理（官方 PDF 式 16–17）** 告诉我们：**只要基线 $b(x)$ 不依赖于当前采样出的动作/回答 $y$（它可以是全局常数、提示词 $x$ 的任意函数，甚至依赖于当前策略参数 $\theta$），减去 $b(x)$ 后的策略梯度期望就与原梯度分毫不差！**

其证明只需将前文的对数导数技巧**逆向使用**一次。固定任意提示词 $x$，考察得分函数 $\nabla_\theta \log \pi_\theta(y \mid x)$ 在分布 $\pi_\theta(\cdot \mid x)$ 下的期望：

$$
\mathbb{E}_{y \sim \pi_\theta(y \mid x)} \big[ \nabla_\theta \log \pi_\theta(y \mid x) \big] = \sum_{y} \pi_\theta(y \mid x) \frac{\nabla_\theta \pi_\theta(y \mid x)}{\pi_\theta(y \mid x)} = \sum_{y} \nabla_\theta \pi_\theta(y \mid x) = \nabla_\theta \left( \sum_{y} \pi_\theta(y \mid x) \right) = \nabla_\theta (1) = \mathbf{0}
$$

- $\sum_{y} \pi_\theta(y \mid x) = 1$：合法概率分布在全样本空间上的概率质量总和恒等于常数 $1$；
- $\mathbf{0}$：常数 $1$ 对参数向量 $\theta$ 求梯度所得的全零向量（维度为 $P$）。

既然得分函数自身的条件期望恒为零向量，那么对于任何与 $y$ 无关的 $b(x)$，利用期望线性性把 $b(x)$ 提到内层期望 $\mathbb{E}_{y \sim \pi_\theta}$ 之外，交叉项立刻精确归零：

$$
\mathbb{E}_{x \sim \rho} \mathbb{E}_{y \sim \pi_\theta(y \mid x)} \big[ (r(y \mid x) - b(x)) \nabla_\theta \log \pi_\theta(y \mid x) \big] = \nabla_\theta J_\theta - \mathbb{E}_{x \sim \rho} \Big[ b(x) \underbrace{\mathbb{E}_{y \sim \pi_\theta(y \mid x)} [\nabla_\theta \log \pi_\theta(y \mid x)]}_{=\,\mathbf{0}} \Big] = \nabla_\theta J_\theta
$$

### 1.4 `Problem (baseline_calcs)`：策略梯度估计器方差精细推导与“均值基线增方差”悖论（5 分）

#### 1. 问题动机与核心反直觉机制

既然任何不依赖动作的基线 $b$ 都保持期望不变，许多直觉派工程师想当然地认为：“把基线设为奖励的真实总体均值 $b = \mathbb{E}[r]$，肯定总能比不减基线（$b=0$）降低方差，而且肯定就是最小方差最优基线吧？”

2026 春季作业的第一道重磅理论题 **`Problem (baseline_calcs)`（5 分，官方 PDF pp. 10–11）** 正是为了彻底击碎这一错误直觉而设计的！题目构建了一个极简却能求出精确解析闭式解的单参数伯努利策略模型：
- 二元动作空间 $\mathcal{A} = \{0, 1\}$，标量参数 $\theta \in \mathbb{R}$；
- 策略分布为 Sigmoid 函数：$\pi_\theta(A = 1) = p = \sigma(\theta) = \frac{1}{1 + e^{-\theta}}$，从而 $\pi_\theta(A = 0) = 1 - p$；
- 二值指示奖励函数：$r(A) = \mathbb{1}\{A = 1\}$（即 $r(1) = 1, r(0) = 0$，总体期望奖励恰好为 $\mathbb{E}[r(A)] = p$）；
- 独立同分布抽取 $n$ 个动作样本 $A_1, \dots, A_n \stackrel{\text{iid}}{\sim} \pi_\theta$，要求：
  - **(a)** 推导无基线策略梯度估计器 $\hat{g}_0 = \frac{1}{n} \sum_{i=1}^{n} r(A_i) \nabla_\theta \log \pi_\theta(A_i)$ 的方差（用 $n, p$ 表示）；
  - **(b)** 推导带常数基线 $b$ 的估计器 $\hat{g}_b = \frac{1}{n} \sum_{i=1}^{n} (r(A_i) - b) \nabla_\theta \log \pi_\theta(A_i)$ 的一般方差闭式解（用 $n, b, p$ 表示）并讨论其关于 $b$ 的性质；
  - **(c)** 将“总体均值基线” $b = p$ 代入 (b)，与 (a) 的无基线方差做精确代数比较：它是**永远更低、永远更高，还是取决于 $p$ 的取值区间**？

在动手展开折叠框核对答案前，我们先理清破题的三个数学支点与**最优最小方差基线（Optimal Minimum-Variance Baseline）** 的物理本质：

1. **先算准两个动作的得分函数 $\nabla_\theta \log \pi_\theta(A)$**：利用 Sigmoid 导数恒等式 $\sigma'(\theta) = \sigma(\theta)(1 - \sigma(\theta)) = p(1 - p)$，动作 $A=1$ 的得分函数为 $\frac{p(1-p)}{p} = 1 - p$（正值），动作 $A=0$ 的得分函数为 $\frac{-p(1-p)}{1-p} = -p$（负值）。请立刻做一个心算校验：$p(1-p) + (1-p)(-p) = 0$，完美契合 1.3 节“得分函数期望恒为零”定理！
2. **两点随机变量的方差捷径与展开核验**：对于独立同分布样本均值 $\hat{g}_b = \frac{1}{n} \sum_{i=1}^{n} Z_i(b)$，其方差为 $\text{Var}(\hat{g}_b) = \frac{\text{Var}(Z_1(b))}{n} = \frac{\mathbb{E}[Z_1(b)^2] - (\mathbb{E}[Z_1(b)])^2}{n}$。由于单样本梯度贡献 $Z_1(b) = (r(A) - b)\nabla_\theta \log \pi_\theta(A)$ 仅随 $A \in \{1, 0\}$ 取两个可能数值 $v_1$（概率 $p$）与 $v_0$（概率 $1-p$），任何两点分布的方差恒有极简因式分解 $\text{Var}(Z) = p(1-p)(v_1 - v_0)^2$！用它与标准二阶矩减一阶矩平方 $\mathbb{E}[Z^2] - (\mathbb{E}[Z])^2$ 交叉对账，能瞬间发现化简错误！
3. **为什么总体均值 $b = \mathbb{E}[r] = p$ 并非最优基线，甚至在 $p$ 较大时“帮倒忙”？**
   对一般标量参数的一般方差函数 $\text{Var}(Z(b)) = \mathbb{E}\big[(r(A) - b)^2 (\nabla_\theta \log \pi_\theta(A))^2\big] - (\nabla_\theta J_\theta)^2$ 关于 $b$ 求一阶导并令其为零：

$$
\frac{\partial}{\partial b} \mathbb{E}\Big[ (r - b)^2 (\nabla_\theta \log \pi_\theta)^2 \Big] = -2 \, \mathbb{E}\Big[ (r - b) (\nabla_\theta \log \pi_\theta)^2 \Big] = 0 \implies b^* = \frac{\mathbb{E}\big[ r(A) (\nabla_\theta \log \pi_\theta(A))^2 \big]}{\mathbb{E}\big[ (\nabla_\theta \log \pi_\theta(A))^2 \big]}
$$

- $b^*$：使单参数策略梯度估计器方差达到理论最小值的**最优基线**（对于多维参数向量 $\theta \in \mathbb{R}^P$，只需将平方替换为欧氏范数平方 $\|\nabla_\theta \log \pi_\theta(A)\|_2^2$）；
- $(\nabla_\theta \log \pi_\theta(A))^2$：每个动作对应的得分函数平方权重——注意**最优基线绝不是奖励的简单算术期望 $\mathbb{E}[r]$，而是以“对数概率梯度模长平方”为权重的加权奖励期望**！

把本题的数据代入上式一算便知玄机：当模型已经训练得相当准（例如 $p = 0.9$）时，常见好动作 $A=1$ 的得分函数很小（$1 - p = 0.1$），而罕见坏动作 $A=0$ 因为概率仅 $1-p = 0.1$，其对数概率斜率极大（$\lvert -p \rvert = 0.9$）！此时：
- 若不加基线（$b=0$），高斜率的罕见坏动作 $A=0$ 恰好乘上了 $r(0) = 0$ 被静默屏蔽，$Z_0$ 只在 $0.1$（概率 $0.9$）和 $0$（概率 $0.1$）之间轻微波动；
- 若盲目减去总体均值基线 $b = p = 0.9$，罕见坏动作 $A=0$ 被赋予了巨大的负奖励 $(-0.9)$，再乘上它原本就极大的负斜率 $(-0.9)$，单次抽中 $A=0$ 就会爆发出 $Z = +0.81$ 的巨幅尖峰（而抽中 $A=1$ 时 $Z = 0.1 \times 0.1 = 0.01$），导致方差不降反升——在 $p = 0.9$ 时方差竟暴涨至无基线时的 **$64$ 倍**！
- 反观梯度平方加权最优基线 $b^* = \frac{p(1-p)^2}{p(1-p)^2 + (1-p)p^2} = 1 - p = 0.1$：它给罕见高斜率动作高度加权（该动作奖励为 $0$），主动把基线压低到 $0.1$，使得抽中 $A=1$ 时 $Z = (1 - 0.1) \times 0.1 = 0.09$，抽中 $A=0$ 时 $Z = (0 - 0.1) \times (-0.9) = 0.09$——**两个随机分支的梯度估计值竟然恒等，方差直接降为绝对的 $0$**！

![baseline_calcs 闭式解完整推导：最优基线 b=1-p 零方差性质与均值基线 b=p 在 p>2/3 时的方差反超](assets/A5-02-OnPolicy_GRPO实战/baseline_variance_closed_form.png)

来源时间：[00:09:20–00:11:35](https://www.bilibili.com/video/BV1gsxm6QE3s?p=6&t=560) — 读图要点：重点核对图中式 `(b.4)` 至 `(c.2)` 的三步核心代数结论——① 式 `(b.4)` 证明带基线方差关于 $b$ 呈优雅的抛物线 $\text{Var} = \frac{p(1-p)(1-p-b)^2}{n}$，顶点最小值在 $b^* = 1-p$ 处取到 $0$；② 式 `(c.1)` 代入均值基线 $b=p$ 后化简为 $\frac{p(1-p)(1-2p)^2}{n}$；③ 式 `(c.2)` 作差因式分解得到 $\frac{p^2(1-p)(3p-2)}{n}$，清晰揭示临界点为 $p = \frac{2}{3}$（而非许多人误猜的 $\frac{1}{2}$），当 $p = 0.9$ 时方差比值 $\left(\frac{1-2p}{1-p}\right)^2 = (-8)^2 = 64$ 倍！

#### 2. 交付契约与高频代数踩坑自检清单

本题为纯数学推导与定性分析题（5 分，无 `adapters.py` 代码钩子，需写入作业报告 `writeup.pdf`）。

> [!warning] `Problem (baseline_calcs)` 四大高频扣分陷阱自检
> 1. **致命陷阱一：把二阶矩 $\frac{\mathbb{E}[Z^2]}{n}$ 当成方差，漏减一阶矩平方 $\frac{(\mathbb{E}[Z])^2}{n}$！**
>    代入 $b = p$ 时，单样本二阶矩为 $\mathbb{E}[Z_p^2] = p(1-p)^2(1-p)^2 + (1-p)p^2 p^2 = p(1-p)\big[(1-p)^3 + p^3\big]$。历届大量同学忘记减去 $(\mathbb{E}[Z_p])^2 = p^2(1-p)^2$，直接把 $\frac{p(1-p)[(1-p)^3 + p^3]}{n}$ 当作 (c) 问方差提交，进而得出“$p > \frac{1}{2}$ 时方差变大”的错误阈值！务必记住：$(1-p)^3 + p^3 - p(1-p) = 1 - 4p + 4p^2 = (1 - 2p)^2$，真正临界点是 **$p = \frac{2}{3}$**（例如在 $p = 0.6 \in (\frac{1}{2}, \frac{2}{3})$ 处，$\text{Var}(\hat{g}_p) = \frac{0.0096}{n} < \text{Var}(\hat{g}_0) = \frac{0.0384}{n}$，均值基线依然在显著降方差！）。
> 2. **陷阱二：漏除样本容量 $n$**：题目问的是 $n$ 个独立同分布样本均值估计器 $\frac{1}{n}\sum_{i=1}^n Z_i$ 的方差，别忘了 $\text{Var}\big(\frac{1}{n}\sum_{i=1}^n Z_i\big) = \frac{1}{n}\text{Var}(Z_1)$ 分母上的 $n$（而不是 $n^2$）。
> 3. **陷阱三：混淆 $\log$ 底数**：在策略梯度与 PyTorch 中，$\log$ 均指自然对数 $\ln$（底数为 $e$），只有自然对数才满足 $\frac{d}{d\theta}\log \sigma(\theta) = 1 - \sigma(\theta)$。
> 4. **陷阱四：在 (c) 问边界讨论中忽略平凡退化点 $p \in \{0, 1\}$**：严格来说，策略参数 $\theta \in (-\infty, +\infty)$ 时 $p = \sigma(\theta) \in (0, 1)$ 严格开区间；因此 $0 < p < \frac{2}{3}$ 时更低，$p = \frac{2}{3}$ 时相等，$\frac{2}{3} < p < 1$ 时更高。

> [!tip]- 分步推导提示（卡壳时点此展开）
> 1. **预备求导**：先由 $\sigma(\theta) = (1 + e^{-\theta})^{-1}$ 推出 $\sigma'(\theta) = p(1-p)$，再分别写出 $A=1$ 时 $\nabla_\theta \log p = \frac{\sigma'(\theta)}{p} = 1-p$，以及 $A=0$ 时 $\nabla_\theta \log(1-p) = \frac{-\sigma'(\theta)}{1-p} = -p$。
> 2. **求解 (a)**：令 $Z_i = r(A_i)\nabla_\theta \log \pi_\theta(A_i)$。由于 $r(0) = 0$，仅 $A_i = 1$（概率 $p$）贡献非零值 $1-p$。据此写出 $\mathbb{E}[Z_i] = p(1-p)$ 与 $\mathbb{E}[Z_i^2] = p(1-p)^2$，相减后除以 $n$。
> 3. **求解 (b)**：令 $Z_{i,b} = (r(A_i) - b)\nabla_\theta \log \pi_\theta(A_i)$。列出两分支取值：$A_i = 1$（概率 $p$）时取 $(1-b)(1-p)$；$A_i = 0$（概率 $1-p$）时取 $(-b)(-p) = bp$。验证 $\mathbb{E}[Z_{i,b}] = p(1-p)$ 与 $b$ 无关，然后计算 $\mathbb{E}[Z_{i,b}^2] - p^2(1-p)^2$，提出公因式 $p(1-p)$ 后将括号内的二次三项式配方为完全平方 $(1 - p - b)^2$。
> 4. **求解 (c)**：将 $b = p$ 代入 (b) 的完全平方公式得 $(1 - p - p)^2 = (1 - 2p)^2$。计算差值 $\text{Var}(\hat{g}_p) - \text{Var}(\hat{g}_0) = \frac{p(1-p)}{n}\big[(1-2p)^2 - (1-p)^2\big]$，利用平方差公式 $u^2 - v^2 = (u-v)(u+v)$ 秒速因式分解判号！

> [!example]- 完整标准书面答卷与蒙特卡洛数值核验脚本（写完后点此对答案）
> #### 标准书面推导答卷（可直接整理入 `writeup.pdf`）
>
> **预备步：计算各动作的对数策略梯度（Score Function）**
> 已知 $\pi_\theta(A=1) = p = \sigma(\theta) = \frac{1}{1 + e^{-\theta}}$，$\pi_\theta(A=0) = 1 - p$。对 $\sigma(\theta)$ 求导得：
> $$\frac{dp}{d\theta} = \sigma'(\theta) = \frac{e^{-\theta}}{(1 + e^{-\theta})^2} = \sigma(\theta)\big(1 - \sigma(\theta)\big) = p(1 - p)$$
> 由此求得两种动作下的对数似然导数：
> $$\nabla_\theta \log \pi_\theta(1) = \frac{1}{p}\frac{dp}{d\theta} = 1 - p, \qquad \nabla_\theta \log \pi_\theta(0) = \frac{1}{1 - p}\left(-\frac{dp}{d\theta}\right) = -p$$
>
> ---
>
> **(a) 无基线策略梯度估计器的方差**
> 记单样本估计量 $Z_i = r(A_i)\nabla_\theta \log \pi_\theta(A_i)$。因 $r(1) = 1, r(0) = 0$，$Z_i$ 的概率分布为：
> - 以概率 $p$（$A_i = 1$）取值 $1 \cdot (1 - p) = 1 - p$；
> - 以概率 $1 - p$（$A_i = 0$）取值 $0 \cdot (-p) = 0$。
>
> 计算其一阶矩与二阶矩：
> $$\mathbb{E}[Z_i] = p(1 - p) + (1 - p)\cdot 0 = p(1 - p)$$
> $$\mathbb{E}[Z_i^2] = p(1 - p)^2 + (1 - p)\cdot 0^2 = p(1 - p)^2$$
> 因为 $A_1, \dots, A_n \stackrel{\text{iid}}{\sim} \pi_\theta$，样本均值估计器 $\hat{g}_0 = \frac{1}{n}\sum_{i=1}^{n} Z_i$ 的方差为：
> $$\text{Var}(\hat{g}_0) = \frac{\mathbb{E}[Z_i^2] - (\mathbb{E}[Z_i])^2}{n} = \frac{p(1 - p)^2 - p^2(1 - p)^2}{n} = \frac{p(1 - p)^3}{n}$$
>
> ---
>
> **(b) 带常数基线 $b$ 的策略梯度估计器方差与讨论**
> 记单样本估计量 $Z_{i,b} = (r(A_i) - b)\nabla_\theta \log \pi_\theta(A_i)$，其两分支取值为：
> - 以概率 $p$（$A_i = 1$）取值 $(1 - b)(1 - p)$；
> - 以概率 $1 - p$（$A_i = 0$）取值 $(0 - b)(-p) = bp$。
>
> 先核验一阶矩（无偏性）：
> $$\mathbb{E}[Z_{i,b}] = p(1 - b)(1 - p) + (1 - p)bp = p(1 - p)\big[(1 - b) + b\big] = p(1 - p)$$
> 可见期望与基线 $b$ 无关。再计算二阶矩：
> $$\mathbb{E}[Z_{i,b}^2] = p(1 - b)^2(1 - p)^2 + (1 - p)b^2 p^2 = p(1 - p)\Big[(1 - b)^2(1 - p) + b^2 p\Big]$$
> 代入方差公式并对方括号内多项式按 $b$ 的幂次整理配方：
> $$\begin{aligned}
> \text{Var}(\hat{g}_b) &= \frac{\mathbb{E}[Z_{i,b}^2] - (\mathbb{E}[Z_{i,b}])^2}{n} \\
> &= \frac{p(1 - p)}{n} \Big[ (1 - 2b + b^2)(1 - p) + b^2 p - p(1 - p) \Big] \\
> &= \frac{p(1 - p)}{n} \Big[ (1 - p) - 2b(1 - p) + b^2(1 - p + p) - p + p^2 \Big] \\
> &= \frac{p(1 - p)}{n} \Big[ (1 - p)^2 - 2b(1 - p) + b^2 \Big] \\
> &= \frac{p(1 - p)(1 - p - b)^2}{n}
> \end{aligned}$$
> **性质讨论**：
> 1. $\text{Var}(\hat{g}_b)$ 是关于基线 $b$ 的开口向上二次函数；当 $b = 0$ 时精确退化为 (a) 问结果 $\frac{p(1-p)^3}{n}$。
> 2. 当取**梯度平方加权最优基线** $b^* = 1 - p$ 时（注意 $1 - p = \sigma(-\theta)$ 仅依赖策略参数 $\theta$ 而不依赖采样动作 $A_i$，故仍严格无偏），方差达到理论下界 $\text{Var}(\hat{g}_{1-p}) = 0$！此时无论采样到 $A_i=1$ 还是 $A_i=0$，单样本估计值均恒等于真实梯度 $p(1-p)$。
> 3. 当 $b < 0$ 或 $b > 2(1 - p)$ 时，$(1 - p - b)^2 > (1 - p)^2$，不当的基线反而会使方差超过无基线估计器。
>
> ---
>
> **(c) 代入总体均值基线 $b = p$ 后的方差对比**
> 将 $b = p$ 代入 (b) 的闭式解，立得：
> $$\text{Var}(\hat{g}_{b=p}) = \frac{p(1 - p)(1 - 2p)^2}{n}$$
> 将其与 (a) 中无基线方差 $\text{Var}(\hat{g}_0) = \frac{p(1 - p)^3}{n}$ 作差（利用平方差公式 $(1-2p)^2 - (1-p)^2 = (-p)(2-3p)$）：
> $$\text{Var}(\hat{g}_{b=p}) - \text{Var}(\hat{g}_0) = \frac{p(1 - p)}{n}\Big[(1 - 2p)^2 - (1 - p)^2\Big] = \frac{p^2(1 - p)(3p - 2)}{n}$$
> 对于任意非退化策略 $p = \sigma(\theta) \in (0, 1)$，因 $\frac{p^2(1-p)}{n} > 0$，差值符号完全由 $(3p - 2)$ 决定：
> - **当 $0 < p < \frac{2}{3}$ 时**：$\text{Var}(\hat{g}_{b=p}) < \text{Var}(\hat{g}_0)$，总体均值基线有效**降低**了方差（特别在 $p = \frac{1}{2}$ 处，$(1 - 2p)^2 = 0$，均值基线恰与最优基线 $1-p$ 重合，方差降为 $0$）；
> - **当 $p = \frac{2}{3}$ 时**：$\text{Var}(\hat{g}_{b=p}) = \text{Var}(\hat{g}_0) = \frac{2}{81n}$，两者方差**相等**；
> - **当 $\frac{2}{3} < p < 1$ 时**：$\text{Var}(\hat{g}_{b=p}) > \text{Var}(\hat{g}_0)$，总体均值基线反而**增大**了方差！原因在于高胜率区罕见失败动作 $A=0$ 的对数似然梯度幅值 $\lvert -p \rvert$ 远大于成功动作的 $\lvert 1-p \rvert$，减去大基线 $b=p$ 会急剧放大罕见失败分支的梯度尖峰。
>
> ---
>
> #### 补充核验：10 行 Python 蒙特卡洛仿真对账单
> 如果在考场或写作业时想 100% 确信自己的代数没有漏项，可用以下极简脚本在本地 `python3` 秒级验证 $p = 0.6$（降方差区）与 $p = 0.9$（$64$ 倍增方差区）：
>
> ```python
> import numpy as np
>
> rng = np.random.default_rng(42)
> for p in [0.3, 0.6, 2 / 3, 0.9]:
>     n, trials = 16, 200_000
>     A = rng.binomial(1, p, size=(trials, n))
>     score = np.where(A == 1, 1.0 - p, -p)
>     g_no_base = (A * score).mean(axis=1)
>     g_mean_base = ((A - p) * score).mean(axis=1)
>     g_opt_base = ((A - (1.0 - p)) * score).mean(axis=1)
>     print(
>         f"p={p:.3f} | Var(b=0): emp={g_no_base.var():.6f}, th={p*(1-p)**3/n:.6f} | "
>         f"Var(b=p): emp={g_mean_base.var():.6f}, th={p*(1-p)*(1-2*p)**2/n:.6f} | "
>         f"Var(b=1-p): emp={g_opt_base.var():.8f}"
>     )
> ```

### 1.5 从 REINFORCE 到 On-Policy GRPO 的三大改造与期望偏离剖析

既然减去与特定提示词 $x^{(i)}$ 难度相匹配的基线 $b(x^{(i)})$ 能够大幅稳定训练（在模型解题准确率较低的探索早期，相当于 $p < \frac{2}{3}$ 区间，均值基线能强力降方差），在传统 PPO-RLHF 中，人们通常额外训练一个与策略模型同等规模的价值网络（Critic / Value Model $V_\phi(x)$）来预测 $b(x)$，但这会直接让显存占用翻倍！

DeepSeek 团队提出的 **GRPO（Shao et al., 2024；官方 PDF Section 4.1.5–4.1.8）** 彻底砍掉了昂贵的 Critic 网络，直接在朴素 REINFORCE 样本估计器（式 14）上依次施加了**三项组内相对化与归一化改造**：

#### 1. 改造一：组均值基线（Group Mean Baseline）及其 $\frac{G-1}{G}$ 期望缩放严格证明

针对同一道数学题 $x^{(i)}$，既然我们已经并行采样了 $G$ 条回答 $y^{(i,1)}, \dots, y^{(i,G)} \stackrel{\text{iid}}{\sim} \pi_\theta(\cdot \mid x^{(i)})$，最天然的“题目级难度基线”就是这 $G$ 条轨迹的经验平均分 $\mu_i = \frac{1}{G} \sum_{k=1}^{G} r(y^{(i,k)} \mid x^{(i)})$！将其代入式 14 得（官方 PDF 式 20）：

$$
\hat{g}_{\text{group-mean}} = \frac{1}{BG} \sum_{i=1}^{B} \sum_{j=1}^{G} \Big( r\big(y^{(i,j)} \mid x^{(i)}\big) - \mu_i \Big) \nabla_\theta \log \pi_\theta\big(y^{(i,j)} \mid x^{(i)}\big)
$$

**敏锐的读者一定会立刻发问**：慢着！$\mu_i = \frac{1}{G}\big(r(y^{(i,j)} \mid x^{(i)}) + \sum_{k \ne j} r(y^{(i,k)} \mid x^{(i)})\big)$ 里面明明包含了第 $j$ 条回答自己的奖励 $r(y^{(i,j)} \mid x^{(i)})$，它**违反了 1.3 节“基线不依赖于当前动作 $y$”的前提**，期望岂不是歪了？

让我们把 $\mu_i$ 拆成“自身项 $\frac{1}{G} r^{(i,j)}$”与“其余 $G-1$ 条独立兄弟轨迹项 $\frac{1}{G}\sum_{k \ne j} r^{(i,k)}$”，固定提示词 $x$ 对第 $j = 1$ 条轨迹（由对称性，所有 $j \in \{1,\dots,G\}$ 期望完全相同）做一次干净利落的条件期望展开（官方 PDF 式 21–24）：

$$
\begin{aligned}
&\mathbb{E}_{y^{(1)}, \dots, y^{(G)} \stackrel{\text{iid}}{\sim} \pi_\theta(\cdot \mid x)} \left[ \frac{1}{G} \sum_{j=1}^{G} \big( r(y^{(j)} \mid x) - \mu \big) \nabla_\theta \log \pi_\theta(y^{(j)} \mid x) \right] \\
=\;& \mathbb{E}_{y^{(1)}, \dots, y^{(G)}} \left[ \left( \frac{G - 1}{G} r(y^{(1)} \mid x) - \frac{1}{G} \sum_{k=2}^{G} r(y^{(k)} \mid x) \right) \nabla_\theta \log \pi_\theta(y^{(1)} \mid x) \right] \\
=\;& \frac{G - 1}{G} \mathbb{E}_{y^{(1)} \sim \pi_\theta} \big[ r(y^{(1)} \mid x) \nabla_\theta \log \pi_\theta(y^{(1)} \mid x) \big] - \frac{1}{G} \sum_{k=2}^{G} \mathbb{E}_{y^{(k)} \sim \pi_\theta}\big[r(y^{(k)} \mid x)\big] \cdot \underbrace{\mathbb{E}_{y^{(1)} \sim \pi_\theta}\big[\nabla_\theta \log \pi_\theta(y^{(1)} \mid x)\big]}_{=\,\mathbf{0}} \\
=\;& \frac{G - 1}{G} \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)} \big[ r(y \mid x) \nabla_\theta \log \pi_\theta(y \mid x) \big]
\end{aligned}
$$

- $\frac{G-1}{G}$：由于组均值 $\mu_i$ 中有 $\frac{1}{G}$ 的权重来自当前样本自身，该自身项与原奖励合并为 $(1 - \frac{1}{G}) r(y^{(1)} \mid x)$，而其余 $G-1$ 个独立同分布样本因为与 $y^{(1)}$ 相互独立，在关于 $y^{(1)}$ 求内层期望时精确归零！
- **核心推论**：组均值基线**完全没有扭曲真实策略梯度 $\nabla_\theta J_\theta$ 的方向**，仅仅将期望梯度整体乘上了一个已知的正常数因子 $\frac{G-1}{G}$（例如当 $G = 8$ 时为 $\frac{7}{8} = 0.875$），在自适应优化器（如 AdamW）或微调学习率 $\alpha$ 下等价于无偏的“留一法（Leave-One-Out, RLOO）”基线！我们将减去组均值后的相对收益 $r(y^{(i,j)} \mid x^{(i)}) - \mu_i$ 称为**组相对优势（Advantage）**。

#### 2. 改造二：优势标准差归一化（Advantage Standard Deviation Normalization）

标准 GRPO 在减去组均值 $\mu_i$ 后，进一步除以该组的奖励标准差 $\text{std}_i$，定义归一化优势 $A^{(i,j)} = \frac{r(y^{(i,j)} \mid x^{(i)}) - \mu_i}{\text{std}_i + \epsilon}$（官方 PDF 式 25）。

- **不再保持原始目标期望**：因为 $\text{std}_i$ 同时非线性地耦合了组内全部 $G$ 条采样轨迹的奖励，且随着题目正确率 $p_i$ 不同而变化（二值奖励的总体标准差为 $\sqrt{p_i(1 - p_i)}$），除以 $\text{std}_i$ 后，梯度估计器的期望**不再正比于 $\nabla_\theta J_\theta$**！
- **隐式题目重加权效应**：当某道题极简单或极难（如 $8$ 条对 $7$ 条或 $8$ 条仅对 $1$ 条，$\text{std}_i \approx 0.35$）时，较小的分母 $\text{std}_i$ 会**放大**该组的梯度步长，使所有非全对/非全错组的有效更新模长趋于均等（若 $8$ 条全对或全错，则分子 $r - \mu_i = 0$，整组优势与梯度严格为零）。这既是稳定梯度范数的工程技巧，也埋下了“过度聚焦极端题”的理论争议（我们将在下一篇 `A5-03` 的 Dr. GRPO 消融中亲手实测拆解！）。

#### 3. 改造三：序列长度归一化（Sequence Length Normalization）与完整 On-Policy GRPO 算法

将轨迹对数似然 $\log \pi_\theta(y^{(i,j)} \mid x^{(i)})$ 沿自回归时间步展开为 $\sum_{t=1}^{\text{len}(y^{(i,j)})} \log \pi_\theta(y^{(i,j)}_t \mid x^{(i)}, y^{(i,j)}_{<t})$ 后，标准 GRPO 继承了早期 LLM-PPO 的习惯，在每条轨迹的词元对数概率之和前面额外乘上了**回答词元长度的倒数 $\frac{1}{\text{len}(y^{(i,j)})}$**，最终组装成 **Algorithm 1（On-Policy GRPO，官方 PDF 式 28–31）**：

$$
\hat{g}_{\text{GRPO-on-policy}} = \frac{1}{BG} \sum_{i=1}^{B} \sum_{j=1}^{G} \frac{1}{\text{len}\big(y^{(i,j)}\big)} \sum_{t=1}^{\text{len}(y^{(i,j)})} \left( \frac{r\big(y^{(i,j)} \mid x^{(i)}\big) - \mu_i}{\text{std}_i + \epsilon} \right) \nabla_\theta \log \pi_\theta\Big( y^{(i,j)}_t \,\Big|\, x^{(i)}, y^{(i,j)}_{<t} \Big)
$$

- $\text{len}(y^{(i,j)})$：第 $i$ 道题第 $j$ 条采样回答所含的**真实输出词元个数**（对应代码中的 `response_mask.sum()`，严禁把提示词或右侧 Padding 算进去！）；
- $\epsilon$：防止组内全部回答得分相同（$\text{std}_i = 0$）时发生 `0 / 0 = NaN` 的微小正数（即 `advantage_eps`，默认 $10^{-6}$）。

> [!note] 序列长度归一化 $\frac{1}{\text{len}(y)}$ 的双刃剑效应（提前埋下 `A5-03` 伏笔）
> 乘上 $\frac{1}{\text{len}(y)}$ 同样进一步偏离了原始期望梯度 $\nabla_\theta J_\theta$：它使得短回答中的单个词元获得比长回答词元更大的权重。
> - **当优势为正（$A > 0$，答对时）**：模型更偏爱**简短精悍的正确解答**（单 Token 正向激励更高），抑制无意义的废话铺垫；
> - **当优势为负（$A < 0$，答错时）**：反直觉的副作用出现了——把同样一个负优势 $-0.5$ 分摊到 $500$ 个词元的冗长错误回答上（每词元惩罚 $-0.001$），比集中在 $50$ 个词元的简短错误回答上（每词元惩罚 $-0.01$）更“不痛”！这解释了为何我们在第三章实测中会观察到**答错样本的平均长度显著高于答对样本**。在 Section 4 中，我们必须严格遵循原版 GRPO 实现该序列长度归一化；到了 Section 5（`A5-03`），我们将对比常数归一化的 Dr. GRPO。

综合上述三大改造，**On-Policy（同策略）GRPO** 的核心纪律在于：**“一轮采样、一次更新、立刻同步”**——每一轮迭代采样出的 $B \times G$ 条轨迹，**只被用于更新一次模型参数 $\theta_k \to \theta_{k+1}$**，随后该批轨迹立即作废，下一轮必须从刚刚更新完的新策略 $\pi_{\theta_{k+1}}$ 中重新在线采样（因采样分布与求导分布严格一致 $\pi_{\text{old}} \equiv \pi_\theta$，重要性采样比恒为 $1$，故无需 PPO 裁剪项）：

![On-Policy GRPO 两轮完整生命周期流程图与官方 Algorithm 1 伪代码对照](assets/A5-02-OnPolicy_GRPO实战/on_policy_grpo_lifecycle_algo1.png)

来源时间：[00:06:40–00:08:55](https://www.bilibili.com/video/BV1gsxm6QE3s?p=7&t=400) — 读图要点：对照左图两轮生命周期与右图官方 `Algorithm 1`（注意作业五标准 GRPO **不添加底部的可选 $\beta \mathbb{D}_{\text{KL}}$ 惩罚项**，即 $\beta = 0$）：Round 1 从初始基座 $\pi_{\theta_0}$ 对 $B$ 道题各采 $G$ 条回答，经组内 $\frac{r - \mu}{\sigma}$ 归一化算出 $\hat{A}^{(1)}$ 并单步梯度上升得到新策略 $\pi_{\theta_1}$；进入 Round 2 时，采样引擎必须立刻切换至最新权重 $\pi_{\theta_1}$ 重新生成全新轨迹，绝不复用 Round 1 的陈旧轨迹。

### 自测

在进入第二章动手写代码前，请合上推导过程，独立思考并回答以下两道变式诊断题：

1. **留一法（RLOO）无偏修正变式**：在 1.5 节中我们证明了，当使用包含全部 $G$ 条样本的组均值 $\mu_i = \frac{1}{G}\sum_{k=1}^{G} r^{(i,k)}$ 作为基线（且不除以 $\text{std}_i$、不除以 $\text{len}(y)$）时，策略梯度估计器的期望等于 $\frac{G-1}{G} \nabla_\theta J_\theta$。如果要求你只修改组均值优势系数（不改采样大小 $G \ge 2$），如何让该估计器的期望**严格等于** $1 \cdot \nabla_\theta J_\theta$（无任何常数缩放偏差）？它与统计机器学习中的留一法基线 $b^{(-j)}_i = \frac{1}{G-1}\sum_{k \ne j} r^{(i,k)}$ 有何精确代数关系？
2. **全对 / 全错组在 GRPO 中的命运**：假设 $G = 8$，在第 $35$ 步训练的 $B = 32$ 道题中，有 $20$ 道难题模型 $8$ 次尝试全错（$r = [0,\dots,0]$），有 $4$ 道极简题模型 $8$ 次尝试全对（$r = [1,\dots,1]$），仅有 $8$ 道中等题有对有错。请问那 $24$ 道“全错或全对”的组在 `grpo_train_step` 中贡献的梯度是多少？如果把 `advantage_eps = 1e-6` 误写成了 `0.0`，会发生什么灾难？

### 参考解答

1. **无偏修正与留一法（RLOO）精确等价证明**：
   只需将中心化优势乘以常数 $\frac{G}{G-1}$！因为对于任意第 $j$ 条轨迹：
   $$\frac{G}{G - 1}\left( r^{(i,j)} - \frac{1}{G}\sum_{k=1}^{G} r^{(i,k)} \right) = \frac{G}{G - 1}\left( \frac{G - 1}{G} r^{(i,j)} - \frac{1}{G}\sum_{k \ne j} r^{(i,k)} \right) = r^{(i,j)} - \underbrace{\frac{1}{G - 1}\sum_{k \ne j} r^{(i,k)}}_{b^{(-j)}_i}$$
   这揭示了一个美妙的恒等式：**包含自身的组均值中心化 $(r^{(i,j)} - \mu_i)$，在代数上严格等于完全剔除自身后的无偏留一法优势 $(r^{(i,j)} - b^{(-j)}_i)$ 乘以常数 $\frac{G-1}{G}$**！若你在代码中进一步除以同一组标准差 $\text{std}_i$，分子分母中的任何正常数缩放都会约掉（当 $\epsilon \to 0$ 时）。
2. **全对/全错组的零梯度退化与 `0/0 = NaN` 灾难**：
   当组内 $8$ 条回答全为 $0$ 或全为 $1$ 时，组均值 $\mu_i$ 分别等于 $0$ 或 $1$，导致组内每一条样本的分子 $r^{(i,j)} - \mu_i \equiv 0$，且组标准差 $\text{std}_i \equiv 0$。
   - **正常加了 `advantage_eps = 1e-6` 时**：优势为 $\frac{0}{0 + 10^{-6}} = 0.0$，这 $24$ 个组（共 $192$ 条轨迹）虽然照常流过前向与反向传播，但产生的梯度严格为 $\mathbf{0}$，**真正驱动参数更新的有效信号 $100\%$ 来自那 $8$ 个“既有对又有错”的边界组**！这也解释了为什么训练最开始前十几步若每组全错，Loss 和 Grad Norm 会一直贴在 $0$ 附近，直到某一步偶然蒙对第一道题才突然点火起飞。
   - **若漏加 `advantage_eps`（写成 `/ std`）**：全错或全对组会触发浮点数 `0.0 / 0.0 = NaN`；一旦哪怕一个微批次里混入一个 `NaN`，反向传播会瞬间将全模型 $1.48\text{B}$ 参数污染为 `NaN`，整轮训练当场报废！

### 本章小结

- **适用条件与核心桥梁**：当评估指标不可微或动作经离散采样产生时，对数导数恒等式 $\nabla_\theta \pi_\theta = \pi_\theta \nabla_\theta \log \pi_\theta$ 将“对奖励求导”转化为“以奖励加权对策略自身对数似然求导”。
- **基线方差铁律**：与动作无关的基线 $b(x)$ 严格保期望（因 $\mathbb{E}[\nabla_\theta \log \pi_\theta] = \mathbf{0}$），但**总体均值基线并非最小方差最优基线**——在二元伯努利策略下，最优基线为 $b^* = 1 - p$（方差归零），而均值基线 $b = p$ 在高胜率区 $p > \frac{2}{3}$ 会因放大罕见失败动作的高斜率得分函数而使方差反超无基线估计器。
- **On-Policy GRPO 三要素**：组均值中心化（保方向，期望缩放 $\frac{G-1}{G}$）、组标准差归一化（平衡各组梯度量级，偏离原期望）与序列长度归一化 $\frac{1}{\text{len}(y)}$（平衡长短句梯度，偏离原期望），配合每步仅单次更新即热同步权重的同策略循环。

---

## 第二章 On-Policy GRPO 七大核心工程原语逐行实现与单测验收（Section 4.2）

### 2.1 四大工程子系统鸟瞰、张量流转总图与 `adapters.py` 契约总表

从第一章的 **Algorithm 1（式 28）** 走向可运行的 PyTorch + vLLM 强化学习系统，官方题面 Section 4.2（pp. 13–24）将整个单步更新解耦为**四大职责正交的子系统、共计 7 道必过单元测试的工程原语（合计 10.5 分）**。我们先通过原片 P8 的模块化结构图建立全局视野：

![On-Policy GRPO 四大代码子系统模块耦合关系图](assets/A5-02-OnPolicy_GRPO实战/grpo_four_modules_overview.png)

来源时间：[00:00:15–00:02:45](https://www.bilibili.com/video/BV1gsxm6QE3s?p=8&t=15) — 读图要点：追踪虚线框内单次迭代的闭环流向——左列 `vLLM 采样 (3.2.2)` 接收最新策略权重并高并发吐出纯文本回答；中列 `模型与分词 (3.2.1)` 将文本对齐切分为 `input_ids / labels / response_mask` 并经 HuggingFace 模型前向算出带梯度的条件对数概率 $\log \pi_\theta$；右列 `GRPO 组件 (3.2.3)` 完成规则判题、组内 $\frac{r - \mu}{\sigma}$ 归一化、逐词元代理损失构造与序列级掩码聚合；底部 `单步训练 (3.2.4)` 以微批次重加权执行 `.backward()`、梯度裁剪与 `optimizer.step()`，再把新权重回传左列完成闭环。

为了让你在写每一个函数时对输入输出张量的 **精确维度（Shape）、数据类型（Dtype）、设备（Device）以及梯度追踪状态（`requires_grad`）** 了如指掌，我们将全部 7 个算子与双卡 NCCL 同步串联为如下完整的数据流蓝图：

![补充示意图：On-Policy GRPO 七大工程原语张量维度流转与双卡 NCCL 同步总图](assets/A5-02-OnPolicy_GRPO实战/a5_02_on_policy_grpo_dataflow.svg)

在本章中，建议在 `cs336_alignment/grpo.py` 中集中实现这 7 个核心函数，并在 `tests/adapters.py` 中逐一接入以下 **2026 春季官方测试钩子**（注意：所有函数名、关键字参数默认值及返回元组结构必须与下表 100% 严格对齐！）：

| 序号 | 官方题号 (`Problem`) | 分值 | `tests/adapters.py` 钩子函数名 | 核心输入 / 输出张量契约 | 官方单测验收命令 |
| :---: | :--- | :---: | :--- | :--- | :--- |
| ① | `tokenize_prompt_and_output` | 1.0 | `run_tokenize_prompt_and_output` | `list[str]` $\times 2 \to$ `dict` 含 `input_ids`, `labels`, `response_mask` 均为 `(N, L_max - 1)` | `uv run pytest -k test_tokenize_prompt_and_output` |
| ② | `get_response_log_probs` | 1.0 | `run_get_response_log_probs` | `(B_k, S)` $\to$ `dict` 含 `"log_probs"` `(B_k, S)` 及可选 `"token_entropy"` `(B_k, S)` | `uv run pytest -k test_get_response_log_probs` |
| ③ | `compute_rollout_rewards` | 1.0 | `run_compute_rollout_rewards` | `list[str]` $\times 2 \to$ `(raw_rewards: (N,), metadata: dict)`（必含均值总分与格式分） | `uv run pytest -k compute_rollout_rewards` |
| ④ | `compute_group_normalized_rewards_grpo` | 1.0 | `run_compute_group_normalized_rewards` | `(N,)` reshape `(B, G)` $\to$ `(advantages: (N,), metadata: dict)`（必用默认 `torch.std`） | `uv run pytest -k compute_group_normalized_rewards_grpo` |
| ⑤ | `compute_policy_gradient_loss_on_policy` | 1.0 | `run_compute_policy_gradient_loss` | `adv: (B_k,)` 或 `(B_k, 1)`, `log_probs: (B_k, S)` $\to$ `(per_token_loss: (B_k, S), meta)` | `uv run pytest -k test_compute_policy_gradient_loss_on_policy` |
| ⑥ | `aggregate_loss_across_microbatch_sequence` | 0.5 | `run_aggregate_loss_across_microbatch` | `per_token_loss: (B_k, S)`, `mask: (B_k, S)` $\to$ 可反传标量 `loss: ()` | `uv run pytest -k test_aggregate_loss_across_microbatch_sequence` |
| ⑦ | `grpo_train_step_standard_on_policy` | 5.0 | `run_grpo_train_step` | 整批 `N` 条轨迹拆 `grad_accum_steps` 微批次乘 `B_k / N` 反传 + 裁剪更新 $\to (loss, meta)$ | `uv run pytest -k test_grpo_train_step_standard_on_policy` |

在开始编写第 ① 题之前，留意官方 `cs336_alignment/checkpoint.py` 提供的 HuggingFace 模型加载脚手架（PDF pp. 13–14）：训练侧直接以 `torch.bfloat16` 加载 `allenai/OLMo-2-0425-1B`，并在 GPU 上启用 `attn_implementation="flash_attention_2"`（若在本地 Mac CPU 跑单测则自动回退 `"eager"`；在实验室 RTX 3090 Ampere 架构上原生支持硬件 BF16 与 FlashAttention-2，若未编译 `flash-attn` 也可无缝切换为 PyTorch 2.x 内置融合核 `"sdpa"`）。

---

### 2.2 `Problem (tokenize_prompt_and_output)`：独立无特殊符分词、错位切片与 `response_mask` 构造（1 分）

#### 1. 问题动机与核心边界机制

在自回归因果语言模型训练中，输入给模型的序列是**提示词 $x$ 与采样回答 $y$ 的拼接**，但我们在计算策略梯度 $\sum_{t=1}^{\text{len}(y)} A \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})$ 时，**只允许对模型生成的回答词元 $y_t$ 求损失，绝不能把提示词 $x$ 或右侧补齐的 `<pad>` 词元混入梯度**！

这里潜藏着一个极其隐蔽的 **BPE 分词边界合并陷阱（Tokenization Boundary Merge Bug）**：
假设提示词 `prompt` 以尾随空格结尾（如 `"1 + 1 = "`），模型回答 `output` 为 `"2"`。
- **错误做法（先拼字符串再统一分词 `tokenizer(prompt + output)`）**：BPE 分词器看到 `" 2"` 连在一起，会直接将其合并编码为单个带前导空格的词元 `Ġ2`（例如单 ID `[17]`）！此时回答部分和提示词末尾的空格彻底粘连成了同一个 Token，你根本无法划出精确的 `prompt` 与 `output` 词元分界线，更致命的是——这与推理阶段 vLLM 先编码完 `prompt_ids`、再从 `prompt_ids` 末尾逐个吐出 `output_ids` 的真实采样条件分布**完全错位**！
- **2026 官方强制规范（PDF p. 14）**：**必须对 `prompt_strs` 和 `output_strs` 分别独立调用分词器，且显式指定 `add_special_tokens=False`，然后直接将两个整数列表首尾相接 `prompt_ids + output_ids`**（中间严禁插入任何 BOS、EOS 或分隔符！）。

完成独立分词拼接后，针对批内长短不一的序列，设批内最长拼接长度为 $L_{\max} = \max_i (\lvert p_i \rvert + \lvert o_i \rvert)$。我们需要在右侧补齐 `pad_token_id` 至长度 $L_{\max}$，并执行标准的自回归**“输入舍尾、标签去头”错位切片（Shift-by-One Slicing）**：

![tokenize_prompt_and_output 独立分词拼接、右填充与错位掩码切片完整追踪图解](assets/A5-02-OnPolicy_GRPO实战/tokenize_shift_and_response_mask.png)

来源时间：[00:04:50–00:08:05](https://www.bilibili.com/video/BV1gsxm6QE3s?p=8&t=290) — 读图要点：重点核对左中 `Step 2` 中较短样本 `[1]`（`prompt_ids=[90]`, `output_ids=[56]`, 补两个 `0` 得 `complete[1] = [90, 56, 0, 0]`，未切片前掩码为 `[0, 1, 0, 0]`）的下标错位对应关系——`input_ids = complete[:, :-1]` 取 `[90, 56, 0]`，当模型在下标 $0$ 读入提示词末尾词元 `90` 时，它预测的目标恰是 `labels = complete[:, 1:]` 在下标 $0$ 处的第一个回答词元 `56`！因此，`response_mask` **必须与 `labels` 执行完全相同的去头切片 `mask[:, 1:]`**（得到 `[1, 0, 0]`），才能精准标出 `labels` 中哪些位置属于真实回答！

用数学下标做一次零歧义校验：设第 $b$ 条样本的提示词词元数为 $L_p = \lvert p_b \rvert \ge 1$，回答词元数为 $L_o = \lvert o_b \rvert$，右侧填充词元数为 $L_{\text{pad}} = L_{\max} - L_p - L_o \ge 0$。在完整序列 `complete`（长度 $L_{\max}$）中，回答词元位于下标区间 $[L_p,\, L_p + L_o - 1]$。经过去头切片 `labels = complete[1:]`（长度 $L_{\max} - 1$）后，原下标整体左移 $1$ 位，回答词元在 `labels` 与 `response_mask` 中的精确下标区间变为：

$$
\text{response\_mask}[b, t] = \begin{cases} 1 \text{ (或 } \texttt{True}\text{)}, & \text{若 } L_p - 1 \le t \le L_p + L_o - 2 \\ 0 \text{ (或 } \texttt{False}\text{)}, & \text{其他位置（含 Prompt 内部预测位与右侧 Padding 位）} \end{cases}
$$

- $L_p - 1$：在 `input_ids` 中恰对应提示词的**最后一个词元** $p_b[L_p - 1]$，而在 `labels` 中恰对应模型吐出的**第一个回答词元** $o_b[0]$！
- 特殊边界检视：如果某条提示词极短仅有 $L_p = 1$ 个词元（如上图 `complete[1]`），则 $L_p - 1 = 0$，`response_mask` 从下标 $0$ 开始即为 $1$；如果某条异常样本 `output_str == ""`（空回答 $L_o = 0$），区间 $[L_p - 1, L_p - 2]$ 为空集，`response_mask` 该行全为 $0$，逻辑依然天衣无缝！

#### 2. `adapters.py` 接线契约与集群单测命令

- **官方推荐函数签名（PDF p. 14）**：
  ```python
  def tokenize_prompt_and_output(
      prompt_strs: list[str],
      output_strs: list[str],
      tokenizer: PreTrainedTokenizer,
  ) -> dict[str, torch.Tensor]:
  ```
- **返回字典精确契约**：
  - `"input_ids"`：`torch.LongTensor`，形状 `(batch_size, L_max - 1)`，拼接并右补齐后的 Token ID 切掉最后一列；
  - `"labels"`：`torch.LongTensor`，形状 `(batch_size, L_max - 1)`，拼接并右补齐后的 Token ID 切掉第一列；
  - `"response_mask"`：`torch.Tensor`（`torch.bool` 或 `0/1` 整型/浮点型均可，注意 PDF p. 14 正文描述为 *"a boolean mask, aligned with the shifted labels, that is True exactly where the label token comes from the response and False for prompt and padding positions"*，而 `pytest` 单测中用布尔或 `0/1` 掩码对比均兼容；返回 `torch.bool` 最契合官方类型语义，下游算损失时统一 `.to(loss.dtype)` 即可！），形状 `(batch_size, L_max - 1)`。
- **`tests/adapters.py` 钩子接线**：在 `run_tokenize_prompt_and_output(prompt_strs, output_strs, tokenizer)` 中直接转发调用你的 `tokenize_prompt_and_output`。
- **验收命令**（无需 GPU，登录节点或本地秒过）：
  ```bash
  uv run pytest -k test_tokenize_prompt_and_output
  ```

#### 3. 高频踩坑自检清单

> [!warning] `tokenize_prompt_and_output` 四大挂单测陷阱
> 1. **未关闭 `add_special_tokens=False`**：许多 HuggingFace 分词器（如 Llama / Gemma / 部分 BPE 分词器）默认会在每次 `encode` 开头自动插入 `<bos>`！如果不传 `add_special_tokens=False`，`output_ids` 开头会被硬塞一个 `<bos>`，拼接处多出一个幽灵特殊词元，`input_ids` 和 `labels` 长度全部比标准答案多 $1$，单测当场失败！
> 2. **`pad_token_id` 为 `None` 导致 `torch.tensor` 报错**：部分预训练基座分词器的 `tokenizer.pad_token_id` 默认是 `None`。务必兜底：`pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id`（若仍为 `None` 则兜底 `0`）。
> 3. **`response_mask` 错与 `input_ids` 对齐（切了尾巴 `[:, :-1]` 而非切头 `[:, 1:]`）**：如果写成了 `mask[:, :-1]`，掩码整体向右偏移 $1$ 位——提示词最后一个词元没被用来预测第一个回答词元，反而把回答结束后的第一个 `<pad>` 算进了损失！这会让模型疯狂学习在回答末尾预测 `<pad>`，直接毁掉生成终止行为。
> 4. **误用分词器自带的左填充（Left Padding）**：生成推理时常用左填充，但训练算 `input_ids / labels` 时**必须在右侧填充（Right Padding）**！若左填充且未调整掩码，所有位置都会错乱。自己用 Python 列表 `p + o + [pad_id] * pad_len` 显式右补齐最稳妥、最透明。

> [!tip]- 分步实现提示（卡壳时点此展开）
> 1. 校验 `len(prompt_strs) == len(output_strs)`（若为空列表可提前保护）。
> 2. 批量或逐条独立分词：`prompt_ids_list = [tokenizer.encode(p, add_special_tokens=False) for p in prompt_strs]`，同理得到 `output_ids_list`。
> 3. 计算拼接后最大长度：`max_len = max(len(p) + len(o) for p, o in zip(prompt_ids_list, output_ids_list))`，并安全获取 `pad_id`。
> 4. 遍历每对 `(p_ids, o_ids)`：计算 `pad_len = max_len - len(p_ids) - len(o_ids)`；构造完整序列 `full_ids = p_ids + o_ids + [pad_id] * pad_len`，以及未移位完整掩码 `full_mask = [False] * len(p_ids) + [True] * len(o_ids) + [False] * pad_len`。
> 5. 转为二维张量 `full_ids_tensor`（`dtype=torch.long`）和 `full_mask_tensor`（`dtype=torch.bool`），返回 `{"input_ids": full_ids_tensor[:, :-1], "labels": full_ids_tensor[:, 1:], "response_mask": full_mask_tensor[:, 1:]}`。

> [!example]- 完整参考实现与具体数值状态追踪（写完后点此对答案）
> ```python
> import torch
> from transformers import PreTrainedTokenizer
>
>
> def tokenize_prompt_and_output(
>     prompt_strs: list[str],
>     output_strs: list[str],
>     tokenizer: PreTrainedTokenizer,
> ) -> dict[str, torch.Tensor]:
>     """
>     独立对 prompt 与 output 分词（不插入任何特殊 token），直接拼接并右填充后，
>     构造长度为 max_len - 1 的 input_ids、labels 及严格对齐 labels 的 response_mask。
>     """
>     if len(prompt_strs) != len(output_strs):
>         raise ValueError(
>             f"prompt_strs ({len(prompt_strs)}) 与 output_strs ({len(output_strs)}) 长度不一致"
>         )
>     if len(prompt_strs) == 0:
>         empty_long = torch.empty((0, 0), dtype=torch.long)
>         empty_bool = torch.empty((0, 0), dtype=torch.bool)
>         return {
>             "input_ids": empty_long,
>             "labels": empty_long,
>             "response_mask": empty_bool,
>         }
>
>     # 1. 分别独立分词，严禁添加 BOS/EOS 等特殊词元
>     prompt_ids_list: list[list[int]] = [
>         tokenizer.encode(p, add_special_tokens=False) for p in prompt_strs
>     ]
>     output_ids_list: list[list[int]] = [
>         tokenizer.encode(o, add_special_tokens=False) for o in output_strs
>     ]
>
>     # 2. 计算拼接后的批内最大序列长度 L_max 与安全填充符 ID
>     max_len = max(len(p) + len(o) for p, o in zip(prompt_ids_list, output_ids_list))
>     pad_id = tokenizer.pad_token_id
>     if pad_id is None:
>         pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
>
>     # 3. 逐样本直接拼接并执行右侧补齐，同步构建未移位掩码
>     complete_ids: list[list[int]] = []
>     complete_masks: list[list[bool]] = []
>     for p_ids, o_ids in zip(prompt_ids_list, output_ids_list):
>         pad_len = max_len - len(p_ids) - len(o_ids)
>         complete_ids.append(p_ids + o_ids + [pad_id] * pad_len)
>         complete_masks.append(
>             [False] * len(p_ids) + [True] * len(o_ids) + [False] * pad_len
>         )
>
>     full_ids_tensor = torch.tensor(complete_ids, dtype=torch.long)    # (B, max_len)
>     full_mask_tensor = torch.tensor(complete_masks, dtype=torch.bool) # (B, max_len)
>
>     # 4. 错位切片：input_ids 舍尾，labels 与 response_mask 同步去头
>     return {
>         "input_ids": full_ids_tensor[:, :-1],
>         "labels": full_ids_tensor[:, 1:],
>         "response_mask": full_mask_tensor[:, 1:],
>     }
> ```
>
> **逐行状态追踪核验**：
> 设 `batch_size = 2`，`pad_id = 0`：
> - 样本 0：`p_ids = [12, 34]`, `o_ids = [56, 78]` $\implies$ 长度 $4$；
> - 样本 1：`p_ids = [90]`, `o_ids = [56]` $\implies$ 长度 $2$，故 $L_{\max} = 4$，样本 1 需补 `pad_len = 2` 个 `0`。
> - 补齐后 `full_ids_tensor = [[12, 34, 56, 78], [90, 56, 0, 0]]`，`full_mask_tensor = [[F, F, T, T], [F, T, F, F]]`。
> - 切片输出（形状均为 `(2, 3)`）：
>   - `input_ids = [[12, 34, 56], [90, 56, 0]]`
>   - `labels = [[34, 56, 78], [56, 0, 0]]`
>   - `response_mask = [[F, T, T], [T, F, F]]` —— 凡 `True` 处对应的 `labels` 元素恰为样本 0 的 `[56, 78]` 与样本 1 的 `[56]`，零错位！

---

### 2.3 `Problem (get_response_log_probs)`：FP32 条件对数概率提取与数值稳定逐词元香农熵（1 分）

#### 1. 问题动机、数值稳定性与显存优化机制

拿到形状为 `(B, S)` 的 `input_ids` 与 `labels` 后，下一步是通过因果语言模型前向计算 `logits = model(input_ids).logits`（形状 `(B, S, V)`，词表维度 $V \approx 100,278$），从中提取每个位置真实目标词元 `labels[b, t]` 的条件对数概率 $\log \pi_\theta(x_t \mid x_{<t})$，并在 `return_token_entropy=True` 时一并计算每个位置上下一词元预测分布的**香农熵（Shannon Entropy）** $H_t$。

为何强化学习必须实时监控词元熵 $H_t$？在 RLVR 训练中，模型极易在某几步尝到甜头后发生**熵坍缩（Entropy Collapse）**——把所有概率质量押注在单一套路词元上（$H_t \to 0$），彻底丧失探索新解题路径的多样性；反之若学习率过大打崩模型，分布退化为均匀乱吐词元，$H_t$ 又会飙升至 $\ln V \approx 11.5$。

![get_response_log_probs 中 log_softmax + gather 提取真实词元概率与逐位置香农熵计算图解](assets/A5-02-OnPolicy_GRPO实战/gather_logprobs_and_token_entropy.png)

来源时间：[00:14:20–00:17:25](https://www.bilibili.com/video/BV1gsxm6QE3s?p=8&t=860) — 读图要点：对照图中 `Step 3` 与 `Step 4` 两条计算支路——`Step 3` 先将 BF16 `logits` 升精度至 FP32 做 `F.log_softmax(..., dim=-1)`，再用 `labels.unsqueeze(-1)` 在最后一维词表轴执行 `.gather(-1, ...)` 并 `.squeeze(-1)` 抽取出 `(B, S)` 的条件对数概率；`Step 4` 展示了逐位置词元熵 $H_t = -\sum_{v=1}^{V} p_{t,v} \log p_{t,v}$ 在词表维度的归约语义。

这里有两个**决定线上 24GB 显卡生死的工程细节**（补充推导与显存深度优化）：

1. **为什么必须先 `.float()` 再做对数 Softmax？**
   在 `torch.bfloat16` 下，尾数位仅有 7 bit（有效十进制精度约 2~3 位），当词表大小 $V = 100,278$ 时，直接在 BF16 上计算 `log_softmax` 或求熵会产生不可忽视的舍入误差甚至梯度下溢。转为 FP32 计算不仅让单测浮点误差稳稳落在 $10^{-6}$ 以内，也是工业界（verl / OpenRLHF / TRL）的标配铁律。
2. **如何既彻底杜绝 `0 * (-inf) = NaN`、又比朴素写法省下数 GB 显存峰值？**
   观察位置 $(b, t)$ 的原始 FP32 Logits 向量 $z \in \mathbb{R}^V$。设对数配分函数（Log-Partition Function）为 $\log Z = \text{logsumexp}(z) = \log \sum_{v=1}^{V} e^{z_v}$，则对数概率为 $\log p_v = z_v - \log Z$，概率为 $p_v = \text{softmax}(z)_v = e^{z_v - \log Z}$。
   - **隐患写法 A**：先算 `probs = F.softmax(z, dim=-1)`，再算 `-torch.sum(probs * torch.log(probs), dim=-1)`。一旦某个极端冷门词元的 $p_v$ 在浮点数中下溢为精确的 `0.0`，`torch.log(0.0)` 产生 `-inf`，IEEE 754 规定 **`0.0 * (-inf) = NaN`**，直接炸毁整张熵图！
   - **原片基础写法 B**：先算 `log_p = F.log_softmax(z, dim=-1)`（因为即使 $z_v = -100$，$\log p_v \approx -110$ 仍是有限负数，极难变成 `-inf`），再算 `-(log_p.exp() * log_p).sum(dim=-1)`。只要 `logits` 本身不含 `-inf` 掩码，写法 B 数值正确；但如果遇到带 `-inf` 词表掩码的输入，`exp(-inf) * (-inf)` 依然会触发 `0 * (-inf) = NaN`，而且它需要在内存中同时驻留 `logits_fp32`、`log_p`、`log_p.exp()` 和乘积张量共 **4 份形状为 `(B_k, S, 100278)` 的庞大 FP32 三维张量**！
   - **工业级代数恒等式最优写法 C（零 `-inf` 乘法 + 极低显存峰值）**：将 $\log p_v = z_v - \log Z$ 直接代入香农熵定义式并利用 $\sum_{v=1}^{V} p_v = 1$ 展开：

$$
H(p) = -\sum_{v=1}^{V} p_v \log p_v = -\sum_{v=1}^{V} p_v (z_v - \log Z) = \log Z \underbrace{\sum_{v=1}^{V} p_v}_{=\,1} - \sum_{v=1}^{V} p_v z_v = \text{logsumexp}(z) - \sum_{v=1}^{V} \text{softmax}(z)_v \cdot z_v
$$

- $z_v$：词表第 $v$ 个词元在位置 $(b, t)$ 的 FP32 Logit 标量；
- $\text{logsumexp}(z)$：沿词表维计算的 $\log \sum_{v=1}^V e^{z_v}$，形状为 `(B, S)`；
- $H(p)$：位置 $(b, t)$ 的下一词元预测分布香农熵（单位：奈特 $\text{nats}$，满足 $0 \le H(p) \le \ln V$）。

看！不仅目标词元的对数概率可以直接由 **`gather(z, label) - logsumexp(z)`** 一步算出（完全免去实例化整个 `(B, S, V)` 的 `log_probs_all` 大张量！），而且当 `return_token_entropy=True` 时（注意单测可能会验证 `token_entropy` 的值或可微性，正常保留梯度图或在 `torch.no_grad()` 下按需调用均可，保持原张量运算链即可天然支持两者），使用上述 `logsumexp` 恒等式（或用 `torch.special.entr` / `F.softmax` 点乘有限 `z`）在有限 `logits` 下**永远不会出现 `0 * (-inf)`**！

#### 2. `adapters.py` 接线契约与集群单测命令

- **官方推荐函数签名（PDF p. 15）**：
  ```python
  def get_response_log_probs(
      model: PreTrainedModel,
      input_ids: torch.Tensor,
      labels: torch.Tensor,
      return_token_entropy: bool = False,
  ) -> dict[str, torch.Tensor]:
  ```
- **返回字典精确契约**：
  - `"log_probs"`：形状 `(batch_size, sequence_length)`，每个位置对应 `labels` 词元的条件对数概率 $\log p_\theta(x_t \mid x_{<t})$（必须保留相对于 `model` 参数的 Autograd 计算图，严禁在此函数内部擅自包裹 `torch.no_grad()`！）；
  - `"token_entropy"`：仅当 `return_token_entropy=True` 时才包含此键（**若 `return_token_entropy=False`，返回字典中不得出现 `"token_entropy"` 键！**），形状 `(batch_size, sequence_length)`。
- **`tests/adapters.py` 钩子接线**：在 `run_get_response_log_probs(model, input_ids, labels, return_token_entropy)` 中直接调用你的实现。
- **验收命令**：
  ```bash
  uv run pytest -k test_get_response_log_probs
  ```

#### 3. 高频踩坑自检清单

> [!warning] `get_response_log_probs` 四大高频挂单测陷阱
> 1. **在函数内部自作主张加了 `with torch.no_grad():`**：注意官方参数文档明确指出 *"placed on the correct device and in inference mode if gradients should not be computed"*——是否开启梯度由外部调用者控制！在训练步中我们需要对返回的 `"log_probs"` 反向传播，如果内部加了 `no_grad()`，后续 `test_grpo_train_step` 调用 `.backward()` 会直接报 `RuntimeError: element 0 of tensors does not require grad`！
> 2. **`return_token_entropy=False` 时返回了 `"token_entropy": None`**：官方契约强调 *"present only if `return_token_entropy=True`"*！单测会检查 `dict.keys()`，为 `False` 时字典只能有 `{"log_probs": ...}` 一个键。
> 3. **在函数内部重复做了一次 Shift 错位切片（`logits[:, :-1]`）**：千万别跟 HuggingFace 内置 `model(input_ids, labels=...)` 的内部 Shift 搞混！因为上一题 `tokenize_prompt_and_output` **已经切好并对齐了 `input_ids` 和 `labels`**，`logits[:, t, :]` 预测的就是 `labels[:, t]`，绝不能再二次切片！
> 4. **`gather` 忘记 `.squeeze(-1)` 导致形状变成 `(B, S, 1)`**：`labels.unsqueeze(-1)` 是 `(B, S, 1)`，`gather` 出来也是 `(B, S, 1)`，必须 `.squeeze(-1)` 还原为 `(B, S)`。

> [!tip]- 分步实现提示（卡壳时点此展开）
> 1. 前向获取 Logits 并升为 FP32：`logits = model(input_ids).logits.float()`，形状 `(B, S, V)`。
> 2. 计算对数配分函数：`log_z = torch.logsumexp(logits, dim=-1)`，形状 `(B, S)`。
> 3. 用 `torch.gather(logits, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)` 取出目标词元 Logit（形状 `(B, S)`），减去 `log_z` 即得精确且极致省显存的 `log_probs`！（等价于 `F.log_softmax(logits, dim=-1).gather(...)`，数值逐位一致，但峰值显存立省一个 `(B, S, V)` 大张量！）
> 4. 若 `return_token_entropy=True`，计算 `probs = torch.softmax(logits, dim=-1)`，再套用恒等式 `token_entropy = log_z - torch.sum(probs * logits, dim=-1)`（若担心极端 `-inf` 掩码，还可用 `torch.where(torch.isfinite(logits), probs * logits, torch.zeros_like(logits))` 兜底），塞入返回字典。

> [!example]- 完整参考实现与具体数值状态追踪（写完后点此对答案）
> ```python
> import torch
> from transformers import PreTrainedModel
>
>
> def get_response_log_probs(
>     model: PreTrainedModel,
>     input_ids: torch.Tensor,
>     labels: torch.Tensor,
>     return_token_entropy: bool = False,
> ) -> dict[str, torch.Tensor]:
>     """
>     计算因果语言模型在每个序列位置上对应 labels 的条件对数概率，
>     并按需以数值稳定且低显存的 logsumexp 恒等式返回逐词元香农熵。
>     """
>     # 1. 前向传播获取词表 Logits，并提升至 float32 保证规约精度
>     logits = model(input_ids).logits.float()  # (B, S, V)
>
>     # 2. 利用 log_p(y) = z_y - logsumexp(z) 避免分配完整的 (B, S, V) log_probs 大张量
>     log_z = torch.logsumexp(logits, dim=-1)  # (B, S)
>     target_logits = torch.gather(
>         logits, dim=-1, index=labels.long().unsqueeze(-1)
>     ).squeeze(-1)  # (B, S)
>     log_probs = target_logits - log_z  # (B, S)
>
>     result: dict[str, torch.Tensor] = {"log_probs": log_probs}
>
>     # 3. 仅当显式请求时计算逐词元香农熵 H = log Z - sum_v(p_v * z_v)
>     if return_token_entropy:
>         probs = torch.softmax(logits, dim=-1)  # (B, S, V)
>         # 防御可能存在 -inf 词表掩码导致的 0.0 * (-inf) = NaN
>         weighted_logits = torch.where(
>             torch.isfinite(logits), probs * logits, torch.zeros_like(logits)
>         )
>         token_entropy = log_z - weighted_logits.sum(dim=-1)  # (B, S)
>         result["token_entropy"] = token_entropy
>
>     return result
> ```
>
> **二词元玩具数值手算核验**：
> 设某位置词表大小 $V = 2$，FP32 Logits $z = [0.0, \ln 3]$，真实标签 `label = 1`：
> - $\text{logsumexp}(z) = \ln(e^0 + e^{\ln 3}) = \ln(1 + 3) = \ln 4$；
> - 目标对数概率：`log_probs` $= z_1 - \ln 4 = \ln 3 - \ln 4 = \ln(0.75) \approx -0.287682$（恰等于 $\ln p_1$，因 $p = [0.25, 0.75]$）；
> - 词元香农熵：`token_entropy` $= \ln 4 - (0.25 \times 0 + 0.75 \times \ln 3) = \ln 4 - 0.75 \ln 3 \approx 1.386294 - 0.823959 = 0.562335$，与直接按定义 $-(0.25\ln 0.25 + 0.75\ln 0.75) = 0.25\ln 4 + 0.75(\ln 4 - \ln 3) = \ln 4 - 0.75\ln 3$ **恒等至最后一位比特**！

---

### 2.4 双 GPU 训推分离架构与 `VLLMServer` NCCL 在线权重热同步机制（Section 4.2.2）

在连接数据准备与损失算子之前，我们必须搞清楚在线 RL 训练与离线 SFT 在系统架构上的最大分野——**训练引擎（PyTorch + HuggingFace）与高吞吐推理引擎（vLLM）的异卡协同与实时权重热同步**。

为什么不能直接用 HuggingFace 自带的 `model.generate()` 在同一张训练卡上做采样？我们在 `A5-01` 中已经测过：每步需要生成 $B \times G = 32 \times 8 = 256$ 条长达 $512$ 词元的思维链，若用无 Continuous Batching、无 PagedAttention、无 Prefix Caching 的 `model.generate()`，光采样一步就要耗费数分钟，200 步跑下来要几十个小时！而 `vLLM` 能把每组 8 条共享相同题目提示词的 Prefix KV Cache 直接复用，将 256 条轨迹的采样耗时压缩至十余秒。

为此，2026 春季官方仓库在 `cs336_alignment/vllm_utils.py` 中内置了双卡客户端—服务端封装 `VLLMServer`（PDF p. 16）：

![双 GPU 训推分离架构：GPU 0 训练客户端与 GPU 1 VLLMServer 间每步 NCCL 权重热同步闭环](assets/A5-02-OnPolicy_GRPO实战/dual_gpu_vllm_nccl_weight_sync.png)

来源时间：[00:00:15–00:01:25](https://www.bilibili.com/video/BV1gsxm6QE3s?p=9&t=15) — 读图要点：审视左框客户端（`GPU 0`：驻留 HuggingFace 策略模型参数、梯度与 AdamW 一阶/二阶动量状态）与右框服务端（`GPU 1`：独立进程运行 `vLLM` 推理副本与预分配的巨型 KV Cache 显存池）之间的一发一收两条水平箭头——**每一轮采样开始前**，客户端必须先经由 `sync_policy_weights(policy)` 将最新参数通过底层 NCCL 通信组直接从 `GPU 0` 显存广播覆盖进 `GPU 1` 的 vLLM 权重张量，并**强制清空 vLLM 内部依赖旧权重算出的 Prefix KV Cache**；随后服务端才从最新策略 $\pi_{\theta_k}$ 批量采样每题 $G$ 条回答传回 `GPU 0`，严丝合缝兑现 On-Policy 同分布假设。

在实际调用 `VLLMServer.generate_completions` 时，官方 PDF p. 16 特别强调了两项**决定 `r1_zero_reward_fn` 能否给分的采样停止符铁律**：

```python
# 官方推荐 On-Policy GRPO 采样参数配置（Section 4.2.2）
sampling_params = {
    "temperature": 1.0,
    "top_p": 1.0,
    "max_tokens": 512,
    "stop": ["</answer>"],
    "include_stop_str_in_output": True,
}
```

> [!warning] 忘设 `include_stop_str_in_output = True` 会导致训练全程格式分恒为 $0$！
> vLLM 遇到 `stop=["</answer>"]` 默认行为是**截断并丢弃停止字符串本身**！如果你漏写了 `"include_stop_str_in_output": True`，vLLM 返回的所有回答都会在 `</answer>` 前戛然而止（缺失闭合标签），`r1_zero_reward_fn` 会判定 `format_reward = 0.0` 且 `reward = 0.0`——整批 256 条样本奖励全为 $0$、优势全为 $0$、梯度全为 $0$，哪怕跑一万步模型参数也不会动弹分毫！此外注意：当在第三章跑 **`question_only` 提示词消融** 时，因其模板不要求 `</answer>` 标签，**必须移除 `stop=["</answer>"]`**。

---

### 2.5 `Problem (compute_rollout_rewards)` 与 `Problem (compute_group_normalized_rewards_grpo)`：轨迹打分与贝塞尔无偏组归一化（2 分）

接下来进入 Section 4.2.3 的前两个 GRPO 算子：先对扁平排列的 $N = B \times G$ 条文本轨迹逐条调用规则判题函数得到原始奖励向量 `raw_rewards`，再将其折叠回 `(B, G)` 二维组矩阵计算标准化优势 `advantages`。

#### 1. `Problem (compute_rollout_rewards)`：契约解析与踩坑自检（1 分）

- **官方推荐函数签名（PDF p. 17）**：
  ```python
  def compute_rollout_rewards(
      reward_fn: Callable[[str, str], dict[str, float]],
      rollout_responses: list[str],
      repeated_ground_truths: list[str],
  ) -> tuple[torch.Tensor, dict[str, float]]:
  ```
- **输入输出精确契约**：
  - `reward_fn(response, ground_truth)` 返回包含 `"reward"`、`"format_reward"` 和 `"answer_reward"` 三个浮点键的字典；
  - `rollout_responses` 与 `repeated_ground_truths` 长度均为 `rollout_batch_size = B * G`（其中每道题的标准答案连续重复 $G$ 次，与该题的 $G$ 条采样回答一一对齐）；
  - 返回元组第 1 项 `raw_rewards`：一维 `torch.FloatTensor`，形状 `(rollout_batch_size,)`；
  - 返回元组第 2 项 `metadata`：`dict[str, float]`，官方硬性规定**至少包含批内平均总奖励与平均格式奖励**（建议同时记录 `"mean_reward"`、`"mean_format_reward"`、`"mean_answer_reward"`，纯 Python `float` 类型以便直接写入 JSON / WandB）。
- **`tests/adapters.py` 接线与验收命令**：接通 `run_compute_rollout_rewards` 后执行：
  ```bash
  uv run pytest -k compute_rollout_rewards
  ```

> [!warning] `compute_rollout_rewards` 高频踩坑自检
> 1. **传参顺序颠倒**：`r1_zero_reward_fn(response, ground_truth)` 第 1 个参数是模型生成的 `response`，第 2 个参数是标准答案 `ground_truth`！若写反成 `reward_fn(gt, resp)`，标准答案里没有 `<think>...</think> <answer>...</answer>` 标签，所有得分都会变成 `0.0`！
> 2. **`metadata` 中混入 0 维 `torch.Tensor` 而非 Python `float`**：类型注解明确要求 `dict[str, float]`，调用 `.mean().item()` 转为原生 `float` 可避免下游 `json.dumps` 序列化报错。

> [!tip]- `compute_rollout_rewards` 分步实现提示（卡壳时点此展开）
> 1. 检查 `len(rollout_responses) == len(repeated_ground_truths)`。
> 2. 用列表推导或循环遍历 `zip(rollout_responses, repeated_ground_truths)`，调用 `scores = reward_fn(resp, gt)`，分别收集 `scores["reward"]`、`scores["format_reward"]` 与 `scores.get("answer_reward", 0.0)`。
> 3. 将总奖励列表转为 `torch.tensor(..., dtype=torch.float32)`（形状 `(N,)`），计算三个指标的算术平均值封装进 `metadata` 字典一并返回。

> [!example]- `compute_rollout_rewards` 完整参考实现（写完后点此对答案）
> ```python
> from typing import Callable
> import torch
>
>
> def compute_rollout_rewards(
>     reward_fn: Callable[[str, str], dict[str, float]],
>     rollout_responses: list[str],
>     repeated_ground_truths: list[str],
> ) -> tuple[torch.Tensor, dict[str, float]]:
>     """
>     对一批扁平排列的 rollout 回答逐条调用判题函数，返回一维原始奖励张量与统计元数据。
>     """
>     if len(rollout_responses) != len(repeated_ground_truths):
>         raise ValueError(
>             f"rollout_responses ({len(rollout_responses)}) 与 "
>             f"repeated_ground_truths ({len(repeated_ground_truths)}) 长度不匹配"
>         )
>
>     if len(rollout_responses) == 0:
>         return torch.empty((0,), dtype=torch.float32), {
>             "mean_reward": 0.0,
>             "mean_format_reward": 0.0,
>             "mean_answer_reward": 0.0,
>         }
>
>     rewards: list[float] = []
>     format_rewards: list[float] = []
>     answer_rewards: list[float] = []
>
>     for resp, gt in zip(rollout_responses, repeated_ground_truths):
>         score_dict = reward_fn(resp, gt)
>         rewards.append(float(score_dict["reward"]))
>         format_rewards.append(float(score_dict.get("format_reward", 0.0)))
>         answer_rewards.append(float(score_dict.get("answer_reward", 0.0)))
>
>     raw_rewards = torch.tensor(rewards, dtype=torch.float32)
>     n = len(rewards)
>     metadata: dict[str, float] = {
>         "mean_reward": sum(rewards) / n,
>         "mean_format_reward": sum(format_rewards) / n,
>         "mean_answer_reward": sum(answer_rewards) / n,
>     }
>     return raw_rewards, metadata
> ```

#### 2. `Problem (compute_group_normalized_rewards_grpo)`：贝塞尔无偏修正契约与踩坑自检（1 分）

拿到一维的 `raw_rewards`（长度 $N = B \times G$，其中同一道题的 $G$ 条回答连续存放：$[r^{(1,1)}, \dots, r^{(1,G)}, r^{(2,1)}, \dots, r^{(B,G)}]$）后，我们将其 `.reshape(-1, group_size)` 还原为 `(B, G)` 矩阵，在每一行内部计算组相对优势：

$$
A^{(i,j)} = \frac{r^{(i,j)} - \mu_i}{\text{std}_{\text{sample}, i} + \epsilon}, \qquad \mu_i = \frac{1}{G} \sum_{k=1}^{G} r^{(i,k)}, \qquad \text{std}_{\text{sample}, i} = \sqrt{\frac{1}{G - 1} \sum_{k=1}^{G} \big(r^{(i,k)} - \mu_i\big)^2}
$$

- $\text{std}_{\text{sample}, i}$：**请睁大眼睛核对分母上的 $\frac{1}{G - 1}$！** 虽然官方 PDF 算法伪代码式 30 写的是总体标准差记号 $\sqrt{\frac{1}{G}\sum (r - \mu_i)^2}$，但 **2026 官方 PDF 第 11 页第 4.1.6 节专门用括号给出了单元测试强制指令**：*"(note that the default `torch.std` function uses a slightly different sample std expression to do bias correction; **you should use the default `torch.std` in your implementation**)"*！PyTorch 的 `torch.std(x, dim=-1, keepdim=True)` 默认开启贝塞尔无偏样本标准差修正（`correction=1` / `unbiased=True`），如果你自作聪明传了 `unbiased=False` 或 `correction=0`，当 $G = 4$ 时分母会相差 $\sqrt{3/4} \approx 0.866$ 倍，单测 `test_compute_group_normalized_rewards_grpo` 将 100% 挂掉！

- **官方推荐函数签名（PDF p. 18）**：
  ```python
  def compute_group_normalized_rewards(
      raw_rewards: torch.Tensor,
      group_size: int,
      baseline: Literal["mean", "none"] = "mean",
      advantage_eps: float = 1e-6,
      advantage_normalizer: Literal["std", "none", "mean"] = "std",
  ) -> tuple[torch.Tensor, dict[str, float]]:
  ```
  *(注：本篇 Section 4 只需实现标准 GRPO 对应的 `baseline="mean"` 与 `advantage_normalizer="std"`，其余组合抛出 `NotImplementedError` 即可，我们将在下一篇 `A5-03` 扩展 Dr. GRPO 与 MaxRL 分支。)*
- **`tests/adapters.py` 接线与验收命令**：接通 `run_compute_group_normalized_rewards` 后执行：
  ```bash
  uv run pytest -k compute_group_normalized_rewards_grpo
  ```

> [!warning] `compute_group_normalized_rewards` 四大挂单测陷阱
> 1. **误传 `unbiased=False` / `correction=0`**：如上所述，必须调用默认带贝塞尔修正的 `grouped.std(dim=-1, keepdim=True)`！
> 2. **错把 `advantage_eps` 加在根号里面（`sqrt(var + eps)`）**：官方题面（PDF p. 17）明确写道 *"add `advantage_eps` to the per-group std before dividing"*，即分母必须是 **`group_std + advantage_eps`**，而不是 `sqrt(var + advantage_eps)`！当 `var = 0` 且 `eps = 1e-6` 时，前者分母是 $10^{-6}$，后者分母会变成 $\sqrt{10^{-6}} = 10^{-3}$，遇到微小浮点非零分子时数值相差 $1000$ 倍！
> 3. **把重排维度写反成 `(group_size, n_prompts)`**：输入中同一道题的 $G$ 条回答是**紧邻连续**排列的，必须重排为 `(n_prompts, group_size)`（即 `(-1, group_size)`）并沿 `dim=-1` 求均值和标准差！如果写反了，就变成了把不同题目的第 $1$ 条回答凑成一组去比高低，算法逻辑彻底错乱。
> 4. **忘记把结果展平回一维 `(rollout_batch_size,)`**：返回前必须 `.reshape(-1)` 还原为一维张量。

> [!tip]- `compute_group_normalized_rewards` 分步实现提示（卡壳时点此展开）
> 1. 校验 `raw_rewards.numel() % group_size == 0`；若 `baseline != "mean"` 或 `advantage_normalizer != "std"`，按题面约定抛出 `NotImplementedError`（或顺手兼容 `"none"` 也完全不影响本节单测）。
> 2. 折叠分组：`grouped_rewards = raw_rewards.float().reshape(-1, group_size)`，形状 `(B, G)`。
> 3. 基线中心化：`group_mean = grouped_rewards.mean(dim=-1, keepdim=True)`，`centered = grouped_rewards - group_mean`。
> 4. 标准差归一化：`group_std = grouped_rewards.std(dim=-1, keepdim=True)`（保留默认 `correction=1`），计算 `advantages = (centered / (group_std + advantage_eps)).reshape(-1)`。
> 5. 统计原奖励与优势的均值、标准差、零标准差组占比写入 `metadata` 返回。

> [!example]- `compute_group_normalized_rewards` 完整参考实现与数值追踪（写完后点此对答案）
> ```python
> from typing import Literal
> import torch
>
>
> def compute_group_normalized_rewards(
>     raw_rewards: torch.Tensor,
>     group_size: int,
>     baseline: Literal["mean", "none"] = "mean",
>     advantage_eps: float = 1e-6,
>     advantage_normalizer: Literal["std", "none", "mean"] = "std",
> ) -> tuple[torch.Tensor, dict[str, float]]:
>     """
>     在每个大小为 group_size 的问题组内部对原始奖励做基线中心化与归一化，输出一维优势张量。
>     本阶段完整支持标准 GRPO (baseline="mean", advantage_normalizer="std")。
>     """
>     if group_size <= 0 or raw_rewards.numel() % group_size != 0:
>         raise ValueError(
>             f"raw_rewards 长度 ({raw_rewards.numel()}) 必须能被正整数 group_size ({group_size}) 整除"
>         )
>     if baseline != "mean" or advantage_normalizer != "std":
>         raise NotImplementedError(
>             f"Section 4 标准 GRPO 仅要求 baseline='mean' 且 advantage_normalizer='std'，"
>             f"收到 baseline={baseline!r}, advantage_normalizer={advantage_normalizer!r}（将在 Section 5 扩展）"
>         )
>
>     # 1. 重排为 (n_prompts, group_size) 并在组内计算均值与默认无偏样本标准差
>     grouped = raw_rewards.float().reshape(-1, group_size)  # (B, G)
>     group_mean = grouped.mean(dim=-1, keepdim=True)        # (B, 1)
>     group_std = grouped.std(dim=-1, keepdim=True)          # (B, 1), 默认 correction=1
>
>     # 2. 减去组均值并除以 (std + advantage_eps)，再展平回 (B * G,)
>     advantages = ((grouped - group_mean) / (group_std + advantage_eps)).reshape(-1)
>
>     # 3. 汇总诊断统计量（如全对/全错的零方差死组数量，便于监控训练有效信号率）
>     zero_std_frac = float((group_std.squeeze(-1) == 0).float().mean().item())
>     metadata: dict[str, float] = {
>         "raw_reward_mean": float(raw_rewards.float().mean().item()),
>         "raw_reward_max": float(raw_rewards.float().max().item()),
>         "raw_reward_min": float(raw_rewards.float().min().item()),
>         "group_std_mean": float(group_std.mean().item()),
>         "zero_std_group_fraction": zero_std_frac,
>         "advantage_mean": float(advantages.mean().item()),
>     }
>     return advantages.to(dtype=raw_rewards.dtype), metadata
> ```
>
> **单组手算数值追踪（$G = 4, \epsilon = 10^{-6}$）**：
> 设某题 4 条轨迹得分为 `[1.0, 0.0, 0.0, 0.0]`：
> - 组均值 $\mu = 0.25$，中心化后为 `[0.75, -0.25, -0.25, -0.25]`；
> - 贝塞尔无偏样本标准差 $\text{std} = \sqrt{\frac{0.75^2 + 3 \times (-0.25)^2}{4 - 1}} = \sqrt{\frac{0.5625 + 0.1875}{3}} = \sqrt{0.25} = 0.5$（注意：若误用 `unbiased=False`，标准差会算成 $\sqrt{0.75/4} \approx 0.4330$，立刻与官方单测真值偏差 $15\%$！）；
> - 归一化优势为 $\frac{[0.75, -0.25, -0.25, -0.25]}{0.5 + 10^{-6}} \approx [+1.499997, -0.499999, -0.499999, -0.499999]$，总和严格为 $0$！

---

### 2.6 `Problem (compute_policy_gradient_loss_on_policy)` 与 `Problem (aggregate_loss_across_microbatch_sequence)`：代理损失计算图与序列级两步掩码均值（1.5 分）

#### 1. 核心设计哲学：如何构造“一求导就恰好等于负策略梯度”的代理损失（Surrogate Loss）？

回顾第一章开头在图 1 中看到的反向传播断裂困境，现在我们终于可以把拼图的最后一块严丝合缝地扣上了！既然 PyTorch 的所有优化器（`SGD`、`AdamW`）默认都在执行**梯度下降** $\theta \leftarrow \theta - \alpha \nabla_\theta \mathcal{L}(\theta)$，而强化学习需要沿着策略梯度估计器 $\hat{g}$ 执行**梯度上升** $\theta \leftarrow \theta + \alpha \hat{g}$，我们只需构造一个**标量代理损失（Surrogate Loss，官方 PDF 式 32 加负号）** $\mathcal{L}_{\text{GRPO}}(\theta) = -J_\theta^{\text{GRPO-on-policy}}$：

$$
\mathcal{L}_{\text{GRPO-on-policy}}(\theta) = -\frac{1}{BG} \sum_{i=1}^{B} \sum_{j=1}^{G} \frac{1}{\text{len}\big(y^{(i,j)}\big)} \sum_{t=1}^{\text{len}(y^{(i,j)})} \text{stop\_grad}\!\left( \frac{r\big(y^{(i,j)} \mid x^{(i)}\big) - \mu_i}{\text{std}_i + \epsilon} \right) \log \pi_\theta\Big( y^{(i,j)}_t \,\Big|\, x^{(i)}, y^{(i,j)}_{<t} \Big)
$$

- $\text{stop\_grad}(\cdot)$：即 PyTorch 中的 `.detach()` 算子，明确声明括号内的归一化优势 $A^{(i,j)}$ 在前向图中被视作与 $\theta$ 无关的外部标量权重；
- $\mathcal{L}_{\text{GRPO-on-policy}}(\theta)$：对 $\theta$ 求梯度立即得到 $\nabla_\theta \mathcal{L}_{\text{GRPO-on-policy}}(\theta) = -\hat{g}_{\text{GRPO-on-policy}}$，于是调用一次 `loss.backward()` + `optimizer.step()` 就等价于 $\theta \leftarrow \theta - \alpha (-\hat{g}) = \theta + \alpha \hat{g}$！

![构造策略梯度代理损失后的可微计算图：推理打分分支 detach 与对数似然分支自动求导闭环](assets/A5-02-OnPolicy_GRPO实战/surrogate_loss_detach_autograd.png)

来源时间：[00:00:20–00:02:45](https://www.bilibili.com/video/BV1gsxm6QE3s?p=10&t=20) — 读图要点：追踪图中蓝虚线与红实线的职责分工——上方橙框内的 vLLM 采样文本 $y$ 与判题分数 $r$（升级为组优势 $A$ 后）全数以蓝色虚线 `detach` 常数身份汇入右侧乘积节点 $\mathcal{L}_{\text{PG}}(\theta) = -A \log \pi_\theta(y \mid x)$；真正承载连续梯度的只有中间绿色实线 `训练引擎 (PyTorch)` 重新前向算出的 $\log \pi_\theta(y \mid x)$，从而使红色反向链条顺畅回流至模型参数 $\theta$。

为了在后续章节能够零重复代码地插拔 Off-Policy PPO 裁剪与 Dr. GRPO 常数归一化，2026 春季题面将上式优雅地拆分为**两步原子函数**：
1. `compute_policy_gradient_loss`：不管掩码、也不跨词元求和，纯粹在二维网格 `(B, S)` 上广播计算出每个位置的逐词元损失 `-A_b * log_pi_{b, t}`；
2. `aggregate_loss_across_microbatch`：读入 `response_mask` 屏蔽掉所有 Prompt 和 Padding 位置，先在每条序列内部除以该序列回答长度 $\text{len}(y_b)$ 求词元均值，再跨序列求算术均值得到标量损失。

原片 P10 用一个 $B \times G = 2 \times 4 = 8$ 条轨迹、序列长度 $S = 3$ 的微型张量实例，将这两步的矩阵形状演变拆解得一清二楚：

![逐词元策略梯度损失广播相乘与序列级两步掩码均值聚合 (8, 3) 张量实例追踪](assets/A5-02-OnPolicy_GRPO实战/per_token_loss_broadcast_and_masked_mean.png)

来源时间：[00:11:00–00:14:30](https://www.bilibili.com/video/BV1gsxm6QE3s?p=10&t=660) — 读图要点：顺着右侧 `Step 1` 至 `Step 4` 逐行核对数值——① 一维优势 `[1.0, -0.5, ...]` 经 `unsqueeze(-1)` 扩维至 `(8, 1)`；② 取负号后与 `(8, 3)` 的 `policy_log_probs` 广播相乘，第一行 `-1.0 * [-1.2, -0.5, -0.1] = [1.2, 0.5, 0.1]`（正优势 $\times$ 负对数概率 $\times (-1) > 0$，梯度下降压低该正数即推高对数概率 toward $0$！）；③ 与 `mask` 逐元素相乘滤除第二行末尾 Padding 位的 `-0.15`；④ 先沿 `dim=-1` 求和除以每行掩码非零词元数 `[3, 2, ...]`（加 `.clamp(min=1)` 防空回答除零）得序列均值 `[0.600, -0.725, ...]`，最后 `.mean()` 聚合为标量。

#### 2. `Problem (compute_policy_gradient_loss_on_policy)`：接口契约与三层实现（1 分）

- **官方推荐函数签名（PDF p. 19）**：
  ```python
  def compute_policy_gradient_loss(
      raw_rewards_or_advantages: torch.Tensor,
      policy_log_probs: torch.Tensor,
      importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
      old_log_probs: torch.Tensor | None = None,
      cliprange: float | None = None,
      response_mask: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
  ```
  *(注：本篇 On-Policy 阶段只需实现 `importance_reweighting_method == "none"`，其余取值抛 `NotImplementedError` 即可；返回元组第 2 项 `metadata` 为 `dict[str, torch.Tensor]`，在 `"none"` 模式下返回空字典 `{}` 或附加监控张量均可。)*
- **`tests/adapters.py` 接线与验收命令**：接通 `run_compute_policy_gradient_loss` 后执行：
  ```bash
  uv run pytest -k test_compute_policy_gradient_loss_on_policy
  ```

> [!warning] `compute_policy_gradient_loss_on_policy` 三大高频挂单测陷阱
> 1. **漏写负号 `-`（把梯度上升搞成了梯度下降！）**：如果写成了 `advantages * policy_log_probs`，优化器做梯度下降时会**拼命降低正确回答的概率、拼命拉高错误回答的概率**，训练 10 步后准确率直接归零，单测符号校验也必挂！
> 2. **未兼容一维 `(B,)` 与二维 `(B, 1)` 两种输入优势形状**：注意官方参数说明明确写道 **`raw_rewards_or_advantages`: Shape `(batch_size,)` or `(batch_size, 1)`**！如果你在代码里写死 `assert adv.dim() == 2`（像某些旧版 2025 参考仓库那样），当 2026 单测传入 `(B,)` 一维张量时会直接报错，或者直接 `(B,) * (B, S)` 触发 `RuntimeError: The size of tensor a (B) must match the size of tensor b (S)`！务必统一写成 `adv = raw_rewards_or_advantages.reshape(-1, 1)`！
> 3. **未对齐设备/精度或未 `.detach()`**：务必 `.detach().to(device=policy_log_probs.device, dtype=policy_log_probs.dtype)`，确保优势侧不携带意外梯度图且与 `FP32` 的 `policy_log_probs` 类型一致。

> [!tip]- `compute_policy_gradient_loss_on_policy` 分步实现提示（卡壳时点此展开）
> 1. 若 `importance_reweighting_method != "none"`，抛出 `NotImplementedError`。
> 2. 将 `raw_rewards_or_advantages` 通过 `.detach().to(device=policy_log_probs.device, dtype=policy_log_probs.dtype).reshape(-1, 1)` 规范化为 `(B, 1)` 列向量，并断言其第 0 维与 `policy_log_probs.shape[0]` 一致。
> 3. 计算 `per_token_loss = -adv * policy_log_probs`（广播后形状 `(B, S)`），返回 `(per_token_loss, {})`。

> [!example]- `compute_policy_gradient_loss_on_policy` 完整参考实现（写完后点此对答案）
> ```python
> from typing import Literal
> import torch
>
>
> def compute_policy_gradient_loss(
>     raw_rewards_or_advantages: torch.Tensor,
>     policy_log_probs: torch.Tensor,
>     importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
>     old_log_probs: torch.Tensor | None = None,
>     cliprange: float | None = None,
>     response_mask: torch.Tensor | None = None,
> ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
>     """
>     计算逐词元策略梯度代理损失。On-Policy 模式 (importance_reweighting_method="none") 下为 -A_b * log_pi_{b,t}。
>     同时无缝兼容 (batch_size,) 与 (batch_size, 1) 两种优势输入形状。
>     """
>     if importance_reweighting_method != "none":
>         raise NotImplementedError(
>             f"On-Policy 阶段仅需支持 importance_reweighting_method='none'，"
>             f"收到 {importance_reweighting_method!r}（Off-Policy 重加权与裁剪将在 Section 6 实现）"
>         )
>
>     batch_size = policy_log_probs.shape[0]
>     if raw_rewards_or_advantages.numel() != batch_size:
>         raise ValueError(
>             f"raw_rewards_or_advantages 元素数 ({raw_rewards_or_advantages.numel()}) "
>             f"与 policy_log_probs 批大小 ({batch_size}) 不匹配"
>         )
>
>     # 统一重塑为 (B, 1) 并 detach，确保在序列维度 S 上安全广播
>     adv = (
>         raw_rewards_or_advantages.detach()
>         .to(device=policy_log_probs.device, dtype=policy_log_probs.dtype)
>         .reshape(batch_size, 1)
>     )
>     per_token_loss = -adv * policy_log_probs  # (B, S)
>     metadata: dict[str, torch.Tensor] = {}
>     return per_token_loss, metadata
> ```

#### 3. `Problem (aggregate_loss_across_microbatch_sequence)`：接口契约与三层实现（0.5 分）

- **官方推荐函数签名（PDF p. 20）**：
  ```python
  def aggregate_loss_across_microbatch(
      per_token_policy_gradient_loss: torch.Tensor,
      mask: torch.Tensor,
      loss_normalization: Literal["sequence", "constant"] = "sequence",
      normalization_constant: int | None = None,
  ) -> torch.Tensor:
  ```
- **数学语义精确对比（务必分清“两步序列均值”与“全局词元均值”！）**：
  在 `loss_normalization == "sequence"` 下，设微批次大小为 $B_k$，第 $b$ 条序列的掩码有效词元数为 $L_b = \sum_{t=1}^{S} m_{b,t}$，官方要求计算的是**先序列内平均、再序列间平均**：

$$
\mathcal{L}_k^{\text{sequence}} = \frac{1}{B_k} \sum_{b=1}^{B_k} \left( \frac{1}{\max(L_b, 1)} \sum_{t=1}^{S} m_{b,t} \, \ell_{b,t} \right) \;\ne\; \frac{\sum_{b=1}^{B_k} \sum_{t=1}^{S} m_{b,t} \, \ell_{b,t}}{\sum_{b=1}^{B_k} L_b}
$$

- $\ell_{b,t}$：上一函数产出的 `per_token_policy_gradient_loss[b, t]`；
- $m_{b,t} \in \{0, 1\}$：`mask[b, t]` 转为浮点后的回答词元指示器；
- **不等号警示**：不等号右边是把所有序列的所有回答词元揉成一锅粥除总词元数（即 Token-level Mean，长句子占主导），而原版 GRPO 要求的**左边**是每条序列无论长短都拥有完全相等的 $\frac{1}{B_k}$ 话语权！写错成右边会直接挂掉 `test_aggregate_loss_across_microbatch_sequence`！

- **`tests/adapters.py` 接线与验收命令**：接通 `run_aggregate_loss_across_microbatch` 后执行：
  ```bash
  uv run pytest -k test_aggregate_loss_across_microbatch_sequence
  ```

> [!warning] `aggregate_loss_across_microbatch_sequence` 三大高频挂单测陷阱
> 1. **混淆了 `dim=-1` 先求序列均值再 `.mean()` 与全局 `(loss * mask).sum() / mask.sum()`**：如上式所示，必须分两步归约！
> 2. **未对 `mask.sum(dim=-1)` 做 `.clamp(min=1.0)` 防除零保护**：当模型偶然吐出空字符串（`L_b = 0`）时，分子 `(loss * mask).sum(dim=-1)` 为 `0.0`，若分母不做 `clamp(min=1.0)`，会产生 `0.0 / 0.0 = NaN` 毁掉整个批次！加了 `clamp(min=1.0)` 后，`0.0 / 1.0 = 0.0` 安全无损。
> 3. **当 `per_token_policy_gradient_loss` 中在 Padding 位置恰好含 `NaN` / `inf` 时用乘法 `0.0 * NaN = NaN`**：虽然正常前向不会在 Padding 位出 `NaN`，但使用 `torch.where(mask.bool(), per_token_policy_gradient_loss, 0.0)`（或确保 `mask_float * per_token_loss` 输入有限）比单纯乘法更具防御性！

> [!tip]- `aggregate_loss_across_microbatch_sequence` 分步实现提示（卡壳时点此展开）
> 1. 若 `loss_normalization != "sequence"`，抛出 `NotImplementedError`（留待 `A5-03` 补充 `"constant"`）。
> 2. 将 `mask` 转为布尔掩码与同精度浮点掩码：`mask_bool = mask.bool()`，`mask_f = mask.to(dtype=per_token_policy_gradient_loss.dtype)`。
> 3. 屏蔽非回答位置：`masked_loss = torch.where(mask_bool, per_token_policy_gradient_loss, torch.zeros_like(per_token_policy_gradient_loss))`。
> 4. 沿 `dim=-1` 求和并除以 `mask_f.sum(dim=-1).clamp(min=1.0)` 得 `(B_k,)` 向量，最后调用 `.mean()` 返回可调用 `.backward()` 的标量张量。

> [!example]- `aggregate_loss_across_microbatch_sequence` 完整参考实现（写完后点此对答案）
> ```python
> from typing import Literal
> import torch
>
>
> def aggregate_loss_across_microbatch(
>     per_token_policy_gradient_loss: torch.Tensor,
>     mask: torch.Tensor,
>     loss_normalization: Literal["sequence", "constant"] = "sequence",
>     normalization_constant: int | None = None,
> ) -> torch.Tensor:
>     """
>     按照回答掩码聚合微批次内的逐词元策略梯度损失。
>     在 'sequence' 模式下：先对每条序列内部的回答词元取平均，再跨微批次所有序列取平均。
>     """
>     if per_token_policy_gradient_loss.shape != mask.shape:
>         raise ValueError(
>             f"loss 形状 {tuple(per_token_policy_gradient_loss.shape)} 与 "
>             f"mask 形状 {tuple(mask.shape)} 不一致"
>         )
>     if loss_normalization != "sequence":
>         raise NotImplementedError(
>             f"Section 4 标准 GRPO 仅需支持 loss_normalization='sequence'，"
>             f"收到 {loss_normalization!r}（'constant' 模式将在 Section 5 Dr. GRPO 中实现）"
>         )
>
>     mask_bool = mask.bool().to(device=per_token_policy_gradient_loss.device)
>     mask_f = mask_bool.to(dtype=per_token_policy_gradient_loss.dtype)
>
>     # 使用 torch.where 彻底隔绝非回答区潜在的非法浮点值
>     masked_loss = torch.where(
>         mask_bool,
>         per_token_policy_gradient_loss,
>         torch.zeros_like(per_token_policy_gradient_loss),
>     )
>     seq_lengths = mask_f.sum(dim=-1).clamp(min=1.0)       # (B_k,)
>     per_sequence_loss = masked_loss.sum(dim=-1) / seq_lengths  # (B_k,)
>     return per_sequence_loss.mean()                       # 标量 ()
> ```

---

### 2.7 `Problem (grpo_train_step_standard_on_policy)`：非整除安全微批次梯度累积与单步闭环（5 分）

#### 1. 问题动机与微批次重加权 $\frac{B_k}{N}$ 的逐位等价数学证明

现在所有零件齐备，我们要把它们组装成 Section 4.2 分值最高的压轴核心函数 **`grpo_train_step`（5 分，官方 PDF pp. 21–24）**！

为什么这里必须引入**梯度累积（Gradient Accumulation）**？算一笔显存硬账就明白了：
在 On-Policy GRPO 中，单轮推理采样批次为 $N = B \times G = 32 \times 8 = 256$ 条序列，最大拼接长度约 $S \approx 650$，词表大小 $V = 100,278$。如果试图把 $256$ 条序列一次性塞进 `OLMo-2-0425-1B` 做前向+反向传播，仅输出层 FP32 Logits 张量就高达 $256 \times 650 \times 100278 \times 4\text{ Bytes} \approx 66.8\text{ GB}$，再加上 16 层 Transformer 中间激活值，总显存瞬间冲破 $120\text{ GB}$，在 24GB 的 RTX 3090 上连第 1 步前向都撑不过去！

而一旦把 $N = 256$ 条轨迹切分为 $K = \text{gradient\_accumulation\_steps} = 128$ 个微批次（每个微批次仅 $B_k = 2$ 条序列），单次前向的 Logits 与激活值骤降 $128$ 倍至不到 $1\text{ GB}$，每次 `scaled_loss.backward()` 算完梯度立刻释放该微批次的中间激活图，仅在模型权重的 `.grad` 缓冲区上原位累加梯度！

**但这里潜藏着整道 5 分大题最核心的数学考点——当总轨迹数 $N$ 未必能被 `gradient_accumulation_steps` 整除时，微批次损失该乘什么系数？**

假设整批共有 $N$ 条轨迹，每条轨迹经回答掩码平均后的单序列损失记为 $\ell_b = \frac{1}{\max(L_b, 1)}\sum_{t=1}^S m_{b,t} \ell_{b,t}$。如果不切微批次，整批一次性调用 `aggregate_loss_across_microbatch` 得到的目标总损失是：

$$
\mathcal{L}_{\text{full}} = \frac{1}{N} \sum_{b=1}^{N} \ell_b
$$

现在我们将下标集合 $\{1, \dots, N\}$ 不重不漏地划分为 $K$ 个微批次 $\mathcal{M}_1, \dots, \mathcal{M}_K$，其中第 $k$ 个微批次包含的实际序列条数为 $B_k = \lvert \mathcal{M}_k \rvert$（满足 $\sum_{k=1}^{K} B_k = N$）。在第 $k$ 个微批次上调用 `aggregate_loss_across_microbatch` 返回的微批次平均损失为 $\mathcal{L}_k = \frac{1}{B_k} \sum_{b \in \mathcal{M}_k} \ell_b$。
- **粗糙错误写法（固定除以 `gradient_accumulation_steps` $K$）**：若写成 `(L_k / K).backward()`，当 $N = 10, K = 3$（微批次大小分别为 $[4, 3, 3]$ 或 $[3, 3, 3, 1]$）时，第 $1$ 个微批次里每条样本的权重是 $\frac{1}{4 \times 3} = \frac{1}{12}$，后两个微批次里每条样本的权重却是 $\frac{1}{3 \times 3} = \frac{1}{9} \ne \frac{1}{10}$！微批次累积出的梯度与整批一次性反传的梯度**不相等**，直接挂掉官方边界单测！
- **精确无偏写法（乘以当前微批次序列占比 $\frac{B_k}{N}$，官方 PDF p. 21）**：将每个微批次损失乘上调节因子 $\frac{B_k}{N}$：

$$
\sum_{k=1}^{K} \left( \frac{B_k}{N} \cdot \mathcal{L}_k \right) = \sum_{k=1}^{K} \frac{B_k}{N} \left( \frac{1}{B_k} \sum_{b \in \mathcal{M}_k} \ell_b \right) = \sum_{k=1}^{K} \frac{1}{N} \sum_{b \in \mathcal{M}_k} \ell_b = \frac{1}{N} \sum_{b=1}^{N} \ell_b \equiv \mathcal{L}_{\text{full}}
$$

- $B_k$：当前第 $k$ 个微批次实际包含的序列条数（`len(mb_input_ids)`）；
- $N$：整批 Rollout 的总序列条数（`len(rollout_responses)`）；
- $\frac{B_k}{N}$：分子 $B_k$ 与 `aggregate_loss_across_microbatch` 内部的分母 $\frac{1}{B_k}$ **精确约分抵消**，无论各微批次大小是否均匀，每条轨迹最终获得的梯度权重都严格等于 $\frac{1}{N}$！

![微批次梯度累积序列数重加权 (B_k / B) 精确等价性证明与两微批次张量模拟](assets/A5-02-OnPolicy_GRPO实战/microbatch_grad_accum_reweighting.png)

来源时间：[00:01:00–00:04:45](https://www.bilibili.com/video/BV1gsxm6QE3s?p=11&t=60) — 读图要点：重点审视顶部核心恒等式 $\mathcal{L} = \frac{1}{B}\sum_{b=1}^B \mathcal{L}_b = \sum_k \frac{B_k}{B} \cdot \big(\frac{1}{B_k}\sum_{b \in k} \mathcal{L}_b\big)$ 与左下 `Step 1 / Step 2` 的数值流向——总批次 $8$ 条轨迹拆成两个大小 $B_k = 4$ 的微批次后，`aggregate_loss_across_microbatch` 各自除的是 $\frac{1}{4}$，唯有在 `.backward()` 前乘以 $\frac{4}{8}$，累加进 `param.grad` 的总梯度才与整批除 $\frac{1}{8}$ 完全等价。

除了权重缩放因子，微批次**切分方式**与**整批分词 vs 微批次独立分词**也有两个工程妙招：
1. **用 `torch.tensor_split(indices, gradient_accumulation_steps)` 替代 `range(0, N, N // K)`**：
   仔细想想：当 $N = 10, K = 3$ 时，`microbatch_size = 10 // 3 = 3`，`range(0, 10, 3)` 会切出 `[0:3], [3:6], [6:9], [9:10]` 共 **4 个**微批次（违背了函数文档 *"with `gradient_accumulation_steps` microbatches"* 的精确个数，且若 $N < K$ 时 `N // K == 0` 还会触发 `ValueError: range() arg 3 must not be zero`）！而 `torch.tensor_split(torch.arange(N), K)` 会将 $10$ 条均匀切为 `[4, 3, 3]` 恰恰 **$K = 3$ 个**微批次（若极端单测 $N < K$，只需跳过空切片 `if len(mb_idx) == 0: continue`），既严格跑满 $K$ 步，又永不崩盘！
2. **微批次内部按需动态分词补齐 vs 整批一次性补齐**：
   - 在整批（256 条）一次性调用 `tokenize_prompt_and_output` 简单直接，此时所有微批次都被 Pad 到了全批最长的一条（如 $650$ tokens）；
   - 如果在每个微批次切片 `(mb_prompts, mb_responses)` 上局部调用 `tokenize_prompt_and_output`，每个微批次只需 Pad 到该微批次自己的 `max_len`（平均仅 $200$ tokens 左右），**训练速度还能再白捡 $35\%\text{–}50\%$ 的加速**，且因为 Padding 位掩码全为 $0$，算出的有效对数概率与梯度与整批补齐**完全一致**！下面完整参考代码支持微批次局部动态分词，既极致省显存又极速！

最后，让我们对照原片 P11 的单步流程图，核查 `grpo_train_step` 在微批次循环前后的完整生命周期：

![grpo_train_step 单步更新完整管线：全批打分归一化 -> 微批次重加权反传 -> 梯度裁剪 -> 单次参数更新](assets/A5-02-OnPolicy_GRPO实战/grpo_train_step_pipeline.png)

来源时间：[00:05:15–00:06:15](https://www.bilibili.com/video/BV1gsxm6QE3s?p=11&t=315) — 读图要点：确认哪些步骤在虚线微批次循环**外部**、哪些在**内部**——① 规则打分 `compute_rollout_rewards` 与组归一化 `compute_group_normalized_rewards` **必须在整批 `(B*G,)` 上一次性完成**（绝不能在微批次里做组归一化，因为微批次大小 $B_k=2$ 可能远小于组大小 $G=8$！）；② 虚线框内对每个微批次执行前向、逐词元损失、序列聚合并乘 $\frac{B_k}{B}$ 调 `.backward()`；③ 循环结束后，依次执行 `clip_grad_norm_`（**注意保存其返回值作为裁剪前原始梯度范数！**）、`optimizer.step()` 与 `optimizer.zero_grad()`。

#### 2. `adapters.py` 接线契约与集群单测命令

- **官方推荐函数签名（PDF pp. 22–23，共 18 个参数，请逐字核对名称与默认值！）**：
  ```python
  def grpo_train_step(
      model: PreTrainedModel,
      tokenizer: PreTrainedTokenizer,
      optimizer: Optimizer,
      gradient_accumulation_steps: int,
      max_grad_norm: float | None,
      reward_fn: Callable[[str, str], dict[str, float]],
      repeated_prompts: list[str],
      rollout_responses: list[str],
      repeated_ground_truths: list[str],
      group_size: int,
      # Reward normalization
      baseline: Literal["mean", "none"] = "mean",
      advantage_eps: float = 1e-6,
      advantage_normalizer: Literal["std", "none", "mean"] = "std",
      # Importance reweighting and clipping
      importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
      old_log_probs: torch.Tensor | None = None,
      cliprange: float | None = None,
      # Loss normalization
      loss_normalization: Literal["sequence", "constant"] = "sequence",
      normalization_constant: int | None = None,
  ) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
  ```
- **返回值与必记日志指标（PDF p. 22 & p. 23）**：
  - `loss`：标量 `torch.Tensor`（经梯度累积加权求和后的整批总损失 $\sum_{k=1}^K \frac{B_k}{N} \mathcal{L}_k$，注意用 `.detach()` 累加以免在返回日志张量上滞留多份计算图爆显存！）；
  - `metadata`：字典，官方明确要求**至少记录以下 4 类核心指标**：
    1. 训练总损失（`loss`）；
    2. **裁剪前**的原始参数梯度范数（`grad_norm`）；
    3. 回答区间的平均词元香农熵（`token_entropy`，注意应当用 `response_mask` 仅统计真实回答词元的平均熵，排除 Prompt 与 Padding！）；
    4. 训练奖励统计（平均总奖励 `mean_reward` 与平均格式奖励 `mean_format_reward`，外加强烈推荐顺手算出的 `pass@1` 至 `pass@G`！）。
- **`tests/adapters.py` 接线与全套 7 题联合验收命令**：接通 `run_grpo_train_step` 后，一次性验收本章全部 7 个单元测试：
  ```bash
  # 单项验收 grpo_train_step
  uv run pytest -k test_grpo_train_step_standard_on_policy

  # 一次性验收 Section 4.2 全部 7 大 On-Policy GRPO 单元测试
  uv run pytest -k "test_tokenize_prompt_and_output or test_get_response_log_probs or compute_rollout_rewards or compute_group_normalized_rewards_grpo or test_compute_policy_gradient_loss_on_policy or test_aggregate_loss_across_microbatch_sequence or test_grpo_train_step_standard_on_policy"
  ```

#### 3. 高频踩坑自检清单

> [!warning] `grpo_train_step_standard_on_policy` 五大挂单测与线上爆显存陷阱
> 1. **在每个微批次循环内部误调了 `optimizer.zero_grad()` 或 `optimizer.step()`**：一旦放进微批次循环内部，前 $K-1$ 个微批次辛辛苦苦算出的梯度瞬间被清零，或者从 On-Policy 单次更新蜕变成了 $K$ 次小批次 Off-Policy 更新，参数更新轨迹与官方单测完全南辕北辙！**建议在微批次循环开始前先调一次 `optimizer.zero_grad(set_to_none=True)` 防御调用前残留脏梯度，循环结束后调一次 `step()` + `zero_grad(set_to_none=True)`！**
> 2. **累加 `total_loss += scaled_loss` 时忘了 `.detach()`**：如果直接把带计算图的 `scaled_loss` 累加到 `total_loss` 并返回，PyTorch 无法在每次 `.backward()` 后释放全部 $K=128$ 个微批次的前向计算图，训练到第 10 个微批次就会离奇 OOM！必须写 `total_loss = total_loss + scaled_loss.detach()`！
> 3. **记录了裁剪后的梯度范数，或忽略 `max_grad_norm is None` 分支**：`torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)` 的**返回值**恰恰就是裁剪前的总梯度 $L_2$ 范数！当 `max_grad_norm is None` 时，官方表示不裁剪，此时传入 `float("inf")` 给 `clip_grad_norm_` 即可在不修改任何梯度的前提下，用同一行代码优雅算出总梯度范数！
> 4. **统计 `token_entropy` 时未乘 `response_mask`，把大片 `<pad>` 位置的熵混了进去**：短句子后面补了三四百个 `<pad>`，模型在 `<pad>` 位置预测分布往往极度尖锐或怪异；必须仅对 `response_mask == 1` 的有效回答词元加权求平均熵 `total_masked_entropy / total_response_tokens`！
> 5. **未把微批次输入张量搬到 `model` 所在的同一设备**：`device = next(model.parameters()).device`，务必将 `mb_input_ids`、`mb_labels`、`mb_mask` 与 `mb_advantages` 显式 `.to(device)`。

> [!tip]- `grpo_train_step` 分步实现提示（卡壳时点此展开）
> 1. 校验输入列表长度一致 $N = \text{len}(\text{rollout\_responses})$ 且 `gradient_accumulation_steps >= 1`；对本阶段尚未开启的非标准模式参数（如 `baseline != "mean"`、`advantage_normalizer != "std"`、`importance_reweighting_method != "none"`、`loss_normalization != "sequence"`）抛出 `NotImplementedError`。
> 2. **全批打分与组归一化**：调用 `compute_rollout_rewards` 得 `(raw_rewards, reward_meta)`，再调用 `compute_group_normalized_rewards` 得 `(advantages, adv_meta)`。顺手将 `raw_rewards.reshape(-1, group_size)` 计算 `pass@k`（前 $k$ 条里至少一条 `> 0` 的题目占比）。
> 3. **微批次梯度累积**：获取 `device = next(model.parameters()).device`，先执行 `optimizer.zero_grad(set_to_none=True)`。用 `torch.tensor_split(torch.arange(N), gradient_accumulation_steps)` 切出 $K$ 组下标 `mb_indices`：
>    - 若传入了 `old_log_probs`（整批张量），则在循环前整批调用一次 `tokenize_prompt_and_output` 以便与 `old_log_probs` 的列宽 $S$ 对齐；若 `old_log_probs is None`（标准 On-Policy），既可整批分词也可按微批次局部动态分词以节省填充算力！
>    - 对每个非空微批次（大小 $B_k = \text{len}(\text{mb\_indices})$）：调用 `get_response_log_probs(..., return_token_entropy=True)` $\to$ `compute_policy_gradient_loss` $\to$ `aggregate_loss_across_microbatch` 得 `mb_loss`；
>    - 乘序列权重 `scaled_loss = mb_loss * (B_k / N)`，执行 `scaled_loss.backward()`；
>    - 用 `.detach()` 累加 `total_loss`、回答区间词元总熵与有效回答词元总数。
> 4. **梯度裁剪与单次更新**：设 `clip_val = max_grad_norm if max_grad_norm is not None else float("inf")`，调用 `grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_val)`；随后调用 `optimizer.step()` 与 `optimizer.zero_grad(set_to_none=True)`。
> 5. 组装 `metadata`（含 `loss`、`grad_norm`、`token_entropy`、训练总奖励/格式奖励均值、`pass@k` 等）并返回 `(total_loss, metadata)`。

> [!example]- `cs336_alignment/grpo.py` 完整参考实现与 `tests/adapters.py` 一键接线代码（写完后点此对答案）
> 下面给出整合了 `grpo_train_step` 及 `pass@k` 辅助统计的工业级实现（可与前 6 个函数一并放入 `cs336_alignment/grpo.py`）：
>
> ```python
> from typing import Callable, Literal
> import torch
> from torch.optim import Optimizer
> from transformers import PreTrainedModel, PreTrainedTokenizer
>
>
> def compute_pass_at_k_metrics(
>     raw_rewards: torch.Tensor,
>     group_size: int,
> ) -> dict[str, float]:
>     """
>     计算经验无偏前缀指标 pass@k (1 <= k <= group_size)：
>     在每个问题的首 k 条独立采样轨迹中，至少有 1 条获得正奖励 (reward > 0.5) 的问题占比。
>     """
>     if raw_rewards.numel() == 0 or raw_rewards.numel() % group_size != 0:
>         return {}
>     grouped_correct = (raw_rewards.reshape(-1, group_size) > 0.5)  # (B, G)
>     metrics: dict[str, float] = {}
>     for k in range(1, group_size + 1):
>         if k in (1, 2, 4, 8, group_size):
>             metrics[f"pass@{k}"] = float(
>                 grouped_correct[:, :k].any(dim=-1).float().mean().item()
>             )
>     return metrics
>
>
> def grpo_train_step(
>     model: PreTrainedModel,
>     tokenizer: PreTrainedTokenizer,
>     optimizer: Optimizer,
>     gradient_accumulation_steps: int,
>     max_grad_norm: float | None,
>     reward_fn: Callable[[str, str], dict[str, float]],
>     repeated_prompts: list[str],
>     rollout_responses: list[str],
>     repeated_ground_truths: list[str],
>     group_size: int,
>     # Reward normalization
>     baseline: Literal["mean", "none"] = "mean",
>     advantage_eps: float = 1e-6,
>     advantage_normalizer: Literal["std", "none", "mean"] = "std",
>     # Importance reweighting and clipping
>     importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
>     old_log_probs: torch.Tensor | None = None,
>     cliprange: float | None = None,
>     # Loss normalization
>     loss_normalization: Literal["sequence", "constant"] = "sequence",
>     normalization_constant: int | None = None,
> ) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
>     """
>     执行单步 On-Policy GRPO 参数更新：
>     全批判题与组归一化 -> 拆分为 gradient_accumulation_steps 个微批次按 (B_k / N) 精确重加权反传 ->
>     梯度范数裁剪（记录裁剪前原始范数） -> optimizer.step() -> optimizer.zero_grad()。
>     """
>     total_batch_size = len(rollout_responses)
>     if not (len(repeated_prompts) == total_batch_size == len(repeated_ground_truths)):
>         raise ValueError("repeated_prompts, rollout_responses, repeated_ground_truths 长度必须严格相等")
>     if total_batch_size == 0:
>         raise ValueError("rollout batch 不能为空")
>     if gradient_accumulation_steps <= 0:
>         raise ValueError(f"gradient_accumulation_steps 必须为正整数，收到 {gradient_accumulation_steps}")
>
>     # 阶段边界校验（非标准变体交由各原子函数统一抛出 NotImplementedError）
>     if (
>         baseline != "mean"
>         or advantage_normalizer != "std"
>         or importance_reweighting_method != "none"
>         or loss_normalization != "sequence"
>     ):
>         raise NotImplementedError(
>             "Section 4 标准 On-Policy GRPO 仅支持 baseline='mean', advantage_normalizer='std', "
>             "importance_reweighting_method='none', loss_normalization='sequence'"
>         )
>
>     device = next(model.parameters()).device
>     model.train()
>
>     # 1. 全批计算原始奖励与组内归一化优势（绝不可在微批次内局部做组归一化！）
>     raw_rewards, reward_meta = compute_rollout_rewards(
>         reward_fn=reward_fn,
>         rollout_responses=rollout_responses,
>         repeated_ground_truths=repeated_ground_truths,
>     )
>     advantages, adv_meta = compute_group_normalized_rewards(
>         raw_rewards=raw_rewards,
>         group_size=group_size,
>         baseline=baseline,
>         advantage_eps=advantage_eps,
>         advantage_normalizer=advantage_normalizer,
>     )
>     pass_k_meta = compute_pass_at_k_metrics(raw_rewards, group_size)
>
>     # 2. 清空历史残留梯度，并均匀切分微批次索引（兼容非整除与 N < grad_accum_steps 极端边界）
>     optimizer.zero_grad(set_to_none=True)
>     index_chunks = torch.tensor_split(
>         torch.arange(total_batch_size, dtype=torch.long),
>         gradient_accumulation_steps,
>     )
>
>     total_loss = torch.zeros((), dtype=torch.float32, device=device)
>     total_entropy_sum = 0.0
>     total_resp_tokens = 0.0
>
>     # 3. 微批次前向 + (B_k / N) 精确重加权反向传播
>     for mb_idx in index_chunks:
>         mb_size = int(mb_idx.numel())
>         if mb_size == 0:
>             continue
>
>         idx_list = mb_idx.tolist()
>         mb_prompts = [repeated_prompts[i] for i in idx_list]
>         mb_responses = [rollout_responses[i] for i in idx_list]
>
>         # 微批次局部动态分词右填充：消除跨微批次超长样本带来的冗余 Padding 计算，数学结果严格恒等
>         mb_tok = tokenize_prompt_and_output(mb_prompts, mb_responses, tokenizer)
>         mb_input_ids = mb_tok["input_ids"].to(device)
>         mb_labels = mb_tok["labels"].to(device)
>         mb_mask = mb_tok["response_mask"].to(device)
>         mb_advantages = advantages[mb_idx].to(device)
>
>         logprob_out = get_response_log_probs(
>             model=model,
>             input_ids=mb_input_ids,
>             labels=mb_labels,
>             return_token_entropy=True,
>         )
>         mb_log_probs = logprob_out["log_probs"]           # (B_k, S_k)
>         mb_token_entropy = logprob_out["token_entropy"]   # (B_k, S_k)
>
>         mb_per_token_loss, _ = compute_policy_gradient_loss(
>             raw_rewards_or_advantages=mb_advantages,
>             policy_log_probs=mb_log_probs,
>             importance_reweighting_method=importance_reweighting_method,
>             old_log_probs=None,
>             cliprange=cliprange,
>             response_mask=mb_mask,
>         )
>
>         mb_agg_loss = aggregate_loss_across_microbatch(
>             per_token_policy_gradient_loss=mb_per_token_loss,
>             mask=mb_mask,
>             loss_normalization=loss_normalization,
>             normalization_constant=normalization_constant,
>         )
>
>         # 核心重加权：乘 (B_k / N) 确保累积梯度与整批一次性反传逐位等价
>         weight = float(mb_size) / float(total_batch_size)
>         scaled_loss = mb_agg_loss * weight
>         scaled_loss.backward()
>
>         # 务必 detach 后再统计日志，立刻释放当前微批次前向激活显存
>         total_loss = total_loss + scaled_loss.detach()
>         mask_f = mb_mask.float()
>         total_entropy_sum += float((mb_token_entropy.detach() * mask_f).sum().item())
>         total_resp_tokens += float(mask_f.sum().item())
>
>     # 4. 梯度范数裁剪（记录裁剪前原始 L2 梯度范数）与单次优化器步进
>     clip_threshold = float(max_grad_norm) if max_grad_norm is not None else float("inf")
>     raw_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_threshold)
>
>     optimizer.step()
>     optimizer.zero_grad(set_to_none=True)
>
>     mean_token_entropy = (
>         total_entropy_sum / total_resp_tokens if total_resp_tokens > 0 else 0.0
>     )
>     avg_resp_len = total_resp_tokens / float(total_batch_size)
>
>     metadata: dict[str, torch.Tensor | float] = {
>         "loss": float(total_loss.item()),
>         "grad_norm": float(raw_grad_norm.item()) if isinstance(raw_grad_norm, torch.Tensor) else float(raw_grad_norm),
>         "token_entropy": mean_token_entropy,
>         "avg_response_tokens": avg_resp_len,
>         **reward_meta,
>         **adv_meta,
>         **pass_k_meta,
>     }
>     return total_loss, metadata
> ```
>
> **配套 `tests/adapters.py` 七大钩子一键接线片段**：
> ```python
> from cs336_alignment.grpo import (
>     tokenize_prompt_and_output,
>     get_response_log_probs,
>     compute_rollout_rewards,
>     compute_group_normalized_rewards,
>     compute_policy_gradient_loss,
>     aggregate_loss_across_microbatch,
>     grpo_train_step,
> )
>
> # 在 tests/adapters.py 对应 run_* 钩子函数体内分别 return 调用上述同名函数即可（参数签名 100% 一致）！
> ```

---

### 自测

完成了全部 7 个组件的编码并通过单测后，请检验你对以下两处**一旦改动假设就会悄悄算错梯度**的深层边界是否真正吃透：

1. **常数归一化（Dr. GRPO 预览）下的微批次缩放变式**：在本章 2.7 节中，当 `loss_normalization == "sequence"` 时，因为 `aggregate_loss_across_microbatch` 内部除以了当前微批次序列数 $B_k$，所以我们在 `grpo_train_step` 里必须乘上权重 $\frac{B_k}{N}$ 才能让总损失等于 $\frac{1}{N}\sum_{b=1}^{N} \ell_b$。请问：到了下一篇我们实现 `loss_normalization == "constant"`（此时 `aggregate_loss_across_microbatch` 内部**不再除以 $B_k$**，而是将微批次内所有回答词元的损失直接加总后除以固定全局常数 $Z$，即返回 $\tilde{\mathcal{L}}_k = \frac{1}{Z} \sum_{b \in \mathcal{M}_k} \sum_{t} m_{b,t} \ell_{b,t}$）时，`grpo_train_step` 里还能再乘以 $\frac{B_k}{N}$ 吗？此时应该乘什么系数才能保证微批次累积梯度等于整批一次性反传的梯度 $\nabla_\theta \big(\frac{1}{Z} \sum_{b=1}^{N} \sum_t m_{b,t} \ell_{b,t}\big)$？
2. **微批次局部动态 Padding vs 整批全局 Padding 的等价性边界**：在 2.7 节参考实现中，我们在每个微批次内部局部调用了 `tokenize_prompt_and_output(mb_prompts, mb_responses, tokenizer)`，使得微批次 1 的序列长度可能是 $S_1 = 180$，微批次 2 的序列长度可能是 $S_2 = 420$（两者的右侧 `<pad>` 个数不同）。请从因果注意力掩码（Causal Attention Mask）的角度严格论证：为什么右侧多补或少补 240 个 `<pad>` 词元，对前面真实回答词元的条件对数概率 $\log \pi_\theta(y_t \mid x, y_{<t})$ 和反向传播梯度**没有任何影响**？如果把右填充换成了未传 `attention_mask` 的**左填充**呢？

### 参考解答

1. **`loss_normalization == "constant"` 时的微批次权重系数**：
   **绝对不能再乘 $\frac{B_k}{N}$**（除非你设计的契约是让整批总损失额外再除以总序列数 $N$）！让我们直接把 $K$ 个微批次的返回值加起来核验：
   $$\sum_{k=1}^{K} 1 \cdot \tilde{\mathcal{L}}_k = \sum_{k=1}^{K} \left( \frac{1}{Z} \sum_{b \in \mathcal{M}_k} \sum_{t=1}^{S} m_{b,t} \, \ell_{b,t} \right) = \frac{1}{Z} \sum_{b=1}^{N} \sum_{t=1}^{S} m_{b,t} \, \ell_{b,t} \equiv \tilde{\mathcal{L}}_{\text{full}}$$
   因为常数归一化内部使用的是**跨样本求和（Sum）**而非跨样本求均值（Mean），各个微批次的返回值本身就已经具备**可加性**！因此当 `loss_normalization == "constant"` 时，微批次重加权系数应当为 **$1.0$**（若定义为跨批求序列平均但每条序列除以常数 $C$，即 $\frac{1}{B_k}\sum_{b\in\mathcal{M}_k} \frac{1}{C}\sum_t m_{b,t}\ell_{b,t}$，则才继续乘 $\frac{B_k}{N}$——具体取决于 `aggregate_loss_across_microbatch` 在 `"constant"` 模式下是总和除 $Z$ 还是单序列除 $C$ 再求批均值，官方 PDF p. 20 明确定义为 *"normalize **total** loss by a constant"*，故权重恰为 $1.0$！提前想通这一点，下一篇 `A5-03` 就避开了一个超级大坑！）。
2. **因果下三角掩码对右侧 Padding 的天然隔离性**：
   在解码器自回归 Transformer（如 `OLMo-2`）中，因果自注意力掩码是严格下三角矩阵：位置 $t$ 的隐藏状态 $h_t$ **只允许关注下标 $\le t$ 的左侧历史词元**，对下标 $> t$ 的未来词元注意力权重严格为 $0$，且位置编码 `position_ids = [0, 1, ..., t]` 仅取决于距序列左起点的偏移量。
   - **右填充（Right Padding）下**：所有 `<pad>` 都排在真实回答的右侧（下标 $> t_{\text{end}}$），左侧的 `position_ids` 与注意力历史完全不变，且右侧 `<pad>` 位置产生的垃圾损失被 `response_mask == 0` 精确乘零抹除，故前向 `log_probs` 与反向梯度在数学上**严格不变**（仅受 FlashAttention 浮点分块结合律 $10^{-7}$ 量级舍入影响）。
   - **若误用未传 `attention_mask` 的左填充（Left Padding）**：序列开头塞入 `<pad>` 不仅会把所有真实词元的 RoPE 旋转位置编码 `position_ids` 整体右移，还会让真实词元把左侧的 `<pad>` 当成真实上文去计算注意力 Key/Value，算出的 `log_probs` 完全错误！

### 本章小结

- **分词与评分铁律**：独立分词且 `add_special_tokens=False` 后直接列表相加，杜绝 BPE 边界粘连；`response_mask` 与去头后的 `labels` 严格同步切片 `[:, 1:]`；提取对数概率与香农熵前先将 BF16 Logits 升至 FP32，并用 `logsumexp` 恒等式兼顾零 `NaN` 与低显存峰值。
- **统计与聚合铁律**：组归一化必须在整批 `(B, G)` 上调用 PyTorch 默认带贝塞尔修正（`correction=1`）的 `torch.std` 并把 `advantage_eps` 加在根号外；代理损失必带负号 `-adv.detach() * policy_log_probs`；序列归一化必先在单序列内按 `mask.sum(-1).clamp(min=1)` 求均值，再跨微批次求序列均值。
- **梯度累积铁律**：在 `sequence` 归一化下，每个微批次损失必须乘上实际序列占比 $\frac{B_k}{N}$ 再 `.backward()`，循环外仅执行一次 `clip_grad_norm_`（记录裁剪前原始范数）、`optimizer.step()` 与 `optimizer.zero_grad()`。

---

## 第三章 双卡 RTX 3090 在线 GRPO 训练主循环与三大实训实验（Section 4.3）

### 3.1 实验室双卡 RTX 3090 (2×24GB) 显存账单、NCCL 热同步与 Slurm 部署架构

进入 Section 4.3（PDF pp. 24–26），我们要把第二章手写并通过单测的 `grpo_train_step` 嵌入完整的双卡在线强化学习主循环，在 GSM8K 数据集上实打实把 `allenai/OLMo-2-0425-1B` 从“零样本几乎一道题都算不对”训成能够稳定一步步推导的推理模型。

在直接照搬官方 PDF 第 24 页的推荐超参数之前，请务必先算清**斯坦福教学集群 `B200 (192GB)` 与我们实验室 `5 节点 12×RTX 3090 (24GB)` 集群之间的硬件代差账单**：

| 资源与配置项 | 2026 官方 PDF 默认值（针对 192GB B200） | 实验室双卡 RTX 3090 节点（如 `node1` 2×24GB）黄金适配值 | 调整依据与数学等价性说明 |
| :--- | :--- | :--- | :--- |
| **物理卡拓扑分工** | `GPU 0`: Policy + AdamW；`GPU 1`: `VLLMServer` | 单节点内申请 `--nodes=1 --gres=gpu:2`（`cuda:0` 训练，`cuda:1` 推理） | 同节点双卡经 PCIe Gen4 直连，NCCL 热同步 $2.96\text{ GB}$ 权重耗时 $< 0.2\text{ s}$，避开跨节点千兆以太网瓶颈 |
| **单轮批次规模** | `rollout_batch_size = 256`（$B=32, G=8$） | **保持 `256`（$B=32, G=8$）完全不变** | 严格保持与官方完全相同的有效批次大小与组方差统计性质 |
| **梯度累积步数** | `gradient_accumulation_steps = 32`（微批 $8$） | **调大至 `128`（微批 $B_k = 2$；极限可设 `256`）** | 凭借 2.7 节的 $\frac{B_k}{N}$ 精确重加权，微批设为 $2$ 与微批设为 $8$ 的累积梯度**数学逐位等价**！ |
| **`GPU 0` 峰值显存** | $\sim 42\text{ GB}$（微批 $8$ 时轻松容纳） | **$\sim 18.6\text{ GB} < 24\text{ GB}$**（安全余量 $> 5\text{ GB}$） | 模型 BF16 权重 $2.96\text{ GB}$ + 梯度 $2.96\text{ GB}$ + FP32 AdamW 状态 $11.84\text{ GB}$ + 微批 $2$ 激活 $\sim 0.9\text{ GB}$ |
| **`GPU 1` vLLM 显存** | 默认 `0.90` | `gpu_memory_utilization = 0.75` | `OLMo-2-1B` 权重仅占 $3\text{ GB}$，划出 $\sim 15\text{ GB}$ PagedAttention KV Cache 足以高并发吞吐 $256$ 条轨迹 |
| **大文件存储落盘** | 当前工作目录 | **`~/data1/cs336_a5/`（14TB 大存储盘）** | 每个 Checkpoint 约 $3.0\text{ GB}$，4 种子 + 消融十余组实验必须落盘 `~/data1/`，严禁塞爆主目录 |

原片 P12 展示了主训练脚本 `grpo_train.py` 的初始化装配逻辑——先将 `torch.cuda.set_device(policy_gpu)` 绑定到训练卡 `cuda:0` 以确保显存峰值监控准确，再依次加载 BF16 策略模型、无权重衰减（`weight_decay=0.0`, `betas=(0.9, 0.95)`）的 `AdamW` 优化器，并在另一张卡 `cuda:1` 上拉起 `VLLMServer` 并建立 NCCL 权重传输组：

![grpo_train.py 主入口初始化：数据切片、BF16 策略模型、AdamW 优化器与 VLLMServer 装配](assets/A5-02-OnPolicy_GRPO实战/grpo_train_main_loop_init.png)

来源时间：[00:11:00–00:12:15](https://www.bilibili.com/video/BV1gsxm6QE3s?p=12&t=660) — 读图要点：留意代码中三个极易被忽视的工程护栏——① 第 460–461 行对 GSM8K 训练集切片前 $6400$ 条（恰供 $200\text{ steps} \times 32\text{ prompts/step} = 6400$ 道不重复训练题完整遍历 1 个 Epoch！）、验证集固定取至少 $1024$ 条以压低评估随机噪声；② 第 472 行 `AdamW` 显式采用大模型 RL 标准动量 `betas=(0.9, 0.95), weight_decay=0.0`；③ `VLLMServer` 启动后务必放入 `try ... finally: server.stop()` 块中，防止训练异常中断时僵尸 vLLM 子进程死锁占满实验室 `GPU 1` 显存。

---

### 3.2 `Problem (grpo_experiments_standard_on_policy)`：50 步冒烟验证、4 种子置信区间与 200 步突破 $49\%$ 准确率全复盘（10 分）

#### 1. 问题动机、三阶段实验任务与 7 大监控指标动力学深度解读

这道 10 分核心大题（官方 PDF p. 25）严格遵循工业界做 RL 实验的科学推进节奏，分为 **(a) 编写完整训练闭环脚本**、**(b) 单种子 50 步冒烟嗅探（Smoke Test）** 与 **(c) 4 随机种子 200 步正式实验（验收底线：跨种子平均最终验证集准确率 $\ge 25\%$）** 三个递进环节。

为什么官方刻意要求先跑 50 步嗅探实验，而不是一上来就挂上 4 个种子跑十几个小时？原片 P13 实跑的 50 步曲线给出了最生动的答案——**RLVR 独有的“前 20 步静默期与点火拐点”现象**：

![50 步单种子冒烟验证曲线：前 20 步零奖励静默期、点火跃升与响应长度先降后升动力学](assets/A5-02-OnPolicy_GRPO实战/smoke_test_50steps_curves.png)

来源时间：[00:06:05–00:07:20](https://www.bilibili.com/video/BV1gsxm6QE3s?p=13&t=365) — 读图要点：仔细观察左图 `(1) reward` 在 `step 0–20` 之间几乎贴着 $0\%$ 水平线一动不动！千万不要误以为代码写挂了就急着 `scancel` 杀任务——这是因为初始 `OLMo-2-0425-1B` 在零样本 `r1_zero` 下答对率不足 $0.5\%$，前十几步里 32 道题的 8 条采样几乎全军覆没（组内全 $0 \implies$ 优势全 $0 \implies$ 梯度全 $0$）；一旦在 `step 20` 左右偶然采样出第一批格式与答案双正确的“火种轨迹”（验证准确率首次跳出 $0.39\%$），正优势立刻在数步之内形成正反馈雪崩，到 `step 50` 验证准确率已飙升至 **$35.5\%$**、格式遵循率从 $42.6\%$ 跃升至 **$88.0\%$**！同时看右图 `(3) 平均响应长度` 呈现经典的 **“U 型先降后升”**：`step 0–15` 从 $118$ 降到 $97\text{ tokens}$（模型率先学会输出 `</answer>` 干净利落停笔，截断率减半），`step 20–50` 回升至 $171\text{ tokens}$（模型开始展开多步算术推导，其中答对样本平均 $120\text{ tokens}$，而答错样本因反复兜圈平均达 $177\text{ tokens}$）。

确认 50 步点火成功且生成的 Rollouts 推理通顺后，即可启动 4 个随机种子（如 `seed ∈ {2025, 2026, 2027, 2028}`）各跑满 200 步。由于 RL 采样探索具有强烈的路径依赖与自强化放大效应，**绝不允许只画一条单次运行曲线或只画一条光秃秃的均值线**！官方 PDF 第 24–25 页推荐了三种规范的跨种子方差可视化范式：

$$
\text{CI}_{95\%}(t) = \bar{x}_t \pm 1.96 \cdot \frac{s_t}{\sqrt{n}}, \qquad \bar{x}_t = \frac{1}{n} \sum_{m=1}^{n} x_{m,t}, \qquad s_t = \sqrt{\frac{1}{n - 1} \sum_{m=1}^{n} (x_{m,t} - \bar{x}_t)^2}
$$

- $n = 4$：独立运行的随机种子数量；
- $x_{m,t}$：第 $m$ 个种子在第 $t$ 个 Rollout 步记录到的标量指标值；
- $\bar{x}_t, s_t$：第 $t$ 步跨 $n$ 个种子的样本均值与无偏样本标准差（注意：题面 PDF p. 24 印刷的 $\mu \pm 1.96 * \sqrt{\frac{\sigma}{n}}$ 属于把 $\sigma^2$ 漏写了平方的常见笔误，量纲上标准误 Standard Error 必须是**标准差除以根号 $n$** 即 $\frac{s_t}{\sqrt{n}}$，这样才与均值 $\bar{x}_t$ 拥有相同的百分比量纲！）。

![三种跨随机种子方差可视化规范对比：4 条原始细线叠加均值、95% 标准误置信带与极值包络带](assets/A5-02-OnPolicy_GRPO实战/multi_seed_variance_plotting_styles.png)

来源时间：[00:07:25–00:08:05](https://www.bilibili.com/video/BV1gsxm6QE3s?p=13&t=445) — 读图要点：对比三幅子图的表达力——当种子数较少（$n = 4$）时，左图 `(1) 均值 + 4 条实际 run` 最诚实透明，能一眼看清 `seed 2027` 点火略晚（约第 35 步起飞），但四个种子在 100 步后高度收束；中图 `(2) 均值 ± 1.96σ/√n` 与右图 `(3) 均值 + 每步最小/最大值` 则更适合在多组算法消融（如 `A5-03` 多曲线同图对比）时保持画面清爽。

接下来，我们把 4 个种子 200 步正式实验要求交付的**训练侧 6 大指标**与**验证侧 4 大指标**放在一起做全景动力学诊断——这也是你在撰写 `writeup.pdf` 实验评述时的满分分析标杆：

![200 步 4 随机种子训练侧六大核心指标演化看板（代理损失、裁剪前梯度范数、词元熵、训练总分/格式分、响应长度）](assets/A5-02-OnPolicy_GRPO实战/grpo_200steps_4seeds_train_metrics.png)

来源时间：[00:08:10–00:10:20](https://www.bilibili.com/video/BV1gsxm6QE3s?p=13&t=490) — 读图要点：逐格解读训练侧三大反直觉现象——① 左上 `代理损失 (-A·log π)` **完全不会像交叉熵那样单调下降**（在 `step 30–50` 点火期短暂下探至 `-0.04` 后长期在 `-0.01` 附近窄幅震荡），因为每一步都是在全新采样的轨迹上将优势重新中心化为均值 $0$，代理损失的绝对数值不代表模型好坏，仅用于在当前点提供上升梯度！② 中上 `梯度范数（裁剪前）` 在前 20 步静默期为 $0$，点火后稳定在 `0.55–0.75` 之间（偶发尖峰被 `max_grad_norm=1.0` 安全削平）；③ 右上 `token 熵` 从基座的 `2.61 nats` 经历“前 50 步快速收窄至 `1.51 nats`（锁定 XML 标签格式与算术句式）+ 后 150 步缓步降至 `1.18 nats`”的两阶段健康收敛，既未发生归零坍缩，也未发散爆炸。

再看决定本道 10 分题最终成绩的验证集（GSM8K `test.jsonl` 前 $1024$ 题）表现：

![200 步 4 随机种子验证集四大指标演化：约 40 步突破 25% 验收线、最终稳定收敛至 49.2%](assets/A5-02-OnPolicy_GRPO实战/grpo_200steps_4seeds_val_metrics.png)

来源时间：[00:10:20–00:11:35](https://www.bilibili.com/video/BV1gsxm6QE3s?p=13&t=620) — 读图要点：核对左上 `验证 reward (= 答对率)` 与虚线 `25% 验收线` 的交点——仅需约 **42 个训练步**，4 种子平均准确率即一举跨过官方 $25\%$ 及格线，200 步结束时 4 个种子终值紧密落在 **`48.8%–49.6%`（均值 `49.2%`，跨种子极差仅 `0.8` 个百分点！）**，较未经训练的零样本基座（$< 0.5\%$）实现了两个数量级的推理能力跃迁！与此同时，右上格式遵循率稳定在 `91.2%–95.8%`（均值 `92.8%`），左下平均响应长度收敛在 `153–177 tokens`，右下超长截断率从开局 `4.0%` 压低至 `0.95%–1.46%`。更令人振奋的是：若在 `step 200` 权重上测每题采 8 条的 **`pass@8`**，准确率更是高达 **`78.12%`**！

#### 2. 高频工程踩坑自检清单

> [!warning] 主训练循环与双卡实验五大常见翻车陷阱
> 1. **漏做每步采样前的 `server.sync_policy_weights(policy)`**：如果只在初始化时同步了一次、忘记在 `for step in range(...)` 循环开头同步最新权重，`GPU 1` 上的 vLLM 会一直用未训练的基座 $\pi_{\theta_0}$ 吐垃圾回答，`GPU 0` 则在严重偏离当前分布的陈旧样本上无裁剪盲更，几步之内直接崩溃！
> 2. **评估时把 `n_val_examples` 设得太小（如只测 64 题）**：单题二值打分在 $N=64$ 时的 95% 采样误差高达 $\pm 12\%$，曲线抖成锯齿根本看不出趋势。务必遵循官方要求评估至少 **`1024` 道验证题**（在 RTX 3090 vLLM 上跑 1024 题仅需约 $10\text{ s}$！）。
> 3. **验证评估时用了贪心 `temperature=0.0` 还是采样 `temperature=1.0` 未统一口径**：官方 `r1_zero` 提示词实验默认推理采样温度为 `1.0, top_p=1.0`（也可固定 `temperature=0.0` 贪心解码，但必须在训练全程及后续消融实验中**严格保持同一套评估采样超参**，切忌中途混用导致基线不可比！）。
> 4. **每 10 步无脑 `save_pretrained` 撑爆磁盘配额**：`OLMo-2-0425-1B` BF16 权重单次落盘约 $3.0\text{ GB}$，如果每 10 步存一个快照，4 个种子就吃掉 $240\text{ GB}$！务必将 `--output-dir` 指向实验室大盘 `~/data1/cs336_a5/runs/`，且仅保留 `latest`（或 `step_100` 与 `step_200`）。
> 5. **计算节点无外网连接时 `wandb.init` 卡死或超时**：实验室 Slurm 计算节点建议统一默认开启 `WANDB_MODE=offline`（同时把每步指标同步追加写入本地 `metrics.jsonl`，画图脚本直接读 `metrics.jsonl` 既秒出矢量图又不怕断网！）。

> [!tip]- 主训练脚本 `grpo_train.py` 与多随机种子实验分步实现提示（卡壳时点此展开）
> 1. **命令行参数设计**：支持 `--model-id`（指向本地预下载好的 `~/data1/models/OLMo-2-0425-1B`）、`--train-path` / `--val-path`、`--prompt-mode`（`r1_zero` / `question_only` / `r1_zero_three_shot`，自动绑定对应的 `.prompt` 模板与判题函数 `r1_zero_reward_fn` 或 `question_only_reward_fn`）、`--num-rollout-steps 200`、`--rollout-batch-size 256`、`--group-size 8`、`--gradient-accumulation-steps 128`、`--lr 1e-5`、`--policy-gpu 0`、`--vllm-gpu 1`、`--seed`。
> 2. **双卡生命周期管理**：`torch.cuda.set_device(args.policy_gpu)` $\to$ `get_model_and_tokenizer` $\to$ `AdamW(..., betas=(0.9, 0.95), weight_decay=0.0)` $\to$ 实例化并启动 `VLLMServer(gpu=args.vllm_gpu, ...)` $\to$ 调用 `server.init_weight_sync(f"cuda:{args.policy_gpu}")`，外层用 `try ... finally: server.stop()` 守护。
> 3. **Step 0 基线评估与主循环**：在正式进入 `step = 1..200` 前，先 `server.sync_policy_weights(policy)` 跑一次 `step = 0` 验证集评估锚定起点；随后每步取 $B = 32$ 道训练题，将每个格式化 `prompt` 重复 $G = 8$ 次（或传 `n=8`）调 `server.generate_completions` 采出 $256$ 条回答 $\to$ 调 `grpo_train_step` 完成一次微批次累积更新 $\to$ 每 10 步同步权重跑一次 1024 题验证集并写入 `metrics.jsonl`，每 40 步落盘一批真实训练/验证 `rollouts_step_{step}.jsonl` 供定性检视。
> 4. **多随机种子绘图**：读取 4 个种子目录下的 `metrics.jsonl`，按 `step` 对齐求均值 $\bar{x}_t$ 与无偏标准差 $s_t$，用 `plt.fill_between(steps, mean - 1.96 * std / np.sqrt(n), mean + 1.96 * std / np.sqrt(n), alpha=0.2)` 叠加半透明 95% 置信区间带及 4 条低透明度单次轨迹细线。

> [!example]- 完整主训练脚本、实验室双卡 3090 Slurm 作业脚本、多随机种子绘图代码与定性案例答卷（写完后点此对答案）
> #### 1. 完整可运行主训练脚本 `scripts/grpo_train.py`（严格对齐 2026 官方 `VLLMServer` 与 `grpo_train_step` 接口）
>
> ```python
> #!/usr/bin/env python3
> """
> CS336 Spring 2026 Assignment 5 Section 4.3:
> Standard On-Policy GRPO Training Loop with Dual-GPU NCCL Weight Sync (GPU 0 Policy + GPU 1 VLLMServer).
> """
> from __future__ import annotations
>
> import argparse
> import json
> import os
> import random
> import time
> from pathlib import Path
> from typing import Any, Callable
>
> import numpy as np
> import torch
>
> from cs336_alignment.checkpoint import get_model_and_tokenizer
> from cs336_alignment.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn
> from cs336_alignment.grpo import compute_pass_at_k_metrics, compute_rollout_rewards, grpo_train_step
> from cs336_alignment.vllm_utils import VLLMServer
>
> PROMPT_CONFIGS: dict[str, dict[str, Any]] = {
>     "r1_zero": {
>         "template_relpath": "cs336_alignment/prompts/r1_zero.prompt",
>         "reward_fn": r1_zero_reward_fn,
>         "stop": ["</answer>"],
>     },
>     "r1_zero_three_shot": {
>         "template_relpath": "cs336_alignment/prompts/r1_zero_three_shot.prompt",
>         "reward_fn": r1_zero_reward_fn,
>         "stop": ["</answer>"],
>     },
>     "question_only": {
>         "template_relpath": "cs336_alignment/prompts/question_only.prompt",
>         "reward_fn": question_only_reward_fn,
>         "stop": [],  # question_only 无 </answer> 闭合标签，不设该停止串
>     },
> }
>
>
> def load_jsonl(path: Path) -> list[dict[str, Any]]:
>     rows: list[dict[str, Any]] = []
>     with path.open("r", encoding="utf-8") as f:
>         for line in f:
>             if line.strip():
>                 rows.append(json.loads(line))
>     return rows
>
>
> def extract_qa(item: dict[str, Any]) -> tuple[str, str]:
>     q = item.get("question", item.get("problem", "")).strip()
>     ans = str(item.get("answer", item.get("expected_answer", ""))).strip()
>     # GSM8K 官方 jsonl 若包含 '#### 42' 后缀，提取井号后的净标准答案（若已预处理则原样保留）
>     if "####" in ans:
>         ans = ans.split("####")[-1].strip()
>     return q, ans
>
>
> def build_sampling_params(max_tokens: int, temperature: float, stop_strs: list[str]) -> dict[str, Any]:
>     params: dict[str, Any] = {
>         "temperature": temperature,
>         "top_p": 1.0,
>         "max_tokens": max_tokens,
>     }
>     if stop_strs:
>         params["stop"] = stop_strs
>         params["include_stop_str_in_output"] = True
>     return params
>
>
> def evaluate_on_val(
>     server: VLLMServer,
>     tokenizer: Any,
>     val_examples: list[dict[str, Any]],
>     prompt_template: str,
>     reward_fn: Callable[[str, str], dict[str, float]],
>     sampling_params: dict[str, Any],
> ) -> tuple[dict[str, float], list[dict[str, Any]]]:
>     t0 = time.perf_counter()
>     prompts: list[str] = []
>     gts: list[str] = []
>     for ex in val_examples:
>         q, gt = extract_qa(ex)
>         prompts.append(prompt_template.format(question=q))
>         gts.append(gt)
>
>     completions = server.generate_completions(prompts=prompts, sampling_params=sampling_params)
>     responses = [c.text if hasattr(c, "text") else str(c) for c in completions]
>
>     raw_rewards, reward_meta = compute_rollout_rewards(reward_fn, responses, gts)
>     tok_lens = [len(tokenizer.encode(r, add_special_tokens=False)) for r in responses]
>     max_tok = int(sampling_params["max_tokens"])
>     trunc_frac = sum(1 for l in tok_lens if l >= max_tok) / max(len(tok_lens), 1)
>
>     val_metrics = {
>         "val/reward": reward_meta["mean_reward"],
>         "val/format_reward": reward_meta["mean_format_reward"],
>         "val/answer_reward": reward_meta["mean_answer_reward"],
>         "val/avg_response_length": float(np.mean(tok_lens)) if tok_lens else 0.0,
>         "val/truncation_rate": float(trunc_frac),
>         "val/eval_time_sec": time.perf_counter() - t0,
>     }
>     sample_records = [
>         {
>             "prompt": prompts[i],
>             "response": responses[i],
>             "ground_truth": gts[i],
>             "reward": float(raw_rewards[i].item()),
>             "num_tokens": tok_lens[i],
>         }
>         for i in range(min(16, len(responses)))
>     ]
>     return val_metrics, sample_records
>
>
> def parse_args() -> argparse.Namespace:
>     p = argparse.ArgumentParser(description="On-Policy GRPO on GSM8K (CS336 Spring 2026)")
>     p.add_argument("--model-id", type=str, default="allenai/OLMo-2-0425-1B")
>     p.add_argument("--train-path", type=Path, default=Path("data/gsm8k/train.jsonl"))
>     p.add_argument("--val-path", type=Path, default=Path("data/gsm8k/test.jsonl"))
>     p.add_argument("--output-dir", type=Path, required=True)
>     p.add_argument("--prompt-mode", choices=list(PROMPT_CONFIGS.keys()), default="r1_zero")
>     p.add_argument("--n-train-examples", type=int, default=6400)
>     p.add_argument("--n-val-examples", type=int, default=1024)
>     p.add_argument("--num-rollout-steps", type=int, default=200)
>     p.add_argument("--rollout-batch-size", type=int, default=256)
>     p.add_argument("--group-size", type=int, default=8)
>     p.add_argument("--gradient-accumulation-steps", type=int, default=128)
>     p.add_argument("--lr", type=float, default=1e-5)
>     p.add_argument("--max-grad-norm", type=float, default=1.0)
>     p.add_argument("--temperature", type=float, default=1.0)
>     p.add_argument("--max-tokens", type=int, default=512)
>     p.add_argument("--eval-every", type=int, default=10)
>     p.add_argument("--log-rollouts-every", type=int, default=40)
>     p.add_argument("--save-every", type=int, default=100)
>     p.add_argument("--policy-gpu", type=int, default=0)
>     p.add_argument("--vllm-gpu", type=int, default=1)
>     p.add_argument("--vllm-gpu-util", type=float, default=0.75)
>     p.add_argument("--seed", type=int, default=2026)
>     p.add_argument("--use-wandb", action="store_true")
>     p.add_argument("--wandb-project", type=str, default="cs336-a5-grpo")
>     return p.parse_args()
>
>
> def main() -> None:
>     args = parse_args()
>     assert args.rollout_batch_size % args.group_size == 0
>     n_prompts_per_step = args.rollout_batch_size // args.group_size
>
>     args.output_dir.mkdir(parents=True, exist_ok=True)
>     metrics_path = args.output_dir / "metrics.jsonl"
>
>     random.seed(args.seed)
>     np.random.seed(args.seed)
>     torch.manual_seed(args.seed)
>     torch.cuda.manual_seed_all(args.seed)
>
>     prompt_cfg = PROMPT_CONFIGS[args.prompt_mode]
>     prompt_template = Path(prompt_cfg["template_relpath"]).read_text(encoding="utf-8")
>     reward_fn = prompt_cfg["reward_fn"]
>     sampling_params = build_sampling_params(args.max_tokens, args.temperature, prompt_cfg["stop"])
>
>     # 加载并打乱训练集，固定截取前 n_val_examples 条验证集
>     train_all = load_jsonl(args.train_path)
>     random.shuffle(train_all)
>     train_examples = train_all[: args.n_train_examples]
>     val_examples = load_jsonl(args.val_path)[: args.n_val_examples]
>
>     policy_device = f"cuda:{args.policy_gpu}"
>     torch.cuda.set_device(args.policy_gpu)
>     policy, tokenizer = get_model_and_tokenizer(args.model_id, device=policy_device)
>     optimizer = torch.optim.AdamW(
>         policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0
>     )
>
>     wandb_run = None
>     if args.use_wandb:
>         import wandb
>         wandb_run = wandb.init(
>             project=args.wandb_project,
>             name=args.output_dir.name,
>             config=vars(args),
>         )
>
>     server = VLLMServer(
>         model_id=args.model_id,
>         gpu=args.vllm_gpu,
>         seed=args.seed,
>         gpu_memory_utilization=args.vllm_gpu_util,
>     )
>
>     def record_metrics(step: int, payload: dict[str, Any]) -> None:
>         row = {"step": step, **payload}
>         with metrics_path.open("a", encoding="utf-8") as f:
>             f.write(json.dumps(row, ensure_ascii=False) + "\n")
>         if wandb_run is not None:
>             wandb_run.log(row, step=step)
>
>     try:
>         server.init_weight_sync(policy_device=policy_device)
>
>         # Step 0：同步初始基座权重并测得训练前基线表现
>         policy.eval()
>         server.sync_policy_weights(policy)
>         val0, samples0 = evaluate_on_val(
>             server, tokenizer, val_examples, prompt_template, reward_fn, sampling_params
>         )
>         record_metrics(0, val0)
>         (args.output_dir / "val_rollouts_step_000.json").write_text(
>             json.dumps(samples0, indent=2, ensure_ascii=False), encoding="utf-8"
>         )
>         print(f"[Step 000] Val Reward={val0['val/reward']:.4f} | Format={val0['val/format_reward']:.4f}")
>
>         for step in range(1, args.num_rollout_steps + 1):
>             t_step = time.perf_counter()
>             start_idx = ((step - 1) * n_prompts_per_step) % len(train_examples)
>             batch_items = [
>                 train_examples[(start_idx + k) % len(train_examples)]
>                 for k in range(n_prompts_per_step)
>             ]
>
>             # A. 构造重复 group_size 次的对齐列表：[p1, p1, ..., p1 (G次), p2, ...]
>             repeated_prompts: list[str] = []
>             repeated_gts: list[str] = []
>             for item in batch_items:
>                 q, gt = extract_qa(item)
>                 formatted_p = prompt_template.format(question=q)
>                 repeated_prompts.extend([formatted_p] * args.group_size)
>                 repeated_gts.extend([gt] * args.group_size)
>
>             # B. 在线热同步当前最新策略权重至 GPU 1 vLLM（清空旧权重 KV Cache）并采样轨迹
>             policy.eval()
>             server.sync_policy_weights(policy)
>             t_gen = time.perf_counter()
>             completions = server.generate_completions(
>                 prompts=repeated_prompts, sampling_params=sampling_params
>             )
>             rollout_responses = [c.text if hasattr(c, "text") else str(c) for c in completions]
>             gen_sec = time.perf_counter() - t_gen
>
>             # C. 在 GPU 0 执行微批次梯度累积与单次参数更新
>             t_train = time.perf_counter()
>             _, step_meta = grpo_train_step(
>                 model=policy,
>                 tokenizer=tokenizer,
>                 optimizer=optimizer,
>                 gradient_accumulation_steps=args.gradient_accumulation_steps,
>                 max_grad_norm=args.max_grad_norm,
>                 reward_fn=reward_fn,
>                 repeated_prompts=repeated_prompts,
>                 rollout_responses=rollout_responses,
>                 repeated_ground_truths=repeated_gts,
>                 group_size=args.group_size,
>             )
>             train_sec = time.perf_counter() - t_train
>
>             log_payload: dict[str, Any] = {
>                 "train/loss": step_meta["loss"],
>                 "train/grad_norm": step_meta["grad_norm"],
>                 "train/token_entropy": step_meta["token_entropy"],
>                 "train/reward": step_meta["mean_reward"],
>                 "train/format_reward": step_meta["mean_format_reward"],
>                 "train/avg_response_length": step_meta["avg_response_tokens"],
>                 "train/zero_std_group_frac": step_meta["zero_std_group_fraction"],
>                 "train/pass@1": step_meta.get("pass@1", 0.0),
>                 f"train/pass@{args.group_size}": step_meta.get(f"pass@{args.group_size}", 0.0),
>                 "perf/gen_sec": gen_sec,
>                 "perf/train_sec": train_sec,
>                 "perf/step_sec": time.perf_counter() - t_step,
>             }
>
>             # D. 定期保存当前批次训练轨迹用于定性诊断
>             if args.log_rollouts_every > 0 and step % args.log_rollouts_every == 0:
>                 rollout_dump = [
>                     {
>                         "prompt": repeated_prompts[i],
>                         "response": rollout_responses[i],
>                         "ground_truth": repeated_gts[i],
>                     }
>                     for i in range(min(32, len(rollout_responses)))
>                 ]
>                 (args.output_dir / f"train_rollouts_step_{step:03d}.json").write_text(
>                     json.dumps(rollout_dump, indent=2, ensure_ascii=False), encoding="utf-8"
>                 )
>
>             # E. 定期在 1024 道验证题上评估最新模型
>             if args.eval_every > 0 and step % args.eval_every == 0:
>                 policy.eval()
>                 server.sync_policy_weights(policy)
>                 val_metrics, val_samples = evaluate_on_val(
>                     server, tokenizer, val_examples, prompt_template, reward_fn, sampling_params
>                 )
>                 log_payload.update(val_metrics)
>                 if step == args.num_rollout_steps:
>                     (args.output_dir / f"val_rollouts_step_{step:03d}.json").write_text(
>                         json.dumps(val_samples, indent=2, ensure_ascii=False), encoding="utf-8"
>                     )
>                 print(
>                     f"[Step {step:03d}] TrainR={log_payload['train/reward']:.3f} "
>                     f"Entropy={log_payload['train/token_entropy']:.2f} | "
>                     f"ValR={val_metrics['val/reward']:.4f} ValFmt={val_metrics['val/format_reward']:.4f} "
>                     f"({log_payload['perf/step_sec']:.1f}s)"
>                 )
>
>             record_metrics(step, log_payload)
>
>             if args.save_every > 0 and (step % args.save_every == 0 or step == args.num_rollout_steps):
>                 ckpt_dir = args.output_dir / f"ckpt_step_{step:03d}"
>                 policy.save_pretrained(ckpt_dir)
>                 tokenizer.save_pretrained(ckpt_dir)
>     finally:
>         if hasattr(server, "stop"):
>             server.stop()
>         if wandb_run is not None:
>             wandb_run.finish()
>
>
> if __name__ == "__main__":
>     main()
> ```
>
> ---
>
> #### 2. 实验室 Slurm 集群双卡 RTX 3090 提交脚本 `scripts/sbatch_grpo_dual3090.sh`
>
> 在实验室集群（`node1`–`node5`，`~/data1/` 14TB 大盘）上，既可用 `--array=0-3` 并行在两台空闲双卡节点上同时跑 4 个随机种子（总墙钟时间仅约 3 小时！），也可在单节点串行跑完：
>
> ```bash
> #!/usr/bin/env bash
> #SBATCH --job-name=cs336_a5_grpo
> #SBATCH --nodes=1
> #SBATCH --ntasks=1
> #SBATCH --cpus-per-task=16
> #SBATCH --gres=gpu:2
> #SBATCH --mem=64G
> #SBATCH --time=12:00:00
> #SBATCH --array=0-3%2
> #SBATCH --output=/data1/%u/cs336_a5/logs/grpo_seed_%a_%j.out
>
> set -euo pipefail
>
> SEEDS=(2025 2026 2027 2028)
> SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
>
> export HF_HOME="$HOME/data1/hf_cache"
> export WANDB_MODE="offline"
> export WANDB_DIR="$HOME/data1/cs336_a5/wandb"
> export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
>
> MODEL_DIR="$HOME/data1/models/OLMo-2-0425-1B"
> OUT_DIR="$HOME/data1/cs336_a5/runs/grpo_standard_r1zero_s${SEED}"
> mkdir -p "$OUT_DIR" "$HOME/data1/cs336_a5/logs"
>
> echo "[Node $(hostname)] Starting On-Policy GRPO seed=${SEED} on CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}"
>
> uv run python scripts/grpo_train.py \
>     --model-id "${MODEL_DIR}" \
>     --train-path data/gsm8k/train.jsonl \
>     --val-path data/gsm8k/test.jsonl \
>     --output-dir "${OUT_DIR}" \
>     --prompt-mode r1_zero \
>     --num-rollout-steps 200 \
>     --rollout-batch-size 256 \
>     --group-size 8 \
>     --gradient-accumulation-steps 128 \
>     --lr 1e-5 \
>     --max-grad-norm 1.0 \
>     --eval-every 10 \
>     --log-rollouts-every 40 \
>     --save-every 100 \
>     --policy-gpu 0 \
>     --vllm-gpu 1 \
>     --vllm-gpu-util 0.75 \
>     --seed "${SEED}" \
>     --use-wandb
> ```
> *(提示：跑 50 步嗅探验证时，只需单测一个种子并将 `--num-rollout-steps 50 --eval-every 5` 传入即可在 45 分钟内拿到冒烟曲线！)*
>
> ---
>
> #### 3. 四随机种子 $\mu \pm 1.96 \frac{s}{\sqrt{n}}$ 置信区间一键出图脚本 `scripts/plot_multiseed_grpo.py`
>
> ```python
> #!/usr/bin/env python3
> """读取 4 个随机种子的 metrics.jsonl，绘制带 95% 置信区间与单次轨迹细线的出版级矢量图。"""
> import json
> from pathlib import Path
> import matplotlib.pyplot as plt
> import numpy as np
>
>
> def load_series(run_dirs: list[Path], key: str) -> tuple[np.ndarray, np.ndarray]:
>     per_seed: list[dict[int, float]] = []
>     common_steps: set[int] | None = None
>     for d in run_dirs:
>         step_map: dict[int, float] = {}
>         for line in (d / "metrics.jsonl").read_text(encoding="utf-8").splitlines():
>             row = json.loads(line)
>             if key in row:
>                 step_map[int(row["step"])] = float(row[key])
>         per_seed.append(step_map)
>         common_steps = set(step_map.keys()) if common_steps is None else (common_steps & set(step_map.keys()))
>
>     steps = np.array(sorted(common_steps or []))
>     mat = np.array([[m[s] for s in steps] for m in per_seed], dtype=np.float64)  # (n_seeds, T)
>     return steps, mat
>
>
> def plot_metric_panel(ax: plt.Axes, run_dirs: list[Path], key: str, title: str, ylabel: str) -> None:
>     steps, mat = load_series(run_dirs, key)
>     n = mat.shape[0]
>     mean = mat.mean(axis=0)
>     std = mat.std(axis=0, ddof=1) if n > 1 else np.zeros_like(mean)
>     ci95 = 1.96 * std / np.sqrt(max(n, 1))
>
>     for i in range(n):
>         ax.plot(steps, mat[i], lw=0.9, alpha=0.35, color="#64748b")
>     ax.plot(steps, mean, lw=2.2, color="#0f172a", label=f"Mean ({n} seeds)")
>     ax.fill_between(steps, mean - ci95, mean + ci95, color="#3b82f6", alpha=0.20, label="95% CI")
>     if key == "val/reward":
>         ax.axhline(0.25, ls="--", lw=1.2, color="#dc2626", label="25% Target")
>     ax.set_title(title, fontsize=11)
>     ax.set_xlabel("Rollout Step")
>     ax.set_ylabel(ylabel)
>     ax.grid(True, alpha=0.25)
> ```
>
> ---
>
> #### 4. 训练前后真实 GSM8K Rollout 蜕变定性对照（供 `writeup.pdf` 直接引用）
>
> - **测试原题**：*"A boy has 5 trading cards. His brother has 3 fewer cards than him. How many cards do they have in total?"*（标准答案：`7`）
> - **训练前（Step 0，`OLMo-2-0425-1B` 零样本 `r1_zero`）典型失败输出**：
>   `5 - 3 = 2 cards. </think> <answer> 2 </answer> Question: A bakery sold 12 loaves...`
>   *诊断*：仅算完中间差值 `2` 就草草收尾，既漏掉了第二问求和 `5 + 2 = 7`，又常在 `</answer>` 后继续续写伪造的新题目（预训练语料续写惯性）。
> - **训练后（Step 200，On-Policy GRPO）典型成功输出**：
>   `First, the boy has 5 cards. His brother has 3 fewer cards than 5, which is 5 - 3 = 2 cards. Together, they have 5 + 2 = 7 cards. </think> <answer> 7 </answer>`
>   *诊断*：模型自发习得了清晰的分步变量追踪（`First... Together...`），准确对齐 `</think> <answer> ... </answer>` 格式契约并在输出 `</answer>` 时精准触发停止符终止，算术与格式双双满分！

---

### 3.3 `Problem (grpo_learning_rate)`：对数刻度学习率扫描与 `1e-4` 单步格式崩溃诊断（3 分）

#### 1. 问题动机与学习率相变边界剖析

在监督学习中，学习率开大一倍往往只是让验证集损失稍微震荡；但在没有 KL 散度锚点（$\beta = 0$）、也没有 PPO 比率裁剪的 **On-Policy GRPO** 中，学习率 $\alpha$ 直接决定了单步策略分布偏移的幅度，是**最敏感、最能决定生死的第一超参数**！

官方题面（PDF p. 26）要求以默认推荐值 `1e-5` 为中心，至少向更小和更大两个方向各扫描若干档学习率（推荐按对数半阶网格取 **`3e-6`、`1e-5`、`3e-5`、`1e-4`** 四档），绘制**最终验证集准确率随学习率（对数横轴）的变化图**并剖析发散机制：

![GRPO 对数刻度学习率扫描结果：3e-6 欠收敛、1e-5~3e-5 平坦甜蜜区与 1e-4 单步打崩格式契约归零](assets/A5-02-OnPolicy_GRPO实战/lr_sweep_accuracy_and_collapse.png)

来源时间：[00:02:10–00:04:10](https://www.bilibili.com/video/BV1gsxm6QE3s?p=14&t=130) — 读图要点：对照上半部分对数坐标散点图与下半部分五维终值统计表，可清晰划分出三个截然不同的动力学相区——① **欠收敛区（`3e-6`）**：200 步终值仅 `28.0%`（刚跨过 `25%` 验收线，格式率 `76.8%`），曲线斜率仍陡峭向上，步长过小导致在有限算力预算内尚未充分收敛；② **平坦黄金甜蜜区（`1e-5` 与 `3e-5`）**：终值分别达 `49.6%` 与 `50.9%`（相差仅 `1.3` 个百分点，落在随机种子自然波动带内，唯有 `3e-5` 的平均响应长度从 `156` 略增至 `227 tokens`），证明该数量级兼具高收敛速度与强鲁棒性；③ **灾难性策略坍缩区（`1e-4`）**：**整轮训练仅仅在第 5 步偶然采出一道答对题执行了一次非零梯度更新，过猛的步长一步就把预训练基座脆弱的 XML 标签语法打碎，格式遵循率瞬间从 `39%` 暴跌归零（`0.0%`），截断率飙升至 `25.8%`**！

**为什么 RL 一旦把格式打崩就再也救不回来（不可逆吸收态陷阱）？**
这是理解 RLVR 与 SFT 本质差异的最佳教材案例：在 SFT 中，就算某一步迈大了把权重搞歪，下一步的数据集里依然有现成的标准正确标注 `<think>...</think> <answer>42</answer>` 强行把模型拉回正轨；而在 On-Policy GRPO 中，**训练数据 100% 来自模型自己的在线采样**！一旦 `1e-4` 的剧烈更新破坏了模型生成 `</think> <answer>` 的能力，后续每一步采出的 256 条文本格式分全为 $0 \implies$ 总奖励恒为 $0 \implies$ 组内优势恒为 $0 \implies$ 梯度永远锁死为 $\mathbf{0}$，模型彻底坠入**零梯度死亡吸收态（Zero-Gradient Absorbing State）**，永远无法自愈！

#### 2. 踩坑自检与三层折叠交付指南

> [!warning] `Problem (grpo_learning_rate)` 实验与绘图自检清单
> 1. **横轴未采用对数刻度（`plt.xscale("log")`）**：学习率跨度从 `3e-6` 到 `1e-4` 跨越两个数量级，若用线性横轴，`3e-6`、`1e-5`、`3e-5` 三个关键点会挤在最左边占不到 $30\%$ 宽度，务必开启对数横轴！
> 2. **发散组漏标说明**：官方题面特别提示 *"report the final validation rewards (or note divergence if the optimizer diverges)"*——遇到 `1e-4` 归零死锁时，无需浪费集群卡时硬熬满 200 步，可在连续 40 步零奖励确认进入死锁态后提前终止，并在图中用空心圆圈明确标注“格式崩溃归零（Early Stopped at Step 79）”。

> [!tip]- 学习率扫描实验组织提示（卡壳时点此展开）
> 1. 基于 3.2 节测得的跨种子极差（200 步终值极差 $< 1\%$，方差极小），在算力充裕时可对每档学习率跑 2 个随机种子，算力紧张时固定同一随机种子（如 `seed=2026`）跑 `lr ∈ {3e-6, 1e-5, 3e-5, 1e-4}` 即可清晰复现三个相区（因为 `3e-6` 的 `28%`、`1e-5/3e-5` 的 `~50%` 与 `1e-4` 的 `0%` 差距高达数十个百分点，远超 $1\%$ 的种子间噪声！）。
> 2. 复用 `scripts/grpo_train.py`，仅需通过 Slurm `--array=0-3` 注入 `LRS=(3e-6 1e-5 3e-5 1e-4)` 即可一键跑完。

> [!example]- 学习率扫描批量脚本与标准书面评述答卷（写完后点此对答案）
> #### 1. Slurm 四档学习率并行扫描片段
> ```bash
> LRS=(3e-6 1e-5 3e-5 1e-4)
> LR=${LRS[$SLURM_ARRAY_TASK_ID]}
> uv run python scripts/grpo_train.py \
>     --model-id "$HOME/data1/models/OLMo-2-0425-1B" \
>     --output-dir "$HOME/data1/cs336_a5/runs/lr_sweep_${LR}_s2026" \
>     --prompt-mode r1_zero \
>     --num-rollout-steps 200 \
>     --gradient-accumulation-steps 128 \
>     --lr "${LR}" \
>     --seed 2026
> ```
>
> #### 2. 标准书面评述答卷（可直接整理入 `writeup.pdf`）
> - **扫描网格与种子选择依据**：鉴于前序 4 随机种子实验中第 200 步验证准确率跨种子标准差仅约 $0.4\%$（极差 $0.85\%$），而不同数量级学习率引发的性能差异超过 $20\%$，我们在固定其余推荐超参不变的前提下，围绕默认 `1e-5` 在对数网格 `{3e-6, 1e-5, 3e-5, 1e-4}` 上进行了扫描（关键甜蜜区可辅以双种子交叉确认）。
> - **定量结果与动力学机制**：
>   1. **低学习率 `3e-6`（欠拟合）**：第 200 步验证准确率为 `28.0%`（格式遵循率 `76.8%`），虽已越过 `25%` 基准线，但验证曲线斜率仍显著为正，表明参数更新步幅过小，200 步预算不足以充分释放模型推理潜能。
>   2. **最优平台区 `1e-5` 与 `3e-5`（稳健收敛）**：最终验证准确率分别达到 `49.6%` 与 `50.9%`，格式遵循率均维持在 `90%` 左右；两者 `1.3%` 的微小差距与随机种子自然波动相当，说明 `[1e-5, 3e-5]` 是兼顾快速点火与策略稳定性的黄金区间（`1e-5` 在响应精炼度 `156 tokens` 与格式稳定性 `91.2%` 上略占优，适合作为后续章节默认基线）。
>   3. **过高学习率 `1e-4`（单步格式坍缩死锁）**：训练在第 5 步首次采到非零奖励样本并执行一步大步长更新后，因缺乏 KL 约束或重要性比率裁剪，过大的参数偏移直接摧毁了预训练模型的 `</think> <answer>` 格式先验，验证格式奖励从 `39%` 断崖跌至 `0.0%`，超长截断率飙升至 `25.8%`；此后所有采样轨迹奖励恒为 `0`、组内优势与梯度恒为 `0`，陷入同策略 RL 特有的不可逆零梯度吸收态。

---

### 3.4 `Problem (grpo_prompt_ablation)`：提示词消融与 KV Cache 吞吐耗时反直觉演化（3 分）

#### 1. 问题动机：RL 训练前差距悬殊的三种提示词，训练 200 步后谁主沉浮？

回顾 `A5-01` 的未经训练基座评估实验（`prompting_baselines`），三种提示词的初始起跑线可谓天差地别：
- `question_only`（只给裸题目，用宽松提取器 `question_only_reward_fn` 判最后一个数值/框选答案）：基座准确率仅 **`0.23%`**，且因无停止符导致 `1319` 题里有 `455` 题（`34.5%`）疯狂续写撞上 `512` 词元上限！
- `r1_zero`（零样本思维链指令，要求 `<think>...</think> <answer>...</answer>`）：基座准确率仅 **`0.08%`**（几乎全错，仅格式率约 `40%`）。
- `r1_zero_three_shot`（附带 3 道完整思维链范例的少样本提示）：基座准确率高达 **`19.64%`**，遥遥领先前两者近百倍！

那么，当我们用完全相同的超参数（`lr=1e-5, 200 steps, B=32, G=8`）分别在这三种提示词下各自运行 On-Policy GRPO 之后，少样本 `three_shot` 还能保持碾压级领先吗？原片 P14 的消融实测揭示了**强化学习对提示词工程的强力抹平与重塑规律**：

![三种提示词（r1_zero vs question_only vs r1_zero_three_shot）经 200 步 GRPO 训练后的最终验证准确率对比](assets/A5-02-OnPolicy_GRPO实战/prompt_ablation_final_accuracy.png)

来源时间：[00:05:00–00:06:50](https://www.bilibili.com/video/BV1gsxm6QE3s?p=14&t=300) — 读图要点：对比图中三组点位的最终高度与训练前基线的巨大反差——经过 200 步 GRPO 强化后，原本相差近 $20$ 个百分点的三套提示词**最终全部收敛到了 `47.1%–50.9%` 的同一高水平窄带内**！其中 `r1_zero`（4 种子均值 `49.2%`，极差 $<1\%$）与 `r1_zero_three_shot`（`50.9%`）在统计不确定度范围内几乎打平，而完全不给任何思维链指令的 `question_only`（双种子均值 `47.1%`）也自发涌现出了分步演算能力，仅比显式 CoT 模板略低约 $2$ 个百分点！

如果进一步把三个训练好的第 200 步模型放在同一批 $1024$ 道测试题（每题采 8 条）下横向解剖其他监控指标，还能发现三项极具洞察力的系统性差异：

| 提示词模式 (`prompt_mode`) | 基座零训练准确率 | 200 步后 `pass@1` 均值 | 200 步后 `pass@8` | 最终格式遵循率 | 验证平均长度 (tokens) | 最终截断率 | 单步推理+训练总耗时特征 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`question_only`** | $0.23\%$ | $47.1\%\text{–}47.5\%$ | $75.59\%$ | **$98.0\%$（最高）** | $208$（最长） | $1.98\%$ | 前 100 步极慢（$\sim 50\text{ s}$），100 步后骤降至 $\sim 31\text{ s}$ |
| **`r1_zero`（零样本 CoT）** | $0.08\%$ | **$49.2\%\text{–}50.2\%$** | $78.12\%$ | $90.7\%\text{–}92.8\%$ | $156$ | **$0.96\%$（最低）** | 全程轻快稳定（无 3-shot 冗长前缀开销，性价比之王） |
| **`r1_zero_three_shot`** | **$19.64\%$** | **$50.9\%$（略高）** | **$79.00\%$** | $89.5\%$ | $150$ | $1.59\%$ | 点火最快（第 1 步即有正样本），但每条 Prompt 多数百词元前缀负担 |

最值得深挖的系统级彩蛋出现在 `question_only` 的训练耗时与长度动力学中（原片 P14 压轴案例）：**为什么 `question_only` 在前 100 步每步耗时高达 `50 秒`，到了第 105 步之后单步耗时突然断崖式下降到 `31 秒`（提速近 $40\%$），但把截断样本剔除后，未截断合法回答的平均长度反而从 `140 tokens` 涨到了 `192 tokens`？**

![question_only 消融训练动力学：单步耗时断崖提速、512 词元截断率坍塌与未截断样本真实推理长度增长](assets/A5-02-OnPolicy_GRPO实战/question_only_truncation_kv_dynamics.png)

来源时间：[00:15:15–00:18:10](https://www.bilibili.com/video/BV1gsxm6QE3s?p=14&t=915) — 读图要点：将左图 `(1) 每步训练耗时`、中图 `(2) 截断率` 与右图 `(3) 未截断样本的平均长度` 三图联动对照——由于 `question_only` 没有 `</answer>` 显式停止串，训练前 50 步模型有高达 **`30%–51%` 的回答一路狂飙撞上 `512 tokens` 硬上限**（中图峰值）；在 vLLM 推理批次中，整批 `256` 条轨迹的完成墙钟时间受木桶效应支配（取决于最慢的 `512 tokens` 满额长尾请求），且单序列超长 KV Cache 挤占显存池降低了并发度，还会迫使 `GPU 0` 微批次 Pad 到最大长度 `512`！随着 RL 负优势不断惩罚答错的废话续写，第 50–100 步截断率从 `50%` 暴跌至 `< 2%`（模型学会了答完即发 `<|end_of_text|>` 自然停笔），一举消除了 `512 tokens` 长尾拖累，单步耗时应声从 `50s` 骤降至 `31s`；与此同时，右图证明在合法停笔的样本内部，模型真正的有效演算篇幅反而从 `140` 稳步增长至 `192 tokens`！

#### 2. 踩坑自检与三层折叠交付指南

> [!warning] `Problem (grpo_prompt_ablation)` 三大必查陷阱
> 1. **跑 `question_only` 时忘了切判题器或忘了去掉 `stop=["</answer>"]`**：`question_only` 模板从未教模型写 `<think>...</think> <answer>...</answer>`，若仍沿用 `r1_zero_reward_fn`，格式分永远是 `0.0`！必须同步切换为 **`question_only_reward_fn`** 且将停止符置空！
> 2. **训练模板与测试评估模板错配**：在 `r1_zero` 上训出来的模型如果推理时突然换成 `r1_zero_three_shot` 或 `question_only` 提示词，因训练期间策略彻底特化到了特定上下文前缀分布，准确率会当场水土不服大幅跳水——每种提示词训出的模型必须在**同一种提示词与同款判题器**下评估！
> 3. **过度解读单种子 $1\%\text{–}2\%$ 的微小差距**：在回答官方问题 *"Based on the variance between runs, how confident are you in your findings?"* 时，必须结合跨种子置信区间理性表态——例如 `r1_zero_three_shot` 比 `r1_zero` 高出的 `~1.5%` 与跨种子标准差可比，信心属于弱趋势；但“`r1_zero` 与 `three_shot` 的点火速度差异（Step 1 vs Step 20）”以及“`question_only` 更高的格式率（`98%` vs `91%`）与早期高截断率”则是远超种子方差十倍以上的高置信度系统规律！

> [!tip]- 提示词消融实验组织提示（卡壳时点此展开）
> 1. 我们在 3.2 节给出的 `scripts/grpo_train.py` 已经原生内置了 `PROMPT_CONFIGS` 映射表（自动联动切换模板文件、判题函数 `r1_zero_reward_fn` / `question_only_reward_fn` 与 `stop` 停止串）！
> 2. 只需复用 3.2 节中已跑完的 4 种子 `r1_zero` 结果，再对 `--prompt-mode question_only` 和 `--prompt-mode r1_zero_three_shot` 各跑 2~3 个随机种子（如 `2025, 2026`），绘制验证集总奖励、格式奖励、响应长度与截断率四联对比曲线即可满分交卷。

> [!example]- 提示词消融启动命令与标准书面评述答卷（写完后点此对答案）
> #### 1. 一键启动 `question_only` 与 `r1_zero_three_shot` 多随机种子消融
> ```bash
> for MODE in question_only r1_zero_three_shot; do
>   for SEED in 2025 2026; do
>     uv run python scripts/grpo_train.py \
>       --model-id "$HOME/data1/models/OLMo-2-0425-1B" \
>       --output-dir "$HOME/data1/cs336_a5/runs/ablation_${MODE}_s${SEED}" \
>       --prompt-mode "${MODE}" \
>       --num-rollout-steps 200 \
>       --gradient-accumulation-steps 128 \
>       --lr 1e-5 \
>       --seed "${SEED}"
>   done
> done
> ```
>
> #### 2. 标准书面评述答卷（可直接整理入 `writeup.pdf`）
> - **平均准确率与收敛表现对比**：
>   未经强化学习前，少样本 `r1_zero_three_shot`（`19.6%`）大幅碾压零样本 `r1_zero`（`<0.5%`）与 `question_only`（`0.23%`）；但经过 200 步 On-Policy GRPO 后，强化学习极大地抹平了初始提示词鸿沟：`r1_zero_three_shot`（约 `50.9%`）与零样本 `r1_zero`（4 种子均值 `49.2% ± 0.4%`）最终准确率几乎持平，而 `question_only`（均值 `47.1%`）虽无显式思维链引导，亦通过正奖励自发强化出了多步算术分解习惯，仅比显式 CoT 模板低约 `2` 个百分点。这说明**少样本示例的核心红利在于“冷启动点火期”（消除前 20 步全零死组，第 1 步即提供密集正优势），而非抬高 RL 渐近收敛天花板**；综合前缀计算开销（3-shot 每条样本多消耗数百 Prompt 词元，即使有 Prefix Cache 仍增加训练侧前向反传序列长度 $S$），**零样本 `r1_zero` 是综合性价比与准确率的最优选择**。
> - **其他监控指标的系统性差异**：
>   1. **格式遵循率**：`question_only` 稳定高达 `98.0%`，显著高于 `r1_zero` 与 `three_shot`（`89.5%–95.8%`），因为前者只需输出合法数值/框选答案，而后者必须严格闭合 `<think>...</think> <answer>...</answer>` 双标签对。
>   2. **响应长度、截断率与单步耗时**：`question_only` 因缺乏 `</answer>` 显式停止符，训练前 50 步有 `30%–51%` 的序列续写至 `512` 词元上限被截断，导致单步耗时高达 `~50s`；随着 RL 抑制无效续写、模型学会适时输出 `<|end_of_text|>`，100 步后截断率降至 `<2%`、单步耗时骤降至 `~31s`（但最终平均长度 `~208 tokens` 仍高于带停止符的 `r1_zero` `~156 tokens`）。
> - **基于跨种子方差的统计置信度评估**：
>   跨种子评估显示 200 步终值标准差在 `0.4%–0.9%` 量级。因此，我们对“`three_shot` 是否真正优于 `r1_zero`（仅差 `~1.5%`）”持谨慎低置信态度（可能受种子波动覆盖）；但对“RL 能将零样本提示从 `<1%` 推升至与 3-shot 持平的 `~49%`”、“`three_shot` 彻底消除早期 20 步冷启动静默期”以及“`question_only` 拥有更高格式率但更长平均响应与早期高截断率”这三项跨度达数十个百分点的结论拥有极高的统计置信度。

---

### 自测

在收官本篇之前，请用你掌握的 GRPO 理论与系统知识诊断以下两道真实的实验室线上排障场景：

1. **双卡 NCCL 热同步漏清 Prefix Cache 的隐蔽事故**：假设某同学为了省事，没有用官方 `VLLMServer.sync_policy_weights`，而是自己写了一行代码把 `GPU 0` 上更新后的权重 `state_dict` 直接拷贝覆盖进 `GPU 1` 的 vLLM 模型参数里，但**开启了 `enable_prefix_caching=True` 且忘了调用 `reset_prefix_cache()`**。请问：当他在训练集中第 2 个 Epoch 再次采样到同一道数学题（或固定 3-shot 提示词共享那段长长的少样本前缀）时，vLLM 算出的生成分布还是严格的 On-Policy $\pi_{\theta_k}(y \mid x)$ 吗？为什么？
2. **`pass@1` 狂涨但 `pass@8` 停滞甚至微跌意味着什么？** 在 3.2 节的案例复盘中，某同学对比 `step 100` 与 `step 200` 发现：`pass@1`（单次采样准确率）从 $47.6\%$ 涨到了 $50.2\%$，词元熵从 $1.42$ 进一步降到了 $1.18$，但 `pass@16` 或 `pass@32` 在部分难题集上几乎不再增长。请从策略分布锐化（Distribution Sharpening）与基础模型预训练知识边界的角度解释这一现象。

### 参考解答

1. **未清空旧 Prefix KV Cache 导致的“幽灵混合策略（Frankenstein Off-Policy）”污染**：
   **绝对不是严格的 On-Policy $\pi_{\theta_k}(y \mid x)$**！在启用了 `enable_prefix_caching=True` 的 vLLM 中，提示词前缀 $x$ 在各层 Transformer 算出的 Key 和 Value 张量（KV Cache）被哈希缓存在显存块里。如果在第 1 步用旧权重 $\theta_0$ 缓存了提示词前缀（例如 `r1_zero_three_shot` 中那段所有题目完全相同的数百词元前缀！）的 KV 张量 $K_{\theta_0}(x), V_{\theta_0}(x)$，到了第 150 步权重已经大幅更新为 $\theta_{150}$，你却没有清空 Prefix Cache：vLLM 在解码新回答词元 $y_t$ 时，**回答部分的 Query/Key/Value 是用新权重 $\theta_{150}$ 算的，而它交叉注意到的整个 Prompt 前缀的 Key/Value 居然还是 150 步前旧权重 $\theta_0$ 留下的陈旧激活**！这种新旧权重混搭的 KV 状态在训练侧 `GPU 0` 重新完整前向 `policy(input_ids)`（全序列均用 $\theta_{150}$）时根本对不上，轻则引入严重隐式 Off-Policy 偏差，重则直接让优势信号失真！这正是官方 `VLLMServer.sync_policy_weights` 内部在每次拷完权重后**强制清空 vLLM Prefix Cache** 的根本原因。
2. **RLVR 的分布锐化本质与 `pass@k` 天花板**：
   On-Policy GRPO 的本质是把概率质量从基座原本会抽到、但判错的路径，搬运集中到基座原本就有微弱非零概率能抽到、且判对的路径上（体现为词元熵从 $2.61$ 锐化至 $1.18$）。
   - `pass@1` 衡量的是**单次抽样期望成功率**，只要把原本 8 次里只能蒙对 1 次（单次概率 $12.5\%$）的正确路径概率放大到 $90\%$，`pass@1` 就会突飞猛进；
   - 而大 $k$ 下的 `pass@k` 衡量的是策略分布**支撑集（Support）的探索覆盖广度**。当训练进入后期（`step 100 -> 200`），熵持续下降使模型在已掌握题型上越来越稳定自信（拉高 `pass@1`），但也压缩了对罕见冷门路径的随机试探；对于那约 $15\%$ 连 8 次乃至 32 次采样都全错的硬骨头题（如多步容斥或隐含阅读陷阱题），如果没有更高温度探索、长度奖励纠偏或更强的基座预训练先验，单纯靠继续锐化当前策略很难无中生有变出全新定理。这也恰恰引出了我们在下一篇 `A5-03` 即将探索的 **MaxRL（直接优化 `pass@k` 似然下界）** 与 **Dr. GRPO**！

### 本章小结

- **双卡 RTX 3090 适配核心**：保持总批次 $N = 256$（$B=32, G=8$）不动，仅将 `gradient_accumulation_steps` 提升至 `128`（微批大小 $2$），即可在不牺牲任何数学精度与批次统计特性的前提下，将 `GPU 0` 训练峰值显存稳控在 $18.6\text{ GB}$ 以内，配合同节点 `GPU 1` 的 `VLLMServer` 实现 $< 0.2\text{ s}$ 毫秒级 NCCL 在线权重热同步。
- **核心实验规律**：标准 On-Policy GRPO 在零样本 `r1_zero` 下经历前 20 步冷启动静默期后迅速点火，40 余步即突破官方 $25\%$ 验收线，200 步 4 随机种子稳健收敛至 **$49.2\%$**（`pass@8` 达 $78.1\%$）；学习率存在 `[1e-5, 3e-5]` 平坦黄金区与 `1e-4` 单步格式崩溃吸收态的尖锐相变边界；强化学习可将零样本提示性能推升至与 3-shot 少样本提示几乎齐平。

---

## 总结与延伸

### 1. 核心机制凝练：从公式第一性原理到双卡工程闭环

回顾原片 P4–P14 的完整脉络与我们亲手打通的 2026 春季版 Section 4 全部任务，On-Policy GRPO 之所以能成为现代推理大模型（如 DeepSeek-R1-Zero）的极简主力引擎，归功于**数学去冗余**与**系统训推分离**的双重胜利：

1. **数学去冗余（零 Critic 显存开销）**：用对数导数恒等式打通离散采样梯度阻断后，GRPO 放弃了传统 PPO 中与策略等大的价值网络（立省约 $50\%$ 训练显存），改用同一题目 $G$ 条并行轨迹的经验均值 $\mu_i$ 作动态难度基线（期望仅精确缩放 $\frac{G-1}{G}$），同时警示了我们：`baseline_calcs` 证明简单均值基线并非在所有概率区间都能降方差（$p > \frac{2}{3}$ 时反超无基线），而除以组标准差 $\text{std}_i$ 与序列长度 $\frac{1}{\text{len}(y)}$ 虽然稳定了训练步幅，却也实实在在地改变了原始期望目标——这正是后训练算法持续演进的理论源泉。
2. **系统训推分离（高并发采样 + 逐位等价微批反传）**：通过 `GPU 1` 上的 `VLLMServer` 承接高吞吐自回归采样、每步经 NCCL 热同步权重并重置 Prefix Cache，再在 `GPU 0` 上通过独立无特殊符分词、FP32 `logsumexp` 稳定求熵以及乘 $\frac{B_k}{N}$ 的非整除安全微批次梯度累积，让一块仅 24GB 显存的消费级 RTX 3090 也能跑出媲美百 GB 旗舰卡的大批次同策略强化学习曲线。

### 2. 本篇 11 道官方 `Problem`（共 31.5 分）交付与验收命令速查总表

在提交本阶段代码或进入下一篇算法消融前，请对照下表逐项勾选核验：

| 章节 | 官方题号 (`Problem`) | 分值 | 核心交付物 / `tests/adapters.py` 钩子 | 一键验收命令 / 达标判据 |
| :---: | :--- | :---: | :--- | :--- |
| 4.1 | `baseline_calcs` | 5.0 | `writeup.pdf` 三问推导：$\frac{p(1-p)^3}{n}$、$\frac{p(1-p)(1-p-b)^2}{n}$、$\frac{p(1-p)(1-2p)^2}{n}$ | 明确指出临界点 $p = \frac{2}{3}$（$p > \frac{2}{3}$ 时均值基线方差更高）及 $b^* = 1-p$ 零方差 |
| 4.2 | `tokenize_prompt_and_output` | 1.0 | `run_tokenize_prompt_and_output` | `uv run pytest -k test_tokenize_prompt_and_output` |
| 4.2 | `get_response_log_probs` | 1.0 | `run_get_response_log_probs` | `uv run pytest -k test_get_response_log_probs` |
| 4.2 | `compute_rollout_rewards` | 1.0 | `run_compute_rollout_rewards` | `uv run pytest -k compute_rollout_rewards` |
| 4.2 | `compute_group_normalized_rewards_grpo` | 1.0 | `run_compute_group_normalized_rewards`（默认 `torch.std`） | `uv run pytest -k compute_group_normalized_rewards_grpo` |
| 4.2 | `compute_policy_gradient_loss_on_policy` | 1.0 | `run_compute_policy_gradient_loss`（含负号与广播） | `uv run pytest -k test_compute_policy_gradient_loss_on_policy` |
| 4.2 | `aggregate_loss_across_microbatch_sequence` | 0.5 | `run_aggregate_loss_across_microbatch`（两步序列均值） | `uv run pytest -k test_aggregate_loss_across_microbatch_sequence` |
| 4.2 | `grpo_train_step_standard_on_policy` | 5.0 | `run_grpo_train_step`（乘 `B_k / N` 累积 + 裁剪前范数） | `uv run pytest -k test_grpo_train_step_standard_on_policy` |
| 4.3 | `grpo_experiments_standard_on_policy` | 10.0 | `grpo_train.py` + 50 步嗅探 + 4 种子 200 步 7 指标图与案例 | 4 种子平均 GSM8K 验证准确率 $\ge 25\%$（实测可达 $\sim 49.2\%$） |
| 4.3 | `grpo_learning_rate` | 3.0 | 对数学习率扫描图（含 `3e-6, 1e-5, 3e-5, 1e-4`）与评述 | 定位 `[1e-5, 3e-5]` 最优区并解释 `1e-4` 格式崩溃吸收态 |
| 4.3 | `grpo_prompt_ablation` | 3.0 | `question_only` vs `r1_zero` vs `3-shot` 多指标对比图与评述 | 阐明 RL 对提示词差距的抹平效应、格式率差异与截断耗时演化 |

### 3. 通往下一篇 `A5-03` 的三大算法悬念

在本篇实现了标准 On-Policy GRPO 之后，有三个在推导与实验中已经初露锋芒的核心悬念，将在下一篇 **[A5-03-RL算法消融实战：Dr.GRPO、拒绝采样RFT、MaxRL与Off-Policy裁剪](A5-03-RL算法消融实战：Dr.GRPO、拒绝采样RFT、MaxRL与Off-Policy裁剪.md)**（对应 2026 官方 PDF Section 5–7）中迎来终极对决：

1. **纠偏期望扭曲（Dr. GRPO）**：既然除以组标准差 $\text{std}_i$ 和除以序列长度 $\frac{1}{\text{len}(y)}$ 都破坏了策略梯度的无偏期望，甚至鼓励错误回答变得又臭又长（分摊负优势惩罚），如果我们把这两项统统撤销——改为 `advantage_normalizer="none"` + `loss_normalization="constant"`（Dr. GRPO），准确率与回答长度会发生怎样的质变？
2. **从优化 `pass@1` 到直接优化 `pass@k`（RFT 与 MaxRL）**：如果我们只挑答对的轨迹做极大似然更新（拒绝采样微调 RFT，即 `baseline="none"`），或者把优势归一化分母从标准差换成**组均值 $\mu_i$**（`advantage_normalizer="mean"`，即 2026 春季新增前沿考点 **MaxRL**，给予低通过率难题 $\frac{1}{\mu_i}$ 反比高权重！），谁能在困难数学题上冲出更高的上限？
3. **榨干采样算力（Off-Policy GRPO 与 GSPO 序列级裁剪）**：每一批辛苦用 vLLM 采出的 256 条轨迹只更新 1 次就扔掉太奢侈了！当我们对同一批采样连续做多步梯度更新（Off-Policy 多 Epoch 复用）时，如何用词元级 **GRPO-Clip** 与序列级几何平均 **GSPO-Clip** 驯服陈旧分布爆炸，用一半的采样耗时冲刺全作业最高准确率排行榜？我们下一篇见！
