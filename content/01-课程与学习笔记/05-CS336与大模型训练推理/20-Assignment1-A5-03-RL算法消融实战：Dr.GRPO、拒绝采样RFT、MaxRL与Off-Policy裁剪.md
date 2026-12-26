# A5-03：RL 算法消融与 Off-Policy 强化学习实战（Dr. GRPO / RFT / MaxRL / Token 级与 GSPO 序列级裁剪）

- **笔记标识**：`A5-03`（Assignment 5: Alignment & Reasoning RL · 第三篇暨全系列 13 篇压轴收官篇）
- **对应官方题面**：Stanford CS336（Spring 2026）`cs336_spring2026_assignment5_alignment.pdf`（Version 26.0.0）`Section 5 (RL algorithm variants)`、`Section 6 (Off-policy RL)` & `Section 7 (Try your own policy gradient estimator)`（第 26–39 页），附后训练对齐与安全选做补充（`Instruction Tuning, DPO & Safety Supplement`）
- **关联单元测试**：`tests/test_grpo.py`（通过 `tests/adapters.py` 中的 `run_compute_group_normalized_rewards`、`run_aggregate_loss_across_microbatch`、`run_compute_policy_gradient_loss` 与 `run_grpo_train_step` 接线）及多随机种子消融实验脚本
- **精讲视频来源**：
  - 算法消融精讲（一）：[P15 Dr. GRPO 去偏原理：长度归一化偏置与标准差归一化偏置剖析](https://www.bilibili.com/video/BV1gsxm6QE3s?p=15)（BV 号：`BV1gsxm6QE3s` P15，时长 07 分 12 秒）
  - 算法消融精讲（二）：[P16 拒绝采样微调 RFT（Expert Iteration）与策略梯度期望方差对比](https://www.bilibili.com/video/BV1gsxm6QE3s?p=16)（BV 号：`BV1gsxm6QE3s` P16，时长 06 分 57 秒）
  - 算法消融精讲（三）：[P17 2026 前沿 MaxRL 最大似然强化学习与题目难度隐式重加权推导](https://www.bilibili.com/video/BV1gsxm6QE3s?p=17)（BV 号：`BV1gsxm6QE3s` P17，时长 09 分 05 秒）
  - 算法消融精讲（四）：[P18 零优势序列剪枝加速与 GRPO / Dr. GRPO / RFT / MaxRL 四算法对比实验](https://www.bilibili.com/video/BV1gsxm6QE3s?p=18)（BV 号：`BV1gsxm6QE3s` P18，时长 15 分 46 秒）
  - 对数值稳定与离策略基础：[对数概率数值稳定计算与 RL 策略梯度核心原语实操](https://www.bilibili.com/video/BV1KuwRzXEDB?p=1)（BV 号：`BV1KuwRzXEDB` P1，时长 18 分 55 秒）
  - 专家迭代与后训练对齐导览：[SFT 监督微调、Expert Iteration 伪代码防坑与后训练对齐导览](https://www.bilibili.com/video/BV1HrXnB8Evd?p=1)（BV 号：`BV1HrXnB8Evd` P1，时长 30 分 00 秒）
- **字幕与证据来源**：B 站六源视频时间轴对齐字幕、1080P 原片高清板书与实验曲线逐帧核验、2026 春季版官方 PDF（Version 26.0.0）权威数学契约与手推数值核验
- **生成日期**：2026-12-26
- **配图资源目录**：`assets/A5-03-RL变体与OffPolicy实战`
- **前后篇导航**：返回总目录 [00-CS336五大作业实战总目录与实验室集群运行指南](../00-CS336五大作业实战总目录与实验室集群运行指南.md) | 配套理论讲义 [Lec13-推理强化学习(RLVR)与GRPO算法深度解析](../../课程/Lec13-推理强化学习%28RLVR%29与GRPO算法深度解析.md) & [Lec12-中期训练与后训练对齐(SFT_DPO_RLHF)](../../课程/Lec12-中期训练与后训练对齐%28SFT_DPO_RLHF%29.md) | 上一篇 [A5-02-On-Policy_GRPO全组件实现与双卡权重同步训练实战](A5-02-On-Policy_GRPO全组件实现与双卡权重同步训练实战.md)

![原视频封面](assets/A5-03-RL变体与OffPolicy实战/cover.jpg)

---

## 导读：从“跑通标准 GRPO”到“解构优化偏置、榨干 32× 离策略吞吐与自主设计估计器”

在上一篇实战讲义（`A5-02`）中，我们在双 GPU 架构（`GPU 0` 承载 PyTorch 策略训练、`GPU 1` 承载 `VLLMServer` 高速推理与 NCCL 权重同步）上跑通了标准 **On-Policy GRPO** 闭环，让 `OLMo-2-0425-1B` 在零样本 `r1_zero` 提示词下学会了先在 `<think>...</think>` 中展开算术推理、再在 `<answer>...</answer>` 中给出答案，将 GSM8K 验证集准确率推升至 `25%–50%` 区间。

但如果你仔细审视 `A5-02` 推导出的标准 GRPO 梯度公式，以及每一步训练的真实 GPU 利用率账单，两个尖锐的理论与系统瓶颈便浮出水面：

1. **标准 GRPO 优化的到底是不是期望奖励 $J_\theta$？（算法无偏性与难度分配之争）**
   标准 GRPO 在 REINFORCE 基础上引入了两项看似顺理成章的归一化：先在每条轨迹内部除以生成长度 $\operatorname{len}(y^{(i,j)})$，再在每个问题组内除以样本标准差 $\operatorname{std}_i$。然而 2025–2026 年的一系列前沿工作尖锐指出：除以 $\operatorname{len}(y)$ 会在错误样本上诱发**“越错越啰嗦”的长度黑客效应**（**Dr. GRPO**, Liu et al., Mar 2025）；不减基线只训正确样本的**拒绝采样微调（RFT / Expert Iteration）**在极低通过率初期能省去大量无效反传，却在训练中后期深陷高方差与简单题过拟合；而 2026 年 2 月最新提出的 **MaxRL**（Tajwar et al., Feb 2026）将组标准差替换为组均值 $\mu_i$，竟在渐近意义下把强化学习严格转化为**题目通过率的最大似然估计（$\nabla_\theta \mathbb{E}_x[\log \eta(x)]$）**，把梯度火力精准集中到尚未攻克的低通过率难题上！
2. **为什么采样一次只更一步太奢侈？（32× Off-Policy 离策略复用与连乘爆炸困局）**
   在纯 On-Policy 模式下，`vLLM` 费尽算力采样出 `256` 条思维链轨迹后，策略网络仅用它们走完 **1 步** `optimizer.step()` 就将其彻底丢弃。如果我们把 `256` 条轨迹切分为 `32` 个大小为 `8` 的小批次连续更新 **32 步**（`32× Off-Policy`），单位采样预算下的参数更新频率将暴增 32 倍！然而从第 2 步起，采样轨迹相对当前策略 $\pi_\theta$ 就变成了“陈旧样本（Stale Rollouts）”：不加修正会产生严重梯度偏差，而教科书式的序列级重要性权重 $\prod_{t=1}^L \frac{\pi_\theta(y_t)}{\pi_0(y_t)}$ 又会随序列长度 $L$ 发生指数级方差爆炸。如何在 **PPO/GRPO Token 级裁剪（$\varepsilon = 0.2$）**、**MiniMax CISPO 梯度权重截断** 与 **2025 最新 GSPO 序列级几何平均裁剪（Zheng et al., Jul 2025, $\varepsilon = 3 \times 10^{-4}$）** 之间驾驭偏差-方差权衡，正是现代工业级推理大模型（DeepSeek-R1、Qwen3、MiniMax-M1）最核心的工程机密。

![五种 On-Policy 强化学习算法共享链路与三轴正交解构总图](assets/A5-03-RL变体与OffPolicy实战/onpolicy_five_rl_variants_pipeline_matrix.png)

来源时间：[00:01:36–00:01:46](https://www.bilibili.com/video/BV1gsxm6QE3s?p=15&t=96) — 读图要点：顶部展示了五种 On-Policy RL 算法共享的四阶段主干链路（采样问题 $x^{(i)}$ $\to$ 采样组回答 $y^{(i,j)}$ 并打分 $r_{i,j}$ $\to$ 去基线与优势缩放得到 $A_{i,j}$ $\to$ 序列/损失归一化聚合出策略梯度估计器 $\hat{g}$）；下方矩阵用三个完全正交的代码开关（`baseline`、`advantage_normalizer`、`loss_normalization`）统一拼装出 `标准 GRPO`、`GRPO_constant`、`Dr. GRPO`、`RFT` 与 `MaxRL` 五大估计器。

本篇作为整套 **CS336（2026 春季版）13 篇作业实战系列的收官巨制**，100% 对齐官方 PDF（Version 26.0.0）第 26–38 页的全部 **14 道必做题目（合计 50.5 分）** 并附选做对齐安全导览，完整任务清单与验收命令如下：

| 章节归属 | 官方题目名称（Problem ID） | 分值 | `tests/adapters.py` 钩子 / 交付物 | 官方 `pytest` 验收命令 / 交付形式 |
| :--- | :--- | :---: | :--- | :--- |
| Section 5.1 | `Problem (think_about_length_normalization)` | 1 pt | 书面机制辨析 | 序列长度归一化 vs 常数归一化优劣与场景分析 |
| Section 5.1 | `Problem (compute_group_normalized_rewards_drgrpo)` | 0.5 pts | `run_compute_group_normalized_rewards` | `uv run pytest -k compute_group_normalized_rewards_drgrpo` |
| Section 5.1 | `Problem (aggregate_loss_across_microbatch_constant)` | 0.5 pts | `run_aggregate_loss_across_microbatch` | `uv run pytest -k test_aggregate_loss_across_microbatch_constant` |
| Section 5.2 | `Problem (think_about_rft)` | 2 pts | 书面数学对比 | 二值奖励下 RFT 与 Dr. GRPO 期望、方差与题库适配分析 |
| Section 5.3 | `Problem (derive_difficulty_reweightings)` | 6 pts | 书面渐近推导 | $Z=G, G\to\infty$ 下三种优势归一化的难度权重 $w(x)$ |
| Section 5.3 | `Problem (think_about_advantage_normalization)` | 2 pts | 书面机制辨析 | `none` / `std` / `mean` 三种优势缩放的权衡与适用阶段 |
| Section 5.3 | `Problem (compute_group_normalized_rewards_maxrl)` | 0.5 pts | `run_compute_group_normalized_rewards` | `uv run pytest -k compute_group_normalized_rewards_maxrl` |
| Section 5.4 | `Problem (grpo_train_step_variants_on_policy)` | 2.5 pts | `run_grpo_train_step` | `uv run pytest -k test_grpo_train_step_variants_on_policy` |
| Section 5.4 | `Problem (grpo_experiments_variants_on_policy)` | 10 pts | 实验脚本与多维曲线 | 4 种子对比 `GRPO_constant / Dr_GRPO / RFT / MaxRL` |
| Section 6.2 | `Problem (derive_surrogate_objectives)` | 2 pts | 书面代理目标推导 | 成对（Pairwise）重要性重加权优化的混合代理目标 |
| Section 6.2 | `Problem (compute_policy_gradient_loss_off_policy)` | 1 pt | `run_compute_policy_gradient_loss` | `uv run pytest -k test_compute_policy_gradient_loss_off_policy` |
| Section 6.3 | `Problem (think_about_importance_reweighting)` | 2 pts | 书面光谱辨析 | 无重加权、Token 裁剪与 GSPO 几何均值裁剪的偏差-方差定位 |
| Section 6.3 | `Problem (compute_policy_gradient_loss_off_policy_gspo)` | 1 pt | `run_compute_policy_gradient_loss` | `uv run pytest -k test_compute_policy_gradient_loss_off_policy_gspo` |
| Section 6.4 | `Problem (grpo_train_step_off_policy)` | 2.5 pts | `run_grpo_train_step` | `uv run pytest -k test_grpo_train_step_off_policy` |
| Section 6.4 | `Problem (grpo_experiments_off_policy)` | 10 pts | 实验脚本与 Clip 分析 | `32×` 离策略下 `naive / noclip / clip / gspo` 四策略实证 |
| Section 7 | `Problem (try_your_own)` | 10 pts | 自主估计器与对照实验 | 单变量改进（RLOO/动态难度温度/CISPO）理论与实测 |

> [!important] 三层防剧透递进学习法与实验室 5 节点 12×RTX 3090 Slurm 集群实操提示
> 1. **零剧透焦虑设计**：每道题（包括数学推导题、概念问答题与代码实现题）的**物理直觉、公式脉络、张量契约与高频挂单测踩坑清单全部默认展开**；需要破题抓手时点开一级折叠框 **`> [!tip]-`** 查看分步提示；独立完成后再点开二级折叠框 **`> [!example]-`** 核对完整参考实现、逐行张量状态追踪与满分标准书面解答。
> 2. **实验室 3090 集群单机双卡黄金拓扑（规避千兆网跨机开销）**：实验室 `node1`–`node5` 节点间采用千兆以太网互联，跨节点传输 `OLMo-2-0425-1B`（`BF16` 约 `2.5 GB`）的每步同步权重大约耗时 `20+` 秒，会彻底拖垮强化学习循环！因此提交作业时**务必在同一物理节点内申请 2 张 RTX 3090（`#SBATCH --nodes=1 --gres=gpu:2`）**，让 `cuda:0`（PyTorch 策略训练）与 `cuda:1`（`VLLMServer` 采样与验证）走单机 PCIe 高速直连完成毫秒级 `sync_policy_weights`。
> 3. **多随机种子阵列的集群满载并发技巧**：Section 5.4 与 Section 6.4 各包含 `4 种变体 × 4 个随机种子 = 16` 组独立实验。我们实验室共有 **12 张 RTX 3090**（可同时并发 **6 组双卡任务**！），使用文末提供的 `sbatch --array=0-15%6` 作业阵列脚本，并将模型缓存、离线 W&B 日志与 Checkpoint 统一写入大容量存储 **`~/data1/cs336_a5/`**，即可在一夜之间把全部消融曲线稳稳跑完！

---

## 一、Dr. GRPO 去偏原理与拒绝采样微调 RFT：长度归一化黑客效应、常数聚合与无基线方差辨析（Section 5.1–5.2）

### 1.1 标准 GRPO 的不对称长度偏置与 Problem (think_about_length_normalization)（1 分）

#### 1. 问题动机与核心数学机制

让我们先把 `A5-02` 实现的标准 On-Policy GRPO 梯度估计器（官方 PDF 式 32 求导形式）与 **Dr. GRPO**（*Understanding R1-Zero-Like Training: A Critical Perspective*, Z. Liu et al., 2025，官方 PDF 式 33）并排放在一起审视。

在采样批包含 $B$ 个问题 $\{x^{(i)}\}_{i=1}^B$、每个问题采样 $G$ 条回答 $\{y^{(i,j)}\}_{j=1}^G$ 时，标准 GRPO 对每条轨迹先除以自身 Token 长度 $\operatorname{len}(y^{(i,j)})$，同时对组内中心化奖励除以组标准差 $\operatorname{std}_i$：

$$
\hat{g}_{\text{GRPO}} = \frac{1}{BG} \sum_{i=1}^B \sum_{j=1}^G \frac{1}{\operatorname{len}(y^{(i,j)})} \sum_{t=1}^{\operatorname{len}(y^{(i,j)})} \frac{r(y^{(i,j)} \mid x^{(i)}) - \mu_i}{\operatorname{std}_i} \nabla_\theta \log \pi_\theta\left(y_t^{(i,j)} \mid x^{(i)}, y_{<t}^{(i,j)}\right)
$$

而 **Dr. GRPO（"GRPO Done Right"）** 砍掉了这两处与轨迹采样结果耦合的动态分母——移除 $\operatorname{std}_i$ 缩放，并将每条序列各自的 $\frac{1}{\operatorname{len}(y^{(i,j)})}$ 替换为与具体生成长度无关的全局固定常数 $Z$：

$$
\hat{g}_{\text{Dr.GRPO}} = \frac{1}{Z} \sum_{i=1}^B \sum_{j=1}^G \sum_{t=1}^{\operatorname{len}(y^{(i,j)})} \left(r(y^{(i,j)} \mid x^{(i)}) - \mu_i\right) \nabla_\theta \log \pi_\theta\left(y_t^{(i,j)} \mid x^{(i)}, y_{<t}^{(i,j)}\right)
$$

上述两式中各符号含义与量纲如下：
- $B$：每个训练批次中的问题（Prompt）数量，正整数（默认配置下 $B = 32$）；
- $G$：每个问题采样的回答组大小（Group Size），正整数（默认配置下 $G = 8$，故批内总回答条数 $BG = 256$）；
- $\operatorname{len}(y^{(i,j)})$：第 $i$ 个问题的第 $j$ 条生成回答所含的有效 Response Token 数，单位为个（随机变量，随采样轨迹变化，上限为最大生成长度 $L = 512$）；
- $r(y^{(i,j)} \mid x^{(i)})$：验证器给出的标量奖励，无量纲（在 `r1_zero` 二值奖励下取值为 $\{0, 1\}$）；
- $\mu_i = \frac{1}{G} \sum_{j=1}^G r(y^{(i,j)} \mid x^{(i)})$：第 $i$ 个问题组内 $G$ 条回答的样本均值基线，无量纲；
- $\operatorname{std}_i$：第 $i$ 个问题组内 $G$ 条回答奖励的样本标准差，无量纲；
- $Z$：全局常数归一化因子，正整数，官方默认取批内最大可能总 Token 数 $Z = B G L$（在 $BG = 256, L = 512$ 时 $Z = 256 \times 512 = 131072$）。

![Dr. GRPO 原论文核心发现：移除长度与标准差偏置显著抑制错误回答的无限长度膨胀](assets/A5-03-RL变体与OffPolicy实战/drgrpo_paper_unbiased_objective_and_length_curve.png)

来源时间：[00:02:48–00:03:01](https://www.bilibili.com/video/BV1gsxm6QE3s?p=15&t=168) — 读图要点：左框标红处展示了标准 GRPO 相比无偏策略梯度多出的两项因子 $\frac{1}{|o_i|}$ 与 $\operatorname{std}(\cdot)$；右侧 `Token Efficiency` 实测曲线揭示了惊人现象——随着强化学习推进（黑色箭头方向），在获得相同准确率奖励（纵轴 `Reward`）时，标准 GRPO（灰色点）的平均输出长度失控飙升至 `1000+` Tokens，而去偏后的 Dr. GRPO（暗红菱形）输出长度稳稳收敛在 `550` Tokens 以内，Token 推理效率翻倍。

为什么仅仅在损失函数里除了一下序列长度 $\operatorname{len}(y)$，就会导致模型染上“废话连篇”的恶习？我们需要从**无偏性（Unbiasedness）**与**正负优势的不对称激励（Asymmetric Length Incentive）**两个维度彻底拆解：

1. **为什么常数归一化才是忠于原始目标 $J_\theta = \mathbb{E}_{x\sim\rho, y\sim\pi_\theta}[r(y\mid x)]$ 的无偏方向？**
   由自回归语言模型的链式法则，整条序列 $y = (y_1, \dots, y_{\operatorname{len}(y)})$ 的条件对数概率恰好等于各时间步条件对数概率之和（**求和，而非求平均！**）：
   $$
   \nabla_\theta \log \pi_\theta(y \mid x) = \sum_{t=1}^{\operatorname{len}(y)} \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})
   $$
   式中 $\pi_\theta(y \mid x)$ 为整条轨迹的联合生成概率（无量纲），$\pi_\theta(y_t \mid x, y_{<t})$ 为第 $t$ 步单 Token 条件概率（无量纲）。
   这说明：在精确的策略梯度定理 $\nabla_\theta \mathbb{E}_{y\sim\pi_\theta}[r(y\mid x)] = \mathbb{E}_{y\sim\pi_\theta}[r(y\mid x)\nabla_\theta \log \pi_\theta(y\mid x)]$ 中，一条序列的每一个 Token 本就应当以 **等权重 $1$** 相加！常数归一化统一除以固定常数 $Z = BGL$，等价于仅对真实梯度乘以常数因子 $\frac{BG}{Z} = \frac{1}{L}$（可被学习率完全吸收），丝毫不改变期望梯度的方向；而序列长度归一化在求和外额外乘上了依赖于采样结果 $y$ 的随机变量 $\frac{1}{\operatorname{len}(y)}$，直接破坏了轨迹对数导数恒等式，使梯度估计器产生系统性数学偏差。

2. **单 Token 权重与整序列总权重的镜像对立，如何诱发“正优势偏短、负优势偏长”的长度黑客偏置？**
   我们把两种归一化下**每个 Token 分到的相对权重**与**整条长度为 $\operatorname{len}(y)$ 的序列累计获得的总梯度权重**列成精确对照（以常数归一化 $Z = BGL$、参考长度 $L = 500$ 为基准）：
   - **序列长度归一化（`loss_normalization = "sequence"`）**：单 Token 权重为 $\frac{1}{BG \cdot \operatorname{len}(y)}$（与长度成反比），$\operatorname{len}(y)$ 个 Token 累加后的整序列总权重恒为 $\frac{1}{BG}$（与长度无关的水平线）。
   - **常数归一化（`loss_normalization = "constant"`）**：单 Token 权重恒为 $\frac{1}{Z}$（所有 Token 一视同仁），$\operatorname{len}(y)$ 个 Token 累加后的整序列总权重为 $\frac{\operatorname{len}(y)}{Z}$（随序列长度成正比线性增长）。

![序列长度归一化与常数归一化下单 Token 权重与整序列总权重的几何对比及优劣拆解](assets/A5-03-RL变体与OffPolicy实战/length_norm_token_vs_sequence_weight_comparison.png)

来源时间：[00:04:32–00:05:17](https://www.bilibili.com/video/BV1gsxm6QE3s?p=15&t=272) — 读图要点：左图 `(a)` 展示序列归一化（黑色实线）把长回答里每个 Token 的梯度权重按 $1/\operatorname{len}(y)$ 剧烈稀释，而常数归一化（蓝色虚线）保持每 Token 恒定权重；右图 `(b)` 展示累加到整条序列后，序列归一化让 `40` Token 与 `400` Token 的错题承受完全相同的总惩罚，而常数归一化的总惩罚随长度线性攀升，从而强力压制“又长又错”的回答。

现在分别代入**答对（正优势 $A > 0$）**与**答错（负优势 $A < 0$）**两种情形，就能一眼看穿标准 GRPO 长度失控的微观机理：
- **当模型答对时（$A > 0$）**：在序列归一化下，一条 `50` Token 的精炼正解使每个 Token 获得 $\frac{A}{50 BG}$ 的大幅概率抬升，而一条 `500` Token 的啰嗦正解每个 Token 只分到 $\frac{A}{500 BG}$ 的微弱抬升——因此在正确样本一侧，序列归一化其实鼓励**简短速答**；相反，常数归一化下 `500` Token 的长正解累计总权重是短正解的 $10$ 倍，若模型靠反复自我验算凑出长正解，常数归一化反而可能让模型在正确回答上略微偏啰嗦。
- **当模型答错时（$A = -|A| < 0$）——真正致命的漏洞在这里！**：在训练早期或面对难题时，组内绝大多数轨迹都是负优势错解。在序列归一化下，如果模型干脆利落地用 `50` 个 Token 写错答案，这 `50` 个错误推理 Token 每个都要挨上 $-\frac{|A|}{50 BG}$ 的重罚；但如果模型学会“东拉西扯、自我重复、写满 `500` 个 Token 的废话再给错答案”，总惩罚依然只是 $-\frac{|A|}{BG}$，分摊到每个错误 Token 上的惩罚瞬间被稀释了 **$10$ 倍**（仅 $-\frac{|A|}{500 BG}$）！结果模型在梯度下降中迅速演化出逃避惩罚的偏门策略：**一旦不会做题就开始疯狂注水拉长篇幅**，导致错误回答越来越长、截断率飙升！而常数归一化让每多吐一个废话 Token 都必须原价承受 $-\frac{|A|}{Z}$ 的额外惩罚，`500` Token 错解的总惩罚是 `50` Token 错解的 $10$ 倍，从根源上斩断了错误回答的注水动机。

#### 2. 题面交付要求与破题框架（`Problem: think_about_length_normalization`）

- **官方题面要求（1 pt）**：在运行实验前，对比“按每条序列长度归一化”与“所有序列除以同一常数”两种方案的差异、各自优缺点，并指出是否存在特定场景或例子使某一方明显占优（Deliverable: A few sentences of discussion）。
- **自检要点**：切忌只笼统写“Dr. GRPO 无偏所以全面更好”！满分回答必须同时点出双方的正反两面（尺度稳定性 vs 无偏性、正优势侧的啰嗦风险 vs 负优势侧的废话稀释漏洞）以及具体占优场景。

> [!warning] 回答 `think_about_length_normalization` 最易丢分的 3 个概念误区
> 1. **忽略正优势侧的反向效应**：很多同学只记得“序列归一化会让回答变长”，却忘了那主要发生在**负优势（错误回答）**一侧；对于**正优势（正确回答）**，常数归一化由于长轨迹累加了更多 Token，整条长正解的总梯度权重 $\frac{\operatorname{len}(y)}{Z}$ 更大，反而在全是长正解的数据上比序列归一化更容易强化冗长表述。
> 2. **漏谈批内尺度稳定性与超参耦合**：当同一 Batch 内混合了 `30` Token 与 `512` Token 的回答时，序列归一化保证每条样本总权重恒为 $\frac{1}{BG}$，梯度范数与平均生成长度解耦；而常数归一化的有效总损失与当前平均生成长度 $\overline{\operatorname{len}(y)} / L$ 成正比（若把 `max_tokens` 从 `512` 改成 `2048`，$Z = BGL$ 增大 4 倍，若不相应调整学习率则等效步长会缩小 4 倍）。
> 3. **未给出具体占优例子**：应明确区分“初期错误率高、急需遏制模型靠胡言乱语逃避惩罚或贴近 `max_tokens` 截断上限”（常数归一化占优）与“任务本身准确率已高、希望在保证答对的前提下压缩推理篇幅防止啰嗦”（序列归一化占优）。

> [!tip]- 卡壳点我：`Problem (think_about_length_normalization)` 书面作答构思提示
> 建议按“三句话结构”组织精炼回答：
> 1. **权重机制与无偏性差异**：指出序列归一化使每条序列总权重恒为 $\frac{1}{BG}$（单 Token 权重 $\propto 1/\operatorname{len}(y)$，使梯度估计有偏于真实 $\nabla_\theta J_\theta$），而常数归一化使每个 Token 权重恒为 $\frac{1}{Z}$（整序列总权重 $\propto \operatorname{len}(y)/Z$，保持期望梯度方向无偏）。
> 2. **正反优缺点对照**：序列归一化的优点是梯度尺度不随输出长度剧烈波动、且对简短正确的回答赋予更高单 Token 奖励；缺点是按长度摊薄了负优势惩罚，纵容“又长又错”的废话膨胀。常数归一化的优点是惩罚随长度累积、强力抑制冗长错解；缺点是对冗长正解赋予更大总更新权重，且有效学习率与预设常数 $Z$（如最大长度 $L$）耦合。
> 3. **各自占优的具体场景**：当模型处于高错误率探索期或容易生成触及 `max_tokens` 截断的无效长废话时，常数归一化显著更优；当任务回答长度跨度极大（如短问答与长证明混训）需要稳定梯度尺度，或模型已具备高正确率、希望优先强化精炼短正解时，序列归一化更合适。

> [!example]- 对照点我：`Problem (think_about_length_normalization)` 满分参考解答（中英双语可直接核对）
> **中文标准参考解答**：
> 按序列长度归一化（`sequence`）将每条回答先除以自身长度 $\operatorname{len}(y)$，使每条序列无论长短都拥有相同的总梯度权重 $\frac{1}{BG}$（单 Token 权重为 $\frac{1}{BG\operatorname{len}(y)}$）；而常数归一化（`constant`）将所有有效 Token 损失求和后统一除以固定常数 $Z=BGL$，使每个 Token 拥有相等的权重 $\frac{1}{Z}$（整序列总权重为 $\frac{\operatorname{len}(y)}{Z}$）。
> - **优缺点权衡**：序列归一化的优势在于损失与梯度范数与生成长度解耦（长短回答混批时步长更稳定），且在正优势样本上赋予精炼短正解更高的每 Token 强化强度；但它的梯度估计是有偏的——在负优势样本上，长错解的每 Token 惩罚被 $\frac{1}{\operatorname{len}(y)}$ 严重稀释，诱使模型通过拉长无效推理废话来逃避惩罚。常数归一化严格保持了轨迹策略梯度 $\nabla_\theta \log \pi_\theta(y\mid x) = \sum_t \nabla_\theta \log \pi_\theta(y_t\mid x,y_{<t})$ 的无偏期望方向，能对“又长又错”的回答施加与长度成正比的重罚从而抑制长度膨胀；但其缺点是冗长的正确回答也会获得比简短正解更大的总梯度权重，且梯度整体量级会随平均输出长度与超参 $L$ 变化。
> - **适用场景举例**：在数学推理 RL 早期（错误率高、模型容易反复兜圈甚至撞上 `max_tokens` 截断上限）或严控推理 Token 预算的场景下，**常数归一化**明显更优；而在模型准确率已较高、批内天然包含跨度极大的不同题型长度、且希望抑制正确回答过度啰嗦的场景下，**序列长度归一化**更为合适。
>
> **English Deliverable Reference**:
> Sequence normalization divides each trajectory's token-loss sum by its own length $\operatorname{len}(y)$, giving every sequence an equal total weight of $\frac{1}{BG}$ (and per-token weight $\propto 1/\operatorname{len}(y)$), whereas constant normalization divides the batch sum by a fixed $Z = BGL$, giving every token an equal weight of $\frac{1}{Z}$ (and total sequence weight $\propto \operatorname{len}(y)/Z$). Sequence normalization keeps gradient magnitudes invariant to generation length and favors concise correct answers, but introduces bias into the policy gradient: for negative-advantage (incorrect) rollouts, dividing by $\operatorname{len}(y)$ dilutes the per-token penalty on long wrong responses, incentivizing progressively longer rambling errors. Constant normalization preserves the unbiased policy gradient direction $\nabla_\theta J_\theta$ and penalizes incorrect responses proportionally to their length (curbing length inflation on unsolved prompts), though it also gives verbose correct trajectories larger total weight than concise ones and couples effective step size to $\overline{\operatorname{len}(y)}/L$. Consequently, constant normalization is preferable when incorrect rollouts dominate or tend to balloon toward `max_tokens`, while sequence normalization is preferable when accuracy is already high and we want length-invariant step sizes without rewarding verbose correct chains of thought.

---

### 1.2 Dr. GRPO 组归一化与常数损失聚合：`Problem (compute_group_normalized_rewards_drgrpo)` & `Problem (aggregate_loss_across_microbatch_constant)`（合计 1 分）

#### 1. 问题动机与微批次常数归一化契约剖析

要把 Dr. GRPO（以及下一节的 RFT）接入我们的训练库，只需对 `A5-02` 已有的两个原子函数做精准扩展：

1. **组内优势计算 `compute_group_normalized_rewards`**：
   - 在 `baseline` 参数上新增 `"none"` 分支：当 `baseline == "mean"` 时减去组内均值 $r^{(i,j)} - \mu_i$；当 `baseline == "none"` 时不做中心化，直接保留原始奖励 $r^{(i,j)}$（供 1.3 节的 RFT 使用）。
   - 在 `advantage_normalizer` 参数上新增 `"none"` 分支：当 `advantage_normalizer == "none"` 时不除以任何缩放因子（Dr. GRPO 使用 `baseline="mean", advantage_normalizer="none"`；RFT 使用 `baseline="none", advantage_normalizer="none"`）。

2. **微批次损失聚合 `aggregate_loss_across_microbatch`**：
   - 新增 `loss_normalization == "constant"` 分支：不再对每条序列除以各自的 `mask.sum(dim=-1)`，也不再对微批次做 `.mean()`，而是将微批次内所有被 `mask` 选中的有效 Response Token 损失**直接求和后除以传入的 `normalization_constant`**：
   $$
   \mathcal{L}_{\text{micro}}^{\text{constant}} = \frac{1}{Z} \sum_{b=1}^{B_{\text{micro}}} \sum_{t=1}^{T} \operatorname{mask}_{b,t} \cdot \ell_{b,t}
   $$
   式中 $B_{\text{micro}}$ 为当前微批次的序列条数，$T$ 为序列张量列宽，$\operatorname{mask}_{b,t} \in \{0, 1\}$ 为回答区间掩码，$\ell_{b,t}$ 为第 $(b, t)$ 位置的逐 Token 策略梯度损失，$Z$ 即 `normalization_constant`。

![Dr. GRPO 常数损失聚合函数 aggregate_loss_across_microbatch 源码对比](assets/A5-03-RL变体与OffPolicy实战/drgrpo_constant_loss_aggregation_code.png)

来源时间：[00:07:00–00:07:12](https://www.bilibili.com/video/BV1gsxm6QE3s?p=15&t=420) — 读图要点：编辑器第 `258–266` 行清晰对比了两种聚合分支——第 `260` 行 `"sequence"` 分支先沿 `dim=-1` 求和除以每条序列自身的 `mask.sum(dim=-1).clamp(min=1)` 再沿批维度 `.mean()`；而第 `264–265` 行 `"constant"` 分支直接用 `masked_loss.sum() / normalization_constant` 一步到位。

**核心系统级深潜：为什么常数归一化在微批次梯度累积时“不能”再乘 `mb_size / batch_size`？**

这是整篇作业最容易写出隐蔽 Bug 的算术契约点！假设完整训练批次有 $N_{\text{total}} = BG$ 条序列，被切分为 $K$ 个微批次 $M_1, M_2, \dots, M_K$（满足 $\sum_{k=1}^K |M_k| = N_{\text{total}}$），且调用者向 `grpo_train_step` 传入的是全局固定归一化常数 $Z$（如 $Z = B G L = 131072$）：
- 在 **`loss_normalization == "sequence"`** 下，`aggregate_loss_across_microbatch` 内部执行了 `.mean()`，算出的微批次标量是 $\frac{1}{|M_k|} \sum_{b \in M_k} \bar{\ell}_b$。分母是微批次大小 $|M_k|$ 而非全局批大小 $N_{\text{total}}$！因此外层 `grpo_train_step` **必须**乘以权重系数 $\frac{|M_k|}{N_{\text{total}}}$ 再执行 `loss.backward()`，累加 $K$ 步后 $\sum_{k=1}^K \frac{|M_k|}{N_{\text{total}}} \cdot \frac{1}{|M_k|} \sum_{b \in M_k} \bar{\ell}_b = \frac{1}{N_{\text{total}}} \sum_{b=1}^{N_{\text{total}}} \bar{\ell}_b$ 才能还原单次大 Batch 梯度。
- 而在 **`loss_normalization == "constant"`** 下，`aggregate_loss_across_microbatch` 内部执行的是 `masked_loss.sum() / Z`（**注意分子是纯求和 `.sum()`，没有除以 $|M_k|$，而分母直接就是全局常数 $Z$！**）。根据求和的线性可加性，直接对每个微批次返回的 $\mathcal{L}_{M_k}^{\text{constant}}$ 调用 `loss.backward()`，累积在参数 `.grad` 上的总梯度天然满足：
  $$
  \sum_{k=1}^K \nabla_\theta \left(\frac{1}{Z} \sum_{b \in M_k} \sum_{t=1}^T \operatorname{mask}_{b,t} \ell_{b,t}\right) = \nabla_\theta \left(\frac{1}{Z} \sum_{b=1}^{N_{\text{total}}} \sum_{t=1}^T \operatorname{mask}_{b,t} \ell_{b,t}\right)
  $$
  它已经与单次大 Batch 的梯度 **100% 逐位恒等**！如果你画蛇添足地在 `"constant"` 模式下又乘了一次 `|M_k| / N_total`（或除以了 `gradient_accumulation_steps`），梯度会被平白缩小 $K$ 倍，直接挂掉 `2.3` 节的 `test_grpo_train_step_variants_on_policy`！

#### 2. `adapters.py` 接线契约与集群验收命令

这两道小题分别对接 `tests/adapters.py` 中的两个标准钩子：

```python
def run_compute_group_normalized_rewards(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
) -> tuple[torch.Tensor, dict[str, float]]: ...

def run_aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor: ...
```

- **本地或 Slurm 登录节点秒级验收命令**：

```bash
# 同时验收 Dr. GRPO 组归一化（0.5 pt）与常数损失聚合（0.5 pt）
uv run pytest -k "compute_group_normalized_rewards_drgrpo or test_aggregate_loss_across_microbatch_constant"
```

#### 3. 高频踩坑自检清单

> [!warning] 编写 Dr. GRPO 两个组件最易挂单测的 4 个陷阱
> 1. **`advantage_normalizer == "none"` 时误加了 `advantage_eps`**：`advantage_eps` 仅用于做除法（`"std"` 或 `"mean"`）时加在分母上防止除零！当 `advantage_normalizer == "none"` 时，优势必须精确等于 `grouped - group_mean`（或 `grouped`），若画蛇添足写成 `advantages / (1.0 + advantage_eps)` 或 `advantages + advantage_eps`，全同奖励组的优势将不再严格等于 `0.0`，还会连环破坏后续的 `advantages != 0` 零优势剪枝！
> 2. **把整批奖励直接求均值而非组内求均值**：`raw_rewards` 输入形状是一维展平张量 `(rollout_batch_size,)`。必须先 `reshape(-1, group_size)`，在组内维度 `dim=-1`（配合 `keepdim=True`）计算 `mean` 与 `std`，最后再 `.reshape(-1)` 展平回一维！
> 3. **`mask` 为布尔或整型张量时忘记转换 dtype 或漏屏蔽非回答位**：计算 `masked_loss` 时务必先做 `per_token_policy_gradient_loss * mask.to(per_token_policy_gradient_loss.dtype)`。如果某些 Prompt 位置或 Padding 位置的 `per_token_policy_gradient_loss` 非零而你漏乘了 `mask`，`.sum()` 会把 Prompt 对数概率一并算进梯度！
> 4. **忘记校验 `normalization_constant is None`**：当 `loss_normalization == "constant"` 时，应显式断言 `normalization_constant is not None and normalization_constant > 0`，并在除以 `float(normalization_constant)` 后返回可调用 `.backward()` 的零维标量 `torch.Tensor`。

> [!tip]- 卡壳点我：Dr. GRPO 组归一化与常数聚合分步实现提示
> 1. **`compute_group_normalized_rewards` 骨架**：
>    - 校验 `raw_rewards.numel() % group_size == 0`，将 `raw_rewards.float()` 重塑为 `grouped = raw_rewards.float().reshape(-1, group_size)`。
>    - 计算原始组均值 `group_mean = grouped.mean(dim=-1, keepdim=True)`。
>    - 根据 `baseline` 分支计算分子：`"mean"` 取 `grouped - group_mean`，`"none"` 取 `grouped.clone()`，其余抛出 `ValueError`。
>    - 根据 `advantage_normalizer` 分支处理分母：`"std"` 除以 `grouped.std(dim=-1, keepdim=True) + advantage_eps`；`"none"` 保持不变；（可顺手预留 `"mean"` 分支除以 `group_mean + advantage_eps`，一举兼容下一章的 MaxRL！）。
>    - 展平回 `(rollout_batch_size,)` 并与原输入 dtype/device 对齐，构造日志 `metadata` 字典返回。
> 2. **`aggregate_loss_across_microbatch` 骨架**：
>    - 计算 `mask_f = mask.to(dtype=per_token_policy_gradient_loss.dtype, device=per_token_policy_gradient_loss.device)` 与 `masked_loss = per_token_policy_gradient_loss * mask_f`。
>    - 若 `loss_normalization == "sequence"`：计算每行有效长度 `seq_lens = mask_f.sum(dim=-1).clamp(min=1.0)`，返回 `(masked_loss.sum(dim=-1) / seq_lens).mean()`。
>    - 若 `loss_normalization == "constant"`：校验 `normalization_constant`，返回 `masked_loss.sum() / float(normalization_constant)`。

> [!example]- 对照点我：`Problem (compute_group_normalized_rewards_drgrpo)` & `Problem (aggregate_loss_across_microbatch_constant)` 完整参考实现与数值追踪
> 将以下代码放入 `cs336_alignment/grpo.py` 并在 `tests/adapters.py` 中对应转接（注：`compute_group_normalized_rewards` 已同时预置好 `"none"` 与 `"std"` 分支，2.2 节的 `"mean"` 分支将在第二章完整合入）：
>
> ```python
> # 文件路径：cs336_alignment/grpo.py（组件一与组件四：支持 Dr. GRPO 与 RFT）
> from __future__ import annotations
>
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
>     """按组（每组 group_size 条回答）应用基线扣减与优势缩放。"""
>     if group_size <= 0 or raw_rewards.numel() % group_size != 0:
>         raise ValueError(
>             f"raw_rewards length ({raw_rewards.numel()}) must be divisible by positive group_size ({group_size})."
>         )
>
>     orig_dtype = raw_rewards.dtype if raw_rewards.is_floating_point() else torch.float32
>     grouped = raw_rewards.to(dtype=orig_dtype).reshape(-1, group_size)
>
>     # 注意：组统计量一律从原始未中心化的 grouped 奖励上提取！
>     group_mean = grouped.mean(dim=-1, keepdim=True)
>
>     if baseline == "mean":
>         advantages = grouped - group_mean
>     elif baseline == "none":
>         advantages = grouped.clone()
>     else:
>         raise ValueError(f"Unsupported baseline: {baseline}")
>
>     if advantage_normalizer == "std":
>         group_std = grouped.std(dim=-1, keepdim=True)
>         advantages = advantages / (group_std + advantage_eps)
>     elif advantage_normalizer == "mean":
>         advantages = advantages / (group_mean + advantage_eps)
>     elif advantage_normalizer == "none":
>         pass
>     else:
>         raise ValueError(f"Unsupported advantage_normalizer: {advantage_normalizer}")
>
>     flat_advantages = advantages.reshape(-1)
>     metadata: dict[str, float] = {
>         "reward_mean": float(grouped.mean().item()) if grouped.numel() > 0 else 0.0,
>         "reward_std": float(grouped.std(unbiased=False).item()) if grouped.numel() > 0 else 0.0,
>         "adv_mean": float(flat_advantages.mean().item()) if flat_advantages.numel() > 0 else 0.0,
>         "adv_std": float(flat_advantages.std(unbiased=False).item()) if flat_advantages.numel() > 0 else 0.0,
>         "zero_adv_frac": float((flat_advantages == 0).to(torch.float32).mean().item())
>         if flat_advantages.numel() > 0
>         else 0.0,
>     }
>     return flat_advantages, metadata
>
>
> def aggregate_loss_across_microbatch(
>     per_token_policy_gradient_loss: torch.Tensor,
>     mask: torch.Tensor,
>     loss_normalization: Literal["sequence", "constant"] = "sequence",
>     normalization_constant: int | None = None,
> ) -> torch.Tensor:
>     """按回答掩码将 (batch_size, seq_len) 逐 Token 损失聚合为可反向传播的标量。"""
>     if per_token_policy_gradient_loss.shape != mask.shape:
>         raise ValueError(
>             f"Shape mismatch: loss {tuple(per_token_policy_gradient_loss.shape)} vs mask {tuple(mask.shape)}"
>         )
>
>     mask_f = mask.to(
>         dtype=per_token_policy_gradient_loss.dtype,
>         device=per_token_policy_gradient_loss.device,
>     )
>     masked_loss = per_token_policy_gradient_loss * mask_f
>
>     if loss_normalization == "sequence":
>         seq_lens = mask_f.sum(dim=-1).clamp(min=1.0)
>         return (masked_loss.sum(dim=-1) / seq_lens).mean()
>     elif loss_normalization == "constant":
>         if normalization_constant is None or normalization_constant <= 0:
>             raise ValueError(
>                 f"normalization_constant must be a positive integer for 'constant', got {normalization_constant}"
>             )
>         return masked_loss.sum() / float(normalization_constant)
>     else:
>         raise NotImplementedError(f"Unknown loss_normalization: {loss_normalization}")
> ```
>
> **微型张量手算状态追踪（$B=1, G=4, T=3, Z=12$）**：
> - 设组奖励 `raw_rewards = tensor([1.0, 0.0, 0.0, 0.0])`，`group_size = 4`：
>   - `group_mean = [[0.25]]`。
>   - **Dr. GRPO**（`baseline="mean", advantage_normalizer="none"`）：`flat_advantages = tensor([0.75, -0.25, -0.25, -0.25])`（精确守恒 $\sum_j A_j = 0$）。
>   - **RFT**（`baseline="none", advantage_normalizer="none"`）：`flat_advantages = tensor([1.0, 0.0, 0.0, 0.0])`（3 条错解优势严格为 `0.0`）。
> - 设 2 条序列的 `per_token_loss = [[2.0, 4.0, 99.0], [3.0, 99.0, 99.0]]`，`mask = [[1, 1, 0], [1, 0, 0]]`（第 1 条有效长 `2`、第 2 条有效长 `1`，列 `99.0` 为 Padding/Prompt 噪声）：
>   - `masked_loss = [[2.0, 4.0, 0.0], [3.0, 0.0, 0.0]]`。
>   - `"sequence"` 模式：`per_seq = [6.0 / 2, 3.0 / 1] = [3.0, 3.0]` $\to$ `.mean()` 输出 **`3.0`**；
>   - `"constant"` 模式（设 $Z = 12$）：`masked_loss.sum() / 12.0 = (2.0 + 4.0 + 3.0) / 12.0 = 9.0 / 12.0` $\to$ 输出 **`0.75`**。

---

### 1.3 拒绝采样微调 RFT（Expert Iteration）期望与方差严格辨析：`Problem (think_about_rft)`（2 分）

#### 1. 问题动机：当 SFT 遇上自我博弈过滤，它到底是不是强化学习策略梯度？

在强化学习兴起之前，训练数学与代码推理模型最经典、最易跑通的范式是 **拒绝采样微调（Rejection Fine-Tuning, RFT）**，在文献中也常被称为 **专家迭代（Expert Iteration, EI；Anthony et al., 2017 / STaR, Zelikman et al., 2022）**。它的直觉朴素到几乎不像强化学习：“让当前模型对每道题采样 $G$ 份草稿，用验证器挑出答对（$r = 1$）的轨迹当成新的标准答案，直接做监督微调（最大化正确回答的对数似然），把所有答错（$r = 0$）的废稿统统扔进垃圾桶。”

![专家迭代 Expert Iteration (Algorithm 2) 官方伪代码与自我进化闭环](assets/A5-03-RL变体与OffPolicy实战/rft_expert_iteration_algorithm2_pseudocode.png)

来源时间：[00:03:02–00:03:45](https://www.bilibili.com/video/BV1HrXnB8Evd?p=1&t=182) — 读图要点：上方 `Algorithm 2` 展示了专家迭代的四步闭环——第 5 行用当前旧策略 $\pi_{\theta_{\text{old}}}$ 对每道题并行生成 $G$ 条轨迹，第 6–7 行用验证器 $R(q, o^{(i)})$ 剔除所有 $r^{(i)} = 0$ 的错误输出构造纯净正样本集 $\mathcal{D}_{\text{sft}}$，第 8 行在 $\mathcal{D}_{\text{sft}}$ 上执行 SFT 负对数似然梯度下降；下方代码块展示了 `vLLM` 采样时必设的 `min_tokens=4` 与 `n=G` 配置。

> [!note] 工程防坑延伸：为什么在 RFT / EI 与 RL 采样中给 `vLLM` 设置 `min_tokens=4` 能救命？
> 在基座模型（如 `OLMo-2-0425-1B` 或 `Qwen2.5-Math-1.5B`）刚开始零样本探索时，面对陌生提示词偶尔会在第 1 个 Token 就直接吐出停止符（`</answer>` 或 `<|endoftext|>`），导致截出的回答字符串为空（`len(y) == 0`，整行 `response_mask` 全为 `0`）。如果在按序列平均（`masked_loss.sum(dim=-1) / mask.sum(dim=-1)`）时未加 `.clamp(min=1)` 防护，一条长度为 `0` 的空回答就会立刻产生 `0.0 / 0.0 = NaN`，一次反向传播就让整张显卡上的模型权重彻底报废！除了代码层面的 `.clamp(min=1)`，在 `SamplingParams` 中设置 `min_tokens=4` 可以从源头杜绝空字符串轨迹。

![Expert Iteration 伪代码工程拆解与 min_tokens=4 防除零 NaN 保护机制](assets/A5-03-RL变体与OffPolicy实战/rft_vllm_min_tokens_nan_safeguard.png)

来源时间：[00:06:01–00:07:30](https://www.bilibili.com/video/BV1HrXnB8Evd?p=1&t=361) — 读图要点：页面下半部分总结了双卡 `vLLM + PyTorch` 跑 RFT/EI 的三大通关护栏——`min_tokens=4` 防止空生成导致长度除零出 `NaN`、`n=G` 利用 PagedAttention 一次前向并行吐出同题的 $G$ 条多样轨迹、以及 `max_grad_norm=1.0` 抑制自生成偏门样本引发的梯度尖峰。

现在回到官方 PDF 第 27–28 页 `Problem (think_about_rft)` 提出的灵魂拷问：当采用与 Dr. GRPO 相同的常数归一化因子 $Z$ 时，RFT 的目标函数梯度（式 35 求导）与 On-Policy Dr. GRPO 的策略梯度估计器（式 36）分别为：

$$
\hat{g}_{\text{RFT}} = \frac{1}{Z} \sum_{x} \sum_{j=1}^G \mathbb{1}\left\{r(y^{(j)} \mid x) = 1\right\} \nabla_\theta \log \pi_\theta(y^{(j)} \mid x)
$$

$$
\hat{g}_{\text{Dr.GRPO}} = \frac{1}{Z} \sum_{x} \sum_{j=1}^G \left(r(y^{(j)} \mid x) - \mu(x)\right) \nabla_\theta \log \pi_\theta(y^{(j)} \mid x)
$$

式中各符号含义与量纲如下：
- $y^{(1)}, \dots, y^{(G)} \stackrel{\text{i.i.d.}}{\sim} \pi_\theta(\cdot \mid x)$：在当前策略下针对问题 $x$ 独立同分布采样的 $G$ 条完整回答；
- $\mathbb{1}\{r(y^{(j)} \mid x) = 1\}$：正确回答指示函数，无量纲（答对为 $1$，答错为 $0$）；
- $\mu(x) = \frac{1}{G} \sum_{k=1}^G r(y^{(k)} \mid x)$：问题 $x$ 对应组内 $G$ 条回答的样本平均奖励，无量纲。

**严格数学推导一：两者的期望相同吗？（破除“RFT 不是策略梯度”的常见迷思！）**

许多初学者误以为“RFT 只训正样本、完全不管负样本，所以它的期望梯度是有偏的”。让我们动手做三行严密代数推导！
在**二值奖励** $r(y \mid x) \in \{0, 1\}$ 假设下，指示函数与奖励函数本身完全恒等：

$$
\mathbb{1}\left\{r(y^{(j)} \mid x) = 1\right\} \equiv r(y^{(j)} \mid x)
$$

把这一恒等式代回 $\hat{g}_{\text{RFT}}$，你会震惊地发现：**二值奖励下的 RFT 梯度，逐字逐句就是最原始的无基线 REINFORCE 策略梯度估计器！** 记单道题 $x$ 在当前策略下的真实通过率（期望奖励）为 $\eta(x) = \mathbb{E}_{y\sim\pi_\theta}[r(y\mid x)]$，由对数导数恒等式 $\nabla_\theta \eta(x) = \mathbb{E}_{y\sim\pi_\theta}[r(y\mid x)\nabla_\theta \log \pi_\theta(y\mid x)]$，RFT 估计器在单题组采样上的精确数学期望为：

$$
\mathbb{E}_{y^{(1:G)} \sim \pi_\theta}\left[\sum_{j=1}^G \mathbb{1}\left\{r(y^{(j)} \mid x) = 1\right\} \nabla_\theta \log \pi_\theta(y^{(j)} \mid x)\right] = G \cdot \nabla_\theta \eta(x)
$$

接下来算 **Dr. GRPO** 在**有限组大小 $G$** 下的精确数学期望！这里藏着一个极精妙的细节：由于样本均值 $\mu(x) = \frac{1}{G} \sum_{k=1}^G r(y^{(k)} \mid x)$ 中**包含了第 $j$ 条样本自身的奖励 $\frac{1}{G} r(y^{(j)} \mid x)$**，不能直接把 $\mu(x)$ 当作与 $y^{(j)}$ 独立的常数提出来，而必须拆分为“自身项 $k=j$”与“其余 $G-1$ 条独立样本项 $k \neq j$”：

$$
r(y^{(j)} \mid x) - \mu(x) = \left(1 - \frac{1}{G}\right) r(y^{(j)} \mid x) - \frac{1}{G} \sum_{k \neq j} r(y^{(k)} \mid x)
$$

对上式乘以得分函数 $s_j = \nabla_\theta \log \pi_\theta(y^{(j)} \mid x)$ 求期望：对于所有 $k \neq j$，由于 $y^{(k)}$ 与 $y^{(j)}$ 独立采样，且得分函数的期望恒为零 $\mathbb{E}_{y^{(j)}}[\nabla_\theta \log \pi_\theta(y^{(j)} \mid x)] = \nabla_\theta \sum_y \pi_\theta(y\mid x) = \nabla_\theta 1 = 0$，交叉项期望严格清零：

$$
\mathbb{E}\left[r(y^{(k)} \mid x) \nabla_\theta \log \pi_\theta(y^{(j)} \mid x)\right] = \mathbb{E}\left[r(y^{(k)} \mid x)\right] \cdot \underbrace{\mathbb{E}\left[\nabla_\theta \log \pi_\theta(y^{(j)} \mid x)\right]}_{=\,0} = 0 \quad (\forall k \neq j)
$$

唯独 $k = j$ 的自身扣减项留存下来，使单条样本的期望变为 $\left(1 - \frac{1}{G}\right) \nabla_\theta \eta(x)$！对组内 $G$ 条样本与批内所有问题 $x$ 求和，立即得到两者的精确期望关系：

$$
\mathbb{E}\left[\hat{g}_{\text{RFT}}\right] = \frac{G}{Z} \sum_{x} \nabla_\theta \eta(x), \qquad \mathbb{E}\left[\hat{g}_{\text{Dr.GRPO}}\right] = \frac{G - 1}{G} \cdot \frac{G}{Z} \sum_{x} \nabla_\theta \eta(x) = \frac{G - 1}{G} \, \mathbb{E}\left[\hat{g}_{\text{RFT}}\right]
$$

![二值奖励下 RFT 与 Dr. GRPO 的期望精确推导（相差有限样本自身基线因子 (G-1)/G）](assets/A5-03-RL变体与OffPolicy实战/rft_vs_drgrpo_expectation_derivation.png)

来源时间：[00:02:54–00:03:15](https://www.bilibili.com/video/BV1gsxm6QE3s?p=16&t=174) — 读图要点：板书中央式 `(16)` 严格证明了当 $\mu_i$ 包含自身样本时，Dr. GRPO 的期望仅比 RFT（无基线 REINFORCE）多乘了一个与题目 $x$ 和参数 $\theta$ 完全无关的全局常数因子 $\frac{G-1}{G}$（在 $G=8$ 时仅相差 `12.5%`，且当 $G \to \infty$ 或改用留一法均值 $\mu_{-j}$ 时两者期望 100% 恒等）。这证明两者在期望意义下优化的是**完全相同的无偏期望奖励目标 $J_\theta$**！

**严格数学推导二：既然期望方向完全一致，为什么两者实战表现天差地别？（方差与每题梯度预算分配曲线）**

既然期望方向一模一样（常数因子 $\frac{7}{8}$ 在 AdamW 自适应二阶矩归一化下甚至连步长都不会改变！），两者的真正分野全部集中在**有限样本方差（Variance）**与**不同难度题目的单步梯度信号分配**上：

1. **方差对比（Dr. GRPO 方差更低，尤其在中高准确率区）**：
   减去基线 $\mu$ 的核心作用正是控制变量降方差（Control Variate）。考虑极端例子：某道简单题当前模型已经十拿九稳（$\eta(x) = 0.99$），采样 $G = 8$ 条全部答对（$r_1 = \dots = r_8 = 1, \mu = 1$）。
   - **Dr. GRPO** 算出所有样本的优势均为 $r_j - \mu = 0$，梯度恒为 $0$，**采样方差为 $0$**！
   - **RFT** 却对这 8 条特定随机采样的正确轨迹赋予权重 $+1$，算出 $\frac{1}{Z}\sum_{j=1}^8 \nabla_\theta \log \pi_\theta(y^{(j)}\mid x)$。虽然这个随机向量对所有可能轨迹求期望近似为 $\nabla_\theta \eta(x) \approx 0$，但在单次有限采样 $G=8$ 下，这 8 条具体措辞的得分函数之和绝不为零！模型会用剧烈的随机梯度去强行拟合这 8 条特定表达，导致策略熵急剧坍缩、长度失控，这正是无基线 REINFORCE 的高方差灾难。

2. **组内优势绝对值之和 $\sum_{j=1}^G |A_j|$：直线斜坡 vs 开口向下抛物线**：
   设一组 $G$ 条回答中恰好答对了 $n_c \in \{0, 1, \dots, G\}$ 条（组均值 $\mu = \frac{n_c}{G}$），我们计算这一组样本对梯度贡献的**总权重幅值** $S(n_c) = \sum_{j=1}^G |A_j|$：
   - **RFT**：$n_c$ 条正解优势为 $1$，其余 $G - n_c$ 条错解优势为 $0$，总信号强度是单调递增的**线性斜坡**：
     $$
     S_{\text{RFT}}(n_c) = \sum_{j=1}^G r_j = n_c
     $$
   - **Dr. GRPO**：$n_c$ 条正解优势为 $1 - \frac{n_c}{G} = \frac{G - n_c}{G}$，$G - n_c$ 条错解优势绝对值为 $|0 - \frac{n_c}{G}| = \frac{n_c}{G}$（一半正向推力拉高正解，一半等大反向推力压低错解！），总信号强度是对称的**开口向下二次抛物线**：
     $$
     S_{\text{Dr.GRPO}}(n_c) = n_c \cdot \frac{G - n_c}{G} + (G - n_c) \cdot \frac{n_c}{G} = \frac{2 n_c (G - n_c)}{G}
     $$

![组大小 G=8 下 RFT 线性斜坡与 Dr. GRPO 二次抛物线的梯度信号分配对比](assets/A5-03-RL变体与OffPolicy实战/rft_vs_drgrpo_abs_advantage_sum_parabola.png)

来源时间：[00:05:25–00:06:55](https://www.bilibili.com/video/BV1gsxm6QE3s?p=16&t=325) — 读图要点：横轴为组内答对条数 $n_c \in [0, 8]$，纵轴为整组优势绝对值之和 $\sum_j |A_j|$。Dr. GRPO（黑线）在 $n_c = 4$（`50%` 答对率的黄金能力边界中等题）处达到峰值 `4.0`，并在已彻底学会的简单题（$n_c = 8$）上自动归零；而 RFT（绿线）一路线性飙升至 `8.0`，把绝大部分算力与梯度预算浪费在了 $n_c \in \{6, 7, 8\}$ 的简单题上！

#### 2. 题面交付要求（`Problem: think_about_rft`，2 pts）与高频踩坑清单

> [!warning] 作答 `think_about_rft` 最易踩中的 3 个理论陷阱
> 1. **误判 RFT 与 Dr. GRPO 期望不同（或漏掉有限 $G$ 的 $\frac{G-1}{G}$ 系数）**：若误以为“不罚负样本就不是策略梯度”，会直接丢掉第一问的核心分数！概率归一性 $\sum_y \pi_\theta(y\mid x) = 1$ 决定了抬升 $r=1$ 轨迹的概率密度必然隐式挤占 $r=0$ 轨迹的概率总和，因此 $\mathbb{1}\{r=1\}\nabla_\theta \log \pi_\theta$ 本身就是无偏的 REINFORCE 梯度；同时精准指出有限 $G$ 下 Dr. GRPO 因组均值包含自身而带有常数缩放 $\frac{G-1}{G}$（$G\to\infty$ 时完全相等），能让批改助教眼前一亮。
> 2. **只说“Dr. GRPO 永远更好”，答不出何时该选 RFT**：别忘了算力账单！当面对极难任务（初期 $\eta(x) \ll 1$，例如 90% 的组全错、偶尔某组只对 1 条）时，$\mu \approx 0$，RFT 与 Dr. GRPO 的正样本梯度几乎接近，但 **RFT 完全不需要对那 95% 的 $r=0$ 错误回答做 Transformer 前向与反向传播**！省下的数倍算力可以换取更大的采样量或更多训练步数。此外在离线数据过滤（无在线环境）或专门想把偏简单题的一致性从 `6/8` 推向 `8/8` 时，RFT 也非常实用。
> 3. **忽略负样本反向推力对格式与长度的约束作用**：在有限样本下，当某题 $n_c = 1$ 时，RFT 只拉高那 1 条正解，不管其余 7 条错解为什么错；而 Dr. GRPO 会同时对那 7 条错解（如漏写 `</answer>` 或超长胡言乱语）施加 $-\frac{1}{8}$ 的显式负向梯度，能更快消除格式违规与冗余废话。

> [!tip]- 卡壳点我：`Problem (think_about_rft)` 书面作答构思提示
> 依次回答题面三个子问题：
> 1. **期望是否相同（Expectation）**：利用二值奖励 $\mathbb{1}\{r=1\} = r$ 指出 RFT 即无基线 REINFORCE，期望为 $\frac{G}{Z}\sum_x \nabla_\theta \eta(x)$；Dr. GRPO 因 $\mu = \frac{1}{G}\sum_k r_k$ 含自身第 $j$ 项，有限 $G$ 下期望为 $\frac{G-1}{G} \mathbb{E}[\hat{g}_{\text{RFT}}]$（仅差常数标量因子 $\frac{G-1}{G}$，期望梯度方向完全一致，且 $G\to\infty$ 时渐近相等）。
> 2. **谁的方差更低（Variance）**：Dr. GRPO 方差显著更低。组均值 $\mu$ 充当了问题相关的控制变量基线（尤其当 $\eta(x) \to 1$ 时，$r - \mu \to 0$ 使已掌握简单题的梯度方差趋零，而 RFT 仍输出大模长随机得分函数之和）。
> 3. **各自偏好的场景（Situations to prefer one or the other）**：当初期准确率极低（$\eta \ll 1$）需要跳过大量 $r=0$ 样本节省反向传播算力、做离线轨迹蒸馏、或专门打磨高通过率题目的稳定性时偏好 RFT；当题库难度混合（如 GSM8K）、需要显式负梯度惩罚格式错误与冗长错解、并希望把更新预算聚焦在中等难度边界题（$n_c \approx G/2$）而非已掌握简单题（$n_c = G$）时偏好 Dr. GRPO。

> [!example]- 对照点我：`Problem (think_about_rft)` 满分参考解答（中英双语可直接核对）
> **中文标准参考解答**：
> 1. **期望对比**：在二值奖励 $r(y\mid x) \in \{0, 1\}$ 下，$\mathbb{1}\{r(y\mid x)=1\} = r(y\mid x)$，故 RFT 梯度在代数上等价于无基线的原始 REINFORCE 估计器，其期望为 $\mathbb{E}[\hat{g}_{\text{RFT}}] = \frac{G}{Z}\sum_x \nabla_\theta \mathbb{E}_{y\sim\pi_\theta}[r(y\mid x)]$。对于 Dr. GRPO，由于组均值 $\mu = \frac{1}{G}\sum_{k=1}^G r(y^{(k)}\mid x)$ 包含了样本 $j$ 自身（占 $\frac{1}{G} r(y^{(j)}\mid x)$），而其余 $k \neq j$ 项因独立性满足 $\mathbb{E}[r_k \nabla_\theta \log \pi_\theta(y^{(j)}\mid x)] = 0$，其在有限 $G$ 下的期望为 $\mathbb{E}[\hat{g}_{\text{Dr.GRPO}}] = \frac{G-1}{G}\mathbb{E}[\hat{g}_{\text{RFT}}]$。两者仅相差一个与参数和题目无关的全局常数因子 $\frac{G-1}{G}$（当 $G\to\infty$ 时期望严格相等），因此它们具有相同的无偏期望优化方向。
> 2. **方差对比**：**Dr. GRPO 的方差更低**。减去组均值基线 $\mu$ 充当了高效的控制变量；特别地，当某题已接近掌握（$\eta(x) \to 1$，如组内 8 条全对）时，Dr. GRPO 的优势 $r - \mu = 0$，梯度与采样方差直接归零，而 RFT 仍对全部 8 条正样本累加 $\nabla_\theta \log \pi_\theta(y^{(j)}\mid x)$，注入巨大的有限样本方差。
> 3. **适用场景权衡**：在训练冷启动或极高难度题库（$\eta(x) \ll 1$）中，RFT 无需对占绝大多数的 $r=0$ 错解做模型前向与反向传播，计算吞吐极高（或用于纯离线高质量轨迹微调）；但在常规混合难度 RL 训练（如 GSM8K）及训练中后期，**Dr. GRPO 显著更优**——它的组内信号强度 $\frac{2n_c(G-n_c)}{G}$ 自动聚焦于答对一半的黄金中等题、在全对简单题上自动停更，并通过负优势显式压制格式错误与冗长废话。
>
> **English Deliverable Reference**:
> For binary rewards $r \in \{0,1\}$, $\mathbb{1}\{r(y\mid x)=1\} = r(y\mid x)$, so RFT is exactly the vanilla no-baseline REINFORCE policy gradient with expectation $\mathbb{E}[\hat{g}_{\text{RFT}}] = \frac{G}{Z}\sum_x \nabla_\theta \mathbb{E}_{y\sim\pi_\theta}[r(y\mid x)]$. Because Dr. GRPO's group mean $\mu = \frac{1}{G}\sum_{k=1}^G r(y^{(k)}\mid x)$ includes the $j$-th rollout itself (while cross terms $k\neq j$ vanish in expectation), its finite-$G$ expectation is $\mathbb{E}[\hat{g}_{\text{Dr.GRPO}}] = \frac{G-1}{G}\mathbb{E}[\hat{g}_{\text{RFT}}]$—identical in direction up to the constant scalar $\frac{G-1}{G}$, and exactly equal as $G\to\infty$. **Dr. GRPO has lower variance** because subtracting $\mu$ acts as a prompt-specific control variate: on nearly mastered prompts ($\eta(x)\to 1$), $r-\mu \approx 0$ eliminates noisy updates, whereas RFT continues summing all $G$ positive score functions (spending $\sum_j |A_j| = n_c$ gradient weight on already-solved prompts versus Dr. GRPO's $\frac{2n_c(G-n_c)}{G}$ which peaks at medium difficulty $n_c = G/2$). RFT is preferable when pass rates are extremely low ($\eta \ll 1$, where skipping forward/backward passes on $r=0$ rollouts saves massive compute) or in offline filtering settings, whereas Dr. GRPO is preferable on mixed-difficulty tasks and mid-to-late training where variance reduction, active negative penalties on format/rambling errors, and automatic zeroing on mastered prompts are crucial.

### 本章小结

- **长度归一化去偏（Dr. GRPO）**：序列长度归一化虽能稳定不同长度样本的损失尺度，但按 $\frac{1}{\operatorname{len}(y)}$ 摊薄负优势惩罚会诱使错误回答无限注水膨胀；常数归一化 $Z = BGL$ 还原了轨迹级对数概率导数的无偏求和结构，且在微批次梯度累积中直接求和除以全局 $Z$ 即可保持梯度恒等（切勿重复乘以微批次比例因子）。
- **基线去留（RFT vs Dr. GRPO）**：二值奖励下 RFT 本质上就是无基线 REINFORCE，与 Dr. GRPO 拥有完全一致的期望梯度方向（有限 $G$ 下仅差常数 $\frac{G-1}{G}$），但缺少均值基线令 RFT 方差更高且将梯度预算线性倾泻在已学会的高正确率简单题上。
- **下一章悬念**：Dr. GRPO 虽然做到了对所有题目不偏不倚（$w(x) = 1$），但随着训练进入深水区，占题库少数的硬骨头难题因为通过率 $\eta(x)$ 极低，自然产生的梯度微乎其微。我们能否通过改变**优势分母**，主动把梯度聚光灯打向那些低通过率难题？这正是 2026 前沿算法 **MaxRL** 的登场时刻。

---

## 二、2026 前沿 MaxRL 最大似然强化学习、零优势序列剪枝与五大 On-Policy 算法实证交锋（Section 5.3–5.4）

### 2.1 三种优势归一化诱导的题目难度重加权严格推导：`Problem (derive_difficulty_reweightings)`（6 分）

#### 1. 问题动机：从“除标准差”到“除组均值”，MaxRL 究竟在优化什么目标？

在 2026 年 2 月发表的前沿工作 **MaxRL（Maximum Likelihood Reinforcement Learning，F. Tajwar et al., Feb 2026）** 中，CMU 与 Stanford 研究团队提出了一个只改一行分母却极具数学美感的策略梯度估计器（官方 PDF 第 28 页式 37）：不用 GRPO 的组内标准差 $\operatorname{std}_i$，也不用 Dr. GRPO 的常数 $1$，而是**用该题目的组内平均奖励 $\mu_i$ 来归一化优势**：

$$
\hat{g}_{\text{MaxRL}} = \frac{1}{Z} \sum_{i=1}^B \sum_{j=1}^G \sum_{t=1}^{\operatorname{len}(y^{(i,j)})} \frac{r(y^{(i,j)} \mid x^{(i)}) - \mu_i}{\mu_i} \nabla_\theta \log \pi_\theta\left(y_t^{(i,j)} \mid x^{(i)}, y_{<t}^{(i,j)}\right)
$$

式中各新增与复用符号定义如下：
- $\mu_i = \frac{1}{G} \sum_{j=1}^G r(y^{(i,j)} \mid x^{(i)})$：第 $i$ 道题目在组采样下的平均得分（经验答对率），无量纲；
- $Z$：固定常数归一化因子（注：MaxRL 原论文除以当前 Batch 内的动态总 Token 数 $\sum_{i=1}^B \sum_{j=1}^G \operatorname{len}(y^{(i,j)})$；为了执行严格的**单变量受控消融**，CS336 2026 题面将其统一固定为与 Dr. GRPO 一致的常数 $Z = BGL$，从而纯粹剥离出“除以 $\mu_i$ vs 除以 $\operatorname{std}_i$ vs 不除”的数学效应）。

为什么除以平均奖励 $\mu_i$ 值得专门命名为“最大似然强化学习（Maximum Likelihood RL）”？直觉上，一道难题的答对率 $\mu_i$ 远低于简单题（例如难题 8 条只对 1 条，$\mu_i = 0.125$；简单题 8 条对 7 条，$\mu_i = 0.875$），在分母上除以 $\mu_i$ 会自动给低通过率难题赋予成倍放大的学习步长。

官方题面 `Problem (derive_difficulty_reweightings)`（足足占 **6 分**，是整份作业分值最高的纯理论推导题！）要求我们把这层直觉严格形式化：定义带题目难度重加权的代理期望奖励目标 $J_{\theta, w}$（官方 PDF 式 38 & 式 40）：

$$
J_{\theta, w} = \mathbb{E}_{x \sim \rho}\left[w\left(x, \operatorname{stopgrad}(\pi_\theta)\right) \mathbb{E}_{y \sim \pi_\theta}[r(y \mid x)]\right]
$$

对其关于策略参数 $\theta$ 求梯度，由于提示词分布 $\rho$ 与 $\theta$ 无关，且 $\operatorname{stopgrad}$ 表明求导时不穿过权重函数 $w$，代理目标的真实梯度为：

$$
\nabla_\theta J_{\theta, w} = \mathbb{E}_{x \sim \rho}\left[w\left(x, \operatorname{stopgrad}(\pi_\theta)\right) \nabla_\theta \mathbb{E}_{y \sim \pi_\theta}[r(y \mid x)]\right] = \mathbb{E}_{x \sim \rho}\left[w(x) \nabla_\theta \eta(x)\right]
$$

式中各符号含义与量纲如下：
- $\rho$：训练集上的问题（Prompt）分布；
- $\eta(x) = \mathbb{E}_{y \sim \pi_\theta}[r(y \mid x)]$：当前策略 $\pi_\theta$ 在题目 $x$ 上的真实期望奖励（二值奖励 $r \in \{0, 1\}$ 下即真实通过率，取值范围 $[0, 1]$，无量纲）；
- $w(x, \operatorname{stopgrad}(\pi_\theta))$（简记为 $w(x)$）：仅依赖于题目 $x$ 在当前策略下统计难度（如 $\eta(x)$）且不参与反向求导的隐式题目权重，无量纲。

#### 2. 渐近极限 $Z = G, G \to \infty$ 下的统一破题钥匙与最大似然惊喜发现

在令常数归一化因子 $Z = G$ 并取组大小 $G \to \infty$ 时，三种估计器内部都有经验统计量 $\mu = \frac{1}{G}\sum_{j=1}^G r(y^{(j)}\mid x)$ 与 $\operatorname{std}$。让我们先把大数定律（Law of Large Numbers）下的两条基础收敛引理摆在桌面上：

1. **伯努利奖励的总体均值与总体标准差引理**：
   固定问题 $x$，由于每次采样 $y^{(j)} \stackrel{\text{i.i.d.}}{\sim} \pi_\theta(\cdot \mid x)$ 且二值奖励 $r(y^{(j)} \mid x) \in \{0, 1\}$，随机变量 $R_j = r(y^{(j)} \mid x)$ 服从参数为 $\eta(x)$ 的伯努利分布 $\operatorname{Bernoulli}(\eta(x))$（满足 $R_j^2 \equiv R_j$！）。当 $G \to \infty$ 时，依强大数定律与连续映射定理，组内样本均值 $\mu$ 与样本标准差 $\operatorname{std}$ 几乎必然收敛于对应的总体统计量：
   $$
   \mu = \frac{1}{G} \sum_{j=1}^G r(y^{(j)} \mid x) \xrightarrow{G \to \infty} \eta(x), \qquad \operatorname{std} \xrightarrow{G \to \infty} \sqrt{\mathbb{E}[R^2 \mid x] - (\mathbb{E}[R \mid x])^2} = \sqrt{\eta(x)\left(1 - \eta(x)\right)}
   $$
2. **中心化得分函数均值的收敛引理**：
   同样当 $Z = G$ 且 $G \to \infty$ 时，第一章式 `(16)` 中的有限样本因子 $\frac{G-1}{G} \to 1$，组内经验策略梯度算子依大数定律收敛于单题真实策略梯度：
   $$
   \frac{1}{G} \sum_{j=1}^G \left(r(y^{(j)} \mid x) - \mu\right) \nabla_\theta \log \pi_\theta(y^{(j)} \mid x) \xrightarrow{G \to \infty} \mathbb{E}_{y \sim \pi_\theta}\left[\left(r(y \mid x) - \eta(x)\right)\nabla_\theta \log \pi_\theta(y \mid x)\right] = \nabla_\theta \eta(x)
   $$

把这两条引理相除，三种算法隐式优化的难度权重 $w(x)$ 便如水晶般通透地水落石出：
- **(a) Dr. GRPO**：分母为 $1$，极限直接为 $\mathbb{E}_{x\sim\rho}[1 \cdot \nabla_\theta \eta(x)]$，故 **$w_{\text{Dr.GRPO}}(x) = 1$**；
- **(b) 常数归一化 GRPO（除 `std`）**：当 $0 < \eta(x) < 1$ 时，分母收敛于 $\sqrt{\eta(x)(1-\eta(x))}$，提至内层期望之外即得 **$w_{\text{GRPO}}(x) = \frac{1}{\sqrt{\eta(x)(1 - \eta(x))}}$**；
- **(c) MaxRL（除 `mean`）**：当 $\eta(x) > 0$ 时，分母收敛于 $\eta(x)$，提至内层期望之外即得 **$w_{\text{MaxRL}}(x) = \frac{1}{\eta(x)}$**！

![GRPO 与 MaxRL 在 G 趋于无穷时的渐近重加权函数 w(x) 完整板书推导](assets/A5-03-RL变体与OffPolicy实战/maxrl_difficulty_reweighting_asymptotic_derivation.png)

来源时间：[00:05:40–00:06:22](https://www.bilibili.com/video/BV1gsxm6QE3s?p=17&t=340) — 读图要点：式 `(b.3)–(b.4)` 展示了当 $G\to\infty$ 时，$\frac{G-1}{G} \to 1$ 且分母 $\operatorname{std}_i \to \sqrt{\eta(x)(1-\eta(x))}$，使常数版 GRPO 等价于乘上对称发散的权重 $w(x) = \frac{1}{\sqrt{\eta(x)(1-\eta(x))}}$；式 `(c.1)–(c.3)` 展示了 MaxRL 将分母换成 $\mu_i \to \eta(x)$ 后，精确导出随答对率单调反比放大的难度权重 $w(x) = \frac{1}{\eta(x)}$。

> [!important] 补充推导：为什么 $w(x) = \frac{1}{\eta(x)}$ 恰恰叫作“最大似然强化学习（MaxRL）”？
> 把刚刚推出来的 $w_{\text{MaxRL}}(x) = \frac{1}{\operatorname{stopgrad}(\eta(x))}$ 代回代理目标梯度 $\nabla_\theta J_{\theta, w}$，利用复合对数求导法则 $\frac{\nabla_\theta \eta(x)}{\eta(x)} = \nabla_\theta \log \eta(x)$，奇迹发生了：
>
> $$
> \nabla_\theta J_{\theta, w_{\text{MaxRL}}} = \mathbb{E}_{x \sim \rho}\left[\frac{1}{\operatorname{stopgrad}(\eta(x))} \nabla_\theta \eta(x)\right] = \nabla_\theta \mathbb{E}_{x \sim \rho}\left[\log \eta(x)\right] = \nabla_\theta \mathbb{E}_{x \sim \rho}\left[\log \mathbb{E}_{y \sim \pi_\theta}[r(y \mid x)]\right]
> $$
>
> 看清这个式子的物理本质了吗？！
> - **标准无偏 RL（Dr. GRPO）** 最大化的是所有题目成功概率的**算术平均** $\mathbb{E}_{x\sim\rho}[\eta(x)]$：把一道 `90%` 通过率的简单题提升到 `95%`，与把一道 `1%` 通过率的奥数难题提升到 `6%`，在目标函数里贡献完全相同的 `+0.05` 收益，因此模型极易放弃梯度的荒漠区（低通过率难题）。
> - **MaxRL** 最大化的是每道题**“采样出正确答案这一成功事件的对数似然（Log-Likelihood）”** $\mathbb{E}_{x\sim\rho}[\log P_\theta(\text{correct} \mid x)]$（等价于最大化各题通过率的**几何平均**）！把 `1%` 的难题提升到 `6%` 会带来 $\ln(0.06/0.01) \approx \mathbf{+1.79}$ 的巨额对数似然增益，而把 `90%` 的简单题提升到 `95%` 仅带来 $\ln(0.95/0.90) \approx \mathbf{+0.054}$ 的微弱增益——这与监督学习必须优化交叉熵 $-\log p$ 而非线性概率 $-p$ 是完全同源的第一性原理！

#### 3. 高频踩坑自检清单

> [!warning] 推导 `derive_difficulty_reweightings` 最易被扣分的 3 处数学漏洞
> 1. **在 (b) 小问忘记利用二值奖励性质 $r^2 = r$ 化简标准差**：题面明确写明 *"where $r(y \mid x)$ denotes whether $y$ is a correct response to $x$"*（即二值奖励 $r \in \{0, 1\}$）。若只停留在抽象符号 $\operatorname{std}(r \mid x)$ 而不化简出显式函数 $\frac{1}{\sqrt{\eta(x)(1-\eta(x))}}$（其中 $\eta(x) = \mathbb{E}_{y\sim\pi_\theta}[r(y\mid x)]$），无法揭示下一题在 $\eta \to 0$ 与 $\eta \to 1$ 两端发散的几何形态！
> 2. **把 `stopgrad` 弄丢，误以为需要对 $w(x)$ 本身求梯度**：如果直接对 $\frac{1}{\eta(x)} \cdot \eta(x) \equiv 1$ 不加 `stopgrad` 求导，梯度会变成 $\nabla_\theta 1 = 0$！推导时必须指明 $w(x, \operatorname{stopgrad}(\pi_\theta))$ 在求导算子 $\nabla_\theta$ 下被视作不依赖优化变量的常数权重系数，才能严格对齐题面式 (40)。
> 3. **漏掉边界支撑集说明（$0 < \eta(x) < 1$）**：严谨的数学表述应顺带注明当 $\eta(x) \in \{0, 1\}$ 时，分子 $(r - \mu)$ 恒为 $0$（在实际代码中分母加了 $\varepsilon_{\text{adv}}$，整项梯度严格为 $0$），上述重加权表达式定义在存在非退化奖励方差的题目支撑集 $\eta(x) \in (0, 1)$ 上。

> [!tip]- 卡壳点我：`Problem (derive_difficulty_reweightings)` (a)(b)(c) 三问分步推导提示
> 1. **统一符号与目标式变形**：先定义单题通过率 $\eta(x) \triangleq \mathbb{E}_{y\sim\pi_\theta}[r(y\mid x)]$。由于题面式 (40) 中 $w$ 带有 $\operatorname{stopgrad}$ 且外层 $\rho$ 与 $\theta$ 无关，先把目标式化为 $\nabla_\theta J_{\theta, w} = \mathbb{E}_{x\sim\rho}[w(x)\nabla_\theta \eta(x)]$，其中 $\nabla_\theta \eta(x) = \mathbb{E}_{y\sim\pi_\theta}[r(y\mid x)\nabla_\theta \log \pi_\theta(y\mid x)] = \mathbb{E}_{y\sim\pi_\theta}[(r(y\mid x) - \eta(x))\nabla_\theta \log \pi_\theta(y\mid x)]$。
> 2. **求 (a) Dr. GRPO**：代入 $Z = G$，利用独立采样下 $\mathbb{E}[\frac{1}{G}\sum_{j=1}^G (r(y^{(j)}\mid x) - \mu)\nabla_\theta \log \pi_\theta(y^{(j)}\mid x)] = \frac{G-1}{G}\nabla_\theta \eta(x)$，取极限 $G \to \infty$ 得 $\nabla_\theta \eta(x)$，比对系数得 $w(x) = 1$。
> 3. **求 (b) GRPO 与 (c) MaxRL**：固定 $x$，当 $G \to \infty$ 时由大数定律有 $\mu \xrightarrow{p} \eta(x)$ 且二值奖励下 $\operatorname{std} \xrightarrow{p} \sqrt{\eta(x)(1-\eta(x))}$。利用 Slutsky 定理（或大数定律连续映射）将收敛到确定性函数（仅依赖 $x$ 和当前固定的 $\pi_\theta$）的分母移出 $y$ 的求和号，立刻与 (a) 的极限拼出 $w(x) = [\eta(x)(1-\eta(x))]^{-1/2}$ 与 $w(x) = [\eta(x)]^{-1}$。

> [!example]- 对照点我：`Problem (derive_difficulty_reweightings)` 6 分完整严谨推导解答
> 记当前策略 $\pi_\theta$ 在提示词 $x$ 上的期望奖励（二值正确率）为 $\eta(x) \triangleq \mathbb{E}_{y \sim \pi_\theta}[r(y \mid x)] \in [0, 1]$。在代理目标式 (40) 中，因问题分布 $\rho$ 不依赖 $\theta$ 且权重 $w(x, \operatorname{stopgrad}(\pi_\theta))$ 被阻断梯度，交换梯度与外层期望得：
>
> $$
> \nabla_\theta J_{\theta, w} = \mathbb{E}_{x \sim \rho}\left[w\left(x, \operatorname{stopgrad}(\pi_\theta)\right) \nabla_\theta \eta(x)\right]
> $$
>
> 其中由对数导数技巧及基线零期望性质 $\mathbb{E}_{y\sim\pi_\theta}[\eta(x)\nabla_\theta \log \pi_\theta(y\mid x)] = 0$，有 $\nabla_\theta \eta(x) = \mathbb{E}_{y\sim\pi_\theta}\left[(r(y\mid x) - \eta(x))\nabla_\theta \log \pi_\theta(y\mid x)\right]$。现令 $Z = G$ 并对三问分别取 $G \to \infty$：
>
> - **(a) Dr. GRPO 的重加权函数**：
>   $$
>   w_{\text{Dr.GRPO}}(x) = 1
>   $$
>   **证明**：对任意固定 $x$，当 $Z = G$ 时，由于 $y^{(1)}, \dots, y^{(G)} \stackrel{\text{i.i.d.}}{\sim} \pi_\theta(\cdot \mid x)$ 且 $\mu = \frac{1}{G}\sum_{k=1}^G r(y^{(k)}\mid x)$，对有限 $G$ 求条件期望有 $\mathbb{E}\left[\frac{1}{G}\sum_{j=1}^G (r(y^{(j)}\mid x) - \mu)\nabla_\theta \log \pi_\theta(y^{(j)}\mid x)\right] = \frac{G-1}{G}\nabla_\theta \eta(x)$（依强大数定律当 $G \to \infty$ 时样本均值亦几乎必然收敛于 $\mathbb{E}_{y\sim\pi_\theta}[(r(y\mid x)-\eta(x))\nabla_\theta \log \pi_\theta(y\mid x)] = \nabla_\theta \eta(x)$）。取 $G \to \infty$ 得 $\mathbb{E}_{x\sim\rho}[1 \cdot \nabla_\theta \eta(x)]$，与式 (40) 比对即得 $w(x) = 1$（即直接无偏优化原始期望奖励 $J_\theta$）。
>
> - **(b) 常数归一化 GRPO（除标准差 `std`）的重加权函数**（对 $0 < \eta(x) < 1$）：
>   $$
>   w_{\text{GRPO}}(x) = \frac{1}{\sqrt{\eta(x)\left(1 - \eta(x)\right)}} = \frac{1}{\sqrt{\mathbb{E}_{y \sim \pi_\theta}[r(y \mid x)]\left(1 - \mathbb{E}_{y \sim \pi_\theta}[r(y \mid x)]\right)}}
>   $$
>   **证明**：因 $r(y \mid x) \in \{0, 1\}$ 为伯努利随机变量，满足 $r^2 = r$，故单题奖励总体方差为 $\operatorname{Var}_{y\sim\pi_\theta}(r(y\mid x)) = \mathbb{E}[r^2 \mid x] - (\mathbb{E}[r \mid x])^2 = \eta(x)(1 - \eta(x))$。当 $G \to \infty$ 时，依大数定律样本标准差 $\operatorname{std} \xrightarrow{\text{a.s.}} \sqrt{\eta(x)(1-\eta(x))}$（仅依赖 $x$ 与当前策略的确定性标量），而分子部分 $\frac{1}{G}\sum_{j=1}^G (r(y^{(j)}\mid x) - \mu)\nabla_\theta \log \pi_\theta(y^{(j)}\mid x) \xrightarrow{\text{a.s.}} \nabla_\theta \eta(x)$。因此极限估计器为 $\mathbb{E}_{x\sim\rho}\left[\frac{1}{\sqrt{\eta(x)(1-\eta(x))}}\nabla_\theta \eta(x)\right]$，比对式 (40) 即得上式。
>
> - **(c) MaxRL（除组均值 `mean`）的重加权函数**（对 $\eta(x) > 0$）：
>   $$
>   w_{\text{MaxRL}}(x) = \frac{1}{\eta(x)} = \frac{1}{\mathbb{E}_{y \sim \pi_\theta}[r(y \mid x)]}
>   $$
>   **证明**：当 $Z = G$ 且 $G \to \infty$ 时，依大数定律分母组均值 $\mu = \frac{1}{G}\sum_{j=1}^G r(y^{(j)}\mid x) \xrightarrow{\text{a.s.}} \eta(x)$，分子经验平均同样收敛于 $\nabla_\theta \eta(x)$。故极限估计器收敛为 $\mathbb{E}_{x\sim\rho}\left[\frac{1}{\eta(x)}\nabla_\theta \eta(x)\right]$，与式 (40) 比对即得 $w(x) = \frac{1}{\eta(x)}$（注意该式进一步等价于优化每题成功概率的对数似然目标 $\nabla_\theta \mathbb{E}_{x\sim\rho}[\log \eta(x)]$）。

---

### 2.2 优势归一化优劣辨析与 MaxRL 代码落地：`Problem (think_about_advantage_normalization)` & `Problem (compute_group_normalized_rewards_maxrl)`（合计 2.5 分）

#### 1. 问题动机：三种难度权重曲线的几何对决与有限样本噪声放大

把 2.1 节推导出的三条重加权曲线 $w_{\text{Dr.GRPO}}(\eta) = 1$、$w_{\text{GRPO}}(\eta) = [\eta(1-\eta)]^{-1/2}$ 与 $w_{\text{MaxRL}}(\eta) = \eta^{-1}$ 画在同一坐标系 $\eta \in (0, 1)$ 上，三种优势归一化算法的脾性便一目了然：

![三种优势归一化诱导的题目难度重加权曲线对比（Dr. GRPO vs GRPO vs MaxRL）](assets/A5-03-RL变体与OffPolicy实战/three_advantage_normalizers_difficulty_weights_curve.png)

来源时间：[00:06:45–00:08:42](https://www.bilibili.com/video/BV1gsxm6QE3s?p=17&t=405) — 读图要点：横轴为当前策略在题目上的真实答对率 $\eta \in (0, 1)$（越靠左越难，越靠右越简单），纵轴为隐式题目权重 $w(\eta)$。黑线 Dr. GRPO 恒为 `1`；蓝线 GRPO 呈对称 U 型碗状，在 $\eta = 0.5$ 取最小值 `2`，向极难（$\eta \to 0$）与极易（$\eta \to 1$）两端同时急剧发散；橙线 MaxRL 呈单调递减双曲线，在简单题端收敛于 `1`，越往左（难题端）权重越高。

我们可以从**渐近难度分配**与**有限组大小（$G = 8$）下的噪声鲁棒性**两个视角做立体评判：

1. **不做优势归一化（`none` / Dr. GRPO，$w = 1$）**：
   - **优点**：完全无偏地优化平均准确率 $\mathbb{E}_x[\eta(x)]$；分母没有任何需要从 $G=8$ 个样本估计的随机量，因此**小样本方差最小、训练最稳健**。
   - **缺点**：虽然权重 $w = 1$ 平等对待每道题，但伯努利成功率的自然梯度幅值 $|\nabla_\theta \eta(x)|$ 本身近似正比于 $\eta(x)(1-\eta(x))$——这意味着极难题目（$\eta = 0.02$）产生的自然梯度只有中等题（$\eta = 0.5$）的约 $1/13$，在混合题库中难题的微弱信号容易被中易题淹没。
2. **除以组标准差（`std` / GRPO，$w = 1/\sqrt{\eta(1-\eta)}$）**：
   - **优点**：扮演了**自适应步长稳定器（Step-size Equalizer）**的角色——无论哪道非退化题，组内归一化后的优势方差恒为 $1$，使不同步之间的梯度范数保持平稳。
   - **缺点**：U 型曲线在两端同时发散在课程学习上很不合理！在**右端极易题**（如 $G=8$ 答对 $7$ 条，$\mu = 0.875, \operatorname{std} \approx 0.354$），模型其实早已掌握该题，除以极小的标准差却给那 1 条偶发失误和 7 条正解猛踩一脚大油门（白白消耗更新预算并引发过拟合）；在**左端极难题**（如 8 条里纯靠瞎蒙猜中 1 条数字对但推理过程胡说八道的伪正解），同样被放大约 $2.8$ 倍。
3. **除以组均值（`mean` / MaxRL，$w = 1/\eta$）**：
   - **优点**：修正了 GRPO 在右端简单题上的荒谬发散！随着题目被攻克（$\eta \to 1$），权重平滑回落到 $1$（且 $r - \mu \to 0$ 自然停更）；而在左端低通过率难题上赋予单调递增的权重 $1/\eta$，迫使模型持续攻坚能力边界之外的硬骨头。
   - **缺点（有限 $G=8$ 下的“蒙对样本独占梯度”风险！）**：让我们算一笔具体数字账！设组大小 $G = 8$，某道极难题模型根本不会推，只是瞎猫碰死耗子猜对了最后的数字（$1$ 对 $7$ 错，$\mu = 1/8 = 0.125$）：
     - 在 **Dr. GRPO** 下，这条猜对样本的优势为 $1 - 0.125 = \mathbf{+0.875}$；
     - 在 **GRPO (`std`)** 下，$\operatorname{std} = \sqrt{7/56} \approx 0.3536$，优势为 $0.875 / 0.3536 \approx \mathbf{+2.47}$；
     - 在 **MaxRL (`mean`)** 下，优势高达 $(1 - 0.125) / 0.125 = \mathbf{+7.00}$（足足是 Dr. GRPO 的 **8 倍**！若 $G = 64$ 且仅对 1 条，更会飙到 **+63.0**！）。
     如果这条孤立正样本的思维链过程存在逻辑谬误（Spurious CoT），MaxRL 的巨额步长会把错误推理套路狠狠刻进权重，导致梯度尖峰甚至训练震荡！因此 MaxRL 最适合**训练中后期（简单题已饱和、模型具备基础格式与推理素养后主攻难题，如 AIME 竞赛冲刺）**或配合较大的组大小 $G$ 与严格调小的学习率 / 梯度裁剪。

![支持全部三种优势归一化的 compute_group_normalized_rewards 源码实录](assets/A5-03-RL变体与OffPolicy实战/compute_group_normalized_rewards_all_variants_code.png)

来源时间：[00:08:51–00:09:05](https://www.bilibili.com/video/BV1gsxm6QE3s?p=17&t=531) — 读图要点：重点看第 `194–200` 行注释与代码——无论是 `"std"` 还是 `"mean"`，分母一律取自**未减去基线之前的原始分组奖励张量 `grouped`**（即 `grouped.mean(dim=-1, keepdim=True) + advantage_eps`），绝不能对已经减掉均值的 `advantages` 求均值！

#### 2. `adapters.py` 接线契约与集群验收命令

- **书面题**：`Problem (think_about_advantage_normalization)`（2 pts）要求讨论 `std`、`mean`、`none` 三种优势归一化的优缺点与适用场景。
- **代码题**：`Problem (compute_group_normalized_rewards_maxrl)`（0.5 pts）要求在 `compute_group_normalized_rewards` 中支持 `advantage_normalizer = "mean"`（分母加 `advantage_eps`），复用钩子 `adapters.run_compute_group_normalized_rewards`：

```bash
# 本地或集群节点秒级验收 MaxRL 组均值归一化（同时回归测试 grpo 与 drgrpo）
uv run pytest -k "compute_group_normalized_rewards"
```

#### 3. 高频踩坑自检清单

> [!warning] 实现与辨析 MaxRL 组归一化最易踩中的 3 个陷阱
> 1. **致命代码 Bug：对中心化后的 `advantages` 求均值做分母！** 如果你先写了 `advantages = grouped - grouped.mean(dim=-1, keepdim=True)`，随后在 `elif advantage_normalizer == "mean":` 里顺手写成 `advantages / (advantages.mean(dim=-1, keepdim=True) + advantage_eps)`，由于中心化后 `advantages.mean()` 恒为 **`0.0`**，分母就变成了 `0.0 + 1e-6 = 1e-6`，所有非零优势瞬间被乘上 $10^6$ 倍，单测当场爆炸！分母必须是原始奖励均值 `grouped.mean(dim=-1, keepdim=True) + advantage_eps`。
> 2. **全错组（$\mu_i = 0$）忘记加 `advantage_eps` 产生 `0.0 / 0.0 = NaN`**：当一组 8 条全错时，`grouped` 全为 `0`，分子 `grouped - group_mean` 为 `0.0`，分母 `group_mean` 也为 `0.0`。只有分母严格写成 `group_mean + advantage_eps`，才能算出干净的 `0.0 / 1e-6 = 0.0` 而非 `NaN`。
> 3. **书面分析漏掉“蒙对伪正解（Lucky Guess / Spurious CoT）噪声放大”**：分析 `mean` 与 `std` 在 $\eta \to 0$ 的弊端时，务必点明在结果导向二值验证（Outcome Reward）中，难题上极少数 $r=1$ 样本很可能是“推理过程错误但凑巧撞对最终数值”的噪声样本，过大的 $1/\mu_i$ 放大倍数会破坏思维链质量并加大梯度方差。

> [!tip]- 卡壳点我：`think_about_advantage_normalization` 与 `compute_group_normalized_rewards_maxrl` 提示
> 1. **书面回答三段式**：直接援引 2.1 节推得的等效权重 $w_{\text{none}}=1$、$w_{\text{std}}=[\eta(1-\eta)]^{-1/2}$、$w_{\text{mean}}=\eta^{-1}$，依次对比三者在**无偏性/步长稳定性**、**简单题算力浪费（$\eta \to 1$）**与**极难题伪正解噪声放大（$\eta \to 0$）**上的表现，并给出各自最匹配的训练阶段或题库分布。
> 2. **代码核对**：我们在 1.2 节给出的 `compute_group_normalized_rewards` 参考实现第 `28–29` 行已经预先写好了 `elif advantage_normalizer == "mean": advantages = advantages / (group_mean + advantage_eps)`（其中 `group_mean = grouped.mean(dim=-1, keepdim=True)`），无需改动一行即可同时通过 `_grpo`、`_drgrpo` 与 `_maxrl` 三个单元测试！

> [!example]- 对照点我：`Problem (think_about_advantage_normalization)` 满分参考解答与 MaxRL 数值手算核验
> **中文标准参考解答（`think_about_advantage_normalization`，2 pts）**：
> 由 2.1 节的渐近代理目标推导，三种优势归一化本质上对不同通过率 $\eta(x)$ 的题目施加了截然不同的隐式课程权重 $w(x)$：
> - **无优势归一化（`none` / Dr. GRPO，$w(x) = 1$）**：**优点**是严格无偏优化总体期望准确率 $\mathbb{E}_x[\eta(x)]$，且无需在小样本组（如 $G=8$）上估计随机分母，梯度方差最低、训练最稳定；**缺点**是低通过率难题的自然梯度幅值远小于中等题，后期难题提升较慢。适合难度分布均衡的数据集或探索初期。
> - **组标准差归一化（`std` / GRPO，$w(x) = \frac{1}{\sqrt{\eta(x)(1-\eta(x))}}$）**：**优点**是将每个非退化组的优势归一化为单位方差，起到自动梯度尺度均衡器的作用；**缺点**是 U 型权重在极易题（$\eta \to 1$）和极难题（$\eta \to 0$）两端同时发散——既在早已掌握的 `7/8` 简单题上浪费大步长更新，又在 `1/8` 极难题上过度放大偶发蒙对答案的采样噪声。适合需要快速稳定梯度量级、但对极端难易题比例不敏感的场景。
> - **组均值归一化（`mean` / MaxRL，$w(x) = \frac{1}{\eta(x)}$）**：**优点**是等价于最大化题目通过率的对数似然 $\mathbb{E}_x[\log \eta(x)]$，在简单题（$\eta \to 1$）上自动压低权重，同时单调重仓尚未攻克的低通过率难题；**缺点**是在有限组大小 $G$ 与极低通过率（$\eta \ll 1$）下，分母 $\mu_i$ 极小（如 $G=8$ 对 1 条时正优势高达 $+7.0$），会让少数“答案碰巧蒙对但推理过程错误”的噪声轨迹独占整步梯度，可能引发梯度爆炸或压制简单题初期的学习速度。因此 MaxRL 最适合**简单题已基本掌握、主攻长尾高难推理题（如竞赛数学冲刺）且配合较大组大小 $G$ 或精细学习率控制**的训练中后期。
>
> **English Deliverable Reference**:
> From our asymptotic derivation, `none` (Dr. GRPO), `std` (GRPO), and `mean` (MaxRL) induce prompt difficulty weights $w(\eta) = 1$, $w(\eta) = 1/\sqrt{\eta(1-\eta)}$, and $w(\eta) = 1/\eta$, respectively. Doing **no normalization (`none`)** is unbiased for $\mathbb{E}_x[\eta(x)]$ and avoids noisy small-$G$ denominator estimates (lowest variance), though very hard prompts naturally produce weak gradients; it excels on evenly distributed benchmarks or early training. **Std normalization (`std`)** stabilizes per-step update magnitudes across groups, but its U-shaped weight blows up at *both* $\eta \to 1$ (wasting large updates on already-mastered easy prompts) and $\eta \to 0$ (amplifying lucky guesses). **Mean normalization (`mean` / MaxRL)** optimizes log pass-rate $\mathbb{E}_x[\log \eta(x)]$, monotonically prioritizing hard unsolved prompts without over-weighting mastered easy ones; however, when $\eta$ and $G$ are small, a single lucky guess with flawed reasoning gets amplified by $(1-\mu)/\mu = G-1$, inflating variance and slowing early learning on easy prompts. Thus MaxRL shines in mid-to-late-stage training on hard reasoning benchmarks (where easy items are saturated and larger $G$ or tuned learning rates tame denominator noise).
>
> **MaxRL 代码核验（`compute_group_normalized_rewards_maxrl`）**：
> 代码已完整包含在 1.2 节 `compute_group_normalized_rewards` 中。以 `raw_rewards = tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])`（2 组、`group_size = 4`、`advantage_eps = 1e-6`）手算核验：
> - 第 1 组 `[1, 0, 0, 0]`：`group_mean = 0.25`，中心化分子 `[0.75, -0.25, -0.25, -0.25]`，除以 `0.25 + 1e-6` 得 **`[+2.999988, -0.999996, -0.999996, -0.999996]`**（正样本优势接近 $G - 1 = +3.0$，负样本优势接近 $-1.0$）；
> - 第 2 组 `[0, 0, 0, 0]`：`group_mean = 0.0`，中心化分子 `[0.0, 0.0, 0.0, 0.0]`，除以 `0.0 + 1e-6` 精确得 **`[0.0, 0.0, 0.0, 0.0]`**（零 `NaN`！）。

---

### 2.3 零优势序列剪枝与等梯度微批次步数缩减：`Problem (grpo_train_step_variants_on_policy)`（2.5 分）

#### 1. 问题动机：为什么一半以上的轨迹根本不需要进 Transformer？以及“剪枝不改梯度”的数学铁律

在跑完组内优势计算得到一维向量 `advantages`（长度为 $N_{\text{total}} = BG = 256$）后，请停下来观察一眼里面的数值分布——在二值奖励 $r \in \{0, 1\}$ 下，大量序列的优势值**精确等于 `0.0`**：
- 当 `baseline == "mean"`（标准 GRPO、`GRPO_constant`、Dr. GRPO、MaxRL）时：凡是组内 8 条回答**全错**（训练前 25 步高达 80% 的组！）或**全对**（训练中后期的简单题组！）的组，组内每一条序列的 $r^{(i,j)} - \mu_i \equiv 0$，因此整组 8 条序列的优势全部精确为 `0.0`！实测在整个 200 步 GSM8K 训练中，平均每批 `256` 条回答里只有 `130–150` 条非零优势序列，**超过 `40%–48%` 的序列优势恒为零**。
- 当 `baseline == "none"`（RFT）时：所有答错（$r = 0$）的序列优势全部精确为 `0.0`！实测在 GSM8K 上每批 `256` 条回答平均只有 **`79` 条**答对，**高达 `69%` 的序列优势恒为零**！

既然一条序列的优势 $A^{(b)} = 0$，无论它在 Transformer 前向传播中算出怎样的 `policy_log_probs`，乘上 $A^{(b)} = 0$ 后的逐 Token 损失和反向传播梯度都**严格等于零**！如果我们把这些零优势序列硬塞进 GPU 跑完 1B/7B 模型的 FlashAttention 前向和激活值反向传播，纯属白白烧掉 `40%–70%` 的宝贵显卡时间！

![布尔掩码 keep = advantages != 0 零优势序列剪枝的张量切片运行追踪](assets/A5-03-RL变体与OffPolicy实战/zero_advantage_boolean_mask_pruning_trace.png)

来源时间：[00:02:28–00:03:12](https://www.bilibili.com/video/BV1gsxm6QE3s?p=18&t=148) — 读图要点：Jupyter 单元格演示了剪枝的核心三行原语——对 `advantages = [0.8, 0.0, -0.5]` 构造一维布尔掩码 `keep = advantages != 0`（得到 `[True, False, True]`），随后用同一个 `keep` 对 `advantages` 与二维张量 `input_ids` 沿第 0 维（Batch 维）同步切片，中间优势为 `0.0` 的第 1 行序列 `[101, 5, 6, 7]` 在进入模型前即被干净剔除。

**极其关键的等梯度证明：剪枝后怎么切微批次、怎么缩放损失，才能保证与未剪枝版本算出逐位相等的梯度？**

官方 PDF 第 30 页特别警告：*"Once we prune zero-advantage sequences, we can also reduce `gradient_accumulation_steps` by the same factor (i.e. we can keep our `microbatch_size` the same)... But you should be careful with your math and implementation to ensure that your pruned version computes the **same gradient** as the unpruned version."*

让我们用三行公式彻底锁死这笔账，杜绝一切猜测：
1. **固定单次上卡的 `microbatch_size` 上限不变，让实际循环步数自适应缩减**：
   设原始未剪枝批大小为 $N_{\text{total}} = \text{len}(\text{rollout\_responses})$（如 `256`），预设梯度累积步数为 $K = \text{gradient\_accumulation\_steps}$（如 `32`），则单卡显存能容纳的最大微批大小为：
   $$
   B_{\text{micro}} = \frac{N_{\text{total}}}{K} \quad (\text{如 } 256 / 32 = 8)
   $$
   剪枝后保留了 $N_{\text{kept}} = \text{int}(\text{keep.sum()})$ 条非零优势序列（如 RFT 只剩 $N_{\text{kept}} = 20$ 条）。我们只需按步长 $B_{\text{micro}} = 8$ 对 `[0, N_kept)` 做切片循环 `for start in range(0, N_kept, B_micro):`（依次取 `8` 条、`8` 条、最后尾批 `4` 条，只跑 `3` 步前反向而非原来的 `32` 步！）。
2. **微批次损失缩放分母必须锚定原始 $N_{\text{total}}$，绝不能改成 $N_{\text{kept}}$！**
   - 当 **`loss_normalization == "sequence"`** 时：未剪枝全批损失定义为所有 $N_{\text{total}}$ 条序列平均损失的均值 $\mathcal{L}_{\text{full}}^{\text{seq}} = \frac{1}{N_{\text{total}}} \sum_{b=1}^{N_{\text{total}}} \bar{\ell}_b = \frac{1}{N_{\text{total}}} \sum_{b: A_b \neq 0} \bar{\ell}_b$（那 $N_{\text{total}} - N_{\text{kept}}$ 条零优势序列的 $\bar{\ell}_b = 0$，虽然对分子贡献为 $0$，但**依然占据着分母上的 $N_{\text{total}}$**！）。而在剪枝后的第 $m$ 个微批次 $S_m$（实际条数为 $|S_m| = \text{end} - \text{start}$，注意尾批可能小于 $B_{\text{micro}}$！）中，`aggregate_loss_across_microbatch` 返回的是微批均值 $\frac{1}{|S_m|} \sum_{b \in S_m} \bar{\ell}_b$。因此，必须乘上 **`|S_m| / N_total`**（**分母是原始 `orig_batch_size` $N_{\text{total}}$，绝不是 `kept` $N_{\text{kept}}$，也绝不能硬写 `1 / gradient_accumulation_steps` 因为尾批 $|S_m|$ 可能不足 $B_{\text{micro}}$！**）：
     $$
     \sum_{m} \left(\frac{|S_m|}{N_{\text{total}}} \cdot \frac{1}{|S_m|} \sum_{b \in S_m} \bar{\ell}_b\right) = \frac{1}{N_{\text{total}}} \sum_{b: A_b \neq 0} \bar{\ell}_b = \mathcal{L}_{\text{full}}^{\text{seq}}
     $$
   - 当 **`loss_normalization == "constant"`** 时：正如 1.2 节所证，`aggregate_loss_across_microbatch` 返回的已经是 $\frac{1}{Z} \sum_{b \in S_m} \sum_t \operatorname{mask}_{b,t} \ell_{b,t}$。对所有保留微批求和直接就是 $\frac{1}{Z} \sum_{b: A_b \neq 0} \sum_t \operatorname{mask}_{b,t} \ell_{b,t} = \mathcal{L}_{\text{full}}^{\text{const}}$，**无需乘任何微批比例系数**！
3. **整批全被剪空（$N_{\text{kept}} == 0$）的特判保护**：
   在训练前几步（8 条全错）跑 RFT 或小 Batch 单测全同奖励时，完全可能出现 `N_kept == 0`！此时没有任何序列需要进模型，应**直接跳过微批次循环与 `optimizer.step()`**（防止带着历史动量的 AdamW 在空梯度上错误更新权重），直接返回零标量损失 `torch.zeros((), device=device)` 与合法的零值监控字典。

![剪枝后 grpo_train_step 微批次自适应步数缩减与序列/常数归一化选择性重加权源码](assets/A5-03-RL变体与OffPolicy实战/grpo_train_step_pruned_microbatch_reweight_code.png)

来源时间：[00:04:56–00:05:30](https://www.bilibili.com/video/BV1gsxm6QE3s?p=18&t=296) — 读图要点：第 `352–353` 行用 `range(0, kept, microbatch_size)` 配合 `min(start + microbatch_size, kept)` 优雅处理了任意非整除尾批；第 `366–367` 行展示了整道题最精髓的两行——仅当 `loss_normalization == "sequence"` 时执行 `loss = loss * (input_ids[sl].shape[0] / batch_size)`（其中 `batch_size` 是剪枝前的原始总条数），而 `"constant"` 模式直接原样 `loss.backward()`！

#### 2. `adapters.py` 接线契约与集群验收命令

对接 `tests/adapters.py` 中的 `run_grpo_train_step`，完整支持所有 On-Policy 组合（`baseline: Literal["mean", "none"]`、`advantage_normalizer: Literal["std", "none", "mean"]`、`loss_normalization: Literal["sequence", "constant"]`）：

```bash
# 验收全部 On-Policy 变体与零优势剪枝的精确梯度等价性（2.5 pts）
uv run pytest -k test_grpo_train_step_variants_on_policy
```

#### 3. 高频踩坑自检清单

> [!warning] 编写 `grpo_train_step`（On-Policy 变体与剪枝版）最易挂单测的 4 个陷阱
> 1. **在 `"sequence"` 模式下把重加权分母写成了剪枝后的 `kept` 或固定除以 `gradient_accumulation_steps`**：设原始批次 $N_{\text{total}} = 8, K = 2$（故 $B_{\text{micro}} = 4$），剪枝后剩 $N_{\text{kept}} = 5$ 条（拆成 `4` 条 + `1` 条两个微批）。若除以 `kept`（`5`），总梯度被放大了 $8/5 = 1.6$ 倍；若每个微批固定除以 $K=2$，则第 2 个只有 `1` 条样本的尾批拿到了 `1/2` 而非 `1/8` 的权重，单条样本梯度暴增 4 倍！唯一正确的重加权系数是 **`cur_mb_size / orig_batch_size`**。
> 2. **用浮点数近似阈值（如 `advantages.abs() > 1e-5`）误剪掉真实微小优势**：在二值奖励下，全同组的 `grouped - grouped.mean()` 在 IEEE-754 浮点运算中精确等于 `0.0`（因为二值组均值 $\frac{0}{G}=0.0$ 或 $\frac{G}{G}=1.0$ 都是 2 的整数幂分数，二进制精确无舍入误差！RFT 的 $r=0$ 也精确为 `0.0`）。若擅自设较大的截断阈值如 `1e-4`，在人工构造的连续奖励单元测试用例中可能会误删非零小优势样本而导致梯度不等价！如确需容差，仅可使用极小值 `advantages != 0`（或 `advantages.abs() > 0`）。
> 3. **微批次循环开始前漏调 `optimizer.zero_grad()`，或 `kept == 0` 时误调 `optimizer.step()`**：若调用者在进入 `grpo_train_step` 前模型参数上残留有旧梯度，循环内直接累加 `.backward()` 会把旧梯度混入；因此务必在函数入口处先执行 `optimizer.zero_grad(set_to_none=True)`，并在 `kept == 0` 时直接返回零损失而不触发 `optimizer.step()`。
> 4. **剪枝时只切了 `input_ids` 却漏切 `labels`、`response_mask` 或 `advantages`**：所有与样本行对齐的张量必须使用**完全相同的布尔掩码 `keep`** 同步切片，否则样本与标签瞬间错位！

> [!tip]- 卡壳点我：`Problem (grpo_train_step_variants_on_policy)` 分步实现提示
> 1. **奖励与优势计算**：先用 `compute_rollout_rewards` 算出一维 `raw_rewards`（长度 `orig_batch_size`）与奖励统计字典；再调用 `compute_group_normalized_rewards` 算出 `advantages`（支持全部 `baseline` 与 `advantage_normalizer` 组合）。
> 2. **CPU 分词与同步零优势剪枝**：调用 `tokenize_prompt_and_output(repeated_prompts, rollout_responses, tokenizer)` 拿到 `input_ids, labels, response_mask`（形状均为 `(orig_batch_size, seq_len)`）。构造 `keep = (advantages != 0)`，计算 `kept = int(keep.sum().item())`。若 `kept == 0`，先 `optimizer.zero_grad(set_to_none=True)`，直接组装零损失与 `metadata` 返回。否则用 `keep` 同步切片 `input_ids, labels, response_mask, advantages`（以及第三章将传入的 `old_log_probs`）。
> 3. **自适应微批累积循环**：计算 `microbatch_size = max(1, orig_batch_size // gradient_accumulation_steps)`。先调 `optimizer.zero_grad(set_to_none=True)`，然后遍历 `for start in range(0, kept, microbatch_size):`，切片 `sl = slice(start, min(start + microbatch_size, kept))` 将该微批移至模型所在 `device`，调用 `get_response_log_probs(..., return_token_entropy=True)`、`compute_policy_gradient_loss` 与 `aggregate_loss_across_microbatch`。仅当 `loss_normalization == "sequence"` 时乘以 `(end - start) / orig_batch_size`，随即 `mb_loss.backward()` 并累加 `total_loss += mb_loss.detach()`。
> 4. **梯度裁剪与参数更新**：循环结束后，若 `max_grad_norm is not None` 则调用 `torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)`（若为 `None` 可传 `float("inf")` 以同样读取裁剪前真实梯度范数 `grad_norm`），最后执行 `optimizer.step()` 与 `optimizer.zero_grad(set_to_none=True)`。

> [!example]- 对照点我：`Problem (grpo_train_step_variants_on_policy)` 完整参考实现与剪枝等价性数值证明
> 以下给出支持全部 On-Policy 变体与零优势序列剪枝的 `grpo_train_step` 实现（第三章我们还将在此基础上无缝补齐 Off-Policy 参数）：
>
> ```python
> # 文件路径：cs336_alignment/grpo.py（单步训练函数：支持全部 On-Policy 变体与零优势剪枝）
> import math
> from typing import Callable, Literal
> import torch
> from torch.optim import Optimizer
> from transformers import PreTrainedModel, PreTrainedTokenizer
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
>     # Importance reweighting and clipping (Section 6 扩展)
>     importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
>     old_log_probs: torch.Tensor | None = None,
>     cliprange: float | None = None,
>     # Loss normalization
>     loss_normalization: Literal["sequence", "constant"] = "sequence",
>     normalization_constant: int | None = None,
> ) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
>     """执行包含零优势序列剪枝与自适应微批次梯度累积的单步策略梯度更新。"""
>     orig_batch_size = len(rollout_responses)
>     if orig_batch_size == 0:
>         raise ValueError("rollout_responses must be non-empty.")
>     if orig_batch_size % gradient_accumulation_steps != 0:
>         raise ValueError(
>             f"batch_size ({orig_batch_size}) must be divisible by gradient_accumulation_steps ({gradient_accumulation_steps})."
>         )
>     microbatch_size = orig_batch_size // gradient_accumulation_steps
>     device = next(model.parameters()).device
>
>     # 1. 计算原始奖励与组归一化优势 (CPU)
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
>
>     # 2. 分词并基于布尔掩码剔除优势严格为 0 的轨迹，省去无效前反向传播
>     tokenized = tokenize_prompt_and_output(repeated_prompts, rollout_responses, tokenizer)
>     input_ids = tokenized["input_ids"]
>     labels = tokenized["labels"]
>     response_mask = tokenized["response_mask"]
>
>     keep = advantages != 0
>     kept = int(keep.sum().item())
>     optimizer.zero_grad(set_to_none=True)
>
>     if kept == 0:
>         zero_loss = torch.zeros((), dtype=torch.float32, device=device)
>         empty_meta: dict[str, torch.Tensor | float] = {
>             **reward_meta,
>             **adv_meta,
>             "loss": 0.0,
>             "grad_norm": 0.0,
>             "token_entropy": 0.0,
>             "kept_sequences": 0.0,
>             "kept_fraction": 0.0,
>             "clip_fraction": 0.0,
>         }
>         return zero_loss, empty_meta
>
>     input_ids = input_ids[keep]
>     labels = labels[keep]
>     response_mask = response_mask[keep]
>     advantages = advantages[keep]
>     if old_log_probs is not None:
>         old_log_probs = old_log_probs[keep.to(old_log_probs.device)]
>         if old_log_probs.shape[1] > input_ids.shape[1]:
>             old_log_probs = old_log_probs[:, : input_ids.shape[1]]
>
>     # 3. 保持 microbatch_size 不变，仅在保留的 kept 条序列上执行微批次累积
>     model.train()
>     total_loss = torch.zeros((), dtype=torch.float32, device=device)
>     total_entropy_sum = 0.0
>     total_clip_sum = 0.0
>     total_valid_tokens = 0.0
>
>     for start in range(0, kept, microbatch_size):
>         end = min(start + microbatch_size, kept)
>         cur_mb_size = end - start
>         sl = slice(start, end)
>
>         mb_input_ids = input_ids[sl].to(device)
>         mb_labels = labels[sl].to(device)
>         mb_mask = response_mask[sl].to(device)
>         mb_adv = advantages[sl].to(device)
>         mb_old_lp = old_log_probs[sl].to(device) if old_log_probs is not None else None
>
>         log_prob_out = get_response_log_probs(
>             model=model,
>             input_ids=mb_input_ids,
>             labels=mb_labels,
>             return_token_entropy=True,
>         )
>         mb_log_probs = log_prob_out["log_probs"]
>         mb_entropy = log_prob_out["token_entropy"]
>
>         per_token_loss, loss_meta = compute_policy_gradient_loss(
>             raw_rewards_or_advantages=mb_adv,
>             policy_log_probs=mb_log_probs,
>             importance_reweighting_method=importance_reweighting_method,
>             old_log_probs=mb_old_lp,
>             cliprange=cliprange,
>             response_mask=mb_mask,
>         )
>
>         mb_loss = aggregate_loss_across_microbatch(
>             per_token_policy_gradient_loss=per_token_loss,
>             mask=mb_mask,
>             loss_normalization=loss_normalization,
>             normalization_constant=normalization_constant,
>         )
>
>         # 核心等梯度铁律：仅 "sequence" 模式需按 (当前微批大小 / 剪枝前原始总批大小) 重加权！
>         if loss_normalization == "sequence":
>             mb_loss = mb_loss * (float(cur_mb_size) / float(orig_batch_size))
>
>         mb_loss.backward()
>         total_loss = total_loss + mb_loss.detach()
>
>         mask_f = mb_mask.to(torch.float32)
>         mb_tokens = float(mask_f.sum().item())
>         total_valid_tokens += mb_tokens
>         total_entropy_sum += float((mb_entropy.detach().to(torch.float32) * mask_f).sum().item())
>         if "clipped" in loss_meta:
>             clipped_f = loss_meta["clipped"].detach().to(device=device, dtype=torch.float32)
>             total_clip_sum += float((clipped_f * mask_f).sum().item())
>
>     # 4. 全局梯度范数裁剪与单次优化器步进
>     clip_bound = float(max_grad_norm) if max_grad_norm is not None else math.inf
>     grad_norm_tensor = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_bound)
>     optimizer.step()
>     optimizer.zero_grad(set_to_none=True)
>
>     denom_tokens = max(total_valid_tokens, 1.0)
>     metadata: dict[str, torch.Tensor | float] = {
>         **reward_meta,
>         **adv_meta,
>         "loss": float(total_loss.item()),
>         "grad_norm": float(grad_norm_tensor.item()),
>         "token_entropy": total_entropy_sum / denom_tokens,
>         "clip_fraction": total_clip_sum / denom_tokens,
>         "kept_sequences": float(kept),
>         "kept_fraction": float(kept) / float(orig_batch_size),
>     }
>     return total_loss, metadata
> ```
>
> **剪枝前后梯度等价性数值验证**：
> 设 `orig_batch_size = 8, group_size = 4, gradient_accumulation_steps = 4`（故 `microbatch_size = 2`），其中第 1 组奖励 `[1, 1, 1, 1]`（4 条优势全为 `0`），第 2 组奖励 `[1, 0, 0, 0]`（4 条优势均非 `0`，设其单条序列损失分别为 $\bar{\ell}_4, \bar{\ell}_5, \bar{\ell}_6, \bar{\ell}_7$）：
> - **未剪枝版本**（跑 4 个微批）：前 2 个微批损失均为 `0.0`；第 3 微批算出 $\frac{\bar{\ell}_4 + \bar{\ell}_5}{2} \times \frac{2}{8} = \frac{\bar{\ell}_4 + \bar{\ell}_5}{8}$；第 4 微批算出 $\frac{\bar{\ell}_6 + \bar{\ell}_7}{2} \times \frac{2}{8} = \frac{\bar{\ell}_6 + \bar{\ell}_7}{8}$；总反传目标为 $\frac{1}{8}(\bar{\ell}_4 + \bar{\ell}_5 + \bar{\ell}_6 + \bar{\ell}_7)$。
> - **剪枝后版本**（`kept = 4`，只跑 2 个微批，省掉一半 GPU 算力！）：第 1 微批算出 $\frac{\bar{\ell}_4 + \bar{\ell}_5}{2} \times \frac{2}{8}$；第 2 微批算出 $\frac{\bar{\ell}_6 + \bar{\ell}_7}{2} \times \frac{2}{8}$；总反传目标同样精确等于 $\frac{1}{8}(\bar{\ell}_4 + \bar{\ell}_5 + \bar{\ell}_6 + \bar{\ell}_7)$！

---

### 2.4 五大 On-Policy RL 算法多随机种子对比实验：`Problem (grpo_experiments_variants_on_policy)`（10 分）

#### 1. 实验设计准则、单边超参推断逻辑与五算法实证曲线深度解读

万事俱备！现在我们要在 `OLMo-2-0425-1B` + `GSM8K`（零样本 `r1_zero` 提示词）上，保持与 `A5-02` 标准 GRPO 完全一致的基准超参（`rollout_batch_size = train_batch_size = 256, group_size = 8, num_rollout_steps = 200, sampling_max_tokens = 512, normalization_constant = 256 * 512 = 131072, max_grad_norm = 1.0`，以及你在 `grpo_learning_rate` 扫出的最优学习率如 `lr = 1e-5` 或 `2e-5`），用多随机种子系统评测以下四种变体并与 `标准 GRPO` 同台对决：

| 算法变体标识 | `baseline` | `advantage_normalizer` | `loss_normalization` | `normalization_constant` ($Z$) | 核心消融变量定位 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `标准 GRPO`（`A5-02` 基线） | `"mean"` | `"std"` | `"sequence"` | `None` | 原始 GRPO 双重动态归一化基线 |
| `GRPO_constant` | `"mean"` | `"std"` | `"constant"` | `131072` ($256 \times 512$) | 单纯将序列长度归一化替换为常数归一化 |
| `Dr_GRPO` | `"mean"` | `"none"` | `"constant"` | `131072` ($256 \times 512$) | 在 `GRPO_constant` 上进一步移除 `std` 优势缩放 |
| `RFT` | `"none"` | `"none"` | `"constant"` | `131072` ($256 \times 512$) | 在 `Dr_GRPO` 上移除均值基线（仅正样本回传） |
| `MaxRL` | `"mean"` | `"mean"` | `"constant"` | `131072` ($256 \times 512$) | 在 `GRPO_constant` 上将分母 `std` 替换为组均值 `mean` |

> [!important] 科学实验方法论重点：为什么固定基线学习率会产生“不对称结论边界（Asymmetric Inference）”？
> 官方 PDF 第 31 页专门用一整段强调了一条极深刻的实验科学铁律：由于我们直接沿用了在 `标准 GRPO` 上调优出的学习率（如 `1e-5`），而没有花 4 倍算力为每个新算法单独重扫学习率：
> - **若某新变体在此设置下超越了标准 GRPO**：我们可以**很有把握地断言该新变体确实更强**，因为未针对它调优的次优超参给出的是其真实潜力的**性能下界（Lower Bound）**！
> - **反之，若某新变体在此设置下表现不如标准 GRPO（例如下文的 RFT 与未精调 LR 的 MaxRL）**：我们**不能草率断言该算法本质更劣**！尤其像常数归一化除以了 $Z = 131072$（梯度范数比标准 GRPO 小约 3–8 倍），尽管 AdamW 的二阶矩 $\sqrt{\hat{v}_t} + \epsilon$ 对整体常数缩放具有近似尺度不变性，但在极小梯度区域 $\epsilon = 10^{-8}$ 及信号稀疏度差异下，新算法完全可能只是需要属于它自己的更大（或更小）学习率！

让我们逐张剖析 200 步完整实测曲线与多维训练诊断面板，看清理论预测如何在真实 GPU 上一一应验：

![五大 On-Policy 强化学习算法在 GSM8K 验证集上的 200 步准确率演化曲线](assets/A5-03-RL变体与OffPolicy实战/onpolicy_five_algorithms_gsm8k_val_reward_curves.png)

来源时间：[00:08:31–00:09:46](https://www.bilibili.com/video/BV1gsxm6QE3s?p=18&t=511) — 读图要点：横轴为训练步数 `0–200`，纵轴为 GSM8K 验证集总奖励（准确率 `%`），细线为各随机种子单次运行轨迹、粗线为组均值。前 `25` 步为冷启动摸索期（模型正在学会闭合 `</think><answer>` 标签格式）；`25–75` 步迎来陡峭跃升；`60` 步起出现鲜明的两极分层——`GRPO_constant`（蓝，`50.1%`）、`Dr. GRPO`（黑，`49.5%`）、`标准 GRPO`（灰虚线，`49.2%`）与 `MaxRL`（橙，`47.5%`）紧咬在第一梯队（`47.5%–50.1%`），而无基线的 `RFT`（绿）早早停滞在 `34.1%`，落后第一梯队约 `15` 个百分点！

为什么 `RFT` 会落后整整 15 个百分点，同时单步跑得飞快却越写越啰嗦？再看训练侧的四维底层指标监控面板：

![五大算法训练侧诊断面板（上）：零优势剪枝后保留序列条数与平均生成长度演化](assets/A5-03-RL变体与OffPolicy实战/onpolicy_train_kept_count_and_response_length.png)

来源时间：[00:10:03–00:10:58](https://www.bilibili.com/video/BV1gsxm6QE3s?p=18&t=603) — 读图要点：左图 `(a) 保留的回答条数` 验证了 2.3 节剪枝机制——每步采样的 `256` 条回答中，带均值基线的四种算法稳定保留 `130–150` 条（省去约 `45%` 无效前反向），而 RFT 平均仅保留 `79` 条正确样本（不到 `1/3`，单步反向最快但有效学习信号极度匮乏）；右图 `(b) 训练侧平均回答长度` 显示带负优势惩罚的四种算法全程稳定在 `150` Tokens 左右，唯独只做正样本强化的 RFT 从 `140` 一路膨胀至 `223` Tokens（没有负优势去惩罚冗长绕弯，凑巧写长蒙对的样本被不断正反馈强化！）。

![五大算法训练侧诊断面板（下）：回答超长截断率与裁剪前梯度范数对比](assets/A5-03-RL变体与OffPolicy实战/onpolicy_train_truncation_rate_and_grad_norm.png)

来源时间：[00:11:02–00:11:44](https://www.bilibili.com/video/BV1gsxm6QE3s?p=18&t=662) — 读图要点：左图 `(c) 训练侧截断率` 显示 RFT 随长度膨胀撞上 `512` Token 上限的比例飙升至 `4.9%`，而其余四种算法均压制在 `0.5%–1.1%`；右图 `(d) 梯度范数` 完美印证了归一化分母量级——标准 GRPO 梯度范数约 `0.65`，而除以 $Z = 131072$ 的四个常数归一化变体落在 `0.08–0.28` 区间，其中不除任何优势分母的 Dr. GRPO（黑线，`~0.08`）最低、除以小于 1 的组均值 $\mu_i$ 的 MaxRL（橙线，`~0.25`）在常数变体中最高。

![五大算法末步验证集 Pass@1、Seed 极差、Pass@8 与生成长度全指标汇总表](assets/A5-03-RL变体与OffPolicy实战/onpolicy_final_pass1_pass8_comparison_table.png)

来源时间：[00:11:45–00:12:33](https://www.bilibili.com/video/BV1gsxm6QE3s?p=18&t=705) — 读图要点：对比底部汇总表的 `末步 reward`（即贪心/单次 `Pass@1`）与 `pass@8` 两列——前四名（`GRPO_constant 50.1%`、`Dr. GRPO 49.5%`、`标准 GRPO 49.2%`、`MaxRL 47.5%`）之间的跨算法差距（`2.6%`）与同算法不同 Seed 的极差（`0.9%–1.9%`）处于同一量级，统计上同属第一梯队；而 RFT 虽然 `Pass@1` 仅 `34.1%`（Seed 极差高达 `7.1%`，方差最大！），但其 **`pass@8` 高达 `72.8%`**（仅比第一梯队的 `77.2%–78.3%` 低约 5 个点！），一针见血地说明 RFT 并非不会解题，而是缺乏负样本打磨导致单次采样稳定性极差。

#### 2. 实验室 5 节点 12×RTX 3090 Slurm 集群作业阵列（Job Array）并发方案

要在我们实验室集群上高效跑完 `4 种变体 × 4 个随机种子 = 16` 组实验：
- 单组 `OLMo-2-0425-1B` 200 步训练在单机双卡 `2 × RTX 3090 (24GB)` 上（开启零优势序列剪枝后！）仅需约 **`35–50` 分钟**（其中 RFT 因剪掉 70% 序列仅需 **`22` 分钟**！）。
- 利用集群总共 **12 张 RTX 3090**，通过 `#SBATCH --array=0-15%6` 限制最多同时运行 `6` 个双卡任务（正好吃满 `6 × 2 = 12` 张卡，且每个任务严格锁在同一台物理节点内走 PCIe 同步权重，完全避开千兆以太网瓶颈），不到 **2.5 小时** 就能收齐全部 16 组多随机种子日志！

#### 3. 高频踩坑自检清单

> [!warning] 运行 Section 5.4 多变体对比实验的 3 个工程与分析陷阱
> 1. **切到 `"constant"` 模式时漏传 `normalization_constant = train_batch_size * sampling_max_tokens`**：在 `256 × 512` 标准配置下务必固定传入 `normalization_constant = 131072`，不要在每个步内用动态变化的 `input_ids.numel()` 去替代，否则就退化成了批次依赖的动态归一化，破坏与题面式 (33)/(34)/(37) 的一致性。
> 2. **绘图只画均值线、漏画跨随机种子方差带（Confidence Interval / Min-Max / Individual Seeds）**：官方 PDF 第 24–25 页明确要求所有多 Seed 实验图必须展示跨运行方差（如均值粗线 + 各 Seed 半透明细线，或 $\mu \pm 1.96 \frac{\sigma}{\sqrt{n}}$ 阴影带），否则在评估“你对结论有多自信”时会因缺少统计显著性依据被扣分。
> 3. **把 RFT 在固定基线 LR 下的落后绝对化**：撰写实验评论时，务必结合前文“单边超参公平性”指出 RFT（有效更新样本最少、无负推力）与 MaxRL（在难题上放大 $1/\mu_i$ 倍步长，且 GSM8K 到后期通过率已近 `50%` 并非极难题库）是最可能从独立重调学习率（RFT 调大 LR / 增加 Epoch，MaxRL 精细调小 LR 或迁移至 MATH/AIME 更难题库）中大幅受益的两种方法。

> [!tip]- 卡壳点我：`Problem (grpo_experiments_variants_on_policy)` 实验脚本与评论撰写提示
> 1. **命令行参数化**：在 `A5-02` 的训练主循环脚本中暴露 `--variant {standard_grpo,grpo_constant,dr_grpo,rft,maxrl}` 与 `--seed {42,43,44,45}`，在脚本入口用一个字典精确映射五种变体的 `(baseline, advantage_normalizer, loss_normalization)` 三元组及 `Z = train_batch_size * max_gen_tokens`。
> 2. **Slurm 阵列索引映射**：在 Bash 脚本中令 `VARIANT_IDX=$((SLURM_ARRAY_TASK_ID / 4))`、`SEED_IDX=$((SLURM_ARRAY_TASK_ID % 4))`，即可用一个脚本一键派发全部 16 组实验并自动落盘至 `~/data1/cs336_a5/runs_sec5/${VARIANT}_seed${SEED}/`。
> 3. **四问全覆盖评论模板**：严格按题面最后一段的四个问号分段作答：① 与标准 GRPO 相比整体表现如何？② 谁的平均性能最高、谁的跨 Seed 方差最小？③ 哪些方法最可能从进一步调参中获益？④ 基于跨运行方差，你对哪些结论高度自信、对哪些差异保持审慎？

> [!example]- 对照点我：实验室 3090 集群 16 组并发 Slurm 脚本、多 Seed 方差绘图脚本与满分实验分析报告
> **1. 实验室 5 节点 12×RTX 3090 Slurm 作业阵列脚本（`slurm/run_a5_sec5_variants.sh`）**：
>
> ```bash
> #!/bin/bash
> #SBATCH --job-name=cs336_a5_sec5
> #SBATCH --nodes=1                   # 铁律：强制单机内分配双卡，避开千兆以太网跨机同步！
> #SBATCH --ntasks=1
> #SBATCH --cpus-per-task=8
> #SBATCH --gres=gpu:2                # GPU 0: Policy 训练, GPU 1: VLLMServer 采样
> #SBATCH --mem=48G
> #SBATCH --time=02:00:00
> #SBATCH --array=0-15%6              # 16 组实验，最多并发 6 组（恰好跑满集群 12 张 3090）
> #SBATCH --output=/home/%u/data1/cs336_a5/logs/sec5_%A_%a.out
>
> set -euo pipefail
>
> DATA_ROOT="$HOME/data1/cs336_a5"
> mkdir -p "$DATA_ROOT/logs" "$DATA_ROOT/runs_sec5" "$DATA_ROOT/wandb"
> export HF_HOME="$DATA_ROOT/hf_cache"
> export WANDB_DIR="$DATA_ROOT/wandb"
> export WANDB_MODE="offline"
> export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
>
> VARIANTS=("grpo_constant" "dr_grpo" "rft" "maxrl")
> SEEDS=(101 102 103 104)
>
> V_IDX=$((SLURM_ARRAY_TASK_ID / 4))
> S_IDX=$((SLURM_ARRAY_TASK_ID % 4))
> VARIANT="${VARIANTS[$V_IDX]}"
> SEED="${SEEDS[$S_IDX]}"
>
> case "$VARIANT" in
>   grpo_constant) BASELINE="mean"; ADV_NORM="std";  LOSS_NORM="constant" ;;
>   dr_grpo)       BASELINE="mean"; ADV_NORM="none"; LOSS_NORM="constant" ;;
>   rft)           BASELINE="none"; ADV_NORM="none"; LOSS_NORM="constant" ;;
>   maxrl)         BASELINE="mean"; ADV_NORM="mean"; LOSS_NORM="constant" ;;
> esac
>
> echo "[$(hostname)] Running variant=$VARIANT seed=$SEED (baseline=$BASELINE, adv=$ADV_NORM, loss=$LOSS_NORM)"
>
> uv run python -m cs336_alignment.run_grpo_train \
>   --model-name-or-path "$DATA_ROOT/models/OLMo-2-0425-1B" \
>   --train-path "data/gsm8k/train.jsonl" \
>   --val-path "data/gsm8k/test.jsonl" \
>   --prompt-path "cs336_alignment/prompts/r1_zero.prompt" \
>   --num-rollout-steps 200 \
>   --rollout-batch-size 256 \
>   --train-batch-size 256 \
>   --group-size 8 \
>   --gradient-accumulation-steps 32 \
>   --sampling-max-tokens 512 \
>   --learning-rate 1e-5 \
>   --max-grad-norm 1.0 \
>   --baseline "$BASELINE" \
>   --advantage-normalizer "$ADV_NORM" \
>   --loss-normalization "$LOSS_NORM" \
>   --normalization-constant 131072 \
>   --importance-reweighting-method "none" \
>   --vllm-gpu-memory-utilization 0.65 \
>   --seed "$SEED" \
>   --output-dir "$DATA_ROOT/runs_sec5/${VARIANT}_seed${SEED}"
> ```
>
> **2. `Problem (grpo_experiments_variants_on_policy)` 标准实验分析报告要点（可直接结合你的实测图提交）**：
> - **整体性能对比**：在固定 `lr = 1e-5`、`r1_zero` 零样本提示词与 200 步预算下，`GRPO_constant`（均值约 `50.1%`）、`Dr_GRPO`（约 `49.5%`）、`标准 GRPO`（约 `49.2%`）与 `MaxRL`（约 `47.5%`）均实现了显著跃升并收敛至 `47.5%–50.1%` 的第一梯队；同时常数归一化变体（尤其 `Dr_GRPO` 与 `MaxRL`）有效将平均回答长度控制在 `155` Tokens 左右、超长截断率压低至 `0.5%–0.6%`（低于标准 GRPO 的 `1.1%`）。相比之下，`RFT` 的最终验证集 `Pass@1` 仅约 `34.1%`，且回答长度从 `140` 持续膨胀至 `223` Tokens（截断率升至 `4.9%`），尽管零优势剪枝令 RFT 每步只需反传约 `79/256` 条序列、单步壁钟耗时最短。
> - **最高均值与最低方差归属**：平均验证准确率最高的是 `GRPO_constant` 与 `Dr_GRPO`（约 `49.5%–50.1%`）；跨随机种子方差最低的是带组均值基线的 `标准 GRPO` 与 `Dr_GRPO`（跨 Seed 极差仅 `0.9%–1.6%`），而无基线的 `RFT` 跨 Seed 极差高达 `7.1%`，直观证实了减去组均值基线 $\mu_i$ 对降低策略梯度方差的决定性作用。
> - **调参受益潜力分析**：`RFT` 与 `MaxRL` 最能从专门的超参调优中获益。对于 `RFT`，因每步超过 `2/3` 的错误轨迹被直接剪除且缺少负优势推力，在沿用基线学习率时总更新信号偏弱，适当调大学习率或增加每批正样本迭代轮数可显著追回差距；对于 `MaxRL`，一方面除以极小的 $\mu_i$ 放大了难题上偶发蒙对样本的步长（精细调小学习率或增大组大小 $G$ 可抑制噪声），另一方面 GSM8K 中后期整体答对率已逼近 `50%`，切换到更高难度的竞赛数学集（如 MATH / AIME）更能发挥其 $1/\eta(x)$ 攻坚长尾难题的优势。
> - **基于跨运行方差的结论置信度**：我们对 **“`RFT` 在相同超参预算下显著弱于其余四种带基线算法（差距 `~15%` 远超 `~1.5%` 的跨 Seed 标准差近一个数量级），且更易发生长度膨胀”** 这一结论具有极高统计置信度；而对 **`标准 GRPO`、`GRPO_constant`、`Dr_GRPO` 与 `MaxRL` 四者之间的细微名次排序** 保持审慎（跨算法差距 `1%–2.6%` 与跨 Seed 波动处于同一量级，统计上无法拒绝四者在 GSM8K 上同属第一梯队的零假设）。

---

### 自测：有限组大小下三种优势归一化器的极端行为与剪枝重加权诊断

在合上本章进入 Off-Policy 强化学习之前，请独立完成以下两道变式自测题（不要先看下方解答）：

1. **变式计算（组大小与异常推理噪声放大）**：假设你将组大小从 $G = 8$ 扩大到 $G = 16$（仍用常数归一化 $Z = BGL$，`advantage_eps = 0` 忽略不计）。在某道极难竞赛题 $x_{\text{hard}}$ 上，16 条采样回答中仅有 1 条碰巧猜对了最终数字（$r_1 = 1, r_2 = \dots = r_{16} = 0$）；而在另一道已掌握的简单题 $x_{\text{easy}}$ 上，16 条采样中有 15 条答对、仅 1 条因粗心算错（$r_1 = \dots = r_{15} = 1, r_{16} = 0$）。
   - 请分别算出 **Dr. GRPO (`none`)**、**GRPO (`std`，按无偏样本标准差 $G-1$ 分母计算)** 与 **MaxRL (`mean`)** 在 $x_{\text{hard}}$ 的那 1 条正样本上的优势值 $A_{\text{hard}}^+$，以及在 $x_{\text{easy}}$ 的那 1 条负样本上的优势值 $A_{\text{easy}}^-$。对比这 6 个数字，解释为什么在训练后期既有 `15/16` 简单题又有 `1/16` 难题时，三种算法会走向截然不同的演化方向？
2. **Debug 诊断（剪枝后梯度失配排查）**：某同学实现了零优势剪枝 `keep = advantages != 0` 后运行 `uv run pytest -k test_grpo_train_step_variants_on_policy`，发现当 `loss_normalization = "constant"` 时单测全部绿灯通过，唯独当 `loss_normalization = "sequence"` 且输入中含有全对组时，算出的参数 `.grad` 恰好是官方期望梯度的 **`1.5` 倍**！请一眼定位他第几行代码写错了什么公式，并算出该测试用例中全对/全错组占总批次的比例是多少？

### 参考解答

1. **变式计算完整推演**：
   - **在极难题 $x_{\text{hard}}$（1 对 15 错，$G = 16$）上**：组均值 $\mu_{\text{hard}} = \frac{1}{16} = 0.0625$。无偏样本方差 $s^2 = \frac{1}{15}\left[1\cdot\left(\frac{15}{16}\right)^2 + 15\cdot\left(-\frac{1}{16}\right)^2\right] = \frac{1}{15} \cdot \frac{225 + 15}{256} = \frac{16}{256} = \frac{1}{16}$，故无偏样本标准差 $\operatorname{std}_{\text{hard}} = \sqrt{\frac{1}{16}} = \frac{1}{4} = 0.25$（多么整洁的数字！）。于是那 1 条正样本的优势分别为：
     - **Dr. GRPO**：$A_{\text{hard}}^+ = 1 - \frac{1}{16} = \mathbf{+0.9375}$；
     - **GRPO (`std`)**：$A_{\text{hard}}^+ = \frac{15/16}{1/4} = \mathbf{+3.75}$；
     - **MaxRL (`mean`)**：$A_{\text{hard}}^+ = \frac{15/16}{1/16} = G - 1 = \mathbf{+15.0}$！
   - **在极易题 $x_{\text{easy}}$（15 对 1 错，$G = 16$）上**：组均值 $\mu_{\text{easy}} = \frac{15}{16} = 0.9375$。由伯努利对称性，无偏样本标准差同样精确等于 $\operatorname{std}_{\text{easy}} = \frac{1}{4} = 0.25$！于是那 1 条偶发错解的负优势分别为：
     - **Dr. GRPO**：$A_{\text{easy}}^- = 0 - \frac{15}{16} = \mathbf{-0.9375}$（其余 15 条正解各为 $+\frac{1}{16} = +0.0625$）；
     - **GRPO (`std`)**：$A_{\text{easy}}^- = \frac{-15/16}{1/4} = \mathbf{-3.75}$（其余 15 条正解各为 $+0.25$，整组优势绝对值之和高达 $7.50$，与 `1/16` 极难题一模一样大！）；
     - **MaxRL (`mean`)**：$A_{\text{easy}}^- = \frac{-15/16}{15/16} = \mathbf{-1.0}$（其余 15 条正解各为 $+\frac{1}{15} \approx +0.0667$，整组优势绝对值之和仅为 $2.0$，而极难题整组优势绝对值之和高达 $15.0 + 15 \times 1.0 = \mathbf{30.0}$，难题与简单题的总梯度火力比达到惊人的 **15 : 1**！）。
   - **机制诊断**：这组数字把三条曲线的本质刻画得淋漓尽致——Dr. GRPO 对两道题给出一模一样的温和总权重（$1.875$）；GRPO 在已掌握的 `15/16` 简单题上错误地施加了 $4\times$ 放大；MaxRL 则把 `15/16` 简单题优雅地冷却到常规权重，同时把 `15×` 重火力聚焦到 `1/16` 难题上（但也正因 $+15.0$ 的单样本高权重，若该正样本推理过程含噪声则必须配合梯度裁剪或较小学习率）。
2. **Debug 诊断定位**：
   - **病因定位**：该同学在 `if loss_normalization == "sequence":` 分支中，误把微批次重加权系数 `cur_mb_size / orig_batch_size` 写成了 **`cur_mb_size / kept`**（即除以了剪枝后剩余的序列条数 `kept`，而非剪枝前的原始批大小 `orig_batch_size`）！
   - **比例反推**：由于错误梯度与正确梯度之比为 $\frac{1 / \text{kept}}{1 / \text{orig\_batch\_size}} = \frac{\text{orig\_batch\_size}}{\text{kept}} = 1.5 = \frac{3}{2}$，可知 $\frac{\text{kept}}{\text{orig\_batch\_size}} = \frac{2}{3}$，即该单测批次中**恰好有 $1 - \frac{2}{3} = \frac{1}{3}$（三分之一）的序列属于全对或全错的零优势组**（例如 3 个问题组中有 1 个全对组被剪掉）！而在 `"constant"` 模式下由于无需乘该重加权比例（直接除全局常数 $Z$），Bug 被绕过所以绿灯。

### 本章小结

- **优势缩放即隐式课程重加权**：在渐近极限 $G \to \infty$ 下，不缩放（Dr. GRPO）、除标准差（GRPO）与除均值（MaxRL）分别等价于以 $w=1$、$w=[\eta(1-\eta)]^{-1/2}$ 与 $w=\eta^{-1}$ 对题目重加权；其中 MaxRL 严格等价于对每题成功概率做**最大似然估计** $\nabla_\theta \mathbb{E}_x[\log \eta(x)]$。
- **零优势剪枝的精确守恒**：利用布尔掩码 `keep = advantages != 0` 在进模型前剔除全对/全错组与 RFT 错解，可无损削减 `45%–70%` 的训练前反向开销；守恒铁律是保持 `microbatch_size` 不变，且在 `"sequence"` 模式下始终以**剪枝前原始批大小 `orig_batch_size`** 作为重加权分母。
- **通向第三章的系统瓶颈**：即便砍掉了零优势序列，在 On-Policy 模式下每次由 `vLLM` 采样出 `256` 条回答后依然只能更新 **1 步**优化器。下一章我们将迈入 **32× Off-Policy RL**，探讨如何让每一批采样连走 32 步梯度更新而不崩盘！

---

## 三、Off-Policy 强化学习与序列级 GSPO 裁剪：32× 多步样本复用、代理目标推导与偏差-方差光谱（Section 6）

### 3.1 为什么 Off-Policy 原始序列连乘会指数爆炸？成对重要性采样代理目标推导：`Problem (derive_surrogate_objectives)`（2 分）

#### 1. 问题动机：从 1 步即弃的 On-Policy 到 32 步复用的 Off-Policy 陈旧样本困局

在第一、二章的所有实验里，我们一直遵守严苛的 **On-Policy（同策略）** 约束：`rollout_batch_size = train_batch_size = 256`。也就是说，`GPU 1` 上的 `vLLM` 辛辛苦苦自回归解码生成 `256` 条完整数学推理轨迹后，`GPU 0` 上的优化器只在整批数据上走 **1 步** `optimizer.step()`，这批高质量轨迹就立刻作废。

在工程上，一个极具诱惑力的提速思路是：**既然一次 `vLLM` 采样拿到了 `256` 条回答（`32` 个问题组 × 每组 `8` 条），为什么不把它拆成 `32` 个大小为 `train_batch_size = 8` 的小批次（Minibatches），每读一个小批次就调一次 `optimizer.step()`，在单批采样数据上连走 32 步参数更新呢？**

一旦这样做，从第 2 个小批次（第 2 步更新）开始，当前正在求梯度的策略 $\pi_\theta$ 就已经偏离了当初生成这批轨迹时的采样策略 $\pi_0$（即该轮同步给 `vLLM` 时的快照策略）。此时轨迹 $y \sim \pi_0(\cdot \mid x)$ 变成了**离策略陈旧样本（Off-Policy / Stale Rollouts）**。如果我们装作什么都没发生，继续沿用 On-Policy 公式计算“朴素离策略梯度（Naive Off-Policy Estimator）”，它的数学期望将严重偏离当前策略 $\pi_\theta$ 的真实策略梯度（官方 PDF 第 32 页式 44）：

$$
\mathbb{E}_{x \sim \rho}\mathbb{E}_{y \sim \pi_0(y \mid x)}\left[r(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x)\right] \neq \mathbb{E}_{x \sim \rho}\mathbb{E}_{y \sim \pi_\theta(y \mid x)}\left[r(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x)\right]
$$

在统计学中，消除分布失配偏差的标准武器是**重要性采样（Importance Sampling / Reweighting）**——给每条从旧策略 $\pi_0$ 采出的轨迹乘上当前策略与旧策略的概率密度比 $\frac{\pi_\theta(y \mid x)}{\pi_0(y \mid x)}$（式 45–46）：

$$
\mathbb{E}_{x \sim \rho}\mathbb{E}_{y \sim \pi_0(y \mid x)}\left[\frac{\pi_\theta(y \mid x)}{\pi_0(y \mid x)} r(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x)\right] = \mathbb{E}_{x \sim \rho}\mathbb{E}_{y \sim \pi_\theta(y \mid x)}\left[r(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x)\right]
$$

虽然序列级重要性重加权在数学期望上**零偏差（Zero Bias）**，但把它直接搬到大语言模型上却会瞬间引发**灾难性的方差爆炸**！原因在于自回归序列的联合概率是 $\operatorname{len}(y)$ 个条件概率的连乘积（式 47）：

$$
\frac{\pi_\theta(y \mid x)}{\pi_0(y \mid x)} = \prod_{t=1}^{\operatorname{len}(y)} \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_0(y_t \mid x, y_{<t})} = \exp\left(\sum_{t=1}^{\operatorname{len}(y)} \left(\log \pi_\theta(y_t \mid x, y_{<t}) - \log \pi_0(y_t \mid x, y_{<t})\right)\right)
$$

设想一条长度 $\operatorname{len}(y) = 300$ 的思维链：哪怕经过几步梯度更新后，当前策略在每个 Token 上仅仅比旧策略高出微不足道的 $5\%$（单步比率 $1.05$），连乘 300 步后的序列重要性权重就会飙升至 $1.05^{300} \approx \mathbf{2.27 \times 10^6}$（两百二十七万倍）！反过来若每步低 $5\%$，连乘权重就会坍缩至 $0.95^{300} \approx \mathbf{2.07 \times 10^{-7}}$！整批梯度将完全被某一条偶然连乘放大的离群轨迹劫持，一步反向传播就会炸毁模型权重。

> [!note] 数值稳定性基石：为什么重要性比率必须在对数域相减后再 `exp`？
> 在计算单步比率 $w_t = \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_0(y_t \mid x, y_{<t})}$（尤其是 3.3 节 GSPO 的多步几何平均）时，**绝对不要**先对 logits 做 `softmax` 取出原始概率 $\pi_\theta(y_t)$ 与 $\pi_0(y_t)$ 再直接做浮点除法！正如对数概率原语视频所强调，在 `BF16/FP32` 下生僻词的原始概率极易下溢至 `0.0`（导致 `0.0 / 0.0 = NaN` 或除零 `Inf`）。工程铁律是：始终通过 `F.log_softmax(logits, dim=-1)` + `gather` 拿到对数域的 `policy_log_probs` 与 `old_log_probs`，先做对数差 `log_ratio = policy_log_probs - old_log_probs`，最后调用一次 `torch.exp(log_ratio)`！

![对数概率 F.log_softmax + gather 防止浮点连乘下溢与除零崩溃的数值稳定机制](assets/A5-03-RL变体与OffPolicy实战/log_softmax_numerical_stability_for_importance_ratio.png)

来源时间：[00:09:01–00:10:02](https://www.bilibili.com/video/BV1KuwRzXEDB?p=1&t=541) — 读图要点：页面第 `2–3` 节拆解了获取条件对数概率 $\log p_\theta(y \mid x) = \log[\operatorname{softmax}(f_\theta(x))]_y$ 的底层数值陷阱——先 `softmax` 再 `log` 会在低概率词上触发下溢导致 `-inf / NaN`，而直接走 `F.log_softmax` 在对数域将连乘转化为加减，正是 Off-Policy 强化学习安全计算 $\exp(\log \pi_\theta - \log \pi_0)$ 的数值根基。

#### 2. Token 级重加权的混合代理策略解释与成对（Pairwise）代理目标推导

为了斩断序列长度 $\operatorname{len}(y)$ 带来的指数连乘爆炸，PPO（Schulman et al., 2017）与 DeepSeekMath GRPO（Shao et al., 2024）退而求其次，把“整条序列的连乘比率”替换为**每个时间步 $t$ 各自独立的单 Token 重要性比率**（式 48）：

$$
\hat{g}_{\text{token-IS}} = \mathbb{E}_{x \sim \rho}\mathbb{E}_{y \sim \pi_0(y \mid x)}\left[r(y \mid x) \sum_{t=1}^{L} \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_0(y_t \mid x, y_{<t})} \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})\right]
$$

单步比率 $\frac{\pi_\theta(y_t)}{\pi_0(y_t)}$ 不再随序列长度 $L$ 指数增长，方差瞬间暴降！但天下没有免费的午餐——根据 Degris et al. (2012/2013, *Off-Policy Actor-Critic*) 的经典理论（官方 PDF 第 33 页式 50–54），假设所有回答定长为 $L$，单 Token 重加权实际优化的并不是 $\pi_\theta$ 自身的期望奖励，而是 **$L$ 个“单步混合代理策略（Single-Step Hybrid Surrogate Policies）” $\tilde{\pi}_t$ 下期望奖励的总和** $J_\theta^{\text{token}} = \mathbb{E}_x\left[\sum_{t=1}^L \mathbb{E}_{y\sim\tilde{\pi}_t(y\mid x)}[r(y\mid x)]\right]$，其中 $\tilde{\pi}_t$ 在前缀 $s < t$ 与后缀 $s > t$ 全部按**陈旧策略 $\pi_0$** 采样，唯独第 $t$ 步按当前策略 $\pi_\theta$ 采样！这清晰暴露了 Token 级重加权的两大固有偏差：
1. **前缀状态分布失配（Stale Prefix Bias）**：评估第 $t$ 步动作时，所处的上下文前缀 $y_{<t}$ 来自旧策略 $\pi_0$ 而非新策略 $\pi_\theta$；
2. **后缀未来回报评估失配（Stale Suffix Rollout Bias）**：做出新动作 $y_t \sim \pi_\theta$ 后，后续推演到终局的后缀 $y_{>t}$ 仍按旧策略 $\pi_0$ 续写，无法反映新策略自身在未来步骤的协同调整！

紧接着，官方 PDF 第 34 页 `Problem (derive_surrogate_objectives)`（2 pts）给出了一道极具启发性的推广推导题：如果我们不在单个 Token 上重加权，而是在相邻**成对 Token（Pairwise，设 $L$ 为偶数，共 $L/2$ 对 $(y_{2t-1}, y_{2t})$）** 上做局部双步重要性重加权（式 55）：

$$
\hat{g}_{\text{pair}}(x) = \sum_{t=1}^{L/2} \frac{\pi_\theta(y_{2t-1} \mid x, y_{<2t-1})\pi_\theta(y_{2t} \mid x, y_{<2t})}{\pi_0(y_{2t-1} \mid x, y_{<2t-1})\pi_0(y_{2t} \mid x, y_{<2t})} r(y \mid x) \nabla_\theta \left[\log\left(\pi_\theta(y_{2t-1} \mid x, y_{<2t-1})\pi_\theta(y_{2t} \mid x, y_{<2t})\right)\right]
$$

其中样本轨迹 $y \sim \pi_0(y \mid x)$。请问：**这个成对重要性重加权梯度估计器究竟在无偏优化哪一个代理目标（Surrogate Objective）？**

破题思路与式 (50)–(54) 一脉相承：既然第 $t$ 项同时出现了相邻两步 $(2t-1, 2t)$ 的新旧概率比与新策略对数导数，我们只需构造一个**“双步局部替换混合代理策略” $\tilde{\pi}_{2t-1, 2t}(y \mid x)$**——在前缀 $1 \le s \le 2t-2$ 和后缀 $2t+1 \le s \le L$ 全部从陈旧策略 $\pi_0$ 采样，**唯独在相邻时间步对 $(2t-1, 2t)$ 连续两步从当前策略 $\pi_\theta$ 采样**：

$$
\tilde{\pi}_{2t-1, 2t}(y \mid x) = \left(\prod_{s=1}^{2t-2} \pi_0(y_s \mid x, y_{<s})\right) \pi_\theta(y_{2t-1} \mid x, y_{<2t-1})\pi_\theta(y_{2t} \mid x, y_{<2t}) \left(\prod_{s=2t+1}^{L} \pi_0(y_s \mid x, y_{<s})\right)
$$

式中各符号含义与量纲如下：
- $L$：回答序列长度（正偶数，单位为 Token）；
- $t \in \{1, 2, \dots, L/2\}$：相邻 Token 对的块索引，正整数；
- $\tilde{\pi}_{2t-1, 2t}(y \mid x)$：第 $t$ 个成对混合代理策略赋予完整序列 $y$ 的合法联合条件概率分布（满足 $\sum_{y \in \mathcal{V}^L} \tilde{\pi}_{2t-1, 2t}(y \mid x) = 1$），无量纲。

看一眼 $\frac{\tilde{\pi}_{2t-1, 2t}(y \mid x)}{\pi_0(y \mid x)}$：所有 $s \le 2t-2$ 与 $s \ge 2t+1$ 的 $\pi_0$ 因子分子分母**全部精确约掉**，剩下的恰好就是式 (55) 的双步重要性权重！同时由于 $\pi_0$ 与 $\theta$ 无关，$\nabla_\theta \log \tilde{\pi}_{2t-1, 2t}(y \mid x)$ 中所有 $\pi_0$ 项求导为零，剩下的也恰好是 $\nabla_\theta \log(\pi_\theta(y_{2t-1}\mid\dots)\pi_\theta(y_{2t}\mid\dots))$！这揭示了一条极其优美的**块长度连续谱**：当块大小从 $k=1$（Token 级）增大到 $k=2$（成对级）乃至 $k=L$（完整序列级），代理策略捕获的新策略多步协同跨度越来越真实（偏差单调递减），而块内连乘项数则从 $1$ 增至 $L$（方差单调递增）。

#### 3. 高频踩坑自检清单

> [!warning] 推导 `derive_surrogate_objectives` 最易丢分的 3 个细节
> 1. **漏写混合代理策略 $\tilde{\pi}_{2t-1, 2t}(y \mid x)$ 的显式因式分解定义**：如果只写一句文字“除了 $2t-1$ 和 $2t$ 用 $\pi_\theta$ 其余用 $\pi_0$”而不写出前缀连乘 $\prod_{s=1}^{2t-2}\pi_0$、中间双步 $\pi_\theta \cdot \pi_\theta$、后缀连乘 $\prod_{s=2t+1}^L \pi_0$ 的完整公式，就无法在下一步严谨展示分子分母如何与 $\pi_0(y\mid x) = \prod_{s=1}^L \pi_0$ 逐项约分！
> 2. **把第 $2t$ 步的条件上下文写错（漏了 $y_{2t-1}$）**：自回归模型中第 $2t$ 步的条件前缀是 $y_{<2t} = (y_1, \dots, y_{2t-2}, y_{2t-1})$，它**依赖于刚刚由 $\pi_\theta$ 采出的前一步动作 $y_{2t-1}$**！这正是成对重加权相比单步重加权能额外消除“相邻动作一步交互偏差”的精髓所在。
> 3. **外层求和上下限写错**：题面式 (55) 的求和下标是 $\sum_{t=1}^{L/2}$（共 $L/2$ 个双步代理策略之和，假设 $L$ 为偶数），切勿惯性抄成式 (51) 的 $\sum_{t=1}^L$！

> [!tip]- 卡壳点我：`Problem (derive_surrogate_objectives)` 三步满分推导提示
> 1. **定义混合策略 $\tilde{\pi}_{2t-1, 2t}(y \mid x)$**：对每个 $t \in \{1, \dots, L/2\}$，写出如上所示的三段连乘式，并简要说明由自回归逐步条件概率归一性可知它是合法的概率分布。
> 2. **写出代理目标函数 $J_\theta^{\text{pair}}$**：若针对固定提示词 $x$（与式 55 未写外层 $\mathbb{E}_x$ 对齐），代理目标为 $J_\theta^{\text{pair}}(x) = \sum_{t=1}^{L/2} \mathbb{E}_{y \sim \tilde{\pi}_{2t-1, 2t}(y \mid x)}[r(y \mid x)]$（若对提示词分布求期望则外加 $\mathbb{E}_{x \sim \rho}[\cdot]$，两者均写明最稳妥）。
> 3. **正向求导还原式 (55)**：对 $J_\theta^{\text{pair}}(x)$ 求梯度 $\nabla_\theta$，先通过重要性采样把期望测度从 $\tilde{\pi}_{2t-1, 2t}$ 换回 $\pi_0$（约去所有 $s \notin \{2t-1, 2t\}$ 的 $\pi_0$ 因子），再对分子 $\pi_\theta(y_{2t-1}\mid\dots)\pi_\theta(y_{2t}\mid\dots)$ 应用对数导数恒等式 $\nabla_\theta f(\theta) = f(\theta)\nabla_\theta \log f(\theta)$，即可一字不差地导出式 (55) 的无偏期望！

> [!example]- 对照点我：`Problem (derive_surrogate_objectives)` 2 分完整推导标准答案
> **优化的代理目标表达式（Surrogate Objective）**：
> 对任意块索引 $t \in \{1, 2, \dots, L/2\}$（设序列定长 $L$ 为偶数），定义**成对混合代理策略（Pairwise Hybrid Surrogate Policy）** $\tilde{\pi}_{2t-1, 2t}(y \mid x)$ 为：除第 $2t-1$ 步与第 $2t$ 步从当前策略 $\pi_\theta$ 采样外，其余所有时间步均从陈旧策略 $\pi_0$ 采样的联合分布：
>
> $$
> \tilde{\pi}_{2t-1, 2t}(y \mid x) \triangleq \left(\prod_{s=1}^{2t-2} \pi_0(y_s \mid x, y_{<s})\right) \pi_\theta(y_{2t-1} \mid x, y_{<2t-1})\pi_\theta(y_{2t} \mid x, y_{<2t}) \left(\prod_{s=2t+1}^{L} \pi_0(y_s \mid x, y_{<s})\right)
> $$
>
> 则题面式 (55) 的梯度估计器（对 $y \sim \pi_0(y \mid x)$ 求期望）严格无偏优化如下代理目标函数：
>
> $$
> J_\theta^{\text{pair}}(x) = \sum_{t=1}^{L/2} \mathbb{E}_{y \sim \tilde{\pi}_{2t-1, 2t}(y \mid x)}[r(y \mid x)] \quad \left(\text{在提示词分布 }\rho\text{ 上聚合即为 } J_\theta^{\text{pair}} = \mathbb{E}_{x \sim \rho}\left[\sum_{t=1}^{L/2} \mathbb{E}_{y \sim \tilde{\pi}_{2t-1, 2t}(y \mid x)}[r(y \mid x)]\right]\right)
> $$
>
> **严谨正向推导证明**：
> 由 $\pi_0(y \mid x) = \prod_{s=1}^L \pi_0(y_s \mid x, y_{<s})$，计算混合策略与陈旧策略的轨迹概率比，前缀 $s \in [1, 2t-2]$ 与后缀 $s \in [2t+1, L]$ 的 $\pi_0$ 因子全部相消：
>
> $$
> \frac{\tilde{\pi}_{2t-1, 2t}(y \mid x)}{\pi_0(y \mid x)} = \frac{\pi_\theta(y_{2t-1} \mid x, y_{<2t-1})\pi_\theta(y_{2t} \mid x, y_{<2t})}{\pi_0(y_{2t-1} \mid x, y_{<2t-1})\pi_0(y_{2t} \mid x, y_{<2t})}
> $$
>
> 利用重要性采样测度变换与对数导数技巧 $\nabla_\theta f(\theta) = f(\theta)\nabla_\theta \log f(\theta)$（其中令 $f_t(\theta) = \pi_\theta(y_{2t-1} \mid x, y_{<2t-1})\pi_\theta(y_{2t} \mid x, y_{<2t})$，且注意到分母 $\pi_0$ 与奖励 $r(y\mid x)$ 均不依赖参数 $\theta$），对 $J_\theta^{\text{pair}}(x)$ 关于 $\theta$ 求梯度：
>
> $$
> \begin{aligned}
> \nabla_\theta J_\theta^{\text{pair}}(x)
> &= \nabla_\theta \sum_{t=1}^{L/2} \mathbb{E}_{y \sim \tilde{\pi}_{2t-1, 2t}(y \mid x)}\left[r(y \mid x)\right] \\
> &= \nabla_\theta \sum_{t=1}^{L/2} \mathbb{E}_{y \sim \pi_0(y \mid x)}\left[\frac{\tilde{\pi}_{2t-1, 2t}(y \mid x)}{\pi_0(y \mid x)} r(y \mid x)\right] \\
> &= \mathbb{E}_{y \sim \pi_0(y \mid x)}\left[\sum_{t=1}^{L/2} \frac{r(y \mid x)}{\pi_0(y_{2t-1} \mid x, y_{<2t-1})\pi_0(y_{2t} \mid x, y_{<2t})} \nabla_\theta \left(\pi_\theta(y_{2t-1} \mid x, y_{<2t-1})\pi_\theta(y_{2t} \mid x, y_{<2t})\right)\right] \\
> &= \mathbb{E}_{y \sim \pi_0(y \mid x)}\left[\sum_{t=1}^{L/2} \frac{\pi_\theta(y_{2t-1} \mid x, y_{<2t-1})\pi_\theta(y_{2t} \mid x, y_{<2t})}{\pi_0(y_{2t-1} \mid x, y_{<2t-1})\pi_0(y_{2t} \mid x, y_{<2t})} r(y \mid x) \nabla_\theta \left[\log\left(\pi_\theta(y_{2t-1} \mid x, y_{<2t-1})\pi_\theta(y_{2t} \mid x, y_{<2t})\right)\right]\right]
> \end{aligned}
> $$
>
> 上式括号内的样本被积表达式与题面式 (55) 完全恒等，证毕。

---

### 3.2 PPO/GRPO 非对称 Token 级裁剪与 MiniMax CISPO 对照：`Problem (compute_policy_gradient_loss_off_policy)`（1 分）

#### 1. 问题动机：悲观下界裁剪（Pessimistic Lower Bound）如何锁住信任域？

尽管 Token 级重要性比率 $w_t^{(i,j)} = \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_0(y_t \mid x, y_{<t})}$ 消除了随序列长度 $L$ 的指数连乘，但当我们在同一批 Rollout 上连走 32 步梯度更新时，到了第 15 步、第 30 步，$\pi_\theta$ 在某些低概率词上的单步比率 $w_t$ 依然可能冲到 $5.0$ 甚至 $50.0$！此时不仅方差重新抬头，3.1 节揭示的混合代理策略前缀/后缀失配偏差也会急剧恶化。

为此，PPO 与 GRPO 引入了著名的**悲观非对称裁剪目标（Clipped Surrogate Objective）**。记第 $(i,j)$ 条序列的优势为 $A^{(i,j)}$（例如标准 GRPO 中 $A^{(i,j)} = \frac{r(y^{(i,j)}\mid x^{(i)}) - \mu_i}{\operatorname{std}_i}$），则无裁剪（`"noclip"`，式 56）与带裁剪（`"grpo"`，式 57–58）的目标函数分别为：

$$
J_\theta^{\text{GRPO-off-policy-noclip}} = \frac{1}{BG} \sum_{i=1}^B \sum_{j=1}^G \frac{1}{\operatorname{len}(y^{(i,j)})} \sum_{t=1}^{\operatorname{len}(y^{(i,j)})} A^{(i,j)} w_t^{(i,j)}
$$

$$
J_\theta^{\text{GRPO-off-policy-clip}} = \frac{1}{BG} \sum_{i=1}^B \sum_{j=1}^G \frac{1}{\operatorname{len}(y^{(i,j)})} \sum_{t=1}^{\operatorname{len}(y^{(i,j)})} \min\left(A^{(i,j)} w_t^{(i,j)},\; A^{(i,j)} \operatorname{clip}\left(w_t^{(i,j)}, [1 - \varepsilon, 1 + \varepsilon]\right)\right)
$$

式中各符号含义与量纲如下：
- $w_t^{(i,j)} = \exp\left(\log \pi_\theta(y_t^{(i,j)} \mid x^{(i)}, y_{<t}^{(i,j)}) - \log \pi_0(y_t^{(i,j)} \mid x^{(i)}, y_{<t}^{(i,j)})\right)$：第 $t$ 个 Token 的重要性权重（注意分母 $\pi_0$ 为固定快照常量，求导时只对分子 $\pi_\theta$ 求导，故 $\nabla_\theta w_t^{(i,j)} = w_t^{(i,j)} \nabla_\theta \log \pi_\theta$！），无量纲；
- $\varepsilon$：裁剪半径 `cliprange`，无量纲正数（Token 级 PPO/GRPO 默认取 $\varepsilon = 0.2$，即信任区间 $[0.8, 1.2]$）；
- $\operatorname{clip}(w, [1-\varepsilon, 1+\varepsilon]) = \min(\max(w, 1-\varepsilon), 1+\varepsilon)$：区间截断算子。

**为什么外层取 $\min$ 会自动产生方向敏感的“单侧刹车”？（与 MiniMax CISPO 的深刻几何对照）**

千万不要以为 $\operatorname{clip}(w_t, [1-\varepsilon, 1+\varepsilon])$ 是把超出 $[0.8, 1.2]$ 的两边都无脑砍掉！按优势正负号把 $\min(A w_t, A \operatorname{clip}(w_t, 1-\varepsilon, 1+\varepsilon))$ 展开（Achiam, 2018，官方 PDF 式 58–60）：
- **当 $A^{(i,j)} \ge 0$（正确回答中的好动作）**：我们要**推高** $w_t$。若 $w_t > 1 + \varepsilon$（已经比旧策略高出 $20\%$ 以上），$\min$ 选中常数分支 $(1+\varepsilon)A$，**求导梯度直接清零（刹车停更，防止过度自信冲出信任域）**；但若 $w_t < 1 - \varepsilon$（前面几步更新不小心把一个好动作的概率误伤压低到了 $0.6 < 0.8$！），由于 $0.6 A < 0.8 A$，$\min$ **依然选中未裁剪的 $w_t A$ 分支，保留完整正向梯度把这个被误伤的好动作救回来**！
- **当 $A^{(i,j)} < 0$（错误回答中的坏动作，$A = -|A|$）**：我们要**压低** $w_t$。乘上负数 $A$ 会把不等号翻转！若 $w_t < 1 - \varepsilon$（已经比旧策略压低了 $20\%$ 以上），$\min(-|A| w_t, -|A|(1-\varepsilon))$ 选中常数分支 $-(1-\varepsilon)|A|$，**梯度清零（防止把某个常见词一棍子打死到概率归零）**；但若 $w_t > 1 + \varepsilon$（坏动作概率反而涨到了 $1.5 > 1.2$！），$-1.5|A| < -1.2|A|$，$\min$ **依然选中未裁剪分支，保留强力负向惩罚把它狠狠压下去**！
- **与 MiniMax-M1 `CISPO`（MiniMax et al., Jun 2025，官方 PDF 式 61）的对照**：官方题面第 35–36 页顺带介绍了另一种前沿视角——如果我们不追求把 $\pi_\theta$ 锁在 $\pi_0$ 附近（希望更激进地持续强化罕见好思路），只是想限制大重要性权重 $w_t$ 引发的方差爆炸，可以直接在梯度公式中对权重做上界封顶（即 $\hat{g}_{\text{CISPO}} \propto \min(w_t, 1+\varepsilon) A \nabla_\theta \log \pi_\theta$，等价于在损失函数中写 $-\operatorname{stopgrad}(\min(w_t, 1+\varepsilon)) A \log \pi_\theta$）。两者的有效梯度权重几何差异如下图所示（这同时也是第四章 `try_your_own` 极佳的单变量创新候选方案！）：

![补充示意图：PPO/GRPO 非对称越界梯度清零与 MiniMax CISPO 梯度权重封顶的几何对比](assets/A5-03-RL变体与OffPolicy实战/offpolicy_ppo_vs_cispo_clipping_geometry.svg)

#### 2. `adapters.py` 接线契约与集群验收命令

更新 `compute_policy_gradient_loss` 以支持 `importance_reweighting_method = "noclip"` 与 `"grpo"`（注意 PyTorch 做梯度下降，**必须返回上述最大化目标的相反数 `-objective`**！），对接 `adapters.run_compute_policy_gradient_loss`：

```bash
# 验收 Off-Policy Token 级无裁剪 ("noclip") 与 PPO/GRPO 裁剪 ("grpo") 逐 Token 损失
uv run pytest -k test_compute_policy_gradient_loss_off_policy
```

#### 3. 高频踩坑自检清单

> [!warning] 编写 Off-Policy Token 级策略梯度损失最易挂单测的 4 个陷阱
> 1. **头号杀手：在 `"noclip"` 或 `"grpo"` 中画蛇添足多乘了一次 `policy_log_probs`！**
>    在 On-Policy（`"none"`）模式下，逐 Token 损失是 `-adv * policy_log_probs`（求导得 $-A \nabla_\theta \log \pi_\theta$）。而在 Off-Policy（`"noclip"` / `"grpo"`）模式下，由 $\nabla_\theta \exp(\log \pi_\theta - \log \pi_0) = w_t \nabla_\theta \log \pi_\theta$ 可知，**损失本身直接就是 `-adv * ratio`（式 56）和 `-torch.minimum(adv * ratio, adv * clipped_ratio)`（式 57）**！如果你错误地写成了 `-adv * ratio * policy_log_probs`，不仅前向损失数值全错，求导还会按乘积法则多出一项 $\log \pi_\theta$，单测 100% 惨败！
> 2. **忘记对 `old_log_probs` 和 `raw_rewards_or_advantages` 做 `.detach()`**：`old_log_probs` 来自冻结快照 $\pi_0$，绝不能让梯度回传进分母（若用同一模型算完未置于 `no_grad` 的张量传入，未 `detach` 会导致 `log_ratio = log_pi - log_pi = 0` 恒无梯度！）。
> 3. **输入 `raw_rewards_or_advantages` 既可能是 `(B,)` 也可能是 `(B, 1)` 导致的广播维度事故**：官方接口契约明确写明 `Shape (batch_size,) or (batch_size, 1)`！若传入一维 `(B,)` 而你没做 `if adv.dim() == 1: adv = adv.unsqueeze(-1)`，与二维 `(B, T)` 的 `ratio` 相乘在 `B != T` 时直接报 `RuntimeError`，在 `B == T` 的方阵单测里更会静默乘错列维度而算出一堆乱码！
> 4. **把 `clip_fraction` 误算成双侧对称越界而非真实激活裁剪位**：当 $A > 0$ 且 $w_t = 0.5 < 1 - \varepsilon$ 时，虽然 $w_t$ 落在了 $[1-\varepsilon, 1+\varepsilon]$ 区间外，但 $\min(0.5 A, 0.8 A) = 0.5 A$ 并未触发裁剪截断！真实被裁剪（梯度被抹零）的布尔掩码严格定义为 **`clipped = (clipped_obj < unclipped_obj)`**。

> [!tip]- 卡壳点我：`Problem (compute_policy_gradient_loss_off_policy)` 分步实现提示
> 1. **维度规范化**：先把 `adv = raw_rewards_or_advantages.detach().to(dtype=policy_log_probs.dtype, device=policy_log_probs.device)`，若 `adv.dim() == 1` 则 `adv = adv.unsqueeze(-1)` 保证形状为 `(B, 1)`。
> 2. **计算 Token 级比率**：对 `"noclip"` 与 `"grpo"`，先校验 `old_log_probs is not None` 且形状与 `policy_log_probs` 一致；计算 `log_ratio = policy_log_probs - old_log_probs.detach()` 与 `ratio = torch.exp(log_ratio)`。
> 3. **分支返回负目标与统计量**：
>    - `"noclip"`：`per_token_loss = -(adv * ratio)`，`clipped` 为全 `False` 布尔张量。
>    - `"grpo"`：校验 `cliprange is not None`，计算 `clipped_ratio = torch.clamp(ratio, 1.0 - cliprange, 1.0 + cliprange)`，`unclipped_obj = adv * ratio`，`clipped_obj = adv * clipped_ratio`，`per_token_loss = -torch.minimum(unclipped_obj, clipped_obj)`，并记录 `clipped = clipped_obj < unclipped_obj`（供外层配合 `response_mask` 统计精确的 `clip_fraction`）。

> [!example]- 对照点我：`Problem (compute_policy_gradient_loss_off_policy)` 参考实现与正负优势裁剪手算追踪
> （注：为了模块完整性，下面给出的 `compute_policy_gradient_loss` 已同时集成 3.3 节的 `"gspo"` 分支，一次写好即可连过 `on_policy`、`off_policy` 与 `off_policy_gspo` 全部三组单测！）
>
> ```python
> # 文件路径：cs336_alignment/grpo.py（组件三：支持 none / noclip / grpo / gspo 全模式的策略梯度损失）
> def compute_policy_gradient_loss(
>     raw_rewards_or_advantages: torch.Tensor,
>     policy_log_probs: torch.Tensor,
>     importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
>     old_log_probs: torch.Tensor | None = None,
>     cliprange: float | None = None,
>     response_mask: torch.Tensor | None = None,
> ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
>     """计算形状为 (batch_size, seq_len) 的逐 Token 策略梯度损失（返回负代理目标以供梯度下降优化）。"""
>     if policy_log_probs.dim() != 2:
>         raise ValueError(f"policy_log_probs must be 2D (B, T), got {tuple(policy_log_probs.shape)}")
>
>     adv = raw_rewards_or_advantages.detach().to(
>         dtype=policy_log_probs.dtype,
>         device=policy_log_probs.device,
>     )
>     if adv.dim() == 1:
>         adv = adv.unsqueeze(-1)
>     elif adv.dim() != 2 or adv.shape[1] != 1:
>         raise ValueError(
>             f"raw_rewards_or_advantages must have shape (B,) or (B, 1), got {tuple(raw_rewards_or_advantages.shape)}"
>         )
>
>     if importance_reweighting_method == "none":
>         per_token_loss = -(adv * policy_log_probs)
>         clipped = torch.zeros_like(policy_log_probs, dtype=torch.bool)
>         return per_token_loss, {
>             "clipped": clipped,
>             "clip_fraction": torch.zeros((), dtype=torch.float32, device=policy_log_probs.device),
>         }
>
>     if old_log_probs is None:
>         raise ValueError(f"old_log_probs is required when importance_reweighting_method='{importance_reweighting_method}'")
>     if old_log_probs.shape != policy_log_probs.shape:
>         raise ValueError(
>             f"Shape mismatch: policy_log_probs {tuple(policy_log_probs.shape)} vs old_log_probs {tuple(old_log_probs.shape)}"
>         )
>
>     log_ratio = policy_log_probs - old_log_probs.detach().to(
>         dtype=policy_log_probs.dtype,
>         device=policy_log_probs.device,
>     )
>
>     if importance_reweighting_method == "noclip":
>         ratio = torch.exp(log_ratio)
>         per_token_loss = -(adv * ratio)
>         clipped = torch.zeros_like(policy_log_probs, dtype=torch.bool)
>         return per_token_loss, {
>             "ratio": ratio.detach(),
>             "clipped": clipped,
>             "clip_fraction": torch.zeros((), dtype=torch.float32, device=policy_log_probs.device),
>         }
>
>     if cliprange is None or cliprange < 0:
>         raise ValueError(f"Non-negative cliprange is required for '{importance_reweighting_method}', got {cliprange}")
>     eps = float(cliprange)
>
>     if importance_reweighting_method == "grpo":
>         ratio = torch.exp(log_ratio)
>         clipped_ratio = torch.clamp(ratio, 1.0 - eps, 1.0 + eps)
>         unclipped_obj = adv * ratio
>         clipped_obj = adv * clipped_ratio
>         per_token_loss = -torch.minimum(unclipped_obj, clipped_obj)
>         clipped = clipped_obj < unclipped_obj
>     elif importance_reweighting_method == "gspo":
>         # 详见 3.3 节：在对数域仅对有效 response tokens 求均值后再 exp，避免长序列连乘上下溢
>         if response_mask is not None:
>             mask_f = response_mask.to(dtype=log_ratio.dtype, device=log_ratio.device)
>             seq_lens = mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
>             seq_log_ratio = (log_ratio * mask_f).sum(dim=-1, keepdim=True) / seq_lens
>         else:
>             seq_log_ratio = log_ratio.mean(dim=-1, keepdim=True)
>
>         seq_ratio = torch.exp(seq_log_ratio)  # (B, 1) 序列级几何平均重要性权重 s^(i,j)
>         clipped_seq_ratio = torch.clamp(seq_ratio, 1.0 - eps, 1.0 + eps)
>         unclipped_seq_obj = adv * seq_ratio
>         clipped_seq_obj = adv * clipped_seq_ratio
>         seq_loss = -torch.minimum(unclipped_seq_obj, clipped_seq_obj)  # (B, 1)
>         per_token_loss = seq_loss.expand_as(policy_log_probs).contiguous()
>         clipped = (clipped_seq_obj < unclipped_seq_obj).expand_as(policy_log_probs).contiguous()
>         ratio = seq_ratio.expand_as(policy_log_probs).contiguous()
>     else:
>         raise NotImplementedError(f"Unknown importance_reweighting_method: {importance_reweighting_method}")
>
>     if response_mask is not None:
>         m_f = response_mask.to(dtype=torch.float32, device=policy_log_probs.device)
>         clip_frac = (clipped.to(torch.float32) * m_f).sum() / m_f.sum().clamp(min=1.0)
>     else:
>         clip_frac = clipped.to(torch.float32).mean()
>
>     return per_token_loss, {
>         "ratio": ratio.detach(),
>         "clipped": clipped.detach(),
>         "clip_fraction": clip_frac.detach(),
>     }
> ```
>
> **四象限非对称裁剪手算核验（设 `cliprange = 0.2`，信任区间 $[0.8, 1.2]$）**：
> - **正优势 $A = +2.0$，两步比率 $w = [1.5, 0.5]$**：
>   - `unclipped_obj = [3.0, 1.0]`，`clipped_obj = [2.0 * 1.2, 2.0 * 0.8] = [2.4, 1.6]`；
>   - `minimum = [2.4, 1.0]` $\to$ `per_token_loss = [-2.4, -1.0]`；
>   - `clipped = [True, False]`（仅 $w=1.5 > 1.2$ 被截断停更；$w=0.5 < 0.8$ 未被截断，保留梯度将好词拉回！）。
> - **负优势 $A = -2.0$，两步比率 $w = [1.5, 0.5]$**：
>   - `unclipped_obj = [-3.0, -1.0]`，`clipped_obj = [-2.4, -1.6]`；
>   - `minimum = [-3.0, -1.6]` $\to$ `per_token_loss = [+3.0, +1.6]`；
>   - `clipped = [False, True]`（$w=1.5 > 1.2$ 的坏词未被截断，继续挨重锤打压；$w=0.5 < 0.8$ 已被压够，触发截断停更！）。

---

### 3.3 GSPO 序列级几何平均重要性裁剪与偏差-方差光谱：`Problem (think_about_importance_reweighting)` & `Problem (compute_policy_gradient_loss_off_policy_gspo)`（合计 3 分）

#### 1. 问题动机：为什么 Token 级裁剪在长思维链和大专家模型（MoE）中会失稳？GSPO 的几何平均破局

3.1 节揭示了一个尴尬的困局：原始序列连乘 $\prod_{t=1}^L w_t$ 零偏差但方差随 $L$ 指数爆炸；Token 级比率 $w_t$ 方差可控但完全无视前缀 $y_{<t}$ 与后缀 $y_{>t}$ 的轨迹偏移，而且在长链推理或 MoE 路由波动下，**同一条序列内部有的 Token 被裁剪抹零、有的 Token 却在猛烈更新**，导致整条推理轨迹的梯度支离破碎、训练后期频繁崩盘。

2025 年 7 月，Qwen 团队在 **GSPO（Group Sequence Policy Optimization，C. Zheng et al., Jul 2025）** 中给出了一个惊艳四座的解法（官方 PDF 第 36 页式 62–65）：**回归序列级统一权重与序列级统一裁剪**（即要么整条回答保留一致性梯度，要么整条回答同步进入信任域刹车），但为了拆除 $\prod_{t=1}^L w_t$ 的指数炸弹，对序列连乘开 $\operatorname{len}(y^{(i,j)})$ 次方——也就是改用**整条序列重要性权重的几何平均值（Geometric Mean）** $s^{(i,j)}$：

$$
s^{(i,j)} = \left(\prod_{t=1}^{\operatorname{len}(y^{(i,j)})} \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_0(y_t \mid x, y_{<t})}\right)^{\frac{1}{\operatorname{len}(y^{(i,j)})}} = \exp\left(\frac{1}{\operatorname{len}(y^{(i,j)})} \sum_{t=1}^{\operatorname{len}(y^{(i,j)})} \left(\log \pi_\theta(y_t \mid x, y_{<t}) - \log \pi_0(y_t \mid x, y_{<t})\right)\right)
$$

$$
J_\theta^{\text{GRPO-off-policy-gspo}} = \frac{1}{BG} \sum_{i=1}^B \sum_{j=1}^G \min\left(A^{(i,j)} s^{(i,j)},\; A^{(i,j)} \operatorname{clip}\left(s^{(i,j)}, [1 - \varepsilon, 1 + \varepsilon]\right)\right)
$$

上述两式中各符号含义与量纲如下：
- $s^{(i,j)}$：第 $(i,j)$ 条回答的序列级几何平均重要性权重（同一序列的所有时间步共享该标量权重），无量纲；
- $\varepsilon$：序列级几何均值裁剪阈值 `cliprange`（官方默认取极小值 **`3e-4`**，无量纲）。

请务必细品官方 PDF 式 (64)–(65) 指出的两条神级代数性质：
1. **求导后自动浮现出序列长度归一化 $\frac{1}{\operatorname{len}(y^{(i,j)})}$**：
   在未触发裁剪的区域，对 $s^{(i,j)} = \exp\left(\frac{1}{\operatorname{len}(y)}\sum_t (\log \pi_\theta(y_t) - \log \pi_0(y_t))\right)$ 关于 $\theta$ 求梯度，链式法则自动把指数上的 $\frac{1}{\operatorname{len}(y)}$ 掉下来，使整条序列的所有 Token 获得完全统一的序列级系数 $A^{(i,j)} s^{(i,j)}$：
   $$
   \nabla_\theta J_\theta^{\text{GRPO-off-policy-gspo}} = \frac{1}{BG} \sum_{i=1}^B \sum_{j=1}^G A^{(i,j)} s^{(i,j)} \frac{1}{\operatorname{len}(y^{(i,j)})} \sum_{t=1}^{\operatorname{len}(y^{(i,j)})} \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})
   $$
   **代码接口精妙衔接**：注意到在我们的模块化框架中，`compute_policy_gradient_loss` 返回 `(B, T)` 形状的 `per_token_loss`，随后被 `grpo_train_step` 送入 `aggregate_loss_across_microbatch(..., loss_normalization="sequence")`。当我们把标量 `-min(A * s, A * clip(s, 1-eps, 1+eps))` 沿时间维广播成 `(B, T)` 时，`aggregate_loss_across_microbatch` 对有效回答位求和 $\operatorname{len}(y)$ 次再除以 $\operatorname{len}(y)$，前向输出标量与式 (62) 负值 **100% 恒等**，反向梯度与式 (65) 负值 **100% 恒等**！（顺带解答题面第 36 页的选做思考：若你想把 GSPO 嫁接到 Dr. GRPO 的 `loss_normalization="constant"` 上，由于 `"constant"` 聚合只对 $\operatorname{len}(y)$ 个广播位置求和除以 $Z$ 而不再除 $\operatorname{len}(y)$，求和本身产生的因子 $\operatorname{len}(y)$ 恰好会抵消掉 $\nabla_\theta s^{(i,j)}$ 掉下来的 $\frac{1}{\operatorname{len}(y)}$！若脱离该广播聚合直接写序列级公式，则需把幂次指数或外层系数乘回 $\operatorname{len}(y)/L$）。

2. **深度定量揭秘：为什么 Token 级 GRPO 的 `cliprange = 0.2`，而 GSPO 的 `cliprange` 却必须取 `3e-4`（相差 667 倍）？**
   很多同学第一次看到 `offpolicy_gspo: cliprange = 3e-4` 都会以为题面印错了小数点！让我们用两行概率论算清楚：
   设单步对数概率偏移为 $\delta_t = \log \pi_\theta(y_t \mid x, y_{<t}) - \log \pi_0(y_t \mid x, y_{<t})$。在单步 Token 层面，个别关键推理词的 $\delta_t$ 波动 $\pm 0.18$（对应 $w_t = e^{\delta_t} \approx 1 \pm 0.2$）司空见惯。但在长度 $L \approx 250$ 的整条序列上取算术平均 $\bar{\delta} = \frac{1}{L}\sum_{t=1}^L \delta_t$ 时：
   - 一方面，序列内数百个 Token 的正负随机涨落按中心极限定理发生 **$1/\sqrt{L}$ 抵消集中**；
   - 更本质的是，当 $y_t \sim \pi_0(\cdot \mid x, y_{<t})$ 时，单步对数比率的条件期望恰等于**负的前向 KL 散度**：
     $$
     \mathbb{E}_{y_t \sim \pi_0}\left[\log \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_0(y_t \mid x, y_{<t})}\right] = -D_{\text{KL}}\left(\pi_0(\cdot \mid x, y_{<t}) \,\|\, \pi_\theta(\cdot \mid x, y_{<t})\right)
     $$
     它在 $\pi_\theta = \pi_0$ 附近一阶导数为零，是参数偏移量的**二阶无穷小量**（以 `lr = 1e-5` 走十余步后，平均每 Token KL 散度恰好处在 $10^{-4} \sim 10^{-3}$ 量级）！对于 $L = 300$ 的序列，$s = e^{\bar{\delta}}$ 偏离 $1$ 达 $3 \times 10^{-4}$（即 $|\bar{\delta}| \approx 3 \times 10^{-4}$），就已经意味着**整条完整轨迹的联合对数似然累计漂移了 $|L \bar{\delta}| \approx 300 \times 3 \times 10^{-4} = 0.09$（整条轨迹联合概率比变化约 $\pm 9.4\%$）**！如果你错误地给 GSPO 设了 $\varepsilon = 0.2$，相当于纵容整条 300 Token 轨迹的联合概率漂移 $e^{300 \times 0.18} \approx 5.7 \times 10^{23}$ 倍才肯踩刹车——裁剪机制将彻底形同虚设！

![补充示意图：序列长度 L 对连乘/Token/GSPO 重要性权重波动的影响与离策略偏差-方差权衡光谱](assets/A5-03-RL变体与OffPolicy实战/offpolicy_sequence_product_vs_token_vs_gspo_spectrum.svg)

#### 2. 偏差-方差光谱定位（`Problem: think_about_importance_reweighting`）与 `pytest` 验收

将三种离策略方案放到上图的**偏差-方差（Bias–Variance）权衡光谱**中审视：
- **(a) 无重要性重加权（Naive `"none"`）**：位于光谱**最右下方（最高离策略偏差、最低重加权方差）**——完全不乘任何随机比率（权重恒为 $1$，零额外重要性采样方差），但直接把陈旧策略 $\pi_0$ 的轨迹当成当前 $\pi_\theta$ 的样本，当离策略步数较多、$\pi_\theta$ 漂移较远时梯度方向存在严重系统性偏差。
- **(b) PPO/GRPO 裁剪 Token 级重加权（`"grpo"`）** 与 **(c) GSPO 裁剪几何平均序列级重加权（`"gspo"`）**：两者均位于光谱中段，通过有界权重在降低陈旧样本偏差的同时严格封顶方差。但两者的细粒度权衡截然不同：
  - **方差与序列内一致性维度**：**GSPO 的方差更低且序列梯度更协调**——几何平均 $\bar{\delta} = \frac{1}{L}\sum_t \delta_t$ 消除了单个离群生僻 Token 比率剧烈跳变带来的局部高频噪声，并对整条轨迹同进同退（不会像 Token 级裁剪那样在一句话里把一半词抹零、另一半词更新，从而破坏序列级因果信度分配）；
  - **偏差维度**：两者引入了**不同性质的偏差**。Token 级 GRPO 在信任域 $[1-\varepsilon, 1+\varepsilon]$ 内对单步瞬时条件概率做了精确的 $w_t$ 校正（局部一步重加权更灵敏，但完全忽略了前缀 $y_{<t}$ 与后缀 $y_{>t}$ 的分布偏移，且局部裁剪抹零了单个大偏移词）；GSPO 汇总了从第 $1$ 步到第 $L$ 步**全轨迹**的平均偏移趋势（照顾了前缀与后缀的整体漂移方向），但把原本无偏的连乘权重 $\prod w_t$ 强行压缩成了 $1/L$ 次幂几何平均 $(\prod w_t)^{1/L}$（严重欠修正了长序列真实的联合概率比幅度，引入了幂次压缩偏差与极窄阈值 $3\times 10^{-4}$ 的整句截断偏差）。

- **代码题集群验收命令**：

```bash
# 验收 GSPO 序列级几何平均重要性重加权与裁剪损失（1 pt）
uv run pytest -k test_compute_policy_gradient_loss_off_policy_gspo
```

#### 3. 高频踩坑自检清单

> [!warning] 实现与分析 GSPO 最易踩中的 3 个致命陷阱
> 1. **先算连乘 `torch.prod(ratio, dim=-1)` 再开 `1/L` 次方，当场浮点上溢/下溢变 `Inf / 0.0`！** 官方题面专门加粗提醒 *"Remember to compute the geometric mean in a numerically stable way."* 在 $L = 400$ 时，先在概率域连乘必然溢出 `FP32/BF16` 指数范围。唯一正确写法是在对数域先算掩码均值 `(log_ratio * mask_f).sum(dim=-1, keepdim=True) / mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)`，最后调一次 `torch.exp(...)`！
> 2. **求序列对数比率均值时忘记屏蔽 Prompt 与 Padding 位置（漏用 `response_mask`）**：`policy_log_probs` 和 `old_log_probs` 的列宽 $T$ 包含了左侧的 Prompt Token 和右侧的 Padding Token！如果在算 $s^{(i,j)}$ 时直接写了 `log_ratio.mean(dim=-1)` 而没有用 `response_mask` 只对回答区间求均值，Prompt 长度越长、Padding 越多，$\bar{\delta}$ 就会被人为稀释得越小，单测必挂！
> 3. **书面题误把 GSPO 的几何平均说成“无偏序列级重要性采样”**：只有不取 $1/L$ 次幂且不裁剪的原始连乘 $\prod_{t=1}^L w_t$ 才是无偏的！GSPO 取 $1/L$ 次幂几何平均是为了把方差压到 $O(1/L)$ 级别而主动做出的有偏近似（Bias-for-Variance Tradeoff）。

> [!tip]- 卡壳点我：`think_about_importance_reweighting` 与 `compute_policy_gradient_loss_off_policy_gspo` 提示
> 1. **书面题三点作答框架**：① 明确绘出光谱相对位置：`Naive ("none")` 具有最高陈旧策略偏差、零重加权方差；`GSPO ("gspo")` 与 `GRPO-Clip ("grpo")` 居中折衷（其中 GSPO 通过跨时间步几何平均与极窄整句裁剪比单 Token 裁剪进一步压低了词级权重方差并保持整句梯度完整性，但也因 $1/L$ 幂次压缩付出了幅度欠修正偏差）。② 给出三者各自占优的典型场景：离策略程度极轻（如仅 2 步微更或极小 LR）时 `"none"` 简单低噪；中等离策略且单句只有局部几个关键转折 Token 发生策略跳变时，Token 级 `"grpo"` 可精准隔离局部越界词而不浪费整条长轨迹其余 Token 的梯度；长链推理、大步数离策略（如 `32×`）或 MoE 架构路由微抖动导致单 Token 比率噪声极大时，`"gspo"` 的序列级几何平均滤波与整句一致性裁剪最为稳健。
> 2. **GSPO 代码核对**：完整代码已内聚在 3.2 节 `compute_policy_gradient_loss` 的 `elif importance_reweighting_method == "gspo":` 分支（第 `61–75` 行），同时兼容传入 `response_mask`（生产与主单测路径）与 `response_mask=None`（纯张量兜底路径）。

> [!example]- 对照点我：`Problem (think_about_importance_reweighting)` 满分参考解答与 GSPO 数值追踪
> **中文标准参考解答（`think_about_importance_reweighting`，2 pts）**：
> 在偏差-方差（Bias–Variance）权衡光谱上：
> - **(a) 无重要性重加权（Naive `"none"`）** 处于**高偏差、低方差**极端：权重恒为 $1$，不引入任何重要性采样方差，但完全忽略了采样分布 $\pi_0$ 与当前策略 $\pi_\theta$ 的偏离，当离策略更新步数较多时期望梯度偏差极大。
> - **(b) PPO/GRPO 裁剪 Token 级重加权（`"grpo"`）** 处于**中等偏差、中等方差**区间：通过单步比率 $w_t$ 局部修正当前动作的概率变化并用 $[1-\varepsilon, 1+\varepsilon]$ 封顶方差，但忽略了前缀与后缀轨迹的陈旧分布偏差，且在序列内部分 Token 越界抹零、部分保留会导致轨迹内部信度分配割裂。
> - **(c) GSPO 裁剪几何平均序列级重加权（`"gspo"`）** 相比 Token 级 GRPO **方差进一步降低、整句梯度一致性更强，但引入了幂次压缩偏差**：对数比率在整条序列上求平均 $\frac{1}{L}\sum_t \log(w_t)$ 滤除了单 Token 级别的尖峰噪声（方差随序列长度进一步收敛），且对整条序列统一加权或统一裁剪避免了句内梯度碎片化；代价是将真实序列连乘 $\prod w_t$ 压缩为 $1/L$ 次幂几何均值（欠修正幅度偏差），且一旦整句均值越过窄阈值 $\varepsilon$ 会丢弃整条序列的全部 Token 梯度。
> - **各自占优的场景**：当离策略步数极少、学习率极小（$\pi_\theta \approx \pi_0$）时，**(a) 无重加权**省去了计算与存储 `old_log_probs` 的显存与前向开销且方差最低；当序列较长但策略变化仅集中在少数几个关键决策 Token 上时，**(b) Token 级裁剪**能只冻结那几个越界 Token 而继续利用句中其余未越界 Token 的学习信号；当处于高倍离策略复用（如 `32×`）、超长思维链或 MoE 模型等单 Token 概率比剧烈抖动易致训练崩溃的场景时，**(c) GSPO** 凭借序列级平滑与整句信任域控制最为稳定。
>
> **English Deliverable Reference**:
> On the bias–variance spectrum, **(a) no importance reweighting (`"none"`)** sits at the **high-bias, lowest-variance** end: constant weights introduce zero reweighting variance, but treating stale $\pi_0$ rollouts as on-policy incurs severe bias as $\pi_\theta$ drifts from $\pi_0$. **(b) PPO/GRPO clipped token-level reweighting (`"grpo"`)** and **(c) GSPO clipped sequence-level geometric-mean reweighting (`"gspo"`)** both occupy the middle ground by bounding weights to control variance while partially correcting off-policy drift, with distinct structural tradeoffs: token-level clipping corrects local per-token probabilities without power-compression bias, yet suffers from stale prefix/suffix bias and noisy token-by-token ratios that fragment gradients within a sequence; GSPO averages log-ratios across all tokens in a trajectory—yielding **even lower weight variance** (averaging out single-token spikes by $1/\sqrt{L}$) and coherent sequence-level credit assignment/clipping, at the cost of power-squashing bias ($(\prod w_t)^{1/L}$ vs $\prod w_t$) and discarding the whole sequence whenever its mean drift exceeds $\varepsilon$. Intuitively, **(a)** is best when updates are nearly on-policy (1–2 tiny steps, saving the extra forward pass for `old_log_probs`); **(b)** is preferable when policy shifts are localized to a few pivotal tokens in long responses so unclipped tokens in the same trajectory still contribute useful gradients; and **(c)** excels under aggressive multi-step off-policy reuse (e.g., `32×`), long CoT trajectories, or MoE routing jitter where token-level ratio spikes destabilize GRPO.
>
> **GSPO 对数域数值追踪核验**：
> 设 `B = 1, T = 4`，`response_mask = [[0, 1, 1, 0]]`（首尾分别为 Prompt 与 Padding，中间 2 个有效回答位），`policy_log_probs = [[-9.0, -1.0002, -2.0006, -9.0]]`，`old_log_probs = [[-1.0, -1.0000, -2.0000, -1.0]]`，`adv = [+2.0]`，`cliprange = 3e-4`：
> - 若漏用 `response_mask`，首尾 `-8.0` 污染后均值为 `-4.0002`，完全错误；
> - 正确掩码下：有效位对数差为 `[-0.0002, -0.0006]`，掩码均值为 $\bar{\delta} = -0.0004 = -4 \times 10^{-4}$；
> - `seq_ratio` $s = \exp(-4 \times 10^{-4}) \approx 0.99960008 < 1 - 3 \times 10^{-4} = 0.9997$；
> - 因 $A = +2.0 > 0$ 且 $s < 1 - \varepsilon$，`unclipped = 2.0 * 0.99960008 = 1.99920016 < clipped = 2.0 * 0.9997 = 1.9994` $\to$ `minimum` 选中未裁剪分支，`per_token_loss` 广播为 **`[[-1.99920016, -1.99920016, -1.99920016, -1.99920016]]`**，`clipped` 为全 `False`！

---

### 3.4 32× 离策略全参数训练步与四策略对比实验：`Problem (grpo_train_step_off_policy)` & `Problem (grpo_experiments_off_policy)`（合计 12.5 分）

#### 1. 全参数 `grpo_train_step` 闭环与 32× 离策略外层循环的两条生死线

在 2.3 节与 3.2 节中，我们已经把 `grpo_train_step` 与 `compute_policy_gradient_loss` 的全参数通道（`importance_reweighting_method`、`old_log_probs`、`cliprange`）全部打通！运行官方单测命令即可一键验收 `Problem (grpo_train_step_off_policy)`（2.5 pts）：

```bash
# 一键验收 Off-Policy 全参数训练步（同时回归测试全部 GRPO 单测）
uv run pytest -k "test_grpo_train_step_off_policy or test_compute_policy_gradient_loss"
```

真正决定你在 `Problem (grpo_experiments_off_policy)`（10 pts，`32×` 离策略多随机种子实验）中能否跑出惊艳提速曲线而非第 10 步直接训崩的，是**外层训练脚本（`run_grpo_train.py`）中从 On-Policy 改造为 `32× Off-Policy` 时的两条工程生死线**：

1. **生死线一：必须在所有 32 个小批次更新开始之前，用刚生成完 Rollout 的快照策略 $\pi_0$ 一次性预计算 `old_log_probs`！**
   很多同学犯过一个让人哭笑不得的低级错误：在 32 步的内层循环里，每步先用**当前已经被改过 $m$ 次的 `policy`** 做一次 `with torch.no_grad(): old_lp = get_response_log_probs(policy, ...)`，再立刻喂给 `grpo_train_step`！那样算出来的 `policy_log_probs - old_log_probs` 永远恒等于 **`0`**（$w_t \equiv 1$），你的 `"noclip"`、`"grpo"` 和 `"gspo"` 就全部退化成了假模假样的 `"none"`（`offpolicy_naive`）！
   **正确时序**：每轮由 `vLLM` 采样出 `rollout_batch_size = 256` 条轨迹后，先把它们切分为 `32` 个大小为 `train_batch_size = 8` 的固定小批次；当 `importance_reweighting_method != "none"` 时，**在进入 32 步梯度更新循环之前**，切到 `policy.eval()` + `torch.no_grad()` 为这 32 个小批次分别算好各自的 `old_log_probs`（每个形状恰好与该小批次分词后的 `(8, T_mb)` 一一对齐，转存 CPU 仅占不到 `1 MB` 内存！），随后再进入 `for mb in minibatches:` 连走 32 步 `grpo_train_step`！

2. **生死线二：切分 `train_batch_size = 8` 时，必须按“完整问题组（Group-Preserving）”切分或洗牌，严禁打乱单条回答！**
   仔细核对题面第 37 页给出的 `32×` 离策略超参：
   ```python
   rollout_batch_size = 256   # 32 道数学题 × 每题 G=8 条回答
   train_batch_size = 8       # 每个训练步恰好等于 1 个问题组 (G=8)！
   gradient_accumulation_steps = 1
   ```
   因为 `grpo_train_step` 内部会调用 `compute_group_normalized_rewards(raw_rewards, group_size=8)` 将传入的 `8` 条回答视作**同一道题的 1 个组**来减组均值、除组标准差！如果你像传统监督学习那样写了 `random.shuffle(all_256_indices)` 把不同题目的回答混洗进同一个 `train_batch_size = 8`，那么一道简单加法题的回答就会去减一道奥数应用题的奖励均值，组基线彻底错乱！**正确做法**是将 `256` 条回答按原本连续的 `32` 个组（`group 0..31`，每组连续 `8` 条）打包，仅对 `32` 个组的顺序做随机排列 `random.shuffle(group_ids)`！

#### 2. 四种 32× 离策略算法实证规律剖析（`naive` vs `noclip` vs `clip` vs `gspo`）

按照官方题面要求，固定基准学习率与 `r1_zero` 提示词，在 `32×` 离策略（每批 `256` 条采样连走 `32` 步优化器更新，总 Rollout 批次数仍为 `200` 或按相同采样量对比）下评测四组实验：
- `offpolicy_naive`：`importance_reweighting_method = "none"`
- `offpolicy_noclip`：`importance_reweighting_method = "noclip"`
- `offpolicy_clip`：`importance_reweighting_method = "grpo"`, `cliprange = 0.2`
- `offpolicy_gspo`：`importance_reweighting_method = "gspo"`, `cliprange = 3e-4`

这四组实验在真实 GPU 上呈现出极具教科书张力的对比图景：
1. **样本效率与收敛速度跃升**：在 On-Policy（`train_batch_size = 256`）下，前 `25` 个采样批（仅 `25` 次参数更新）模型还在艰难摸索 `<think>...</think><answer>` 格式；而在 `32× Off-Policy` 下，仅仅第 `1–3` 个采样批就已经完成了 `32–96` 次参数更新（受零优势剪枝加速，全对/全错组瞬间跳过），格式奖励在前 `3–5` 个采样批内即迅速登顶，早期样本效率（每条 `vLLM` 采样换取的准确率增益）大幅领先纯 On-Policy 基线！
2. **稳定性大分化（为什么 `naive` 与 `noclip` 会翻车，而 `clip` 与 `gspo` 稳健登顶？）**：
   - **`offpolicy_naive ("none")`**：在 `32` 步连续更新的后半段（第 `15–32` 个小批次），策略 $\pi_\theta$ 已经显著偏离 $\pi_0$，无重加权也没有裁剪刹车，模型对早期陈旧轨迹反复猛踩梯度，导致策略熵（Token Entropy）过早坍缩，中后期验证准确率停滞甚至回落，跨随机种子方差显著大于 On-Policy。
   - **`offpolicy_noclip ("noclip")`**：**最不稳定、最易崩溃的一组！** 随着同批内步数推进到第 `20+` 步，少数低概率 Token 的比率 $w_t = \exp(\log \pi_\theta - \log \pi_0)$ 急剧飙升至数十倍，引发剧烈的梯度范数尖峰（即便有 `max_grad_norm = 1.0` 裁剪全局模长，梯度方向也已被单个离群 Token 完全劫持），多个随机种子会出现验证奖励断崖式跳水。
   - **`offpolicy_clip ("grpo", eps=0.2)` vs `offpolicy_gspo ("gspo", eps=3e-4)`**：两者均通过裁剪机制成功驯服了 `32×` 离策略的不稳定性，最终验证集准确率不仅显著击败 `naive` 与 `noclip`，甚至能在相同采样预算下追平或超越纯 On-Policy GRPO！
3. **`clip_fraction`（裁剪触发比例）的微观动力学差异**：
   - 在每轮刚同步完 `vLLM` 权重的**第 1 个小批次（Step 0 within rollout batch）**，由于 $\pi_\theta \equiv \pi_0$，无论是 `offpolicy_clip` 还是 `offpolicy_gspo`，重要性比率严格等于 `1.0`，`clip_fraction` 精确从 **`0.0`** 起步；随着小批次步号从 `1` 推向 `31`，$\pi_\theta$ 渐行渐远，`clip_fraction` 在批内呈锯齿状单调爬升，直到下一轮 `sync_policy_weights` 归零重启。
   - 对比两种裁剪方法：`offpolicy_clip`（Token 级，$\varepsilon = 0.2$）的 `clip_fraction` 通常维持在温和的 **`3%–12%`** 区间（仅局部概率剧烈变动的个别 Token 被精准冻结，同一序列其余约 `90%` Token 仍继续更新）；而 `offpolicy_gspo`（序列级几何平均，$\varepsilon = 3 \times 10^{-4}$）一旦某条序列的平均对数似然漂移越过 `3e-4` 就会将**整条序列 `100%` 的 Token 同步裁剪**，因此其 `clip_fraction` 数值往往更高（常见 **`15%–40%`** 区间，且对学习率高度敏感），但也正因为这种“整句急刹车”杜绝了句内梯度撕裂，GSPO 在跨随机种子曲线平滑度与梯度范数稳定性上表现尤为出色！

#### 3. 高频踩坑自检清单

> [!warning] 运行 `Problem (grpo_experiments_off_policy)` 最易翻车的 3 个工程细节
> 1. **忘了把 `gradient_accumulation_steps` 从 `32` 同步降为 `1`**：在 On-Policy 时 `train_batch_size = 256, grad_accum = 32` 给出单次上卡 `microbatch_size = 8`；切到 `32× Off-Policy` 后 `train_batch_size` 已经缩小 32 倍变成了 `8`，此时必须设 **`gradient_accumulation_steps = 1`** 才能保持单次上卡仍是 `8` 条序列满载运行！若忘了改 `grad_accum`（仍传 `32`），`8 // 32 == 0` 会直接触发除零异常！
> 2. **把 Token 级的 `cliprange = 0.2` 误传给 `offpolicy_gspo`**：再次强调！跑 `offpolicy_gspo` 时命令行务必显式传入 `--cliprange 3e-4`（`0.0003`）；若忘了覆盖默认的 `0.2`，GSPO 的 `clip_fraction` 全程几乎恒为 `0.0`，实测表现会直接退化成近似无裁剪而失稳！
> 3. **计算 `old_log_probs` 时忘了包 `with torch.no_grad():` 导致单卡 24GB 显存瞬间 OOM**：对 `256` 条轨迹跑前向预提 `old_log_probs` 时，如果不加 `torch.no_grad()`，PyTorch 会把 32 个小批次的全部 Transformer 中间激活图留在显存里，第 2 个小批次还没跑完 `RTX 3090 (24GB)` 就会直接爆显存！

> [!tip]- 卡壳点我：`Problem (grpo_experiments_off_policy)` 主循环改造与日志记录提示
> 1. **按组切分小批次**：令 `num_offpolicy_steps = rollout_batch_size // train_batch_size`（`256 // 8 = 32`）。将 `256` 条采样按步长 `train_batch_size = 8` 切成 32 个元组列表 `chunks`（每个块内部保持同组 `G=8` 条连续）。
> 2. **一次性快照 `old_log_probs`**：当 `importance_reweighting_method != "none"` 时，在 `with torch.no_grad():` 下遍历 `chunks`，对每块调用 `tokenize_prompt_and_output` 与 `get_response_log_probs(policy, ...)`，把返回的 `"log_probs".cpu()` 存入 `chunk_old_lps[k]`。
> 3. **连走 32 步并聚合批内指标**：可对块索引 `order = list(range(len(chunks)))` 做组级 `random.shuffle(order)`，依次调用 `grpo_train_step(..., old_log_probs=chunk_old_lps[k], cliprange=cliprange)`，把 32 步的 `clip_fraction`、`loss`、`grad_norm`、`token_entropy` 既按全局更新步记录，也可记录每轮 Rollout 批的均值与第 32 小步末端的峰值 `clip_fraction`，画出的监控图极具说服力！

> [!example]- 对照点我：支持 On-Policy 与 32× Off-Policy 的统一双卡训练主脚本核心循环与实验分析模板
> **1. 统一训练主循环核心片段（`cs336_alignment/run_grpo_train.py` 采样与离策略多步更新段）**：
>
> ```python
> # 文件路径：cs336_alignment/run_grpo_train.py（核心采样 + 32× Off-Policy 按组多步更新循环）
> assert rollout_batch_size % group_size == 0
> assert train_batch_size % group_size == 0
> assert rollout_batch_size % train_batch_size == 0
> num_prompts_per_rollout = rollout_batch_size // group_size
> groups_per_train_step = train_batch_size // group_size  # 32x 离策略下为 8 // 8 = 1 个组/步
>
> for rollout_step in range(1, num_rollout_steps + 1):
>     # Step A: 单机双卡 PCIe/NCCL 同步最新策略权重至 GPU 1 的 VLLMServer (定义当前的 \pi_0!)
>     vllm_server.sync_policy_weights(policy)
>
>     # Step B: 抽取 32 道题目，每题采样 G=8 条回答，共 256 条，严格按组连续展平
>     batch_examples = random.sample(train_examples, num_prompts_per_rollout)
>     prompts = [format_r1_zero_prompt(ex["question"]) for ex in batch_examples]
>     gts = [ex["answer"] for ex in batch_examples]
>     completions = vllm_server.generate_completions(prompts, sampling_params)  # 每个 prompt 含 G 条输出
>
>     # 按组打包为 32 个基础组块，严禁跨组打散单条回答！
>     prompt_groups = []
>     for i, comp in enumerate(completions):
>         g_prompts = [prompts[i]] * group_size
>         g_resps = [out.text for out in comp.outputs]
>         g_gts = [gts[i]] * group_size
>         prompt_groups.append((g_prompts, g_resps, g_gts))
>
>     # 可选：在组粒度洗牌（保持每组内部 8 条回答紧邻），再拼成 train_batch_size 的 32 个训练微块
>     random.shuffle(prompt_groups)
>     minibatches = []
>     for g_idx in range(0, len(prompt_groups), groups_per_train_step):
>         sub_groups = prompt_groups[g_idx : g_idx + groups_per_train_step]
>         mb_p = [p for grp in sub_groups for p in grp[0]]
>         mb_r = [r for grp in sub_groups for r in grp[1]]
>         mb_g = [g for grp in sub_groups for g in grp[2]]
>         minibatches.append((mb_p, mb_r, mb_g))
>
>     # Step C: 关键生死线！在参数尚未发生任何更新前，用快照策略 \pi_0 一次性预计算全部 32 块的 old_log_probs
>     mb_old_log_probs: list[torch.Tensor | None] = [None] * len(minibatches)
>     if importance_reweighting_method != "none":
>         policy.eval()
>         with torch.no_grad():
>             for k, (mb_p, mb_r, _) in enumerate(minibatches):
>                 tok = tokenize_prompt_and_output(mb_p, mb_r, tokenizer)
>                 lp_out = get_response_log_probs(
>                     model=policy,
>                     input_ids=tok["input_ids"].to(policy_device),
>                     labels=tok["labels"].to(policy_device),
>                     return_token_entropy=False,
>                 )
>                 mb_old_log_probs[k] = lp_out["log_probs"].cpu()
>
>     # Step D: 在同一批采样上连续执行 32 步离策略梯度更新（含零优势剪枝，全对/全错组秒跳过！）
>     step_clip_fracs, step_losses, step_grad_norms = [], [], []
>     for k, (mb_p, mb_r, mb_g) in enumerate(minibatches):
>         loss_tensor, step_meta = grpo_train_step(
>             model=policy,
>             tokenizer=tokenizer,
>             optimizer=optimizer,
>             gradient_accumulation_steps=gradient_accumulation_steps,  # 32x 下为 1
>             max_grad_norm=max_grad_norm,
>             reward_fn=r1_zero_reward_fn,
>             repeated_prompts=mb_p,
>             rollout_responses=mb_r,
>             repeated_ground_truths=mb_g,
>             group_size=group_size,
>             baseline=baseline,
>             advantage_eps=advantage_eps,
>             advantage_normalizer=advantage_normalizer,
>             importance_reweighting_method=importance_reweighting_method,
>             old_log_probs=mb_old_log_probs[k],
>             cliprange=cliprange,
>             loss_normalization=loss_normalization,
>             normalization_constant=normalization_constant,
>         )
>         step_clip_fracs.append(float(step_meta["clip_fraction"]))
>         step_losses.append(float(step_meta["loss"]))
>         step_grad_norms.append(float(step_meta["grad_norm"]))
> ```
>
> **2. `Problem (grpo_experiments_off_policy)` 标准实验分析报告模板**：
> - **与纯 On-Policy GRPO 的性能与效率对比**：将 `train_batch_size` 降至 `8`（`32×` 离策略）使每批 `vLLM` 采样的参数更新次数提升 32 倍。在前 30 个采样批内，四种离策略方法的初期爬坡速度均明显快于纯 On-Policy GRPO（格式奖励在数个采样批内即饱和）；到 200 个采样批结束时，带裁剪的 **`offpolicy_clip`（`"grpo"`, $\varepsilon=0.2$）** 与 **`offpolicy_gspo`（`"gspo"`, $\varepsilon=3\times 10^{-4}$）** 取得了最佳最终验证准确率（追平甚至超越纯 On-Policy GRPO，同时在相同目标准确率如 `40%` 下所需 `vLLM` 采样量与总耗时大幅下降）。
> - **离策略对训练稳定性与跨 Seed 方差的影响**：不加裁剪的离策略显著恶化了稳定性与运行间方差——`offpolicy_naive` 因后半段陈旧轨迹高偏差在中期过早进入平台期甚至轻微退化；`offpolicy_noclip` 最不稳定，随批内第 `15–32` 小步策略漂移，个别 Token 重要性比率 $w_t$ 发生尖峰爆炸，导致梯度范数剧烈抖动、跨随机种子方差最大甚至在中途崩溃。引入裁剪后，`offpolicy_clip` 与 `offpolicy_gspo` 的跨 Seed 方差回落至与 On-Policy 相当的低水平。
> - **两种裁剪方法的 `clip_fraction` 差异与稳定性胜负**：Token 级 `offpolicy_clip`（$\varepsilon=0.2$）的平均 `clip_fraction` 保持在温和水平（约 `5%–12%`），因为仅少数概率剧变的关键 Token 触发阈值；而序列级 `offpolicy_gspo`（$\varepsilon=3\times 10^{-4}$）由于直接检测全句对数比率均值并在越界时将整条序列所有 Token 一并截断，其记录到的 `clip_fraction` 明显更高且随批内步数上升更陡峭，但梯度范数与熵衰减曲线也**比 Token 级裁剪更加平滑稳定**。
> - **进一步调参空间与结论置信度**：在 `32×` 离策略下优化器累计走了 $32$ 倍的更新步数，相当于大幅放大了每批采样的有效更新幅度，因此四种方法（尤其是 `offpolicy_naive`、`offpolicy_noclip` 以及对窄阈值极敏感的 `offpolicy_gspo`）都能从**调小学习率（如从 `1e-5` 降至 `3e-6 ~ 5e-6`）或精调 `cliprange` / 离策略倍数（如 `8×` 或 `16×`）**中显著获益。基于 4 随机种子方差带，我们对“**在 32× 高倍离策略下，裁剪（`grpo`/`gspo`）相对无裁剪（`noclip`/`naive`）具有决定性的防崩盘与提分作用**”高度自信，而 `offpolicy_clip` 与 `offpolicy_gspo` 两者在默认超参下的最终微弱分差则与各自阈值 $\varepsilon$ 和学习率的匹配度密切相关。

---

### 自测：Off-Policy 裁剪触发判定与 GSPO 阈值敏感性迁移推演

请在不看下方参考解答的前提下独立推演以下两问：

1. **变式推演（`k`-tuple 块级代理目标与极端特例）**：在 3.1 节中我们看到单步重加权（块长 $k=1$）对应 $L$ 个单步混合策略 $\tilde{\pi}_t$，成对重加权（块长 $k=2$）对应 $L/2$ 个双步混合策略 $\tilde{\pi}_{2t-1, 2t}$。假设一条定长 $L = 12$ 的回答改用块长 $k = L = 12$ 的整块重加权公式，按照 `Problem (derive_surrogate_objectives)` 的同一套公式模板写出来，它的混合代理策略 $\tilde{\pi}_{1..12}(y \mid x)$ 和代理目标 $J_\theta^{(k=12)}$ 会退化成什么？此时偏差和方差各自是多少？
2. **故障诊断（为什么我的 GSPO `clip_fraction` 变成了 `98%` 几乎学不动？）**：某同学在跑完 On-Policy 学习率扫描后选定了偏激进的大学习率 `lr = 5e-5`，随后原封不动用 `lr = 5e-5` 去跑 `32×` 离策略的 `offpolicy_gspo`（`cliprange = 3e-4`），结果发现训练损失几乎不降、验证准确率卡在 `12%`，查看 W&B 发现平均 `clip_fraction` 高达 **`96%`**！请定量解释为什么第 1 小步更新完之后后面 31 小步几乎全被砍光了，并给出两种不换算法即可立刻救活训练的超参调整方案。

### 参考解答

1. **块长 $k = L = 12$ 的极限退化验证**：
   - 代入混合策略模板：前缀区间 $1 \le s \le 0$ 与后缀区间 $13 \le s \le 12$ 均为空集（空连乘积为 $1$），中间替换块覆盖了从 $s = 1$ 到 $s = 12$ 的全部时间步，因此混合代理策略直接退化为**当前策略自身** $\tilde{\pi}_{1..12}(y \mid x) = \prod_{s=1}^{12} \pi_\theta(y_s \mid x, y_{<s}) \equiv \pi_\theta(y \mid x)$！
   - 外层求和项数 $L / k = 12 / 12 = 1$ 项，故代理目标精确退化为**真实的无偏期望奖励目标 $J_\theta = \mathbb{E}_{x\sim\rho}\mathbb{E}_{y\sim\pi_\theta(y\mid x)}[r(y\mid x)]$**！此时离策略梯度估计**偏差严格为 $0$**，但重要性权重变成了 12 步全连乘 $\prod_{t=1}^{12} w_t$，达到整条块长度谱系上的**最高方差端点**。这完美验证了从 $k=1 \to 2 \to \dots \to L$ 的统一理论框架。
2. **GSPO `96%` 裁剪锁死故障诊断与修复方案**：
   - **定量病因**：在 `32×` 离策略下，第 1 个小批次（`train_batch_size = 8`）只用 1 道题的梯度就迈出了高达 `lr = 5e-5` 的一大步 AdamW 更新！这一步参数跳跃导致模型在整批其余 31 道题回答上的平均每 Token 对数似然瞬间偏移了 $|\bar{\delta}| \approx 10^{-3} > \varepsilon_{\text{GSPO}} = 3 \times 10^{-4}$。一旦超出 `3e-4` 信任带，GSPO 对正优势轨迹中 $\bar{\delta} > +3\times 10^{-4}$ 和负优势轨迹中 $\bar{\delta} < -3\times 10^{-4}$ 的样本全部执行**整句零梯度截断**，导致第 `2` 到第 `32` 小步（占比 $31/32 \approx 96.9\%$！）几乎全部空转，每批 256 条采样实际上只学到了第 1 道题的 8 条样本！
   - **两种立竿见影的修复方案**：① **按离策略步数比例调小学习率**（例如将 `lr` 从 `5e-5` 下调 5–10 倍至 `5e-6 ~ 1e-5`，使 32 步累计漂移温和地分布在 `3e-4` 信任域边界附近，让 `clip_fraction` 回到健康的 `15%–30%`）；② **适度放宽 GSPO 序列级裁剪半径 `cliprange`**（例如从 `3e-4` 调至 `1e-3 ~ 3e-3`）或减小单次重用倍数（例如改用 `train_batch_size = 32` 即 `8×` 离策略）。

### 本章小结

- **Token 级 vs 序列几何平均重加权**：Token 级比率 $w_t$ 等价于优化每次只替换单个时间步的混合策略之和 $\sum_t \mathbb{E}_{\tilde{\pi}_t}[r]$（成对比率则推广至双步混合策略 $\tilde{\pi}_{2t-1,2t}$）；GSPO 用对数域掩码均值指数化 $s = \exp(\frac{1}{L}\sum_t \text{mask}_t \log w_t)$ 实现了序列级统一信度分配与低方差滤波，且因序列均值随大数定律与二阶 KL 高度集中在 $1$ 附近，必须搭配 `3e-4` 量级的精细裁剪阈值。
- **32× 离策略工程铁律**：预提 `old_log_probs` 必须在 32 步循环开始前基于 `no_grad` 快照一次性完成，且切分 `train_batch_size = 8` 时必须严格保持同一道题的 $G = 8$ 条回答处在同一连续组内。

---

## 四、自主创新策略梯度估计器（Section 7）与后训练对齐安全选做导览（SFT / DPO / Safety RLHF）

### 4.1 单变量受控创新实战指南：`Problem (try_your_own)`（10 分）

#### 1. 问题动机与官方“单变量受控消融（Change Just One Thing）”设计铁律

走完前六节，你不仅亲手推导了无偏期望、难度重加权与混合代理策略，还把近两年大模型推理强化学习最核心的谱系（`GRPO`、`Dr. GRPO`、`RFT`、`MaxRL`、`CISPO`、`GSPO`）全部浓缩进了 4 个干净的正交模块中。在必做部分的压轴大题 `Problem (try_your_own)`（10 pts，官方 PDF 第 38 页）中，课程组把算法设计师的接力棒交到了你的手中：

> *"Propose your own policy gradient estimator. Then, run it on the same RL setting of `OLMo-2-0425-1B` on `GSM8K` and compare it to the approaches we've already tried as baselines, using multiple random seeds and keeping problem parameters fixed to make the results comparable. **Please change just one thing relative to the approaches tried so far** (i.e. there should be at least one previous approach covered in this assignment such that your approach changes only one thing)."*

这句话给出了拿满 10 分的黄金准则：**严禁把三四个花哨技巧一锅乱炖（否则即便提分也无法归因），必须锚定本篇已有的某一个基线算法，只做一处有坚实数学推导支撑的单变量手术！**

下面我们结合前两章亲眼观测到的真实痛点，为你提炼 **3 个理论优雅、仅改动 2–5 行代码、且在 GSM8K 上极具提分潜力的单变量创新方向**：

1. **方向一（改优势归一化器，锚定基线：`Dr_GRPO` 或 `MaxRL`）：幂次难度温度重加权（$\alpha$-MaxRL / Power-Mean RL）**
   - **痛点诊断**：在第二章我们看到，`Dr_GRPO`（分母 $\mu_i^0 = 1$）方差最低但对难题激励不足；而 `MaxRL`（分母 $\mu_i^1 = \mu_i$）在小样本组 $G = 8$ 上对 `1/8` 极难题正样本放大到 $+7.0$ 倍（是 Dr. GRPO 的 $8$ 倍），容易过度拟合偶发猜对答案的错误思维链，导致其在 GSM8K 上平均分（`47.5%`）略低于 `Dr_GRPO`（`49.5%`）。
   - **单变量改进**：将优势缩放分母设为 $(\mu_i + \varepsilon_{\text{adv}})^\alpha$（取中间温度 $\alpha = 0.5$，即除以 $\sqrt{\mu_i + \varepsilon_{\text{adv}}}$）：
     $$
     A_{\alpha\text{-MaxRL}}^{(i,j)} = \frac{r(y^{(i,j)} \mid x^{(i)}) - \mu_i}{(\mu_i + \varepsilon_{\text{adv}})^\alpha}, \qquad \alpha \in (0, 1)
     $$
     式中 $\alpha$ 为难度重加权温度指数（无量纲，$\alpha = 0$ 退化为 `Dr_GRPO`，$\alpha = 1$ 退化为 `MaxRL`）。
   - **严格渐近代理目标推导**：令 $Z = G, G \to \infty$，与 2.1 节完全同理可得其隐式难度权重为 $w_\alpha(x) = \frac{1}{\eta(x)^\alpha}$！利用幂函数导数恒等式 $\eta(x)^{-\alpha} \nabla_\theta \eta(x) = \frac{1}{1 - \alpha} \nabla_\theta \left[\eta(x)^{1 - \alpha}\right]$，可知 $\alpha$-MaxRL 严格无偏优化 **Tsallis 广义对数（幂平均）成功概率目标**：
     $$
     J_\theta^{(\alpha)} = \frac{1}{1 - \alpha} \mathbb{E}_{x \sim \rho}\left[\left(\mathbb{E}_{y \sim \pi_\theta}[r(y \mid x)]\right)^{1 - \alpha}\right] \quad \left(\alpha = 0.5 \text{ 时即为 } 2\,\mathbb{E}_{x \sim \rho}\left[\sqrt{\eta(x)}\right]\right)
     $$
     当 $\alpha = 0.5, G = 8$ 时：在 `1/8` 难题上正优势从 MaxRL 过激的 $+7.0$ 温和收敛至 $\frac{0.875}{\sqrt{0.125}} \approx \mathbf{+2.47}$；而在 `7/8` 已掌握简单题上，负优势仅为 $\frac{-0.875}{\sqrt{0.875}} \approx \mathbf{-0.94}$（彻底消除了标准 GRPO `std` 分母在 `7/8` 简单题上暴涨至 $-2.47$ 的算力浪费！），兼具低噪声与难题攻坚力。

2. **方向二（改离策略裁剪策略，锚定基线：`offpolicy_clip`）：MiniMax `CISPO` 梯度权重直接封顶裁剪（官方 PDF 式 61）**
   - **痛点诊断**：在 `32×` 离策略下，PPO/GRPO-Clip 一旦发现某个正优势关键推理词的比率 $w_t > 1 + \varepsilon$，就把该词的梯度直接清零（死区停更），阻碍了高价值罕见推理跳步的持续巩固。
   - **单变量改进**：相对于 `offpolicy_clip` 仅将 `importance_reweighting_method` 切换为 `"cispo"`——对重要性比率做上界截断并阻断比率自身的梯度，保留对数似然项的非零梯度：
     $$
     \ell_{b,t}^{\text{CISPO}} = -\operatorname{stopgrad}\left(\min\left(w_{b,t},\; 1 + \varepsilon\right)\right) A^{(b)} \log \pi_\theta(y_{b,t} \mid x^{(b)}, y_{<t}^{(b)})
     $$
     对其关于 $\theta$ 求导即精确还原官方 PDF 第 36 页式 (61)，在严格将单步权重上界锁死在 $1 + \varepsilon$（防止 `offpolicy_noclip` 的方差爆炸）的同时，让越过阈值的正优势好词继续获得恒定上界推力 $(1+\varepsilon)A$。

3. **方向三（改优势基线或加入平滑长度惩罚，锚定基线：`Dr_GRPO`）：留一法无偏基线（RLOO）或显式冗余长度软基线**
   - 若聚焦小 $G$（如显存受限取 $G = 4$），将 `Dr_GRPO` 的含自身均值 $r_j - \mu$ 改为留一法均值 $r_j - \mu_{-j} = \frac{G}{G - 1}(r_j - \mu)$（RLOO，Kool et al., 2019），可在一步乘法内完全消除 1.3 节证出的 $\frac{1}{G}$ 自身相关性收缩偏差，并在理论上达到对称无偏控制变量的最小方差界。

#### 2. 高频踩坑自检清单

> [!warning] 完成开放创新题 `Problem (try_your_own)` 最易丢分的 3 个实验设计失误
> 1. **同时改动了多个超参或组件（违反单变量受控消融契约）**：例如同时把 `advantage_normalizer` 改成 `"sqrt_mean"`、又把 `loss_normalization` 从 `"constant"` 改成 `"sequence"`、还顺手改了学习率！务必选定一个已在 Section 4/5/6 跑过 4 种子的现成基线（如 On-Policy 下的 `Dr_GRPO`/`MaxRL`，或 `32×` Off-Policy 下的 `offpolicy_clip`），保持学习率、批大小、提示词、步数 100% 锁定，只切换你新增的那一个枚举选项！
> 2. **只跑了 1 个随机种子就宣称击败基线**：第二章实测表明同算法跨 Seed 极差约为 `1%–2%`。题面明确要求 *"using multiple random seeds"*，请至少使用与基线相同的 `2–4` 个随机种子绘制均值与方差带。
> 3. **以为“没显著赢过基线就会扣分”**：完全不会！CS336 评分看重的是**理论动机推导是否严谨、单变量受控对照是否规范、以及对训练指标变化（如梯度范数、保留率、Clip Fraction、Pass@1 vs Pass@8）的归因分析是否诚实透彻**——即使你的新估计器与最强基线打平或暴露了某种有趣的副作用，只要机理分析到位同样拿满分！

> [!tip]- 卡壳点我：`Problem (try_your_own)` 快速落地提示
> 1. **推荐首选方案**：如果你主跑 On-Policy，首选**方向一（`advantage_normalizer = "sqrt_mean"`，即 $\alpha = 0.5$ 的幂次 MaxRL）**——仅需在 `compute_group_normalized_rewards` 增加 2 行代码，就能同时以 `Dr_GRPO`（$\alpha=0$）和 `MaxRL`（$\alpha=1$）作为左右双锚点对比！如果你主跑 `32×` Off-Policy，首选**方向二（`importance_reweighting_method = "cispo"`）**——仅需在 `compute_policy_gradient_loss` 增加 4 行代码，直接与 `offpolicy_noclip` 和 `offpolicy_clip` 同图对比梯度范数与验证集曲线！
> 2. **报告结构**：① 写出你的估计器公式与相对哪个基线改了哪一处；② 用 1 段话给出理论推导（如上文的广义幂平均目标 $2\mathbb{E}_x[\sqrt{\eta(x)}]$ 或 CISPO 非零封顶梯度）；③ 附上多随机种子对比曲线与定量结论。

> [!example]- 对照点我：`Problem (try_your_own)` 三大创新方案可插拔完整代码与书面论述范本
> 在 `cs336_alignment/grpo.py` 中无缝扩展以下可插拔分支，丝毫不影响原有全部 `pytest` 单元测试：
>
> ```python
> # 1) 在 compute_group_normalized_rewards 中新增 "sqrt_mean" (alpha=0.5 幂次 MaxRL) 与 baseline="rloo"：
> if baseline == "mean":
>     advantages = grouped - group_mean
> elif baseline == "rloo":
>     # 留一法无偏基线: r_j - \mu_{-j} === (G / (G - 1)) * (r_j - \mu)
>     if group_size < 2:
>         raise ValueError("RLOO baseline requires group_size >= 2")
>     advantages = (float(group_size) / float(group_size - 1)) * (grouped - group_mean)
> elif baseline == "none":
>     advantages = grouped.clone()
>
> if advantage_normalizer == "sqrt_mean":
>     # alpha = 0.5 幂次难度重加权: 优化代理目标 2 * E_x[\sqrt{\eta(x)}]，兼具难题聚焦与低噪声
>     advantages = advantages / (torch.sqrt(group_mean.clamp(min=0.0)) + advantage_eps)
>
> # 2) 在 compute_policy_gradient_loss 中新增 "cispo" (MiniMax 梯度权重上界截断，官方 PDF 式 61)：
> elif importance_reweighting_method == "cispo":
>     ratio = torch.exp(log_ratio)
>     capped_weight = torch.clamp(ratio, max=1.0 + eps).detach()  # stopgrad! 仅作有界重要性系数
>     per_token_loss = -(capped_weight * adv * policy_log_probs)
>     clipped = ratio > (1.0 + eps)
> ```
>
> **创新方案一（$\alpha=0.5$ `sqrt_mean` Power-MaxRL）标准书面论述范本**：
> - **单变量改动说明**：锚定 Section 5 的 `Dr_GRPO`（$\alpha = 0$）与 `MaxRL`（$\alpha = 1$）两条常数归一化基线，保持 `baseline = "mean"`、`loss_normalization = "constant"`（$Z = 131072$）、`lr = 1e-5` 及 `r1_zero` 提示词完全不变，仅将 `advantage_normalizer` 替换为组均值的平方根 `"sqrt_mean"`，即 $A^{(i,j)} = \frac{r(y^{(i,j)}\mid x^{(i)}) - \mu_i}{\sqrt{\mu_i} + \varepsilon_{\text{adv}}}$。
> - **理论依据**：当 $Z = G, G \to \infty$ 时，$\mu_i \xrightarrow{\text{a.s.}} \eta(x)$，该估计器隐式施加的难度重加权函数为 $w_{0.5}(x) = \frac{1}{\sqrt{\eta(x)}}$，对应无偏优化幂平均代理目标 $J_\theta^{(0.5)} = 2\,\mathbb{E}_{x\sim\rho}\left[\sqrt{\mathbb{E}_{y\sim\pi_\theta}[r(y\mid x)]}\right]$。它在理论与有限样本行为上精准弥合了 `Dr_GRPO` 与 `MaxRL` 的短板：一方面相比 `Dr_GRPO`（$w=1$）单调上调了低通过率难题的梯度优先级，且在已掌握简单题（$\eta \to 1$）上避免了标准 GRPO `std` 分母的反向发散；另一方面在 $G=8$ 的 `1/8` 极难题上，将单条偶发猜中样本的正优势从 `MaxRL` 易引发噪声过拟合的 $+7.0$ 温和压缩至 $+2.47$，大幅降低了分母小样本估计方差。

---

### 4.2 选做补充导览：通用对话指令微调（Packed SFT）、直接偏好优化（DPO）与安全红队对齐税

在攻克了面向可验证数学/代码任务的**推理强化学习（RLVR）**全部必做模块后，如果你还希望打通面向**开放域通用对话与人类安全价值观对齐（Generalist Instruction Following & Safety Alignment，配套理论课 `Lec12`）**的完整技术栈，官方提供的选做补充讲义（`Supplement: Instruction Tuning and RLHF`）围绕 `Llama-3.1-8B` 构建了一条“**零样本多维评测基线 $\to$ 紧凑打包指令微调（Packed SFT）$\to$ 直接偏好优化（DPO）与安全红队测试**”的经典三阶流水线。这里为你浓缩其最核心的数学机制与我们实验室 `2 × RTX 3090 (24GB)` 集群的落地秘籍：

1. **序列紧凑打包指令微调（Packed SFT Dataset，`uv run pytest -k "test_packed_sft_dataset or test_iterate_batches"`）**：
   - 与数学 RL 中逐条 Padding 并用 `response_mask` 掩码不同，通用对话语料（如 `UltraChat-200K + SafetyTunedLlamas`）单条长短悬殊。为了榨干 GPU 有效算力消除 Padding 空转，Packed SFT 先将每条 `(prompt, response)` 套入 Alpaca 模板并拼接 `<|end_of_text|>` 分隔符串成一条长度为 $N_{\text{tok}}$ 的超长一维 Token 流 $T[0 \dots N_{\text{tok}}-1]$，再按固定上下文窗口 `seq_length` $= m$ 切分为**互不重叠**的连续块（丢弃末尾不足 $m$ 个标签的残余尾巴）：
   - **切片边界防越界契约**：总样本块数为 $K = \lfloor (N_{\text{tok}} - 1) / m \rfloor$（注意减 $1$ 是因为最后一个 `input_ids` 位置必须往右偏移 1 位取 `labels`！）；第 $i \in [0, K-1]$ 个样本返回 `input_ids = tokens[i*m : (i+1)*m]` 与右移一位的 `labels = tokens[i*m + 1 : (i+1)*m + 1]`。

2. **直接偏好优化（DPO，Rafailov et al., 2023，`uv run pytest -k test_per_instance_dpo_loss`）**：
   - **核心重参数化消元**：传统 RLHF 先在成对人类偏好数据 $(x, y_w \succ y_l)$（如 Anthropic `HH-RLHF` 的 `helpful` 与 `harmless` 四大子集）上用 Bradley-Terry 损失拟合显式奖励模型 $r_\phi(x, y)$，再跑带 KL 惩罚的在线 PPO：
     $$
     \max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}\left[r(x, y)\right] - \beta \, D_{\text{KL}}\left(\pi_\theta(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\right)
     $$
     该变分问题存在显式玻尔兹曼最优解 $\pi_r(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\left(\frac{1}{\beta} r(x, y)\right)$。反解出奖励函数 $r(x, y) = \beta \log \frac{\pi_r(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$ 并代入成对偏好差 $r(x, y_w) - r(x, y_l)$，极其难算的配分函数 $\beta \log Z(x)$ **正负精确抵消**，直接得到无需在线采样、无需奖励模型的单样本 DPO 损失：
     $$
     \ell_{\text{DPO}}\left(\pi_\theta, \pi_{\text{ref}}, x, y_w, y_l\right) = -\log \sigma\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)
     $$
     式中 $\pi_{\text{ref}}$ 为冻结的 SFT 参考模型，$\beta$ 为 KL 约束强度（默认 $\beta = 0.1$），$\sigma(z) = (1 + e^{-z})^{-1}$ 为 Sigmoid 函数（代码中务必用 ` -F.logsigmoid(...)` 保证极端负差值下的数值稳定性！），$y_w, y_l$ 分别为人类偏好的胜出回答（Chosen）与落败回答（Rejected）。
   - **提示词对数概率相消技巧与跨设备双卡部署**：实现 `per_instance_dpo_loss` 时，在同一模型下计算条件对数概率差 $\log \pi(y_w \mid x) - \log \pi(y_l \mid x)$ **严格等于无条件全序列对数概率差** $\log \pi(x \oplus y_w \oplus \text{EOS}) - \log \pi(x \oplus y_l \oplus \text{EOS})$（因为共享前缀 $\log \pi(x)$ 在减法中自动抵消，连 Prompt 掩码都省了，但切记末尾必须拼上 `tokenizer.eos_token` 否则模型学不会适时停止生成！）。在我们实验室单机 `2 × RTX 3090 (24GB)` 上训 `8B` 级模型时，将训练模型 $\pi_\theta$（`BF16` 约 `16 GB`）放在 `cuda:0`、冻结参考模型 $\pi_{\text{ref}}$（`BF16` + `torch.no_grad()`）放在 `cuda:1`，并用状态开销仅半份的 `torch.optim.RMSprop(lr=1e-6)`（或 `bitsandbytes` 8-bit `AdamW`）配合梯度累积，注意把 `cuda:1` 算出的参考对数概率差 `.to(policy_device)` 搬回 `cuda:0` 相减，即可在 24GB 显存内丝滑跑通！
   - **对齐税（Alignment Tax）全局视野**：评测对比 `Zero-Shot` $\to$ `SFT` $\to$ `DPO` 在四大基准上的演化会清晰揭示后训练的经典权衡——SFT 与 DPO 能让指令遵循胜率（`AlpacaEval`）与恶意请求拒答安全率（`SimpleSafetyTests`）实现跨越式飙升，但过强的安全拒答与表面文风偏好约束往往会在 `MMLU` 知识问答或 `GSM8K` 数学推理上带来轻微的分数回落（即“对齐税”），这恰恰凸显了将**通用对话 SFT/DPO** 与我们本篇深耕的 **RLVR 可验证推理强化学习** 协同结合的现代后训练全景逻辑！

### 本章小结

- **受控算法创新方法论**：优秀的强化学习改进建立在对估计器偏差、有限样本分母噪声与裁剪梯度死区的精准数学诊断之上（如用 $\alpha \in (0,1)$ 幂次均值平滑 MaxRL 小样本方差，或用 CISPO 权重截断消除 PPO 越界梯度死区），并始终遵循固定其余超参的**单变量受控多随机种子验证**。
- **后训练对齐双翼**：面向客观可验证推理（数学、代码、逻辑）的 **RLVR（GRPO / Dr. GRPO / MaxRL / GSPO）** 与面向主观人类偏好及安全边界的 **Packed SFT + DPO** 共同构成了现代大模型后训练（Post-Training）的完整双翼。

---

## 总结与延伸：从手搓第一个 BPE 分词器到驾驭现代大模型 RLVR 全栈闭环

### 1. 本篇（`A5-03`）核心算法机制与全部官方验收命令速查总表

至此，我们已经完整攻克了 2026 春季版 **Assignment 5 Section 5–7** 的全部理论推导、组件编码与多卡实验体系。下表浓缩了本篇所有算法变体的数学指纹与一键回归验收命令：

| 模块 / 问题标识 | 核心数学机制 / 参数指纹 | 官方一键回归测试与实验入口 |
| :--- | :--- | :--- |
| **Dr. GRPO 组归一化与常数聚合** | `baseline="mean", advantage_normalizer="none", loss_normalization="constant"` ($Z=BGL$)：消除负优势按长度摊薄的长度黑客偏置 | `uv run pytest -k "compute_group_normalized_rewards_drgrpo or test_aggregate_loss_across_microbatch_constant"` |
| **拒绝采样微调 RFT (EI)** | `baseline="none", advantage_normalizer="none", loss_normalization="constant"`：二值奖励下与无基线 REINFORCE 恒等，无负向推力、高方差但反向极省算力 | 复用 `grpo_train_step`（自动剪除全部 $r=0$ 轨迹） |
| **MaxRL 最大似然强化学习** | `baseline="mean", advantage_normalizer="mean"`：渐近重加权 $w(x) = 1/\eta(x)$，等价于优化 $\nabla_\theta \mathbb{E}_x[\log \eta(x)]$ 重仓低通过率难题 | `uv run pytest -k compute_group_normalized_rewards_maxrl` |
| **零优势序列剪枝与微批守恒** | `keep = advantages != 0`：前向之前剪除全对/全错组；`"sequence"` 模式重加权分母锚定原始 `orig_batch_size`，`"constant"` 模式不额外缩放 | `uv run pytest -k test_grpo_train_step_variants_on_policy` |
| **Off-Policy Token 级重加权与裁剪** | `"noclip"`：$-A w_t$；`"grpo"`：$-\min(A w_t, A\operatorname{clip}(w_t, 1-\varepsilon, 1+\varepsilon))$（$\varepsilon=0.2$），优化单步替换混合代理策略并封顶方差 | `uv run pytest -k test_compute_policy_gradient_loss_off_policy` |
| **Off-Policy GSPO 序列几何均值裁剪** | `"gspo"`：$s = \exp(\frac{1}{L}\sum_t \operatorname{mask}_t \log w_t)$（$\varepsilon=3\times 10^{-4}$），对数域掩码均值防溢出，保持整句梯度一致性并压低词级跳变噪声 | `uv run pytest -k test_compute_policy_gradient_loss_off_policy_gspo` |
| **全参数 Off-Policy 训练步与全套回归** | 预提 `no_grad` 快照 `old_log_probs` + 按组连续切分 `32×` 小批次（`256 -> 32 × 8`） | `uv run pytest -k "grpo"`（一键全绿跑通 A5 全套 RL 单测！） |

### 2. Assignment 5 推理强化学习全栈数据流架构总图

下面的 Mermaid 架构图将 `A5-01`（vLLM 评测与验证器）、`A5-02`（双卡同步与标准 GRPO）与本篇 `A5-03`（五大变体、零优势剪枝与 `32×` 离策略 Token/GSPO 裁剪）的所有张量与控制流串联成一张完整工程蓝图：

```mermaid
flowchart TD
    subgraph GPU1["GPU 1: VLLMServer 推理与采样引擎"]
        Sync["sync_policy_weights(policy) — 单机双卡 PCIe/NCCL 毫秒级快照 π0"]
        Gen["generate_completions (32 prompts × G=8, temp=1.0, min_tokens=4) — 产出 256 条按组连续轨迹"]
        Sync --> Gen
    end

    subgraph CPU_Prep["CPU / 快照预处理层"]
        GroupSplit["按完整问题组切分为 M 个训练批 (On-Policy: M=1 | 32× Off-Policy: M=32, 每步 1 组=8 条)"]
        OldLP["当 method != none 时: 更新前于 policy.eval() + no_grad 下一次性预计算 M 块 old_log_probs"]
        Gen --> GroupSplit --> OldLP
    end

    subgraph StepLoop["GPU 0: grpo_train_step 单步更新内核 (循环执行 m = 1..M 步)"]
        Reward["1. compute_rollout_rewards — r1_zero_reward_fn 校验标签格式与数学答案等价性"]
        Adv["2. compute_group_normalized_rewards — baseline (mean/none/rloo) + normalizer (std/none/mean/sqrt_mean)"]
        Prune["3. 零优势序列剪枝 keep = (advantages != 0) — 若 kept == 0 零损失跳过更新，否则同步切片全部张量"]
        Fwd["4. 自适应微批次循环 (固定 microbatch_size) — get_response_log_probs 产出 log πθ 与 token_entropy"]
        Loss["5. compute_policy_gradient_loss — none | noclip | grpo (Token 级 ε=0.2) | gspo (序列几何均值 ε=3e-4)"]
        Agg["6. aggregate_loss_across_microbatch — sequence (乘 cur_mb / orig_batch) | constant (掩码总和 / Z)"]
        Step["7. clip_grad_norm_(max_grad_norm=1.0) → optimizer.step() & zero_grad()"]

        Reward --> Adv --> Prune --> Fwd --> Loss --> Agg --> Step
    end

    OldLP --> Reward
    Step -. "完成 M 步离策略复用后进入下一轮采样与定期 1024 题验证" .-> Sync
```

### 3. 全系列 13 篇收官寄语：回望 Stanford CS336“从零造大模型”的五大里程碑

合上这篇 `A5-03`，你也正式走完了 **Stanford CS336: Language Modeling from Scratch（2026 春季版）** 全部五大作业、13 篇深度实战讲义的完整征程！不妨花半分钟回望你亲手一行行敲出来的全栈基座——没有任何黑盒 `Trainer` 魔法，每一块砖石都在你的掌控之中：

1. **基座原语（`Assignment 1: Basics`）**：从 Unicode 字节流手搓多进程预分词与 BPE 词表合并，从零搭建 `RMSNorm`、`RoPE`、`SwiGLU`、因果多头注意力、交叉熵数值稳定 `logsumexp` 与手写 `AdamW` + 余弦退火训练循环；
2. **分布式与算子系统（`Assignment 2: Systems`）**：深入 GPU HBM/SRAM 存储层级，用 PyTorch 与 **Triton** 编写前反向分块融合 **FlashAttention-2** 内核，并亲手实现通信与反向计算重叠的分桶 **DDP** 及切分优化器状态的 **ZeRO-1 (`ShardedOptimizer`)**；
3. **算力扩展定律（`Assignment 3: Scaling Laws`）**：在严格 FLOPs 预算约束下查询与拟合 IsoFLOPs 二次曲线及 Chinchilla 幂律曲面，用小算力实验精准预测万亿级训练的最优参数量 $N^*(C)$ 与数据量 $D^*(C)$；
4. **百亿级数据工程（`Assignment 4: Data`）**：从原始 Common Crawl WET 网页流出发，构建 `Resiliparse` 正文剥离、`fastText` 语种/毒性/维基质量多级漏斗分类、Gopher 启发式清洗、正则 PII 脱敏、64-bit 定长哈希精确行消重与 **MinHash + LSH + 并查集** 亚线性模糊文档去重，并用下游 Paloma 困惑度闭环验证“数据质量即模型上限”；
5. **后训练对齐与推理强化学习（`Assignment 5: Alignment & Reasoning RL`）**：搭建 `PyTorch + vLLM` 双卡异构推理训练引擎，贯通从 `GRPO`、`Dr. GRPO`、`RFT`、**2026 前沿 `MaxRL`** 到 **`32× Off-Policy GSPO`** 序列级几何平均裁剪的现代 `R1-Zero` 类强化学习核心算法栈！

**下一步进阶探索建议**：
- **走向多轮工具调用与代码沙箱 RLVR**：把本篇的 `r1_zero_reward_fn` 替换为受限 Docker 代码单测执行器或搜索引擎沙箱，你就拥有了一个标准的 Agentic RL 训练框架；
- **异步流水线 RL 系统优化**：在我们实验室 `12 × RTX 3090` 集群上，尝试将 `1` 张推理卡扩展为 `2–4` 张并行 `vLLM` 采样 Worker、配合异步 Ring-Buffer 持续喂给训练节点，体验结合本篇 `GSPO / CISPO` 裁剪控制最大策略滞后步数（Staleness Bound $k_{\max}$）的工业级异步 RL 架构（如 DeepSeek / Seed / verl 异步流水线）。祝你在大模型底层系统与算法的探索之路上乘风破浪！
