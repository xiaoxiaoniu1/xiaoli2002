# A1-03：损失函数、AdamW 优化器与训练循环实战（Log-Sum-Exp / 余弦退火 / 梯度裁剪 / Memmap 数据流）

- **笔记标识**：`A1-03`（Assignment 1: Basics · 第三篇）
- **对应官方题面**：Stanford CS336（Spring 2026）Assignment 1 PDF `Section 4 (Training a Transformer LM)` & `Section 5 (Training loop)`
- **关联单元测试**：`tests/test_nn_utils.py`、`tests/test_optimizer.py`、`tests/test_data.py`、`tests/test_serialization.py`（统一通过 `tests/adapters.py` 接线）
- **精讲视频来源**：Bilibili [零基础手搓大模型 · 跟着斯坦福公开课 CS336（P8–P15：训练损失、优化器与完整训练循环）](https://www.bilibili.com/video/BV1NV8t6AE4T?p=8)（BV 号：`BV1NV8t6AE4T`，分 P：`P8`–`P15`，合计时长：`01:09:21` / `4161.7` 秒）
- **字幕与证据来源**：B 站原片时间轴对齐字幕、1080P 关键帧白板逐帧视觉核验、2026 春季官方 Starter Repo 测试契约
- **生成日期**：2026-12-26
- **配图资源目录**：`assets/A1-03-优化器与训练循环`
- **前后篇导航**：返回总目录 [00-CS336五大作业实战总目录与实验室集群运行指南](../00-CS336五大作业实战总目录与实验室集群运行指南.md) | 配套理论讲义 [Lec02-PyTorch基础与训练资源核算](../../课程/Lec02-PyTorch基础与训练资源核算.md) | 上一篇 [A1-02-现代Transformer语言模型组件与组装实战](A1-02-现代Transformer语言模型组件与组装实战.md) | 下一篇 [A1-04-资源核算与TinyStories_OWT完整训练生成实验](A1-04-资源核算与TinyStories_OWT完整训练生成实验.md)

![原视频封面](assets/A1-03-优化器与训练循环/cover.jpg)

---

## 一、从静态网络骨架到动态参数演化：语言模型训练闭环全景

在前两篇实战讲义中，我们已经打通了现代大语言模型的两大静态基石：第一篇（`A1-01`）构建了字节级 BPE 分词器，能够将任意原始英文或代码语料无损编码为一维整数 Token ID 序列；第二篇（`A1-02`）从零组装了融合 Pre-RMSNorm、RoPE 旋转位置编码、因果多头自注意力与 SwiGLU 前馈网络的 `TransformerLM`，能够接收形状为 `(batch_size, seq_len)` 的输入索引张量，并行吐出形状为 `(batch_size, seq_len, vocab_size)` 的未归一化预测分数（Logits）。

然而，刚完成随机初始化的 `TransformerLM` 只是一具静态的数学骨架，它在词表上的输出分布近乎均匀噪声。要让这具骨架真正从数亿乃至数千亿 Token 语料中习得语法结构、世界知识与推理模式，我们必须搭建一套**数值稳定、显存可控、支持容错恢复的动态训练基础设施（Training Infrastructure）**。

![语言模型五步闭环训练管线与代码顶层骨架](assets/A1-03-优化器与训练循环/training_pipeline_overview.png)

来源时间：[00:00:15–00:02:50](https://www.bilibili.com/video/BV1NV8t6AE4T?p=8&t=15) — 读图要点：左侧虚线框展示了单步训练的五大核心环节——从 `get_batch` 构造右移一位的自回归配对序列 `(x, y)`，经 `TransformerLM` 前向输出 `(B, S, V)` 维 Logits，送入交叉熵损失函数凝练为标量 `loss`，触发 `loss.backward()` 反向传播求解各层梯度 $\nabla\theta$，最后由 `AdamW` 优化器原地更新参数；右侧伪代码展示了包含周期性验证与检查点序列化的主循环结构。

### 1.1 自回归训练一步迭代的张量契约与数据流不变量

把整套预训练主循环拆开，每一次迭代（Iteration / Step）都在严格维护以下五步张量变换与状态流转：

1. **零拷贝批次采样（Data Loading）**：从磁盘虚拟内存映射（`np.memmap`）的一维长序列中随机抽取 $B$ 个合法起点，切片出输入序列 $x \in \{0, \dots, V-1\}^{B \times S}$ 与整体向右偏移 1 个 Token 的目标序列 $y \in \{0, \dots, V-1\}^{B \times S}$。一条长度为 $S$ 的上下文序列实际上同时包含了 $S$ 个前缀预测子任务（位置 $1$ 预测位置 $2$，……，位置 $S$ 预测位置 $S+1$）。
2. **前向传播（Forward Pass）**：将 $x$ 喂入 `TransformerLM`，借助因果掩码防止未来信息泄露，单次矩阵并行计算即可得到全部 $B \times S$ 个位置的预测 Logits 张量 $O \in \mathbb{R}^{B \times S \times V}$。
3. **数值稳定损失评估（Cross-Entropy Loss）**：在词表维度 $V$ 上度量预测分布 $\text{softmax}(O_{b,i})$ 与真实标签 $y_{b,i}$ 之间的负对数似然。通过 Log-Sum-Exp 恒等变换消除指数上下溢风险，对全批次 $B \times S$ 个预测位置取算术平均，输出零维标量张量 $\mathcal{L} \in \mathbb{R}$。
4. **反向求导与全局梯度裁剪（Backward & Gradient Clipping）**：清空旧梯度后调用 `loss.backward()`，PyTorch 自动微分引擎沿计算图反向填充每个可学习参数的 `p.grad`。在迈出更新步之前，计算全模型所有参数梯度的联合全局 $\ell_2$ 范数 $\|g\|_2$，一旦超出阈值 $M$ 便按比例等向缩放，拦截异常脏样本引发的梯度爆炸。
5. **动态学习率调度与有状态参数更新（LR Schedule & AdamW Step）**：根据当前步数 $t$ 由带线性预热的余弦退火函数算出当步学习率 $\alpha$，写入优化器参数组；随后 `AdamW.step()` 更新每个参数的一阶矩 $m$ 与二阶矩 $v$，执行偏置修正后的自适应梯度步与**解耦权重衰减（Decoupled Weight Decay）**。

### 1.2 本篇覆盖的 2026 官方任务清单与防剧透阅读指南

本篇完整覆盖 2026 春季官方 PDF **Section 4 与 Section 5** 的全部 8 项训练基础设施与实验分析任务（注：Section 4.3 末尾的纯理论显存/算力代数推导题 `Problem (adamw_accounting)` 将与 `Problem (transformer_accounting)` 合并在下一篇 [A1-04-资源核算与TinyStories_OWT完整训练生成实验](A1-04-资源核算与TinyStories_OWT完整训练生成实验.md) 中集中精讲，本篇第 3 节会先行建立其 16 Bytes/参数的工程显存直觉）：

| 章节归属 | 官方题目名称（Problem ID） | 分值 | `tests/adapters.py` 对接钩子 | 官方验收单测命令 |
| :--- | :--- | :---: | :--- | :--- |
| Section 4.1 | `Problem (cross_entropy)` | 1 pt | `run_cross_entropy` | `uv run pytest -k test_cross_entropy` |
| Section 4.2 | `Problem (learning_rate_tuning)` | 1 pt | 书面实验观察与机理分析 | 独立脚本运行 10 步对比 `1e1 / 1e2 / 1e3` |
| Section 4.3 | `Problem (adamw)` | 2 pts | `get_adamw_cls` | `uv run pytest -k test_adamw` |
| Section 4.4 | `Problem (learning_rate_schedule)` | 1 pt | `run_get_lr_cosine_schedule` | `uv run pytest -k test_get_lr_cosine_schedule` |
| Section 4.5 | `Problem (gradient_clipping)` | 1 pt | `run_gradient_clipping` | `uv run pytest -k test_gradient_clipping` |
| Section 5.1 | `Problem (data_loading)` | 2 pts | `run_get_batch` | `uv run pytest -k test_get_batch` |
| Section 5.2 | `Problem (checkpointing)` | 1 pt | `run_save_checkpoint` / `run_load_checkpoint` | `uv run pytest -k test_checkpointing` |
| Section 5.3 | `Problem (training_together)` | 4 pts | 完整命令行主脚本 `train.py` | 实验室 RTX 3090 单卡端到端烟雾测试 |

> [!important] 三层防剧透递进学习法（零焦虑独立通关）
> 为兼顾独立编码锻炼与深度排错参考，本篇对每一道实战题均严格执行三层折叠隔离：
> 1. **默认展开层**：深入推导数学原理、拆解 `adapters.py` 维度/类型契约、提供实验室 Slurm 集群执行建议与**高频挂单测踩坑清单**。读完本层即可打开 IDE 独立动手编写代码。
> 2. **一级折叠提示框（`> [!tip]-`）**：卡壳超过 15 分钟时点开，仅提供分步算法骨架与 PyTorch 关键算子签名，不泄露完整代码。
> 3. **二级折叠参考答案框（`> [!example]-`）**：跑通单测后点开核对（或排错对照），内含工业级完整参考实现、`adapters.py` 接线代码及**极小张量手推逐行状态追踪**。

---

## 二、数值稳定交叉熵损失与困惑度（Section 4.1）

### 2.1 自回归负对数似然与朴素 Softmax+Log 的上下溢灾难

给定由长度为 $m+1$ 的 Token 序列组成的训练集 $D$，Transformer 语言模型在单次前向传播中会同时为位置 $i = 1, \dots, m$ 输出未归一化的词表打分向量（Logits）$o_i \in \mathbb{R}^{V}$（其中 $V = \text{vocab\_size}$）。模型将前缀 $x_{1:i}$ 条件下预测下一个真实 Token $x_{i+1}$ 的条件概率建模为 Softmax 分布中的第 $x_{i+1}$ 分量：

$$
p_\theta(x_{i+1} \mid x_{1:i}) = \text{softmax}(o_i)[x_{i+1}] = \frac{\exp(o_i[x_{i+1}])}{\sum_{a=1}^{V} \exp(o_i[a])}
$$

式中各符号的物理含义与量纲如下：
- $o_i \in \mathbb{R}^{V}$：模型在序列第 $i$ 个位置输出的词表维实数向量（Logits），可正可负，无量纲；
- $x_{i+1} \in \{0, 1, \dots, V-1\}$：第 $i$ 个位置对应的真实下一个 Token 在词表中的整数下标（公式求和号 $a=1\dots V$ 为数学 1-indexed 记号，PyTorch 张量实现中为 `0` 至 `V-1`）；
- $p_\theta(x_{i+1} \mid x_{1:i}) \in (0, 1)$：模型分配给真实目标 Token 的归一化条件概率。

极大似然估计要求最大化整个语料库上真实序列的联合条件概率，等价于最小化其平均**负对数似然（Negative Log-Likelihood, NLL）**，即标准交叉熵损失函数（官方 PDF 式 16）：

$$
\ell(\theta; D) = \frac{1}{|D| \, m} \sum_{x \in D} \sum_{i=1}^{m} \ell_i(o_i, x_{i+1}), \qquad \ell_i(o_i, x_{i+1}) = -\log \frac{\exp(o_i[x_{i+1}])}{\sum_{a=1}^{V} \exp(o_i[a])}
$$

式中新增符号含义如下：
- $|D|$：批次或数据集中的样本序列条数（即 `batch_size`，$B$）；
- $m$：每条样本序列参与预测的上下文长度（即 `context_length`，$S$）；
- $\ell_i(o_i, x_{i+1}) \in [0, +\infty)$：单个预测位置上的交叉熵损失，自然对数底为 $e$，单位为奈特（nats）。

为什么**严禁**直接调用上一篇写好的 `softmax(o_i)` 再套一层 `-torch.log(...)`？因为在 IEEE 754 浮点数表示下，两步分离写法会同时触发**上溢（Overflow）**与**致命下溢（Underflow）**双重灾难：

1. **大数指数上溢（`test_cross_entropy` 显式必测项！）**：在 FP32（单精度）与 BF16（脑浮点，指数位同为 8 bit）中，最大可表示正数约为 $3.4 \times 10^{38}$。由于 $\ln(3.4 \times 10^{38}) \approx 88.72$，只要某个 Logit 分量超过 `89`（官方单元测试 `test_cross_entropy` 专门构造了 `large_inputs = 1000.0 * inputs`，数值高达 `963.9`！），直接算 $\exp(963.9)$ 会瞬间溢出为 `+inf`，进而导致 $\frac{+\infty}{+\infty} = \text{NaN}$。
2. **极小概率下溢变零（即便平移了 Softmax 也无法幸免！）**：这是初学者最容易掉进的隐蔽陷阱！假设你在 `softmax` 内部已经减去了最大值 $m_i = \max_a o_i[a]$，彻底消除了分子分母的上溢。但如果模型在训练初期对某个真实目标 Token 预测极差，使得目标与最大值的分差 $o_i[x_{i+1}] - m_i = -120$：
   - 在 `softmax` 函数内部，FP32 的最小非规格化正数约为 $1.4 \times 10^{-45}$（对应 $\exp(-103.97)$；若是 BF16 则在 $\exp(-92)$ 附近即归零）。于是 `softmax` 计算出的目标概率 $\exp(-120)$ 在浮点寄存器中会**直接下溢舍入为精确的 `0.0`**！
   - 紧接着在外层调用 `torch.log(0.0)`，前向输出立刻变成 **`-inf`（负无穷）**，损失值变为 `+inf`；更糟糕的是，反向传播对 $\log(p)$ 求导产生的 $\frac{1}{p} = \frac{1}{0.0}$ 会与上游项相乘产生 **`NaN` 梯度**，瞬间污染全模型权重！

### 2.2 Log-Sum-Exp 恒等式化简、torch.gather 任意前导维索引与困惑度 PPL

要同时根治上溢和下溢，核心思想只有八个字：**平移最大值，对数消指数**。

首先，记当前位置词表维度的最大打分为 $m_i = \max_{1 \le a \le V} o_i[a]$。将交叉熵定义式中的分子与分母同时乘以 $\exp(-m_i)$，分数值保持严格恒等：

$$
\ell_i = -\log \frac{\exp(o_i[x_{i+1}] - m_i)}{\sum_{a=1}^{V} \exp(o_i[a] - m_i)}
$$

接下来，**绝不先算出分子的指数值**，而是直接利用对数商法则 $-\log \frac{A}{B} = -\log A + \log B$ 将分子与分母拆开，让分子上的 $\log$ 与 $\exp$ 当场解析抵消：

$$
\ell_i = -\log \exp\bigl(o_i[x_{i+1}] - m_i\bigr) + \log \sum_{a=1}^{V} \exp\bigl(o_i[a] - m_i\bigr) = -\bigl(o_i[x_{i+1}] - m_i\bigr) + \log \sum_{a=1}^{V} \exp\bigl(o_i[a] - m_i\bigr)
$$

审视化简后的 **Log-Sum-Exp（LSE）核心实现式**，它的数值性质堪称完美：
- **分子项彻底线性化**：第一项 $-(o_i[x_{i+1}] - m_i) = m_i - o_i[x_{i+1}]$ 纯粹是两个浮点数的普通减法！哪怕目标与最大值的分差是 $-10000$，第一项也能精确算出 $+10000.0$，永远不可能发生 $\exp(-10000) \to 0 \to \log(0) = -\infty$ 的下溢崩溃。
- **分母和严格有界于 $[1, V]$**：在第二项求和号内部，由于对所有 $a$ 都有 $o_i[a] - m_i \le 0$，每一项 $\exp(o_i[a] - m_i)$ 都严格落在 $(0, 1]$ 区间内，绝无可能上溢；且至少存在一个取到最大值的位置 $a^* = \arg\max_a o_i[a]$ 满足 $\exp(o_i[a^*] - m_i) = \exp(0) = 1$！因此，求和结果 $\sum_{a=1}^{V} \exp(o_i[a] - m_i)$ 必然满足：

$$
1 \le \sum_{a=1}^{V} \exp\bigl(o_i[a] - m_i\bigr) \le V
$$

对一个严格落在 $[1, V]$ 之间的实数取自然对数 $\log(\cdot)$，结果恒落在 $[0, \ln V]$ 之间，既不会遇到 $\log(0)$，也不会遇到 $\log(+\infty)$！

![交叉熵Log-Sum-Exp五步推导与逐Token目标分值并行抽取图解](assets/A1-03-优化器与训练循环/cross_entropy_lse_derivation_and_parallel_targets.png)

来源时间：[00:04:40–00:08:35](https://www.bilibili.com/video/BV1NV8t6AE4T?p=8&t=280) — 读图要点：左栏完整展示了从 Softmax 负对数似然出发、分子分母同除 $\exp(m_i)$ 直至化简为无下溢线性差项加有界对数和的五步代数推导；右栏以语料“我喜欢训练大模型”在位置 $i=1$（输入“我”预测目标“喜欢”）为例，展示了词表最大值 $m_1 = 9.5$ 与目标分值 $o_1[x_2] = 9.5$ 的定位过程，以及在三维批次张量 $O \in \mathbb{R}^{B \times S \times V}$ 上沿最后一维并行提取 `target_logit[b, i] = O[b, i, Y[b, i]]` 的维度对齐关系。

在工程实现中，如何从带有**任意数量前导批次维度**（例如二维 `(N, V)`、三维 `(B, S, V)` 甚至四维多采样张量）的 `inputs` 中，无循环地一次性抽出每个位置的真实目标分值 $o_{\dots}[y_{\dots}]$？最通用、最地道的算子是 `torch.gather`：
- `torch.gather(input, dim=-1, index=...)` 要求 `index` 的维度阶数（ndim）与 `input` 完全一致，且除索引轴 `dim=-1` 外其余各维长度一一相等。
- 假设 `inputs` 形状为 `(..., V)`，对应的 `targets` 形状为 `(...)`。我们只需用 `targets.unsqueeze(-1)`（或 `targets[..., None]`）在末尾扩出一维得到 `(..., 1)`，沿 `dim=-1` 调用 `torch.gather` 抽出形状为 `(..., 1)` 的目标分值，再用 `.squeeze(-1)` 还原为 `(...)`，即可在不展平、不关心前导维个数的情况下完成全并行提取！

#### 困惑度（Perplexity, PPL）的信息论物理意义

训练期间优化器直接对交叉熵损失 $\mathcal{L}$ 求梯度即可，但在评估与横向对比语言模型质量时，学术界与工业界习惯汇报**困惑度（Perplexity）**（官方 PDF 式 18）：

$$
\text{Perplexity} = \exp\left( \frac{1}{m} \sum_{i=1}^{m} \ell_i \right) = \exp(\mathcal{L})
$$

为什么要多套一层指数 $\exp(\mathcal{L})$？它有着极其直观的信息论几何解释——**模型在预测下一个词时的“等效均匀分支数（Effective Branching Factor）”**：
- 假设词表大小 $V = 10000$（如本作业的 TinyStories 词表），未训练的随机初始化模型对所有词赋予近乎相等的概率 $1/V$，此时单步交叉熵 $\ell_i \approx -\ln(1/10000) = \ln(10000) \approx 9.2103$，对应的困惑度 $\text{PPL} = \exp(\ln 10000) = 10000$——物理含义正是“模型面对下一个词时，犹如在 $10000$ 个等概率候选中盲猜”。（这也是检验你的 `train.py` 初始化是否正常的黄金标尺：第 0 步初始 Loss 必须贴近 $\ln V$！）
- 当你在 `A1-04` 把 TinyStories 验证集交叉熵降到官方达标线 $\mathcal{L} = 1.45$ 时，对应的困惑度为 $\text{PPL} = \exp(1.45) \approx 4.26$——意味着模型每预测一个 Token 的平均不确定性，已经收缩到仅相当于在约 **4.3 个等可能候选词**中做选择！

> [!note] 延伸解释：分词粒度对交叉熵与困惑度的耦合影响
> 务必注意，上述 $\mathcal{L}$ 与 $\text{PPL}$ 都是**逐 Token 平均（Per-token）**指标。若更换了不同 `vocab_size` 的 BPE 分词器，同一段英文被切分出的 Token 数量 $m$ 会发生变化（大词表切出的 Token 更少、单 Token 承载信息熵更高，故单 Token 交叉熵与 PPL 天然偏大）。因此，**只有在相同分词器下对比 Per-token Loss / PPL 才有意义**；跨分词器对比必须换算为总负对数似然除以原始字节数的 **Bits-Per-Byte（BPB）**：$\text{BPB} = \frac{\sum_{i=1}^m \ell_i}{N_{\text{bytes}} \cdot \ln 2}$。

### 2.3 Problem (`cross_entropy`)：接口契约、高频踩坑与三层递进实战

#### 1. `adapters.py` 接线契约与集群验收命令

- **官方钩子位置**：`tests/adapters.py` 中的 `run_cross_entropy(inputs, targets)`。
- **输入输出精确契约**：

| 参数 / 返回值 | 类型与形状注解（`jaxtyping`） | 语义与边界约束 |
| :--- | :--- | :--- |
| `inputs` | `Float[Tensor, " ... vocab_size"]` | 未归一化预测 Logits；尽管 `adapters.py` 注释写为 `"batch_size vocab_size"`，但题面明确要求**支持任意数量的前导批次维**（如 `(B, V)` 或 `(B, S, V)`），词表维度恒在最后一维 `dim=-1`。 |
| `targets` | `Int[Tensor, " ..."]` | 真实类别整数索引张量，形状与 `inputs.shape[:-1]` 完全一致，元素取值范围 `[0, vocab_size - 1]`（可能为 `int32` 或 `int64`）。 |
| **返回值** | `Float[Tensor, ""]` | 全批次所有样本/序列位置交叉熵损失的算术平均值（零维标量 Tensor，保留计算图以支持 `.backward()`）。 |

- **实验室服务器验收命令**：
  在集群工作目录 `/data/home/xli/cs336/assignment1-basics` 下，本题纯属轻量级张量测试，无需占用 GPU 节点即可秒级验通；若需在计算节点联调 BF16/CUDA 行为，可通过 `srun` 申请单卡测试：

```bash
# 登录节点或本地 CPU 秒级运行单测（覆盖常规数值 + 1000x 极端大数防溢出测试）
cd /data/home/xli/cs336/assignment1-basics
uv run pytest -k test_cross_entropy
```

> [!warning] 高频踩坑自检清单（写代码前逐条核对！）
> 1. **BF16 混合精度下未升 FP32 导致归约精度塌缩**：在后续开启 `torch.autocast("cuda", dtype=torch.bfloat16)` 训练时，`inputs` 会以 `bfloat16` 进入损失函数。BF16 仅有 7 位尾数（约 2~3 位十进制有效数字），在词表维度 $V = 50257$ 上做 `exp(...).sum(dim=-1)` 会产生严重的”大数吃小数”舍入误差！**工业级实现必须在函数入口先执行 `logits = inputs.to(torch.float32)`，全程以 FP32 计算交叉熵！**
> 2. **误用 `inputs[targets]` 代替 `torch.gather`**：像 `inputs[targets]` 这样直接方括号索引，只会在**第 0 维**按行切片，得到完全错误的形状与数值；若用 `inputs[torch.arange(N), targets]` 则只能处理二维张量，遇到三维 `(B, S, V)` 直接报错。使用 `torch.gather(..., dim=-1, index=targets.long().unsqueeze(-1)).squeeze(-1)` 才能通吃任意前导维度且兼容 `int32` 标签！
> 3. **`torch.max(dim=-1)` 返回命名元组（NamedTuple）而非纯 Tensor**：带 `dim` 参数调用 `x.max(dim=-1)` 返回的是 `(values, indices)` 二元组，直接拿它参与减法会抛出 `TypeError: unsupported operand type(s) for -: 'Tensor' and 'torch.return_types.max'`。应使用 `x.max(dim=-1, keepdim=True).values` 或 `torch.amax(x, dim=-1, keepdim=True)`。
> 4. **减去最大值时漏掉广播维度对齐**：若求最大值时未设 `keepdim=True`，得到的 `max_logits` 形状为 `(...)`，直接写 `inputs - max_logits` 会因最后一维 `V != S` 触发广播维度报错。保持 `keepdim=True` 让 `max_logits` 形状为 `(..., 1)` 最省心。
> 5. **严禁直接调 `F.cross_entropy` 或 `torch.log_softmax` 偷懒**：本题考察手写 Log-Sum-Exp 底层算子组合，请仅使用基础张量运算（`amax`/`max`、减法、`gather`、`exp`、`sum`、`log`、`mean`）完成。

#### 2. 防剧透分步提示与完整参考实现

> [!tip]- 卡壳点我：分步实现思路与关键算子提示（不含完整答案）
> 1. **第一步（精度提升与求词表最大值）**：先将 `inputs` 转为 `torch.float32`。调用 `torch.amax(logits, dim=-1, keepdim=True)`（或 `.max(dim=-1, keepdim=True).values`）拿到形状为 `(..., 1)` 的最大值张量 $m$。
> 2. **第二步（整体平移复用中间张量）**：直接令 `shifted = logits - m`（形状仍为 `(..., vocab_size)`）。这样做有一个妙处：`shifted` 在真实目标位置的分量恰好就是 $o_i[x_{i+1}] - m_i$，无需再单独让 `target_logits` 减一次 `m`！
> 3. **第三步（抽取平移后的目标分值）**：将 `targets` 转为 `torch.long` 并 `.unsqueeze(-1)` 变为 `(..., 1)`，用 `torch.gather(shifted, dim=-1, index=...).squeeze(-1)` 抽出形状为 `(...)` 的平移目标分值。
> 4. **第四步（计算对数指数和并求全批均值）**：对 `shifted` 依次执行 `torch.exp(shifted).sum(dim=-1)` 再套 `torch.log(...)`，得到形状同为 `(...)` 的对数分母项。将 `-target_shifted + log_sum_exp` 逐元素相加后调用 `.mean()` 返回标量。

> [!example]- 对照点我：完整参考实现代码、`adapters.py` 接线与逐行状态追踪
> 下面给出建议放入 `cs336_basics/nn_utils.py` 的工业级参考实现及 `tests/adapters.py` 接线代码：
>
> ```python
> # 文件路径建议：cs336_basics/nn_utils.py
> from __future__ import annotations
> import torch
> from jaxtyping import Float, Int
> from torch import Tensor
>
>
> def cross_entropy(
>     inputs: Float[Tensor, " ... vocab_size"],
>     targets: Int[Tensor, " ..."],
> ) -> Float[Tensor, ""]:
>     """数值稳定的交叉熵损失实现（支持任意前导批次维与混合精度自动升 FP32）。"""
>     # 1. 统一升至 FP32，防止 BF16/FP16 在大词表 exp 求和时精度损失或溢出
>     logits = inputs.to(torch.float32)
>
>     # 2. 沿词表维度提取最大值 m: (..., vocab_size) -> (..., 1)，随后原地平移得到 o - m
>     max_logits = torch.amax(logits, dim=-1, keepdim=True)
>     shifted_logits = logits - max_logits  # (..., vocab_size)，所有元素 <= 0
>
>     # 3. 用 gather 沿最后一维抽取平移后的目标分值 (o_y - m): (..., 1) -> (...)
>     target_index = targets.to(torch.long).unsqueeze(-1)
>     shifted_target_logits = torch.gather(shifted_logits, dim=-1, index=target_index).squeeze(-1)
>
>     # 4. 计算有界对数和 log(sum(exp(o - m))): (..., vocab_size) -> (...)
>     log_sum_exp = torch.log(torch.exp(shifted_logits).sum(dim=-1))
>
>     # 5. 逐位置交叉熵 -(o_y - m) + log_sum_exp，最后对全部前导维度取均值
>     loss_per_position = -shifted_target_logits + log_sum_exp
>     return loss_per_position.mean()
> ```
>
> **`tests/adapters.py` 对应钩子接线代码**：
>
> ```python
> def run_cross_entropy(
>     inputs: Float[Tensor, " batch_size vocab_size"], targets: Int[Tensor, " batch_size"]
> ) -> Float[Tensor, ""]:
>     from cs336_basics.nn_utils import cross_entropy
>     return cross_entropy(inputs=inputs, targets=targets)
> ```
>
> **关键状态追踪（以一组极小 `2×3` 大数输入手推核验平移不变性与防溢出）**：
> - **输入状态**：设 `inputs = [[1000.0, 1001.0, 1002.0], [500.0, 500.0, 500.0]]`（形状 `(2, 3)`，若朴素算 `exp(1002.0)` 在 FP32 下必为 `inf`），真实标签 `targets = [2, 0]`（形状 `(2,)`）。
> - **`max_logits`**：沿 `dim=-1` 求最大值并保持维度，得 `[[1002.0], [500.0]]`，形状 `(2, 1)`。
> - **`shifted_logits`**：广播相减后得 `[[-2.0, -1.0, 0.0], [0.0, 0.0, 0.0]]`，形状 `(2, 3)`，所有元素均 $\le 0$，彻底消除大数上溢。
> - **`shifted_target_logits`**：`target_index = [[2], [0]]`（形状 `(2, 1)`），`gather` 抽出第 0 行下标 2 元素 `0.0` 与第 1 行下标 0 元素 `0.0`，`squeeze(-1)` 后得 `[0.0, 0.0]`，形状 `(2,)`。
> - **`log_sum_exp`**：
>   - 第 0 行：$\ln(e^{-2} + e^{-1} + e^{0}) = \ln(0.135335 + 0.367879 + 1.0) = \ln(1.503215) \approx 0.407606$；
>   - 第 1 行（均匀分布）：$\ln(e^{0} + e^{0} + e^{0}) = \ln(3) \approx 1.098612$（恰好等于三分类随机盲猜熵 $\ln V$！）。
> - **`loss_per_position` 与最终均值**：`-[0.0, 0.0] + [0.407606, 1.098612] = [0.407606, 1.098612]`，取 `.mean()` 输出标量 `0.753109`，与 `F.cross_entropy` 误差小于 $10^{-7}$。

---

## 三、有状态优化器内核：从 PyTorch Optimizer 基类、SGD 调参实验到解耦 AdamW（Section 4.2–4.3）

### 3.1 PyTorch `Optimizer` 基类契约与衰减步长 SGD 剖析

拿到了标量损失并执行 `loss.backward()` 之后，模型中每一个参与求导的参数张量 `p`（`torch.nn.Parameter` 实例）都会在其 `p.grad` 属性上挂载与 `p` 同形状、同设备的梯度张量 $\nabla_p \mathcal{L}$。优化器的职责，就是读取这些梯度并原地修改参数值，驱动模型沿损失曲面下降。

![随机梯度下降三维损失曲面几何直觉与平方根步长衰减公式](assets/A1-03-优化器与训练循环/sgd_gradient_descent_and_decay_formula.png)

来源时间：[00:00:31–00:01:40](https://www.bilibili.com/video/BV1NV8t6AE4T?p=9&t=31) — 读图要点：三维碗状损失曲面中，偏导数向量 $\nabla L = [\partial L/\partial w_1, \partial L/\partial w_2]^\top$ 指向函数值上升最陡峭的方向，因此沿负梯度方向 $-\alpha_t \nabla L(\theta_t; B_t)$ 更新能令局部损失最快下降；下方公式 (20) 引入了按迭代步数平方根衰减的动态步长 $\alpha / \sqrt{t+1}$。

在 PyTorch 中，所有自定义优化器都必须继承 `torch.optim.Optimizer` 基类，并遵循其精心设计的**两层容器契约（`param_groups` + `self.state`）**。官方 PDF 第 30 页借助一个带步长衰减 $\theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{t+1}} \nabla L(\theta_t; B_t)$ 的教学版 `SGD` 类完整演示了这套机制：

![PyTorch_Optimizer基类结构与教学版SGD逐行注解](assets/A1-03-优化器与训练循环/pytorch_optimizer_base_sgd_annotated.png)

来源时间：[00:03:40–00:07:05](https://www.bilibili.com/video/BV1NV8t6AE4T?p=9&t=220) — 读图要点：完整展示了自定义 `Optimizer` 子类的两大必写方法——`__init__` 负责校验超参合法性并将 `defaults` 字典连同 `params` 交给 `super().__init__(params, defaults)` 标准化为参数组列表；`step` 双重循环遍历 `self.param_groups` 与组内 `group["params"]`，跳过 `p.grad is None` 的冻结参数，通过 `self.state[p]` 读写参数级私有状态字典（如步数 `t`），并在计算图外原地更新参数。

理解 `torch.optim.Optimizer` 基类背后的三个核心数据结构，是后续零失误手写 `AdamW` 以及实现工业级分组权重衰减的关键：

1. **`defaults` 与 `self.param_groups`（超参数分组机制）**：
   调用 `super().__init__(params, defaults)` 时，`params` 既可以直接传入 `model.parameters()`（一个 `Parameter` 迭代器），也可以传入形如 `[{"params": decay_params, "weight_decay": 0.1}, {"params": nodecay_params, "weight_decay": 0.0}]` 的字典列表。基类会自动将其统一规范化为列表 `self.param_groups`，并为每个分组补齐 `defaults` 中声明的默认超参键值（如 `"lr"`、`"betas"`）。在大模型预训练中，我们正是通过修改 `group["lr"] = current_lr` 来动态注入余弦退火学习率，并通过分组免除一维 RMSNorm 增益参数与偏置项的权重衰减！
2. **`self.state`（以 `Parameter` 对象引用为键的状态仓库）**：
   `self.state` 是一个 `defaultdict(dict)`，它的外层 Key 是具体的 `nn.Parameter` 对象，内层 Value 是独属于该参数的私有状态字典（例如 SGD 中的步数 `"t"`，或 AdamW 中的 `"t"`、一阶矩 `"m"`、二阶矩 `"v"`）。之所以把状态保存在 `self.state[p]` 中，除了方便按需**惰性初始化（Lazy Initialization）**外，更重要的是基类的 `optimizer.state_dict()` 与 `optimizer.load_state_dict()` 会自动遍历并序列化 `self.state` 和 `self.param_groups`——只要你把状态规范地存进 `self.state[p]`，后面做 `Problem (checkpointing)` 时就无需为自定义优化器多写一行额外的序列化代码！
3. **计算图外原地更新（`@torch.no_grad()` vs `p.data`）**：
   由于 `p` 的 `requires_grad=True`，如果在开启自动求导的上下文中直接写 `p -= ...`，PyTorch 会报错阻止对叶子节点（Leaf Variable）做可微原地修改。官方 PDF 示例使用了早期 PyTorch 风格的 `p.data -= ...`；在现代 PyTorch（2.x）工程规范中，**更推荐在 `def step(...)` 方法上方直接加 `@torch.no_grad()` 装饰器**（若传入了需要重算梯度的 `closure`，仅在 `with torch.enable_grad(): loss = closure()` 那一行临时开启求导），这样内部所有 `p.add_(...)`、`p.addcdiv_(...)` 原地算子都既安全又受 Autograd 版本计数器保护。

### 3.2 Problem (`learning_rate_tuning`)：SGD 学习率量级敏感度实验

#### 1. 实验设计与动力学分析框架（默认展开，不含剧透答案）

在正式手写 AdamW 之前，官方 PDF 第 30–31 页设计了一个极具启发性的微型实验，让你亲手感受**学习率（Learning Rate）跨越三个数量级时，优化轨迹如何在“龟速爬行”、“极速收敛”与“剧烈发散爆炸”之间发生相变**。

官方给定的最小玩具训练循环如下（复现实验时可直接运行上述教学版 `SGD` 类）：

```python
# 官方 PDF Section 4.2.1 最小玩具实验模板（待填入不同 lr 进行 10 步对比）
weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
opt = SGD([weights], lr=1)  # Problem 要求分别测试 lr = 1e1, 1e2, 1e3，且仅跑 10 步！

for t in range(10):
    opt.zero_grad()              # 清空上一步残留梯度
    loss = (weights**2).mean()   # 二次型标量损失 L(W) = (1/100) * sum(w_ij^2)
    print(f"step {t}: loss={loss.cpu().item():.4e}")
    loss.backward()              # 反向求导 dL/dw_ij = (2/100) * w_ij
    opt.step()                   # 执行一步衰减 SGD 更新
```

- **官方题面 Deliverable 要求**：将上述玩具示例中的学习率 `lr` 分别替换为 **`1e1`（$10$）、`1e2`（$100$）和 `1e3`（$1000$）**，每种设置各运行 **10 步迭代（`range(10)`）**。用 **1–2 句话**汇报这三种学习率下损失各自表现出怎样的演化行为（衰减更快、更慢，还是发散增大？）。
- **破题数学抓手（为什么 `lr=100` 这样一个看似巨大的数字在二次损失上反而可能奇快？）**：
  不要只凭直觉猜“学习率 100 肯定爆炸”！仔细写出这个 $10 \times 10$（共 $N = 100$ 个独立标量元素）二次型函数在梯度下降下的精确解析递推式：

$$
L(W) = \frac{1}{N} \sum_{i=1}^{10} \sum_{j=1}^{10} w_{ij}^2 \implies \frac{\partial L}{\partial w_{ij}} = \frac{2}{N} w_{ij} = 0.02 \, w_{ij}
$$

  式中：
  - $N = 100$：参数张量 `weights` 的元素总个数，`mean()` 引入的 $\frac{1}{100}$ 因子把每个元素的实际梯度缩小了 $100$ 倍；
  - 代入衰减步长公式 $\theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{t+1}} \nabla L(\theta_t)$，任意元素在第 $t$ 步（$t = 0, 1, \dots, 9$）更新后的精确缩放倍率为：

$$
w_{ij}^{(t+1)} = \left(1 - \frac{0.02 \, \alpha}{\sqrt{t+1}}\right) w_{ij}^{(t)} \implies L_{t+1} = \left(1 - \frac{0.02 \, \alpha}{\sqrt{t+1}}\right)^2 L_t
$$

  请自己动手跑完脚本，并用乘子 $|1 - \frac{0.02 \, \alpha}{\sqrt{t+1}}|$ 与 $1$ 的大小关系对照验证你观察到的现象！

> [!warning] 实验复现踩坑提醒
> 1. **三种学习率共用了同一个被原地污染的 `weights` 对象**：如果你在外层初始化了一次 `weights`，然后直接连跑三个 `for lr in [1e1, 1e2, 1e3]:` 循环，那么 `1e2` 的实验起点实际上已经被 `1e1` 训练过了！务必在每个 `lr` 实验开始前固定相同随机种子（如 `torch.manual_seed(42)`）并**重新克隆或重新初始化 `weights`**，保证三组实验起点 $L_0$ 完全一致。
> 2. **把 `.mean()` 错写成 `.sum()`**：一旦漏了 `.mean()`，梯度瞬间放大 $100$ 倍，原本收敛的 `1e1` 和 `1e2` 也会全部炸成 `inf`！

#### 2. 防剧透提示与完整实验数值/书面答案对照

> [!tip]- 卡壳点我：实验脚本组织与收敛/发散判据提示（不含最终数值结论）
> 1. 先用 `torch.manual_seed(42)` 生成一份基准张量 `init_w = 5 * torch.randn((10, 10))`。
> 2. 对 `lr in [1.0, 1e1, 1e2, 1e3]` 循环，每次用 `weights = torch.nn.Parameter(init_w.clone())` 构造全新参数并实例化 `SGD([weights], lr=lr)`。
> 3. 在 `for t in range(10):` 内打印每步更新前的 `loss.item()`，并在循环结束后额外打印一次第 10 步更新完成后的最终损失 `(weights**2).mean().item()`，对比哪一组单调稳步下降、哪一组跨越极值点后极速塌缩至机器精度零、哪一组指数级爆炸。

> [!example]- 对照点我：实验脚本、10 步损失数值对照表、牛顿步一击归零解析与标准书面回答
> **完整可复现对比实验脚本**：
>
> ```python
> import math
> import torch
>
> # 复用官方 PDF Section 4.2.1 给定的教学版 SGD
> class SGD(torch.optim.Optimizer):
>     def __init__(self, params, lr: float = 1e-3):
>         if lr < 0:
>             raise ValueError(f"Invalid learning rate: {lr}")
>         super().__init__(params, {"lr": lr})
>
>     @torch.no_grad()
>     def step(self, closure=None):
>         loss = None
>         if closure is not None:
>             with torch.enable_grad():
>                 loss = closure()
>         for group in self.param_groups:
>             lr = group["lr"]
>             for p in group["params"]:
>                 if p.grad is None:
>                     continue
>                 state = self.state[p]
>                 t = state.get("t", 0)
>                 p.add_(p.grad, alpha=-lr / math.sqrt(t + 1))
>                 state["t"] = t + 1
>         return loss
>
> torch.manual_seed(42)
> base_weights = 5 * torch.randn((10, 10))
>
> for lr in [1.0, 1e1, 1e2, 1e3]:
>     weights = torch.nn.Parameter(base_weights.clone())
>     opt = SGD([weights], lr=lr)
>     losses = []
>     for t in range(10):
>         opt.zero_grad()
>         loss = (weights ** 2).mean()
>         losses.append(loss.item())
>         loss.backward()
>         opt.step()
>     final_loss = (weights ** 2).mean().item()
>     print(f"lr={lr:6.1f} | t=0: {losses[0]:.3e} -> t=3: {losses[3]:.3e} -> t=4: {losses[4]:.3e} -> t=9: {losses[9]:.3e} -> after_10: {final_loss:.3e}")
> ```
>
> **10 步迭代精确损失演化对照表（以期望初始损失 $L_0 \approx 25.0$ 为基准）**：
>
> | 学习率 `lr` ($\alpha$) | $t=0$（初始） | $t=1$（1 步后） | $t=3$（3 步后） | $t=4$（4 步后） | $t=9$（9 步后） | 10 步全部完成后 | 动力学定性结论 |
> | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
> | `1`（基线） | `2.500e+01` | `2.401e+01` | `2.280e+01` | `2.235e+01` | `2.069e+01` | `2.043e+01` | 步长过小，10 步仅降约 18% |
> | **`1e1` ($10$)** | `2.500e+01` | `1.600e+01` | `9.228e+00` | `7.475e+00` | `3.360e+00` | **`2.948e+00`** | **稳步单调收敛**（比 `lr=1` 快得多，但 10 步尚未到底） |
> | **`1e2` ($100$)** | `2.500e+01` | `2.500e+01` | `1.027e-01` | **`~1e-16`~`0`** | **`~1e-23`~`0`** | **`~1e-24`~`0`** | **最快收敛至机器零**（前 3 步跨谷震荡，$t=3$ 精确命中牛顿步！） |
> | **`1e3` ($1000$)** | `2.500e+01` | `9.025e+03` | `1.734e+08` | `1.405e+10` | `2.317e+18` | **`6.569e+19`** | **剧烈震荡发散爆炸**（每步缩放绝对值 $>1$，呈指数级放大） |
>
> **深度机理揭秘：为什么 `lr = 1e2` 在第 4 次更新（$t=3 \to 4$）瞬间塌缩到 $10^{-20}$ 量级？**
> 代入前文推导的缩放乘子 $r_t(\alpha) = 1 - \frac{0.02 \, \alpha}{\sqrt{t+1}}$：
> - 当 $\alpha = 100$ 时，$t=0$ 有 $r_0 = 1 - 2 = -1$（参数刚好对称跳到抛物线另一侧，$L_1 = L_0$）；$t=1, 2$ 时 $|r_t| < 1$ 开始快速向谷底收缩；到了 **$t=3$** 时，$\sqrt{t+1} = \sqrt{4} = 2$，此时 $r_3(100) = 1 - \frac{2.0}{2.0} = \mathbf{0}$！也就是说第 4 步恰好等价于二次曲面上的一步精确牛顿法（Exact Newton Step），在实数域直接将全部权重一击归零，仅留下 FP32 浮点舍入残差（平方后约为 $10^{-16} \sim 10^{-24}$）！
> - 当 $\alpha = 1000$ 时，哪怕到了第 10 步（$t=9$），缩放乘子 $r_9(1000) = 1 - \frac{20}{\sqrt{10}} \approx -5.325$，其绝对值在全部 10 步内恒远大于 $1$，因此每次跨过谷底都会把振幅放大数倍至十余倍，10 步内损失暴涨 18 个数量级直至发散。
>
> **官方 Deliverable 书面标准回答（中英双语对照，可直接参考改写）**：
> - **英文简洁版（1–2 sentences）**：*With `lr=1e1`, the loss decays monotonically and faster than `lr=1` (dropping by roughly an order of magnitude over 10 steps), whereas `lr=1e2` converges dramatically faster—briefly overshooting at step 0 before collapsing to near machine-zero ($\sim 10^{-23}$) by step 4 as the decaying step size hits the exact quadratic curvature scale. In contrast, `lr=1e3` overshoots the minimum too violently at every step and diverges exponentially (exploding to $>10^{18}$ within 10 iterations).*
> - **中文精炼版**：当 `lr=1e1` 时，损失单调平稳下降且显著快于 `lr=1`（10 步内下降约一个数量级）；当 `lr=1e2` 时收敛最快，首步对称跨过极值点后随着 $1/\sqrt{t+1}$ 步长衰减迅速收缩至机器零（约 $10^{-23}$）；而当 `lr=1e3` 时，步长超出二次曲面稳定极限，导致参数在极值点两侧剧烈震荡且损失呈指数级发散爆炸（10 步飙升至 $10^{18}$ 以上）。

---

### 3.3 为什么 L2 正则不等于权重衰减？AdamW 解耦机制与偏置修正等价变换

在非凸、高维且不同层梯度尺度相差数个数量级的 Transformer 网络中（例如词嵌入层梯度稀疏而深层残差投影梯度密集），所有参数共享同一个标量步长的 SGD 收敛极其缓慢。现代大语言模型（GPT-3、LLaMA 1–3、Qwen、DeepSeek 等）几乎清一色采用 **AdamW**（Loshchilov & Hutter, ICLR 2019, *Decoupled Weight Decay Regularization*）。

#### 1. 耦合 $\ell_2$ 正则的失效与“解耦权重衰减（Decoupled Weight Decay）”的诞生

在经典 SGD 中，向损失函数加上 $\ell_2$ 正则项 $\mathcal{L}_{\text{reg}}(\theta) = \mathcal{L}(\theta) + \frac{\lambda}{2} \|\theta\|_2^2$，求导后梯度变为 $g_t + \lambda \theta_t$，代入更新式得：

$$
\theta_{t+1} = \theta_t - \alpha (g_t + \lambda \theta_t) = (1 - \alpha \lambda) \theta_t - \alpha g_t
$$

在 SGD 下，$\ell_2$ 正则与“每步将参数向原点按固定比例 $(1 - \alpha\lambda)$ 收缩（Weight Decay）”在数学上**完全等价**。但在自适应优化器 **Adam** 中，这一等价性被彻底打破！如果把 $\ell_2$ 正则梯度 $g_t + \lambda \theta_t$ 直接喂给 Adam，正则项 $\lambda \theta_t$ 会被一并卷入一阶矩 $m_t$ 和二阶矩 $v_t$ 的滑动平均中，最终参数受到的实际收缩量为 $-\alpha_t \frac{\lambda \theta_t}{\sqrt{v_t} + \varepsilon}$：
- 那些历史梯度很大的参数（$\sqrt{v_t}$ 很大），受到的权重衰减反而被分母严重削弱；
- 那些历史梯度极小或稀疏的参数（$\sqrt{v_t} \approx 0$），反而遭到不成比例的剧烈惩罚；
- 更糟糕的是，最优的 $\lambda$ 与学习率 $\alpha$ 强耦合在一起，调学习率时必须重搜 $\lambda$。

![ICLR_2019原论文Adam与AdamW训练曲线及超参解耦泛化误差对比图](assets/A1-03-优化器与训练循环/adam_vs_adamw_iclr2019_curves.png)

来源时间：[00:00:45–00:01:05](https://www.bilibili.com/video/BV1NV8t6AE4T?p=10&t=45) — 读图要点：原论文 Figure 3 对比了 CIFAR-10 上 ResNet 的训练与泛化表现——上方两图显示蓝色 AdamW 在不同衰减率下均比红色传统 Adam（L2 正则）取得更低的训练交叉熵与测试错误率；右下散点图更是直观表明，在**完全相同的训练损失水平**下，蓝色方块（AdamW）的测试集泛化误差系统性地低于红色圆圈（传统 Adam）！

AdamW 的破局之道简洁而深刻：**将权重衰减从梯度计算与矩估计中彻底剥离（Decouple）出来**——一阶矩 $m_t$ 与二阶矩 $v_t$ 仅统计纯粹的业务损失梯度 $g_t = \nabla_\theta \ell(\theta; B_t)$，而权重衰减作为独立的一步几何收缩 $\theta \leftarrow \theta - \alpha \lambda \theta$ 直接施加在参数上！

#### 2. 官方 Algorithm 1 逐行解析与两种等价代数形式

官方 PDF 第 32 页给出了必须严格遵循的 **Algorithm 1（AdamW 伪代码）**：

![官方Algorithm_1_AdamW伪代码与关键步骤中文批注](assets/A1-03-优化器与训练循环/adamw_algorithm1_pseudocode_annotated.png)

来源时间：[00:01:20–00:03:15](https://www.bilibili.com/video/BV1NV8t6AE4T?p=10&t=80) — 读图要点：伪代码清晰标示了循环步数 $t$ 必须从 $1$ 开始（第 4 行），第 7 行先算带偏置修正的调节步长 $\alpha_t$，第 8 行用**原始学习率 $\alpha$** 执行解耦权重衰减 $\theta \leftarrow \theta - \alpha\lambda\theta$，第 9–10 行用纯梯度 $g$ 更新一阶矩 $m$ 与二阶矩 $v$，第 11 行应用自适应矩更新 $\theta \leftarrow \theta - \alpha_t \frac{m}{\sqrt{v}+\varepsilon}$。

让我们把第 $t$ 步（**$t = 1, 2, \dots, T$，严格从 1 开始计数**）的核心更新方程组写为规范数学形式：

$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1 - \beta_1) g_t \\
v_t &= \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 \\
\alpha_t &= \alpha \frac{\sqrt{1 - \beta_2^t}}{1 - \beta_1^t} \\
\theta_t &= \theta_{t-1} - \alpha \lambda \theta_{t-1} - \alpha_t \frac{m_t}{\sqrt{v_t} + \varepsilon}
\end{aligned}
$$

式中各符号含义与量纲如下：
- $\theta_t, g_t \in \mathbb{R}^{d}$：第 $t$ 步的参数张量与纯数据损失梯度张量，$g_t^2 = g_t \odot g_t$ 表示逐元素平方；
- $m_t, v_t \in \mathbb{R}^{d}$：梯度的一阶矩（动量，期望均值估计）与二阶原始矩（非中心方差/能量估计）滑动平均张量，初值 $m_0 = \mathbf{0}, v_0 = \mathbf{0}$，形状与 $\theta$ 完全一致；
- $\alpha > 0$：基础学习率（或由外部调度器传入的当步目标学习率），无量纲标量；
- $(\beta_1, \beta_2) \in [0, 1)^2$：一阶矩与二阶矩的指数衰减系数（传统视觉/NLP 默认 `(0.9, 0.999)`；**GPT-3 与 LLaMA 等大语言模型普遍采用 `(0.9, 0.95)`**，令 $v_t$ 更快遗忘陈旧的大梯度尖峰，适应剧烈变化的训练动态）；
- $\lambda \ge 0$：解耦权重衰减率（`weight_decay`），无量纲标量；
- $\varepsilon > 0$：防止分母除零的数值稳定常数（默认 $10^{-8}$），**注意它在根号外部**（$\sqrt{v_t} + \varepsilon$）。

许多同学在阅读 Kingma & Ba (2015) 原版 Adam 论文或不同开源代码时，会看到另一种先算无偏估计 $\hat{m}_t = \frac{m_t}{1 - \beta_1^t}$、$\hat{v}_t = \frac{v_t}{1 - \beta_2^t}$，再更新 $-\alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}$ 的写法。视频 P10 专门用一整块白板推导了这两者的代数关系：

![AdamW第7步与第11步偏置修正吸收变换及四阶段更新流图](assets/A1-03-优化器与训练循环/adamw_bias_correction_equivalence_flow.png)

来源时间：[00:03:35–00:05:35](https://www.bilibili.com/video/BV1NV8t6AE4T?p=10&t=215) — 读图要点：左栏展示了将调节步长 $\alpha_t = \alpha \frac{\sqrt{1-\beta_2^t}}{1-\beta_1^t}$ 的分子分母分别吸收进 $m_t$ 与 $\sqrt{v_t}$ 后化为 $\hat{m}_t, \hat{v}_t$ 形式的代数过程；右栏总结了单步更新的四模块数据流，清晰区分出左支路权重衰减仅使用原始 $\alpha$、右支路自适应梯度步吸收偏置修正系数。

> [!important] 细微浮点差异勘误与官方单测双基准兼容说明（`eps` 缩放差）
> 仔细观察上图左栏蓝色框内的第二步等号：
>
> $$
> \alpha \frac{\sqrt{1 - \beta_2^t}}{1 - \beta_1^t} \cdot \frac{m_t}{\sqrt{v_t} + \varepsilon} = \alpha \frac{\frac{m_t}{1 - \beta_1^t}}{\frac{\sqrt{v_t}}{\sqrt{1 - \beta_2^t}} + \frac{\varepsilon}{\sqrt{1 - \beta_2^t}}} = \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \tilde{\varepsilon}_t}, \qquad \text{其中 } \tilde{\varepsilon}_t = \frac{\varepsilon}{\sqrt{1 - \beta_2^t}}
> $$
>
> 看到了吗？当 $\varepsilon = 10^{-8} \ll \sqrt{v_t}$ 时，$\tilde{\varepsilon}_t$ 与 $\varepsilon$ 的差别仅为 $10^{-7}$ 量级，两种写法在渐近意义上高度一致；但在严格对比浮点快照时：
> 1. **官方 PDF Algorithm 1（也是 `torch.optim.AdamW` 底层 C++/CUDA 核函数的标准做法！）**采用的是 $\alpha_t$ 标量步长形式（即 $-\alpha_t \frac{m_t}{\sqrt{v_t} + \varepsilon}$）：它**省去了为 `m_hat` 和 `v_hat` 额外分配两份与全模型参数等大的临时显存张量**，在大模型上显存带宽效率显著更高！
> 2. **权重衰减与梯度步的先后顺序细微差异**：在官方 Algorithm 1 中，第 8 行先执行 $\theta \leftarrow \theta - \alpha\lambda\theta$，第 11 行再减去自适应步；而在 `torch.optim.AdamW` 源码中（或同时基于旧 $\theta_{t-1}$ 计算两项减法时），顺序略有差异。正因如此，官方 `tests/test_optimizer.py` 中的 `test_adamw` 特意写了注释说明：**测试会同时比对 `torch.optim.AdamW` 的结果与官方参考快照 `numpy_snapshot`（容差 `atol=1e-4`），只要匹配其中任意一个即判定满分通过！** 采用 $\alpha_t$ 标量步长写法与 `p.addcdiv_` 原地算子，1000 步后与 `torch.optim.AdamW` 的最大绝对误差仅有 $5.4 \times 10^{-6}$！

#### 3. 工程显存直觉：为什么 AdamW 被称为“显存大户”？

在默认全 FP32（单元素占 4 Bytes）训练一个参数量为 $N$ 的模型时，除激活值外，稳态显存账本由四块组成：
- 模型参数本身 `p`：$4N$ Bytes；
- 反向传播梯度 `p.grad`：$4N$ Bytes；
- **AdamW 优化器状态 `m` 与 `v`**：每个可训练参数都要在 `self.state[p]` 中常驻一份同形状的 `m`（$4N$ Bytes）和一份 `v`（$4N$ Bytes），合计 **$8N$ Bytes**（占去静态总显存 $(4+4+8)N = 16N$ Bytes 的整整一半！）。例如 1.5B 参数的 GPT-2 XL 光是静态权重+梯度+AdamW 状态就要吃掉 $1.5 \times 10^9 \times 16 \approx 24\text{ GB}$ 显存，正好塞满实验室一张 RTX 3090 的全部 24GB 物理显存，连一个 Batch 的激活值都装不下！这正是我们在第五章引入 BF16 混合精度与梯度累积、在第二章作业（`Assignment 2`）引入优化器状态分片（ZeRO-1 / Optimizer State Sharding）的根本物理动因。

### 3.4 Problem (`adamw`)：从零手写解耦 AdamW 优化器

#### 1. `adapters.py` 接线契约与集群验收命令

- **官方钩子位置**：`tests/adapters.py` 中的 `get_adamw_cls() -> Any`（注意：**返回的是你的 `AdamW` 类对象本身**，而不是实例化后的对象！`test_optimizer.py` 会拿到该类后自行调用 `opt_class(model.parameters(), lr=1e-3, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8)`）。
- **构造函数与方法精确签名**：

| 方法与参数 | 精确类型与默认值建议 | 契约说明 |
| :--- | :--- | :--- |
| `__init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)` | `lr: float`, `betas: tuple[float, float]`, `eps: float`, `weight_decay: float` | 必须支持上述精确关键字参数名（`test_optimizer.py` 与 `test_serialization.py` 均使用关键字参数 `lr=..., weight_decay=..., betas=..., eps=...` 调用！）。 |
| `step(self, closure: Callable \| None = None)` | 返回 `loss`（无 `closure` 时为 `None`） | 遍历 `self.param_groups`，对所有 `p.grad is not None` 的参数原地更新 `m`、`v`、`t` 与 `p`。 |

- **实验室服务器验收命令**：

```bash
cd /data/home/xli/cs336/assignment1-basics
uv run pytest -k test_adamw
```

> [!warning] 高频踩坑自检清单（挂 `test_adamw` 的五大头号杀手！）
> 1. **【头号大坑】权重衰减错乘了带偏置修正的 $\alpha_t$ 而非基础学习率 $\alpha$**：在写完 `alpha_t = lr * math.sqrt(1 - beta2**t) / (1 - beta1**t)` 后，顺手把权重衰减写成了 `p -= alpha_t * weight_decay * p`！请对照官方 Algorithm 1 第 8 行：**权重衰减必须使用当前参数组的基础学习率 `lr`（即 $\alpha \lambda \theta$），绝不能乘偏置修正系数**！一旦乘了 $\alpha_t$，1000 步累计偏差会直接超出 `1e-4` 导致 `test_adamw` 挂掉！
> 2. **【二号大坑】步数 `t` 从 `0` 开始参与偏置修正计算**：若像前面 `SGD` 那样先写 `t = state.get("t", 0)`，算完更新才写 `state["t"] = t + 1`，那么第一步算分母 $1 - \beta_1^0 = 1 - 1 = 0$ 会直接发生**除零异常或产生 `NaN`**，第一步就把全模型权重毁成 `NaN`！**`t` 必须在计算偏置修正前先递增到 `1`（$t = 1, 2, \dots$）！**
> 3. **`eps` 错放进根号内部**：把分母写成了 `torch.sqrt(v + eps)` 而非 `torch.sqrt(v) + eps`（即 `v.sqrt().add_(eps)`）。当初期 $v \sim 10^{-10}$ 时，$\sqrt{10^{-10} + 10^{-8}} \approx 10^{-4}$ 与 $\sqrt{10^{-10}} + 10^{-8} \approx 10^{-5}$ 相差整整 **10 倍步长**，单测必挂！
> 4. **未加 `@torch.no_grad()` 直接对 `p` 做原地算子**：`p` 是 `requires_grad=True` 的叶子张量，不包裹 `with torch.no_grad():`（或 `@torch.no_grad()`）就调用 `p.add_(...)` / `p -= ...` 会直接抛出 `RuntimeError`。
> 5. **初始化 `m, v` 时未继承 `p` 的 `device` 与 `dtype`**：若错写成 `torch.zeros(p.shape)`，在 GPU 训练时 `m, v` 会默认建在 CPU 上，第一步 `m.mul_(beta1).add_(grad)` 就会因 `cuda:0` 与 `cpu` 设备不匹配崩溃。务必使用 **`torch.zeros_like(p)`**！

#### 2. 防剧透分步提示与完整参考实现

> [!tip]- 卡壳点我：分步实现思路与原地算子（`add_` / `addcmul_` / `addcdiv_`）提示
> 1. **第一步（`__init__` 校验与父类注册）**：校验 `lr >= 0`、`0 <= beta1 < 1`、`0 <= beta2 < 1`、`eps >= 0`、`weight_decay >= 0`；构造 `defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)` 并调用 `super().__init__(params, defaults)`。
> 2. **第二步（惰性初始化参数状态并递增 `t`）**：在 `@torch.no_grad()` 装饰的 `step` 中遍历 `group` 和 `p`。若 `p.grad is None` 则 `continue`。取 `state = self.state[p]`，若 `len(state) == 0`，初始化 `state["t"] = 0`、`state["m"] = torch.zeros_like(p)`、`state["v"] = torch.zeros_like(p)`。紧接着**立刻执行 `state["t"] += 1`**，取出 `t = state["t"]`（确保首步 `t == 1`）。
> 3. **第三步（原地更新一阶矩与二阶矩，零额外张量分配）**：
>    - 一阶矩：`m.mul_(beta1).add_(grad, alpha=1.0 - beta1)`；
>    - 二阶矩：`v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)`（`addcmul_` 原地完成 $\beta_2 v + (1-\beta_2) g \odot g$，无需分配 `grad ** 2` 临时显存！）。
> 4. **第四步（自适应梯度步与解耦权重衰减）**：
>    - 计算标量修正步长 `alpha_t = lr * math.sqrt(1.0 - beta2 ** t) / (1.0 - beta1 ** t)`；
>    - 若严格按 Algorithm 1 顺序（或 PyTorch 标准顺序）：可先执行解耦衰减 `if weight_decay != 0.0: p.mul_(1.0 - lr * weight_decay)`（或 `p.add_(p, alpha=-lr * weight_decay)`），再调用 `p.addcdiv_(m, v.sqrt().add_(eps), value=-alpha_t)` 完成自适应参数更新。

> [!example]- 对照点我：完整参考实现代码、`adapters.py` 接线与两步手算状态追踪
> 下面给出建议放入 `cs336_basics/optimizer.py` 的高性能参考实现（采用 PyTorch 原地融合算子，与 `torch.optim.AdamW` 跑完 1000 步后的最大误差仅为 $5.45 \times 10^{-6}$，远优于官方单测 `1e-4` 阈值）：
>
> ```python
> # 文件路径建议：cs336_basics/optimizer.py
> from __future__ import annotations
> from collections.abc import Callable, Iterable
> import math
> import torch
> from torch import Tensor
>
>
> class AdamW(torch.optim.Optimizer):
>     """解耦权重衰减 AdamW 优化器（严格遵循 Loshchilov & Hutter 2019 / CS336 Algorithm 1）。"""
>
>     def __init__(
>         self,
>         params: Iterable[torch.nn.Parameter] | Iterable[dict],
>         lr: float = 1e-3,
>         betas: tuple[float, float] = (0.9, 0.999),
>         eps: float = 1e-8,
>         weight_decay: float = 0.0,
>     ) -> None:
>         if lr < 0.0:
>             raise ValueError(f"Invalid learning rate: {lr}")
>         if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
>             raise ValueError(f"Invalid beta parameters: {betas}")
>         if eps < 0.0:
>             raise ValueError(f"Invalid epsilon value: {eps}")
>         if weight_decay < 0.0:
>             raise ValueError(f"Invalid weight_decay value: {weight_decay}")
>
>         defaults = {
>             "lr": lr,
>             "betas": betas,
>             "eps": eps,
>             "weight_decay": weight_decay,
>         }
>         super().__init__(params, defaults)
>
>     @torch.no_grad()
>     def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
>         loss: Tensor | None = None
>         if closure is not None:
>             with torch.enable_grad():
>                 loss = closure()
>
>         for group in self.param_groups:
>             lr: float = group["lr"]
>             beta1, beta2 = group["betas"]
>             eps: float = group["eps"]
>             weight_decay: float = group["weight_decay"]
>
>             for p in group["params"]:
>                 if p.grad is None:
>                     continue
>                 grad = p.grad
>                 state = self.state[p]
>
>                 # 惰性初始化状态字典：注意 t 初值置 0，随后立即 +1 确保首步 t = 1
>                 if len(state) == 0:
>                     state["t"] = 0
>                     state["m"] = torch.zeros_like(p, memory_format=torch.preserve_format)
>                     state["v"] = torch.zeros_like(p, memory_format=torch.preserve_format)
>
>                 state["t"] += 1
>                 t: int = state["t"]
>                 m: Tensor = state["m"]
>                 v: Tensor = state["v"]
>
>                 # 1. 解耦权重衰减（务必使用基础学习率 lr，而非偏置修正后的 alpha_t！）
>                 if weight_decay != 0.0:
>                     p.mul_(1.0 - lr * weight_decay)
>
>                 # 2. 原地更新一阶矩 m 与二阶矩 v（仅依赖纯数据损失梯度 grad）
>                 m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
>                 v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
>
>                 # 3. 计算偏置修正步长 alpha_t 并执行自适应参数更新（eps 严格在根号外）
>                 alpha_t = lr * math.sqrt(1.0 - beta2 ** t) / (1.0 - beta1 ** t)
>                 denom = v.sqrt().add_(eps)
>                 p.addcdiv_(m, denom, value=-alpha_t)
>
>         return loss
> ```
>
> **`tests/adapters.py` 对应钩子接线代码**：
>
> ```python
> def get_adamw_cls() -> Any:
>     from cs336_basics.optimizer import AdamW
>     return AdamW
> ```
>
> **关键状态追踪（以单标量参数 $\theta_0 = 2.0$ 连续两步恒定梯度 $g_1 = 0.5, g_2 = 0.5$ 手推验证）**：
> 设超参数 $\alpha = 0.1, \beta_1 = 0.9, \beta_2 = 0.99, \lambda = 0.1, \varepsilon = 10^{-8}$（忽略 $10^{-8}$ 微扰以便心算观察主项）：
> - **第 1 步（`t = 1`）**：
>   1. 解耦权重衰减：$\theta \leftarrow 2.0 \times (1 - 0.1 \times 0.1) = 2.0 \times 0.99 = 1.98$；
>   2. 矩估计更新：$m_1 = 0.9 \times 0 + 0.1 \times 0.5 = 0.05$，$v_1 = 0.99 \times 0 + 0.01 \times 0.25 = 0.0025 \implies \sqrt{v_1} = 0.05$；
>   3. 偏置修正步长：$\alpha_1 = 0.1 \times \frac{\sqrt{1 - 0.99^1}}{1 - 0.9^1} = 0.1 \times \frac{0.1}{0.1} = \mathbf{0.1}$；
>   4. 自适应步更新：$\theta_1 = 1.98 - 0.1 \times \frac{0.05}{0.05} = 1.98 - 0.1 = \mathbf{1.88}$！（可见在 $t=1$ 时，偏置修正完美抵消了 $m_1, v_1$ 被零初值拉低的影响，迈出了纯粹的单位符号步长 $-\alpha \cdot \text{sign}(g_1) = -0.1$！）
> - **第 2 步（`t = 2`）**：
>   1. 解耦权重衰减：$\theta \leftarrow 1.88 \times 0.99 = 1.8612$；
>   2. 矩估计更新：$m_2 = 0.9 \times 0.05 + 0.1 \times 0.5 = 0.095$，$v_2 = 0.99 \times 0.0025 + 0.01 \times 0.25 = 0.004975 \implies \sqrt{v_2} \approx 0.0705337$；
>   3. 偏置修正步长：$\alpha_2 = 0.1 \times \frac{\sqrt{1 - 0.99^2}}{1 - 0.9^2} = 0.1 \times \frac{\sqrt{0.0199}}{0.19} \approx 0.1 \times \frac{0.1410674}{0.19} \approx 0.074246$；
>   4. 自适应步更新：$\Delta \theta = 0.074246 \times \frac{0.095}{0.0705337} = \mathbf{0.100000} \implies \theta_2 = 1.8612 - 0.1 = \mathbf{1.7612}$！（梯度保持恒定时，经偏置修正后的自适应更新步长依然精确等于 $\alpha = 0.1$，直观验证了无偏估计的数学自洽性！）

---

## 四、训练动态稳定双翼：余弦退火学习率调度与全局梯度裁剪（Section 4.4–4.5）

即便拥有了自适应矩估计的 AdamW，直接用固定学习率从头训练深层 Transformer 依然极易在早期崩溃、在后期震荡。现代大模型预训练标配两项动态护航技术：**带线性预热的余弦退火学习率调度（Cosine Annealing with Linear Warmup）**与**全局 $\ell_2$ 范数梯度裁剪（Global L2 Gradient Clipping）**。

### 4.1 线性预热与余弦退火的物理直觉及三段式精确边界

为什么 Transformer 训练初期**必须要有线性预热（Warmup）**？除了参数随机初始化导致损失曲面局部曲率剧烈变化外，更深层的原因直接来自上一节推导的 AdamW 二阶矩 $v_t$：
- 在训练最初几十步内，$v_t$ 仅观察了极少数几个 Mini-batch 的梯度样本，统计方差极大；某些偶然出现非零梯度的稀疏词向量维度会出现 $\frac{m_t}{\sqrt{v_t}} \approx \pm 1$ 的满幅跳变，而注意力层 QK 点积尚未对齐，过大的初始步长会瞬间导致注意力熵坍缩（Attention Entropy Collapse）与深层激活爆炸。
- 用 $T_w$ 步（通常取总步数的 $1\% \sim 5\%$）让学习率从 $0$ 线性爬升至峰值 $\alpha_{\max}$，相当于给 AdamW 留出一段“热身窗口”，等二阶矩统计量 $v_t$ 建立起可靠的局部尺度估计后再放开全速前进；
- 进入中后期后，沿着平滑无拐点的余弦曲线将学习率渐近衰减至峰值约 $10\%$ 的下限 $\alpha_{\min}$，帮助参数在狭窄且平坦的优质局部极小值盆地（Flat Minima）中精细沉降。

![LLaMA三段式余弦退火调度公式定义与学习率变化曲线](assets/A1-03-优化器与训练循环/cosine_lr_schedule_with_warmup_curve.png)

来源时间：[00:00:41–00:02:25](https://www.bilibili.com/video/BV1NV8t6AE4T?p=11&t=41) — 读图要点：上方列出了预热、余弦退火与退火结束保持三个阶段的完整分段解析式；中间曲线展示了 $T_w = 100, T_c = 900, \alpha_{\max} = 0.01, \alpha_{\min} = 0$ 时的轨迹——前 100 步呈笔直斜线上升至顶点，100 至 900 步呈光滑 S 型余弦半波下降，900 步之后水平锁定在 $\alpha_{\min}$。

官方 PDF 第 33 页严格定义了 LLaMA 所采用的三段式余弦退火调度函数 $\alpha_t = f(t; \alpha_{\max}, \alpha_{\min}, T_w, T_c)$：

$$
\alpha_t = \begin{cases} \dfrac{t}{T_w} \alpha_{\max}, & \text{若 } t < T_w \quad \text{（线性预热阶段 Warm-up）} \\[10pt] \alpha_{\min} + \dfrac{1}{2}\left(1 + \cos\left(\dfrac{t - T_w}{T_c - T_w}\pi\right)\right)(\alpha_{\max} - \alpha_{\min}), & \text{若 } T_w \le t \le T_c \quad \text{（余弦退火阶段 Cosine Annealing）} \\[10pt] \alpha_{\min}, & \text{若 } t > T_c \quad \text{（退火后保持阶段 Post-annealing）} \end{cases}
$$

式中各符号含义与量纲如下：
- $t \in \{0, 1, 2, \dots\}$：当前训练迭代步数（`it`，0-indexed 非负整数）；
- $\alpha_{\max} > 0$：预热结束瞬间的峰值（最大）学习率（`max_learning_rate`）；
- $\alpha_{\min} \ge 0$：余弦退火终点的最小（保底）学习率（`min_learning_rate`，LLaMA 通常设为 $0.1 \, \alpha_{\max}$）；
- $T_w > 0$：线性预热持续步数（`warmup_iters`）；
- $T_c > T_w$：余弦退火**结束时的总迭代步数下标**（`cosine_cycle_iters`，**注意是绝对终点步号，而非退火持续跨度！** 退火阶段实际跨度为 $T_c - T_w$ 步）。

为了把余弦退火的四个关键锚点与前文 AdamW 偏置修正因子 $\alpha_t / \alpha$ 的早期动态放在同一坐标系下建立定量直觉，我们绘制了如下双联对照示意图：

![补充示意图：LLaMA三段式余弦退火调度曲线与AdamW偏置修正步长缩放比演化规律](assets/A1-03-优化器与训练循环/lr_schedule_and_adamw_bias_factors.svg)

对照左图的四个红点做**边界连续性自检**（写完代码心算这 4 个点即可 100% 排除边界 Bug）：
1. **$t = 0$**：落入第一段 $t < T_w$，$\alpha_0 = \frac{0}{T_w} \alpha_{\max} = 0$；
2. **$t = T_w$**：恰好进入第二段左端点，$\cos\left(\frac{0}{T_c - T_w}\pi\right) = \cos(0) = 1$，故 $\alpha_{T_w} = \alpha_{\min} + \frac{1}{2}(1+1)(\alpha_{\max}-\alpha_{\min}) = \alpha_{\max}$（与预热段右极限无缝连续衔接！）；
3. **$t = \frac{T_w + T_c}{2}$（退火正中点）**：相位恰好为 $\frac{\pi}{2}$，$\cos(\pi/2) = 0$，故 $\alpha_{\text{mid}} = \alpha_{\min} + \frac{1}{2}(\alpha_{\max} - \alpha_{\min}) = \frac{\alpha_{\max} + \alpha_{\min}}{2}$（在 `test_optimizer.py` 中 `Tw=7, Tc=21` 的正中点 `it=14` 精确等于 `0.55`！）；
4. **$t = T_c$**：第二段右端点，$\cos(\pi) = -1$，故 $\alpha_{T_c} = \alpha_{\min} + 0 = \alpha_{\min}$（与第三段 $t > T_c$ 无缝连续衔接！）。

### 4.2 Problem (`learning_rate_schedule`)：接口契约、踩坑自检与三层实战

#### 1. `adapters.py` 接线契约与集群验收命令

- **官方钩子位置**：`tests/adapters.py` 中的 `run_get_lr_cosine_schedule(it, max_learning_rate, min_learning_rate, warmup_iters, cosine_cycle_iters)`。

> [!note] 官方 PDF 题面笔误勘误（`get_lr_cosine_schedule` → `run_get_lr_cosine_schedule`）
> 官方 PDF 第 34 页正文中写的是 *"implement `[adapters.get_lr_cosine_schedule]`"*，但在 2026 春季 Starter Repo 的 `tests/adapters.py`（第 499 行）与 `tests/test_optimizer.py`（第 4 行）中，该适配器钩子的真实函数名均为 **`run_get_lr_cosine_schedule`**。请务必修改 `adapters.py` 中已有的 `run_get_lr_cosine_schedule`，不要在文件末尾另起一个同名新函数！

- **参数与返回值精确契约**：

| 参数 / 返回值 | Python 类型 | 对应公式符号与约束 |
| :--- | :--- | :--- |
| `it` | `int` | 当前迭代步数 $t$（测试覆盖 `it = 0, 1, ..., 24`） |
| `max_learning_rate` | `float` | 峰值学习率 $\alpha_{\max}$ |
| `min_learning_rate` | `float` | 最小保底学习率 $\alpha_{\min}$ |
| `warmup_iters` | `int` | 预热步数 $T_w$ |
| `cosine_cycle_iters` | `int` | 余弦退火结束时的绝对迭代步号 $T_c$ |
| **返回值** | `float` | 第 `it` 步应当使用的标量学习率 $\alpha_t$ |

- **实验室服务器验收命令**：

```bash
cd /data/home/xli/cs336/assignment1-basics
uv run pytest -k test_get_lr_cosine_schedule
```

> [!warning] 高频踩坑自检清单
> 1. **误把 `cosine_cycle_iters` 当作退火持续步数而非结束步号**：如果把余弦分母写成了 `(it - warmup_iters) / cosine_cycle_iters`（漏减了 `warmup_iters`），当 `it == cosine_cycle_iters` 时相位不到 $\pi$，学习率无法降到 `min_learning_rate`，在转入 `it > Tc` 的下一拍会发生断崖式跳变，单测直接挂在 `it=8..21`！
> 2. **在 `it == 0` 时人为改成第 1 步学习率**：虽然在实际 `train.py` 中有些工程师喜欢从 `it=1` 开始喂调度器以避免第 0 步零更新（或即便 `it=0` 时 `lr=0` 也无妨，因为 `AdamW` 在第 0 步仍会完成 `m_1, v_1` 的首步动量预热累积！），但 **`test_get_lr_cosine_schedule` 的 `expected_lrs[0]` 硬性断言等于 `0`（精确匹配 $0 / T_w \cdot \alpha_{\max} = 0$）**！在调度函数内部必须严格遵守 `it < warmup_iters` 返回 `(it / warmup_iters) * max_learning_rate`。
> 3. **极端配置防除零鲁棒性**：在后续做消融实验（如关闭 Warmup 设 `warmup_iters = 0`，或设 `cosine_cycle_iters == warmup_iters`）时，因为 `it >= 0`，当 `warmup_iters == 0` 时 `it < 0` 自然为 `False`，不会触发首分支 `it / 0`；但若 `cosine_cycle_iters <= warmup_iters`，第二分支可能出现除零，顺手在条件上用 `it < cosine_cycle_iters`（把 `it == cosine_cycle_iters` 归入返回 `min_learning_rate` 的第三分支，因为数学上 $t=T_c$ 本就恒等于 $\alpha_{\min}$！）即可天然免疫 `Tc == Tw` 时的 `0 / 0` 除零异常！

#### 2. 防剧透分步提示与完整参考实现

> [!tip]- 卡壳点我：三段分支边界与余弦相位提示
> 1. 第一分支：`if it < warmup_iters:` 直接返回 `(it / warmup_iters) * max_learning_rate`。
> 2. 第三分支前置（天然防 `Tc == Tw` 除零的小技巧）：`if it >= cosine_cycle_iters:` 直接返回 `min_learning_rate`（因为当 `it == cosine_cycle_iters` 时，$\cos(\pi) = -1 \implies 1 + \cos(\pi) = 0$，解析值本就精确等于 `min_learning_rate`！）。
> 3. 中间余弦分支：此时必然满足 `warmup_iters <= it < cosine_cycle_iters` 且 `cosine_cycle_iters - warmup_iters > 0`，计算 `progress = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)`，代入 `math.cos(math.pi * progress)` 即可。

> [!example]- 对照点我：完整参考实现代码、`adapters.py` 接线与 `test_optimizer` 关键节点核验
> 下面给出建议放入 `cs336_basics/optimizer.py` 的完整实现及 `tests/adapters.py` 接线代码：
>
> ```python
> # 文件路径建议：cs336_basics/optimizer.py
> import math
>
>
> def get_lr_cosine_schedule(
>     it: int,
>     max_learning_rate: float,
>     min_learning_rate: float,
>     warmup_iters: int,
>     cosine_cycle_iters: int,
> ) -> float:
>     """带线性预热的三段式余弦退火学习率调度函数。"""
>     # 阶段 1：线性预热 (it < T_w)
>     if it < warmup_iters:
>         return (it / warmup_iters) * max_learning_rate
>
>     # 阶段 3（含右端点 it == T_c，既精确等价又防止 T_c == T_w 时分母除零）
>     if it >= cosine_cycle_iters:
>         return min_learning_rate
>
>     # 阶段 2：余弦退火 (T_w <= it < T_c)
>     progress = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)
>     cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
>     return min_learning_rate + cosine_decay * (max_learning_rate - min_learning_rate)
> ```
>
> **`tests/adapters.py` 对应钩子接线代码**：
>
> ```python
> def run_get_lr_cosine_schedule(
>     it: int,
>     max_learning_rate: float,
>     min_learning_rate: float,
>     warmup_iters: int,
>     cosine_cycle_iters: int,
> ):
>     from cs336_basics.optimizer import get_lr_cosine_schedule
>     return get_lr_cosine_schedule(
>         it=it,
>         max_learning_rate=max_learning_rate,
>         min_learning_rate=min_learning_rate,
>         warmup_iters=warmup_iters,
>         cosine_cycle_iters=cosine_cycle_iters,
>     )
> ```
>
> **关键状态追踪（对照官方单测 `amax=1.0, amin=0.1, Tw=7, Tc=21`）**：
> - `it = 0`（`< 7`）：`0 / 7 * 1.0 = 0.0`（匹配 `expected_lrs[0] == 0`）；
> - `it = 1`（`< 7`）：`1 / 7 * 1.0 = 0.14285714285714285`；
> - `it = 7`（`== Tw`）：`progress = 0 / 14 = 0.0`，`0.1 + 0.5 * (1 + 1) * 0.9 = 1.0`（到达峰值）；
> - `it = 14`（退火中点）：`progress = 7 / 14 = 0.5`，`cos(0.5 * pi) = 0.0`，`0.1 + 0.5 * 1.0 * 0.9 = 0.55`；
> - `it = 21`（`== Tc`）及 `it = 22..24`（`> Tc`）：恒返回 `0.1`。25 个测试点全部在浮点机器精度 $10^{-16}$ 内完全吻合。

---

### 4.3 全局 L2 范数梯度裁剪的几何意义：保方向缩模长

在大规模网页语料（如 OpenWebText）训练期间，即使学习率调度得当，模型仍偶尔会撞上包含极端重复字符、罕见乱码或超长括号嵌套的“毒样本（Outlier Batch）”，或者在深层残差路径上偶然触发险峻的损失悬崖（Loss Cliff），导致某一步反向传播算出的梯度模长突然暴涨数百倍。如果不加拦截直接交给 `optimizer.step()`，单步巨大的权重跳变就会把模型一脚踢出已收敛的低损失流形，引发不可逆的 Loss Spike。

**全局梯度裁剪（Global Gradient Clipping）**位于 `loss.backward()` 之后、`optimizer.step()` 之前。它将全模型所有拥有有效梯度的参数梯度张量 $\{g_p\}_{p \in \mathcal{P}_{\text{grad}}}$ 视为**拼接在同一个超高维欧氏空间 $\mathbb{R}^{N}$ 中的单一联合梯度大向量 $g$**，先计算其整体 $\ell_2$ 范数：

$$
\|g\|_2 = \sqrt{ \sum_{p \in \mathcal{P}_{\text{grad}}} \|g_p\|_2^2 } = \sqrt{ \sum_{p \in \mathcal{P}_{\text{grad}}} \sum_{k} \bigl(g_{p, k}\bigr)^2 }
$$

随后将其与预设的最大范数上限 $M$（大模型预训练常规取 $M = 1.0$）比较，按如下分段规则原地更新每个参数的梯度：

$$
g_p \leftarrow \begin{cases} g_p, & \text{若 } \|g\|_2 < M \\[8pt] \dfrac{M}{\|g\|_2 + \varepsilon} \, g_p, & \text{若 } \|g\|_2 \ge M \end{cases}
$$

式中各符号含义如下：
- $\mathcal{P}_{\text{grad}} = \{p \in \text{parameters} \mid p.\text{grad} \neq \text{None}\}$：当前拥有非空梯度的参数集合；
- $M > 0$：允许的最大全局梯度 $\ell_2$ 范数阈值（`max_l2_norm`）；
- $\varepsilon = 10^{-6}$：防除零数值稳定常数（PyTorch `clip_grad_norm_` 官方默认值）。裁剪后新向量的总范数为 $\frac{M}{\|g\|_2 + \varepsilon}\|g\|_2 < M$，严格压在阈值 $M$ 略下方。

![全局L2范数梯度裁剪数学定义与拼接整体计算原则](assets/A1-03-优化器与训练循环/global_l2_gradient_clipping_formula.png)

来源时间：[00:00:17–00:01:12](https://www.bilibili.com/video/BV1NV8t6AE4T?p=12&t=17) — 读图要点：核心设计要点已用加粗字体标出——**范数必须对所有参数拼成的整体计算，绝不能对每个参数张量各自独立裁剪**！

**为什么绝不能“逐参数张量各自算范数、各自裁剪”？**
从多变量微积分的几何视角看，全模型联合梯度向量 $g = [g_{W_1}, g_{W_2}, \dots, g_{W_L}]$ 指向整个参数空间 $\mathbb{R}^N$ 中损失下降最快的精确方向。
- **全局联合裁剪**对所有层的梯度乘以**同一个正标量系数** $c = \frac{M}{\|g\|_2 + \varepsilon} \in (0, 1)$，缩放后的向量 $c \cdot g$ 与原梯度 $g$ **严格共线（夹角为 $0^\circ$）**，即**100% 保持了各层之间的相对梯度比例与真实最速下降方向，仅限制了这一步最多迈多远**！
- 反之，若对每一层独立裁剪，假设第 1 层梯度范数为 `100`、第 2 层为 `2`，独立裁剪到 `1.0` 会把两层范数强行拉平为 `1 : 1`，导致更新方向严重偏离真实负梯度方向，甚至在某些方向上令损失上升！

### 4.4 Problem (`gradient_clipping`)：接口契约、踩坑自检与三层实战

#### 1. `adapters.py` 接线契约与集群验收命令

- **官方钩子位置**：`tests/adapters.py` 中的 `run_gradient_clipping(parameters, max_l2_norm)`。
- **参数与副作用精确契约**：

| 参数 / 返回值 | 类型注解 | 契约说明 |
| :--- | :--- | :--- |
| `parameters` | `Iterable[torch.nn.Parameter]` | 可迭代的参数集合（注意：调用方常直接传入一次性生成器 `model.parameters()`！内部可能混有 `requires_grad=False` 即 `p.grad is None` 的冻结参数，`test_gradient_clipping` 专门冻结了最后一个参数 `t1[-1].requires_grad_(False)` 来抓这个 Bug！）。 |
| `max_l2_norm` | `float` | 最大允许全局 $\ell_2$ 范数 $M > 0$，数值稳定项固定取 $\varepsilon = 10^{-6}$。 |
| **返回值与副作用** | `adapters` 返回 `None`（底层工具函数可顺带返回裁剪前的 `total_norm` 便于 `train.py` 打日志！） | **原地修改（In-place）**每个非空 `p.grad` 张量的值。 |

- **实验室服务器验收命令**：

```bash
cd /data/home/xli/cs336/assignment1-basics
uv run pytest -k test_gradient_clipping
```

> [!warning] 高频踩坑自检清单（Python 生成器耗尽陷阱极其致命！）
> 1. **【最隐蔽 Python 陷阱】对 `parameters` 迭代器遍历了两次导致裁剪彻底静默失效！**
>    在 `test_nn_utils.py` 中传入的是 `tuple`，但在你自己的 `train.py` 中，你一定会写 `clip_gradient(model.parameters(), 1.0)`！**`model.parameters()` 返回的是一个一次性 Python 生成器（Generator）！** 如果你第一遍写 `total_norm = math.sqrt(sum(p.grad.pow(2).sum().item() for p in parameters if p.grad is not None))`，此时生成器已经被彻底耗尽；紧接着第二遍写 `for p in parameters: p.grad.mul_(scale)` 时，循环体**一次都不会执行**，梯度根本没被裁剪且不报任何错误！**必须在函数第一行先将其物化为梯度列表：`grads = [p.grad for p in parameters if p.grad is not None]`！**
> 2. **未过滤 `p.grad is None`**：在冻结部分层（如 `test_gradient_clipping` 中的 `t1[-1].requires_grad_(False)`）时，`p.grad` 为 `None`，直接访问 `p.grad.pow(2)` 会抛出 `AttributeError: 'NoneType' object has no attribute 'pow'`。
> 3. **真拼接所有梯度张量引爆双倍显存**：千万不要为了求整体范数真去调用 `torch.cat([g.view(-1) for g in grads])`！这会在 GPU 上瞬间额外申请一块与全模型参数等大的连续显存（在 7B 模型上就是白白多占 14~28 GB 导致 OOM）。利用毕达哥拉斯定理 $\|g\|_2 = \sqrt{\sum_p (\|g_p\|_2)^2}$，先对每个梯度张量各自求二范数标量，再将几十个标量 `torch.stack` 起来求一次二范数，额外显存开销几乎为 **0 Bytes**，且全程驻留在 GPU 上无需每个参数调 `.item()` 阻塞 CPU-GPU 流水线！
> 4. **漏加 `eps = 1e-6` 或与 `torch.nn.utils.clip_grad_norm_` 对齐失败**：官方单测直接拿 `torch.nn.utils.clip_grad.clip_grad_norm_(t1, max_norm)` 的结果做 `atol=1e-5` 逐元素比对，缩放因子务必严格写成 `max_l2_norm / (total_norm + 1e-6)`。

#### 2. 防剧透分步提示与完整参考实现

> [!tip]- 卡壳点我：单次生成器物化与零显存开销范数聚合提示
> 1. **第一步（单次遍历提取非空梯度列表）**：`grads = [p.grad for p in parameters if p.grad is not None]`。若 `not grads:` 直接返回 `0.0`。
> 2. **第二步（GPU 原生分块二范数聚合）**：用 `@torch.no_grad()` 包裹函数；对每个 `g` 计算 `torch.linalg.vector_norm(g, ord=2)`（默认在 FP32 累加或可转为 `torch.float32`），再用 `torch.stack(...)` 拼成一个长度仅为参数张量个数的一维小向量，再调一次 `torch.linalg.vector_norm(..., ord=2)` 即得精确全局 `total_norm`！
> 3. **第三步（条件原地缩放）**：计算 `clip_coef = max_l2_norm / (total_norm + eps)`；若 `clip_coef < 1.0`（或 `total_norm >= max_l2_norm`），遍历 `for g in grads: g.mul_(clip_coef)` 原地缩放。

> [!example]- 对照点我：完整参考实现代码、`adapters.py` 接线与冻结参数混合裁剪手算追踪
> 下面给出建议放入 `cs336_basics/nn_utils.py` 的工业级参考实现（无 `.item()` 逐层同步阻塞、兼容一次性生成器、额外返回裁剪前总范数供训练监控日志打印）：
>
> ```python
> # 文件路径建议：cs336_basics/nn_utils.py
> from collections.abc import Iterable
> import torch
> from torch import Tensor
>
>
> @torch.no_grad()
> def clip_gradient(
>     parameters: Iterable[torch.nn.Parameter],
>     max_l2_norm: float,
>     eps: float = 1e-6,
> ) -> Tensor:
>     """原地裁剪参数集合的全局联合 L2 梯度范数，并返回裁剪前的全局范数张量。"""
>     # 1. 一次性物化所有非空梯度张量，彻底规避 model.parameters() 生成器二次遍历耗尽陷阱
>     grads = [p.grad for p in parameters if p.grad is not None]
>     if not grads:
>         return torch.tensor(0.0)
>
>     # 2. 分张量求 L2 范数后再合并求总 L2 范数（无需 torch.cat 拷贝大张量，零额外显存峰值）
>     per_tensor_norms = torch.stack(
>         [torch.linalg.vector_norm(g.to(torch.float32), ord=2) for g in grads]
>     )
>     total_norm = torch.linalg.vector_norm(per_tensor_norms, ord=2)
>
>     # 3. 仅当总范数达到或超过上限 M 时，按 M / (||g||_2 + eps) 等比例原地缩放全部梯度
>     if total_norm >= max_l2_norm:
>         scale = max_l2_norm / (total_norm + eps)
>         for g in grads:
>             g.mul_(scale.to(g.dtype))
>
>     return total_norm
> ```
>
> **`tests/adapters.py` 对应钩子接线代码**：
>
> ```python
> def run_gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
>     from cs336_basics.nn_utils import clip_gradient
>     clip_gradient(parameters=parameters, max_l2_norm=max_l2_norm)
> ```
>
> **关键状态追踪（含冻结参数的双层网络梯度手算验证）**：
> - **输入状态**：设模型有 3 个参数张量：$p_1$ 的梯度 `g1 = [3.0, 0.0]`，$p_2$ 的梯度 `g2 = [0.0, 4.0]`，$p_3$ 被冻结（`p3.grad = None`），设定裁剪上限 `max_l2_norm = 1.0`，`eps = 1e-6`。
> - **提取有效梯度**：`grads = [g1, g2]`（`p3` 被安全跳过）。
> - **计算全局联合二范数**：`per_tensor_norms = [3.0, 4.0]`，`total_norm` $= \sqrt{3^2 + 4^2} = \mathbf{5.0} \ge 1.0$。
> - **计算缩放系数与原地更新**：`scale` $= \frac{1.0}{5.0 + 10^{-6}} \approx 0.19999996$；更新后 `g1` $\approx [0.5999999, 0.0]$，`g2` $\approx [0.0, 0.7999998]$。
> - **几何不变量校验**：新联合范数 $\sqrt{0.6^2 + 0.8^2} \approx 0.9999998 < 1.0$，且两层梯度模长之比依然严格保持 $\|g_1\|_2 : \|g_2\|_2 = 3 : 4$！

---

### 自测

在进入第五章将上述组件组装进数据流与训练主循环之前，请合上上面的折叠代码框，独立思考并回答以下两道跨题迁移诊断题：

1. **生成器与优化器顺序诊断**：某同学在 `train.py` 中写下了如下两行代码：
   ```python
   clip_gradient(model.parameters(), max_l2_norm=1.0)
   optimizer.step()
   ```
   他在 `clip_gradient` 中没有先构造列表，而是第一段写了 `norm_sq = sum((p.grad ** 2).sum() for p in parameters if p.grad is not None)`，第二段写了 `if norm_sq ** 0.5 >= max_l2_norm: for p in parameters: ...`。奇怪的是，他在跑 `uv run pytest -k test_gradient_clipping` 时**居然满分通过了官方单测**，但一上 TinyStories 真实训练却频繁在遇到脏样本时发生 Loss 爆炸！请精准指出为什么官方单测没抓出这个 Bug，而在 `train.py` 中却会彻底失效？
2. **AdamW 超参耦合与重缩放推理**：假设你在单张 RTX 3090 上用 `batch_size = 64`、峰值学习率 $\alpha_{\max} = 3 \times 10^{-4}$、解耦权重衰减率 $\lambda = 0.1$ 训练 TinyStories。现在你切到 4 卡数据并行（等效 `batch_size = 256` 放大 4 倍），总训练 Token 数不变（故总更新步数 $T$ 缩减为原来的 $1/4$），并按平方根法则将峰值学习率放大 2 倍至 $\alpha'_{\max} = 6 \times 10^{-4}$。如果我们希望**每处理相同数量的训练 Token 后，权重衰减对参数施加的几何收缩总倍率保持不变**，新的解耦权重衰减系数 $\lambda'$ 应当调整为多少？如果当初用的是传统耦合 $\ell_2$ 正则的 Adam，能否做这样干净的线性解耦换算？

### 参考解答

1. **诊断 1 解析**：
   - **为什么官方单测通过了**：查看 `tests/test_nn_utils.py` 第 62–76 行，官方单测构造的输入是 `t1_c = tuple(torch.nn.Parameter(...) for t in tensors)`——**`tuple` 是可重复遍历的容器序列（Sequence）**，对其执行两次 `for p in parameters:` 每次都会从头产生新的迭代器，因此单测顺利通过！
   - **为什么 `train.py` 彻底失效**：在真实训练脚本中传入的 `model.parameters()` 返回的是一个**一次性生成器（Generator Iterator）**。第一段 `sum(... for p in parameters ...)` 已经把生成器推进到了 `StopIteration` 末尾；第二段 `for p in parameters:` 拿到的已经是空迭代器，循环体 `0` 次执行！结果无论梯度范数飙升到 `1000` 还是 `10000`，所有梯度都原封不动地漏进了 `optimizer.step()`。修复方案正是在函数入口执行 `grads = [p.grad for p in parameters if p.grad is not None]` 一次性物化为列表。
2. **诊断 2 解析**：
   - 在解耦 AdamW 中，每一步权重衰减施加的纯收缩因子为 $(1 - \alpha \lambda) \approx \exp(-\alpha \lambda)$。原本走 $4$ 步（处理 $4 \times 64 = 256$ 个样本序列）累积的衰减指数为 $4 \times (\alpha_{\max} \lambda) = 4 \times (3 \times 10^{-4} \times 0.1) = 1.2 \times 10^{-4}$。
   - 放大 Batch Size 4 倍后，处理同样 $256$ 个样本序列只走 $1$ 步，步学习率变为 $\alpha'_{\max} = 6 \times 10^{-4}$。要令单步衰减指数 $\alpha'_{\max} \lambda' = 1.2 \times 10^{-4}$ 保持严格相等，应取：

$$
\lambda' = \frac{4 \, \alpha_{\max} \lambda}{\alpha'_{\max}} = \frac{4 \times 3 \times 10^{-4} \times 0.1}{6 \times 10^{-4}} = \mathbf{0.2}
$$

   - 若使用传统耦合 $\ell_2$ 正则的 Adam，$\lambda \theta$ 被混入 $m_t$ 与 $\sqrt{v_t}$ 中，分母 $\sqrt{v_t}$ 本身又随 Batch Size 增大（梯度噪声方差减小为 $1/4$）而发生非线性变化，根本无法通过简单的代数比例独立换算 $\lambda'$——这再次印证了 AdamW“解耦”设计的巨大工程优越性。

### 本章小结

- **Log-Sum-Exp 交叉熵**适用于一切多分类与自回归分布拟合场景：通过减去词表维最大值 $m_i$ 并解析抵消分子的 $\log\exp$，将计算转化为线性差项加 $\log\sum\exp(\le 0)$ 有界项，彻底根除大 Logit 上溢与极小概率下溢为 0 的 `NaN` 风险；但在混合精度训练下**务必先显式转为 FP32**。
- **解耦 AdamW** 以额外 $8N$ Bytes（FP32 下）的一阶、二阶矩状态显存开销换取各层自适应步长能力；实现时必须坚守三条红线：**步数 `t` 从 1 起算**、**$\varepsilon$ 置于根号外**、**权重衰减严格乘基础学习率 `lr` 而非偏置修正步长 $\alpha_t$**。
- **线性预热余弦退火与全局梯度裁剪**构成了稳定训练的双保险：前者保护早期未收敛的二阶矩统计与注意力分布并在后期平滑沉降（注意 $T_c$ 是结束绝对步号），后者在保持全模型联合梯度精确方向不变的前提下，截断异常样本引发的单步巨幅跳变（注意先将 `parameters` 生成器物化为列表）。
