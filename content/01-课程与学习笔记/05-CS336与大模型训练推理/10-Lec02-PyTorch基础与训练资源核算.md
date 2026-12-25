# CS336 第 2 讲：PyTorch 底层张量机制与大模型训练资源核算

- **原视频标题**：斯坦福 CS336：从零开始构建大模型（2026 年春季）· P2：PyTorch 与资源核算（Resource Accounting）
- **主讲人**：Percy Liang（斯坦福大学教授、CRFM 主任）
- **视频来源**：[斯坦福 CS336（2026 春季）P2：PyTorch 与资源核算](https://www.bilibili.com/video/BV1msTD6CE6j?p=2)（BV 号：`BV1msTD6CE6j`，分 P：`P2`）
- **视频时长**：`01:17:21`（`4641.33` 秒）
- **证据与参考来源**：Bilibili 时间轴字幕与 1080P Executable Lecture 原片画面逐帧核验、Datawhale `diy-llm` 第三章参考融合
- **生成日期**：2026-12-25
- **配图资源目录**：`assets/Lec02-PyTorch基础与训练资源核算`
- **课程导航**：上一讲：[Lec01-课程总览与分词器(Tokenization)](Lec01-课程总览与分词器(Tokenization).md) ｜ 下一讲：[Lec03-Transformer架构演进与训练细节](Lec03-Transformer架构演进与训练细节.md)

![原视频封面](assets/Lec02-PyTorch基础与训练资源核算/cover.jpg)

---

## 一、为什么需要资源核算：从扩展定律到两道驱动性“餐巾纸估算”

在编写任何一行 Transformer 模型代码之前，大模型工程师首先面对的是一道硬性的物理边界：**给定的 GPU 集群到底能不能装下这个模型？跑完目标数据量究竟要花几天还是几年？** 小规模深度学习实验可以通过“先跑起来看看报不报 `OutOfMemoryError`、看一眼进度条剩几小时”来试错；一旦进入百亿至千亿参数规模，一次完整预训练动辄消耗数百万美元算力与数月墙钟时间（Wall-clock Time），盲目试错在工程上完全不可行。

本讲暂时剥离复杂的注意力架构细节，采用斯坦福 CS336 标志性的 **“可执行讲义（Executable Lecture）”** 方式——所有幻灯片本身就是一份现场逐行运行、实时展示变量内存与数值状态的 Python 脚本。我们将自底向上穿透 PyTorch 张量内存布局、浮点精度编码、维度命名式张量运算、矩阵乘法 FLOPs 账本、Roofline 硬件带宽模型，直至拼装出支持混合精度、梯度累积与激活检查点的完整训练闭环。

**阅读本讲所需的最短先修基础**：读者只需熟悉 Python 基础语法、矩阵乘法 $(M \times K) \times (K \times N) \to (M \times N)$ 的行列点积规则，以及微积分中的单变量链式法则 $\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y}\frac{\partial y}{\partial x}$。凡涉及 IEEE 754 浮点二进制位级结构、GPU 显存层级、爱因斯坦求和约定与反向传播矩阵求导的部分，正文均从零给出完整定义与逐步推导。

### 1.1 开场实证：Marin 扩展定律（Scaling Laws）预测如何精准命中

课堂伊始，Percy Liang 分享了斯坦福 CRFM 开源大模型项目 **Marin**（自动语音识别常误译为“海洋项目”）刚刚跑完的一组真实扩展定律结果——**Delphi Scaling Suite**。这组实验直观展示了“精确核算浮点运算量（FLOPs）”在现代大模型研发中的核心地位。

![Marin项目Delphi扩展定律IsoFLOPs拟合与外推预测结果](assets/Lec02-PyTorch基础与训练资源核算/marin_scaling_laws_forecast.png)

来源时间：[00:00:07–00:00:56](https://www.bilibili.com/video/BV1msTD6CE6j?p=2&t=7) — 读图要点：横轴为训练 Token 总数（对数坐标 $10^9 \to 10^{14}$），纵轴为 Paloma 宏平均验证集损失（Paloma macro loss）；上方每一条彩色 U 型抛物线代表同一总算力预算（IsoFLOPs，从 $3\times 10^{18}$ 到 $3\times 10^{20}$ FLOPs）下不同模型大小与 Token 配比的实测结果，包络线虚线向右下外推至 $10^{23}$ FLOPs、Marin 32B 乃至 GPT-5 等效算力点。

在图中的每一条彩色 **等算力曲线（IsoFLOPs Curve）** 上，总训练浮点运算预算 $C$ 固定不变：曲线偏左意味着“模型参数偏大、训练 Token 偏少（欠训练）”，曲线偏右意味着“模型参数偏小、训练 Token 过多（容量受限）”，而每条 U 型曲线的最低点（图中带叉圆点）就是该算力预算下的**计算最优前沿（Compute-Optimal Frontier）**。

研究团队仅利用 $3 \times 10^{18}$ 至 $3 \times 10^{20}$ FLOPs 的一系列小规模实验拟合出虚线所示的幂律缩放曲线，随后在 $10^{21}$、$10^{22}$ 直至 **$1 \times 10^{23}$ FLOPs** 预算下启动真实大规模训练。实测收敛后的验证集损失与事前外推预测值之间的偏差（$\Delta \text{loss}$）分别仅为 `+0.011`、`+0.005` 和 **`+0.005`**！若继续沿该虚线外推至 Marin 32B 乃至 **GPT-5 等效算力水平**，损失可进一步逼近 `2.0` 附近。这一结果揭示了一条关键工程准则：在大模型时代，**算力（FLOPs）与显存（Bytes）是可以被事前精密核算并预测最终模型能力的硬通货**。

### 1.2 驱动问题一：1024 张 H100 训 70B 模型 15T Tokens 要多久？

为了建立对系统资源的定量体感，Percy 在 `motivating_questions()` 函数中抛出了本讲的第一道“餐巾纸估算（Back-of-the-envelope Calculation / Napkin Math）”工程题：

> **驱动问题 1**：假设手头有 **1024 张 NVIDIA H100 GPU**，要在 **15T（$15 \times 10^{12}$）个 Token** 上从头预训练一个 **70B（$70 \times 10^9$ 参数，如 LLaMA-3 70B 量级）** 的稠密语言模型，需要训练多少天？

> [!note] 课堂细节勘误（`B100s` → `H100s`）
> 在原片 `00:02:08` 处，代码注释第 72 行原文写的是 `on 1024 B100s?`，Percy 现场读题时立即口头纠正为 `Actually this should be H100`，且下方第 74 行代码实际调用的变量正是 `h100_flop_per_sec = 1979e12 / 2`。

![课堂可执行讲义motivating_questions两道餐巾纸估算现场运行结果](assets/Lec02-PyTorch基础与训练资源核算/motivating_questions_napkin_math.png)

来源时间：[00:02:00–00:03:48](https://www.bilibili.com/video/BV1msTD6CE6j?p=2&t=120) — 读图要点：左上角蓝色悬浮框展示了 `motivating_questions()` 逐行执行后的精确内存变量值，其中 `total_flops = 6.300e+24`、`flops_per_day = 4.377e+22`、`days = 143.9266`；下半部分展示了 8 张 H100 上按 `2 + 2 + (4 + 4) = 12` 字节/参数算得 `num_parameters = 53,333,333,333.333`（约 53.3B）。

回答这道时间估算题只需三步代数推演，每一步背后的物理机制都将在后续章节严格证明：

1. **核算模型训练所需的总浮点运算量（Total FLOPs）**：
   对于参数量为 $N$、训练总 Token 数为 $D$ 的稠密 Transformer 模型，完成一次完整的前向传播加反向传播，经验总计算量满足经典的 **$6ND$ 法则**（第六章将严格证明前向占 $2ND$、反向占 $4ND$）：

$$
C_{\text{total}} \approx 6 N D
$$

   式中各符号含义与量纲如下：
   - $C_{\text{total}}$：整个预训练周期所需执行的浮点运算总次数，单位为 $\text{FLOPs}$（无量纲计数）；
   - $N$：模型可学习参数总数（Parameter Count），本题中 $N = 70 \times 10^9$；
   - $D$：训练语料包含的 Token 总数（Dataset Size in Tokens），本题中 $D = 15 \times 10^{12}$。

   代入数值可得总工作量：

$$
C_{\text{total}} = 6 \times (70 \times 10^9) \times (15 \times 10^{12}) = 6.3 \times 10^{24}\text{ FLOPs}
$$

2. **核算集群每天实际可交付的有效算力（Effective FLOPs/day）**：
   查阅 NVIDIA H100 SXM 官方白皮书，其 BF16 Tensor Core 峰值标称为 `1979 TFLOP/s`（即 $1979 \times 10^{12}\text{ FLOP/s}$）。但白皮书脚注标明该数字仅针对 **2:4 半结构化稀疏矩阵**；训练常规**稠密（Dense）**矩阵时硬件理论峰值必须减半（第四章详述），即单卡理论稠密峰值为：

$$
P_{\text{peak}} = \frac{1979 \times 10^{12}}{2} = 989.5 \times 10^{12}\text{ FLOP/s}
$$

   受限于显存带宽搬运、非矩阵乘逐元素算子以及千卡分布式通信开销，GPU 不可能 100% 时间满载运行。工程上引入 **模型算力利用率（Model FLOPs Utilization, MFU）** 度量实际有效吞吐占稠密理论峰值的比例。取大型集群良好调优后的典型值 $\text{MFU} = 0.5$，1024 张 H100 每天（$86400$ 秒）实际交付的有效浮点运算数为：

$$
C_{\text{day}} = P_{\text{peak}} \times \text{MFU} \times N_{\text{GPU}} \times 86400
$$

   式中各新增符号含义如下：
   - $C_{\text{day}}$：集群每 24 小时交付的有效模型浮点运算总量，单位为 $\text{FLOPs/day}$；
   - $P_{\text{peak}}$：单张 GPU 在对应数据精度下的稠密理论峰值算力，单位为 $\text{FLOP/s}$；
   - $\text{MFU}$：模型算力利用率，取值范围 $(0, 1]$，无量纲；
   - $N_{\text{GPU}}$：参与训练的 GPU 总卡数，本题为 $1024$。

   代入课堂代码数值核验：

$$
C_{\text{day}} = 989.5 \times 10^{12} \times 0.5 \times 1024 \times (60 \times 60 \times 24) \approx 4.3774 \times 10^{22}\text{ FLOPs/day}
$$

3. **相除得出训练墙钟天数**：

$$
T_{\text{days}} = \frac{C_{\text{total}}}{C_{\text{day}}} = \frac{6.3 \times 10^{24}}{4.3774 \times 10^{22}} \approx 143.9266\text{ 天} \approx 144\text{ 天}
$$

   （课堂上 Percy 看着弹窗里的 `143.9266` 随口读作“143 天”，四舍五入即为 **144 天**。）哪怕动用 1024 张顶级 H100 昼夜不停满负荷运转，训练一个 LLaMA-3 70B 规模的模型仍需**近五个月**！这也解释了为何将 MFU 从 `0.35` 优化到 `0.55` 就能直接省下数百万美元机时费。

### 1.3 驱动问题二：8 张 H100 用朴素 AdamW 最大能装下多大模型？

算清了时间账单，再看显存容量账单。Percy 紧接着提出第二道驱动性工程问题：

> **驱动问题 2**：在单台 8 卡服务器（**8 张 80GB H100 GPU**，总计 `640 GB` HBM 显存）上，使用大模型标配的 **AdamW 优化器**进行朴素训练（不做激活检查点或模型压缩），理论上最大能装下多少参数的模型？

许多初学者的第一反应是：“8 张 80GB 共有 $640\text{ GB}$ 显存；如果用 16 位浮点数（2 字节/参数）存模型，岂不是能装下 $640 / 2 = 320\text{B}$ 参数？就算用 32 位浮点数（4 字节/参数），也能装 $640 / 4 = 160\text{B}$ 参数！”

**这一直觉把“推理静态权重显存”误当成了“训练总显存”，在工程上会直接导致显存爆仓。** 训练期间，GPU 显存除存放**模型参数（Parameters）**外，反向传播必须为每个参数存放一份**梯度（Gradients）**，而有状态优化器 AdamW 还必须为每个参数维护**一阶动量（First Moment $m$）**与**二阶动量（Second Moment $v$）**两个历史统计状态！

值得注意的是，在不同精度配置与分布式框架约定下，“每参数静态显存字节数（Bytes per Parameter）”存在**四种高频工程口径**。我们将课堂 2026 现场代码口径与工业界完整混合精度口径统一汇总对比如下：

![补充示意图：AdamW 训练静态显存账本全景对比（12 / 16 / 18–20 Bytes/Param）](assets/Lec02-PyTorch基础与训练资源核算/adamw_memory_ledger_comparison.svg)

下面结合课堂代码与底层数值需求，逐一拆解这四种口径的精确来源：

1. **口径 ①：课堂 2026 现场代码简化混合精度（`12 bytes/param` → 上界 `53.3B`）**
   在上方截图第 81 行中，Percy 写下的现场表达式为：
   ```python
   h100_bytes = 80e9
   bytes_per_parameter = 2 + 2 + (4 + 4)  # parameters, gradients, optimizer state -> 12
   num_parameters = (h100_bytes * 8) / bytes_per_parameter  # 53,333,333,333.333 (~53.3B)
   ```
   这里假设参数本体直接以 BF16 存储（`2 B`），梯度以 BF16 存储（`2 B`），而 AdamW 的一阶矩 $m$ 与二阶矩 $v$ 为防止平方累加下溢必须用 FP32 存储（`4 + 4 = 8 B`），不额外保留 FP32 主权重副本，合计 $2 + 2 + 8 = \mathbf{12\text{ B/param}}$，故 $640 \times 10^9 / 12 \approx \mathbf{53.3\text{B}}$。

2. **口径 ②：纯 FP32 朴素实现（`4 + 4 + 8 = 16 bytes/param` → 上界 `40B`）**
   **延伸解释（对照 Datawhale `diy-llm` 朴素全单精度基准）**：若完全不使用低精度，所有张量均采用 PyTorch 默认的 `float32`（4 字节），则参数（`4 B`）+ 梯度（`4 B`）+ AdamW 一阶与二阶矩（`4 + 4 = 8 B`）合计 **$16\text{ B/param}$**。此时 8 张 H100 的静态参数上界立即降至：

$$
N_{\max,\text{fp32}} = \frac{8 \times 80 \times 10^9\text{ bytes}}{16\text{ bytes/param}} = 40 \times 10^9 = \mathbf{40\text{B}}
$$

3. **口径 ③：带 FP32 主权重（Master Weights）的标准混合精度（`2 + 2 + 4 + 8 = 16 bytes/param` → 上界 `40B`）**
   **延伸解释**：为什么工业界很少直接采用口径 ① 在 BF16 参数上原地做 `p -= lr * update`？如第二章 2.3 节将定量证明的，BF16 仅有 7 位尾数，当学习率 $\eta \sim 10^{-4}$ 时，微小更新量加到量级为 $1.0$ 的 BF16 权重上会被直接舍入抹零（梯度更新停滞）！因此经典混合精度论文（Micikevicius et al., 2017）要求在优化器中额外保留一份 **FP32 主权重副本（`4 B`）** 用于高精度累加更新，每步开始前再拷贝/转换出 BF16 工作权重（`2 B`）用于前向与反向矩阵乘，配合 BF16 梯度（`2 B`）和 FP32 的 $m, v$ 状态（`8 B`），静态显存恰好也是 $2 + 2 + 4 + 8 = \mathbf{16\text{ B/param}}$（对应上界 **40B**）！

4. **口径 ④：大规模分布式框架的 FP32 梯度累加缓冲（`18–20 bytes/param` → 上界 `32B–35.6B`）**
   **延伸解释**：在 Megatron-LM 等大规模预训练引擎中，开启梯度累积与跨卡梯度归约（Reduce-Scatter / All-Reduce）时，多个微批次的 BF16 梯度连续相加同样可能损失精度，因此系统常直接分配一块持久化的 **FP32 主梯度累加缓冲区（`4 B`）**：
   - 若反向传播算出的局部梯度即时累加进 FP32 梯度缓冲并释放临时张量，静态账本为：`2 B`（BF16 权重）+ `4 B`（FP32 累加梯度）+ `4 B`（FP32 主权重）+ `8 B`（FP32 $m, v$）= **$18\text{ B/param}$**（8 卡上界约 $640 / 18 \approx \mathbf{35.6\text{B}}$）；
   - 若在通信与优化器更新交界处同时驻留 BF16 通信梯度（`2 B`）与 FP32 梯度副本（`4 B`），峰值静态账本高达 $2 + 2 + 4 + 4 + 8 = \mathbf{20\text{ B/param}}$（8 卡上界仅为 $640 / 20 = \mathbf{32\text{B}}$）。

> [!warning] 致命前提警告：上述上界尚未计入动态“激活值（Activations）”！
> Percy 在代码第 83 行特意写下警示 `Caveat: activations are not accounted for (depends on batch size and sequence length)`。在真实训练中，前向传播每一层的中间激活张量都必须驻留显存，等待反向传播用来求权重梯度；激活显存随批次大小 $B$ 和序列长度 $S$ 急剧膨胀。因此 `40B` 或 `53.3B` 只是“静态状态刚好塞满显存、但连 `batch_size = 1` 都跑不起来”的绝对硬上界！

### 1.4 本讲三大核心收获与容量单位约定

在正式进入张量底层之前，Percy 概括了本讲贯穿始终的三层学习目标：
- **机制（Mechanics）**：彻底弄清 PyTorch 的核心语义（张量、视图、自动求导、优化器状态），确认底层“没有任何黑魔法（no magic）”。
- **思维模式（Mindset）**：养成**肌肉记忆级的资源核算习惯**——每写下一行代码、每创建一个张量，脑海中立即浮现它占多少字节显存、触发多少次 FLOPs。
- **工程直觉（Intuitions）**：理解算力、显存容量与显存带宽三者如何共同决定训练和推理瓶颈。

> [!note] 延伸解释：硬件标称十进制 `GB` 与操作系统二进制 `GiB` 的换算细则
> 做“餐巾纸口算”时，课堂代码直接按十进制 `80e9 bytes`（$80 \times 10^9$ 字节）近似 H100 显存以方便心算；而在查看 `nvidia-smi` 或调用 `torch.cuda.memory_allocated()` 做精确字节断言时，软件工具常使用 $1024$ 进制（$1\text{ GiB} = 2^{30}\text{ bytes} \approx 1.0737 \times 10^9\text{ bytes}$，$1\text{ MiB} = 2^{20}\text{ bytes}$）。例如 H100 SXM5 实测可用物理显存约为 `79.15 GiB`（约 $85.0 \times 10^9$ 字节，因采用 5 颗 HBM3 堆栈）。正文在架构级估算时遵循课堂十进制惯例，在代码字节级核验时将明确写出精确乘法因子（如 `1024 * 1024`）。

### 自测

假设某团队准备在 **256 张 NVIDIA H100 SXM GPU**（单卡稠密 BF16 峰值 `989.5 TFLOP/s`，单卡显存按 $80\text{ GB} = 80 \times 10^9\text{ bytes}$ 计）上训练一个 **32B（$32 \times 10^9$ 参数）** 的稠密大模型，语料规模为 **4T（$4 \times 10^{12}$）个 Token**：
1. 若采用**带 FP32 主权重与 FP32 梯度累加缓冲**的工业级混合精度 AdamW 方案（`18 bytes/param`），且不采用跨卡模型状态切分（即每张卡或每个 8 卡节点需完整容纳一份静态状态），单台 **8 卡 H100 节点（总显存 640 GB）** 扣除静态状态后，还能为**动态激活值与临时缓冲**留出多少 GB 显存？
2. 若集群端到端实测 **$\text{MFU} = 0.45$**，完成全部 4T Token 预训练需要多少天？（请保留一位小数，并指出若误把白皮书稀疏峰值 `1979 TFLOP/s` 当作稠密峰值会造成多大的工期误判。）

### 参考解答

1. **静态显存核算与剩余激活空间**：
   - 在 `18 bytes/param` 口径下（`2 B` BF16 权重 + `4 B` FP32 累加梯度 + `4 B` FP32 主权重 + `8 B` FP32 AdamW 一阶/二阶矩），`32B` 模型的静态显存总占用为：

$$
M_{\text{static}} = 32 \times 10^9 \times 18\text{ bytes} = 576 \times 10^9\text{ bytes} = 576\text{ GB}
$$

   - 单台 8 卡 H100 节点总显存为 $8 \times 80\text{ GB} = 640\text{ GB}$（假设在节点内通过张量并行或 ZeRO-3 均匀分摊静态状态）。扣除 $576\text{ GB}$ 静态显存后，全节点仅剩：

$$
M_{\text{remaining}} = 640\text{ GB} - 576\text{ GB} = \mathbf{64\text{ GB}}
$$

   平均到每张卡仅剩 **$8\text{ GB}$** 可用于存放全部层的前向激活值、CUDA 上下文及通信缓冲区——这意味着如果不开启第六章将介绍的**激活检查点（Activation Checkpointing）**或跨节点状态切分，稍微增大 `batch_size` 或上下文长度就会立刻触发 OOM！

2. **训练总天数核算与错解诊断**：
   - 第一步算总计算量：$C_{\text{total}} \approx 6 N D = 6 \times (32 \times 10^9) \times (4 \times 10^{12}) = 7.68 \times 10^{23}\text{ FLOPs}$。
   - 第二步算 256 卡集群每日有效算力（$\text{MFU} = 0.45$）：

$$
C_{\text{day}} = 989.5 \times 10^{12} \times 0.45 \times 256 \times 86400 \approx 9.8488 \times 10^{21}\text{ FLOPs/day}
$$

   - 第三步求训练天数：

$$
T_{\text{days}} = \frac{7.68 \times 10^{23}}{9.8488 \times 10^{21}} \approx \mathbf{78.0\text{ 天}}
$$

   - **常见错解诊断**：若未阅读 H100 白皮书细则，直接将 `1979 TFLOP/s`（2:4 稀疏峰值）代入分母，算出的工期将虚报为 **39.0 天**，导致项目排期与算力预算直接偏差整整一倍（少估 39 天）！

### 本章小结

- **核心法则**：稠密大模型预训练总计算量满足 $C \approx 6ND$；集群墙钟时间由总计算量除以“单卡稠密峰值 $\times$ MFU $\times$ 卡数”决定；AdamW 训练静态显存远大于推理权重显存，依精度策略不同占 **$12\text{–}20\text{ bytes/param}$**（纯 FP32 与标准混合精度均为 `16 B/param`）。
- **适用条件与失效边界**：$6ND$ 仅统计主干矩阵乘法，适用于上下文长度适中的稠密模型（超长上下文下自注意力平方项将打破该近似，见 6.2 节）；静态显存上界公式完全忽略了与 `batch_size × seq_len` 成正比的前向激活值，绝不可直接作为实际可训练的最大参数规模。

---

## 二、张量内存底层机制与低精度浮点表示体系

第一章的两道餐巾纸估算让我们看到：每个元素占 `4` 字节、`2` 字节还是 `0.5` 字节，直接决定了百亿模型能否塞进显存以及硬件能以多高吞吐运转。为了把显存核算精确到每一个字节，并彻底搞清为何改变张量形状有时“零成本瞬间完成”、有时却让显存翻倍甚至报错，我们必须下沉到 PyTorch 的最底层构建单元——**张量（Tensor）**。

### 2.1 万物皆张量：物理一维 Storage、步长（Stride）零拷贝视图与连续内存拷贝

在 PyTorch 乃至所有现代深度学习框架中，**参数（Parameters）、梯度（Gradients）、优化器状态（Optimizer States）、输入数据（Data）与中间激活值（Activations）全都是张量**。课堂上 Percy 展示了开源大模型 **DeepSeek-V3.2** 在 HuggingFace 仓库中的 `model.safetensors.index.json` 清单：所谓“一个几百 GB 的大模型文件”，剥开外壳后不过是一张记录了成百上千个命名张量（各自具有特定形状 `shape` 与数据类型 `dtype`）的字典表。

从逻辑上看，张量是标量（0 维）、向量（1 维，如 `torch.zeros(4)`）、矩阵（2 维，如 `torch.zeros(4, 8)`）向任意秩（Rank，即维度个数）的推广；例如在 Transformer 多头注意力层中，我们时刻与形状为 `(Batch, Sequence, Heads, HeadDim)` 的 4 维张量打交道。可以用以下几种基础 API 在内存中创建张量：

```python
import torch
import torch.nn as nn

# 1. 从 Python 嵌套列表直接构造（默认推断浮点字面量为 float32）
x_list = torch.tensor([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]])

# 2. 分配全 0、全 1 或标准正态分布随机张量
x_zeros = torch.zeros(4, 8)   # shape=(4, 8), dtype=torch.float32
x_randn = torch.randn(4, 8)   # 均值为 0、方差为 1 的高斯随机矩阵

# 3. 仅分配未初始化物理内存（极快），随后原地填充截断正态分布
x_empty = torch.empty(4, 8)
nn.init.trunc_normal_(x_empty, mean=0.0, std=1.0, a=-2.0, b=2.0)
```

**补充推导（参考 Datawhale `diy-llm` 与 PyTorch 底层规范）：多维张量究竟是如何存放在一维物理内存条里的？**

计算机的物理内存（无论是 CPU RAM 还是 GPU HBM）在硬件寻址层面只是一条**一维线性连续的字节数组**，并不存在天然的“二维网格”或“四维超立方体”。PyTorch 通过将每个 `torch.Tensor` 对象拆分为**轻量级头部元数据（Metadata）**与**底层一维物理存储区（`UntypedStorage`）**两层结构来桥接多维逻辑与一维硬件：

- **底层存储区（`Storage`）**：一块真正存放数值字节的连续一维内存块，可通过 `x.untyped_storage().data_ptr()` 查看其物理首地址指针（Pointer）。
- **头部元数据（`Metadata`）**：仅占几十字节的描述结构，核心包含四个字段：指向 Storage 的首地址指针 `data_ptr`、起始偏移量 `storage_offset`、各维度逻辑大小 `size`（即 `shape`）、以及最关键的**步长元组 `stride`**。

所谓第 $k$ 个维度的**步长（Stride $s_k$）**，定义为“当逻辑索引在第 $k$ 维上加 $1$（其余维度索引不变）时，在一维物理 Storage 中需要跨过的**元素个数**”。对于一个 $R$ 维张量，任意逻辑坐标 $(i_0, i_1, \dots, i_{R-1})$ 到一维物理存储位置 $\text{physical\_index}$ 的通用映射公式为：

$$
\text{physical\_index}(i_0, i_1, \dots, i_{R-1}) = \text{storage\_offset} + \sum_{k=0}^{R-1} i_k \cdot s_k
$$

式中各符号含义如下：
- $\text{physical\_index}$：目标元素在一维 `Storage` 中的线性元素下标（乘以单元素字节数 `element_size()` 即得字节偏移量）；
- $\text{storage\_offset}$：当前张量第 $(0, \dots, 0)$ 号元素相对于底层 `Storage` 起点的元素偏移量（整数）；
- $i_k$：第 $k$ 维的逻辑下标，满足 $0 \le i_k < \text{size}_k$；
- $s_k$：第 $k$ 维的步长（`x.stride(k)`），单位为元素个数。

PyTorch 与 C / NumPy 一样默认采用**行优先（Row-Major）**布局：最后一维（列）在物理上紧挨着存放，因此新创建的 `(2, 3)` 连续矩阵具有 `stride = (3, 1)`——向右移动 1 列跨 1 个元素，向下移动 1 行跨 3 个元素。理解了“指针 + 步长”，就能一眼看穿**零拷贝视图（View）**与**连续内存拷贝（Contiguous Copy）**的本质差异：

![补充示意图：PyTorch 张量底层 Metadata（指针 + 步长 Stride）与一维连续物理内存（Storage）机制](assets/Lec02-PyTorch基础与训练资源核算/tensor_stride_storage_diagram.svg)

让我们用一段可逐行核验状态的 Python 代码，完整追踪一个 `(2, 3)` 矩阵在切片、转置、`view` 失败与 `.contiguous()` 修复全过程中的指针和步长变化：

```python
import torch

def same_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    """判断两个张量是否共享同一块底层一维物理内存"""
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()

# 初始状态：行优先连续分配的 2x3 矩阵，一维物理存储为 [10., 20., 30., 40., 50., 60.]
x = torch.tensor([[10.0, 20.0, 30.0],
                  [40.0, 50.0, 60.0]])
assert x.shape == (2, 3) and x.stride() == (3, 1) and x.is_contiguous()

# 1. 零拷贝转置：仅在 Metadata 中交换 shape 与 stride，物理数据纹丝不动！
y = x.transpose(0, 1)
assert y.shape == (3, 2)
assert y.stride() == (1, 3)           # 行步长变为 1，列步长变为 3！
assert same_storage(x, y)             # 底层指针完全相同（零额外显存）
assert not y.is_contiguous()          # 按逻辑行遍历 y 的物理下标序列为 0,3,1,4,2,5（跳步非连续）

# 共享存储的副作用：原地修改 x[0, 1]（物理 offset=1），对应的 y[1, 0]（offset = 1*1 + 0*3 = 1）同步改变
x[0, 1] = 999.0
assert y[1, 0].item() == 999.0

# 2. 失败操作追踪：对非连续视图直接调用 .view(6) 必然报错！
# 原因：若强行设为 1 维 shape=(6,)，单一的 stride=(s0,) 只能按等差数列寻址，无法表达 0,3,1,4,2,5 的交替跳步
try:
    y.view(6)
except RuntimeError as e:
    assert "view size is not compatible with input tensor's size and stride" in str(e)

# 3. 修复路径：调用 .contiguous() 分配新物理内存（Ptr 改变），按 y 的逻辑行序搬运数据
z = y.contiguous()
assert z.shape == (3, 2) and z.stride() == (2, 1) and z.is_contiguous()
assert not same_storage(x, z)         # 已分配全新的物理 Storage！
z_flat = z.view(6)                    # 新存储区已连续 [10., 40., 999., 50., 30., 60.]，view 零拷贝成功
```

> [!warning] 常见实现踩坑：`view()`、`reshape()` 与隐式显存翻倍
> - `x.view(...)` 严格承诺**零拷贝**，一旦输入张量因 `transpose` / `permute` / 隔列切片变成非连续（`is_contiguous() == False`）就会立刻抛异常，强迫开发者意识到内存布局不兼容。
> - `x.reshape(...)` 则相当于“能 `view` 时返回零拷贝视图，不能 `view` 时在后台悄悄调用 `.contiguous().view(...)` 复制整块张量”。在大模型多头注意力实现中，对数 GB 大小的激活张量不经意触发 `.contiguous()` 不仅白白多占一倍显存，还会产生昂贵的 HBM 内存读写开销（第五章将量化其耗时）！

### 2.2 IEEE 754 浮点编码原理：从 FP32 单精度到 FP16 的下溢灾难

搞清了一维 `Storage` 的元素排布后，一个张量占用的物理字节数就只取决于一条极其纯粹的乘法公式：

$$
\text{Memory (bytes)} = \text{numel} \times \text{element\_size}
$$

式中 $\text{numel}$ 为张量包含的元素总数（各维度长度之积 `x.numel()`），$\text{element\_size}$ 为单个元素的数据类型字节宽度（`x.element_size()`）。

在科学计算传统中，默认的浮点数标准是 IEEE 754 **单精度浮点数（Single Precision，`float32` / `fp32`）**，每个数占 **32 比特（4 字节）**；遇到高精度流体力学或天体数值模拟还会升级到 64 位双精度（`float64`，8 字节）。然而 Percy 指出，**深度学习与传统数值模拟恰好相反**——随机梯度下降与神经网络本身充满随机噪声，根本不需要小数点后七八位有效数字，反而对显存容量和搬运带宽极度饥渴！

![IEEE 754单精度浮点数float32的32位比特结构拆解](assets/Lec02-PyTorch基础与训练资源核算/fp32_ieee754_bit_layout.png)

来源时间：[00:06:02–00:07:55](https://www.bilibili.com/video/BV1msTD6CE6j?p=2&t=362) — 读图要点：32 个比特从高位（第 31 位）到低位（第 0 位）划分为 1 位蓝色符号位 `sign`、8 位绿色指数位 `exponent`（决定动态范围）和 23 位红色尾数/小数位 `fraction`（决定数值分辨率）。

**补充推导：二进制浮点数的通用数学解码公式**

为什么“指数位决定动态范围（能表示多大与多小的数），尾数位决定分辨率（相邻两个可表示数的精细程度）”？任何遵循 IEEE 754 规范的浮点数（含 FP32、FP16、BF16 及 FP8 E5M2），都用三个位段 $(s, E, M)$ 按二进制科学计数法编码实数。对于**正规数（Normal Numbers，即指数段 $E$ 不全为 0 也不全为 1）**，其精确数值公式为：

$$
v = (-1)^s \times 2^{E - \text{bias}} \times \left(1 + \sum_{i=1}^{m} b_{-i} 2^{-i}\right)
$$

式中各符号定义如下：
- $v$：该二进制编码所表示的十进制实数值；
- $s \in \{0, 1\}$：1 位符号位（$s=0$ 为正，$s=1$ 为负）；
- $E \in \{1, 2, \dots, 2^e - 2\}$：$e$ 位无符号指数整数（$E=0$ 保留给数字 $0$ 与**次正规数 Subnormals** $(-1)^s \times 2^{1-\text{bias}} \times \sum_{i=1}^m b_{-i} 2^{-i}$；$E = 2^e - 1$ 保留给无穷大 `±Inf` 与非数 `NaN`）；
- $\text{bias} = 2^{e-1} - 1$：指数偏置常数（例如 $e=8$ 时 $\text{bias} = 127$，使真实指数 $E - 127$ 均匀覆盖 $[-126, +127]$）；
- $m$：尾数（Fraction / Mantissa）的比特位数，$b_{-i} \in \{0, 1\}$ 为第 $i$ 个小数位；括号前隐含了一个前导 `1.`，因此相邻两个正规数之间的**相对分辨率（机器精度 $\epsilon$）**等于 $2^{-m}$。

先用课堂上的两个 `float32` 例子直观感受显存膨胀的速度：
- 一个小小的 `4 × 8` 默认矩阵 `x = torch.zeros(4, 8)`：`x.numel() == 32`，`x.element_size() == 4`，占用 $32 \times 4 = 128$ 字节。
- **GPT-3（175B）单层前馈网络（FFN）里的一个投影矩阵**：隐藏维度 $d_{\text{model}} = 12288$，FFN 中间维度 $4 d_{\text{model}} = 49152$。仅这**一个矩阵**在 `float32` 下占用的显存就高达：

```python
# 课堂代码第 118 行复算：GPT-3 单个 FFN 权重矩阵的 FP32 显存开销
mat = torch.empty(12288 * 4, 12288, dtype=torch.float32)
mem_bytes = mat.numel() * mat.element_size()
assert mem_bytes == 2304 * 1024 * 1024  # 2,415,919,104 bytes = 2304 MiB ≈ 2.42 GB（课堂注释约记为 2.3 GB）
```

96 层 Transformer 光这一类矩阵就有上百个！为了将显存减半并利用 GPU 16 位 Tensor Core 翻倍的算力，最自然的想法是直接砍掉一半比特，改用 IEEE 754 **半精度浮点数 `float16`（`fp16`）**。

![float16半精度比特布局与1e-8直接下溢归零现场演示](assets/Lec02-PyTorch基础与训练资源核算/fp16_underflow_live_demo.png)

来源时间：[00:08:47–00:09:49](https://www.bilibili.com/video/BV1msTD6CE6j?p=2&t=527) — 读图要点：`float16` 仅有 5 位指数与 10 位尾数；当构造 `x = torch.tensor([1e-8], dtype=torch.float16)` 时，蓝色监控窗显示 `x = 0.000e+0`，触发 `assert x == 0 # Underflow!`。

然而，早期尝试直接用纯 `float16` 训练神经网络的工程师无一例外遭遇了惨烈的梯度消失与 `NaN` 崩溃！用上面的通用解码公式算一下 `float16`（$s=1, e=5, m=10$，偏置 $\text{bias} = 2^{5-1} - 1 = 15$）的上下界，原因便水落石出：
- **上溢（Overflow）边界极低**：最大正规指数为 $E_{\max} = 30 \implies 30 - 15 = +15$，故 `float16` 能表示的最大正数仅为 $(2 - 2^{-10}) \times 2^{15} = \mathbf{65504}$！在前向激活或注意力未缩放点积中，只要任意中间数值一旦超过 `65504`，立刻变成 `Inf`，下一步相减或相除就传染成满屏 `NaN`。
- **下溢（Underflow）盲区巨大**：最小正规正数为 $2^{1-15} = 2^{-14} \approx 6.10 \times 10^{-5}$；即便算上全部 10 位次正规数，能表示的**最小非零正数**也只能到 $2^{-14} \times 2^{-10} = 2^{-24} \approx \mathbf{5.96 \times 10^{-8}}$。在深度网络训练后期，大量参数的梯度量级都在 $10^{-8} \sim 10^{-7}$ 附近——正如课堂现场运行的 `torch.tensor([1e-8], dtype=torch.float16)`，由于 $10^{-8}$ 小于最小步长的一半，硬件直接将其**舍入为纯零 `0.0`**，反向传播信号瞬间断裂！

> [!note] 历史背景：V100 时代的补丁——动态损失缩放（Dynamic Loss Scaling）
> 在不支持 BF16 的早期 GPU（如 NVIDIA V100）上使用 FP16 训练时，必须引入繁琐的 `GradScaler`（Loss Scaling）：在反向传播前人为把标量 `loss` 乘以一个大倍数（如 $S = 2^{16} = 65536$），利用链式法则把全网微小的梯度整体向右平移进 FP16 的可表示区间；等反向传播结束，在优化器更新前再将梯度转回 FP32 并除以 $S$。若中途某一步出现 `Inf/NaN`，就跳过该步更新并把缩放因子 $S$ 减半重试。这套机制不仅增加系统复杂度，在超大模型遇到激活尖峰（Activation Spikes）时依然极易崩溃。

### 2.3 BF16 的“动态范围优先”权衡与混合精度训练（AMP）机制

既然 FP16 的病根在于“5 位指数给得太吝啬，而 10 位尾数在深度学习里又纯属浪费”，2018 年 Google Brain 团队在设计 TPU 时提出了一个极富洞见的改造方案——**Brain Floating Point（`bfloat16` / `bf16`）**：同样保持 **16 比特（2 字节）**总宽度不变，但从尾数中挪出 3 个比特补给指数，形成 **1 位符号 + 8 位指数 + 7 位尾数**！

![bfloat16比特结构与动态范围保留优势](assets/Lec02-PyTorch基础与训练资源核算/bf16_bit_layout_dynamic_range.png)

来源时间：[00:09:50–00:10:50](https://www.bilibili.com/video/BV1msTD6CE6j?p=2&t=590) — 读图要点：`bfloat16` 拥有与 `float32` 完全相同的 8 位指数（比特 14 至 7），仅将尾数截断为 7 位（比特 6 至 0）；下方讲解指出它用与 `float16` 相同的 2 字节显存获得了与 `float32` 相同的动态范围，代价仅是分辨率变粗。

我们可以调用课堂代码展示的 `torch.finfo` 接口，把三种精度的硬指标摆在一张表里精确核对：

| 浮点类型 | 位段划分 $(s+e+m)$ | 单元素字节 | 最大可表示正数 (`max`) | 最小正规正数 (`smallest_normal`) | 最小次正规正数 (`tiny`) | 相对分辨率 (`eps` $= 2^{-m}$) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`float32`** | `1 + 8 + 23` | **4 B** | $3.40 \times 10^{38}$ | $1.18 \times 10^{-38}$ | $1.40 \times 10^{-45}$ | $1.19 \times 10^{-7}$ |
| **`float16`** | `1 + 5 + 10` | **2 B** | **$6.55 \times 10^{4}$**（易上溢） | **$6.10 \times 10^{-5}$** | **$5.96 \times 10^{-8}$**（`1e-8` 归零） | $9.77 \times 10^{-4}$ |
| **`bfloat16`** | `1 + 8 + 7` | **2 B** | **$3.39 \times 10^{38}$**（同 FP32） | **$1.18 \times 10^{-38}$**（同 FP32） | $9.18 \times 10^{-41}$ | **$7.81 \times 10^{-3}$**（约 $0.8\%$） |

当课堂代码执行 `x = torch.tensor([1e-8], dtype=torch.bfloat16)` 时，弹窗显示 `x = 1.001e-8`，顺利通过 `assert x != 0`！而且由于 BF16 的前 16 位布局与 FP32 的高 16 位完全一致，硬件在 FP32 与 BF16 之间转换只需截断或补零低 16 位尾数，无需任何复杂的指数重偏置运算，彻底免除了 Loss Scaling。

那么，**既然 BF16 不会上溢也不会下溢，我们能不能全程只用纯 BF16 完成整个大模型训练（包括优化器更新）？** Percy 在幻灯片中明确警告：**“哪怕全程纯用 `bfloat16` 训练依然是有风险的，会出现训练不稳定！”**

![混合精度训练原则与PyTorch AMP算子自动转型策略](assets/Lec02-PyTorch基础与训练资源核算/mixed_precision_training_amp.png)

来源时间：[00:11:00–00:13:02](https://www.bilibili.com/video/BV1msTD6CE6j?p=2&t=660) — 读图要点：总结了单精度与低精度的工程权衡，引出 Micikevicius 等人（2017）的混合精度训练准则——参数、激活值与梯度使用 `bf16`，优化器状态（及主权重更新）使用 `fp32`；PyTorch AMP 库会在矩阵乘法等安全算子上自动转 `bf16`，而在 `exp` 等敏感算子上保留 `fp32`。

**补充示例：为什么纯 BF16 原地更新参数会导致“大数吃小数（Swamping）”而停滞？**

注意上表最后一列：`bfloat16` 只有 7 位尾数，相对分辨率 $2^{-7} = \frac{1}{128} \approx 0.0078125$。这意味着在数值 $1.0$ 附近，相邻两个可表示的 BF16 浮点数分别是 `1.0000000` 和 `1.0078125`，两者间距为 $7.8125 \times 10^{-3}$！假设某权重当前值为 $w = 1.0$，当前学习率 $\eta = 3 \times 10^{-4}$，梯度 $g = 1.0$，优化器算出的单步更新量为 $\Delta w = -\eta g = -3 \times 10^{-4}$。由于 $|\Delta w| = 0.0003$ 小于间距的一半（$0.00390625$），在纯 BF16 下执行加法时：

```python
w_bf16 = torch.tensor(1.0, dtype=torch.bfloat16)
update_bf16 = torch.tensor(-3e-4, dtype=torch.bfloat16)  # update 本身能精确存为 -3.0136e-4（没有下溢！）
w_new_bf16 = w_bf16 + update_bf16
assert w_new_bf16.item() == 1.0   # 灾难：微小更新被直接舍入抹零，权重永远卡在 1.0 不动！

# 改用 FP32 主权重（Master Weight）累加更新：间距仅为 1.19e-7，更新毫发无损！
w_master_fp32 = torch.tensor(1.0, dtype=torch.float32)
w_new_fp32 = w_master_fp32 + update_bf16.float()
assert abs(w_new_fp32.item() - 0.9997) < 1e-6
```

看清这个算例，就能彻底理解**混合精度训练（Mixed Precision Training）**的分工哲学：
1. **重计算、占容量大头的矩阵乘法与前向激活**：输入权重与激活转成 **BF16** 送入 Tensor Core 做乘法，硬件内部其实是用 **FP32 累加器（Accumulator）** 累加内积再输出 BF16，既省一半激活显存又拿满翻倍吞吐。
2. **数值敏感的非线性归约与参数长周期累积**：`exp`、`log`、`softmax`、LayerNorm / RMSNorm 方差求取，以及 **优化器状态（$m, v$）与主权重累加更新**，一律坚守 **FP32**！在 PyTorch 中，使用 `with torch.amp.autocast("cuda", dtype=torch.bfloat16):` 上下文管理器即可按内置算子安全名单自动完成上述分流。

### 2.4 迈向超低精度前沿：FP8 双格式、NVFP4 分块缩放与课堂问答辨析

如果 16 位还能成功，能不能再砍一半到 **8 位浮点（FP8，1 字节）** 甚至 **4 位浮点（FP4，0.5 字节）**？Percy 用两页幻灯片串联了 2022 年至 2026 年最前沿的超低精度预训练演进：

![FP16、BF16与FP8两种变体E4M3和E5M2的比特宽度对比](assets/Lec02-PyTorch基础与训练资源核算/fp8_e4m3_e5m2_formats.png)

来源时间：[00:13:05–00:13:40](https://www.bilibili.com/video/BV1msTD6CE6j?p=2&t=785) — 读图要点：对比了表示近似数值 `~0.395` 时四种格式的位段长度；H100 原生支持两种 2022 年标准化的 FP8 变体——偏重分辨率的 `E4M3`（4 位指数+3 位尾数，表示范围 `[-448, 448]`）与偏重动态范围的 `E5M2`（5 位指数+2 位尾数，表示范围 `[-57344, 57344]`）。

1. **FP8 双格式协同（`E4M3` + `E5M2`）**：
   只剩 8 个比特时，已经不可能在一套编码里同时兼顾范围与精度，因此工业标准（Micikevicius et al., 2022）将其一分为二：前向传播的权重与激活分布相对集中、对量化误差更敏感，采用 3 位尾数的 **`E4M3`**（最大正数 `448`）；反向传播的梯度跨度极大，采用 5 位指数的 **`E5M2`**（动态范围与 FP16 相当，最大正数 `57344`）。
   - **延伸解释（国产大模型工程标杆 DeepSeek-V3）**：在 NVIDIA Hopper（H100/H800）架构上，**DeepSeek-V3（671B MoE）** 首次在超大规模开源基座预训练中验证了原生 FP8 混合精度训练——通过将激活按 `1 × 128` 通道块（Tile）、权重按 `128 × 128` 子块独立计算在线缩放因子（Per-tile / Per-block Scaling），并在 Tensor Core 累加一定步数后提升至 FP32 寄存器高精度累加，其训练损失相对 BF16 基线的相对误差全程低于 `0.25%`，同时大幅降低了显存与计算成本。

![NVIDIA NVFP4的15个离散值编码与按块独立缩放机制](assets/Lec02-PyTorch基础与训练资源核算/nvfp4_block_scaling.png)

来源时间：[00:13:42–00:14:58](https://www.bilibili.com/video/BV1msTD6CE6j?p=2&t=822) — 读图要点：2025 年 NVIDIA 推出的 `nvfp4` 每个元素仅占 4 比特，总共只能编码 `-6` 到 `6` 之间的 15 个离散实数；核心秘诀是对每个子块配备独立的缩放因子（`Use a separate scale factor per block`），NVIDIA 的 Nemotron 3 Super 已实现在 NVFP4 下原生预训练。

2. **NVFP4（4 位浮点）与分块缩放（Block Scaling）**：
   到了 4 比特（`E2M1`：1 位符号 + 2 位指数 + 1 位尾数），$2^4 = 16$ 种二进制组合（其中 `+0.0` 与 `-0.0` 重合）总共只能表示区区 **15 个离散数值**，Percy 笑着说“少到我直接在一行幻灯片里把它们全列出来了”：
   $$\{-6,\ -4,\ -3,\ -2,\ -1.5,\ -1.0,\ -0.5,\ 0.0,\ 0.5,\ 1.0,\ 1.5,\ 2,\ 3,\ 4,\ 6\}$$
   如果直接把整张权重矩阵硬投影到这 15 个数上，模型训练会彻底失败。破局技巧是 **分块缩放（Block Scaling / Microscaling）**：将张量切分为极小的连续子块（例如每 16 个元素为一个 Block），每个子块额外存储一个高精度的共享缩放因子 $s_{\text{block}}$（如 FP8 `E4M3`），块内第 $i$ 个元素的实际还原值为 $\hat{x}_i = s_{\text{block}} \cdot q_i$（其中 $q_i$ 取自上述 15 个离散值）。此外 Percy 提醒，像 FP8 / NVFP4 这类超低精度并非在 Python 层简单调一句 `x.to(fp4)` 就完事，大量分块统计、动态重缩放与底层算子调度都封装在 NVIDIA Transformer Engine 等底层硬件库中自动完成。

课堂在此处展开了两段极具启发性的师生问答，精准点破了分块缩放的几何局限与“低比特预训练 vs 推理后量化”的本质鸿沟：

> [!quote] 课堂问答：分块缩放的真实自由度与 1-bit 训练边界（[00:15:20–00:16:52](https://www.bilibili.com/video/BV1msTD6CE6j?p=2&t=920)）
> **学生追问 1**：在按块缩放（Block Scaling）时，每个块的最大值和比例因子到底给了我们什么样的动态范围？
> **Percy Liang**：假设张量里有一个子块（Block），块内每个元素拥有 4 比特的调整自由度，同时整块元素可以乘以一个更高比特的缩放因子整体放大或缩小。如果你**单独看某一个元素**，因为整块可以被缩放到很小或很大，它能触达的全局动态范围确实远远超过了 4 比特；**但限制在于，你无法让同一个块内的某个值远离它的邻居（you can't have this value be way over here far from its neighbors）**——块内最大值与最小非零值之间的相对跨度依然被死死锁在 4 比特（如 $6 / 0.5 = 12$ 倍）以内！
>
> **学生追问 2**：沿着 8 位、4 位继续往下推，能不能直接用 1 比特（1-bit）训练大模型？
> **Percy Liang**：这里必须严格区分**训练（Training）**和**推理（Inference）**！绝大多数 1 比特或 2 比特工作属于**训练后量化（Post-Training Quantization）**——即先在 BF16 下把模型完整训练好，再压缩到 1–2 比特部署推理。这比**直接从零训练一个 1-bit 语言模型**要容易太多了；我不认为目前有任何人在纯 1-bit 下从头训出过真正可信的大模型。

### 2.5 跨设备显存拓扑：CPU RAM、PCIe 总线瓶颈与 GPU HBM 直建优化

在 PyTorch 中调用 `x = torch.zeros(32, 32)` 时，张量默认创建在 **CPU 主存（RAM）** 上（`x.device == torch.device("cpu")`）。要利用 GPU 成百上千个**流式多处理器（Streaming Multiprocessors, SMs）**的大规模并行算力，必须将张量放置在 GPU 板载的**高带宽显存（DRAM / HBM）**中。

![CPU主存经PCIe总线与GPU流式多处理器及板载DRAM显存的硬件连接架构](assets/Lec02-PyTorch基础与训练资源核算/cpu_gpu_pcie_architecture.png)

来源时间：[00:17:00–00:17:58](https://www.bilibili.com/video/BV1msTD6CE6j?p=2&t=1020) — 读图要点：左侧为主机 CPU 与系统内存 RAM，右侧为包含大量并行 SM 计算单元与板载 DRAM（HBM）的 GPU，两者之间横亘着带宽受限的 `PCI BUS`（PCIe 总线）。

从上图可以直观看出一条重要的系统工程准则：**CPU RAM 与 GPU DRAM 物理隔离，跨设备搬运必须挤过狭窄的 PCIe 总线**（例如 PCIe Gen5 x16 双向理论带宽仅约 `64 GB/s`，比 H100 内部 HBM3 的 `3350 GB/s` 慢了 **50 倍以上**！）。因此在初始化模型权重、零张量或随机噪声时，应直接指定 `device="cuda:0"` 在显存中原地生成，避免“先在 CPU 分配内存 → 挤过 PCIe 拷贝到 GPU → 丢弃 CPU 副本”的双倍开销：

```python
if torch.cuda.is_available():
    # 记录分配前的 GPU 0 已用显存字节数
    mem_before = torch.cuda.memory_allocated(0)

    # 方式 A：将已有 CPU 张量经 PCIe 拷贝至 GPU（返回新设备上的新张量，必须重新赋值！）
    x_cpu = torch.zeros(32, 32, dtype=torch.float32)
    y_gpu = x_cpu.to("cuda:0")

    # 方式 B（推荐）：直接在 GPU HBM 上原地创建张量，省去 CPU 分配与 PCIe 传输
    z_gpu = torch.zeros(32, 32, dtype=torch.float32, device="cuda:0")

    # 精确字节核验：新增 2 个 32x32 的 FP32 矩阵 = 2 * 1024 * 4 = 8192 字节
    mem_used = torch.cuda.memory_allocated(0) - mem_before
    assert mem_used == 2 * (32 * 32 * 4)
```

### 自测

请结合本章张量底层机制与浮点编码公式回答以下两个变式问题：
1. **步长（Stride）与连续性诊断**：在 PyTorch 中创建一个三维连续张量 `x = torch.arange(24, dtype=torch.bfloat16).view(2, 3, 4)`。
   - 请写出 `x` 占用的总字节数及其初始步长 `x.stride()`；
   - 执行 `y = x.permute(0, 2, 1)`（交换后两维）后，`y.shape` 与 `y.stride()` 分别变为多少？逻辑坐标 `y[1, 3, 2]` 对应一维物理 Storage 中的第几个元素（`offset`）、数值是多少？此时调用 `y[:, :2, :]` 是否分配了新的 GPU 显存？
2. **NVFP4 分块缩放离群值失效分析**：某线性层激活向量中的某一个 16 元素子块（Block）包含 15 个正常激活值（均为 `0.25`）和 1 个激活尖峰离群值（Outlier，值为 `60.0`）。若采用 NVFP4（可表示正数集合为 $\{0.5, 1.0, 1.5, 2, 3, 4, 6\}$ 及 `0.0`）配合该块唯一的高精度缩放因子 $s_{\text{block}}$，使得块内最大值 `60.0` 恰好映射为 NVFP4 最大正值 `6`（不发生裁剪溢出），请计算那 15 个正常激活值 `0.25` 会被量化成什么数值？这一现象揭示了超低比特训练中的什么核心隐患？

### 参考解答

1. **步长与寻址逐项计算**：
   - 元素总数 $2 \times 3 \times 4 = 24$，`bfloat16` 每元素 `2` 字节，总显存占用为 $24 \times 2 = \mathbf{48\text{ bytes}}$。按行优先规则，第 2 维步长 $s_2 = 1$，第 1 维步长 $s_1 = 4$，第 0 维步长 $s_0 = 3 \times 4 = 12$，即初始 `x.stride() == (12, 4, 1)`。
   - 执行 `y = x.permute(0, 2, 1)` 后，仅元数据第 1、2 维交换，故 `y.shape == (2, 4, 3)`，**`y.stride() == (12, 1, 4)`**。
   - 代入通用物理寻址公式计算 `y[1, 3, 2]` 的一维下标：

$$
\text{index} = 0 + 1 \times 12 + 3 \times 1 + 2 \times 4 = 12 + 3 + 8 = \mathbf{23}
$$

     由于初始一维 Storage 存放的是 `0..23`，第 23 号元素的值即为 **`23.0`**（核对：`y[1, 3, 2]` 等价于原张量的 `x[1, 2, 3]`，下标 $1\times 12 + 2\times 4 + 3\times 1 = 23$，完全吻合）。
   - 继续执行切片 `y[:, :2, :]` 依然只是修改元数据中的 `size = (2, 2, 3)`（`stride` 仍为 `(12, 1, 4)`），与 `x` 共享同一块物理 Storage，**分配的新显存为 `0` 字节**。
   - **常见错解诊断**：容易误把转置后的 `y.stride()` 按新形状 `(2, 4, 3)` 重新套用行优先公式算成 `(12, 3, 1)`——切记只有调用 `y.contiguous()` 物理重排后步长才会变成 `(12, 3, 1)`，零拷贝转置只是原封不动地交换原 `stride` 元组的对应位置！

2. **NVFP4 块内离群值遮蔽效应（Outlier Masking）计算**：
   - 为不裁剪块内最大值 `60.0`，整块共享缩放因子必须设为 $s_{\text{block}} = \frac{60.0}{6} = 10.0$。
   - 此时该块可表示的最小非零正实数为 $s_{\text{block}} \times q_{\min,+} = 10.0 \times 0.5 = \mathbf{5.0}$，零与最小正数之间的分界中点为 $2.5$。
   - 块内其余 15 个值为 `0.25` 的正常激活除以 $s_{\text{block}}$ 后变为 $0.25 / 10.0 = 0.025$，离 `0.0` 远比离 `0.5` 近，因此**全部 15 个正常激活值都会被直接下溢抹成 `0.0`**！
   - **机制诊断**：这正是 Percy 在课堂问答中所指出的“同一个块内的值无法在动态范围上彼此远离”。当大模型出现通道级激活离群值（Activation Outliers）时，单个大数值会撑大整个 Block 的缩放因子 $s_{\text{block}}$，把同块内所有中小数值挤压归零——这也是 NVFP4 必须把块尺寸缩得极小（如 16 元素微块）甚至配合 Hadamard 随机旋转抹平离群值才能稳定预训练的根本原因。

### 本章小结

- **物理存储法则**：PyTorch 张量 = `Metadata (shape, stride, offset, ptr)` + 一维 `Storage`。切片、`view`、`transpose`/`permute` 均为零拷贝元数据操作；非连续视图无法直接 `view` 合轴，调用 `.contiguous()` 会触发全量显存分配与字节搬运。
- **精度选择法则**：指数位 $e$ 决定动态范围（防上溢 `NaN` 与下溢归零），尾数位 $m$ 决定相对精度 $2^{-m}$（防“大数吃小数”）。**BF16（`1+8+7`）前/反向矩阵乘 + FP32 主权重与优化器状态**是现代大模型训练的黄金基准；FP8（`E4M3`/`E5M2`）与 NVFP4（`E2M1`）则必须依赖细粒度分块缩放（Block Scaling）克服动态范围与离群值瓶颈。

---

## 三、维度自文档化张量编程：从位置索引陷阱到 Einops 与 Jaxtyping

掌握了单个张量的内存与精度属性后，下一步就是对张量施加运算（矩阵乘法、归约求和、多头维度拆分与合并）。在正式进入第四章 FLOPs 计算账本之前，Percy 特意开辟专题介绍他强烈推崇的张量编程范式——**命名维度操作库 `einops`**（自动字幕常误听为 `IOPS`）。为什么要专门花十分钟改造张量写法？因为在多维张量代码中，**基于位置整数下标的变形操作是深度学习实现里隐蔽 Bug 的头号温床**。

### 3.1 传统位置索引与隐式广播的工程痛点：引入 Jaxtyping 维度契约

试看一段用原生 PyTorch 编写注意力分数（Query 乘 Key 转置）的传统代码：

```python
x = torch.ones(2, 3, 4)
y = torch.ones(2, 3, 4)
z = x @ y.transpose(-2, -1)
```

当你三天后回看 `y.transpose(-2, -1)`，或者别人把输入从 3 维 `(batch, seq, hidden)` 改成 4 维 `(batch, seq, heads, head_dim)` 时，一连串令人头疼的问题立刻浮现：这里的 `-2` 和 `-1` 到底代表序列维、头数维还是特征维？为什么前一次不小心写成 `(batch, heads, seq, head_dim)` 时代码居然没报错（当 `heads == seq` 时形状恰好碰巧兼容），训了一整天损失却死活不降？

为了消灭这种靠注释猜维度的脆弱写法，CS336 推荐组合使用两件利器：**用 `jaxtyping` 在函数签名和变量声明处显式标注维度契约，用 `einops` 在运算处按维度名字直接操纵张量**。

**补充示例（参考 Datawhale `diy-llm`）：用 `jaxtyping` 声明自文档化张量类型**

下面这段代码展示了如何用 `jaxtyping.Float` 把每个轴的语义名字直接写进 Python 类型注解，以及配合运行时装饰器捕获形状违约：

```python
import torch
from jaxtyping import Float

# 1. 自文档化类型注解：一眼看清数据类型（Float）与四个轴的精确语义契约
q: Float[torch.Tensor, "batch seq_q heads head_dim"] = torch.randn(4, 16, 8, 64)
k: Float[torch.Tensor, "batch seq_k heads head_dim"] = torch.randn(4, 32, 8, 64)

# 注意：纯 Python 类型注解默认不在运行时做强制拦截；
# 若需在单元测试或调试期自动校验同名维度（如 batch=4, heads=8, head_dim=64）必须严格相等，
# 可在函数上挂载 @jaxtyped(typechecker=beartype) 装饰器实现零漏网的运行时维度断言。
```

### 3.2 广义矩阵乘法与自动张量缩并：`einops.einsum` 与省略号广播

`einops` 的设计灵感源自 1916 年爱因斯坦提出广义相对论时发明的**爱因斯坦求和约定（Einstein Summation Convention）**。课堂上 Percy 给出了最直白的定义：**“`einsum` 就是自带极佳维度账本管理的广义矩阵乘法（generalized matrix multiplication with good bookkeeping）”**。

其核心规则只有一句话：**在箭头 `->` 左侧为每个输入张量的各个维度赋予语义名称，在箭头 `->` 右侧写出输出张量保留的维度排列；任何出现在左侧、但未出现在右侧输出中的维度，都会在对应元素相乘后被自动求和消去（Summed over）！**

先看最基础的二维矩阵乘法：设矩阵 $X \in \mathbb{R}^{S_1 \times H}$（形状 `(3, 4)`，行名为 `seq1`，列名为 `hidden`），矩阵 $Y \in \mathbb{R}^{H \times S_2}$（形状 `(4, 3)`，行名为 `hidden`，列名为 `seq2`）。写下：
```python
from einops import einsum

x = torch.ones(3, 4)  # seq1=3, hidden=4
y = torch.ones(4, 3)  # hidden=4, seq2=3
z = einsum(x, y, "seq1 hidden, hidden seq2 -> seq1 seq2")
# 追踪：枚举 seq1∈[0..2], seq2∈[0..2]，沿未出现在右侧的 hidden∈[0..3] 相乘累加：1*1 * 4 = 4.0
assert z.shape == (3, 3) and torch.all(z == 4.0)
```

这在二维时看似只比 `x @ y` 多写了名字，可一旦进入高维批处理矩阵乘，它的威力立刻显现！

![einops.einsum消除手动转置与省略号任意批次广播](assets/Lec02-PyTorch基础与训练资源核算/einops_einsum_batched_broadcasting.png)

来源时间：[00:20:48–00:22:46](https://www.bilibili.com/video/BV1msTD6CE6j?p=2&t=1248) — 读图要点：对比了 `x`、`y` 同为 `(2, 3, 4)`（即 `batch seq1 hidden` 与 `batch seq2 hidden`）时的旧写法 `x @ y.transpose(-2, -1)` 与 `einsum` 新写法；最下方展示了用省略号 `...` 通配任意数量的前导批次维度。

仔细观察上图第 234–245 行的精妙之处：
1. **彻底免除脑内转置心算**：现在 $X \in \mathbb{R}^{B \times S_1 \times H}$ 和 $Y \in \mathbb{R}^{B \times S_2 \times H}$ 的 `hidden` 维都在最后一维。用原生 `@` 必须先想清楚把 $Y$ 的最后两维翻转 `y.transpose(-2, -1)` 才能凑成 `(B, S1, H) @ (B, H, S2)`；而在 `einsum` 中，**你根本不需要做任何转置**——直接照实描述 `Y` 当前长什么样（`"batch seq1 hidden, batch seq2 hidden -> batch seq1 seq2"`），`einsum` 看到两边都有 `hidden` 且输出里没有 `hidden`，自动按数学公式完成缩并：

$$
Z_{b,\, s_1,\, s_2} = \sum_{h=0}^{H-1} X_{b,\, s_1,\, h} \cdot Y_{b,\, s_2,\, h}
$$

   式中 $b \in [0, B)$ 为批次下标，$s_1 \in [0, S_1)$ 与 $s_2 \in [0, S_2)$ 分别为两组序列位置下标，$h \in [0, H)$ 为被求和消去的隐藏特征维度下标。Percy 感叹：“我总是在手写转置时把轴顺序搞混，现在通过给维度起名，我再也不用想转置这件事了！”
2. **省略号 `...` 支持任意秩的模块化代码**：将前导的 `batch` 替换为 `...`（即 `"... seq1 hidden, ... seq2 hidden -> ... seq1 seq2"`）后，同一行代码既能处理无批次的 2 维输入 `(S1, H)`，也能处理带批次的 3 维输入 `(B, S1, H)`，还能无缝处理多头注意力的 4 维输入 `(B, Heads, S1, H)` 乃至 10 维输入！

> [!note] 补充示例：`einsum` + 下三角矩阵 `tril` / `triu` 构造因果注意力掩码
> 结合 Datawhale `diy-llm` 补充的基础张量原语，算出注意力相似度矩阵 `scores`（形状 `(..., seq_q, seq_k)`）后，自回归语言模型要求第 $i$ 个位置（行 $i$）只能看到第 $j \le i$ 个历史位置（列 $j$）。利用 PyTorch 的下三角函数 `torch.tril`（保留主对角线及左下角）或严格上三角函数 `torch.triu(..., diagonal=1)`（保留主对角线右上角严格未来位置），两行代码即可完成掩码屏蔽：
> ```python
> S = 4
> future_mask = torch.ones(S, S, dtype=torch.bool).triu(diagonal=1)  # 右上角 j > i 处为 True
> scores = scores.masked_fill(future_mask, float("-inf"))            # 未来位置填 -inf，过 Softmax 后概率严格为 0
> ```

### 3.3 语义化归约与多头张量重排：`einops.reduce` 与 `einops.rearrange`

除双张量缩并 `einsum` 外，`einops` 还提供了另外两个高频单张量原语：

1. **单张量聚合归约 `einops.reduce`**：
   替代容易数错轴号的 `x.sum(dim=-1)` 或 `x.mean(dim=(1, 2))`，显式指明哪一个命名维度在输出中消失，以及采用何种聚合算子（`"sum"`、`"mean"`、`"max"`、`"min"`）：
   ```python
   from einops import reduce

   x = torch.ones(2, 3, 4)  # batch=2, seq=3, hidden=4
   # 沿 hidden 维求和（消失），保留所有前导维度 ... -> 输出形状 (2, 3)，每个元素均为 4.0
   y_sum = reduce(x, "... hidden -> ...", "sum")
   assert y_sum.shape == (2, 3) and torch.all(y_sum == 4.0)
   ```

2. **多维结构拆分、重排与合并 `einops.rearrange`**：
   在多头自注意力（Multi-Head Attention）中，线性投影输出的往往是一个把“所有头的特征拼扁在一起”的张量，例如总隐藏维 `total_hidden = 8` 实际上是 `heads = 2` 个头、每个头 `hidden1 = 4` 维特征的展平表示（$8 = 2 \times 4$）。我们需要先把它拆开、对每个头的 `4` 维特征独立乘以一个 `4 × 4` 变换矩阵 `w`，最后再把所有头重新拼回 `8` 维扁平向量。

![einops.rearrange拆分多头隐藏维并配合einsum变换后再合并的完整三步曲](assets/Lec02-PyTorch基础与训练资源核算/einops_rearrange_multihead_split.png)

来源时间：[00:24:00–00:26:47](https://www.bilibili.com/video/BV1msTD6CE6j?p=2&t=1440) — 读图要点：第 268 行用圆括号 `(heads hidden1)` 声明输入尾维是两个子维度的乘积并指定 `heads=2` 将其拆开；第 271 行用 `einsum` 仅对尾维 `hidden1` 施加矩阵变换；第 274 行再用 `(heads hidden2)` 将双维合并回单一尾维。

让我们用一个包含**非全 1 区分值**的具体小算例，手推追踪 `rearrange` 拆分与合并时的精确顺序，回应课堂学生的关键提问：

```python
import torch
from einops import rearrange, einsum

# 构造形状为 (seq=3, total_hidden=8) 的输入矩阵，第 0 行为 [0., 1., 2., 3., 4., 5., 6., 7.]
x = torch.arange(24, dtype=torch.float32).view(3, 8)
w = 2.0 * torch.eye(4)  # 4x4 对角缩放矩阵（将每个头的 4 维向量乘以 2）

# 第一步：拆分扁平维度 (heads hidden1) -> heads hidden1
# 因为 8 既可拆成 2*4 也可拆成 4*2，必须显式传入 heads=2 消除歧义，自动推导出 hidden1 = 8 // 2 = 4
x_split = rearrange(x, "... (heads hidden1) -> ... heads hidden1", heads=2)
assert x_split.shape == (3, 2, 4)
# 关键状态核验：圆括号内左边的 heads 是外层慢变轴，右边的 hidden1 是内层连续快变轴（行优先）！
# 因此第 0 行 [0..7] 被顺序切为 head 0 = [0, 1, 2, 3] 与 head 1 = [4, 5, 6, 7]
assert torch.equal(x_split[0, 0], torch.tensor([0.0, 1.0, 2.0, 3.0]))
assert torch.equal(x_split[0, 1], torch.tensor([4.0, 5.0, 6.0, 7.0]))

# 第二步：对每个头的 hidden1 维施加线性变换 w (4, 4) -> hidden2 (4)
# 省略号 ... 自动同时囊括了 (seq=3, heads=2) 两个前导维度！
x_proj = einsum(x_split, w, "... hidden1, hidden1 hidden2 -> ... hidden2")
assert x_proj.shape == (3, 2, 4)

# 第三步：将 heads 与 hidden2 重新按行优先合并回扁平维度 (heads hidden2)
x_merged = rearrange(x_proj, "... heads hidden2 -> ... (heads hidden2)")
assert x_merged.shape == (3, 8)
assert torch.equal(x_merged[0], torch.tensor([0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]))
```

> [!warning] 课堂问答澄清：括号内的轴顺序重要吗？`einops` 会拖慢 GPU 速度吗？
> 1. **括号内顺序决定切分语义（绝不可写反！）**：课堂上有学生提问“把一维拆成二维或把二维拍平回一维时，到底按什么顺序排布？”Percy 明确指出：**完全由圆括号内指定的名字先后顺序按行优先（Row-Major / C-order）决定**！在 `(heads hidden1)` 中，`hidden1` 在右侧（最内层连续维度），所以相邻的 4 个元素归属于同一个头（`[0,1,2,3]` 是头 0，`[4,5,6,7]` 是头 1）；如果误写成 `rearrange(x, "... (hidden1 heads) -> ... heads hidden1", heads=2)`，就会变成每隔 1 个元素交替抽样（头 0 拿到 `[0,2,4,6]`，头 1 拿到 `[1,3,5,7]`），特征通道被彻底搅乱！
> 2. **性能开销**：针对另一位学生“有没有加速技巧”的提问，Percy 解释道：`einops` 本质上是编译/分发到原生 `view`、`permute`、`torch.einsum` / `matmul` 的**零拷贝或等价内核语法糖**（且内部会缓存解析好的表达式字符串），在大张量 GPU 运算中与手写原生 PyTorch 算子的核函数执行速度几乎完全一致。

| `einops` 核心原语 | 等价的传统原生 PyTorch 写法 | 底层内存/计算行为 | 核心工程价值 |
| :--- | :--- | :--- | :--- |
| **`einsum(a, b, "...")`** | `permute` + `unsqueeze` + `@` / `torch.einsum` | 触发广义矩阵乘法计算（分配结果张量） | 未出现在输出中的维度自动求和，免除脑内转置，`...` 通配任意批次维 |
| **`reduce(x, "...", op)`** | `x.sum(dim=...)` / `x.mean(dim=...)` | 沿消去维度执行归约核函数 | 显式声明被聚合消去的维度语义名，杜绝 `dim=-1` / `dim=2` 索引错位 |
| **`rearrange(x, "...")`** | `view` + `transpose`/`permute`（必要时 `contiguous`） | 仅轴拆分/合并时为零拷贝视图；跨轴交错合轴时按需触发拷贝 | 一行同时完成多头拆分与轴换位（如 `b s (h d) -> b h s d`），维度契约自校验 |

### 自测

在真实的分组查询注意力（Grouped-Query Attention, GQA，如 LLaMA-3 70B 与 Qwen2.5 所采用）实现中，假设给定：
- 查询投影输出 `q_flat`，形状为 `(B, S, H_q * D)`，其中批次 `B = 2`、序列长 `S = 5`、查询头数 `H_q = 8`、单头维度 `D = 64`（故尾维为 `512`）；
- 键投影输出 `k_flat`，形状为 `(B, S, H_kv * D)`，其中键值组数（KV 头数）`H_kv = 2`、单头维度 `D = 64`（故尾维为 `128`），每 `G = H_q // H_kv = 4` 个查询头共享同一组 KV 头。

请**不使用任何 `.view()`、`.transpose()` 或整数轴号**，仅用 `einops.rearrange` 与 `einops.einsum` 写出两步代码：
1. 将 `q_flat` 拆分为 `(B, S, H_kv, G, D)`，将 `k_flat` 拆分为 `(B, S, H_kv, D)`；
2. 用一条 `einsum` 直接计算出未缩放的注意力分数张量 `scores`，要求输出形状为 `(B, H_kv, G, S_q, S_k)`（即 `(2, 2, 4, 5, 5)`），并说明在这条 `einsum` 中哪一个维度被求和消去了、总共有多少个标量内积被计算？

### 参考解答

1. **两步零魔数 `einops` 实现代码**：

```python
from einops import rearrange, einsum

# 1. 按行优先层次将扁平尾维直接拆解为 KV 组维、组内查询头维与单头特征维
# 注意顺序：8 个查询头按顺序每 4 个(g)归属 1 个 KV 组(h_kv)，每头内部 64 维(d)最连续，故括号内为 (h_kv g d)
q = rearrange(q_flat, "b s_q (h_kv g d) -> b s_q h_kv g d", h_kv=2, g=4)
k = rearrange(k_flat, "b s_k (h_kv d) -> b s_k h_kv d", h_kv=2)

# 2. 一步完成共享 KV 组的注意力分数缩并，同时将头维度移至序列维度之前（无需任何手动 transpose！）
scores = einsum(q, k, "b s_q h_kv g d, b s_k h_kv d -> b h_kv g s_q s_k")
assert scores.shape == (2, 2, 4, 5, 5)
```

2. **缩并机制与计算量分析**：
   - 在 `einsum` 模式串中，左侧出现了 6 个不同维度名 `b, s_q, s_k, h_kv, g, d`，而箭头右侧输出 `b h_kv g s_q s_k` 保留了前 5 个维度，唯独 **`d`（单头特征维度，长度 64）未出现在右侧**，因此沿 `d` 维执行逐元素相乘并求和消去。
   - 输出张量 `scores` 的元素个数为 $2 \times 2 \times 4 \times 5 \times 5 = \mathbf{400}$，每一个输出元素都对应一次长度为 $D = 64$ 的向量点积，共计执行了 **400 次** 64 维向量内积。
   - **常见错解诊断**：
     - 错解一：在 `q` 与 `k` 的模式串里把两个序列维度都命名成同一个词 `s`（写成 `"b s h_kv g d, b s h_kv d -> ..."`）——这会把 `s` 当成**逐位置对齐的同一维度**（仅算对角线 $i = j$），无法生成 $S_q \times S_k$ 的两两交互注意力矩阵！切记不同语义或需做笛卡尔积的两个同长度轴必须起不同的名字（`s_q` 与 `s_k`）。
     - 错解二：把 `q_flat` 括号顺序写成 `(g h_kv d)`——如果原本线性层权重是按“前 4 个查询头归属 KV 组 0、后 4 个查询头归属 KV 组 1”顺序排列的，写成 `(g h_kv d)` 就会错配成“偶数头归组 0、奇数头归组 1”。

### 本章小结

- **核心范式**：用 `jaxtyping` 声明张量维度契约，用 `einops`（`einsum`、`reduce`、`rearrange`）以显式维度名称替代脆弱的整数轴下标，将“矩阵乘法 + 轴转置 + 广播”浓缩为与数学下标一一对应的自文档化表达式。
- **适用边界**：`einops` 擅长表达一切线性缩并、单轴归约与规则的网格维度拆分/合并；注意不同张量间需要形成全连接交互（外积/注意力对）的同长度维度必须赋予不同的名称（如 `seq1` 与 `seq2`），且 `rearrange` 圆括号 `(a b)` 严格遵循“左慢右快”的行优先拆合顺序。

---

## 四、计算账本（FLOPs）、硬件峰值陷阱与模型算力利用率（MFU）

前两章解决的是“张量占多少字节显存”，第三章解决的是“如何零歧义地书写张量运算”。从本章开始，我们转入资源核算的另一半核心命脉——**计算账本（Compute Accounting）**：给定一组张量运算，它究竟需要消耗多少次基本算术操作？放到一块真实 GPU 上又需要跑多少秒？

### 4.1 厘清 FLOPs 与 FLOP/s：大模型算力量级与 H100 规格表“稀疏度陷阱”

衡量深度学习计算成本的原子货币是 **浮点运算（Floating-Point Operation, FLOP）**，即一次基础的浮点数加法（`x + y`）或浮点数乘法（`x * y`）。在阅读论文与硬件手册时，首先必须严格区分两个读音完全相同、含义却截然不同的缩略词：

- **`FLOPs`（小写复数 `s`）**：**浮点运算总次数**，对应物理学中的“功 / 总路程”，是与具体硬件无关的模型逻辑工作量。
- **`FLOP/s`（常混写为全大写 `FLOPS`）**：**每秒执行的浮点运算次数**，对应物理学中的“功率 / 速度”，用于衡量 GPU 硬件的算力快慢（常见词头：$1\text{ TFLOP/s} = 10^{12}\text{ FLOP/s}$，$1\text{ PFLOP/s} = 10^{15}\text{ FLOP/s}$）。为彻底杜绝歧义，Percy 在全讲代码中一律显式写作带斜杠的 `FLOP/s`。

![FLOPs与FLOP/s概念辨析、GPT-3与GPT-4算力量级及H100稀疏度减半细则](assets/Lec02-PyTorch基础与训练资源核算/flops_vs_flop_per_sec_h100_specs.png)

来源时间：[00:28:02–00:30:42](https://www.bilibili.com/video/BV1msTD6CE6j?p=2&t=1682) — 读图要点：列出了训练 GPT-3（$3.14 \times 10^{23}$ FLOPs）与推测训练 GPT-4（$2 \times 10^{25}$ FLOPs）的算力量级；第 290–291 行指出 H100 标称的 `1979 teraFLOP/s` 含稀疏加速，无稀疏时减半（`1979e12 / 2`）；右上角弹窗算出 8 张 H100 满跑 7 天的理论总算力为 `4.788e+21` FLOPs。

将历史上标志性大模型的总训练计算量与主流数据中心 GPU 的单卡峰值摆在一起，可以迅速建立数量级锚点：

| 参照对象 | 指标类型 | 数值量级 | 工程背景与细则说明 |
| :--- | :--- | :--- | :--- |
| **Marin 扩展定律实验** | 总工作量 `FLOPs` | **$1.0 \times 10^{23}$ FLOPs** | 本讲开场展示的斯坦福开源预训练实验预算 |
| **GPT-3（175B, 300B Tokens）** | 总工作量 `FLOPs` | **$3.14 \times 10^{23}$ FLOPs** | $6 \times 175\times 10^9 \times 300\times 10^9 = 3.15 \times 10^{23}$，与官方吻合 |
| **DeepSeek-V3（671B MoE, 14.8T）** | 总工作量 `FLOPs` | **$\approx 3.3 \times 10^{24}$ FLOPs** | 每 Token 仅激活 `37B` 参数，总算力仅为同总参数稠密模型的一小部分 |
| **GPT-4（2023 业界推测）** | 总工作量 `FLOPs` | **$\approx 2 \times 10^{25}$ FLOPs** | 较 GPT-3 提升近两个数量级 |
| **NVIDIA A100（80GB SXM）** | 稠密吞吐 `FLOP/s` | **$312\text{ TFLOP/s}$** | BF16 / FP16 Tensor Core 稠密峰值（$3.12 \times 10^{14}\text{ FLOP/s}$） |
| **NVIDIA H100（80GB SXM5）** | 稠密吞吐 `FLOP/s` | **$989.5\text{ TFLOP/s}$** | 白皮书标称 `1979 TFLOP/s` 带星号，**稠密矩阵乘减半**（FP8 稠密为 `1979 TFLOP/s`） |

> [!warning] 硬件白皮书“星号细则陷阱”：什么是 2:4 半结构化稀疏？
> 许多工程师第一次拿 H100 跑大矩阵乘法基准测试时都会大吃一惊：“厂商宣传页明明写着 BF16 算力高达 `1979 TFLOP/s`，为什么我怎么调优连 `900 TFLOP/s` 都过不去？”
> 翻开 NVIDIA H100 官方规格书底部的细小脚注就会发现：**`1979 TFLOP/s` 是开启 2:4 半结构化稀疏（Semi-structured Sparsity）时的理论峰值**——硬件要求权重矩阵每连续 4 个元素中必须至少有 **2 个精确为零**，Sparse Tensor Core 才能跳过零乘法把吞吐翻倍。而当今主流基座大模型（LLaMA、Qwen、DeepSeek 等）预训练均采用**常规稠密权重矩阵（无零值约束）**，因此核算稠密训练峰值时**必须将白皮书稀疏标称值除以 2**（即 `1979 / 2 = 989.5 TFLOP/s`）！

课堂上 Percy 顺手做了一个单机节点算力体感测算（注意上图第 293 行标题虽误写为 `8 H100s for 2 weeks:`，但第 294 行代码实际乘的是 `7` 天，Percy 现场也笑着说 `actually this looks like one week`）：如果你拥有一台 8 卡 H100 服务器并让它不眠不休满载跑整整 **1 周（7 天）**，哪怕按 100% 理想峰值计算，能产出的总浮点运算上限也只有：
$$8 \times (60 \times 60 \times 24 \times 7) \times 989.5 \times 10^{12} \approx \mathbf{4.788 \times 10^{21}\text{ FLOPs}}$$
对比上表可知，单台 8 卡 H100 跑一周的极限算力还不到 GPT-3 训练总算力的 **$1.5\%$**！

### 4.2 矩阵乘法 $2mnp$ FLOPs 严格推导与非矩阵算子的渐近可忽略性

既然我们要统计整个神经网络的 FLOPs，是否需要把代码里的每一个加法、激活函数、指数和矩阵乘统统数一遍？让我们从深度学习最核心的**线性变换层（Linear Layer）**出发做一次精确盘点。

设输入数据矩阵为 $X \in \mathbb{R}^{B \times D}$（包含 $B$ 个样本点或 Token，每个点是 $D$ 维特征向量），线性映射权重矩阵为 $W \in \mathbb{R}^{D \times K}$（将 $D$ 维输入投影为 $K$ 维输出），前向传播执行矩阵乘法 $Y = X W \in \mathbb{R}^{B \times K}$。

![线性映射矩阵乘法2BDK计算量推导与逐元素算子复杂度对比](assets/Lec02-PyTorch基础与训练资源核算/linear_matmul_flops_2bdk.png)

来源时间：[00:31:01–00:34:44](https://www.bilibili.com/video/BV1msTD6CE6j?p=2&t=1861) — 读图要点：每个输出三元组 $(i, j, k)$ 包含一次乘法与一次累加，总计算量为 `2 * B * D * K`；逐元素算子与矩阵加法仅需 $O(mn)$ FLOPs，在大矩阵下远小于矩阵乘；将 $B$ 视为 Token 数、$DK$ 视为参数量，即得前向传播 `2 (# tokens) (# parameters)` 一阶近似法则。

对输出矩阵 $Y$ 中任意第 $i$ 行（$0 \le i < B$）、第 $k$ 列（$0 \le k < K$）的单个标量元素，按矩阵乘法定义展开为两个长度为 $D$ 的向量点积：

$$
Y_{i, k} = \sum_{j=0}^{D-1} X_{i, j} \cdot W_{j, k}
$$

式中各符号含义与维度如下：
- $Y_{i, k}$：第 $i$ 个样本在第 $k$ 个输出通道上的标量线性激活值；
- $X_{i, j}$：输入矩阵 $X \in \mathbb{R}^{B \times D}$ 的第 $(i, j)$ 号元素；
- $W_{j, k}$：权重矩阵 $W \in \mathbb{R}^{D \times K}$ 的第 $(j, k)$ 号可学习参数。

我们来精确点数算出**一个** $Y_{i, k}$ 需要多少次浮点运算：
- 首先，对 $j = 0, 1, \dots, D-1$，需要执行 **$D$ 次浮点乘法** $X_{i, j} \cdot W_{j, k}$；
- 其次，把这 $D$ 个乘积加在一起（如 $p_0 + p_1 + \dots + p_{D-1}$），严格来说需要 **$D - 1$ 次浮点加法**（若从零累加器 `acc = 0.0` 开始做 $D$ 次乘加融合指令 `acc += x * w`，在硬件指令层面恰好就是 $D$ 次乘加）。
- 因此单个输出元素精确消耗 $D + (D - 1) = 2D - 1$ FLOPs；输出矩阵 $Y$ 共有 $B \times K$ 个元素，故一般矩阵乘法 $(m \times n) \times (n \times p) \to (m \times p)$（本例对应 $m=B, n=D, p=K$）的精确与渐近计算量为：

$$
\text{FLOPs}_{\text{matmul}} = B K (2D - 1) \approx 2 B D K
$$

在大模型常见维度（如 $D \ge 4096$）下，$2D - 1$ 与 $2D$ 的相对误差不足 $0.025\%$，工程核算一律取 **$2BDK$（或通用记法 $2mnp$）**。更妙的是，注意到权重矩阵 $W \in \mathbb{R}^{D \times K}$ 所含的可学习参数个数恰好就是 $N_{\text{layer}} = D \times K$，上式立即化为一条极具普适性的物理定律：

$$
\text{FLOPs}_{\text{forward, linear}} = 2 \times B \times (D K) = 2 \times (\text{输入 Token 数}) \times (\text{该层参数量})
$$

**为什么其他非矩阵乘算子的 FLOPs 可以直接忽略？**
假设紧接着线性层 $Y = XW$ 之后，我们要加上偏置并执行激活函数（如 ReLU 或残差相加 $Y + Z$）。由于 $Y \in \mathbb{R}^{B \times K}$，任何作用于 $Y$ 的**逐元素操作（Element-wise Operation）**或同形状矩阵加法只消耗 $O(BK)$ 量级的 FLOPs。将两者相除：
$$\frac{\text{FLOPs}_{\text{elementwise}}}{\text{FLOPs}_{\text{matmul}}} = \frac{c \cdot B K}{2 B D K} = \frac{c}{2D}$$
当隐藏维 $D = 8192$、逐元素常数 $c = 1 \sim 20$ 时，逐元素算子的计算量仅占矩阵乘法的 **$0.006\% \sim 0.12\%$**！这正是大模型计算核算的黄金简化法则：**在计算量（FLOPs）账本上，矩阵乘法占据绝对统治地位（98% 以上），只需统计矩阵乘法即可一阶精确掌握全网计算量**。（但切记 Percy 的伏笔：**在显存与运行时间账本上，逐元素算子绝不可忽略**，第五章将揭晓原因！）

> [!quote] 课堂问答：为什么 GPU 不用 Strassen 等次立方矩阵乘算法？加法和乘法一样贵吗？（[00:33:00–00:33:55](https://www.bilibili.com/video/BV1msTD6CE6j?p=2&t=1980)）
> **学生提问 1**：算法课讲过 Strassen 算法可以把 $n \times n$ 矩阵乘法复杂度从 $O(n^3)$ 降到 $O(n^{2.807})$ 甚至更低的次立方（Sub-cubic）复杂度，深度学习里会用这些算法来省 FLOPs 吗？
> **Percy Liang**：理论上有人探索过，但工业界实际矩阵乘法几乎完全依赖**软硬件协同设计（Systems Co-design）**而非渐近次立方算法——因为次立方算法隐藏常数极大、破坏了连续分块访存局部性，而且在有限低精度下数值稳定性极差，远不如 Tensor Core 硬件级密集分块乘加高效。
>
> **学生提问 2**：直观上做一次加法应该比做一次乘法容易得多，把 1 次加法和 1 次乘法都算作 1 FLOP 合理吗？
> **Percy Liang**：对人类心算来说确实加法比乘法快得多（笑），但在现代 GPU 硬件（特别是 Tensor Core 的融合乘加单元 **FMA, Fused Multiply-Add**，单周期一步执行 $a \cdot b + c$）的设计里，乘法与加法在吞吐流水线上基本是捆绑对等的，因此统一各计 1 FLOP 完全符合硬件吞吐特性。

### 4.3 GPU 异步核函数同步计时与 MFU（Model FLOPs Utilization）工程诊断

算出了与硬件无关的逻辑工作量 `actual_num_flops = 2 * B * D * K`，下一步就是测量它在真实 GPU 上跑完需要多少墙钟秒数 `actual_time`，从而算出实测吞吐率 `actual_flop_per_sec = actual_num_flops / actual_time`。

在这里，初学者做 GPU 性能基准测试（Benchmarking）十有八九会踩进一个经典大坑：**直接用 Python 的 `time.time()` 包裹 `x @ w`，测出“每秒几百万 TFLOP/s”的荒谬神速！**

Percy 在课堂代码的 `time_matmul(a, b)` 函数中专门展示了正确的**双屏障同步计时模板**：

```python
import time
import torch

def time_matmul(a: torch.Tensor, b: torch.Tensor, num_trials: int = 5) -> float:
    """精确测量 GPU 矩阵乘法 a @ b 的真实平均墙钟耗时（秒）"""
    # 预热（Warmup）：首次调用会触发 cuBLAS 初始化与算子自动调优，不计入正式计时
    _ = a @ b

    # 屏障 1：等待此前队列中所有异步 CUDA 核函数彻底执行完毕
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start_time = time.perf_counter()
    for _ in range(num_trials):
        _ = a @ b

    # 屏障 2（极易遗漏！）：阻塞 CPU，直到刚才提交的 num_trials 次矩阵乘在 GPU 上真正跑完！
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time
    return elapsed / num_trials
```

> [!warning] 为什么漏掉 `torch.cuda.synchronize()` 会测出假速度？
> GPU 与 CPU 采用**异步任务队列（Asynchronous Kernel Launch）**协作模式：当 Python 执行 `_ = a @ b` 时，CPU 仅仅花了几个微秒把“请执行矩阵乘法”的指令描述符塞进 CUDA 流队列，**不等 GPU 算完就立刻返回下一行 Python 代码**（目的是让 CPU 能提前去准备下一批数据或发射下一个算子）。如果计时结束前不调 `torch.cuda.synchronize()` 强制阻塞等待 GPU 排空队列，你测到的只是“CPU 往队列里塞一张纸条”的几微秒开销，跟矩阵乘法的真实耗时毫无关系！

拿到真实的单步平均耗时 $T_{\text{actual}}$ 后，就可以正式定义衡量整个大模型系统优化水平的黄金标尺——**模型算力利用率（Model FLOPs Utilization, MFU）**（由 Google PaLM 论文 Chowdhery et al., 2022 推广普及）：

![MFU模型算力利用率严格定义与计算章节核心小结](assets/Lec02-PyTorch基础与训练资源核算/mfu_definition_and_summary.png)

来源时间：[00:37:00–00:40:22](https://www.bilibili.com/video/BV1msTD6CE6j?p=2&t=2220) — 读图要点：MFU 定义为实测每秒有效浮点运算数除以硬件规格书承诺的每秒峰值浮点运算数（忽略通信与其他系统额外开销）；通常 $\text{MFU} \ge 0.5$ 已相当优秀，且计算吞吐强烈依赖硬件代际（`B200 >> H100`）与数据类型（`bfloat16 >> float32`）。

将 MFU 写成严谨的工程核算公式：

$$
\text{MFU} = \frac{\text{Actual Model FLOP/s}}{\text{Promised Peak FLOP/s}} = \frac{C_{\text{model}} / T_{\text{actual}}}{P_{\text{peak}}}
$$

式中各符号定义如下：
- $C_{\text{model}}$：模型完成该任务**算法逻辑上必需的最少浮点运算次数**（单次线性前向为 $2BDK$，完整训练一步为 $6 B N$），**绝不把激活检查点重计算（Recomputation）等为了省显存而额外重复做的运算算进分子**；
- $T_{\text{actual}}$：经同步屏障实测的真实墙钟耗时（秒），其中**包含了显存搬运等待、重计算、跨卡网络通信、内核启动等一切真实延迟**；
- $P_{\text{peak}}$：当前 GPU 在所选计算精度下的**稠密（无稀疏）理论峰值 FLOP/s**（如 H100 SXM 在 BF16 下为 $989.5 \times 10^{12}\text{ FLOP/s}$）。

> [!important] Percy 给出的 MFU 实战健康度诊断标尺與精度影响
> - **$\text{MFU} \approx 0.80\text{–}0.85$**：仅在**单卡执行单个超大尺寸纯矩阵乘法**（如 $16384 \times 32768 \times 8192$）时才可能触及的极限水位。
> - **$\text{MFU} \ge 0.50$（50% 以上）**：在包含激活、归一化、优化器更新与多卡通信的**现代大模型端到端预训练**中，达到 `0.5` 就应该“对自己非常满意（feel pretty good about yourself）”。
> - **$\text{MFU} \le 0.10\text{–}0.20$**：**系统告警红线！** 说明代码中存在严重瓶颈（例如忘记把张量转成 BF16 导致回退到慢十余倍的 FP32——H100 的 IEEE FP32 非 Tensor Core 峰值仅 `67 TFLOP/s`，即便开 TF32 也仅 `495 TFLOP/s`；或是 DataLoader 阻塞、小矩阵频繁同步、跨节点通信未重叠），必须立即用 Profiler 排查！

### 自测

某工程师在 **1 张 NVIDIA H100 SXM GPU** 上评测一个形状为 $X \in \mathbb{R}^{4096 \times 8192}$ 与 $W \in \mathbb{R}^{8192 \times 28672}$（对应 LLaMA-3 70B 单层 FFN 上投影矩阵尺寸）的 **BF16** 矩阵乘法 $Y = X W$：
1. 请计算单次矩阵乘法 $Y = X W$ 的理论浮点运算次数 $C_{\text{matmul}}$（以 $\text{TFLOPs} = 10^{12}\text{ FLOPs}$ 为单位，保留两位小数）。
2. 该工程师最初写出的计时脚本未加 `torch.cuda.synchronize()`，打印出单次耗时 `0.015 ms`（$1.5 \times 10^{-5}$ 秒）；补全前后两次 `torch.cuda.synchronize()` 并预热后，实测 20 次平均单次耗时为 **`2.45 ms`**（$2.45 \times 10^{-3}$ 秒）。请分别计算修正前后的表观 `TFLOP/s` 与真实 **MFU**，说明如何一眼识破第一次计时结果的物理荒谬性。

### 参考解答

1. **单次矩阵乘法理论 FLOPs 计算**：
   代入 $2 B D K$ 公式（其中 $B = 4096, D = 8192, K = 28672$）：

$$
C_{\text{matmul}} = 2 \times 4096 \times 8192 \times 28672 = 1,924,145,348,608\text{ FLOPs} \approx \mathbf{1.92\text{ TFLOPs}}
$$

2. **修正前后吞吐率与 MFU 对比诊断**：
   - **未同步时的荒谬表观值**：
     $$\frac{1.9241 \times 10^{12}\text{ FLOPs}}{1.5 \times 10^{-5}\text{ s}} \approx 1.283 \times 10^{17}\text{ FLOP/s} = \mathbf{128,276\text{ TFLOP/s}}$$
     对应的表观 $\text{MFU} = \frac{128276}{989.5} \approx \mathbf{129.6}$（即 **12960%**）！任何硬件的真实算力利用率绝不可能超过理论物理极限 $1.0$（100%）。一旦测出 $\text{MFU} > 1.0$，100% 说明要么漏写了 `torch.cuda.synchronize()` 测成了异步发射延迟，要么把稀疏峰值/公式系数算错了。
   - **正确同步后的真实吞吐与 MFU**：
     $$\text{Actual FLOP/s} = \frac{1.924145 \times 10^{12}}{2.45 \times 10^{-3}\text{ s}} \approx 7.8537 \times 10^{14}\text{ FLOP/s} = \mathbf{785.4\text{ TFLOP/s}}$$
     除以 H100 BF16 稠密理论峰值 $989.5\text{ TFLOP/s}$：
     $$\text{MFU} = \frac{785.37}{989.5} \approx \mathbf{0.7937\ (79.4\%)}$$
     这与课堂上 Percy 所说的“单个大矩阵乘法的 MFU 可达 `0.8` 左右”严丝合缝！

### 本章小结

- **算力核算基准**：矩阵乘法 $(m \times n) \times (n \times p)$ 消耗 $2mnp$ FLOPs，线性层前向计算量等于 $2 \times \text{Tokens} \times \text{Params}$，占神经网络总计算量的 98% 以上；查阅 GPU 白皮书必须剔除 2:4 稀疏翻倍注水（H100 BF16 稠密峰值为 `989.5 TFLOP/s`）。
- **基准测试与 MFU 准则**：GPU 异步执行特性要求计时前后必须成对放置 `torch.cuda.synchronize()`；MFU 以算法最小必需 FLOPs 为分子、含一切真实延迟的墙钟时间乘稠密峰值为分母，端到端训练 $\text{MFU} \ge 0.5$ 即属业界优良水平。

---

## 五、为什么 MFU 跑不满 100%：算术强度（Arithmetic Intensity）与 Roofline 模型

第四章结束时，一位学生在课堂上追问了一个直击灵魂的问题：**“既然硬件规格书白纸黑字承诺了 `989.5 TFLOP/s` 的稠密算力，为什么端到端训练拿到 `50%` 的 MFU 就已经算很优秀了？另外那 `50%` 的算力去哪儿了？”**

为了回答这个问题，Percy 用整整十七分钟推演了计算机体系结构中最具洞察力的性能分析工具——**算术强度（Arithmetic Intensity）与 Roofline（屋顶线）模型**。这一章将彻底颠覆“算子越简单运行就越快”的朴素错觉，并顺带揭开“为什么大模型训练是计算受限、而大模型自回归推理却是内存带宽受限”的底层谜底。

### 5.1 计算不只是“算”：HBM–加速器带宽模型与通信计算重叠假设

此前我们数 FLOPs 时，潜意识里把数据当成“已经凭空躺在计算单元寄存器里”的东西。然而在真实的 GPU 芯片内部，存储数千万乃至数十亿参数的**高带宽显存（HBM / Memory，如 H100 的 80GB HBM3）**与真正执行乘加运算的**计算核心（Compute / Tensor Cores & SMs）**在物理上是分离的！

![GPU计算核心与HBM高带宽显存物理分离的硬件抽象模型](assets/Lec02-PyTorch基础与训练资源核算/gpu_compute_hbm_bandwidth_model.png)

来源时间：[00:40:45–00:42:20](https://www.bilibili.com/video/BV1msTD6CE6j?p=2&t=2445) — 读图要点：上方粉色模块代表布满并行计算单元的加速芯片核心 `Compute`，下方蓝色模块代表板载显存 `Memory`（HBM），两者通过绿色显存总线相连；任何算子都必须经历“从显存读入输入 → 执行计算 → 将结果写回显存”三步。

因此，在 GPU 上完成任意一个张量操作，都不可避免地包含两项耗时：
1. **数据搬运时间（Communication / Memory Time $T_{\text{comm}}$）**：把输入张量从 HBM 搬进计算核心片上缓存（SRAM/寄存器），并在算完后把输出张量写回 HBM 所需的时间，取决于搬运总字节数 $\text{Bytes}$ 与 GPU **显存带宽（Memory Bandwidth $\text{BW}$）**。
2. **纯计算时间（Computation Time $T_{\text{comp}}$）**：计算核心完成所有算术操作所需的时间，取决于浮点运算数 $\text{FLOPs}$ 与加速器**峰值算力 $P_{\text{peak}}$**。

查阅 NVIDIA H100 SXM 规格书，支撑这两项耗时的硬件硬指标分别为：
- **稠密 BF16 加速器算力 $P_{\text{peak}}$**：`1979e12 / 2` $= \mathbf{989.5 \times 10^{12}\text{ FLOP/s}}$；
- **HBM3 显存带宽 $\text{BW}$**：**$3.35 \times 10^{12}\text{ bytes/s}$**（即 **`3.35 TB/s`**）。

现代 GPU 通过流水线预取机制，在计算第 $k$ 块数据的同时并发从 HBM 搬运第 $k+1$ 块数据。在理想的一阶建模下，我们假设**数据搬运与算术计算可以完美重叠（Perfect Overlap）**，于是算子的总墙钟耗时取两者中的较大值（即木桶的短板）：

$$
T_{\text{total}} = \max\left(T_{\text{comm}},\ T_{\text{comp}}\right) = \max\left(\frac{\text{Bytes}}{\text{BW}},\ \frac{\text{FLOPs}}{P_{\text{peak}}}\right)
$$

式中各符号含义与单位如下：
- $T_{\text{total}}$：完美重叠假设下该算子的理论最小墙钟执行耗时，单位为秒（$\text{s}$）；
- $\text{Bytes}$：该算子从 HBM 读入的全部输入字节数与写回 HBM 的全部输出字节数之和，单位为 $\text{bytes}$；
- $\text{BW}$：GPU 显存读写带宽，单位为 $\text{bytes/s}$（H100 SXM 为 $3.35 \times 10^{12}\text{ bytes/s}$）；
- $\text{FLOPs}$：该算子执行的浮点运算总次数；
- $P_{\text{peak}}$：GPU 在当前精度下的稠密峰值算力，单位为 $\text{FLOP/s}$。

由此立刻引出系统性能诊断的两大基本形态：
- **内存受限（Memory-bound / Bandwidth-bound）**：当 $T_{\text{comm}} > T_{\text{comp}}$ 时，搬数据比算数据慢，昂贵的计算核心绝大部分时间都在**空转干等数据从 HBM 送到**！
- **计算受限（Compute-bound）**：当 $T_{\text{comp}} > T_{\text{comm}}$ 时，算数据比搬数据慢，数据早已就位，计算核心 **100% 满负荷饱和运转**（这才是我们梦寐以求的高效状态！）。

### 5.2 ReLU 算子逐字节追踪：加速器强度（~295 FLOP/B）vs 算法算术强度

让我们跟着 Percy 在 `arithmetic_intensity_relu()` 中，对一个包含 $n = 1024 \times 1024 = 1,048,576$（约一百万）个元素的 **BF16** 向量执行最简单的激活函数 `y = torch.relu(x)`（逐元素求 $\max(x_i, 0)$），亲手算一算它的搬运时间与计算时间！

![ReLU激活算子在H100上的通信时间、计算时间与算术强度0.25现场测算](assets/Lec02-PyTorch基础与训练资源核算/relu_arithmetic_intensity_memory_bound.png)

来源时间：[00:42:35–00:47:48](https://www.bilibili.com/video/BV1msTD6CE6j?p=2&t=2555) — 读图要点：右上角弹窗给出了精确对比——搬运耗时 `communication_time = 1.252e-6` 秒（1.25 微秒），而计算耗时 `computation_time = 1.060e-9` 秒（仅 1.06 纳秒，相差超千倍！）；H100 加速器强度为 `295.3731` FLOP/byte，而 ReLU 的算术强度仅为 `0.25` FLOP/byte。

逐步复算弹窗中的每一个数字：
1. **HBM 搬运字节数 $\text{Bytes}$**：必须先从 HBM 读入长度为 $n$ 的 BF16 向量 `x`（每元素 2 字节，共 $2n$ 字节），算完后再把长度为 $n$ 的 BF16 结果向量 `y` 写回 HBM（又是 $2n$ 字节），合计：
   $$\text{Bytes}_{\text{ReLU}} = 2n + 2n = 4n = 4 \times 1,048,576 = 4,194,304\text{ bytes}$$
2. **浮点运算数 $\text{FLOPs}$**：每个元素仅与 `0` 做 1 次比较取大，合计 $\text{FLOPs}_{\text{ReLU}} = n = 1,048,576\text{ FLOPs}$。
3. **两项耗时对比**：
   - 显存搬运耗时：$T_{\text{comm}} = \frac{4,194,304}{3.35 \times 10^{12}} \approx \mathbf{1.252 \times 10^{-6}\text{ s}}$（$1.252$ 微秒）；
   - 算术计算耗时：$T_{\text{comp}} = \frac{1,048,576}{989.5 \times 10^{12}} \approx \mathbf{1.060 \times 10^{-9}\text{ s}}$（$1.060$ 纳秒）！
   - 总耗时：$T_{\text{total}} = \max(1.252 \times 10^{-6},\ 1.060 \times 10^{-9}) = \mathbf{1.252 \times 10^{-6}\text{ s}}$。

**震撼的物理真相出现了**：在执行 ReLU 的这 $1.252$ 微秒里，搬运数据比计算慢了整整 **$1181$ 倍**！换句话说，H100 的计算核心只干了 $0.085\%$ 时间的活，剩下 **$99.915\%$ 的时间都在闲置空等显存总线**！

为了不用每次都分别除带宽和峰值算力，我们对不等式 $T_{\text{comp}} > T_{\text{comm}}$（即 $\frac{\text{FLOPs}}{P_{\text{peak}}} > \frac{\text{Bytes}}{\text{BW}}$）做一步简单的代数移项，把**只与算法有关的量**移到左边，把**只与硬件有关的量**移到右边：

$$
I_{\text{alg}} \triangleq \frac{\text{FLOPs}}{\text{Bytes}} \quad \gtrless \quad \frac{P_{\text{peak}}}{\text{BW}} \triangleq I_{\text{hw}}
$$

式中定义了两个极其核心的强度指标（量纲均为 $\text{FLOP/byte}$，即“每搬运 1 字节数据能做多少次浮点运算”）：
- **算法算术强度（Arithmetic Intensity $I_{\text{alg}} = \frac{\text{FLOPs}}{\text{Bytes}}$）**：工作负载每从 HBM 读写 1 字节数据实际执行的浮点运算次数。例如 ReLU 的算术强度为 $\frac{n}{4n} = \mathbf{0.25\text{ FLOP/byte}}$（代码注释第 478 行原写了 `# ~1/2`，Percy 现场口头纠正为“其实是四分之一 `0.25`，关键在于它小得可怜”）。
- **硬件加速器强度（Accelerator Intensity / Ridge Point $I_{\text{hw}} = \frac{P_{\text{peak}}}{\text{BW}}$）**：硬件为使计算核心不挨饿，要求每搬运 1 字节数据至少必须配套完成的浮点运算门槛。对 **H100 SXM（BF16）** 而言：

$$
I_{\text{hw, H100 (BF16)}} = \frac{989.5 \times 10^{12}\text{ FLOP/s}}{3.35 \times 10^{12}\text{ bytes/s}} \approx \mathbf{295.37\text{ FLOP/byte}} \approx 300\text{ FLOP/byte}
$$

> [!important] 性能瓶颈速判铁律（脑中牢记数字 `~300`！）
> 在 H100 BF16 下，每从 HBM 搬运 1 个字节，你必须至少在上面压榨出 **约 300 次浮点运算** 才能喂饱 GPU：
> - 若 $I_{\text{alg}} < I_{\text{hw}}$（$< 295.4$）$\implies$ **内存带宽受限（Memory-bound）**，提速唯一途径是**减少 HBM 读写字节数**（如低精度压缩、Kernel Fusion 算子融合）；
> - 若 $I_{\text{alg}} > I_{\text{hw}}$（$> 295.4$）$\implies$ **计算算力受限（Compute-bound）**，加速器成功跑满饱和！

### 5.3 五大典型算子算术强度全景横评：为什么推理 Decode 慢而训练快？

怎样才能把算术强度从可怜的 `0.25` 推升到 `295` 以上？Percy 沿着“更复杂的激活函数 → 向量点积 → 矩阵乘向量 → 矩阵乘矩阵”逐级递进，计算了五大核心算子在 **BF16（单元素 2 字节）、规模 $n = 1024$** 下的算术强度：

1. **复杂激活函数 GeLU（$\text{GeLU}(x) \approx 0.5 x (1 + \tanh(\sqrt{2/\pi}(x + 0.044715 x^3)))$）**：
   - 读写字节依然是一读一写 $\text{Bytes} = 2n + 2n = 4n$；
   - 每个元素需执行立方、乘加与多项式逼近 $\tanh$，约消耗 `20` 次浮点运算，故 $\text{FLOPs} \approx 20n$；
   - 算术强度 $I_{\text{GeLU}} = \frac{20n}{4n} = \mathbf{5.0\text{ FLOP/byte}}$。
   - **反直觉推论**：尽管 GeLU 的计算量是 ReLU 的 **20 倍**，但因为 $5.0 \ll 295.4$，它**依然处于深度内存受限区**！只要单独作为一个 Kernel 启动，耗时完全由搬运这 $4n$ 字节决定（仍为 $1.252$ 微秒）——**单独运行 GeLU 和运行 ReLU 的墙钟耗时几乎一模一样**！

2. **向量点积（Dot Product，`y = x @ w`，其中 $x, w \in \mathbb{R}^n$，输出标量 $y \in \mathbb{R}$）**：
   - 读 $x$（$2n$）+ 读 $w$（$2n$）+ 写标量 $y$（$2$ 字节）$\implies \text{Bytes} = 4n + 2$；
   - 计算量 $n$ 次乘 + $(n-1)$ 次加 $\implies \text{FLOPs} = 2n - 1$；
   - 算术强度 $I_{\text{dot}} = \frac{2n - 1}{4n + 2} \approx \mathbf{0.5\text{ FLOP/byte}} \ll 295.4$（**严重内存受限**）。

3. **矩阵-向量乘法（Matrix-Vector Product，`y = x @ W`，其中 $x \in \mathbb{R}^n, W \in \mathbb{R}^{n \times n}, y \in \mathbb{R}^n$）**：
   课堂上 Percy 先让全班举手投票猜它是计算受限还是内存受限，结果不少人猜错！算一下账：
   - 读向量 $x$（$2n$）+ **读整张权重矩阵 $W$（$2n^2$）** + 写输出向量 $y$（$2n$）$\implies \text{Bytes} = 2n^2 + 4n$；
   - 相当于做 $n$ 次点积 $\implies \text{FLOPs} = n(2n - 1) \approx 2n^2$；
   - 算术强度：
     $$I_{\text{matvec}} = \frac{n(2n - 1)}{2n^2 + 4n} \xrightarrow{n=1024} \mathbf{0.998 \approx 1.0\text{ FLOP/byte}} \ll 295.4$$
   - **关键洞察（直击大模型推理痛点）**：费尽千辛万苦从 HBM 搬进来高达 $2n^2$ 字节的庞大权重矩阵 $W$，却只跟区区**一个**输入向量 $x$ 乘了一次就丢掉了（权重复用率为 1）！**自回归大模型在推理解码（Inference Decoding）阶段逐个生成 Token 时，每步只输入刚刚生成的 1 个 Token（或极小 Batch），核心运算恰好退化为矩阵-向量乘法，因此大模型推理解码是天然的内存带宽受限（Memory-bound）过程！**

4. **矩阵-矩阵乘法（Matrix-Matrix Product，`Y = X @ W`，其中 $X, W, Y \in \mathbb{R}^{n \times n}$，$n = 1024$）**：

![方阵乘法算术强度突破H100加速器拐点实现计算受限的现场证明](assets/Lec02-PyTorch基础与训练资源核算/matmul_arithmetic_intensity_compute_bound.png)

来源时间：[00:51:20–00:54:08](https://www.bilibili.com/video/BV1msTD6CE6j?p=2&t=3080) — 读图要点：对于 $n = 1024$ 的 BF16 方阵乘法，搬运 $6n^2$ 字节却执行了 $n^2(2n-1) \approx 2n^3$ 次运算，弹窗显示 `arithmetic_intensity = 341.1667`，首次跨过 `h100_accelerator_intensity = 295.3731` 断言成功，真正进入 `Compute-bound`（饱和加速器）状态！

   看清矩阵乘法逆天改命的数学根源：
   - 读矩阵 $X$（$2n^2$）+ 读矩阵 $W$（$2n^2$）+ 写矩阵 $Y$（$2n^2$）$\implies \text{Bytes} = 6n^2$（仅随 $n$ **平方增长**）；
   - 计算量 $n^2$ 次点积 $\implies \text{FLOPs} = n^2(2n - 1) \approx 2n^3$（随 $n$ **立方增长**！因为搬入一次的权重矩阵 $W$ 被 $X$ 中的 $n$ 行数据反复复用了 $n$ 次）；
   - 算术强度随维度 $n$ **线性增长**：

$$
I_{\text{matmul (square, bf16)}} = \frac{n^2(2n - 1)}{6n^2} \approx \frac{n}{3}\xrightarrow{n=1024} \mathbf{341.17\text{ FLOP/byte}} > 295.37\text{ FLOP/byte}
$$

**补充推导：一般线性层 $X_{B \times D} W_{D \times K}$ 喂饱 H100 所需的“最小临界 Token 批大小 $B_{\text{crit}}$”**

在实际训练或批量推理中，权重矩阵尺寸 $D, K$ 往往很大（如 $D, K \ge 8192$），而可变的是单次并行的总 Token 数 $B$（即 $\text{batch\_size} \times \text{seq\_len}$）。一般 BF16 矩阵乘 $X_{B \times D} W_{D \times K} \to Y_{B \times K}$ 的算术强度精确表达式为：

$$
I_{\text{linear}}(B) = \frac{2 B D K}{2 B D + 2 D K + 2 B K} = \frac{B D K}{B D + D K + B K}
$$

当并行 Token 数远小于隐藏维度（$B \ll D, K$，例如小批量推理解码）时，分母中权重搬运项 $DK$ 占绝对主导，上式退化为：

$$
I_{\text{linear}}(B) \approx \frac{B D K}{D K} = B \quad (\text{当 } B \ll D, K \text{ 时})
$$

令 $I_{\text{linear}}(B) \ge I_{\text{hw}} \approx 295.4$：这立即告诉我们一条黄金工程直觉——**在 H100 上跑 BF16 线性层，单次矩阵乘并行的有效 Token 总数 $B$ 至少要达到 `~300`（考虑分母其余两项时，若 $D=K=4096$，解 $\frac{4096 B}{2B + 4096} \ge 295.4$ 得 $B \ge \mathbf{345}$）以上，才能跨过带宽瓶颈把 Tensor Core 喂饱！** 若当前 $B = 16$（处于 $B < 295$ 的内存受限区），把 $B$ 缩小到 $1$ 根本省不了多少时间（耗时全花在搬同一份权重 $W$ 上）；反之把 $B$ 从 $1$ 增大到 $256$ 几乎是“白捡的免费吞吐提升”！

| 典型张量操作（BF16, $n=1024$） | 浮点运算量 (`FLOPs`) | HBM 读写量 (`Bytes`) | 算术强度 (`FLOP/B`) | 在 H100 (`295.4`) 上的瓶颈归属 |
| :--- | :--- | :--- | :--- | :--- |
| **ReLU 逐元素激活** | $n$ | $4n$ | **$0.25$** | 极度 Memory-bound（算力闲置 >99.9%） |
| **GeLU 复杂逐元素激活** | $\approx 20n$ | $4n$ | **$5.0$** | 深度 Memory-bound（耗时与 ReLU 几乎相同） |
| **向量点积 (`x @ w`)** | $2n - 1$ | $4n + 2$ | **$\approx 0.50$** | 极度 Memory-bound |
| **矩阵-向量乘 (`x @ W`)** | $n(2n - 1)$ | $2n^2 + 4n$ | **$\approx 1.00$** | 深度 Memory-bound（**推理 Decode 瓶颈根源**） |
| **方阵-方阵乘 (`X @ W`)** | $n^2(2n - 1)$ | $6n^2$ | **$\approx n/3 = 341.17$** | **Compute-bound（训练与 Prefill 高效根源）** |

> [!warning] 易漏细节：切换数据精度会同时改变“算法算术强度”与“硬件加速器强度”！
> 课堂代码第 557 行特别提醒：`Note: arithmetic/accelerator intensity depends on the precision (bf16 versus fp32)`。
> - 若从 **BF16（2 B）退回 FP32（4 B）**：一方面每个元素搬运字节翻倍，方阵乘法的算法算术强度从 $n/3$ **腰斩为 $n/6$**（$n=1024$ 时仅 `170.6 FLOP/B`）；另一方面 H100 的 IEEE FP32 算力骤降至 `67 TFLOP/s`，硬件加速器强度骤降为 $67 / 3.35 \approx \mathbf{20.0\text{ FLOP/B}}$（故 $170.6 > 20$ 反而更容易变成受限于极慢 FP32 算力的 Compute-bound！）。
> - 若从 **BF16（2 B）升级到 FP8（1 B）**：搬运字节减半使算法算术强度**翻倍至 $2n/3$**，与此同时 H100 的 FP8 稠密峰值也恰好**翻倍至 `1979 TFLOP/s`**（硬件加速器强度翻倍至 $1979 / 3.35 \approx \mathbf{590.7\text{ FLOP/B}}$），两者分子分母同步乘 2，因此喂饱 H100 FP8 Tensor Core 所需的临界矩阵尺寸/批大小与 BF16 基本保持一致！

### 5.4 Roofline 双对数性能屋顶图与算子融合启示

把横轴设为算法的算术强度 $I_{\text{alg}}$（对数坐标），纵轴设为硬件实际能达到的每秒浮点吞吐率 $\text{Realized FLOP/s}$（对数坐标），就能把全章的代数不等式浓缩进一张直观的几何图形——**Roofline 屋顶线图**。

![双带宽对比下的Roofline双对数性能屋顶模型图](assets/Lec02-PyTorch基础与训练资源核算/roofline_model_loglog_plot.png)

来源时间：[00:55:42–00:57:00](https://www.bilibili.com/video/BV1msTD6CE6j?p=2&t=3342) — 读图要点：横轴为对数算术强度，纵轴为对数实测 `FLOP/s`；水平虚线代表加速器峰值算力天花板，两条斜率为 1 的对数斜线分别代表较低显存带宽 $BW_1$（蓝线）与较高显存带宽 $BW_2$（紫红线）；斜坡与平顶的交界拐点（绿点）即临界硬件强度 $P_{\text{peak}} / BW$。

由 $T_{\text{total}} = \max\left(\frac{\text{Bytes}}{\text{BW}}, \frac{\text{FLOPs}}{P_{\text{peak}}}\right)$ 直接导出任意算子的实测吞吐率上限公式（即屋顶折线方程）：

$$
\text{Realized FLOP/s} = \frac{\text{FLOPs}}{T_{\text{total}}} = \min\left(I_{\text{alg}} \times \text{BW},\ P_{\text{peak}}\right)
$$

两边同除以 $P_{\text{peak}}$，便得到单算子所能触及的**理论最高 MFU 上限**：

$$
\text{MFU}_{\max}(I_{\text{alg}}) = \min\left(\frac{I_{\text{alg}}}{I_{\text{hw}}},\ 1\right)
$$

对照上图的粉、黄、绿三个分区，一切豁然开朗：
- **左侧粉色区（如 `Algo 1`：ReLU、LayerNorm、矩阵-向量乘）**：算术强度极低，在低带宽 $BW_1$ 与高带宽 $BW_2$ 下统统撞在倾斜的带宽屋檐上（对数坐标下 $\log(\text{FLOP/s}) = \log(\text{BW}) + \log(I_{\text{alg}})$ 是斜率为 1 的直线）。此时升级再强的计算核心也毫无用处，唯有把显存带宽从 $BW_1$ 升级到 $BW_2$，才能让实测性能从红点垂直跃升至空心绿圈。
- **中间黄色过渡区**：算术强度介于 $\frac{P_{\text{peak}}}{BW_2}$ 与 $\frac{P_{\text{peak}}}{BW_1}$ 之间——在旧带宽 $BW_1$ 下仍受限于内存，升级高带宽 $BW_2$ 后成功撞上水平算力平顶转为计算受限。
- **右侧绿色饱和区（如 `Algo 2`：大批量矩阵-矩阵乘）**：算术强度高于所有带宽拐点，稳稳贴住水平峰值天花板 $P_{\text{peak}}$。

现在我们终于能圆满回答章首那位学生的提问——**为什么 Transformer 端到端训练的 MFU 通常只有 50% 左右？**
虽然 Transformer 中 98% 以上的 **FLOPs** 都集中在右侧绿色区的大矩阵乘法（其自身 MFU 可达 80%），但网络中穿插着大量左侧粉色区的低算术强度操作（RMSNorm / LayerNorm、RoPE 旋转位置编码、SwiGLU/GeLU 激活、Softmax 注意力归一化、残差连接相加、Dropout）。如果不做特殊优化，每执行一个逐元素小算子都要把庞大的激活张量在 HBM 与片上 SRAM 之间死板地“读一遍、写一遍”，这些耗时的纯访存等待（外加多卡分布式通信开销）被全部计入了 MFU 分母的墙钟时间 $T_{\text{actual}}$，硬生生将端到端整体 MFU 拉低到了 `0.45 ~ 0.55`！这也预示了后续系统章节的核心优化方向——**算子融合（Kernel Fusion，如 `torch.compile` 与 FlashAttention）**：把一连串逐元素操作与矩阵乘融合在同一个 GPU Kernel 内，让中间结果留在超高速片上 SRAM 中一口气算完，绝不落地写回 HBM，从而人工拔高复合算子的整体算术强度！

> [!quote] 课堂花絮：为什么不干脆造一块显存带宽无限大的 GPU？（[00:54:55–00:55:41](https://www.bilibili.com/video/BV1msTD6CE6j?p=2&t=3295)）
> **学生提问**：既然这么多情况下算子都是内存受限、计算单元有一半时间在空等显存，硬件厂商为什么不把加速器设计得显存带宽再宽得多一点、计算核心相对配小一点？
> **Percy Liang**：因为在硅片物理面积与功耗上，往芯片里堆算术逻辑单元（ALU / Tensor Core）非常便宜紧凑，而跨芯片引脚堆高带宽 HBM 总线极其昂贵且受限于封装物理极限！后续深入讲 GPU 架构时我们会展开聊这件事——不过“如果你真想出了既便宜又能大幅突破带宽瓶颈的芯片设计方案，你应该直接去告诉黄仁勋（you should tell Jensen）！”（全场大笑）

### 自测

在 Transformer 前馈网络中常出现“线性投影后紧跟 GeLU 激活”的连续计算：`H = X @ W`（矩阵乘），随后执行 `Z = GeLU(H)`（逐元素激活）。设输入 $X \in \mathbb{R}^{512 \times 4096}$、权重 $W \in \mathbb{R}^{4096 \times 4096}$，全部采用 **BF16（2 B/元素）** 在 **H100 SXM**（$P_{\text{peak}} = 989.5\text{ TFLOP/s}$，$\text{BW} = 3.35\text{ TB/s}$，完美重叠假设）上执行，GeLU 按每元素 `20 FLOPs` 计：
1. **未融合执行（Unfused）**：先启动矩阵乘 Kernel 把中间结果 `H` 写回 HBM，再启动独立 GeLU Kernel 从 HBM 读回 `H` 并写出 `Z`。请分别计算两个 Kernel 各自的算术强度、理论最小耗时 $T_1, T_2$ 以及两步总耗时 $T_{\text{unfused}} = T_1 + T_2$（单位：微秒 $\mu\text{s}$）。
2. **算子融合执行（Fused Epilogue）**：编译器将 GeLU 直接融合进矩阵乘的片上尾声阶段（寄存器算出 `H` 后直接在片上求 GeLU 并一次性把 `Z` 写回 HBM，省去了 `H` 的一写一读）。请计算融合后单一复合 Kernel 的算术强度与理论最小耗时 $T_{\text{fused}}$，说明算子融合省下了多少微秒（提速百分比是多少）？

### 参考解答

1. **未融合分步核算**：
   - 先算各张量字节数：
     - $X$（$512 \times 4096$）：$2,097,152 \times 2 = 4,194,304\text{ B} \approx 4.194\text{ MB}$；
     - $W$（$4096 \times 4096$）：$16,777,216 \times 2 = 33,554,432\text{ B} \approx 33.554\text{ MB}$；
     - $H$ 与 $Z$（均为 $512 \times 4096$）：各占 $4,194,304\text{ B}$。
   - **Kernel 1（矩阵乘 $H = XW$）**：
     - $\text{FLOPs}_1 = 2 \times 512 \times 4096 \times 4096 = 1.717987 \times 10^{10}\text{ FLOPs}$；
     - $\text{Bytes}_1 = 4,194,304\text{ (读 }X) + 33,554,432\text{ (读 }W) + 4,194,304\text{ (写 }H) = 41,943,040\text{ B}$；
     - 算术强度 $I_1 = \frac{1.717987 \times 10^{10}}{4.194304 \times 10^7} = \mathbf{409.6\text{ FLOP/B}} > 295.37$（**计算受限 Compute-bound！**）；
     - 耗时由计算决定：$T_{\text{comp},1} = \frac{1.717987 \times 10^{10}}{989.5 \times 10^{12}} \approx \mathbf{17.36\ \mu\text{s}}$（核对访存耗时仅 $\frac{4.1943 \times 10^7}{3.35 \times 10^{12}} = 12.52\ \mu\text{s} < 17.36\ \mu\text{s}$），故 $T_1 = \mathbf{17.36\ \mu\text{s}}$。
   - **Kernel 2（独立 GeLU $Z = \text{GeLU}(H)$）**：
     - $\text{FLOPs}_2 = 20 \times (512 \times 4096) = 4.194304 \times 10^7\text{ FLOPs}$；
     - $\text{Bytes}_2 = 4,194,304\text{ (读 }H) + 4,194,304\text{ (写 }Z) = 8,388,608\text{ B}$；
     - 算术强度 $I_2 = \mathbf{5.0\text{ FLOP/B}} \ll 295.37$（**内存受限 Memory-bound！**）；
     - 耗时由显存读写决定：$T_{\text{comm},2} = \frac{8,388,608}{3.35 \times 10^{12}} \approx \mathbf{2.50\ \mu\text{s}}$（计算仅需 $0.042\ \mu\text{s}$），故 $T_2 = \mathbf{2.50\ \mu\text{s}}$。
   - **未融合总耗时**：$T_{\text{unfused}} = 17.36 + 2.50 = \mathbf{19.86\ \mu\text{s}}$。

2. **算子融合后复合 Kernel 核算**：
   - 融合后总计算量相加：$\text{FLOPs}_{\text{fused}} = 1.717987 \times 10^{10} + 4.1943 \times 10^7 \approx 1.722181 \times 10^{10}\text{ FLOPs}$；
   - 融合后中间张量 $H$ 完全不落地 HBM，总读写字节仍为读 $X$、读 $W$、写 $Z$：$\text{Bytes}_{\text{fused}} = 41,943,040\text{ B}$（与单跑矩阵乘完全相同！）；
   - 复合算术强度提升至 $I_{\text{fused}} = \frac{1.722181 \times 10^{10}}{4.194304 \times 10^7} \approx \mathbf{410.6\text{ FLOP/B}}$（计算受限）；
   - 融合总耗时：$T_{\text{fused}} = \max\left(12.52\ \mu\text{s},\ \frac{1.722181 \times 10^{10}}{989.5 \times 10^{12}}\right) = \max(12.52,\ 17.40) = \mathbf{17.40\ \mu\text{s}}$！
   - **收益总结与错解诊断**：算子融合几乎“白嫖”了整个 GeLU（耗时从 $19.86\ \mu\text{s}$ 降至 $17.40\ \mu\text{s}$，省去 **$2.46\ \mu\text{s}$**，整体提速约 **$12.4\%$**）！常见错解是只看 GeLU 的计算量仅占矩阵乘的 $0.24\%$ 就以为“优化 GeLU 顶多提速 $0.24\%$”——殊不知未融合时 GeLU 因读写 HBM 竟然拖慢了整整 $2.50 / 17.36 = 14.4\%$ 的墙钟时间！

### 本章小结

- **Roofline 核心判据**：硬件加速器强度 $I_{\text{hw}} = P_{\text{peak}} / \text{BW}$（H100 BF16 下约为 **`295.4 FLOP/byte`**）划分了算子性能分水岭；算法算术强度 $I_{\text{alg}} = \text{FLOPs} / \text{Bytes}$ 低于该值即为显存带宽受限，高于该值方为计算受限。
- **训练 vs 推理本质差异**：几乎一切逐元素算子、归约与矩阵-向量乘（自回归推理 Decode 核心）的算术强度均为 $O(1) \ll 295$，全受限于显存带宽；唯有大尺寸矩阵-矩阵乘（预训练与推理 Prefill 核心，算术强度随最小维度线性增长）能跨过拐点跑满 GPU 算力。

---

## 六、训练全链路资源闭环：$C \approx 6ND$ 反向推导、显存四分法账本与系统优化实战

经过前五章的铺垫，我们已经拆解了单个张量与单个前向算子的全部内存和算力密码。本章将所有组件组装成一个**真正可反向传播、可参数更新的深度神经网络训练闭环**：从零实现模块化网络与方差守恒初始化，利用 `einsum` 严格证明第一章留下的 **$C \approx 6ND$ 算力公式**，推导 **AdamW 与余弦学习率调度**，结清**训练显存四分法总账单**，并掌握两大工业级显存破局利器——**梯度累积（Gradient Accumulation）**与**激活检查点（Activation Checkpointing）**。

### 6.1 深度网络模块化构建与参数初始化：用方差守恒抑制激活爆炸/消失

课堂上 Percy 定义了一个由 $L$ 层相同维度（$D \to D$）堆叠而成的深度非线性网络 `DeepNetwork` 作为贯穿全章的运行主模型：输入批次矩阵 $X \in \mathbb{R}^{B \times D}$ 依次穿过 $L$ 个 `Block`（每个 `Block` 含一个无偏置线性映射 $W_\ell \in \mathbb{R}^{D \times D}$ 与一个逐元素 ReLU 激活），全网总参数量为 $N = D^2 L$。

![L层深度网络前向数据流结构图](assets/Lec02-PyTorch基础与训练资源核算/deep_network_layers_diagram.png)

来源时间：[00:57:35–00:59:00](https://www.bilibili.com/video/BV1msTD6CE6j?p=2&t=3455) — 读图要点：输入张量形状为 $B \times D$，每经过一层 $D \times D$ 的 `linear` 权重矩阵生成预激活张量（$B \times D$），再经逐元素 `ReLU` 生成该层输出激活张量（$B \times D$），循环 $L$ 层后输出尺寸仍保持 $B \times D$。

观察课堂上 Percy 编写 `Block.__init__` 时的核心代码行（原片第 592 行）：

```python
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class Block(nn.Module):
    """单层网络块：线性变换 + ReLU 非线性激活"""
    def __init__(self, dim: int):
        super().__init__()
        # 注意：必须用 nn.Parameter 包装，PyTorch 才会将其注册进 model.parameters() 追踪梯度！
        # 更关键的是末尾除以了 np.sqrt(dim) —— 为什么绝不能直接写 torch.randn(dim, dim)？
        self.weight = nn.Parameter(torch.randn(dim, dim) / np.sqrt(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = x @ self.weight   # 预激活（Pre-activation）
        h = F.relu(g)         # 激活输出（Activation）
        return h

class DeepNetwork(nn.Module):
    def __init__(self, dim: int, num_layers: int):
        super().__init__()
        # 必须使用 nn.ModuleList 而非普通 Python list，否则子层参数无法被自动注册！
        self.layers = nn.ModuleList([Block(dim) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x
```

**补充推导（结合 Datawhale `diy-llm`）：为什么权重初始化不除以 $\sqrt{d_{\text{in}}}$ 就会在第一步前向传播直接数值爆炸？**

假设某线性层 $y = x W$ 的输入向量 $x \in \mathbb{R}^{d_{\text{in}}}$ 各分量独立同分布，均值为 $0$、方差为 $\text{Var}(x_j) = 1$；权重矩阵 $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$ 各元素也独立同分布于均值 $0$、方差 $\sigma_w^2$（且与输入 $x$ 独立）。对于任意输出分量 $y_k = \sum_{j=1}^{d_{\text{in}}} x_j W_{j, k}$，由独立随机变量乘积与求和的方差性质可得：

$$
\text{Var}(y_k) = \sum_{j=1}^{d_{\text{in}}} \text{Var}(x_j \cdot W_{j, k}) = \sum_{j=1}^{d_{\text{in}}} \text{Var}(x_j)\,\text{Var}(W_{j, k}) = d_{\text{in}} \cdot \sigma_w^2 \cdot \text{Var}(x)
$$

式中 $d_{\text{in}}$ 为输入特征扇入维度（Fan-in），$\sigma_w^2$ 为权重初始化方差。
- **朴素失败案例（$\sigma_w = 1$）**：若直接用 `torch.randn(d_in, d_out)` 初始化（$\sigma_w^2 = 1$），当隐藏维 $d_{\text{in}} = 16384$ 时，仅过**第 1 层**输出的方差就暴涨 $16384$ 倍（标准差放大 $\sqrt{16384} = 128$ 倍）；连过 4 层后标准差放大 $128^4 \approx 2.68 \times 10^8$ 倍，在 BF16/FP16 下当场溢出为 `Inf / NaN`！反之若 $\sigma_w$ 设得过小（如 $0.001$），连过十余层后激活值又会指数级坍缩归零，梯度彻底消失。
- **工业界四大标准初始化策略对照**：
  1. **LeCun 初始化**：令 $d_{\text{in}} \sigma_w^2 = 1 \implies \sigma_w = \frac{1}{\sqrt{d_{\text{in}}}}$，精确保持前向线性输出方差不变（即上方课堂代码采用的写法）。
  2. **Xavier / Glorot 正态初始化**（Glorot & Bengio, 2010）：同时兼顾前向激活方差守恒（需 $d_{\text{in}} \sigma_w^2 = 1$）与反向梯度方差守恒（需 $d_{\text{out}} \sigma_w^2 = 1$），取两者的调和折中：
     $$\sigma_{\text{Xavier}} = \sqrt{\frac{2}{d_{\text{in}} + d_{\text{out}}}}$$
     （当方阵 $d_{\text{in}} = d_{\text{out}} = D$ 时，$\sigma_{\text{Xavier}} = 1/\sqrt{D}$，与 LeCun 完全一致。）
  3. **Kaiming / He 初始化**（He et al., 2015）：专门针对 `ReLU` 会把负半轴一半激活置零导致方差减半的特性，令 $\frac{1}{2} d_{\text{in}} \sigma_w^2 = 1 \implies \sigma_{\text{He}} = \sqrt{\frac{2}{d_{\text{in}}}}$。
  4. **截断正态分布（`nn.init.trunc_normal_`，现代 LLM 预训练标配）**：高斯分布存在无限长尾，上百亿个参数一起抽样时必然抽到 $5\sigma \sim 6\sigma$ 的极端初始权重诱发早期训练震荡。因此现代大模型普遍在缩放标准差 $\sigma$ 的基础上将超出 $[-3\sigma, +3\sigma]$（或 $[-2\sigma, +2\sigma]$）的值截断重采样：

```python
# 现代大模型线性层标准截断正态初始化写法
std = np.sqrt(2.0 / (d_in + d_out))
w = nn.Parameter(torch.empty(d_in, d_out, device=device))
# 极易踩坑警告：trunc_normal_ 的截断上下界 a 和 b 是【绝对数值】，必须乘以 std，绝不能直接写 a=-3, b=3！
nn.init.trunc_normal_(w, mean=0.0, std=std, a=-3.0 * std, b=3.0 * std)
```

### 6.2 Autograd 机制与反向传播 $4ND \implies C \approx 6ND$ 的严格推导及失效边界

有了前向网络，调用一句 `loss.backward()` 就能自动算出全网参数的梯度。在核算反向传播究竟花多少 FLOPs 之前，先用课堂上的三元素极简线性回归算例确认 PyTorch 动态计算图（Autograd）的内存驻留规则：

```python
# 极简梯度追踪核验：loss = 0.5 * (x · w - 5)^2
x = torch.tensor([1.0, 2.0, 3.0])                      # 输入数据，默认 requires_grad=False
w = torch.tensor([1.0, 1.0, 1.0], requires_grad=True)  # 叶子参数张量，开启梯度追踪
pred_y = x @ w                                         # pred_y = 1+2+3 = 6.0
loss = 0.5 * (pred_y - 5.0).pow(2)                     # loss = 0.5 * (6-5)^2 = 0.5

loss.backward()
# 梯度手算核验：d(loss)/dw = (pred_y - 5) * x = 1.0 * [1, 2, 3] = [1., 2., 3.]
assert torch.equal(w.grad, torch.tensor([1.0, 2.0, 3.0]))
# 显存节省机制：非叶子中间张量（pred_y, loss）反向算完即丢弃 .grad，除非提前调 pred_y.retain_grad()
assert pred_y.grad is None and x.grad is None
```

现在，让我们在两层线性网络 $X \xrightarrow{W_1} H_1 \xrightarrow{W_2} H_2 \to L$（其中 $X \in \mathbb{R}^{B \times D}$，$W_1, W_2 \in \mathbb{R}^{D \times D}$，课堂演示取 $B = 1024, D = 256$）上，把镜头聚焦到**第 2 层 $H_2 = H_1 W_2$**，用第三章学过的 `einsum` 彻底揭开反向传播计算量的底牌！

1. **前向传播（Forward Pass）**：
   写成命名维度形式：`h2 = einsum(h1, w2, "batch in, in out -> batch out")`，即 $(H_2)_{b, o} = \sum_{i} (H_1)_{b, i} (W_2)_{i, o}$。由第四章结论，该层前向计算量为：
   $$\text{FLOPs}_{\text{fwd, layer 2}} = 2 B D^2 = 2 \times 1024 \times 256^2 = \mathbf{134,217,728\text{ FLOPs}}$$

2. **反向传播（Backward Pass）：每一层都必须算【两份】矩阵乘法！**
   假设上游已经把标量损失 $L$ 对本层输出 $H_2$ 的梯度矩阵 $G_2 \triangleq \frac{\partial L}{\partial H_2} \in \mathbb{R}^{B \times D}$（维度名 `batch out`）传了回来。为了把反向链条继续往前传并更新本层权重，本层必须依据多元链式法则完成**两项独立任务**：

   - **任务 A：求本层输入激活的梯度 $\frac{\partial L}{\partial H_1} \in \mathbb{R}^{B \times D}$（传给前一层继续反向求导）**
     对任意样本 $b$ 和输入通道 $i$，$(H_1)_{b, i}$ 通过所有输出通道 $o$ 影响 $(H_2)_{b, o}$，故沿 `out` 维求和：

$$
\left(\frac{\partial L}{\partial H_1}\right)_{b, i} = \sum_{o=0}^{D-1} \left(\frac{\partial L}{\partial H_2}\right)_{b, o} \cdot (W_2)_{i, o}
$$

     用 `einsum` 写出来无需记任何转置口诀：`h1_grad = einsum(h2.grad, w2, "batch out, in out -> batch in")`（等价于矩阵乘 $G_2 W_2^{\mathsf{T}}$，形状 $(B, D) \times (D, D) \to (B, D)$）。遍历 $(b, i, o)$ 三元组，耗时整整 **$2 B D^2$ FLOPs**！

   - **任务 B：求本层可学习权重的梯度 $\frac{\partial L}{\partial W_2} \in \mathbb{R}^{D \times D}$（交给优化器更新参数）**
     对任意权重元素 $(W_2)_{i, o}$，它在整个批次的所有样本 $b \in [0, B)$ 上都参与了运算，故沿 `batch` 维求和：

$$
\left(\frac{\partial L}{\partial W_2}\right)_{i, o} = \sum_{b=0}^{B-1} \left(\frac{\partial L}{\partial H_2}\right)_{b, o} \cdot (H_1)_{b, i}
$$

     同样用 `einsum` 一行写出：`w2_grad = einsum(h2.grad, h1, "batch out, batch in -> in out")`（等价于矩阵乘 $H_1^{\mathsf{T}} G_2$，形状 $(D, B) \times (B, D) \to (D, D)$）。**注意这个极其关键的发现**：哪怕被求和消去的轴从 `out` 换成了 `batch`，它依然在完整遍历所有 $(b, i, o)$ 三元组做一次乘法加一次加法，因此耗时**同样是整整 $2 B D^2$ FLOPs**！（顺带看清：这里必须用到前向传播算出的 $H_1$，**这正是为什么训练时前向激活值 $H_1$ 必须一直保存在显存里不能丢弃的数学根源**！）

![单层反向传播两倍于前向传播的数值验证与全网6ND算力总公式汇总](assets/Lec02-PyTorch基础与训练资源核算/backward_flops_6nd_derivation.png)

来源时间：[01:01:35–01:06:42](https://www.bilibili.com/video/BV1msTD6CE6j?p=2&t=3695) — 读图要点：右上角弹窗验证单层前向 `num_forward_flops = 134,217,728`，反向两步矩阵乘合计 `num_backward_flops = 268,435,456`（精确为前向的 **2 倍**）；下方汇总全网：前向 $2BN$ + 反向 $4BN$ = 总计 $6BN$ FLOPs，并注明该公式对短/常规上下文长度的 Transformer 同样是极佳近似。

将单层结论对全网所有 $L$ 层求和（仅第 1 层无需对原始输入数据 $X$ 求 `x.grad`，少掉 $2 B N_1$，在几十层深度的网络中占比 $< 1\%$ 可忽略），第一章的 $6ND$ 经验公式便得到了严丝合缝的第一性原理证明：

| 训练阶段 | 执行的核心矩阵乘法 | 单步总 FLOPs（批 Token 数为 $B$，总参数为 $N$） | 占单步总算力比例 |
| :--- | :--- | :--- | :--- |
| **前向传播（Forward）** | 每层计算激活 $H_\ell = H_{\ell-1} W_\ell$ | **$2 B N$** | **$1/3$（33.3%）** |
| **反向传播：激活梯度** | 每层回传误差信号 $G_{\ell-1} = G_\ell W_\ell^{\mathsf{T}}$ | **$2 B N$** | **$1/3$（33.3%）** |
| **反向传播：权重梯度** | 每层累积参数导数 $\nabla_{W_\ell} L = H_{\ell-1}^{\mathsf{T}} G_\ell$ | **$2 B N$** | **$1/3$（33.3%）** |
| **单步训练合计（1 Step）** | 前向（$2BN$）+ 反向（$4BN$） | **$6 B N$**（累乘全部训练步即为 **$6 N D$**） | **$100\%$** |

> [!warning] 补充推导：$C \approx 6ND$ 在超长上下文（Long Context）Transformer 中的失效边界！
> Percy 在幻灯片第 425 行特意加上了限定词 `for Transformers for short context lengths as well`，并在口述中指出：“一旦上下文长度 $S$ 变得非常长，就会冒出与 $S^2$ 成正比的额外计算量，不在 $6ND$ 统计之内！”
> 我们来精确算出这个**失效临界点**：设 $L$ 层标准 Transformer 隐藏维为 $d_{\text{model}}$，每层线性权重（QKV 投影 $3d^2$ + 输出投影 $d^2$ + 标准 FFN $8d^2$）共含约 $12 d_{\text{model}}^2$ 个参数，故总非词表参数 $N \approx 12 L d_{\text{model}}^2$。对单条长度为 $S$ 的序列（$S$ 个 Token）：
> - 全部线性层（参数矩阵乘）前向+反向 FLOPs 为：$6 N S \approx 72 L S d_{\text{model}}^2$；
> - 自注意力层中 **动态激活乘动态激活**（$Q K^{\mathsf{T}}$ 与 $\text{Attn} \cdot V$，**不含任何可学习参数**！）前向为 $2 \times 2 L S^2 d_{\text{model}} = 4 L S^2 d_{\text{model}}$，前向+反向（3 倍前向）合计 **$12 L S^2 d_{\text{model}}$**！
> - 将两项相比：
>   $$\frac{\text{FLOPs}_{\text{attention}}(S^2)}{\text{FLOPs}_{\text{linear}}(6NS)} = \frac{12 L S^2 d_{\text{model}}}{72 L S d_{\text{model}}^2} = \frac{S}{6\,d_{\text{model}}}$$
> 这条简洁至极的比值公式告诉我们：
> - 当训练常规上下文（如 LLaMA-3 70B 预训练前期 $S = 8192$，$d_{\text{model}} = 8192$）时，$\frac{S}{6 d_{\text{model}}} = \frac{1}{6} \approx 16.7\%$（加因果掩码只算下三角减半后仅占 **$8.3\%$**），$6ND$ 依然非常准确；
> - 一旦进入 **128K（$S = 131072$）甚至 1M 超长上下文训练**，注意力项将反超线性参数项 **数倍乃至数十倍**，此时直接套用 $6ND$ 会严重低估真实训练耗时！

### 6.3 从 AdaGrad 到 AdamW 优化器与余弦退火学习率调度

拿到所有参数的梯度 `.grad` 后，下一步由**优化器（Optimizer）**负责更新权重。Percy 从优化器家族的演进脉络切入：朴素随机梯度下降 **SGD**（无历史记忆）$\to$ **Momentum 动量法**（记忆梯度的指数移动平均，即**一阶矩**）与 **AdaGrad / RMSProp**（记忆梯度平方的累积或指数移动平均，即**二阶矩**，为高频大梯度方向自动缩小步长、为稀疏小梯度方向放大步长）$\to$ 集大成者 **Adam / AdamW**（同时维护一阶矩与二阶矩）。

为了展示 PyTorch `torch.optim.Optimizer` 基类的底层状态管理机制，Percy 现场手写了 2011 年提出的 **`AdaGrad`** 优化器（原片第 611–636 行）：

```python
from collections.abc import Iterable
import torch
import torch.nn as nn

class AdaGrad(torch.optim.Optimizer):
    """课堂现场手写示例：继承 PyTorch Optimizer 基类管理每参数历史状态 g2"""
    def __init__(self, params: Iterable[nn.Parameter], lr: float = 0.01):
        defaults = dict(lr=lr)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                # self.state 是以参数对象 p 为键的持久化字典，专门存放该参数专属的优化器状态张量！
                state = self.state[p]
                grad = p.grad

                # 取出或懒初始化与 p 同形状的历史梯度平方和张量 g2
                g2 = state.get("g2", torch.zeros_like(grad, dtype=torch.float32))
                g2.add_(grad.float().square())
                state["g2"] = g2

                # 按梯度平方和的平方根倒数自适应缩放更新步长
                p.sub_(lr * grad / (torch.sqrt(g2) + 1e-5).to(p.dtype))
```

**补充推导与完整工程实现：现代大模型工业标准 `AdamW` 更新步与余弦退火学习率调度**

AdaGrad 的缺陷在于 `g2` 单调递增永不遗忘，训练后期有效步长会衰减至零。现代大模型预训练（从 GPT-3、LLaMA-3 到 Qwen、DeepSeek）几乎清一色采用 **AdamW**（Loshchilov & Hutter, 2019，即**带解耦权重衰减的 Adam**）。设第 $t$ 步（**注意 $t$ 从 $1$ 开始计数！**）参数为 $\theta_{t-1}$、当前梯度为 $g_t = \nabla_\theta L_t(\theta_{t-1})$、当前步学习率为 $\eta_t$，AdamW 的完整四步数学更新方程为：

$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1 - \beta_1) g_t \\
v_t &= \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 \\
\hat{m}_t &= \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t} \\
\theta_t &= \theta_{t-1} - \eta_t \left( \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda \theta_{t-1} \right)
\end{aligned}
$$

式中各符号定义与大模型典型超参取值如下：
- $m_t, v_t$：分别为第 $t$ 步的一阶动量张量与二阶未中心化方差张量（均与参数 $\theta$ 同形状，初始 $m_0 = 0, v_0 = 0$，**以 FP32 存储，共占 `4 + 4 = 8 bytes/param`**）；
- $\beta_1, \beta_2 \in [0, 1)$：一阶与二阶指数移动平均衰减率（LLM 预训练主流取 $\beta_1 = 0.9, \beta_2 = 0.95$，相比视觉常用的 $0.999$ 能更快适应大模型的梯度尖峰变化）；
- $\hat{m}_t, \hat{v}_t$：**偏差修正（Bias Correction）**项——因为 $m_0, v_0$ 从全 0 启动，第 $t=1$ 步时 $m_1 = 0.1 g_1$ 严重偏向 0，除以 $1 - \beta_1^1 = 0.1$ 才能还原无偏估计 $\hat{m}_1 = g_1$；
- $\epsilon$：防止除零的数值稳定常数（通常取 $10^{-8}$）；
- $\lambda$：**解耦权重衰减系数（Weight Decay）**（通常取 $0.1$；注意**偏置项与 LayerNorm/RMSNorm 的一维缩放参数不施加权重衰减**，设 $\lambda = 0$）。

> [!important] 核心机制辨析：AdamW 的“解耦权重衰减”与传统 L2 正则化有何本质区别？
> 在传统带 L2 正则的 Adam 中，人们先把 $\lambda \theta_{t-1}$ 加进梯度 $g_t \leftarrow g_t + \lambda \theta_{t-1}$，导致正则项也被塞进了 $m_t$ 和 $v_t$，最终被 $\sqrt{\hat{v}_t}$ 除掉——结果历史梯度越大的参数受到的权重衰减反而越弱！而 **AdamW 将 $-\eta_t \lambda \theta_{t-1}$ 剥离到自适应梯度项 $\hat{m}_t / (\sqrt{\hat{v}_t}+\epsilon)$ 之外独立直接收缩权重**，让所有参数按统一比例 $\eta_t \lambda$ 向零衰减，在大模型泛化与训练稳定性上显著优于传统 L2 Adam。

与之配套，大模型预训练绝不会从头到尾固定同一个学习率 $\eta$，标准配置是 **线性预热 + 余弦退火调度（Linear Warmup + Cosine Annealing Schedule）**：在最初 $T_w$ 步内（此时 $v_t$ 统计尚不稳定）将学习率从 $0$ 线性爬升至峰值 $\eta_{\max}$；在 $T_w \le t \le T_c$ 期间按余弦曲线平滑退火至最低学习率 $\eta_{\min}$（常取 $0.1 \eta_{\max}$）；超过 $T_c$ 后恒定保持 $\eta_{\min}$：

$$
\eta_t = \begin{cases}
\dfrac{t}{T_w}\,\eta_{\max}, & 0 \le t < T_w \\[8pt]
\eta_{\min} + \dfrac{1}{2}\left(1 + \cos\!\left(\dfrac{t - T_w}{T_c - T_w}\pi\right)\right)(\eta_{\max} - \eta_{\min}), & T_w \le t \le T_c \\[8pt]
\eta_{\min}, & t > T_c
\end{cases}
$$

式中 $t$ 为当前迭代步数，$T_w$ 为预热步数（Warmup Steps），$T_c$ 为余弦退火总步数，$\eta_{\max}, \eta_{\min}$ 分别为峰值与保底学习率。下面给出可直接独立运行的 `AdamW` + 余弦学习率调度实现及第 1 步数值追踪核验：

```python
import math
import torch
import torch.nn as nn

def get_cosine_lr(t: int, lr_max: float, lr_min: float, warmup_steps: int, cosine_steps: int) -> float:
    """带线性预热的余弦退火学习率计算函数"""
    if t < warmup_steps:
        return (t / warmup_steps) * lr_max
    if t > cosine_steps:
        return lr_min
    progress = (t - warmup_steps) / (cosine_steps - warmup_steps)
    return lr_min + 0.5 * (1.0 + math.cos(math.pi * progress)) * (lr_max - lr_min)

class CustomAdamW(torch.optim.Optimizer):
    """从零实现的解耦权重衰减 AdamW 优化器（维护 FP32 一阶矩 m 与二阶矩 v）"""
    def __init__(self, params, lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.95),
                 eps: float = 1e-8, weight_decay: float = 0.1):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.float()
                state = self.state[p]

                # 首次步进时懒初始化步数计数器 t、FP32 一阶矩 m 与二阶矩 v
                if len(state) == 0:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p, dtype=torch.float32)
                    state["v"] = torch.zeros_like(p, dtype=torch.float32)

                state["t"] += 1
                t = state["t"]
                m, v = state["m"], state["v"]

                # 1. 更新一阶与二阶指数移动平均：m = b1*m + (1-b1)*g, v = b2*v + (1-b2)*g^2
                m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                # 2. 计算偏差修正后的步长因子（合并进 step_size 减少临时大张量分配！）
                bias_corr1 = 1.0 - (beta1 ** t)
                bias_corr2 = 1.0 - (beta2 ** t)
                step_size = lr / bias_corr1
                denom = (v.sqrt() / math.sqrt(bias_corr2)).add_(eps)

                # 3. 先执行解耦权重衰减 p *= (1 - lr * wd)，再执行自适应梯度步进
                p_fp32 = p.float()
                p_fp32.mul_(1.0 - lr * wd)
                p_fp32.addcdiv_(m, denom, value=-step_size)
                p.copy_(p_fp32.to(p.dtype))

# 单步精确手算追踪核验：设初始标量参数 p0 = 2.0，梯度 g1 = 0.5，lr = 0.1, betas=(0.9, 0.95), wd = 0.1, eps = 0
# 第 t=1 步：m1 = 0.1*0.5 = 0.05 -> m_hat = 0.05/0.1 = 0.5；v1 = 0.05*0.25 = 0.0125 -> v_hat = 0.25 -> sqrt(v_hat)=0.5
# 自适应方向 m_hat / sqrt(v_hat) = +1.0（注意第 1 步无论梯度幅值多大，非零方向步长恒为单位符号 ±1！）
# 更新后 p1 = 2.0 - 0.1 * (1.0 + 0.1 * 2.0) = 2.0 - 0.12 = 1.88！
p_test = nn.Parameter(torch.tensor([2.0]))
p_test.grad = torch.tensor([0.5])
opt = CustomAdamW([p_test], lr=0.1, betas=(0.9, 0.95), eps=1e-12, weight_decay=0.1)
opt.step()
assert abs(p_test.item() - 1.88) < 1e-6
```

### 6.4 训练显存四分法总账本、课堂现场勘误与激活显存缩放规律

至此，模型训练期间驻留在 GPU HBM 显存中的**四大住户**已全部登场亮相。让我们结合课堂第 644–662 行代码将它们汇总成完整的**显存四分法总账本（Four-Part Memory Ledger）**：

![课堂训练显存四分法代码清单与优化器FP32状态说明](assets/Lec02-PyTorch基础与训练资源核算/adagrad_optimizer_and_memory_ledger.png)

来源时间：[01:09:20–01:11:58](https://www.bilibili.com/video/BV1msTD6CE6j?p=2&t=4160) — 读图要点：将总显存拆解为 `Parameters`、`Activations`、`Gradients` 与 `Optimizer states` 四项之和；第 657–658 行点明优化器状态习惯采用 `fp32` 以保证多步幂次累加的数值稳定性（二阶矩占 4 B/param，Adam 存一阶+二阶矩共占 8 B/param）。

> [!warning] 勘误（课堂现场 Percy 亲自抓出的代码笔误！）
> 仔细看上图第 653 行与第 656 行代码：幻灯片上原先写成了 `gradient_memory = 2 * parameter_memory` 和 `optimizer_state_memory = 4 * parameter_memory`！在原片 `01:10:04` 处，Percy 讲到这两行时当场愣了一下并立即口头订正：**“抱歉，这里是个拼写错误（typo），后面乘的应该是参数个数 `num_parameters`（即 `D * D * L`），而不是 `parameter_memory`（否则就多乘了一遍 2）！”** 独立阅读截图时切勿照抄该笔误。

修正该笔误后，并补充解释 **“为什么优化器状态 $m, v$ 绝不能省成纯 BF16”**——Percy 在 `01:10:28` 解释道：在计算二阶矩 $v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$ 时，你首先要对本就微小的梯度**取平方**（例如梯度 $g_t = 10^{-4}$ 在 BF16 下很正常，但一平方变成 $g_t^2 = 10^{-8}$，再乘以 $(1-\beta_2) = 0.05$ 变成 $5 \times 10^{-10}$），接着还要在成千上万步的指数移动平均中与历史值相加，用 7 位尾数的 BF16 必然发生严重的精度坍塌与训练发散！同时 Percy 补充了一个微妙的系统洞察：**虽然优化器状态吃掉了海量的 HBM 显存容量（8 B/param），但它并不是训练速度的瓶颈**——因为优化器只在整个批次所有层的矩阵乘全部算完之后，在步末扫一遍参数做一次更新，相对前/反向海量的矩阵乘计算耗时占比极小；优化器显存的真正危害是**直接卡死了你能塞进 GPU 的最大模型尺寸**！

**延伸解释：从多层感知机到真实 Transformer 的前向激活显存缩放公式**

在课堂的 $L$ 层线性-ReLU 网络中，激活显存为 `2 * B * D * L`（或若同时保存线性预激活 $g_\ell$ 与 ReLU 输出 $h_\ell$ 则为 `4 * B * D * L` bytes）。而在**标准 $L$ 层稠密 Transformer**（批次大小 $B$、序列长度 $S$、隐藏维度 $d$、注意力头数 $H$，BF16 混合精度训练且**未开启 FlashAttention 时**）中，前向传播需要为反向求导保存的全部中间激活显存精确满足经典公式（Korthikanti et al., Megatron-LM 2022）：

$$
M_{\text{activations}} \approx L \cdot B \cdot S \cdot d \left(34 + \frac{5 H S}{d}\right)\text{ bytes}
$$

式中两项的物理意义极为清晰：
- 第一项 $34 L B S d$（与 $B \times S$ **线性成正比**）：每层需保存 QKV 输入、注意力投影输入、FFN 中间扩张层（如 $4d$ 维 GeLU/SwiGLU 前后激活）、LayerNorm 输入及 Dropout 掩码等十余份形状正比于 $(B, S, d)$ 的 BF16 张量。
- 第二项 $5 L B H S^2$（与序列长度 $S$ **平方成正比**）：显式物化（Materialize）了形状为 $(B, H, S, S)$ 的注意力分数矩阵与 Softmax 概率矩阵（若引入 **FlashAttention** 在片上 SRAM 分块重计算注意力矩阵，即可直接消去这一可怕的 $S^2$ 显存项，使激活显存严格退化为关于 $B \cdot S$ 的线性函数 $\approx 34 L B S d$ bytes！）。

举一例感受激活显存的威力：哪怕用了 FlashAttention 消去 $S^2$ 项，对 **70B 模型**（$L = 80, d = 8192$），仅仅跑 `B = 2` 条长度为 `S = 4096` 的序列，前向激活显存也要吃掉 $34 \times 80 \times 2 \times 4096 \times 8192 \approx \mathbf{182.5\text{ GB}}$——单靠激活一项就已经撑爆了两张 80GB H100！

### 6.5 显存破局双剑客：梯度累积（Gradient Accumulation）与激活检查点（$\sqrt{L}$ 重计算权衡）

当静态状态已经占去大半显存，而为了保证随机梯度估计方差足够小、达到稳定收敛所需的**临界批大小（Critical Batch Size，如数百万 Token）**又要求很大的全局批次 $B_{\text{global}}$ 时，激活显存立刻爆仓（OOM）。在课程尾声（`01:12:06–01:16:10`），Percy 传授了工业界几乎每个预训练脚本必开的两项无损省显存绝技：

#### 1. 梯度累积（Gradient Accumulation）：用串行时间换并行激活空间

核心观察：在数学上，对一个大批量 $B_{\text{global}} = 1024$ 求平均损失的梯度 $\nabla_\theta \left(\frac{1}{1024} \sum_{i=1}^{1024} \ell_i\right)$，完全恒等于将其拆成 $K = 4$ 个**微批次（Micro-batches，$b_{\text{micro}} = 256$）**，依次算出每个微批次的平均梯度再取平均：

$$
\nabla_\theta L_{\text{global}} = \frac{1}{K} \sum_{k=1}^{K} \nabla_\theta L_{\text{micro}}^{(k)}
$$

因为 PyTorch 的 `loss.backward()` 默认行为是**将新算出的梯度累加（`+=`）到现有的 `p.grad` 上**（这正是平时每步末尾必须手动调 `optimizer.zero_grad()` 的原因！），我们只需**连续跑 $K$ 个微批次的前向+反向传播而不清零梯度**。每跑完第 $k$ 个微批次的 `.backward()`，该微批次占用的前向计算图与激活张量就会**立即被自动释放回收**，随后第 $k+1$ 个微批次复用同一块激活显存！这样峰值激活显存直接缩小为原来的 **$1/K$**（由 $B_{\text{global}}$ 降为 $b_{\text{micro}}$），而最终调用 `optimizer.step()` 时的更新结果与一次性跑大批量**在数学上逐比特等价**（不含跨样本 BatchNorm 时）：

```python
grad_accum_steps = 4  # K = B_global // b_micro = 1024 // 256 = 4
optimizer.zero_grad(set_to_none=True)

for micro_step in range(grad_accum_steps):
    x_micro, y_micro = get_micro_batch(b_micro=256)
    # 极易踩坑警告：若损失函数默认按微批次求 mean，反向传播前必须除以 grad_accum_steps！
    # 否则 K 步累加后的梯度幅值会比真实平均梯度放大 K 倍，等价于学习率被暗中放大了 K 倍！
    loss = F.cross_entropy(model(x_micro), y_micro) / grad_accum_steps
    loss.backward()   # 梯度累加进 p.grad，同时释放当前微批次的前向激活显存！

optimizer.step()
optimizer.zero_grad(set_to_none=True)  # set_to_none=True 直接释放梯度张量指针而非填 0，更省显存与带宽
```

#### 2. 激活检查点（Activation Checkpointing / Gradient Checkpointing / Rematerialization）：用少量重计算换数倍深层激活空间

如果连 `b_micro = 1`（单条长序列，如 $S = 32768$）时 $L = 80$ 层的激活显存总和都装不下怎么办？Percy 先做了一个极其漂亮的对比：**为什么推理（Inference）时无论网络叠 10 层还是 1000 层，激活显存都只有 $O(1)$（只需存当前正在算的那 1 层，算完第 $\ell$ 层立刻扔掉第 $\ell-1$ 层），而训练（Training）时却必须存 $O(L)$ 层？** 因为反向传播从第 $L$ 层倒着往第 $1$ 层走，求第 $\ell$ 层权重梯度 $\nabla_{W_\ell} L = H_{\ell-1}^{\mathsf{T}} G_\ell$ 时必须用到第 $\ell-1$ 层的激活值！

**激活检查点（又称重物化 Rematerialization）**的核心哲学是**空间换时间的逆向运用（Tradeoff Compute for Memory）**：前向传播时**故意扔掉大部分中间激活张量**，仅在少数“检查点（Checkpoints）”层保留激活快照；等反向传播退到某一层发现缺激活值时，**从离它最近的前一个检查点出发，临时重新跑一小段局部前向传播把缺失的激活算出来（用完即扔）**！

![激活检查点在全存O(L)、全不存O(L^2)与每隔根号L层保存之间的最优渐近权衡](assets/Lec02-PyTorch基础与训练资源核算/activation_checkpointing_sqrt_l.png)

来源时间：[01:13:16–01:16:10](https://www.bilibili.com/video/BV1msTD6CE6j?p=2&t=4396) — 读图要点：展示了 9 层网络中“全存 `h1..h9`”、“全不存”与“仅存检查点 `h3, h6, h9`（每隔 $\sqrt{L}=3$ 层存一个）”三种策略的对比，以及各自的激活显存与额外重计算渐近复杂度。

Percy 先展示了最实用的工程落地写法——利用 `torch.utils.checkpoint.checkpoint` 包裹每个网络块（或每个 Transformer 层）：
```python
from torch.utils.checkpoint import checkpoint

class DeepNetworkCheckpointed(nn.Module):
    def __init__(self, dim: int, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([Block(dim) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            # 前向传播时仅保留进入该 Block 的输入边界 x，不保存内部线性预激活 g 等庞大中间张量！
            # 反向传播退到该 Block 时，自动由保存的 x 重新执行一次 layer(x) 恢复内部状态求导
            x = checkpoint(layer, x, use_reentrant=False)
        return x
```
仅在每个 Transformer 层边界设检查点（丢弃层内注意力与 FFN 的所有庞大中间张量），就能将 Transformer 激活显存从 $34 L B S d$ 骤降 **5 至 10 倍**（仅保留每层入口的 $2 L B S d$ bytes）！

如果我们连这 $L$ 个层边界激活都嫌多，还可以调整检查点稀疏度。对比上图第 787–789 行的三种理论渐近策略（以总深度 $L$ 层计）：
1. **策略 A（默认全存）**：保存全部 $L$ 层激活 $\implies$ 激活显存 **$O(L)$**，额外重计算 **0**（单步总算力 $6BN$）。
2. **策略 B（极端零保存，仅存初始输入 $x_0$）**：激活显存降至常数 **$O(1)$**，但反向求第 $L$ 层梯度要从 $x_0$ 重算 $L$ 层，退到第 $L-1$ 层又要从 $x_0$ 重算 $L-1$ 层……总重计算层数高达 $\sum_{\ell=1}^L \ell = \frac{L(L+1)}{2} = \mathbf{O(L^2)}$！对 80 层网络要重算三千多层，慢得完全不可接受。
3. **策略 C（次线性最优折中：每隔 $k = \sqrt{L}$ 层存一个检查点，如 $L=9$ 时仅存 `h3, h6, h9`）**：
   - 全局只存 $L / \sqrt{L} = \sqrt{L}$ 个检查点！

> [!note] 延伸辨析：彻底厘清 $\sqrt{L}$ 检查点策略下的重计算复杂度（单层回溯步数 vs 全网总 FLOPs！）
> 仔细看上图第 789 行幻灯片原文写着 `activation memory is O(sqrt(L)) and O(sqrt(L)) recomputation`。这里必须帮读者区分两种不同实现粒度下的数学含义，避免面试或推导时混淆：
> - **标准分段缓存重计算（Chen et al., 2016《Training Deep Nets with Sublinear Memory Cost》经典算法，工业界真实做法）**：当反向传播进入某一段长度为 $\sqrt{L}$ 的区间（例如从检查点 `h6` 负责算第 `7, 8, 9` 层）时，只需从 `h6` 出发往前重算一次 `h7, h8, h9` **并将这 $\sqrt{L}$ 个局部激活暂存在显存里**，待第 `9, 8, 7` 层依次反向求导完立即整段销毁！此时峰值激活显存为“$\sqrt{L}$ 个全局检查点 + 当前活跃段的 $\sqrt{L}$ 个临时激活 $= 2\sqrt{L} = \mathbf{O(\sqrt{L})}$”，而**每一层在整个反向传播中仅仅被额外重算了 1 次**！因此全网额外重计算总工作量仅为 **1 次完整前向传播 $O(L)$（即 $+2BN$ FLOPs）**，使单步总实际计算量从 **$6BN$ 变为 $8BN$（仅增加 $33\%$ 计算耗时）**！注意：算 MFU 时分子依然按算法必需的 $6BN$ 计，因此开启全量层间激活检查点会使实测 MFU 天然乘以约 $6/8 = 0.75$ 的上限折损。
> - **无段内缓存逐层回溯（幻灯片口述直觉）**：如果在段内也不暂存重算出的激活，每退一层都重新从最近检查点跑平均 $\frac{1}{2}\sqrt{L}$ 步，则**平均每层的重计算倍数为 $O(\sqrt{L})$**（全网总重计算层数为 $O(L\sqrt{L})$）。显然前一种分段缓存方案在不破坏 $O(\sqrt{L})$ 渐近显存的前提下严格更优！

### 6.6 可复现工程底座：随机种子、TB 级 `memmap` 异步加载、断点保存与完整训练循环

**延伸解释（融合 Datawhale `diy-llm` 与课堂完整 Executable Lecture 脚本）**：要把上述模型、优化器与省显存机制落地为生产级大模型预训练脚本，还必须补齐四块不可或缺的工程基石：

1. **全栈随机种子控制与可复现性（Reproducibility）**：
   参数初始化、数据批次随机采样、Dropout 掩码乃至 GPU 并行原子归约（Atomic Add）都会引入随机性。调试与消融实验时应在进程启动最开头统一锁死 Python、NumPy 与 PyTorch 种子：
   ```python
   import random
   import numpy as np
   import torch

   def seed_everything(seed: int = 42, deterministic_cuda: bool = False):
       random.seed(seed)
       np.random.seed(seed)
       torch.manual_seed(seed)
       torch.cuda.manual_seed_all(seed)
       if deterministic_cuda:
           # 开启严格确定性 CUDA 核函数（仅建议在对齐单步精度 Bug 时打开，正式训练开启会降低部分算子吞吐）
           torch.use_deterministic_algorithms(True)
           torch.backends.cudnn.deterministic = True
           torch.backends.cudnn.benchmark = False
   ```

2. **TB 级语料零内存膨胀加载（`np.memmap` + 锁页内存 `pin_memory` + DMA 异步传输）**：
   15T 个 Token（以 `uint16` 或 `uint32` 存放 ID）在磁盘上高达 **30TB–60TB**，绝不可能用 `np.load` 一次性读进几百 GB 的 CPU 内存。工业界标准做法是将分词后的 Token ID 序列存为**无头平坦二进制文件（`.bin`）**，通过操作系统的虚拟内存页映射 **`np.memmap(..., mode="r")`** 按需懒加载磁盘页；采样拼出 CPU 批次张量后，先调用 **`.pin_memory()` 将其锁定在不可换出的物理锁页内存中**，再调用 **`.to(device, non_blocking=True)`** 让 GPU 的 DMA（直接内存访问）引擎在后台经 PCIe 异步拉取下一批数据，与 GPU 当前批次的矩阵乘法完全并行重叠！
   > 注意：若数据是用 `np.save` 保存的带 128 字节魔数头的 `.npy` 文件，必须改用 `np.load("tokens.npy", mmap_mode="r")`，切忌直接对其调 `np.memmap`，否则会把文件头字节误读成前几十个脏 Token ID！

3. **断点续训检查点（Checkpointing `model` + `optimizer` + `step`）与实验监控（W&B）**：
   跑 144 天的千卡任务中途必然遭遇硬件故障。保存 Checkpoint 时**必须同时保存 `model.state_dict()`、`optimizer.state_dict()`（内含宝贵的 FP32 $m_t, v_t$ 历史状态）以及当前迭代步数 `step`**——若续训时只加载模型权重而把 AdamW 状态清零重启，历史二阶矩丢失会导致有效步长瞬间剧烈震荡甚至冲毁已训好的权重！同时在工程实践中通常接入 **Weights & Biases（`wandb`）** 实时记录 `train/loss`、`train/lr`、`perf/mfu` 与梯度范数（无外网集群可配置 `wandb.init(mode="offline")` 落盘本地，事后 `wandb sync` 同步）。

下面我们将全讲所有工程原语浓缩组装为一段**五脏俱全、遵循工业最佳实践的端到端混合精度预训练主循环模板**：

```python
import time
import numpy as np
import torch
import torch.nn.functional as F

def get_lm_batch(memmap_tokens: np.memmap, batch_size: int, seq_len: int, device: str):
    """从磁盘内存映射 Token 流中随机采样 (x, y) 因果语言建模批次并异步送入 GPU"""
    # 需采样 seq_len + 1 个连续 Token：前 seq_len 个为输入 x，右移 1 位为预测目标 y
    max_start = len(memmap_tokens) - seq_len
    starts = torch.randint(0, max_start, (batch_size,))
    chunk = np.stack([memmap_tokens[i : i + seq_len + 1].astype(np.int64) for i in starts])
    tensor_cpu = torch.from_numpy(chunk)

    if device.startswith("cuda"):
        tensor_cpu = tensor_cpu.pin_memory()
    tensor_gpu = tensor_cpu.to(device, non_blocking=True)
    return tensor_gpu[:, :-1], tensor_gpu[:, 1:]

def train_llm_loop(model, token_bin_path: str, num_params: int,
                   total_steps: int = 1000, micro_batch: int = 8, seq_len: int = 2048,
                   grad_accum_steps: int = 8, lr_max: float = 3e-4, device: str = "cuda"):
    """融合混合精度、余弦学习率、梯度累积、同步 MFU 监控与完整断点保存的标准训练循环"""
    tokens = np.memmap(token_bin_path, dtype=np.uint16, mode="r")
    optimizer = CustomAdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.1)
    tokens_per_step = micro_batch * seq_len * grad_accum_steps
    h100_peak_flops = 989.5e12

    for step in range(1, total_steps + 1):
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        # 1. 动态更新本步余弦退火学习率
        lr_t = get_cosine_lr(step, lr_max=lr_max, lr_min=0.1 * lr_max,
                             warmup_steps=100, cosine_steps=total_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr_t

        # 2. 微批次梯度累积 + BF16 自动混合精度前向与反向
        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(grad_accum_steps):
            x, y = get_lm_batch(tokens, micro_batch, seq_len, device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                logits = model(x)  # shape: (micro_batch, seq_len, vocab_size)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
                scaled_loss = loss / grad_accum_steps
            scaled_loss.backward()
            loss_accum += scaled_loss.item()

        # 3. 梯度裁剪防尖峰 + FP32 优化器步进
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # 4. 同步计时并实时核算单步 MFU（按 6 * tokens_per_step * num_params 模型必需算力计）
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        mfu = (6.0 * tokens_per_step * num_params / dt) / h100_peak_flops

        if step % 100 == 0:
            torch.save({
                "step": step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "loss": loss_accum,
            }, f"checkpoint_step_{step}.pt")
```

### 自测

请综合运用本章建立的 **$6ND$（含长上下文注意力修正）、AdamW 四分法显存账本与激活检查点/梯度累积机制**，独立核算以下真实工程场景：

某团队在 **单张 80GB H100 GPU**（按十进制 $80 \times 10^9\text{ bytes}$ 计）上微调一个 **3B（$3 \times 10^9$ 参数）** 的稠密 Transformer 模型（层数 $L = 32$，隐藏维度 $d = 3072$），采用**带 FP32 主权重的标准 BF16 混合精度 AdamW**（静态占 `16 bytes/param`），并已启用 FlashAttention（未开激活检查点时每层激活显存按 $34 B S d\text{ bytes}$ 估算；开启**每层边界激活检查点**后，每层仅需保留入口 BF16 激活张量，即每层激活显存降至 $2 B S d\text{ bytes}$）：
1. 静态状态（参数 + 梯度 + 主权重 + AdamW 状态）吃掉了多少 GB 显存？扣除另外 `4 GB` 的 CUDA 运行时与临时工作区预留后，还剩多少 GB 显存可供存放**前向激活值**？
2. 目标有效全局批大小为 $B_{\text{global}} = 16$ 条序列，序列长度 $S = 4096$（即每步处理 $65536$ 个 Token）：
   - 若**不开启**激活检查点、也不使用梯度累积（直接设微批次 $b = 16$），前向激活显存需要多少 GB？能否装进这张 H100？
   - 若希望**不开启激活检查点**（避免 $33\%$ 的重计算耗时折损，拿满算力速度），最少需要拆成多少步**梯度累积（$K = B_{\text{global}} / b$，$b$ 取 2 的整数次幂）**才能安全装进剩余显存？
   - 反之，若开启**每层边界激活检查点**且设微批次 $b = 8$（梯度累积 $K = 2$），此时激活显存占多少 GB？单步实际执行的硬件浮点运算量（含重计算）相比无检查点时增加了多少 FLOPs？

### 参考解答

1. **静态显存与可用激活预算核算**：
   - 静态显存（`16 B/param`）：
     $$M_{\text{static}} = 3 \times 10^9 \times 16\text{ bytes} = 48 \times 10^9\text{ bytes} = \mathbf{48.0\text{ GB}}$$
   - 扣除 `4 GB` 系统预留后，可供前向激活使用的最大显存预算为：
     $$M_{\text{act\_budget}} = 80.0 - 48.0 - 4.0 = \mathbf{28.0\text{ GB}}$$

2. **三种配置下的激活显存与重计算开销推演**：
   - **情形 A（无激活检查点 + 无梯度累积 $b = 16, S = 4096$）**：
     $$M_{\text{act}}(b=16) = 34 \times L \times b \times S \times d = 34 \times 32 \times 16 \times 4096 \times 3072 \approx 2.1904 \times 10^{11}\text{ bytes} \approx \mathbf{219.04\text{ GB}}$$
     高达 `219.04 GB` 的激活显存远超剩余的 `28.0 GB`（甚至接近静态显存的 4.6 倍！），必然当场 **OOM 崩溃**！
   - **情形 B（无激活检查点，纯靠梯度累积缩小微批次 $b$）**：
     单条序列（$b = 1$）在无检查点时的激活显存为 $\frac{219.04\text{ GB}}{16} = \mathbf{13.69\text{ GB}}$。
     要求 $13.69 \times b \le 28.0\text{ GB} \implies b \le 2.045$。取 2 的整数次幂最大可设微批次 **$b = 2$**（此时激活显存为 $2 \times 13.69 = \mathbf{27.38\text{ GB}} \le 28.0\text{ GB}$，若留更宽安全余量也可取 $b = 1$）。
     因此最少需要梯度累积步数 $K = \frac{16}{2} = \mathbf{8\text{ 步}}$（此时单微批次并行 Token 数仍有 $b \times S = 2 \times 4096 = 8192 \gg 345$，完全处于第五章导出的 H100 计算受限饱和区，且零重计算开销，是速度最优解！）。
   - **情形 C（开启每层边界激活检查点 + $b = 8, K = 2$）**：
     - 每层仅存入口 BF16 激活（$2 b S d$ bytes），总激活显存骤降 $17$ 倍至：
       $$M_{\text{act, ckpt}}(b=8) = 2 \times 32 \times 8 \times 4096 \times 3072 \approx 6.442 \times 10^9\text{ bytes} = \mathbf{6.44\text{ GB}} \ll 28.0\text{ GB}$$
       （哪怕直接跑 $b = 16$ 不做梯度累积也仅需 $12.88\text{ GB}$！）
     - **额外重计算 FLOPs**：每个全局更新步共处理 $D_{\text{step}} = 16 \times 4096 = 65536$ 个 Token。反向传播时每层需从层入口重跑一次本层前向（全网多做 1 次完整前向传播，即 $+2 N D_{\text{step}}$，忽略微小的注意力非线性占比）：
       $$\Delta \text{FLOPs}_{\text{recompute}} \approx 2 \times (3 \times 10^9) \times 65536 \approx \mathbf{3.932 \times 10^{14}\text{ FLOPs}}\ (\text{约 } 393.2\text{ TFLOPs})$$
       单步实际硬件执行总运算量从 $6 N D_{\text{step}} \approx 1.180\text{ PFLOPs}$ 上升至 $8 N D_{\text{step}} \approx 1.573\text{ PFLOPs}$（增加 $33.3\%$）。
   - **工程决策诊断**：对比情形 B 与情形 C 可见——当 `b = 2` 乘以 `S = 4096` 已经足以喂饱 GPU 算术强度拐点时，**优先用梯度累积（零重计算代价）比盲目开全量激活检查点（多花 33% 算力）要划算得多**；只有当 `b = 1` 依然爆显存，或跨卡流水线并行微批次受限时，才动用激活检查点救场！

### 本章小结

- **$6ND$ 与方差守恒闭环**：线性层初始化标准差须按 $O(1/\sqrt{d_{\text{in}}})$ 缩放（配合 `trunc_normal_` 截断长尾）以维持各层激活与梯度方差稳定；单层反向传播同时包含“求输入激活梯度”与“求权重参数梯度”两次矩阵乘法，计算量严格为前向的 2 倍，确立了单步 **$2BN + 4BN = 6BN$** 的总算力基准（在 $S \gtrsim 6 d_{\text{model}}$ 的超长上下文下需额外计入 $O(S^2)$ 注意力项）。
- **显存四分法与两大破局手段**：训练总显存 = 参数 + 梯度 + FP32 优化器状态（AdamW 静态共 `12–20 B/param`）+ 动态前向激活值（正比于 $L \cdot B \cdot S \cdot d$）。**梯度累积**通过微批次串行累加无损削减激活显存且不增加总 FLOPs（务必将微批次 loss 除以累积步数 $K$）；**激活检查点**通过重计算换取高达数倍乃至 $O(\sqrt{L})$ 的次线性激活显存压缩（代价是增加最多 1 次额外前向传播即 $+33\%$ FLOPs）。

---

## 总结与延伸

### 讲者收尾核心观点提炼

在课程最后两分钟（[01:16:12–01:17:12](https://www.bilibili.com/video/BV1msTD6CE6j?p=2&t=4572)），Percy Liang 对全讲 77 分钟的系统脉络做了高度凝练的五点收束（其中第 3 点他还现场严谨地把幻灯片上的 `# data points` 口头细化为单步训练时的 `batch size`）：
1. **万物归于张量**：模型参数、梯度、激活值、优化器状态与输入数据在底层全是张量，显存核算的起点永远是“元素个数 $\times$ 浮点精度字节宽度”。
2. **拥抱命名维度思维**：习惯用 `einops`（`einsum`、`reduce`、`rearrange`）思考和书写高维张量变换，彻底告别易错的位置索引与手动转置。
3. **单步训练 $6 B N$ 算力基准**：矩阵乘法主导深度学习计算，前向 $2BN$ 与反向 $4BN$ 共同构成了每步 $6 \times (\text{批数据点数}) \times (\text{参数量})$ 的 FLOPs 法则。
4. **用算术强度与 Roofline 诊断瓶颈**：大尺寸矩阵-矩阵乘法是计算受限（Compute-bound），而除此之外几乎所有逐元素操作、归约和矩阵-向量乘统统是内存带宽受限（Memory-bound）。
5. **用省显存技术解锁更大批大小**：梯度累积与激活检查点通过压缩动态激活峰值显存，不仅让大模型得以装进有限的 HBM，更使训练能够运行在稳定高效的更大有效批大小上。下一讲将由 Tatsunori Hashimoto（Tatsu）正式接棒，在这些底层原语之上构建现代 **Transformer 架构演进与训练细节**。

### 全讲知识体系结构化浓缩与跨阶段 Roofline 总览

将本讲从底层比特到集群天数的完整因果推导链浓缩为一幅全局依赖图：

```mermaid
flowchart TD
    A["底层物理张量: Metadata(shape/stride) + 1D Storage"] --> B["浮点编码权衡: FP32(4B) / BF16(2B) / FP8(1B) / NVFP4(0.5B)"]
    A --> C["命名维度原语: jaxtyping + einops (einsum / reduce / rearrange)"]
    B --> D["显存四分法总账本: 参数 + 梯度 + FP32优化器状态(12~20B/p) + 动态激活"]
    C --> E["矩阵乘法 2mnp 法则: 前向 2ND + 反向 4ND = 总工作量 6ND"]
    B --> F["硬件双上限: 稠密峰值算力 P_peak vs 显存带宽 BW (H100拐点 ~295 FLOP/B)"]
    E --> F
    F --> G["Roofline 瓶颈诊断 & 实测 MFU = (C_model / T_wall) / P_peak"]
    D --> H["显存破局工程: 混合精度AMP + 梯度累积(省B) + 激活检查点(省L, +33%算力)"]
    G --> I["集群级排期与容量决策: 1024×H100训70B/15T ≈ 144天"]
    H --> I
```

在此基础上，我们可以站在 **Roofline 统一视角** 下，一眼看透大模型生命周期三大阶段（预训练、推理预填充、推理解码）截然不同的系统性能特征：

| 运行阶段 | 输入数据形态 | 核心线性代数原语 | 算术强度 ($I_{\text{alg}}$) | 硬件瓶颈归属 | 核心系统优化方向 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **预训练 / 微调（Training）** | 大批次完整长序列 ($B \cdot S \gg 300$) | **大矩阵 × 大矩阵** + 反向双矩阵乘 | **高**（$> 300\text{ FLOP/B}$） | **Compute-bound**（穿插访存小算子） | BF16/FP8 Tensor Core、算子融合、梯度累积、激活检查点 |
| **推理预填充（Inference Prefill）** | 并行输入整段用户 Prompt ($S_{\text{prompt}}$ 较长) | **大矩阵 × 大矩阵**（仅前向 $2ND$） | **高** | **Compute-bound**（首字延迟 TTFT 受算力制约） | FlashAttention、FP8 计算量化、Chunked Prefill |
| **推理解码（Inference Decode）** | 自回归每步仅生成 **1 个新 Token**（小 $B$） | **向量（或窄矩阵）× 大权重矩阵** | **极低**（$\approx B \ll 295$） | **严重 Memory-bound**（算力大量闲置等搬权重） | 权重量化（INT4/NVFP4 省搬运字节）、Continuous Batching 凑大 $B$、投机采样 |

### 核心术语、公式与易混点速查表

| 术语 / 核心公式 | 首次解决的工程问题 | 高频易混对象与避坑指南 | 正文定位 |
| :--- | :--- | :--- | :--- |
| **步长寻址 $\text{offset} + \sum i_k s_k$** | 一维物理内存如何零拷贝表达多维转置与切片 | `transpose` 只换 `stride` 不搬数据（变非连续）；对非连续张量直接 `.view()` 必报错，`.contiguous()` 会翻倍分配显存 | `2.1` |
| **BF16 (`1+8+7`) vs FP16 (`1+5+10`)** | 消除半精度训练中 `1e-8` 梯度下溢归零与 `>65504` 上溢 `NaN` | BF16 虽免除了 Loss Scaling，但 7 位尾数在 $1.0$ 附近间距达 $7.8\times 10^{-3}$，不可直接原地累加微小更新，仍需 **FP32 主权重与优化器状态** | `2.2`–`2.3` |
| **NVFP4 (`E2M1`) + 分块缩放** | 仅用 4 bit（15 个离散值）实现超低精度推理与原生预训练 | 块共享缩放因子扩展了跨块全局范围，但**同块内相邻元素的相对跨度仍锁死在 4 bit 内**，易受块内离群值遮蔽 | `2.4` |
| **`einops.rearrange` `(h d)`** | 免除易错整数轴号，一行拆合多头特征维 | 圆括号 `(heads dim)` 严格按**左慢右快（行优先）**拆合，写成 `(dim heads)` 会跨通道交错搅乱特征 | `3.3` |
| **稠密峰值 $P_{\text{peak}}$ vs 白皮书峰值** | 准确锚定 GPU 真实理论天花板 | NVIDIA 白皮书大字 `1979 TFLOP/s` 含 **2:4 稀疏**，常规稠密训练必须**除以 2 取 `989.5 TFLOP/s`** | `1.2`, `4.1` |
| **同步计时 & $\text{MFU} = \frac{C_{\text{model}}/T}{P_{\text{peak}}}$** | 度量软硬件端到端真实有效算力利用率 | 计时前后漏写 `torch.cuda.synchronize()` 会测出异步发射假速度；MFU 分子**不含激活检查点重计算额外 FLOPs** | `4.3` |
| **算术强度 $I_{\text{alg}} = \frac{\text{FLOPs}}{\text{Bytes}}$** | 不跑代码直接判定算子受限于带宽还是算力 | H100 BF16 拐点约 **`295.4 FLOP/B`**；GeLU 比 ReLU 多算 20 倍但因 $5 \ll 295$ 两者独立耗时几乎相同 | `5.2`–`5.4` |
| **训练算力 $C \approx 6ND$** | 快速核算全网前向（$2ND$）+ 反向（$4ND$）总运算量 | 仅统计参数线性矩阵乘；当超长上下文 $S \gtrsim 6 d_{\text{model}}$ 时，$O(S^2)$ 注意力矩阵乘不可忽略 | `1.2`, `6.2` |
| **AdamW 静态显存 `12 / 16 / 18–20 B/p`** | 估算模型上卡所需的保底静态显存 | 课堂无主权重简化版为 `12 B/p`；纯 FP32 与含 FP32 主权重混合精度均为 **`16 B/p`**；加 FP32 梯度累加缓冲为 **`18–20 B/p`** | `1.3`, `6.4` |
| **梯度累积 vs 激活检查点** | 在有限 HBM 内跑起大有效 Batch Size 与深层长序列 | 梯度累积时微批次 `loss` 必须除以累积步数 $K$；每隔 $\sqrt{L}$ 层分段缓存检查点可将激活显存压至 $O(\sqrt{L})$，全网仅多花 1 次前向（$+33\%$ FLOPs） | `6.5` |

### 跨章综合实战思考题（附完整解答）

**综合设计题**：假设你要在 **64 张 80GB H100 SXM GPU**（共 8 台 8 卡节点，总显存 $64 \times 80 = 5120\text{ GB}$；单卡 BF16 稠密峰值 `989.5 TFLOP/s`，显存带宽 `3.35 TB/s`）上，使用 **1T（$10^{12}$）个 Token** 训练一个 **13B（$13 \times 10^9$ 参数，$L = 40$ 层，$d = 5120$）** 的稠密大模型。系统配置如下：
- 采用**含 FP32 主权重与 FP32 梯度累加缓冲**的混合精度 AdamW（`18 bytes/param`），通过纯数据并行（DDP，**每张卡都各自完整保存一份模型静态状态**，不做 ZeRO 状态切分），每张卡另需预留 `6 GB` 系统与通信缓冲区；
- 序列长度固定为 $S = 4096$，启用 FlashAttention；开启**每层边界激活检查点**（每层仅存入口 BF16 张量，激活显存为 $2 L b S d$ bytes，代价是反向传播完整重算 1 次前向，使实际硬件执行的浮点运算量变为 $8 N D$）；
- 优化算法要求全局有效批大小必须达到 **$B_{\text{global}} = 4,194,304\text{ Tokens/step}$（即全局每步 `1024` 条长度为 `4096` 的序列）**。

请完成以下全栈架构师核算：
1. **单卡显存可行性与微批次上限**：每张 H100 扣除静态状态与系统预留后，最多允许单卡微批次 $b$（取 2 的整数次幂，单位：条序列）设为多大？在此最大微批次 $b$ 下，64 张卡数据并行需要配合多少步**梯度累积 $K$** 才能凑够全局 `1024` 条序列？
2. **Roofline 饱和度校验**：在你选定的单卡微批次 $b$ 下，单次微批次并行的 Token 数为 $M = b \times S$。请计算主干方阵线性层 $X_{M \times d} W_{d \times d}$（BF16）的算术强度 $I_{\text{alg}}$，判断其是否跨过 H100 加速器拐点（`295.4 FLOP/B`）进入计算受限饱和区？
3. **重计算折损下的真实 MFU 与总工期预测**：假设除激活检查点重计算外，其余访存与跨机 DDP All-Reduce 通信使硬件对“实际执行的全部浮点运算（$8ND$）”达到了 `60%` 的硬件执行效率（Hardware FLOPs Utilization, $\text{HFU} = 0.60$）。请问按标准定义（分子只计 $6ND$）折算出的 **$\text{MFU}$** 是多少？跑完 `1T` Token 总共需要多少天？

**完整逐步解答**：
1. **单卡显存账本与梯度累积步数 $K$**：
   - DDP 模式下单卡静态显存：$13 \times 10^9 \times 18\text{ bytes} = 234 \times 10^9\text{ bytes}$？**停下检查！发现大坑！**
     **关键诊断**：单卡只有 `80 GB` 显存，而 `13B × 18 B/param = 234 GB` **已经达到单卡容量的近 3 倍**！如果使用完全不切分状态的朴素 DDP（每张卡复制完整 `234 GB` 静态状态），**哪怕 `b = 0` 连静态模型都根本装不进单张 80GB H100**！
     这立刻暴露了纯 DDP 的物理极限——对于 `13B` 模型，**必须至少在每个 8 卡节点内开启 ZeRO-3 / FSDP（分片数据并行）或张量并行**分摊这 `234 GB` 静态状态！
   - **修正为节点内 8 卡 FSDP 切分静态状态后继续核算**：`234 GB` 静态状态均摊到节点内 8 张卡上，每卡静态显存降至 $\frac{234}{8} = \mathbf{29.25\text{ GB}}$（若 64 卡全局切分则更低；按更保守的 8 卡节点内分片计），加上 `6 GB` 系统与 FSDP All-Gather 临时缓冲预留，单卡剩余可用激活显存为：
     $$M_{\text{act\_avail}} = 80.0 - 29.25 - 6.0 = \mathbf{44.75\text{ GB}}$$
   - 开启每层边界检查点后，单条序列（$b=1, S=4096, L=40, d=5120$）的激活显存仅为：
     $$M_{\text{act}}(b=1) = 2 \times 40 \times 1 \times 4096 \times 5120 \approx 1.6777 \times 10^9\text{ bytes} \approx \mathbf{1.68\text{ GB}}$$
   - 由 $1.6777 \times b \le 44.75\text{ GB} \implies b \le 26.67$，取 2 的整数次幂可得单卡最大微批次 **$b = 16$ 条序列**（占用激活显存 $26.84\text{ GB} \le 44.75\text{ GB}$）！
   - 此时 64 张卡单轮微批次共并行处理 $64 \times 16 = \mathbf{1024}$ 条序列——恰好一次性等于目标全局批大小 `1024` 条序列，所需梯度累积步数 **$K = 1$**（甚至由于激活空间充裕，我们还可以反过来选择**关闭激活检查点**：无检查点时 $b=1$ 占 $17 \times 1.6777 \approx 28.52\text{ GB} \le 44.75\text{ GB}$，可设 **$b = 1$、梯度累积 $K = 16$ 步**，从而白白省掉 33% 的重计算算力！）。

2. **Roofline 饱和度校验（以开启检查点 $b = 16$ 为例）**：
   - 单卡微批次总 Token 数 $M = b \times S = 16 \times 4096 = 65536$，隐藏维 $d = 5120$。
   - BF16 线性层 $X_{65536 \times 5120} W_{5120 \times 5120}$ 的算术强度为：
     $$I_{\text{alg}} = \frac{M \cdot d^2}{M d + d^2 + M d} = \frac{65536 \times 5120}{2 \times 65536 + 5120} \approx \mathbf{2463.8\text{ FLOP/byte}} \gg 295.37\text{ FLOP/byte}$$
     远超 H100 拐点 **8.3 倍**（即便取无检查点 $b=1, M=4096$ 时，$I_{\text{alg}} = \frac{4096 \times 5120}{8192 + 5120} \approx \mathbf{1575.4\text{ FLOP/B}} \gg 295.4$，同样深度处于 **Compute-bound 计算饱和区**）！

3. **折算 MFU 与训练总工期**：
   - 开启每层边界检查点时，硬件实际执行 $8ND$ 运算，硬件利用率 $\text{HFU} = \frac{8ND / T}{N_{\text{GPU}} P_{\text{peak}}} = 0.60$；按 MFU 严格定义（分子仅计模型最小必需的 $6ND$）：
     $$\text{MFU} = \frac{6ND / T}{N_{\text{GPU}} P_{\text{peak}}} = \frac{6}{8} \times \text{HFU} = 0.75 \times 0.60 = \mathbf{0.45\ (45\%)}$$
   - 模型逻辑总计算量：$C_{\text{model}} = 6 \times (13 \times 10^9) \times 10^{12} = 7.8 \times 10^{22}\text{ FLOPs}$；
   - 64 张 H100 在 $\text{MFU} = 0.45$ 下每日有效算力：
     $$C_{\text{day}} = 64 \times 989.5 \times 10^{12} \times 0.45 \times 86400 \approx 2.4622 \times 10^{21}\text{ FLOPs/day}$$
   - 预训练总耗时：$T_{\text{days}} = \frac{7.8 \times 10^{22}}{2.4622 \times 10^{21}} \approx \mathbf{31.7\text{ 天}}$。（若按第 1 问优化洞察关闭激活检查点改用 $b=1, K=16$ 梯度累积，消除重计算后 $\text{MFU}$ 直接恢复至 `0.60`，工期可进一步缩短至 **$23.8\text{ 天}$**，直接省下整整 8 天集群机时！）

### 拓展阅读与参考资料

- **低精度与混合精度奠基文献**：
  - Micikevicius et al. (2017), [*Mixed Precision Training*](https://arxiv.org/abs/1710.03740) — 确立 FP16/BF16 计算 + FP32 主权重与 Loss Scaling 的工业标准。
  - Micikevicius et al. (2022), [*FP8 Formats for Deep Learning*](https://arxiv.org/abs/2209.05433) — 标准化前向 `E4M3` 与反向 `E5M2` 双 FP8 体系。
  - DeepSeek-AI (2024/2025), [*DeepSeek-V3 Technical Report*](https://arxiv.org/abs/2412.19437) & [*DeepSeek-V3.2*](https://arxiv.org/abs/2512.02556) — 超大规模 MoE 细粒度分块 FP8 混合精度训练工程典范。
  - NVIDIA (2025/2026), [*Introducing NVFP4*](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) & [*Nemotron 3 Super Technical Report*](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Super-Technical-Report.pdf) — 4-bit 浮点分块缩放推理与原生预训练前沿。
- **张量编程、系统屋顶线与显存优化**：
  - Alex Rogozhnikov, [*Einops Official Tutorial*](https://einops.rocks/1-einops-basics/) & Patrick Kidger, [*Jaxtyping Documentation*](https://docs.kidger.site/jaxtyping/) — 维度命名式自文档化张量编程指南。
  - Google JAX Team, [*How to Scale Your Model (The Scaling Book) — Roofline & Transformer Math*](https://jax-ml.github.io/scaling-book/roofline/) — 课堂 Roofline 章节直接引用的权威开源系统教材。
  - Korthikanti et al. (2022), [*Reducing Activation Recomputation in Large Transformer Models*](https://arxiv.org/abs/2205.05198) & Chen et al. (2016), [*Training Deep Nets with Sublinear Memory Cost*](https://arxiv.org/abs/1604.06174) — Transformer 激活显存精确公式与 $O(\sqrt{L})$ 次线性激活检查点理论原典。
  - Loshchilov & Hutter (2019), [*Decoupled Weight Decay Regularization (AdamW)*](https://arxiv.org/abs/1711.05101) — 解耦权重衰减优化器原始论文。
