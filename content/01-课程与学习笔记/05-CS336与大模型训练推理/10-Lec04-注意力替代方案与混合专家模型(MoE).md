# CS336 第 4 讲：注意力高效变体、线性序列架构与混合专家模型（MoE）

- **课程系列**：斯坦福大学 CS336《从零开始构建大语言模型》（Spring 2026）
- **原视频信息**：
  - **主讲分 P（P4）**：斯坦福 CS336 Lecture 4 — *Attention Alternatives and Mixtures of Experts*（主讲：Tatsunori Hashimoto）｜[BV1msTD6CE6j?p=4](https://www.bilibili.com/video/BV1msTD6CE6j?p=4)｜时长 `01:26:20`（`5180.3s`）
  - **硬件感知专题分 P（P18）**：斯坦福 CS336 Guest Lecture — *Hardware-Aware Efficient Sequence & Inference Systems*（客座主讲：Dan Fu，UCSD / Together AI）｜[BV1msTD6CE6j?p=18](https://www.bilibili.com/video/BV1msTD6CE6j?p=18)｜时长 `01:11:43`（`4303.52s`）
  - **BV 号**：`BV1msTD6CE6j`
- **字幕与参考来源**：Bilibili `ai-zh` 时间轴字幕（经 1080P 原片英文幻灯片与公式逐帧校准）+ Datawhale `diy-llm` 第 5 章《混合专家模型》
- **生成日期**：2026-12-25
- **相对资源目录**：`assets/Lec04-注意力替代方案与混合专家模型`
- **课程导航**：上一讲：[Lec03-Transformer架构演进与训练细节](Lec03-Transformer架构演进与训练细节.md) ｜ 下一讲：[Lec05-GPU与TPU硬件架构及性能优化](Lec05-GPU与TPU硬件架构及性能优化.md)

![原视频封面](assets/Lec04-注意力替代方案与混合专家模型/cover.jpg)

## 导读：突破标准稠密 Transformer 的两条正交边界

在上一讲中，我们搭建了现代大语言模型的基准骨架：以 RMSNorm 预归一化、RoPE 旋转位置编码、SwiGLU 前馈网络与标准因果多头自注意力（Multi-Head Attention, MHA）为核心的稠密（Dense）Transformer。这套架构在数千词元（tokens）的短序列和百亿参数以内的规模下运转得极其稳健，但当现代工业界同时向两个极端推进时，标准稠密 Transformer 撞上了两堵坚硬的物理高墙：

1. **向百万级超长上下文推进时，注意力模块撞上 $O(L^2)$ 计算墙与 KV Cache 显存带宽墙**：在智能体（Agent）多轮编码、全仓库检索、长文档分析与长链推理（Chain-of-Thought）场景下，输入序列长度 $L$ 从早期的 `2K–4K` 飙升至 `128K–1M` 乃至千万级。全连接 Softmax 注意力不仅在预填充（Prefill）阶段产生随序列长度平方增长的计算开销，更在自回归解码（Decode）阶段要求每生成一个新词元都把全部历史键值缓存（KV Cache）从高带宽显存（HBM）搬运到计算核心。
2. **向万亿级知识容量推进时，稠密前馈网络（FFN）撞上单词元计算成本墙**：在稠密模型中，**总参数量**与**处理每个词元消耗的浮点运算次数（FLOPs）**被死死绑定（约 $2N_{\text{param}}$ FLOPs/token）。如果我们想要一个拥有 `671B` 参数知识容量的稠密模型，无论输入是一句简单的寒暄还是一道复杂的奥数题，每个词元都必须全量乘过全部 `671B` 权重，训练算力与在线推理延迟都将无法承受。

Tatsunori Hashimoto 在 P4 开篇指出，现代前沿大模型架构的演进，本质上就是对 Transformer 两大核心子层分别动刀：
- **改造 Attention 子层**（决定“当前词元如何高效读取历史上下文”）：沿着**键值缓存低秩/分组压缩**（MHA $\to$ MQA $\to$ GQA $\to$ DeepSeek MLA）、**动态稀疏筛选**（DeepSeek Sparse Attention, DSA）以及**次二次方线性序列建模**（Linear Attention $\to$ Mamba-2 $\to$ Gated DeltaNet 及混合架构）三条路径演进；
- **改造 FFN/MLP 子层**（决定“用哪些参数容量去加工当前词元的特征”）：通过**稀疏混合专家模型（Mixture of Experts, MoE）**引入条件计算（Conditional Computation），将总参数容量与单词元激活 FLOPs 彻底解耦。

与此同时，为什么许多在纸面上拥有 $O(L)$ 线性复杂度的序列模型，放到真实的 NVIDIA H100/B200 GPU 上反而跑不过 $O(L^2)$ 的 FlashAttention？为什么循环复用参数的架构一调大学习率就梯度爆炸？本讲进一步融合了 FlashAttention 与 H3 核心作者 Dan Fu 在 P18 客座讲座中的**硬件感知全栈视角**，从 GPU Tensor Core 算术强度、HBM-SRAM 带宽层级、跨算子融合巨核（Megakernels）以及状态空间谱半径稳定性判据出发，将“算法方程”与“硅片执行”彻底打通。

> [!note] 阅读本讲所需的最短先修知识回顾
> 即使你尚未观看前序讲次，只需掌握以下三个基础概念即可无障碍学完本讲：
> 1. **因果缩放点积注意力**：给定长度 $L$ 的序列查询 $Q \in \mathbb{R}^{L \times d_h}$、键 $K \in \mathbb{R}^{L \times d_h}$、值 $V \in \mathbb{R}^{L \times d_h}$，位置 $t$ 只能对 $s \le t$ 的历史位置计算内积相似度 $\frac{q_t^\top k_s}{\sqrt{d_h}}$，经 Softmax 归一化后对 $v_s$ 加权求和。
> 2. **自回归推理的键值缓存（KV Cache）**：生成第 $t+1$ 个词元时，历史位置 $1 \dots t$ 的键向量和值向量无需重复计算，直接缓存在显存中复用；每步只需算当前新词元的 $q_{t+1}, k_{t+1}, v_{t+1}$。
> 3. **GPU 存储层级基本直觉**：GPU 的计算单元（特别是专门算矩阵乘法的 Tensor Core）算力极强（H100 FP16 峰值近 `989 TFLOPs/s`），片上缓存（SRAM，每 SM 约百余 KB）极快但极小；片外高带宽显存（HBM，如 80GB）容量大但带宽相对算力慢得多（H100 约 `3.35 TB/s`）。**凡是不能凑成稠密分块矩阵乘法、或者频繁读写 HBM 的操作，实际墙钟时间都会严重受限于显存带宽。**

---

## 1. 长上下文双重瓶颈与注意力压缩演进：从 MHA、GQA 到 MLA 与稀疏注意力

### 1.1 长上下文扩展下的算力交叉点与推理二元瓶颈

为什么在 GPT-2、GPT-3 时代人们觉得前馈网络（FFN）才是算力大头，而到了 2024–2026 年注意力机制却成了头号瓶颈？让我们先算一笔精确的单层计算账。

对隐藏维度为 $d$、序列长度为 $L$、多头总维度满足 $H \cdot d_h = d$、SwiGLU 前馈网络中间维度为 $d_{ff} \approx \frac{8}{3}d$（或传统 FFN $4d$）的标准 Transformer 层，我们将单层前向传播的浮点运算量（1 次乘加计为 2 FLOPs）拆分为**词元逐位置线性变换（投影与 FFN）**和**跨位置序列交互（核心注意力）**两部分：

$$
\mathrm{FLOPs}_{\text{layer}}(L, d) \approx \underbrace{8 L d^2}_{\text{QKV与O线性投影}} + \underbrace{16 L d^2}_{\text{稠密FFN（以 } d_{ff}=4d \text{ 计）}} + \underbrace{4 L^2 d}_{\text{核心注意力 } QK^\top \text{ 与 } \mathrm{Attn}\cdot V}
$$

- $L$：输入上下文的词元序列长度（无量纲整数，现代长文本场景常在 $32{,}768 \sim 1{,}048{,}576$ 之间）；
- $d$：模型主隐藏层维度（如 `4096` 或 `8192`）；
- $8 L d^2$：$W^Q, W^K, W^V, W^O \in \mathbb{R}^{d \times d}$ 四个稠密投影矩阵作用于 $L$ 个词元的计算量（每个矩阵 $2 L d^2$ FLOPs）；
- $16 L d^2$：标准两层 FFN（上投影 $d \to 4d$ 与下投影 $4d \to d$）的计算量（若采用三矩阵 SwiGLU 且 $d_{ff}=\frac{8}{3}d$，同样约为 $16 L d^2$）；
- $4 L^2 d$：全部 $H$ 个头计算 $Q_i K_i^\top$（约 $2 L^2 d_h$，因果掩码下有效计算减半为 $L^2 d_h$，未掩码稠密块计 $2 L^2 d_h$）及注意力权重乘 $V_i$ 的核心注意力开销（因果注意力有效部分约 $2 L^2 d$，非因果约 $4 L^2 d$）。

比较线性项 $24 L d^2$ 与二次项 $2 L^2 d$（因果掩码有效计算）：两者的比值为 $\frac{2 L^2 d}{24 L d^2} = \frac{L}{12 d}$。当 $d = 4096$ 且 $L = 2048$ 时，核心注意力仅占线性与 FFN 算力的 $\frac{2048}{49152} \approx 4.2\%$，FFN 确实占绝对主导；但一旦上下文扩展到 $L = 131{,}072$（`128K`），注意力项就反超 FFN 达 $2.67$ 倍；若推进到 $L = 10^6$（`1M`），核心注意力开销将高达 FFN 的 **$20$ 倍以上**！

![LLM上下文窗口规模演进与Attention和FFN计算占比交叉图](assets/Lec04-注意力替代方案与混合专家模型/context_window_and_attn_cost.png)

来源时间：[00:01:47–00:02:49](https://www.bilibili.com/video/BV1msTD6CE6j?p=4&t=107) — 读图要点：左图以对数纵轴展示 2018–2025 年主流大模型上下文窗口从千级跃迁至百万/千万词元；右图直观呈现随序列长度（横轴）突破数千至上万词元后，橙色 Attention 计算量迅速压倒蓝色 Feed-forward 线性增长项。

更微妙的是，Dan Fu 在 P18 客座讲座中强调：当我们把训练好的模型投入真实线上推理服务（将电力转化为词元与智能）时，同一层注意力在**预填充（Prefill）**和**解码（Decode）**两个阶段呈现出截然相反的硬件瓶颈属性：

![推理引擎从请求到词元的生命周期及Prefill与Decode硬件瓶颈分野](assets/Lec04-注意力替代方案与混合专家模型/p18_request_prefill_decode_pipeline.png)

来源时间：[00:14:15–00:15:55](https://www.bilibili.com/video/BV1msTD6CE6j?p=18&t=855) — 读图要点：用户请求经分词（Tokenize）与调度（Schedule）后，先进入高度并行的算力受限（Compute-bound）预填充阶段处理完整提示词，随后转入逐词元循环的显存带宽受限（Memory-bandwidth-bound）解码阶段。

1. **预填充阶段（Prefill — Compute-bound，算力受限）**：用户一次性发来例如 Cursor 代码库中的 `32,000` 个提示词元，模型可以像训练前向传播一样把所有词元拼成大矩阵并行送入 Tensor Core。此时瓶颈在于核心注意力的 $O(L^2 d)$ 浮点运算量，决定用户体验指标中的**首字延迟（Time To First Token, TTFT）**。
2. **自回归解码阶段（Decode — Memory-bandwidth-bound，显存带宽受限）**：生成回复时只能每次吐出 1 个词元（或投机解码的 3–4 个词元），再把新词元喂回模型。每生成 1 个词元，当前查询只是长度为 1 的行向量 $q_t \in \mathbb{R}^{1 \times d}$，计算量极小（对历史 $L$ 个词元做内积仅 $O(L d)$ FLOPs），但 GPU 却必须把**整个模型的权重**外加**长达 $L$ 的全部历史 KV Cache** 从慢速 HBM 完整读取一遍！此时庞大的 GPU 退化成了“昂贵的显存搬运工”，显存容量上限限制了并发批大小（Batch Size），显存带宽决定了**词元间生成延迟（Time Between Tokens, TBT）**。

> [!important] 长上下文架构设计的双重考核标准
> 任何改进标准注意力的架构方案，都必须同时回答两个问题：
> 1. **在训练与 Prefill 阶段**：能否削减 $O(L^2)$ 的计算复杂度，或者大幅改善常数因子以吃满 GPU Tensor Core？
> 2. **在自回归 Decode 阶段**：能否压缩甚至消除随序列长度 $L$ 线性膨胀的 **KV Cache 显存占用与 HBM 读取流量**，同时不丢失长距离精确信息检索能力？

### 1.2 基础工程工具箱：局部-全局混合注意力与 FlashAttention 常数因子优化

在彻底推翻 Softmax 注意力之前，工业界首先用两把“基础但极其锋利的工具”将标准 Transformer 的上下文推到了数万至十余万级别：

**第一把工具（架构微调）：局部滑动窗口 + 稀疏全局注意力交替（Local + Global Interleaved Attention）。**
既然全序列两两交互代价太高，我们可以限制大多数层只看当前位置往前固定窗口大小 $W$（如 $W = 4096$）以内的邻居——即**滑动窗口注意力（Sliding Window Attention, SWA）**，单层计算量从 $O(L^2 d)$ 降至 $O(L W d)$，该层解码时的 KV Cache 也只需保留最近 $W$ 个词元（环形缓冲区覆盖旧词元）。为了防止跨窗口的全局信息断链，每隔若干层（例如 P4 讲师举例的 **7 层局部注意力配 1 层全局全注意力**，如 Gemma-2 / Gemma-3、GPT-OSS 等模型设计）穿插一层全局全注意力来汇总全篇上下文。

**第二把工具（系统工程）：FlashAttention 的片上 SRAM 分块与在线 Softmax。**
Tatsunori Hashimoto 在课上特别提醒受过传统理论计算机科学训练的同学：**不要迷信渐近大 $O$ 符号而低估常数因子（Constant Factors）的威力**。朴素 PyTorch 实现注意力时，会先算出完整的 $L \times L$ 注意力分数矩阵写回 HBM，再读出来做 Softmax 写回 HBM，最后再读出来乘 $V$——三次巨量 HBM 往返不仅让 GPU 大部分时间在等内存，而且当 $L = 16\text{K}$ 时光一张注意力矩阵就触发显存溢出（OOM）。

FlashAttention 在数学输出**逐比特等价于精确标准注意力**（无任何近似损失）的前提下，通过分块（Tiling）将 $Q, K, V$ 切成能塞进片上高速 SRAM 的小块，利用在线归一化（Online Softmax，实时维护局部最大值与指数和校正因子）在 SRAM 内部一次性算完注意力输出，**从不在 HBM 中物化 $L \times L$ 中间矩阵**，将注意力的 HBM 访存复杂度从 $O(L^2 + Ld)$ 降至 $O(Ld)$（详细分块内核推导将在第 6 讲系统优化中展开）。

![局部与全局交替注意力模式及FlashAttention在A100上的实测加速比](assets/Lec04-注意力替代方案与混合专家模型/local_global_and_flashattention.png)

来源时间：[00:03:06–00:04:50](https://www.bilibili.com/video/BV1msTD6CE6j?p=4&t=186) — 读图要点：左图展示稀疏/滑动窗口注意力模式及多局部层穿插单全局层的堆叠方式；右图在 A100 80GB SXM4 上对比注意力前反向吞吐量，朴素 PyTorch（蓝柱）仅跑出 `30–45 TFLOPs/s` 且在 `8K–16K` 直接 OOM，而 FlashAttention-2（紫柱）飙升至 `171–176 TFLOPs/s`，既避免了 OOM 又获得 3–4 倍真实加速。

然而，FlashAttention 改变的终究是 HBM 读写与常数因子：
1. 它的浮点运算总量依然严格是 $O(L^2 d)$，面对百万乃至五千万词元（50M tokens）时二次方算力墙依然不可逾越；
2. 它优化的是注意力矩阵计算本身，**丝毫没有减少自回归解码阶段必须驻留在 HBM 中的历史 KV Cache 体积**。要攻克解码期的显存容量与带宽墙，我们必须直接向 KV Cache 的表示维度开刀。

### 1.3 KV Cache 显存墙与注意力头压缩演进：MHA → MQA → GQA → DeepSeek MLA

#### 1.3.1 补充推导：从 MHA、MQA 到 GQA 的键值共享压缩账本

（*注：本小节前半部分为衔接第 3 讲注意力头变体的补充推导，旨在建立统一的显存带宽量化基准，进而严丝合缝地推导出 P4 后半段重点讲授的 DeepSeek MLA 低秩压缩机制。*）

为什么 KV Cache 会吃光整台多卡服务器的显存？让我们写出一个有 $L_{\text{layers}}$ 层、每层 $H$ 个查询头、单头维度 $d_h$、采用每个数值占 $b$ 字节（BF16/FP16 下 $b = 2$，FP8 下 $b = 1$）的标准 **多头注意力（Multi-Head Attention, MHA）** 模型，在批大小 $B$、上下文长度 $L$ 时占用的 KV Cache 字节总数：

$$
\mathrm{Mem}_{\text{KV}}^{\text{MHA}} = 2 \cdot b \cdot B \cdot L \cdot L_{\text{layers}} \cdot H \cdot d_h
$$

- 开头的因子 $2$：分别对应键（Key）和值（Value）两组缓存张量；
- $b$：单个标量元素的存储字节数（BF16 为 `2 bytes`）；
- $B, L$：并发请求的批大小与每个请求的序列词元长度；
- $L_{\text{layers}}$：Transformer 总层数；
- $H, d_h$：每层注意力头数与单头特征维度（标准设定下 $H \cdot d_h = d$）。

不妨代入一个 `70B` 级别模型的典型超参数（$L_{\text{layers}} = 80, H = 64, d_h = 128, b = 2$ bytes）：若采用标准 MHA，**仅仅 1 个词元**跨 80 层的 KV Cache 就高达 $2 \times 2 \times 80 \times 64 \times 128 = 2{,}621{,}440\text{ bytes} = 2.5\text{ MB}$！如果我们要服务 $B = 32$ 个并发编码会话、每个会话上下文 $L = 128\text{K}$（$131{,}072$ tokens），那么光 KV Cache 就需要：
$32 \times 131{,}072 \times 2.5\text{ MB} = 10{,}485{,}760\text{ MB} = \mathbf{10\text{ TB}}$ 显存——相当于 **128 张 80GB H100 GPU 啥权重都不放、全拿来存 KV Cache 才刚刚够**！

为了砍掉这笔庞大的存储与带宽开销，工业界先后走过了三代演进，最终在 DeepSeek-V2/V3 的 **多头潜在注意力（Multi-head Latent Attention, MLA）** 上实现了质的飞跃：

![补充示意图：MHA、MQA、GQA 与 DeepSeek MLA 的键值缓存压缩与矩阵吸收机制对比](assets/Lec04-注意力替代方案与混合专家模型/mha_gqa_mla_comparison.svg)

1. **多查询注意力（Multi-Query Attention, MQA，Shazeer 2019）**：保留全部 $H$ 个独立的查询头 $Q_1 \dots Q_H$，但让所有查询头**共享唯一的一组键值头** $(K_{\text{shared}}, V_{\text{shared}})$。单词元每层缓存元素数直接从 $2 H d_h$ 骤降至 $2 d_h$（压缩为原来的 $1/H$，上例中直降 64 倍！）。但代价是所有查询头被迫在同一个 $d_h$ 维的键值子空间中检索信息，模型容量与下游任务精度往往出现可观退化。
2. **分组查询注意力（Grouped-Query Attention, GQA，Ainslie et al. 2023）**：在 MHA 与 MQA 之间取工程折中——将 $H$ 个查询头均分为 $G$ 个组（$1 < G < H$，典型如 Llama-3 70B 取 $H=64, G=8$），每组内的 $H/G$ 个查询头共享一组键值头。单词元每层缓存元素数降为 $2 G d_h$（压缩为原来的 $G/H$，如 $8/64 = 1/8$），且 $G=8$ 恰好方便在 8 卡张量并行（Tensor Parallelism）时每张 GPU 分摊 1 组 KV 头而无需跨卡复制。因此 GQA 成为了 Llama-3、Qwen2.5 等稠密模型的标配。

#### 1.3.2 DeepSeek MLA（多头潜在注意力）：低秩联合压缩、矩阵吸收与解耦 RoPE

能否既拥有**媲美甚至超越标准 MHA 的多头独立键值表达能力**，又把 KV Cache 压缩到**比 GQA 还小得多（接近 MQA 级别）**？Tatsunori Hashimoto 在 P4 压轴部分深入剖析了 DeepSeek-V2 与 DeepSeek-V3 给出的惊艳解法——**MLA（Multi-head Latent Attention）**。

![DeepSeek MLA多头潜在注意力整体架构与缓存边界图](assets/Lec04-注意力替代方案与混合专家模型/deepseek_mla_architecture_diagram.png)

来源时间：[01:23:55–01:24:32](https://www.bilibili.com/video/BV1msTD6CE6j?p=4&t=5035) — 读图要点：输入隐藏向量 $h_t$ 不再直接投影出庞大的各头 $K, V$，而是先压缩为低维潜在向量 $c_t^{KV}$；注意图中右上角灰色阴影框标注“Cached During Inference”，推理期间真正需要写入 HBM 缓存的只有低维潜向量 $c_t^{KV}$ 与极小的旋转位置键 $k_t^R$。

MLA 的核心洞见分三步层层递进，每一步都解决了上一步留下的致命数学障碍：

**第一步：键值联合低秩压缩（Low-Rank KV Joint Compression）。**
在暂时忽略 RoPE 位置编码时，MLA 先用下投影矩阵将 $t$ 时刻输入隐藏向量 $h_t \in \mathbb{R}^d$ 压缩为一个维度远小于 $H d_h$ 的**键值潜在向量（Latent Vector）** $c_t^{KV} \in \mathbb{R}^{d_c}$（例如 DeepSeek-V3 中 $H=128, d_h=128 \implies H d_h = 16{,}384$，而潜在维度仅取 $d_c = 512$！），再通过两个上投影矩阵恢复出所有 $H$ 个头的内容键 $k_t^C$ 和内容值 $v_t^C$：

$$
c_t^{KV} = W^{DKV} h_t, \qquad k_{t,i}^C = W_i^{UK} c_t^{KV}, \qquad v_{t,i}^C = W_i^{UV} c_t^{KV}
$$

- $h_t \in \mathbb{R}^{d}$：位置 $t$ 进入注意力层的隐藏状态列向量（DeepSeek-V3 中 $d = 7168$）；
- $W^{DKV} \in \mathbb{R}^{d_c \times d}$：键值联合下投影（Down-projection）矩阵，$d_c \ll H d_h$ 为潜在压缩维度；
- $c_t^{KV} \in \mathbb{R}^{d_c}$：位置 $t$ 的低维键值潜在表示；
- $W_i^{UK} \in \mathbb{R}^{d_h \times d_c}$、$W_i^{UV} \in \mathbb{R}^{d_v \times d_c}$：第 $i$ 个注意力头（$i = 1 \dots H$）各自独立的键上投影（Up-projection）与值上投影矩阵（同样地，为节省**训练期激活显存**，MLA 对查询也做了低秩压缩 $c_t^Q = W^{DQ} h_t, q_{t,i}^C = W_i^{UQ} c_t^Q$，但这不影响推理 KV Cache）。

**第二步：推理期矩阵吸收（Matrix Absorption）——连解压 $K, V$ 的开销都省掉！**
初学者看到上式会产生一个疑问：“哪怕我只缓存了 512 维的 $c_s^{KV}$，每步解码算注意力时，难道不需要把所有历史时刻 $s=1\dots t$ 的 $c_s^{KV}$ 都乘一遍 $W_i^{UK}$ 和 $W_i^{UV}$ 重新展开成 `16,384` 维的大张量吗？那计算和片上显存岂不是又爆了？”

答案是**完全不需要展开**！因为线性变换满足结合律，对于第 $i$ 个注意力头，位置 $t$ 的查询 $q_{t,i}^C = W_i^Q h_t$（此处合并记查询投影为 $W_i^Q \in \mathbb{R}^{d_h \times d}$）与历史位置 $s$ 的键 $k_{s,i}^C = W_i^{UK} c_s^{KV}$ 的注意力点积可以恒等变形为：

$$
(q_{t,i}^C)^\top k_{s,i}^C = (W_i^Q h_t)^\top (W_i^{UK} c_s^{KV}) = h_t^\top \underbrace{\bigl((W_i^Q)^\top W_i^{UK}\bigr)}_{\text{合并为等效查询投影 } \tilde{W}_i^Q \in \mathbb{R}^{d \times d_c}} c_s^{KV} = (\tilde{q}_{t,i})^\top c_s^{KV}
$$

- $\tilde{W}_i^Q = (W_i^Q)^\top W_i^{UK} \in \mathbb{R}^{d \times d_c}$：在推理部署前即可静态预乘好的吸收后查询矩阵；
- $\tilde{q}_{t,i} = (\tilde{W}_i^Q)^\top h_t \in \mathbb{R}^{d_c}$：当前这 **1 个** 解码词元在第 $i$ 头投影到 $d_c$ 维潜在空间的吸收查询向量。

同理，注意力权重 $\alpha_{t,s}^{(i)}$ 对值向量加权求和再经过输出投影 $W_i^O \in \mathbb{R}^{d \times d_v}$ 时，$u_t = \sum_{i=1}^H W_i^O \sum_{s \le t} \alpha_{t,s}^{(i)} (W_i^{UV} c_s^{KV}) = \sum_{i=1}^H (W_i^O W_i^{UV}) \sum_{s \le t} \alpha_{t,s}^{(i)} c_s^{KV}$，因此 $W_i^{UV}$ 也直接被吸收进输出投影 $\tilde{W}_i^O = W_i^O W_i^{UV} \in \mathbb{R}^{d \times d_c}$ 中！解码阶段所有头在潜在空间中全部共享读取**同一份** $c_s^{KV} \in \mathbb{R}^{d_c}$！

**第三步：为什么 RoPE 会打碎矩阵吸收？以及“解耦 RoPE（Decoupled RoPE）”的破局之道。**
正当一切看似完美时，P4 讲师在第二张 MLA 幻灯片底部用醒目的红色公式点出了最大的暗礁——**旋转位置编码（RoPE）与矩阵吸收水火不容**！

![DeepSeek MLA潜在向量投影方程与RoPE矩阵吸收冲突推导](assets/Lec04-注意力替代方案与混合专家模型/deepseek_mla_latent_kv_and_rope.png)

来源时间：[01:24:32–01:25:00](https://www.bilibili.com/video/BV1msTD6CE6j?p=4&t=5072) — 读图要点：幻灯片下方红色高亮对比了无 RoPE 与加 RoPE 的内积展开式——无 RoPE 时 $W^Q W^{UK}$（按行向量记法）可预先静态合并；一旦对 $Q, K$ 分别施加与位置相关的旋转矩阵 $R_q, R_k$，中间夹入了随相对距离 $(q-k)$ 动态变化的旋转矩阵 $R_q R_k^\top$，导致 $W^Q$ 与 $W^{UK}$ 无法预先相乘合并。

让我们把幻灯片底部的这一步代数阻碍彻底写透（与上文一致采用列向量记法）：如果我们直接对解压后的查询 $q_{t,i}^C = W_i^Q h_t$ 和键 $k_{s,i}^C = W_i^{UK} c_s^{KV}$ 分别左乘位置 $t$ 和位置 $s$ 的正交旋转矩阵 $\mathcal{R}_t, \mathcal{R}_s \in \mathbb{R}^{d_h \times d_h}$（满足旋转群性质 $\mathcal{R}_t^\top \mathcal{R}_s = \mathcal{R}_{s-t}$），那么两者的内积变为：

$$
(\mathcal{R}_t W_i^Q h_t)^\top (\mathcal{R}_s W_i^{UK} c_s^{KV}) = h_t^\top \bigl((W_i^Q)^\top \underbrace{\mathcal{R}_t^\top \mathcal{R}_s}_{=\mathcal{R}_{s-t}} W_i^{UK}\bigr) c_s^{KV}
$$

- $\mathcal{R}_t, \mathcal{R}_s \in \mathbb{R}^{d_h \times d_h}$：分别作用于查询位置 $t$ 和历史键位置 $s$ 的块对角二维旋转位置矩阵；
- $\mathcal{R}_{s-t} \in \mathbb{R}^{d_h \times d_h}$：依赖于查询与历史键**相对位置差 $(s-t)$** 的正交旋转矩阵。

看清致命问题了吗？中间夹着的 $\mathcal{R}_{s-t}$ 对于每一个历史词元 $s = 1, 2, \dots, t$ 都是**不同的矩阵**！由于矩阵乘法不满足交换律，$\mathcal{R}_{s-t}$ 像一堵墙把 $(W_i^Q)^\top$ 和 $W_i^{UK}$ 隔在两边，你根本无法静态预算出一个与历史位置 $s$ 无关的吸收矩阵 $\tilde{W}_i^Q$；如果强行在推理时对每个历史位置 $s$ 实时重算 $(W_i^Q)^\top \mathcal{R}_{s-t} W_i^{UK}$，计算量立刻退化回解压全部 KV 的灾难状态！

> [!important] DeepSeek 解耦 RoPE（Decoupled RoPE）的核心巧思
> 既然“内容矩阵吸收”容不下旋转矩阵，而注意力又必须感知相对位置，DeepSeek 采取了**把“不带位置的内容通道”与“专门携带 RoPE 的小维度位置通道”彻底拆开拼接**的策略：
> 1. **内容通道（不加 RoPE，走矩阵吸收）**：维度 $d_c$（如 `512`），严格保持 $(q_{t,i}^C)^\top k_{s,i}^C = (\tilde{q}_{t,i})^\top c_s^{KV}$；
> 2. **位置通道（加 RoPE，全头共享单组小键，类似 MQA）**：额外为每个头投影出极小维度 $d_R$（如 $d_R = 64 = d_h / 2$）的位置查询 $q_{t,i}^R = \mathcal{R}_t W_i^{QR} c_t^Q \in \mathbb{R}^{d_R}$，同时为当前词元生成**所有头共享的唯一一个位置键** $k_t^R = \mathcal{R}_t W^{KR} h_t \in \mathbb{R}^{d_R}$；
> 3. **最终注意力打分**：直接把两条通道的内积相加，即把最终查询拼为 $[q_{t,i}^C; q_{t,i}^R]$、最终键拼为 $[k_{s,i}^C; k_s^R]$：
>    $$\mathrm{Score}_{t,s}^{(i)} = \frac{\overbrace{(\tilde{q}_{t,i})^\top c_s^{KV}}^{\text{内容匹配（矩阵吸收，无 RoPE）}} + \overbrace{(q_{t,i}^R)^\top k_s^R}^{\text{相对位置匹配（共享单头 RoPE）}}}{\sqrt{d_h + d_R}}$$
> 如此一来，每个历史词元每层在 HBM 中只需缓存 $[c_s^{KV}; k_s^R]$ 共 **$d_c + d_R$ 个浮点数**！

让我们用一个**补充数值算例**直观检验 MLA 的惊人威力：
- **DeepSeek-V3 真实配置**：注意力头数 $H = 128$，内容头维度 $d_h = 128$，潜在压缩维度 $d_c = 512$，解耦 RoPE 维度 $d_R = 64$。
  - 若使用标准 **MHA**：每层每 token 需缓存 $2 \times 128 \times 128 = \mathbf{32{,}768}$ 个元素；
  - 若使用 8 组 **GQA**（$G = 8$）：每层每 token 需缓存 $2 \times 8 \times 128 = \mathbf{2{,}048}$ 个元素；
  - 使用 **DeepSeek MLA**：每层每 token 仅需缓存 $d_c + d_R = 512 + 64 = \mathbf{576}$ 个元素（相当于仅 $2.25$ 组 GQA 头，比标准 MHA **压缩了 $98.2\%$（缩小至 $1/56.9$）**，比 8 组 GQA 还进一步**缩小了 $71.9\%$**！），同时每个头依然拥有各自独立的 $W_i^{UK}, W_i^{UV}$ 参数空间，下游困惑度甚至显著优于标准 MHA！

#### 1.3.3 生产推理系统中的 KV Cache 前缀共享与三级存储卸载（Dan Fu 视角）

即便有了 GQA 或 MLA 的架构级压缩，当线上推理平台每天服务数万亿词元、成千上万个多轮 Agent 对话并发在线时，GPU HBM 终究会被填满。Dan Fu 在 P18 中展示了现代生产级推理引擎如何像经典操作系统虚拟内存（OS Paging）一样管理全集群的 KV Cache：

![生产推理引擎中的KV Cache三级存储卸载、LRU预取与跨节点RDMA共享](assets/Lec04-注意力替代方案与混合专家模型/p18_kv_cache_hierarchy_offload.png)

来源时间：[00:26:00–00:28:55](https://www.bilibili.com/video/BV1msTD6CE6j?p=18&t=1560) — 读图要点：左侧构建了与操作系统虚拟内存如出一辙的三级存储金字塔——GPU HBM（热块 Hot Blocks）$\leftrightarrow$ 锁页 CPU 内存（温块 Warm Blocks）$\leftrightarrow$ NVMe SSD 磁盘（冷块 Cold Blocks），通过 LRU 驱逐（evict）与提前预取（prefetch）流转；右侧通过基数树（Radix Tree）前缀匹配与跨节点 RDMA 共享避免重复计算系统提示词与多轮历史。

- **基数树前缀共享（Radix Tree Prefix Sharing）**：成千上万用户的系统提示词（System Prompt）、共享代码仓库上下文或多轮对话的前 $t-1$ 轮内容完全相同，引擎将分块（例如每块 32 个词元）的 KV Cache 组织成前缀哈希树，命中前缀直接复用激活块，省去重复 Prefill。
- **三级存储层级与启发式预取**：长时间未活跃的会话 KV 块按最近最少使用（LRU）策略从昂贵的 GPU HBM 逐级驱逐至 CPU 内存乃至 NVMe SSD（这也是为何现代 AI 服务器极度依赖高带宽 CPU-GPU 互连与海量企业级 SSD）；当检测到用户在前端点开一个旧会话窗口时，引擎甚至可以在用户敲完新问题发送之前，提前将对应的冷 KV 块异步预取回 GPU HBM。
- **缓存感知的预填充-解码分离（Cache-Aware Prefill-Decode Disaggregation, CPD）**：Dan Fu 团队发现，生产流量中约 $90\%$ 的请求是缓存命中率极高的多轮续聊（Warm requests），约 $10\%$ 是首次粘贴整本书或整个代码库的零命中重度请求（Cold requests）。如果把两者混在同一批 Prefill 节点上，重度冷请求会严重阻塞短平快的多轮对话。**仅在路由层加两行代码**，按缓存命中率将冷请求与热请求分流到两组独立的 Prefill 节点池，再通过高速 RDMA 将就绪 KV 传给专门负责带宽密集型生成的 Decode 节点池，端到端吞吐量即直接提升了 **$40\%$**！

> [!warning] 大规模推理内核踩坑警示（Dan Fu 生产事故实录）
> 在日均万亿词元的流量下，概率仅 $0.001\%$ 的底层注意力/KV Cache 内核缺陷也会每天稳定炸锅。Dan Fu 在 P18（`00:22:00–00:25:30`）分享了一个极具迷惑性的真实案例：某英文模型线上偶发毫无征兆地突然蹦出随机中文字符并整段切入中文思考，最初所有人都以为是量化精度损失或中文语料微调污染；最终排查发现，竟是自定义注意力内核在计算 KV Cache 长度时存在一个罕见的 **Off-by-one（差一偏移）越界错误**——多读了一格 GPU 上未初始化的脏内存单元！该脏数值进入注意力加权后恰好激活了词表中的某个中文词元，自回归模型看到上下文里冒出一个中文字，便“顺理成章”地推断用户想用中文交流并一路用中文生成下去。这提醒我们在编写分块注意力与缓存索引代码时，掩码与边界偏移的严密性直接决定模型行为的正确性。

### 1.4 动态稀疏注意力：DeepSeek Sparse Attention (DSA) 与后训练长文本扩展

前面介绍的局部滑动窗口注意力虽然省算力，但它有一个僵化的假设：“距离远的词元一定不重要，只有窗口 $W$ 内的近邻才值得看”。如果在第 500 个词元处定义了一个关键变量名或密码，到第 90,000 个词元处需要引用它，纯滑动窗口就会彻底失忆。

那么，能不能**对每个当前查询词元 $t$，先花极小的代价快速扫描一遍全部历史位置 $1 \dots t$，挑出真正相关的前 $k$ 个（如 $k = 2048$）关键历史词元，再只在这 $k$ 个位置上运行高精度的完整注意力**？

Tatsunori Hashimoto 在 P4（`00:23:00–00:29:45`）详细解析了 **DeepSeek-V3.2** 提出、并被开源旗舰模型 **GLM-5**（及 GLM-4.7-Flash）独立验证复现的 **DeepSeek Sparse Attention（DSA，深度求索稀疏注意力）**。

![DeepSeek Sparse Attention闪电索引器公式与稀疏主注意力计算机制](assets/Lec04-注意力替代方案与混合专家模型/dsa_lightning_indexer_formula.png)

来源时间：[00:23:20–00:25:02](https://www.bilibili.com/video/BV1msTD6CE6j?p=4&t=1400) — 读图要点：DSA 由两部分串联组成——公式 (1) 的轻量级“闪电索引器（Lightning Indexer）”用少量头、低维向量、ReLU 激活与 FP8 低精度计算全序列打分 $I_{t,s}$；公式 (2) 仅取 $I_{t,:}$ 排名前 $k$ 的历史潜在键值条目 $\{c_s\}$ 执行精确主注意力。

结合原片幻灯片公式与 `diy-llm` 第 5 章 2.2 节的训练细节，我们将 DSA 的前向筛选与两阶段后训练适配机制完整还原如下：

#### 1.4.1 前向传播：FP8 闪电索引器 + Top-$k$ 精确主注意力

对于查询位置 $t$ 的隐藏表示 $h_t \in \mathbb{R}^d$ 与任意可见历史位置 $s \le t$ 的隐藏表示 $h_s \in \mathbb{R}^d$，**闪电索引器（Lightning Indexer）**按如下公式计算位置相关性得分 $I_{t,s}$：

$$
I_{t,s} = \sum_{j=1}^{H^I} w_{t,j}^I \cdot \operatorname{ReLU}\!\left((q_{t,j}^I)^\top k_s^I\right)
$$

- $H^I$：索引器专用的极小头数（远小于主注意力头数 $H$，例如主注意力 128 头而索引器仅需寥寥数头）；
- $q_{t,j}^I \in \mathbb{R}^{d^I}$、$w_{t,j}^I \in \mathbb{R}$：由当前查询隐藏向量 $h_t$ 经轻量线性投影得到的第 $j$ 头低维索引查询向量与标量头权重（索引维度 $d^I$ 亦远小于主头维度）；
- $k_s^I \in \mathbb{R}^{d^I}$：由历史词元 $h_s$ 投影得到的低维共享索引键向量（所有 $H^I$ 个索引头共享同一个 $k_s^I$，因此索引器自身的缓存极小！）；
- $\operatorname{ReLU}(\cdot)$：刻意选用无指数运算的 $\operatorname{ReLU}(z) = \max(0, z)$ 替代昂贵且对低精度敏感的 Softmax，使得整个索引器可以安全地运行在 **FP8（甚至未来 FP4）低精度 Tensor Core** 上，吞吐量极高。

拿到当前查询 $t$ 对全部可见历史位置的索引得分向量 $I_{t, 1:t}$ 后，执行细粒度 Top-$k$ 筛选并只对入选的至多 $k$ 个历史 MLA 潜在键值条目 $c_s$ 运行完整高精度主注意力：

$$
\mathcal{C}_t = \operatorname{TopKIndices}_{s \le t}\bigl(I_{t,s},\, \min(k, t)\bigr), \qquad u_t = \operatorname{Attn}\bigl(h_t,\, \{c_s \mid s \in \mathcal{C}_t\}\bigr)
$$

- $\mathcal{C}_t \subseteq \{1, \dots, t\}$：得分最高的至多 $k$ 个历史词元下标集合（当 $t \le k$ 时退化为全注意力）；
- $u_t \in \mathbb{R}^d$：仅在子集 $\mathcal{C}_t$ 上计算 Softmax 加权求和得到的主注意力层输出，主注意力计算量从 $O(L^2)$ 降至 **$O(L k)$**！

课堂上有学生犀利提问（P4 `00:27:25–00:28:35`）：*“既然闪电索引器还是要把所有 $(t, s)$ 词元对的内积算一遍，那总时间复杂度在理论上岂不仍然是 $O(L^2)$？为什么能省这么多钱？”*

> [!quote] 课堂问答精粹：渐近二次方 vs 极致常数因子（P4 `00:27:35–00:28:35`）
> **学生提问**：索引器的复杂度也是二次方的对吧？既然还是要遍历所有历史数据做二次方计算，为什么这还能带来巨大收益？
>
> **Tatsunori Hashimoto**：是的，索引器绝对仍是 $O(L^2)$ 的暴力内积，这里没有任何状态空间折叠的魔法——为了决定挑谁，它确实得把所有历史看一眼。但这就是“别太执着于二次方 vs 非二次方，常数因子有时压倒一切”的绝佳案例！第一，索引器极度轻量：头数极少、投影维度极低、用 ReLU 不用 Softmax、还能直接跑在 FP8 低精度上，它的二次方系数比主注意力小一到两个数量级；第二，昂贵的全精度多头 Softmax 主注意力只跑在你可控的 Top-$k$ 短窗口上。用极便宜的低精度算子做粗筛，再用全精度对选出的值向量做精细加权叠加，在真实系统账本上大获全胜。

#### 1.4.2 后训练无痛嫁接：稠密 KL 预热 + 梯度解耦稀疏训练

DSA 另一个令工程团队拍案叫绝的特性是：**你完全不需要在耗资数千万美元的短文本预训练阶段从零引入它**！现代大模型的标准流程都是先在短上下文（如 `4K–8K`）上完成绝大部分词元的稠密预训练，再进入长上下文扩展（Continued Pretraining / Context Extension）阶段。DSA 可以在长上下文扩展阶段直接“事后嫁接（post-hoc adaptation）”到任何现成的稠密预训练 Transformer 上，具体分两步走（参见 `diy-llm` 2.2 节与 GLM-5 消融实验）：

1. **阶段一：稠密预热（Dense Warmup，仅训索引器）**。冻结预训练好的主模型全部权重，主注意力依然保持完整全注意力；将主注意力各头真实的注意力概率分布相加并归一化作为“教师分布” $p_t \in \Delta^{t}$，令轻量索引器通过最小化 KL 散度模仿主模型原本关注哪里：

$$
\mathcal{L}_{\text{indexer}}(t) = D_{\mathrm{KL}}\!\left(p_t \,\big\|\, \operatorname{softmax}(I_{t, 1:t})\right)
$$

- $p_t$：冻结的主注意力在位置 $t$ 聚合各头后得到的目标注意力分布（维度为 $t$ 的概率单纯形向量）；
- $\operatorname{softmax}(I_{t, 1:t})$：索引器原始打分在全部可见位置 $1\dots t$ 上归一化的预测分布。

2. **阶段二：稀疏联合训练（Sparse Training，主模型与索引器梯度解耦）**。正式开启 Top-$k$ 截断，主注意力只看 $\mathcal{C}_t$ 中的 $k$ 个位置并用语言建模交叉熵损失更新主模型参数；索引器则只在候选子集 $\mathcal{C}_t$ 上继续对齐主注意力的分布，且**将输入给索引器的隐藏向量 `detach()` 截断计算图**，使索引器的对齐损失梯度不会回传干扰主模型的特征表示。

![DeepSeek-V3.2与GLM-5采用DSA后的预填充解码成本曲线与RULER长文本消融表](assets/Lec04-注意力替代方案与混合专家模型/dsa_v32_glm5_scaling_results.png)

来源时间：[00:25:18–00:26:45](https://www.bilibili.com/video/BV1msTD6CE6j?p=4&t=1518) — 读图要点：左下两幅折线图显示，随词元位置从 `0` 增至 `128K`，未用稀疏注意力的 DeepSeek-V3.1-Terminus（橙线）每百万词元 Prefill 与 Decode 成本呈陡峭斜线上升，而启用 DSA 的 DeepSeek-V3.2（蓝线）成本斜率被大幅压平（`128K` 处成本直降约 60%–70%）；右下 GLM 表 6 的 RULER 长文本检索评测（`4K` 至 `128K`）证实，仅做 Warmup 在 `128K` 会从 `79.21` 轻微掉到 `71.35`，但完成完整两阶段 DSA 训练后恢复至 `78.86`，与全注意力几乎无损！

### 自测

假设你正在为一个 `64` 层（$L_{\text{layers}} = 64$）、隐藏维度 $d = 4096$、查询头数 $H = 32$、单头维度 $d_h = 128$ 的大模型设计支持 `128K`（$L = 131{,}072$）长上下文的推理方案，缓存数值统一采用 BF16（每元素 $2$ 字节）：

1. **KV Cache 显存对比计算**：若并发批大小 $B = 16$，分别计算采用 **(a) 标准 MHA**、**(b) 4 组 GQA（$G = 4$）** 以及 **(c) DeepSeek MLA（设潜在维度 $d_c = 512$，解耦共享 RoPE 键维度 $d_R = 64$）** 时，整台服务器驻留 KV Cache 所需的精确显存大小（以 GiB 为单位，$1\text{ GiB} = 2^{30}\text{ bytes}$）。
2. **破坏性变式思考**：某工程师为了进一步省掉 MLA 中那 $64$ 维的解耦键 $k_t^R$，决定直接在压缩前的输入 $h_t$ 或压缩后的潜在向量 $c_t^{KV} = W^{DKV} h_t$ 上左乘旋转位置矩阵 $\mathcal{R}_t$，然后再用吸收矩阵 $\tilde{W}_i^Q = (W_i^Q)^\top W_i^{UK}$ 计算内积。请问这种改法为什么在数学或位置语义上会失败？
3. **DSA 算力账本**：在序列长度 $L = 131{,}072$ 的某层解码步中，主注意力采用上述 MLA（吸收后每个查询头在潜在+位置空间与缓存做点积并加权求和的维度为 $d_c + d_R = 576$，共 $H = 32$ 头），DSA 选拔阈值设为 $k = 2048$；闪电索引器有 $H^I = 4$ 个头、索引维度 $d^I = 64$。试估算该解码步中“闪电索引器扫描全长 $L$”与“主注意力仅计算 Top-$k$”各自消耗的乘加运算量，并求总开销相比“不加 DSA 的全长 MLA 解码步”降低了多少倍？

### 参考解答

1. **三种架构的 KV Cache 显存精确计算**：
   先求全批总词元层数乘积因子：$B \times L \times L_{\text{layers}} = 16 \times 2^{17} \times 2^6 = 2^4 \times 2^{17} \times 2^6 = 2^{27}$。每个 BF16 元素占 $b = 2 = 2^1\text{ bytes}$。
   - **(a) 标准 MHA**：单词元单层缓存 $2 H d_h = 2 \times 32 \times 128 = 8192 = 2^{13}$ 个元素，占 $2^{14}\text{ bytes}$。
     总显存 $= 2^{27} \times 2^{14}\text{ bytes} = 2^{41}\text{ bytes} = \frac{2^{41}}{2^{30}}\text{ GiB} = \mathbf{2048\text{ GiB}}$（需 26 张以上 80GB 显卡仅存缓存！）。
   - **(b) 4 组 GQA（$G = 4$）**：单词元单层缓存 $2 G d_h = 2 \times 4 \times 128 = 1024 = 2^{10}$ 个元素，为 MHA 的 $4/32 = 1/8$。
     总显存 $= 2048 / 8 = \mathbf{256\text{ GiB}}$。
   - **(c) DeepSeek MLA（$d_c = 512, d_R = 64$）**：单词元单层仅缓存一个潜在向量 $c_t^{KV}$（无需乘 2，因为 K 与 V 共用同一个 $c_t^{KV}$！）和一个共享 RoPE 键 $k_t^R$，共 $512 + 64 = 576$ 个元素，占 $1152\text{ bytes}$。
     总显存 $= \frac{2^{27} \times 1152}{2^{30}}\text{ GiB} = \frac{1152}{8}\text{ GiB} = \mathbf{144\text{ GiB}}$（相比 MHA 缩减为 $144/2048 \approx \mathbf{7.03\%}$，比 4 组 GQA 还省下 $112\text{ GiB}$！）。
   - *常见错解诊断*：最容易犯的错误是在算 MLA 缓存时习惯性地乘以因子 $2$（写出 $2 \times (512 + 64)$）。务必记住 MLA 将 $K$ 和 $V$ **联合压缩**到了同一个潜变量 $c_t^{KV}$ 中，$k_t^R$ 也仅作为键参与打分、没有对应的位置值向量，因此绝不能乘 $2$！

2. **直接在 $h_t$ 或 $c_t^{KV}$ 上施加 RoPE 失败的原因**：
   - 若直接旋转潜在向量 $\tilde{c}_s^{KV} = \mathcal{R}_s c_s^{KV}$ 并同时在吸收后的查询 $\tilde{q}_{t,i}$ 上左乘 $\mathcal{R}_t$：虽然 $(\mathcal{R}_t \tilde{q}_{t,i})^\top (\mathcal{R}_s c_s^{KV}) = \tilde{q}_{t,i}^\top \mathcal{R}_{s-t} c_s^{KV}$ 在点积打分阶段确实保留了相对位置 $\mathcal{R}_{s-t}$，但**致命问题出在 Value 加权求和通道**！因为 MLA 中 Value 也是从同一个缓存向量恢复的（$v_{s,i}^C = W_i^{UV} \tilde{c}_s^{KV} = W_i^{UV} \mathcal{R}_s c_s^{KV}$），把绝对位置旋转 $\mathcal{R}_s$ 掺进 $c_s^{KV}$ 会导致聚合出的内容值向量被每个词元的**绝对位置角频率周期性扭曲破坏**（标准 RoPE 严禁旋转 Value 向量 $V$！）；反之若为了保护 Value 不旋转 $c_s^{KV}$，而在上投影前或输入 $h_t$ 处旋转，则 $W^{DKV} \mathcal{R}_s h_s$ 被稠密矩阵混洗后彻底丧失 $\mathcal{R}_t^\top \mathcal{R}_s = \mathcal{R}_{s-t}$ 的相对位置正交不变性。这就是为什么必须单独剥离出只参与打分、不进入 Value 的解耦位置键 $k_s^R$。

3. **DSA 解码步计算量对比**：
   - **不加 DSA 的全长 MLA 解码步**：在每个历史位置 $s \in \{1 \dots L\}$ 上，$H=32$ 个头都要做 $576$ 维点积（打分）并对 $512$ 维 $c_s^{KV}$ 做注意力加权累加（Value 聚合），每位置每头约 $576 + 512 = 1088$ 次乘加（MACs）。全序列总 MACs $\approx L \times 32 \times 1088 = 131{,}072 \times 34{,}816 \approx \mathbf{4.563 \times 10^9\text{ MACs}}$。
   - **启用 DSA 后**：
     1. 闪电索引器扫描全长 $L$：$H^I = 4$ 个头与 $d^I = 64$ 维共享索引键做内积并加权，每位置仅 $4 \times 64 + 4 = 260$ MACs（且在 FP8 下吞吐翻倍），全长扫描仅需 $131{,}072 \times 260 \approx \mathbf{3.41 \times 10^7\text{ MACs}}$；
     2. 主注意力仅算 $k = 2048$ 个候选位置：$2048 \times 32 \times 1088 \approx \mathbf{7.13 \times 10^7\text{ MACs}}$；
     3. 合计总 MACs $\approx (3.41 + 7.13) \times 10^7 = \mathbf{1.054 \times 10^8\text{ MACs}}$，相比全长 MLA 直接降低了 **$4.563\times 10^9 / 1.054\times 10^8 \approx 43.3$ 倍**（且 HBM 读取的主 KV Cache 流量也同步缩减至约 $k/L = 1/64$）！

### 本章小结

- **适用条件**：
  - 当上下文在 `8K–128K` 范围且希望保持标准架构生态兼容性时，**FlashAttention + GQA（或局部-全局交替注意力）**是最成熟的零风险基线；
  - 当模型头数多（如 64–128 头）、解码并发与长上下文 KV Cache 成为核心瓶颈时，**DeepSeek MLA** 通过低秩联合潜变量压缩、矩阵吸收与解耦 RoPE，能在不损失（甚至提升）多头表达力的前提下削减 `70%–98%` 的 KV Cache；
  - 当已有短文本预训练基座、需低成本扩展至 `128K+` 超长上下文时，**DSA（闪电索引器 + Top-$k$ 稀疏注意力）**可在继续预训练阶段平滑接入，显著压平长序列 Prefill 与 Decode 成本曲线。
- **失效边界**：无论是 MLA 还是 DSA，历史上下文的 KV 缓存体积依然随序列长度 $L$ **线性增长**（$O(L)$ 存储），全序列扫描（包括 DSA 索引器）的计算复杂度在渐近意义上依然含有 **$O(L^2)$ 项**。如果我们面对的是百万乃至千万词元的流式连续输入，想要实现**解码状态显存严格 $O(1)$ 恒定、全序列训练严格 $O(L)$ 线性复杂度**，就必须迈入下一章的次二次方线性序列架构。

---

## 2. 次二次方线性序列架构：从线性注意力、状态空间模型（SSM/Mamba）到门控 Delta 网络

### 2.1 矩阵乘法结合律与线性注意力的并行-循环对偶性

Tatsunori Hashimoto 在 P4 第 5 分钟抛出了一句极具穿透力的概括：**“要理解过去两三年在大规模生产模型中真正奏效的所有线性时间注意力与现代状态空间模型，你只需要抓住一个最核心的代数支点——矩阵乘法的结合律（Associativity of Matrix Multiplication）。”**

让我们回到单头注意力操作。设序列长度为 $n$，查询 $Q \in \mathbb{R}^{n \times d_k}$，键 $K \in \mathbb{R}^{n \times d_k}$，值 $V \in \mathbb{R}^{n \times d_v}$。标准注意力写作 $\operatorname{Attn}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$。之所以必须耗费 $O(n^2 d_k)$ 的代价先算 $Q K^\top \in \mathbb{R}^{n \times n}$，罪魁祸首正是逐行作用的非线性算子 $\operatorname{softmax}(\cdot)$ 把括号死死锁在了 $(Q K^\top)$ 外面。

如果我们大胆地把逐行非线性归一化 $\rho(\cdot)$ 去掉（令其为恒等映射，或者用核技巧将内积替换为可分解的非负特征映射 $\phi(Q)\phi(K)^\top$，其中 $\phi: \mathbb{R}^{d_k} \to \mathbb{R}^{d_\phi}$ 逐词元独立作用），整条算式就退化为纯粹的三个矩阵连乘。根据矩阵乘法结合律，我们可以把括号从左边移到右边：

$$
\underbrace{(Q K^\top)}_{\in \mathbb{R}^{n \times n}} V = Q \underbrace{(K^\top V)}_{\in \mathbb{R}^{d_k \times d_v}}
$$

- 左式 $(Q K^\top) V$：先算 $n \times d_k$ 乘 $d_k \times n$ 得到庞大的 $n \times n$ 词元交互矩阵，再乘 $n \times d_v$，总浮点乘法次数为 $n^2 d_k + n^2 d_v = O(n^2 (d_k + d_v))$；
- 右式 $Q (K^\top V)$：先算 $d_k \times n$ 乘 $n \times d_v$ 得到尺寸固定为 $d_k \times d_v$ 的特征摘要矩阵，再左乘 $n \times d_k$ 的 $Q$，总浮点乘法次数骤降为 $n d_k d_v + n d_k d_v = 2 n d_k d_v = O(n d_k d_v)$！

当上下文长度 $n = 1{,}000{,}000$（百万词元）而单头维度 $d_k = d_v = 128$ 时，$n^2 d_k \approx 1.28 \times 10^{14}$，而 $2 n d_k d_v \approx 3.28 \times 10^{10}$——**理论计算量直接暴降了近 $4{,}000$ 倍**，且对序列长度 $n$ 变成了纯粹的线性依赖！

![线性注意力的循环RNN形式与并行-串行对偶性推导幻灯片](assets/Lec04-注意力替代方案与混合专家模型/linear_attention_recurrent_duality.png)

来源时间：[00:08:20–00:09:42](https://www.bilibili.com/video/BV1msTD6CE6j?p=4&t=500) — 读图要点：在因果自注意力设定下，$Q(K^\top V)$ 右侧的外积累加天然等价于一个固定状态矩阵尺寸为 $d_k \times d_v$ 的线性循环神经网络（RNN），兼具“训练用并行矩阵形式、推理用串行固定状态形式”的对偶优势。

更妙的是，当我们在自回归语言建模中加上**因果掩码**（位置 $t$ 只能看到 $s \le t$ 的键值）时，位置 $t$ 的输出向量 $y_t \in \mathbb{R}^{d_v}$ 等于 $\sum_{s=1}^{t} v_s (k_s^\top q_t) = \left(\sum_{s=1}^{t} v_s k_s^\top\right) q_t$。如果我们定义 $t$ 时刻的**关联记忆状态矩阵（Associative Memory State）** $S_t = \sum_{s=1}^{t} k_s v_s^\top \in \mathbb{R}^{d_k \times d_v}$（取 $q_t, k_t \in \mathbb{R}^{d_k}, v_t \in \mathbb{R}^{d_v}$ 均为列向量），那么整个序列生成过程就化为了一个极其简洁的**线性 RNN 递推式**：

$$
S_t = S_{t-1} + k_t v_t^\top, \qquad y_t = S_t^\top q_t \quad (S_0 = \mathbf{0} \in \mathbb{R}^{d_k \times d_v})
$$

- $S_t \in \mathbb{R}^{d_k \times d_v}$：汇聚了从第 $1$ 步到第 $t$ 步所有历史键值外积的固定大小状态矩阵；
- $k_t v_t^\top \in \mathbb{R}^{d_k \times d_v}$：当前词元的键列向量与值行向量的外积（秩为 1 的写入增量矩阵）；
- $y_t \in \mathbb{R}^{d_v}$：用当前查询 $q_t$ 左乘 $S_t^\top$ 读取出的输出列向量（*注：原片幻灯片将输出记为行向量 $y_t = q_t^\top S_t \in \mathbb{R}^{1 \times d_v}$，与此处列向量写法 $y_t = S_t^\top q_t$ 互为转置，数学上完全等价*）。

> [!important] 线性序列建模的黄金法则：并行-循环对偶性（Parallel-Recurrent Duality）
> 为什么经典非线性 RNN / LSTM（$h_t = \tanh(W h_{t-1} + U x_t)$）在 Transformer 出现后被淘汰了？因为非线性激活函数包裹在状态 $h_{t-1}$ 外面，导致训练时无法跨时间步拆括号并行，只能一步步串行算，GPU 利用率极惨；但它推理时只需维护固定大小的隐藏状态，每步 $O(1)$ 极其轻快。反观标准 Transformer，训练能并行，推理解码却要背负不断膨胀的 $O(t)$ KV Cache。
>
> **线性注意力打通了两者的任督二脉**：因为状态更新关于 $S_{t-1}$ 是**纯线性（无非线性包裹状态）**的，我们在**训练与 Prefill 时**可以切回矩阵乘法形式（或分块并行形式 Chunkwise Parallel Form）喂饱 GPU Tensor Core；到了**自回归 Decode 时**则无缝切回循环递推形式 $S_t = S_{t-1} + k_t v_t^\top$，无论上下文有十万还是五千万词元，每头永远只需保存一个 $d_k \times d_v$（如 $128 \times 128$）的固定矩阵，单步更新耗时与显存占用严格为 **$O(1)$**！

> [!note] 延伸解释：核技巧视角与 MiniMax-M1 的工业验证
> 在 Katharopoulos et al. (2020) 最初的 *Transformers are RNNs*（Linear Attention）论文中，为了保证注意力权重非负且总和为 1，作者用核特征映射 $\phi(x) = \operatorname{elu}(x) + 1$ 替代指数核 $\exp(q^\top k)$，同时维护状态矩阵 $S_t = \sum_{s=1}^t \phi(k_s) v_s^\top$ 与归一化分母累加向量 $z_t = \sum_{s=1}^t \phi(k_s)$，输出 $y_t = \frac{S_t^\top \phi(q_t)}{z_t^\top \phi(q_t)}$。后来人们发现即便去掉分母归一化、改加输出层 RMSNorm/GroupNorm（如 Lightning Attention），训练反而更稳定。P4 讲师在 `00:10:05–00:10:55` 特别举例了国产开源大模型 **MiniMax-M1**（及 MiniMax-Text-01）：它采用 **7 层线性注意力（Lightning Attention）搭配 1 层全 Softmax 注意力（7:1 混合）**，在百万词元上下文长度上实现了近乎线性的推理扩展性，整体推理与编码能力媲美同期顶尖前沿模型。

### 2.2 从连续状态空间模型（S4 → H3 → Mamba）到 Mamba-2 状态空间对偶（SSD）

尽管朴素线性注意力 $S_t = S_{t-1} + k_t v_t^\top$ 形式优美，但单独拿它堆叠纯线性模型时，语言建模困惑度明显劣于 Transformer。症结何在？

请仔细审视 $S_t = S_{t-1} + k_t v_t^\top$：**它只有纯加法累积，没有任何遗忘机制！** 第 1 个词元写入的外积 $k_1 v_1^\top$ 与第 100,000 个词元写入的 $k_{100000} v_{100000}^\top$ 以完全相等的权重 $1$ 永久堆叠在同一个容量只有 $d_k \times d_v$ 的矩阵里。随着序列拉长，早期无用信息无法擦除，不同键之间不严格正交就会产生严重的**叠加串扰噪声（Superposition Interference）**。

这正是另一条起源于控制论与信号处理的路线——**状态空间模型（State Space Models, SSM）**最终与线性注意力殊途同归的交汇点。

#### 2.2.1 延伸解释：从 S4、H3 到 Mamba（S6）的选择性进化脉络

（*注：原片 P4 直接从线性注意力的门控扩展切入 Mamba-2 方程并请读者课后参阅 Mamba-2 论文；此处补齐从 S4 $\to$ H3 $\to$ Mamba-1 $\to$ Mamba-2 的核心演进逻辑，帮助读者打通两套文献术语。*）

1. **S4（Structured State Space Sequence Model，Gu et al. 2022）**：源自连续时间线性常微分方程 $\dot{h}(t) = A h(t) + B x(t),\, y(t) = C h(t)$。经步长 $\Delta$ 离散化（如零阶保持 ZOH，$\bar{A} = \exp(\Delta A)$）后得到线性递推 $h_t = \bar{A} h_{t-1} + \bar{B} x_t$。S4 的核心假设是**线性时不变（LTI）**——即 $(\Delta, \bar{A}, \bar{B}, C)$ 对所有时间步 $t$ 都是**与当前输入词元无关的固定参数**。LTI 的好处是整个递推等价于全局一维卷积 $y = K * x$，训练时可用快速傅里叶变换（FFT）在 $O(L \log L)$ 内算出，并用 HiPPO 结构化矩阵记住超长历史；**致命缺陷**则是既然矩阵与输入内容无关，模型就**无法根据当前看到的词元决定“该记住谁、该忽略谁”**，因此在需要精准按内容检索的合成任务（如**选择性复制 Selective Copying** 与**诱导头 Induction Heads**）上惨败给注意力。
2. **H3（Hungry Hungry Hippos，Dao, Fu et al. 2023）**：Dan Fu 与 Tri Dao 等人首次定位了上述两个合成任务差距，通过将两个离散 SSM（一个捕捉局部偏移、一个维护全局记忆）与类似注意力的 $Q, K, V$ 逐元素乘法门控拼合，大幅缩小了 SSM 与 Transformer 的差距，但也暴露出 FFT 卷积无法支持输入依赖状态转移的局限。
3. **Mamba / S6（Selective State Spaces，Gu & Dao 2023）**：彻底打破 LTI 时不变约束，令离散化步长 $\Delta_t = \operatorname{softplus}(W_\Delta x_t)$ 以及投影 $B_t = W_B x_t, C_t = W_C x_t$ **全部变为当前输入 $x_t$ 的函数（即“选择性 Selectivity”）**！当遇到关键信息词元时，$\Delta_t$ 变大，状态重置并重点写入当前输入；当遇到“嗯、啊、空格”等无意义填充词时，$\Delta_t \to 0 \implies \bar{A}_t = \exp(\Delta_t A) \to I, \bar{B}_t \to 0$，模型直接跨过噪声完好保留历史状态！由于失去时不变性后不能再用 FFT 卷积，Mamba 设计了**硬件感知的并行关联扫描（Hardware-Aware Parallel Associative Scan）**内核，把展开后的状态 $h_t$ 全程锁在 GPU 片上 SRAM 中完成 $O(L)$ 扫描，避免向 HBM 写出庞大中间状态。

#### 2.2.2 Mamba-2 与状态空间对偶（State Space Duality, SSD）

到了 **Mamba-2**（Dao & Gu 2024），作者惊喜地证明了一个惊人的数学等价定理（**State Space Duality, SSD**）：如果把 Mamba-1 中逐通道独立的对角转移矩阵 $\bar{A}_t$ 简化为**同一头内共享一个由当前输入决定的标量遗忘门 $\gamma_t \in (0, 1)$**（同时把状态维度扩大并写成矩阵外积形式），那么选择性状态空间模型与**带标量衰减门控的线性注意力**在代数上**完全是同一个东西**！

![从线性注意力推广到Mamba-2的门控递推方程与对偶性幻灯片](assets/Lec04-注意力替代方案与混合专家模型/mamba2_gated_linear_attention.png)

来源时间：[00:11:45–00:13:22](https://www.bilibili.com/video/BV1msTD6CE6j?p=4&t=705) — 读图要点：对比顶部普通线性注意力与下方橙色高亮的 Mamba-2 方程——Mamba-2 仅需在状态递推前乘上仅依赖当前输入 $x_t$ 的无状态标量门 $\gamma_t = f(x_t)$（并在输出端加上当前值的残差直连项 $D v_t$），即可同时获得选择性遗忘能力与矩阵乘法并行训练对偶性。

用与前文统一的列向量符号，Mamba-2 单头的循环递推形式写作：

$$
S_t = \gamma_t S_{t-1} + k_t v_t^\top, \qquad y_t = S_t^\top q_t + D v_t \quad \text{其中 } \gamma_t = f(x_t) \in (0, 1)
$$

- $\gamma_t = f(x_t) \in (0, 1)$（在 Mamba-2 论文中记为 $\alpha_t = \exp(-\Delta_t a)$）：仅由当前时间步输入向量 $x_t$ 计算出的标量衰减/遗忘门控，**完全不依赖于历史状态 $S_{t-1}$**；
- $D \in \mathbb{R}^{d_v \times d_v}$（常取标量 $d \cdot I$ 或对角阵）：残差跳跃连接矩阵，让当前时间步的值向量 $v_t$ 能直接以可控比例透传到注意力输出（P4 讲师在 `00:15:30` 与 `00:22:00` 专门解释该项源于 SSM 方程 $y_t = C_t h_t + D x_t$，相当于词元自身特征的快速通道）。

**为什么“$\gamma_t$ 只依赖输入 $x_t$ 而不依赖状态 $S_{t-1}$”是决定生死的设计红线？**
让我们把递推式 $S_t = \gamma_t S_{t-1} + k_t v_t^\top$ 从 $t=1$ 一直展开到任意时刻 $t$：
$$
S_t = \sum_{s=1}^{t} \left(\prod_{r=s+1}^{t} \gamma_r\right) k_s v_s^\top \implies y_t = \sum_{s=1}^{t} \underbrace{\left[\left(\prod_{r=s+1}^{t} \gamma_r\right) q_t^\top k_s\right]}_{M_{t,s}} v_s + D v_t
$$
看清了吗！因为所有的 $\gamma_1, \gamma_2, \dots, \gamma_n$ 都只依赖于已知的整段输入序列 $x_1 \dots x_n$，在训练或 Prefill 阶段，我们可以**在一开始就并行算出所有时间步的 $\gamma_t$**！此时整段序列的输入输出关系 $Y = M V + V D^\top$ 对应的下三角掩码矩阵 $M$（其中 $M_{t,s} = (\prod_{r=s+1}^t \gamma_r) q_t^\top k_s$，称为 1-半可分矩阵 1-Semiseparable Matrix）具备极强的低秩分块结构：把序列切成长度为 $C$（如 $C=64$ 或 $128$）的块（Chunks），**块内做标准矩阵乘法，块间状态传递也做矩阵乘法**！这就使得 Mamba-2 摆脱了 Mamba-1 依赖自定义 CUDA Core 扫描的限制，直接吃满 **GPU Tensor Core 的矩阵乘法算力**，训练速度比 Mamba-1 再快 2–8 倍！

> [!warning] 常见误区警示：千万别把 LSTM 的“状态依赖门控”搬进线性注意力！
> 在传统 LSTM 中，遗忘门是 $f_t = \sigma(W_f x_t + U_f h_{t-1})$，里面包含 $U_f h_{t-1}$。如果你在线性注意力里让 $\gamma_t = \sigma(w^\top x_t + \operatorname{tr}(U S_{t-1}))$ 依赖于上一刻状态 $S_{t-1}$，那么在算出 $S_{t-1}$ 之前你根本不知道 $\gamma_t$ 是多少！分块矩阵乘法结合律瞬间崩塌，训练被迫退化回 $1, 2, \dots, L$ 串行单步循环，在 `128K` 序列上训练速度会暴跌百倍以上。**“门控只看输入 $x_t$、绝不偷看状态 $S_{t-1}$”是现代并行线性 RNN（Mamba-2、GLA、Gated DeltaNet）得以成立的铁律。**

在实际工业落地中，P4（`00:13:20–00:14:15`）与 `diy-llm` 2.1 节均重点介绍了 NVIDIA 的 **Nemotron-3**（如 Nemotron-3 Super `120B-A12B`）：它将大量轻快的 Mamba-2 状态空间层与少量自注意力层（以及 MoE 层）穿插堆叠，在保持与 Qwen3 等全注意力模型相当甚至更优的推理精度下，实现了极高的长序列吞吐量。

### 2.3 擦除与覆写：Delta 法则、Gated DeltaNet 与 Kimi Delta Attention (KDA)

有了 Mamba-2 的标量衰减门 $\gamma_t$，我们已经能遗忘久远的历史了。但请思考一个极具挑战性的场景——**内存中单个变量的精准覆写（In-place Key-Value Overwrite）**：

假设模型正在读一段 Python 代码，状态矩阵 $S_{t-1}$ 里已经稳稳记住了 50 个不同变量的值（例如 `a = 10`, `b = 20`, ..., `x = 1`）。现在第 $t$ 步读到一行新代码：`x = 99`。模型需要把键 $k_x$ 对应的值从旧的 $1$ **精准改写**成新的 $99$，同时**绝对不能把其余 49 个变量 `a`, `b`, ... 的记忆冲掉**！

看看 Mamba-2 的 $S_t = \gamma_t S_{t-1} + k_x v_{99}^\top$ 面临什么两难死局：
- 如果令 $\gamma_t \to 0$ 来清空旧的 `x = 1`，那么整张矩阵 $S_{t-1}$ 被一刀切清零，其余 49 个变量 `a = 10, b = 20` **全部跟着陪葬**！
- 如果令 $\gamma_t \approx 1$ 来保护其余 49 个变量，那么旧的 $k_x v_1^\top$ 依然留在状态里，新状态变成 $S_{t-1} + k_x v_{99}^\top$，下次用查询 $q_x = k_x$（设 $\|k_x\|_2 = 1$）读取时，读出来的是旧值加新值的污染混合物 $v_1 + v_{99}$！

怎么才能**只精准擦除键 $k_t$ 这一个方向上的旧记忆，而让与 $k_t$ 正交的所有其他键记忆毫发无损**？Tatsunori Hashimoto 在 P4（`00:15:00–00:19:00`）重点推导了当今开源界最炙手可热的线性序列架构——**Gated DeltaNet（门控 Delta 网络）**！

![Gated DeltaNet的选择性投影擦除方程与快速权重测试时训练关联幻灯片](assets/Lec04-注意力替代方案与混合专家模型/gated_deltanet_erasure_rule.png)

来源时间：[00:15:20–00:18:10](https://www.bilibili.com/video/BV1msTD6CE6j?p=4&t=920) — 读图要点：Gated DeltaNet 在 Mamba-2 的全局衰减门 $\gamma_t$ 基础上引入了输入写入门 $\beta_t = f(x_t)$ 与核心投影擦除项 $(I - \beta_t k_t k_t^\top)$，先从历史状态中精准抹除当前键 $k_t$ 方向上的旧关联，再写入新值 $\beta_t k_t v_t^\top$。

让我们从第一性原理（在线最小二乘梯度下降，即神经网络先驱 Widrow-Hoff 提出的 **Delta Rule**）推导出这个漂亮的更新方程！
把状态矩阵 $S \in \mathbb{R}^{d_k \times d_v}$ 看作一个正在**测试时实时学习（Test-Time Training / Fast Weight Programmer）**的线性映射器，我们的目标是让它对当前键 $k_t$ 的预测输出 $\hat{v}_t = S^\top k_t$ 逼近真实新值 $v_t$。写出平方预测误差损失函数并对状态 $S$ 做一步步长为 $\beta_t \in [0, 1]$ 的梯度下降：

$$
\mathcal{L}_t(S) = \frac{1}{2} \left\| S^\top k_t - v_t \right\|_2^2 \implies \nabla_S \mathcal{L}_t(S) = k_t (S^\top k_t - v_t)^\top = (k_t k_t^\top) S - k_t v_t^\top
$$

沿着负梯度方向从旧状态（先经全局遗忘门 $\gamma_t$ 衰减后的 $\gamma_t S_{t-1}$）迈出一步 $S_t = \gamma_t S_{t-1} - \beta_t \nabla_S \mathcal{L}_t(\gamma_t S_{t-1})$，整理即得 **Gated DeltaNet** 的标准状态转移方程：

$$
S_t = \gamma_t (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top, \qquad y_t = S_t^\top q_t
$$

- $\gamma_t = f_\gamma(x_t) \in (0, 1)$：仅依赖当前输入 $x_t$ 的全局标量遗忘门，控制整体历史记忆随时间的平滑衰减；
- $\beta_t = f_\beta(x_t) \in (0, 1)$（或扩展至 $(0, 2)$ 做类 Householder 反射）：仅依赖当前输入 $x_t$ 的写入强度门；当 $\beta_t = 0$ 时，$(I - 0)S_{t-1} + 0 = S_{t-1}$，即讲师强调的 **“无输入空操作门（No-input operation gate）”**；
- $(I - \beta_t k_t k_t^\top) \in \mathbb{R}^{d_k \times d_k}$：沿当前键方向 $k_t$ 的**定向投影擦除算子**（实践中通常对 $k_t$ 做 $L_2$ 单位归一化 $\|k_t\|_2 = 1$）。

请验证一下 $\|k_t\|_2 = 1$ 且令 $\gamma_t = 1, \beta_t = 1$ 时的魔法效果：
1. 对当前要覆写的键 $k_t$：新状态在 $k_t$ 方向上的读出值为 $S_t^\top k_t = S_{t-1}^\top (I - k_t k_t^\top) k_t + v_t (k_t^\top k_t) = S_{t-1}^\top (k_t - k_t \cdot 1) + v_t \cdot 1 = \mathbf{v_t}$——**旧值被 $100\%$ 干净擦除，精准替换成了新值 $v_t$**！
2. 对任何与 $k_t$ 正交的其他历史键 $k_{\perp}$（满足 $k_t^\top k_{\perp} = 0$）：读出值为 $S_t^\top k_{\perp} = S_{t-1}^\top (k_{\perp} - k_t \cdot 0) + v_t \cdot 0 = \mathbf{S_{t-1}^\top k_{\perp}}$——**其余所有正交键的历史记忆丝毫未受损伤**！
3. 更关键的是，矩阵 $(I - \beta_t k_t k_t^\top)$ 依然**完全由输入 $x_t$ 决定而不依赖状态 $S_{t-1}$**，且具有“单位阵加秩 1 修正（Identity plus Rank-1）”的 WY 表示结构，因此 Gated DeltaNet **依然完美保留了分块矩阵乘法（Chunkwise Parallel Form）在 Tensor Core 上的高速并行训练能力**！

> [!note] 国产前沿扩展对照：Qwen3.5（3:1 GDN）与 Kimi Linear（KDA 逐维衰减）
> 这套“遗忘衰减 + Delta 定向擦除”机制已经成为新一代开源混合序列架构的事实标准：
> - **Qwen3.5 / Qwen3-Next**（P4 `00:18:20–00:19:00` 重点展示）：直接采用 **3 层 Gated DeltaNet 搭配 1 层全注意力（3:1 混合）**，在综合基准不掉点的同时大幅拉升长序列解码吞吐量。
> - **Kimi Linear 的 KDA（Kimi Delta Attention）**（`diy-llm` 2.1 节重点补充）：月之暗面团队注意到 Gated DeltaNet 同一头内的状态各行共享同一个标量衰减系数 $\gamma_t$ 粒度仍偏粗，于是将标量 $\gamma_t$ 升级为逐维衰减向量 $\alpha_t \in (0,1)^{d_k}$，状态更新写作 $S_t = (I - \beta_t k_t k_t^\top)\operatorname{Diag}(\alpha_t)S_{t-1} + \beta_t k_t v_t^\top$，同样采用 **3 层 KDA 搭配 1 层全注意力（MLA）** 的 3:1 黄金配比。

#### 2.3.1 补充数值手推算例：2 维键值覆写下三种线性架构的真刀真枪对比

为了让你彻底看穿“纯加法 vs 标量衰减 vs Delta 定向擦除”的本质差异，我们构造一个极简 2 维正交键算例（$d_k = d_v = 2$，取正交标准基 $e_1 = [1, 0]^\top, e_2 = [0, 1]^\top$，初始状态 $S_0 = \mathbf{0}_{2\times 2}$）：
- $t = 1$：存入变量 A —— 键 $k_1 = e_1 = [1, 0]^\top$，值 $v_1 = [10, 0]^\top$；
- $t = 2$：存入变量 B —— 键 $k_2 = e_2 = [0, 1]^\top$，值 $v_2 = [0, 20]^\top$；
  （显然到 $t=2$ 结束时，若无衰减，三种方法的状态均为 $S_2 = e_1 v_1^\top + e_2 v_2^\top = \begin{bmatrix} 10 & 0 \\ 0 & 20 \end{bmatrix}$，此时查 $q=e_1$ 得 $[10, 0]^\top$，查 $q=e_2$ 得 $[0, 20]^\top$。）
- **$t = 3$（关键覆写步）**：更新变量 A 的新值 —— 键 $k_3 = e_1 = [1, 0]^\top$，新值 $v_3 = [99, 0]^\top$！完成后我们同时查询 $q_A = e_1$（期望 `[99, 0]`）与 $q_B = e_2$（期望保留 `[0, 20]`）：

| 架构方案 | $t=3$ 更新参数设定 | 更新后状态矩阵 $S_3 \in \mathbb{R}^{2\times 2}$ 完整推演 | 查变量 A：$S_3^\top e_1$（目标 `[99, 0]`） | 查变量 B：$S_3^\top e_2$（目标 `[0, 20]`） | 诊断结论 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **朴素线性注意力** | $S_3 = S_2 + k_3 v_3^\top$ | $\begin{bmatrix} 10 & 0 \\ 0 & 20 \end{bmatrix} + \begin{bmatrix} 99 & 0 \\ 0 & 0 \end{bmatrix} = \begin{bmatrix} 109 & 0 \\ 0 & 20 \end{bmatrix}$ | $[109, 0]^\top$（旧值未消，错误叠加！） | $[0, 20]^\top$（完好） | 同键覆写失败 |
| **Mamba-2 强遗忘** | $\gamma_3 = 0.1$ | $0.1 \begin{bmatrix} 10 & 0 \\ 0 & 20 \end{bmatrix} + \begin{bmatrix} 99 & 0 \\ 0 & 0 \end{bmatrix} = \begin{bmatrix} 100 & 0 \\ 0 & 2 \end{bmatrix}$ | $[100, 0]^\top$（近似覆写） | $[0, 2]^\top$（变量 B 被误杀 $90\%$！） | 覆写与保旧互斥 |
| **Gated DeltaNet** | $\gamma_3 = 1, \beta_3 = 1$ | $\left(I - \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}\right)\begin{bmatrix} 10 & 0 \\ 0 & 20 \end{bmatrix} + \begin{bmatrix} 99 & 0 \\ 0 & 0 \end{bmatrix} = \begin{bmatrix} 0 & 0 \\ 0 & 20 \end{bmatrix} + \begin{bmatrix} 99 & 0 \\ 0 & 0 \end{bmatrix} = \begin{bmatrix} 99 & 0 \\ 0 & 20 \end{bmatrix}$ | **$[99, 0]^\top$（精确命中！）** | **$[0, 20]^\top$（毫发无损！）** | **定向擦写完美解耦** |

### 2.4 混合序列架构（Jamba / Hybrid）的比例消融与信息论“无免费午餐”边界

既然 Gated DeltaNet 已经能精准定向擦写了，我们能不能把 Transformer 里**所有的全注意力层 $100\%$ 全删掉**，造一个纯 $O(L)$ 状态空间模型？

先看上面算例隐藏的一个前提：我们能同时无损记住 $d_k$ 个互不干扰的键值对，是因为特征空间 $\mathbb{R}^{d_k}$ 里最多只能找到 **$d_k$ 个相互正交的基向量**！如果单头维度 $d_k = 128$，而一篇十万词元的小说里有 `5,000` 个人名、日期、电话号码需要随时精确原样检索（即大海捞针 / 多键精确检索 Multi-Query Associative Recall），把 `5,000` 个键值对塞进一个秩最多为 `128` 的 $128 \times 128$ 矩阵里，根据线性代数秩上界与信息论鸽巢原理，**信息有损压缩是绝对不可避免的**！正如 Tatsunori Hashimoto 在 P4 `00:33:45–00:34:15` 总结的那句名言：*“这里没有免费的午餐（There is no free lunch）——如果你只肯付一个极小的固定状态空间，你就不可能无损记住无限长的任意上下文细节，除非你的状态大小本身增长到等于上下文长度（那就退化回了 KV Cache）。”*

正因如此，AI21 Labs 的 **Jamba**（Mamba + Attention + MoE）、NVIDIA 的 **Nemotron-3**、阿里的 **Qwen3.5**、MiniMax 的 **MiniMax-M1** 以及月之暗面的 **Kimi Linear** 全部不约而同地收敛到了同一个工程最优解——**混合序列架构（Hybrid Sequence Architecture）**：

![Qwen3.5采用3比1的Gated DeltaNet与全注意力混合架构及长上下文解码吞吐对比](assets/Lec04-注意力替代方案与混合专家模型/qwen35_hybrid_throughput.png)

来源时间：[00:18:25–00:19:00](https://www.bilibili.com/video/BV1msTD6CE6j?p=4&t=1105) — 读图要点：左图展示 Qwen3.5 / Qwen-Next 将 3 个 Gated DeltaNet 块与 1 个标准多头注意力块周期性堆叠（辅以稀疏 MoE FFN）；右图显示随着上下文长度从 `4K` 延伸至 `128K`，3:1 混合架构的归一化解码吞吐量远超纯全注意力前代模型 Qwen3，而中间基准柱状图显示综合能力几乎零损甚至更优。

到底穿插多少比例的线性层最划算？P4 讲师引用了 ByteDance Seed 与 UC Santa Cruz 联合发表的系统消融研究 *A Systematic Analysis of Hybrid Linear Attention*：

![不同线性注意力变体随线性层混合比例增加在长文本检索与问答上的消融曲线](assets/Lec04-注意力替代方案与混合专家模型/hybrid_ratio_ablation_curves.png)

来源时间：[00:19:24–00:20:40](https://www.bilibili.com/video/BV1msTD6CE6j?p=4&t=1164) — 读图要点：右下方两幅曲线图的横轴表示模型中线性/RNN 层所占的比例（从左端 `0.0` 全注意力向右端 `1.0` 纯线性 RNN 递增），水平虚线为全注意力基线。可以清晰看到：在 `3:1`（比例 `0.75`）乃至 `7:1`（比例 `0.875`）区间内，Gated DeltaNet 等先进变体紧贴甚至略超全注意力虚线；但一旦跨过临界点走向最右端 `1.0`（100% 纯线性架构，彻底去掉全注意力层），无论是召回率（Recall）还是长文本问答准确率都出现断崖式暴跌！

用下面这段简洁的 PyTorch 参考代码，我们可以在一个函数内完整对比并手推验证本章讲授的三代线性递推核（普通线性注意力、Mamba-2 标量门、Gated DeltaNet 投影擦除门）：

```python
import torch
import torch.nn.functional as F

def gated_deltanet_recurrent_step(
    q_t: torch.Tensor,     # [B, H, d_k] 当前查询向量
    k_t: torch.Tensor,     # [B, H, d_k] 当前键向量（建议预先 L2 归一化）
    v_t: torch.Tensor,     # [B, H, d_v] 当前值向量
    S_prev: torch.Tensor,  # [B, H, d_k, d_v] 上一时刻关联记忆状态矩阵
    gamma_t: torch.Tensor, # [B, H, 1, 1] 全局遗忘标量门 in (0, 1)，仅由 x_t 生成
    beta_t: torch.Tensor,  # [B, H, 1]    定向擦写强度门 in (0, 1)，仅由 x_t 生成
) -> tuple[torch.Tensor, torch.Tensor]:
    """单步 Gated DeltaNet 循环推理核（空间与时间复杂度关于历史长度严格 O(1)）"""
    k_norm = F.normalize(k_t, p=2, dim=-1)  # 单位化键方向，确保投影擦除精确稳定
    # 1. 先计算历史状态在当前键 k_norm 方向上的旧读出值: k_t^T S_{t-1} -> [B, H, d_v]
    old_val_along_k = torch.einsum("bhk,bhkv->bhv", k_norm, S_prev)
    # 2. 利用结合律避免显式构造 d_k x d_k 矩阵 (I - beta k k^T)：
    #    S_t = gamma * (S_{t-1} - beta * k_t (k_t^T S_{t-1})) + beta * k_t v_t^T
    erased_S = S_prev - torch.einsum("bhk,bhv->bhkv", beta_t * k_norm, old_val_along_k)
    S_t = gamma_t * erased_S + torch.einsum("bhk,bhv->bhkv", beta_t * k_norm, v_t)
    # 3. 用当前查询 q_t 读取新状态: y_t = S_t^T q_t -> [B, H, d_v]
    y_t = torch.einsum("bhk,bhkv->bhv", q_t, S_t)
    return y_t, S_t
```

请注意上述代码第 2 步中的关键工程技巧：**千万不要在代码里真的去构造一个 $d_k \times d_k$ 的矩阵 $I - \beta_t k_t k_t^\top$ 再去做 $O(d_k^2 d_v)$ 的三次矩阵乘**！通过先算向量乘矩阵 $k_t^\top S_{t-1} \in \mathbb{R}^{d_v}$（仅 $d_k d_v$ 次乘加），再做一次秩 1 外积更新，单步状态更新复杂度从 $O(d_k^2 d_v)$ 直接降回与普通线性注意力同阶的 **$O(d_k d_v)$**！

### 自测

1. **复杂度与显存交叉点推导**：考虑一个共 `32` 层的混合架构语言模型，采用 **3:1 的 Gated DeltaNet + 全注意力（8 组 GQA）** 配比（即 24 层 Gated DeltaNet，8 层 GQA）。每层头数均为 $H = 32$，单头键值维度 $d_k = d_v = 128$，GQA 组数 $G = 8$，所有推理状态与缓存均以 BF16（2 字节）存储。
   - 请问在单并发（$B = 1$）自回归解码时，24 层 Gated DeltaNet 的固定状态矩阵总共占用多少 MiB 显存？（$1\text{ MiB} = 2^{20}\text{ bytes}$）它随生成的词元数 $L$ 变化吗？
   - 当上下文长度 $L$ 等于多少个词元时，那 **8 层 GQA 的 KV Cache** 显存占用恰好追平这 **24 层 Gated DeltaNet** 的状态总显存？当扩展到 $L = 131{,}072$（`128K`）时，该 3:1 混合模型相比 32 层纯 GQA 模型节省了百分之多少的序列状态/缓存总显存？
2. **Delta 擦除变式计算**：在 2.3.1 节的 2 维算例中，若在 $t = 3$ 时输入的覆写键 $k_3 = [\frac{\sqrt{2}}{2}, \frac{\sqrt{2}}{2}]^\top$ 与历史键 $e_1, e_2$ **成 $45^\circ$ 夹角（不再正交）**，新值 $v_3 = [100, 0]^\top$，且仍取 $\gamma_3 = 1, \beta_3 = 1$。请手推算出更新后的状态矩阵 $S_3$，并计算此时再查询变量 B（$q = e_2 = [0, 1]^\top$）会读出什么向量？这个现象揭示了线性关联记忆的什么物理本质？

### 参考解答

1. **3:1 混合架构的状态与 KV Cache 显存账本**：
   - **24 层 Gated DeltaNet 的固定状态显存**：每层每头维护一个 $S \in \mathbb{R}^{128 \times 128}$ 的状态矩阵，单层元素数为 $32 \times 128 \times 128 = 2^5 \times 2^7 \times 2^7 = 2^{19}$ 个元素，占 $2^{20}\text{ bytes} = 1\text{ MiB}$。因此 24 层 Gated DeltaNet 的状态总显存恒定为 **$24\text{ MiB}$**，**完全不随序列长度 $L$ 增长**！
   - **追平临界长度 $L^*$**：每层 8 组 GQA 每词元需缓存 $2 \times 8 \times 128 = 2048 = 2^{11}$ 个元素，占 $2^{12}\text{ bytes} = 4\text{ KiB}$。8 层 GQA 每词元合计占 $8 \times 4\text{ KiB} = 32\text{ KiB}$。令 $L^* \times 32\text{ KiB} = 24\text{ MiB} = 24 \times 1024\text{ KiB}$，解得：
     $$L^* = \frac{24 \times 1024}{32} = \mathbf{768\text{ tokens}}$$
     也就是说，当序列极短（$L < 768$）时，Gated DeltaNet 的固定 $d_k \times d_v$ 矩阵其实比 GQA 的 KV Cache 更占空间；但只要序列超过 `768` 个词元，线性状态就开始净赚显存！
   - **`128K`（$L = 131{,}072$）时的节省比例**：
     - 32 层纯 GQA 的 KV Cache $= 32 \times 4\text{ KiB} \times 131{,}072 = 16{,}777{,}216\text{ KiB} = \mathbf{16{,}384\text{ MiB}}$（`16 GiB`）；
     - 3:1 混合模型的总状态显存 $= 24\text{ MiB}\text{ (GDN)} + 8 \times 4\text{ KiB} \times 131{,}072\text{ (8层GQA)} = 24 + 4096 = \mathbf{4{,}120\text{ MiB}}$；
     - 节省比例 $= \frac{16384 - 4120}{16384} \approx \mathbf{74.85\%}$（几乎精准砍掉了四分之三的长序列缓存与解码带宽开销！）。

2. **非正交键覆写手推与串扰物理本质**：
   已知 $S_2 = \begin{bmatrix} 10 & 0 \\ 0 & 20 \end{bmatrix}$，$k_3 = \begin{bmatrix} 1/\sqrt{2} \\ 1/\sqrt{2} \end{bmatrix}$，故投影矩阵为：
   $$I - k_3 k_3^\top = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} - \begin{bmatrix} 0.5 & 0.5 \\ 0.5 & 0.5 \end{bmatrix} = \begin{bmatrix} 0.5 & -0.5 \\ -0.5 & 0.5 \end{bmatrix}$$
   左乘 $S_2$ 并加上 $k_3 v_3^\top = \begin{bmatrix} 1/\sqrt{2} \\ 1/\sqrt{2} \end{bmatrix} \begin{bmatrix} 100 & 0 \end{bmatrix} = \begin{bmatrix} 50\sqrt{2} & 0 \\ 50\sqrt{2} & 0 \end{bmatrix}$：
   $$S_3 = \begin{bmatrix} 0.5 & -0.5 \\ -0.5 & 0.5 \end{bmatrix} \begin{bmatrix} 10 & 0 \\ 0 & 20 \end{bmatrix} + \begin{bmatrix} 50\sqrt{2} & 0 \\ 50\sqrt{2} & 0 \end{bmatrix} = \begin{bmatrix} 5 + 50\sqrt{2} & -10 \\ -5 + 50\sqrt{2} & 10 \end{bmatrix}$$
   此时再查询原本无关的变量 B（$q = e_2 = [0, 1]^\top$），读出的是 $S_3$ 的第二行转置：
   $$S_3^\top e_2 = \begin{bmatrix} -5 + 50\sqrt{2} \\ 10 \end{bmatrix} \approx \begin{bmatrix} 65.71 \\ 10 \end{bmatrix} \neq \begin{bmatrix} 0 \\ 20 \end{bmatrix}$$
   **物理本质诊断**：当写入的新键 $k_3$ 与历史键 $e_2$ 不正交（$k_3^\top e_2 = \frac{1}{\sqrt{2}} \neq 0$）时，沿 $k_3$ 方向的擦除与写入必然在 $e_2$ 方向上投下分量——原本第二分量从 `20` 被擦掉一半变成 `10`，第一分量还被灌进了 $50\sqrt{2} - 5 \approx 65.71$ 的新值串扰！这从代数上直观解释了为什么 $d_k$ 维固定状态矩阵最多只能无串扰地精确存储 $d_k$ 个正交键，一旦长上下文中需要精确区分的相似实体超过状态秩上限，就必须依赖混合架构中保留的那几层全 Softmax 注意力通过指数锐化来兜底检索。

### 本章小结

- **核心演进链条**：矩阵乘法结合律 $(QK^\top)V \to Q(K^\top V)$ 赋予了**朴素线性注意力**“训练并行矩阵乘、解码 $O(1)$ 固定状态递推”的对偶性 $\to$ **Mamba-2（SSD）**加入无状态标量遗忘门 $\gamma_t = f(x_t)$ 解决了历史信息衰减问题并与半可分矩阵分块 Tensor Core 计算对齐 $\to$ **Gated DeltaNet / KDA** 引入在线最小二乘投影擦除算子 $(I - \beta_t k_t k_t^\top)$ 攻克了指定键方向的原地精准覆写。
- **适用条件与失效边界**：只要所有门控参数（$\gamma_t, \beta_t, \alpha_t$）**仅依赖当前输入 $x_t$ 而不依赖历史状态 $S_{t-1}$**，该循环网络就能保持分块并行训练能力。然而受限于固定容量状态矩阵 $d_k \times d_v$ 的秩上限，纯线性/纯 SSM 架构在超长上下文高密度精确检索上必然产生非正交键串扰；**3:1 至 7:1 的“线性层 + 全注意力层”混合架构**是目前兼顾精度、显存与吞吐量的最佳工程甜点。

---

## 3. Dan Fu 硬件感知视角：为什么理论 O(L) 未必快？GPU Megakernels 与循环深度缩放

在上一章推导了各类 $O(L)$ 次二次方架构后，初学者最容易陷入的一个直觉陷阱是：*“既然某新架构的时间复杂度是 $O(L)$，而标准注意力是 $O(L^2)$，那么把它们写进 PyTorch 跑在 H100 GPU 上，$O(L)$ 架构肯定从头到尾比 FlashAttention 快得多吧？”*

现实恰恰相反——在过去几年发表的数十种理论上 $O(L)$ 的次二次方序列模型中，**绝大多数在几千到几万词元的序列长度下，真实 GPU 墙钟运行时间（Wall-clock Time）反而比 $O(L^2)$ 的 FlashAttention 慢好几倍**！结合 Dan Fu（FlashAttention、H3、ThunderKittens 核心作者）在 P18 客座讲座中的全栈硬件剖析，我们从**训练/预填充期的 Tensor Core 算术强度**与**解码期的跨算子 SM 调度气泡**两个层面揭开这一反直觉真相。

### 3.1 为什么纸面上的 O(L) 常常跑不过 FlashAttention？

把一张现代数据中心 GPU（以 NVIDIA H100 SXM5 80GB 为例）拆开看，它并不是一台所有指令平起平坐的抽象图灵机，而是严重偏科的**矩阵乘法专用巨兽**：

1. **Tensor Core 与通用 CUDA Core 之间高达 15 倍的峰值算力鸿沟**：
   - H100 的 **FP16/BF16 Tensor Core（张量核心）** 专门执行形如 $D = A \times B + C$（例如 `64×64×16` 瓦片）的稠密矩阵乘累加（MMA），峰值算力高达 **`989 TFLOPs/s`**（FP8 更是翻倍至 `1979 TFLOPs/s`）；
   - 而所有**不能表达为矩阵乘法**的标量/向量逐元素运算（Elementwise 加减乘除、指数、激活函数、传统逐时间步递推扫描 Scan），只能退回通用的 **FP32/FP16 CUDA Core** 执行，H100 的通用 FP32 算力峰值仅有 **`67 TFLOPs/s`**——**比 Tensor Core 慢了整整 $14.8$ 倍**！
2. **算术强度（Arithmetic Intensity）与 HBM 显存带宽天花板**：
   - H100 的片外 HBM3 显存带宽约为 `3.35 TB/s`。定义一个算子的**算术强度**为“每从 HBM 读写 1 字节数据所执行的浮点运算次数（FLOPs / Byte）”。要喂饱 H100 的 Tensor Core，算子的算术强度必须达到 $\frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx \mathbf{295\text{ FLOPs/Byte}}$（即著名的 Roofline 屋顶线拐点）！
   - **FlashAttention 为什么极快？** 尽管它是 $O(L^2 d)$，但它在片上 SRAM 内部做的全是大块 `64×128` 乘 `128×64` 的纯正矩阵乘法，95% 以上的计算落在 `989 TFLOPs/s` 的 Tensor Core 上，且中间注意力矩阵完全不落盘 HBM，算术强度轻松突破 `300+ FLOPs/Byte`，实测利用率高达峰值的 `60%–75%`。
   - **朴素 $O(L)$ 架构死在哪里？** 如果一个 $O(L)$ 递推模型（例如早期未做分块矩阵化的逐元素 RNN 或状态展开型 SSM）在每个时间步把形状为 `[B, L, d, N_state]` 的扩展隐藏状态写回 HBM 再读出，它的算术强度往往只有可怜的 `2–10 FLOPs/Byte`，不仅完全用不上 Tensor Core，还会把 `3.35 TB/s` 的 HBM 带宽瞬间堵死！

> [!important] 硬件感知序列架构设计的两条铁律
> 1. **训练与 Prefill 期必须“分块矩阵化（Chunkwise Matmul）”**：这也是为什么第 2 章中 **Mamba-2（SSD）**与 **Gated DeltaNet** 要千方百计把循环递推转化为长度为 $C=64/128$ 的分块半可分矩阵乘法——唯有把 $90\%$ 以上的运算凑成 Tensor Core 原生支持的块矩阵乘，并把块间状态 $S_t$ 锁在片上 SRAM 中不写回 HBM，$O(L)$ 架构才能在 $L > 4\text{K} \sim 8\text{K}$ 后真正从墙钟时间上反超 FlashAttention！
> 2. **解码期必须消除“逐算子内核启动与尾部掉队气泡”**：到了每次只生成 1 个词元的自回归解码阶段，算术强度天然掉到 `1–2 FLOPs/Byte`（彻底受限于 HBM 带宽），此时决定速度的不再是 FLOPs，而是**能否把 HBM 带宽一滴不剩地吃干榨净**。

### 3.2 把整张 GPU 视为异步分布式系统：ThunderKittens 与全层融合 Megakernels

Dan Fu 在 P18（`00:34:20–00:41:50`）展示了他们在解码推理上的震撼发现：为什么即便用了高度优化的 vLLM 或 SGLang，单并发或小批次解码时 GPU 的实测 HBM 带宽利用率往往还不到峰值的 `40%`？

原因出在我们编写深度学习框架的传统习惯——**“一个算子对应一个独立的 GPU 内核（One Kernel per Operator）”**。以 Llama 单层解码为例，常规引擎依次在主机侧排入一串独立内核：`RMSNorm` $\to$ `QKV Matmul` $\to$ `RoPE` $\to$ `Attention (GQA)` $\to$ `O_proj` $\to$ `RMSNorm` $\to$ `Up/Gate Proj` $\to$ `SiLU` $\to$ `Down Proj`。在 H100 的 **132 个流式多处理器（SMs）**（B200 为 **148 个 SMs**）上，这种切分制造了两类巨大的空白等待气泡：

1. **内核启动与排空壁垒（Kernel Launch & Teardown Overhead）**：前一个内核必须等**所有 132 个 SM** 上的最后一个线程块全部算完退出并把结果刷回 HBM，下一个内核才能启动并重新从 HBM 把激活读回寄存器；
2. **长短请求混批的尾部掉队效应（Tail Effects / Stragglers）**：在线上连续批处理（Continuous Batching）中，同一批次里既有刚聊了 `200` 个词元的短请求，也有挂着 `64,000` 个词元 KV Cache 的重度长请求。分配到短请求的 SM 几微秒就干完了活，却只能空转干等处理长请求的少数几个 SM 跑完整个注意力内核！

![传统逐算子内核边界导致的SM尾部空闲气泡与ThunderGQA融合巨核对比](assets/Lec04-注意力替代方案与混合专家模型/p18_megakernel_sm_bubbles_fusion.png)

来源时间：[00:37:42–00:38:25](https://www.bilibili.com/video/BV1msTD6CE6j?p=18&t=2262) — 读图要点：横轴为时间、纵轴为 GPU 上的全部 SM 处理器编号。上图（BAD）在未融合逐算子执行时，左侧短任务完成后大片 SM 陷入白色空闲等待长尾任务；下图（GOOD）通过单一融合巨核（Megakernel / ThunderGQA）在 SM 间做基于 HBM 信号量的细粒度异步重叠调度，彻底消除了内核启动间隙与尾部空闲，仅注意力推理即提速 `1.3–1.7x`。

为此，Dan Fu 与斯坦福团队基于自研底层内核库 **ThunderKittens**（比 Triton 更贴近硬件寄存器与异步张量内存加速器 TMA 指令），提出了激进的 **全层乃至全模型融合巨核（Whole-Model Megakernels）**：**不再把 GPU 看作每次跑一条指令的同步设备，而是把 132 个 SM 看作一个拥有共享内存信号量的片上异步分布式系统**，将整层甚至整个模型的有向无环图（DAG）编译进**唯一一个常驻巨核**！

在 P18（`00:38:45–00:40:40`）展示的指令时间线追踪中，巨核实现了传统框架绝对做不到的跨算子流水重叠：
- **QKV 计算与历史 KV Cache 预取重叠**：当一部分 SM 还在计算当前词元的 `QKV 投影 + RoPE 旋转` 时，空闲出来的 SM **根本不用等新查询 $q_t$ 算完，就已经提前从 HBM 异步把历史 KV Cache 搬进片上缓存**；新 $q_t$ 一出炉立刻在片上完成点积！
- **注意力归约与下游 `O_proj` 权重加载重叠**：在注意力最后一步跨块归约尚未彻底收尾前，负责下游 `O_proj` 矩阵乘的线程就已经提前把 `O_proj` 的权重矩阵从 HBM 预取到位！

![Megakernel在H100与B200上逼近物理带宽光速极限的Llama解码吞吐实测](assets/Lec04-注意力替代方案与混合专家模型/p18_megakernel_h100_b200_throughput.png)

来源时间：[00:40:58–00:41:35](https://www.bilibili.com/video/BV1msTD6CE6j?p=18&t=2458) — 读图要点：在 Llama-1B（BF16，Batch-Size 1）单步解码基准上，青色柱 Megakernel 的每秒前向步数（Fwd/s）大幅碾压紫色 vLLM 与橙色 SGLang，在 H100 上达成了 **72% 的物理峰值显存带宽利用率**——逼近硅片物理定律允许的“光速极限（Speed of Light）”。

> [!warning] Megakernel 的工程代价与边界（P18 问答 `01:03:25–01:11:25`）
> 既然巨核这么快，为什么不是所有模型一夜之间全换上全模型巨核？Dan Fu 幽默地坦言其代价是**“内核工程师的血、汗与眼泪（blood, sweat, and tears）”**：一位顶尖全职内核工程师花一年时间手写调优的单一硬件巨核，可能只适配 Batch Size `1–16`，一旦变成 `17` 调度图就得推倒重排（团队正在攻关编译器自动生成）。不过在多卡通信融合领域，把 NVLink 跨卡通信指令直接融合进局部关键层（例如 DeepSeek 开源的 MoE 分发合并通信计算融合内核 DeepEP）已展现出极高的工业性价比。

### 3.3 用状态空间谱理论驯服参数复用：循环深度架构（Parcae）与三维缩放定律

在理解了“解码受限于权重+缓存的 HBM 显存容量与带宽”后，Dan Fu 在 P18 后半场（`00:42:00–01:00:30`）提出了一个与第 4 章 MoE 恰好构成对偶的架构新问题：
- **MoE（混合专家）**是在**固定单 token 计算量（FLOPs）**的前提下，疯狂增加稀疏参数量（消耗更多 HBM 存权重）；
- 反过来，如果我们受限于边缘端显卡或片上仅 `250 MB` SRAM 的超高速推理芯片（如 Groq LPU、Cerebras），**想死死固定甚至缩小模型的参数体积（省下宝贵的显存留给 KV Cache 或全塞进片上 SRAM），能否通过让激活值在同一个 Transformer 块里循环跑 $T$ 圈（参数复用 Parameter Reuse / Looped Transformers）来换取更强的推理与表达能力？**

这个被称为**循环深度模型（Recurrent Depth Models, RDM）**的方向在理论上极具诱惑力，但此前所有尝试者在扩大规模训练时都撞上了同一场噩梦：**极端超参数不稳定**！在 P18 展示的学习率扫描实验中，普通循环 Transformer 在 `2e-4` 到 `1e-3` 的常规学习率区间内**十次有九次直接发散成 `NaN`**，损失曲线剧烈抽搐爆出巨型尖峰（Loss Spikes），循环隐藏状态的范数甚至失控飙升至惊人的 **$10^{19}$**！

为什么普通的残差连接 $h_{t+1} = h_t + \mathcal{R}(h_t, e)$ 在非循环的 32 层独立权重 Transformer 里稳如泰山，一旦把同一组权重循环复用 $T = 16$ 次就瞬间炸毁？Dan Fu 团队在新作 **Parcae**（发音 *Par-see*，取自古罗马命运三女神；注意原片自动字幕误识为“Parse / 解析模型”）中，巧妙搬出第 2 章的**状态空间模型（SSM）线性动力系统理论**一举破案！

![Parcae用SSM零阶保持负对角矩阵约束谱半径小于1稳定循环Transformer](assets/Lec04-注意力替代方案与混合专家模型/p18_parcae_ssm_spectral_stability.png)

来源时间：[00:51:18–00:52:00](https://www.bilibili.com/video/BV1msTD6CE6j?p=18&t=3078) — 读图要点：将复杂的注意力+FFN 非线性块打包为微扰项 $\mathcal{R}(h_t, e)$ 后，循环残差骨架简化为线性时不变（LTI）状态空间方程；底部表格对比了三种残差参数化的谱半径 $\rho(\bar{A})$——传统直接相加 $\bar{A}=I$（$\rho=1$，临界不稳定）、拼接线性映射 $\bar{A} \in \mathbb{R}^{d_h\times d_h}$（$\rho \in \mathbb{R}$ 可能大于 1，指数爆炸），以及 Parcae 采用的零阶保持负指数对角阵 $\bar{A} = \operatorname{ZOH}(\operatorname{Diag}(-\exp(\mathbb{R}^{d_h})))$（严格保证 $\rho(\bar{A}) < 1$，渐近稳定！）。

让我们重现 Dan Fu 课上的精彩线性化稳定性推导：
设进入循环块之前的初始嵌入注入特征为 $e \in \mathbb{R}^{d_e}$，第 $t$ 次循环迭代（$t = 1, \dots, T$）的隐藏状态为 $h_t \in \mathbb{R}^{d_h}$，包裹了多头注意力、SwiGLU 与归一化的复杂非线性残差块记为 $\mathcal{R}(h_t, e)$。一般化的循环迭代格式可写为：

$$
h_{t+1} = \bar{A} h_t + \bar{B} e + \mathcal{R}(h_t, e)
$$

- $\bar{A} \in \mathbb{R}^{d_h \times d_h}$：跨循环步的残差状态转移矩阵；
- $\bar{B} \in \mathbb{R}^{d_h \times d_e}$：初始锚点特征 $e$ 在每轮循环中的持续注入变换矩阵；
- $\mathcal{R}(h_t, e) \in \mathbb{R}^{d_h}$：单步非线性 Transformer 子块带来的增量修正。

实证测量表明，单步非线性块 $\mathcal{R}$ 的相对幅值很小，真正主导 $T$ 步迭代后数量级演化的是线性骨架 $h_{t+1} \approx \bar{A} h_t + \bar{B} e$。用高中等比数列求和即可写出它在第 $t+1$ 步的精确闭式解：

$$
h_{t+1} = \bar{A}^{t} h_1 + \left(\sum_{n=0}^{t-1} \bar{A}^{n}\right) \bar{B} e
$$

决定矩阵高次幂 $\bar{A}^t$ 命运的核心物理量，正是矩阵 $\bar{A}$ 的**谱半径（Spectral Radius）** $\rho(\bar{A}) = \max_i |\lambda_i(\bar{A})|$（最大特征值模长）：
- **前人方案一（拼接/自由可学习矩阵 Concatenation）**：让网络自由学习稠密矩阵 $\bar{A}$。训练中只要某一个特征值漂移到 $\lambda = 2$，循环 $T = 16$ 次后该方向上的激活就会被无情放大 $2^{16} = \mathbf{65{,}536}$ 倍！若紧接着在块尾套一层 LayerNorm 强行把膨胀到 $10^{19}$ 的向量压回单位球面，反向传播时“指数膨胀 vs 归一化强压”两股相反力量激烈对撞，立刻表现为灾难性的梯度爆炸与 Loss Spikes！
- **前人方案二（恒等相加 Addition，$\bar{A} = I$）**：此时 $\rho(I) = 1$，属于控制论中的**临界稳定（Marginally Stable）**——随机游走噪声与恒定注入 $\sum_{n=0}^{t-1} I^n \bar{B} e = t \bar{B} e$ 仍随循环步数线性发散，稍调大学习率即失控。
- **Parcae 的 SSM 稳定化方案**：直接引入 S4/Mamba 状态空间模型中的**零阶保持（ZOH）负实部对角参数化**！令连续时间对角阵为 $A = -\operatorname{Diag}(\exp(a))$（其中 $a \in \mathbb{R}^{d_h}$ 为任意无约束可学习参数，加负指数确保对角元严格小于 $0$），配离散步长 $\Delta > 0$，则离散状态转移矩阵为：

$$
\bar{A} = \exp(\Delta A) = \operatorname{Diag}\!\left(\exp(-\Delta e^{a_1}),\, \dots,\, \exp(-\Delta e^{a_{d_h}})\right) \implies 0 < \bar{A}_{ii} < 1 \implies \rho(\bar{A}) < 1
$$

同时在初始注入向量 $e$ 进入 $\bar{B}$ 前施加简单的层归一化（Linear Norm）约束范数。由于 $\rho(\bar{A}) < 1$ 在整个参数空间上**恒成立**，哪怕不用块尾残差强行归一化，$\bar{A}^t$ 也严格收缩有界，几何级数 $\sum_{n=0}^{t-1} \bar{A}^n$ 稳稳收敛于 $(I - \bar{A})^{-1}$！

![Parcae消除10的19次方状态范数爆炸与损失尖峰的实测训练曲线](assets/Lec04-注意力替代方案与混合专家模型/p18_parcae_norm_and_loss_stability.png)

来源时间：[00:52:18–00:53:22](https://www.bilibili.com/video/BV1msTD6CE6j?p=18&t=3138) — 读图要点：在其它循环模型普遍崩溃的高学习率 `LR = 6e-4` 下，右图显示无约束基线（橙线）的循环状态范数迅速爆炸至 $10^{19}$，强制加残差归一化（蓝线 Res Norm）虽压住了表面范数却在左图引发剧烈损失尖峰；唯有满足 $\rho(\bar{A})<1$ 的 Parcae（红线）状态范数自然平滑有界，训练损失全程单调平滑下降，并在 WikiText、LAMBADA、ARC 等基准上全面超越同参数稠密 Transformer 与前代 RDM！

更深远的是，稳定了训练之后，Dan Fu 团队在 `140M` 与 `370M` 规模上跑出了扩展 Chinchilla 定律的**三维联合缩放定律（参数量 $N$、训练词元数 $D$、循环深度 $T$）**（P18 `00:54:20–00:59:35`）：
- **在固定参数量 $N$（即固定模型显存体积）时**：随着训练数据量 $D$ 的增加，最优循环次数 $T^*$ 也应按幂律同步增加——即为了把有限参数里的表达潜力榨干，数据越多越值得多循环几圈；
- **在固定总训练算力（ISO-FLOPs）与相同参数量下**：适当减少单遍走过的数据量、把省下的算力拿来增加循环次数 $T$，能取得比传统固定深度（$T=1$）Transformer **更低的验证集损失与更高的下游任务得分**！

### 自测

1. **GPU Roofline 算术强度诊断**：在 NVIDIA H100 GPU（FP16 Tensor Core 峰值算力 `989 TFLOPs/s`，FP32 CUDA Core 峰值算力 `67 TFLOPs/s`，HBM 显存带宽 `3.35 TB/s`）上，比较处理序列长度 $L = 8192$、头维度 $d_h = 128$（BF16，每元素 2 字节）的两个单头序列算子：
   - **算子甲（朴素逐时间步状态展开扫描）**：每步在 HBM 中读写一次 $128 \times 128$ 的状态矩阵 $S_t$（读 $S_{t-1}$、写 $S_t$），每步做约 $4 d_h^2$ FLOPs 的逐元素乘加（只能跑在 CUDA Core 上）。求算子甲的**算术强度（FLOPs/Byte）**及其在 H100 上的理论最快吞吐上限（以 TFLOPs/s 计）！
   - **算子乙（分块大小 $C = 64$ 的 Mamba-2 / Gated DeltaNet 分块 Tensor Core 内核）**：把状态 $S_t$ 全程留在片上 SRAM，仅在每个长度为 $64$ 的块结束时向 HBM 读写或跨块传递一次（或者完全在 SRAM 内流转，仅从 HBM 读一遍 $Q, K, V$、写一遍输出 $Y$，总 HBM 流量仅为 $4 \times L \times d_h \times 2\text{ bytes}$），总计算量约为 $4 L d_h^2$ FLOPs 且跑在 Tensor Core 上。求算子乙的算术强度，并判断它是受限于显存带宽还是受限于算力？它的理论吞吐上限是算子甲的多少倍？
2. **循环深度谱半径计算**：在循环深度模型 $h_{t+1} = \bar{A} h_t + \bar{B} e$（暂忽略微扰 $\mathcal{R}$，设初始 $h_1 = \mathbf{0}$）中，设循环步数 $T = 16$，注入项 $\|\bar{B} e\|_2 = 1$：
   - 若自由学习的对称矩阵 $\bar{A}$ 最大特征值为 $\lambda_{\max} = 1.5$（且 $\bar{B}e$ 恰好落在该特征向量方向上），求经过 $16$ 步循环后输出 $h_{17}$ 的范数 $\|h_{17}\|_2$（保留整数量级）；
   - 若改用 Parcae 的零阶保持参数化 $\bar{A} = \operatorname{Diag}(\exp(-\Delta e^a))$，其中某通道学习到 $a_i = 0$、步长 $\Delta = 0.2$，求该通道的特征值 $\bar{A}_{ii}$ 以及当循环次数 $T \to \infty$ 时该通道状态幅值的严格渐近上界！

### 参考解答

1. **算子甲 vs 算子乙的硬件 Roofline 账本**：
   - **算子甲（逐时间步读写 HBM 状态）**：
     - 单步计算量 $= 4 \times 128^2 = 65{,}536\text{ FLOPs}$；
     - 单步仅读写状态矩阵 $S_{t-1}, S_t$ 的 HBM 流量就高达 $2 \times 128^2 \times 2\text{ bytes} = 65{,}536\text{ bytes}$（尚未计 $q_t, k_t, v_t$）；
     - 算术强度 $\mathrm{AI}_{\text{甲}} \approx \frac{65536\text{ FLOPs}}{65536\text{ Bytes}} = \mathbf{1.0\text{ FLOP/Byte}}$！
     - 根据 Roofline 模型，带宽限制下的算力天花板为 $\mathrm{AI}_{\text{甲}} \times \mathrm{BW}_{\text{HBM}} = 1.0 \times 3.35\text{ TB/s} = \mathbf{3.35\text{ TFLOPs/s}}$（甚至连 `67 TFLOPs/s` 的 CUDA Core 都喂不饱 $5\%$，更别提 Tensor Core 了！）。
   - **算子乙（SRAM 驻留 + 分块 Tensor Core 矩阵乘）**：
     - 全序列总计算量 $= 4 L d_h^2$ FLOPs；
     - 全序列总 HBM 读写流量（读 $Q, K, V$ 三个张量、写 $Y$ 一个张量）$= 4 L d_h \times 2\text{ bytes} = 8 L d_h\text{ bytes}$；
     - 算术强度 $\mathrm{AI}_{\text{乙}} = \frac{4 L d_h^2}{8 L d_h} = \frac{d_h}{2} = \frac{128}{2} = \mathbf{64\text{ FLOPs/Byte}}$（若计入前向投影或稍大头维度会更高）；
     - 在 `3.35 TB/s` 带宽下，算子乙的理论可达成有效算力天花板跃升至 $64 \times 3.35 = \mathbf{214.4\text{ TFLOPs/s}}$（若只做带宽受限对比，已完全突破 CUDA Core 峰值并吃进 Tensor Core 区间），理论吞吐上限是算子甲的 **$214.4 / 3.35 = 64$ 倍**！
   - *诊断启示*：同样的数学递推方程、同样的 $O(L d_h^2)$ 总 FLOPs，仅仅因为**状态有没有锁在 SRAM** 以及**算子能不能跑在 Tensor Core**，在真实 H100 上的速度就能相差几十乃至上百倍！

2. **循环深度谱半径与渐近上界计算**：
   - **当 $\lambda_{\max} = 1.5$ 时**：由闭式解 $h_{17} = \left(\sum_{n=0}^{15} \bar{A}^n\right) \bar{B} e$，沿着特征值 $1.5$ 的特征向量方向，放大倍数为等比级数和：
     $$\|h_{17}\|_2 = \sum_{n=0}^{15} (1.5)^n = \frac{1.5^{16} - 1}{1.5 - 1} = 2 \times (656.84 - 1) \approx \mathbf{1{,}312}$$
     （仅仅 $\lambda = 1.5$ 循环 16 步就放大了上千倍；若是课上举的 $\lambda = 2$，则高达 $2^{16}-1 = 65{,}535$ 倍！）
   - **改用 Parcae 零阶保持参数化（$a_i = 0, \Delta = 0.2$）**：
     - 该通道离散特征值 $\bar{A}_{ii} = \exp(-\Delta e^{a_i}) = \exp(-0.2 \times e^0) = e^{-0.2} \approx \mathbf{0.8187} < 1$；
     - 当循环次数 $T \to \infty$ 时，无穷等比级数严格收敛于：
       $$\lim_{T \to \infty} \sum_{n=0}^{T-1} (e^{-0.2})^n = \frac{1}{1 - e^{-0.2}} \approx \frac{1}{1 - 0.8187} \approx \mathbf{5.517}$$
       无论循环 16 次还是 10,000 次，激活幅值永远被死死钉在 `5.52` 以内，绝对不会发生数值爆炸！

### 本章小结

- **算法与硬件协同原则**：渐近大 $O$ 复杂度只决定极长序列的斜率，而 **Tensor Core 利用率、HBM-SRAM 算术强度以及跨算子 SM 气泡**决定了真实墙钟速度。训练/预填充期依靠分块矩阵化（FlashAttention、Mamba-2 SSD），低延迟解码期依靠常驻融合巨核（Megakernels / ThunderKittens）重叠访存与计算。
- **循环深度缩放（Parcae）**：当硬件显存受限、追求极致参数效率时，通过零阶保持负对角矩阵约束状态转移谱半径 $\rho(\bar{A}) < 1$，可彻底根治循环 Transformer 的激活爆炸与损失尖峰，开启独立于参数量和数据量之外的“循环计算深度”第三扩展维。

---

## 4. 混合专家模型（MoE）核心架构：稀疏路由机制与细粒度共享专家演进

前文所有努力都在回答第一个大问题——如何高效地在序列位置之间传递信息（改造 Attention）。现在，我们转向 P4 后半场（`00:34:20–01:26:20`）与 `diy-llm` 第 5 章的核心主角——**混合专家模型（Mixture of Experts, MoE）**，看看现代前沿万亿级大模型是如何改造前馈网络（FFN/MLP）的。

### 4.1 解耦“总参数容量”与“单 Token 计算 FLOPs”的核心动机与实证优势

Tatsunori Hashimoto 给出了一个极其朴素却直击本质的 MoE 心智模型：**“从概念上讲，你可以把 MoE 直接理解为一个参数效率高得惊人的超级 MLP 替代品。”**

回顾标准稠密 Transformer 块：词元经过注意力层与归一化后，进入一个巨大的前馈网络 $\operatorname{FFN}(u_t)$（知识记忆与非线性特征变换的主力载体，通常占据整层参数的 $2/3$ 以上）。在稠密架构里，哪怕你把 FFN 扩宽 4 倍以存储全人类百科与多语种代码知识，**每一个输入词元在前向和反向传播时都必须原原本本乘过这 4 倍的全部权重**，训练时间与推理成本立刻暴涨 4 倍。

![稠密Transformer与稀疏MoE架构对比：用多个并行FFN加选择器替换单一FFN](assets/Lec04-注意力替代方案与混合专家模型/moe_dense_vs_sparse_ffn.png)

来源时间：[00:35:35–00:36:48](https://www.bilibili.com/video/BV1msTD6CE6j?p=4&t=2135) — 读图要点：源自 Switch Transformer（Fedus et al. 2022）的经典对照——左图稠密模型每层只有一个 FFN；右图稀疏 MoE 层复制出 $E$ 个结构相同但参数完全独立的专家前馈网络（`FFN 1` $\dots$ `FFN 4`），由极轻量的路由器为每个输入词元动态激活其中 1 个（或少数 $K$ 个）专家，从而拥有 $4\times$ 的参数容量却只需支付 $1\times$ 的单词元 FFN 计算成本！

让我们把这一**“参数容量与激活计算量解耦”**的核心不变量写清楚：
设某层共有 $E$ 个结构相同的专家 FFN，单个专家的参数量为 $P_{\text{exp}}$（例如 $3 d \cdot d_{ff}$，对应 SwiGLU 的三个矩阵），路由器每次仅激活其中 $K$ 个专家（$1 \le K \ll E$），路由门控矩阵本身仅含 $d \times E$ 个参数（当 $E \ll d_{ff}$ 时占比不到 $0.1\%$，可忽略）：
- **该层总参数存储容量**：$P_{\text{total}} \approx E \cdot P_{\text{exp}}$（随专家总数 $E$ **线性增长**）；
- **单个词元前向激活参数量与 FLOPs**：$P_{\text{active}} \approx K \cdot P_{\text{exp}}$，单词元计算量 $\approx 2 K \cdot P_{\text{exp}}$（仅取决于激活数 $K$，**与总专家数 $E$ 完全无关**！）。

一个自然的问题是：**“只增加沉睡在显存里的稀疏参数、完全不增加每个词元的计算 FLOPs，模型的智能真的会凭空变强吗？”**
无论是在 Google 的 **Switch Transformer**（Fedus et al. 2022）还是 AI2 全开源可复现的 **OLMoE**（Muennighoff et al. 2024）严谨对照实验中，答案都是压倒性的“**是的，而且收益巨大**”：

![Switch Transformer与OLMoE同计算预算下稀疏MoE对比稠密模型的训练加速实证](assets/Lec04-注意力替代方案与混合专家模型/moe_olmoe_training_speedup.png)

来源时间：[00:38:22–00:39:00](https://www.bilibili.com/video/BV1msTD6CE6j?p=4&t=2302) — 读图要点：左图显示固定单 token 激活参数不变，将专家数从稠密基线扩展至 32、64、128 个专家时，相同训练时间下达到相同负对数困惑度获得了最高 **7 倍加速**；右图 OLMoE 在 128 张 H100 上严格对比 `1.3B` 激活参数（总参 `6.9B`）的 MoE（蓝线）与 `1.3B` 稠密模型（红线），MoE 仅用 **约 $1/3$ 的训练词元（FLOPs）** 和 **约 $1/2$ 的真实墙钟训练时间** 就追平了稠密模型的 C4 验证损失与 HellaSwag 下游准确率！

> [!note] 延伸背景：为什么 MoE 直到 2024 年后才全面统治大模型界？以及中国开源团队的引领作用
> Tatsunori Hashimoto 在课上（`00:40:40–00:47:30`）做了非常坦诚的行业回顾：尽管 Google 早在 2017–2022 年就发表了 Shazeer MoE、GShard、Switch Transformer 和 ST-MoE，但早期开源社区几乎清一色都在训 Llama 式的稠密模型，因为 MoE 的分布式基础设施、负载均衡与训练稳定性门槛极高（而且把注意力头也做成 MoE 的尝试如 MoA / JetMoE 很难驯服，工业界共识是**只把 FFN 层替换为 MoE**）。真正扭转全球开源界风向的，是以 **DeepSeek（从早期 DeepSeekMoE 16B 到 V2、V3、R1）**、**阿里通义千问（Qwen1.5-MoE-A2.7B 以 2.7B 激活参数击败众多 7B 稠密模型，直至 Qwen3/3.5）**、**面壁 MiniCPM-MoE** 与 **智谱 GLM** 为代表的中国研究团队——他们不仅通过严谨的消融论文公开了细粒度与共享专家黄金配方，更用实打实的顶尖前沿模型证明了稀疏 MoE 在训练与推理总拥有成本（TCO）上的压倒性优势。如今超过一定规模的前沿大模型（包括 Mixtral、DBRX、Grok、Llama-4、GPT-OSS、DeepSeek-V3、Qwen3.5）几乎已全员转向 MoE。

### 4.2 路由机制全景：词元选择（Token Choice）vs 专家选择（Expert Choice）与门控公式演进

按照 P4 讲师建立的设计空间坐标系，设计一个 MoE 模型共有三大自由度：**（1）路由函数（Routing Function）**、**（2）专家尺寸与结构粒度（Expert Sizes & Shared Experts）** 以及 **（3）训练均衡目标（Training Objectives）**。我们先攻克第一个核心组件——路由器到底怎么把词元分给专家？

#### 4.2.1 三大分配范式对比与自回归因果性陷阱

给定一个批次展平后的 $N$ 个有效词元隐藏向量矩阵 $U \in \mathbb{R}^{N \times d}$（第 $t$ 行为词元 $u_t^\top \in \mathbb{R}^{1 \times d}$）以及 $E$ 个候选路由专家，最轻量的路由器就是一个没有偏置（或带动态偏置）的单层线性投影矩阵 $W_g = [e_1, e_2, \dots, e_E] \in \mathbb{R}^{d \times E}$——其中每一列 $e_i \in \mathbb{R}^d$ 代表第 $i$ 个专家在特征空间中的“原型质心向量（Expert Centroid）”。计算内积打分表 $Z = U W_g \in \mathbb{R}^{N \times E}$（第 $t$ 行第 $i$ 列 $z_{t,i} = u_t^\top e_i$）并转为亲和度表 $S \in \mathbb{R}^{N \times E}$ 后，拿这张 $N \times E$ 的二维表格做选择共有三种截然不同的切法：

![三种MoE路由分配范式对比：词元选专家、专家选词元与全局最优化匹配](assets/Lec04-注意力替代方案与混合专家模型/token_vs_expert_choice_overview.png)

来源时间：[00:48:24–00:49:00](https://www.bilibili.com/video/BV1msTD6CE6j?p=4&t=2904) — 读图要点：同一张“Tokens $\times$ Experts”二维打分矩阵上，左图 **Token chooses expert（词元选择 TC）** 沿每一列（每个词元）挑分数最高的 Top-$K$ 个专家；中图 **Expert chooses token（专家选择 EC）** 沿每一行（每个专家）挑分数最高的 Top-$C$ 个词元；右图 **Global routing via optimization** 通过求解线性分配（最优传输）全局联合指派。

结合 P4 课堂消融与 `diy-llm` 3.1 节的详细对比，我们把这几类路由机制的要害一次辨清：

1. **词元选择（Token Choice, TC — 当前工业界绝对主流共识）**：
   - **机制**：每个词元 $t$ 独立在 $E$ 个专家中挑出亲和度最高的 $K$ 个专家。总分配次数严格等于 $N \cdot K$。
   - **优缺点**：天然满足**逐词元独立性与自回归因果性**（当前词元去哪个专家只取决于它自己的向量 $u_t$，绝不依赖批次里的其他词元或未来词元！）；缺点是没有任何硬性机制阻止所有词元一窝蜂全挑同一个热门专家，导致严重的**专家负载失衡**（需靠第 5 章的负载均衡策略解决）。
2. **专家选择（Expert Choice, EC，Zhou et al. 2022）**：
   - **机制**：反客为主，让每个专家 $i$ 各自从当前批次的 $N$ 个词元里挑出最匹配自己的前 $C$ 个词元。
   - **优缺点**：每个专家分到的词元数**天生绝对相等（恒为 $C$）**，完全不存在专家过载或丢词；而且重点词元可以被多个专家同时选中精加工，简单虚词则可能一个专家都不选、直接走残差跳过，实现动态算力分配！
   - **为什么几乎所有现代大模型最终都放弃了 EC 而选 TC？** 有两个致命硬伤：
     - 第一，**违反自回归解码因果律（Causality Violation）**！在整段序列训练时，位置 $t$ 能不能挤进第 $i$ 个专家的前 $C$ 名，取决于整段序列里**后面位置 $t+1 \dots L$ 的未来词元得分有多高**（提前泄露未来信息！）；更糟的是，到了自回归单步解码且 `Batch Size = 1` 时，当前总共只有 $1$ 个新词元，专家根本没法“跨位置挑词元”！
     - 第二，P4 幻灯片（`00:49:15`）展示的 **OLMoE 严格对照实验**证实：在完全相同的参数与激活 FLOPs 下，标准词元选择（TC）在 C4 验证集损失、HellaSwag 和 MMLU 下游基准上**全面优于专家选择（EC）**。
3. **其他非主流/特殊场景路由路线**：
   - **哈希路由（Hash / LSH Routing）**：直接按词元 ID 查固定随机哈希表（Hash Layers）或对隐藏向量做局部敏感哈希随机超平面投影取符号（LSH-MoE，见 `diy-llm` 3.1 节）。优点是零路由参数、绝对不会发生训练坍塌；缺点是缺乏高层语境自适应分工能力。不过注意一个极新的前沿动态（`diy-llm` 5.2 节）：**DeepSeek-V4** 在模型最浅的前 3 层特意将稠密 FFN 换成了**按输入 Token ID 查表的预设 Hash MoE**——因为最浅层的词元表示尚未融入深层上下文且训练早期分布非平稳噪声大，直接用零开销的 Token-ID 哈希路由反而既扩充了词表级知识容量又避开了浅层路由震荡！
   - **强化学习路由（REINFORCE，Bengio 2013 / Clark et al. 2020）**与**全局线性分配（BASE Layers，Lewis et al. 2021）**：前者因策略梯度方差太大收敛慢，后者因跨卡求解匈牙利/最优传输匹配通信代价过高，均未进入大规模生产主流。

#### 4.2.2 主流 Top-$K$ 门控方程的三种精细变体（先 Softmax、后 Softmax 与 Sigmoid）

哪怕同属“词元选择 Top-$K$”，不同开源模型在**“归一化函数放在 `TopK` 之前还是之后、用 Softmax 还是 Sigmoid”**上也有决定梯度生死的关键差异！让我们对照 P4 幻灯片（`00:53:20–00:54:15`）逐字看清：

![Top-K门控路由精确数学方程与DeepSeek及Mixtral归一化顺序对比](assets/Lec04-注意力替代方案与混合专家模型/topk_routing_equations.png)

来源时间：[00:53:20–00:54:15](https://www.bilibili.com/video/BV1msTD6CE6j?p=4&t=3200) — 读图要点：引用自 DeepSeekMoE（Dai et al. 2024）的标准方程——首先通过内积与归一化算得亲和分数 $s_{i,t}$，随后仅保留前 $K$ 大位置的门控权重 $g_{i,t}$ 对专家输出加权求和并叠加上残差 $u_t^l$；右侧批注特别区分了 DeepSeek V1-V2（先全局 Softmax 再取 Top-$K$）与 Mixtral / DBRX（先取 Top-$K$ 再在入选的 $K$ 个专家内部做 Softmax）。

设第 $l$ 层注意力之后的词元隐藏向量为 $u_t^l \in \mathbb{R}^d$，第 $i$ 个路由专家的前馈网络为 $\operatorname{FFN}_i(\cdot)$、专家路由质心向量为 $e_i^l \in \mathbb{R}^d$（共 $N_r$ 个路由专家），则 MoE 层的输出 $h_t^l \in \mathbb{R}^d$ 统一表达为：

$$
h_t^l = u_t^l + \sum_{i=1}^{N_r} g_{i,t} \operatorname{FFN}_i(u_t^l)
$$

- $u_t^l \in \mathbb{R}^d$：进入 MoE 子层前的残差流主干特征（实际计算 $\operatorname{FFN}_i$ 与路由内积前通常会先过一层 RMSNorm）；
- $g_{i,t} \in [0, 1]$：词元 $t$ 分配给第 $i$ 个专家的稀疏门控标量权重（绝大部分未入选专家的 $g_{i,t} = 0$，因此程序根本不需要调用那些专家的 $\operatorname{FFN}_i$！）。

围绕如何从原始内积 $z_{i,t} = (u_t^l)^\top e_i^l$ 算出 $g_{i,t}$，工业界演进出了三代经典写法：

1. **变体 A：先全局 Softmax，再截断 Top-$K$（Switch Transformer、DeepSeek-V1/V2、Qwen1.5-MoE）**：

$$
s_{i,t} = \frac{\exp(z_{i,t})}{\sum_{j=1}^{N_r} \exp(z_{j,t})}, \qquad g_{i,t} = \begin{cases} s_{i,t}, & s_{i,t} \in \operatorname{Topk}(\{s_{j,t}\}_{j=1}^{N_r},\, K) \\ 0, & \text{otherwise} \end{cases}
$$

   - *特点*：入选的 $K$ 个权重之和 $\sum_i g_{i,t} < 1$（也可再除以入选总和重归一化）；**特别适合 $K = 1$（如 Switch Transformer）**！
2. **变体 B：先截断 Top-$K$，再在入选的 $K$ 个专家内部做局部 Softmax（Mixtral 8×7B、DBRX）**：
   先挑出 $z_{i,t}$ 最大的 $K$ 个下标集合 $\mathcal{T}_t$，对 $i \in \mathcal{T}_t$ 令 $g_{i,t} = \frac{\exp(z_{i,t})}{\sum_{j \in \mathcal{T}_t} \exp(z_{j,t})}$，其余为 $0$。
   - *特点*：入选专家权重之和严格为 $1$，但**绝对不能用于 $K = 1$**！（见下方高危警示框！）
3. **变体 C：逐专家独立 Sigmoid 亲和度 + 入选 Top-$K$ 归一化（DeepSeek-V3 现役方案）**：

$$
s_{i,t} = \sigma(z_{i,t}) = \frac{1}{1 + \exp(-z_{i,t})}, \qquad g'_{i,t} = \begin{cases} s_{i,t}, & i \in \mathcal{T}_t \\ 0, & \text{otherwise} \end{cases}, \qquad g_{i,t} = \frac{g'_{i,t}}{\sum_{j=1}^{N_r} g'_{j,t}}
$$

   - *为什么 DeepSeek-V3 从 Softmax 换成了 Sigmoid？* 当路由专家总数高达 $N_r = 256$、每次选 $K = 8$ 个专家时，全局 Softmax 会强制所有 256 个专家指数竞争总和为 1 的概率蛋糕，导致第 1 名与第 8 名分数悬殊且非必要的跨专家抑制太强；改用 **Sigmoid** 让每个专家独立评估“我适不适合处理该词元”（$s_{i,t} \in (0,1)$ 互不排斥），再对入选的 8 个亲和度做和归一化，梯度更平滑、多专家协同更均衡！

> [!warning] 代码实现高危踩坑警示：Top-1 路由千万不能“先 Top-1 再做 Softmax”！
> 初学者手写 `Top-1 MoE` 时最常犯的一个隐蔽 Bug（`diy-llm` 3.1 节特别指出）是：先用 `vals, idx = logits.topk(1, dim=-1)` 取出最大那 1 个专家的 logit，然后顺手写一句 `weights = F.softmax(vals, dim=-1)`！
> 请想一想：对**只有 1 个元素**的张量做 Softmax，$\frac{e^{z_{i^*}}}{e^{z_{i^*}}} \equiv \mathbf{1.0}$ 永远恒等于常数 $1$！这会导致门控权重对路由器参数 $W_g$ 的偏导数 $\frac{\partial g_{i^*}}{\partial W_g} \equiv \mathbf{0}$——**主任务交叉熵损失通往路由器的梯度链路被彻底切断，路由器参数从头到尾一动不动，完全学不会任何路由策略**！当 $K = 1$ 时，**必须**先在全部 $E$ 个专家上做全局 Softmax（或 Sigmoid）得到非常数的 $p_{i^*}(x) \in (0,1)$，再把它乘到专家输出 $p_{i^*}(x) E_{i^*}(x)$ 上，路由器才能收到“专家干得好就调高 $p_{i^*}$、干得差就压低 $p_{i^*}$”的梯度信号！

#### 4.2.3 补充手工算例与 PyTorch 状态追踪：同一张得分表下的 TC vs EC

遵循 `diy-llm` 3.1 节的动手精神，我们给定一张完全确定的 **$N = 4$ 个有效词元、$E = 3$ 个专家**的全局 Softmax 路由概率表 $P \in \mathbb{R}^{4 \times 3}$，亲手对比 **词元选择 TC（取 $K = 2$，总分配 $4 \times 2 = 8$ 次）** 与 **专家选择 EC（为公平对齐总分配数仍为 $6$ 或 $9$，此处取每专家选 $C = 2$ 个词元，总分配 $3 \times 2 = 6$ 次）** 的精确分配结果：

| 词元位置 $t$ | 专家 0 概率 $P_{t,0}$ | 专家 1 概率 $P_{t,1}$ | 专家 2 概率 $P_{t,2}$ | **TC ($K=2$) 选中的专家及权重** | **EC ($C=2$) 被哪些专家选中** |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Token 0 (`"def"`)** | **0.70** | 0.20 | 0.10 | `E0 (0.70)`, `E1 (0.20)` | 被 `E0` 选中（列排第 2） |
| **Token 1 (`"sort"`)** | **0.80** | 0.15 | 0.05 | `E0 (0.80)`, `E1 (0.15)` | 被 `E0` 选中（列排第 1） |
| **Token 2 (`"("`)** | **0.50** | 0.30 | 0.20 | `E0 (0.50)`, `E1 (0.30)` | 被 `E1` 选中（列排第 2），被 `E2` 选中（列排第 2） |
| **Token 3 (`"arr"`)** | **0.45** | 0.35 | 0.20 | `E0 (0.45)`, `E1 (0.35)` | 被 `E1` 选中（列排第 1），被 `E2` 选中（列排第 1，并列取先） |
| **各专家最终负载统计** | — | — | — | **`E0`: 4 次, `E1`: 4 次, `E2`: 0 次（严重失衡，E2 饿死！）** | **`E0`: 2 次, `E1`: 2 次, `E2`: 2 次（绝对均衡！）** |

看这张小表把两者的性格刻画得多么淋漓尽致：
- 在 **TC ($K=2$)** 下，由于专家 0 和专家 1 在所有词元上都占前两名，专家 0 和专家 1 各接客 4 次，而**专家 2 接客 0 次直接沦为“死亡专家”**！
- 在 **EC ($C=2$)** 下，我们按列看：专家 0 挑走了分数最高的 Token 1 (`0.80`) 和 Token 0 (`0.70`)；专家 1 挑走了 Token 3 (`0.35`) 和 Token 2 (`0.30`)；专家 2 挑走了 Token 2 (`0.20`) 和 Token 3 (`0.20`)。三个专家负载都是完美的 `2`，而且 Token 2、3 拿到了 2 个专家联合处理，Token 0、1 只用了 1 个专家（若总预算更紧，甚至会有词元 0 个专家都没选上，仅走残差）。

下面给出可直接运行的精简 PyTorch **词元选择（TC）MoE 前向传播实现**（已加入填充掩码 `mask` 过滤 `<pad>` 词元，避免无意义填充浪费宝贵的专家算力）：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLUExpert(nn.Module):
    """现代 LLM 标准单专家网络：三矩阵 SwiGLU 前馈层"""
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up   = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

class TokenChoiceMoE(nn.Module):
    """支持有效词元掩码与 Sigmoid/Softmax 归一化的词元选择 Top-K MoE 层"""
    def __init__(self, d_model: int, d_ff: int, num_experts: int = 8, top_k: int = 2, use_sigmoid: bool = True):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.use_sigmoid = use_sigmoid
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLUExpert(d_model, d_ff) for _ in range(num_experts)])

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        x_flat = x.reshape(B * T, D)
        # 1. 仅提取非 <pad> 的有效词元参与路由，避免填充位置挤占专家负载
        valid_idx = torch.arange(B * T, device=x.device) if valid_mask is None else torch.where(valid_mask.reshape(-1))[0]
        u = x_flat[valid_idx]  # [N_valid, D]

        # 2. 路由器在 FP32 高精度下计算亲和分数，防止低精度数值上溢或舍入跳变
        logits = self.router(u.float())  # [N_valid, E]
        scores = torch.sigmoid(logits) if self.use_sigmoid else F.softmax(logits, dim=-1)
        topk_vals, topk_ids = torch.topk(scores, k=self.top_k, dim=-1)  # [N_valid, K]
        if self.use_sigmoid:
            topk_vals = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-20)
        topk_vals = topk_vals.to(x.dtype)

        # 3. 按专家分组收集命中的词元，仅执行有词元分配的活跃专家并加权累加回原位置
        out_flat = torch.zeros_like(x_flat)
        expert_counts = torch.zeros(self.num_experts, dtype=torch.long, device=x.device)
        for e_id, expert in enumerate(self.experts):
            token_rows, slot_cols = torch.where(topk_ids == e_id)
            expert_counts[e_id] = token_rows.numel()
            if token_rows.numel() == 0:
                continue
            orig_pos = valid_idx[token_rows]
            weights = topk_vals[token_rows, slot_cols].unsqueeze(-1)  # [M_e, 1] 保留路由器梯度！
            out_flat.index_add_(0, orig_pos, expert(x_flat[orig_pos]) * weights)

        return out_flat.view(B, T, D), expert_counts
```

### 4.3 专家结构演进：细粒度专家切分（Fine-grained）与共享专家隔离（Shared Experts）

在早期的西方开源 MoE 代表作 **Mixtral 8×7B** 中，设计极其直接：每层放 $E = 8$ 个尺寸与原稠密模型一模一样的大专家 FFN，每个词元激活 $K = 2$ 个专家。但 **DeepSeekMoE**（Dai et al. 2024，P4 `00:54:20–00:57:55` 与 `diy-llm` 3.2、5.1 节重点剖析）敏锐地指出了这种“少数粗粒度大专家（Coarse-grained MoE）”潜藏的两大结构性浪费：

1. **知识混合（Knowledge Hybridity）**：一共只有 8 个大筐，而人类知识有编程、数学、医疗、法律、多语种语法成千上万个子维度，每个专家被迫同时塞进五花八门毫不相干的知识，难以真正做到高度专精；
2. **通用知识重复存储（Knowledge Redundancy）**：无论处理法律文本还是 Python 代码，诸如基础英语主谓宾语法、常见连接词与标点处理等**高频通用知识**是所有词元都必须用到的。在传统 Top-$K$ 路由下，8 个路由专家不得不各自拿出相当一部分权重**重复学习并存储同一套基础通用知识**，白白浪费了宝贵的参数容量！

针对这两大病灶，DeepSeekMoE 提出了如今被全球开源界广泛采纳（被 Tatsunori Hashimoto 誉为“MoE 界的 Llama 标准配方”）的两项正交架构手术：

![DeepSeekMoE从传统粗粒度Top-2演进到细粒度专家切分与共享专家隔离的三阶段架构图](assets/Lec04-注意力替代方案与混合专家模型/deepseek_finegrained_shared_experts.png)

来源时间：[00:54:45–00:55:40](https://www.bilibili.com/video/BV1msTD6CE6j?p=4&t=3285) — 读图要点：从左至右清晰展示两步结构变换——(a) 传统粗粒度路由从 $N$ 个大专家中选 $K=2$ 个；(b) **细粒度专家切分**将每个大专家的中间隐藏维度劈成 $1/2$（一般为 $1/m$），专家总数翻倍至 $2N$，同时激活数翻倍至 $K=4$，总参数与单词元 FLOPs 严格不变；(c) **共享专家隔离**将其中 1 个（一般为 $K_s$ 个）细粒度专家固定为绕过路由器、对所有词元始终激活的共享专家（右上虚线框），路由器只需从剩余 $2N-1$ 个专家中选 $K=3$ 个。

让我们用严密的组合数学算一算**细粒度专家切分（Fine-grained Expert Segmentation）**为什么在不花一分冤枉钱的前提下释放了惊人的表达自由度：
- 假设基准粗粒度配置为从 $N = 16$ 个大专家（每个中间维度 $d_{ff}$）中选 $K = 2$ 个：可能的专家组合种类仅有 $\binom{16}{2} = \mathbf{120}$ 种；
- 现在保持**总参数量与单词元激活 FLOPs $100\%$ 严格不变**，把每个专家的中间维度缩小为 $\frac{1}{m} d_{ff}$（取细分倍数 $m = 4$），专家总数变为 $m N = 64$ 个，每次激活 $m K = 8$ 个小专家：此时一个词元可调配的专家组合数瞬间飙升至：
  $$\binom{64}{8} = \mathbf{4{,}426{,}165{,}368}\text{ 种（逾 44 亿种精细技能组合！）}$$
- 再加上**共享专家隔离（Shared Expert Isolation）**：从 $m N$ 个细粒度专家中划出 $K_s$ 个作为**确定性常驻共享专家**（不经过路由器打分，所有词元无条件流经它们），每个词元只需再从剩余 $N_r = m N - K_s$ 个路由专家中动态选出 $K_r = m K - K_s$ 个（总激活专家数仍为 $K_s + K_r = m K$）。此时 MoE 层的前向公式升级为：

$$
h_t^l = u_t^l + \underbrace{\sum_{i=1}^{K_s} \operatorname{FFN}_i^{(s)}(u_t^l)}_{\text{无条件常驻共享专家（承载通用知识）}} + \underbrace{\sum_{j=1}^{N_r} g_{j,t} \operatorname{FFN}_j^{(r)}(u_t^l)}_{\text{Top-}K_r\text{ 动态路由专家（承载高度专精知识）}}
$$

- $\operatorname{FFN}_i^{(s)}$：第 $i$ 个共享专家网络（$i = 1 \dots K_s$），绕过门控直接作用于所有词元 $u_t^l$；
- $\operatorname{FFN}_j^{(r)}$：第 $j$ 个路由专家网络（$j = 1 \dots N_r$），仅在 $g_{j,t} > 0$ 时激活。

> [!quote] 课堂问答与消融思辨：共享专家对分布式并行与模型质量意味着什么？（P4 `00:56:15–00:58:25`）
> **关于模型质量的学术对照**：Tatsunori Hashimoto 客观对比了两组严谨消融——在 DeepSeekMoE 论文（及 `diy-llm` 图 12）同参数同激活量对比中，无论是单加共享专家还是不断细分专家（16 $\to$ 32 $\to$ 64），在 TriviaQA 与 NaturalQuestions 等知识问答任务上都带来了极其显著的跃升；而在西方 AI2 的 OLMoE 消融中，细粒度切分（64 选 8 对比 32 选 4）同样收益巨大，但 OLMoE 在其较短训练预算下观察到“31 路由 + 1 共享”与“32 纯路由”得分持平略低。尽管存在这一细微学术分歧，工业界超大规模实践（DeepSeek-V1/V2/V3、Qwen1.5/2.5/3-MoE、GLM、Llama-4 Maverick）已普遍将“细粒度 + 共享专家”奉为标准配置。
>
> **关于并行部署的系统回答（学生提问 `00:58:00`）**：*“既然每个词元都要过共享专家，那共享专家岂不是享受不到专家并行的拆分红利了？”* 讲师解答：**恰恰可以利用它省通信！** 因为共享专家数量极少（例如 DeepSeek-V3 总共 257 个细粒度专家里只有 **1 个**共享专家，占专家总参数不到 $0.4\%$！），在跨卡专家并行（EP）时，我们直接把这 1 个极小的共享专家**在每张 GPU 上本地完整复制一份**——词元在本地卡上零通信直接算完共享专家，只有剩下的路由专家才需要走跨卡 All-to-All 通信！

P4 讲师在一张极具收藏价值的总表（`00:57:15`）中梳理了从 2020 年 GShard 到最新一代前沿开源 MoE 模型的专家路由配置演进：

![从GShard与Mixtral到DeepSeek-V3、Qwen、OLMoE与Llama-4的现代MoE专家配置对比总表](assets/Lec04-注意力替代方案与混合专家模型/recent_moe_routing_setups_table.png)

来源时间：[00:57:15–00:57:55](https://www.bilibili.com/video/BV1msTD6CE6j?p=4&t=3435) — 读图要点：最后一列 `Fine-grained ratio` 表示单个细粒度专家相对于标准稠密 FFN 中间维度的缩放比例。清晰可见从早期 Mixtral（`8` 选 `2`，`0` 共享，粗粒度 `1/1`）向现代高细粒度配方的迁移：DeepSeek-V1（`64` 路由选 `6` + `2` 共享，粒度 `1/4`）、Qwen1.5-MoE（`60` 路由选 `4` + `4` 共享，粒度 `1/8`）、OLMoE（`64` 路由选 `8` + `0` 共享，粒度 `1/8`）、**DeepSeek-V3（`256` 路由选 `8` + `1` 共享，极细粒度 `1/14`）**，以及 Llama-4 Maverick（`128` 路由选 `1` + `1` 共享，粒度 `1/2`）。

### 自测

1. **细粒度 + 共享专家的参数与 FLOPs 精确核算**：某稠密基准模型的隐藏维度为 $d = 4096$，采用三矩阵 SwiGLU 前馈层（每个 FFN 含 $W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{d \times d_{ff}}$ 与 $W_{\text{down}} \in \mathbb{R}^{d_{ff} \times d}$ 三个无偏置矩阵），基准中间维度 $d_{ff} = 11{,}264$。现在将某一层改造为 DeepSeekMoE 风格的稀疏层：令细粒度切分因子对应的单专家中间维度缩小为 $d_{ff}^{\text{exp}} = 1408$（恰为基准 $d_{ff}$ 的 $1/8$），配置 **$K_s = 2$ 个常驻共享专家**和 **$N_r = 62$ 个路由专家**，路由器采用 Sigmoid + Top-$K_r$（取 $K_r = 6$）。
   - 求该 MoE 层（含路由器线性层 $W_g \in \mathbb{R}^{d \times N_r}$）的**总参数量**是原稠密 FFN 层参数量的多少倍？（精确到小数点后两位）
   - 求处理 **1 个有效词元**时，该 MoE 层**实际激活参与计算的 FFN 参数量**与原稠密 FFN 层参数量的比值！路由器打分本身的 FLOPs 占该层单个词元激活总 FLOPs 的百分比是多少？
2. **因果性诊断思考题**：假设你在训练一个采用**专家选择路由（Expert Choice, EC）**的语言模型时，将长度为 $T = 1024$ 的完整句子一次性输入模型，让每个专家在全句 $1024$ 个位置中挑选得分最高的前 $C = 256$ 个位置处理，再计算下一个词元预测损失。为什么该模型在训练验证集上困惑度低得惊人，一放到线上逐词元自回归生成文本时却立刻胡言乱语彻底崩盘？

### 参考解答

1. **DeepSeekMoE 层总参数、激活参数与路由开销计算**：
   - **原稠密 FFN 层参数量**：
     $$P_{\text{dense}} = 3 \times d \times d_{ff} = 3 \times 4096 \times 11{,}264 = \mathbf{138{,}412{,}032}\text{（约 }138.41\text{M 参数）}$$
   - **改造后的 MoE 层总参数量**：
     - 单个细粒度专家参数量 $P_{\text{exp}} = 3 \times 4096 \times 1408 = 17{,}301{,}504 = \frac{1}{8} P_{\text{dense}}$；
     - 专家总数 $E_{\text{total}} = K_s + N_r = 2 + 62 = 64$ 个，故全部专家参数 $= 64 \times \frac{1}{8} P_{\text{dense}} = 8 P_{\text{dense}} = 1{,}107{,}296{,}256$；
     - 路由器参数量（仅需对 $N_r = 62$ 个路由专家打分，共享专家不进路由器！）$P_{\text{router}} = d \times N_r = 4096 \times 62 = 253{,}952$；
     - 该层总参数量 $= 1{,}107{,}296{,}256 + 253{,}952 = 1{,}107{,}550{,}208$，为原稠密 FFN 参数量的 **$\frac{1107550208}{138412032} \approx 8.0018 \approx \mathbf{8.00}$ 倍**！
   - **单词元激活参数比值与路由器 FLOPs 占比**：
     - 每个词元激活 $K_s = 2$ 个共享专家 + $K_r = 6$ 个路由专家 $= 8$ 个细粒度专家，激活 FFN 参数量 $= 8 \times \frac{1}{8} P_{\text{dense}} = \mathbf{1.00 \times P_{\text{dense}}}$（即**激活 FFN 参数量与原稠密模型分毫不差，严格相等**！）；
     - 单词元激活 FFN FLOPs $\approx 2 \times P_{\text{dense}} \approx 2.768 \times 10^8$ FLOPs，而路由器打分仅需 $2 \times 4096 \times 62 \approx 5.08 \times 10^5$ FLOPs，仅占该层激活总 FLOPs 的 **$\frac{5.08 \times 10^5}{2.773 \times 10^8} \approx \mathbf{0.18\%}$**（几乎为零成本）！

2. **EC 训练-自回归生成不一致与未来信息泄露诊断**：
   - **训练期未来信息作弊（Data Leakage）**：当整句 `1024` 个位置一起竞争同一个专家的 `256` 个名额时，第 `10` 个词元能否入选该专家（从而在隐藏表示上烙下“我没选上/我选上了”的强烈二值特征信号），直接取决于第 `11` 到第 `1024` 个**未来真实词元**跟该专家的匹配度有多高！深层网络会迅速学会利用“当前位置是否被专家丢弃”来反推后面未来将出现什么词，造成训练与教师强制（Teacher-Forcing）验证困惑度虚假暴降！
   - **解码期分布崩塌**：线上自回归生成第 `11` 个词元时，后面 `12..1024` 的未来词元根本还不存在（且单请求解码时候选池尺寸只有 1），排序分布与训练期 `1024` 选 `256` 彻底脱节，模型特征空间瞬间失准崩盘。这就是自回归解码器坚持采用**逐词元独立决策的 Token Choice（TC）**的根本原因。

### 本章小结

- **核心收益**：稀疏 MoE 通过将单个大 FFN 替换为大量并行独立专家并仅对每个词元激活 Top-$K$ 子集，将模型的知识存储总参数量与单词元计算 FLOPs 彻底解耦，在同训练算力下较稠密模型获得约 2 倍训练加速与显著的推理性价比优势。
- **架构最佳实践**：在自回归语言模型中应采用严守因果律的 **词元选择（Token Choice）Top-$K$ 路由**（注意 $K=1$ 时严禁在 Top-$1$ 后做单元素 Softmax，超多专家时推荐 DeepSeek-V3 的 Sigmoid + 归一化）；在专家形态上，**细粒度专家切分（指数级放大技能组合数）+ 少量常驻共享专家隔离（剥离通用知识冗余、本地复制免通信）**已成为现代主流 MoE 的黄金配方。

---

## 5. MoE 训练动力学与系统工程挑战：路由坍塌、无损负载均衡与分布式部署

理解了第 4 章的 MoE 前向传播结构后，许多读者会觉得 MoE 简单得不可思议——不过是个 `Linear` 路由器加一堆 `FFN` 循环而已。然而 Tatsunori Hashimoto 在 P4 第 58 分钟严肃地指出：**“训练稀疏 MoE 其实触及了深度学习里最令人惊讶的一个深水区——我们在训练期也绝对不能激活全部专家（否则算力就退化回超巨型稠密模型了），这意味着门控决策是高度离散不可导的，而且你永远看不到没被选中的那些反事实专家（Counterfactual Experts）如果被激活会表现得怎么样！”**

### 5.1 稀疏离散门控的“强者恒强”死循环与专家坍塌（Expert Collapse）

如果不加任何额外干预，直接拿标准交叉熵损失在词元选择 Top-$K$ MoE 上跑随机梯度下降（SGD / AdamW），几百步之内几乎 $100\%$ 会发生一场灾难——**专家坍塌（Expert Collapse，又称专家饥饿 Expert Starvation）**！

让我们一步步追踪这场正反馈雪崩是如何发生的：
1. **初始微小偏置**：在随机初始化第 1 步，假设专家 3 碰巧在某批数据上的初始输出略微降低了语言建模损失，或者它的路由质心向量 $e_3$ 模长/方向碰巧多吸引了一点词元；
2. **不对称梯度更新**：因为只有入选 Top-$K$ 的专家才能获得反向传播梯度，专家 3 获得了最多的训练样本，它的 FFN 权重最快学出有意义的特征变换，而落选的冷门专家参数原地踏步、依然输出随机噪声；
3. **路由器锁死（Rich-Get-Richer）**：在下一批数据到来时，由于专家 3 已经远比未训练的冷门专家“好用”，主损失对门控权重求导 $\frac{\partial \mathcal{L}_{\text{LM}}}{\partial g_{3,t}}$ 会疯狂推高路由器选专家 3 的 logit $z_{3,t}$！不到几千步，**$99\%$ 以上的词元都会像黑洞吸积一样全部涌向仅有的 $K$ 个热门专家**，其余 $E - K$ 个专家在整个训练生命周期里再也收不到一个词元，耗费巨资开辟的数百亿稀疏参数彻底沦为废铁！

为了打破这一马太效应，早期研究者（Shazeer et al. 2017，以及 `diy-llm` 4.2 节示例）借鉴多臂老虎机的“探索-利用（Exploration-Exploitation）”思想，提出了**带噪门控（Noisy Top-K Gating）**：在训练期往原始路由内积里注入受输入调控的高斯白噪声：

$$
z_{i,t}^{\text{noisy}} = (u_t)^\top e_i + \epsilon_{i,t} \cdot \operatorname{softplus}\!\left((u_t)^\top w_i^{\text{noise}}\right), \qquad \epsilon_{i,t} \sim \mathcal{N}(0, 1)
$$

- $w_i^{\text{noise}} \in \mathbb{R}^d$：第 $i$ 个专家的噪声尺度投影向量（`diy-llm` 简易实现中用 $\operatorname{sigmoid}$ 替代 $\operatorname{softplus}$ 将标准差限制在 $(0,1)$ 内）；
- $\epsilon_{i,t}$：仅在训练期采样的标准正态随机扰动（推理期置零关闭）。

当两个专家得分接近时，高斯噪声会随机推举次优专家上位试训，增加探索机会。不过 P4 讲师（`01:02:30–01:03:15`）特别指出：后续 Google 的 ST-MoE（Zoph et al. 2022）与 AI2 的 OLMoE 消融实验均发现，单靠加随机噪声既不能根治专家坍塌，在配齐了真正有效的**负载均衡机制**后去掉随机噪声反而训练更稳、最终质量更高。因此，现代大模型真正倚重的定海神针是接下来的负载均衡策略。

### 5.2 从 Switch 辅助负载均衡损失到 DeepSeek-V3 无辅助损失动态偏置

#### 5.2.1 Switch Transformer 辅助均衡损失及其梯度惩罚本质

既然问题出在“热门专家抢走了太多词元”，最直接的启发式解法就是在主语言建模损失 $\mathcal{L}_{\text{LM}}$ 之外，额外加上一项惩罚负载不均的**辅助负载均衡损失（Auxiliary Load-Balancing Loss）**。P4（`01:04:15–01:05:55`）详细拆解了由 Switch Transformer 确立、并被 Mixtral、Qwen、OLMoE、DeepSeek-V1/V2 沿用的标准点积型均衡损失：

![Switch Transformer辅助负载均衡损失公式及对热门专家概率的偏导数推导](assets/Lec04-注意力替代方案与混合专家模型/switch_auxiliary_balance_loss.png)

来源时间：[01:04:23–01:05:52](https://www.bilibili.com/video/BV1msTD6CE6j?p=4&t=3863) — 读图要点：对于含 $T$ 个词元的批次与 $N$ 个路由专家，辅助损失定义为实际硬分配词元比例向量 $f$ 与路由器平均软概率向量 $P$ 的缩放点积 $\alpha \cdot N \cdot \sum_{i=1}^N f_i \cdot P_i$；幻灯片最下方一行一针见血地求出了它对概率 $p_i(x)$ 的偏导数——恰好正比于该专家当前的实际接客比例 $f_i$！

给定一个包含 $T$ 个有效词元的批次 $\mathcal{B}$、共 $E$ 个路由专家、每个词元选 Top-$K$ 个专家，辅助损失 $\mathcal{L}_{\text{aux}}$ 定义为：

$$
\mathcal{L}_{\text{aux}} = \alpha \cdot E \sum_{i=1}^{E} f_i \cdot P_i
$$

其中两个核心统计量 $f_i$ 与 $P_i$ 的精确定义为（这里按 DeepSeek-V1/V2 通用的 Top-$K$ 归一化口径书写，当 $K=1$ 时即退化为 Switch 原式）：

$$
f_i = \frac{1}{K \cdot T} \sum_{t \in \mathcal{B}} \mathbb{I}\!\left\{i \in \operatorname{Topk}(s_{:,t},\, K)\right\}, \qquad P_i = \frac{1}{T} \sum_{t \in \mathcal{B}} s_{i,t}
$$

- $\alpha > 0$：均衡损失超参数权重（通常取 $10^{-2}$ 量级，如 Switch 取 `0.01`）；
- $f_i \in [0, 1]$：当前批次中**实际硬指派**给第 $i$ 个专家的分配份额（注意除以 $K \cdot T$ 后满足 $\sum_{i=1}^E f_i = 1$；由于指示函数 $\mathbb{I}\{\cdot\}$ 阶跃不可导，**$f_i$ 在反向传播中作为无梯度的常数张量 ` stop_gradient` 对待**！）；
- $P_i \in [0, 1]$：路由器在当前批次所有词元上分给第 $i$ 个专家的**平均连续亲和概率**（当 $s_{i,t}$ 由全局 Softmax 产出时满足 $\sum_{i=1}^E P_i = 1$，**完全可导**！）。

初学者第一次看到 $\sum_{i=1}^E f_i P_i$ 往往一头雾水：“为什么不直接写 $\sum_i (P_i - \frac{1}{E})^2$，非要把不可导的 $f_i$ 和可导的 $P_i$ 乘起来？”
Tatsunori Hashimoto 在课上（`01:05:01–01:05:50`）教了一个终生受用的读公式秘诀：**“不要硬猜目标函数的几何形状，直接对可导变量 $s_{i,t}$ 求偏导，看它在梯度空间里到底干了什么！”**
因为 $f_i$ 没有梯度，对批次中任意词元 $t$ 分配给专家 $i$ 的路由概率 $s_{i,t}$ 求偏导：

$$
\frac{\partial \mathcal{L}_{\text{aux}}}{\partial s_{i,t}} = \alpha \cdot E \cdot f_i \cdot \frac{\partial P_i}{\partial s_{i,t}} = \frac{\alpha \cdot E}{T} \cdot f_i
$$

真相大白！**每一个专家 $i$ 的路由概率受到的向下打压梯度惩罚，严格正比于它当前实际抢到的词元份额 $f_i$！**
- 如果专家 0 成了垄断霸主（例如 $E=8$ 时抢走了 $f_0 = 0.80$ 的流量），它每步都会挨一记高达 $8 \times 0.80 = 6.4$ 倍强度的重锤负梯度，迫使路由器迅速调低投向专家 0 的概率；
- 如果专家 7 无人问津（$f_7 = 0$），它受到的惩罚梯度为 **$0$**；由于 $\sum_{i=1}^E s_{i,t} = 1$ 此消彼长，从热门专家身上挤出来的概率质量就会自然流向冷门专家！
- 当且仅当所有专家完全均分负载（$f_i = \frac{1}{E}$ 且 $P_i = \frac{1}{E}$）时，$\sum_{i=1}^E f_i P_i = E \times \frac{1}{E^2} = \frac{1}{E}$，此时辅助损失达到理论最小值 $\mathcal{L}_{\text{aux}}^{\min} = \alpha \cdot E \cdot \frac{1}{E} = \mathbf{\alpha}$（反观若全部坍塌到 1 个专家 $f_1=1, P_1=1$，则 $\mathcal{L}_{\text{aux}}^{\max} = \mathbf{\alpha E}$，整整大出 $E$ 倍！）。

如果自以为“这只是个丑陋的启发式补丁，干脆删掉算了”会发生什么？请看 P4 展示的 **OLMoE 移除负载均衡损失消融实验**：

![OLMoE移除负载均衡损失后的训练劣化与8个专家坍塌至仅剩2个专家的实证](assets/Lec04-注意力替代方案与混合专家模型/olmoe_collapse_without_load_balancing.png)

来源时间：[01:08:00–01:09:05](https://www.bilibili.com/video/BV1msTD6CE6j?p=4&t=4080) — 读图要点：上图对比开启负载均衡（红粉线 `LBL`）与关闭负载均衡（青蓝线 `No LBL`），关闭后训练损失与 C4/Pile 验证损失全线显著恶化；下图揭开了底层病因——开启均衡时（右下）8 个专家稳稳平分各有 $12.5\%$（Top-1 口径归一化占比）的词元流量，而一旦关闭均衡（左下），不到 1B 训练词元内几乎 $100\%$ 的流量就彻底坍塌到了黄色 Expert 3 与粉色 Expert 5 两个专家身上，其余 6 个专家全程躺平归零！

> [!note] 延伸洞见：加了负载均衡后，专家真的学成了“医学专家 vs 法律专家”吗？（P4 `01:10:20–01:11:05`）
> 课堂上有同学好奇提问：*“训练好的 MoE 里，不同专家是不是分别对应医学、法律、华尔街金融等人类学科？”*
> Tatsunori Hashimoto 给出了极其清醒的实证澄清：**并非如此！** 请记住路由器只是一个极简单的单层线性内积 $u_t^\top e_i$，它在词元粒度上做瞬间分流。大量可视化研究（包括 Mixtral 与 OLMoE 词元追踪）显示，专家的分工更多是**局部句法、词法与表征结构层面**的——例如某个专家专门处理标点符号与换行缩进，某个专家专门处理数字与算术符号，某个专家专门处理非英语字符集或特定语法从句位置，而不是人类宏观概念上的“内科主任 vs 刑法教授”。

**从专家级均衡走向设备级均衡（DeepSeek-V2）：**
在多机多卡专家并行时，哪怕单个专家略有不均（只要不调太高 $\alpha$ 以免伤害语言建模），我们最怕的是**同一台机器上的 4 个专家同时偏热，而另一台机器上的 4 个专家同时偏冷**，导致整集群被那一台过载机器卡死！为此 DeepSeek-V2 将 $E$ 个专家按所在设备划分为 $D$ 个设备组 $\{\mathcal{E}_1, \dots, \mathcal{E}_D\}$，把组内专家的 $f_i$ 和 $P_i$ 求和得到设备级份额 $f'_d, P'_d$，叠加上完全同构的**设备级均衡损失** $\mathcal{L}_{\text{DevBal}} = \alpha_{\text{dev}} D \sum_{d=1}^D f'_d P'_d$（以及限制跨节点通信量的通信均衡损失），体现了深度学习算法对底层集群拓扑的深度敬畏。

#### 5.2.2 DeepSeek-V3 革命：无辅助损失的动态偏置负载均衡（Auxiliary-loss-free Load Balancing）

尽管辅助损失 $\mathcal{L}_{\text{aux}}$ 拯救了 MoE，但它终究带着一个与生俱来的结构性矛盾——**干扰梯度方向（Gradient Interference）**：
总损失是 $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{LM}} + \mathcal{L}_{\text{aux}}$。如果某句代码里连续出现了 20 个 Python 关键字，按理说它们**本来就应该**全去最懂 Python 语法的那个专家才能把预测误差降到最低；但强加的 $\mathcal{L}_{\text{aux}}$ 为了凑齐“人人平均”，会硬生生产生一股与 $\nabla \mathcal{L}_{\text{LM}}$ 对着干的干扰梯度，逼着路由器把一部分 Python 词元硬塞给不懂代码的专家！调大 $\alpha$ 会损伤模型困惑度上限，调小 $\alpha$ 又压不住负载失衡。

**能不能既实现完美的专家负载均衡，又不往总损失里掺入任何破坏主任务的辅助梯度？**
**DeepSeek-V3**（Wang et al. 2024，P4 `01:07:10–01:07:55` 及 `diy-llm` 3.1、5.1 节）给出了一个四两拨千斤的绝妙解法——**无辅助损失动态偏置策略**：

1. **选拔与加权彻底解耦**：为每个路由专家 $i \in \{1 \dots N_r\}$ 维护一个**不参与梯度反向传播**的动态标量偏置 $b_i \in \mathbb{R}$（初始化为 $0$）。
   - **在决定谁入选 Top-$K_r$ 时**，看的是**加上偏置后的调整分数** $s_{i,t} + b_i$；
   - **一旦选出 Top-$K_r$ 名单后**，乘在专家 FFN 输出上用于加权聚合和反向传播的门控权重 $g_{i,t}$，**依然完全由未加偏置的原始纯净亲和度 $s_{i,t} = \sigma(u_t^\top e_i)$ 归一化算得**！

$$
g'_{i,t} = \begin{cases} s_{i,t}, & s_{i,t} + b_i \in \operatorname{Topk}\!\left(\{s_{j,t} + b_j\}_{j=1}^{N_r},\, K_r\right) \\ 0, & \text{otherwise} \end{cases}, \qquad g_{i,t} = \frac{g'_{i,t}}{\sum_{j=1}^{N_r} g'_{j,t}}
$$

2. **每个训练步结束后的在线无梯度负反馈校准**：统计刚跑完的这一批次中每个专家实际分到的词元数 $c_i$ 与理想平均负载 $\bar{c} = \frac{T \cdot K_r}{N_r}$：
   - 若专家 $i$ **过载**（$c_i > \bar{c}$）：说明它门槛太低，将其偏置下调一步 $b_i \leftarrow b_i - \gamma_{\text{bias}}$；
   - 若专家 $i$ **欠载**（$c_i < \bar{c}$）：说明它门槛太高，将其偏置上调一步 $b_i \leftarrow b_i + \gamma_{\text{bias}}$（其中偏置更新步长超参数 $\gamma_{\text{bias}}$ 极小，如 `0.001`，训练后期可退火置零；为防止单条极端样本内全部词元扎堆，V3 仅保留了系数极微弱 $\alpha = 0.0001$ 的序列级互补损失兜底）。

这就好比热门餐厅门口的动态排队叫号牌：偏置 $b_i$ 只是动态调节进入各家餐厅的排队门槛以均衡客流，但顾客进店后给菜品打多少分（主任务梯度 $\nabla \mathcal{L}_{\text{LM}}$），完全取决于真实的菜品口味 $s_{i,t}$，绝不掺假！

下面用几行干净的 PyTorch 代码还原 DeepSeek-V3 这一无辅助损失偏置路由的核心循环：

```python
import torch
import torch.nn as nn

class AuxLossFreeRouter(nn.Module):
    """DeepSeek-V3 无辅助损失动态偏置 Sigmoid Top-K 路由器"""
    def __init__(self, d_model: int, n_routed_experts: int = 64, top_k: int = 6, bias_lr: float = 1e-3):
        super().__init__()
        self.n_experts = n_routed_experts
        self.top_k = top_k
        self.bias_lr = bias_lr
        self.weight = nn.Parameter(torch.randn(n_routed_experts, d_model) * 0.02)
        # 动态偏置注册为不接收梯度的持久化 buffer！
        self.register_buffer("expert_bias", torch.zeros(n_routed_experts, dtype=torch.float32))

    def forward(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # u: [N, D] -> 在 FP32 下计算纯净 Sigmoid 亲和分数 s_{i,t}
        scores = torch.sigmoid(u.float() @ self.weight.float().T)  # [N, E]
        # 关键一步：选拔 Top-K 看 (scores + expert_bias)，但绝不让 bias 污染梯度与聚合权重！
        biased_scores = scores + self.expert_bias.unsqueeze(0)
        _, topk_idx = torch.topk(biased_scores, k=self.top_k, dim=-1)  # [N, K]

        # 从纯净 scores 中按选出的索引 gather 真实权重并做和归一化
        raw_topk_weights = torch.gather(scores, dim=-1, index=topk_idx)
        norm_weights = raw_topk_weights / (raw_topk_weights.sum(dim=-1, keepdim=True) + 1e-20)

        # 训练模式下按实际负载在线更新偏置（无梯度符号步进）
        if self.training:
            with torch.no_grad():
                counts = torch.bincount(topk_idx.reshape(-1), minlength=self.n_experts).float()
                avg_load = counts.mean()
                # 过载专家减 bias_lr，欠载专家加 bias_lr
                self.expert_bias += self.bias_lr * torch.sign(avg_load - counts)

        return norm_weights.to(u.dtype), topk_idx
```

### 5.3 容量系数（Capacity Factor）、跨用户丢词随机性与 MegaBlocks 块稀疏计算

即便宏观平均负载已经均衡，在具体的某一个微批次（Micro-batch）里，分配给各专家的词元数 $c_0, c_1, \dots, c_{E-1}$ 依然有随机涨落（有的分到 `110` 个，有的分到 `90` 个）。而在传统静态张量编译器（如早期 TPU XLA）或简单批处理矩阵乘（Batched GEMM）中，张量的各个批次维度形状必须**静态对齐一致**！

早期框架（Switch Transformer、`diy-llm` 4.2 节 `MoELayer`）采取的妥协办法是引入**容量系数（Capacity Factor, $\mathrm{CF} \ge 1.0$，常取 `1.0–1.25`）**，为每个专家硬性规定单批最大接客名额上限 $C$：

$$
C = \left\lceil \mathrm{CF} \cdot \frac{N \cdot K}{E} \right\rceil
$$

- 当某专家实际分到的词元数 $c_i < C$ 时：不足部分补零（Zero-Padding，白白浪费 GPU 算力）；
- 当某专家太受欢迎导致 $c_i > C$ 时：排在后面的超额词元直接触发 **词元丢弃（Token Dropping）**——跳过该专家 FFN（等同于输出全零），仅靠外层残差连接 $u_t^l$ 裸奔到下一层！

> [!warning] 线上推理隐蔽陷阱：由 Token Dropping 引发的跨用户批次级随机性（P4 `01:15:05–01:16:35`）
> Tatsunori Hashimoto 在课上揭露了一个曾令无数大模型 API 用户抓狂的诡异现象：**“明明我把采样温度设为 `temperature = 0`（贪心确定性解码），为什么同样一句 Prompt 早晨发和晚上发，线上 MoE 模型返回的结果竟然不一样，甚至晚上回答质量突然变蠢了？！”**
>
> 罪魁祸首正是推理引擎开启了带容量上限的 **Token Dropping**！在线上连续批处理（Continuous Batching）中，你的请求是和同时间其他几十位陌生用户的请求拼在同一个 GPU Batch 里过 MoE 层的。早晨负载空闲时，你的词元顺利进入热门专家 `Expert 0`；到了晚上高峰期，同批次里恰巧混进了另外十几个同样疯狂命中 `Expert 0` 的用户查询，把 `Expert 0` 的容量队列挤爆了——推理框架便**静默丢弃**了排在批次后排的你的词元（直接返回 `0` 假装无事发生）！他人的查询竟然通过挤占专家队列劣化了你的输出！

如何从根源上消灭补零浪费与丢词随机性？现代开源训练与推理框架（如 **MegaBlocks**、vLLM FusedMoE、DeepGEMM）全面转向了**无丢词架构（Dropless MoE）**——彻底取消容量截断，将分配给所有专家的不同长度词元重排（Permute）拼成一整块连续内存，直接调用硬件原生加速的**块对角 / 块稀疏矩阵乘法（Block-Sparse / Grouped GEMM）**！

![MegaBlocks利用块对角与块稀疏矩阵乘法实现无丢词高效MoE计算幻灯片](assets/Lec04-注意力替代方案与混合专家模型/megablocks_block_sparse_mm.png)

来源时间：[01:13:00–01:13:50](https://www.bilibili.com/video/BV1msTD6CE6j?p=4&t=4380) — 读图要点：对比三种 GPU 专家矩阵乘组织方式——(A) 传统定长 Batched GEMM 要求所有专家词元数强行对齐，既浪费补零又触发丢词；(B) 等块大小块对角矩阵乘；(C) **MegaBlocks 变长块稀疏矩阵乘（Block-Sparse MM / Grouped GEMM）**允许 `Expert-0`、`Expert-1`、`Expert-2` 各自拥有完全不同的词元行数，通过分块瓦片调度在单次内核调用中无补零、零丢词地吃满 Tensor Core！

### 5.4 专家并行（EP）通信压缩、数值稳定性（Router z-loss）、微调过拟合与稀疏升级

在将 MoE 推向百亿至万亿参数生产落地的最后一公里，还横亘着四道系统与训练工程关卡，我们在本节逐一击破：

#### 5.4.1 专家并行（Expert Parallelism, EP）与 LatentMoE 通信压缩

当总参数高达 `671B`（BF16 权重占 `1.34 TB`）时，单张 80GB GPU 根本装不下。除了传统的数据并行（DP，受限于最大全局批大小）和张量并行（TP，切分单个大矩阵并在每层做两次高频 `AllReduce`）外，MoE 天然提供了第三个正交拆分维度——**专家并行（Expert Parallelism, EP）**：直接把不同专家放到不同 GPU 上！

![张量并行TP与专家并行EP在多GPU间的权重切分及通信模式对比](assets/Lec04-注意力替代方案与混合专家模型/p18_tensor_vs_expert_parallelism.png)

来源时间：[00:19:15–00:19:58](https://www.bilibili.com/video/BV1msTD6CE6j?p=18&t=1155) — 读图要点：Dan Fu 在 P18 中直观对比了两种并行范式——左图张量并行（TP）将同一块权重矩阵四等分到 `GPU 0..3`，所有词元在每张卡上算完部分和后做 `AllReduce` 归约；右图专家并行（EP）让每张 GPU 独占完整的若干专家（如 `GPU 0` 持 `E0, E1`），由路由器通过跨卡 **All-to-All** 集体通信将不同词元动态派发（Dispatch）到持有对应专家的 GPU，算完后再通过第二次 **All-to-All** 合并（Combine）回原位！

看清 EP 的代价了吗？**两次跨卡（甚至跨节点 InfiniBand / NVLink）的 All-to-All 激活值传输！** 当在 NVIDIA Grace Blackwell **NVL72**（72 张 GPU 高速互连机柜，P18 `00:30:00` 讨论）等超大规模集群上跑宽专家并行（Wide EP）时，All-to-All 通信带宽很容易成为整个系统的头号瓶颈（此外单卡硬件故障掉线还会导致该卡承载的专家丢失，需要动态重路由容错）。工业界发明了三招立竿见影的通信瘦身术：
1. **分层通信与通信计算重叠**（DeepSpeed-MoE / DeepSeek DualPipe）：先走高速节点内 NVLink 聚合再走跨节点 IB 网络，并用双微批次流水线把 All-to-All 通信完全藏在另一批词元的注意力/MLP 计算背后；
2. **低精度非对称通信**（DeepSeek-V3）：派发（Dispatch）激活时量化为 **FP8（1 字节）**使流量直接减半，合并（Combine）加权求和时保持 **BF16（2 字节）**保精度；
3. **架构级潜在投影压缩——Nemotron-3 的 LatentMoE**（P4 `01:14:02–01:15:02` 重点推介）：

![Nemotron-3的LatentMoE通过在All-to-All通信前下投影激活向量大幅削减跨卡带宽](assets/Lec04-注意力替代方案与混合专家模型/nemotron3_latent_moe_comm.png)

来源时间：[01:14:02–01:15:02](https://www.bilibili.com/video/BV1msTD6CE6j?p=4&t=4442) — 读图要点：对比左图标准 MoE 直接把高维残差向量送入 `All-to-All dispatch` 与 `All-to-All combine`，右图 **LatentMoE** 让本地免通信的共享专家保留高维直连，而对需要跨卡传输的路由分支先在本地做一次线性下投影（`Latent down-proj`）变成低维瘦向量后再发上网络，合并回来后再上投影（`Latent up-proj`）回残差流，与 MLA 异曲同工地砍掉了大半跨卡通信字节！

#### 5.4.2 路由器数值稳定性：BF16 舍入陷阱与 Router z-loss

在第 3 讲中讲师曾强调：“指数运算加除法（即 Softmax）是低精度混合精度训练最危险的雷区”。而在 MoE 中，我们在每一层都多塞了一个决定离散路由生死的 **Router Softmax**！
P4 幻灯片（`01:17:15`）引用了 ST-MoE（Zoph et al. 2022）中一个震撼人心的真实数值反例：
- 假设在 **BF16**（仅 1 位符号 + 8 位指数 + **7 位尾数**，在 `[128, 256)` 区间内最小可表示间隔为 **$1.0$**！）下，路由器对 10 个专家输出的 logits 中有两个大数：专家 A 得分为 `128.0`，专家 B 真实得分为 `128.49`，其余 8 个专家为 `0`。
- 在精确 FP32 下，$e^{128.49 - 128.0} = e^{0.49} \approx 1.632$，专家 B 以 **$62.0\%$ vs $38.0\%$** 的绝对优势胜出；
- 但在 **BF16** 下，`128.49` 在存入寄存器的瞬间直接**舍入变成了 `128.0`**！两者的差瞬间归零，Softmax 输出变成 $50\%$ 对 $50\%$，微小舍入误差直接酿成高达 `38%` 的输出相对剧变并篡改了 Top-1 路由归属！

因此，现代 MoE 训练有两条雷打不动的稳定性军规：
1. **路由器门控计算强制局部升维至 `FP32`**（跑完门控后再转回 `BF16` 进专家 FFN）；
2. **加入 ST-MoE 提出的路由器 z-loss（Router z-loss）**，直接惩罚每个词元路由 logits 的对数配分函数（Log-Sum-Exp）平方，把所有路由 logits 温柔地约束在 `0` 附近的低幅值安全区内：

$$
\mathcal{L}_z = c_z \cdot \frac{1}{T} \sum_{t=1}^{T} \left( \log \sum_{i=1}^{E} \exp(z_{t,i}) \right)^2
$$

- $z_{t,i} \in \mathbb{R}$：路由器在位置 $t$ 对专家 $i$ 输出的原始 FP32 logit；
- $c_z > 0$：z-loss 惩罚系数（OLMoE 与 ST-MoE 典型取值为 $10^{-3}$）。

![OLMoE加入与移除Router z-loss的训练损失尖峰对比消融实验](assets/Lec04-注意力替代方案与混合专家模型/router_zloss_stability_ablation.png)

来源时间：[01:17:45–01:18:18](https://www.bilibili.com/video/BV1msTD6CE6j?p=4&t=4665) — 读图要点：OLMoE 图 11 严格对比加入权重 `0.001` 的 Router z-loss（红线）与不加 z-loss（青蓝线）——不加 z-loss 时整个 750B 词元训练过程中密密麻麻全是剧烈窜高的训练损失尖峰（Loss Spikes）且 MMLU 方差更大；加上极轻量的 z-loss 后尖峰显著平抑，收敛轨迹稳健平滑。

#### 5.4.3 下游微调过拟合与稠密模型稀疏升级（Sparse Upcycling）

P4 讲师在 `01:18:20–01:22:10` 与 `diy-llm` 3.3 节还提醒了两个极其实用的工程经验：
1. **小数据集微调极易严重过拟合**：MoE 拥有比同算力稠密模型大 8–16 倍的参数容量。在几千条样本的小型下游任务（如 SuperGLUE CB）上全量微调时，MoE 训练集瞬间满分而验证集惨不忍睹。**对策**：要么在微调小任务时**冻结所有稀疏专家 FFN，仅微调 Attention 层与非 MoE 层参数**（Zoph et al. 方案）；要么遵循“苦涩的教训（Bitter Lesson）”，像 DeepSeek 一样收集 **140 万条（1.4M）高质量多领域指令样本**做大规模全参 SFT（或在基座与专家上挂载低秩适配器 LoRA + 路由路径回放 RL，见 `diy-llm` 第 6 节）。
2. **稀疏升级复用（Sparse Upcycling，Komatsuzaki et al. 2022）**：如果你手头已经花重金训好了一个稠密模型（如早期的 `MiniCPM-2.4B` 或 `Qwen-1.8B`），想低成本得到一个 MoE，可以把稠密模型除 MLP 外的权重原样照搬，**把训练好的那个 MLP 权重直接一模一样复制 $E$ 份作为 $E$ 个专家的初始值**，再配一个随机初始化的路由器（或加微小扰动打破对称性）继续预训练！MiniCPM-MoE（`2.4B` 升级为 `13.4B`）与 Qwen1.5-MoE-A2.7B 均借此取得了巨大成功。不过 OLMoE 的长程对照实验也指出：如果后续还有极充裕的预训练算力（例如超过 `600B` 词元，约占原稠密训练预算 $25\%$ 以上后），**从零随机初始化训练的 MoE 最终会反超由稠密升级的 MoE**（摆脱早期所有专家同质化的历史包袱），因此如今训练数万亿至十余万亿词元的旗舰模型均直接从零训 MoE。

### 5.5 架构集大成案例：从 DeepSeek-V1、V2、V3（含 MTP）到 V4 的全栈协同设计

在课程尾声（P4 `01:22:15–01:26:00`），Tatsunori Hashimoto 用三张连续演进图复盘了 **DeepSeek V1 $\to$ V2 $\to$ V3** 如何将本讲全部核心模块像精密钟表一样组装成世界顶级开源基座（我们同时结合 `diy-llm` 5.2 节补入最新 V4 的稳定性演进）：

![DeepSeek-V3集齐细粒度共享专家、Sigmoid无辅助损失均衡路由的整体MoE架构图](assets/Lec04-注意力替代方案与混合专家模型/deepseek_v3_architecture_overview.png)

来源时间：[01:23:25–01:23:54](https://www.bilibili.com/video/BV1msTD6CE6j?p=4&t=5005) — 读图要点：展示 `671B` 总参数、`37B` 激活参数的 DeepSeek-V3 MoE 终极形态（*注：原片幻灯片副标题误印为 `V2 (671B - 37 active)`，实为 V3 参数规格*）——每层含 **1 个常驻共享专家 + 256 个细粒度路由专家（每次激活 8 个）**，下方左右两侧完整列出了 Sigmoid + 归一化 Top-$K$ 门控方程与加动态偏置 $b_i$ 的无辅助损失均衡公式。

1. **DeepSeekMoE（V1，16B 总参 / 2.8B 激活）**：确立“**细粒度专家（64 路由选 6）+ 共享专家（2 个）**”原型架构，配合标准 Softmax Top-$K$ 与专家级+设备级辅助均衡损失；
2. **DeepSeek-V2（236B 总参 / 21B 激活）**：首次将注意力层全面升级为 **MLA（多头潜在注意力）** 砍掉 $93.3\%$ KV Cache，MoE 层扩至 `2 共享 + 160 路由选 6`，引入限制跨节点流量的 Top-$M$ 设备路由约束与通信均衡损失；
3. **DeepSeek-V3（671B 总参 / 37B 激活）& V3.2**：保留 **MLA**（并在 V3.2 叠加 **DSA 闪电索引稀疏注意力**），MoE 进一步细化至 **`1 共享 + 256 路由选 8`（粒度 `1/14`）**，路由全面切换为 **Sigmoid + 无辅助损失动态偏置均衡**，结合 **FP8 混合精度训练与通信**，并创新引入了 **多词元预测（Multi-Token Prediction, MTP，P4 `01:25:00`）**——不仅让主干预测 $t+1$，还串联轻量级预测模块按序同时预测 $t+2$ 等未来词元：在训练期提供更稠密的未来规划监督信号，在推理期该 MTP 头可直接化身为原生**自投机解码草稿头（Speculative Decoding Draft Head）**，单步并行验证多个词元使解码速度再提速 `1.5–1.8` 倍！
4. **DeepSeek-V4 延伸动态（`diy-llm` 5.2 节补充）**：在向万亿参数推进时，将前 3 层稠密层改为零路由震荡的**预设 Token-ID Hash MoE**，并引入异常尖峰检测下的**前瞻路由缓存**与 **SwiGLU 线性/门控幅值钳制（Clamping 至 `[-10, 10]`）**，进一步驯服超大规模稀疏模型的数值极值。

### 自测

1. **负载均衡损失与容量丢词手推计算**：考虑一个含 $E = 4$ 个路由专家、采用词元选择 **Top-1（$K = 1$）** 的 Switch 风格 MoE 层，辅助均衡损失系数 $\alpha = 0.01$。当前微批次共有 $T = 8$ 个有效词元：
   - **情形一（极端偏斜）**：路由器对全部 8 个词元算出的全局 Softmax 概率分布完全相同，均为 $s_{:,t} = [0.70, 0.10, 0.10, 0.10]^\top$。请计算此时的硬分配比例向量 $f = [f_0, f_1, f_2, f_3]$、平均概率向量 $P = [P_0, P_1, P_2, P_3]$、辅助损失 $\mathcal{L}_{\text{aux}}$ 的精确值，以及若容量系数设为 $\mathrm{CF} = 1.25$，该批次中有**多少个词元会被静默丢弃（Token Dropping）**？
   - **情形二（理想均衡）**：经过动态偏置或均衡损失调节后，8 个词元中有 2 个选 E0、2 个选 E1、2 个选 E2、2 个选 E3，且批次平均概率也为 $P = [0.25, 0.25, 0.25, 0.25]$。求此时的 $\mathcal{L}_{\text{aux}}$ 数值与 $\mathrm{CF} = 1.25$ 下的丢词数量！
2. **专家并行（EP）与 LatentMoE 通信流量核算**：某层隐藏维度 $d = 7168$，配备 1 个本地复制的共享专家和分布在 32 张 GPU 上的 256 个路由专家（每卡 8 个路由专家），每个词元选 $K_r = 8$ 个路由专家（极端均匀假设下 8 个目标专家全部落在远端其他 GPU 上）。
   - 若直接以 **BF16（2 字节/元素）** 对单个词元执行标准 `All-to-All Dispatch`（发往 8 个目标专家）+ `All-to-All Combine`（收回 8 个专家结果），这 **1 个词元** 在这一层总共产生多少 KiB 的跨卡网络收发流量？（$1\text{ KiB} = 1024\text{ bytes}$）
   - 若同时启用 **(a) DeepSeek-V3 的 FP8 Dispatch + BF16 Combine**，或者 **(b) Nemotron-3 的 LatentMoE（在 All-to-All 前将激活从 $d=7168$ 下投影至潜在维度 $d_{\text{lat}} = 1792$，均用 BF16 传输）**，分别能将该词元的跨卡通信总流量降为多少 KiB？

### 参考解答

1. **负载均衡损失与容量截断精确计算**：
   先算专家容量上限 $C$：已知 $T = 8, K = 1, E = 4, \mathrm{CF} = 1.25$，故每个专家的最大接客名额为：
   $$C = \left\lceil 1.25 \times \frac{8 \times 1}{4} \right\rceil = \lceil 2.5 \rceil = \mathbf{3\text{ 个词元}}$$
   - **情形一（极端偏斜）**：
     - 所有 8 个词元的最大概率全在专家 0（$0.70$），故 8 个词元全部申请去专家 0：硬分配比例 $f = [8/8, 0, 0, 0] = \mathbf{[1.0, 0.0, 0.0, 0.0]}$；
     - 平均路由概率 $P = \mathbf{[0.70, 0.10, 0.10, 0.10]}$；
     - 辅助损失 $\mathcal{L}_{\text{aux}} = \alpha \cdot E \sum_{i=0}^3 f_i P_i = 0.01 \times 4 \times (1.0 \times 0.70 + 0 + 0 + 0) = \mathbf{0.028}$；
     - **丢词数量**：专家 0 收到 8 个词元，但它的容量上限只有 $C = 3$！因此前 3 个词元得以执行专家 0 的 FFN，**排在后面的 $8 - 3 = \mathbf{5}$ 个词元（高达全批 $62.5\%$ 的词元！）被直接丢弃**，只能走残差连接跳过本层 FFN！
   - **情形二（理想均衡）**：
     - 每个专家各分到 2 个词元，故 $f = [0.25, 0.25, 0.25, 0.25]$，$P = [0.25, 0.25, 0.25, 0.25]$；
     - 辅助损失 $\mathcal{L}_{\text{aux}} = 0.01 \times 4 \times (4 \times 0.25 \times 0.25) = 0.04 \times 0.25 = \mathbf{0.010}$（达到全局理论最小值 $\alpha$，比偏斜态降低了 $64.3\%$）；
     - **丢词数量**：每个专家分到 $2 \le C = 3$ 个词元，**丢词数为 $\mathbf{0}$**！

2. **专家并行跨卡 All-to-All 通信字节账本**：
   - **基准（全维 $d=7168$ 全程 BF16 传输）**：
     - 单个 $7168$ 维 BF16 向量大小为 $7168 \times 2\text{ bytes} = 14{,}336\text{ bytes} = 14\text{ KiB}$；
     - Dispatch 向 8 个远端专家发送 8 份（注：若同卡多专家可去重，最坏 8 张不同远端卡发 8 份）$= 8 \times 14\text{ KiB} = 112\text{ KiB}$；Combine 从 8 个远端专家收回 8 份输出向量 $= 8 \times 14\text{ KiB} = 112\text{ KiB}$；
     - 单词元单层总通信量 $= 112 + 112 = \mathbf{224\text{ KiB}}$（注意：共享专家在本地卡复制，通信量为 $0$！）。
   - **优化 (a) DeepSeek-V3（FP8 Dispatch + BF16 Combine）**：
     - Dispatch 量化为 1 字节 FP8，降为 $8 \times 7\text{ KiB} = 56\text{ KiB}$；Combine 保持 BF16 仍为 $112\text{ KiB}$；
     - 合计 $= 56 + 112 = \mathbf{168\text{ KiB}}$（节省 $25\%$ 带宽）。
   - **优化 (b) Nemotron-3 LatentMoE（潜在维度 $d_{\text{lat}} = 1792 = d/4$，全程 BF16）**：
     - 传输向量直接瘦身为 $1792 \times 2 = 3.5\text{ KiB}$；
     - Dispatch + Combine 合计 $= 2 \times 8 \times 3.5\text{ KiB} = \mathbf{56\text{ KiB}}$（通信带宽开销**直降 $75\%$**！若再叠加 FP8 Dispatch 更可压至 `42 KiB`！）。

### 本章小结

- **训练稳定与负载均衡闭环**：稀疏 Top-$K$ 门控天然诱发“强者恒强”的专家坍塌。Switch 辅助均衡损失通过施加正比于实际负载率 $f_i$ 的负向概率梯度强行拉平流量，而 **DeepSeek-V3 无辅助损失动态偏置**将“选拔阈值调节（$s_{i,t}+b_i$）”与“可导聚合权重（$s_{i,t}$）”优雅剥离，在不污染主任务梯度的前提下实现动态均衡；配合 **FP32 路由计算 + Router z-loss** 可彻底消除 BF16 指数舍入引发的训练尖峰。
- **系统执行与分布式协同**：用 **MegaBlocks 变长块稀疏矩阵乘**替代静态容量截断可根治推理跨用户丢词随机性；在多机多卡专家并行（EP）下，通过**本地复制共享专家、FP8 Dispatch 低精度分发或 LatentMoE 低维通信投影**，可将 All-to-All 跨卡通信瓶颈压缩至可控范围。

---

## 总结与延伸

### 1. 两位讲者收尾核心洞见提炼

在两场讲座的收尾讨论中，Tatsunori Hashimoto（P4 `00:30:40–00:34:15` & `01:25:40–01:26:20`）与 Dan Fu（P18 `00:59:35–01:11:35`）分别从**模型架构收敛趋势**与**硬件-算法全栈协同**给出了极具前瞻性的总结（此处严格区分两位讲者的原片观点与本教材的结构化整合）：

- **Tatsunori Hashimoto 的核心判断（P4）**：
  1. **序列建模正在发生“向现代并行化类 LSTM 结构的伟大收敛”**：无论是从注意力出发加门控与投影擦除（Linear Attention $\to$ Gated DeltaNet），还是从控制论状态空间出发做离散选择性扩展（S4 $\to$ Mamba-2），当今真正奏效的线性序列模型在代数上全部收敛到了“**无状态输入门控 + 固定容量关联记忆状态矩阵 + 并行/循环精确对偶**”这一共同骨架；与此同时，由于固定有限状态在信息论上不存在无损压缩任意长文本的免费午餐，**“大多数层用高速线性架构/稀疏索引（DSA）+ 少数层保留精确全注意力（辅以 MLA 压缓存）”的混合配方**将在可预见的未来长期主导工业界（甚至进一步叠加后训练阶段让模型自主折叠、检索与管理自身上下文的 Agent 级记忆层）。
  2. **离散 Top-$K$ 条件计算不再可怕，MoE 已成大模型标配**：曾经人们畏惧不可导的离散选择，认为非得动用高方差强化学习或复杂运筹优化不可；事实证明，“极简线性内积 Top-$K$ + 负载均衡反馈 + 直通式连续门控权重梯度”在大规模下稳健得惊人——这套原语不仅成就了万亿稀疏 MoE，也原封不动地复刻在了 DSA 稀疏注意力乃至去分词器动态分块（H-Nets）等新一代前沿架构之中。
- **Dan Fu 的核心判断（P18）**：
  1. **推理是将电力转化为智能的真实引擎，脱离硬件谈架构只是空中楼阁**：模型在数学上只是静态的有向无环图，真正决定它生死的是映射在 GPU 硅片上的内核与存储调度——从 Prefill 与 Decode 的物理异构拆分（乃至 NVIDIA GPU 跑 Prefill + Groq/Cerebras 高速片上 SRAM 芯片跑 Decode 的异构芯片协同，以及针对 NVFP4 / MXFP4 等特定硬件原生低精度格式协同训练），到用 **ThunderKittens 融合巨核（Megakernels）**榨干 H100 `72%` 物理带宽光速极限。
  2. **参数规模之外还有“参数循环复用”新维度**：当状态空间谱半径理论（$\rho(\bar{A}) < 1$，Parcae）解决了循环深度架构的指数爆炸顽疾后，在显存受限场景下通过增加循环计算步数换取智能密度，为边缘端与超高速片上 SRAM 推理打开了一扇全新的大门。

### 2. 本讲全栈架构演进全景对照与高频概念速查表

我们将本讲跨越两集课程与 `diy-llm` 第 5 章的核心架构机制浓缩为以下两张结构化速查表，供复习与面试架构设计时随时检索：

#### 表 A：长上下文序列交互（Attention 及其替代方案）技术矩阵

| 架构方案 | 训练/Prefill 核心复杂度 | 解码单步计算量 | 解码每层状态/KV Cache 空间 | 核心优势与物理机制 | 关键短板或失效边界 | 代表工业模型 |
| :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| **标准 MHA + FlashAttention** | $O(L^2 d)$（高 Tensor Core 利用率） | $O(L d)$ | $2 H d_h \cdot L$（$O(L)$ 巨量） | 精确全局随机访问，SRAM 分块免物化 $L\times L$ 矩阵 | 超长序列算力平方爆炸，解码 KV Cache 撑爆 HBM | GPT-3, Llama-1/2 (7B/13B) |
| **GQA（分组查询注意力）** | $O(L^2 d)$ | $O(L d)$ | $2 G d_h \cdot L$（缩至 $G/H$） | 实现极简，完美契合多卡张量并行，压缩 4–8 倍缓存 | 组数过小（退化至 MQA）时损精度，仍为 $O(L^2)$ | Llama-3/4, Qwen2.5/3 |
| **DeepSeek MLA（多头潜在注意力）** | $O(L^2 d)$ | $O(L H d_c)$ | $(d_c + d_R) \cdot L$（缩至 `2%–10%`） | 低秩联合潜变量 + 推理矩阵吸收 + 解耦 RoPE，缓存极小且精度反超 MHA | 矩阵吸收后解码每头点积维数变为 $d_c$，极长上下文仍需配 DSA | DeepSeek-V2, V3, R1, Kimi Linear |
| **DeepSeek DSA（动态稀疏注意力）** | 索引器 $O(L^2 d^I)$ + 主注意力 $O(L k d)$ | 索引 $O(L d^I)$ + 主 $O(k d)$ | 主缓存同 MLA + 极小共享索引键 | FP8 ReLU 闪电索引粗筛 + Top-$k$ 精确注意力，可后训练无痛嫁接 | 仍需驻留历史潜在缓存（可卸载），索引器渐近仍含极轻 $O(L^2)$ | DeepSeek-V3.2, GLM-5 |
| **Mamba-2 (SSD) / Gated DeltaNet** | $O(L d d_h)$（分块半可分矩阵乘） | **$O(d d_h)$（严格 $O(1)$）** | **$H d_k d_v$（严格 $O(1)$ 恒定！）** | 输入依赖遗忘门 $\gamma_t$ + Delta 投影擦除 $(I-\beta_t k_t k_t^\top)$，极致解码吞吐 | 固定状态秩受限，100% 纯线性在大海捞针密集检索上掉点 | **混合架构**：Qwen3.5 (3:1), MiniMax-M1 (7:1), Nemotron-3, Kimi Linear |

#### 表 B：核心术语、方程不变量与易混踩坑速查表

| 术语 / 组件 | 首次用来解决什么核心问题 | 核心方程或系统不变量 | 极易混淆的对象或高危踩坑点 | 正文定位 |
| :--- | :--- | :--- | :--- | :--- |
| **矩阵吸收与解耦 RoPE（MLA）** | 在只缓存低维 $c_t^{KV}$ 的同时免除推理期解压 $K, V$ 的高昂开销 | $\tilde{W}_i^Q = (W_i^Q)^\top W_i^{UK}$，单独拼接共享旋转键 $k_t^R \in \mathbb{R}^{d_R}$ | 误把 RoPE 直接施加在压缩潜变量 $c_t^{KV}$ 上会污染 Value 向量；算 MLA 缓存大小时**切勿乘 2** | 1.3.2 节 |
| **无状态输入门控（$\gamma_t, \beta_t$）** | 让线性注意力具备遗忘与原地键值覆写能力，同时不牺牲并行训练 | $S_t = \gamma_t(I - \beta_t k_t k_t^\top)S_{t-1} + \beta_t k_t v_t^\top$，其中 $\gamma_t, \beta_t = f(x_t)$ | 一旦让门控依赖上一刻状态 $S_{t-1}$（传统 LSTM 写法），分块矩阵结合律立刻失效，训练退化为慢百倍的串行循环 | 2.2 / 2.3 节 |
| **Megakernels（ThunderKittens）** | 消除解码期逐算子启动间隙与长短序列混批导致的 SM 尾部空转气泡 | 单一常驻内核内用 HBM 信号量跨算子异步重叠 `QKV` 计算与 `KV/O` 预取 | 区别于仅融合单一注意力算子的 FlashAttention；巨核跨整个 Transformer 层融合，但手写维护与动态 Batch 适配极难 | 3.2 节 |
| **谱半径稳定化（Parcae）** | 根治循环深度 Transformer（RDM）高学习率下激活爆炸至 $10^{19}$ 的难题 | $\bar{A} = \operatorname{ZOH}(\operatorname{Diag}(-\exp(a))) \implies \rho(\bar{A}) < 1$ | 传统恒等残差 $\bar{A}=I$（$\rho=1$）在独立权重层没事，但在同权重循环 $T$ 次下仅属临界稳定，叠加残差 LN 反生损失尖峰 | 3.3 节 |
| **Token Choice vs Expert Choice** | 决定在 $N \times E$ 路由得分表上按行（词元）还是按列（专家）取 Top-$K$ | TC 总分配恒为 $N K$；EC 每专家恒接客 $C$ 次 | **EC 在全句训练时会利用未来词元分数决定当前词元去留（因果泄露）**，且无法直接用于 `Batch=1` 自回归解码；TC $K=1$ 时**严禁在 Top-1 后做 Softmax** | 4.2 节 |
| **细粒度切分 + 共享专家** | 消除粗粒度大专家的知识混合与通用基础语法跨专家重复存储 | 宽度缩 $1/m$、总数扩 $mN$、激活扩 $mK$（总参与 FLOPs 不变，组合数 $\binom{mN}{mK}$ 暴增） | 共享专家无需进路由器打分；多卡 EP 部署时将少量共享专家**每卡完整复制**即可实现零通信计算 | 4.3 节 |
| **无辅助损失动态偏置（DeepSeek-V3）** | 消除传统辅助损失 $\mathcal{L}_{\text{aux}}$ 对主语言建模梯度的反向拉扯干扰 | 选拔看 $\operatorname{Topk}(s_{i,t} + b_i)$，加权聚合与反传仍用纯净 $s_{i,t}$；$b_i$ 按负载在线加减 | 偏置 $b_i$ 是无梯度 `buffer`；绝对不能把 $s_{i,t} + b_i$ 直接当作乘在专家输出上的门控权重，否则偏置会直接扭曲特征幅值 | 5.2.2 节 |
| **Router z-loss 与 MegaBlocks** | 前者抑制 BF16 路由指数溢出舍入跳变，后者消除静态容量丢词随机性 | $\mathcal{L}_z = \frac{c_z}{T}\sum_t (\log \sum_i e^{z_{t,i}})^2$；变长块稀疏 Grouped GEMM | 开启静态容量 Token Dropping 的线上服务会出现“他人热门请求挤掉你的词元”的跨用户非确定性劣化 | 5.3 / 5.4 节 |

### 3. 跨章综合应用题（架构师实战设计账本）

**题目（联合设计一台单机 8×H100 80GB 即可流畅部署的百亿激活级 `128K` 长上下文混合 MoE 模型）**：
假设你负责设计新一代开源代码智能体基座模型 **`OpenCoder-Hybrid-MoE`**，目标是部署在**单台 8×H100（共 `640 GiB` HBM 显存）**节点上，同时支持 **$B = 16$ 路并发会话、每路上下文长度满载 $L = 131{,}072$（`128K`）词元**。模型具体架构规格如下：
- **主干规模**：共 `48` 层，隐藏维度 $d = 4096$；词表与输出头合占 `1.0B` 参数（可忽略细项，统一按整机总参数算权重显存）；
- **序列交互层（第 1、2 章融合：3:1 混合架构）**：每 4 层为一个周期——前 3 层采用 **Gated DeltaNet**（共 `36` 层，每层 $H = 32$ 头，单头 $d_k = d_v = 128$）；第 4 层采用 **DeepSeek MLA**（共 `12` 层，潜在维度 $d_c = 512$，解耦共享 RoPE 键维度 $d_R = 64$）。所有投影层合计每层约 `50M` 稠密参数（48 层注意力/线性核投影合计 `2.4B` 稠密参数）。
- **前馈网络层（第 4、5 章融合：细粒度共享专家 MoE）**：全部 `48` 层的 FFN 均采用 **DeepSeek-V3 风格 MoE**——每层配置 **$K_s = 1$ 个常驻共享专家 + $N_r = 64$ 个路由专家（每次用 Sigmoid + 动态偏置激活 $K_r = 7$ 个路由专家）**；单个细粒度 SwiGLU 专家中间维度 $d_{ff}^{\text{exp}} = 1024$（每个专家含 $3 \times d \times d_{ff}^{\text{exp}}$ 个参数）。
- **部署精度与并行策略**：全部模型权重采用 **FP8（1 字节/参数）** 量化存储；8 张 GPU 之间对 `64` 个路由专家采用 **8 路专家并行（8-way EP，每卡持有 8 个路由专家，那 1 个共享专家在每张卡本地复制）**；所有序列状态矩阵（Gated DeltaNet 的 $S_t$）与 MLA 的 KV Cache 均采用 **BF16（2 字节/元素）** 存储。

请完整核算以下三项核心工程指标，验证该架构能否在单台 8×H100（`640 GiB`）上跑通：
1. **模型总参数量与单 Token 激活参数量**：求整座模型的总参数量（以十亿 `B = 10^9` 为单位）与单个词元前向传播实际激活的参数量（`B`），以及全模型权重在 8 张卡上的总 FP8 显存占用（以 `GiB = 2^{30} bytes` 计，共享专家与非路由稠密参数若在 8 卡采用张量并行切分或仅共享专家复制影响极小，请按“路由专家分片不重复 + 稠密及共享专家每卡复制一份以省 TP 通信”的保守上限计算整机 8 卡合计权重显存）！
2. **满载 `16 × 128K` 并发下的状态 + KV Cache 总显存**：分别算出 16 路并发在 `128K` 长度下，**36 层 Gated DeltaNet 的固定状态总显存**与 **12 层 DeepSeek MLA 的 KV Cache 总显存**（以 `GiB` 计），并对比若 48 层全部使用传统 **标准 MHA** 需要多少 `GiB`！整机 `640 GiB` 装下权重与满载缓存后，还剩多少 `GiB` 显存余量供运行激活与巨核工作区？
3. **跨卡 EP 通信流量评估**：在解码单步处理 $B = 16$ 个并发新词元时，单层 8 卡 All-to-All（假设每个词元选出的 7 个路由专家平均有 6 个落在远端其他卡上，采用 **FP8 Dispatch + BF16 Combine**）全机一共传输多少 KiB 数据？

**完整推导解答**：

1. **总参数量、单 Token 激活参数量与整机 FP8 权重显存**：
   - **单专家参数量**：$P_{\text{exp}} = 3 \times 4096 \times 1024 = 12{,}582{,}912 \approx 12.583\text{M}$ 参数。
   - **48 层 MoE 参数汇总**：
     - 路由专家总参数 $= 48 \times 64 \times 12{,}582{,}912 = 38{,}654{,}705{,}664 \approx \mathbf{38.65\text{B}}$；
     - 共享专家总参数 $= 48 \times 1 \times 12{,}582{,}912 = 603{,}979{,}776 \approx \mathbf{0.60\text{B}}$；
     - 加上词表头 `1.0B` 与 48 层序列投影 `2.4B`（路由器本身仅 $48 \times 4096 \times 64 \approx 0.013\text{B}$），**模型唯一总参数量**为：
       $$P_{\text{total}} \approx 38.65 + 0.60 + 1.00 + 2.40 + 0.01 = \mathbf{42.66\text{B}}\text{（约 427 亿总参数）}$$
   - **单 Token 激活参数量**：每层激活 $1 + 7 = 8$ 个专家，48 层激活专家参数 $= 48 \times 8 \times 12.583\text{M} \approx 4.83\text{B}$；加上序列投影 `2.40B`（及输出头 `0.5B–1.0B`），**单 Token 激活参数仅约 $\mathbf{7.7\text{B} \sim 8.2\text{B}}$**（拥有 `43B` 模型的知识容量，却只付 `8B` 稠密模型的推理计算成本！）。
   - **8 卡整机 FP8 权重显存（按非路由部分全复制的极保守上限）**：
     - `38.65B` 路由专家在 8 卡间无重叠分片，合计占 $38.65 \times 10^9\text{ bytes} \approx 36.00\text{ GiB}$（每卡仅 `4.5 GiB`）；
     - 非路由部分（`1.0 + 2.4 + 0.6 = 4.0B`）即便在全部 8 张卡上完整复制不切分（零 TP `AllReduce` 通信！），每卡占 $4.0 \times 10^9\text{ bytes} \approx 3.73\text{ GiB}$，8 卡合计 $29.8\text{ GiB}$；
     - 整机 8 卡权重总占用上限仅 **$36.0 + 29.8 = \mathbf{65.8\text{ GiB}}$**（平均每张 80GB H100 仅用掉 **`8.23 GiB`** 存权重！）。

2. **`16 × 128K` 满载状态 + KV Cache 显存与整机可行性核验**：
   - **36 层 Gated DeltaNet 固定状态显存**（完全独立于 `128K` 长度！）：
     每请求每层 $32 \times 128 \times 128 = 2^{19}$ 个 BF16 元素 $= 1\text{ MiB}$。故 $B = 16$ 并发跨 36 层总状态显存仅为：
     $$\mathrm{Mem}_{\text{GDN}} = 16 \times 36 \times 1\text{ MiB} = 576\text{ MiB} \approx \mathbf{0.56\text{ GiB}}\text{（不到 1 GiB！）}$$
   - **12 层 DeepSeek MLA 的 KV Cache 显存**：
     每词元每层缓存 $d_c + d_R = 512 + 64 = 576$ 个 BF16 元素 $= 1152\text{ bytes}$。16 路并发 $\times 131{,}072$ 词元 $\times 12$ 层：
     $$\mathrm{Mem}_{\text{MLA}} = 16 \times 2^{17} \times 12 \times 1152\text{ bytes} = 2^{21} \times 13{,}824\text{ bytes} = \frac{13{,}824}{2^{9}}\text{ GiB} = \mathbf{27.00\text{ GiB}}$$
   - **震撼对比**：两者合计序列记忆显存仅为 **$0.56 + 27.00 = \mathbf{27.56\text{ GiB}}$**！而如果 48 层全部采用传统 **标准 MHA**（每层每词元 $2 \times 4096 \times 2 = 16\text{ KiB}$），同样 `16 × 128K` 并发将需要 $16 \times 131{,}072 \times 48 \times 16\text{ KiB} = \mathbf{1{,}536\text{ GiB}}$（直接把 `640 GiB` 的整机撑爆 $2.4$ 倍以上！本混合+MLA 方案将长文本记忆显存**狂砍了 $98.2\%$**！）。
   - **整机显存余量**：$640 - 65.8\text{ (权重)} - 27.56\text{ (满载缓存)} = \mathbf{546.6\text{ GiB}}$ 充裕余量！这意味着这台 8×H100 不仅能轻松跑通 `16 × 128K`，甚至可以把并发直接拉升 10 倍以上到 **`160+` 路 `128K` 并发会话**！

3. **单层解码步跨卡 EP 通信流量**：
   - 每个词元隐藏向量维度 $d = 4096$：FP8 Dispatch 单包 $4096\text{ bytes} = 4\text{ KiB}$，BF16 Combine 单包 $8\text{ KiB}$；
   - 每个词元向远端卡收发 6 个路由专家分支，单词元流量 $= 6 \times (4 + 8)\text{ KiB} = 72\text{ KiB}$；
   - 全批 $B = 16$ 个并发解码词元在单层全机总网络流量仅为 $16 \times 72\text{ KiB} = \mathbf{1{,}152\text{ KiB}} = \mathbf{1.125\text{ MiB}}$——在 H100 单机 `900 GB/s` 的 NVSwitch 双向总带宽面前，单层通信耗时仅在**微秒（$\mu\text{s}$）级**，若配合融合通信巨核几乎可完全隐藏！

### 4. 下一步学习衔接

在本讲中，我们已经多次看到“算法复杂度必须向 GPU Tensor Core、SRAM-HBM 存储层级以及 NVLink 通信带宽低头”的硬件法则。那么，一张现代 GPU 与 TPU 内部究竟是如何排布流式多处理器（SM）、张量核心、线程束（Warp）调度器与多级缓存的？我们又该如何亲手用 Triton 与 CUDA 写出零 HBM 冗余读写的融合算子与 FlashAttention 内核？请继续进入下一讲系统核心篇章——**[Lec05-GPU与TPU硬件架构及性能优化](Lec05-GPU与TPU硬件架构及性能优化.md)**！
