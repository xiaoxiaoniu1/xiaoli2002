# A1-02：现代 Transformer 语言模型组件与组装实战（RMSNorm / RoPE / SwiGLU / 因果多头注意力）

- **课程与作业版本**：斯坦福 CS336 *Language Modeling from Scratch*（2026 春季版 · Assignment 1 `Version 26.0.3` Section 3）
- **配套精讲视频**：跟着斯坦福公开课手搓大模型 · 第一章构建 Transformer 语言模型（Bilibili `BV1NV8t6AE4T` 分 P2–P7）
- **分 P 视频链接与时长**：[P2 整体骨架与 Linear/Embedding (21:05)](https://www.bilibili.com/video/BV1NV8t6AE4T?p=2&t=0) ｜ [P3 Pre-Norm 与 RMSNorm (07:30)](https://www.bilibili.com/video/BV1NV8t6AE4T?p=3&t=0) ｜ [P4 旋转位置编码 RoPE (20:06)](https://www.bilibili.com/video/BV1NV8t6AE4T?p=4&t=0) ｜ [P5 缩放点积与因果 MHA (23:30)](https://www.bilibili.com/video/BV1NV8t6AE4T?p=5&t=0) ｜ [P6 门控前馈网络 SwiGLU (09:06)](https://www.bilibili.com/video/BV1NV8t6AE4T?p=6&t=0) ｜ [P7 完整 TransformerLM 组装 (09:25)](https://www.bilibili.com/video/BV1NV8t6AE4T?p=7&t=0)（总时长 `01:30:42`）
- **权威资料来源**：2026 春季官方题面 `cs336_assignment1_basics.pdf` Section 3、官方测试套件 `tests/adapters.py` & `tests/test_model.py` & `tests/test_nn_utils.py`、Bilibili 1080P 原片板书与时间轴字幕
- **笔记标识与生成日期**：`A1-02` ｜ `2026-12-26`
- **专属配图目录**：`assets/A1-02-Transformer架构`
- **前后篇导航**：返回总目录 [00-CS336五大作业实战总目录与实验室集群运行指南](../00-CS336五大作业实战总目录与实验室集群运行指南.md) | 配套理论讲义 [Lec03-Transformer架构演进与训练细节](../../课程/Lec03-Transformer架构演进与训练细节.md) | 上一篇 [A1-01-Unicode与字节级BPE分词器实战](A1-01-Unicode与字节级BPE分词器实战.md) | 下一篇 [A1-03-损失函数、AdamW优化器与训练循环实战](A1-03-损失函数、AdamW优化器与训练循环实战.md)

![原视频封面](assets/A1-02-Transformer架构/cover.jpg)

---

## 导读：从零手搓现代 LLaMA/Qwen 风格解码器与作业红线契约

在上一篇 [A1-01-Unicode与字节级BPE分词器实战](A1-01-Unicode与字节级BPE分词器实战.md) 中，我们已经将原始 Unicode 文本压缩成了取值在 $\{0, 1, \dots, V-1\}$ 之间的整数词元序列（Token IDs）。进入 Assignment 1 的核心心脏——**Section 3：Transformer 语言模型架构（共 29 分，占全作业近三分之一分值）**，我们要从最底层的张量参数容器出发，亲手搭建出一套与工业界主流开源基座（LLaMA 3、Qwen 2.5/3）完全同构的**仅解码器预归一化（Decoder-only Pre-Norm）Transformer 语言模型**。

与市面上调用 `torch.nn.TransformerDecoder` 或 `nn.MultiheadAttention` 拼积木的入门教程截然不同，CS336 官方题面第 1 页立下了严格的**「从零构建（From-Scratch）白名单红线」**。在动笔写第一行代码前，请先核对以下许可与禁用边界：

> [!important] CS336 Section 3 官方 API 白名单与禁用红线（必读）
> - **唯一允许使用的 `torch.nn` / `torch.nn.functional` 组件**：
>   1. 参数包装器：`torch.nn.Parameter`；
>   2. 模块容器基类：`torch.nn.Module`、`torch.nn.ModuleList`、`torch.nn.Sequential`、`torch.nn.ModuleDict`；
>   3. 参数初始化工具：题面 Section 3.3.1 显式要求使用 `torch.nn.init.trunc_normal_`；
>   4. 数值稳定 Sigmoid：题面 `Problem (positionwise_feedforward)` 显式许可使用 `torch.sigmoid`。
> - **严禁调用的高层封装（调用即违背题面契约）**：
>   `nn.Linear`、`F.linear`、`nn.Embedding`、`F.embedding`、`nn.LayerNorm`、`nn.RMSNorm`、`F.rms_norm`、`F.silu`、`nn.SiLU`、`F.softmax`、`torch.softmax`、`nn.MultiheadAttention`、`F.scaled_dot_product_attention`。
> - **鼓励使用的基础张量原语**：
>   一切基础 `torch.*` 张量创建与数学运算（`torch.empty`、`torch.ones`、`torch.arange`、`torch.tril`、`torch.exp`、`torch.rsqrt`、`torch.cos`、`torch.sin`、`torch.max`、`torch.sum`、`masked_fill` 等），以及官方环境中预装的维度自解释神器 `einops`（`einsum`、`rearrange`）与 `jaxtyping`。

### 0.1 全局架构鸟瞰：六大核心组件与形状不变量

对照 2017 年 Vaswani 原始编码器-解码器架构，CS336 实现的现代解码器语言模型做了四处决定性的工业级演进（理论脉络详见配套讲义 [Lec03-Transformer架构演进与训练细节](../../课程/Lec03-Transformer架构演进与训练细节.md)）：保留右侧自回归解码器主干、改用**残差外前置均方根归一化（Pre-Norm RMSNorm）**、用**旋转位置编码（RoPE）**替代输入端绝对位置相加、用**无偏置三矩阵门控网络（SwiGLU）**替代双层 ReLU FFN，并**全面移除所有线性层的偏置项（Bias-Free）**。

![CS336版现代Transformer语言模型整体架构与前向传播伪代码](assets/A1-02-Transformer架构/transformer_lm_architecture_pseudocode.png)

来源时间：[00:03:55–00:04:15](https://www.bilibili.com/video/BV1NV8t6AE4T?p=2&t=235) — 读图要点：左侧框图与右侧伪代码一一对应。输入整数张量 `token_ids` 形状为 `(batch_size, seq_len)`，经 `Token Embedding` 升维为 `(batch_size, seq_len, d_model)` 后，穿过 `N` 个输入输出同形状的 `TransformerBlock`（残差主干上仅有纯粹的 `+` 号，所有 `RMSNorm` 均退居子层支路入口，且 `RoPE` 仅作用于注意力支路的 `Q` 和 `K`）；出块后再经一次 `Final RMSNorm` 与输出线性头 `LM Head`，最终返回形状为 `(batch_size, seq_len, vocab_size)` 的未归一化对数几率 `logits`。

抓住**「主干形状不变量」**是避免多维张量调试迷路的第一秘诀：从 `Token Embedding` 输出开始，流经第 $1$ 层直至第 `num_layers` 层 `TransformerBlock` 输出，再到 `Final RMSNorm` 输出，残差主干张量的形状**恒定为 `(batch_size, seq_len, d_model)`**；直到最后一步 `LM Head` 线性投影，最后一维才从隐藏维度 `d_model` 映射到词表维度 `vocab_size`。

### 0.2 行主序内存排布、任意前导批次维与 `einops` 自解释约定

阅读官方 PDF Section 3.2.1 时，许多同学会在数学公式与代码转置之间产生第一次混淆：为什么题面公式 (2) 写的是列向量左乘 $y = W x$，而 PyTorch 代码里却要写成右乘转置 $y = x W^\top$？

根源在于**C / Python / PyTorch 默认采用行主序（Row-Major）连续内存排布**。为了把批量维度（`batch_size`）、序列维度（`seq_len`）乃至多头注意力的头维度（`num_heads`）统一放在张量形状的最左侧以便 GPU 并行广播，PyTorch 中的单个特征向量天然按**行向量** $x \in \mathbb{R}^{1 \times d_{\text{in}}}$ 存储；当权重矩阵统一按官方契约存储为 $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ 时，行向量约定下的矩阵乘法必须写为：

$$
Y = X W^\top
$$

其中各符号与张量维度定义如下：

- $X \in \mathbb{R}^{\dots \times d_{\text{in}}}$：带任意数量前导类批次维度（`...`，如 `batch_size`、`seq_len`、`num_heads`）的输入激活张量；
- $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$：按 `(out_features, in_features)` 形状存储的权重参数矩阵；
- $Y \in \mathbb{R}^{\dots \times d_{\text{out}}}$：仅对最后一维完成线性变换、其余前导维度原样保留的输出张量。

在编写支持任意前导维度（官方单测会同时用 3D 张量与 4D 张量考验你的算子！）的代码时，手写一长串 `.view(...).transpose(1, 2)` 极易在维度增减时引发隐蔽 Bug。官方强烈推荐使用 `einops.einsum` 与 `einops.rearrange`——用轴名称加省略号 `...` 替代魔术数字下标，让代码本身成为维度说明书。

![带批次维度的矩阵乘法广播机制与einops自解释写法对比](assets/A1-02-Transformer架构/batched_matmul_einsum_broadcast.png)

来源时间：[00:07:00–00:07:45](https://www.bilibili.com/video/BV1NV8t6AE4T?p=2&t=420) — 读图要点：对于三维张量 `batch_a` `(2, 2, 2)` 与二维矩阵 `w` `(2, 2)`，`batch_a @ w` 隐式将矩阵乘法广播到前导维度；而改写为 `einsum(batch_a, w, "b n k, k m -> b n m")`（或通用前导维写法 `"... d_in, d_out d_in -> ... d_out"`）后，不仅能自动推导是否需要转置 `W`，还能在输入变为四维 `(batch, head, seq, d_in)` 时零修改无缝兼容。

### 0.3 代码组织建议与实验室 Slurm 集群高效验收姿势

官方仓库 `cs336_basics/` 初始为空目录，你可以自由设计模块结构。为了方便后续 Assignment 2（系统与算子优化）直接复用，推荐采用高内聚的模块化布局（例如在 `cs336_basics/model.py` 中集中实现本篇全部 `nn.Module` 组件，在 `cs336_basics/nn_utils.py` 中实现 `silu`、`softmax`、`scaled_dot_product_attention` 等无状态纯函数），并在 `tests/adapters.py` 中只写薄薄的导入与权重加载胶水代码。

> [!note] 实验室 5 节点 12×RTX 3090 Slurm 集群调试与单测建议
> 本篇涉及的 14 项官方单元测试（`tests/test_model.py` 与 `tests/test_nn_utils.py`）全部基于极小规模快照张量（`batch_size=4, seq_len=12, d_model=64, d_ff=128, n_layers=3, vocab_size=10000`），纯 CPU 运行整套测试仅需 **0.8～1.5 秒**：
> 1. **日常单测无需排队申请 GPU**：在集群工作目录 `/data/home/xli/cs336/assignment1-basics` 下直接执行 `uv run pytest tests/test_model.py` 即可秒级反馈，切勿为跑单测占用多卡 3090 节点。
> 2. **低精度（FP16 / BF16）与设备迁移专项自检**：官方快照默认在 CPU `float32` 下比对，容易掩盖「忘记传 `device` 导致 `cos/sin` 留在 CPU」或「`RMSNorm` 在 FP16 下平方溢出」两类致命隐患。建议在所有单测跑通后，用单卡交互式命令做一次 10 秒钟的跨设备混合精度冒烟测试：
>    `srun -p gpu --gres=gpu:1 --cpus-per-task=4 --pty uv run python -c "import torch; ..."`（验证模型 `.to('cuda', dtype=torch.bfloat16)` 与 `torch.float16` 前向输出无 `NaN` 且无 `RuntimeError: Expected all tensors to be on the same device`）。RTX 3090（Ampere 架构 SM86）原生支持 `bfloat16` Tensor Core，后续 `A1-03` 实训大模型时将主力采用 BF16 混合精度，大体积 checkpoint 与预分词数据集请统一落盘至大容量目录 `~/data1/cs336/a1/`。

**本篇「三层防剧透」食用指南**：每道 `Problem` 的**默认展开层**仅展示数学推导、图示、`adapters.py` 精确接口契约与高频挂单测踩坑清单；自己动手写代码卡壳时，点开第一层折叠框 **`> [!tip]- 卡壳点我`** 获取分步算子提示；写完跑通（或百思不得其解）后，再点开第二层折叠框 **`> [!example]- 对照点我`** 核对通过全部 2026 春季快照测试的完整参考代码与手推数值追踪。

---

## 第一章 基础参数层手写实战：无偏置 `Linear` 与查表 `Embedding`

任何庞大的 Transformer 语言模型拆到底层，99% 以上的参数都承载在两类最基础的模块上：执行连续向量空间仿射投影的 **`Linear` 线性层**，以及连接离散符号与连续几何空间的 **`Embedding` 词元嵌入层**。本章先攻克这两块基石，并借机打通 PyTorch `nn.Parameter` 注册、`device`/`dtype` 工厂参数传递以及 `load_state_dict` 权重映射的标准范式。

### 1.1 `Problem (linear)`：无偏置线性投影层与截断正态初始化（1 分）

#### 1.1.1 问题动机、内存布局与方差守恒初始化

在现代大模型（自 PaLM 与 LLaMA 起）中，所有线性层均移除了常数偏置项 $b$，简化为纯粹的矩阵-向量线性映射。移除偏置不仅减少了参数与访存开销，在配合前置归一化（Pre-Norm）时还能消除冗余的平移自由度，提升低精度训练的数值稳定性。

![线性层行主序张量变换与二维矩阵乘积示意图](assets/A1-02-Transformer架构/linear_row_major_projection.png)

来源时间：[00:11:00–00:11:50](https://www.bilibili.com/video/BV1NV8t6AE4T?p=2&t=660) — 读图要点：输入张量形状为 `(batch_size, sequence_length, d_in)`，仅最后一个特征维 `d_in` 参与线性变换并映射为 `d_out`。图中下方以单行向量 `[1, 2, 3]`（`1×3`）右乘变换矩阵得到 `[6, 12, 18, 24]`（`1×4`），直观展示了前导维度广播、末维收缩点积的计算实质。

根据官方题面 Section 3.3.2 的强制规定，你的 `Linear` 类内部**必须将权重参数存储为形状 `(out_features, in_features)` 的矩阵 $W$（绝不能存成转置后的 $W^\top$）**。这一规定有两重工程考量：
1. **与 PyTorch 生态 `state_dict` 二进制兼容**：PyTorch 内置 `nn.Linear` 的 `.weight` 形状正是 `(out_features, in_features)`，官方测试快照中的所有权重（如 `layers.0.ffn.w1.weight` 形状为 `(d_ff, d_model)`）均按此排布；
2. **`einsum` 轴语义清晰**：使用 `einsum(x, self.weight, "... d_in, d_out d_in -> ... d_out")` 时，无需关心手动转置 `.T`，底层会自动调用高效的转置 GEMM 内核。

在参数初始化方面，若初始权重过大，前向激活与反向梯度会在深层连乘中指数级爆炸；若过小，则会迅速坍缩为零。题面 Section 3.3.1 给定采用 **Glorot / Xavier 风格的截断正态分布（Truncated Normal Distribution）**：

$$
W_{i,j} \sim \mathcal{N}_{\text{trunc}}\!\left(\mu = 0,\; \sigma^2 = \frac{2}{d_{\text{in}} + d_{\text{out}}},\; a = -3\sigma,\; b = 3\sigma\right)
$$

其中各符号含义如下：

- $d_{\text{in}}, d_{\text{out}} \in \mathbb{Z}^+$：线性层的输入特征维度（`in_features`）与输出特征维度（`out_features`）；
- $\sigma = \sqrt{\frac{2}{d_{\text{in}} + d_{\text{out}}}}$：兼顾前向传播激活方差（需除以 $d_{\text{in}}$）与反向传播梯度方差（需除以 $d_{\text{out}}$）的折中标准差；
- $[a, b] = [-3\sigma, 3\sigma]$：截断上下界，利用 `torch.nn.init.trunc_normal_` 剔除距离均值超过 $3$ 个标准差的极端离群值（正态分布落在 $[-3\sigma, 3\sigma]$ 之外的概率约为 $0.27\%$，但在数十亿参数规模下，不截断必然采样出数百个高达 $5\sigma \sim 6\sigma$ 的极端初始权重，极易诱发第 1 步训练尖峰）。

#### 1.1.2 接口契约、`adapters.py` 接线与验收命令

| 契约项 | 规范要求 |
| :--- | :--- |
| **推荐类名与签名** | `class Linear(torch.nn.Module):`<br>`def __init__(self, in_features: int, out_features: int, device: torch.device \| None = None, dtype: torch.dtype \| None = None)`<br>`def forward(self, x: torch.Tensor) -> torch.Tensor` |
| **参数存储命名与形状** | 建议命名为 `self.weight = nn.Parameter(...)`，形状严格为 `(out_features, in_features)` |
| **`adapters.py` 对接钩子** | `run_linear(d_in: int, d_out: int, weights: Float[Tensor, " d_out d_in"], in_features: Float[Tensor, " ... d_in"]) -> Float[Tensor, " ... d_out"]` |
| **输入输出维度契约** | 输入 `x` 形状 `(..., d_in)`（支持 1D/2D/3D/4D 等任意前导维），输出形状 `(..., d_out)`，无 `bias` 参数 |
| **集群验收命令** | `cd /data/home/xli/cs336/assignment1-basics && uv run pytest -k test_linear` |

> [!warning] `Problem (linear)` 高频踩坑自检清单
> 1. **把方差 $\sigma^2$ 当成标准差 `std` 传给 `trunc_normal_`**：`nn.init.trunc_normal_(tensor, mean, std, a, b)` 的第三个参数是**标准差 $\sigma$**，务必先开平方算 `std = math.sqrt(2.0 / (in_features + out_features))`，不要漏掉 `sqrt`！
> 2. **漏传截断边界 `a=-3*std, b=3*std`**：PyTorch 的 `nn.init.trunc_normal_` 默认参数是 `a=-2.0, b=2.0`（绝对数值 $\pm 2$，而非 $\pm 2\sigma$，更不是题面要求的 $\pm 3\sigma$）！如果只传 `mean` 和 `std` 而不显式指定 `a=-3.0 * std, b=3.0 * std`，截断区间将完全错误。
> 3. **权重存成了 `(in_features, out_features)`**：虽然前向写 `x @ self.weight` 看似省了一个转置，但在 `run_linear` 和后续整机 `load_state_dict` 加载官方 `(d_out, d_in)` 权重时会直接触发 `size mismatch` 崩溃。
> 4. **忽略 `device` 与 `dtype` 或用 `torch.randn` 造成双重初始化浪费**：创建空张量时应使用 `torch.empty((out_features, in_features), device=device, dtype=dtype)`——`torch.empty` 仅分配目标设备与精度的显存块而不做无意义的零填充或随机数生成，随后立即由 `trunc_normal_` 原地覆写，在初始化百亿参数模型时可省去一半启动时间。

> [!tip]- 卡壳点我：分步实现思路与关键算子提示（不含完整答案）
> 1. **第一步（构造器与参数注册）**：继承 `nn.Module`，第一行务必调用 `super().__init__()`。用 `torch.empty((out_features, in_features), device=device, dtype=dtype)` 分配张量，并用 `nn.Parameter(...)` 包装后赋给 `self.weight`。
> 2. **第二步（截断正态原地初始化）**：计算 `std = math.sqrt(2.0 / (in_features + out_features))`，调用 `nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3.0 * std, b=3.0 * std)`。
> 3. **第三步（支持任意前导维的前向投影）**：在 `forward(self, x)` 中使用 `einops.einsum(x, self.weight, "... d_in, d_out d_in -> ... d_out")`（或等价的 `x @ self.weight.T`）。
> 4. **第四步（`adapters.py` 接线）**：在 `run_linear` 中实例化 `Linear(d_in, d_out, device=in_features.device, dtype=in_features.dtype)`，调用 `layer.load_state_dict({"weight": weights})`（要求类内属性名恰好叫 `weight`），返回 `layer(in_features)`。

> [!example]- 对照点我：完整参考实现代码、`adapters.py` 接线与逐行状态追踪
> 下面给出严格遵循官方契约、可通过 `test_linear` 快照检验的完整实现：
>
> ```python
> # 文件位置建议：cs336_basics/model.py
> import math
> import torch
> import torch.nn as nn
> from einops import einsum
> from jaxtyping import Float
> from torch import Tensor
>
>
> class Linear(nn.Module):
>     """无偏置线性变换层：y = x W^T，其中 W 形状为 (out_features, in_features)。"""
>
>     def __init__(
>         self,
>         in_features: int,
>         out_features: int,
>         device: torch.device | None = None,
>         dtype: torch.dtype | None = None,
>     ) -> None:
>         super().__init__()
>         self.in_features = in_features
>         self.out_features = out_features
>         # 仅分配内存块，避免双重初始化开销
>         self.weight = nn.Parameter(
>             torch.empty((out_features, in_features), device=device, dtype=dtype)
>         )
>         self.reset_parameters()
>
>     def reset_parameters(self) -> None:
>         std = math.sqrt(2.0 / (self.in_features + self.out_features))
>         nn.init.trunc_normal_(
>             self.weight,
>             mean=0.0,
>             std=std,
>             a=-3.0 * std,
>             b=3.0 * std,
>         )
>
>     def forward(self, x: Float[Tensor, " ... d_in"]) -> Float[Tensor, " ... d_out"]:
>         return einsum(x, self.weight, "... d_in, d_out d_in -> ... d_out")
> ```
>
> 对应的 `tests/adapters.py` 接线代码：
>
> ```python
> def run_linear(
>     d_in: int,
>     d_out: int,
>     weights: Float[Tensor, " d_out d_in"],
>     in_features: Float[Tensor, " ... d_in"],
> ) -> Float[Tensor, " ... d_out"]:
>     from cs336_basics.model import Linear
>
>     layer = Linear(d_in, d_out, device=in_features.device, dtype=in_features.dtype)
>     layer.load_state_dict({"weight": weights})
>     return layer(in_features)
> ```
>
> **关键状态追踪（极小输入手推验证）**：
> - 设 `d_in = 3, d_out = 2`，给定权重矩阵 $W = \begin{bmatrix} 1.0 & 2.0 & -1.0 \\ 0.5 & 0.0 & 2.0 \end{bmatrix} \in \mathbb{R}^{2 \times 3}$；
> - 输入三维批次张量 $x$ 形状为 `(batch=1, seq=2, d_in=3)`，数值为 `[[[1.0, 2.0, 3.0], [2.0, 0.0, -1.0]]]`；
> - 第 1 个 token `[1, 2, 3]` 与 $W$ 两行分别做点积：$1(1)+2(2)+3(-1) = 2.0$，$1(0.5)+2(0)+3(2) = 6.5$；
> - 第 2 个 token `[2, 0, -1]` 与 $W$ 两行分别做点积：$2(1)+0(2)+(-1)(-1) = 3.0$，$2(0.5)+0(0)+(-1)(2) = -1.0$；
> - 最终输出张量形状为 `(1, 2, 2)`，数值精确等于 `[[[2.0, 6.5], [3.0, -1.0]]]`。

---

### 1.2 `Problem (embedding)`：词元嵌入查表层与高维语义映射（1 分）

#### 1.2.1 从 One-Hot 稀疏乘法到 $O(1)$ 高级张量索引

分词器输出的每个 Token ID 本质上只是一个离散的类别编号（例如 ID `101` 代表汉字“谁”，ID `102` 代表“猫”），整数大小本身不携带任何语义距离（编号 `101` 与 `102` 的语义未必比 `101` 与 `8888` 更接近）。词元嵌入层（Token Embedding）维护一张形状为 `(vocab_size, d_model)` 的可学习浮点数查找表 $E \in \mathbb{R}^{V \times d_{\text{model}}}$，将每个离散整数 ID $t$ 映射为表中的第 $t$ 行连续稠密向量 $E_{t, :} \in \mathbb{R}^{d_{\text{model}}}$。

![输入嵌入层查表机制与多维词向量语义空间投影示意图](assets/A1-02-Transformer架构/embedding_lookup_semantic_space.png)

来源时间：[00:17:20–00:17:55](https://www.bilibili.com/video/BV1NV8t6AE4T?p=2&t=1040) — 读图要点：上半部分以 GPT-2 词表规模（`50257 × 512`）为例，输入整数 ID `101` 直接定位并取出词向量矩阵的第 `101` 行（512 维浮点数向量），前向过程零浮点乘加运算（0 FLOPs）；下半部分展示了反向传播更新嵌入表行向量后形成的连续几何结构，语义相近或满足类比关系（如“马克龙 - 法国 + 美国 ≈ 特朗普”）的词元在向量空间中呈现清晰的线性方位关系。

从线性代数视角看，取出矩阵 $E$ 的第 $t$ 行等价于用第 $t$ 个分量为 $1$、其余 $V-1$ 个分量为 $0$ 的独热行向量（One-Hot Vector）$\mathbf{e}_t^\top \in \{0, 1\}^{1 \times V}$ 左乘嵌入矩阵：

$$
\text{Embedding}(t) = \mathbf{e}_t^\top E = E[t, :]
$$

其中各符号定义如下：

- $V = \text{num\_embeddings} \in \mathbb{Z}^+$：词表总大小（即合法 Token ID 范围为 $0 \le t < V$）；
- $d_{\text{model}} = \text{embedding\_dim} \in \mathbb{Z}^+$：模型隐藏层特征维度；
- $E \in \mathbb{R}^{V \times d_{\text{model}}}$：嵌入权重矩阵，按题面 Section 3.3.1 规定采用标准正态截断分布初始化：

$$
E_{i,j} \sim \mathcal{N}_{\text{trunc}}\!\left(\mu = 0,\; \sigma^2 = 1,\; a = -3,\; b = 3\right)
$$

**补充解释（为何 `Embedding` 初始化标准差取 $1$ 而非 $\sqrt{2/(V + d_{\text{model}})}$？）**：若误套用 `Linear` 的 Xavier 公式，当 $V = 50257, d_{\text{model}} = 768$ 时，$\sigma \approx 0.0063$！要知道 `Embedding` 执行的是**单行选取**而非 $V$ 项求和——单行选取不会像 $d_{\text{in}}$ 维内积那样把方差放大 $V$ 倍。若初始标准差只有 $0.0063$，初始词向量模长将微弱如噪声；取 $\sigma = 1$ 才能保证进入第 1 个残差块前每个维度的激活方差恰为 $\mathcal{O}(1)$。而在工程实现上，**绝对不能真的构造 One-Hot 张量去做矩阵乘法**（那会凭空浪费 $2 B S V d_{\text{model}}$ 的海量 FLOPs 与显存），直接利用 PyTorch 的**高级整数张量索引（Advanced Indexing）** `self.weight[token_ids]` 即可在 $O(B \cdot S \cdot d_{\text{model}})$ 内存拷贝内一步到位！

#### 1.2.2 接口契约、`adapters.py` 接线与验收命令

| 契约项 | 规范要求 |
| :--- | :--- |
| **推荐类名与签名** | `class Embedding(torch.nn.Module):`<br>`def __init__(self, num_embeddings: int, embedding_dim: int, device: torch.device \| None = None, dtype: torch.dtype \| None = None)`<br>`def forward(self, token_ids: torch.Tensor) -> torch.Tensor` |
| **参数存储命名与形状** | `self.weight = nn.Parameter(...)`，形状严格为 `(num_embeddings, embedding_dim)`（`d_model` 必须在最后一维！） |
| **`adapters.py` 对接钩子** | `run_embedding(vocab_size: int, d_model: int, weights: Float[Tensor, " vocab_size d_model"], token_ids: Int[Tensor, " ..."]) -> Float[Tensor, " ... d_model"]` |
| **输入输出维度契约** | 输入整数张量 `token_ids` 形状 `(...)`（如 `(batch_size, seq_len)`），输出浮点张量形状 `(..., embedding_dim)` |
| **集群验收命令** | `cd /data/home/xli/cs336/assignment1-basics && uv run pytest -k test_embedding` |

> [!warning] `Problem (embedding)` 高频踩坑自检清单
> 1. **误用 `F.one_hot(token_ids, num_embeddings) @ self.weight`**：除了违反禁用 `torch.nn.functional` 的红线外，在 $V = 50257$、序列长度 $1024$、`batch_size = 32` 时，仅一个 One-Hot 中间张量就会瞬间撑爆 **6.6 GB** 显存！直接写 `self.weight[token_ids]` 才是正解。
> 2. **把 `token_ids` 强行限定为二维 `(batch, seq)`**：某些同学在 `forward` 里写 `B, S = token_ids.shape`，一旦单测或推理脚本传入一维序列 `(seq_len,)` 或三维张量就会抛出 `ValueError: not enough values to unpack`。实际上 PyTorch 高级索引 `self.weight[token_ids]` 天然支持任意维度的整数索引张量！
> 3. **当 `token_ids` 为 `int32` / `uint16` 转来的非 `long` 类型时报错**：PyTorch 张量索引要求下标张量为 `torch.long`（即 `torch.int64`）或布尔型；若外部数据加载器从 `np.uint16` 转换后是 `int32`，稳妥起见可在索引前确保 `token_ids` 为整型（PyTorch 2.x 已支持 `int32`/`int64` 索引，但绝不能是 `float`）。

> [!tip]- 卡壳点我：分步实现思路与关键算子提示（不含完整答案）
> 1. **第一步（分配嵌入表参数）**：继承 `nn.Module` 并调用 `super().__init__()`；使用 `torch.empty((num_embeddings, embedding_dim), device=device, dtype=dtype)` 包装为 `nn.Parameter` 存入 `self.weight`。
> 2. **第二步（$\mathcal{N}(0, 1)$ 截断初始化）**：调用 `nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)`。
> 3. **第三步（零循环向量化查表）**：在 `forward(self, token_ids)` 中直接返回 `self.weight[token_ids]`（若担心非 `int64` 索引兼容性，可写 `self.weight[token_ids.long()]` 或直接 `self.weight[token_ids]`）。

> [!example]- 对照点我：完整参考实现代码、`adapters.py` 接线与逐行状态追踪
> 下面给出可通过 `test_embedding` 快照验证的完整实现与适配器接线：
>
> ```python
> # 文件位置建议：cs336_basics/model.py
> class Embedding(nn.Module):
>     """词元嵌入查表层：将任意形状 (...) 的整数 Token ID 映射为 (..., embedding_dim) 稠密向量。"""
>
>     def __init__(
>         self,
>         num_embeddings: int,
>         embedding_dim: int,
>         device: torch.device | None = None,
>         dtype: torch.dtype | None = None,
>     ) -> None:
>         super().__init__()
>         self.num_embeddings = num_embeddings
>         self.embedding_dim = embedding_dim
>         self.weight = nn.Parameter(
>             torch.empty((num_embeddings, embedding_dim), device=device, dtype=dtype)
>         )
>         self.reset_parameters()
>
>     def reset_parameters(self) -> None:
>         nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)
>
>     def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
>         return self.weight[token_ids]
> ```
>
> 对应的 `tests/adapters.py` 接线代码：
>
> ```python
> def run_embedding(
>     vocab_size: int,
>     d_model: int,
>     weights: Float[Tensor, " vocab_size d_model"],
>     token_ids: Int[Tensor, " ..."],
> ) -> Float[Tensor, " ... d_model"]:
>     from cs336_basics.model import Embedding
>
>     layer = Embedding(vocab_size, d_model, device=weights.device, dtype=weights.dtype)
>     layer.load_state_dict({"weight": weights})
>     return layer(token_ids)
> ```
>
> **关键状态追踪（极小查表手推验证）**：
> - 设词表大小 `num_embeddings = 4`，向量维度 `embedding_dim = 2`，权重表 $E = \begin{bmatrix} 0.1 & 0.2 \\ -0.5 & 0.8 \\ 1.2 & -0.3 \\ 0.0 & 0.9 \end{bmatrix} \in \mathbb{R}^{4 \times 2}$；
> - 输入二维批次 `token_ids = torch.tensor([[2, 0, 2], [1, 3, 0]])`，形状 `(2, 3)`；
> - `self.weight[token_ids]` 将每个整数替换为 $E$ 中对应行：第 0 句 `[2, 0, 2]` 变为 `[[1.2, -0.3], [0.1, 0.2], [1.2, -0.3]]`；第 1 句 `[1, 3, 0]` 变为 `[[-0.5, 0.8], [0.0, 0.9], [0.1, 0.2]]`；
> - 输出张量形状精确变为 `(2, 3, 2)`，且同一 Token ID `2` 在不同位置查出的向量完全一致，反向传播时这两处的梯度会在 `self.weight.grad[2]` 上自动累加。

### 1.3 本章小结

本章完成了 Transformer 的两块原子参数层：`Linear` 以 `(d_out, d_in)` 行主序存储无偏置矩阵并采用 $\sigma = \sqrt{2/(d_{\text{in}} + d_{\text{out}})}$ 的 $\pm 3\sigma$ 截断正态初始化，借助 `einsum` 实现任意前导批次维的线性收缩；`Embedding` 以 `(vocab_size, d_model)` 存储嵌入查找表并采用 $\sigma = 1$ 的 $\pm 3$ 截断正态初始化，利用 PyTorch 高级整数索引在零乘加 FLOPs 下完成离散符号到连续隐藏空间的抬升。统一命名内部参数为 `self.weight` 并透传 `device`/`dtype`，为后续复杂模块的 `load_state_dict` 一键权重加载奠定了零摩擦基础。

---

## 第二章 残差流稳定器与非线性门控：`RMSNorm` 与 `SwiGLU` 前馈网络

进入 Transformer 块内部后，我们需要解决深层神经网络训练的两大核心矛盾：第一，如何在数十层残差累加过程中抑制激活幅值失控、同时保持反向梯度高速公路畅通无阻（由 **Pre-Norm + `RMSNorm`** 解决）；第二，如何在注意力层聚合跨位置上下文之后，对每个位置的特征执行高表达力且硬件友好的非线性重整（由 **`SwiGLU` 门控前馈网络**解决）。

### 2.1 `Problem (rmsnorm)`：均方根层归一化与混合精度防溢出铁律（1 分）

#### 2.1.1 Pre-Norm 干净残差流与 `RMSNorm` 数学机制

在 2017 年原始 Transformer 的后置归一化（Post-Norm，$x_{l+1} = \text{LN}(x_l + F_l(x_l))$）中，归一化算子直接卡在残差主干上，反向传播梯度每回传一层都要被迫乘上一次归一化层的雅可比矩阵，导致底层梯度指数衰减，训练初期极易崩溃。CS336 采用现代大模型标配的**前置归一化（Pre-Norm）**拓扑：

![原始Post-Norm与CS336版Pre-Norm残差流拓扑对比图](assets/A1-02-Transformer架构/post_norm_vs_pre_norm_topology.png)

来源时间：[00:00:15–00:00:42](https://www.bilibili.com/video/BV1NV8t6AE4T?p=3&t=15) — 读图要点：对比左图（`Add & Norm` 串在主干上）与右图（CS336 版 `Pre-Norm`），右图从底部 `Token Embedding` 直达顶部 `Final RMSNorm` 之间有一条完全无阻挡的加法直通残差流（Clean Residual Stream），损失梯度可以沿恒等映射 $\frac{\partial x_L}{\partial x_l} = I + \dots$ 无损回传至最底层；同时由于主干信号未经缩放，必须在最后一个 `TransformerBlock` 之后、输出 `Linear` 之前补加一层 `Final RMSNorm`。

在具体归一化算子上，Zhang & Sennrich (2019) 指出传统 LayerNorm 的成功主要归功于**重缩放不变性（Re-scaling Invariance）**而非均值中心化（Re-centering）。因此 **均方根层归一化（Root Mean Square Layer Normalization, RMSNorm）** 直接省去了计算均值 $\mu$ 与减法平移的两次归约访存，也一并移除了偏置参数 $\beta$。给定单个位置的特征激活向量 $a \in \mathbb{R}^{d_{\text{model}}}$，其第 $i$ 个分量的归一化公式为：

$$
\text{RMSNorm}(a)_i = \frac{a_i}{\text{RMS}(a)} \cdot g_i, \qquad \text{RMS}(a) = \sqrt{\frac{1}{d_{\text{model}}} \sum_{j=1}^{d_{\text{model}}} a_j^2 + \varepsilon}
$$

其中各符号与量纲定义如下：

- $a \in \mathbb{R}^{d_{\text{model}}}$：输入张量沿最后一个特征维度的单个 token 激活向量；
- $\text{RMS}(a) \in \mathbb{R}^+$：该 token 向量的均方根标量（代码归约时保持维度 `keepdim=True`，形状为 `(..., 1)`）；
- $\varepsilon \in \mathbb{R}^+$：防止全零输入导致除零 `NaN` 的微小常数，默认固定为 `1e-5`；
- $g = (g_1, \dots, g_{d_{\text{model}}})^\top \in \mathbb{R}^{d_{\text{model}}}$：所有批次与序列位置共享的可学习增益（Gain）参数向量，按题面 Section 3.3.1 规定**全 $1$ 初始化（$g = \mathbb{1}$）**。

![RMSNorm以4x4张量为例的四步逐行缩放与增益广播流程图](assets/A1-02-Transformer架构/rmsnorm_4x4_workflow.png)

来源时间：[00:01:02–00:02:55](https://www.bilibili.com/video/BV1NV8t6AE4T?p=3&t=62) — 读图要点：图中以 `4×4` 矩阵（4 个 token，每个 4 维）完整手推了四步状态变化。第 1 行 `[2, 2, -2, -2]` 的平方均值开根号为 `RMS_1 = 2.0`，相除后变为单位均方根向量 `[1.0, 1.0, -1.0, -1.0]`；第 4 行原本高达 `[10, 20, 20, 10]` 的大激活值被自动拉回 `[0.63, 1.26, 1.26, 0.63]`；最后形状为 `(4,)` 的可学习向量 `g` 从右往左广播扩展为 `4×4`，与归一化结果逐元素相乘得到输出 $Y$。

正是这种逐行除以其自身均方根的机制，赋予了 `RMSNorm` 严格的**正比例缩放不变性**：对任意正常数 $\alpha > 0$，只要 $\varepsilon$ 可忽略，就有 $\text{RMSNorm}(\alpha a) \approx \text{RMSNorm}(a)$。我们在视频演示中可以直观验证这一性质：

![RMSNorm正比例缩放不变性的PyTorch运行实测结果](assets/A1-02-Transformer架构/rmsnorm_scale_invariance_demo.png)

来源时间：[00:07:01–00:07:28](https://www.bilibili.com/video/BV1NV8t6AE4T?p=3&t=421) — 读图要点：输入张量第 1 行为 `[1.0, 2.0, 3.0]`，第 3 行为放大 40 倍后的 `[40.0, 80.0, 120.0]`；经初始增益全为 `1` 的 `RMSNorm(d_model=3)` 处理后，第 1 行与第 3 行输出同为 `[0.4629, 0.9258, 1.3887]`，证明不论深层残差累积把激活模长推高多少倍，`RMSNorm` 都能将其精准拉回稳定的单位球面附近。

#### 2.1.2 为什么必须先 `x.to(torch.float32)` 升精度再转回原 `dtype`？

官方题面第 20 页专门用一段代码框强制要求：**必须在执行平方归约前将输入 `x` 升精度为 `torch.float32`，计算完成后再调用 `.to(in_dtype)` 转回原始数据类型！**

这不是可有可无的代码风格修饰，而是大模型混合精度训练中的一条生死线：
- 在 `torch.float16`（FP16，5 位指数 + 10 位尾数）下，可表示的最大有限正数仅为 **$65504$**。一旦某层残差流中某个激活分量 $|a_j| \ge 256$，直接计算 $a_j^2 \ge 65536 > 65504$ 就会立刻在平方这一步上溢为 **`inf`**！随后 $a_i / \infty = 0$（或者当分子也是 $\infty$ 时直接产生 `NaN`），整轮预训练瞬间报废。
- 在 `torch.bfloat16`（BF16，8 位指数 + 7 位尾数）下，虽然指数范围与 FP32 一致不会轻易溢出 `inf`，但仅 7 位尾数（十进制有效数字约 2～3 位）在跨数千维（如 $d_{\text{model}} = 4096$）做平方累加求均值时会遭遇严重的**大数吃小数（Catastrophic Precision Loss）**，导致归一化后的方差偏离预期并破坏反向梯度精度。
- 先转为 `float32` 计算平方均值与 `torch.rsqrt`（平方根倒数原生硬件指令，比 `1.0 / torch.sqrt(...)` 少一次除法且精度更高），最后 `.to(in_dtype)` 转回 FP16/BF16，访存开销几乎为零，却能彻底根除低精度溢出隐患。

#### 2.1.3 接口契约、`adapters.py` 接线与验收命令

| 契约项 | 规范要求 |
| :--- | :--- |
| **推荐类名与签名** | `class RMSNorm(torch.nn.Module):`<br>`def __init__(self, d_model: int, eps: float = 1e-5, device: torch.device \| None = None, dtype: torch.dtype \| None = None)`<br>`def forward(self, x: torch.Tensor) -> torch.Tensor` |
| **参数存储命名与形状** | 强烈建议命名为 `self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))`，与官方 `ln1.weight` / `ln2.weight` / `ln_final.weight` 键名直接对齐！ |
| **`adapters.py` 对接钩子** | `run_rmsnorm(d_model: int, eps: float, weights: Float[Tensor, " d_model"], in_features: Float[Tensor, " ... d_model"]) -> Float[Tensor, " ... d_model"]` |
| **输入输出维度与精度契约** | 输入 `x` 形状 `(..., d_model)`，`dtype` 为 `in_dtype`；内部升 FP32 计算，返回张量形状与 `dtype` 必须与 `x` 完全一致 |
| **集群验收命令** | `cd /data/home/xli/cs336/assignment1-basics && uv run pytest -k test_rmsnorm` |

> [!warning] `Problem (rmsnorm)` 高频踩坑自检清单
> 1. **把 `.eps` 写在了开根号外面**：公式是 $\sqrt{\text{mean}(x^2) + \varepsilon}$，`self.eps` **必须在 `sqrt` / `rsqrt` 括号内部**！如果写成了 `torch.sqrt(x.pow(2).mean(-1, keepdim=True)) + self.eps`，虽然前向当 $x=0$ 时分母不为零，但在 $x=0$ 处 $\frac{d}{dx}\sqrt{x^2} = \frac{x}{|x|}$ 的导数仍然是 `0/0 = NaN`！放在根号里面才能同时保护前向除法与反向传播导数！
> 2. **归约时漏写 `keepdim=True`**：`x_fp32.pow(2).mean(dim=-1)` 若不加 `keepdim=True`，形状会从 `(B, S, d_model)` 坍缩为 `(B, S)`；紧接着执行 `x_fp32 * rsqrt_val` 时，PyTorch 从右往左对齐 `d_model` 与 `S`，直接抛出维度不匹配异常（更可怕的是当测试恰好满足 `S == d_model` 时不报错却算出一堆乱码！）。
> 3. **与 `self.weight` 相乘的位置导致精度被提前拉回或升级失败**：在 `x_fp32 * rrms`（`float32`）乘以 `self.weight`（可能是 `float16`/`bfloat16`）时，PyTorch 会按提升规则保留 `float32`，最后统一 `.to(in_dtype)` 返回即可；切忌在乘 `self.weight` 之前就过早 downcast，或者忘了最后的 `.to(in_dtype)` 导致下游线性层收到 `float32` 输入而与 `float16` 权重发生 `dtype mismatch`！

> [!tip]- 卡壳点我：分步实现思路与关键算子提示（不含完整答案）
> 1. **第一步（全 1 增益参数注册）**：在 `__init__` 中保存 `self.d_model = d_model` 和 `self.eps = eps`，并用 `nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))` 创建 `self.weight`。
> 2. **第二步（保存原类型并升精度）**：在 `forward(self, x)` 开头写 `in_dtype = x.dtype`，然后 `x_fp32 = x.to(torch.float32)`。
> 3. **第三步（平方均值与 `torch.rsqrt`）**：计算 `rrms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)`，此时 `rrms` 形状为 `(..., 1)`。
> 4. **第四步（缩放并还原 `dtype`）**：计算 `result = x_fp32 * rrms * self.weight`，最后 `return result.to(in_dtype)`。

> [!example]- 对照点我：完整参考实现代码、`adapters.py` 接线与逐行状态追踪
> 下面给出可通过 `test_rmsnorm` 快照测试且完美兼容 FP16/BF16 混合精度的完整实现：
>
> ```python
> # 文件位置建议：cs336_basics/model.py
> class RMSNorm(nn.Module):
>     """均方根层归一化（RMSNorm），强制内部升 FP32 计算以防低精度平方上溢。"""
>
>     def __init__(
>         self,
>         d_model: int,
>         eps: float = 1e-5,
>         device: torch.device | None = None,
>         dtype: torch.dtype | None = None,
>     ) -> None:
>         super().__init__()
>         self.d_model = d_model
>         self.eps = eps
>         # 按题面 3.3.1 规定初始化为全 1，命名为 weight 直接匹配官方 state_dict 的 ln*.weight
>         self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))
>
>     def forward(self, x: Float[Tensor, " ... d_model"]) -> Float[Tensor, " ... d_model"]:
>         in_dtype = x.dtype
>         x_fp32 = x.to(torch.float32)
>         # rsqrt(u) = 1 / sqrt(u)，注意 keepdim=True 保持 (..., 1) 以便与最后一维广播
>         rrms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
>         result = x_fp32 * rrms * self.weight.to(torch.float32)
>         return result.to(in_dtype)
> ```
>
> 对应的 `tests/adapters.py` 接线代码：
>
> ```python
> def run_rmsnorm(
>     d_model: int,
>     eps: float,
>     weights: Float[Tensor, " d_model"],
>     in_features: Float[Tensor, " ... d_model"],
> ) -> Float[Tensor, " ... d_model"]:
>     from cs336_basics.model import RMSNorm
>
>     layer = RMSNorm(d_model=d_model, eps=eps, device=in_features.device, dtype=weights.dtype)
>     layer.load_state_dict({"weight": weights})
>     return layer(in_features)
> ```
>
> **关键状态追踪（FP16 防溢出对比手推验证）**：
> - 设 `d_model = 2, eps = 1e-5`，`weight = [2.0, 0.5]`（`float16`），输入单向量 `x = torch.tensor([300.0, 400.0], dtype=torch.float16)`；
> - **错误做法（未升 FP32）**：在 FP16 下 `300.0**2 = 90000 > 65504 -> inf`，`mean` 为 `inf`，`rsqrt(inf) = 0.0`，输出变成全零 `[0.0, 0.0]`，信号彻底丢失！
> - **正确做法（升 FP32）**：`x_fp32.pow(2)` 为 `[90000.0, 160000.0]`，均值为 `125000.0`；`rrms = 1 / sqrt(125000.00001) ≈ 0.002828427`；`x_fp32 * rrms` 得到 `[0.848528, 1.131371]`（均方根恰为 $1$）；再乘增益 `[2.0, 0.5]` 并转回 `float16`，得到精确结果 `[1.697, 0.5654]`。

---

### 2.2 `Problem (positionwise_feedforward)`：`SiLU` 激活与 `SwiGLU` 门控前馈网络（2 分）

#### 2.2.1 逐位置特征消化、`SiLU` 平滑曲线与三矩阵门控结构

在 Transformer 块中，多头自注意力负责**跨 Token 序列维度的信息路由与采集**，而紧随其后的逐位置前馈网络（Position-Wise Feed-Forward Network, FFN）则对序列中的**每一个 Token 向量独立施加完全相同的非线性映射**，将刚刚汇聚来的上下文特征消化、提炼并写回残差流。

![逐位置前馈网络FFN独立消化注意力上下文信息的直观示意](assets/A1-02-Transformer架构/ffn_token_context_digestion.png)

来源时间：[00:00:21–00:01:25](https://www.bilibili.com/video/BV1NV8t6AE4T?p=6&t=21) — 读图要点：在句子“帅哥，能加个微信吗？”中，经过注意力层后，“帅哥”与“加个微信”的向量已携带彼此的上下文信息；随后每个位置的向量各自独立穿过参数共享的 FFN（图中以早期 `512 → 2048 → 512` 双层 ReLU 网络示意），在高维投影空间中完成非线性特征组合与语义消歧。

从 2017 年的双层 ReLU FFN（$\text{FFN}_{\text{ReLU}}(x) = W_2 \max(0, W_1 x)$）到 LLaMA 3 / Qwen 2.5 采用的 **`SwiGLU`**（Shazeer, 2020），现代架构完成了两步关键升级：

**第一步升级：用处处光滑可导的 `SiLU`（又名 Swish-1）取代折线 `ReLU`**。`SiLU` 的定义为输入与其自身 Sigmoid 门值的乘积：

$$
\text{SiLU}(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}
$$

其中 $\sigma(x) = (1 + e^{-x})^{-1}$ 为标准逻辑斯谛 Sigmoid 函数（题面显式允许调用 `torch.sigmoid(x)` 以保证大负数下的数值稳定性）。

![SiLU与ReLU激活函数在零点附近的平滑性与负半轴形态对比](assets/A1-02-Transformer架构/silu_vs_relu_smoothness.png)

来源时间：[00:01:30–00:02:05](https://www.bilibili.com/video/BV1NV8t6AE4T?p=6&t=90) — 读图要点：右侧函数图像（同官方 PDF Figure 3）对比了绿色虚线 `ReLU` 与蓝色实线 `SiLU`。`ReLU` 在 $x=0$ 处存在不可导尖角，且在 $x < 0$ 半轴梯度恒死为零（Dead Neurons）；`SiLU` 在原点处一阶连续可导（$\text{SiLU}'(0) = 0.5$），并在 $(-2, 0)$ 区间保有一段轻微的非单调负值下探（最小值约为 $-0.278$），使负半轴特征仍能回传非零梯度以微调上游权重。

**第二步升级：引入门控线性单元（Gated Linear Unit, GLU）形成三矩阵 `SwiGLU`**。不同于单路激活，GLU 用一路经过非线性激活的投影充当“动态软开关”，去逐元素调制另一路纯线性上投影的特征流，最后再通过下投影矩阵还原回隐藏维度 $d_{\text{model}}$：

$$
\text{FFN}_{\text{SwiGLU}}(x) = W_2 \!\left( \text{SiLU}(W_1 x) \odot (W_3 x) \right)
$$

其中各符号与参数矩阵存储形状（必须严格核对，写反必挂单测！）定义如下：

- $x \in \mathbb{R}^{d_{\text{model}}}$：单个位置的输入特征向量（批量化输入形状为 `(..., d_model)`）；
- $W_1 \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$：**门控分支（Gate Projection）**上投影权重矩阵，其输出送入 `SiLU` 非线性激活；
- $W_3 \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$：**值分支（Up / Value Projection）**纯线性上投影权重矩阵，**不经过激活函数**，直接提供一条线性的梯度通路；
- $\odot$：Hadamard 逐元素乘法（在 `(..., d_ff)` 形状上对齐相乘）；
- $W_2 \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$：**下投影（Down Projection）**权重矩阵，将门控调制后的 $d_{\text{ff}}$ 维中间表示压缩回 $d_{\text{model}}$ 维。

![SwiGLU三矩阵四步张量运算流程与8比3参数守恒原理图](assets/A1-02-Transformer架构/swiglu_three_matrix_workflow.png)

来源时间：[00:02:23–00:03:50](https://www.bilibili.com/video/BV1NV8t6AE4T?p=6&t=143) — 读图要点：以 `(seq_len=4, d_model=4)` 输入为例，步骤 1 通过 $W_1$ 升维至 `d_ff`（图中为 6 列）并过 `SiLU`；步骤 2 通过同形状的 $W_3$ 升维构建无激活门控被乘项；步骤 3 将两张 `(4, 6)` 特征图逐元素相乘得到中间矩阵 $H$；步骤 4 乘以下投影矩阵 $W_2$ 恢复为 `(4, 4)` 输出。

#### 2.2.2 为什么 $d_{\text{ff}} \approx \frac{8}{3} d_{\text{model}}$ 且要对齐到 64 的整数倍？

很多初学者看到 $\frac{8}{3}$ 和 $64$ 倍数会觉得像是凭空捏造的魔法数字，其实它们分别来自**参数/算力预算守恒**与**GPU Tensor Core 硬件对齐**：

1. **参数量与 FLOPs 守恒推导**：在传统双矩阵 FFN 中，中间层取 $d_{\text{ff}}^{\text{old}} = 4 d_{\text{model}}$，两块矩阵总参数量为 $2 \times d_{\text{model}} \times (4 d_{\text{model}}) = 8 d_{\text{model}}^2$。改用 `SwiGLU` 后，每个 FFN 拥有 $W_1, W_2, W_3$ **三块**大小为 $d_{\text{model}} \times d_{\text{ff}}$ 的矩阵，总参数量为 $3 \times d_{\text{model}} \times d_{\text{ff}}$。令二者相等：
   $$
   3 \, d_{\text{model}} \, d_{\text{ff}} = 8 \, d_{\text{model}}^2 \implies d_{\text{ff}} = \frac{8}{3} d_{\text{model}}
   $$
   这保证了在模型总参数量与前向矩阵乘 FLOPs 完全不变的前提下，白赚了门控机制带来的困惑度下降！
2. **对齐 64 倍数的 GPU 硬件根源**：当 $d_{\text{model}} = 1600$ 时，$\frac{8}{3} \times 1600 = 4266.67$ 既不是整数，也不是 2 的幂因子倍数。在 NVIDIA GPU（如实验室 RTX 3090 Ampere Tensor Core 或 H100 Hopper Tensor Core）上，CuBLAS 的高性能矩阵乘（GEMM）内核将矩阵切分为 $64 \times 64$、$128 \times 64$ 或 $128 \times 128$ 的线程块瓦片（CTA Tiles），且全局显存向量化加载指令（`LDG.128`，单次读取 16 字节 = 8 个 FP16/BF16 元素）要求行跨度对齐。若矩阵维度是像 `4267` 这样的奇数，CuBLAS 被迫回退到带边界越界掩码检查的慢速内核（甚至无法启用最高吞吐 Tensor Core 指令），实测算力利用率（MFU）可暴跌 **20%～35%**！将其四舍五入（或向上取整）对齐到 64 的倍数（例如 `round((8 / 3 * 1600) / 64) * 64 = 67 * 64 = 4288`），即可满血跑满 Tensor Core 流水线。

#### 2.2.3 接口契约、`adapters.py` 接线与验收命令

注意官方 `tests/test_model.py` 中对本节有两个独立单元测试：`test_silu_matches_pytorch`（测试 `run_silu`）和 `test_swiglu`（测试 `run_swiglu`，注意单测中会**显式传入给定的 `d_ff`**，如 `d_model=64, d_ff=128`！）。因此你的 `SwiGLU.__init__` 必须支持**显式接收 `d_ff: int | None = None`**（当外部传入 `d_ff` 时直接使用该 `d_ff`；未传时再默认按 $\frac{8}{3} d_{\text{model}}$ 对齐 64 倍数计算）！

| 契约项 | 规范要求 |
| :--- | :--- |
| **推荐函数与类签名** | `def silu(x: torch.Tensor) -> torch.Tensor`<br>`class SwiGLU(torch.nn.Module):`<br>`def __init__(self, d_model: int, d_ff: int \| None = None, device: torch.device \| None = None, dtype: torch.dtype \| None = None)`<br>`def forward(self, x: torch.Tensor) -> torch.Tensor` |
| **子模块命名与权重形状** | 强烈建议命名为 `self.w1` `(d_ff, d_model)`、`self.w2` `(d_model, d_ff)`、`self.w3` `(d_ff, d_model)`（全部复用 1.1 节手写的 `Linear`！），直接对齐官方 `ffn.w1.weight`、`ffn.w2.weight`、`ffn.w3.weight`！ |
| **`adapters.py` 对接钩子** | 1. `run_silu(in_features: Float[Tensor, " ..."]) -> Float[Tensor, " ..."]`<br>2. `run_swiglu(d_model: int, d_ff: int, w1_weight: Float[Tensor, " d_ff d_model"], w2_weight: Float[Tensor, " d_model d_ff"], w3_weight: Float[Tensor, " d_ff d_model"], in_features: Float[Tensor, " ... d_model"]) -> Float[Tensor, " ... d_model"]` |
| **集群验收命令** | `cd /data/home/xli/cs336/assignment1-basics && uv run pytest -k "test_silu_matches_pytorch or test_swiglu"` |

> [!warning] `Problem (positionwise_feedforward)` 高频踩坑自检清单
> 1. **把 $W_1, W_2, W_3$ 的角色搞混（最常见的挂单测原因！）**：许多开源 LLaMA 代码把下投影叫做 `w2` 或 `down_proj`，但也有少数文章把双分支写成 `SiLU(W1 x) * (W2 x)` 再乘 `W3`！请以 CS336 官方题面公式 (7) 与 `adapters.py` 注释为准：**`w1` 是过 `SiLU` 的上投影 `(d_ff, d_model)`，`w3` 是不过激活的线性上投影 `(d_ff, d_model)`，`w2` 是降维回 `d_model` 的下投影 `(d_model, d_ff)`**！
> 2. **在 `SwiGLU.__init__` 中写死了 `d_ff = round(8/3 * d_model ...)` 而忽略了外部传入的 `d_ff` 参数**：在 `test_swiglu` 中，`d_model = 64`，若按 $\frac{8}{3} \times 64 = 170.67$ 对齐 64 会算出 `192`（或向下取整 `128`），而后续 `TransformerBlock` / `TransformerLM` 配置可能传入任意指定的 `d_ff`！务必让 `d_ff` 作为构造参数传入（仅在 `d_ff is None` 时走自动对齐公式）。
> 3. **手写 `1.0 / (1.0 + torch.exp(-x))` 替代 `torch.sigmoid(x)`**：当输入元素 $x = -100.0$（FP32）或 $x = -20.0$（FP16）时，`torch.exp(-x)` 会直接上溢为 `inf`，虽在 FP32 下 `1 / inf = 0`，但在反向传播计算 `exp(-x) / (1 + exp(-x))^2` 时会出现 `inf / inf = NaN`！直接使用题面许可的 `torch.sigmoid(x)` 才能确保正负半轴双向梯度稳定。

> [!tip]- 卡壳点我：分步实现思路与关键算子提示（不含完整答案）
> 1. **第一步（实现 `silu` 纯函数）**：一行代码 `return x * torch.sigmoid(x)`，先在 `adapters.run_silu` 中接线跑通 `test_silu_matches_pytorch`。
> 2. **第二步（默认 `d_ff` 64 倍数对齐公式）**：当 `d_ff is None` 时，可用四舍五入对齐：`d_ff = int(round((8.0 * d_model / 3.0) / 64.0)) * 64`（检验：`d_model=1600` 时 `(8*1600/3)/64 = 66.666...`，`round` 为 `67`，`67 * 64 = 4288`，与题面 `Problem (transformer_accounting)` 给定的 `4,288` 分毫不差！注意加上 `max(64, ...)` 防止极小 `d_model` 退化为 `0`）。
> 3. **第三步（复用 `Linear` 构建三分支）**：实例化 `self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)`、`self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)`、`self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)`。注意 `Linear(in_features, out_features)` 的参数顺序是 `(输入维, 输出维)`，其内部 `.weight` 会自动存为 `(输出维, 输入维)`！
> 4. **第四步（前向门控组合）**：`return self.w2(silu(self.w1(x)) * self.w3(x))`。

> [!example]- 对照点我：完整参考实现代码、`adapters.py` 接线与逐行状态追踪
> 下面给出 `silu` 函数、`SwiGLU` 模块以及两个 `adapters.py` 钩子的完整参考实现：
>
> ```python
> # 文件位置建议：cs336_basics/nn_utils.py（或与 model.py 同文件）
> def silu(x: torch.Tensor) -> torch.Tensor:
>     """SiLU (Swish-1) 激活函数：x * sigmoid(x)。"""
>     return x * torch.sigmoid(x)
>
>
> # 文件位置建议：cs336_basics/model.py
> class SwiGLU(nn.Module):
>     """SwiGLU 逐位置门控前馈网络：FFN(x) = W2(SiLU(W1 x) * (W3 x))。"""
>
>     def __init__(
>         self,
>         d_model: int,
>         d_ff: int | None = None,
>         device: torch.device | None = None,
>         dtype: torch.dtype | None = None,
>     ) -> None:
>         super().__init__()
>         if d_ff is None:
>             # 四舍五入到最近的 64 倍数（如 d_model=1600 -> d_ff=4288），且至少为 64
>             d_ff = max(64, int(round((8.0 * d_model / 3.0) / 64.0)) * 64)
>         self.d_model = d_model
>         self.d_ff = d_ff
>
>         # 属性名 w1, w2, w3 直接对齐官方快照的 ffn.w1.weight / ffn.w2.weight / ffn.w3.weight
>         self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
>         self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
>         self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)
>
>     def forward(self, x: Float[Tensor, " ... d_model"]) -> Float[Tensor, " ... d_model"]:
>         gate = silu(self.w1(x))       # (..., d_ff)
>         up = self.w3(x)               # (..., d_ff)
>         return self.w2(gate * up)     # (..., d_model)
> ```
>
> 对应的 `tests/adapters.py` 接线代码：
>
> ```python
> def run_silu(in_features: Float[Tensor, " ..."]) -> Float[Tensor, " ..."]:
>     from cs336_basics.model import silu
>
>     return silu(in_features)
>
>
> def run_swiglu(
>     d_model: int,
>     d_ff: int,
>     w1_weight: Float[Tensor, " d_ff d_model"],
>     w2_weight: Float[Tensor, " d_model d_ff"],
>     w3_weight: Float[Tensor, " d_ff d_model"],
>     in_features: Float[Tensor, " ... d_model"],
> ) -> Float[Tensor, " ... d_model"]:
>     from cs336_basics.model import SwiGLU
>
>     ffn = SwiGLU(d_model=d_model, d_ff=d_ff, device=in_features.device, dtype=in_features.dtype)
>     ffn.load_state_dict(
>         {
>             "w1.weight": w1_weight,
>             "w2.weight": w2_weight,
>             "w3.weight": w3_weight,
>         }
>     )
>     return ffn(in_features)
> ```
>
> **关键状态追踪（门控抑制与放行手推验证）**：
> - 设 `d_model = 2, d_ff = 2`，输入单向量 $x = [1.0, 2.0]$；
> - 设 $W_1 = \begin{bmatrix} 2.0 & -1.0 \\ -5.0 & 0.0 \end{bmatrix}$，$W_3 = \begin{bmatrix} 1.0 & 1.0 \\ 3.0 & 1.0 \end{bmatrix}$，$W_2 = \begin{bmatrix} 1.0 & 1.0 \\ 0.0 & 2.0 \end{bmatrix}$；
> - 门控支路：$W_1 x = [0.0, -5.0]$；过 `SiLU` 后，$\text{SiLU}(0.0) = 0.0 \times 0.5 = 0.0$，$\text{SiLU}(-5.0) = -5.0 \times \sigma(-5.0) \approx -5.0 \times 0.006693 = -0.03346$；
> - 值支路：$W_3 x = [3.0, 5.0]$；
> - 逐元素门控：$h = \text{SiLU}(W_1 x) \odot (W_3 x) \approx [0.0 \times 3.0,\; -0.03346 \times 5.0] = [0.0, -0.1673]$（可见门控将第 0 通道精确清零，并对第 1 通道施加微弱负向放行）；
> - 下投影输出：$y = W_2 h \approx [-0.1673, -0.3346]$。

---

### 2.3 自测：混合精度边界与参数对齐迁移问答

在不翻看下方参考解答的前提下，请独立推演以下两个工程条件变化后的结果：

1. **条件变化一（FP16 vs BF16 溢出阈值诊断）**：假设某位同学在实现 `RMSNorm` 时**漏掉了 `x = x.to(torch.float32)`**。当他在实验室 RTX 3090 上分别用 `dtype=torch.float16` 和 `dtype=torch.bfloat16` 训练一个 $d_{\text{model}} = 1024$ 的深层模型时，在第 24 层某残差位置的输入向量所有分量恰好均为 $a_j = 300.0$（且 `weight` 全为 $1$）。请分别预测该错误代码在 **FP16** 和 **BF16** 下的前向输出数值，并指出为什么这种 Bug 在单元测试中往往无法被检出？
2. **条件变化二（`SwiGLU` 维度硬件对齐与参数增量核算）**：若你将模型隐藏维度设为 $d_{\text{model}} = 1024$（GPT-2 medium 规格），按“距离 $\frac{8}{3} d_{\text{model}}$ 最近的 64 整数倍”规则，$d_{\text{ff}}$ 应取多少？此时单个 `SwiGLU` 层的总参数量相比传统 $d_{\text{ff}}^{\text{old}} = 4 d_{\text{model}}$ 的无偏置双矩阵 ReLU FFN 相差百分之多少？

### 2.4 参考解答

1. **问题 1 解答与排错诊断**：
   - **在 `torch.float16` 下**：FP16 最大有限正数为 $65504$。计算 $a_j^2 = 300.0^2 = 90000 > 65504$，所有分量平方立即上溢为 `+inf`；均方根 $\text{RMS}(a) = +\infty$，于是 `rsqrt(+inf) = 0.0`（若写成 `x / sqrt(...)` 则是 `300.0 / inf = 0.0`），前向输出变成**全零向量 `[0.0, ..., 0.0]`**（若此时某个分量本身已是 `inf`，则会直接爆出 `inf / inf = NaN`）！
   - **在 `torch.bfloat16` 下**：BF16 拥有与 FP32 相同的 8 位阶码（最大正数约 $3.39 \times 10^{38}$），因此 $300.0^2 = 90000$ **不会上溢**；但由于 BF16 仅有 7 位尾数（分辨率步长在 $90000$ 附近高达 $2^{\lfloor \log_2 90000 \rfloor - 7} = 2^{16-7} = 512$！实际上 $90000 / 512 = 175.78125$，在 BF16 中 $90000$ 会被直接舍入为 $176 \times 512 = 90112$！），导致算出的 $\text{RMS} = \sqrt{90112} \approx 300.1866$，归一化输出约为 `0.9994 -> 1.0`，而在各分量大小悬殊（既有 $300$ 又有 $1.5$）的真实激活中，小分量的平方项在 BF16 累加时会被大数彻底吞噬为零，引发隐蔽的梯度漂移。
   - **为何官方单测查不出**：`tests/conftest.py` 中的 `in_embeddings` 是用 `torch.randn` 生成的标准正态 `float32` 张量（幅值绝大多数在 $[-3, 3]$ 且本身就是 FP32）。只有在测试中显式喂入 `torch.float16` 的大幅值张量（例如 `torch.full((2, 4, 64), 300.0, dtype=torch.float16)`）才能抓出漏写升精度的 Bug。

2. **问题 2 解答与核算验证**：
   - 先算理论值：$\frac{8}{3} \times 1024 = 2730.666\dots$；除以 $64$ 得 $42.666\dots$，四舍五入取整为 $43$，因此最近 64 倍数为 $d_{\text{ff}} = 43 \times 64 = \mathbf{2752}$（若误用向下取整则会得到 $42 \times 64 = 2688$，距 $2730.67$ 偏差 $42.67$，不如 $2752$ 的偏差 $21.33$ 近）。
   - 参数量对比：传统无偏置双矩阵 FFN 参数量为 $2 \times 1024 \times (4 \times 1024) = 8,388,608$；对齐后的三矩阵 `SwiGLU` 参数量为 $3 \times 1024 \times 2752 = 8,454,144$。二者相对差异仅为 $\frac{8,454,144 - 8,388,608}{8,388,608} = \frac{65,536}{8,388,608} = +0.78125\%$（不足 $0.8\%$），完美兼顾了预算守恒与 Tensor Core 64 对齐。

### 2.5 本章小结

本章攻克了单个位置内部的数值稳定与非线性变换双核心：`RMSNorm` 配合 Pre-Norm 架构守护了干净残差流，实现时必须严守「先升 FP32 求平方均值、$\varepsilon$ 置于根号内、保持归约维 `keepdim=True`、最后还原 `in_dtype`」四条铁律；`SwiGLU` 通过 $W_2(\text{SiLU}(W_1 x) \odot W_3 x)$ 引入平滑可导的乘法门控，并以 $d_{\text{ff}} \approx \frac{8}{3} d_{\text{model}}$ 对齐 64 整数倍实现了参数守恒与 GPU 算力满载。至此，模型已具备强大的单 Token 特征变换能力，但不同位置的 Token 之间依然彼此失联——下一章我们将打通序列位置感知与跨 Token 因果注意力引擎。

---

## 第三章 序列几何与注意力引擎：`RoPE`、安全 `Softmax`、缩放点积与因果多头自注意力

本章集中了整个 Assignment 1 Section 3 **工程复杂度最高、维度变换最密集、也是历届同学挂单元测试最惨烈**的四大组件（合计 13 分）：旋转位置编码 `RoPE`（2 分）、数值稳定 `softmax`（1 分）、带布尔掩码的 `scaled_dot_product_attention`（5 分）以及支持可选 `RoPE` 与批次位置切片的 `CausalMultiHeadSelfAttention`（5 分）。正如配套视频主讲人在 P4 与 P5 结尾感叹的那样，只要啃透本章的张量轴排布与广播对齐，整座 Transformer 大厦就已经建成了九成。

### 3.1 `Problem (rope)`：旋转位置编码（RoPE）二维子空间分解与非持久化缓存（2 分）

#### 3.1.1 用绝对位置的旋转实现相对位置的内积不变性

如果不显式注入位置信息，自注意力层对输入序列做任意排列置换都是等变的（即“我喜欢你”与“你喜欢我”在词袋视角下算出完全相同的注意力分布）。2021 年苏剑林提出的**旋转位置编码（Rotary Position Embedding, RoPE）**摒弃了在输入端把位置向量与词向量强行相加的传统做法，改为在每一层计算注意力内积之前，**根据每个 Token 所处的绝对位置下标 $i$，对其查询向量 $q^{(i)}$ 和键向量 $k^{(j)}$ 施加正交旋转变换**。

![RoPE旋转角度几何直觉与相对位置内积不变性证明图](assets/A1-02-Transformer架构/rope_relative_angle_invariance.png)

来源时间：[00:00:20–00:01:55](https://www.bilibili.com/video/BV1NV8t6AE4T?p=4&t=20) — 读图要点：第 1、2 栏以二维单位圆直观展示了“我（$0^\circ$）喜（$30^\circ$）欢（$60^\circ$）你（$90^\circ$）”的旋转编码——“我”与“欢”（距离 $2-0=2$）的夹角为 $60^\circ$，“喜”与“你”（距离 $3-1=2$）的夹角同样为 $60^\circ$；第 3 栏给出严格代数证明：因二维旋转矩阵满足正交性与群同态 $(R_m)^\top R_n = R_{-m} R_n = R_{n-m}$，旋转后的注意力点积 $(R_m q_m)^\top (R_n k_n) = q_m^\top R_{n-m} k_n$ **自动消去了绝对位置 $m, n$，严格只依赖于相对距离 $n - m$**；第 4 栏指出多频率叠加在宏观上自然诱导出远程注意力随距离衰减的优良归纳偏置。

对于 $d_k$ 维（$d_k$ 必为偶数）的查询或键向量 $q^{(i)} \in \mathbb{R}^{d_k}$（位于序列位置 $i \in \{0, 1, \dots, L-1\}$），官方题面 Section 3.4.3 将其**相邻两个坐标两两配对**，划分为 $d_k / 2$ 个相互正交的二维实子空间：第 $k$ 对子空间（$k \in \{1, 2, \dots, d_k/2\}$，对应 Python 0-indexed 下标 `(2k-2, 2k-1)`）按角度 $\theta_{i,k}$ 独立旋转：

$$
R^i = \operatorname{diag}\!\left(R_1^i,\; R_2^i,\; \dots,\; R_{d_k/2}^i\right) \in \mathbb{R}^{d_k \times d_k}, \qquad R_k^i = \begin{pmatrix} \cos\theta_{i,k} & -\sin\theta_{i,k} \\ \sin\theta_{i,k} & \cos\theta_{i,k} \end{pmatrix}, \qquad \theta_{i,k} = \frac{i}{\Theta^{(2k-2)/d_k}}
$$

其中各符号与量纲定义如下：

- $i \in \mathbb{Z}_{\ge 0}$：该 Token 在序列中的位置索引（由输入张量 `token_positions` 指定，支持非连续或偏移位置）；
- $k \in \{1, 2, \dots, d_k/2\}$：二维旋转子空间的组编号（注意当写成 0-indexed 偶数下标 $2m = 2k-2 \in \{0, 2, 4, \dots, d_k-2\}$ 时，分母指数简化为 $\Theta^{2m / d_k}$）；
- $\Theta \in \mathbb{R}^+$：控制旋转波长跨度的基数频率超参数（经典 LLaMA 1/2 与本作业单测取 $\Theta = 10000.0$，长上下文模型如 LLaMA 3 常扩大至 $500000.0$）；
- $R_k^i \in \mathbb{R}^{2 \times 2}$：作用在列向量 $\begin{pmatrix} x_{2k-2} \\ x_{2k-1} \end{pmatrix}$ 上的逆时针旋转子块（注意题面公式 (8) 采用**列向量左乘**约定！）。

展开第 $k$ 个 $2 \times 2$ 子块的列向量左乘：

$$
\begin{pmatrix} x'_{2k-2} \\ x'_{2k-1} \end{pmatrix} = \begin{pmatrix} \cos\theta_{i,k} & -\sin\theta_{i,k} \\ \sin\theta_{i,k} & \cos\theta_{i,k} \end{pmatrix} \begin{pmatrix} x_{2k-2} \\ x_{2k-1} \end{pmatrix} = \begin{pmatrix} x_{2k-2}\cos\theta_{i,k} - x_{2k-1}\sin\theta_{i,k} \\ x_{2k-2}\sin\theta_{i,k} + x_{2k-1}\cos\theta_{i,k} \end{pmatrix}
$$

观察上式右端即可发现：在代码中**根本不需要构造稀疏的 $d_k \times d_k$ 分块对角大矩阵**（那会把 $O(d_k)$ 计算劣化为 $O(d_k^2)$ 并浪费大量零乘法）！只需把偶数下标分量 $x_{\text{even}} = x[\dots, 0::2]$ 与奇数下标分量 $x_{\text{odd}} = x[\dots, 1::2]$ 拆出，与预计算好的 $\cos$、$\sin$ 缓存表做四次逐元素乘法与两次加减法，再交错拼回原形状即可在 $O(d_k)$ 时间内并行完成！

![RoPE分块对角矩阵分解与4x4张量偶奇配对旋转三步推演图](assets/A1-02-Transformer架构/rope_block_diagonal_pairwise_rotation.png)

来源时间：[00:02:15–00:04:30](https://www.bilibili.com/video/BV1NV8t6AE4T?p=4&t=135) — 读图要点：左栏展示了 $d \times d$ 分块对角矩阵 $R^i$（注意视频板书中为了配合行向量右乘，将子块记成了转置形式 $\begin{pmatrix}\cos & \sin \\ -\sin & \cos\end{pmatrix}$，但最终算出的展开式 $q_0 \cos - q_1 \sin$ 与 $q_0 \sin + q_1 \cos$ 同官方题面列向量左乘**完全等价**！）；右栏以 `4×4` 矩阵完整演示了拆出偶数位置列 $X_1 = (x_{*,0}, x_{*,2})$ 与奇数位置列 $X_2 = (x_{*,1}, x_{*,3})$、逐元素旋转后再交错合并回 `4×4` 的全流程。

#### 3.1.2 接口契约、`adapters.py` 接线与两大生死红线

| 契约项 | 规范要求 |
| :--- | :--- |
| **推荐类名与签名** | `class RotaryPositionalEmbedding(torch.nn.Module):`<br>`def __init__(self, theta: float, d_k: int, max_seq_len: int, device: torch.device \| None = None)`<br>`def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor` |
| **缓存注册铁律** | 使用 `self.register_buffer("cos_cached", ..., persistent=False)` 与 `sin_cached`（**`persistent=False` 绝不可漏！**），模块无任何可学习 `nn.Parameter` |
| **`adapters.py` 对接钩子** | `run_rope(d_k: int, theta: float, max_seq_len: int, in_query_or_key: Float[Tensor, " ... sequence_length d_k"], token_positions: Int[Tensor, " ... sequence_length"]) -> Float[Tensor, " ... sequence_length d_k"]` |
| **输入输出维度契约** | `x` 形状 `(..., seq_len, d_k)`（容忍任意数量前导批次维），`token_positions` 形状 `(..., seq_len)`，输出形状与 `dtype` 与 `x` 完全一致 |
| **集群验收命令** | `cd /data/home/xli/cs336/assignment1-basics && uv run pytest -k test_rope` |

> [!warning] `Problem (rope)` 高频踩坑自检清单（全篇挂单测率 Top 1！）
> 1. **【头号杀手】照搬 HuggingFace LLaMA 的「前后对半切分」而非官方题面的「相邻偶奇配对」**：
>    市面上大量开源代码（如 HuggingFace `transformers` 的 `rotate_half`）为了兼容早期权重转储，把向量切成了**前半段 `x[..., :d_k//2]` 与后半段 `x[..., d_k//2:]`** 配对旋转。但 **CS336 官方题面公式 (8)–(9) 与官方测试快照严格采用苏剑林原论文的相邻两维 `(2k-2, 2k-1)` 配对**（即 `x[..., 0::2]` 与 `x[..., 1::2]` 配对）！用前后对半切分虽然数学性质同构，但跑 `uv run pytest -k test_rope` 会 100% 触发数值快照完全不匹配的 `AssertionError`！
> 2. **【二号杀手】调用 `register_buffer` 时漏写 `persistent=False`**：
>    在 PyTorch 中，`register_buffer(name, tensor)` 的默认参数是 `persistent=True`，这会把 `cos` 和 `sin` 写入模块的 `state_dict`！当你独自跑 `test_rope` 时看似一切正常，但一到第四章跑 `test_transformer_block` 和 `test_transformer_lm` 调用 `model.load_state_dict(weights)` 时，由于官方参考 `weights` 字典里没有你的 buffer 键名，PyTorch 会当场炸出 **`RuntimeError: Error(s) in loading state_dict: Missing key(s) in state_dict: "...rope.cos_cached"`**！加上 `persistent=False`，它既能随 `model.to(device)` 自动迁移 GPU，又绝不会污染 `state_dict`！
> 3. **旋转后直接用 `torch.cat([rot_even, rot_odd], dim=-1)` 拼接**：
>    `torch.cat` 会把所有偶数维堆在前半截、所有奇数维堆在后半截，彻底打乱原本的坐标顺序 `[e0, o0, e1, o1, ...]`！正确做法是先在新建的末维堆叠 `torch.stack([rot_even, rot_odd], dim=-1)` 得到 `(..., seq_len, d_k // 2, 2)`，再用 `.flatten(-2)`（或 `rearrange(..., "... d_half two -> ... (d_half two)")`）交错展平！
> 4. **多头注意力传入 4D 张量 `(B, H, S, d_k)` 与 2D `token_positions` `(B, S)` 时的维度碰撞**：
>    当 `cos_cached` `(max_seq_len, d_k // 2)` 用形状为 `(B, S)` 的 `token_positions` 索引后，得到的 `cos` 形状为 `(B, S, d_k // 2)`。若此时 `x_even` 形状为 `(B, H, S, d_k // 2)`，直接写 `x_even * cos` 会因倒数第 3 维分别是 `H` 和 `B`（当 $B \neq 1$ 且 $B \neq H$ 时）而广播崩溃！无论是在 `RoPE.forward` 内自动对齐前导广播维，还是在 MHA 调用 `rope` 前对带批次维的 `token_positions` 执行 `.unsqueeze(-2)` 插入头广播轴 `(B, 1, S)`，都必须提前防御这一维度陷阱。

> [!tip]- 卡壳点我：分步实现思路与关键算子提示（不含完整答案）
> 1. **第一步（在 `__init__` 中用 FP32 预计算角度表）**：校验 `assert d_k % 2 == 0`。生成位置序列 `positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)` 与偶数维下标 `freqs_idx = torch.arange(0, d_k, 2, device=device, dtype=torch.float32)`；根据 $\theta_{i,k} = i / \Theta^{(2k-2)/d_k}$，先算逆频率 `inv_freq = 1.0 / (theta ** (freqs_idx / d_k))`（或 `theta ** (-freqs_idx / d_k)`），再用外积 `angles = einsum(positions, inv_freq, "seq, half_d -> seq half_d")` 得到 `(max_seq_len, d_k // 2)` 角度矩阵。
> 2. **第二步（非持久化注册 Buffer）**：调用 `self.register_buffer("cos_cached", torch.cos(angles), persistent=False)` 与 `sin_cached`。
> 3. **第三步（按 `token_positions` 切片并对齐精度）**：在 `forward(self, x, token_positions)` 中，通过高级索引 `cos = self.cos_cached[token_positions].to(x.dtype)` 和 `sin = self.sin_cached[token_positions].to(x.dtype)` 取出对应位置的三角函数值。
> 4. **第四步（偶奇切片旋转与交错展平）**：取 `x_even = x[..., 0::2]`、`x_odd = x[..., 1::2]`；计算 `rot_even = x_even * cos - x_odd * sin` 与 `rot_odd = x_even * sin + x_odd * cos`；最后用 `torch.stack([rot_even, rot_odd], dim=-1).flatten(-2)` 交错拼回 `(..., seq_len, d_k)`。

> [!example]- 对照点我：完整参考实现代码、`adapters.py` 接线与逐行状态追踪
> 下面给出支持任意前导批次维（含自动兼容 `(B, H, S, d_k)` 与 `(B, S)` 广播）、严格非持久化缓存并通过 `test_rope` 快照测试的完整参考代码：
>
> ```python
> # 文件位置建议：cs336_basics/model.py
> class RotaryPositionalEmbedding(nn.Module):
>     """旋转位置编码（RoPE）：相邻偶奇维 (2k-2, 2k-1) 二维子空间正交旋转，无学习参数。"""
>
>     def __init__(
>         self,
>         theta: float,
>         d_k: int,
>         max_seq_len: int,
>         device: torch.device | None = None,
>     ) -> None:
>         super().__init__()
>         if d_k % 2 != 0:
>             raise ValueError(f"RoPE requires even d_k, got {d_k}")
>         self.theta = theta
>         self.d_k = d_k
>         self.max_seq_len = max_seq_len
>
>         # 始终在 float32 下预计算三角函数表以保证长序列相位精度
>         positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
>         even_indices = torch.arange(0, d_k, 2, device=device, dtype=torch.float32)
>         inv_freq = 1.0 / (theta ** (even_indices / d_k))  # (d_k // 2,)
>         angles = einsum(positions, inv_freq, "seq, half_d -> seq half_d")  # (max_seq_len, d_k // 2)
>
>         # persistent=False 至关重要：随 .to(device) 迁移，但不混入 state_dict！
>         self.register_buffer("cos_cached", torch.cos(angles), persistent=False)
>         self.register_buffer("sin_cached", torch.sin(angles), persistent=False)
>
>     def forward(
>         self,
>         x: Float[Tensor, " ... seq_len d_k"],
>         token_positions: Int[Tensor, " ... seq_len"],
>     ) -> Float[Tensor, " ... seq_len d_k"]:
>         # 索引后形状为 (*token_positions.shape, d_k // 2)
>         cos = self.cos_cached[token_positions].to(dtype=x.dtype)
>         sin = self.sin_cached[token_positions].to(dtype=x.dtype)
>
>         # 防御性广播对齐：若 x 为 (B, H, S, d_k) 而 token_positions 为 (B, S)，
>         # 则 cos 当前为 (B, S, d_k//2)，需在 seq_len 之前补齐 head 单例维变为 (B, 1, S, d_k//2)
>         if cos.ndim == x.ndim - 1 and cos.ndim >= 3:
>             cos = cos.unsqueeze(-3)
>             sin = sin.unsqueeze(-3)
>
>         x_even = x[..., 0::2]  # (..., seq_len, d_k // 2)
>         x_odd = x[..., 1::2]   # (..., seq_len, d_k // 2)
>
>         rot_even = x_even * cos - x_odd * sin
>         rot_odd = x_even * sin + x_odd * cos
>
>         # 在末维堆叠为 (..., seq_len, d_k // 2, 2)，再将最后两维展平还原交错顺序 [e0, o0, e1, o1, ...]
>         return torch.stack([rot_even, rot_odd], dim=-1).flatten(start_dim=-2)
> ```
>
> 对应的 `tests/adapters.py` 接线代码：
>
> ```python
> def run_rope(
>     d_k: int,
>     theta: float,
>     max_seq_len: int,
>     in_query_or_key: Float[Tensor, " ... sequence_length d_k"],
>     token_positions: Int[Tensor, " ... sequence_length"],
> ) -> Float[Tensor, " ... sequence_length d_k"]:
>     from cs336_basics.model import RotaryPositionalEmbedding
>
>     rope = RotaryPositionalEmbedding(
>         theta=theta,
>         d_k=d_k,
>         max_seq_len=max_seq_len,
>         device=in_query_or_key.device,
>     )
>     return rope(in_query_or_key, token_positions)
> ```
>
> **关键状态追踪（$d_k = 4, \Theta = 10000$ 双位置手推验证）**：
> - 设输入含 2 个位置（`token_positions = [0, 1]`），$d_k = 4$，两对子空间的逆频率分别为 $\omega_1 = 10000^{-0/4} = 1.0$、$\omega_2 = 10000^{-2/4} = 0.01$；
> - **位置 $i = 0$**：角度 $(\theta_{0,1}, \theta_{0,2}) = (0, 0)$，$\cos = (1, 1), \sin = (0, 0)$；任意向量 $[1.0, 2.0, 3.0, 4.0]$ 旋转后**恒等于自身** `[1.0, 2.0, 3.0, 4.0]`（这是检验 RoPE 代码的第一条黄金不变量：**位置 0 必须是恒等变换**！）；
> - **位置 $i = 1$**：角度 $(\theta_{1,1}, \theta_{1,2}) = (1.0, 0.01)$（弧度），其中 $\cos(1) \approx 0.5403, \sin(1) \approx 0.8415$，$\cos(0.01) \approx 0.99995, \sin(0.01) \approx 0.01000$；
> - 对同一向量 $[1.0, 2.0, 3.0, 4.0]$：
>   - 第 1 对（高频维 `(1.0, 2.0)`）：$[1 \times 0.5403 - 2 \times 0.8415,\; 1 \times 0.8415 + 2 \times 0.5403] = [-1.1426,\; 2.0221]$；
>   - 第 2 对（低频维 `(3.0, 4.0)`）：$[3 \times 0.99995 - 4 \times 0.01000,\; 3 \times 0.01000 + 4 \times 0.99995] = [2.9599,\; 4.0298]$；
>   - 交错展平输出为 `[-1.1426, 2.0221, 2.9599, 4.0298]`，且旋转前后模长平方 $(-1.1426)^2 + 2.0221^2 + 2.9599^2 + 4.0298^2 = 30.0 = 1^2 + 2^2 + 3^2 + 4^2$ **严格守恒**！

---

### 3.2 `Problem (softmax)` & `Problem (scaled_dot_product_attention)`：数值稳定 Softmax 与带掩码缩放点积注意力（1 + 5 = 6 分）

#### 3.2.1 平移不变数值稳定 `Softmax`

在将注意力打分转化为归一化概率分布时，原始公式 $\text{softmax}(v)_i = \frac{e^{v_i}}{\sum_j e^{v_j}}$ 存在致命的指数爆炸风险：在 `float32` 中，$\exp(89) > 3.4 \times 10^{38}$ 直接上溢为 `inf`（官方 `test_softmax_matches_pytorch` 专门测试了 **`x + 100`** 的极端偏移用例！），进而导致 `inf / inf = NaN`。利用分子分母同乘常数 $e^{-c}$ 的代数恒等式（对任意实常数 $c$ 成立）：

$$
\text{softmax}(v)_i = \frac{\exp(v_i - c)}{\sum_{j=1}^{n} \exp(v_j - c)}, \qquad c = \max_{1 \le k \le n} v_k
$$

其中各符号定义如下：

- $v \in \mathbb{R}^n$：待归一化维度（第 `dim` 维）上的任意实数打分切片；
- $c = \max_k v_k$：沿指定维度 `dim` 求出的最大值（代码中保持 `keepdim=True`）；
- $v_i - c \le 0$：平移后的指数幂次，最大元素恒变为 $0$（对应 $\exp(0) = 1$），其余元素均落在 $(-\infty, 0]$ 区间，从而在任何浮点精度下都**绝对不可能发生指数上溢**，且分母至少包含一项 $1.0$，也**绝不可能下溢为零**。

#### 3.2.2 缩放因子 $\frac{1}{\sqrt{d_k}}$ 的方差推导与布尔掩码极性铁律

有了安全 `softmax`，即可构建 Vaswani et al. (2017) 定义的**缩放点积注意力（Scaled Dot-Product Attention, SDPA）**：

$$
\text{Attention}(Q, K, V; M) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + \Phi(M)\right) V, \qquad \Phi(M)_{i,j} = \begin{cases} 0, & \text{if } M_{i,j} = \text{True} \\ -\infty, & \text{if } M_{i,j} = \text{False} \end{cases}
$$

其中各符号与支持任意前导维的形状定义如下：

- $Q \in \mathbb{R}^{\dots \times n \times d_k}$：查询（Query）张量，`n = queries` 为查询序列长度，$d_k$ 为单头查询/键特征维度；
- $K \in \mathbb{R}^{\dots \times m \times d_k}$：键（Key）张量，`m = keys` 为键序列长度（注意自注意力训练时通常 $n = m$，但**官方测试 `conftest.py` 故意设置 `n_queries = 12, n_keys = 16`（$n \neq m$）**以检验你是否把查询长度和键长度写混！）；
- $V \in \mathbb{R}^{\dots \times m \times d_v}$：值（Value）张量，长度必须与键长度 $m$ 一致，特征维为 $d_v$；
- $M \in \{\text{True}, \text{False}\}^{\dots \times n \times m}$：可选布尔掩码（可含前导批次/头维度，或仅为二维 `(n, m)` 经广播对齐）。

**补充推导（为何必须除以 $\sqrt{d_k}$ 而非 $d_k$？）**：假设查询向量分量 $q_r$ 与键向量分量 $k_r$（$r = 1, \dots, d_k$）彼此独立且均服从零均值单位方差分布（$\mathbb{E}[q_r] = \mathbb{E}[k_r] = 0,\; \operatorname{Var}(q_r) = \operatorname{Var}(k_r) = 1$）。则单个乘积项满足 $\mathbb{E}[q_r k_r] = 0$，$\operatorname{Var}(q_r k_r) = \mathbb{E}[q_r^2]\mathbb{E}[k_r^2] = 1$。根据独立随机变量之和的方差可加性，内积 $S = \sum_{r=1}^{d_k} q_r k_r$ 的均值为 $0$，而**方差恰好放大为 $\operatorname{Var}(S) = d_k$，标准差为 $\sqrt{d_k}$**！当 $d_k = 64$ 或 $128$ 时，不缩放的内积动辄出现 $\pm 20$ 的悬殊极差，送入 `softmax` 后概率将坍缩为接近 `[0, ..., 1, ..., 0]` 的尖锐独热分布，使得 `softmax` 雅可比矩阵趋近全零（梯度饱和消失）。除以标准差 $\sqrt{d_k}$ 恰能将内积方差重新拉回 $\operatorname{Var}(S / \sqrt{d_k}) = \frac{d_k}{(\sqrt{d_k})^2} = 1$！

#### 3.2.3 接口契约、`adapters.py` 接线与验收命令

| 契约项 | 规范要求 |
| :--- | :--- |
| **推荐函数签名** | 1. `def softmax(x: torch.Tensor, dim: int) -> torch.Tensor`<br>2. `def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor \| None = None) -> torch.Tensor` |
| **`adapters.py` 对接钩子** | 1. `run_softmax(in_features: Float[Tensor, " ..."], dim: int) -> Float[Tensor, " ..."]`<br>2. `run_scaled_dot_product_attention(Q: Float[Tensor, " ... queries d_k"], K: Float[Tensor, " ... keys d_k"], V: Float[Tensor, " ... keys d_v"], mask: Bool[Tensor, " ... queries keys"] \| None = None) -> Float[Tensor, " ... queries d_v"]` |
| **集群验收命令** | `cd /data/home/xli/cs336/assignment1-basics && uv run pytest -k "test_softmax_matches_pytorch or test_scaled_dot_product_attention or test_4d_scaled_dot_product_attention"` |

> [!warning] `softmax` 与 `scaled_dot_product_attention` 高频踩坑自检清单
> 1. **【极高频挂单测大坑】布尔掩码 `True` / `False` 极性写反！**：
>    PyTorch 原生 `nn.MultiheadAttention` 的 `key_padding_mask` 规定 `True` 代表“要被遮挡忽略”，导致许多有经验的同学下意识写出 `scores.masked_fill(mask, float("-inf"))`！请瞪大眼睛看清 CS336 官方 PDF 第 24 页黑体说明：**在本作业中，`True` 表示允许注意力信息流通（保留），`False` 表示禁止关注（屏蔽为 $-\infty$）**！因此代码**必须写 `scores.masked_fill(~mask, float("-inf"))`**（或 `mask == False`）！
> 2. **在 `softmax` 中硬编码了 `dim=-1` 而忽略传入参数 `dim`**：
>    `Problem (softmax)` 明确要求对任意第 `i`（即 `dim`）维执行归一化！如果 `torch.max` 和 `torch.sum` 里写死了 `dim=-1`，当测试传入 `dim=0` 或 `dim=1` 时就会彻底算错。另外注意 `torch.max(x, dim=dim, keepdim=True)` 返回的是具名元组 `(values, indices)`，务必取 `.values`（或 `[0]`）！
> 3. **假设 `queries` 长度等于 `keys` 长度，或假设输入固定为 3D / 4D**：
>    `test_scaled_dot_product_attention` 传入 3D 张量且 `queries=12, keys=16`，`test_4d_scaled_dot_product_attention` 传入 4D 张量 `(batch, head, 12, 64)` 与 4D `mask` `(batch, head, 12, 16)`！使用 `einsum(Q, K, "... queries d_k, ... keys d_k -> ... queries keys")`（或 `Q @ K.transpose(-2, -1)`）才能同时通吃 3D、4D 乃至任意阶张量及非方阵序列长度。
> 4. **用 `-1e9` 代替 `float("-inf")` 导致低精度溢出或残余泄漏**：
>    在 FP16 下 `-1e9` 本身会溢出为 `-inf`，但在某些极端大幅值分数下用固定有限负数（如 `-1e4`）可能无法让 `exp` 严格归零；统一使用 `float("-inf")`（或 `-torch.inf`），经 `softmax` 平移后 `exp(-inf) = 0.0` 在 IEEE 754 标准下精确成立（只要同一行不全为 `False`）。

> [!tip]- 卡壳点我：分步实现思路与关键算子提示（不含完整答案）
> 1. **第一步（实现通用维度 `softmax`）**：计算 `x_max = torch.max(x, dim=dim, keepdim=True).values`；计算 `exp_x = torch.exp(x - x_max)`；返回 `exp_x / torch.sum(exp_x, dim=dim, keepdim=True)`。
> 2. **第二步（计算缩放注意力打分）**：从 `d_k = Q.shape[-1]` 获取特征维度，用 `scores = einsum(Q, K, "... queries d_k, ... keys d_k -> ... queries keys") / math.sqrt(d_k)` 计算缩放内积矩阵。
> 3. **第三步（施加布尔掩码与归一化）**：若 `mask is not None`，执行 `scores = scores.masked_fill(~mask, float("-inf"))`；随后沿最后一个键序列维 `dim=-1` 调用刚刚手写的 `attn_probs = softmax(scores, dim=-1)`。
> 4. **第四步（加权聚合 `V`）**：返回 `einsum(attn_probs, V, "... queries keys, ... keys d_v -> ... queries d_v")`。

> [!example]- 对照点我：完整参考实现代码、`adapters.py` 接线与逐行状态追踪
> 下面给出同时通过 `test_softmax_matches_pytorch`、`test_scaled_dot_product_attention`（3D）和 `test_4d_scaled_dot_product_attention`（4D）的完整参考实现：
>
> ```python
> # 文件位置建议：cs336_basics/nn_utils.py（或 model.py）
> def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
>     """数值稳定 Softmax：沿指定维度 dim 减去最大值后再求指数归一化。"""
>     x_max = torch.max(x, dim=dim, keepdim=True).values
>     exp_x = torch.exp(x - x_max)
>     return exp_x / torch.sum(exp_x, dim=dim, keepdim=True)
>
>
> def scaled_dot_product_attention(
>     Q: Float[Tensor, " ... queries d_k"],
>     K: Float[Tensor, " ... keys d_k"],
>     V: Float[Tensor, " ... keys d_v"],
>     mask: Bool[Tensor, " ... queries keys"] | None = None,
> ) -> Float[Tensor, " ... queries d_v"]:
>     """支持任意前导批次维与布尔掩码（True=保留, False=屏蔽）的缩放点积注意力。"""
>     d_k = Q.shape[-1]
>     scores = einsum(Q, K, "... queries d_k, ... keys d_k -> ... queries keys") / math.sqrt(d_k)
>     if mask is not None:
>         scores = scores.masked_fill(~mask, float("-inf"))
>     attn_probs = softmax(scores, dim=-1)
>     return einsum(attn_probs, V, "... queries keys, ... keys d_v -> ... queries d_v")
> ```
>
> 对应的 `tests/adapters.py` 接线代码：
>
> ```python
> def run_softmax(in_features: Float[Tensor, " ..."], dim: int) -> Float[Tensor, " ..."]:
>     from cs336_basics.model import softmax
>
>     return softmax(in_features, dim=dim)
>
>
> def run_scaled_dot_product_attention(
>     Q: Float[Tensor, " ... queries d_k"],
>     K: Float[Tensor, " ... keys d_k"],
>     V: Float[Tensor, " ... keys d_v"],
>     mask: Bool[Tensor, " ... queries keys"] | None = None,
> ) -> Float[Tensor, " ... queries d_v"]:
>     from cs336_basics.model import scaled_dot_product_attention
>
>     return scaled_dot_product_attention(Q=Q, K=K, V=V, mask=mask)
> ```
>
> **关键状态追踪（$1 \times 3$ 掩码注意力手推验证，对应题面第 24 页示例）**：
> - 设单查询 `n=1`、三键 `m=3`、$d_k = 4$（故 $\sqrt{d_k} = 2$），设未掩码内积 $Q K^\top = [[4.0, 4.0, 10.0]]$，缩放后打分为 `[[2.0, 2.0, 5.0]]`；
> - 传入布尔掩码 `mask = [[True, True, False]]`（仅允许看前两个键，屏蔽第 3 个高分键！）；
> - `masked_fill(~mask, -inf)` 后打分变为 `[[2.0, 2.0, -inf]]`；
> - 进入 `softmax(..., dim=-1)`：该行最大值为 `c = 2.0`（注意 `-inf` 不会影响最大值），减去 `2.0` 得 `[[0.0, 0.0, -inf]]`；取 `exp` 得 `[[1.0, 1.0, 0.0]]`；除以行和 `2.0` 得精确注意力权重 **`[[0.5, 0.5, 0.0]]`**（`True` 位置之和恰为 `1.0`，`False` 位置严格为 `0.0`）；
> - 若 $V = [[10.0, 0.0], [20.0, 4.0], [999.0, 999.0]]$，最终加权和输出为 $0.5 V_0 + 0.5 V_1 + 0.0 V_2 = [[15.0, 2.0]]$，被屏蔽的第 3 个极值向量 $V_2$ 实现零信息泄漏！

---

### 3.3 `Problem (multihead_self_attention)`：因果多头自注意力与 Q/K 选择性旋转（5 分）

#### 3.3.1 多子空间并行投影、因果下三角掩码与 Q/K 选择性旋转

单一注意力头在单次 `softmax` 归一化下只能聚焦于一种主导关系；**因果多头自注意力（Causal Multi-Head Self-Attention, MHA）**将总隐藏维度 $d_{\text{model}}$ 均分为 $h = \text{num\_heads}$ 个维度为 $d_k = d_v = d_{\text{model}} / h$ 的独立表示子空间，让不同头并行捕捉句法指代、局部搭配、长程语义等多元模式，最后拼接并通过输出矩阵 $W_O$ 融合回残差流：

$$
\text{MHA}(x) = W_O \operatorname{Concat}\!\left(\text{head}_1, \dots, \text{head}_h\right), \qquad \text{head}_r = \text{Attention}\!\left(\operatorname{RoPE}(W_Q^{(r)} x),\; \operatorname{RoPE}(W_K^{(r)} x),\; W_V^{(r)} x;\; M_{\text{causal}}\right)
$$

其中各参数矩阵与核心机制说明如下：

- $W_Q, W_K, W_V \in \mathbb{R}^{(h d_k) \times d_{\text{model}}} = \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$：将所有 $h$ 个头的投影矩阵沿输出行方向拼接而成的三大投影权重（即 `adapters.py` 注释强调的 `torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`），在硬件上只需**三次大矩阵乘法**（甚至在进阶优化中可拼成一次 `(3 * d_model, d_model)` 超大矩阵乘法）即可算出全头的 $Q, K, V$；
- $W_O \in \mathbb{R}^{d_{\text{model}} \times (h d_v)} = \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$：多头拼接后的输出混合投影矩阵；
- **为什么仅对 $Q$ 和 $K$ 施加 `RoPE`，而绝对不对 $V$ 施加 `RoPE`？** `RoPE` 的使命是利用正交旋转在点积 $q_i^\top R_{j-i} k_j$ 中注入相对距离感知以决定**注意力路由权重**；而值向量 $V$ 承载的是将被线性加权搬运回残差流的**纯粹语义内容**。若错误地把 $V$ 也旋转了，聚合到当前位置的语义特征就会被附加上与词义无关的周期性相位扭曲！
- $M_{\text{causal}} \in \{\text{True}, \text{False}\}^{S \times S}$：自回归下三角因果掩码，满足当且仅当键位置 $j \le$ 查询位置 $i$ 时 $M_{i,j} = \text{True}$（当前词只能看见历史前缀与自身，绝不能偷看 $j > i$ 的未来答案）。

![多头自注意力中QKV矩阵合并拆分、仅对QK施加RoPE与缩放点积全局流程图](assets/A1-02-Transformer架构/mha_qkv_fusion_and_sdpa_overview.png)

来源时间：[00:00:43–00:02:10](https://www.bilibili.com/video/BV1NV8t6AE4T?p=5&t=43) — 读图要点：左栏清晰标出输入 $X$ 经投影生成 $q^{(i)}, k^{(i)}, v^{(i)}$ 后，**只有紫色的 $q^{(i)}$ 与橙色的 $k^{(i)}$ 穿过 `RoPE` 箭头变为 $q'^{(i)}, k'^{(i)}$，蓝色的 $v^{(i)}$ 原样直通底部加权求和**；右栏展示了工程实现中的批处理精髓——将多头投影合并为大矩阵运算后，再用 `rearrange` 将最后一维 `(h * d_head)` 拆分为独立头维度，把多头转化为可并行广播的“类批次维度”。

在完成各头独立的因果注意力计算后，还需执行多头拼接与输出线性混合：

![因果下三角布尔掩码置负无穷机制与多头输出拼接投影图](assets/A1-02-Transformer架构/causal_mask_and_multihead_concat.png)

来源时间：[00:04:01–00:05:15](https://www.bilibili.com/video/BV1NV8t6AE4T?p=5&t=241) — 读图要点：图中部展示了 `4×4` 因果掩码矩阵 `Mask`——主对角线及左下角全为 `T`（`True`），严格上三角全为 `F`（`False`），对应在 `A_mask` 中将右上角填为 $-\infty$，经逐行 `Softmax` 后变为严格下三角概率矩阵 `A_score`；图底部展示了头 0 输出 $Z^{(0)}$ 与头 1 输出 $Z^{(1)}$ 沿特征维重新拼合为 `Z_concat`，再右乘 $W_o$ 得到最终块输出。

#### 3.3.2 接口契约、双钩子适配（无 RoPE vs 带 RoPE）与验收命令

请特别留意 `tests/adapters.py` 与 `tests/test_model.py` 的实际设计：官方对多头自注意力设置了**两个独立的测试钩子**！
1. `run_multihead_self_attention`（对应 `test_multihead_self_attention`）：**不使用 `RoPE`** 的纯因果多头自注意力；
2. `run_multihead_self_attention_with_rope`（对应 `test_multihead_self_attention_with_rope`）：**启用 `RoPE`**（注意 `RoPE` 的特征维必须是**单头维度 `d_k = d_model // num_heads`**，绝不是 `d_model`！），并接收可选的 `token_positions: Int[Tensor, " ... sequence_length"] | None = None`。

因此，在设计 `CausalMultiHeadSelfAttention` 模块时，最优雅的做法是在 `__init__` 中接收一个可选的 `rope: RotaryPositionalEmbedding | None = None`（或 `use_rope` 开关）：当 `rope is None` 时跳过旋转步骤，一套类代码即可同时完美服务两个测试钩子与第四章的 `TransformerBlock`！

| 契约项 | 规范要求 |
| :--- | :--- |
| **推荐类名与签名** | `class CausalMultiHeadSelfAttention(torch.nn.Module):`<br>`def __init__(self, d_model: int, num_heads: int, rope: RotaryPositionalEmbedding \| None = None, device: torch.device \| None = None, dtype: torch.dtype \| None = None)`<br>`def forward(self, x: torch.Tensor, token_positions: torch.Tensor \| None = None) -> torch.Tensor` |
| **子模块命名契约** | **强烈建议命名为 `self.q_proj`、`self.k_proj`、`self.v_proj`、`self.output_proj`**（均为 `Linear(d_model, d_model)`），与官方 `state_dict` 中的 `attn.q_proj.weight` / `attn.k_proj.weight` / `attn.v_proj.weight` / `attn.output_proj.weight` 100% 零转换对齐！（进阶单矩阵合并写法亦在下方参考框中同时给出） |
| **`adapters.py` 双钩子** | 1. `run_multihead_self_attention(d_model, num_heads, q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight, in_features)`<br>2. `run_multihead_self_attention_with_rope(d_model, num_heads, max_seq_len, theta, q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight, in_features, token_positions=None)` |
| **集群验收命令** | `cd /data/home/xli/cs336/assignment1-basics && uv run pytest -k "test_multihead_self_attention"`（一条命令同时跑完无 RoPE 与带 RoPE 两项测试） |

> [!warning] `Problem (multihead_self_attention)` 高频踩坑自检清单
> 1. **【头维度位置放错】拆分多头时没把 `num_heads` 挪到 `seq_len` 前面**：
>    视频主讲人在 P5 `00:19:45` 专门复盘了自己第一次写挂的经历：如果你只写 `rearrange(q, "... seq (h d_k) -> ... seq h d_k")`，那么倒数第 2 维变成了 `h` 而非 `seq`！紧接着送入 `RoPE`（预期形状 `(..., seq_len, d_k)`）和 `SDPA`（预期形状 `(..., queries, d_k)`）时，模型竟会在**不同的注意力头之间做点积与位置旋转**！必须写成 **`"... seq (h d_k) -> ... h seq d_k"`**，让头维度 `h` 排在 `seq` 之前充当并行批次维！
> 2. **把 `RoPE` 的维度传成了 `d_model` 而非 `d_head = d_model // num_heads`**：
>    每个注意力头都在各自的 $d_k = d_{\text{model}} / h$ 维子空间内共享同一套频率组 $\theta_{i, 1 \dots d_k/2}$。若初始化 `RotaryPositionalEmbedding` 时误传了 `d_k=d_model`，频率分布与张量末维大小都会报错。
> 3. **误对 `V` 向量也调用了 `self.rope(V, ...)`**：
>    切记：**只旋转 `Q` 和 `K`，`V` 严禁旋转**！
> 4. **因果掩码用了 `torch.triu` 却忘了偏移对角线或取反**：
>    - 若用下三角函数：`torch.tril(torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool))` 直接生成主对角线及左下角为 `True`、右上角为 `False` 的正确因果掩码；
>    - 若用上三角函数 `torch.triu(..., diagonal=1)`：它生成的是严格上三角（需要被屏蔽的部分）为 `True`，必须**取反 `~torch.triu(..., diagonal=1)`** 才能得到 `True=保留` 的掩码！注意 `diagonal=1` 绝不能漏，否则连主对角线自身 $j=i$ 都被填成 $-\infty$，导致第 0 行全为 $-\infty$，`softmax` 第一行当场全变 **`NaN`**！
> 5. **未处理 `token_positions is None` 或未指定 `device=x.device`**：
>    当上层 `TransformerBlock` 调用 `attn(x)` 不传 `token_positions` 时，应自动生成 `torch.arange(seq_len, device=x.device)`（千万别漏写 `device=x.device`，否则在 RTX 3090 上跑训练时 `arange` 默认建在 CPU 上，立刻报跨设备索引错误！）。

> [!tip]- 卡壳点我：分步实现思路与关键算子提示（不含完整答案）
> 1. **第一步（投影与拆头）**：检验 `d_model % num_heads == 0`，令 `self.d_k = d_model // num_heads`。对输入 `x` 形状 `(..., seq_len, d_model)` 分别调用 `self.q_proj(x)`、`self.k_proj(x)`、`self.v_proj(x)`，再用 `rearrange(..., "... seq (h d_k) -> ... h seq d_k", h=self.num_heads)` 变换为 `(..., num_heads, seq_len, d_k)`。
> 2. **第二步（按需施加 `RoPE`）**：若 `self.rope is not None`：当 `token_positions is None` 时构造 `token_positions = torch.arange(seq_len, device=x.device)`；为确保带批次维的 `token_positions`（形状 `(..., seq_len)`）能跨 `num_heads` 维广播，对其插入单例头维度 `pos = token_positions.unsqueeze(-2)`（变为 `(..., 1, seq_len)`），然后更新 `Q = self.rope(Q, pos)`、`K = self.rope(K, pos)`（保持 `V` 不变！）。
> 3. **第三步（构造动态长度因果掩码并执行 SDPA）**：根据当前实际输入长度 `seq_len = x.shape[-2]`，构造 `causal_mask = torch.tril(torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool))`，调用 3.2 节的 `attn_out = scaled_dot_product_attention(Q, K, V, mask=causal_mask)`。
> 4. **第四步（合并多头与输出投影）**：用 `rearrange(attn_out, "... h seq d_v -> ... seq (h d_v)")` 还原为 `(..., seq_len, d_model)`，最后返回 `self.output_proj(...)`。

> [!example]- 对照点我：完整参考实现代码（标准对齐版 + 单矩阵融合进阶版）、`adapters.py` 接线与状态追踪
> 下面首先给出**属性名与官方 `state_dict` 100% 原生对齐**的标准版实现（推荐用于主线提交，使 `TransformerBlock` 与 `TransformerLM` 的 `load_state_dict` 无需任何键名改写），随后补充题面脚注 5 提到的**单次大矩阵乘 $W_{QKV}$ 融合进阶技巧**：
>
> ```python
> # 文件位置建议：cs336_basics/model.py
> from einops import rearrange
>
>
> class CausalMultiHeadSelfAttention(nn.Module):
>     """因果多头自注意力（支持可选 RoPE 与任意前导批次维度）。"""
>
>     def __init__(
>         self,
>         d_model: int,
>         num_heads: int,
>         rope: RotaryPositionalEmbedding | None = None,
>         device: torch.device | None = None,
>         dtype: torch.dtype | None = None,
>     ) -> None:
>         super().__init__()
>         if d_model % num_heads != 0:
>             raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
>         self.d_model = d_model
>         self.num_heads = num_heads
>         self.d_k = d_model // num_heads
>         self.rope = rope
>
>         # 属性命名与官方快照 attn.{q,k,v,output}_proj.weight 完全一致
>         self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
>         self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
>         self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
>         self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)
>
>     def forward(
>         self,
>         x: Float[Tensor, " ... seq_len d_model"],
>         token_positions: Int[Tensor, " ... seq_len"] | None = None,
>     ) -> Float[Tensor, " ... seq_len d_model"]:
>         seq_len = x.shape[-2]
>
>         # 1. 三次大矩阵乘完成全头投影，并将 head 维移至 seq_len 之前作为批次广播维
>         Q = rearrange(self.q_proj(x), "... seq (h d_k) -> ... h seq d_k", h=self.num_heads)
>         K = rearrange(self.k_proj(x), "... seq (h d_k) -> ... h seq d_k", h=self.num_heads)
>         V = rearrange(self.v_proj(x), "... seq (h d_v) -> ... h seq d_v", h=self.num_heads)
>
>         # 2. 仅对 Q 和 K 施加 RoPE，V 保持原样！
>         if self.rope is not None:
>             if token_positions is None:
>                 pos = torch.arange(seq_len, device=x.device)
>             else:
>                 # 在倒数第 2 维插入 head 广播单例轴：(..., seq) -> (..., 1, seq)
>                 pos = token_positions.unsqueeze(-2)
>             Q = self.rope(Q, pos)
>             K = self.rope(K, pos)
>
>         # 3. 构造下三角因果掩码（True=允许关注 j<=i，False=屏蔽未来 j>i）
>         causal_mask = torch.tril(
>             torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool)
>         )
>
>         # 4. 缩放点积注意力 + 多头拼接 + 输出投影
>         attn_out = scaled_dot_product_attention(Q, K, V, mask=causal_mask)
>         concat_out = rearrange(attn_out, "... h seq d_v -> ... seq (h d_v)")
>         return self.output_proj(concat_out)
> ```
>
> **【进阶延伸：题面 Footnote 5 单矩阵融合投影写法】**：
> 如果你想在训练大模型时把 `Q, K, V` 的三次 CuBLAS 内核启动合并为**单次大矩阵乘**（提升小 Batch 下 GPU Kernel Launch 效率），只需利用 `F.linear` 等价的 `einsum(x, w_qkv, "... d_in, three_d d_in -> ... three_d")`：将 `w_qkv = torch.cat([self.q_proj.weight, self.k_proj.weight, self.v_proj.weight], dim=0)`（形状 `(3 * d_model, d_model)`）与 `x` 相乘得到 `(..., seq_len, 3 * d_model)`，再用 `q, k, v = qkv.chunk(3, dim=-1)` 零拷贝切分回三份即可！
>
> 对应的 `tests/adapters.py` 双钩子接线代码：
>
> ```python
> def run_multihead_self_attention(
>     d_model: int,
>     num_heads: int,
>     q_proj_weight: Float[Tensor, " d_model d_model"],
>     k_proj_weight: Float[Tensor, " d_model d_model"],
>     v_proj_weight: Float[Tensor, " d_model d_model"],
>     o_proj_weight: Float[Tensor, " d_model d_model"],
>     in_features: Float[Tensor, " ... sequence_length d_model"],
> ) -> Float[Tensor, " ... sequence_length d_model"]:
>     from cs336_basics.model import CausalMultiHeadSelfAttention
>
>     mha = CausalMultiHeadSelfAttention(
>         d_model=d_model,
>         num_heads=num_heads,
>         rope=None,
>         device=in_features.device,
>         dtype=in_features.dtype,
>     )
>     mha.load_state_dict(
>         {
>             "q_proj.weight": q_proj_weight,
>             "k_proj.weight": k_proj_weight,
>             "v_proj.weight": v_proj_weight,
>             "output_proj.weight": o_proj_weight,
>         }
>     )
>     return mha(in_features)
>
>
> def run_multihead_self_attention_with_rope(
>     d_model: int,
>     num_heads: int,
>     max_seq_len: int,
>     theta: float,
>     q_proj_weight: Float[Tensor, " d_model d_model"],
>     k_proj_weight: Float[Tensor, " d_model d_model"],
>     v_proj_weight: Float[Tensor, " d_model d_model"],
>     o_proj_weight: Float[Tensor, " d_model d_model"],
>     in_features: Float[Tensor, " ... sequence_length d_model"],
>     token_positions: Int[Tensor, " ... sequence_length"] | None = None,
> ) -> Float[Tensor, " ... sequence_length d_model"]:
>     from cs336_basics.model import CausalMultiHeadSelfAttention, RotaryPositionalEmbedding
>
>     rope = RotaryPositionalEmbedding(
>         theta=theta,
>         d_k=d_model // num_heads,
>         max_seq_len=max_seq_len,
>         device=in_features.device,
>     )
>     mha = CausalMultiHeadSelfAttention(
>         d_model=d_model,
>         num_heads=num_heads,
>         rope=rope,
>         device=in_features.device,
>         dtype=in_features.dtype,
>     )
>     mha.load_state_dict(
>         {
>             "q_proj.weight": q_proj_weight,
>             "k_proj.weight": k_proj_weight,
>             "v_proj.weight": v_proj_weight,
>             "output_proj.weight": o_proj_weight,
>         }
>     )
>     return mha(in_features, token_positions=token_positions)
> ```
>
> **关键状态追踪（官方快照维度流转全链路核对）**：
> - 输入 `in_features`：`(batch=4, seq=12, d_model=64)`，`num_heads=4` $\implies$ `d_k = 16`，`pos_ids`：`(1, 12)`；
> - `q_proj(x)` 输出 `(4, 12, 64)` $\xrightarrow{\text{rearrange}}$ `Q` 为 `(4, 4, 12, 16)`；同理 `K, V` 为 `(4, 4, 12, 16)`；
> - `pos = token_positions.unsqueeze(-2)` 变为 `(1, 1, 12)`，索引 `cos_cached` `(16, 8)` 得 `(1, 1, 12, 8)`，与 `Q_even` `(4, 4, 12, 8)` 逐维广播相乘旋转后展平回 `(4, 4, 12, 16)`；
> - `causal_mask` 形状 `(12, 12)` 自动广播至 `(4, 4, 12, 12)`，与 `Q K^T / 4.0` 融合后求 `softmax` 并右乘 `V`，输出 `attn_out` `(4, 4, 12, 16)`；
> - `rearrange` 拼回 `(4, 12, 64)`，经 `output_proj` 映射返回 `(4, 12, 64)`，因果前缀不变性（修改第 11 个位置输入绝不影响前 11 个位置输出）严格成立。

---

### 3.4 自测：注意力旋转顺序与极端掩码边界排错

请合上上方代码框，独立思考并推演以下两个实战陷阱题：

1. **条件变化一（先做 RoPE 再拆多头 vs 先拆多头再做 RoPE）**：某同学为了图省事，在 `CausalMultiHeadSelfAttention` 中用一个 `d_k = d_model`（例如 `d_model = 64, num_heads = 4`）的 `RotaryPositionalEmbedding` 实例，在 `q = self.q_proj(x)` 得到 `(B, S, 64)` 后**直接先对 64 维整向量做了一次 `RoPE`**，然后再 `rearrange` 拆分成 4 个 16 维的头送入 `SDPA`。请问这段代码能否不报错跑完前向传播？它算出的注意力分数是否仍满足相对位置不变性 $(R_m q_m)^\top (R_n k_n) = q_m^\top R_{n-m} k_n$？为什么它会挂掉官方 `test_multihead_self_attention_with_rope` 单测，并在深层语义上造成什么物理差异？
2. **条件变化二（全 `False` 掩码行的 `NaN` 传播诊断）**：在你的安全 `softmax` 实现中，如果将来在带 Padding 的滑动窗口注意力里，某一行查询对应的布尔掩码整行全为 `False`（例如 `mask[i] = [False, False, False]`），请逐步手推 `x_max`、`x - x_max`、`exp_x` 的具体 IEEE 754 浮点数值，解释为何安全 `softmax` 依然会爆出 `NaN`！

### 3.5 参考解答

1. **问题 1 解答（维度同构但频率频谱错位！）**：
   - **能否不报错跑完 & 是否满足相对位置不变性**：**能不报错跑完，且数学上依然满足相对位置不变性**！因为 $64 \times 64$ 的分块对角旋转矩阵按每 16 维切成 4 个对角子块后，每个 $16 \times 16$ 子块本身依然是由 8 个 $2 \times 2$ 正交旋转块组成的正交矩阵，故每个头内部依然满足 $(R_m^{(r)} q_m^{(r)})^\top (R_n^{(r)} k_n^{(r)}) = (q_m^{(r)})^\top R_{n-m}^{(r)} k_n^{(r)}$。
   - **为何必挂单测且物理频谱失真**：
     - 在**正确的「先拆头再各自施加 $d_k = 16$ 的 RoPE」**中，**每一个注意力头**都完整拥有从最高频 $\Theta^{-0/16} = 1$ 到最低频 $\Theta^{-14/16} = 10000^{-7/8}$ 的全频段尺度（即每个头都能同时感知局部相邻词与远距离宏观位置）；
     - 而在**错误的「整向量 $d = 64$ 做 RoPE 再拆头」**中，第 0 个头分走了维度 `0..15`（全部是极高频 $\Theta^{-0/64} \sim \Theta^{-14/64}$，沦为只会看紧邻词的“近视头”），第 3 个头分走了维度 `48..63`（全部是极低频 $\Theta^{-48/64} \sim \Theta^{-62/64}$，丧失局部位置分辨率）！两组角度表数值完全不同，因此必然挂掉 `test_multihead_self_attention_with_rope`。

2. **问题 2 解答（`(-inf) - (-inf) = NaN` 机制）**：
   - 当整行 `mask` 全为 `False` 时，`masked_fill` 将该行打分填为 `[-inf, -inf, -inf]`；
   - 第一步求行最大值：`x_max = max(-inf, -inf, -inf) = -inf`；
   - 第二步平移减法：`x - x_max` 执行的是 **`(-inf) - (-inf)`**！在 IEEE 754 浮点算术标准中，$\infty - \infty$ 是未定义不定式，**在减法这一步就已经直接变成了 `[NaN, NaN, NaN]`**（甚至还没走到 `exp` 和除法）！
   - **排错启示**：在标准自回归因果掩码 `torch.tril(torch.ones(S, S))` 中，第 $i$ 行至少包含第 $0 \dots i$ 共 $i+1 \ge 1$ 个 `True`（对角线自身恒为 `True`），因此绝不会出现全 `False` 行——除非你误把因果掩码写成了不含主对角线的严格下三角 `torch.tril(..., diagonal=-1)`，那样第 0 个 Token 连自己都不许看（第 0 行全 `False`），前向传播第 0 个位置就会立刻炸出全行 `NaN`！

### 3.6 本章小结

本章铸就了现代 Transformer 的序列交互引擎：`RoPE` 利用偶奇相邻维 `(0::2, 1::2)` 二维旋转将相对距离优雅嵌入内积，工程上严守 `persistent=False` 非持久化缓存与前导批次/头维度广播对齐；数值稳定 `softmax` 与 `scaled_dot_product_attention` 借助减最大值技巧消除了指数溢出，并严守 `True=保留 / False=填 -inf` 的掩码极性；`CausalMultiHeadSelfAttention` 将头维度前置为并行批次维，仅对 $Q, K$ 施加单头维度的 `RoPE` 并配合主对角线含 `True` 的下三角因果掩码阻止未来信息泄漏。至此，所有微观积木均已齐备，下一章我们将完成整机总装与 GPT-2 级模型算力显存理论精算。

---

## 第四章 整机总装与算力显存精算：`TransformerBlock`、`TransformerLM` 与资源核算

水到渠成之时已至！在前三章手写并通过单测的 `Linear`、`Embedding`、`RMSNorm`、`SwiGLU`、`RotaryPositionalEmbedding` 与 `CausalMultiHeadSelfAttention` 六大组件基础上，本章只需像搭精密乐高一样完成两级组装，并通过精心的**子模块属性命名设计**，让官方预训练快照权重 `state_dict` 实现一行 `load_state_dict` 零转换秒级加载；最后我们将完整攻克 Section 3 压轴的 5 分书面大题 `Problem (transformer_accounting)`。

### 4.1 `Problem (transformer_block)` & `Problem (transformer_lm)`：Pre-Norm 解码器块、整机组装与官方 `state_dict` 零摩擦对齐（3 + 3 = 6 分）

#### 4.1.1 Pre-Norm 双子层残差递推与完整语言模型前向链路

回顾官方 PDF Figure 2 与方程 (15)，单个预归一化 **`TransformerBlock`** 包含两个串行子层（因果多头自注意力子层 + `SwiGLU` 前馈子层），每个子层遵循**「分支先做 `RMSNorm` → 执行核心变换 → 加回未归一化的直通残差主干」**的三拍节律：

$$
h^{(l)} = x^{(l)} + \operatorname{CausalMHA}^{(l)}\!\left(\operatorname{RMSNorm}_1^{(l)}\!\left(x^{(l)}\right)\right), \qquad x^{(l+1)} = h^{(l)} + \operatorname{SwiGLU}^{(l)}\!\left(\operatorname{RMSNorm}_2^{(l)}\!\left(h^{(l)}\right)\right)
$$

将 `num_layers`（记为 $L$）个结构相同、参数独立的 `TransformerBlock` 纵向堆叠，首尾分别接上词元嵌入层 `Token Embedding` 以及**最终层归一化 `Final RMSNorm` + 语言模型输出线性头 `LM Head`**，即构成完整的自回归 **`TransformerLM`**：

$$
x^{(0)} = \operatorname{Embedding}(\text{in\_indices}), \qquad x^{(L)} = \left(\operatorname{Block}^{(L-1)} \circ \dots \circ \operatorname{Block}^{(0)}\right)\!\left(x^{(0)}\right), \qquad \text{logits} = \operatorname{LMHead}\!\left(\operatorname{RMSNorm}_{\text{final}}\!\left(x^{(L)}\right)\right)
$$

其中输入与输出张量的全局契约如下：

- $\text{in\_indices} \in \{0, 1, \dots, V-1\}^{B \times S}$：输入整数词元序列，`B = batch_size`，实际序列长度 $S = \text{sequence\_length} \le \text{context\_length}$（注意官方 `test_transformer_lm_truncated_input` 会故意传入长度为 `context_length // 2` 的截断短序列，检验你的因果掩码与 `RoPE` 切片是否按**动态输入长度 $S$** 而非写死的 `context_length` 工作！）；
- $x^{(0)}, x^{(1)}, \dots, x^{(L)} \in \mathbb{R}^{B \times S \times d_{\text{model}}}$：贯穿全网络的恒定形状残差流张量；
- $\text{logits} \in \mathbb{R}^{B \times S \times V}$：每个位置预测**下一个词元**在词表 $V$ 上的**未归一化原始分数（Raw Logits）**。

![完整TransformerLM组装后的输入Token与输出Logits形状端到端冒烟验证](assets/A1-02-Transformer架构/transformer_lm_end_to_end_logits_check.png)

来源时间：[00:08:00–00:09:15](https://www.bilibili.com/video/BV1NV8t6AE4T?p=7&t=480) — 读图要点：左下方运行结果显示输入整数 `tokens` 形状为 `torch.Size([2, 16])`，经 4 层解码器块、最终 `RMSNorm` 与词表大小 `10000` 的 `lm_head` 投影后，输出 `logits` 形状精确变为 `torch.Size([2, 16, 10000])`；对照右侧结构图顶部的“输出 Logits 值（Output Logits）”标注，务必牢记模型 `forward` 到 `Linear` 线性头即告结束，**严禁在末尾多套一层 `Softmax`**！

#### 4.1.2 黄金工程技巧：官方 `state_dict` 键名 1:1 映射表与全局 `RoPE` 缓存共享

翻开 `tests/adapters.py` 第 255–385 行的文档字符串，官方已经把参考实现 `state_dict` 的**全部精确键名（Key Hierarchy）**明牌列了出来！很多同学自己起名叫 `self.embed`、`self.blocks`、`self.pre_norm1`、`self.mha`，结果写 `adapters.py` 时被迫写几十行繁琐易错的字典键名字符串替换。

只要我们在定义类属性时**直接采用与官方参考实现完全一致的属性命名**（见下表），`block.load_state_dict(weights)` 和 `model.load_state_dict(weights)` 就能**一行代码原生匹配所有权重，零手工重命名**！

| 层级归属 | 官方 `weights` 字典精确键名 | 推荐模块属性路径（1:1 零转换对齐） | 参数张量形状 |
| :--- | :--- | :--- | :--- |
| `TransformerLM` | `token_embeddings.weight` | `self.token_embeddings = Embedding(vocab_size, d_model)` | `(vocab_size, d_model)` |
| `TransformerLM` | `layers.{i}.*` | `self.layers = nn.ModuleList([TransformerBlock(...) for _ in range(num_layers)])` | 共 `num_layers` 层（$i = 0 \dots L-1$） |
| `TransformerBlock` | `ln1.weight` | `self.ln1 = RMSNorm(d_model)` | `(d_model,)` |
| `TransformerBlock` | `attn.{q,k,v,output}_proj.weight` | `self.attn = CausalMultiHeadSelfAttention(...)` | 4 个 `(d_model, d_model)` |
| `TransformerBlock` | `ln2.weight` | `self.ln2 = RMSNorm(d_model)` | `(d_model,)` |
| `TransformerBlock` | `ffn.{w1,w2,w3}.weight` | `self.ffn = SwiGLU(d_model, d_ff)` | `(d_ff, d_model)`, `(d_model, d_ff)`, `(d_ff, d_model)` |
| `TransformerLM` | `ln_final.weight` | `self.ln_final = RMSNorm(d_model)` | `(d_model,)` |
| `TransformerLM` | `lm_head.weight` | `self.lm_head = Linear(d_model, vocab_size)` | `(vocab_size, d_model)`（**与输入嵌入不绑权重！**） |

此外，正如官方 PDF 第 23 页所建议：所有 $L$ 层 `TransformerBlock` 的单头维度 $d_k = d_{\text{model}} / h$ 与最大上下文长度 `context_length` 完全相同，因此可以在 `TransformerLM.__init__` 中**仅实例化一个共享的 `RotaryPositionalEmbedding` 对象**并传给每一层 `TransformerBlock`，避免把相同的 `cos/sin` 预计算表在显存里重复拷贝 48 份！同时，用 `nn.ModuleList` 替代 `nn.Sequential` 管理 `self.layers`，方便在 `forward` 循环中向每一层灵活透传额外参数（如自定义 `token_positions` 或后续推理阶段的 KV Cache）。

#### 4.1.3 接口契约、`adapters.py` 接线与验收命令

| 契约项 | 规范要求 |
| :--- | :--- |
| **推荐类名与签名** | 1. `class TransformerBlock(nn.Module): __init__(self, d_model: int, num_heads: int, d_ff: int, rope: RotaryPositionalEmbedding \| None = None, device=None, dtype=None)`<br>2. `class TransformerLM(nn.Module): __init__(self, vocab_size: int, context_length: int, d_model: int, num_layers: int, num_heads: int, d_ff: int, rope_theta: float, device=None, dtype=None)` |
| **`adapters.py` 双钩子** | 1. `run_transformer_block(d_model, num_heads, d_ff, max_seq_len, theta, weights, in_features)`<br>2. `run_transformer_lm(vocab_size, context_length, d_model, num_layers, num_heads, d_ff, rope_theta, weights, in_indices)` |
| **集群验收命令** | `cd /data/home/xli/cs336/assignment1-basics && uv run pytest -k "test_transformer_block or test_transformer_lm"`（同时覆盖完整长度与 `test_transformer_lm_truncated_input` 截断序列测试） |

> [!warning] `TransformerBlock` 与 `TransformerLM` 高频踩坑自检清单
> 1. **【经典致命错误】在 `TransformerLM.forward` 末尾多画蛇添足套了一层 `softmax`！**：
>    看到官方 PDF Figure 1 顶部画了 `Linear -> Softmax -> Output Probabilities`，不少同学就在 `TransformerLM.forward` 的 `return` 里调用了 `softmax(logits, dim=-1)`！请务必看清 `adapters.run_transformer_lm` 的返回值契约：**`Returns: Tensor with the predicted unnormalized next-word distribution for each token`**（未归一化的原始 `logits`）！一方面 `test_transformer_lm` 快照存的是原始 `logits`（套了 `softmax` 必挂）；另一方面下一篇 `A1-03` 手写交叉熵损失时必须直接在 `logits` 上做 `log_sum_exp` 抵消指数，若先算 `softmax` 再取 `log`，低概率词直接下溢成 `log(0) = -inf`！
> 2. **残差连接加错了对象（把 `ln1(x)` 加到了残差上而非原始输入 `x`）**：
>    若不小心写成 `norm_x = self.ln1(x); x = norm_x + self.attn(norm_x)`，就等于把归一化塞进了残差主干，不仅彻底破坏了 Pre-Norm 的恒等梯度流，还会立刻挂掉 `test_transformer_block`！务必写成 **`x = x + self.attn(self.ln1(x))`** 与 **`x = x + self.ffn(self.ln2(x))`**！
> 3. **用普通 Python 列表 `self.layers = [...]` 存储多个 `TransformerBlock`**：
>    普通 Python `list` 不会被 `nn.Module` 识别注册！后果有二：`model.parameters()` 找不到任何中间层的权重（后续 AdamW 根本训练不到中间层），且 `model.load_state_dict(weights)` 会报 `Unexpected key(s): "layers.0..."` 且 `model.to("cuda")` 也不会把块搬上 GPU！必须用 **`nn.ModuleList([...])`**（或 `nn.Sequential(*[...])`）包装！
> 4. **误以为输入 `token_embeddings` 与输出 `lm_head` 共享权重（Weight Tying）**：
>    虽然早期 GPT-2 原论文绑定了输入输出嵌入矩阵，但在 CS336 架构与官方测试快照中，`token_embeddings.weight` 与 `lm_head.weight` 是**两块完全独立的参数矩阵**（形状均为 `(vocab_size, d_model)`），千万不要写 `self.lm_head.weight = self.token_embeddings.weight`！

> [!tip]- 卡壳点我：分步实现思路与关键算子提示（不含完整答案）
> 1. **第一步（组装 `TransformerBlock`）**：按上表命名注册 `self.ln1 = RMSNorm(d_model, ...)`、`self.attn = CausalMultiHeadSelfAttention(d_model, num_heads, rope=rope, ...)`、`self.ln2 = RMSNorm(d_model, ...)`、`self.ffn = SwiGLU(d_model, d_ff, ...)`。在 `forward(self, x, token_positions=None)` 中依次执行两步残差更新：`x = x + self.attn(self.ln1(x), token_positions=token_positions)` 和 `x = x + self.ffn(self.ln2(x))`，返回 `x`。
> 2. **第二步（组装 `TransformerLM`）**：实例化 `self.token_embeddings = Embedding(vocab_size, d_model, ...)`；构造一个共享的 `shared_rope = RotaryPositionalEmbedding(theta=rope_theta, d_k=d_model // num_heads, max_seq_len=context_length, device=device)`；用 `self.layers = nn.ModuleList([TransformerBlock(d_model, num_heads, d_ff, rope=shared_rope, ...) for _ in range(num_layers)])` 堆叠 $L$ 层；最后定义 `self.ln_final = RMSNorm(d_model, ...)` 和 `self.lm_head = Linear(d_model, vocab_size, ...)`。
> 3. **第三步（整机前向传播）**：`x = self.token_embeddings(in_indices)` $\to$ `for layer in self.layers: x = layer(x)` $\to$ `x = self.ln_final(x)` $\to$ `return self.lm_head(x)`（直接返回 raw logits！）。

> [!example]- 对照点我：完整参考实现代码、`adapters.py` 一行加载接线与全模型测试验证
> 下面给出与官方 `state_dict` 零转换对齐、可通过 `test_transformer_block`、`test_transformer_lm` 及 `test_transformer_lm_truncated_input` 全部快照校验的完整代码：
>
> ```python
> # 文件位置建议：cs336_basics/model.py
> class TransformerBlock(nn.Module):
>     """现代 LLaMA/Qwen 风格 Pre-Norm 解码器块：RMSNorm + CausalMHA(w/ RoPE) + RMSNorm + SwiGLU。"""
>
>     def __init__(
>         self,
>         d_model: int,
>         num_heads: int,
>         d_ff: int,
>         rope: RotaryPositionalEmbedding | None = None,
>         device: torch.device | None = None,
>         dtype: torch.dtype | None = None,
>     ) -> None:
>         super().__init__()
>         self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
>         self.attn = CausalMultiHeadSelfAttention(
>             d_model=d_model,
>             num_heads=num_heads,
>             rope=rope,
>             device=device,
>             dtype=dtype,
>         )
>         self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)
>         self.ffn = SwiGLU(d_model=d_model, d_ff=d_ff, device=device, dtype=dtype)
>
>     def forward(
>         self,
>         x: Float[Tensor, " ... seq_len d_model"],
>         token_positions: Int[Tensor, " ... seq_len"] | None = None,
>     ) -> Float[Tensor, " ... seq_len d_model"]:
>         # 子层 1：注意力分支归一化 -> 因果多头注意力 -> 加回干净残差主干
>         x = x + self.attn(self.ln1(x), token_positions=token_positions)
>         # 子层 2：前馈分支归一化 -> SwiGLU 门控网络 -> 加回干净残差主干
>         x = x + self.ffn(self.ln2(x))
>         return x
>
>
> class TransformerLM(nn.Module):
>     """完整的从零手写现代自回归 Transformer 语言模型（输出未归一化 Raw Logits）。"""
>
>     def __init__(
>         self,
>         vocab_size: int,
>         context_length: int,
>         d_model: int,
>         num_layers: int,
>         num_heads: int,
>         d_ff: int,
>         rope_theta: float = 10000.0,
>         device: torch.device | None = None,
>         dtype: torch.dtype | None = None,
>     ) -> None:
>         super().__init__()
>         self.vocab_size = vocab_size
>         self.context_length = context_length
>         self.d_model = d_model
>         self.num_layers = num_layers
>
>         self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
>
>         # 全模型所有层共享同一份非持久化 cos/sin 预计算缓存，节省显存且不污染 state_dict
>         shared_rope = RotaryPositionalEmbedding(
>             theta=rope_theta,
>             d_k=d_model // num_heads,
>             max_seq_len=context_length,
>             device=device,
>         )
>         self.layers = nn.ModuleList(
>             [
>                 TransformerBlock(
>                     d_model=d_model,
>                     num_heads=num_heads,
>                     d_ff=d_ff,
>                     rope=shared_rope,
>                     device=device,
>                     dtype=dtype,
>                 )
>                 for _ in range(num_layers)
>             ]
>         )
>         self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)
>         self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)
>
>     def forward(
>         self,
>         in_indices: Int[Tensor, " batch_size seq_len"],
>         token_positions: Int[Tensor, " batch_size seq_len"] | None = None,
>     ) -> Float[Tensor, " batch_size seq_len vocab_size"]:
>         x = self.token_embeddings(in_indices)  # (B, S, d_model)
>         for layer in self.layers:
>             x = layer(x, token_positions=token_positions)
>         x = self.ln_final(x)                   # (B, S, d_model)
>         return self.lm_head(x)                 # (B, S, vocab_size) 未归一化 logits
> ```
>
> 看看当我们把属性名对齐后，`tests/adapters.py` 中的胶水代码简洁到了何等令人愉悦的程度：
>
> ```python
> def run_transformer_block(
>     d_model: int,
>     num_heads: int,
>     d_ff: int,
>     max_seq_len: int,
>     theta: float,
>     weights: dict[str, Tensor],
>     in_features: Float[Tensor, " batch sequence_length d_model"],
> ) -> Float[Tensor, " batch sequence_length d_model"]:
>     from cs336_basics.model import RotaryPositionalEmbedding, TransformerBlock
>
>     rope = RotaryPositionalEmbedding(
>         theta=theta,
>         d_k=d_model // num_heads,
>         max_seq_len=max_seq_len,
>         device=in_features.device,
>     )
>     block = TransformerBlock(
>         d_model=d_model,
>         num_heads=num_heads,
>         d_ff=d_ff,
>         rope=rope,
>         device=in_features.device,
>         dtype=in_features.dtype,
>     )
>     block.load_state_dict(weights)
>     return block(in_features)
>
>
> def run_transformer_lm(
>     vocab_size: int,
>     context_length: int,
>     d_model: int,
>     num_layers: int,
>     num_heads: int,
>     d_ff: int,
>     rope_theta: float,
>     weights: dict[str, Tensor],
>     in_indices: Int[Tensor, " batch_size sequence_length"],
> ) -> Float[Tensor, " batch_size sequence_length vocab_size"]:
>     from cs336_basics.model import TransformerLM
>
>     # 从权重张量推断目标 dtype（默认 float32）
>     dtype = weights["token_embeddings.weight"].dtype
>     model = TransformerLM(
>         vocab_size=vocab_size,
>         context_length=context_length,
>         d_model=d_model,
>         num_layers=num_layers,
>         num_heads=num_heads,
>         d_ff=d_ff,
>         rope_theta=rope_theta,
>         device=in_indices.device,
>         dtype=dtype,
>     )
>     model.load_state_dict(weights)
>     return model(in_indices)
> ```
>
> **关键状态追踪（官方 `ts_tests` 快照整机参数与截断输入验证）**：
> - 官方测试快照配置为 `vocab_size=10000, context_length=16, d_model=64, num_layers=3, num_heads=4, d_ff=128, theta=10000.0`；
> - `model.state_dict().keys()` 共包含 `1 (token_embeddings) + 3 × 9 (layers.0..2) + 1 (ln_final) + 1 (lm_head) = 30` 个权重张量（因 `cos_cached`/`sin_cached` 设为 `persistent=False`，无多余键），与 `ts_state_dict` 30 个键严丝合缝匹配；
> - 在 `test_transformer_lm` 中，输入 `in_indices` `(4, 12)`（小于 `context_length=16`）输出 `(4, 12, 10000)`，最大绝对误差 `< 1e-5`；在 `test_transformer_lm_truncated_input` 中，输入截半为 `in_indices[:, :6]` `(4, 6)`，输出精确等于完整序列输出的前 6 个时间步 `full_output[:, :6, :]`，证明整机严格满足因果自回归无未来泄漏特性！

---

### 4.2 `Problem (transformer_accounting)`：GPT-2 系列参数量、FP32 显存与前向 FLOPs 理论核算（书面题 · 5 分）

#### 4.2.1 书面题审题框架与矩阵乘 $2mnp$ 黄金核算准则

在提交到 Gradescope 的 `writeup.pdf` 中，Section 3 压轴的 **`Problem (transformer_accounting)`（5 分，含 (a)–(e) 五小问）**要求我们对采用**本作业现代架构（Pre-Norm `RMSNorm` + 无偏置 `Linear` + `RoPE` + 三矩阵 `SwiGLU` + 不绑权重的 `Embedding` 与 `LM Head`）**的 GPT-2 系列规模模型进行严谨的参数量、显存与前向矩阵乘浮点运算量（FLOPs）精算（理论背景详见 [Lec02-PyTorch基础与训练资源核算](../../课程/Lec02-PyTorch基础与训练资源核算.md)）。

为了不剥夺你独立推导的乐趣，默认展开层先为你梳理解题的**三大破题抓手与基准超参表**，请自行列式算出结果后再点开下方折叠框逐项核对：

1. **矩阵乘法 FLOPs 黄金公式**：给定矩阵 $A \in \mathbb{R}^{m \times n}$ 与 $B \in \mathbb{R}^{n \times p}$，乘积 $AB \in \mathbb{R}^{m \times p}$ 共有 $m \times p$ 个输出元素，每个元素由长度为 $n$ 的内积（$n$ 次乘法 + $n$ 次累加 = $2n$ FLOPs）算出，因此单次矩阵乘的运算量严格为：

$$
\operatorname{FLOPs}(A_{m \times n} \cdot B_{n \times p}) = 2 m n p
$$

   其中 $m$ 通常对应序列总词元数（单条样本 `batch_size = 1` 时 $m = S = \text{context\_length}$），$n$ 为收缩输入维，$p$ 为投影输出维。

2. **题面给定的 GPT-2 四档模型规格与 `d_ff` 64 倍数对齐规则**：
   官方在 (a) 问给出基准 `vocab_size` $V = 50,257$、`context_length` $S = 1,024$，并以 GPT-2 XL（$d_{\text{model}} = 1,600 \implies \frac{8}{3} \times 1600 = 4266.67 \xrightarrow{\text{最近 64 倍数}} d_{\text{ff}} = 4,288$）示范了 `SwiGLU` 中间维度的取值法则。在 (d) 问分析 small / medium / large 时，同理取距离 $\frac{8}{3} d_{\text{model}}$ 最近的 64 倍数（若你在 writeup 中额外附注 $d_{\text{ff}} = 4 d_{\text{model}}$ 的对照值则更为周全）：
   - **GPT-2 small**：`num_layers` $L = 12$，$d_{\text{model}} = 768$，`num_heads` $h = 12$，$d_{\text{ff}} = 2,048$；
   - **GPT-2 medium**：`num_layers` $L = 24$，$d_{\text{model}} = 1,024$，`num_heads` $h = 16$，$d_{\text{ff}} = 2,752$；
   - **GPT-2 large**：`num_layers` $L = 36$，$d_{\text{model}} = 1,280$，`num_heads` $h = 20$，$d_{\text{ff}} = 3,392$；
   - **GPT-2 XL**：`num_layers` $L = 48$，$d_{\text{model}} = 1,600$，`num_heads` $h = 25$，$d_{\text{ff}} = 4,288$（(e) 问将 $S$ 从 $1,024$ 扩大 $16$ 倍至 $16,384$）。

3. **逐模块清点清单（防漏项指南）**：
   - **参数量清点（需包含全部可学习 `nn.Parameter`）**：输入 `token_embeddings` + $L$ 层 $\times$（`ln1` + `q_proj/k_proj/v_proj/output_proj` + `ln2` + `SwiGLU w1/w2/w3`）+ `ln_final` + 输出 `lm_head`。注意 `RoPE` 无可学习参数，所有线性层无 `bias`！
   - **矩阵乘 FLOPs 清点（题面明确指示：仅统计所有 Matrix Multiplies！）**：`Embedding` 是查表（0 矩阵乘 FLOPs），`RMSNorm` / `RoPE` / `SiLU` / `Softmax` / 残差加法均为逐元素或归约操作（不计入矩阵乘清单）；真正需要统计的矩阵乘仅有三类：**① 每层 MHA 的四次线性投影（$Q, K, V, O$）**、**② 每层 MHA 内部的两次注意力矩阵乘（$Q K^\top$ 与 $\text{Attn} \cdot V$）**、**③ 每层 `SwiGLU` 的三次线性投影（$W_1, W_3, W_2$）**，以及 **④ 模型顶部的单次 `LM Head` 词表线性投影**！

> [!warning] `Problem (transformer_accounting)` 书面推导四大失分陷阱
> 1. **漏算 `lm_head` 或误按绑定权重（Weight Tying）少算了一份 $V \times d_{\text{model}}$**：在 CS336 `TransformerLM` 中，`token_embeddings.weight` 与 `lm_head.weight` 各占 $V d_{\text{model}}$ 参数（GPT-2 XL 中光这一项就是 $50257 \times 1600 = 80,411,200$，漏算直接少掉 8041 万参数！）。
> 2. **把 `SwiGLU` 按老式双矩阵算成了 2 次乘法而非 3 次乘法**：`SwiGLU` 有 $W_1, W_3, W_2$ **三块**矩阵，每层参数量是 $3 d_{\text{model}} d_{\text{ff}}$，每层前向 FLOPs 是 $3 \times (2 S d_{\text{model}} d_{\text{ff}}) = 6 S d_{\text{model}} d_{\text{ff}}$！
> 3. **算多头注意力 $Q K^\top$ 与 $A V$ 时漏乘头数 $h$ 或重复乘了 $h^2$**：单头的 $Q_r \in \mathbb{R}^{S \times d_k}$ 与 $K_r^\top \in \mathbb{R}^{d_k \times S}$ 相乘需要 $2 S d_k S = 2 S^2 d_k$ FLOPs；全层共 $h$ 个头独立并行计算，合计为 $h \times (2 S^2 d_k) = 2 S^2 (h d_k) = 2 S^2 d_{\text{model}}$ FLOPs（同理 $A V$ 也是 $2 S^2 d_{\text{model}}$，两步合计每层 $4 S^2 d_{\text{model}}$ FLOPs）！注意虽然因果掩码屏蔽了上三角，但常规稠密矩阵乘法在硬件上依然完整执行 $S \times S$ 矩阵乘，故**不折半**（仍按 $2 S^2 d_{\text{model}}$ 核算）。
> 4. **参数量漏掉了 $(2L + 1)$ 个 `RMSNorm` 的一维增益向量**：每层有 `ln1`、`ln2` 两个长度为 $d_{\text{model}}$ 的增益参数，加上顶层 `ln_final`，共 $(2L + 1) d_{\text{model}}$ 个可训练参数（GPT-2 XL 中为 $97 \times 1600 = 155,200$ 个参数），精确核算时切勿遗漏。

> [!tip]- 卡壳点我：参数量与分项矩阵乘 FLOPs 代数通式提示（不含最终数值）
> 1. **总可训练参数量精确代数通式 $P$**：
>    - 嵌入与输出头（两块独立矩阵）：$P_{\text{emb+head}} = 2 V d_{\text{model}}$
>    - 全部 `RMSNorm` 增益向量：$P_{\text{norm}} = (2L + 1) d_{\text{model}}$
>    - $L$ 层 MHA 投影矩阵（每层 $W_Q, W_K, W_V, W_O$ 共 4 块 $d_{\text{model}} \times d_{\text{model}}$）：$P_{\text{attn}} = 4 L d_{\text{model}}^2$
>    - $L$ 层 `SwiGLU` 矩阵（每层 $W_1, W_2, W_3$ 共 3 块 $d_{\text{model}} \times d_{\text{ff}}$）：$P_{\text{ffn}} = 3 L d_{\text{model}} d_{\text{ff}}$
>    - 合计：$P = 2 V d_{\text{model}} + (2L + 1) d_{\text{model}} + L \left(4 d_{\text{model}}^2 + 3 d_{\text{model}} d_{\text{ff}}\right)$；FP32 单精度显存字节数为 $4 P$ Bytes（可同时换算为十进制 $\text{GB} = 4P / 10^9$ 与二进制 $\text{GiB} = 4P / 2^{30}$，在 writeup 中两个单位都写上最稳妥！）。
> 2. **单条长度为 $S$ 的序列（`batch_size = 1`）一次前向传播矩阵乘 FLOPs 通式 $F(S)$**：
>    - MHA 线性投影（$Q, K, V, O$，共 $4L$ 次 $(S, d_{\text{model}}) \times (d_{\text{model}}, d_{\text{model}})$）：$F_{\text{attn\_proj}} = 8 L S d_{\text{model}}^2$
>    - MHA 点积打分与加权求和（$Q K^\top$ 与 $A V$，每层各 $2 S^2 d_{\text{model}}$）：$F_{\text{attn\_sdpa}} = 4 L S^2 d_{\text{model}}$
>    - `SwiGLU` 前馈网络（$W_1, W_3$ 升维与 $W_2$ 降维，共 $3L$ 次 $2 S d_{\text{model}} d_{\text{ff}}$）：$F_{\text{ffn}} = 6 L S d_{\text{model}} d_{\text{ff}}$
>    - 顶层 `LM Head` 投影（1 次 $(S, d_{\text{model}}) \times (d_{\text{model}}, V)$）：$F_{\text{head}} = 2 S d_{\text{model}} V$
>    - 合计：$F_{\text{total}}(S) = 8 L S d_{\text{model}}^2 + 4 L S^2 d_{\text{model}} + 6 L S d_{\text{model}} d_{\text{ff}} + 2 S d_{\text{model}} V$。把五组超参代入即可秒出 (a)–(e) 全部精确答案！

> [!example]- 对照点我：`Problem (transformer_accounting)` (a)–(e) 完整数值推导、校验脚本与 Writeup 标准答案
> 下面给出可直接用于核对 `writeup.pdf` 的逐问精确计算过程与标准结论（所有数字均经 Python 脚本双精度核验无误）：
>
> #### (a) GPT-2 XL 参数量与单精度（FP32）模型加载显存
> 代入 $V = 50,257,\; S = 1,024,\; L = 48,\; d_{\text{model}} = 1,600,\; h = 25,\; d_{\text{ff}} = 4,288$：
> - **词元嵌入与 LM Head**：$2 \times 50,257 \times 1,600 = 160,822,400$
> - **全部 `RMSNorm`（$2 \times 48 + 1 = 97$ 层）**：$97 \times 1,600 = 155,200$
> - **48 层 MHA 投影矩阵（$48 \times 4 \times 1,600^2$）**：$48 \times 10,240,000 = 491,520,000$
> - **48 层 `SwiGLU` 矩阵（$48 \times 3 \times 1,600 \times 4,288$）**：$48 \times 20,582,400 = 987,955,200$
> - **总可训练参数量**：$P = \mathbf{1,640,452,800} \approx \mathbf{1.64\text{B}}$（约 16.40 亿参数）。
> - **FP32（4 Bytes/参数）静态权重显存**：$1,640,452,800 \times 4 = 6,561,811,200\text{ Bytes} \approx \mathbf{6.56\text{ GB}}$（十进制 $10^9$）或 **$\mathbf{6.11\text{ GiB}}$**（二进制 $2^{30}$）。
>   *(Writeup 简洁作答示范：Our GPT-2 XL model has **1,640,452,800** trainable parameters ($\approx 1.64\text{B}$). Storing these parameters in FP32 (4 bytes per parameter) requires **6,561,811,200 bytes**, which is **6.56 GB** (or **6.11 GiB**) of memory.)*
>
> #### (b) GPT-2 XL 单次前向传播（`batch_size = 1`, $S = 1,024$）矩阵乘清单与总 FLOPs
> 设输入为单条序列（$S = 1,024$，$d_k = d_v = 1600 / 25 = 64$），全部矩阵乘法明细如下表：
>
> | 组件位置 | 矩阵乘法运算描述 | 参与形状 $(m \times n) \cdot (n \times p)$ | 调用次数 | 分项总 FLOPs（$= \text{次数} \times 2mnp$） | 占总前向比例 |
> | :--- | :--- | :--- | :---: | :---: | :---: |
> | **MHA 投影** | $Q, K, V$ 线性投影与输出投影 $W_O$ | $(1024 \times 1600) \cdot (1600 \times 1600)$ | $4 \times 48 = 192$ | $1,006,632,960,000$（$1.0066\text{ TFLOPs}$） | **28.62%** |
> | **MHA 打分** | 各头注意力分数 $Q_r K_r^\top$ | $(1024 \times 64) \cdot (64 \times 1024)$ | $25 \times 48 = 1200$ | $161,061,273,600$（$0.1611\text{ TFLOPs}$） | **4.58%** |
> | **MHA 聚合** | 各头加权求和 $\text{Attn}_r \cdot V_r$ | $(1024 \times 1024) \cdot (1024 \times 64)$ | $25 \times 48 = 1200$ | $161,061,273,600$（$0.1611\text{ TFLOPs}$） | **4.58%** |
> | **`SwiGLU` FFN** | $W_1, W_3$ 上投影与 $W_2$ 下投影 | $(1024 \times 1600) \cdot (1600 \times 4288)$（及逆） | $3 \times 48 = 144$ | $2,023,319,961,600$（$2.0233\text{ TFLOPs}$） | **57.53%** |
> | **LM Head** | 最终词表 Logits 投影 | $(1024 \times 1600) \cdot (1600 \times 50257)$ | $1$ | $164,682,137,600$（$0.1647\text{ TFLOPs}$） | **4.68%** |
> | **全模型合计** | — | — | — | **$3,516,769,894,400 \approx 3.52\text{ TFLOPs}$** | **100.00%** |
>
> *(注：若输入含批量维度 $B$，则表中每一项乘以 `batch_size` $B$ 即可；你也可以观察到非嵌入参数量 $P_{\text{non-emb}} = 1,479,475,200$，而 $2 S (P_{\text{non-emb}} + P_{\text{lm\_head}}) \approx 3.19\text{ TFLOPs}$，恰好验证了经典的 $2 \text{ FLOPs/token/param}$ 经验近似法则！)*
>
> #### (c) 哪个模块消耗了最多的 FLOPs？
> **逐位置前馈网络（`SwiGLU` FFN）消耗了最多的 FLOPs**，单模块独占 **$2.023\text{ TFLOPs}$（占比高达 57.53%，接近六成）**；其次是 MHA 的四次线性投影（28.62%），也就是说**块内稠密线性层（FFN + MHA 投影）合占了 86.15% 的总算力**，而常被误以为最慢的注意力 $Q K^\top$ 与 $A V$ 矩阵乘在 $S=1024$ 时合计仅占 **9.16%**。
>
> #### (d) GPT-2 small / medium / large / XL 跨尺寸 FLOPs 占比演变规律
> 保持 $V = 50,257,\; S = 1,024$，四档模型的前向 FLOPs 分项占比汇总如下：
>
> | 模型规格 | $(L, d_{\text{model}}, h, d_{\text{ff}})$ | 总前向 FLOPs | MHA 线性投影 | MHA $QK^\top + AV$ | `SwiGLU` FFN | 输出 `LM Head` |
> | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
> | **GPT-2 small** | $(12, 768, 12, 2048)$ | $0.2916\text{ TFLOPs}$ | 19.88% | 13.25% | 39.76% | **27.10%** |
> | **GPT-2 medium** | $(24, 1024, 16, 2752)$ | $0.8302\text{ TFLOPs}$ | 24.83% | 12.42% | 50.05% | **12.70%** |
> | **GPT-2 large** | $(36, 1280, 20, 3392)$ | $1.7685\text{ TFLOPs}$ | 27.32% | 10.93% | 54.30% | **7.45%** |
> | **GPT-2 XL** | $(48, 1600, 25, 4288)$ | $3.5168\text{ TFLOPs}$ | **28.62%** | **9.16%** | **57.53%** | **4.68%** |
>
> **核心缩放规律（1–2 句标准总结）**：随着模型层数 $L$ 与隐藏维度 $d_{\text{model}}$ 增大（固定词表 $V$ 与上下文长度 $S$），按 $\mathcal{O}(L S d_{\text{model}}^2)$ 二次增长的 **`SwiGLU` FFN 与 MHA 线性投影占比持续上升**（两者合计从 small 的 59.64% 升至 XL 的 86.15%）；而仅与 $d_{\text{model}}$ 线性相关的 **`LM Head`（$\mathcal{O}(S d_{\text{model}} V)$，占比从 27.10% 骤降至 4.68%）以及注意力内部点积 $QK^\top + AV$（$\mathcal{O}(L S^2 d_{\text{model}})$，占比从 13.25% 降至 9.16%）所占比例均显著下降**。
> *(补充备注：若按早期无门控 $d_{\text{ff}} = 4 d_{\text{model}}$ 口径代入 $3072, 4096, 5120, 6400$，趋势完全相同，FFN 占比从 51.3% 升至 67.0%。)*
>
> #### (e) GPT-2 XL 上下文长度扩展 16 倍至 $S = 16,384$ 时的二次方算力相变
> 将 GPT-2 XL 的 `context_length` 从 $1,024$ 增加 $16$ 倍至 $16,384$：
> - 各项线性于 $S$ 的矩阵乘（MHA 投影、`SwiGLU`、`LM Head`）FLOPs 均精确放大 $16$ 倍；而二次于 $S^2$ 的**注意力内部矩阵乘 $QK^\top + AV$ 暴涨了 $16^2 = 256$ 倍**（从 $0.3221\text{ TFLOPs}$ 飙升至 **$82.4634\text{ TFLOPs}$**）！
> - **总前向 FLOPs** 从 $3.5168\text{ TFLOPs}$ 跃升至 **$133,577,729,638,400 \approx \mathbf{133.58\text{ TFLOPs}}$**（放大了 **37.98 倍**，远超 16 倍线性增长！）。
> - **各模块相对占比发生彻底反转**：原本仅占 **9.16%** 的注意力点积与聚合（$QK^\top + AV$）一跃飙升至 **61.73%**，取代 `SwiGLU` FFN（从 57.53% 跌至 **24.24%**）、MHA 投影（从 28.62% 跌至 **12.06%**）和 `LM Head`（降至 **1.97%**）成为全模型绝对主导的算力瓶颈——这也从第一性原理揭示了为何长上下文大模型必须引入 FlashAttention、GQA 与稀疏/线性注意力机制（详见 [Lec04-注意力替代方案与混合专家模型(MoE)](../../课程/Lec04-注意力替代方案与混合专家模型(MoE).md) 与 Assignment 2）！
>
> 附一键复现上述全部核算数字的 Python 校验代码片段：
>
> ```python
> def account_transformer(V: int, S: int, L: int, D: int, H: int, d_ff: int | None = None):
>     if d_ff is None:
>         d_ff = int(round((8 / 3 * D) / 64)) * 64
>     params = 2 * V * D + (2 * L + 1) * D + L * (4 * D * D + 3 * D * d_ff)
>     f_proj = 8 * L * S * D * D
>     f_sdpa = 4 * L * S * S * D
>     f_ffn = 6 * L * S * D * d_ff
>     f_head = 2 * S * D * V
>     f_tot = f_proj + f_sdpa + f_ffn + f_head
>     return params, f_tot, (f_proj / f_tot, f_sdpa / f_tot, f_ffn / f_tot, f_head / f_tot)
> ```

### 4.3 本章小结

本章将全部底层算子汇聚成了完整的现代自回归解码器语言模型 `TransformerLM`。工程实现上有三条核心准则：第一，`TransformerBlock` 严格保持残差主干在归一化之外（`x = x + sublayer(norm(x))`），并在 `TransformerLM` 出块后补齐 `ln_final`；第二，`TransformerLM.forward` 止步于 `lm_head` 线性投影，直接输出未归一化 `logits`，绝不附加 `Softmax`；第三，严格按照 `token_embeddings`、`layers`（`nn.ModuleList`）、`ln1`、`attn.{q,k,v,output}_proj`、`ln2`、`ffn.{w1,w2,w3}`、`ln_final`、`lm_head` 命名属性，并将共享 `RoPE` 的缓存设为 `persistent=False`，即可一行 `load_state_dict` 通吃全部官方预训练测试快照。通过 `transformer_accounting` 的定量拆解，我们进一步看清了短序列下 `SwiGLU` FFN 主导算力（~58%）、而超长序列（16K+）下注意力 $O(S^2 d_{\text{model}})$ 跃升为主瓶颈（~62%）的硬件物理图景。

---

## 总结与延伸

### 5.1 核心机制蒸馏与实证架构哲学

回顾配套精讲视频 P7 开篇引用的 Noam Shazeer 在 `SwiGLU` 原始论文（*GLU Variants Improve Transformer*, 2020）中的那句传世名言——*“We offer no explanation as to why these architectures seem to work; we attribute their success, as all else, to divine benevolence.”*（我们无法解释为何这些架构有效，只能像对待其他一切成功那样将其归因于上天的恩赐）——现代大模型架构并非纯粹公理演绎的产物，而是**梯度动力学、数值精度边界与 GPU 硬件算术强度**三方博弈筛选出的工程结晶：

1. **移除偏置 + Pre-Norm `RMSNorm`（FP32 内部升精度）**：用最小的 HBM 访存代价消除了深层激活爆炸，同时保留了一条从 `LM Head` 直贯 `Token Embedding` 的恒等梯度主干；
2. **偶奇配对 `RoPE`（仅作用于 $Q, K$）**：在零可学习参数、$O(d_k)$ 逐元素旋转的极低成本下，通过正交群同态 $(R_m)^\top R_n = R_{n-m}$ 将自注意力转化为天然感知相对距离的内积核；
3. **三矩阵 `SwiGLU`（$d_{\text{ff}} \approx \frac{8}{3} d_{\text{model}}$ 对齐 64 倍数）**：在不增加总参数量与总 FLOPs 预算的前提下引入平滑可导的乘法门控，并严丝合缝地咬合了 GPU Tensor Core 的线程块瓦片边界。

### 5.2 全模块端到端张量流向与维度变换总图

当你在编写或排查整机维度错误时，可随时对照下方从整数 `in_indices` 到未归一化 `logits` 的全链路形状契约图：

```mermaid
flowchart TD
    In["输入词元序列 in_indices<br/>Int[B, S] (S &lt;= context_length)"] --> Emb["Token Embedding 查表<br/>self.token_embeddings.weight [V, d_model]"]
    Emb --> X0["初始残差流 x^(0)<br/>Float[B, S, d_model]"]

    subgraph BlockLoop["num_layers × Pre-Norm TransformerBlock (l = 0 .. L-1)"]
        direction TB
        X0 --> Split1(("残差分支点 1"))
        Split1 --> LN1["self.ln1: RMSNorm (内部升 FP32)<br/>Float[B, S, d_model]"]
        LN1 --> QKV["Q, K, V 线性投影 + rearrange 拆头<br/>Float[B, H, S, d_k] (d_k = d_model / H)"]
        QKV --> RoPE["共享 RoPE 偶奇维旋转 (仅旋转 Q 与 K，V 直通!)<br/>cos/sin buffer [context_length, d_k/2] (persistent=False)"]
        RoPE --> SDPA["Scaled Dot-Product Attention<br/>QK^T / sqrt(d_k) + 下三角因果掩码(False-&gt;-inf) + 安全 Softmax"]
        SDPA --> OutProj["rearrange 拼头 + self.attn.output_proj<br/>Float[B, S, d_model]"]
        Split1 -- "干净残差直通" --> Add1(("⊕ 残差相加 1"))
        OutProj --> Add1

        Add1 --> Split2(("残差分支点 2"))
        Split2 --> LN2["self.ln2: RMSNorm (内部升 FP32)<br/>Float[B, S, d_model]"]
        LN2 --> FFN["self.ffn: SwiGLU 门控前馈<br/>W2(SiLU(W1 x) ⊙ (W3 x)), 中间维 [B, S, d_ff]"]
        Split2 -- "干净残差直通" --> Add2(("⊕ 残差相加 2"))
        FFN --> Add2
    end

    Add2 --> LNF["self.ln_final: 最终 RMSNorm<br/>Float[B, S, d_model]"]
    LNF --> Head["self.lm_head: 无偏置 Linear 词表投影<br/>self.lm_head.weight [V, d_model] (不与 Embedding 绑权重)"]
    Head --> Out["输出未归一化 Raw Logits (严禁加 Softmax!)<br/>Float[B, S, V]"]
```

### 5.3 本篇全部 `Problem` 与实验室集群一键验收速查表

在实验室服务器 `/data/home/xli/cs336/assignment1-basics` 下完成代码与 `tests/adapters.py` 接线后，按自底向上依赖顺序执行下表验收命令，确保 14 项单元测试全部绿灯通过：

| 题号标识 (`Problem`) | 分值 | `tests/adapters.py` 钩子函数 | 精确单测验收命令 (`uv run pytest ...`) | 最核心防挂点速查 |
| :--- | :---: | :--- | :--- | :--- |
| `linear` | 1 分 | `run_linear` | `uv run pytest -k test_linear` | 权重形状 `(d_out, d_in)`，$\pm 3\sigma$ 截断，无 `bias` |
| `embedding` | 1 分 | `run_embedding` | `uv run pytest -k test_embedding` | 权重 `(vocab_size, d_model)`，直接用 `weight[ids]` 索引 |
| `rmsnorm` | 1 分 | `run_rmsnorm` | `uv run pytest -k test_rmsnorm` | 先 `.to(torch.float32)`，$\varepsilon$ 在根号内，末尾 `.to(in_dtype)` |
| `positionwise_feedforward` | 2 分 | `run_silu`<br>`run_swiglu` | `uv run pytest -k "test_silu_matches_pytorch or test_swiglu"` | $W_1$ 过 `SiLU`、$W_3$ 线性门被乘、$W_2$ 降维，支持显式传 `d_ff` |
| `rope` | 2 分 | `run_rope` | `uv run pytest -k test_rope` | 相邻偶奇维 `(0::2, 1::2)` 配对，`persistent=False` 缓存 |
| `softmax` | 1 分 | `run_softmax` | `uv run pytest -k test_softmax_matches_pytorch` | 沿指定 `dim` 减去 `max(..., keepdim=True).values` |
| `scaled_dot_product_attention` | 5 分 | `run_scaled_dot_product_attention` | `uv run pytest -k "test_scaled_dot_product_attention or test_4d_scaled_dot_product_attention"` | `~mask`（即 `False`）填 `-inf`，支持 3D/4D 及 $n \neq m$ |
| `multihead_self_attention` | 5 分 | `run_multihead_self_attention`<br>`run_multihead_self_attention_with_rope` | `uv run pytest -k test_multihead_self_attention` | `head` 维置于 `seq` 之前，**仅对 $Q, K$ 做单头 $d_k$ 维 RoPE** |
| `transformer_block` | 3 分 | `run_transformer_block` | `uv run pytest -k test_transformer_block` | 残差加在 `RMSNorm` 外部，属性名对齐官方 `state_dict` |
| `transformer_lm` | 3 分 | `run_transformer_lm` | `uv run pytest -k test_transformer_lm` | `ModuleList` 管理层，输出 **Raw Logits**，兼容截断短序列 |
| `transformer_accounting` | 5 分 | 书面推导 (`writeup.pdf`) | 复核 4.2 节 Python 校验脚本 | 计入独立 `lm_head`、`SwiGLU` 三矩阵、16K 下 $O(S^2)$ 占 61.73% |

本篇全量回归一键通关命令（在登录节点 CPU 上约 1 秒跑完）：

```bash
cd /data/home/xli/cs336/assignment1-basics && \
uv run pytest tests/test_model.py -k "test_linear or test_embedding or test_rmsnorm or test_silu or test_swiglu or test_rope or test_scaled_dot_product_attention or test_multihead_self_attention or test_transformer_block or test_transformer_lm" && \
uv run pytest tests/test_nn_utils.py -k "test_softmax_matches_pytorch"
```

### 5.4 下一步实战预告

现在，你亲手打造的 `TransformerLM` 已经能够接收任意批次的整数词元序列并吐出形状为 `(batch_size, seq_len, vocab_size)` 的未归一化预测 `logits`——但未经训练的随机初始化模型此时还只会胡言乱语。在下一篇 **[A1-03-损失函数、AdamW优化器与训练循环实战](A1-03-损失函数、AdamW优化器与训练循环实战.md)** 中，我们将把本篇输出的 `logits` 直接送入数值稳定的 **Log-Sum-Exp 交叉熵损失函数**，从零手写解耦权重衰减的 **`AdamW` 状态优化器**、**带线性预热的余弦退火调度器**、**全局 $\ell_2$ 梯度裁剪**以及 **`np.memmap` 零内存爆炸数据加载与断点续训引擎**，并在实验室 RTX 3090 集群上真正把你手搓的语言模型在 TinyStories 与 OpenWebText 语料上训出流畅生动的故事生成能力！
