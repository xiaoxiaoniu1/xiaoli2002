# CS336 第 3 讲：现代 Transformer 架构演进、超参数法则与训练稳定性

- **原视频标题**：斯坦福 CS336：从零开始构建大模型（2026 年春季）｜P3：架构与超参数（Architectures & Hyperparameters）
- **主讲人**：Tatsunori Hashimoto（斯坦福大学计算机科学系副教授）
- **原视频链接**：[BV1msTD6CE6j 分 P3](https://www.bilibili.com/video/BV1msTD6CE6j?p=3)（BV 号：`BV1msTD6CE6j`，分 P：`p=3`）
- **视频时长**：`01:29:02.8`（共 `5342.8` 秒）
- **字幕与参考来源**：Bilibili 原片 1080P 英文幻灯片逐帧校对、`ai-zh` 时间轴字幕、Datawhale `diy-llm` 第四章技术参考
- **生成日期**：`2026-12-25`
- **专属配图目录**：`assets/Lec03-Transformer架构演进与训练细节`
- **课程导航**：上一讲：[Lec02-PyTorch基础与训练资源核算](Lec02-PyTorch基础与训练资源核算.md) ｜ 下一讲：[Lec04-注意力替代方案与混合专家模型(MoE)](Lec04-注意力替代方案与混合专家模型(MoE).md)

![原视频封面](assets/Lec03-Transformer架构演进与训练细节/cover.jpg)

---

## 导读：从 Vaswani 2017 到现代大模型架构共识

如果你准备从零预训练一个百亿或千亿参数的大语言模型，打开代码编辑器后迎面撞上的第一道墙往往是**设计空间的组合爆炸**：归一化层应该放在残差连接之前、之后，还是两端都放？该选经典 LayerNorm 还是省去均值的 RMSNorm？前馈网络用 ReLU、GELU 还是门控单元 SwiGLU？中间层宽度该取隐藏维度的 4 倍、$\frac{8}{3}$ 倍还是 64 倍？位置编码该用正余弦、ALiBi 还是旋转位置编码（RoPE）？更棘手的是，统计学习理论中的 VC 维或泛化界无法推导出这些微观组件的最优解；而单次百亿模型的预训练动辄耗费数百万美元算力，任何团队都不可能靠穷举网格搜索（Grid Search）遍历全部组合。

本讲中，主讲人 Tatsunori Hashimoto 教授给出了仅次于“亲手烧算力跑遍所有消融实验”的第二优方法论——**跨模型群体实证归纳法**。通过横向拆解从 2017 年原始 Transformer（Vaswani et al., *Attention Is All You Need*）到 2024–2026 年主流开源与工业界模型（LLaMA 1–4、Qwen 2.5–3.5、Gemma 2–4、OLMo 2–3、PaLM、DeepSeek、Cohere Command A、Nemotron-4 等）的技术报告与开源权重代码，我们可以清晰分离出哪些设计是**决定生死的核心共识**，哪些参数落在**宽容平坦盆地（Forgiving Basin）**内可按硬件效率自由裁剪。

> [!note] 先修背景最短补齐：2017 原始解码器基线与四维工程约束
> 阅读本讲只需具备基础矩阵微积分与自回归语言模型概念。2017 年原始 Transformer 解码器（去掉编码器交叉注意力后）由 $L$ 个同构块串行堆叠而成：输入词嵌入与**正余弦位置编码**直接相加送入主干；每个块内依次执行带偏置项的多头自注意力（MHA）与带偏置项的 **ReLU** 双层前馈网络（FFN，$d_{\text{ff}} = 4 d_{\text{model}}$），且每个子层都在“残差相加之后”施加 **LayerNorm**（即 Post-Norm）。
>
> 现代大模型架构并非纯粹的数学表达力游戏，而是四项现实约束的联合折中：
> 1. **可学习性与泛化能力**：能够在大规模语料上有效拟合条件概率分布并迁移至下游任务；
> 2. **硬件算术强度（Arithmetic Intensity）**：充分利用 GPU 张量核心（Tensor Cores），减少高带宽显存（HBM）与片上缓存（SRAM）之间的低效数据搬运（衔接 [Lec02-PyTorch基础与训练资源核算](Lec02-PyTorch基础与训练资源核算.md)）；
> 3. **分布式并行友好度**：深宽配比必须适配多卡张量并行（TP）与跨节点流水线并行（PP）；
> 4. **大规模数值稳定性**：在 BF16/FP16 低精度与高学习率长程训练中彻底杜绝中途损失尖峰（Loss Spikes）与梯度爆炸。

对照 2017 年原始配方，今天几乎所有主流稠密大模型（以及混合专家模型的注意力与专家子块）都收敛到了如下图所示的**现代标准变体（LLaMA-style Baseline）**，其四项标志性改造构成了本讲上半部分的主线：

1. **前置/残差外归一化**：将归一化层移出残差主路径（置于每个子层输入端，并在最终线性输出层前补加一次归一化），且普遍以 **RMSNorm** 替代 LayerNorm；
2. **旋转位置编码（RoPE）**：放弃输入端相加的位置向量，改为在每一层注意力点积前对 Query 与 Key 施加正交旋转变换；
3. **门控前馈网络（SwiGLU / GeGLU）**：用带乘法门控的三矩阵结构取代双矩阵 ReLU FFN，并将中间维度按 $\frac{2}{3}$ 比例回缩以维持参数量守恒；
4. **全面去偏置（Bias-Free）**：移除所有线性层与归一化层中的常数偏置项。

![现代标准Transformer变体架构与四大核心差异](assets/Lec03-Transformer架构演进与训练细节/modern_transformer_variant.png)

来源时间：[00:02:18–00:02:55](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=138) — 读图要点：中间框图展示了现代解码器块的标准拓扑——输入张量形状为 `(batch_size, seq_len, d_model)`，残差主干（左侧垂直向上箭头）上只有纯粹的 `Add` 节点，两个 `Norm` 节点均位于右侧分支入口处，注意力子层显式标注 `w/ RoPE`，前馈子层采用无偏置 `SwiGLU`。

从架构演化的历史脉络看（原片 [00:06:20–00:07:20](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=380)），2017 年至 GPT-3（2020）和 PaLM（2022）时期属于百家争鸣的探索期；2023 年 **LLaMA / LLaMA 2** 的开源成功促成了全行业向“RMSNorm + Pre-Norm + SwiGLU + RoPE”配方的强力收敛；而 2024 至 2026 年的新一轮演进则聚焦于两大前沿痛点：**超大规模训练稳定性**（催生了 Peri-Norm、QK-Norm 与 z-loss）与**十万至百万级超长上下文推理效率**（催生了 GQA、MLA 以及滑动窗口/状态空间与全局注意力交替的混合架构）。

![2017至2025主流大模型核心架构组件演进总表](assets/Lec03-Transformer架构演进与训练细节/architecture_consensus_table.png)

来源时间：[00:29:25–00:30:55](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=1765) — 读图要点：右侧总表按年份自上而下排列了 30 余个代表模型。观察各列颜色演化可见：`Norm` 列从早期的白色 `LayerNorm` 全面转为蓝色 `RMSNorm`；`Parallel Layer` 列除 GPT-J、PaLM、Falcon-2、Command R+/A 为蓝色 `Parallel` 外，绝大多数回归橙色 `Serial`；`Pre-norm` 列几乎全员勾选（唯独 2017 原版、GPT-1 以及采用残差外后归一化的 OLMo 2、Gemma 3 未按传统 Pre-norm 勾选）；`Position embedding` 列在 2023 年后几乎被红色 `RoPE` 统治；`Activations` 列则由早期 `ReLU`/`GeLU` 全面转向 `SwiGLU`/`GeGLU`（Nemotron-4 340B 的 `SqRelu` 是罕见例外）。

---

## 第一章 归一化演进：残差流拓扑、RMSNorm 与去偏置设计

在所有对 2017 年原始 Transformer 的修改中，研究者共识度最高的一条结论是：**原始论文把 LayerNorm 放错了位置**（原片 [00:07:23–00:08:00](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=443)）。理解归一化位置与计算形式的演进，需要同时打通**反向传播梯度动力学**与**GPU 访存带宽核算**两条线索。

### 1.1 归一化位置之争：从 Post-Norm 痛点到 Pre-Norm 干净残差流

在原始 Transformer 与 BERT 中，每个子层（多头注意力 MHA 或前馈网络 FFN，统记为非线性映射 $F_l$）遵循**后归一化（Post-LN / Post-Norm）**拓扑——先将子层增量加回主干，再对相加后的主干激活整体施加归一化：

$$
x_{l+1}^{\text{post}} = \text{LayerNorm}\!\left(x_l^{\text{post}} + F_l\!\left(x_l^{\text{post}}\right)\right)
$$

其中各符号定义如下：

- $x_l^{\text{post}} \in \mathbb{R}^{d_{\text{model}}}$：第 $l$ 个子层输入端的单个 token 激活向量（批量与序列维省略，逐位置同构）；
- $F_l(\cdot) \in \mathbb{R}^{d_{\text{model}}}$：第 $l$ 个子层（MHA 或 FFN）计算的残差增量向量；
- $\text{LayerNorm}(\cdot)$：跨特征维 $d_{\text{model}}$ 的层归一化算子。

当研究者尝试用 Post-LN 训练更深的 Transformer 时，遇到了一个顽固的工程痛点：**训练初期必须配置漫长且脆弱的学习率预热（Learning Rate Warm-up）**。一旦省去预热或学习率稍大，模型损失在最初几百步内就会停滞甚至直接发散。相比之下，将归一化移到子层分支入口处、并在整个网络最顶端补加一次最终归一化的**预归一化（Pre-LN / Pre-Norm）**结构：

$$
x_{l+1}^{\text{pre}} = x_l^{\text{pre}} + F_l\!\left(\text{LayerNorm}\!\left(x_l^{\text{pre}}\right)\right), \qquad x_{\text{final}}^{\text{pre}} = \text{LayerNorm}\!\left(x_{L+1}^{\text{pre}}\right)
$$

不仅能在**完全无预热（No Warm-up）**的条件下稳定收敛，而且在相同步数下的验证集损失与机器翻译 BLEU 分数显著优于精细调优的 Post-LN（Nguyen & Salazar, 2019；Xiong et al., 2020）。到 2024 年以后，几乎所有现代大模型都抛弃了残差主干内的 Post-LN——讲者在课堂上特别调侃了唯一的反常例外 **OPT-350M**（Meta 早期开源的 3.5 亿参数模型，同系列其他尺寸都用了 Pre-LN，唯独 350M 莫名保留了残差内 Post-LN，训练过程也以混乱难调著称）。

![Post-LN与Pre-LN的计算图拓扑与逐层递推方程对比](assets/Lec03-Transformer架构演进与训练细节/pre_vs_post_norm_paths.png)

来源时间：[00:07:45–00:09:23](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=465) — 读图要点：左图（Post-LN）中，绿色 `Layer Norm` 块直接横亘在棕色垂直残差主干上，每次 `addition` 后主干信号都必须穿过归一化层；右图（Pre-LN）中，棕色残差主干自底向上只有纯粹的 `addition` 节点，绿色 `Layer Norm` 被移入右侧注意力与 FFN 支路入口，使主干成为无阻挡的信号直通路径。

为什么仅仅挪动一个归一化算子的位置，会对深层网络的可训练性产生如此悬殊的影响？**补充推导**如下，我们从反向传播的链式法则直接剖析二者的梯度尺度差异。

设网络共有 $L$ 个子层，损失函数为 $\mathcal{L}$。在 **Pre-LN** 中，将递推式从第 $l$ 层一路展开到最顶层 $L$：

$$
x_L^{\text{pre}} = x_l^{\text{pre}} + \sum_{k=l}^{L-1} F_k\!\left(\text{LayerNorm}\!\left(x_k^{\text{pre}}\right)\right)
$$

对第 $l$ 层输入 $x_l^{\text{pre}}$ 求损失梯度，利用多元微积分链式法则可得：

$$
\frac{\partial \mathcal{L}}{\partial x_l^{\text{pre}}} = \frac{\partial \mathcal{L}}{\partial x_L^{\text{pre}}} \cdot \left(I + \sum_{k=l}^{L-1} \frac{\partial F_k(\text{LayerNorm}(x_k^{\text{pre}}))}{\partial x_l^{\text{pre}}}\right)
$$

其中 $I \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$ 为**单位矩阵**！这意味着顶层误差信号 $\frac{\partial \mathcal{L}}{\partial x_L^{\text{pre}}}$ 拥有一条**乘子恒为 $I$ 的恒等直通高速公路**，无需经过任何矩阵连乘损耗即可无损抵达第 1 层。架构师们将这条设计铁律概括为一句名言：**“保持残差流干净（Keep your residual stream clean）”**。

反观 **Post-LN**，每一层主干都被 $\text{LayerNorm}$ 截断。记 $u_k = x_k^{\text{post}} + F_k(x_k^{\text{post}})$，在随机初始化阶段，输入 $x_k^{\text{post}}$ 经上一层归一化后方差约为 $1$，而未经缩放的子层输出 $F_k(x_k^{\text{post}})$ 方差约为 $\sigma_F^2 > 0$，两者近似正交，故相加后 $u_k$ 的标准差膨胀为 $\sqrt{1 + \sigma_F^2} > 1$。紧接着 $\text{LayerNorm}(u_k)$ 强制将其除以标准差拉回单位方差，导致穿过第 $k$ 层主干的雅可比矩阵（Jacobian）范数被压缩了一个严格小于 $1$ 的因子 $\frac{1}{\sqrt{1 + \sigma_F^2}}$。跨 $(L - l)$ 层反向连乘后：

$$
\left\|\frac{\partial \mathcal{L}}{\partial x_l^{\text{post}}}\right\| \propto \left(\frac{1}{\sqrt{1 + \sigma_F^2}}\right)^{L - l} \left\|\frac{\partial \mathcal{L}}{\partial x_L^{\text{post}}}\right\|
$$

这一指数因子引发了致命的**双端失衡**（Xiong et al., 2020）：

1. **顶层（靠近输出层，$l \approx L$）梯度过大**：顶层参数没有衰减因子保护，且输入特征每层都被重新归一化为满幅单位方差，在初始化初期用常规学习率更新会立刻触发剧烈的梯度尖峰（Gradient Spikes）导致注意力崩溃，因此**必须靠 Warm-up 用极小学习率小心翼翼地度过初期**；
2. **底层（靠近词嵌入，$l \approx 1$）梯度指数衰减**：底层参数的期望梯度随深度呈指数级萎缩（Gradient Attenuation），网络越深，底层越“学不动”。

![Post-LN与Pre-LN的跨层梯度衰减和迭代梯度尖峰实证对比](assets/Lec03-Transformer架构演进与训练细节/pre_vs_post_norm_gradients.png)

来源时间：[00:10:45–00:12:35](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=645) — 读图要点：左图（Xiong et al., 2020）展示了 6 层模型初始化时 FFN 第一层权重 $W^1$ 的期望梯度范数——蓝色柱（Pre-LN）从第 1 层到第 6 层高度几乎恒定；橙色柱（Post-LN）在第 6 层高达 `1.2+`，往底层第 1 层迅速衰减至不足 `0.1`。右图（Salazar & Nguyen, 2019）展示了训练全程全局梯度对数范数，紫色虚线（PostNorm+LayerNorm）布满高达 $10^{2.5}\text{–}10^{3.0}$ 的剧烈尖峰，而红色/蓝色 Pre-Norm 变体全程平稳贴底。

> [!important] 残差主干设计第一定律：保持残差流干净（Clean Residual Stream）
> 现代深层架构的核心准则是**绝不在残差累加主干上串联任何改变向量尺度或非线性的算子**。只要主干递推满足 $x_{l+1} = x_l + g_l(x_l)$，反向传播雅可比矩阵就恒含单位阵项 $I$，从而在数十乃至上百层深度下消除底层梯度指数衰减，允许模型承受更高的峰值学习率。

### 1.2 2024–2026 新趋势：双重归一化（Peri-Norm）与残差外后归一化

既然“不把归一化放进残差主干”已经解决了梯度衰减问题，一个自然的追问随之而来（原片 [00:12:46–00:13:50](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=766)）：**在残差支路内部，为什么归一化非得放在子层计算之前，能不能放在子层计算之后（汇入残差主干之前），或者干脆一前一后放两个？**

事实上，纯粹的 Pre-LN 在迈向超深层（60–100+ 层）与超大规模预训练时暴露出了自己的边界隐患——**残差流方差膨胀（Residual Variance Growth）**。由于每个子层都向干净主干叠加一个方差不受硬约束的增量 $F_l(\text{Norm}(x_l))$，随着层数 $l$ 累加，主干激活方差 $\text{Var}(x_l)$ 会随深度近似线性甚至超线性攀升（Kedia et al., 2024；*The Curse of Depth*, 2025）。到了网络深层，主干向量模长已经变得极大，单个新子层的输出增量相比主干如同沧海一粟，导致深层特征更新钝化（即“深度诅咒”）；反过来，如果某个子层（尤其是注意力或混合专家层）瞬间输出异常巨幅向量，也会毫无阻拦地直接污染整个残差流。

为此，2024–2026 年的前沿开源模型在不破坏“干净残差流”的前提下，演化出了两套全新归一化布局：

1. **双重归一化（Double Norm / Peri-LN）**——代表模型：**Grok-1、Gemma 2、Gemma 3**。在每个子层支路的**输入端与输出端各放一个 RMSNorm**，然后再加回主干：

$$
x_{l+1}^{\text{peri}} = x_l^{\text{peri}} + \text{RMSNorm}_{\text{post}}\!\left(F_l\!\left(\text{RMSNorm}_{\text{pre}}\!\left(x_l^{\text{peri}}\right)\right)\right)
$$

其中 $\text{RMSNorm}_{\text{pre}}$ 负责保证进入注意力或 FFN 的输入尺度恒定，$\text{RMSNorm}_{\text{post}}$ 则像一道“限幅阀门”，在支路增量汇入残差主干前锁死其范数（并通过可学习缩放向量 $\gamma_{\text{post}}$ 精细控制每层对主干的写入权重）。Kim et al.（2025）在最高 3.2B 规模的系统理论与实证分析中证明，Peri-LN 兼顾了稳定激活方差增长与平滑梯度传播。

2. **残差外后归一化（Non-residual Post-Norm / Reordered Norm）**——代表模型：**OLMo 2、OLMo 3**。仅在子层计算完成之后、汇入残差主干之前施加一次 RMSNorm（去掉支路入口处的 Pre-Norm，但在注意力内部配合后文第五章的 **QK-Norm** 锁住点积输入尺度）：

$$
x_{l+1}^{\text{olmo2}} = x_l^{\text{olmo2}} + \text{RMSNorm}_{\text{post}}\!\left(F_l\!\left(x_l^{\text{olmo2}}\right)\right)
$$

![残差流之外的后归一化与双重归一化结构示意图](assets/Lec03-Transformer架构演进与训练细节/double_norm_outside_residual.png)

来源时间：[00:12:46–00:13:50](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=766) — 读图要点：对比左图（经典残差内 Post-LN）与右图（Peri-Norm 双重归一化）：右图在 `Multi-Head Attention` 和 `FFN` 模块的下方（输入前）与上方（输出后、`addition` 前）各放置了一个绿色 `Layer Norm` 块，而左侧棕色垂直残差流依然保持畅通无阻。讲者在幻灯片底部特别注明：Grok 与 Gemma 2 采用这种双重归一化，而 OLMo 2 仅保留子层输出端的残差外后归一化。

为了彻底避免术语混淆（很多技术报告把 OLMo 2 的残差外后归一化简称为“Post-Norm”，极易与 2017 年 Vaswani 的残差内 Post-LN 搞混），下面用一张补充对比图将四种拓扑并置对照：

![补充示意图：四种 Transformer 归一化拓扑与残差主干信号路径对比](assets/Lec03-Transformer架构演进与训练细节/supp_norm_topologies.svg)

> [!warning] 易混辨析：OLMo 2 的“Post-Norm”绝非回到 2017 年老路！
> 阅读 OLMo 2 或 OLMo 3 技术报告（如后文第六章幻灯片表格中标注 `Layer norm applied to: Outputs`）时务必警惕：它归一化的对象是**子层支路输出 $F_l(x_l)$**，即 $x + \text{Norm}(F(x))$，残差主干依然是恒等直通的；而 2017 年经典 Post-LN 归一化的对象是**相加后的主干 $\text{Norm}(x + F(x))$**。两者在反向传播是否包含恒等项 $I$ 上有本质区别！

### 1.3 从 LayerNorm 到 RMSNorm：算术强度与访存墙的系统协同

解决了归一化“放哪里”的问题后，下一步是优化归一化“怎么算”（原片 [00:13:50–00:17:55](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=830)）。原始 Transformer 与 GPT-2/3、OPT、BLOOM 使用的是经典 **LayerNorm**（Ba et al., 2016），对单个 token 激活向量 $x \in \mathbb{R}^d$ 先做均值中心化与方差标准化，再施加可学习的逐维缩放与平移：

$$
y = \frac{x - \mathbb{E}[x]}{\sqrt{\text{Var}[x] + \varepsilon}} \odot \gamma + \beta, \qquad \text{其中 } \mathbb{E}[x] = \frac{1}{d}\sum_{i=1}^d x_i, \quad \text{Var}[x] = \frac{1}{d}\sum_{i=1}^d \left(x_i - \mathbb{E}[x]\right)^2
$$

其中各符号与维度定义如下：

- $x, y \in \mathbb{R}^d$：归一化前后的 $d$ 维特征向量（$d = d_{\text{model}}$）；
- $\gamma, \beta \in \mathbb{R}^d$：可学习的逐通道缩放参数向量（初始化为 $\mathbf{1}$）与平移偏置向量（初始化为 $\mathbf{0}$）；
- $\odot$：Hadamard 逐元素乘法；
- $\varepsilon > 0$：防止分母除零的微小数值稳定常数（工程中通常取 $10^{-6}$ 或 $10^{-5}$）。

2019 年，Zhang & Sennrich 提出了一个大胆假设：LayerNorm 的成功关键在于**尺度重缩放不变性（Re-scaling Invariance）**，而非均值重中心化（Re-centering Invariance）。据此提出的**均方根层归一化（RMSNorm）**直接砍掉了均值 $\mathbb{E}[x]$ 的计算与平移偏置项 $\beta$，仅用向量的均方根（Root Mean Square）进行缩放归一化：

$$
\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\|x\|_2^2 + \varepsilon}} \odot \gamma = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \varepsilon}} \odot \gamma
$$

从纯函数表达能力看，LayerNorm 包含平移自由度 $\beta$ 与零均值约束，严格比 RMSNorm 更具一般性。既然如此，为什么 LLaMA 全系列、PaLM、Chinchilla、T5、Qwen、DeepSeek、Gemma 等几乎所有现代模型都一致倒向了 RMSNorm？

答案藏在系统与架构协同设计的铁律中——**“FLOPs 不等于实际运行时间（FLOPs are not runtime!）”**。在 GPU 上，算子大致分为三类：

1. **张量收缩（Tensor Contraction，主要是矩阵乘法 GEMM）**：对输入尺寸 $B \times d$ 与权重 $d \times d$ 的矩阵乘法，搬运 $\mathcal{O}(B d + d^2)$ 字节的数据就能在片上 Tensor Cores 完成 $2 B d^2$ 次浮点乘加，**算术强度（Arithmetic Intensity，即每字节访存支撑的 FLOPs 数）极高**，能让 GPU 计算单元满载轰鸣；
2. **统计归约归一化（Statistical Normalization，如 LayerNorm、Softmax）**：计算量仅 $\mathcal{O}(B d)$，却必须对整个特征向量做跨维求和归约（Reduction）。在未融合或寄存器受限时，求一次均值 $\mu$、再求一次中心化方差 $\sigma^2$、最后写回归一化结果，需要反复在高带宽显存（HBM）与片上缓存（SRAM）之间搬运体积庞大的激活张量（形状 `[batch, seq_len, d_model]`），**算术强度极低，完全卡在显存带宽墙（Memory-Bandwidth Bound）上**；
3. **逐元素运算（Element-wise，如激活函数、残差相加、Dropout）**：每读入几个字节只做 1 次加法或乘法就立刻写回显存，算术强度甚至低于 `1 FLOP/Byte`。

Ivanov 等人（*Data Movement Is All You Need*）对 BERT 编码器层的真实硬件剖析给出了极具冲击力的实测对比（见下图）：张量收缩（矩阵乘法）占据了全网 **99.80%** 的浮点运算量（FLOPs），却只消耗了 **61.0%** 的实际运行时间；而统计归一化算子虽然仅占全网微不足道的 **0.17% FLOPs**，却因为低至 `3.5`（对比多头注意力矩阵乘法的 `153`）的算术强度，硬生生吞噬了高达 **25.5% 的实际墙钟运行时间（Wall-clock Runtime）**！

![算子类别FLOPs占比与实际运行时间占比的悬殊反差](assets/Lec03-Transformer架构演进与训练细节/rmsnorm_data_movement_cost.png)

来源时间：[00:15:40–00:17:15](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=940) — 读图要点：左侧表格揭示了“0.17% FLOPs 却占 25.5% Runtime”的访存瓶颈真相；右侧算子流图中每个模块左上角黑底数字为总 FLOPs（如 `MHA` 为 `43G`，`LayerNorm` 仅 `29M`），右上角白底数字为算术强度（FLOP-to-memory ratio：`MHA` 高达 `153`，`LayerNorm` 跌至 `3.5`，`Dropout` 与残差 `+` 更是仅有 `1/3`）。

切换到 RMSNorm 后，系统层面立刻收获双重红利：第一，**省去了一趟跨维均值归约（Mean Pass）**，只需一次平方和归约 $\sum x_i^2$ 即可直接算出分母，更容易在一个融合 CUDA Kernel 的单次寄存器遍历中完成；第二，**省去了偏置参数向量 $\beta \in \mathbb{R}^d$ 的显存读取与梯度累加搬运**。

更令人惊喜的是，Narang 等人在 223M 参数 T5 架构上的严格受控消融实验表明（见下图），将 Vanilla Transformer 的 LayerNorm 替换为 RMSNorm 后，不仅训练吞吐量从每秒 `3.50` 步提升至 **`3.68` 步**（约 **5.1%** 的免费整网提速，在算子本身则对应 7%–64% 的核函数加速），最终预训练交叉熵损失反而从 `1.838` 下降至 **`1.821`**，SuperGLUE 平均分从 `71.66` 跃升至 **`75.45`**！“既提速、又不降质（甚至微幅提质）”使 RMSNorm 成为毫无争议的行业默认选项。

![Narang等人对RMSNorm与各类归一化替代方案的吞吐及性能实证对比](assets/Lec03-Transformer架构演进与训练细节/rmsnorm_narang_benchmark.png)

来源时间：[00:17:20–00:17:55](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=1040) — 读图要点：在完全相同的参数量（`223M`）与总运算量（`11.1T` Ops）下，第二行 `RMS Norm` 的训练速度 `Step/s` 达到 `3.68`（高于基线 `3.50`），且在 `Final loss`（`1.821`）、`SGLUE`（`75.45`）、`XSum`（`17.94`）、`WebQ`（`24.07`）与 `WMT EnDe`（`27.14`）五项指标上全线加粗夺冠，远胜无归一化的 `Rezero` 与 `Fixup`。

为了直观看清两者的数值行为与混合精度实现要点，下面给出**补充算例与 PyTorch 代码实现**，手动追踪同一输入向量穿过 LayerNorm 与 RMSNorm 的每一步中间状态。

设单 token 特征维度 $d = 4$，输入向量 $x = [1.0, -2.0, 2.0, 3.0]$，取 $\gamma = [1, 1, 1, 1]$，$\beta = [0, 0, 0, 0]$，$\varepsilon = 0$（手算忽略极小项）：

1. **LayerNorm 逐步状态**：
   - 第 1 次归约求均值：$\mu = \frac{1.0 + (-2.0) + 2.0 + 3.0}{4} = 1.0$；
   - 中心化偏移：$x - \mu = [0.0, -3.0, 1.0, 2.0]$；
   - 第 2 次归约求方差：$\sigma^2 = \frac{0^2 + (-3)^2 + 1^2 + 2^2}{4} = \frac{14}{4} = 3.5$，标准差 $\sigma = \sqrt{3.5} \approx 1.8708$；
   - 标准化输出：$y_{\text{LN}} = \frac{x - \mu}{\sigma} \approx [0.0000, -1.6036, 0.5345, 1.0690]$（输出满足和为 $0$、平方和为 $d = 4$）。
2. **RMSNorm 逐步状态**：
   - 仅 1 次归约求均方值：$\text{MS}(x) = \frac{1^2 + (-2)^2 + 2^2 + 3^2}{4} = \frac{1 + 4 + 4 + 9}{4} = \frac{18}{4} = 4.5$；
   - 均方根：$\text{RMS}(x) = \sqrt{4.5} \approx 2.1213$；
   - 缩放输出：$y_{\text{RMS}} = \frac{x}{\text{RMS}(x)} \approx [0.4714, -0.9428, 0.9428, 1.4142]$（输出不强制均值为 $0$，但平方和同样严格落回 $0.4714^2 + (-0.9428)^2 + 0.9428^2 + 1.4142^2 = \frac{1+4+4+9}{4.5} = 4 = d$，向量欧氏模长恒为 $\sqrt{d} = 2$！）。

在 BF16/FP16 混合精度训练中实现 `RMSNorm` 时，必须先将输入张量上转型（Upcast）至 `float32` 再计算平方均值与倒数平方根 `rsqrt`，否则当某个激活分量超过 $256$（FP16 下 $256^2 = 65536$ 直接上溢为 `Inf`）或平方均值损失尾数精度时，会引发灾难性的 `NaN`。以下为工业界标准 `RMSNorm` 模块及上述算例的核验代码：

```python
import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    """工业级混合精度安全的无偏置 RMSNorm 实现（LLaMA / Qwen / Gemma 标准写法）"""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))  # 仅含缩放向量 gamma，无偏置 beta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        # 关键防溢出步骤：先转为 FP32 计算均方值与 rsqrt
        x_fp32 = x.float()
        rms_inv = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        # 转回原精度后再与可学习缩放向量相乘
        return (x_fp32 * rms_inv).to(orig_dtype) * self.weight

# 用前文手算输入 x = [1.0, -2.0, 2.0, 3.0] 核验输出
x_demo = torch.tensor([[1.0, -2.0, 2.0, 3.0]], dtype=torch.bfloat16)
norm = RMSNorm(dim=4, eps=1e-6).to(torch.bfloat16)
y_demo = norm(x_demo)
# 输出约为 tensor([[ 0.4707, -0.9414,  0.9414,  1.4141]], dtype=torch.bfloat16)，二范数平方约为 4.0
```

### 1.4 为什么现代大模型普遍移除偏置项（Bias-Free）

顺着 RMSNorm 砍掉偏置 $\beta$ 的思路继续推演，现代 Transformer 走得更彻底：**不仅归一化层不要偏置，连所有注意力线性投影（$W_Q, W_K, W_V, W_O$）与前馈网络线性层（$W_1, W_2$）里的常数偏置项 $b$ 也一并删除**（原片 [00:18:00–00:19:55](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=1080)）：

$$
\text{FFN}_{\text{original}}(x) = \max(0, x W_1 + b_1) W_2 + b_2 \quad \longrightarrow \quad \text{FFN}_{\text{modern}}(x) = \phi(x W_1) W_2
$$

其中 $\phi(\cdot)$ 表示非线性激活函数。为什么全面去偏置（Bias-Free）成为了 PaLM、LLaMA 1–3、Gemma、Mistral、OLMo 等模型的默认准则？讲者总结了两条实证与系统依据：

1. **糟糕的“计算—访存性价比”**：在线性层 $Y = XW + b$ 中，矩阵乘法 $XW$ 是高算术强度的 GEMM 核心；而加上向量 $b \in \mathbb{R}^{d_{\text{out}}}$ 属于典型的低算术强度广播加法（反向传播还要对 `[batch, seq_len]` 两个维度做跨序列梯度求和归约 $\frac{\partial \mathcal{L}}{\partial b} = \sum_{b,t} \frac{\partial \mathcal{L}}{\partial Y_{b,t}}$）。在大规模语言建模任务中，大量对比实验表明偏置项几乎不贡献任何额外表达收益，砍掉它能直接简化算子融合与分布式张量切分实现；
2. **提升大规模低精度训练稳定性**：Google 在训练 540B 参数的 **PaLM**（Chowdhery et al., 2022）时明确观察到，移除所有密集层与层归一化的偏置项后，超大规模 BF16 训练过程中的数值发散与损失尖峰显著减少。

> [!note] 国产大模型工程对照：Qwen 系列的“局部保留 QKV 偏置”特例
> **延伸解释**：虽然 FFN 与输出投影去偏置已是全行业绝对共识，但在注意力投影上存在一个知名的工程微调案例——阿里开源的 **Qwen2 / Qwen2.5** 系列在无偏置 SwiGLU FFN 与 RMSNorm 的基础上，**唯独在注意力的 $Q, K, V$ 线性投影层保留了偏置项 `qkv_bias=True`**（苏剑林在博客中曾分析，QKV 偏置能在配合 RoPE 时引入微弱的位置先验偏移，辅助长上下文长度外推）；而到了更新的 **Qwen3** 与 **DeepSeek-V3** 等架构中，设计又进一步向纯无偏置 + QK-Norm 收敛。这正印证了 Hashimoto 教授在课堂上的判断：架构中的许多细枝末节无法靠纯先验理论定死，而是由大规模实验经验沉淀出的工程权衡。

### 自测

假设你正在排查一个 48 层（共 $L = 96$ 个注意力/FFN 子层）解码器大模型的两项工程改动：

1. **拓扑误改**：某同事参考 OLMo 2 报告中的“Post-Norm”字样，把代码写成了 `x = self.rmsnorm(x + sublayer(x))`（且未设置学习率 Warm-up，直接以峰值学习率 `1e-3` 启动训练）。请结合 1.1–1.2 节的雅可比推导，预测第 1 层与第 96 层参数在最初 50 步内的梯度表现，并写出真正符合 OLMo 2 残差外后归一化的单行修复代码。
2. **向量尺度不变量计算**：设隐藏维度 $d = 512$，某层输入向量为全常数非零向量 $x = [3.0, 3.0, \dots, 3.0] \in \mathbb{R}^{512}$，缩放参数 $\gamma = \mathbf{1}$，平移参数 $\beta = \mathbf{0}$，忽略极小项 $\varepsilon \to 0$。请分别计算 $\text{LayerNorm}(x)$ 与 $\text{RMSNorm}(x)$ 的输出向量及各自的欧氏范数 $\|y\|_2$，说明这一极端输入揭示了两者在几何自由度上的什么本质差异？

### 参考解答

1. **拓扑误改诊断与修复**：
   - **现象预测**：`x = self.rmsnorm(x + sublayer(x))` 实际上把归一化重新塞回了**残差主干内部**（即 2017 年经典 Post-Norm）。假设初始化时每个子层增量相对主干的方差比为 $\sigma_F^2 \approx 0.2$，则每穿过一层主干梯度范数约乘以 $\frac{1}{\sqrt{1.2}} \approx 0.9129$；经过 95 个子层连乘抵达第 1 层时，底层梯度衰减系数约为 $0.9129^{95} \approx 1.7 \times 10^{-4}$，底层参数几乎完全停滞（梯度消失）；与此同时，第 96 层直接承受满幅归一化输入的未衰减大梯度，在无 Warm-up 且学习率高达 `1e-3` 时会在最初几步内触发剧烈梯度爆炸与损失发散。
   - **常见错解诊断**：误以为“只要把 LayerNorm 换成 RMSNorm 就能消除 Post-Norm 的梯度衰减”——事实上 RMSNorm 同样会每层把膨胀后的主干向量除以 $\sqrt{1 + \sigma_F^2}$ 拉回模长 $\sqrt{d}$，雅可比压缩效应依然存在！
   - **正确修复代码**：将 `rmsnorm` 移入残差相加之前、仅作用于子层输出（并按 OLMo 2 规范在注意力内配合 QK-Norm）：
     ```python
     x = x + self.rmsnorm(sublayer(x))  # 残差外后归一化，主干保持恒等梯度直通
     ```

2. **全常数向量的归一化对比**：
   - **LayerNorm 计算**：均值 $\mu = \frac{1}{512}\sum_{i=1}^{512} 3.0 = 3.0$，中心化向量 $x - \mu = \mathbf{0}$，方差 $\sigma^2 = 0$。代入有限 $\varepsilon > 0$ 时，$\text{LayerNorm}(x) = \frac{\mathbf{0}}{\sqrt{0 + \varepsilon}} = \mathbf{0} \in \mathbb{R}^{512}$，输出欧氏范数 $\|y_{\text{LN}}\|_2 = 0$！（若严格取 $\varepsilon = 0$ 则出现 $0/0$ 奇点，说明全一方向 $\mathbf{1}$ 位于 LayerNorm 投影的核空间/零空间中）。
   - **RMSNorm 计算**：均方值 $\text{MS}(x) = \frac{1}{512}\sum_{i=1}^{512} 3.0^2 = 9.0$，均方根 $\text{RMS}(x) = \sqrt{9.0} = 3.0$。因此 $\text{RMSNorm}(x) = \frac{[3.0, \dots, 3.0]}{3.0} = [1.0, 1.0, \dots, 1.0]$，其欧氏范数为 $\|y_{\text{RMS}}\|_2 = \sqrt{\sum_{i=1}^{512} 1.0^2} = \sqrt{512} = 16\sqrt{2} \approx 22.627$。
   - **几何本质**：RMSNorm 将任意非零向量 $x \in \mathbb{R}^d \setminus \{\mathbf{0}\}$ 径向投影到半径为 $\sqrt{d}$ 的 $(d-1)$ 维超球面上（保留所有方向信息，仅抹除模长）；而 LayerNorm 先正交投影到垂直于全一向量 $\mathbf{1}$ 的零均值超平面上，再投影到半径为 $\sqrt{d}$ 的 $(d-2)$ 维球面上，比 RMSNorm 多消除了一个沿 $\mathbf{1}$ 方向的平移自由度。

### 本章小结

- **适用准则**：构建任意现代深层 Transformer 时，应无条件遵循**残差流外归一化**原则（主流选 **Pre-Norm**；超深层或高学习率易出现残差方差失控时，优先考虑 **Peri-Norm 双重归一化** 或 **OLMo 2 残差外后归一化 + QK-Norm**），并默认采用**无偏置 RMSNorm + 无偏置线性层**以削减低算术强度的显存搬运开销。
- **失效与边界**：① 严禁在 BF16/FP16 原精度下直接计算 `x.pow(2).mean()`，必须先上转型至 FP32 防平方上溢；② 单纯 Pre-Norm 在百层以上极深网络中仍可能面临深层主干方差膨胀导致的层效退化，需要配合合适的残差分支初始化缩放（如 $1/\sqrt{2L}$）或子层后归一化予以抑制。

---

## 第二章 前馈网络与块结构演进：从 ReLU/GELU 到 SwiGLU 与串并行权衡

在 Transformer 块中，自注意力子层负责跨 token 位置的信息路由与汇聚，而紧随其后的**位置前馈网络（Position-wise Feed-Forward Network, FFN / MLP）**则独立地对每个位置的特征向量做高维非线性变换，承载了全模型约 **$\frac{2}{3}$ 的参数量与浮点算力**。本章梳理激活函数从逐元素单通道向**门控线性单元（GLU）**的跃迁、维持参数量守恒的 $\frac{8}{3}d$ 硬件对齐推导，以及块级串行与并行的系统博弈。

### 2.1 非门控激活函数：ReLU、GELU 与 Squared ReLU 例外

早期的非门控无偏置前馈网络统一写作双矩阵结构（原片 [00:20:05–00:21:40](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=1205)）：

$$
\text{FFN}(x) = \phi(x W_1) W_2
$$

其中 $x \in \mathbb{R}^{d_{\text{model}}}$，$W_1 \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$ 负责将特征升维至宽阔的中间隐藏空间（标准取 $d_{\text{ff}} = 4 d_{\text{model}}$），$\phi(\cdot)$ 为逐元素非线性激活函数，$W_2 \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$ 再将其投影回残差主干维度。在门控结构普及之前，两代经典激活函数曾主导了早期大模型：

1. **ReLU（修正线性单元）**：$\text{ReLU}(z) = \max(0, z)$。代表模型包括 2017 原始 Transformer、原版 T5、Gopher（280B）、Chinchilla（70B）与 OPT。它的计算代价极低，但在负半轴输出与导数恒为 $0$，存在“死神经元（Dead Neurons）”风险及原点处斜率突变；
2. **GELU（高斯误差线性单元）**：将输入 $z$ 按标准正态分布累积分布函数 $\Phi(z)$ 做软加权平滑门控（代表模型：GPT-1/2/3、GPT-J、GPT-NeoX、BLOOM、Falcon-2 11B）：

$$
\text{GELU}(z) = z \cdot \Phi(z) = \frac{1}{2} z \left[1 + \text{erf}\!\left(\frac{z}{\sqrt{2}}\right)\right] \approx 0.5 z \left(1 + \tanh\!\left[\sqrt{\frac{2}{\pi}}\left(z + 0.044715 z^3\right)\right]\right)
$$

其中 $\Phi(z) = P(Z \le z)$（$Z \sim \mathcal{N}(0, 1)$），$\text{erf}(\cdot)$ 为高斯误差函数。与折线形的 ReLU 相比，GELU 的函数图像在原点左侧（约 $z \in (-1.5, 0)$）有一个平滑的**微小负向凹陷（Small Dip）**，既保留了正半轴近似恒等放行与大负值抑制的特性，又让零点附近的神经元拥有连续非零梯度。

讲者特别提醒了一个重要的实证事实：**不用门控单元也完全能训出顶尖大模型**。除了早期的 Chinchilla（ReLU）与 GPT-3（GELU）外，NVIDIA 在 2024 年发布的 **Nemotron-4 340B**（注意：原片自动字幕将讲者口述的“three forty B”误识别为“3.5B”，幻灯片 `00:26:40` 明确印有 `Nemotron 340B (Squared ReLU)`）大胆选用了非门控的**平方 ReLU（Squared ReLU，$\phi(z) = [\max(0, z)]^2$）**，利用更强的激活稀疏性与二阶非线性同样取得了极佳性能。但纵观 2023 年以来的整个开源与闭源生态，这类非门控方案已属凤毛麟角，真正的统治者是**门控线性单元（Gated Linear Units, GLU）**。

### 2.2 门控线性单元家族（GLU / GeGLU / SwiGLU）与参数量守恒推导

为什么门控机制能持续击败普通逐元素激活？从深度学习架构直觉看（原片 [00:21:44–00:24:55](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=1304)），普通 FFN 中每个中间通道 $i$ 只经过单一线性投影 $(x W_1)_i$ 后硬套一个固定形状的一元函数 $\phi(\cdot)$；如果我们额外引入**第二条并行的线性投影支路 $x V$** 作为输入依赖的“动态调节阀门”，让两条支路做逐元素相乘，网络就获得了在特征空间中动态筛选信息、构造高阶乘性交互（Multiplicative Interaction）的能力。

沿着这一思路，把标准 ReLU FFN 的第一阶段 $\max(0, x W_1)$ 乘上线性支路 $(x V)$，就得到了 **ReGLU**；将左侧分支的激活函数依次换为 Sigmoid $\sigma(z) = \frac{1}{1 + e^{-z}}$、GELU 或 **Swish**（亦称 **SiLU**，$\text{Swish}_\beta(z) = z \cdot \sigma(\beta z)$，实践中固定取 $\beta = 1$），便构成了由 Noam Shazeer（2020，*GLU Variants Improve Transformer*）系统推广的现代门控前馈家族：

$$
\begin{aligned}
\text{FFN}_{\text{GLU}}(x; W, V, W_2) &= \big(\sigma(x W) \odot (x V)\big) W_2 \\
\text{FFN}_{\text{ReGLU}}(x; W, V, W_2) &= \big(\max(0, x W) \odot (x V)\big) W_2 \\
\text{FFN}_{\text{GeGLU}}(x; W, V, W_2) &= \big(\text{GELU}(x W) \odot (x V)\big) W_2 \\
\text{FFN}_{\text{SwiGLU}}(x; W, V, W_2) &= \big(\text{Swish}_1(x W) \odot (x V)\big) W_2
\end{aligned}
$$

其中各矩阵维度定义如下：

- $x \in \mathbb{R}^{d_{\text{model}}}$：子层输入（已经过前置 RMSNorm）的单 token 向量；
- $W \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$：门控分支投影矩阵（开源代码中常命名为 `w1` 或 `gate_proj`）；
- $V \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$：线性内容升维矩阵（开源代码中常命名为 `w3` 或 `up_proj`）；
- $W_2 \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$：降维输出投影矩阵（开源代码中常命名为 `w2` 或 `down_proj`）；
- $\text{Swish}_1(z) = z \cdot \sigma(z) = \frac{z}{1 + e^{-z}}$：PyTorch 中直接对应 `F.silu(z)`。

在现代主流模型阵营中，Google 体系（**T5 v1.1、mT5、LaMDA、Gemma 2、Gemma 3、Gemma 4**）以及微软 **Phi-3 / Phi-4** 偏爱 **GeGLU**；而 **PaLM、LLaMA 1/2/3/4、Mistral、Qwen 2.5/3、DeepSeek、OLMo 1/2/3** 等绝大多数 2023 年之后的模型则统一采用了 **SwiGLU**。

![GeGLU与SwiGLU的精确数学定义、代表模型及三分之二缩维规则](assets/Lec03-Transformer架构演进与训练细节/swiglu_geglu_formulations.png)

来源时间：[00:23:18–00:24:55](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=1398) — 读图要点：幻灯片清晰对比了 `GeGLU` 与 `SwiGLU` 的三矩阵公式（图中 $\otimes$ 表示逐元素 Hadamard 乘积 $\odot$），并列出了各自阵营的旗舰模型；请重点留意底部备注：`Note: Gated models use smaller dimensions for the d_ff by 2/3`。

为什么使用门控线性单元时，必须把中间层维度 $d_{\text{ff}}$ **缩小为原来的 $\frac{2}{3}$**？下面完整展开课堂上的**参数量与算力守恒推导**，并补充工业界至关重要的**硬件张量核心倍数对齐（Hardware Alignment）算例**。

在无偏置设定下，记模型主维度为 $d = d_{\text{model}}$：

1. **传统双矩阵非门控 FFN（取标准 $d_{\text{ff}} = 4d$）**：拥有升维矩阵 $W_1 \in \mathbb{R}^{d \times 4d}$ 与降维矩阵 $W_2 \in \mathbb{R}^{4d \times d}$。单层 FFN 的总参数量 $P_{\text{std}}$ 与处理单 token 的矩阵乘加浮点运算量 $C_{\text{std}}$ 分别为：

$$
P_{\text{std}} = d \cdot (4d) + (4d) \cdot d = 8 d^2, \qquad C_{\text{std}} = 2 \times 8 d^2 = 16 d^2 \text{ FLOPs/token}
$$

2. **三矩阵门控 FFN（记调整后的中间维度为 $d_{\text{ff}}'$）**：拥有门控矩阵 $W \in \mathbb{R}^{d \times d_{\text{ff}}'}$、升维矩阵 $V \in \mathbb{R}^{d \times d_{\text{ff}}'}$ 与降维矩阵 $W_2 \in \mathbb{R}^{d_{\text{ff}}' \times d}$ 共 **3 个同尺寸矩阵**！若仍令 $d_{\text{ff}}' = 4d$，则参数量会暴涨 $50\%$ 至 $3 \times 4d^2 = 12 d^2$，这在对比实验或固定显存预算下是不公平的。为严格保持总参数量恒等于 $8 d^2$（同时单 token 主导矩阵乘法 FLOPs 恒等于 $16 d^2$），令：

$$
P_{\text{GLU}} = 3 \cdot d \cdot d_{\text{ff}}' = 8 d^2 \quad \Longrightarrow \quad d_{\text{ff}}' = \frac{2}{3} \times (4 d) = \frac{8}{3} d \approx 2.67\, d_{\text{model}}
$$

**补充示例（工业界 Tensor Core 对齐取整推演与 PyTorch 融合实现）**：在实际工程中，$\frac{8}{3} d$ 往往除不尽，即便四舍五入成整数，也可能是对 GPU 极不友好的奇数或非 2 幂次倍数（在 NVIDIA A100/H100 上，FP16/BF16 Tensor Core 的底层矩阵分块 Tile 通常要求矩阵维度能被 `64`、`128` 甚至 `256` 整除，否则会触发边界填充浪费大量算力）。因此，LLaMA 代码库确立了经典的**向上/就近对齐 `multiple_of = 256` 公式**：

$$
d_{\text{ff}}^{\text{aligned}} = M \cdot \left\lceil \frac{\frac{8}{3} d_{\text{model}}}{M} \right\rceil \quad (\text{常见 } M \in \{64, 128, 256\})
$$

让我们拿真实的 **LLaMA-7B**（$d_{\text{model}} = 4096$，$M = 256$）亲手验算一遍：

- 理论参数守恒值：$\frac{8}{3} \times 4096 = \frac{32768}{3} \approx 10922.67$；
- 除以硬件对齐基数 $256$：$10922.67 / 256 \approx 42.6667$，向上取整得 $\lceil 42.6667 \rceil = 43$；
- 乘回基数得到最终配置：$d_{\text{ff}} = 43 \times 256 = \mathbf{11008}$！
- 核验实际膨胀倍率与参数量：$\frac{11008}{4096} = \mathbf{2.6875} \approx 2.69$；单层 SwiGLU 参数量为 $3 \times 4096 \times 11008 = 135,266,304$，与传统 $8 d^2 = 8 \times 4096^2 = 134,217,728$ 仅相差 $0.78\%$，却完美契合了 `256` 字节对齐边界！

下面给出集成“硬件倍数对齐”与“门控+升维双矩阵算子融合（Fused Gate-Up Projection）”的现代 `SwiGLUFFN` 标准实现，并追踪输入张量的维度流转：

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def compute_aligned_dff(d_model: int, multiple_of: int = 256) -> int:
    """按 8/3 * d_model 保持参数量约 8d^2，并向上对齐到 multiple_of 的整数倍"""
    raw_dff = (8 * d_model) / 3
    return multiple_of * math.ceil(raw_dff / multiple_of)

class SwiGLUFFN(nn.Module):
    """现代无偏置 SwiGLU 前馈网络（含 Gate+Up 输入矩阵横向融合优化）"""
    def __init__(self, d_model: int, d_ff: int | None = None, multiple_of: int = 256):
        super().__init__()
        self.d_ff = d_ff if d_ff is not None else compute_aligned_dff(d_model, multiple_of)
        # 系统优化：将 W (d -> d_ff) 与 V (d -> d_ff) 拼接为单次大矩阵乘 (d -> 2*d_ff)，提升算术强度
        self.gate_up_proj = nn.Linear(d_model, 2 * self.d_ff, bias=False)
        self.down_proj = nn.Linear(self.d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. 输入 x: [B, L, d_model] -> 单次 GEMM 得到 [B, L, 2 * d_ff]
        gate_and_up = self.gate_up_proj(x)
        # 2. 沿最后一维均分为门控分支 xW 与内容分支 xV: 各为 [B, L, d_ff]
        gate, up = gate_and_up.chunk(2, dim=-1)
        # 3. Swish_1(gate) * up 逐元素门控，再经 W2 降维回 [B, L, d_model]
        return self.down_proj(F.silu(gate) * up)

# 状态追踪核验：d_model=4096 -> d_ff=11008
ffn = SwiGLUFFN(d_model=4096, multiple_of=256)
assert ffn.d_ff == 11008
x_in = torch.randn(2, 16, 4096)
x_out = ffn(x_in)  # 输出形状严格还原为 [2, 16, 4096]
```

在严格执行了 $\frac{2}{3}$ 缩维（使所有对比模型保持完全相同的 `223M` 参数量与 `11.1T` 浮点运算量）后，门控机制究竟能带来多大收益？Shazeer（2020）带标准差误差棒的多次独立训练，以及 Narang 等人（2021）的大规模横向评测（见下图）给出了高度一致的铁证：

![Narang等人在同参数同算力约束下对12种FFN激活变体的实证评测](assets/Lec03-Transformer架构演进与训练细节/glu_variants_ablation_table.png)

来源时间：[00:25:45–00:26:35](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=1545) — 读图要点：全表 12 行模型严格锁定 `223M` 参数与 `11.1T` 运算量。非门控组中 `Vanilla (ReLU)` 与 `GeLU` 的最终预训练损失 `Final loss` 同为 `1.838`；而一旦切入带 `GLU` 后缀的门控变体，预训练损失立刻出现断崖式下降——`GLU` 降至 `1.814`，`ReGLU` 降至 `1.803`，`LiGLU` 降至 `1.798`，`GeGLU` 降至 **`1.792`**，`SwiGLU` 更以 **`1.789`** 创下全场最低预训练损失，同时训练步速（`3.53`–`3.55` steps/s）与基线（`3.50` steps/s）几乎完全持平！

> [!important] SwiGLU / GeGLU 的核心工程价值：“零额外算力税”的免费性能红利
> 经过 $d_{\text{ff}} = \frac{8}{3} d_{\text{model}}$ 缩维与 `gate_up_proj` 矩阵融合后，SwiGLU 与 GeGLU 在参数量、总 FLOPs 和实际 GPU 吞吐率上与传统 $4d$ ReLU/GELU FFN 几乎等价，却能在预训练交叉熵损失与下游任务上带来跨规模稳定复现的收益；至于 SwiGLU 与 GeGLU 两者之间，性能处于统计误差范围内并列第一，任选其一皆为安全最优解。

### 2.3 串行块与并行块（Parallel Layers）的系统与深度博弈

观察完 FFN 内部结构后，讲者讨论了一个曾风靡一时、如今却大面积退潮的块级拓扑改造——**并行化 Transformer 块（Parallel Layers）**（原片 [00:27:15–00:29:25](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=1635)）。

在标准**串行（Serial）**块中，系统必须先算完自注意力并加回残差流，再对更新后的残差流做第二次归一化并计算 FFN：

$$
y_{\text{serial}} = x + \text{MLP}\!\Big(\text{Norm}_2\big(x + \text{Attention}(\text{Norm}_1(x))\big)\Big)
$$

2021 年，开源项目 **GPT-J**（Wang & Komatsuzaki, 2021）从系统加速角度提出：既然注意力和 MLP 都要读残差流，何不让它们**共享同一个输入归一化状态 $\text{Norm}(x)$，并行计算后再一次性汇总加回残差流**？随后 **GPT-NeoX、PaLM（540B）、Falcon-2 11B** 以及前 Transformer 作者创立的 **Cohere（Command R+、Command A）** 相继采纳了这一并行公式：

$$
y_{\text{parallel}} = x + \text{MLP}\big(\text{Norm}(x)\big) + \text{Attention}\big(\text{Norm}(x)\big)
$$

![PaLM技术报告中的串行与并行Transformer块公式及融合加速分析](assets/Lec03-Transformer架构演进与训练细节/parallel_vs_serial_blocks.png)

来源时间：[00:27:45–00:29:20](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=1665) — 读图要点：框内引自 PaLM 论文原文——通过共享 `LayerNorm(x)`，注意力输入的 $Q, K, V$ 投影与 SwiGLU 的门控/升维投影可以**横向拼成一个超大矩阵乘法**一次性算完，在大规模张量并行时还能把每层的跨卡 All-Reduce 同步通信从 2 次合并为 1 次，从而在 PaLM 上实现了**约 15% 的训练吞吐提速**。

然而，为什么除 Cohere 等极少数团队外，2024–2026 年的绝大多数主流模型（包括 Google 自家后续的 **Gemma 2/3/4**，以及 **LLaMA 1–4、Qwen 2.5–3.5、DeepSeek**）都放弃了并行层、重新回归串行层？课堂讨论揭示了两层深层原因：

1. **损失了一半的层内复合顺序深度（Effective Composition Depth）**：在串行块中，第 $l$ 层的 FFN 能够**立刻消费并非线性加工同一层注意力刚刚汇聚来的跨上下文信息**（实现“先跨词路由检索 → 当层立刻用 MLP 推理转换”的两步函数复合）；而在并行块中，第 $l$ 层的 FFN 只能看到未经当层注意力更新的旧表示 $x$，注意力提取的信息必须等到第 $l+1$ 层才能被 FFN 处理。PaLM 论文自己也在 8B 规模消融中观察到了并行层的轻微质量退化（只是外推认为 540B 规模下可忽略），而后续连 Google 自己的 Gemma 系列也撤回了该设计，侧面印证了表达力损耗真实存在；
2. **现代系统优化抹平了串行开销**：随着 FlashAttention、算子编译融合以及异步通信重叠（Communication-Computation Overlap）的成熟，串行块的硬件利用率已高度饱和，牺牲复合深度的 15% 早期红利已不再划算。

### 自测

某团队准备训练一个隐藏维度 $d_{\text{model}} = 5120$ 的稠密大模型（对标 Qwen 2.5-14B / Qwen 3.5-27B 量级的主维度），计划采用无偏置 **SwiGLU** 前馈网络，并要求 $d_{\text{ff}}$ 严格按“参数量匹配传统 $4d$ 双矩阵 FFN，随后向上取整至 `multiple_of = 256` 的整数倍”规则确定：

1. 请计算该模型对齐后的 $d_{\text{ff}}$ 精确数值、实际膨胀比 $d_{\text{ff}} / d_{\text{model}}$（保留两位小数），以及单层 SwiGLU 的精确参数量；若某实习生忘记做 $\frac{2}{3}$ 缩维，直接将 $d_{\text{ff}} = 4 \times 5120 = 20480$ 代入三矩阵 SwiGLU，40 层模型的 FFN 总参数量会多膨胀出多少亿（$10^9$）参数？
2. 若将该层从串行块改为并行块（假设使用标准多头注意力 MHA，$W_Q, W_K, W_V, W_O \in \mathbb{R}^{5120 \times 5120}$），请写出输入端经单次 `RMSNorm(x)` 后**最大程度融合后的单个输入投影矩阵 $W_{\text{fused\_in}}$ 的精确形状**，并指出该融合矩阵包含哪几个子投影？

### 参考解答

1. **$d_{\text{ff}}$ 硬件对齐与参数膨胀核算**：
   - **理论守恒值**：$d_{\text{ff}}^{\text{raw}} = \frac{8}{3} \times 5120 = \frac{40960}{3} \approx 13653.33$；
   - **向上对齐 256 倍数**：$\lceil 13653.33 / 256 \rceil = \lceil 53.3333 \rceil = 54$，故对齐后 $d_{\text{ff}} = 54 \times 256 = \mathbf{13824}$；
   - **实际膨胀比**：$13824 / 5120 = \mathbf{2.70}$；
   - **单层 SwiGLU 参数量**：$P_{\text{correct}} = 3 \times d_{\text{model}} \times d_{\text{ff}} = 3 \times 5120 \times 13824 = \mathbf{212,336,640}$（约 $0.2123\text{B}$）；
   - **忘做缩维的错误参数量**：若误取 $d_{\text{ff}} = 20480$，单层参数量变为 $3 \times 5120 \times 20480 = 314,572,800$。跨 40 层累计多膨胀的参数量为：
     $$
     \Delta P_{40} = 40 \times (314,572,800 - 212,336,640) = 40 \times 102,236,160 = \mathbf{4,089,446,400} \approx \mathbf{4.09\text{B（40.9 亿参数）}}
     $$
   - **常见错解诊断**：① 用四舍五入 `round(53.33)=53` 得到 `13568`（若代码规定 `ceil` 向上取整则为 `54 * 256 = 13824`，务必核对框架中的取整约定，例如 LLaMA 官方实现采用 `(int(2 * 4 * d / 3) + M - 1) // M * M` 向上取整）；② 算错矩阵个数，漏算门控矩阵 $W$ 把三矩阵当成两矩阵。

2. **并行块输入端最大融合矩阵形状**：
   - 在并行块 $y = x + \text{MLP}(\text{RMSNorm}(x)) + \text{Attn}(\text{RMSNorm}(x))$ 中，归一化后的激活 $h = \text{RMSNorm}(x) \in \mathbb{R}^{B \times L \times 5120}$ 同时作为注意力 $Q, K, V$ 投影（各为 $5120 \to 5120$）和 SwiGLU 门控 $W$、升维 $V$ 投影（各为 $5120 \to 13824$）的共同左乘输入！
   - 因此，这 **5 个线性投影**（$W_Q, W_K, W_V, W_{\text{gate}}, W_{\text{up}}$）可以沿输出列维度直接拼接为一个单一大矩阵 $W_{\text{fused\_in}}$，其输出列总宽度为 $3 \times 5120 + 2 \times 13824 = 15360 + 27648 = \mathbf{43008}$，即融合矩阵形状为 **`[5120, 43008]`**（注意：注意力的输出投影 $W_O$ 与 FFN 的降维投影 $W_{\text{down}}$ 分别依赖 Softmax 与 SiLU 非线性之后的结果，不能并入输入融合矩阵）。

### 本章小结

- **适用准则**：现代大模型前馈子层应默认采用无偏置 **SwiGLU**（或 **GeGLU**）配 **串行块（Serial Block）**，按 $d_{\text{ff}} \approx \frac{8}{3} d_{\text{model}}$ 缩维并对齐 `128` 或 `256` 硬件倍数，实现时将门控与升维两个同输入矩阵合并为单个 `2 * d_ff` 线性层以最大化 GEMM 算术强度。
- **失效与边界**：并行块虽能通过输入大融合与单次 All-Reduce 带来 10%–15% 的分布式吞吐收益，但会削弱单层内“注意力汇聚 → MLP 即时推理”的串行复合深度，在中小规模或强推理场景下易造成表达力折损。

---

## 第三章 位置编码演进：从正余弦、ALiBi 到 RoPE 旋转位置编码

与归一化、SwiGLU 早在 2020–2022 年就初现端倪不同，位置编码领域在 2023 年之后经历了一场几乎一统天下的剧变——由中国研究者苏剑林（Su et al., 2021, *RoFormer*）在博客与论文中提出的**旋转位置编码（Rotary Position Embedding, RoPE）**，经开源模型 GPT-J 与 PaLM、LLaMA 采纳后，迅速成为 2024–2026 年几乎所有大语言模型的绝对标配（原片 [00:31:03–00:38:55](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=1863)）。

### 3.1 为什么自注意力需要位置编码与早期方案的局限

为什么要费尽心思设计位置编码？因为纯粹的缩放点积注意力本质上是基于集合的内积运算：对于任意输入词序列，如果不注入位置信号且不加因果掩码，将输入 token 的排列顺序任意打乱（例如把“狗咬人”置换成“人咬狗”），每个 token 计算出的注意力输出向量集合完全不变，仅跟随输入做相同顺序置换（数学上称为**排列等变性，Permutation Equivariance**）。尽管解码器中的下三角因果掩码（Causal Mask）打破了左右对称性、能通过前缀长度隐式泄露微弱的顺序线索，但模型依然缺乏精细度量两个词之间“究竟相隔几个词还是几千个词”的标尺。

怎样的位置编码才是语言建模最理想的形式？讲者从第一性原理出发立下了一条核心公理：**注意力相关性应当只关心两个词之间的相对距离，而对它们在整篇文档中的绝对偏移保持不变**。无论词组 `"a"` 和 `"apple"` 出现在文档开头的第 $(0, 1)$ 号位置，还是出现在第 $(1000, 1001)$ 号位置，它们之间的局部语法依赖都应当完全一致。

将这一直觉写成严格的数学目标：我们希望找到一个将“词语义向量 $x$ 与绝对位置索引 $i$”映射为查询/键向量的编码函数 $f(x, i) \in \mathbb{R}^{d_k}$，使得任意两个位置 $(i, j)$ 上的向量**标准内积**严格退化为仅依赖词本身 $(x, y)$ 与**相对位置差 $(i - j)$** 的函数 $g$：

$$
\big\langle f_q(x, i),\, f_k(y, j) \big\rangle = g(x, y, i - j)
$$

其中 $x, y \in \mathbb{R}^{d_{\text{model}}}$ 为位置无关的语义输入向量，$i, j \in \{0, 1, \dots, L-1\}$ 为序列中的绝对位置索引。用这把尺子逐一检验 RoPE 之前的三代主流方案，会发现它们**无一能够同时满足“纯内积分解”与“纯粹相对位置依赖”**（见下图）：

1. **正余弦位置编码（Sinusoidal，原始 Transformer）**：在输入端做加法 $\text{Embed}(x, i) = v_x + \text{PE}_i$。虽然正余弦函数本身满足三角和差恒等式 $\text{PE}_{i+k} = M_k \text{PE}_i$，但经过线性投影 $W_Q, W_K$ 再求内积时，加法会展开成 **4 个交叉项**：

$$
\big\langle (v_x + \text{PE}_i) W_Q,\, (v_y + \text{PE}_j) W_K \big\rangle = \langle v_x W_Q, v_y W_K \rangle + \underbrace{\langle v_x W_Q, \text{PE}_j W_K \rangle + \langle \text{PE}_i W_Q, v_y W_K \rangle}_{\text{直接暴露绝对位置 } i, j \text{ 的非相对交叉污染项！}} + \langle \text{PE}_i W_Q, \text{PE}_j W_K \rangle
$$

中间两个语义与位置耦合的交叉项直接依赖绝对位置 $i$ 和 $j$，破坏了平移不变性，也是正余弦编码在超出训练长度时迅速退化的根源之一；
2. **可学习绝对位置嵌入（Learned Absolute，GPT-1/2/3、OPT）**：为每个绝对位置 $i$ 训练一个独立参数向量 $u_i$ 并相加 $\text{Embed}(x, i) = v_x + u_i$。除了同样存在绝对交叉项外，一旦推理长度超过预设最大长度 $L_{\max}$（如 GPT-2 的 `1024`），位置 $L_{\max} + 1$ 连对应的参数向量 $u_{L_{\max}+1}$ 都不存在，硬性丧失外推能力；
3. **注意力矩阵加性相对偏置（Relative Bias / ALiBi，T5、Gopher、Chinchilla、BLOOM、Baichuan 2-13B）**：放弃在词向量上加位置，改为直接在注意力分数矩阵 $Q K^T / \sqrt{d_k}$ 上加上一个依赖距离 $(i - j)$ 的标量偏置项（如 T5 的分桶可学习偏置，或 **ALiBi** 按头分配固定斜率 $m_h$ 直接减去线性距离惩罚 $-m_h |i - j|$；或早期如图中所示在键端加入位置特定向量 $a_{ij}^K$）：

$$
e_{ij} = \frac{(x_i W_Q)(x_j W_K)^T}{\sqrt{d_k}} + b_{i - j} \qquad \text{或} \qquad e_{ij} = \frac{x_i W_Q (x_j W_K + a_{ij}^K)^T}{\sqrt{d_k}}
$$

这类方法确实消除了绝对位置依赖，但破坏了注意力分数作为两个独立单位置向量**纯欧氏内积 $\langle \tilde{q}_i, \tilde{k}_j \rangle$** 的代数结构（不仅难以直接套用基于内积核分解的线性注意力优化，而且实证上固定单调衰减的 ALiBi 在超长上下文细粒度远距精确检索任务上表现弱于多频旋转编码）。

![RoPE的相对位置内积公理及既有三类位置编码方案的缺陷剖析](assets/Lec03-Transformer架构演进与训练细节/rope_relative_inner_product_goal.png)

来源时间：[00:33:00–00:34:15](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=1980) — 读图要点：幻灯片顶部公式 $\langle f(x, i), f(y, j) \rangle = g(x, y, i-j)$ 定义了理想相对位置嵌入的公理；下方三条子弹点一针见血地指出：`Sine` 含有破坏相对性的交叉项，`Absolute` 显然不具备相对性，而 `Relative embeddings`（在注意力计算内部加 $a_{ij}^K$ 或偏置）不再是一个纯粹的双向量内积（`is not an inner product`）。

### 3.2 RoPE 复平面旋转推导与相对距离内积不变性

怎样才能既不产生加法交叉项、又保持纯正的向量内积结构，还能让内积严格只依赖相对距离 $(i - j)$？

Hashimoto 教授在课堂上给出了一个极其优雅的几何洞察（原片 [00:34:18–00:35:58](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=2058)）：**在欧氏空间中，两个向量的内积等于它们的模长乘积再乘以夹角余弦 $\|u\|\|v\|\cos(\Delta \phi)$；如果我们不对向量做加法，而是按词所处的位置索引 $m$ 将向量原地旋转 $m\theta$ 角度——旋转绝不改变向量模长，且两个向量同时平移 $k$ 个位置等价于在平面上同步刚体旋转 $k\theta$ 角，它们之间的相对夹角分毫不差！**

> [!quote] 课堂经典算例还原（00:34:52–00:35:55，修正字幕同音误识）
> **讲者（Tatsunori Hashimoto）**：让我们看一个最简单的二维例子（注意：原片自动字幕将英文词 `"know"` 同音误译成了中文“不/no”，幻灯片原文对比的是两个英文短语 **`"we know that"`** 与 **`"of course we know"`**）：
> - 在第一句话 **`"we know that"`** 中，`"we"` 出现在位置 `0`，所以我旋转它 `0` 个单位角度（完全不动）；`"know"` 出现在位置 `1`，我将它旋转 `1` 个单位角度 $\theta$。
> - 现在换成第二句话 **`"of course we know"`**：`"we"` 和 `"know"` 依然紧挨在一起，但绝对位置整体向右偏移了 2 格（`"of"` 是 `0`，`"course"` 是 `1`，`"we"` 到了位置 `2`，`"know"` 到了位置 `3`）。于是我将 `"we"` 旋转 `2` 个单位角度 $2\theta$，将 `"know"` 旋转 `3` 个单位角度 $3\theta$。看到发生了什么吗？**这两个向量之间的相对夹角依然严格相差 `1` 个单位角度！** 因此无论它们平移到序列哪个角落，每次求内积得到的结果都对绝对位置完全免疫！

![补充示意图：RoPE 二维复平面旋转几何直觉与相对夹角不变性](assets/Lec03-Transformer架构演进与训练细节/supp_rope_2d_geometry.svg)

现在我们将这一二维几何直觉转化为严谨的代数证明。设二维平面上的语义投影向量（已经过线性变换 $q = W_q x_m \in \mathbb{R}^2$，$k = W_k x_n \in \mathbb{R}^2$）分别为 $q = [q^{(1)}, q^{(2)}]^T$ 与 $k = [k^{(1)}, k^{(2)}]^T$，预设基础角频率为常数 $\theta \in \mathbb{R}$。

**推导路径一（二维正交旋转矩阵法）**：在位置 $m$ 处对 $q$ 逆时针旋转角度 $m\theta$，等价于左乘二维标准正交旋转矩阵 $R(m\theta)$：

$$
f_q(x_m, m) = R(m\theta) q = \begin{pmatrix} \cos(m\theta) & -\sin(m\theta) \\ \sin(m\theta) & \cos(m\theta) \end{pmatrix} \begin{pmatrix} q^{(1)} \\ q^{(2)} \end{pmatrix}, \qquad f_k(x_n, n) = R(n\theta) k
$$

旋转矩阵族 $\{R(\alpha)\}_{\alpha \in \mathbb{R}}$ 满足两条核心群性质：① **正交保范性** $R(\alpha)^T = R(\alpha)^{-1} = R(-\alpha)$ 且 $\det R(\alpha) = 1$；② **角度可加性**（由三角和差角公式直接导出）$R(\alpha) R(\beta) = R(\alpha + \beta)$。据此计算位置 $m$ 的查询与位置 $n$ 的键的注意力点积：

$$
\begin{aligned}
\big\langle f_q(x_m, m),\, f_k(x_n, n) \big\rangle &= \big(R(m\theta) q\big)^T \big(R(n\theta) k\big) \\
&= q^T R(m\theta)^T R(n\theta) k \\
&= q^T R(-m\theta) R(n\theta) k \\
&= q^T R\big((n - m)\theta\big) k
\end{aligned}
$$

结果中单独的 $m$ 与 $n$ 彻底抵消，只剩下相对位置差 $(n - m)$！

**推导路径二（复数域欧拉公式法——苏剑林原论文视角，补充推导）**：将二维实向量 $q = [q^{(1)}, q^{(2)}]^T$ 等同于复平面上的复数 $\tilde{q} = q^{(1)} + i q^{(2)} \in \mathbb{C}$（其中 $i = \sqrt{-1}$）。利用欧拉公式 $e^{i m\theta} = \cos(m\theta) + i\sin(m\theta)$，平面旋转 $m\theta$ 角就是乘以单位模长复数 $e^{i m\theta}$。而两个二维实向量的欧氏内积恒等于对应复数共轭乘积的实部 $\langle u, v \rangle = \text{Re}[\tilde{u} \cdot \tilde{v}^*]$，故一行即可得证：

$$
\big\langle f_q(x_m, m),\, f_k(x_n, n) \big\rangle = \text{Re}\!\left[\left(\tilde{q} e^{i m\theta}\right) \left(\tilde{k} e^{i n\theta}\right)^*\right] = \text{Re}\!\left[\tilde{q} \tilde{k}^* e^{i(m - n)\theta}\right] = g(x_m, x_n, m - n)
$$

**具体数值手算核验（补充示例）**：取二维初始向量 $q(\text{"we"}) = [1, 0]^T$，$k(\text{"know"}) = [1, 1]^T$，旋转步长角 $\theta = \frac{\pi}{6}$（$30^\circ$，$\cos 30^\circ = \frac{\sqrt{3}}{2} \approx 0.8660$，$\sin 30^\circ = 0.5$）：

- **情形 A（句首 $m = 0, n = 1$）**：
  - $q_0' = R(0^\circ)[1, 0]^T = [1, 0]^T$；
  - $k_1' = R(30^\circ)[1, 1]^T = [\cos 30^\circ - \sin 30^\circ,\; \sin 30^\circ + \cos 30^\circ]^T = [\frac{\sqrt{3}-1}{2},\; \frac{\sqrt{3}+1}{2}]^T \approx [0.3660, 1.3660]^T$；
  - 注意力点积：$(q_0')^T k_1' = 1 \times 0.3660 + 0 \times 1.3660 = \mathbf{0.3660}$。
- **情形 B（句中平移 +2 格，$m = 2, n = 3$，即旋转 $60^\circ$ 与 $90^\circ$）**：
  - $q_2' = R(60^\circ)[1, 0]^T = [\cos 60^\circ, \sin 60^\circ]^T = [0.5,\; \frac{\sqrt{3}}{2}]^T \approx [0.5000, 0.8660]^T$；
  - $k_3' = R(90^\circ)[1, 1]^T = [\cos 90^\circ - \sin 90^\circ,\; \sin 90^\circ + \cos 90^\circ]^T = [-1.0000, 1.0000]^T$；
  - 注意力点积：$(q_2')^T k_3' = 0.5 \times (-1.0) + \frac{\sqrt{3}}{2} \times 1.0 = \frac{\sqrt{3}-1}{2} \approx \mathbf{0.3660}$！
- **核验结论**：尽管两个向量在平面上的坐标已经面目全非（$q$ 从 $[1, 0]$ 变到 $[0.5, 0.866]$，$k$ 从 $[0.366, 1.366]$ 变到 $[-1, 1]$），它们的内积在小数点后任意位都严丝合缝地恒等于 $\frac{\sqrt{3}-1}{2}$！

### 3.3 高维分块旋转、多尺度频率与 Gemma 4 P-RoPE 新变体

二维平面旋转只有顺时针和逆时针唯一自由度，但在实际注意力头的 $d_k$ 维空间（如 $d_k = 128$）中，正交旋转群 $SO(d_k)$ 有无穷多种旋转轴组合，该如何推广？

RoPE 采取了最简洁且计算开销最低的分治策略（原片 [00:36:00–00:38:50](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=2160)）：假定单头维度 $d_k$ 为偶数，直接**将 $d_k$ 个坐标两两配对拆分成 $d_k / 2$ 个相互正交的二维子平面**，对第 $j$ 对二维子块（$j \in \{0, 1, \dots, d_k/2 - 1\}$）独立施加角频率为 $\theta_j$ 的二维旋转！写成全局矩阵形式，位置 $m$ 处的旋转算子就是一个高度稀疏的 **$2 \times 2$ 分块对角正交矩阵** $R_{\Theta, m}^{d_k} \in \mathbb{R}^{d_k \times d_k}$：

$$
R_{\Theta, m}^{d_k} = \begin{pmatrix}
\cos m\theta_0 & -\sin m\theta_0 & 0 & 0 & \cdots & 0 & 0 \\
\sin m\theta_0 & \cos m\theta_0 & 0 & 0 & \cdots & 0 & 0 \\
0 & 0 & \cos m\theta_1 & -\sin m\theta_1 & \cdots & 0 & 0 \\
0 & 0 & \sin m\theta_1 & \cos m\theta_1 & \cdots & 0 & 0 \\
\vdots & \vdots & \vdots & \vdots & \ddots & \vdots & \vdots \\
0 & 0 & 0 & 0 & \cdots & \cos m\theta_{d_k/2-1} & -\sin m\theta_{d_k/2-1} \\
0 & 0 & 0 & 0 & \cdots & \sin m\theta_{d_k/2-1} & \cos m\theta_{d_k/2-1}
\end{pmatrix}
$$

其中各子块频率序列 $\{\theta_j\}$ 沿用了与正余弦编码相同的几何级数多尺度设计：

$$
\theta_j = \Theta_{\text{base}}^{-2j / d_k}, \qquad j \in \left\{0, 1, \dots, \frac{d_k}{2} - 1\right\}
$$

- $\Theta_{\text{base}}$：基础波长底数（原论文与 LLaMA 1/2 取 $\Theta_{\text{base}} = 10,000$；现代长上下文模型如 LLaMA 3、OLMo 3、Qwen 2.5/3 常将其调高至 $5 \times 10^5$ 至 $10^6$ 以延展低频波长）；
- **高频子块（小索引 $j \to 0$，$\theta_0 = 1$ 弧度/token）**：指针每前进 1 个 token 就大幅转动约 $57.3^\circ$，对“两个词是否紧邻、先后次序如何”极其敏感；
- **低频子块（大索引 $j \to d_k/2 - 1$，$\theta_{d_k/2-1} \approx \Theta_{\text{base}}^{-1}$）**：指针每前进 1 个 token 仅微移万分之一弧度，负责在数千乃至数万 token 跨度上维持平滑单调的远距相对位置感知。

由于分块对角矩阵的转置乘积等于各 $2 \times 2$ 对角块分别相乘：$(R_{\Theta, m}^{d_k})^T R_{\Theta, n}^{d_k} = R_{\Theta, n - m}^{d_k}$，高维点积依然严格等于各二维子平面相对旋转内积之和 $\sum_{j=0}^{d_k/2-1} (q^{[2j:2j+2]})^T R((n-m)\theta_j) k^{[2j:2j+2]}$，完美保留了无交叉项的相对距离内积性质！

在课堂讲授该页时，Hashimoto 教授还专门补充了讲座当周刚刚发布的 **Gemma 4** 引入的轻量化变体——**比例化旋转位置编码（Proportional RoPE, P-RoPE）**（见下图右侧插图）：既然低频维度的指针几乎转不动，或者为了给模型留出完全不受位置周期性波动干扰的“纯语义通道”，Gemma 4 在全局注意力层中**只对注意力头前一部分比例（如前 25% 维度）的坐标对施加 RoPE 旋转**，其余 75% 的坐标保持原样不旋转！

![高维分块二维旋转示意图与Gemma 4局部维度旋转变体P-RoPE](assets/Lec03-Transformer架构演进与训练细节/rope_high_dim_and_prope.png)

来源时间：[00:36:05–00:37:30](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=2165) — 读图要点：左侧主图（引自 Su et al., 2021）展示了将 Query/Key 向量拆为 $(x_1, x_2)$ 等多组二维色块、按位置 $m$ 与不同频率 $\theta_j$ 分别旋转编码的过程；右侧小图展示了 `Gemma 4 alternative`（P-RoPE）：对原查询向量仅旋转前几对坐标（紫色斜纹标注 `some positional information`），后半段坐标完全不旋转（标注 `only semantic information`）。

在实际编写 PyTorch 代码实现 RoPE 时，有**两条关乎正确性与性能的底层铁律**（见下图课堂代码页）：

1. **绝不能显式构造 $d_k \times d_k$ 稠密旋转矩阵做矩阵乘法！** 因为 $R_{\Theta, m}^{d_k}$ 每一行只有 2 个非零元，用稠密矩阵乘会白白浪费 $\mathcal{O}(d_k^2)$ 算力。利用初等代数拆解二维旋转 $\begin{pmatrix} x_1 \cos\alpha - x_2 \sin\alpha \\ x_2 \cos\alpha + x_1 \sin\alpha \end{pmatrix} = \begin{pmatrix} x_1 \\ x_2 \end{pmatrix} \odot \begin{pmatrix} \cos\alpha \\ \cos\alpha \end{pmatrix} + \begin{pmatrix} -x_2 \\ x_1 \end{pmatrix} \odot \begin{pmatrix} \sin\alpha \\ \sin\alpha \end{pmatrix}$，只需两次 $\mathcal{O}(d_k)$ 的逐元素乘法与一次加减即可完成；
2. **必须在每一层自注意力内部对 $Q$ 和 $K$ 重复施加 RoPE（且不对 $V$ 施加）！** 如果只在网络最底层的词嵌入处旋转一次，经过第一层注意力的加权求和与 FFN 稠密矩阵混合后，正交旋转结构就会被彻底打碎，第 2 层以上的注意力将重新失去相对位置内积不变性。

![课堂展示的HuggingFace风格注意力层RoPE注入代码实现](assets/Lec03-Transformer架构演进与训练细节/rope_pytorch_implementation.png)

来源时间：[00:38:05–00:38:50](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=2285) — 读图要点：代码中先通过 `q_proj, k_proj, v_proj` 计算线性投影并 `view` + `transpose(1, 2)` 重塑为多头形状（注意 `key_states` 和 `value_states` 使用了支持 GQA 的 `num_key_value_heads`），随后根据 `position_ids` 生成余弦与正弦表，调用 `apply_rotary_pos_emb(query_states, key_states, cos, sin)` **仅旋转 `query_states` 和 `key_states`**，`value_states` 全程不参与旋转；底部黑体强调必须在**每一次注意力运算处（at each attention operation）**执行该旋转。

下面给出可直接独立运行、不构造稠密矩阵的高效 PyTorch `RoPE` 实现（采用与课堂讲义矩阵完全一致的相邻奇偶配对方式 $(x_{2j}, x_{2j+1})$），并用 3.2 节的手算算例做精确状态验证：

```python
import torch

def apply_rope_interleaved(x: torch.Tensor, position_ids: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """
    对形状为 [B, H, L, d_k] 的 Q 或 K 张量施加相邻奇偶配对的 RoPE 旋转（O(d_k) 逐元素实现）。
    """
    d_k = x.shape[-1]
    assert d_k % 2 == 0, "单头维度 d_k 必须为偶数"
    # 1. 计算 d_k/2 个多尺度角频率: theta_j = base^(-2j / d_k), 形状 [d_k // 2]
    j = torch.arange(0, d_k, 2, device=x.device, dtype=torch.float32)
    inv_freq = 1.0 / (base ** (j / d_k))
    # 2. 外积生成每个位置 m 的旋转角 m * theta_j: [B, L, d_k // 2] -> 扩维至 [B, 1, L, d_k // 2]
    angles = position_ids.float().unsqueeze(-1) * inv_freq  # [B, L, d_k // 2]
    cos = torch.cos(angles).unsqueeze(1)
    sin = torch.sin(angles).unsqueeze(1)
    # 3. 拆分相邻偶坐标 x_even 与奇坐标 x_odd: 各为 [B, H, L, d_k // 2]
    x_fp32 = x.float()
    x_even = x_fp32[..., 0::2]
    x_odd = x_fp32[..., 1::2]
    # 4. 二维旋转公式: x'_even = x_even * cos - x_odd * sin, x'_odd = x_even * sin + x_odd * cos
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    # 5. 交错拼回原形状 [B, H, L, d_k]
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2).to(x.dtype)

# 用具体数值输入验证平移不变性：d_k=4, 位置 (10, 13) 与平移 +500 后的位置 (510, 513)
q_raw = torch.tensor([[[[1.2, -0.5, 0.8, 2.1]]]])  # [B=1, H=1, L=1, d_k=4]
k_raw = torch.tensor([[[[-0.7, 1.5, 1.1, -0.4]]]])
dot_a = (apply_rope_interleaved(q_raw, torch.tensor([[10]])) *
         apply_rope_interleaved(k_raw, torch.tensor([[13]]))).sum()
dot_b = (apply_rope_interleaved(q_raw, torch.tensor([[510]])) *
         apply_rope_interleaved(k_raw, torch.tensor([[513]]))).sum()
assert torch.allclose(dot_a, dot_b, atol=1e-5)  # 相对距离同为 3，内积完全恒等！
```

> [!warning] 实现踩坑与边界警示：① 两种坐标配对约定不可混用 ② RoPE 不能直接无限外推
> 1. **相邻配对 vs 前后半切分（Half-split）**：苏剑林原论文与上方代码将相邻坐标 $(x_{2j}, x_{2j+1})$ 配成一对；而 HuggingFace `LlamaRotaryEmbedding` 为简化向量化切片，将向量切成前半段与后半段，把 $(x_j, x_{j + d_k/2})$ 配成一对（对应 `rotate_half(x) = cat([-x2, x1])`）。两种写法在数学上仅差一次置换矩阵（吸收进可学习权重 $W_Q, W_K$ 后表达力完全等价），但**加载开源预训练权重时必须与该模型训练时的配对约定严格对齐**，否则注意力分数将彻底错乱！
> 2. **公式无界不等于零样本无限外推**：虽然任何整数 $m > L_{\text{train}}$ 都能代入 $\cos(m\theta_j)$ 算出数值，但超出预训练最大长度后，低频子块会转入模型从未见过的相位角区间，导致注意力分数分布漂移崩溃。工程上扩展上下文窗口时，必须结合增大 $\Theta_{\text{base}}$（ABF）、位置插值（PI）、NTK-aware 缩放或 **YaRN** 等后处理/续训技术。

### 自测

考虑单头维度 $d_k = 4$ 的注意力头，采用标准 RoPE（相邻配对：第 0 对为 $(x_0, x_1)$，频率 $\theta_0 = 1.0$；第 1 对为 $(x_2, x_3)$，频率 $\theta_1 = 0.01$）或 Gemma 4 的 **50% P-RoPE**（仅对前 50% 维度即第 0 对 $(x_0, x_1)$ 施加频率 $\theta_0 = 1.0$ 的旋转，后 50% 维度 $(x_2, x_3)$ 完全不旋转）：

1. **P-RoPE 相对位置不变性检验**：在 50% P-RoPE 下，位置 $m$ 的查询 $q = [q_0, q_1, q_2, q_3]^T$ 与位置 $n$ 的键 $k = [k_0, k_1, k_2, k_3]^T$ 编码后的注意力点积 $\langle f_q^{\text{P-RoPE}}(q, m),\, f_k^{\text{P-RoPE}}(k, n) \rangle$ 是否依然严格满足仅依赖相对距离 $(n - m)$ 的公理 $\langle f_q, f_k \rangle = g(q, k, n - m)$？请写出展开表达式加以证明。
2. **误将 RoPE 同时施加在 Value 向量 $V$ 上的后果诊断**：某同学在复现注意力层时，误写了 `v = apply_rope(v, pos_ids)`，即把 Value 向量也按绝对位置 $n$ 旋转了 $R(n\theta) v_n$。请分析当整句话向右平移 $c$ 个位置（所有位置加上常数 $c$）时，注意力加权输出 $o_{m+c} = \sum_n \alpha_{m+c, n+c} \tilde{v}_{n+c}$ 会发生什么变化？这为什么会破坏残差流中的语义表示？

### 参考解答

1. **P-RoPE 的相对位置不变性证明**：
   - 在 50% P-RoPE 下，编码算子等价于分块对角正交矩阵 $\tilde{R}(m) = \text{diag}\big(R(m\theta_0),\, I_2\big)$，其中后半块的 $I_2 = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}$ 恰可视为角频率 $\theta_1 = 0$ 的零频旋转矩阵 $R(m \cdot 0)$！
   - 将点积按前后两块拆开求和：
     $$
     \big\langle \tilde{R}(m) q,\, \tilde{R}(n) k \big\rangle = \begin{pmatrix} q_0 \\ q_1 \end{pmatrix}^T R\big((n - m)\theta_0\big) \begin{pmatrix} k_0 \\ k_1 \end{pmatrix} + \underbrace{(q_2 k_2 + q_3 k_3)}_{\text{与 } m, n \text{ 完全无关的纯语义内积常数项}}
     $$
   - **结论**：第一项仅依赖相对位置差 $(n - m)$，第二项是关于位置的常数（依赖 $(n-m)$ 的零次项），故总和**依然严格满足相对距离内积不变性公理 $\langle f_q, f_k \rangle = g(q, k, n - m)$**！
   - **常见错解诊断**：误以为“一半维度没旋转就会引入绝对位置交叉项”——交叉项只来源于输入端的**加法** $(x + p)$，而在分块正交变换中，不旋转等价于旋转频率为 $0$，绝不会混入任何绝对位置 $m$ 或 $n$。

2. **误对 Value 向量 $V$ 施加 RoPE 的后果诊断**：
   - 当序列整体平移 $+c$ 个位置时，由于 $Q, K$ 的旋转满足相对不变性，注意力权重分布 $\alpha_{m+c, n+c} = \alpha_{m, n}$ 保持完全不变；
   - 然而，若对 Value 施加了旋转 $\tilde{v}_{n+c} = R((n+c)\theta) v_n = R(c\theta) R(n\theta) v_n$，则该位置的注意力输出变为：
     $$
     o_{m+c} = \sum_n \alpha_{m, n} R(c\theta) R(n\theta) v_n = R(c\theta) o_m
     $$
   - **破坏机制**：① 注意力输出向量 $o_{m+c}$ 不再对绝对平移不变，而是被强行整体扭转了一个依赖**绝对偏移 $c$** 的角度 $R(c\theta)$！② 更致命的是，注意力输出还要经过输出矩阵 $W_O$（一般与 $R(c\theta)$ 不可交换：$W_O R(c\theta) \neq R(c\theta) W_O$）并直接**加回未旋转的残差流 $x_{m+c}$**，导致同一个词组出现在不同绝对位置时写入残差流的特征方向完全错位，严重干扰后续 FFN 的语义提取。

### 本章小结

- **适用准则**：现代自回归与双向 Transformer 均应默认采用 **RoPE（或全局层 P-RoPE）**，在每一层注意力点积之前以 $\mathcal{O}(d_k)$ 逐元素旋转方式仅作用于 $Q$ 与 $K$，兼顾零额外参数、无绝对交叉项与精确相对距离建模。
- **失效与边界**：① 推理长度超出预训练窗口时，原始 RoPE 会因未见低频相位出现注意力退化，需配合调高 $\Theta_{\text{base}}$ 或 YaRN 等长度扩展方案；② 在百K级超长上下文全局聚合层中，有时甚至会彻底去掉位置编码（NoPE，详见第六章 6.3 节）以避免远距旋转衰减限制检索跨度。

---

## 第四章 架构超参数黄金法则与权重衰减的优化动力学

确定了归一化、门控 FFN 与 RoPE 等基础积木之后，真正动手实例化一个大模型时，你必须为一组具体的结构超参数拍板定案（原片 [00:43:35–00:45:10](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=2615)）：$d_{\text{ff}}$ 与 $d_{\text{model}}$ 究竟取什么比例？注意力头数 $h$ 与单头维度 $d_{\text{head}}$ 乘起来一定要等于 $d_{\text{model}}$ 吗？给定参数预算，该把网络做得“深而窄”还是“浅而宽”？词表该设 3 万还是 25 万？单轮遍历万亿 token 根本不会过拟合，为什么大家还要开权重衰减（Weight Decay）？本章结合跨模型统计数据与缩放定律（Scaling Laws）消融实验逐一拆解。

### 4.1 前馈层膨胀比 $d_{\text{ff}} / d_{\text{model}}$：平坦盆地与极端案例教训

第一个高度收敛的超参数是前馈网络中间层维度与主干隐藏维度之比 $r_{\text{ff}} = d_{\text{ff}} / d_{\text{model}}$：

1. **非门控 FFN 标准基线（$r_{\text{ff}} = 4$）**：从 2017 原始 Transformer（$2048 / 512 = 4$）到 GPT-3（$49152 / 12288 = 4$）再到 Falcon-2 11B，双矩阵 MLP 几乎清一色采用 4 倍扩展；
2. **GLU 门控标准基线（$r_{\text{ff}} \approx \frac{8}{3} \approx 2.67$）**：如第二章 2.2 节所证，三矩阵 SwiGLU/GeGLU 为保持参数量 $8 d_{\text{model}}^2$ 不变，绝大多数模型落在 **`2.5`–`2.85`** 区间（如 LLaMA-1 70B 为 `2.68`、Qwen 14B 为 `2.67`、DeepSeek 67B 为 `2.68`、Yi 34B 为 `2.85`、T5 v1.1 为 `2.5`）；
3. **利用 GQA 省存红利反哺 MLP 的偏宽路线（$r_{\text{ff}} \approx 3.5\text{–}4.0$）**：观察下图表格会发现，**LLaMA-2 70B** 与 **Mistral 7B** 的 SwiGLU 倍率突然提高到了 **`3.5`**（PaLM 甚至在 SwiGLU 上直接用了 **`4.0`**，即 $73728 / 18432$）。讲者在课堂上解释了这一巧妙的预算腾挪：由于 LLaMA-2 70B 和 Mistral 7B 引入了分组查询注意力（GQA，详见第六章），大幅削减了注意力层 $W_K, W_V$ 的参数量，设计团队便将省下来的参数预算重新乘以约 $1.3\times$ 补贴给了 FFN（$\frac{8}{3} \times 1.3125 = 3.5$），进一步强化了单层记忆与非线性表达容量！

![主流门控大模型的FFN与主维度比例分布表](assets/Lec03-Transformer架构演进与训练细节/ffn_glu_ratio_table.png)

来源时间：[00:45:15–00:46:35](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=2715) — 读图要点：表中清晰分出两档——下半部分 LLaMA 70B、Qwen 14B、DeepSeek 67B、Yi 34B、T5 v1.1 紧密围绕理论值 $\frac{8}{3} \approx 2.67$ 分布；上半部分 Mistral 7B、LLaMA-2 70B（`3.5`）与 PaLM（`4`）则向更宽的 MLP 倾斜。

在所有已知模型中，最激进的极端例外是 Google 早期的 **T5-11B**（Raffel et al., 2020）：研究团队为了在 TPU 上用超大矩阵乘法压榨出极致的硬件算术强度，将主干维度压低至 $d_{\text{model}} = 1024$，却把 ReLU 前馈层狂拉到 $d_{\text{ff}} = 65,536$——创下了惊世骇俗的 **`64 倍`膨胀比**！（近期 Gemma 2 27B 也尝试过 8 倍 GeGLU 的偏宽探索）。

为什么 $2.5$、$2.67$、$3.5$、$4$ 甚至 $8$ 都能训出好模型，而 $64$ 倍却成了绝唱？Kaplan 等人（2020，*Scaling Laws for Neural Language Models*）的受控参数扫描揭开了谜底（见下图）：当固定总参数量为 50M、横向扫描 $d_{\text{ff}} / d_{\text{model}}$ 时，相对最优损失的增量曲线在 **`[1, 10]` 的整整一个数量级区间内形成了一个极其平坦的“宽容盆地”（Loss Increase $< 2\%$）**！但一旦越过 $10$ 冲向 $30\text{–}64$，损失就会呈陡峭的二次方曲线飙升（算力被过度倾注在单层宽度上，严重挤压了主干通信维度与层数）。最具戏剧性的尾声是：Google 随后推出改进版 **T5 v1.1** 时，默默放弃了 64 倍方案，老老实实退回了盆地中央的 **`2.5 倍` GeGLU**，并取得了全面领先的性能。

![Kaplan缩放定律论文中FFN膨胀比与预训练损失增量的平坦盆地曲线](assets/Lec03-Transformer架构演进与训练细节/ffn_ratio_kaplan_basin.png)

来源时间：[00:47:50–00:48:55](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=2870) — 读图要点：横轴为对数刻度的 $d_{\text{ff}} / d_{\text{model}}$，纵轴为相对最优配置的损失恶化百分比。在 $10^0$（1 倍）到 $10^1$（10 倍）之间，损失恶化不超过 `1.8%`；而超过 $10^1$ 向右延伸时，损失恶化迅速突破 `8%+`。

### 4.2 注意力头维度配比与深宽比（Aspect Ratio）的并行系统约束

**第二条超参数共识：多头注意力总内部维度与主维度之比约为 $1:1$**（原片 [00:49:45–00:51:25](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=2985)）。在数学形式上，查询投影 $W_Q \in \mathbb{R}^{d_{\text{model}} \times (n_{\text{heads}} \cdot d_{\text{head}})}$ 完全不要求 $n_{\text{heads}} \cdot d_{\text{head}}$ 必须等于 $d_{\text{model}}$。然而绝大多数模型严格遵守：

$$
\frac{n_{\text{heads}} \cdot d_{\text{head}}}{d_{\text{model}}} \approx 1, \qquad \text{且主流固定 } d_{\text{head}} \in \{128, 256\}
$$

例如 GPT-3（$96 \times 128 = 12288$）与 LLaMA-2 70B（$64 \times 128 = 8192$）严格等于 `1`；课堂上最新列入的 **Qwen 3.5 (27B)** 配置了 $24$ 个头、单头维度 $256$、主维度 $5120$，比值为 $\frac{24 \times 256}{5120} = \frac{6144}{5120} = \mathbf{1.2}$；唯独早期 Google 的 T5-11B（$128 \times 128 / 1024 = 16$）与 LaMDA（$128 \times 128 / 8192 = 2$）明显大于 1。尽管 Bhojanapalli et al.（2020）曾从理论上担忧 $d_{\text{head}} = d_{\text{model}} / n_{\text{heads}}$ 过小（如头数过多导致 $d_{\text{head}} < 64$）会引发注意力矩阵的**低秩表达瓶颈（Low-Rank Bottleneck）**，但只要将 $d_{\text{head}}$ 固定在 `128`（或 `256`）并随模型变宽同步增加头数，$1:1$ 附近的宽容度极高。

![主流大模型的注意力头数、单头维度与主干维度比值对照表](assets/Lec03-Transformer架构演进与训练细节/head_dim_ratio_models.png)

来源时间：[00:50:40–00:51:25](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=3040) — 读图要点：除 T5（`16`）与 LaMDA（`2`）外，GPT-3、T5 v1.1、LLaMA 2 均为精确的 `1`，PaLM（`1.48`）与 Qwen 3.5 27B（`1.2`）也紧贴 `1.0` 邻域，单头维度普遍收敛于 `128` 或 `256` 以契合 FlashAttention 片上分块尺寸。

**第三条超参数共识：模型宽深比（Aspect Ratio，$d_{\text{model}} / n_{\text{layer}}$）稳定在 `100`–`128` 甜点区**（原片 [00:51:30–00:55:00](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=3090)）。当我们按比例放大模型总参数量时，应该优先叠深层数 $n_{\text{layer}}$，还是优先拓宽隐藏维 $d_{\text{model}}$？统计现役旗舰模型会发现惊人的一致性（见下图）：**GPT-3、OPT、Mistral、Qwen、OLMo 3** 的 $d_{\text{model}} / n_{\text{layer}}$ 全部精准落在 **`128`**（例如 32 层配 4096 维，40 层配 5120 维，96 层配 12288 维），**LLaMA / LLaMA 2** 落在 **`102`**（如 80 层配 8192 维），**Gemma 3 / Gemma 4** 略偏深窄（`87` 与 `61`）。

![主流大模型的宽深比分布与100至128甜点区间](assets/Lec03-Transformer架构演进与训练细节/aspect_ratios_across_models.png)

来源时间：[00:51:30–00:52:40](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=3090) — 读图要点：左侧蓝色竖线标出的 `Sweet spot?` 覆盖了从 Gemma 3（`87`）、LLaMA（`102`）、GPT-3/Qwen/OLMo 3（`128`）到 PaLM（`156`）的核心区间；极窄极深的 T5-11B（`33`）与偏宽浅的 BLOOM（`205`）分居两端。

为什么全行业不约而同地停在 $d_{\text{model}} / n_{\text{layer}} \approx 100\text{–}128$？这是**下游任务表达力**与**多 GPU 分布式并行架构**正面对撞后的平衡点：

1. **表达力倾向于“更深”（DeepNarrow）**：Tay 等人（2021，*Scale Efficiently*）的系统实验表明，虽然预训练交叉熵损失主要取决于总 FLOPs，但在微调迁移到下游 **SuperGLUE** 等需要多步逻辑组合的任务时，适度加深层数往往比单纯加宽单层更能以低算力换取高准确率；
2. **分布式系统强烈抗拒“过深”、偏爱“更宽”**：在计算集群上训练百亿模型时，**宽度方向**可以通过**张量并行（Tensor Parallelism, TP）**把同一层的大矩阵切分到同一台服务器内部通过高速 NVLink 互联的 8 张 GPU 上同步并行，推理延迟低且无空闲等待；而**深度方向**具有严格的层间先后串行依赖（第 $l+1$ 层必须等第 $l$ 层算完），一旦模型过深不得不跨多台服务器做**流水线并行（Pipeline Parallelism, PP）**，不仅推理单 token 延迟随层数线性恶化，训练时还会产生棘手的**流水线气泡（Pipeline Bubbles）**与复杂的微批次（Micro-batch）调度开销！

幸运的是，Kaplan 等人（2020）跨 50M、274M、1.5B 三个量级的扫描曲线再次证明（见下图左）：宽深比在 **`[30, 200]` 之间同样是一个跨规模不变的宽阔平坦盆地**！既然算法性能对 `80` 还是 `128` 毫不挑剔，工程团队自然会在平坦盆地内**优先迁就硬件利用率与张量并行整除性**，拍板选定 `100`–`128`。

![Kaplan宽深比平坦盆地曲线与Tay等人FLOPs主导缩放实证](assets/Lec03-Transformer架构演进与训练细节/aspect_ratio_scaling_evidence.png)

来源时间：[00:53:40–00:54:55](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=3220) — 读图要点：左图（Kaplan et al., 2020）中蓝（50M）、橙（274M）、绿（1.5B）三条曲线的谷底重合在 $10^{1.5}\text{–}10^{2.3}$（约 `30`–`200`）的平坦区间；右图（Tay et al., 2021）对比调整主维度 `DM` 与调整层数 `NL` 的气泡图，印证总 FLOPs 主导了预训练困惑度趋势，而过浅（如 `NL4`、`NL8`）会显著拖累下方 SuperGLUE 下游精度。

### 4.3 词表大小（Vocabulary Size）演进与跨分词器公平评估（BPB）

在词表规模 $|V|$ 上，大模型演进史呈现出清晰的两代分野（原片 [00:55:02–00:58:55](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=3302)）：

- **第一代英语中心/早期开源模型（`30K`–`50K`）**：原始 Transformer（`37,000`）、GPT-2/3（`50,257`）、T5（`32,128`）、LLaMA 1/2（`32,000`）。对纯英文语料而言，3 万至 5 万个 BPE 子词已足以获得良好的序列压缩率，且输出层词嵌入与 LM Head 矩阵（参数量 $2 \cdot |V| \cdot d_{\text{model}}$，不共享权重时）开销极小；
- **第二代多语言、代码与多模态生产级大模型（`100K`–`260K+`）**：GPT-4（`100,276`）、DeepSeek（`100,000` / V3 约 `129K`）、LLaMA 3（`128,256`）、**Qwen 系列（`152,064`）**、mT5（`250,000`）、PaLM（`256,000`）、**Gemma 4（`262,144`）**。

![单语模型3至5万词表与现代多语言生产级模型10至26万词表对比](assets/Lec03-Transformer架构演进与训练细节/vocabulary_sizes_comparison.png)

来源时间：[00:55:05–00:56:30](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=3305) — 读图要点：左表汇总早期英语单语模型，词表全部压在 `50,257` 以下；右表汇总多语言生产级系统，词表普遍跃升至 `100,000`–`262,144` 区间，如果还需接入离散图像/音频分词器（Multimodal Tokenizers），词表还会进一步扩容。

> [!note] 延伸解释：词表缩放定律、“分词税”与跨词表公平指标 BPB
> 1. **大模型配大词表的理论依据**：Tao et al.（NeurIPS 2024）与 Takase et al.（ACL 2025）建立的词表缩放定律指出，最优词表规模随模型参数量与训练算力幂律增长（例如 70B 级模型的理论算力最优词表高达 20 万以上），大词表将高频多词短语合并为单 token，等于在相同物理序列长度内变相拓宽了模型的有效上下文视野。
> 2. **消除非拉丁语系的“分词税（Tokenization Tax）”**：Petrov et al.（2023）揭示，用偏英语的小词表切分中文、日文或小语种时，表达相同语义所需的 token 数可膨胀 1.6 倍乃至 15 倍（用户多付数倍 API 费用且推理变慢）；但若只针对单一高资源语言且模型很小，盲目塞入几百种低资源语言词汇也可能引发参数稀释的“多语言诅咒”（Chang et al., 2024）。
> 3. **课堂精彩问答（00:57:10–00:58:50）：词表大小变了，还能直接比困惑度（Perplexity）吗？**
>    **绝对不能！** 假定同一段 1000 字节的文本，32K 小词表切出 $N_1 = 300$ 个 token，总负对数似然（以 $e$ 为底）为 $600\text{ nats}$，单 token 平均损失为 $600 / 300 = 2.0$，对应 $\text{PPL}_1 = e^{2.0} \approx 7.39$；换成 256K 大词表后只切出 $N_2 = 200$ 个 token（每个 token 更难猜），即便模型对整段文本赋予的真实生成概率一模一样（总负对数似然同为 $600\text{ nats}$），单 token 平均损失也会虚高至 $600 / 200 = 3.0$，$\text{PPL}_2 = e^{3.0} \approx 20.09$！
>    如 Hashimoto 教授现场所答：只要两个分词器都是**无损完备（Lossless/Complete，不丢弃未知字符）**的，跨词表公平对比的唯一黄金标尺是按原始文本**字节数 $B_{\text{bytes}}$** 归一化的**每字节比特数（Bits-Per-Byte, BPB）**：
>    $$
>    \text{BPB} = \frac{\sum_{t=1}^{N_{\text{tokens}}} -\log_2 P(w_t \mid w_{<t})}{B_{\text{bytes}}} = \frac{N_{\text{tokens}} \cdot \mathcal{L}_{\text{CE}}(\text{nats})}{B_{\text{bytes}} \cdot \ln 2}
>    $$
>    代入上例：两者的 $\text{BPB}$ 均为 $\frac{600}{1000 \ln 2} \approx \mathbf{0.8656\text{ bits/byte}}$，彻底剥离了分词颗粒度的假象！

### 4.4 正则化悖论：为什么预训练淘汰了 Dropout 却保留了 Weight Decay？

用传统机器学习入门课的眼光看现代大模型预训练，会发现一个极度反直觉的悖论（原片 [00:59:20–01:03:50](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=3560)）：

一方面，现代预训练语料动辄数万亿（Trillions）token，远超训练算力上限，优化器通常只对整个语料库做**单轮遍历（Single-pass SGD/AdamW）**——模型几乎从不重复看同一段话第二次，根本不存在死记硬背训练集导致的经典过拟合（Overfitting）！正因如此，早期 GPT-2/3、原始 T5 中常用的 `0.1` **Dropout** 在现代预训练中已被全面废弃（T5 v1.1、PaLM、LLaMA 1–3、DeepSeek 等均设 `Dropout = 0`，既消除了前文 `1/3` 算术强度的访存拖累，又避免了与优化器动量冲突）。

但另一方面，既然完全不过拟合，**为什么几乎所有现代顶尖大模型依然在 AdamW 中保留高达 $\lambda_{\text{WD}} = 0.1$ 的权重衰减（Weight Decay）？**

Andriushchenko / D'Angelo 等人（*Why Do We Need Weight Decay in Modern Deep Learning?*）通过受控语言模型预训练实验解开了这一谜团（见下图三联图）：**在大模型单轮预训练中，权重衰减根本不是用来防过拟合的正则化器，而是与余弦学习率衰减协同改善收敛的“优化器动力学干预手段”！**

![权重衰减在单轮大模型预训练中不控制过拟合而与余弦学习率交互的三联实证图](assets/Lec03-Transformer架构演进与训练细节/weight_decay_cosine_lr_dynamics.png)

来源时间：[01:01:25–01:03:05](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=3685) — 读图要点：
1. **左图（验证损失 vs 训练损失）**：无论权重衰减取 $\lambda_{\text{WD}} = 0.0$（红点）、$0.1$（绿点）还是 $0.3$（蓝点），所有散点都严丝合缝地贴在 $y = x$ 对角线上——训练损失是多少，验证损失就是多少，泛化差距恒为零（`It's not to control overfitting`）！
2. **右图（恒定学习率 Constant LR）**：如果不做学习率衰减，较强的权重衰减（蓝实线 $\lambda_{\text{WD}} = 0.3$）在训练损失上反而**全程显著差于**无权重衰减（红实线 $\lambda_{\text{WD}} = 0.0$）！
3. **中图（10 倍余弦学习率衰减 $10\times$ cosine LR decay）**：奇迹发生了——强权重衰减（蓝实线 $\lambda_{\text{WD}} = 0.3$）虽然在训练前中期（前 40,000 步高学习率阶段）损失高于红线和绿线，但在后半程学习率余弦冷却（Cooldown）阶段迅速反超下潜，**最终收敛到了全场最低的训练（及验证）损失**！

**补充推导（有效学习率视角解释）**：为什么权重衰减必须配合学习率冷却才能发威？在带 RMSNorm / LayerNorm 的无尺度（Scale-invariant）网络中，将某层权重矩阵 $W$ 放大 $c$ 倍，归一化后的前向输出完全不变，但反向传播关于 $W$ 的梯度模长会缩小为 $\frac{1}{c}$ 倍，从而使单步更新相对权重自身的**有效步长（Effective Learning Rate）满足 $\eta_{\text{eff}} \propto \frac{\eta}{\|W\|_F^2}$**。若不加权重衰减（$\lambda_{\text{WD}} = 0$），训练过程中权重范数 $\|W\|_F$ 会随梯度累加单调膨胀，导致有效学习率过早萎缩，模型在后期失去跳出次优平坦区的活力；而开启权重衰减（$\lambda_{\text{WD}} > 0$）会持续将 $\|W\|_F$ 向零收缩压低，在前期高 $\eta$ 阶段维持较高的有效更新率与随机探索噪声（因此前期即时损失偏高，但特征表示条件数更好），一旦进入末期余弦退火阶段噪声褪去，模型便能顺畅滑入更深的损失极小值盆地！

### 自测

1. **跨分词器模型选型计算**：评测集是一段大小严格为 $B_{\text{bytes}} = 40,000\text{ Bytes}$ 的中英混合技术文档。模型甲（`32K` 词表）将其切分为 $N_{\text{甲}} = 16,000$ 个 token，测得单 token 平均交叉熵损失为 $\mathcal{L}_{\text{甲}} = 1.95\text{ nats}$；模型乙（`152K` 多语言大词表）将其切分为 $N_{\text{乙}} = 10,000$ 个 token，测得单 token 平均交叉熵损失为 $\mathcal{L}_{\text{乙}} = 2.80\text{ nats}$。
   - 若某工程师仅凭各自分词器下的困惑度 $\text{PPL} = \exp(\mathcal{L})$ 排名，会得出谁更好的结论？
   - 请计算两者的真实 **BPB（Bits-Per-Byte）**（取 $\ln 2 \approx 0.6931$），判断哪个模型对这段文本赋予了更高的真实生成概率？
2. **权重衰减调参陷阱判断**：某同学在做小规模短步数消融实验时，为了省事采用了**恒定学习率（Constant LR，未加末期 LR Cooldown 衰减）**训练 20,000 步，对比 $\lambda_{\text{WD}} = 0.0$ 与 $\lambda_{\text{WD}} = 0.1$ 后发现 $\lambda_{\text{WD}} = 0.0$ 的最终损失低了 `0.08`，遂宣布“权重衰减对语言模型有害，正式长程余弦退火训练也应关掉 Weight Decay”。请根据 4.4 节中图与右图的动力学机制指出该实验设计的致命漏洞。

### 参考解答

1. **PPL 假象与 BPB 真实概率核算**：
   - **表面 PPL 对比**：$\text{PPL}_{\text{甲}} = e^{1.95} \approx 7.03$，$\text{PPL}_{\text{乙}} = e^{2.80} \approx 16.44$。仅看单 token PPL 会误判模型甲远好于模型乙！
   - **真实整篇文档负对数似然与 BPB 核算**：
     - 模型甲对整篇文档的总负对数似然为 $N_{\text{甲}} \mathcal{L}_{\text{甲}} = 16,000 \times 1.95 = 31,200\text{ nats}$，折合：
       $$
       \text{BPB}_{\text{甲}} = \frac{31,200}{40,000 \times 0.6931} \approx \mathbf{1.1254\text{ bits/byte}}
       $$
     - 模型乙对整篇文档的总负对数似然为 $N_{\text{乙}} \mathcal{L}_{\text{乙}} = 10,000 \times 2.80 = 28,000\text{ nats}$，折合：
       $$
       \text{BPB}_{\text{乙}} = \frac{28,000}{40,000 \times 0.6931} \approx \mathbf{1.0100\text{ bits/byte}}
       $$
   - **结论**：**模型乙显著更优！** 模型乙对整篇真实文本赋予的对数概率比模型甲高出 $31,200 - 28,000 = 3,200\text{ nats}$（概率大 $e^{3200}$ 倍），且推理生成时只需解码 $10,000$ 步而非 $16,000$ 步，兼得更高压缩建模质量与 $37.5\%$ 的解码步数加速。

2. **恒定学习率下评测权重衰减的致命漏洞**：
   - 如 Andriushchenko 等人实验右图（Constant LR）所示，在恒定高学习率阶段，开启 $\lambda_{\text{WD}} = 0.1$ 会压小权重范数 $\|W\|_F$，使有效学习率 $\eta_{\text{eff}} \propto \eta / \|W\|_F^2$ 维持在高位，伴随较大的稳态随机梯度振荡噪声（Noise Floor），因此**在未退火前即时损失高于 $\lambda_{\text{WD}} = 0$ 是完全正常的瞬态现象**（右图中虚线 `w_t -> tiny LR` 明确展示：一旦从恒定学习率中途突然切入极小学习率冷却，带权重衰减的曲线会立刻垂直跳水反超无权重衰减曲线！）。
   - **正确实验准则**：评估权重衰减或高学习率超参数时，**必须在包含末期学习率冷却（Cosine Decay 或 WSD 退火）的完整调度周期终点读取损失**，绝不能用恒定高学习率下的未冷却快照替正式余弦调度下结论。

### 本章小结

- **适用准则**：实例化稠密大模型时，直接采用久经考验的默认黄金配比即可免去昂贵网格搜索——SwiGLU 下取 $d_{\text{ff}} \approx \frac{8}{3} d_{\text{model}}$（配 GQA 时可放宽至 $3.0\text{–}3.5\times$），单头维度固定 $d_{\text{head}} \in \{128, 256\}$ 且头总维 $\approx d_{\text{model}}$，宽深比 $d_{\text{model}} / n_{\text{layer}} \approx 100\text{–}128$，多语言/代码词表取 `100K`–`250K`，预训练设 `Dropout = 0` 并保留 `Weight Decay = 0.1` 配合学习率退火。
- **失效与边界**：① 脱离 `[1, 10]` 盆地极端拉宽 FFN（如 64 倍）或脱离 `[30, 200]` 极端加深/变浅都会招致严重算力错配与并行气泡；② 不同词表模型严禁横向对比 token 级 Loss 或 PPL，必须统一换算为字节级 BPB 或下游任务得分。

---

## 第五章 大模型训练稳定性三大杀器：锁住两处高危 Softmax

如果说前四章回答的是“怎样搭出一个表达力强且跑得快的模型”，那么第五章聚焦的就是决定数百万美元算力投入能否安全落袋的生死线——**大规模预训练数值稳定性（Training Stability）**（原片 [01:05:00–01:13:50](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=3900)）。

### 5.1 百万美元级风险：梯度尖峰与 Softmax 数值脆弱性剖析

在百亿至千亿参数、数万亿 token 的 BF16 混合精度长程训练中，最令工程师噩梦连连的景象莫过于下图中的**蓝色曲线（初代 OLMo 0424 7B）**：训练前几十万步看似风平浪静，损失一路稳步下行，但下方监控的**全局梯度 L2 范数（L2 norm of the gradient）**却每隔几千步就爆发一次直冲天际的恐怖尖峰（Spikes $> 3.0$），伴随上方损失曲线突兀地向上窜起毛刺；当训练进入中后期学习率或激活范数临界区时，某一次超级尖峰可能直接击穿数值边界变成 `NaN`，或导致注意力头永久塌缩（Entropy Collapse），不得不回滚检查点、手动跳过数据批次并大幅砍低学习率。

与之形成鲜明对比的是经过现代稳定性改造后的**橙色曲线（OLMo 2 1124 7B）**：在长达 600,000 步的完整训练周期内，下方梯度 L2 范数如水平直线般死死贴在 `0.1` 附近，几乎消除了所有剧烈尖峰！（注：图中两条曲线分词/数据配方略有差异故绝对 loss 基线不同，讲者强调读图重点在于**毛刺频率与下方梯度范数的平稳度**——`Don't train models that look like the blue curve!`）

![OLMo初代频繁梯度爆炸尖峰与OLMo 2平稳梯度范数的60万步全程对比](assets/Lec03-Transformer架构演进与训练细节/olmo2_gradient_spikes_stability.png)

来源时间：[01:05:10–01:06:00](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=3910) — 读图要点：上图为预训练损失，下图为全局梯度 L2 范数（横轴达 `600,000` 步）。蓝色 `OLMo 0424 7B` 全程布满密集的垂直梯度尖峰并越来越恶化；橙色 `OLMo 2 1124 7B` 在引入残差外后归一化、z-loss 与 QK-Norm 后，梯度范数全程平坦如镜。

为什么已经用了 Pre-Norm / RMSNorm 的现代 Transformer 依然会突然数值爆炸？Hashimoto 教授指出，排查神经网络数值不稳定性时，头号嫌疑犯永远是 **Softmax 函数**：

$$
\text{Softmax}(u)_r = \frac{\exp(u_r)}{\sum_{r'=1}^{K} \exp(u_{r'})}
$$

Softmax 同时集齐了低精度浮点运算最忌惮的两大危险操作：① **自然指数运算 $\exp(\cdot)$**：输入稍微增大一点，输出就呈指数级狂飙（在 BF16 与 FP32 中，最大可表示正数约为 $3.39 \times 10^{38}$，只要单个 logit $u_r > 88.72$，$\exp(u_r)$ 就会瞬间上溢为 `Inf`；在 FP16 中更是超过 $11.09$ 就上溢！）；② **全局归一化除法**：当分母极端巨大、趋近于零，或由于输入尺度失控导致输出退化为单点 `1.0` 其余全 `0.0`（One-hot 硬化饱和）时，前向对数概率与反向梯度极易滋生数值跳变或梯度失配。

而在整个标准 Transformer 架构中，**恰好只有两处地方用到了 Softmax**：

1. **网络最顶端的词表输出层 Softmax**（跨 $|V| \sim 10^5$ 个词计算交叉熵损失）；
2. **每一个 Transformer 块内部的自注意力层 Softmax**（跨序列长度 $L$ 对 $\frac{Q K^T}{\sqrt{d_k}}$ 归一化）。

现代大模型训练稳定性的三大杀器——**z-loss**、**QK-Norm** 与 **Logit Soft-Capping**，正是针对这两处高危咽喉要道量身定制的精确制导武器。

### 5.2 杀器一：z-loss —— 消除输出层 Softmax 移位自由度与 $\log Z$ 漂移

我们先解剖第一处咽喉：输出层词表 Softmax（原片 [01:07:00–01:09:22](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=4020)）。记输入上下文为 $x$，语言模型头部线性投影输出的未归一化词表 logits 向量为 $U(x) \in \mathbb{R}^{|V|}$，正确目标词索引为 $r$。标准交叉熵损失需要对正确词计算对数概率 $\log P(r \mid x)$：

$$
\log P(r \mid x) = \log\!\left(\frac{e^{U_r(x)}}{Z(x)}\right) = U_r(x) - \log Z(x), \qquad \text{其中配分函数 } Z(x) = \sum_{r'=1}^{|V|} e^{U_{r'}(x)}
$$

仔细审视差式 $U_r(x) - \log Z(x)$：第一项 $U_r(x)$ 只是最终归一化残差流与输出嵌入向量的普通线性内积，本身性态温和；**真正的定时炸弹是第二项对数配分函数 $\log Z(x)$**（即 `logsumexp`）！

为什么 $\log Z(x)$ 会在长程训练中失控漂移？因为 Softmax 具有众所周知的**常数平移不变性（Shift Invariance）**：对所有词的 logits 同时加上任意大的常数 $c$（例如 $c = +1000$ 或 $c = -1000$），输出概率分布完全不变：

$$
\frac{e^{U_r(x) + c}}{\sum_{r'} e^{U_{r'}(x) + c}} = \frac{e^c \cdot e^{U_r(x)}}{e^c \cdot Z(x)} = P(r \mid x)
$$

这意味着标准交叉熵损失对 logits 的整体均值偏移方向**梯度恒为零（严重过参数化/欠定）**！在数十万步优化过程中，没有任何恢复力阻止全体 logits 沿着全一方向 $\mathbf{1}$ 慢慢漂移到几百甚至上千，直到某一步 $\log Z(x)$ 冲破低精度尾数分辨极限（导致 $U_r(x) - \log Z(x)$ 发生大数吃小数的灾难性有效数字抵消，甚至中间指数溢出），瞬间引爆梯度尖峰！

既然常数平移完全不改变模型的分类概率预测能力，我们何不直接**在损失函数中加一项辅助正则惩罚，强迫配分函数 $Z(x)$ 乖乖锚定在 $1$ 附近（即强迫 $\log Z(x) \approx 0$）**？这一技巧最早由 Jacob Devlin 等人在 2014 年机器翻译论文（*Fast and Robust Neural Network Joint Models for Statistical Machine Translation*）中提出以省去推理期归一化计算，随后被 Google 的 Mesh-TensorFlow、**PaLM**（Chowdhery et al., 2022）发掘为超大规模稳定神器并命名为 **z-loss**，如今已被 **Baichuan 2（2023）、DCLM（2024）、OLMo 2（2025）、OLMo 3（2025）** 等主流开源模型广泛采纳：

$$
\mathcal{L}_{\text{total}}(x, r) = \underbrace{-\log P(r \mid x)}_{\text{标准交叉熵损失}} + \underbrace{\alpha \cdot \big(\log Z(x) - 0\big)^2}_{\mathcal{L}_{\text{z-loss}} = \alpha \log^2 Z(x)}
$$

其中各符号含义如下：

- $Z(x) = \sum_{r'=1}^{|V|} \exp(U_{r'}(x))$：当前位置跨全词表 $|V|$ 的 Softmax 归一化分母（配分函数，无量纲标量）；
- $\log Z(x)$：工程实现中直接复用交叉熵前向已算好的 `torch.logsumexp(logits, dim=-1)`，**几乎零额外计算成本**；
- $\alpha > 0$：z-loss 惩罚系数（PaLM 标准取 $\alpha = 10^{-4}$，OLMo 2 与 OLMo 3 取 $\alpha = 10^{-5}$；国产模型 **Baichuan 2** 则采用了近似变体 **max-z loss**，惩罚最大单个 logit 的平方 $2 \times 10^{-4} \cdot (\max_{r'} U_{r'})^2$）。

![输出层Softmax的z-loss数学推导、PaLM报告原文与现代采用模型列表](assets/Lec03-Transformer架构演进与训练细节/output_softmax_zloss_derivation.png)

来源时间：[01:07:05–01:09:20](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=4025) — 读图要点：左上框展示了 $\log P(x) = U_r(x) - \log Z(x)$ 的对数拆解；右上框引自 Devlin (2014) 的最大化对数似然等价形式（取负号最小化即加上 $+\alpha \log^2 Z(x_i)$）；中间黄框引自 PaLM 原文：引入 $10^{-4} \cdot \log^2 Z$ 鼓励 $\log(Z)$ 贴近 $0$，显著提升了 540B 训练稳定性；底部列出近年代表模型 Baichuan 2、DCLM、OLMo 2、OLMo 3。

**补充推导（z-loss 的微观恢复力梯度）**：为了看清 z-loss 如何在不损伤正常语言建模的前提下温柔地拉回失控 logits，我们对任意第 $k$ 个词的 logit $U_k$ 求 $\mathcal{L}_{\text{z-loss}} = \alpha \log^2 Z$ 的偏导数。利用 $\frac{\partial \log Z}{\partial U_k} = \frac{e^{U_k}}{Z} = P_k$（恰好就是第 $k$ 个词的预测概率！），立即得到：

$$
\frac{\partial \mathcal{L}_{\text{total}}}{\partial U_k} = \big(P_k - \mathbb{I}[k = r]\big) + 2\alpha \big(\log Z\big) P_k = P_k \big(1 + 2\alpha \log Z\big) - \mathbb{I}[k = r]
$$

看这个梯度公式有多精妙：当 $\log Z > 0$（logits 整体偏大上飘）时，附加项 $+2\alpha (\log Z) P_k > 0$ 会在梯度下降更新 $U_k \leftarrow U_k - \eta \frac{\partial \mathcal{L}}{\partial U_k}$ 中对高概率词施加向下的负向回拉恢复力；当 $\log Z < 0$（logits 整体偏负下沉）时则施加向上的正向推力；一旦 $\log Z = 0$，附加梯度瞬间归零，绝不干扰各词之间的相对概率排序！

### 5.3 杀器二：QK-Norm —— 在点积前锁死注意力 Logits 尺度上界

守住了最顶端的输出层 Softmax 后，网络内部每层自注意力的 Softmax 更加凶险（原片 [01:09:27–01:11:55](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=4167)）。在长程大批量或高学习率训练中，随着线性投影权重矩阵 $W_Q, W_K$ 的谱范数逐渐增长，查询向量 $q_m = x_m W_Q$ 与键向量 $k_n = x_n W_K$ 的模长会同步放大，导致缩放点积 $\frac{q_m^T k_n}{\sqrt{d_k}}$ 的绝对值随着权重的平方急剧膨胀到数十乃至上百。此时注意力 Softmax 陷入极端尖锐的饱和态（所谓**注意力熵塌缩 Attention Entropy Collapse**），微小输入扰动就会在注意力分布切换时激发出百倍于常态的梯度尖峰。

怎么治？Hashimoto 教授用课堂上一幅幽默漫画（`01:11:45` 画面上的“STACK MORE LAYER Norms”梗图）道破了现代深度学习最朴素也最管用的工程哲学：**“哪里不稳定，就在哪里再塞一个归一化层！”**

这就是目前已成为前沿模型标配的 **QK-Norm（Query-Key Normalization）**：在输入已经过 Pre-Norm 并乘以 $W_Q, W_K, W_V$ 拆分为多头之后、**送入批量矩阵乘法 `BMM1` 计算 $Q K^T$ 点积之前，对 $Q$ 和 $K$ 分别独立施加一次无偏置 LayerNorm 或 RMSNorm**（通常按单头维度 $d_k$ 归一化，不对 $V$ 施加）：

$$
\tilde{Q} = \text{RMSNorm}_Q(X W_Q), \qquad \tilde{K} = \text{RMSNorm}_K(X W_K), \qquad \text{Attention}(X) = \text{Softmax}\!\left(\frac{\text{RoPE}(\tilde{Q})\,\text{RoPE}(\tilde{K})^T}{\sqrt{d_k}}\right) V
$$

QK-Norm 最早诞生于极易在大规模下崩溃的视觉与原生多模态大模型领域——包括 Google 的 **ViT-22B**（Dehghani et al., 2023）、HuggingFace 的 **Idefics** 与 Meta 的 **Chameleon**（趣味校对：原片自动字幕将讲者口述的两个多模态模型名“Idefics and Chameleon”音译成了令人忍俊不禁的“吃个补丁和变色龙”！），随后迅速反哺纯文本大模型，被 **DCLM、OLMo 2、Gemma 2、Qwen 3、OLMo 3、Gemma 4** 等全面接纳。

![QK-Norm在多头注意力点积前插入层归一化的结构位置与代表模型](assets/Lec03-Transformer架构演进与训练细节/qknorm_attention_architecture.png)

来源时间：[01:09:45–01:11:45](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=4185) — 读图要点：追踪上方 `Multihead attention` 虚线框内的信号流——输入先经左侧青色 `LN`（Pre-Norm）进入绿色 `QKV` 投影与 `Split`；拆出的 `V` 直接绕过上方走去 `BMM2`，而 **`Q` 和 `K` 在进入 `BMM1`（点积）之前各自穿过了一个青色 `LN` 模块**！底部明确标注了多模态起源 `[Dehghani 2023, Idefics, Chameleon]` 与现代语言模型代表 `DCLM, OLMo2, Gemma 2, Qwen3, OLMo 3, Gemma 4`。

**补充推导（柯西—施瓦茨不等式严格锁死注意力 Logits 绝对上界）**：为什么 QK-Norm 能从根源上杜绝注意力 Softmax 溢出？设单头维度为 $d_k$（如 $d_k = 128$），为直观起见先考察缩放向量 $\gamma_Q = \gamma_K = \mathbf{1}$ 的情形。由 1.3 节已知，任意非零向量经 $d_k$ 维 RMSNorm 后，其欧氏二范数恒等于 $\sqrt{d_k}$（即使再施加正交的 RoPE 旋转，由于旋转矩阵保范，依然有 $\|\text{RoPE}(\tilde{q}_m)\|_2 = \sqrt{d_k}$ 且 $\|\text{RoPE}(\tilde{k}_n)\|_2 = \sqrt{d_k}$）。根据**柯西—施瓦茨不等式（Cauchy-Schwarz Inequality）** $|\langle u, v \rangle| \le \|u\|_2 \|v\|_2$，任意一对位置 $(m, n)$ 进入注意力 Softmax 的缩放点积绝对值存在一个**与输入激活大小及 $W_Q, W_K$ 权重模长完全无关的硬性数学上界**：

$$
\left|\text{logit}_{m,n}\right| = \frac{\left|\big\langle \text{RoPE}(\tilde{q}_m),\, \text{RoPE}(\tilde{k}_n) \big\rangle\right|}{\sqrt{d_k}} \le \frac{\sqrt{d_k} \cdot \sqrt{d_k}}{\sqrt{d_k}} = \sqrt{d_k}
$$

以主流配置 $d_k = 128$ 为例，$\sqrt{128} \approx \mathbf{11.31}$（计入可学习参数 $\gamma_Q, \gamma_K$ 后也仅由温和的 $\gamma$ 决定温度尺度）！无论前序残差流或投影矩阵如何演化，注意力 logits 永远不可能失控冲向 88.7 的 BF16 指数溢出红线，模型因而能够安全承受高得多的峰值学习率！

> [!warning] 工程部署铁律：推理阶段绝不可删掉或跳过 QK-Norm！
> 与只在损失函数上生效、推理生成时可直接丢弃的 **z-loss** 不同，**QK-Norm 是前向计算图本身的固有算子**，不仅归一化了 $Q, K$ 的模长，其内部可学习参数 $\gamma_Q, \gamma_K$ 还直接充当了每个注意力头自适应学习到的**逆温度系数（Inverse Temperature）**。如果在导出推理引擎（如 vLLM / TensorRT-LLM）时漏掉了 QK-Norm，注意力分布的温度尺度将瞬间崩塌，生成文本会立刻乱码！

### 5.4 杀器三：Logit Soft-Capping 软截断与 NVIDIA 实证对比

除了在点积前用 QK-Norm 约束输入向量模长外，Google 在 **Gemma 2**（沿用 Bello et al., 2016 的思路）中还采用了一种更直接粗暴的第三种手段——**Logit 软截断（Logit Soft-Capping）**（原片 [01:12:03–01:13:45](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=4323)）：在算出注意力点积（以及最终输出层 logits）之后、送入 Softmax 之前，直接套上一层带阈值参数 $\text{cap} > 0$ 的双曲正切函数 $\tanh$：

$$
\text{logits}_{\text{capped}} = \text{cap} \cdot \tanh\!\left(\frac{\text{logits}}{\text{cap}}\right)
$$

其中 $\text{cap}$ 为预设正实数上限（Gemma 2 在所有自注意力层取 $\text{cap}_{\text{attn}} = 50.0$，在最终词表输出层取 $\text{cap}_{\text{final}} = 30.0$）。当 $|\text{logits}| \ll \text{cap}$ 时，由一阶泰勒展开 $\tanh(u) \approx u$ 可知 $\text{logits}_{\text{capped}} \approx \text{logits}$，几乎近似恒等映射；而当 $|\text{logits}| \to \infty$ 时，由于 $\tanh(\cdot) \in (-1, 1)$，截断后的值被光滑地硬性封顶在开区间 $(-\text{cap}, +\text{cap})$ 内，从物理上彻底消灭了指数上溢的可能性。

那么，**QK-Norm** 与 **Logit Soft-Capping** 究竟谁更好？能不能只用软截断？讲者引用了 NVIDIA 研究团队（Rybakov et al., 2024, *Methods of improving LLM training stability*）在 2000 亿（0.2T）token 上完成的严谨受控对比实验（见下图底部 Table 4）：

![Gemma 2的Logit软截断公式与NVIDIA团队六种稳定性干预困惑度对比表](assets/Lec03-Transformer架构演进与训练细节/logit_softcapping_nvidia_ablation.png)

来源时间：[01:12:05–01:13:45](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=4325) — 读图要点：上方框图展示了 Gemma 2 的 `soft_cap * tanh(logits / soft_cap)` 公式及自注意力 `50.0`、最终层 `30.0` 的具体取值；重点观察底部 `Table 4`（95% 置信区间 $\pm 0.1$，困惑度越低越好）：
- `bf16 baseline`：困惑度 `11.19`（原论文报告其最大不发散学习率上限仅为 `6e-3`，到 `8e-3` 即崩溃）；
- **单独 `soft_cap`**：困惑度升至 **`11.24`**（虽将最大稳定学习率从 `6e-3` 大幅抬升至 `40e-3`，但相比基线并无质量收益，甚至略微变差 `0.05`）；
- **单独 `QK_norm`**：困惑度大幅降至全场最优的 **`10.84`**！（同样将最大稳定学习率拓展至 `40e-3`，且因能安全使用更高学习率同时不限制极端尖锐注意力表达，比基线显著降低了 `0.35` 困惑度！）；
- **`QK_norm_cap`（两者叠用）**：困惑度为 `11.00`（原论文指出两者联用能把稳定学习率上限再推高 1.5 倍至惊人的 `60e-3`，但软截断的 $\tanh$ 饱和区压制了极高置信度的锐利注意力峰值，导致困惑度比纯 `QK_norm` 回退了 `0.16`）。

这也是为什么 Hashimoto 教授在课堂上明确总结：**Logit Soft-Capping 主要局限在 Google Gemma 2 等少数模型中，由于过度强硬的 $\tanh$ 截断存在表达力副作用（且破坏了标准 FlashAttention 核函数的无修改直接调用，需要专门定制融合 Kernel），全行业的绝对主流共识已经收敛到了“无损提质且大幅拓宽学习率上限”的 `QK-Norm + z-loss` 黄金组合！**

下面通过一段**完整可运行的 PyTorch 实战代码**，将三大稳定性组件集成到一起，并追踪一组存在“常数偏移 + 大范数查询键”的病态输入在加固前后的数值对比：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def cross_entropy_with_z_loss(
    logits: torch.Tensor, targets: torch.Tensor, z_loss_alpha: float = 1e-4
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """计算带 z-loss 辅助正则的输出层交叉熵损失（全程在 FP32 下求 logsumexp 防溢出）"""
    logits_fp32 = logits.float()
    # 1. 计算对数配分函数 log Z(x): 形状 [B, L]
    log_z = torch.logsumexp(logits_fp32, dim=-1)
    # 2. 提取目标词 logit U_r(x): 形状 [B, L]
    target_logits = logits_fp32.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    ce_loss = (log_z - target_logits).mean()
    # 3. z-loss = alpha * E[(log Z)^2]，迫使 log Z -> 0
    z_loss = z_loss_alpha * (log_z.pow(2).mean())
    return ce_loss + z_loss, ce_loss, z_loss

def stabilized_attention_logits(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm: nn.Module | None = None,
    k_norm: nn.Module | None = None,
    soft_cap: float | None = None,
) -> torch.Tensor:
    """支持可选 QK-Norm 与可选 Logit Soft-Capping 的注意力分数计算"""
    if q_norm is not None and k_norm is not None:
        q, k = q_norm(q), k_norm(k)
    d_k = q.shape[-1]
    scores = torch.matmul(q, k.transpose(-2, -1)) / (d_k ** 0.5)
    if soft_cap is not None:
        scores = soft_cap * torch.tanh(scores / soft_cap)
    return scores

# 状态追踪演示：当输入特征模长异常放大 30 倍时（模拟深层或大权重尖峰前兆）
torch.manual_seed(42)
q_bad = torch.randn(1, 4, 8, 64) * 30.0
k_bad = torch.randn(1, 4, 8, 64) * 30.0
raw_max = stabilized_attention_logits(q_bad, k_bad).abs().max().item()
# 未加固时最大注意力 logit 飙升至 ~2400+，在 BF16/FP32 exp() 中早已彻底上溢为 Inf！

q_rmsnorm = nn.RMSNorm(64)
k_rmsnorm = nn.RMSNorm(64)
qknorm_max = stabilized_attention_logits(q_bad, k_bad, q_rmsnorm, k_rmsnorm).abs().max().item()
# 开启 QK-Norm 后，最大注意力 logit 被牢牢锁在 <= sqrt(64)=8.0 以内（实测约 ~2.9），彻底免疫溢出！
assert raw_max > 1000.0 and qknorm_max <= 8.0
```

### 自测

1. **z-loss 梯度恢复力数值推演**：设极简词表大小 $|V| = 2$，某样本真实目标词为 $r = 1$（第 1 个词），当前模型输出的未归一化 logits 为明显整体上飘的向量 $U = [100.0,\; 100.0]$，取 PaLM 的 z-loss 系数 $\alpha = 10^{-4}$。
   - 请计算此时的预测概率 $[P_1, P_2]$、对数配分函数 $\log Z$（取 $\ln 2 \approx 0.6931$）以及 $\mathcal{L}_{\text{z-loss}}$ 的值；
   - 分别计算**不加 z-loss** 与**加上 z-loss** 时，总损失对两个词 logits 的梯度向量 $\nabla_U \mathcal{L} = \left[\frac{\partial \mathcal{L}}{\partial U_1}, \frac{\partial \mathcal{L}}{\partial U_2}\right]$，并计算梯度之和 $\frac{\partial \mathcal{L}}{\partial U_1} + \frac{\partial \mathcal{L}}{\partial U_2}$。这个梯度之和在物理上代表什么含义？
2. **Logit Soft-Capping 的反向梯度饱和诊断**：在 Gemma 2 自注意力软截断 $s_{\text{cap}} = C \cdot \tanh(s / C)$（其中 $C = 50.0$）中，写出 $\frac{\partial s_{\text{cap}}}{\partial s}$ 关于原始点积 $s$ 的导数表达式。若某个注意力头尚未加 QK-Norm，训练初期某对 token 的原始点积飙升至 $s = 250.0$，此时反向传播穿过软截断层的局部导数缩放因子变成多少？这会给 $W_Q, W_K$ 的参数更新带来什么隐患？

### 参考解答

1. **z-loss 梯度与整体平移恢复力计算**：
   - **概率与 $\log Z$**：因 $U_1 = U_2 = 100.0$，由平移不变性得 $[P_1, P_2] = [0.5,\; 0.5]$；配分函数对数为：
     $$
     \log Z = \ln(e^{100} + e^{100}) = 100 + \ln 2 \approx \mathbf{100.6931}
     $$
     对应的 z-loss 为 $\mathcal{L}_{\text{z-loss}} = 10^{-4} \times (100.6931)^2 \approx \mathbf{1.0139}$。
   - **不加 z-loss 的标准交叉熵梯度**：$\nabla_U \mathcal{L}_{\text{CE}} = [P_1 - 1,\; P_2 - 0] = [-0.5,\; +0.5]$，梯度之和为 $-0.5 + 0.5 = \mathbf{0.0000}$！（证明标准交叉熵只在相反方向拉开两个词的差距，在整体均值方向 $U_1 + U_2$ 上毫无约束力，两个 logits 的平均值永远卡在 $100$ 下不来）。
   - **加上 z-loss 后的总梯度**：代入 5.2 节公式 $\frac{\partial \mathcal{L}}{\partial U_k} = (P_k - \mathbb{I}[k=1]) + 2\alpha (\log Z) P_k$，其中附加项 $2 \times 10^{-4} \times 100.6931 \times 0.5 \approx +0.01007$：
     $$
     \nabla_U \mathcal{L}_{\text{total}} \approx [-0.5 + 0.01007,\; +0.5 + 0.01007] = \mathbf{[-0.48993,\; +0.51007]}
     $$
     此时梯度之和变为 $-0.48993 + 0.51007 = 2\alpha \log Z \approx \mathbf{+0.02014} > 0$！
   - **物理含义**：梯度之和正是总损失沿全一平移方向 $\mathbf{1} = [1, 1]^T$ 的方向导数 $\langle \nabla_U \mathcal{L}, \mathbf{1} \rangle$。正的方向导数意味着每做一步梯度下降，全体 logits 的均值都会被同步向下拉回，直到 $\log Z = 0$（即 $U$ 回落至 $[-\ln 2, -\ln 2]$ 附近）才停止收缩！

2. **软截断导数与梯度消失诊断**：
   - **求导**：利用 $(\tanh u)' = 1 - \tanh^2(u) = \text{sech}^2(u)$ 与链式法则：
     $$
     \frac{\partial s_{\text{cap}}}{\partial s} = C \cdot \left(1 - \tanh^2\!\left(\frac{s}{C}\right)\right) \cdot \frac{1}{C} = 1 - \tanh^2\!\left(\frac{s}{C}\right) = \frac{4}{\left(e^{s/C} + e^{-s/C}\right)^2}
     $$
   - **代入 $s = 250.0, C = 50.0$**：比值 $s / C = 5.0$，由于 $e^5 \approx 148.413$，可得：
     $$
     \frac{\partial s_{\text{cap}}}{\partial s} \approx 4 e^{-10} \approx 4 \times 4.54 \times 10^{-5} \approx \mathbf{1.82 \times 10^{-4}}
     $$
   - **隐患诊断**：虽然前向输出 $s_{\text{cap}} \approx 50.0$ 成功阻止了 Softmax 指数溢出，但该点已深陷 $\tanh$ 的水平渐近饱和死区，反向传播梯度被压缩了超过 **5,500 倍**（梯度消失），导致已经冲进大模长区间的 $W_Q, W_K$ 极难通过梯度信号自我修复回正常线性工作区；而 **QK-Norm** 从源头将向量归一化到超球面上，既锁死了点积上界，又没有 $\tanh$ 尾部死区，这也是实证上 `QK_norm` 困惑度优于单独 `soft_cap` 的重要机理之一。

### 本章小结

- **适用准则**：在大规模 BF16/FP8 预训练中，强烈推荐默认组合开启 **输出层 `z-loss`（$\alpha \in [10^{-5}, 10^{-4}]$）+ 注意力层 `QK-Norm`（基于 RMSNorm）**，并在高学习率超深模型中视情搭配第一章的 **Peri-Norm** 或残差外后归一化，以极小的开销换取平坦的梯度范数与更高的稳定学习率上限。
- **失效与边界**：① **QK-Norm 属于模型结构参数，推理部署时必须完整保留**；② **Logit Soft-Capping** 虽能兜底防溢出，但会限制注意力分布锐度并阻碍标准 FlashAttention 无缝调用，除非特定架构复现需求，一般不建议单独替代 QK-Norm。

---

## 第六章 注意力推理访存优化与长上下文混合架构演进

课程的最后十五分钟，Hashimoto 教授将视角从“如何训练模型”切换到**“训练完后如何低成本地向千万用户提供在线推理服务（Deployment & Serving）”**（原片 [01:14:00–01:28:35](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=4440)）。你会看到，现代大模型在注意力机制上的两项核心架构演进——**分组查询注意力（GQA/MQA）**与**局部滑动窗口 + 全局交替混合注意力（Interleaved Hybrid Attention）**，全都是被部署期的**显存带宽墙与长上下文二次方复杂度**倒逼出来的精妙解答。

### 6.1 Prefill 与自回归 Decode 的算术强度鸿沟：KV Cache 为什么卡在访存？

在云端部署大模型时，每一笔账单本质上都在为两样东西买单：**浮点运算次数（FLOPs）**与**高带宽显存读写字节数（Memory Accesses）**。让我们跟随课堂板书（原片 [01:15:00–01:19:25](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=4500)），严格推演同一个多头自注意力层在**训练/预填充阶段（Prefill）**与**自回归逐词生成阶段（Incremental Decode）**的算术强度剧变！

统一记课堂符号：$b$ 为批大小（Batch size），$n$ 为序列长度（课堂假定常见短中序列阶段 $n < d$，以突出主导项对比），$d$ 为主隐藏维度，$h$ 为注意力头数，$k = d / h$ 为单头维度：

1. **并行训练 / 提示词预填充阶段（Prefill，一次性并行处理全部 $n$ 个 token）**：
   - **总算术运算量（FLOPs）**：输入张量 $X \in \mathbb{R}^{b \times n \times d}$ 与投影矩阵相乘及注意力交互，主导量级为 $\mathcal{O}(b n d^2)$（长序列下另加 $\mathcal{O}(b n^2 d)$）；
   - **总显存搬运量（Memory Accesses）**：需读取激活张量 $X$（约 $b n d$）、读写各头注意力矩阵中间态（未做 FlashAttention 融合时约 $b h n^2$）以及一次性加载投影权重矩阵（约 $d^2$），总计为 $\mathcal{O}(b n d + b h n^2 + d^2)$；
   - **算术强度（Compute / Memory 比值）**：将分子分母同除以 $b n d^2$（利用 $h / d^2 = \frac{1}{d \cdot (d/h)} = \frac{1}{d k}$），在 $n$ 与 $d$ 同阶的简化渐近分析下，讲者给出了幻灯片（`01:16:30`）上的高算术强度表达式：

$$
\text{AI}_{\text{prefill}} = \frac{\text{FLOPs}}{\text{Memory}} \sim \mathcal{O}\!\left(\frac{b n d^2}{b n d + b h n^2 + d^2}\right) \longrightarrow \text{当单头维 } k \text{ 较大且批量 token 数 } b n \gg d \text{ 时，高达 } \mathcal{O}\!\left(\left(\frac{1}{k} + \frac{1}{b n}\right)^{-1}\right)
$$

只要单头维度 $k$（如 $128$）与总并发 token 数 $b \cdot n$ 足够大，分母中的两项都极小，算术强度轻松突破百级，**GPU 计算核心完全吃饱（Compute-Bound）**！

2. **自回归增量解码阶段（Decode，通过 KV Cache 逐个生成 $n$ 个 token）**：
   在线聊天生成时，模型根本无法并行变出未来的词，只能生成第 $t$ 个词、喂回模型、再生成第 $t+1$ 个词（讲者称之为“自回归语言建模的诅咒”）。为了避免每生一个新词都把前面所有历史词重新算一遍投影，系统必须把历史所有位置的键和值矩阵保存在显存中——即 **KV Cache**。
   现在核算生成完长度为 $n$ 的整段回复累计发生的总开销：
   - **累计总算术运算量**：与一次性算完一样，依然是 $\mathcal{O}(b n d^2)$；
   - **累计总显存搬运量（灾难发生了！）**：由于是分 $n$ 步一步步串行执行的，**每生成 1 个新 token，GPU 都必须把投影权重矩阵 $d^2$ 从 HBM 重新读一遍（$n$ 步累计变成 $n d^2$！），并且每一步都要把截至当前已缓存的历史 $K, V$ 矩阵全部从 HBM 读出来做点积（第 $t$ 步读 $b t d$，$n$ 步求和 $\sum_{t=1}^n b t d \sim \mathcal{O}(b n^2 d)$！）**：

$$
\text{Memory}_{\text{decode (total over } n \text{ steps)}} \sim \mathcal{O}\!\left(b n^2 d + n d^2\right)
$$

   - **增量解码算术强度崩塌**：用累计计算量 $b n d^2$ 除以累计访存量 $(b n^2 d + n d^2)$，分子分母同除以 $b n d^2$，立刻得到课堂幻灯片（`01:18:30`）上那条揭示推理瓶颈本质的核心公式：

$$
\text{AI}_{\text{decode}} = \frac{b n d^2}{b n^2 d + n d^2} = \left(\frac{n}{d} + \frac{1}{b}\right)^{-1}
$$

请盯紧括号里的这两项倒数阻力：第二项 $\frac{1}{b}$ 可以通过把许多用户的请求拼成大并发批次（Continuous Batching，增大 $b$）来摊薄；但**第一项 $\frac{n}{d}$ 与批大小 $b$ 完全无关！** 只要上下文长度 $n$ 拉长（比如 $n = 32,768$ 而模型维度 $d = 4,096$，则 $\frac{n}{d} = 8$），哪怕你拼出无穷大的批大小 $b \to \infty$，KV Cache 是每个用户请求各自独享、无法跨用户复用的，算术强度上限被死死卡在 $\frac{d}{n} = 0.125\text{ FLOP/Byte}$！昂贵的 H100 张量核心超过 99% 的时间都在干等 HBM 显存搬运 KV Cache！

### 6.2 MQA 与 GQA：用查询分组摊薄 KV 访存，逼近帕累托最优

既然症结死死卡在 $\frac{n}{d}$ 这一项（即“每步读取的 KV Cache 特征总宽度等于 $d = h \cdot k$”），破局思路便呼之欲出（原片 [01:19:25–01:23:00](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=4765)）：**保留全部 $h$ 个独立的查询头（Query Heads）维持多视角提问能力，但让多个查询头共享同一组键（Key）和值（Value）！**

1. **多查询注意力（Multi-Query Attention, MQA，Shazeer 2019）**：走向极致——全层所有 $h$ 个查询头**全局共享唯独 1 个键头和 1 个值头**（KV 特征宽度从 $h \cdot k = d$ 骤降 $h$ 倍至单头维度 $k = d/h$）！此时 $n$ 步累计读取 KV Cache 的访存项从 $b n^2 d$ 骤降为 $b n^2 k$，加上单步激活 $b n d$ 与权重加载 $n d^2$，解码算术强度立刻跃升为：

$$
\text{AI}_{\text{MQA}} \sim \mathcal{O}\!\left(\frac{b n d^2}{b n d + b n^2 k + n d^2}\right) = \mathcal{O}\!\left(\left(\frac{1}{d} + \frac{n}{d h} + \frac{1}{b}\right)^{-1}\right)
$$

原本致命的瓶颈项 $\frac{n}{d}$ 被直接除以了头数 $h$（例如 $h = 64$ 时缩小 **64 倍**）！

![MQA多查询注意力的共享KV缓存数据流与算术强度改进公式](assets/Lec03-Transformer架构演进与训练细节/mqa_kv_cache_arithmetic_intensity.png)

来源时间：[01:19:25–01:20:55](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=4765) — 读图要点：图中输入经 `QKV projection + split` 后，右侧保留叠放的多个黄色 `Q (per head)`，而中间只生成单份共享的 `K (shared)` 与 `V (shared)` 写入左侧粉红色 `K Cache` / `V Cache`，计算点积注意力时通过绿色虚线 `broadcast` 广播给所有查询头；底部红字标出了被头数 $h$ 除小的关键项 $\frac{n}{d h}$。

2. **分组查询注意力（Grouped-Query Attention, GQA，Ainslie et al. 2023）**：MQA 虽然把推理速度推到了极限，但在大规模模型上所有 64 个头挤用唯一一组 KV 会造成可感知的困惑度退化（如下左表 Shazeer 2019 所示，多头 `29.9` 退化至 MQA `30.2`）。**GQA** 在 MHA（$g = h$ 组）与 MQA（$g = 1$ 组）之间架起了平滑可调的桥梁：将 $h$ 个查询头均分为 $g$ 个小组（常见 $g = 8$，如 LLaMA-2/3 70B 的 64 个 Q 头共享 8 个 KV 头，每 8 个 Q 头共用 1 组 KV），此时 KV Cache 显存占用与带宽瓶颈项均按比例缩减为原来的 **$\frac{g}{h}$（即 $\frac{1}{8} = 12.5\%$）**！

观察下图右侧 Ainslie 等人（2023）的实测帕累托前沿曲线可见：当 GQA 分组数取 $g = 8$ 时，右下角每样本解码耗时（蓝色曲线）几乎与黄色虚线 **MQA 一样快**（远低于红色虚线 MHA），而右上角下游任务综合性能（蓝点 `GQA-XXL`）几乎与红点 **`MHA-XXL` 完全持平**！正是这种“既有 MHA 的高质量、又有 MQA 的高吞吐与省显存”的完美折中，使 **GQA** 成为了 LLaMA 3、Qwen 2.5/3、Gemma 2/3/4、Mistral、OLMo 2/3 等当今几乎所有主流开源模型的绝对标配。

![MQA困惑度微损数据与GQA兼顾MHA精度及MQA低延迟的实证曲线](assets/Lec03-Transformer架构演进与训练细节/mqa_gqa_pareto_benchmark.png)

来源时间：[01:21:45–01:23:00](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=4905) — 读图要点：左表（Shazeer 2019）显示同等规模下 MQA 的验证集 PPL 为 `30.2`（略逊于 MHA 的 `29.9`，但显著优于单纯砍小隐藏维度的 MHA 变体 `30.9`–`31.2`）；右上散点图中 `GQA-XXL` 独占左上角“高性能 + 极低耗时（`< 0.5 ms`）”的帕累托最优区；右下折线图显示只要 GQA 组数控制在 `1`–`8` 组以内，推理耗时几乎贴着 MQA 底线，直到 32–64 组才急剧飙升至 MHA 的高延迟。

> [!note] 国产大模型前沿延伸：DeepSeek-V2/V3 的多头潜在注意力（MLA）
> **延伸解释**（课堂 `01:21:30` 幻灯片底部特别点名 `More recently – MLA (multihead latent attention) from deepseek v2`，结合 `diy-llm` 补充）：比 GQA 更进一步，**DeepSeek-V2 / V3** 提出了**多头潜在注意力（MLA）**。它不再硬性削减 KV 头数，而是将所有头的 $K, V$ 联合低秩下投影为一个极窄的潜在向量 $c_t^{KV} = x_t W^{DKV} \in \mathbb{R}^r$（$r \ll d$，如 $r = 512$），推理期只缓存这一个低维潜向量 $c_t^{KV}$ 和一小段解耦的共享 RoPE 键向量 $k_t^R$；更绝的是，解码时通过**矩阵吸收（Matrix Absorption）**将上投影矩阵 $W^{UK}$ 直接乘进查询矩阵 $W^Q$、将 $W^{UV}$ 乘进输出矩阵 $W^O$，**无需在显存中解压还原庞大的 $K, V$**，一举将 KV Cache 削减了 **93.3%**，同时表达能力甚至反超标准 MHA！

### 6.3 2025–2026 长上下文新范式：滑动窗口与局部—全局交替注意力

即便 GQA 或 MLA 把 KV Cache 压小了数倍，当上下文长度 $n$ 从 `4K` 迈向 `128K`、`256K` 乃至 `1M`（百万 token）时，全注意力（Full Attention）每层 $\mathcal{O}(n^2)$ 的计算复杂度与线性增长的全量历史扫描依然难以承受。

早期的研究者（如 Child et al., 2019 *Sparse Transformer*、GPT-3 以及 Mistral 7B）曾尝试过**滑动窗口注意力（Sliding Window Attention, SWA）**：强制每个位置 $t$ 只关注它前面固定窗口宽度 $W$（如 $W = 4096$）以内的局部邻近 token，单层计算复杂度立刻降为线性的 $\mathcal{O}(n \cdot W)$，且 KV Cache 只需维护容量恒为 $W$ 的环形缓冲区！虽然第 $l$ 层只能直接看到 $W$ 个词，但随着层数堆叠，信息像卷积感受野一样逐层接力传递，$L$ 层叠加后的理论感受野可达 $L \times W$。然而实证很快发现：**如果全网每一层都只用滑动窗口，模型在“大海捞针（Needle-in-a-Haystack）”等精确远距跨段检索任务上会严重丢信息！**

由此，2024 至 2026 年的开源大模型界迎来了长上下文架构最火热的新共识——**“局部廉价层 + 全局全注意力层按固定比例交替堆叠（Interleaved Local and Global Attention）”**（原片 [01:25:01–01:28:35](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=5101)）：

1. **Cohere Command R / Command A 的 `3:1` 交替与全局 NoPE 创新**：如下图所示，Cohere 在 **Command A** 中每 4 个 Transformer 块组成一个循环周期——**前 3 层使用带 RoPE 的局部滑动窗口注意力（SWA，窗口 4096）**负责低成本提取短距语法与局部上下文，**第 4 层使用不加任何位置编码（NoPE, No Positional Embedding）的全局全注意力（Full Attention）**负责跨全篇 256K 上下文做无距离衰减的全局集合信息聚合！如此一来，全网 **75% 的层免除了长序列 KV Cache 膨胀与 $\mathcal{O}(n^2)$ 算力开销**，仅靠 25% 的全局锚点层就保住了满血的远距检索精度；

![Cohere Command A每四层交替3层局部SWA与1层全局NoPE注意力的架构图](assets/Lec03-Transformer架构演进与训练细节/command_a_interleaved_attention.png)

来源时间：[01:25:50–01:27:30](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=5150) — 读图要点：图中 `Transformer Block 1, 2, 3` 均标注 `Self-Attention (SWA)`（右侧展开框注明 `Grouped-query attention` + `RoPE positional embeddings`），而 `Transformer Block 4` 标注 `Self-Attention (Full)`（右侧展开框注明 `No positional embeddings`，即 NoPE），整体按 `3:1 ratio` 循环堆叠。

2. **2025–2026 全行业井喷采纳（LLaMA 4、Gemma 4、OLMo 3 与 Qwen 3.5）**：在整场讲座的倒数第二页幻灯片上（见下图），Hashimoto 教授并列展示了最新一代开源旗舰对这一混合交替范式的演化：
   - **Gemma 4**（左图）：每 **4 层或 5 层局部滑动窗口注意力（Local Attention）配 1 层全局注意力（Global Attention，且最后一层恒为全局层）**；全局层采用前文 3.3 节讲过的 **P-RoPE**（大底数部分维度旋转）并支持极致的键值共享优化；
   - **OLMo 3**（中表）：在技术配置表中集齐了本讲前面学过的所有现代最佳实践——`Z-loss weight = 10^-5`，`Layer norm applied to: Outputs`（残差外后归一化），**`Sliding window attention: 3/4 of layers; 4,096 tokens`**（即严格的 `3:1` 交替），并在其余 1/4 的全局注意力层上启用 **`YaRN`** 缩放与高底数 **`RoPE` $\theta = 5 \cdot 10^5$**！
   - **Qwen 3.5 / Qwen 3 Next**（右图）：迈出了更大胆的跨架构融合步伐——同样采用 **`3:1` 交替比例**（图中左侧标注 `3x` 与 `1x`），但它没有用滑动窗口做那 3 层廉价层，而是用线性时间复杂度的状态空间/门控增量法则模块 **`Gated DeltaNet`（3 层）** 与 **`Gated Scaled Dot-Product Attention`（1 层，内置 Partial RoPE 与 Zero-Centered RMSNorm）** 交替堆叠，并全部接入混合专家（Mixture of Experts）前馈层！这也为我们下一讲（[Lec04-注意力替代方案与混合专家模型(MoE)](Lec04-注意力替代方案与混合专家模型(MoE).md)）埋下了完美的伏笔。

![Gemma 4、OLMo 3与Qwen 3.5三大前沿模型的混合交替注意力配置对比](assets/Lec03-Transformer架构演进与训练细节/gemma4_olmo3_qwen35_hybrid.png)

来源时间：[01:27:35–01:28:35](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=5255) — 读图要点：左图展示 `Gemma 4` 的多局部层夹一全局层（配 `p-RoPE`）拓扑；中表直接晒出 `Olmo 3` 的完整核心超参数清单（`10^-5` z-loss、`3/4` 层 4096 滑窗、全局层 YaRN、$\theta = 5\cdot 10^5$、输出端归一化）；右图展示 `Qwen 3.5 / Qwen 3 Next` 将 `3x Gated DeltaNet` 与 `1x Gated Attention (Partial RoPE + QK Zero-Centered RMSNorm)` 融合的混合架构图。

### 自测

某工程团队正在部署一个 **32 层**、主维度 $d_{\text{model}} = 4096$、查询头数 $h = 32$、单头维度 $d_{\text{head}} = 128$ 的长上下文大模型，采用 **BF16 精度（每个浮点数占 `2 Bytes`）** 存储 KV Cache，服务单个用户的一篇超长文档，总序列长度为 $n = 131,072$（即 `128K` tokens，批大小 $b = 1$）：

1. **三代架构的 KV Cache 显存占用精确核算**：
   - **方案 A（原始全层 MHA）**：全部 32 层均为标准多头注意力（$h_{kv} = 32$）且缓存完整 `128K` 长度；
   - **方案 B（全层 GQA-8）**：全部 32 层均改为 $g = 8$ 组的分组查询注意力（$h_{kv} = 8$），缓存完整 `128K` 长度；
   - **方案 C（OLMo 3 / Command A 风格：`3:1` 滑窗交替 + GQA-8）**：全部 32 层均使用 GQA-8（$h_{kv} = 8$），其中 **$\frac{3}{4}$ 的层（24 层）为窗口宽度 $W = 4,096$ 的滑动窗口注意力**（推理期环形缓存仅需保留最近 $4,096$ 个 token 的 KV），**仅 $\frac{1}{4}$ 的层（8 层）为全局全注意力**（缓存完整 `128K` 长度）。
   请以 **GiB**（$1\text{ GiB} = 2^{30}\text{ Bytes} = 1024^3\text{ Bytes}$）为单位，精确计算出方案 A、B、C 各自所需的 KV Cache 显存大小，以及方案 C 相比方案 A 总共削减了百分之多少的 KV 显存？
2. **解码算术强度瓶颈量化**：在 `128K` 上下文末尾生成下一个新 token 时（$n = 131,072, d = 4096, b = 1$），对比方案 A（全注意力 MHA，瓶颈项倒数含 $\frac{n}{d}$）与方案 B（全注意力 GQA-8，KV 宽度缩小 $4$ 倍，瓶颈项由 $\frac{n}{d}$ 降为 $\frac{n}{4d}$），请分别计算公式 $\left(\frac{n_{\text{eff}}}{d} + \frac{1}{b}\right)^{-1}$ 给出的理论渐近算术强度指标值（保留三位小数）。

### 参考解答

1. **三代架构在 128K 上下文下的 KV Cache 显存精确核算**：
   - 单层、单 token 在 $h_{kv}$ 个键值头下的 KV Cache 字节数通用公式为（注意同时包含 Key 和 Value 两个张量，故有因子 `2`；BF16 每元素 `2 Bytes`）：
     $$
     \text{Bytes per (layer, token)} = 2_{\text{(K\&V)}} \times h_{kv} \times d_{\text{head}} \times 2\text{ Bytes}
     $$
   - **方案 A（32 层全量 MHA，$h_{kv} = 32$，$n = 131,072 = 2^{17}$）**：
     单层单 token 字节数 $= 2 \times 32 \times 128 \times 2 = 16,384 = 2^{14}\text{ Bytes}$。
     跨 $32 = 2^5$ 层、$2^{17}$ 个 token 的总字节数为：
     $$
     \text{Mem}_A = 2^5 \times 2^{17} \times 2^{14}\text{ Bytes} = 2^{36}\text{ Bytes} = \frac{2^{36}}{2^{30}}\text{ GiB} = \mathbf{64.0\text{ GiB}}
     $$
     （惊人诊断：仅服务 $b = 1$ 个用户的 KV Cache 就吃掉了整整 **64 GiB**，加上 7B/8B 权重本身约 16 GiB，单张 80GB A100/H100 显卡已被彻底塞爆，无法并发第二个请求！）
   - **方案 B（32 层全量 GQA-8，$h_{kv} = 8$）**：
     由于 $h_{kv}$ 从 $32$ 降至 $8$（缩小 $4$ 倍），显存直接除以 $4$：
     $$
     \text{Mem}_B = \frac{64.0}{4} = \mathbf{16.0\text{ GiB}}
     $$
   - **方案 C（24 层 `W=4096` 滑窗 GQA-8 + 8 层 `128K` 全局 GQA-8）**：
     - 8 个全局 GQA-8 层（每层存 $131,072$ tokens，每层占 $16.0 / 32 = 0.5\text{ GiB}$）：$8 \times 0.5 = \mathbf{4.0\text{ GiB}}$；
     - 24 个局部滑窗 GQA-8 层（每层环形缓冲区最多只存 $W = 4,096 = \frac{1}{32} \times 131,072$ 个 tokens，故每层仅占 $\frac{0.5}{32} = 0.015625\text{ GiB}$）：$24 \times 0.015625 = \mathbf{0.375\text{ GiB}}$；
     - 合计总显存：
       $$
       \text{Mem}_C = 4.0 + 0.375 = \mathbf{4.375\text{ GiB}}
       $$
   - **总削减比例**：相比方案 A 的 $64.0\text{ GiB}$，方案 C 削减了 $\frac{64.0 - 4.375}{64.0} = \frac{59.625}{64.0} \approx \mathbf{93.16\%}$（显存缩小为原来的 **$\frac{1}{14.6}$**）！
   - **常见错解诊断**：① 漏乘 K 和 V 的因子 `2` 或漏乘 BF16 的 `2 Bytes`；② 误以为滑动窗口层在生成到 `128K` 时仍需保留前 `124K` 的过期 KV——实际上滑窗层永远不会回头关注窗口 $W$ 之外的历史 token，工程上使用固定大小 $W$ 的滚动覆盖缓冲区（Rolling Buffer）即可。

2. **渐近算术强度对比计算**：
   - **方案 A（MHA）**：$\frac{n}{d} = \frac{131,072}{4,096} = 32.0$，代入 $b = 1$ 得：
     $$
     \text{AI}_{\text{metric}, A} = \left(32.0 + \frac{1}{1}\right)^{-1} = \frac{1}{33.0} \approx \mathbf{0.030}
     $$
   - **方案 B（GQA-8）**：KV 访存缩减 $4$ 倍，该项降为 $\frac{32.0}{4} = 8.0$，代入 $b = 1$ 得：
     $$
     \text{AI}_{\text{metric}, B} = \left(8.0 + \frac{1}{1}\right)^{-1} = \frac{1}{9.0} \approx \mathbf{0.111}
     $$
     仅靠 GQA-8 就将单并发长序列下的渐近算术强度指标提升了 **3.67 倍**；若再增大并发批大小 $b$ 并叠加上方案 C 的 `3:1` 滑窗（使 75% 层的有效缓存长度固定在 $W = 4096 = d$，即 $\frac{W}{4d} = 0.25$），局部层的算术强度更是能进一步跃升数十倍！

### 本章小结

- **适用准则**：现代大模型注意力层应无条件以 **GQA**（常见查询与键值头比 $4:1$ 至 $8:1$）或 **MLA** 替代传统 MHA 以破除自回归解码的 KV Cache 访存带宽墙；当目标上下文超过 `32K`–`128K` 时，采用 **`3:1` 至 `5:1` 的“局部滑动窗口（或线性注意力）+ 全局注意力”交替堆叠架构**，可在几乎不损全局检索能力的前提下削减 70% 以上的长序列缓存与二次方计算开销。
- **失效与边界**：纯粹的单一滑动窗口模型无法胜任跨窗口精确事实检索（必须保留至少 15%–25% 的全局注意力锚点层，且通常让网络最后一层保持全局注意力）；使用全局 NoPE 层时需通过充足的长文本训练让模型学会基于内容匹配做远距聚合。

---

## 总结与延伸

### 讲者收尾核心观点提炼

在讲座收尾阶段（原片 [01:28:25–01:29:02](https://www.bilibili.com/video/BV1msTD6CE6j?p=3&t=5305)），Tatsunori Hashimoto 教授再次调出了那张横跨近十年的大模型架构全景大表，给出了两点极具洞察力的总结：

1. **基础主干已高度收敛，默认配方非常可靠且宽容**：纵观数十个顶尖大模型，尽管表面论文汗牛充栋，但关于“残差外归一化（Pre-Norm / Peri-Norm）+ 无偏置 RMSNorm + 无偏置 SwiGLU/GeGLU（$\frac{8}{3}d$）+ 串行块 + RoPE + GQA + QK-Norm / z-loss + 标准宽深比（~100–128）”这套现代主干配方，全行业已形成坚实共识。大多数量纲超参数都落在宽阔平坦的低敏感盆地内，无需在细枝末节的倍率微调上盲目烧算力；
2. **真正的创新前沿正集中在“长上下文混合架构”与“系统—算法协同”**：当前各家旗舰模型真正拉开差异的战场，已经转移到了如何突破超长上下文的显存与计算瓶颈（如局部 SWA / 线性状态空间模型与全局注意力的混合交替比例、P-RoPE / NoPE 位置策略）以及面向多语言/多模态的大词表分词设计上。

### 现代大模型架构演进全景对照与速查表

为了方便独立复现与工程备查，下面将 2017 年原始 Vaswani Transformer 与 2024–2026 年现代工业界黄金共识配方浓缩为一张全景对照表：

| 核心维度 | 2017 原始 Transformer 基线 | 2024–2026 现代主流共识配方 | 演进背后的第一性驱动力 |
| :--- | :--- | :--- | :--- |
| **归一化拓扑** | 残差主干内 **Post-LN**：$\text{LN}(x + F(x))$ | 残差外 **Pre-Norm**；超深模型兴起 **Peri-Norm**（Gemma 2/3）或**残差外 Post-Norm**（OLMo 2/3） | 保持残差主干恒等梯度直通（雅可比含单位阵 $I$），消除底层梯度衰减与 Warm-up 脆弱性 |
| **归一化算子** | **LayerNorm**（减均值 + 除标准差 + $\gamma, \beta$） | **RMSNorm**（仅除均方根 + 缩放 $\gamma$，无均值无 $\beta$） | 归一化仅占 0.17% FLOPs 却占 25.5% 运行时；省去均值归约与 $\beta$ 搬运直接换取约 5% 整网免费加速 |
| **线性层偏置** | 全部线性层与 LN 均带偏置项 $b, \beta$ | **全面去偏置（Bias-Free）**（仅 Qwen2.5 等极个别保留 QKV 偏置） | 削减低算术强度访存与跨序列梯度归约开销，同时改善超大规模 BF16 优化稳定性 |
| **FFN 与激活** | 双矩阵 **ReLU**（或 GPT-3 的 GELU），$d_{\text{ff}} = 4d$ | 三矩阵门控 **SwiGLU**（LLaMA/Qwen/DeepSeek）或 **GeGLU**（Gemma），$d_{\text{ff}} \approx \frac{8}{3}d$（对齐 256 倍数） | 乘性动态门控在严格同参数（$8d^2$）同 FLOPs（$16d^2$）下稳定降低预训练损失 |
| **块内拓扑** | **串行层**（先 Attention 后 FFN） | **主流回归串行层**（仅 PaLM、Command A 等少数用并行层） | 串行层保留单层内“先跨词路由汇聚、当层立刻经 MLP 非线性推理”的完整复合深度 |
| **位置编码** | 输入端相加的正余弦或绝对位置向量 | 每层注意力点积前对 $Q, K$ 施加 **RoPE**（或全局层 **P-RoPE / NoPE**） | 正交旋转保范且严格消去绝对交叉项，使内积 $q_m'^T k_n' = q_m^T R(n-m) k_n$ 纯粹依赖相对距离 |
| **尺寸超参数** | $d_{\text{model}}=512, h=8, d_k=64$，词表 37K | $d_k \in \{128, 256\}$，头总维 $\approx d_{\text{model}}$，宽深比 $d_{\text{model}}/n_{\text{layer}} \approx 100\text{–}128$，多语言词表 `100K`–`260K` | 在缩放定律平坦最优盆地内，兼顾 Tensor Parallelism 切分效率、防流水线气泡与消除多语言分词税 |
| **正则与权重衰减** | `Dropout = 0.1`，无解耦权重衰减 | **`Dropout = 0`**，保留 **`Weight Decay = 0.1`** 配余弦/退火学习率 | 单轮万亿 token 无过拟合；权重衰减通过约束 $\lVert W \rVert_F$ 维持高有效学习率并在退火期探底更优极小值 |
| **训练稳定性** | 仅靠梯度裁剪与漫长 LR Warm-up | 输出层 **`z-loss`**（$\alpha \log^2 Z$）+ 注意力点积前 **`QK-Norm`**（Gemma 2 另探 Soft-Capping） | 消除输出 Softmax 常数偏移自由度，并用柯西—施瓦茨上界 $\sqrt{d_k}$ 锁死注意力 logits，根治尖峰 |
| **推理与长上下文** | 标准 MHA（$h_{kv}=h$），全层密集 $\mathcal{O}(n^2)$ | **GQA**（或 DeepSeek **MLA**）+ **`3:1`/`4:1` 局部滑窗（或线性块）与全局注意力交替** | 将解码期致命的 $\frac{n}{d}$ KV 访存阻力缩小 $h/g$ 倍，并削减 75%+ 层的长序列缓存与二次方算力 |

#### 跨章节高频概念与核心公式速查表

| 核心概念 / 公式 | 首次解决的核心痛点 | 关键数学表达式 / 不变量 | 极易混淆的误区提醒 | 正文定位 |
| :--- | :--- | :--- | :--- | :--- |
| **干净残差流** | 深层网络底层梯度指数消失 | $\frac{\partial x_L}{\partial x_l} = I + \sum_{k=l}^{L-1} \frac{\partial g_k(x_k)}{\partial x_l}$ | OLMo 2 的“Post-Norm”在残差支路内，主干依然干净直通 | 1.1–1.2 节 |
| **RMSNorm** | 统计归一化低算术强度高耗时 | $y = \frac{x}{\sqrt{\frac{1}{d}\lVert x \rVert_2^2 + \varepsilon}} \odot \gamma$，$\lVert y_{\gamma=\mathbf{1}} \rVert_2 = \sqrt{d}$ | BF16 下必须先转 FP32 求平方均值，否则大激活平方直接上溢 | 1.3 节 |
| **SwiGLU 缩维对齐** | 三矩阵门控导致参数暴涨 50% | $d_{\text{ff}} = M \lceil \frac{8 d_{\text{model}}}{3 M} \rceil$，$P_{\text{FFN}} \approx 8 d_{\text{model}}^2$ | 实现时应将 $W, V$ 拼成 `2 * d_ff` 单次 GEMM 后 `chunk(2)` | 2.2 节 |
| **RoPE 相对内积** | 加性位置编码产生绝对位置交叉项 | $(R(m\theta)q)^T (R(n\theta)k) = q^T R((n-m)\theta)k$ | 必须每层仅对 $Q, K$ 旋转（严禁旋 $V$）；相邻与半切配对不可混用 | 3.2–3.3 节 |
| **BPB（每字节比特）** | 词表不同导致单 token PPL 失真 | $\text{BPB} = \frac{N_{\text{tok}} \cdot \mathcal{L}_{\text{CE}}(\text{nats})}{B_{\text{bytes}} \cdot \ln 2}$ | 大词表模型的单 token Loss 天然偏高，必须折算回字节基数对比 | 4.3 节 |
| **z-loss 与 QK-Norm** | 输出层与注意力层 Softmax 数值爆炸 | $\mathcal{L}_z = \alpha \log^2 Z$；$\lvert \tilde{q}^T \tilde{k}/\sqrt{d_k} \rvert \le \sqrt{d_k}$ | z-loss 仅用于训练损失；**QK-Norm 含温度缩放参数，推理期严禁移除** | 5.2–5.3 节 |
| **解码算术强度与 GQA** | 自回归生成每步重读全量 KV Cache | $\text{AI}_{\text{decode}} \sim \left(\frac{n \cdot g}{d \cdot h} + \frac{1}{b}\right)^{-1}$ | 增大批大小 $b$ 只能摊薄权重读取 $\frac{1}{b}$，无法消除请求独享的 $\frac{n}{d}$ 项 | 6.1–6.2 节 |

### 跨章综合应用与下一讲衔接

现在，假设让你作为主架构师，从零写出一份 **8B 规模、支持 128K 长上下文的多语言开源基座模型** 的完整架构设计说明书，本讲六个章节的知识便严丝合缝地咬合成了一套闭环工程方案：

- **主干尺寸与分布式友好度（第四章）**：选定 $n_{\text{layer}} = 32$ 层，$d_{\text{model}} = 4096$（宽深比恰好 $4096 / 32 = 128$，单机 8 卡张量并行完美整除），查询头 $h = 32$，单头维度 $d_{\text{head}} = 128$，多语言词表 $|V| = 152,064$（对齐 128 倍数），全程 `Dropout = 0`、`Weight Decay = 0.1`；
- **块内组件与参数守恒（第一、二、三章）**：采用串行块 + 残差外双归一化（或 Pre-RMSNorm）+ 全网线性层无偏置；FFN 采用融合 `gate_up_proj` 的 **SwiGLU**，$d_{\text{ff}} = 256 \times \lceil \frac{8 \times 4096}{3 \times 256} \rceil = 11,008$（若省下 GQA 参数亦可扩至 `14,336` 即 $3.5\times$）；每层注意力对 $Q, K$ 施加高底数 **RoPE**；
- **长程稳定与推理提速（第五、六章）**：输出层开启 $\alpha = 10^{-5} \log^2 Z$ 的 **z-loss**，每层注意力点积前加入基于 FP32 均方归约的 **QK-Norm**；注意力头采用 **GQA-8**（$h_{kv} = 8$），并按 **`3:1` 比例交替堆叠 24 层 `W=4096` 滑动窗口注意力与 8 层全局全注意力**，将 128K 单用户推理 KV Cache 从 64 GiB 压至仅 4.375 GiB！

在彻底吃透了“标准稠密自注意力 Transformer”的极致形态之后，我们自然来到了课堂结尾 Qwen 3.5 架构图所预示的两大新边界：① 如果连滑动窗口都不用，直接用**线性时间状态空间模型（SSM，如 Mamba-2、Gated DeltaNet）**替代自注意力会怎样？② 如果想把模型的总知识容量再扩大 10 倍，同时让每个 token 的激活计算量依然停留在 8B 级别，又该如何把稠密 SwiGLU FFN 拆分为**稀疏激活的混合专家模型（Mixture of Experts, MoE）**？请继续学习下一讲：[Lec04-注意力替代方案与混合专家模型(MoE)](Lec04-注意力替代方案与混合专家模型(MoE).md)。
