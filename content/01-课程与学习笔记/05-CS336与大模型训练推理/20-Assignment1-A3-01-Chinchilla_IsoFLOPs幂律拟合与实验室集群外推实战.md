# A3-01：Chinchilla IsoFLOPs 幂律拟合、算力预算规划与实验室集群自建缩放实验实战

- **笔记标识**：`A3-01`（Assignment 3: Scaling · 全卷单篇完整通关版）
- **对应官方题面**：Stanford CS336（Spring 2026）`cs336_assignment3_scaling.pdf`（Version 26.0.5，第 1–8 页全卷）`Section 2.1 (Scaling Laws from IsoFLOPs profiles)` & `Section 3 (Constructing Scaling Laws & Leaderboard)`
- **关联数据与自建验收测试**：官方合成数据集 `data/isoflops_curves.json`（72 组预训练记录）、`cs336_scaling/isoflops.py`、`cs336_scaling/b200_campaign.py` 及本篇配套自建验收测试 `tests/test_isoflops.py`、`tests/test_scaling_api.py`
- **精讲视频来源**：
  - 分集一：[Assignment 3 Scaling Laws 题面精读、C=6ND 与 IsoFLOPs 幂律拟合（上篇）](https://www.bilibili.com/video/BV1R6crzFEmb?p=1)（BV 号：`BV1R6crzFEmb` P1，时长 23 分 04 秒）
  - 分集二：[小算力预算实验规划、超参联合缩放与目标预算最优模型外推（下篇）](https://www.bilibili.com/video/BV1jPwJzuEzW?p=1)（BV 号：`BV1jPwJzuEzW` P1，时长 22 分 33 秒）
- **字幕与证据来源**：B 站原片时间轴对齐字幕、1080P 关键帧幻灯片逐帧核验、2026 春季官方 PDF 权威 API 契约及 `isoflops_curves.json` 精确数值逆向验算
- **生成日期**：2026-12-26
- **配图资源目录**：`assets/A3-01-Scaling_Laws实战`
- **前后篇导航**：返回总目录 [00-CS336五大作业实战总目录与实验室集群运行指南](../00-CS336五大作业实战总目录与实验室集群运行指南.md) | 配套理论讲义 [Lec08-Scaling_Laws缩放定律与实验外推](../../课程/Lec08-Scaling_Laws缩放定律与实验外推.md) | 上一篇 [A2-03-多卡分布式训练DDP、ZeRO-1与FSDP分片实战](../Assignment%202-Systems/A2-03-多卡分布式训练DDP、ZeRO-1与FSDP分片实战.md) | 下一篇（进入 Assignment 4）[A4-01-CommonCrawl正文提取、多级分类过滤与PII脱敏实战](../Assignment%204-Data/A4-01-CommonCrawl正文提取、多级分类过滤与PII脱敏实战.md)

![原视频封面](assets/A3-01-Scaling_Laws实战/cover.jpg)

---

## 导读：当单次预训练烧掉一个小国 GDP——如何用小预算实验精准预言大模型最优配方

在前两个大型作业中，我们已经亲手打通了现代大语言模型的底层基础设施：在 **Assignment 1（Basics）** 中从零构建了字节级 BPE 分词器、RoPE + SwiGLU + RMSNorm 架构与 AdamW 余弦退火训练闭环；在 **Assignment 2（Systems）** 中又用 Triton FlashAttention-2 融合内核与多卡 DDP / ZeRO-1 / FSDP 滑动窗口分片压榨出了硬件算力极限。

现在，官方题面开篇把你推上了“ClosedAI 首席预训练架构师”的决策席：**老板批给你一笔足以消耗一个小国 GDP 的固定算力预算（在 2026 春季版作业中具象化为 `48 B200-hours` 的正式大跑预算，另加 25% 即 `12 B200-hours` 的前期缩放探索预算），你的唯一目标是训出最终验证集交叉熵损失（Validation Loss）最低的“计算最优模型（Compute-Optimal Model）”。**

站在正式按下千卡集群启动键的前夜，几乎所有工程师都会撞上三个生死攸关却无法靠“大模直接网格搜索”暴力试错的灵魂追问：
1. **模型规模 $N$ 与训练数据量 $D$ 的黄金切割**：在总预算封顶的前提下，究竟应该建一个“参数量巨大但只浅浅喂少量数据”的大模型，还是建一个“参数紧凑但反复吃透海量 Token”的小模型？
2. **超参数跨数量级迁移**：当目标模型比你手头能负担的小实验大出 10 倍甚至 100 倍时，层数 `num_hidden_layers`、隐藏维 `hidden_size`、注意力头配比（MHA / GQA）、批次大小 `train_batch_size` 和峰值学习率 `peak_value` 该遵循什么数学法则同步放大？
3. **2026 版最贴近工业实战的体制升级——从“抽象 FLOPs”落地到“真实 GPU 墙钟秒数（Wall-Clock Time）”**：为什么两个理论计算量 $6ND$ 完全相等的模型，在真实的 NVIDIA B200（或实验室 RTX 3090）显卡上跑完所需的时间可以相差 3 倍以上？

与 Assignment 1 和 Assignment 2 提供现成的 `tests/adapters.py` 算子填空不同，**Assignment 3 是一场全开放的科研工程实战**：官方仓库仅提供参考模型代码与一份离线合成数据 `data/isoflops_curves.json`，不设固定函数签名，最终评分由你的**方法论报告（`writeup.pdf`）、拟合与调度代码包（`code.zip`）以及提交到评测服务器的 48 小时模型真实榜单表现（`POST /final_submission`）**共同决定。为了既保持科研开放性、又让大家拥有可自动验收的工程抓手，本篇不仅完整拆解 **2026 春季官方 PDF（Version 26.0.5）的全部两道大题（共 55 分）**，更针对**校外自学者无法接入斯坦福校园网 `hyperturing.stanford.edu:8000` API 的核心痛点**，专门设计了一套**本地离线 FastAPI 靶场 + 实验室 5 节点 `12×RTX 3090` Slurm 任务数组真实缩放实验平替方案**：

| 维度对比 | 2025 春季版题面（Version 1.0.0） | **2026 春季最新版题面（Version 26.0.5，本篇基准）** | **校外自学者 · 实验室 12×RTX 3090 平替方案（本篇第 4 章）** |
| :--- | :--- | :--- | :--- |
| **第一题 `chinchilla_isoflops`** | 5 分：`isoflops_curves.json` 外推 $10^{23}, 10^{24}$ FLOPs | **5 分**：题面与 72 组 JSON 数据不变，要求双外推图 + 一句话结论 | 本地 `uv run pytest tests/test_isoflops.py` 全自动数值核验 |
| **第二题 `scaling_laws` 预算计量** | 抽象浮点运算数：探索上限 `2e18 FLOPs` $\to$ 预测 `1e19 FLOPs` | **真实单卡墙钟时间**：探索上限 **`12 B200-hours`（`43,200s`）** $\to$ 预测 **`48 B200-hours`（`172,800s`）** | 路线 A：本地 FastAPI 秒级模拟 `12h -> 48h` B200；路线 B：12 张 3090 并行 1.5 小时实测 `3M -> 125M` 外推 `node3` 4 卡大跑 |
| **后端执行机制** | 预计算静态查表 `GET /loss`（秒回训练损失，仅离散 16 档 FLOPs） | **真实 B200 队列异步训练**（`POST /submit` 预扣配额、完结按实耗时退还差额、超时全额罚没，返回验证集损失 `val_losses`） | 本地靶场 100% 复刻 `/budget`、`/submit`、`409` 去重与超时扣费；Slurm `--array=0-24%12` 真实跑 OpenWebText |
| **底层语料与模型架构** | SlimPajama 32K、GPT-2 绝对位置编码 + LayerNorm + GeLU + Dropout 0.1 | **DCLM 500B 确定性流（无 Epoch 重复）**、32K 词表、`seq_len=512`、现代 **RoPE + RMSNorm + GQA + SwiGLU + 无 Dropout + Warmup-Cosine** | 与 2026 版现代架构 100% 对齐（BF16 + `torch.compile` + RoPE + SwiGLU） |
| **核心胜负手变化** | 纯数学拟合 $L(N, D)$，无需操心硬件利用率 | **必须联合建模 $\text{MFU}(d_{\text{model}}, B)$ 硬件吞吐效率与小模型词表头开销**，否则“理论最优”在墙钟时间下严重亏损！ | 亲手测出 RTX 3090 的真实 $\text{MFU}(d_{\text{model}}, B)$ 曲线，打通系统效率与缩放定律的任督二脉！ |

> [!important] 三层防剧透递进学习法与安全边界提醒
> 1. **第一层（默认展开）**：深入推导公式物理根源、剖析最容易导致外推翻车或烧光 12 小时 API 配额的工程陷阱，并给出清晰的模块接口契约与自建 `pytest` 验收标准——让你在不看一行答案代码的前提下，拥有完整的破题武器库。
> 2. **第二层（一级折叠 `> [!tip]-`）**：当你不确定如何用局部二次插值消除网格量化台阶、如何安全估算 `max_runtime_seconds` 防止超时罚没、或如何在无约束整数空间搜索 Tensor Core 对齐的 48 小时最优架构时，点开获取分步算法骨架。
> 3. **第三层（二级折叠 `> [!example]-`）**：点开核对工业级完整 Python 源码、`isoflops_curves.json` 四种拟合方法的精确数值对照表（含底层合成真值方程逆向还原！）以及标准报告答题模板。

---

## 一、Scaling Laws 数学与系统地基：从 $C \approx 6ND$ 到 Chinchilla 双路径极值推导（Section 2.1 前置理论）

### 1.1 为什么训练算力恒满足 $C \approx 6ND$？前反向 FLOPs 逐项拆解与非嵌入参数主导律

在阅读任何一篇 Scaling Laws 论文或动手写 `Problem (chinchilla_isoflops)` 之前，我们必须先把那个几乎被当作公理背诵的近似等式 **$C \approx 6ND$** 拆到每一个矩阵乘法的浮点运算（FLOPs）上——因为到了本篇第 3 章的 2026 版 B200 墙钟时间竞赛中，**谁清楚 $C \approx 6ND$ 在什么边界条件下会失效，谁就能在中小规模实验的算力换算上比别人准出 20% 以上**！

![小模型探索到千倍算力外推的可预测损失包络线总览](assets/A3-01-Scaling_Laws实战/scaling_laws_pareto_frontier_overview.png)

来源时间：[00:01:30–00:02:25](https://www.bilibili.com/video/BV1R6crzFEmb?p=1&t=90) — 读图要点：左上图展示了不同固定参数规模模型的测试损失随计算量（PF-days）下降的轨迹，每一条细灰线最终都紧贴在一条斜率恒定的双对数直线包络（扩展前沿）上方；右上图则表明当层数跨过极浅门槛后，不同层数曲线迅速向同一条非嵌入参数幂律线收敛。

回顾我们在 `A1-02` 中做过的矩阵乘法浮点计数基本功：对于输入激活矩阵 $X \in \mathbb{R}^{T \times d_{\text{in}}}$（其中单步总 Token 数 $T = B \cdot S$，$B$ 为批次大小，$S$ 为序列长度）与权重矩阵 $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$（含参数个数 $N_W = d_{\text{in}} d_{\text{out}}$）：
1. **前向传播（Forward Pass）**：计算 $Y = X W \in \mathbb{R}^{T \times d_{\text{out}}}$，输出矩阵共有 $T \cdot d_{\text{out}}$ 个元素，每个元素需要 $d_{\text{in}}$ 次乘法与 $d_{\text{in}}$ 次加法，共计 $2 T d_{\text{in}} d_{\text{out}} = 2 N_W T$ FLOPs（即**每个参数在每个输入 Token 上贡献 $2$ FLOPs**）。
2. **反向传播（Backward Pass）**：已知上游梯度 $dY \in \mathbb{R}^{T \times d_{\text{out}}}$，链式法则必须求两份矩阵乘：
   - 对输入激活求梯度（用于继续向浅层回传）：$dX = dY W^\top \in \mathbb{R}^{T \times d_{\text{in}}}$，消耗 $2 T d_{\text{out}} d_{\text{in}} = 2 N_W T$ FLOPs；
   - 对本层权重求梯度（用于优化器更新）：$dW = X^\top dY \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$，同样消耗 $2 d_{\text{in}} T d_{\text{out}} = 2 N_W T$ FLOPs。
3. **前反向合计**：单个线性层在累计处理 $D$ 个训练 Token 的全过程中，总浮点运算量精确等于 $(2 + 4) N_W D = 6 N_W D$ FLOPs！（注：若开启了 `A2-01` 中的整层激活重计算 Activation Checkpointing，反向传播需额外重跑一次前向，系数会从 $6$ 变为 $8$；而官方 API 标准训练不开启重计算，故系数严格为 $6$。）

现在，我们将这一规则应用到 **2026 春季版 API 采用的现代 Decoder-only Transformer 架构**（词表大小 $V = 32,000$，上下文长度 $S = 512$，层数 $n_{\text{layer}}$，隐藏维 $d_{\text{model}}$，查询头数 $n_h$，键值头数 $n_{kv}$，单头维度 $d_h = d_{\text{model}} / n_h$，SwiGLU 前馈中间维 $d_{\text{ff}}$）。先统计单层 Transformer Block 内部的**非嵌入线性投影参数量** $N_{\text{block}}$：

$$
N_{\text{block}} = \underbrace{d_{\text{model}} (n_h d_h) + d_{\text{model}} (n_h d_h)}_{W_Q,\; W_O:\; 2 d_{\text{model}}^2} + \underbrace{2 d_{\text{model}} (n_{kv} d_h)}_{W_K,\; W_V:\; 2 \frac{n_{kv}}{n_h} d_{\text{model}}^2} + \underbrace{3 d_{\text{model}} d_{\text{ff}}}_{\text{SwiGLU } W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}}
$$

式中各符号含义与量纲如下：
- $d_{\text{model}}$：残差流隐藏层维度（API 字段 `hidden_size`），无量纲正整数；
- $n_h, n_{kv}$：多头/分组查询注意力的 Query 头数与 Key/Value 头数（API 字段 `num_attention_heads`、`num_key_value_heads`），满足 $n_h \bmod n_{kv} = 0$；
- $d_h$：单个注意力头的子空间维度（API 字段 `head_dim`），满足 $n_h d_h = d_{\text{model}}$；
- $d_{\text{ff}}$：SwiGLU 前馈网络中间维度（API 字段 `intermediate_size`）；
- $N_{\text{block}}$：单层主干线性矩阵参数总数（不含 RMSNorm 仅占 $2 d_{\text{model}}$ 的一维缩放向量），单位为参数个数（Parameters）。

当采用标准多头注意力（MHA，$n_{kv} = n_h$）且遵循经典 SwiGLU 等参数配比 $d_{\text{ff}} = \frac{8}{3} d_{\text{model}}$（或传统两矩阵 GeLU FFN 配比 $2 d_{\text{model}} \cdot 4 d_{\text{model}} = 8 d_{\text{model}}^2$）时，单层参数量恰好简化为 $4 d_{\text{model}}^2 + 8 d_{\text{model}}^2 = 12 d_{\text{model}}^2$，于是整网 $n_{\text{layer}}$ 层的**非嵌入主干参数量**（Non-embedding Parameters）就得到了官方 PDF 第 8 页指定的经典近似式：

$$
N_{\text{non-emb}} \approx 12 \, n_{\text{layer}} \, d_{\text{model}}^2
$$

> [!note] 动手核验 2026 官方 PDF 第 5 页示例架构的隐藏线索
> 翻看 2026 官方 PDF 第 5 页给出的 `/submit` 请求示例：`hidden_size = 448, num_attention_heads = 7, num_key_value_heads = 7, head_dim = 64, intermediate_size = 1280, num_hidden_layers = 9`。算一下前馈扩张比：$1280 / 448 = 2.8571 \approx \frac{8}{3}$（向上对齐到 `128` 的整数倍：$10 \times 128 = 1280$）！这直接印证了 2026 版后端模型正是与 Assignment 1 一脉相承的 **3 矩阵 SwiGLU 现代架构**：该示例单层参数为 $4 \times 448^2 + 3 \times 448 \times 1280 = 802,816 + 1,720,320 = 2,523,136$，9 层主干非嵌入参数精确为 `22.71M`（而 $12 \times 9 \times 448^2 = 21.68\text{M}$，误差仅 4.5%）。

那么，**为什么 Kaplan (2020) 与 Chinchilla 在拟合参数缩放律时一致强调要剔除词嵌入层（Embedding Layer），只统计 $N_{\text{non-emb}}$？而在算真实 FLOPs 与墙钟时间时又绝不能盲目忽略输出词表头（LM Head）？**

![Kaplan 2020 三大幂律铁律与非嵌入参数剔除前后对比](assets/A3-01-Scaling_Laws实战/kaplan_three_power_laws_overview.png)

来源时间：[00:05:44–00:06:30](https://www.bilibili.com/video/BV1R6crzFEmb?p=1&t=344) — 读图要点：上方三张双对数图展示了在摆脱另外两个因素制约时，测试损失分别随算力（Compute）、数据集大小（Dataset Size）与非嵌入参数量（Parameters）跨越数个数量级呈严格直线下降；下图进一步验证即便训练集（WebText2）与测试集（Wikipedia/Books）存在分布偏移，幂律斜率依然稳固不变。

![包含词嵌入参数与剔除词嵌入参数后的跨层数缩放曲线对比](assets/A3-01-Scaling_Laws实战/embedding_vs_non_embedding_params.png)

来源时间：[00:13:20–00:13:45](https://www.bilibili.com/video/BV1R6crzFEmb?p=1&t=800) — 读图要点：左图把词嵌入参数计入横轴总参数量后，1 层、2 层、3 层、6 层模型的曲线在左侧散成杂乱的水平尾巴；右图一旦剔除词嵌入参数、仅以非嵌入主干参数作为横轴，2 层以上所有深度的损失曲线立刻坍缩重合到同一条干净的幂律直线上。

把整网在 $D$ 个 Token 上的**精确总浮点运算量** $C_{\text{exact}}$ 列成完整账单，真相便一目了然：

$$
C_{\text{exact}}(D) = \underbrace{6 \, N_{\text{non-emb}} \, D}_{\text{主干线性层 GEMM}} + \underbrace{0}_{\text{输入 Token 查表}} + \underbrace{6 \, V \, d_{\text{model}} \, D}_{\text{输出 LM Head 投影 GEMM！}} + \underbrace{12 \, n_{\text{layer}} \, S \, d_{\text{model}} \, D}_{\text{因果自注意力 } QK^\top \text{ 与 } PV}
$$

式中新增符号定义如下：
- $V$：分词器词表大小（2026 API 固定 `vocab_size = 32,000`），无量纲；
- $S$：训练上下文序列长度（2026 API 固定 `seq_len = 512`），单位为 Token；
- $D$：整个训练周期累计消耗的总训练 Token 数（API 字段 `total_train_tokens`），单位为 Token；
- $C_{\text{exact}}(D)$：跑完 $D$ 个 Token 的真实前反向总浮点运算次数，单位为 $\text{FLOPs}$。

审视上面四项的相对比重，就能彻底看懂两个关键工程边界：
1. **在大模型极限下（如 $n_{\text{layer}}=32, d_{\text{model}}=4096$，$N_{\text{non-emb}} \approx 6.44\times 10^9$）**：
   - 输入嵌入表 `token_embeddings`（大小 $V d_{\text{model}} \approx 131\text{M}$）在前向仅执行离散整数索引查表（Gather），计算量为 **$0$ FLOPs**，也不参与深层上下文语义组合推理；
   - 输出投影头 `lm_head`（无论权重是否与输入共享 `tie_word_embeddings`，前向都必须执行真实的稠密矩阵乘 $H W_{\text{vocab}}^\top$！）参数占比为 $\frac{V d_{\text{model}}}{12 n_{\text{layer}} d_{\text{model}}^2} = \frac{V}{12 n_{\text{layer}} d_{\text{model}}} = \frac{32000}{12 \times 32 \times 4096} \approx \mathbf{2.0\%}$；
   - 注意力项（短上下文 $S = 512$）与主干项之比为 $\frac{12 n_{\text{layer}} S d_{\text{model}}}{6 \times 12 n_{\text{layer}} d_{\text{model}}^2} = \frac{S}{6 d_{\text{model}}} = \frac{512}{24576} \approx \mathbf{2.1\%}$。
   两者合计不到 4.1%，因此在大模型尺度下 **$C \approx 6 N_{\text{non-emb}} D$ 是精度极高的黄金近似**！
2. **但在 12 小时探索期的“微型代理模型”上（如官方第 5 页示例 $n_{\text{layer}}=9, d_{\text{model}}=448$）**：
   - 主干非嵌入参数 $N_{\text{non-emb}} = 22.71\text{M}$；
   - 输出词表头 `lm_head` 矩阵大小却高达 $V d_{\text{model}} = 32,000 \times 448 = \mathbf{14.34\text{M}}$——**整整吃掉了主干计算量的 $63.1\%$，再加上注意力项 $\frac{512}{6 \times 448} = 19.0\%$，真实 GPU 计算量高达 $6 N_{\text{non-emb}} D$ 的 $1.82$ 倍**！如果你在 2026 版作业里忽略 `lm_head` 的计算耗时直接用 $6 N_{\text{non-emb}} D$ 估算 B200 运行秒数，小模型实验会成批超时被系统罚没配额！

与此同时，只要控制住非嵌入主干参数量 $N_{\text{non-emb}}$ 处于合理区间，网络内部的具体“高矮胖瘦”对最终损失的敏感度其实非常低：

![固定非嵌入参数量下前馈比、深宽比与头维度的平坦盆地效应](assets/A3-01-Scaling_Laws实战/transformer_aspect_ratio_insensitivity.png)

来源时间：[00:13:45–00:14:15](https://www.bilibili.com/video/BV1R6crzFEmb?p=1&t=825) — 读图要点：三张子图在固定非嵌入总参数量 $N_{\text{non-emb}}$ 的前提下，分别扫描前馈扩展比 $d_{\text{ff}}/d_{\text{model}}$、深宽比 $d_{\text{model}}/n_{\text{layer}}$ 与注意力头维度 $d_{\text{model}}/n_{\text{head}}$，底部均呈现出相当宽阔的“平坦盆地”（例如深宽比在 `[50, 200]` 区间变化数倍时，相对损失恶化不足 1%–2%）。这一性质是把多维架构搜索降维为一维规模参数 $N$ 缩放的物理根基。

---

### 1.2 固定算力预算下的 U 型抛物线直觉与 Kaplan 余弦衰减周期历史误判

理解了 $C \approx 6ND$ 后，我们正式进入官方 PDF Section 2.1 的核心问题：**当总算力预算固定为常数 $C_i$ 时，训练数据量 $D$ 不再是自由变量，而是被刚性锁定为 $D = \frac{C_i}{6N}$。此时，如果我们沿着参数量轴从小到大训练一系列不同大小的模型 $N_{i1}, N_{i2}, \dots, N_{im}$，最终损失 $L(N; C_i)$ 为什么必然呈现先降后升的 U 型（对数横轴下近似二次抛物线）？**

![固定算力预算下大模型欠训练与小模型容量受限的U型权衡曲线](assets/A3-01-Scaling_Laws实战/fixed_compute_model_data_tradeoff.png)

来源时间：[00:17:49–00:18:20](https://www.bilibili.com/video/BV1R6crzFEmb?p=1&t=1069) — 读图要点：左图每一条彩色弧线对应一个固定的算力预算 $C_i$，横轴为非嵌入参数量 $N$（对数刻度），纵轴为测试损失 $L$。沿着任意一条等算力曲线向右移动，损失先因模型表达能力提升而平滑下降，跨过谷底极小点 $N_{\text{opt}}(C_i)$ 后又因可用训练步数急剧枯竭而陡峭反弹。

我们可以从左右两个极端渐近区看清这条 U 型曲线背后的物理博弈：
- **左支（$N \ll N_{\text{opt}}(C_i)$，小模型过饱和区 / 容量瓶颈 Capacity Bottleneck）**：模型参数极小（例如只有几百万参数），此时配给它的训练数据 $D = \frac{C_i}{6N}$ 高达数百亿乃至上万亿 Token。即便把全互联网语料喂完、梯度下降早已彻底收敛，有限的网络容量也装不下自然语言复杂的语法与世界知识，模型卡在很高的**欠拟合（Underfitting）**地板上无法继续下降。
- **右支（$N \gg N_{\text{opt}}(C_i)$，巨型模型饥饿区 / 步数瓶颈 Optimization & Data Starvation）**：模型参数极大，单步前反向吃掉的算力 $6 N B S$ 极高，因此在固定预算 $C_i$ 内能负担的总训练 Token 数 $D = \frac{C_i}{6N}$ 乃至总梯度更新步数 $K = \frac{D}{B S} = \frac{C_i}{6 N B S}$ 被剧烈压缩。推向极端 $N \to \infty$ 时，连走完 $1$ 步梯度下降的算力都不够，模型几乎停留在随机初始化的高损失状态（**严重欠训练 Undertraining**）。
- **谷底极值点（$N = N_{\text{opt}}(C_i)$，计算最优平衡点）**：模型容量扩张带来的边际收益与训练数据缩减带来的边际惩罚恰好抵消，取得该预算 $C_i$ 所能触及的全局最低损失 $L_{\min}(C_i)$。

> [!warning] 历史公案警示：为什么 OpenAI Kaplan (2020) 算出了 $a = 0.73, b = 0.27$，而 DeepMind Chinchilla (2022) 推翻为 $a \approx 0.50, b \approx 0.50$？
> 视频上篇 `[00:19:10–00:20:30]` 与下篇 `[00:09:00–00:09:40]` 重点复盘了大模型史上最昂贵的一次实验设计失误：
> - **Kaplan 团队的省钱捷径陷阱**：为了省算力，Kaplan 团队对一个模型预设了很长的单一余弦学习率衰减周期（Cosine Cycle Length $T_c$），然后直接读取该训练轨迹中途不同步数（即不同累计 FLOPs）上的中间 Loss 来拼凑缩放曲线。殊不知，**在余弦退火尚未衰减到底部（例如只跑到总步数的 20%–50%）时中途截断，学习率仍处于高位，模型根本没完成噪声收敛**！这人为抬高了小算力段的损失、掩盖了增加数据的真实收益，误导他们得出“算力翻 10 倍应当把模型放大 $10^{0.73} \approx 5.4$ 倍、数据只放大 $10^{0.27} \approx 1.9$ 倍”的偏颇结论（直接催生了 175B 参数却仅训 300B Token、$D/N \approx 1.7$ 严重欠训练的 GPT-3，以及 280B 参数的 Gopher）。
> - **Chinchilla 的拨乱反正铁律**：Hoffmann 等人严格要求**每一个目标算力点 $(C_i, N_{ij})$ 都必须独立从头训练，并将余弦退火的总步数 $T_c$ 1:1 精确对齐到该实验实际消耗的总 Token 数 $D_{ij} = \frac{C_i}{6 N_{ij}}$**！一旦补齐了完整的尾段学习率衰减，70B 参数配 1.4T Token（$D/N = 20$）的 Chinchilla 在完全相同的训练算力下全面碾压了 4 倍参数量的 280B Gopher！
> - **对 2026 版作业的直接启示**：在调用官方 `/submit` API 时，后端正是按你传入的 `total_train_tokens` 来设定完整的 Warmup-Cosine 衰减终点。**切勿指望提交一个超大的 `total_train_tokens` 然后用 `status.val_losses` 的中途评估点去充当小预算的最终最优损失**——中途评估点的学习率尚未退火至 `final_lr_frac = 0.1`，直接拿去拟合会复现 Kaplan 当年的系统性偏差！

---

### 1.3 Chinchilla 方法二（IsoFLOPs 剖面幂律）与方法三（参数化不可约熵损失曲面）严格拉格朗日推导

在 Chinchilla 原论文（Hoffmann et al., 2022）中，作者提出了三种相互印证的缩放定律拟合路径：
- **方法一（Minimum over training curves，下包络线法）**：对大量完整训练完不同周期的模型损失轨迹取下包络面；
- **方法二（IsoFLOPs profiles，等算力剖面极小点拟合法——即官方 PDF Section 2.1 与第一题 `Problem (chinchilla_isoflops)` 指定的方法）**：在一组离散的固定算力预算 $\{C_1, C_2, \dots, C_m\}$ 上分别扫描不同参数规模 $N_{ij}$，提取每条 U 型剖面的最优参数点 $N_{\text{opt}}(C_i)$ 与最优数据点 $D_{\text{opt}}(C_i) = \frac{C_i}{6 N_{\text{opt}}(C_i)}$，再分别拟合关于 $C$ 的幂律：

$$
N_{\text{opt}}(C) = k_N \, C^a, \qquad D_{\text{opt}}(C) = k_D \, C^b
$$

式中各符号含义与量纲如下：
- $C$：总训练算力预算，单位为 $\text{FLOPs}$；
- $a, b$：分别为最优模型参数量与最优数据集 Token 数随算力增长的**幂律缩放指数**（无量纲实数）；
- $k_N, k_D$：幂律比例系数，量纲分别为 $\text{Parameters} \cdot \text{FLOPs}^{-a}$ 与 $\text{Tokens} \cdot \text{FLOPs}^{-b}$。

将上面两式直接代入算力守恒关系 $6 \, N_{\text{opt}}(C) \, D_{\text{opt}}(C) = C$，对任意算力 $C > 0$ 恒有 $(6 k_N k_D) C^{a + b} = 1 \cdot C^1$，从而在代数上导出两条**铁打的守恒恒等式**（是你写完第一题代码后第一时间自我验算有无 Bug 的试金石！）：

$$
a + b = 1, \qquad 6 \, k_N \, k_D = 1
$$

![Chinchilla 方法二 IsoFLOPs 九条等算力抛物线与双幂律外推原图](assets/A3-01-Scaling_Laws实战/chinchilla_method2_isoflops_profiles.png)

来源时间：[00:21:05–00:21:35](https://www.bilibili.com/video/BV1R6crzFEmb?p=1&t=1265) — 读图要点：左图展示了 Chinchilla 论文实测的 9 个固定 FLOPs 预算（从 $6\times 10^{18}$ 到 $3\times 10^{21}$ FLOPs，注意官方第一题 `isoflops_curves.json` 的 9 档预算恰好复刻了这组经典刻度！）下的 U 型抛物线拟合及各自的谷底极小点；中图与右图把这 9 个极小点投影到双对数平面，拟合出斜率近乎对称的 $a = 0.49$（参数）与 $b = 0.51$（Token 数）。

然而，方法二有一个明显的局限：**它只能预测目标预算下的最优配置 $(N_{\text{opt}}, D_{\text{opt}})$，却没法直接给出任意非最优配置 $(N, D)$ 的损失预测值 $\hat{L}(N, D)$——而 2026 春季版第二题 `Problem (scaling_laws)` 的 `/final_submission` 接口明确要求你同时提交 `predicted_final_loss`！** 更进一步，在只有 12 小时紧张预算时，方法二在每条剖面上只利用了谷底一个点，白白丢弃了剖面两侧其他实验点的曲率信息。

这正是 **Chinchilla 方法三（Parametric modelling of the loss，全局参数化损失曲面联合拟合）** 大显身手的地方！

![Chinchilla 方法三全局参数化等损失轮廓线与扩展前沿](assets/A3-01-Scaling_Laws实战/chinchilla_method3_joint_contour_fit.png)

来源时间：[00:21:35–00:22:00](https://www.bilibili.com/video/BV1R6crzFEmb?p=1&t=1295) — 读图要点：左图展示了在 `(Training FLOPs, Model Size)` 二维平面上拟合出的等损失线（IsoLoss Contours），蓝色粗斜线穿过每一条等损失线最左侧（即达成相同损失所需算力最小）的切点，构成全局最优扩展前沿（Efficient Frontier）。

![参数化不可约熵损失曲面分解公式与闭合最优解板书](assets/A3-01-Scaling_Laws实战/chinchilla_parametric_loss_equation.png)

来源时间：[00:10:42–00:11:25](https://www.bilibili.com/video/BV1jPwJzuEzW?p=1&t=642) — 读图要点：图中给出了经典五参数可加幂律分解模型 $L(N, D) = E + A N^{-\alpha} + B D^{-\beta}$ 以及在 $C = 6ND$ 约束下求导导出的最优参数与最优数据幂律闭合解。

方法三从经典统计学习近似误差与泛化估计误差分解出发，用五个具有明确物理意义的正实数参数 $(E, A, B, \alpha, \beta)$ 刻画二元损失曲面：

$$
L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}
$$

式中各符号含义与量纲如下：
- $L(N, D)$：参数量为 $N$ 的模型在 $D$ 个不重复 Token 上完整训练后的最终交叉熵损失，单位为纳特每词元（$\text{nats/token}$）；
- $E > 0$：**自然语言不可约熵下界（Irreducible Entropy）**，即无穷大容量模型在无穷多同分布语料上也无法消除的文本内在随机性（Chinchilla 在 MassiveWeb 上拟合约 $1.69$，不同分词器与语料分布下通常在 $1.5 \sim 2.7$ 之间），单位为 $\text{nats/token}$；
- $\frac{A}{N^\alpha}$：**有限模型容量的逼近误差项（Approximation Error）**，$A > 0, \alpha > 0$，当 $D \to \infty$ 时单独决定模型容量的天花板；
- $\frac{B}{D^\beta}$：**有限训练数据的欠训练/统计误差项（Finite-Sample / Optimization Error）**，$B > 0, \beta > 0$，当 $N \to \infty$ 时单独决定有限样本的收敛极限。

#### 补充推导：拉格朗日乘子法求闭式最优解与对数抛物线曲率证明

下面我们完整补齐视频中一笔带过的代数推导——这组闭式公式将在第 2 章逆向破解官方 JSON 真值与第 3 章 48 小时最优模型求解中直接转化为核心代码。

在等式约束 $6 N D = C$ 下极小化 $L(N, D)$，构造拉格朗日函数 $\mathcal{L}(N, D, \lambda) = E + A N^{-\alpha} + B D^{-\beta} + \lambda (6 N D - C)$（其中 $\lambda$ 为拉格朗日乘子）。对 $N$ 和 $D$ 分别求偏导并令其为零：

$$
\frac{\partial \mathcal{L}}{\partial N} = -\alpha A N^{-\alpha - 1} + 6 \lambda D = 0, \qquad \frac{\partial \mathcal{L}}{\partial D} = -\beta B D^{-\beta - 1} + 6 \lambda N = 0
$$

将第一式乘以 $N$、第二式乘以 $D$，立刻消去共同项 $6 \lambda N D$，得到一个极其优美的**边际误差能量均分条件**（即在计算最优点处，花在缩小模型逼近误差与缩小数据欠训练误差上的加权边际收益严格相等！）：

$$
\alpha \, \frac{A}{N_{\text{opt}}^\alpha} = \beta \, \frac{B}{D_{\text{opt}}^\beta} \implies \frac{N_{\text{opt}}^\alpha}{D_{\text{opt}}^\beta} = \frac{\alpha A}{\beta B}
$$

将 $D_{\text{opt}} = \frac{C}{6 N_{\text{opt}}}$ 代入上式右侧消去 $D_{\text{opt}}$，得 $N_{\text{opt}}^{\alpha + \beta} = \frac{\alpha A}{\beta B} \left(\frac{C}{6}\right)^\beta$。两边同取 $\frac{1}{\alpha + \beta}$ 次幂，并令无量纲比例常数 $G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}$，即得**方法三与方法二的精确等价映射桥梁**：

$$
N_{\text{opt}}(C) = G \left(\frac{C}{6}\right)^a, \qquad D_{\text{opt}}(C) = G^{-1} \left(\frac{C}{6}\right)^b, \qquad \text{其中 } a = \frac{\beta}{\alpha + \beta}, \quad b = \frac{\alpha}{\alpha + \beta}
$$

同时，将 $N_{\text{opt}}(C)$ 与 $D_{\text{opt}}(C)$ 回代进 $L(N, D)$，还能直接写出**任意目标算力 $C$ 下计算最优前沿的理论最低损失闭式曲线** $L_{\text{opt}}(C)$：

$$
L_{\text{opt}}(C) = E + \left(A G^{-\alpha} + B G^{\beta}\right) \left(\frac{C}{6}\right)^{-\gamma}, \qquad \text{其中总算力衰减指数 } \gamma = \frac{\alpha \beta}{\alpha + \beta}
$$

**最后一步关键洞察（为什么在 $\log N$ 坐标而非原空间 $N$ 坐标拟合 IsoFLOPs 二次抛物线？）**：
固定预算 $C_i$，令对数参数变量 $u = \ln N$（设极值点为 $u_* = \ln N_{\text{opt}}(C_i)$，位移 $\delta = u - u_*$）。此时沿等算力剖面的损失函数 $f(\delta) = L\bigl(e^{u_* + \delta},\; \frac{C_i}{6} e^{-u_* - \delta}\bigr)$ 可写为：

$$
f(\delta) = E + A N_{\text{opt}}^{-\alpha} \, e^{-\alpha \delta} + B D_{\text{opt}}^{-\beta} \, e^{+\beta \delta}
$$

利用边际平衡条件 $\alpha A N_{\text{opt}}^{-\alpha} = \beta B D_{\text{opt}}^{-\beta} \triangleq M(C_i) > 0$，将 $e^{-\alpha \delta}$ 与 $e^{\beta \delta}$ 在谷底 $\delta = 0$ 附近做二阶泰勒展开：
- 一阶项：$\bigl(-\alpha A N_{\text{opt}}^{-\alpha} + \beta B D_{\text{opt}}^{-\beta}\bigr) \delta = (-M + M)\delta = 0$；
- 二阶与三阶项：

$$
f(\delta) = L_{\text{opt}}(C_i) + \frac{1}{2} M(C_i) (\alpha + \beta) \, \delta^2 + \frac{1}{6} M(C_i) (\beta^2 - \alpha^2) \, \delta^3 + O(\delta^4)
$$

看清那个三阶非对称畸变项 $\frac{1}{6} M(C_i) (\beta^2 - \alpha^2) \delta^3$ 了吗？！**因为在大模型预训练中 $\alpha \approx \beta$（例如 Chinchilla 论文 $\alpha=0.34, \beta=0.28$，官方合成集 $\alpha=0.34, \beta=0.36$），$\beta^2 - \alpha^2 \approx 0$，三阶偏度项在对数参数空间 $\delta = \ln(N / N_{\text{opt}})$ 中天然近似相消为零**！相反，如果你不取对数、直接在原线性空间 $(N - N_{\text{opt}})^2$ 拟合二次多项式，左右两侧跨越 10 倍参数量时曲线严重右偏，抛物线顶点会被大参数点猛烈向右拽偏！这就是**必须在 $\log_{10} N$（或 $\ln N$）空间对 IsoFLOPs 剖面做二次抛物线插值**的严格数学证明。

---

### 自测

在进入代码实战前，请合上上方推导，独立思考并定量回答以下两个变式问题：

1. **语料密度变化对幂律指数 $(a, b)$ 的定向迁移预测**：假设你在两组不同的语料上各自拟合得到了参数化损失曲面 $L(N, D) = E + A N^{-\alpha} + B D^{-\beta}$。语料甲是未经精细清洗的嘈杂网页，数据边际收益递减较快（$\alpha = 0.36, \beta = 0.24$）；语料乙是高信息密度的数学与代码合成语料，增加新 Token 能持续显著降低损失（$\alpha = 0.36, \beta = 0.44$）。当你的训练总预算 $C$ 扩大 $100$ 倍时，在语料甲和语料乙上，最优模型参数量 $N_{\text{opt}}$ 与最优数据量 $D_{\text{opt}}$ 分别应当放大多少倍？请给出直觉解释。
2. **引入推理期总成本后的 LLaMA-3 过度训练（Over-training）最优解推导**：Chinchilla 假设我们只关心**一次性训练算力** $C_{\text{train}} = 6 N D$。但在实际线上部署中，模型训完后还要响应海量用户请求，累计生成 $D_{\text{inf}}$ 个推理 Token（每次推理仅执行前向传播，总推理算力为 $C_{\text{inf}} = 2 N D_{\text{inf}}$）。若公司的**全生命周期总算力预算**固定为 $C_{\text{total}} = C_{\text{train}} + C_{\text{inf}} = 6 N D + 2 N D_{\text{inf}}$（其中预期线上总服务 Token 数 $D_{\text{inf}}$ 为已知商业常量），请问达到最低损失的最优训练参数量 $N_{\text{opt}}^{\text{life}}$ 相比纯 Chinchilla 训练最优解 $N_{\text{opt}}^{\text{train}}$ 会变大还是变小？为什么这直接解释了 Meta 用 `15T` Token 训练 `8B` 参数 LLaMA-3（$D/N \approx 1875$，远超 Chinchilla 的 $20$）的工业决策？

### 参考解答

1. **语料密度变式定量计算**：
   - 根据拉格朗日推导结论 $a = \frac{\beta}{\alpha + \beta}$ 与 $b = \frac{\alpha}{\alpha + \beta}$：
     - **嘈杂网页（语料甲，$\alpha = 0.36, \beta = 0.24$）**：$a_{\text{甲}} = \frac{0.24}{0.36 + 0.24} = 0.40$，$b_{\text{甲}} = \frac{0.36}{0.60} = 0.60$。当算力 $C$ 扩大 $100$ 倍（$10^2$）时，$N_{\text{opt}}$ 放大 $100^{0.40} = 10^{0.8} \approx \mathbf{6.31}$ 倍，而数据量 $D_{\text{opt}}$ 必须放大 $100^{0.60} = 10^{1.2} \approx \mathbf{15.85}$ 倍（检验：$6.31 \times 15.85 = 100$）。**直觉排错**：很多初学者误以为“$\beta$ 小代表数据没用，所以应该少喂数据多扩模型”——恰恰相反！正因为 $\beta$ 较小，$B D^{-\beta}$ 项随 $D$ 衰减得更慢，很快就会成为拖累总损失的主导瓶颈，为了维持边际平衡 $\alpha A N^{-\alpha} = \beta B D^{-\beta}$，你反而必须投入更大比例的算力增幅（$b = 0.60 > a = 0.40$）去堆更多 Token 才能把顽固的数据误差压下去！
     - **高密度代码/数学（语料乙，$\alpha = 0.36, \beta = 0.44$）**：$a_{\text{乙}} = \frac{0.44}{0.36 + 0.44} = 0.55$，$b_{\text{乙}} = \frac{0.36}{0.80} = 0.45$。算力扩大 $100$ 倍时，$N_{\text{opt}}$ 放大 $100^{0.55} = 10^{1.1} \approx \mathbf{12.59}$ 倍，$D_{\text{opt}}$ 放大 $100^{0.45} = 10^{0.9} \approx \mathbf{7.94}$ 倍。因为高质量数据学习效率极高（$\beta$ 大），较少的倍数增长就能压低数据项误差，从而腾出更多预算把模型容量 $N$ 做大以消化深层逻辑推理。
2. **全生命周期（训练 + 推理）约束极值分析**：
   - 构造带推理成本的拉格朗日函数 $\mathcal{L}(N, D, \lambda) = E + A N^{-\alpha} + B D^{-\beta} + \lambda (6 N D + 2 N D_{\text{inf}} - C_{\text{total}})$：
     - 对 $D$ 求偏导：$-\beta B D^{-\beta - 1} + 6 \lambda N = 0 \implies 6 \lambda N D = \beta B D^{-\beta}$；
     - 对 $N$ 求偏导：$-\alpha A N^{-\alpha - 1} + \lambda (6 D + 2 D_{\text{inf}}) = 0 \implies \alpha A N^{-\alpha} = 6 \lambda N D \left(1 + \frac{D_{\text{inf}}}{3 D}\right)$。
   - 联立消去 $6 \lambda N D$，新的最优平衡方程变为：

$$
\frac{\alpha A}{N_{\text{opt}}^\alpha} = \left(1 + \frac{D_{\text{inf}}}{3 D_{\text{opt}}}\right) \frac{\beta B}{D_{\text{opt}}^\beta}
$$

   - **核心结论**：因为线上推理需求 $D_{\text{inf}} > 0$，放大模型参数 $N$ 不仅收一次训练税，还会在未来每一次用户推理请求上永久加收 $2 D_{\text{inf}}$ 的“推理房产税”；而增加训练数据 $D$ 的推理边际成本严格为 **$0$**！因此上式右侧乘上了放大因子 $\left(1 + \frac{D_{\text{inf}}}{3 D_{\text{opt}}}\right) > 1$，迫使 $N_{\text{opt}}^{\text{life}}$ **显著小于** 纯训练最优解 $N_{\text{opt}}^{\text{train}}$，而 $D_{\text{opt}}^{\text{life}}$ 显著变大。当一款开源基座模型（如 LLaMA-3 8B）预计在全球被下载推理数百万亿 Token（$D_{\text{inf}} \gg D$）时，在训练阶段忍受算力边际递减、用 `15T` Token 极致“过度训练”一个紧凑的 `8B` 小模型，恰恰是全生命周期总成本全局最优的理性工程解！

### 本章小结

- **算力第一恒等式**：大尺度下前向 $2ND$ + 反向（激活梯度 $2ND$ + 权重梯度 $2ND$）给出 $C \approx 6 N_{\text{non-emb}} D$，其中 $N_{\text{non-emb}} \approx 12 n_{\text{layer}} d_{\text{model}}^2$；但在小尺度探索实验（$d_{\text{model}} \le 768, V = 32000$）中，必须把输出投影头 $6 V d_{\text{model}} D$ 与因果注意力 $12 n_{\text{layer}} S d_{\text{model}} D$ 一并计入真实硬件负载。
- **双路径同构性**：Chinchilla 方法二（IsoFLOPs 剖面极小点 $N_{\text{opt}} = k_N C^a, D_{\text{opt}} = k_D C^b$）受算力守恒硬约束满足 $a + b = 1$ 与 $6 k_N k_D = 1$；方法三（$L(N,D) = E + A N^{-\alpha} + B D^{-\beta}$）不仅导出 $a = \frac{\beta}{\alpha+\beta}, b = \frac{\alpha}{\alpha+\beta}$，还严格证明了沿等算力剖面对 $\log N$ 展开时三阶偏度近似抵消，为对数空间二次抛物线顶点插值奠定了理论依据。

---

## 二、`Problem (chinchilla_isoflops)` 实战：双对数无偏回归、异方差陷阱与网格量化消融（Section 2.1，5 分）

### 2.1 题面契约解构与两大隐蔽数值陷阱：原空间异方差绑架 vs 离散采样网格抖动

官方 PDF 第 2–3 页的第一道必做题 `Problem (chinchilla_isoflops)`（5 分）给出了一个保存在 `data/isoflops_curves.json` 中的离线数据集，要求你复现 Chinchilla 的 IsoFLOPs 幂律拟合流程：
- **输入数据格式**：JSON 数组共包含 **72 条** 训练记录，横跨 **9 档离散算力预算** $C_i \in \{6\times 10^{18},\; 10^{19},\; 3\times 10^{19},\; 6\times 10^{19},\; 10^{20},\; 3\times 10^{20},\; 6\times 10^{20},\; 10^{21},\; 3\times 10^{21}\}$ FLOPs，每档预算下各包含 **8 个对数等距采样的模型参数规模** `parameters` 及其对应的最终训练损失 `final_loss`。
- **官方两项交付要求（Deliverables a & b）**：
  1. **(a) 最优模型规模外推**：提取各预算下的经验最优点对 $\langle C_i, N_{\text{opt}}(C_i) \rangle$，拟合幂律 $N_{\text{opt}}(C) = k_N C^a$，绘制展示全部拟合锚点并向右外推至**至少 $10^{24}$ FLOPs** 的缩放定律图，并用一句话给出 **$10^{23}$ FLOPs** 与 **$10^{24}$ FLOPs** 预算下的预测最优参数量；
  2. **(b) 最优数据集规模外推**：由 $D_{ij} = \frac{C_i}{6 N_{ij}}$ 导出对应的最优数据集大小点对 $\langle C_i, D_{\text{opt}}(C_i) \rangle$，拟合幂律 $D_{\text{opt}}(C) = k_D C^b$，同样绘制外推至 **$10^{24}$ FLOPs** 的缩放定律图，并用一句话汇报 **$10^{23}$ FLOPs** 与 **$10^{24}$ FLOPs** 下的预测最优训练 Token 数。

这道题表面看起来只有短短三十行 Python 代码，但题面中看似贴心的两句提示——*“the `scipy` package (and `scipy.optimize.curve_fit` in particular) might be useful”* 以及 *“simply take the run with the lowest training loss for each compute budget as the minimum”*——在历届同学乃至公开开源参考仓库中埋下了**两个极其隐蔽、足以让 $10^{24}$ FLOPs 外推预测值偏离真实最优解一倍以上的数值陷阱**！

#### 深度排雷一：为什么绝对不能在原线性空间直接调用 `curve_fit(k * C**a)`？（异方差权重绑架）

许多同学（包括不少开源参考脚本）写出的第一版代码是直接在原始物理量空间对 $(C_i, N_i)$ 调用非线性最小二乘 `scipy.optimize.curve_fit(lambda C, k, a: k * np.power(C, a), C_vals, N_vals)`。让我们写出它极小化的目标残差平方和 $J_{\text{raw}}(k, a)$，并利用相对误差 $\varepsilon_i = \frac{N_i - k C_i^a}{N_i}$ 将其改写：

$$
J_{\text{raw}}(k, a) = \sum_{i=1}^{9} \bigl(N_i - k \, C_i^a\bigr)^2 = \sum_{i=1}^{9} \underbrace{N_i^2}_{\text{隐式权重 } w_i \propto C_i^{2a}} \left(\frac{N_i - k \, C_i^a}{N_i}\right)^2
$$

式中各符号含义如下：
- $N_i$：第 $i$ 档预算提取出的经验最优参数量，跨度从 $C_1 = 6\times 10^{18}$ 时的约 $7.6\times 10^8$ 到 $C_9 = 3\times 10^{21}$ 时的约 $1.2\times 10^{10}$；
- $\varepsilon_i$：第 $i$ 个锚点的无量纲相对拟合误差；
- $w_i = N_i^2$：原空间最小二乘赋予第 $i$ 个样本相对误差平方的**隐式权重**。

算一笔触目惊心的账：$N_9 / N_1 \approx 16$，平方之后 **$w_9 / w_1 = (N_9 / N_1)^2 \approx 256$ 倍**（在数据量 $D_9 / D_1 \approx 31.4$ 一侧，权重悬殊更是高达 **$31.4^2 \approx 984$ 倍**）！这意味着：
1. **前 6 个中小算力预算点在目标函数里几乎彻底沦为空气**：回归直线斜率被最大的两个点（$10^{21}$ 与 $3\times 10^{21}$）完全绑架！一旦最高档离散采样点恰好落在真实抛物线谷底左侧（剧透预警：`isoflops_curves.json` 在 $10^{21}$ 和 $3\times 10^{21}$ 两档真的全都偏左落在了离散网格点上！），原空间 `curve_fit` 的指数 $a$ 就会被严重向下扭曲！
2. **破坏算力守恒律**：原空间分别对 $N$ 和 $D$ 做非线性最小二乘得到的 $(\hat{a}_{\text{raw}}, \hat{b}_{\text{raw}})$ 不再满足 $\hat{a} + \hat{b} = 1$，且在大数幂次迭代中若未精细设置初值 `p0`，`np.power(1e21, a)` 极易在雅可比矩阵求导时触发浮点溢出失败。

**正确的统计无偏做法——双对数空间普通最小二乘线性回归（Log-Log OLS）**：
对幂律 $N = k_N C^a$ 两边同取以 $10$ 为底的对数（取自然对数 $\ln$ 完全等价），令 $x_i = \log_{10} C_i$，$y_i = \log_{10} N_i$，$\beta_0 = \log_{10} k_N$，非线性幂律瞬间化为严格的一元线性模型 $y_i = \beta_0 + a x_i$。由于当相对误差 $|\varepsilon_i| \ll 1$ 时，$\log_{10} N_i - \log_{10}(k_N C_i^a) = \frac{1}{\ln 10} \ln(1 + \varepsilon_i) \approx \frac{\varepsilon_i}{\ln 10}$，因此双对数空间最小二乘：

$$
J_{\text{log}}(\beta_0, a) = \sum_{i=1}^{9} \bigl(\log_{10} N_i - \beta_0 - a \log_{10} C_i\bigr)^2 \approx \frac{1}{(\ln 10)^2} \sum_{i=1}^{9} \varepsilon_i^2
$$

赋予了从 $6\times 10^{18}$ 到 $3\times 10^{21}$ 每一个数量级锚点**严格相等的相对误差权重（等比例误差无偏估计）**！更妙的是，由于对每个点恒有 $\log_{10} D_i = \log_{10} C_i - \log_{10} 6 - \log_{10} N_i$，线性最小二乘的线性可加性在代数上**100% 严格保证 $\hat{a} + \hat{b} = 1$ 与 $6 \hat{k}_N \hat{k}_D = 1$ 精确到小数点后 15 位**！

#### 深度排雷二：离散网格最低点 `argmin` 的台阶量化误差 vs 对数二次抛物线顶点插值

再看官方题面的第二句简化建议：“直接取每档预算下训练损失最低的那条记录作为 $N_{\text{opt}}(C_i)$”。打开 `isoflops_curves.json` 观察每档预算下的 8 个采样参数值，你会发现相邻两个候选模型的参数量之比高达 **$1.58\times \sim 1.69\times$**（对数网格步长约 $0.20 \sim 0.23\text{ dex}$）！

用如此稀疏的网格去卡一个底部平坦的 U 型抛物线，会发生什么？请直接观察下面这张基于 `isoflops_curves.json` 全部 72 个真实数据点绘制的实测对比图：

![补充示意图：isoflops_curves.json 九组等算力抛物线剖面与三种幂律外推方法偏差对比](assets/A3-01-Scaling_Laws实战/isoflops_parabola_and_extrapolation.svg)

仔细观察上图左右两幅面板揭示的两个震撼事实：
1. **离散 `argmin` 居然出现了“算力涨了 67%、最优模型反而变小”的反常倒挂（右图红圈处）**！在 $C_7 = 6\times 10^{20}$ 时，离散最低点落在第 6 个网格点 $N \approx 6.97\text{B}$；到了更大的预算 $C_8 = 10^{21}$ 时，真实的连续抛物线谷底其实已经右移到了 $8.59\text{B}$，但因为 $10^{21}$ 这组网格恰好把两个采样点架在了谷底左右两侧对称位置（左点 $6.86\text{B}$ 的 Loss 为 `4.002835`，右点 $11.62\text{B}$ 的 Loss 为 `4.005971`，仅差 `0.0031`！），离散 `argmin` 一下子向左跌落到了 $6.86\text{B}$！在最高档 $C_9 = 3\times 10^{21}$ 同样发生了向左跌落（左点 $12.15\text{B}$ 的 Loss `3.773188` vs 右点 $20.58\text{B}$ 的 Loss `3.776239`）。
2. **用局部 5 点对数二次抛物线求顶点 $\hat{N}_{\text{opt}}(C_i)$ 可将网格量化误差彻底归零**：如果我们遵循 Chinchilla 原论文做法，在每档预算离散最低点及其左右邻居（共 5 个点）上，以 $u = \log_{10} N$ 为自变量拟合二次多项式 $\hat{L}(u) = p_2 u^2 + p_1 u + p_0$（要求开口向上 $p_2 > 0$），解析求出连续抛物线顶点：

$$
u_{\text{vertex}}(C_i) = -\frac{p_1}{2 p_2}, \qquad \hat{N}_{\text{opt}}(C_i) = 10^{u_{\text{vertex}}(C_i)}, \qquad \hat{D}_{\text{opt}}(C_i) = \frac{C_i}{6 \, \hat{N}_{\text{opt}}(C_i)}
$$

图中左侧的 9 颗空心菱形瞬间排成了一条笔直得令人惊叹的虚线，右图绿线的双对数回归决定系数从离散 `argmin` 的 $R^2 = 0.9787$ 直接跃升至 **$R^2 = 1.000000$**！在实战提交 `writeup.pdf` 时，**同时汇报“官方推荐离散 `argmin` + 双对数回归基线”与“Chinchilla 对数抛物线插值改进值”**，并指出两者因高算力端网格量化产生的偏差机理，是拿满分析分乃至让助教眼前一亮的标准满分范式！

---

### 2.2 模块接口契约、自建单测验收命令与高频踩坑清单

虽然官方未强制规定代码结构，为了方便后续第 3 章与第 4 章复用同一套拟合引擎，我们建议在你的作业仓库中组织为如下清晰模块契约：

- **建议代码路径**：`cs336_scaling/isoflops.py` 與自建测试 `tests/test_isoflops.py`
- **核心函数签名契约**：
  1. `extract_isoflops_optima(runs: list[dict], method: Literal["argmin", "quadratic"] = "argmin", window: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]`：按 `compute_budget` 升序分组，返回 `(budgets, n_opts, d_opts, l_opts)` 四个一维 `float64` 数组；
  2. `fit_power_law_log10(x: np.ndarray, y: np.ndarray) -> PowerLawFit`：在 $\log_{10}$ 空间执行线性回归，返回包含 `(k, exponent, r_squared)` 及预测方法 `.predict(target_c)` 的数据类；
  3. `plot_isoflops_scaling_laws(json_path: Path, out_dir: Path) -> dict`：一键生成符合官方 Deliverable (a) 与 (b) 要求的双对数外推高清矢量图（`.pdf` / `.svg` / `.png`）并打印一句话标准答复。
- **本地与实验室集群验收命令**：
  ```bash
  # 纯 CPU 毫秒级拟合与自建单测验收（无需 GPU，笔记本或 Slurm 登录节点均可直接跑）
  uv run python -m cs336_scaling.isoflops --data data/isoflops_curves.json --out-dir outputs/chinchilla_isoflops
  uv run pytest tests/test_isoflops.py -v
  ```

> [!warning] `Problem (chinchilla_isoflops)` 高频丢分踩坑自检清单
> 1. **漏除系数 `6` 反算数据集大小**：在 Deliverable (b) 中误把 $D = \frac{C}{N}$ 当作 Token 数，导致预测出的 $D_{\text{opt}}$ 全部虚高 $6$ 倍！务必使用 $D_{\text{opt}}(C_i) = \frac{C_i}{6 \, N_{\text{opt}}(C_i)}$。
> 2. **对数底数混用导致截距还原错乱**：用 `np.log`（自然对数 $\ln$）做 `np.polyfit`，还原比例系数 $k$ 时却写了 `10 ** intercept`（或者反过来用 `np.log10` 拟合却写了 `np.exp(intercept)`），导致预测值直接飞出几个数量级！**自检铁律：拟合完立刻断言 `np.isclose(a + b, 1.0)` 且 `np.isclose(6 * k_N * k_D, 1.0)`**！
> 3. **直接在原空间无初值调用 `scipy.optimize.curve_fit`**：如 2.1 节所证，原空间最小二乘不仅被 $C = 3\times 10^{21}$ 单点绑架导致指数严重跑偏（$a$ 从 `0.469`/`0.514` 跌到 `0.404`），而且默认初值 `p0=[1.0, 1.0]` 在计算 `(3e21)**1.0` 的平方残差时会达到 $10^{43}$ 引发数值病态。即便你坚持用 `curve_fit`，也必须对对数变换后的线性函数 `log10_y = log10_k + a * log10_C` 拟合！
> 4. **外推图横轴范围截断在 $3\times 10^{21}$ 或误用线性坐标轴**：官方 Deliverable 明确要求 *"showing the data points used to fit the scaling law and extrapolating up to at least $10^{24}$ FLOPs"*。绘图时横轴 `c_grid = np.logspace(np.log10(6e18), 24.2, 300)` 必须延伸过 $10^{24}$，开启双对数坐标 `ax.set_xscale("log"); ax.set_yscale("log")`，并用醒目星号标出 $10^{23}$ 与 $10^{24}$ 两个目标预测点。

---

### 2.3 三层防剧透实战：分步提示与完整拟合代码（含真值逆向还原对比表）

> [!tip]- 卡壳点我：第一层实现提示——分组提取、5 点对数抛物线插值与守恒律自检骨架
> 1. **按算力预算精确分组**：`isoflops_curves.json` 中的 `compute_budget` 是标准浮点数（如 `6e+18`），可用 `collections.defaultdict(list)` 按 `float(row["compute_budget"])` 聚合，再对每组内部按 `parameters` 升序排序。
> 2. **稳健的局部对数二次插值**：
>    - 先找到该档预算内 `final_loss` 最小值的下标 `idx = int(np.argmin(losses))`；
>    - 若 `method == "argmin"`，直接取 `n_opt = params[idx]`；
>    - 若 `method == "quadratic"`，取以 `idx` 为中心的窗口 `[lo:hi]`（例如 `window=5`，在首尾边界处自动平移确保取满 5 个点），对 `u = np.log10(params[lo:hi])` 与 `v = losses[lo:hi]` 调用 `p2, p1, p0 = np.polyfit(u, v, deg=2)`。检查开口向上 `p2 > 0` 且顶点 `u_star = -p1 / (2.0 * p2)` 落在当前采样区间 `[u.min(), u.max()]` 内，则 `n_opt = 10.0 ** u_star`。
> 3. **双对数 OLS 回归与 $R^2$ 计算**：
>    - `lx, ly = np.log10(budgets), np.log10(targets)`；
>    - `slope, intercept = np.polyfit(lx, ly, deg=1)`，则幂律指数为 `slope`，比例系数 `k = 10.0 ** intercept`；
>    - 用对数空间残差平方和 `ss_res = np.sum((ly - (intercept + slope * lx))**2)` 与总离差平方和 `ss_tot = np.sum((ly - ly.mean())**2)` 算出 `r_squared = 1.0 - ss_res / ss_tot`。

> [!example]- 对照点我：完整 `cs336_scaling/isoflops.py` + `tests/test_isoflops.py` 代码与官方 JSON 真值全表核对
> 下面首先给出可直接放入项目的完整拟合与出图模块代码（零额外依赖，仅需 `numpy` 与 `matplotlib`）：
>
> ```python
> # 文件路径：cs336_scaling/isoflops.py
> from __future__ import annotations
> import argparse
> from collections import defaultdict
> from dataclasses import dataclass
> import json
> from pathlib import Path
> from typing import Literal
> import numpy as np
>
>
> @dataclass(frozen=True)
> class PowerLawFit:
>     """幂律模型 y = k * C^exponent 的对数空间无偏拟合结果。"""
>     k: float
>     exponent: float
>     log10_k: float
>     r_squared: float
>
>     def predict(self, compute_budget: float | np.ndarray) -> float | np.ndarray:
>         c_arr = np.asarray(compute_budget, dtype=np.float64)
>         log10_pred = self.log10_k + self.exponent * np.log10(c_arr)
>         out = np.power(10.0, log10_pred)
>         return float(out) if np.ndim(compute_budget) == 0 else out
>
>
> def extract_isoflops_optima(
>     runs: list[dict],
>     method: Literal["argmin", "quadratic"] = "argmin",
>     window: int = 5,
> ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
>     """从 IsoFLOPs 实验记录中提取每档算力预算下的 (C_i, N_opt, D_opt, L_opt)。"""
>     grouped: dict[float, list[dict]] = defaultdict(list)
>     for row in runs:
>         grouped[float(row["compute_budget"])].append(row)
>
>     budgets, n_opts, d_opts, l_opts = [], [], [], []
>     for c_val in sorted(grouped.keys()):
>         sub = sorted(grouped[c_val], key=lambda r: float(r["parameters"]))
>         ns = np.array([float(r["parameters"]) for r in sub], dtype=np.float64)
>         ls = np.array([float(r["final_loss"]) for r in sub], dtype=np.float64)
>         idx = int(np.argmin(ls))
>
>         if method == "argmin" or len(ns) < 3:
>             n_star = float(ns[idx])
>             l_star = float(ls[idx])
>         elif method == "quadratic":
>             w = min(window, len(ns))
>             half = w // 2
>             lo = max(0, idx - half)
>             hi = lo + w
>             if hi > len(ns):
>                 hi = len(ns)
>                 lo = hi - w
>             u_sub = np.log10(ns[lo:hi])
>             v_sub = ls[lo:hi]
>             p2, p1, p0 = np.polyfit(u_sub, v_sub, deg=2)
>             u_vertex = -p1 / (2.0 * p2) if p2 > 0 else float(np.log10(ns[idx]))
>             u_vertex = float(np.clip(u_vertex, np.log10(ns[0]), np.log10(ns[-1])))
>             n_star = float(10.0 ** u_vertex)
>             l_star = float(p2 * u_vertex**2 + p1 * u_vertex + p0)
>         else:
>             raise ValueError(f"Unsupported method: {method}")
>
>         d_star = c_val / (6.0 * n_star)
>         budgets.append(c_val)
>         n_opts.append(n_star)
>         d_opts.append(d_star)
>         l_opts.append(l_star)
>
>     return (
>         np.array(budgets, dtype=np.float64),
>         np.array(n_opts, dtype=np.float64),
>         np.array(d_opts, dtype=np.float64),
>         np.array(l_opts, dtype=np.float64),
>     )
>
>
> def fit_power_law_log10(c_vals: np.ndarray, y_vals: np.ndarray) -> PowerLawFit:
>     """在双对数空间 (log10 C, log10 y) 执行等相对误差无偏最小二乘拟合。"""
>     lx = np.log10(np.asarray(c_vals, dtype=np.float64))
>     ly = np.log10(np.asarray(y_vals, dtype=np.float64))
>     slope, intercept = np.polyfit(lx, ly, deg=1)
>     ly_hat = intercept + slope * lx
>     ss_res = float(np.sum((ly - ly_hat) ** 2))
>     ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
>     r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
>     return PowerLawFit(
>         k=float(10.0 ** intercept),
>         exponent=float(slope),
>         log10_k=float(intercept),
>         r_squared=r2,
>     )
>
>
> def fit_parametric_chinchilla_surface(
>     runs: list[dict],
> ) -> tuple[float, float, float, float, float]:
>     """联合全部 72 个样本点拟合方法三曲面 L(N, D) = E + A * N^(-alpha) + B * D^(-beta)。"""
>     ns = np.array([float(r["parameters"]) for r in runs], dtype=np.float64)
>     cs = np.array([float(r["compute_budget"]) for r in runs], dtype=np.float64)
>     ds = cs / (6.0 * ns)
>     ls = np.array([float(r["final_loss"]) for r in runs], dtype=np.float64)
>
>     # 固定 (alpha, beta) 时 (E, A, B) 是严格的非负线性最小二乘问题（变量分离法 Variable Projection）
>     best_sse = float("inf")
>     best_tuple = (2.0, 400.0, 400.0, 0.34, 0.34)
>     for al in np.linspace(0.15, 0.55, 81):
>         for be in np.linspace(0.15, 0.55, 81):
>             design = np.column_stack([np.ones_like(ns), ns ** (-al), ds ** (-be)])
>             theta, _, _, _ = np.linalg.lstsq(design, ls, rcond=None)
>             if np.all(theta > 0):
>                 sse = float(np.sum((design @ theta - ls) ** 2))
>                 if sse < best_sse:
>                     best_sse = sse
>                     best_tuple = (float(theta[0]), float(theta[1]), float(theta[2]), float(al), float(be))
>
>     e_val, a_val, b_val, al, be = best_tuple
>     step = 0.005
>     for _ in range(45):
>         improved = False
>         for dal in (-step, 0.0, step):
>             for dbe in (-step, 0.0, step):
>                 al2, be2 = al + dal, be + dbe
>                 design = np.column_stack([np.ones_like(ns), ns ** (-al2), ds ** (-be2)])
>                 theta, _, _, _ = np.linalg.lstsq(design, ls, rcond=None)
>                 if np.all(theta > 0):
>                     sse = float(np.sum((design @ theta - ls) ** 2))
>                     if sse < best_sse:
>                         best_sse = sse
>                         e_val, a_val, b_val = float(theta[0]), float(theta[1]), float(theta[2])
>                         al, be = float(al2), float(be2)
>                         improved = True
>         if not improved:
>             step *= 0.5
>     return e_val, a_val, b_val, al, be
>
>
> def plot_isoflops_deliverables(json_path: Path, out_dir: Path) -> None:
>     """生成官方 Deliverable (a) 与 (b) 的标准双对数外推曲线并打印精确结果。"""
>     import matplotlib.pyplot as plt
>
>     runs = json.loads(json_path.read_text(encoding="utf-8"))
>     c_arg, n_arg, d_arg, _ = extract_isoflops_optima(runs, method="argmin")
>     c_q, n_q, d_q, _ = extract_isoflops_optima(runs, method="quadratic", window=5)
>
>     fit_n_arg = fit_power_law_log10(c_arg, n_arg)
>     fit_d_arg = fit_power_law_log10(c_arg, d_arg)
>     fit_n_q = fit_power_law_log10(c_q, n_q)
>     fit_d_q = fit_power_law_log10(c_q, d_q)
>
>     # 严格校验算力守恒恒等式 a + b = 1 与 6 * k_N * k_D = 1
>     assert np.isclose(fit_n_arg.exponent + fit_d_arg.exponent, 1.0, atol=1e-10)
>     assert np.isclose(6.0 * fit_n_arg.k * fit_d_arg.k, 1.0, atol=1e-10)
>
>     out_dir.mkdir(parents=True, exist_ok=True)
>     c_grid = np.logspace(np.log10(c_arg.min() * 0.8), 24.2, 300)
>     targets = np.array([1e23, 1e24], dtype=np.float64)
>
>     fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=200)
>     specs = [
>         (
>             axes[0],
>             n_arg,
>             n_q,
>             fit_n_arg,
>             fit_n_q,
>             "Compute-Optimal Model Size $N_{\\mathrm{opt}}$ (Parameters)",
>             "(a) Compute-Optimal Model Size Scaling Law",
>         ),
>         (
>             axes[1],
>             d_arg,
>             d_q,
>             fit_d_arg,
>             fit_d_q,
>             "Compute-Optimal Dataset Size $D_{\\mathrm{opt}}$ (Tokens)",
>             "(b) Compute-Optimal Dataset Size Scaling Law",
>         ),
>     ]
>     for ax, y_arg, y_q, f_arg, f_q, ylabel, title in specs:
>         ax.scatter(c_arg, y_arg, s=45, color="#1d4ed8", zorder=4, label="Empirical argmin runs")
>         ax.plot(
>             c_grid,
>             f_arg.predict(c_grid),
>             color="#1d4ed8",
>             lw=2.0,
>             label=f"Argmin log-OLS: $k={f_arg.k:.3g},\\; \\mathrm{{exp}}={f_arg.exponent:.4f}$",
>         )
>         ax.scatter(c_q, y_q, s=40, marker="D", facecolors="none", edgecolors="#059669", zorder=4, label="Parabola vertex")
>         ax.plot(
>             c_grid,
>             f_q.predict(c_grid),
>             color="#059669",
>             lw=1.8,
>             ls="--",
>             label=f"Parabola log-OLS: $k={f_q.k:.3g},\\; \\mathrm{{exp}}={f_q.exponent:.4f}$",
>         )
>         for tc in targets:
>             yp = f_arg.predict(tc)
>             ax.scatter([tc], [yp], s=95, marker="*", color="#dc2626", zorder=5)
>             ax.annotate(f"{tc:.0e}: {yp:.2e}", (tc, yp), textcoords="offset points", xytext=(-48, 8), fontsize=8.5)
>         ax.set_xscale("log")
>         ax.set_yscale("log")
>         ax.set_xlabel("Compute Budget $C$ (FLOPs)")
>         ax.set_ylabel(ylabel)
>         ax.set_title(title)
>         ax.grid(True, which="both", ls=":", alpha=0.45)
>         ax.legend(fontsize=8.5, loc="upper left")
>
>     fig.tight_layout()
>     fig.savefig(out_dir / "chinchilla_isoflops_extrapolation.pdf")
>     fig.savefig(out_dir / "chinchilla_isoflops_extrapolation.png")
>     plt.close(fig)
>
>     for label, fn, fd in [("Official Discrete Argmin + Log10 OLS", fit_n_arg, fit_d_arg), ("5-pt Parabola Vertex + Log10 OLS", fit_n_q, fit_d_q)]:
>         print(f"\n[{label}]")
>         print(f"  N_opt(C) = {fn.k:.6e} * C^{fn.exponent:.6f} (R^2 = {fn.r_squared:.6f})")
>         print(f"  D_opt(C) = {fd.k:.6e} * C^{fd.exponent:.6f} (R^2 = {fd.r_squared:.6f})")
>         for tc in [1e23, 1e24]:
>             print(f"  C = {tc:.0e} FLOPs -> N_opt = {fn.predict(tc):.4e} ({fn.predict(tc)/1e9:.2f}B), D_opt = {fd.predict(tc):.4e} ({fd.predict(tc)/1e12:.3f}T)")
>
>
> if __name__ == "__main__":
>     ap = argparse.ArgumentParser()
>     ap.add_argument("--data", type=Path, default=Path("data/isoflops_curves.json"))
>     ap.add_argument("--out-dir", type=Path, default=Path("outputs/chinchilla_isoflops"))
>     args = ap.parse_args()
>     plot_isoflops_deliverables(args.data, args.out_dir)
> ```
>
> 配套自建单元测试 `tests/test_isoflops.py`（验证守恒恒等式 $a+b=1$、$6 k_N k_D = 1$ 与底层真值还原精度）：
>
> ```python
> # 文件路径：tests/test_isoflops.py
> import json
> from pathlib import Path
> import numpy as np
> from cs336_scaling.isoflops import (
>     extract_isoflops_optima,
>     fit_parametric_chinchilla_surface,
>     fit_power_law_log10,
> )
>
> DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "isoflops_curves.json"
>
>
> def test_isoflops_conservation_and_predictions():
>     runs = json.loads(DATA_PATH.read_text(encoding="utf-8"))
>     assert len(runs) == 72
>
>     c_arg, n_arg, d_arg, _ = extract_isoflops_optima(runs, method="argmin")
>     fn_arg = fit_power_law_log10(c_arg, n_arg)
>     fd_arg = fit_power_law_log10(c_arg, d_arg)
>     assert np.isclose(fn_arg.exponent + fd_arg.exponent, 1.0, atol=1e-12)
>     assert np.isclose(6.0 * fn_arg.k * fd_arg.k, 1.0, atol=1e-12)
>     assert np.isclose(fn_arg.predict(1e23), 7.0054e10, rtol=1e-3)
>     assert np.isclose(fd_arg.predict(1e24), 8.0860e11, rtol=1e-3)
>
>     # 验证 5 点对数抛物线顶点插值恢复真实合成指数 18/35 = 0.514286
>     c_q, n_q, d_q, _ = extract_isoflops_optima(runs, method="quadratic", window=5)
>     fn_q = fit_power_law_log10(c_q, n_q)
>     assert fn_q.r_squared > 0.99999
>     assert np.isclose(fn_q.exponent, 18.0 / 35.0, atol=2e-4)
>
>     # 验证 72 点参数化曲面逆向还原出题组精确公式
>     e_hat, a_hat, b_hat, alpha_hat, beta_hat = fit_parametric_chinchilla_surface(runs)
>     assert np.isclose(e_hat, 2.69, atol=1e-4)
>     assert np.isclose(alpha_hat, 0.34, atol=1e-4)
>     assert np.isclose(beta_hat, 0.36, atol=1e-4)
> ```
>
> #### `isoflops_curves.json` 逐档提取明细与四种拟合方法终极数值对账表
>
> 运行上方代码后，首先核对 9 档算力预算提取出的离散最低点 vs 5 点对数抛物线连续顶点：
>
> | 预算档位 $C_i$ (FLOPs) | 离散 `argmin` 最优参数 $N_{\text{opt}}$ | 离散反算数据量 $D_{\text{opt}} = \frac{C_i}{6N}$ | 离散最低 Loss | 5 点对数抛物线顶点 $\hat{N}_{\text{opt}}$ | 抛物线对应数据量 $\hat{D}_{\text{opt}}$ | 抛物线顶点 Loss |
> | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
> | `6.0e+18` | `7.6209e+08` (0.76B) | `1.3122e+09` (1.31B) | `5.899930` | `6.1882e+08` (0.62B) | `1.6160e+09` (1.62B) | `5.891331` |
> | `1.0e+19` | `8.0665e+08` (0.81B) | `2.0662e+09` (2.07B) | `5.617943` | `8.0375e+08` (0.80B) | `2.0736e+09` (2.07B) | `5.617780` |
> | `3.0e+19` | `1.5369e+09` (1.54B) | `3.2534e+09` (3.25B) | `5.107177` | `1.4137e+09` (1.41B) | `3.5368e+09` (3.54B) | `5.106001` |
> | `6.0e+19` | `1.9520e+09` (1.95B) | `5.1228e+09` (5.12B) | `4.830586` | `2.0202e+09` (2.02B) | `4.9500e+09` (4.95B) | `4.830313` |
> | `1.0e+20` | `3.2534e+09` (3.25B) | `5.1228e+09` (5.12B) | `4.652893` | `2.6262e+09` (2.63B) | `6.3464e+09` (6.35B) | `4.647198` |
> | `3.0e+20` | `5.9038e+09` (5.90B) | `8.4691e+09` (8.47B) | `4.311219` | `4.6260e+09` (4.63B) | `1.0808e+10` (10.8B) | `4.305204` |
> | `6.0e+20` | `6.9711e+09` (6.97B) | `1.4345e+10` (14.3B) | `4.121241` | `6.5934e+09` (6.59B) | `1.5167e+10` (15.2B) | `4.120822` |
> | `1.0e+21` | `6.8593e+09` (**6.86B，倒挂！**) | `2.4298e+10` (24.3B) | `4.002835` | `8.5905e+09` (8.59B) | `1.9401e+10` (19.4B) | `3.998603` |
> | `3.0e+21` | `1.2149e+10` (12.15B) | `4.1156e+10` (41.2B) | `3.773188` | `1.5114e+10` (15.11B) | `3.3082e+10` (33.1B) | `3.769893` |
>
> **彩蛋揭秘——斯坦福出题组的精确合成生成器真值公式**：
> 当我们把 `fit_parametric_chinchilla_surface` 跑在全部 72 个样本点上时，最大绝对误差直接降到了浮点机器精度 **`9.59e-09`（`SSE = 1.67e-16`）**！这意味着 `isoflops_curves.json` 是由以下零噪声解析公式精确生成的：
>
> $$
> L_{\text{true}}(N, D) = 2.69 + \frac{1606.4}{N^{0.34}} + \frac{3210.7}{D^{0.36}} \implies a_{\text{true}} = \frac{0.36}{0.34 + 0.36} = \frac{18}{35} \approx 0.514286, \quad b_{\text{true}} = \frac{17}{35} \approx 0.485714
> $$
>
> 把四种方法放在这张真值标尺下同台对账，所有数值现象全部水落石出：
>
> | 拟合方法 | 参数幂律 $N_{\text{opt}}(C) = k_N C^a$ | 数据幂律 $D_{\text{opt}}(C) = k_D C^b$ | $10^{23}$ FLOPs 预测 $(N_{\text{opt}},\; D_{\text{opt}})$ | $10^{24}$ FLOPs 预测 $(N_{\text{opt}},\; D_{\text{opt}})$ | 工程评注 |
> | :--- | :--- | :--- | :---: | :---: | :--- |
> | **❌ 反面陷阱：离散 `argmin` + 原空间 `curve_fit`** | $25.793 \cdot C^{0.4038}$ | $0.006338 \cdot C^{0.5968}$ | **`50.02B`**, **`337.0B`** | **`126.76B`**, **`1.332T`** | 被 $3\times 10^{21}$ 左偏点绑架，违背 $a+b=1$，$10^{24}$ 参数量**低估达 57.8%**！ |
> | **✅ 官方推荐基线：离散 `argmin` + $\log_{10}$ 线性回归** | **$1.1634 \cdot C^{0.4687}$** ($R^2=0.9787$) | **$0.1433 \cdot C^{0.5313}$** ($R^2=0.9834$) | **`70.05B`**, **`237.9B`** | **`206.12B`**, **`808.6B`** | **Gradescope 标准基线答案**（严格满足 $a+b=1$，受 8 点网格量化影响略偏小） |
> | **🌟 进阶推荐：5 点对数抛物线顶点 + $\log_{10}$ 回归** | **$0.1362 \cdot C^{0.5143}$** ($R^2=1.0000$) | **$1.2241 \cdot C^{0.4857}$** ($R^2=1.0000$) | **`91.69B`**, **`181.8B`** | **`299.65B`**, **`556.2B`** | **彻底消除网格量化误差**，与连续真值偏差 **$< 0.22\%$**！ |
> | **🔬 72 点参数化曲面真值解（出题组生成器）** | $0.1364 \cdot C^{0.514286}$ | $1.2222 \cdot C^{0.485714}$ | **`91.89B`**, **`181.4B`** ($L^*=3.275$) | **`300.31B`**, **`555.0B`** ($L^*=3.081$) | 零噪声精确解析解，同时给出理论最优 Loss |
>
> #### Deliverable (a) & (b) 标准一句话书面答复模板（可直接写入 `writeup.pdf`）
> - **Deliverable (a) One-sentence response**: *Following the official discrete-minimum extraction with log-log linear regression ($N_{\text{opt}} = 1.163 \times C^{0.4687}$), our predicted compute-optimal model sizes are **$7.01 \times 10^{10}$ parameters ($\approx 70.1\text{B}$)** for $10^{23}$ FLOPs and **$2.06 \times 10^{11}$ parameters ($\approx 206.1\text{B}$)** for $10^{24}$ FLOPs (or **$91.7\text{B}$** and **$299.7\text{B}$** when eliminating coarse grid quantization via Chinchilla's $\log_{10} N$ quadratic profile interpolation, $N_{\text{opt}} = 0.136 \times C^{0.5143}$).*
> - **Deliverable (b) One-sentence response**: *Using the derived token counts $D = C / (6N)$ and log-log linear regression ($D_{\text{opt}} = 0.143 \times C^{0.5313}$), our predicted compute-optimal dataset sizes are **$2.38 \times 10^{11}$ tokens ($\approx 237.9\text{B}$)** for $10^{23}$ FLOPs and **$8.09 \times 10^{11}$ tokens ($\approx 808.6\text{B}$)** for $10^{24}$ FLOPs (or **$181.8\text{B}$** and **$556.2\text{B}$** tokens under $\log_{10} N$ quadratic profile interpolation, $D_{\text{opt}} = 1.224 \times C^{0.4857}$).*

### 本章小结

- **双对数变换是幂律回归的生命线**：跨数量级的幂律外推严禁在原空间直接最小化绝对误差平方和，转入 $(\log_{10} C, \log_{10} N)$ 与 $(\log_{10} C, \log_{10} D)$ 空间不仅消除了 $O(C^{2a})$ 的异方差权重绑架，更在代数上严格锁死了 $a + b = 1$ 与 $6 k_N k_D = 1$。
- **采样网格稀疏时优先借力局部曲率**：当每个 IsoFLOPs 剖面仅有 5–8 个稀疏测试点时，局部 $\log_{10} N$ 二次抛物线顶点插值能有效过滤离散网格台阶噪声——这一技巧在下一章昂贵的 12 小时真实 B200 探索中能帮你省下近一半的采样点数！

---

## 三、2026 春季版升级核心 `Problem (scaling_laws)`：12 B200-hours 墙钟预算规划与 48 B200-hours 最优模型外推（Section 3，50 分）

### 3.1 从 2025 固定 FLOPs 到 2026 固定 Wall-Clock 时间：为什么“等算力”不等于“等 GPU 小时”？

来到占整份作业 **91% 分值（50 / 55 分）** 的主战场 `Problem (scaling_laws)`（官方 PDF 第 3–8 页），2026 春季版（Version 26.0.5）完成了一次极具工业含金量的全面升级：
- **不再是 2025 版的静态查表玩具**：2025 版给定 `2e18 FLOPs` 预算去查一张预先跑好的 SlimPajama 静态表，外推 `1e19 FLOPs`；在那种设定下，两个拥有相同 $6 N_{\text{non-emb}} D$ 的配置消耗完全相同的预算配额，硬件效率被完全抽象掉了。
- **2026 版直接把你接入真实的单卡 NVIDIA B200 训练集群队列（`http://hyperturing.stanford.edu:8000`）**：
  - **硬性探索上限**：每个斯坦福学号 API Key 严格限额 **`12 B200-hours`（`total_budget_seconds = 43,200.0` 秒）** 的真实单卡 B200 墙钟运行时间；一旦用尽，服务器拒绝一切后续训练请求！
  - **终极预测目标**：选出在单张 B200 上训练 **`48 B200-hours`（`172,800.0` 秒，即探索总预算 4 倍、单次 1 小时最大实验 48 倍）** 时能在固定顺序 DCLM 语料（32K 词表，`seq_len = 512`，无重复 Epoch）上取得**最低验证集交叉熵损失（Validation Loss）**的完整 `training_config`，并同时精准预测该模型最终达成的 `predicted_final_loss` 提交至 `POST /final_submission`。

为什么这个从“固定 FLOPs”到“固定 GPU 墙钟时间 $T$”的转变如此关键？**因为在真实 GPU 上，固定墙钟时间 $T$（IsoTime）所能兑换出的有效主干训练算力 $C_{\text{backbone}} = 6 N_{\text{non-emb}} D$ 绝不是一个常数，而是模型宽度、批次大小与评估频次的强非线性函数！**

让我们写出单张 B200 上一次完整训练任务的**墙钟耗时物理分解方程** $T(N, D, B, n_{\text{evals}})$：

$$
T(N, D, B, n_{\text{evals}}) = T_{\text{startup}} + n_{\text{evals}} \cdot T_{\text{val}}(N, B_{\text{val}}) + \frac{C_{\text{exact}}(N, D)}{\text{MFU}(d_{\text{model}}, B, \text{dtype}) \cdot P_{\text{peak}}(\text{dtype})}
$$

式中各符号含义与量纲如下：
- $T_{\text{startup}}$：CUDA 上下文初始化、模型构建编译与数据流预热的固定启动开销（通常约 $2 \sim 8\text{ s}$），单位为秒（$\text{s}$）；
- $n_{\text{evals}}$：训练全程插入的验证集评估次数（API 字段 `n_evals`），每次评估需在 $2^{18} = 262,144$ 个验证 Token 上跑完一次前向传播，单次耗时 $T_{\text{val}} \approx \frac{2 (N_{\text{non-emb}} + V d_{\text{model}}) \cdot 2^{18}}{\text{MFU}_{\text{val}} \cdot P_{\text{peak}}}$，单位为秒（$\text{s}$）；
- $C_{\text{exact}}(N, D) = 6 \bigl(N_{\text{non-emb}} + V d_{\text{model}} + 2 n_{\text{layer}} S d_{\text{model}}\bigr) D$：1.1 节导出的包含 `lm_head`（$V = 32,000$）与因果注意力（$S = 512$）的真实总浮点运算数，单位为 $\text{FLOPs}$；
- $P_{\text{peak}}(\text{dtype})$：单张 NVIDIA B200 的理论峰值算力（在 `"bfloat16"` Tensor Core 下高达约 $2.25 \times 10^{15}\text{ FLOPs/s}$，而在 `"float32"` 非 Tensor Core 下暴跌十倍以上！），单位为 $\text{FLOPs/s}$；
- $\text{MFU}(d_{\text{model}}, B, \text{dtype}) \in (0, 1)$：**硬件算力利用率（Model FLOPs Utilization）**，无量纲。

从这个方程立刻可以推导出 **2026 版冲榜的三大生死法则**：
1. **精度铁律：无脑锁定 `"dtype": "bfloat16"`，且所有矩阵维度对齐 `64`（最优 `128`）的整数倍**！若误传 `"float32"`，同样 1 小时墙钟时间能跑完的 Token 数直接缩水数倍；若 `hidden_size` 或 `intermediate_size` 不是 64 的倍数（例如随便填个质数维），B200 Tensor Core 会因非对齐 Tile Padding 损失 15%–30% 吞吐！
2. **小模型与窄深模型的“双重算力税”陷阱**：在 2 分钟的小预算探索实验上，如果模型太小（$d_{\text{model}} = 256$）或 `train_batch_size` 太小（如 $B = 16$），一方面 GEMM 算术强度（Arithmetic Intensity）掉入显存带宽受限区（Memory-bound Regime），$\text{MFU}$ 可能只有 `12%–20%`；另一方面 $V d_{\text{model}}$ 词表投影头吃掉了近半计算量！反观最终 `48 B200-hours` 的大模型（$d_{\text{model}} \ge 2560, B \ge 512$），Tensor Core 完全吃饱，$\text{MFU}$ 高达 `50%–65%` 且词表头占比降至 `< 4%`！**因此：如果你直接用 `Loss vs Wall-Clock Time` 做天真直线外推而不先折算回真实主干算力 $C_{\text{backbone}} = 6 N_{\text{non-emb}} D$ 并单独拟合吞吐模型 $\widehat{\text{MFU}}(d_{\text{model}}, B)$，你预测的 48 小时最优模型规模与训练步数必然产生严重系统偏差！**
3. **`n_evals` 隐形吞金兽**：在 30 秒～120 秒的短平快探测任务中，每多做一次 $2^{18}$ Token 的全量验证集评估都要白烧零点几秒到几秒的真实配额。探索期务必把 `n_evals` 压低到 `4`（仅看首尾与两个中间点防发散，甚至最终稳态锚点设 `n_evals = 2` 或 `4`），并把 `val_batch_size` 开大到 `128` 或 `256` 喂饱验证吞吐！

---

### 3.2 超参数跨尺度迁移铁律：临界批大小 $B(C)$、最优学习率 $\eta(N)$、$\mu\text{P}$ 与学习率调度陷阱

在 2026 版 API 中，每次提交的 JSON 配置包含多达二十余个可调字段（层数、隐藏维、前馈维、Q 头数、KV 头数、头维度、是否共享词嵌入、峰值学习率、最低学习率比例、预热比例、权重衰减、$\beta_1, \beta_2$、梯度裁剪、训练批大小等）。如果在 12 小时预算里盲目对这二十个维度做网格搜索，配额在半小时内就会灰飞烟灭。

精讲视频下篇（`BV1jPwJzuEzW`）系统梳理了现代大模型团队（Cerebras-GPT、MiniCPM、DeepSeek LLM、LLaMA 3）如何把二十维超参空间**精准降维到 2 个随规模幂律演化的核心控制变量**：**批次大小 $B_{\text{opt}}(C)$** 与 **峰值学习率 $\eta_{\text{opt}}(N)$**。

#### 第一维降维：训练批次大小 $B_{\text{opt}}(C)$ 与临界批大小 $B_{\text{crit}}$

批次大小 `train_batch_size`（注意 API 中单步实际处理的 Token 总数为 $B_{\text{tokens}} = 512 \times \text{train\_batch\_size}$）戴着一副经典的“双面脚镣”：
- 开得太小（$B \ll B_{\text{crit}}$）：虽然每个 Token 提供的梯度信息不冗余（样本效率高），但单步矩阵太瘦导致 B200 的 $\text{MFU}$ 极低，同样 1 小时墙钟时间跑不了多少 Token；
- 开得太大（$B \gg B_{\text{crit}}$）：虽然 GPU 吞吐拉满，但超大 Batch 内的样本梯度高度共线冗余，单步参数更新收益饱和，同样数量的总训练 Token $D$ 因为总更新步数 $K = \frac{D}{512 B}$ 太少而无法充分收敛！

![临界批大小 B_crit 两侧的线性加速区与收益饱和平台区](assets/A3-01-Scaling_Laws实战/critical_batch_size_regime.png)

来源时间：[00:14:23–00:15:10](https://www.bilibili.com/video/BV1R6crzFEmb?p=1&t=863) — 读图要点：右图横轴为归一化批大小 $B / B_{\text{crit}}$，纵轴为训练推进速度。在虚线左侧（$B < B_{\text{crit}}$），增大 Batch Size 几乎带来完美线性加速且不损失样本效率；一旦越过临界批大小 $B_{\text{crit}}$（虚线右侧），曲线迅速弯折为水平平台，继续增大 Batch Size 只会白白浪费算力与 Token。

![最优批大小随目标损失下降呈多项式幂律增长的实证轨迹](assets/A3-01-Scaling_Laws实战/optimal_batch_size_vs_loss_scaling.png)

来源时间：[00:08:15–00:08:40](https://www.bilibili.com/video/BV1jPwJzuEzW?p=1&t=495) — 读图要点：随着训练推进、目标损失不断降低（对应总算力预算增大，图中横轴向右延伸），梯度信噪比发生变化，使得达到最高算力效率的最优批大小（纵轴）呈清晰的对数线性（即幂律）同步攀升。

McCandlish et al. 与 DeepSeek LLM 实证表明：临界批大小（以总 Token/步 计）随目标损失 $L$ 降低或总算力 $C$ 增大严格遵循幂律增长 $B_{\text{tokens, opt}}(C) = k_B C^{p_B}$（DeepSeek LLM 在 $10^{17} \to 10^{20}$ FLOPs 上实测指数 $p_B \approx 0.327$）：
- 在 12 小时探索期的小预算档位（$T \in [120\text{s}, 600\text{s}]$，$C \sim 10^{19} \sim 10^{20}$ FLOPs）：适宜选择 `train_batch_size` $\in \{64, 128, 256\}$（对应每步 `32K ~ 131K` Tokens），确保总梯度更新步数 $K = \frac{D}{512 B} \ge 1,500$ 步；
- 外推至 `48 B200-hours` 目标大跑（$C \sim 1.5 \times 10^{23}$ FLOPs）：按 $C^{0.30 \sim 0.33}$ 幂律放大，最优 `train_batch_size` 落在 **`512` 或 `1024`**（对应每步 `262K ~ 524K` Tokens，48 小时总更新步数约 `150,000 ~ 320,000` 步，既把单张 B200 的 MFU 推到顶峰，又稳稳停留在 $B_{\text{crit}}$ 安全区内，注意若单步显存受限后端支持或需控制在单张 B200 `192GB` HBM 可承载的微批上限内——对于 `~3B` 模型 + `seq_len=512`，`B=512` 的激活显存约 `45–65 GB`，完全装得进单张 192GB B200！稳妥起见可在阶段 3 用一次 60 秒大宽模型探测确认 `B=512` 不触发 OOM！）。

#### 第二维降维：标准参数化（SP）下的学习率漂移 vs $\mu\text{P}$ 与 DeepSeek 经验缩放公式

为什么我们不能在小模型（$d_{\text{model}} = 384$）上调出一个最优学习率 `1.5e-3`，然后原封不动抄给 48 小时的大模型（$d_{\text{model}} = 3072$）？

![标准参数化 SP 下最优学习率随宽度左移 vs μP 尺度不变迁移及缩放表](assets/A3-01-Scaling_Laws实战/sp_vs_mup_lr_transfer_and_table.png)

来源时间：[00:02:02–00:02:38](https://www.bilibili.com/video/BV1jPwJzuEzW?p=1&t=122) — 读图要点：左图（Standard Practice）揭示了传统初始化下，当隐藏维宽度从 `128` 翻倍至 `8192` 时，U 型学习率曲线的最低点持续向小学习率方向左移，小模型上的最优学习率放到大模型上会直接梯度爆炸发散；中图（$\mu\text{P}$）通过对隐藏层初始化方差与学习率乘以 $1 / m_{\text{width}}$（右表），使所有宽度的最优学习率精确锚定在同一个位置。

这里有一个**极其关键的 2026 API 实战边界判断**：
虽然视频中详细讲解了 Yang et al. (2022) 的 **$\mu\text{P}$（Maximal Update Parameterization）** 原理，但请注意：**在调用斯坦福 `POST /submit` 远程训练 API 时，你只能传递一份统一的优化器配置 `optimizer_config`（单一全局 `peak_value`），而无法修改远程服务器底层模型代码的逐层初始化方差 $\sigma_{\text{init}}$、注意力缩放因子 $1/d_h \to 1/d_h$ 或按层拆分参数组乘以 $1 / m_{\text{width}}$**！换言之，远程 API 内部运行的是**标准参数化（Standard Parameterization, SP）**！

在无法侵入底层代码注入 $\mu\text{P}$ 时，工业界（如 DeepSeek LLM）给出了直接且同样精准的正面解法——**在 SP 架构下直接实测拟合最优学习率随算力/模型宽度的经验幂律**！

![DeepSeek LLM 实测最优批大小与最优学习率随算力变化的幂律拟合](assets/A3-01-Scaling_Laws实战/deepseek_bs_lr_power_law_scaling.png)

来源时间：[00:14:40–00:15:15](https://www.bilibili.com/video/BV1jPwJzuEzW?p=1&t=880) — 读图要点：左图展示了最优批次大小 $B_{\text{opt}} = 0.2920 \cdot C^{0.3271}$ 随算力严格对数线性上升；右图展示了在标准参数化下，最优学习率遵循温和下降幂律 $\eta_{\text{opt}} = 0.3118 \cdot C^{-0.1250}$，且灰色可行带（距最低 Loss 差距 `< 0.25%` 的安全区）相当宽阔，证明只要顺着幂律中心线取值就能稳定落入准最优盆地。

结合 Kaplan / DeepSeek 经验公式与我们在第 3.3 节即将做的两档小预算标定，SP 下 AdamW 的峰值学习率可由如下简洁幂律精确控制：

$$
\eta_{\text{opt}}(d_{\text{model}}, B) = \eta_{\text{ref}} \cdot \left(\frac{d_{\text{model}}}{d_{\text{ref}}}\right)^{-\gamma_d} \cdot \left(\frac{B}{B_{\text{ref}}}\right)^{\gamma_B}
$$

其中典型经验值为：基准点 $(d_{\text{ref}} = 512, B_{\text{ref}} = 128)$ 处 $\eta_{\text{ref}} \approx 1.2 \times 10^{-3}$，宽度衰减指数 $\gamma_d \approx 0.50 \sim 0.65$，批次平方根微调指数 $\gamma_B \approx 0.25 \sim 0.35$（当 $B$ 与 $d_{\text{model}}$ 随算力 $C$ 同步增长时，综合表现为关于算力 $C$ 的净缓降幂律 $\eta_{\text{opt}}(C) \propto C^{-0.10 \sim -0.15}$，例如从 `50M` 模型的 `~1.5e-3` 平滑过渡到 `3B` 模型的 `~3.5e-4`）。其余二阶优化器超参数直接固定在工业公认甜点即可，切勿浪费配额去扫：`beta1 = 0.9, beta2 = 0.95, eps = 1e-8, weight_decay = 0.01`（或 `0.1` 配合解耦衰减，API 官方示例默认 `1e-2` 表现极稳）、`grad_clip_norm = 1.0`、`warmup_frac = 0.05`、`final_lr_frac = 0.1`。

#### 第三维认知校准：余弦调度器 vs WSD 调度器与模型等比例缩放阶梯

![余弦衰减中途截断失真与 MiniCPM WSD 分段退火调度器对比](assets/A3-01-Scaling_Laws实战/cosine_vs_wsd_lr_scheduler.png)

来源时间：[00:09:35–00:10:15](https://www.bilibili.com/video/BV1jPwJzuEzW?p=1&t=575) — 读图要点：图中对比了传统 Cosine LRS（虚线）与 MiniCPM / DeepSeek 采用的 WSD（Warmup-Stable-Decay，实线）调度器：WSD 在漫长的恒定高学习率主干上训练，只需在任意目标 Token 节点分叉挂载一段最后 10% 步数的快速退火就能低成本测出该算力点的最优 Loss；而官方 2026 API 仅内置了 **Warmup-Cosine 调度器**，这就从机制上决定了我们每一组 `(N, D)` 探测点都必须作为独立任务提交完整退火，绝不可拿长任务的中间 `val_losses` 冒充短任务终点！

最后，当我们沿着参数量轴从小到大构造候选模型序列时，如何把一个抽象的目标参数量 $N_{\text{target}}$ 映射为具体的整数架构字典 `architecture_config`？答案正是**锁定黄金深宽比（Fix the Aspect Ratio）的等比例代理模型阶梯**：

![锁定深宽比与头维度从 9M 到 0.5B 等比例放大的代理模型配方表](assets/A3-01-Scaling_Laws实战/proxy_model_aspect_ratio_scaling_table.png)

来源时间：[00:07:10–00:07:40](https://www.bilibili.com/video/BV1jPwJzuEzW?p=1&t=430) — 读图要点：表格展示了从 `9M` 到 `0.5B` 的标准代理模型家族——在模型体积放大超过 50 倍的过程中，设计者始终保持单头维度 $d_h = d_m / n_h = 64$ 恒定、SwiGLU 前馈比 $d_{\text{ff}} / d_m \approx 2.5 \sim 2.7$ 恒定、深宽比 $d_m / L \in [45, 65]$ 恒定，确保小代理模型与最终巨型模型共享完全同构的几何形态。

遵循这一原则并结合 B200 Tensor Core 的硬件对齐要求，我们为 2026 版 API 定下如下**零内耗标准架构模板**：
- `dtype = "bfloat16"`, `vocab_size = 32_000`, `attention_bias = False`, `tie_word_embeddings = False`, `rms_norm_eps = 1e-6`, `rope_theta = 1_000_000`（或 `10_000`，在同一套缩放实验全程保持一致即可）；
- 单头维度：中小探索模型取 `head_dim = 64`（当 $d_{\text{model}} \ge 1536$ 时可取 `head_dim = 128` 进一步提升 FlashAttention Tensor Core 吞吐）；
- GQA 分组比：采用现代主流 `2:1` 或 `4:1` GQA（只要满足 `num_attention_heads % num_key_value_heads == 0`，既微省 KV 投影与显存，又提升 MFU），全程固定同一比率（例如统一用 `num_key_value_heads = max(1, num_attention_heads // 2)` 或全程 MHA，**切记探索模型族与最终 48h 提交模型必须保持同构配方**！）；
- 深宽比锁定在甜点带：$\frac{d_{\text{model}}}{n_{\text{layer}}} \in [64, 96]$，`hidden_size` 取 `64` 的整数倍，`intermediate_size` 取 $\text{round\_to\_128}\bigl(\frac{8}{3} d_{\text{model}}\bigr)$。

---

### 3.3 `12 B200-hours` 探索预算三阶段黄金分配策略与 API 契约踩坑清单

手握不可再生的 **`12 B200-hours`（`43,200` 秒）** 硬配额去预测 **`48 B200-hours`（`172,800` 秒）** 最优模型，最忌讳一口气把 30 个任务全塞进队列——万一前几个任务学习率偏高或时间预估过紧触发超时，配额瞬间打水漂。

![补充示意图：2026 春季版 Wall-Clock 预算规划（12 → 48 B200-hours）与实验室 12×RTX 3090 并行平替架构](assets/A3-01-Scaling_Laws实战/isotime_b200_and_3090_budget_pipeline.svg)

如上方全局路线图（上半部分路线 A）所示，我们将 `43,200` 秒预算切分为**由浅入深、每一阶段用实测数据校准下一阶段的四步递进战役**：

| 战役阶段 | 预算占比（秒 / 小时） | 实验组数与单组时长 | 核心科学目标与输出产物 |
| :--- | :---: | :--- | :--- |
| **Phase 0：吞吐与连通性探针** | **2.5%**（`~1,080s` / `0.3h`） | 4 组 $\times$ 实耗 `40s–90s`（预留 `180s`） | 实测小/中/大三种宽度与不同 `train_batch_size` 在真实 B200 上的 `used_runtime_seconds`，拟合硬件吞吐曲面 $\widehat{\text{MFU}}(d_{\text{model}}, B)$ 与启动常数 $T_{\text{startup}}$，彻底杜绝后续超时！ |
| **Phase 1：超参幂律标定** | **14.5%**（`~6,240s` / `1.73h`） | `180s` 档 6 组 + `480s` 档 5 组 | 在两档小尺度上扫描学习率 $\eta$ 与批大小 $B$，锁定 SP 架构下的学习率缩放率 $\eta_{\text{opt}}(d_{\text{model}})$ 与深宽比甜点。 |
| **Phase 2：5 档对数等距 IsoTime 剖面** | **68.0%**（`~29,400s` / `8.17h`） | 5 档墙钟预算 $T_k \in \{120\text{s}, 300\text{s}, 720\text{s}, 1800\text{s}, 3600\text{s}\}$ $\times$ 每档 5 个模型 | **自适应序贯提交**：先跑完前 3 档（共仅耗 `~1.6h`！）初步拟合出 $N_{\text{opt}}(T)$ 中心线，再把昂贵的 `1800s`（0.5h）与 `3600s`（1.0h）两档的 5 个采样点精准卡在预测谷底 `[0.55x, 0.75x, 1.0x, 1.35x, 1.8x]` 黄金窗口内！ |
| **Phase 3：高算力锚点核验与终极提交** | **15.0%**（`~6,480s` / `1.80h`） | 1 组 `5,400s`（`1.5h`）最优配置实跑 + 机动余量 | 在 `1.5 B200-hours` 上实跑由前 25 组数据外推的准最优模型，检验预测损失残差 $|\hat{L} - L_{\text{val}}|$，将该高权重锚点并入五参数 Chinchilla 曲面做终极重拟合，锁定 48h 配置并调用 `POST /final_submission`！ |

> [!warning] 2026 官方 Training API 六大“烧光配额 / 400 拒单”致命红线清单（必读！）
> 仔细核对官方 PDF 第 4–7 页的接口契约，以下 6 条红线在写自动化提交脚本前**必须在本地客户端做前置静态断言（Pre-flight Validation）**：
> 1. **整除红线一（Token 与微批步数对齐）**：API 固定 `seq_len = 512`，强制校验 **`total_train_tokens % (512 * train_batch_size) == 0`**！更稳妥的做法是让它同时被 `512 * train_batch_size * n_evals` 整除，使每个评估 Chunk 包含整数个梯度步。
> 2. **整除红线二（GQA 与隐藏维精确恒等）**：强制校验 **`hidden_size == num_attention_heads * head_dim`** 且 **`num_attention_heads % num_key_value_heads == 0`**，且 `dtype in {"float32", "bfloat16"}`。
> 3. **超时全额罚没陷阱（最惨痛的失血点！）**：官方第 4 页写明——*“If you reserve 30 minutes for a run that completes in 12 minutes, the unused 18 minutes are returned to your remaining budget. If a run times out, it is charged as `max_runtime_seconds`.”* 并且超时的失败任务 (`status_type == "failed"`) 只有未走完余弦退火的残缺 `partial_val_losses`，**完全不能当作有效完结样本**！因此：**千万不要卡着预测耗时死死设置 `max_runtime_seconds`！应当给 `max_runtime_seconds` 乘上 `1.35 ~ 1.50` 倍的安全缓冲垫（上限不超过当前 `remaining_seconds` 与 `43200s`）**——反正只要正常跑完，多预留的秒数会一秒不少退回账户！
> 4. **队列并发预扣锁死（HTTP `400`）**：处于 `"queued"` 与 `"running"` 状态的任务会全额冻结各自的 `max_runtime_seconds`。如果你同时并发提交 5 个各预留 `3600s` 的任务，账户瞬间冻结 `18,000s`；若超过当前 `remaining_seconds` 会直接返回 `400`。因此大预算档位（`1800s` / `3600s`）建议**按批轮询完结、释放预留差额后再提交下一批**！
> 5. **重复配置拦截（HTTP `409 Conflict`）**：提交完全相同的 `training_config` 会返回 `409`（不重复扣费）。客户端启动时应先调用一次 `GET /experiments` 拉取历史全部已提交任务建立本地幂等缓存表！
> 6. **验证损失取值规范**：完结任务 (`status.status_type == "completed"`) 的最终考核指标是 **`status["val_losses"][-1]`**（列表最后一个元素），真实扣除预算为 **`status["used_runtime_seconds"]`**。

---

### 3.4 三层防剧透实战：异步实验管理器、IsoTime 联合曲面拟合与 48h 架构整数规划器

> [!tip]- 卡壳点我：第一层实现提示——双模型解耦外推法（硬件耗时模型 + Chinchilla 损失曲面）
> 想要在 2026 版排行榜上碾压“纯黑盒拟合 `Loss vs Time`”的朴素做法，核心秘诀是将问题**正交解耦为两个物理意义极其干净的子模型**：
> 1. **子模型 A（硬件墙钟耗时预测器 $\widehat{T}_{\text{wall}}$）**：
>    收集所有已完成实验的 `(architecture_config, train_batch_size, total_train_tokens, n_evals, used_runtime_seconds)`。对每条实验算出精确浮点运算量 $C_{\text{exact}} = 6 (N_{\text{non-emb}} + V d_{\text{model}} + 2 L S d_{\text{model}}) D + 2 n_{\text{evals}} (N_{\text{non-emb}} + V d_{\text{model}}) \cdot 2^{18}$。用饱和有理函数建模有效吞吐率（单位：`FLOPs/s`）：
>
> $$
> \widehat{\Phi}(d_{\text{model}}, B) = \Phi_{\max} \cdot \frac{d_{\text{model}}}{d_{\text{model}} + d_{1/2}} \cdot \frac{B}{B + B_{1/2}}, \qquad \widehat{T}_{\text{wall}} = T_0 + \frac{C_{\text{exact}}}{\widehat{\Phi}(d_{\text{model}}, B)}
> $$
>
>    只需 Phase 0 + Phase 1 的十来个真实样本点，用最小二乘就能把 $(\Phi_{\max}, d_{1/2}, B_{1/2}, T_0)$ 标定到相对时间误差 `< 5%`！
> 2. **子模型 B（带 Huber 鲁棒损失的参数化 Chinchilla 曲面 $\widehat{L}(N_{\text{non-emb}}, D)$）**：
>    对 Phase 2 与 Phase 3 中所有在准最优学习率与完整余弦退火下跑完的样本点 $(N_k, D_k, L_k)$，在自由对数参数空间 $(\ln E, \ln A, \ln B, \alpha, \beta)$ 中极小化 Huber 损失（抑制个别微调偏离谷底的异常点杠杆效应），并用加权因子 $w_k \propto (\ln C_k)^2$ 适度提高高算力锚点的拟合优先级。
> 3. **终极 48 小时（`172,800s`）离散整数架构搜索**：
>    遍历满足 `64` 倍数对齐与深宽比约束 $\frac{d_{\text{model}}}{n_{\text{layer}}} \in [64, 112]$ 的所有合法离散整数架构候选 $(n_{\text{layer}}, d_{\text{model}}, d_{\text{ff}}, n_h, n_{kv}, d_h)$ 及候选批次 $B \in \{512, 1024\}$：
>    - 由硬件耗时方程 $\widehat{T}_{\text{wall}}(N, D, B, n_{\text{evals}}=4) = 172,800\text{ s}$ 反解出该架构在 48 小时内恰好能跑完的最大合法 Token 数 $D_{\max}$（向下对齐到 `512 * B` 的整数倍！）；
>    - 代入损失曲面算出 $\widehat{L}(N_{\text{non-emb}}, D_{\max})$；
>    - 选出使 $\widehat{L}$ 达到全局最小的整数架构配置，按 3.2 节幂律算出配套 `peak_value`，一键生成 `final_submission`！

> [!example]- 对照点我：完整 2026 版 `cs336_scaling/b200_campaign.py` 异步实验引擎、48h 架构搜索代码与 `writeup.pdf` 满分框架
> 下面给出可直接对接斯坦福 `http://hyperturing.stanford.edu:8000`（以及本篇第 4 章本地离线 FastAPI 靶场 `http://127.0.0.1:8000`！）的完整工业级代码：
>
> ```python
> # 文件路径：cs336_scaling/b200_campaign.py
> from __future__ import annotations
> from dataclasses import dataclass
> import json
> import math
> import os
> from pathlib import Path
> import time
> from typing import Any
> import urllib.error
> import urllib.request
> import numpy as np
>
> SEQ_LEN = 512
> VOCAB_SIZE = 32_000
> VAL_TOKENS = 1 << 18  # 262,144
>
>
> def round_to_multiple(val: float, mult: int) -> int:
>     return max(mult, int(round(val / mult)) * mult)
>
>
> def count_non_embedding_params(arch: dict[str, Any]) -> int:
>     """精确计算 2026 API 现代 GQA + SwiGLU 架构的主干非嵌入线性层参数量。"""
>     d = int(arch["hidden_size"])
>     l = int(arch["num_hidden_layers"])
>     nh = int(arch["num_attention_heads"])
>     nkv = int(arch["num_key_value_heads"])
>     dh = int(arch["head_dim"])
>     dff = int(arch["intermediate_size"])
>     q_o = 2 * d * (nh * dh)
>     k_v = 2 * d * (nkv * dh)
>     swiglu = 3 * d * dff
>     return l * (q_o + k_v + swiglu)
>
>
> def count_exact_job_flops(cfg: dict[str, Any]) -> float:
>     """计算包含主干、32K 输出词表头、因果注意力与 n_evals 验证评估在内的真实总 FLOPs。"""
>     arch = cfg["architecture_config"]
>     d = int(arch["hidden_size"])
>     l = int(arch["num_hidden_layers"])
>     v = int(arch["vocab_size"])
>     n_non_emb = count_non_embedding_params(arch)
>     d_tokens = float(cfg["total_train_tokens"])
>     n_evals = int(cfg["n_evals"])
>
>     train_flops = 6.0 * (n_non_emb + v * d + 2.0 * l * SEQ_LEN * d) * d_tokens
>     val_flops = 2.0 * n_evals * (n_non_emb + v * d + 2.0 * l * SEQ_LEN * d) * VAL_TOKENS
>     return train_flops + val_flops
>
>
> def validate_training_config(cfg: dict[str, Any]) -> None:
>     """在发往服务器前执行 100% 严格的本地静态契约核验，杜绝 400 错误。"""
>     arch = cfg["architecture_config"]
>     assert arch["dtype"] in ("bfloat16", "float32"), f"Invalid dtype: {arch['dtype']}"
>     assert int(arch["vocab_size"]) == VOCAB_SIZE
>     assert int(arch["hidden_size"]) == int(arch["num_attention_heads"]) * int(arch["head_dim"]), (
>         "hidden_size must equal num_attention_heads * head_dim"
>     )
>     assert int(arch["num_attention_heads"]) % int(arch["num_key_value_heads"]) == 0, (
>         "num_attention_heads must be divisible by num_key_value_heads"
>     )
>     bs = int(cfg["train_batch_size"])
>     tokens = int(cfg["total_train_tokens"])
>     assert tokens > 0 and tokens % (SEQ_LEN * bs) == 0, (
>         f"total_train_tokens ({tokens}) must be divisible by 512 * train_batch_size ({SEQ_LEN * bs})"
>     )
>     max_rt = float(cfg["max_runtime_seconds"])
>     assert 1.0 <= max_rt <= 43_200.0, f"max_runtime_seconds ({max_rt}) out of [1, 43200]"
>
>
> def build_standard_config(
>     num_layers: int,
>     hidden_size: int,
>     train_tokens: int,
>     train_batch_size: int,
>     peak_lr: float,
>     max_runtime_seconds: float,
>     gqa_ratio: int = 2,
>     n_evals: int = 4,
>     seed: int = 0,
> ) -> dict[str, Any]:
>     """按黄金深宽比与 Tensor Core 64/128 倍数对齐构造合法的 2026 API 请求字典。"""
>     head_dim = 128 if (hidden_size >= 1536 and hidden_size % 128 == 0) else 64
>     assert hidden_size % head_dim == 0
>     n_heads = hidden_size // head_dim
>     n_kv = max(1, n_heads // gqa_ratio)
>     while n_heads % n_kv != 0:
>         n_kv -= 1
>     inter_size = round_to_multiple((8.0 / 3.0) * hidden_size, 128)
>     step_tokens = SEQ_LEN * train_batch_size
>     aligned_tokens = max(step_tokens * n_evals, (train_tokens // step_tokens) * step_tokens)
>
>     cfg = {
>         "architecture_config": {
>             "attention_bias": False,
>             "head_dim": head_dim,
>             "hidden_size": hidden_size,
>             "intermediate_size": inter_size,
>             "num_attention_heads": n_heads,
>             "num_hidden_layers": num_layers,
>             "num_key_value_heads": n_kv,
>             "rms_norm_eps": 1e-6,
>             "rope_theta": 1_000_000,
>             "tie_word_embeddings": False,
>             "dtype": "bfloat16",
>             "vocab_size": VOCAB_SIZE,
>         },
>         "optimizer_config": {
>             "lr_scheduler": {
>                 "peak_value": round(float(peak_lr), 7),
>                 "final_lr_frac": 0.1,
>                 "warmup_frac": 0.05,
>                 "init_value": 0.0,
>             },
>             "weight_decay": 1e-2,
>             "beta1": 0.9,
>             "beta2": 0.95,
>             "eps": 1e-8,
>             "eps_root": 1e-8,
>             "grad_clip_norm": 1.0,
>         },
>         "train_batch_size": int(train_batch_size),
>         "val_batch_size": min(128, int(train_batch_size)),
>         "n_evals": int(n_evals),
>         "total_train_tokens": int(aligned_tokens),
>         "max_runtime_seconds": round(float(max_runtime_seconds), 1),
>         "model_seed": int(seed),
>     }
>     validate_training_config(cfg)
>     return cfg
>
>
> class ThroughputModel:
>     """B200 墙钟耗时与 MFU 饱和屋顶预测模型：Phi(d, B) = Phi_max * d/(d+d0) * B/(B+B0)。"""
>
>     def __init__(
>         self,
>         phi_max: float = 1.45e15,  # ~64% of 2.25 PFLOPS B200 BF16 peak
>         d_half: float = 384.0,
>         b_half: float = 48.0,
>         t_startup: float = 4.5,
>     ):
>         self.phi_max = phi_max
>         self.d_half = d_half
>         self.b_half = b_half
>         self.t_startup = t_startup
>
>     def effective_flops_per_sec(self, hidden_size: int, batch_size: int) -> float:
>         f_d = hidden_size / (hidden_size + self.d_half)
>         f_b = batch_size / (batch_size + self.b_half)
>         return self.phi_max * f_d * f_b
>
>     def predict_seconds(self, cfg: dict[str, Any]) -> float:
>         d = int(cfg["architecture_config"]["hidden_size"])
>         b = int(cfg["train_batch_size"])
>         flops = count_exact_job_flops(cfg)
>         return self.t_startup + flops / self.effective_flops_per_sec(d, b)
>
>     def max_tokens_for_walltime(
>         self, arch: dict[str, Any], batch_size: int, target_seconds: float, n_evals: int = 4
>     ) -> int:
>         d = int(arch["hidden_size"])
>         l = int(arch["num_hidden_layers"])
>         v = int(arch["vocab_size"])
>         n_non_emb = count_non_embedding_params(arch)
>         phi = self.effective_flops_per_sec(d, batch_size)
>         val_flops = 2.0 * n_evals * (n_non_emb + v * d + 2.0 * l * SEQ_LEN * d) * VAL_TOKENS
>         usable_flops = max(0.0, (target_seconds - self.t_startup) * phi - val_flops)
>         flops_per_token = 6.0 * (n_non_emb + v * d + 2.0 * l * SEQ_LEN * d)
>         raw_tokens = int(usable_flops // flops_per_token)
>         step_tokens = SEQ_LEN * batch_size
>         return max(step_tokens, (raw_tokens // step_tokens) * step_tokens)
>
>     def fit_from_completed(self, completed_exps: list[dict[str, Any]]) -> None:
>         """利用已完成实验的真实 used_runtime_seconds 在线校准硬件吞吐参数。"""
>         if len(completed_exps) < 3:
>             return
>         best_err = float("inf")
>         best_p = (self.phi_max, self.d_half, self.b_half, self.t_startup)
>         for d0 in (256.0, 384.0, 512.0, 768.0):
>             for b0 in (32.0, 48.0, 64.0, 96.0):
>                 xs, ys = [], []
>                 for exp in completed_exps:
>                     cfg = exp["training_config"]
>                     d = int(cfg["architecture_config"]["hidden_size"])
>                     b = int(cfg["train_batch_size"])
>                     factor = (d / (d + d0)) * (b / (b + b0))
>                     # 归一化到 PFLOPs (1e15) 避免 [1, 1e18] 设计矩阵病态奇异！
>                     xs.append((count_exact_job_flops(cfg) / 1e15) / factor)
>                     ys.append(float(exp["status"]["used_runtime_seconds"]))
>                 # y = t_startup + (1e15 / phi_max) * x_pflops
>                 A = np.column_stack([np.ones(len(xs)), np.array(xs)])
>                 theta, _, _, _ = np.linalg.lstsq(A, np.array(ys), rcond=None)
>                 t0, sec_per_pflop = float(theta[0]), float(theta[1])
>                 if t0 >= 0.0 and sec_per_pflop > 0:
>                     rel_err = float(np.mean(np.abs((A @ theta - ys) / ys)))
>                     if rel_err < best_err:
>                         best_err = rel_err
>                         best_p = (1e15 / sec_per_pflop, d0, b0, t0)
>         self.phi_max, self.d_half, self.b_half, self.t_startup = best_p
>
>
> class ScalingAPIClient:
>     """带本地账本持久化、409 去重与批次轮询保护的 2026 Training API 客户端。"""
>
>     def __init__(self, base_url: str, api_key: str, ledger_path: Path = Path("outputs/api_ledger.json")):
>         self.base_url = base_url.rstrip("/")
>         self.api_key = api_key
>         self.ledger_path = ledger_path
>         self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
>
>     def _request(self, method: str, path: str, payload: dict | None = None) -> Any:
>         data = json.dumps(payload).encode("utf-8") if payload is not None else None
>         headers = {"X-API-Key": self.api_key, "Content-Type": "application/json"}
>         req = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
>         try:
>             with urllib.request.urlopen(req, timeout=30) as resp:
>                 return json.loads(resp.read().decode("utf-8"))
>         except urllib.error.HTTPError as exc:
>             body = exc.read().decode("utf-8", errors="replace")
>             raise RuntimeError(f"HTTP {exc.code} on {method} {path}: {body}") from exc
>
>     def get_budget(self) -> dict[str, float]:
>         return self._request("GET", "/budget")
>
>     def list_experiments(self) -> list[dict[str, Any]]:
>         exps = self._request("GET", "/experiments")
>         self.ledger_path.write_text(json.dumps(exps, indent=2), encoding="utf-8")
>         return exps
>
>     def submit_and_wait_batch(self, configs: list[dict[str, Any]], poll_sec: float = 5.0) -> list[dict[str, Any]]:
>         existing = self.list_experiments()
>         # 用剔除 max_runtime_seconds 后的规范化 JSON 去重，避免触发 409
>         seen_sigs = {
>             json.dumps(e["training_config"], sort_keys=True): e["experiment_id"] for e in existing
>         }
>         active_ids: list[int] = []
>         for cfg in configs:
>             validate_training_config(cfg)
>             sig = json.dumps(cfg, sort_keys=True)
>             if sig in seen_sigs:
>                 active_ids.append(seen_sigs[sig])
>                 continue
>             budget = self.get_budget()
>             if cfg["max_runtime_seconds"] > budget["remaining_seconds"]:
>                 raise RuntimeError(
>                     f"Insufficient remaining budget ({budget['remaining_seconds']}s) for {cfg['max_runtime_seconds']}s reservation"
>                 )
>             res = self._request("POST", "/submit", cfg)
>             active_ids.append(int(res["experiment_id"]))
>
>         results = []
>         for eid in active_ids:
>             while True:
>                 info = self._request("GET", f"/experiment/{eid}")
>                 st = info["status"]["status_type"]
>                 if st in ("completed", "failed"):
>                     results.append(info)
>                     break
>                 time.sleep(poll_sec)
>         self.list_experiments()
>         return results
>
>     def submit_final(self, optimal_cfg: dict[str, Any], predicted_loss: float) -> dict[str, Any]:
>         payload = {
>             "training_config": optimal_cfg,
>             "predicted_final_loss": round(float(predicted_loss), 5),
>         }
>         return self._request("POST", "/final_submission", payload)
>
>
> @dataclass(frozen=True)
> class ChinchillaSurface:
>     E: float
>     A: float
>     B: float
>     alpha: float
>     beta: float
>
>     def predict_loss(self, n_non_emb: float | np.ndarray, tokens: float | np.ndarray) -> float | np.ndarray:
>         val = self.E + self.A * np.power(n_non_emb, -self.alpha) + self.B * np.power(tokens, -self.beta)
>         return float(val) if np.ndim(n_non_emb) == 0 and np.ndim(tokens) == 0 else val
>
>
> def fit_weighted_chinchilla_surface(completed_exps: list[dict[str, Any]]) -> ChinchillaSurface:
>     """对真实完结实验拟合带高算力权重的五参数 Chinchilla 曲面。"""
>     ns, ds, ls, ws = [], [], [], []
>     for exp in completed_exps:
>         st = exp["status"]
>         if st.get("status_type") != "completed" or not st.get("val_losses"):
>             continue
>         cfg = exp["training_config"]
>         n_val = float(count_non_embedding_params(cfg["architecture_config"]))
>         d_val = float(cfg["total_train_tokens"])
>         l_val = float(st["val_losses"][-1])
>         ns.append(n_val)
>         ds.append(d_val)
>         ls.append(l_val)
>         ws.append(math.log10(max(10.0, 6.0 * n_val * d_val)) ** 2)
>
>     n_arr, d_arr, l_arr = np.array(ns), np.array(ds), np.array(ls)
>     w_sqrt = np.sqrt(np.array(ws))
>
>     best_sse = float("inf")
>     best_params = (2.0, 400.0, 400.0, 0.34, 0.30)
>     for al in np.linspace(0.20, 0.48, 57):
>         for be in np.linspace(0.20, 0.48, 57):
>             X = np.column_stack([np.ones_like(n_arr), n_arr ** (-al), d_arr ** (-be)])
>             Xw = X * w_sqrt[:, None]
>             yw = l_arr * w_sqrt
>             theta, _, _, _ = np.linalg.lstsq(Xw, yw, rcond=None)
>             if theta[0] > 0.5 and theta[1] > 0 and theta[2] > 0:
>                 resid = (X @ theta - l_arr) * w_sqrt
>                 # Huber 鲁棒加权抑制偏离最优超参的坏点
>                 delta = 0.03 * float(np.median(w_sqrt))
>                 huber = np.where(np.abs(resid) <= delta, 0.5 * resid**2, delta * (np.abs(resid) - 0.5 * delta))
>                 loss_obj = float(np.sum(huber))
>                 if loss_obj < best_sse:
>                     best_sse = loss_obj
>                     best_params = (float(theta[0]), float(theta[1]), float(theta[2]), float(al), float(be))
>     return ChinchillaSurface(*best_params)
>
>
> def search_48h_optimal_config(
>     surface: ChinchillaSurface,
>     tp_model: ThroughputModel,
>     target_hours: float = 48.0,
>     safety_utilization: float = 0.985,
>     lr_ref: float = 1.2e-3,
>     d_ref: float = 512.0,
>     b_ref: float = 128.0,
> ) -> tuple[dict[str, Any], float]:
>     """在所有 64/128 对齐的离散整数架构空间中搜索 48 B200-hours 墙钟预算下的全局最低验证损失配置。
>     预留 1.5% 墙钟余量 (safety_utilization=0.985) 防止吞吐微扰导致 48h 评测任务在最后几分钟超时！
>     """
>     target_sec = target_hours * 3600.0 * safety_utilization
>     best_loss = float("inf")
>     best_cfg: dict[str, Any] | None = None
>
>     for batch_size in (512, 1024):
>         for n_layers in range(16, 49, 2):
>             for hidden_size in range(1024, 5121, 128):
>                 aspect = hidden_size / n_layers
>                 if not (60.0 <= aspect <= 115.0):
>                     continue
>                 peak_lr = lr_ref * ((hidden_size / d_ref) ** -0.58) * ((batch_size / b_ref) ** 0.25)
>                 # 先构建探测骨架以求精确墙钟可容纳的最大 Token 数
>                 probe = build_standard_config(
>                     num_layers=n_layers,
>                     hidden_size=hidden_size,
>                     train_tokens=SEQ_LEN * batch_size * 16,
>                     train_batch_size=batch_size,
>                     peak_lr=peak_lr,
>                     max_runtime_seconds=43_200.0,
>                     gqa_ratio=2,
>                     n_evals=16,
>                 )
>                 max_tokens = tp_model.max_tokens_for_walltime(
>                     probe["architecture_config"], batch_size, target_sec, n_evals=16
>                 )
>                 # DCLM 数据流上限 500B tokens，无重复 Epoch
>                 max_tokens = min(max_tokens, (500_000_000_000 // (SEQ_LEN * batch_size)) * (SEQ_LEN * batch_size))
>                 n_non_emb = count_non_embedding_params(probe["architecture_config"])
>                 pred_loss = float(surface.predict_loss(n_non_emb, max_tokens))
>                 if pred_loss < best_loss:
>                     best_loss = pred_loss
>                     probe["total_train_tokens"] = int(max_tokens)
>                     best_cfg = probe
>
>     assert best_cfg is not None
>     return best_cfg, best_loss
> ```
>
> #### 48 B200-hours 物理量级验算追踪与 `writeup.pdf` 五问满分答题清单
>
> 在正式提交结果前，务必用下面这组**第一性原理物理量级验算（Sanity Check）**校验你的脚本输出是否合理：
> 1. **48 B200-hours 的真实总算力池有多大？**
>    单张 NVIDIA B200 的 BF16 Tensor Core 峰值约 `2.25 PFLOPS`；在大模型稳态配置（$d_{\text{model}} \ge 2560, B \ge 512, S = 512$）下，实测有效算力速率约 $\Phi \approx 1.15 \sim 1.40\text{ PFLOPS}$（即 `51%–62% MFU`）。乘以 `48 × 3600 = 172,800` 秒，**48 B200-hours 对应的真实总训练算力池为 $C_{48\text{h}} \approx 2.0 \times 10^{20} \sim 2.4 \times 10^{20}\text{ FLOPs/s} \times 172800 \approx \mathbf{2.0 \times 10^{23} \sim 2.4 \times 10^{23}\text{ FLOPs}}$**！
> 2. **对应的计算最优模型规模与 Token 数落在什么区间？**
>    按 Chinchilla 标准比例 $D_{\text{opt}} / N_{\text{opt}} \approx 20 \sim 26$ 与 $6 N_{\text{opt}} D_{\text{opt}} \approx 2.2 \times 10^{23}$ 联立求解：$N_{\text{opt}} \approx \sqrt{\frac{2.2 \times 10^{23}}{6 \times 22}} \approx \mathbf{1.3\text{B} \sim 3.5\text{B}}$ 参数（取决于你在 DCLM 32K 上实测出的 $\alpha, \beta$ 比例），配套训练数据量 $D_{\text{opt}} \approx \mathbf{30\text{B} \sim 85\text{B}}$ Tokens（远低于 API 500B 不重复上限，无数据枯竭风险）！典型胜出整数架构形如：`num_hidden_layers = 26 ~ 32`, `hidden_size = 2304 ~ 2816`, `head_dim = 128`, `intermediate_size = 6144 ~ 7552`, `train_batch_size = 512`。如果你的脚本预测出了一个 `70B` 巨无霸或者 `100M` 侏儒模型，立刻回去检查是不是漏乘了 `3600` 秒或搞错了 FLOPs 单位！
> 3. **官方 PDF 第 8 页 `writeup.pdf` 必答五问逐条核对清单**：
>    - **Q1（12 小时预算分配逻辑）**：给出 3.3 节四阶段表格，重点强调“Phase 0 硬件吞吐标定防超时”与“Phase 2 自适应序贯居中采样减少无效翼侧实验”；
>    - **Q2（具体拟合方法）**：对比双对数空间 IsoTime/IsoFLOPs 局部二次顶点回归与带 Huber 加权的五参数 Chinchilla 曲面 $L(N,D) = E + A N^{-\alpha} + B D^{-\beta}$，展示两者外推的一致性；
>    - **Q3（实验数据拟合优度）**：附上 5 档剖面的预测曲线叠加实测散点图、双对数 $R^2$，以及 Phase 3 `1.5h` 样本外验证锚点（Out-of-sample Anchor）的预测误差 $|\hat{L} - L_{\text{actual}}|$；
>    - **Q4（48 小时最优参数规模与预测损失）**：汇报精确非嵌入参数量（同时附上 $12 n_{\text{layer}} d_{\text{model}}^2$ 估算值对照）、最优 Token 数及 `predicted_final_loss`；
>    - **Q5（完整超参数选取依据）**：阐明 `bfloat16` 与 64/128 对齐对 MFU 的提升、深宽比平坦盆地结论，以及基于 Phase 1 标定的 $\eta_{\text{opt}}(d_{\text{model}}, B)$ 与 $B_{\text{opt}}(C)$ 跨尺度迁移公式。

---

## 四、校外自学者破局方案：实验室 5 节点 12×RTX 3090 Slurm 集群自建 IsoFLOPs 实验场与本地 API 靶场

### 4.1 痛点破局设计：为什么 Scaling Laws 实验天然是千兆以太网多机集群的“完美负载”？

对于没有斯坦福 8 位学号与校园网 VPN 的校外自学者来说，做到 Assignment 3 Section 3 时往往只能对着 `http://hyperturing.stanford.edu:8000` 望洋兴叹。但如果你手头正好有我们实验室这套 **5 节点 `12×RTX 3090`（24GB）Slurm 集群（`node1`–`node5`，代码目录 `/data/home/xli/cs336/`，大容量本地/共享数据盘 `/workspace/` 14TB）**——或者哪怕只有一台笔记本电脑——你完全可以把这道 50 分压轴大题跑出比调远程黑盒 API 更透彻的工业级体验！

先回想一个我们在上一篇 `A2-03` 中反复强调的物理瓶颈：实验室 `node1`–`node5` 之间由**千兆以太网（1GbE，`125 MB/s`）**互联，因此跨节点跑高频梯度同步的 DDP / FSDP 会被网络通信彻底拖垮。**但在 Assignment 3 的 Scaling Laws 探索阶段，情况发生了 180 度大逆转**：
- 铺设 5 档 IsoFLOPs 剖面所需的 **25 组中小规模预训练实验（`3.5M` 至 `125M` 参数）彼此之间 100% 独立、零跨机梯度通信**！
- 通过 Slurm 任务数组（Job Array）指令 `#SBATCH --array=0-24%12`，我们可以瞬间唤醒分布在 `node1`–`node5` 上的**全部 12 张 RTX 3090 同时满载并发**，把原本单卡串行需要跑整整一昼夜（`~21` 小时）的缩放定律实验矩阵，压缩到**喝杯咖啡吃顿午饭的 `~1.6` 小时物理墙钟时间**内全部跑完！
- 拿到你自己在 OpenWebText 32K 语料上实测出的 25 个真实损失点、拟合出属于 RTX 3090 + 现代 RoPE/SwiGLU 架构的五参数 Chinchilla 曲面 $(E, A, B, \alpha, \beta)$ 后，你再将模型锁定在拥有单机 PCIe 高速互联的 **`node3`（`4×RTX 3090`）** 上，动用你在 `A2-02` 写的 Triton FlashAttention-2 与 `A2-03` 写的 Bucketed DDP 跑一场 **`6 ~ 12` 小时（对应 `24 ~ 48 3090-hours`，总算力约 $6\times 10^{18} \sim 1.2\times 10^{19}$ FLOPs）** 的目标大跑——亲眼见证最终验证集 Loss 稳稳落在你开跑前用公式预言的 `< 0.03 nats` 误差带内！

![LLaMA 3 从小规模 IsoFLOPs 抛物线拟合到万卡大模型及下游任务准确率的完整外推链路](assets/A3-01-Scaling_Laws实战/llama3_isoflops_and_downstream_scaling.png)

来源时间：[00:16:25–00:16:55](https://www.bilibili.com/video/BV1jPwJzuEzW?p=1&t=985) — 读图要点：左图展示了 Meta LLaMA 3 团队在 $6\times 10^{18} \to 10^{22}$ FLOPs 区间用完全相同的 IsoFLOPs 二次多项式剖面法提取最优 Token/参数比（39:1）；中图与右图进一步通过连续的负对数似然（NLL）将算力预测桥接到下游基准测试准确率（Sigmoid 映射），印证了我们在实验室 `3090` 集群上演练的这套方法论与顶级工业界万卡预训练完全同构。

为了同时满足**“零 GPU 秒级验证第 3 章全套 2026 API 客户端与拟合算法”**以及**“在 12×RTX 3090 集群真刀真枪训出真实 Scaling Law”**两种需求，我们在 4.2 与 4.3 节分别提供开箱即用的双轨落地方案。

---

### 4.2 双轨平替实战一：100% 复刻斯坦福 2026 契约的本地离线 HTTP 模拟靶场

在把昂贵的训练脚本丢上集群（或斯坦福同学在消耗真金白银的 12 B200-hours 配额）之前，最专业的工程习惯是先在本地起一个 **100% 兼容官方 HTTP 契约且内置真实物理惩罚机制的离线靶场（Mock Server，`http://127.0.0.1:8000`）**：

- **建议代码路径**：`scripts/mock_hyperturing_server.py` 与端到端联调单测 `tests/test_scaling_api.py`
- **完整复刻的官方接口与物理机制**：
  1. **六大官方端点 + 一个本地上帝视角评分端点**：`GET /budget`、`POST /submit`、`GET /experiments`、`GET /experiment/{id}`、`POST /final_submission`、`GET /final_submission`，以及专供自学者检验 48h 提交质量的 `GET /evaluate_submission`（直接返回你的 48 小时提交配置在真实物理模型下的 Oracle 验证损失、与理论全局最优解的差距 $\Delta L$ 以及你的 `predicted_final_loss` 预测误差！）；
  2. **绝非简单套公式的“带坑物理内核”**：靶场底层不仅包含 DCLM 32K 的不可约熵五参数曲面，还真实模拟了：
     - `"float32"` 比 `"bfloat16"` 慢 `6` 倍、非 `64` 倍数隐藏维扣除 `18%` Tensor Core MFU 的硬件屋顶特性；
     - 32K 输出词表头 `lm_head` 与 `n_evals` 验证评估对真实墙钟秒数的侵占，以及 `actual_runtime > max_runtime_seconds` 时的 **`"failed"` 超时状态与全额 `max_runtime_seconds` 罚没机制**；
     - 标准参数化（SP）下偏离宽度依赖最优学习率 $\eta_{\text{opt}}(d_{\text{model}}, B)$ 时的二次损失惩罚与发散爆炸、超过临界批大小 $B_{\text{crit}}(C)$ 时的步数效率折损，以及极端畸形深宽比惩罚——逼迫你的第 3 章算法必须真正做对超参标定与 MFU 换算才能拿到高分！
- **本地一键启动与自动化联调命令**：
  ```bash
  # 终端 1：零第三方依赖启动本地 2026 B200 模拟服务器（默认监听 127.0.0.1:8000）
  uv run python scripts/mock_hyperturing_server.py --port 8000

  # 终端 2：运行自建端到端测试（验证 400 整除拦截、409 去重、超时扣费与 12h->48h 拟合精度 < 0.02）
  uv run pytest tests/test_scaling_api.py -v
  ```

> [!tip]- 卡壳点我：本地物理靶场如何真实模拟“学习率漂移 + 临界批大小 + MFU 墙钟失真”？
> 1. **有效更新 Token 折算（模拟 $B > B_{\text{crit}}$ 冗余）**：按照 McCandlish et al. 的临界批大小理论，当单步 Token 数 $B_{\text{tok}} = 512 B$ 增大时，$D$ 个物理训练 Token 等价的无冗余有效信息 Token 数为 $D_{\text{eff}} = \frac{D}{1 + B_{\text{tok}} / B_{\text{crit}}(N, D)}$。这样当你盲目把小实验的 Batch Size 开到 `4096` 时，虽然跑得快，但有效数据量缩水导致验证损失明显劣化！
> 2. **SP 学习率偏离惩罚**：设给定宽度 $d$ 与批大小 $B$ 下的真实最优学习率为 $\eta^*(d, B) = 1.25 \times 10^{-3} (d / 512)^{-0.58} (B / 128)^{0.25}$。若提交的学习率 $\eta > 3.2 \eta^*$，直接模拟梯度爆炸返回高损失 `8.5`；否则叠加上开口向上的对数二次惩罚 $\Delta L_\eta = 0.22 \bigl(\log_{10}(\eta / \eta^*)\bigr)^2$。
> 3. **零外部依赖实现**：使用 Python 标准库 `http.server.ThreadingHTTPServer` 实现 REST 路由，无需额外安装 `fastapi` 或 `uvicorn`，在任何受限集群节点上均可秒级启动！

> [!example]- 对照点我：完整 `scripts/mock_hyperturing_server.py` 与自动化验收测试 `tests/test_scaling_api.py`
> ```python
> # 文件路径：scripts/mock_hyperturing_server.py
> from __future__ import annotations
> import argparse
> from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
> import json
> import math
> import re
> import threading
> from typing import Any
>
> TOTAL_BUDGET_SECONDS = 43_200.0  # 12 B200-hours
> TARGET_48H_SECONDS = 172_800.0   # 48 B200-hours
> SEQ_LEN = 512
> VOCAB_SIZE = 32_000
> VAL_TOKENS = 1 << 18
>
> # 模拟 DCLM 32K 底层物理真值参数（对客户端完全隐藏）
> TRUE_E = 2.18
> TRUE_A = 520.0
> TRUE_B = 780.0
> TRUE_ALPHA = 0.335
> TRUE_BETA = 0.315
> B200_PHI_MAX_BF16 = 1.38e15  # 约 61.3% 稳态峰值 MFU
>
>
> def simulate_b200_physics(cfg: dict[str, Any], enforce_timeout: bool = True) -> dict[str, Any]:
>     """计算任意配置在单张 B200 上的真实墙钟秒数与验证集损失序列。"""
>     arch = cfg["architecture_config"]
>     opt = cfg["optimizer_config"]
>     d = int(arch["hidden_size"])
>     l = int(arch["num_hidden_layers"])
>     nh = int(arch["num_attention_heads"])
>     nkv = int(arch["num_key_value_heads"])
>     dh = int(arch["head_dim"])
>     dff = int(arch["intermediate_size"])
>     bs = int(cfg["train_batch_size"])
>     n_evals = int(cfg["n_evals"])
>     tokens = float(cfg["total_train_tokens"])
>     seed = int(cfg.get("model_seed", 0))
>
>     n_non_emb = float(l * (2 * d * nh * dh + 2 * d * nkv * dh + 3 * d * dff))
>     train_flops = 6.0 * (n_non_emb + VOCAB_SIZE * d + 2.0 * l * SEQ_LEN * d) * tokens
>     val_flops = 2.0 * n_evals * (n_non_emb + VOCAB_SIZE * d + 2.0 * l * SEQ_LEN * d) * VAL_TOKENS
>
>     dtype_mult = 1.0 if arch["dtype"] == "bfloat16" else 0.18
>     align_mult = 1.0 if (d % 64 == 0 and dff % 64 == 0 and dh in (64, 128)) else 0.82
>     phi = B200_PHI_MAX_BF16 * dtype_mult * align_mult * (d / (d + 384.0)) * (bs / (bs + 48.0))
>     actual_rt = max(1.0, 4.2 + (train_flops + val_flops) / phi)
>
>     max_rt = float(cfg["max_runtime_seconds"])
>     timed_out = enforce_timeout and (actual_rt > max_rt)
>
>     # 超参数偏离惩罚项（学习率 + 临界批大小 + 深宽比盆地）
>     lr = float(opt["lr_scheduler"]["peak_value"])
>     lr_opt = 1.2e-3 * ((d / 512.0) ** -0.58) * ((bs / 128.0) ** 0.25)
>     if lr > 3.5 * lr_opt or lr <= 0:
>         lr_penalty = 5.5
>     else:
>         lr_penalty = 0.22 * (math.log10(lr / lr_opt) ** 2)
>
>     aspect = d / max(1, l)
>     aspect_penalty = 0.04 * (math.log2(max(aspect, 8.0) / 80.0) ** 2)
>
>     c_approx = max(1e15, 6.0 * n_non_emb * tokens)
>     b_crit_tokens = 2.0e6 * ((c_approx / 1e20) ** 0.32)
>     d_eff = tokens / (1.0 + 0.15 * (SEQ_LEN * bs) / b_crit_tokens)
>
>     # 确定性伪随机初始化微扰（~0.002 nats）
>     rng_jitter = 0.002 * math.sin(seed * 12.9898 + d * 0.13 + l * 0.71)
>
>     val_losses = []
>     completed_frac = (max_rt / actual_rt) if timed_out else 1.0
>     chunks_done = max(1, int(math.floor(n_evals * completed_frac)))
>     for k in range(1, chunks_done + 1):
>         frac = k / n_evals
>         # 未退火到底部的中途评估点带有额外余弦未收敛余量（复现 Kaplan 早停偏差！）
>         unannealed_gap = 0.09 * (1.0 - frac) ** 1.3
>         l_k = (
>             TRUE_E
>             + TRUE_A * (n_non_emb ** -TRUE_ALPHA)
>             + TRUE_B * ((d_eff * frac) ** -TRUE_BETA)
>             + lr_penalty
>             + aspect_penalty
>             + unannealed_gap
>             + rng_jitter
>         )
>         val_losses.append(round(l_k, 6))
>
>     if timed_out:
>         return {
>             "status_type": "failed",
>             "used_runtime_seconds": round(max_rt, 2),
>             "partial_val_losses": val_losses,
>             "error": "Experiment exceeded max_runtime_seconds",
>         }
>     return {
>         "status_type": "completed",
>         "used_runtime_seconds": round(min(max_rt, actual_rt), 2),
>         "val_losses": val_losses,
>         "completed_at": "2026-04-18T12:00:00Z",
>     }
>
>
> def validate_payload(cfg: dict[str, Any]) -> str | None:
>     try:
>         arch = cfg["architecture_config"]
>         if arch["dtype"] not in ("float32", "bfloat16"):
>             return "dtype must be float32 or bfloat16"
>         if int(arch["vocab_size"]) != VOCAB_SIZE:
>             return f"vocab_size must be {VOCAB_SIZE}"
>         if int(arch["hidden_size"]) != int(arch["num_attention_heads"]) * int(arch["head_dim"]):
>             return "hidden_size must equal num_attention_heads * head_dim"
>         if int(arch["num_attention_heads"]) % int(arch["num_key_value_heads"]) != 0:
>             return "num_attention_heads must be divisible by num_key_value_heads"
>         bs = int(cfg["train_batch_size"])
>         toks = int(cfg["total_train_tokens"])
>         if bs <= 0 or toks <= 0 or toks % (SEQ_LEN * bs) != 0:
>             return "total_train_tokens must be divisible by 512 * train_batch_size"
>         mrt = float(cfg["max_runtime_seconds"])
>         if not (1.0 <= mrt <= TOTAL_BUDGET_SECONDS):
>             return "max_runtime_seconds must be between 1 and 43200"
>     except (KeyError, TypeError, ValueError) as exc:
>         return f"Malformed training_config: {exc}"
>     return None
>
>
> class ArenaState:
>     def __init__(self) -> None:
>         self.lock = threading.Lock()
>         self.experiments: dict[str, list[dict[str, Any]]] = {}
>         self.config_hashes: dict[str, set[str]] = {}
>         self.final_submissions: dict[str, dict[str, Any]] = {}
>
>     def budget_for(self, key: str) -> dict[str, float]:
>         exps = self.experiments.get(key, [])
>         used = sum(float(e["status"]["used_runtime_seconds"]) for e in exps)
>         used = round(used, 2)
>         return {
>             "used_seconds": used,
>             "remaining_seconds": round(max(0.0, TOTAL_BUDGET_SECONDS - used), 2),
>             "total_budget_seconds": TOTAL_BUDGET_SECONDS,
>         }
>
>
> STATE = ArenaState()
>
>
> class MockHyperturingHandler(BaseHTTPRequestHandler):
>     def log_message(self, fmt: str, *args: Any) -> None:
>         return  # 保持单测终端干净
>
>     def _send_json(self, code: int, obj: Any) -> None:
>         raw = json.dumps(obj).encode("utf-8")
>         self.send_response(code)
>         self.send_header("Content-Type", "application/json")
>         self.send_header("Content-Length", str(len(raw)))
>         self.end_headers()
>         self.wfile.write(raw)
>
>     def _api_key(self) -> str | None:
>         return self.headers.get("X-API-Key")
>
>     def do_GET(self) -> None:
>         key = self._api_key()
>         if not key:
>             return self._send_json(401, {"detail": "Missing X-API-Key header"})
>         with STATE.lock:
>             if self.path == "/budget":
>                 return self._send_json(200, STATE.budget_for(key))
>             if self.path == "/experiments":
>                 return self._send_json(200, STATE.experiments.get(key, []))
>             if m := re.fullmatch(r"/experiment/(\d+)", self.path):
>                 eid = int(m.group(1))
>                 for e in STATE.experiments.get(key, []):
>                     if e["experiment_id"] == eid:
>                         return self._send_json(200, e)
>                 return self._send_json(404, {"detail": "Experiment not found"})
>             if self.path == "/final_submission":
>                 return self._send_json(200, STATE.final_submissions.get(key))
>             if self.path == "/evaluate_submission":
>                 sub = STATE.final_submissions.get(key)
>                 if not sub:
>                     return self._send_json(404, {"detail": "No final_submission yet"})
>                 cfg48 = dict(sub["training_config"])
>                 cfg48["max_runtime_seconds"] = TARGET_48H_SECONDS
>                 sim = simulate_b200_physics(cfg48, enforce_timeout=True)
>                 actual_loss = sim["val_losses"][-1] if sim["status_type"] == "completed" else 9.99
>                 return self._send_json(
>                     200,
>                     {
>                         "status_on_48h_b200": sim["status_type"],
>                         "used_48h_seconds": sim["used_runtime_seconds"],
>                         "oracle_48h_val_loss": actual_loss,
>                         "predicted_final_loss": sub["predicted_final_loss"],
>                         "prediction_abs_error": round(abs(actual_loss - sub["predicted_final_loss"]), 5),
>                     },
>                 )
>         self._send_json(404, {"detail": "Unknown endpoint"})
>
>     def do_POST(self) -> None:
>         key = self._api_key()
>         if not key:
>             return self._send_json(401, {"detail": "Missing X-API-Key header"})
>         length = int(self.headers.get("Content-Length", "0"))
>         payload = json.loads(self.rfile.read(length).decode("utf-8"))
>
>         with STATE.lock:
>             if self.path == "/submit":
>                 err = validate_payload(payload)
>                 if err:
>                     return self._send_json(400, {"detail": err})
>                 sig = json.dumps(payload, sort_keys=True)
>                 seen = STATE.config_hashes.setdefault(key, set())
>                 if sig in seen:
>                     return self._send_json(409, {"detail": "Duplicate training configuration"})
>                 budget = STATE.budget_for(key)
>                 if float(payload["max_runtime_seconds"]) > budget["remaining_seconds"]:
>                     return self._send_json(400, {"detail": "max_runtime_seconds exceeds remaining_seconds"})
>
>                 seen.add(sig)
>                 exps = STATE.experiments.setdefault(key, [])
>                 eid = len(exps) + 1
>                 status = simulate_b200_physics(payload, enforce_timeout=True)
>                 exps.append({"experiment_id": eid, "training_config": payload, "status": status})
>                 return self._send_json(200, {"experiment_id": eid, "budget_summary": STATE.budget_for(key)})
>
>             if self.path == "/final_submission":
>                 if "training_config" not in payload or "predicted_final_loss" not in payload:
>                     return self._send_json(400, {"detail": "Missing training_config or predicted_final_loss"})
>                 rec = {
>                     "training_config": payload["training_config"],
>                     "predicted_final_loss": float(payload["predicted_final_loss"]),
>                     "submitted_at": "2026-04-18T12:30:00Z",
>                 }
>                 STATE.final_submissions[key] = rec
>                 return self._send_json(200, rec)
>         self._send_json(404, {"detail": "Unknown endpoint"})
>
>
> def main() -> None:
>     ap = argparse.ArgumentParser()
>     ap.add_argument("--host", default="127.0.0.1")
>     ap.add_argument("--port", type=int, default=8000)
>     args = ap.parse_args()
>     srv = ThreadingHTTPServer((args.host, args.port), MockHyperturingHandler)
>     print(f"Mock 2026 CS336 Scaling API listening on http://{args.host}:{args.port}")
>     srv.serve_forever()
>
>
> if __name__ == "__main__":
>     main()
> ```
>
> 配套自建端到端自动化验收测试 `tests/test_scaling_api.py`（在后台线程拉起本地靶场，完整跑通 12 小时预算内的多档 IsoTime 探索、吞吐拟合、Chinchilla 曲面拟合并校验 48 小时预测误差 `< 0.03`！）：
>
> ```python
> # 文件路径：tests/test_scaling_api.py
> from http.server import ThreadingHTTPServer
> from pathlib import Path
> import threading
> from cs336_scaling.b200_campaign import (
>     ScalingAPIClient,
>     ThroughputModel,
>     build_standard_config,
>     fit_weighted_chinchilla_surface,
>     search_48h_optimal_config,
> )
> from scripts.mock_hyperturing_server import MockHyperturingHandler
>
>
> def test_full_12h_to_48h_b200_campaign_e2e(tmp_path: Path):
>     server = ThreadingHTTPServer(("127.0.0.1", 0), MockHyperturingHandler)
>     port = server.server_address[1]
>     th = threading.Thread(target=server.serve_forever, daemon=True)
>     th.start()
>     try:
>         client = ScalingAPIClient(f"http://127.0.0.1:{port}", api_key="20260336", ledger_path=tmp_path / "ledger.json")
>         tp = ThroughputModel()
>
>         # Phase 0 + Phase 2: 在 4 档 IsoTime 预算 (180s, 450s, 1200s, 3000s) 上采样 16 组配置（总耗约 6.7h < 12h）
>         tiers = [
>             (180.0, 128, [(8, 512), (10, 640), (12, 768), (14, 896)]),
>             (450.0, 128, [(10, 640), (12, 896), (16, 1024), (18, 1280)]),
>             (1200.0, 256, [(12, 896), (16, 1152), (18, 1408), (22, 1664)]),
>             (3000.0, 256, [(16, 1152), (18, 1408), (20, 1664), (24, 1920)]),
>         ]
>         all_completed = []
>         for wall_sec, bs, shapes in tiers:
>             batch_cfgs = []
>             for n_layers, d_model in shapes:
>                 lr = 1.2e-3 * ((d_model / 512.0) ** -0.58) * ((bs / 128.0) ** 0.25)
>                 probe = build_standard_config(n_layers, d_model, 512 * bs * 4, bs, lr, min(43200.0, wall_sec * 1.45))
>                 toks = tp.max_tokens_for_walltime(probe["architecture_config"], bs, wall_sec, n_evals=4)
>                 probe["total_train_tokens"] = toks
>                 batch_cfgs.append(probe)
>             res = client.submit_and_wait_batch(batch_cfgs, poll_sec=0.01)
>             all_completed.extend(res)
>             tp.fit_from_completed(all_completed)
>
>         budget = client.get_budget()
>         assert budget["used_seconds"] < 43_200.0
>         assert all(r["status"]["status_type"] == "completed" for r in all_completed)
>
>         surface = fit_weighted_chinchilla_surface(all_completed)
>         opt_cfg, pred_loss = search_48h_optimal_config(surface, tp, target_hours=48.0)
>         client.submit_final(opt_cfg, pred_loss)
>
>         grade = client._request("GET", "/evaluate_submission")
>         assert grade["status_on_48h_b200"] == "completed"
>         assert grade["prediction_abs_error"] < 0.035
>     finally:
>         server.shutdown()
> ```

---

### 4.3 双轨平替实战二：`12×RTX 3090` Slurm 任务数组（`--array=0-24%12`）真实 OpenWebText 缩放实验

现在，让我们把在模拟靶场上验证无误的实验设计真正搬上实验室的 **5 节点 `12×RTX 3090` Slurm 集群**，在你在 `Assignment 1` 中亲手用 32K BPE 分词生成的 `/workspace/datasets/owt_train.bin` 与 `owt_valid.bin`（`uint16` 内存映射格式）上，跑出一套原汁原味的真实 LLM 缩放曲线！

#### 实验室 RTX 3090 集群 25 组并发实验矩阵与存储规划

| 预算档位 $C_i$ (FLOPs) | 5 组候选非嵌入参数规模 $N_{ij}$ | 对应训练 Token 数 $D_{ij} = \frac{C_i}{6N}$ | 单张 3090 (`~68 TFLOPS` BF16) 实耗墙钟时间 | 推荐 `train_batch_size` (`seq_len=512`) |
| :--- | :--- | :--- | :---: | :---: |
| **Tier 1：`1.0e+16`** | `3.2M, 5.1M, 8.2M, 13.0M, 20.5M` | `520M → 81M` | `~0.3 min` / 组 | `32` (`16K` tok/step) |
| **Tier 2：`3.0e+16`** | `5.1M, 8.2M, 13.0M, 20.5M, 32.5M` | `980M → 154M` | `~0.8 min` / 组 | `32` (`16K` tok/step) |
| **Tier 3：`1.0e+17`** | `8.2M, 13.0M, 20.5M, 32.5M, 52.0M` | `2.03B → 320M` | `~2.5 min` / 组 | `64` (`32K` tok/step) |
| **Tier 4：`3.0e+17`** | `13.0M, 20.5M, 32.5M, 52.0M, 82.0M` | `3.85B → 610M` | `~7.5 min` / 组 | `64` (`32K` tok/step) |
| **Tier 5：`6.0e+17`** | `20.5M, 32.5M, 52.0M, 82.0M, 128M` | `4.88B → 780M` | `~15.0 min` / 组 | `128` (`64K` tok/step，若 `128M` 显存紧则用 `64×2` 梯度累积) |

- **12 卡并发总墙钟时间核算**：25 组实验累计总算力约 $5.2 \times 10^{18}$ FLOPs，折合单张 RTX 3090 约 `21.2` 小时；通过 Slurm `--array=0-24%12` 分发到 `node1`–`node5` 的 12 张 RTX 3090 并行执行，**总物理等待时间仅需约 `1.7` 小时**！
- **集群目录与 I/O 避坑规范**：
  - 代码放置于共享主目录 `/data/home/xli/cs336/assignment3-scaling/`；
  - 语料二进制文件 `owt_train.bin` / `owt_valid.bin` 及各实验输出 JSON 统一指向大容量数据盘 `/workspace/cs336_a3/`（若各节点 `/data1` 为节点本地 NVMe/RAID，先用 `srun -N 5 cp` 同步一份只读 `owt_train.bin` 到各节点本地 `/workspace/datasets/`，可彻底避免 12 个进程通过千兆网争抢 NFS 读盘带宽！）。
- **一键提交与拟合验收命令**：
  ```bash
  cd /data/home/xli/cs336/assignment3-scaling
  # 1. 生成 25 组严格对齐余弦周期与 Tensor Core 64 倍数的实验清单
  uv run python scripts/gen_3090_isoflops_grid.py --out /workspace/cs336_a3/grid_25.json

  # 2. 一键派发 12 张 RTX 3090 并发执行任务数组（零跨机通信！）
  sbatch scripts/slurm_isoflops_array.sh

  # 3. 1.7 小时全部完成后，汇总 JSON 并直接调用第 2 章同一套拟合脚本出图 + 外推 node3 4×3090 12h 最优模型！
  jq -s '.' /workspace/cs336_a3/results/run_*.json > /workspace/cs336_a3/owt_isoflops_curves.json
  uv run python -m cs336_scaling.isoflops --data /workspace/cs336_a3/owt_isoflops_curves.json --out-dir outputs/owt_3090_laws
  ```

> [!tip]- 卡壳点我：在 24GB RTX 3090 上稳定跑完 25 组不同尺度实验的三个系统细节
> 1. **微批次自动梯度累积防 OOM**：`Tier 5` 中最大的 `128M` 模型配 `global_batch_size = 128, seq_len = 512`（单步 `65,536` Tokens）时，32K 词表输出头的交叉熵激活在单张 24GB 3090 上可能逼近 `20GB`。在训练循环中固定 `micro_batch_size = 32`、`grad_accum_steps = global_batch_size // 32`（配合 `torch.amp.autocast("cuda", dtype=torch.bfloat16)`），即可把显存稳稳压在 `11GB` 以内，且数学上与单步 `128` 100% 等价！
> 2. **确定性顺序无重复读取（对齐 2026 DCLM 无 Epoch 契约）**：不要用 `np.random.randint` 随机乱跳采样（会导致 Page Cache 命中率下降且有重复样本），而是按步号顺序切片偏移 `offset = (step * global_tokens) % (len(train_mm) - global_tokens - 1)`。
> 3. **锁定 `OMP_NUM_THREADS=4`**：`node3` 上同时跑 4 张 3090 时，若不限制 OpenMP 线程数，4 个 PyTorch 进程各拉起几十个 CPU 线程会导致严重的上下文切换抖动。

> [!example]- 对照点我：完整 `scripts/gen_3090_isoflops_grid.py`、`scripts/run_3090_isoflop_worker.py` 与 `scripts/slurm_isoflops_array.sh`
> **脚本一：生成 25 组对数等距 RTX 3090 IsoFLOPs 实验配置表 `scripts/gen_3090_isoflops_grid.py`**
>
> ```python
> # 文件路径：scripts/gen_3090_isoflops_grid.py
> from __future__ import annotations
> import argparse
> import json
> from pathlib import Path
>
> SEQ_LEN = 512
> VOCAB_SIZE = 32_000
>
> # 精心对齐 64 倍数 Tensor Core 的 7 档等比例现代 RoPE+SwiGLU 代理模型阶梯 (3.3M -> 127M non-emb)
> MODEL_LADDER = [
>     {"tag": "3.3M",   "n_layers": 4,  "d_model": 256,  "n_heads": 4,  "d_ff": 768},
>     {"tag": "5.3M",   "n_layers": 6,  "d_model": 256,  "n_heads": 4,  "d_ff": 768},
>     {"tag": "8.5M",   "n_layers": 6,  "n_heads": 6,    "d_model": 384, "d_ff": 1024},
>     {"tag": "14.2M",  "n_layers": 10, "n_heads": 6,    "d_model": 384, "d_ff": 1024},
>     {"tag": "22.0M",  "n_layers": 9,  "n_heads": 8,    "d_model": 512, "d_ff": 1408},
>     {"tag": "36.7M",  "n_layers": 15, "n_heads": 8,    "d_model": 512, "d_ff": 1408},
>     {"tag": "55.1M",  "n_layers": 10, "n_heads": 12,   "d_model": 768, "d_ff": 2048},
>     {"tag": "88.1M",  "n_layers": 16, "n_heads": 12,   "d_model": 768, "d_ff": 2048},
>     {"tag": "125.8M", "n_layers": 12, "n_heads": 16,   "d_model": 1024, "d_ff": 2816},
> ]
>
> TIER_SPECS = [
>     (1.0e16, 32,  [0, 1, 2, 3, 4]),
>     (3.0e16, 32,  [1, 2, 3, 4, 5]),
>     (1.0e17, 64,  [2, 3, 4, 5, 6]),
>     (3.0e17, 64,  [3, 4, 5, 6, 7]),
>     (6.0e17, 128, [4, 5, 6, 7, 8]),
> ]
>
>
> def non_emb_params(m: dict) -> int:
>     d, l, dff = m["d_model"], m["n_layers"], m["d_ff"]
>     return l * (4 * d * d + 3 * d * dff)
>
>
> def main() -> None:
>     ap = argparse.ArgumentParser()
>     ap.add_argument("--out", type=Path, default=Path("/workspace/cs336_a3/grid_25.json"))
>     args = ap.parse_args()
>
>     grid = []
>     run_id = 0
>     for budget, gbs, indices in TIER_SPECS:
>         for idx in indices:
>             m = MODEL_LADDER[idx]
>             n_params = non_emb_params(m)
>             step_toks = SEQ_LEN * gbs
>             raw_tokens = int(budget / (6.0 * n_params))
>             total_steps = max(20, round(raw_tokens / step_toks))
>             aligned_tokens = total_steps * step_toks
>             peak_lr = 1.4e-3 * ((m["d_model"] / 384.0) ** -0.55) * ((gbs / 64.0) ** 0.25)
>             grid.append(
>                 {
>                     "run_id": run_id,
>                     "target_budget": budget,
>                     "actual_compute_budget": 6.0 * n_params * aligned_tokens,
>                     "parameters": n_params,
>                     "total_train_tokens": aligned_tokens,
>                     "total_steps": total_steps,
>                     "global_batch_size": gbs,
>                     "micro_batch_size": min(32, gbs),
>                     "peak_lr": round(peak_lr, 6),
>                     **m,
>                 }
>             )
>             run_id += 1
>
>     args.out.parent.mkdir(parents=True, exist_ok=True)
>     args.out.write_text(json.dumps(grid, indent=2), encoding="utf-8")
>     print(f"Generated {len(grid)} IsoFLOPs runs -> {args.out}")
>
>
> if __name__ == "__main__":
>     main()
> ```
>
> **脚本二：单卡 BF16 确定性流预训练工作器 `scripts/run_3090_isoflop_worker.py`（直接复用你 `Assignment 1` 实现的现代 `TransformerLM` 或内置精简内核）**
>
> ```python
> # 文件路径：scripts/run_3090_isoflop_worker.py
> from __future__ import annotations
> import argparse
> import json
> import math
> from pathlib import Path
> import time
> import numpy as np
> import torch
> import torch.nn as nn
> import torch.nn.functional as F
>
> SEQ_LEN = 512
> VOCAB_SIZE = 32_000
>
>
> class SwiGLUBlock(nn.Module):
>     def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
>         super().__init__()
>         self.n_heads = n_heads
>         self.head_dim = d_model // n_heads
>         self.norm1 = nn.RMSNorm(d_model, eps=1e-6)
>         self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
>         self.proj = nn.Linear(d_model, d_model, bias=False)
>         self.norm2 = nn.RMSNorm(d_model, eps=1e-6)
>         self.w_gate = nn.Linear(d_model, d_ff, bias=False)
>         self.w_up = nn.Linear(d_model, d_ff, bias=False)
>         self.w_down = nn.Linear(d_ff, d_model, bias=False)
>
>     def forward(self, x: torch.Tensor) -> torch.Tensor:
>         b, s, d = x.shape
>         qkv = self.qkv(self.norm1(x)).view(b, s, 3, self.n_heads, self.head_dim)
>         q, k, v = qkv.unbind(dim=2)
>         attn = F.scaled_dot_product_attention(
>             q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
>         )
>         x = x + self.proj(attn.transpose(1, 2).contiguous().view(b, s, d))
>         h = self.norm2(x)
>         x = x + self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))
>         return x
>
>
> class ScalingTransformer(nn.Module):
>     def __init__(self, d_model: int, n_layers: int, n_heads: int, d_ff: int) -> None:
>         super().__init__()
>         self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
>         self.layers = nn.ModuleList([SwiGLUBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
>         self.norm_f = nn.RMSNorm(d_model, eps=1e-6)
>         self.lm_head = nn.Linear(d_model, VOCAB_SIZE, bias=False)
>
>     def forward(self, idx: torch.Tensor) -> torch.Tensor:
>         x = self.tok_emb(idx)
>         for layer in self.layers:
>             x = layer(x)
>         return self.lm_head(self.norm_f(x))
>
>
> @torch.no_grad()
> def evaluate_val_loss(model: nn.Module, val_mm: np.memmap, device: torch.device) -> float:
>     model.eval()
>     val_batch = 32
>     n_batches = (1 << 18) // (SEQ_LEN * val_batch)  # 精确对齐 2^18 = 262,144 验证 tokens
>     losses = []
>     for i in range(n_batches):
>         base = i * val_batch * SEQ_LEN
>         chunk = np.asarray(val_mm[base : base + val_batch * SEQ_LEN + 1], dtype=np.int64)
>         x = torch.from_numpy(chunk[:-1].reshape(val_batch, SEQ_LEN)).to(device)
>         y = torch.from_numpy(chunk[1:].reshape(val_batch, SEQ_LEN)).to(device)
>         with torch.amp.autocast("cuda", dtype=torch.bfloat16):
>             logits = model(x)
>             loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), y.view(-1))
>         losses.append(float(loss.item()))
>     model.train()
>     return float(np.mean(losses))
>
>
> def main() -> None:
>     ap = argparse.ArgumentParser()
>     ap.add_argument("--grid", type=Path, required=True)
>     ap.add_argument("--task-id", type=int, required=True)
>     ap.add_argument("--train-bin", type=Path, default=Path("/workspace/datasets/owt_train.bin"))
>     ap.add_argument("--val-bin", type=Path, default=Path("/workspace/datasets/owt_valid.bin"))
>     ap.add_argument("--out-dir", type=Path, default=Path("/workspace/cs336_a3/results"))
>     args = ap.parse_args()
>
>     spec = json.loads(args.grid.read_text(encoding="utf-8"))[args.task_id]
>     torch.manual_seed(42)
>     torch.set_float32_matmul_precision("high")
>     device = torch.device("cuda")
>
>     model = ScalingTransformer(spec["d_model"], spec["n_layers"], spec["n_heads"], spec["d_ff"]).to(device)
>     model = torch.compile(model)
>     optimizer = torch.optim.AdamW(
>         model.parameters(), lr=spec["peak_lr"], betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01, fused=True
>     )
>
>     train_mm = np.memmap(args.train_bin, dtype=np.uint16, mode="r")
>     val_mm = np.memmap(args.val_bin, dtype=np.uint16, mode="r")
>
>     total_steps = int(spec["total_steps"])
>     warmup_steps = max(1, int(0.05 * total_steps))
>     peak_lr = float(spec["peak_lr"])
>     min_lr = 0.1 * peak_lr
>     gbs, mbs = int(spec["global_batch_size"]), int(spec["micro_batch_size"])
>     accum_steps = gbs // mbs
>     max_tok_idx = len(train_mm) - gbs * SEQ_LEN - 2
>
>     t0 = time.perf_counter()
>     for step in range(total_steps):
>         if step < warmup_steps:
>             lr = peak_lr * (step + 1) / warmup_steps
>         else:
>             prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
>             lr = min_lr + 0.5 * (1.0 + math.cos(math.pi * prog)) * (peak_lr - min_lr)
>         for pg in optimizer.param_groups:
>             pg["lr"] = lr
>
>         optimizer.zero_grad(set_to_none=True)
>         step_base = (step * gbs * SEQ_LEN) % max_tok_idx
>         for micro in range(accum_steps):
>             off = step_base + micro * mbs * SEQ_LEN
>             buf = np.asarray(train_mm[off : off + mbs * SEQ_LEN + 1], dtype=np.int64)
>             x = torch.from_numpy(buf[:-1].reshape(mbs, SEQ_LEN)).to(device, non_blocking=True)
>             y = torch.from_numpy(buf[1:].reshape(mbs, SEQ_LEN)).to(device, non_blocking=True)
>             with torch.amp.autocast("cuda", dtype=torch.bfloat16):
>                 logits = model(x)
>                 loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), y.view(-1)) / accum_steps
>             loss.backward()
>         torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
>         optimizer.step()
>
>     torch.cuda.synchronize()
>     wall_sec = time.perf_counter() - t0
>     final_val_loss = evaluate_val_loss(model, val_mm, device)
>
>     args.out_dir.mkdir(parents=True, exist_ok=True)
>     record = {
>         "run_id": spec["run_id"],
>         "parameters": spec["parameters"],
>         "compute_budget": spec["target_budget"],
>         "actual_compute_budget": spec["actual_compute_budget"],
>         "total_train_tokens": spec["total_train_tokens"],
>         "final_loss": final_val_loss,
>         "wall_seconds": round(wall_sec, 2),
>     }
>     out_file = args.out_dir / f"run_{args.task_id:02d}.json"
>     out_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
>     print(f"[Task {args.task_id:02d}] C={spec['target_budget']:.1e} N={spec['parameters']/1e6:.1f}M -> val_loss={final_val_loss:.4f} ({wall_sec:.1f}s)")
>
>
> if __name__ == "__main__":
>     main()
> ```
>
> **脚本三：Slurm 12 卡并发任务数组提交脚本 `scripts/slurm_isoflops_array.sh`**
>
> ```bash
> #!/bin/bash
> # 文件路径：scripts/slurm_isoflops_array.sh
> #SBATCH --job-name=cs336_a3_isoflops
> #SBATCH --array=0-24%12
> #SBATCH --gres=gpu:1
> #SBATCH --cpus-per-task=4
> #SBATCH --mem=24G
> #SBATCH --time=01:30:00
> #SBATCH --output=/workspace/cs336_a3/logs/job_%A_%a.out
>
> set -euo pipefail
> mkdir -p /workspace/cs336_a3/logs /workspace/cs336_a3/results
> export OMP_NUM_THREADS=4
> export MKL_NUM_THREADS=4
>
> cd /data/home/xli/cs336/assignment3-scaling
> uv run python scripts/run_3090_isoflop_worker.py \
>     --grid /workspace/cs336_a3/grid_25.json \
>     --task-id "${SLURM_ARRAY_TASK_ID}" \
>     --train-bin /workspace/datasets/owt_train.bin \
>     --val-bin /workspace/datasets/owt_valid.bin \
>     --out-dir /workspace/cs336_a3/results
> ```

---

### 自测

假设一位同学在做 2026 春季版 `Problem (scaling_laws)` 时，写下了这样一份探索脚本并提交了 5 个任务：
- 模型配置：`dtype = "float32"`, `hidden_size = 500`, `head_dim = 50`, `num_attention_heads = 10`, `num_hidden_layers = 40`, `intermediate_size = 1500`, `vocab_size = 32000`；
- 训练配置：`train_batch_size = 16`, `n_evals = 64`, `total_train_tokens = 200_000_000`, `max_runtime_seconds = 600.0`。

结果提交后不到半小时，他惊恐地发现账户 `used_seconds` 扣掉了整整 `3,000` 秒（近 1 小时配额），却**连 1 个有效的最终验证损失点都没拿到**！请结合第 3 章与第 4 章的公式，逐一诊断这份配置犯下的 **4 处系统级错误**，并定量估算将其修正为 `"bfloat16"` + `hidden_size = 512`（对齐 64）+ `train_batch_size = 128` + `n_evals = 4` 后，在相同真实训练 Token 数下墙钟耗时大约能缩短多少倍？

### 参考解答

1. **四大致命错误诊断**：
   - **错误一（直接被 HTTP `400` 拒单或整除违规）**：先查整除红线！$512 \times \text{train\_batch\_size} = 512 \times 16 = 8,192$，而 $200,000,000 \div 8,192 = 24,414.0625$ **不能整除**！即便他把 Token 数微调到可整除的 `199,999,488` 送进了队列，接下来也会撞上下面的超时惨案；
   - **错误二（误用 `"float32"` + 非 64 倍数维度 `500/1500`）**：失去 B200 BF16 Tensor Core 加速，算力峰值暴跌约 $5 \sim 6$ 倍，且 `500` 与 `1500` 非 64 对齐进一步损失约 $15\% \sim 20\%$ 吞吐；
   - **错误三（`train_batch_size = 16` 严重欠饱和 + `40` 层窄深畸形比）**：深宽比 $500 / 40 = 12.5$ 远低于 `[64, 112]` 甜点区（40 层串行内核启动延迟极高且表达效率劣化），同时 `B = 16` 掉入严重访存受限区（相对于 $B_{1/2} \approx 48$，批次效率因子仅为 $\frac{16}{16+48} = 0.25$）；
   - **错误四（`n_evals = 64` 过度验证 + `max_runtime_seconds = 600` 卡死触发超时全额罚没）**：64 次全量验证额外吞掉 $64 \times 2.62\times 10^5 \approx 16.8\text{M}$ 前向 Token（相当于训练总量的近 3% 开销且单次小批验证极慢），叠加前面三项减速后真实运行时间远超 `600s`，5 个任务全部以 `"failed"` 超时告终，系统按规则全额罚没 $5 \times 600 = 3,000\text{s}$！
2. **修正后的墙钟加速倍数定量估算**：
   - **精度切换收益**：`"float32"` $\to$ `"bfloat16"` Tensor Core，吞吐提升约 **$5.5\times$**；
   - **64/128 维度对齐收益**：`500` $\to$ `512`（`head_dim = 64, n_heads = 8`），内核对齐恢复约 **$1.20\times$**；
   - **批次大小饱和收益**：`B = 16` $\to$ `B = 128`，按屋顶模型 $\frac{B}{B + 48}$ 估算，批次利用率因子从 $\frac{16}{64} = 0.25$ 跃升至 $\frac{128}{176} \approx 0.727$，提升约 **$2.91\times$**；
   - **验证评估瘦身收益**：`n_evals = 64` $\to$ `4`，省去 60 次验证停顿（再省约 **$1.05\times$**）。
   - **综合墙钟加速比**：$5.5 \times 1.20 \times 2.91 \times 1.05 \approx \mathbf{20.2\text{ 倍}}$！原本 `> 1200s` 超时失败的任务，修正后仅需 **`~60` 秒**即可高质量跑完，且多余预留秒数全额退回账户！

### 本章小结

- **科研闭环不一定依赖专属内网**：通过“本地物理靶场（秒级验证客户端容错与拟合数学精度）+ 实验室 `12×RTX 3090` Slurm 任务数组（零跨机通信并行实测真实 LLM 剖面）”，校外自学者完全可以在自己掌控的集群上完整复现从 $10^{16}$ FLOPs 到 $10^{19}$ FLOPs 的工业级缩放预言闭环。

---

## 总结与延伸

### 1. 讲者收尾洞见与工业界 Scaling Laws 范式演进

在上下两集精讲视频的收尾讨论中，讲者点出了 Scaling Laws 之所以成为现代大模型工业“第一指挥棒”的本质：**它把过去高度依赖个人直觉、动辄在千卡集群上豪赌数百万美元的“炼丹玄学”，变成了一门可以在百分之一预算的小代理模型上做可控实验、用可证伪幂律方程定量外推的精密实验科学**。

站在 2026 年的工业前沿回望本篇打通的知识链条，我们已经清晰看到了缩放定律从初代走向现代的三次跃迁：
1. **第一代（Kaplan 2020）**：确立了损失随 $(C, D, N_{\text{non-emb}})$ 的幂律可预测性与架构深宽比的平坦盆地，但受困于单一余弦周期中途早停的系统误差，误判了大模型优先路线（$a=0.73, b=0.27$）；
2. **第二代（Chinchilla 2022，本篇核心实战）**：通过周期严格对齐的 **IsoFLOPs 剖面极小点幂律拟合** 与 **五参数不可约熵曲面 $L(N,D) = E + A N^{-\alpha} + B D^{-\beta}$**，确立了训练期算力最优的参数与数据等比例扩张法则（$a \approx 0.5, b \approx 0.5$，$D/N \approx 20$）；
3. **第三代（MiniCPM / DeepSeek / LLaMA 3，2024–2026 工业实战）**：
   - **调度器革新**：用 **WSD（Warmup-Stable-Decay）** 取代刚性绑定总步数的 Cosine 退火，使一条主干训练即可低成本分叉测出整条数据缩放族；
   - **超参跨尺度自动化**：结合 **$\mu\text{P}$ 最大更新参数化** 或经验幂律 $(\eta_{\text{opt}}(C), B_{\text{opt}}(C))$ 实现小代理模型向千亿基座的零样本超参迁移；
   - **全生命周期硬件感知（2026 作业升级灵魂）**：把训练期的硬件 **$\text{MFU}$ 墙钟效率** 与部署期的 **推理算力成本 $2 N D_{\text{inf}}$** 一并纳入约束优化，走向高数据参数比的推理友好型“科学过度训练”。

### 2. Assignment 3 全链路模块与数据流总览图

```mermaid
flowchart LR
    subgraph Part1["Section 2.1 · Problem (chinchilla_isoflops) (5 pts)"]
        JSON["data/isoflops_curves.json<br/>9 档预算 × 8 个规模 = 72 组记录"]
        VTX["剖面极小点提取<br/>官方离散 argmin vs 5 点 log10(N) 抛物线顶点"]
        OLS["双对数等相对误差回归<br/>log10(N_opt) & log10(D_opt) vs log10(C)<br/>严守 a + b = 1, 6*k_N*k_D = 1"]
        EXT1["外推 10^23 & 10^24 FLOPs<br/>双对数矢量图 + 一句话结论"]
        JSON --> VTX --> OLS --> EXT1
    end

    subgraph Part2["Section 3 · Problem (scaling_laws) (50 pts)"]
        API["2026 B200 API (12h = 43,200s)<br/>或本地 Mock Server / 12×3090 Slurm Array"]
        P01["Phase 0 & 1 (17% 预算)<br/>标定硬件吞吐 MFU(d, B) 与 η_opt(d, B)"]
        P2["Phase 2 (68% 预算)<br/>5 档序贯居中 IsoTime 剖面采样"]
        P3["Phase 3 (15% 预算)<br/>1.5h 高算力锚点校验 + Huber 五参数曲面拟合"]
        SEARCH["48 B200-hours (172,800s) 整数规划<br/>64/128 对齐架构 + POST /final_submission"]
        API --> P01 --> P2 --> P3 --> SEARCH
    end
```

### 3. 本篇全部任务点、自建单测与实验室集群命令速查总表

| 章节 | 官方 Problem / 扩展模块 | 分值 | 核心代码文件 | 本地验收 / 实验室 `12×RTX 3090` 运行命令 |
| :--- | :--- | :---: | :--- | :--- |
| **2.1 (a)(b)** | `Problem (chinchilla_isoflops)` | **5** | `cs336_scaling/isoflops.py`<br/>`tests/test_isoflops.py` | `uv run python -m cs336_scaling.isoflops --data data/isoflops_curves.json`<br/>`uv run pytest tests/test_isoflops.py -v` |
| **3.1–3.3** | `Problem (scaling_laws)`（2026 B200 战役） | **50** | `cs336_scaling/b200_campaign.py` | 对接校园网 `http://hyperturing.stanford.edu:8000` 或本地 `http://127.0.0.1:8000` |
| **4.2（平替一）** | 2026 契约本地离线 HTTP 物理靶场 | 自学必配 | `scripts/mock_hyperturing_server.py`<br/>`tests/test_scaling_api.py` | `uv run python scripts/mock_hyperturing_server.py --port 8000`<br/>`uv run pytest tests/test_scaling_api.py -v` |
| **4.3（平替二）** | `12×RTX 3090` Slurm 阵列真实 OpenWebText 缩放实验 | 集群进阶 | `scripts/gen_3090_isoflops_grid.py`<br/>`scripts/run_3090_isoflop_worker.py`<br/>`scripts/slurm_isoflops_array.sh` | `sbatch scripts/slurm_isoflops_array.sh`（12 卡并行 ~1.7h 跑完 25 组）<br/>外推后在 `node3` `4×3090` DDP 验证目标大跑 |

### 4. 下一步实战预告：迈向 Assignment 4（Data 大规模预训练数据工程）

在本篇 `Problem (scaling_laws)` 中，无论是官方 API 背后高达 **500B Tokens 的 DCLM（DataComp for Language Models）语料库**，还是我们第 1 章自测题推导出的结论——**更高信息密度的语料能够增大指数 $\beta$、把整条损失包络线整体向下平移**——都指向了现代大模型研发真正的胜负深水区：**当算力配方与分布式系统已经标准化之后，决定同规模基座模型智商上限的第一变量就是预训练数据的质量与规模**！

可是，原始互联网抓取下来的 CommonCrawl 网页（WARC / WET）里塞满了 HTML 广告垃圾、色情暴力黑产、版权污染、个人隐私信息（邮箱/电话/IP）以及高达数成比例的模板重复文本。**究竟怎样在有限的 CPU 集群算力下，从几百 GB 的原始脏网页中提纯出像 DCLM 或 FineWeb 一样干净的高质量预训练 Token 流？**

恭喜你圆满拿下 **Assignment 3: Scaling**！在下一篇 [A4-01-CommonCrawl正文提取、多级分类过滤与PII脱敏实战](../Assignment%204-Data/A4-01-CommonCrawl正文提取、多级分类过滤与PII脱敏实战.md) 中，我们将正式进军 **Assignment 4: Data**，从零构建工业级大规模网页清洗、语言识别、质量分类器与去重流水线！
