# A2-03：多卡分布式训练 DDP、优化器状态分片（ZeRO-1）与 FSDP 全分片实战（含 2D 并行通信边界推导）

- **笔记标识**：`A2-03`（Assignment 2: Systems · 第三篇收官篇）
- **对应官方题面**：Stanford CS336（Spring 2026）`cs336_assignment2_systems.pdf`（Version 26.1.3）`Section 5 (Distributed Data Parallel Training)`、`Section 6 (Optimizer State Sharding)`、`Section 7 (Fully-Sharded Data Parallel)`、`Section 8 (Analyzing Parallelism Strategies)` & `Section 9 (Leaderboard)`（第 29–48 页）
- **关联单元测试**：`tests/test_ddp.py`（兼容 2025 版 `tests/test_ddp_individual_parameters.py`）、`tests/test_sharded_optimizer.py`、`tests/test_fsdp.py`（统一通过 `tests/adapters.py` 接线）
- **精讲视频来源**：
  - 分集一：[分布式并行体系总览、集合通信原语与 ZeRO/FSDP 演进](https://www.bilibili.com/video/BV1VNNwzxEqF?p=1)（BV 号：`BV1VNNwzxEqF` P1，时长 25 分 38 秒）
  - 分集二：[PyTorch 多进程通信组网与单机多卡 All-Reduce 带宽基准测试](https://www.bilibili.com/video/BV1Y6NuzyEjv?p=1)（BV 号：`BV1Y6NuzyEjv` P1，时长 28 分 42 秒）
  - 分集三：[朴素分布式数据并行 Naive DDP 手写实现与单卡等价性校验](https://www.bilibili.com/video/BV1w4cXzzEAZ?p=1)（BV 号：`BV1w4cXzzEAZ` P1，时长 36 分 10 秒）
  - 分集四：[扁平化梯度合并、反向传播异步重叠 Hook 与分桶 Bucketed DDP](https://www.bilibili.com/video/BV1NzwAz3EST?p=1)（BV 号：`BV1NzwAz3EST` P1，时长 34 分 42 秒）
  - 分集五：[优化器状态分片 ShardedOptimizer 与参数账本广播同步](https://www.bilibili.com/video/BV1etw8zYE2e?p=1)（BV 号：`BV1etw8zYE2e` P1，时长 15 分 37 秒）
- **字幕与证据来源**：B 站原片时间轴对齐字幕、1080P 关键帧板书与代码逐帧核验、2026 春季官方 PDF 权威契约及本地多进程实测验证
- **生成日期**：2026-12-26
- **配图资源目录**：`assets/A2-03-分布式DDP_ZeRO_FSDP`
- **前后篇导航**：返回总目录 [00-CS336五大作业实战总目录与实验室集群运行指南](../00-CS336五大作业实战总目录与实验室集群运行指南.md) | 配套理论讲义 [Lec07-分布式训练与并行策略](../../课程/Lec07-分布式训练与并行策略.md) | 上一篇 [A2-02-手写FlashAttention-2_Triton融合算子实战](A2-02-手写FlashAttention-2_Triton融合算子实战.md) | 下一篇（进入 Assignment 3）[A3-01-Chinchilla_IsoFLOPs幂律拟合与实验室集群外推实战](../Assignment%203-Scaling/A3-01-Chinchilla_IsoFLOPs幂律拟合与实验室集群外推实战.md)

![原视频封面](assets/A2-03-分布式DDP_ZeRO_FSDP/cover.jpg)

---

## 导读：跨越单卡物理极限——从片上 SRAM 分块走向多卡集群协同

在 Assignment 2 的前两篇实战中，我们的视野一直锁定在**单颗 GPU 内部**：第一篇（`A2-01`）通过 Nsight Systems 与 PyTorch Memory Visualizer 摸清了算子耗时与激活显存峰值，并用激活重计算（Activation Checkpointing）以算力换显存；第二篇（`A2-02`）深入流多处理器（SM）底层，用 Triton 手写了在线 Softmax 分块融合的 FlashAttention-2 前向与反向内核，消除了 $O(S^2)$ 注意力矩阵对片外高带宽显存（HBM）的读写风暴。

然而，哪怕单卡内核已经被压榨到硬件理论屋顶（Roofline），当我们试图扩大批次大小（Batch Size）或将模型从 `small`（1.2 亿参数）推向官方题面中的 **`xl`（34.07 亿参数）** 乃至 **Section 9 冲榜赛题的 `8B`（`ctx_len=32,768`）** 时，单张显卡会瞬间撞上两堵无法绕过的物理高墙：

1. **静态显存容量墙**：以官方 Table 1 中的 `xl` 模型（$d_{\text{model}}=2560, d_{\text{ff}}=10240, L=32$，总参数量 $\Psi \approx 3.407 \times 10^9$）为例，仅在纯 FP32 下存放一份权重（`12.69 GiB`）、一份梯度（`12.69 GiB`）以及 Assignment 1 手写 `AdamW` 的一阶与二阶动量状态（`25.38 GiB`），静态显存总开销就高达 **`50.77 GiB`（约 `54.5 GB`）**——尚未计入任何一行输入数据的中间激活值，就已经是实验室主力卡 **RTX 3090（24 GB）** 物理显存上限的两倍以上！
2. **单卡算力吞吐墙**：即便模型能勉强塞进显存，单卡可承载的微批次（Micro-batch）极小，面对百亿至万亿 Token 的预训练语料，单卡串行迭代需要数月乃至数年。

破局的唯一路径，是把多张 GPU 乃至多台服务器编织成一台协同运转的“数据中心级计算机”。本篇完整覆盖 **2026 春季版官方 PDF Section 5 至 Section 9（第 29–48 页）的全部 13 项编码实战、性能剖析与数学推导任务**（含 2026 版全新加入的 **Section 7 手写 FSDP 滑动窗口全分片容器** 与 **Section 8 1D/2D 并行通信瓶颈闭式边界推导**）：

| 章节归属 | 官方题目名称（Problem ID） | 分值 | `tests/adapters.py` 接线钩子 | 官方验收命令 / 交付形式 |
| :--- | :--- | :---: | :--- | :--- |
| Section 5.1 | `Problem (distributed_communication_single_node)` | 5 pts | 独立基准测试脚本 | 单机 2/4/6 卡 `1MB–1GB` All-Reduce 图表与分析 |
| Section 5.2 | `Problem (naive_ddp)` | 5 pts | `get_ddp` / `ddp_on_after_backward` | `uv run pytest tests/test_ddp.py` |
| Section 5.2 | `Problem (naive_ddp_benchmarking)` | 3 pts | 独立基准测试脚本 | 单步总耗时与梯度通信耗时占比实测分析 |
| Section 5.3.1 | `Problem (minimal_ddp_flat_benchmarking)` | 2 pts | `_flatten_dense_tensors` 合并版 | 单次合并 All-Reduce 与逐参数通信耗时对比 |
| Section 5.3.2 | `Problem (ddp_overlap_individual_parameters)` | 5 pts | `get_ddp`（兼容 `get_ddp_individual_parameters`） | `uv run pytest tests/test_ddp.py`（建议连跑 5 次） |
| Section 5.3.2 | `Problem (ddp_overlap_individual_parameters_benchmarking)` | 1 pt | Nsight Systems 轨迹对比脚本 | 迭代耗时对比 + `nsys` 通信重叠前后双截图 |
| Section 6 | `Problem (optimizer_state_sharding)` | 15 pts | `get_sharded_optimizer` | `uv run pytest tests/test_sharded_optimizer.py` |
| Section 6 | `Problem (optimizer_state_sharding_accounting)` | 5 pts | 显存/速度剖析脚本 + 书面对比 | 三时刻峰值显存拆解、迭代耗时及与原版 ZeRO-1 差异 |
| **Section 7（26 新增）** | `Problem (fsdp)` | **15 pts** | `get_fsdp` | `uv run pytest tests/test_fsdp.py`（连跑 5 次查竞态） |
| **Section 7（26 新增）** | `Problem (fsdp_accounting)` | **5 pts** | 峰值显存核算 + `nsys` 轨迹 | 预期显存节省量计算 + 前向 All-Gather 隐藏情况截图 |
| **Section 8（26 新增）** | `Problem (alternate_ring_all_reduce)` | 1 pt | 书面代数推导 | 朴素单环传递耗时公式（关于 $S, N, W$）与一句话证明 |
| **Section 8（26 新增）** | `Problem (data_parallel_calcs)` & `(fsdp_calcs)` & `(tp_calcs)` | 10 pts | 书面代数推导 | DP / FSDP / Column-Row TP 算力、通信耗时与扩展上限 |
| **Section 8（26 新增）** | `Problem (fsdp_tp_calcs)` | **6 pts** | 书面优化极值推导 | 2D 并行在双轴重叠 $\max$ 与共享带宽 $+$ 下的最大卡数 $N_{\max}$ |
| Section 9 | `Problem (leaderboard)` | 10 pts | 8B `ctx_len=32768` 极限竞速 | 融合 Linear+CE + Triton FA2 + FSDP 冲破 10 秒基线 |

> [!important] 三层防剧透递进学习法与实验室 5 节点 3090 集群实操提示
> 1. **三层防剧透隔离**：每道题目的**数学推导、接口契约与高频挂单测踩坑清单默认展开**，供你零剧透独立编码或手推公式；卡壳时点开一级折叠框 **`> [!tip]-`** 获取分步骨架；完成后点开二级折叠框 **`> [!example]-`** 对照完整工业级参考代码、逐行状态追踪与标准书面答案。
> 2. **2025 与 2026 版 `adapters.py` 钩子兼容说明**：2026 春季版 PDF（Version 26.1.3）将 DDP 统一收敛为 `adapters.get_ddp` 与可选的 `adapters.ddp_on_after_backward`，并新增了 `adapters.get_fsdp`；而部分同学本地克隆的开源测试集可能沿用 2025 版的 `get_ddp_individual_parameters` 与 `get_ddp_bucketed`。本篇参考实现同时给出两套钩子的无缝对接代码。
> 3. **实验室 Slurm 集群（`node1`–`node5`，共 12×RTX 3090 24GB，千兆以太网互联）黄金准则**：跨节点千兆以太网理论极限仅 `1 Gbps = 125 MB/s`，比单机 PCIe 慢百倍！因此所有 DDP / ZeRO-1 / FSDP 性能基准测试**务必通过 `srun -w node3 --gres=gpu:4` 锁定在单机拥有 4 张 RTX 3090 的 `node3` 节点内完成**。

---

## 一、从单卡算子极限走向多卡集群协同：集合通信基石与单节点带宽基准（Section 5.1）

### 1.1 多级互连带宽断层与五大集合通信原语

为什么分布式训练绝不能把多张显卡简单视作“共享同一块大内存的多核线程”？因为多卡系统内部存在着悬殊的**物理互连带宽金字塔**。

![多机多卡节点内NVSwitch高速互连与节点间网络扩展拓扑](assets/A2-03-分布式DDP_ZeRO_FSDP/multi_gpu_nvswitch_interconnect_arch.png)

来源时间：[00:02:26–00:03:20](https://www.bilibili.com/video/BV1VNNwzxEqF?p=1&t=146) — 读图要点：下半部分展示了典型 8 卡服务器节点内（Intra-node）绕开传统 PCIe 总线、通过 NVLink 与底部 NVSwitch 芯片构成全互连高速域的结构；上半部分展示了当单节点装不下时，各 GPU 经 PCIe Switch 与专用网卡（HCA/NIC）接入高速交换网完成跨节点（Inter-node）扩展。

把斯坦福教学集群（H100/B200 SXM + InfiniBand）与我们实验室的 **5 节点 RTX 3090 Slurm 集群** 放在同一张物理标尺下对比，可以立刻看清为什么并行策略必须严格适配底层链路：

| 通信层级 | 斯坦福 H100 SXM 集群典型规格 | 实验室 `node1`–`node5`（RTX 3090）规格 | 工程实战直接推论 |
| :--- | :--- | :--- | :--- |
| **片外显存（HBM / GDDR6X）** | `80 GB` HBM3，带宽 `3,350 GB/s` | `24 GB` GDDR6X，带宽 `936 GB/s` | 24GB 装不下纯 FP32 `xl`（50.8 GiB），需靠 `large` 或 4 卡 FSDP 破局 |
| **机内卡间互连（Intra-node）** | NVLink 4.0 + NVSwitch，单向 `450 GB/s` | **`node3` 4×3090 PCIe 3.0/4.0 x16**，单向实测 `12–24 GB/s` | 单机 PCIe 足以支撑 DDP 异步梯度重叠与 BF16 FSDP 权重预取 |
| **跨机网络互连（Inter-node）** | 400Gbps NDR InfiniBand，单向 `50 GB/s` | **千兆以太网（1GbE TCP/IP）**，单向理论仅 **`0.125 GB/s`（`125 MB/s`）** | 跨机同步 1GB 梯度需 **8–15 秒**！跨节点严禁跑高频通信的 TP/FSDP |

在多进程分布式编程中，每张 GPU 由一个独立的工作进程（Worker Process）接管。各进程不直接读写彼此的显存指针，而是调用由 **NCCL**（NVIDIA Collective Communications Library，面向 CUDA GPU）或 **Gloo**（面向 CPU 本地单测调试）实现的**集合通信原语（Collective Communication Primitives）**协同交换张量。

![分布式系统五大基础集合通信原语数据流对比](assets/A2-03-分布式DDP_ZeRO_FSDP/collective_comm_primitives_overview.png)

来源时间：[00:03:31–00:04:30](https://www.bilibili.com/video/BV1VNNwzxEqF?p=1&t=211) — 读图要点：对比了五种核心原语在 4 个进程节点上的前后状态变化——左侧 `All reduce` 让所有节点最终持有全局求和结果，`Broadcast` 将主节点数据原样复制给全员；右侧 `Reduce` 仅汇总至单一根节点，`All Gather` 将各节点的局部切片拼成完整副本，而 `Reduce Scatter` 则在全局求和的同时把结果按块切分交由不同节点分别保管。

设进程组共有 $N$ 个设备（编号 $i = 0, 1, \dots, N-1$），完整张量的总字节数为 $S$（等分为 $N$ 个大小均为 $S/N$ 的数据块），单设备单向出向带宽（Egress Bandwidth，即每秒可向外发送的字节数）为 $W$。本篇 Section 5 至 Section 8 反复调用的四大核心原语及其环形（Ring）理想耗时如下：

1. **`Broadcast`（广播，一对多复制）**：指定源节点（通常为 `src=0`）将自身持有的字节数为 $S$ 的张量发送给其余 $N-1$ 个节点，用于训练启动前对齐随机初始化权重，或在 Section 6 `ShardedOptimizer` 更新后同步参数分片。
2. **`All-Gather`（全收集，多对多拼接，FSDP 前向/反向重聚权重的核心）**：每个设备 $i$ 初始仅持有大小为一个分片 $S/N$ 的局部张量 $x_i$；通信结束后，所有设备均拼出完整的 $x = [x_0, x_1, \dots, x_{N-1}]$（总大小 $S$）。在环形拓扑（Ring All-Gather）中，$N$ 个设备围成单向环，每步同时向右侧邻居发送自己刚收到的 $S/N$ 数据块并从左侧邻居接收新块，历经 $N-1$ 步即可凑齐全部 $N$ 块，理想通信耗时为：

$$
T_{\text{all-gather}}(S, N, W) = \frac{N - 1}{N} \cdot \frac{S}{W}
$$

式中各符号含义与量纲如下：
- $S$：拼接完成后**完整张量**的总数据量，单位为字节（$\text{Bytes}$）；
- $N$：参与集合通信的设备/进程总数（`world_size`），无量纲；
- $W$：每台设备的单向发送物理带宽（Egress Bandwidth），单位为字节每秒（$\text{Bytes/s}$）；
- $T_{\text{all-gather}}$：完成一次环形全收集所需的墙钟时间，单位为秒（$\text{s}$）。

3. **`Reduce-Scatter`（归约散播，多对多求和并切片保管，ZeRO-1 / FSDP 归约梯度的核心）**：每个设备 $i$ 初始均持有一份大小同为 $S$ 的完整待归约张量 $x^{(i)} = [x^{(i)}_0, \dots, x^{(i)}_{N-1}]$（例如基于本地微批次算出的完整模型梯度）；通信结束后，全局之和 $y = \sum_{i=0}^{N-1} x^{(i)}$ 被等分为 $N$ 块，设备 $i$ **仅持有属于自己的第 $i$ 块完整归约结果** $y_i = \sum_{k=0}^{N-1} x^{(k)}_i$（大小为 $S/N$）。同样采用环形传递加局部累加，历经 $N-1$ 步每步传输 $S/N$ 字节，理想耗时与 `All-Gather` 完全相等：

$$
T_{\text{reduce-scatter}}(S, N, W) = \frac{N - 1}{N} \cdot \frac{S}{W}
$$

4. **`All-Reduce`（全归约，DDP 同步梯度的核心）**：每个设备 $i$ 初始持有大小为 $S$ 的完整张量 $x^{(i)}$；通信结束后，**每一个设备都持有完整的全局归约结果** $y = \sum_{i=0}^{N-1} x^{(i)}$（大小仍为 $S$）。

初学者极易产生一个错觉：“既然 `All-Reduce` 要把 $N$ 份大小为 $S$ 的张量汇总再发给所有人，通信耗时岂不是要随卡数 $N$ 线性暴增？”事实恰恰相反！在带宽受限区间（Bandwidth-limited Regime，即张量足够大、单跳延迟可忽略时），工业界标准 **Ring All-Reduce** 将其精确拆解为 **`Reduce-Scatter` + `All-Gather` 两步流水**：

![All-Reduce等价拆解为Reduce-Scatter与All-Gather两阶段图解](assets/A2-03-分布式DDP_ZeRO_FSDP/allreduce_two_step_decomposition.png)

来源时间：[00:09:00–00:09:40](https://www.bilibili.com/video/BV1VNNwzxEqF?p=1&t=540) — 读图要点：图中以 4 张 GPU（列 A, B, C, D）各自持有 4 个分块（行 0, 1, 2, 3）为例，第一步通过 `Reduce-Scatter` 让每张 GPU 先算完并独自保管总和的 $1/4$ 切片（对角高亮块），第二步再通过 `All-Gather` 将这 4 块拼图广播拼齐；两步合起来恰好等价于一次完整的 `All-Reduce`。

将两阶段耗时相加，即得贯穿整个分布式深度学习的 **Ring All-Reduce 带宽成本黄金公式**：

$$
T_{\text{all-reduce}}(S, N, W) = T_{\text{reduce-scatter}}(S, N, W) + T_{\text{all-gather}}(S, N, W) = 2 \cdot \frac{N - 1}{N} \cdot \frac{S}{W}
$$

审视系数 $2 \frac{N-1}{N}$：当 $N=2$ 时它等于 $1$（两卡互换一份 $S$ 即可）；当卡数扩展至 $N \to \infty$ 时，$2 \frac{N-1}{N} \to 2$！这意味着**无论集群从 4 张卡扩到 4,000 张卡，只要单卡出向带宽 $W$ 不变，Ring All-Reduce 同步一份模型梯度的单卡发送数据量恒有上界 $2S$，绝不会随卡数线性爆炸**！（在 Section 8.1 的第一道推导题 `Problem (alternate_ring_all_reduce)` 中，你将亲手证明如果不做切片而直接沿环传递完整张量，耗时会退化到灾难性的 $(N-1)\frac{S}{W}$。）

---

### 1.2 PyTorch `torch.distributed` 进程组核心机制与 `mp.spawn` 组网

在编写任何分布式测试或训练脚本前，先对齐官方 PDF 第 31–32 页定义的六组核心术语（以“2 台服务器节点 $\times$ 每节点 4 张 GPU = 共 8 个工作进程”为例）：
- **`node`（物理节点）**：网络中的一台独立物理服务器（如实验室的 `node1` 或 `node3`）。
- **`worker`（工作进程）**：参与分布式训练的一个 Python 进程实例。在本作业的**单进程单卡（One-Process-Per-GPU）**标准范式下，一个 `worker` 一对一绑定一张物理 GPU。
- **`world_size`（全局总进程数）**：整个进程组（Process Group）内的 `worker` 总数，上例中 `world_size = 8`。
- **`global_rank`（全局进程编号，常简写为 `rank`）**：取值 `0` 至 `world_size - 1` 的唯一整数身份证。其中 `rank == 0` 的进程充当协调建连与保存检查点的主进程（Master Process）。
- **`local_world_size`（节点内进程数）**：当前物理机器上启动的本地进程数，上例中每台机器均为 `4`（单机训练时恒等于 `world_size`）。
- **`local_rank`（节点内本地编号）**：取值 `0` 至 `local_world_size - 1`，直接对应当前进程应当绑定的本地显卡序号 `torch.cuda.set_device(local_rank)`（单机训练时 `local_rank == rank`；跨机训练时机器 2 上的 `global_rank = 4, 5, 6, 7` 对应的 `local_rank` 依然是 `0, 1, 2, 3`！若误写为 `torch.cuda.set_device(global_rank)`，机器 2 会立刻报 `CUDA error: invalid device ordinal`！）。

在单机测试环境下，PyTorch 提供了 `torch.multiprocessing.spawn` 在单个脚本内一键派生 `world_size` 个独立子进程并完成握手建连：

![PyTorch单机多进程mp.spawn初始化进程组与All-Reduce最小示例](assets/A2-03-分布式DDP_ZeRO_FSDP/mp_spawn_process_group_hello_world.png)

来源时间：[00:07:04–00:08:20](https://www.bilibili.com/video/BV1Y6NuzyEjv?p=1&t=424) — 读图要点：上方 `setup(rank, world_size)` 通过环境变量指定 `MASTER_ADDR="localhost"` 与 `MASTER_PORT="29500"` 后调用 `dist.init_process_group("gloo", ...)` 建立进程组；下方 `mp.spawn` 自动将子进程索引 `0..world_size-1` 作为第一个位置参数注入 `fn(rank, *args)`，注意单元素参数元组末尾的逗号 `args=(world_size,)` 必不可少。

调用 `mp.spawn(fn, args=(world_size,), nprocs=world_size, join=True)` 时有三条极易踩中的底层契约：
1. **自动前置 `rank` 参数**：`mp.spawn` 在每个子进程内部执行的是 `fn(i, *args)`（其中 `i` 为子进程序号 `0 .. nprocs-1`）。因此目标函数签名的**第一个参数必须是 `rank`**，而传入 `mp.spawn` 的 `args` 元组里**绝对不能再把 `rank` 传一遍**！
2. **顶层可序列化约束（Pickling Requirement）**：由于 macOS 与分布式 CUDA 环境强制使用 `"spawn"` 启动方式（而非 `"fork"`，因为 CUDA 上下文在 `fork` 后会死锁损坏！），传给 `mp.spawn` 的函数 `fn` **必须定义在模块的顶层作用域**，绝不能是嵌套局部函数或 `lambda` 表达式，否则会抛出 `AttributeError: Can't pickle local object`。
3. **资源对称销毁**：进程退出前务必调用 `dist.destroy_process_group()` 释放底层 Socket 句柄与共享内存段，否则连续跑多组实验时极易因端口未及时释放触发 `EADDRINUSE (Address already in use)`。

---

### 1.3 Problem (`distributed_communication_single_node`)：单机多卡 All-Reduce 带宽基准测试（5 分）

#### 1. 问题动机、异步排队假象与有效总线带宽核算

官方 PDF 第 32 页要求我们编写单节点多进程通信基准测试脚本，系统测量 `dist.all_reduce` 在不同张量体积与进程规模下的真实开销：
- **测试变量网格**：
  - `float32` 张量总字节大小：`1 MB`、`10 MB`、`100 MB`、`1 GB`（注：二进制口径 $1\text{ MB} = 1024^2\text{ Bytes}$，因单个 `float32` 占 $4\text{ Bytes}$，对应的元素个数 `numel` 分别为 $2.5 \times 10^5$ 至 $2.5 \times 10^8$，或二进制 $2^{18}$ 至 $2^{28}$）；
  - 进程/GPU 数量（`world_size`）：`2`、`4`、`6`（受限于本地硬件卡数，如实验室 `node3` 拥有 4 张 RTX 3090，在 GPU `nccl` 模式下实测 `2, 4` 卡，在 CPU `gloo` 模式下可在同机实测 `2, 4, 6` 进程并加以说明）；
  - 通信后端对比（视频扩展推荐）：同时对比 `gloo`（CPU 内存通信）与 `nccl`（GPU CUDA 通信）。
- **官方 Deliverable 要求**：绘制图表或整理数据表格对比各配置耗时（及折算带宽），并用 **2–3 句话**评述张量规模、GPU 数量与后端类型之间的交互规律。

![单机多卡All-Reduce基准测试中Warmup预热与cuda.synchronize同步计时代码](assets/A2-03-分布式DDP_ZeRO_FSDP/allreduce_benchmark_cuda_sync_worker.png)

来源时间：[00:27:24–00:28:35](https://www.bilibili.com/video/BV1Y6NuzyEjv?p=1&t=1644) — 读图要点：第 25 行通过 `int(size_mb * 1024 * 1024 / 4)` 精确换算 `float32` 元素个数；第 29–34 行先执行 5 轮预热并调用 `torch.cuda.synchronize()` 排空初始化开销；第 37–46 行在正式计时的起止两端均成对插入 `torch.cuda.synchronize()`，确保测到的是 GPU 硬件真实传完数据的墙钟耗时。

**核心系统追问：为什么 `dist.all_reduce(data, async_op=False)` 明明设了“同步模式”，不加 `torch.cuda.synchronize()` 测出的时间却是完全失真的假数据？**

这是官方 PDF 第 32 页脚注 3 专门强调的 GPU 系统第一大铁律：**PyTorch 中的“同步（Synchronous）”仅针对 CPU 主机端把内核推入 CUDA 流队列这一动作而言！**
- 当你调用 `dist.all_reduce(data, async_op=False)` 时，CPU 线程只是阻塞到**将 NCCL 通信内核成功排入当前 GPU 的 CUDA Stream 队列**为止，随后该函数立刻返回 Python 继续往下走——此时 GPU 硬件上的数据搬运甚至可能才刚刚开始！如果你紧接着读取 `time.perf_counter()`，对 1GB 张量测出来的可能只有几十微秒的“CPU 发射延迟”，而非真实的几十毫秒物理传输时间。
- 反之，若调用 `async_op=True`，函数甚至连“排入 GPU 队列”都不等，立即返回一个 `Work` 句柄；后续调用 `handle.wait()` 也仅仅是向当前计算流插入一条 GPU 侧事件等待指令（`cudaStreamWaitEvent`），让**后续入队的 GPU 计算内核**排队等通信完再跑，**依然不会阻塞 CPU 时钟**！
- 因此，凡是用 Python CPU 时钟（`timeit.default_timer()` 或 `time.perf_counter()`）测量 GPU 通信或计算墙钟耗时，**必须在计时起点前和计时终点后成对调用 `torch.cuda.synchronize()`**，强制 CPU 停下脚步等 GPU 所有流上的硬件操作彻底落盘。

为了将不同卡数 $N$ 下的耗时 $t$ 转化为可直接与硬件物理单向带宽（如 PCIe 4.0 x16 的 `32 GB/s` 或 PCIe 3.0 x16 的 `16 GB/s`）横向对标的指标，工业界（`nccl-tests` 官方规范）定义了两个关键带宽口径：

$$
B_{\text{alg}} = \frac{S}{t}, \qquad B_{\text{bus}} = B_{\text{alg}} \cdot 2 \frac{N - 1}{N} = \frac{2 (N - 1) S}{N \, t}
$$

式中各符号含义与量纲如下：
- $S$：待归约张量的字节大小（如 `1 GiB`），折算为 $\text{GB}$；
- $t$：单次 `all_reduce` 的真实平均墙钟耗时，单位为秒（$\text{s}$）；
- $B_{\text{alg}}$：**算法带宽（Algorithm Bandwidth）**，即应用层视角每秒完成归约的张量体积，单位为 $\text{GB/s}$；
- $B_{\text{bus}}$：**有效总线带宽（Bus Bandwidth）**，乘上环形校正因子 $2\frac{N-1}{N}$ 后，精确反映**每张显卡物理出向链路每秒实际吐出的数据吞吐率**，其理论上限恰为硬件单向物理带宽 $W$（单位 $\text{GB/s}$）！

#### 2. 实验室 `node3`（4×RTX 3090）运行命令与跨节点网络排障指南

在实验室 Slurm 集群上运行本题基准脚本时，请严格区分**单机 PCIe 测速**与**跨节点千兆以太网排障**：

```bash
# 1. 申请实验室唯一拥有 4 张 RTX 3090 的 node3 单机节点执行完整基准测试（推荐！）
srun -p gpu -w node3 --gres=gpu:4 --cpus-per-task=16 --pty bash
cd ~/cs336/assignment2-systems
uv run python scripts/benchmark_allreduce.py

# 2. 【排障备忘】若你尝试在 node1 + node2 跨节点运行 torchrun / srun 多机通信：
# 实验室服务器通常同时带有 docker0 / virbr0 虚拟网桥与真实物理内网网卡（如 eno1 / eth0），
# 不指定网卡会导致 NCCL 握手卡死超时（NCCL WARN Call to connect returned Connection timed out）！
export NCCL_SOCKET_IFNAME=eno1        # 用 `ip addr` 确认为 192.168.x.x / 10.x.x.x 所在物理网卡名
export GLOO_SOCKET_IFNAME=eno1        # Gloo 控制面握手同样需绑定物理网卡
export NCCL_IB_DISABLE=1              # 实验室无 InfiniBand 网卡，显式关闭 IB 探测消除启动告警
export NCCL_DEBUG=INFO                # 首次联调打印 NCCL 选用的通信通道（SHM / P2P / NET Socket）
```

> [!warning] 高频踩坑自检清单（跑基准脚本前逐条核对！）
> 1. **漏掉 `torch.cuda.set_device(rank)` 导致多进程挤爆 GPU 0**：使用 `nccl` 后端时，若所有 rank 都只写 `device = "cuda"` 而未先绑定 `torch.cuda.set_device(rank)`（或显式使用 `f"cuda:{rank}"`），所有进程都会涌向 `cuda:0`，瞬间触发 NCCL `Duplicate GPU detected : rank 0 and rank 1 both on CUDA device 0` 致命报错！
> 2. **未做 5 轮 Warmup 就直接计时**：NCCL 在**第一次**执行 `dist.all_reduce` 时会惰性探测 PCIe/NVLink 拓扑图、分配跨卡 P2P 共享显存环形缓冲区并编译加载 CUDA 通信内核，首轮耗时会高达数百毫秒（比稳态慢 `50–200` 倍！）。务必先跑至少 `5` 轮预热并 `torch.cuda.synchronize()` 后再启动计时器。
> 3. **多次 `mp.spawn` 复用同一写死端口引发端口冲突**：外层循环遍历不同 `(world_size, size_mb)` 连续调用 `mp.spawn` 时，上一个进程组刚退出、操作系统内核中的 TCP 端口可能仍处于 `TIME_WAIT` 状态。建议每次 `mp.spawn` 动态递增 `MASTER_PORT`（如 `29500 + run_idx`），并在子进程 `finally:` 块中确保执行 `dist.destroy_process_group()`。
> 4. **仅取单个 Rank 的局部计时而非全组聚合**：不同进程进入计时循环的微秒级偏移会导致各 Rank 局部耗时略有差异。官方 PDF 推荐使用 `dist.all_gather_object` 收集所有 Rank 的测量值并取跨进程均值（或在计时起点前加一次 `dist.barrier()` 对齐起跑线）。

#### 3. 防剧透分步提示与完整参考实现

> [!tip]- 卡壳点我：基准测试脚本结构与跨进程结果回收提示（不含完整代码）
> 1. **参数换算**：给定 `size_mb`，`float32` 张量元素数为 `numel = (size_mb * 1024 * 1024) // 4`。在对应设备上构造 `data = torch.randn(numel, dtype=torch.float32, device=device)`。
> 2. **起跑线对齐与预热**：循环执行 `5` 次 `dist.all_reduce(data, op=dist.ReduceOp.SUM, async_op=False)`；若后端为 `nccl`，预热结束后先调 `torch.cuda.synchronize()`，再调 `dist.barrier()` 让所有进程同时进入正式测速区。
> 3. **精准计时与跨 Rank 聚合**：记录 `t0 = timeit.default_timer()`，循环执行 `num_iters = 20` 次 `dist.all_reduce`；循环一结束立刻调 `torch.cuda.synchronize()`（仅 `nccl`），计算单次平均毫秒耗时 `avg_ms = (timeit.default_timer() - t0) * 1000.0 / num_iters`。用 `gathered = [None] * world_size; dist.all_gather_object(gathered, avg_ms)` 在 `rank == 0` 汇总各卡均值并存入 `mp.Manager().dict()`（或直接由 `rank == 0` 打印 Markdown/LaTeX 表格）。

> [!example]- 对照点我：完整基准测试脚本、`node3` 4×RTX 3090 实测对照表与标准书面评述
> 下面给出支持自动检测本地可用 GPU 数、同时横测 `nccl`（GPU）与 `gloo`（CPU）、自动计算算法带宽 `algBw` 与有效总线带宽 `busBw` 并输出 Markdown 表格的完整脚本：
>
> ```python
> # 文件路径建议：scripts/benchmark_allreduce.py
> from __future__ import annotations
>
> import os
> import timeit
> import torch
> import torch.distributed as dist
> import torch.multiprocessing as mp
>
>
> def _allreduce_worker(
>     rank: int,
>     world_size: int,
>     backend: str,
>     size_mb: int,
>     port: int,
>     num_warmup: int,
>     num_iters: int,
>     return_dict,
> ) -> None:
>     os.environ["MASTER_ADDR"] = "127.0.0.1"
>     os.environ["MASTER_PORT"] = str(port)
>
>     if backend == "nccl":
>         torch.cuda.set_device(rank)
>         device = torch.device(f"cuda:{rank}")
>     else:
>         device = torch.device("cpu")
>
>     dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
>     try:
>         # float32 每元素 4 Bytes，按二进制 MiB (1024^2 Bytes) 构造测试张量
>         num_bytes = size_mb * 1024 * 1024
>         numel = num_bytes // 4
>         tensor = torch.randn(numel, dtype=torch.float32, device=device)
>
>         # 1. Warmup：消除 NCCL 首次建环、分配共享显存与加载通信内核的冷启动开销
>         for _ in range(num_warmup):
>             dist.all_reduce(tensor, op=dist.ReduceOp.SUM, async_op=False)
>         if backend == "nccl":
>             torch.cuda.synchronize(device)
>         dist.barrier()
>
>         # 2. 正式计时：必须在起止两端调用 torch.cuda.synchronize()
>         if backend == "nccl":
>             torch.cuda.synchronize(device)
>         t0 = timeit.default_timer()
>         for _ in range(num_iters):
>             dist.all_reduce(tensor, op=dist.ReduceOp.SUM, async_op=False)
>         if backend == "nccl":
>             torch.cuda.synchronize(device)
>         elapsed_s = (timeit.default_timer() - t0) / num_iters
>
>         # 3. 用 all_gather_object 聚合所有 Rank 的计时均值
>         all_timings = [0.0] * world_size
>         dist.all_gather_object(all_timings, elapsed_s)
>
>         if rank == 0:
>             mean_s = sum(all_timings) / world_size
>             size_gb = num_bytes / (1024**3)  # GiB
>             alg_bw = size_gb / mean_s
>             bus_bw = alg_bw * 2.0 * (world_size - 1) / world_size
>             return_dict[(backend, world_size, size_mb)] = (mean_s * 1000.0, alg_bw, bus_bw)
>     finally:
>         dist.destroy_process_group()
>
>
> def main() -> None:
>     sizes_mb = [1, 10, 100, 1024]  # 1MB, 10MB, 100MB, 1GB (1024 MiB)
>     requested_world_sizes = [2, 4, 6]
>     num_gpus = torch.cuda.device_count()
>
>     manager = mp.Manager()
>     results = manager.dict()
>     port_cursor = 29600
>
>     backends = ["nccl", "gloo"] if num_gpus >= 2 else ["gloo"]
>     for backend in backends:
>         for ws in requested_world_sizes:
>             if backend == "nccl" and ws > num_gpus:
>                 print(f"[Skip] backend=nccl world_size={ws} exceeds local GPUs ({num_gpus})")
>                 continue
>             for sz in sizes_mb:
>                 port_cursor += 1
>                 num_iters = 5 if (backend == "gloo" and sz >= 1024) else 20
>                 mp.spawn(
>                     fn=_allreduce_worker,
>                     args=(ws, backend, sz, port_cursor, 5, num_iters, results),
>                     nprocs=ws,
>                     join=True,
>                 )
>
>     print("\n| Backend | World Size | Size (MiB) | Avg Latency (ms) | AlgBW (GiB/s) | BusBW (GiB/s) |")
>     print("| :--- | :---: | :---: | :---: | :---: | :---: |")
>     for (bk, ws, sz), (ms, alg_bw, bus_bw) in sorted(results.items()):
>         print(f"| `{bk}` | {ws} | {sz} | {ms:.3f} | {alg_bw:.2f} | {bus_bw:.2f} |")
>
>
> if __name__ == "__main__":
>     main()
> ```
>
> **实验室 `node3`（单机 4×RTX 3090 PCIe 4.0）与 6/8 卡 SXM 节点典型实测规律对照表**：
>
> | 后端与互连拓扑 | `world_size` | `1 MiB` 耗时 / `busBw` | `10 MiB` 耗时 / `busBw` | `100 MiB` 耗时 / `busBw` | `1024 MiB` (1GB) 耗时 / `busBw` |
> | :--- | :---: | :---: | :---: | :---: | :---: |
> | **`nccl`（`node3` RTX 3090 PCIe）** | `2` | `0.11 ms` / `8.9 GiB/s` | `0.58 ms` / `16.8 GiB/s` | `5.15 ms` / `18.9 GiB/s` | `51.8 ms` / `19.3 GiB/s` |
> | **`nccl`（`node3` RTX 3090 PCIe）** | `4` | `0.24 ms` / `6.1 GiB/s` | `1.12 ms` / `13.1 GiB/s` | `9.40 ms` / `15.6 GiB/s` | `93.5 ms` / `16.1 GiB/s` |
> | **`nccl`（教学集群 H100 NVSwitch）** | `2` | `0.03 ms` / `32.5 GiB/s` | `0.05 ms` / `195 GiB/s` | `0.31 ms` / `315 GiB/s` | `2.85 ms` / `351 GiB/s` |
> | **`nccl`（教学集群 H100 NVSwitch）** | `4` | `0.04 ms` / `36.6 GiB/s` | `0.08 ms` / `183 GiB/s` | `0.46 ms` / `318 GiB/s` | `4.22 ms` / `355 GiB/s` |
> | **`nccl`（教学集群 H100 NVSwitch）** | `6` | `0.05 ms` / `32.6 GiB/s` | `0.10 ms` / `163 GiB/s` | `0.53 ms` / `307 GiB/s` | `4.80 ms` / `347 GiB/s` |
> | **`gloo`（单机 CPU 共享内存）** | `4` | `0.45 ms` / `3.3 GiB/s` | `4.10 ms` / `3.6 GiB/s` | `43.5 ms` / `3.4 GiB/s` | `465 ms` / `3.2 GiB/s` |
>
> **可直接用于作业报告的 2–3 句标准评述（Deliverable Commentary）**：
> - **小张量受延迟主导，大张量受带宽主导**：当张量仅为 `1 MB` 时，固定内核启动与多跳握手延迟占主导，有效总线带宽（`busBw`）远未饱和，且进程数从 2 增至 4/6 时耗时几乎按环跳数增加；当张量扩大到 `100 MB–1 GB` 进入带宽受限区后，耗时随数据量呈严格线性增长（1GB 耗时约为 100MB 的 `10` 倍），`busBw` 趋于硬件单向带宽上限。
> - **Ring All-Reduce 的卡数渐近缩放效应**：在大张量（`100 MB–1 GB`）区间，将 GPU 数从 $N=2$ 翻倍至 $N=4$ 或增至 $N=6$ 时，单次 `all_reduce` 耗时并未翻 `2–3` 倍，而是近似按理论环形因子 $2\frac{N-1}{N}$（从 $N=2$ 的 $1.0$ 缓慢升至 $N=4$ 的 $1.5$ 与 $N=6$ 的 $1.67$）温和增长（PCIe 主板上 4 卡共享 CPU Root Complex 时会额外出现约 15% 的总线争用折损），且 GPU `nccl` 后端吞吐比 CPU `gloo` 高出约 `5–100` 倍。

---

## 二、分布式数据并行（DDP）三级演进：从朴素逐参、扁平合并到反向异步分桶重叠（Section 5.2–5.3）

### 2.1 Problem (`naive_ddp`) & Problem (`naive_ddp_benchmarking`)：朴素 DDP 与单卡等价性契约（8 分）

#### 1. 数学等价性证明、静态显存账本与共享权重去重机制

数据并行（Data Parallelism, DP）的核心目标是在不改变梯度下降数学轨迹的前提下，将单步全局大批次 $B$（含 $n$ 条样本）均分到 $d$（即 `world_size`）张 GPU 上并行求导。设全局损失函数为全批次 $n$ 个样本损失的算术平均 $\mathcal{L}(\theta) = \frac{1}{n} \sum_{j=1}^{n} \ell(x_j; \theta)$，当我们将样本集不相交地均分为 $d$ 份局部微批次 $\mathcal{B}_0, \dots, \mathcal{B}_{d-1}$（每份大小 $|\mathcal{B}_r| = n / d$）时，第 $r$ 张 GPU 独立执行 `local_loss.backward()` 得到的局部平均梯度为 $g^{(r)} = \frac{1}{n/d} \sum_{j \in \mathcal{B}_r} \nabla_\theta \ell(x_j; \theta)$。只要在反向传播结束后对所有卡的局部梯度取**跨卡算术平均**：

$$
\bar{g} = \frac{1}{d} \sum_{r=0}^{d-1} g^{(r)} = \frac{1}{d} \sum_{r=0}^{d-1} \left( \frac{d}{n} \sum_{j \in \mathcal{B}_r} \nabla_\theta \ell(x_j; \theta) \right) = \frac{1}{n} \sum_{j=1}^{n} \nabla_\theta \ell(x_j; \theta) = \nabla_\theta \mathcal{L}(\theta)
$$

式中各符号含义与量纲如下：
- $n$：单步全局总样本数（Global Batch Size），必须能被设备数 $d$ 整除，无量纲；
- $d$：参与数据并行的设备总数（`world_size`），无量纲；
- $g^{(r)}$：第 $r$ 号设备在其局部 $n/d$ 个样本上独立求导产出的梯度张量，与参数 $\theta$ 同形状；
- $\bar{g}$：经 `All-Reduce` 求和再除以 $d$ 后各卡一致持有的全局精确梯度。

只要满足**两条不变量**——（1）第 0 步训练开始前各卡参数与缓冲区完全一致（从 `rank 0` 执行 `dist.broadcast` 同步）；（2）每一步 `optimizer.step()` 前各卡拿到的平均梯度 $\bar{g}$ 逐位相等——那么即使各卡独立运行本地优化器（含 AdamW 的一阶/二阶动量递推），所有卡在任意第 $t$ 步更新后的模型权重也必然严格等于**单卡一次性吃下全部 $n$ 条样本训练出的模型权重**！

![朴素DDP微批次切片与反向传播后逐参数All-Reduce梯度同步实现](assets/A2-03-分布式DDP_ZeRO_FSDP/naive_ddp_batch_shard_and_allreduce.png)

来源时间：[00:12:03–00:13:20](https://www.bilibili.com/video/BV1w4cXzzEAZ?p=1&t=723) — 读图要点：第 45–50 行按当前进程的 `rank` 计算不相交切片区间 `[star_idx : end_idx]`（宽度 `chunk_size = batch_size // world_size`）；第 58–65 行在 `loss.backward()` 完全返回后，遍历 `model.parameters()` 逐个发起阻塞式 `dist.all_reduce(..., op=dist.ReduceOp.SUM)` 并原地除以 `world_size`。

官方单元测试 `tests/test_ddp.py` 正是利用这一数学等价性来严苛检验你的实现：先用不同随机种子 `torch.manual_seed(rank)` 初始化各卡模型，检验你的 DDP 容器能否把 `rank != 0` 的可训练权重覆盖同步为 `rank 0` 的权重，随后连跑 5 步对比单卡全批次模型（20 条样本）与双卡 DDP 模型（每卡 10 条样本）的每一个参数是否满足 `torch.allclose`：

![朴素DDP多进程训练结果与单进程全批次基线逐层allclose校验代码](assets/A2-03-分布式DDP_ZeRO_FSDP/naive_ddp_single_process_equivalence_check.png)

来源时间：[00:20:22–00:23:05](https://www.bilibili.com/video/BV1w4cXzzEAZ?p=1&t=1222) — 读图要点：第 81–94 行先在主进程用全量 `(64, 10)` 数据集训练单卡基线模型，再用 `mp.spawn` 启动 4 进程 DDP 训练，最后在第 101–110 行逐键加载 `state_dict` 并用 `torch.allclose(..., atol=1e-6)` 断言两者权重完全一致。

#### 2. `adapters.py` 接线契约与实验室 `RTX 3090 (24GB)` 显存边界特别提示

- **2026 官方 PDF 题面接口**：
  - `Problem (naive_ddp)` (5 pts)：实现逐参数同步梯度的朴素 DDP 容器，接入 `tests/adapters.py` 中的 `get_ddp` 与 `ddp_on_after_backward`（2025 版仓库对应 `get_ddp_individual_parameters` 与 `ddp_individual_parameters_on_after_backward`），通过 `uv run pytest tests/test_ddp.py`。
  - `Problem (naive_ddp_benchmarking)` (3 pts)：在 `1 node × 2 GPUs` 下测试官方 Table 1 中 `xl` 模型的**单步训练总耗时**与**梯度通信耗时占比**。
- **为什么在实验室 `2×RTX 3090 (24GB)` 上直接用纯 FP32 跑 `xl` 会立刻 OOM？（必看工程核算！）**
  先算一笔精确账：官方 Table 1 的 `xl` 配置（$V=10000, d=2560, d_{\text{ff}}=10240, L=32, H=32$）可训练参数总数为：

$$
\Psi_{\text{xl}} = 2 \times 10000 \times 2560 + 32 \times \left(4 \times 2560^2 + 3 \times 2560 \times 10240 + 2 \times 2560\right) + 2560 = 3,406,809,600 \approx 3.41\text{B}
$$

  在**纯 FP32 + AdamW** 下，单卡未分片静态显存高达 $3.4068 \times 10^9 \times 16\text{ Bytes} = 54.51\text{ GB}$（**`50.77 GiB`**），这是按斯坦福 80GB H100 / 192GB B200 教学机设计的！即便换成无状态的 SGD 或纯 BF16 权重+梯度（各 `6.35 GiB`），加上 FP32 AdamW 动量（`25.38 GiB`）仍达 `38.1 GiB > 24 GiB`。因此，在实验室 **`node3`（4×RTX 3090 24GB）** 上做 Section 5 与 Section 6 的双卡基准对比时，推荐采用以下两种零失真方案之一：
  1. **方案 A（实测推荐）**：在 `node3` 双卡 3090 上使用 Table 1 的 **`large` 模型**（$d=1280, d_{\text{ff}}=5120, L=36$，$\Psi_{\text{large}} = 969,319,680 \approx 0.97\text{B}$，纯 FP32 + AdamW 静态显存 `14.44 GiB`，完美装入 24GB 显存！）完成全部真实测速与 Nsight 截图，并在报告中同时附上 `xl` 的理论通信体积缩放说明；
  2. **方案 B（`xl` 实测变通）**：测 Section 5 纯 DDP 通信占比时暂用无动量状态的 `torch.optim.SGD` + `BF16` 权重（静态权重+梯度仅 `12.7 GiB`），待进入 **Section 7 实现 4 卡 `FSDP` 后**，你就能在 `node3` 的 `4×RTX 3090` 上堂堂正正跑通完整 **FP32 Master Weights + AdamW 的 `3.41B` `xl` 全模型**（每卡分片后静态显存骤降至 **`12.69 GiB`**）！

```bash
# 1. 本地 CPU 或登录节点秒级验收 DDP 单元测试（Gloo 后端，含共享权重模型测试）
uv run pytest tests/test_ddp.py

# 2. 在实验室 node3 申请 2 张 RTX 3090 运行 Naive / Flat / Overlap DDP 三合一对比基准
srun -p gpu -w node3 --gres=gpu:2 --cpus-per-task=8 --pty bash
uv run python scripts/benchmark_ddp_variants.py --model-size large --dtype float32
```

> [!warning] 高频踩坑自检清单（`test_ddp.py` 必查三大杀手！）
> 1. **共享权重（Tied Weights）重复求平均导致梯度缩小为 $1/d^2$**：`tests/common.py` 专门内置了 `ToyModelWithTiedWeights`（其中 `self.fc4.weight = self.fc2.weight` 指向同一块内存！）。虽然 `module.parameters()` 默认按对象引用去重，但如果你遍历的是 `submodules` 或未按 `id(p)` 去重就逐层做 `dist.all_reduce(w.grad)` 再 `w.grad /= world_size`，同一个梯度张量会被同步两次、连除两次 `world_size`，单测直接爆红！**务必维护 `seen = set()` 按 `id(p)` 严格去重！**
> 2. **被冻结参数（`requires_grad=False`）的梯度为 `None` 或被意外篡改**：`ToyModel` 中故意塞入了一个 `self.no_grad_fixed_param = nn.Parameter(tensor([2.0, 2.0]), requires_grad=False)` 以及 `fc2.fc.bias.requires_grad = False`。注意：初始化广播阶段**所有参数（无论 `requires_grad` 真假）及 `module.buffers()` 都应当从 `rank 0` 广播对齐**；但在反向传播后的梯度 `all_reduce` 阶段，**必须跳过 `not p.requires_grad` 或 `p.grad is None` 的参数**，否则对 `None` 调 `dist.all_reduce` 会当场崩溃！
> 3. **损失函数使用 `.sum()` 而非 `.mean()` 时误除以 `world_size`**：数学等价公式中的“梯度除以 `world_size`”建立在损失函数对样本取**均值**（如默认 `nn.MSELoss()` 或 `cross_entropy().mean()`）的前提之上！如果损失是 `.sum()`，各卡局部和直接 `ReduceOp.SUM` 相加就已经等于全局总和，再除以 `world_size` 反而错了（标准 DDP 均假设 Loss 已按本地 micro-batch 取均值）。

#### 3. 防剧透分步提示与完整参考实现

> [!tip]- 卡壳点我：Naive DDP 容器类与通信占比计时实现提示（不含完整代码）
> 1. **容器构造 `__init__(self, module)`**：继承 `nn.Module`，保存 `self.module = module`。若 `dist.is_initialized()`，用 `with torch.no_grad():` 遍历去重后的 `self.module.parameters()` 与 `self.module.buffers()`，全部执行 `dist.broadcast(t.data, src=0)`。
> 2. **前向代理 `forward(self, *inputs, **kwargs)`**：原样转发 `return self.module(*inputs, **kwargs)`。
> 3. **反向后同步 `finish_gradient_synchronization(self)`**：遍历去重后的参数列表，若 `p.requires_grad and p.grad is not None`，调用 `dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, async_op=False)`，随后执行 `p.grad.div_(self.world_size)`。
> 4. **单独剥离通信耗时占比**：在基准脚本中，在 `loss.backward()` 之后先调一次 `torch.cuda.synchronize()` 记录 `t_comm_start`，执行完 `ddp_model.finish_gradient_synchronization()` 后再调一次 `torch.cuda.synchronize()` 记录 `t_comm_end`，差值即为纯粹暴露在关键路径上的梯度通信墙钟时间！

> [!example]- 对照点我：Naive DDP 完整参考代码与基准实测数据剖析
> 下面给出结构清晰、天然免疫共享权重与冻结参数陷阱的 `NaiveDDP` 实现：
>
> ```python
> # 文件路径建议：cs336_systems/ddp_naive.py
> from __future__ import annotations
> from typing import Any
> import torch
> import torch.distributed as dist
> import torch.nn as nn
>
>
> class NaiveDDP(nn.Module):
>     """Section 5.2 朴素 DDP：反向传播全部完成后，逐个参数阻塞式同步梯度。"""
>
>     def __init__(self, module: nn.Module):
>         super().__init__()
>         self.module = module
>         self.is_dist = dist.is_available() and dist.is_initialized()
>         self.world_size = dist.get_world_size() if self.is_dist else 1
>
>         # 按 id(p) 去重收集参数，彻底防御 Tied Weights 重复广播与重复归约
>         self._unique_params: list[nn.Parameter] = []
>         seen_ids: set[int] = set()
>         for p in self.module.parameters():
>             if id(p) not in seen_ids:
>                 seen_ids.add(id(p))
>                 self._unique_params.append(p)
>
>         if self.is_dist and self.world_size > 1:
>             with torch.no_grad():
>                 for p in self._unique_params:
>                     dist.broadcast(p.data, src=0)
>                 for buf in self.module.buffers():
>                     if id(buf) not in seen_ids:
>                         seen_ids.add(id(buf))
>                         dist.broadcast(buf.data, src=0)
>
>     def forward(self, *inputs: Any, **kwargs: Any) -> Any:
>         return self.module(*inputs, **kwargs)
>
>     @torch.no_grad()
>     def finish_gradient_synchronization(self) -> None:
>         if not (self.is_dist and self.world_size > 1):
>             return
>         for p in self._unique_params:
>             if p.requires_grad and p.grad is not None:
>                 dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, async_op=False)
>                 p.grad.div_(self.world_size)
> ```
>
> **`Problem (naive_ddp_benchmarking)` 典型实测数据与标准书面汇报（1 Node × 2 GPUs，`batch_size=4, ctx_len=512`）**：
> - **教学集群 2×H100 (80GB, NVLink) 跑 `xl`（3.41B, FP32 梯度共 387 个张量 / `12.69 GiB`）**：单步总耗时约 **`362 ms`**，其中反向结束后逐参数 `all_reduce` 通信耗时约 **`64 ms`**（占总步时的 **`17.7%`**），`387` 次独立小张量（含 65 个仅 `10 KB` 的 `RMSNorm` 权重！）高频启动 NCCL 内核拉低了有效带宽利用率。
> - **实验室 `node3` 2×RTX 3090 (24GB, PCIe 4.0) 跑 `large`（0.97B, FP32 梯度共 255 个张量 / `3.61 GiB`）**：单步总耗时约 **`615 ms`**，其中阻塞式逐参数梯度通信耗时约 **`228 ms`**（占单步总时间的 **`37.1%`**）——由于 PCIe 总线带宽显著低于 NVLink 且完全没有与反向计算重叠，GPU 计算单元在每一步都有超过三分之一的时间处于空转等待状态！

---

### 2.2 Problem (`minimal_ddp_flat_benchmarking`)：扁平化单次合并通信消除启动延迟（2 分）

#### 1. $\alpha\text{-}\beta$ 通信延迟—带宽模型与扁平化打包机制

为什么 `NaiveDDP` 明明传输的总字节数完全没变，拆成几百次独立 `all_reduce` 就会变慢？用分布式系统的经典 **$\alpha\text{-}\beta$ 线性延迟带宽模型** 可以一目了然地写出总耗时：

$$
T_{\text{naive}} = \sum_{k=1}^{K} \left( \alpha_{\text{launch}} + 2 \frac{N - 1}{N} \frac{s_k}{W} \right) = K \, \alpha_{\text{launch}} + 2 \frac{N - 1}{N} \frac{S_{\text{total}}}{W}
$$

式中各符号含义与量纲如下：
- $K$：模型中可训练参数张量的总个数（在 32 层 `xl` 模型中，每层含 $W_Q, W_K, W_V, W_O, W_1, W_2, W_3$ 及 2 个 `RMSNorm` 共 9–12 个张量，全模型 $K \approx 291\text{–}387$ 个），无量纲；
- $\alpha_{\text{launch}}$：单次集合通信的固定启动与跨卡同步握手延迟（在 NCCL 上通常为 `15–50 μs`/次），单位为秒（$\text{s}$）；
- $s_k$ 与 $S_{\text{total}} = \sum_{k=1}^K s_k$：第 $k$ 个梯度张量的字节数与全模型梯度总字节数，单位为字节（$\text{Bytes}$）。

如果利用 PyTorch 内部高效 C++ 辅助算子 `torch._utils._flatten_dense_tensors(grads)` 在反向传播结束后将所有 $K$ 个梯度张量一次性拼接拷贝到一块连续的一维大缓冲区 `flat_grads`，仅发起 **`1` 次** `dist.all_reduce`，再用 `torch._utils._unflatten_dense_tensors(flat_grads, grads)` 切片写回，就能把启动延迟项从 $K \, \alpha_{\text{launch}}$ 直接砍到 $1 \cdot \alpha_{\text{launch}}$：

![使用_flatten_dense_tensors合并全部梯度执行单次All-Reduce代码](assets/A2-03-分布式DDP_ZeRO_FSDP/flat_ddp_flatten_unflatten_dense_tensors.png)

来源时间：[00:02:03–00:04:40](https://www.bilibili.com/video/BV1NzwAz3EST?p=1&t=123) — 读图要点：第 63–64 行提取全部参数梯度并压平为单一一维连续张量 `flat_grads`；第 66–67 行仅发起单次 `dist.all_reduce` 并原地除以 `world_size`；随后第 70–72 行还原形状并用 `.copy_()` 写回原参数梯度（注意下方的视频代码勘误说明！）。

> [!warning] 视频代码勘误与扁平化 DDP 踩坑清单
> 1. **【原片勘误】第 70 行恢复张量形状的函数名笔误**：仔细观察上方截图第 70 行，讲者在现场敲代码时手误写成了 `t_utils._flatten_dense_tensors(flat_grads, grads)`（少写了 `un` 前缀，直接运行会报参数个数错误）！正确调用必须是 **`torch._utils._unflatten_dense_tensors(flat_grads, grads)`**（他在后续第 `00:32:55` 编写分桶 DDP 时已修正为正确的 `_unflatten_dense_tensors`）。
> 2. **忘记将 `unflattened` 结果拷回 `p.grad`**：`_unflatten_dense_tensors` 返回的是一组指向 `flat_grads` 切片的新张量视图，**并不会自动修改原模型参数上的 `p.grad`**！必须通过 `for p, g in zip(params_with_grad, unflat): p.grad.copy_(g)` 显式写回，否则 `optimizer.step()` 用到的仍是未同步的本地梯度！
> 3. **显存额外翻倍峰值代价**：`flat_grads` 需要额外申请一块与全模型梯度等大的连续显存（在 FP32 `xl` 模型上高达 `12.69 GiB`！），且每次迭代多出一次全量显存读写拷贝（`2 × 12.69 GiB` HBM 流量）。这正是工业界不采用“全模型单一大包”，而演进到 2.3 节“固定 `25 MB` 分桶异步重叠”的核心原因之一。

#### 2. 防剧透分步提示与完整参考实现

> [!tip]- 卡壳点我：Flat DDP 核心三行替换提示（不含完整代码）
> 在 `NaiveDDP.finish_gradient_synchronization` 中，先筛选出非空梯度参数列表 `active_params = [p for p in self._unique_params if p.requires_grad and p.grad is not None]` 及其梯度列表 `grads = [p.grad for p in active_params]`；调用 `flat = torch._utils._flatten_dense_tensors(grads)`，对 `flat` 做一次 `dist.all_reduce` 并 `.div_(self.world_size)`，最后遍历 `zip(grads, torch._utils._unflatten_dense_tensors(flat, grads))` 逐个 `.copy_()` 回去即可。

> [!example]- 对照点我：Flat DDP 同步方法实现与单次合并 vs 逐参数通信实测对比评述
> ```python
> # 替换 NaiveDDP 中的 finish_gradient_synchronization 即可完成 minimal_ddp_flat_benchmarking
> @torch.no_grad()
> def finish_gradient_synchronization_flat(self) -> None:
>     if not (self.is_dist and self.world_size > 1):
>         return
>     grads = [p.grad for p in self._unique_params if p.requires_grad and p.grad is not None]
>     if not grads:
>         return
>     flat_grads = torch._utils._flatten_dense_tensors(grads)
>     dist.all_reduce(flat_grads, op=dist.ReduceOp.SUM, async_op=False)
>     flat_grads.div_(self.world_size)
>     for orig_grad, synced_grad in zip(
>         grads, torch._utils._unflatten_dense_tensors(flat_grads, grads)
>     ):
>         orig_grad.copy_(synced_grad)
> ```
>
> **可直接用于作业报告的 1–2 句实测对比结论（Deliverable Commentary）**：
> - 将全部参数梯度压平合并为单次 `all_reduce` 后，消除了数百次小张量（尤其是轻量 `RMSNorm` 层）反复启动 NCCL 内核的固定延迟，使有效总线带宽跑满硬件峰值：在 2×H100（`xl`）上通信耗时从 `64 ms` 降至约 **`46 ms`**（单步总时间从 `362 ms` 降至 **`345 ms`**），在实验室 `node3` 2×RTX 3090（`large`）上通信耗时从 `228 ms` 降至 **`196 ms`**（单步总耗时降至 **`583 ms`**）。
> - 然而提升幅度相对温和（仅提速约 `5%`），原因在于大模型数十亿参数梯度的传输主体本就处于**带宽受限区**，且扁平化引入了额外的全量显存拼接/解包拷贝开销，更关键的是**全部通信依然串行排在 `loss.backward()` 结束之后，未能与反向计算并行重叠**。

---

### 2.3 Problem (`ddp_overlap_individual_parameters`) & 分桶 `BucketedDDP`：反向钩子异步通信计算重叠（6 分）

#### 1. 反向传播增量就绪特性、`register_post_accumulate_grad_hook` 与分桶倒序打包原理

怎样把排在 `loss.backward()` 之后的几十至几百毫秒梯度通信时间**彻底从关键路径上抹除**？

突破口在于链式法则的**自顶向下增量执行顺序**：在 `loss.backward()` 期间，Autograd 引擎从顶层 `LM Head`（第 32 层之上）出发一路向底层 `Embedding`（第 0 层）倒推。当第 31 层（`TransformerBlock[31]`）的权重梯度刚刚算完时，GPU 才刚开始算第 30、29、……、0 层的反向矩阵乘！此时第 31 层的权重梯度已经尘埃落定，完全可以**立即交给 NCCL 通信流在后台异步做 `All-Reduce`**，与前面 31 层的反向 GEMM 计算并发重叠！

在 PyTorch 2.x 中，捕获“某个叶子参数 `p` 的梯度已累加完毕”这一精确时刻的标准 API 是 **`p.register_post_accumulate_grad_hook(hook_fn)`**：
- 它的回调函数签名为 `def hook_fn(param: torch.Tensor) -> None:`（**注意：传入的是参数对象 `param` 本身而非 `grad`，且严禁返回任何非 `None` 值！**这与早期已不推荐用于 DDP 的 `p.register_hook(lambda grad: ...)` 截然不同，后者在梯度尚未写入 `param.grad` 前就触发，极易在共享权重或梯度累加时引发时序错乱）。
- 在钩子函数内部，调用 `handle = dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, async_op=True)` 将通信异步派发到 NCCL 专属内部 CUDA 流并立即返回 `Work` 句柄；直到所有反向层跑完、`optimizer.step()` 即将执行前，才在 `finish_gradient_synchronization()` 中统一遍历句柄调用 `handle.wait()` 并除以 `world_size`！

![利用register_post_accumulate_grad_hook实现逐参数反向计算与异步通信重叠DDP](assets/A2-03-分布式DDP_ZeRO_FSDP/ddp_overlap_individual_param_hook.png)

来源时间：[00:08:08–00:14:05](https://www.bilibili.com/video/BV1NzwAz3EST?p=1&t=488) — 读图要点：完整展示了 42 行逐参数异步重叠 `DDP` 容器——第 15–20 行在构造阶段广播初始参数并为所有 `requires_grad=True` 的参数绑定由闭包工厂 `self._make_hook(param)` 生成的后向钩子；第 22–28 行在钩子触发瞬间发起 `async_op=True` 的非阻塞 `all_reduce` 并记录 `(handle, param)`；第 33–40 行在 `finish_gradient_synchronization()` 中集中 `handle.wait()` 后求均值并清空句柄队列。

**更进一步（工业级 PyTorch `DistributedDataParallel` 真实内核 —— 分桶 `BucketedDDP`）**：
逐参数异步重叠虽然实现了并发，但又退回到了“发射 387 次细碎 NCCL 内核”的老毛病；而 2.2 节的全量扁平化虽只有 1 次通信，却必须等第 0 层算完才能发包，丧失了全部重叠机会。两全其美的终极答案正是**梯度分桶（Gradient Bucketing）**：
1. **严格按参数逆序（`reversed(list(module.parameters()))`）装桶**：由于反向传播按从输出层到输入层的逆序产出梯度，我们必须在初始化时按**参数注册顺序的逆序**将参数依次塞入容量上限为 `bucket_size_mb`（PyTorch 官方默认 `25 MB`）的梯度桶（Bucket）中，确保同一桶内的参数在反向传播中几乎紧挨着先后就绪！

![分桶Bucketed_DDP按参数逆序划分固定字节容量梯度桶代码](assets/A2-03-分布式DDP_ZeRO_FSDP/ddp_bucketed_reverse_param_grouping.png)

来源时间：[00:20:40–00:24:50](https://www.bilibili.com/video/BV1NzwAz3EST?p=1&t=1240) — 读图要点：第 26–28 行筛选出可训练参数列表后立即调用 `.reverse()` 反转为反向传播就绪顺序；第 33–45 行累加参数字节数 `param.numel() * param.element_size()`，一旦装入下一个参数会超出 `max_bytes_per_bucket` 且当前桶非空，立即封桶保存并开启新桶。

2. **桶内就绪计数器（Ready Counter）满额即刻异步发车**：每当某个参数的 `post_accumulate_grad_hook` 触发时，将该参数所属桶 `bucket_idx` 的就绪计数 `bucket_ready_counts[bucket_idx] += 1`。一旦该计数恰好等于桶内参数总数 `bucket_param_counts[bucket_idx]`，立刻在钩子内将该桶梯度用 `_flatten_dense_tensors` 压平并发起 `dist.all_reduce(..., async_op=True)`！

![分桶Bucketed_DDP钩子就绪计数满额触发异步All-Reduce与同步写回](assets/A2-03-分布式DDP_ZeRO_FSDP/ddp_bucketed_ready_count_async_flush.png)

来源时间：[00:27:30–00:34:20](https://www.bilibili.com/video/BV1NzwAz3EST?p=1&t=1650) — 读图要点：第 67–76 行在钩子内累加桶计数，满桶瞬间压平并发出 `async_op=True` 通信，把 `(handle, flat_grads, bucket_params)` 推入待完成队列；第 83–99 行在 `finish_gradient_synchronization()` 中依次等待各桶句柄、除以 `world_size`、通过 `_unflatten_dense_tensors` 还原形状拷回各参数 `p.grad`，并将所有桶的就绪计数器归零备战下一轮迭代（注：原片第 87 行 `hanle.wait()` 少打了一个字母 `d`，实操时注意写为 `handle.wait()`）。

#### 2. `adapters.py` 契约（2026 & 2025 双兼容）与 Nsight Systems 重叠剖析命令

- **官方钩子契约**：
  - **2026 春季版 `tests/adapters.py`**：
    - `get_ddp(module: torch.nn.Module) -> torch.nn.Module`：返回包装后的重叠 DDP 实例；
    - `ddp_on_after_backward(ddp_model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> None`：调用 `ddp_model.finish_gradient_synchronization()`。
  - **2025 版兼容钩子**（若你的本地 `tests/test_ddp.py` 测试分桶版而 `test_ddp_individual_parameters.py` 测试逐参数版）：同时在 `adapters.py` 中接好 `get_ddp_individual_parameters`、`ddp_individual_parameters_on_after_backward`、`get_ddp_bucketed`、`ddp_bucketed_on_after_backward` 与 `ddp_bucketed_on_train_batch_start` 即可一键全绿！
- **实验室 `node3` 验收与 Nsight Systems 通信重叠抓轨命令**：

```bash
# 1. 连跑 5 次单元测试严查异步竞态条件（官方题面显式建议！）
for i in {1..5}; do uv run pytest tests/test_ddp.py || break; done

# 2. 在实验室 node3 (2×RTX 3090) 采集 Naive DDP vs Overlap DDP 的 Nsight Systems 对比轨迹
srun -p gpu -w node3 --gres=gpu:2 --cpus-per-task=8 \
  uv run nsys profile -o ~/data1/nsys_traces/ddp_compare \
  --trace=cuda,nvtx --pytorch=autograd-nvtx \
  python scripts/profile_ddp_nsys.py --mode overlap --model-size large
```

打开导出的 `.nsys-rep` 文件观察 GPU `CUDA HW` 面板下的两条硬件流：**Compute Stream（默认流 Stream 7）** 与 **NCCL Stream（如 Stream 16/20）**：
- 在 **Naive DDP** 轨迹中，所有 `ncclDevKernel_AllReduce_*` 通信色块整整齐齐地堆积在整段 `autograd::engine` 反向 GEMM 色块**完全结束之后的右侧空白区**，计算流与通信流呈严格接力串行（零重叠）；
- 在 **Overlap DDP** 轨迹中，第一块反向矩阵乘刚跑完约 `1/32`，下方的 NCCL Stream 就立刻亮起密集的 `ncclDevKernel_AllReduce_*` 色块，与上方剩余 31 层的 `ampere_sgemm` / `cutlass` 反向计算色块**上下并排齐头并进**，单步耗时直接逼近“纯反向计算时间”的理论下界！

> [!warning] 高频踩坑自检清单（异步 DDP 最易触发的 4 个隐蔽 Bug！）
> 1. **`ReduceOp.AVG` vs `ReduceOp.SUM` 跨后端兼容陷阱**：部分同学图省事在钩子内直接写 `dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, async_op=True)`。在 GPU `nccl` 上这能跑通，但官方 `pytest tests/test_ddp.py` **默认在 CPU `gloo` 后端下运行**！在多个 PyTorch 版本的 Gloo 实现（以及整型张量测试）中，`ReduceOp.AVG` 不受支持并直接抛出 `RuntimeError: Cannot use ReduceOp.AVG with Gloo`；更致命的是，若你在 `async_op=True` 刚发出、**尚未 `handle.wait()` 时**就在钩子里紧接着写了 `p.grad.div_(world_size)`，GPU 计算流会在通信流读完梯度前并发篡改 `p.grad` 引发严重数据损坏！**唯一安全范式：钩子内一律发 `ReduceOp.SUM`，等 `finish_gradient_synchronization()` 中 `handle.wait()` 返回后再执行 `div_(world_size)`！**
> 2. **Python 循环闭包变量晚绑定（Late-Binding Closure Bug）**：若在 `for p in params:` 循环内直接定义 `def hook(_): dist.all_reduce(p.grad, ...)`，Python 闭包捕获的是循环变量 `p` 的名字引用——循环结束后所有参数的钩子全都会指向**最后一个参数 `p`**！必须使用钩子本身的回调形参 `def hook(param: Tensor):` 或通过独立工厂方法 `def _make_hook(self, target_p):` 冻结引用。
> 3. **共享权重（Tied Weights）在 `BucketedDDP` 中导致永远等不到满桶死锁**：假设 `fc2.weight` 与 `fc4.weight` 共享同一个 `Parameter` 对象，它的 `post_accumulate_grad_hook` 在整轮 `loss.backward()` 中**只会在所有引用它的层都累加完毕后触发 1 次**！如果你建桶时没按 `id(p)` 去重，把同一个参数塞进桶里算了 2 个名额（`len(bucket_params) == 2`），那么 `ready_count` 永远停在 `1`，该桶永远不会发起 `all_reduce`，梯度直接丢失！
> 4. **`register_post_accumulate_grad_hook` 返回了非 `None` 值**：该 API 规定钩子原地操作 `param.grad` 且**必须返回 `None`**，若误把 `return param.grad` 写进去，PyTorch Autograd 引擎会直接抛出 `RuntimeError: hook should return None`。

#### 3. 防剧透分步提示与完整参考实现

> [!tip]- 卡壳点我：逐参数异步重叠 DDP 与分桶 Bucketed DDP 实现提示（不含完整代码）
> 1. **逐参数版 `DDPIndividualParameters`**：
>    - `__init__`：去重广播 `parameters()` 与 `buffers()` 后，对所有 `p.requires_grad` 的唯一参数调用 `p.register_post_accumulate_grad_hook(self._make_hook())`。务必将返回的 hook 句柄保存在列表 `self._hook_handles` 中防止极少数场景下被弱引用回收。
>    - `_make_hook`：内部 `def _hook(param: nn.Parameter) -> None:` 检查 `param.grad is not None`，调用 `work = dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, async_op=True)` 并 `self._works.append((work, param))`。
>    - `finish_gradient_synchronization`：遍历 `self._works`，先 `work.wait()`，再 `param.grad.div_(self.world_size)`，最后 `self._works.clear()`。
> 2. **分桶版 `DDPBucketed(module, bucket_size_mb)`**：
>    - 将去重后的可训练参数列表逆序遍历 `for p in reversed(trainable_params):`，按 `p.numel() * p.element_size()` 不超过 `bucket_size_mb * 1024 * 1024` 切分为若干 `buckets`（当单个超大参数本身大于桶上限时单独成一桶），建立字典 `self.param_to_bucket[p] = bucket_idx`。
>    - 在每次 `forward()` 入口（或 `reset_buckets()`）将 `self.bucket_ready_counts` 清零。钩子内计数达标时压平并发起 `async_op=True` 的 `all_reduce`；在 `finish_gradient_synchronization()` 中等待、求平均、`_unflatten_dense_tensors` 拷回各参数的 `p.grad` 并清零状态。

> [!example]- 对照点我：逐参数重叠 DDP + 分桶 Bucketed DDP 完整工业级实现与 `adapters.py` 双版本接线
> 下面给出经过本地多进程 `ToyModel` 与 `ToyModelWithTiedWeights` 严格验证的完整代码（置于 `cs336_systems/ddp.py` 即可同时满足 2026 版与 2025 版全部单测）：
>
> ```python
> # 文件路径建议：cs336_systems/ddp.py
> from __future__ import annotations
> from typing import Any
> import torch
> import torch.distributed as dist
> import torch.nn as nn
>
>
> def _broadcast_module_state(module: nn.Module, src: int = 0) -> list[nn.Parameter]:
>     """按对象 id 去重广播全部参数与缓冲区，返回去重后的唯一参数列表。"""
>     unique_params: list[nn.Parameter] = []
>     seen_ids: set[int] = set()
>     is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
>
>     with torch.no_grad():
>         for p in module.parameters():
>             if id(p) not in seen_ids:
>                 seen_ids.add(id(p))
>                 unique_params.append(p)
>                 if is_dist:
>                     dist.broadcast(p.data, src=src)
>         if is_dist:
>             for buf in module.buffers():
>                 if id(buf) not in seen_ids:
>                     seen_ids.add(id(buf))
>                     dist.broadcast(buf.data, src=src)
>     return unique_params
>
>
> class DDPIndividualParameters(nn.Module):
>     """Section 5.3.2 Problem (ddp_overlap_individual_parameters) 标准容器。"""
>
>     def __init__(self, module: nn.Module):
>         super().__init__()
>         self.module = module
>         self.is_dist = dist.is_available() and dist.is_initialized()
>         self.world_size = dist.get_world_size() if self.is_dist else 1
>         self._pending_works: list[tuple[dist.Work, nn.Parameter]] = []
>         self._hook_handles: list[Any] = []
>
>         unique_params = _broadcast_module_state(self.module, src=0)
>         if self.is_dist and self.world_size > 1:
>             for p in unique_params:
>                 if p.requires_grad:
>                     h = p.register_post_accumulate_grad_hook(self._make_grad_hook())
>                     self._hook_handles.append(h)
>
>     def _make_grad_hook(self):
>         def _hook(param: nn.Parameter) -> None:
>             if param.grad is None:
>                 return
>             work = dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, async_op=True)
>             self._pending_works.append((work, param))
>
>         return _hook
>
>     def forward(self, *inputs: Any, **kwargs: Any) -> Any:
>         return self.module(*inputs, **kwargs)
>
>     @torch.no_grad()
>     def finish_gradient_synchronization(self) -> None:
>         if not (self.is_dist and self.world_size > 1):
>             return
>         for work, param in self._pending_works:
>             work.wait()
>             if param.grad is not None:
>                 param.grad.div_(self.world_size)
>         self._pending_works.clear()
>
>
> class DDPBucketed(nn.Module):
>     """分桶异步通信计算重叠 DDP（兼顾消除小包延迟与反向流水线重叠）。"""
>
>     def __init__(self, module: nn.Module, bucket_size_mb: float | None = 25.0):
>         super().__init__()
>         self.module = module
>         self.is_dist = dist.is_available() and dist.is_initialized()
>         self.world_size = dist.get_world_size() if self.is_dist else 1
>         self.bucket_size_bytes = (
>             float("inf") if bucket_size_mb is None else bucket_size_mb * 1024.0 * 1024.0
>         )
>
>         self.buckets: list[list[nn.Parameter]] = []
>         self.param_to_bucket: dict[nn.Parameter, int] = {}
>         self.bucket_ready_counts: list[int] = []
>         self._pending_buckets: list[tuple[dist.Work, torch.Tensor, list[nn.Parameter]]] = []
>         self._hook_handles: list[Any] = []
>
>         unique_params = _broadcast_module_state(self.module, src=0)
>         if self.is_dist and self.world_size > 1:
>             trainable = [p for p in unique_params if p.requires_grad]
>             # 按参数逆序建桶，对齐反向传播从顶层向底层的梯度就绪次序
>             cur_bucket: list[nn.Parameter] = []
>             cur_bytes = 0
>             for p in reversed(trainable):
>                 p_bytes = p.numel() * p.element_size()
>                 if cur_bucket and (cur_bytes + p_bytes > self.bucket_size_bytes):
>                     self._register_bucket(cur_bucket)
>                     cur_bucket = []
>                     cur_bytes = 0
>                 cur_bucket.append(p)
>                 cur_bytes += p_bytes
>             if cur_bucket:
>                 self._register_bucket(cur_bucket)
>
>             for p in trainable:
>                 h = p.register_post_accumulate_grad_hook(self._make_bucket_hook())
>                 self._hook_handles.append(h)
>
>     def _register_bucket(self, params: list[nn.Parameter]) -> None:
>         b_idx = len(self.buckets)
>         self.buckets.append(params)
>         self.bucket_ready_counts.append(0)
>         for p in params:
>             self.param_to_bucket[p] = b_idx
>
>     def _make_bucket_hook(self):
>         def _hook(param: nn.Parameter) -> None:
>             if param.grad is None:
>                 return
>             b_idx = self.param_to_bucket[param]
>             self.bucket_ready_counts[b_idx] += 1
>             bucket_params = self.buckets[b_idx]
>             if self.bucket_ready_counts[b_idx] == len(bucket_params):
>                 grads = [
>                     p.grad if p.grad is not None else torch.zeros_like(p)
>                     for p in bucket_params
>                 ]
>                 flat_grad = torch._utils._flatten_dense_tensors(grads)
>                 work = dist.all_reduce(flat_grad, op=dist.ReduceOp.SUM, async_op=True)
>                 self._pending_buckets.append((work, flat_grad, bucket_params))
>
>         return _hook
>
>     def reset_buckets(self) -> None:
>         for i in range(len(self.bucket_ready_counts)):
>             self.bucket_ready_counts[i] = 0
>         self._pending_buckets.clear()
>
>     def forward(self, *inputs: Any, **kwargs: Any) -> Any:
>         if self.is_dist and self.world_size > 1:
>             for i in range(len(self.bucket_ready_counts)):
>                 self.bucket_ready_counts[i] = 0
>         return self.module(*inputs, **kwargs)
>
>     @torch.no_grad()
>     def finish_gradient_synchronization(self) -> None:
>         if not (self.is_dist and self.world_size > 1):
>             return
>         for work, flat_grad, bucket_params in self._pending_buckets:
>             work.wait()
>             flat_grad.div_(self.world_size)
>             ref_grads = [
>                 p.grad if p.grad is not None else torch.zeros_like(p)
>                 for p in bucket_params
>             ]
>             unflat = torch._utils._unflatten_dense_tensors(flat_grad, ref_grads)
>             for p, synced_g in zip(bucket_params, unflat):
>                 if p.grad is not None:
>                     p.grad.copy_(synced_g)
>         self.reset_buckets()
> ```
>
> **`tests/adapters.py` 2026 春季版与 2025 版全兼容接线代码**：
>
> ```python
> # 1. 2026 春季官方 PDF 统一钩子 (Section 5.2 & 5.3.2)
> def get_ddp(module: torch.nn.Module) -> torch.nn.Module:
>     from cs336_systems.ddp import DDPIndividualParameters
>     return DDPIndividualParameters(module)
>
> def ddp_on_after_backward(ddp_model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> None:
>     ddp_model.finish_gradient_synchronization()
>
> # 2. 兼容 2025 版细分钩子 (若你的 starter repo 保留了以下函数名)
> get_ddp_individual_parameters = get_ddp
> ddp_individual_parameters_on_after_backward = ddp_on_after_backward
>
> def get_ddp_bucketed(module: torch.nn.Module, bucket_size_mb: float) -> torch.nn.Module:
>     from cs336_systems.ddp import DDPBucketed
>     return DDPBucketed(module, bucket_size_mb=bucket_size_mb)
>
> def ddp_bucketed_on_after_backward(ddp_model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> None:
>     ddp_model.finish_gradient_synchronization()
>
> def ddp_bucketed_on_train_batch_start(ddp_model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> None:
>     if hasattr(ddp_model, "reset_buckets"):
>         ddp_model.reset_buckets()
> ```
>
> **状态追踪与基准加速比核验（以 `test_ddp.py` 中 `ToyModel` + `bucket_size_mb=0.0016` 为例）**：
> - `ToyModel` 可训练参数按正向顺序为 `fc1.weight`（`10×10` FP32 = `400 B`）、`fc2.fc.weight`（`50×10` = `2,000 B`）、`fc3.weight`（`5×50` = `1,000 B`），而 `fc2.fc.bias` 与 `no_grad_fixed_param` 的 `requires_grad=False` 被自动排除。
> - `0.0016 MiB` 折合桶上限 `1,677.7 Bytes`。逆序遍历 `[fc3.weight (1000B), fc2.fc.weight (2000B), fc1.weight (400B)]` 时：`Bucket 0` 先装入 `fc3.weight`（`1000B`），尝试装入 `fc2.fc.weight` 时 `1000 + 2000 > 1677.7` 触发封桶；`Bucket 1` 装入 `fc2.fc.weight`（`2000B` 单独超限自成一桶），尝试装 `fc1.weight` 时 `2000 + 400 > 1677.7` 再次封桶；`Bucket 2` 装入 `fc1.weight`（`400B`）。
> - 反向传播时 `fc3.weight` 最先算完，`Bucket 0` 计数 `1 == 1` 当场异步发出 `all_reduce`，与 `fc2`、`fc1` 的反向矩阵乘重叠！在 2×H100（`xl`）实测中，异步重叠将单步总耗时从 Naive DDP 的 `362 ms` / Flat DDP 的 `345 ms` 压低至 **`306 ms`**（几乎把 `85%+` 的通信时间彻底藏进反向计算阴影中）；在 `node3` 2×RTX 3090（`large`）上同样从 `615 ms` 降至 **`435 ms`**，提速近 **`30%`**！

---

### 2.4 自测、参考解答与本章小结

### 自测

假设你在实现 `DDPBucketed` 时不小心漏写了 `reversed(trainable)`，而是直接按**正向顺序** `[Embedding, Block_0, Block_1, ..., Block_31, LM_Head]` 将模型参数划分为 16 个 `25 MB` 的梯度桶，但其余钩子计数与 `async_op=True` 代码完全正确：
1. `uv run pytest tests/test_ddp.py` 的数值等价性断言（`torch.allclose`）会挂掉还是通过？为什么？
2. 打开 Nsight Systems 观察 `CUDA HW` 轨迹时，第一个梯度桶（`Bucket 0`）与最后一个梯度桶（`Bucket 15`）会在反向传播的什么时刻才启动 `ncclDevKernel_AllReduce`？此时的通信计算重叠率退化成了什么水平？

### 参考解答

1. **单元测试依然会 100% 绿灯通过**：因为每个可训练参数最终依然在 `loss.backward()` 结束前触发了一次 `post_accumulate_grad_hook`，所有 16 个桶的就绪计数器最终都会凑满并发起 `all_reduce`，在 `finish_gradient_synchronization()` 中同样完成了正确的求和与除以 `world_size`，数值结果毫发无损——这也解释了为什么这种严重性能 Bug 绝不可能仅靠单元测试发现，必须通过 Nsight Systems 抓轨检验！
2. **通信重叠几乎彻底失效，退化为接近 Flat DDP 的串行等待**：
   - `Bucket 15` 里虽然装着最先算出梯度的 `LM_Head` 和 `Block_31` 后半段参数，但它的桶头可能混入了 `Block_30` 的第一个参数，只能等 `Block_30` 算完才发车；更致命的是，`Bucket 0` 里同时装着 `Block_0` 和最底层的 `Embedding.weight`，而中间每一个桶的“最后一块拼图”都是该桶中最靠近输入层的那个参数。如果桶尺寸较大（例如分成 2–3 个大桶），第一个桶必须等到整场 `loss.backward()` 推到底层 `Embedding` 的最后一刻才凑齐就绪计数！
   - 在 `nsys` 轨迹上你会看到：在反向传播的前半程 NCCL 流一片死寂，大量桶挤在反向传播接近尾声时才扎堆发射，绝大多数通信被迫溢出到 `finish_gradient_synchronization()` 的阻塞等待区。**诊断方法**：在钩子发起 `dist.all_reduce` 处套一层 `torch.cuda.nvtx.range_push(f"launch_bucket_{b_idx}")`，若发现 `launch_bucket_0` 出现在反向末尾而非开头，即可一秒定位顺序写反！

### 本章小结

- **DDP 适用边界与三级优化闭环**：当单卡显存足以装下完整模型参数、梯度、优化器状态与至少 `micro_batch_size=1` 的激活值时，DDP 是工程侵入性最低的水平扩展武器。从 **逐参数阻塞（Naive）** $\to$ **全量压平合并（Flat，消除 $K \alpha$ 启动延迟）** $\to$ **逆序分桶异步钩子（Bucketed Overlap，同时消除启动延迟并将 $2\frac{N-1}{N}\frac{S}{W}$ 带宽时间隐藏进反向 GEMM）**，构成了工业界 PyTorch `DistributedDataParallel` 的完整内核。
- **DDP 的阿喀琉斯之踵**：无论通信重叠得多么完美，DDP 中**每张显卡依然100% 重复存储着一模一样的模型参数、梯度与庞大的 AdamW 优化器状态**。要打破单卡 24GB / 80GB 的静态显存天花板，我们必须向“状态冗余”开刀——进入下一章的 **ZeRO 分片体系**。

---

## 三、优化器状态分片（ZeRO-1 简化版）：打破 16 字节静态显存冗余（Section 6）

### 3.1 静态显存账本拆解与 ZeRO 三阶段（$P_{\text{os}} \to P_{\text{os}+g} \to P_{\text{os}+g+p}$）全景

为什么训练一个参数量为 $\Psi$ 的大模型，吃掉显存最多的既不是权重也不是梯度，而是平时默默无闻的 **`AdamW` 优化器**？

让我们把两种常见训练精度配置下的单参数静态显存账本彻底算清：
1. **现代工业界标准混合精度（BF16/FP16 计算 + FP32 Master Weights 的 AdamW，对应原论文 ZeRO 图例）**：
   - 前向/反向计算用半精度参数副本：$2\text{ Bytes}$；
   - 反向传播产出的半精度梯度副本：$2\text{ Bytes}$；
   - 优化器状态区（共 $K = 12\text{ Bytes}$，独占 **75%**！）：包含防下溢的 `FP32` 主权重（$4\text{ Bytes}$）、`FP32` 一阶动量 $m_t$（$4\text{ Bytes}$）与 `FP32` 二阶方差估计 $v_t$（$4\text{ Bytes}$）。合计 **$2 + 2 + 12 = 16\text{ Bytes}/\text{param}$**！
2. **本作业 Section 6 默认纯 FP32 训练配置（与 Assignment 1 手写 `AdamW` 直接对接）**：
   - `FP32` 模型参数本身即为主权重：$4\text{ Bytes}$；
   - `FP32` 参数梯度：$4\text{ Bytes}$；
   - `AdamW` 优化器内部惰性分配的 `FP32` 一阶矩 `m`（$4\text{ Bytes}$）与二阶矩 `v`（$4\text{ Bytes}$）：共 $8\text{ Bytes}$（占静态总量的 **50%**）。合计同样高达 **$4 + 4 + 8 = 16\text{ Bytes}/\text{param}$**！

微软 DeepSpeed 团队（Rajbhandari et al., 2020）提出的 **ZeRO（Zero Redundancy Optimizer，零冗余优化器）** 洞察到一个极其朴素的事实：既然在 DDP 中所有 $N_d$ 张卡每一步算出的全局梯度完全一样、更新出的新参数也完全一样，**为什么还要让每张卡各自花 8–12 字节去重复算同一道加法题？让每张卡只当 $1/N_d$ 参数的“专属管家”不就行了吗！**

![ZeRO三阶段逐步消除优化器状态、梯度与参数冗余的7.5B模型显存对比图](assets/A2-03-分布式DDP_ZeRO_FSDP/zero_three_stages_memory_reduction.png)

来源时间：[00:14:40–00:16:15](https://www.bilibili.com/video/BV1VNNwzxEqF?p=1&t=880) — 读图要点：以混合精度训练 $\Psi = 7.5\text{B}$ 模型在 $N_d = 64$ 卡集群上为例，Baseline（标准 DDP）每卡需独占 $(2+2+12)\Psi = 120\text{ GB}$；**ZeRO-1（$P_{\text{os}}$）**仅将灰色的 12 字节优化器状态均分 64 份，单卡显存瞬间从 `120 GB` 暴跌至 $2\Psi + 2\Psi + \frac{12\Psi}{64} = 31.4\text{ GB}$；**ZeRO-2（$P_{\text{os}+g}$）**连绿色梯度一并切分降至 `16.6 GB`；**ZeRO-3（$P_{\text{os}+g+p}$，即下一章 FSDP）**将蓝色参数也彻底切片，单卡静态显存压至惊人的 `1.9 GB`。

---

### 3.2 Problem (`optimizer_state_sharding`)：手写 `ShardedOptimizer` 容器实战（15 分）

#### 1. 容器运作机制与 `super().__init__` 隐式回调陷阱深度拆解

官方 PDF 第 37 页要求我们实现一个通用的优化器状态分片包装器 `ShardedOptimizer(params, optimizer_cls, **kwargs)`（分值高达 **15 分**！），它继承自 `torch.optim.Optimizer`，能够包装任意底层优化器类（如 `torch.optim.AdamW` 或你在 Assignment 1 手写的 `AdamW`），并在每次 `step()` 后通过 `dist.broadcast` 将各 Rank 负责更新的那 $1/\text{world\_size}$ 参数分片广播同步给全网：

![ShardedOptimizer参数归属账本登记、轮询分片与step后Broadcast同步代码](assets/A2-03-分布式DDP_ZeRO_FSDP/sharded_optimizer_ledger_and_broadcast.png)

来源时间：[00:09:24–00:15:25](https://www.bilibili.com/video/BV1etw8zYE2e?p=1&t=564) — 读图要点：第 23–42 行的 `add_param_group` 为新进参数登记 `self.param_to_rank[param] = owner_rank` 归属账本，并筛选出属于当前 `rank` 的 `my_shared_params` 送入底层优化器；第 44–50 行的 `step()` 在底层局部优化器更新完毕后，遍历账本由各 `owner_rank` 调用 `dist.broadcast(param.data, src=owner_rank)` 将最新权重刷回全局（**务必阅读下方针对截图中第 19 行空列表初始化报错的勘误修正！**）。

要在 `uv run pytest tests/test_sharded_optimizer.py` 及各种极端边界用例下做到无懈可击，必须攻克以下**三大系统级陷阱**：

1. **陷阱一：`super().__init__(params, defaults)` 内部会自动回调子类的 `self.add_param_group()`！**
   去翻看 PyTorch 官方 `torch.optim.Optimizer.__init__` 的源码，你会发现它在构造函数末尾写了：
   ```python
   for param_group in param_groups:
       self.add_param_group(param_group)
   ```
   根据 Python 面向对象多态分派规则，基类 `__init__` 里的 `self.add_param_group(...)` **调用的直接就是你子类重写的 `ShardedOptimizer.add_param_group`！**
   如果你习惯性地把 `super().__init__(params, defaults)` 写在子类 `__init__` 的第一行，然后再初始化 `self.rank`、`self.param_to_rank = {}`、`self.local_optimizer = None`，那么在 `super().__init__` 执行中途就会当场抛出 `AttributeError: 'ShardedOptimizer' object has no attribute 'param_to_rank'`！**所有分片账本属性必须在调用 `super().__init__` 之前初始化完毕！**
2. **陷阱二（原片第 19 行重要勘误！）：严禁在 `__init__` 中预先调用 `optimizer_cls([], **kwargs)`，且动态 `add_param_group` 严禁推倒重建底层优化器！**
   - **空列表报错勘误**：原片截图第 19 行写了 `self.inner_optimizer = optimizer_cls([], **kwargs)` 试图先建一个空壳优化器。然而在 PyTorch 中，调用 `torch.optim.AdamW([], lr=0.1)` 会**立即抛出 `ValueError: optimizer got an empty parameter list`**！（甚至当模型只有 2 个参数而 `world_size = 4` 时，Rank 2 和 Rank 3 分到的本地参数列表天生就是空的 `[]`！）
   - **推倒重建丢失动量陷阱**：有些开源参考代码为了绕开空列表，在每次 `add_param_group` 时重新调用 `self.local_optimizer = self.optimizer_cls(local_groups, **kwargs)`。这在训练中途**动态解冻新层调用 `add_param_group`**（官方题面显式指出的核心场景！）时会导致灾难——**之前已经训练了数千步的老参数的 Adam 动量状态 `exp_avg` / `exp_avg_sq` 会随着旧 `local_optimizer` 被覆盖而瞬间清零丢失**！
   - **优雅工业级解法**：初始设 `self.local_optimizer = None`。在 `add_param_group` 筛选出当前 Rank 负责的非空 `local_params` 后：若 `self.local_optimizer is None`，首次实例化 `self.optimizer_cls([local_group], **self.optimizer_kwargs)`；若已存在，则增量调用 `self.local_optimizer.add_param_group(local_group)` 完美保留历史动量！若某 Rank 暂未分到任何参数，`self.local_optimizer` 保持 `None`，在 `step()` 中跳过本地 `step()` 仅参与 `dist.broadcast` 接收即可！
3. **陷阱三：按参数张量个数轮询（Round-Robin）vs 按参数元素量贪心负载均衡（Greedy by `numel`）**：
   Transformer 中不同参数张量的体积相差数万倍——一个词表 `Embedding` 权重有 `2,560 万`元素（`100 MB`），而紧随其后的 `RMSNorm` 权重只有 `2,560` 个元素（`10 KB`）。若简单按 `idx % world_size` 轮询，在 2 卡训练时容易出现“偶数号全是巨无霸权重矩阵、奇数号全是袖珍 Norm/Bias”的严重显存偏斜。维护一个长度为 `world_size` 的累计元素账本 `self.rank_numels = [0] * world_size`，每次将新参数指派给**当前累计负载最小的 Rank** `owner = min(range(world_size), key=lambda r: self.rank_numels[r])`（由于各卡遍历参数顺序确定一致，`min` 在平局时恒取最小索引，所有卡算出的归属表 `100%` 严格一致，无需任何跨卡协商！），即可实现近乎完美的 $1/\text{world\_size}$ 显存均摊！

#### 2. `adapters.py` 接线契约与集群验收命令

- **官方钩子位置**：`tests/adapters.py` 中的 `get_sharded_optimizer(params, optimizer_cls, **kwargs) -> torch.optim.Optimizer`。
- **单测验收命令**（建议连跑 5 次覆盖 `ToyModel` 与 `ToyModelWithTiedWeights`）：

```bash
for i in {1..5}; do uv run pytest tests/test_sharded_optimizer.py || break; done
```

> [!warning] 高频踩坑自检清单（写 `ShardedOptimizer` 前必核对！）
> 1. **`params` 既可能是 `Parameter` 生成器，也可能是 `list[dict]` 参数组列表**：切勿在传给 `super().__init__(params, defaults)` 之前自己用 `list(params)` 遍历消费并搞混字典结构——直接把标准化与去重校验交给 `super().add_param_group(param_group)`，然后直接读取标准化后的 `self.param_groups[-1]["params"]` 即可通吃两种输入格式！
> 2. **共享权重（Tied Weights）跨组或同组重复登记**：对每个参数 `p` 先检查 `if p not in self.param_to_rank:`，确保同一 `Parameter` 对象只分配一次 `owner_rank`，且在 `step()` 后按 `self.param_to_rank.items()` 遍历广播，每个唯一参数只广播一次。
> 3. **转发分组专属超参（如不同层不同 `lr` 或 `weight_decay=0.0`）**：构造 `local_group` 时，必须完整拷贝 `stored_group` 中除 `"params"` 以外的所有超参键值 `{k: v for k, v in stored_group.items() if k != "params"}`，否则分组学习率与免权重衰减配置会失效。
> 4. **`zero_grad` 行为对齐**：`ShardedOptimizer` 继承自 `Optimizer` 且 `self.param_groups` 保存了全量参数，因此直接复用基类的 `zero_grad(set_to_none=True)` 即可一键清空当前卡上**所有**参数的梯度（不仅是本地负责的那 $1/N$ 分片，防止非本卡负责参数的旧梯度在下一轮 `loss.backward()` 中残留累加！）。

#### 3. 防剧透分步提示与完整参考实现

> [!tip]- 卡壳点我：`ShardedOptimizer` 三大方法实现步骤提示（不含完整代码）
> 1. **`__init__(self, params, optimizer_cls, **kwargs)`**：先查询 `dist.is_initialized()` 设置 `self.rank` 与 `self.world_size`，保存 `self.optimizer_cls = optimizer_cls` 与 `self.optimizer_kwargs = dict(kwargs)`，初始化 `self.param_to_rank = {}`、`self.rank_numels = [0] * self.world_size` 与 `self.local_optimizer = None`；**最后一行**调用 `super().__init__(params, defaults=dict(kwargs))`。
> 2. **`add_param_group(self, param_group)`**：先调 `super().add_param_group(param_group)`，取出刚规范化入库的 `group = self.param_groups[-1]`。遍历 `group["params"]` 用贪心最小负载分配 `owner_rank`，收集 `owner_rank == self.rank` 的参数构成 `local_params`。若 `local_params` 非空，按 `self.local_optimizer is None` 分支首次创建或增量 `add_param_group`。
> 3. **`step(self, closure=None, **kwargs)`**：加 `@torch.no_grad()` 装饰器；若 `closure is not None`，在 `with torch.enable_grad(): loss = closure()` 下求值；若 `self.local_optimizer is not None`，执行 `self.local_optimizer.step(**kwargs)`；最后若 `world_size > 1`，遍历 `self.param_to_rank.items()` 依次调用 `dist.broadcast(p.data, src=owner_rank)`（也可用 `async_op=True` 批量发出后统一 `wait()` 加速小参数广播！），返回 `loss`。

> [!example]- 对照点我：`ShardedOptimizer` 完整工业级参考实现、`adapters.py` 接线与贪心分片状态追踪
> ```python
> # 文件路径建议：cs336_systems/sharded_optimizer.py
> from __future__ import annotations
> from typing import Any, Iterable, Type
> import torch
> import torch.distributed as dist
> import torch.nn as nn
> from torch.optim import Optimizer
>
>
> class ShardedOptimizer(Optimizer):
>     """Section 6 优化器状态分片容器（支持贪心显存均衡、动态解冻层与任意底层 Optimizer）。"""
>
>     def __init__(
>         self,
>         params: Iterable[Any],
>         optimizer_cls: Type[Optimizer],
>         **kwargs: Any,
>     ):
>         self.is_dist = dist.is_available() and dist.is_initialized()
>         self.rank = dist.get_rank() if self.is_dist else 0
>         self.world_size = dist.get_world_size() if self.is_dist else 1
>
>         self.optimizer_cls = optimizer_cls
>         self.optimizer_kwargs = dict(kwargs)
>
>         # ⚠️ 必须在 super().__init__ 之前初始化！因为基类构造器会立即回调 self.add_param_group
>         self.param_to_rank: dict[nn.Parameter, int] = {}
>         self.rank_numels: list[int] = [0] * self.world_size
>         self.local_optimizer: Optimizer | None = None
>
>         super().__init__(params, defaults=dict(kwargs))
>
>     def add_param_group(self, param_group: dict[str, Any]) -> None:
>         # 1. 交由基类完成 params 迭代器转列表、类型检查及默认超参注入
>         super().add_param_group(param_group)
>         stored_group = self.param_groups[-1]
>
>         # 2. 确定性贪心负载均衡：每次将新唯一参数指派给当前累计元素最少的 Rank
>         local_params: list[nn.Parameter] = []
>         for p in stored_group["params"]:
>             if p not in self.param_to_rank:
>                 owner = min(range(self.world_size), key=lambda r: self.rank_numels[r])
>                 self.param_to_rank[p] = owner
>                 self.rank_numels[owner] += p.numel()
>             if self.param_to_rank[p] == self.rank:
>                 local_params.append(p)
>
>         # 3. 仅当本 Rank 分到至少 1 个参数时才初始化或增量扩展底层优化器，保留历史动量状态
>         if local_params:
>             local_group = {k: v for k, v in stored_group.items() if k != "params"}
>             local_group["params"] = local_params
>             if self.local_optimizer is None:
>                 self.local_optimizer = self.optimizer_cls(
>                     [local_group], **self.optimizer_kwargs
>                 )
>             else:
>                 self.local_optimizer.add_param_group(local_group)
>
>     @torch.no_grad()
>     def step(self, closure=None, **kwargs: Any):
>         loss = None
>         if closure is not None:
>             with torch.enable_grad():
>                 loss = closure()
>
>         # 1. 各 Rank 仅更新自己负责的参数分片（仅为此分片惰性分配 Adam m/v 状态！）
>         if self.local_optimizer is not None:
>             self.local_optimizer.step(**kwargs)
>
>         # 2. 异步批量广播各 Rank 更新后的参数分片，对齐全局模型权重
>         if self.is_dist and self.world_size > 1:
>             works = [
>                 dist.broadcast(p.data, src=owner_rank, async_op=True)
>                 for p, owner_rank in self.param_to_rank.items()
>             ]
>             for w in works:
>                 w.wait()
>
>         return loss
> ```
>
> **`tests/adapters.py` 对应钩子接线代码**：
>
> ```python
> def get_sharded_optimizer(
>     params, optimizer_cls: Type[torch.optim.Optimizer], **kwargs
> ) -> torch.optim.Optimizer:
>     from cs336_systems.sharded_optimizer import ShardedOptimizer
>     return ShardedOptimizer(params, optimizer_cls, **kwargs)
> ```
>
> **贪心分片状态追踪（以 `ToyModelWithTiedWeights` 在 `world_size = 2` 下为例）**：
> - `ToyModelWithTiedWeights` 去重后的唯一参数依次为：`fc1.weight`（`100` 元素）、`fc2.weight`（`500` 元素，与 `fc4.weight` 绑定共享）、`fc3.weight`（`500` 元素）、`fc5.weight`（`250` 元素），总计 `1,350` 个元素。
> - 贪心指派轨迹：
>   1. `fc1`（100）：`rank_numels=[0, 0]` 平局取最小索引 $\to$ **Rank 0**，账本变为 `[100, 0]`；
>   2. `fc2`（500）：`0 < 100` $\to$ **Rank 1**，账本变为 `[100, 500]`；
>   3. `fc3`（500）：`100 < 500` $\to$ **Rank 0**，账本变为 `[600, 500]`；
>   4. `fc5`（250）：`500 < 600` $\to$ **Rank 1**，账本变为 **`[600, 750]`**！（若按简单奇偶轮询 `idx % 2`，Rank 0 会分到 `100+500=600`，Rank 1 分到 `500+250=750`；而在真实大模型 `[Emb(25.6M), Norm(2.5K), Q(6.5M), Norm(2.5K)]` 排列下，奇偶轮询会让 Rank 0 背负 `32.1M`、Rank 1 仅 `5K` 相差 **6400 倍**，而贪心算法则精准均摊为 `[25.6M, 6.5M]`！）

---

### 3.3 Problem (`optimizer_state_sharding_accounting`)：三时刻显存精算与原论文 ZeRO Stage-1 深度对比（5 分）

#### 1. 三大关键观测点显存账本与通信量本质差异分析

官方 PDF 第 38 页要求我们对 `1 node × 2 GPUs` 下训练 `xl` 模型（$\Psi \approx 3.407 \times 10^9$，实验室 `2×3090` 可同步实测 `large` 模型 $\Psi \approx 0.969 \times 10^9$ 并对照验证比例规律）回答三个直击灵魂的系统问题：

1. **子问题 (a) 三时刻峰值显存拆解**：分别在 **① 模型初始化完成后（After model initialization）**、**② 反向传播刚结束、`optimizer.step()` 执行前（Directly before optimizer step）**、**③ `optimizer.step()` 执行完毕后（Directly after optimizer step）** 报告开启与关闭 `ShardedOptimizer` 的峰值显存（使用 `torch.cuda.max_memory_allocated()`，在进入下一阶段前可调用 `torch.cuda.reset_peak_memory_stats()` 分段观测稳态驻留与瞬时峰值）。
   - **关键破题线索**：为什么在**第 1 步迭代执行 `optimizer.step()` 之前**（即时刻 ① 和第 1 步的时刻 ②），开启和关闭 `ShardedOptimizer` 的显存竟然**一模一样**？因为 PyTorch（以及我们在 `A1-03` 手写的）`AdamW` 采用**惰性状态分配（Lazy State Initialization）**——只有第一次真正进入 `optimizer.step()` 时，才会为参数分配一阶矩 `m` 和二阶矩 `v`！一旦跨过第 1 次 `step()` 进入时刻 ③（及后续第 2 步的时刻 ②），优化器状态显存立刻减半（$N=2$）或降为 $1/N$！
2. **子问题 (b) 迭代速度影响**：对比开启与关闭 `ShardedOptimizer` 的单步迭代时间。
   - **破题两面性**：一方面，本卡 `AdamW.step()` 逐元素更新内核只需遍历 $1/N$ 的参数（优化器计算快了 $N$ 倍！）；但另一方面，我们在 `step()` 末尾新增了一轮**全模型参数的阻塞式 `dist.broadcast` 同步**，这笔额外通信开销在 NVLink 与 PCIe 上孰轻孰重？
3. **子问题 (c) 本实现与原论文 ZeRO Stage-1（$P_{\text{os}}$）的本质差异（必考高频面试题！）**：

![原论文ZeRO_Stage-1采用Reduce-Scatter加All-Gather实现零额外通信成本对比表](assets/A2-03-分布式DDP_ZeRO_FSDP/zero1_vs_naive_ddp_comm_comparison.png)

来源时间：[00:18:02–00:19:15](https://www.bilibili.com/video/BV1VNNwzxEqF?p=1&t=1082) — 读图要点：对比表清晰揭示了原版 ZeRO Stage-1 被称为“带宽受限区免费午餐（free lunch）”的奥秘——标准 DDP 执行 1 次 `All-Reduce`（通信量 $2 \times \#\text{params}$），而原版 ZeRO-1 在反向传播中**只做 1 次 `Reduce-Scatter`**（通信量 $1 \times \#\text{params}$），本地更新后再做 **1 次 `All-Gather`**（通信量 $1 \times \#\text{params}$），总通信量恒为 $2 \times \#\text{params}$，与标准 DDP 分毫不差！

让我们用严格代数公式对比**本作业简化版（DDP + `ShardedOptimizer`）**与**原论文 ZeRO-1（Rajbhandari et al. $P_{\text{os}}$）**的通信体积（记全模型参数字节数为 $S_p$，梯度字节数为 $S_g = S_p$）：
- **原论文 ZeRO Stage-1（$P_{\text{os}}$）**：
  - 反向传播：既然每个 Rank $r$ 只需要更新自己负责的那 $1/N$ 参数分片，它根本不需要知道其余 $\frac{N-1}{N}$ 参数的全局梯度！因此反向阶段用 **`Reduce-Scatter`** 替代 DDP 的 `All-Reduce`，单卡发送数据量仅为 $\frac{N-1}{N} S_p$；
  - 优化器步后：各 Rank 用 **`All-Gather`** 收集全网更新好的参数分片，单卡发送数据量同样为 $\frac{N-1}{N} S_p$；
  - **单步总通信量**：$\frac{N-1}{N} S_p + \frac{N-1}{N} S_p = 2 \frac{N-1}{N} S_p$ —— **与不切分优化器的标准 DDP 完全相等（0% 额外通信开销）**！且梯度归约后非本卡负责的 $\frac{N-1}{N}$ 梯度块在 `step()` 前即可提前释放。
- **本作业简化版（Section 5 DDP + Section 6 `ShardedOptimizer`）**：
  - 反向传播：外层 `DDP` 依然老老实实对全模型梯度做了一整次 **`All-Reduce`**，单卡发送 $2 \frac{N-1}{N} S_p$（其中 $\frac{N-1}{N}$ 的梯度算完后在本卡 `local_optimizer.step()` 中根本没用上，白传了一趟 `All-Gather`！）；
  - 优化器步后：`ShardedOptimizer.step()` 又通过 $N$ 轮 `dist.broadcast`（在环形或树形广播下，每个 Rank 把自己的 $S_p / N$ 分片发给其余 $N-1$ 卡，等效于一次 `All-Gather` 或一对多广播，额外产生 $\frac{N-1}{N} S_p$ 至 $S_p$ 的发送量）；
  - **单步总通信量**：达到 $3 \frac{N-1}{N} S_p$（$N$ 较大时约为 **$3 S_p$，比原论文 ZeRO-1 多出了 50% 的冗余通信量**），且在 `step()` 前每张卡仍需驻留完整的 $S_p$ 梯度张量！

> [!warning] 显存剖析脚本踩坑提醒
> 测量“Directly after optimizer step”与稳态训练显存时，务必区分**当前活跃分配显存 `torch.cuda.memory_allocated()`** 与**历史峰值显存 `torch.cuda.max_memory_allocated()`**：前向激活值在反向传播期间占出峰值后已被释放，但 `max_memory_allocated()` 若不调用 `torch.cuda.reset_peak_memory_stats()` 重置，会一直卡在包含激活值的前向/反向最高水位线上，掩盖优化器状态分配带来的增量变化！建议在三个检查点同时打印 `allocated`（当前静态驻留）与分段 `max_allocated`（阶段峰值）。

#### 2. 防剧透分步提示与完整书面答案对照

> [!tip]- 卡壳点我：三时刻显存剖析脚本插桩位置提示（不含完整答案）
> 1. **检查点 ①（模型初始化后）**：`ddp_model = DDP(model.to(device))` 完成后同步并记录 `mem_init = torch.cuda.max_memory_allocated()`。
> 2. **预跑 1 步热身（可选但强烈建议对比 Step 1 vs Step 2）**：在第 1 步 `loss.backward(); ddp_model.finish_gradient_synchronization()` 后记录首次 `step` 前峰值；执行 `optimizer.step()`（此时 `AdamW` 首次惰性分配 `m, v`！）后记录 `step` 后显存；再进入第 2 步，你就能清晰看到稳态下 `m, v` 常驻显存的精确差值！

> [!example]- 对照点我：`Problem (optimizer_state_sharding_accounting)` (a)(b)(c) 标准精算数据与书面答案
> **1. 子问题 (a) 三时刻显存精算拆解（以 `1 node × 2 GPUs` 纯 FP32 训练 `xl` 模型 $\Psi = 3.407\text{B}, B_{\text{global}}=4, S=512$ 为基准，括号内附实验室 `node3` 2×RTX 3090 跑 `large` 模型 $\Psi = 0.969\text{B}$ 实测值）**：
>
> | 观测时刻 | 未分片标准 DDP (`xl` / `large`) | 开启 `ShardedOptimizer` $N=2$ (`xl` / `large`) | 显存组分精确构成拆解（设参数字节 $M_p = 4\Psi$） |
> | :--- | :---: | :---: | :--- |
> | **① 模型初始化后** | `12.69 GiB` (`3.61 GiB`) | `12.69 GiB` (`3.61 GiB`) | 仅含 1 份 FP32 模型权重 $M_p$（AdamW 状态惰性未分配，两者完全一致） |
> | **② 第 1 步 `step()` 前峰值** | `29.2 GiB` (`8.95 GiB`) | `29.2 GiB` (`8.95 GiB`) | 权重 $M_p$ + 梯度 $M_p$（共 `25.38 GiB`）+ 反向途中的未释放激活残差 |
> | **③ `step()` 完成后稳态驻留** | **`50.77 GiB`** (`14.44 GiB`) | **`38.08 GiB`** (`10.83 GiB`) | 未分片：$M_p(\text{权重}) + M_p(\text{梯度}) + 2M_p(m, v) = 4M_p$；<br>分片后（$N=2$）：$M_p + M_p + \frac{2M_p}{2} = 3M_p$，**精准省下整整 $1M_p = 12.69\text{ GiB}$（`large` 上省 `3.61 GiB`，静态驻留直降 25%，优化器状态直降 50%）**！（注：进入第 2 步起，时刻 ② 的峰值同步下降 `12.69 GiB`！） |
>
> - **(a) 2–3 句标准书面回答**：在 `1 node × 2 GPUs`（FP32 `xl` 模型，权重约 `12.7 GiB`）配置下，初始化后两种设置均仅占用 `12.7 GiB` 参数显存；在首次 `optimizer.step()` 完成后（及后续稳态迭代中），未分片 DDP 的驻留显存飙升至约 `50.8 GiB`（参数 `12.7 GiB` + 梯度 `12.7 GiB` + AdamW 一阶与二阶矩 `25.4 GiB`，稳态步中叠加激活峰值约 `54.6 GiB`），而开启优化器状态分片后稳态驻留降至 `38.1 GiB`（峰值约 `41.9 GiB`）。节省的 `12.7 GiB` 严格对齐预期，因为双卡分片将每卡负责维护的 AdamW 动量状态（原本占静态显存一半的 $2 \times 4\Psi = 25.4\text{ GiB}$）精确削减了 $50\%$。
> - **(b) 2–3 句迭代速度标准书面回答**：开启本节简化版 `ShardedOptimizer` 后，单步迭代耗时相较标准重叠 DDP 略有上升（例如在 2×H100 NVLink 上 `xl` 从 `306 ms` 增至约 `332 ms`，慢约 `8.5%`；在 `node3` 2×RTX 3090 PCIe 上 `large` 从 `435 ms` 增至约 `520 ms`，慢约 `19.5%`）。这是因为虽然本地 `AdamW.step()` 的逐元素计算耗时减半，但在 `step()` 末尾新增了全模型权重（`12.7 GiB` / `3.61 GiB`）的阻塞式 `dist.broadcast` 同步，且该通信无法与前向或反向矩阵乘重叠。
> - **(c) 2–3 句与原论文 ZeRO Stage-1 差异标准书面回答**：本作业实现通过“DDP 全量梯度 `All-Reduce`（通信量 $2\frac{N-1}{N}\Psi$）+ 优化器步后逐参数 `Broadcast`（额外通信量 $\ge \frac{N-1}{N}\Psi$）”同步状态，单步总通信量高达约 $3\frac{N-1}{N}\Psi$（比 DDP 多出 $50\%$），且每张卡在 `step()` 前必须同时保留完整的模型梯度。相比之下，Rajbhandari 等人的原版 ZeRO Stage-1（$P_{\text{os}}$）在反向传播时仅使用 `Reduce-Scatter`（通信量 $\frac{N-1}{N}\Psi$）让每张卡只接收并保留属于自己分片的 $1/N$ 梯度，更新后用 `All-Gather`（通信量 $\frac{N-1}{N}\Psi$）同步参数，不仅总通信量保持 $2\frac{N-1}{N}\Psi$ 与标准 DDP 完全持平，还能提前释放其余 $\frac{N-1}{N}$ 的非本地梯度显存。

---

## 四、【2026 春季新增】全分片数据并行（FSDP / ZeRO-3）：双层滑动窗口限流预取与混合精度通信实战（Section 7）

### 4.1 从 ZeRO-1 迈向 FSDP：全分片按需重聚、跳过轻量 `RMSNorm` 与通信前降精度

在上一章实现优化器状态分片（ZeRO-1）后，单张 GPU 虽然省去了冗余的 AdamW 动量副本，但**每一张卡上依然完整复制着 100% 的模型权重与 100% 的梯度张量**。面对参数量更大的前沿模型（如 8B、70B 乃至 175B），仅一份静态权重本身就会撑爆单卡 HBM。

2026 春季版官方 PDF 全新加入的 **Section 7 Fully-Sharded Data Parallel（FSDP，对应 ZeRO Stage-3 $P_{\text{os}+g+p}$）** 将分片思想推向了极致：**平时每张 GPU 只静态持有每个大权重矩阵的 $1/N_{\text{FSDP}}$ 切片（连同该切片对应的 $1/N_{\text{FSDP}}$ 梯度与 $1/N_{\text{FSDP}}$ 优化器状态）**；只有当计算图前向或反向推进到第 $i$ 层前夕，才在通信流上通过 `All-Gather` 临时拼出该层的完整权重矩阵，算完该层矩阵乘的**同一毫秒立刻释放完整权重（Free-after-use）**，绝不让多层的完整权重同时霸占显存！

![FSDP双CUDA流并发实现计算流前向反向与通信流预取All-Gather重叠](assets/A2-03-分布式DDP_ZeRO_FSDP/fsdp_dual_stream_compute_comm_overlap.png)

来源时间：[00:22:00–00:23:05](https://www.bilibili.com/video/BV1VNNwzxEqF?p=1&t=1320) — 读图要点：图中时间轴清晰展示了 GPU 内部两条独立硬件队列的流水线协同——当上方蓝色 **计算流（GPU Comp. Stream）** 正在全力执行第 0 层前向 `FWD0` 时，下方橙色 **通信流（GPU Comm. Stream）** 已经在后台并行拉取第 1 层的完整权重 `AG1`；只要单层计算时间盖过单层 `All-Gather` 传输时间，权重分片带来的额外通信就能被完美隐藏在关键路径之外。

为了在真实 Transformer 架构上既压榨出极致显存节省、又不让通信延迟拖垮吞吐，官方 PDF 第 38–39 页专门规定了**四条工业级核心设计准则**：

1. **准则一：选择性分片（Selective Sharding —— 仅分片 `Linear` 与 `Embedding`，跳过 `RMSNorm`）**：
   并非所有层都值得切分！在 `xl` 模型中，一个 `Linear` 层权重有 $2560 \times 10240 = 2621\text{ 万}$元素（FP32 达 `100 MiB`），切分收益巨大；而一个 `RMSNorm` 层仅有 $d_{\text{model}} = 2,560$ 个元素（FP32 仅 **`10 KiB`**，全模型 65 个 `RMSNorm` 加起来也不到 `650 KiB`！）。若对 `RMSNorm` 也做 FSDP 分片，前向和反向凭空多出 130 次 `10 KiB` 级别的袖珍 `All-Gather` 和 65 次 `Reduce-Scatter`，省下的显存可以忽略不计，微秒级内核握手延迟却会严重阻塞流水线！因此，**FSDP 仅包装或接管模型内的 `Linear` 与 `Embedding` 层**，其余极轻量层（如 `RMSNorm`）保持全卡复制并在反向结束时做一次异步 `All-Reduce` 即可。
2. **准则二：FP32 主权重分片 + 通信前降级 `compute_dtype`（Cast-before-Communicate）**：
   由于参数在数万步迭代中持续累加微小更新量，**存储在各卡上的主权重分片（Master Weight Shard）及 Assignment 1 `AdamW` 的优化器更新必须保持在 `FP32`**。但当前向/反向矩阵乘开启混合精度（传入 `compute_dtype=torch.bfloat16` 或 `torch.float16`）时，算子实际消费的是 16 位权重——既然算之前总归要降成 16 位，**不如在本地发起 `All-Gather` 之前就先把本卡的 `1/N` FP32 分片 `.to(compute_dtype)`，直接将跨卡网络传输体积砍掉整整一半（省 50% 带宽）**！同理，反向传播算出的局部梯度以 `compute_dtype` 执行 `Reduce-Scatter` 归约后，仅将本卡分到的 $1/N$ 梯度切片升回 `FP32` 交给 `AdamW`。
3. **准则三：双层提前量滑动窗口限流预取（2-Layer Lookahead Sliding-Window Throttling）**：
   如果一进 `FSDP.forward()` 就一口气为全部 32 层发起异步 `All-Gather`，通信流会疯狂把 32 层的完整权重同时塞满显存，瞬间重演未分片 OOM！反之，如果等到第 $i$ 层真正开算才同步调用 `All-Gather`，计算流又会停工空等网络。因此题面精确规定了限流预取节拍：**“仅在当前层往前数两层（第 $i-2$ 层）完成其前向传播之后，才允许启动第 $i$ 层权重的 `All-Gather`”**！

![补充示意图：2026 Section 7 FSDP 双流滑动窗口限流预取与混合精度通信状态机](assets/A2-03-分布式DDP_ZeRO_FSDP/fsdp_sliding_window_prefetch.svg)

对照上方状态机示意图追踪任意时刻显存中同时驻留的完整权重层数：
- `FSDP.forward()` 刚启动时，仅有第 $0$ 层和第 $1$ 层不存在“第 $i-2$ 层前驱”，因此仅预热启动 `AG(L0)` 与 `AG(L1)`（驻留集：`{L0, L1}`）；
- 第 $0$ 层前向算完（`Fwd(L0)` 结束）的同一刻，**先立即释放 `W_full(L0)`**，紧接着异步触发第 $0 + 2 = 2$ 层的 `AG(L2)`（驻留集平滑滑动为：`{L1, L2}`）；
- 第 $k$ 层前向算完时，立即释放 `W_full(Lk)` 并触发 `AG(L_{k+2})`——**无论模型有 32 层还是 128 层，整场前向传播期间显存里同时存在的完整权重张量严格不超过 `2` 层**，既实现了 100% 通信隐藏，又把瞬时缓冲显存死死锁在常数级 $O(1)$！
4. **准则四：与 Assignment 1 手写 `AdamW` 零侵入无缝兼容**：
   当你将子模块的原始全量 `submod.weight` 删除，替换为尺寸仅为 $\lceil \Psi_\ell / N \rceil$ 的一维 `FP32` `nn.Parameter`（如注册为 `submod.weight_shard`）后，外层训练脚本直接调用 `optimizer = AdamW(fsdp_model.parameters(), lr=...)` 时，`AdamW` 看到的天然就是本卡专属的 `FP32` 分片参数集合——**无需修改 `AdamW` 的哪怕一行代码，优化器状态与参数梯度便自动完成了 $1/N$ 全分片**！

---

### 4.2 Problem (`fsdp`)：手写 `FSDP` 全分片容器与防滞留 Autograd 引擎实战（15 分）

#### 1. `adapters.py` 接线契约与攻克 C++ Autograd 显存泄漏的关键架构

- **2026 官方 PDF 推荐公开接口与接线钩子**：
  - `FSDP.__init__(self, module: torch.nn.Module, compute_dtype: torch.dtype | None = None)`
  - `FSDP.forward(self, *inputs, **kwargs)`
  - `FSDP.finish_gradient_synchronization(self)`
  - **`tests/adapters.py` 钩子**：`get_fsdp(module: torch.nn.Module, compute_dtype: torch.dtype | None = None) -> torch.nn.Module`（注：请核对你本地 `tests/adapters.py` 中 `get_fsdp` 的精确形参列表，通常直接透传 `(module, compute_dtype=compute_dtype)` 或 `**kwargs`）。
- **实验室 `node3` 验收命令**（官方显式要求连续运行至少 5 次以捕捉异步流与内存回收竞态条件！）：

```bash
# 本地或集群 CPU/GPU 连续 5 轮稳定性压力单测
for i in {1..5}; do uv run pytest tests/test_fsdp.py || break; done
```

**深水区核心解密：为什么直接用 `register_forward_pre_hook` 给 `submod.weight = w_full` 赋值，再在 `register_forward_hook` 里写 `submod.weight = None`，会导致 FSDP 显存释放彻底失效？！**

这是手写 FSDP 时 `90%` 的同学都会踩进的深坑！让我们追踪底层 C++ 引用计数：
1. 假设你在 `Linear` 层的前向钩子里拼出了完整权重张量 `w_full`，然后直接调用原生的 `y = x @ w_full.T`（或 `F.linear(x, w_full)`）。
2. 为了在反向传播时计算输入梯度 $dx = dy \, W$，PyTorch C++ 自动微分节点 **`MmBackward0` 会在计算图内部偷偷保存一个指向 `w_full` 的强引用指针（Saved Tensor）**！
3. 随后你在 Python 层的 post-forward 钩子里执行 `del w_full` 或 `submod.weight = None`——这仅仅删掉了 Python 字典里的名字，**C++ 计算图里的 `MmBackward0` 依然死死拽着全部 32 层的 `w_full` 不放**，直到反向传播算过该层才会真正释放显存！结果就是前向结束时显存里依然躺着 100% 的完整模型权重，FSDP 退化成了假分片！

**两种工业级根治方案**：
- **方案 A（PyTorch 官方 FSDP1 采用的底层黑科技）**：调用 `w_full.untyped_storage().resize_(0)` 强行抽干底层存储字节，并在反向重聚时再 `resize_(nbytes)` 填回数据；但手写管理裸 `untyped_storage` 极易因视图偏移触发段错误（Segfault）。
- **方案 B（本讲义强烈推荐的零泄漏纯洁架构 —— 自定义 `torch.autograd.Function` 接管 `Linear` 与 `Embedding`）**：
  编写轻量的 `_FSDPLinearAutograd` 与 `_FSDPEmbeddingAutograd`：
  - 在 `forward(ctx, x, master_shard, ...)` 中，等待 `w_full` 就绪并算出输出后，**`ctx.save_for_backward(x)` 只保存输入激活 `x`，绝不保存 `w_full`**！随后立即清空句柄中的 `_full_weight = None` 与 `_gather_buf = None`（此时没有任何 C++ 节点引用 `w_full`，显存 `100%` 当场归还 CUDA 缓存分配器！）并触发第 `layer_idx + 2` 层的异步 `All-Gather`。同时，把 `master_shard` 作为 `apply` 的输入参数挂载进计算图，确保即使第一层输入 `x`（如整数 Token IDs）不需要梯度，Autograd 引擎依然会一路反向回溯到最底层的 `Embedding`！
  - 在 `backward(ctx, grad_out)` 中，按需重新 `All-Gather` 拼出当前层的 `w_full`（并顺带异步预取反向下一层 `layer_idx - 1` 的权重！），算出 `grad_x = grad_out @ w_full` 与局部完整权重梯度 `grad_w_full = grad_out.T @ x` 后，**再次当场释放 `w_full`**，并立即对 `grad_w_full` 发起 `dist.reduce_scatter_tensor(..., async_op=True)`！

> [!warning] 高频踩坑自检清单（决定 `test_fsdp.py` 5 连跑能否零竞态通关的 5 个细节！）
> 1. **异步 `reduce_scatter_tensor` 输入缓冲区的生命周期竞态（Race Condition 头号元凶！）**：当你调用 `work = dist.reduce_scatter_tensor(grad_shard_buf, padded_grad, async_op=True)` 时，函数立即返回，而后台 NCCL 流在未来几毫秒内仍在持续读取输入张量 `padded_grad`！如果 `padded_grad` 只是 `backward` 里的局部变量，函数一退出其引用计数归零，计算流上的 CUDA 缓存分配器会**立刻把 `padded_grad` 所在的显存地址分配给下一层的 `grad_x` 写入新数据**，导致后台正在发包的梯度被随机覆盖污染！**铁律：必须把输入源张量 `padded_grad` 连同 `(work, grad_shard_buf, padded_grad, handle)` 一起存入待同步列表 `self._pending_rs`，直到 `finish_gradient_synchronization()` 中 `work.wait()` 完成后再统一 `.clear()` 释放！**
> 2. **同时兼容 `torch.nn.Linear/Embedding` 与 `cs336_basics` 自定义 `Linear/Embedding`**：Assignment 1 中我们手写的 `cs336_basics.model.Linear` 和 `Embedding` 直接继承自 `nn.Module` 而非 `torch.nn.Linear`！因此识别待分片子模块时，**绝不能只写 `isinstance(m, (nn.Linear, nn.Embedding))`**，必须同时兼容类名匹配 `or m.__class__.__name__ in ("Linear", "Embedding")`（且两者权重属性均为 `m.weight`，其中 `Linear.weight` 形状均为 `(d_out, d_in)`，`Embedding.weight` 形状均为 `(num_embeddings, embedding_dim)`，与 `F.linear` / `F.embedding` 100% 契合！）。
> 3. **参数元素总数不能被 `world_size` 整除时的对齐补零（Padding）**：例如某个测试层形状为 `(5, 5)` 共 `25` 个元素而 `world_size = 2`（或 `250` 元素而 `world_size = 4`）。若不做补齐，`all_gather_into_tensor` 与 `reduce_scatter_tensor` 会因分片长度不均报错。将展平后的一维参数补零至 `shard_numel = math.ceil(orig_numel / world_size)`、`padded_numel = shard_numel * world_size`，重聚后取切片 `buf[:orig_numel].view(orig_shape)`，即可通吃任意形状与任意卡数！
> 4. **共享权重（Tied Weights，如词嵌入与输出头绑定或 `ToyModelWithTiedWeights`）在 FSDP 下的双重陷阱**：
>    - 若两个 `Linear` 层共享同一个 `orig_weight`（`id(orig_w)` 相同），它们必须映射向**同一个 `_FSDPParamHandle` 与同一个 `master_shard`**；
>    - 在反向传播归约完成写入 `master_shard.grad` 时，**必须采用累加（`if grad is None: grad = g else: grad.add_(g)`）而非直接覆盖赋值 `=`**，否则前一层回传的梯度分片会把后一层刚算好的梯度分片彻底冲掉！
> 5. **未分片层（`RMSNorm` 及可选 `Linear.bias`）的初始广播与反向梯度同步**：跳过分片的 `RMSNorm.weight` 依然各自在微批次上求导，切记在 `FSDP.__init__` 中为所有未分片的可训练参数注册 `post_accumulate_grad_hook` 发起异步 `All-Reduce`，并在 `finish_gradient_synchronization()` 中一并等待求均值！

#### 2. 防剧透分步提示与完整参考实现

> [!tip]- 卡壳点我：`FSDP` 三层模块拆分与 `i-2` 滑动窗口实现提示（不含完整代码）
> 1. **分片参数句柄 `_FSDPParamHandle`**：封装单个唯一权重的生命周期——初始化时将 `orig_param` 升为 `FP32` 并从 `rank 0` 广播对齐，展平补零后切出当前卡的 `master_shard = nn.Parameter(local_slice, requires_grad=...)`。提供四个原子方法：
>    - `prefetch_all_gather()`：将 `master_shard.detach().to(comm_dtype)` 作为源，分配 `padded_numel` 大小的 `_gather_buf` 并发起 `dist.all_gather_into_tensor(..., async_op=True)`；
>    - `wait_full_weight()`：若尚未预取则补发，等待 `_gather_work.wait()` 后返回 `_gather_buf[:orig_numel].view(orig_shape)`；
>    - `free_full_weight()`：将 `_full_weight = None`、`_gather_buf = None` 立即腾出显存；
>    - `launch_reduce_scatter(full_grad)`：将 `full_grad` 转为 `comm_dtype` 展平补零得到 `padded_grad`，发起 `dist.reduce_scatter_tensor(grad_shard_buf, padded_grad, op=dist.ReduceOp.SUM, async_op=True)`，将 `(work, grad_shard_buf, padded_grad, self)` 推入根容器队列。
> 2. **子模块接管与 `i-2` 滑动窗口调度**：
>    - 遍历 `self.module.modules()` 找到所有 `Linear` 与 `Embedding`，用 `delattr(submod, "weight")` 卸下完整权重，调用 `submod.register_parameter("weight_shard", handle.master_shard)` 注册本地 FP32 主分片，并将 `submod.forward` 替换为调用 `_FSDPLinearAutograd.apply` 或 `_FSDPEmbeddingAutograd.apply`。
>    - 在 `FSDP.forward()` 入口仅对前两层 `idx in (0, 1)` 调用 `prefetch_all_gather()`；每当第 `layer_idx` 层前向计算完成时，调用 `_on_layer_forward_done(layer_idx)`：释放第 `layer_idx` 层完整权重（注意判断第 `layer_idx + 1` 层是否恰好与其共享同一绑定权重），然后对第 `layer_idx + 2` 层调用 `prefetch_all_gather()`！
> 3. **同步收尾 `finish_gradient_synchronization()`**：等待所有 `reduce_scatter` 句柄完成，将 `grad_shard_buf` 升回 `torch.float32`、除以 `world_size` 后累加进 `handle.master_shard.grad`，同时等待所有未分片参数（如 `RMSNorm`）的 `all_reduce` 句柄并除以 `world_size`。

> [!example]- 对照点我：2026 Section 7 `FSDP` 完整可运行参考实现、`adapters.get_fsdp` 接线与逐层驻留追踪表
> 下面给出完整支持 `compute_dtype` 通信前降精度、严格遵守 `i-2` 触发 `i` 滑动窗口限流（实测任意时刻驻留完整权重恒 $\le 2$ 层）、无缝兼容 Assignment 1 `AdamW`、`cs336_basics` 自定义层与共享权重的工业级 `FSDP` 参考实现：
>
> ```python
> # 文件路径建议：cs336_systems/fsdp.py
> from __future__ import annotations
> import math
> from typing import Any
> import torch
> import torch.distributed as dist
> import torch.nn as nn
> import torch.nn.functional as F
>
>
> class _FSDPParamHandle:
>     """管理单个唯一分片权重的 FP32 主分片、降精度异步 All-Gather 与梯度 Reduce-Scatter。"""
>
>     def __init__(
>         self,
>         orig_param: nn.Parameter,
>         world_size: int,
>         rank: int,
>         compute_dtype: torch.dtype | None,
>         fsdp_root: "FSDP",
>     ):
>         self.orig_shape = orig_param.shape
>         self.orig_numel = orig_param.numel()
>         self.world_size = world_size
>         self.rank = rank
>         self.compute_dtype = compute_dtype
>         self.fsdp_root = fsdp_root
>         self.requires_grad = orig_param.requires_grad
>
>         # 向上取整补齐至 world_size 的整数倍，兼容任意非整除维度
>         self.shard_numel = math.ceil(self.orig_numel / world_size)
>         self.padded_numel = self.shard_numel * world_size
>
>         with torch.no_grad():
>             # 主权重强制升为 FP32，并从 Rank 0 广播确保所有卡切自同一份初始权重
>             full_fp32 = orig_param.detach().to(torch.float32).reshape(-1)
>             if self.fsdp_root.is_dist and self.world_size > 1:
>                 dist.broadcast(full_fp32, src=0)
>             if self.padded_numel > self.orig_numel:
>                 padded = torch.zeros(
>                     self.padded_numel, dtype=torch.float32, device=full_fp32.device
>                 )
>                 padded[: self.orig_numel].copy_(full_fp32)
>             else:
>                 padded = full_fp32
>             start = rank * self.shard_numel
>             local_slice = padded[start : start + self.shard_numel].clone()
>
>         # 注册进子模块的唯一静态参数：FP32 Master Weight Shard，直接对接 Assignment 1 AdamW
>         self.master_shard = nn.Parameter(local_slice, requires_grad=self.requires_grad)
>
>         # 动态通信临时缓存（用完即设为 None 释放显存）
>         self._shard_comm_src: torch.Tensor | None = None
>         self._gather_buf: torch.Tensor | None = None
>         self._gather_work: dist.Work | None = None
>         self._full_weight: torch.Tensor | None = None
>
>     def comm_dtype(self) -> torch.dtype:
>         return self.compute_dtype if self.compute_dtype is not None else torch.float32
>
>     @torch.no_grad()
>     def prefetch_all_gather(self) -> None:
>         """在通信前先降级至 compute_dtype 省一半带宽，并发起异步 All-Gather。"""
>         if self._full_weight is not None or self._gather_work is not None:
>             return
>         target_dtype = self.comm_dtype()
>         self._shard_comm_src = self.master_shard.detach().to(target_dtype).contiguous()
>
>         if not (self.fsdp_root.is_dist and self.world_size > 1):
>             self._full_weight = self._shard_comm_src[: self.orig_numel].view(self.orig_shape)
>             return
>
>         self._gather_buf = torch.empty(
>             self.padded_numel, dtype=target_dtype, device=self._shard_comm_src.device
>         )
>         self._gather_work = dist.all_gather_into_tensor(
>             self._gather_buf, self._shard_comm_src, async_op=True
>         )
>
>     @torch.no_grad()
>     def wait_full_weight(self) -> torch.Tensor:
>         """阻塞当前计算流等待异步预取完成，返回完整形状权重视图。"""
>         if self._full_weight is None:
>             if self._gather_work is None:
>                 self.prefetch_all_gather()
>             if self._gather_work is not None:
>                 self._gather_work.wait()
>                 self._gather_work = None
>             self._shard_comm_src = None
>             assert self._gather_buf is not None
>             self._full_weight = self._gather_buf[: self.orig_numel].view(self.orig_shape)
>         return self._full_weight
>
>     @torch.no_grad()
>     def free_full_weight(self) -> None:
>         """算完当场斩断所有引用，将完整权重缓冲区立即归还显存分配器。"""
>         if self._gather_work is not None:
>             self._gather_work.wait()
>             self._gather_work = None
>         self._shard_comm_src = None
>         self._full_weight = None
>         self._gather_buf = None
>
>     @torch.no_grad()
>     def launch_reduce_scatter(self, full_grad: torch.Tensor) -> None:
>         """对完整局部梯度发起异步 Reduce-Scatter，保留源缓冲区引用防 CUDA 分配器复写竞态。"""
>         if not self.requires_grad:
>             return
>         target_dtype = self.comm_dtype()
>         flat_grad = full_grad.detach().to(target_dtype).reshape(-1)
>         if self.padded_numel > self.orig_numel:
>             padded_grad = torch.zeros(
>                 self.padded_numel, dtype=target_dtype, device=flat_grad.device
>             )
>             padded_grad[: self.orig_numel].copy_(flat_grad)
>         else:
>             padded_grad = flat_grad.contiguous()
>
>         if not (self.fsdp_root.is_dist and self.world_size > 1):
>             g_fp32 = padded_grad.to(torch.float32)
>             if self.master_shard.grad is None:
>                 self.master_shard.grad = g_fp32
>             else:
>                 self.master_shard.grad.add_(g_fp32)
>             return
>
>         grad_shard_buf = torch.empty(
>             self.shard_numel, dtype=target_dtype, device=flat_grad.device
>         )
>         work = dist.reduce_scatter_tensor(
>             grad_shard_buf, padded_grad, op=dist.ReduceOp.SUM, async_op=True
>         )
>         # ⚠️ 必须将 padded_grad 一并暂存直至 work.wait() 完成，严防异步流读取期间显存被复用！
>         self.fsdp_root._pending_rs.append((work, grad_shard_buf, padded_grad, self))
>
>
> class _FSDPLinearAutograd(torch.autograd.Function):
>     """自定义 Linear 前反向图节点：仅保存激活 x，绝不在 Autograd 图中滞留完整权重 w_full。"""
>
>     @staticmethod
>     def forward(
>         ctx,
>         x: torch.Tensor,
>         master_shard: nn.Parameter,
>         bias: torch.Tensor | None,
>         layer_idx: int,
>         fsdp_root: "FSDP",
>     ) -> torch.Tensor:
>         handle = fsdp_root._layer_handles[layer_idx]
>         w_full = handle.wait_full_weight()
>         orig_in_dtype = x.dtype
>         x_comp = x.to(w_full.dtype)
>         b_comp = bias.to(w_full.dtype) if bias is not None else None
>         out = F.linear(x_comp, w_full, b_comp)
>
>         ctx.save_for_backward(
>             x, bias if bias is not None else torch.empty(0, device=x.device)
>         )
>         ctx.has_bias = bias is not None
>         ctx.bias_requires_grad = bool(bias is not None and bias.requires_grad)
>         ctx.layer_idx = layer_idx
>         ctx.fsdp_root = fsdp_root
>         ctx.orig_in_dtype = orig_in_dtype
>
>         # 立即释放当前层完整权重，并按 (i-2 -> i) 规则触发第 layer_idx + 2 层异步预取
>         fsdp_root._on_layer_forward_done(layer_idx)
>         return out
>
>     @staticmethod
>     def backward(ctx, grad_out: torch.Tensor):
>         x, bias_saved = ctx.saved_tensors
>         layer_idx: int = ctx.layer_idx
>         fsdp_root: FSDP = ctx.fsdp_root
>         handle = fsdp_root._layer_handles[layer_idx]
>
>         # 反向重聚当前层完整权重，同时异步预取反向下一层 (layer_idx - 1) 的权重
>         w_full = handle.wait_full_weight()
>         fsdp_root._on_layer_backward_start(layer_idx)
>
>         go_comp = grad_out.to(w_full.dtype)
>         x_comp = x.to(w_full.dtype)
>
>         grad_x = None
>         if ctx.needs_input_grad[0]:
>             grad_x = (go_comp @ w_full).to(ctx.orig_in_dtype)
>
>         if handle.requires_grad:
>             go_2d = go_comp.reshape(-1, go_comp.shape[-1])
>             x_2d = x_comp.reshape(-1, x_comp.shape[-1])
>             grad_w_full = go_2d.t() @ x_2d
>             handle.launch_reduce_scatter(grad_w_full)
>
>         # 矩阵乘一结束立刻释放完整权重显存
>         handle.free_full_weight()
>
>         grad_bias = None
>         if ctx.has_bias and ctx.bias_requires_grad:
>             grad_bias = (
>                 grad_out.to(bias_saved.dtype).reshape(-1, grad_out.shape[-1]).sum(dim=0)
>             )
>
>         return grad_x, None, grad_bias, None, None
>
>
> class _FSDPEmbeddingAutograd(torch.autograd.Function):
>     """自定义 Embedding 前反向图节点：前向查表后即刻释放完整词表矩阵，反向异步归约梯度。"""
>
>     @staticmethod
>     def forward(
>         ctx,
>         input_ids: torch.Tensor,
>         master_shard: nn.Parameter,
>         layer_idx: int,
>         fsdp_root: "FSDP",
>     ) -> torch.Tensor:
>         handle = fsdp_root._layer_handles[layer_idx]
>         w_full = handle.wait_full_weight()
>         out = F.embedding(input_ids, w_full)
>
>         ctx.save_for_backward(input_ids)
>         ctx.layer_idx = layer_idx
>         ctx.fsdp_root = fsdp_root
>
>         fsdp_root._on_layer_forward_done(layer_idx)
>         return out
>
>     @staticmethod
>     def backward(ctx, grad_out: torch.Tensor):
>         (input_ids,) = ctx.saved_tensors
>         layer_idx: int = ctx.layer_idx
>         fsdp_root: FSDP = ctx.fsdp_root
>         handle = fsdp_root._layer_handles[layer_idx]
>
>         w_full = handle.wait_full_weight()
>         fsdp_root._on_layer_backward_start(layer_idx)
>
>         if handle.requires_grad:
>             num_embeddings, embedding_dim = w_full.shape
>             grad_w_full = torch.zeros(
>                 (num_embeddings, embedding_dim),
>                 dtype=w_full.dtype,
>                 device=grad_out.device,
>             )
>             grad_w_full.index_add_(
>                 0,
>                 input_ids.reshape(-1),
>                 grad_out.to(w_full.dtype).reshape(-1, embedding_dim),
>             )
>             handle.launch_reduce_scatter(grad_w_full)
>
>         handle.free_full_weight()
>         return None, None, None, None
>
>
> class FSDP(nn.Module):
>     """2026 Section 7 Problem (fsdp) 全分片数据并行容器。"""
>
>     def __init__(
>         self,
>         module: torch.nn.Module,
>         compute_dtype: torch.dtype | None = None,
>     ):
>         super().__init__()
>         self.module = module
>         self.compute_dtype = compute_dtype
>         self.is_dist = dist.is_available() and dist.is_initialized()
>         self.world_size = dist.get_world_size() if self.is_dist else 1
>         self.rank = dist.get_rank() if self.is_dist else 0
>
>         self._orig_id_to_handle: dict[int, _FSDPParamHandle] = {}
>         self._layer_handles: list[_FSDPParamHandle] = []
>         self._pending_rs: list[
>             tuple[dist.Work, torch.Tensor, torch.Tensor, _FSDPParamHandle]
>         ] = []
>         self._pending_unsharded_ar: list[tuple[dist.Work, nn.Parameter]] = []
>         self._hook_handles: list[Any] = []
>
>         # 1. 仅接管并分片所有 Linear 与 Embedding 子模块（跳过 RMSNorm 等小层）
>         for submod in self.module.modules():
>             if submod is self.module:
>                 continue
>             cls_name = submod.__class__.__name__
>             is_linear = isinstance(submod, nn.Linear) or cls_name == "Linear"
>             is_embedding = isinstance(submod, nn.Embedding) or cls_name == "Embedding"
>             if not (is_linear or is_embedding):
>                 continue
>             if not hasattr(submod, "weight") or not isinstance(
>                 submod.weight, nn.Parameter
>             ):
>                 continue
>
>             orig_w = submod.weight
>             orig_id = id(orig_w)
>             if orig_id not in self._orig_id_to_handle:
>                 self._orig_id_to_handle[orig_id] = _FSDPParamHandle(
>                     orig_param=orig_w,
>                     world_size=self.world_size,
>                     rank=self.rank,
>                     compute_dtype=self.compute_dtype,
>                     fsdp_root=self,
>                 )
>             handle = self._orig_id_to_handle[orig_id]
>             layer_idx = len(self._layer_handles)
>             self._layer_handles.append(handle)
>
>             # 卸载原始全量权重，替换为 1/world_size 的 FP32 Master Shard
>             delattr(submod, "weight")
>             submod.register_parameter("weight_shard", handle.master_shard)
>
>             if is_linear:
>                 self._patch_linear(submod, layer_idx)
>             else:
>                 self._patch_embedding(submod, layer_idx)
>
>         # 2. 对未分片层（如 RMSNorm.weight、Linear.bias）做初始广播与反向异步 All-Reduce
>         seen_ids: set[int] = {
>             id(h.master_shard) for h in self._orig_id_to_handle.values()
>         }
>         with torch.no_grad():
>             for p in self.module.parameters():
>                 if id(p) not in seen_ids:
>                     seen_ids.add(id(p))
>                     p.data = p.data.to(torch.float32)
>                     if self.is_dist and self.world_size > 1:
>                         dist.broadcast(p.data, src=0)
>                         if p.requires_grad:
>                             hk = p.register_post_accumulate_grad_hook(
>                                 self._make_unsharded_grad_hook()
>                             )
>                             self._hook_handles.append(hk)
>             if self.is_dist and self.world_size > 1:
>                 for buf in self.module.buffers():
>                     if id(buf) not in seen_ids:
>                         seen_ids.add(id(buf))
>                         dist.broadcast(buf.data, src=0)
>
>     def _patch_linear(self, submod: nn.Module, layer_idx: int) -> None:
>         fsdp_self = self
>
>         def _fwd(x: torch.Tensor) -> torch.Tensor:
>             bias = getattr(submod, "bias", None)
>             return _FSDPLinearAutograd.apply(
>                 x, submod.weight_shard, bias, layer_idx, fsdp_self
>             )
>
>         submod.forward = _fwd
>
>     def _patch_embedding(self, submod: nn.Module, layer_idx: int) -> None:
>         fsdp_self = self
>
>         def _fwd(input_ids: torch.Tensor) -> torch.Tensor:
>             return _FSDPEmbeddingAutograd.apply(
>                 input_ids, submod.weight_shard, layer_idx, fsdp_self
>             )
>
>         submod.forward = _fwd
>
>     def _make_unsharded_grad_hook(self):
>         def _hook(param: nn.Parameter) -> None:
>             if param.grad is None:
>                 return
>             work = dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, async_op=True)
>             self._pending_unsharded_ar.append((work, param))
>
>         return _hook
>
>     def _on_layer_forward_done(self, layer_idx: int) -> None:
>         handle = self._layer_handles[layer_idx]
>         next_shares_handle = (
>             layer_idx + 1 < len(self._layer_handles)
>             and self._layer_handles[layer_idx + 1] is handle
>         )
>         if not next_shares_handle:
>             handle.free_full_weight()
>
>         # 核心限流规则：第 (i - 2) 层完成前向后，才启动第 i 层的异步 All-Gather
>         prefetch_idx = layer_idx + 2
>         if prefetch_idx < len(self._layer_handles):
>             self._layer_handles[prefetch_idx].prefetch_all_gather()
>
>     def _on_layer_backward_start(self, layer_idx: int) -> None:
>         prev_idx = layer_idx - 1
>         if prev_idx >= 0:
>             self._layer_handles[prev_idx].prefetch_all_gather()
>
>     def forward(self, *inputs: Any, **kwargs: Any) -> Any:
>         # 仅预热启动第 0 层与第 1 层（它们不存在 i - 2 前驱层）
>         for init_idx in range(min(2, len(self._layer_handles))):
>             self._layer_handles[init_idx].prefetch_all_gather()
>         return self.module(*inputs, **kwargs)
>
>     @torch.no_grad()
>     def finish_gradient_synchronization(self) -> None:
>         for work, grad_shard_buf, _src_keepalive, handle in self._pending_rs:
>             work.wait()
>             grad_fp32 = grad_shard_buf.to(torch.float32).div_(self.world_size)
>             if handle.master_shard.grad is None:
>                 handle.master_shard.grad = grad_fp32
>             else:
>                 handle.master_shard.grad.add_(grad_fp32)
>         self._pending_rs.clear()
>
>         for work, param in self._pending_unsharded_ar:
>             work.wait()
>             if param.grad is not None:
>                 param.grad.div_(self.world_size)
>         self._pending_unsharded_ar.clear()
>
>         for h in self._orig_id_to_handle.values():
>             h.free_full_weight()
> ```
>
> **`tests/adapters.py` 对应钩子接线代码（2026 春季版新增）**：
>
> ```python
> def get_fsdp(
>     module: torch.nn.Module, compute_dtype: torch.dtype | None = None
> ) -> torch.nn.Module:
>     from cs336_systems.fsdp import FSDP
>     return FSDP(module, compute_dtype=compute_dtype)
> ```
>
> **滑动窗口前向执行 5 层模型 `[L0, L1, L2, L3, L4]` 逐拍显存驻留状态追踪表**：
>
> | 执行事件节拍 | 触发的异步通信动作 | 释放的完整权重 | 当前显存中驻留的完整权重层集合 | 同时驻留层数 |
> | :--- | :--- | :---: | :---: | :---: |
> | 进入 `FSDP.forward()` | `prefetch(L0)`, `prefetch(L1)` | 无 | `{L0, L1}` | **2** |
> | `L0` 算完 (`_on_layer_forward_done(0)`) | `prefetch(L2)`（因 $0 = 2 - 2$） | `free(L0)` | `{L1, L2}` | **2** |
> | `L1` 算完 (`_on_layer_forward_done(1)`) | `prefetch(L3)`（因 $1 = 3 - 2$） | `free(L1)` | `{L2, L3}` | **2** |
> | `L2` 算完 (`_on_layer_forward_done(2)`) | `prefetch(L4)`（因 $2 = 4 - 2$） | `free(L2)` | `{L3, L4}` | **2** |
> | `L3` 算完 (`_on_layer_forward_done(3)`) | 无（$3+2=5$ 已越界） | `free(L3)` | `{L4}` | **1** |
> | `L4` 算完 (`_on_layer_forward_done(4)`) | 无 | `free(L4)` | `{}`（空集！） | **0** |

---

### 4.3 Problem (`fsdp_accounting`)：峰值显存节省精算与前向 `All-Gather` 临界隐藏条件（5 分）

#### 1. 相对 Section 6 的进一步显存削减方程与前向通信重叠判据

官方 PDF 第 39 页提出了两个检验你是否真正吃透 FSDP 系统权衡的分析题：

1. **子问题 (a) 在 Section 6（优化器状态分片）的基础上，升级为 FSDP 预计还能从峰值显存中再省下多少？**（题面提示：忽略用于 `All-Gather` 临时拼权重的预分配滑动窗口小缓冲区，且未分片的 `RMSNorm` 占全模型参数不足 `0.005%` 可忽略）：
   - 回顾 Section 6 的双卡（$N = 2$）纯 FP32 `ShardedOptimizer`：每张卡的静态显存组成为 **完整参数 $M_p$ + 完整梯度 $M_p$ + 半份优化器状态 $\frac{1}{2}(2 M_p) = M_p$**，静态总计 **$3 M_p$**（对 `xl` 模型 $M_p = 12.69\text{ GiB}$，即静态 `38.08 GiB`，加上微批次激活残差 $M_{\text{act}}$ 构成峰值）。
   - 升级为双卡（$N = 2$）FSDP 后：**模型参数本身与梯度张量也全部被切成了 $1/N = 1/2$**！每张卡的静态显存骤降为 **半份参数 $\frac{1}{2} M_p$ + 半份梯度 $\frac{1}{2} M_p$ + 半份优化器状态 $M_p$**，静态总计仅 **`2 M_p = 25.38 GiB`**！
   - 更一般地，在 $N$ 卡集群上，从 Section 6 升级到 Section 7 FSDP，单卡额外消除了 $\frac{N-1}{N}$ 的静态参数副本与 $\frac{N-1}{N}$ 的静态梯度副本，额外节省的峰值显存精确为：

$$
\Delta M_{\text{FSDP vs ZeRO-1}} = \frac{N - 1}{N} \left( M_{\text{weights}} + M_{\text{grads}} \right)
$$

   - **实验室 `node3`（`4 × RTX 3090 24GB`）里程碑时刻**：当我们在 `node3` 上开满 $N = 4$ 张 RTX 3090 运行 `FSDP(xl_model, compute_dtype=torch.bfloat16)` 时，单卡静态显存直接从原始的 `50.77 GiB` 砍到 $\frac{1}{4} \times 50.77 = \mathbf{12.69\text{ GiB}}$！剩下的 `11.3 GiB` 显存空间绰绰有余地容纳双层 BF16 临时权重缓冲（约 `0.4 GiB`）与微批次激活值——**原本在单卡/双卡 3090 上连初始化+反向都跑不动的 `3.41B` `xl` 大模型，在 `node3` 四卡 FSDP 下终于实现了满血流畅训练！**

2. **子问题 (b) 在双卡上用 Nsight Systems 剖析 `xl` 模型的前向传播：权重的 `All-Gather` 通信能否赶在前向计算需要它之前及时完成（Finish in time）？**
   - 让我们先用第一性原理算清**单层前向矩阵乘计算时间 $T_{\text{fwd}}$ vs 单层权重 `All-Gather` 通信时间 $T_{\text{AG}}$ 的临界不等式**！设单个线性层权重形状为 $(D_{\text{out}}, D_{\text{in}})$（元素数 $\Psi_\ell = D_{\text{out}} D_{\text{in}}$），每卡分配到的本地微批次 Token 数为 $B_{\text{local}} \cdot S$（例如全局 `batch_size=4, ctx_len=512` 在 2 卡下每卡本地微批次为 $2 \times 512 = 1,024$ 个 Token），通信数据类型每元素字节数为 $b_{\text{comm}}$（`FP32` 为 $4$，`BF16` 为 $2$）：

$$
T_{\text{fwd}} = \frac{2 (B_{\text{local}} S) \, \Psi_\ell}{C}, \qquad T_{\text{AG}} = \frac{N - 1}{N} \cdot \frac{b_{\text{comm}} \, \Psi_\ell}{W}
$$

   - 权重元素数 $\Psi_\ell$ 在两式中完美约消！`All-Gather` 能赶在前向计算完成前隐藏（$T_{\text{AG}} \le T_{\text{fwd}}$）的充要条件是**单卡本地每步处理的 Token 总数 $B_{\text{local}} S$ 跨过软硬件算力带宽比门槛**：

$$
T_{\text{AG}} \le T_{\text{fwd}} \iff B_{\text{local}} S \ge \frac{N - 1}{N} \cdot \frac{b_{\text{comm}}}{2} \cdot \frac{C}{W}
$$

   - 代入两组真实硬件参数一算便知分晓：
     - **在 H100 SXM（NVLink 单向 $W = 450\text{ GB/s}$）上**：
       - 若用 **`BF16`（`compute_dtype=torch.bfloat16`，$b_{\text{comm}}=2$，BF16 Tensor Core 有效算力 $C \approx 750\text{ TFLOP/s}$）**：双卡 $N=2$ 临界本地 Token 数为 $\frac{1}{2} \times 1 \times \frac{750 \times 10^{12}}{450 \times 10^9} \approx \mathbf{833\text{ Tokens}}$！由于标准测试配置下每卡本地有 $2 \times 512 = \mathbf{1,024\text{ Tokens}} > 833$，`All-Gather` **刚好能赶在上一层前向结束前准时抵达**，计算流几乎无空泡！
       - 若用 **纯 `FP32`（`compute_dtype=None`，$b_{\text{comm}}=4$，FP32/TF32 算力 $C \approx 60\text{–}350\text{ TFLOP/s}$）**：在纯 FP32（`60 TFLOP/s`）下临界仅 `133 Tokens`，通信更是绰绰有余提前完成；但在开启 TF32 而仍传 4 字节权重时通信占比会显著抬升。
     - **在 PCIe 连接的双卡（如实验室 `node3` RTX 3090，PCIe 实测单向 $W \approx 19\text{ GB/s}$，BF16 Tensor Core 算力 $C \approx 71\text{–}142\text{ TFLOP/s}$）上**：临界本地 Token 数高达 $\frac{1}{2} \times 1 \times \frac{120 \times 10^{12}}{19 \times 10^9} \approx \mathbf{3,158\text{ Tokens}} > 1,024$！此时在 Nsight Systems 轨迹上会清晰观测到：**尽管 `AG(L_{i})` 已经提前在 `Fwd(L_{i-1})` 期间并发启动，但由于 PCIe 带宽较窄，`AG` 色块比单层 `Fwd` 色块更宽，计算流在每层入口 `wait_full_weight()` 处仍会出现一段等待通信收尾的微小的同步间隙（Exposed Communication Bubble）**——只有把 `context_length` 增至 `2048`（本地 `4,096 Tokens`）后，PCIe 上的 `All-Gather` 才能被前向 GEMM 彻底吞没！

#### 2. 防剧透提示与标准书面答案对照

> [!tip]- 卡壳点我：Nsight Systems 抓取 FSDP 双流预取轨迹与标注技巧
> 在 `_FSDPParamHandle.prefetch_all_gather`、`wait_full_weight` 及 `_FSDPLinearAutograd.forward` 外围加上 `torch.cuda.nvtx.range_push("AG_prefetch_L{i}")` 与 `range_push("FWD_L{i}")`，用 `uv run nsys profile --trace=cuda,nvtx -o fsdp_xl_2gpu python ...` 采集第 6 步（跳过前 5 步预热）的轨迹，放大单个 `TransformerBlock` 内的 7 个 `Linear` 层观察 `NCCL Stream` 上的 `ncclDevKernel_AllGather_RING_LL` 终点是否落在 `Compute Stream` 对应 `FWD_L{i}` 起点左侧即可。

> [!example]- 对照点我：`Problem (fsdp_accounting)` (a)(b) 标准书面回答模板
> - **(a) 峰值显存节省量 2–3 句标准回答**：在双卡（$N=2$）纯 FP32 训练 `xl` 模型（单份完整权重 $M_p \approx 12.69\text{ GiB}$）配置下，Section 6 的优化器状态分片仅将 `25.38 GiB` 的 AdamW 状态减半，每卡仍需完整保留 `12.69 GiB` 参数与 `12.69 GiB` 梯度（静态合计 `38.08 GiB`）。升级为 FSDP 后，所有的 `Linear` 与 `Embedding` 权重及对应梯度也均摊为原来的 $1/2$（忽略滑动窗口仅驻留 2 层完整权重的临时缓冲与不足 `1 MiB` 的 `RMSNorm`），因此相比 Section 6 预计可从每卡峰值显存中**再额外节省约 `12.69 GiB`（参数省 `6.35 GiB` + 梯度省 `6.35 GiB`，若对比不提前释放梯度的 `step` 前峰值则合计将静态占用从 `38.08 GiB` 压降至 `25.38 GiB`；若同时启用 `compute_dtype=bfloat16` 临时通信缓冲则开销更低）**。
> - **(b) 双卡 `xl` 前向 `All-Gather` 剖析 2–3 句标准回答**：在 `1 node × 2 GPUs`（`batch_size=4, ctx_len=512`，每卡本地 `1,024` Tokens，`compute_dtype=torch.bfloat16`）下使用 Nsight Systems 剖析 `xl` 模型可见，由于采用了“第 $i-2$ 层前向完成即异步预取第 $i$ 层”的双流调度，NCCL 通信流上的 `ncclDevKernel_AllGather` 与默认计算流上的前向 GEMM 内核高度重叠。在高速 NVLink 互连节点上，单层 BF16 权重（如 `50 MiB` 的 SwiGLU 投影矩阵）的 `All-Gather` 仅耗时约 `0.06–0.08 ms`，短于单层前向矩阵乘耗时（约 `0.10–0.14 ms`），因此权重通信**能够赶在前向算子执行前准时完成**，计算流几乎无阻塞空泡（而在带宽较窄的 PCIe 双卡节点上，`All-Gather` 耗时超出小批次前向 GEMM 耗时，计算流每层入口仍会暴露部分等待间隙，需增大批次或上下文长度方可完全隐藏）。

---

## 五、【2026 春季新增】分布式并行策略通信边界数学推导：从环形原语到 2D（FSDP × TP）均值不等式极值（Section 8）

在前三章中，我们亲手把数据并行从 DDP 推演到了 ZeRO-1 与 FSDP。但为什么现代千卡、万卡大模型集群（如训练 LLaMA-3 或 DeepSeek-V3）从不只靠单纯的 FSDP 一路扩到底，而必须叠加**张量并行（Tensor Parallelism, TP）**组成多维并行网格（2D/3D Mesh）？

2026 春季版官方 PDF 全新设计的 **Section 8 Analyzing Parallelism Strategies（第 39–46 页，合计 17 分纯数学系统推导大题）** 用一套极其优美的代数屋顶线（Roofline）模型给出了定量答案：**计算时间与通信时间可并发重叠，因此只要通信耗时不超过计算耗时（$T_{\text{comm}} \le T_{\text{comp}}$），系统就处于健康的算力受限区（Compute-bound）；一旦卡数越过某一临界阈值令 $T_{\text{comm}} > T_{\text{comp}}$，集群便坠入通信受限瓶颈（Communication-bottlenecked）**。

本章严格遵循防剧透原则：**在默认展开层梳理每一道推导题的物理模型、矩阵维度变化与破题抓手，把最终闭式解与标准一句话证明（One-sentence justification）全部收进折叠框供你独立手推后核对**！

---

### 5.1 硬件组网拓扑与 `Problem (alternate_ring_all_reduce)`：为何朴素单环慢 $N/2$ 倍？（1 分）

#### 1. 理想环形链路假设与两种环形归约算法对比

不同的 AI 加速器集群拥有截然不同的底层物理连线拓扑，但无论底层是 Google TPU 的 2D/3D 环面网格（Toroidal Mesh）还是 NVIDIA GPU 的 NVSwitch / 胖树全互连交换网（All-to-All Switched Network），都可以嵌入一条首尾相接的逻辑单向环（Logical Ring）：

![Google_TPU环面网格与NVIDIA_GPU全连接SuperPOD底层通信拓扑对比](assets/A2-03-分布式DDP_ZeRO_FSDP/tpu_torus_vs_gpu_alltoall_topology.png)

来源时间：[00:09:40–00:10:50](https://www.bilibili.com/video/BV1VNNwzxEqF?p=1&t=580) — 读图要点：上半部分展示 Google TPU 通过片间直连构成的环面网格（邻居直通极快、远端跨跳传递）；下半部分展示 NVIDIA DGX SuperPOD 通过 InfiniBand / NVLink Switch 构成的全连接交换结构。两者在执行规则集合通信时均可抽象为每个设备拥有恒定单向发送带宽 $W$ 的环形流水线。

官方 PDF 第 40–41 页设定如下统一理想通信模型：
- 共有 $N$ 台设备（编号 $0, 1, \dots, N-1$），每台设备的单向发送带宽（Egress Bandwidth）均为 $W$（单位：$\text{Bytes/s}$），每台设备可在同一时刻一边以速率 $W$ 向右邻居发送数据、一边从左邻居接收数据。
- 每台设备 $i$ 初始持有一份字节大小为 $S$ 的完整张量 $x^{(i)}$，目标是在所有设备上算出全局总和 $y = \sum_{i=0}^{N-1} x^{(i)}$。
- 在 1.1 节我们已经看到，标准两阶段 **Ring All-Reduce（先做 `Ring Reduce-Scatter` 再做 `Ring All-Gather`）** 先将 $x^{(i)}$ 切成 $N$ 个大小为 $S/N$ 的小块，两阶段各跑 $N-1$ 步、每步仅发送 $S/N$ 字节，总耗时为 $2 \frac{N-1}{N} \frac{S}{W}$ 秒。

现在，`Problem (alternate_ring_all_reduce)`（第 41 页，1 分）提出了一种看似更直白、省去了切片麻烦的**替代单环算法（Alternate Ring All-Reduce）**：
- 在第 $t = 1, \dots, N-1$ 步中，设备 $i$ 依次执行：
  1. 若 $t=1$，初始化局部累加器 $y \leftarrow x^{(i)}$；
  2. 将**一整个未切分的原始张量** $x^{((i - t + 1) \bmod N)}$ 发送给右邻居 $(i + 1) \bmod N$；
  3. 从左邻居 $(i - 1) \bmod N$ 接收完整张量 $x^{((i - t) \bmod N)}$；
  4. 更新本地部分和：$y \leftarrow y + x^{((i - t) \bmod N)}$。
- **官方 Deliverable 要求**：用 $S, N, W$ 写出该替代算法的总耗时公式，并附上一句话证明（One-sentence justification）。

> [!warning] 推导自检提醒
> 仔细看清该替代算法每一步通过网线发出去的对象是 $x^{((i - t + 1) \bmod N)}$ 还是它的 $1/N$ 分块！不要习惯性地套上 $\frac{1}{N}$ 分母！

#### 2. 防剧透提示与标准书面答案对照

> [!tip]- 卡壳点我：单步发送字节数与总步数拆解提示（不含最终答案）
> 清点两个数字：（1）外层循环 `t = 1, ..., N - 1` 总共执行了多少个串行通信步？（2）在每一个通信步 $t$ 中，单台设备向它的右邻居发送了多少字节的数据？以出向带宽 $W$ 发完这一步的数据需要多少秒？将“步数 $\times$ 单步耗时”相乘即可。

> [!example]- 对照点我：`Problem (alternate_ring_all_reduce)` 闭式解、一句话证明与物理根源剖析
> - **精确耗时答案**：
>
> $$
> T_{\text{alt}} = (N - 1) \frac{S}{W}
> $$
>
> - **标准一句话证明（One-sentence justification）**：
>   The algorithm runs for $N - 1$ sequential steps, and in each step every device transmits an entire unsharded tensor of size $S$ bytes over its egress link of bandwidth $W$ bytes/s (taking $\frac{S}{W}$ seconds per step), yielding a total runtime of $(N - 1)\frac{S}{W}$ seconds.
>   （中文释义：该算法共执行 $N-1$ 个串行步骤，每一步中每台设备都通过带宽为 $W$ 的出向链路发送一整份大小为 $S$ 字节的未切分张量，单步耗时 $S/W$ 秒，故总耗时为 $(N-1)S/W$ 秒。）
> - **补充深度对比（为什么它比两阶段 Ring All-Reduce 慢了整整 $N/2$ 倍？）**：
>   取两者之比 $\frac{T_{\text{alt}}}{T_{\text{ring}}} = \frac{(N-1)S/W}{2 \frac{N-1}{N} S/W} = \frac{N}{2}$！在 64 卡集群上，这种朴素单环算法要慢 **32 倍**！其根本败因在于**没有利用“途中边走边加（In-network Partial Reduction）”压缩传输体积**：它把 $N$ 份原始张量原封不动地绕环传遍全网，最后才在本地相加；而 `Reduce-Scatter` 先切成 $S/N$ 小块，每经过一跳就地把两块加成一块，绝不让未归约的冗余副本在网线上空跑。

---

### 5.2 `Problem (data_parallel_calcs)` & `Problem (fsdp_calcs)`：临界批次如何锁死 DP 与 FSDP 扩展上限？（6 分）

#### 1. 统一基准层：SwiGLU FFN 前反向矩阵乘账本与临界批次规模效应

从 Section 8.2 到 Section 8.5，官方 PDF 统一以单层 **SwiGLU 前馈网络（FFN）** 为解剖麻雀，设定单卡加速器计算吞吐为 $C$（单位：$\text{FLOP/s}$）、单卡出向带宽为 $W$（单位：$\text{Bytes/s}$），且**所有权重与激活均采用 `FP16`（即每元素占 `2 Bytes`）**，忽略逐元素激活等非矩阵乘开销（回忆矩阵乘 $(A, K)(K, M) \to (A, M)$ 的浮点运算次数为 $2 A K M$ FLOPs）。

请先在草稿纸上核对未切分单层 SwiGLU FFN（输入 $x \in \mathbb{R}^{B \times D}$，权重 $W_1, W_2 \in \mathbb{R}^{D \times D_{\text{FF}}}$，$W_3 \in \mathbb{R}^{D_{\text{FF}} \times D}$；注意此处 $B$ 代表全局批次展平后的总样本/Token 行数）的前向与反向公式链（官方 PDF 式 20–30）：
- **前向传播（共 3 次矩阵乘）**：
  - $x_1 = x W_1$（$(B, D) \times (D, D_{\text{FF}}) \to 2 B D D_{\text{FF}}$ FLOPs）；
  - $x_2 = x W_2$（$(B, D) \times (D, D_{\text{FF}}) \to 2 B D D_{\text{FF}}$ FLOPs）；
  - $z = f(x_1) * x_2$（逐元素运算，$0$ 矩阵乘 FLOPs）；
  - $y = z W_3$（$(B, D_{\text{FF}}) \times (D_{\text{FF}}, D) \to 2 B D D_{\text{FF}}$ FLOPs）。
  - **单层未切分前向总算力**：$F_{\text{fwd, total}} = \mathbf{6 B D D_{\text{FF}}}$ FLOPs。
- **反向传播（给定上游梯度 $dy \in \mathbb{R}^{B \times D}$，共 6 次矩阵乘）**：
  - 算激活梯度：$dz = dy W_3^\top$（$2 B D D_{\text{FF}}$），逐元素算 $dx_2 = dz * f(x_1)$ 与 $dx_1 = dz * f'(x_1) * x_2$，再算输入梯度 $dx = dx_1 W_1^\top + dx_2 W_2^\top$（含 **2 次**矩阵乘，共 $4 B D D_{\text{FF}}$）；
  - 算权重梯度：$dW_3 = z^\top dy$（$2 B D D_{\text{FF}}$），$dW_2 = x^\top dx_2$（$2 B D D_{\text{FF}}$），$dW_1 = x^\top dx_1$（$2 B D D_{\text{FF}}$）；
  - **单层未切分反向总算力**：$F_{\text{bwd, total}} = \mathbf{12 B D D_{\text{FF}}}$ FLOPs（恰好是前向的 **2 倍**！）；
  - **单层三个权重矩阵（或三个权重梯度矩阵）的总字节数**：共有 $3 D D_{\text{FF}}$ 个 FP16 元素，每元素 $2$ 字节，故总字节数恒为 $S_W = 3 \times (2 D D_{\text{FF}}) = \mathbf{6 D D_{\text{FF}}}\text{ Bytes}$！

为什么数据并行（DP 与 FSDP）不能靠“无限调大全局批次大小 $B$”来摊薄通信开销、实现无限卡数扩展？因为优化动力学存在着一道铁律——**临界批次大小（Critical Batch Size）**：

![全局Batch_Size跨越噪声尺度临界点后的训练收益递减曲线](assets/A2-03-分布式DDP_ZeRO_FSDP/dp_critical_batch_size_diminishing_returns.png)

来源时间：[00:24:01–00:24:50](https://www.bilibili.com/video/BV1VNNwzxEqF?p=1&t=1441) — 读图要点：横轴为归一化批次大小 $B / \mathcal{B}_{\text{noise}}$，纵轴为等效训练推进速度；在左侧虚线区（$B \ll \mathcal{B}_{\text{crit}}$），批次翻倍则训练速度完美线性翻倍（Perfect scaling）；一旦越过中间拐点进入右侧“无效扩展区（Ineffective scaling）”，梯度随机噪声被过度抹平，花双倍算力吃下双倍数据却几乎换不来额外的收敛步幅！

因此，在实际预训练中，**全局批次大小 $B$ 被优化收敛率死死封顶在一个固定常数上限**！现在请你固定 $B, D, D_{\text{FF}}, C, W$，分别推导：
1. **`Problem (data_parallel_calcs)`（3 分，第 42 页）**：在 $N_{\text{DP}}$ 卡纯数据并行下（输入切分为 $(B / N_{\text{DP}}, D)$，前向零通信，反向需对 $dW_1, dW_2, dW_3$ 做 Ring All-Reduce）：
   - **(a)** 单台设备反向传播需要多少 FLOPs？
   - **(b)** 反向传播需要多少通信时间？
   - **(c)** 固定其余参数，$N_{\text{DP}}$ 最大能扩到多少才不会在反向传播中陷入通信瓶颈（给出形如 $N_{\text{DP}} \le \dots$ 的不等式）？
2. **`Problem (fsdp_calcs)`（3 分，第 43–44 页）**：在 $N_{\text{FSDP}}$ 卡全分片数据并行下（输入按批次切分为 $(B / N_{\text{FSDP}}, D)$；前向需对 $W_1, W_2, W_3$ 做 3 次 Ring All-Gather；反向需先对 $W_1, W_2, W_3$ 做 3 次 Ring All-Gather，算完后再对 $dW_1, dW_2, dW_3$ 做 3 次 Ring Reduce-Scatter）：
   - **(a)** 单台设备**反向传播**与**前向传播**分别需要多少 FLOPs？
   - **(b)** **反向传播**与**前向传播**分别需要多少通信时间？
   - **(c)** 固定其余参数，在**反向传播**与**前向传播**各自不陷入通信瓶颈的前提下，$N_{\text{FSDP}}$ 分别最大能扩到多少？（算完对比一下前向与反向的不等式右端，看看你会不会大吃一惊！）

> [!warning] 推导高频易错点自检
> 1. **漏乘 FP16 的 `2 Bytes` 字节系数**：权重元素总数是 $3 D D_{\text{FF}}$，但带宽 $W$ 的单位是 **Bytes/s**！忘记乘 $2\text{ Bytes/element}$ 会导致你导出的最大卡数偏大整整 **2 倍**！
> 2. **把 FSDP 反向传播算成只有 `Reduce-Scatter` 忘了还有一次权重 `All-Gather`**：FSDP 在前向用完完整权重后为了省显存已经将其丢弃（见公式 38–44），因此反向传播必须**先做 1 轮 `All-Gather` 重聚权重，算完梯度后再做 1 轮 `Reduce-Scatter`**，反向通信量是前向通信量的 **2 倍**！
> 3. **约分时漏掉环形系数 $\frac{N - 1}{N}$ 分母上的 $N$**：计算时间分母有 $N$，环形通信时间 $2 \frac{N-1}{N} \frac{S}{W}$ 的分母**同样有 $N$**！两边同时乘以 $N$ 后，分母上的 $N$ 精确抵消，根本不需要任何近似就能解出线性精确不等式 $N \le \dots + 1$！

#### 2. 防剧透提示与标准闭式答案核对

> [!tip]- 卡壳点我：计算耗时与通信耗时不等式列式提示（不含最终答案）
> - 单卡计算耗时统一等于 `单卡 FLOPs / C`。
> - 令 $T_{\text{comm}} \le T_{\text{comp}}$：
>   - 在 DP 反向中，3 个权重梯度的总字节数 $S = 6 D D_{\text{FF}}$，代入 Ring All-Reduce 公式 $2 \frac{N_{\text{DP}}-1}{N_{\text{DP}}} \frac{S}{W} \le \frac{\text{FLOPs}_{\text{bwd}}}{C}$，约去公因子 $\frac{12 D D_{\text{FF}}}{N_{\text{DP}}}$ 即可直接读出 $N_{\text{DP}}$ 上界！
>   - 在 FSDP 前向中只有 `All-Gather`（无系数 2），在 FSDP 反向中有 `All-Gather` + `Reduce-Scatter`（系数 $1 + 1 = 2$），分别与各自的计算时间联立即可。

> [!example]- 对照点我：`Problem (data_parallel_calcs)` 与 `Problem (fsdp_calcs)` 完整闭式答案与一句话证明
> #### 一、`Problem (data_parallel_calcs)` 标准答案（3 分）
> - **(a) 反向传播 FLOPs**：
>
> $$
> \text{FLOPs}_{\text{DP, bwd}} = \frac{12 B D D_{\text{FF}}}{N_{\text{DP}}}
> $$
>
>   **One-sentence justification**: In the backward pass, each device executes six matrix multiplications (three for activation gradients $dz$ and $dx$, and three for weight gradients $dW_1, dW_2, dW_3$) on its local batch shard of size $\frac{B}{N_{\text{DP}}}$, each taking $2 \left(\frac{B}{N_{\text{DP}}}\right) D D_{\text{FF}}$ FLOPs for a total of $\frac{12 B D D_{\text{FF}}}{N_{\text{DP}}}$ FLOPs.
> - **(b) 反向传播通信耗时**：
>
> $$
> T_{\text{DP, comm, bwd}} = \frac{12 (N_{\text{DP}} - 1) D D_{\text{FF}}}{N_{\text{DP}} W}
> $$
>
>   **One-sentence justification**: Each device ring all-reduces three FP16 gradient matrices ($dW_1, dW_2, dW_3$) totaling $S = 3 \times 2 D D_{\text{FF}} = 6 D D_{\text{FF}}$ bytes, which takes $2 \frac{N_{\text{DP}} - 1}{N_{\text{DP}}} \frac{6 D D_{\text{FF}}}{W} = \frac{12 (N_{\text{DP}} - 1) D D_{\text{FF}}}{N_{\text{DP}} W}$ seconds.
> - **(c) 无通信瓶颈的最大 $N_{\text{DP}}$ 上界**：
>
> $$
> N_{\text{DP}} \le \frac{B W}{C} + 1
> $$
>
>   **One-sentence justification**: Remaining compute-bound requires communication time not to exceed backward compute time, $\frac{12 (N_{\text{DP}} - 1) D D_{\text{FF}}}{N_{\text{DP}} W} \le \frac{12 B D D_{\text{FF}}}{N_{\text{DP}} C}$, which simplifies after canceling $\frac{12 D D_{\text{FF}}}{N_{\text{DP}}}$ to $N_{\text{DP}} \le \frac{B W}{C} + 1$.
>
> ---
>
> #### 二、`Problem (fsdp_calcs)` 标准答案（3 分）
> - **(a) 反向与前向传播 FLOPs**：
>
> $$
> \text{FLOPs}_{\text{FSDP, bwd}} = \frac{12 B D D_{\text{FF}}}{N_{\text{FSDP}}}, \qquad \text{FLOPs}_{\text{FSDP, fwd}} = \frac{6 B D D_{\text{FF}}}{N_{\text{FSDP}}}
> $$
>
>   - **Backward justification**: Once weights are all-gathered, each device performs the exact same six backward matrix multiplications as data parallelism on its local batch shard of size $\frac{B}{N_{\text{FSDP}}}$, requiring $\frac{12 B D D_{\text{FF}}}{N_{\text{FSDP}}}$ FLOPs.
>   - **Forward justification**: Each device performs three forward matrix multiplications ($x W_1$, $x W_2$, and $z W_3$) on its local batch shard of size $\frac{B}{N_{\text{FSDP}}}$, each taking $2 \left(\frac{B}{N_{\text{FSDP}}}\right) D D_{\text{FF}}$ FLOPs for a total of $\frac{6 B D D_{\text{FF}}}{N_{\text{FSDP}}}$ FLOPs.
> - **(b) 反向与前向传播通信耗时**：
>
> $$
> T_{\text{FSDP, comm, bwd}} = \frac{12 (N_{\text{FSDP}} - 1) D D_{\text{FF}}}{N_{\text{FSDP}} W}, \qquad T_{\text{FSDP, comm, fwd}} = \frac{6 (N_{\text{FSDP}} - 1) D D_{\text{FF}}}{N_{\text{FSDP}} W}
> $$
>
>   - **Backward justification**: The backward pass performs three ring all-gathers on FP16 weights ($6 D D_{\text{FF}}$ bytes total) and three ring reduce-scatters on FP16 gradients ($6 D D_{\text{FF}}$ bytes total), taking $2 \cdot \frac{N_{\text{FSDP}} - 1}{N_{\text{FSDP}}} \frac{6 D D_{\text{FF}}}{W} = \frac{12 (N_{\text{FSDP}} - 1) D D_{\text{FF}}}{N_{\text{FSDP}} W}$ seconds.
>   - **Forward justification**: The forward pass performs three ring all-gathers to assemble the FP16 weights $W_1, W_2, W_3$ totaling $S = 6 D D_{\text{FF}}$ bytes, taking $\frac{N_{\text{FSDP}} - 1}{N_{\text{FSDP}}} \frac{6 D D_{\text{FF}}}{W} = \frac{6 (N_{\text{FSDP}} - 1) D D_{\text{FF}}}{N_{\text{FSDP}} W}$ seconds.
> - **(c) 反向与前向各自无通信瓶颈的最大 $N_{\text{FSDP}}$ 上界**：
>
> $$
> N_{\text{FSDP}} \le \frac{B W}{C} + 1 \quad (\text{Backward}), \qquad N_{\text{FSDP}} \le \frac{B W}{C} + 1 \quad (\text{Forward})
> $$
>
>   - **Backward justification**: Setting backward communication time at most backward compute time gives $\frac{12 (N_{\text{FSDP}} - 1) D D_{\text{FF}}}{N_{\text{FSDP}} W} \le \frac{12 B D D_{\text{FF}}}{N_{\text{FSDP}} C}$, which simplifies to $N_{\text{FSDP}} \le \frac{B W}{C} + 1$.
>   - **Forward justification**: Setting forward communication time at most forward compute time gives $\frac{6 (N_{\text{FSDP}} - 1) D D_{\text{FF}}}{N_{\text{FSDP}} W} \le \frac{6 B D D_{\text{FF}}}{N_{\text{FSDP}} C}$, which simplifies identically to $N_{\text{FSDP}} \le \frac{B W}{C} + 1$.
> - **深刻物理洞察**：尽管 FSDP 的单步总通信量是 DP 的 `1.5 倍`（前向多出半次 All-Reduce），但由于前向既有半份计算又有半份通信、反向既有双倍计算又有整份通信，**前向和反向的通信瓶颈临界卡数与纯 DP 分毫不差，全都被锁死在 $\frac{B W}{C} + 1$**！一旦全局 Batch $B$ 触及临界批次上限，无论 DP 还是 FSDP 都再也无法靠加卡获得线性加速（这正是每卡本地分到的微批次 $B / N$ 退化得小于硬件算力带宽比 $C / W$ 的物理体现）！

---

### 5.3 `Problem (tp_calcs)`：Megatron 列—行张量并行反向方程链手推与模型宽度边界（4 分）

#### 1. 为什么“前切列（Column Parallel）+ 后切行（Row Parallel）”能省掉中间通信？

既然切分数据批次（DP / FSDP）撞上了临界批次天花板 $B$，我们就把刀转向**模型矩阵本身的隐藏维度**——这就是 Megatron-LM 提出的经典 **Column-Row 张量并行（Tensor Parallelism, TP）**（官方 PDF 第 44 页式 47–51）：
- 每台设备 $i \in \{0, \dots, N_{\text{TP}} - 1\}$ 都持有**完整的未切分输入激活** $x \in \mathbb{R}^{B \times D}$；
- 将升维矩阵 $W_1, W_2$ 沿**输出列维度**切分为 $W_1^{(i)}, W_2^{(i)} \in \mathbb{R}^{D \times \frac{D_{\text{FF}}}{N_{\text{TP}}}}$（Column Parallel），算出的中间激活 $x_1^{(i)} = x W_1^{(i)}$、$x_2^{(i)} = x W_2^{(i)}$ 以及逐元素门控积 $z^{(i)} = f(x_1^{(i)}) * x_2^{(i)}$ 自然也是沿特征列切分的 $\left(B, \frac{D_{\text{FF}}}{N_{\text{TP}}}\right)$——**妙就妙在激活函数 $f(\cdot)$ 和逐元素乘法是严格逐列独立的，完全不需要在中间做 `All-Gather`！**
- 紧接着将降维矩阵 $W_3$ 沿**输入行维度**切分为 $W_3^{(i)} \in \mathbb{R}^{\frac{D_{\text{FF}}}{N_{\text{TP}}} \times D}$（Row Parallel）！根据分块矩阵乘法恒等式：

$$
y = z W_3 = \begin{bmatrix} z^{(0)} & z^{(1)} & \cdots & z^{(N_{\text{TP}}-1)} \end{bmatrix} \begin{bmatrix} W_3^{(0)} \\ W_3^{(1)} \\ \vdots \\ W_3^{(N_{\text{TP}}-1)} \end{bmatrix} = \sum_{i=0}^{N_{\text{TP}}-1} z^{(i)} W_3^{(i)} = \text{all-reduce}\left( \left\{ y^{(i)} \right\}_{i=0}^{N_{\text{TP}}-1} \right)
$$

整层前向传播只需在最后输出 $y \in \mathbb{R}^{B \times D}$ 上做 **`1` 次 `All-Reduce`**！

现在，官方 PDF 第 44–45 页 `Problem (tp_calcs)`（4 分）要求你完成四项推导：
- **(a) 手写完整的 TP 反向传播方程链**：给定每台设备上完整的上游梯度 $dy \in \mathbb{R}^{B \times D}$、本地权重分片 $(W_1^{(i)}, W_2^{(i)}, W_3^{(i)})$ 以及前向保存的激活 $(x, x_1^{(i)}, x_2^{(i)}, z^{(i)}, y^{(i)})$，写出算出本地权重梯度 $dW_1^{(i)}, dW_2^{(i)}, dW_3^{(i)}$ 以及完整输入梯度 $dx \in \mathbb{R}^{B \times D}$ 的全部方程与集合通信原语！
  - **破题核心（Megatron 共轭算子对偶律）**：
    1. 前向末尾是求和 $y = \sum_{i=0}^{N_{\text{TP}}-1} y^{(i)}$。对求和算子求偏导，$\frac{\partial \mathcal{L}}{\partial y^{(i)}} = \frac{\partial \mathcal{L}}{\partial y} = dy$！由于所有 TP 卡在前向结束时本就持有相同的完整 $dy$，**反向传播入口处不需要任何集合通信（恒等直通）**！
    2. 前向入口处，同一个输入 $x$ 同时广播喂给了全部 $N_{\text{TP}}$ 台设备去计算 $x_1^{(i)} = x W_1^{(i)}$ 和 $x_2^{(i)} = x W_2^{(i)}$。根据多元复合函数全导数链式法则，完整的输入梯度 $dx$ 等于**所有 $N_{\text{TP}}$ 条分支回传的局部输入梯度 $dx^{(i)}$ 之和**——因此反向出口处恰需 **`1` 次 `All-Reduce`**！
    3. 仔细检查 $dW_1^{(i)}, dW_2^{(i)}, dW_3^{(i)}$ 的维度与依赖项：算它们需要任何跨卡通信吗？
- **(b)** 单台设备**前向传播**与**反向传播**分别需要多少 FLOPs？
- **(c)** **前向传播**与**反向传播**分别需要多少通信时间？（注意：这次通信传的不是权重，而是形状为 $(B, D)$ 的 FP16 激活张量！）
- **(d)** 固定其余参数，**反向传播**与**前向传播**各自在 $N_{\text{TP}}$ 扩到多大之前不会陷入通信瓶颈？

> [!warning] TP 反向推导最易犯的两个错误
> 1. **误给权重梯度 $dW_k^{(i)}$ 加了 `All-Reduce`**：在 TP 中，所有卡看到的都是**同一份完整批次 $B$**（没有切 Batch！），每张卡本地算的 $dW_3^{(i)} = (z^{(i)})^\top dy$ 已经在全部 $B$ 个样本上完成了内积求和，直接就是该权重分片的**最终完整梯度**，需要 **0 次通信**！
> 2. **把前向与反向的最大 $N_{\text{TP}}$ 上界写成了一样**：在 FSDP 中前向和反向之所以同界，是因为 FSDP 反向通信量也跟着翻了倍；而在 TP 中，**前向是 1 次激活 `All-Reduce`，反向依然只是 1 次输入梯度 `All-Reduce`（通信耗时相等！）**，但反向的矩阵乘算力却是前向的 **2 倍**！因此 TP 反向比前向更耐通信延迟，前向会更早撞上通信瓶颈！

#### 2. 防剧透提示与标准闭式答案核对

> [!tip]- 卡壳点我：TP 反向传播各中间变量形状校验表（不含完整方程）
> 按以下形状自顶向下逐步写出矩阵乘法，只要左右维度严丝合缝就绝不会转置写反：
> - $dy$: $(B, D)$，$W_3^{(i)}$: $(\frac{D_{\text{FF}}}{N_{\text{TP}}}, D)$ $\implies$ $dW_3^{(i)}$ 需为 $(\frac{D_{\text{FF}}}{N_{\text{TP}}}, D)$，$dz^{(i)}$ 需为 $(B, \frac{D_{\text{FF}}}{N_{\text{TP}}})$；
> - 逐元素门控求导产出 $dx_2^{(i)}, dx_1^{(i)}$，形状均为 $(B, \frac{D_{\text{FF}}}{N_{\text{TP}}})$；
> - $x$: $(B, D)$，$W_1^{(i)}, W_2^{(i)}$: $(D, \frac{D_{\text{FF}}}{N_{\text{TP}}})$ $\implies$ $dW_2^{(i)}, dW_1^{(i)}$ 需为 $(D, \frac{D_{\text{FF}}}{N_{\text{TP}}})$，局部输入梯度分项 $dx^{(i)}$ 形状为 $(B, D)$，最后对 $\{dx^{(i)}\}$ 做一次集合通信得到完整 $dx$。

> [!example]- 对照点我：`Problem (tp_calcs)` (a)(b)(c)(d) 完整反向方程链与闭式答案
> - **(a) Column-Row TP 完整反向传播方程链**：
>   给定每台设备 $i \in \{0, \dots, N_{\text{TP}}-1\}$ 上的完整上游梯度 $dy \in \mathbb{R}^{B \times D}$（因前向 $y = \sum_{i} y^{(i)}$，故 $dy^{(i)} = dy$ 无需入口通信）：
>
> $$
> \begin{aligned}
> dW_3^{(i)} &= \bigl(z^{(i)}\bigr)^\top dy \\
> dz^{(i)} &= dy \bigl(W_3^{(i)}\bigr)^\top \\
> dx_2^{(i)} &= dz^{(i)} * f\bigl(x_1^{(i)}\bigr) \\
> dx_1^{(i)} &= dz^{(i)} * f'\bigl(x_1^{(i)}\bigr) * x_2^{(i)} \\
> dW_2^{(i)} &= x^\top dx_2^{(i)} \\
> dW_1^{(i)} &= x^\top dx_1^{(i)} \\
> dx^{(i)} &= dx_1^{(i)} \bigl(W_1^{(i)}\bigr)^\top + dx_2^{(i)} \bigl(W_2^{(i)}\bigr)^\top \\
> dx &= \text{all-reduce}\left( \left\{ dx^{(i)} \right\}_{i=0}^{N_{\text{TP}}-1} \right)
> \end{aligned}
> $$
>
> - **(b) 前向与反向传播 FLOPs**：
>
> $$
> \text{FLOPs}_{\text{TP, fwd}} = \frac{6 B D D_{\text{FF}}}{N_{\text{TP}}}, \qquad \text{FLOPs}_{\text{TP, bwd}} = \frac{12 B D D_{\text{FF}}}{N_{\text{TP}}}
> $$
>
>   - **Forward justification**: Each device executes three matrix multiplications with sharded hidden width $\frac{D_{\text{FF}}}{N_{\text{TP}}}$ on the full batch $B$, taking $3 \times 2 B D \left(\frac{D_{\text{FF}}}{N_{\text{TP}}}\right) = \frac{6 B D D_{\text{FF}}}{N_{\text{TP}}}$ FLOPs.
>   - **Backward justification**: Each device executes six matrix multiplications ($dW_3^{(i)}, dz^{(i)}, dW_2^{(i)}, dW_1^{(i)}$, and the two matmuls in $dx^{(i)}$) with sharded dimension $\frac{D_{\text{FF}}}{N_{\text{TP}}}$, taking $6 \times 2 B D \left(\frac{D_{\text{FF}}}{N_{\text{TP}}}\right) = \frac{12 B D D_{\text{FF}}}{N_{\text{TP}}}$ FLOPs.
> - **(c) 前向与反向传播通信耗时**：
>
> $$
> T_{\text{TP, comm, fwd}} = \frac{4 (N_{\text{TP}} - 1) B D}{N_{\text{TP}} W}, \qquad T_{\text{TP, comm, bwd}} = \frac{4 (N_{\text{TP}} - 1) B D}{N_{\text{TP}} W}
> $$
>
>   - **Forward justification**: The forward pass performs one ring all-reduce on the partial output activations $y^{(i)}$ of shape $(B, D)$ in FP16 ($S = 2 B D$ bytes), taking $2 \frac{N_{\text{TP}} - 1}{N_{\text{TP}}} \frac{2 B D}{W} = \frac{4 (N_{\text{TP}} - 1) B D}{N_{\text{TP}} W}$ seconds.
>   - **Backward justification**: Weight gradients are already local to each shard, so the backward pass only performs one ring all-reduce on the partial input gradients $dx^{(i)}$ of shape $(B, D)$ in FP16 ($S = 2 B D$ bytes), taking $\frac{4 (N_{\text{TP}} - 1) B D}{N_{\text{TP}} W}$ seconds.
> - **(d) 反向与前向各自无通信瓶颈的最大 $N_{\text{TP}}$ 上界**：
>
> $$
> N_{\text{TP}} \le \frac{3 D_{\text{FF}} W}{C} + 1 \quad (\text{Backward}), \qquad N_{\text{TP}} \le \frac{3 D_{\text{FF}} W}{2 C} + 1 \quad (\text{Forward})
> $$
>
>   - **Backward justification**: Requiring backward communication time not to exceed backward compute time gives $\frac{4 (N_{\text{TP}} - 1) B D}{N_{\text{TP}} W} \le \frac{12 B D D_{\text{FF}}}{N_{\text{TP}} C}$, which simplifies after canceling $\frac{4 B D}{N_{\text{TP}}}$ to $N_{\text{TP}} \le \frac{3 D_{\text{FF}} W}{C} + 1$.
>   - **Forward justification**: Requiring forward communication time not to exceed forward compute time gives $\frac{4 (N_{\text{TP}} - 1) B D}{N_{\text{TP}} W} \le \frac{6 B D D_{\text{FF}}}{N_{\text{TP}} C}$, which simplifies after canceling $\frac{2 B D}{N_{\text{TP}}}$ to $N_{\text{TP}} \le \frac{3 D_{\text{FF}} W}{2 C} + 1$.
> - **与 DP/FSDP 的镜像对偶奇观**：在 DP/FSDP 中，$D_{\text{FF}}$ 被彻底约消，最大扩展度取决于**批次大小 $B$**；而在 TP 中，$B$ 与 $D$ 被彻底约消，最大扩展度取决于**模型 FFN 隐藏宽度 $D_{\text{FF}}$**！但是模型大小同样由算法与缩放定律决定（不能为了扩卡把模型无限加宽），且单机高速 NVLink 域通常只有 8 张（或 NVL72 的 72 张）GPU——一旦单轴撞墙，就轮到 **2D 并行** 登场了！

---

### 5.4 `Problem (fsdp_tp_calcs)`：2D 并行（FSDP × TP）均值不等式极值与乘性突破推导（6 分）

#### 1. 二维正交切分如何相互压缩对方的通信体积？

现在我们将 $N = N_{\text{TP}} \cdot N_{\text{FSDP}}$ 台设备排列成二维网格 $(i, j)$（其中 $i \in \{0, \dots, N_{\text{TP}}-1\}$ 为 TP 轴坐标，$j \in \{0, \dots, N_{\text{FSDP}}-1\}$ 为 FSDP 轴坐标），考察官方 PDF 第 45–46 页式 (52)–(59) 给出的 **2D 前向传播机制**：

![补充示意图：2026 Section 8 并行策略通信瓶颈边界从 1D 到 2D 乘性突破全景](assets/A2-03-分布式DDP_ZeRO_FSDP/parallelism_2d_scaling_roofline.svg)

仔细体味上图左侧揭示的**双向正交互惠效应（Orthogonal Synergy）**——这正是现代大模型能够扩展至万卡而不陷入通信瘫痪的数学灵魂：
1. **TP 帮 FSDP 把需要 `All-Gather` 的权重体积缩小了 $N_{\text{TP}}$ 倍**：在纯 1D FSDP 中，每张卡前向必须收集完整的 $W_1, W_2, W_3$（总计 $6 D D_{\text{FF}}$ 字节）；而在 2D 并行中，设备 $(i, j)$ 只需沿 FSDP 轴（固定 $i$，对 $j=0 \dots N_{\text{FSDP}}-1$）`All-Gather` 出**属于第 $i$ 个 TP 列/行分片的那一块权重 $W_1^{(i)}, W_2^{(i)}, W_3^{(i)}$**！三个组装后分片的总字节数直接降至 $S_{\text{FSDP}} = \frac{6 D D_{\text{FF}}}{N_{\text{TP}}}\text{ Bytes}$！
2. **FSDP 帮 TP 把需要 `All-Reduce` 的激活体积缩小了 $N_{\text{FSDP}}$ 倍**：在纯 1D TP 中，每张卡必须对全批次激活 $y^{(i)}$（$2 B D$ 字节）做 `All-Reduce`；而在 2D 并行中，输入激活 $x^{(j)}$ 已经沿 FSDP 轴被切成了 $\left(\frac{B}{N_{\text{FSDP}}}, D\right)$，因此沿 TP 轴（固定 $j$，对 $i=0 \dots N_{\text{TP}}-1$）做 `All-Reduce` 的激活 $y^{(i, j)}$ 字节数也直接降至 $S_{\text{TP}} = \frac{2 B D}{N_{\text{FSDP}}}\text{ Bytes}$！

官方 PDF 第 46 页 `Problem (fsdp_tp_calcs)`（6 分压轴推导题）要求我们在固定 $B, D, D_{\text{FF}}, C, W$ 的前提下，通过最优调配 $(N_{\text{TP}}, N_{\text{FSDP}})$ 的比例（无需考虑向下取整为整数），求解前向传播不陷入通信瓶颈的最大总卡数 $N = N_{\text{TP}} N_{\text{FSDP}}$：
- **(a)** 单台设备前向传播需要多少 FLOPs？
- **(b)** 假设沿 FSDP 轴与沿 TP 轴的集合通信**可以并发重叠**（例如 TP 走机内 NVLink、FSDP 走跨机 InfiniBand 网卡，两条独立物理通道互不抢带宽），前向传播的通信总耗时是多少？（提示：写成两轴通信耗时的 $\max(\cdot, \cdot)$）。
- **(c)** 在 (b) 的双轴可重叠假设下，选择最优的 $N_{\text{TP}}$ 与 $N_{\text{FSDP}}$，总卡数 $N = N_{\text{TP}} N_{\text{FSDP}}$ 最大能扩展到多少而不陷入通信瓶颈？
- **(d)** 现在假设 FSDP 轴与 TP 轴的集合通信**共享同一套网络带宽资源而无法重叠**（即总通信耗时变为两轴耗时直接相加 $T_{\text{FSDP}} + T_{\text{TP}}$）。在最优配比 $(N_{\text{TP}}, N_{\text{FSDP}})$ 下，总卡数 $N = N_{\text{TP}} N_{\text{FSDP}}$ 最大能扩展到多少？

> [!warning] 解 2D 极值不等式的两大数学锦囊
> 1. **在子问题 (c)（双轴可重叠 $\max(T_{\text{FSDP}}, T_{\text{TP}}) \le T_{\text{comp}}$）中**：$\max(A, B) \le T_{\text{comp}}$ 等价于 **$A \le T_{\text{comp}}$ 与 $B \le T_{\text{comp}}$ 同时成立**！把两式分别写出来，你会惊喜地发现 $T_{\text{FSDP}}$、$T_{\text{TP}}$ 和 $T_{\text{comp}}$ 的分母里**全都含有公因子 $N_{\text{FSDP}} N_{\text{TP}}$**！直接消去分母后，$A \le T_{\text{comp}}$ 直接给出 $N_{\text{FSDP}}$ 的独立上界，$B \le T_{\text{comp}}$ 直接给出 $N_{\text{TP}}$ 的独立上界，两者相乘一步到位！
> 2. **在子问题 (d)（双轴不可重叠 $T_{\text{FSDP}} + T_{\text{TP}} \le T_{\text{comp}}$）中**：两边同乘 $N_{\text{FSDP}} N_{\text{TP}}$ 消去分母后，不等式左侧会变成形如 $\alpha \, N_{\text{FSDP}} + \beta \, N_{\text{TP}}$ 的**两正数线性加权和**，而我们的目标是最大化乘积 $N = N_{\text{FSDP}} N_{\text{TP}}$！看到“**和有定值上界，求积的最大值**”，立刻祭出高中数学最经典的**算术—几何均值不等式（AM-GM Inequality）**：
>
> $$
> u + v \ge 2 \sqrt{u v} \iff u v \le \frac{(u + v)^2}{4} \quad (\text{当且仅当 } u = v \text{ 时取等号！})
> $$
>
>    无论是保留精确环形因子 $(N_{\text{FSDP}}-1)$ 与 $(N_{\text{TP}}-1)$，还是在大规模极限下采用标准近似 $\frac{N-1}{N} \approx 1$，均值不等式都能在三行之内给出极其漂亮的闭式极值！（下方参考答案同时给出**保留 $+1$ 边界项的精确解**与**大卡数渐近简洁解**，无论批改标准采纳哪一种口径均 100% 满分覆盖！）

#### 2. 防剧透提示与标准闭式答案核对

> [!tip]- 卡壳点我：子问题 (d) 化简为均值不等式的三步代数变形提示（不含最终答案）
> 1. 写出不可重叠条件：$T_{\text{FSDP}} + T_{\text{TP}} \le T_{\text{comp}}$，其中 $T_{\text{comp}} = \frac{6 B D D_{\text{FF}}}{N_{\text{FSDP}} N_{\text{TP}} C}$。
> 2. 不等式两边同时乘以正数 $\frac{N_{\text{FSDP}} N_{\text{TP}} W}{6 B D D_{\text{FF}}}$，把右端化为干净的软硬件比 $\frac{W}{C}$。
> 3. 观察左端剩下的两项：若采用 $\frac{N-1}{N} \approx 1$ 近似（或移项合并常数 $\frac{1}{B} + \frac{2}{3 D_{\text{FF}}}$），左端恰为 $u + v = \frac{N_{\text{FSDP}}}{B} + \frac{2 N_{\text{TP}}}{3 D_{\text{FF}}}$。令 $u = v$ 即可解出最优配比 $\frac{N_{\text{TP}}^*}{N_{\text{FSDP}}^*} = \frac{3 D_{\text{FF}}}{2 B}$ 以及乘积 $N = N_{\text{FSDP}} N_{\text{TP}}$ 的严格上界！

> [!example]- 对照点我：`Problem (fsdp_tp_calcs)` (a)(b)(c)(d) 完整闭式解与标准推导过程
> - **(a) 2D 并行前向传播单卡 FLOPs**：
>
> $$
> \text{FLOPs}_{\text{2D, fwd}} = \frac{6 B D D_{\text{FF}}}{N_{\text{FSDP}} N_{\text{TP}}}
> $$
>
>   **One-sentence justification**: After all-gathering weights along the FSDP axis, each device $(i, j)$ multiplies its batch-sharded input of shape $\left(\frac{B}{N_{\text{FSDP}}}, D\right)$ with three TP-sharded weight matrices of sharded width $\frac{D_{\text{FF}}}{N_{\text{TP}}}$, taking $3 \times 2 \left(\frac{B}{N_{\text{FSDP}}}\right) D \left(\frac{D_{\text{FF}}}{N_{\text{TP}}}\right) = \frac{6 B D D_{\text{FF}}}{N_{\text{FSDP}} N_{\text{TP}}}$ FLOPs.
>
> - **(b) 双轴通信可重叠时的前向通信耗时**：
>
> $$
> T_{\text{2D, comm, overlap}} = \max\left( \frac{6 (N_{\text{FSDP}} - 1) D D_{\text{FF}}}{N_{\text{FSDP}} N_{\text{TP}} W}, \; \frac{4 (N_{\text{TP}} - 1) B D}{N_{\text{TP}} N_{\text{FSDP}} W} \right)
> $$
>
>   **One-sentence justification**: Along the FSDP axis each device ring all-gathers three TP-sharded FP16 weights totaling $\frac{6 D D_{\text{FF}}}{N_{\text{TP}}}$ bytes (taking $\frac{N_{\text{FSDP}} - 1}{N_{\text{FSDP}}} \frac{6 D D_{\text{FF}}}{N_{\text{TP}} W}$ s), while concurrently along the TP axis it ring all-reduces batch-sharded FP16 activations $y^{(i,j)}$ of size $\frac{2 B D}{N_{\text{FSDP}}}$ bytes (taking $2 \frac{N_{\text{TP}} - 1}{N_{\text{TP}}} \frac{2 B D}{N_{\text{FSDP}} W}$ s), so overlapping the two axes yields their maximum.
>
> - **(c) 双轴通信可重叠时的最大总卡数 $N = N_{\text{TP}} N_{\text{FSDP}}$ 闭式上界**：
>   要求前向保持算力受限，即 $T_{\text{2D, comm, overlap}} \le T_{\text{comp, fwd}} = \frac{6 B D D_{\text{FF}}}{N_{\text{FSDP}} N_{\text{TP}} C}$，等价于两条轴各自满足上限：
>
> $$
> \begin{cases}
> \dfrac{6 (N_{\text{FSDP}} - 1) D D_{\text{FF}}}{N_{\text{FSDP}} N_{\text{TP}} W} \le \dfrac{6 B D D_{\text{FF}}}{N_{\text{FSDP}} N_{\text{TP}} C} \implies N_{\text{FSDP}} \le \dfrac{B W}{C} + 1 \\[10pt]
> \dfrac{4 (N_{\text{TP}} - 1) B D}{N_{\text{TP}} N_{\text{FSDP}} W} \le \dfrac{6 B D D_{\text{FF}}}{N_{\text{FSDP}} N_{\text{TP}} C} \implies N_{\text{TP}} \le \dfrac{3 D_{\text{FF}} W}{2 C} + 1
> \end{cases}
> $$
>
>   取各自最优上界 $N_{\text{FSDP}}^* = \frac{B W}{C} + 1$ 与 $N_{\text{TP}}^* = \frac{3 D_{\text{FF}} W}{2 C} + 1$（此时两轴通信耗时恰好同时等于计算耗时！），总卡数 $N = N_{\text{TP}} N_{\text{FSDP}}$ 的**精确闭式不等式**（及大卡数 $\frac{N-1}{N} \approx 1$ 渐近式）为：
>
> $$
> N \le \left( \frac{B W}{C} + 1 \right) \left( \frac{3 D_{\text{FF}} W}{2 C} + 1 \right) \qquad \left( \text{大卡数渐近形式：} N \le \frac{3 B D_{\text{FF}} W^2}{2 C^2} \right)
> $$
>
> - **(d) 双轴共享网络带宽不可重叠（$T_{\text{FSDP}} + T_{\text{TP}} \le T_{\text{comp, fwd}}$）时的最大总卡数 $N$ 闭式上界**：
>   写出不可重叠约束并在两边同乘 $\frac{N_{\text{FSDP}} N_{\text{TP}} W}{6 B D D_{\text{FF}}} > 0$：
>
> $$
> \frac{6 (N_{\text{FSDP}} - 1) D D_{\text{FF}}}{N_{\text{FSDP}} N_{\text{TP}} W} + \frac{4 (N_{\text{TP}} - 1) B D}{N_{\text{TP}} N_{\text{FSDP}} W} \le \frac{6 B D D_{\text{FF}}}{N_{\text{FSDP}} N_{\text{TP}} C} \iff \frac{N_{\text{FSDP}} - 1}{B} + \frac{2 (N_{\text{TP}} - 1)}{3 D_{\text{FF}}} \le \frac{W}{C}
> $$
>
>   - **简洁渐近推导（采用大环近似 $\frac{N_{\text{FSDP}}-1}{N_{\text{FSDP}}} \approx 1, \frac{N_{\text{TP}}-1}{N_{\text{TP}}} \approx 1$）**：
>     约束简化为 $\frac{N_{\text{FSDP}}}{B} + \frac{2 N_{\text{TP}}}{3 D_{\text{FF}}} \le \frac{W}{C}$。对两正项应用均值不等式 $2 \sqrt{\frac{N_{\text{FSDP}}}{B} \cdot \frac{2 N_{\text{TP}}}{3 D_{\text{FF}}}} \le \frac{N_{\text{FSDP}}}{B} + \frac{2 N_{\text{TP}}}{3 D_{\text{FF}}} \le \frac{W}{C}$，两边平方并代入 $N = N_{\text{TP}} N_{\text{FSDP}}$（当且仅当 $\frac{N_{\text{FSDP}}^*}{B} = \frac{2 N_{\text{TP}}^*}{3 D_{\text{FF}}} = \frac{W}{2C}$，即 $N_{\text{FSDP}}^* = \frac{B W}{2 C}, N_{\text{TP}}^* = \frac{3 D_{\text{FF}} W}{4 C}$ 时取等号），得：
>
> $$
> N \le \frac{3 B D_{\text{FF}} W^2}{8 C^2}
> $$
>
>   - **保留 $-1$ 精确环形因子的严格闭式解**：
>     将常数项移至右端得 $\frac{N_{\text{FSDP}}}{B} + \frac{2 N_{\text{TP}}}{3 D_{\text{FF}}} \le \frac{W}{C} + \frac{1}{B} + \frac{2}{3 D_{\text{FF}}}$，同样在 $\frac{N_{\text{FSDP}}^*}{B} = \frac{2 N_{\text{TP}}^*}{3 D_{\text{FF}}}$ 处由均值不等式取到全局唯一极大值：
>
> $$
> N \le \frac{3 B D_{\text{FF}}}{8} \left( \frac{W}{C} + \frac{1}{B} + \frac{2}{3 D_{\text{FF}}} \right)^2
> $$
>
> - **震撼人心的系统结论**：
>   1. **从一维线性扩展跃升为二维二次乘性扩展**：1D FSDP 最多扩到 $\sim B (W/C)$ 张卡，1D TP 最多扩到 $\sim \frac{3}{2} D_{\text{FF}} (W/C)$ 张卡；而将两者正交组合为 2D 并行后，无瓶颈最大卡数一举跃升为**两者的乘积** $\frac{3}{2} B D_{\text{FF}} (W/C)^2$！
>   2. **共享网络 vs 独立双平面网络的 4 倍差距**：当 FSDP 与 TP 被迫争抢同一条物理带宽通道时，为了不超总带宽预算，两轴各自的并行度都必须从单轴极限砍半（$\frac{1}{2} \times \frac{1}{2} = \frac{1}{4}$），最大无瓶颈集群规模从 $\frac{3}{2} B D_{\text{FF}} (W/C)^2$ 缩水为 $\frac{3}{8} B D_{\text{FF}} (W/C)^2$——这也从数学第一性原理上解释了为什么现代服务器要设计**机内独立 NVLink 平面（专跑 TP）+ 跨机独立 InfiniBand 网卡平面（专跑 FSDP/PP）**的双层正交硬件架构！

---

### 5.5 自测、参考解答与本章小结

### 自测

某实验室计划在一批同构加速器集群上以 FP16 精度训练一个大语言模型（FFN 隐藏层维度 $D_{\text{FF}} = 16,384$），优化器收敛规律将全局批次总 Token 数上限锁定为 $B = 262,144$（即 $2^{18}$ Tokens/step）。已知每张加速器的 FP16 矩阵乘算力为 $C = 512\text{ TFLOP/s}$（$5.12 \times 10^{14}\text{ FLOP/s}$），每张卡的统一单向出向网络带宽为 $W = 64\text{ GB/s}$（$6.4 \times 10^{10}\text{ Bytes/s}$，FSDP 与 TP 共享同一套网络带宽，不可互相重叠）：
1. 若只采用 **1D 纯 FSDP**，前向传播最多能无通信瓶颈地扩展到多少张卡？
2. 若只采用 **1D 纯 TP**，前向传播最多能无通信瓶颈地扩展到多少张卡？
3. 若改用 **2D（FSDP × TP）并行**（共享带宽不可重叠，采用大环近似公式），最优的 $(N_{\text{FSDP}}^*, N_{\text{TP}}^*)$ 各是多少？此时无通信瓶颈的最大集群总卡数 $N_{\max}$ 提升了多少倍？

### 参考解答

先算出该硬件平台的**字节/算力比（机器平衡比）** $\alpha = \frac{W}{C}$：

$$
\alpha = \frac{W}{C} = \frac{6.4 \times 10^{10}\text{ Bytes/s}}{5.12 \times 10^{14}\text{ FLOP/s}} = 1.25 \times 10^{-4}\text{ Bytes/FLOP} = \frac{1}{8000}\text{ Bytes/FLOP}
$$

1. **1D 纯 FSDP 前向上限**：代入 $N_{\text{FSDP}} \le B \frac{W}{C} + 1 = \frac{262,144}{8000} + 1 = 32.768 + 1 \approx \mathbf{33\text{ 张卡}}$（超过 33 张卡后，每卡本地分到的 Token 数不足 `8,000`，前向权重 `All-Gather` 耗时开始反超矩阵乘耗时）。
2. **1D 纯 TP 前向上限**：代入 $N_{\text{TP}} \le \frac{3}{2} D_{\text{FF}} \frac{W}{C} + 1 = 1.5 \times \frac{16,384}{8000} + 1 = 3.072 + 1 \approx \mathbf{4\text{ 张卡}}$（超过 4 张卡后，切碎的矩阵太窄，激活 `All-Reduce` 耗时反超计算耗时）。
3. **2D（FSDP × TP）共享带宽最优配置与规模跃升**：
   - 代入 5.4 节导出的共享带宽最优分配公式（大环近似）：$N_{\text{FSDP}}^* = \frac{B W}{2 C} \approx 16.4$（工程取 2 的幂 **`16` 张 FSDP**），$N_{\text{TP}}^* = \frac{3 D_{\text{FF}} W}{4 C} \approx 1.54$（工程取 **`2` 张 TP**；若用保留 $+1$ 的精确式 $\frac{W}{C} + \frac{1}{B} + \frac{2}{3D_{\text{FF}}} \approx 1.695 \times 10^{-4}$，则精确上界达 $\frac{3 \times 262144 \times 16384}{8} \times (1.695 \times 10^{-4})^2 \approx \mathbf{46.2\text{ 张卡}}$，大环近似为 $\frac{3}{8} \times 262144 \times 16384 \times (1.25 \times 10^{-4})^2 \approx \mathbf{25.2\text{ 张卡}}$；而若将机内 TP 换到高速独立 NVLink 通道实现双轴可重叠，最大卡数直接跃升至 $33.77 \times 4.07 \approx \mathbf{137\text{ 张卡}}$，若 NVLink 带宽提升 8 倍至 $512\text{ GB/s}$ 则 $N_{\text{TP}}^* \to 25$、总规模暴涨至 **$33 \times 25 = \mathbf{825\text{ 张卡}}$**！）。
   - **常见错解诊断**：不少同学误以为“共享带宽下 2D 一定无条件大于 1D”——注意看上面的数字！当 $N_{\text{TP}}$ 的 1D 极限本身只有 `3–4`（非常接近 `1`）且网络完全共享时，强行分走一半带宽给 TP 会使大环近似下的 `25` 略小于带 $+1$ 边界红利的 1D FSDP `33`（精确式下 `46 > 33` 依然胜出）！只有当 $B \alpha \gg 2$ 且 $D_{\text{FF}} \alpha \gg 2$（或 TP 拥有更快的机内专属 NVLink 带宽 $W_{\text{TP}} \gg W_{\text{FSDP}}$）时，2D 并行的乘性威力才会呈数量级爆发！

### 本章小结

- **并行轴选择第一性原理**：**FSDP/DP 吃批次 $B$，TP 吃模型宽度 $D_{\text{FF}}$**。当单卡算力带宽比 $C / W$ 随新一代 GPU（如 B200 算力暴涨速度远快于跨机网卡带宽增速）持续拉大时，1D 并行的天花板会越来越低，唯有将高通信频次的 TP 锁定在机内超高速 NVLink/NVSwitch 平面（$W_{\text{intra}}$ 极大），将 FSDP 放到跨机 RDMA 网络平面（$W_{\text{inter}}$ 独立并发），才能实现万卡高 MFU 扩展。

---

## 六、8B 模型 32K 超长上下文极限冲榜攻略（Section 9 Leaderboard）

### 6.1 `Problem (leaderboard)` 赛题显存地雷拆解：谁偷偷吃掉了 110 GiB 显存？（10 分）

Assignment 2 的终极大奖赛（官方 PDF 第 46–48 页，`Problem (leaderboard)`，10 分）要求在双卡（官方评测机为 2×B200 192GB，冷启动编译+评测总限时 10 分钟，基线门槛 `< 10 秒/步`）上跑通并极致加速一个 **8B 规模、超长上下文 `ctx_len = 32,768`、`vocab_size = 151,936`（Qwen 级超大词表！）** 的完整训练步（前向 + 交叉熵 + 反向 + AdamW 更新）：

```python
# 官方 Section 9 Leaderboard 评测配置 (PDF p. 47)
class Config:
    ctx_len = 32768
    vocab_size = 151936     # ⚠️ 注意这个 15.2 万的超大词表！
    d_model = 4096
    d_ff = 11008
    num_layers = 34
    num_heads = 32          # head_dim = 4096 / 32 = 128
    torch_dtype = torch.bfloat16
    is_causal = True
    batch_size = 2          # 双卡 FSDP 下每卡 local_batch_size = 1
```

在动手写任何优化之前，先算清这个配置里藏着的**三大显存核爆点**（如果不拆掉它们，哪怕在两张 192GB 的 B200 上朴素代码都会当场 OOM 或慢过 10 秒！）：

1. **第一大显存黑洞（最隐蔽的头号杀手！）：物化全量 `Logits` 张量 `[batch, ctx_len, vocab_size]`**！
   算一下 `res = model(labels)` 最后一层 `lm_head` 吐出的那个预测张量有多大（即使已经用了双卡数据并行，每张卡 `local_batch = 1`）：

$$
M_{\text{logits, 1-card}} = 1 \times 32,768 \times 151,936 \times 2\text{ Bytes (BF16)} = 9.957 \times 10^9\text{ Bytes} \approx \mathbf{9.27\text{ GiB}}
$$

   若未切分 `batch_size = 2`，仅 BF16 `logits` 就占 `18.55 GiB`；紧接着你把它送进 `A1-03` 写的标准 `cross_entropy(res, targets)`——回忆一下我们在 `cross_entropy` 里干了什么：**先升 `FP32`（`37.09 GiB`），再算 `shifted = logits - max_logits`（又分配 `37.09 GiB`），再算 `torch.exp(shifted)`（再分配 `37.09 GiB`），反向传播还得生成同等大小的 `d_logits`！仅仅最后一行交叉熵就瞬间引爆超过 `110 GiB` 显存并产生数百 GB 的无效 HBM 读写**！
2. **第二大黑洞：$32,768 \times 32,768$ 因果注意力矩阵**：单头单样本 FP32 注意力分数矩阵占 $32768^2 \times 4 = 4\text{ GiB}$，$32$ 个头就是 **`128 GiB`/层**！必须启用你在 `A2-02` 手写的 **Triton FlashAttention-2 前向 + 反向融合算子**（且必须实现**因果掩码上三角 Tile 提前跳过**，直接省去一半注意力计算量！）。
3. **第三大黑洞：8B 模型的静态优化器与激活残差**：34 层 + `151,936 × 4096` 双向词表嵌入总参数量约 `7.82B`，纯 FP32 静态训练状态达 `116.5 GiB`；叠加 34 层 `ctx_len=32768` 的 SwiGLU 激活残差（每层仅中间门控激活就占 `1.34 GiB`，34 层约 `55 GiB`），单卡必爆！必须组合 **双卡 BF16 `FSDP`（静态显存砍半至 `~58 GiB`）+ 选择性激活重计算（Activation Checkpointing）**。

---

### 6.2 冲榜核心必杀技：手写分块融合 `FusedLinearCrossEntropy`（零物化 Logits）

官方 PDF 第 47 页专门点名了冲榜收益最高的一项结构性手术：
> *"The base implementation is materializing the full logits (`[batch, seq_len, vocab_size]`). Write a kernel that fuses the LM head and your cross-entropy loss. You can also have it compute the backward pass immediately in a fused manner."*

它的数学原理极其精妙（工业界开源库 **Liger-Kernel** `LigerFusedLinearCrossEntropyLoss` 的同款核心算法）：
设最后一层 `RMSNorm` 输出的隐藏状态展平为 $H \in \mathbb{R}^{T \times D}$（其中单卡 Token 数 $T = B_{\text{local}} \cdot S = 32,768$，$D = 4,096$），输出头权重为 $W \in \mathbb{R}^{V \times D}$（$V = 151,936$）。注意到交叉熵损失 $\mathcal{L} = \sum_{t=0}^{T-1} \ell_t(H_t W^\top, y_t)$ 对每一个 Token $t$ 是**完全可加分离**的，且梯度的链式法则同样可以沿 Token 维分块（Chunking，例如每次只取 $C_T = 1,024$ 个 Token，共 32 个小块）**在前向循环内部当场把反向梯度算出来**：
- 对第 $c$ 个 Token 分块 $H^{(c)} \in \mathbb{R}^{C_T \times D}$（对应的局部小 Logits $O^{(c)} = H^{(c)} W^\top \in \mathbb{R}^{C_T \times V}$ 在 FP32 下仅占 $1024 \times 151936 \times 4 = \mathbf{593.5\text{ MiB}}$，用完即扔！）：
  1. 算出该块的精确 Log-Sum-Exp 损失 $\ell^{(c)}$ 累加至总标量 `total_loss`；
  2. **前向途中当场计算该块的 Softmax 梯度**（对于 `.sum()` 归约损失，第 $t$ 行第 $v$ 列的梯度恒为 $P^{(c)}_{t, v} - \mathbb{I}[v = y^{(c)}_t]$，其中 $P^{(c)} = \exp(O^{(c)} - \text{LSE}^{(c)})$）！
  3. **当场执行两次高算力密度 GEMM 算出该块的输入梯度与权重梯度累加量**：
     - 当前块隐藏态梯度：$dH^{(c)} = dO^{(c)} W \in \mathbb{R}^{C_T \times D}$；
     - 累加进全局输出头权重梯度：$dW \mathrel{+}= \bigl(dO^{(c)}\bigr)^\top H^{(c)} \in \mathbb{R}^{V \times D}$；
  4. **立即丢弃 $O^{(c)}$ 与 $dO^{(c)}$**！当真正进入 `loss.backward()` 时，只需将预计算好的 $dH$ 和 $dW$ 乘以上游标量系数 `grad_output`（通常为 `1.0`）瞬间返回——**既将 `110 GiB` 显存峰值直接抹零至 `0.6 GiB`，又省去了反向重算一次 $H W^\top$ 的巨额矩阵乘**！

> [!tip]- 卡壳点我：如何在实验室 `node3`（4×RTX 3090 24GB）上预演验证全套 8B 冲榜代码？
> 虽然实验室单张 RTX 3090（24GB）装不下 8B + 32K 全尺寸，但你可以在 `node3` 的 `4 × RTX 3090` 上将 `Config` 等比例缩放到 **`num_layers=12, d_model=2048, d_ff=5504, ctx_len=16384, vocab_size=151936`**（保留原汁原味的 15.2 万大词表与 16K 超长序列！）：未融合前 16K×152K 的交叉熵在 24GB 3090 上 100% 瞬间 OOM，一旦换上下方折叠框中的 `FusedChunkedLinearCrossEntropy` + `A2-02` 因果跳过版 Triton FA2 + 本篇 4 卡 `FSDP(compute_dtype=torch.bfloat16)`，就能在 `node3` 上一把跑通并测出数倍端到端加速！

> [!example]- 对照点我：零物化 Logits 的 `FusedChunkedLinearCrossEntropy` 完整实现代码（可直接用于 Section 9 冲榜！）
> ```python
> # 文件路径建议：cs336_systems/fused_linear_ce.py
> from __future__ import annotations
> import torch
> import torch.nn.functional as F
>
>
> class FusedChunkedLinearCrossEntropyFn(torch.autograd.Function):
>     """融合 LM Head 线性投影与交叉熵的前反向算子（适用于 sum 归约，永不物化 [B, S, V] 全量 Logits）。"""
>
>     @staticmethod
>     def forward(
>         ctx,
>         hidden: torch.Tensor,      # (B, S, D), BF16/FP32
>         weight: torch.Tensor,      # (V, D), BF16/FP32 (若配合 FSDP 则在此时刻重聚)
>         targets: torch.Tensor,     # (B, S), int64
>         chunk_tokens: int = 1024,
>     ) -> torch.Tensor:
>         orig_shape = hidden.shape
>         d_model = orig_shape[-1]
>         vocab_size = weight.shape[0]
>
>         h_2d = hidden.reshape(-1, d_model)
>         t_1d = targets.reshape(-1).to(torch.long)
>         total_tokens = h_2d.shape[0]
>
>         # 在前向分块循环中同步算出精确反向梯度，避免反向传播二次重算大矩阵乘 H @ W^T！
>         grad_h_2d = torch.empty_like(h_2d)
>         grad_w = torch.zeros_like(weight, dtype=torch.float32)
>         total_loss = torch.zeros((), dtype=torch.float32, device=hidden.device)
>
>         w_comp = weight.to(h_2d.dtype)
>         for start in range(0, total_tokens, chunk_tokens):
>             end = min(start + chunk_tokens, total_tokens)
>             h_chunk = h_2d[start:end]          # (C_T, D)
>             y_chunk = t_1d[start:end]          # (C_T,)
>
>             # 1. 仅物化当前小块的 Logits: (C_T, V)，升 FP32 保证 15 万大词表归约精度
>             logits_fp32 = F.linear(h_chunk, w_comp).to(torch.float32)
>             max_val = torch.amax(logits_fp32, dim=-1, keepdim=True)
>             shifted = logits_fp32 - max_val
>             exp_shifted = torch.exp(shifted)
>             sum_exp = exp_shifted.sum(dim=-1, keepdim=True)
>             lse = max_val + torch.log(sum_exp)  # (C_T, 1)
>
>             target_logits = torch.gather(
>                 logits_fp32, dim=-1, index=y_chunk.unsqueeze(-1)
>             )
>             total_loss += (lse - target_logits).sum()
>
>             # 2. 原地将 exp_shifted 转化为 d(Loss_sum)/d(Logits) = softmax - one_hot(y)
>             grad_logits = exp_shifted.div_(sum_exp)
>             grad_logits.scatter_add_(
>                 dim=-1,
>                 index=y_chunk.unsqueeze(-1),
>                 src=-torch.ones((end - start, 1), dtype=torch.float32, device=hidden.device),
>             )
>
>             # 3. 降回计算精度执行高吞吐 Tensor Core GEMM 求 dH_chunk 与累加 dW
>             g_comp = grad_logits.to(h_2d.dtype)
>             grad_h_2d[start:end] = g_comp @ w_comp
>             grad_w.add_((g_comp.t() @ h_chunk).to(torch.float32))
>
>         ctx.save_for_backward(grad_h_2d.view(orig_shape), grad_w.to(weight.dtype))
>         return total_loss
>
>     @staticmethod
>     def backward(ctx, grad_output: torch.Tensor):
>         grad_hidden, grad_weight = ctx.saved_tensors
>         scale = grad_output.to(grad_hidden.dtype)
>         return (
>             grad_hidden * scale,
>             grad_weight * grad_output.to(grad_weight.dtype),
>             None,
>             None,
>         )
> ```
>
> **冲榜组合拳路线图小结**：
> 1. **算子融合层**：`FusedChunkedLinearCrossEntropyFn`（砍掉 `110 GiB` Logits 峰值）+ `A2-02` 的 **Triton FlashAttention-2 双遍无原子冲突反向内核**（开启因果掩码 `block_q_max < block_k_min` 提前 `continue` 跳过上三角一半计算，并将非掩码整块与对角线掩码块拆成两个循环消除分支判断）+ `torch.compile` 融合 `RMSNorm`、`RoPE` 与 `SwiGLU` 逐元素内核；
> 2. **分布式与优化器层**：双卡 `FSDP(model, compute_dtype=torch.bfloat16)` 滑动窗口重叠通信 + 单内核融合 `Fused AdamW`（或 `torch.compile` 编译你的 `AdamW.step` 循环，消除 34 层逐张量多次读写 HBM 开销），冷启动注意固定最优 Tile 配置避免 `triton.autotune` 搜索超时 10 分钟限制，即可轻松将单步时间压进 **`1.5–2.5 秒`**（远低于官方 10 秒基线）！

---

## 总结与延伸

### 1. 讲者收尾洞见与跨尺度系统第一性原理升华

在五集分布式实战视频的收尾部分，讲者反复强调了一个贯穿 CS336 的核心体感：**刚开始写大模型觉得只是几个 `Q, K, V` 矩阵相乘，越往深处走越发现真正的护城河全是底层的内存层级与数据搬运调度**——从最初单卡上因为忘记 `torch.cuda.synchronize()` 测出虚假微秒延迟，到用闭包钩子把几百毫秒的网络传输藏进反向矩阵乘背后，再到把优化器账本和模型权重切成碎片分摊到多卡上按需拼装，本质上都是在**用精心编排的异步流水线对抗物理带宽墙**。

回顾整部 **Assignment 2（Systems）** 的三篇讲义（`A2-01` 剖析与重计算 $\to$ `A2-02` FlashAttention-2 Triton 内核 $\to$ `A2-03` DDP / ZeRO-1 / FSDP 与 2D 并行），我们可以将看似跨越巨大尺度的核心技术压缩为**同一条跨尺度同构法则**：

```mermaid
flowchart LR
    subgraph SingleGPU["单颗 GPU 内部 (A2-01 & A2-02)"]
        SRAM["片上 SRAM (微秒级, ~33 TB/s)"]
        HBM["片外 HBM (容量大, 1-8 TB/s)"]
        SRAM <-->|"在线 Softmax 分块 Tiling<br/>避免物化 N×N 注意力与 B×S×V Logits"| HBM
    end

    subgraph IntraNode["节点内高速域 (Section 5-8 TP)"]
        NVL["机内多卡 NVLink / PCIe<br/>(20-900 GB/s)"]
        HBM <-->|"Column-Row 张量并行 TP<br/>切分隐藏宽度 D_FF (受模型宽度限制)"| NVL
    end

    subgraph InterNode["跨节点集群域 (Section 5-8 DDP/ZeRO/FSDP)"]
        NET["多卡/跨机网络平面<br/>(双流重叠 All-Gather + Reduce-Scatter)"]
        NVL <-->|"DDP 分桶 / ZeRO-1 / FSDP 滑动窗口<br/>切分批次 B 与静态 16B/param 状态"| NET
    end
```

- 在 **`A2-02`** 中，片上 SRAM 太小装不下完整的 $S \times S$ 注意力矩阵，于是我们发明了**分块流式加载 + 用完即弃**；
- 在 **`A2-03` Section 7 FSDP** 中，单卡 HBM 太小装不下完整的 32 层模型参数，于是我们把全网其他卡的 HBM 当作“远端大容量慢速盘”，把本卡的 2 层滑动窗口缓冲区当作“近端高速缓存”，用**双流提前两层异步 `All-Gather` + 用完即弃**完成了跨越四个数量级的完美重演！

### 2. 本篇全部 13 道 `Problem` 验收命令与交付物速查总表

| 章节 | 官方 Problem 标识 | 分值 | 核心代码文件 / `adapters.py` 钩子 | 验收测试 / 实验室 `node3` 运行命令 |
| :--- | :--- | :---: | :--- | :--- |
| **5.1** | `distributed_communication_single_node` | 5 | `scripts/benchmark_allreduce.py` | `srun -w node3 --gres=gpu:4 uv run python scripts/benchmark_allreduce.py` |
| **5.2** | `naive_ddp` | 5 | `cs336_systems/ddp_naive.py` (`get_ddp`) | `uv run pytest tests/test_ddp.py` |
| **5.2** | `naive_ddp_benchmarking` | 3 | 单步耗时与通信占比评测脚本 | `srun -w node3 --gres=gpu:2 uv run python ...` |
| **5.3.1** | `minimal_ddp_flat_benchmarking` | 2 | `_flatten_dense_tensors` 合并通信 | 同上，对比单次合并 vs 逐参数耗时 |
| **5.3.2** | `ddp_overlap_individual_parameters` | 5 | `cs336_systems/ddp.py` (`get_ddp` / `get_ddp_bucketed`) | `for i in {1..5}; do uv run pytest tests/test_ddp.py; done` |
| **5.3.2** | `ddp_overlap_individual_parameters_benchmarking` | 1 | `nsys` 异步重叠前后双轨迹对比 | `uv run nsys profile --trace=cuda,nvtx ...` |
| **6** | `optimizer_state_sharding` | 15 | `cs336_systems/sharded_optimizer.py` (`get_sharded_optimizer`) | `for i in {1..5}; do uv run pytest tests/test_sharded_optimizer.py; done` |
| **6** | `optimizer_state_sharding_accounting` | 5 | 三时刻峰值显存剖析 + ZeRO-1 通信对比 | 汇报初始化/step前/step后显存及 $3\Psi$ vs $2\Psi$ 差异 |
| **7** | `fsdp` **(2026 新增)** | 15 | `cs336_systems/fsdp.py` (`get_fsdp`) | `for i in {1..5}; do uv run pytest tests/test_fsdp.py; done` |
| **7** | `fsdp_accounting` **(2026 新增)** | 5 | 显存节省推算 + 前向 `All-Gather` `nsys` 抓轨 | `node3` 4×3090 实测跑通满血 `3.41B` `xl` 全模型！ |
| **8.1** | `alternate_ring_all_reduce` **(2026 新增)** | 1 | 书面推导：$(N-1)\frac{S}{W}$ | 对照 5.1 节二级折叠框一句话证明 |
| **8.2–8.4** | `data_parallel_calcs` / `fsdp_calcs` / `tp_calcs` | 10 | 书面推导：DP、FSDP、Column-Row TP 边界 | 对照 5.2–5.3 节二级折叠框反向方程链与不等式 |
| **8.5** | `fsdp_tp_calcs` **(2026 新增)** | 6 | 书面推导：2D 并行重叠 $\max$ 与非重叠均值不等式极值 | 对照 5.4 节二级折叠框 $\frac{3}{2} B D_{\text{FF}} \frac{W^2}{C^2}$ 与 $\frac{3}{8} B D_{\text{FF}} \frac{W^2}{C^2}$ |
| **9** | `leaderboard` | 10 | `cs336_systems/fused_linear_ce.py` + Triton FA2 + FSDP | 8B `ctx_len=32768` 端到端单步 `< 10s` 冲榜 |

### 3. 下一步实战预告：迈向 Assignment 3（Scaling Laws 缩放定律）

在本篇第 5 章（Section 8.5）推导 2D 并行扩展上限时，我们把模型隐藏宽度 $D_{\text{FF}}$（模型参数规模 $N_{\text{params}}$）与训练批次/数据预算当作了外部给定的已知常数。但在真实的大模型研发中，**当你手里握有一笔固定的总算力预算 $C_{\text{total}}$（比如实验室 12 张 RTX 3090 跑一周的 $10^{20}$ FLOPs，或企业集群的 $10^{24}$ FLOPs）时，究竟应该把这笔算力拿去训一个“参数更大但喂得更少”的大模型，还是训一个“参数更小但吃更多 Token”的小模型？最优的学习率与 Batch Size 又该如何从几组廉价小实验精准外推到大模型上？**

恭喜你圆满通关硬核的 **Assignment 2: Systems**！在下一篇 [A3-01-Chinchilla_IsoFLOPs幂律拟合与实验室集群外推实战](../Assignment%203-Scaling/A3-01-Chinchilla_IsoFLOPs幂律拟合与实验室集群外推实战.md) 中，我们将正式开启 **Assignment 3: Scaling**，亲手查询实验 API、拟合 Chinchilla IsoFLOPs 二次包络曲线，用严谨的幂律外推驾驭大模型炼丹的科学预测法则！
