# CS336 第 6 讲：GPU 高性能算子编程——Benchmarking、CUDA、Triton 与编译器（torch.compile / XLA）

- **原视频标题**：斯坦福 CS336：从零开始构建大模型（2026 年春季）· P6：Kernels, Triton, XLA
- **主讲人**：Percy Liang（斯坦福大学教授、CRFM 主任）
- **视频来源**：[斯坦福 CS336（2026 春季）P6：Kernels, Triton, XLA](https://www.bilibili.com/video/BV1msTD6CE6j?p=6)（BV 号：`BV1msTD6CE6j`，分 P：`P6`）
- **视频时长**：`01:26:40`（`5200.73` 秒）
- **字幕与参考来源**：Bilibili `ai-zh` 时间轴字幕与 1080P Executable Lecture（`lecture_06.py`）画面逐帧核验、Datawhale `diy-llm` 第 7 章深度融合
- **生成日期**：2026-12-26
- **配图资源目录**：`assets/Lec06-GPU高性能编程与Triton`
- **前后讲导航**：上一讲：[Lec05-GPU与TPU硬件架构及性能优化](Lec05-GPU与TPU硬件架构及性能优化.md) ｜ 下一讲：[Lec07-分布式训练与并行策略](Lec07-分布式训练与并行策略.md)

![原视频封面](assets/Lec06-GPU高性能编程与Triton/cover.jpg)

---

## 一、从理想编程模型到物理硅片：决定 GPU 算子性能的五大硬件交互机制

在上一讲中，我们从宏观硬件视角建立了 GPU 的分层存储结构与 Roofline 性能边界概念。然而，当工程师真正坐到编辑器前编写大模型训练代码时，常常会撞上一堵令人困惑的墙：**两段数学语义完全等价、浮点运算次数（FLOPs）一模一样的 PyTorch 代码，在同款 NVIDIA H100 或 B200 GPU 上的实际运行速度可以相差 5 到 20 倍**。如果我们只停留在“调用高级框架 API 拼积木”的层面，一旦遇到新型注意力变体、大词表交叉熵或自定义量化激活函数，就只能任由显存带宽空转与峰值算力闲置。

本讲沿用斯坦福 CS336 标志性的**可执行讲义（Executable Lecture，`lecture_06.py`）**形式，从硬件微架构约束出发，建立“**基准测量（Benchmarking）→ 性能剖析（Profiling）→ 算子融合与分块重写 → 再次测量**”的闭环工程方法论，并系统贯通自定义高性能算子的五条技术路线——从纯 PyTorch 组合、手写 CUDA C++ 线程级扩展、OpenAI Triton 块级（Block-level）内核（直探底层 PTX 汇编）、`torch.compile` 自动编译栈，延伸对照至 TPU 上的 JAX/XLA 与 Pallas，最后落地到训练态 `torch.autograd.Function` 手写反向传播的省显存与重计算实践。

**阅读本讲所需的最短先修基础**：读者只需熟悉 Python 与基本矩阵乘法 $(M \times K) \times (K \times N) \to (M \times N)$，并了解评价硬件瓶颈的核心标尺——**算术强度（Arithmetic Intensity）**，即单位字节显存传输所支撑的浮点运算次数（单位：$\text{FLOPs/Byte}$）。当算子的算术强度低于硬件的“峰值算力 / 显存带宽”拐点时，算子受限于数据搬运速度（**访存受限，Memory-bound**）；高于该拐点时，才真正受限于数学运算吞吐（**计算受限，Compute-bound**）。本讲涉及的所有 GPU 线程模型、存储体映射、步幅指针代数与反向梯度推导均从零逐步展开。

### 1.1 三代 NVIDIA GPU（A100 → H100 → B200）的存储金字塔与容量—带宽反比律

课堂开篇（`00:00:30–00:03:18`），Percy Liang 先用一张极简物理框图将现代数据中心 GPU 还原为两部分：**左侧的计算芯片本体（GPU Die）**与**右侧的片外高带宽显存（HBM，High Bandwidth Memory）**。

![GPU流式多处理器SM与分层内存简化架构图](assets/Lec06-GPU高性能编程与Triton/gpu_sm_hbm_hierarchy.png)

来源时间：[00:00:36–00:03:18](https://www.bilibili.com/video/BV1msTD6CE6j?p=6&t=36) — 读图要点：GPU 核心芯片内部排列着百余个流式多处理器（SM），每个 SM 内部驻留着速度最快的寄存器（Reg）以及同处一块物理片上 SRAM 的 L1 缓存与共享内存（L1+shmem）；所有 SM 共享全芯片统一的 L2 缓存，并通过绿色总线连接片外大容量 HBM。

要写出高性能内核，脑海中必须时刻装着这四级存储的**容量与带宽反比关系**。Percy 在讲义第 42–56 行列出了从 Ampere（A100）、Hopper（H100）到最新 Blackwell（B200）三代主力架构的实测级硬件参数对照表：

![A100与H100及B200三代GPU的SM数量与内存容量带宽总表](assets/Lec06-GPU高性能编程与Triton/gpu_generations_memory_bandwidth_table.png)

来源时间：[00:01:05–00:03:15](https://www.bilibili.com/video/BV1msTD6CE6j?p=6&t=65) — 读图要点：从 A100、H100 到 B200，SM 数量平稳维持在 108、132、148 个，单 SM 寄存器总量恒为 256 KB；但 HBM 容量从 80 GB 跃升至 192 GB，HBM 带宽从 2 TB/s 翻升至 8 TB/s，而全片寄存器聚合带宽高达 ~447 TB/s，比 HBM 快出逾 55 倍。

仔细审视这张表格，我们可以提炼出四条直接支配算子设计的硬件规律：

1. **SM 数量几乎处于同一数量级（100～200 个）**：A100 拥有 `108` 个 SM，H100 拥有 `132` 个 SM，B200 拥有 `148` 个 SM。GPU 算力的跨代暴涨主要依靠单 SM 内 Tensor Core 吞吐能力的增强，而非无限制堆叠 SM 个数。
2. **寄存器（Registers）是离计算单元最近的超高速私有存储**：三代架构中，每个 SM 的寄存器文件总容量均固定为 `256 KB`（即 $256 \times 1024 \div 4 = 65536$ 个 32 位寄存器）。在 B200 上，全芯片寄存器的聚合读写带宽高达约 **`447 TB/s`**，是片外 HBM 带宽（`8 TB/s`）的 **55 倍以上**。
3. **L1 Cache 与共享内存（Shared Memory）共享同一块物理片上 SRAM**：在 A100 上每 SM 为 `192 KB`，在 H100 与 B200 上提升至每 SM **`256 KB`**（全片聚合带宽约 `19–33 TB/s`）。两者的物理介质完全相同，唯一区别在于控制权：**L1 Cache 由硬件自动替你缓存与驱逐，程序员无法用代码精细干预；而 Shared Memory 是一块由程序员（或 Triton 编译器）显式控制加载何物、何时覆盖的软件管理暂存器（Scratchpad Memory）**。此外，讲义第 56 行特别补充了一个 Blackwell 新特性：B200 在寄存器与 Shared Memory 之间还新增了一块专为第五代 Tensor Core 服务的**张量内存（Tensor Memory，TMEM）**，对高层程序员通常透明，但在底层汇编（PTX）中用于承接矩阵乘累加器。
4. **L2 Cache 全芯片共享，HBM 容量最大但距离最远、相对最慢**：L2 缓存跨所有 SM 共享（A100 为 `40 MB`，H100 为 `50 MB`，B200 达 `96–126 MB`）。最外层的 HBM 负责存放完整的模型权重、优化器状态与巨型激活张量（B200 单卡容量达 `192 GB`，带宽达 `8 TB/s`）。尽管每秒 8 太字节在通用计算机体系中已是惊人高速，但面对 B200 动辄数千 TFLOPS 的算力，**HBM 依然是整条数据通路上最狭窄的咽喉**。

> [!important] GPU 存储层级的第一性原理
> **容量越大，物理距离越远，带宽越低、访问延迟越高（HBM 单次随机读取延迟通常在数百个时钟周期量级）；容量越小，越贴近 SM 算术单元，带宽越高、延迟越低**。高性能 GPU 编程的全部艺术，归根结底只有一句话：**尽可能把数据从遥远的 HBM 一次性搬进 SM 本地的 Shared Memory 与寄存器中，在片上完成尽可能多的计算与复用后，再把最终结果一次性写回 HBM**。

### 1.2 三级并行编程模型（Thread → Thread Block/CTA → Grid）与为什么必须引入线程块

面对百余个 SM 与多级存储，软件该如何把数亿个浮点运算映射到硬件上？CUDA 与现代 GPU 确立了一套极其优雅的三级层次化执行抽象：

![GPU三级并行编程模型Grid与CTA线程块及线程结构图](assets/Lec06-GPU高性能编程与Triton/gpu_programming_model_grid_cta_threads.png)

来源时间：[00:03:20–00:04:25](https://www.bilibili.com/video/BV1msTD6CE6j?p=6&t=200) — 读图要点：最底层每个绿色向下箭头代表一个独立执行指令的线程（Thread）；若干线程打包组成一个线程块（Thread Block，在 PTX 硬件术语中称为并发线程阵列 CTA）；一次内核启动所派发的全部 CTA 共同构成顶层网格（Grid）。

- **线程（Thread）**：最小顺序执行单元，拥有自己私有的**寄存器（Registers）**，负责在一小片数据（如 1 个或 8 个标量元素）上运行内核逻辑。
- **线程块（Thread Block / Concurrent Thread Array，简称 CTA）**：由一组线程（如 128、256 或 1024 个线程）打包而成的协作单元。**硬件调度器保证将同一个 Thread Block 整体调度到某一个物理 SM 上运行**（绝不会把半个 Block 拆到另一个 SM），因此同一 Block 内的所有线程可以共同读写该 SM 上的同一块**共享内存（Shared Memory）**，并执行块内低开销同步屏障。
- **网格（Grid）**：一次 GPU 内核启动（Kernel Launch）所生成的全部 Thread Block 的集合，所有 Block 共享全局 **HBM**（以及芯片级 L2 Cache）。在 H100 与 B200 架构中，还在 Block 与 Grid 之间引入了可选的**线程块簇（Thread Block Cluster）**层级，允许相邻几个 SM 上的 CTA 通过分布式共享内存（Distributed Shared Memory）直接跨 SM 交换片上数据。

课堂上，Percy 提出了一个直击本质的设计追问（`00:04:30–00:06:55`）：**为什么硬件不直接提供一个扁平的“百万线程大网格”，非要在中间插入一层 Thread Block？**

我们可以通过两类算子的对比看清这一设计的必然性：
- 如果只做**逐元素运算（Elementwise Operation）**，例如对长度为 $N$ 的向量逐项求 $\text{GELU}(x_i)$，各个下标 $i \in \{0, 1, \dots, N-1\}$ 之间完全独立、零通信需求，扁平的单线程数组确实足够。
- 一旦遇到**非逐元素耦合运算（Non-elementwise Operation）**，例如对矩阵每一行求归一化概率的 **Softmax**，或者将行与列两两做点积的**矩阵乘法（MatMul）**，不同元素之间就必须交换数据与汇总中间状态。如果没有 Thread Block 与片上 Shared Memory，线程之间唯一的通信媒介就只剩下全局 HBM——每交换一次部分和就要经历数百周期的 HBM 读写，算子性能将瞬间崩溃。

因此，**Thread Block 的物理本质，就是划定一个“能够驻留在同一个 SM 内、借助本地高速 Shared Memory 低成本协同作战并共享搬运成果”的线程共同体**。这正是后续分块技术（Tiling）与 OpenAI Triton 原生“以线程块为单位思考（Think natively in terms of thread blocks）”的根基。

### 1.3 Warp 锁步执行、控制流分支发散（Control Divergence）与零开销切换

如果只求计算结果数值正确，掌握“Grid → Block → Thread”三级逻辑模型就够了；但若要榨干硬件极限性能，就必须跨过抽象边界，直面逻辑模型与物理硅片交互时的五大硬件机制。Percy 在 `00:08:40–00:20:05` 逐一拆解了这五项关键约束，第一项便是逻辑模型里看不见的硬件真实调度粒度——**线程束（Warp）**。

![Warp锁步执行与控制流分支发散及线程粗化机制讲义](assets/Lec06-GPU高性能编程与Triton/warp_divergence_and_thread_coarsening.png)

来源时间：[00:08:45–00:12:45](https://www.bilibili.com/video/BV1msTD6CE6j?p=6&t=525) — 读图要点：每个 Thread Block 在硬件内部按每 32 个连续线程切分为若干 Warp（64 线程即 2 个 Warp）；同一 Warp 的 32 个线程必须在同一时钟周期锁步执行相同指令，遇到 `if A else B` 分支将退化为两轮串行掩码执行；而 SM 通过并发驻留多个 Warp 实现零开销切换以隐藏 HBM 延迟。

在 NVIDIA GPU 内部，一个含有 64 个线程的 Thread Block 会被硬件切分为 2 个 **Warp**（线程 `0..31` 为 Warp 0，线程 `32..63` 为 Warp 1，固定每 Warp 含 **32 个线程**）。Warp 带来两条一正一反的核心硬件特性：

1. **单指令多线程锁步执行（SIMT Lockstep）与分支发散惩罚（Control Divergence）**：在任意时钟周期，同一个 Warp 内的全部 32 个线程共享同一个程序计数器（PC），必须同步执行完全相同的机器指令。如果内核代码中写出了依赖线程数据值的条件分支 `if (cond) { A(); } else { B(); }`，且同一 Warp 内前 9 个线程满足条件需执行 `A`，后 23 个线程不满足条件需执行 `B`（对应图中第 88–89 行的视觉化轨迹）：
   - 第一阶段：硬件通过谓词掩码激活前 9 个线程执行指令序列 `AAAAAAAAA`，后 23 个线程被迫空转陪跑（`.......................`）；
   - 第二阶段：硬件翻转掩码，前 9 个线程空转等待（`.........`），后 23 个线程执行指令序列 `BBBBBBBBBBBBBBBBBBBBBBB`。
   原本期望并行的两路逻辑退化为串行叠加，执行周期直接翻倍。因此，在 GPU 内核内应尽量消除同一 Warp 内部走向不一致的条件分支（注：若整个 Warp 的 32 个线程全都走同一分支，则不会发生 Warp 内发散）。
2. **多驻留 Warp 的零开销上下文切换与延迟隐藏（Latency Hiding）**：CPU 切换线程需要把寄存器现场压栈保存到内存再恢复，开销高达数千周期；而 GPU 的每个 SM 拥有 65536 个物理寄存器，**同时驻留在 SM 上的数十个 Warp 各自独占划分好的物理寄存器子集，无需搬移任何上下文**。当 Warp 0 发起一条读取 HBM 的指令、需要苦等数百个时钟周期才能拿到数据时，SM 内的 **Warp 调度器（Warp Scheduler）** 会在**下一个时钟周期以零开销（Zero Cost）立即切换到已就绪的 Warp 1** 去驱动 Tensor Core 做矩阵乘加。只要 SM 上同时驻留的可切换就绪 Warp 足够多，漫长的 HBM 访存延迟就能被源源不断的计算完全掩盖。

### 1.4 寄存器压力、Warp 占用率（Warp Occupancy）与线程粗化（Thread Coarsening）

既然驻留足够多的 Warp 才能隐藏延迟，那是不是每个 SM 总是能塞满硬件允许的最大 Warp 数？答案取决于**寄存器压力（Register Pressure）**。硬件规定单个线程最多只能使用 `255` 个寄存器，且整个 SM 的寄存器总池子是硬上限固定的。

为了定量刻画这一资源博弈，我们定义 **Warp 占用率（Warp Occupancy）**：它是当前内核在单个 SM 上实际能同时驻留的活跃 Warp 数量 $W_{\text{active}}$ 与该 SM 硬件支持的最大并发驻留 Warp 上限 $W_{\max}$ 之比。设每个 Thread Block 配置的线程数为 $T_{\text{block}}$，编译器为单个线程分配的寄存器个数为 $R_{\text{thread}}$（满足 $R_{\text{thread}} \le 255$），单 SM 物理寄存器总数为 $R_{\max}$（当忽略 Shared Memory 与每 SM 最大 Block 数限制、仅受寄存器容量约束时），单个 SM 能同时容纳的活跃 Block 数 $B_{\text{active}}$ 与最终 Warp 占用率 $\mathcal{O}_{\text{warp}}$ 由下式决定：

$$
B_{\text{active}} = \left\lfloor \frac{R_{\max}}{T_{\text{block}} \cdot R_{\text{thread}}} \right\rfloor, \qquad \mathcal{O}_{\text{warp}} = \frac{W_{\text{active}}}{W_{\max}} = \frac{B_{\text{active}} \cdot (T_{\text{block}} / 32)}{W_{\max}}
$$

- $T_{\text{block}}$：每个线程块包含的线程数（无量纲整数，通常取 32 的整数倍，如 `128`、`256`）。
- $R_{\text{thread}}$：每个线程占用的 32 位物理寄存器数量（单位：个/线程，硬件硬上限为 `255`）。
- $R_{\max}$：单个 SM 拥有的 32 位物理寄存器总量（单位：个/SM；在 A100 / H100 / B200 上均为 $256\text{ KB} \div 4\text{ B} = 65536$）。
- $B_{\text{active}}$：单个 SM 受寄存器限制最多能并发驻留的线程块个数（向下取整，因为单个 Block 不能被拆开驻留）。
- $W_{\text{active}}$：单个 SM 实际并发驻留的活跃 Warp 总数（单位：Warp/SM）。
- $W_{\max}$：单个 SM 硬件设计允许的最大并发驻留 Warp 数（单位：Warp/SM；在 B200 与 H100/A100 上均为 `64`）。
- $\mathcal{O}_{\text{warp}}$：Warp 占用率（取值范围 $(0, 1]$ 的无量纲比例，常写成百分比）。

Percy 在课堂现场（`00:12:50–00:14:20`）运行了一组基于 **NVIDIA B200** 真实规格的占用率核算代码，我们对照画面实时检视器（Inspector）逐步复核：

![B200寄存器压力导致18.75%低Warp占用率的课堂现场计算](assets/Lec06-GPU高性能编程与Triton/b200_register_pressure_occupancy_calc.png)

来源时间：[00:12:50–00:14:20](https://www.bilibili.com/video/BV1msTD6CE6j?p=6&t=770) — 读图要点：当每块 128 个线程、每线程消耗 160 个寄存器时，单块消耗 `20480` 个寄存器；受限于 B200 每 SM `65536` 个寄存器上限，单 SM 最多驻留 `3` 个 Block（共 `12` 个 Warp），相对于最大 `64` 个并发 Warp 上限，实际 Warp 占用率仅为 `0.1875`（18.75%）。

**逐步数值追踪**：
1. 设定内核配置：`num_threads_per_block` $= T_{\text{block}} = 128$，由于内核内部局部变量较多，编译器分配了 `num_registers_per_thread` $= R_{\text{thread}} = 160 \le 255$。
2. 核算单块寄存器开销：$T_{\text{block}} \times R_{\text{thread}} = 128 \times 160 = 20480$ 个寄存器。
3. 核算单 SM 驻留块数：B200 单 SM 拥有 $R_{\max} = 65536$ 个寄存器，故 $B_{\text{active}} = \lfloor 65536 / 20480 \rfloor = \lfloor 3.2 \rfloor = 3$ 个 Block（余下的 $65536 - 61440 = 4096$ 个寄存器装不下第 4 个 Block，只能闲置）。
4. 核算驻留 Warp 与占用率：每个 Block 含 $128 / 32 = 4$ 个 Warp，因此活跃 Warp 数 $W_{\text{active}} = 3 \times 4 = 12$；B200 每 SM 上限 $W_{\max} = 64$，最终得到 $\mathcal{O}_{\text{warp}} = 12 / 64 = 0.1875 = 18.75\%$。

> [!note] 课堂讲义细节勘误（`64 threads` 注释笔误）
> 在上一张图（`00:12:35`）第 97 行文字注释中，讲义原文写的是 `Example: thread block has 64 threads, each using 160 registers`，但紧接着第 100 行实际执行的 Python 代码赋值为 `num_threads_per_block = 128`（Percy 口述时也明确按 `128` 线程、`20480` 寄存器讲解）。若按 64 线程代入，单块寄存器为 $10240$、可驻留 $6$ 个块共 $12$ 个 Warp，最终占用率恰好也是 $12/64 = 18.75\%$，但中间变量 `num_blocks = 3` 与 `num_registers_per_block = 20480` 均以代码中的 `128` 线程为准。

> [!warning] 核心反直觉结论：更高的占用率（Occupancy）未必带来更快的速度！
> 初学者看 Profiler 报告时最容易犯的错误，就是看到 Occupancy 只有 `18.75%` 或 `25%` 就急着强迫编译器削减每线程寄存器（如加 `--maxrregcount`），结果算子反而变慢！原因有二：
> 1. **强行压低寄存器会触发寄存器溢出（Register Spilling）**：放不进寄存器的中间变量会被编译器挤出到本地内存（物理上落入缓存乃至慢速 HBM），得不偿失；
> 2. **线程粗化（Thread Coarsening）主动用占用率换取单线程效率**：对于轻量级算子，如果让 1 个线程只算 1 个元素，会产生海量超短命线程与冗余的指针寻址开销；反之，若让 **1 个线程连续处理 8 个元素**（我们在第四章 PTX 汇编中将亲眼看到 Triton 编译器正是这样做的！），单线程持有的寄存器虽然增多、驻留线程总数与占用率随之下降，但换来了更高的**指令级并行度（ILP）**、更少的线程调度开销以及更高的寄存器内数据复用率。在实际调优中，只要驻留的 Warp 数已经足以覆盖流水线延迟，继续盲目推高占用率并无收益。

### 1.5 片上共享内存 32-Bank 冲突与片外 HBM 合并访存

当数据在多级存储间流动时，除了“搬多少字节”，**“32 个线程以怎样的空间步幅同时去拿字节”**同样能决定数倍甚至数十倍的吞吐落差。Percy 紧接着对比了两个最容易被混淆的硬件访存约束：**片上 Shared Memory 的存储体冲突（Bank Conflict）**与**片外 HBM 的合并访存（Memory Coalescing）**。

#### 1. 片上共享内存的 32 路存储体冲突（Bank Conflicts）与 XOR Swizzling

为了在单个时钟周期内同时喂饱一个 Warp 的 32 个线程，硬件将每个 SM 上的 Shared Memory 切分为 **32 个独立的存储体（Banks，记为 `B00`～`B31`）**，每个 Bank 的位宽固定为 **4 字节（32 bits，恰好等于 1 个 `float32` 或 `int32` 元素）**，连续的 4 字节字按模 32 轮转分布在各个 Bank 上。对于字节偏移地址 $a$（或第 $k = \lfloor a/4 \rfloor$ 个 32 位字），其所属的物理存储体编号 $\text{Bank}(k)$ 为：

$$
\text{Bank}(k) = k \bmod 32
$$

- $k$：以 4 字节（32-bit word）为单位的共享内存线性字下标（非负整数，$k = 0, 1, 2, \dots$）。
- $\text{Bank}(k)$：该 4 字节数据落入的物理存储体编号（取值范围 $\{0, 1, \dots, 31\}$）。

![共享内存32个Bank结构与按列访问触发32路Bank冲突及Swizzling对策](assets/Lec06-GPU高性能编程与Triton/shared_memory_32way_bank_conflict.png)

来源时间：[00:14:21–00:16:48](https://www.bilibili.com/video/BV1msTD6CE6j?p=6&t=861) — 读图要点：共享内存按每 4 字节轮转映射到 `B00` 至 `B31` 共 32 个 Bank；同一周期内每个 Bank 只能响应一个不同地址请求，若 `32x32` 矩阵每行恰好跨越 32 个 Bank，则 32 个线程同时按列读取第 0 列会全部撞在 `B00` 上，引发最恶劣的 32-way Bank Conflict。

硬件铁律规定：**在同一个时钟周期内，每个 Bank 最多只能服务一个物理地址的读写请求**（特例：若多个线程读取同一个 Bank 内**完全相同的同一个字节地址**，硬件支持一次读取并广播 Broadcast 给所有请求线程，不计为冲突）。一旦同一 Warp 内的多个线程在同一周期访问了**同一个 Bank 的不同地址**，硬件就只能把这批请求拆成多拍串行排队执行——即发生 **Bank Conflict**。

看课堂给出的最坏反例：假设我们在 Shared Memory 中存放了一个 $32 \times 32$ 的 `float32` 矩阵 $S$（行优先线性存放，元素 $S_{r, c}$ 的线性字下标为 $k = 32r + c$）：
- **按行访问**（线程 $t \in \{0, \dots, 31\}$ 读取第 0 行 $S_{0, t}$）：$k = t$，$\text{Bank}(t) = t \bmod 32 = t$。32 个线程分别命中 `B00`～`B31`，**零冲突，1 个周期全部完成**！
- **按列访问**（线程 $t \in \{0, \dots, 31\}$ 读取第 0 列 $S_{t, 0}$）：$k = 32t + 0$，代入公式得 $\text{Bank}(32t) = (32t) \bmod 32 \equiv 0$！全部 32 个线程在同一周期争抢 **`B00` 的 32 个不同行地址**，触发最极端的 **32 路存储体冲突（32-way Bank Conflict）**，原本 1 拍完成的片上读取被迫串行排队 32 拍，共享内存有效带宽瞬间暴跌至 $1/32$！

你可能会问：“既然按列读会冲突，我永远按行读不就行了吗？” Percy 一针见血地指出：**在矩阵乘法 $C = A B$ 或矩阵转置中，跨维访问是逃不掉的**——你必须读取 $A$ 的行、同时读取 $B$ 的列（或将分块在片上转置喂给计算单元）。工程上消除这一冲突有两种经典手段：
1. **填充法（Padding）**：声明共享内存数组时故意每行多补 1 列 `float smem[32][33]`，此时第 0 列第 $t$ 行下标变为 $k = 33t$，$\text{Bank}(33t) = (33t) \bmod 32 = t$，32 个线程瞬间均匀打散到 32 个不同 Bank（代价是多消耗约 $3\%$ 的共享内存且破坏了 16 字节向量对齐）。
2. **补充示例——地址异或混洗（XOR Swizzling，`row ^ col`）**：正如讲义第 124 行所示，零额外内存开销的现代标准解法是 **Swizzling**（CUTLASS、CuTe 与 Triton 编译器在底层广泛自动采用）。在将逻辑坐标 $(r, c)$ 存入共享内存物理槽位 $(r, c')$ 时，令物理列号做一次按位异或重排 $c' = c \oplus r$（其中 $\oplus$ 为二进制按位异或 `xor`）：
   - 当 32 个线程按逻辑行读取固定行 $r_0$ 的所有列 $c \in \{0,\dots,31\}$ 时，$c' = c \oplus r_0$ 依然遍历 $\{0,\dots,31\}$ 的一个全排列，32 个 Bank 无一重复；
   - 当 32 个线程按逻辑列读取固定列 $c_0$ 的所有行 $r \in \{0,\dots,31\}$ 时，物理槽位为 $(r, c_0 \oplus r)$，对应的 Bank 编号为 $(32r + (c_0 \oplus r)) \bmod 32 = c_0 \oplus r$，随 $r$ 从 $0$ 到 $31$ 同样精确遍历 `B00`～`B31` 的一个全排列！**无论按行读还是按列读，均实现 100% 零 Bank Conflict 且不浪费一字节片上内存**。

#### 2. 片外全局显存的合并访存（Memory Coalescing）

视线移向片外 HBM。当一个 Warp 的 32 个线程同时发起 HBM 读写时，内存控制器并非逐个拿取 4 字节，而是以 **32 至 128 字节的缓存行（Cache Line / Memory Transaction，典型满额事务为 `128 Bytes`）** 为最小粒度打包传输：

![HBM全局内存128字节缓存行合并访存机制讲义](assets/Lec06-GPU高性能编程与Triton/hbm_memory_coalescing_cache_lines.png)

来源时间：[00:16:53–00:18:15](https://www.bilibili.com/video/BV1msTD6CE6j?p=6&t=1013) — 读图要点：Warp 内 32 个线程各自读取连续相邻的 4 字节元素（如 `M00` 至 `M31`）时，恰好拼成一条完整的 128 字节（$32 \times 4\text{ B}$）缓存行事务一次性取回，称为完全合并访存（Full Coalescing）。

- **最佳情形（完全合并，Full Coalescing）**：行优先存储的矩阵中，线程 `0..31` 依次读取同一行连续相邻的 `M00, M01, ..., M31`。$32 \times 4\text{ Bytes} = 128\text{ Bytes}$，32 个请求完美合并为 **1 次 128 字节的 HBM 事务**，搬回的每一个字节都物尽其用，有效带宽利用率 $100\%$。
- **最坏情形（跨步非合并访问，Uncoalesced Strided Access）**：若线程 `0..31` 按列跳跃读取 `M00, M32, M64, ...`（相邻线程地址间隔远大于 128 字节），内存控制器为了拿到每个线程仅需的 4 字节，被迫发起多达 32 次独立的缓存行读取事务，每次搬回 32～128 字节却只取其中 4 字节，其余字节若在被后续访问前就从缓存中被挤出，**HBM 宝贵的有效带宽就会被白白浪费掉 $75\%\sim 96\%$**。

> [!warning] 易混机制严格辨析：Bank Conflict vs Memory Coalescing
> 初学者极易把这两者混为一谈（因为“按列读行优先矩阵”在两边都会变慢），但它们的物理层级与惩罚机理截然不同：
> - **Bank Conflict** 发生在 **SM 片上的 Shared Memory**，根源是 32 个 4B 宽物理存储体的端口争用，惩罚是片上单周期指令被拆成多拍串行；
> - **Memory Coalescing** 发生在 **片外的全局 HBM（经由 L2/L1 Cache Line）**，根源是 DRAM 突发传输以 32B/128B 缓存行为最小事务单位，非连续跳跃访问会导致大量无用字节随缓存行被一并搬运，直接虚耗最稀缺的 HBM 总线带宽。

### 1.6 块级占用率与尾波量化效应（Wave Quantization / Tail Effect）

第五项硬件交互约束发生在 **Grid 向全芯片 SM 分派 Thread Block** 的宏观尺度上。逻辑上，程序员可以启动任意数量的 Thread Block（比如 100 个、160 个或 10000 个）；但物理硅片上的 SM 数量是刚性固定的（例如 B200 只有 `148` 个 SM，H100 只有 `132` 个 SM）。硬件调度器会分“波次（Waves）”将线程块一批批填入各 SM 执行：

![块级占用率与B200上148个SM调度160个线程块的尾波量化问题图解](assets/Lec06-GPU高性能编程与Triton/block_occupancy_wave_quantization.png)

来源时间：[00:18:16–00:20:05](https://www.bilibili.com/video/BV1msTD6CE6j?p=6&t=1096) — 读图要点：横轴为时间，纵轴为物理 SM 槽位；当单 SM 同时容纳 1 个重型分块时，B200（148 个 SM）调度 160 个线程块需分两波执行：`wave 0` 跑满全部 148 个 SM，而 `wave 1 (tail)` 仅剩 12 个块，导致 136 个 SM 全程空闲等待。

假设我们编写了一个重型矩阵乘法内核，每个 Thread Block 占满了单个 SM 的绝大部分 Shared Memory 与 Tensor Core（即每 SM 同时只能运行 $C_{\text{SM}} = 1$ 个此类大块）。在拥有 $N_{\text{SM}} = 148$ 个 SM 的 B200 上：
- 若任务恰好切分为 **148 个 Block**：1 个波次（`wave 0`）全部跑完，耗时记为 $T_0$，全片 SM 利用率 $100\%$。
- 若输入矩阵稍微大了一点点，切分出 **160 个 Block**：
  - 第一波（`wave 0`）：调度前 `148` 个 Block，148 个 SM 满载运行时间 $T_0$；
  - 第二波（`wave 1`，即**尾波 Tail Wave**）：剩下的 $160 - 148 = 12$ 个 Block 被分派到 12 个 SM 上，其余 **$148 - 12 = 136$ 个 SM 完全无事可做、只能空转陪跑**，但整颗 GPU 仍需再耗费整整一个 $T_0$ 的时间等这 12 个尾块算完！

计算量只增加了 $(160 - 148)/148 \approx 8.1\%$，总墙钟耗时却从 $T_0$ 阶跃翻倍到了 $2T_0$，全片平均块级占用率暴跌至 $\frac{160}{2 \times 148} = 54.05\%$！这种性能随问题规模呈“锯齿状断崖跳变”的现象称为**尾波量化效应（Wave Quantization）**。

在 `00:20:22–00:21:40` 的课堂问答中，有同学提问：“能不能让那多出来的 12 个块跟第一波的块挤一挤、共享同一个 SM？” Percy 解释道：如果单个大块已经吃掉了单 SM 绝大部分寄存器或 Tensor Core 吞吐，强行塞两个块进同一 SM 并不能加速；**工程上的根治办法是调整分块粒度（Tile / Block Size）或采用持久化内核（Persistent Kernels / Stream-K），使启动的总 Thread Block 数尽量为物理 SM 数 $N_{\text{SM}}$ 的整数倍（或者远大于 $N_{\text{SM}}$ 以摊薄最后一波尾部的相对占比）**。

### 自测

假设你在 **NVIDIA H100 SXM GPU**（硬件规格：全芯片共 $N_{\text{SM}} = 132$ 个 SM；每个 SM 拥有 $R_{\max} = 65536$ 个 32 位寄存器、Shared Memory 上限 $256\text{ KB}$、最大并发驻留 Warp 数 $W_{\max} = 64$）上调优一个自定义算子：
1. **寄存器与占用率核算**：每个 Thread Block 配置为 $T_{\text{block}} = 256$ 个线程，编译器报告单线程使用了 $R_{\text{thread}} = 96$ 个寄存器，每个 Block 申请了 $64\text{ KB}$ 共享内存。请计算单个 SM 最多能同时驻留多少个 Thread Block？此时的实际 **Warp 占用率 $\mathcal{O}_{\text{warp}}$** 是多少？受限于寄存器还是共享内存？
2. **存储体冲突诊断**：若该内核在 Shared Memory 中开辟了 `float tile[32][34]`（注意每行声明为 **34** 个 `float32` 元素），当 Warp 0 的 32 个线程 `t = 0..31` 在同一周期按列读取 `tile[t][0]` 时，会发生几路（$K$-way）Bank Conflict？需要几个周期完成该次读取？（要求写出模 32 推导过程）。
3. **尾波量化估算**：若另一个重型 GEMM 内核每 SM 每次仅能驻留 1 个 Block，总共启动了 `133` 个 Block，相比启动 `132` 个 Block，总耗时大约变为原来的多少倍？全片平均 SM 槽位利用率是多少？

### 参考解答

1. **单 SM 驻留块数与 Warp 占用率推导**：
   - 先算寄存器约束：单块所需寄存器数为 $256 \times 96 = 24576$ 个。单 SM 共 $65536$ 个寄存器，因此寄存器最多允许驻留 $\lfloor 65536 / 24576 \rfloor = \lfloor 2.666\dots \rfloor = 2$ 个 Block。
   - 再算共享内存约束：单块需 $64\text{ KB}$，单 SM 上限 $256\text{ KB}$（注：H100 单 SM 可配置的最大 Shared Memory 实际为 $228\text{ KB}$，即便按 $228\text{ KB}$ 算也有 $\lfloor 228 / 64 \rfloor = 3$ 个 Block；按讲义简化表 $256\text{ KB}$ 算为 $4$ 个 Block）。
   - 取两者更紧的瓶颈 $\min(2, 3) = 2$，因此**瓶颈在寄存器压力**，单 SM 最多并发驻留 **$2$ 个 Thread Block**。
   - 每个 Block 含 $256 / 32 = 8$ 个 Warp，单 SM 驻留活跃 Warp 数为 $W_{\text{active}} = 2 \times 8 = 16$ 个，故 Warp 占用率为：
     $$\mathcal{O}_{\text{warp}} = \frac{16}{64} = 0.25 = 25\%$$
   - *常见错解诊断*：容易漏验“整数个 Block 不可拆分”而直接用 $65536 / 96 = 682$ 个线程（21 个 Warp）去算占用率，误得 $32.8\%$；硬件以完整 Block 为最小驻留分配单元，余下的 $65536 - 49152 = 16384$ 个寄存器无法装入第 3 个 Block。

2. **`float tile[32][34]` 按列访问的 Bank Conflict 推导**：
   - 线程 $t \in \{0, 1, \dots, 31\}$ 访问 `tile[t][0]` 的线性 4 字节字下标为 $k(t) = 34t$。
   - 代入 Bank 映射公式：$\text{Bank}(34t) = (34t) \bmod 32 = (2t) \bmod 32$。
   - 当 $t \in \{0, \dots, 15\}$ 时，$(2t) \bmod 32$ 依次落在偶数号存储体 `B00, B02, B04, ..., B30`；当 $t \in \{16, \dots, 31\}$ 时，$2t = 32 + 2(t-16)$，取模 32 后**再次落在完全相同的 16 个偶数号存储体 `B00, B02, ..., B30`**（例如 $t=0$ 访问 `tile[0][0]` 与 $t=16$ 访问 `tile[16][0]` 同处 `B00` 且地址不同；奇数号存储体 `B01, B03, ..., B31` 全部闲置）！
   - 因此，每个偶数 Bank 同时收到 **2 个不同地址**的请求，触发 **2-way Bank Conflict（二路存储体冲突）**，需要 **2 个时钟周期**串行完成。
   - *常见错解诊断*：死记“加 Padding 就能消除冲突”而误以为补 2 列（`32 + 2 = 34`）也能消除冲突！只有当行步长与 32 **互质**（$\gcd(\text{stride}, 32) = 1$，即补奇数个 `float32`，如 `33`）时，$(\text{stride} \cdot t) \bmod 32$ 才能构成模 32 的完全剩余系；对 `float32` 补 2 列时 $\gcd(34, 32) = 2$，必然产生 2 路冲突！

3. **H100 尾波量化损耗计算**：
   - `132` 个 Block 在 132 个 SM 上恰好 1 波（1 Wave）跑完，耗时 $1 \times T_0$。
   - `133` 个 Block 需分 2 波执行：第 1 波跑 `132` 个块耗时 $T_0$，第 2 波仅跑 `1` 个尾块，其余 131 个 SM 空转，仍需耗时约 $T_0$。总耗时跃升为原来的 **约 $2$ 倍**！全片平均 SM 槽位利用率跌至 $\frac{133}{2 \times 132} = \frac{133}{264} \approx \mathbf{50.38\%}$。

### 本章小结

- **适用条件**：本章建立的五大硬件交互模型（SIMT Warp 分支发散、寄存器/共享内存约束的驻留占用率、Shared Memory 32-Bank 端口映射、HBM 128B 缓存行合并访存、SM 波次尾波量化）适用于所有现代 NVIDIA GPU（Ampere / Hopper / Blackwell）上的算子性能诊断与分块参数设计。
- **失效与注意边界**：切勿将“100% Warp Occupancy”当作优化目标——当内核采取线程粗化（单线程持有多份寄存器处理多个元素）或大块 Tensor Core 累加时，`18%–50%` 的占用率往往反而能取得最高实际吞吐；同时，逻辑模型的简洁性掩盖了硬件调度器的黑盒行为，任何硬件假设都必须进入下一章的实证基准测试与性能剖析工具中接受检验。

---

## 二、性能度量与剖析方法论：Benchmarking、PyTorch Profiler 与 Nsight Systems

理解了五大底层硬件约束后，很多工程师会摩拳擦掌准备立刻改写代码。Percy Liang 在 `00:21:45–00:23:05` 专门踩下刹车，给出了贯穿高性能系统工程的唯一铁律：

> [!important] 高性能算子开发的闭环工作流（Recipe for Success）
> **1. 对现有代码做基准测试与性能剖析（Benchmark and profile your code） → 2. 针对定位到的真实第一瓶颈实施修改（Make changes） → 3. 再次执行基准测试与性能剖析验证真实收益（Benchmark and profile again）**。在没有精确测量证据之前，凭直觉猜测瓶颈并提前手写底层内核，十有八九是在错误的非瓶颈路径上浪费工程时间。

要执行这套闭环，我们必须严格区分两把尺子：
- **基准测试（Benchmarking）**：回答 **“端到端总共花了多少墙钟时间（How long does it take?）”**。它把所有软硬件交互浓缩为一个标量毫秒数，用于横向裁决“实现 A 与实现 B 谁更快”，以及纵向观察“耗时随矩阵维度 $N$、批次大小或层数如何扩展（Scaling）”，但它不告诉你时间具体花在了哪里。
- **性能剖析（Profiling）**：回答 **“时间究竟花在了哪一层函数与哪几个硬件内核上（Where is time being spent?）”**。它不仅能揪出热点算子，更能帮我们掀开 PyTorch / `torch.compile` 等高层框架的黑盒盖子，看清底层究竟发射了多少个 CUDA 内核、是否存在严重的 CPU 调度空泡。

### 2.1 稳态基准测试三大铁律：预热（Warmup）、异步同步屏障与 CUDA 事件计时

在 CPU 上给纯 Python 函数计时，写两行 `t0 = time.time(); fn(); t1 = time.time()` 就够了；但如果把这套写法直接搬到 PyTorch GPU 代码上，测出来的数字几乎必然是**彻底错误的假数据**！这是因为 GPU 基准测试潜伏着三大系统级陷阱：

1. **首次运行的冷启动抖动（Cold-start & JIT Overhead）**：第一次调用算子（尤其是 `torch.compile`、Triton `@triton.jit` 或首次调起 cuBLAS 矩阵乘）时，系统需要在后台执行即时编译（JIT Compilation）、初始化 CUDA 上下文、加载算子库以及触发 PyTorch 显存缓存分配器向驱动申请物理显存块（`cudaMalloc`）。在大模型训练的数万步迭代中，我们关心的是**稳态吞吐（Steady-state Performance）**，因此正式计时前必须先空跑若干次**预热（Warmup）**并同步清空队列。
2. **CUDA 异步执行陷阱（Asynchronous Execution Trap）**：CPU（Host）与 GPU（Device）是两颗通过 PCIe / NVLink 解耦并行工作的异构处理器。当 Python 解释器在 CPU 上执行 `c = a @ b` 时，CPU 仅仅是把“启动矩阵乘法内核”的指令描述符塞进 CUDA 流命令队列（Command Queue）就**立刻返回并继续往下执行下一行 Python 代码**，此时 GPU 甚至可能还没开始算第一行！如果不加干预直接读取结束时钟，你测到的根本不是 $8192 \times 8192$ 矩阵乘法的几十毫秒计算耗时，而仅仅是 CPU 把命令塞进队列的 **10～30 微秒发射开销（Launch Overhead）**！因此，计时边界处必须显式调用 **`torch.cuda.synchronize()`** 设立同步屏障，强制阻塞 CPU 线程直到 GPU 流中所有排队任务真正执行完毕。
3. **热波动与 CPU 计时器噪声**：GPU 频率会随核心温度与功耗墙动态微调，单次测量存在方差，需要重复 `num_trials` 次取均值（严苛生产评测还会考察中位数或 P95 分位数）；更进一步，为了剥离 Python 循环本身的微秒级 CPU 计时抖动，原片课堂（`00:24:40–00:25:25`）采用了 **CUDA 硬件事件（`torch.cuda.Event(enable_timing=True)`）** 在 GPU 命令流内部直接打硬件时间戳：

![课堂基于CUDA事件与同步屏障的稳态基准测试函数实现](assets/Lec06-GPU高性能编程与Triton/cuda_event_benchmark_implementation.png)

来源时间：[00:24:00–00:25:35](https://www.bilibili.com/video/BV1msTD6CE6j?p=6&t=1440) — 读图要点：函数先执行 `num_warmups` 次预热并调用第一次 `torch.cuda.synchronize()` 清空预热残留任务；随后在每次正式试验中用 `start_event.record()` 与 `end_event.record()` 包裹目标函数 `run()`，紧跟第二次 `torch.cuda.synchronize()` 等待 GPU 算完后，再调用 `start_event.elapsed_time(end_event)` 读取精确毫秒耗时。

下面给出整合了课堂 `CUDA Event` 精确流计时法（同时兼容 `diy-llm` 跨设备回退语义）的标准基准测试模板。阅读时请重点追踪**两处 `torch.cuda.synchronize()` 各自守卫的边界**：

```python
import time
from statistics import mean
from typing import Callable
import torch

def benchmark(run: Callable, num_warmups: int = 5, num_trials: int = 10) -> float:
    """测量目标无参闭包 `run` 的稳态 GPU 执行耗时（返回均值，单位：毫秒 ms）。"""
    # 第 1 步：预热（消除 JIT 编译、CUDA 上下文初始化与显存分配器冷启动开销）
    for _ in range(num_warmups):
        run()
    if torch.cuda.is_available():
        # 屏障 1：必须等预热阶段排入队列的所有 GPU 内核彻底跑完，防止挤占正式计时窗口！
        torch.cuda.synchronize()

    times_ms: list[float] = []
    for _ in range(num_trials):
        if torch.cuda.is_available():
            # 在 GPU 命令流内部插入起止硬件时间戳事件，剥离主机端计时器调用开销
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            run()
            end_event.record()
            # 屏障 2：record() 本身也是异步入队的！必须同步等待 end_event 真正被 GPU 执行完，
            # 否则立刻调用 elapsed_time() 会直接抛出 RuntimeError 或读到未完成状态
            torch.cuda.synchronize()
            times_ms.append(start_event.elapsed_time(end_event))  # 原生返回毫秒 (ms)
        else:
            t0 = time.perf_counter()
            run()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    return mean(times_ms)
```

> [!warning] 两个高频基准测试隐蔽 Bug
> 1. **漏掉预热后的第一个 `synchronize()`（屏障 1）**：如果在 `time.perf_counter()` 墙钟计时模式下漏写屏障 1，预热轮积压在 CUDA 队列里尚未算完的内核会溢出到第一次正式试验（`trial 0`）的计时区间内，导致 `trial 0` 耗时虚高数倍！
> 2. **把张量生成写进 `run()` 闭包内部**：如 `lambda: torch.randn(N, N, device="cuda") @ torch.randn(N, N, device="cuda")`，这会把两次高斯随机数生成内核的时间全算进矩阵乘法里！正确做法是像讲义中的 `run_operation2(dim, op)` 一样，在闭包外部预先创建好输入张量 `x, y`，闭包内只保留纯粹的 `lambda: op(x, y)`（补充说明：对极小张量做微基准测试时，若多次迭代反复读同一小块驻留在 L2 Cache 里的张量，测出的是 L2 热缓存带宽而非冷 HBM 带宽，此时可在每次迭代轮换不同缓冲区以冲刷 L2 Cache，称为 **Cache Flushing**）。

### 2.2 维度扩展实证：方阵乘法与多层感知机的两阶段缩放规律

有了可靠的 `benchmark()` 工具，Percy 现场对不同维度的 `float32` 方阵乘法 $C = A B$（$A, B \in \mathbb{R}^{N \times N}$，理论计算量为 $2N^3$ FLOPs，访存量为 $3N^2 \times 4\text{ Bytes}$）进行了维度扫描测试（`00:25:38–00:26:25`）：

![B200上不同方阵维度N从256到8192的矩阵乘法实测耗时分布](assets/Lec06-GPU高性能编程与Triton/matmul_dimension_scaling_results.png)

来源时间：[00:25:38–00:26:25](https://www.bilibili.com/video/BV1msTD6CE6j?p=6&t=1538) — 读图要点：上方蓝色变量检视框清晰记录了 B200 实测均值（单位 ms）：当 $N \in \{256, 512, 1024, 2048\}$ 时，耗时一直停留在 `0.59–0.70 ms` 平台期；直到 $N=4096$ 跃升至 `2.5596 ms`，$N=8192$ 飙升至 `17.6036 ms`。

将屏幕检视器中的六组实测数据整理成定量分析表，硬件特性的转折一目了然：

| 方阵维度 $N$ | 浮点计算量 $2N^3$ (GFLOPs) | 相邻维度计算量倍率 | B200 实测耗时 (ms) | 相邻维度实测耗时倍率 | 主导瓶颈机制诊断 |
| --- | --- | --- | --- | --- | --- |
| `256` | $0.034$ | — | `0.6149` | — | 固定启动/调度开销主导 + SM 严重未喂饱 |
| `512` | $0.268$ | $8\times$ | `0.5928` | $0.96\times$（持平） | 固定启动/调度开销主导 + SM 未跑满 |
| `1024` | $2.147$ | $8\times$ | `0.5909` | $1.00\times$（持平） | 单波次内并发吸收增量计算，耗时仍恒定 |
| `2048` | $17.180$ | $8\times$ | `0.7010` | $1.19\times$（微增） | 逼近全芯片 SM 饱和临界区 |
| `4096` | $137.439$ | $8\times$ | `2.5596` | **$3.65\times$** | 跨入多波次满载计算区 |
| `8192` | $1099.512$ | $8\times$ | `17.6036` | **$6.88\times$（趋近 $8\times$）** | 典型 $O(N^3)$ **计算受限（Compute-bound）** |

为什么 $N$ 从 `256` 增大 4 倍到 `1024`、计算量暴增了 $4^3 = 64$ 倍，实测运行时间却分毫未涨（稳定在 `0.59–0.61 ms`）？因为现代大核 GPU（148 个 SM）是为大规模并行吞吐设计的：当矩阵太小时，切分出的少量 Thread Block 连芯片上的一小部分 SM 都没填满，多出来的计算只不过唤醒了原本闲置的旁边几个 SM 并行完成，总墙钟时间完全被**内核启动、驱动分派与单波次流水线固定延迟**所兜底；只有当 $N \ge 4096$ 填满全芯片所有 SM 后，维度每翻 2 倍，耗时才渐近展现理论上的 $2^3 = 8$ 倍立方增长（`2.5596 ms → 17.6036 ms`，达 $6.88\times$）。

> [!note] 补充示例（`diy-llm` 多层感知机 MLP 的四维缩放规律对照）
> 在 Datawhale `diy-llm` 参考讲义的配套 MLP 实验（`Linear -> GELU` 堆叠 $L$ 层，输入形状 $B \times D$，循环跑 $S$ 个训练步的前向 + 反向）中，分别将四个超参数放大 $k \in \{2, 3, 4, 5\}$ 倍：
> - 放大**训练步数 $S$** 或**网络层数 $L$**：由于串行执行的算子图被简单重复了 $k$ 次，单算子形状未变，总耗时严格呈 **$O(k)$ 线性缩放**；
> - 放大**隐藏层维度 $D$**（在小维度基线 $D=256$ 下逐步翻倍）：线性层权重矩阵为 $D \times D$，在跨过固定开销平台区前增幅平缓，一旦跨过硬件饱和拐点，计算量便按 $O(B D^2)$ 乃至（若 $B$ 同步放大）$O(D^3)$ 超线性陡增。通过这类受控单变量基准扫描，工程师无需猜测就能锁定系统的真实扩展阶。

### 2.3 用 PyTorch Profiler 透视算子分派栈与底层 CUDA 内核命名密码

当基准测试告诉我们某段模型代码太慢时，下一步就是挂载 **PyTorch Profiler**（`torch.profiler.profile`）查清底层究竟调用了什么。在 PyTorch 中，一行看似平淡无奇的 Python 表达式，在底层都要走完 **Python 绑定层 → C++ ATen 算子分派层（Dispatcher，`aten::...`）→ CUDA 驱动发射接口（`cudaLaunchKernel` / `cuLaunchKernelEx`）→ GPU 物理执行内核** 四级调用链。

我们先看两个来自原片课堂与 `diy-llm` 的典型剖析现象：

1. **小算子或空算子的 CPU 发射瓶颈（CPU Launch Overhead）**：
   - 若剖析 `time.sleep(0.05)`，GPU 没有任何内核执行，时间 $100\%$ 显示在 `cudaDeviceSynchronize` 上；
   - 若剖析两个 $2048 \times 2048$ 矩阵相加 `a + b`，Python 层经过 `aten::add` 分派到底层向量化逐元素加法内核（课堂版本为 `at::native::CUDAFunctor_add` 驱动的 `vectorized_elementwise_kernel<4, ...>`）。在 A100 实测中，GPU 真正执行加法仅耗时 **`17 微秒（us）`**，而 CPU 端走完 Python 封装、`aten::add` 分派、内核发射与同步却耗费了约 **`1.4 毫秒（ms）`**——CPU 开销竟是 GPU 实际计算时间的 **80 倍以上**！这就解释了为什么大量细碎小算子会让 GPU 长期处于“等 CPU 喂指令”的饥饿状态。
2. **复杂复合算子的热点锁定（以 `torch.cdist` 成对欧氏距离为例，补充示例）**：
   - 调用 `torch.cdist(a, b)` 计算两组 $2048 \times 2048$ 向量的两两欧氏距离 $\|a_i - b_j\|_2 = \sqrt{\|a_i\|_2^2 + \|b_j\|_2^2 - 2 a_i^\top b_j}$ 时，Profiler 会清晰展开其内部拆解树：`aten::cdist` → `aten::euclidean_dist` → 分解为矩阵乘法（计算交叉项 $-2AB^\top$）、数组拼接复制与逐元素乘方开方内核。其中 **GEMM 矩阵乘法独占了 GPU 总耗时的 `78%`**，数据复制占 `6%`，逐元素内核仅占 `5%`。依据阿姆达尔定律（Amdahl's Law），此时若不去碰占 `78%` 的矩阵乘（或改用混合精度 Tensor Core），就算把占 `5%` 的逐元素开方优化到零耗时，端到端加速也超不过 $5.3\%$！

更具启发性的是课堂现场（`00:28:35–00:30:05`）对矩阵乘法 `a @ b` 的剖析实验。Percy 分别对大矩阵（$2048 \times 2048$）和小矩阵（$128 \times 128$）运行了 Profiler，发现**虽然 Python 代码都是完全相同的 `a @ b`，PyTorch 底层却根据张量维度动态分派了名字截然不同的 CUDA 内核**，并且内核那串看似天书的超长 C++ 模板修饰名里，藏着整套底层硬件实现档案：

![PyTorch_Profiler捕获的Blackwell架构sm100_CUTLASS矩阵乘内核命名拆解](assets/Lec06-GPU高性能编程与Triton/cutlass_sm100_kernel_name_anatomy.png)

来源时间：[00:28:35–00:30:05](https://www.bilibili.com/video/BV1msTD6CE6j?p=6&t=1715) — 读图要点：针对 `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_64x64x16_1x1x1_3_nnn_align1...`，名称逐段编码了底层线性代数库 `cutlass`（3.x 版）、目标硬件架构 `sm100`（NVIDIA Blackwell B200）、单精度浮点 `f32` 以及分块瓦片形状 `64x64x16`（而在 `128x128` 小矩阵测试中则自动切换为更小粒度的 `32x32x16` 分块内核以提升多 SM 并行切分度）。

学会“破译” Profiler 中的 CUDA 内核长命名，是系统工程师必备的看家本领。我们把常见字段整理为一张速查解码卡：
- **库前缀（`cutlass3x_` / `nvjet_` / `cudnn_` / `xmma_gemm` / `triton_poi_fused_`）**：指明内核来源——`cutlass` 是 NVIDIA 官方开源的高性能分块线性代数 C++ 模板库；`triton_poi` / `triton_red` 则是 `torch.compile`（TorchInductor）自动生成的逐元素（Pointwise）或归约（Reduction）Triton 内核。
- **架构代号（`sm80` / `sm90` / `sm100`）**：指明该内核针对哪一代流式多处理器指令集编译——**`sm80` 对应 Ampere（A100）**，**`sm90` / `sm90a` 对应 Hopper（H100，支持 TMA 与 WGMMA 异步张量核心指令）**，**`sm100` 对应课堂所用的 Blackwell（B200）**。
- **计算路径与算子类型（`simt_sgemm` vs `tensorop_hgemm` / `bf16gemm`）**：`simt_sgemm` 表示使用常规 CUDA Core（SIMT 浮点流水线）执行的单精度 `float32` 通用矩阵乘；一旦切换为 `bfloat16` / `float16` / `tf32`，此处就会变成 `tensorop`，代表真正唤醒了算力高出一个数量级的 **Tensor Core**！（这也是 Profiler 最常帮我们抓出的大 Bug：误用纯 `FP32` 且未开启 `TF32`，导致昂贵的 H100/B200 全程退化在慢速 `simt_sgemm` 上运行）。
- **分块与流水线形状（如 `64x64x16_1x1x1_3_nnn`）**：`64x64x16` 代表单个 Thread Block 负责计算输出矩阵 $C$ 的 $64 \times 64$ 瓦片、沿内积 $K$ 维每次步进 `16`；`1x1x1` 为 Thread Block Cluster 尺寸；`3` 代表 3 级异步软件流水线（3-stage Pipelining）；`nnn` 代表输入与输出矩阵的转置布局标志（Non-transposed）。

### 2.4 NVIDIA Nsight Systems (`nsys`) 系统级时间线火焰图与三大瓶颈诊断

PyTorch 内置的表格型 `prof.key_averages().table()` 轻量易用，但在剖析完整多层网络（如 `diy-llm` 中的 16 层 MLP 或完整 Transformer 训练步）时，很快会暴露出两大局限：一是聚合统计表把成百上千次调用揉成了平均百分比，抹去了**时间先后顺序**；二是经常出现父算子（如 `aten::mm` 占 `60%`）与子内核（如 `Self CUDA` 列仅统计出 `31%`）嵌套折叠、看不清 CPU 与 GPU 谁在等谁的情况。

此时，工业界标准做法是动用 NVIDIA 官方系统级性能时间线分析器 **Nsight Systems（命令行工具 `nsys` + 图形界面 `Nsight Systems GUI`）**，并配合 **NVTX（NVIDIA Tools Extension）** 在 Python 代码关键逻辑块打上语义颜色标签。下面这段精简实战代码展示了如何用 `torch.cuda.nvtx.range_push/pop` 标记训练阶段并在命令行一键采集 `.nsys-rep` 时间线轨迹（补充示例）：

```python
import torch

def train_with_nvtx(model: torch.nn.Module, x: torch.Tensor, optimizer: torch.optim.Optimizer):
    # 预热 3 步（不纳入关键观察视野，或用 cudaProfilerStart 精确截断）
    for step in range(5):
        # 为每一步压入顶层 NVTX 时间区间标签，在 Nsight GUI 中渲染为带名字的彩色横条
        torch.cuda.nvtx.range_push(f"step_{step}")

        torch.cuda.nvtx.range_push("forward")
        loss = model(x).mean()
        torch.cuda.nvtx.range_pop()  # 结束 forward 标签

        torch.cuda.nvtx.range_push("backward")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.cuda.nvtx.range_pop()  # 结束 backward 标签

        torch.cuda.nvtx.range_push("optimizer_step")
        optimizer.step()
        torch.cuda.nvtx.range_pop()  # 结束 optimizer_step 标签

        torch.cuda.nvtx.range_pop()  # 结束 step 标签
```

在终端使用如下单行命令即可无侵入抓取包含 CUDA API、GPU 硬件队列、NVTX 标签与操作系统线程状态的完整轨迹文件：

```bash
nsys profile -t cuda,nvtx,osrt -o mlp_trace --force-overwrite true python train_profile.py
```

将生成的 `mlp_trace.nsys-rep` 拖入 Nsight Systems GUI 后，我们会看到上下对齐的**双轨时间线火焰图（上方为 CPU 线程的 NVTX 区间与 `cudaLaunchKernel` 发射条，下方为 GPU Stream 上的物理 Kernel 执行块）**。如何一眼从双轨火焰图（结合单核深剖工具 Nsight Compute `ncu`）定性当前系统的真实瓶颈？下面的流程决策图浓缩了三大核心瓶颈的典型时间线指纹与根治药方：

```mermaid
flowchart TD
    A["打开 Nsight Systems (nsys) CPU-GPU 双轨时间线"] --> B{"观察下方 GPU Stream 轨道：<br/>物理 Kernel 方块是否紧密相连？"}
    B -- "否：Kernel 之间充满大段空白缝隙（Bubbles）<br/>CPU 轨道上 cudaLaunchKernel / Python 耗时比 GPU 计算还长" --> C["瓶颈类型 ①：CPU 发射延迟瓶颈<br/>(Launch-bound / GPU Starvation)"]
    B -- "是：GPU 轨道被 Kernel 连续填满，几乎无空泡<br/>进一步查看热点 Kernel 类型或用 ncu 检查硬件计数器" --> D{"观察热点 Kernel 算术强度与硬件利用率"}
    D -- "大量细碎逐元素/归约/归一化/转置 Kernel<br/>DRAM(HBM) 带宽利用率 >70%，Tensor Core 利用率 <20%" --> E["瓶颈类型 ②：HBM 显存带宽瓶颈<br/>(Memory-bound)"]
    D -- "大尺寸 GEMM / FlashAttention Kernel 占主导<br/>SM / Tensor Core 活跃度 >70%，接近芯片峰值 TFLOPS" --> F["瓶颈类型 ③：算力计算瓶颈<br/>(Compute-bound)"]

    C --> C1["根治对策：<br/>1. 算子融合减少 Kernel 发射总数<br/>2. torch.compile / CUDA Graphs 批量录制发射<br/>3. 消除循环内 .item() / print 隐式 CPU-GPU 同步"]
    E --> E1["根治对策：<br/>1. 算子融合 (Triton / torch.compile) 省去 HBM 往返<br/>2. 分块 (Tiling) 将中间态留在 Shared Memory/寄存器<br/>3. 降低存储精度 (FP32 -> BF16/FP8) 减半传输字节"]
    F --> F1["根治对策：<br/>1. 确认已启用低精度 Tensor Core (BF16 / FP8)<br/>2. 调优 GEMM Tile 尺寸消除尾波效应<br/>3. 扩展多卡并行 (进入第 7 讲分布式策略)"]
```

> [!warning] 最隐蔽的训练性能杀手：无意识的隐式同步（Implicit Synchronization）
> 在 Nsight Systems 时间线上，如果你发现每一步前向传播末尾 CPU 都会突然卡死等待 GPU 跑完，队列领先优势（CPU Run-ahead）瞬间归零，十有八九是有人在训练循环里写了 `if loss.item() > 10:`、`print(tensor)` 或 `tensor.cpu()`！这类操作为了把 GPU 上的一个标量拷回 CPU 内存，会在底层强制插入一次全局 `cudaStreamSynchronize`，彻底摧毁 CPU 提前向队列批量塞入下一步内核的异步流水线能力。

### 自测

某工程师编写了一段测试 GPU 向量点积与激活组合耗时的脚本，并在 H100 上得到了“令人惊喜的 `0.018 ms`（18 微秒）”：

```python
import time, torch

def bad_benchmark(N: int = 16384):
    a = torch.randn(N, N, device="cuda", dtype=torch.float32)
    b = torch.randn(N, N, device="cuda", dtype=torch.float32)
    t0 = time.perf_counter()
    c = torch.tanh(a @ b)
    t1 = time.perf_counter()
    return (t1 - t0) * 1000.0
```

1. **陷阱诊断**：这段 `bad_benchmark` 违反了稳态基准测试的哪三条核心规范？它测出来的 `0.018 ms` 在物理上实际测量的是哪一段动作的耗时？
2. **理论下界验算**：已知 H100 SXM 在纯 `FP32`（非 TF32，走 SIMT CUDA Core）下的峰值算力约为 $67\text{ TFLOPS}$（$67 \times 10^{12}\text{ FLOPs/s}$），即使开启 `TF32` Tensor Core 峰值算力也约为 $495\text{ TFLOPS}$。请计算 $N = 16384$ 时单次矩阵乘法 `a @ b` 的浮点运算量（FLOPs），并算出即便按 $495\text{ TFLOPS}$ 理论极限满载运行，`a @ b` 至少需要多少毫秒？以此定量揭穿 `0.018 ms` 的荒谬之处。

### 参考解答

1. **三条违规与 `0.018 ms` 的真实物理含义**：
   - **违规一（缺失结束同步屏障 `torch.cuda.synchronize()`）**：这是导致读数失真几百倍的罪魁祸首。`a @ b` 和 `torch.tanh` 都是异步发射的，CPU 把两条内核启动描述符推入 CUDA 流命令队列后立刻执行了 `t1 = time.perf_counter()`，此时 GPU 刚刚开始第一波分块计算。因此 **`0.018 ms`（18 微秒）测量的仅仅是 CPU 端完成两次 `aten` 算子分派与两次 `cudaLaunchKernel` 入队的纯主机端发射开销**！
   - **违规二（缺失预热 Warmup 与起始同步）**：首次运行 `a @ b` 会触发 cuBLAS 句柄初始化与内核选择缓存，首次运行未与稳态运行隔离。
   - **违规三（单次测量无重复取均值，且未采用 `torch.cuda.Event` 流内计时）**：单次采样易受主机调度与 GPU 初始频率未拉满（Boost Clock 爬坡）的干扰。

2. **理论时间下界核算**：
   - 两个 $16384 \times 16384$ 方阵相乘的浮点运算次数为：
     $$\text{FLOPs} = 2 N^3 = 2 \times (16384)^3 = 2 \times (2^{14})^3 = 2^{43} \approx 8.796 \times 10^{12}\text{ FLOPs} = 8.796\text{ TFLOPs}$$
   - 即便假设 H100 开启了 `TF32` Tensor Core 并达到 $100\%$ 理想峰值利用率（$495\text{ TFLOPS}$），仅算完 `a @ b` 的物理时间理论下界也至少为：
     $$t_{\min,\text{TF32}} = \frac{8.796 \times 10^{12}\text{ FLOPs}}{495 \times 10^{12}\text{ FLOPs/s}} \approx 0.01777\text{ s} = \mathbf{17.77\text{ ms}}$$
   - 若未开 `TF32` 而走纯 `FP32` SIMT（$67\text{ TFLOPS}$），理论下界更是高达 $\frac{8.796}{67} \approx \mathbf{131.28\text{ ms}}$！对比真实下界（$\ge 17.77\text{ ms}$）与错误读数（`0.018 ms`），两者相差整整 **1000 倍**——靠两行手算就能在 10 秒内识别出未同步的假 Benchmark。

### 本章小结

- **适用条件**：`Warmup + 双重 synchronize() + CUDA Event 多次采样` 是评测一切 PyTorch / Triton / CUDA 算子与端到端模块耗时不可妥协的基准协议；`PyTorch Profiler` 适合快速检视算子分派路径与热点内核命名，而 `Nsight Systems (nsys) + NVTX` 适合诊断跨层级的 CPU–GPU 异步流水线空泡与多阶段协同瓶颈。
- **失效与注意边界**：Profiler 本身开启 `with_stack=True` 时会给每次 CPU 算子调用注入额外的堆栈采集开销，因此**切勿在开启 Profiler 上下文的同一次运行里读取端到端墙钟时间作为 Benchmark 成绩**——Benchmark（追求零观测干扰）与 Profiling（追求细粒度归因）应当分两次独立运行。

---

## 三、算子融合与线程级自定义内核：从朴素 PyTorch 到手写 CUDA C++ 扩展

掌握了精密测量的尺子后，Percy Liang 在 `00:30:10–00:36:50` 切入了本讲的第一个完整实战案例：**GELU（Gaussian Error Linear Unit）激活函数**。这个在大语言模型（如 GPT-2/3、BERT、Gemma 等）的 MLP 层中无处不在的逐元素非线性算子，将把“算子融合（Kernel Fusion）为何能带来数倍加速”以及“如何手写第一个 CUDA C++ 内核”彻底讲透。

### 3.1 GELU 的数学形式与“三马竞速”基准实验

精确的 GELU 定义为输入标量 $x$ 乘以标准正态分布的累积分布函数 $\Phi(x)$。由于直接计算高斯误差函数 $\text{erf}$ 开销略高，深度学习框架中广泛采用 Hendrycks & Gimpel 提出的双曲正切（$\tanh$）高精度近似公式（注意常数 $\sqrt{2/\pi} \approx 0.79788456$）：

$$
\text{GELU}(x) = x \cdot \Phi(x) \approx \frac{1}{2} x \left( 1 + \tanh\!\left( \sqrt{\frac{2}{\pi}} \left( x + 0.044715\, x^3 \right) \right) \right)
$$

- $x$：输入激活张量中的任意标量元素（无量纲实数，在课堂基准测试中张量形状为 $16384 \times 16384$，数据类型为 `float32`）。
- $\Phi(x)$：标准正态分布 $\mathcal{N}(0, 1)$ 在 $x$ 处的累积分布概率（取值范围 $(0, 1)$）。
- $\sqrt{2/\pi}$：高斯密度缩放常数，数值约为 `0.79788456`。
- `0.044715`：三次项拟合系数（无量纲常数）。

围绕这同一个公式，Percy 在课堂上摆出了“三匹赛马”（即自定义算子五种途径中的第 ①、官方基准与第 ④ 种）同场竞技：
1. **朴素 PyTorch 逐算子组合（`naive_gelu`，途径 ①）**：直接照着公式写成 Python 算术表达式 `0.5 * x * (1 + torch.tanh(0.79788456 * (x + 0.044715 * x * x * x)))`；
2. **PyTorch 官方内置算子（`builtin_gelu`）**：调用底层由框架工程师预先用 C++/CUDA 编写好的 `torch.nn.functional.gelu(x, approximate="tanh")`；
3. **PyTorch 2.x 编译器自动优化（`compiled_gelu`，途径 ④）**：一行代码 `torch.compile(naive_gelu)`，把完全未优化的朴素函数直接交给 JIT 编译器。

![B200上GELU三种实现的数值一致性校验与16384方阵基准耗时对比](assets/Lec06-GPU高性能编程与Triton/gelu_three_implementations_benchmark.png)

来源时间：[00:31:15–00:32:35](https://www.bilibili.com/video/BV1msTD6CE6j?p=6&t=1875) — 读图要点：在测试点 `x = 1.0` 上，三种实现输出的数值完全一致（均为 `0.8412`）；但在 $16384 \times 16384$ 的大张量基准测试中，朴素实现耗时 `3.7583 ms`，而内置实现仅需 `0.6670 ms`（快 **5.63 倍**），`torch.compile` 版本仅需 `0.9388 ms`（快 **4.00 倍**）。

> [!note] B200（课堂现场）与 A100（`diy-llm` 参考）跨代实测数据对照
> 在 `diy-llm` 基于 **NVIDIA A100（HBM 带宽 2 TB/s）** 运行的完全相同尺寸（$16384 \times 16384$，`float32`）实验中，`manual_gelu` 耗时 **`8.1 ms`**，`pytorch_gelu` 耗时 **`1.1 ms`**，`torch.compile` 耗时 **`1.47 ms`**。对比课堂 **NVIDIA B200（HBM 带宽 8 TB/s）** 上的 `3.7583 ms`、`0.6670 ms`、`0.9388 ms`，可以看到各方案之间的加速比格局高度一致（融合后均提速 **4～7.3 倍**），且从 A100 升级到 B200 的绝对提速恰好反映出底层 HBM 显存带宽的跨代跃升！

### 3.2 Profiler 铁证：未融合算子的 HBM 往返流量账本 vs 单一融合内核

为什么做着一模一样的加减乘与 $\tanh$ 运算，朴素写法会慢出 5 到 7 倍？Percy 现场打开了三匹赛马的 PyTorch Profiler 剖析记录，真相瞬间水落石出。

先看朴素实现 `naive_gelu` 在终端中的真实内核调用清单（`00:32:45–00:33:55`）：

![朴素PyTorch实现GELU触发多个独立逐元素CUDA内核的Profiler剖析视图](assets/Lec06-GPU高性能编程与Triton/naive_gelu_multi_kernel_profiler.png)

来源时间：[00:32:45–00:33:55](https://www.bilibili.com/video/BV1msTD6CE6j?p=6&t=1965) — 读图要点：终端 `less` 视图清楚列出了 `BinaryFunctor`（二元乘法）、`AUnaryFunctor`（标量常数乘法）、`CUDAFunctor_add`（加法）、`CUDAFunctorOnSelf_add`（加常数 1）以及 `tanh_kernel_cuda` 等一长串彼此独立的逐元素 CUDA 内核。

在 PyTorch 默认的**即时执行模式（Eager Mode）**下，Python 解释器毫无全局视野，只能每遇到一个算术运算符就立刻启动一个独立的 CUDA 内核。让我们顺着表达式 `0.5 * x * (1 + torch.tanh(0.79788456 * (x + 0.044715 * x * x * x)))` 算一笔惊心动魄的 **HBM 显存读写字节账本**：
- 输入张量 $x$ 的尺寸为 $16384 \times 16384 = 268,435,456$ 个 `float32` 元素，**单份张量的体积高达 $268.44\text{ M} \times 4\text{ Bytes} \approx \mathbf{1.074\text{ GB}}$**（$1\text{ GiB}$），远远放不进几十 MB 的 L2 Cache！
- 在 Eager 模式下，这行表达式被拆解为 **8 个串行小内核**：
  1. $t_1 = 0.044715 \times x$（从 HBM 读 $x$，向 HBM 写 $t_1$：流量 $2 \times 1.074\text{ GB}$）
  2. $t_2 = t_1 \times x$（从 HBM 读 $t_1, x$，向 HBM 写 $t_2$：流量 $3 \times 1.074\text{ GB}$）
  3. $t_3 = t_2 \times x$（从 HBM 读 $t_2, x$，向 HBM 写 $t_3$：流量 $3 \times 1.074\text{ GB}$）
  4. $t_4 = x + t_3$（从 HBM 读 $x, t_3$，向 HBM 写 $t_4$：流量 $3 \times 1.074\text{ GB}$）
  5. $t_5 = 0.79788456 \times t_4$（读 $t_4$ 写 $t_5$：流量 $2 \times 1.074\text{ GB}$）
  6. $t_6 = \tanh(t_5)$（读 $t_5$ 写 $t_6$：流量 $2 \times 1.074\text{ GB}$）
  7. $t_7 = 1.0 + t_6$（读 $t_6$ 写 $t_7$：流量 $2 \times 1.074\text{ GB}$）
  8. $t_8 = 0.5 \times x$，再算 $y = t_8 \times t_7$（合计再读 3 次、写 2 次：流量 $5 \times 1.074\text{ GB}$）
- **总计 HBM 往返流量**：高达 **$22 \times 1.074\text{ GB} \approx \mathbf{23.62\text{ GB}}$**！（即便部分相邻相同指针读取有局部缓存命中，保底也有 $15\text{–}20\text{ GB}$ 的跨芯片 HBM 搬运）。按 A100 的 $2\text{ TB/s}$（即 $2\text{ GB/ms}$）显存带宽去除 $16\text{ GB}$，光搬数据就要耗掉 **$8.0\text{ ms}$**——与 A100 实测的 `8.1 ms` 分毫不差！按 B200 的有效单核流式带宽实测也耗去了 `3.76 ms`。

再看内置版本 `builtin_gelu` 与编译版本 `compiled_gelu` 的 Profiler 输出（`00:34:00–00:35:35`）：

![torch_compile自动融合生成单一Triton内核triton_poi_fused_add_mul_tanh_0的剖析结果](assets/Lec06-GPU高性能编程与Triton/torch_compile_fused_triton_gelu_profile.png)

来源时间：[00:34:20–00:35:35](https://www.bilibili.com/video/BV1msTD6CE6j?p=6&t=2060) — 读图要点：`builtin_gelu` 底层只调用了一个手写 C++ 内核 `GeluCUDAKernelImpl`，而 `torch.compile(naive_gelu)` 则将整张计算图融合重写为了**唯一一个 Triton 内核 `triton_poi_fused_add_mul_tanh_0`**，GPU 自耗时降至 `342 us` 量级。

当整条公式被**算子融合（Kernel Fusion）**进单个内核后，每个线程将 $x_i$ 从 HBM **读入寄存器 1 次**，在带宽高达 `447 TB/s` 的寄存器内部一口气做完立方、加法、$\tanh$ 与乘法，最后把结果 $y_i$ **写回 HBM 1 次**！总 HBM 流量从 $23.62\text{ GB}$ 骤降至理论极限下界 **$2 \times 1.074\text{ GB} = \mathbf{2.15\text{ GB}}$**（压缩了 **11 倍**！），在 A100（$2\text{ TB/s}$）上的理论极限传输时间恰好是 $2.15\text{ GB} / (2\text{ GB/ms}) \approx \mathbf{1.075\text{ ms}}$——这解释了为什么官方 `builtin_gelu` 在 A100 上跑出的 `1.1 ms` 已经逼近了物理光速天花板！

### 3.3 途径二实战：手写 CUDA C++ 线程级融合内核与 PyTorch `load_inline` 绑定

官方 `F.gelu` 之所以快，只是因为前人已经替标准 GELU 写好了底层 C++/CUDA 融合内核。如果我们发明了一个标准库里没有的新型融合激活门控函数（如将偏置加法、门控激活与量化截断三合一），该如何用 **CUDA C++（途径 ②）** 亲手写出这个融合内核并无缝接入 PyTorch？

在 CUDA 的**单线程级（Thread-level）思维模型**中，程序员站在“**某一个具体线程 $i$**”的第一人称视角编写函数 $f(i)$。由于硬件以包含 `blockDim.x` 个线程的 Thread Block 为单位组织成 Grid，当某个线程在 GPU 上醒来时，它必须利用三个硬件内置坐标变量算出自己负责的一维全局数组下标 $i$，并计算覆盖长度为 $N$ 的数组所需的总线程块数 $N_{\text{blocks}}$：

$$
i = \text{blockIdx.x} \cdot \text{blockDim.x} + \text{threadIdx.x}, \qquad N_{\text{blocks}} = \left\lceil \frac{N}{\text{blockDim.x}} \right\rceil = \left\lfloor \frac{N + \text{blockDim.x} - 1}{\text{blockDim.x}} \right\rfloor
$$

- $\text{blockIdx.x}$：当前线程所在 Thread Block 在一维 Grid 中的块序号（整数，$0 \le \text{blockIdx.x} < N_{\text{blocks}}$）。
- $\text{blockDim.x}$：每个 Thread Block 包含的线程数（即 `block_size`，如 `1024`）。
- $\text{threadIdx.x}$：当前线程在所属 Thread Block 内部的局部线程号（整数，$0 \le \text{threadIdx.x} < \text{blockDim.x}$）。
- $i$：映射出的一维全局元素索引。
- $N$：输入张量的总元素个数 `num_elements`；由于 $N$ 未必能被 $\text{blockDim.x}$ 整除，最后一个尾块中满足 $i \ge N$ 的多余线程必须用 `if (i < N)` 屏蔽，严防越界读写非法显存。

下面结合 `diy-llm` 第 5.3 节给出完整的手写 CUDA C++ 融合 GELU 内核、Host 包装函数与 PyTorch `load_inline` 即时编译绑定代码。阅读时请追踪假设输入长度为 $N = 1025$、`block_size = 1024` 时，两个 Block 共 $2048$ 个线程如何协同完成计算：

```python
import os
import torch
from torch.utils.cpp_extension import load_inline

# 调试自定义 CUDA 内核的黄金环境变量：强制所有内核同步启动，使越界报错精确定位到肇事行
# （注：正式跑 Benchmark 测速时应移除或设为 "0"，以免额外阻塞 CPU 流水线）
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

cuda_gelu_source = r"""
#include <math.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>

// 1. GPU 设备端内核 (__global__ 表示由 CPU 发起调用、在 GPU 网格上并行执行)
__global__ void gelu_kernel(const float* __restrict__ in,
                            float* __restrict__ out,
                            int num_elements) {
    // 计算当前线程负责的全局一维元素下标
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // 边界守卫：当 N=1025, blockDim.x=1024 时，Block 1 中 threadIdx.x >= 1 (即 i >= 1025) 的线程直接跳过
    if (i < num_elements) {
        // 仅从全局 HBM 读取 1 次 in[i] 到线程私有寄存器 x
        float x = in[i];
        // 全部中间立方、乘加与单精度 tanhf 均在超高速寄存器内融合完成（注意加 f 后缀避免隐式转双精度 double！）
        float inner = 0.79788456f * (x + 0.044715f * x * x * x);
        // 仅向全局 HBM 写回 1 次最终结果
        out[i] = 0.5f * x * (1.0f + tanhf(inner));
    }
}

inline unsigned int cdiv(unsigned int a, unsigned int b) {
    return (a + b - 1) / b;
}

// 2. CPU 主机端 C++ 包装函数（负责输入契约校验、输出张量分配与 <<<...>>> 内核发射）
torch::Tensor cuda_gelu(torch::Tensor x) {
    TORCH_CHECK(x.device().is_cuda(), "x must be a CUDA tensor");
    // 关键契约：内核按连续裸指针 in[i] 线性寻址，若传入转置等非连续视图必须报错或先 .contiguous()
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous in memory");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");

    // 重要优化：用 empty_like 而非 zeros_like！省去一次把 1.07 GB 全刷成 0 的冗余 HBM 写入内核
    torch::Tensor y = torch::empty_like(x);

    int num_elements = x.numel();
    int block_size = 256;  // 常见调优候选值：128 / 256 / 512 / 1024
    int num_blocks = cdiv(num_elements, block_size);

    // 使用 CUDA 三尖括号语法向当前默认流发射 Grid
    gelu_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), num_elements
    );
    // 捕获网格参数超限等异步发射期错误
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
"""

cpp_header = "torch::Tensor cuda_gelu(torch::Tensor x);"

# 利用 PyTorch load_inline 在后台调用 nvcc 编译为 Python C++ 扩展模块（首次调用约需十余秒编译）
# inline_module = load_inline(
#     name="inline_cuda_gelu",
#     cpp_sources=[cpp_header],
#     cuda_sources=[cuda_gelu_source],
#     functions=["cuda_gelu"],
#     extra_cuda_cflags=["-O3", "--use_fast_math"],
# )
```

**执行轨迹与实测性能剖析**：
- 当输入 $16384 \times 16384$ 张量时，在 `diy-llm` A100 实测中，这个短短二十几行的手写 `gelu_kernel` 将耗时从朴素 PyTorch 的 **`8.1 ms` 一举压到了 `1.8 ms`**（提速 **4.5 倍**），且 Profiler 证实 `gelu_kernel` 单一内核独占了 `100%` 的 GPU 计算时间，证明算子融合完全生效！
- **深度追问：为什么同样是“单一融合内核、1 读 1 写 HBM”，我们手写的朴素 CUDA 版本（`1.8 ms`）仍比 PyTorch 官方内置的 `GeluCUDAKernelImpl`（`1.1 ms`）慢了约 $40\%$？**
  仔细回看上面的 Profiler 截图，官方内核的全名叫做 **`vectorized_elementwise_kernel<4, ...>`**！其中的模板参数 `<4>` 揭示了差距所在：我们写的 `float x = in[i]` 每次只让单个线程发一条 32-bit（4 字节）标量加载指令 `LDG.E`；而官方内核将指针强转为 **`float4*`**，让单个线程用一条 **128-bit 向量加载指令 `LDG.E.128`** 一次性把连续 4 个 `float32` 抓进寄存器（即实施了 4 元素**线程粗化与向量化访存**），使指令发射条数减少为 $1/4$、内存控制器事务合并效率拉满！此外，若在 CUDA C++ 中不小心漏掉浮点字面量末尾的 `f`（把 `0.5f` 写成 `0.5`），C++ 会把整个算式隐式提升为 `double`（FP64）双精度运算，在消费级或数据中心 GPU 上性能甚至会暴跌数倍到数十倍！

### 3.4 延伸示例：当 CUDA C++ 遇上跨线程归约——为什么我们需要更高层的抽象？

正如 Percy 在 `00:37:10–00:38:30` 所总结的：对于 GELU 这类**纯逐元素算子**，手写 CUDA C++ 其实非常直白，甚至比后面要学的 Triton 更贴近直觉。**CUDA C++ 真正的编程复杂度悬崖，出现在需要跨线程协同通信的归约（Reduction）与矩阵乘法（GEMM）上**。

设想只把任务稍微升级一点点：用 CUDA C++ 写一个“单行装入单个 Block（如 256 个线程处理长度为 1024 的一行）”的**行级融合 Softmax**。为了求出整行的最大值 $m = \max_j x_j$ 和指数和 $\ell = \sum_j e^{x_j - m}$，在单线程视角的 CUDA C++ 里你不得不亲手伺候整套底层同步协议（补充代码骨架，供直观感受簿记负担）：

```cpp
// 补充对比骨架：CUDA C++ 实现块内行归约所需的繁琐两级同步协议
__device__ float block_reduce_sum(float val) {
    __shared__ float warp_sums[32]; // 最多 32 个 Warp 的中间槽位
    int lane = threadIdx.x & 31;    // Warp 内线程号 (0..31)
    int wid  = threadIdx.x >> 5;    // Warp 编号

    // 第 1 级：利用寄存器级 Warp Shuffle 指令在 32 个线程间做 5 轮蝴蝶折半归约
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    if (lane == 0) warp_sums[wid] = val;
    __syncthreads(); // 显式块级屏障 1：必须等所有 Warp 的 lane 0 都写完共享内存！

    // 第 2 级：唤醒第 0 个 Warp 把所有 Warp 的部分和读出来再做一次 Shuffle 归约
    val = (threadIdx.x < (blockDim.x >> 5)) ? warp_sums[lane] : 0.0f;
    if (wid == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_xor_sync(0xffffffff, val, offset);
        }
    }
    // 若还要把总和广播回全块所有线程做除法，还需写回 smem 并插入第 2 次 __syncthreads()！
    return val;
}
```

仅仅求一个行内总和，程序员就得手动推演位掩码 `0xffffffff`、蝴蝶偏移折半、共享内存槽位映射与多次 `__syncthreads()`（一旦漏写一处屏障或把屏障放进发散分支，就会引发极难复现的数据竞争或全卡死锁）；如果再升级到使用 Tensor Core 的分块矩阵乘法，还要手动编排异步拷贝 `cp.async` / TMA、多级双缓冲共享内存流水线以及前文讲过的 XOR Swizzling 消除 Bank Conflict。

这就引出了整门课承上启下的核心设计追问：**既然硬件调度的天然协作边界本身就是 Thread Block，我们能不能直接站在“一个 Thread Block 整体操作一块子向量/子矩阵”的粒度上用 Python 写算法，把块内如何拆给 128 个线程、如何做 `float4` 向量化、如何发 Warp Shuffle 归约和插入 `__syncthreads()` 统统交给编译器自动生成？** 这正是下一章的主角——**OpenAI Triton** 的诞生初衷。

### 自测

假设要对形状为 $(4096, 8192)$、数据类型为 `bfloat16`（每个元素占 **2 字节**）的隐藏层激活张量 $X$ 执行大模型(如 LLaMA-3 / Qwen2.5 / DeepSeek-V3)中最常见的门控激活子算子：

$$
Y = \text{SiLU}(U) \odot V, \qquad \text{其中 } \text{SiLU}(u) = \frac{u}{1 + e^{-u}}
$$

这里 $U, V \in \mathbb{R}^{4096 \times 8192}$ 是两个已在 HBM 中连续存储的 `bfloat16` 输入张量，$\odot$ 表示逐元素相乘，输出 $Y \in \mathbb{R}^{4096 \times 8192}$ 同样存为 `bfloat16`。
1. **HBM 字节流量对比**：若在 PyTorch Eager 模式下直接写 `y = (u / (1.0 + torch.exp(-u))) * v`（假设拆分为 `-u`、`exp`、`1 + ...`、`u / ...`、`... * v` 共 5 个独立逐元素内核，所有中间张量均以 `bfloat16` 读写 HBM），总共会产生多少 **MB（以 $10^6$ Bytes 或 $\text{MiB} = 2^{20}\text{ Bytes}$ 计，请注明单位）** 的 HBM 读写流量？若将其写成一个单一融合 CUDA/Triton 内核，总 HBM 读写流量降至多少？理论带宽加速比上限是多少倍？
2. **CUDA C++ 踩坑排错**：某同学手写该融合 CUDA 内核时写了如下两行：
   - Host 侧：`torch::Tensor y = torch::zeros_like(u);`（未检查 `u.is_contiguous()` 与 `v.is_contiguous()`）
   - Device 侧（无 `if` 判断）：`int i = blockIdx.x * blockDim.x + threadIdx.x; out[i] = (u[i] / (1.0 + exp(-u[i]))) * v[i];`
   请指出这段代码里潜伏的 **4 处功能 Bug 或严重性能退化点**。

### 参考解答

1. **HBM 读写流量精确核算**（以 $\text{MiB} = 2^{20}\text{ Bytes}$ 为单位，单张量元素数 $M = 4096 \times 8192 = 2^{12} \times 2^{13} = 2^{25} = 33,554,432$ 个，单张量体积 $S = 2^{25} \times 2\text{ B} = 2^{26}\text{ B} = \mathbf{64\text{ MiB}}$，约 $67.11\text{ MB}$）：
   - **未融合 Eager 模式（5 个独立内核）**：
     1) $t_1 = -u$：读 $u$，写 $t_1$（$2S$）；
     2) $t_2 = \exp(t_1)$：读 $t_1$，写 $t_2$（$2S$）；
     3) $t_3 = 1 + t_2$：读 $t_2$，写 $t_3$（$2S$）；
     4) $t_4 = u / t_3$：读 $u$ 和 $t_3$，写 $t_4$（$3S$）；
     5) $y = t_4 \odot v$：读 $t_4$ 和 $v$，写 $y$（$3S$）。
     合计访问 $2 + 2 + 2 + 3 + 3 = \mathbf{12}$ 份张量，总流量为 $12 \times 64\text{ MiB} = \mathbf{768\text{ MiB}}$（约 $805.31\text{ MB}$）。（注：若调用内置 `F.silu(u) * v`，则合并前 4 步为 1 个 SiLU 内核“读 $u$ 写 $t_4$”，再加乘法内核“读 $t_4, v$ 写 $y$”，合计也需 $2S + 3S = 5S = 320\text{ MiB}$）。
   - **单一融合内核（Fused SwiGLU Elementwise Kernel）**：每个位置仅从 HBM 读 1 次 $u_i$、读 1 次 $v_i$，在寄存器内转 `float32` 算完 $\text{SiLU}(u_i) \cdot v_i$ 后转回 `bfloat16` 写回 1 次 $y_i$，合计仅访问 $2\text{ 读} + 1\text{ 写} = \mathbf{3}$ 份张量，总流量降至 $3 \times 64\text{ MiB} = \mathbf{192\text{ MiB}}$（约 $201.33\text{ MB}$）。
   - **理论带宽加速比上限**：对比完全未融合表达式为 $12S / 3S = \mathbf{4.0\text{ 倍}}$（对比 `F.silu(u) * v` 两内核写法亦可达 $5S / 3S \approx \mathbf{1.67\text{ 倍}}$ 提速）。

2. **四处致命 Bug 与性能隐患诊断**：
   - **Bug 1（缺少尾块越界保护 `if (i < num_elements)`）**：当总元素数不能被 `blockDim.x` 整除时，最后一个 Block 的多余线程会越界读写 `out[i]`，破坏相邻张量显存或直接触发 `CUDA error: an illegal memory access was encountered`。
   - **Bug 2（缺少 `is_contiguous()` 连续性校验或步幅寻址）**：如果上游传入的 $U, V$ 是通过 `chunk(2, dim=-1)` 从合并投影矩阵 `[B, S, 2*D]` 沿最后一维切分出来的视图（**注意：SwiGLU 工程实现中 `u, v = gate_up.chunk(2, dim=-1)` 恰恰是非连续的跨步张量！**），裸指针 `u[i]` 会把原本属于 `v` 的交错内存当成 `u` 读进来，算出完全错误的结果且不报任何异常！
   - **性能隐患 3（误用 `zeros_like` 代替 `empty_like`）**：在进入融合内核覆盖全部 `64 MiB` 输出之前，白白多启动了一个 `memset` 内核向 HBM 多写了一次 `64 MiB` 的零，令总访存量从 $3S$ 退化到 $4S$（白白损失 $25\%$ 性能）。
   - **性能隐患 4（双精度字面量 `1.0` 与双精度 `exp(...)`）**：C++ 中 `1.0` 和 `exp` 默认均为 `double`（FP64）重载，导致 GPU 被迫唤醒极其稀疏慢速的 FP64 单元计算指数（且与 `__nv_bfloat16` 转换不兼容），必须先显式转为 `float` 并使用单精度 `1.0f` 与 `expf(...)`。

### 本章小结

- **适用条件**：当性能剖析确认耗时由一串连续的**访存受限（Memory-bound）逐元素运算**主导时，将多个算子合并进单一内核（算子融合）消除中间张量的 HBM 往返读写，是收益最确定、加速比直接正比于“融合前 HBM 读写总字节数 / 融合后 HBM 读写总字节数”的核心手段。
- **失效与注意边界**：手写线程级 CUDA C++ 配合 `load_inline` 能赋予程序员对寄存器、向量指令（`float4`）与特殊硬件单元的终极控制力，但必须严守内存连续性契约（或显式传入步幅）、边界检查与单精度指令后缀；一旦算子从逐元素升级为需要块内跨线程通信与共享内存分块流水线的复杂算子，纯手写 CUDA C++ 的同步簿记成本将急剧攀升，此时应转向下一章介绍的 OpenAI Triton 块级抽象。

---

## 四、OpenAI Triton 块级编程模型（上）：逐元素算子与底层 PTX 汇编透视

在第三章末尾我们看到，PyTorch 站在**全张量（Whole-Tensor）**的宏观视角写代码（`C = A @ B`），完全隐藏了片上内存与融合时机；而 CUDA C++ 站在**单个标量线程（Single-Thread）**的微观视角写代码（`out[i] = f(in[i])`），一旦涉及跨线程归约或分块矩阵乘，程序员就得陷入 Shared Memory 地址混洗、Warp Shuffle 与 `__syncthreads()` 同步屏障的泥潭。

2021 年由 OpenAI 提出（最初由 Philippe Tillet 主导研发）的领域特定语言与编译器 **Triton（途径 ③）**，正是精准卡在这两个极端正中间的黄金抽象层——**以线程块为中心（Block-level Programming Model）**。

### 4.1 编程抽象光谱：Tensor-level ↔ Block-level ↔ Thread-level

课堂上（`00:38:20–00:39:50`），Percy Liang 将这三层抽象定位于一张清晰的职责切分光谱：

| 维度 | PyTorch（张量级 Tensor-level） | **OpenAI Triton（块级 Block-level）** | CUDA C++（线程级 Thread-level） |
| --- | --- | --- | --- |
| **程序员编写的单元** | 操作整个巨型矩阵/张量的算式 | **单个程序实例（Program Instance，对应 1 个 Thread Block）如何搬运并计算一块瓦片（Tile）** | 单个物理线程如何处理 1 个（或几个）标量元素 |
| **并发身份标识** | 无（全自动隐藏） | `tl.program_id(axis)`（只有**块坐标**，代码中根本没有 `threadIdx`！） | `blockIdx` **+** `threadIdx` |
| **内核中变量的类型** | 驻留在 HBM 的任意大 `torch.Tensor` | 驻留在片上 SRAM/寄存器的 $2^k$ 长度**小块张量（Block Tensor）与指针块** | 单个标量寄存器（`float`）或显式 `__shared__` 数组 |
| **谁负责块间划分（Tiling）** | 框架算子库写死 | **程序员显式控制**（决定 `BLOCK_SIZE`、L2 遍历顺序与融合边界） | **程序员显式控制** |
| **谁负责块内线程调度与同步** | 框架算子库写死 | **Triton 编译器全自动完成**（自动合并访存、分配共享内存、消除 Bank Conflict、调用 Tensor Core、插入屏障） | **程序员手动编写**（`float4`、Swizzling、`__syncthreads()`、WGMMA） |

> [!important] Triton 的核心心智模型转换：从“函数返回值”转向“显式指针块数据搬运”
> 在 PyTorch 中，我们习惯函数式思维 `y = f(x)`；进入 `@triton.jit` 内核后，**不存在 `return y` 返回张量的概念**！每一个 Triton 程序实例（Program Instance）本质上是一个被派发到某个 SM 上的搬运工，它的全部生命周期严格遵循五步标准节拍：
> **① 唤醒查号（`tl.program_id`） → ② 构造指针偏移向量（`base + tl.arange`） → ③ 构造边界掩码（`mask`） → ④ 从 HBM 整块加载到片上（`tl.load`）并做向量化/矩阵计算 → ⑤ 将结果整块写回 HBM（`tl.store`）**。

### 4.2 Triton 第一课：手写 Fused GELU 的 Host 网格划分与 Kernel 五步范式

Percy 在 `00:40:00–00:46:15` 从一维长度为 `8192` 的向量入手，逐行推演了第一个 Triton 融合 GELU 算子。整个实现由运行在 CPU 上的普通 Python **Host 包装函数 `triton_gelu`** 与运行在 GPU 上的 **`@triton.jit` 内核函数 `triton_gelu_kernel`** 两部分组成。

先看 Host 端的网格切分与奇特的方括号启动语法：

![Triton_GELU主机端输出张量预分配与8192元素切分8个Block的启动代码](assets/Lec06-GPU高性能编程与Triton/triton_gelu_host_grid_launch.png)

来源时间：[00:40:20–00:42:18](https://www.bilibili.com/video/BV1msTD6CE6j?p=6&t=2420) — 读图要点：Host 端先校验 `x.is_cuda` 与 `x.is_contiguous()`，显式调用 `torch.empty_like(x)` 预分配输出缓冲区 `y`；随后将 `8192` 个元素按 `BLOCK_SIZE = 1024` 向上取整切分为 `num_blocks = 8` 个块，并通过 `triton_gelu_kernel[(num_blocks,)](...)` 发射一维网格。

为什么一个 `8192` 甚至 `2.68 亿` 维的大张量不能让 1 个 Block 一口吞下？因为单个 SM 的寄存器与 Shared Memory 只有 `256 KB`！因此，Host 端选定块大小 `BLOCK_SIZE = 1024`（在 Triton 中，块大小通常取 **2 的整数次幂**，以便编译器对齐向量指令与折半归约树），调用 `triton.cdiv(num_elements, BLOCK_SIZE)` 计算出一维 Grid 的总块数 `(num_blocks,)`，并把输入张量 `x`、输出张量 `y` 直接传进去——**Triton 运行时会自动提取 `torch.Tensor` 在 HBM 中的底层首地址裸指针（等价于 C++ 中的 `x.data_ptr<float>()`，可将其直观理解为首元素 `x[0]` 在显存中的 64 位整数地址）**传给内核的 `x_ptr` 和 `y_ptr`！

接下来进入 GPU 端，看被 `@triton.jit` 装饰的 `triton_gelu_kernel` 完整代码：

![triton_gelu_kernel块级指针偏移与掩码越界保护及指数等价tanh融合计算代码](assets/Lec06-GPU高性能编程与Triton/triton_gelu_kernel_block_pointers.png)

来源时间：[00:43:00–00:46:10](https://www.bilibili.com/video/BV1msTD6CE6j?p=6&t=2580) — 读图要点：内核内无任何单线程循环，全部变量均为长度为 `BLOCK_SIZE` 的一维块向量；由于 Triton 核心原语库未直接暴露 `tl.tanh`，课堂利用双曲正切恒等式 $\tanh(a) = \frac{e^{2a}-1}{e^{2a}+1}$ 通过 `tl.exp(2 * a)` 在寄存器内完成融合计算。

为了彻底看穿“块级指针运算”与“边界掩码”在非整除尾块上的精妙配合，我们将完整代码列出，并构造一个**微型非整除输入算例（设总元素个数 `num_elements = 10`，块大小 `BLOCK_SIZE = 4`）**手工追踪全部 `num_blocks = cdiv(10, 4) = 3` 个并发程序实例（`pid = 0, 1, 2`）的每一步内部状态：

```python
import torch
import triton
import triton.language as tl

@triton.jit
def triton_gelu_kernel(
    x_ptr,                        # 输入张量首元素在 HBM 中的起始指针 (标量地址)
    y_ptr,                        # 输出张量首元素在 HBM 中的起始指针 (标量地址)
    num_elements: int,            # 张量总元素数 N (运行期动态整数)
    BLOCK_SIZE: tl.constexpr,     # 每个块负责的元素个数 (编译期静态常量，必须是 2 的幂)
):
    # 1. 唤醒定身份：获取当前线程块在一维 Grid (axis=0) 中的块编号 pid ∈ {0, 1, ..., num_blocks-1}
    pid = tl.program_id(axis=0)
    # 2. 计算当前块负责的起始元素下标 (标量整数)
    start = pid * BLOCK_SIZE

    # 3. 构造长度为 BLOCK_SIZE 的全局下标向量与指针偏移向量！
    # tl.arange(0, BLOCK_SIZE) 生成编译期形状已知的连续相对偏移向量 [0, 1, ..., BLOCK_SIZE-1]
    offsets = start + tl.arange(0, BLOCK_SIZE)

    # 4. 构造布尔越界保护掩码向量 (形状同样为 [BLOCK_SIZE])
    mask = offsets < num_elements

    # 5. 带掩码向量化加载：x_ptr (标量基址) + offsets (向量偏移) -> 广播为一组连续 HBM 地址向量！
    # 对于 mask 为 False 的越界槽位，硬件直接跳过内存读取（默认填充 0.0），绝不触发非法访存
    x = tl.load(x_ptr + offsets, mask=mask)

    # 6. 片上寄存器内融合数学计算（所有算术均在形状为 [BLOCK_SIZE] 的块张量上逐项并行）
    # 利用恒等式 tanh(a) = (e^{2a} - 1) / (e^{2a} + 1) 表达双曲正切
    a = 0.79788456 * (x + 0.044715 * x * x * x)
    exp_2a = tl.exp(2.0 * a)
    tanh_a = (exp_2a - 1.0) / (exp_2a + 1.0)
    y = 0.5 * x * (1.0 + tanh_a)

    # 7. 带掩码向量化写回：仅将 mask 为 True 的有效槽位写回 HBM，越界槽位绝不污染相邻显存
    tl.store(y_ptr + offsets, y, mask=mask)


def triton_gelu(x: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda and x.is_contiguous(), "Input must be a contiguous CUDA tensor"
    y = torch.empty_like(x)
    num_elements = x.numel()
    # Grid 可以是一个整数元组，也可以是一个接收 meta 字典的 lambda 函数：
    grid = lambda meta: (triton.cdiv(num_elements, meta["BLOCK_SIZE"]),)
    triton_gelu_kernel[grid](x, y, num_elements, BLOCK_SIZE=1024)
    return y
```

**微型非整除输入状态追踪表（设输入数组 `x = [x0, x1, ..., x9]`，`num_elements = 10`，`BLOCK_SIZE = 4`）**：

| 程序实例 `pid` | `start = pid * 4` | `offsets`（长度 4 向量） | `mask = offsets < 10` | `tl.load(x_ptr + offsets, mask=mask)` 读入片上的向量 | `tl.store` 实际写入 HBM 的地址槽位 |
| --- | --- | --- | --- | --- | --- |
| **`pid = 0`** | `0` | `[0, 1, 2, 3]` | `[True, True, True, True]` | `[x0, x1, x2, x3]`（满载 4 个元素） | `y[0], y[1], y[2], y[3]` |
| **`pid = 1`** | `4` | `[4, 5, 6, 7]` | `[True, True, True, True]` | `[x4, x5, x6, x7]`（满载 4 个元素） | `y[4], y[5], y[6], y[7]` |
| **`pid = 2`（尾块）** | `8` | `[8, 9, 10, 11]` | `[True, True, False, False]` | `[x8, x9, 0.0, 0.0]`（后两项被掩码拦截，不读 `x[10..11]`！） | **仅写入 `y[8], y[9]`**（后两项跳过写入！） |

请留意两个在写 Triton 代码时至关重要的细节：
1. **为什么 `BLOCK_SIZE` 必须加类型注解 `tl.constexpr`？** 因为在 GPU 的静态寄存器分配模型中，一个线程块内的张量切片形状必须在**编译期（Compile-time）**完全确定，编译器才能算出每个物理线程需要分摊多少个寄存器。`tl.arange(0, BLOCK_SIZE)` 只接受编译期常量作为边界；若漏写 `: tl.constexpr`，JIT 编译器会直接报错。
2. **补充数值稳定性提示（大数值下 `tl.exp(2 * a)` 的上溢隐患）**：课堂为了代码极简使用了 `(exp(2a) - 1) / (exp(2a) + 1)`。但请注意：当输入激活 $x = 10.0$ 时，$a \approx 44.5$，$2a \approx 89.0$，恰好处在 `float32` 指数上溢阈值（$\ln(3.4 \times 10^{38}) \approx 88.72$）边缘，导致 `exp(2a) = +inf`，进而出现 `inf / inf = NaN`！在工业级生产内核中，有两种稳健修法：要么直接调用底层 CUDA 数学设备库 `tl.extra.cuda.libdevice.tanh(a)`（兼具最高速度与全定义域精度），要么改写为恒不产生正指数爆炸的等价形式 $\tanh(a) = 2\,\sigma(2a) - 1$（或对 $a \ge 0$ 用 $\frac{1 - e^{-2a}}{1 + e^{-2a}}$）。

### 4.3 揭开编译器的“善意谎言”：逐行解剖 Triton 生成的 PTX 中间汇编代码

写完 `triton_gelu_kernel` 后，课堂现场（`00:47:20–00:57:10`）爆发了一连串极具深度的学生追问：“我们在代码里写的局部变量 `x = tl.load(...)` 到底被放进了共享内存还是寄存器？GPU 硬件里明明只有标量线程和 Tensor Core，并没有一个叫‘1024 维块向量计算器’的物理部件，这段代码在底层究竟是怎么跑起来的？执行 `tl.load` 时会不会把整个 SM 卡死？”

Percy 笑着给出了一个精辟的回答：**“从某种意义上说，Triton 给你讲了一个善意的谎言（In some sense it's a lie）——GPU 上并没有直接运行 Python 或块向量解释器，Triton 编译器在幕后把你的块级代码翻译成了单线程级的 PTX 中间汇编！”**

为了彻底破除黑盒神秘感，Percy 现场点开了 `triton_gelu_kernel` 编译产出的 **`triton_gelu-ptx.txt`** 文件逐行带读。在 NVIDIA 编译工具链中，代码经历如下降维管线：
`Triton Python (@triton.jit) → Triton-IR → Triton-GPU IR (布局与线程划分) → LLVM IR → PTX (虚拟 GPU 汇编 ISA) → ptxas 汇编器 → SASS (特定架构物理机器码)`。

让我们直接凝视课堂画面上那段真实的 **PTX（Parallel Thread Execution）代码**（`00:51:02–00:54:15`）：

![Triton编译生成的PTX中间汇编代码展示v4向量加载与8元素线程粗化](assets/Lec06-GPU高性能编程与Triton/triton_gelu_ptx_thread_coarsening.png)

来源时间：[00:51:02–00:54:15](https://www.bilibili.com/video/BV1msTD6CE6j?p=6&t=3062) — 读图要点：第 63 行 `@%p2 ld.global.v4.b32 { %r5, %r6, %r7, %r8 }, [ %rd2 + 0 ];` 展示了带谓词掩码 `@%p2` 保护的 128 位四元素向量化全局 HBM 加载；紧接着第 66–73 行连续 8 条 `mul.f32` 指令同时对 `%r1` 至 `%r8` 八个寄存器乘以十六进制浮点常数 `0f3D372713`，铁证了编译器自动令 1 个物理线程粗化处理 8 个元素！

对照课堂展示了三次滚动的完整 PTX 文件（结合 `00:51:38` 头部与上图第 62–83 行主体），我们可以从这几十行汇编里读出 **4 个震撼的底层真相**：

1. **块内究竟启动了多少个物理线程？答案：`.reqntid 128`（4 个 Warp）！**
   在 Host 代码里我们写了 `BLOCK_SIZE = 1024`，很多初学者误以为这会启动 1024 个物理线程。但查看 PTX 文件头部的指令 `.reqntid 128`（默认 `num_warps=4`，即 $4 \times 32 = 128$ 个线程/CTA）便知：**Triton 编译器只启动了 128 个物理线程来共同承包这 1024 个元素**！
2. **编译器自动实施了 8 倍线程粗化（Thread Coarsening）与 `v4`（`float4`）128-bit 向量化访存！**
   $1024\text{ 个元素} \div 128\text{ 个物理线程} = \mathbf{8\text{ 个元素/线程}}$！再看上图第 63 行：
   ```ptx
   @%p2 ld.global.v4.b32 { %r5, %r6, %r7, %r8 }, [ %rd2 + 0 ];
   ```
   - `@%p2` 是我们在 Python 里写的 `mask = offsets < num_elements` 编译而成的**硬件谓词寄存器守卫（Predicated Execution）**——无需触发高代价的 `bra` 跳转分支，若 `%p2` 为假，该指令在当前线程上直接静默化为空操作！
   - `ld.global.v4.b32` 表示**单条指令一次性从全局显存（HBM）向寄存器打包读取 4 个连续的 32 位字（即 `128 bits = 16 Bytes`）**！每个线程连续发两条 `ld.global.v4.b32`，就把 8 个元素装进了 `%r1`～`%r8` 八个寄存器。还记得第三章我们追问“为什么手写标量 CUDA C++（`1.8 ms`）比官方 `vectorized_elementwise_kernel<4>`（`1.1 ms`）慢”吗？**在 Triton 里，你明明只写了最朴素的 `tl.load`，编译器却自动替你生成了最顶级的 128-bit 向量加载与 8 路寄存器展开**！
3. **数据压根没去 Shared Memory，而是直通寄存器（HBM → Registers → HBM）！**
   回答前面同学的第一问：对于逐元素 GELU，线程之间没有任何数据交换需求。Triton 编译器极其聪明地跳过了 Shared Memory 中转，直接生成 `ld.global` 把数据从 HBM 读入线程私有寄存器 `%r1..%r8`，紧接着在第 66–73 行连发 8 条浮点乘法：
   ```ptx
   mul.f32  %r25, %r1, 0f3D372713;   // 0x3D372713 正是 0.044715 的 IEEE 754 单精度十六进制编码！
   ...
   mul.f32  %r32, %r8, 0f3D372713;
   ```
   算完全部指数与乘加后，直接用底部的 `st.global.v4.b32` 把结果从寄存器写回 HBM。只有当下一章遇到 `tl.sum`、`tl.max` 或 `tl.dot` 等需要跨线程协作的操作时，编译器才会自动开辟并读写 Shared Memory！
4. **所有物理线程运行同一份 PTX 代码，靠 `%ctaid.x` 与 `%tid.x` 区分身份**：
   在 `00:51:38` 的 PTX 头部第 32 行与第 37 行清晰写着：
   ```ptx
   mov.u32  %r17, %ctaid.x;   // 读取当前 CTA (Thread Block) 编号 -> 对应 tl.program_id(0)
   shl.b32  %r18, %r17, 10;   // 左移 10 位，即 pid * 1024 (start = pid * BLOCK_SIZE)！
   mov.u32  %r20, %tid.x;     // 读取块内物理线程编号 (0..127) -> 对应 tl.arange 拆分后的线程偏移！
   ```
   可以看到，`pid * 1024` 甚至被编译器静态优化成了单周期的按位左移 10 位指令 `shl.b32 %r18, %r17, 10`（因为 $2^{10} = 1024$）。

课堂该段末尾（`00:55:55–00:56:55`），一位学生给出了极其精彩的操作系统类比，与 Percy 的现场回应共同把“指令阻塞与硬件切换”彻底闭环：

> [!quote] 课堂高信号问答实录（`00:55:55–00:56:55`）
> **学生追问**：所以当我的线程块被调度到某个 SM 上、执行到这条 `tl.load`（底层的 `ld.global`）时，它是不是有点像 CPU 上的系统调用陷入（Trap）？我得干等几百个周期等 HBM 数据回来，在这期间我不能干等着占着茅坑，SM 会把别的就绪任务切过来先跑；等我的内存数据到了，调度器再切回我这里接着往下算？
>
> **Percy Liang**：完全正确，一模一样（Yes, exactly right）！在 Triton 代码里 `x = tl.load(...)` 看起来像一条顺序执行的语句，在底层这批线程确实要在这一行停顿（Block）很多个时钟周期等待 HBM。但请记住第一章讲的：**同一个 SM 上同时驻留着多个 Warp 乃至多个 Thread Block**。当当前 Warp 撞上内存等待墙时，硬件 Warp 调度器立刻零开销切去运行同一个 SM 上另一个已经就绪的 Warp 或 Thread Block；等 HBM 把数据送进 `%r1..%r8` 寄存器后，调度器再切回来继续执行下面的 `mul.f32`。你写代码时完全不用操心这件事，硬件全权替你兜底。

### 自测

假设你在 Triton 中编写了一个一维向量缩放加法内核（AXPY：$y = \alpha x + \beta$），设定输入元素总数 `num_elements = 1000`（数据类型 `float32`），启动配置为 **`BLOCK_SIZE = 256`**，且保持 Triton 默认的 **`num_warps = 4`**（即每个 Thread Block 分配 $4 \times 32 = 128$ 个物理线程）：
1. **网格与掩码边界计算**：Host 端 `triton.cdiv(1000, 256)` 会启动多少个程序实例（Program Instances）？在最后一个尾块实例中，`pid` 是多少？该尾块的 `offsets` 向量起止范围是多少？其中**哪一段全局偏移量区间**对应的 `mask` 为 `False`（被屏蔽）？
2. **底层 PTX 映射推演**：在此配置（`BLOCK_SIZE = 256, num_warps = 4`）下，Triton 编译器生成的 PTX 汇编会让**每个物理线程**负责处理多少个 `float32` 元素？如果输入总元素数只有 `1000`，而在 NVIDIA B200（`148` 个 SM）上运行该内核，从第一章的硬件利用率视角看这会产生什么严重瓶颈？

### 参考解答

1. **网格数量与尾块掩码精确区间**：
   - 启动程序实例（Thread Block）总数：$\lceil 1000 / 256 \rceil = \lfloor (1000 + 255) / 256 \rfloor = \lfloor 1255 / 256 \rfloor = \mathbf{4}$ 个（编号 `pid` $\in \{0, 1, 2, 3\}$）。
   - 最后一个尾块的编号为 **`pid = 3`**。
   - 其起始下标 `start = 3 * 256 = 768`，因此 `offsets = 768 + tl.arange(0, 256)` 覆盖的闭区间为 **`[768, 1023]`**（共 256 个槽位）。
   - 由于 `num_elements = 1000`，合法下标仅到 `999` 为止（即 `[768, 999]` 共 232 个槽位的 `mask` 为 `True`）；**从 `1000` 到 `1023`（即 `offsets ∈ [1000, 1023]`，共 24 个越界偏移量）的 `mask` 均为 `False`**，在 `tl.load` 与 `tl.store` 时被硬件谓词寄存器精确屏蔽。

2. **单线程粗化倍数与 B200 低占用率诊断**：
   - 每个 Block 负责 `BLOCK_SIZE = 256` 个元素，块内共有 `num_warps * 32 = 4 * 32 = 128` 个物理线程，因此每个物理线程被分配处理 $256 / 128 = \mathbf{2\text{ 个}}$ `float32` 元素（在 PTX 层可合并为一条 64-bit `ld.global.v2.b32` 双字加载指令）。
   - **硬件瓶颈诊断**：整个 Grid 仅仅启动了 **4 个 Thread Block**！把 4 个 Block 扔到拥有 **148 个 SM** 的 B200 芯片上，最多只能唤醒 4 个 SM 干活，其余 **$148 - 4 = 144$ 个 SM（高达 $97.3\%$ 的芯片算力与片上带宽）全程彻底闲置**，且总耗时将完全被微秒级的 CPU 内核发射延迟（Launch Overhead）统治。这也再次印证了第二章的结论：小数据量张量喂不饱现代大核 GPU。

### 本章小结

- **适用条件**：Triton 的块级（Block-level）抽象将“算法级分块与算子融合决策”留给程序员用简洁的 Python 表达，而将“块内线程粗化、`v4` 向量化加载、寄存器分配与谓词掩码守卫”自动化下沉至 PTX 编译期，是当前编写自定义逐元素与中等复杂度融合算子性价比最高的主流工具。
- **失效与注意边界**：`BLOCK_SIZE` 必须声明为 `tl.constexpr` 且取 2 的整数次幂；但请牢记 `BLOCK_SIZE` 指的是**单块处理的数据元素个数**而非物理线程数（物理线程数由超参数 `num_warps * 32` 决定）；当需要利用硬件最新一代刚发布而 Triton 编译器尚未暴露原语的底层指令（如特定 FP4 张量核心或精细 Warp 特化流水线）时，仍需回退至 CUTLASS / CuTe / ThunderKittens 或内联 PTX。

---

## 五、OpenAI Triton 块级编程模型（下）：片上归约、分块矩阵乘法与 L2 Cache Swizzling

正如 Percy Liang 在 `00:57:20–00:58:05` 给出的路线图所言：逐元素 GELU 只是热身，因为元素之间互不交谈；真正展现 Triton 块级抽象威力的，是需要跨元素聚合信息的**归约算子（Reductions）**与**矩阵乘法（Matrix Multiplication）**。本章我们将沿着课堂难度阶梯连闯三关：**单行可塞进单块的 Fused Softmax → 单行塞不进单块的块内瓦片循环（Tiled Row Sum 与 Online Softmax）→ 二维分块融合矩阵乘法（Tiled GEMM）及 L2 Cache Swizzling 调度优化**。走完这三关，你就集齐了亲手实现 FlashAttention 的全部积木！

### 5.1 单行可装入单块的片上归约：Fused Softmax 与 `other=-inf` 掩码铁律

给定形状为 $M \times N$ 的二维注意力得分或 Logits 矩阵 $X \in \mathbb{R}^{M \times N}$，按行（即沿最后一维 `dim=-1`）求数值稳定 **Safe Softmax** 的标准数学定义为：对每一行 $i \in \{0, \dots, M-1\}$，先求该行最大值 $m_i$，减去最大值防止指数爆炸后再求指数与归一化概率 $Y_{i,j}$：

$$
m_i = \max_{0 \le k < N} X_{i, k}, \qquad Y_{i, j} = \frac{\exp(X_{i, j} - m_i)}{\sum_{k=0}^{N-1} \exp(X_{i, k} - m_i)}
$$

- $M, N$：输入矩阵的行数与列数（正整数；在 Transformer 注意力层中，$M$ 对应 $\text{Batch} \times \text{Heads} \times S_q$，$N$ 对应键序列长度 $S_k$）。
- $m_i$：第 $i$ 行所有元素的最大值（用于保证 $X_{i,j} - m_i \le 0$，从而 $\exp(X_{i,j} - m_i) \in (0, 1]$ 绝不上溢为 `inf`）。
- $Y_{i,j}$：归一化后的第 $i$ 行第 $j$ 列输出概率，满足 $Y_{i,j} \in (0, 1]$ 且 $\sum_{j=0}^{N-1} Y_{i,j} = 1$。

#### 1. 朴素 PyTorch 实现的 $8MN$ 显存流量账本

如果在纯 PyTorch Eager 模式（不加 `torch.compile`）下写出五步标准朴素实现（课堂讲义第 419–440 行，`00:58:50–01:00:15`），每一行 Python 代码都会启动一个独立的 CUDA 内核并经历一次完整的 HBM 往返读写：
1. `x_max = x.max(dim=1)[0]`：**读 $MN$**，写 $M$；
2. `x_safe = x - x_max[:, None]`：**读 $MN + M$**，**写 $MN$**；
3. `numerator = torch.exp(x_safe)`：**读 $MN$**，**写 $MN$**；
4. `denominator = numerator.sum(dim=1)`：**读 $MN$**，写 $M$；
5. `y = numerator / denominator[:, None]`：**读 $MN + M$**，**写 $MN$**。

把账单加总：**总共从 HBM 读取了 $5MN + 2M \approx 5MN$ 个元素，向 HBM 写入了 $3MN + 2M \approx 3MN$ 个元素，合计发生约 $8MN$ 次 HBM 元素访存**！而从信息论底线来看，输入只有一个 $M \times N$ 矩阵、输出也只有一个 $M \times N$ 矩阵，理想状态下只需 **读 $1MN$ + 写 $1MN$ = $2MN$ 次访存**——朴素写法整整多搬运了 **4 倍** 的冤枉数据！

#### 2. Triton 单行单块融合设计：1 个 Program Instance 承包整整 1 行

当单行宽度 $N$ 不算太大、能够装进单个 SM 的片上存储（例如 $N \le 4096$ 或 $8192$，取 `BLOCK_SIZE = triton.next_power_of_2(N)`）时，Percy 给出了最自然的分块映射（`01:00:20–01:03:52`）：**因为 Softmax 不同行之间彻底独立、没有任何跨行依赖，我们直接启动 $M$ 个线程块（Grid = `(M,)`），让第 `row_idx = pid` 号线程块独自把第 `row_idx` 行完整读进片上，在片上一次性做完求最大值、减最大值、求指数、求和与除法，最后一次性写回 HBM！**

![Triton行级融合Softmax每个程序实例独立承包单行四步计算的流水线图](assets/Lec06-GPU高性能编程与Triton/triton_softmax_row_block_pipeline.png)

来源时间：[01:00:20–01:01:45](https://www.bilibili.com/video/BV1msTD6CE6j?p=6&t=3620) — 读图要点：输入矩阵的每一行分配给一个独立的 Program Instance（如 `row 1` 分配给 `pid=1`）；块间零通信，单块内部串起 `tl.load -> subtract max -> exp + sum -> normalize tl.store`，将 HBM 访问彻底压缩至 1 读 1 写。

下面是课堂现场完整展开的 `@triton.jit def triton_softmax_kernel` 源码画面：

![triton_softmax_kernel步幅行寻址与负无穷掩码填充完整源码](assets/Lec06-GPU高性能编程与Triton/triton_softmax_kernel_code.png)

来源时间：[01:02:20–01:03:52](https://www.bilibili.com/video/BV1msTD6CE6j?p=6&t=3740) — 读图要点：第 471 行利用行步幅 `row_idx * x_row_stride` 定位当前行首指针；第 473 行在 `tl.load` 中对超出实际列数 `num_cols` 的补齐槽位显式指定填充值 `other=float("-inf")`，随后像写单行 NumPy/PyTorch 一样调用 `tl.max`、`tl.exp` 与 `tl.sum` 完成片上归约。

为了彻底吃透这段工业级高频模板，我们将 Host 端与 Kernel 端代码补齐并重点剖析其中的**两大工程精髓**：

```python
import torch
import triton
import triton.language as tl

@triton.jit
def triton_softmax_kernel(
    x_ptr, y_ptr,
    x_row_stride: int,            # X 中相邻两行首元素在内存中的间隔元素数 (即 x.stride(0))
    y_row_stride: int,            # Y 中相邻两行首元素在内存中的间隔元素数 (即 y.stride(0))
    num_cols: int,                # 实际列数 N
    BLOCK_SIZE: tl.constexpr,     # >= num_cols 的最小 2 的幂 (例如 N=1000 -> BLOCK_SIZE=1024)
):
    # 每个程序实例独立负责第 row_idx 行
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < num_cols

    # 利用 stride 定位第 row_idx 行起始地址，兼容非紧凑行间距切片！
    x_start_ptr = x_ptr + row_idx * x_row_stride
    # 致命细节：越界槽位必须填充 -inf，绝不能用默认的 0.0！
    x_row = tl.load(x_start_ptr + col_offsets, mask=mask, other=float("-inf"))

    # 以下四行全部在 SM 片上寄存器与 Shared Memory (通过 Warp Shuffle + smem 树形归约) 内完成
    x_safe = x_row - tl.max(x_row, axis=0)
    numerator = tl.exp(x_safe)
    denominator = tl.sum(numerator, axis=0)
    y_row = numerator / denominator

    # 仅将有效列写回 HBM (共 1 读 1 写 = 2MN 流量，理论带宽提速 4 倍！)
    y_start_ptr = y_ptr + row_idx * y_row_stride
    tl.store(y_start_ptr + col_offsets, y_row, mask=mask)


def triton_softmax(x: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda and x.ndim == 2
    M, N = x.shape
    y = torch.empty_like(x)
    # 取大于等于列数 N 的最小 2 的幂作为块大小
    BLOCK_SIZE = triton.next_power_of_2(N)
    triton_softmax_kernel[(M,)](
        x, y,
        x.stride(0), y.stride(0),
        N, BLOCK_SIZE=BLOCK_SIZE,
    )
    return y
```

> [!warning] 数学正确性生死线：为什么 `tl.load` 的 `other` 必须设为 `-float("inf")`？
> 假设某一行实际只有 $N = 2$ 个元素，且全为负数：`x_actual = [-5.0, -2.0]`。因为 `BLOCK_SIZE = triton.next_power_of_2(2)`（若设为 `4` 以观察补齐效应），槽位 `2` 和 `3` 的 `mask` 为 `False`。
> - **正确做法（`other=-inf`）**：片上向量为 `[-5.0, -2.0, -inf, -inf]`。
>   1) 求最大值 `tl.max`：$\max(-5, -2, -\infty, -\infty) = \mathbf{-2.0}$（$-\infty$ 是取最大值运算的**单位元/幺元**，绝不干扰真实最大值！）；
>   2) 减最大值求指数：$[e^{-3}, e^{0}, e^{-\infty}, e^{-\infty}] = [0.0498, 1.0, \mathbf{0.0}, \mathbf{0.0}]$（$e^{-\infty} = 0$ 又恰好变成加法求和运算的**单位元**，绝不污染分母！）；
>   3) 归一化输出前两项：$[0.0498 / 1.0498, 1.0 / 1.0498] = \mathbf{[0.0474, 0.9526]}$，完全精确！
> - **错误做法（漏写 `other`，默认填充 `0.0`）**：片上向量变成 `[-5.0, -2.0, 0.0, 0.0]`。
>   1) 伪造的 `0.0` 比真实元素 `-2.0` 还要大，导致 `tl.max` 被篡改为 `0.0`；
>   2) 求指数变成 $[e^{-5}, e^{-2}, e^{0}, e^{0}] = [0.0067, 0.1353, \mathbf{1.0}, \mathbf{1.0}]$，两个幽灵槽位居然在分母里多塞进了 $1.0 + 1.0 = \mathbf{2.0}$ 的权重！
>   3) 最终写回的有效列概率变成了 $[0.0067 / 2.142, 0.1353 / 2.142] = \mathbf{[0.0031, 0.0632]}$——整行概率之和甚至只剩 $0.066$，模型直接训崩！
> **口诀**：在带掩码的片上归约中，`other` 必须严格填该归约代数的**单位元（Identity Element）**——求 `sum` 填 `0.0`，求 `prod` 填 `1.0`，求 `max` 或 `softmax` 填 `-inf`，求 `min` 填 `+inf`！

### 5.2 单行超出单块容量时的块内瓦片循环（Baby Tiling）：`row_sum` 与 Online Softmax 延伸

单行单块的 `triton_softmax_kernel` 写起来简直像写普通 NumPy 一样轻松，课堂上有同学立刻敏锐发问（`01:04:22`）：**“如果矩阵的一行特别宽，比如长上下文注意力中列数 $N = 65536$ 甚至 $131072$，或者大词表 $N = 151936$，根本塞不进单个 Block 的 `256 KB` 片上 SRAM（Triton 单块元素上限通常为 `65536` 或受寄存器溢出限制推荐 `1024–8192`），该怎么办？”**

Percy 在 `01:05:25–01:11:45` 引入了分块编程最重要的一块拼图——**块内瓦片迭代（Tiling within a Thread Block，讲义亲切地称之为 Baby Tiling）**，并用最纯粹的按行求和算子 `row_sum` 画出了一幅极其清晰的多线程寄存器累加轨迹图：

![超长行分片归约row_sum单Block内4个线程滑窗遍历3个Tile的状态追踪图](assets/Lec06-GPU高性能编程与Triton/triton_tiled_row_sum_trace_diagram.png)

来源时间：[01:06:45–01:08:25](https://www.bilibili.com/video/BV1msTD6CE6j?p=6&t=4005) — 读图要点：输入矩阵第 1 行共 `n_cols = 10` 列 `[3, 1, 4, 1, 5, 9, 2, 6, 5, 3]`，仍由单个 `block 1 (pid=1)` 负责整行，但块宽度仅 `BLOCK_SIZE = 4`（对应逻辑槽位 `t0..t3`）；线程块在 `for` 循环中沿列方向分 3 步滑过 `tile 0 (cols 0-3)`、`tile 1 (cols 4-7)` 与 `tile 2 (cols 8-11，后两列掩码置零)`，将每个槽位的值累加到各自的寄存器 `acc` 中，循环结束后仅做一次跨线程树形归约 `tl.sum(acc)` 即得 `out[1] = 39`。

#### 1. 核心概念辨析：Block（线程块） vs Tile（数据瓦片）

Percy 在 `01:11:00–01:11:35` 专门停下来强调了初学者最容易混淆的一对概念：
- 在第四章的逐元素 **GELU** 中，我们把长度为 `8192` 的数组切成了 8 段，**每一段是一个独立的 `Block`**，8 个 Block 互不往来、并行跑完就结束了；
- 在这里的超长行 **`row_sum`** 中，因为整行的 10 个（或 40960 个）元素最终必须加成一个标量总和，如果拆给多个不同的 Block，Block 之间无法直接共享片上 Shared Memory，就只能退回慢速 HBM 做二次原子累加。因此，**我们依然让 1 个 `Block` 承包整整 1 行，但把这一行的数据切分成 $\lceil N / \text{BLOCK\_SIZE} \rceil$ 个连续的数据瓦片（`Tiles`），由这同一个 `Block` 在内部跑一个 `for` 循环，像贪吃蛇一样一块瓦片接一块瓦片地吞进片上寄存器累加**！

让我们对照上图与课堂第 516–536 行源码，追踪第 1 行输入数据 `[3, 1, 4, 1, 5, 9, 2, 6, 5, 3]`（`N = 10, BLOCK_SIZE = 4`）的完整运行轨迹：

```python
@triton.jit
def row_sum_kernel(
    x_ptr, out_ptr,
    N: int,                       # 每行总列数 (此例 N = 10；真实场景如 N = 40960)
    BLOCK_SIZE: tl.constexpr,     # 单个瓦片宽度 (此例 BLOCK_SIZE = 4；真实场景如 1024)
):
    row = tl.program_id(0)        # 当前 Block 承包第 row 行

    # 在片上寄存器中初始化长度为 BLOCK_SIZE 的局部累加器向量 [0.0, 0.0, 0.0, 0.0]
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # 块内循环：以 BLOCK_SIZE 为步长，沿该行从左向右滑过所有 Tile！
    for start in range(0, N, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        # 注意求和的加法单位元是 0.0，因此越界位置必须设 other=0.0！
        x_tile = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
        # 向量级对应槽位直接相加（纯寄存器内指令，零跨线程同步开销！）
        acc += x_tile

    # 所有 Tile 遍历完毕后，仅在最后执行 1 次块内跨线程树形归约 (Warp Shuffle + Shared Memory)
    result = tl.sum(acc, axis=0)
    # 将归约得到的单个标量写回 HBM 的 out[row]
    tl.store(out_ptr + row, result)
```

请注意这里一个极妙的性能细节：**为什么不在 `for` 循环内部每读一个 Tile 就调一次 `tl.sum(x_tile)`，而是维护一个向量累加器 `acc += x_tile` 到循环外才调一次 `tl.sum(acc)`？** 因为 `acc += x_tile` 是各个线程在自己私有寄存器里的独立标量加法，零通信、零同步；而 `tl.sum` 需要跨线程做 Warp Shuffle 乃至写 Shared Memory 同步！把 `tl.sum` 提到循环外，就把 $\lceil N / B \rceil$ 次跨线程同步压缩成了 **仅最后 1 次**！

#### 2. 补充推导：从 Tiled `row_sum` 到超长行 **Online Softmax**（通往 FlashAttention 的桥梁）

学会了 `row_sum` 的瓦片循环后，自然会问：**如果超长行（$N > \text{BLOCK\_SIZE}$）要求的是 Softmax，该怎么分瓦片循环？**
- **两遍瓦片循环法（2-Pass Tiled Softmax）**：第一遍 `for` 循环滑过该行所有 Tile 求出全局行最大值 $m = \max x$，第二遍 `for` 循环再滑过所有 Tile 累加分母 $\ell = \sum e^{x - m}$，第三遍循环再读一次写出 $e^{x - m} / \ell$——这需要从 HBM 重复读取该行 **3 次**！
- **在线重缩放单遍统计法（Online Softmax，Milakov & Gimelshein 2018）**：能否只扫 **1 遍** Tile 就同时拿到精确的全局最大值 $m$ 与全局指数和 $\ell$？可以！设处理完前 $t-1$ 个瓦片后的历史局部最大值为 $m^{(t-1)}$、相对于 $m^{(t-1)}$ 的历史局部指数和为 $\ell^{(t-1)} = \sum_{j < \text{tile } t} e^{x_j - m^{(t-1)}}$。当第 $t$ 个瓦片 $X^{(t)}$ 到来（其块内最大值为 $\tilde{m}^{(t)} = \max X^{(t)}$）时，只需利用指数乘法法则 $e^{x - m_{\text{new}}} = e^{x - m_{\text{old}}} \cdot e^{m_{\text{old}} - m_{\text{new}}}$ 对旧累加和乘以一个修正因子，即可一步完成精确状态递推：

$$
m^{(t)} = \max\!\left(m^{(t-1)},\; \tilde{m}^{(t)}\right), \qquad \ell^{(t)} = \ell^{(t-1)} \cdot \exp\!\left(m^{(t-1)} - m^{(t)}\right) + \sum_{x \in X^{(t)}} \exp\!\left(x - m^{(t)}\right)
$$

- $m^{(t)}$：扫描完第 $t$ 个瓦片后的最新运行最大值（初始值 $m^{(0)} = -\infty$）。
- $\tilde{m}^{(t)}$：当前第 $t$ 个瓦片内部的元素最大值。
- $\ell^{(t)}$：相对于最新最大值 $m^{(t)}$ 对齐后的精确累计指数分母（初始值 $\ell^{(0)} = 0$）。

等一遍循环走完最后一个瓦片 $T$ 时，$m^{(T)}$ 和 $\ell^{(T)}$ 与两遍扫描算出的全局最大值和全局分母**在代数上恒等**！如果再进一步把注意力输出 $O = \text{Softmax}(Q K^\top) V$ 对 $V$ 的乘加也放进同一个在线重缩放递推循环里——恭喜你，你已经独立推导出了 **FlashAttention** 的核心数学引擎！

### 5.3 分块矩阵乘法（Tiled GEMM）与 Epilogue 激活融合：从 $O(1)$ 到 $O(B)$ 的算术强度跃迁

压轴登场的是深度学习皇冠上的明珠（占大模型总计算量 $95\%$ 以上）——**矩阵乘法融合激活算子** $C = \text{ReLU}(A B)$，其中 $A \in \mathbb{R}^{M \times K}$，$B \in \mathbb{R}^{K \times N}$，$C \in \mathbb{R}^{M \times N}$。在 `01:12:00–01:22:05` 的 10 分钟里，Percy Liang 从**算术强度（Arithmetic Intensity）**第一性原理出发，给出了本讲最精彩的一段三级递进推导（为简洁统一起见，先以每个元素占 $b$ 字节——如 `float32` 为 $b=4$、`bfloat16` 为 $b=2$——核算总 FLOPs $2MNK$ 与 HBM 字节传输量之比）。

#### 1. 三种策略的算术强度演进账本

- **策略一：朴素逐元素内积（Naive Elementwise Inner-product）——算术强度 $O(1)$，彻底卡死在 HBM**
  固定输出矩阵的某一个标量元素 $C_{m, n}$，让一个线程跑循环 `for k in range(K): acc += A[m, k] * B[k, n]` 直接从 HBM 读取。
  - 计算量：总共 $MN$ 个输出元素，每个元素做 $K$ 次乘加（2 FLOPs），总计 $2MNK\text{ FLOPs}$。
  - 灾难性的重复读取：计算 $C_{1, 1}$ 时从 HBM 读了一遍 $A$ 的第 1 行；计算旁边的 $C_{1, 2}$ 时，**又从慢速 HBM 重新读了一遍完全相同的 $A$ 的第 1 行**！总 HBM 读取高达 $2MNK$ 个元素，加上写出 $MN$ 个元素，算术强度为：
    $$I_{\text{naive}} = \frac{2MNK}{(2MNK + MN)\,b} \approx \frac{1}{b}\;\text{FLOPs/Byte}$$
    对于 `float32`（$b=4$），算术强度仅有可怜的 **$0.25\text{ FLOPs/Byte}$**！要知道 NVIDIA B200 的 `BF16` Tensor Core 峰值算力约 $2250\text{ TFLOPS}$、HBM 带宽 $8\text{ TB/s}$，其 Roofline 计算饱和拐点高达 $2250 / 8 \approx \mathbf{281\text{ FLOPs/Byte}}$（即便纯 `FP32` 拐点也在 $10\text{ FLOPs/Byte}$ 左右）——$0.25$ 意味着 GPU 超过 $98\%$ 的算力都在饥饿空转等 HBM！

- **策略二：乌托邦全量上片（Idealized Full-SRAM）——算术强度 $O(N)$，但片上内存根本装不下**
  假想单个 SM 的 Shared Memory 无限大，我们把整张 $A$（$MK$ 个元素）和整张 $B$（$KN$ 个元素）一次性全搬进 Shared Memory，算完 $C$ 后一次性写出 $MN$ 个元素。在方阵 $M=N=K$ 情形下，算术强度瞬间起飞至 $I_{\text{ideal}} = \frac{2N^3}{3N^2 b} = \frac{2N}{3b} = O(N)$！可惜当 $N = 8192$ 时，两张 `bfloat16` 输入矩阵需要 $2 \times 8192^2 \times 2\text{ B} = \mathbf{256\text{ MB}}$，而 B200 单个 SM 的 Shared Memory 只有 **`256 KB`**——整整差了 **1000 倍**！

- **策略三：经典分块矩阵乘法（Tiled GEMM）——“全局如朴素，局部如乌托邦”，算术强度跃升至 $O(B)$！**
  Percy 用一句极富哲理的话概括了分块的核心思想：**“Globally it looks like the naive approach, locally it looks like the idealized approach（宏观上像朴素法一样分步迭代，微观局部上像理想法一样在片上吃干榨净每一次复用）”**！

![分块矩阵乘法Tiled_GEMM三矩阵瓦片扫描与片上共享内存累加原理图](assets/Lec06-GPU高性能编程与Triton/tiled_matmul_shared_memory_diagram.png)

来源时间：[01:16:20–01:18:50](https://www.bilibili.com/video/BV1msTD6CE6j?p=6&t=4580) — 读图要点：将输出矩阵 $C$ 划分为若干橙色输出瓦片（每个输出瓦片绑定一个独立的 Thread Block）；为算出该橙色块，该 Thread Block 沿共享内积维同步滑动紫色条带中的成对深蓝色输入瓦片（$A$ 的行瓦片与 $B$ 的列瓦片），将其加载到片上 Shared Memory 执行小矩阵乘并累加到片上部分和中，全部滑完后仅向 HBM 写出一次橙色结果块。

让我们严格推导 **Tiled GEMM** 的算术强度公式，看看分块尺寸是如何把算子推过 Roofline 拐点的！设我们将输出矩阵 $C$ 切分为尺寸 $B_M \times B_N$ 的输出瓦片（全网格共启动 $\frac{M}{B_M} \cdot \frac{N}{B_N}$ 个独立的 Thread Block），在每个 Thread Block 内部，沿共享维度 $K$ 以步长 $B_K$ 分成 $\frac{K}{B_K}$ 拍循环：
- 在每一拍循环中，当前 Block 从 HBM 加载一块 $B_M \times B_K$ 的 $A$ 瓦片与一块 $B_K \times B_N$ 的 $B$ 瓦片到片上 Shared Memory（满足 $(B_M B_K + B_K B_N) b \le \text{SRAM 容量}$），并在片上驱动 Tensor Core 完成这两块小矩阵的乘加（产生 $2 B_M B_N B_K$ FLOPs）；
- 走完整个 $K$ 维循环后，单个 Thread Block 完成的总计算量与总 HBM 字节传输量之比（即 Tiled GEMM 的真实算术强度 $I_{\text{tiled}}$，忽略远小于主循环项或被大 $K$ 摊薄的最后一次 $B_M B_N b$ 写回项，同时给出保留完整写回项的精确式）为：

$$
I_{\text{tiled}} = \frac{2 B_M B_N K}{\left[ \frac{K}{B_K} (B_M B_K + B_K B_N) + B_M B_N \right] b} = \frac{2}{b \left( \frac{1}{B_N} + \frac{1}{B_M} + \frac{1}{K} \right)} \xrightarrow{K \gg B,\; B_M = B_N = B} \frac{B}{b}
$$

- $B_M, B_N$：单个 Thread Block 负责的输出矩阵 $C$ 瓦片的行高与列宽（如 `128` $\times$ `128` 或 `128` $\times$ `256`）。
- $B_K$：内层循环每次沿共享内积维度 $K$ 步进加载的瓦片深度（如 `32` 或 `64`；注意化简后 $B_K$ 在主项中被约去，说明**输出块面积 $B_M, B_N$ 决定了片上复用倍率上限**，而 $B_K$ 用于控制单步片上 Shared Memory 占用不超过 `256 KB`！）。
- $b$：单个元素的字节数（`bfloat16` / `float16` 为 `2`，`float8` 为 `1`，`float32` 为 `4`）。
- $I_{\text{tiled}}$：分块后的算术强度（单位：$\text{FLOPs/Byte}$）。

**数值验算**：取 `bfloat16`（$b = 2$）、大内积维 $K = 8192$，选定经典分块尺寸 $B_M = B_N = 128, B_K = 64$：
- 单步片上输入瓦片占用：$(128 \times 64 + 64 \times 128) \times 2\text{ B} = \mathbf{32\text{ KB}}$（即使开 3 级流水线双/三缓冲也仅需 $96\text{ KB}$，轻松放进单 SM `256 KB` Shared Memory！），外加片上 `FP32` 累加器 $128 \times 128 \times 4\text{ B} = 64\text{ KB}$；
- 算术强度从朴素法的 $1/2 = 0.5\text{ FLOPs/Byte}$ 直接暴涨 **126 倍** 至 $\frac{2}{2(1/128 + 1/128 + 1/8192)} \approx \mathbf{63.5\text{ FLOPs/Byte}}$；若进一步取大块 $B_M = 256, B_N = 256$（并结合下一节的芯片级 L2 Cache 跨 SM 复用），有效算术强度即可突破 **`128～280+ FLOPs/Byte`**，稳稳跨入 Tensor Core 满载的 **Compute-bound** 黄金区！

#### 2. 多维步幅（Stride）二维广播指针与 Triton `matmul_kernel` 逐行精讲

在把二维矩阵放进一维线性显存时，PyTorch 采用**步幅（Strides）**将逻辑二维坐标 $(r, c)$ 映射为一维线性偏移量 $\text{offset}(r, c) = r \cdot s_r + c \cdot s_c$（课堂 `01:19:03–01:19:48` 用 $2 \times 4$ 矩阵现场演示：行优先连续存储时 `(stride_row, stride_col) = (4, 1)`，故 $(1, 2)$ 映射到 $1\times 4 + 2\times 1 = 6$；**一旦对矩阵调用零拷贝转置 `.T`，底层内存分毫未动，仅仅是步幅元组翻转成了 `(1, 4)`**！因此只要内核接收步幅参数而非写死 `r * N + c`，就能零成本原生支持任意转置矩阵输入！）。

看课堂现场（`01:20:00–01:22:02`）展示的完整二维分块融合矩阵乘法 `triton_matmul_relu_kernel` 核心循环：

![Triton二维分块矩阵乘融合ReLU内核的广播指针块与累加循环代码](assets/Lec06-GPU高性能编程与Triton/triton_matmul_relu_kernel_2d_pointers.png)

来源时间：[01:20:00–01:22:02](https://www.bilibili.com/video/BV1msTD6CE6j?p=6&t=4800) — 读图要点：第 656–657 行利用 `[:, None]` 列向量与 `[None, :]` 行向量的广播加法一次性构造出形状为 `[BLOCK_M, BLOCK_K]` 与 `[BLOCK_K, BLOCK_N]` 的二维指针块；`for` 循环内调用 `tl.dot(a, b)` 驱动 Tensor Core 累加至 `FP32` 累加器 `acc`，并在第 670 行写回 HBM 前顺手在片上施加 `tl.maximum(acc, 0.0)` 实现零额外访存的 ReLU 算子融合。

下面给出完整可运行的二维分块 GEMM + Epilogue 激活融合代码，并拆解其中最精妙的**二维指针矩阵广播与步进技巧**：

```python
import torch
import triton
import triton.language as tl

@triton.jit
def triton_matmul_relu_kernel(
    a_ptr, b_ptr, c_ptr,
    M: int, N: int, K: int,
    stride_am: int, stride_ak: int,   # A 的行步幅与列步幅
    stride_bk: int, stride_bn: int,   # B 的行步幅与列步幅
    stride_cm: int, stride_cn: int,   # C 的行步幅与列步幅
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # 1. 二维网格定位：当前程序实例负责计算输出矩阵 C 的第 (pid_m, pid_n) 号瓦片
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    # 2. 构造一维行/列索引向量
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # 形状: [BLOCK_M]
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # 形状: [BLOCK_N]
    offs_k = tl.arange(0, BLOCK_K)                    # 形状: [BLOCK_K]

    # 3. 二维广播构造初始瓦片的指针矩阵！
    # offs_m[:, None] 形状 [BLOCK_M, 1]，offs_k[None, :] 形状 [1, BLOCK_K]
    # 两者相加自动广播成形状为 [BLOCK_M, BLOCK_K] 的二维地址矩阵！
    a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

    # 4. 在片上分配 FP32 高精度累加器（即使输入是 FP16/BF16，累加器也必须用 FP32 防精度损失！）
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # 5. 沿共享内积维度 K 滑动成对瓦片
    for k in range(0, K, BLOCK_K):
        # 二维联合边界掩码：越界槽位必须填 0.0（保证点积乘加中 0 * x = 0 不污染内积和！）
        a_mask = (offs_m[:, None] < M) & (offs_k[None, :] + k < K)
        b_mask = (offs_k[:, None] + k < K) & (offs_n[None, :] < N)
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)

        # 调用片上矩阵乘原语（当输入为 FP16/BF16/TF32 且尺寸 >=16 时，自动编译为硬件 Tensor Core 指令！）
        acc += tl.dot(a, b)

        # 指针矩阵整体向前平移一个瓦片步长 BLOCK_K
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # 6. 尾声算子融合（Epilogue Fusion）：趁 acc 还在超高速寄存器里，零额外 HBM 流量顺手做完 ReLU（或 GELU）！
    acc = tl.maximum(acc, 0.0)

    # 7. 若输出为 BF16/FP16 可在此处 acc = acc.to(tl.bfloat16)，随后一次性写回 HBM
    c_ptrs = c_ptr + (offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn)
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)
```

### 5.4 补充推导与关键进阶优化：L2 Cache Swizzling（分组块调度重排）

上面的 `triton_matmul_relu_kernel` 已经把 **单 SM 内部的 Shared Memory 复用** 做到了极致；但在冲击 cuBLAS $95\%+$ 峰值性能的最后一公里上，还有一个横跨**多个 SM 之间芯片级 L2 Cache（A100 `40 MB` / B200 `126 MB`）**的经典优化——**L2 Cache Swizzling（分组程序块重排，Grouped Ordering）**。

**问题出在哪里？**
假设输出矩阵 $C$ 被划分为 $8 \times 8 = 64$ 个输出瓦片，芯片同时能并发执行 **9 个 Thread Block**。
- **朴素行优先发射顺序（Row-major Launch Order）**：前 9 个被同时派发到各 SM 的输出块依次是第 0 行的 `(0,0)..(0,7)` 和第 1 行的 `(1,0)`：
  - 为了算出这 9 个输出块，芯片必须从 HBM 把 $A$ 的 **2 个行条带**（第 0、1 行）以及 $B$ 的 **全部 8 个列条带**（第 0..7 列）统统拉进 L2 Cache——**共需从慢速 HBM 读取 $2 + 8 = \mathbf{10}$ 个输入大条带**！而且当后续轮到第 2 行的 `(2,0)..(2,7)` 上场时，前面读过的 $B$ 的列条带可能早就被挤出了容量有限的 L2 Cache，不得不从 HBM 重读一遍！
- **分组重排发射顺序（Grouped / Swizzled Launch Order，设 `GROUP_SIZE_M = 3`）**：我们把一维 `pid = tl.program_id(0)`（启动一维总块数 `grid = (num_pid_m * num_pid_n,)`）在软件层重映射为一个 $3 \times 3$ 的小方格优先顺序——前 9 个并发输出块变成左上角紧凑的 $3 \times 3$ 子块 `{(0..2, 0..2)}`：
  - 算出同样 **9 个输出块**，现在只需要从 HBM 拉取 $A$ 的 **3 个行条带**（行 `0, 1, 2`）+ $B$ 的 **3 个列条带**（列 `0, 1, 2`）= **仅仅 $\mathbf{6}$ 个输入大条带**！
  - **HBM 实际未命中流量立减 $(10 - 6) / 10 = \mathbf{40\%}$**！

这个只需在内核开头替换 8 行索引映射却能白捡 $10\%\sim 30\%$ 真实吞吐提升的工业级标准公式如下（可直接替换上一节代码的第 1 步，配合 `@triton.autotune` 搜索最优 `GROUP_SIZE_M`，通常取 `8`）：

```python
    # 补充标准模板：L2 Cache Grouped Swizzling 将一维 pid 映射为高局部性二维 (pid_m, pid_n)
    pid = tl.program_id(axis=0)                     # 一维启动总网格: (num_pid_m * num_pid_n,)
    num_pid_m = tl.cdiv(M, BLOCK_M)                 # M 方向总瓦片数
    num_pid_n = tl.cdiv(N, BLOCK_N)                 # N 方向总瓦片数

    # 每个超级组 (Super-group) 包含连续 GROUP_SIZE_M 行的全部列瓦片
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group              # 当前 pid 属于第几个超级组
    first_pid_m = group_id * GROUP_SIZE_M           # 该超级组的起始行瓦片号
    # 边界保护：最后一个超级组剩下的行数可能不足 GROUP_SIZE_M！
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)

    # 在超级组内部采取“列主序”扫描：每走满 group_size_m 行才推进到下一列！
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
```

我们可以快速手算核验上述代码在 `num_pid_m = 4, num_pid_n = 4, GROUP_SIZE_M = 2` 时前 6 个 `pid` 的落点：`num_pid_in_group = 8`，`pid = 0, 1, 2, 3, 4, 5` 依次映射为 **`(0,0), (1,0), (0,1), (1,1), (0,2), (1,2)`**——完美形成以 `2` 行为高度向右推进的紧凑二维砖块，且绝不越界！

### 自测

1. **Online Softmax 单遍瓦片手工推演**：设某行共有 $N = 4$ 个元素 `x = [1.0, 3.0, 4.0, 2.0]`，受限于微型演示块大小 `BLOCK_SIZE = 2`，被切分为两个瓦片 `Tile 1 = [1.0, 3.0]` 与 `Tile 2 = [4.0, 2.0]`。请利用 5.2 节的 **Online Softmax 单遍递推公式**，一步步算出扫描完 `Tile 1` 后的 $(m^{(1)}, \ell^{(1)})$ 以及扫描完 `Tile 2` 后的 $(m^{(2)}, \ell^{(2)})$（保留以 $e$ 为底的精确解析表达式即可），并验证最终得到的 $\ell^{(2)}$ 是否严格等于全局一步法 $\sum_{j=0}^{3} e^{x_j - 4.0}$。
2. **Tiled GEMM 算术强度与 L2 Swizzling 核算**：在 **NVIDIA H100 SXM**（`BF16` Tensor Core 峰值算力 $989\text{ TFLOPS}$，HBM 带宽 $3.35\text{ TB/s}$）上计算大矩阵乘法 $M = N = K = 16384$，输入输出均为 `bfloat16`（$b = 2\text{ Bytes}$）：
   - H100 在 `BF16` 下的 Roofline 算术强度拐点（Ridge Point）是多少 $\text{FLOPs/Byte}$？若不计 L2 Cache 跨 SM 复用、仅靠单 SM 共享内存对称分块 $B_M = B_N = B$，理论上 $B$ 至少要取多大才能令单块算术强度 $I_{\text{tiled}} \approx B / b$ 达到该拐点？为什么在实际工程中 $B_M = B_N = 128$ 或 $128 \times 256$ 配合 **L2 Cache Swizzling** 就能跑出接近峰值的算力？

### 参考解答

1. **Online Softmax 两步状态递推手算验证**：
   - 初始状态：$m^{(0)} = -\infty$，$\ell^{(0)} = 0$。
   - **第 1 步（吞入 `Tile 1 = [1.0, 3.0]`）**：
     - 块内局部最大值 $\tilde{m}^{(1)} = \max(1.0, 3.0) = 3.0$；
     - 更新运行最大值：$m^{(1)} = \max(-\infty, 3.0) = \mathbf{3.0}$；
     - 更新运行分母：$\ell^{(1)} = 0 \cdot e^{-\infty - 3.0} + \left(e^{1.0 - 3.0} + e^{3.0 - 3.0}\right) = \mathbf{e^{-2} + 1}$。
   - **第 2 步（吞入 `Tile 2 = [4.0, 2.0]`）**：
     - 块内局部最大值 $\tilde{m}^{(2)} = \max(4.0, 2.0) = 4.0$；
     - 更新运行最大值：$m^{(2)} = \max(3.0, 4.0) = \mathbf{4.0}$（发现了更大的新峰值 `4.0`！）；
     - 利用重缩放因子 $e^{m^{(1)} - m^{(2)}} = e^{3.0 - 4.0} = e^{-1}$ 修正历史累加和并加上当前块贡献：
       $$\ell^{(2)} = \ell^{(1)} \cdot e^{3.0 - 4.0} + \left(e^{4.0 - 4.0} + e^{2.0 - 4.0}\right) = (e^{-2} + 1) e^{-1} + (1 + e^{-2}) = \mathbf{e^{-3} + e^{-1} + 1 + e^{-2}}$$
   - **恒等核验**：全局一步法先知全局最大值为 $4.0$，直接算分母为 $e^{1-4} + e^{3-4} + e^{4-4} + e^{2-4} = e^{-3} + e^{-1} + 1 + e^{-2}$，**两项逐一严格相等**！

2. **H100 Roofline 拐点与 L2 Swizzling 协同机制推导**：
   - H100 `BF16` Roofline 拐点为：
     $$I_{\text{ridge}} = \frac{989\text{ TFLOPs/s}}{3.35\text{ TB/s}} \approx \mathbf{295.2\text{ FLOPs/Byte}}$$
   - 若完全没有 L2 Cache 帮忙、每个 SM 都各自直接穿透到 HBM 拉取数据，要使单块算术强度 $I_{\text{tiled}} \approx B / 2 \ge 295.2$，单块边长需高达 $B \ge \mathbf{591}$（例如 $512 \times 512$ 甚至 $1024 \times 1024$）！但单个 $512 \times 512$ 的 `FP32` 累加器就要占掉 $512^2 \times 4\text{ B} = \mathbf{1\text{ MB}}$，是单 SM 全部 `256 KB` 寄存器池的 **4 倍**，硬件根本放不下！
   - **破局真相**：这恰恰揭示了为什么 **L2 Cache Swizzling（以及 Hopper/Blackwell 的 Thread Block Cluster 多播）** 在现代高算力 GPU 上是不可或缺的救命稻草！当单块取 $B_M = 128, B_N = 256$ 时，单块对 L2 的算术强度为 $\frac{2}{2(1/128 + 1/256)} \approx 85.3\text{ FLOPs/Byte}$；再通过 `GROUP_SIZE_M = 8` 将并发 SM 聚集成 $8 \times 8$ 的超级组共享 L2 Cache 中的同一批 $A, B$ 条带，每块从 HBM 拉入 L2 的数据又被相邻 4～8 个 SM 重复消费，使得**针对最外层 HBM 的等效芯片级算术强度再放大 4～6 倍（冲上 $340\text{–}500\text{ FLOPs/Byte} > 295.2$）**，从而在不撑爆单 SM 寄存器的前提下喂饱 `989 TFLOPS` 的 Tensor Core！

### 本章小结

- **适用条件**：行级单块归约（如 `triton_softmax_kernel`）适用于归约维长度 $N$ 可舒适装入单 SM 片上存储（通常 $N \le 4096\sim 8192$）的场景；当归约维超长时，必须切换为“单 Block 内 `for` 循环滑窗遍历多个 Tile + 向量寄存器局部累加/在线重缩放”模式；对于矩阵乘法（及 FlashAttention 等广义张量缩并），二维分块 + `tl.dot` + Epilogue 片上激活融合 + L2 Grouped Swizzling 是榨取 Tensor Core 吞吐的标准范式。
- **失效与注意边界**：带掩码的归约与内积加载必须严查 `other` 填充值的代数单位元属性（`max/softmax` 填 `-inf`，`sum/matmul` 填 `0.0`）；此外，`tl.dot(a, b)` 要求分块维度 `BLOCK_M, BLOCK_N, BLOCK_K` 至少 $\ge 16$ 且满足 Tensor Core 对齐，累加器务必使用 `tl.float32` 以避免半精度大内积截断失真。

---

## 六、编译器自动化与跨硬件范式：`torch.compile`、JAX / XLA 与 Pallas

在第三章的 GELU 竞速实验中，我们目睹了一个令人印象深刻的事实：程序员连一行 CUDA 或 Triton 代码都没写，仅仅加了一句装饰器或函数包装 **`compiled_gelu = torch.compile(naive_gelu)`**，原本慢如蜗牛的 8 内核朴素 PyTorch 代码就在 B200 上从 `3.7583 ms` 骤降到了 **`0.9388 ms`**（在 A100 上更是从 `8.1 ms` 降到了 **`1.47 ms`**，甚至比我们手写的标量版 CUDA 内核 `1.81 ms` 还要快！），并且 Profiler 证实它在幕后自动生成了一个名为 `triton_poi_fused_add_mul_tanh_0` 的单一融合 Triton 内核。

这自然引出了两个极具现实意义的架构问题：**第一，`torch.compile` 内部究竟靠怎样的编译器管线把动态 Python 代码变成了融合 Triton 内核？它的能力边界在哪里？第二，当我们把大模型训练集群从 NVIDIA GPU 迁移到 Google TPU 时，对应的编译器栈（JAX / XLA）与自定义块级内核语言（Pallas）在底层哲学上又有何异同？** 本章作为课堂编译专题的系统深化（延伸解释），将打通这两套工业界主力编译生态。

### 6.1 途径四：`torch.compile` 三段式编译管线（TorchDynamo + AOTAutograd + TorchInductor）

在 PyTorch 1.x 时代，即时执行（Eager Mode）虽然带来了无与伦比的 Python 单步调试体验，却因为“走一步看一步”而丧失了跨算子全局计算图视野。PyTorch 2.0 推出的 **`torch.compile`** 在不牺牲动态 Python 灵活性的前提下，通过三大核心组件串联起了一条从字节码捕获到 Triton 代码生成的现代 JIT 编译流水线：

```mermaid
flowchart LR
    P["用户普通 PyTorch 代码<br/>(Python 函数 / nn.Module)"] --> D["1. TorchDynamo<br/>拦截 CPython 字节码帧<br/>提取无分支阻碍的 FX Graph"]
    D -- "遇到 .item() / 不支持 C 扩展<br/>触发 Graph Break 回退 Python" --> P
    D --> A["2. AOTAutograd<br/>预先追踪前向+反向联合图<br/>最小割规划保存激活与重计算"]
    A --> I["3. TorchInductor<br/>算子融合聚类 / 循环分块<br/>内存复用与代码生成后端"]
    I --> T["GPU 后端：自动生成<br/>@triton.jit 融合内核 +<br/>cuBLAS / CUTLASS 调优"]
    I --> C["CPU 后端：自动生成<br/>C++ / OpenMP SIMD 代码"]
```

让我们逐层拆解这三级引擎各自解决的硬骨头：

1. **前端图捕获——TorchDynamo（基于 Python 字节码与守卫 Guards）**：
   早期静态图框架（如 TorchScript）之所以频频失败，是因为试图把任意复杂的 Python 对象、字典与第三方库硬塞进静态编译器。TorchDynamo 换了一条极其务实的路线：直接利用 CPython 的帧求值钩子（PEP 523 Frame Evaluation API），在运行期动态分析 Python 字节码，把连续的 PyTorch 张量运算提取为纯粹的 **FX 计算图（FX Graph）**，同时为该图生成一组**前置守卫条件（Guards，例如“输入张量维度是 $16384 \times 16384$、步幅连续、数据类型为 `float32`”）**。
   - 后续迭代只要快速校验 Guards 全部命中，就直接跳过 Python 解释器飞速执行编译好的机器码；
   - **图断裂（Graph Break）机制**：如果在模型代码中间写了一句依赖张量运行时数值的 Python 分支（如 `if x.sum().item() > 0:` 或 `print(x)`），TorchDynamo 不会报错崩溃，而是在该处自动把一张大图切裂成“前半张编译子图 → 退回 Python 解释器执行 `.item()` 分支 → 后半张编译子图”。**工程警示**：频繁的 Graph Break 不仅会打断跨切口算子融合，还会强制插入 CPU–GPU 同步并阻塞 CUDA Graphs 录制；性能敏感模块应开启 `torch.compile(fn, fullgraph=True)` 在开发期强制揪出并消灭所有意外的图断裂！
2. **联合前反向图优化——AOTAutograd（Ahead-of-Time Autograd）**：
   在大模型训练中，光融合前向传播远远不够，反向传播的计算量是前向的 2 倍！AOTAutograd 在真正运行前就沿着前向 FX 图预先模拟推导出完整的**反向传播计算图**，得到一张统一的**前向 + 反向联合计算图（Joint Forward-Backward Graph）**。更绝的是，它会在联合图上运行**最大流最小割（Min-Cut Partitioning）**图论算法，自动权衡：对于像 `0.79788456 * (x + 0.044715 * x^3)` 这样极其廉价的逐元素中间结果，与其在 HBM 里存一大堆中间激活张量留给反向传播读，不如**前向只保留原始输入 `x`，把这些廉价乘法直接切分挪到反向融合内核里现场重算**！
3. **后端代码生成——TorchInductor（Python 编写的 Triton 代码生成器）**：
   拿到化简后的 ATen 核心算子图后，默认后端 **TorchInductor** 会自动把相邻的逐元素算子（Pointwise，如加减乘除、GELU、RoPE 旋转位置编码、类型转换）与归约算子（Reduction，如 Softmax、LayerNorm、RMSNorm）水平/垂直融合为单一循环体，**直接拼装生成标准的 `@triton.jit` Python 源码文件并交由 Triton 编译器落地为 PTX/SASS**！

如果你想亲眼看看 `torch.compile(naive_gelu)` 在幕后到底写出了怎样的 Triton 代码，只需在运行脚本前加上环境变量 `TORCH_LOGS="output_code"`，终端就会直接打印出 TorchInductor 生成的真实内核（结构化精简还原如下）：

```python
# 补充透视：设置环境变量 TORCH_LOGS="output_code" 后，TorchInductor 为 naive_gelu 自动生成的 Triton 内核
@triton.jit
def triton_poi_fused_add_mul_tanh_0(in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    # 1. 仅从 HBM 读取 1 次输入张量 x！
    x0 = tl.load(in_ptr0 + (xindex), xmask)
    # 2. 将 naive_gelu 中原本分散在 8 个内核里的全部逐元素算术一次性内联进片上寄存器！
    tmp1 = 0.5
    tmp2 = x0 * tmp1
    tmp3 = x0 * x0
    tmp4 = tmp3 * x0
    tmp5 = 0.044715
    tmp6 = tmp4 * tmp5
    tmp7 = x0 + tmp6
    tmp8 = 0.79788456
    tmp9 = tmp7 * tmp8
    tmp10 = tl.extra.cuda.libdevice.tanh(tmp9)  # 自动调用高精度 libdevice.tanh！
    tmp11 = 1.0
    tmp12 = tmp10 + tmp11
    tmp13 = tmp2 * tmp12
    # 3. 仅向 HBM 写出 1 次输出张量 y！
    tl.store(out_ptr0 + (xindex), tmp13, xmask)
```

看着上面这段编译器自动生成的 `triton_poi_fused_add_mul_tanh_0`，再回头对比我们在第四章亲手写的 `triton_gelu_kernel`——**除了变量名叫 `tmp1..tmp13`，两者的内存访问模式、指针偏移、掩码保护与寄存器融合逻辑简直一模一样，而且 Inductor 还自动替我们调了防上溢的 `libdevice.tanh`**！

> [!warning] `torch.compile` 的两项关键工程注意事项
> 1. **语义等价而非逐比特（Bit-wise）全等**：融合前后浮点数加乘结合顺序或底层近似数学指令（如 FMA 融合乘加）可能发生微调，因此校验编译正确性时应使用带合理容差的 `torch.allclose(y_eager, y_compiled, rtol=1e-3, atol=1e-4)`，切勿使用严苛的 `torch.equal` 要求逐 bit 一致。
> 2. **常用编译模式（`mode`）选型**：默认模式适合快速编译并融合所有逐元素/归约算子；`mode="reduce-overhead"` 会自动启用 **CUDA Graphs** 将整段子图的数百次内核发射打包录制为单次 GPU 图回放，专治小 Batch 推理的 CPU Launch Overhead；`mode="max-autotune"` 则会额外针对矩阵乘法搜索数十种 CUTLASS 与 Triton GEMM 分块模板（编译耗时数分钟，适合长周期大规模预训练与上线服务）。

### 6.2 途径五：TPU 上的 JAX / XLA 全图静态编译与 Pallas 内核编程范式对照

既然在 GPU 上有 `torch.compile` + Triton 这对黄金搭档，那么在 Google Gemini、Anthropic Claude 等大规模集群广泛采用的 **TPU（Tensor Processing Unit）** 生态中，对应的软件栈长什么样？（延伸解释，与上一讲第 5 讲的 TPU 硬件架构形成完整闭环）。

在 TPU（同样也支持 NVIDIA GPU）生态中，主流框架是 **JAX**，其底层核心编译器正是本讲标题中的 **XLA（Accelerated Linear Algebra）**，而对标 Triton 的块级自定义内核语言则是 **Pallas**。

#### 1. JAX + XLA：全图静态编译（Whole-program Static Compilation）

与 PyTorch“默认动态 Eager，按需局部 `torch.compile`”的历史演进相反，JAX 从诞生第一天起就是为 XLA 全图静态编译量身定做的：
- **纯函数与静态形状契约（Pure Functions & Static Shapes）**：被 `@jax.jit` 装饰的函数不允许包含读写外部全局状态的副作用，且所有输入输出张量的形状必须在编译期静态固定。JAX 通过一次抽象符号追踪（Tracing）将整个训练步（**前向传播 + `jax.grad` 反向求导 + 优化器状态更新 + 跨芯片集合通信 All-Reduce/All-Gather**）一网打尽，转化为统一的中间表示 **StableHLO / XLA HLO**。
- **XLA 编译器的全局内存与异步 DMA 编排**：回忆第 5 讲，TPU 的核心计算引擎是 $128 \times 128$（或 $256 \times 256$）的巨型脉动阵列 **MXU（Matrix Multiply Unit）** 与向量处理单元 **VPU**，**片上没有像 GPU L1/L2 那样由硬件自动嗅探替换的一致性数据缓存（Hardware Cache），只有一块大容量（数十 MB）由软件全权显式管理的片上向量内存 VMEM（Vector Memory）**。XLA 编译器站在整张训练步计算图的上帝视角，不仅能自动完成跨层逐元素与归约融合，还能精确规划每一块张量何时通过独立的异步 **DMA（Direct Memory Access）引擎**从片外 HBM 预取进片上 VMEM、在 VMEM 中驻留复用多久再写回 HBM，且整步训练作为单一编译产物下发 TPU 执行，**几乎彻底根除了单算子级的 CPU Launch Overhead**。
- **XLA 的软肋——动态形状重编译风暴（Recompilation Storm）**：由于 XLA 的内存排布与分块指令全部针对固定形状硬编码优化，如果推理或变长序列训练中每次传入的序列长度 $S$ 都不同（如 `317`, `529`, `1011`），每一次新形状都会触发长达数秒至数十秒的 XLA 重新编译！工程上的标准解法是**分桶补齐（Bucket Padding）**——只预编译有限几个固定序列长度桶（如 `512, 1024, 2048, 4096`），将动态输入 Pad 到最近的桶尺寸以复用编译缓存。

#### 2. Pallas vs OpenAI Triton：显式 DMA 流水线与隐式 SIMT 缓存的深刻对照

既然 XLA 已经如此强大，为什么 JAX 还要专门发明块级内核扩展 **Pallas**（`jax.experimental.pallas`，在 GPU 后端直接编译到 Triton，在 TPU 后端编译到基于 MLIR 的 **Mosaic** 编译器）？原因与我们在 GPU 上手写 Triton 完全一致：**通用图编译器（无论是 TorchInductor 还是 XLA）在面对需要跨重重循环耦合重构代数结构的高阶融合算子——最典型的如 FlashAttention / Splash Attention、Ring Attention 以及 MoE 稀疏专家动态长度矩阵乘（Megablocks Grouped GEMM）——时，无法仅靠通用启发式规则凭空发明出 Online Softmax 这类算法级分块融合**！

但因为 GPU 与 TPU 的底层微架构截然不同，用 **Pallas 写 TPU 内核**与用 **Triton 写 GPU 内核**在数据搬运心智模型上呈现出一组极其工整的对比：

| 对比维度 | GPU 上的 OpenAI Triton | TPU 上的 JAX Pallas（Mosaic 后端） |
| --- | --- | --- |
| **底层硬件执行体** | 百余个多核 **SM**（32 线程 SIMT Warp + 小型 Tensor Core） | 1～2 个巨型单核 **TensorCore**（$128 \times 128$ **MXU** 脉动阵列 + $8 \times 128$ **VPU** 向量单元） |
| **片上内存管理哲学** | 硬件 L1/L2 Cache + 编译器隐式管理 SRAM/寄存器；内核内随时计算指针调 `tl.load(ptr + offs, mask)` 拉取 HBM | **零硬件数据 Cache，全显式软件管理片上 VMEM**；普通 TPU Pallas 内核内部**不能随意对 HBM 发随机指针读取**，而是在外部用 **`BlockSpec` 声明分块映射，由异步 DMA 引擎双缓冲预取到 VMEM**！ |
| **如何隐藏 HBM 延迟** | 靠同一 SM 上并发驻留十几个 Warp **零开销上下文切换**（多线程并发掩盖延迟） | 靠单核极深的 **异步 DMA 双缓冲软件流水线（Double-buffered Pipelining）**：MXU 算第 $i$ 块的同时，DMA 后台并行搬入第 $i+1$ 块、写出第 $i-1$ 块！ |
| **物理对齐硬约束** | `BLOCK_SIZE` 取 $2^k$，连续地址对齐 16B（`v4.b32`）即可 | VMEM 切片最后两维通常必须对齐 TPU VPU 物理寄存器瓦片粒度 **`(8, 128)` 的整数倍**！ |

下面用一段真实的 **Pallas 分块融合 GELU 代码**（补充对比示例）直观展示 `grid` + `BlockSpec` 是如何把“DMA 搬运声明”与“片上 VMEM 计算内核”干净解耦的：

```python
# 补充跨硬件对照：JAX Pallas 实现二维分块融合 GELU (同时兼容 TPU Mosaic 与 GPU Triton 后端)
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

# 1. 片上内核函数：注意参数 x_ref, y_ref 已经是由 DMA 自动搬进片上 VMEM (或 SRAM) 的局部缓冲区引用！
def pallas_gelu_kernel(x_ref, y_ref):
    # 从片上 VMEM 引用读取当前 Tile 到向量寄存器 (VREG)
    x = x_ref[:, :]
    inner = 0.79788456 * (x + 0.044715 * x * x * x)
    # 在 VPU 向量单元内完成融合计算并写回片上输出 VMEM 引用；DMA 随后自动在后台排空回 HBM！
    y_ref[:, :] = 0.5 * x * (1.0 + jnp.tanh(inner))

def pallas_gelu(x: jax.Array, block_shape: tuple[int, int] = (128, 128)) -> jax.Array:
    M, N = x.shape
    bm, bn = block_shape  # 注意 (128, 128) 天然满足 TPU (8, 128) 物理瓦片整数倍对齐！
    grid = (M // bm, N // bn)

    return pl.pallas_call(
        pallas_gelu_kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=grid,
        # BlockSpec 告诉编译器 DMA 流水线：网格第 (i, j) 步需要预取哪一块形状为 (bm, bn) 的瓦片
        in_specs=[pl.BlockSpec(block_shape=(bm, bn), index_map=lambda i, j: (i, j))],
        out_specs=pl.BlockSpec(block_shape=(bm, bn), index_map=lambda i, j: (i, j)),
    )(x)
```

看清这层差异后，你就能瞬间理解为什么 GPU 和 TPU 的顶级内核调优重点不同：**在 GPU（Triton/CUDA）上，我们在跟 Warp 占用率、寄存器溢出、32-Bank 冲突与 L2 跨 SM 命中率搏斗；而在 TPU（XLA/Pallas）上，没有 Warp 分支发散和 Bank 冲突的烦恼，我们在跟静态形状分桶、`(8, 128)` 瓦片对齐以及把单核异步 DMA 双缓冲流水线彻底喂满以防 MXU 断粮搏斗**！

### 6.3 自定义算子的五种编写途径全景工程选型矩阵

至此，我们已经完整走完了自定义 GPU/TPU 算子的全部五种技术途径。在真实的工业界大模型研发团队（如 DeepSeek、Qwen、Llama 或斯坦福 Marin 团队）中，绝不会盲目用最底层的语言重写一切。我们将这五种途径浓缩为一张全景工程决策矩阵：

| 编写途径 | 编程抽象层级 | 开发与维护成本 | 算子融合与性能上限 | 工业界标准适用场景与选型准则 |
| --- | --- | --- | --- | --- |
| **① 纯 PyTorch Eager 组合** | 全张量级（逐算子立即发射） | 极低（分钟级原型验证） | **最低**（多次内核发射 + 反复读写 HBM + 存海量中间激活） | 算法原型探索、单步数值对照基准（Reference Implementation）、非热点胶水逻辑 |
| **② `torch.compile`（TorchInductor）** | 全张量级计算图自动编译 | **极低**（加一行装饰器，消除 Graph Break 即可） | **高**（对逐元素 + 简单归约算子常可达手写内核 $85\%\sim 100\%$ 性能） | **一切性能优化的第一起手式**！所有常规激活（GELU/SwiGLU）、RoPE、LayerNorm/RMSNorm 优先直接交给 `torch.compile` |
| **③ OpenAI Triton（`@triton.jit`）** | **线程块级（Block-level / Tile-level）** | **中等**（纯 Python 语法，免管线程同步与 Bank Conflict） | **极高**（可达专家 CUDA $90\%\sim 100\%$ 吞吐） | **编译器搞不定的算法级跨循环结构化融合首选**：如 FlashAttention 变体、Fused Linear Cross-Entropy、MoE Grouped GEMM、FP8/INT4 在线反量化 GEMM |
| **④ CUDA C++ / CUTLASS / ThunderKittens / PTX** | 线程级 / Warp 瓦片级 / 汇编指令级 | **极高**（需精通 C++ 模板、异步屏障、TMA/WGMMA/TMEM 硬件指令） | **物理天花板（100%）** | 榨干最新架构（Hopper `sm90a` / Blackwell `sm100`）尚未被 Triton 完整封装的极限硬件特性（如 FlashAttention-3 的异步 Warp 特化流水线、DeepGEMM FP8 细粒度缩放内核） |
| **⑤ JAX / XLA + Pallas** | 全图静态 HLO 编译 + 显式 DMA 块级流水线 | 中等偏高（需严守纯函数、静态形状与 VMEM 对齐） | **TPU 物理天花板**（兼顾 GPU Triton 后端） | Google TPU 集群全图静态训练，以及用 Pallas 编写 TPU 端 Splash Attention、Ring Attention 与 Megablocks MoE 内核 |

### 自测

判断下列三个真实大模型研发场景中，分别应当首选哪一种途径，并说明底层技术依据：
1. **场景 A**：你在模型每层 Attention 之前新设计了一种逐元素动态门控缩放公式 `y = x * torch.sigmoid(alpha * x + beta) + gamma`，其中 `alpha, beta, gamma` 均为可学习向量，且张量形状在训练期间完全固定。你应该直接花两天手写 CUDA C++ 内核吗？如果给这段函数加上 `if x.max().item() > 100: x = x.clamp(-100, 100)` 再套 `torch.compile`，会发生什么问题？该如何修复？
2. **场景 B**：你将一套 PyTorch 动态序列长度推理服务迁移到了 **Google TPU v5p + JAX/XLA** 上，直接对原始变长 Token 序列（长度从 `17` 到 `4096` 随机变化，未做任何分桶 Padding）调用 `@jax.jit` 编译后的前向函数，上线后发现前 15 分钟 P99 延迟高达数秒甚至服务假死。背后的编译层原因是什么？
3. **场景 C**：对比 GPU 上的 Triton 内核与 TPU 上的 Pallas 内核，为什么在 Triton 内核函数体内部必需靠 `offsets = start + tl.arange(...)` 和 `mask = offsets < N` 直接对 HBM 指针调用 `tl.load`，而在常规 TPU Pallas 内核中却是在 `pallas_call` 外部用 `BlockSpec` 定义 `index_map`？

### 参考解答

1. **场景 A 选型与 Graph Break 修复**：
   - **选型**：**绝不应该一上来就手写 CUDA C++**！这是一个标准的纯逐元素（Pointwise）+ 广播算术链且形状固定，直接交给 **`torch.compile`（途径 ②）**，TorchDynamo + AOTAutograd + TorchInductor 会在几秒内自动将其前向与反向传播融合为单一的 `@triton.jit` 内核，达到与手写内核几乎无异的 HBM 1 读 1 写带宽极限。
   - **问题诊断**：加入 `if x.max().item() > 100:` 后，`.item()` 会强制把 GPU 标量同步拷回 CPU 做 Python 布尔判断，直接导致 TorchDynamo 发生 **Graph Break（图断裂）**，不仅打断了前后算子融合，还在每一步插入了一次致命的 CPU–GPU 全局同步停顿！
   - **无断裂修复**：将 Python 控制流改写为纯张量数据流操作 `x = torch.clamp(x, min=-100.0, max=100.0)`（或用 `torch.where`），即可保持 `fullgraph=True` 一图到底并全部融合进同一个 Triton 内核。

2. **场景 B XLA 动态形状重编译风暴诊断**：
   - `@jax.jit`（XLA）基于输入张量的**精确静态形状（Static Shape）**做全图内存规划与 VMEM/MXU 指令硬化编译，并以输入 `(shape, dtype)` 作为编译缓存键（Cache Key）。
   - 当未分桶的请求序列长度在 `[17, 4096]` 之间随机散落时，几乎每一条新请求都会因为形状从未见过而触发缓存未命中（Cache Miss），迫使主机 CPU 当场重新运行耗时长达数秒的 XLA HLO 全图优化编译！修复方法是预设有限个幂次或等距长度桶（如 `[128, 256, 512, 1024, 2048, 4096]`），将输入补齐到最近的桶长度并利用注意力掩码屏蔽 Padding Token，使全生命周期最多只编译 6 次。

3. **场景 C GPU Triton vs TPU Pallas 内存搬运机制根源**：
   - GPU 拥有 32 线程 SIMT 寻址单元与硬件自动管理的 L1/L2 Cache，允许每个线程在内核运行中途随时根据动态算出的 64 位字节地址向 HBM 发起带谓词掩码的合并加载指令（`ld.global`），并靠单 SM 上并发驻留的数十个其他 Warp 零开销切换来掩盖等待 HBM 的数百个周期。
   - TPU 没有硬件一致性数据 Cache，也没有几十个并发切换的 Warp，单核依赖大容量片上 **VMEM** 与独立的硬件 **异步 DMA 引擎**。Pallas 通过外部声明式的 `BlockSpec(block_shape, index_map)` 让 Mosaic 编译器在进入内核前就能静态预知第 `(i, j)` 步迭代需要哪块数据，从而自动编排**双缓冲 DMA 流水线**（提前在后台把下一块数据从 HBM 搬进 VMEM），让内核函数专注于驱动 MXU/VPU 对已在 VMEM 就绪的 `Ref` 高速运算，确保巨型脉动阵列永不停顿。

### 本章小结

- **适用条件**：性能优化应严格遵循“收益 / 工程复杂度”递增阶梯——先用 `torch.compile`（或 TPU 上的 `@jax.jit`）收割全模型逐元素与常规归约融合红利；再用 Profiler 锁定编译器未能融合或显存峰值失控的核心结构化瓶颈，针对性地动用 **Triton**（或 TPU **Pallas**）做块级融合；仅在冲击新一代硬件极致异步指令上限时才下沉至 CUTLASS / CuTe / ThunderKittens / PTX。
- **失效与注意边界**：任何自定义 Triton、CUDA 或 Pallas 内核一旦脱离纯推理场景、进入**大模型反向传播训练闭环**，默认都是**不可求导的黑盒**！如何打通自定义内核的前反向传播，并利用手写反向算子实现惊人的显存压缩，正是我们第七章要攻克的最后一座堡垒。

---

## 七、训练态算子工程：`torch.autograd.Function`、最小激活保存与重计算权衡

如果在前五章写完 `triton_gelu` 或 `triton_softmax` 后，你兴冲冲地把它塞进一个正在训练的 Transformer 模型里并调用 `loss.backward()`，程序会立刻抛出异常或悄无声息地断掉梯度链！原因很简单：**PyTorch 的自动求导引擎（Autograd）只能追踪由原生 `aten::` 算子拼成的动态计算图；一旦数据流进你用 `@triton.jit` 写的裸指针内存搬运函数 `tl.load / tl.store`，Autograd 完全不知道你在指针背后做了什么数学变换**。

为了将自定义高性能内核无缝接入训练循环，本讲专题的最后一块关键工程拼图（补充工程实践深化）就是继承 **`torch.autograd.Function`**，亲手编写配对的 `forward(ctx, ...)` 与 `backward(ctx, grad_output)` 静态方法。更令人振奋的是：**手写反向传播绝非被迫补票的苦差事——在大模型训练中，精细控制 `ctx.save_for_backward(...)` 保存“最小必要激活状态”并配合片上寄存器重计算（Recomputation），往往能一次性砍掉数十 GB 的激活显存峰值，甚至让反向传播跑得比前向还要快**！

### 7.1 为什么朴素 Autograd 会引爆训练显存？——中间激活滞留账本

回忆第三章的朴素 GELU 表达式：`y = 0.5 * x * (1 + torch.tanh(0.79788456 * (x + 0.044715 * x * x * x)))`。
- 在**纯推理模式**（`with torch.no_grad():`）下，虽然它拆成了 8 个小内核、反复读写了 20 多 GB 的 HBM 流量，但上一小步用完的临时张量 $t_1, t_2, \dots$ 会立刻被显存分配器回收复用，**峰值显存并不会暴涨**；
- 一旦进入**训练模式**（`x.requires_grad = True`），灾难降临了！在整个前向传播从第 1 层一路算到第 32 层损失函数、直到反向传播回退到当前层之前的漫长生命周期里，PyTorch Eager Autograd 为了给每一步基础乘法和 $\tanh$ 套用链式求导法则（例如对 $a \times b$ 求导必须留着 $a$ 和 $b$，对 $\tanh(u)$ 求导必须留着输出 $t = \tanh(u)$），**被迫把 $x$、$x^2$、$x^3$、线性组合 $u$、$\tanh(u)$ 等多达 5 份与输入同尺寸的巨型中间激活张量全部死死钉在 HBM 显存里不能释放**！

现在让我们从微积分出发审视：**要计算 $\mathcal{L}$ 对输入 $x$ 的梯度 $\frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial y} \cdot \text{GELU}'(x)$，在数学上到底需要保存多少信息？**

令缩写常数 $k = \sqrt{2/\pi} \approx 0.79788456$，$c = 0.044715$，内部多项式 $u(x) = k(x + c x^3)$，$t(x) = \tanh(u(x))$。对前向公式 $y = \frac{1}{2} x (1 + t(x))$ 关于标量 $x$ 求一阶导数（利用乘法法则以及双曲正切导数 $\frac{\mathrm{d}\tanh u}{\mathrm{d}u} = 1 - \tanh^2 u = \text{sech}^2 u$）：

$$
\text{GELU}'(x) = \frac{\mathrm{d}y}{\mathrm{d}x} = \frac{1}{2}\big(1 + t(x)\big) + \frac{1}{2} x \big(1 - t(x)^2\big) \cdot k\big(1 + 3 c x^2\big), \qquad \frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial y} \odot \text{GELU}'(x)
$$

- $x$：前向传播输入张量元素（**唯一需要跨前反向边界保存的张量**！）。
- $u(x) = k(x + c x^3)$ 与 $t(x) = \tanh(u(x))$：完全由 $x$ 唯一决定的逐元素代数表达式，可在反向内核从 HBM 读入 $x$ 后在**片上寄存器内耗费寥寥十几拍时钟现场重算出来**！
- $\frac{\partial \mathcal{L}}{\partial y}$：反向传播由下游算子传回的上游梯度张量 `grad_output`（形状与 $x$ 相同）。
- $\odot$：逐元素哈达玛积（Hadamard Product）。

看清楚这笔账了吗？**原本在 HBM 中死占着 5 份空间的中间激活张量，瞬间压缩到了唯一最小信息集——仅仅 1 份输入张量 $x$（显存直接立省 $80\%$）！**

### 7.2 实战一：基于 `torch.autograd.Function` 的前反向全融合 GELU（最小保存 + 寄存器重计算）

下面给出可以直接投入大模型训练脚本使用的完整 **Triton 前向 + 反向融合 GELU** 与 `torch.autograd.Function` 封装代码。阅读时请重点观察 `ctx.save_for_backward(x)` 与反向内核 `triton_gelu_bwd_kernel` 的片上重计算过程：

```python
import torch
import triton
import triton.language as tl

@triton.jit
def triton_gelu_bwd_kernel(
    x_ptr, dy_ptr, dx_ptr,
    num_elements: int,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements

    # 1. 从 HBM 仅读取保存的唯一输入 x 与上游梯度 dy (共 2 次读取，全部转为 FP32 保证梯度精度)
    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    dy = tl.load(dy_ptr + offsets, mask=mask).to(tl.float32)

    # 2. 片上寄存器内现场重计算 (On-chip Recomputation)：零额外 HBM 带宽开销！
    x_sq = x * x
    u = 0.79788456 * (x + 0.044715 * x_sq * x)
    # 调用 CUDA libdevice.tanh 确保全实数域无上溢 NaN
    t = tl.extra.cuda.libdevice.tanh(u)
    du_dx = 0.79788456 * (1.0 + 3.0 * 0.044715 * x_sq)
    gelu_grad = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du_dx

    # 3. 链式法则乘以上游梯度并仅向 HBM 写回 1 次 dx！
    dx = dy * gelu_grad
    tl.store(dx_ptr + offsets, dx.to(x_ptr.dtype.element_ty), mask=mask)


class FusedGELUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        x_contig = x.contiguous()
        y = torch.empty_like(x_contig)
        n = x_contig.numel()
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
        # 调用第四章编写的前向融合内核
        triton_gelu_kernel[grid](x_contig, y, n, BLOCK_SIZE=1024)
        # 核心操作：仅向 Autograd 上下文保存 1 份最小必要输入张量 x_contig！
        ctx.save_for_backward(x_contig)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor) -> torch.Tensor:
        # 取出前向保存的唯一张量 x
        (x,) = ctx.saved_tensors
        dy_contig = dy.contiguous()
        dx = torch.empty_like(x)
        n = x.numel()
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
        triton_gelu_bwd_kernel[grid](x, dy_contig, dx, n, BLOCK_SIZE=1024)
        # 返回值个数必须与 forward 的输入参数个数严格一一对应！
        return dx

# 暴露给 nn.Module 调用的标准函数接口
fused_gelu = FusedGELUFunction.apply
```

> [!important] 为什么“在反向内核里重算 $\tanh(u)$”不仅省了显存，反而比“前向存好 $\tanh(u)$ 给反向读”跑得更快？
> 初学者常常以为“重计算（Recomputation）就是拿时间换空间（会变慢）”。这个刻板印象只在重算**矩阵乘法（Compute-bound）**时成立！对于 GELU、SwiGLU、RoPE 这类彻头彻尾的**访存受限（Memory-bound）**算子：
> - 如果前向把中间态 $t = \tanh(u)$ 和 $x^2$ 也写回 HBM 保存起来，前向要**多写 2 次 HBM**，反向又要**多从 HBM 读 2 次**！
> - 而在 `triton_gelu_bwd_kernel` 中，趁着 $x$ 已经被读进了带宽高达 `447 TB/s` 的寄存器，多做几次寄存器乘法和一次 `tanh` 只需要十几个时钟周期，完全被等待下一批 `x, dy` 的数百周期 HBM 访存延迟免费隐藏了！
> **结论**：在一个 32 层、微批次 $B=4$、序列长度 $S=4096$、FFN 中间维度 $d_{\text{ff}}=16384$ 的 `BF16` 大模型中，单层单份 FFN 激活张量重达 $4 \times 4096 \times 16384 \times 2\text{ B} = \mathbf{536.87\text{ MB}}$（32 层即 **$17.18\text{ GB}$**）。未融合保存 5 份中间张量仅此一项就会吃掉 **$85.9\text{ GB}$** 显存直接将单张 80GB H100 撑爆 OOM；而改用上述 `FusedGELUFunction` 仅存 1 份 $x$，**立省 $68.7\text{ GB}$ 显存，同时前反向总耗时还缩短了 3～4 倍——实现了“既省空间又省时间”的双赢**！

### 7.3 实战二：Fused Softmax 反向传播——为什么保存输出 $Y$ 比保存输入 $X$ 更聪明？

是不是所有自定义算子的 `save_for_backward` 都应该无脑保存输入 $X$ 呢？**绝非如此！Fused Softmax 就是一个“保存前向输出 $Y$ 严格优于保存输入 $X$”的教科书级反例**！

让我们严谨推导单行 Softmax $y_j = \frac{e^{x_j}}{\sum_k e^{x_k}}$（$j \in \{0, \dots, N-1\}$）在收到上游梯度向量 $g_j = \frac{\partial \mathcal{L}}{\partial y_j}$ 时，关于输入 $x_i$ 的偏导数 $\frac{\partial \mathcal{L}}{\partial x_i}$：
- 首先求雅可比矩阵元素 $\frac{\partial y_j}{\partial x_i}$：
  - 当 $j = i$ 时：$\frac{\partial y_i}{\partial x_i} = \frac{e^{x_i} \sum_k e^{x_k} - e^{x_i} \cdot e^{x_i}}{(\sum_k e^{x_k})^2} = y_i - y_i^2 = y_i(1 - y_i)$；
  - 当 $j \ne i$ 时：$\frac{\partial y_j}{\partial x_i} = \frac{0 - e^{x_j} \cdot e^{x_i}}{(\sum_k e^{x_k})^2} = -y_j y_i$。
  用克罗内克函数 $\delta_{ij}$（当 $i=j$ 时为 $1$，当 $i \ne j$ 时为 $0$）统一合并为 $\frac{\partial y_j}{\partial x_i} = y_j (\delta_{ij} - y_i)$。
- 代入多元链式法则将整行所有 $j$ 的梯度贡献加总，提取公因式 $y_i$：

$$
\frac{\partial \mathcal{L}}{\partial x_i} = \sum_{j=0}^{N-1} g_j \frac{\partial y_j}{\partial x_i} = \sum_{j=0}^{N-1} g_j y_j (\delta_{ij} - y_i) = g_i y_i - y_i \sum_{j=0}^{N-1} g_j y_j = y_i \left( g_i - \sum_{j=0}^{N-1} g_j y_j \right)
$$

- $y_i$：前向传播已经算出的第 $i$ 列 Softmax 归一化概率值。
- $g_i$：上游传回的第 $i$ 列梯度 $\frac{\partial \mathcal{L}}{\partial y_i}$。
- $\sum_{j=0}^{N-1} g_j y_j$：当前行内上游梯度向量 $g$ 与概率向量 $y$ 的标量点积（Row-wise Dot Product）。

**重磅工程洞察**：仔细观察上面的最简梯度公式——**整条公式里压根没有出现原始输入 $x_i$，只出现了前向已经算完的输出概率 $y_i$**！
- 如果你在 `forward` 里笨拙地写了 `ctx.save_for_backward(x)`，反向内核就不得不先花一次归约求 $\max(x)$、再对全行求昂贵的超越函数 $\exp(x - m)$、再做一次归约求和与除法把 $y$ 重新算一遍，然后才能算上面的点积！
- 反之，只需在 `forward` 里写 **`ctx.save_for_backward(y)`**（同样只占 **1 份** $M \times N$ 张量的显存！），反向 Triton 内核连一次 `exp` 和 `max` 都不用算，读入 `y` 和 `dy` 后只做一次片上行点积归约 `dot = tl.sum(dy * y, axis=0)`，一行 `dx = y * (dy - dot)` 瞬间收工！

```python
@triton.jit
def triton_softmax_bwd_kernel(
    y_ptr, dy_ptr, dx_ptr,
    stride_y: int, stride_dy: int, stride_dx: int,
    num_cols: int,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < num_cols

    # 注意此处求点积求和，越界掩码槽位的单位元必须填 other=0.0！
    y_row = tl.load(y_ptr + row_idx * stride_y + cols, mask=mask, other=0.0).to(tl.float32)
    dy_row = tl.load(dy_ptr + row_idx * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)

    # 片上一次内积归约求出标量 s = ∑_j (dy_j * y_j)
    dot_sum = tl.sum(dy_row * y_row, axis=0)
    # 逐元素广播减法并乘以 y_row
    dx_row = y_row * (dy_row - dot_sum)

    tl.store(dx_ptr + row_idx * stride_dx + cols, dx_row.to(dx_ptr.dtype.element_ty), mask=mask)
```

**微型数值手算验算与梯度零和守恒律**：
设某行 Softmax 前向概率输出为 $y = [0.2,\; 0.3,\; 0.5]$（满足和为 $1.0$），上游传回梯度为 $g = [1.0,\; -2.0,\; 0.4]$：
1. 计算行内点积：$s = \sum_j g_j y_j = (1.0)(0.2) + (-2.0)(0.3) + (0.4)(0.5) = 0.2 - 0.6 + 0.2 = \mathbf{-0.2}$；
2. 逐项计算 $g_i - s$：$[1.0 - (-0.2),\; -2.0 - (-0.2),\; 0.4 - (-0.2)] = [1.2,\; -1.8,\; 0.6]$；
3. 逐项乘以 $y_i$ 得最终输入梯度：$\nabla_x \mathcal{L} = [0.2 \times 1.2,\; 0.3 \times (-1.8),\; 0.5 \times 0.6] = \mathbf{[+0.24,\; -0.54,\; +0.30]}$。
4. **物理守恒自检**：把三项输入梯度加起来：$+0.24 - 0.54 + 0.30 = \mathbf{0.00}$！因为 Softmax 满足整体平移不变性 $\text{Softmax}(x + c\mathbf{1}) \equiv \text{Softmax}(x)$，损失函数沿全 1 方向 $\mathbf{1}$ 的方向导数 $\sum_i \frac{\partial \mathcal{L}}{\partial x_i}$ 在数学上**恒等于 0**！平时写完 Softmax 反向内核用随机输入测一下行和是否为 0（外加 `torch.autograd.gradcheck` 双精度有限差分校验），立刻就能排查出掩码或归约 Bug。

### 7.4 前沿与国产大模型算子工程实践（DeepSeek-V3、Qwen2.5 与 Liger-Kernel）

将本章这套“Triton 块级融合 + `autograd.Function` 最小激活保存/原地重计算”组合拳推向极致，正是近年来 **DeepSeek-V3、Qwen2.5** 等国产顶尖大模型以及开源训练加速库（如 LinkedIn **Liger-Kernel**、**Unsloth**）在有限算力预算下训出世界级模型的底层工程秘籍（延伸解释）：

1. **Fused RMSNorm（最小标量状态保存）**：
   在大模型每层出现两次的 $\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum x_j^2 + \epsilon}} \odot w$ 中，如果用朴素 PyTorch 实现，不仅前向要扫多遍 HBM，还会把归一化后的中间同尺寸张量 $\hat{x}$ 存进显存。工业级 Triton `FusedRMSNormFunction` 在前向单行块归约时，只保存原始输入 $x$ 以及**每一行仅仅 1 个 `float32` 标量的倒数均方根 `rstd`（体积仅为 $x$ 的 $1 / d_{\text{model}}$，例如 $d_{\text{model}} = 4096$ 时几乎为零开销！）**，反向直接用 `x * rstd` 零成本还原 $\hat{x}$，比原生实现提速 3 倍、省去整份归一化激活显存。
2. **DeepSeek-V3 的 FP8 细粒度分块量化内核与融合 SwiGLU**：
   在 DeepSeek-V3（671B 总参数 MoE）的预训练系统中，研发团队不仅用自定义 Triton / CUTLASS（后开源为 **DeepGEMM**）编写了支持 $1 \times 128$ 激活块与 $128 \times 128$ 权重块在线细粒度缩放的 FP8 Tensor Core 矩阵乘，还将 MoE 专家网络内部的 **SwiGLU 激活重计算** 与通信解包算子深度融合，大幅削减了单步训练在百余个路由专家上的激活显存驻留。
3. **大词表输出层的终极显存杀手——Fused Linear Cross-Entropy（适配 Qwen2.5 与 DeepSeek-V3 超大词表）**：
   多语言与代码能力强劲的国产模型普遍采用**超大词表**——例如 **Qwen2.5 词表大小高达 $V = 151,936$**，**DeepSeek-V3 词表大小达 $V = 129,280$**！在语言模型最后一层 `LM Head + CrossEntropyLoss` 中，若微批次总 Token 数 $B \times S = 32768$（如 `batch=4, seq_len=8192`）：
   - **朴素写法的显存灾难**：先算 `logits = hidden @ lm_head.T`，光是这**一个**为了数值稳定转成 `float32` 的 `logits` 张量，体积就高达：
     $$32768 \times 151936 \times 4\text{ Bytes} \approx \mathbf{19.91\text{ GB}}$$
     紧接着算 Cross-Entropy 反向梯度又要分配一份同尺寸的 `d_logits` 张量，瞬间吃掉 **近 $40\text{ GB}$ 峰值显存**——甚至比整个 7B 模型的权重加梯度还要大好几倍！
   - **`autograd.Function` + Triton 分块不物化融合解法（Liger-Kernel 核心算子）**：由于交叉熵损失对第 $t$ 个 Token 的 Logits 梯度有极简闭式解 $\nabla_{\text{logits}_t} \mathcal{L} = \text{Softmax}(\text{logits}_t) - \mathbf{e}_{y_t}$，自定义 `FusedLinearCrossEntropyFunction` 在 **`forward` 内部直接将 $32768$ 个 Token 切成每次 $1024$ 个 Token 的小分块（Chunk）**：对每一小块算出一小片临时 `chunk_logits`（仅占 $0.6\text{ GB}$！），立即调用 Triton 在线融合交叉熵内核算出该块 Loss **并当场覆写算出 `d_chunk_logits`**，紧接着累加进权重梯度 `dW += d_chunk_logits.T @ chunk_hidden` 与输入梯度 `d_hidden[chunk] = d_chunk_logits @ W`，然后**立刻丢弃释放这 $0.6\text{ GB}$ 的临时 Logits**！等到 `backward` 被调用时，只需把 `forward` 里已经顺手算好的紧凑 `d_hidden` 和 `dW` 乘以上游标量缩放系数直接返回即可——**全程永不物化那张 $19.91\text{ GB}$ 的完整 Logits 巨兽，单这一个自定义算子就能为长文本微调立省 $20\sim 35\text{ GB}$ 峰值显存**！

### 自测

考虑大语言模型（如 LLaMA-3 / Qwen2.5 / DeepSeek-V3）FFN 层中的核心门控逐元素算子 **SwiGLU**：给定输入张量 $U, V \in \mathbb{R}^{N}$（分别来自 Gate 投影与 Up 投影），前向定义为：

$$
Y = \text{SwiGLU}(U, V) = \text{SiLU}(U) \odot V = \big( U \odot \sigma(U) \big) \odot V, \qquad \text{其中 } \sigma(u) = \frac{1}{1 + e^{-u}}
$$

现在你要编写一个继承自 `torch.autograd.Function` 的 `FusedSwiGLUFunction` 用于 70B 模型长上下文训练：
1. **梯度公式推导**：已知上游传回梯度 $G = \frac{\partial \mathcal{L}}{\partial Y}$（标量分量为 $g_i$），请利用 $\sigma'(u) = \sigma(u)\big(1 - \sigma(u)\big)$ 推导出反向传播内核需要计算的两个输入梯度 $\frac{\partial \mathcal{L}}{\partial u_i}$ 与 $\frac{\partial \mathcal{L}}{\partial v_i}$ 的精确闭式表达式。
2. **`save_for_backward` 显存与带宽权衡分析**：
   - 方案甲：在 `forward` 中只保存输入 `ctx.save_for_backward(u, v)`（共 **2 份**同尺寸张量），在 `backward` 的 Triton 内核中现场重算 $\sigma(u)$；
   - 方案乙：有人提议“为了省去反向算指数 $e^{-u}$，把前向算好的中间结果 $s = \sigma(u)$ 和 $\text{silu} = u \cdot s$ 也一起存下来：`ctx.save_for_backward(u, v, s, silu)`（共 **4 份**同尺寸张量）”。
   请从**激活显存占用**与**前反向总 HBM 读写张量份数**两个维度严格对比方案甲与方案乙，说明为什么工业界无一例外全部采用方案甲！

### 参考解答

1. **SwiGLU 双输入偏导数闭式推导**：
   对第 $i$ 个独立标量位置 $y_i = u_i \sigma(u_i) v_i$：
   - 对 $v_i$ 求偏导（$u_i \sigma(u_i)$ 关于 $v_i$ 为常数）：
     $$\frac{\partial \mathcal{L}}{\partial v_i} = g_i \cdot \frac{\partial y_i}{\partial v_i} = g_i \cdot u_i \sigma(u_i)$$
   - 对 $u_i$ 求偏导（先算 $\frac{\mathrm{d}}{\mathrm{d}u}[u\sigma(u)] = \sigma(u) + u\sigma(u)(1 - \sigma(u)) = \sigma(u)\big[1 + u(1 - \sigma(u))\big]$）：
     $$\frac{\partial \mathcal{L}}{\partial u_i} = g_i \cdot \frac{\partial y_i}{\partial u_i} = g_i \cdot v_i \cdot \sigma(u_i)\Big(1 + u_i\big(1 - \sigma(u_i)\big)\Big)$$

2. **方案甲 vs 方案乙的显存与 HBM 带宽全面对比**：
   - **激活显存占用**：方案甲仅保存 $(U, V)$ **2 份**张量；方案乙保存 $(U, V, S, \text{SiLU})$ **4 份**张量，激活显存开销直接**翻倍（恶化 $100\%$）**！
   - **前反向总 HBM 读写流量账本**：
     - **方案甲（重计算 $\sigma(u)$）**：
       - 前向内核：读 $U, V$（2 读），写 $Y$（1 写） $\implies$ **3 份流量**；
       - 反向内核：读 $U, V, G$（3 读），在寄存器内用 1 条快速指数指令算出 $\sigma(u)$ 并同时算出两个导数，写回 $\nabla_U \mathcal{L}, \nabla_V \mathcal{L}$（2 写） $\implies$ **5 份流量**；
       - 前反向合计：**仅 $3 + 5 = \mathbf{8}$ 份张量 HBM 流量**！
     - **方案乙（物化保存 $S$ 和 $\text{SiLU}$）**：
       - 前向内核：读 $U, V$（2 读），除了写 $Y$ 还要额外向 HBM 写出 $S$ 和 $\text{SiLU}$（3 写） $\implies$ **5 份流量**；
       - 反向内核：至少需从 HBM 读入 $U, V, S, \text{SiLU}, G$ 中的 4～5 份张量（4～5 读），写回 $\nabla_U \mathcal{L}, \nabla_V \mathcal{L}$（2 写） $\implies$ **6～7 份流量**；
       - 前反向合计：**高达 $11\sim 12$ 份张量 HBM 流量**！
   - **裁决结论**：因为逐元素反向传播严重受限于 **HBM 带宽（Memory-bound）**，方案乙为了省掉寄存器里近乎免费的 1 条 `tl.exp(-u)` 指令，居然多搬运了 $4$ 份巨型 HBM 张量（多出 $50\%$ 的显存总线流量）还让驻留显存翻了一倍，可谓“捡了芝麻丢了西瓜”——方案甲在空间与时间两个维度上对方案乙形成绝对碾压！

### 本章小结

- **适用条件**：一切需要参与梯度回传的自定义 Triton / CUDA 算子都必须通过 `torch.autograd.Function` 显式桥接 `forward` 与 `backward`；设计 `ctx.save_for_backward` 时的核心铁律是**保存“能够以低算术代价重构梯度的最小信息熵状态”**（如 GELU/SwiGLU 仅存输入、Softmax 仅存概率输出 $Y$、RMSNorm 存输入加行标量 `rstd`、大词表交叉熵在 `forward` 分块原地算完梯度避免物化巨型 Logits）。
- **失效与注意边界**：若重计算的对象不再是廉价的逐元素/归约函数，而是极其昂贵的**稠密大矩阵乘法（Compute-bound）**（如整层 Attention 投影或 MLP 线性层重计算，即常规梯度检查点 Activation Checkpointing），重计算就会实打实地额外增加约 $33\%$ 的计算耗时，此时属于真正的“拿计算时间换显存空间”，需根据显存余量按层有选择地开启（Selective Checkpointing）。

---

## 总结与延伸

### 1. 讲者收尾核心观点与前沿内核开发生态问答（`01:22:12–01:26:40`）

在课程最后的收尾总结与课堂讨论环节，Percy Liang 将画面切回可执行讲义 `lecture_06.py` 顶层 `main()` 函数的全景纲要页，对整场单卡 GPU 高性能编程之旅做了高度凝练的收束：

![CS336第六讲可执行讲义顶层函数脉络与Summary收尾总结页](assets/Lec06-GPU高性能编程与Triton/lecture06_closing_summary_outline.png)

来源时间：[01:22:12–01:24:15](https://www.bilibili.com/video/BV1msTD6CE6j?p=6&t=4932) — 读图要点：上方展示了本讲逐级递进的四大 Triton 实战阶梯——`triton_gelu_example`（逐元素）、`triton_softmax_example`（单行单块归约）、`triton_row_sum_example`（超长行块内瓦片循环 Baby Tiling）与 `triton_matmul_relu_example`（二维共享内存分块 Tiling + 融合）；下方 `Summary` 提炼了“编程模型负责正确性，硬件微架构决定真性能”的核心纲领。

Percy 在收尾发言与随后的课堂问答（`01:24:20–01:26:40`）中留下了三点极具穿透力的工程洞见：
1. **“两层世界”的分离与统一**：第一层是**编程模型**（无论是高层的 PyTorch、中层的 Triton 还是底层的 CUDA / PTX），只要掌握了索引与语义，它保证你写出**结果正确（Correctness）**的程序；第二层是**物理硅片的刚性约束**（有限数量的 SM、有限的 65536 个寄存器、32 个 Shared Memory 存储体、128 字节 HBM 缓存行），大模型训练中动辄百亿参数与巨型激活张量撞上这些有限硬件资源时，唯有靠 **Benchmarking 看扩展趋势、靠 Profiling 看真实执行明细**，才能把正确性转化为极致性能。
2. **以“线程块（Thread Block）”为母语思考数据流**：经过 GELU → Softmax → Baby-tiled Row Sum → Tiled MatMul 四级阶梯训练后，设计任何新算子都应形成条件反射般的块级直觉：**如何把总任务切分成互不依赖的输出块？每个块每次从 HBM 搬多大一块瓦片进片上 SRAM？能在片上顺手融合掉哪些前序/尾声运算再写回 HBM？**
3. **关于 Triton 之外的前沿 GPU 内核生态选型问答**（`01:24:25–01:25:35`，还原课堂 ASR 误识的专有名词）：当被问及“除了 Triton 还有哪些值得关注的底层内核工具、离理论最优还有多远”时，Percy 指出每种领域特定语言（DSL）都有其隐含的设计倾向（Inductive Bias）：
   - **Triton** 对绝大多数围绕 Transformer 构建的分块矩阵与归约融合任务已经处于极佳的“甜点区”；
   - 若要针对最新架构（如 Hopper / Blackwell）做极致精细的异步流水线与张量核心操控，学术界与工业界涌现出了一批更高表达力的 C++ 库与 DSL——包括斯坦福 Hazy Research（Chris Ré 团队）开发的以 $16 \times 16$ 寄存器/共享内存瓦片为第一公民的轻量级 CUDA 库 **ThunderKittens**（原片字幕误识为“Thunder Kittens”）、NVIDIA **CUTLASS 3.x** 核心的层次化张量布局代数库 **CuTe**（原片字幕同音误识为“可爱的”），乃至在编译器尚不成熟的新兴 AI 加速器上直接下沉手写底层汇编 / **PTX**（但不建议在成熟的 NVIDIA GPU 上把直接手写 PTX 作为第一步）。

### 2. 跨章节核心概念、公式与易混机制速查总表

为了便于复习自检与面试/工程查阅，我们将贯穿本讲七大章节的核心机制、定量公式与易混边界汇总如下：

| 核心概念 / 算子机制 | 首次解决的痛点问题 | 关键公式或代码判据 | 高频易混对象与踩坑警示 | 正文定位 |
| --- | --- | --- | --- | --- |
| **Warp 占用率（Warp Occupancy）** | 度量单 SM 上可用于零开销切换隐藏 HBM 延迟的并发 Warp 比例 | $B_{\text{act}} = \lfloor \frac{R_{\max}}{T_{\text{blk}} R_{\text{th}}} \rfloor,\; \mathcal{O} = \frac{B_{\text{act}}(T_{\text{blk}}/32)}{W_{\max}}$ | 易与“算子实际速度”画等号！**线程粗化**虽增加单线程寄存器压低占用率，却常因更高 ILP 与更少调度而更快 | 1.3–1.4 节 |
| **共享内存 Bank Conflict** | 避免同一 Warp 32 线程访问片上 SRAM 同存储体不同地址导致串行排队 | $\text{Bank}(k) = k \bmod 32$；可用 Padding（+1 奇数列）或 **XOR Swizzling (`c ^ r`)** 根治 | 易与 **HBM Memory Coalescing** 混淆：Bank Conflict 是**片上 SRAM** 32 端口冲突；Coalescing 是**片外 HBM** 128B 缓存行合并 | 1.5 节 |
| **尾波量化（Wave Quantization）** | 解释为何矩阵/网格略超物理 SM 数整数倍时耗时呈阶跃翻倍 | 160 Blocks 在 148 SMs 上分 `148 + 12` 两波，第 2 波 136 个 SM 空转 | 调优 Block Size 时需兼顾总块数尽量整除 $N_{\text{SM}}$（或块数远大于 $N_{\text{SM}}$ 摊薄尾波） | 1.6 节 |
| **异步同步屏障与 CUDA Event** | 消除 GPU 异步发射导致测出微秒级假耗时及主机冷启动噪声 | `Warmup` $\to$ `synchronize()` $\to$ `Event.record()` $\to$ `synchronize()` $\to$ `elapsed_time` | 严禁漏写第二个 `synchronize()`；严禁在训练内循环写 `.item()` 触发无意识隐式同步 | 2.1, 2.4 节 |
| **算子融合（Kernel Fusion）** | 消除连续访存受限算子之间高达数倍至十余倍的中间 HBM 往返读写 | GELU：$22\text{ 份} \to 2\text{ 份}$ HBM 流量；Softmax：$8MN \to 2MN$（$4\times$ 带宽提速） | 融合只省**数据搬运时间**，对已完全 Compute-bound 的两个巨型独立 GEMM 强行合并收益甚微（Epilogue 融合除外） | 3.1–3.3, 5.1 节 |
| **Block vs Tile（块内瓦片循环）** | 解决单行/单维数据超出单 SM `256 KB` 片上容量上限的归约难题 | 1 个 `Block` 承包整行，内部 `for start in range(0, N, B): acc += load(...)` 遍历多个 `Tile` | 带掩码加载 `other` 必须填代数单位元：**`sum / matmul` 填 `0.0`，`max / softmax` 必填 `-inf`**！ | 5.1–5.2 节 |
| **Tiled GEMM 与 L2 Swizzling** | 将矩阵乘算术强度从 $O(1)$ 推升至跨过 Roofline 拐点的 $O(B)$ 级 | $I_{\text{tiled}} \approx \frac{B}{b}$；`GROUP_SIZE_M` 将一维 `pid` 排成二维紧凑方块共享 L2 Cache | 即使输入是 `BF16/FP16/FP8`，片上 `tl.dot` 累加器 `acc` **必须用 `tl.float32`** 防止大内积精度崩塌 | 5.3–5.4 节 |
| **Triton (GPU) vs Pallas (TPU)** | 分别在 SIMT 缓存架构与脉动阵列显式 VMEM 架构上实现块级自定义内核 | Triton 内核内 `tl.load(ptr+offs, mask)`；Pallas 外部声明 `BlockSpec` 驱动异步双缓冲 DMA | TPU 无硬件数据 Cache 且对动态形状极敏感（触发 XLA 重编译），需静态分桶与 `(8, 128)` 物理对齐 | 6.1–6.2 节 |
| **`autograd.Function` 最小保存与重计算** | 打通自定义内核反向求导，并消除训练态中间激活显存爆炸 | GELU/SwiGLU 存输入现场重算超越函数；Softmax **存输出 $Y$** 算 $y_i(g_i - \sum g_j y_j)$ | 逐元素重计算“既省显存又提速”；大词表输出层用分块融合交叉熵避免物化 $20\text{ GB}$ `FP32` Logits | 7.1–7.4 节 |

### 3. 下一步学习衔接：从 FlashAttention 组装到多 GPU 分布式并行

学完本讲，你实际上已经亲手锻造出了现代大模型底层系统最核心的三块拼图：
1. 将第五章 5.3 节的 **二维分块矩阵乘法（`tl.dot(Q_tile, K_tile.T)`）**、5.2 节的 **Online Softmax 单遍在线重缩放递推 $(m^{(t)}, \ell^{(t)})$** 以及第七章 7.2 节的 **`autograd.Function` 不保存 $S \times S$ 注意力矩阵而在反向内核中重计算** 三者严丝合缝地拼进同一个 `@triton.jit` 循环里，就是改变整个大模型长上下文训练格局的 **FlashAttention-2**！
2. 同时，正如 Percy Liang 在课程最后一句话所预告的（`Next time: more than one GPU!`）：当我们在单颗 B200 或 H100 上通过算子融合、分块与 Tensor Core 已经将单卡算力和 `8 TB/s` HBM 带宽压榨到物理极限后，面对百亿至万亿参数规模的模型，单卡 `80 GB / 192 GB` 显存与单芯片算力终究装不下也算不完。在下一讲 **[Lec07-分布式训练与并行策略](Lec07-分布式训练与并行策略.md)** 中，我们将把视野从“单芯片内的 SM 与 Shared Memory 协同”放大到“数百张 GPU 跨 NVLink 与 InfiniBand 网络的集合通信与并行切分（DDP、FSDP/ZeRO、张量并行 TP、流水线并行 PP 与专家并行 EP）”，继续用同样严谨的带宽与算力核算方法征服集群级大模型系统！
