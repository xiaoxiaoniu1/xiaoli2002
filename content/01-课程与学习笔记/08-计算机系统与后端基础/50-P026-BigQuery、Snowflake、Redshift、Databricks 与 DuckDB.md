# P026 BigQuery、Snowflake、Redshift、Databricks 与 DuckDB · CMU 15-445 第 25 讲

[上一讲：P025 分布式分析数据库](P025-分布式分析数据库.md) · [课程目录](课程目录.md) · [B 站原片 P26](https://www.bilibili.com/video/BV169QhYZEhn/?p=26) · [CMU 官方课件 PDF](https://15445.courses.cs.cmu.edu/fall2024/slides/25-potpourri.pdf)

- **视频标题**：【英文原声 · CMU15-445精翻】《数据库系统导论》2024 p26 #25 - BigQuery + Snowflake + Redshift + Databricks + DuckDB
- **原片链接**：[https://www.bilibili.com/video/BV169QhYZEhn/?p=26](https://www.bilibili.com/video/BV169QhYZEhn/?p=26)（BV 号：`BV169QhYZEhn`，分 P：`P26`）
- **视频时长**：`01:25:57`（`5157` 秒）
- **字幕与素材来源**：视频自带精校中英双语硬字幕 + 关键技术段落定点原声核对 + 视觉逐帧核验
- **生成日期**：2026-12-29
- **相对资源目录**：`figures/P026/`

![原视频封面](figures/P026/p026_cover.jpg)

---

## 开篇导读：把全课零件装进真实工业引擎

学完前面二十多讲后，读者手里已经握齐了现代数据库系统的几乎全部基础组件：PAX 列存与字典/RLE 压缩（见 [P004](P006-行存、列存与压缩.md)）、缓冲池与操作系统 I/O 边界（见 [P006](P007-内存与磁盘%20IO%20管理.md)）、火山/物化/向量化执行模型与并行调度（见 [P012](P014-查询执行一.md)、[P013](P015-查询执行二.md)）、查询优化与多版本并发控制（见 [P014](P016-查询规划与优化.md)–[P019](P020-多版本并发控制.md)），以及分布式事务与存算分离分析架构（见 [P023](P023-分布式数据库架构.md)–[P025](P025-分布式分析数据库.md)）。

但真实工程世界紧接着抛出一个棘手问题：**面对同一套理论零件库，为什么 Google BigQuery、Snowflake、Amazon Redshift、Databricks Photon 和 DuckDB 却长出了五副截然不同的骨架？** 为什么有的系统在阶段之间显式落盘/内存物化，有的却坚持端到端流水线宁可整句重跑？为什么有的靠 C++ 代码转译，有的坚决只写预编译原语，还有的甚至亲手绕过 Linux 内核自己写网卡与 NVMe 驱动？更尖锐的是：在云数仓大行其道的今天，为什么一个单机嵌入式引擎 DuckDB 反而对分布式集群发起了强力反击？

本讲作为 CMU 15-445（2024 秋）收官第 25 讲，先在开场简要回顾期末核心知识脉络（[00:06:15–00:15:45](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=375)），随后沿两条主线收束全课：

1. **硬件级执行补遗**（[00:16:00–00:32:45](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=960)）：补齐表扫描最后两项决定现代 OLAP 吞吐量的微架构技术——**无分支 / SIMD 向量化扫描**与**查询编译 / 预编译原语**。
2. **工业级分析系统大巡礼与选型哲学**（[00:32:45–01:25:50](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=1965)）：逐一拆解 **BigQuery、Snowflake、Redshift、Yellowbrick、Databricks Photon、DuckDB**（外加极客彩蛋 **TabDB**）如何在具体业务约束下组合全课技术，最后回到 Andy Pavlo 给工程实践者的收官忠告。

> [!note] 理解本讲的最短先修补丁
> - **CPU 分支预测与流水线冲刷**：现代超标量 CPU 会在条件判断结果出来前“猜”分支走向并提前把后续指令送进流水线；一旦猜错，已进入流水线的十几级指令必须全部作废重来，代价高达十余个时钟周期。
> - **PAX 列存与 Zone Maps**：将数据按行组切块，块内按列连续存放；每个块头记录每列的最小/最大值（Zone Map / Min-Max），查询时若条件落在区间外可直接整块跳过。
> - **Pull（拉取）vs Push（推送）**：Pull 由上层算子递归调用下层 `GetNext()` 驱动；Push 由底层数据扫描把一批批数据主动推向上层管道，便于中央调度器掌控线程与异步 I/O。
> - **Shared-Nothing vs Shared-Disk（存算分离）**：Shared-Nothing 把计算与本地盘强绑定，扩缩容必须搬迁数据；云原生 Shared-Disk 把持久化数据放在 S3/GCS/Colossus 等共享对象存储中，计算节点可秒级弹性伸缩。

---

## 一、表扫描最后两块拼图：无分支、SIMD 与代码特化

在第 12、13 讲讨论顺序扫描优化时，课堂留出了最后两项直接压榨现代 CPU 微架构的手段：**数据并行化（无分支 + SIMD）**与**代码特化（编译与预编译原语）**（[00:16:00–00:17:45](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=960)）。之所以现代分析型引擎（Snowflake、ClickHouse、DuckDB、Photon 等）在扫描吞吐上能甩开传统行存 OLTP 数据库一个数量级，核心秘密就藏在这两节里。

### 1.1 为什么“看似更省事”的 `if` 分支会在 50% 选择率下拖垮扫描？

假设我们要扫描一个按列存储的整数数组，过滤出满足区间 `key >= low && key <= high` 的元素，并把命中的键写入输出缓冲区 `out`。最符合人类直觉的写法是带 `if` 判断的**分支扫描（Branching Scan）**，而面向现代 CPU 的写法则是反直觉的**无分支扫描（Branchless Scan）**（[00:17:45–00:20:30](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=1065)）。

下方根据课堂示例重构两种实现的核心循环（手推追踪，未省略关键下标更新逻辑）：

```c
// 写法 A：分支扫描（Branching Scan）——人类直觉认为“不满足就不拷贝，省事”
int i = 0;
for (int pos = 0; pos < n; pos++) {
    if (key[pos] >= low && key[pos] <= high) {
        out[i] = key[pos];
        i++;
    }
}

// 写法 B：无分支扫描（Branchless Scan）——无条件写入，用 0/1 决定下次是否覆写
int i = 0;
for (int pos = 0; pos < n; pos++) {
    out[i] = key[pos];                                      // 总是拷贝，消除分支跳转
    int delta = (key[pos] >= low) & (key[pos] <= high);     // 满足为 1，不满足为 0
    i += delta;                                             // 0 则留在原地等下次覆写；1 则前移保留
}
// 注：循环结束后有效元素个数为 i；若最后一条未命中，out[i] 存有脏值但位于 [0, i) 之外，读取方只需读前 i 项。
```

让我们用一个具体输入 `key = [5, 12, 3, 18]`、条件 `low = 10, high = 20` 手推一遍写法 B 的状态演化：

| 步数 `pos` | 读入 `key[pos]` | 执行 `out[i] = key[pos]` 后的缓冲区 | `delta` | 更新后的 `i` | 有效区间 `out[0..i-1]` |
| :---: | :---: | :--- | :---: | :---: | :--- |
| 0 | `5` | `[5, _, _, _]` | `0` | `0` | `[]`（`5` 将在下轮被覆写） |
| 1 | `12` | `[12, _, _, _]` | `1` | `1` | `[12]`（`5` 已被覆写，`12` 保留） |
| 2 | `3` | `[12, 3, _, _]` | `0` | `1` | `[12]`（`3` 将在下轮被覆写） |
| 3 | `18` | `[12, 18, _, _]` | `1` | `2` | `[12, 18]` |

从工作量上看，写法 B 对**每一条元组**都多做了一次内存写操作，似乎纯属浪费。但在真实的超标量 CPU 上，CWI VectorWise 团队（Bogdan Raducanu）的经典实测却给出了截然相反的曲线：

![分支扫描与无分支扫描在不同选择率下的每元组 CPU 周期曲线](figures/P026/p026_branchless_selectivity_curve.png)
[00:20:30–00:21:50](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=1230) 读图提示：横轴为谓词选择率（0% 表示全不命中，100% 表示全命中），纵轴为每处理一条元组耗费的 CPU 时钟周期；蓝线（带分支）在 10%–90% 区间剧烈拱起并在 50% 处飙升至近 12 周期/元组，而红线（无分支）全程平直维持在约 2–3 周期/元组。

这张图直接揭示了两条硬件规律：

- **选择率接近 0% 或 100% 时**：分支预测器几乎百发百中（总是猜“不进 `if`”或“必进 `if`”），此时分支版本不花多余的写入拷贝代价，确实略快于无分支版本（约 1–2 周期/元组）。
- **选择率处于 10%–90%（尤其中点 50% 附近）时**：每一条元组命中与否接近抛硬币，分支预测器彻底失效，反复触发流水线冲刷，每条元组白白烧掉 10+ 个时钟周期；而无分支代码是一段无任何条件跳转的紧凑循环（tight kernel），CPU 可以把乱序执行和预取拉满，因此用一次极便宜的 L1 缓存覆写换掉了昂贵的流水线停顿。

> [!warning] 常见直觉误区：无分支并不总是绝对赢家
> 很多资料把“无分支更快”背成死教条，但从实测曲线可以清楚看到：当过滤条件极度苛刻（例如选择率 `< 1%`）且写入动作较重（例如需要物化多列而非只写一个偏移量）时，带分支版本因为几乎不发生预测失败且跳过写入，反而可能胜出。高性能引擎（如 DuckDB、ClickHouse）常常结合批量统计自适应选择分支或无分支内核，或直接交给更彻底的 SIMD 掩码压缩指令。

### 1.2 从 SISD 到 SIMD：单指令多数据与零分支紧缩提取

把无分支思想再往前推一步，就是直接利用现代 CPU 的 **SIMD（Single Instruction, Multiple Data，单指令多数据）** 宽寄存器（常见 128-bit SSE、256-bit AVX2、512-bit AVX-512）（[00:22:00–00:25:25](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=1320)）。

以 8 个 32 位整数相加 `Z = X + Y` 为例：在传统的 **SISD（单指令单数据）** 标量循环里，CPU 必须执行 8 条加法指令逐项相加；而在 128 位 SIMD 寄存器中，每个寄存器一次能装下 4 个 32 位整数（4 个通道 Lane），只需执行 **2 条** SIMD 加法指令就能完成全部 8 个元素的并行计算。

> [!note] 术语辨析：两个“向量化（Vectorization）”别混为一谈
> Andy 在课堂中特别指出（[00:24:04–00:24:30](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=1444)），数据库领域常把两个不同层面的概念都叫“向量化”：
> 1. **执行模型层面的向量化（Vectorized Query Execution）**：指算子之间一次传递一批元组（如 1024 或 2048 行的列块）而非火山模型的单行传递，用于摊薄函数调用与解释开销。
> 2. **CPU 指令层面的向量化（SIMD Vectorization）**：指用单条宽指令同时操作寄存器里多个数据通道。前者把同一列的数据按批连续排布在内存里，恰好为后者铺平了加载进 SIMD 寄存器的跑道。

具体到一个真实 SQL 过滤条件 `SELECT tuple_id FROM T WHERE key >= 'N' AND key <= 'U'`，当输入列向量连续存放着 7 个字符 `[A, N, D, Y, P, I, S]`（逻辑偏移 `0..6`）时，现代分析引擎不会写任何 `if` 语句，而是按四步完成全向量化扫描（原片右下角人像挡住了最后一步 `SIMD Compress` 和偏移 `6`，下图据课堂原例完整重绘）：

![SIMD 向量化选择扫描完整数据流](figures/P026/p026_simd_vectorized_scan.svg)
[00:25:25–00:27:05](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=1525) 读图提示（据课堂例子重绘）：沿图中 ①→④ 追踪输入 `Key=[A,N,D,Y,P,I,S]` 如何先经两次并行 SIMD 比较生成两张位掩码，再经按位与合成掩码 `#3=[0,1,0,0,1,0,1]`，最后经 `SIMD Compress` 对齐偏移向量 `[0..6]` 紧缩输出紧凑的命中偏移数组 `[1, 4, 6]`（对应 `N, P, S`）。

这套流程有两个关键工程红利：第一，全程**零条件分支**，无论选择率是多少都不会触发分支预测失败；第二，它输出的不是整行拷贝，而是一个紧凑的**选择向量（Selection Vector / 偏移数组 `[1, 4, 6]`）**，后续算子（如读取其他列或做聚合）只需顺着这几个下标访问即可，避免提前物化整行数据。至于具体指令集选择，课堂提到大多数工业系统会以通用性最强的 **AVX2（256-bit）** 为主力手写 intrinsics，而像 ClickHouse 这类极致压榨硬件的系统甚至会针对不同宽度的 SIMD 寄存器维护多份编译变体（[00:27:10–00:27:35](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=1630)）。

### 1.3 代码特化与编译：整体代码生成（JIT/转译）vs 预编译原语

即便单个扫描内核已经向量化，如果查询引擎仍像课程实验 BusTub 那样用通用解释器跑物理计划树，CPU 依然会在每一批甚至每一行上浪费大量开销：反复查系统目录（Catalog）获取表模式、动态计算列偏移量、沿指针递归遍历表达式树（`Equal`、`AND` 节点），并做大量虚函数跳转（[00:27:40–00:29:35](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=1660)）。

为了彻底剥离这层解释器开销，工业界演化出两条截然不同的**代码特化（Code Specialization）**路线：

#### 路线一：整体代码生成 / 转译编译（Holistic Codegen / Transpilation）

思路源自 2010 年爱丁堡大学的 **HIQUE** 等经典项目：优化器生成物理计划后，引擎直接把当前这条 SQL 的表结构、列偏移、常量值硬编码填进 C/C++ 代码模板（或生成 LLVM IR），再交给 GCC/Clang/LLVM 编译成专属于这条查询的本地机器码函数，运行时直接调用该函数即可。

![HIQUE 解释执行计划与模板编译代码对比](figures/P026/p026_hiq_operator_templates.png)
[00:28:35–00:29:35](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=1715) 读图提示：左侧解释执行计划在循环内反复调用 `getTuple`、`getSchema` 与 `evalPredicate` 解析通用树结构；右侧 `Templated Plan` 把待扫描列和常量比较直接硬编码成紧凑的 C 风格循环，彻底消除目录查询与虚函数分发。

但就在讲到这里时，课堂上有位同学抛出了直击要害的问题（[00:29:32–00:31:10](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=1772)）：

> [!quote] 课堂追问与回应（[00:29:32–00:31:08](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=1772)）
> **学生**：编译出来的这份查询代码，是预期会被重复执行很多次吗？
> **Andy Pavlo**：问得好！如果每次都要调 GCC 现场编译，哪怕只是编译一条小查询也可能花掉 500 毫秒甚至 1 秒。如果这条查询实际只跑 10 毫秒，花 1000 毫秒去编译纯属赔本买卖。但反过来想想：现实世界里 `WHERE id = ?` 这种整数比整数的谓词模式真的有无穷多种吗？理论上无穷，工程上却高度集中在有限的几种高频模式里。

#### 路线二：预编译原语（Precompiled Primitives）

沿着上述洞察，CWI **VectorWise** 提出了另一条在现代 OLAP 引擎（Snowflake、DuckDB、Photon）中占据主导地位的路线：**不在查询到来时现场编译，而是提前在构建数据库二进制文件时，把高频的“算子 × 数据类型”组合全部预编译成数千个极小的、编译器已自动向量化的 C++ 原语函数**（[00:30:20–00:32:38](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=1820)）。

当查询 `WHERE str_col = 'abc' AND int_col = 4` 到来时，引擎零编译等待，直接按需把两个现成的预编译原语用偏移数组 `positions` 串起来依次执行：

![VectorWise 预编译原语通过偏移数组串联多谓词](figures/P026/p026_vectorwise_precompiled_primitives.png)
[00:31:35–00:32:20](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=1895) 读图提示：先调用针对字符串列的原语 `sel_eq_str` 输出命中偏移数组 `positions`，再把 `positions` 传给针对整型列的原语 `sel_eq_int`，只对前面幸存的下标做二次过滤，最终返回 `res`。

有人可能会问：函数调用本身也有跳转开销，每调一次原语岂不慢了？答案恰恰在于它和**向量化批处理**天作之合——每次调用原语处理的是一整批（例如 2048 个）元素而非单个元组，一次函数跳转开销被摊薄到两千多条数据上，几乎可以忽略不计。

> [!important] 两条特化路线的工程权衡
> - **整体代码生成（JIT / 转译）**：跨算子融合度最高、寄存器驻留最好（Yellowbrick、Redshift 采用），但存在显著编译延迟、调试困难、代码膨胀风险，通常需要配套复杂的**编译结果缓存**。
> - **预编译原语 + 向量化**：零编译延迟、极易维护调试、天然适配 SIMD，但跨算子需要通过 L1/L2 缓存传递向量批次（Snowflake、DuckDB、Photon 采用）。下文我们会看到，**Amazon Redshift 甚至把两条路线同时用上了**。

---

## 二、五大现代分析型数据库与硬核系统巡礼

带着上述执行微架构武器库，下半场课堂进入工业界实战巡礼（[00:32:45–01:19:00](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=1965)）。在逐一拆解之前，先看下面这张分层总览图，把五个明星系统放在同一套坐标轴下对比：它们如何各自组织**控制/元数据层 → 计算执行引擎 → 数据交换/缓存加速层 → 底层持久化存储**。

![五大现代分析型数据库核心架构分层对照图](figures/P026/p026_five_systems_architecture_map.svg)
[00:33:15–01:15:40](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=1995) 读图提示（补充示意）：纵向从上到下追踪查询的生命周期，横向对比四大云端存算分离系统（BigQuery、Snowflake、Redshift、Databricks Photon）如何解决多租户弹性、Shuffle 与开放存储问题，以及最右侧 DuckDB 如何通过单机进程内“共享一切”反向破局。

---

### 2.1 Google BigQuery：无服务器多租户、内存 Shuffle 与动态重分区

#### 历史脉络与基础画像（[00:33:15–00:36:55](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=1995)）

BigQuery 脱胎于 Google 内部 2006 年的一个“20% 业余时间项目”——**Dremel**。早期 Dremel 是典型的 Shared-Nothing 架构，甚至不支持表连接（Join），专门用来在几秒内扫描海量嵌套日志。到了 2010 年前后，Google 团队顺应内部基础设施演进，将 Dremel 重写为基于 **Colossus / GFS** 的**存算分离（Shared-Disk / Disaggregated Storage）**架构，并于 2012 年对外商业化为 BigQuery。

按照全课的分类维度，BigQuery 的核心组件选择相当干脆利落：
- **存储与编码**：自研 **Capacitor** 列存格式（PAX 布局），内置 Zone Maps、布隆过滤器（Bloom Filters），并结合字典编码与 RLE 游程压缩。
- **索引与连接**：为了极致写入吞吐，不维护传统 B+ 树索引，仅提供用于日志/全文检索的**倒排“Search”索引**；物理连接算子**只实现了哈希连接（Hash Join Only）**，不做排序归并连接。
- **优化器**：结合启发式规则与运行时自适应调整（Heuristic + Adaptive）。

> [!note] 延伸解释：Serverless 按量计费、Serving Tree 与 Jupiter 网络
> 课堂重点剖析了 BigQuery 的 Shuffle 与动态重分区机制；若补齐其完整的工业界运行背景，还有三块基石常与之并提：
> 1. **无服务器（Serverless）多租户计算池**：用户无需购买或预估固定集群节点数，查询提交后由 Google 从海量共享计算槽（Slots）池中瞬时分配算力，经典模式下直接**按实际扫描的数据字节数计费**（也提供预订 Slots 容量模式）。
> 2. **树状分布式聚合（Serving Tree）**：源自 Dremel 论文的多层树状执行结构——根节点（Root）把聚合查询改写并下发给中间节点（Mixer），再分发给海量叶子节点（Leaf）并行扫描过滤与局部聚合，结果沿树回传汇合，避免单根节点被万级 Worker 的原始回传打爆。
> 3. **Jupiter 数据中心网络**：Google 自研的高对分带宽（PB/s 级）软件定义网络，使得“计算节点远距读取 Colossus 存储”和“跨机架全量 Shuffle”在网络带宽上几乎不形成瓶颈，这是存算分离得以成立的物理前提。

#### 杀手锏 ①：独立内存 Shuffle 层（用“显式断点”换弹性与容错）

在多阶段分布式查询中（如 Stage n 扫描并按连接键哈希分区，Stage n+1 拉取对应分区做哈希连接），BigQuery 做了一个标志性取舍：**把 Shuffle 剥离为部署在专用内存硬件（乃至定制芯片/FPGA）上的独立外部服务层**，而非让上游 Worker 通过点对点 TCP 直接流式推送给下游（[00:36:55–00:38:05](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=2215)）。

![BigQuery 独立内存 Shuffle 层与容错扩缩容机制](figures/P026/p026_bigquery_inmem_shuffle.png)
[00:37:10–00:38:05](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=2230) 读图提示：左侧 Stage n 的某个 Worker 宕机（红叉）或变慢（沙漏）时，其余 Worker 照常写入中间的 `In-Memory Storage`；内存不足时平滑溢写至底部 `Distributed File System`（Colossus）；同时收集 `Statistics`，供右侧 Stage n+1 按实际中间数据量动态扩缩容（从 4 个 Worker 扩为 5 个）。

在阶段间强制插入物化断点（Pipeline Breaker）虽略增端到端延迟，却一举解决了超大规模多租户集群的两大痛点：

1. **细粒度容错与消除长尾（Fault Tolerance & Straggler Avoidance）**：在动用数千共享 Slot 的查询里，单机抢占重启或掉速几乎必然发生。由于上游结果已落入独立内存 Shuffle 层，调度器可直接杀掉卡顿 Worker 并在别处重跑该分片，既不阻塞上游，也无需整句 SQL 重来。
2. **阶段间动态扩缩容（Dynamic Resource Allocation）**：静态优化器极易错估多表连接后的中间基数（见 [P014](P016-查询规划与优化.md)）。Shuffle 层实时采集已写入数据的精确统计（`Statistics`），若 Stage n 产出远超预期，进入 Stage n+1 时即动态增派 Worker 吃掉负载。

#### 杀手锏 ②：动态重分区（Dynamic Repartitioning）化解数据倾斜

即便分了区，现实业务数据也常常高度倾斜——比如按 `user_id` 哈希分区做 Join，结果某个爬虫账号或默认空值占了总行数的一半，导致单个 Shuffle 分区内存爆仓、对应下游 Worker 算到天荒地老（[00:38:05–00:39:35](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=2285)）。

BigQuery 的做法与第 11 讲学过的**优雅哈希连接（Grace Hash Join）递归分区**异曲同工：

![BigQuery 动态重分区应对 Shuffle 数据倾斜](figures/P026/p026_bigquery_dynamic_repartitioning.png)
[00:38:05–00:39:35](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=2285) 读图提示：起初 Worker 按 `hash1(key)` 写入分区 `#1` 与 `#2`；当顶部 `Coordinator` 根据统计信息监测到 `Partition #2` 即将塞满溢出时，立即派出专门的 `Repartition` 节点读取该倾斜分区，用新的哈希函数 `hash2(key)` 将其动态拆分为 `Partition #3` 与 `Partition #4`，从而把热点重新摊平给更多下游 Worker。

---

### 2.2 Snowflake：三层存算分离标杆、无缓冲池与弹性借调

#### 历史脉络与三层架构（[00:39:45–00:43:00](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=2385)）

与 Redshift 从 PostgreSQL 分叉不同，Snowflake（创立于 2012/2013 年）是从零用 **C++ 彻底重写**的云原生数仓——连 SQL 方言解析器和网络通信协议都全部自研。其联合创始人之一 Marcin Zukowski 正是前文提及的 CWI VectorWise 核心作者之一（Andy 甚至在课上打趣他腿上纹着 Snowflake 标志），这也直接奠定了 Snowflake 的内核基因：**推送式（Push-Based）向量化执行 + 基于 C++ 模板的预编译原语**。

Snowflake 将云端数据库清晰解耦为三层：
1. **云服务层（Cloud Services）**：负责认证、SQL 解析、查询优化、事务协调与全局元数据管理。课堂特别点出，Snowflake 内部使用分布式键值数据库 **FoundationDB** 来专门存储与管理表元数据（Catalog），将“表数据”与“元数据”彻底物理分离（[00:41:20–00:41:55](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=2480)）。
2. **虚拟数仓计算层（Virtual Warehouses）**：按需拉起的弹性 EC2/云主机集群，执行无共享计算。为避免反复向 AWS S3 支付高昂的读取请求费和网络延迟，计算节点对本地 NVMe SSD 做了**极度激进的缓存**，并借助一致性哈希把同一批数据文件尽可能稳定路由到同一台计算节点以提升本地缓存命中率。
3. **共享持久化存储层（S3 / GCS / Azure Blob）**：所有表数据以不可变的 **PAX 列存微分区（Micro-Partitions）** 文件形式落盘对象存储。

在执行引擎细节上，Snowflake 有三个非常值得细品的反直觉设计：
- **没有传统缓冲池（No Buffer Pool）**：因为所有持久化对象都是不可变文件，Snowflake 不需要维护类似 `P006` 里的脏页刷盘、Pin/Unpin 锁和写前日志（WAL）缓冲池；本地 SSD 和内存本质上只是一个纯粹的只读缓存——**要么缓存命中（Hit），要么未命中（Miss）去对象存储拉取**。
- **LLVM 只干一件窄活**：Snowflake 并没有用 LLVM 做全查询 JIT 编译，而是只用 LLVM JIT 来加速**跨节点网络传输时的元组序列化与反序列化**（类似动态特化版的 Protobuf 编解码器）（[00:42:10–00:42:35](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=2530)）。
- **端到端流水线、不支持部分重试**：与 BigQuery 用内存 Shuffle 层换单分片重试截然不同，Snowflake 节点之间倾向于直接流水线传输以压低延迟；其代价是**只要查询期间有一台 Worker 节点崩溃，整个查询就必须从头重启**（[00:42:35–00:43:00](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=2555)）。

> [!note] 延伸解释：不可变微分区如何凭“元数据指针”实现零拷贝克隆与时间旅行？
> 课堂强调了 Snowflake 将表数据与元数据（FoundationDB）物理分离的设计，这一设计在工业界衍生出两项核心能力：
> 1. **Min/Max 微分区裁剪**：每个不可变微分区（通常含数十 MB 未压缩数据）都在元数据层记录各列的最小/最大值与基数，优化器读 S3 前即可裁掉绝大多数无关文件。
> 2. **零拷贝克隆（Zero-Copy Cloning）与时间旅行（Time Travel）**：底层微分区文件**不可原地修改**（写操作生成新文件并保留旧文件）。执行 `CREATE TABLE dev CLONE prod` 时，只需在元数据层创建一份指向同一批微分区文件的指针快照即可秒级完成，仅后续被改动的部分按写时复制（CoW）产生增量空间；同理，指定历史时间戳回溯旧快照指针即可实现 Time Travel。

#### 杀手锏 ①：自适应聚合下推（Adaptive Aggregate Pushdown）

对 `a JOIN b ... GROUP BY ...` 查询，把局部聚合下推到连接之前可大幅压缩 `b` 的行数；但若 `b` 的分组键基数极高，提前建哈希表预聚合反成白工（[00:43:00–00:44:20](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=2580)）。Snowflake（作者 Bowei Chen 为 Andy 往届 CMU 学生）在计划中预埋 `AggChild`，扫描时监测实际行数与缩减比——超过阈值才动态开启，否则直接透传绕过。

![Snowflake 自适应聚合下推执行计划示意](figures/P026/p026_snowflake_adaptive_agg_pushdown.png)
[00:43:00–00:44:20](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=2580) 读图提示：优化器在 `TableScan(b)` 与 `Join` 间预埋 `AggChild`，运行时按实际扫描基数决定启停，规避静态基数估计失准。

#### 杀手锏 ②：弹性借调计算（Flexible Compute）

租户常按日常均载购买固定规格 Virtual Warehouse（如 4 节点），偶遇全年大扫描时算力捉襟见肘，而云平台后台总有大量预热空闲节点（Andy 戏称“牛棚备选池 bullpen”）（[00:44:20–00:46:40](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=2660)）。**Flexible Compute** 允许繁重子树自动借调空闲节点分担部分微分区扫描（课堂提及早期免费加速），且无需改造通信协议：远端节点把局部聚合结果**直接物化回对象存储伪装成临时表**，主计划改写为普通 `TableScan` 后经 `UnionAll` 合流。

![Snowflake Flexible Compute 弹性借调节点物化合流流程](figures/P026/p026_snowflake_flexible_compute.png)
[00:44:20–00:46:40](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=2660) 读图提示：右侧虚线框表示在借调的 `Flexible Compute` 节点上并行执行一部分 `TableScan → Filter → JoinFilter → GroupBy`，通过 `Insert` 将中间结果物化至对象存储；左侧主计算集群将其视作普通 `TableScan` 读回，与本地分支经 `UnionAll` 汇总后完成上层 `GroupBy`。

---

### 2.3 Amazon Redshift：从 ParAccel 分叉到全网编译缓存与硬件演进

#### 历史脉络与架构演进（[00:48:15–00:49:25](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=2895)）

Amazon Redshift 的商业传奇堪称数据库史上最划算的一笔交易：2012 年前后，Amazon 仅花约 2000 万美元买下了一家初创公司 **ParAccel**（基于 PostgreSQL 8.0 分叉改造的分布式列存数仓）的源码授权，打造出 Redshift——名字里的 “Red-Shift” 甚至暗含“逃离红色巨人 Oracle”的调侃；后来 ParAccel 卖身 Actian 渐趋沉寂，而 Redshift 却成长为 AWS 年营收数十亿美元的支柱服务。

Redshift 的架构演变几乎完整浓缩了近十年分析数据库的转型史：
- **早期 Shared-Nothing 架构（补充说明）**：脱胎于 ParAccel 的经典 MPP 设计，每个计算节点被逻辑划分为多个独立执行单元 **Slices（切片）**，每个 Slice 独占一部分 CPU 与本地磁盘。用户需要手动指定表的**分布键（DistKey）**以减少跨节点 Join 的网络重分布，并手动设置**排序键（SortKey）**配合块级 **Zone Maps** 来跳过无关数据块——调优得当性能极高，但 DBA 运维心智负担极重。
- **云原生存算分离与 Serverless 演进**：2017 年起，Redshift 引入面向 S3 的查询扩展与 **RA3 托管存储（Redshift Managed Storage）**，把持久化数据迁入 S3，本地高速 SSD 退化为自动管理的热数据缓存；2022 年进一步推出 **Redshift Serverless**，并持续推进自动化表排序、分布键推荐与自动清理，核心指导哲学转向**“尽可能不让用户操心底层调优”**（[00:48:40–00:49:25](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=2920)）。

#### 杀手锏 ①：独立 GCC 编译服务与两级全网缓存

Redshift 同时采用**推送式向量化 + C++ 转译代码生成（GCC）+ 预编译原语**，并兼顾排序归并连接与哈希连接。现场调 GCC 编译耗时数百毫秒至数秒，交互式报表难以承受；但 Amazon 工程论文揭示：**Redshift 全网约 96% 的查询连 SQL 模板带参数都完全重复**（定时报表与 Dashboard 反复刷新变化的底层数据）（[00:49:25–00:52:20](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=2965)）。

Redshift 据此打造了独立**分布式编译服务与两级缓存**：
1. **单客户本地缓存**：将计划拆成参数化片段，本地编译缓存命中率高达 **99.95%**。
2. **全网舰队缓存（Global Fleet Cache）**：本地未命中则查全 AWS Redshift 客户共享的全局缓存，仍可再命中 **87%–89%**。
3. **版本升级预编译**：内核发版前由后台 Worker 提前重编译高频模板，避免升级瞬间全网缓存击穿。

> [!warning] 安全疑问：跨客户共享编译机器码 `.so` 会泄露数据吗？
> 不会。全局缓存仅存去常量化后的算子执行逻辑（如两列 64 位整数做哈希连接并求第 3 列之和），不含业务表名与任何客户数据，跨租户复用每年可为 AWS 省下数百万美元编译算力。

#### 杀手锏 ②：硬件加速兴衰（AQUA → Nitro）

2021 年 Amazon 推出近存储硬件加速层 **AQUA（Advanced Query Accelerator）**——在计算节点与 S3 间插入配备自研 **FPGA 与 SSD 缓存**的专用集群，承担加解密、解压与 CPU 最厌恶的 `WHERE name LIKE '%abc%'` 模糊扫描，就近过滤后再回传精简结果（[00:52:20–00:54:55](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=3140)）。

![Amazon Redshift AQUA 硬件加速层与向 Nitro 演进](figures/P026/p026_redshift_aqua_hardware_accel.png)
[00:52:20–00:54:00](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=3140) 读图提示：`WHERE name LIKE '%abc%'` 下推至 AQUA 的 FPGA 与 SSD 缓存就近过滤；左下角标注了结局——**AQUA 已退役，改由计算节点侧 AWS Nitro 卡直接承担卸载**。

这一转向折射出清晰的工程经济学：独立维护夹在存算之间的专用 FPGA 集群，部署、容灾与演进成本高昂；随着网络带宽飙升与计算宿主机标配 **AWS Nitro** 卡增强，将卸载留在计算侧更具性价比与可维护性。

---

### 2.4 Yellowbrick（系统工程极限样本）：向操作系统宣战

在五大主流明星系统之外，Andy 专门留出近 8 分钟讲了一家极客气质拉满的商业分析引擎 **Yellowbrick**（2014 年创立，最初卖自带 FPGA 的专用一体机，2021 年全面转型 Kubernetes 云原生架构），并称其为“最彻底践行‘别信操作系统’信条的数据库工程范本”（[00:55:15–01:03:00](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=3315)）。

![Yellowbrick 整体系统架构图](figures/P026/p026_yellowbrick_architecture.png)
[00:57:30–00:59:10](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=3450) 读图提示：前端魔改 PostgreSQL 9.5 负责连接与事务入口，并内嵌一个行存缓冲（Row-Store）配合调度、编译、批量加载三大服务；后端由弹性 Worker 节点集群直接对接共享对象存储。

课堂上有同学敏锐提问：**既然 Yellowbrick 是分析型列存引擎，为什么前端节点上还要挂一个行存（Row-Store）？** Andy 给出直白解释（[00:58:18–00:59:10](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=3498)）：直接向对象存储里的不可变列存文件做零碎的 `INSERT/UPDATE` 代价极高，因此 Yellowbrick 借鉴 **LSM-Tree** 思路，把最新写入的零碎事务先快速追加到前端行存（类似 MemTable），再由后台定期合并压缩成列存块刷进对象存储，查询时透明合并新旧数据。

Yellowbrick 最令人叹为观止的是其三项“把操作系统踢出局”的底层绝活：

1. **瞄准 CPU L3 缓存驻留的混合执行与转译**：通过 C++ 整体代码转译，把流水线中间批次精确控制在 L3 缓存容量以内；并且不拘泥于纯列存，用 `Transpose` 算子在适当阶段于列存与行存间切换，减少频繁跨列随机访存。
2. **比 `libc malloc` 快 100 倍的自定义内存分配器**：启动时一次性通过**匿名 `mmap` + 大页内存（2MB/1GB Huge Pages）**向操作系统索要大片连续物理内存，并立即调用 **`mlock`** 钉死在内存里禁止 OS 换出到磁盘，随后按查询分配内存池（查询结束整池 O(1) 回收），全程无锁且 NUMA 感知。
   > [!warning] 课堂问答勘误：这和第 6 讲“不要用 `mmap`”矛盾吗？
   > 面对学生的追问（[01:00:14–01:01:10](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=3614)），Andy 立刻厘清边界：第 6 讲痛批的是**把磁盘文件 `mmap` 进虚拟地址空间**、把页面置换和缺页异常交给操作系统掌控（一旦缺页阻塞线程，数据库完全失去 I/O 调度权）；而 Yellowbrick 用的是**不绑定文件的匿名 `mmap` 配合 `mlock`**，本质上只是拿大页原始内存，绝不让操作系统插手磁盘换页。
3. **用户态驱动与 DPDK 可靠 UDP**：为了绕开 Linux 内核协议栈上下文切换与内存拷贝，Yellowbrick 团队自己写了用户态 NVMe 磁盘驱动和基于 **DPDK** 的用户态网卡驱动，在 UDP 之上自己实现可靠传输，每个 CPU 核用异步轮询直接跟对端节点通信。

那么如此大费周章绕开操作系统内核，在 TPC-DS 基准测试上究竟换来了多少收益？

![Yellowbrick DPDK 用户态网络对比标准 TCP 的 TPC-DS 耗时](figures/P026/p026_yellowbrick_dpdk_benchmark.png)
[01:01:20–01:02:50](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=3680) 读图提示：横轴为 2、3、4 节点规模，纵轴为 TPC-DS 总执行耗时（秒，越低越好）；DPDK 相比标准 TCP 分别从 `2430s → 1976s`（快 18.7%）、`1626s → 1358s`（快 16.5%）、`1222s → 995s`（快 18.6%）。

Andy 的点评一针见血：**稳定提速近 18%–19% 非常酷，但这并不是 10 倍的数量级跃迁；如果你今天创立一家新数据库公司，自己重写操作系统驱动和网络协议栈绝对不应该是优先事项。** 工程上必须掂量投入产出比。

---

### 2.5 Databricks Photon：逃离 JVM JIT 泥潭与湖仓一体交锋

#### 为什么 Spark 的王者最终用 C++ 重写了执行引擎？（[01:03:15–01:07:35](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=3795)）

Databricks 诞生于 UC Berkeley 的 Apache Spark 商业化团队，其核心运行时 Databricks Runtime（DBR）构建在 JVM 之上。过去 Spark SQL 依赖 **Whole-Stage Codegen**——在运行时把查询计划动态拼成 Java 源码再交给 JVM JIT 编译加速。

但到了 2022 年，Databricks 正式推出完全用 **C++ 重写的原生向量化引擎 Photon**，以单线程库的形式通过 **JNI（Java Native Interface）** 嵌入到每个 JVM Worker 进程里：当 Spark SQL 或 DataFrame 查询进入优化器后，凡是 Photon 支持的子树都会被路由到 C++ 侧以列存向量方式执行，仅在边界处与行存的 JVM 引擎做格式桥接。

一个极具教育意义的问题随之浮出水面：**既然 Spark 已经有了 JVM Whole-Stage Codegen（JIT），为什么 Databricks 宁可跨 JNI 也要推倒重来，转向 C++ 预编译向量化原语？** 课堂上 Andy 总结了 Databricks 工程师亲述的三条血泪教训（[01:04:55–01:07:10](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=3895)）：

1. **JVM 在巨型生成代码面前频频失常**：真实企业 SQL 动辄上百个列、数十层嵌套表达式，动态生成出来的 Java 字节码体量庞大，很容易撞破 JVM 方法体大小与 JIT 阈值，触发退化解释执行甚至诡异性能断崖。
2. **复合人才极度稀缺**：维护这套系统需要同时精通数据库查询引擎与 JVM 底层垃圾回收、JIT 编译器黑盒行为的工程师，招聘和培养成本高得惊人。
3. **可观测性灾难吞噬研发精力**：最致命的是，工程师发现自己**大部分工作时间并没有花在让引擎变快上，而是在拼命开发各种监控和诊断工具，只为搞清楚 JVM 在背后到底对生成的字节码做了什么**。

换成 C++ 向量化预编译原语后，内存布局完全可控、可以直接编写 SIMD 指令，且懂 C++ 性能优化的工程师基数大得多。值得注意的是，为了平滑嵌入既有的 Spark 执行框架，Photon 选择了**拉取式（Pull-Based）**向量化执行模型——这也是本讲介绍的几大现代 C++ 分析引擎中**唯一坚持 Pull-Based** 的特例。

> [!note] 延伸解释：Lakehouse（湖仓一体）如何与 Snowflake 正面交锋？
> 如果只看 C++ 向量化引擎，Photon 与 Snowflake 颇有几分神似，但两者的战略主战场在于**数据放在哪、归谁管**：
> - 传统云数仓（如早期 Snowflake）把数据以专有闭源格式锁在自有存储层里，BI SQL 很快，但做 Python 机器学习/深度学习特征工程时往往还得把数据导出来。
> - Databricks 力推的 **Lakehouse（湖仓一体）** 架构把数据以开放的 **Apache Parquet** 格式直接留在客户自己的 S3/ADLS 对象存储里，在其上叠加 **Delta Lake**（靠按序递增的 JSON 事务日志 `Delta Log` 在不可变 Parquet 文件上实现 ACID 事务、乐观并发、Schema 演化与 Time Travel），再配合 **Unity Catalog** 做跨表与 AI 模型的统一权限治理。这样同一份数据既能被 Photon 以数仓级速度跑 SQL，又能被 PyTorch/Spark 原生直读跑 AI 训练，避免了“数据湖 + 数仓”双份同步的割裂。

#### 杀手锏 ①：水平表达式融合（Horizontal Expression Fusion）

既然放弃了跨算子代码生成（垂直融合，如把 Scan 和 Filter 揉进同一个 `for` 循环，一旦慢了很难观测到底是 Scan 慢还是 Filter 慢），Photon 如何弥补多条件谓词的多次函数调用与中间掩码开销？

答案是利用云服务商手握全网海量 SQL 的观测优势，只做**水平表达式融合**——把同一条 `WHERE` 子句里高频成对出现的多个条件，合并成单个预编译原语（[01:07:35–01:08:30](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=4055)）：

![Databricks Photon 水平表达式融合示意](figures/P026/p026_photon_expression_fusion.png)
[01:07:35–01:08:30](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=4055) 读图提示：面对高频日期区间查询 `cdate >= '2024-01-01' AND cdate <= '2024-04-01'`，Photon 不再分两步调用 `>=` 和 `<=` 原语再做掩码合并，而是直接命中融合原语 `sel_between_dates(batch, low, high)`，一次扫完、零中间缓冲，同时保留了算子级清晰的耗时可观测性。

#### 杀手锏 ②：分区合并（Partition Coalescing）

还记得 BigQuery 的动态重分区吗？那是分区“太胖装不下”时往细里拆；而在 Spark/Databricks 生态中，用户或默认参数（例如著名的 `spark.sql.shuffle.partitions = 200`）常常导致 Shuffle 分区开得太多、过滤后每个小分区里只有几 KB 数据，结果几百个分布式 Task 光调度和网络握手开销就远大于计算本身（[01:08:30–01:09:35](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=4110)）。

Spark 自适应查询执行（AQE）与 Photon 的**分区合并（Partition Coalescing）**恰好执行相反操作：

![Spark 与 Photon 分区合并化解过细空转任务](figures/P026/p026_spark_partition_coalescing.png)
[01:08:30–01:09:35](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=4110) 读图提示：Shuffle 产出 5 个初始分区，其中 `#1、#3、#4` 实际数据量极小（柱状高度很低）；运行时调度器动态将这三个低负载分区合流为一个逻辑分区 `Partition #1` 交给单个 Worker 处理，大幅削减碎片任务调度开销。

---

### 2.6 DuckDB：进程内共享一切与 Scale-Up 对分布式过度设计的反击

#### 一记耳光：90% 以上的真实分析查询，真的需要分布式集群吗？（[01:09:45–01:12:30](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=4185)）

前面四个系统全在绞尽脑汁解决多机网络 Shuffle、跨机容错、弹性借调与硬件卸载，但 2019 年同样诞生于荷兰 CWI 实验室（Mark Raasveldt 与 Hannes Mühleisen 发起）的 **DuckDB** 却问出了一个让整个大数据行业如坐针毡的反问：**你们天天喊着分布式扩展（Scale-Out），到底有多少真实查询真的装不进一台现代单机？**

课堂上展示了一张来自 Fivetran CEO George Fraser 的重磅真实生产统计图——他分析了大量企业在 Amazon Redshift 和 Snowflake 上实际跑过的海量查询扫描量分布：

![Fivetran 生产负载统计：绝大多数 Redshift 与 Snowflake 查询扫描量低于 1 GB](figures/P026/p026_duckdb_fivetran_datasize.png)
[01:10:50–01:12:00](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=4250) 读图提示：横轴为对数刻度表示单条查询扫描的数据量（1 MB 至 1 TB+），纵轴为查询占比；无论 Redshift（浅蓝）还是 Snowflake（深蓝），峰值都密集落在 `16 MB – 512 MB` 区间，超过 `1 GB` 后急剧断崖下滑——这意味着绝大多数企业分析查询完全装得进一台普通笔记本甚至手机内存。

当单台现代云服务器轻轻松松配齐 192 核 CPU、数 TB 内存和数十 GB/s NVMe 带宽时，把几十 GB 甚至几百 MB 的数据强行塞进分布式集群，反而白白引入了序列化、网络 Shuffle、分布式协调和冷启动等待。这就是 **Scale-Up（单机纵向压榨）** 对盲目分布式设计的强力反击。

#### “分析领域的 SQLite”：零外部进程与零拷贝生态

DuckDB 定位极其清晰——**单机共享一切（Shared-Everything）、多线程、嵌入式进程内 OLAP 引擎**：
- **零外部进程与零三方依赖**：像 SQLite 一样以单个动态库直接嵌入到 Python、R、Java、C++ 或命令行进程内部，无需独立部署守护进程或集群；其纯自研 C++ 代码几乎不依赖外部第三方库，甚至能轻松编译成 **WebAssembly（Wasm）** 直接在浏览器里跑 SQL 分析。
- **零拷贝直连多源数据**：因为与宿主语言（如 Jupyter Notebook 里的 Python）同处一个进程地址空间，DuckDB 借助 **Apache Arrow** 内存列存格式，可以直接对 Pandas DataFrame、Polars 或 Arrow 表做**零拷贝（Zero-Copy）**双向读写；同时也能不经导入直接用 SQL 查询本地或 S3 上的 **Parquet、CSV、JSON 乃至 SQLite 数据库文件**，并支持自研单文件 PAX 列存持久化与完整 MVCC 事务。
- **极度友好的 SQL 人体工学**：兼容 PostgreSQL SQL 方言，并贴心加入了 `FROM tbl SELECT *`（先写表名方便自动补全）、`SELECT * EXCLUDE (col)` 等现代分析语法糖。

当然，Andy 也非常客观地划清了边界（[01:11:30–01:12:15](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=4290)）：**DuckDB 并不能完全取代 Snowflake 或 BigQuery**。当企业需要上百名分析师并发共享同一份受严格权限审计的企业级数仓、构建集中式 BI 报表体系时，云端托管数仓的协作与治理价值无可替代；但在数据科学探索、本地 ETL 清洗、嵌入式分析与中小规模统计上，DuckDB 应成为默认首选。

#### 杀手锏 ①：2021 年 Pull → Push 重构（PR #2393）与 Morsel 调度

DuckDB 最初也像传统教科书一样采用容易实现的 **Pull-Based（火山拉取）** 执行模型。但到了 2021 年，联合创始人 Mark Raasveldt 发起了一场伤筋动骨的架构重构（著名的 **PR #2393**），把整个引擎改写成了源于德国数据库学派（HyPer / Umbra）的 **Push-Based + Morsel-Driven 并行调度**（[01:12:30–01:13:50](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=4350)）。

为什么非改不可？看一个极具代表性的故障场景：当 DuckDB 在本地查询远端 AWS S3 上的 Parquet 文件时，最底层的 `TableScan` 算子随时可能因为网络延迟发生 I/O 阻塞。
- **在旧的 Pull 模型下**：控制流深埋在 `Agg::GetNext() → Filter::GetNext() → TableScan::GetNext()` 的多层 C++ 函数调用栈里。一旦叶子算子卡在 S3 网络等待上，整个工作线程连同这条深层调用栈一起被锁死，很难优雅地把线程让出来去执行其他流水线任务，多核负载均衡也处处掣肘。
- **在新的 Push + Morsel 模型下**：执行计划被切分为以物化边界分隔的多条管道（Pipeline），**中央任务调度器**拥有全局视角，把大表切成细粒度数据块（Morsel）按需派发给工作线程沿管道推送处理。一旦某个任务因 S3 读盘需要等待，调度器立刻挂起该任务状态，工作线程零浪费地无缝切去处理另一个就绪的 Morsel。

#### 杀手锏 ②：兼容 Velox 的统一压缩向量格式（免解压 + 防原语爆炸）

在列存引擎中，如果把磁盘上的 RLE、字典压缩数据一读进内存就全部解压成普通数组，不仅浪费内存带宽，还会把 L1/L2 CPU 缓存瞬间撑爆。DuckDB 在算子之间传递中间结果时，支持四种轻量级压缩向量表示（与 Meta 开源的 Velox 向量格式兼容）（[01:13:50–01:15:40](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=4430)）：
1. **Flat（扁平数组）**：未压缩的连续内存数组，通用兜底格式。
2. **Constant（常量向量，类 RLE）**：整批所有行值都相同（如 `WHERE country = 'US'` 过滤后的 `country` 列或字面量常量），物理上只存 **1 个标量**。
3. **Dictionary（字典向量）**：物理上存一个去重字典外加一个紧凑下标数组（SelectionVector），过滤后只需改下标映射，无需搬运沉重的字符串本身。
4. **Sequence（等差序列，类 Delta）**：物理上只存基值 `Base` 和步长 `Increment`，极度契合自增主键或行号列。

下图把 DuckDB 的这两大核心机制（Pull→Push 重构与四种压缩向量）合绘在一张双面板图解中，便于对照理解：

![DuckDB Pull转Push重构与四种中间压缩向量格式](figures/P026/p026_duckdb_pull_vs_push_vectors.svg)
[01:12:30–01:15:40](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=4350) 读图提示（据课堂例子重绘）：左图对照 Pull 调用栈被 S3 阻塞与 Push 中央调度器弹性切核的差异；右图给出 Flat、Constant、Dictionary、Sequence 四种编码的物理存储与逻辑还原方式。

但支持四种向量编码立刻引出一个棘手的工程隐患：**如果一个二元算子（比如 `A + B` 或 `A = B`）的两个输入分别可能是 4 种编码中的任意一种，岂不是要为每一种运算符编写 $4 \times 4 = 16$ 套（若扩展到更多编码则是 $N^2$ 套）预编译原语？** 代码库会瞬间陷入组合爆炸！

DuckDB 的解法极其优雅——定义一套**统一向量视图（Unified Vector Format）**，让 `Flat`、`Constant`、`Dictionary` 在上层算子眼里全都表现为同一个三元组结构：`{SelectionVector, Data, ValidityMask}`：

![DuckDB 统一向量格式将多种编码归一化为同一访问接口](figures/P026/p026_duckdb_unified_vector_format.png)
[01:14:20–01:15:40](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=4460) 读图提示：观察底部三列如何把不同编码统一为 `Data[SelectionVector[i]]` 访问——`Flat` 的选择向量是 `[0,1,2,3,4]`，`Constant` 的选择向量全指向 `[0,0,0,0,0]`，`Dictionary` 的选择向量则是编码下标 `[0,1,0,0,1]`；只需极少量特化快速路径搭配这一套统一兜底路径，就能彻底避免原语组合爆炸。

> [!warning] 原片勘误提示
> 细读上图右侧 `Dictionary` 列下方 `Data` 框可见原片幻灯片有一处微小印刷笔误：上方逻辑值与字典均写为字母 `a, b`，而下方 `Data` 框错印成了 `1, 2`（正确内容应与上方一致，为 `a, b`，已在前一张重绘矢量图中修正）。

---

### 2.7 课堂彩蛋：TabDB（[01:15:45–01:19:00](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=4545)）

在严肃的工业界巡礼之后，Andy 分享了一个充满极客幽默的收官彩蛋——**TabDB**（2019 年）：作者用 Emscripten 把 SQLite 编译成 JavaScript，然后把数据库的存储页面切碎、编码塞进浏览器顶部一个个打开的**标签页标题（Tab Titles）**里！你每插几条记录，浏览器就多弹出几个标签页，关掉标签页就等于“拔掉一块硬盘”。虽然纯属玩笑，但它恰恰以最荒诞的方式呼应了本课第一讲的核心思想：**只要能提供按页读写的寻址抽象，数据库引擎根本不在乎底层介质是 SSD、S3 对象存储，还是浏览器标签页。**

---

## 三、五大工业级分析引擎 + Yellowbrick 核心架构决策总对照

为了方便你在架构评审、面试与技术选型时快速横向反查，下表将全讲剖析的六个系统拉齐到统一维度（表中“课堂明确讲授”与“补充背景”已与前文保持一致）：

| 对比维度 | Google BigQuery | Snowflake | Amazon Redshift | Databricks Photon | DuckDB | Yellowbrick |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **系统定位** | 全托管 Serverless 多租户云数仓 | 云原生存算分离企业数仓标杆 | AWS 托管企业数仓（ParAccel 演进） | 湖仓一体（Lakehouse）原生加速引擎 | 嵌入式进程内单机分析引擎（OLAP 版 SQLite） | 极致硬件压榨型云原生分析库 |
| **存算形态** | Shared-Disk（Colossus）+ 多租户 Slots 池 | 三层存算分离（FoundationDB 元数据 + 弹性 VW + 对象存储） | 从 Shared-Nothing 切片演进至 RA3 S3 托管存储 / Serverless | Shared-Disk（客户自有对象存储 + Spark 集群） | **Shared-Everything**（单机多线程进程内） | Shared-Disk（K8s 计算节点 + 对象存储） |
| **执行模型与方向** | 向量化 + 显式阶段间 Shuffle | **Push-Based** 向量化（流水线） | **Push-Based** 向量化 | **Pull-Based** 向量化（JNI 嵌入 JVM） | **Push-Based** 向量化 + Morsel 调度（2021 重构） | **Push-Based** 混合行列向量化（目标 L3 驻留） |
| **代码特化策略** | 向量化执行内核 | C++ 模板预编译原语（LLVM 仅做序列化） | **C++ 转译（GCC）+ 预编译原语**兼备 | C++ 预编译原语（放弃 JVM Whole-Stage JIT） | C++ 预编译原语 + 统一压缩向量视图 | C++ 整体代码转译编译 |
| **缓存 / 加速层** | 独立内存 Shuffle 层（专有硬件/Jupiter 网络） | 激进本地 EC2 SSD 缓存（一致性哈希）+ **无缓冲池** | 两级编译缓存（99.95% 本地 + 87–89% 全网）+ AQUA→Nitro | 本地缓存 + Delta Cache | 宿主内存零拷贝（Apache Arrow） | 无锁大页 `mmap+mlock` 分配器 + 用户态 NVMe/DPDK 驱动 |
| **存储与开放性** | Capacitor PAX 列存（闭源托管） | 不可变 PAX 微分区（闭源托管，支持零拷贝克隆/Time Travel） | PAX 列存 + Zone Maps / SortKey（闭源托管） | **开放 Parquet + Delta Lake 事务日志** + Unity Catalog | 自研单文件 PAX + **直读 Parquet/CSV/SQLite/S3** | 前端 LSM 行存缓冲 + 后端对象存储列存 |
| **连接与索引** | **仅 Hash Join**；仅倒排 Search 索引 | Hash Join 等 | Sort-Merge + Hash Join | Sort-Merge + Hash Join（Broadcast/Shuffle） | Sort-Merge + Hash Join | Hash Join 等 |
| **独家工程杀手锏** | 内存 Shuffle 容错与动态扩缩；`hash2` 动态重分区 | 自适应聚合下推 `AggChild`；Flexible Compute 借调空闲节点 | 全网跨租户编译舰队缓存；自动化运维减负 | 水平表达式融合（如 `sel_between_dates`）；分区合并 | Pull→Push 化解 S3 阻塞；4 种免解压统一向量；可编 Wasm | 绕过 OS 内核的极致系统工程（DPDK 提速 ~18%） |
| **最适配场景与代价** | 海量不可预测即席扫描、免运维多租户；缺点是强绑定 GCP、按扫描/槽位计费 | 多团队共享 BI 报表、数据治理、零拷贝开发测试；缺点是纯流水线宕机整句重跑 | 重度 AWS 生态与高重复固定报表；缺点是历史包袱较重 | SQL 分析与 Python AI/ML 共享同一开放数据湖；缺点是仍需维护 JVM/Spark 体系 | < 1 GB～百 GB 级单机分析、数据科学、边缘/浏览器嵌入；不主打百人并发共享数仓治理 | 对延迟极度敏感的重负载专有场景；自研驱动工程维护成本高 |

---

## 四、Andy Pavlo 全课收官忠告与课堂问答

课程最后六分钟（[01:19:10–01:25:50](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=4750)）没有新的公式或架构图，却是整门课最容易在职场里救你一命的工程建议。下面如实保留讲者本人的核心立场，与前文补充分析清晰区分：

### 4.1 讲者收官核心立场（[01:19:10–01:21:05](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=4750)）

1. **数据库贯穿计算机科学的每一个角落**：从 CPU 缓存行、SIMD、操作系统虚拟内存、并发锁、磁盘/网络协议栈到编译器与分布式共识，一门导论课仅仅揭开了冰山一角。
2. **即便不做数据库内核，学懂原理也能让你看清“是在顺着还是逆着它干活”**：将来无论你是做后端、AI 基础设施还是数据工程，一定会遇到同事抱怨“这条查询太慢了，这数据库太垃圾”。学完这门课，你就能打开执行计划，判断究竟是自己写出了让优化器失效、让缓存击穿、让锁冲突爆炸的反模式，还是确实触碰了当前引擎的架构边界。
3. **铁律：拒绝过早优化（Avoid Premature Optimization）**：
   - Andy 给所有准备做新项目或创业的同学留下一条极简选型清单：**需要事务型数据库，第一选择直接上 PostgreSQL；需要做数据分析，第二选择直接上 DuckDB。仅靠这两个系统，就足以把你带完 99% 的路程。**
   - 千万不要在产品连用户都还没有时，就幻想“以后我的数据会超级大”而一上来硬上 Snowflake 或复杂的分布式数仓。等到 PostgreSQL 或 DuckDB 真的开始扛不住业务体量时，你多半早就赚到足够多的钱，再请团队从容迁移到大规模分布式系统也不迟。

### 4.2 现场高价值问答实录精要（[01:21:10–01:25:50](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=4870)）

- **问答 ①：用 PostgreSQL 跑生产业务时，备份与高可用怎么选？托管还是自建？**（[01:21:10–01:23:10](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=4870)）
  - Andy 以自己维护的数据库百科网站 `dbdb.io` 为例：对于数据量与变更频次温和的站点，每天一次定时逻辑/增量备份到外部存储已经足够；若需要高可用容灾，加一台热备副本（Standby Replica）即可。
  - 更务实的工程分工是：**除非数据库运维本身就是你公司的核心竞争力，否则创业团队应当直接把备份、主从切换、升级交给托管云服务（如 AWS RDS，或小项目直接用 Neon 的免费档位）**，省下宝贵的工程师时间去打磨产品本身。
- **问答 ②：如何看待 DuckDB 的商业化云端延伸 MotherDuck？DuckDB 会变成“下一个 Snowflake”吗？**（[01:23:15–01:25:50](https://www.bilibili.com/video/BV169QhYZEhn/?p=26&t=4995)）
  - **MotherDuck** 由曾主导 BigQuery 十年建设的核心负责人（注：即撰写名文《Big Data is Dead》的 Jordan Tigani）创立。其核心卖点是**混合双执行（Dual Execution）**：当你在笔记本上用 DuckDB 写一条 SQL，同时关联本地 CSV 与云端 S3 上的大表时，与其把 S3 里的海量数据全拖到本地网卡，不如把涉及云端文件的子树自动卸载给云上的 MotherDuck 实例就近算完，再把精简结果拉回本地与本地表做 Join。
  - 针对风投机构曾问过 Andy “DuckDB 团队能否把 DuckDB 改成分布式集群，做成下一个 Snowflake”的问题，Andy 明确指出：**把单机共享一切引擎硬改造成多机分布式数仓是一场彻底的大重写**，DuckDB 创始团队（Mark 与 Hannes）清醒地拒绝了这条路线，专注把单机分析做到极致。

---

## 五、跨全课架构选型自测与参考解答

### 自测

1. **【微架构反转】** 扫描 10 亿行列存订单表执行 `WHERE status = 'FRAUD'`（命中率仅 `0.05%`、随机分布，命中后需拷贝 8 列明细至行存缓冲区）。若将循环一律改为无分支实现，吞吐量可能变快还是变慢？若条件换为 `WHERE amount > 100`（命中率 `48%`）且只输出 4 字节偏移，结论如何反转？
2. **【云数仓容错与弹性】** 一条需跑 25 分钟的四表连接查询在云端 Spot 抢占节点上执行到第 20 分钟时，有 1 台计算节点意外重启。分别说明该查询在 **BigQuery** 与 **Snowflake** 中的命运，并解释为何二者分别演化出动态重分区与 Flexible Compute。
3. **【执行方向与原语爆炸】**
   - （a）同为 C++ 预编译向量化引擎，为何 **Photon** 保留 Pull-Based，而 **DuckDB** 在 2021 年大改架构转向 Push-Based？
   - （b）若引擎支持 `Flat`、`Constant`、`Dictionary`、`Sequence` 4 种中间编码且不引入统一向量格式，仅实现 10 种二元运算 × 6 种数值类型的全配对需要维护多少个内核？引入统一向量视图后如何化解？
4. **【真实团队选型】** 某 40 人 SaaS 团队日增日志 `2 GB`，一年历史 Parquet 共 `400 GB` 存于 S3；25 名运营每天早高峰并发刷 15 张固定 BI 看板，3 名数据科学家在笔记本做特征探索。结合本讲系统边界给出避免过度设计的组合方案，并指出最易踩的坑。

---

### 参考解答

1. **解答与易错点**：
   - **`0.05%` 命中率 + 8 列拷贝：改无分支反而大概率变慢。** 命中率极低时分支预测器常猜“不命中”，准确率达 `99.95%`，几乎无流水线冲刷；而无分支版被迫对 10 亿行全部执行 8 列无条件拷贝，写内存流量放大近 2000 倍。
   - **`48%` 命中率 + 4 字节偏移：无分支 / SIMD 压缩大幅胜出。** 接近 50% 最差熵点时分支版频繁冲刷流水线（~12 周期/元组），而只写 4 字节偏移或 SIMD 位掩码紧缩的写入代价极低，耗时稳定在 2–3 周期/元组。
   - **易错点**：脱离选择率与写入代价盲背“无分支更快”。检查时应同时确认选择率是否落入 10%–90% 且无条件写入是否足够轻。

2. **解答与易错点**：
   - **BigQuery**：阶段间由**独立内存 Shuffle 层**做物化检查点，前 20 分钟已完成阶段的成果完整留存；调度器只需杀掉失联分片并在健康 Slot 重跑即可无缝续接。也因 Shuffle 层掌握实时分区水位，Coordinator 才能按需下发 `hash2` 做**动态重分区**化解倾斜。
   - **Snowflake**：节点间端到端流水线无阶段检查点，不支持部分重试，第 20 分钟单机宕机将导致**整条查询从零重跑**。而其以不可变对象存储为核心，故通过 **Flexible Compute** 把借调节点算出的局部结果物化成对象存储临时表，再用 `TableScan + UnionAll` 复用现有协议合流。
   - **易错点**：把流水线默认视作绝对优于阶段物化；在长耗时、多租户且存在节点抢占的大规模作业中，显式检查点的容错与扩缩价值往往高于物化开销。

3. **解答与易错点**：
   - **（a）Pull vs Push**：**Photon** 通过 JNI 嵌入 JVM Spark，任务并发与调度已由外层 Spark 接管，保留 Pull-Based 最便于桥接既有生态；**DuckDB** 独立负责单机多核调度，当叶子算子读 S3 阻塞时，Pull 会把线程连同深层调用栈锁死，改造成 **Push + Morsel 中央调度**后遇 I/O 阻塞可立即挂起并切核。
   - **（b）原语组合爆炸**：无统一视图需覆盖 $4 \times 4 = 16$ 种编码配对，共 $10 \times 6 \times 16 = 960$ 个内核（8 种编码将暴涨至 $10 \times 6 \times 64 = 3840$ 个）。引入 **Unified Vector Format**（`{SelectionVector, Data, ValidityMask}`）后，每种“运算 × 类型”只需 **1 个通用兜底内核**（$10 \times 6 = 60$ 个），再辅以少量 `Flat × Flat`、`Flat × Constant` 快速路径即可。

4. **解答与易错点**：
   - **务实组合方案**：① **3 名数据科学家**直接用本地 **DuckDB** 直读 S3 Parquet（分区裁剪后实际扫描常在百 MB 至数十 GB），零拷贝 Arrow 接入 Python/Jupyter，近零成本；② **25 人早高峰固定 BI 看板**需并发共享与权限治理，但 400 GB 规模不大且 SQL 高度重复，既可用 DuckDB 每日定时产出汇总宽表写入现有 **PostgreSQL/RDS** 承载高并发看板，也可在即席下钻增多时启用按需启停的轻量云数仓（Snowflake X-Small / BigQuery 按量 / MotherDuck）。
   - **最易踩坑**：一见“400 GB 历史数据”就急着采购常驻大集群 Spark/Databricks 或重型数仓——列存经分区裁剪后单次查询往往不足 1 GB（呼应 Fivetran 实测），过早分布化只会徒增运维与账单。
