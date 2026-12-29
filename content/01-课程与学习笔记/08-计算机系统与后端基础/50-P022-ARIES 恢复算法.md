# P022 ARIES 恢复算法 · CMU 15-445 第 21 讲

[上一讲：P021 数据库日志](P021-数据库日志.md) · [课程目录](课程目录.md) · [下一讲：P023 分布式数据库架构](P023-分布式数据库架构.md) · [B 站原片 P22](https://www.bilibili.com/video/BV169QhYZEhn/?p=22) · [CMU 官方课件 PDF](https://15445.courses.cs.cmu.edu/fall2024/slides/21-recovery.pdf)

- **原片标题**：【英文原声 · CMU15-445精翻】《数据库系统导论》2024 p22 #21 - Database Recovery with ARIES
- **视频来源**：[B 站 BV169QhYZEhn (P22)](https://www.bilibili.com/video/BV169QhYZEhn/?p=22)
- **原片时长**：`01:12:54`（4374.8 秒）
- **核对依据**：原片高清 CMU 幻灯片与内嵌双语硬字幕逐节视觉核验，关键问答与推导段落定向核听原声
- **整理日期**：2026-12-29
- **配图目录**：`figures/P022/`

![原视频封面](figures/P022/p022_cover.jpg)

---

## 导读：STEAL + NO-FORCE 留下的三个硬骨头

在[上一讲：P021 数据库日志](P021-数据库日志.md)中，为了把正常执行时的磁盘 I/O 吞吐量压榨到极致，数据库系统选择了 **STEAL + NO-FORCE** 缓冲池策略配合 **预写日志（Write-Ahead Logging, WAL）**：

- **STEAL（可窃取）**：缓冲池内存吃紧时，允许把尚未提交的活跃事务改脏的数据页提前刷回磁盘；
- **NO-FORCE（非强制）**：事务提交时，无需把该事务修改过的所有散落数据页立刻刷盘，只需把紧凑的顺序 WAL 日志刷到磁盘即可向客户端返回成功。

这套组合虽然让平时跑得飞快，却在系统突然断电崩溃时把三道极难的工程难题甩给了崩溃恢复子系统（[00:02:10–00:04:15](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=130)）：

1. **检查点如何做到不阻塞业务？** 上一讲介绍的朴素检查点（Non-Fuzzy Checkpoint）要求冻结所有新事务、苦等活跃事务全部提交或中止，再把所有脏页刷盘。在每秒上万 TPS 的在线系统里，这种全局停顿（Stop-the-World）完全不可接受。
2. **重启后到底要从哪一条日志开始重做、哪些事务必须撤销？** 在 STEAL + NO-FORCE 下，磁盘上的数据页可能是“穿越时空的大杂烩”——既有已提交事务尚未落盘的缺失修改，又有未提交事务被提前刷盘的脏修改。如果从创世第一条日志重新回放，恢复时间会无限膨胀；如果回溯得不够远，已提交的数据就会永久丢失。
3. **如果恢复跑到一半再次断电崩溃怎么办？** 崩溃往往不是孤立事件（例如机房供电波动、Bug 触发反复宕机）。若数据库正在执行 Undo 回滚中途再次掉电，重启后如何避免对同一条日志反复执行 Undo，或者把已经撤销过的数据改乱？

本讲的主题——**ARIES（Algorithms for Recovery and Isolation Exploiting Semantics）**，正是 C. Mohan 等人在 20 世纪 90 年代初为 IBM DB2 提出的工业界终极标准答案（1992 年发表于 ACM TODS）。几乎所有现代主流关系型数据库（PostgreSQL、MySQL InnoDB、Oracle、SQL Server 等）的恢复引擎，即使细节各有变体，其核心思想均脱胎于 ARIES。

> [!note] 本讲先修知识与最短补齐
> 阅读本讲前只需掌握两个前置概念，无需回看前序视频：
> 1. **两阶段锁（Strong Strict 2PL）**：事务读写数据前必须先获取对应共享锁/排他锁，且所有锁都持有到事务提交（`COMMIT`）或中止（`ABORT`）后才统一释放。它保证同一时刻绝不会有两个活跃事务同时修改同一条记录，且不会出现脏读导致的级联回滚。
> 2. **WAL 的生理日志（Physiological Logging）**：每条更新日志同时记录修改目标（页号与槽位/对象）、修改前镜像（Before Image，用于 Undo）和修改后镜像（After Image，用于 Redo）。

---

## 一、ARIES 的三大黄金法则与课堂边界假设

ARIES 之所以能同时解决上述三道难题，全靠三条环环相扣的设计铁律（[00:04:20–00:08:05](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=260)）：

> [!important] ARIES 三大核心思想（Main Ideas）
> 1. **Write-Ahead Logging（预写日志）**：任何数据页写入磁盘之前，覆盖该页最新修改的 WAL 日志必须先安全落盘；缓冲池配合 **STEAL + NO-FORCE** 策略。
> 2. **Repeating History During Redo（重做阶段忠实重演历史）**：重启恢复时，先不问事务最终是赢家（已提交）还是败者（未提交），把崩溃前所有尚未落盘的修改动作——**连同未提交事务以及已中止事务的修改**——原封不动地重演一遍，把数据库精确还原到**崩溃发生的那一瞬间**。
> 3. **Logging Changes During Undo（撤销阶段也把撤销动作记入日志）**：执行回滚时，把每一次撤销本身作为一条特殊日志——**补偿日志记录（Compensation Log Record, CLR）**——追加写入 WAL，从而保证即使恢复中途再次断电，也不会重复撤销已经回滚过的步骤。

### 为什么连“注定要回滚的败者事务”也要在 Redo 阶段先重做？

这是初学者最容易卡壳的地方：既然 `T2` 在崩溃前没提交，等会儿 Undo 阶段反正要把它的修改擦掉，为什么不在 Redo 阶段直接跳过它、省点磁盘 I/O？

核心原因在于**物理页结构的字节级一致性与幂等性**（补充解释，呼应课堂 [00:05:30–00:06:50](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=330) 的思路）：
- 在真实的数据库存储引擎中，日志往往是**生理日志（Physiological Logging）**——定位到具体物理页（`PageId`），在页内执行逻辑操作（例如向 Slotted Page 的槽位插入变长元组、触发页内紧凑重排，或 B+ 树分裂）。
- 假设事务 `T2`（未提交）在页 `P5` 上插入了一条记录并导致页内偏移重排，随后事务 `T1`（已提交）在同一页 `P5` 的相邻位置写入了新数据。如果 Redo 阶段贸然跳过 `T2` 的修改，直接对 `P5` 应用 `T1` 的生理日志，页内偏移和校验状态就会完全错位，连 `T1` 的 Redo 都无法正确执行。
- 先把所有操作按 LSN 顺序原样重演到崩溃瞬间的精确状态，再按照严格的逆序逐条执行逻辑/生理撤销，整个恢复状态机瞬间变得极度简洁、正交、可证明正确。

### 课堂简化假设与真实系统的对照

为了聚焦恢复状态机的核心逻辑，本讲明确了 4 条教学简化假设（[00:15:00–00:16:30](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=900)）：

1. **所有日志记录装得进单个数据页内**（不讨论跨多页的大对象更新）；
2. **磁盘页写入是原子的**（暂不处理撕裂写 Torn Page，工程上可通过 PostgreSQL 的 Full Page Writes 或 InnoDB 的 Doublewrite Buffer 解决）；
3. **单版本元组（Single-Version Tuples）+ 强严格两阶段锁（Strong Strict 2PL）**（不涉及 MVCC 多版本链的特殊清理逻辑）；
4. **缓冲池采用 STEAL + NO-FORCE 配合 WAL**。

---

## 二、核心元数据与 LSN 序列号体系

为了在易失内存和持久化磁盘之间建立一把精准的“物理时间标尺”，ARIES 为每一条 WAL 日志分配一个全局唯一且严格单调递增的整数——**日志序列号（Log Sequence Number, LSN）**（[00:08:30–00:14:30](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=510)）。

全讲围绕 **5+1 个核心 LSN 变量与两张内存状态表（ATT、DPT）** 运转。任何一个名字混在一起，后面的三阶段恢复都会彻底混乱。先看全景联动架构图，再对照原片总表逐一拆解。

![ARIES 五大 LSN 与内存磁盘数据结构全景联动图](figures/P022/p022_lsn_architecture.svg)
[00:08:30–00:14:30](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=510) 补充示意：对照左栏易失内存（WAL Tail、`flushedLSN`、Buffer Pool `pageLSN`、ATT `lastLSN`、DPT `recLSN`）与右栏持久化磁盘（WAL `prevLSN`/`undoNextLSN`、磁盘页 `pageLSN`、`MasterRecord`），中间红色虚线标出 WAL 刷盘门控条件 `pageLSN <= flushedLSN`。

![原片 Slide 10：五大核心 LSN 定义与位置总表](figures/P022/p022_lsn_table.png)
[00:11:30–00:12:45](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=690) 读图提示：逐行区分 `flushedLSN`、`pageLSN`、`recLSN`、`lastLSN` 与 `MasterRecord` 的存储介质和定义，特别注意 `pageLSN`（最新修改）与 `recLSN`（最早变脏）在时间方向上恰好相反。

### 五大 LSN 与 `prevLSN` 术语速查表

| 术语 | 存储位置 | 精确语义（首次用它解决的问题） | 极易混淆对象 |
| :--- | :--- | :--- | :--- |
| **`flushedLSN`** | 内存（全局单值） | 截至目前已经安全刷入持久化磁盘的 WAL 最大 LSN；用来守卫 WAL 刷盘铁律 | `pageLSN`（属于单个页面，而非全局日志尾） |
| **`pageLSN`** | 每个数据页的页头（内存与磁盘同步携带） | **最新一次**修改该页的那条日志的 LSN；既用于刷盘前门控检查，也用于 Redo 阶段判重跳过 | `recLSN`（记录的是**最早**而非最新） |
| **`recLSN`** | 内存 **脏页表（DPT）**（恢复期间重建） | 该页自上次刷回磁盘之后，**最早**使它变脏的那条日志 LSN；决定 Redo 阶段最早需要回溯到哪里 | `pageLSN`（每次修改都会更新 `pageLSN`，但不会改动已存在的 `recLSN`） |
| **`lastLSN`** | 内存 **活跃事务表（ATT）**（恢复期间重建） | 某个活跃事务 $T_i$ 写出的**最新一条**日志 LSN；作为 Undo 回滚该事务的入口指针 | `prevLSN`（`lastLSN` 存在内存表里指向链表头，`prevLSN` 写在日志记录里串起链表节点） |
| **`prevLSN`** | 每条 WAL 日志记录内部字段 | 指向**同一事务**的上一条日志 LSN（首条日志为 `nil`）；串起单事务逆序链表 | `undoNextLSN`（仅存在于 CLR 中，专门用于跳过已撤销日志） |
| **`MasterRecord`** | 磁盘固定已知位置 | 最近一次**已完成**的模糊检查点中 `<CHECKPOINT-BEGIN>` 的 LSN；重启恢复的绝对起点 | 误以为指向 `<CHECKPOINT-END>`（第四节将严密反证为何必指 `BEGIN`） |

### WAL 刷盘铁律：为什么必须满足 `pageLSN <= flushedLSN`？

把脏页 $x$ 从缓冲池刷回磁盘（无论是因为后台刷盘线程定期落盘，还是因为缓冲池满触发页面淘汰 Eviction）之前，存储引擎必须检查如下不等式（[00:10:00–00:14:25](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=600)）：

$$\text{pageLSN}_x \le \text{flushedLSN}$$

其中：
- $\text{pageLSN}_x$：待刷盘数据页 $x$ 页头记录的最新修改 LSN（无量纲单调整数）；
- $\text{flushedLSN}$：当前已安全持久化到磁盘的 WAL 最大 LSN（无量纲单调整数）。

![原片 Slide 11：缓冲池淘汰页面触发 WAL 门控拦截](figures/P022/p022_wal_eviction_rule.png)
[00:13:00–00:14:25](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=780) 读图提示：观察内存中脏页的 `pageLSN` 指向尚未落盘的 `LSN 019`（仍在 WAL Tail 缓冲区中），而磁盘 WAL 仅刷到 `LSN 016`（即 `flushedLSN = 016`）；因为 `019 > 016`，缓冲池管理器禁止立刻淘汰并写回该页。

沿图中数据走一遍反例就能立刻看清这条铁律的分量：
- 事务 `T5` 修改了页面里的 `A`（`LSN 018`）和 `B`（`LSN 019`），该脏页的 `pageLSN` 推进到 `019`，但这两条日志还躺在内存的 WAL Tail 缓冲区里，磁盘上的 WAL 只落盘到 `016`（`flushedLSN = 016`）。
- 此时若缓冲池管理器无视 `019 > 016` 的红灯，强行把这页刷回磁盘，紧接着系统在 `T5` 提交前断电：重启后磁盘页里已经带着未提交的 `A=8, B=1`，而磁盘 WAL 里根本没有 `018` 和 `019` 的修改前镜像（Before Image）！数据库彻底丧失了撤销 `T5` 的依据，原子性永久破产。
- 正确做法：当发现 `pageLSN > flushedLSN` 时，缓冲池要么**主动触发日志管理器把 WAL Tail 至少刷盘到 `019`**（令 `flushedLSN >= 019` 后再刷页），要么跳过这页去淘汰另一个已经满足 `pageLSN <= flushedLSN` 的页面。

---

## 三、正常提交、中止与补偿日志记录（CLR）

在进入崩溃恢复之前，必须先看清正常运行时事务的提交（Commit）与主动回滚（Abort）是如何操作 WAL 和 LSN 的（[00:16:30–00:29:20](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=990)）。因为 ARIES 的一大精髓在于：**正常中止与崩溃撤销共用同一套 CLR 日志机制**。

### 3.1 正常提交：`COMMIT` 与 `TXN-END` 为何拆成两条日志？

当事务 `T4` 决定提交时，DBMS 依次执行两步日志写入（[00:17:00–00:18:45](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=1020)）：

1. 向 WAL 追加 `<T4 COMMIT>`，并**同步强制将 WAL 刷盘直至覆盖该 `COMMIT` 记录**（`flushedLSN` 推进到 `COMMIT` 的 LSN）。只要这条日志安全落盘，事务的持久性（Durability）即刻生效，DBMS 就可以释放锁并向客户端返回“提交成功”。
2. 紧接着，DBMS 在内存清理完该事务的内部簿记信息（如从活跃事务表 ATT 移除）后，向 WAL 追加一条 `<T4 TXN-END>` 记录。

> [!warning] 易错点：`TXN-END` 需要同步强制刷盘吗？
> **不需要！** `TXN-END` 仅仅是一条内部簿记标记（Bookkeeping Record），用来告诉未来的崩溃恢复程序“该事务的所有收尾工作已彻底完成，不必再追踪它”。它只需留在内存 WAL 缓冲区里，搭下一次批量刷盘（Group Commit）的顺风车即可；即便在 `<COMMIT>` 落盘后、`<TXN-END>` 落盘前断电，重启后恢复算法也能根据已落盘的 `<COMMIT>` 知道它是赢家事务，并在 Redo 阶段结束时帮它补写一条 `<TXN-END>`。

### 3.2 正常中止与补偿日志记录（CLR）

如果事务运行到一半选择主动 `ABORT`（或因死锁被系统选中牺牲），DBMS 必须把该事务之前做过的所有修改按**严格逆序**逐一还原。为了在满是其他并发事务交错日志的 WAL 里快速找回自己做过的每一件事，每条日志记录中都嵌入了 **`prevLSN`** 指针，将同一事务的日志串成一条单向逆序链表（[00:19:00–00:21:15](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=1140)）。

但仅仅沿 `prevLSN` 把页面改回旧值还不够——**如果正在回滚第 50 条修改时突然断电了怎么办？** 于是 ARIES 引入了 **CLR（Compensation Log Record，补偿日志记录）**（[00:21:30–00:29:20](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=1290)）：

- 每当撤销一条普通 `UPDATE` 日志 $R$ 时，DBMS 先把页面改回 $R$ 的 Before Image，并把页头 `pageLSN` 更新为新写出的 CLR 的 LSN；
- 同时向 WAL 追加一条 **CLR 记录**，它除了记录“撤销了哪条操作、把对象从什么值改回什么值”（用于日后 Redo 重演），还携带一个极其精妙的专属指针——**`undoNextLSN`**。

`undoNextLSN` 的赋值规则只有一句话：**它直接拷贝被撤销那条原始日志 $R$ 的 `prevLSN`**。

![原片 Slide 20：事务中止与 CLR-002 日志表完整示例](figures/P022/p022_clr_example.png)
[00:24:30–00:28:10](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=1470) 读图提示：跟踪事务 `T1` 的完整生命周期——`001 (BEGIN, prevLSN=nil)` → `002 (UPDATE A: 30->40, prevLSN=001)` → `011 (ABORT, prevLSN=002)` → 撤销 `002` 时写出 `026 (CLR-002, A: 40->30)`，其 `prevLSN=011`，而红色箭头指向的 `UndoNextLSN=001` 直接拷贝自 `002.prevLSN`，告诉恢复引擎“下一条待撤销的是 `001`，不要再碰 `002`”。

顺着这张表把边界条件看透（[00:25:00–00:29:15](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=1500)）：
1. **为什么 `026` 既有 `prevLSN=011` 又有 `UndoNextLSN=001`？**
   - `prevLSN=011` 维护的是事务 `T1` 物理写日志的连续历史链（`026 -> 011 -> 002 -> 001`）；
   - `UndoNextLSN=001` 维护的是**剩余待撤销链**！假如写完 `026` 后系统崩溃，重启时只要看到 `026` 是一条 CLR，就顺着 `UndoNextLSN=001` 跳过去，跳过已经撤销完毕的 `002`；看到 `001` 是 `BEGIN`（`prevLSN=nil`），就知道 `T1` 已经全部撤销完毕，写出 `<T1 TXN-END>` 即可。
2. **如果 `T1` 在 `ABORT` 前有两次更新（比如 `002` 改 `A`，`005` 改 `B`），会写出怎样的 CLR 链？**（补充展开，呼应课堂 [00:26:30–00:28:00](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=1590) 的学生问答）：
   - 先撤销最新的 `005`（`prevLSN=002`），写出 `CLR-005`，令 `CLR-005.undoNextLSN = 002`；
   - 再沿 `undoNextLSN` 找到 `002`（`prevLSN=001`），写出 `CLR-002`，令 `CLR-002.undoNextLSN = 001`；
   - 如此一条条把所有未撤销的更新串联消解，直到 `undoNextLSN` 遇到 `BEGIN` 或 `nil`，最后写一条 `<T1 TXN-END>`。

> [!important] CLR 的黄金铁律：只 Redo，绝不 Undo！
> 在整个 ARIES 生命周期里，**CLR 永远不需要、也绝对不能被 Undo**（`CLRs never need to be undone.`）。一旦一条 CLR 写入日志，它的作用就是把某个已经完成的撤销动作永久“锚定”在历史中；日后重启时 Redo 阶段会像重演普通更新一样重演 CLR（保证撤销成果不丢失），而 Undo 阶段遇到 CLR 时绝不会把撤销再“反撤销”回去，而是直接沿着它的 `undoNextLSN` 指针跃迁到更早的未撤销日志。

另外，正常中止写出 CLR 与 `TXN-END` 时，**是否需要强制等待 CLR 刷盘才能通知客户端中止完成？** 答案是**不需要**（[00:28:30–00:29:20](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=1710)）：如果 CLR 落盘前系统断电，由于没有 `COMMIT` 记录，重启后 ARIES 依然会把该事务判为未提交的败者事务并重新把它彻底回滚，对外语义完全一致！

---

## 四、模糊检查点（Fuzzy Checkpointing）：无停顿快照的秘密

理解了 LSN 和 CLR 之后，接下来解决开头抛出的第一道难题：怎样在不阻塞线上并发事务、甚至不强制刷脏页的前提下完成检查点，把崩溃后的日志扫描范围锁死在可控区间内？（[00:29:30–00:46:30](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=1770)）

### 4.1 从阻塞检查点到 Better Checkpoints：引入 ATT 与 DPT

在上一讲的朴素阻塞检查点（Non-Fuzzy Checkpoint）中，DBMS 必须暂停所有事务、等待活跃事务跑完并刷空脏页，吞吐量直接掉零。

迈向模糊检查点的第一级台阶是 **Better Checkpoints**（[00:31:30–00:37:10](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=1890)）：
- 仍然允许新事务进来读/写（只需要在拍快照的一瞬间短暂暂停新写事务启动），不再苦等旧活跃事务结束；
- 引入两张核心内存状态表，并在检查点时把它们的快照写入 WAL：
  1. **活跃事务表（Active Transaction Table, ATT）**：记录检查点时刻所有尚未写出 `TXN-END` 的事务，每行包含 `(TxnId, Status, lastLSN)`。状态 `Status` 在课程中有两种取值：`U`（Undo / 运行中或正在回滚，默认初始状态）与 `C`（Commit / 已看到提交记录但尚未写 `TXN-END`）；
  2. **脏页表（Dirty Page Table, DPT）**：记录当前在缓冲池中被修改过、但**不确定是否已刷回磁盘**的脏页，每行包含 `(PageId, recLSN)`，其中 `recLSN` 是该页自上次刷盘后**最早**变脏的 LSN。

课堂在 [00:34:00–00:37:10](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=2040) 用 `P11 / P22 / P33` 的例子指出了关键细节：
- 假设检查点拍摄瞬间，`P11` 是脏页（最早被 `LSN 002` 改脏），`P22` 是脏页（最早被 `LSN 005` 改脏），所以检查点里记下 `DPT = {P11: 002, P22: 005}`；
- 检查点期间即使允许 `T1` 和 `T2` 继续跑，只要在拍快照时短暂冻结了其他写事务启动，就能拿到一张干净的 `(ATT, DPT)` 一致快照。但这仍然需要短暂阻塞写操作，在高并发 OLTP 系统中依旧不够优雅。

### 4.2 终极形态：Fuzzy Checkpoints（模糊检查点）

ARIES 彻底拿掉了“阻塞写事务”和“强制刷脏页”的枷锁，提出了**完全非阻塞的模糊检查点（Fuzzy Checkpoints）**（[00:37:20–00:41:20](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=2240)）：

1. 检查点线程向 WAL 追加一条极小的标记记录 **`<CHECKPOINT-BEGIN>`**，宣告一次模糊检查点启动（此时**不阻塞**任何读写事务，也**不强制刷写脏页**）；
2. 在随后的一段时间内，后台线程从容地收集当前内存中的 **ATT** 和 **DPT** 状态（在此期间，新事务照常启动，旧事务照常修改页面或提交，各种日志记录不断穿插追加到 WAL 中）；
3. 收集完毕后，向 WAL 追加一条携带 `(ATT, DPT)` 快照的 **`<CHECKPOINT-END>`**，并确保它刷入磁盘；
4. 最后一步最关键：**只有当 `<CHECKPOINT-END>` 安全落盘后，DBMS 才将磁盘固定位置的 `MasterRecord` 原子更新为刚才那条 `<CHECKPOINT-BEGIN>` 的 LSN！**

![原片 Slide 30：模糊检查点并发穿插与 MasterRecord 指向](figures/P022/p022_fuzzy_checkpoint.png)
[00:37:20–00:41:20](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=2240) 读图提示：重点观察 `LSN 006 (<CHECKPOINT-BEGIN>)` 与 `LSN 010 (<CHECKPOINT-END>)` 之间穿插了事务 `T3` 的启动与修改以及 `T1` 的提交；右侧紫色磁盘框中的 `MasterRecord` 箭头坚定地指向 `006` 而非 `010`。

### 灵魂拷问：既然 `END` 里才装着 `ATT` 和 `DPT`，为什么 `MasterRecord` 必须指向 `BEGIN`？

为了彻底杜绝“既然快照写在 `END` 里，直接从 `END` 往后扫不是更快吗”的错误直觉，我们据课堂例子重绘了下面这张时间线对比图：

![模糊检查点执行时间线与 MasterRecord 指向解析](figures/P022/p022_fuzzy_checkpoint_timeline.svg)
[00:37:20–00:41:20](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=2240) 据课堂例子重绘：对比 `MasterRecord` 指向 `006 (BEGIN)` 与误指 `010 (END)` 两种路径，直观定位窗口内并发事件 `007 (T3 BEGIN)`、`008 (T3 UPD P33)` 和 `009 (T1 COMMIT)` 如何落入快照盲区。

顺着上图走一遍反证逻辑，答案无懈可击：
- 因为模糊检查点不锁全局，后台线程拍完 `ATT` / `DPT` 快照时，可能刚好拍在 `006` 刚过不久的时刻——此时快照里只有 `ATT = {T1, T2}`、`DPT = {P11, P22}`。
- 紧接着在 `006` 到 `010` 之间的窗口期里：
  - 新事务 `T3` 在 `007` 启动，并在 `008` 改脏了页面 `P33`（随后 `T3` 停顿直到崩溃，再无新日志）；
  - 老事务 `T1` 在 `009` 提交了（`009: <T1 COMMIT>`）。
- **如果 `MasterRecord` 错误地指向 `010 (CHECKPOINT-END)`**：崩溃重启后，Analysis 阶段直接从 `010` 开始向后扫，它只能看到 `010` 里装着的过时快照 `{T1, T2}` 和 `{P11, P22}`，完全跳过了 `007`、`008`、`009`！后果是灾难性的：① `T3` 和被它改脏的 `P33` 彻底人间蒸发，未提交脏页永远不会被 Undo；② 错过了 `009: <T1 COMMIT>`，已提交的赢家 `T1` 反而会被误当成败者给回滚掉！
- **而当 `MasterRecord` 指向 `006 (CHECKPOINT-BEGIN)` 时**：
  - 若在写 `010` 之前就崩溃了：`MasterRecord` 尚未更新，依然指向**上一次已完成**的检查点 `BEGIN`，绝不会读到残缺不全的半成品检查点；
  - 若在 `010` 落盘且更新 `MasterRecord = 006` 之后崩溃：重启后 Analysis 从 `006` 正向扫到日志末尾，依次亲眼扫过 `007 (T3)`、`008 (P33)`、`009 (T1 COMMIT)`，再在 `010` 合并历史快照（只补入尚未在内存表中出现的老事务和老脏页，绝不覆盖 `007..009` 读到的更新状态），不重不漏、严丝合缝！

> [!quote] 课堂高频深度问答（[00:43:30–00:46:25](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=2610)）
> **学生提问**：在模糊检查点不阻塞事务并发执行的情况下，有没有可能某个等价串行调度（conflict-equivalent serial schedule）与 WAL 日志的实际落盘顺序不一致，导致我们按 WAL 顺序重放时把并发事务的先后结果搞乱？
> **Andy 解答**：不会！这正是我们在本讲一开始声明 **Strong Strict 2PL + 单版本元组** 假设的威力所在。在强严格两阶段锁下，任何事务想修改某条记录都必须先拿到排他锁，并一直持锁到提交或中止。因此，对同一对象的冲突写操作绝不会交错发生，它们出现在 WAL 日志中的 LSN 顺序**严格等于**实际生效的物理时间顺序。并发控制层（Lock Manager）已经决定好了合法的序列化顺序，恢复层（ARIES）只需按 LSN 顺序忠实重演即可。如果换成 MVCC 或更低隔离级别，并发与恢复的交互才会明显变复杂。

---

## 五、ARIES 三阶段崩溃恢复算法与状态机推导

断电重启后，内存中的缓冲池、ATT、DPT 和 `flushedLSN` 全部清零，磁盘上只剩下三样持久化遗产：**`MasterRecord`、持久化 WAL 日志文件、以及夹杂着各种新旧 `pageLSN` 的磁盘数据页**。

ARIES 通过严格有序的 **三阶段扫描（Analysis → Redo → Undo）** 把数据库无损拉回一致状态。先用原片全局时间轴建立空间直觉：

![原片 Slide 32：ARIES 三阶段在 WAL 时间轴上的起止边界总览](figures/P022/p022_aries_three_phases.png)
[00:46:40–00:48:30](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=2800) 读图提示：自右向左看清时间轴上的三个关键锚点——① **Analysis** 从最近一次完整检查点的起点（`MasterRecord`）正向扫至崩溃点；② **Redo** 从 Analysis 重建出的 DPT 中**最小的 `recLSN`** 正向扫至崩溃点（该点完全可能早于检查点起点！）；③ **Undo** 从崩溃点逆向回溯，直至所有崩溃时活跃的败者事务最早的那条日志全部撤销完毕。

> [!warning] 常见直觉陷阱：Redo 的起点一定在 `MasterRecord` 之后吗？
> **绝不一定！往往恰恰在 `MasterRecord` 之前！** 因为模糊检查点**不强制刷脏页**，某个热页 `P5` 可能早在检查点开始前很久（比如 `LSN 002`）就被改脏，一直留在缓冲池里反复读写而没被刷盘；于是检查点快照里的 `DPT[P5].recLSN = 002` 远小于 `MasterRecord`（比如 `010`）。重启后 Redo 必须跳回 `min(recLSN) = 002` 才能把 `P5` 上所有未落盘的历史找回来！

---

### 5.1 Phase 1 · Analysis（分析阶段）：重建崩溃瞬间的 ATT 与 DPT

**目标**：从磁盘固定位置读取 `MasterRecord`（最近一次完整检查点的 `<CHECKPOINT-BEGIN>` LSN），一路**正向扫描**到 WAL 末尾，精确重构出系统崩溃那一刹那的 **ATT（区分赢家 vs 败者）** 与 **DPT（每页的 `recLSN`）**（[00:48:30–00:53:15](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=2910)）。

#### 状态转移规则（每扫到一条日志记录 $R$）

1. **遇到 `<CHECKPOINT-END>`**：将其携带的 `ATT` 快照与 `DPT` 快照合并入当前内存表（对于表中已存在的新鲜条目，保留扫描期间更新的状态，只补入缺失的老事务与老脏页）；
2. **遇到任何携带 `TxnId` 的事务日志**：
   - 若该事务不在 ATT 中，则将其加入 ATT，初始状态设为 **`U`（Undo）**，`lastLSN = R.LSN`；
   - 若已在 ATT 中，则更新其 `lastLSN = R.LSN`；
   - 若日志类型是 **`COMMIT`**，将该事务在 ATT 中的状态改为 **`C`（Commit，赢家）**；
   - 若日志类型是 **`TXN-END`**，说明该事务无论提交还是中止都已彻底收尾，直接将其**从 ATT 中删除**！
3. **遇到 `UPDATE` 或 `CLR` 日志**（修改了页 $P$）：
   - 若页 $P$ 尚未出现在 DPT 中，则将 $(P, \text{recLSN} = R.\text{LSN})$ 加入 DPT；
   - **若页 $P$ 已在 DPT 中，切勿修改它的 `recLSN`！** 因为 `recLSN` 记录的是该页**最早**可能未落盘的修改位置，后来的修改只会让 `pageLSN` 增大，不会让最早变脏点后移。

#### 课堂实例逐步追踪（`LSN 010 → 050`）

下面把原片 Slide 35 的完整演化过程用状态表逐行还原，便于对照原图逐格核验：

![原片 Slide 35：Analysis 阶段 LSN 010 至 050 逐步重建 ATT 与 DPT](figures/P022/p022_analysis_example.png)
[00:49:45–00:53:15](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=2985) 读图提示：自上而下追踪 `LSN 010` 到 `050` 如何改变右侧 ATT 与 DPT；留意 `030` 仅将 `T96` 状态由 `U` 改为 `C` 而未立即删除，直到 `040 (<T96 TXN-END>)` 才把 `T96` 从 ATT 中划去。

| 扫描到的 WAL 日志 | ATT 状态变化（`TxnId: Status, lastLSN`） | DPT 状态变化（`PageId: recLSN`） | 关键决策理由 |
| :--- | :--- | :--- | :--- |
| `010: <CHECKPOINT-BEGIN>` | `∅` | `∅` | 从 `MasterRecord=010` 启动正向扫描 |
| `015: <T96, P5, ...>` | `{T96: (U, 015)}` | `{P5: 015}` | 首次见到 `T96`（默认 `U`）与脏页 `P5` |
| `020: <CHECKPOINT-END>` | `{T96: (U, 015)}` | `{P5: 015}` | 本例检查点快照为空，无老条目需合入 |
| `030: <T96 COMMIT>` | `{T96: (C, 030)}` | `{P5: 015}` | 见到 `COMMIT`，状态由 `U` 切为 `C`，但**保留在 ATT 中** |
| `035: <T97, P3, ...>` | `{T96: (C, 030), T97: (U, 035)}` | `{P5: 015, P3: 035}` | 新增活跃事务 `T97` 与脏页 `P3` |
| `040: <T96 TXN-END>` | `{T97: (U, 035)}`（**移出 T96**） | `{P5: 015, P3: 035}` | `T96` 已完全结束，从 ATT 删除；但 `P5` 仍留在 DPT 中（不知是否刷盘） |
| `045: <T97, P5, ...>` | `{T97: (U, 045)}` | `{P5: 015, P3: 035}` | 更新 `T97.lastLSN=045`；**`P5` 已在 DPT，保持 `recLSN=015` 不变！** |
| `050: <T98, P1, ...>` | `{T97: (U, 045), T98: (U, 050)}` | `{P5: 015, P3: 035, P1: 050}` | 新增 `T98` 与脏页 `P1`，随后发生 CRASH |

> [!quote] 课堂核心追问（[00:51:00–00:53:20](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=3060)）
> **学生提问**：在扫描到 `030: <T96 COMMIT>` 时，我们已经知道 `T96` 赢了、肯定不用 Undo 了，为什么不干脆在这一步就把它从 ATT 移除，非要多留一个 `C` 状态等到看见 `TXN-END`？
> **课堂讨论与 ARIES 原设计解析**：在现场两位学生接力追问后，Andy 明确指出（并在紧接着的 Redo 结束步骤中呼应）：如果崩溃发生在 `030 (<T96 COMMIT>)` 之后、`040 (<T96 TXN-END>)` 落盘之前，将 `T96` 以 `C` 状态留在 ATT 中，能让恢复引擎在 **Redo 阶段结束时统一识别出所有“已提交但还没写 `TXN-END`”的事务**，为其补写 `<TXN-END>` 日志并彻底移出 ATT。这不仅保证内存簿记清理完整、避免后续模糊检查点永久拖着一个“已提交却永不消亡”的幽灵事务条目，也确保在事务真正收尾前状态追踪闭环。

---

### 5.2 Phase 2 · Redo（重做阶段）：忠实重演历史与三大跳过判据

**目标**：从 Analysis 阶段重建出的 DPT 中，找到**最小的 `recLSN`**，从该位置一路正向扫描到 WAL 末尾，重演所有尚未落盘的 `UPDATE` 和 `CLR` 操作，把数据库还原到崩溃前的精确物理状态（[00:53:20–00:57:00](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=3200)）。

> [!important] Redo 阶段的三大跳过条件（满足任意一条即跳过，避免冗余磁盘写）
> 扫描到一条修改页 $P$ 的 `UPDATE` 或 `CLR` 日志（编号为 $\text{LSN}$）时，**除非满足以下三个条件之一，否则必须重做**：
> 1. **受影响页面 $P$ 不在 DPT 中**：说明早在最近一次检查点前 $P$ 就已刷回磁盘且之后再未变脏，本次修改早已安全落盘；
> 2. **$P$ 在 DPT 中，但 $\text{DPT}[P].\text{recLSN} > \text{LSN}$**：说明在 $\text{LSN}$ 之后该页曾经刷回过磁盘，直到更晚的 $\text{recLSN}$ 才再次变脏，因此 $\text{LSN}$ 对应的修改早已落盘；
> 3. **读取磁盘上页 $P$ 的页头，发现 $\text{disk\_pageLSN}(P) \ge \text{LSN}$**：说明虽然崩溃前 DPT 还没来得及删掉 $P$（例如后台线程已把页刷盘但还没更新内存 DPT，或者在二次崩溃前已刷盘），但磁盘页上实际已经包含了 $\text{LSN}$ 甚至更新的修改，绝不能用旧日志倒灌覆盖！

注意这三条跳过条件的**检查开销递增顺序**设计得多么精妙：
- 条件 ① 和 ② 完全在**内存哈希表（DPT）**中就能瞬间判定，零磁盘 I/O！
- 只有前两条都没拦截住时，才需要把页面 $P$ 从磁盘读入缓冲池检查页头 $\text{pageLSN}$（条件 ③）。

若三条跳过条件均未命中，则执行 **Redo 动作**：
1. 将日志中的 After Image 重新应用到页面 $P$；
2. 将页头 $\text{pageLSN}$ 更新为当前重做的 $\text{LSN}$；
3. **关键细节：Redo 阶段重演修改时，绝不写新的 WAL 日志，也无需立刻强制把重做后的脏页刷回磁盘！**（为什么不写新日志？因为日志本身就在磁盘上！为什么不强制刷盘？即便此时断电，重启后再重跑一遍 Redo 即可，幂等无害。）

**Redo 阶段的收尾动作**：正向扫描抵达 WAL 末尾后，遍历 ATT，对所有状态为 **`C`（Commit）** 的事务，向 WAL 追加一条 `<TXN-END>` 日志记录，并将其从 ATT 中移除。至此，ATT 中剩下的全部都是状态为 **`U`** 的败者事务（Losers），直接交给 Phase 3！

---

### 5.3 Phase 3 · Undo（撤销阶段）：大顶堆统一逆向回滚

**目标**：将所有崩溃时尚未提交的败者事务（即 ATT 中残留的全部 `U` 状态事务）的修改彻底逆向抹除（[00:57:10–00:58:00](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=3430)）。

ARIES 并不傻傻地逐个事务分别倒扫整份 WAL（那样有多少个败者事务就要倒扫磁盘多少遍），而是把所有败者事务的 `lastLSN` 放入一个 **`ToUndo` 集合（工程上用大顶堆 / 最大优先队列实现）**，只需**单趟从后往前扫描 WAL**，每次弹出全局最大的待撤销 $\text{cur\_lsn}$：

1. **若 $\text{cur\_lsn}$ 是一条 `UPDATE` 记录**：
   - 将页面上的修改还原为该记录的 Before Image；
   - 向 WAL 追加一条 **CLR 记录**，其 `undoNextLSN = rec.prevLSN`，并把该页的 `pageLSN` 更新为这条新 CLR 的 LSN；
   - 若 `rec.prevLSN` 非空，把 `rec.prevLSN` 压回 `ToUndo` 大顶堆；若为空（已退到该事务起点），则向 WAL 写入 `<TxnId TXN-END>` 并将其从 ATT 移出。
2. **若 $\text{cur\_lsn}$ 是一条 `CLR` 记录**：
   - **严格遵守铁律：绝不撤销 CLR！**
   - 直接查看它的 `undoNextLSN`：若非空，压入 `ToUndo` 堆继续往更早回滚；若为空，直接写入 `<TxnId TXN-END>` 结束该事务。
3. **若 $\text{cur\_lsn}$ 是 `ABORT` 或 `BEGIN` 记录**：
   - 无需改数据页，只需沿着 `prevLSN` 继续压堆（若为 `BEGIN` 且 `prevLSN` 为空，则写 `<TxnId TXN-END>` 结束）。

当 `ToUndo` 堆彻底变空时，所有败者事务均已干净回滚并写出 `TXN-END`，数据库即刻恢复对外服务！

---

## 六、综合大案例与 Python 实测：恢复中途二次崩溃的完整追踪

纸上谈兵永远不如把最恐怖的边界场景——**恢复到 Undo 一半时再次断电崩溃（Crash During Recovery）**——逐条日志走到底。这也是全讲最具含金量的高潮（[00:58:00–01:05:25](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=3480)）。

![原片 Slide 42：恢复中途二次崩溃的完整 WAL 日志与跳转链](figures/P022/p022_full_recovery_crash2.png)
[01:01:00–01:05:25](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=3660) 读图提示：跟踪从 `001` 到 `202` 跨越两次 `CRASH!` 的完整 WAL 流；重点留意第二次崩溃后 `T2.lastLSN` 落在 `101 (CLR)`，从而直接顺着 `UndoNext=004` 跳过已撤销的 `009` 去回滚 `004`。同时注意下方“原片勘误”对 `ATT` 残留项与 `201` 箭头的严谨修正。

> [!warning] 原片幻灯片两处勘误（结合原声核实与 ARIES 规范）
> 1. **ATT 表残留已结束事务（讲者现场已口头纠正）**：在 [01:04:52–01:05:25](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=3892)，学生提出疑问后，Andy 明确向全班致歉并纠正：幻灯片左侧的 ATT 框为了省事把 `T1` 和 `T3` 留在了表格里，但按 ARIES 规则，**第一次 Analysis 看到 `007: <T1 TXN-END>` 后就会把 `T1` 踢出 ATT；第二次 Analysis 看到 `103: <T3 TXN-END>` 后也会把 `T3` 踢出 ATT**，因此第二次恢复进入 Undo 时 ATT 里实际上只有 `T2`！
> 2. **LSN `201` 的 `UndoNext` 指针笔误（依据 ARIES 规范勘误）**：Slide 42 底部把 `201: <CLR Undo T2 LSN=004>` 的 `UndoNext` 错印成了 `101` 并画了指回 `101` 的红箭头。按 CLR 定义，`UndoNext` 必须等于被撤销日志 `004` 的 `prevLSN`；因为 `004` 是 `T2` 的首条更新、`prevLSN = nil`，所以 `201` 的 `UndoNext` 应当是 **`nil`**（若错指回 `101`，第三次崩溃就会在 `201 -> 101 -> 004` 陷入死循环！）。

下面我们据课堂原例重绘修正版状态机全景图，并逐阶段列出精确状态表：

![ARIES 二次崩溃恢复完整状态机与 CLR 跳转链](figures/P022/p022_aries_double_crash_trace.svg)
[00:58:00–01:05:25](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=3480) 据课堂例子重绘并修正勘误：左侧为跨越两次崩溃的完整持久化 WAL 流及红色 `undoNext` 跃迁箭头，右侧上下双卡对照展示第一次与第二次恢复的 Analysis、Redo、Undo 精确状态转移。

### 6.1 两次崩溃恢复全流程状态演变表

设定初始干净磁盘状态为：`P1(C=4, pageLSN=0)`、`P3(B=2, pageLSN=0)`、`P5(A=1, D=6, pageLSN=0)`。在首次崩溃前，假设在 STEAL + NO-FORCE 下，只有 `P5` 曾在 `LSN 006` 处被刷过一次盘（因此崩溃瞬间磁盘上 `P5` 为 `A=1, D=6, pageLSN=006`，而 `P1`、`P3` 仍为 `pageLSN=0`）。

| 恢复轮次与阶段 | 输入 / 扫描起点 | 关键操作与决策过程 | 结束时内存 / 磁盘核心状态 |
| :--- | :--- | :--- | :--- |
| **Run #1 · Analysis** | `MasterRecord = 001` 扫至 `009` | 扫过 `003(T1,P5)`、`004(T2,P3)`、`005(T1 ABORT)`、`006(CLR T1)`、`007(T1 TXN-END → 踢出 T1)`、`008(T3,P1)`、`009(T2,P5)` | `ATT = {T2:(U,009), T3:(U,008)}`；`DPT = {P5:003, P3:004, P1:008}` |
| **Run #1 · Redo** | `min(recLSN) = 003` 扫至 `009` | `003`/`006` 因 `P5.pageLSN=006 >= LSN` **跳过**；重做 `004(P3.B=3)`、`008(P1.C=5)`、`009(P5.D=7)` | 精确重现 Crash #1 瞬间：`P1(C=5,008)`、`P3(B=3,004)`、`P5(A=1,D=7,009)` |
| **Run #1 · Undo（中途崩溃）** | `ToUndo = {009(T2), 008(T3)}` | ① 弹出最大 `009`：还原 `P5.D=6`，写 **`101: <CLR Undo T2 009, undoNext=004>`**，压入 `004`；<br>② 弹出最大 `008`：还原 `P1.C=4`，写 **`102: <CLR Undo T3 008, undoNext=nil>`** 与 **`103: <T3 TXN-END>`**；<br>③ 刷脏页与 WAL 落盘后，突发 **CRASH #2**！ | 磁盘已落盘至 `flushedLSN=103`：`P1(C=4,102)`、`P3(B=3,004)`、`P5(A=1,D=6,101)` |
| **Run #2 · Analysis** | `MasterRecord = 001` 扫至 `103` | `T1` 在 `007` 移出、`T3` 在 `103` 移出；`T2` 在 `101` 更新 `lastLSN=101` | `ATT = {T2:(U,101)}`（仅剩唯一败者 `T2`）；`DPT = {P5:003, P3:004, P1:008}` |
| **Run #2 · Redo** | `min(recLSN) = 003` 扫至 `102` | 检查 `003..102` 所有记录，因磁盘 `P1=102, P3=004, P5=101` 均满足 **`disk.pageLSN >= LSN`**，全部安全跳过！（注：即使 Crash #2 前没刷脏页，Redo 也会重做 `101/102` 同样无损！） | 磁盘保持 `P1(C=4,102)`、`P3(B=3,004)`、`P5(A=1,D=6,101)` |
| **Run #2 · Undo（彻底收官）** | `ToUndo = {101(T2)}` | ① 弹出 `101`：识别为 **CLR → 绝不撤销 CLR**，沿 `undoNext=004` 直接跳过 `009` 压入 `004`；<br>② 弹出 `004`：还原 `P3.B=2`，写 **`201: <CLR Undo T2 004, undoNext=nil>`** 与 **`202: <T2 TXN-END>`** | `ATT = ∅`；最终磁盘完全一致：`P1(C=4)`、`P3(B=2)`、`P5(A=1,D=6)` |

> [!quote] 课堂关键澄清：DPT 到底装的是哪些页？（[01:02:48–01:04:10](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=3768)）
> **学生提问**：脏页表（DPT）里放的是“被未提交事务修改过且已刷回磁盘的页面”吗？
> **Andy 澄清**：不是！DPT 放的是**任何被修改过（无论该事务最终提交与否）、且恢复引擎尚不确定它是否已经安全刷回磁盘的页面**，连同它们各自**最早**那条修改日志的 `recLSN`。至于在 Undo 阶段，我们根本不需要查 DPT，Undo 只依赖 ATT 里的败者事务以及 `prevLSN` / `undoNextLSN` 链！

---

### 6.2 最小可运行 Python ARIES 崩溃恢复模拟器（实测验证）

为了将上述纸面状态机彻底落到可执行代码上，以下是一段自包含的最小 ARIES 恢复模拟器（完整实现 Analysis、Redo 三大跳过判据、大顶堆 Undo 以及在 Undo 第 2 步注入第二次崩溃的故障模拟）。该脚本已在本机 Python 3 环境中实际运行验证通过。

最小 ARIES 崩溃恢复模拟器源码（复现课堂 `LSN 001..009 -> CRASH #1 -> 101..103 -> CRASH #2 -> 201..202` 完整轨迹）：

```python
import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class LogRecord:
    lsn: int
    rec_type: str  # CHECKPOINT-BEGIN, CHECKPOINT-END, UPDATE, ABORT, COMMIT, CLR, TXN-END
    txn_id: Optional[str] = None
    prev_lsn: Optional[int] = None
    page_id: Optional[str] = None
    obj: Optional[str] = None
    before: Optional[int] = None
    after: Optional[int] = None
    undo_next_lsn: Optional[int] = None
    ckpt_att: Optional[Dict[str, Tuple[str, int]]] = None
    ckpt_dpt: Optional[Dict[str, int]] = None


@dataclass
class Page:
    page_id: str
    page_lsn: int = 0
    data: Dict[str, int] = field(default_factory=dict)


class ARIESEngine:
    def __init__(self, initial_disk_pages: Dict[str, Page], wal: List[LogRecord], master_record: int):
        self.disk = {pid: Page(p.page_id, p.page_lsn, dict(p.data)) for pid, p in initial_disk_pages.items()}
        self.wal = list(wal)
        self.master_record = master_record
        self.wal_by_lsn = {r.lsn: r for r in self.wal}

    def _append_log(self, rec: LogRecord):
        self.wal.append(rec)
        self.wal_by_lsn[rec.lsn] = rec

    def analysis(self) -> Tuple[Dict[str, List], Dict[str, int]]:
        att, dpt = {}, {}
        start_idx = next(i for i, r in enumerate(self.wal) if r.lsn == self.master_record)
        for r in self.wal[start_idx:]:
            if r.rec_type == "CHECKPOINT-END":
                for tid, (st, lsn) in (r.ckpt_att or {}).items():
                    att.setdefault(tid, [st, lsn])
                for pid, rec_lsn in (r.ckpt_dpt or {}).items():
                    dpt.setdefault(pid, rec_lsn)
            elif r.txn_id is not None:
                if r.rec_type == "TXN-END":
                    att.pop(r.txn_id, None)
                else:
                    att[r.txn_id] = [att[r.txn_id][0], r.lsn] if r.txn_id in att else ["U", r.lsn]
                    if r.rec_type == "COMMIT":
                        att[r.txn_id][0] = "C"
                    if r.rec_type in ("UPDATE", "CLR") and r.page_id not in dpt:
                        dpt[r.page_id] = r.lsn
        return att, dpt

    def redo(self, att: Dict[str, List], dpt: Dict[str, int], next_lsn_start: int) -> Tuple[List[str], int]:
        trace = []
        if dpt:
            min_rec_lsn = min(dpt.values())
            for r in self.wal:
                if r.lsn < min_rec_lsn or r.rec_type not in ("UPDATE", "CLR"):
                    continue
                pid = r.page_id
                if pid not in dpt:
                    trace.append(f"  SKIP LSN {r.lsn:03d} ({pid}): not in DPT")
                elif dpt[pid] > r.lsn:
                    trace.append(f"  SKIP LSN {r.lsn:03d} ({pid}): DPT.recLSN={dpt[pid]:03d} > LSN")
                elif self.disk[pid].page_lsn >= r.lsn:
                    trace.append(f"  SKIP LSN {r.lsn:03d} ({pid}): disk.pageLSN={self.disk[pid].page_lsn:03d} >= LSN")
                else:
                    self.disk[pid].data[r.obj] = r.after
                    self.disk[pid].page_lsn = r.lsn
                    trace.append(f"  REDO LSN {r.lsn:03d} ({r.rec_type} {r.txn_id}): {pid}.{r.obj}={r.after}, pageLSN->{r.lsn:03d}")
        lsn_cur = next_lsn_start
        for tid in sorted(list(att.keys())):
            if att[tid][0] == "C":
                self._append_log(LogRecord(lsn_cur, "TXN-END", txn_id=tid, prev_lsn=att[tid][1]))
                trace.append(f"  EMIT LSN {lsn_cur:03d}: <{tid} TXN-END> (Winner finished)")
                att.pop(tid)
                lsn_cur += 1
        return trace, lsn_cur

    def undo(self, att: Dict[str, List], next_lsn_start: int, crash_after_steps: Optional[int] = None):
        trace, steps, lsn_cur = [], 0, next_lsn_start
        to_undo = [(-info[1], tid) for tid, info in att.items() if info[0] == "U"]
        heapq.heapify(to_undo)
        while to_undo:
            cur_lsn, tid = -to_undo[0][0], to_undo[0][1]
            heapq.heappop(to_undo)
            rec = self.wal_by_lsn[cur_lsn]
            if rec.rec_type == "CLR":
                nxt = rec.undo_next_lsn
                trace.append(f"  SEE  LSN {cur_lsn:03d} (CLR {tid}): NEVER undo CLR -> jump undoNextLSN={nxt}")
                if nxt is not None:
                    heapq.heappush(to_undo, (-nxt, tid))
                else:
                    self._append_log(LogRecord(lsn_cur, "TXN-END", txn_id=tid, prev_lsn=att[tid][1]))
                    att.pop(tid, None)
                    lsn_cur += 1
            elif rec.rec_type == "UPDATE":
                p = self.disk[rec.page_id]
                p.data[rec.obj] = rec.before
                p.page_lsn = lsn_cur
                self._append_log(LogRecord(
                    lsn_cur, "CLR", tid, att[tid][1], rec.page_id, rec.obj, rec.after, rec.before, rec.prev_lsn
                ))
                att[tid][1] = lsn_cur
                trace.append(f"  UNDO LSN {cur_lsn:03d} ({tid}): {rec.page_id}.{rec.obj}->{rec.before}, write CLR {lsn_cur:03d} (undoNextLSN={rec.prev_lsn})")
                lsn_cur += 1
                steps += 1
                if rec.prev_lsn is not None:
                    heapq.heappush(to_undo, (-rec.prev_lsn, tid))
                else:
                    self._append_log(LogRecord(lsn_cur, "TXN-END", txn_id=tid, prev_lsn=att[tid][1]))
                    trace.append(f"  EMIT LSN {lsn_cur:03d}: <{tid} TXN-END> (Loser fully undone)")
                    att.pop(tid, None)
                    lsn_cur += 1
                if crash_after_steps is not None and steps >= crash_after_steps:
                    trace.append("  *** CRASH #2 DURING UNDO! (after flushing WAL & dirty pages up to last LSN) ***")
                    return trace, lsn_cur, True
        return trace, lsn_cur, False
```

实测运行输出（输入为课堂 `LSN 001..009` 日志流，在首次 Undo 执行 2 步后触发二次崩溃）：

```text
=== RECOVERY RUN #1 (after CRASH #1 at LSN 009) ===
Analysis -> ATT: {'T2': ['U', 9], 'T3': ['U', 8]} | DPT: {'P5': 3, 'P3': 4, 'P1': 8}
Redo:
  SKIP LSN 003 (P5): disk.pageLSN=006 >= LSN
  REDO LSN 004 (UPDATE T2): P3.B=3, pageLSN->004
  SKIP LSN 006 (P5): disk.pageLSN=006 >= LSN
  REDO LSN 008 (UPDATE T3): P1.C=5, pageLSN->008
  REDO LSN 009 (UPDATE T2): P5.D=7, pageLSN->009
Undo (crashes after undoing 009 & 008):
  UNDO LSN 009 (T2): P5.D->6, write CLR 101 (undoNextLSN=4)
  UNDO LSN 008 (T3): P1.C->4, write CLR 102 (undoNextLSN=None)
  EMIT LSN 103: <T3 TXN-END> (Loser fully undone)
  *** CRASH #2 DURING UNDO! (after flushing WAL & dirty pages up to last LSN) ***
Disk at CRASH #2: {'P1': (102, {'C': 4}), 'P3': (4, {'B': 3}), 'P5': (101, {'A': 1, 'D': 6})}

=== RECOVERY RUN #2 (after CRASH #2 at LSN 103) ===
Analysis -> ATT: {'T2': ['U', 101]} | DPT: {'P5': 3, 'P3': 4, 'P1': 8}
Redo:
  SKIP LSN 003 (P5): disk.pageLSN=101 >= LSN
  SKIP LSN 004 (P3): disk.pageLSN=004 >= LSN
  SKIP LSN 006 (P5): disk.pageLSN=101 >= LSN
  SKIP LSN 008 (P1): disk.pageLSN=102 >= LSN
  SKIP LSN 009 (P5): disk.pageLSN=101 >= LSN
  SKIP LSN 101 (P5): disk.pageLSN=101 >= LSN
  SKIP LSN 102 (P1): disk.pageLSN=102 >= LSN
Undo:
  SEE  LSN 101 (CLR T2): NEVER undo CLR -> jump undoNextLSN=4
  UNDO LSN 004 (T2): P3.B->2, write CLR 201 (undoNextLSN=None)
  EMIT LSN 202: <T2 TXN-END> (Loser fully undone)
Final Disk State: {'P1': (102, {'C': 4}), 'P3': (201, {'B': 2}), 'P5': (101, {'A': 1, 'D': 6})}
VERIFIED: All aborted/loser updates cleanly reversed without re-undoing LSN 009!
```

可以清楚看到：Run #2 的 Undo 阶段拿到 `T2` 的 `lastLSN = 101` 后，精准命中 `CLR -> jump undoNextLSN=4`，完全跳过已被撤销的 `009`，直接撤销 `004` 并写出 `201 (undoNextLSN=None)` 与 `202 (<T2 TXN-END>)`，最终磁盘上三个页完美归位。

---

## 七、工程实战议题、性能优化与自测

课堂最后讨论了四道直击生产环境痛点的工程问题（[01:05:30–01:10:20](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=3930)）：

1. **如果在 Analysis 阶段发生崩溃怎么办？**
   - **什么都不用做，重新跑一遍恢复即可！** 因为 Analysis 是纯只读扫描，既不写 WAL 也不修改任何磁盘数据页，完全幂等。
2. **如果在 Redo 阶段发生崩溃怎么办？**
   - **同样什么都不用做，重新跑一遍恢复即可！** Redo 阶段即便把部分重做后的页面刷回了磁盘，那些页面的 `pageLSN` 也已经随之上调；下一次重启再跑到 Redo 时，已落盘的修改会直接命中跳过判据 ③（`disk.pageLSN >= LSN`），其余未落盘的修改会被继续重做，天然幂等。
3. **如何优化 Redo 阶段的恢复速度？**
   - **乐观假设不会连续崩溃，把脏页刷盘放到后台异步执行**：在重做过程中，不必每重做几页就同步阻塞等待刷盘，而是让恢复线程全速在内存中重演，刷盘线程异步跟进；同时，可以在 Redo 结束后尽快开启有限的在线服务（前提是配合下一条的延迟回滚机制）。
4. **如何优化 Undo 阶段的恢复速度？（减少数据库宕机后的不可用窗口 MTTR）**
   - **延迟回滚（Lazy Rollback）**：与其把所有败者事务全部撤销完毕才开放数据库连接，不如先完成 Analysis 和 Redo（或者先为受污染的数据页/记录加上回滚锁），立即允许新业务查询进来——当新事务恰好访问到某个尚未撤销的脏页时，再按需优先触发该页的回滚（如现代系统对未提交长事务的后台异步回滚机制）。
   - **从应用层根治：重写应用，避免超长事务（Long-Running Transactions）**：这是 Andy 在 [01:07:50–01:08:25](https://www.bilibili.com/video/BV169QhYZEhn/?p=22&t=4070) 特别强调的工程铁律——一个跑了几个小时还没提交的巨型批量更新事务一旦在崩溃时沦为 Loser，光是单线程倒序写 CLR 回滚它就能让整个生产库瘫痪数小时！将大事务拆分为带幂等键的小批次事务，往往比调优恢复引擎参数更立竿见影。

> [!note] 单机关系型数据库之旅的里程碑
> 至本讲结束，CMU 15-445 的**单机数据库系统架构**（存储引擎 → 缓冲池 → 索引 → 算子与查询优化 → 并发控制 → 日志与 ARIES 崩溃恢复）已经完整闭环。从[下一讲：P023 分布式数据库架构](P023-分布式数据库架构.md)开始，课程将迈入多节点分布式数据库的新篇章。

---

### 自测

请合上笔记，结合状态转移条件独立完成以下 4 题（每题都对应一个极具迷惑性的条件变化）：

1. **条件反转（缓冲池刷盘铁律）**：假设内存中脏页 `P7` 被 `T1`（`LSN 40`）和 `T2`（`LSN 52`）依次修改，目前 `flushedLSN = 45`。此时 `T1` 已经提交（`COMMIT` 在 `LSN 44` 已落盘），而 `T2` 尚未提交。缓冲池管理器现在想把 `P7` 刷回磁盘，请问是否允许？如果允许或禁止，各自会发生什么？
2. **条件反转（模糊检查点 `MasterRecord`）**：在第四节的模糊检查点时间线里，假设在 `006 (<CHECKPOINT-BEGIN>)` 与 `010 (<CHECKPOINT-END>)` 之间，新事务 `T3` 启动并改脏了 `P33`（`007/008`），之后系统在 `010` 落盘并更新 `MasterRecord` 后、但在 `T3` 产生任何后续日志前崩溃。如果某个工程师为了“少扫 4 条日志”，强行把 `MasterRecord` 改成指向 `010` 而非 `006`，在 Analysis、Redo、Undo 三阶段分别会出现什么具体的错误后果？
3. **条件反转（Redo 跳过判据辨析）**：在某次重启恢复的 Redo 阶段，扫描到日志 `LSN 80: <T5, P4.X: 10 -> 20>`。已知 Analysis 结束后 `DPT[P4].recLSN = 65`，且此时从磁盘读出页 `P4` 的页头 `pageLSN = 80`。请问 ARIES 会重做 `LSN 80` 吗？如果磁盘页 `P4` 的 `pageLSN = 75` 呢？如果 `DPT[P4].recLSN = 85`（且此时根本还没读磁盘页）呢？
4. **条件反转（二次崩溃前未刷脏页）**：回到第六节的二次崩溃综合案例——假设在 Run #1 写出 `101 (CLR for 009)`、`102 (CLR for 008)`、`103 (<T3 TXN-END>)` 后，**只把 WAL 刷盘到 `103`（`flushedLSN = 103`），但 `P5` 和 `P1` 两个被撤销改回的脏页还留在内存缓冲池里尚未刷盘**（磁盘上 `P5` 仍为 `D=7, pageLSN=009`，`P1` 仍为 `C=5, pageLSN=008`），此时突发 CRASH #2。请问 Run #2 还能正确恢复吗？它和“刷盘后崩溃”的执行轨迹有什么精确区别？

### 参考解答

1. **禁止立刻刷盘！**
   - **推理**：页 `P7` 的页头记录的是最新修改它的 `pageLSN = 52`，当前 `flushedLSN = 45`，不满足 WAL 铁律 `pageLSN <= flushedLSN`（`52 > 45`）。虽然 `T1` 已经提交，但 `P7` 上同时混着未提交事务 `T2` 的修改 `LSN 52`，且 `LSN 52` 的日志尚未落盘。一旦强行刷盘后断电，`T2` 的脏数据就会滞留磁盘却无 Before Image 日志可回滚。
   - **正确做法**：必须先触发日志刷盘将 `flushedLSN` 推进到 $\ge 52$，再把 `P7` 写入磁盘（或先去淘汰另一张满足 `pageLSN <= 45` 的页）。
   - **易错点**：误以为“只要页面上某个事务提交了就能刷盘”，忽视了 WAL 门控是以**整个物理页的最高 `pageLSN`** 为判据，而不是以单个事务状态为判据。

2. **错指 `010` 会导致 `T3` 与 `P33` 在全流程中彻底“隐身”，同时可能误回滚已提交事务 `T1`。**
   - **Analysis 阶段**：从 `010` 向后扫描只读到 `010` 中拍摄于 `BEGIN` 时刻的旧快照（不含 `T3`、`P33`），且错过了窗口内的 `007/008/009`；结果重建出的 `ATT` 既少了 `T3`，又把已提交的 `T1` 误标为 `U`；`DPT` 少了 `P33`。
   - **Redo 阶段**：因为 `P33` 不在 `DPT` 中，命中跳过条件 ①，系统不会去校验或重演 `P33`。
   - **Undo 阶段**：因为 `T3` 不在 `ATT` 中，若 `P33` 之前已被 STEAL 刷盘，`T3` 未提交的脏数据将永久污染数据库（违背原子性）；更惨的是，`T1` 因为漏读 `009 COMMIT` 被错当成 `U` 状态败者事务，其已向用户承诺持久化的修改会被强行回滚（违背持久性）！

3. **三种情况的精确判定如下**：
   - `DPT[P4].recLSN = 65` 且 `disk.pageLSN = 80`：**跳过！** 前两个内存条件未拦住（`P4` 在 DPT 中且 `65 <= 80`），但读磁盘页后命中跳过条件 ③（`disk.pageLSN(80) >= LSN(80)`），说明该修改已落盘，无需重做。
   - `DPT[P4].recLSN = 65` 且 `disk.pageLSN = 75`：**必须重做！** 三大跳过条件均不满足（`75 < 80`），须把 `P4.X` 置为 `20` 并将 `P4.pageLSN` 更新为 `80`。
   - `DPT[P4].recLSN = 85`：**直接在内存中跳过，连磁盘页都不必读！** 命中跳过条件 ②（`DPT[P4].recLSN(85) > LSN(80)`），说明 `P4` 在 `LSN 80` 之后曾刷过盘，直到 `85` 才再次变脏，`80` 早已安全持久化。
   - **易错点**：把跳过条件 ③ 错记成严格大于 `>` 而忘了等号 `>=`，导致重复重做刚好等于 `pageLSN` 的记录。

4. **完全可以正确恢复，且最终磁盘状态一模一样！**
   - **执行轨迹差异仅发生在 Run #2 的 Redo 阶段**：
     - 在“刷盘后崩溃”版本中，Run #2 的 Redo 扫描到 `101` 和 `102` 时，磁盘页 `P5.pageLSN=101`、`P1.pageLSN=102`，命中跳过条件 ③ 直接跳过；
     - 在“未刷脏页只刷 WAL 后崩溃”版本中，磁盘上仍是 `P5.pageLSN=009`、`P1.pageLSN=008`。当 Run #2 的 Redo 正向扫到 `101 (CLR for 009)` 和 `102 (CLR for 008)` 时，因为 `009 < 101` 且 `008 < 102`，**Redo 会忠实地把 `101` 和 `102` 两条 CLR 再重演一遍**，把 `P5.D` 改回 `6`（`pageLSN->101`）、把 `P1.C` 改回 `4`（`pageLSN->102`）！
     - 随后进入 Run #2 的 Undo 阶段：流程与刷盘版本**完全相同**——`ATT` 仅剩 `T2(U, 101)`，遇到 CLR `101` 沿 `undoNextLSN=004` 跳过 `009` 去撤销 `004`，写出 `201` 和 `202` 完美收官。
   - **深层启示**：这正是 ARIES 将“**Repeating History During Redo**”与“**Logging Changes During Undo (CLR)**”两条法则结合后的终极威力——只要 WAL 落盘了，脏页刷没刷盘完全不影响二次崩溃后的恢复正确性！
