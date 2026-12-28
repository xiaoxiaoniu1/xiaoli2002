# 南大 L17 · 并发 Bugs 和应对

[上一讲](../16%20并发控制%20·%20信号量/note.md)　·　[课程目录](../课程目录.md)　·　[双课对照](../../哈工大and南大OS课程.md)　·　[下一讲](../18%20并行算法和数据结构/note.md)

> **课程信息**：南京大学蒋炎岩《操作系统原理》2026 春 · [第 17 讲原片](https://www.bilibili.com/video/BV1Jg96BjE68/) · `BV1Jg96BjE68` · `01:28:49`
> **权威资料**：[本讲官方课件](https://jyywiki.cn/OS/2026/lect17.md) · 官方课堂演示源码（`deadlock/`、`lockdep/`、`tsan/`、`therac-25/` 四套共 18 个文件）
> **音源与核验说明**：原视频无内嵌 CC 字幕，本讲义基于全片原声逐段精听、课堂黑板推导、现场终端实操画面与本机隔离编译实测重制 · 配图目录 `os102/`

![原视频封面](cover.jpg)

---

## 导读：当“顺序生物”直面指数爆炸的并发状态空间

在前几讲中（对应原片 `00:00:00–00:02:53` 课前串讲），我们已经集齐了现代操作系统与系统级编程语言中最核心的四大并发控制原语：

1. **创建与汇合并发执行流**：`spawn` 与 `join`（把单线程状态机分裂为共享地址空间的多线程状态机）；
2. **互斥（Mutual Exclusion）**：互斥锁 `mutex_lock` 与 `mutex_unlock`（如同一张桌子上只有一把钥匙，拿到钥匙的线程才能进入临界区独享共享数据）；
3. **条件同步（Condition Synchronization）**：条件变量 `cond_wait` 与 `cond_broadcast`（在不满足全局业务条件时释放锁并休眠，待状态变迁后被唤醒重新检查 `while (!cond)`）；
4. **计数型资源同步**：信号量 `P` / `V`（`sem_wait` / `sem_post`，如同桌子上可以摆放多把钥匙或多个凭证，协调生产者与消费者的步调）。

工具箱看似已经完备，但真实工业界中，哪怕是由全世界最顶尖的系统程序员编写的 Linux 内核、MySQL 数据库、Mozilla Firefox 浏览器和 Apache 服务器，依然常年饱受高危并发 Bug 的折磨。要彻底学会防御并发 Bug，首先必须弄清楚：**为什么人类程序员在写并发代码时如此脆弱？为什么传统的“跑测试样例”在并发 Bug 面前几乎失灵？**

### 先修铺垫与状态机视角：为什么并发 Bug 是“海森堡 Bug”？

人类天生是**顺序生物（Sequential Creature）**。从大一写下第一行 `int main()` 开始，我们大脑中建立的肌肉记忆就是：

- 语句 `S1` 写完再写 `S2`，`S1` 的副作用在 `S2` 开始前必然已经全部尘埃落定；
- 调用一个函数 `f()`，控制流交出去之后，自带一种“要么全部做完并带着正确结果同步返回，要么没做”（All-or-Nothing）的天然原子性与同步感。

然而，一旦进入多线程共享内存模型，每个线程的指令序列会被操作系统调度器和多核处理器以任意粒度交错执行（Interleaving）。为了量化“穷举测试所有并发交错行为”在计算复杂度上的绝望程度，考察 $T$ 个并发线程、每个线程仅顺序执行 $K$ 条原子内存指令时的总交错调度数 $N_{\text{schedules}}$：

$$
N_{\text{schedules}}(T, K) = \frac{(T \cdot K)!}{(K!)^T}
$$

- $T$：并发执行的线程数量（无量纲正整数）；
- $K$：每个线程包含的不可再分原子指令条数（无量纲正整数）；
- $N_{\text{schedules}}(T, K)$：在不改变单个线程内部程序序（Program Order）的前提下，系统所有合法的全局指令交错序列总数（无量纲计数）。

代入一组极小的数字即可看清指数爆炸的威力：哪怕只有 $T = 3$ 个线程、每个线程只执行 $K = 10$ 条机器指令，上式给出的交错路径总数也高达 $\frac{30!}{(10!)^3} \approx 5.55 \times 10^{12}$（超过 5.5 万亿种）！更严峻的是，决定一个复杂并发程序在所有交错下是否会触发某个特定断言失败，在计算理论上属于 **NP-Hard**（对于一般图灵完备程序甚至由莱斯定理 Rice's Theorem 决定为不可判定问题）。

这就直接催生了软件工程中臭名昭著的**海森堡 Bug（Heisenbug）**：

- 一条潜伏的并发故障，可能只在 $99.9999\%$ 的常规运行之外、当线程 2 恰好撞进线程 1 两行指令之间仅占 $0.0001\%$ 执行时长的微秒级时间窗口（例如用户恰好按下 `Ctrl+C` 触发异步信号，或网卡恰好收到畸形包触发中断）时才会引爆。
- 本地压测跑一百万次全部绿灯通过；一旦软件发布上线面对一亿名真实用户，每天都会稳定炸雷导致核心服务卡死或数据损毁。
- 最令初学者崩溃的是：当你试图在疑似出错的位置加一行 `printf("debug: x=%d\n", x);` 或者挂载调试器单步跟踪时，由于 `printf` 内部不仅耗时数微秒还会获取标准输出流缓冲区锁（`flockfile(stdout)`），原有的微秒级竞争时序被彻底改变，**Bug 竟然奇迹般地消失了**；等你以为修好了、删掉 `printf` 重新上线，Bug 又立刻原地复活！

> [!important] 本讲核心工程主线：分类学（Learn from Mistakes）+ 驾驭工程（Harness Engineering）
> 既然靠人脑静态穷举交错路径和靠传统黑盒压力测试都无法根除并发 Bug，现代系统工程采取了双管齐下的破局路线：
> 1. **从历史血泪中建立并发 Bug 分类学**：把千奇百怪的并发故障收敛为**死锁（AA 自锁、ABBA 环路）**与**非死锁（数据竞争 Data Race、原子性违反 ABA、顺序违反 BA）**四大标准模式，用严格锁排序（Lock Ordering）、RAII 作用域锁与同步原语建立编码防线；
> 2. **软件工程的本质是 Harness Engineering（驾驭工程）**：“做最坏的假设，做最防御性的编程——没有任何程序员（包括 AI Agent）是信得过的”。通过运行时动态插桩与有向图/偏序图分析工具（**`Lockdep` 动态死锁预测器**与 **`ThreadSanitizer (TSan)` 动态数据竞争检测器**），在**一次完全没有触发卡死或算错结果的普通运行中**，直接揪出潜伏的死锁环路与无偏序并发读写！

下面按四大硬核工程模块展开，并对课堂全套 4 组共 18 个官方 C 语言源码文件逐行拆解与本机实测核验。

---

## 第一部分：真实世界里的并发 Bugs 分类学与 Therac-25 惨案（`therac-25/` 源码剖析）

在动手修锁之前，我们需要先看清真实大型系统里的并发 Bug 究竟长什么样（对应原片 `01:02:16–01:15:30`）。

### 1.1 经典开源软件并发 Bug 实证统计：死锁 vs 非死锁（ABA 与 BA）

2008 年体系结构与系统顶会 ASPLOS 发表了一篇里程碑式的实证研究论文（十年后荣获 2018 ASPLOS Most Influential Paper 影响力大奖）：Shan Lu 等人撰写的 *Learning from Mistakes — A Comprehensive Study on Real World Concurrency Bug Characteristics*。研究团队从当时由全球顶尖系统程序员维护的四大旗舰级开源 C/C++ 项目——**MySQL**（关系型数据库）、**Apache**（Web 服务器）、**Mozilla**（Firefox 浏览器引擎，后来孕育出以并发安全著称的 Rust 语言的团队）和 **OpenOffice**（大型办公套件）——的缺陷库中，随机抽样并人工逐行还原了 **105 个真实发生过的并发 Bugs**。

![并发 Bug 全景分类学与真实开源系统实证分布](os102/concurrency_bugs_taxonomy.svg)
[01:14:28–01:15:30](https://www.bilibili.com/video/BV1Jg96BjE68/?t=4468) 据课堂讲解与 ASPLOS'08 实证研究重绘：105 个真实并发 Bug 先按“线程是否永久卡死等待”切分为死锁（31 例）与非死锁（74 例）；而在 74 例非死锁 Bug 中，高达 97%（72 例）集中于原子性违反（ABA）与顺序违反（BA）两种模式。

沿分类图自顶向下阅读，可以提炼出三条颠覆许多初学者直觉的工业界真相：

| Bug 一级大类 | 抽样总数（占比） | 四大开源项目分布（MySQL / Apache / Mozilla / OpenOffice） | 核心细分模式与本质机理 | 线上危害与排障难度对比 |
| :--- | :--- | :--- | :--- | :--- |
| **死锁 Bug（Deadlock）** | **31 例**（`29.5%`） | `9` / `4` / `16` / `2` | **① AA 型自死锁**：同一线程重入不可重入锁；<br>**② ABBA 型循环等待**：多线程持锁请求顺序成环 | 服务线程永久卡死拒绝响应；但**现场完全静止保留**，挂载 `gdb` 打印各线程栈回溯（`thread apply all bt`）较易定位锁环，动态阶段可用 **`Lockdep`** 提前预测 |
| **非死锁 Bug（Non-Deadlock）** | **74 例**（`70.5%`） | `14` / `13` / `41` / `6` | **① 原子性违反（Atomicity Violation, AV / ABA，约占非死锁 `69%`）**：本该一口气跑完的代码块被他线程中途插入改写共享状态；<br>**② 顺序违反（Order Violation, OV / BA，约占非死锁 `28%`）**：本该 `A` 先于 `B` 发生的跨线程事件在缺乏条件变量/信号量同步时跑成了 `B` 先于 `A` | **占全部并发 Bug 超七成，且高达 `97%` 都是 AV 或 OV！** 往往由底层**数据竞争（Data Race）**或锁粒度过细引发，会导致静默账目错乱、内存损坏（UAF）、权限绕过甚至物理世界伤亡，死后第一现场早已被覆盖，极难靠事后日志复盘 |

为什么非死锁 Bug 中 **97%** 都逃不出“原子性违反（ABA）”和“顺序违反（BA）”这两个模子？蒋老师在课堂上给出了直击本质的心理学与语言设计归因：

1. **“互斥锁失职”导致原子性违反（AV / ABA）**：人类作为顺序生物，写下连续两行代码 `if (ptr != NULL) { use(*ptr); }` 时，潜意识默认这两行是一个不可分割的原子块 `A`。如果程序员忘了给共享变量加互斥锁（触发底层 **Data Race 数据竞争**），或者虽然给每一步单独加了小锁、却在两步之间把锁放开了，另一个线程的操作 `B`（例如 `ptr = NULL`）就会强势插入两步中间，形成 `A1 -> B -> A2` 的 **ABA 穿插**，直接炸毁第一行刚检查通过的前置条件！
2. **“同步原语失职”导致顺序违反（OV / BA）**：即便程序员记住了给每个临界区上锁，**互斥锁也只能保证“两个操作不重叠（要么 `A -> B`，要么 `B -> A`）”，绝不能保证“`A` 一定发生在 `B` 之前”**！凡是需要“线程 1 初始化完对象 `A` 之后，线程 2 才能读取或销毁对象 `B`”的因果依赖，一旦漏写或写错了条件变量 / 信号量 / `join`，调度器只要让线程 2 先跑，就会触发 `B -> A` 的 **BA 倒置**。

为了让你直观感受到一个未受保护的并发状态机在真实世界中能造成多么恐怖的破坏，我们先来看软件工程史上最惨痛的并发灾难——**Therac-25 放射治疗仪杀人事件**。

---

### 1.2 软件工程史上最惨痛的并发灾难：Therac-25 事件（1985–1987）

我们在 C/C++ 标准里常听说“数据竞争与竞态条件属于未定义行为（Undefined Behavior，简称 UB）”，编译器教材常调侃 UB 意味着“程序就算发射了核弹也符合标准”。而在 1985 年至 1987 年的北美医院里，由加拿大原子能有限公司（AECL）研制的 **Therac-25 医用直线加速器**，真的因为一个事件驱动并发竞态 Bug，向患者体内射出了超过正常治疗剂量百倍以上的致命高能电子束，造成**至少 6 名癌症患者在极度痛苦的急性辐射灼伤中死亡**、多人终身重度致残（对应原片 `01:02:36–01:09:28`，经典调查文献为 Nancy Leveson 与 Clark Turner 1993 年发表于 *IEEE Computer* 的长文 *An Investigation of the Therac-25 Accidents*）。

![Therac-25 医用直线加速器实物与事故背景课堂投影片](os102/therac25_machine_slide.png)
[01:02:45–01:03:25](https://www.bilibili.com/video/BV1Jg96BjE68/?t=3765) 课堂投影片展示的 Therac-25 放射治疗仪机架与治疗床：上方机头内的射线源需要配合机械转盘上的束流匀整器（Beam Flattener）精确控制射入人体深部病灶的辐射剂量；左侧黑板仍保留着前一节推导的 `lock(A) -> Read(sum) -> Write(sum)` 跨线程同步关系图。

#### 双模式物理结构与三条铁律般的安全不变量

Therac-25 是一台双模式医用直线加速器，支持两种截然不同的工作模式：

1. **低能电子束模式（`Electron (Low)` Mode）**：直接发射低电流、低能量的电子束用于浅表组织照射或拍片扫描定位。由于束流本身能量较低，**不需要**在光路下方放置金属衰减部件，机械转盘会将**束流匀整器（Beam Flattener）撤出光路（`Off` / `RETRACTED`）**。
2. **高能 X 射线模式（`X-Ray (High)` Mode，高达 `25 MeV`）**：用于烧灼人体深部肿瘤。为了产生穿透性的 X 射线并把极高强度的束流均匀摊平到安全剂量，加速器会将电子束电流放大上百倍，同时**必须通过步进电机把厚重的金属靶与束流匀整器（Beam Flattener）旋转滑入射线源正下方（`On` / `INSERTED`）**！

一旦机器处于 `25 MeV` 高能模式，而束流匀整器却没有遮挡在光路中央，高密度原始高能束流就会像激光切割机一样直接射穿患者身体组织（幸存与遇难患者生前描述“瞬间感受到剧烈的电击与体内灼烧爆裂感”）。用形式化断言写出这台机器在任何时刻开启射线源（`beam_on == true`）时必须满足的三条**安全不变量（Safety Invariants）**：

```python
assert mode in [Electron(Low), XRay(High)]
assert beam_flattener in [On, Off]
assert not (mode == XRay(High) and beam_flattener == Off)
```

既然安全条件只有短短三行逻辑，为什么经过专业工程师开发和医院验收的 Therac-25 会打破第三条致命不变量？

关键在于**物理世界的机械运动不是瞬间完成的原子函数调用**！在单线程顺序程序的错觉里，执行完 `mode = MODE_XRAY;`，模式似乎“立刻就切好了”。但在物理世界里，沉重的金属匀整器由电机驱动滑入光路，**整整需要大约 8 到 10 秒钟的异步机械行程**！在这 8～10 秒的异步时间窗口内，操作员面前的键盘输入线程并没有被锁定，共享状态变量与后台电机线程、安全监控线程并发交织在一起。

---

### 1.3 `therac-25/therac25.c` 官方模拟器四线程架构逐行精讲

为了在终端里直观重现这场历史悲剧，蒋老师在课堂演示包 `therac-25/` 中提供了一套完整的 ANSI 字符界面多线程模拟器 `therac25.c`（共 419 行，基于课程轻量级线程库 `thread.h` / `thread-sync.h` 实现）。我们把它的共享状态、四个并发线程以及竞态引爆链路逐块拆开精读。

#### 第一块：全局共享状态变量与物理行程常量（`therac25.c` 第 38–56 行）

这段代码定义了模拟器的物理时间常数以及四个线程共享的 6 个状态变量：

```c
// ── Mode constants ───────────────────────────────────────────
enum { MODE_ELECTRON = 0, MODE_XRAY = 1 };

// Beam flattener travel: 0 = retracted (electron), 100 = inserted (xray)
#define FLATTENER_RETRACTED 0
#define FLATTENER_INSERTED  100
#define FLATTENER_SPEED     1    // units per step; 100 steps * 100ms ≈ 10s travel

// ── Shared state ─────────────────────────────────────────────
int mode           = MODE_ELECTRON;   // current commanded mode
int flattener_pos  = FLATTENER_RETRACTED;
bool beam_on       = false;
bool malfunction   = false;
bool continued     = false;  // operator pressed "continue" after malfunction
bool fatal         = false;  // lethal dose delivered

mutex_t lk = MUTEX_INIT();
cond_t  cv = COND_INIT();
```

注意这里的物理建模参数：`flattener_pos` 取值范围为 `[0, 100]`，`0` 代表匀整器完全撤出（`RETRACTED`），`100` 代表完全滑入光路到位（`INSERTED`）。每次步进移动 `1` 个单位并休眠 `100 ms`，走完全程恰好需要 $100 \times 100\text{ ms} = 10\text{ s}$。

在 `main()` 函数（第 410–419 行）中，程序将终端设为非阻塞无回显模式（`~(ICANON | ECHO)`），随后一口气通过 `spawn()` 启动了四个并发运行的线程：

- `flattener_thread`：模拟步进电机驱动金属匀整器缓慢移向目标位置；
- `display_thread`：以约 7 FPS（每帧 `150 ms`）构建内存帧缓冲 `framebuf_t` 并原子刷新终端机器剖面图；
- `input_thread`：每 `50 ms` 用 `select()` 轮询操作员按键（`e` 切低能电子模式、`x` 切 25 MeV 高能 X 射线模式、`b` 开火、`o` 关火、`c` 在故障暂停后强行继续、`q` 退出）；
- `monitor_thread`：每 `10 ms` 监控一次模式切换序列，复刻真实 Therac-25 中因快速切换模式导致陈旧配置标志残留的 `Malfunction 54` 竞态状态机。

#### 第二块：异步机械运动线程 `flattener_thread`（第 176–194 行）

请仔细阅读下面 19 行电机线程代码——它不仅展示了“软件指令立即返回、物理部件在未来才到位”的异步鸿沟，甚至在模拟器代码自身里还藏着一个绝佳的“找茬彩蛋”：

```c
// ── Flattener motor thread ───────────────────────────────────
void flattener_thread(int id) {
    while (1) {
        mutex_lock(&lk);
        int target = (mode == MODE_XRAY) ? FLATTENER_INSERTED : FLATTENER_RETRACTED;
        mutex_unlock(&lk);

        // Move toward target
        if (flattener_pos < target) {
            flattener_pos += FLATTENER_SPEED;
            if (flattener_pos > target) flattener_pos = target;
        } else if (flattener_pos > target) {
            flattener_pos -= FLATTENER_SPEED;
            if (flattener_pos < target) flattener_pos = target;
        }

        usleep(100000); // 100ms per step
    }
}
```

> [!warning] 源码级显微镜彩蛋：Vibe Coding 的模拟器自己也写出了一个 Data Race！
> 蒋老师在课堂上提到（`01:04:25`）这份 `therac25.c` 是完全交给 AI 生成（Vibe Coding）的教具，“没有一行代码是我手写的”。如果我们用本讲稍后学习的 **数据竞争（Data Race）** 标准去审计上面这段代码，立刻就能抓出一个真实的数据竞争：
> - 在 `display_thread`（第 205 行）、`input_thread`（第 345、359 行）和 `monitor_thread`（第 395、402 行）中，读取 `flattener_pos` 时全部乖乖持有了互斥锁 `mutex_lock(&lk)`；
> - 唯独在上面的 `flattener_thread` 中，AI 在第 180 行读完 `mode` 后**提前执行了 `mutex_unlock(&lk)`**，紧接着在第 183–190 行**完全不持锁的情况下直接读写全局变量 `flattener_pos += FLATTENER_SPEED`**！
>
> 这恰好印证了蒋老师贯穿全讲的核心论断：**无论是人类程序员还是 AI Agent，在脱离自动化检测工具（如 ThreadSanitizer）裸写并发代码时都是不可信任的！**

#### 第三块：状态机竞态检测线程 `monitor_thread` 与操作员输入线程 `input_thread`（第 330–408 行）

再看复刻历史事故核心链路的 `monitor_thread` 与 `input_thread` 关键源码：

```c
// ── Input thread (excerpt: lines 330–369) ────────────────────
void input_thread(int id) {
    while (1) {
        int ch = read_key();
        if (ch < 0) continue;

        mutex_lock(&lk);
        switch (ch) {
        case 'e': mode = MODE_ELECTRON; break;
        case 'x': mode = MODE_XRAY;     break;
        case 'b':
            if (!malfunction) {
                beam_on = true;
                if (mode == MODE_XRAY && flattener_pos < FLATTENER_INSERTED) {
                    fatal = true;
                }
            }
            break;
        case 'o': beam_on = false; break;
        case 'c':
            if (malfunction && !continued) {
                // Operator "continues" past the error — the fatal mistake.
                // Habit from frequent false alarms. Beam fires immediately
                // with whatever (wrong) state the machine is in.
                continued = true;
                malfunction = false;
                beam_on = true;
                if (mode == MODE_XRAY && flattener_pos < FLATTENER_INSERTED) {
                    fatal = true;
                }
            }
            break;
        case 'q': restore_term(); exit(0);
        }
        mutex_unlock(&lk);
    }
}

// ── Monitor thread: detects the race condition (lines 377–408) ──
void monitor_thread(int id) {
    int prev_mode = MODE_ELECTRON;
    int xray_phase = 0; // 0=idle, 1=saw first X-Ray, 2=saw Electron after X-Ray

    while (1) {
        mutex_lock(&lk);
        int m = mode;

        if (prev_mode != m) {
            if (m == MODE_XRAY && xray_phase == 0) {
                xray_phase = 1; // First X-Ray selection
            } else if (m == MODE_ELECTRON && xray_phase == 1) {
                xray_phase = 2; // Back to Electron while flattener moving
            } else if (m == MODE_XRAY && xray_phase == 2) {
                // Second X-Ray while flattener still in transit → BUG
                if (flattener_pos < FLATTENER_INSERTED && !malfunction) {
                    malfunction = true;
                }
                xray_phase = 0;
            }
        }

        // Reset tracker once flattener reaches target
        if (flattener_pos >= FLATTENER_INSERTED) {
            xray_phase = 0;
        }

        prev_mode = m;
        mutex_unlock(&lk);
        usleep(10000);
    }
}
```

结合真实历史中 PDP-11 汇编系统的键盘录入任务（`Datent`）与磁铁/转盘控制任务（`Magnet` / `Hand`），我们沿着下图完整走一遍 **6 秒内杀死患者的五步状态转移轨迹**：

![Therac-25 放射治疗仪杀人竞态完整时序推演](os102/therac25_race_timeline.svg)
[01:03:30–01:05:35](https://www.bilibili.com/video/BV1Jg96BjE68/?t=3810) 据课堂讲解与 `therac25.c` 状态机重绘：横向沿时间轴追踪 $t=0\text{ s}$ 至 $t=6\text{ s}$，纵向对比操作员按键、机械匀整器位置 `flattener_pos`、监控状态机 `xray_phase` 与物理射线输出四条泳道的耦合变迁。

1. **初始态（$t = 0\text{ s}$）**：机器处于低能定位模式 `mode = MODE_ELECTRON`，匀整器撤在外部 `flattener_pos = 0`，`xray_phase = 0`，`beam_on = false`。
2. **第一步：首次误选高能 X 射线模式（$t = 1\text{ s}$，按下 `x`）**：
   - `input_thread` 将 `mode` 改为 `MODE_XRAY`；
   - `flattener_thread` 读到 `target = 100`，开始以每秒 `10%` 的速度驱动金属匀整器缓慢向光路中央滑入（需 10 秒才能走完）；
   - `monitor_thread` 观测到 `prev_mode != m`，将状态推进为 `xray_phase = 1`（对应真实 Therac-25 中在首次设置高能参数后置位了一个全局“数据录入已完成”标志，且在 8 秒转盘旋转循环中不再重新轮询键盘对顶层模式字段的编辑修改！）。
3. **第二步：操作员发现选错，迅速切回低能电子模式（$t = 3\text{ s}$，按下 `e`）**：
   - 熟练的医院技师在真实终端上只需按“上方向键”就能在 2 秒内把 `X` 改回 `E`。此时 `flattener_pos` 才走到约 `25%`；
   - `mode` 变回 `MODE_ELECTRON`，电机调头往回撤（`25% -> 15%`），`monitor_thread` 进入 `xray_phase = 2`（陈旧配置标志依然残留，因为只有当 `flattener_pos >= 100` 完全到位时第 402 行才会重置 `xray_phase = 0`！）。
4. **第三步：操作员再次切回高能 X 射线模式，引爆 `MALFUNCTION 54`（$t = 4\text{ s}$，再次按下 `x`）**：
   - 此时 `flattener_pos` 远小于 `100`（课堂实操画面停在 `63%`），`monitor_thread` 命中分支 `m == MODE_XRAY && xray_phase == 2 && flattener_pos < 100`，当场置 `malfunction = true`，屏幕弹出红色暂停框 **`MALFUNCTION 54 / Treatment paused.`**！

![课堂实操 therac25 模拟器阶段一：触发 MALFUNCTION 54 暂停](os102/therac25_sim_malfunction54.png)
[01:06:35–01:06:42](https://www.bilibili.com/video/BV1Jg96BjE68/?t=3995) 课堂实操 `therac25` 阶段一原片画面：右侧终端显示当前模式已是红色的 `X-RAY (HIGH ENERGY) 25 MeV`，但机械剖面图中黄色滑块仍在半途（`Flattener: MOVING... 63%`），下方弹出红色 `MALFUNCTION 54` 暂停框并提示按 `'c'` 继续。

5. **第四步：致命的人机交互叠加——按下 `c`（Continue）强行开火（$t = 6\text{ s}$）**：
   - 既然系统都已经检测到异常并弹出了 `MALFUNCTION 54` 暂停，为什么还是会死人？
   - 因为 Therac-25 的软件系统平时充斥着大量无伤大雅的轻微校验告警，且只显示冷冰冰的故障编号 `MALFUNCTION 1`～`64`（在操作手册里 `Malfunction 54` 甚至只被轻描淡写地注释为 `"dose input 2 error"`，没有任何“匀整器未就位、严禁继续”的警示！）。医院技师每天遇到几十次故障码，早就养成了**下意识按 `P`（Proceed，模拟器中对应 `'c'` Continue）跳过告警继续治疗**的肌肉记忆！
   - 看 `input_thread` 第 355–361 行：一旦按下 `'c'`，软件居然没有重新校验安全不变量 `!(mode == MODE_XRAY && flattener_pos < 100)`，而是直接执行 `malfunction = false; beam_on = true;`！此时匀整器仅移动到 `83%`，尚未遮住光路中央，25 MeV 高能射线源瞬间全功率开火直击患者（`fatal = true`）！

![课堂实操 therac25 模拟器阶段二：按下 c 后匀整器仅 83% 时发射致死剂量](os102/therac25_sim_fatal_overdose.png)
[01:06:42–01:06:55](https://www.bilibili.com/video/BV1Jg96BjE68/?t=4002) 课堂实操 `therac25` 阶段二原片画面：蒋老师按下 `c` 键的瞬间，黄色匀整器滑块仅走到 `83%`（`MOVING... 83%`），红色射线束（`SOURCE` 右侧红色条带）已在无保护状态下直接射向 `PATIENT`，触发 `FATAL RADIATION OVERDOSE DELIVERED!` 致命过量告警。

---

### 1.4 第二个计数器溢出竞态与“软件定义一切”的底线安全启示

更令人脊背发凉的是（对应原片 `01:08:35–01:09:28`），上面这个 8 秒编辑窗口 Bug **甚至不是 Therac-25 唯一的杀人并发 Bug**！在卡车把第一批事故机器拉回整改期间，加拿大雅基马山谷纪念医院又发生了新一轮致命辐射事故，调查人员揪出了**第二个经典的单字节计数器溢出数据竞争（Tyler / Yakima 事故，`Set-Up Test` 变量 `Class3` Bug）**：

- 后台安全自检例程用一个 **8 位无符号整数（1 Byte，范围 `0..255`）** 变量 `Class3` 表示转盘与准直器是否需要重新校验：`Class3 == 0` 代表“硬件一切就绪，允许开火”；`Class3 != 0` 代表“尚未就绪，禁止开火”。
- 每跑一轮不通过的检查循环，代码不是把该标志赋值为固定的 `1`（`Class3 = 1;`），而是偷懒写成了自增 **`Class3++;`**！
- 每隔 256 次循环（大约几秒钟），`Class3` 就会从 `255` **整数溢出回绕成 `0`**！如果操作员**恰好在 `Class3` 溢出等于 `0` 的那几毫秒瞬间**按下固定参数的命令键，并发线程读到 `Class3 == 0`，就会误以为所有机械附件均已安全就位，直接跳过整套光路安全设置发射致命高能电子束！

> [!note] 延伸思考：为什么老一代 Therac-20 没死过人？“软件定义”时代的底线安全
> 最具讽刺意味的工程对比在于：Therac-25 的许多 PDP-11 并发控制代码其实是直接从前代产品 **Therac-20** 继承过来的，**前代 Therac-20 的软件里同样存在一模一样的并发竞态 Bug，却从未杀死过任何患者！**
> - **Therac-20（硬件定义安全底线）**：保留了独立于计算机之外的**纯物理硬件互锁电路（Hardware Interlock）**。一旦微动开关检测到“高能电流开启”与“金属匀整器未压住到位开关”同时成立，硬件电路就像不可绕过的物理断言失败（Assertion Failure）一样**直接熔断保险丝断电停机**（医院技师只觉得 Therac-20 偶尔会莫名其妙烧保险丝需要手工重启，但患者毫发无伤）。
> - **Therac-25（软件定义一切的有损投影）**：为了削减硬件成本，设计者拆掉了所有物理互锁电路，盲目自信地用软件全部接管安全校验。正如蒋老师在课堂上总结的：**“软件是物理世界需求与过程在信息世界里的投影，而这个投影往往是有损的”**——几个孤立的布尔变量根本没有完整覆盖物理部件“正在移动半途中”的连续中间态。最终 FDA 强制要求 AECL 召回所有机器，加装了**完全独立于主控软件的硬件电离室剂量急停电路**才彻底终结惨剧。这一教训直指今天的自动驾驶（AEB 紧急制动误触发高速追尾 vs 漏触发碰撞的两难）与具身智能机器人的底线安全设计。

### 自测

1. **海森堡 Bug 与状态空间估算**：假设两个并发线程各执行 $K = 4$ 条互不相同的内存读写指令，在不违反各自程序序的前提下，共有多少种全局指令交错序列？为什么在疑似有竞态的临界区前加一行 `printf("check\n");` 往往会让原本偶发的错误立刻“消失”，却并没有修好 Bug？
2. **Therac-25 安全不变量修复**：在官方模拟器 `therac25.c` 中，除了修复 `flattener_thread` 在锁外修改 `flattener_pos` 的数据竞争外，如果要求你在软件层为 `input_thread` 的 `'b'`（Beam ON）与 `'c'`（Continue）出口加上一道不可绕过的防御性不变量门禁（模拟硬件互锁语义），应该如何改写判定条件，才能保证无论 `monitor_thread` 状态机如何错乱，都绝不发生 `fatal = true`？

### 参考解答

1. **交错数计算与海森堡效应机理**：
   - 代入公式 $N_{\text{schedules}}(2, 4) = \frac{(2 \times 4)!}{(4!)^2} = \frac{8!}{24 \times 24} = \frac{40320}{576} = 70$ 种全局交错。即便只有 2 个线程各 4 条指令就有 70 种交错，一旦指令数上升到几十条即呈天文数字增长。
   - **易错直觉**：以为加了 `printf` 后程序输出正确就是“编译器缓存刷新好了”。真实原因是 `printf` 内部不仅要格式化字符串、发起系统调用，还会获取 `libc` 标准输出流的内部互斥锁（`flockfile`），其耗时（微秒至毫秒级）比普通寄存器/内存读写（纳秒级）慢三到四个数量级，相当于人为插入了一道重型串行化屏障，把原本撞入微秒级危险窗口的调度交错挤开了；一旦在生产环境关闭调试日志，微秒级危险窗口立刻重现。
2. **`therac25.c` 软件层互锁门禁修复**：
   - **致命漏洞定位**：原代码第 344 行（`case 'b'`）和第 358 行（`case 'c'`）是**先无条件置 `beam_on = true;`**，然后再用 `if (mode == MODE_XRAY && flattener_pos < FLATTENER_INSERTED) fatal = true;` 去“事后宣布患者死亡”！同时在匀整器撤出或滑入过程中，也未在电机移动时强制切断已开启的高能束流。
   - **正确互锁改写**：① 在 `flattener_thread` 中将 `flattener_pos` 的更新与安全联锁一并放入 `mutex_lock(&lk)` 临界区内：只要 `mode == MODE_XRAY && flattener_pos < FLATTENER_INSERTED`，强制令 `beam_on = false`；② 在 `input_thread` 的 `'b'` 和 `'c'` 分支中，将开启束流的前置守卫改为**硬性物理状态校验**：仅当 `!(mode == MODE_XRAY && flattener_pos != FLATTENER_INSERTED)` 成立时才允许置 `beam_on = true`，否则拒绝点火并保持停机态。

---

## 第二部分：死锁（AA 死锁与 ABBA 死锁）及破局工程规范（`deadlock/` 源码剖析）

看清并发 Bug 的全景版图与破坏力之后，我们正式攻坚第一大类并发故障——**死锁（Deadlock）**（对应原片 `00:02:54–00:30:30`）。

### 2.1 死锁的严格定义与 `aa-deadlock.c` 自锁死剖析

维基百科给出了一句极其精准、连一字都不能删减的死锁形式化定义（课堂投影片首屏原话）：

> **Deadlock**: *A deadlock is a state in which each member of a group is waiting for another member, **including itself**, to take action.*
> （死锁是系统的一种状态：在一个集合中，每一个成员都在等待该集合中的另一个成员——**包括等待它自己**——采取行动释放资源。）

![死锁严格定义与现实世界环形公交车死锁课堂投影片](os102/deadlock_bus_gridlock_slide.png)
[00:03:05–00:03:55](https://www.bilibili.com/video/BV1Jg96BjE68/?t=185) 课堂投影片展示的欧洲街头加长红色公交车环岛死锁实拍图：四辆铰接式长公交车围绕环岛首尾咬合，每辆车的车头都被前一辆车的车尾堵死，没有任何一辆车能向前挪动半米，直观诠释了集合内成员循环等待的死锁终态。

请特别留意定义中看似不起眼的三个词——**`including itself`（包括它自己）**！难道一个线程还能自己等自己等到天荒地老吗？不仅能，而且这是内核与大型服务端项目里高频踩坑的 **AA 型死锁（Self-Deadlock）**。

#### 官方源码逐行精读：`deadlock/aa-deadlock.c`（全 20 行）

下面完整贴出课堂演示包 `deadlock/aa-deadlock.c` 的官方源码，它的作用是在单工作线程中演示对同一把默认 POSIX 互斥锁连续加锁两次的后果：

```c
#include <thread.h>
#include <thread-sync.h>

mutex_t lock = MUTEX_INIT();

void T_lock(void *arg) {
    mutex_lock(&lock);
    printf("Thread %ld acquired lock\n", (long)arg);

    // 同一个线程再次获取同一把锁 → 死锁
    mutex_lock(&lock);
    printf("Thread %ld acquired lock again (never reached)\n", (long)arg);

    mutex_unlock(&lock);
    mutex_unlock(&lock);
}

int main() {
    spawn(T_lock);
}
```

我们在本机隔离环境中编译并运行该程序（以及对照课堂原片 `00:05:55` 的现场运行），观察它的输入、锁状态变化与可核对输出：

1. **初始状态**：全局互斥锁 `lock`（底层即 `pthread_mutex_t`，采用默认属性 `PTHREAD_MUTEX_DEFAULT` / `PTHREAD_MUTEX_NORMAL` 初始化）处于 `Unlocked`（未锁定）状态。
2. **第一次加锁（第 7–8 行）**：线程 1 调用 `mutex_lock(&lock)`，原子地将锁状态置为 `Locked`，终端立即输出第一行日志：`Thread 1 acquired lock`。
3. **第二次重入加锁（第 11 行）**：同一线程 1 在尚未调用 `mutex_unlock(&lock)` 的情况下，再次执行 `mutex_lock(&lock)`。由于标准互斥锁**不记录持有者递归计数**，它只看见“锁当前处于 `Locked` 状态”，于是将线程 1 挂入内核 `futex` 等待队列休眠，苦苦等待当前持锁者调用 `unlock` 唤醒自己——可当前持锁者偏偏就是刚刚睡过去的线程 1 自己！第 12 行的 `acquired lock again` 永远无法到达，进程永久挂起。

![课堂编译运行 aa-deadlock 现场自锁死挂起画面](os102/aa_deadlock_terminal_hang.png)
[00:05:55–00:06:35](https://www.bilibili.com/video/BV1Jg96BjE68/?t=355) 课堂终端实操 `./aa-deadlock` 现场画面：打印出 `Thread 1 acquired lock` 后黑色块状光标永久静止在下一行行首，单线程将自己彻底锁死。

#### 深度追问：为什么 POSIX 默认互斥锁不设计成“可重入计数锁”？真实系统中怎么会犯这种错？

初学者看到 `aa-deadlock.c` 往往会发笑：“谁会在隔着两行的地方傻乎乎地 `lock` 同一把锁两次？而且标准库为什么不给锁加一个 `owner_tid` 和 `count++` 计数器做成可重入锁（Reentrant Mutex）呢？”

蒋老师在课堂黑板上（`00:04:15–00:10:18`）从底层设计哲学与真实系统复杂性两个维度给出了透彻解答：

1. **为什么默认互斥锁故意设计成不可重入（Non-Reentrant）？**
   虽然 POSIX 确实提供了可选的 `PTHREAD_MUTEX_RECURSIVE`（Java 的 `synchronized` 也是可重入的），但在系统级 C/C++/Rust/Go（`sync.Mutex` 同样严格不可重入！）中，**不可重入是刻意为之的保护机制**！因为一个函数之所以获取互斥锁，是为了在临界区中间**临时打破数据结构的不变量**（例如双向链表改了一半指针，`prev->next` 还没接好），直到 `unlock` 前一刻才把不变量恢复。如果允许同一个线程在链表指针还处于断裂半成品状态时，通过递归或回调“合法重入”另一段假定链表完好无损的临界区函数，虽然不会死锁，却会直接引发静默内存踩踏！默认不可重入能在第一时间把隐藏的层级混乱暴露出来。
2. **真实系统踩中 AA 死锁的两大隐蔽通道**（对照下方示意图）：
   - **通道一：跨文件多层函数封装与异步信号/回调重入**。在百万行规模的代码库中，`service.c` 的 `transfer()` 拿了账户锁 `acct_lock`，调用了 `audit.c` 注册的通用状态变更回调钩子，钩子内部为了查询最新余额又调用了 `account.c` 的公共接口 `get_balance()`——而 `get_balance()` 内部第一行就是 `mutex_lock(&acct_lock)`！同理，若线程正在 `malloc()` 内部持有堆分配器锁时，用户按下 `Ctrl+C` 触发 `SIGINT` 信号，操作系统直接借用当前线程栈跳进信号处理函数 `sig_handler()`，只要你在 `sig_handler()` 里调了 `printf` 或 `malloc` 试图再拿同一把锁，当场原地 AA 自死锁！
   - **通道二（操作系统内核最高频死穴）：内核中断处理程序重入同一把自旋锁，忘记 `spin_lock_irqsave` 关中断！**

![AA 型自死锁的两大真实系统触发路径与修复](os102/aa_deadlock_reentrancy_irq.svg)
[00:08:50–00:10:18](https://www.bilibili.com/video/BV1Jg96BjE68/?t=530) 据课堂讲解补充示意：左侧展示用户态跨模块封装、回调函数与信号处理程序引发的隐式重入；右侧展示操作系统内核中线程持自旋锁期间未关本核中断（`IF=1`），被同核硬件 IRQ 抢占后在中断服务例程（ISR）中再次 `spin_lock` 导致整颗 CPU 核 100% 原地死循环自旋的致命链路，以及 `spin_lock_irqsave` 关中断正解。

> [!important] 内核并发铁律：凡与中断上下文共享的自旋锁，必须使用 `spin_lock_irqsave`！
> 仔细推演上图右侧的内核死锁现场，这是操作系统实验与面试的必考杀手锏：
> - 假设内核进程上下文在 **CPU 0** 上调用普通 `spin_lock(&tty_lock)`（仅将内存锁字原子置为 `1`，**未关闭 CPU 0 的硬件中断响应标志 `IF`**）去读取串口缓冲区；
> - 恰在持锁半途，串口/网卡硬件触发外部中断（IRQ），**CPU 0 立即暂停当前内核线程**，将寄存器压栈并跳转到中断处理程序 `isr()`；
> - `isr()` 为了把新收到的字节塞进同一个缓冲区，也在 **CPU 0** 上调用 `spin_lock(&tty_lock)`，进入 `while (atomic_xchg(&tty_lock, 1) == 1) ;` 忙等自旋！
> - **绝境诞生**：在其它核持锁的场景下，自旋等待几百纳秒等对方核释放即可；但此刻持有 `tty_lock` 的正是**被压在同一个 CPU 0 栈底、必须等 `isr()` 执行完 `iret` 返回后才能恢复运行的那个内核线程**！`isr()` 不拿到锁就永不返回，栈底线程不恢复就永不解锁，整颗 CPU 0 当场永久冻死！
> - **唯一正解**：使用 `spin_lock_irqsave(&tty_lock, flags)`——**在获取自旋锁之前先在当前 CPU 核关闭硬件中断（`cli`）并保存原中断状态**，待 `spin_unlock_irqrestore(&tty_lock, flags)` 释放锁之后再开中断，从物理根源上斩断同核中断重入路径！

---

### 2.2 ABBA 型死锁：哲学家就餐（`abba-deadlock.c`）与双锁反转推演

当涉及两把及以上的互斥锁时，最经典的死锁形态就是 **ABBA 型循环等待死锁**（对应原片 `00:10:21–00:12:25`）。我们先精读课堂演示包中的 `deadlock/abba-deadlock.c`（全 31 行）：

```c
#include <thread.h>
#include <thread-sync.h>

#define N 5

mutex_t avail[N];

void T_philosopher(int id) {
    int lhs = (id + N - 1) % N;
    int rhs = id % N;

    while (1) {
        mutex_lock(&avail[lhs]);
        mutex_lock(&avail[rhs]);

        printf("Philosopher %d is eating\n", id);

        mutex_unlock(&avail[lhs]);
        mutex_unlock(&avail[rhs]);
    }
}

int main() {
    for (int i = 0; i < N; i++) {
        mutex_init(&avail[i]);
    }

    for (int i = 0; i < N; i++) {
        spawn(T_philosopher);
    }
}
```

注意课程线程库 `thread.h` 的一个小细节：`spawn(fn)` 传入线程函数的 `id` 是**从 `1` 开始递增的线程编号（`1, 2, ..., 5`）**！因此对于 `N = 5` 位哲学家，每个线程计算的左右叉子下标 `(lhs, rhs)` 如下表所示：

| 哲学家线程 `id` | 左手叉子 `lhs = (id + 4) % 5` | 右手叉子 `rhs = id % 5` | 该线程的持锁请求有向边（先拿 → 后求） |
| :---: | :---: | :---: | :---: |
| `id = 1` | `0` | `1` | $\text{avail}[0] \to \text{avail}[1]$ |
| `id = 2` | `1` | `2` | $\text{avail}[1] \to \text{avail}[2]$ |
| `id = 3` | `2` | `3` | $\text{avail}[2] \to \text{avail}[3]$ |
| `id = 4` | `3` | `4` | $\text{avail}[3] \to \text{avail}[4]$ |
| `id = 5` | `4` | `0` | $\text{avail}[4] \to \text{avail}[0]$（**逆序回边！**） |

在本机隔离运行 `./abba-deadlock` 时，前几毫秒往往还能欢快地打印出几十行 `Philosopher 1 is eating`、`Philosopher 3 is eating`（因为只要有任何一位哲学家手快一口气拿齐两把叉子吃完放下，其他人就能继续转起来）；然而只要运行短短一两秒，一旦调度器恰好让 5 个线程都执行完第 13 行 `mutex_lock(&avail[lhs])`、各自攥紧左手的叉子，5 把叉子全部被占满，紧接着所有人同时阻塞在第 14 行等待右手邻居手里的叉子：

$$\text{P}_1 \text{ 等 } \text{P}_2 \to \text{P}_2 \text{ 等 } \text{P}_3 \to \text{P}_3 \text{ 等 } \text{P}_4 \to \text{P}_4 \text{ 等 } \text{P}_5 \to \text{P}_5 \text{ 等 } \text{P}_1$$

整个终端输出瞬间戛然而止，5 个线程永久卡死在环形等待之中！

在日常后端与内核业务代码里，我们不会去写哲学家吃饭，但极其容易写出它的二元同构体——**双对象并发交换/转账函数 `swap(i, j)`**：

```c
// 极易引发 ABBA 死锁的典型业务代码：并发交换槽位 i 与槽位 j（或从账户 i 转账给账户 j）
void swap_buggy(int i, int j) {
    mutex_lock(&lk[i]);
    mutex_lock(&lk[j]);
    // 交换 data[i] 与 data[j] ...
    mutex_unlock(&lk[j]);
    mutex_unlock(&lk[i]);
}
```

只要线程 `T1` 调用 `swap_buggy(1, 2)`（先锁 `lk[1]` 再求 `lk[2]`，即 `A -> B`），与此同时线程 `T2` 调用 `swap_buggy(2, 1)`（先锁 `lk[2]` 再求 `lk[1]`，即 `B -> A`），只要 `T1` 拿稳 `lk[1]` 的同一时刻 `T2` 拿稳了 `lk[2]`，经典的 **ABBA 双锁反转死锁**就当场成型！还要警惕隐藏的特殊边界：如果外部调用者传入了 `swap_buggy(1, 1)`（自己转给自己，`i == j`），这段代码甚至会瞬间退化为我们刚讲完的 **AA 自死锁**！

---

### 2.3 Coffman 死锁四个必要条件与唯一大规模可落地的工程破局：严格锁排序（Lock Ordering）

既然看清了死锁的成因，怎样从系统架构上彻底消灭死锁？1971 年 Edward G. Coffman Jr. 等人在经典论文 *System Deadlocks* 中提出了死锁产生的**四个必要条件（Coffman Conditions）**。蒋老师在课堂上用极简的“桌子上放钥匙”物理模型把这四条拆解得一清二楚（对应原片 `00:12:26–00:24:22`）：

![ABBA 双锁反转死锁时序与 Coffman 四个必要条件破除代价对照](os102/abba_deadlock_and_coffman.svg)
[00:10:22–00:14:30](https://www.bilibili.com/video/BV1Jg96BjE68/?t=622) 据课堂例子重绘：左上展示 `swap(1, 2)` 与 `swap(2, 1)` 交叉持锁撞入死锁窗口的四拍时序；左下展示 `abba-deadlock.c` 中 5 号哲学家闭合的 `F4 -> F0` 逆向等待边；右侧逐条对比打破 Coffman 四个必要条件在真实软件工程中的可行性与性能代价。

> [!note] 课堂插曲：警惕碎片化二手中文语料与正确的知识溯源习惯
> 在原片 `00:15:25–00:18:50`，蒋老师现场点开了某中文百科的“死锁”词条作为反面教材——词条充斥着诸如“要合理规划资源分配算法、最大可能避免进程在等待状态下占用资源”之类每一句看似政治正确、实则看完完全不知道代码该怎么写的空洞车轱辘话（甚至顺带展示了 OpenAI `o200k_base` / `o200k_harmony` 分词器词表中因为爬取中文低质网页污染而混入的荒诞长垃圾 Token）。
> **系统学习启示**：面对四个“必要条件”，绝不能停留在背诵名词，而要像系统架构师一样逐条做逻辑取反（`NOT`），核算**在真实 C/Rust/Go 代码里打破每一条究竟要付出什么工程代价**！

我们逐条对 Coffman 四条件取反，看看前三条为什么在高性能共享内存系统中举步维艰：

1. **打破条件 1 `NOT(Mutual-exclusion 互斥)`**：如果资源不需要独占访问，自然没有锁也没有死锁。
   - **怎么落地**：把基于共享内存加锁的代码**推倒重构为无共享的消息传递架构（Message Passing / Actor 模型）**——例如在哲学家问题中取消叉子锁，专门设立一个单线程服务生 `T_waiter` 统一管理所有叉子状态，哲学家通过 `send/receive`（或 Go 语言的 `chan`）向服务生发请求（正是 Go 箴言 *"Do not communicate by sharing memory; instead, share memory by communicating"* 的精髓）。但对于操作系统内核页表、内存分配器等必须多线程原地高频读写共享内存的底层基础设施，完全消灭互斥是不现实的。
2. **打破条件 2 `NOT(Wait-for 持有并等待)`**：不允许手里攥着一把钥匙去等另一把钥匙。
   - **方案 A（一把大锁保平安 Big Lock）**：进入子系统前只抢一把全局巨锁（如早期 Linux 内核的 `BKL, Big Kernel Lock`），一次性垄断全部资源。代价是**多核并行度瞬间跌回单核水平**，64 核服务器跑出 1 核吞吐！
   - **方案 B（`trylock` 拿不到第二把就主动退回第一把）**：不仅代码到处充斥着回退清理分支，而且当两个线程同时拿第一把锁、同时 `trylock` 第二把失败、同时退回再同时重试时，极易陷入**活锁（Livelock：CPU 跑满 100% 疯狂谦让重试，却没有任何线程取得进展）**。
3. **打破条件 3 `NOT(No-preemption 不可抢占)`**：允许高优先级线程强行把别人手里的锁剥夺过来。
   - **为什么极难落地**：别人持有锁的时候，**共享数据结构已经被改了一半**！强行抢走他的锁，就必须把他在临界区里已经执行过的所有内存写入**原子地撤销回滚（Rollback）**——这等价于在通用编程语言里实现**软件/硬件事务内存（Transactional Memory，`atomic { ... }`）**，其运行时日志追踪、冲突检测与不可回滚 I/O 副作用至今仍是成本极高的难题。
4. **打破条件 4 `NOT(Circular-chain 循环等待)` —— 唯一大规模落地的工程皇冠：严格锁排序（Lock Ordering）！**
   - 蒋老师在课堂上指出一个极妙的悖论：死锁的表现就是循环等待，但在四个必要条件中，**真正最容易靠编程规范以零硬件开销彻底打破的，恰恰就是第四条“循环等待”！**

#### 严格锁排序（Lock Ordering）的极值数学证明与代码落地模板

什么叫**严格锁排序（Lock Ordering）**？规则只有一句话：**给系统中所有可能同时持有的锁赋予一个全局唯一的全序编号（例如直接采用锁对象在虚拟内存中的地址 `(uintptr_t)&lock`，或人为定义的层级编号），强制要求任何线程在嵌套获取多把锁时，必须严格按照编号从小到大（`<`）的顺序申请！**（注意：释放锁的顺序不影响死锁，通常按栈式 LIFO 从大到小释放即可。）

为什么只要遵守这条简单规则，无论是 2 把锁还是 5000 把锁，系统就**绝对不可能**发生死锁？我们在课堂黑板推导（`00:24:40–00:26:35`）的基础上给出严谨的**极值归纳证明**：

![严格锁排序与锁组无死锁极值证明](os102/lock_ordering_proof_dag.svg)
[00:24:10–00:26:45](https://www.bilibili.com/video/BV1Jg96BjE68/?t=1450) 据课堂板书推导重绘：左侧展示所有锁（及锁组 Lock Groups）按从小到大单向申请构成的有向无环图（DAG）与“叶锁（Leaf Lock）”工程准则；右侧展示“考察当前已被持有的全局最大编号锁 $L_{\max}$”的三步极值无死锁证明。

用数学符号将这一极值论证形式化：设任意时刻 $t$ 系统中所有活跃线程构成的集合为 $\mathcal{T}$，当前已被某个线程持有的全部锁构成的有限非空集合为 $\mathcal{H}(t)$（若 $\mathcal{H}(t) = \varnothing$，没有任何锁被占用，显然无死锁）。由于有限非空全序集必存在唯一最大值，取出当前已被持有的全局最大编号锁 $L_{\max}$：

$$
L_{\max} = \max_{L \in \mathcal{H}(t)} \operatorname{ord}(L), \qquad T^* = \operatorname{owner}(L_{\max})
$$

- $\mathcal{H}(t)$：时刻 $t$ 系统中处于 `Locked` 状态的锁集合（有限集合）；
- $\operatorname{ord}(L)$：锁 $L$ 在全局锁排序规则下被赋予的唯一全序整数编号（或虚拟内存地址，无量纲序数）；
- $L_{\max}$：时刻 $t$ 所有已被持有的锁中编号最大者；
- $T^*$：时刻 $t$ 正在持有最大编号锁 $L_{\max}$ 的唯一线程。

现在考察这个“手握天下最大锁”的线程 $T^*$ 能否继续运行：

1. **情况 A**：$T^*$ 已经拿齐了它所需的所有锁。那么只要临界区代码本身没有死循环且不漏写 `unlock`，$T^*$ **100% 可以立即向前执行完毕，并最终释放它手里的所有锁（包含 $L_{\max}$）**！
2. **情况 B**：$T^*$ 还需要再嵌套申请下一把锁 $L_{\text{next}}$。根据“严格从小到大拿锁”的铁律，既然 $T^*$ 手里已经拿着 $L_{\max}$，它申请的新锁编号必然满足 $\operatorname{ord}(L_{\text{next}}) > \operatorname{ord}(L_{\max})$。然而，$L_{\max}$ 已经是此刻全系统**已被持有的最大编号锁**，这意味着**世界上所有编号严格大于 $\operatorname{ord}(L_{\max})$ 的锁此刻必定全部处于空闲（`Unlocked`）状态**！因此 $T^*$ 申请 $L_{\text{next}}$ 绝不会阻塞，拿锁后它依然是新的最大锁持有者，归纳可得它必能拿齐所有锁并执行完释放！
3. **推广到锁组（Lock Group）**：即便不对每把锁单独排全序，只要将锁划分为若干锁组 $G_1, G_2, \dots, G_m$，规定**跨组加锁必须按组号从小到大申请，且同一组内部无循环等待**（例如组内一次只拿一把，或组内按锁对象内存地址从小到大拿），那么“持有当前最大组号锁且在组内持有最大锁的线程 $T^*$”同样永远不会阻塞，整个系统依然 100% 免疫死锁！

将这一理论直接落地到刚才的 `swap(i, j)` 和 `abba-deadlock.c` 哲学家就餐代码中，修复只需要短短几行：

```c
// 严格遵守 Lock Ordering 的工业级双锁操作标准写法（同时防御 AA 自死锁与 ABBA 环路死锁！）
void swap_safe(int i, int j) {
    if (i == j) return; // 1. 首先拦截同下标操作，彻底消灭 AA 自死锁！

    mutex_t *first  = &lk[i];
    mutex_t *second = &lk[j];
    // 2. 按锁对象虚拟内存地址从小到大排序，强制全局统一加锁方向！
    if ((uintptr_t)first > (uintptr_t)second) {
        mutex_t *tmp = first;
        first = second;
        second = tmp;
    }

    mutex_lock(first);
    mutex_lock(second);
    // 安全交换 data[i] 与 data[j] ...
    mutex_unlock(second);
    mutex_unlock(first);
}
```

而在五哲学家就餐问题中，前 4 位哲学家（`id = 1..4`）原本拿锁顺序就是 `(0->1), (1->2), (2->3), (3->4)`，天然满足从小到大！**唯独 5 号哲学家（`id = 5`）原本是先拿 `4` 再拿 `0`（从大到小）**。只要把每个哲学家改成 `int first = lhs < rhs ? lhs : rhs; int second = lhs < rhs ? rhs : lhs;`（让 5 号哲学家改为先拿右手 `0` 号叉子、再拿左手 `4` 号叉子），所有边都遵循 $0 < 1 < 2 < 3 < 4$，死锁瞬间灰飞烟灭！

---

### 2.4 工业界真实战况：Linux 内核 `mm/rmap.c` 锁层级与 `LockDoc` 53% 残酷真相

严格锁排序在超大型工业系统中真的有用吗？太有用了！在 Linux 内核的内存管理核心文件 `mm/rmap.c`（反向映射 Reverse Mapping 子系统）顶部，内核宗师们专门写下了一段长达五十多行的著名锁顺序宪法注释（对应原片 `00:27:25–00:28:12`）：

![Linux 内核内存管理子系统 mm/rmap.c 锁顺序层级注释与课堂板书对照](os102/linux_mm_rmap_lockorder_slide.png)
[00:27:25–00:28:12](https://www.bilibili.com/video/BV1Jg96BjE68/?t=1645) 课堂投影片展示的 Linux 7.0 内核 `mm/rmap.c` 源码注释：缩进层级精确规定了从最外层 `inode->i_rwsem`、`mm->mmap_lock`、`folio_lock` 一直到最内层自旋锁 `pte_lock`、`lruvec->lru_lock` 的合法嵌套次序；左侧黑板上是蒋老师手绘的 `1 -> 2` 锁组全序示意图。

然而，光靠在代码注释或开发文档里写一套 Lock Ordering 规范，就能高枕无忧了吗？Linux 内核传奇黑客 Rusty Russell（`netfilter/iptables` 与 `virtio` 的作者）在他幽默而辛辣的内核官方文档 ***Unreliable Guide to Locking*（《不可靠的加锁指南》）** 中一针见血地泼了一盆冷水：

> *"Textbooks will tell you that if you always lock in the same order, you will never get this kind of deadlock. Practice will tell you that this approach doesn't scale: when I create a new lock, I don't understand enough of the kernel to figure out where in the 5000 lock hierarchy it will fit."*
> （教科书会告诉你：只要永远按相同顺序加锁，就绝不会死锁。但工程实践会告诉你：这套办法在规模膨胀时根本扩展不动——当我新增一把锁时，我根本不可能把整个内核吃透到能算清这把新锁在已有的 5000 把锁层级里该排老几！）

为此，Rusty Russell 给出了每名系统工程师都该刻进 DNA 的**叶锁封装准则（Encapsulated Leaf Locks）**：
**最好的锁是被彻底封装在模块内部的锁——绝不把它暴露在公共头文件（`.h`）里，且在持有这把锁的临界区内部，绝不跨文件调用任何复杂的外部函数！** 从我们前面的 DAG 图来看，这样的锁永远不会发出任何指向其他锁的出边，天然稳坐锁依赖图最末端的**叶子节点（Leaf Node）**，调用你模块的人甚至不需要知道你内部用了锁，它也绝对不可能跟外部那 5000 把锁形成任何环路！

而对于那些不得不跨模块嵌套的非叶锁，人类程序员手工维护文档的可靠性有多糟糕？2019 年系统顶会 **EuroSys'19** 论文 ***LockDoc*** 对 Linux 内核做了大规模自动化审计，得出了一个令人汗颜的实证数字：

> **在 Linux 内核中所有明确写了加锁规则文档的变量里，实际上只有 `53%` 的变量在所有代码路径上真正一致地按文档要求持有了对应的锁！**（换言之，将近一半有文档的锁规则与真实代码实现发生了偏离——因为人类程序员的“大脑上下文窗口”极其有限，改完某处代码跑通测试后，早就忘了三个月前另一个文件或注释里还写过一条锁顺序约定！）

这就把我们自然推向了第三部分的核心命题：**既然没有任何程序员的记忆力是信得过的，我们能否写一个自动化“监工”，在程序运行的每一刻自动盯死每一把锁的获取顺序？**

### 自测

1. **多锁动态排序与边界陷阱**：某银行内存账本需要在一次批量结算函数 `settle(int a, int b, int c)` 中同时锁定三个账户 `acct[a]`、`acct[b]`、`acct[c]` 的互斥锁 `lk[a]`、`lk[b]`、`lk[c]`。请指出直接按参数顺序 `lock(&lk[a]); lock(&lk[b]); lock(&lk[c]);` 潜藏的两种死锁形态，并写出免疫一切死锁的加锁序列逻辑（注意考虑参数可能相等，如 `settle(3, 5, 3)`！）。
2. **中断与自旋锁上下文辨析**：在双核处理器（CPU 0 与 CPU 1）的操作系统内核中，如果某把自旋锁 `spinlock_t task_lk` 既会被普通内核线程访问，也会被时钟中断处理程序访问。请问：如果 CPU 0 上的内核线程只调用普通 `spin_lock(&task_lk)`（未关中断），它是**只有单核机器才会死锁**，还是**在双核/多核机器上同样会死锁**？为什么？

### 参考解答

1. **三锁结算的两种死锁陷阱与去重排序正解**：
   - **陷阱一（AA 自死锁）**：当传入重复账户（如 `settle(3, 5, 3)` 或 `settle(2, 2, 2)`）时，同一线程会对 `&lk[3]` 连续调用两次 `mutex_lock`，当场自锁死。
   - **陷阱二（ABBA / ABC 环路死锁）**：线程 1 调 `settle(1, 2, 3)`（边 $1 \to 2 \to 3$），线程 2 调 `settle(3, 1, 2)`（边 $3 \to 1$），形成循环等待。
   - **易错点**：只对三个下标做冒泡排序 `[3, 3, 5]` 却**忘记去重（Deduplicate）**，结果还是对 `lk[3]` 连锁了两次！
   - **正确写法**：将 `{&lk[a], &lk[b], &lk[c]}` 放入长度为 3 的指针数组，先按 `(uintptr_t)` 地址从小到大排序，再**原地去重**（仅当 `arr[k] != arr[k-1]` 时才保留），对去重后的 `m`（$1 \le m \le 3$）把互异互斥锁按严格递增顺序依次 `mutex_lock`，结算完毕后逆序 `mutex_unlock`。
2. **多核环境下中断重入自旋锁同样必死无疑**：
   - **明确结论**：**在双核乃至 128 核服务器上同样会 100% 当场死锁！**
   - **机理解析**：中断是投递到**具体某一个物理 CPU 核**上执行的。当 **CPU 0** 上的内核线程拿了 `task_lk` 且未关 CPU 0 的本地中断时，只要时钟中断恰好落到 **CPU 0** 上，CPU 0 的中断处理程序就会抢占该持锁线程并在 CPU 0 上自旋等待 `task_lk`。此时哪怕旁边的 **CPU 1 完全空闲**，被中断压在 CPU 0 内核栈底的持锁线程也无法在栈未弹出的情况下被迁移执行，CPU 0 永远无法退出中断去执行 `spin_unlock`；若稍后 CPU 1 上的线程也来请求 `task_lk`，连 CPU 1 也会跟着一起陪葬自旋，瞬间演变为整机硬死锁（Hard Lockup）！

---

## 第三部分：防御性编程与动态分析神器 1 —— 手写 `Lockdep` 动态死锁检测器（`lockdep/` 全源码剖析与实测）

既然连 Linux 内核这样由顶级程序员审阅的代码库都有将近一半的变量与文档锁规则脱节，我们该如何构建真正抗摔打的大型并发系统？蒋老师在原片 `00:29:50–00:42:29` 提出了贯穿整讲下半场的软件工程哲学：**软件工程的本质就是 Harness Engineering（驾驭工程）**。

### 3.1 Harness Engineering 的第一层防线：从 `goto release` 到 RAII 作用域锁

什么叫 **Harness Engineering（驾驭工程）**？“Harness”原意是给烈马套上的马具与缰绳。今天在大模型 Agent 领域人们常谈如何给 AI 套上测试与校验缰绳；反过来看，传统大型系统软件工程几十年来干的核心工作，本质上也是给“容易犯错、注意力上下文极短的人类程序员”套上自动化缰绳！它的第一原则只有十二个字：

> **做最坏的假设，做最防御性的编程。**（先无条件假设你写的并发代码是错的，直到自动化工具竭尽所能也证伪不了它为止。）

我们先拿最基础的“忘记释放锁（Forgotten Unlock）”练手。在前面证明严格锁排序无死锁时，我们悄悄用了一个前提：“持有最大编号锁的线程最终一定会把锁释放掉”。但在真实的 C 语言业务函数里，一个函数往往有七八条异常提前返回（Early `return`）分支：

```c
// 极易漏解锁的危险 C 代码反例：看到裸 return 就要高度紧张！
int process_packet_buggy(packet_t *pkt) {
    mutex_lock(&dev_lock);
    char *buf = malloc(1024);
    if (!pkt->valid) {
        return -EINVAL; // ☠ 灾难！栈帧直接弹出销毁，buf 内存泄漏，dev_lock 永远处于 Locked 状态！
    }
    // ... 正常处理 ...
    free(buf);
    mutex_unlock(&dev_lock);
    return 0;
}
```

一旦某个生僻的错误包触发了 `if (!pkt->valid) return -EINVAL;`，函数栈帧瞬间灰飞烟灭，但全局互斥锁 `dev_lock` 却永远停留在 `Locked` 状态——后续任何试图获取 `dev_lock` 的线程全部原地永久卡死！为了驾驭这种人为疏忽，系统工程发展出了两代编码缰绳（对应原片 `00:31:10–00:34:06`）：

1. **C 语言（Linux 内核）的单出口 `goto release` 范式**：严禁在持锁或持有动态分配内存的函数中途直接写 `return`，所有错误分支一律写 `err = -EINVAL; goto release;`，统一跳转到函数末尾的 `release:` 标签处，逆序检查并释放所有已申请的缓冲区与锁之后再唯一返回。
2. **C++ / Rust 的编译器级终极解法 —— RAII（`Resource Acquisition Is Initialization`，资源获取即初始化）**：连 `goto release` 都可能因为程序员漏写某一项清理而失效，因此现代系统语言直接把锁的生命周期绑定到**代码块级（Block-Scoped）栈对象的构造函数与析构函数**上：

```cpp
// C++ RAII 块级作用域锁：编译器在所有退出路径（含异常与提前 return）自动插入 unlock！
void update_account_raii(Account &acc, int delta) {
    // 仅在最小代码块作用域内持锁，连函数结束都不用等！
    {
        std::lock_guard<std::mutex> guard(acc.mtx); // 构造时自动 acquire lock
        if (acc.frozen) {
            return; // 离开花括号瞬间，编译器自动调用 ~lock_guard() 执行 release unlock！
        }
        acc.balance += delta;
    } // 离开块作用域，自动精准释放锁，后续耗时日志 I/O 完全不占锁！
    log_audit("updated");
}
```

（在 Rust 中，`let mut data = mtx.lock().unwrap();` 返回的 `MutexGuard` 甚至把被保护的数据与锁守卫融为一体，离开作用域触发 `Drop` 自动解锁，从类型系统根源上连“不拿锁就偷摸访问数据”都彻底封死了！）

---

### 3.2 `Lockdep` 的核心洞见：为什么无需等死锁发生就能抓出潜在死锁？

RAII 解决了“忘记解锁”，但解决不了更阴险的 **ABBA 跨函数锁顺序反转**！设想下面这个让无数线上高并发服务深夜崩盘的真实困境（原片 `00:34:46–00:37:16`）：

- 你的服务器在 `99.9999%` 的正常请求路径上，都老老实实地先锁 `A` 再锁 `B`（`lock(A) -> lock(B)`），而且这段双锁重叠临界区极短，只占整个程序运行时间的 `0.0001%`。
- 但在某条极罕见的运维清理或 `Ctrl+C` 信号热重载路径里，某个程序员不小心写出了先锁 `B` 再锁 `A`（`lock(B) -> lock(A)`）。
- 在上线前的压力测试中，即使你跑了一千万次请求、甚至触发过一次热重载，只要热重载线程执行 `lock(B) -> lock(A)` 的那几微秒**没有好死不死地恰好撞进**工作线程持有 `A` 准备拿 `B` 的那 `0.0001%` 缝隙里，**整场测试就不会发生死锁，程序正常跑完退出，所有单元测试 100% 绿灯！**
- 可一旦上线服务一亿用户，墨菲定律必然生效：总有一秒钟两个线程同时撞进窗口，整台生产服务器瞬间僵死！

**能不能不等两个线程真的撞车卡死，只要那条写反了顺序的代码路径在测试时哪怕单线程跑过一次，就当场把它揪出来报警？**

2006 年，Linux 内核调度器大神 Ingo Molnar 在 Linux 2.6.18 中引入了改变操作系统内核质量史的运行时锁验证引擎 —— **`Lockdep`（Lock Dependency Validator）**。它的核心算法洞见可以用一句话概括：

> **把“偶然的运行时时序撞车问题”转化为“确定性的有向图成环检测问题”！**
> 维护一张全局**锁依赖有向图（Lock Dependency Graph）** $G = (V, E)$，顶点集 $V$ 是系统中出现过的每一把锁（或每一类锁）。每当任意线程在手里**已经持有锁 $L_{\text{prev}}$** 的状态下，**又去申请新锁 $L_{\text{next}}$** 时，就在图中记录一条有向依赖边 $L_{\text{prev}} \to L_{\text{next}}$。
> **判据**：只要在添加新边 $L_{\text{prev}} \to L_{\text{next}}$ 之前，发现图中**已经存在一条从 $L_{\text{next}}$ 出发到达 $L_{\text{prev}}$ 的有向路径**（$L_{\text{next}} \leadsto L_{\text{prev}}$），就说明一旦加上这条新边，图中必然闭合出一个有向环：
> $$L_{\text{prev}} \to L_{\text{next}} \to \dots \to L_{\text{prev}}$$
> 这意味着违反了全局严格锁排序——尽管本次运行由于时间错开完全没有卡死，但在未来某种线程调度交错下，这组锁**必然潜藏着发生循环等待死锁的致命隐患**（或者当 $L_{\text{prev}} = L_{\text{next}}$ 时形成自环，直接抓出 AA 自死锁）！

![手写 Lockdep 动态死锁预测器原理：在无死锁运行中揪出潜在环路](os102/lockdep_cycle_detection.svg)
[00:36:25–00:39:45](https://www.bilibili.com/video/BV1Jg96BjE68/?t=2185) 据课堂黑板推导与 `lockdep.c` 源码重绘：左栏展示 T1 先完整跑完 `A -> B` 并解锁、10 分钟后 T2 单独跑 `B -> A` 的无竞争串行执行流；中栏展示线程私有持锁栈 `held[]` 与全局邻接矩阵 `edge[][]` 如何通过 `has_path(A, B)` 当场捕获环路；右栏总结 `LD_PRELOAD` 劫持、防递归自旋锁与假阳性取舍三大核心工程细节。

> [!warning] 深度边界辨析：`Lockdep` 会“错杀”绝不死锁的合法程序吗？为什么工程上宁可错杀绝不放过？
> 仔细听原片 `00:37:17–00:38:02`，蒋老师在黑板上专门画了一个极为深刻的特例：
> 假设主线程 `T1` 在初始化阶段先执行了 `lock(A) -> lock(B) -> unlock(B) -> unlock(A)`，**在此之后 `T1` 才调用 `spawn(T2)` 创建出子线程 `T2`**，且此后主线程 `T1` 再也不碰锁 `A` 和锁 `B`；而子线程 `T2` 运行时执行了 `lock(B) -> lock(A) -> unlock(A) -> unlock(B)`。
> - **客观事实**：由于 `spawn(T2)` 构成了严格的先后同步屏障，`A -> B` 与 `B -> A` 在物理时间上永远不可能并发重叠，这份程序在当前版本下**确实绝对不会死锁**！而朴素 `Lockdep` 依然会报出 `B -> A would create cycle`（理论上属于**假阳性 False Positive**）。
> - **为什么 `Lockdep` 坚持要报错，且你绝对不该这样写代码？** 因为软件工程是动态演化的！允许局部违反全局锁顺序会给团队带来恐怖的心智负担——今天靠着 `spawn` 侥幸没死锁，下个月某位同事（或 AI）看到 `T2` 里有个好用的函数，随手在主线程或第三个并发线程里复用了它，线上立刻当场死锁！因此 Harness Engineering 的铁律是：**全局锁顺序不容许任何例外，凡成环者一律视为设计缺陷原地整改！**

---

### 3.3 从锁轨迹跟踪器 `locktrace.c` 到完整在线检测器 `lockdep.c` 全套源码逐行剖析

怎么在不修改目标业务程序一行源码、甚至连重新编译都不需要的前提下，把 `Lockdep` 挂载到任意 C/C++ 多线程程序上？答案是利用操作系统动态链接器提供的**预加载符号劫持机制**（Linux 下为环境变量 `LD_PRELOAD=./lockdep.so`，macOS 下为 `DYLD_INSERT_LIBRARIES=./lockdep.so`）！

课堂 `lockdep/` 目录共提供了 4 个循序渐进的官方 C 语言文件：`locktrace.c`、`lockdep.c`、`philosopher.c` 与 `pass_test.c`。我们逐个把每一处底层魔鬼细节彻底扒开。

#### 第一步：非侵入式锁日志示波器 `lockdep/locktrace.c`（全 51 行）

如果我们只想把每次加锁前（`acquire`）、拿到锁后（`acquired`）和释放锁（`release`）的事件像 `strace` 一样打印出来（方便管道喂给外部 Python 脚本 `| python3 check.py` 离线画图分析），就得到了下面这份精巧的 `locktrace.c`：

```c
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>

static int (*real_lock)(pthread_mutex_t *);
static int (*real_unlock)(pthread_mutex_t *);
static volatile int resolving;

static void resolve_real(void) {
    if (real_lock) return;
    if (__atomic_exchange_n(&resolving, 1, __ATOMIC_ACQ_REL)) return;
    real_lock   = dlsym(RTLD_NEXT, "pthread_mutex_lock");
    real_unlock = dlsym(RTLD_NEXT, "pthread_mutex_unlock");
    __atomic_store_n(&resolving, 0, __ATOMIC_RELEASE);
}

static __thread int in_trace;

int pthread_mutex_lock(pthread_mutex_t *m) {
    resolve_real();
    if (!real_lock || in_trace)
        return real_lock ? real_lock(m) : 0;

    in_trace = 1;
    fprintf(stderr, "[trace] thread %lu: acquire  %p\n",
            (unsigned long)pthread_self(), (void *)m);
    in_trace = 0;

    int ret = real_lock(m);

    in_trace = 1;
    fprintf(stderr, "[trace] thread %lu: acquired %p\n",
            (unsigned long)pthread_self(), (void *)m);
    in_trace = 0;

    return ret;
}

int pthread_mutex_unlock(pthread_mutex_t *m) {
    resolve_real();
    if (!real_unlock || in_trace)
        return real_unlock ? real_unlock(m) : 0;

    in_trace = 1;
    fprintf(stderr, "[trace] thread %lu: release  %p\n",
            (unsigned long)pthread_self(), (void *)m);
    in_trace = 0;

    return real_unlock(m);
}
```

这段只有 51 行的系统代码藏着**三个一写错就会立即段错误爆栈的底层关窍**：

1. **`dlsym(RTLD_NEXT, "pthread_mutex_lock")`（第 13–14 行）**：动态链接器加载了我们的共享库后，程序里所有的 `pthread_mutex_lock` 符号都会优先绑定到我们写的同名包装函数上。为了让包装函数最后能真正加上锁，必须传入伪句柄 `RTLD_NEXT`（需开启 `#define _GNU_SOURCE`），告诉动态链接器：“跳过当前库，去加载链上的**下一个共享库**（即系统的 `libpthread.so` / `libSystem.B.dylib`）里把真正的原版函数地址找出来存进函数指针 `real_lock`”。
2. **解析阶段的原子防重入保护 `resolving`（第 12 行）**：`dlsym()` 函数内部在查找动态符号表时，**自己就可能会调用 `pthread_mutex_lock` 去锁动态链接器的全局表**！如果此时 `real_lock` 还是 `NULL`，第二次重入进 `resolve_real()` 时，`__atomic_exchange_n(&resolving, 1, __ATOMIC_ACQ_REL)` 会返回旧值 `1` 并立即 `return`，随后外层第 22 行检测到 `!real_lock` 直接返回 `0` 放行，巧妙打破了“为了找真锁函数而需要先调用真锁函数”的鸡生蛋死循环！
3. **线程局部存储递归守卫 `static __thread int in_trace`（第 18、25–28 行）**：为什么每次调用 `fprintf(stderr, ...)` 前后都必须用 `in_trace = 1; ... in_trace = 0;` 包起来？因为标准 C 库的 `fprintf` 是线程安全的——它内部会调用互斥锁去锁定 `stderr`（`FILE *` 结构体内部的锁）！如果不加线程私有的 `__thread`（Thread-Local Storage，每个线程各自独立拥有一份 `in_trace` 副本，互不干扰）守卫，`pthread_mutex_lock` 调 `fprintf`、`fprintf` 又调 `pthread_mutex_lock`……不到一毫秒就会无限递归撑爆线程栈（`SIGSEGV` Stack Overflow）！

在本机隔离环境中将 `locktrace.c` 编译为共享库并挂载到 `./philosopher` 上运行，立即得到如下真实锁事件流（节选前 12 行）：

```text
$ LD_PRELOAD=./locktrace.so ./philosopher 2>&1 | head -n 12
[trace] thread 6127464448: acquire  0x102b0c008
[trace] thread 6127464448: acquired 0x102b0c008
[trace] thread 6127464448: acquire  0x102b0c048
[trace] thread 6127464448: acquired 0x102b0c048
[trace] thread 6128611328: release  0x102b0c0c8
[trace] thread 6128611328: release  0x102b0c088
[trace] thread 6128611328: acquire  0x102b0c088
[trace] thread 6128611328: acquired 0x102b0c088
[trace] thread 6128611328: acquire  0x102b0c0c8
[trace] thread 6128611328: acquired 0x102b0c0c8
[trace] thread 6128037888: release  0x102b0c088
[trace] thread 6128037888: release  0x102b0c048
```

请仔细观察 `locktrace.c` 为什么要把一次加锁拆成 **`acquire`（即将申请锁，在调用 `real_lock` 之前打印）** 和 **`acquired`（已经拿到锁，在 `real_lock` 返回之后打印）** 两条独立日志：

- 如果线上程序**真的发生了死锁挂起**，卡死的线程永远无法从 `real_lock(m)` 返回，因而永远打不出 `acquired`！此时你只需查看日志末尾：凡是停在 `acquire 0x...` 却没有配对 `acquired 0x...` 的线程，就是正在阻塞等锁的受害者；再对照前面最后一次打出 `acquired 0x...` 且尚未 `release 0x...` 的线程，当场就能画出实时等待图（Wait-For Graph）揪出死锁元凶！
- 而即使程序**完全没有发生死锁正常跑完**，只要把这份日志通过管道喂给课堂讲义提到的离线审计脚本（`LD_PRELOAD=./locktrace.so ./philosopher 2>&1 | python3 check.py`），维护每个线程当前的 `held` 列表并在每次遇到 `acquire L_next` 时把所有 `(L_prev, L_next)` 加入有向图做 DFS 判环，就能离线复现完整的 `Lockdep` 死锁预测能力。

#### 第二步：手写在线动态死锁预测器 `lockdep/lockdep.c`（全 127 行逐行精讲）

与其把海量文本日志吐给外部脚本，不如直接在被劫持的 `pthread_mutex_lock` / `unlock` 内部原地维护有向图并实时判环！下面完整贴出课堂官方 `lockdep/lockdep.c` 的全部 127 行源码：

```c
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>

#define MAX_LOCKS 64
#define MAX_HELD  16

/* ---- real pthread functions ---- */
static int (*real_lock)(pthread_mutex_t *);
static int (*real_unlock)(pthread_mutex_t *);
static volatile int resolving;

static void resolve_real(void) {
    if (real_lock) return;
    if (__atomic_exchange_n(&resolving, 1, __ATOMIC_ACQ_REL)) return;
    real_lock   = dlsym(RTLD_NEXT, "pthread_mutex_lock");
    real_unlock = dlsym(RTLD_NEXT, "pthread_mutex_unlock");
    __atomic_store_n(&resolving, 0, __ATOMIC_RELEASE);
}

/* ---- lockdep global state (spinlock to avoid recursion) ---- */
static volatile int g_spin;

static void spin_lock(void) {
    while (__atomic_exchange_n(&g_spin, 1, __ATOMIC_ACQ_REL))
        ;
}
static void spin_unlock(void) {
    __atomic_store_n(&g_spin, 0, __ATOMIC_RELEASE);
}

static struct {
    pthread_mutex_t *addr;
    char name[32];
} locks[MAX_LOCKS];

static int nlocks;

/* adjacency matrix: edge[a][b] = "a held, then b acquired" */
static int edge[MAX_LOCKS][MAX_LOCKS];

/* per-thread: stack of currently held locks */
static __thread int held[MAX_HELD];
static __thread int nheld;

/* recursion guard */
static __thread int in_lockdep;

/* ---- internal helpers ---- */

static int register_mutex(pthread_mutex_t *m) {
    for (int i = 0; i < nlocks; i++)
        if (locks[i].addr == m) return i;
    if (nlocks >= MAX_LOCKS) return -1;
    int id = nlocks++;
    locks[id].addr = m;
    snprintf(locks[id].name, sizeof(locks[id].name), "mutex@%p", (void *)m);
    return id;
}

static int has_path(int cur, int target, int visited[]) {
    if (cur == target) return 1;
    visited[cur] = 1;
    for (int i = 0; i < nlocks; i++)
        if (edge[cur][i] && !visited[i])
            if (has_path(i, target, visited)) return 1;
    return 0;
}

/* ---- LD_PRELOAD replacement ---- */

int pthread_mutex_lock(pthread_mutex_t *m) {
    resolve_real();
    if (!real_lock || in_lockdep)
        return real_lock ? real_lock(m) : 0;
    in_lockdep = 1;

    spin_lock();
    int id = register_mutex(m);
    if (id >= 0) {
        for (int i = 0; i < nheld; i++) {
            int prev = held[i];
            int visited[MAX_LOCKS] = {};
            if (has_path(id, prev, visited)) {
                fprintf(stderr,
                    "\n*** LOCKDEP: potential deadlock! ***\n"
                    "  %s -> %s would create cycle\n"
                    "  currently held: ",
                    locks[prev].name, locks[id].name);
                for (int j = 0; j < nheld; j++)
                    fprintf(stderr, "%s ", locks[held[j]].name);
                fprintf(stderr, "\n\n");
            }
            edge[prev][id] = 1;
        }
        if (nheld < MAX_HELD) held[nheld++] = id;
    }
    spin_unlock();

    in_lockdep = 0;
    return real_lock(m);
}

int pthread_mutex_unlock(pthread_mutex_t *m) {
    resolve_real();
    if (!real_unlock || in_lockdep)
        return real_unlock ? real_unlock(m) : 0;
    in_lockdep = 1;

    int result = real_unlock(m);

    spin_lock();
    for (int i = nheld - 1; i >= 0; i--) {
        if (locks[held[i]].addr == m) {
            memmove(&held[i], &held[i + 1],
                    (nheld - i - 1) * sizeof(int));
            nheld--;
            break;
        }
    }
    spin_unlock();

    in_lockdep = 0;
    return result;
}
```

我们来逐段拆解这份堪称教科书典范的 127 行实现：

1. **为什么保护全局邻接矩阵必须手写原子自旋锁 `g_spin`（第 24–32 行）？**
   `locks[]` 注册表和 `edge[][]` 邻接矩阵是所有线程共享的全局可变状态，多线程并发加锁时必须互斥修改它们。但我们此时正身处被劫持的 `pthread_mutex_lock` 内部，为了彻底斩断与 `pthread` 库的循环依赖，代码直接用 C11 编译器内置原子指令 `__atomic_exchange_n(&g_spin, 1, __ATOMIC_ACQ_REL)`（Acquire-Release 内存序保证临界区读写绝不越界重排）手写了一把 8 行代码的轻量级自旋锁！
2. **全局锁表与线程私有持锁栈的精妙分工（第 34–49 行）**：
   - `locks[MAX_LOCKS]` 与 `register_mutex(m)`：把首次见到的互斥锁地址 `pthread_mutex_t *m` 映射为紧凑的整数顶点编号 `id`（`0 .. nlocks-1`），并格式化可读名称 `"mutex@0x..."`；
   - `edge[MAX_LOCKS][MAX_LOCKS]`：全局有向图邻接矩阵，`edge[prev][id] == 1` 表示“历史上曾有某个线程在持有锁 `prev` 的同时申请过锁 `id`”；
   - `__thread int held[MAX_HELD]` 与 `__thread int nheld`：每个线程各自当前正攥在手里的锁编号栈！
3. **成环检测的黄金时机 —— 在真正调用 `real_lock(m)` 阻塞之前检查！（第 80–103 行）**：
   - 请特别注意第 80–103 行的顺序：当线程准备获取新锁 `id` 时，代码**先**进入 `spin_lock()` 遍历当前线程手头已持有的每一把锁 `prev = held[i]`，调用深度优先搜索 `has_path(id, prev, visited)` 检查图中是否已经存在从 `id` 到 `prev` 的路径；**检查并记录完 `edge[prev][id] = 1`、释放 `g_spin` 之后，最后在第 103 行才调用 `real_lock(m)` 真正去拿业务锁**！
   - **这样做有两大神级好处**：
     ① 哪怕本次运行真的不巧撞上了真死锁（`real_lock(m)` 即将永远卡死），**在它卡死的前一微秒，`Lockdep` 已经把完整的死锁成环告警刷到 `stderr` 上了**！
     ② 哪怕当前线程犯的是 **AA 自死锁**（手里已经拿着 `A`，又对 `A` 调 `lock`），此时 `prev == id`！看第 64 行 `has_path(cur, target, visited)` 的第一句：`if (cur == target) return 1;`！当 `id == prev` 时，`has_path(A, A)` **第一行就直接返回 `1` 当场命中自环**，打印 `mutex@A -> mutex@A would create cycle`！也就是说，这份 127 行代码**同时通杀了 AA 自死锁和任意长度的 ABBA / ABCDA 多锁循环死锁**！
4. **支持非栈式（交错）解锁的 `memmove`（第 115–122 行）**：
   虽然良好风格总是按加锁逆序（LIFO）解锁，但 C 代码中完全合法地允许 `lock(A); lock(B); unlock(A); unlock(B);`。因此 `pthread_mutex_unlock` 从栈顶往回扫描找到匹配的锁 `m` 后，使用 `memmove` 将右侧元素左移填平空洞，确保 `held[]` 始终精确反映当前真实持锁集合。

---

### 3.4 两个官方靶场程序（`philosopher.c` 与 `pass_test.c`）及本机隔离实测验证

再看 `lockdep/` 目录下配套的一正一反两个测试靶场源码：

首先是**反例靶场 `lockdep/philosopher.c`（全 32 行）**——注意它与前面 `abba-deadlock.c` 的微妙区别：这里的哲学家不是 `while (1)` 死循环，而是**每人只吃 3 顿饭（`round < 3`），且每次吃完 `usleep(10000)` 就立刻正常退出**！

```c
#include <thread.h>
#include <thread-sync.h>
#include <stdio.h>
#include <unistd.h>

#define N 5

static mutex_t forks[N];

static void T_philosopher(int id) {
    int lhs = id - 1;
    int rhs = id % N;

    for (int round = 0; round < 3; round++) {
        mutex_lock(&forks[lhs]);
        mutex_lock(&forks[rhs]);

        printf("philosopher %d is eating\n", id);
        usleep(10000);

        mutex_unlock(&forks[rhs]);
        mutex_unlock(&forks[lhs]);
    }
}

int main(void) {
    for (int i = 0; i < N; i++)
        mutex_init(&forks[i]);

    for (int i = 0; i < N; i++)
        spawn(T_philosopher);
}
```

其次是**正例高并发压测靶场 `lockdep/pass_test.c`（全 51 行）**——系统中有 `32` 把锁，启动 `64` 个并发线程，每个线程跑 `100` 轮；每一轮利用部分 Fisher-Yates 洗牌随机挑出 `2` 到 `8` 把互不相同的锁，**用插入排序按锁下标从小到大排好序后依次加锁、再逆序解锁**：

```c
#include <thread.h>
#include <thread-sync.h>
#include <stdio.h>
#include <stdlib.h>

#define N_LOCKS   32
#define N_THREADS 64
#define N_ROUNDS  100
#define MAX_PICK  8

static mutex_t locks[N_LOCKS];

static void pick_sorted(int buf[], int k) {
    int pool[N_LOCKS];
    for (int i = 0; i < N_LOCKS; i++) pool[i] = i;
    for (int i = 0; i < k; i++) {
        int j = i + rand() % (N_LOCKS - i);
        int tmp = pool[i]; pool[i] = pool[j]; pool[j] = tmp;
        buf[i] = pool[i];
    }
    for (int i = 1; i < k; i++) {
        int v = buf[i], j = i - 1;
        while (j >= 0 && buf[j] > v) { buf[j+1] = buf[j]; j--; }
        buf[j+1] = v;
    }
}

static void T_worker(int id) {
    (void)id;
    int buf[MAX_PICK];
    for (int r = 0; r < N_ROUNDS; r++) {
        int k = 2 + rand() % (MAX_PICK - 1);
        pick_sorted(buf, k);
        for (int i = 0; i < k; i++)
            mutex_lock(&locks[buf[i]]);
        for (int i = k - 1; i >= 0; i--)
            mutex_unlock(&locks[buf[i]]);
    }
}

int main(void) {
    for (int i = 0; i < N_LOCKS; i++)
        mutex_init(&locks[i]);

    for (int i = 0; i < N_THREADS; i++)
        spawn(T_worker);

    join();
    printf("pass test: %d threads x %d rounds.\n",
           N_THREADS, N_ROUNDS);
}
```

#### 本机隔离编译与实测核验（与课堂现场完全吻合！）

在我们的隔离实测环境中（Linux 使用 `LD_PRELOAD=./lockdep.so`，macOS 使用 `-Wl,-flat_namespace` 编译共享库并配合 `DYLD_INSERT_LIBRARIES=./lockdep.so` 注入），直接裸跑 `./philosopher` 连续十几次，5 位哲学家全都顺顺当当地吃完 15 顿饭、0.05 秒内正常退出，**表面上看程序健康无比，没有任何死锁迹象**。

现在，我们不改 `./philosopher` 一个字节，直接挂载 `lockdep.so` 运行它与 `./pass_test`，得到如下本机真实终端输出：

```text
$ # 1. 验证严格遵守 Lock Ordering 的高并发正例（64 线程 × 100 轮随机多锁嵌套）
$ LD_PRELOAD=./lockdep.so ./pass_test
pass test: 64 threads x 100 rounds.

$ # 2. 验证表面运行流畅、从未卡死的五哲学家程序
$ LD_PRELOAD=./lockdep.so ./philosopher
philosopher 2 is eating
philosopher 1 is eating
philosopher 3 is eating
philosopher 5 is eating
philosopher 2 is eating

*** LOCKDEP: potential deadlock! ***
  mutex@0x1002e0088 -> mutex@0x1002e00c8 would create cycle
  currently held: mutex@0x1002e0088

philosopher 3 is eating

*** LOCKDEP: potential deadlock! ***
  mutex@0x1002e0048 -> mutex@0x1002e0088 would create cycle
  currently held: mutex@0x1002e0048
...
philosopher 5 is eating

*** LOCKDEP: potential deadlock! ***
  mutex@0x1002e0108 -> mutex@0x1002e0008 would create cycle
  currently held: mutex@0x1002e0108

philosopher 4 is eating
```

![课堂实操 LD_PRELOAD=./lockdep.so ./philosopher 在无死锁退出时揪出潜在死锁环](os102/lockdep_philosopher_demo.png)
[00:41:18–00:42:15](https://www.bilibili.com/video/BV1Jg96BjE68/?t=2478) 课堂实操 `lockdep.so` 原片画面：右侧终端底部清晰出现了正常退出的 `$` 命令提示符（说明本次运行 5 个哲学家全部吃完正常结束，没有发生真死锁），但运行中途 `Lockdep` 已连续捕获并打印出 `*** LOCKDEP: potential deadlock! *** mutex@0x55561fbd80c0 -> mutex@0x55561fbd80f0 would create cycle`。

对着上面的本机实测地址做一次十六进制算术，你就能彻底看透有向图闭合的那一瞬间：

- 数组 `static mutex_t forks[5]` 在 `.bss` 段连续存放（在我们的 64 位机器上每把 `pthread_mutex_t` 占 `64` 字节 = `0x40` 字节）：
  - `forks[0]` = `0x1002e0008`
  - `forks[1]` = `0x1002e0048`
  - `forks[2]` = `0x1002e0088`
  - `forks[3]` = `0x1002e00c8`
  - `forks[4]` = `0x1002e0108`
- 前四顿饭分别是哲学家 2（记边 `forks[1] -> forks[2]`）、哲学家 1（记边 `forks[0] -> forks[1]`）、哲学家 3（记边 `forks[2] -> forks[3]`）、哲学家 5（记边 `forks[4] -> forks[0]`）吃完。注意！截至哲学家 5 吃完第一顿饭时，图中只有 4 条边：`0 -> 1 -> 2 -> 3` 和 `4 -> 0`，**因为 `forks[3] -> forks[4]`（哲学家 4）这条边还没出现，环路尚未闭合**，所以前四顿饭没有报警！
- 紧接着哲学家 4 登场拿锁记下最后一块拼图 `forks[3] -> forks[4]`（或者当 5 条边凑齐的瞬间），5 节点有向环 `0 -> 1 -> 2 -> 3 -> 4 -> 0` **正式闭合**！虽然此时其他哲学家早已把叉子放回桌上，本次运行丝滑退出，但 `has_path` 已经在内存邻接矩阵里精准锁定了这条致命死锁环！

> [!note] 延伸解释：Linux 内核真实 `CONFIG_PROVE_LOCKING`（Lockdep）比课堂版多做了什么？
> 课堂 127 行代码已经浓缩了 Linux 内核 `kernel/locking/lockdep.c` 最核心的灵魂。而在真实 Linux 内核（超万行代码）中，由于内核可能创建数百万个动态 `inode` 对象（每个 `inode` 都有一把自己的锁，不可能开百万阶邻接矩阵），内核 `Lockdep` 做了两项关键工业级扩展：
> 1. **按“锁类（Lock Class）”而非单个锁实例建图**：同一个静态初始化点（或同一类结构体字段）创建的所有锁共享同一个 `lock_class_key`（全内核通常不超过几千个锁类）；若需要锁同一类的两个实例（如重命名文件锁两个目录 `inode`），则用 `mutex_lock_nested(&lock, subclass)` 显式声明子层级序号。
> 2. **把“硬件中断开关状态（IRQ-safe / IRQ-unsafe）”也编码进有向图节点**！如果 `Lockdep` 观测到某把自旋锁 `L` 曾经在**开中断**状态下被某个内核线程持有过（记为 `IRQ-unsafe`），而稍后在某次**硬件中断处理程序**中也获取了 `L`（哪怕两次相隔半小时、根本没撞在同一核上），内核 `Lockdep` 也会立刻打印震耳欲聋的 `WARNING: inconsistent lock state {IN-HARDIRQ-W} -> {HARDIRQ-ON-W}`——连我们在第二部分讲的“忘记 `spin_lock_irqsave` 导致的同核中断 AA 自死锁”也能在未死锁时 100% 提前揪出来！

### 自测

1. **`lockdep.c` 递归守卫死穴推演**：如果某位同学在仿写 `lockdep.c` 时，觉得 `static __thread int in_lockdep;` 多余，随手删掉了 `in_lockdep` 变量及其判断，只保留了手写的原子自旋锁 `spin_lock()` / `spin_unlock()`。请问：当挂载该共享库运行 `philosopher` 并第一次检测到潜在死锁环时，程序会发生什么现象？请按调用栈顺序写出具体崩溃或死锁链路。
2. **`lockdep.c` 复杂度与工程加固思考**：阅读官方 `lockdep.c` 第 80–99 行：一旦五哲学家的 5-环闭合之后，为什么在上面的实测输出中，后续哲学家每次再吃第二顿、第三顿饭时，都会重复打印 `potential deadlock!`？如果让你在 `lockdep.c` 中只改 1～2 行代码避免对同一条已知边重复刷屏并降低高频加锁时的 DFS 开销，应该怎么改？

### 参考解答

1. **删掉 `in_lockdep` 后的重入死锁链路**：
   - **现象**：程序在打印第一条 `*** LOCKDEP: potential deadlock! ***` 的半途中**立即原地永久自死锁挂起**（连告警文本都打不完）！
   - **调用栈精确追踪**：① 线程 `T` 调用被劫持的 `pthread_mutex_lock(m)`，在第 80 行获取了全局原子自旋锁 `g_spin = 1`；② `has_path` 返回 `1` 发现成环，在第 87 行（**此时仍持有 `g_spin == 1`！**）调用 `fprintf(stderr, ...)`；③ `libc` 的 `fprintf` 内部为了保证标准错误流线程安全，调用 `pthread_mutex_lock(&stderr_internal_lock)`；④ 由于没有 `in_lockdep` 守卫直通，这次内部加锁**再次跳进我们劫持的 `pthread_mutex_lock` 包装函数**，并在第 80 行调用 `spin_lock()` 自旋等待 `g_spin` 变回 `0`——形成了“外层持 `g_spin` 等 `fprintf` 返回、内层 `fprintf` 等外层释放 `g_spin`”的同线程 AA 自旋死锁！
2. **消除重复告警与跳过冗余 DFS 的一行优化**：
   - **原因**：原代码第 83–96 行在遍历 `prev = held[i]` 时，**没有先检查 `if (edge[prev][id]) continue;`**！因此当 5-环闭合后，即使 `edge[prev][id]` 早就是 `1` 了，下次任何哲学家再拿这对叉子时，依然会重新跑一遍 `has_path(id, prev)`，自然每次都命中环路重复报警。
   - **两行加固方案**：在第 84 行 `int prev = held[i];` 之后立即加上 `if (edge[prev][id]) continue;`（若这条依赖边此前已检查并登记过，直接 O(1) 跳过 DFS）；若检测到 `has_path(id, prev, visited)` 成环，打印告警后**不再执行 `edge[prev][id] = 1;`**（保持图本身仍然是无环 DAG，避免破坏后续其他无关边的成环归因准确性，这也是真实 Linux 内核 `Lockdep` 一旦发现坏边就拒绝入图的做法）。

---

## 第四部分：数据竞争（Data Race）、原子性/顺序违反与动态分析神器 2 —— `ThreadSanitizer (TSan)`（`tsan/` 源码剖析与 Go `-race` 实战）

在第二部分分析 Coffman 死锁第一条件（互斥）时，一个看似偷懒的念头自然会冒出来：**“既然上锁这么麻烦还会死锁，那我干脆永远不上锁，不就彻底不会死锁了吗？”**

蒋老师在原片 `00:42:30` 一句话就点破了这个幻想的代价：**如果你不上锁，就会立刻掉进一个比死锁隐蔽十倍、危险百倍的深渊——数据竞争（Data Race）！**

### 4.1 数据竞争（Data Race）的严格定义、语言未定义行为与单条 `iret` 催生的 RCU

先给出并发理论与现代编程语言标准（C11 / C++11 / Go Memory Model）中**数据竞争（Data Race）的严格形式化定义**：

> [!important] 数据竞争（Data Race）的严格定义（三要素缺一不可）
> 当一个多线程程序在执行过程中存在一对内存访问事件 $e_1$ 与 $e_2$，同时满足以下**三个条件**时，称发生了**数据竞争（Data Race）**：
> 1. **不同执行流访问同一内存位置**：$e_1$ 与 $e_2$ 来自两个不同的线程（$\operatorname{tid}(e_1) \neq \operatorname{tid}(e_2)$），且它们访问的内存字节区间存在重叠（同一内存地址）；
> 2. **至少有一个是写操作（At least one is a Write）**：即“一读一写（Read-Write）”或“双写（Write-Write）”（若两个线程均只读同一块已初始化完毕的只读内存 Read-Read，绝不会改变状态，完全安全，不构成数据竞争）；
> 3. **两者之间不存在 Happens-Before（先行发生）偏序关系**：既没有 $e_1 \to_{\text{hb}} e_2$，也没有 $e_2 \to_{\text{hb}} e_1$——换言之，这对访问没有通过同一把互斥锁、原子同步操作、条件变量、信号量或线程创建/汇合（`spawn` / `join`）排定确定的先后次序，在逻辑上处于**可同时赛跑（Concurrent / Unordered）**状态！

用这句话重新审视“用互斥锁保护共享数据”的本质：**加锁的根本目的，就是在所有访问同一共享变量的临界区之间强行串起一条全序的 `unlock(lk) -> lock(lk)` happens-before 链条，从而彻底消灭一切无偏序的并发读写！**

#### 为什么 C/C++ 标准将 Data Race 直接判了“死刑”（Undefined Behavior）？

课堂上（`00:43:38–00:46:55`）用长跑名将基普乔格（Kipchoge）马拉松破二的投影片生动解释了“赛跑（Race）”的可怕后果：一旦读与写（或写与写）开始无锁赛跑，谁跑得快、谁跑得慢将直接导致非确定性结果（在写与写赛跑中，跑得更快先写进去的线程，其结果反而会被跑得慢的后到线程无情覆盖丢失！）。更可怕的是，在现代编译器的寄存器缓存优化与多核处理器的弱内存模型（Weak Memory Model，Store Buffer 与乱序执行）叠加下：

- **C11 / C++11 标准**：为了在所有硬件架构上压榨极致编译器优化（编译器默认假定在无同步原语区间内没有任何其他线程会偷偷篡改普通内存变量），**标准直接规定任何包含 Data Race 的程序均属于未定义行为（Undefined Behavior, UB）**！一旦触发 UB，编译器可以把 `while (!flag)` 优化成 `if (!flag) while(1);` 死循环，可以发生撕裂读（Torn Read，读到高 32 位新值拼上低 32 位旧值），甚至把函数指针表写坏导致跳转到任意机器码酿成远程代码执行安全漏洞！
- **Java 内存模型（JMM）与 Go 运行时**：虽然试图给非 `volatile` 普通字段的数据竞争划定一条安全保底线（例如 JMM 要求不能“无中生有 Out-of-Thin-Air”读出从未有人写过的魔法数 `42`，以保住 JVM 类型与内存安全沙箱），但在 Go 语言中对多字宽复合结构（如 `interface{}`、`slice`、`string`、内置 `map`）发生数据竞争同样会撕裂内部指针直接引发进程级崩溃或内存踩踏！

#### 真实代码踩中 Data Race 的两大原型与“单条 `iret` 指令逼出 RCU”的内核高光案例

不要以为自己不会写出裸奔的无锁 `sum++`。在真实大型项目中，99% 的数据竞争都是下面两种伪装形态的变体（原片 `00:47:00–00:50:00`）：

```c
// Case 1: 上错了锁（看似两边都工整地加了锁，实则锁的根本不是同一把钥匙，零互斥！）
void T_1() { mutex_lock(&A); sum++; mutex_unlock(&A); }
void T_2() { mutex_lock(&B); sum++; mutex_unlock(&B); }

// Case 2: 罕见路径忘记上锁（99% 主干路径都锁了 A，唯独某条异步回调/错误处理路径漏了锁！）
void T_1() { mutex_lock(&A); sum++; mutex_unlock(&A); }
void T_2() { sum++; }
```

而且，发生数据竞争的**“内存”不一定是全局变量，也可以是堆内存甚至线程自己的栈内存**；发起竞争的**“访问”也不一定是你写的 C 语句，甚至可以是操作系统内核中断返回时的单条汇编指令 `iret`**！

蒋老师在课堂黑板上（`00:50:00–00:53:48`）分享了他在南大《操作系统》实验课历史上埋过的一个“最高光时刻的并发 Bug”——理解了它，你就亲手重新发明了 Linux 内核引以为傲的 **RCU（Read-Copy-Update）** 同步机制：

![内核跨核线程迁移中单条 iret 指令借用栈内存引发的数据竞争与 RCU 起源课堂现场](os102/iret_stack_race_rcu_slide.png)
[00:50:40–00:53:30](https://www.bilibili.com/video/BV1Jg96BjE68/?t=3040) 课堂实拍画面：左侧黑板上蒋老师手绘了双核中断调度的致命栈竞争窗口——左列为 CPU 1 在中断返回指令 `iret` 弹出栈帧前仍借用着线程 `T1` 的内核栈，右列（标五角星处）为 CPU 2 已从全局就绪队列抢走 `T1` 并开始改写同一个 `T1` 栈帧！

我们把这个精妙绝伦的跨核栈内存数据竞争完整还原一遍：

1. **初始现场**：双核机器（CPU 1 与 CPU 2）。线程 `T1` 原本正在 **CPU 1** 上运行，此时时钟中断到来，CPU 1 硬件自动在 **`T1` 的内核栈**上压入中断现场（`RIP, CS, RFLAGS, RSP, SS`），并借用 `T1` 的栈进入内核中断调度器。
2. **危险的提前入队**：CPU 1 上的调度器决定把 `T1` 换下、切换到另一个线程 `T2`。于是 CPU 1 先把 `T1` 的线程控制块放回了全局可运行队列（此时持锁修改队列完毕后便释放了调度队列锁！），准备接下来切换栈指针并执行最后一条中断返回汇编指令 **`iret`**（`iret` 会从栈上最后读一次返回地址与状态寄存器弹栈跳转）。
3. **跨核光速抢跑撞车**：就在 CPU 1 释放队列锁之后、**尚未执行完栈切换与 `iret` 指令之前的那短短十几纳秒窗口**里，旁边嗷嗷待哺的 **CPU 2** 立刻抢到全局队列锁，把刚刚入队的 `T1` 领走并在 CPU 2 上恢复运行！
4. **栈内存 Data Race 爆炸**：CPU 2 上的 `T1` 一运行就开始调用函数往 **`T1` 的栈上疯狂压栈写数据（Write）**；而与此同时，CPU 1 的中断尾巴还在**从同一个 `T1` 的栈上读取寄存器准备返回（Read）**！CPU 1 读到了被 CPU 2 改乱的栈上返回地址，单条 `iret` 当场跳飞令整个操作系统内核崩溃（Triple Fault Reboot）！
5. **为什么普通锁救不了它，从而逼出了 RCU？** 因为在 CPU 1 执行 `iret` 彻底跳回用户态之后，就不可能再回来执行一句 `unlock()` 了——你没法用一把普通自旋锁横跨 `iret` 边界！唯一的破局之道是引入一段**宽限期（Grace Period）**：CPU 1 虽然把 `T1` 换下了，但必须等 CPU 1 彻底离开借用栈的危险读端临界区之后，才允许 `T1` 对其他 CPU 可见（或延迟释放/迁移资源）——这正是 Linux 内核中支撑十万级并发无锁读路径的 **Read-Copy-Update（RCU）** 的核心思想源泉！

---

### 4.2 动态捕捉数据竞争的两条技术路线：从 `qemu-memtrace.c` 到 `ThreadSanitizer` 向量时钟算法

既然连单条汇编指令和十万分之一概率的漏锁分支都能引发致命的数据竞争，我们怎么用 Harness Engineering 自动把它揪出来？核心思路非常直接：**只要把程序运行过程中的每一次 `lock` / `unlock` 同步操作和每一次内存 `Load`（读）/ `Store`（写）全部记录下来，实时检查不同线程对同一地址的读写之间是否存在 Happens-Before 路径即可！**

课堂 `tsan/` 演示包同时给出了**模拟器外部追踪**与**编译器插桩内置检测**两套完整方案（共 3 个官方源码文件：`trace-race.c`、`qemu-memtrace.c`、`race.c`）。

#### 路线一：全指令模拟器无侵入访存追踪（`tsan/trace-race.c` 与 `tsan/qemu-memtrace.c`）

如果手头只有一个不带源码或未重编译的二进制可执行文件，怎样追踪它的所有共享内存读写？蒋老师在课堂上现场展示了用 **QEMU 用户态 TCG 插件（`qemu-memtrace.c`，共 281 行）** 拦截访存的硬核黑科技（对应原片 `01:00:15–01:02:15`）。

先看它的配套测试靶场 `tsan/trace-race.c`（全 33 行）：两个线程完全不加锁地各自对全局变量 `long sum = 0;` 执行 `100,000` 次 `sum++`：

```c
#include <stdio.h>
#include <thread.h>
#include <thread-sync.h>

#define N 100000

long sum = 0;

void T_sum() {
    for (int i = 0; i < N; i++) {
        sum++;
    }
}

int main() {
    spawn(T_sum);
    spawn(T_sum);

    join();

    printf("sum = %ld  (expected %d)\n", sum, 2 * N);
    return 0;
}
```

在本机隔离编译运行 `./trace-race`，直接打印出了经典的丢失更新结果：`sum = 100000 (expected 200000)`。

接下来精读 `tsan/qemu-memtrace.c` 的核心架构。如果无脑把每条机器指令的所有访存（包括取指令、读 `.rodata` 常量字符串）全打印出来，日志瞬间就会膨胀到几十 GB。为此 `qemu-memtrace.c` 设计了一套精巧的**可写物理页集合过滤器（`rw_pages`）**，仅追踪真正可能发生写冲突的 **RW（可读可写）虚拟页**：

```c
/* tsan/qemu-memtrace.c 核心架构摘录（完整文件 281 行均按此四步协同） */
#define PAGE_SHIFT 12
#define PAGE_NR(a) ((uint64_t)(a) >> PAGE_SHIFT)
static GHashTable *rw_pages;   /* 记录所有已知具有写权限 (PROT_WRITE / PF_W) 的 4KB 页号 */

/* 第一步：启动时解析目标 ELF 文件头，将带 PF_W 可写标志的 PT_LOAD 段（.data / .bss）加入 rw_pages */
static void parse_elf_rw(const char *path) {
    /* 遍历 Elf64_Phdr: */
    if (ph[i].p_type == PT_LOAD && (ph[i].p_flags & PF_W)) {
        mark_range(ph[i].p_vaddr, ph[i].p_memsz); // 全局变量 sum 所在的页在此刻被精准标记！
    }
}

/* 第二步：注册系统调用回调 on_syscall，动态追踪运行时堆与线程栈页的创建、改权限与释放 */
static void on_syscall(unsigned int cpu, int64_t num, uint64_t a1, uint64_t a2, uint64_t a3, ...) {
    /* 同时兼容 x86_64 (9/10/11/12) 与 aarch64 (222/226/215/214) 四大内存系统调用号：
     * - mmap / mprotect: 若 prot 参数含 PROT_WRITE (a3 & 0x2)，调用 mark_range()，否则 unmark_range()
     * - munmap:          调用 unmark_range(a1, a2) 移除已释放映射
     * - brk:             堆顶指针上移时，将新增堆区间 [brk_current, ret) 标记为可写页 */
}

/* 第三步：翻译基本块回调 on_tb，为基本块内每条机器指令挂载访存钩子 on_mem */
static void on_mem(unsigned int cpu, qemu_plugin_meminfo_t info, uint64_t vaddr, void *udata) {
    if (!is_rw(vaddr)) return; // O(1) 过滤掉所有只读页访存！
    bool is_store = qemu_plugin_mem_is_store(info);
    uint32_t sz = 1u << qemu_plugin_mem_size_shift(info);
    fprintf(out, "T%u %c 0x%016" PRIx64 " %u\n", cpu, is_store ? 'W' : 'R', vaddr, sz);
}
```

看懂这套设计，你就掌握了动态二进制插桩（DBI，如 Valgrind Helgrind / QEMU TCG Plugin）的看家本领：**静态 ELF 段扫描抓全局区（`.data`/`.bss`） + 动态 `mmap`/`brk` 系统调用拦截抓堆区与线程栈区 + 指令级回调吐出 `T<cpu> <R|W> <vaddr> <bytes>` 轨迹**。

为了让你能彻底独立读懂官方 `tsan/qemu-memtrace.c` 的全部 281 行源码，我们进一步把其中最核心的**跨架构系统调用状态机 `on_syscall`（第 147–199 行）**与地址过滤边界拆解成一张精确的状态转移对照表：

| 拦截的 Linux 系统调用 | x86_64 号 / aarch64 号 | 内核参数与返回值判定条件 | `rw_pages` 哈希表状态变迁操作 | 覆盖的并发共享内存区域 |
| :--- | :---: | :--- | :--- | :--- |
| **启动静态解析 `parse_elf_rw`** | —（ELF 头解析） | `ph[i].p_type == PT_LOAD` 且 `ph[i].p_flags & PF_W` | `mark_range(p_vaddr, p_memsz)` | 全局已初始化数据段 `.data` 与未初始化数据段 `.bss`（如 `trace-race.c` 的全局变量 `sum`） |
| **`mmap`** | `9` / `222` | `ret >= 0`（映射成功）：检查保护位 `a3 & PROT_WRITE (0x2)` | 含写权限则 `mark_range(ret, a2)`；只读重映射则 `unmark_range(ret, a2)` | `pthread_create` 分配的子线程栈、`malloc` 大块内存分配、匿名共享映射区 |
| **`mprotect`** | `10` / `226` | `ret == 0`：检查新保护位 `a3 & 0x2` | 动态增删写权限时同步调用 `mark_range(a1, a2)` 或 `unmark_range(a1, a2)` | JIT 代码页权限切换、线程栈尾部只读警戒页（Guard Page）挖除 |
| **`munmap`** | `11` / `215` | `ret == 0` | `unmark_range(a1, a2)` | 线程退出销毁的栈空间、大块 `free` 归还操作系统的虚拟页 |
| **`brk`** | `12` / `214` | `a1 == 0` 记录初始 `brk_current = ret`；若 `ret > brk_current` | `mark_range(brk_current, ret - brk_current)` 并更新 `brk_current` | `malloc` 小对象池向上生长的传统连续堆区（Heap） |

当在 Linux 下使用 `qemu-x86_64 -plugin ./qemu-memtrace.so,elf=./trace-race -- ./trace-race` 运行刚才的无锁累加程序时，插件启动瞬间会先打印出 `.data`/`.bss` 可写段范围（例如 `memtrace: RW ELF segment 0x404000 - 0x404060`），紧接着在两条线程并发执行 `sum++`（编译为 `mov rax, [rip+sum]; add rax, 1; mov [rip+sum], rax`）时，精确吐出导致 `sum` 丢失更新的机器级交错证据：

```text
T0 R 0x0000000000404048 8   # 线程 0 从 .bss 读出旧值 sum = 0
T1 R 0x0000000000404048 8   # 线程 1 在线程 0 写回前，也读出同一个旧值 sum = 0！
T0 W 0x0000000000404048 8   # 线程 0 写回 1
T1 W 0x0000000000404048 8   # 线程 1 也写回 1 —— 两次自增合并成了一次，更新正式丢失！
```

同时注意 `qemu-memtrace.c` 自身也是一个很好的多线程编程范本：因为被模拟的目标程序有多个虚拟核（`vcpu`）并发触发 `on_syscall` 和 `on_mem`，插件内部专门使用了 GLib 的两把独立互斥锁——`rw_lock` 保护页表集合 `rw_pages`，`out_lock` 保护输出流 `out` 与计数器 `nr_access++`，且两把锁均为**绝不嵌套的叶锁（Leaf Locks）**，天然免疫死锁！

#### 路线二：工业界主力核武器 —— `ThreadSanitizer (TSan)` 向量时钟与影子内存原理

用 QEMU 模拟执行并把所有读写打成文本的开销高达几十到上百倍；而在日常 C/C++/Rust/Go 工程研发中，我们拥有由 Google 编译器团队研发、直接集成在 GCC / Clang（`-fsanitize=thread`）与 Go 工具链（`go test -race`）中的高速动态数据竞争检测器 —— **`ThreadSanitizer (TSan)`**（通常仅带来 $2\times \sim 10\times$ 的 CPU 开销，可直接在完整集成测试套件中常态化开启！）。

TSan 是如何在不打印任何日志文件的情况下，以 **$O(1)$ 级快路径开销**精确判定任意两次跨线程访存之间有没有 `happens-before` 偏序边的？核心武器是分布式与并发系统中最经典的**向量时钟（Vector Clocks）+ 影子内存（Shadow Memory）状态机**！

![数据竞争严格定义与 ThreadSanitizer 向量时钟检测原理](os102/data_race_happens_before_tsan.svg)
[00:53:50–00:57:20](https://www.bilibili.com/video/BV1Jg96BjE68/?t=3230) 据课堂黑板推导与 TSan 算法论文重绘：左侧展示课堂 `race.c` 中有锁路径如何通过 `unlock -> lock` 建立跨线程偏序边，而第 17 行的罕见漏锁 `sum++` 因缺失有向路径与另一线程形成并发冲突；右侧展示 TSan 的 1:4 影子内存字结构、向量时钟合并规则以及树莓派 5 47-bit 虚拟地址空间报错的根因。

我们用最简明的数学符号把 TSan 的运行时算法完整推导一遍。设系统中最多有 $M$ 个活跃线程，TSan 为每个线程 $u$ 维护一个长度为 $M$ 的**线程向量时钟** $\mathbf{C}_u$，并为每一把互斥锁 $m$（以及原子变量、条件变量）维护一个**同步对象向量时钟** $\mathbf{L}_m$：

1. **本地逻辑时钟推进**：线程 $u$ 每执行一次同步动作，就将自己的本地逻辑时钟分量 $\mathbf{C}_u[u]$（称为线程 $u$ 的当前 **epoch** 时钟戳）加 $1$。在任意时刻，$\mathbf{C}_u[v]$ 的物理含义极其直观：**“站在线程 $u$ 当前的视角，它通过历史同步链条已经确定知晓（happened-before）的线程 $v$ 的最新逻辑时钟进度”**。
2. **释放锁与获取锁时的时钟传递（建立 `unlock ->_hb lock` 偏序边）**：
   - 当线程 $u$ 执行 `mutex_unlock(&m)` 时，将自己的向量时钟快照发布到锁 $m$ 中，并推进自身 epoch；
   - 稍后当另一个线程 $w$ 执行 `mutex_lock(&m)` 成功获取同一把锁时，线程 $w$ 将锁 $m$ 中保存的时钟快照逐分量并入自己的向量时钟（Join / 逐元素取最大值）：

$$
\forall k \in \{1, \dots, M\}, \qquad \mathbf{C}_w[k] \leftarrow \max\bigl(\mathbf{C}_w[k],\; \mathbf{L}_m[k]\bigr)
$$

- $\mathbf{C}_w[k]$：线程 $w$ 当前向量时钟中记录的对线程 $k$ 的已知最新逻辑时间戳（非负整数 epoch）；
- $\mathbf{L}_m[k]$：上一次释放互斥锁 $m$ 的线程在解锁瞬间写入锁对象的第 $k$ 维逻辑时间戳（非负整数 epoch）。

3. **影子内存（Shadow Memory）与 $O(1)$ 数据竞争判据**：
   - 编译器对程序中每一次非原子内存读写插入钩子（如 `__tsan_read8(addr)` / `__tsan_write8(addr)`）。
   - TSan 将应用程序每 **8 字节对齐的内存单元（1 Application Word）** 固定映射为 **4 个 64 位的影子字（4 Shadow Words，在 TSan v3 中经紧凑编码进一步压缩）**。每个 Shadow Word 像一个高速槽位一样缓存着最近访问过这 8 字节的某次历史记录四元组：`s = (tid, epoch, is_write, addr_mask)`。
   - 当线程 $w$ 对地址 `addr` 发起一次新访问 $e_{\text{new}} = (w, \mathbf{C}_w[w], \text{rw}_{\text{new}})$ 时，只需用几条位运算指令加载对应的 4 个 Shadow Words，逐槽检查是否存在某个历史访问槽位 $s = (u, \text{epoch}_s, \text{rw}_s)$ 满足：

$$
(u \neq w) \;\land\; (\text{rw}_{\text{new}} = \text{W} \lor \text{rw}_s = \text{W}) \;\land\; \bigl(\text{epoch}_s > \mathbf{C}_w[u]\bigr)
$$

- $u, w$：历史访问与当前访问所属的线程编号（无量纲 ID）；
- $\text{rw}_s, \text{rw}_{\text{new}}$：历史与当前访问的读写属性（$\text{R}$ 表示读，$\text{W}$ 表示写）；
- $\text{epoch}_s$：线程 $u$ 当年执行那次历史访问时的本地逻辑时钟戳。

请细品最后那个不等式 **$\text{epoch}_s > \mathbf{C}_w[u]$** 的精妙之处：
- 如果线程 $u$ 当年改完 `sum` 后调了 `unlock(&lk)`，而线程 $w$ 此刻是在 `lock(&lk)` 之后来读写 `sum`，那么经过刚才的 `max` 合并，必有 $\mathbf{C}_w[u] \ge \text{epoch}_s$，不等式不成立——说明 $s \to_{\text{hb}} e_{\text{new}}$ 偏序成立，**安全放行**！
- 反之，只要线程 $u$ 漏锁了（或者拿错了锁 `B`），它的时钟就从未通过锁 `lk` 传递给线程 $w$，于是线程 $w$ 脑海里对线程 $u$ 的认知依然停留在旧时代（$\mathbf{C}_w[u] < \text{epoch}_s$），不等式瞬间命中——**哪怕两次访问在真实物理时间上隔了 50 毫秒、哪怕计算结果碰巧一分没丢，TSan 也会当场拉响 `WARNING: DATA RACE` 警报，并把新旧两次访问的完整代码调用栈打印出来！**

---

### 4.3 `tsan/race.c` 逐行剖析、课堂树莓派 5 47-bit VMA 现场翻车揭秘与 TSan 报错栈精读

现在来看课堂专门为 TSan 设计的靶场源码 `tsan/race.c`（全 30 行）：

```c
#include <thread.h>
#include <thread-sync.h>

#define N 1000000

long sum = 0;

mutex_t lk = MUTEX_INIT();

void T_sum() {
    for (int i = 0; i < N; i++) {
        mutex_lock(&lk);
        sum++;
        mutex_unlock(&lk);

        if (i % (N / 10) == 0) {
            sum++;
        }
    }
}

int main() {
    spawn(T_sum);
    spawn(T_sum);

    join();

    printf("sum = %ld\n", sum);
    printf("2*n = %ld\n", 2L * N);
}
```

这段代码的构造非常老辣：在 `1,000,000` 次循环中，每次循环第 12–14 行都规规矩矩地用 `mutex_lock(&lk)` 保护了 `sum++`；但每隔 `N / 10 = 100,000` 次循环（即每个线程仅触发 **10 次**，占总操作数的十万分之一！），第 16–18 行就会在**不持锁**的状态下偷偷多执行一次 `sum++`。

当我们在本机不挂任何检测器直接编译运行 `./race` 时，终端输出为：

```text
sum = 2000020
2*n = 2000000
```

看见没有？`2,000,000 + 2 * 10 = 2,000,020`，**二十次无锁自增居然一次都没撞车丢数**！如果你只写一个断言 `assert(sum == 2000020)` 做单元测试，这个十万分之一概率的隐蔽 Data Race 将轻松逃过你的测试网！

#### 课堂高能插曲：树莓派 5 的 47-bit 虚拟地址空间翻车事件（原片 `00:57:40–01:00:10`）

在课堂现场，当蒋老师信心满满地在自己的 **Raspberry Pi 5（树莓派 5，ARM64 架构）** 上执行 `gcc -O2 -g -fsanitize=thread race.c -o race-tsan` 并运行 `./race-tsan` 时，戏剧性的一幕发生了——程序没有打印出期待中的 Data Race 栈，反而瞬间报错退出（Exit code 66）：

```text
FATAL: ThreadSanitizer: unsupported VMA range
FATAL: Found 47 - Supported 39, 42 and 48
```

![课堂树莓派 5 运行 ./race-tsan 遭遇 47-bit 虚拟地址空间不兼容翻车与 Agent 现场排障画面](os102/tsan_rpi5_vma47_failure.png)
[00:57:40–00:59:30](https://www.bilibili.com/video/BV1Jg96BjE68/?t=3460) 课堂现场排障原片画面：右侧 VS Code 终端中 `./race-tsan` 报出 `FATAL: ThreadSanitizer: unsupported VMA range / Found 47 - Supported 39, 42 and 48`，下方 Coding Agent 正连续思考并尝试关 ASLR、换 `clang`、改静态链接与检查内核 `CONFIG_ARM64_VA_BITS` 配置。

为什么大名鼎鼎的 ThreadSanitizer 会在树莓派 5 上报 `unsupported VMA range (Found 47)`？（无独有偶，在本机新型 Apple Silicon macOS 内核升级后的地址空间布局下，旧版 Apple Clang 自带的 C TSan 动态库同样会因硬编码影子地址偏移不匹配而在初始化阶段触发 `SIGSEGV`，而采用新版 TSan v3 运行时的 `go run -race` 与标准 x86_64 48-bit Linux 环境则完全正常！）

这恰恰是一堂活生生的《操作系统虚拟内存管理》与《底层工具工程权衡》实战课：

1. **为什么 TSan 要死磕虚拟地址位数（VMA bits）？**
   回想前面 `qemu-memtrace.c` 是用 `GHashTable` 哈希表查地址的，每次访存都要算哈希、加锁查桶，慢了几十倍。TSan 为了把每次访存插桩压到极致的几条汇编指令，**彻底摒弃了哈希表，在进程启动瞬间直接调用 `mmap(MAP_NORESERVE)` 在虚拟地址空间里划出几块高达数 TB 的连续影子内存区**，然后用固定的硬编码位掩码宏（形如 `ShadowAddr = ((AppAddr & Mask) << 2) + Offset`）在 1 个时钟周期内直接算出影子地址！
2. **47-bit 页表是怎么来的？**
   传统 Linux ARM64 内核通常配置 39-bit（3 级页表，4KB 页）、42-bit（2 级页表，64KB 页）或 48-bit（4 级页表，4KB 页）虚拟地址空间，因此早期 LLVM/GCC 的 TSan 运行时源码只给 `39, 42, 48` 三种位宽硬编码了对应的 `Mask` 与 `Offset`，并在启动时探测栈/堆最高虚拟地址位数做死校验。而树莓派 5 官方 Raspberry Pi OS 为了适配 BCM2712 芯片的 **16KB 页大小（Page Size = 16KB）配合 3 级页表**（$14 + 3 \times 11 = 47$ 位！），将内核编译成了罕见的 **`CONFIG_ARM64_VA_BITS=47`**！旧版 TSan 启动自检一看到最高地址落在第 47 位，自己没配这套位掩码公式，只能当场罢工报错！（新版 LLVM `compiler-rt` 已通过补丁补充了 47-bit VMA 映射表，而在树莓派 5 上临时切回 4KB 页内核 `kernel8.img` 即 48-bit VMA 也能立即跑通。）

#### 手把手逐行读懂 TSan 真实报错栈报告

当我们在支持 48-bit / TSan v3 影子映射的环境下运行该十万分之一漏锁逻辑（以下展示本机隔离实测 TSan v3 引擎对完全同构代码的真实捕获输出，标准 C `clang -O1 -g -fsanitize=thread` 的报告版式与之逐字同构，唯一差别仅是函数名显示为 `T_sum` 与 `pthread_create`）：

```text
==================
WARNING: DATA RACE
Read at 0x00010319e5d0 by goroutine 7:
  main.worker()
      tsan_demo/main.go:19 +0xa4
  main.main.gowrap2()
      tsan_demo/main.go:31 +0x2c

Previous write at 0x00010319e5d0 by goroutine 6:
  main.worker()
      tsan_demo/main.go:22 +0x130
  main.main.gowrap1()
      tsan_demo/main.go:30 +0x2c

Goroutine 7 (running) created at:
  main.main()
      tsan_demo/main.go:31 +0x108

Goroutine 6 (running) created at:
  main.main()
      tsan_demo/main.go:30 +0xa8
==================
sum = 200020, 2*N = 200000
Found 1 data race(s)
```

以后无论你在 C++ 后端还是 Go 微服务日志里看到上面这个由双横线 `==================` 包围的 **`WARNING: DATA RACE`** 框，请按**四步标准解剖法**在 10 秒内直接锁定真凶：

1. **看第一段（当场被抓现行的访问）**：`Read at 0x00010319e5d0 by goroutine 7`（在 C TSan 中显示 `by thread T2: #0 T_sum race.c:13 ( mutex M0 held )`），定位到源码第 19 行（对应 `race.c` 第 13 行）——注意！**这行代码其实是老老实实持着互斥锁 `lk` 的那句 `sum++` 的读取阶段**！很多新手看到报错指在持锁行就懵了：“我都加锁了怎么还报我错？”——别急，往下看第二段！
2. **看第二段（影子内存里揪出来的无偏序历史黑手）**：`Previous write at 0x00010319e5d0 by goroutine 6`（在 C TSan 中显示 `by thread T1: #0 T_sum race.c:17` 且**持锁列表为空 `()`**！），精准指向第 22 行（对应 `race.c` 第 17 行）——正是 `if (i % (N / 10) == 0)` 里面那句**没加锁的 `sum++` 写入**！因为两边没有共持同一把锁，TSan 一眼识破它们之间没有 `happens-before` 边！
3. **看底部数值对照**：请看倒数第二行 `sum = 200020, 2*N = 200000`——**本次运行的结果 `200020` 依然一分没少、完全正确，但 TSan 照样以退出码 `66` 精准拦截并判了死刑！** 这就是基于向量时钟偏序分析相比传统“核对输出结果测试”降维打击般的威力！
4. **牢记 TSan 的动态边界**（课件第 322 行特别提醒）：TSan 依然是**动态分析工具**——首先，那条 `if` 分支必须在本次测试运行中至少被执行到；其次，如果线程 1 执行完漏锁写之后，碰巧在线程 2 还没被调度起来之前，线程 1 又跑进下一轮循环执行了一次 `unlock(&lk)`，而线程 2 恰好在这之后才执行 `lock(&lk)`，那么后续这组锁操作就会“歪打正着”给前面的漏锁写补上一条传递性的 `happens-before` 边，从而在那一次特定调度下放过它。因此工程实践中开启 `-fsanitize=thread` / `-race` 跑集成测试时，通常配合多核高并发压力反复跑数轮以充分暴露无偏序窗口。

---

### 4.4 关键升华：“没有 Data Race $\neq$ 没有并发 Bug！”——原子性违反（ABA）、`TOCTTOU`、顺序违反（BA）与 `GhostRace`

现在，我们来到了整讲认知升级最关键的分水岭（对应原片 `01:09:29–01:25:17`）：
既然数据竞争这么危险，那我耍个小聪明——**把程序里每一个共享变量封装成一个线程安全类，给每一次 `read()` 和每一次 `write()` 都单独套上一层 `lock(&A) ... unlock(&A)`（让 TSan 检查 100% 零 Data Race 绿灯通过），是不是从此就彻底消灭所有并发 Bug 了？**

蒋老师在黑板上用“掩耳盗铃”四个字一针见血地给出了否定答案：**大错特错！消灭了 Data Race 只不过是并发正确的入场底线，距离消灭非死锁并发 Bug（原子性违反 ABA 与顺序违反 BA）还差着十万八千里！**

#### 第一类高级非死锁 Bug：零 Data Race 下的原子性违反（Atomicity Violation, ABA）与系统级 `TOCTTOU`

先复现蒋老师在原片 `01:12:00–01:13:30` 黑板上亲手推导的**“偶数不变量崩塌”极简反例**：
假设业务规格要求全局变量 `sum` 对外可见的合法状态**永远是偶数**，每次业务更新需要连续做两次自增。某程序员为了“消除 Data Race”，给每次 `sum++` 都忠实地套上了保护锁 `A`：

```c
// 线程 1：每次单步访问 sum 都严格加了锁 A（本意是希望两次自增作为一个原子整体）
void T_even_updater() {
    mutex_lock(&B);              // 本想用外层锁 B 保护事务
    mutex_lock(&A); sum++; mutex_unlock(&A); // [A1] sum 变成奇数！
    /* ⚡ 就在两把小锁 A 释放与重获的缝隙里，锁 A 是空的！ */
    mutex_lock(&A); sum++; mutex_unlock(&A); // [A2] sum 恢复偶数
    mutex_unlock(&B);
}

// 线程 2：忘了拿外层事务锁 B（或错拿了锁 C），但读/写 sum 时依然乖乖拿了内层数据锁 A！
void T_observer_or_other() {
    mutex_lock(&C);              // 错拿了另一把外层锁 C
    mutex_lock(&A);
    if (sum % 2 != 0) {          // [B] 强势插入在 A1 与 A2 之间！当场观测到奇数值破坏不变量！
        abort();
    }
    mutex_unlock(&A);
    mutex_unlock(&C);
}
```

请问：**上面这段代码里存在哪怕半个字节的 Data Race 吗？**
**完全没有！** 因为世界上每一处读写变量 `sum` 的指令都严丝合缝地包裹在同一把锁 `A` 里面，用 `clang -fsanitize=thread` 或 `go test -race` 跑一万年也是 **0 Warnings**！但程序上线照样当场 `abort()` 崩溃——这就是最纯粹的 **原子性违反（Atomicity Violation, ABA）**：程序员大脑里需要保持原子的**语义事务边界**横跨了 `[A1, A2]` 两步，而物理互斥锁 `A` 却在半途提前松开了！（早期暴雪经典游戏《暗黑破坏神 Diablo I》著名的“复制顶级装备 Bug”也是同理：在角色弯腰捡起地上药水触发自动替换栏位的短短几帧动画窗口内，再次点击扔出装备，两段各自合法的事件处理代码发生 `ABA` 穿插，凭空复制出两把一模一样的神装；ASPLOS'08 论文收录的 MySQL `ha_innodb.cc` 真实 Bug 中，线程 1 先检查 `if (thd->proc_info)` 非空，还没来得及调用 `fputs(thd->proc_info, ...)`，线程 2 就插入进来执行了 `thd->proc_info = NULL;`，哪怕指针单次读写本身原子，照样瞬间空指针解引用崩溃！）

更让人拍案叫绝的是，**ABA 原子性违反不仅发生在同一进程的线程之间，还会发生在你的进程与操作系统内核文件系统之间**——这就是安全领域威名赫赫的 **`TOCTTOU`（Time-of-Check to Time-of-Use，检查时刻到使用时刻竞态漏洞）**（原片 `01:17:00–01:21:20`，引自 USENIX FAST'05 Wei & Pu 实证研究）：

![“没有 Data Race ≠ 没有并发 Bug”：锁粒度过细引发的原子性违反（ABA）与 TOCTTOU](os102/av_aba_without_data_race.svg)
[01:12:00–01:13:30](https://www.bilibili.com/video/BV1Jg96BjE68/?t=4320) 据课堂黑板例子与 FAST'05 `sendmail` 漏洞投影片重绘：左侧展示线程级细粒度锁虽然消除了 Data Race 却因中途放锁导致账户余额被扣穿至 `-60`；右侧展示具有 `root` 权限的 `sendmail` 在 `lstat` 检查与 `open` 打开两条系统调用间隙被普通用户偷换符号链接改写 `/etc/passwd` 提权的完整攻击链。

沿着上图右侧看清 `Unix sendmail` 本地提权攻击的恐怖之处：

1. **为什么会有这个问题？** `sendmail` 投递邮件守护进程以最高特权 **`root`** 身份运行。为了防止恶意用户把自己的邮箱文件 `/home/abc/mailbox` 软链接到系统敏感文件（如存放全系统账号列表的 `/etc/passwd`），程序员特意在打开文件前加了一步安全检查：
   - **`[Time of Check]`**：调用 `lstat("/home/abc/mailbox", &st)` 检查该路径是不是符号链接（Symbolic Link）。检查通过：它确实是用户 `abc` 目录下的一个普通文本文件！
   - **`[Time of Use]`**：紧接着下一行调用 `fd = open("/home/abc/mailbox", O_WRONLY | O_APPEND)` 打开该路径并把邮件正文追加写进去。
2. **攻击者如何隔空完成 ABA 强势插入？** 攻击者 `abc` 没有任何 `root` 权限，但他对自己家目录 `/home/abc/` 拥有完全的增删权限！他在后台跑一个死循环进程，一边给自己发包含伪造 `root` 账号格式（如 `hacker::0:0:root:/root:/bin/bash`）的邮件，一边高频交替执行：
   `unlink("/home/abc/mailbox"); symlink("/etc/passwd", "/home/abc/mailbox");`
3. **一击致命**：只要有一次替换恰好卡在 `sendmail` 执行完 `lstat()` 之后、进入 `open()` 之前的微秒级间隙里，当 `sendmail` 以 `root` 身份调用 `open()` 重新在内核 VFS 目录树中解析路径 `"/home/abc/mailbox"` 时，它跟随刚刚建好的符号链接直接打开并改写了普通用户绝无权限触碰的 **`/etc/passwd`**，整台服务器瞬间被提权攻陷！
4. **为什么用户态加锁毫无用处？该如何从系统架构根治？** 因为这里的“共享内存”根本不在你的进程地址空间里，而是**操作系统内核维护的文件系统目录树状态**！POSIX 没有提供一条“先检查不是软链接再打开”的组合事务系统调用，因此正统系统级防御必须双管齐下：
   - **架构降权（最小权限原则）**：`sendmail` 在写用户邮箱前必须先调用 `seteuid(abc_uid)` 放弃 `root` 身份降权为普通用户——没了 `root` 令牌，就算被软链接骗去开 `/etc/passwd` 也会被内核直接拒绝（`EACCES`）；
   - **基于文件描述符与原子标志消除二次路径解析**：直接在 `open` 时传入内核级原子标志 **`O_NOFOLLOW`**（若目标为符号链接则内核原子拒绝打开返回 `ELOOP`），打开拿到唯一绑定的文件描述符 `fd` 后，后续一切校验一律用 `fstat(fd, &st)` 对着底层 `inode` 做，绝不再传字符串路径名做二次解析！

#### 第二类高级非死锁 Bug：顺序违反（Order Violation, BA）与处理器投机执行 `GhostRace`

再看占非死锁 Bug 其余约 28% 的**顺序违反（Order Violation, OV / BA）**（原片 `01:21:25–01:25:15`）。课堂投影片展示了 ASPLOS'08 论文从 Mozilla Firefox（`macio.c` 与 `macthr.c`）中抓出的一个真实死挂案例：

![Mozilla io_pending 顺序违反（Order Violation, BA）真实死挂案例课堂投影片](os102/order_violation_mozilla_slide.png)
[01:21:25–01:22:15](https://www.bilibili.com/video/BV1Jg96BjE68/?t=4885) 课堂投影片展示的 Mozilla 异步 I/O 顺序违反 Bug：主线程 `Thread 1` 发起异步读 `S1: PBReadAsync(&p)` 后执行 `S2: io_pending = TRUE` 并在 `S3: while (io_pending)` 等待；程序员默认回调线程 `Thread 2` 的 `S4: io_pending = FALSE` 一定发生在 `S2` 之后（实线箭头），不料当异步读极快完成时 `S4` 抢在 `S2` 之前执行（虚线箭头），导致 `io_pending` 被主线程重新覆盖为 `TRUE` 后再也无人置假，浏览器永久卡死！

看懂这张投影片，你就能彻底分清**互斥（Mutex）**与**同步（Synchronization）**：
在上面 Mozilla 的代码里，**哪怕你给 `S2: io_pending = TRUE` 和 `S4: io_pending = FALSE` 都加上同一把互斥锁，这个死循环 Bug 会消失吗？一丁点都不会消失！** 因为如果异步回调线程 `Thread 2` 跑得快，它先抢到互斥锁把 `io_pending` 置为 `FALSE` 并解锁，随后主线程 `Thread 1` 再拿到互斥锁把 `io_pending` 覆盖为 `TRUE`，主线程紧接着进 `while (io_pending)` 照样等到海枯石烂！正确的改法必须是：**要么在调用 `PBReadAsync(&p)` 派生异步任务之前就先把 `io_pending = TRUE` 初始化好，要么用条件变量 / 信号量建立严格的先后因果序！**

同样的 `BA` 顺序违反在 C/C++ 内核与服务端中最致命的化身就是**并发释放后使用（Concurrent Use-After-Free, UAF）**，而到了 2024 年硬件安全顶会（IEEE S&P'24 *GhostRace: Exploiting and Mitigating Speculative Race Conditions*），研究者甚至发现：**即便软件层面的锁与指针置空顺序写得 100% 严丝合缝，现代 CPU 的分支预测投机执行（Speculative Execution）依然能跨过互斥锁制造出微架构级的幽灵 UAF！**

![顺序违反（BA）的信号量修复与处理器投机执行 GhostRace](os102/order_violation_ba_and_ghostrace.svg)
[01:22:18–01:25:15](https://www.bilibili.com/video/BV1Jg96BjE68/?t=4938) 据课堂黑板推导重绘：左栏展示 3 个工作线程与 1 个清理线程如何通过计数信号量（每个工作者彻底用完指针后再 `V`，清理者连续 `P` 三次后再 `free`）彻底根除并发 Use-After-Free；右栏还原课堂黑板手推的 `GhostRace`——当 `T1` 刚 `free(ptr)` 尚未执行 `ptr = NULL` 时，`T2` 在自旋锁 `if (atomic_xchg == 0)` 上的分支预测失败触发 CPU 投机执行偷跑进临界区解引用旧 `ptr`，在 L1 Cache 中留下侧信道泄密痕迹。

这也是为什么计算机科学巨擘 Hans-J. Boehm 在 PLDI'05 经典论文 ***Threads Cannot Be Implemented as a Library*** 中发出深刻警示、并被蒋老师在课堂上高度赞同的原因：把原始的 `pthread_mutex` / 条件变量当作普通 C 函数库丢给顺序思维的程序员去手工配对，就像让人赤手空拳在刀尖上跳舞，“极易搬起石头砸自己的脚”；现代系统语言之所以向 **Rust 的所有权与生命周期借用检查（`Send` / `Sync` 编译期静态消灭 Data Race 与并发 UAF）**、**Go 的 CSP 通道与结构化并发**演进，正是为了从语言抽象层拔掉程序员手工踩雷的引信！

---

### 4.5 对接 Go 后端工程实战：`go test -race` 底层 TSan 引擎与细粒度锁 TOCTOU 陷阱

> [!note] 延伸解释：从本讲 C 语言 `TSan` / `ABA` 直通 Go 后端高并发项目与面试实战
> 如果你日常使用 **Go 语言**开发后端微服务、分布式缓存或 AI Agent 编排系统，本讲所学的每一个底层字节都直接对应着你手头最重要的生产级武器：
>
> #### 1. `go test -race` / `go run -race` 的底层真相：正是同一个 C++ `ThreadSanitizer`！
> 很多 Go 开发者以为 `-race` 是 Go 运行时自己写的一个简单计数器，其实翻开 Go 源码树 `src/runtime/race/` 就会看到一系列预编译好的二进制归档文件 `race_linux_amd64.syso`、`race_darwin_arm64.syso`——**它们的源码正来自 LLVM `compiler-rt/lib/tsan` 的 C++ `ThreadSanitizer v3` 引擎！**
> - 当你敲下 `go test -race ./...` 时，Go 编译器在 SSA 中间代码层自动把所有非原子内存读写插桩为 `runtime.raceread` / `runtime.racewrite`；同时 Go 运行时的 `sync.Mutex`、`sync.RWMutex`、`sync.WaitGroup`、`chan` 发送与接收、`go func()` 创建协程，全都在底层显式调用 `__tsan_acquire` / `__tsan_release` 维护我们在 4.2 节推导的那套**向量时钟（Vector Clocks）与影子内存**！
> - **Go 项目最常被 `-race` 救命的两大高频事故**：
>   ① **内置 `map` 并发读写**：Go 原生 `map` 为追求极致单线程哈希性能未加任何内置锁，一旦一个 goroutine 读 `m[k]` 的同时另一个 goroutine 写 `m[k2]` triggering bucket 扩容分裂，线上会直接触发**连 `recover()` 都拦不住的进程级硬崩溃 `fatal error: concurrent map read and map write`**！开启 `go test -race` 后，哪怕压测时两个协程只各跑了一次没撞上崩溃，向量时钟只要发现两处 `map` 访问之间没有锁或 `chan` 同步边，当场就会打印出完整的双协程创建栈与读写行号！
>   ② **`for` 循环或异步重试中的闭包捕获共享变量**：多个 `go func()` 闭包同时读写外层函数的同一个 `err` 或切片元素 `res` 而未加锁/未按索引隔离，`-race` 一跑即现形。
>
> #### 2. 为什么 `go test -race` 全绿通过，线上钱包/库存还是会被并发扣成负数？（TOCTOU 实测）
> 初级后端工程师最容易犯的致命架构错误，就是把“封装线程安全对象”误解为**“给每个 Getter / Setter 小方法各自加一把 `mu.Lock(); defer mu.Unlock()`”**。请看下面这段我们在本机用 `go build -race` 实测运行的 35 行 Go 代码：

下面这段 Go 示例构造了一个看似每个方法都严谨加了 `sync.Mutex` 的 `SafeWallet`，并让两个并发协程同时检查余额是否够 80 元并扣款：

```go
package main

import (
	"fmt"
	"sync"
	"time"
)

type SafeWallet struct {
	mu      sync.Mutex
	balance int64
}

func (w *SafeWallet) GetBalance() int64 {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.balance
}

func (w *SafeWallet) Deduct(amount int64) {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.balance -= amount
}

func main() {
	w := &SafeWallet{balance: 100}
	var wg sync.WaitGroup
	for g := 0; g < 2; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			// 典型的 Check-Then-Act (TOCTOU) 原子性违反 ABA！
			if w.GetBalance() >= 80 {
				time.Sleep(5 * time.Millisecond) // 模拟风控校验或 RPC 延迟
				w.Deduct(80)
				fmt.Printf("goroutine %d deducted 80\n", id)
			}
		}(g)
	}
	wg.Wait()
	fmt.Printf("final balance = %d\n", w.GetBalance())
}
```

在本机开启 `-race` 编译并运行（`go build -race -o wallet_toctou wallet_toctou.go && ./wallet_toctou`），真实核验输出如下：

```text
goroutine 1 deducted 80
goroutine 0 deducted 80
final balance = -60
```

**TSan（`-race`）全程静默，0 告警，退出码为 `0`！但初始 100 元的账户被两个协程各扣走 80 元，最终余额直接被打穿成 `-60` 元造成线上真实资损！**
原因与修复方案现在已经一目了然：
- **原因**：`GetBalance()` 返回的瞬间锁就已经被 `defer w.mu.Unlock()` 释放了，两个协程对 `w.balance` 的四次底层内存访问被 `mu` 串成了合法的 `G0:Read -> G1:Read -> G1:Write -> G0:Write` 偏序链（因此**零 Data Race**），但业务层面的 `[读取判断 >= 80, 执行扣减 80]` 原子性被彻底撕裂成了 **ABA 穿插**！
- **Go 后端正确锁边界设计**：绝不要向外暴露孤立的细粒度状态检查后让调用方自己去组合写操作，而应把**完整的“检查并修改”原子事务封装在同一次持锁临界区内**（例如提供单一原子方法 `func (w *SafeWallet) TryDeduct(amount int64) bool`，在一次 `w.mu.Lock()` 内同时完成 `if w.balance < amount { return false }` 与 `w.balance -= amount`；在分布式数据库层则对应单条条件更新 `UPDATE wallet SET balance = balance - 80 WHERE id = ? AND balance >= 80` 或 `SELECT ... FOR UPDATE` 悲观行锁）。

此外，在 Go 微服务代码评审（Code Review）与面试中，还应将以下两类能被 `go test -race` 一眼抓获的高频数据竞争模式列入必查清单，与上面的 `SafeWallet` 原子性违反对照记忆：

```go
// 高频竞态陷阱 A：内置 map 并发读写（线上直接触发不可 recover 的 fatal error 进程崩溃！）
var cache = make(map[string]string)
// ✗ 错误：Goroutine 1 执行 _ = cache["k1"] 的同时，Goroutine 2 执行 cache["k2"] = "v2"
//   即使两个 key 完全不同，map 扩容 rehash 搬迁桶时也会撕裂内部指针！
// ✓ 修复：读多写少场景封装 sync.RWMutex（读用 RLock，写用 Lock），超高并发用分片锁 ShardedMap 或 sync.Map。

// 高频竞态陷阱 B：异步闭包共享外层可变状态（无偏序并发写同一变量）
func FanOutBuggy(urls []string) error {
	var lastErr error // 多个协程共享同一个栈逃逸到堆上的 error 变量（16 字节双字接口结构！）
	var wg sync.WaitGroup
	for _, u := range urls {
		wg.Add(1)
		go func(target string) {
			defer wg.Done()
			if err := fetch(target); err != nil {
				lastErr = err // ☠ Data Race！不仅被 -race 秒抓，还会发生 interface{itab, data} 双字撕裂崩溃！
			}
		}(u)
	}
	wg.Wait()
	return lastErr
}
// ✓ 修复：每个协程将结果写入各自独占下标的预分配切片 errs[idx] = err（无锁零竞争），或用互斥锁 / errgroup.Group 收集。
```

### 自测

1. **Happens-Before 与 TSan 误判辨析**：假设线程 `T1` 和线程 `T2` 共享全局变量 `int x = 0;` 以及两把不同的互斥锁 `mutex_t m1, m2;`。`T1` 执行 `mutex_lock(&m1); x = 1; mutex_unlock(&m1);`，`T2` 执行 `mutex_lock(&m2); int r = x; mutex_unlock(&m2);`。请问：① 这段代码是否存在 Data Race？② 如果某次运行时 `T1` 恰好在 `T2` 被 `spawn` 创建**之前**就已经执行完了，TSan 会报 Data Race 吗？如果 `T1` 和 `T2` 均在 `main` 中先后 `spawn` 并发运行，但 `T1` 碰巧比 `T2` 早跑完 10 毫秒，TSan 会报 Data Race 吗？
2. **原子性违反（AV）与顺序违反（OV）精准诊断**：某日志组件有两个线程：初始化线程 `T_init` 执行 `log_buf = malloc(4096); log_ready = 1;`，工作线程 `T_work` 执行 `if (log_ready) { memcpy(log_buf, msg, len); }`（为简便假定所有变量读写均已用同一把互斥锁 `lk` 逐句单独包住，即 `lock(&lk); log_buf = malloc(4096); unlock(&lk);` 等）。请问这段代码同时潜藏了什么问题？如果工作线程需求改为“必须等日志缓冲区初始化完成后把第一条启动日志写进去，绝不能丢弃”，仅靠互斥锁 `lk` 能修好吗？写出正确的同步修复思路。

### 参考解答

1. **错锁与向量时钟偏序判定**：
   - ① 当 `T1` 与 `T2` 并发运行时，**存在典型的 Case 1（上错了锁）Data Race**！因为 `m1` 与 `m2` 是两个互不相干的同步对象，`unlock(&m1)` 只更新向量时钟 $\mathbf{L}_{m1}$，`lock(&m2)` 只合并 $\mathbf{L}_{m2}$，线程 `T2` 的向量时钟中关于 `T1` 的分量 $\mathbf{C}_{T_2}[T_1]$ 完全没有推进。
   - ② **关键区别**：如果 `T1` 在 `main` 调用 `spawn(T2)` **之前**就已经在主线程中跑完，由于父线程的 `spawn` 操作天然建立 `父线程 spawn 前的所有操作 ->_hb 子线程首条指令` 的偏序边（子线程创建时直接继承父线程当时的向量时钟快照），此时**既无 Data Race，TSan 也绝不报错**；但只要 `T1` 和 `T2` 是被 `main` 并发 `spawn` 出来的兄弟线程，**即便物理时间上 `T1` 比 `T2` 早跑完 10 毫秒**，由于两者之间没有任何跨线程同步边传递时钟，`T2` 读 `x` 时依然满足 $\text{epoch}_{T_1} > \mathbf{C}_{T_2}[T_1]$，**TSan 100% 当场捕获并报出 `WARNING: DATA RACE`**！
2. **互斥 vs 同步的修复辨析**：
   - **现状诊断**：① 若当前代码已有 `if (log_ready)` 守卫，且 `T_init` 严格按**先赋 `log_buf`、解锁、再锁并置 `log_ready = 1`** 的顺序执行，由于锁 `lk` 的 `unlock -> lock` 保证了内存可见性，一旦 `T_work` 读到 `log_ready == 1`，`log_buf` 必然已非空；但倘若存在第三个关闭线程 `T_close` 执行 `lock(&lk); free(log_buf); log_ready = 0; unlock(&lk);`，`T_work` 在 `if (log_ready)` 解锁后与 `memcpy` 加锁前的缝隙里就会立刻遭遇 **ABA 原子性违反（并发 Use-After-Free）**！
   - **需求升级后的顺序违反（OV / BA）**：若要求第一条启动日志**绝不能因为 `T_work` 跑在 `T_init` 前面看到 `log_ready == 0` 就被跳过丢弃**，这就是典型的 `Init(A) -> WriteLog(B)` 顺序约束，**仅靠互斥锁 `lk` 绝对修不好**（加再大的锁，`T_work` 先抢到锁时缓冲区依然还没分配）。
   - **正确修复**：引入条件变量 `cond_t cv` 配合互斥锁 `lk`（或初始值为 `0` 的信号量 `sem_t ready_sem`）。`T_work` 持锁进入 `while (!log_ready) cond_wait(&cv, &lk);`，在**仍持有同一把锁 `lk`** 的状态下直接完成 `memcpy(log_buf, msg, len);` 后再解锁（既用条件变量钉死了 `Init -> Use` 的先后顺序消灭了 OV，又用同一把锁包住检查与写入消灭了与关闭线程之间的 AV！）。

---

## 总结与延伸：从防御性锁工程到 Agentic AI 时代的可审计执行轨迹

在课程的最后三分钟（对应原片 `01:25:18–01:28:49`），蒋老师将整堂课关于死锁、数据竞争、原子性违反与顺序违反的技术细节，重新收束到了面向未来的 **Harness Engineering（驾驭工程）** 宏大图景上：

1. **为什么传统工具能管住 `Lockdep` 与 `TSan`，却很难自动抓出高层的 `ABA`（原子性违反）与 `BA`（顺序违反）？**
   因为“两把锁之间的间隔不该成环”和“同一块内存不该无偏序并发写”属于**通用机械规则（Formal Semantics 形式化语义）**，工具不需要懂你的业务是在算账还是在控制放射治疗仪就能判定；但“查询余额和扣减余额这两步在业务上必须合并成一个原子事务”或“打开的文件不该在半途变成指向 `/etc/passwd` 的符号链接”，属于**高层业务意图（Informal Semantics 非形式化语义）**！
2. **Agentic AI 时代的“加强版 Lockdep”——可审计的执行轨迹（Auditable Traces）**：
   既然程序的每一次执行都可以像性能分析工具 `Perfetto` 一样被完整对齐到统一的多线程时间轴上，而程序本身又是人类真实意图在信息世界的投影（就像人吃早饭是为了补充能量、来上课是为了学会系统设计一样，每个函数调用都有它明确的业务动机），未来的大型并发系统完全可以在运行时或测试态让关键函数输出结构化的**自解释语义日志（Informal Semantics Trace）**。当底层形式化引擎（`Lockdep` + `TSan`）守住无死锁、无数据竞争的刚性底线，上层大模型审计 Agent 对着对齐在时间轴上的函数意图轨迹实时巡检“不该被异动穿插的 `ABA` 窗口”与“颠倒了因果预期的 `BA` 事件”，并发软件工程的可靠性边界将被推向全新的高度。

最后，用两张全景速查表将本讲密集的核心术语辨析与四大并发 Bug 工程反制武器浓缩归档，供日常写代码与排障随时检索：

### 本讲核心术语与易混概念速查表

| 核心术语 / 机制 | 首次引入它要解决的问题 | 极易混淆的对象与本质区别 | 正文定位 |
| :--- | :--- | :--- | :--- |
| **海森堡 Bug（Heisenbug）** | 解释为何并发 Bug 极难靠黑盒测试重现且加 `printf` 即隐身 | **普通确定性逻辑 Bug（Bohrbug）**：后者相同输入必现，前者受微秒级调度与 `printf` 内部锁时序扰动支配 | 导读 |
| **`spin_lock_irqsave`** | 防止内核线程持自旋锁期间被同核硬件中断抢占并重入同锁（AA 死锁） | **普通 `spin_lock`**：仅原子改内存锁字不关本核中断，一旦中断处理程序也用该锁即刻冻死整颗 CPU 核 | 2.1 节 |
| **严格锁排序（Lock Ordering）** | 以零回滚代价打破 Coffman 第四条件（循环等待），根除 ABBA 死锁 | **可重入锁（Reentrant Mutex）**：可重入锁只防单线程 AA 自锁，防不了多线程 ABBA 环，且易掩盖半成品不变量破坏 | 2.3 节 |
| **叶锁（Encapsulated Leaf Lock）** | 解决数千把锁规模下程序员算不清全局锁层级的工程扩展难题 | **全局大锁（Big Lock）**：大锁牺牲全部并行度；叶锁封装在模块内且持锁绝不外调，兼具高并发与天然无环 | 2.4 节 |
| **`Lockdep`（动态死锁预测器）** | 在**未发生死锁**的正常执行中，通过锁依赖有向图抓出潜在锁顺序环 | **事后死锁转储（GDB 栈回溯）**：GDB 只能等线上真卡死后看现场；`Lockdep` 只要正反路径各跑过一次即 100% 预警 | 3.2～3.4 节 |
| **数据竞争（Data Race）** | 严格界定编译器/硬件层面非法无序并发内存访问（C/C++ 直接定为 UB） | **广义竞态条件 / 原子性违反（Race Condition / ABA）**：每步单独加小锁可消除 Data Race，但仍会触发余额扣穿等 ABA Bug | 4.1 & 4.4 节 |
| **`ThreadSanitizer (TSan)`** | 用向量时钟与影子内存动态捕捉无 `happens-before` 偏序的并发读写 | **`Lockdep`**：`Lockdep` 查“锁与锁之间的嵌套环”，`TSan`（及 `go test -race`）查“内存读写之间的偏序缺失” | 4.2～4.5 节 |
| **`TOCTTOU` vs `GhostRace`** | 揭示超越普通线程锁边界的系统级与硬件微架构级并发漏洞 | **普通用户态线程竞态**：`TOCTTOU` 竞争内核文件系统目录树（需 `O_NOFOLLOW`），`GhostRace` 源于 CPU 分支预测投机越锁 | 4.4 节 |

### 四大并发 Bug 与工程反制武器总表

| 并发 Bug 类型 | 核心触发模式 | 典型工程灾难现场 | 静态/编码防御规范 | 运行时动态检测神器 |
| :--- | :--- | :--- | :--- | :--- |
| **AA 型自死锁** | 同一线程对不可重入锁重复加锁（$A \to A$） | 跨文件回调重入；内核持自旋锁未关中断被同核 IRQ 重入 | 拆分外部加锁入口与内部 `_locked` 函数；内核中断共享锁必用 `spin_lock_irqsave`；RAII 防漏解锁 | **`Lockdep`**（`has_path(A, A)` 首行抓自环 + 内核 `HARDIRQ` 状态位检查） |
| **ABBA 型循环死锁** | 多线程以相反顺序嵌套持锁请求成环（$A \to B$ 与 $B \to A$） | 五哲学家全拿左叉；并发调用 `swap(1, 2)` 与 `swap(2, 1)` | **严格锁排序（Lock Ordering）**（按锁内存地址或层级号从小到大申请）；**叶锁封装（Leaf Lock）** | **`Lockdep`**（`LD_PRELOAD` / `CONFIG_PROVE_LOCKING` 在无死锁运行中构建锁依赖有向图抓环） |
| **数据竞争（Data Race）** | 不同线程无 `happens-before` 偏序访问同地址且至少一写 | 上错了锁（Case 1）；罕见分支漏锁（Case 2）；跨核迁移 `iret` 借栈竞态；Go `map` 并发读写崩溃 | 明确“哪把锁保护哪份数据”；Rust `Send`/`Sync` 编译期借用检查；内核宽限期延迟回收（RCU） | **`ThreadSanitizer (TSan)`**（C/C++ `-fsanitize=thread`、Go `go test -race`，向量时钟 + 影子内存） |
| **原子性违反（AV / ABA）** | 预期原子的多步事务中途放锁或跨系统调用，被他方插入篡改 | 细粒度锁先 `GetBalance` 后 `Deduct` 扣成负数；Therac-25；`sendmail` 软链接 `TOCTTOU` 提权 | **将互斥锁边界扩大到完整 Check-Then-Act 业务事务**；系统调用使用 `O_NOFOLLOW` + `fstat(fd)` + 进程降权 | 事务级不变量断言（Assertions）、确定性并发模糊测试（Concurrency Fuzzing）与时间轴语义轨迹审计 |
| **顺序违反（OV / BA）** | 误以为互斥锁能保先后顺序，缺少同步导致 `Use` 跑在 `Init` 后或 `Free` 跑在 `Use` 前 | Mozilla `io_pending` 死循环；并发 `Use-After-Free`；CPU 投机执行越锁侧信道 `GhostRace` | **用条件变量（`while (!cond) wait`）、信号量（`P/V`）、`join` 或 `sync.WaitGroup` 建立强制因果序**；高敏锁加 `lfence` | AddressSanitizer（`ASan` 抓 UAF）+ `TSan` + 可审计时间轴事件序列检查 |
