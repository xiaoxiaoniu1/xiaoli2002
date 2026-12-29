# Go 并发、GMP 调度与内存 GC：面试问答

[[01-课程与知识笔记/07-双栈面试八股库/00-从这里开始|返回题目入口]] · 主读本地 [go-concurrency-questions.md](file://~/Developer/courses/interview-guides/JavaGuide/docs/go/go-concurrency-questions.md)、[go-runtime-questions.md](file://~/Developer/courses/interview-guides/JavaGuide/docs/go/go-runtime-questions.md) 与 [go-gpm.md](file://~/Developer/courses/interview-guides/interview-go/base/go-gpm.md)。

## 1. Goroutine 和操作系统线程差在哪？讲清 GMP 模型与抢占调度。

OS 线程栈通常固定数 MB，创建与切换需陷入内核态（微秒级）；Goroutine（`G`）初始栈仅 **2KB** 且按需动态伸缩，由 Go Runtime 在用户态调度（纳秒～百纳秒级），轻松支撑数万并发。  
- **GMP 分工**：`G` 是待执行协程（含栈与程序计数器）；`M` 是绑定的内核线程；`P`（逻辑处理器，默认等于 CPU 核数 `GOMAXPROCS`）维护本地可运行队列（容量 256，无锁快速取 G）。本地队列空时先从全局队列取一批（每调度 61 次也会主动查全局队列防饿死），再从其他 `P` 的本地队列偷一半（**Work Stealing**）。当 `G` 发生阻塞系统调用时，`M` 与 `P` 解绑（**Hand Off**），`P` 挂载空闲或新建 `M` 继续跑其余 `G`。  
- **抢占演进**：Go 1.14 之前仅在函数调用栈扩张检查点协作式抢占，纯算术死循环 `for {}` 会霸占 `P` 导致 STW 卡死；Go 1.14+ 引入基于操作系统信号（`SIGURG`）的**异步抢占**，`sysmon` 监控到 `G` 运行超 10ms 即可发信号中断让出 `P`。

## 2. `channel` 底层 `hchan` 是什么结构？操作 `nil` 或已关闭 `channel` 会怎样？

`hchan` 核心包含：有缓冲区的环形数组 `buf`、读写索引 `sendx/recvx`、阻塞读/写协程双向链表 `recvq/sendq`（存 `sudog`）、关闭标志 `closed` 以及一把保护结构体的互斥锁 `lock`（证明 channel 并非无锁，而是 runtime 帮你加锁或直接跨栈拷贝）。  
- **对 `nil` channel**：读、写都会**永久阻塞**（在 `select` 中可用于动态屏蔽某个分支）；关闭 `nil` channel 直接 **panic**。  
- **对已关闭 channel**：**写**直接 **panic**；**再次关闭**直接 **panic**；**读**不会阻塞——若缓冲区还有剩余元素会依次读出且 `ok == true`，读空后立即返回元素类型的零值且 `ok == false`。

## 3. `Mutex` 饥饿模式、`sync.Map` 与分片锁（如 `OmniDesk` WS 32 分片）怎么选？

- **`sync.Mutex` 双模式**：正常模式下新来的运行态协程有自旋优势，抢锁更快，但队列头等待的老协程可能一直抢不过；一旦老协程等待超过 **1ms**，锁切入**饥饿模式**，所有权直接移交给等待队列头，新来协程禁止自旋直接排队尾，直到队尾或等待 `< 1ms` 切回正常模式，防止长尾延迟。  
- **并发 Map 选型**：`sync.Map` 采用 `read`（原子无锁读）+ `dirty`（加锁写，miss 达到阈值提升为 `read`）双 map 空间换时间，仅适合**读远多于写、key 集合相对稳定**的配置/路由缓存；对于连接频繁上下线、读写都高的长连接管理器（如 `OmniDesk` WebSocket Hub），`dirty` 频繁失效拷贝反而劣化，采用 **按 `userID/connID` 哈希的 32 分片 `RWMutex + map`** 能显著降低锁粒度且内存可控。

## 4. `context.Context` 是如何实现跨协程与跨服务级联取消的？

`Context` 通过树形父子结构组织（`cancelCtx` 在父节点 `children` 集合注册自身）。父节点超时（`WithTimeout`）或主动调用 `cancel()` 时，会关闭自身的 `done` channel（利用“关闭 channel 会广播唤醒所有监听该 channel 的 `select`”特性），并递归向下取消所有子孙节点、同时从父节点摘除自己防内存泄漏。在 `OmniDesk` 中，前端断开 WebSocket → Go 网关取消请求 `ctx` → 通过 gRPC HTTP/2 `RST_STREAM` 帧传到 Python 服务 → 立即中止正在流式生成的 LLM 调用，避免算力浪费和孤儿写入。

## 5. 什么是内存逃逸？Go 三色标记 GC 为什么要用混合写屏障？

- **逃逸分析**：编译器在编译期决定变量分在栈上（随函数返回自动释放，零 GC 压力）还是逃逸到堆上（由 GC 回收）。返回局部变量指针、赋给 `interface{}` 动态类型、闭包引用外部变量、切片容量超大或运行期才确定，都会触发逃逸（可用 `go build -gcflags="-m"` 查看）。  
- **三色标记与混合写屏障**：白色为待回收、灰色为已发现待扫描引用、黑色为已扫描完确定存活。并发标记期间若不加约束，“黑色对象新增指向白色对象引用，同时灰色对象删掉对该白色对象的路径”会导致活对象被误删。Go 1.8+ 采用**混合写屏障**（GC 开始时栈上可达对象直接标黑，栈上操作无需开写屏障保性能；堆上被删除和被新引用的对象统一涂灰），几乎消除了二次扫描栈的 STW 耗时（通常降至亚毫秒级）。

## 6. Goroutine 泄漏常见在哪些地方？怎么用 `-race` 和 `pprof` 抓出来？

高频泄漏现场：① 向无接收方的无缓冲/已满 `chan` 发送，或从永不发送也不 `close` 的 `chan` 接收（如超时分支先返回了，后台子协程没监听 `ctx.Done()` 卡死在 `ch <- res`）；② `http.Client` 未设 `Timeout` 或未执行 `defer resp.Body.Close()` 导致底层连接读写协程挂死；③ `Mutex` 死锁或 `WaitGroup.Add/Done` 不配对。  
排查：单测开 `go test -race` 捕获并发数据竞争；线上接入 `net/http/pprof` 抓取 `/debug/pprof/goroutine?debug=2` 查看成千上万协程阻塞在哪一行调用栈，对比时间窗口前后的 `heap` profile 定位内存只增不降的对象。

---

## 主动回忆记录区（由 `go-agent-recall` 自动追加）

当前掌握进度与详细口述纠错记录在运行 `go-agent-recall` 时自动写入下方。
