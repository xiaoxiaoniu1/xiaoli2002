---
tags: [项目/Murmur, Go后端, 视频精讲]
---
# ep08 · 并发 Worker 与优雅停机

[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/00-原版学习地图与进度|原版学习地图]] · [[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/01-Go热身与跟练任务#D08 两个 Worker 同时干活|D08 练习]] · [官网第 9 节](https://www.fiston.dev/learn/go-system-design-build-a-social-network-backend/many-workers-and-the-queue-s-limit) · [集末代码 b5abe9d](https://github.com/xiaoxiaoniu1/Murmur-Original/tree/ep08) · [对照上集](https://github.com/xiaoxiaoniu1/Murmur-Original/compare/ep07...ep08) · [先读 `internal/jobs/jobs.go`](https://github.com/xiaoxiaoniu1/Murmur-Original/blob/ep08/internal/jobs/jobs.go)

**发帖只花了 5.2 毫秒，为什么有人要等近 28 秒？** 前一个数取自发帖请求的中位数，后一个数来自整批后台任务最慢的一条。它们甚至没有测同一段路。把服务拆成 API 和 Worker 之后，必须分别回答作者等了多久、关注者何时可能看到、停进程会留下什么。

[原片第八集 · Many Workers, and the Queue’s Limit](https://www.youtube.com/watch?v=FxtqnipBDFo&t=19144s)　05:19:04 至 06:09:21。代码从 `origin/ep07@6c48716` 读到 [原版 ep08 快照](https://github.com/xiaoxiaoniu1/Murmur-Original/tree/b5abe9d6df575efc7254a2a7691ece8df697220a)。先沿时间线找出修改理由，再用最终版做对照实验。文中 k6、终端截图和投影片数值均为课堂记录。本机验证另列。

全长 50 分 17 秒。[两类观测](https://www.youtube.com/watch?v=FxtqnipBDFo&t=19203s) · [固定输入](https://www.youtube.com/watch?v=FxtqnipBDFo&t=19769s) · [并行认领](https://www.youtube.com/watch?v=FxtqnipBDFo&t=19872s) · [四轮结果](https://www.youtube.com/watch?v=FxtqnipBDFo&t=20390s) · [中途停机](https://www.youtube.com/watch?v=FxtqnipBDFo&t=20406s) · [排空速度](https://www.youtube.com/watch?v=FxtqnipBDFo&t=21136s) · [检查资源](https://www.youtube.com/watch?v=FxtqnipBDFo&t=21362s) · [持有快照](https://www.youtube.com/watch?v=FxtqnipBDFo&t=21768s)

## 一、给排队的帖子装两只表

![从 API 事务到异步扇出](figures-murmur-08/m08-19192-pipeline.png)
[05:19:04–05:20:04](https://www.youtube.com/watch?v=FxtqnipBDFo&t=19144s) 顺着 1、2、3、4 看，作者等到事务提交，右下角的 Worker 逐个领任务，最后一步才碰 Redis。

### 沿着一条请求找计时边界

上集用五次尝试上限、退避、死任务和超时回收处理故障，但一个循环在忙时不能同时处理下一条。老师回忆，20 秒的发帖曾让后台忙了约两分钟。即使没有报错，这个问题也会出现。

以下为按源代码构造的跟练请求，可先按第二章准备独立种子库和本机 API，先不开 Worker。`seed-token-467` 是生成器给练习账号的令牌。把数字换成你库中确实有关注者的普通作者也可以。

```bash
curl -i http://localhost:8081/posts \
  -H 'Authorization: Bearer seed-token-467' \
  -H 'Content-Type: application/json' \
  -d '{"body":"追踪这条扇出"}'
```

1. `cmd/api/main.go` 的 `u.Auth(p.Create)` 认出作者。`internal/posts/posts.go` 校验正文为 1 至 280 个 Unicode 码点，在 `pgx.BeginFunc` 内插帖子、取回编号 P 和创建时间，再向 `jobs` 写入 `kind=fanout` 和载荷 `{"author":467,"post":P}`。任一步报错都不能返回正常成功。
2. 正常响应是 HTTP 201，JSON 有 `id=P`、`user_id=467`、`body`、`created_at`。此时查 `make jobs` 应看到 `waiting` 行。若 Worker 已开，它可能快到让你查不到。`jobs.id` 是任务号，P 是帖子号，两种编号独立。
3. Worker 原子认领后，行变成 `running`，尝试次数加一。`internal/timeline/timeline.go` 的 `RunFanOut → Push` 查关注者，为已存在的 `timeline:<读者号>` 有序集合执行脚本，按 P 做成员和分数并裁剪。未建缓存的读者由读取时重建，达到大号阈值的作者走读时合并。成功后 Worker 删除任务。此时再查 `make jobs` 和相应热读者的 `ZSCORE`，前者少一行，后者在该帖未被裁掉时应等于 P。

[05:20:04–05:20:55](https://www.youtube.com/watch?v=FxtqnipBDFo&t=19204s) 老师把问题缩成两个数。**深度**是此刻 `waiting` 的条数，包括退避中还没到期的任务。**等待**是单条成功路径从入队到处理完并执行删除的时间，包含排队、重试和执行。它只是关注者延迟的近似值，不能说明客户端何时刷新，也看不到一直未完成的任务。故障时若只看成功样本，越慢的任务越可能还没入样。

### 为什么不能拿 run_at 当起点

[05:20:55–05:22:06](https://www.youtube.com/watch?v=FxtqnipBDFo&t=19255s) 在 `internal/jobs/jobs.go` 中，首次入队时把应用侧的一个 `time.Now()` 传给两个列。之前已有的行不因代码改动自动重写。

```sql
insert into jobs (kind, payload, created_at, run_at)
values ($1, $2, $3, $3)
```

`claim` 的 `returning id, kind, payload, attempts, created_at` 与 `Scan(&j.id, &j.kind, &j.payload, &j.attempt, &j.queued)` 一一对应。失败可改 `run_at`，不改 `created_at`。例如 10:00:00 入队，10:00:06 到第二次可执行时刻，10:00:09 删除，算的是 9 秒。若从 `run_at` 减就只剩 3 秒。不同主机的应用时钟还须足够一致。

[05:24:42–05:25:42](https://www.youtube.com/watch?v=FxtqnipBDFo&t=19482s) 给 `Worker` 加 `done tally`。处理器成功后执行 `delete from jobs where id = $1`，仅当 `err == nil` 才调用 `w.done.add(w.now().Sub(j.queued))`。这里源码没有核实实际删除行数。若超时重领与旧执行者重叠，一条已被删掉的记录还可能收到无错误的零行删除。统计值并不自动保证业务只执行一次。

### 多个循环如何共用一页记录

![交换样本与排序的临界区](figures-murmur-08/m08-19486-tally.png)
[05:22:06–05:24:50](https://www.youtube.com/watch?v=FxtqnipBDFo&t=19326s) 读第 23 至 28 行，先交出旧切片，再解锁，最后排序。慢步骤不占着写入锁。

`internal/jobs/tally.go` 把互斥锁和 `[]time.Duration` 放在一起。零值锁可用，向 nil 切片追加也合法。每个完成者用指针接收者的 `add`，锁住读改写这一整个 `append`，用 `defer` 释放。报告者的 `take` 需要考虑两个问题。

- 只取一个切片变量副本就解锁，仍会共享底层数组。若用 `t.waits = t.waits[:0]`，下一条写入可能覆盖刚拿走的第一条，和排序发生竞争。
- 持锁排序虽然可以隔开读写，但会堵住所有完成者。这里在锁内执行 `waits := t.waits` 和 `t.waits = nil`，下一次追加另取空间。旧页归报告者，排序完成直接返回。代价是每一轮重新分配样本空间。

[05:25:42–05:28:10](https://www.youtube.com/watch?v=FxtqnipBDFo&t=19542s) `report(over)` 每次取完一页，空页不打印。令 n 为本页条数，t 为实际经过秒数。吞吐量用 `int(float64(n)/over.Seconds())` 截去小数，日志中 `over` 另行舍入到 0.1 秒。排序后按从零开始的下标取 `waits[n/2]`、`waits[n-1]`，都显示到毫秒。前者在偶数样本里取靠大的中间值，后者让极慢的少数任务不至于藏在均值里。初稿等一轮结束再打印，持续积压时会很久看不到新行，后面改成定时报告。

**本机实测**　补测依次加入 9、1、3、2 毫秒，取页得 1、2、3、9。下一页新加 1 秒，旧页未变，再取一次为空。把四条交给 1.5 秒的报告窗，日志正好是 `per_second=2, median_wait=3ms, longest_wait=9ms`。报告时间非常短时，`over` 甚至会显示 0s，不能拿显示值反推除数。

### 自测

一个 2.4 秒的窗口结束时，表内还有三条等重试、一条正在跑、一条 dead。本窗成功的四条从创建到删除分别用了 700、100、200、400 毫秒。深度、吞吐、中位、最长各是多少？若正在跑的那条已经 30 秒，这份日志能发现吗？

### 参考解答

深度只数 waiting，等于 3。完成速率 4 ÷ 2.4 约为 1.67，输出整数 1。升序 100、200、400、700，下标 2 得 400，末项 700 毫秒。30 秒那条尚无完成样本。用 `make watch` 的 `oldest` 交叉看，它取所有非 dead 行中最大的 `now() - created_at`，包括正在跑的这条，再用 `make jobs` 看状态。

### 本章小结

从事务边界找起点，从删除路径找终点，用快照看存量，用一个时间窗的完成样本看流量。两种观测一起读才能分辨“队列很短”和“队列已经不动”。


## 二、用同一场发帖压力检验并发收益

### 先固定流量，再谈提速

[05:28:10–05:29:12](https://www.youtube.com/watch?v=FxtqnipBDFo&t=19690s) `load/posts.js` 有固定数量的虚拟用户，每人等响应再发下一次。服务越慢，送入的压力也会自然变小。要问“每秒来 400 条，队列能否跟上”，就需要 `load/storm.js`。它用 `constant-arrival-rate` 每秒安排 RATE 次迭代，持续 20 秒，预分配 100 个虚拟用户，最多 400。每次从十万名作者中随机选一人，带生成的 Bearer 令牌发一次 `POST /posts`。若人手耗尽还得查丢弃的迭代和真实完成数，目标速率不能当实收量。

**跟练准备**　以下从独立练习目录执行。快照 `go.mod` 声明 Go 1.26.5，Compose 用 PostgreSQL 17、Redis 8、k6 2.4.0。确认本机 5432、6379、8081 空闲，在各终端都使用同一份练习项目和专用配置。`make seed` 会清空并重建 users、posts、follows，原有 jobs 和 Redis 缓存不会一起清空，测试也会清空专用测试表和 Redis 1 号库，只在独立环境执行。独立测试代码使用固定的本机端口，避免在另一目录同时测试同一套数据库。已有同一份十万用户种子库就跳过播种。

```bash
cd "~/Developer/courses/Murmur-Original"
git worktree add --detach ../murmur-lab-08 origin/ep08
cd ../murmur-lab-08
git diff --stat origin/ep07..HEAD
make up
make seed
make run
```

[05:29:12–05:30:00](https://www.youtube.com/watch?v=FxtqnipBDFo&t=19752s) 保持 API 运行。老师在镜头外预热了 5,000 名读者，下面用随机访问近似，未必恰好覆盖所有人。第一轮在空队列开始。若做了上一章的单条请求，先让它完成。每轮让上一轮清空再停掉旧 Worker，仅改一个循环数。

| 在哪个终端 | 命令 | 要核对的信号 |
|---|---|---|
| 负载 | `make load S=feed READERS=5000` | 预热，HTTP 错误率为零，再开始记数 |
| 后台 | `make worker WORKERS=1` | 启动日志中的 workers、connections。最终版省略 WORKERS 会用 4 |
| 观察 | `make watch` | 用 psql 每两秒打印 waiting、running、oldest |
| 负载 | `make load S=storm RATE=400`，紧接着 `make jobs` | k6 的请求数与延迟，积压快照和两条任务样例 |
| 后台 | 先等清空再按 Ctrl-C，依次改为 2、4、8 重试 | 观察中间完整窗口与最后一批的区别 |

400 × 20 = 8,000 是名义量。若全天维持此速率，400 × 86,400 = 34,560,000 条。老师特别说明笔记本当日使用电池，比较只限于同次录制、同一负载。

![单循环时 k6 的发帖统计](figures-murmur-08/m08-19801-storm.png)
[05:29:57–05:30:10](https://www.youtube.com/watch?v=FxtqnipBDFo&t=19797s) `load/summary.js` 给出的四项是每秒约 400 请求、p50 为 5.2 毫秒、p99 为 48.2 毫秒、错误率 0%。再看底部，实收是 8,001 次完整迭代。

![紧接请求停止时的数据库](figures-murmur-08/m08-19824-queue.png)
[05:30:10–05:30:38](https://www.youtube.com/watch?v=FxtqnipBDFo&t=19810s) 快照中 5,572 条等候，1 条正在做，0 条 dead，最老 15 秒。两条样例中可见任务号和帖子号不同。汇总和样例分两次查询，不能假定两条 SQL 之间 Worker 没动。

![整批完成后的日志](figures-murmur-08/m08-19864-wait.png)
[05:30:38–05:31:11](https://www.youtube.com/watch?v=FxtqnipBDFo&t=19838s) 单循环旧式整轮报告在 47.5 秒内完成 8,001 条，打印每秒 168，中位 19.027 秒，最长 27.804 秒。

把这三幅图联起来。先假定每个成功请求恰好带来一条任务，没有重试、死任务、其他生产者。压测刚结束时已完成约 8,001 − 5,572 − 1 = 2,428 条，除以 20 秒得 **121.4 条/秒**。若改算从开始处理到最终排空，8,001 ÷ 47.5 约为 **168.4 条/秒**。发帖停止后资源竞争减轻，两种窗口自然会有差距。查询本身也有延迟，所以 121 是近似值。最终版每五秒记一批，想复原总量要加各批的 count，不能平均各批中位数。

### 为什么开八个循环不用另造一个分发器

![行锁跳过已占用的任务](figures-murmur-08/m08-19900-claim.png)
[05:31:11–05:31:53](https://www.youtube.com/watch?v=FxtqnipBDFo&t=19871s) 图中四个到期任务从左到右排列。A 先锁 1，B 跳过它拿 2，C 跳过前两条拿 3。4 留给下一次领活。

每个循环都在 `claim` 的同一条 UPDATE 内完成选择和标记。内层只选 `status='waiting' and run_at <= $1`，按 `run_at,id` 排序，`limit 1 for update skip locked`。事务还未提交时别的领取者跳过锁，提交后别人又会因状态已改而跳过它。锁只保护选择与更新，处理 Redis 时并不一直占着该行锁。这也意味着慢任务可以比后来者更晚完成，不能承诺完成顺序。

[05:31:53–05:34:00](https://www.youtube.com/watch?v=FxtqnipBDFo&t=19913s) 老师删掉旧 `Run` 中嵌套的两层循环，把“有活连续做、无活睡到下一次轮询”提取为 `loop`。一次 `make worker` 启动一个进程，一个 goroutine 是由 Go 调度的并发执行单元。多个 goroutine 共用一个连接池、启动前已登记完的处理器 map 和上章的 tally。不要边处理边写这张 map。每个循环已能独立领活。若再让八个循环各自扫表、输出一份报告，既会多做扫描，又会抢同一页统计。

[05:34:00–05:36:07](https://www.youtube.com/watch?v=FxtqnipBDFo&t=20040s) 所以每个 Worker 进程只留一个 `tend`。启动即扫一次，此后每 `timeout/2` 扫描，每 5 秒调用 `report(time.Since(last))` 后重置 last。两只 ticker 退出时都 Stop。迟来的 tick 用真实时长作分母。退出前再报一次不足五秒的尾窗。初版的退出条件是 `ctx.Done()`，下一章会看到它过早。

[05:36:07–05:37:10](https://www.youtube.com/watch?v=FxtqnipBDFo&t=20167s) `cmd/worker/main.go` 以 `strconv.Atoi(cmp.Or(os.Getenv("WORKERS"), "4"))` 解析，空值用 4，错字和小于 1 的数使启动失败。打印两个数是为了稍后检查“开的循环有没有足够的数据库连接”。

### 看看第几次翻倍才够用

![四次相同流量实验](figures-murmur-08/m08-20398-capacity.png)
[05:37:10–05:40:06](https://www.youtube.com/watch?v=FxtqnipBDFo&t=20230s) 横向依次读循环数、发帖期间每秒处理量、结束瞬间的等待数、整轮最慢任务。最后一行才同时实现积压清零和最长低于一秒。

| 循环数 | 处理量，条/秒 | 结束时 waiting | 最长等待 |
|---:|---:|---:|---:|
| 1 | 121 | 5,572 | 27.8 秒 |
| 2 | 218 | 3,635 | 12.6 秒 |
| 4 | 336 | 1,276 | 5.0 秒 |
| 8 | 400 | 0 | 0.77 秒 |

四循环原声说约 1,300，按终端 1,276 记。粗算每秒欠 64，20 秒约欠 1,280，和观察一致。八循环的 `watch` 仍会有数百条短暂起伏，最老约一秒。判断能跟上要看它会不会反复回落。

![八循环五份报告](figures-murmur-08/m08-20355-intervals.png)
[05:39:05–05:39:27](https://www.youtube.com/watch?v=FxtqnipBDFo&t=20345s) 中间三窗每秒约 407、417、398，首尾各只覆盖部分发帖时间。五个 count 相加 1,284 + 2,040 + 2,084 + 1,990 + 603 = 8,001，最大一项为 768 毫秒。

### 自测

同样从空队列开始，压测 30 秒，确认成功产生 15,000 条任务，结束瞬间 waiting 为 2,970、running 为 6、dead 为 0。没有额外任务或丢失。处理速率是多少？若停止写入后处理速率恒为 600 条/秒，还需多久？能据此知道最慢一条的等待吗？

### 参考解答

完成 15,000 − 2,970 − 6 = 12,024 条，速率 400.8 条/秒，低于输入 500。剩余 2,976 条，按给定速率再用 4.96 秒。这个值从停写开始计算，最慢任务可能早已在排队。应查各报告窗的 longest_wait 并取最大值，同时检查有无尚未完成的任务。

### 本章小结

同一个 SQL 可以供多个循环竞争，用固定输入才能比较积压。八循环能接住这场 400 条/秒的压力，尚未证明它的最大能力。眼下还有一个更直接的风险，老师每次都是等队列空了才停进程。


## 三、让 Ctrl-C 停在两条任务之间

### 一次正常信号为什么留下七条失主任务

[05:40:06–05:41:12](https://www.youtube.com/watch?v=FxtqnipBDFo&t=20406s) 老师不用 API，直接 `make backlog N=20000`。Makefile 从小号最近的帖子构造扇出任务，默认 N 只有 10,000，这里显式覆盖。八循环忙起来后按 Ctrl-C。初版用 `go w.loop(...)` 启动就返回到管理逻辑。信号使 `tend` 先退出，接着 `Run` 返回，主函数开始关闭资源。还在执行处理器的 goroutine 并不会因为被启动过就有人等它。

![同一次任务的两重关闭错误](figures-murmur-08/m08-20437-closed.png)
[05:40:23–05:40:39](https://www.youtube.com/watch?v=FxtqnipBDFo&t=20423s) 32981 号任务先遇到 Redis 客户端已关闭，试图持久化失败时又撞上连接池关闭。一声 Ctrl-C 把处理和补救两条路都切断了。

![没有 Worker 时仍有七行 running](figures-murmur-08/m08-20446-stranded.png)
[05:40:39–05:40:56](https://www.youtube.com/watch?v=FxtqnipBDFo&t=20439s) 进程已经离开，表内为 19,017 条等待、7 条运行、0 条死亡。running 表示最后一次持久化的状态，不能据此确认执行者还活着。

### 先有人等，再决定等多久

[05:41:12–05:42:44](https://www.youtube.com/watch?v=FxtqnipBDFo&t=20472s) 第一层修复是用 `sync.WaitGroup` 记住启动的循环。`loops.Go` 启动函数并跟踪它的返回。`Wait` 会阻塞，无法直接写进 `select`。让一个小 goroutine 等完再关闭 `idle`，就能把“全部循环都已返回”变成可接收的信号。`tend` 只接收 `<-chan struct{}`，末次报告从监听 `ctx.Done()` 改成监听 `idle`。这样尾窗包含最后完成的任务。

[05:42:44–05:43:46](https://www.youtube.com/watch?v=FxtqnipBDFo&t=20564s) 第二层修复是分清三只时钟。轮询等待 poll 决定闲时多久再找活，默认 1 秒。`JOB_TIMEOUT` 默认 1 分钟，从 claim 时刻算，供扫描判断是否失主。`JOB_GRACE` 默认 20 秒，从收到停机信号算，给在手工作留时间。老师以外部容器有 30 秒退出预算为例，留约 10 秒给其他收尾动作。实际要核对部署配置。timeout 太短会误收慢任务，grace 太长则可能等不到应用自行收尾。

[05:43:46–05:46:56](https://www.youtube.com/watch?v=FxtqnipBDFo&t=20626s) 读 `internal/jobs/jobs.go` 的核心控制流。以下保留实际调用关系，省略日志。

```go
work, cut := context.WithCancel(context.WithoutCancel(ctx))
defer cut()
go func() {
    <-ctx.Done()
    select {
    case <-time.After(grace):
        cut()
    case <-work.Done():
    }
}()

var loops sync.WaitGroup
for range n {
    loops.Go(func() { w.loop(ctx, work, poll) })
}
idle := make(chan struct{})
go func() {
    loops.Wait()
    close(idle)
}()
w.tend(work, idle, timeout)
```

[回看宽限预算](https://www.youtube.com/watch?v=FxtqnipBDFo&t=20597s) · [核对第 152 至 174 行](https://github.com/xiaoxiaoniu1/Murmur-Original/blob/b5abe9d6df575efc7254a2a7691ece8df697220a/internal/jobs/jobs.go#L152-L174)

从里往外读第一行。`WithoutCancel(ctx)` 保留上下文值，隔开外层取消和截止时间。`WithCancel` 再给在手工作一个独立的取消函数 cut。若把 work 直接从外层派生，信号会立刻令处理器中断。若只做隔离，又没有人能在宽限期末打断阻塞操作。

1. `cmd/worker/main.go` 用 `signal.NotifyContext` 接收 SIGINT、SIGTERM。每个 `loop` 在 `for ctx.Err() == nil` 处判断能否再领，空闲时也能被外层取消叫醒。已经进入 `RunOne(work)` 的一轮使用 work。检查与数据库 claim 之间仍有很窄的竞争窗口，不能把信号时刻理解成数据库全局栅栏。
2. 正常完成时，处理器和 DELETE 都能用 work。所有循环退完，idle 关闭，tend 末报并返回，`defer cut()` 唤醒仍在等宽限的 goroutine。随后才会关闭 Redis 和 PostgreSQL。收尾期间清扫也用 work。
3. 超时则打印警告、调用 cut。能响应上下文的处理器和数据库调用才会退出。若连记录失败的 SQL 也因取消而失败，行会留在 running，等下一次 Sweep。无视上下文的死循环不会被 Go 自动终止。即使宽限已过，这个 Run 仍在等 idle。

### 用原来的七条验证修复

![重启后扫回与尾窗日志](figures-murmur-08/m08-20854-drain.png)
[05:46:56–05:47:39](https://www.youtube.com/watch?v=FxtqnipBDFo&t=20816s) `make worker WORKERS=8 JOB_TIMEOUT=10s` 一启动就扫回 7 条。再次中途 Ctrl-C，先报 count 2,143、over 2.9s、每秒 743，随后才有 shutting down。

![退出后的状态计数](figures-murmur-08/m08-20870-waiting.png)
[05:47:39–05:47:57](https://www.youtube.com/watch?v=FxtqnipBDFo&t=20859s) 还剩 16,881 条 waiting，running 已经归零。对照前一张事故现场，19,017 + 7 − 2,143 = 16,881，旧任务没有凭空消失。启动下个 Worker 即可接手。

快照的默认 timeout 是 1 分钟。这里把 JOB_TIMEOUT 设成 10s 后重启，前面七条在启动扫描时已经比 10 秒更老。

为什么 2,143 ÷ 2.9 与 743 不完全一致？`over` 已舍入。为什么新进程只活了几秒，中位等待会有 36.466 秒？因为任务在它启动之前就已创建。这里缩短的是失主判定时间，和控制 Ctrl-C 的宽限期互相独立。

### 把手动操作变成不靠睡眠猜时序的回归

![四个测试实际通过](figures-murmur-08/m08-21128-regress.png)
[05:51:41–05:52:18](https://www.youtube.com/watch?v=FxtqnipBDFo&t=21101s) 课堂按名称筛选四项，覆盖计时、在手任务、宽限到期和八循环分工。可在独立测试库就绪后执行 `go test -count=1 -run 'Run|Counted' -v ./internal/jobs`。

| 位置和时间 | 怎样把事件排好 | 验证与局限 |
|---|---|---|
| `internal/jobs/jobs_test.go` [05:47:58–05:49:38](https://www.youtube.com/watch?v=FxtqnipBDFo&t=20878s) | 外部包的 `TestEveryJobRunsOnce` 让真实 Run 用 8 个循环处理 200 个编号。锁内给 ran[i] 加一，left 减一，最后一个处理器内部 cancel。poll 1ms，另两项各 1 分钟 | 检查每个编号恰为 1。只统计总数会漏掉“重复一条同时漏一条”。这项只验证正常并发 |
| `internal/jobs/run_test.go` [05:49:38–05:50:04](https://www.youtube.com/watch?v=FxtqnipBDFo&t=20978s) | 包内 `TestWaitIsCounted` 推进假时钟 90 秒 | 取到一条四舍五入到秒为 90 秒的记录，再取为空 |
| 同文件 [05:50:04–05:51:24](https://www.youtube.com/watch?v=FxtqnipBDFo&t=21004s) | `TestRunFinishesTheJobInHand` 让处理器关闭 started，等 finish。另一个 goroutine 在 Run 返回后关闭 stopped。等 started 再 cancel，先用带 default 的 select 探测，然后关 finish，等 stopped | 一次非阻塞检查可能恰好没等到错误返回。还要用全新的上下文查表，最终必须 0 行 |
| 同文件 [05:51:24–05:51:53](https://www.youtube.com/watch?v=FxtqnipBDFo&t=21084s) | `TestRunCutsOffAfterGrace` 在处理器中等 work.Done，外部给 1ms 宽限 | Run 退出，行仍是 running，能够交回上一集的失主回收路径 |

**本机补测**　给三个任务、两个循环加闸门。等两个处理器都已进入时查到 waiting 1、running 2。取消外层并放行，等 Run 退出后是 1、0。另一次让处理器等到 5 毫秒宽限用尽，得到上下文取消错误。把 Worker 时钟设在 claimed_at 加 60 秒整，扫回 0 条，再推 1 微秒扫回 1 条，换成成功处理器后重做并记到等待约 60 秒。这里的 60 秒用假时钟推进。SQL 用严格小于，阈值刚好相等时不会抢回。

### 自测

任务在第 0 秒被认领，第 50 秒收到停机信号，宽限为 20 秒，失主阈值为 60 秒。另一进程恰好在第 61 秒扫描，原处理器预计第 65 秒完成。它还在宽限内，是否安全？如何验证？

### 参考解答

宽限到第 70 秒才结束，但第 61 秒 claim 年龄已大于 60 秒。若还有重试额度，另一个进程就能把它改回 waiting 并重新领取。老处理器仍能执行按 id 删除，甚至删到新领取者的行。用两个 Worker、假时钟和阻塞通道排出这个交错，检查 attempts、claimed_at 和最后实际受影响行数。限制重复副作用可用幂等写，防迟到者改行还需要带领取版本的条件更新或续租机制。后两项是补充设计，本集尚未实现。

### 本章小结

正常停机的目标是停止接新活并结清在手任务。剩余 waiting 可以很大。真正要警惕的是循环没退出资源就关闭，以及旧执行者和新执行者同时认为自己拥有一条任务。


## 四、增加循环以后谁在等谁

### 把生产者撤掉，单看后台能跑多快

[05:52:18–05:53:45](https://www.youtube.com/watch?v=FxtqnipBDFo&t=21138s) 上一场每秒只有 400 条可领，跑到 400 就无法继续估上限。老师改成预装 20,000 条，不让 k6 和发帖 API 抢机器。`make backlog N=20000` 从最新的小号帖子按编号倒序取，直接将 author、post 写成新的 fanout 行。每一轮先确认旧积压已清空，再装等量任务并重启相应 Worker。检查 INSERT 实际行数，素材不足时 LIMIT 不会凑足 N。该命令会重复推送旧帖，只在隔离库做。相同帖子编号作为有序集合成员，重推不会让同一成员出现两次。

![只排空任务的五组比较](figures-murmur-08/m08-21513-plateau.png)
[05:58:12–05:58:48](https://www.youtube.com/watch?v=FxtqnipBDFo&t=21492s) 前四行是普通扇出，第五行换成没有 Redis 推送的任务。横向比较前要读清左侧的连接数和任务类型。这里采用课件的代表速率，尾窗不足一整批时不拿它估饱和速度。

| 循环和条件 | 条/秒 | 可以独立检验的推论 |
|---|---:|---|
| 8 | 750 | 已高于发帖同时进行时的 400，负载不同 |
| 16 | 900 | 翻倍后多 150，即 20% |
| 32，原池上限 12 | 990 | 再翻倍仅多 10%，先查资源配额 |
| 32，池上限 34 | 1,130 | 只改池上限增加约 14.1%，原池确实有影响 |
| 16，无需推送 | 1,500 | 比普通 16 循环快约三分之二，需继续区分剩下的成本 |

[05:53:45–05:55:57](https://www.youtube.com/watch?v=FxtqnipBDFo&t=21225s) 启动日志显示 `workers=32, connections=12`。这里 12 是这台六核、十二逻辑 CPU 机器上原配置的上限。32 个循环都想访问数据库时，一部分可能在池外等待。`internal/platform/postgres/postgres.go` 把 `Connect(ctx,url)` 改为 `Connect(ctx,url,conns)`，先让驱动解析配置，再只提高上限。关键三行之间仍要处理 err，建好后保留 Ping。

```go
cfg, err := pgxpool.ParseConfig(url)
// 先判断 err
cfg.MaxConns = max(cfg.MaxConns, int32(conns))
pool, err := pgxpool.NewWithConfig(ctx, cfg)
```

`cmd/api/main.go` 和 `internal/platform/testdb/testdb.go` 传 0 保持原值。`cmd/worker/main.go` 传 `workers+2`，为清扫等额外工作留余地。这里改变的是池允许打开的最大连接数，不会预先建好 34 条。两核机器若默认上限为 4，八循环请求 10 就变成 10。若原值是 12，八循环照用 12。

跟练时最终快照已经有这行 max。要复原旧池对照，可在一次性练习副本里仅把 Worker 调用最后一个参数暂改为 0，重建并测 32，再恢复 `workers+2` 复测。两次保持装入行数、作者类型、机器和其他进程一致。课堂扩大后前三个窗口约为每秒 1,177、1,082、1,128，末窗只有 3,223 条，显示 644。别把收尾阶段看成“增大连接池又变慢”。

### 用忙碌度找线索，用去掉一段工作作对照

![容器 CPU 与二十次活跃会话抽样](figures-murmur-08/m08-21418-wal.png)
[05:55:57–05:57:29](https://www.youtube.com/watch?v=FxtqnipBDFo&t=21357s) 终端实际执行 `make backlog N=30000`，接着 `make cpu`、`make waits`。100% 相当于占用一个核。四个计数是被采到的活跃后端条目，同一时刻可有多个。

1. 仍用 16 循环。Redis 为 102.74%，Postgres 为 257.70%。按本例脚本执行路径，Redis 的命令执行线程接近用满一个核。Postgres 用约 2.58 个核，不能仅凭这个数认定它没有等待。
2. `make waits` 对 `pg_stat_activity` 看 20 次，限 active 的 client backend，排除观察者自己。59 次 WALWrite、14 次 WalSync、18 次未报告等待事件而显示 working、5 次 ClientRead。写前日志相关的样本为 (59 + 14) ÷ (59 + 14 + 18 + 5) = 73/96，约 76%。这是抽样占比，不能直接当成每项任务花在物理磁盘上的时间占比。等待还可能涉及别的后端正在写日志。
3. 每条正常任务要提交一次认领和一次删除。同步持久化意味着提交确认可能要等日志。多次提交可能合并刷盘，不能推出每项任务恰有两次独立物理写入。入队事务也有自己的成本。
4. [05:57:29–05:58:13](https://www.youtube.com/watch?v=FxtqnipBDFo&t=21449s) `make backlog N=20000 BIG=1` 取粉丝数至少 1,000 的作者。保持 `BIG_ACCOUNT` 默认 1,000，`Push` 查不到需要推送的关注者，仍有 claim、查询和删除。两个饱和窗显示约 1,545、1,506 条/秒。比普通任务少走 Redis，也少了构造大批关注者结果的工作，所以差额不能逐毫秒归给 Redis。

老师把普通工作负载的首要限制归于 Redis，去掉推送后还会遇到提交等待。他还提到录课前在原型上试过不等落盘，速度提高，但崩溃会有丢掉已确认工作的风险。课堂没有给这项对照的完整数值，本次保留正常的持久化设置。

[05:58:48–05:59:51](https://www.youtube.com/watch?v=FxtqnipBDFo&t=21528s) 同机的一块盘和六个核由多个进程共享，换环境可能连限制的先后都变。老师另开两个进程，各 `make worker WORKERS=4`，让它们连接同一数据库和 Redis。两边各有完成报告，`SKIP LOCKED` 仍由数据库协调。每个进程有自己的 tally、连接池和清扫器，总量要对齐时间相加，连接预算也要合计。

### 读者会付出什么代价

[05:59:51–06:01:04](https://www.youtube.com/watch?v=FxtqnipBDFo&t=21591s) 先积压 50,000 条。让 API 提供读取，每次跑 `make load S=feed VUS=20`，脚本中每名读者等这次 `GET /feed` 回来再读下一次，持续 20 秒。按停 Worker、一个循环、八个循环比较。跟练时在每轮首尾看 `make jobs`，确保工作组确实一直有活可做。

![读者端的每秒信息流请求数](figures-murmur-08/m08-21681-readers.png)
[06:01:04–06:01:51](https://www.youtube.com/watch?v=FxtqnipBDFo&t=21664s) 读基线是 1,283 次/秒，开一循环变为 1,218，八循环只有 977。这里的单位是 feed 请求，不是后台任务。

| 后台状态 | 完整请求数 | p50 | p99 | 失败率 |
|---|---:|---:|---:|---:|
| 停止 | 25,681 | 14.4 ms | 33.7 ms | 0% |
| 一循环 | 24,372 | 15.0 ms | 34.7 ms | 0% |
| 八循环 | 19,547 | 18.8 ms | 45.6 ms | 0% |

按课件速率，损失分别为 65/1,283 ≈ 5.1% 和 306/1,283 ≈ 23.9%。读和推共享 Redis、数据库和主机。老师愿意用能跟上繁忙时段且有一点余量的最小并发，让短突发先进队。这里选 8 只对这场比较有效。若对读延迟另有要求，需要把发帖和读放在一起重新验收。

### 自测

两个进程各开 8 个循环，每进程原始池上限 12。API 上限也为 12，数据库总共允许此应用使用 32 条连接。能否因为 8 + 8 + 12 小于 32 就判定安全？若读 p99 上限 40 ms，哪一档已证明同时满足它和每秒 400 次发帖不积压？

### 参考解答

每个后台池取 max(12, 8 + 2) = 12，潜在总数为 36，超出 4。实际用量未必到顶，容量承诺仍不能成立。读测试中八循环已到 45.6 ms，一循环发帖会积压。四循环的读 p99 未测，且发帖也积压。现有实验没有证明任何档位同时满足两项。应先分配好连接上限，再联合加压，同时测队龄与读 p99。

### 本章小结

改变并发数看收益，固定并发数只改连接池，再用去掉推送的实验拆成本。最后回到读接口，确认新增吞吐是否值得。这几步回答的是不同问题。


## 五、只领一条任务为什么也会慢五十倍

### 同一条索引扫描，前面多了什么

[06:01:51–06:02:48](https://www.youtube.com/watch?v=FxtqnipBDFo&t=21711s) 任务插入时有一版 waiting，认领时 UPDATE 会生成新版本，成功 DELETE 让正在执行的版本也失效。旧快照还可能看到旧行，PostgreSQL 不能立即抹去相关版本。在 `jobs_run_at_id_idx` 这个只包含 waiting 行的索引上，最早到期的那批恰好集中在后来每次查询要经过的前端。失效条目一多，返回一条有效行之前就得跳过更多候选。这里的旧版本和业务状态 `dead` 是两回事，后者仍是可查询、可重送的有效记录。

跟练时先停止 Worker，确认没有其他压测。按以下先后次序切换终端。

1. `make backlog N=60000` 之后 `make head`。后者真正运行 `EXPLAIN (ANALYZE, BUFFERS, COSTS OFF, TIMING OFF)`，只测选择到期任务并加锁的那一段。脚本筛出 Scan 附近的缓冲区计数和总执行时间。它没有执行整条认领 UPDATE，更没有运行 Redis。
2. 另一个终端 `make hold FOR=35`。先 `begin isolation level repeatable read`，再 `select count(*) from users` 建立快照，保持事务打开 35 秒，最后回滚。它没有更新任务，读的甚至是另一张表。
3. 马上 `make worker WORKERS=8`。保持后台仍有活，约 30 秒时再 `make head`。等 hold 退出，稍后再测。机器太快导致先排空时，增大独立练习库中可选的任务数或提前采样，再核对每次确实返回一条。

![同一终端三次队首探测](figures-murmur-08/m08-21830-head.png)
[06:02:18–06:03:55](https://www.youtube.com/watch?v=FxtqnipBDFo&t=21738s) 按上、中、下顺序看，索引扫描 shared hit 为 3、438、122，执行时间为 0.114、6.202、0.647 毫秒。中间数按屏幕读 438。shared hit 记录共享缓冲区命中次数，不能解释成从磁盘读了 438 个不同的页。

6.202 ÷ 0.114 ≈ 54.4。释放后 0.647 毫秒已经低于一毫秒，仍高于最初。快照结束只是允许回收，不能要求下一次查询立即回到初值。老师没有手动清理，画面跳过了几秒。

![释放快照前后的完成窗口](figures-murmur-08/m08-21841-rebound.png)
[06:03:21–06:04:10](https://www.youtube.com/watch?v=FxtqnipBDFo&t=21801s) 老师先从超过 700 指到 612。后续画面还能看到 559，释放后第一个完整五秒窗达到 826，再下一窗是 673。一次反弹不能当新的恒定速率。

**本机缩小复验**　使用独立 PostgreSQL 16.2，向原迁移建出的 jobs 表插入 12,000 条，分析统计后先测一次。连接 A 在可重复读事务中读到 12,000 条。连接 B 把前 8,000 条批量改为 running 并提交，再删除并提交。A 二次读取仍有 12,000 条，外部只能读到 4,000 条。保持 A 和结束 A 后分别显式执行一次 `VACUUM jobs`，每次都测下列 SQL。

```sql
explain (analyze, buffers, costs off, timing off)
select id from jobs
where status = 'waiting' and run_at <= now()
order by run_at, id limit 1 for update skip locked
```

三次均命中 `jobs_run_at_id_idx`，均返回一条。只比较 Index Scan 节点，shared hit 依次为 3、131、3，执行时间 0.038、0.288、0.037 ms。最上层 Limit 的计数为 4、132、5，不要与子节点相加。这一组用批量改行和显式清理来控制时机，只复验可见性和扫描开销，没有复刻课堂的八循环吞吐。

### 继续改队列表，还是引入另一套系统

![队列仍留在 PostgreSQL 与另选系统的判断条件](figures-murmur-08/m08-21961-options.png)
[06:04:27–06:06:12](https://www.youtube.com/watch?v=FxtqnipBDFo&t=21867s) 左栏是四个可试的改造，右栏是四种改变选型的需求。它们都属于讨论范围，ep08 尚未实现。

| 先确定问题 | 课堂建议 | 跟练时要追加的约束 |
|---|---|---|
| 认领提交频繁 | 一次取 10 条 | 10 次 claim 提交降到 1 次。若仍逐条删除，总提交从 20 变 11。先领后排在本地的任务也要防超时 |
| 空闲后首条任务常等轮询 | 用 LISTEN/NOTIFY 唤醒 | 醒来仍查持久表，断线重连也要补查 |
| 报表快照和业务写入互相干扰 | 给队列单独的数据库 | 要分析是否仍共享磁盘。跨库失去原来那笔共同事务，需要重新设计可靠交接 |
| 旧版本清理压力大 | 按时间分区，整批退役 | 先确认分区内没有未完成、待重试或仍须保留的记录，只有改变清理策略才有收益 |

改用专门的队列或日志，有四个判断条件。其一，输入长期超过已测上限，短暂突发和全天持续超载要区分。其二，信息流、通知、搜索等多个消费者各需要同一件事，竞争领取一行只会把活分给其中一个。其三，新消费者需要重放，像 Kafka 这样的日志在保留范围内可按各自位置重新读，本集成功就删行，已删事件无法从 jobs 重放。其四，别的团队和服务需要消费，老师举 RabbitMQ、SQS 作为让消费者不用直接进入业务库的选择。若这些需求尚不成立，帖子与任务一次提交、少维护一套服务仍很有价值。

### 自测

队列昨天能跑 1,100 条/秒。今天一份只查 users 的报表开始后，等待数不断上升，Redis CPU 明显低于满核。仅凭这些信息，能决定迁移到消息系统吗？如何设计一次能推翻“报表快照拖慢队首”的实验？

### 参考解答

先确认输入没有同步上升，工作类型和 pool 未改。固定积压量和循环数，在独立库交替运行无长快照、持有同类快照、释放并给清理时间三组，分别记录计划、Index Scan 的 hit、执行时间和后台每秒完成数。若同等负载下队首扫描没有恶化，或去掉快照后重复多轮仍无关联，就要查连接争用、日志等待和其他服务。只看报表运行时段不能断定因果。

### 本章小结

队列前端的历史版本即使全部在内存里也可能拖慢领取。先对照同一条查询的成本，再判断是否需要改变清理、事务和消息保留方式。

## 总结与延伸

### 复现后如何收工

[06:06:13–06:07:15](https://www.youtube.com/watch?v=FxtqnipBDFo&t=21973s) 课堂先停 Worker，跑 `make test`，feed、jobs、timeline 均通过。再停 API，运行 `go vet ./...`，最后 `make down`。在专用环境中可依次检查下列命令，分别在相应进程收尾之后执行。

```bash
go test -count=1 -run 'Run|Counted' -v ./internal/jobs
make test
# API 所在终端也按 Ctrl-C，等它退出
go vet ./...
make down
git diff --shortstat origin/ep07..origin/ep08
```

`make test` 实际执行 `go test -race -p 1 ./...`。竞态检测能发现本次运行触发的数据竞争，不能穷尽所有交错，包串行是因为测试共用且会清空同一套数据。课堂 Git 从 `4f5661a` 到 `f91bb89`，提交说明为 `feat: many workers, a clean shutdown, and numbers for the queue`。本机原版快照从 `6c48716` 到 `b5abe9d`，两边短统计同为改动 10 文件、新增 318 行、删除 57 行，提交哈希不同。跟练无需替老师提交。

**本机回归范围**　Go 1.27.4，原版归档先构建。测试副本仅把测试连接指向隔离的 PostgreSQL 16.2 和 Redis 8.12 Unix 套接字，另加上述边界用例。`go vet ./...`、带 `-count=1 -race -p 1` 的整套测试及四项原始 Worker 回归均通过，含重复扇出测试。原片的 k6 结果、双进程和按键停机用来读实验，额外实测用信号背后的上下文取消及数据库状态来验证。没有把本机速度当作课堂数字。

### 综合应用｜一份迟到的上线报告

假设原本没有积压。一次活动使输入在 45 秒内维持 600 条/秒，随后降到 250。混合负载下实测处理能力为 480 条/秒，暂忽略在手数量和重试。活动结束立即部署，停 10 秒无人处理，恢复后能力不变。需要多久清空？若刚好看到启动日志扫回 7 条、读端 p99 也超标，应该先做什么？

**推演**　活动中每秒净增 120，45 秒累积 5,400。停机再加 2,500，重启时有 7,900 条，恢复后每秒净消化 480 − 250 = 230，约 34.35 秒排空。从活动结束共约 44.35 秒。若要求从活动结束 30 秒内清空，扣除 10 秒停机后仅剩 20 秒，恢复能力至少为 250 + 7,900 ÷ 20 = 645 条/秒。不能拿无发帖时的 750 替代混合负载的 480。

先分开检查上次退出的末次报告、running、超时告警和原执行者是否还在。扫回是已有行改变状态，若统计已经包含这些行，不能再给总量加 7。再查池上限、队首扫描和日志等待，按实际读写组合逐档试，并用热读者核验帖子没有重复成员。盲目提高并发会进一步挤压读取。若读延迟是硬约束，可试削峰或减少无人服务的时间，再按新条件重算。

[06:07:15–06:09:21](https://www.youtube.com/watch?v=FxtqnipBDFo&t=22035s) 回望前三部分，先是读时一条 SQL 扛不住，再把时间线搬到 Redis，写入扇出又让大号发帖变慢。把扇出交给有重试、扫回和并发的后台以后，慢执行者与失联者仍难区分，迟到者可以改到别人的任务，死亡清单也没人自动看守。计数还在日志里，开头提到后续第 13 集才交给 Prometheus。下一集切到入口，按令牌和 IP 做令牌桶，返回 429 和重试时间，避免单个脚本耗尽共同的资源。

### 按疑问回读

- [[#一、给排队的帖子装两只表|201 已返回，谁还在等？]]
- [[#二、用同一场发帖压力检验并发收益|为什么一轮同时有 121 和 168 两个速率？]]
- [[#三、让 Ctrl-C 停在两条任务之间|怎样证明停机结清了手头工作？]]
- [[#四、增加循环以后谁在等谁|连接数变多，读者为什么更慢？]]
- [[#五、只领一条任务为什么也会慢五十倍|报表没有写入任务表，队列为什么也变慢？]]


---

[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/逐集精讲/ep07-重试、退避与任务回收|← ep07 重试、退避与任务回收]]　·　[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/00-原版学习地图与进度#逐集进度|回到进度]]　·　[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/逐集精讲/ep09-令牌桶与并发互斥|ep09 令牌桶与并发互斥 →]]
