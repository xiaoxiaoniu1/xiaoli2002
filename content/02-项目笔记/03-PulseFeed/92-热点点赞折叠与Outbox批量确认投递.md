---
tags:
  - 学习/项目路线
  - 项目/PulseFeed
  - Go后端
  - PostgreSQL
  - RabbitMQ
---

# 02-热点点赞无死锁折叠、PG 行锁队列与 Outbox 批量确认投递

[[02-项目实战笔记/PulseFeed/02-PulseFeed升级实战/00-升级版导读与实验记录|返回升级版导读]] · [[02-项目实战笔记/PulseFeed/02-PulseFeed升级实战/Part 5-推拉时间线-异步通知与只读Agent实现/01-推拉结合Timeline与二级水合缓存|上一篇：01-推拉结合Timeline与二级水合缓存]] · [[02-项目实战笔记/PulseFeed/02-PulseFeed升级实战/Part 5-推拉时间线-异步通知与只读Agent实现/03-16分片SSE实时流与Nginx长连接治理|下一篇：03-16分片SSE实时流与Nginx长连接治理]]

对应源码：`internal/likes/likes.go`、`internal/jobs/jobs.go`、`internal/outbox/outbox.go`、`internal/notify/notify.go`。

---

## 一、 热点动态点赞消峰与多 Worker 无死锁折叠（`internal/likes/likes.go`）

### 1. 为什么高并发点赞绝不能在请求事务里直接 `UPDATE posts SET likes_count = likes_count + 1`？
当顶流大 V 刚发一条动态，每秒数千名粉丝同时点击红心时：
- 如果每个 HTTP 请求都在自己的事务里直接 `UPDATE posts WHERE id = 2000001`，成百上千个数据库连接会排队争抢 `posts` 表 `id = 2000001` 这一行的排他行锁；一旦事务内还伴随写通知事件，行锁持有时间拉长，整个 API 连接池会在几秒内被全部挂起耗尽！
- **写缓冲转化（Write Buffering）**：`Like` 与 `Unlike` 事务完全不触碰 `posts` 表的行锁：
  1. 先对 `likes(post_id, user_id)` 执行 `INSERT ... ON CONFLICT DO NOTHING`（或 `DELETE`）：**若 `RowsAffected() == 0`（重复点赞或重复取消），事务直接结束返回 `204`**，零多余写入；
  2. 仅当关系真实发生变更时，向无外键轻量表 `like_deltas` 纯追加写入一行 `(post_id, +1)` 或 `(post_id, -1)`（PostgreSQL 堆表并发 `INSERT` 互不争抢行锁！），并在点赞他人帖子时同事务写入 `like_outbox`。

### 2. 多 Worker 横向扩容下的死锁陷阱与升序锁消除（`foldBatch`）
当执行 `make scale WORKER=3` 扩容出 3 个 Worker 进程时，3 个进程每秒都会并发执行 `likes.Fold`。如果直接写无序 `DELETE FROM like_deltas ... UPDATE posts`：
- Worker A 领到帖子 `{10, 20}` 的增量，先锁 `posts(10)` 再等 `posts(20)`；
- Worker B 领到另一批帖子 `{20, 10}` 的增量，先锁 `posts(20)` 再等 `posts(10)`——**立刻触发循环等待死锁（`40P01`），导致整批折叠回滚重试**！

`foldBatch`（每批 `limit = 2048`，由 `Fold` 循环调用直至 `claimed < 2048` 排空）通过**分区抢单 + 确定性主键升序加锁**彻底根治：
```go
// 1. SKIP LOCKED 无阻塞分区认领并删除最多 2048 条增量（多 Worker 绝不重叠）
delete from like_deltas
where id in (
    select id from like_deltas order by id limit $1 for update skip locked
)
returning post_id, delta

// 2. Go 内存中按 post_id 求和，剔除净变化 sum == 0 的相互抵消项，并对 postIDs 严格升序排序！
slices.Sort(postIDs)

// 3. 按 id ASC 显式加 FOR NO KEY UPDATE 行锁（不阻塞其他事务引用 posts 外键插入新点赞！）
select id from posts where id = any($1) order by id asc for no key update

// 4. unnest 双数组一次性批量回写计数
update posts p set likes_count = p.likes_count + u.n
from unnest($1::bigint[], $2::bigint[]) as u(id, n)
where p.id = u.id
```
- **为什么用 `FOR NO KEY UPDATE` 而不是 `FOR UPDATE`？** 因为 `likes`、`notifications`、`like_outbox` 表都有 `REFERENCES posts(id)` 外键！PostgreSQL 在子表插入新点赞时需要对父表 `posts` 行加 `FOR KEY SHARE` 共享键锁——若折叠加的是重型 `FOR UPDATE`，会阻塞在线用户点新赞；而由于折叠只改非主键列 `likes_count`，加 **`FOR NO KEY UPDATE` 与在线点赞的 `FOR KEY SHARE` 完全兼容、互不阻塞**，同时在多个折叠 Worker 之间严格按 `id ASC` 互斥防死锁！

---

## 二、 PostgreSQL 行锁队列：`currentClaim` 防幽灵覆盖与指数退避（`internal/jobs/jobs.go`）

`jobs.Worker` 默认开启 `WORKERS = 4` 个消费协程外加 1 个 `tend` 巡检协程：
1. **单语句无阻塞抢单（`claim`）**：命中部分索引 `jobs_run_at_id_idx`，通过 `FOR UPDATE SKIP LOCKED` 将最早到期的 1 条 `waiting` 任务原子改为 `running`、`attempts + 1` 并打上当前时间戳 `claimed_at`。
2. **三元组身份校验 `currentClaim`（防超时慢 Worker 篡改新状态）**：
   - 假设 Worker 1 领了任务 `#7`（`attempts=1, claimed_at=12:00:00`），因网络卡顿跑了 70 秒；
   - 第 60 秒时，巡检协程 `Sweep`（每 `timeout/2 = 30s` 跑一次）发现 `claimed_at < now() - 1m`，将 `#7` 回收重置为 `waiting`；Worker 2 随即重新领走 `#7`（`attempts=2, claimed_at=12:01:05`）；
   - 第 70 秒时 Worker 1 终于跑完去删任务——因为所有回写与删除都强制附带：
     ```sql
     WHERE id = $1 AND status = 'running' AND attempts = $2 AND claimed_at = $3
     ```
     Worker 1 的 `(1, 12:00:00)` 不匹配数据库当前的 `(2, 12:01:05)`，`RowsAffected() == 0` 报错 `claim expired`，**绝不会把 Worker 2 正在执行或人工刚重置（`attempts` 归零但 `claimed_at` 不同）的任务误删**！
3. **带半幅随机抖动的指数退避（Equal Jitter Backoff）**：
   - 失败未满 `MaxAttempts = 5` 次时，退避等待 `wait = min(1s * 2^(attempt-1), 1m)`，实际延迟取 `[0.5 * wait, 1.0 * wait)` 随机值，既保留指数退避保底，又打散下游恢复瞬间的重试洪峰；满 5 次转入 `status = 'dead'` 并保留 `last_error` 供 `make dead / make retry` 人工核查重放。

---

## 三、 Outbox 64 条批量管道确认与 RabbitMQ 幂等消费（`internal/outbox/` & `notify/`）

### 1. 为什么在 `amqp.DialConfig` 里专门包了一层 `boundedConn`？
在 `internal/outbox/outbox.go` 第 59–83 行有一个极见网络编程功底的细节：
- `amqp091-go` 的 `PublishWithContext` 虽然接收 `ctx`，但一旦底层已经进入阻塞的 `net.Conn.Write(p)` 系统调用（例如网线被拔掉或对端 TCP 接收窗口为 0 的半开连接），Go 的 `select` 无法打断正在进行的 Socket `Write`！
- `boundedConn` 重写了 `Write` 方法，每次写 Socket 前强制 `SetWriteDeadline(time.Now().Add(5 * time.Second))`，并在 `context.AfterFunc(ctx, func() { c.Close() })` 中绑定上下文关闭连接，确保任何网络黑洞最多 5 秒必定脱困触发 `reconnect`（1s $\rightarrow$ 30s 指数退避重连，稳定运行满 1 分钟自动重置退避为 1s）。

### 2. 64 条批量流水线 Confirm 状态机（`relay` & `publishBatch`）
- **满批零等待续领**：当 `relayBatch` 成功确认的条数 `n == batchSize (64)` 时，说明队列仍有积压，主循环 `continue` 立即领取下一批（不睡 `250ms`），高负载下跑满吞吐。
- **部分成功精确落账**：假设一批发出 64 条，第 40 条后连接断开或有 2 条队列名错误被 `basic.return` 退回：
  - `WaitContext` 超时时仍通过 `p.confirm.Acked()` 抢救在超时边缘已到达的确认；
  - 排空缓冲容量为 64 的 `returns` 通道，用 `slices.DeleteFunc` 剔除退回的 `MessageId`；
  - 先用独立 `context.WithoutCancel` 5s 窗口将已获确认的子集批量 `UPDATE like_outbox SET published_at = now() WHERE event_id = ANY($1::uuid[])`，减少后续无效重发，再返回错误触发重连！

### 3. 仲裁队列毒丸隔离与消费端“只信 ID 不信载荷”原则
- **队列声明**：`pulsefeed.likes.v1` 声明为 `x-queue-type: quorum`（Raft 持久化队列），配置 `x-delivery-limit: 20` 与默认交换机死信路由 `pulsefeed.likes.v1.dead`。
- **零信任消息体（`handle` & `RunOutboxLike`）**：
  - AMQP 消息体只传 36 字节 UUID（且严格校验 `len == 36`、`MessageId == string(Body)` 及标准 UUID 格式，损坏消息或数据库中查无此 UUID 的伪造消息直接 `d.Reject(false)` 送入 `.dead` 死信队列，绝不循环重试）；
  - 真正的点赞者 `actor_id` 与 `post_id` 由消费者在事务内 `SELECT ... FROM like_outbox WHERE event_id = $1 FOR UPDATE` 从 PostgreSQL 权威读取，同事务标记 `processed_at` 并通过 `notifications_once` 唯一约束幂等写入通知。

---

## 四、 读完自测

1. 为什么 `outbox.Run` 要开两条独立的 `amqp.Connection`（一条专门 `publisher`，一条专门 `consumer`），而不是在一条 TCP 连接上开两个 `amqp.Channel`？
2. 在 `publishBatch` 中，为什么必须在所有 `p.confirm.WaitContext` 结束**之后**再去排空 `returns` 通道，而不能发完消息立刻排空 `returns`？
3. 如果某用户对同一条帖子执行了“点赞（事件 E1） $\rightarrow$ 取消点赞 $\rightarrow$ 再次点赞（事件 E2）”，且因为网络重投 E2 比 E1 先到达消费者，最终作者会收到几条通知？数据库里哪两个机制分别起了什么作用？
