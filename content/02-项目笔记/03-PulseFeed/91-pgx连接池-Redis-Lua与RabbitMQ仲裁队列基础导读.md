---
tags:
  - 学习/项目路线
  - 项目/PulseFeed
  - Go后端
  - PostgreSQL
  - Redis
  - RabbitMQ
---

# Part 0 前置导读：pgx 连接池、Redis Lua 同槽脚本与 RabbitMQ 仲裁队列基础导读

[[02-项目实战笔记/PulseFeed/02-PulseFeed升级实战/00-升级版导读与实验记录|返回升级版导读]] · [[02-项目实战笔记/PulseFeed/02-PulseFeed升级实战/Part 1-项目概览与运行环境/01-项目定位与业务流程|下一篇：项目定位与业务流程]]

在深入 `Part 4` 与 `Part 5` 的源码之前，先用 15 分钟建立整个 PulseFeed 最核心的三个底层技术直觉：**① 为什么主数据访问层选原生 `pgx/v5` 并开启 `force_generic_plan`，而草稿读路径能零开销复用同一个连接池给 GORM？② 为什么高并发缓存与限流必须用 Redis Lua 脚本，且双键要设计成 `{tag}:state`？③ 为什么系统同时保留了 PostgreSQL 行锁任务队列与 RabbitMQ 仲裁队列（Quorum Queue）？**

---

## 一、 PostgreSQL 访问层：原生 `pgx/v5` 连接池与 GORM 零拷贝共享

### 1. 为什么高并发读写主路径首选 `jackc/pgx/v5` 而非全量 GORM？
在社交信息流场景中，核心 SQL 大量使用了 PostgreSQL 原生高级特性：
- `CROSS JOIN LATERAL`（每位关注对象取最新 $N$ 条动态的高效索引跳跃扫描）；
- `FOR UPDATE SKIP LOCKED`（无阻塞任务与 Outbox 批量租约抢占）、`FOR NO KEY UPDATE`（不阻塞外键引用的升序行锁折叠）、`FOR SHARE`（会话并发回填与发布的共享锁保护）；
- `unnest($1::bigint[], $2::bigint[])`、`ANY($1::uuid[])` 批量数组参数绑定，以及 `pgx.CopyFrom`（`cmd/seed` 秒级灌入百万级社交图谱）。

使用 `pgxpool.Pool` 配合泛型 `pgx.CollectRows(rows, pgx.RowToStructByPos[T])`，既绕过了 `database/sql` 接口层的反射与类型转换损耗，又能直接使用 PostgreSQL 二进制扩展查询协议（Extended Query Protocol）。

### 2. `plan_cache_mode = force_generic_plan` 是干什么的？
在 `internal/platform/postgres/postgres.go` 连接池初始化时，显式设置了：
```go
cfg.ConnConfig.RuntimeParams["plan_cache_mode"] = "force_generic_plan"
```
- **原理**：PostgreSQL 对参数化预处理语句默认在前 5 次执行时根据具体参数值生成 **Custom Plan（定制计划）**，第 6 次起比较平均代价才决定是否切换为 **Generic Plan（通用缓存计划）**。
- **收益与边界**：PulseFeed 的绝大多数高频语句（按主键查版本、按 `(user_id, id desc)` 游标取帖、插入点赞增量）结构固定且走唯一/复合 B-Tree 索引，强制复用 Generic Plan 可彻底省去高并发连接上的重复语法规划（Planning Time）CPU 开销（可用 `make statements` 对比 `plan_ms` 验证）。但面试时需清醒指出其边界：**若某列数据极度倾斜且查询条件不带固定索引前缀，屏蔽参数值的 Generic Plan 可能不如 Custom Plan 精准**。

### 3. 草稿模块如何让 GORM 复用 `pgxpool` 而不建第二套连接池？
如果给 `pgx` 开一个池、再给 GORM 单独开一个池，多实例扩容时数据库连接数会直接翻倍。在 `internal/drafts/drafts.go` 中：
- 通过 `adapter := stdlib.OpenDBFromPool(db)` 将现有的 `*pgxpool.Pool` 包装为标准 `*sql.DB` 交给 GORM（`DisableAutomaticPing: true`）；
- GORM 执行完草稿列表或 `array_position` 引用保序联表查询后，底层连接立即归还给 `pgxpool` 供写事务复用，实现**“读路径结构化 ORM 投影 + 写路径 `pgx` 精确乐观锁/行锁控制”**的单池融合。

---

## 二、 Redis 并发原语：Lua 原子脚本与 Cluster 哈希槽对齐

### 1. 为什么“先 `GET` 判断、再 `ZADD / HSET` 修改”在高并发下一定会出 Bug？
无论是在分布式令牌桶扣减（`internal/ratelimit/shared.go`）还是 Timeline 版本校验写入（`internal/timeline/timeline.go` & `cache.go`）中，如果拆成两条网络命令：
1. Worker 读到读者缓存版本 `state == 5`；
2. 此时读者刚好取消关注了该作者，主库版本升为 `6` 并删掉了 Redis 键，另一台 API 重建好了版本 `6` 的干净时间线；
3. 慢 Worker 的 `ZADD` 迟到抵达，把已取关作者的脏帖子塞进了版本 `6` 的时间线（**旧数据回填污染**）！

**Redis 单线程执行 Lua 脚本具有天然的串行原子性**：把“读取并校验 `KEYS[2]` 版本号 $\rightarrow$ 校验 `KEYS[1]` 存在性 $\rightarrow$ 执行 `ZADD` 与 `ZREMRANGEBYRANK` 裁剪上限 800 条”打包进同一个 `redis.NewScript`（底层优先走 `EVALSHA` 传 40 字节 SHA1 摘要），中间绝不会插入任何其他客户端命令。

### 2. `{pulsefeed:timeline:<id>}:state` 哈希标签（Hash Tag）的巧思
Redis Cluster 将键空间划分为 `16384` 个槽位（`CRC16(key) % 16384`），**任何多键 Lua 脚本或批量 `DEL` 要求所有 `KEYS` 必须位于同一个哈希槽**，否则直接报错 `CROSSSLOT Keys in request don't hash to the same slot`。
- Redis Cluster 规范规定：若键名不含 `{...}`，对**整个键名**算 CRC16；若含 `{tag}`，仅对第一对 `{` 与 `}` **中间的子串**算 CRC16。
- 因此我们将主 ZSET 键定为 `pulsefeed:timeline:42`，状态键定为 `{pulsefeed:timeline:42}:state`——两者参与 CRC16 计算的字节串**完全都是 `pulsefeed:timeline:42`**，100% 同槽且无需改动既有主时间线键名（由 `TestClusterSlot` 纯单测严格校验）。

---

## 三、 异步任务双引擎：PostgreSQL `SKIP LOCKED` 队列 vs RabbitMQ 仲裁队列

面试官常问：**“为什么发帖扩散用 PostgreSQL `jobs` 表，而点赞通知用 `like_outbox` + RabbitMQ 仲裁队列？”**

| 对比维度 | PostgreSQL `jobs` 行锁队列（`internal/jobs`） | Transactional Outbox + RabbitMQ Quorum Queue（`internal/outbox`） |
| :--- | :--- | :--- |
| **承载业务** | 发帖异步写扩散（`fanout`）与无 MQ 降级模式下的点赞通知 | 生产默认模式下的点赞通知可靠投递（`pulsefeed.likes.v1`） |
| **核心原语** | 同事务 `INSERT jobs`；Worker `FOR UPDATE SKIP LOCKED` 抢单、指数退避抖动重试（最多 5 次入 `dead`）、`Sweep` 超时回收 | 同事务写 `like_outbox`；中继 `SKIP LOCKED LIMIT 64` 批量租约 + **AMQP Pipelined Publisher Confirm**；独立连接 `QoS(16)` 消费 + DLQ 死信队列 |
| **架构定位与优势** | **零额外组件依赖**：发帖频率远低于点赞，直接利用事务内写表即可实现 100% 原子提交，部署极简 | **高吞吐削峰与故障隔离**：高频互动流量经批量流水线刷入基于 Raft 共识持久化的仲裁队列，支持 Broker 独立扩缩容与跨服务解耦，且在 Broker 宕机时丝毫不阻塞前端点赞提交 |

> [!important] 两条铁律贯穿始终
> 1. **绝不在持有数据库事务锁期间发起远程网络 I/O**（无论是推 Redis Pipeline 还是发 RabbitMQ Confirm）：中继都是先在毫秒级短事务内写入 `claimed_at` 或 `next_attempt_at = now() + 15s` 租约并立刻提交释放行锁，再发起网络调用。
> 2. **至少一次投递（At-Least-Once）必须配对幂等消费端**：ZSET 天然按成员 ID 去重；通知消费端靠 `like_outbox.processed_at` 回执与 `notifications` 表 `(post_id, actor_id, kind)` 唯一约束兜底。

---

## 四、 读完自测（能顺畅答出即可进入 Part 1）

1. 为什么在 Redis Lua 脚本里把状态键写成 `pulsefeed:timeline:42:state` 会在 Redis Cluster 下报错，而改成 `{pulsefeed:timeline:42}:state` 就不会？
2. 如果 Outbox 中继在 `SELECT ... FOR UPDATE` 的事务里不提交就直接调 RabbitMQ `WaitContext` 等待确认，当 RabbitMQ 网络卡死时会对 PostgreSQL 主库造成什么灾难？
3. `jobs` 表在删除已完成任务时，为什么不能只写 `DELETE FROM jobs WHERE id = $1`，而必须附带 `AND status = 'running' AND attempts = $2 AND claimed_at = $3`？
