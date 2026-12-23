---
tags:
  - 学习/项目路线
  - 项目/PulseFeed
  - PostgreSQL
  - MySQL
---

# 02-数据库 Schema、游标分页与 PG/MySQL 双库索引对照

[[02-项目实战笔记/PulseFeed/02-PulseFeed升级实战/00-升级版导读与实验记录|返回升级版导读]] · [[02-项目实战笔记/PulseFeed/02-PulseFeed升级实战/Part 3-整体架构设计/01-整体架构与分层设计|上一篇：01-整体架构与分层设计]] · [[02-项目实战笔记/PulseFeed/02-PulseFeed升级实战/Part 3-整体架构设计/03-缓存与跨进程一致性设计|下一篇：03-缓存与跨进程一致性设计]]

---

## 一、 PostgreSQL 10 张核心表与 15 步版本化迁移全景

所有表结构、约束与索引均通过 `db/migrations/0001 ~ 0015` 版本化 SQL 管理（通过 `//go:embed migrations/*.sql` 编译进二进制）：

| 业务域 | 表名（对应迁移编号） | 主键与核心约束 | 专门定制的高性能索引 |
| :--- | :--- | :--- | :--- |
| **账号与会话** | `users` (`0001/03/08/10/12`)<br>`sessions` (`0010`) | `users.id` 自增标识；`users_one_credential` 互斥检查约束（旧 `token_hash` 与 48 字节 `password_hash` 二选一）；`sessions(token_hash)` 主键级联删除 | `users_followers_count_idx (followers_count DESC)`（推荐大 V Top-50）；`sessions_user_expiry_idx (user_id, expires_at)` |
| **社交图谱** | `follows` (`0002`) | 复合主键 `(follower_id, followee_id)`（查“我关注了谁”）；`no_self_follow` 检查约束防自关 | `follows_followee_id_follower_id_idx (followee_id, follower_id)`（反向覆盖查“谁关注了我”，支撑写扩散与粉丝列表） |
| **内容与草稿** | `posts` (`0001/06/15`)<br>`drafts` (`0011`) | `posts.body` 长度 1–280 检查约束；`drafts.source_ids bigint[]` 基数 `<= 3` 约束、`version > 0`、`published_post_id UNIQUE` 回执 | `posts_user_id_id_idx (user_id, id DESC)`（游标取帖核心索引）；**部分索引** `drafts_open_idx (user_id, updated_at DESC, id DESC) WHERE published_post_id IS NULL`；**GIN 索引** `posts_body_lower_trgm_idx` |
| **互动与通知** | `likes` (`0006`)<br>`like_deltas` (`0007`)<br>`notifications` (`0008`) | `likes` 复合主键 `(post_id, user_id)` 天然幂等；`like_deltas` 无外键纯追加极速表；`notifications_once UNIQUE (post_id, actor_id, kind)` 去重约束 | `notifications_user_id_id_idx (user_id, id DESC)`（支撑通知分页、未读数 `id > seen_notification` 截断计数与 SSE 断线补读） |
| **异步队列与事件箱** | `jobs` (`0004/05/14`)<br>`like_outbox` (`0013`) | `jobs.status IN ('waiting','running','dead')`；`like_outbox.event_id UUID` 主键（含 `traceparent`、`published_at`、`processed_at`） | **部分索引** `jobs_run_at_id_idx (run_at, id) WHERE status = 'waiting'`；**部分索引** `like_outbox_pending_idx (next_attempt_at, event_id) WHERE published_at IS NULL AND processed_at IS NULL` |

---

## 二、 三大高阶 SQL 与索引设计精髓

### 1. 为什么全站分页（Feed / 个人主页 / 通知列表）一律采用 `id < cursor` 游标分页？
- **拒绝 `OFFSET` 深分页退化**：`LIMIT 20 OFFSET 10000` 迫使数据库扫描并丢弃前 10,000 行，`O(offset)` 随页数线性恶化；而 `WHERE user_id = $1 AND id < $2 ORDER BY id DESC LIMIT $3` 直接在 `(user_id, id DESC)` B-Tree 上做局部范围定位，第 1 页与第 10,000 页耗时恒为 `O(log N + limit)`。
- **杜绝新帖插入引发的“翻页重复/漏数据”**：用户在阅读第 1 页期间若上方新发了 3 条动态，`OFFSET 20` 会把刚才第 1 页末尾的 3 条旧动态再次挤到第 2 页；而基于不可变自增 `id < next_cursor` 锚定位置，无论上方插入多少新帖，下一页永远精确衔接。
- **`limit + 1` 探路技巧**：请求 `limit = 20` 时 SQL 实际查 `limit + 1 = 21` 条——若返回 21 条则裁回前 20 条并将第 20 条的 `ID` 赋给 `next_cursor`；若 `<= 20` 条则说明已到最后一页（`next_cursor = null`），省去一次额外的 `COUNT(*)` 查询！

### 2. PostgreSQL 部分索引（Partial Index）与 HOT（Heap-Only Tuple）原地更新
- **部分索引让队列检索永远保持毫秒级轻盈**：`like_outbox` 表会保留最近 7 天数十万条已处理（`processed_at IS NOT NULL`）的历史回执。如果不加 `WHERE published_at IS NULL AND processed_at IS NULL` 过滤条件，常规索引会随历史记录无限膨胀；加上部分索引后，索引树里**永远只包含当前真正待投递的那几十条活跃记录**（可用 `make head` 观察 `Buffers` 仅触碰极少数据页）。
- **HOT 更新优化（`make hot` 实测验证）**：`users` 表的 `followers_count`、`seen_notification`、`feed_revision` 高频变更——注意 `seen_notification` 与 `feed_revision` **刻意没有建任何二级索引**！在 PostgreSQL MVCC 机制下，只要更新列不涉及索引列且同数据页有空闲空间，就会触发 **Heap-Only Tuple（HOT）页内原地链式更新**，无需修改该表上的 `handle`、`token_hash` 等任何 B-Tree 索引，大幅降低写放大与 Vacuum 压力。

### 3. `CROSS JOIN LATERAL` 解决多关注者 Top-N 归并
回源查询某用户关注的全部作者最新 `n` 条帖子（`internal/timeline/timeline.go` `fromFollows`）时：
- 如果直接写 `SELECT p.id FROM follows f JOIN posts p ON p.user_id = f.followee_id WHERE f.follower_id = $1 ORDER BY p.id DESC LIMIT 20`，当某位关注对象发过 5 万条旧帖时，优化器可能扫描海量无效历史行再排序。
- 改用 `CROSS JOIN LATERAL (SELECT id FROM posts WHERE user_id = f.followee_id AND id < $2 ORDER BY id DESC LIMIT $3) p` 后，PostgreSQL 对每个关注对象直接在 `posts_user_id_id_idx` 上取最多 `n` 个有序头部即刻停止，再对少量候选做顶层归并取前 `n` 条（可用 `make plan Q=pull U=42` 验证索引扫描计划）。

---

## 三、 PostgreSQL 17 vs MySQL 8.4 双库执行计划与行锁实测对照（`db/lab`）

为了深入对比两大主流关系型数据库在草稿场景下的优化器行为与行锁语义，`db/lab/main.go`（`make lab`）在 10,000 条合成草稿（100 个用户、含时间戳并列与 1/7 已发布记录）上自动运行对照基准：

| 对照维度 | PostgreSQL 17 实测行为 | MySQL 8.4 (InnoDB) 实测行为 | 核心数据库原理差异 |
| :--- | :--- | :--- | :--- |
| **未发布草稿列表索引设计** | 部分索引 `(user_id, updated_at DESC, id DESC) WHERE published_post_id IS NULL` | 联合索引 `(user_id, published_post_id, updated_at DESC, id DESC)` | MySQL InnoDB **不支持 `WHERE` 部分索引**，必须把等值过滤列 `published_post_id` 放进联合索引前缀才能消除额外 `filesort` |
| **建索引后扫描计划（用户 42 共 86 条未发布取前 50）** | `Bitmap Index Scan` 定位 86 行 $\rightarrow$ `Bitmap Heap Scan` 按物理页顺序取回后 `Sort` | `Index lookup` 沿二级索引有序读取 **50 行即刻停止**，无额外 `Sort` 节点 | PG 因堆表可见性图未全部标记（无 Index-Only Scan）选择位图按页顺序读减少随机 I/O 再内存快排 86 行；InnoDB 二级索引叶子自带主键，按序扫 50 行回表即停 |
| **并发 `SELECT ... FOR UPDATE NOWAIT` 锁争用** | 立即报错回滚，返回标准错误码 **`SQLSTATE 55P03`**（`lock_not_available`） | 立即报错，返回 **`Error 3572`**（`ER_LOCK_NOWAIT`） | 两库均支持确定性非阻塞行锁探测；随后事务 A 条件更新令 `version: 1 -> 2`，迟到的旧版本 `WHERE version = 1` 在两库均精确返回 `RowsAffected = 0` |

---

## 四、 全系统五类状态存储介质职责边界

| 存储介质 | 存放的核心数据 | 一致性定位与故障容忍度 |
| :--- | :--- | :--- |
| **PostgreSQL 17 主库** | 全部 10 张业务与队列表、`feed_revision_seq` 序列 | **唯一持久化事实源（Source of Truth）**，ACID 强一致，`pg_dump` 完整可恢复 |
| **PostgreSQL 17 流复制从库** | 主库物理 WAL 实时镜像 | 承载公开主页、个人帖子列表与关注推荐；延迟 `>= 3s` 或用户刚写 `10s` 内自动切回主库 |
| **Redis 8（无磁盘持久化）** | Timeline 同槽双键、密码会话缓存、Lua 令牌桶、10s 写后读标记、16 分片 Pub/Sub | **纯加速与协调层**（显式配置 `--save "" --appendonly no`）：清空或宕机后全部状态均可由 PG 主库重建或自动降级内存 |
| **RabbitMQ 4 仲裁队列** | 待消费点赞通知 `event_id` UUID 与死信 `.dead` | Raft 持久化刷盘 + 至少一次投递；Broker 离线期间事件安全驻留主库 `like_outbox`，恢复后无损补发 |
| **Go 进程内存** | `feed.postCache` 16 分片不可变帖子 LRU、`users` 8192 有界旧密钥缓存、`ratelimit` 备用内存桶、`metrics.Queue` 2s 快照 | 零网络开销极速缓存与 Redis 故障兜底，均严格限制容量防 OOM |
