---
tags:
  - 学习/项目路线
  - 项目/PulseFeed
  - Go后端
  - Redis
  - 缓存一致性
---

# 01-推拉结合 Timeline、Cluster 同槽重建状态机与二级水合缓存

[[02-项目实战笔记/PulseFeed/02-PulseFeed升级实战/00-升级版导读与实验记录|返回升级版导读]] · [[02-项目实战笔记/PulseFeed/02-PulseFeed升级实战/Part 4-认证限流与内容发布实现/03-关注图谱与推拉阈值切换|上一篇：Part 4 关注图谱与推拉阈值切换]] · [[02-项目实战笔记/PulseFeed/02-PulseFeed升级实战/Part 5-推拉时间线-异步通知与只读Agent实现/02-热点点赞折叠与Outbox批量确认投递|下一篇：02-热点点赞折叠与Outbox批量确认投递]]

对应源码：`internal/timeline/timeline.go`、`internal/timeline/cache.go`、`internal/feed/feed.go`。

---

## 一、 为什么必须用“推拉结合（Hybrid Push/Pull）”架构？

社交信息流在业界只有三种架构选型，权衡极其鲜明：

| 方案 | 写成本（作者发 1 帖） | 读成本（粉丝刷 1 页 Feed） | 致命瓶颈 |
| :--- | :--- | :--- | :--- |
| **纯推模式（写扩散 Fan-out on Write）** | $O(F)$（给 $F$ 个粉丝各写一次收件箱） | $O(1)$（直接读自己的 Redis ZSET） | 100 万粉丝的大 V 发一帖需产生 100 万次 Redis 写入，瞬间堵死异步队列，且给大量僵尸粉写缓存纯属浪费 |
| **纯拉模式（读扩散 Fan-out on Read）** | $O(1)$（只写 `posts` 表一行） | $O(K \log N)$（实时联查关注的 $K$ 个作者最新帖归并） | 读多写少（`99:1`）的社交场景下，每次刷新首页都打穿数据库跑多路归并，主库 CPU 迅速见顶 |
| **PulseFeed 推拉结合（阈值 `BIG_ACCOUNT=1000`）** | 普通作者 $O(F)$（最多 `< 1000` 次）；**大 V 写 ZSET 为 $O(0)$** | 无大 V 关注时纯走 Redis ZSET；关注大 V 时仅拉取少量大 V 归并 | **兼得两者之长**：砍掉大 V 百万级写扩散，同时让 90%+ 普通关注关系享受 Redis ZSET 亚毫秒级读取 |

---

## 二、 写路径：500 人分批写扩散、大 V 实时提醒与僵尸粉惰性过滤（`Push`）

当后台 `worker` 消费 `fanout` 任务调用 `Store.Push(ctx, author, post)` 时：

1. **先查作者规模分流**：点查 `SELECT followers_count FROM users WHERE id = $1`：
   - **大账号分支（`count >= s.big`）**：完全跳过 ZSET 写入，进入 `notifyFollowers`——按 `WHERE followee_id = $1 AND follower_id > $2 ORDER BY follower_id LIMIT 500` **游标分页**遍历粉丝，每批 500 人用 Redis Pipeline 发送 `live.Publish` 新帖 SSE 提醒（注意：大 V 实时提醒即使因 Redis 抖动失败也只记 `slog.Warn` 不抛错重试，因为粉丝刷新首页时靠主库 `Pull` 100% 强一致兜底！）。
   - **普通账号分支（`count < s.big`）**：查出粉丝 `(follower_id, feed_revision)`，按 **`pushBatchSize = 500`** 切片循环提交 Redis Pipeline（同时执行 `add.EvalSha` 与 `live.Publish`）。
2. **绝不给不活跃僵尸粉预建缓存（`add` Lua 脚本）**：
   ```lua
   local state = redis.call('GET', KEYS[2])
   if not state or string.match(state, '^%d+') ~= ARGV[3] or redis.call('EXISTS', KEYS[1]) == 0 then
       return 0
   end
   redis.call('ZADD', KEYS[1], ARGV[1], ARGV[1])
   return redis.call('ZREMRANGEBYRANK', KEYS[1], 1, -ARGV[2] - 1)
   ```
   - 长期不登录的离线用户，其 Redis ZSET 早已在 7 天 TTL 后自然过期（`EXISTS == 0`），`add` 脚本直接返回 `0` 跳过，**保证 Redis 内存里永远只驻留近 7 天活跃读者的收件箱**！
   - `string.match(state, '^%d+') ~= ARGV[3]` 这一行堪称点睛之笔：它提取状态键开头的版本号数字与粉丝的 `feed_revision` 比对——① 若状态为旧版本，直接拒写（防慢 Worker 旧数据回填）；② **若状态为构建中 `"12:nonce"`，前缀 `"12"` 依然匹配成功，允许新帖写入正在重建的 ZSET**，确保构建窗口期内到达的新帖绝不丢失！
   - `ZREMRANGEBYRANK KEYS[1] 1 (-Max - 1)`：索引 `0` 永远是 score=0 的哨兵成员 `'0'`，从索引 `1` 开始把超出最新 `Max = 800` 条之外的旧帖子自动裁剪掉，单用户内存严格封顶！
3. **局部失败分批失效保护（`invalidate`）**：若第 $k$ 批 Pipeline 中途断连（可能部分写入了 Redis），`invalidate` 仅对**当前失败批次及尚未执行的后续批次粉丝**，按 500 人一批使用 `context.WithoutCancel` 推进 `feed_revision`，释放行锁后再报错交由 `jobs` 指数退避重试，彻底消除大事务锁表与脏残片缓存。

---

## 三、 Cluster 同槽双键与冷启动防击穿重建状态机（`cache.go`）

### 1. 同槽双键结构与零号哨兵 `'0'`
- `KEYS[1]` = `pulsefeed:timeline:<uid>`（ZSET，Score 与 Member 均为帖子 `id`，另含固定底垫 `(0, '0')`）；
- `KEYS[2]` = `{pulsefeed:timeline:<uid>}:state`（String，已完成时存纯数字 `"12"`，构建期存 `"12:<随机串>"`）。
- **为什么要放一个 `'0'` 占位成员？** 假设某活跃用户只关注了一个人，总共只有 2 条帖子：如果不放 `'0'`，ZSET 里只有 2 个元素；当用户请求 `limit = 20` 时，`Page()` 拿到 2 条 `< 20`，根本分不清“他本来就只有 2 条帖子”还是“800 条缓存滑到底了后面还有历史帖”！有了排在最末尾的 `'0'`：
  - 若某用户历史帖总数 `< 800`，读到最后一页时末尾会出现 `0`（或总长度 `< n`），此时回源主库确认到底即可；而在前 799 条内部翻页时，`len(ids) == n && ids[n-1] != 0`，无需碰主库历史表！
  - 若某用户关注的人一帖未发，空的 ZSET 在 Redis 中会被自动销毁（无法区分“空时间线”与“从未构建过缓存”），有了 `'0'` 成员就能持久化表达“该用户时间线已构建且当前为空”！

### 2. 两级防击穿（`singleflight` + `beginBuild` 3s 分布式租约）与防旧覆盖（`finishBuild`）
```mermaid
sequenceDiagram
    participant R1 as API实例1 (32并发冷读)
    participant R2 as API实例2 (并发冷读)
    participant RD as Redis (同槽双键 Lua)
    participant PG as PostgreSQL 主库

    R1->>RD: readPage Lua (GET state != "12" -> Miss)
    Note over R1: singleflight.DoChan("...:12") 将32个请求合并为1次 rebuild!
    R1->>RD: beginBuild("12", "12:nonceA", 3000ms)
    Note over RD: DEL 旧ZSET -> ZADD 0 '0' -> SET state="12:nonceA" PX 3000 -> 返回 1 (抢锁成功)
    R2->>RD: beginBuild("12", "12:nonceB", 3000ms) -> 见前缀 12>=12 返回 -1 (已有实例在建)
    Note over R2: 指数等待 5/15/40/80ms 轮询 GET state=="12"，超时未好则安全回源 SQL
    R1->>PG: fromFollows 拉取最新 800 个帖子 ID (含大V与小V全量快照)
    R1->>RD: finishBuild("12:nonceA", "12", 6.5~7天随机TTL, 800, ids...)
    Note over RD: 核对 state 仍等于 "12:nonceA" 才 ZADD 合入快照并正式切换 state="12"!
```
- **为什么 `singleflight` 内部要用 `context.WithoutCancel(ctx)` + `2s` 独立超时？** 如果第 1 个触发重建的客户端在 10ms 时关闭了浏览器，若直接传它的请求 `ctx`，会导致同一实例上正在一起等待 `DoChan` 的另外 31 个正常请求全部跟着报 `context canceled` 陪葬！用 `WithoutCancel` 隔离单个调用者取消，同时外层 `select { case <-ctx.Done(): ... case result := <-wait: }` 让已取消者自己立刻返回，其余 31 人共享成功结果。
- **TTL 随机抖动防缓存雪崩**：`lifetime := 7d - randv2.N(12h)`（分布在 `6.5 ~ 7 天` 之间），防止同一批导入或同时上线的用户时间线在同一秒集体过期打穿主库。

---

## 四、 按需大 V 归并与 16 分片不可变内容水合缓存（`Page` & `feed.go`）

1. **单次点查跳过无效大 V Pull（`timeline.Page`）**：
   - 一次主库点查同时取出 `u.feed_revision` 和 `hasBig`（`EXISTS(SELECT 1 FROM follows f JOIN users a ... WHERE a.followers_count >= $2)`）；
   - 当 Redis 缓存命中完整一页且 **`!hasBig`（该读者未关注任何大 V）** 时，直接返回 Redis ID 切片，**完全省去主库 `CROSS JOIN LATERAL` 查询**；仅当 `hasBig == true` 时拉取大 V 最新帖，用 `slices.Concat` + 降序排序 + `slices.Compact` 去重截断前 `n` 条。
2. **二级不可变帖子分片 LRU 水合（`internal/feed/feed.go`）**：
   - 拿到一页 `limit + 1`（如 21 个）帖子 ID 后，若每次都执行 `posts JOIN users` 拉取作者名与数百字节正文，多读者刷同一批热门帖会产生大量重复文本 I/O。
   - `feed.Handler` 维护 **`[16]shard` 分片 LRU（总容量 `16 × 1024 = 16,384` 条）**，**仅缓存帖子创建后永不改变的四个字段 `{ID, Handle, Body, CreatedAt}`**：
     - **整页全命中**：先拷贝一份页级本地 `content` 字典（防查询中途被其他协程淘汰），再向主库执行极轻量的主键数组点查 `SELECT p.id, p.likes_count, EXISTS(SELECT 1 FROM likes WHERE post_id=p.id AND user_id=$2) FROM posts p WHERE p.id = ANY($1) ORDER BY p.id DESC`，既免去了 `JOIN users` 和大文本传输，又确保① 已删帖子不会幽灵返回、② 点赞总数与当前用户是否已赞 100% 实时准确！
     - **任一未命中**：回源联表查出完整列并逐条 `cache.put` 预热分片 LRU。

---

## 五、 读完自测

1. 在 `beginBuild` 到 `finishBuild` 的几十毫秒窗口里，如果某位已关注的小账号恰好发了一条新帖（`Push` 执行 `add` Lua），这条新帖会不会在 `finishBuild` 时被快照覆盖丢掉？为什么？
2. 为什么 `feed.postCache` 不干脆把 `Likes`（点赞数）也一起缓存 5 秒钟，而要坚持只缓存 `{ID, Handle, Body, CreatedAt}`？
3. 如果某台 API 实例在持有 `"12:nonceA"` 重建途中突然宕机重启，其他 API 实例最长多久后能接手重建？在此期间用户刷首页会报错吗？
