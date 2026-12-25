---
tags: [项目/Murmur, Go后端, 视频精讲]
---
# ep04 · Redis 时间线与写扩散

[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/00-原版学习地图与进度|原版学习地图]] · [[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/01-Go热身与跟练任务#D06 普通作者与大账号（推拉结合）|D06 练习]] · [官网第 5 节](https://www.fiston.dev/learn/go-system-design-build-a-social-network-backend/timelines-in-redis) · [集末代码 5f1fefd](https://github.com/xiaoxiaoniu1/Murmur-Original/tree/ep04) · [对照上集](https://github.com/xiaoxiaoniu1/Murmur-Original/compare/ep03...ep04) · [先读 `internal/timeline/timeline.go`](https://github.com/xiaoxiaoniu1/Murmur-Original/blob/ep04/internal/timeline/timeline.go)

> [!abstract] [播放本集](https://www.youtube.com/watch?v=FxtqnipBDFo&t=7542s)　02:05:42 – 02:53:37　·　47 分 55 秒
> [02:05:42 建立时间线](https://www.youtube.com/watch?v=FxtqnipBDFo&t=7542s) · [02:16:15 写入时分发](https://www.youtube.com/watch?v=FxtqnipBDFo&t=8175s) · [02:33:52 冷缓存陷阱](https://www.youtube.com/watch?v=FxtqnipBDFo&t=9232s) · [02:41:32 真实 Redis 测试](https://www.youtube.com/watch?v=FxtqnipBDFo&t=9692s)

你关注了 100 位作者，早上连续刷新三次，期间没人发帖。上一集的做法要把这 100 位作者的最新帖子各找三遍。换个思路，先给你准备一张按顺序排好的帖子编号清单，每次只取最前面的 20 多个编号。谁发了新帖，就往相应读者的清单里加一个编号。

这个办法能省下读者的等待时间。接下来最难的问题是，**一张只有一行的清单，究竟代表本来就只有一条，还是其他记录还没装进去？**

> [!note] 一条新帖为什么会遮住九十九条旧帖
> 空键可能意味着这一页从未建立。命中键却常被读路径解释为「这就是已缓存的有序清单」。写路径若在两者之间随意切换，就改变了读路径对完整性的判断。
>
> [原课 02:34:13](https://www.youtube.com/watch?v=FxtqnipBDFo&t=9253s) · [`internal/timeline/timeline.go` 第 38–42 行](https://github.com/xiaoxiaoniu1/Murmur-Original/blob/5f1fefd7adc14598cc98f183b96bac63be10cd9d/internal/timeline/timeline.go#L38-L42)

## 先分清两份数据各负责什么

![[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/attachments/ep04-fanout.jpg|720]]

*[02:06:56–02:07:06](https://www.youtube.com/watch?v=FxtqnipBDFo&t=7616s) · 左侧作者发帖后，API 把帖子存入 PostgreSQL，把帖子 ID 推入读者已有的 Redis 时间线。右侧箭头表示读者访问首页时由服务代查这份清单。*

在 `cmd/api/main.go` 找到传给 `timeline.New` 的两个参数，再打开 `internal/timeline/timeline.go`。

```go
type Store struct {
    db  *pgxpool.Pool
    rdb *redis.Client
}

func key(user int64) string {
    return "timeline:" + strconv.FormatInt(user, 10)
}
```

Go 的 `struct` 把相关字段放在一起。`db` 指向 PostgreSQL 连接池，能查帖子和关注关系。`rdb` 指向 Redis 客户端，能读写排好序的清单。`func (s *Store) Page(...)` 里的 `s` 让这个方法能同时使用两者。`FormatInt(user, 10)` 按十进制把数字转成文本，读者 2 的键就是 `timeline:2`。

Redis 的有序集合叫 ZSET，每个成员有一份排序用的分数。本集把帖子 ID 同时用作成员和分数。成员保证同一帖子重复加入也只有一份，分数让它能按 ID 倒序取出。正文仍在 PostgreSQL，作者有 1,000 位粉丝，也不用把长正文复制 1,000 遍。

假设 Bob 是用户 2，关注 Alice。Alice 发了 9 号和 12 号帖。Bob 首次打开首页，系统建立的集合按分数从小到大为 `[0, 9, 12]`。最前面的 0 是标记，下面会解释。展示顺序则是 12、9。

## 从一次读请求看懂三条路径

`internal/feed/feed.go` 的 `List` 先调用 `h.tl.Page(..., cursor, limit+1)`，拿到 ID 后再用 `WHERE p.id = ANY($1)` 一次取回正文和作者名。这个把 ID 补齐成完整记录的过程常叫「水合」。SQL 另写 `ORDER BY p.id DESC`，因为仅仅声明某个 ID 属于集合，并不能保证返回顺序。

沿着 `Page` 分三种情况读，先假定每页要展示两条，所以 `n=3`。

| Redis 按倒序读出的结果 | 下一步 |
| --- | --- |
| `[12, 9, 5]` | 已有足够的候选，交给上层展示 12、9，游标为 9 |
| `[]`，命令正常执行 | 连 0 都没有，调用 `build` 从 PostgreSQL 重建时间线，再读一次 Redis |
| `[12, 9, 0]` 或不足 3 项 | 到达缓存边缘，用 `fromFollows` 从 PostgreSQL 重查这一页，避免漏掉旧帖 |

查下一页时，`Start: "(" + strconv.FormatInt(cursor, 10)` 的左括号表示严格小于游标。`Rev: true` 让分数从大到小读，`Stop: 0` 允许读到标记。即使 Bob 谁也没关注，集合里也能留下 0，表明系统已经查过了。它能避免反复重建空清单，但空页依然会走数据库查询。

这里还有一条容易忽略的错误路径。Redis 命令本身报错时，`Page` 直接返回错误，`List` 会回 500。缓存缺少记录和缓存服务连接失败，在这一版代码里处理方式不同。

为什么代码里能直接写 `len(ids) < n || ids[n-1] == 0`？Go 的逻辑或会短路。先看左边，如果只有 2 个 ID 却需要 3 个，左边已经为真，就不会再访问不存在的 `ids[2]`。交换两个条件的位置反而会带来越界风险。这个检查顺序在读切片时很常见。

### 用一个具体输入验证

**补充推演**　甲的首页有旧帖 1 到 99，缓存已过期。若收到 100 时直接新建集合，下一次只读到 100。脚本先在 Redis 中检查键是否存在，缺失时让后续读取回源，避免把局部增量当成完整快照。

**自测**　数据库确实返回了空首页，下一次又查库，能断定缓存读取有故障吗？

> [!success]- 参考解答
> 不能。先确认空列表能否编码成一个存在的缓存条目。若只靠有序集合的成员表示存在，零成员就可能与从未缓存无法区分。

## 发帖为什么只能更新已有的清单

[2:28:00](https://www.youtube.com/watch?v=FxtqnipBDFo&t=8880s) 演示了一个很有价值的错误。启用 Redis 前，数据库已经存了大量旧帖。若直接往一个从未上线的读者名下执行 `ZADD`，Redis 会替他创建只含刚发那条帖子的键。等积累够一页，这份残缺的清单就可能被当作完整结果。

[2:33:52](https://www.youtube.com/watch?v=FxtqnipBDFo&t=9232s) 看 `add` 里的 Lua 脚本。Lua 在 Redis 端运行，Go 负责把键名和参数送过去。

```lua
if redis.call('EXISTS', KEYS[1]) == 0 then
    return 0
end
redis.call('ZADD', KEYS[1], ARGV[1], ARGV[1])
return redis.call('ZREMRANGEBYRANK', KEYS[1], 1, -ARGV[2] - 1)
```

`KEYS[1]` 是读者的键，`ARGV[1]` 是帖子 ID，`ARGV[2]` 是容量 800。脚本把检查、添加、修剪放在一起，以免 Go 先查到键还在，等下一条命令抵达时键却刚好过期。修剪从排名 1 开始，故意绕过排名 0 的标记。用容量 2 手算，`[0, 9, 12]` 加入 15 后，删除 9，留下 `[0, 12, 15]`。

- `build` 先放入标记，再从数据库取最近的 ID，避免重建期间新帖因为找不到键而被直接略过。建好后设置七天有效期。每次阅读没有续期。
- `Push` 按作者查所有粉丝，把每位粉丝的一次脚本调用放进 pipeline，批量发给 Redis。批量发送节省网络往返，每位读者仍有各自的工作量。
- 关注、取关成功后，`internal/users/follow.go` 调 `Drop` 删除发起人的清单，下次按新的关系重建。

## 动手，证明读请求真的命中了 Redis

从 [2:44:29](https://www.youtube.com/watch?v=FxtqnipBDFo&t=9869s) 看作者讲自己写反范围边界的经历。所有普通测试都能拿到正确帖子，因为数据库每次都补上了答案。打开 `internal/feed/feed_test.go` 的 `TestTimeline`，对照下面四个检查点。

1. Bob 关注 Alice。Alice 发 1、2，Bob 还没读过首页，预期 `timeline:2` 不存在。
2. 第一次读，返回两条。Alice 发 3 后，直接看 Redis，预期升序为 `[0, 1, 2, 3]`。
3. Bob 给自己发 4。测试专门把这条本来不应出现在首页的 ID 塞进 Redis。
4. Bob 只读一条。若拿到 4，说明取候选 ID 时确实用了 Redis。正文仍然要从数据库取。

> [!warning] 仅使用一次性课程测试环境
> 测试会清空本机 5432 的 `murmur_test` 相关表和 6379 的整个 Redis 1 号库。先确认这两个地址都指向独占、可清空的练习实例。有其他项目共用时只读测试代码。

```bash
make up
go test -v -count=1 ./internal/feed -run '^TestTimeline$'
```

预期测试通过。回看 [2:47:06](https://www.youtube.com/watch?v=FxtqnipBDFo&t=10026s) 的两轮实验，20 个虚拟用户从 5,000 位读者中选人。作者观察到建缓存那轮 p99 约 46 毫秒，第二轮约 20 毫秒。比较缓存前后时应记录是否已经预热，还要算上内存开销。

![[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/attachments/ep04-warm.jpg|720]]

*[02:48:07–02:48:17](https://www.youtube.com/watch?v=FxtqnipBDFo&t=10087s) · 三列分别是作者重测上一版、开始建时间线和时间线建好后的结果。观察最后一行，首次读取仍受重建影响，预热后 p99 才明显下降。*

> [!question]- 作者拿到 201，可以断定每位粉丝都已看到新帖吗？
> 打开 `internal/posts/posts.go` 的 `Create`。数据库写入成功后，同步调用 `Push`。推送失败只记日志，依然回 201。有些粉丝尚未建立清单，有些现存的缓存也可能暂时缺帖。201 只证明这次发帖被保存。

对有近四万粉丝的作者，服务器仍要逐个为粉丝安排脚本调用，发帖的人一直在等。下一集看看能否让大账号跳过这一步。

## 自测与解析

先在客户端检查键存在，再另发一条 ZADD 等价吗？

> [!success]- 参考解答
> 不等价。键能在两次请求之间过期。把检查与追加放在同一段原子执行的脚本里，才能排除这条交错路径。数据库提交与缓存更新之间仍可能有时间差。


---

[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/逐集精讲/ep03-第一次压测与慢查询|← ep03 第一次压测与慢查询]]　·　[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/00-原版学习地图与进度#逐集进度|回到进度]]　·　[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/逐集精讲/ep05-大账号与推拉结合|ep05 大账号与推拉结合 →]]
