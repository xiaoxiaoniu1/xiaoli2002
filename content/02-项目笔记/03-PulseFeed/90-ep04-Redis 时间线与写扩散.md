---
tags: [项目/Murmur, Go后端, 视频精讲]
---
# ep04 · Redis 时间线与写扩散

[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/00-原版学习地图与进度|原版学习地图]] · [[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/01-Go热身与跟练任务#D06 普通作者与大账号（推拉结合）|D06 练习]] · [官网第 5 节](https://www.fiston.dev/learn/go-system-design-build-a-social-network-backend/timelines-in-redis) · [集末代码 5f1fefd](https://github.com/xiaoxiaoniu1/Murmur-Original/tree/ep04) · [对照上集](https://github.com/xiaoxiaoniu1/Murmur-Original/compare/ep03...ep04) · [先读 `internal/timeline/timeline.go`](https://github.com/xiaoxiaoniu1/Murmur-Original/blob/ep04/internal/timeline/timeline.go)

[System Design in Go: Build a Social Network Backend · Timelines in Redis](https://www.youtube.com/watch?v=FxtqnipBDFo&t=7542s) · CodeWise · `FxtqnipBDFo`  
全片 20:42:51 · 本集 02:05:42–02:53:37，47 分 55 秒。英语 en-orig 字幕及同源原声，按原版分支与画面核对。2026-12-26 · 配图 `figures-murmur-04/`。

[写扩散](https://www.youtube.com/watch?v=FxtqnipBDFo&t=7616s) · [501 号帖](https://www.youtube.com/watch?v=FxtqnipBDFo&t=8175s) · [初版漏帖](https://www.youtube.com/watch?v=FxtqnipBDFo&t=8880s) · [条件写](https://www.youtube.com/watch?v=FxtqnipBDFo&t=9232s) · [原子性](https://www.youtube.com/watch?v=FxtqnipBDFo&t=9253s) · [测试接线](https://www.youtube.com/watch?v=FxtqnipBDFo&t=9692s) · [区间错误](https://www.youtube.com/watch?v=FxtqnipBDFo&t=9869s) · [冷暖对照](https://www.youtube.com/watch?v=FxtqnipBDFo&t=10026s) · [三列结果](https://www.youtube.com/watch?v=FxtqnipBDFo&t=10087s)

2000 号读者关注了十人，数据库里还存着他们一月发的旧帖。换成 Redis 后，这个人打开首页只剩一条，服务器还告诉他没有下一页。另一位读者 42 收到空数组。两次 HTTP 都返回 200，问题出在哪一层？

[02:05:42–02:07:09](https://www.youtube.com/watch?v=FxtqnipBDFo&t=7542s) 这是第二部分的入口。第一部分已经做出注册、发帖、关注、首页。旧首页在 PostgreSQL 中逐个找出被关注作者的新帖，合并、排序，显示前 20 条，留第 21 条判断是否还有下一页。若关注近 200 人，刷新一次可能合并数千行。一秒内反复刷新，往往得到相同的列表。

讲师把整理列表这件事移到发帖时做。作者只写一次正文，服务器把新帖 ID 分发给多个粉丝，称为 **fan-out on write，写扩散**。这个方案要先回答三个问题。谁有资格收到一次分发？一个已存在的列表能否代表全部历史？如果发帖人有三万粉丝，谁在等这三万次操作结束？

**版本**　录像末尾从 `96d4018` 到 `6083223`。本机 Murmur 原版 `origin/ep03 81c3ec1 → origin/ep04 5f1fefd`，哈希不同，改动为 15 个文件、334 行新增、41 行删除，与画面相符。成品已有重建、条件写、翻页回退、取关失效，直接跑集末程序不会得到开头那两个错误响应。

## 一、先固定谁来读，再让 Redis 排好帖子

### 读者人数和并发量各控制什么

[02:07:09–02:09:34](https://www.youtube.com/watch?v=FxtqnipBDFo&t=7629s) 两次请求如果来自同一个人，第一次算过的列表可以留给第二次。若每次都随机换成从未打开过首页的人，缓存很少被复用。为此 `load/feed.js` 新增了一个变量。

```js
const readers = Number(__ENV.READERS || 100000);
// 以下放在原来的默认函数内，每轮重新选择身份
const id = 1 + Math.floor(Math.random() * readers);
```

`READERS=5000` 把可抽到的身份限制在 1 到 5000。`VUS=20` 表示同时有 20 个循环，每轮选一位读者，带模拟令牌请求 `GET /feed`，等待响应再发下一次。运行 20 秒，实际访问了几位不同的读者，要在事后检查。Makefile 的 load 目标在 `-e VUS` 后面加 `-e READERS`，否则宿主机设置了参数，容器还会按十万人抽样。

课堂沿用上集卷里的十万人、4,772,667 条关注、两百万帖。两轮都保持读者池为 5,000 人，API 仍运行 ep03 的 SQL。先把这次重测的数记下，后面不能偷换成上一集不同读者池的结果。

| 旧查询基线 | 请求/秒 | p50 | p99 | 错误率 |
|---|---:|---:|---:|---:|
| 20 VU | 1,140 | 14.4 ms | 46.5 ms | 0.00% |
| 200 VU | 1,141 | 167.7 ms | 281.7 ms | 0.00% |

虚拟用户变为十倍，吞吐只多每秒一次，读者多数时间都在等。后面要同时观察成功率、每秒请求数、中位数和慢端分位数。

### 从两个版本复现同一组负载

**补充跟练**　使用原版仓库、Go 1.26.5 或兼容工具链、Docker Compose 和 Make，确认本机 5432、6379、8081 空闲。只使用全新临时工作树和独占实验项目，避免改动手上的代码。以下命令从仓库开始，预设项目名和两个目录都没用过。

```sh
cd "~/Developer/courses/Murmur-Original"
git diff --stat origin/ep03..origin/ep04
git worktree add --detach ../murmur-04-sql origin/ep03
git worktree add --detach ../murmur-04-redis origin/ep04
cd ../murmur-04-redis
export COMPOSE_PROJECT_NAME=murmur_lab_04
unset DATABASE_URL REDIS_URL ADDR READERS VUS
make up
docker compose ps
```

> [!danger] 数据和端口都要独占
> `make seed` 会清空目标库的 users、posts、follows 并重置编号，不能用在需要保留数据的库。集成测试还会重置 murmur_test 和清空本机 Redis 逻辑库 1。测试连接写死在代码中，改环境变量不能替代检查。确认是全新专用实验实例后才执行。模拟令牌只供本地造数环境使用。

在新建的空实例中执行一次 `make seed`。若沿用上集自己的独立造数卷，先核实数据和项目名，跳过 seed。终端 A 进入 `../murmur-04-sql`，只运行 `make run`。终端 B 进入 `murmur-04-redis`，同样导出 `COMPOSE_PROJECT_NAME=murmur_lab_04`，清除已有 VUS。B 用新版脚本请求 A 的旧 API。

```sh
make load S=feed READERS=5000
make load S=feed READERS=5000 VUS=200
```

这套补充办法提前启动了 Redis，旧 API 并没有接入它。完成基线后在 A 停掉旧进程，切到 `../murmur-04-redis`，后文的 `make run` 都从这里启动。B 留在 Redis 版目录。旧版 API 与新版 API 先后访问同一个专用 PostgreSQL。

### 有序集合 ZSET 为什么同时需要 member 和 score

[02:09:34–02:11:44](https://www.youtube.com/watch?v=FxtqnipBDFo&t=7774s) `docker-compose.yml` 在 Postgres 旁加了 `redis:8-alpine`，端口 6379。`--save ""` 关闭快照，`--appendonly no` 关闭追加日志。健康检查用 `redis-cli ping`。讲师允许这份数据丢失，前提是 PostgreSQL 仍能重建它。Makefile 导出 `REDIS_URL=redis://localhost:6379/0`，末尾 0 是应用使用的逻辑库编号。`make redis C="dbsize"` 会到容器里执行 redis-cli，返回当前逻辑库键数。

![先乱序加入三个成员，再按分数从高到低读两项](figures-murmur-04/m04-7954-sorted.png)
[02:11:44–02:12:47](https://www.youtube.com/watch?v=FxtqnipBDFo&t=7904s) 看终端第一行参数，分数依次是 30、10、20。返回 3 表示新增三个成员。第二次命令得到 post-30 和 post-20，插入次序没有影响读出次序。

在专用实例中，先确认 demo 是未占用的练习键，然后运行下面的命令。

```sh
make redis C="zadd demo 30 post-30 10 post-10 20 post-20"
make redis C="zrange demo 30 0 byscore rev limit 0 2"
docker compose exec redis redis-cli ZRANGE demo '(30' 0 BYSCORE REV LIMIT 0 2
make redis C="del demo"
```

`ZADD` 后是一对对「分数、成员」。member 标识集合里的哪一项，score 决定顺序。`BYSCORE` 按分数限定范围，`REV` 从高到低，`LIMIT 0 2` 从匹配结果的第一项取最多两条。第二条命令包含 30。第三条是补充对照，左括号表示严格小于 30，所以读出 post-20、post-10。用引号保护括号，避免 shell 解释。以相同分数再加同一成员不会多出一份。

### 客户端建好时，连接真的通了吗

[02:12:47–02:16:15](https://www.youtube.com/watch?v=FxtqnipBDFo&t=7967s) 课程把连接代码放进 `internal/platform/redisx/redisx.go`。第三方包已经叫 redis，项目自己的包取名 redisx，两个包能在同一文件中分辨。编辑器开始找不到依赖，讲师在写完导入后执行 `go mod tidy`，画面和 go.mod 对应 `github.com/redis/go-redis/v9 v9.23.0`。成品已记录版本。

`redisx.Connect(ctx,url)` 分三步。`redis.ParseURL` 拆出主机、端口、逻辑库，失败直接返回。`redis.NewClient(opt)` 构造客户端和连接池，此刻尚不能说明 Redis 可用。`rdb.Ping(ctx).Err()` 才真正发命令。命令对象用 `.Err()` 取错误，失败时先关闭 rdb 再返回错误。成功时返回 rdb 和 nil。

在 `cmd/api/main.go` 的 run 中，PostgreSQL 迁移完成后才连接 Redis，失败带上 `connect to redis` 的上下文并退出，成功后 `defer rdb.Close()`。能重建数据不代表程序能在没有 Redis 服务时工作。本版启动就要求它在线。

### 自测

空的练习集合先插入 `30 post-A`、`10 post-B`、`20 post-C`，再用 `40 post-A` 更新一次。集合多大？从严格小于 40 的位置向下取 2 项会得到什么？如果 20 个虚拟用户都只在两个身份中选择，会建立二十条时间线吗？

### 参考解答

同名成员 post-A 只改分数，仍有三项。`(40` 排除更新后的 A，结果是 C、B。用 `ZRANGE demo 0 -1 WITHSCORES` 可核对升序排列的成员与分数。两个身份只对应两个键，即使有二十个请求循环也最多产生两条不同的读者时间线。并发首次读取有可能重复做构建工作。

### 本章小结

压测要分别控制请求并发与可选身份。用有序集合维护一位读者的帖子次序时，读者 ID 选择键，帖子 ID 选择集合成员和排序位置。

## 二、第一版写扩散在哪里丢掉了历史

### 从作者反查粉丝

![Alice 的 501 号帖子分别进入三名读者的列表](figures-murmur-04/m04-8206-push.png)
[02:16:15–02:16:48](https://www.youtube.com/watch?v=FxtqnipBDFo&t=8175s) 先找出谁关注 Alice，再把 501 交给 Bob、Carol、Dave。三人此前列表分别以 498、499、480 开头，现在都以 501 开头，旧内容彼此不同。

[02:16:48–02:19:19](https://www.youtube.com/watch?v=FxtqnipBDFo&t=8208s) 新建 `internal/timeline/timeline.go`。`Store` 保存 PostgreSQL 连接池 db 和 Redis 客户端 rdb。方法名前的 `(s *Store)` 表明它接收 Store 指针，能通过 s.db 和 s.rdb 分别访问两个服务。`key(42)` 用 `"timeline:" + strconv.FormatInt(user,10)` 得到 `timeline:42`，`Max=800` 限定保存多少条真实帖子。主程序 `timelines := timeline.New(pool,rdb)`，随后把同一个指针依次交给 posts、feed、users 三个包的构造函数。

`Push(ctx, author, post)` 收到两个编号。作者用来查粉丝，帖子用来更新集合。

```sql
select follower_id from follows where followee_id = $1
```

`$1` 是作者。关系 (3,1) 的含义是 3 关注 1，作者 1 发帖时应查右边的 1，取出左边的 3。这里正好用到 ep02 建的 `(followee_id, follower_id)` 反向索引。`pgx.CollectRows(rows, pgx.RowTo[int64])` 把每行一个数收成粉丝 ID 切片，失败立即返回。

### 批量发送究竟省掉了什么

[02:19:19–02:20:54](https://www.youtube.com/watch?v=FxtqnipBDFo&t=8359s) 以下是屏幕上的初版核心，后面会替换。每个粉丝排入两条命令，最后统一发送。

```go
pipe := s.rdb.Pipeline()
for _, id := range followers {
    pipe.ZAdd(ctx, key(id), redis.Z{Score: float64(post), Member: post})
    pipe.ZRemRangeByRank(ctx, key(id), 0, -Max-1)
}
_, err = pipe.Exec(ctx)
return err
```

post 一次作分数、一次作成员。课程用随发帖增长的整数 ID 排序，分数是 float64，能连续精确表示的整数到 2 的 53 次方，约九千万亿。若将来换成更大的编号，不能默认转成浮点数后仍有严格次序。

排名从最小分开始为 0，负数从最大分一端倒数，−1 是最大。为便于手算，把上限改成 3。升序为 12、15、19，新来 20 后有四项，−4 对应排名 0。删掉 0 到 −4，只去掉 12。原版同理，用 −801 留住最新 800 条。现在还没有任何特殊标记。

一千名粉丝会排入两千条命令。流水线省掉逐条等待响应的往返，Redis 仍要处理每条命令，也没有把这一千名粉丝的修改绑成一次原子操作。

[02:20:54–02:23:00](https://www.youtube.com/watch?v=FxtqnipBDFo&t=8454s) 在 `internal/posts/posts.go` 的 Create 里，INSERT 成功并拿到 post.ID 后调用 `h.tl.Push(r.Context(), post.UserID, post.ID)`。若推送失败，`slog.ErrorContext` 记下 fan-out failed、帖子编号和错误，照常给作者 201。原因是正文已经落库，若回复 500，作者重发可能产生第二条。同一帖子 ID 重复加入集合能去重，两次 POST 分配的不同 ID 却不能去重。此时仍可能有粉丝漏收，日志本身没有重试能力。

注意 Push 仍在请求中同步执行，返回 201 的决定不等于提前返回。改完构造函数后测试目录还报错，因为测试自己组装处理器，后面要同步接线。

### 看似写对的一条帖子

[02:23:00–02:23:51](https://www.youtube.com/watch?v=FxtqnipBDFo&t=8580s) 初版在空 Redis 上运行。`requests/murmur.http` 中选 quietPost，以 16726 号模拟账号调用 `POST /posts`，正文为 `{"body":"good morning from a quiet account"}`，返回 201，帖子为 2000001。作者有 30 名粉丝，2000 号读者是其中一位。这里按命令输出和请求注释核对了数字。

![初版直接 ZADD 后多出三十个键，每个键只知道新发生的事](figures-murmur-04/m04-8629-partial.png)
[02:23:28–02:23:51](https://www.youtube.com/watch?v=FxtqnipBDFo&t=8608s) `DBSIZE` 得到 30。`ZRANGE timeline:2000 0 -1` 按排名读整个集合，只得到 2000001。它能证明新 ID 写到了，却没有检查旧 ID 在不在。

### 读路径上少了哪种信息

![命中时先从 Redis 取编号，再由 PostgreSQL 一次查回正文](figures-murmur-04/m04-8658-reads.png)
[02:23:51–02:24:25](https://www.youtube.com/watch?v=FxtqnipBDFo&t=8631s) 图中是默认首页授权后的两次读取。Redis 返回最多 21 个编号，PostgreSQL 根据这些编号取得正文和作者。令牌验证另有一次数据库访问。

[02:24:25–02:27:59](https://www.youtube.com/watch?v=FxtqnipBDFo&t=8665s) `internal/feed/feed.go` 的 List 保留上集对 limit 和 cursor 的解析。调用 `h.tl.Page(ctx, users.ID(ctx), cursor, limit+1)`，这里 ctx 表示请求的 context。`Page` 在 Redis 构造如下范围。

```go
below := redis.ZRangeArgs{
    Key: key(user), Start: "(" + strconv.FormatInt(cursor, 10), Stop: 0,
    ByScore: true, Rev: true, Count: int64(n),
}
var ids []int64
err := s.rdb.ZRangeArgs(ctx, below).ScanSlice(&ids)
```

初版到此直接返回 ids 和 err。Redis 交回的是成员字符串，`ScanSlice(&ids)` 写入整数切片。`n` 是客户端页长加一。若出错，处理器记日志并返回 500。成功则把整个切片作为一个数组参数传进以下查询。

```sql
select p.id, u.handle, p.body, p.created_at
from posts p
join users u on u.id = p.user_id
where p.id = any($1)
order by p.id desc
```

ANY 要求 ID 属于给定数组，不能保证按照传入的次序返回。外层 ORDER BY 仍有用。候选已限制为 n 条，不再逐作者展开。Go 仍按上集规则，若多一条就截掉它，并把最后一条已展示帖的编号交给 next_cursor。关键是这里完全信任候选来源，数据库没有再从 follows 查一次哪些帖子应该出现。

![读者 2000 的初版首页只有 2000001 且 next_cursor 为空](figures-murmur-04/m04-8887-first.png)
[02:27:59–02:28:18](https://www.youtube.com/watch?v=FxtqnipBDFo&t=8879s) follower 请求读取 `GET /feed?limit=2`，响应 200，只有 2000001，游标为 null。14 ms 的成功响应错误地宣布了历史结束。

[02:28:18–02:28:47](https://www.youtube.com/watch?v=FxtqnipBDFo&t=8898s) 再发 seeded，让 42 号读者请求相同的两条首页。上集看到的 1999994、1999968 还在 PostgreSQL，本次却得到 `{"next_cursor":null,"posts":[]}`。两百万条历史是 seed 直接写进数据库的，从未经过新加的 Push。第一位有一个不完整的键，第二位连键都没有。给缺失的键做回填只能解决后者。

### 自测

用初始空缓存重放。读者甲关注 A 和 B，库里原有 A 的 31、B 的 29。启用初版后 B 又发了 32。甲请求两条，初版和正确结果分别是什么？仅在 `len(ids)==0` 时重建能修好这个例子吗？

### 参考解答

初版的键里只有 32，发回 32 和 null。正确查询应取得 32、31、29，显示 32、31，游标 31。因为已经有 32，空切片条件为假。最小定位办法是分别查关系、两位作者的帖子、集合的全体成员，再核对最终响应，第一处分歧出现在集合的历史范围。

### 本章小结

主动写入的操作只知道新帖。要让一个键代表已初始化的时间线，只有知道完整历史的一方才可以创建它。

## 三、怎样识别缺键、空首页和缓存底部

![讲师列出缓存不完整的五种情况](figures-murmur-04/m04-8966-cases.png)
[02:28:47–02:29:32](https://www.youtube.com/watch?v=FxtqnipBDFo&t=8927s) 前两行从读和写两个方向问「没有键时怎么办」。第三行检查真实的空首页。最后两行问，历史超出 800 条、关注列表发生变化时，旧的集合还能信多少。

### 让读取创建时间线，写入只更新已有时间线

[02:29:32–02:33:00](https://www.youtube.com/watch?v=FxtqnipBDFo&t=8972s) 把 ep03 的 `CROSS JOIN LATERAL` 查询搬进 `Store.fromFollows`，只选 `p.id`。给它读者、游标和条数，逐位作者找游标下的最新若干条，合并后再按 ID 倒序截断。它能在没有 Redis 数据时重算候选，也能给缓存范围之外的一页找 ID。

Redis 的有序集合删除最后一个成员后，键就消失了。也就是说，真实的空首页和从没读过这个人的首页都可能查不到任何成员。讲师选了一个不会和帖子冲突的数字 0。真实帖子从 1 开始，0 作成员也作分数，永远排在最小的一端。

`build(ctx,user)` 分三步做。它只返回 error，读者稍后按原游标重读。

1. 先构造 `zs := []redis.Z{{Score:0, Member:0}}`，立即 `ZADD` 写进时间线。`zs...` 把切片展开成可变数量的参数。
2. 用 `s.fromFollows(ctx,user,math.MaxInt64,Max)` 从全站最新一端取该读者至多 800 条真实 ID。即使触发重建的是深页，也从顶部开始建。把每个 ID 追加为一个 score 和 member 相同的元素。
3. 用一次 pipeline 提交整个 zs 的 ZADD 和键的 EXPIRE，`ttl = 7 * 24 * time.Hour`，即 604,800 秒。第二次写 0 不会产生第二个 0。成功构建后，满列表有 801 个成员。只有 0 的键也设置同样的期限。

TTL 从构建时算，普通读和 Push 没有续期。哪怕每天都读，过期后下一次也得重新建。过期能淘汰不活跃用户，还能让某些漏掉的更新在重建时恢复。

### 为什么要让 Redis 自己判断可以写入

[02:33:50–02:35:57](https://www.youtube.com/watch?v=FxtqnipBDFo&t=9230s) 初版的 ZADD 会在没有键时顺手建键。若 Go 先询问 EXISTS，得知键存在，正好它在下一条 ZADD 前过期，仍然会造出只有一条帖子的错误列表。把判断和本次更新写在一段 [Redis Lua 脚本](https://github.com/xiaoxiaoniu1/Murmur-Original/blob/5f1fefd7adc14598cc98f183b96bac63be10cd9d/internal/timeline/timeline.go#L38-L42) 里，同一段脚本执行时其他命令无法在检查和写入之间插队。

```lua
if redis.call('EXISTS', KEYS[1]) == 0 then
    return 0
end
redis.call('ZADD', KEYS[1], ARGV[1], ARGV[1])
return redis.call('ZREMRANGEBYRANK', KEYS[1], 1, -ARGV[2] - 1)
```

`KEYS[1]` 是一个粉丝的时间线键，`ARGV[1]` 是帖子 ID，`ARGV[2]` 是 Max。Redis 的排名从 0 开始，Lua 的参数列表从 1 开始。脚本中删除的起点改成排名 1，保护排名 0 的标记。仍把 Max 缩到 3。升序 `[0,12,15,19]` 新加 20 后长度 5，−4 对应排名 1，删除 1 到 1，得到 `[0,15,19,20]`。若把起点照搬为 0，标记也会被删除。

[02:35:57–02:36:47](https://www.youtube.com/watch?v=FxtqnipBDFo&t=9357s) Go 用 `redis.NewScript` 保存脚本，每次 Push 查完粉丝后先执行一次 `add.Load(ctx,s.rdb).Err()`。然后循环调用 `add.EvalSha(ctx,pipe,[]string{key(id)},post,Max)`，最后 `pipe.Exec(ctx)`。一次发帖多一次加载往返，随后每人只传脚本标识和参数。三万粉丝仍有三万次脚本调用。未读者跳过集合写入，查粉丝、发命令、检查键仍然有成本。每个粉丝的脚本单独执行，全部粉丝之间没有共同提交或回滚的保证。

### 第 0 个成员一定要先写吗

[02:36:47–02:37:20](https://www.youtube.com/watch?v=FxtqnipBDFo&t=9407s) 设 Bob 的历史有 7、8 两帖，正在首次打开首页。Alice 的 9 号帖在查历史与填缓存之间落库。比较两个顺序。

| 时刻 | 最后才写键 | 先写 0 |
|---|---|---|
| 开始构建 | 键缺失 | 键含 0 |
| SQL 得到旧的 8、7 | 仍缺失 | 仍含 0 |
| 9 号落库并 Push | 脚本发现缺键，跳过 | 脚本写入，已有 0、9 |
| 构建方 ZADD 旧结果 | 0、7、8，遗漏 9 | 0、7、8、9，保留 9 |

如果 SQL 同时读到了 9，集合去重仍只保留一个 9。这个例子成立还靠构建动作是在已有集合上添加，若先 DEL 再整批替换，刚到的 9 仍会丢。

**补充边界**　0 表示键已开始维护，不能单凭它断言回填成功。若首次写 0 成功而随后的 SQL 失败，代码在 EXPIRE 之前返回，键可能只剩标记且还没有期限。另一个例子是重建拿到了满 800 条旧 ID，与并发 Push 的一条新 ID 合并时，build 末尾没有再裁剪，可能临时超过 800。课堂的常规上限依赖顺序执行，不能据此推出并发下始终恰为 801 个成员。

### 一页 ID 到底由谁提供

[02:33:00–02:33:50](https://www.youtube.com/watch?v=FxtqnipBDFo&t=9180s) 和 [02:38:28–02:39:38](https://www.youtube.com/watch?v=FxtqnipBDFo&t=9508s) 合起来才是成品的 Page。先读取从严格小于游标一直到包含 0 的范围。下面接在上一章第一次 ScanSlice 之后。

```go
if err == nil && len(ids) == 0 {
    if err = s.build(ctx, user); err == nil {
        err = s.rdb.ZRangeArgs(ctx, below).ScanSlice(&ids)
    }
}
if err != nil {
    return nil, err
}
if len(ids) < n || ids[n-1] == 0 {
    return s.fromFollows(ctx, user, cursor, n)
}
return ids, nil
```

| 读到的内容 | 含义 | 接下来做什么 |
|---|---|---|
| 返回错误 | 不能把错误当空集 | 返回错误给处理器，本版会给 500 |
| 一项都没有 | 正常协议下连 0 都没有，键缺失 | 先 build 再按同一范围读一次 |
| 只有 0 | 已建过但当前范围没有真帖 | 跳过 build，走 SQL 查询本页 |
| 少于 n 项，或第 n 项为 0 | 列表边缘，不能确认还有多少历史 | 用**原来的游标**和 n 重新查完整一页 ID |
| 正好 n 个正数 | 这页所需编号都在缓存 | 交给 ANY 查询取正文 |

Go 的 `||` 会短路。长度不足时左边为真，不会求值右边可能越界的 `ids[n-1]`。若集合中只有 15 帖，默认 n=21，次次都要回 SQL，但无需反复 build。Redis 访问错误又是另一条路径，不能把「缓存不够深时回查」理解为「Redis 停机也能正常读」。

### 回到 2000 号，按集末代码重放

[02:37:20–02:38:28](https://www.youtube.com/watch?v=FxtqnipBDFo&t=9440s) 讲师用 FLUSHDB 清掉初版产生的坏键，重启 API，此时 PostgreSQL 仍有 2000001。**FLUSHDB 会清空所选逻辑库全部键。** 在独立的新实验实例中可直接从空缓存开始，不必执行清库命令。已按第一章准备好恰好两百万帖时，在 A 启动成品 `make run`，B 按下面的步骤执行。若使用 REST Client，直接依序点击同名请求即可。

```bash
base=http://localhost:8081
quietPost() {
  curl -i -H 'Authorization: Bearer seed-token-16726' -H 'Content-Type: application/json' \
    -d '{"body":"good morning from a quiet account"}' "$base/posts"
}
readFollower() {
  curl -i -H 'Authorization: Bearer seed-token-2000' "$base/feed?limit=2"
}
quietPost
make redis C="exists timeline:2000"
readFollower
make redis C="zrange timeline:2000 0 2 rev"
quietPost
make redis C="dbsize"
readFollower
```

1. 首次 quietPost 写 2000001。成品条件脚本跳过冷用户，EXISTS 应为 0。录像在初版写过这条，所以从清坏键后直接读起。
2. 第一次 follower 读时发现缺键，写 0，重建后得到 2000001、1996633、1994505 等。第三项证明还有下页。第一屏的游标就是第二个 ID。
3. 第二次 quietPost 新增 2000002。三十位粉丝中只有 2000 号来读过，DBSIZE 应为 1，其他二十九人没有被动生成残缺的键。
4. 再读第一屏得到 2000002、2000001，游标 2000001。若用上一次返回的游标 1996633 续读，目标是更旧的历史，当然看不到刚发的帖子。

![修复后，首读既保留最新帖又取回一月的旧帖](figures-murmur-04/m04-9467-filled.png)
[02:37:36–02:37:54](https://www.youtube.com/watch?v=FxtqnipBDFo&t=9456s) 对照前一章那个 null。现在 next_cursor 指向 1996633，第一条仍是 2000001，第二条来自 user50750。Redis 没有这段历史时，PostgreSQL 一直保存着它。

### 关注变化会改变整份答案

[02:39:38–02:41:34](https://www.youtube.com/watch?v=FxtqnipBDFo&t=9578s) `internal/users/users.go` 的 Handler 增加了 tl。`internal/users/follow.go` 中的 Follow 和 Unfollow 分别在 INSERT、DELETE 成功后调用 `h.tl.Drop(r.Context(), ID(r.Context()))`。`Drop` 用 DEL 删掉调用者的键。新关注时旧帖也应出现，取关时旧帖都应消失，删键后重算比逐条修补更简单。受影响的是读者，不要把目标作者的时间线删了。

若写关系成功而 Drop 失败，本版给 500。相同的关注和取关是幂等操作，重试不会多插一行，可以再次尝试失效。与已落库的发帖不同。讲师也承认，并发构建与关注变化可能相互覆盖，Push 失败也会留下漏帖。成功设过期时间的键可以在后续重建时恢复，但不能许诺立即一致。

### 自测

时间线只允许放 3 条真帖，升序为 0、7、8、9，数据库还有更早的 6、5。现在发 10，每页显示 2 条。写出裁剪后的集合、首页和游标。第二次请求在 Redis 中会读出什么？最终响应是什么？

### 参考解答

加 10 后删排名 1，集合为 0、8、9、10。首页需要 3 个 ID，收到 10、9、8，显示 10、9，游标 9。第二次请求小于 9，Redis 只有 8、0，长度不足。用同一游标 9 向数据库取 3 条，是 8、7、6。于是显示 8、7，游标 7。7 只是被缓存裁掉，数据库里还在。验算时注意第二次不能顺着缓存最后的 8 继续查又忘记把 8 算进页面。

### 本章小结

缺键才建，已有键才推，碰到底部就用原边界查完整一页，关系变化删掉读者的键。0 解决的是键存在性的判断，历史完整性还依赖 SQL、更新顺序及异常处理。

## 四、怎样证明一次读真的使用了缓存

### 两个来源给出相同答案时，普通断言分不出来

[02:41:34–02:43:20](https://www.youtube.com/watch?v=FxtqnipBDFo&t=9694s) `internal/platform/testdb/testdb.go` 新增 Redis 辅助函数。它连到 `redis://localhost:6379/1`，为每项测试调用 FlushDB，结束后关闭客户端。API 默认使用库 0，测试用库 1。`internal/feed/feed_test.go` 中 `newClient` 同时获得 db 和 rdb，按主程序一样创建 timeline.Store 并传给三个处理器，还把 rdb 留给测试以便直接查集合。此前构造函数改动引起的编译错误在这里消除。

[02:43:20–02:44:24](https://www.youtube.com/watch?v=FxtqnipBDFo&t=9800s) 上集的 `TestFeedPaging` 保持原样。Carol 关注 Alice 和 Bob，第一屏读到 4、3，Bob 在翻页间发 6，下一屏仍读到 2、1。这次同时经历了建键、新帖推送和触底回查。另一个测试 `TestTimeline` 用自己的空库，Bob 是 2 号。

| 动作 | 应观察到的现象 | 可以抓住的错误 |
|---|---|---|
| Bob 关注 Alice，Alice 连发 1、2，Bob 从未读过 | `EXISTS timeline:2` 为 0 | 初版 ZADD 会提前建键 |
| Bob 首读默认首页 | HTTP 有两帖 | 初始数据未取回 |
| Alice 再发 3 | 直接用 `ZRANGE timeline:2 0 -1` 得字符串 0、1、2、3 | 标记丢失、历史未填或新帖未推送 |
| Bob 自己发 4，测试手工把 4 加进他的键 | 读 `/feed?limit=1`，返回唯一一帖 4 | 即使缓存里有正确数据，读取时也可能根本没使用 |

[02:44:24–02:46:06](https://www.youtube.com/watch?v=FxtqnipBDFo&t=9864s) 为什么最后一项故意制造正常首页不会有的内容？讲师说，他准备课程时曾把 Redis 降序区间的两个端点写反，每次返回空，程序全走 PostgreSQL，原先的结果检查照样通过，直到压测才发现。现在 Bob 的 4 在 posts 中确实存在，但 Bob 不可能关注自己。于是两条路径给出了不同预测。

- Redis 选 ID 时，严格降序拿到 4、3，查回正文后只展示 4。
- 直接根据 PostgreSQL 的关注关系查 ID，只能拿到 Alice 的 3、2，最后展示 3。

这个测试只在专用测试库手工放置 4。它说明 **候选 ID 的来源**，两条路径最后都会查 PostgreSQL 取正文。若仍用默认页长，4 个真帖加标记不足 21，代码会主动回查，反而测不到想验证的分支。

![原版分页与新增时间线测试均通过](figures-murmur-04/m04-9981-checks.png)
[02:46:06–02:46:27](https://www.youtube.com/watch?v=FxtqnipBDFo&t=9966s) 课堂执行 `go test -race -v ./internal/feed/`，两个测试都通过。本地复做可以加 `-count=1`，确认没有复用以前的测试结果。

### 用 805 条真帖走到边界

**本机补充实测**　用原版 ep04 临时副本，Go 1.27.4、独占 PostgreSQL 16.2 与 Redis 8.12.0。连接改到临时 Unix 套接字，测试库仍用 Redis 1。原版两项测试、扩展边界测试、全包 `-race` 和 `go vet ./...` 通过。另在副本把 Start 和 Stop 反过来，`TestFeedPaging` 仍通过，`TestTimeline` 最后一项实际报收到 Alice 的 3 号帖、期望 4。恢复后核对 timeline.go 与原分支一致。

在空 Redis 另用三十个模拟粉丝键重做初版 ZADD，其中有读者 2000，没有 42。DBSIZE 为 30，2000 只读到 2000001，42 的范围为空。这项只重放缓存层。删除 demo 最后一个成员后 EXISTS 为 0，也验证了标记存在的必要性。

再用成品，Bob 只关注 Alice，Alice 有连续的 1 到 805 号帖。第一次冷推 805，Bob 键仍然不存在。首次请求 Page 取三个编号得 805、804、803，集合大小 801，TTL 为 168 小时。实际缓存为 0 和 6 到 805。下面按每页展示 20 条，Page 每次要 21 条计算。

| 页 | 请求游标 | Redis 能给的范围，按降序 | 实测 Page 返回的编号 | 按 HTTP 逻辑应显示 |
|---|---:|---|---|---|
| 39 | 46 | 45 到 25，正好 21 条 | 45 到 25 | 45 到 26，游标 26 |
| 40 | 26 | 25 到 6 加 0，最后是标记 | 回查得到 25 到 5 | 25 到 6，游标 6 |
| 41 | 6 | 只有 0 | 回查得到 5 到 1 | 5 到 1，游标 null |

第 40 页就要回查，因为还要看第 801 条真帖才能决定有没有下一页。又给数据库增加 806，重复推送同一 ID 两次，最高三项为 806、805、804，底部是 0、7、8，集合大小仍为 801。另一个无关注读者的 Page 返回空切片，Redis 成员却有 0。最后执行 Drop，Bob 键的成员数变为 0。

### 自测

保留测试中 Bob 的 4 号帖和手工加入的成员，把请求改成每页显示 4 条。正确程序会显示哪些帖子？若希望仍检验候选来自 Redis，最大能设多大的 limit？

### 参考解答

取 5 项会得到 4、3、2、1、0，最后是标记，回查只剩 Alice 的 3、2、1。要直接用缓存，`limit+1` 不得超过 4，最大页长为 3。此时能显示 4、3、2，游标 2。若只盯着键存在就断定读走了缓存，会漏掉触底判断。

### 本章小结

测试应同时核对用户看到的内容、缓存内部状态和候选来自哪条路径。只有故意让两条路径的预期结果不同，才有机会抓到正确回退掩盖的缓存失效。

## 五、读快了多少，代价落到谁身上

### 冷启动与第二轮不能混成一个数

[02:46:27–02:47:09](https://www.youtube.com/watch?v=FxtqnipBDFo&t=9987s) 讲师再次清空练习 Redis 并重启 API。独立实验中也可先停止 API，用 `docker compose restart redis` 重启这个关闭持久化的专用 Redis，确认 `make redis C="dbsize"` 为 0，再启动 API。这样会丢弃该实例全部缓存，切勿对共用实例执行。PostgreSQL 仍保留两次小号发帖。

手动发 `requests/murmur.http` 的 heavy 两次，363 号读者关注 199 人，`GET /feed?limit=2` 的响应标签依次为 25 ms 和 6 ms。第一回需要按关注关系查出历史并构建时间线，后一回已有键。两次单请求能观察差异，不能当作延迟分布。现在运行下列三轮，中间保留缓存。

```sh
make load S=feed READERS=5000
make load S=feed READERS=5000
make load S=feed READERS=5000 VUS=200
```

![同一读者池下，旧 SQL、首次访问和已建好时间线的结果](figures-murmur-04/m04-10113-cold.png)
[02:47:09–02:48:51](https://www.youtube.com/watch?v=FxtqnipBDFo&t=10029s) 从左到右读三列。先看 p99 的 46.5、46.4、19.9 ms。第一轮 Redis 版的吞吐已经提高，慢端几乎没动，第二轮才明显下降。

| 条件 | VU | 请求/秒 | p50 毫秒 | p99 毫秒 | 错误率 |
|---|---:|---:|---:|---:|---:|
| ep03 SQL | 20 | 1,140 | 14.4 | 46.5 | 0.00% |
| ep04 从几乎空的缓存起跑 | 20 | 1,591 | 9.1 | 46.4 | 0.00% |
| ep04 再跑一次 | 20 | 2,230 | 8.1 | 19.9 | 0.00% |
| ep03 SQL | 200 | 1,141 | 167.7 | 281.7 | 0.00% |
| ep04 已预热 | 200 | 2,078 | 90.7 | 157.3 | 0.00% |

第一轮开始前已经访问过 363，循环也会重新抽到相同的人。「冷」描述的是起始状态，不能把这轮每个请求都算作一次 build。按 20 VU 热缓存比基线，吞吐 `2230/1140≈1.96` 倍，p99 降低约 57.2%。讲师把冷启动时的慢请求与构建联系起来，这个解释符合代码，单看汇总数无法知道每一条慢请求具体执行了什么。

[02:48:51–02:49:48](https://www.youtube.com/watch?v=FxtqnipBDFo&t=10131s) 200 VU 时，吞吐为基线的 `2078/1141≈1.82` 倍，p50 降低约 45.9%，p99 降低约 44.2%。即使缓存已热，授权时要到 PostgreSQL 验证令牌，之后查 Redis、再到 PostgreSQL 取正文。三个来回都在同一台笔记本上和压测进程争用资源。真正消除的是命中时按 F 位作者重复合并的工作。冷读、短列表和深页仍然要考虑 F。这些性能数来自课堂，本机的隔离功能测试没有重跑这组三轮 k6。

### 算内存要分平均情况和满载情况

![同一终端中依次是键数、实例用量和一个完整键的用量](figures-murmur-04/m04-10226-memory.png)
[02:49:48–02:50:39](https://www.youtube.com/watch?v=FxtqnipBDFo&t=10188s) `DBSIZE` 输出 5000，原声是五千、每位读者一个。`INFO memory` 给出 `used_memory_human:241.61M`，`MEMORY USAGE timeline:363` 给出 64,367 字节。后两者衡量的对象不同。

```sh
make redis C="dbsize"
make redis C="info memory" | grep used_memory_human
make redis C="zcard timeline:363"
make redis C="memory usage timeline:363"
```

ZCARD 是补充检查，若该用户有完整的 800 条缓存和一个标记，结果应为 801。讲师解释，为了既可按分数有序访问又可按成员定位，集合要维护额外结构，不能只用 800 个整数的净大小估算。

[02:50:39–02:51:11](https://www.youtube.com/watch?v=FxtqnipBDFo&t=10239s) 课堂用十进制近似，`242 MB / 5000 ≈ 48 kB` 每人，按同一比例十万人约 4.8 GB。若把终端 M 按 MiB 换算，`241.61 × 1024 / 5000 ≈ 49.48 KiB`，乘二十约 4.72 GiB。这个数把整个实例的已用内存分摊给 5,000 人，包含固定开销。若每人都像 363 一样满，按单键估算 `64367 × 100000 = 6,436,700,000` 字节，约 6.44 GB。一个是按当时的混合样本外推，一个是假设全满。两个数都解释了为什么限制条数、按需创建、设置过期时间。

### 热门作者在等什么

![小号第二次发帖，13 毫秒，返回 2000002](figures-murmur-04/m04-9480-quiet.png)
[02:37:54–02:38:03](https://www.youtube.com/watch?v=FxtqnipBDFo&t=9474s) 看上沿的 Response(13ms) 和 user_id 16726。这是第二次 POST。前面另一张图的 14 ms 属于初版的 GET。

![1 号作者发帖，168 毫秒，返回 2000003](figures-murmur-04/m04-10294-popular.png)
[02:51:11–02:51:49](https://www.youtube.com/watch?v=FxtqnipBDFo&t=10271s) bigPost 使用 1 号模拟令牌，正文 hello, everybody，状态 201。作者等待同步 Push 完成后才得到响应。

两次写的粉丝数分别为 30 和 29,620。后者要查出近三万个 ID，再在流水线里逐人执行脚本。有些粉丝没有键，仍会检查一次。`168/13≈12.9`，这是两次手动请求的比值。两次之间连已建键数量也变化了，不能推出延迟与粉丝数线性增长，更不能当作 p99。讲师对百万粉丝会等数秒的说法是外推，本集还没有针对写入的 k6 数据。

### 自测

假设活跃读者变为 12,000，按当前样本平均体量粗估实例占用。某位作者有 10,000 名粉丝，其中 800 人已建键。成功推一次全新帖子，要排入多少次脚本调用？至多会新增多少个时间线键？

### 参考解答

按相同样本结构，`241.61 × 12000 / 5000 ≈ 579.86 MiB`，这里只是比例估计。仍有 10,000 次脚本调用，约 800 个已有集合会加入成员并按需裁剪，另外 9,200 个跳过。没有并发重建时，Push 自身新增的时间线键为 0。用推送前后的 DBSIZE 验证键数，用 ZRANGE 检查新成员，单看 ZCARD 可能因裁剪而没有变化。

### 本章小结

时间线让重复访问的候选选择摆脱逐作者合并，代价是读者占用内存、作者同步遍历粉丝。评价这次改动，必须同时报告读者池、并发档位、预热状态和写入样本。

## 总结与延伸

[02:51:49–02:53:37](https://www.youtube.com/watch?v=FxtqnipBDFo&t=10309s) 停 API 后讲师依次执行 `go vet ./...`、`make test`、`make down`，确认 feed 包通过，检查改动并提交。关系、正文和用户留在 PostgreSQL 卷中。Redis 作为可丢弃的派生数据，重新启动后从读者请求开始恢复。下一集预告把大号帖子留到读取时再合入，确定什么规模算大号，并对写入做压力测试。本集还没有选出阈值。

### 综合应用

把上限缩为 3，每页显示 2 条。Bob 只关注 Alice，尚无时间线。数据库有 Alice 的 10、20、30、40 和 Carol 的 45。按顺序发生以下操作，假定没有其他请求，除了题目明确指定的故障，数据库写入和缓存命令都成功。

1. Alice 发 50，Bob 首读。写出首次推送后键是否存在、首读后集合和响应。
2. Alice 发 60。Bob 使用刚才的游标续读，哪一步必须查库？
3. Bob 关注 Carol，随后重新打开首页。读完后 Alice 发 70，这一次数据库成功、Push 在接触 Redis 前失败。若没有到期也没有其他更新，Bob 再刷新会读到什么？怎样查出错误？

### 参考解答

1. 50 落库，条件脚本发现缺键跳过。首读回填 50、40、30，集合按升序是 0、30、40、50。响应 50、40，游标 40。
2. 60 入集合后裁掉 30，剩 0、40、50、60。续读严格小于 40，只得到标记 0，必须用游标 40 从关注关系回查 30、20、10。显示 30、20，游标 20。
3. 关注操作删掉 Bob 的键，再打开从数据库得到 60、50、45。显示 60、50，游标 50。发 70 时 Push 失败，作者仍收到 201，日志记录 70。Bob 的旧键仍能凑够三个正数，刷新看见的是 60、50，无法自动发现顶部漏了 70。对照 Alice 的个人帖子、Bob 的关注关系、`timeline:Bob的数字ID` 成员和失败日志即可定位。只在专用实验环境用 Drop 令该键失效，重建后应显示 70、60，游标 60。只检查缓存长度无法证明内容新鲜。

### 复习导航

- 为什么 20 个循环可以对应五千份缓存？回到 [[#一、先固定谁来读，再让 Redis 排好帖子]]。
- 为什么 Redis 真的写到了，首页仍然错？回到 [[#二、第一版写扩散在哪里丢掉了历史]]。
- 哪些条件需要重建，哪些只查一页 SQL？回到 [[#三、怎样识别缺键、空首页和缓存底部]]。
- 如何让没走到缓存的程序在测试中暴露？回到 [[#四、怎样证明一次读真的使用了缓存]]。
- 为什么要同时测冷读、热读和作者发帖？回到 [[#五、读快了多少，代价落到谁身上]]。

---

[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/逐集精讲/ep03-第一次压测与慢查询|← ep03 第一次压测与慢查询]]　·　[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/00-原版学习地图与进度#逐集进度|回到进度]]　·　[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/逐集精讲/ep05-大账号与推拉结合|ep05 大账号与推拉结合 →]]
