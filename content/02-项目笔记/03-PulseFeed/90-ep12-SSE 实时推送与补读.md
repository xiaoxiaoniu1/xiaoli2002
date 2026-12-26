---
tags: [项目/Murmur, Go后端, 视频精讲]
---
# ep12 · SSE 实时推送与补读

[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/00-原版学习地图与进度|原版学习地图]] · [[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/01-Go热身与跟练任务#D10 点赞折叠与 SSE 实时推送|D10 练习]] · [官网第 13 节](https://www.fiston.dev/learn/go-system-design-build-a-social-network-backend/live-updates) · [集末代码 fea0aec](https://github.com/xiaoxiaoniu1/Murmur-Original/tree/ep12) · [对照上集](https://github.com/xiaoxiaoniu1/Murmur-Original/compare/ep11...ep12) · [先读 `internal/live/stream.go`](https://github.com/xiaoxiaoniu1/Murmur-Original/blob/ep12/internal/live/stream.go)

[08:38:12–08:39:14](https://www.youtube.com/watch?v=FxtqnipBDFo&t=31092s) 用户 2000 刚点了赞，作者 16726 的通知表已多出一行。假如作者一直盯着屏幕，什么时候才看见？ep11 的答案取决于下一次请求。现在要求**不刷新也能知道、断网回来能找回通知、手机不读时电脑照收**。这三件事分别由 HTTP 长响应、按编号补读、每条连接独立的缓冲解决。

跟练使用原版 `origin/ep11`（`b4b99cbf`）到 `origin/ep12`（`fea0aec5`），全片 [08:38:12–09:31:15](https://www.youtube.com/watch?v=FxtqnipBDFo&t=31092s)。沿用上一集的点赞事务、后台队列与通知表。先记住三种编号的主人。`user_id` 决定发给谁，`post_id` 决定点开哪篇帖子，`notifications.id` 决定断线后从哪里接着读。最后一项只在有持久通知时才有意义。

**快速定位**　[注册、解析和补查源码](https://github.com/xiaoxiaoniu1/Murmur-Original/blob/fea0aec5e60795b37018dabaae63bd43554fa62f/internal/live/stream.go#L33-L44) · [事件格式](https://www.youtube.com/watch?v=FxtqnipBDFo&t=31218s) · [注释和断点](https://www.youtube.com/watch?v=FxtqnipBDFo&t=31238s) · [建立长响应](https://www.youtube.com/watch?v=FxtqnipBDFo&t=31256s) · [代理日志](https://www.youtube.com/watch?v=FxtqnipBDFo&t=31527s) · [引入 Hub](https://www.youtube.com/watch?v=FxtqnipBDFo&t=31888s) · [跨实例投递](https://www.youtube.com/watch?v=FxtqnipBDFo&t=32346s) · [点赞经另一实例](https://www.youtube.com/watch?v=FxtqnipBDFo&t=32352s) · [消息发布路径](https://www.youtube.com/watch?v=FxtqnipBDFo&t=32381s) · [带号重连](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33150s) · [两千流试验](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33783s) · [连接槽不足](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33809s) · [提交次序的例外](https://www.youtube.com/watch?v=FxtqnipBDFo&t=34172s)

## 一、让一条 GET 活过一分钟，也能及时结束

[08:39:14–08:40:19](https://www.youtube.com/watch?v=FxtqnipBDFo&t=31154s) 如果每 10 秒查一次，刚好错过一次刷新的人还得等近 10 秒，没消息的请求也要鉴权和查询。长轮询允许这一问等到有消息再回答，下一条要另发请求。WebSocket 允许双向交谈，适合聊天室。作者只需要听，发帖、点赞仍有独立接口，可以用 **Server-Sent Events（SSE）**。客户端发出普通 GET，服务器在同一个响应体里陆续写入多条文本消息。

浏览器原生 `EventSource` 有自动重连能力，但本课的 Bearer 令牌要放进自定义请求头，原生接口不能直接设置。网页可用 `fetch` 读流，自行处理分行、鉴权和重连。老师还提醒，按课堂的 HTTP/1 浏览器环境，同站多标签页会争用约 6 条连接。这个数不能直接套给 HTTP/2。

![一条有编号的事件和一条心跳在文本中怎样区分](figures-murmur-12/m12-31254-wire.png)
[08:40:19–08:40:57](https://www.youtube.com/watch?v=FxtqnipBDFo&t=31219s) 左边的 7 是示例通知号，右边解释每个字段，括号里的空行在真实响应中只占一个换行。

收到 `id: 7` 还不能立即更新本地断点。继续读 `event: like` 和 `data: {"actor":"user2000","post_id":2000001}`，直到读到空行，才具备完整的一条消息。只收到半条就断开，应沿用前一个完整编号。行首为冒号的 `: connected` 和 `: still here` 是注释，读完不能增加未读数。`internal/live/stream.go` 的 `Event.text` 用 `fmt.Sprintf` 把类型和单行 JSON 写成 `event: %s\ndata: %s\n\n`，只有 ID 非零才在前面拼 `id: %d\n`。[08:57:40–08:58:31](https://www.youtube.com/watch?v=FxtqnipBDFo&t=32260s)

### 第一版能连上，为何还是断了

[08:40:57–08:44:14](https://www.youtube.com/watch?v=FxtqnipBDFo&t=31257s) 在 `cmd/api/main.go` 注册 `mux.HandleFunc("GET /live", authed(lv.Stream))`。请求先过 IP 限流，鉴权取得用户，再扣该用户的令牌。一次建立流只走一遍这条链，流中每写一条消息不会重新扣费，重连会。首版处理函数设置三个头，先把连接注释刷出去，然后等客户端离开。

|写给谁|设置|解决什么问题|
|---|---|---|
|读流的客户端|`Content-Type: text/event-stream`|按文本事件拆分持续响应|
|缓存|`Cache-Control: no-cache`|避免缓存未经再验证就复用个人响应|
|nginx|`X-Accel-Buffering: no`|让上游小段数据及时往下传，慢客户端带来的阻力也更早传回 API|

`fmt.Fprint` 写给 HTTP 层，`http.NewResponseController(w).Flush()` 要求把缓冲中的内容送出。读端也可能缓冲，课堂用 `time curl -iN` 观察响应头和即时输出，`-N` 防止 curl 自己攒到一批再显示。启动步骤见第三章。[08:44:14–08:45:18](https://www.youtube.com/watch?v=FxtqnipBDFo&t=31454s)

![第一版 curl 在一分钟后报告传输被截断](figures-murmur-12/m12-31511-minute.png)
[08:45:05–08:45:18](https://www.youtube.com/watch?v=FxtqnipBDFo&t=31505s) 客户端已经看到 connected，60.019 秒后出现 curl 18，可知请求曾成功进入处理函数。

![nginx 读上游时超时](figures-murmur-12/m12-31538-upstream.png)
[08:45:20–08:45:49](https://www.youtube.com/watch?v=FxtqnipBDFo&t=31520s) 错误明确写着 reading upstream，指向代理等不到下一段上游数据。

没有新赞时浏览器和 API 都愿意等，代理却只等一段时间。于是让 `time.NewTicker(15*time.Second)` 每 15 秒唤醒一次处理函数，发一条注释再 Flush。正常情况下静默间隔从无限长变成约 15 秒。结果第二次试验更早断开。[08:45:49–08:47:58](https://www.youtube.com/watch?v=FxtqnipBDFo&t=31549s)

![加入心跳后，首次心跳附近就断开](figures-murmur-12/m12-31668-beat.png)
[08:47:34–08:47:58](https://www.youtube.com/watch?v=FxtqnipBDFo&t=31654s) 15.021 秒接近首次写心跳的时间，终端里连第一条 still here 也没出现。

[08:47:58–08:49:45](https://www.youtube.com/watch?v=FxtqnipBDFo&t=31678s) 回看 `http.Server`，普通接口的 `WriteTimeout` 为 10 秒。初始写很快，此后即使没有数据要写，原来的截止时间也在走。到了 15 秒才尝试下一次写，才暴露已经过期。单把心跳缩短到 5 秒也不能保证持续写下去，因为原截止时间没有刷新。保留其他接口的默认保护，在 SSE 的每次写之前重新设定截止时间。原课的核心代码如下。

```go
rc := http.NewResponseController(w)
send := func(text string) error {
    rc.SetWriteDeadline(time.Now().Add(wait))
    fmt.Fprint(w, text)
    return rc.Flush()
}
send(": connected\n\n")
```

这里的 send 是闭包，直接使用本次请求的写入端 w 和控制器 rc。等待上限 `wait` 是 10 秒。第 15 秒发心跳前把期限设到约第 25 秒，第 30 秒再设到约第 40 秒。这样即使客户端一直不读，某一次写也有时间上限。课堂终端连续出现两次 `: still here`。注意原版只把 Flush 的错误返回，初次 `send` 的返回值也被忽略。完善错误处理时，可以把设置期限、写入、刷新和首次发送的失败分别检查。

### 第三处卡住的是停机

![带着一条活动流按 Ctrl+C 后的服务端日志](figures-murmur-12/m12-31803-shutdown.png)
[08:49:45–08:50:17](https://www.youtube.com/watch?v=FxtqnipBDFo&t=31785s) 从 21:32:07.890496 到 21:32:17.891253 相隔约 10 秒，最后是 context deadline exceeded。

`Shutdown` 停止接新请求并等待活动处理函数返回。作者没关页面，`r.Context().Done()` 还没就绪，原有循环就会继续发心跳。让主程序通过 `signal.NotifyContext` 接收停机信号，把 `ctx.Done()` 作为 `Handler.Done` 传进去。循环还要等这个通道，一旦关闭就返回，并用 `defer tick.Stop()` 收尾。随后老师重启两台服务，两个终端都恢复了命令提示符。[08:50:17–08:51:30](https://www.youtube.com/watch?v=FxtqnipBDFo&t=31817s) · [09:14:42–09:15:08](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33282s)

### 自测

现在把心跳改到 20 秒，代理在连续 18 秒没读到上游数据时断开，每次写仍可用 10 秒。客户端健康且没有业务消息，最先坏在哪里？只把写期限放宽到 30 秒会怎样？

### 参考解答

第 0 秒的连接注释写出后，到第 18 秒代理就结束等待。第 20 秒才会有心跳。放宽单次写的时间不会制造数据，仍应先把心跳调到明显小于 18 秒，再通过两次以上心跳和代理日志核查。若稳定收得到心跳，按 Ctrl+C 仍卡住，再查服务器自己的 Done 分支。

### 本章小结

用首次失败发生的时刻定位计时器。空闲分钟看代理，首次重新写时看响应截止时间，停机时看处理函数在等谁。


## 二、一台服务器上有两块屏幕，另一台才知道发生了点赞

[08:51:30–08:54:26](https://www.youtube.com/watch?v=FxtqnipBDFo&t=31890s) 先只看一台机器。若把一个用户映射到一条 Go 通道，手机和电脑同时从它读，每条事件只会被其中一方取走。两端要各得一份，`internal/live/hub.go` 就用 `map[int64]map[chan Event]bool`。外层键是用户号，内层把独立的有缓冲通道当集合元素。以用户 9 为例。

1. 手机先连，`Register(9)` 建容量 64 的通道 A，写入 `9 → {A}`。电脑再连得到 `9 → {A,B}`。用户 8 的通道 C 在另一组。
2. `Deliver(9,e)` 遍历 A、B，分别尝试放入同一个事件。事件有 `ID`、`Kind` 和 `json.RawMessage` 类型的 `Data`，最后一项已经编码成 JSON，跨进程封装时仍是 JSON 对象。
3. 手机离开，`defer h.Hub.Unregister(user,events)` 只删 A。电脑也离开，内层长度为零便删外层键。正常注销由已经退出的处理函数触发，无需再 close。若 Hub 主动关闭通道，处理函数读到 `open == false` 也会返回。

![Deliver 的锁内分支与满通道处理](figures-murmur-12/m12-32155-deliver.png)
[08:55:25–08:56:05](https://www.youtube.com/watch?v=FxtqnipBDFo&t=32125s) 第 51 行尝试入队，无法立刻发送就走 default，关闭并移除这一条流，累计 dropped 加一。

一个互斥锁保护注册、遍历、删除和关闭。若直接 `c <- e`，第一个不读的手机就可能让整个进程连注册新用户都拿不到锁。无限扩容又会被它耗光内存。原版选择有界队列和非阻塞发送。锁内仍有遍历成本，网络写交给锁外的各个处理函数。关闭带缓冲通道后，先前入队的值仍可取出，读完才会返回关闭标志。**被移出 Hub 和客户端看到 EOF 可以相隔很久。** [08:54:26–08:56:21](https://www.youtube.com/watch?v=FxtqnipBDFo&t=32066s) · [09:16:52–09:17:37](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33412s)

### 从一个进程走到三个

![跨进程点赞从下方粉丝一路返回左上角作者](figures-murmur-12/m12-32391-route.png)
[08:59:05–08:59:59](https://www.youtube.com/watch?v=FxtqnipBDFo&t=32345s) 沿 1 到 4 读。作者连在 API 1，API 2 写赞和任务，worker 写通知，经 Redis 把消息送回持有作者连接的 API 1。

API 2 直接找自己的 Hub 会扑空，worker 也看不见 API 1 的内存。按每人一个 Redis 频道订阅，可以减少无关消息，但每次新订阅都得多跑一趟，而且连接就绪与订阅生效之间会漏消息。改用 Redis Streams 可以回放，点赞通知已经有一份可追溯的数据库记录。本集让每个 API 从启动起订阅同一个 `live` 频道。两台机器都解析一条消息，没有目标用户的那台做一次查表就结束。若扩大到 50 台，每条消息会带来约 50 份接收处理，老师建议届时重新评估方案。[08:59:59–09:00:54](https://www.youtube.com/watch?v=FxtqnipBDFo&t=32399s)

`internal/live/pubsub.go` 中，`Publish` 把目标 `User` 与嵌入的 `Event` 序列化后发布。课堂第一条点赞对应的 Redis 消息可以写成下面这样。

```json
{"user":16726,"id":1,"kind":"like","data":{"actor":"user2000","post_id":2000001}}
```

`user` 只用于路由，写给作者的 SSE 只保留事件号、类型和数据。每台 API 启动一个 `go hub.Subscribe(ctx,rdb)`，go-redis 为订阅单独占用一条连接。`ChannelWithSubscriptions()` 让同一循环能区分两类输入。[09:00:54–09:04:50](https://www.youtube.com/watch?v=FxtqnipBDFo&t=32454s)

- 收到 `*redis.Message`，解码成功就 `h.Deliver(m.User,m.Event)`。JSON 解析失败时记错误并继续，避免一条坏消息停掉整个订阅循环。
- 收到 `*redis.Subscription`，记录 `listening for live updates` 并 `h.Reset()`。Reset 关闭所有在册通道并清空集合，不增加慢端计数。第一次确认时通常还没人连接，若已有抢先连接的客户端也会被关闭。重新订阅时，这一步让客户端知道需要补读。第四章会实际断一次 Redis。
- 进程收到停止信号时跳出循环，`defer sub.Close()` 释放连接。另一条 `go hub.Report(ctx,5*time.Second)` 每 5 秒检查一次，首次或 open、dropped 有变时才记录进程资源。[08:58:31–08:59:05](https://www.youtube.com/watch?v=FxtqnipBDFo&t=32311s)

### 自测

用户 9 的手机 A 从注册起完全不取通道数据，电脑 B 每次都立即取走。连续投递 65 条后再 Reset。问两次操作结束时各有几条在册流，累计 dropped 是多少，随后还能从 A 取出几条？

### 参考解答

前 64 次 A 均成功入队，第 65 次 A 被关闭和移除，B 已读到全部 65 条。此时在册 1，dropped 为 1。Reset 再关 B，在册变 0，dropped 仍为 1。A 原有的 64 条仍能读出。这里约束的是从 Go 通道取值，若只说手机屏幕没动，操作系统可能早已替它收走许多数据。

### 本章小结

每台 API 一份 Hub，每个连接一条通道，每个 API 进程只需一个 Redis 订阅。三层数量不同，分别决定隔离性、缓冲成本和广播成本。

## 三、把一条新帖和一条点赞沿相反方向送达

### 先认清谁有资格拥有事件号

[09:04:50–09:07:49](https://www.youtube.com/watch?v=FxtqnipBDFo&t=32690s) `cmd/worker/main.go` 把数据库池和 Redis 客户端一起交给 `notify.New`。API 和既有测试的构造处也要同步修改。worker 取到 `{"liker":2000,"post":2000001}`，`internal/notify/notify.go` 的 `RunLike` 用一个数据修改型公共表表达式取得刚刚插入的行。下面两个参数依次绑定点赞者号和帖子号。

```sql
WITH told AS (
    INSERT INTO notifications (user_id, kind, actor_id, post_id)
    SELECT p.user_id, 'like', $1, p.id
    FROM posts p
    WHERE p.id = $2 AND p.user_id <> $1
    ON CONFLICT DO NOTHING
    RETURNING id, user_id
)
SELECT told.id, told.user_id, a.handle
FROM told JOIN users a ON a.id = $1
```

若插入成功，返回通知编号、作者号、点赞者 handle。若是自赞或重复任务，`told` 是空集，`pgx.ErrNoRows` 走成功结束分支，没有推送。其他数据库错误交回队列。成功写库后给发布动作至多 250 ms，失败只警告并带上通知号。此刻若让队列再跑同一任务，唯一约束会挡住第二次插入，也就拿不到新行去发布。原版把修复缺失推送的工作留给读端。

[09:07:49–09:09:02](https://www.youtube.com/watch?v=FxtqnipBDFo&t=32869s) 新帖则走 `internal/timeline/timeline.go` 的 `Push`。默认阈值 1000，粉丝数严格小于它才取粉丝列表。预先载入 Lua 脚本，对每个粉丝依次往同一管线排入 `EvalSha` 和 `live.Publish`，最后一次 `Exec`。`redis.Cmdable` 让客户端和管线都能传给 Publish。注意两个细节。

- 时间线键不存在，Lua 返回 0，已有键才用 `ZADD` 写入并裁剪到最近 800 帖。但下一条发布命令已排进管线，在线粉丝依然可能收到提示。管线执行错误会返回给 fanout 任务，若部分已成功又重试，提示可能重复。
- 粉丝数达到阈值就没有这批 fanout 收件人。大号的帖子在读 feed 时合并，粉丝不会因此收到 post 提示。小号的提示也没有通知行，`post_id` 仅用来指出新内容，不作为通知游标。

### 按课堂顺序启动

仅在独立的课堂环境练习。原版 `go.mod` 标注 Go 1.26.5，准备兼容工具链、Make、Docker Compose、curl。先在干净的新路径取出代码，确认 5432、6379、8080、8081、8082 对应自己的独立实验服务，清除可能指向别处的数据库配置。各终端都进入同一份 ep12 根目录。`make up` 启动 PostgreSQL、Redis 和 nginx。

```bash
git worktree add --detach ../murmur-lab-12 origin/ep12
cd ../murmur-lab-12
unset DATABASE_URL REDIS_URL
make up
go build -o bin/listen ./cmd/listen
```

以下每个新终端都要先确认数据库、Redis 环境变量指向专用练习服务，使用默认值时逐个终端取消旧覆盖。先运行第一台 API 完成迁移。课堂种子复现还要在另一终端运行一次 `make seed`，**它会清空七张业务表并重置编号，只可用于可丢弃的全新练习库**。已有相同种子直接复用。没有种子也可走第六章的四人小实验。下列三行各占一个终端，两台 API 顺序启动，第一台就绪后再开第二台，最后开 worker。提高同 IP 额度只为复现实验室单机压测。

```bash
make run ADDR=:8081 IP_PER_MINUTE=6000000
make run ADDR=:8082 IP_PER_MINUTE=6000000
make worker
```

[09:09:02–09:11:08](https://www.youtube.com/watch?v=FxtqnipBDFo&t=32942s) 课堂的作者是 16726，粉丝之一是 2000。自动字幕把人数写成 40。对照原声和 quietPost 注释，再按原版造数程序的 PCG 随机数及排重顺序在内存重算（100000 用户、seed 为 1），得到 **30** 人，且 2000 确实关注了 16726。另两位作者 115 和 1 的结果分别为 966 和 29620。用 `make followers OF=16726 | wc -l` 可在未改关注关系的种子库复查。分别打开两个终端，等各自出现 `: connected`。下面的 `seed-token-数字` 是程序为练习生成的固定字符串。

```bash
curl -iN -H 'Authorization: Bearer seed-token-16726' http://localhost:8080/live
curl -iN -H 'Authorization: Bearer seed-token-2000' http://localhost:8080/live
```

看 `X-Served-By` 最后的端口。课堂作者在 8081，粉丝在 8082。nginx 分配结果可变，如要固定拓扑，可直接用两个 API 的端口开流，这时用目标端口识别实例。第三个终端发帖，读取 201 返回的 id，填给第二个请求。也可顺次运行 `requests/murmur.http` 中的 `quietPost` 与 `like`。

```bash
base=http://localhost:8080
curl -i -H 'Authorization: Bearer seed-token-16726' -H 'Content-Type: application/json' \
  -d '{"body":"good morning from a quiet account"}' "$base/posts"
read -r POST_ID
curl -i -X POST -H 'Authorization: Bearer seed-token-2000' "$base/posts/$POST_ID/like"
```

![粉丝在第二台 API 收到新帖号](figures-murmur-12/m12-33016-post.png)
[09:09:56–09:10:26](https://www.youtube.com/watch?v=FxtqnipBDFo&t=32996s) 8081 创建 2000001，8082 的粉丝流只有 event 与 data，客户端应刷新 feed。

![作者在第一台 API 收到通知号和点赞者](figures-murmur-12/m12-33047-like.png)
[09:10:26–09:10:57](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33026s) 点赞在 8082 返回 204，8081 的作者流收到通知 1，数据仍指向帖子 2000001。

别把 204 当成对方已读。事务写好赞和任务就可以返回，worker 空闲时每秒查一次队列，再写通知并发布。轻载下常见约一秒的等待，积压时会更长。传输断点和已读位置也要分开。要让 `users.seen_notification` 前进，客户端应在用户读过后单独发 `POST /notifications/read` 并带 `{"up_to":1}`。

### 自测

作者恰有 1000 个粉丝，发帖后粉丝再点赞。保持默认阈值，粉丝流会收到什么，作者流又会收到什么？若改到 999 个粉丝且其中一人的时间线没建过，结论怎样变？

### 参考解答

1000 不满足小于条件，粉丝应刷新 feed。别人首次点赞仍可产生有编号的 like，作者在线且发布正常就能收到。999 会取粉丝列表，没建时间线的那位若在线也能收到无编号 post，查 `timeline:用户号` 却可能没有键。用流、通知表和刷新后的 feed 三处分别验证。

### 本章小结

有编号的消息来自已保存的通知，无编号的消息只叫客户端再读一次。两者可共用连接，却要用不同的恢复办法。


## 四、补读与实时交接时，怎样避开空档

[09:11:08–09:12:35](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33068s) 手机最后完整收到通知 1，进隧道时错过 2 和 3。Redis Pub/Sub 只发给当时的订阅者，无法回放。手机重新发 GET，带上 `Last-Event-ID: 1`。`notify.Handler.Since` 用与通知列表相反的方向读。

```sql
SELECT n.id, n.kind, a.handle, n.post_id
FROM notifications n JOIN users a ON a.id = n.actor_id
WHERE n.user_id = $1 AND n.id > $2
ORDER BY n.id
```

`$1` 来自鉴权上下文，`$2` 来自请求头。前者隔离用户，后者是严格下界。通知列表向过去翻页，补读从断点向现在走，同一个用户和编号的联合索引可服务两者。查询用同一 `event` 函数还原类型、点赞者和帖子号，客户端按同一格式读新旧事件。

### 先注册还是先查询

[09:12:35–09:14:37](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33155s) 如果先查库得到 6，随后 7 提交且发布，最后才注册，查询和通道都没有 7。原版宁愿让两边短暂重叠。`cmd/api/main.go` 把 `users.ID` 和 `n.Since` 注入 Handler。`Stream` 先注册并安排注销，再用 `strconv.ParseInt(...,10,64)` 解析断点。没有头或解析失败则跳过历史查询，合法的 0 会查出该用户全部正编号，负数也能通过语法检查。原版一次收集全部行，没有分页上限。若查询失败，此时还没发响应头，可以回 500。发出 connected 后才出错，就只能结束流。

沿 `TestStreamCatchesUp` 手推一次。最后确认的是 5，测试让 7 在查询返回前进入通道，又让查询返回 6 和 7。

|阶段|当时的通道|本次写向客户端|seen|
|---|---|---|---|
|注册后查询|7|先发连接注释|0|
|回放第一行|7|6|6|
|回放第二行|7|7|7|
|取出已排队的 7|空|条件成立，跳过|7|
|实时 8 到达|读出 8|8|7|

判断式是 `e.ID != 0 && e.ID <= seen`。`seen` 是**本轮历史回放的最后一个编号**。如果没有回放，初值保持 0，实时写出 8 也不会把它变成 8。它消掉的是交接时的重叠，无法过滤后续所有重复。无编号 post 始终能通过。

[09:14:37–09:15:58](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33277s) 跟练时关闭作者的 curl，让 42 和 739 分别点赞，等 `make jobs` 中相关任务完成。在已有第一条通知号确为 1 的课堂库中执行下面的请求。若编号不同，要换成自己最后完整收到的值。

```bash
curl -N -H 'Last-Event-ID: 1' -H 'Authorization: Bearer seed-token-16726' \
  http://localhost:8080/live
```

![课堂带上一条通知编号后连续收到两条历史事件](figures-murmur-12/m12-33336-since.png)
[09:15:18–09:15:46](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33318s) 此次 2 来自 user42，3 来自 user739。请求文件中 like2、like3 的名字不代表数据库分配编号的次序。

保持连接，让 363 再点赞，课堂只看到一次实时 4。不带头重开则不补旧行。初次加载应先取得自己的列表，不能指望没有任何断点的流代替收件箱。

### 让 Redis 失联，观察谁能察觉

[09:15:58–09:16:52](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33358s) `cmd/listen/main.go` 是为这套固定格式写的小客户端。`./bin/listen 16726` 用种子身份开流，扫描器按冒号加空格拆行，完整事件才更新 lastID。无编号消息保留上一个值。流结束或请求失败，普通模式等 1 秒再试。`-count` 按秒报告全体流的数量和事件增量，无变化就安静。`-nap 75s` 建连后先睡，醒来读到流尾便打印数量退出。选项均放在用户号前。

[09:20:48–09:23:00](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33648s) 原片在下章的点赞压力试验之后做故障演示，所以这里的编号突然变大。在独立 Compose 环境让 16726 再发一帖 2000003，2000 点赞后收到 17462。只停止该练习环境的 Redis，保持两个 API、worker 和 PostgreSQL 在运行。

```bash
docker compose stop redis
curl -i -X POST -H 'Authorization: Bearer seed-token-739' http://localhost:8080/posts/2000003/like
curl -sS -H 'Authorization: Bearer seed-token-16726' 'http://localhost:8080/notifications?limit=2'
docker compose start redis
```

先把帖子号换成自己刚发的编号。第二赞仍然返回 204，IP、用户两层限流各等约 250 ms 后回退到进程内，故这轮请求慢约半秒。等 worker 处理后再查列表。若太早读不到，先检查任务是否仍在等待。

![通知 17463 已经出现在作者列表](figures-murmur-12/m12-33717-stored.png)
[09:21:43–09:22:03](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33703s) 画面可读到 actor 为 user739、帖子 2000003、unread 为 true，字幕中一度出现的 749 与实际响应不符。

![同一行通知发布失败的告警](figures-murmur-12/m12-33729-warn.png)
[09:22:04–09:22:22](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33724s) worker 记录的是 17463 未能宣布。此时通知已经持久化，在线流仍然安静。

![恢复订阅后客户端带断点重新连接](figures-murmur-12/m12-33760-reconnect.png)
[09:22:22–09:22:54](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33742s) 先结束旧流，客户端带 17462 重连，connected 后才出现 17463。

Redis 失联时 HTTP 连接可以继续发心跳，客户端无法据此判断消息源是否健全。重订阅确认让 Hub 执行 Reset，客户端才有机会带断点查库。若只是某一次发布失败、订阅连接从未重建，Reset 未必发生，仍要用列表校准。

### 自测

断点是 12。数据库只回放 15。通道按顺序排着 15、无编号 post、16、16。按当前代码写出最终对外事件序列。若连接头填 `oops`，其他条件相同，又会怎样？

### 参考解答

先发历史 15，seen 变 15。缓冲的 15 被跳过，post 通过，两次 16 都通过。结果是 15、post、16、16。头无效时不回放，seen 为 0，通道的 15 也会通过，结果恰好相同，但第一条来源变了。把通道中的 15 去掉，两个试验的差异就显现出来。

### 本章小结

先把实时入口接上，再读持久记录，交接处按已补的上界去重。订阅恢复时主动关流有意义，前提是客户端知道自己的断点并愿意再来。

## 五、从快慢两台设备算到两千条长连接

### 慢端为何能读到远超 64 条

[09:17:37–09:19:09](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33457s) 讲师提到另一轮打开 nginx 缓冲的试验，代理曾替一个不读的客户端收下约 18 MB，应用感知不到它慢。即使关闭代理缓冲，内核仍能先接收一批。因此课堂把快端放在 8080 后，慢端直接连 8081，让同一轮负载更容易顶满缓冲。两条路径不同，适合观察慢端隔离，不能据此估算代理引入的净延迟。

在专用种子库中让用户 1 发一篇全新帖子，原片编号 2000002。前两行分开运行，等两个终端都已连上，再在第三个终端压测，按实际帖子号改最后两行。保持 worker 运行，压测结束后等队列排空。

```bash
./bin/listen -count 1
./bin/listen -count -nap 75s -url http://localhost:8081 1
make load S=likes POST=2000002 VUS=20
make likes P=2000002
```

![k6 的请求速率与耗时分位数](figures-murmur-12/m12-33556-load.png)
[09:19:09–09:19:24](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33549s) 20 个虚拟用户持续 20 秒，完成 17458 次，显示 872 请求每秒，p50 为 20.9 ms、p99 为 54.0 ms，错误率 0.00%。

`load/likes.js` 以迭代号轮换十万个身份。这里 20 是并发虚拟用户数，实际发出赞的账号远多于 20。按名义 20 秒粗算 `17458 / 20 = 872.9` 次每秒，与面板量级一致。响应时延只量到点赞请求返回，后面的通知还在排队。

![数据库中的点赞、已合并计数与待合并差值](figures-murmur-12/m12-33570-likes.png)
[09:19:24–09:19:39](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33564s) 三列是 17458、17458、0。待折叠增量为零只能说明计数已追平，还要单独看 worker 和客户端。

![正常读取的一端最终累计值](figures-murmur-12/m12-33587-fast.png)
[09:19:40–09:20:05](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33580s) 上一行累计 16890，本秒再到 567，得到 17457。

![75 秒没读数据的另一端醒来后看到的结尾](figures-murmur-12/m12-33621-nap.png)
[09:20:12–09:20:44](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33612s) 这条流在结束前共读到 7970 条，API 1 的报告显示 dropped 为 1。

用户 1 自己也在点赞者中，预期通知数就是 `17458 − 1 = 17457`。快端总数和预期相符，仅凭总数还不能排除一条重复与另一条漏发相抵。慢端先由上下游套接字缓冲接住许多字节，等写出受阻，Go 通道才开始积压直至满 64 条，再有投递才触发丢弃。两端相差 9487 条，不能简单拿这个差值去加通知 ID，其他用户与并发事务也会使用序列。

### 两千条流卡在 255，先看哪台机器

[09:23:00–09:24:22](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33780s) 老师运行 `./bin/listen -count $(seq 2000)`，各用户陆续连接，约每毫秒启动一个。客户端没到 2000，先看代理日志。

![代理记录连接槽不足](figures-murmur-12/m12-33816-connections.png)
[09:23:22–09:23:44](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33802s) 这一轮配置只有 512 个 worker 连接槽。一个流在代理上要同时占面向客户端和面向上游的两个连接。

若某个 nginx worker 有容量 C，另有 R 个连接槽被占或需保留，单按连接数估计可容纳 `floor((C − R) / 2)` 条此类流。512 个槽全给流也只有 256 条，停在 255 已经很接近。不能由 255 准确反推其他连接的具体用途。

[09:23:44–09:24:15](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33824s) `deploy/nginx.conf` 的 `events` 块改为 `worker_connections 8192`。在已经运行的课堂环境重载配置时用 `docker compose exec nginx nginx -s reload`。若直接取 ep12 终版启动，配置已经改好，无需故意降回 512。每个 worker 上 4000 条这样的流会占 8000 个槽，余 192 个给其他连接，还得满足系统文件描述符等限制。

![客户端继续重试后达到两千条](figures-murmur-12/m12-33862-recover.png)
[09:24:15–09:24:28](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33855s) 255、1179、2000 是三个时刻已打开的流数，右侧 events 都是零，适合估算空闲成本。

![第一台 API 的进程级资源记录](figures-murmur-12/m12-33889-heap.png)
[09:24:26–09:25:01](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33866s) 取 open 为 0 和 1001 的行，goroutines 分别为 11、2011，mb 分别为 7、42，dropped 一直是 1。

这里要除以第一台机器上的 1001 条，不能除以两台之和。`Report` 取 Go 进程的 `(HeapInuse + StackInuse) >> 20`，以整数 MiB 记录，另数整个进程的 goroutine。

- `(2011 − 11) / 1001 ≈ 1.998`，每条约两个 goroutine。课堂解释为处理函数和观察对端断开的配套工作。
- `(42 − 7) × 1024 / 1001 ≈ 35.8 KiB`。原声说约 35 KB，自动字幕的 45 与账面不合。线性外推一百万条约 34.1 GiB，仅用于理解数量级，未计内核套接字、代理、活动消息和峰值。

### 966 人收到同一条新帖要多久

[09:25:01–09:26:04](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33901s) 停掉前面的 2000 条连接。`Makefile` 新增 `followers`，从 follows 取指定作者的 follower_id 并排序。用 `./bin/listen -count $(make followers OF=115)` 给每个粉丝开流，等 966 条都连上才发 `widePost`。115 的粉丝数在默认阈值之下，worker 一个任务排进 966 次脚本调用和 966 次发布，共 1932 个管线命令。另有装载脚本及数据库查询。

![一个客户端汇总 966 条流看到的到达时间差](figures-murmur-12/m12-33952-spread.png)
[09:25:40–09:26:03](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33940s) 事件总数从 0 到 966，增量输出为 +966 in 53ms。

计数器用本统计段第一次和最后一次解析事件的时间相减。53 ms 衡量同一批在客户端散开的宽度，没有计入从按下发布键到第一个人收到的等待。若事件跨了两个统计段，要保留跨段时间戳才能计算全批首尾差。

### 自测

一台代理 worker 仍有 8192 个槽，其他连接需预留 640 个。希望再接 3800 条全新空闲流，原来没有 SSE。槽够吗？若都能接入且两台 API 平分，各自会多占约多少 Go 堆栈内存？

### 参考解答

可容纳 `(8192 − 640) / 2 = 3776` 条，尚差 24 条，也就是 48 个槽。假设先消除了这个限制，每台 1900 条，按观测增量约 `1900 × 35 / 1001 ≈ 66.4 MiB`。不要把预留的 640 当作 640 条双向代理流再乘二。

### 本章小结

三种实验各有自己的分母。快慢端比较的是同一用户的两条流，资源增量除以本机新增流数，扇出时间比较同一批的首尾。混用它们就会把吞吐、内存和延迟算错。


## 六、用回归试验划清保证范围

[09:26:04–09:27:39](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33964s) 上一集加了表，原有造数命令还试图只清旧表，外键关系让 PostgreSQL 拒绝执行。`cmd/seed/main.go` 现在一次列全 users、posts、follows、jobs、likes、like_deltas、notifications 并重置序列。修复可以清理哪些表，与是否应该清理自己的数据是两个决定。只做下面的小试验不需要运行 seed。

### 四个账号就能复现的故障

在第三章的空白实验环境中，跳过 seed。以 `POST /users` 配 `Content-Type: application/json` 和 `{"handle":"ann"}` 注册，另换 bob、cat、dan。各得到 201 和仅返回一次的 token。curl 里把种子身份换成各自 token，可通过 `read -rs TOKEN` 在对应终端输入，再用 `-H "Authorization: Bearer $TOKEN"`。这里的 A、B 是两台 API。保持请求串行，涉及后台任务时等上一条到达或队列清空再继续。下面给出注册与开流示例。逐条执行，注册只需一次，在打开流的 Bash 终端单独运行 read，输入对应的练习令牌并按回车。

```bash
curl -i -H 'Content-Type: application/json' -d '{"handle":"ann"}' http://localhost:8081/users
read -rs TOKEN
curl -iN -H "Authorization: Bearer $TOKEN" http://localhost:8081/live
```

在 bob 的另一个 Bash 终端用同样的 read 方式设置他的 TOKEN，先关注，再按表中顺序在 ann 发帖之后点赞。数字 1 要对应实际响应中的帖子号。

```bash
curl -i -X POST -H "Authorization: Bearer $TOKEN" http://localhost:8081/users/ann/follow
curl -i -X POST -H "Authorization: Bearer $TOKEN" http://localhost:8082/posts/1/like
```

下表是本机另做的实测。Go 1.27.4，PostgreSQL 16.2，Redis 8.12，原版 API 两个进程直连同一数据库和 Redis，另起一个原版 worker。测试助手的连接地址在临时副本中改成专用本地套接字。课堂 Compose 使用 PostgreSQL 17、Redis 8 和 nginx 1.30.7。上章的大规模 k6 与代理数字来自原片。

|操作|实际观察|这一步能判断什么|
|---|---|---|
|无令牌 GET /live，再让 bob 执行 POST /users/ann/follow|先 401，关注 204|未认证请求没有建立流|
|ann 在 A、B 各开一条，bob 在 B 开一条|均 200，首块是 connected，直连头含 text/event-stream、no-cache、X-Accel-Buffering 为 no|两台都已注册|
|ann 从 A 发 `{"body":"one"}`，bob 在 B 调 `POST /posts/1/like`|帖子 201，bob 收无编号 post 1，点赞 204，ann 两端均收到通知 1，actor 为 bob|路由按收件人，设备可以跨进程|
|关闭 ann 在 A 的流和 bob 的流，cat、dan 依次点赞帖子 1|ann 的 B 流收到 2、3，A 带 1 重连也依次收到 2、3|正常直播和按断点恢复给出相同数据|
|ann 发第二帖，队列空后 bob 带 0 重连，ann 再发第三帖|bob 首条业务事件是 post 3，`GET /feed?limit=3` 返回帖子 3、2、1|第二帖实际存在，补通知无法补 post|
|ann 查 `GET /notifications/unread`，等心跳再停止 A|未读仍为 3，收到 still here，A 此次约 5 ms 退出，流读到 EOF|看见推送没有改变已读水位，空闲处理函数能结束|
|保持 B，停实验 Redis，bob 点赞帖子 2|204，任务排空，表中新增 `(id,user_id,actor_id,post_id)=(4,1,2,2)`，worker 告警 id 4|数据库成功和发布失败可以同时发生|
|恢复 Redis，等 B 第二次记录正在监听|两个旧流读完剩余心跳后结束，ann 带 3 重连补到 bob 对帖子 2 的赞 4|补发内容来自通知表|

### 不靠睡眠猜什么时候准备好

![原片的六项实时包测试结果](figures-murmur-12/m12-34061-race.png)
[09:27:22–09:27:45](https://www.youtube.com/watch?v=FxtqnipBDFo&t=34042s) 六项均通过。可以先让测试等到确定的事件，再检查状态，避免依赖机器速度。

若只想验证本地通道与 HTTP 交接，不启数据库和 Redis，可在 ep12 根目录单独运行下面这组测试。需要允许临时 HTTP 服务监听本机回环端口。本机单独执行也通过了这五项。

```bash
go test -count=1 -race -v -run '^(TestDeliver|TestSlowStreamIsDropped|TestHubCrowd|TestStream|TestStreamCatchesUp)$' ./internal/live
```

加上真实 Redis 后，`internal/live/live_test.go` 的六道检查各拦住一种回归。

|测试|如何制造关键时刻|必须成立的条件|
|---|---|---|
|TestDeliver|用户 1 两条流，用户 2 一条|同人两条均收到 5，别人收不到，注销后再投不报错|
|TestSlowStreamIsDropped|每发一次只读快端，发 65 次|慢端读回 64 后结束，快端全收，剩 1 条，丢弃计数 1|
|TestHubCrowd|50 个 goroutine 各循环 100 次，向自己及相邻用户投递|等待全部退出后用户表为空，配合竞态检测|
|TestStream|真实 HTTP 测试服务器，收到 connected 才发送，取消请求后等处理函数离开|带号 like 和无号 post 逐行相符，包括空行，注销成功|
|TestStreamCatchesUp|查询回调中先把 7 放进通道|断点 5 后观测到 6、7、8|
|TestSubscribe|两 Hub 先挂旧流，等真实 Redis 的订阅确认让旧通道关闭后再注册|发布一次，两个新流都收到相同字段|

[09:27:39–09:28:40](https://www.youtube.com/watch?v=FxtqnipBDFo&t=34059s) 使用隔离的练习环境跑下面的命令。原版测试助手会清空 `murmur_test` 中的表和 Redis 的 1 号库，且 Pub/Sub 频道可能被同一实例的其他订阅者听到，先与手工演示分开。`make test` 用 `-race -p 1` 串行跑包，避免共享测试库被别的包抢先清理。

```bash
go test -count=1 -race -v ./internal/live
make test
go vet ./...
```

本机六项、全包串行竞态检查和 vet 均通过，实验进程已停止。课堂最后停止 worker 和两台 API，`make down` 停 Compose，提交前看到 14 个文件、715 行新增、16 行删除，与原版两集差异一致。提交主题是 SSE、每台服务器一份 Hub 和 Redis Pub/Sub。

### 自测

两条给同一人的通知分别取得编号 21 和 22。22 先提交并送达，客户端立刻掉线。21 后提交，客户端拿 22 回来，能靠 Since 补到 21 吗？若通知列表第一页大小为 1 怎么查？

### 参考解答

`id > 22` 无法选到 21。即使表中两条都在，重连也补不到它。等两笔都提交后，从通知列表最新页向下翻，第一页若是 22，按返回的下一页游标继续，核到 21 再对照本地已收集合。若有更新的行，需一直翻到覆盖疑似缺失区间。序列号分配与提交次序不同，单看最大值不能保证其前全部收齐。

### 本章小结

[09:28:40–09:30:03](https://www.youtube.com/watch?v=FxtqnipBDFo&t=34120s) 四个 worker 循环可以让较小编号晚提交。通知列表是校准依据。热门帖仍会生成大量逐条提醒，原版没有把它们合并。课堂也提醒，原生 EventSource 重连遇到 429 可能终止自动恢复，练习客户端则固定每秒再试。建立请求有限流，已打开流的并发总数仍缺少直接约束。日志只在变化时打印，还缺持续监测和告警。

## 总结与延伸

[09:30:03–09:31:15](https://www.youtube.com/watch?v=FxtqnipBDFo&t=34203s) 第五部分先把热门帖计数从点赞事务中拆成增量，再由 worker 每秒折叠。通知任务利用唯一键抵御重复运行，本集让每个客户端保持一条 GET，把结果主动送回。下一集转到请求、队列、Redis、连接池的指标，以及 Grafana 和性能剖析。理解这些数字前，先分清测的是请求结束、任务完成、流上到达还是用户已读。

### 综合应用

作者有 999 个粉丝。手机最后完整读到 30，电脑保持在线。Redis 中断期间有人点赞，通知 31 已入库且发布失败。Redis 恢复后手机带 30 重连，查询未返回时 32 已入队，查询结果也是 31、32。随后手机收到一条无编号的新帖提示。另一位同学说可以把这篇帖子的 80000 记成最新断点。请给出手机输出、电脑可能经历的变化、要查看的证据，并说明若作者再涨一名粉丝，下一次发帖会怎样。

### 参考解答

手机应先读 connected，接着 31、32，缓冲里的 32 被过滤，然后读到 post。断点仍为 32。若填 80000，下次查询会跳过后续大量真实通知。先查 worker 的 31 号告警和作者列表，再查两台 API 的订阅确认。电脑原有流也会因 Reset 收尾，即使它全程联网，仍要带它自己的最后完整编号重连。新帖提示只要求刷新 feed。粉丝达到 1000 后，这位作者下次发帖改走读时合并，他的粉丝仍能从 feed 读到内容，不能再以没收到 post 来断定服务异常。

### 按疑问回读

- [[#一、让一条 GET 活过一分钟，也能及时结束|为什么 15 秒心跳把一分钟的连接缩短了]]
- [[#二、一台服务器上有两块屏幕，另一台才知道发生了点赞|为什么每台 API 都要订阅，却不能给同一用户只建一条通道]]
- [[#三、把一条新帖和一条点赞沿相反方向送达|如何按原版请求区分两种事件]]
- [[#四、补读与实时交接时，怎样避开空档|什么时候重连、什么时候会重复]]
- [[#五、从快慢两台设备算到两千条长连接|为什么慢端有 7970 条，单机成本该除以多少]]
- [[#六、用回归试验划清保证范围|怎样用小实验验证故障，为什么仍需要列表]]


---

[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/逐集精讲/ep11-点赞计数与异步通知|← ep11 点赞计数与异步通知]]　·　[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/00-原版学习地图与进度#逐集进度|回到进度]]　·　[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/逐集精讲/ep13-指标、仪表盘与性能分析|ep13 指标、仪表盘与性能分析 →]]
