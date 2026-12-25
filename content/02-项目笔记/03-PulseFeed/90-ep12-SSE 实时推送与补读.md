---
tags: [项目/Murmur, Go后端, 视频精讲]
---
# ep12 · SSE 实时推送与补读

[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/00-原版学习地图与进度|原版学习地图]] · [[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/01-Go热身与跟练任务#D10 点赞折叠与 SSE 实时推送|D10 练习]] · [官网第 13 节](https://www.fiston.dev/learn/go-system-design-build-a-social-network-backend/live-updates) · [集末代码 fea0aec](https://github.com/xiaoxiaoniu1/Murmur-Original/tree/ep12) · [对照上集](https://github.com/xiaoxiaoniu1/Murmur-Original/compare/ep11...ep12) · [先读 `internal/live/stream.go`](https://github.com/xiaoxiaoniu1/Murmur-Original/blob/ep12/internal/live/stream.go)

> [!abstract] [播放本集](https://www.youtube.com/watch?v=FxtqnipBDFo&t=31092s)　08:38:12 – 09:31:15　·　53 分 03 秒
> [08:38:12 实时事件](https://www.youtube.com/watch?v=FxtqnipBDFo&t=31092s) · [08:40:56 建立事件流](https://www.youtube.com/watch?v=FxtqnipBDFo&t=31256s) · [08:51:28 每台服务器的 Hub](https://www.youtube.com/watch?v=FxtqnipBDFo&t=31888s) · [08:59:06 跨实例发布订阅](https://www.youtube.com/watch?v=FxtqnipBDFo&t=32346s) · [09:23:03 大量长连接](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33783s)

你在电脑上写论文，手机也开着自己的主页。朋友点了赞，电脑右上角马上出现提示，刚从地铁里出来的手机晚了一会儿才收到。想让这两个画面都成立，需要解决三件事。连接空闲时要能保持，在线时要能找到你，离线时要知道从哪里接着读。

> [!note] 给断线窗口画两条边界
> 客户端最后见到事件 40。建立新连接时先注册实时通道，再查询 40 之后的持久记录。这样两条路径会有重叠，服务端用已补发的位置过滤重复。
>
> [原课 09:12:30](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33150s) · [`internal/live/stream.go` 第 33–44 行](https://github.com/xiaoxiaoniu1/Murmur-Original/blob/fea0aec5e60795b37018dabaae63bd43554fa62f/internal/live/stream.go#L33-L44)

## 为什么一次 GET 可以收到很多次消息

[8:40:18](https://www.youtube.com/watch?v=FxtqnipBDFo&t=31218s) 展示了服务器发送事件（SSE）的格式。以前的接口发完一份 JSON 就返回，`GET /live` 则保持 HTTP 响应打开，每发生一件事就往同一个响应里多写几行。点赞仍然走原来的 `POST`，这里的通信方向是服务器发给客户端。

![[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/attachments/ep12-sse.jpg|720]]

*[08:40:38–08:40:52](https://www.youtube.com/watch?v=FxtqnipBDFo&t=31238s) · 这条课堂示例中，客户端重连要带上通知编号 7。下方以冒号开头的是心跳，收到它不改变最后一条通知的编号。*

下面按 `internal/live/live_test.go` 中的 `TestStream` 还原两条消息。留意空行的位置。

```text
id: 5
event: like
data: {"actor":"bob","post_id":7}

event: post
data: {"post_id":7}

```

`id: 5` 是作者收到的通知编号，正文里的 `post_id: 7` 是被赞的帖子。空行结束一条事件。第二条只提示有新帖，没有通知编号，客户端要保留上一次的 5。以冒号开头的行是注释，适合发送心跳。

`internal/live/stream.go` 的 `(*Handler).Stream` 先声明 `Content-Type: text/event-stream`，并用 `X-Accel-Buffering: no` 告诉 Nginx 及时转发。每次发送调用下面的局部函数。

```go
send := func(text string) error {
    rc.SetWriteDeadline(time.Now().Add(wait))
    fmt.Fprint(w, text)
    return rc.Flush()
}
```

`send` 可以直接使用外层函数里的 `w` 和 `rc`，这就是闭包。`w` 是本次 HTTP 响应的写入端，`rc` 是控制它的 `ResponseController`。`Flush` 让已经写下的内容尽快离开服务端缓冲区。写期限按每次发送重新设为当前时刻之后 10 秒，避免客户端一直不读时占着写操作。

[8:45:27](https://www.youtube.com/watch?v=FxtqnipBDFo&t=31527s) 的连接先被代理因长时间安静而关闭。加了每 15 秒一次的心跳后，原有服务器写超时又让第一次心跳失败。两个时限要分别理解，15 秒决定何时主动发一行，10 秒约束这次写允许花多久。客户端挂断和服务停机也都要能退出循环，所以 `select` 还监听请求取消和 `h.Done`。

## 点赞落在另一台 API，作者的连接在哪里

跟着 [8:59:12](https://www.youtube.com/watch?v=FxtqnipBDFo&t=32352s) 画一条路径。假设你的电脑连接 API 甲，朋友的点赞请求却被分给 API 乙。

1. 乙把点赞、增量和任务提交到数据库。真正生成通知的是 Worker。
2. `internal/notify/notify.go` 的 `RunLike` 插入通知后，拿到通知 ID 和收件人，给 Redis 发布操作 250 毫秒预算。若发布失败，记录警告，已保存的通知依旧存在。
3. `internal/live/pubsub.go` 的 `Subscribe` 让每台 API 订阅同一个 `live` 频道。收到消息后，按收件人调用本机 `Hub.Deliver`。
4. 甲的 Hub 找到你的电脑连接。若手机也连在甲，就给两条连接各发一份。乙没有你的连接，遍历结果为空。

![[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/attachments/ep12-pubsub.jpg|720]]

*[08:59:41–08:59:55](https://www.youtube.com/watch?v=FxtqnipBDFo&t=32381s) · 从左下沿编号追到左上。API 2 接到点赞，Worker 写通知并发布消息，只有持有作者连接的 API 1 能把这条消息推给作者。*

Redis 负责跨进程通知，Go 的 channel 负责把同一进程内的消息交给具体连接。每个浏览器无需单独连 Redis。看 `internal/live/hub.go`，`map[int64]map[chan Event]bool` 的外层用用户 ID 找人，内层把每条连接的 channel 当作一个集合成员。

## 慢手机为什么不能拖住电脑

`(*Hub).Deliver` 在遍历连接时持有锁。若直接往已满的 channel 发送，其他人连注册和注销都可能跟着等。这里用了一段带 `default` 的选择语句。

```go
select {
case c <- e:
default:
    close(c)
    delete(h.streams[user], c)
    h.dropped++
}
```

`c <- e` 是把事件送进通道。可以立刻写入就发送，否则执行 `default`。每条连接的缓冲容量是 64。手机一条都没读时，第 65 条会让 Hub 关闭并移除这条通道，电脑若一直及时读取就能收到全部 65 条。关闭通道后，原先缓冲的 64 条仍可被读出。

连接还会消耗代理资源。[9:23:29](https://www.youtube.com/watch?v=FxtqnipBDFo&t=33809s) 的演示中，Nginx 的 512 个连接名额只能撑住约 255 条流，因为每条流同时占用客户端侧和 API 侧连接。提高 `worker_connections` 后，讲师才在那次实验里建立了 2000 条流。

**自测**　作者同时开手机和电脑，手机接收很慢。如何确认它没堵住电脑？

> [!success]- 参考解答
> 让手机停止读取，连续发带编号的事件，记录电脑收到事件的时间，再检查手机侧是否断开或漏收。只观察一个窗口无法测出连接之间的相互影响。

## 断线补读为什么先注册再查询

手机最后收到 5，带着 `Last-Event-ID: 5` 重新连接。若先查数据库，再登记在线连接，中间新来的通知就可能落入空档。原版先向 Hub 注册，再调用 `internal/notify/notify.go` 的 `Since`，按 ID 升序补发大于 5 的通知。

假设数据库返回 6、7，实时缓冲里恰好也有 7，接着又来 8。`Stream` 记住补发到的最大编号 7，跳过缓冲里重复的 7，手机依次读到 6、7、8。Redis 重新订阅时，`Hub.Reset` 还会关闭旧通道，让支持重连的客户端重新补读。使用 Bearer 凭证的网页后续会用 `fetch` 自己处理请求头和重连。

> [!warning] 编号顺序与事务提交顺序有时不同
> [9:29:32](https://www.youtube.com/watch?v=FxtqnipBDFo&t=34172s) 提到，若任务先拿到 6 却比 7 更晚提交，手机收到 7 后恰好掉线，用「大于 7」补读仍可能错过 6。核对历史要查通知列表。没有编号的新帖提示也不靠这条路径补发，刷首页才能获得实际帖子。

### 用一个具体输入验证

**补充推演**　41 在注册前发生，42 在注册后、查询完成前发生。假设查询看到 41 和 42，先补发两条再读通道，通道里的 42 应跳过。若先查再注册，落在两步之间的一条事件反而可能两边都没有。

## 动手让快慢两条连接同时收消息

在 `ep12` 根目录执行。这三项只用本地通道和临时 HTTP 服务，不需要启动 Redis。

```bash
go test -race -count=1 -v ./internal/live -run '^(TestSlowStreamIsDropped|TestStream|TestStreamCatchesUp)$'
```

先读 `TestStreamCatchesUp` 里模拟历史查询的函数，它在返回 6、7 之前故意实时投递一次 7。预期收到的编号串是 `6 7 8`。再找出慢连接测试中哪一行保证快连接每轮都被读走。

> [!question]- 自测｜客户端收到了通知 7，是否应该自动把未读数清零？
> `Last-Event-ID` 记录传输进度，上一集的 `seen_notification` 记录用户看到哪里。手机后台收到消息并不表明用户已经打开通知列表。两处进度要分别维护。

下一集把这些现象变成能持续观察的数字。先想想，HTTP 请求耗时图上，一条正常保持半小时的连接该放在哪里。

## 自测与解析

没有持久编号的即时提示，能获得同样的恢复保证吗？

> [!success]- 参考解答
> 不能。位置只能覆盖可按编号查回的记录。提示丢失时需要用一次权威列表读取恢复状态。还要检查历史保留期限和补读条数是否足够。


---

[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/逐集精讲/ep11-点赞计数与异步通知|← ep11 点赞计数与异步通知]]　·　[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/00-原版学习地图与进度#逐集进度|回到进度]]　·　[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/逐集精讲/ep13-指标、仪表盘与性能分析|ep13 指标、仪表盘与性能分析 →]]
