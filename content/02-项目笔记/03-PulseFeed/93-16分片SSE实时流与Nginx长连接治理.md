---
tags:
  - 学习/项目路线
  - 项目/PulseFeed
  - Go后端
  - SSE
  - Nginx
---

# 03-16 分片 SSE 实时流、慢连接背压熔断与 Nginx 长连接治理

[[02-项目实战笔记/PulseFeed/02-PulseFeed升级实战/00-升级版导读与实验记录|返回升级版导读]] · [[02-项目实战笔记/PulseFeed/02-PulseFeed升级实战/Part 5-推拉时间线-异步通知与只读Agent实现/02-热点点赞折叠与Outbox批量确认投递|上一篇：02-热点点赞折叠与Outbox批量确认投递]] · [[02-项目实战笔记/PulseFeed/02-PulseFeed升级实战/Part 5-推拉时间线-异步通知与只读Agent实现/04-零写权限AI选题Agent与全链路可观测|下一篇：04-零写权限AI选题Agent与全链路可观测]]

对应源码：`internal/live/hub.go`、`internal/live/pubsub.go`、`internal/live/stream.go`、`deploy/nginx.conf`、`web/src/lib/stream.ts`。

---

## 一、 为什么实时通知选 SSE（Server-Sent Events）而非 WebSocket？

在面试中对比技术选型，最忌讳“不管什么场景都无脑上 WebSocket”：
- **业务通信方向**：在 PulseFeed 中，发帖、点赞、标记已读全部是低频、幂等、天然契合 REST 状态码与限流中间件的标准 HTTP 请求；而实时通道**只需要服务端向客户端单向推送**两类轻量事件（`event: like` 通知与 `event: post` 新帖刷新提示）。
- **SSE 的四大工程优势**：
  1. **原生复用 HTTP 协议栈**：无需 `101 Switching Protocols` 协议升级，天然支持携带 `Authorization: Bearer <token>` 走同一套 `authed` 鉴权与限流中间件（WebSocket 浏览器原生 API 无法自定义 Header，往往还要额外设计一次性 Ticket）；
  2. **标准化断线重连游标**：HTTP 原生语义定义 `Last-Event-ID` 请求头与事件流 `id: <int64>` 行，重连补读协议极其清爽；
  3. **极简连接状态**：每条流就是一个阻塞的 HTTP Handler Goroutine + `http.ResponseController`，无需像 WebSocket 那样额外拆 `readPump / writePump` 双协程防并发写帧 panic。

---

## 二、 慢消费者背压主动熔断与 `Last-Event-ID` 零漏读衔接

### 1. 慢连接绝不能拖死广播协程（`internal/live/hub.go`）
假设某用户的手机切到后台或处于极差弱网，TCP 发送缓冲区写满导致服务端向该连接写数据阻塞：如果 `Hub.Deliver` 直接执行阻塞式 `c <- e`，**整个 API 实例的 Redis Pub/Sub 接收协程就会被这一个卡死客户端彻底堵死，连累本机成千上万其他正常在线用户收不到任何通知**！

看 `Hub.Deliver` 的非阻塞背压（Backpressure）设计：
```go
func (h *Hub) Deliver(user int64, e Event) {
    h.mu.Lock()
    defer h.mu.Unlock()
    for c := range h.streams[user] {
        select {
        case c <- e:
        default:
            close(c)
            delete(h.streams[user], c)
            h.dropped++
        }
    }
}
```
- 每个连接分配容量 `buffer = 64` 的有界通道（支持同一用户手机、电脑多标签页 `map[chan Event]bool` 同时在线）；
- 一旦某条连接积压满 64 条未读事件，`default` 分支**零等待立即 `close(c)` 将其从注册表摘除**，递增 Prometheus 指标 `pulsefeed_live_dropped_total`！该慢客户端恢复网络后会感知流断开，自动携带上次读到的 `Last-Event-ID` 重连从数据库补齐（可用 `./bin/listen -count -nap 60s 1` 现场演示验证）。

### 2. “先注册缓冲、后查库补读、再水位去重”防漏消息时序（`stream.go`）
断线重连携带 `Last-Event-ID: 5` 时，如果**先查数据库 `id > 5`、再调用 `Hub.Register`**，查库到注册那几毫秒内到达的新通知 `#7` 就会两头踏空永久漏推！
`Handler.Stream` 严格执行三步对齐：
1. **第 1 步先开内存接收槽**：`events := h.Hub.Register(user)`（此刻起新到达的 `#7` 会先进入 `events` 缓冲队列排队）；
2. **第 2 步查库补发离线历史**：调用 `notify.Since(ctx, user, 5)` 取出持久化通知 `[#6, #7]` 按序刷给客户端，并记录高水位 **`seen = 7`**；
3. **第 3 步实时循环水位过滤**：消费 `events` 缓冲通道时执行 `if e.ID != 0 && e.ID <= seen { continue }`——刚才在补读期间同时塞进缓冲区的重复 `#7` 被精准跳过，随后到达的 `#8` 正常下发，实现**不丢、不重、严格递增**（由 `TestStreamCatchesUp` 确定性并发注入验证）！
   *(注：`event: post` 新帖提示无持久化 `ID`（`ID == 0`），断线漏收后靠刷新 `GET /feed` 自然恢复。)*

---

## 三、 16 分片 Redis Pub/Sub 与重连一致性同步（`pubsub.go`）

1. **消除全服单通道无效反序列化**：
   - 将广播通道按 `uint64(user) % 16` 划分为 `pulsefeed:live:0` .. `pulsefeed:live:15`；
   - `Hub` 维护每个分片当前在本机打开的连接计数 `counts [16]int`（随 `Register / Unregister / Deliver 驱逐 / Reset` 同步增减）；
   - 当 `Hub.receive` 收到某分片消息时，先调 `h.listening(i)` 检查本机该分片是否有活跃流——**若本机该分片 `counts[i] == 0`，连 `json.Unmarshal` 都不执行直接丢弃**！
2. **重连收齐 16 个分片确认后单次 `Reset()` 驱逐旧流**：
   - 如果 Redis 曾发生闪断重连，断连期间客户端可能已经漏掉了消息。因此当 `go-redis` 自动重连重新建立订阅时，服务端必须主动断开之前的旧 SSE 连接，强迫客户端带着 `Last-Event-ID` 重连走一遍数据库补读！
   - **时序陷阱防护**：Redis 对 `SUBSCRIBE ch0 .. ch15` 会分 16 次返回 `*redis.Subscription`，且携带递增的当前已订阅总数 `got.Count`。代码严格判断 **`if got.Kind == "subscribe" && got.Count == 16 { h.Reset() }`**——只在全部 16 个分片都就绪的那一刻执行唯一一次 `Reset()`，绝不会因后到的分片确认误杀刚刚重连进来的新客户端！

---

## 四、 Nginx 上游 HTTP/1.1 Keepalive 激活与 SSE 独立反代（`deploy/nginx.conf`）

Nginx 反代 Go 服务最容易踩的两个线上大坑，在 `deploy/nginx.conf` 中均做了针对性治理：

1. **激活 `upstream keepalive 256` 长连接池**：
   - Nginx 的 `proxy_pass` 默认使用 **HTTP/1.0** 并自动发送 `Connection: close`，如果不显式覆盖，`upstream` 里写的 `keepalive 256` 会完全失效，压测时每秒几千次短连接瞬间耗尽内核 `TIME_WAIT` 临时端口！
   - 在 `:8080` 与 `:8088` 的所有反代 `location` 中显式声明 `proxy_http_version 1.1;` 与 `proxy_set_header Connection "";`，使空闲上游 TCP 连接真正放入每 Worker 256 个槽位的连接池高频复用。
2. **同级精确匹配 `location = /live` 与 `location = /api/live`**：
   - 不使用容易在增改 `proxy_set_header` 时丢失父级头部继承的嵌套 location，而是将 SSE 拆为独立同级精确匹配块：显式完整携带 `Host`、`X-Forwarded-For`、`X-Served-By`，关闭代理响应缓冲 `proxy_buffering off;`（配合应用层响应头 `X-Accel-Buffering: no` 双保险，确保每条事件帧零延迟直推浏览器），并将 `proxy_read_timeout` 放宽至 `3600s`（应用层每 `15s` 发送一次心跳注释 `: still here\n\n`，每次写入受 `ResponseController.SetWriteDeadline(10s)` 保护及时清理死连接）。

---

## 五、 读完自测

1. 为什么在 `cmd/api/main.go` 中给 `http.Server` 配了全局 `WriteTimeout: 10 * time.Second`，一条打开了几十分钟的 `GET /live` SSE 连接却不会在第 10 秒被掐断？
2. 如果在 `Hub.receive` 里一收到第 1 个分片的 `*redis.Subscription`（`got.Count == 1`）乃至每个分片确认都调一次 `h.Reset()`，在高并发客户端重连时会引发什么诡异 Bug？
3. 为什么 `metrics.HTTP.Wrap`（`internal/platform/metrics/http.go`）在统计完 `GET /live` 的请求次数后，看到 `Content-Type == "text/event-stream"` 就直接 `return`，不把它记入 `http_request_duration_seconds` 直方图？
