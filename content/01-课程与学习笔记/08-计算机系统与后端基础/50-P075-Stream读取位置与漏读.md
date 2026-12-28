# P075 · 消息还在 Stream 里，消费者怎么读漏了？

[黑马程序员 · 实战篇-28.Redis消息队列-Stream的单消费模式](https://www.bilibili.com/video/BV1cr4y1671t/?p=75) · [课程目录](课程目录.md)  
BV1cr4y1671t · 视频 00:14:15.366，音频 00:14:15.446 · 据原片画面与原声 · 图文修订 2026-12-28 · `figures/P075/`

消费者拿到 `k3 v3` 后去执行业务，生产者又写入 `k4 v4` 和 `k5 v5`。消费者回来继续阻塞读取，竟然一直等。要解释这个现象，先看每次读取把起点放在哪里。

## 一条记录长什么样

**课堂命令** · [00:02:05–00:02:25](https://www.bilibili.com/video/BV1cr4y1671t/?p=75&t=125)、[00:03:08–00:04:45](https://www.bilibili.com/video/BV1cr4y1671t/?p=75&t=188)　Redis 5.0 引入 Stream。`XADD s1 * k1 v1` 向流 `s1` 追加一条记录。`*` 让 Redis 生成递增的消息 ID，通常由毫秒时间戳和同毫秒内的序号组成。`k1 v1` 是这条记录的一对字段和值，还可以继续加字段。

![s1 的第一条记录分为 ID 与字段值](figures/P075/entry.svg)
[00:04:10–00:04:45](https://www.bilibili.com/video/BV1cr4y1671t/?p=75&t=250) · 据课堂原例重绘。沿 [00:08:25–00:08:39](https://www.bilibili.com/video/BV1cr4y1671t/?p=75&t=505) 的回执由外向内找到 `s1`、`1646339018049-0`、`k1 v1`。这里的 0 只属于 ID，和读取起点 0 用途不同。

**推演**　假设同一毫秒内服务器又生成下一个序号 1，两个 ID 的前半段相同。只保存时间戳会丢掉序号位置，因此续读要保存整个 ID。

默认流不存在就创建。加 `NOMKSTREAM` 可阻止自动创建。若用 `MAXLEN` 控制长度，老记录可能被裁掉。因此能回读的前提是那条消息还在流中。

**课堂读法** · [00:06:15–00:06:38](https://www.bilibili.com/video/BV1cr4y1671t/?p=75&t=375)、[00:07:27–00:08:39](https://www.bilibili.com/video/BV1cr4y1671t/?p=75&t=447)　`XREAD COUNT 1 STREAMS s1 0` 最多读一条，返回流名、消息 ID、字段和值。读完不删除，另一位读者从 0 开始仍能看到同一条。这里的“单消费”指每个读者自己决定从哪里读。

| 起点 | 当次请求会读什么 |
| --- | --- |
| `0` | 从仍保留的第一条开始 |
| 具体 ID | 只取严格大于它的记录 |
| `$` | 先定位到发出本次请求时的流尾，只等此后新增的记录 |

## 为什么每次都用美元符号会漏读

**课堂循环** · [00:10:47–00:11:19](https://www.bilibili.com/video/BV1cr4y1671t/?p=75&t=647)、[00:12:16–00:13:12](https://www.bilibili.com/video/BV1cr4y1671t/?p=75&t=736)　Java 风格伪代码反复调用 `XREAD COUNT 1 BLOCK 2000 STREAMS users $`，超时就继续，有消息就处理。`BLOCK` 的单位是毫秒，画面中的 2000 是 2 秒。`BLOCK 0` 表示一直等。原片说“读最新”，要特别留意时间边界。再次调用时，处理期间到来的两条记录已位于新的起点之前或起点上。

![消费者忙于 k3 时 k4 和 k5 入流，下一次美元符号指向 5-0](figures/P075/moving-tail.svg)
[00:12:16–00:13:12](https://www.bilibili.com/video/BV1cr4y1671t/?p=75&t=736) · 据课堂循环 [00:10:47–00:11:19](https://www.bilibili.com/video/BV1cr4y1671t/?p=75&t=647) 与 k3 示例重绘，短 ID 取自实测。沿蓝色处理条走到最右端，再向上读指针的起点。

如果这次等待期间出现 `6-0`，消费者反而会很快拿到新消息。这时服务看似正常，却仍跨过了两条旧记录。把阻塞等待从 2 秒改长不能修复起点选择。

**隔离实测**　仅在新建空目录用 `redis-server --port 0 --unixsocket ./db.sock --unixsocketperm 700 --save "" --appendonly no --dir .` 启动 Redis 8.12.0，另开终端从同目录用 `redis-cli -s ./db.sock` 操作，结束在该连接执行 `SHUTDOWN NOSAVE`。 用简短递增 ID 代替自动生成的长数字。

```redis
XADD s1 3-0 k3 v3
XREAD COUNT 1 STREAMS s1 0
XADD s1 4-0 k4 v4
XADD s1 5-0 k5 v5
XREAD COUNT 1 BLOCK 100 STREAMS s1 $
XREAD COUNT 1 STREAMS s1 3-0
XREAD COUNT 1 STREAMS s1 4-0
XLEN s1
```

读到 `3-0` 后写入两条，`$` 已指向 `5-0`，等待超时得到 `(nil)`。用 `3-0` 续读得到 `4-0`，再用 `4-0` 得到 `5-0`。最后长度仍为 3。和 [Pub/Sub 掉线](P074-发布订阅与掉线丢消息.md)相比，这次可以用旧位置补读。

![三次按 ID 续读的选中记录](figures/P075/catchup.svg)
[00:12:40–00:13:08](https://www.bilibili.com/video/BV1cr4y1671t/?p=75&t=760) · 补充示意。按 [00:07:27–00:07:44](https://www.bilibili.com/video/BV1cr4y1671t/?p=75&t=447) 的起点规则，每行只看严格位于起点之后的第一条。灰色记录留在流中，绿色只是本次选中。

把游标提交放在处理之前，进程可能在保存 `4-0` 后、处理 k4 前退出，重启就直接读 k5。放在处理之后会把这类遗漏变为可识别的重复，前提是历史仍保留。

**补充推演**　从头处理就以 0 起步，每条处理成功后再保存该 ID，超时沿用原位置。需要重启续读时，将位置保存在进程外。若写完业务、尚未保存位置就崩溃，恢复后可能再次处理同一条，因此业务仍要能识别重复请求。
