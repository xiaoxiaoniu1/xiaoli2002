---
tags:
  - 学习/项目路线
  - 项目/PulseFeed
  - Go后端
---

# PulseFeed 第一部分 · 跟着 YouTube 原视频逐集学 Go 核心后端

[[02-项目实战笔记/PulseFeed/00-学习路线与进度|返回 PulseFeed 总导读（第二部分 Part 0–7）]] · [[00-学习路线与求职/后端学习/02-Go后端文档与AI路线|GoClub 视频顺序与 GoGuide 章节]] · [[#Stage1跟练打卡表|第一部分打卡表]]

[项目原视频（YouTube）](https://www.youtube.com/watch?v=FxtqnipBDFo) · [官网章节目录](https://www.fiston.dev/courses/go-system-design-build-a-social-network-backend) · [本地分集课程仓](~/Developer/courses/Murmur-Original)

> [!IMPORTANT] 两部分学习分工（仅作个人学习阶梯，不混入简历与面试）
> - **第一部分（本页 · 零基础跟视频筑基）**：在独立的本地课程仓 `~/Developer/courses/Murmur-Original`（已拉取完整 `ep01–ep26` 分支）中，通过 `git switch ep01` 与 `git diff ep01..ep02` 配合小单测跟学**核心后端 `ep01–ep12`（`D01–D10`）** 与**压测/主从 `ep13–16`（`D11–D12`）**。**`ep19–25` 纯前端页面切勿逐行手敲**，按 `D14` 跑通观察请求即可。
> - **第二部分（正式项目主场）**：第一部分摸清后端骨架后，切入正式仓库 `~/Developer/PulseFeed`，按 [[02-项目实战笔记/PulseFeed/00-学习路线与进度#全套笔记目录（Part 0 – Part 7）|Part 0 – Part 7]] 系统学习完整的生产级代码。**简历与面试直接讲解最终形态的 `PulseFeed`，无需提及第一部分的跟课过程。**

官网有一节 [Intro](https://www.fiston.dev/learn/go-system-design-build-a-social-network-backend/intro)，因此官网第 2 节对应 `ep01`。每个 `ep` 分支都是该集结束时的完整可运行状态。

## 七张图怎么跟着项目用

| 已有原图                                                                              | 建议打开的内容                                                                           | 学到哪就动手                                                                                                                                                                                      |
| --------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [[00-学习路线与求职/后端学习/attachments/Pasted image 20261201100120.png\|图 1 · 后端技术栈]]      | Go、Gin、GORM、MySQL、Redis                                                           | `D01` 学 Go，`D03` 写 SQL，`D06` 学 Redis；进入第二部分再看 [[02-项目实战笔记/PulseFeed/Part 4-认证限流与内容发布实现/01-分布式会话鉴权与多级限流\|Gin 网关鉴权]] 与 [[02-项目实战笔记/PulseFeed/Part 4-认证限流与内容发布实现/02-草稿乐观锁与幂等确认发布\|GORM 草稿乐观锁]] |
| [[00-学习路线与求职/后端学习/attachments/Pasted image 20261201100127.png\|图 2 · 部署与中间件]]     | Docker、Nginx、队列                                                                   | `D03` 只用数据库容器，`D11–D12` 看代理与多实例；第二部分学 [[02-项目实战笔记/PulseFeed/Part 5-推拉时间线-异步通知与只读Agent实现/02-热点点赞折叠与Outbox批量确认投递\|Outbox + RabbitMQ 仲裁队列]]                                                    |
| [[00-学习路线与求职/后端学习/attachments/Pasted image 20261201100133.png\|图 3 · 调试与压测]]      | Git、Postman/curl、k6                                                               | `D03` 用 `git diff` 看每集增量，`curl` 重放请求；`D05` 学会读 `k6` 压测脚本与 PostgreSQL 执行计划                                                                                                                   |
| [[00-学习路线与求职/后端学习/attachments/Pasted image 20261201100236.png\|图 4 · Go 与 Web]]   | [[00-学习路线与求职/后端学习/02-Go后端文档与AI路线#Go 基础与测试\|刘丹冰 · 语法与并发]]                          | `D01–D02` 用帖子练函数、切片、`map` 和方法，`D08` 用 Worker 练并发（刘丹冰课末 IM 与七米 TodoList 直接跳过）                                                                                                                |
| [[00-学习路线与求职/后端学习/attachments/Pasted image 20261201100250.png\|图 5 · Gin 与数据库]]   | [[00-学习路线与求职/后端学习/02-Go后端文档与AI路线#Gin 与 GORM\|七米 · Gin 与 GORM]]                    | `D03` 先看标准库 `net/http` 请求流，第二部分在 [[02-项目实战笔记/PulseFeed/Part 4-认证限流与内容发布实现/01-分布式会话鉴权与多级限流\|Part 4]] 对照 Gin 路由中间件                                                                            |
| [[00-学习路线与求职/后端学习/attachments/Pasted image 20261201100309.png\|图 6 · SQL 与动手顺序]]  | [[00-学习路线与求职/后端学习/02-Go后端文档与AI路线#MySQL 与 Web 实战\|GeekHour · MySQL]]               | `D03–D05` 先用 PostgreSQL 跑通建表、关联与游标翻页，第二部分看 [[02-项目实战笔记/PulseFeed/Part 3-整体架构设计/02-数据库Schema与双库索引设计\|PG 17 vs MySQL 8.4 双库索引对照]]                                                             |
| [[00-学习路线与求职/后端学习/attachments/Pasted image 20261201100325.png\|图 7 · Redis 与 MQ]] | [[00-学习路线与求职/后端学习/02-Go后端文档与AI路线#Redis 与消息队列\|GeekHour · Redis 与枫枫知道 · RabbitMQ]] | `D06` 学有序集合 `ZSET`，`D09–D10` 看令牌桶限流与 Pub/Sub，第二部分深入 [[02-项目实战笔记/PulseFeed/Part 5-推拉时间线-异步通知与只读Agent实现/02-热点点赞折叠与Outbox批量确认投递\|RabbitMQ 批量确认与幂等消费]]                                          |

## 本地课程仓快捷切分支命令

原版分集仓库已为你克隆在 `~/Developer/courses/Murmur-Original`（保持 `~/Developer/PulseFeed` 干净不动）。跟视频学习时直接切分支对比每集增量即可：

```bash
cd ~/Developer/courses/Murmur-Original
git branch -a                           # 查看 ep01 ~ ep26 全部分支
git switch ep01                         # 切到第 1 集代码
git diff --stat origin/ep01..origin/ep02 # 查看第 2 集相比第 1 集改了哪些文件
git diff origin/ep01..origin/ep02        # 逐行对照第 2 集新增的关注与 Feed SQL
```

**`D01` 和 `D02` 只需本机 `go` 命令**；从 `D03` 开始确认 Docker Desktop 已启动（`docker compose version && docker info`）。注意：若同时启动过 `PulseFeed` 容器，先在原目录确认端口不冲突再 `make up`。

## D01 一条中文帖子有多长

**先猜。** 规则沿用 `ep01` 的发帖校验（`internal/posts/posts.go`）：一条帖子允许 1 到 280 个 Unicode 码点。280 个英文 `a` 可以发，280 个汉字「读」能否发？如果直接用 `len(body)`，结果会怎样？

**先看。** [[00-学习路线与求职/后端学习/02-Go后端文档与AI路线#Go 基础与测试|刘丹冰 P4–7]] 讲变量和函数。对照本地 [GoGuide](file://~/Developer/courses/interview-guides/GoGuide/README.md) 的函数、循环与字符串章节，读懂输入、期望值和表驱动测试循环后即可运行。

**先跑错误版本。** 在任意临时练习目录新建 `body_test.go`：

```go
package post

import (
    "strings"
    "testing"
)

func validBody(body string) bool {
    n := len(body)
    return n >= 1 && n <= 280
}

func TestValidBody(t *testing.T) {
    cases := []struct {
        name string
        body string
        want bool
    }{
        {"empty", "", false},
        {"one", "读", true},
        {"ascii280", strings.Repeat("a", 280), true},
        {"chinese280", strings.Repeat("读", 280), true},
        {"chinese281", strings.Repeat("读", 281), false},
    }
    for _, c := range cases {
        if got := validBody(c.body); got != c.want {
            t.Errorf("%s got %t, want %t", c.name, got, c.want)
        }
    }
}
```

运行 `go test -v body_test.go`。预期只有 `chinese280` 这一行失败。先给测试再加一个 281 个 ASCII 字母的用例，理解它在错误版本中为何也能通过。

> [!hint]- 想过以后再看修复
> 在 `import` 括号内加 `"unicode/utf8"`，把 `n := len(body)` 改成 `n := utf8.RuneCountInString(body)`。一个「读」占 3 个 UTF-8 字节，280 个占 840 字节；`len` 在 Go 字符串上返回的是**字节数**而非 Unicode 码点数（`rune`）。

**过关。** 合上参考，独立重写校验和一个失败用例，说明为什么纯空格能过原校验；若业务要拒绝纯空白字符（`strings.TrimSpace`），应先补测试再改逻辑。[[#Stage1跟练打卡表|打卡记录]]

## D02 在内存中整理帖子

**先看。** [[00-学习路线与求职/后端学习/02-Go后端文档与AI路线#Go 基础与测试|刘丹冰 P10–21]]，对照 `GoGuide` 核对切片、`map`、结构体与方法接收者。

**练两件小事。** 定义含 `ID`、作者和正文的 `Post` 结构体。给定按时间倒序的 ID 列表 `[9,7,7,4]`，用 `map[int64]bool` 记录已见 ID，按输入顺序追加到新 `slice`，期望输出 `[9,7,4]` 且原输入不变。再给 `Post` 写一个修改正文的方法（复用 `D01` 校验），坏输入返回 `error` 并保留原文，分别对比**值接收者**与**指针接收者**的效果。

**过关。** 解释为什么不能直接 `for k := range map` 生成时间线（Go `map` 遍历顺序随机），以及为什么复制 `slice` 头后修改底层数组元素有时会影响原切片。对照 `Murmur-Original` 中 `internal/timeline/timeline.go` 的 `merge` 函数看双路有序归并写法。[[#Stage1跟练打卡表|打卡记录]]

## D03 注册与发帖

[ep01 用户与帖子](https://www.fiston.dev/learn/go-system-design-build-a-social-network-backend/a-social-network-in-one-sitting) · 本地切分支 `git switch ep01` · [[00-学习路线与求职/后端学习/02-Go后端文档与AI路线#Gin 与 GORM|七米 · JSON、路由和中间件]] · [[01-课程与知识笔记/CS/后端面试/06-计算机网络#4. 401、403、404 应怎样理解？|HTTP 状态码]]

**请求怎么走。** 在 `~/Developer/courses/Murmur-Original`（`ep01` 分支）依次打开 `cmd/api/main.go` → `internal/users/users.go` → `internal/posts/posts.go`。圈出 `Handler` 结构体持有的依赖、`defer` 释放的资源、以及 `r.Context()` 向下传递的用户身份与取消信号。用自己的话解释为什么 `u.Auth(p.Create)` 可以把一个方法包装成新的 `http.HandlerFunc`。

**动手。** 在 `ep01` 启动依赖并运行 API（默认 `http://localhost:8081`），用 `curl` 依次验证：

| 请求 | 输入 | 预期 |
| --- | --- | --- |
| `POST /users` | `{"handle":"reader_a"}`，再建 `writer_b` | 各返回 `201`，拿到 `id` 和 `token`；重复注册同名返回 `409` |
| `POST /posts` | `{"body":"第一条"}`，不带 `Authorization` 头 | 返回 `401`，数据库无新帖 |
| `POST /posts` | 带 `Authorization: Bearer <B 的 token>`，分别传空正文与合法正文 | 空正文 `400`，合法正文 `201`，作者为 B |
| `GET /users/writer_b/posts` | 查询 B 的帖子列表 | 返回 `200`，核对上一步返回的帖子 ID |

**过关。** 用 `net/http/httptest` 给合法 JSON、坏 JSON、280 与 281 个汉字补一组接口测试，说清业务层拿到的作者 ID 是从哪一步注入 `Context` 的。[[#Stage1跟练打卡表|打卡记录]]

## D04 关注和翻页

[ep02 关注与首页](https://www.fiston.dev/learn/go-system-design-build-a-social-network-backend/follows-and-the-home-feed) · 本地 `git diff ep01..ep02` 并 `git switch ep02` · [[01-课程与知识笔记/CS/后端面试/04-MySQL与SQL#1. 索引为什么能加快查询？所有查询都该建索引吗？|索引基础]]

**先在纸上算。** A 关注 B，B 的三条帖子 ID 为 `9, 7, 4`。A 请求 `GET /feed?limit=2` 返回 `9, 7`，下一页游标 `cursor=7`。此时 B 新发一条 `11`，A 带着 `cursor=7` 翻下一页只拿 `4`（不会因为新帖插入而把 `7` 挤到第二页重复出现！）。为什么 `OFFSET` 分页在这里会重帖，而基于递增 ID 的游标分页（`WHERE p.id < $cursor ORDER BY p.id DESC LIMIT $limit + 1`）不会？

**动手。** 跟读 `ep02` 的 `internal/users/follow.go` 与 `internal/feed/feed.go`。验证重复 `POST /users/writer_b/follow` 的幂等性（`ON CONFLICT DO NOTHING`）、自己关注自己的拦截、非法 `cursor` 参数处理，以及为什么 SQL 要查 `limit + 1` 条却只给前端返回 `limit` 条。[[#Stage1跟练打卡表|打卡记录]]

## D05 给 SQL Feed 建基线

[ep03 第一次压测](https://www.fiston.dev/learn/go-system-design-build-a-social-network-backend/the-first-wall) · 本地 `git switch ep03` · [[01-课程与知识笔记/CS/后端面试/04-MySQL与SQL#6. 慢查询先怎么排查？|慢查询排查]]

**先读输入。** 查看 `ep03` 新增的 `cmd/seed` 与 `load/` 压测脚本。

> [!warning] 仅在练习容器库执行 `seed`
> `cmd/seed` 会 `TRUNCATE` 清空业务表并灌入测试数据，运行前务必确认连接串指向练习容器的 PostgreSQL。

**实测。** 分别取一个“只关注几个人”和一个“关注几百人”的账号，用 `EXPLAIN (ANALYZE, BUFFERS)` 查看 `GET /feed` 关联查询的执行计划，记录扫描行数、索引命中与排序开销，理解为什么纯拉模式（Pull SQL）在关注列表变长、高并发刷首页时会撞上第一道性能墙。[[#Stage1跟练打卡表|打卡记录]]

## D06 普通作者与大账号（推拉结合）

[ep04 Redis 时间线](https://www.fiston.dev/learn/go-system-design-build-a-social-network-backend/timelines-in-redis) / [ep05 大账号问题](https://www.fiston.dev/learn/go-system-design-build-a-social-network-backend/the-celebrity-problem) · 本地 `git switch ep05` · [[01-课程与知识笔记/CS/后端面试/05-Redis与缓存#8. ZSet 为什么适合排行榜？|Redis ZSet]] · [[01-课程与知识笔记/CS/后端面试/05-Redis与缓存#9. 热 key 和大 key 分别会带来什么问题？|热 Key 与大 Key]]

**先想代价。** 普通作者发帖时直接把帖子 ID 推入粉丝的 Redis `ZSET`（写扩散 / Fan-out on Write），读者刷首页直接读缓存；但如果一个百万粉大 V 发帖也全量写扩散，一次发帖就要写百万次 Redis！`ep05` 改为：**普通作者推入粉丝 `ZSET`，高粉大账号不推，等读者刷首页时再从数据库拉取大账号新帖并在内存 `merge` 归并**。

**动手。** 跟读 `internal/timeline/timeline.go` 的 `Push`、`Page`、`merge`、`build`。找出 `ZSET` 的 `member`、`score`、空时间线哨兵标记与 TTL 过期逻辑，分别测试：缓存未命中回源重建、重复推送幂等、取关后缓存清理、以及 Redis 断连时的表现。（学到第二部分时，再对照 [[02-项目实战笔记/PulseFeed/Part 5-推拉时间线-异步通知与只读Agent实现/01-推拉结合Timeline与二级水合缓存|Part 5-01]] 看 `PulseFeed` 如何用 `feed_revision` + Redis Cluster 同槽双键 Lua 彻底解决并发重建脏回填。）[[#Stage1跟练打卡表|打卡记录]]

## D07 发帖后谁负责异步分发

[ep06 PG 任务队列](https://www.fiston.dev/learn/go-system-design-build-a-social-network-backend/a-job-queue-on-postgres) / [ep07 失败重试恢复](https://www.fiston.dev/learn/go-system-design-build-a-social-network-backend/when-jobs-fail) · 本地 `git switch ep07` · [[01-课程与知识笔记/CS/后端面试/10-消息队列与分布式#6. 超时重试为什么需要退避和终止条件？|退避与重试]]

**读一笔事务。** 对照 `internal/posts/posts.go` 与 `internal/jobs/jobs.go`：画出**写 `posts` 表与写 `jobs` 任务表共用同一个数据库事务**的流程，跟读 `Enqueue → claim → RunOne → fail / Sweep` 状态流转（等待、运行中、指数退避重试、超过上限终止失败、成功后删除）。

**思考过关。** 为什么不能在 `POST /posts` 里直接 `go fanout()` 起一个野生 goroutine 就返回 `201`？（进程一旦重启或崩溃，内存里的 goroutine 瞬间蒸发，且无法与发帖事务同生共死！）[[#Stage1跟练打卡表|打卡记录]]

## D08 两个 Worker 同时干活

[ep08 多并发 Worker](https://www.fiston.dev/learn/go-system-design-build-a-social-network-backend/many-workers-and-the-queue-s-limit) · 本地 `git switch ep08` · [[00-学习路线与求职/后端学习/02-Go后端文档与AI路线#并发与任务恢复|刘丹冰 P26–32 Go 并发]]

**先补并发再读代码。** 此时回看刘丹冰 `P26–32`（`goroutine`、`channel`、`select`、`WaitGroup`），写一个 2 个 goroutine 消费 4 个任务并支持优雅停机的小练习；再打开 `ep08` 的 `internal/jobs/jobs.go`（`Worker.Run`）与 `cmd/worker/main.go`。

**过关。** 搞懂 PostgreSQL 的 `FOR UPDATE SKIP LOCKED` 为什么能让多个 Worker 并发抢单却互不阻塞、也不重复领同一行任务；以及如果 Worker A 卡顿超时导致租约过期被 `Sweep` 回收重派给 Worker B，如何防止“迟到的旧 Worker”覆盖新状态。[[#Stage1跟练打卡表|打卡记录]]

## D09 两个 API 实例共用限流额度

[ep09 从零写令牌桶](https://www.fiston.dev/learn/go-system-design-build-a-social-network-backend/a-rate-limiter-from-scratch) / [ep10 跨实例分布式限流](https://www.fiston.dev/learn/go-system-design-build-a-social-network-backend/two-servers-one-limit) · 本地 `git switch ep10`

**对比单机与跨实例。** 先看 `ep09` 进程内 `sync.Mutex` 令牌桶（单实例有效，但部署 2 个 API 实例后用户交替请求就能拿到双倍额度），再看 `ep10` `internal/ratelimit` 如何用 Redis Lua 脚本把“读取余额、计算补充令牌、扣减写回”做成一次原子操作，以及 Redis 故障时如何回退到本地内存限流保底。[[#Stage1跟练打卡表|打卡记录]]

## D10 点赞折叠与 SSE 实时推送

[ep11 点赞与通知](https://www.fiston.dev/learn/go-system-design-build-a-social-network-backend/likes-and-notifications) / [ep12 SSE 实时流](https://www.fiston.dev/learn/go-system-design-build-a-social-network-backend/live-updates) · 本地 `git switch ep12`

**看懂两件事：**
1. **点赞计数消峰（`internal/likes`）**：为什么不在每次点赞时直接 `UPDATE posts SET likes_count = likes_count + 1` 争抢热点行锁，而是先追加 `like_deltas` 再由后台异步聚合折叠？
2. **SSE 长连接与断线补读（`internal/live/stream.go`）**：用 `select` 同时监听客户端 `r.Context().Done()`、定时心跳与 Redis Pub/Sub 事件通道；客户端断线重连携带 `Last-Event-ID` 时如何从持久化通知表补齐漏掉的通知。[[#Stage1跟练打卡表|打卡记录]]

## D11 请求慢在哪（指标与可观测选读）

[ep13 指标采集](https://www.fiston.dev/learn/go-system-design-build-a-social-network-backend/measure-everything) / [ep14 一键编排](https://www.fiston.dev/learn/go-system-design-build-a-social-network-backend/one-command-to-run-it-all) · 本地 `git switch ep14` · [[01-课程与知识笔记/CS/后端面试/12-场景题与排错#5. 服务 CPU 很高，但请求量没增加，先看什么？|Go pprof 排查]]

**读拓扑。** 对照 `deploy/` 与 `internal/platform/metrics`，画出请求从 Nginx → API → PostgreSQL / Redis / Worker 的完整路径，看懂 Prometheus 延迟直方图、错误率与队列最老任务等待时间（queue age）怎么定位瓶颈。[[#Stage1跟练打卡表|打卡记录]]

## D12 扩容与读写分离（选读）

[ep15 混合负载压测](https://www.fiston.dev/learn/go-system-design-build-a-social-network-backend/the-big-load-test) / [ep16 扩容与读副本](https://www.fiston.dev/learn/go-system-design-build-a-social-network-backend/scaling-out-and-what-we-didn-t-build) · 本地 `git switch ep16`

**读懂写后读一致性（Read-your-own-writes）。** 查看 `internal/platform/replica` 与 `cmd/api/main.go` 的 `writes` 中间件：当引入只读从库分担读流量后，作者刚发完帖立刻刷新自己主页，若从库还有几十毫秒流复制延迟，为什么会“看不到自己刚发的帖”？用刚写入用户的短期标记强制路由回主库是如何解决这个问题的？[[#Stage1跟练打卡表|打卡记录]]

## D13 – D14 个性化视角与浏览器快速验收（不手敲前端）

- **`D13`（`ep17–ep18` 个性化列表）**：快速 `git diff ep16..ep18` 看同一篇公开帖在不同登录用户视角下如何组装个性化的 `liked` 字段，理解为什么带用户态的响应不能简单按 URL 做全局缓存。
- **`D14`（`ep19–ep26` 端到端鸟瞰）**：**无需手写前端 React/TS 代码**。直接读完后半部分结构即可顺利毕业第一部分，正式切入 `~/Developer/PulseFeed` 的 [[02-项目实战笔记/PulseFeed/00-学习路线与进度#全套笔记目录（Part 0 – Part 7）|第二部分（Part 0 – Part 7 完整生产架构）]]！

---

## Stage1跟练打卡表

| 单元 | 对应原视频分集 | 核心掌握点自检（能合上代码口述即打勾） | 完成日期与备注 |
| --- | --- | --- | --- |
| `D01–D02` | Go 语法热身 | [ ] `len(string)` vs `utf8.RuneCountInString`；`slice` 扩容共享底层数组；值/指针接收者 | |
| `D03–D04` | `ep01–ep02` | [ ] `http.Handler` 中间件包装、`Context` 传身份、幂等关注与游标分页 `limit+1` | |
| `D05–D06` | `ep03–ep05` | [ ] `EXPLAIN` 读拉模式瓶颈；Redis `ZSET` 推拉结合（普通作者推、大 V 读时拉取归并） | |
| `D07–D08` | `ep06–ep08` | [ ] 发帖与入队同事务；`FOR UPDATE SKIP LOCKED` 多 Worker 并发抢单与失败指数退避 | |
| `D09–D10` | `ep09–ep12` | [ ] Redis Lua 跨实例原子令牌桶；`like_deltas` 点赞缓冲；SSE `select` 心跳与 `Last-Event-ID` | |
| `D11–D14` | `ep13–ep18`（选看） | [ ] Prometheus 指标定位瓶颈；主从读写分离下的写后读路由；准备切入第二部分 `PulseFeed` | |
