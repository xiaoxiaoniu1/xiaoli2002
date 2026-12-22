# Go 后端｜GoClub 视频主线，GoGuide 文档辅助

[[00-学习路线与求职/00-学习导航|两个月总览]] · [[00-学习路线与求职/后端学习/00-路线与进度|Python 与 Go 对照]] · [[02-项目实战笔记/PulseFeed/00-学习路线与进度|Murmur 任务与进度]] · [[02-项目实战笔记/PulseFeed/05-学习记录|实测记录]]

**第一步**　打开 [刘丹冰 P4–7](https://www.bilibili.com/video/BV1gf4y1r79E/?p=4)，看懂函数和返回值就做 [[02-项目实战笔记/PulseFeed/02-Go与原版逐集实践#D01 一条中文帖子有多长|D01 中文发帖测试]]。先预测 280 个「读」能否发布，再对照 [GoGuide 的字符串示例](https://github.com/Weikezi-AI/GoGuide/blob/main/README.md#字符串相关方法) 解释字节数与码点数的区别。

**怎么跟课**　按 [GoClub 后端路线](https://goclub.space/docs/blog/go-backend-roadmap/) 推荐的视频学，遇到语言问题才打开 [GoGuide](https://github.com/Weikezi-AI/GoGuide)。下方分集是为 Murmur 挑选的。GoGuide 的 [SQL 和 Go Web 章节](https://github.com/Weikezi-AI/GoGuide/blob/main/README.md?plain=1#L7912-L7944) 仍待更新，数据库、Web 和中间件直接用视频配项目验证。P 是视频分集，D 是项目单元，进度只在 Murmur 记一次。

| GoClub 顺序 | 看哪一段 | 到哪里停下来写代码 |
| --- | --- | --- |
| 阶段 1 | [[#Go 基础与测试\|刘丹冰 · Go 语言]] | D01–02 校验帖子、合并时间线 |
| 阶段 2 | [[#Gin 与 GORM\|七米 · Go Web]] | D03 跟一个请求，先分清路由、校验和写库 |
| 阶段 3–4 | [[#MySQL 与 Web 实战\|GeekHour · MySQL]] | D03–05 注册、发帖、关注、分页，留下 SQL 基线 |
| 阶段 5 | [[#Redis 与消息队列\|GeekHour · Redis，枫枫知道 · RabbitMQ]] | D06–07 对照缓存与数据库，模拟分发中断 |
| 回看阶段 1 | [[#并发与任务恢复\|刘丹冰 · 并发]] | D08 让两个 Worker 先后领取同一任务 |
| 阶段 6–9 | [[#项目复现与面试\|项目、面试、算法和工具]] | 复现一个故障，解释一次改动的效果 |

阶段 0 的计算机基础随项目补。需要时看《计算机科学速成课》的 [P13–14 算法和数据结构](https://www.bilibili.com/video/BV1EW411u7th/?p=13)、[P18 操作系统](https://www.bilibili.com/video/BV1EW411u7th/?p=18)、[P28–30 网络与 Web](https://www.bilibili.com/video/BV1EW411u7th/?p=28)。算法从第一周并行练习。

## Go 基础与测试

| 阶段 推荐视频 · 刘丹冰《8 小时转职 Golang 工程师》 | GoGuide 遇到问题查 | Murmur 练习 |
| --- | --- | --- |
| [P4–7 变量、常量、函数](https://www.bilibili.com/video/BV1gf4y1r79E/?p=4)，新建模块看 [P34–35](https://www.bilibili.com/video/BV1gf4y1r79E/?p=34) | [函数](https://github.com/Weikezi-AI/GoGuide/blob/main/README.md#函数) · [循环](https://github.com/Weikezi-AI/GoGuide/blob/main/README.md#循环结构for) · [字符串](https://github.com/Weikezi-AI/GoGuide/blob/main/README.md#字符串相关方法) | [[02-项目实战笔记/PulseFeed/02-Go与原版逐集实践#D01 一条中文帖子有多长\|D01]] 用现有表驱动测试跑空串、280 和 281 个汉字 |
| [P10–16 指针、defer、切片与 map](https://www.bilibili.com/video/BV1gf4y1r79E/?p=10) | [指针](https://github.com/Weikezi-AI/GoGuide/blob/main/README.md#普通指针) · [defer](https://github.com/Weikezi-AI/GoGuide/blob/main/README.md#延迟调用) · [切片](https://github.com/Weikezi-AI/GoGuide/blob/main/README.md#切片) · [map](https://github.com/Weikezi-AI/GoGuide/blob/main/README.md?plain=1#L3656) | [[02-项目实战笔记/PulseFeed/02-Go与原版逐集实践#D02 在内存中整理帖子\|D02]] 把 9、7、7、4 合成 9、7、4，检查原输入和输出顺序 |
| [P17–21 结构体、方法与接口](https://www.bilibili.com/video/BV1gf4y1r79E/?p=17) · [P25 JSON 标签](https://www.bilibili.com/video/BV1gf4y1r79E/?p=25) | [结构体](https://github.com/Weikezi-AI/GoGuide/blob/main/README.md#结构体) · [方法](https://github.com/Weikezi-AI/GoGuide/blob/main/README.md#方法) · [接口](https://github.com/Weikezi-AI/GoGuide/blob/main/README.md#接口) | 把帖子封装成 Post，修改失败时保留原文。能解释值接收者与指针接收者的差异 |

视频后半段的 IM 和七米的 TodoList 用 Murmur 替代。并发分集放到 D08 回看。

## Gin 与 GORM

1. 七米《基于 Gin 框架和 GORM 的 Web 开发实战》先看 [P2–3 Web 与 Gin](https://www.bilibili.com/video/BV1gJ411p7xC/?p=2)、[P10–14 JSON 与参数绑定](https://www.bilibili.com/video/BV1gJ411p7xC/?p=10)、[P17–18 路由和中间件](https://www.bilibili.com/video/BV1gJ411p7xC/?p=17)。在 [[02-项目实战笔记/PulseFeed/02-Go与原版逐集实践#D03 注册与发帖|D03 注册与发帖]] 找出原版 `net/http` 中对应的位置，检查无身份、空正文、合法输入各在哪里返回。
2. 看 [P19–20 数据库连接和模型](https://www.bilibili.com/video/BV1gJ411p7xC/?p=19)，学过下节 SQL 再回看 [P21–24 增删改查](https://www.bilibili.com/video/BV1gJ411p7xC/?p=21)。逐条说出模型操作对应的 SQL。理解分层可直接跳到 [P27 项目拆分](https://www.bilibili.com/video/BV1gJ411p7xC/?p=27)。
3. 原版跑通后，选 [[02-项目实战笔记/PulseFeed/03-后端改造与故障实验#Gin 对照|D15 用 Gin 重写一个入口]] 或 [[02-项目实战笔记/PulseFeed/03-后端改造与故障实验#GORM 与 MySQL 对照|D17 用 GORM 读写草稿]]。用同一批请求比较状态码、返回内容和写入结果。

## MySQL 与 Web 实战

GeekHour《一小时 MySQL 教程》看 [P7–10 SQL、建表与增删改查](https://www.bilibili.com/video/BV1AX4y147tA/?p=7)，接 [P12–15 查询、关联和索引](https://www.bilibili.com/video/BV1AX4y147tA/?p=12)。Murmur 仍用 PostgreSQL 与 pgx。数据库方言、执行计划和锁行为分别在对应数据库验证。

- 在 [[02-项目实战笔记/PulseFeed/02-Go与原版逐集实践#D04 关注和翻页|D04]] 让 A 关注 B。在两次翻页之间插入新帖，检查是否有重帖或漏帖。解释相同时间戳下如何稳定排序。
- 在 [[02-项目实战笔记/PulseFeed/02-Go与原版逐集实践#D05 给 SQL Feed 建基线|D05]] 固定数据和请求，保存查询、执行计划和耗时。把这次结果作为下一节缓存实验的对照。需要补慢查询定位时看 [[00-学习路线与求职/后端学习/00-路线与进度#SQL 与部署|执行计划选段]]。

## Redis 与消息队列

**先读时间线。** GeekHour《一小时 Redis 教程》看 [P5–9 数据类型](https://www.bilibili.com/video/BV1Jj411D7oG/?p=5)，重点看 [P8 有序集合](https://www.bilibili.com/video/BV1Jj411D7oG/?p=8)。在 [[02-项目实战笔记/PulseFeed/02-Go与原版逐集实践#D06 普通作者与大账号|D06]] 对照 SQL 和 Redis 返回的帖子 ID 与顺序，分别测试键不存在和 Redis 断连。到 D09–10 再看 [P10 发布订阅](https://www.bilibili.com/video/BV1Jj411D7oG/?p=10) 和 [P16–17 事务与持久化](https://www.bilibili.com/video/BV1Jj411D7oG/?p=16)。

**再看发帖后的分发。** 枫枫知道《rabbitMQ 零基础教程》先看 [P1–3 生产者与消费者](https://www.bilibili.com/video/BV1LC8mzWEHk/?p=1)、[P5 工作队列](https://www.bilibili.com/video/BV1LC8mzWEHk/?p=5)。回到 [[02-项目实战笔记/PulseFeed/02-Go与原版逐集实践#D07 发帖后谁负责分发|D07]] 画出原版 PostgreSQL 任务表的领取、重试和回收流程。模拟写入任务失败，核对帖子是否一起回滚。

选做 [[02-项目实战笔记/PulseFeed/03-后端改造与故障实验#D19 迁一类点赞通知|D19 点赞通知迁移]] 时，回看 [P10 死信队列](https://www.bilibili.com/video/BV1LC8mzWEHk/?p=10)、[P16 持久化](https://www.bilibili.com/video/BV1LC8mzWEHk/?p=16)、[P19–20 发送和消费参数](https://www.bilibili.com/video/BV1LC8mzWEHk/?p=19)。让消费端在写入后、确认前中断，检查重复投递会不会多发通知。

**按问题补原理**　D06 读到旧数据时查 [[00-学习路线与求职/后端学习/00-路线与进度#Redis 与缓存|缓存更新与失效]]。D07–08 或 D19 遇到重复执行、任务积压时查 [[00-学习路线与求职/后端学习/00-路线与进度#消息队列与任务可靠性|确认、重试与幂等]]。已经能用测试解释的部分直接跳过。

## 并发与任务恢复

回看刘丹冰 [P26–27 调度与 goroutine](https://www.bilibili.com/video/BV1gf4y1r79E/?p=26)、[P28–32 channel、关闭和 select](https://www.bilibili.com/video/BV1gf4y1r79E/?p=28)。GoGuide 查 [并发](https://github.com/Weikezi-AI/GoGuide/blob/main/README.md#go并发)、[互斥](https://github.com/Weikezi-AI/GoGuide/blob/main/README.md#多线程同步问题)、[管道](https://github.com/Weikezi-AI/GoGuide/blob/main/README.md#管道channel) 和 [select](https://github.com/Weikezi-AI/GoGuide/blob/main/README.md#select选择结构)。

在 [[02-项目实战笔记/PulseFeed/02-Go与原版逐集实践#D08 两个 Worker 同时干活|D08]] 用两个 Worker 处理四个任务，跟着项目代码看 Context 如何传递取消信号，以及 Worker 如何退出。再做 [[02-项目实战笔记/PulseFeed/03-后端改造与故障实验#旧 Worker 迟到|旧 Worker 迟到实验]]。用 `go test -race` 查执行到的内存竞争，另用任务 ID、尝试次数和数据库断言判断旧结果能否覆盖新状态。

## 项目复现与面试

- **项目与工具**　用 [[02-项目实战笔记/PulseFeed/02-Go与原版逐集实践#D11 请求慢在哪|D11]] 的日志、指标或 pprof 找到慢请求的证据。用 [[02-项目实战笔记/PulseFeed/03-后端改造与故障实验#D21 在干净环境重建|D21]] 的步骤复跑已完成部分，留下 Git 提交、容器启动方式、请求和恢复记录。
- **面试与算法**　用一个真实案例回答“为什么这样设计、哪里会失败、哪条测试能证明”。继续按 [[00-学习路线与求职/01-算法与计算机基础|已有算法专题]] 练习，熟悉 Go 后用它重写一道会做的题。

[[02-项目实战笔记/PulseFeed/02-Go与原版逐集实践#七张图怎么跟着项目用|原图与分集对照]] · [[99-资料归档/后端原资料/Go原帖与评论|早期选材记录]]
