# P015 · 为什么 Rose 的排名一会儿是 2，一会儿是 3

**原课**　黑马程序员《Redis 入门到实战》 · 基础篇-14.Redis命令-SortedSet类型  
[原片](https://www.bilibili.com/video/BV1cr4y1671t/?p=15) · BV1cr4y1671t · 视频 00:16:31.999，音频 00:16:32.072  
字幕为本讲原声分段人工听记，时间取整秒 · 2026-12-27 · 图片目录 `figures/P015/` · [课程目录](课程目录.md)

![原视频封面](figures/P015/cover.jpg)

Rose 考了 82 分，屏幕把她列在第 3 行，Redis 却先回 2、再回 3。如果要发前三名的奖品，能把 Rose 的名字印上去吗？用七个人的成绩表把分数、下标和对外名次拆开。

**复现实验**　使用空白 Redis 8.12.0。只在新建临时目录里启动 `redis-server --port 0 --unixsocket ./db.sock --unixsocketperm 700 --save "" --appendonly no --dir .`。另开终端进入同一目录，用 `redis-cli -s ./db.sock` 逐行操作，最后在这个独立实例中运行 `SHUTDOWN NOSAVE`。

## 让每个成员带上一个分数

**课堂** · [00:00:00–00:02:15](https://www.bilibili.com/video/BV1cr4y1671t/?p=15&t=0)　普通 Set 能保证一个学生只出现一次，却没有分数这一维。SortedSet 仍要求成员唯一，同时给每个成员一个 `score`。换句话说，先用学号定位人，再按分数找到他在队伍里的位置。练习为方便直接用英文名，真实班级若有同名学生要改用唯一学号。

讲师用 Java `TreeSet` 引出可排序集合。Java 可以采用自然顺序或比较器，课堂在这里讲到红黑树。Redis 接口让调用者提交数值分数。老师用哈希表和跳表解释两种需求，前者方便从成员查分数，后者在有序序列上分层跳过一些成员，便于定位后再按顺序读取。

**实测边界**　下文七人录入后执行 `OBJECT ENCODING stus`，本机返回 `listpack`。小集合可以采用紧凑编码。课上讲的跳表结构是一种实现，不能只凭命令类型断定某个键当前的编码。[编码说明](https://redis.io/docs/latest/commands/object-encoding/)

**课堂** · [00:02:15–00:03:12](https://www.bilibili.com/video/BV1cr4y1671t/?p=15&t=135) 的增删查命令在 [00:07:22–00:09:26](https://www.bilibili.com/video/BV1cr4y1671t/?p=15&t=442) 用到。题面写 Jack 85，命令要求每一对都先写分数再写成员。另一个容易忽略的动作是录入后刷新桌面客户端。没有图形界面可以用第二行复核。

```redis
ZADD stus 85 Jack 89 Lucy 82 Rose 95 Tom 78 Jerry 92 Amy 76 Miles
ZRANGE stus 0 -1 WITHSCORES
```

第一行返回 7，表示新增七个成员。第二行是**补充实测**，从第一个位置读到最后，附带分数。读到的顺序为 Miles 76、Jerry 78、Rose 82、Jack 85、Lucy 89、Amy 92、Tom 95。最后输入的 Miles 反而排在最前，因为查询默认按低分到高分。

![桌面视图按分数从 76 到 95 排列七人](figures/P015/asc.png)

[00:08:57–00:09:26](https://www.bilibili.com/video/BV1cr4y1671t/?p=15&t=537) · 564 秒。注意左侧第 1 行和右侧最低分 76。左侧行号是界面为了阅读而标出的序号。

**补充实测**　另在保留 Amy 的分支试写 `ZADD stus 75 Amy`，默认返回 0，`ZSCORE stus Amy` 却变成 75。0 说明没有新增成员，分数依然可能更新。主线继续沿用 Amy 92。[ZADD 语义](https://redis.io/docs/latest/commands/zadd/)

### 自测

另开空键，依次执行 `ZADD exam 82 Rose 82 Jo` 和 `ZADD exam 90 Rose`。第二次返回多少？还有几人？接下来查 Rose 的分数是多少？

### 参考解答

第一次新增两人，第二次新增 0 人。仍有两人，Rose 变为 90。分数可以相同，成员才决定是不是同一条记录。

### 本章小结

键选榜单，成员定身份，分数定位置。猜写入结果前先分清是新增人数还是新分数。

## 从六人名单推回两个下标

**课堂** · [00:09:26–00:10:06](https://www.bilibili.com/video/BV1cr4y1671t/?p=15&t=566)　`ZREM stus Tom` 返回 1。Tom 原本在最高分端，现在移出。**题面补做**　[00:10:05–00:10:42](https://www.bilibili.com/video/BV1cr4y1671t/?p=15&t=605) 画面列了“获取 Amy 同学的分数”，讲师直接转向 Rose 排名。按开头的单人查询补做 `ZSCORE stus Amy`，实测得到 92。

**课堂推演** · [00:03:12–00:03:34](https://www.bilibili.com/video/BV1cr4y1671t/?p=15&t=192) 讲到排名，[00:05:43–00:07:19](https://www.bilibili.com/video/BV1cr4y1671t/?p=15&t=343) 老师在终端帮助中选中 `ZREVRANK`，从高到低的说明决定了从哪一头开始数。回到 [00:10:42–00:11:51](https://www.bilibili.com/video/BV1cr4y1671t/?p=15&t=642)，照着删人后的名单填两套从零开始的位置。

|学生|分数|升序下标|降序下标|高分优先的名次|
|---|---:|---:|---:|---:|
|Miles|76|0|5|6|
|Jerry|78|1|4|5|
|Rose|82|2|3|4|
|Jack|85|3|2|3|
|Lucy|89|4|1|2|
|Amy|92|5|0|1|

从低分端看，Rose 前面有两人，`ZRANK stus Rose` 返回 2。从高分端看，前面有三人，`ZREVRANK stus Rose` 返回 3。两个下标的和等于 6 − 1。给同学看的名次要在降序下标上加 1，所以她是第四名。实际程序先确认查到了该成员，缺失时没有可加 1 的下标。[升序排名](https://redis.io/docs/latest/commands/zrank/) · [降序排名](https://redis.io/docs/latest/commands/zrevrank/)

![Rose 左侧两人、右侧三人，降序下标三对应第四名](figures/P015/rank-axis.svg)
[00:10:42–00:11:51](https://www.bilibili.com/video/BV1cr4y1671t/?p=15&t=642) · 据课堂原例重绘。先确认 [00:09:26–00:10:06](https://www.bilibili.com/video/BV1cr4y1671t/?p=15&t=566) 已删最高分 Tom。沿蓝箭头从左数，再沿绿箭头从右数，两次都在紫色位置停下。

**课堂** · [00:03:34–00:04:30](https://www.bilibili.com/video/BV1cr4y1671t/?p=15&t=214) 用不及格人数和优秀人数解释条件计数。[00:11:51–00:13:37](https://www.bilibili.com/video/BV1cr4y1671t/?p=15&t=711) 回到这六人，先问有多少人，再问有多少低分，最后给 Amy 加分。

```redis
ZCARD stus
ZCOUNT stus 0 80
ZINCRBY stus 2 Amy
```

总数 6。第二条只计 0 到 80 区间内的 Miles 和 Jerry，得 2。第三条返回 94，来自原分 92 加步长 2。若步长是 −2 就扣两分。直接 `ZADD stus 2 Amy` 会把当前分数写成 2。

![先移除 Tom，再查 Rose、数人数、给 Amy 加分](figures/P015/rank.png)

[00:12:08–00:13:37](https://www.bilibili.com/video/BV1cr4y1671t/?p=15&t=728) · 814 秒。沿着列出的回复核对 1、2、3、6、2、94。两处 2 分别来自升序下标和分段人数，量纲不同。

### 自测

如果没删除 Tom 就查询 Rose，升序下标、降序下标和高分优先名次是什么？Amy 在这种情况下加 2 分能当第一吗？

### 参考解答

升序 2 不变，降序多了 Tom，变成 4，对外第 5。Amy 94 仍低于 Tom 95。出现这组结果时先核对删除是否成功。

### 本章小结

取单人排名要明确查询时刻、排序方向和下标起点。展示名次与原始下标之间只换算一次。

## 给前三名发奖和找低分同学

**课堂** · [00:04:30–00:05:34](https://www.bilibili.com/video/BV1cr4y1671t/?p=15&t=270)　区间有两种刻度。排名刻度从 0 开始、含末端，所以 0 到 9 取十个位置，0 到 4 取五个位置。分数刻度直接与每人的成绩比较。先写出自己要几个人、哪些人或哪一段成绩，再选命令。

|问题|原课命令|当前结果|
|---|---|---|
|从低分端拿三人|`ZRANGE stus 0 2`|Miles、Jerry、Rose|
|从高分端拿三人|`ZREVRANGE stus 0 2`|Amy、Lucy、Jack|
|0 到 80 有几人|`ZCOUNT stus 0 80`|2|
|0 到 80 有谁|`ZRANGEBYSCORE stus 0 80`|Miles、Jerry|

![同样的 0 2 取两端三人，0 80 取低分两人](figures/P015/range.png)

[00:14:18–00:16:15](https://www.bilibili.com/video/BV1cr4y1671t/?p=15&t=858) · 973 秒。第一组是 [00:13:38–00:15:09](https://www.bilibili.com/video/BV1cr4y1671t/?p=15&t=818) 里老师故意先做的升序尝试，第二组才是发奖名单。第三组对应 [00:15:09–00:16:15](https://www.bilibili.com/video/BV1cr4y1671t/?p=15&t=909) 的按分数查人。若把最后一行误写成 `ZRANGE stus 0 80`，在六人班里它会把现有六人全取出。

**边界实测**　课堂说“80 分以下”，命令把 80 算在内，原数据恰好无人考 80。另加 `ZADD stus 80 Jim 80 Anna -1 Ace` 模拟允许扣分的积分榜，`ZCOUNT stus 0 80` 得 4，含两位 80，漏掉 Ace。严格小于 80 可以在交互式客户端输入 `ZCOUNT stus -inf (80`，得到 3，分别是 Ace、Miles、Jerry。左括号紧挨 80 表示排除这个端点。若满分 100，至少 90 分用 `ZCOUNT stus 90 100`。[ZCOUNT 区间](https://redis.io/docs/latest/commands/zcount/)

![分数区间包含八十分与严格低于八十分的成员差异](figures/P015/score-boundary.svg)
[00:15:09–00:16:15](https://www.bilibili.com/video/BV1cr4y1671t/?p=15&t=909) · 据隔离实测重绘。灰点为区间外的人，0 仅标出下界，双点是两个同分成员。看下行空心圈，再核对多出的 Ace。原片的名单不含这三位补充成员。

可以从上行的 4 人直接复算下行。下界取消，加入 Ace，得 5 人。上界改成不含 80，去掉 Anna 和 Jim，最后剩 3 人。

**版本补充**　保留课堂写法便于读旧代码。Redis 6.2 起，[ZRANGE](https://redis.io/docs/latest/commands/zrange/) 可用 `REV` 和 `BYSCORE`。本机在加边界数据前执行 `ZRANGE stus 0 2 REV WITHSCORES` 得 Amy 94、Lucy 89、Jack 85。加入边界数据后执行 `ZRANGE stus -inf (80 BYSCORE` 得 Ace、Miles、Jerry。分数降序需要先给高端再给低端，如 `ZREVRANGEBYSCORE stus 80 0`。不能机械地把 REV 插到任何命令名中。[原分数区间命令](https://redis.io/docs/latest/commands/zrangebyscore/)

### 自测

在原来的六人数据上，老师要第 2 到第 4 名，并且想另找 80 到 90 分的人。两份名单相同吗？写出命令。

### 参考解答

`ZREVRANGE stus 1 3` 取 Lucy、Jack、Rose。`ZRANGEBYSCORE stus 80 90` 取 Rose、Jack、Lucy。成员恰好相同，顺序相反。若 Lucy 升到 91，名次不变却会离开分数区间。

### 本章小结

有人数上限时先看排名范围，有门槛时先看分数范围，再决定返回名单还是计数。

## 总结与延伸

**课堂提到的多榜运算** · [00:05:33–00:05:43](https://www.bilibili.com/video/BV1cr4y1671t/?p=15&t=333)　讲师列出差、交、并。**补充实测**　另用 `ZADD a 2 Jack 1 Amy` 和 `ZADD b 5 Amy 3 Jo` 建两榜。`ZINTER 2 a b WITHSCORES` 得 Amy 6，`ZUNION 2 a b WITHSCORES` 得 Jack 2、Jo 3、Amy 6，`ZDIFF 2 a b WITHSCORES` 留 Jack 2。这里 2 是参与运算的键数。交并运算默认把同一成员的分数相加，先想清榜单的分数是否适合相加。[ZINTER](https://redis.io/docs/latest/commands/zinter/) · [ZUNION](https://redis.io/docs/latest/commands/zunion/)

### 综合应用

比赛录入 `ZADD race 88 a 90 b 90 c 94 d`。主办方先说发两份奖，后来改成“与第二名同分者都有奖”。如何让两条规则产生不同且可核验的名单？领奖前若又补录分数会怎样？

### 参考解答

**实测**　固定两份时 `ZREVRANGE race 0 1` 得 d、c。同分时成员按字节字典序打破平局，反向查时 c 在 b 前。要保留并列就取第二个位置的分数 90，再用 `ZRANGE race +inf 90 BYSCORE REV WITHSCORES`，得 d 94、c 90、b 90。不能把 Redis 排出的连续位置直接当作共享名次。

**补充推演**　`读取第二个位置为 90 → 另一人补录 95 → 仍按 90 取人`。此时新的第二个位置已经是 94。若奖项要可复查，先确定截榜版本，让阈值和名单都来自同一份不再修改的数据。

**回查导航**　[七人录入](#让每个成员带上一个分数) · [Rose 的排名](#从六人名单推回两个下标) · [领奖与分数线](#给前三名发奖和找低分同学) · [上一讲 Set](P014-Set去重与好友关系.md) · [课程目录](课程目录.md)
