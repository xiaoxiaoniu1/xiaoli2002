# P010 · 同是 String，为什么 age 能加一，name 却不能

**原课**　黑马程序员《Redis 入门到实战》 · 基础篇-09.Redis命令-String类型  
[原片](https://www.bilibili.com/video/BV1cr4y1671t/?p=10) · BV1cr4y1671t · 视频 00:13:11.199，音频 00:13:11.289  
字幕为本讲原声分段人工听记，时间取整秒 · 2026-12-27 · 图片目录 `figures/P010/` · [课程目录](课程目录.md)

![原视频封面](figures/P010/cover.jpg)

终端先读到 `"18"`，运行一次 `INCR age` 后返回 `(integer) 19`，再读却成了 `"19"`。到底哪一步改了类型？接着，如果另一个人想把已有的 Jack 改成 lisi，普通写入、只许新增和限时写入会有什么差别？

**复现实验**　使用空白 Redis 8.12.0。只在新建临时目录里启动 `redis-server --port 0 --unixsocket ./db.sock --unixsocketperm 700 --save "" --appendonly no --dir .`。另开终端进入同一目录，用 `redis-cli -s ./db.sock` 逐行操作，最后在这个独立实例中运行 `SHUTDOWN NOSAVE`。 `key` 指用来定位数据的名字，`value` 是它对应的内容。场景沿用 [P009 结尾](P009-通用命令与键的有效期.md) 的 name 和 age，下文给出从空实例开始的准备步骤。

## 先读懂一个值，再把一排值读对

**课堂开场** · [00:00:10–00:02:20](https://www.bilibili.com/video/BV1cr4y1671t/?p=10&t=10)。三组键值是 `msg → hello world`、`num → 10` 和 `score → 92.5`。老师按内容把它们分作普通文本、整数和浮点数。之所以能用同一套读写命令，是因为它们对外的 Redis 类型都是 String。差异要到把内容解释成数字的时候才显出来。

**补充实测**　下面先放入原例。用双引号把有空格的 hello world 合成一个值，`MSET` 依次吃掉每一对键和值。

```redis
MSET msg "hello world" num 10 score 92.5
TYPE msg
TYPE num
TYPE score
OBJECT ENCODING num
OBJECT ENCODING score
INCR msg
INCR score
MGET msg num score
```

三个 `TYPE` 都返回 `string`。两个 `INCR` 都报整数格式或范围错误，最后仍读回 hello world、10、92.5。第一项没有整数含义，第三项含小数点，数字看起来能做算术也不代表能用整数命令。

> [!note] 把值的格式和内部编码分开
> 课堂用数字转二进制、字符转字节来解释节省空间。这个比喻不能推成“数值外观一定对应一种编码”。[OBJECT ENCODING](https://redis.io/docs/latest/commands/object-encoding/) 在本机对 num 返回 `int`，对 score 返回 `embstr`，后者是短字符串的一种内部表示。客户端应按操作需要读写，不靠某次观察到的编码做业务判断。

[Redis String](https://redis.io/docs/latest/develop/data-types/strings/) 能容纳字节序列。老师以图片为例，说明字节也可以存入，同时给出 512 兆的容量提示。他建议实际更常存图片地址。一个请求若要取完整图片，就要传回那份内容，能放进去并不意味着值得把大量字节放进单个键。本次没有做容量压力测试。

**课堂单写与批写** · [00:02:27–00:04:00](https://www.bilibili.com/video/BV1cr4y1671t/?p=10&t=147)。输入 `help set`，先看必填的 `key value`，后面的可选项留到第三节。键不存在就新建，存在就覆盖。`GET` 按键取值。`help mset` 给出 `key value [key value ...]`，方括号中的整对可以重复。`MGET` 后只有一排键。

[00:04:00–00:05:09](https://www.bilibili.com/video/BV1cr4y1671t/?p=10&t=240) · 第一条补齐课堂起点，之后按原终端复现。

```redis
MSET name Jack age 18
SET name Rose
GET name
SET name Jack
GET name
MSET k1 v1 k2 v2 k3 v3
MGET name age k1 k2 k3
```

![两次覆盖与 MGET 的红线](figures/P010/mget.png)
[00:04:45–00:05:08](https://www.bilibili.com/video/BV1cr4y1671t/?p=10&t=285) · 296 秒。沿着红线从 name、age、k1 指向前三个回复，余下两项依次对应 k2 和 k3。

第一次读取是 Rose，第二次是 Jack。两次 SET 作用于同一个位置，结果里不会有两个 name。最后一次返回数组，按实参顺序是 Jack、18、v1、v2、v3。课堂把前三组关系用红线连出来，正是为了防止把结果当成无顺序的集合。

**补充实测**　`MGET k3 missing k1` 得到 `v3、(nil)、v1`。找不到的键占一个空回复位置。若删掉空位再按下标配对，就会把 v1 误交给 missing。详见 [MGET](https://redis.io/docs/latest/commands/mget/)。

### 自测

沿用上面的状态，执行 `MSET name Ann k2 new` 后再 `MGET k2 name unknown k2`。结果有几项？原来的 Jack 在哪？

### 参考解答

四项依次是 new、Ann、空回复、new。重复请求 k2 就有两个位置。name 已被覆盖，不能通过 GET 找回旧值。若只写出两项，检查是否擅自去重和压缩空位。

### 本章小结

普通读写只关心键与值的配对。先数批写的键值对，再按批读的键序逐项核对。

## 一串自增命令中哪一步改变了值

**课堂实操** · [00:05:11–00:07:18](https://www.bilibili.com/video/BV1cr4y1671t/?p=10&t=311)。从 `age=18` 开始。下面给出每种操作的写法和次数，沿表顺序在同一实例上做。每次加法的结果都会成为下一次的起点。

| 输入与次数 | 课堂和本机依次得到 | 手算 |
| --- | --- | --- |
| `GET age` | `"18"` | 读取不改值 |
| `INCR age`，然后 `GET age` | 整数回复 19，字符串回复 `"19"` | 加 1，复查仍是 19 |
| 再两次 `INCR age` | 20、21 | 19 加两次 1 |
| 三次 `INCRBY age 2` | 23、25、27 | 21 加 6 |
| 四次 `INCRBY age -1` | 26、25、24、23 | 27 减 4 |

`(integer)` 标识的是这次命令的回复。用 GET 读回时，以字符串交付，不必先把 age 改成别的 Redis 类型。

> [!warning] 课堂口述勘误 · [00:06:58–00:07:18](https://www.bilibili.com/video/BV1cr4y1671t/?p=10&t=418)
> 老师提到 `DECR` 后口头把带正负步长的写法简称为 INCR。画面先前执行的是 `INCRBY`，输入栏出现 DECR 并没有再减一次。实测 `INCR num -1` 报参数数量错误，`INCRBY num -1` 才能把 10 改成 9。要减一还可用 `DECR num`。[INCR 的签名](https://redis.io/docs/latest/commands/incr/) 只有一个键。

**原课小数** · [00:07:18–00:08:21](https://www.bilibili.com/video/BV1cr4y1671t/?p=10&t=438)。这里老师另设起点，覆盖了表中示意的 92.5。浮点命令需要明确写出步长。

```redis
SET score 10.1
INCRBYFLOAT score 0.5
INCRBYFLOAT score 0.5
INCRBYFLOAT score 0.5
```

![整数倒退后换到小数步长](figures/P010/score.png)
[00:07:50–00:08:21](https://www.bilibili.com/video/BV1cr4y1671t/?p=10&t=470) · 498 秒。上方 age 停在 23，下方 score 被重新设置为 10.1，之后三次跨半分。

| 次数 | 原片显示与十进制手算 | 本机同命令实测 |
| --- | --- | --- |
| 1 | 10.6 | `10.59999999999999964` |
| 2 | 11.1 | `11.09999999999999964` |
| 3 | 11.6 | `11.59999999999999964` |

**补充推演**　10.1 中的十分之一无法用有限位二进制小数精确表达。不同环境下的回复末位可能有差异，本次没有单独定位到平台或版本因素。[INCRBYFLOAT](https://redis.io/docs/latest/commands/incrbyfloat/) 做浮点运算。如果业务的最小单位固定为十分之一分，改存 101 个单位，每次 `INCRBY score10 5`。从 `SET score10 101` 开始实测依次为 106、111、116，展示时再放回一位小数即可。

### 自测

另取 age=23，依次用 `INCRBY age -3`、`INCRBY age 0.5`、`INCRBYFLOAT age 0.5`、`INCR age`。哪一步第一次失败？最后一次 GET 呢？

### 参考解答

先得 20。第二步拒绝小数步长，值还在 20。第三步得到 20.5，第四步的整数命令面对小数内容再次失败。实测读回 `"20.5"`。两次失败分别是增量格式和原值格式的问题。

### 本章小结

先确定单位，再选整数或浮点命令。失败时分别查旧值与步长，检查写入结果时还要区分回复类型。

## 只许新增和只保留十秒怎样同时满足

**先限制覆盖** · [00:08:21–00:10:36](https://www.bilibili.com/video/BV1cr4y1671t/?p=10&t=501)。此时 name 是 Jack，name2 不存在。课堂用 `help setnx` 找到前提，再看 `help set` 里先前跳过的 NX。

```redis
SETNX name lisi
GET name
SETNX name2 lisi
GET name2
SET name wangwu NX
GET name
```

![同一个值被写入不同的键](figures/P010/nx.png)
[00:09:05–00:09:42](https://www.bilibili.com/video/BV1cr4y1671t/?p=10&t=545) · 579 秒。第一组返回 0，读回 Jack；第二组返回 1，读回 lisi。分支由键是否存在决定。

最后一组的 `SET ... NX` 返回 `(nil)`，Jack 仍在。`SETNX` 返回整数 0 或 1，`SET ... NX` 在此用法下失败为空回复，成功为 OK。写入条件相同，处理回复时要按实际命令区分。详见 [SETNX](https://redis.io/docs/latest/commands/setnx/) 和 [SET](https://redis.io/docs/latest/commands/set/)。

**再限制寿命** · [00:10:36–00:12:07](https://www.bilibili.com/video/BV1cr4y1671t/?p=10&t=636)。老师先对已有的 name 执行 `EXPIRE name 10`，多次 `TTL name` 得到 7、6、5、4、3、2、1、−2。重查键名，name 不见了，name2 还在。这里的“只剩 name2”针对两个 name 键，列表里还保留了 age 等其他键。

接下来两种写法任选其一都能写入小写的 jack，并从写入时开始倒计时。连着做则第二条会重新设置期限。

```redis
SETEX name 10 jack
TTL name
SET name jack EX 10
TTL name
```

![两种设置十秒寿命的语序](figures/P010/ex.png)
[00:11:30–00:12:07](https://www.bilibili.com/video/BV1cr4y1671t/?p=10&t=690) · 726 秒。上半段秒数在值前，下半段值在 EX 前。课堂两轮都看到了剩余秒数递减。

输入时曾短暂出现 `expire`，提交的命令是 `EX 10`。不要把完整的独立命令名填到选项处。补充实测 `SET name jack expire 10` 得到语法错误，改正后回复 OK，立即查得 10。关于两种写法见 [SETEX](https://redis.io/docs/latest/commands/setex/)。

**补充交错推演**　假设两个请求都想创建同一张十秒票。

| 时刻 | A | B | 服务器状态 |
| --- | --- | --- | --- |
| t0 | `SETNX ticket A` 成功 | 尚未到达 | A，无期限 |
| t1 | 在执行 EXPIRE 前退出 | `SETNX ticket B` 得 0 | A，仍无期限 |
| t2 | 没有后续动作 | 等了十秒再尝试 | 仅靠等待无法解决 |

在新键上执行 `SET ticket A NX EX 10`，条件检查、写入和过期设置一起完成，消除了上面两条命令之间的中断窗口。它只解决本次限时创建，不能证明拿到票的人能在十秒内做完工作。

### 自测

name 已存在、无期限。`SET name alt NX EX 10` 会给旧值补上十秒吗？删去 NX 后再执行呢？

### 参考解答

实测第一条为空回复，旧值和 −1 都未变。去掉 NX 返回 OK，值换成 alt，立即查期限为 10。只要求旧值加期限应走 `EXPIRE name 10`，别把修改寿命和覆盖内容混在一起。

### 本章小结

NX 管写入前提，EX 管写成后的期限。先判断有没有成功，再判断值和寿命该如何变化。

## 总结与延伸

![课堂分组括号与另写的 DEL](figures/P010/groups.png)
[00:12:12–00:13:05](https://www.bilibili.com/video/BV1cr4y1671t/?p=10&t=732) · 781 秒。红色括号按基本存取、数值运算、条件和期限分组。老师把 DEL 写在表外，提醒删除走通用命令。

**课堂收尾**　按需求记三组。写一个还是写多个，决定用单键或批量命令。需要加减，先看能否按整数解释。创建受约束，就写出条件和寿命。删除统一回到 [P009 的 DEL](P009-通用命令与键的有效期.md)。

### 综合应用

A、B 依次对空的 key1 写入 first、second，各自要求仅首次创建成功，分别希望保留 30 秒和 2 秒。两次请求在同一秒完成。另有 `score10=101`，只为写入成功者加 5 个单位。写出操作和最终的 `MGET key1 score10`，再说明若 B 用普通 SET 会有什么区别。

### 参考解答

A 发 `SET key1 first NX EX 30` 得 OK，执行一次 `INCRBY score10 5` 得 106。B 发 `SET key1 second NX EX 2` 得空回复，不能加分。本机实测两个条件写入后 key1 仍为 first，立即查剩 30 秒。按成功分支手推，批读得到 first 和 `"106"`。普通 `SET key1 second` 会覆盖 first 并清除原期限。若又把 OK 当作“首次成功”，就会多加一次。这个练习假设成功后加分能执行完，创建和加分仍是两条命令，中途退出会漏记。

**回查导航**　[按序读写](#先读懂一个值，再把一排值读对) · [计数轨迹](#一串自增命令中哪一步改变了值) · [条件与期限](#只许新增和只保留十秒怎样同时满足) · [课程目录](课程目录.md)
