---
aliases:
  - Linux常用指令
  - Linux 入门
  - Linux 终端与文件操作
---
# Linux 入门 · 从打开终端到查清一次请求

假设你正在写一个后端服务。用户说「刚才点了提交，等了半天」。你手上只有一份叫 `app.log` 的文本文件，里面按时间记录了服务做过的事。怎样找到这次提交，判断它最后有没有成功？

**第一次用终端**，从下面三条命令开始。前半篇在 Mac 上就能跟着做，不用装虚拟机，也不用连服务器。**正在排查项目**，可以直接跳到 [[#如何用 Linux 查日志|查一条请求]]、[[#实时查看与日志轮转|看最新日志]]、[[#从端口找到进程|找进程]] 或 [[#目录、权限与传输|查权限和传文件]]。

## 先认清正在操作的系统

在 Mac 上按 `⌘ 空格`，搜索「终端」并打开。看到光标后，依次输入下面三行，每输完一行按一次回车。

```bash
uname -s
whoami
pwd
```

| 命令 | 它回答什么 | 你可能看到的结果 |
| --- | --- | --- |
| `uname -s` | 现在用的是什么系统？ | Mac 上显示 `Darwin`，Linux 服务器上显示 `Linux` |
| `whoami` | 现在用谁的身份操作？ | 当前用户名 |
| `pwd` | 现在位于哪个文件夹？ | 例如 `/Users/mei` 或 `/home/mei` |

严格来说，Linux 是操作系统的内核。内核负责管理进程、内存和文件读写。平常说的“一台 Linux 服务器”，通常运行着 Ubuntu 等包含 Linux 内核和各种工具的完整系统。**终端**是输入命令、看结果的窗口，**Shell** 是在窗口里接收和解释命令的程序。Mac 也有终端和 Shell，许多文件操作与 Linux 通用。

以后通过 `ssh` 登录服务器，窗口看起来差不多，命令却在远端执行。拿不准时，再跑上面三行，加一条 `hostname` 看主机名。

## 终端与文件操作

### 先弄清相对路径从哪里起算

第一次练习先建一个空目录。把下面这段放在同一个终端执行。下面这行可以直接复制。`mktemp -d` 创建临时目录，`lab` 记住它的路径。`&&` 让前一步成功后才做下一步。后面的例子都在这里操作。

```bash
lab=$(mktemp -d) && cd "$lab" && pwd
```

看到打印的临时路径再继续。如果报错，先停在这里。记住这个路径，最后可以在文件管理器里找到整个练习目录。

```bash
mkdir logs
ls
cd logs
pwd
```

`mkdir` 新建文件夹，`ls` 列出里面的名字，`cd` 进入指定文件夹。最后一行输出的路径应以 `/logs` 结尾。终端中常说的「目录」就是文件夹。

### 创建第一条日志

```bash
echo '2026-05-20 09:09:59 INFO req=a event=start' > app.log
cat app.log
```

第二行会把刚写入的文字显示出来。`echo` 产生一行文字，`>` 把它写进右边的文件，`cat` 读出文件。**`>` 会覆盖已有内容**，这里只用它创建练习文件。后面要追加内容时用 `>>`。

现在的目录关系很简单。

```text
临时目录
└── logs          ← 你在这里
    └── app.log   ← 刚才写的文件
```

试试退出一层，再从外面读这份文件。

```bash
cd ..
pwd
ls
cat logs/app.log
cd logs
cat ./app.log
```

两次 `cat` 读到同一行。`.` 代表当前目录，`..` 代表上一级，`~` 代表自己的家目录。`logs/app.log` 和 `./app.log` 都是**相对路径**，起点由 `pwd` 决定。以 `/` 开头的**绝对路径**从根目录出发。

> [!tip]- 碰到 No such file or directory 时怎么查？
> 先看 `pwd` 和 `ls -la`。如果看到的是 `logs`，还得进入它或把文件写成 `logs/app.log`。如果看到的是 `app.log`，可以直接读它。`-l` 把每个条目的详细信息列出来，`-a` 也显示以点开头的隐藏文件。
>
> `cd -` 回到上一个工作目录，`cd ..` 去父目录。两者可能去完全不同的地方。Linux 上常见的 `/home` 放用户目录，`/etc` 放系统配置，`/var/log` 常放系统与服务日志，具体服务也能把日志写到其他地方。

> [!info]- 输入 cat 后，谁去读文件？
> 下图用 `hello.txt` 举例。换成 `app.log` 过程相同。Shell 启动 `cat`，它请求系统打开并读取文件，再将内容写到标准输出。默认输出到终端，重定向时也可以写进文件。
>
> ![从终端输入到文件内容显示出来](figures/P001/vG10-P001-terminal.svg)

**自检**　 能在 `logs` 里面和外面分别读出同一份文件，就可以往下练。下次若换了窗口，用 `cd` 加刚才记下的临时路径，进入后再运行 `cd logs`。

## 服务排查与日志分析

### 模拟请求超时与重试

先用 `pwd` 确认路径以 `/logs` 结尾，`cat app.log` 应该只有刚才那一行。下面是一段模拟日志，把整块连同最后一行 `LOG` 一起复制，执行一次。

```bash
cat >> app.log <<'LOG'
2026-05-20 09:10:00 INFO req=b event=start
2026-05-20 09:10:01 ERROR req=b tool=search event=timeout attempt=1
    Traceback: backend.search
    TimeoutError: deadline exceeded
2026-05-20 09:10:02 INFO req=b tool=search event=retry attempt=2
2026-05-20 09:10:03 INFO req=b event=finish status=ok
2026-05-20 09:12:00 INFO req=c event=start
2026-05-20 09:12:01 ERROR req=c tool=read event=timeout attempt=1
2026-05-20 09:12:03 ERROR req=c tool=read event=timeout attempt=2
2026-05-20 09:12:04 INFO req=c event=finish status=failed
2026-05-20 09:20:00 INFO req=d event=start
LOG
```

`<<'LOG'` 让 Shell 把中间的多行文字交给 `cat`，最后单独一行 `LOG` 表示输入结束。`>>` 把这段内容接在第一行后面。若光标还在等输入，另起一行键入 `LOG` 并回车。

```bash
wc -l app.log
head -n 2 app.log
tail -n 2 app.log
```

`wc -l` 应得到 **12 行**。`head` 看开头，`tail` 看结尾，`-n 2` 指定两行。开头有 a 和 b 的开始记录，结尾有 c 的结束记录和 d 的开始记录。重复追加过的话，可以从新建临时目录那一步重来。

### 如何用 Linux 查日志

**先读懂一行。** 假设用户提供的请求编号是 b。一次请求可能写下很多行，`req=b` 就是把它们找回来的标记。

```text
2026-05-20 09:10:01  ERROR  req=b  tool=search  event=timeout  attempt=1
发生时间             级别   请求号  调用的工具    发生了什么     第几次尝试
```

先搜报错，再沿同一个请求号找结果。直接从这里查真实项目时，在日志所在目录执行，把文件名和请求号换成实际值。下文的列号与统计结果只适用于上面的样例。

```bash
grep -nF ' ERROR ' app.log
grep -nF ' req=b ' app.log
```

第一条会找出第 3、9、10 行。第二条的输出更重要。

```text
2:2026-05-20 09:10:00 INFO req=b event=start
3:2026-05-20 09:10:01 ERROR req=b tool=search event=timeout attempt=1
6:2026-05-20 09:10:02 INFO req=b tool=search event=retry attempt=2
7:2026-05-20 09:10:03 INFO req=b event=finish status=ok
```

从左到右读这条命令就能换成自己的搜索条件。

| 部分 | 含义 |
| --- | --- |
| `grep` | 找出包含指定内容的行 |
| `-n` | 在每行前面加上原文件的行号 |
| `-F` | 按字面搜索。例如 `app.py` 里的点只匹配点 |
| `' req=b '` | 这个样例里字段两侧有空格，可以避开 `req=b2`。真实记录若以 ID 结尾，要相应调整 |
| `app.log` | 搜哪份文件 |

现在能回答用户了。**b 的第一次调用超时，服务自动重试，三秒后记录成功。** 只看 `ERROR` 就会漏掉最后两行。若要判断用户是否真的收到了回复，还要看客户端记录。

试着把 `b` 改成 `c`，找到它的最后一行。再想想能不能判断 a 和 d 的结果。

> [!success]- 看看判断依据
> c 有两次超时，最后明确写了 `status=failed`。a 和 d 都只有开始记录。只看这份文件，无法判断它们的最终状态。

### 文件太大时，只看需要的部分

| 想做什么 | 输入什么 | 怎么读 |
| --- | --- | --- |
| 分页查看 | `less app.log` | `g` 到开头，`G` 到末尾，`/ERROR` 后回车搜索，`n` 找下一处，`q` 退出 |
| 查看最新记录 | `tail -n 300 app.log` | 输出末尾最多 300 行，打印完就结束 |
| 看报错前后经过 | `grep -nF -C 3 ' ERROR ' app.log` | 前后各带三行。只看前面用 `-B`，只看后面用 `-A` |
| 找第一次报错 | `grep -nF -m 1 ' ERROR ' app.log` | 找到文件里第一处匹配就停 |
| 搜两种级别 | `grep -nE -e ' WARN ' -e ' ERROR ' app.log` | 用两个 `-e` 分别给出条件，匹配任意一个就显示 |

怎样组合命令？中间的竖线叫**管道**，把左边的输出交给右边。先取最后五行，再从这五行里找错误。

```bash
tail -n 5 app.log | grep -F ' ERROR '
```

这次只看到 c 的两条报错。用 `grep -n` 接在管道后，行号会从传进来的第一行重新算。需要原始行号时，直接查文件。

### 统计时先确定单位

```bash
grep -Fc ' ERROR ' app.log
grep -F ' event=finish ' app.log
```

`-c` 数的是匹配行。**三行错误、两个遇到错误的请求、一个最终失败的请求**，这三个数字都对。如果只统计有明确终态的请求，b 成功、c 失败，失败比例是 1/2。不能拿这个比例推断没有终态的 a 和 d。

> [!example]- 想统计多少个不同的请求出过错
> 先看 `awk` 提取的内容，再看去重后还剩几行。`$3` 与 `$4` 分别指按空白分隔后的第三、第四列。
>
> ```bash
> awk '$3 == "ERROR" {print $4}' app.log
> awk '$3 == "ERROR" {print $4}' app.log | sort -u | wc -l
> awk '$3 == "ERROR" {print $5}' app.log | sort | uniq -c | sort -nr
> ```
>
> 第一条输出 b、c、c 对应的三个字段。第二条排序去重再数行，结果是 2。第三条按工具统计，`read` 两次、`search` 一次。`uniq -c` 只合并相邻的重复项，所以前面先排序。
>
> 统计固定打点也可以用 `grep -Fc 'test this data' app.log`。同一行出现两次仍只记一行。字段位置会变时要按实际格式解析，JSON 日志可以看 [[01-课程与知识笔记/01-编程基础与开发工具/01-Python/Python#综合实验|Python 日志实验]]。

### 限定时段并保留堆栈

只看 09:10 到 09:20 之前的事件，可以这样写。

```bash
grep -nE '^2026-05-20 09:1[0-9]:' app.log
```

`^` 表示行首，`[0-9]` 表示一位数字，所以这里覆盖第 10 至 19 分钟。结果只有 8 行。第 4、5 行是第 3 行超时的详细说明，没有自己的时间戳。直接加 `-A 10` 也可能带进下一个请求。

> [!example]- 导出时间段时，怎样连同异常的多行说明一起保留？
> 每次读到新时间，决定是否输出这条事件。后续行没有时间，就沿用上一次的决定。
>
> ```bash
> LC_ALL=C awk -v lo='2026-05-20 09:10:00' -v hi='2026-05-20 09:20:00' '
> /^[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9] [0-9][0-9]:[0-9][0-9]:[0-9][0-9]/ {
>     ts = substr($0, 1, 19)
>     keep = (lo <= ts && ts < hi)
> }
> keep { print NR, $0 }
> ' app.log
> ```
>
> 输出原文件第 2 到 11 行，共 10 行。09:10:00 包含在内，09:20:00 留给下个时间段。这里的日期格式固定、时区相同，且堆栈紧跟在事件后面。若多条请求的输出交错，先用请求 ID 和结构化字段核对。

**练习到这里，你已经可以独立查一条请求。** 接下来想练文件操作，就留在这个目录里。只想查服务，可以直接跳到 [[#服务没响应时先看什么|端口与进程]]。

## 从文件名到实际内容

### 复制、改名和删除

接着用刚才的练习数据。先核对 `pwd` 和 `ls`，确保还在刚建的临时目录下的 `logs` 里。以下会改动文件名，只在自己的练习副本上做。

```bash
cp app.log copy.log
mv copy.log backup.log
ls -l
```

`cp` 复制出另一份内容，`mv` 把复制品改名。此时应看到 `app.log` 和 `backup.log` 两份文件。目标名已经存在时，`cp` 和 `mv` 都可能覆盖它，想先确认可以带上 `-i`。

| 场景 | 可以用的命令 | 要点 |
| --- | --- | --- |
| 建一个空文件 | `touch note.txt` | 文件已存在时通常只更新时间，不能恢复旧内容 |
| 连同上级一起创建 | `mkdir -p reports/may` | 不必先手动建 `reports` |
| 连同子目录一起复制 | `cp -R reports reports-copy` | 这里假定目标还不存在。复制前先看目标位置 |
| 删除一个空目录 | `rmdir reports/may` | 目录非空会拒绝操作，先用 `ls -la` 检查 |
| 删除一个文件 | `rm -i note.txt` | 只在确认要删除自己的临时文件时使用。命令行删除通常不经过废纸篓 |

### 从九个字符算出权限

```bash
chmod 600 backup.log
ls -l backup.log
```

找到开头的 `-rw-------`。第一个 `-` 表示普通文件，目录则会显示 `d`。后面每三位一组，依次是文件所有者、所属组、其他人。

```text
-   rw-   ---   ---
    自己  同组  其他人
     6     0     0
```

`r` 可读记 4，`w` 可写记 2，`x` 可执行记 1。`600` 表示只有所有者有读写权限。`644` 还允许同组和其他人读取。新文件实际权限还受创建程序和 `umask` 影响。

> [!tip]- 明明有文件，服务为什么读不到？
> 服务器上的程序可能用了另一个账号，或者从另一个工作目录启动。用 `id` 看当前身份，`ls -ld . ..` 看当前目录和父目录。目录上的 `x` 表示能穿过它去查找名字。即便文件可读，路径上某层目录缺少搜索权限也会失败。
>
> 给自己写的脚本加执行位可以用 `chmod u+x 脚本名`。读日志通常只需文件可读和目录可进入。先确认服务身份和路径，避免把整个项目都改成 `777`。

### 用两行文字学会控制编辑器

需要在终端里临时修改配置时，可以先用 Vim 写一份排查记录。只查日志时用 `less` 就够了。

1. 在终端输入 `vim result.txt`，按回车。进入后先按 `i`，现在可以打字。
2. 输入 `b ok`，回车，再输入 `c failed`。
3. 按 `Esc` 回到普通模式，输入 `:wq` 并回车，保存并退出。
4. 回到终端，用 `cat result.txt` 核对两行结果。若不想保留这次修改，退出前用 `Esc`、`:q!`、回车。

> [!example]- Vim 里查找和替换怎么用？
> 普通模式下按 `/failed` 再回车，`n` 看下一处，`N` 反向。`:set number` 显示行号，`2G` 跳到第二行，`u` 撤销，`Ctrl+R` 重做。
>
> 试试 `:2,2s/failed/timeout/g`。`2,2` 限制在第二行，`s` 表示替换，结尾的 `g` 表示这一行所有匹配都改。默认设置下省略 `g` 只改每行第一处。`:%s/failed/timeout/gc` 把范围扩到全文，并在每次替换前确认。练习后按 `u` 撤销。
>
> `yy` 复制当前行，`p` 粘贴到下一行，`dd` 剪切当前行。要在当前行下面直接开一行输入，按 `o`。这些按键都从普通模式开始。

### 删掉一个名字之后

复制品、硬链接、软链接看起来都是文件名。只要观察日志改名之后发生了什么，就能分清三者。用上面的练习目录，确认已有 `app.log` 和 `backup.log`。

```bash
ln app.log saved.log
ln -s app.log current.log
ls -li
```

看最左边的编号。`app.log` 和 `saved.log` 应当相同。这个编号叫 inode 号。在同一个文件系统里，编号相同说明它们是同一个文件的两个名字，这叫**硬链接**。`current.log -> app.log` 保存了一条路径，这叫**软链接**。`backup.log` 则是另一份独立的复制品。

模拟服务把旧日志归档，再创建同名的新日志。

```bash
mv app.log app.log.1
ls -li
echo '2026-05-20 09:21:00 INFO req=e event=start' > app.log
tail -n 1 saved.log
tail -n 1 current.log
ls -li
```

| 此时读取 | 末行是谁 | 为什么 |
| --- | --- | --- |
| `app.log.1` 和 `saved.log` | d | 旧文件有两个名字，改名不改变文件编号 |
| `current.log` 和新 `app.log` | e | 软链接每次按路径找目标。改名后到新建前，链接会短暂失效 |
| `backup.log` | d | 复制时就有了独立内容，原文件后续变化不会同步给它 |

相对软链接从**软链接所在目录**找目标。把链接单独搬走后，即使链接里仍写着同一个名字，也可能找不到文件。要再练前面的统计，完整的 12 行仍在 `app.log.1` 里。

### 实时查看与日志轮转

服务会把大日志改名存档，再开始写新的 `app.log`。这叫**日志轮转**。你刚才手动做了一次。

```bash
tail -n 20 -f app.log
```

先显示最后 20 行，再等新内容。练习里没有后台程序继续写，所以显示一行后停在那里是正常的。按 `Ctrl+C` 退出查看。

在使用 GNU 工具的 Linux 上，`tail -f` 默认跟着已经打开的文件。如果你在改名前就打开了它，仍可能在等旧文件。希望按原名重新找到新文件，可以用 `-F`。只关心发布后新出现的报错时，用下面的组合。

```bash
tail -n 0 -F app.log | grep --line-buffered -F -A 10 ' ERROR '
```

`-n 0` 跳过现有内容。`--line-buffered` 让匹配结果尽快显示。想先看看最近发生了什么，把 `0` 换成 `300`。`-A 10` 只多给十行上下文，堆栈可能更长。

**练习收尾**　先退出 `tail` 或编辑器，确认 `pwd` 显示的是最初记下的临时路径下的 `logs`。Mac 上可用 `open ..` 在访达查看上一层目录。确认里面只有自己的练习文件后，回到家目录（`cd ~`），把那一个临时目录移到废纸篓。

## 服务没响应时先看什么

下面的命令用来查自己负责的服务。**临时目录里没有启动服务器**，不需要照着依次执行。先确认哪台主机、哪个服务实例和哪个时间段，再选下面对应的检查。

### 从端口找到进程

假设项目配置要求监听 TCP 8000 端口。先想清楚两件事，访问的是哪台机器，哪个程序在那台机器上等连接。

```bash
hostname
date
ss -ltnp 'sport = :8000'
```

最后一行用于 Linux。在 Mac 本机查同一件事可用 `lsof -nP -iTCP:8000 -sTCP:LISTEN`。读结果时看地址和进程号（PID）。

- **没有找到监听项**　先查配置的端口、启动日志与容器端口映射。宿主机和容器的观察结果可能不同。
- **地址是 `127.0.0.1:8000`**　只监听本机 IPv4 回环地址。`0.0.0.0:8000` 表示监听所有本地 IPv4 地址，外部访问还取决于网络和转发。
- **找到了进程**　核对它是否是预期服务。权限不足时可能看不到进程名。端口有人监听，接口也可能在等数据库或下游服务。

在 Linux 上把下面的 `12345` 换成查到的 PID。`ps` 看一次状态，`top` 持续看变化，按 `q` 退出。

```bash
ps -p 12345 -o pid,ppid,etime,stat,%cpu,%mem,comm
top -p 12345
```

`etime` 是运行了多久，`comm` 是进程名。发布后仍返回旧内容，可以先做 [[01-课程与知识笔记/01-编程基础与开发工具/05-Git与GitHub/Git与GitHub#日常开发与排查|Git 版本检查]]，再查进程的启动时间、实际工作目录和加载的配置。

### 日志不在文件里怎么办

如果服务由 systemd 管理并把输出交给系统日志，在 Linux 上将 `example.service` 换成实际的服务单元名。

```bash
journalctl -u example.service -n 100 --no-pager
journalctl -u example.service --since '2026-05-20 09:10:00' --until '2026-05-20 09:20:00'
journalctl -u example.service -f
```

三行分别看最近记录、指定时段、实时输出。`--until` 包含给定终点。容器化服务则先确认日志是写入文件、输出到容器控制台，还是已转发给日志平台。

### CPU、内存与磁盘

| 看到的现象 | 在 Linux 上先查 | 看结果的哪一部分 |
| --- | --- | --- |
| 服务很慢 | `uptime`、`top` | 持续观察占用。负载高也可能是进程在等待 I/O |
| 可用内存少 | `free -h` | 先看 `available`，结合多次采样和交换活动判断 |
| 写入报空间不足 | `df -h .`、`df -i .` | 一个看所在文件系统的容量，一个看文件节点是否耗尽 |
| 想知道项目有多大 | `du -sh .` | 只统计当前目录树。其他目录或已删除但仍打开的文件也能占磁盘 |

### 目录、权限与传输

#### 运行脚本时文件明明存在，却找不到

先对照 `whoami`、`pwd`、`ls -ld . ..` 和 `ls -l ./app.log`。终端能读到文件时，再核对**服务进程**的账号、启动目录和配置。相同的 `./app.log` 从不同目录出发会读到不同的位置。

#### 远程登录与复制结果

`ssh user@host` 进入远程终端，`exit` 退出。首次连接先核对主机身份。下面两行都在**本机**执行，把用户名、主机和路径换成实际值。`scp` 的顺序一直是「来源、目的地」。

```bash
scp user@host:/path/to/report.txt ./report-from-server.txt
scp ./config.example user@host:/path/to/project/config.example
```

第一行下载报告，第二行上传示例配置。检查目的地有没有同名文件。只带走允许传输的片段，先去掉令牌、用户信息等敏感内容。

## 复盘练习

1. `grep` 找到三条报错，要再找哪一类记录才能判断请求结果？
2. 为什么新打开的 `app.log` 有记录，之前的 `tail -f` 却一直没动静？
3. 如果主机上看不到 8000 端口，下一步会查配置、容器还是数据库？为什么？

> [!success]- 对照自己的排查顺序
> 先按请求号找终态。再从日志路径、文件编号、轮转时间判断两个窗口是否在读同一个文件。端口缺失时，先确认主机、启动配置和容器映射，再沿实际请求去查下游。

学会查日志后，可以把常用的筛选命令存成一个脚本，接着用 [[01-课程与知识笔记/01-编程基础与开发工具/05-Git与GitHub/Git与GitHub#先把一个文件交给本地仓库|Git 管理它的版本]]。

> [!info]- 按命令查手册
>
> **文件与路径**　[bash](https://man7.org/linux/man-pages/man1/bash.1.html) · [hier](https://man7.org/linux/man-pages/man7/hier.7.html) · [ls](https://man7.org/linux/man-pages/man1/ls.1.html) · [cp](https://man7.org/linux/man-pages/man1/cp.1.html) · [touch](https://man7.org/linux/man-pages/man1/touch.1.html)
>
> **权限与链接**　[chmod](https://man7.org/linux/man-pages/man1/chmod.1.html) · [umask](https://man7.org/linux/man-pages/man2/umask.2.html) · [inode](https://man7.org/linux/man-pages/man7/inode.7.html) · [symlink](https://man7.org/linux/man-pages/man7/symlink.7.html)
>
> **查日志**　[grep](https://man7.org/linux/man-pages/man1/grep.1.html) · [awk](https://man7.org/linux/man-pages/man1/awk.1p.html) · [tail](https://man7.org/linux/man-pages/man1/tail.1.html) · [journalctl](https://man7.org/linux/man-pages/man1/journalctl.1.html)
>
> **查服务**　[ss](https://www.man7.org/linux/man-pages/man8/ss.8.html) · [ps](https://man7.org/linux/man-pages/man1/ps.1.html) · [free](https://man7.org/linux/man-pages/man1/free.1.html) · [df](https://man7.org/linux/man-pages/man1/df.1.html) · [du](https://man7.org/linux/man-pages/man1/du.1.html) · [ssh](https://man7.org/linux/man-pages/man1/ssh.1.html)
>
> **Vim**　[启动](https://vimhelp.org/starting.txt.html) · [插入](https://vimhelp.org/insert.txt.html) · [查找](https://vimhelp.org/pattern.txt.html) · [替换](https://vimhelp.org/change.txt.html)

[查日志常用指令 PDF](Linux查日志常用指令指南.pdf) · [[01-课程与知识笔记/01-编程基础与开发工具/00-编程与工具导航|编程与工具导航]] · [[01-课程与知识笔记/02-后端开发与中间件/00-后端与计算机学习顺序|后端资料]] · [[00-学习路线与求职/02-后端与计算机基础/00-学习路线与进度|学习路线]]

