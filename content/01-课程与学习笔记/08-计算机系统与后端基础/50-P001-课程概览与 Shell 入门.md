# P001 · 课程概览与 Shell 入门

[课程目录](课程目录.md) · MIT Missing Semester 2026 · Lecture 1 · [B 站原片 · BV1vyzXB6Eps P1](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1) · [MIT 同讲资料](https://missing.csail.mit.edu/2026/course-shell/)  
视频流 4483.033000 秒 · 依据原片中英硬字幕、演示画面与重点原声，未取得独立 CC · 2026-12-28

在终端输入 `Missing Semester`，Bash 却只抱怨找不到 `Missing`。同一堂课最后，`lecture.sh` 明明列在当前目录里，也不能靠输入名字直接运行。要解释这两次失败，得知道 Shell 怎样拆词、寻找程序、连接数据以及判断成败。

[读命令](#谁在解释输入) · [找文件](#从起点到筛选结果) · [拼数据](#让小程序接力) · [写脚本](#让退出状态决定下一步)

## 谁在解释输入

**课堂** [00:00:24–00:02:10](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=24) [00:07:17–00:11:08](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=437)　三位讲师把很多人做项目时碰巧学到的工具知识集中起来教。目标是碰到新任务能自己组合工具。终端负责收发字符，Shell 是读取命令的程序。课程用 Bash，Mac 上也常见 zsh。二者的语法有交集，写脚本时要说清由谁解释。

### 同样一行输出可能来自不同的参数

**课堂** [00:13:42–00:18:26](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=822)　提示符后的第一个词通常指定命令，后面是参数。`Missing Semester` 让 Shell 查找 `Missing`，`Semester` 只是一个参数。`date` 不带参数也能给出日期。`echo hello world` 和 `echo "hello world"` 很容易让人误以为引号无用，因为 `echo` 会在相邻参数之间补空格。

**补充实测**　以下在本地 Bash 的新临时目录做。若切换失败就停下，各讲练习目录互不共用。读到 `$` 时先分清它是提示符的一部分还是变量展开符号。

```bash
lab=$(mktemp -d "${TMPDIR:-/tmp}/mit01.XXXXXXXX") && cd "$lab" && pwd
printf '<%s>\n' hello     world "hello     world"
```

`printf` 每个参数打印一行，依次得到 `<hello>`、`<world>`、`<hello     world>`。前一组空格分隔了两个词，后一组是一个参数里的数据。处理 `My Photos` 这类路径，可写 `"My Photos"` 或 `My\ Photos`。双引号保留变量展开，单引号通常原样保留内容。后面 `awk` 的 `$2` 就要留给 awk 自己解释。

![同样的输出，参数边界不同](figures/P001/words.svg)
[00:13:42–00:18:26](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=822)　补充示意。沿引号下方的连线数参数，第二行只有一个参数。换用上面的 `printf`，每个尖括号对才对应一个实参。

**查用法** [00:19:55–00:21:10](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=1195)　课堂打开 `man echo`，在分页器里用 `/` 搜索、`q` 退出。手册描述的外部程序和实际运行的内建命令可能不同。在 Bash 先用 `type echo` 确认，若是内建可用 `help echo`。

### 在哪个目录找什么

![从根目录进入 bin 后第二次相对切换失败](figures/P001/relative-bin.png)
[00:23:20–00:24:20](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=1400)　第一次 `cd bin` 从 `/` 到 `/bin`。再执行一次寻找的是 `/bin/bin`，报错后提示符仍显示 `/bin`。

**课堂** [00:24:20–00:27:12](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=1460) [00:29:00–00:31:50](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=1740)　`pwd` 或 `echo "$PWD"` 检查起点。`/` 起头的绝对路径固定，从当前目录出发的相对路径会随 `cd` 变化。`.` 是本层，`..` 是父目录，`~` 通常展开为家目录。`cd` 必须改变当前 Shell 的状态，单独启动一个子程序去改它自己的目录影响不到父进程。

在练习目录执行 `mkdir bin`、`cd bin`，再试一次 `cd bin`。本机第二次报找不到目录，`pwd` 仍以 `/bin` 结尾。用 `cd ..` 回练习目录。若报错后还盲目执行后续写入，就可能写到意外的位置。把依赖切换成功的步骤用 `&&` 连起来。

**找程序是另一个问题。** 对不含斜线的外部命令，Shell 沿 `PATH` 中以冒号分隔的目录搜索。课堂 `which -a sh` 显示两个路径，`-a` 用于列出多个候选。Bash 的 `type -a` 还可显示内建等解析结果。`./lecture.sh` 指定了路径，跳过这次按名搜索。让任意当前目录抢先提供一个叫 `ls` 的程序会有风险，讲师在 [01:13:30–01:14:09](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=4410) 专门解释了这一点。

![给出路径和只给名字，查找路线不同](figures/P001/search.svg)
[00:29:00–00:31:50](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=1740)　补充示意。假设当前目录有脚本，两个搜索目录中都没有。下排直接定位当前文件，之后仍要检查执行权限和脚本依赖。

## 从起点到筛选结果

**课堂** [00:33:00–00:35:50](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=1980) [00:37:00–00:42:10](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=2220)　`ls` 看名字，`cat` 读内容，`head` 和 `tail` 看头尾。`sort` 通常按字符比较，因此 `31` 会排在 `4` 前面。要按数值比较可用 `sort -n`。`uniq` 只合并**相邻**的相同行。讲师还在课程资料中递归搜 `grep`，结果连讲解 grep 的旧字幕也命中，说明搜索范围本身就是一个条件。

**隔离实测**　预测两种去重是否留下相同的行。下例只创建自己的小样本。

```bash
printf '%s\n' 3 3 31 4 3 > data
uniq data
sort -u data
mkdir a
echo TODO > 'a/a b.md'
find . -type f -name '*.md' -exec grep -l TODO {} \;
```

第一组输出依次为 3、31、4、3，末尾的 3 离开了第一组。第二组为 3、31、4。最后得到一行 `./a/a b.md`，含空格的路径仍作为一个参数交给 `grep`。

![合并连续的段，还是合并所有同值行](figures/P001/runs.svg)
[00:34:41–00:34:57](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=2081)　补充示意。先沿上排看最后一个 3，它与前两个 3 被隔开。下排排序后，三个 3 才落在同一段。

**课堂拆解** [00:43:10–00:47:10](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=2590) [00:48:05–00:51:40](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=2885)　讲师在下载目录先按类型和名字选文件，再按时间或尺寸筛选，列出约 260M 和 1.2G 的大文件。最后回到课程目录按深度找包含 TODO 的 Markdown。

- `find .` 从当前目录走访，`-type f` 留普通文件。`-name '*.md'` 的引号防止外层 Shell 提前展开通配符。`grep` 的模式作用于内容，`grep -l` 则只打印命中的文件名。`{}` 代表当前路径，转义过的分号结束 `-exec`，避免 Shell 把它当成自己的分隔符。
- 在课上的工具中，`-mtime +30` 按经过的完整天数判断，`-size +100M` 按尺寸筛选。`-maxdepth 0` 只看起点，设为 1 才看直接子项，2 才能命中 `./a/a b.md`。把全局深度选项放在起点之后、各测试之前。不同系统的 `find` 扩展有差异。
- 讲师展示了 `sed` 替换后如何从差异中识别被改的文字。`s/grep/jon/g` 对每行的全部匹配动手。`-i` 可能原地修改文件且在 macOS 与 GNU 上用法有差别。初学先让结果打印到屏幕。课上带删除动作的长命令被中断，核对名单和执行修改应分开做。

![从起点算深度，命中文件还要检查内容](figures/P001/depth.svg)
[00:48:05–00:51:40](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=2885)　补充示意。沿目录树往下走两条边才能到达含空格的文件名。深度只设为 1 时，内容检查根本没有机会运行。

## 让小程序接力

**课堂** [00:51:35–00:53:30](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=3095)　`awk '{print $2}'` 在三行 `a b c`、`d e f`、`g h i` 中取出 b、e、h。加 `-F,` 后第二列全空。没有逗号时整行是第一列，字段不存在并不一定报错。本机用 `awk -F, '{print "[" $2 "]"}'` 观察到三行 `[]`。处理真实数据之前先看一个分隔符样本。

![第二列去哪了](figures/P001/fields.svg)
[00:51:35–00:53:30](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=3095)　据课堂例子重绘。相同的五个字符，空白分隔能得到三个字段。改用逗号后整行只占一个字段，第二个位置空着。

**课堂** [00:53:30–00:59:10](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=3210)　讲师想从断开连接的记录里统计最常出现的用户名，再拼成一行。课堂远端调用被中断，未据此断言统计结果。下面完全在本地用虚构数据做同样的变换，取前两名方便手算。

```bash
printf '%s\n' 'Disconnected from user ana port 8' \
  'Disconnected from user bo port 5' 'ok' \
  'Disconnected from user ana port 6' > events
grep 'Disconnected from' events |
  sed -E 's/.*user ([^ ]+) port.*/\1/' |
  sort | uniq -c | sort -nk1,1 | tail -n 2 |
  awk '{print $2}' | paste -sd, -
```

**实测与推导**　竖线把前一个命令的标准输出送给下一个的标准输入。可以逐次截到一段末尾运行，别留下悬空的竖线。

| 截到哪里 | 还剩什么 | 为什么需要这一步 |
| --- | --- | --- |
| `grep` | 三条断开记录 | 排除 `ok` |
| `sed -E` | ana、bo、ana | 括号捕获一个不含空格的名字，`\1` 取第一组。输入若不符合模板，未匹配行会原样留下 |
| `sort` 再 `uniq -c` | 2 ana、1 bo | 同一个名字靠在一起才能得到总次数。省掉 `-c` 就没有频数可排序 |
| `sort -nk1,1` 再 `tail` | 1 bo、2 ana | 按第一列数值升序，取末尾两行。入选的是高频项，顺序仍是升序 |
| `awk` 再 `paste` | `bo,ana` | 仅保留第二列，按逗号串联。本机输出与手算一致 |

![名字如何变成带频次的排名](figures/P001/pipe-count.svg)
[00:58:29–00:59:09](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=3509)　补充示意，采用上面四条虚构日志。跟着两个蓝色的 ana 走，先把它们排到一起，再合成一条计数。右端按频次升序读。

把最后的 `tail -n 2` 改成 `tail -n 1`，保留下来的是 `2 ana`。想打印第一名时，先看排序方向，再决定从哪端取。

**课堂** [00:59:05–01:01:45](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=3545)　`date > thedate.txt` 把输出写进文件，原内容会被截断。`date >> thedate.txt` 追加一行。`cat thedate.txt` 把路径当参数，`cat < thedate.txt` 则由 Shell 打开文件交给标准输入。`sort < thedate.txt` 换了处理程序，输入来源不变。普通管道不包含标准错误。

![重定向从左向右，复制的是当时的去向](figures/P001/streams.svg)
[00:59:05–01:01:45](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=3545)　补充示意。用 `1` 表示标准输出，`2` 表示标准错误。先看中间一列，第二行复制时 1 还连着终端。图中的复制操作也出现在课堂测试循环中。

**补充实测**　让同一个命令分别向 1、2 写入 `OUT`、`ERR`。按上排写，文件里依次有两行。按下排写，文件里只有 `OUT`，`ERR` 留在原终端。`2>&1` 完成时不会留下一个以后跟着 1 变化的引用。

## 让退出状态决定下一步

**课堂** [01:01:20–01:05:20](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=3680) [01:06:10–01:08:30](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=3970)　Shell 用退出状态判断条件。零表示成功。`grep` 有匹配时打印匹配行并返回零，无匹配返回 1，错误也会使普通 `if` 走失败分支。课上 `if grep 2026 thedate.txt` 先打印两条日期，才进入 `then`。如果永远检查同一份不变的文件，`while` 会不断成功，循环内等待只能放慢速度。

**本机小实验**　用固定年份避免依赖今天的日期。方括号测试要留出空格，`$(...)` 用命令的输出生成循环项。

```bash
printf '2026\n' > thedate.txt
printf '2026\n' >> thedate.txt
if grep 2026 thedate.txt; then echo yes; fi
for i in $(seq 1 2 10); do echo "$i"; done
```

先输出两次 2026 和一次 yes，再输出 1、3、5、7、9。`[ -f thedate.txt ]` 测试是否为普通文件，`[ "hello" = "world" ]` 测试字符串相等，后一个条件失败。`[` 是命令形式，`]` 是它要求的最后一个参数。

### 为什么测试脚本只留下最后一轮日志

![讲师脚本里的后台任务、进程号、重定向和测试循环](figures/P001/test-loop.png)
[01:09:05–01:10:20](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=4145)　读 `while` 那行，测试命令本身就是条件。只有它成功才打印通过并增加轮次。右边的 `2>&1` 让错误输出跟到已经打开的日志文件。

**课堂**　讲师在分布式系统课碰到约百次才出现一次的故障。脚本意图是用 `&` 在后台启动压力任务，`$!` 记下它的进程号，按秒生成日志文件名，每轮测试用 `>` 覆盖同一文件。失败时退出循环、停止后台任务、展示日志，因此要保留的是失败那一轮。若希望看失败前后的过程，覆盖写就不够了。

**失败分支** [01:10:15–01:14:25](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=4215)　屏幕首行是 `#!/bin/sh`，编辑器也提示 `pipefail`、`((RUN++))` 等写法有兼容性问题。`set -euo pipefail` 意在对许多未处理失败、未定义变量和管道失败更敏感，循环条件本身的失败属于预期判断。直接执行还涉及执行权限，现场先遇到 `Permission denied`。即使补了执行位，屏幕仍报 `stress: command not found`，随后停止任务时找不到进程。因此不能把这段演示当作一次成功的压力测试。

**隔离替代，已实测**　不运行真实负载。用第三轮固定失败模拟，设置上限以便任何结果都能结束。

```bash
run=1
while [ "$run" -le 4 ]; do
    if [ "$run" -eq 3 ]; then
        echo "failed $run" > last.log
        break
    fi
    echo "passed $run" > last.log
    run=$((run+1))
done
cat last.log
```

最后只有 `failed 3`。若把两处 `>` 都改成 `>>` 并从空文件开始，就会保留前两轮成功和第三轮失败。课末 [01:14:08–01:14:43](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=4448) 建议回到讲义和练习继续试。最有用的检查是改一个输入，先写出哪一步的输出或返回值会先发生变化，再运行那一步。

![同一份日志的三次快照](figures/P001/last-log.svg)
[01:09:44–01:10:04](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=4184)　补充示意。沿上排看覆盖写怎样丢掉前两轮。下排只改为追加写，从空文件开始，第三轮失败后仍能回溯前两轮。
