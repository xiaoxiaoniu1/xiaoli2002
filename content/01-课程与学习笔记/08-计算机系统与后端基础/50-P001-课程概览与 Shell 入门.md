# P001 课程概览与 Shell 入门

- **原片链接**：[MIT Missing Semester IAP 2026 P1（BV1vyzXB6Eps）](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1)
- **BV 号与分 P**：`BV1vyzXB6Eps` · P1
- **原片时长**：`01:14:44`（4484 秒）
- **字幕与资料**：原片内置硬烧中英双语字幕，并对照 2026 官方课程讲义（*Course Overview + Introduction to the Shell*）核实全部命令与边界条件
- **生成日期**：2026-12-29
- **资源目录**：`figures/P001`
- **课程导航**：[课程目录](课程目录.md) ｜ 下一讲：[P002 命令行环境](P002-命令行环境.md)

![原视频封面](figures/P001/p001_cover.jpg)

---

## 一、为什么需要 Shell：课程定位与文本接口的表达力

计算机科学课程擅长教算法与系统原理，却很少系统讲授日常计算工具链。MIT Missing Semester（IAP 2026）由 MIT 校友 Anish、Jon 和 Jose 联合讲授，全课共 9 节 1 小时讲座，旨在补齐这块缺失的实践拼图（[00:00:00–00:07:35](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=0)）。

图形界面（GUI）、语音与 LLM 能覆盖约 80% 的常规需求，但存在根本边界：**界面没提供的按钮你按不到，也无法把互不兼容的图形软件随意串成自动化流水线**。要释放操作系统的全部能力，必须落回最底层的文本接口：**Shell**（[00:07:35–00:14:30](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=455)）。

> [!important]
> **Terminal（终端）与 Shell（解释器）的区别**：
> - **Terminal** 是负责显示字符与接收键盘输入的图形窗口（如 macOS Terminal 或 Linux 快捷键 `Ctrl + Alt + T`）。
> - **Shell** 是终端内解析并执行命令的程序。Linux/macOS 以 **Bash** 最通用（`zsh`/`fish` 体验更好但可移植性不如 Bash）；Windows 的 `cmd`/PowerShell 属另一套语法，本课建议使用 **WSL** 或 Linux 虚拟机。

只要打开 Unix Shell（`echo $SHELL` 返回 `/bin/bash` 或 `/bin/zsh`）即可复现本讲全部操作。终端首先给出**命令提示符（prompt）**，例如课堂演示机：

```text
[jon@xos:~]$
```

四段符号分别表示：用户 `jon`、主机名 `xos`、当前工作目录（CWD）`~`（家目录 `/home/jon`），末尾 `$` 表示普通用户（切换为超级用户 `root` 时通常变为 `#`）。

---

## 二、命令解析、引号转义与查阅手册

输入 `date` 回车，Shell 运行对应程序打印时间（`Mon Jan 12 13:51:42 EST 2026`）后返回提示符。带参数的命令最容易踩坑在**分词与引用**（[00:14:30–00:20:30](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=870)）：Shell 默认按空白字符（空格、制表符）切词，首词为程序名，其余词作为独立参数（类比 Python 的 `sys.argv[1:]`）传入。若目录名或字符串本身含空格（如 `My Photos`），直接输入就会被拆成多个参数。

![命令行空白分词与引号转义对比](figures/P001/p001_01_echo_quoting_escaping.jpg)
[00:16:00–00:20:10](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=960) 读图：无引号时多个空格被折叠为单个空格（拆成两个参数），而双引号包裹或反斜杠逐个转义空格后，所有内部空格作为单一参数被完整保留。

对照图中五次实测：

1. `echo hello world` 与 `echo hello      world` 均输出 `hello world`——Shell 先按连续空白切词，`echo` 收到两个参数 `["hello", "world"]` 后默认用单空格拼接。
2. `echo "hello      world"` 抑制空白分词，传入单个参数，中间 6 个空格原样保留。
3. `echo hello\ \ \ \ \ world` 用反斜杠 `\` 转义紧随其后的单个空格，取消其分隔功能，效果等同双引号（同理 `My\ Photos` 等价于 `"My Photos"`）。

> [!warning]
> **单引号、双引号与嵌套陷阱**：
> 课堂演示 `echo 'jon's world'`（[00:20:05](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=1205)）时，单词中的撇号提前闭合了前两个单引号，末尾单引号悬空导致终端换行等待补全。**补充说明**：Bash 中单引号 `'...'` 为强引用，禁止变量与转义展开且内部无法直接转义单引号；双引号 `"..."` 为弱引用，保留空格但允许 `"$PWD"`、`"$(date)"` 展开；需同时含字面量 `$` 与换行时可用 ANSI-C 引用 `$'line1\n\$literal'`。

查阅命令选项不必死记硬背：入门首选 `man`（manual，如 `man date` 或 6994 行的 `man bash`，按 `/` 搜索、`q` 退出，[00:20:30–00:22:30](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=1230)）。快速看摘要可用 `--help`、`tldr`（高频范例）或 LLM，但核对精确退出码与边界行为仍以本地 `man` 为准。

---

## 三、文件系统导航、内置命令与 `$PATH` 查寻顺序

文件命令省略路径时默认作用于当前工作目录，可用 `pwd` 或 `echo $PWD` 确认位置。Unix 文件系统是以 `/` 为根的单根树：以 `/` 开头的是**绝对路径**（无论身处何地都指向同一位置）；不以 `/` 开头的是**相对路径**（从当前目录出发，`.` 表当前目录，`..` 表父目录，`~` 表家目录）。

课堂在 `/` 下执行 `cd bin` 进入 `/bin` 后，再敲相同的 `cd bin` 立刻报错 `bash: cd: bin: No such file or directory`（[00:23:05–00:24:15](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=1385)），因为此时解析的是 `/bin/bin` 而非根目录 `/bin`。输入长路径时可按 `<TAB>` 自动补全（例如 `cd b` 连按两次 `<TAB>` 列出 `bin/ boot/`，[00:28:05](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=1685)）。

![相对路径与特殊目录符号导航演示](figures/P001/p001_02_cd_relative_paths.jpg)
[00:23:30–00:27:15](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=1410) 读图：在 `/` 下 `cd ..` 仍停留在 `/`；`cd bin/../bin/././../bin` 折返后落回 `/bin`；最后 `cd ~` 回家目录、`cd ~/..` 抵达 `/home`。

> [!note]
> **为什么 `cd` 必须是 Shell 内置命令而非独立程序？**（结合官方习题解析）
> 运行 `which cd` 找不到对应文件。因为外部程序是在 Shell 派生的**子进程**中运行的，子进程独立维护自己的工作目录，哪怕调用 `chdir()` 也无法反向修改父进程（Shell）的工作目录，退出后变更即消失。因此 `cd` 必须内建（builtin）在 Shell 自身进程中执行。

输入 `date` 或 `rustc` 等不含 `/` 的命令名时，Shell 会按**从左到右的顺序**扫描环境变量 `$PATH` 中以冒号 `:` 分隔的目录列表，首次找到同名且可执行的文件即运行并停止搜索（[00:28:30–00:32:15](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=1710)）。

![环境变量 PATH 与 which -a 搜索优先级演示](figures/P001/p001_03_path_and_which_order.jpg)
[00:29:00–00:32:15](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=1740) 读图：`$PATH` 中 `/home/jon/.nix-profile/bin` 排在 `/run/current-system/sw/bin` 之前，因此 `which -a sh` 虽列出两处命中，系统默认只执行排在第一位的用户级 `sh`。

借助 `which` 可直接透视查找链：`which date` 显示真实路径（也可直接敲完整路径绕过 `$PATH` 执行）；多版本环境冲突时用 `which -a <cmd>` 排查是否被靠前目录“遮蔽”；用 `ls` 列出 `$PATH` 目录（如 `ls /bin`）即可一览系统全部可用命令（[00:33:05](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=1985)）。

---

## 四、命令行核心工具箱：过滤、替换、查找与列解析

Unix 哲学推崇“每个程序只做好一件事，并能通过纯文本流相互衔接”。本讲集中演示了日常数据处理与代码排查中最高频的八个工具，并在现场逐一暴露了初学者最常踩的默认行为陷阱（[00:33:30–00:54:30](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=2010)）。

### 1. 基础查看、排序、去重与行搜索

常用轻量工具包括 `cat`（打印全文）、`head -n` / `tail -n`（截取头尾行）、`sort`（排序）与 `uniq`（去重）。课堂用测试文件 `data` 暴露了两个高频默认陷阱（[00:33:30–00:37:30](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=2010)）：

![sort 默认按字典序而非数值排序演示](figures/P001/p001_04_sort_lexicographic.jpg)
[00:33:50–00:34:35](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=2030) 读图：加入 `31` 后 `sort data` 将 `31` 紧排在 `3` 之后、后续 `4` 之前，说明 `sort` 默认按字典序逐字符比较，按数值排序需加 `-n`。

![uniq 仅消除相邻重复行与 sort -u 提示](figures/P001/p001_05_uniq_consecutive_dedup.jpg)
[00:34:40–00:35:30](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=2080) 读图：`uniq data` 输出中 `3` 与 `4` 因不相邻而未被合并；全局去重必须先排序再 `uniq`，或直接用 `sort -u`。

按内容检索使用 `grep pattern file`：它默认做正则子串匹配，故 `grep 3 data` 会同时命中 `3` 和 `31`（[00:37:05](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=2225)）；跨目录检索加 `-r`（如 `grep -r "TODO" .`）。

### 2. 流编辑器 `sed`：程序化批量替换

`sed`（stream editor）内置文本编辑语言，最常用的是替换命令 `s`（[00:39:05–00:43:30](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=2345)）：

```bash
# -i 原地修改原文件；s/模式/替换/g 替换每行中全部匹配项（省略 g 仅替每行首次）
sed -i 's/pattern/replacement/g' file
```

![sed 原地批量替换结合 git diff 核验与回滚](figures/P001/p001_06_sed_inplace_and_git_diff.jpg)
[00:39:20–00:43:20](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=2360) 读图：`git diff` 验证了 `sed -i 's/grep/jon/g'` 的替换范围，下方演示复杂正则替换后用 `git reset --hard` 一键回滚。

> [!warning]
> **原地修改安全习惯与平台差异**：执行 `sed -i` 前建议先去 `-i` 预览或在 Git 保护下操作。**补充说明**：macOS 的 BSD `sed` 要求 `-i` 后必跟备份后缀（不留备份需写 `sed -i '' '...' file`），而 Linux 的 GNU `sed` 可直接写 `-i`。

### 3. 递归文件查找器 `find` 与 `-exec` 批量联动

`find` 按文件名、类型、大小、修改时间等元信息递归遍历目录树，并可用 `-exec` 对命中文件直接触发命令（[00:43:30–00:52:30](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=2610)）：

```bash
# 1. 查找 30 天前修改过的普通 ZIP 文件
find ~/Downloads -type f -name "*.zip" -mtime +30
# 2. 查找大于 100MB 的文件并用 ls -lh 列出体积
find ~/Downloads -type f -size +100M -exec ls -lh {} \;
# 3. 找出含 "TODO" 的 Markdown 文件名（grep -l 只打印文件名）
find . -name "*.md" -exec grep -l "TODO" {} \;
```

![find 按修改时间、体积筛选与 -exec 批量执行演示](figures/P001/p001_07_find_filters_and_exec.jpg)
[00:44:00–00:50:30](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=2640) 读图：`-size +100M -exec ls -lh {} \;` 命中 260M 与 1.2G 两个文件；第三条输入 `-exec rm` 后讲师刻意按 `^C` 取消，强调批量删除前必须先预览。

三个易错细节：（1）`-name "*.zip"` **必须加引号**，防止 Shell 在当前目录提前展开 `*.zip` 破坏递归匹配；（2）`-exec` 中 `{}` 代表当前命中路径，结尾分号须转义为 `\;` 防止被 Shell 截断命令；（3）全局选项（如 `-maxdepth 1`）必须写在 `-name` 等测试条件**之前**，否则会触发 `find` 警告（[00:51:05](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=3065)）。

### 4. 列解析器 `awk` 与现代 CLI 对照

`awk` 专为按列解析与聚合设计，默认按空白切分每行（`$0` 为整行，`$1`/`$2` 为第 1、2 列），可用 `-F,` 指定逗号等自定义分隔符（[00:52:30–00:54:30](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=3150)）。如下节首图所示，对空格分隔的 `a b c` 执行 `awk -F, '{print $2}'` 会输出空行，而 `'{print $1}'` 则输出整行。

| 传统 POSIX 工具 | 现代推荐替代 | 核心改进 | 选用权衡 |
| :--- | :--- | :--- | :--- |
| `man` | `tldr` | 直出高频实用范例 | 查退出码与边界仍看 `man` |
| `cd` | `zoxide`（`z`） | 记忆高频路径模糊直达 | 脚本中仍须用 `cd` |
| `ls` | `eza` | 彩色图标、Git 状态与树形展示 | 适合人眼浏览，脚本忌用 |
| `cat` | `bat` | 语法高亮、行号与分页滚动 | 纯流拼接用 `cat` |
| `grep` | `ripgrep`（`rg`） | 极速、默认递归并忽略 `.gitignore` | 精简服务器常未预装 |
| `find` | `fd` | 语法直观、默认忽略隐藏文件 | 复杂 `-exec` / 可移植脚本用 `find` |

---

## 五、管道 `|`、流重定向与端到端 SSH 日志分析

单个工具的能力有限，Shell 真正的威力来自**流（Stream）模型**。类 Unix 系统中每个运行的程序启动时都会自动挂载三条标准数据流：

- **标准输入（stdin，文件描述符 `0`）**：默认连接键盘。大多数文本工具在未指定文件名参数时，会自动从 stdin 读取数据。
- **标准输出（stdout，文件描述符 `1`）**：默认连接终端屏幕，承载正常结果。
- **标准错误（stderr，文件描述符 `2`）**：默认也连接终端屏幕，但与 stdout 彼此独立，专门承载告警与报错信息，防止错误日志污染正常输出数据流。

### 1. 用管道 `|` 串联 7 步 SSH 攻击日志分析

管道符 `|` 是 Bash 语言的核心连接件：它把左侧程序的 **stdout** 直接接入右侧程序的 **stdin**，让多个简单程序像工厂传送带一样实时协作（[00:54:30–01:00:30](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=3270)）。课堂展示了下面这条一行统计远端服务器 SSH 暴力破解 Top 10 用户名的真实流水线：

```bash
# 从远端主机抓取上次启动的 sshd 断开日志，提取用户名并按出现频次输出前 10 名
ssh myserver 'journalctl -u sshd -b-1 | grep "Disconnected from"' \
  | sed -E 's/.*Disconnected from .* user (.*) [^ ]+ port.*/\1/' \
  | sort | uniq -c \
  | sort -nk1,1 | tail -n10 \
  | awk '{print $2}' | paste -sd,
```

![awk 列提取对比与 7 步 SSH 日志分析完整管道](figures/P001/p001_08_awk_and_ssh_pipeline.jpg)
[00:52:40–00:59:30](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=3160) 读图：上半部分展示 `awk '{print $2}'` 与 `-F,` 在空格分隔数据上的输出差异；底部命令行完整呈现了从 `ssh tsp` 到 `paste -sd,` 的 7 级管道拼接。

我们沿着数据流把每一步的输入与状态变换走一遍（课堂现场因讲师远端服务器 `tsp` 暂时宕机未回传实时结果，下述示例输出依据 2026 官方讲义核实）：

1. **`ssh myserver 'journalctl -u sshd -b-1 | grep "Disconnected from"'`**：登录远端服务器并把日志过滤前置在远端执行（减少网络传输量），只回传包含 `Disconnected from` 的连接断开日志行（例如 `... Disconnected from authenticating user root 1.2.3.4 port 54321 ...`）。
2. **`sed -E 's/.*Disconnected from .* user (.*) [^ ]+ port.*/\1/'`**：开启扩展正则 `-E`，用捕获组 `(.*)` 精准抠出 `user` 与 IP 地址（`[^ ]+` 表示一段非空字符）之间的用户名，再用反向引用 `\1` 替换掉整行，结果流中每行只剩一个纯用户名（如 `root`、`admin`、`root`）。
3. **`sort | uniq -c`**：先通过 `sort` 把相同的用户名聚集到相邻位置，再用 `uniq -c`（count）去重并在每行前加上出现次数，输出形如 `  42 admin`、` 185 root`。
4. **`sort -nk1,1 | tail -n10`**：按第 1 列（`-k1,1`）的**数值大小**（`-n`）升序排列，再用 `tail -n10` 取出频次最高的末尾 10 行。
5. **`awk '{print $2}' | paste -sd,`**：`awk` 丢弃第 1 列的计数值、只保留第 2 列的用户名；`paste -sd,` 将 10 行串行（`-s`）合并为单行，并以逗号（`-d,`）分隔，最终输出：
   ```text
   postgres,mysql,oracle,dell,ubuntu,inspur,test,admin,user,root
   ```

> [!quote]
> **课堂追问（[00:58:25–00:58:50](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=3505)）**：
> - **学生**：如果调用 `uniq` 时不加 `-c`，后面也省掉 `awk`，这条命令还能工作吗？
> - **Jon**：不行。去掉 `-c` 后你只会得到去重后的唯一用户名清单，完全丢失了每个名字的出现频次，后续也就无从按热度排序选出 Top 10 了。

这条追问恰好揭示了管道设计的本质：**每一步不仅要关心当前想要什么，还要关心下游阶段依赖什么中间字段**。`uniq -c` 临时注入频次列服务于 `sort -nk1,1`，排序选出前十后，再由 `awk '{print $2}'` 剥离掉不再需要的计数列。

### 2. 流重定向（`>`、`>>`、`<`、`2>&1`）与 `tee` 分流

管道连接的是“程序到程序”，而**重定向（Redirection）**连接的是“程序到文件”（[01:00:30–01:01:30](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=3630)）：

- `cmd > file`：将 stdout 重定向写入 `file`。若文件已存在，会**先清空截断原内容再覆写**；若不存在则自动创建。
- `cmd >> file`：将 stdout **追加（append）**到 `file` 末尾，保留原有内容。
- `cmd < file`：将 `file` 的内容作为 `cmd` 的 stdin 输入（例如 `sort < thedate.txt`）。
- `cmd > out.log 2>&1`：合并标准错误与标准输出。**顺序至关重要**：Shell 从左到右解析重定向，先让描述符 `1`（stdout）指向 `out.log`，再让 `2`（stderr）指向 `1` 当前所指之处，从而使两者汇入同一文件；若反过来写成 `2>&1 > out.log`，则 `2` 会先指向屏幕，`1` 再转向文件，报错信息仍留在屏幕上。

![输入重定向与覆盖追加输出重定向实测](figures/P001/p001_09_stream_redirection_modes.jpg)
[01:00:30–01:01:25](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=3630) 读图：连续两次 `date >thedate.txt` 后文件始终只剩最新 1 行（证明 `>` 覆写）；改用 `date >>thedate.txt` 后，`cat` 输出同时保留了 `14:37:15` 与 `14:37:21` 两行（证明 `>>` 追加）。

有时我们既想把完整输出落盘保存，又想在终端继续查看或接入下游过滤。讲义为此引入了形如 T 型三通水管的 `tee` 命令——它把收到的 stdin **同时写给指定文件和 stdout**：

```bash
# 既把全部冗长日志保存到 verbose.log，又只把包含 CRITICAL 的行筛到屏幕
verbose_cmd | tee verbose.log | grep CRITICAL
```

> [!warning]
> **延伸剖析：为什么 `sudo echo 3 > /etc/demo.conf`（或写入 `/sys/...` 内核设备文件）会报 `Permission denied`？**
> 这是权限边界与 Shell 重定向执行时序叠加导致的经典故障（属本节机制的延伸应用，非 2026 原片现场演示）。当你在终端敲下 `sudo echo 3 > /sys/class/backlight/.../brightness` 时，**重定向符号 `>` 是由当前普通用户的 Shell 抢在启动 `sudo` 进程之前解析并打开目标文件的**。普通用户对系统受保护文件（包括 Linux `/sys` 下的虚拟硬件参数文件）没有写权限，因此 `open()` 阶段直接失败，提权后的 `sudo` 甚至根本来不及运行！
> **正确修复**：用管道配合提权后的 `tee`——`echo 3 | sudo tee /sys/class/backlight/.../brightness`（若需追加而非覆写，加 `-a` 写为 `sudo tee -a`）。此时普通用户只需执行无害的 `echo 3`，真正以 `root` 身份打开并写入目标文件的是管道右侧由 `sudo` 启动的 `tee` 进程。

---

## 六、把 Shell 当编程语言：条件、循环、命令替换与 `[` 的真相

Bash 不只是逐条敲命令的启动器，它本身就是一门完备的脚本语言，具备变量、条件分支、循环与函数（[01:01:30–01:08:30](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=3690)）。但它与 Python、Java 等通用语言有一个截然不同的底层设计：**控制流判断的真假并非布尔值 `True`/`False`，而是命令执行完毕后返回的退出状态码（Exit Status，保存在特殊变量 `$?` 中）**。

在 Unix 约定中，**退出码为 `0` 代表成功（真），任何非 `0` 值（1–255）代表失败或特定错误码（假）**。这一反直觉设计非常合理——成功只有一种，失败却有多种原因需要不同错误码区分。

1. **条件分支 `if ...; then ...; else ...; fi`**：
   ```bash
   # grep 找到匹配行时返回退出码 0，从而触发 then 分支
   if grep 2026 thedate.txt; then echo "it's 2026"; fi
   ```
   每条命令的退出码含义见其 `man` 手册 `EXIT STATUS` 节。单行快捷写法可用短路逻辑 `&&`（前一条成功才执行后一条）与 `||`（前一条失败才执行），例如 `[ -d ~/mydir ] || mkdir ~/mydir`。
2. **`while` 与 `for` 循环**：
   - 课堂演示了 `while grep 2026 thedate.txt; do echo "it's still 2026"; date > thedate.txt; sleep 10; done`（[01:03:05–01:04:05](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=3785)）：只要 `grep` 持续返回 0，循环就会每隔 10 秒刷新文件并打印提示，直到跨年或按 `Ctrl+C`（终端回显 `^C`）终止。
   - `for varname in a b c d; do echo "$varname"; done` 则依次把列表中的每个词赋给变量 `varname` 并执行循环体。
3. **命令替换（Command Substitution）`$(...)`**：
   如果遍历列表不是手写的 `a b c d`，而是由另一条命令动态生成的（如 `seq 1 10` 打印 1 到 10），可以用 `$(...)` 先运行括号内的命令，再把它的 stdout 替换到当前命令行位置：
   ```bash
   for varname in $(seq 1 10); do echo "$varname"; done
   ```
   老旧脚本中常见反引号 `` `seq 1 10` ``，它与 `$(...)` 功能相似，但现代脚本应一律使用 `$(...)`，因为反引号无法清晰嵌套。同时要注意 **`$(...)` 不能替代管道 `|`**（[01:05:05](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=3905)）：`$(...)` 会一次性收集输出并展开为命令行参数，适合短小的列表或动态文件名（如 `backup_$(date +%Y-%m-%d).tar.gz`），而大体积流式数据仍必须走管道 `|`。

那么，如果不靠 `grep`，而是想比较两个字符串是否相等，或者检查某个文件是否存在，该如何构造一条返回退出码 `0`/`1` 的命令呢？答案是一个名叫 `test` 的程序——以及它极具迷惑性的别名 `[`！

![test 与左方括号可执行文件真相及条件判断演示](figures/P001/p001_10_test_bracket_conditionals.jpg)
[01:05:00–01:08:30](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=3900) 读图：中间两行 `which test` 与 `which [` 同时指向真实可执行文件；下方先用 `if [ "hello" = "world" ]` 验证字符串比较返回 `not equal`，再用 `if [ -f thedate.txt ]` 验证普通文件存在性测试输出 `thedate exists`。

> [!important]
> **理解 `[` 是命令而非语法括号，就能永远避免写错空格**：
> 很多初学者写成 `if ["hello"="world"]` 导致莫名报错。看清上图 `which [` 返回 `/run/current-system/sw/bin/[` 便豁然开朗：`[` 本身就是命令名（在现代 Bash 中同时有同名内置优化），后面的 `"hello"`、`=`、`"world"` 和闭合的 `]` 全都是传给它的独立参数！既然 Shell 靠空格分词，那么 `[` 之后、`=` 两侧以及 `]` 之前**必须全部留空格**。
> 与之相对，课堂学生追问的 `if`、`|`、`cd` 则不是磁盘上的独立程序，而是 Bash 解释器内建的语言关键词或内置命令（[01:07:20–01:08:05](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=4040)）。在 Bash 脚本中，也常见双方括号 `[[ ... ]]`：它是 Bash 内置的增强版条件构造，面对空变量或含空格字符串时比单括号 `[` 更不容易因未加引号而崩溃。

---

## 七、Shell 脚本工程化：Shebang、严格模式、执行权限与 `./` 安全防线

当自动化逻辑从单行管道增长为多步流程时，直接敲在提示符里既难读又难维护，应将其保存为 `.sh` 脚本文件。课堂最后通过一个工程中极实用的真实脚本 `lecture.sh`——**后台施加 CPU 压力并循环跑测试，直到复现间歇性失败（flaky test）才停机留证**——把脚本运行的完整生命周期串成闭环（[01:08:30–01:14:43](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=4110)）。

```bash
#!/bin/bash
set -euo pipefail

# 在后台启动 8 核 CPU 压力进程，并用 $! 记录该后台进程的 PID
stress --cpu 8 &
STRESS_PID=$!

# 生成带 Unix 秒级时间戳的唯一日志文件名
LOGFILE="test_runs_$(date +%s).log"
echo "Logging to $LOGFILE"

# 只要测试返回 0（通过）就持续重跑；将 stdout 与 stderr 一并覆写入日志
RUN=1
while cargo test my_test > "$LOGFILE" 2>&1; do
    echo "Run $RUN passed"
    ((RUN++))
done

# 复现失败后立刻清理压测进程，并展示日志末尾 20 行定位原因
kill $STRESS_PID
echo "Test failed on run $RUN"
echo "Last 20 lines of output:"
tail -n 20 "$LOGFILE"
echo "Full log: $LOGFILE"
```

这段 20 行的脚本串联了五个高价值知识点：末尾的 `&` 让 `stress` 在后台并发运行而不阻塞主流程，`$!` 立即捕获刚启动的后台进程号以便结尾 `kill` 回收；`$(date +%s)` 生成秒级时间戳防止覆盖历史日志；`> "$LOGFILE" 2>&1` 捕获完整报错；`((RUN++))` 完成整数自增；而最关键的机关藏在最顶部的两行。

![flaky test 复现脚本中的 Shebang、严格模式与 ShellCheck 告警](figures/P001/p001_11_script_shebang_shellcheck.jpg)
[01:08:40–01:12:15](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=4120) 读图：留意第 1 行写成了 `#!/bin/sh` 而非 `#!/bin/bash`，编辑器中的静态检查工具 **ShellCheck** 立刻在第 2 行与第 15 行给出黄色告警——`pipefail` 与 `((RUN++))` 均属于 Bash 扩展，在标准 POSIX `sh` 中未定义。

### 1. Shebang（`#!`）与解释器解耦

文件首行以 `#!`（读作 shebang，即 hash-bang）开头的路径是一条写给操作系统内核的指令：当直接执行该文件时，内核会启动 `#!` 后指定的解释器程序，并把该脚本文件交由它解析执行（等价于用 `/bin/bash lecture.sh` 启动）。这套机制绝不仅限于 Shell——把首行换成 `#!/usr/bin/env python3`（或 R、Julia、Ruby 的解释器路径），你就能像运行原生命令一样直接执行 Python 脚本。

课堂上有同学追问“Java 源码能否直接用 Shebang 运行”（[01:11:55–01:12:20](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=4315)）。Jon 指出，传统编译型语言因为存在独立的编译与运行两个步骤，没有单个解释器直接吞入源码即跑，除非额外包一层编译执行包装脚本（**补充说明**：现代 JDK 11+ 已支持单文件源码启动器，可通过 `#!/usr/bin/env -S java --source 21` 实现类似效果，但背后的内核 Shebang 协议仍依赖单入口执行器）。

### 2. 严格模式 `set -euo pipefail` 与静态检查 `shellcheck`

默认 Bash 遇错或引用未定义变量都会继续执行，极易酿成误删事故。工程脚本顶部建议开启三件套：`-e`（普通命令非 0 即停，`if`/`while` 条件处除外）、`-u`（未定义变量报错）、`-o pipefail`（管道任一环节失败即整体失败）。配合静态检查工具 **`shellcheck`** 可提前拦截语法与 POSIX 兼容隐患；脚本一旦超过约 100 行或涉及复杂数据结构，应及时改用 Python 等通用语言。

### 3. 权限位、`chmod +x` 与为什么必须加 `./`

保存 `lecture.sh` 后直接运行 `./lecture.sh` 会被系统拦截，课堂完整演练了“失败→诊断→赋权→复测”闭环（[01:12:20–01:14:25](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=4340)）：

![Permission denied 诊断、chmod +x 赋权与 ./ PATH 安全机制](figures/P001/p001_12_chmod_exec_and_dot_slash.jpg)
[01:12:20–01:14:25](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=4340) 读图：初次 `./lecture.sh` 报 `Permission denied` → `ls -l` 显示 `-rw-r--r--`（缺 `x`）→ `chmod +x` 后变为绿色 `-rwxr-xr-x` → 复测成功进入脚本逻辑（演示机未装 `stress` 故报第 5 行未找到该工具）。

`ls -l` 左侧 10 位 `-rwxr-xr-x` 中，第 1 位表文件类型（`-` 普通文件、`d` 目录、`l` 符号链接），随后三组 3 位依次为属主、属组、其他人的读（`r`）/写（`w`）/执行（`x`）权限。新建文本默认无 `x` 位，必须通过 `chmod +x` 授权。

最后，**为何加了执行权限仍须写 `./lecture.sh` 而非直接敲 `lecture.sh`？** 因为输入不含 `/` 的命令时，Shell 只查 `$PATH` 而**刻意排除当前目录 `.`**——防止陌生目录或解压包里藏匿恶意同名脚本（如伪造的 `ls`）劫持系统命令（[01:13:55–01:14:25](https://www.bilibili.com/video/BV1vyzXB6Eps/?p=1&t=4435)）。显式写出 `./`，正是告诉 Shell“我确认要运行当前目录下的这个文件”。

---

## 八、高频误区与排障速查

| 现象或误操作 | 底层根因 | 正确写法或最小排查动作 |
| :--- | :--- | :--- |
| `cd dir` 报错 `No such file or directory` | 相对路径随当前工作目录变化 | 先运行 `pwd` 与 `ls` 确认位置，或改用绝对路径 |
| `find . -name *.md` 找不到子目录文件或报错 | Shell 先在当前目录展开了未加引号的通配符 | 写成 `find . -name "*.md"` 把模式交给 `find` |
| `uniq data` 输出里仍有重复行 | `uniq` 仅消除相邻重复行 | 先排序再去重：`sort data \| uniq` 或 `sort -u data` |
| `if ["$a"="$b"]` 报语法错误 | `[` 是独立命令名，需靠空格分隔各个参数 | 写全空格 `if [ "$a" = "$b" ]`，或改用 `[[ ... ]]` |
| `sudo echo 3 > /sys/...` 报 `Permission denied` | `>` 由当前普通用户的 Shell 在 `sudo` 启动前打开 | 改用 `echo 3 \| sudo tee /sys/...`（追加用 `tee -a`） |
| `./script.sh` 报 `Permission denied` | 文件缺少可执行权限位 `x` | `ls -l` 检查权限，执行 `chmod +x script.sh` 后复测 |
| `script.sh` 报 `command not found` | 当前目录 `.` 出于安全考虑默认不在 `$PATH` 中 | 显式以相对路径 `./script.sh` 或绝对路径调用 |

下一讲将从 Shell 语法转向高效命令行工作环境本身（进程控制、终端复用器、别名与 dotfiles 配置等），见 [P002 命令行环境](P002-命令行环境.md)。

---

## 自测

1. **权限与重定向执行时机**：某台 Linux 机器上，文件 `/etc/app/mode` 归 `root` 所有、权限为 `-rw-r--r--`。你当前是拥有 `sudo` 权限的普通用户，希望在不清空原有内容的前提下，向该文件末尾追加一行 `debug=1`。
   - (a) 如果直接运行 `sudo echo "debug=1" >> /etc/app/mode`，会发生什么？请从进程与文件打开的先后顺序解释原因。
   - (b) 请写出一条正确的修复命令；如果误把命令中的追加参数漏写，会对原文件造成什么后果？

2. **管道、参数展开与失败传播**：当前目录下仅有 1 个文件 `a.md`，而子目录 `sub/` 下有 `b.md` 与 `c.md`。现有一个脚本顶部开启了 `set -euo pipefail`，内部执行：
   ```bash
   find . -name *.md | grep "NON_EXISTENT" | sort -u | wc -l
   ```
   - (a) `find . -name *.md` 未加引号会导致 `find` 实际收到的搜索模式是什么？`sub/b.md` 还能被找到吗？
   - (b) 假设已修正引号并确实存在匹配文件，但没有任何文件包含 `"NON_EXISTENT"`，于是 `grep` 退出码为 `1`，而末尾 `wc -l` 正常输出 `0` 并以退出码 `0` 结束。在开启与不开启 `set -o pipefail` 两种条件下，这条管道整体的退出状态码 `$?` 分别是什么？脚本会继续执行下一行吗？

---

## 参考解答

1. **权限与重定向执行时机**
   - **(a) 结果与根因**：命令会立即失败并报 `Permission denied`，且 `/etc/app/mode` 不会被修改。原因在于重定向符号 `>>` 由**你当前运行的普通用户 Shell** 在启动 `sudo` 之前就先解析并调用系统 `open("/etc/app/mode", O_WRONLY | O_APPEND)`；而该文件权限 `-rw-r--r--` 仅允许属主 `root` 写入，普通用户连打开文件句柄的阶段都过不去，`sudo` 根本尚未执行。
   - **(b) 修复与边界反转**：正确写法为：
     ```bash
     echo "debug=1" | sudo tee -a /etc/app/mode
     ```
     这里普通用户只需执行 `echo` 将字符串送入管道，真正以 `root` 权限打开并写入文件的是右侧经 `sudo` 提权后的 `tee` 进程。若漏写 `-a`（append）而只写 `sudo tee /etc/app/mode`，`tee` 会默认截断并**覆写清空**原文件的全部既有配置，仅保留 `debug=1` 一行！
   - **典型误判**：以为 `sudo` 作用于整行所有符号，忽略了重定向是在命令执行前由当前 Shell 接管的。

2. **管道、参数展开与失败传播**
   - **(a) 通配符提前展开**：由于当前目录存在 `a.md`，Shell 会在调用 `find` 之前把 `*.md` 展开为字面量 `a.md`，因此 `find` 实际执行的命令等价于 `find . -name a.md`。结果只能找到 `./a.md`，`sub/b.md` 与 `sub/c.md` 会全部漏掉（更隐蔽的是它**完全不报错**，极难排查）。必须加引号写成 `find . -name "*.md"`。
   - **(b) `pipefail` 的条件反转**：
     - **未开启 `pipefail`**：管道的退出码只取决于最后一条命令 `wc -l`。`wc -l` 收到空输入并成功打印 `0`，返回退出码 `0`，因此整条管道 `$?` 为 `0`，即使开启了 `set -e`，脚本也会把这步当成“成功”继续执行后续行。
     - **开启 `set -euo pipefail`**：`pipefail` 会返回管道中**最右侧那个非 0 退出码**——即 `grep` 返回的 `1`。整条管道 `$?` 变为 `1`，随即触发 `set -e`，脚本在此行**立刻中止退出**，不会执行下一行。
   - **最小验证方法**：在终端分别运行 `false | true; echo $?`（输出 `0`）与 `(set -o pipefail; false | true); echo $?`（输出 `1`）即可直接观察差异。
