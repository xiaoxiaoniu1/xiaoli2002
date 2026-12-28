# P001 · 【GeekHour】30分钟Linux入门教程

[课程目录](课程目录.md) · [B 站原片 · BV1cq421w72c · P1](https://www.bilibili.com/video/BV1cq421w72c/?p=1) · GeekHour  
视频 36 分 25.360 秒，音频 36 分 25.450 秒。按原片内嵌字幕、终端画面与重点原声整理，无可用独立 CC。2026-12-28 · 配图 `figures/P001/`

在 Ubuntu 终端里，讲师删掉了 `file2.txt`，换个名字还能读出 `Hello GeekHour`。接着他删掉 `hello.txt`，另一个名字 `link.txt` 也还列在屏幕上，却已打不开。几分钟后，只敲了一次 `touch hello.txt`，这个入口又通了。**它会把原来的两行字找回来吗？**

要答对，得分清三件事。你把字打进了哪个程序？它有没有把字写到磁盘？下次输入文件名时，系统会找到哪份内容？从一份两行的文件开始，下面每一步都能用下一条命令检查。

**按问题回查**　[在哪台机器上](#先认清正在操作的系统) · [输入与保存](#用两行文字学会控制编辑器) · [查找与替换](#把修改限制在选定的行里) · [路径与列表](#从路径读到文件信息) · [软硬链接](#删掉一个名字之后) · [权限](#从九个字符算出权限) · [目录操作](#复制并核对整棵目录树) · [综合练习](#把三种文件入口放在一起)

## 先认清正在操作的系统

### 从终端里的一条命令认识 Linux

**原课** [00:00:03–00:00:48](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=3) [00:00:48–00:01:50](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=48)　Linus Torvalds 在 1991 年发布了 Linux 内核，后来也发起了 Git。课上用一组同心圆介绍内核、系统库、Shell 和应用。下面用后半段的 `cat hello.txt` 补一遍调用过程。

1. 终端是打字和看输出的窗口。提示符出现时，通常是 **Shell** 在等你。它把 `cat` 认作命令，把 `hello.txt` 作为参数，找到并启动这个程序。
2. `cat` 是应用程序。它请求打开文件、读取字节，再写到标准输出。没有另外指定时，这份输出就显示在终端。应用可以借助**系统库**提供的常用接口来做这些事，课上以 C 标准库为例。
3. **内核**负责按路径找文件、检查访问条件、读写设备，也负责进程、内存和网络。程序退出，Shell 再次显示提示符。若文件找不到，`cat` 会报告错误，Shell 仍然能接下一条命令。

**补充理解**　同心圆按职责分层。一个已经运行的编辑器可以直接借助系统接口读写文件，无须把每个按键再交给 Shell。后面同样的字母 `i` 在不同地方效果不同，正因为接收它的程序和状态变了。

![输入 cat hello.txt，谁在读取文件](figures/P001/vG10-P001-terminal.svg)
[00:00:48–00:01:50](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=48)　结合课堂同心圆与后面的读文件操作补画，箭头表示逻辑顺序。先沿上排看谁决定启动哪个程序，再跟着读请求和返回字节，最后看标准输出为什么仍会回到窗口。绿色回路线省略了输出端的系统调用。

**原课与勘误** [00:01:50–00:02:40](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=110)　把内核、库、系统工具、软件包和配置组合起来，才有方便安装使用的发行版。讲师选 Ubuntu 带练，另举了小巧、常用于容器的 Alpine 和面向安全工作的 Kali。图中还列了 FreeBSD，按 [FreeBSD 项目的说明](https://www.freebsd.org/about/)，它源自 BSD，应单独归类。课上提到开源允许依相应许可使用、修改和再发布。这里的 GPL 授权针对 [Linux 内核](https://docs.kernel.org/process/license-rules.html)，不能据此推断每个配套应用的许可证。不同发行版即使都能运行 `ls`，预装的命令、选项和默认配置也可能有差别。

### 让命令落到正确的环境

**原课** [00:02:41–00:03:47](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=161) [00:03:57–00:05:38](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=237)　先决定要练一个完整的 Ubuntu，还是只想临时打开命令行。再看宿主机的系统和 CPU 架构。

| 目的 | 课上给出的做法 | 应核对什么 |
| --- | --- | --- |
| 快速得到一台 Ubuntu | 在 Mac 上用 Multipass。Windows 也可用。虚拟机有自己的客户系统 | 实例名、资源、运行状态，是否已经进入客户系统 |
| 手动练安装或用图形桌面 | 课上比较 VMware、VirtualBox、Hyper-V、Parallels Desktop 等工具 | 安装镜像与虚拟机支持的架构是否一致 |
| 在 Apple 芯片的 Mac 上使用只提供 x86 版本的环境 | 讲师介绍基于 QEMU 的 UTM，跨架构仿真有性能代价 | 先看软件有无本机架构版本，再决定是否需要仿真 |
| 临时试一个命令环境 | [00:05:38–00:05:50](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=338) 先用 `docker pull alpine` 拉取 Alpine 镜像，再用 `docker run -it alpine sh` 进入交互式 Shell | 画面进入的是 Alpine。容器使用运行它的 Linux 内核，工具集可以和 Ubuntu 不同，见 [Docker 对容器与虚拟机的说明](https://docs.docker.com/get-started/docker-concepts/the-basics/what-is-a-container/) |
| 选择本机双系统或远端云主机 | [00:05:50–00:06:19](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=350) 双系统切换要重启，云主机可预装并远程访问，也要考虑费用 | 明确本机、虚拟机和远端各自的文件边界 |

**读懂原片的两条安装路径。** 以下只还原课堂操作。本讲练习不启动实例、不安装软件，也不连接服务器。

- **Mac** [00:06:19–00:07:31](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=379)　讲师从 Multipass 站点选择 macOS，机上已装好工具。他在宿主机发出 `multipass launch`，用 `--name ubuntu` 命名，`--cpus 4` 分配四个虚拟 CPU，`--memory` 和 `--disk` 分别限制内存和磁盘。后两个数值有水印遮挡。若给课堂命令补一组示例值，可写成 `multipass launch --name ubuntu --cpus 4 --memory 8G --disk 10G`。这里的 8G 和 10G 仅用来说明参数位置。[参数说明](https://documentation.ubuntu.com/multipass/latest/reference/command-line-interface/launch/)列出了单位和约束。
- 等初始化结束，`multipass list` 中要看到名为 `ubuntu` 的实例处于 `Running`，画面镜像为 Ubuntu 22.04 LTS。`multipass shell ubuntu` 才进入它，提示符变成 `ubuntu@ubuntu:~$`。`exit` 退出这次会话，回到宿主机。需要改变实例运行状态才涉及 `multipass stop ubuntu` 和 `multipass start ubuntu`。回到宿主机后，可以再用 `multipass list` 判断它是否仍在运行。
- **Windows** [00:07:31–00:08:22](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=451)　为展示手工安装，讲师下载 Ubuntu Desktop 镜像，在 VMware Workstation 里选新建虚拟机、典型安装、选取 ISO，再到创建前的汇总页。画面示例是 Ubuntu 64 位、20 GB 磁盘、4096 MB 内存和 NAT 网络。视频随后切到下一节，没有展开安装后的首次启动。验收一台练习机时，要能进入它的终端并确认系统和目录，看到向导最后一页只能说明参数选好了。

### 为本讲新建一次性练习目录

**补充实验**　只需要会在终端按行输入命令。下面用 Bash 或 zsh 和已安装的 Vim。先在自己的本地终端建立一个全新的空目录，后面始终使用同一窗口。`$` 这样的提示符不用输入。

```bash
lab=$(mktemp -d "${TMPDIR:-/tmp}/linux-p001.XXXXXXXX") && cd "$lab" && lab="$PWD" && pwd
uname -s
ls -a
```

确认 `pwd` 输出末尾是刚生成的 `linux-p001.` 加一串随机字符，`ls -a` 初始只有 `.` 和 `..`。`&&` 让下一步只在上一步成功后执行。`lab` 记下进入目录后的路径，稍后的删除示例会对照它检查位置。若创建或切换失败，先停下。后文的相对路径一律以这个新目录为起点。每次重新开始都另建目录，不在下载目录、主目录或项目中复用这些文件名。

> [!important] 先看环境，再对照输出
> 课堂在 Ubuntu 上，`uname -s` 应显示 `Linux`。本机实测是 macOS，显示 `Darwin`，使用系统 Vim 9.1 和系统自带的文件工具。下文标“本机实测”的结果均来自隔离目录，Vim 按键用非交互方式重放。课上虚拟机、容器与权限修改只读图或推演。不要把 Ubuntu 的主目录、颜色和磁盘占用数字当成本机的标准答案。

## 用两行文字学会控制编辑器

### 为什么打字之前要先按一个键

**原课** [00:08:44–00:10:18](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=524)　在只有终端的机器上排查问题，下载日志、打开图形编辑器再传回修改稿，会延长排查过程。课程先教就地查看和编辑。Vim 是 vi 的增强版，名字来自 Vi IMproved。课上输入 `vi` 出现了 Vim 8.2 的欢迎页，各系统的 `vi` 可能指向不同实现。下面直接用 Vim，以便复现搜索选项和快捷键。

课堂输入 `vi hello.txt`。为避免加载或写回个人编辑器状态，练习在刚才的空目录运行这条带隔离选项的启动命令。

```bash
vim -Nu NONE -i NONE -n hello.txt
```

**补充**　`-N` 使用 Vim 的非兼容模式，`-u NONE` 跳过启动配置，`-i NONE` 不读写 viminfo 历史，`-n` 关闭交换文件。最后一项也减少了异常退出后的恢复手段，只在这份可重建的练习里使用。见 [Vim 启动选项](https://vimhelp.org/starting.txt.html)。

![课堂的普通、插入和尾行三种模式及返回键](figures/P001/vim-modes.png)
[00:10:20–00:10:58](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=620)　沿着箭头读。从上方向左下按 `i` 才能打字，按 `Esc` 回到上方，再按英文半角 `:` 才能输入保存等命令。上方的“命令模式”在 Vim 文档中叫普通模式。

| 现在谁在等输入 | 怎样辨认 | 此刻键入 `w` 会发生什么 |
| --- | --- | --- |
| Shell | 有 `ubuntu@ubuntu:~$` 一类提示符 | 回车后尝试运行名为 `w` 的命令 |
| Vim 普通模式 | 刚打开文件或按过 `Esc`，底部没有插入提示 | 光标向下一个词移动，文档没有新字 |
| Vim 插入模式 | 底部通常有 `-- INSERT --` | 光标处插入字母 w |
| Vim 命令行模式，课上称尾行模式 | 底部已有 `:` | 组成 `:w`，按回车写盘 |

若 `:wq` 出现在正文里，第一处分歧发生在敲冒号之前。还在插入模式时先退格删掉这三个误输入字符，再按 `Esc`，切回英文输入，观察冒号是否出现在底行。单独按 `Esc` 只切换模式，已输入的字符不会自动消失。

### 从空白到可以重新打开的文件

**原课** [00:11:05–00:12:10](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=665) [00:12:10–00:13:22](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=730)　左下角显示 `"hello.txt" [New]`。屏幕上能编辑的内容叫**缓冲区**。这里它有一个预定文件名，仍要成功写盘，别的程序才能从这个路径读出新内容。

| 顺序 | 按键或输入 | 应看到的状态 |
| --- | --- | --- |
| 1 | 普通模式按 `i`，输入 `欢迎来到GeekHour`，按 `Esc` | 第一行末尾的 `r` 上有光标。下面的 `~` 是空白区域标记 |
| 2 | 按小写 `a`，输入半角 `!`，按 `Esc` | 第一行成为 `欢迎来到GeekHour!`。若误按 `i`，会写成 `欢迎来到GeekHou!r` |
| 3 | 按小写 `o`，输入 `Hello Vim`，按 `Esc` | 原行下方多一行，单词间一个空格。`o` 已经新开行，不用再敲回车 |
| 4 | 输入 `:wq` 并回车 | 先写入，再退出到 Shell。若底部报写入失败，先检查路径，别用强制退出丢掉修改 |

**用插入位置选键。** [00:12:51–00:13:14](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=771) 光标停在某字符上，`i` 和 `a` 分别在它前后插入。`I` 跳到本行第一个非空白字符前，`A` 到行尾。`O` 在上面另开一行，`o` 在下面另开一行。大小写都直接进入插入模式。本机在带两个前导空格的 `Hello Vim` 上按 `I` 再键入 `>`，两个空格仍在 `>` 左侧。见 [Vim 插入命令](https://vimhelp.org/insert.txt.html)。

**回到 Shell 验收。** [00:13:22–00:14:01](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=802)　`ls` 检查名字，`cat` 检查内容，补充的 `wc` 同时数换行和字节。

```bash
ls
cat hello.txt
wc -l -c hello.txt
```

`cat` 应打印这两行，不要额外留空行。

```text
欢迎来到GeekHour!
Hello Vim
```

**本机实测**　结果与课堂重开时的 `2L, 32B` 一致。UTF-8 编码、每行末尾一个 LF 时，第一行四个汉字占 12 字节，`GeekHour` 占 8，叹号和换行各 1，共 22。第二行五个字母、一个空格、三个字母和换行共 10。若结果是 34 字节，先查是否把半角 `!` 换成了占三字节的 `！`，再查换行格式。

> [!note] 怎样退出才不会误判保存状态
> `:w` 写盘并继续编辑，`:q` 在没有未保存修改时退出，`:wq` 写盘后退出。`:q!` 丢弃尚未写入的改动。另用空目录实测，打开一个不存在的名字、输入文字再 `:q!`，磁盘上没有新文件。由此可见，课上“打开不存在的文件会创建它”省略了写入这个条件。已经用 `:w` 保存过的内容，也不会被 `:q!` 撤回。

## 把修改限制在选定的行里

### 从两行扩成可以检查的二百一十行

**原课** [00:13:56–00:15:00](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=836) [00:15:00–00:15:48](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=900)　重新打开 `hello.txt`，仍用 `vim -Nu NONE -i NONE -n hello.txt`。从现在起，表中的普通模式按键连续敲，不输入空格、不敲回车。以 `:`、`/` 或 `?` 开头的命令需要回车。

先用小写 `h j k l` 分别向左、下、上、右移动。讲师用扑克牌 J 低于 K 来记住 `j` 向下、`k` 向上。`0` 到本行第一列，`^` 到首个非空白字符，`$` 到行尾。遇到缩进时，`0` 和 `^` 的差别就显出来了。

`yy` 复制整行到 Vim 暂存文字的寄存器，`p` 将刚复制的整行粘到当前行下方。`dd` 会删掉整行，同时把它放进寄存器，所以 `p` 也能取回刚删的行。课上的复制、剪切、粘贴类比 Windows 的操作，实际按键用 `yy`、`dd`、`p`，不要照着类比去按 Ctrl+C 或 Ctrl+V。

**补充复现，已实测。** 用 A 代表欢迎句，用 B 代表 `Hello Vim`。课堂最后用两行一组批量粘贴。为避免重新打开时光标落点不同，下面显式跳到指定行，构造与课堂一致的排列。

| 普通模式键序 | 缓冲区变化 | 为什么 |
| --- | --- | --- |
| `gg`，接着 `yypp` | A B → A A A B | `gg` 到首行，复制一次，粘贴两次，停在第三行 |
| `dd`，再 `p` | A A A B → A A B → A A B A | 删除第三行，B 补到光标下。`p` 把删掉的 A 放在 B 后 |
| `3G`，再 `2yy` | 仍为 4 行 | 到第三行，复制当前行和下一行，寄存器中依次是 B、A |
| `4G`，再 `3p` | A A 后面有四组 B A，共 10 行 | 在第四行后贴三份，每份两行，新增 6 行 |
| `G`，再 `100p` | 210 行 | 到末行再贴一百份，新增 200 行。移动光标没有改掉寄存器 |

若把 `2yy` 漏写成 `yy`，后面的 `3p` 和 `100p` 各次只粘一行，结果是 4 加 3 加 100，共 107 行。重复一百次的对象是一份寄存器内容。要确认排列，再看第三行和第五行是否都是 `Hello Vim`。

### 行号与查找方向

**原课** [00:15:49–00:17:00](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=949) [00:17:00–00:17:27](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1020)　输入 `:set number` 或 `:set nu` 打开行号，`:set nonumber` 或 `:set nonu` 关闭。左边这些数字只影响显示，保存时不会写进正文。用 `G` 验证末行是 210，用 `gg` 回第一行。`100G` 跳到第 100 行，`:50` 加回车跳到第 50 行。翻一屏用 Ctrl+f 向后文、Ctrl+b 向前文，半屏用 Ctrl+d 向下、Ctrl+u 向上。字母的方向以文件内容为准。

**原课与补充定位** [00:17:28–00:18:32](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1048)　在这份文件中，从第 50 行出发，`/Hello` 找到下方第 51 行，`n` 继续到第 53 行，`N` 反向回第 51 行。用 `50G` 回起点，换成 `?Hello`，结果依次变成第 49、47、49 行。**`n` 沿上一次搜索方向走，`N` 反向走。** 这里选中间的行演示，避开了到文件边界时可能发生的循环搜索。

**复现一次失败。** [00:18:32–00:19:07](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1112)　先 `:set noic` 使匹配区分大小写，按 `37G`，再输入 `/hello`。眼前明明有 `Hello Vim`，底部仍可能显示 `E486: Pattern not found`。每处 `Hello` 的首字母都是大写。输入 `/hello\c` 可让这一次匹配忽略大小写，从第 37 行行首向后命中第 39 行。`:set ic` 让之后的查找也忽略大小写，`:set noic` 恢复，单次强制区分可以用 `\C`。本机从同一位置验证了这四种结果。见 [Vim 模式匹配](https://vimhelp.org/pattern.txt.html)。

### 两道范围限制分别管什么

**原课** [00:19:07–00:19:38](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1147)　现在只把第 40 到 50 行里的 `Hello` 换成 `World`。先按 `Esc`，输入下面的命令并回车。

```vim
:40,50s/Hello/World/g
```

`40,50` 把候选行限定在含两端的 11 行，`s` 表示替换，斜线分开原模式和新文本。默认配置下，省略末尾的 `g` 只改**每个候选行的第一处**，加上它就改**每个候选行里的所有匹配**。这里从第 3 行开始奇数行才是 B，所以只改 41、43、45、47、49 共五行。每行只有一个 `Hello`，加不加 `g` 恰好一样。见 [Vim 替换命令与 g 标志](https://vimhelp.org/change.txt.html)。

![第 40 到 50 行内的五个 World 及区间外的 Hello](figures/P001/vim-lines-40-50.png)
[00:19:28–00:19:38](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1168)　先找第 41 到 49 行的五个 `World Vim`，再读边界外第 39、51 行的 `Hello Vim`。这两行保持原样，说明替换没有越界。

这次扩行只为练手。**补充复现**时用 `:q!` 退出，保留磁盘上最初的两行。回到 Shell 再看 `wc -l -c hello.txt`，结果应仍是 2 和 32。若保存了 210 行，请换一个新练习目录重做两行样本，再进行链接实验。

### 从三百零三处匹配算到最后的二百八十八次

**原课** [00:19:38–00:20:13](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1178)　刚才的样本看不出 `g` 的作用，讲师换成每行有三处 `hello` 的新文本。在 Shell 输入 `vim -Nu NONE -i NONE -n hello1.txt`。按 `i` 输入下面一行，末尾不加空格，也不按回车。

```text
hello world hello linux hello vi
```

按 `Esc`，再按 `yy100p`。原来的一行仍在，下面新增一百行，共 101 行。粘贴后光标在新内容的第一行，也就是文件第 2 行。用 `:set nu` 确认，必要时按 `2G` 校准。现在有 101 份相同的文本，每份含三个小写 `hello`，共 303 处。**连续执行下表，不要每步都恢复初态。**

| 命令 | 本次选到了什么 | 新改几处 | 还剩几处 `hello` |
| --- | --- | ---: | ---: |
| `:s/hello/world/` | 第 2 行第一处，得到 `world world hello linux hello vi` | 1 | 302 |
| `:s/hello/world/g` | 第 2 行剩下两处，得到 `world world world linux world vi` | 2 | 300 |
| `:1,5s/hello/world/g` | 第 1 到 5 行中，第 2 行已无匹配。只有 1、3、4、5 四行各有三处 | 12 | 288 |
| `:1,$s/hello/world/g` | `$` 在行地址里表示末行。第 6 到 101 行共 96 行仍有匹配 | 288 | 0 |

![四次替换，最后撤销的是哪一批](figures/P001/vG10-P001-vim.svg)
[00:19:38–00:20:56](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1178)　据课堂分步替换与本节隔离重放的读数绘制。先盯第 2 行的三个位置，再比较最后两列。撤销使第 6 至 101 行各恢复三处，前五行没有恢复，因此还剩 96 × 3 处。

![Vim 状态栏显示在 96 行中完成 288 次替换](figures/P001/vim-288-replacements.png)
[00:20:29–00:20:49](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1229)　最下面的行号是 101，状态栏却说 `288 substitutions on 96 lines`。101 是总行数，96 是这一步改过的行数。对照 [00:20:14–00:20:28](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1214) 可知前五行已经改完了。

**原课与本机实测** [00:20:40–00:20:56](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1240)　回普通模式按一次 `u`，撤销的是最后一整条替换命令。第 1 到 5 行仍以 `world` 开头，第 6 行起恢复 `hello`，共恢复 288 处。在此处用 `:wq` 保存退出。本机逐步统计剩余匹配数为 302、300、288、0，撤销后文件与第三步的结果逐字节相同。每行 32 个 ASCII 字符加一个换行，共 3333 字节。`hello` 和 `world` 等长，所以文件大小无法证明替换成功，必须再看匹配和边界行。

**设置的寿命。** [00:20:56–00:21:29](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1256)　课堂展示了用户的 `.vimrc`，可见两行 `set nu`、`syntax on`，分别打开行号和语法高亮。配置文件内省去交互时的前导冒号。课上还提到可保存大小写偏好、快捷键、颜色和插件配置。我们只在当前会话输入设置，不改真实配置。下次带 `-u NONE` 启动时也不会读入个人设置。

### 自测一

另一份文件有 8 行，每行都是 `hello hello`。光标在第 2 行。依次执行 `:s/hello/world/`、`:1,3s/hello/world/g`、`:1,$s/hello/world/g`。每一步各改多少处？按一次 `u` 后，第 3 行和第 4 行分别是什么？

### 参考解答一

第一步只改一处。前三行原有六处，第二步只剩五处可改。第三步处理第 4 到 8 行，共十处。按一次 `u` 后，第 3 行仍是 `world world`，第 4 行恢复 `hello hello`。若第二步算成六处，就在纸上先写出第一步后的第 2 行 `world hello` 再数。本机另建样本验证，三步后剩余数依次为 15、10、0，撤销后为 10。

## 从路径读到文件信息

### 先弄清相对路径从哪里起算

**原课** [00:31:05–00:32:16](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1865)　假如 `ls` 刚列出的文件突然找不到了，先问搜索起点有没有变。`pwd` 打印当前工作目录，`cd` 改变这个 Shell 的工作目录。以 `/` 开头的是绝对路径，从根目录解析。相对路径从当前目录解析，`.` 指当前目录，`..` 指上一级。下面这段是课堂 Ubuntu 的演算，不用退出练习目录去照敲。

| 开始位置 | 操作 | 之后 `pwd` 的结果 |
| --- | --- | --- |
| `/home/ubuntu` | `cd /` | `/` |
| `/` | `cd /home/ubuntu/` | `/home/ubuntu` |
| `/home/ubuntu` | `cd ../..` | 第一个 `..` 到 `/home`，第二个才到 `/` |
| `/` | `cd -` | 回到上一次所在的 `/home/ubuntu` |

![Ubuntu 终端中先退两级再切回上一工作目录](figures/P001/parent-paths.png)
[00:31:57–00:32:15](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1917)　**勘误。** 口述提到 `cd ..`，实际键入的是 `cd ../..`。从第二次 `/home/ubuntu` 输出往下读，就能看出单退一级到不了根目录。

同样是“回去”，`cd ..` 按目录层级走，`cd -` 用上一个工作目录，`cd` 不带参数通常回家目录，`~` 会由 Shell 展开为家目录。刚才 `cd -` 恰巧回家，因为上一个位置正好是家目录。见 [Bash 的 cd 与 OLDPWD](https://man7.org/linux/man-pages/man1/bash.1.html)。

**课堂目录地图** [00:32:16–00:32:52](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1936)　讲师在根目录下进入 `bin`，用 `ls ls` 和 `ls cat` 找到名为 `ls` 和 `cat` 的程序文件。前一个 `ls` 是命令，后面的 `ls` 是要列出的路径。切到 `/etc` 看系统配置，切到 `/home` 看用户目录。遇到陌生绝对路径，先读第一段。

| 要找的东西 | Ubuntu 上先看哪里 | 易混点 |
| --- | --- | --- |
| 用户文件 | `/home` 下的各用户目录，root 用户通常用 `/root` | `/` 是根目录，`/root` 是一个家目录。Mac 上常见 `/Users` |
| 命令、库和安装的软件 | `/bin`、`/sbin`、`/lib`、`/usr`、`/opt` | 课堂 [00:23:10–00:23:36](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1390) 列出 `bin -> usr/bin`，同一程序可经不同路径到达 |
| 配置、日志与临时数据 | `/etc`、`/var/log`、`/tmp` | 找日志内容和找改变日志行为的配置往往要去不同位置 |
| 启动、设备和内核运行信息 | `/boot`、`/dev`、`/proc`、`/sys` | 后两者提供运行时信息，不能把它们当成普通持久文件库 |

这些是 [Linux 的目录约定](https://man7.org/linux/man-pages/man7/hier.7.html)。在 Mac 终端能使用同名命令，并不保证目录布局一致。

### 每个选项让你多看见什么

**原课** [00:21:32–00:22:42](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1292) [00:22:42–00:23:10](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1362)　回到练习目录里的两个文件。`ls` 默认列名字，`ls -l` 请求长格式，`ls -a` 连点开头的名字也列出。讲师在自己的家目录看到 `.vimrc`、`.bashrc`、`.profile` 和 `.ssh` 等。点前缀影响默认显示，不能用来限制访问。`clear` 清理当前终端显示，不改变目录里的文件。

按下面顺序比较，注意同一行的尺寸和时间。

```bash
pwd
ls
ls -a
ls -l
ls -h -t -r -l
ls -ltr
```

**原片读数**　只抄两条记录，省略随环境变化的 `total`。列之间的空格用来对齐。

```text
-rw-rw-r--  1  ubuntu  ubuntu    32  Mar 25 23:10  hello.txt
-rw-rw-r--  1  ubuntu  ubuntu  3333  Mar 25 23:19  hello1.txt
```

- 从左往右依次读类型和权限、硬链接数、所有者、所属组、字节数、修改时间、名字。`-` 开头表示普通文件，`d` 表示目录，`l` 表示符号链接。权限右边的 `1` 说明这个普通文件有一个名字。
- `-t` 按修改时间排，通常最新在前。`-r` 把选定的顺序反过来，所以 `ls -ltr` 把较早的 23:10 放在较新的 23:19 前。要看最近改了哪个文件，读末尾。时间相同就不能只靠行序判先后。
- `-h` 让尺寸带易读单位。第一条长组合可合写成 `ls -hltr`，画面中的 3333 变成 `3.3K`。随后键入 `ls -ltr` 去掉了 `h`，于是又显示 3333。两个输出描述同一个文件。选项含义见 [GNU ls](https://man7.org/linux/man-pages/man1/ls.1.html)。

**macOS 实测**　同样两份内容仍是 32 和 3333 字节，但普通文件显示 `-rw-r--r--@`。本机 `man ls` 说明末尾的 `@` 表示有扩展属性。读九位权限时把它单独放在一边。`ls -i` 还会在最左边加一个 inode 号，下一步就用它判断两个名字是不是同一份文件。

## 删掉一个名字之后

### 软链接保存了哪几个字节

**原课** [00:23:36–00:24:23](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1416)　目标和链接都在练习目录。`ln -s` 的第一个参数写入链接，第二个参数是要创建的新名字。先用 `pwd` 确认位置，`link.txt` 应当还不存在。

```bash
ln -s hello.txt link.txt
ls -li hello.txt link.txt
readlink link.txt
cat hello.txt
cat link.txt
```

`cat` 两次都读出欢迎句和 `Hello Vim`。补充的 `readlink` 却只打印 `hello.txt`。原因是 `cat` 打开路径时会继续跟随符号链接，`readlink` 读的是链接自己保存的目标路径。`hello.txt` 由 5 个字母、1 个点和 3 个字母组成，刚好 9 个 ASCII 字节，没有额外的行尾换行。因此目标大小为 32，链接自身为 9。

> [!warning] 课堂高亮框有一行偏差
> [00:24:12–00:24:22](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1452)　框住的是 3333 和 9，但 3333 属于 `hello1.txt`。要从 `link.txt -> hello.txt` 的箭头向右读目标，再按完整文件名回到 32 那行。软链接的大小取决于路径长度，指向空文件时也可能比目标本身大。

**补充推演**　目标字符串没有开头的 `/`，查找时以**链接所在的目录**为起点。将来即便从别处打开这条链接，起点依然跟着链接走。这条规则解释了文末练习里“移动链接之后内容变了”的现象。

### 两个名字共用同一个文件

**原课** [00:24:23–00:24:59](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1463)　目录里保存着名字与文件对象的对应关系。文件系统用 **inode** 记录对象的类型、权限、属主、大小、时间等信息，并据此找到数据。一个文件可以有好几个目录项。给同一文件再加一个名字，就是建立硬链接。比较时要同时限定文件系统和 inode 号，不同文件系统可以恰好出现相同的编号。普通硬链接不能跨文件系统，通常也不能指向目录。符号链接可以指向目录和其他文件系统里的路径。参看 [Linux inode](https://man7.org/linux/man-pages/man7/inode.7.html) 与 [链接语义](https://man7.org/linux/man-pages/man7/symlink.7.html)。

先读懂课堂新建样本用的 `>`。`echo` 默认把一行文字送到标准输出。Shell 看到 `> file2.txt`，就把这份输出改送到文件。按本例的普通设置，若目标不存在就创建，若已存在则先清空原内容再写。`>` 会覆盖，不能用它给重要文件试写。详见 [Bash 输出重定向](https://man7.org/linux/man-pages/man1/bash.1.html)。

**原课** [00:24:59–00:25:37](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1499)　在空闲的名字上按顺序执行。注意这次 `ln` 没有 `-s`，也没有复用上一步的 `link.txt`。

```bash
echo "Hello Linux" > file2.txt
ln file2.txt hardlink.txt
ls -ltri
```

![课堂的 ls -ltri 里两个文件名对应同一个 inode](figures/P001/same-inode.png)
[00:25:30–00:25:37](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1530)　比较最后两行最左边的 `259409`，再看权限右边的 `2` 和大小 `12`。上面的 `link.txt` 却有自己的编号 `259369`，目标 `hello.txt` 为 `259401`。长箭头因终端宽度折行，单独的 `t` 是文件名末尾。

**原课** [00:25:37–00:26:17](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1537)　再改内容，随后增加第三个名字。`Hello Linux` 连同换行有 12 字节，`Hello GeekHour` 连同换行有 15 字节。

```bash
echo "Hello GeekHour" > file2.txt
cat hardlink.txt
ln file2.txt hard2.txt
ls -li file2.txt hardlink.txt hard2.txt
```

`cat hardlink.txt` 立即读到 `Hello GeekHour`。这次重定向在原文件上改写内容，两个名字都能看到变化。若是把另一份文件改名放到原路径，目录项会改指别的对象，旧硬链接不会自动跟过去。

| 刚做完的事 | 指向该对象的名字 | 每个名字旁边的链接数 | 该对象的大小 |
| --- | --- | ---: | ---: |
| 初次写入 | `file2.txt` | 1 | 12 B |
| 第一次 `ln` | `file2.txt`、`hardlink.txt` | 2 | 12 B |
| 经 `file2.txt` 改写 | 上面两个名字 | 2 | 15 B |
| 第二次 `ln` | 再多一个 `hard2.txt` | 3 | 15 B |
| 只删 `file2.txt` | `hardlink.txt`、`hard2.txt` | 2 | 15 B |

### 删目标再重建，读出来的是什么

**原课** [00:26:17–00:26:58](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1577)　下面只删除本讲刚生成的两个样本名。先确认仍在同一个临时目录，`ls -li` 的关系与表中倒数第二行一致。若打开了新终端或目录不符就停下。这里把删除限制在新建的练习目录内。

```bash
if [ -n "$lab" ] && [ "$PWD" = "$lab" ]; then
    rm file2.txt
    cat hard2.txt
    rm hello.txt
    ls -li hardlink.txt hard2.txt link.txt
fi
```

![删去两个目标名后，Ubuntu 显示剩余硬链接与悬空的 link.txt](figures/P001/dangling-link.png)
[00:26:23–00:26:51](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1583)　先读上半屏的 `cat hard2.txt`，再读下半屏仍然存在的 `link.txt -> hello.txt`。第一组还有两个名字，第二组指向的路径已不存在。Ubuntu 在此用红色提醒，其他终端可能完全没有颜色。

**本机实测**　两条硬链接的编号相同，计数都是 2，仍能读到 15 字节。`ls -l link.txt` 看得见链接，`cat link.txt` 却报告 `No such file or directory`。诊断时用 `readlink link.txt` 取得目标名，再检查那个目标。若前一步能读出 `hello.txt` 而当前目录里已经没有它，故障就在路径解析这一步。

![删掉一个名字，另外两个为何仍然可读](figures/P001/vG10-P001-inode.svg)
[00:24:59–00:26:58](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1499)　依原片目录编号、长度与前后画面重绘。沿两条绿色线走到同一个编号。若通过 hardlink.txt 写入，再从 hard2.txt 读，读到的也会是改写后的内容。红叉只标记被移除的目录项。

**原课与补充验证** [00:29:52–00:30:36](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1792) [00:30:40–00:31:05](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1840)　讲师接着用 `touch` 和 `echo` 示范建文件。现在可以回答开篇的问题了。照顺序做，在两次 `touch` 之间留意大小与修改时间。

```bash
touch hello.txt
wc -c hello.txt link.txt
ls -l hello.txt
touch hello.txt
ls -l hello.txt
echo "Hello"
echo "Hello" > hello.txt
cat link.txt
```

1. 第一次 `touch` 时目标不存在，于是创建空文件。`link.txt` 又能解析，`wc -c` 沿两个名字读到的都是 **0 字节**。原来那两行并未恢复。此时 `ls -l link.txt` 仍显示链接自身 9 字节。
2. 第二次 `touch` 时文件已存在，它更新访问和修改时间，内容不变。课上从 00:05 变到 00:06，两次执行若在同一分钟，`ls -l` 可能看不出变化。参看 [touch 的默认行为](https://man7.org/linux/man-pages/man1/touch.1.html)。
3. 第一个 `echo` 在终端显示 `Hello`。第二个写入文件，屏幕上没有那行输出。课堂用 `cat hello.txt` 检查，这里特意改读 `link.txt`。本机读出 `Hello`，五个字母加一次换行共 6 字节。**恢复的是路径的可用性，内容来自新文件。**

## 从九个字符算出权限

### 先读人，再读动作

**原课** [00:26:58–00:27:36](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1618)　接下来读的是较长的 `hello1.txt`，那个 `1` 很重要。原片在重建 `hello.txt` 之前演示权限，这里把这段单独拿出来推算，**不用执行任何权限修改命令**。

![权限串按所有者、所属组、其他用户分成三组](figures/P001/permission-classes.png)
[00:27:04–00:27:27](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1624)　先跳过第一行最左边的 `-`。三块颜色各含三格，对应 `rw-`、`rw-`、`r--`。下一行首字母为 `l`，表示符号链接，别拿它来判断目标文件的权限。

对普通文件，`r` 是读，`w` 是写，`x` 是执行。先把九个位置按人分开，顺序为所有者 `u`、所属组 `g`、其他人 `o`。在只考虑传统权限位的前提下，文件主人看第一组，非主人但属于文件所属组的人看第二组，其余人看第三组。每个人按适用的一组判断，不把三组相加。每组里再按动作拆成读、写、执行三个开关。

| 一组的状态 | 读值 4 | 写值 2 | 执行值 1 | 八进制的一位 |
| --- | ---: | ---: | ---: | ---: |
| `rwx` | 4 | 2 | 1 | 7 |
| `rw-` | 4 | 2 | 0 | 6 |
| `r-x` | 4 | 0 | 1 | 5 |
| `r--` | 4 | 0 | 0 | 4 |

因此 `-rw-rw-r--` 表示 **664**。第一个 `-` 是普通文件标志，余下三组分别得到 6、6、4。若要求“只有主人可写，组和其他人只能读”，就要把中间的 `w` 去掉，得到 **644**。这个数字逐组指定各项权限。

### 把每条 chmod 接到上一条的结果

**课堂读屏与位运算复算** [00:27:36–00:28:21](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1656) [00:28:21–00:29:00](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1701) [00:29:00–00:29:52](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1740)　`chmod` 用于修改模式。符号里的 `+` 只增加指定的位，`-` 只移除指定的位。下表的参数全部针对 `hello1.txt`，按视频先后排列，供手算。

| 屏幕操作 | 变化后的九位 | 数字 | 关键变化 |
| --- | --- | ---: | --- |
| 操作前 | `rw-rw-r--` | 664 | 组用户也能写 |
| `+x` | `rwxrwxr-x` | 775 | 这台 Ubuntu 上三组都加了执行位 |
| `+rw` | `rwxrwxr-x` | 775 | 下一次列表显示其他人仍没有写权限 |
| `-x` | `rw-rw-r--` | 664 | 本例移除三组执行位 |
| `u+x` | `rwxrw-r--` | 764 | 仅主人增加执行位 |
| `ug+x` | `rwxrwxr--` | 774 | 主人已经有 `x`，只有组的位发生改变 |
| 数字 `777` | `rwxrwxrwx` | 777 | 直接给三组全部读、写、执行位，包含其他人的写权限 |

> [!warning] 讲师称 644 为默认权限，为什么屏幕开头是 664
> [00:29:19–00:29:38](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1759) 的计算图使用 `rw-r--r--`。它展示了 644 的算法。实际操作的文件可回查 [00:27:39–00:27:54](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1659)，起始值为 `rw-rw-r--`。普通文件创建时，若程序请求的权限是 666，且父目录没有额外的默认访问控制列表（ACL），`umask` 会屏蔽指定的位。掩码 022 去掉组和其他人的写位，得到 644。掩码 002 只去掉其他人的写位，得到 664。本机新文件实测为 644。不能仅凭一个已有文件反推整台机器的设置。

**补充推演**　省略 `u/g/o` 时，`chmod` 还受当前掩码影响。假设掩码为 002，屏蔽的恰好是其他人的写位，就能解释 `+x` 生效而 `+rw` 没把最后一组变成 `rwx`。视频未显示实际掩码，这只是与读数相符的一种解释。参见 [umask 的计算](https://man7.org/linux/man-pages/man2/umask.2.html) 和 [chmod 省略用户类别时的规则](https://man7.org/linux/man-pages/man1/chmod.1.html)。

如果只想给所有者增加执行位，课堂写法 `chmod u+x hello1.txt` 直接表达了这个意图。给一份普通文字加 `x` 也不会把文字变成可运行的程序。课堂中的绿色只提示执行位，不能证明运行会成功。遇到访问错误时，先确认哪一个用户要对哪一个对象做什么，不要照抄演示结尾的 `777`。

## 复制并核对整棵目录树

### 复制一个文件与给它换名

**原课** [00:32:52–00:33:28](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1972)　讲师用 `cp file2.txt file3.txt` 复制，再把 `file3.txt` 改名为 `file4.txt`，最后删除 `file4.txt`。直接从上一节跟过来的读者会遇到一个问题，`file2.txt` 已被删除。

**补充复现**　这时视频列表里的 `file2.txt` 已是一个链接数为 1、大小为 6 字节的文件，和仍有两个名字的 15 字节文件不同。片中没有交代这 6 字节的来源。为了得到相同的起点，练习用刚写好的 `hello.txt` 复制一份。先确认仍在本讲目录，`file2.txt`、`file3.txt`、`file4.txt` 都还没有被占用。若发现同名文件，停下核对前面的步骤。

```bash
pwd
ls -li
```

第一行 `cp` 是为衔接样本补的。后面按课堂顺序操作，`ls -li` 用来核对身份。

```bash
cp hello.txt file2.txt
cp file2.txt file3.txt
ls -li file2.txt file3.txt
mv file3.txt file4.txt
ls -li file2.txt file4.txt
```

**本机实测**　新建副本和源文件都是 6 字节，inode 不同，链接数各为 1。用 `mv` 在同一目录改名，`file3.txt` 消失，`file4.txt` 保留了原先 `file3.txt` 的 inode。若目标是已有目录，`mv` 会把源移入该目录。若目标是已有普通文件，复制或移动都可能覆盖它，因此例子使用空闲名字。

确认 `file4.txt` 是刚创建的副本，再按原课移除这一个名字。

```bash
if [ -n "$lab" ] && [ "$PWD" = "$lab" ]; then
    rm file4.txt
    ls -li file2.txt
fi
```

`file2.txt` 仍在。对比上节硬链接实验，`cp` 创建独立副本，`ln` 给同一份对象增名，`mv` 在此例中为一个已有目录项换名。三者仅凭 `cat` 输出可能分不出来。

### 为什么多了七个目录

**原课** [00:33:28–00:34:15](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=2008)　先建一个空目录 `folder`，再另建一条三层路径。普通 `mkdir` 要求父目录存在，`-p` 会补齐缺少的父目录。进入第二层后，用两次上移回到起点。

```bash
mkdir folder
mkdir -p folder1/folder2/folder3
cd folder1/folder2 && pwd && ls && cd ../.. && pwd
```

第一次 `pwd` 应以 `/folder1/folder2` 结尾，`ls` 只列出 `folder3`。第二次 `pwd` 必须与开头记录的练习目录一致。用 `&&` 串起来，第一次 `cd` 失败就不会意外跳到练习目录外。此时 `folder` 与 `folder1` 同级，前者为空，后者有子目录。

**原课与平台差异** [00:34:15–00:34:36](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=2055)　在 Ubuntu 上，讲师用 `cp -r folder1 folder_copy`。普通的 `cp` 不会自动遍历目录。本机实测省略递归选项会提示 `folder1 is a directory (not copied)`。下面用两端都支持的 `-R` 递归复制。GNU [cp 的手册](https://man7.org/linux/man-pages/man1/cp.1.html)列出两种写法，macOS 本机 `man cp` 的兼容性说明提醒小写 `-r` 在不同实现上行为可能不同。

先保证目标 `folder_copy` 不存在。已有同名目录时，再执行复制可能把源目录放到它里面，多出一层。

```bash
cp -R folder1 folder_copy
ls
find . -print
du -h folder1 folder_copy
```

**原课** [00:34:36–00:35:16](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=2076)　`ls` 只展示当前这一层。讲师用 `du` 查看各层占用，再用 `tree` 查看父子结构。第一次出现 `Command 'tree' not found`，说明当前环境找不到该命令。课堂通过软件包管理器解决，本机同样未装 `tree`，用上面的 `find . -print` 逐条列路径即可。`.` 限定在当前练习目录。

![三个并列目录以及源树和副本的两层子目录](figures/P001/copied-tree.png)
[00:35:10–00:35:16](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=2110)　顺着缩进数，空的 `folder` 占一个，`folder1` 连同它下面的两层占三个，`folder_copy` 也占三个。起点 `.` 不算，合计 7 个目录。

再数文件项。`hello.txt`、`hello1.txt`、`file2.txt` 各一个，`hardlink.txt` 和 `hard2.txt` 各占一个名字，`link.txt` 也单列，一共六项。两个硬链接共享内容，符号链接的箭头指回已列出的文件。**树里有六个文件项，不能据此断言有六份独立的普通文件数据。**

**本机实测与读数边界**　课堂 `du` 在家目录还列出了点开头的隐藏目录，嵌套的 `folder3`、`folder2`、`folder1` 依次显示 4、8、12，父目录的数已经包含下面的子树，不能再相加。`du` 统计磁盘占用，`ls -l` 给出文件的逻辑长度。两者还可能用不同单位。

- 本机对 6 字节的 `hello.txt` 运行 `du hello.txt` 得到 8，`du -k hello.txt` 得到 4，`du -h hello.txt` 得到 `4.0K`。默认一个块 512 字节，8 个这样的块正好是 4096 字节。本机空目录树也能显示 0，而目录确实存在。
- [GNU du](https://man7.org/linux/man-pages/man1/du.1.html) 通常默认以 1024 字节为单位，环境变量可以改变它。本机 `man du` 写明未指定单位且未设置 `BLOCKSIZE` 时按 512 字节计。跨系统比较先统一用 `-k`。要核对目录是否漏拷，优先比路径和内容。

### 非空报错保护了什么

**原课** [00:35:16–00:36:04](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=2116)　`rmdir folder` 成功，`rmdir folder1` 却报 `Directory not empty`。只要有一个子目录，哪怕最深处是空的，父目录也不空。讲师随后对**副本**执行 `rm -r folder_copy`，最后列表保留了 `folder1`。这和“刚才删除哪个目录失败”是两个问题，别把第一次报错的名字直接接到递归删除后面。

**补充复现，已实测。** 先核对路径。下面只清理刚建的几个已知空目录，从最深处逐级向上。遇到额外内容，`rmdir` 会拒绝删除，保留现场。

```bash
if [ -n "$lab" ] && [ "$PWD" = "$lab" ]; then
    rmdir folder
    rmdir folder_copy/folder2/folder3 folder_copy/folder2 folder_copy
    find folder1 -print
fi
```

验收应当还有 `folder1`、`folder1/folder2`、`folder1/folder2/folder3` 三行。本机另试 `rmdir folder1`，确实得到非空报错。课尾提醒，日常的 `rm` 不会把内容送进桌面回收站。越是能递归处理的命令，越要先写出预期保留的路径。

## 把三种文件入口放在一起

### 自测二

**补充应用**　设想一个后端程序把原来的日志挪到 `logs` 下，在原处创建一份新日志。有人留下了三个入口，想知道各自还能读到哪一份。下面只在练习目录下新建的 `rotation` 中模拟，所有文件都是新样本。先遮住解答，预测输出。第一条 `cat` 的错误若出现，是观察结果之一。

```bash
if [ -n "$lab" ] && [ "$PWD" = "$lab" ] && mkdir rotation; then
    (
        cd rotation || exit 1
        echo old > live.txt
        ln live.txt keep.txt
        ln -s live.txt now.txt
        cp live.txt copy.txt
        mkdir logs
        mv live.txt logs/live.txt
        cat now.txt || echo "暂时无法通过 now.txt 读取"
        echo new > live.txt
        echo edit > logs/live.txt
        cat now.txt keep.txt copy.txt
        ls -li live.txt logs/live.txt keep.txt now.txt copy.txt
        mv now.txt logs/
        cat logs/now.txt
    )
fi
```

第一条 `cat` 为什么能或不能成功？中间连续读出的三行分别是什么？最后只是移动了链接，为什么它读到的内容还会变？括号让内部的目录切换只在子 Shell 中生效。

### 参考解答二

1. `mv` 刚完成时，原目录缺少 `live.txt`。`now.txt` 自己还在，里面的字符串仍是 `live.txt`，第一次读取报找不到文件。此时 `keep.txt` 和 `logs/live.txt` 仍然是同一个文件的两个名字，`copy.txt` 则保留独立副本。
2. `echo new > live.txt` 在原处创建了新文件，符号链接重新解析到它。经 `logs/live.txt` 写入 `edit`，另一个硬链接名也会读到改动。三行依次为 `new`、`edit`、`old`。
3. `mv now.txt logs/` 使相对目标的起点从 `rotation` 变为 `rotation/logs`。相同的字符串 `live.txt` 这次找到 `logs/live.txt`，最终打印 `edit`。若误答 `new`，多半是把相对链接的起点记成了创建它时的工作目录。

**本机实测**　第一条读取报错，其余四次读取与推演相符。`ls -li` 中 `keep.txt` 与 `logs/live.txt` 编号一致、链接数都是 2，`live.txt` 与 `copy.txt` 各有自己的编号。真正有诊断价值的是这几列之间的关系。

![符号链接搬到 logs 后，去哪里找 live.txt](figures/P001/vG10-P001-rotate.svg)
[00:23:36–00:24:23](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1416)　依软链接机制补画自测二的本机结果，文件名为练习设定。比较中间和最下两行，先找到链接所在的目录，再接上它保存的相对目标字符串。两次查找抵达了不同的文件。

### 以后遇到问题从哪里查

| 观察到的现象 | 先做的检查 | 原片入口 |
| --- | --- | --- |
| 输入保存命令，字符却出现在正文 | [辨认模式](#用两行文字学会控制编辑器)，按 `Esc` 后看底行 | [00:10:20–00:10:58](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=620) |
| 一条替换命令漏改或改太多 | [拆开行范围和每行次数](#把修改限制在选定的行里)，看上下边界与行内第二处 | [00:19:07–00:20:56](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1147) |
| 找不到刚才的文件 | [看当前路径](#从路径读到文件信息)，先查 `pwd`，再查 `ls -a` | [00:31:05–00:32:16](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1865) |
| 列得出名字但读不出内容 | [区分对象与路径](#删掉一个名字之后)，查 `ls -li` 和 `readlink` | [00:25:26–00:26:58](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1526) |
| 文件名变绿却不清楚谁能执行 | [分成三组读权限](#从九个字符算出权限)，按人选组，再看 `x` | [00:26:58–00:29:52](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=1618) |
| 目录复制后看着一样，删除却报错 | [比较子树](#复制并核对整棵目录树)，核实当前层和最深层 | [00:34:15–00:36:04](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=2055) |

**讲师收尾** [00:36:04–00:36:25](https://www.bilibili.com/video/BV1cq421w72c/?p=1&t=2164)　日常工作先掌握常用命令，其他命令按需要再学，后续可把这些操作放入 Shell 脚本完成自动化。

**本讲建议**　把一次操作写成脚本前，先说清它从哪个目录开始、预期新增或移除哪个名字，以及执行后用哪条只读命令核对。若练习材料不再需要，只回收开头 `pwd` 记录的那一个随机目录。

