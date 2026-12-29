# 南大 L12 · 从零开始构建 Linux 应用世界

[上一讲](../11%20链接和加载/note.md)　·　[课程目录](../课程目录.md)　·　[双课对照](../../哈工大and南大OS课程.md)　·　[下一讲](../13%20多处理器编程%20·%20从入门到放弃/note.md)

南京大学蒋炎岩《操作系统原理》2026 春 · [第 12 讲录像](https://www.bilibili.com/video/BV17JDWBsEMi/) · BV17JDWBsEMi · 01:26:22.766  
2026-12-27 重制 · 依据课堂原片、本地中文转写与重点原声 · [本讲课件](https://jyywiki.cn/OS/2026/lect12.md)

![原视频封面](cover.jpg)

一行红字印出来，Linux 随即报告 `Attempted to kill init!`。一会儿老师在同样简陋的 Linux 里又输入 `exit`，这回机器继续启动，最后能在浏览器里读到一份脚本。**同样是退出，内核为什么作出不同反应？**

把屏幕暂时当成唯一能观察的仪器。每次切换画面，写下四件事。谁在执行，进程号 PID 是多少，它从哪个根目录查找 `/init`，文件描述符 1 连到哪里。哪怕可执行文件换了、目录里的文件没了、显示器黑了，只要能接着填这四格，整个启动过程就能解释。

[00:00:00–00:01:07](https://www.bilibili.com/video/BV17JDWBsEMi/?t=0) 这是虚拟化单元最后一次 Hacking Day。老师把许多历史和演示留作理解材料，提醒它们大多不直接考。前几讲修改游戏内存、实现 `pstree`、用 `sperf` 统计系统调用、观察 C 库和链接器，都从已经能用的系统出发。今天倒过来，要把那个环境搭出来。后面进入并发和持久化时，还要继续追问同时动一个对象会怎样，掉电后哪些状态会留下来。

## 进程换了程序，哪些东西还在

你在终端输入 `./probe`。Shell 可以先创建一个子进程，让它执行 `execve(path, argv, envp)`。这里 `path` 决定去哪里找文件，`argv` 是参数字符串的指针数组，`envp` 是环境字符串的指针数组。**创建进程和把执行内容换成另一段程序，是两次不同的决定。** 子进程一旦成功执行 `execve`，旧程序里的下一句就没有机会运行了。一般的路径查找失败则会返回错误，Shell 可以报告出来。

![进程初始栈和加载器的板书](os097/exec.png)
[00:01:08–00:03:24](https://www.bilibili.com/video/BV17JDWBsEMi/?t=68) 顺着左边的 SP 找到参数，再看右边的解释器和段表。地址空间、初始寄存器和内核保留的对象要分开检查。

### 从文件走到第一条指令

以 Linux x86-64 动态链接的 ELF 为例。ELF 是带有装载说明的二进制文件。磁盘上有代码字节，还要把它们放到进程可以取指的地址上。

1. 内核读程序头。每个 `PT_LOAD` 描述一段文件如何对应到一段虚拟地址，包含读写执行权限。若某段内存长度为 0x1800、文件只给出 0x1000 字节，多出的 0x800 即 2048 字节按零初始化。这就是未显式赋值的许多全局量能从零开始的基础。
2. `PT_INTERP` 若给出了动态链接器的路径，内核也装载该解释器的可装载段。`PT_GNU_STACK` 表达栈权限需求，`PT_TLS` 提供线程局部存储的初始化信息，两者不能按普通代码段照搬。动态链接器随后解析依赖、映射所需共享库并完成重定位。glibc 环境常见 `ld-linux`，musl 的库与解释器可由同一个文件承担。
3. 按 ABI 排好新栈。ABI 约定二进制程序与运行环境如何交接。取 `argv = {"probe","again",NULL}`、只有 `K=V` 一个环境项，每格 8 字节，有下面这段布局。字符串在另外的位置。

```text
SP +  0     2                    argc
SP +  8     指向 "probe"         argv[0]
SP + 16     指向 "again"         argv[1]
SP + 24     0                    参数数组结束
SP + 32     指向 "K=V"           envp[0]
SP + 40     0                    环境数组结束
SP + 48     辅助向量第一对的类型，下一格放值
   ...      例如 AT_ENTRY 给出主程序入口，AT_NULL 结束
```

4. 初始 PC 决定下一条指令。带解释器时先到解释器的入口，最终再到主程序入口。普通无解释器的静态程序可直接从自己的 `_start` 开始。C 的 `main` 通常还要再等运行库完成准备。
5. 文件若以 `#!/bin/busybox sh` 开头，查找重点就变了。Linux 识别脚本格式，转而装入 `/bin/busybox`，把 `sh` 和脚本名交给它。稍后在 `ps` 里可以直接认出这组参数。

### 一个能把课件简写辨清的实验

[00:03:24–00:05:18](https://www.bilibili.com/video/BV17JDWBsEMi/?t=204) 应用视角的目标是能读手册、设计小程序，验证每条系统调用对状态的影响。比如课件把文件描述符和信号处理并列为继承项。假如把旧程序里函数 `h` 的地址原封不动留给新程序，新地址空间中那一页很可能已经换成了别的代码。

按照 [Linux execve 手册](https://man7.org/linux/man-pages/man2/execve.2.html)，普通文件描述符默认保留，设了 `FD_CLOEXEC` 的在成功时关闭。装过处理函数的信号在新程序中恢复默认处置，原先忽略的信号在 Linux 中继续忽略。阻塞信号的掩码又是另一个状态。下面在新建空目录保存为 `probe.c`，只用自己的文件和子进程中的描述符。

```c
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <unistd.h>
static void h(int sig) { (void)sig; }
int main(int argc, char **argv) {
    if (argc == 1) {
        int f = open("data", O_RDONLY);
        if (f < 0 || f > 7 || dup2(f, 8) != 8 || dup2(f, 9) != 9) return 1;
        close(f);
        if (fcntl(9, F_SETFD, FD_CLOEXEC) < 0) return 2;
        if (signal(SIGUSR1, h) == SIG_ERR || signal(SIGUSR2, SIG_IGN) == SIG_ERR) return 3;
        printf("before %d\n", (int)getpid());
        fflush(stdout);
        execl("./probe", "probe", "again", (char *)0);
        return 4;
    }
    struct sigaction a, b;
    if (sigaction(SIGUSR1, NULL, &a) || sigaction(SIGUSR2, NULL, &b)) return 5;
    char c;
    if (read(8, &c, 1) != 1) return 6;
    printf("after %d byte=%c fd9=%d default=%d ignored=%d\n", (int)getpid(),
           c, fcntl(9, F_GETFD), a.sa_handler == SIG_DFL, b.sa_handler == SIG_IGN);
    return 0;
}
```

```sh
printf XY >data
cc -Wall probe.c -o probe
./probe
```

本机 macOS arm64 实测先打印 `before 84963`，再打印 `after 84963 byte=X fd9=-1 default=1 ignored=1`。具体 PID 每次会变。`dup2` 把同一打开文件接到 8 和 9，只有 9 带关闭标志。第二次进入 `main` 时参数变成两个，因而走另一条分支。读到 X、查不到 9、两个信号判断都为真，正好分辨了四种状态。`fflush` 在换程序前送出 C 库缓冲区，光保留 stdout 的描述符无法保住旧进程内存里的未写字节。

### 自测

若在第一次 `execl` 前先从 9 成功读走一个字节，然后保持原来的关闭标志，新程序将从 8 读到什么？删去参数 `again` 能否简化这个实验？

### 参考解答

8 和 9 指向同一个打开文件描述，读取 X 会把共享偏移推进到 1。成功换程序时只关掉 9，8 指向的对象仍在，因此读到 Y。若两次分别 `open` 同一路径才会有独立偏移。删掉 `again` 会使每次 `argc` 都为 1，重复进入换程序的分支，不能用来做这个对照。检验时只加一次 `read`，保持分支条件不变。

### 本章小结

把进程身份、用户内存、描述符表和信号处置分格记录。`exec` 可以保留第一格、重建第二格，并按规则筛选后两格。这正是一个 PID 接连运行几份启动代码的前提。

## 没有 fork 的终端怎样运行命令

![Ritchie 的论文首页和研究问题](os097/ritchie.png)
[00:05:18–00:06:07](https://www.bilibili.com/video/BV17JDWBsEMi/?t=318) Ritchie 在摘要里列出文件系统、进程控制和管道。沿这三条线读，会发现它们并非一次设计完毕。

设想一台一开始只需支持两台终端的机器。每台终端有一个执行位置。你希望用户能连续执行 `ls` 和编辑器，最少要添几个同时活着的进程？若不要求后台任务，每台终端只要一个就够。

![最初的命令解释器和后来的 MINIX 版本](os097/unix.png)
[00:06:14–00:07:54](https://www.bilibili.com/video/BV17JDWBsEMi/?t=374) 先得到和终端相连的 0、1，再读命令，最后由装载代码覆盖自己。能交替工作时还没有今天的父子进程关系。

按 [Ritchie 的回忆](https://pdos.csail.mit.edu/6.828/2008/readings/ritchie79evolution.html)，PDP-7 早期的 Shell 先关闭遗留的文件，再打开终端作标准输入和输出。打开命令文件后，把一小段装载代码放到不会马上被覆盖的地方，跳过去装入命令。命令执行 `exit` 时系统重新装入 Shell。顺序是 `Shell → ls → 新装的 Shell → 编辑器 → 新装的 Shell`。没有一个睡着的父 Shell 在等。

代价在下一个提示符出现前暴露出来。重新装入的 Shell 已经忘了之前的内存内容，得重新找到终端。当时没有今天这样的路径名和 `/dev` 层次，目录里要有名为 `tty` 的入口。若切进一个缺少它的目录，连重新打开输入输出都可能反复失败。目录中的名字与描述文件的 i-node 可以分开，一个文件能有多个名字。这个约束说明了为什么当初连切换目录也会影响能否登录和交互。

后来已有保存和恢复程序映像的机制，复制当前执行状态就足以产生另一个进程。老师提到的 **27 行** 是那台机器上 `fork` 系统调用所需的汇编行数。子进程可以安排输入输出再换程序，父进程保存自己的变量并等待。若要让 `cd` 改变接下来所有命令的工作目录，仍需在父 Shell 自己执行，改变子进程的目录再让它退出并无效果。

[00:07:54–00:08:49](https://www.bilibili.com/video/BV17JDWBsEMi/?t=474) 老师拿 GPT-2 推理作类比。先把一次前向计算和逐个生成 token 跑通，再考虑缓存旧位置的键值、把处理提示词和逐步生成分开。最小版要保留可检查的输入和输出，哪些状态值得留下可以在跑通后再判断。

### 在一台 16 位 MINIX 上验证

![教材的上下册和源码阅读起点](os097/book.png)
[00:08:49–00:11:43](https://www.bilibili.com/video/BV17JDWBsEMi/?t=529) 画面是《操作系统设计与实现》第二版下册。老师回忆 2009 年从书和源码两边来回读，把接口说明同实现对起来。

UNIX 的源码分发有许可限制。Tanenbaum 为教学编写 MINIX，让读者可以看到一个能运行的类 UNIX 系统。课上按教材世代记为 1987 年面向 UNIX V7 接口、1997 年面向 POSIX、第三代进而吸收 NetBSD 的用户空间工具。课件在第三代旁标 2006，[MINIX 项目作者的发布回顾](https://www.usenix.org/legacy/publications/login/2007-02/openpdfs/herder.pdf#page=2)把正式发布记在 2005 年 10 月。课上谈到 Intel 管理引擎中的部署，嵌入式部署量和人直接使用的桌面数量要分开看。

![启动目标选择 1.7 并链接磁盘映像](os097/minix.png)
[00:11:46–00:12:11](https://www.bilibili.com/video/BV17JDWBsEMi/?t=706) Makefile 选中 `minix-1.7`，注释里还有 2.0。`hd.img` 是指向所选硬盘映像的链接，仓库名不能决定启动出的版本。

![磁盘、软盘及根文件系统映像的文件名](os097/hd.png)
[00:12:12–00:12:38](https://www.bilibili.com/video/BV17JDWBsEMi/?t=732) 看名字中的 `hd-64MB` 和 `root-720kB`。这是磁盘映像的标注，下面启动屏另有内存统计。

![启动屏的版本、保护模式与可用内存](os097/boot1.png)
[00:12:46–00:14:02](https://www.bilibili.com/video/BV17JDWBsEMi/?t=766) 启动屏显示 MINIX 1.7.5、16 位保护模式、QEMU 硬盘 hd0。按屏幕给出的 K 为单位，15945 减 206 再减 0 正好是可用的 15739。

课堂用树莓派上的 QEMU 来提供模拟机器，`make run` 后进入旧系统。[演示映像的来源](https://github.com/davidgiven/minix2)包含不同版本，练习宜使用隔离虚拟机里的可丢弃副本。Shell 的方向键不能像现代 fish 或 zsh 那样调出上一条，老师重新输入命令。`vi` 的冒号命令保留了行编辑器 ex 的使用方式，输入 `i` 开始插入，按 Esc 后以 `:wq` 保存退出。

![课堂四行程序中 x 的声明和 sizeof 表达式](os097/int.png)
[00:14:08–00:14:59](https://www.bilibili.com/video/BV17JDWBsEMi/?t=848) 老师在 `a.c` 里声明 `int x` 并打印 `sizeof(x)`。这里取的是类型占用的字节数，没给 x 赋值也不需要读取它的值。

![管道、编译警告、文件格式和结果 2](os097/out.png)
[00:14:59–00:15:48](https://www.bilibili.com/video/BV17JDWBsEMi/?t=899) 从上往下分别是管道返回 4、旧编译器给出两条警告、`file` 报告 16 位 MINIX-PC 程序，最后 `./a.out` 输出 2。

手动追一次 `cat a.c | wc -l`。Shell 建管道，给左边程序把描述符 1 接到写端，给右边把 0 接到读端，各自关掉多余端点。`cat` 把文件字节写进去，`wc` 数其中的换行字节。所有写端都关闭、数据耗尽后它读到 EOF，才把 4 写到自己的 1，也就是终端。若 Shell 一直持有一个写端，即使 `cat` 已结束，`wc` 也可能卡在等输入。

课堂旧编译器接受旧式 `main()` 和未经声明的 `printf`，同时发出警告。下面是可在现代 C99 及以后环境使用的四行对照，`%zu` 匹配 `sizeof` 返回的 `size_t`。最后一行末尾也要有换行。

```c
#include <stdio.h>
int main(void) {
    int x; printf("%zu\n", sizeof(x));
}
```

```sh
cat a.c | wc -l
cc -Wall a.c
file a.out
./a.out
```

本机实测依次得到 4、编译成功、Mach-O 64 位 arm64、4。两个 4 的含义不同。一个由源文件的换行数决定，一个由目标 ABI 的 `int` 宽度决定。64 位环境里 `int` 仍可为 4 字节，因此单靠大小不能反推出 CPU 的全部能力。

### 哪个程序真的替你读了文件

![手册中命令、系统调用和库例程的分册](os097/man.png)
[00:15:48–00:16:17](https://www.bilibili.com/video/BV17JDWBsEMi/?t=948) `man man` 里第 1 节列用户命令，第 2 节列系统调用，第 3 节列库函数。问怎样启动程序和问程序如何请求服务，应查不同的节。

![旧系统中的测试代码和 tools 目录](os097/src.png)
[00:16:17–00:16:48](https://www.bilibili.com/video/BV17JDWBsEMi/?t=977) 终端能列出 `/usr/src/test` 下的测试以及 `tools/init.c`、`tools/ps.c`。老师指出可以在系统内继续构建，课堂没有展示一次从头完成的系统自编译。

![文件系统服务对设备读写的入口](os097/io.png)
[00:16:48–00:18:18](https://www.bilibili.com/video/BV17JDWBsEMi/?t=1008) 在主机侧打开 `fs/device.c`，文件开头把设备读写、打开、关闭和控制请求分开。沿着一次 `read` 去找执行者，比一口气读完目录容易。

[00:18:18–00:20:52](https://www.bilibili.com/video/BV17JDWBsEMi/?t=1098) 老师让几名同学分别承担文件、内存和处理器相关工作。把分工用于上面的 `cat`，用户提出“从 fd 3 取最多 100 个字节到地址 p”。在微内核安排下，库把请求交给文件服务。这个服务用调用者身份和 fd 找到打开文件，命中缓存便可组织返回，缺块时还要向驱动请求 I/O。内核负责保护、消息传递和调度等基础机制。服务在另一个地址空间，数字 p 不能当作自己的普通指针使用，必须经受控复制或授权映射传数据。请求方等待回复时可以换别人运行。

把消息收发抽象为 send 和 receive 有助于分工。实际系统还要管理中断、权限和内存等。不同代 MINIX 的驱动位置也不同，[项目作者对架构演进的说明](https://www.usenix.org/legacy/publications/login/2007-02/openpdfs/herder.pdf#page=2)特别谈到把驱动移出内核。宏内核可以在内核地址空间里直接调用文件系统和驱动函数，减少部分跨边界开销。微内核把故障和权限分隔开，代价可能包含消息往返、数据交付和调度。比较时要控制缓存命中、消息长度和实现方式。

### 自测

四行程序最后一行仍有右花括号，但去掉最后一个换行符。`wc -l` 会打印几？若管道写端在父 Shell 中留着，为什么又有可能连这个数也看不到？若文件服务得到 p 的数值，它能直接往自己的 p 写吗？

### 参考解答

只剩三个换行字节，正常读至 EOF 会得到 3。父进程还留着写端时，管道为空也不能判定再无数据，读者会继续等。关闭父进程的多余写端即可检验。p 只在调用者的映射下有约定的含义，服务要按受控的数据传递方式返回结果。直接写自己的同值地址可能出错，也可能悄悄改坏无关数据。

### 本章小结

一个稳定的命令行体验可以由多种机制实现。看得见的是四行、两个字节和一个提示符，支撑它们的是映像、管道端点、文件服务和进程间的等待关系。

## Linux 开始时借了什么，又自己实现了什么

![1991 年的消息和课堂类比](os097/birth.png)
[00:20:52–00:23:33](https://www.bilibili.com/video/BV17JDWBsEMi/?t=1252) 先看目标机器 386 和 486，再看 April 与 8 月 25 日。一个已经做了几个月的小系统开始向真正的使用者征集反馈。

1991 年，赫尔辛基的学生 Linus Torvalds 在 Usenet 新闻组 `comp.os.minix` 发帖。老师把这件事比作 21 岁的同学把加了功能的 OSLab 发到大家常用的论坛。目标很具体，先让自己手头的 386 兼容机跑得起来。GNU 已有编译器和 Shell，GNU 自己的内核项目也在进行。一个刚诞生的内核怎样用上别人已有的工具？

| 层面 | 已有条件 | 仍要解决的问题 |
|---|---|---|
| 构建 | 能在 MINIX 环境用工具编译和准备磁盘 | 需要让产物能在目标机上装入执行 |
| 磁盘 | 已有工具能生成 MINIX 格式的文件系统 | 新内核得读懂块、目录项和 i-node，能把名字解析到文件内容 |
| 运行 | 已有 GNU Bash、GCC 等程序 | 要让相应版本或移植版能创建进程、读写、等待和申请内存 |
| 后续自举 | 刚启动时借用别的系统准备材料 | 工具在新系统内可用后，才有机会在其中重新构建自身 |

课堂说早期需要把盘格式化为 MINIX 格式。查 [Linux 0.01 发布说明、原帖和文件清单](https://kernel.googlesource.com/pub/scm/linux/kernel/git/nico/archive/%2B/v0.01)，可以看到作者明确讨论自己的文件系统实现和 MINIX 的差别。**复用的是盘上约定。** 若两段代码都能按同一个偏移读出文件长度，就能共享这份数据，完全不必调用另一套内核。反过来，能读出 Bash 的文件字节也不保证这份二进制的指令集、装载格式和调用约定匹配。

### 同一个设计在什么时候才有用

[00:23:33–00:25:32](https://www.bilibili.com/video/BV17JDWBsEMi/?t=1413) 老师从 Rosenblatt 的感知机讲到后来神经网络的机会。补一个检验。若只有一个线性阈值，要求异或的两个正例满足 `w₁+b>0` 和 `w₂+b>0`，相加得 `w₁+w₂+2b>0`。两个负例要求 `b≤0` 和 `w₁+w₂+b≤0`，相加得到相反的不等式。增加学习时间不能解除这个矛盾。换了表征就不同，例如先算出“至少一个为 1”和“两个都为 1”，再把后者从前者减去。这个限制有明确的模型前提，不能推广到所有多层网络。

![CUDA 使用体验与同一时代的 AlexNet](os097/gpu.png)
[00:25:32–00:27:13](https://www.bilibili.com/video/BV17JDWBsEMi/?t=1532) 2012 年的两条线索放在同一页。Linus 对设备厂商支持 Linux 的态度很不满意，Krizhevsky、Sutskever、Hinton 则在用 GPU 训练 AlexNet。

写 CUDA 的人、维护驱动的人、训练模型的人关心的成本各不相同。老师回忆自己当时觉得 CUDA 麻烦，也提到后来的 AlphaGo、GPT-3。把后来的市场表现倒推成 2012 年每个人都应该看出的结论，会漏掉数据、算法和硬件同时变化的条件。

![Just for Fun 和规划研究任务的两段材料](os097/plans.png)
[00:27:13–00:30:30](https://www.bilibili.com/video/BV17JDWBsEMi/?t=1633) David Diamond 参与写作的传记强调偶然性，下面是 2025 年 12 月会议材料和老师引述的发动机故事。它们讨论如何让新想法出现。

老师担心只照预先规定的结果组织工作，会放弃一开始看起来不够体面的尝试。会议材料、个人回忆和发动机故事并不构成有对照组的研究。对自己的项目，一个可以执行的做法是定清需要检验的困难，允许第一版在单一机器、单一用户条件下工作，记录它恰好在哪个条件下开始失败。

### 宏内核真的会被淘汰吗

![Tanenbaum 提出宏内核与可移植性两项批评](os097/debate.png)
[00:30:30–00:32:12](https://www.bilibili.com/video/BV17JDWBsEMi/?t=1830) 上半段讨论文件系统与内存管理放在哪里，下面转到可移植性。讨论一个系统“过时”之前，先分开这两项判断。

1992 年 1 月 29 日，Tanenbaum 在同一个新闻组质疑 Linux。他偏爱把服务拆开，还担心绑死在 386 上。Linus 的回应把现实约束摆上桌，手边的处理器能用哪些功能、谁可以用上代码、现在能跑哪些程序，都会影响选择。[论战存档](https://www.oreilly.com/openbook/opensources/book/appa.html)中还能读到署名 Ken Thompson 的回帖，认为宏内核容易起步，改动一多也容易混乱。老师和该书导言把作者认作 UNIX 的共同创造者。画面中的署名单位是 Georgia Tech，单凭帖子本身无法独立确认身份。论点可以直接用后面的并行例子检验。

![内核代码规模随版本演进的图与 2003 年标线](os097/scale.png)
[00:32:12–00:34:32](https://www.bilibili.com/video/BV17JDWBsEMi/?t=1932) 横向按内核版本推进，蓝色面积的高度表示源码行数的数量级，红线标出 2003 年。曲线增长表示代码更多，不能读成吞吐量提高，也不能据此算出云计算的独立贡献。

假设两颗 CPU 各跑一个进程，同时要读两个互不相干、都已缓存的文件。

- 在用户态，两颗 CPU 可以同时算。进入被同一把大内核锁保护的区域后，A 拿锁，B 即使访问别的文件也得等，A 释放后 B 才能进入。若两次临界区各花 5 微秒，无其他开销，完成两个至少需 10 微秒。
- 拆成按对象保护，若这两条路径完全独立，理想情况下可重叠到约 5 微秒。现在还得证明两次操作有没有共同更新缓存、目录或引用计数。两个 CPU 若按相反顺序拿两把锁，甚至可能互等。
- 对读多写少的共享结构，可以让读者暂时沿旧指针读，写者准备好新副本后发布新指针。原来的读者走完之前不能释放旧副本。这是 RCU 的关键。只更新指针就立即释放，会把仍在读的 CPU 留在已失效的存储上。写者之间的协调也没有凭空消失。

时间线需要比口述更细。[Linux Symposium 的回顾](https://www.kernel.org/doc/ols/2004/ols2004v2-pages-195-208.pdf)记载 Linux 2.0 支持对称多处理，绝大部分内核路径受大锁限制，2.2 已在信号、中断和部分 I/O 等处拆锁，2.4 继续推进。RCU 在 2002 年进入 2.5 开发序列。[内核发布档案](https://www.kernel.org/pub/linux/kernel/v2.6/)中的 2.6.0 对应 **2003 年 12 月**，与投影片一致。老师还提到后来 4.x 期间代码量的一次回落，并当场指出这幅图上看不到，不能从图上量出这次下降的大小或原因。

[00:34:32–00:36:19](https://www.bilibili.com/video/BV17JDWBsEMi/?t=2072) IBM 等厂商参与、服务器和云计算的需求，让许多早期不迫切的改造变得值得投入。回到论战，能先服务真实用户、能否在以后修好结构问题，两种能力都有价值。获得使用者的反馈也改变了下一轮可以投入的资源。

### 自测

某系统可以在 MINIX 上编译，能读取 MINIX 磁盘里的文件，却无法直接运行另一架构的 Bash。三条观察矛盾吗？若把它的所有文件操作放进同一个服务进程，就必然能让两颗 CPU 同时处理两次读吗？

### 参考解答

不矛盾。编译证实工具链能产出文件，读盘证实理解磁盘格式。执行还要查机器类型、装载器和依赖。单个文件服务如果串行处理消息，两次读仍然排队。可固定请求和缓存条件，记录两个请求进入和离开实际处理段的时刻，检查处理段能否重叠。只看两个调用者都在等待并不能证明并行。

### 本章小结

先分清共享格式、共享接口和共享实现，再讨论架构。能运行是第一道检验，改动、扩展和隔离故障的代价要在具体工作负载上再测。

## 把一则技术故事变成可以核对的原型

[00:36:15–00:37:18](https://www.bilibili.com/video/BV17JDWBsEMi/?t=2175) 老师用《硅谷之火》里的 Altair 8800 和纸带上的 BASIC 解释早期原型的尺度。[计算机历史博物馆的记录](https://computerhistory.org/blog/1-to-1-billion-eight-exponential-entrepreneurial-stories/)把这份 1975 年的解释器归于 Paul Allen 与 Bill Gates。小到能用纸带带走的解释器，已经可以检验人能否在这台机器上编程。

### 读一篇长文时保留什么

老师展示自己的论文阅读目录。先把 PDF 交给能提取文字的工具，扫描件要经 OCR，按需要生成不同长度的中文文本。课堂谈到豆包、后来用于课堂交互的千问 3.6 Plus，以及自己控制调用过程的代码工具。这里值得复用的是输出分工。

![idea 和 abstract 两种长度的阅读文本](os097/abstract.png)
[00:37:18–00:37:54](https://www.bilibili.com/video/BV17JDWBsEMi/?t=2238) `idea.txt` 便于筛选文章，`abstract.txt` 保留研究对象、背景和几个关键机制。两段都能用来定位下一步要查哪页。

![一页版把 fork、目录和命令连接起来](os097/page.png)
[00:37:54–00:39:28](https://www.bilibili.com/video/BV17JDWBsEMi/?t=2274) `one-page.txt` 展开了目录项、27 行汇编和 Shell 的变化。遇到具体数字或年代，就有了回原文核对的目标。

用这篇文章做一次检验。极短版只说“文件系统、进程、管道”。摘要版再解释离开 Multics 项目和借用 PDP-7 的背景。一页版应能回答早期为什么需要目录中的 `tty`。最后回到原文查三处因果。i-node 和目录早于完整路径名，装载程序的能力早于独立的 `exec` 系统调用，`fork` 的成本因已有的交换机制而降低。McIlroy 推动的管道到 1972 年才出现，早期管道语法还试过复用重定向符号，竖线让两条命令的分界更清楚。别把今天熟悉的 `cat a.c | wc -l` 放回最早只有一个执行位置的终端上。

### 压短回答后，怎样知道有没有省成本

![软硬件协同设计、程序正确性与短输出三个例子](os097/prototype.png)
[00:39:28–00:43:33](https://www.bilibili.com/video/BV17JDWBsEMi/?t=2368) 课堂把借助 Copilot 做原型、给 CrazyOS 增加硬件指令的设想、编译器错误和 caveman 式短输出放在一起。共同困难是给原型一个能明确判对错的测试。

若设想一条新指令能加速 CrazyOS，先写明执行前哪些寄存器和内存可见，执行后哪些允许变化。再用旧指令实现同一效果，给两边相同输入，比较结果和成本。单个例子通过只说明这条路径可行。老师谈及模型发现程序问题的报道，也强调了错误有没有实际影响这个争议。谈到编译器时，约 150 个是他对过去项目的回忆，“一两千”是设想。两者都没有在这堂课里给出可复算的统一评测。程序结果不同还得排除源程序自身语义未定义、选项不同等解释。

[00:43:33–00:44:45](https://www.bilibili.com/video/BV17JDWBsEMi/?t=2613) 老师常用英文提问，要求工具简短地用中文回答。caveman 把压缩推得更远。删掉礼貌套话可能不影响执行，删掉“只在虚拟机里”就完全不同。错误能否被自动发现，决定了再次尝试有没有用。

**补充计算。** 设每次成功概率为 p，各次独立，错误能可靠检测，单次总成本为 c，成功就停，最多试三次。把是否需要第 1、2、3 次的概率相加，得到

$$
E[N]=1+(1-p)+(1-p)^2,\qquad
P(成功)=1-(1-p)^3,\qquad E[C]=cE[N].
$$

假定长回答一次花 1 个成本单位、一次成功率为 0.90。若允许短回答每次用 0.55 个单位，p 为 0.60，最多三次的成功率就是 `1−0.4³=0.936`，平均成本 `0.55×1.56=0.858`。这是一组说明假设的数字。若长回答也能试三次，它的成功率会变成 0.999，平均成本 1.11，选择取决于可接受的失败率。输入、工具时间和额外核验都要计入成本。

[00:44:45–00:46:12](https://www.bilibili.com/video/BV17JDWBsEMi/?t=2685) 老师以审稿时见到的复杂方案和简单提示作比较，鼓励学生把想法先做成能受检验的小东西，也谈到职业选择的不确定性。若一个系统堆了五个部件，最有价值的一项对照是删掉其中一个，看固定输入上的结果、代价和失败类型怎样变化。

### 自测

若短回答有 40% 的任务会因始终漏掉同一条约束而失败，剩下的任务第一次便成功，错误可检测，最多三次。它和上面的短回答首轮成功率相同，最终成功率与平均成本也一样吗？

### 参考解答

在这组条件下，第一次失败后仍会失败。成功率停在 0.60，平均尝试数为 `0.6×1+0.4×3=1.8`，成本为 `0.55×1.8=0.99`。检查失败样本是否总是同一批，就能检验独立性假设。对永久漏掉的约束，应该把条件明确写回输入并增设检查项。

### 本章小结

缩短叙述能帮助筛选，原型能缩短试验周期。对决定结论的条件、数字和执行顺序，仍需保留回到原文或实测的途径。接下来，课堂上关于一个启动归档的第一次回答就会被实物推翻。

## 让 Linux 只运行一个程序

![从进程初始状态回到 CPU 初始状态](os097/reset.png)
[00:46:12–00:47:45](https://www.bilibili.com/video/BV17JDWBsEMi/?t=2772) 上半块从 `execve` 开始，假设已经有程序在请求装载。下半块从复位开始，此时还没有任何 Shell 能发出这个请求。

CPU 复位后按硬件约定开始取指。这个约定给了开始执行的条件，不能由此推出所有内存都已经清零。固件初始化必要设备，引导程序把内核、启动参数以及可选的初始文件归档放到可用位置，移交执行权。不同平台可以合并部分步骤。引导程序要解决的是内核怎样进入内存，ELF 用户程序的加载器要解决的是怎样在已经存在的内核中建立程序映像。

内核准备内存、调度、中断和基础设备后，创建最初的任务。将成为用户空间 PID 1 的任务先运行内核初始化代码，再通过内核内部的执行路径装入第一个用户程序。此后用户进程能主动请求服务，内核还会响应中断、调度进程、在后台回写数据。说内核成为服务提供者，并不意味着它只会等待一条系统调用。

![第一个应用和初始文件集合之间的依赖](os097/boot.png)
[00:47:45–00:49:20](https://www.bilibili.com/video/BV17JDWBsEMi/?t=2865) 先在内存中准备终端和启动文件，才能启动那个负责准备磁盘环境的程序。这里暂时不用假定硬盘已可读。

### 谁把第一个文件交给内核

若磁盘驱动本身存在还读不了的磁盘上，先读驱动还是先访问磁盘？一种办法是把驱动编进内核，另一种是把启动时就会用到的文件先交给引导程序。后者就是本例中 initramfs 的用途。它是可以解到内存根文件系统上的归档，解开之后看见的文件名可以像普通路径那样查找。下面明确区分三样东西。

| 交给 QEMU 的东西 | 在客机中起的作用 | 在课堂最小例中 |
|---|---|---|
| `-kernel` 指定的内核映像 | 在特权态提供系统调用和硬件管理 | x86-64 Linux 内核 |
| `-initrd` 指定的字节流 | 内核依据格式处理初始文件 | gzip 压缩的 newc 归档，带一个外加的 `/init` |
| `-append` 传入的字符串 | 决定内核日志终端和早期启动程序等 | `console=ttyS0 rdinit=/init` |

### 只写 38 个字节

![最小汇编程序的 write 和 exit](os097/write.png)
[00:49:20–00:50:11](https://www.bilibili.com/video/BV17JDWBsEMi/?t=2960) 看 `addr1`、`addr2` 和两次系统调用。第一个地址指向消息，两个标号相减给出字节数。第二次调用把 1 作为退出状态。

[课堂最小程序与构建文件](https://jyywiki.cn/OS/demos/virtualization/linux-minimal/)用宏填写寄存器。下面把同一动作展开成 GNU 汇编，文件名 `mini.S`。这个版本把文本放进只读数据段，采用相对 PC 的寻址。目标为 Linux x86-64，未使用 C 运行库。

```asm
.section .rodata
msg: .ascii "\033[01;31mThis is a minimal binary.\033[0m\n"
end:
.text
.globl _start
_start:
    mov $1, %eax
    mov $1, %edi
    lea msg(%rip), %rsi
    mov $(end-msg), %edx
    syscall
    mov $60, %eax
    mov $1, %edi
    syscall
.section .note.GNU-stack,"",@progbits
```

| 即将执行的指令 | RAX | RDI | RSI | RDX | 预期可见效果 |
|---|---:|---:|---|---:|---|
| 第一次 `syscall` | 1，write | 1，标准输出 | `msg` 的地址 | 38 | 终端接收字节，若全部写完 RAX 变成 38 |
| 第二次 `syscall` | 60，exit | 1，状态值 | 本次不用 | 本次不用 | 当前单线程程序退出 |

写 EAX 等低 32 位寄存器会把对应 64 位寄存器高半清零。Linux x86-64 的第 4 个系统调用参数才用 R10，不能机械套用普通函数调用约定。这里三个参数够用。

`\033` 是一个转义字节。开头的颜色控制序列共 8 字节，英文正文 25 字节，恢复颜色 4 字节，换行 1 字节，一共 `8+25+4+1=38`。`.ascii` 不附加字符串结束符。识别 ANSI 的终端把控制序列解释为颜色，重定向到文件就能看到原来的字节。课堂程序省略了短写、错误检查和重试，不能把任何一次 `write` 都假定成写满。

![静态目标文件和同一条消息在命令行中的表现](os097/static.png)
[00:50:11–00:50:56](https://www.bilibili.com/video/BV17JDWBsEMi/?t=3011) 一个没有自己的动态链接器和库目录的文件树，最适合先放静态可执行文件。认清目标架构还能解释为什么老师的 ARM 主机上能看到这行输出。

课堂树莓派运行 ARM64 Linux，示例使用 x86-64 指令。若宿主已通过 [binfmt_misc](https://docs.kernel.org/6.1/admin-guide/binfmt-misc.html) 注册 [QEMU 用户模式](https://www.qemu.org/docs/master/user/main.html)，执行异构程序时可以由模拟器翻译指令和系统调用，服务最终由宿主内核提供。下面出现的 `qemu-system-x86_64` 则要模拟一整台计算机，它会启动另一份内核。这次使用的是从别的机器取得的 amd64 内核，不能直接把树莓派的本机内核当作 x86 内核。

### 构建一台没有硬盘的实验机

![构建目录里 init 的来源与归档管道](os097/pack.png)
[00:50:56–00:51:33](https://www.bilibili.com/video/BV17JDWBsEMi/?t=3056) 从暂存树内部遍历，使归档成员叫 `./init`。若在它的上一级打包，很可能得到 `./root/init`，此时内核在根目录下找不到目标。

![QEMU 的内核、初始文件与命令行参数](os097/qemu.png)
[00:51:33–00:52:31](https://www.bilibili.com/video/BV17JDWBsEMi/?t=3093) 两份输入分别经 `-kernel` 和 `-initrd` 交给客机。课堂配置优先硬件加速，条件不满足时可用 TCG 翻译。

下面是等价的精简复现。使用全新的普通用户目录，准备可信、支持 initramfs、gzip 和串口控制台的 x86-64 Linux 内核文件 `vmlinuz`，以及 GNU 工具、GCC 和 QEMU。只让没有磁盘、网络和宿主目录共享的临时虚拟机运行这个初始程序。文件名 `root` 是当前实验目录中的子目录。

```sh
mkdir root
gcc -nostdlib -static -no-pie mini.S -o root/init
readelf -h -l root/init
( cd root && find . -print0 | cpio --null -o -H newc ) | gzip -9 > initramfs.cpio.gz
gzip -dc initramfs.cpio.gz | cpio -it
qemu-system-x86_64 -m 512 -accel tcg -nographic -nic none -no-reboot \
  -kernel ./vmlinuz -initrd ./initramfs.cpio.gz \
  -append 'console=ttyS0 rdinit=/init'
```

先查 ELF 有可执行入口和 `LOAD` 段、没有必须另找的 `INTERP`，再查归档能列到 `init`。`-print0` 和 `--null` 配套，用 NUL 分隔文件名。归档输出留在所遍历目录之外，避免把它自己包进去。若系统停在 panic 画面，使用 QEMU 终端的 Ctrl+A 后按 X 结束这台实验机。

本机用 `clang -target x86_64-linux-gnu -c mini.S -o mini.o` 做了交叉汇编，`file` 识别出 x86-64 ELF 可重定位目标，检查到装入长度 38 的指令和两处 `syscall`。可重定位目标还要链接才能作为入口。本机未运行整机模拟，下面的启动输出来自课堂实机演示。

### 第一个文件的选择分两段

![课件列出的初始文件、控制台和后备入口](os097/rdinit.png)
[00:52:31–00:54:28](https://www.bilibili.com/video/BV17JDWBsEMi/?t=3151) 投影片把第一个进程和标准输入输出并排列出。课堂还查了内核文档，让助手对着 Makefile 解释打包过程。检查一条解释是否成立，可以把归档成员、启动参数和后面打印的路径逐一配对。

以画面里的 6.1 系列为界，对照 [内核初始化代码](https://raw.githubusercontent.com/torvalds/linux/v6.1/init/main.c) 和 [启动参数说明](https://www.kernel.org/doc/html/v6.1/admin-guide/kernel-parameters.html)。

1. 内核等待初始归档就绪，尝试打开 `/dev/console` 并复制成标准输入、输出、错误所需的描述符。Linux 6.1 的[默认内置归档清单](https://raw.githubusercontent.com/torvalds/linux/v6.1/usr/default_cpio_list)包含 `/dev`、字符设备 `/dev/console`（5,1）和 `/root`。外加的归档只提供一个文件，不等于最后整个根里只有它。自定义内核配置可以改变内置内容。
2. `rdinit=` 选择早期用户程序，默认路径为 `/init`。若早期路径未通过可访问性检查，会进入准备常规根文件系统的流程。若它可用且成功执行，控制权就在该程序中，内核不会接着把后面几个文件全运行一次。
3. 若尚未成功移交，才考虑 `init=`、内核编译时的默认选择和后备路径。显式 `init=` 指定的目标执行失败会触发报错停机。常见后备顺序为 `/sbin/init`、`/etc/init`、`/bin/init`、`/bin/sh`。早期文件存在却缺少解释器，也可能在执行时失败，不能假定与早期路径根本不存在走完全一样的分支。

![客机启动时的内核版本与架构](os097/linux.png)
[00:54:34–00:55:06](https://www.bilibili.com/video/BV17JDWBsEMi/?t=3274) 日志标明 6.1.0-32-amd64。这里看到的是客机自己的 Linux，已经越过直接在宿主运行单个程序的阶段。

![内核运行 init 后出现红字和停止信息](os097/panic.png)
[00:55:06–00:55:47](https://www.bilibili.com/video/BV17JDWBsEMi/?t=3306) 日志在约 4.839114 秒进入 `/init`，出现红色正文，约 4.885367 秒报告启动进程退出。两者差 46.253 毫秒，包含调度和输出等开销，不能当作一次系统调用的耗时。

![错误栈中的退出调用与第一个进程](os097/init.png)
[00:55:47–00:56:33](https://www.bilibili.com/video/BV17JDWBsEMi/?t=3347) 从退出路径和 PID 1 反推。已经成功印出红字，故障点在程序主动退出，不能再归因于找不到这个程序。

普通进程退出后，父进程有机会收取状态并继续执行。这里退出的是整个系统初始 PID 命名空间中 PID 1 的最后一条线程。对照 [Linux 6.1 的退出路径](https://raw.githubusercontent.com/torvalds/linux/v6.1/kernel/exit.c)，内核在此处触发 panic。正常退出值 1 进入状态字时移到高一个字节，`(1 & 255) << 8 = 256 = 0x00000100`。改成 0 能改变打印的状态字，仍然会失去系统依赖的初始化进程。真正可持续的做法是让它继续管理子进程并回收退出状态，或让它成功 `exec` 到承担这些责任的下一份程序。反方向推理要谨慎，若没见到红字，先查执行错误、描述符 1 的去向和日志是否被完整收集，单凭沉默不能判定程序崩溃。

### 自测

甲机器出现红字后报 `exitcode=0x00000000`。乙机器从未出现红字，日志说执行 `/init` 时找不到文件，归档中却能列出可执行的 `init`。各自先查什么？假定乙的程序是动态链接的。

### 参考解答

甲已经执行到输出，检查 PID 1 最后是否正常返回或调用了 `exit(0)`。零状态不保证它可以退出。乙先确认归档内路径和权限，再用 `readelf -l` 找 `INTERP` 路径，检查客机此时的根里是否真有这个解释器。宿主机上有同名文件没有帮助。若是解释器已经运行以后才找不到共享库，通常会先看到解释器报出的库名，这是另一阶段。

### 本章小结

控制第一个进程要同时满足文件可达、格式和依赖可装入、初始 I/O 可用、PID 1 有后续工作。红字只检验到了前面几项。

## 解包没看见 init，怎样找出漏读的字节

把极小示例换成树莓派实际启动用的映像。现在有两种合理假设。它可以只给内核一些预先加载的驱动，早期程序留给磁盘。也可以自带足够的工具，在磁盘准备好之前先运行脚本。能把两者区别开来的观察，是检查完整输入中还有没有别的归档和入口。

![首次读取只报告内核模块和 398 个文件](os097/wrong.png)
[00:56:33–00:57:34](https://www.bilibili.com/video/BV17JDWBsEMi/?t=3393) 初次工具读出了 8864 blocks。助手据此把整份文件描述成只有模块、没有 `init` 的精简归档。此时只能证明刚读完的部分没有入口。

![第一次展开后目录统计约为 7.3M](os097/size.png)
[00:57:34–00:57:59](https://www.bilibili.com/video/BV17JDWBsEMi/?t=3454) 文件从 `usr/lib/modules/6.6.62+rpt-rpi-2712` 一路汇总到顶层都是约 7.3M，而输入映像约 23M。老师正是据此追问有没有读全。

### 先分清三种“大小”

这里的 `du` 显示落盘占用，受小文件分块和目录影响。`cpio` 的 block 计数在本例中按每块 512 字节解释。映像本身的文件长度又是第三个数。归档元数据、压缩和填充都会影响这些数之间的关系。因此 23M 与 7.3M 的反差足够提出问题，不能直接相减就宣称漏了 15.7M。

![重新考虑多个 cpio 归档串联的可能](os097/double.png)
[00:58:00–00:58:56](https://www.bilibili.com/video/BV17JDWBsEMi/?t=3480) 文件开头是可读的 newc 头。一次 `cpio` 遇到本段的结束标志便可以停止，此时仍需检查后面未解析的字节。

![首段结束标志和后面数据的十六进制表示](os097/trailer.png)
[00:58:56–00:59:18](https://www.bilibili.com/video/BV17JDWBsEMi/?t=3536) 原始输出在 `TRAILER!!!` 附近给出后面还有 19,083,203 字节，跳过零填充可看到 `28 b5 2f fd`。这才是定位下一段压缩格式的实物依据。

![第二段被解成 57701888 字节并再次作为 cpio 读取](os097/zstd.png)
[00:59:18–00:59:50](https://www.bilibili.com/video/BV17JDWBsEMi/?t=3558) 解压工具打印字节数，第二次 cpio 报告 112699 块。两处读数可以交叉检查。

按 [Linux 6.1 的缓冲区格式说明](https://docs.kernel.org/6.1/driver-api/early-userspace/buffer-format.html)，一个 initramfs 字节流可以含多个归档，中间有零填充，某些段可以被压缩。把课堂数据放回对应层次。

| 观测 | 计算 | 可以得出的结论 |
|---|---|---|
| 首次报告 8864 块 | `8864 × 512 = 4,538,368 B` | 第一段读取量约 4.54 MB，工具可能有缓冲，仍须核边界 |
| 标志后还有 19,083,203 B | 除以 1,048,576 约 18.20 MiB | 这个数量级值得查第二段，不能把它全部当作压缩净载荷 |
| 解压后 112699 块 | `112699 × 512 = 57,701,888 B`，约 55.029 MiB | 和解压工具打印的一致，为第二份归档的大小 |

![第二次检查能看到 init、bin、lib、scripts 等入口](os097/root.png)
[00:59:50–01:00:24](https://www.bilibili.com/video/BV17JDWBsEMi/?t=3590) 这一次列的是第二段解出的树，根部确有 `init`。若想还原内核的完整初始视图，还要按顺序考虑各段解入同一个根的效果。

### 在空目录里复现一次漏读

下面只生成自己的两个小文本文件。用 Python 3 运行，环境需要支持 newc 的 `cpio` 及 `zstd`。文件名 `init` 只作标记，没有可执行权限。全程只列出成员，既不用读取本机启动文件，也不用执行归档里的内容。

```python
import subprocess as sp
from pathlib import Path

def make(name, body):
    Path(name).write_bytes(body)
    return sp.run(['cpio','-o','-H','newc','-0'], input=name.encode()+b'\0',
                  capture_output=True, check=True).stdout

def names(data):
    return sp.run(['cpio','-it'], input=data, capture_output=True,
                  check=True).stdout.decode().splitlines()

first = make('driver.txt', b'only a marker\n')
next_part = make('init', b'not executable, for archive inspection only\n')
image = first + sp.check_output(['zstd','-qc'], input=next_part)
print(len(first), len(next_part), image[:6], names(image))
print(image[len(first):len(first)+4].hex())
rest = sp.check_output(['zstd','-qdc'], input=image[len(first):])
assert rest == next_part
print(names(rest))
```

本机 bsdcpio 3.5.3 实测两个未压缩归档各 512 字节。合起来的镜像这次长 661 字节。第一次直接列整个镜像只得到 `driver.txt`，开头是 `070701`。从偏移 512 读出的四字节为 `28b52ffd`，解压后逐字节等于第二个归档，再列一次得到 `init`。元数据、版本和对齐策略可能改变长度。示例可以用 `len(first)`，因为第一段是我们亲手制作的。

**如果事先不知道偏移呢？** newc 每项从 6 字节魔数开始，接 13 个各占 8 个 ASCII 字符的十六进制字段，一共 `6+13×8=110` 字节。名称长度字段包括结尾 NUL，文件大小字段只计数据。先跳过名称再补齐到 4 字节边界，数据结束后再对齐一次。向上对齐公式为 `A(x)=4⌈x/4⌉`。

- `driver.txt` 有 10 个字符，加 NUL 占 11 字节，首个内容起点为 `A(110+11)=124`。
- `only a marker` 加换行共 14 字节，下一个头在 `A(124+14)=140`。实测结束项的头恰在 140。
- 再解析结束项本身，`TRAILER!!!` 连 NUL 也占 11 字节，本项数据长 0，故结束对齐到 `A(140+110+11)=264`。这份归档的剩余 248 字节为填充，下一段从 512 开始。

对未知输入要逐项检查长度是否越界，按格式识别段边界。只在任意数据中搜索 `TRAILER!!!` 有可能命中文本内容。只看到一个魔数也不够，还应验证解压器能完整消费该段且输出能解析。

### 真实的启动环境多做了什么

[01:00:24–01:01:23](https://www.bilibili.com/video/BV17JDWBsEMi/?t=3624) 课堂继续展开目录和脚本，文件多起来的原因可以从一个故障反推。若磁盘因驱动、设备识别或文件系统问题没有挂好，修复工具若全留在那块盘里，管理员就没有方便的手段检查它。

![启动配置、文件系统表和模块配置](os097/conf.png)
[01:01:23–01:01:38](https://www.bilibili.com/video/BV17JDWBsEMi/?t=3683) `conf/initramfs.conf`、`etc/fstab`、`etc/modprobe.d` 面向不同问题。看到一个配置文件只能证明这份树里有它，还要查哪段脚本读取它。

![BusyBox 工具和 ARM64 共享库清单](os097/utils.png)
[01:01:38–01:02:04](https://www.bilibili.com/video/BV17JDWBsEMi/?t=3698) 列表中既有精简的文件、网络和文本命令，也有动态链接器与共享库。一个静态 BusyBox 可以独立工作，其他动态程序仍需要库。

![内核模块索引、设备固件和 udev 规则](os097/firmware.png)
[01:02:04–01:02:48](https://www.bilibili.com/video/BV17JDWBsEMi/?t=3724) 模块索引帮助找出依赖，驱动可能还要向设备交付固件，udev 规则再负责设备出现后如何命名和处理。三者承担不同的动作。

![实际配置目录、字体和动态库查找路径](os097/libs.png)
[01:02:48–01:03:37](https://www.bilibili.com/video/BV17JDWBsEMi/?t=3768) `ld.so.conf.d` 下出现 aarch64 的配置，另有键盘、字体、Plymouth 启动画面和模块黑名单。它们解释了为什么救援环境可以提供交互和显示。

这台树莓派的归档还有文件系统工具、NTFS 相关脚本和失败时的处理逻辑。内核命令行可在挂好 procfs 后从 `/proc/cmdline` 查看，常见 `root=` 参数用来指示预期根设备。`/etc/fstab` 是某棵文件树里的挂载表。早期脚本手中能读到哪份配置，取决于当时已经能访问哪些文件系统。在 Debian 一类系统上，更新内核模块或启动脚本之后还需要让对应的 initramfs 更新，课堂谈到 `update-initramfs` 的作用。仅修改磁盘里的一份脚本，旧归档里的副本不会自己改变。

![已启动机器的进程树以 systemd 为根](os097/pstree.png)
[01:03:37–01:04:28](https://www.bilibili.com/video/BV17JDWBsEMi/?t=3817) 当前树根是 systemd，下面有设备管理、网络和桌面相关服务。`pstree` 显示此刻还活着的关系，无法重放这个 PID 曾经执行过什么。

![pivot_root 的两个路径参数](os097/pivot.png)
[01:04:28–01:05:23](https://www.bilibili.com/video/BV17JDWBsEMi/?t=3868) 手册把 `new_root` 和 `put_old` 分开，前者接管根挂载，后者给旧根留下一个可访问的位置。下一个实验实际调用的命令名是 `switch_root`。

有两件事必须各做一次。第一件是换路径查找的根，让 `/bin` 从新盘开始解释。第二件是换 PID 1 的程序映像，让新的初始化程序开始工作。光做前者，旧程序仍可继续跑。光做后者，查找的可能仍是旧路径。

[一般的 pivot_root 系统调用](https://man7.org/linux/man-pages/man2/pivot_root.2.html)会重排挂载命名空间中的根和旧根，满足条件时可把旧根卸载。但 [Linux 6.1 关于初始 rootfs 的说明](https://docs.kernel.org/6.1/filesystems/ramfs-rootfs-initramfs.html)专门指出，最初这层 rootfs 不能直接按普通挂载做 `pivot_root`。本课使用 BusyBox 的 `switch_root` 完成清理旧树、移入新挂载和执行新程序这一类工作。不能把一条用户态命令的名字和具体的一次系统调用等同起来。

### 自测

假定 newc 的第一项名称字段仍为 11 字节，把数据从 14 字节改为 17 字节。下一项头移到哪里？若整段仍补至 512 字节，压缩段的起点一定跟着后移吗？启动后只看到 systemd，能否据此否定归档中曾执行过 `/init`？

### 参考解答

数据起点仍在 124。`124+17=141`，向上对齐到 144，比原先的 140 多 4。若末尾能少填 4 字节且第一段总长仍为 512，第二段起点就不变。一个层次的局部偏移变化不能直接套到外层。进程树同样只反映当前状态，成功的 `exec` 可以让同一个 PID 先后对应两个程序，需从启动日志和交接脚本补上历史。

### 本章小结

把读取范围、格式边界和工具停止位置作为证据的一部分。找到第二段才知道入口存在，读到交接代码才能解释它为何从当前进程树中消失。

## 一个 BusyBox 怎样变出整排命令

这次的目标是让 PID 1 能够等人操作，然后继续工作。把新的初始归档理解成三个零件。启动脚本决定执行顺序，静态链接的 BusyBox 提供可以调用的程序，`modules` 下的内核模块让系统读懂磁盘设备和磁盘上的文件系统。这里重新启动了一台实验机，不能沿用上一台已经 panic 的现场。

### 第一处停下来，为什么连 init 都找不到

![课堂在第 13 行插入的交互 Shell](os097/script.png)
[01:05:23–01:06:57](https://www.bilibili.com/video/BV17JDWBsEMi/?t=3923) 第 11 行先移除 `/init` 的名字，第 13 行是老师为观察中间状态特意加的 `$BB sh`。比对[公开的第一阶段脚本](https://jyywiki.cn/OS/demos/virtualization/linux/init)，复现实验要留意这处改动。

把解释器行和第一个观察点放在一起读。这里及下章的启动脚本只用于理解课堂的临时客机，不在宿主环境执行。

```text
内核选择 /init，首行指定 #!/bin/busybox sh
PID 1 的解释器读入脚本，设置 BB=/bin/busybox
PID 1 请求 BusyBox 移除旧根下 /init 的目录项
PID 1 调用 $BB sh，等待这个交互子进程
    此刻人在子 Shell 中输入命令
子 Shell 退出后，PID 1 才继续 find、echo、创建链接等操作
```

![第一个提示符和作业控制警告](os097/ttyfail.png)
[01:06:57–01:07:26](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4017) 内核已经运行 `/init`，随后 BusyBox 1.35.0 的 ash 报告不能访问控制终端，关闭了作业控制。下方仍有可输入的提示符。

描述符 0、1、2 能接收或送出字节，并不保证当前会话已经有可作前后台切换的控制终端。Shell 可以从控制台读命令，却不能按普通登录会话那样管理前台进程组。先试简单命令，再查作业控制问题。

![第一次 find 时极小的初始文件树](os097/first.png)
[01:07:26–01:08:24](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4046) 根下有 `/bin/busybox`、若干 `.ko`、`/root`、`/dev/console`。没有 `/bin/ls`、`/bin/sh`，也找不到刚刚执行的 `/init`。

有两个独立的问题。第一个是名字被移除后谁还在读。Unix 的 [unlink](https://man7.org/linux/man-pages/man2/unlink.2.html) 让一次新的按名查找失效，但已打开的文件描述符仍可持有对象。Shell 也可能已经读入了部分脚本。下面只用一份内容恰为 XY 的临时文件，直接经 `os.read` 读取，排除 Python 文本流预读这一种解释。

```python
import os
from pathlib import Path
import tempfile

with tempfile.TemporaryDirectory(dir='.') as tmp:
    name = Path(tmp)/'example'
    name.write_bytes(b'XY')
    fd = os.open(name, os.O_RDONLY)
    try:
        print(os.read(fd, 1))
        name.unlink()
        print(name.exists(), os.fstat(fd).st_nlink, os.read(fd, 1))
    finally:
        os.close(fd)
```

本机结果先是 `b'X'`，随后为 `False 0 b'Y'`。路径不存在、硬链接数为零、仍能读到下一个字节，三者可以同时成立。最后的 `close` 才放下这份打开引用。若解释器以后非要按旧路径重新打开脚本，这个动作仍会失败。

第二个问题是没有名叫 `find` 的文件，为什么能列目录？[BusyBox](https://busybox.net/downloads/BusyBox.html) 把许多小工具编进同一份可执行文件，每个入口叫一个 applet。显式调用 `/bin/busybox find /` 即可使用。课堂这个 Shell 还可以直接解析部分 applet，具体由编译选项决定。在别的构建上，稳妥的检查是先用绝对路径运行 `/bin/busybox --list`。

![同一个二进制文件中注册的多种命令](os097/applets.png)
[01:08:24–01:09:13](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4104) 输出里有 `tty`、`umount`、`uname` 等名字。此处列的是能分派的入口，不能拿它证明 `/bin` 下已经有这些目录项。

### 给不同名字安排不同的入口

![循环创建链接，随后挂载 proc 和 sys](os097/links.png)
[01:09:13–01:09:41](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4153) 循环取出每个命令名，让 `/bin/命令名` 指向同一个 `/bin/busybox`。链接占用目录项，不必复制几百份程序代码。

```sh
BB=/bin/busybox
for cmd in $($BB --list); do
    $BB ln -s $BB /bin/$cmd
done
```

这段循环的引导顺序很重要。`ln` 的链接尚未创建时，脚本就已经需要创建链接。因此先用现成的绝对路径调用 BusyBox 的 `ln` 入口。正常用 Shell 调 `/bin/wget` 时，内核最终打开同一份程序，传入的 `argv[0]` 仍可保留调用时使用的命令名。程序取路径的最后一段，就知道该执行哪种功能。

![退出第一处交互后脚本继续并报告链接已存在](os097/collision.png)
[01:09:41–01:10:01](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4181) `exit` 之后，屏幕先列普通文件，再打印 `Unlimited power!!`，随后报告 `/bin/busybox: File exists`。这串顺序意味着刚才退出的子 Shell 已把控制权还给外层脚本。

遇到同名目标时，已有的 `/bin/busybox` 本来就是实体文件。此处脚本继续工作。若把循环改成遇到任何非零返回立即终止，便要明确跳过这个已知冲突，同时单独处理其他错误。不能简单地把所有建链错误都忽略。

![wget、wc、vi 等名称指向同一文件](os097/wget.png)
[01:10:01–01:10:31](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4201) 读 `ls -l` 的箭头。`wget`、`wc` 和 `vi` 都指向 `/bin/busybox`，使用者从此可以按独立命令的名字调用它们。

**在普通用户目录做一个多入口程序。** 保存为 `box.c`，只操作新建空目录里的相对链接。

```c
#include <stdio.h>
#include <string.h>
int main(int argc, char **argv) {
    const char *s = strrchr(argv[0], '/');
    const char *name = s ? s + 1 : argv[0];
    if (!strcmp(name, "box") && argc > 1) name = argv[1];
    printf("argv0=%s cmd=%s\n", argv[0], name);
    if (!strcmp(name, "greet")) puts("Hi");
    else if (!strcmp(name, "sum")) printf("%d\n", 2+5);
    else return 1;
}
```

```sh
cc -Wall box.c -o box
ln -s box greet
ln -s box sum
./box greet
./greet
./sum
ls -liL box greet sum
```

本机前两次分别以 `./box` 和 `./greet` 作为 `argv[0]`，都输出 Hi，最后一次输出 7。跟随链接后，三者在本次文件系统中的 inode 号都为 80528939。去掉 `-L` 再看，符号链接自身有独立的 inode。调用者还可以主动指定 `argv[0]`，所以这个名字适合做分派提示，不能用它证明调用者身份。

### 第二个提示符多出了哪些能力

![ps 中的 PID 1 和脚本解释器](os097/pid.png)
[01:10:31–01:10:45](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4231) 第一项的命令含 `{init} /bin/busybox sh /init`。脚本名来自启动时的参数，不能据此认定同一路径此刻仍能打开。

![等待输入的 Shell 和查看进程的 ps](os097/ps.png)
[01:10:45–01:11:10](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4245) 列表末尾有 PID 380 的 `busybox sh` 和这次查看时 PID 392 的 `ps`。上方成排带方括号的名字主要是内核线程。

这一次停在公开脚本原有的 `busybox sh`，已经越过创建链接、挂载接口、载入驱动和建设备节点。后来又运行一次 `ps`，观察者自己的 PID 变成了 399，交互 Shell 仍是 380。可以借这个变化区分常驻的解释器和为了执行一条命令刚出现的任务。

![把目录变成内核对象的可查询视图](os097/proc.png)
[01:11:10–01:11:59](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4270) `mkdir -p /proc` 只准备空目录，`mount -t proc none /proc` 才让路径查找进入 procfs。下面的 sysfs 同理。

以 `ps` 为例。只有命令名时，它能启动；在依赖 procfs 的实现中，要得到进程信息，还得能读到 `/proc`。程序列出数字目录，再从相应文件读取进程状态和命令行。内核按请求组织这些信息，盘上无需一份持久保存的进程名单。`/sys` 则帮助查看设备和驱动等内核对象。命令行的 `mount` 会解析参数，再请求内核改变挂载关系。外部程序通常由 Shell 建子进程再执行，Shell 内建命令和 BusyBox 优化路径可能省去一些步骤，不能从命令的条数推算 `fork` 次数。

![virtio 模块以及 ext4 所需的组件](os097/drives.png)
[01:11:59–01:12:33](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4319) 上半段让客机通过虚拟总线访问块设备，下半段出现 jbd2、mbcache、crc16、crc32c 和 ext4。能读扇区以后，还得能解释扇区里的文件系统。

virtio 约定客机和模拟器怎样交接 I/O 请求，ring 支持传递描述符，PCI 相关模块让客机发现并连接设备，块驱动把它呈现为能按块访问的磁盘。ext4 又需要日志、缓存与校验等支持。直接 `insmod` 时需按依赖顺序准备匹配正在运行内核的模块。若功能已经内建，或模块压缩格式和版本不同，实际清单会变。若只带模块，却把装载它的工具和工具的解释器都留在尚未挂载的磁盘上，准备工作的先后依赖仍旧无法解开。

![mknod 同时指定名称、类型与主次设备号](os097/nodes.png)
[01:12:33–01:12:59](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4353) 逐列读脚本。`c` 指字符设备，`b` 指块设备。后两列合起来标识要交给内核的设备，路径名由脚本选择。

![设备目录中节点的类型和编号](os097/dev.png)
[01:12:59–01:13:38](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4379) `ls -l` 权限串最前列是类型，中间的两个数是主次设备号。把它们和上一图逐项比较。

| 客机路径 | 类型和编号 | 用处 |
|---|---|---|
| `/dev/console` | c 5,1 | 系统控制台，第一次停下时已经存在 |
| `/dev/null` | c 1,3 | 丢弃写入，读取返回文件尾 |
| `/dev/random`、`/dev/urandom` | c 1,8 与 c 1,9 | 内核提供的随机字节接口 |
| `/dev/tty` | **本例 c 4,1** | 本例想连第一虚拟终端，惯常名字为 `/dev/tty1` |
| `/dev/vda` | 本例 b 254,0 | 这台客机的整块 virtio 磁盘，别的机器不能照抄编号 |

[Linux 设备号表](https://docs.kernel.org/6.1/admin-guide/devices.html)中的常规 `/dev/tty` 是 c 5,0，表示调用进程的控制终端。本例特意在 `tty` 这个名字下放了 4,1。判断输出会去哪里，必须看节点类型和编号。`mknod` 能建立通往设备的目录项，不能凭空提供对应驱动。

![在设备目录里建立普通文件并用管道数换行](os097/vi.png)
[01:13:38–01:14:07](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4418) 教师在 `/dev` 中用 vi 写 `a.txt`，`cat` 显示 Hello，`cat a.txt | wc -l` 得到 1。放在设备目录中的普通文件仍按普通文件读写。

本机用 `printf 'Hello\n' | wc -l` 得到 1，去掉末尾换行得到 0。终端上能看到五个字母，不能用肉眼看见一行字就替代检查换行字节。

### 自测

保留 BusyBox 本体和所有链接，却少挂了 `/proc`。另一次把 `/bin/wget` 这个符号链接移走，`/proc` 正常。如何用只读观察把两类问题分开？两种情况下要不要改动 `/dev/vda`？

### 参考解答

先用绝对路径运行 `/bin/busybox --list`，确认程序内含所需入口。再查 `/proc/1/status` 是否可读，以及 `/bin/busybox ls -l /bin/wget` 的目标。缺 procfs 影响进程信息来源，命令本身可以存在。少一个链接时，显式 `/bin/busybox wget --help` 仍可验证入口，某些 Shell 甚至仍能直接找到 applet。两种问题都没有给出磁盘设备号错误的证据。

### 本章小结

第一个子 Shell 退出使脚本有机会给命令补名字、给内核对象提供视图、给设备加入口。第二个子 Shell 虽然长得几乎一样，此时已经可以挂载磁盘了。

## 为什么浏览器能读到另一份同名的 init

现在是第二个观察点，终端提示符为 `/dev #`，当前目录是 `/dev`。有一个容易漏看的字母差别。课堂手动敲的是 `vda`，稍后脚本里写的是 `/dev/vda`。本次它们指向同一个块设备，原因仅在于当前目录。切到别处以后就要重新判断。

### 第一次挂载只用来检查盘

![倒数与自动挂载、复制、交接的后半份脚本](os097/switch.png)
[01:14:07–01:14:26](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4447) 脚本把将来的挂载点记作 `/newroot`。老师先在子 Shell 中用另一个目录试挂，等退出后才轮到这段代码。

![手动挂载后同时出现 rootfs 和 ext4](os097/mount.png)
[01:14:26–01:14:47](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4466) `rootfs on /` 仍在，新出现的是 `vda on /mnt type ext4`。把一块盘挂到某目录，只改变从那个目录继续往下的解析。

课堂观察顺序如下，在这台临时客机里操作。磁盘是预先做好的实验镜像，不可用个人真实磁盘代替。

```text
/dev # mkdir /mnt
/dev # mount -t ext4 vda /mnt
/dev # mount
/dev # find /mnt/
/mnt/
/mnt/init
/mnt/lost+found
/mnt/modules
/mnt/modules/e1000.ko
/dev # umount /mnt
/dev # mount
/dev # exit
```

![找到磁盘上的入口和网卡模块，然后卸载](os097/disk.png)
[01:14:47–01:15:17](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4487) 此时已经能证明磁盘上预先存在另一份 `init` 和 `e1000.ko`。末行 ext4 的卸载确认说明老师退出前已经撤销试挂。

`lost+found` 来自 ext4 文件系统。`e1000.ko` 是供下一阶段使用的网卡模块。此刻 `/mnt/init` 可读，并不要求旧根的 `/init` 重新出现。卸载只是从当前目录树移走这次连接，盘上内容仍然存在。

### 第二次挂载才进行交接

`exit` 结束 PID 380 的交互 Shell，正在等待的 PID 1 继续执行。串口倒数 3、2、1。顺着[第一阶段源程序](https://jyywiki.cn/OS/demos/virtualization/linux/init)末尾，一步步模拟。

| 执行动作 | 此时从什么位置找文件 | 结果 |
|---|---|---|
| 令 `N=/newroot`，建目录并挂载 ext4 | 旧根的 `/dev/vda` 和 `/newroot` | 刚才的 `/mnt/init` 此刻叫 `/newroot/init` |
| 建 `$N/bin`，把 `$BB` 复制进去 | 源在旧根，目的在磁盘 | 以后新的 `/bin/busybox` 能解释新脚本 |
| `cp $BB /init` | 此刻绝对路径仍从旧根开始 | 旧根重新出现一个名为 `init` 的 BusyBox 副本，磁盘的脚本没被覆盖 |
| `exec switch_root /newroot/ /init` | 先从旧树找到换根工具，再按新树解析最后的 `/init` | PID 1 执行换根工具，成功交接后由新脚本继续 |

关键的 `exec` 是 Shell 的内建命令，让当前进程直接换程序。若像前两次那样仅启动一个普通子进程，原脚本还在旧环境里等待，BusyBox 的换根实现也有要求调用者为 PID 1 等前置检查。更隐蔽的错误是把第三行“改整齐”为 `cp $BB $N/init`，那会把磁盘上真正要执行的脚本覆盖掉。判断路径时一定写上**操作发生在换根前还是换根后**。

### 串口沉默了，去哪里找提示符

![切到虚拟显示器后的 BusyBox Shell](os097/vga.png)
[01:15:17–01:16:05](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4517) 原来的串口不再显示交互提示，QEMU 的图形窗口却出现 `JYY's minimal Linux`。能显示新标题就说明新程序至少已经执行到准备终端附近。

![把输出直接送往客机定义的 tty](os097/hello.png)
[01:16:05–01:16:42](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4565) 老师用 `echo Hello >/dev/tty`，画面上出现 Hello。这个名字在该设备树中指向第一虚拟终端。

![磁盘里的脚本再次创建命令和内核视图](os097/multi.png)
[01:16:42–01:17:17](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4602) 从新根查看 `/init`，又看到了建链接、挂 proc、sys、tmpfs、建设备以及加载网卡模块。相似操作重复出现，因为目录查找的起点变了。

旧根下有 `/proc` 挂载，不保证新的 `/proc` 已经接好。新脚本把临时文件目录接到 tmpfs，在新设备目录重建节点，加载 `/modules/e1000.ko`，开启回环和 eth0，配置 `10.0.2.15`，给 `10.0.2.0/24` 加一条经 eth0 的路由。它向继承来的串口输出告别语，再把新标题写到虚拟终端。

![新根的网络、路由和终端重定向](os097/newroot.png)
[01:17:17–01:17:36](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4637) 读脚本最后几行。`setsid` 和三个重定向决定了新交互 Shell 的会话和输入输出，屏幕切换不需要重启内核。

把 `setsid /bin/sh </dev/tty >/dev/tty 2>&1` 按 Shell 的处理顺序拆开。先把 0 接到该节点，再把 1 接到同一个终端，然后让 2 复制此刻的 1。`setsid` 尝试让新程序在新的会话中运行。获取控制终端还有另外的条件。这里能够从图形窗口交互，说明字节通路已接对，不能仅凭此判断所有作业控制功能都已就绪。老师也观察到模拟图形终端比串口交互慢。

### 一次 404 能告诉我们多少

![客机的 httpd 正在使用 8080](os097/httpd.png)
[01:17:36–01:17:49](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4656) 进程列表里 `/bin/sh` 的 PID 为 717，`httpd -p 8080` 为 727。能看到进程是第一条证据，能否从宿主访问还要继续测。

![串口留下的倒计时、网卡加载与链路状态](os097/linkup.png)
[01:17:49–01:18:02](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4669) 切回串口读刚才留下的日志。ext4 已挂载，e1000 已识别，告别语之后还有链路就绪消息。应用不再向串口交互，内核仍然可以在那里输出。

![宿主回环端口映射到客机的 QEMU 配置](os097/qemuNet.png)
[01:18:02–01:18:20](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4682) `hostfwd=tcp:127.0.0.1:8080-:8080` 左边指定宿主回环地址和端口，右边是送达客机的 TCP 端口。两边恰巧都写 8080。

从[课堂的虚拟机配置](https://jyywiki.cn/OS/demos/virtualization/linux/Makefile)可以核对转发参数，另有[第二阶段脚本](https://jyywiki.cn/OS/demos/virtualization/linux/fsroot/init)可与浏览器中的内容比对。课堂从客机根目录启动服务器。把请求一路写全，Firefox 在宿主机连接本机 8080，QEMU 用户网络把连接转交给虚拟网卡后的客机服务，客机中的 httpd 解析 HTTP 路径，再根据文档根查找文件。相同的端口号属于两个网络环境。没有配置转发，仅在客机看到进程并不能说明宿主 `localhost` 就能访问它。

![访问根路径得到 HTTP 404](os097/http.png)
[01:18:20–01:18:48](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4700) 响应页报告找不到请求的 URL。收到合法的 HTTP 响应，说明至少有一个服务器处理了请求。还要确认是哪台服务器以及它提供哪些资源。

![浏览器里可见配置 e1000 和终端的新脚本](os097/firefox.png)
[01:18:48–01:19:29](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4728) 地址改到 `/init` 后出现脚本文本。`e1000.ko`、`10.0.2.15` 和 `setsid` 可与客机文件逐项比对，证明读到的是第二阶段内容。

在这个简陋目录里没有现成首页，服务器也未提供可用目录索引。`GET /` 可以失败，`GET /init` 却成功。静态服务器把文件当字节发走，不会因文件首行是 shebang 就执行脚本。课堂把实验机根作为文档目录以便观察，实际服务应单独准备只含待公开内容的目录。

**本机对照。** 为隔离网络和文件，以下用 Python 标准库的一对本地套接字，只在内存里提供一个虚构的 `/init`。手工规定根路径映射到 `/index.html`。实验只检查请求路径和响应，不模拟网卡或 QEMU 转发。

```python
from http.server import BaseHTTPRequestHandler
import socket, http.client
class Demo(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        files = {"/init": b"stage two\n"}
        key = "/index.html" if self.path == "/" else self.path
        body = files.get(key)
        if body is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
for path in ["/", "/init"]:
    a, b = socket.socketpair()
    with a, b:
        a.sendall(f"GET {path} HTTP/1.0\r\n\r\n".encode())
        Demo(b, ("local", 0), None)
        r = http.client.HTTPResponse(a)
        r.begin()
        print(path, r.status, r.read() if r.status == 200 else None)
```

输出依次为 `/ 404 None`、`/init 200 b'stage two\n'`。把 `"/index.html": b"home"` 也放入字典就能预测首页的变化。若根本建立不了连接，连这段处理 HTTP 路径的逻辑都不会执行。

### 自测

把宿主转发改成 `127.0.0.1:18080-:8080`，客机仍监听 8080。地址栏该怎么写？若返回的脚本里只有 virtio、ext4 和 `switch_root`，没有 e1000，能否继续断定读到了第二阶段？若重定向改成 `2>&1 >/dev/tty`，错误信息又去哪？

### 参考解答

用 `http://127.0.0.1:18080/init`。宿主选 18080，转发目标和客机监听端都是 8080。出现第一阶段特征时，应查命中了哪个服务器、文档根、是否还留有脚本的复制品，不能只认文件名。重定向倒过来后，2 先复制旧的 1，随后只改 1。若旧的 1 连串口，错误仍发往串口。

### 本章小结

手动挂载证明盘能读，换根改变文件名的解释，`exec` 使 PID 1 接管新任务，描述符把交互移到另一块屏幕。浏览器中的脚本内容把这几步串成了一次可以从外部核对的观察。

## 从系统调用走到一个能安装应用的发行版

![启动两阶段的交接条件](os097/handoff.png)
[01:19:29–01:20:03](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4769) 第一级准备驱动和文件系统，第二级接手服务。实验机把第二级写成另一个脚本，日常机器可以让 systemd 等初始化系统接管。

![应用所见的对象和调用类别](os097/api.png)
[01:20:03–01:21:18](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4803) 从左到右想一次实际操作。进程有身份，文件和管道有描述符，地址空间有映射。系统调用允许调用者对这些对象做有条件的改变。

把刚才的系统缩回几种操作，能看出应用程序究竟依赖什么。

| 想做的事 | 代表性接口 | 要留下的状态或证据 |
|---|---|---|
| 开一个交互 Shell 并等它结束 | `fork`、`execve`、`waitpid`、`exit` | 父进程继续存在，等待结束后得到子进程状态 |
| 读脚本、串接两条命令 | `open`、`read`、`write`、`pipe`、`close` | 打开对象、当前偏移、读写端引用 |
| 让磁盘和设备可用 | `mount`、`mknod`、`stat` | 挂载点、节点类型、主次设备号 |
| 装载代码和共享库 | `mmap`、`mprotect`、`munmap` | 虚拟地址区间、访问权限、映射后备对象 |
| 让浏览器读到脚本内容 | `socket`、`bind`、`listen`、`accept`、读写 | 监听端与独立的已连接端，最终送出的字节 |

[01:21:18–01:22:58](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4878) 手机上一次触摸引起复杂的画面变化，也可以继续分解。输入事件交给应用，应用准备绘制数据，图形库组织命令，系统允许访问特定缓冲区和设备，最后由显示系统呈现。不能把“每个像素最终都受系统管理”推成“画每个像素都要一次系统调用”。一整片像素可以通过一次映射供后续许多次内存写入，提交和同步再经接口完成。

### 只有内核和 BusyBox，为什么还不方便装浏览器

![从软件载体到安装与管理工具](os097/app.png)
[01:22:58–01:24:11](https://www.bilibili.com/video/BV17JDWBsEMi/?t=4978) 从软盘、光盘和安装向导，讲到应用商店、操作系统包、语言包以及模型分发。它们交付的对象不同，都要让使用者能定位和取得对应版本。

一份浏览器 ELF 放进刚才的客机，最先失败的也许是找不到动态链接器。加上解释器还要满足库依赖、字体、证书、显示服务和配置。以后修复一个共享库，必须知道谁在用它、哪些版本还能一起运行。发行版把内核、运行库、基本命令、安装工具、系统管理工具和版本选择组织在一起。开发者因此不用为每个应用重新从创建终端开始。

课堂把 apt、RPM、PyPI、npm、App Store、Hugging Face 和 Ollama 放到同一段历史里。这里可以按实际职责再分一层。仓库保存和索引制品，客户端解析选择并取得制品，具体安装程序把字节与配置变成系统中的状态。一个生态可以同时有以上几种角色，模型权重、Python 包和系统二进制的兼容要求并不相同。

![Debian 的目标和通过命令安装应用的例子](os097/debian.png)
[01:24:11–01:25:17](https://www.bilibili.com/video/BV17JDWBsEMi/?t=5051) Debian 强调软件自由。页上的浏览器安装命令用来说明“提供包名，再把依赖处理交给工具”这项体验。

读时间线时分开两个例子。[1998 年的 APT 发布邮件](https://lists.debian.org/debian-devel/1998/09/msg00459.html)证明当时已有 APT，[Firefox 1.0 的发布公告](https://www-archive.mozilla.org/press/mozilla-2004-11-09.html)则在 2004 年。不能把投影片的 `apt-get install firefox` 当作 1998 年已经装过 Firefox 的日志。今天具体可用的包名仍取决于发行版和仓库。

![Debian 软件包的维护者、候选版本和稳定版本](os097/flow.png)
[01:25:17–01:25:40](https://www.bilibili.com/video/BV17JDWBsEMi/?t=5117) 这张 2016 年的流程图用红色表示开发中的仓库，黄色表示测试状态，绿色表示面向稳定使用的状态。右侧图例还区分了人、仓库和不同的迁移方式。

从维护者开始看，一份新版本通常先进入 unstable，满足迁移条件后进入 testing。testing 在发行过程中冻结并最终成为新的 stable。稳定版也有专门的安全和更新通道，不能把图理解为“所有修改立即从最左一路流到所有电脑”。[Debian 各发行套件说明](https://www.debian.org/releases/)可用来对照这些名字。

### 一个 deb 里面有什么

![包的控制材料和实际数据分开存放](os097/deb.png)
[01:25:40–01:26:07](https://www.bilibili.com/video/BV17JDWBsEMi/?t=5140) 课件列出 `control.tar.xz` 和 `data.tar.xz`，随后课堂在缓存目录找到多个 `.deb` 文件。老师建议自己打开看，录像并未完整安装其中任何一个包。

按 [deb 文件格式](https://manpages.debian.org/bookworm/dpkg-dev/deb.5.en.html)，外层是 ar，典型的三个成员为 `debian-binary`、`control.tar.*`、`data.tar.*`。第一个说明包格式版本。第二个保存包名、版本、架构、依赖、描述等，也可有维护脚本。第三个装实际文件。具体压缩后缀可以不同。课堂用绝对路径描述文件最终装到哪里，归档里常见的成员名却形如 `./usr/bin/工具名`，由安装程序结合目标根解释。

可以做一次无安装、无特权的检查。对已有的可信本地样例 `sample.deb`，先运行 `ar t sample.deb` 列成员。若两个成员都以 xz 压缩，可按下列方式只列文件名。若读到其他后缀，按实际压缩格式调整。

```sh
ar p sample.deb control.tar.xz | tar -tJf -
ar p sample.deb data.tar.xz | tar -tJf -
```

本机用自己制作的教学用 ar 文件模拟这一层，列出 `debian-binary`、`control.tar.gz`、`data.tar.gz`。只读最后一个成员，得到 `./usr/share/demo/info` 和内容 `Hi` 加换行。这只是结构对照，没有把它当成安装包交给系统。

APT 负责从可用版本中求出可安装的依赖组合，dpkg 处理本机包状态、展开文件和配置等。若新程序需要 `libA ≥ 2` 而另一个已装程序只接受 `libA < 2`，在只能共用一个版本的前提下没有满足条件的选择。光把可执行文件复制过去不能解决这个问题。包的维护脚本也可能在安装过程中运行，因而审查来源和执行内容与检查数据文件同样重要。录像末段只来得及点到此处。

### 自测

包的数据成员中列出 `./usr/bin/demo`，但执行时提示缺少 `ld-linux`。先重下应用包有多大帮助？若控制信息还显示目标架构与客机不同，排查顺序怎样改？

### 参考解答

先查实际目标树中的文件、执行权限和 ELF 头。如果机器类型不合，应先选匹配架构的程序或明确配置兼容环境。架构匹配再查 `INTERP` 和依赖库，核对当前根内的实际路径与控制信息。重下同一份完好的包不会补入另一个运行库包，也无法改变指令集。必要时检查软件源是否提供一组共同满足版本条件的候选。

### 本章小结

内核规定程序可以怎样操作对象。发行版还要保证运行所需的程序和数据能被找到，版本能够共同工作，更新后仍能维护。

## 总结与延伸

![片尾提出开发者、工具和界面的问题](os097/question.png)
[01:26:07–01:26:22](https://www.bilibili.com/video/BV17JDWBsEMi/?t=5167) 最后一页提出应用会怎样转变为工具或服务、图形界面会怎样变化。录像在这里结束，尚未论证这些预测。可以先用本讲的做法，检查换了交互方式后底层仍需哪些对象和权限。

### 综合应用 · 同一台实验机留下了三组日志

你接手一份课堂实验的副本。已知宿主只把 `127.0.0.1:18080` 转给客机 8080，磁盘上的第二阶段脚本应包含 e1000 和设置终端的命令。现在得到三次独立启动的记录。

1. A 打出 38 字节的红字，随后报告 PID 1 和状态 `0x00000100`。
2. B 只列出一段 cpio 时没看到 `init`，但串口显示运行了 `/init`。进入交互后 `find /` 仍看不到 `/init`，可以调用 `/bin/busybox --list`。输入 `exit`，出现 `Unlimited power!!` 和链接已存在的提示。
3. C 在 `/mnt/init` 里看见第二阶段脚本，卸载后退出 Shell，串口打印告别语。访问宿主 18080 的根路径得到 404。

为每次运行各选一个最早能区分原因的观察，说明当前 PID 1、根目录、输出去向和下一步。最后解释为什么“在整个实验里，只要 `/init` 消失就应立刻从备份复制回来”会破坏诊断。

### 参考解答

| 现场 | PID 1 与根 | 观察与判断 | 最小下一步 |
|---|---|---|---|
| A | 静态程序，内存初始根 | 串口已收到字节。`0x100 >> 8 = 1`，退出路径和单线程全局 PID 1 对得上 | 在副本里换成会等待子进程、最终交接的初始化程序。只改退出值无效 |
| B | BusyBox 解释第一阶段脚本，仍在初始根 | 启动日志证实内核确实找到过入口。一次归档列表可能没读完整，运行中的目录又可能已被 `unlink`。两者发生在不同时间 | 检查归档结束位置和后继格式，再查脚本中移除名字的位置。第一次 `exit` 后脚本继续，证明刚才退出的是子进程。等 procfs 就绪再用 `ps` 核对 |
| C | 有迹象显示已转到盘上的根，仍需验证 | 串口告别后应看虚拟终端。404 表明有 HTTP 应答，却不能单独证明命中了客机 | 请求 `http://127.0.0.1:18080/init`，比对 e1000、IP 和终端段，同时在客机查挂载表与 httpd。若内容不对，再核宿主转发和服务文档根 |

盲目补文件会混淆三种事实。一个名字可能尚未被工具读到，可能已按脚本设计移除，也可能在新的根目录中指向另一个重要程序。若在换根后把第一阶段文件覆盖到新 `/init` 上，恰好会毁掉需要验证的第二阶段。正确的记录单位是**哪个时刻、哪个进程、从哪棵目录树、经哪个描述符得到了哪些字节**。

### 按疑问回读

- 为什么程序换了，PID 和部分打开文件还在？见 [[#进程换了程序，哪些东西还在]]。
- 为什么一台终端只用一个执行位置也能运行许多命令？见 [[#没有 fork 的终端怎样运行命令]]。
- 兼容一种文件系统究竟共用了什么？见 [[#Linux 开始时借了什么，又自己实现了什么]]。
- 什么时候重试真的能挽回短回答丢掉的信息？见 [[#把一则技术故事变成可以核对的原型]]。
- 红字已经打印，系统为什么仍然停机？见 [[#让 Linux 只运行一个程序]]。
- 第一次列目录为什么漏掉整份脚本？见 [[#解包没看见 init，怎样找出漏读的字节]]。
- 没有 `/bin/ls` 怎么能列目录？见 [[#一个 BusyBox 怎样变出整排命令]]。
- 串口不再出现提示符，HTTP 却有响应，先看哪里？见 [[#为什么浏览器能读到另一份同名的 init]]。
- 可执行文件能读出来，为什么还要装一组依赖？见 [[#从系统调用走到一个能安装应用的发行版]]。

