---
slug: github
aliases:
  - GitHub
  - Git常用操作
  - Git 常用操作
  - P001-从暂存到分支合并与历史整理
---
# Git 与 GitHub 工作流

[[01-课程与知识笔记/01-编程基础与开发工具/00-编程与工具导航|编程与工具导航]] · [[01-课程与知识笔记/02-后端开发与中间件/00-后端与计算机学习顺序|后端学习顺序]] · [[00-学习路线与求职/02-后端与计算机基础/00-学习路线与进度|学习路线]]

在笔记本上把 `main.py` 从第 2 版改到第 3 版，终端显示推送成功，服务器运行的却还是第 2 版。也许提交前漏了最后一次 `git add`，也许服务器只做了 `fetch`，还有可能是旧进程一直在运行。怎么分清？沿着一行代码走一遍，找出它最后出现在哪个位置。

```mermaid
flowchart LR
    W["工作区<br/>编辑器保存的文件"] -->|"git add"| I["暂存区<br/>下一次提交的内容"]
    I -->|"git commit"| H["本地分支<br/>HEAD 指向的提交"]
    H -->|"git push"| R["远端仓库<br/>对应分支"]
    R -->|"git fetch"| O["本地的 origin/main<br/>上次获知的远端位置"]
    O -->|"git merge --ff-only<br/>能快进时"| H
```

**提交前**用 `git diff --cached` 看即将记录的改动。**提交后**用 `git log -1 --oneline` 看本地最后一条提交。**推送后**核对远端地址和分支。**另一台机器**还要同步到该提交，已启动的旧进程也可能需要按部署流程重启。

**学本地操作**　[[#先把一个文件交给本地仓库|第一次提交]] → [[#同一文件为何既已暂存又有修改|暂存快照]] → [[#为什么一次快进一次冲突|合并冲突]] → [[#写到一半如何腾出工作区|贮藏]] → [[#要退回哪一层|重置]] → [[#变基到底改写了什么|变基]]

**查协作问题**　[[#日常开发与排查|状态速查]] · [[#有提交为什么切不出同名分支|远程分支]] · [[#实验一 新项目与忽略规则|忽略规则]] · [[#实验三 两台机器如何同步|两端同步]] · [[#接入真实 GitHub 仓库|首次推送]] · [[#综合练习与回查|自测]]

## 日常开发与排查

### 先检查当前目录

在已有项目中，先做不改变文件内容的检查。

```bash
pwd
git rev-parse --show-toplevel
git status --short --branch
git remote -v
```

- 顶层目录和预期项目不一致，可能误入父仓库或某个子模块。先确认路径，再决定是否初始化。
- 出现 `not a git repository`，先检查自己是否进错了文件夹。已有远端项目通常直接克隆。
- `git remote -v` 没有输出，说明还没配置远端。若已有 `origin`，先核实它的获取和推送地址。远端地址可能包含私有仓库名，转发终端输出前先打码。

| 症状 | 先查 | 常见原因与对应实验 |
| --- | --- | --- |
| 修改过文件，`git diff` 却为空 | `git status --short`、`git diff --cached` | [已经暂存](#同一文件为何既已暂存又有修改)，或者是尚未跟踪的新文件 |
| 加了忽略规则，文件仍出现在变更里 | `git ls-files -- 路径` | [文件已被跟踪](#暂存错了和文件写错了，分别改哪里) |
| 新文件完全没出现 | `git check-ignore -v 路径` | 被某级[忽略规则](#先写规则，再观察候选文件)排除 |
| 本地有提交，GitHub 页面上没变化 | `git branch -vv`、`git remote -v` | [[#接入真实 GitHub 仓库\|未推送，或推到了另一分支或另一远端]] |
| `non-fast-forward` | `git fetch origin` 后比较两边提交 | [目标分支有本地历史中没有的提交](#看懂左右计数再做决定) |
| 上传后服务器仍然跑旧版 | 两端分别看 `git rev-parse HEAD`、`pwd`、`git status --short` | [服务器未更新](#模拟服务器推送了下一版)，启动了其他工作副本，或进程仍加载旧代码 |

### 从症状回到原片

| 碰到的问题 | 先做的检查 | 讲义与原片 |
| --- | --- | --- |
| 明明保存了，提交里却没有 | 分别查看两份 diff | [索引快照](#同一文件为何既已暂存又有修改) · [00:05:48–00:06:33](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=348) |
| 两项功能为何没有分叉 | 找创建第二条分支时所在的提交 | [分支起点](#让两个改动真正从同一点分开) · [00:16:30–00:17:51](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=990) |
| 冲突文件已经改好，仍是 UU | 对照三份内容并确认是否已经 add | [冲突处理](#冲突时去哪里找原文) · [00:18:43–00:20:04](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1123) |
| fetch 后看不到预期文件 | 分清当前分支与远程跟踪引用 | [远程跟踪](#分清本地分支和远程跟踪引用) · [00:20:31–00:21:29](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1231) |
| 记得存过，编号却变了 | 查列表和补丁，区分 apply、pop、drop | [贮藏编号](#为什么两种草稿有三条记录) · [00:23:30–00:25:04](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1410) |
| 想退一步又怕丢代码 | 先分别读 HEAD、索引、工作区 | [重置对照](#要退回哪一层) · [00:25:04–00:26:23](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1504) |
| 整理历史后文件变少 | 比较整理前后的文件树 | [重放与合并](#变基到底改写了什么) · [00:27:27–00:28:49](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1647) |

## 从一次提交到合并冲突

**原课**　[30分钟弄懂所有工作Git必备操作 / Git 入门教程](https://www.bilibili.com/video/BV1pX4y1S7Dq/) · 高低肩真的难受 · [P1 · 29:40](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1) · BV1pX4y1S7Dq  
画面 29:38.899，原声 29:38.965 · 原片内嵌字幕、操作画面与关键原声 · 2026-12-28 · 配图 `figures/P001/`

你在 `master` 上把两个功能合进来。第一个显示 `Fast-forward`，第二个却把 `<<<<<<< HEAD` 写进了文件。好不容易改完，同事换一份仓库，能看到合并结果，却切不出 `feature2`。那份代码究竟还在不在？

要回答这个问题，先靠一个只有几行文字的文件，分清**文件写了什么、下一次准备交什么、哪个名字指向哪次提交**。读到合并时，试着只凭父提交和文件内容解释上面的三个现象。

**本地实验**　实验 1–5 在同一个新仓库依次做，实验 6–8 各从空仓库开始。只在练习目录运行 Bash 代码块。标为「读屏」的远程命令只供辨认，练习不需要账号或网络。「补充」说明操作的边界。实验在 macOS、Git 2.53.0 上验证，提交短号随内容、身份和时间变化，无需对齐。

本地实验用 `master` 和 `test_file`。后面的[[#两台机器之间如何同步代码|同步实验]]另开终端，用 `main` 和 `main.py`，可以单独从那里开始。两组练习都只使用临时仓库。

### 先把一个文件交给本地仓库

**原课**　[00:00:22–00:01:28](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=22) 讲者把版本库比作档案馆。假如只有一处集中保管历史，提交新版本就要找到它。使用 Git，普通完整克隆在本地就有历史，可以断网查看、提交和合并，联网后再交换成果。GitHub、GitLab、Gitee 是可供协作的托管平台。只在本地提交，另一台电脑还收不到。

[00:01:28–00:02:52](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=88) 装好 [Git](https://git-scm.com/install/) 后，Windows 可开 Git Bash，macOS 可开终端。手头有目录要开始记录，用 `git init`。想取得已有项目及历史，用 `git clone`。原课用 Linux 仓库的地址举例。普通克隆已经建好本地库，也通常[记下来源 `origin`](https://git-scm.com/docs/git-clone)，无需再初始化一次。

**实验 1 · 从空目录开始。** 在已有项目之外选一个可写的练习目录，打开终端。用 Git 默认的合并设置和 LF 换行复现下面的输出。`mktemp` 创建不重名的文件夹，`cd` 进入它。逐行执行，任何一步失败都先停下。确认最后两行显示新目录和 `master`，再创建文件。

```bash
git --version
lab=$(mktemp -d ./git-p1.XXXXXX)
cd "$lab"
git init -b master
git config --local user.name "Git Student"
git config --local user.email "student@example.invalid"
git rev-parse --show-toplevel
git branch --show-current
```

初始化会在当前目录建立隐藏的 `.git`，用来保存版本历史、分支信息和索引。你平时打开和编辑的文件放在工作区。

原课用 `--global` 设置姓名和邮箱，作用范围覆盖该用户的多个仓库。这里的 [`--local`](https://git-scm.com/docs/git-config) 只改练习库。姓名和邮箱给提交署名，不能拿来登录。显式选 `master` 只为和课堂对照。在已有项目里以实际分支名为准，常见的还有 `main`。

**原课与重建**　[00:02:52–00:03:30](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=172) 新建文件后，它先处于未跟踪状态。`add` 把当前内容加入索引，`commit` 再把索引准备好的项目快照记入本地历史。[00:04:44–00:05:16](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=284) 终端已经准备好 `test_file`，第一次提交说明为 `laotie666`。下面补出初始内容和暂存步骤，首行按后续分支实验重建。命令里的 `>` 覆盖文件，`>>` 追加，`\n` 表示换行。

```bash
printf 'Laotie666\n' > test_file
git status --short
git add test_file
git status --short
git show :test_file
git commit -m 'laotie666'
git status --short
```

依次看到 `?? test_file`、`A  test_file`、暂存内容 `Laotie666`，提交后最后一次状态查询没有输出。提交信息 `laotie666` 是给人读的说明，首字母小写。文件正文 `Laotie666` 首字母大写，两者互不决定。

如果像老师一样只键入 `git commit`，Git 会打开已配置的编辑器。遇到 Vim 可按 `i` 写说明，再按 Esc，输入 `:wq` 并回车。用 `-m` 可以直接给说明。两种普通提交都取暂存内容。

### 同一文件为何既已暂存又有修改

**原课**　[00:03:38–00:04:44](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=218) 课件画出未跟踪、未修改、已修改、已暂存四种状态。要读懂一个路径同时出现两次的情况，把它拆成三份可以分别查看的内容。

| 位置 | 问的是什么 | 在练习库怎样看 |
| --- | --- | --- |
| HEAD 对应的提交 | 当前已记录哪一版 | `git show HEAD:test_file` |
| 索引，也叫暂存区 | 按现在的准备，普通提交会记录哪一版 | `git show :test_file` |
| 工作区 | 编辑器保存到了磁盘的内容是什么 | `cat test_file` |

首次提交之前，HEAD 已指向准备创建的分支名，但还没有可读的提交。提交之后，索引通常和新提交一致。所谓「没有暂存的改动」，指二者没有差异，索引里依然有文件内容。

![原课同一路径从未暂存移到准备提交，再以 laotie777 提交](figures/P001/status.png)  
[00:05:48–00:06:23](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=348)　沿着两次 `git status` 读分组标题。红色的 `test_file` 经过 `add` 出现在 `Changes to be committed` 下，最后一条提交说明为 `laotie777`。没有颜色时也能靠标题判断。

**实验 2 · 在暂存后再写一行。** 为了保留课堂分支例子的起点，先从首次提交新建并切到练习分支 `practice`。这一段的提交结果只写了新增一行，练习用 `Laotie777` 代替，并故意多写一行 `draft`。第二次保存后先别补 `add`。

```bash
git switch -c practice
printf 'Laotie777\n' >> test_file
git status --short
git add test_file
git status --short
printf 'draft\n' >> test_file
git status --short
git diff --cached -- test_file
git diff -- test_file
```

短状态的两列从左到右读。正常情况下，**左列比较 HEAD 与索引，右列比较索引与工作区**。下表的 `·` 代表实际输出中的空格。用 ① 表示首行，② 表示新增的第二行，③ 表示草稿。

| 刚做完的动作 | HEAD | 索引 | 工作区 | 两列 |
| --- | --- | --- | --- | --- |
| 切到 practice | ① | ① | ① | 无输出 |
| 写第二行 | ① | ① | ①② | `·M` |
| add | ① | ①② | ①② | `M·` |
| 又写第三行 | ① | ①② | ①②③ | `MM` |
| 接下来普通提交 | ①② | ①② | ①②③ | `·M` |

![同一个文件为什么能同时出现两个 M](figures/P001/vG09-P001-status.svg)
[00:05:48–00:06:23](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=348)　结合课堂状态演示与本节实验 2 重绘。先竖读中间的索引列。再次编辑后它仍为两行，普通提交也只取这两行，所以最后右侧仍有一个 M。

`git add` 取的是**执行当时**的文件版本。以后再保存，索引不会跟着更新。于是第一份差异里只有 `+Laotie777`，第二份只有 `+draft`。只看不带参数的 `git diff`，恰好漏掉了已经准备提交的内容。参见 [git add](https://git-scm.com/docs/git-add) 和 [git status](https://git-scm.com/docs/git-status)。

**实测**　现在提交，再独立读取三处。两条 `git show` 各输出两行，`cat` 输出三行。如果先执行第二次 `git add test_file`，草稿也会被收进去。

```bash
git commit -m 'laotie777'
git show HEAD:test_file
git show :test_file
cat test_file
git status --short
```

#### 暂存错了和文件写错了，分别改哪里

**原课与实验**　[00:03:28–00:04:04](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=208) 先把草稿也放进索引，再按课上做法撤销这一次暂存。命令中的 `--` 把版本和文件路径分开。

```bash
git add test_file
git reset HEAD -- test_file
git diff --cached -- test_file
git diff -- test_file
```

这条带路径的 `reset` 用 HEAD 中的两行更新索引，分支没动，磁盘上仍有三行。第一个差异为空，第二个仍能找到 `+draft`。常用的等价写法是 `git restore --staged -- test_file`。如果只是想把草稿留到下次，**到这里就停**。

本实验接下来要回到初始分支。仅在确认 `git diff` 里只有刚才故意写入、可以丢弃的 `draft` 后，再用索引覆盖工作区。末两条命令分别查看提交说明与分支图。

```bash
git restore -- test_file
git status --short
git log --pretty='%h - %an, %ar : %s'
git log --all --oneline --graph --decorate
```

**补充辨析**　[restore 的来源](https://git-scm.com/docs/git-restore)随选项改变。假设原来是 ① / ①② / ①②③，直接执行 `git restore -- test_file` 只丢③。若先撤暂存再恢复工作区，就会连②也丢掉。两条命令挨着执行之前，要能说出第二条将从哪里取内容。

| 想达到的结果 | 该怎样判断 |
| --- | --- |
| 新文件第一次加错了，还没有任何提交 | 先确认磁盘与索引内容相同。`git rm --cached -- test_file` 能把它退回未跟踪，文件仍在。此时 `restore --staged` 默认找不到 HEAD 提交。 |
| 已跟踪的文件以后不想再跟踪 | 在干净的已提交文件上，`git rm --cached -- test_file` 暂存其删除，磁盘仍有副本。未忽略它时，实测同时出现 `D·` 和 `??`。还须提交这次删除，旧提交仍保有文件。 |
| 连工作区的副本也要删除 | 对干净的已跟踪文件，`git rm -- test_file` 同时从工作区和索引删掉它，只见 `D·`。 |

表中是互斥的旁例，**不要接在主实验后执行**。原片 [00:03:30–00:03:39](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=210) 课件写 `--cache`，本机接受这个缩写。[Git 手册](https://git-scm.com/docs/git-rm)的完整选项是 `--cached`。撤销一个已跟踪文件的暂存改动时，要把它在 HEAD 中的版本放回索引，不能用移除整个路径来替代。

#### 怎样找回刚才的版本

[00:06:23–00:07:32](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=383) `status` 查当前差异，`diff` 查变化的行，`log` 顺着父提交查来路。默认从当前提交往回查，`--all` 把其他分支等引用也当作起点，`--graph` 画出连接，`--decorate` 标出引用名称。`%h` 是短提交号，`%an` 是作者名，`%ar` 与 `%ad` 分别显示相对时间和格式化的作者日期，`%s` 是提交标题。看到分页器里的 `(END)` 可按 `q` 退出。[格式说明](https://git-scm.com/docs/git-log)

注意画面中的提交号。前面首次提交的短号是 `0f4ff58`，分支演示的共同起点显示为 `0dd28b2`。练习用 `practice` 保留刚写的两行，回到 `master` 就能从一行开始，两个例子可以在同一仓库里复现。

### 为什么一次快进一次冲突

**原课**　[00:12:05–00:13:03](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=725) 一个提交记录项目快照、作者和说明等信息，还能沿父提交找到先前的状态。分支名是一个可以移动的引用，指向一条开发线的末端。通常 HEAD 指向当前分支，提交时这个分支往前移。多个名字可以指向同一个提交。

![同一个第二次提交之后分出第三次与第四次提交](figures/P001/fork.png)  
[00:12:35–00:13:03](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=755)　从第二个圆往右看。先在主干提交，`master` 移到第三个圆。再切到还留在第二个圆的分支提交，第四个圆的父提交是第二个。图中横箭头表示发展方向，查父提交要往回走。

[00:13:05–00:13:56](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=785) 这也解释了团队为什么会有多条线。课上的一种安排是让不同功能各自在 `feature` 分支开发，汇入 `develop` 联测，准备发布时建 `release`，验证后合回 `master`。紧急修复可从线上版本分出 `hotfix`，修复后还要把修正带回继续开发的分支。分支名和分工由团队约定。

#### 让两个改动真正从同一点分开

**实验 3 · 接上一个干净的工作区。** [00:13:58–00:15:33](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=838) 先切回 `master`。此时 `practice` 仍在，`test_file` 只有 `Laotie666`。先分开做创建和切换，观察星号。

```bash
git checkout master
cat test_file
git branch feature1
git branch --list
git checkout feature1
git branch --list
```

第一次列表的星号还在 `master`，第二次才到 `feature1`。此时再读文件，文字没有变化，但下一次提交将移动 `feature1`。`git switch feature1` 也可用于切换。

[00:15:33–00:16:34](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=933) 在第一个功能里去掉三个 6。[00:16:34–00:17:51](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=994) **先回 master**，再用 `checkout -b` 一步创建并切到第二个分支。课上第二个分支保留首行，追加 `laotiefeature2` 和一个空行。下面用 `printf` 替代 Vim，两个换行让冲突现场也能重现。

```bash
printf 'Laotie\n' > test_file
git commit -am 'feature1'
git checkout master
git checkout -b feature2
printf 'laotiefeature2\n\n' >> test_file
git commit -am 'feature2'
git log --all --oneline --graph --decorate
```

`-am` 把 `-a` 与 `-m` 合用。这里文件早已受跟踪，`-a` 自动纳入已跟踪文件的修改和删除。实测另建一个从没 `add` 的文件，它仍显示 `??`。回想前一节，如果你只想交第二行，`-am` 会连第三行也带走。[提交选项](https://git-scm.com/docs/git-commit)

**读图技巧**　不用记日志上下顺序。找出共同起点 O，再看连线。把 `feature1` 端点记作 F1，`feature2` 端点记作 F2。还有一条独立的 `practice` 指向 P。

```text
  ┌── P     practice    加了一行 Laotie777
O ├── F1    feature1    删去 666
  └── F2    feature2    加一行内容和一个空行
```

此刻 `master` 在 O，HEAD 指向 `feature2`。若忘记先回 `master`，F2 就从 F1 出发，开头的 666 已经没有了。第二次合并也可能直接快进，后面的冲突题就变成了另一道题。

#### 先选接收方，再说合入谁

[00:17:52–00:18:59](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1072) 想让 `master` 获得两个功能，要先站在 `master` 上。下面最后一条命令**预期失败**。看到冲突后停下来，先不要重试。

```bash
git checkout master
git merge feature1
cat test_file
git merge feature2
```

![同一终端先显示 Fast-forward 后显示 test_file 内容冲突](figures/P001/merge.png)  
[00:18:08–00:18:59](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1088)　第一段 `Updating` 后是 `Fast-forward`，`cat` 只剩 `Laotie`。第二段 `Auto-merging` 后出现 `CONFLICT (content)`。两次合并的接收方都是 `master`。

第一次，O 是 F1 的祖先，移动 `master` 到 F1 就保留了全部来路。默认快进不会额外创建提交。此后 `master` 和 `feature1` 指向同一点。

第二次，F1、F2 从 O 分叉。Git 要比较 O 到 F1、O 到 F2 两组变化。**分叉后仍有可能自动合并。** 如果两边各改不同文件，通常能自动合并。这一次一边重写唯一的行，另一边紧挨它追加内容，默认文本合并把它们划入同一冲突块。业务上究竟还要不要 666，无法由相邻行推断。

#### 冲突时去哪里找原文

**实验 4 · 停在失败现场。** 此时 HEAD 仍在 F1。执行下面的只读检查。冒号后面的数字是这个冲突路径在索引中的阶段号，和分支名末尾的数字无关。

```bash
git status --short
git ls-files -u
git show :1:test_file
git show :2:test_file
git show :3:test_file
cat -n test_file
```

| 读到的版本 | 来源 | 实测内容 |
| --- | --- | --- |
| `:1:test_file` | 共同祖先 O | `Laotie666` |
| `:2:test_file` | 当前 HEAD，已经快进到 F1 | `Laotie` |
| `:3:test_file` | 正在合进来的 F2 | `Laotie666`、`laotiefeature2`、空行 |

`UU test_file` 表示双方都改过而尚未解决。这个路径在索引里有三条待处理记录。工作区文件把候选文本和边界标志显示出来。[三方合并的索引记录](https://git-scm.com/docs/git-merge)

![冲突上半为 HEAD 的 Laotie 下半为 feature2 的两行和空行](figures/P001/conflict.png)  
[00:19:14–00:19:38](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1154)　`<<<<<<< HEAD` 到 `=======` 之间是当前版本，下方到 `>>>>>>> feature2` 是要合进来的版本。祖先那一份可以从阶段 1 单独读到。

使用默认冲突样式和 LF 换行，本例实测与原课 Vim 画面同为 7 行、71 字节。第六行是空行。原始内容如下。

```text
<<<<<<< HEAD
Laotie
=======
Laotie666
laotiefeature2

>>>>>>> feature2
```

**原课选择**　[00:19:24–00:20:04](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1164) 讲者决定保留下半段的两行文字，清掉标志和多余空行。这样得到新增行，也把先前删掉的 666 带回来了。下面只在这个七行示例里重写整个文件。真实项目要逐块编辑，保留冲突块以外的代码。

```bash
printf 'Laotie666\nlaotiefeature2\n' > test_file
git status --short
git add test_file
git status --short
git diff --cached --check
git diff --cached -- test_file
git commit -m 'merge feature2'
git log -1 --format='%h %p %s'
```

保存后仍是 `UU`。执行 `add` 后变成左列 `M`，刚才的三个阶段被选定的内容替代。检查差异时要自己确认需求，`--check` 能提示新引入的冲突标志等问题，无法判断 666 是否该留下。最后一行中，`%p` 给出两个父提交的短号，先 F1 后 F2，合并结果记作 M。

> [!important] 勘误与实测
> 原课口述把选择限于上半或下半。若第一个需求是删除 666，第二个需求是加一行，满足两者的文本应为首行 `Laotie`、次行 `laotiefeature2`。我从 F1 重新合入 F2，改写成这两行再 `add` 和 `commit`，也成功生成了有两个父提交的合并记录。Git 接受你审核过的新内容。后文继续采用课堂的选择。

如果看到冲突才发现站错了分支，在这次合并尚未提交、开始前工作区干净的条件下，可以用 `git merge --abort` 回到合并前，再检查当前分支。有未保存的工作时先另行保全，别把中止当作通用备份。

## 分支、远程与临时改动

### 有提交为什么切不出同名分支

**课堂读屏，本节没有实际连接远程仓库。** [00:07:32–00:08:52](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=452) 讲者在托管平台新建空仓库，把它的地址登记在本地，第一次把 `origin` 拼成 `orgin`。这一步仍然成功了，因为远程名只是自己给地址起的简称。先用 `git remote` 看名字，用 `git remote -v` 看它对应的取回和推送地址。名字拼错[改名](https://git-scm.com/docs/git-remote)，地址填错改地址。

下面的尖括号表示要替换的参数，前两行是课堂操作，末两行补充地址检查和纠错方法。地址不要夹带访问令牌。

```text
git remote add orgin <仓库地址>
git remote rename orgin origin
git remote -v
git remote set-url origin <正确的地址>     仅地址填错时使用
```

[00:08:53–00:10:15](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=533) 第一次尝试 `git push origin master` 时，输入账户密码被拒，随后改用令牌。这里分清**署名、身份和权限**。姓名邮箱写进提交。向 GitHub 证明身份可以通过 HTTPS 的凭据管理器或访问令牌等方式，普通账户密码无法用于 Git 操作。通过身份验证后，仍须有目标仓库的写入权限。[GitHub 认证说明](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/about-authentication-to-github)

[00:10:15–00:12:04](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=615) SSH 走另一条路。课堂在本机生成一对密钥，把公钥文件的内容登记到账户，再在空目录用 SSH 地址克隆验证。只交给平台公钥，私钥留在本机。页面上切换复制的地址不会替既有仓库更改连接方式。遇到“明明已经配了 SSH，怎么还在问 HTTPS 的凭据”，先检查当前仓库用的地址。[GitHub 公钥说明](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/adding-a-new-ssh-key-to-your-github-account)

#### 分清本地分支和远程跟踪引用

[00:14:18–00:14:44](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=858) 老师在一条日志旁看到 `HEAD -> master` 和 `origin/master`。它们当时恰好指向同一点。理解下一幕要分开三个对象。

| 名称 | 在哪里 | 怎样变动 |
| --- | --- | --- |
| `master` | 当前仓库的本地分支 | 在其上提交、合并等操作可以移动它 |
| `origin` 那边的 `master` | 另一端仓库的分支 | 有人成功更新它时变化 |
| `origin/master` | 本地保存的远程跟踪引用 | 反映本地最近获知的位置，可能滞后。通常可用 `fetch` 刷新 |

**原课**　[00:20:04–00:20:31](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1204) 在第一份仓库，讲者把合并后的 `master` 推上去，又单独推了 `feature1`。没有单独发布 `feature2` 这个名字。`git push -u origin master` 中的 `-u` 还会在成功后为该本地分支设置上游，即默认与它对应的分支。后续能否直接 `git push` 也取决于推送配置和分支命名。[上游设置](https://git-scm.com/docs/git-push)

[00:20:31–00:21:09](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1231) 换到另一份旧仓库，观察下面这组动作。先停在取回后的一刻。

```text
git fetch
git log --all --graph --oneline --decorate
git checkout feature2
git checkout feature1
```

1. 上面给日志加了图形和名称选项，便于对照。画面里的 `fetch` 把 `origin/master` 从 `0dd28b2` 更新为 `362fb4e`，并新增 `origin/feature1`。旧本地 `master` 和已经打开的文件不会因此自动更新。
2. `checkout feature2` 报 `pathspec` 不匹配。沿合并提交 M 的第二个父提交可以找到 F2，**传来了提交对象，不代表发布了每一个分支名**。本地也没有该名称可供切换。
3. `checkout feature1` 成功。此时还没有同名本地分支，默认猜测开启，只有一个远程跟踪分支匹配。Git 据此创建本地 `feature1`，让它跟踪 `origin/feature1` 并切过去。

![取回合并提交后，为什么没有 feature2 这个名字](figures/P001/vG09-P001-fetch.svg)
[00:20:04–00:21:09](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1204)　据课堂切换仓库后的日志重绘，O 表示原分叉点，省略其他历史。沿 M 的两条父边向左找 F1 和 F2。两者都在历史中，只有一条同名的远程跟踪引用可供本地自动创建分支。

[00:21:09–00:21:29](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1269) 课上又试了 `git checkout -b feature1 origin/feature1`，得到该分支已存在的错误。显式创建、`git checkout --track origin/feature1` 和上一步的自动创建是**备选方式**。本地分支已有时直接切换，用 `git branch -vv` 查看跟踪关系。找不到名字时，先用 `git branch -a` 核对可见分支，别急着从当前提交新建同名分支。[自动匹配条件](https://git-scm.com/docs/git-checkout)

**补充**　要检查远端更新又暂时不动手里的代码，先 [fetch](https://git-scm.com/docs/git-fetch)。[pull](https://git-scm.com/docs/git-pull) 会在取回后尝试把选定的历史整合进**当前分支**。例如只接受快进时，在确认当前为 `master` 且上游正确后可用 `git pull --ff-only`。若双方都出现了独立提交，快进会被拒，此时先看分叉图再决定如何整合。

如果只想看清 `fetch` 前后的差别，[[#模拟服务器推送了下一版|同步实验]]会同时读工作区和 `origin/main` 的文件。继续做本地实验时，先留在刚才的 `master` 上。

### 写到一半如何腾出工作区

**原课**　[00:21:29–00:22:08](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1289) 功能只写了一半，突然要修线上问题。直接提交会留下半成品，把未写完的内容删掉又会丢工作。可以用 `git stash` 暂时把改动保存到独立的贮藏记录里，等事情处理完再恢复。这和供下次提交使用的索引是两种用途。

口头情境是切回主干修复，终端 [00:22:08–00:22:54](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1328) 用反方向演示同一个阻碍。我们接着实验 4 的 `master` 做，文件应为 `Laotie666` 与 `laotiefeature2` 两行。前一节只读屏，因此练习库没有远程仓库。

**实验 5 · 先制造一次被拒的切换。** 追加小写开头的第三行，最后一条命令预期报错。

```bash
git status --short
printf 'laotie666\n' >> test_file
git checkout feature1
```

切到 `feature1` 需要把这个文件换成只有一行 `Laotie` 的版本，当前修改会被覆盖。看到 `would be overwritten by checkout` 时，Git 仍停在 `master`，草稿还在。

> [!note] 补充实测
> 原课用工作区有改动来解释失败。另建一个和 `master` 同指 M 的分支后，带着同样的修改可以切过去，修改跟着留在工作区。判断条件是切换会不会丢失本地改动。即使能切，修复前也要确认别把半成品混进修复提交。[分支切换条件](https://git-scm.com/docs/git-switch)

#### 为什么两种草稿有三条记录

[00:22:38–00:23:39](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1358) 先把第一次写的 666 存起来。工作区恢复干净后就可以切换。模拟处理完任务，切回来，用 `apply` 取回草稿。

```bash
git stash push -m 'first-666'
git status --short
git checkout feature1
cat test_file
git checkout master
git stash apply
cat test_file
git stash list
```

在 `feature1` 上看到 `Laotie`。回到 `master` 并恢复后，第三行又是 `laotie666`。**apply 用了这条记录，但它还在列表里。** 现在把同一份改动再存一次，另写一份 7777 也存起来。

```bash
git stash push -m 'second-666'
printf 'laotie7777\n' >> test_file
git stash push -m 'draft-7777'
git stash list
git stash show -p 'stash@{2}'
```

从最近往前读，`stash@{0}` 是 7777，`stash@{1}` 是第二次存的 666，`stash@{2}` 是第一次存的 666。原片三条默认说明几乎相同。本机快速连做时，同一秒、同一基点与改动、同一默认说明曾生成完全相同的贮藏对象，列表只多出一条 666。实验分别加 `-m`，既避免混淆也能稳定得到三条记录。**若条数或名称不符，先按实际列表和补丁认内容，别照抄编号。**

#### 已经恢复一份，还能再套另一份吗

[00:23:40–00:24:25](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1420) 先取最早的，再取最新的。第二条命令预期失败。

```bash
git stash apply 'stash@{2}'
git stash apply 'stash@{0}'
```

![已有第三行 666 时再应用被拒，清理副本后恢复出 7777](figures/P001/stash.png)  
[00:24:00–00:24:26](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1440)　上面第一次套用 7777 停在 `Aborting`。中间还原了文件，下面再执行相同的 `apply` 才成功。最后一次 `cat` 输出第三行 `laotie7777`。

这一次是覆盖保护。先看 `git diff` 确认只有刚恢复的 666，再确认它仍有贮藏副本。课堂用 `git checkout -- test_file` 从索引恢复工作区。它会丢弃这个文件未暂存的改动，**若恢复后又手写了新内容，先另存，不能直接做这一步**。

实验里只丢掉可从列表重新取得的副本。第二次还原是为了对同一份 7777 比较 `apply` 和 `pop`。

```bash
git diff -- test_file
git checkout -- test_file
git stash apply 'stash@{0}'
cat test_file
git stash list
git checkout -- test_file
git stash pop
cat test_file
git stash list
```

[00:24:26–00:25:04](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1466) 两次都取回 7777。第一次列表仍有三条，第二次成功后只剩两条。此时 `stash@{0}` 已经变成第二份 666，`stash@{1}` 是第一份 666。课上又执行了 `git stash drop 'stash@{0}'`，只删除记录，不把内容放回文件。结果最早的一份变为新的 0 号，工作区第三行仍是 7777。练习可以保留两条，无需删除。

**补充**　默认 `stash push` 保存已跟踪文件的暂存和未暂存改动。另有新建的未跟踪文件时，可用 `-u` 一起收起，它不包含被忽略的文件。默认 `apply` 恢复内容，若还要尝试复原原来的暂存边界，用 `apply --index`。若 `pop` 发生合并冲突，记录会保留，先处理冲突并核对内容，避免重复应用。[git stash 手册](https://git-scm.com/docs/git-stash)

## 重置与整理提交历史

### 要退回哪一层

**原课**　[00:05:16–00:05:38](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=316) 第一次提交后，为什么按课件撤回会失败？[00:25:04–00:25:36](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1504) `HEAD` 是当前所处位置，`HEAD~` 沿第一父提交走一步，`HEAD~2` 走两步。根提交没有父提交，实测 `git reset --soft HEAD~` 报找不到该版本。若只想改尚未共享的首次提交说明，可以在确认暂存内容无误后用 `git commit --amend -m '新说明'` 重新生成它。

**补充**　在刚才的合并点 M，`HEAD~` 与 `HEAD^1` 都是 F1，`HEAD^2` 是 F2，而 `HEAD~2` 是 O。`^n` 选第 n 个父提交，`~n` 指定沿第一条父链走几步。[版本选择语法](https://git-scm.com/docs/gitrevisions)

#### 把四种内容故意写得不一样

[00:25:36–00:26:23](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1536) 如果提交后没再编辑，软重置和默认重置都会让屏幕里的文字保持不变。只盯编辑器分辨不了它们。让旧提交、当前提交、暂存内容、磁盘内容各不相同，命令改了哪一层就很清楚。

**实验 6 · 独立仓库。** 保留前一个仓库里的草稿。回到最初的练习父目录，重新执行[实验 1](#先把一个文件交给本地仓库)的第一个代码块，停在显示 `master` 的地方。以下每试一种模式都从另一个新仓库开始。

```bash
printf 'A\n' > test_file
git add test_file
git commit -m A
printf 'B\n' > test_file
git commit -am B
printf 'C\n' > test_file
git add test_file
printf 'D\n' > test_file
git show HEAD:test_file
git show :test_file
cat test_file
```

最后三次读数应为 B、C、D。此时 `HEAD~` 指向内容 A。**每次只选表中一行**，再运行最后三条读数命令与 `git status --short`。下表来自三个独立仓库。

| 命令 | HEAD 内容 | 索引 | 工作区 | 短状态 | 下一次普通提交 |
| --- | --- | --- | --- | --- | --- |
| `git reset --soft HEAD~` | A | C | D | `MM` | 收到 C |
| `git reset HEAD~`，默认 `--mixed` | A | A | D | `·M` | 无暂存差异 |
| `git reset --hard HEAD~`，仅限可丢弃实验 | A | A | A | 无输出 | 无暂存差异 |

**为什么软重置后的索引是 C？** `--soft` 只移动当前分支，重置前索引已是 C，重置后仍为 C。普通提交会拿 C，既不会自动取回旧提交里的 B，也不会读刚写好的 D。默认模式多做一步，把索引也改成 A。硬重置进一步把已跟踪文件写回 A。

![三种重置从同一个 B、C、D 现场分开](figures/P001/vG09-P001-reset.svg)
[00:25:36–00:26:23](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1536)　结合原课重置段与正文实验 6 的三次独立读数绘制。遮住模式名，根据 A 占了几列来判断执行了哪一种操作。只拿编辑器显示的文字无法区分前两种。三种结果分别读自独立的练习仓库。

> [!warning] 先分清路径和提交
> `git reset HEAD -- test_file` 只把该路径的索引恢复为 HEAD 中的版本。上表三条命令没有给路径，它们会移动当前分支。`--hard` 会丢掉例中的 C 和 D，也可能覆盖妨碍写入的未跟踪文件。已提交的 B 与从未提交的文本恢复条件不同，不能指望 Git 一定找得回草稿。[git reset 手册](https://git-scm.com/docs/git-reset)

### 变基到底改写了什么

**原课**　[00:26:23–00:27:05](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1583) 有两个从同一点分开的分支 A、B。现在希望 B 的工作沿着 A 的新进度继续。先切到 B，再运行 `git rebase A`。把 A、B 各自新增的提交记作 a、b。

下面补画操作前后两条开发线。沿横线从左往右读，b′ 表示重放后生成的新提交。

```text
操作前
  ┌── a   (A)
O ┤
  └── b   (B ← HEAD)

操作后
O ── a ── b′
     A    B ← HEAD
```

在这个例子中，Git 找出 B 独有的改动，把它放到 a 之后重放。原来 b 的父提交是 O，现在 b′ 的父提交是 a。父提交的编号也保存在提交记录中，改了这项，提交号就随之改变。A 仍停在 a。相比之下，前面合并 F1 和 F2 时，两边原提交都保留，M 用两个父提交记录它们怎样汇合。

![重放后，原来那条提交的父节点换了吗](figures/P001/vG09-P001-rebase.svg)
[00:26:23–00:27:05](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1583)　按课堂 A、B 分叉重绘，图中只列当前两条分支可达的简化历史。读右图时从 B 指向的节点倒推。与左图相比，B 的新历史经过 a，无法继续沿用 b 的提交标识。

**实验 7 · 观察新旧两个 B。** 按实验 6 的方式再初始化一个空练习仓库。下面用各自新增的文件避免冲突，`before-B` 只用来保留旧位置以供比较。

```bash
printf 'shared\n' > test_file
git add test_file
git commit -m shared
git branch A
git checkout -b B
printf 'b\n' > b.txt
git add b.txt
git commit -m b
git checkout A
printf 'a\n' > a.txt
git add a.txt
git commit -m a
git checkout B
git branch before-B
git rebase A
git log --all --oneline --graph --decorate
git rev-parse B^ A
git diff --name-status A B
```

**实测**　`B^` 和 `A` 打印相同的提交号。`B` 与 `before-B` 有相同的提交说明 b，短号不同。当前文件里同时有 `a.txt`、`b.txt` 和 `test_file`。最后的差异只有新增 `b.txt`，因为 A 自己就有 `a.txt`。图上还能看见旧分叉，原因是我们特意留下了 `before-B`。

[00:27:05–00:27:27](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1625) 老师提醒，如果同事已从旧 b 接着开发，他手里的新提交仍以旧历史为基础。单方面把公共历史替换成 b′，会让两条线难以衔接。优先在尚未共享的个人分支整理历史。如果重放某一步发生冲突，查看 `git status`，解决并 `git add` 后执行 `git rebase --continue`。想放弃整次变基可在进行中用 `git rebase --abort`。这和前面用合并提交收尾是两套不同的流程。

#### 交互式变基时怎样合并前两次并保留第三次

**原课**　[00:27:27–00:28:13](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1647) 讲者用 `git rebase -i HEAD~3` 打开最近三次线性提交的计划。这个例子还需要三次提交之前的基点。列表从旧到新执行，和常见的 `git log` 阅读顺序相反。

![原课交互列表从 commit1 到 commit3，下面列出动作说明](figures/P001/todo.png)  
[00:27:42–00:28:07](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1662)　上方三行各代表一个提交。第一行是最早的 `commit1`，左侧的 `pick` 是将要执行的动作。下面以 `#` 开头的是编辑提示。

**实验 8 · 三次提交分别新建一个文件。** 再从新建的空练习仓库开始。下面创建基点以及三条互不依赖的改动。先给旧位置留个名字，再打开编辑器。

```bash
printf 'base\n' > test_file
git add test_file
git commit -m base
for n in 1 2 3
do
    printf '%s\n' "$n" > "$n.txt"
    git add "$n.txt"
    git commit -m "commit$n"
done
git branch before-i
git rebase -i HEAD~3
```

目标是把前两次整理成一次，第三次独立保留。**只把第二行的第一个词改为 `squash`**。下面借用课堂的短号示意，自己屏幕上的短号要保留原样。

```text
pick 42d26f0 commit1
squash fbe06c0 commit2
pick 0721632 commit3
```

保存退出。Git 再次打开说明编辑器时，给前两次改动写一条合并说明，保存退出。运行下面两条命令，第一条只应列出两次新提交，第二条应无输出，表明历史改变而最终文件完全相同。

```bash
git log --oneline before-i~3..HEAD
git diff --name-status before-i HEAD
```

[00:28:03–00:28:49](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1683) 课堂在同一编辑画面演示了多种动作。后面画面只剩两行，又把第二行改为 `squash`。如果你的目标是保留第三次的工作，不能照抄这个中间画面。下面每行都从原来的三次提交独立起算。

| 改哪一行 | Git 将做什么 | 本地复算结果 |
| --- | --- | --- |
| 第二行改 `edit` | 应用第二次后停下。修改 `2.txt`，依次用 `git add 2.txt`、`git commit --amend --no-edit`、`git rebase --continue` | 仍有三次，和原终点相比只有 `2.txt` 不同 |
| 第二行改 `squash` | 把它合进前一次，保留第三行 `pick` | 剩两次，三个文件都在 |
| 第三行改 `drop` | 跳过第三次 | 剩两次，但少了 `3.txt` |
| 第二行 `squash`，同时删掉第三行 | 合前两次，省略第三次 | 只剩一次，少了 `3.txt` |

`pick` 表示采用这条提交的改动。即使保留 `pick`，前面的父链改了，后面的提交号也可能改变。把提交数压到两次有多种做法，**比较整理前后的文件**才能区分合并和遗漏。[变基与交互指令](https://git-scm.com/docs/git-rebase)

**原课收尾**　[00:28:40–00:29:38](https://www.bilibili.com/video/BV1pX4y1S7Dq/?p=1&t=1720) 讲者提醒初学者谨慎重写历史，也给出继续学习的入口。想系统补原理，可以读 [Pro Git 中文版](https://git-scm.com/book/zh/v2)。练托管协作可查 [GitHub 入门](https://docs.github.com/zh/get-started/start-your-journey)。如果使用图形界面，可对照 [VS Code 源代码管理](https://code.visualstudio.com/docs/sourcecontrol/overview) 或 [IntelliJ IDEA 的 Git 仓库设置](https://www.jetbrains.com/help/idea/set-up-a-git-repository.html)。

**检查一次历史整理**　点击「提交」前，先读这次将被记录的差异。切分支前，确认哪些工作会被覆盖。合并或变基前，画出当前分支、目标分支和共同祖先。操作后再核对文件内容和提交关系。两项都符合预期，才能解释那条命令到底做了什么。

## 两台机器之间如何同步代码

前面已经看到，合并能带回提交，未必带回分支名。这次反过来观察。笔记本上已经能读到新的 `origin/main`，正在执行的 `main.py` 会跟着更新吗？

请另开一个终端。下面三个同步实验在**这个新终端**顺序执行，使用 Git 2.28 或更高版本。所有远端操作都指向新建的本地练习仓库，无需 GitHub 账户。真实项目从后面的「接入真实 GitHub 仓库」开始看。

### 实验一 新项目与忽略规则

#### 建一个本地远端和一份工作副本

```bash
lab="$(mktemp -d)" &&
git init --bare --initial-branch=main "$lab/remote.git" &&
git init --initial-branch=main "$lab/laptop" &&
cd "$lab/laptop"

pwd
git config --local user.name "Git Learner"
git config --local user.email "learner@example.invalid"
git remote add origin "$lab/remote.git"
git remote -v
```

确认 `pwd` 以 `/laptop` 结尾，`origin` 指向刚创建的 `remote.git`。若初始化任何一步失败，先停下，不在其他目录继续后面的写文件练习。

`remote.git` 是裸仓库，保存版本历史和引用，扮演远端角色。`laptop` 有可编辑的工作区。和[[#先把一个文件交给本地仓库|本地提交练习]]一样，`--local` 只设置当前仓库的署名。真正接入 GitHub 时，推送权限还取决于登录身份。

#### 先写规则，再观察候选文件

假设做一个使用环境变量的 Python 工具。希望共享源码和空配置模板，保留真实配置、缓存与运行结果在本地。

```bash
cat > .gitignore <<'RULES'
# 真实配置只留在本地
.env
.env.*
!.env.example

# 缓存、虚拟环境与实验结果
__pycache__/
*.pyc
.venv/
*.log
/outputs/
RULES

mkdir -p logs outputs
printf 'MODEL_KEY=\n' > .env.example
printf 'DEMO=local\n' > .env
printf 'start\n' > logs/run.log
printf 'sample\n' > outputs/result.txt
printf 'print("version 1")\n' > main.py
git status --short --ignored
git check-ignore -v .env logs/run.log outputs/result.txt
```

应看到 `.gitignore`、`.env.example`、`main.py` 旁边的 `??`，表示仍未跟踪。`.env`、日志和输出旁的 `!!` 表示命中忽略规则。Git 可能按目录折叠显示。`git check-ignore -v` 能定位匹配到的规则文件与行号，排查“为什么这个文件不出现”时很有用。

| 写法 | 匹配结果 | 容易误解的地方 |
| --- | --- | --- |
| `# 说明` | 注释 | `# 缓存__pycache__/` 整行都是注释 |
| `*.log` | `a.log`、`logs/a.log` | 此处规则可在不同层级匹配，单个星号本身不会跨过路径分隔符 |
| `temp?.txt` | `temp1.txt` | 不匹配 `temp12.txt` |
| `*.py[cod]` | `.pyc`、`.pyo`、`.pyd` 后缀 | `.pyd` 还可能是需要分发的扩展模块，示例只明确忽略 `.pyc` |
| `cache/` | 任意层级名为 cache 的目录 | 末尾斜杠限制类型为目录 |
| `/outputs/` | 当前规则文件旁的 outputs 目录 | 若规则文件在仓库根，不匹配 `src/outputs/` |
| `data/raw/` | 规则文件所在目录下的这一条相对路径 | 不会把整个 data 目录排除 |
| `logs/**/debug.log` | `logs/debug.log`、`logs/a/b/debug.log` | 中间的双星号允许零层或多层目录 |
| `!.env.example` | 让模板重新进入候选 | 放在 `.env.*` 后面。父目录若已整体排除，里面的文件不能只靠一条反选规则恢复 |

`.gitignore` 主要作用于未跟踪路径。若某文件早已提交，之后追加规则仍会看到它的修改。先用 `git ls-files -- .env` 判断是否已经跟踪。对已跟踪且本应保留在本地的文件，核对其他使用者是否还需要它，再考虑将其移出索引。涉及真实凭据泄露时，应先撤销或轮换相应凭据。只追加一次删除提交，旧历史仍可能含有原文。

规则细节见 [gitignore](https://git-scm.com/docs/gitignore) 和 [git check-ignore](https://git-scm.com/docs/git-check-ignore)。泄露处理参考 [GitHub 敏感数据清理说明](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository)。

#### 做第一次提交

```bash
git add -- .gitignore .env.example main.py
git status --short
git diff --cached
git diff --cached --check
git commit -m "添加演示入口和空配置模板"
git log -1 --oneline
git push -u origin main
git branch -vv
```

`--` 把选项与文件路径分开。第一次提交前还没有父提交，`git diff --cached` 会显示全部暂存内容。只有确认里面全是准备分享的内容后，才继续提交和推送。`--check` 能发现部分空白错误和冲突标记，不能代替人工审阅。

`git push -u origin main` 将本地 main 推到名为 origin 的远端，并为成功推送的分支设置上游。后续 `git branch -vv` 应能看到 `[origin/main]`。本练习里的“推送”只是写入同一台机器上的另一个仓库。

### 实验二 一份文件的三个版本

这个实验能解释“明明改完又保存了，为什么提交里还差最后一行”。

```bash
printf 'print("version 2")\n' > main.py
git add -- main.py
printf 'print("version 3")\n' > main.py
git status --short
git diff -- main.py
git diff --cached -- main.py
git diff HEAD -- main.py
```

预期短状态为 `MM main.py`。回看[[#同一文件为何既已暂存又有修改|暂存快照图]]，这次把三列换成版本号。左侧的 M 来自 1 → 2，右侧的 M 来自 2 → 3。

| 查询 | 左侧基准 | 右侧内容 | 关键差异 |
| --- | --- | --- | --- |
| `git diff` | 暂存区 | 工作区 | 2 → 3 |
| `git diff --cached` | HEAD | 暂存区 | 1 → 2 |
| `git diff HEAD` | HEAD | 工作区 | 1 → 3 |

如果此时直接 `git commit -m ...` 再推送，服务器即使同步到最新提交，也只能读到 **version 2**。第 3 版还停在工作区。

先撤销这次暂存，确认磁盘上的 version 3 仍然保留，然后重新暂存、提交。

```bash
git restore --staged -- main.py
git status --short
cat main.py
git add -- main.py
git diff --cached -- main.py
git commit -m "更新演示输出到 version 3"
git push
git status --short --branch
```

`git restore --staged` 在这里把索引恢复到 HEAD，工作区保留修改。**不要漏掉 `--staged`**。直接对路径执行工作区恢复可能丢弃尚未暂存的内容。只想选同一文件的部分改动时，可以交互执行 `git add -p -- main.py`，逐段审阅。

参考 [git diff](https://git-scm.com/docs/git-diff)、[git status](https://git-scm.com/docs/git-status) 与 [git restore](https://git-scm.com/docs/git-restore)。

### 实验三 两台机器如何同步

#### 模拟服务器推送了下一版

在当前终端里再克隆一份独立工作副本，`git -C 路径` 让该命令在指定目录工作，不改变当前终端所在位置。

```bash
git clone "$lab/remote.git" "$lab/server"
git -C "$lab/server" config --local user.name "Server Learner"
git -C "$lab/server" config --local user.email "server@example.invalid"
printf 'print("version 4")\n' > "$lab/server/main.py"
git -C "$lab/server" add -- main.py
git -C "$lab/server" commit -m "服务器更新演示输出"
git -C "$lab/server" push
```

回到笔记本视角。此时真实远端已经更新，笔记本的 `origin/main` 还停在上次知道的位置。

```bash
git fetch origin
git status --short --branch
git rev-list --left-right --count HEAD...origin/main
git log --oneline HEAD..origin/main
cat main.py
git show origin/main:main.py
```

应看到左右计数为 `0 1`。本地没有独有提交，远端有一条。`cat` 仍显示 version 3，`git show` 已能读到 version 4。这证明获取最新远端信息并不会直接改写当前工作区。

```bash
git merge --ff-only origin/main
cat main.py
git rev-list --left-right --count HEAD...origin/main
```

现在工作区应为 version 4，计数变为 `0 0`。本地原提交是远端提交的祖先，移动分支指针即可完成同步，称为快进。日常工作区干净、上游正确时，也可以用 `git pull --ff-only` 完成获取和尝试快进两个步骤。

#### 看懂左右计数再做决定

下面假设当前分支确实应与 `origin/main` 比较，并且刚刚获取过远端信息。

| 本地独有 | 远端独有 | 判断与下一步 |
| --- | --- | --- |
| 0 | 0 | 两边提交一致。若运行结果仍旧，检查未提交修改、启动目录和进程 |
| 0 | 1 或更多 | 本地落后。检查工作区与远端差异后可以快进 |
| 1 或更多 | 0 | 本地领先。审查待推送提交，确认有权写入该分支 |
| 1 或更多 | 1 或更多 | 已分叉。先读两边提交，再按协作约定合并或整理自己的未共享提交 |

分叉时先看 `git log --oneline --graph --left-right HEAD...origin/main`。如果团队使用合并，按[[#冲突时去哪里找原文|冲突处理步骤]]核对两边意图，重新运行测试，再暂存并完成合并。干净工作区起步的普通合并尚未提交时，可用 `git merge --abort` 退出。推送被拒绝时不要用强制推送掩盖别人新增的提交。

[git fetch](https://git-scm.com/docs/git-fetch)、[git merge](https://git-scm.com/docs/git-merge) 和 [git pull](https://git-scm.com/docs/git-pull) 分别说明了获取、整合和两者连用的行为。

#### 在独立分支开发

```bash
git switch -c feature/preview
printf 'print("preview")\n' >> main.py
git diff -- main.py
git add -- main.py
git diff --cached --check
git diff --cached
git commit -m "增加预览输出"
git push -u origin feature/preview
git diff origin/main...HEAD
git switch main
cat main.py
printf '练习目录 %s\n' "$lab"
```

`git diff origin/main...HEAD` 以两边最近的共同祖先为起点，查看当前分支引入的净改动。这里应只看到预览输出。切回 main 之后该行消失，说明功能分支的提交尚未合并。真实 GitHub 项目可以用 Pull Request 展示这组改动、测试结果和影响范围。练习用的裸仓库没有网页和 Pull Request。

实验完成后先离开练习目录。最后一行打印的是本次创建的路径，确认下面只有练习仓库后，可以在文件管理器将这个练习目录移到废纸篓。

## 接入真实 GitHub 仓库

根据代码从哪里开始，选择一条路径。以下大写名称是占位符，先替换成实际的仓库所有者与仓库名。不要照搬练习仓库的身份与远端地址。

**GitHub 已经有项目和历史。** 复制仓库给出的 HTTPS 或 SSH 地址，克隆到一个新位置。若本地另有未纳入版本管理的源码，逐项核对后再放进工作副本，避免覆盖已有版本。

```bash
git clone https://github.com/OWNER/REPO.git
cd REPO
git status --short --branch
git remote -v
```

**本地已经有项目和提交，GitHub 是新仓库。** 创建目标仓库时检查可见性，不额外初始化 README、许可证或忽略文件，让本地历史成为远端的起点。确认尚未配置名为 origin 的远端，当前要发布的本地分支确实叫 main，且已有提交的历史适合发布。

```bash
git branch --show-current
git log -3 --oneline
git remote -v
git remote add origin https://github.com/OWNER/REPO.git
git remote get-url --push origin
git push --dry-run origin main
```

`--dry-run` 会联系远端检查推送计划，不实际更新远端引用。确认目标和权限后，才执行 `git push -u origin main`。如果远端已有独立提交，先获取并比较历史。已有 origin 时也应先核实它的用途，切勿为绕过重名提示直接覆盖。

HTTPS 可配合凭据管理器或 GitHub CLI 登录。若 HTTPS 提示输入密码，GitHub 账户登录密码不能用于 Git 命令行认证，可按 GitHub 文档使用权限受限的访问令牌。SSH 则使用已配置的密钥。不要把真实令牌写入远端 URL、笔记或提交记录。

参考 [GitHub 导入本地项目](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)、[GitHub 身份认证](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/about-authentication-to-github) 与 [git push](https://git-scm.com/docs/git-push)。


## 综合练习与回查

### 自测

**一、换一份仓库排查。** 同事只发布了合并后的 `master`，没有发布两个功能分支名。你在另一份仓库刚取回更新，确认 `origin/master` 正好指向前面的合并点 M，当前分支是本地 `master`，还在 O。怎样在不切换、不合并的情况下确认第二个功能进过这条历史？怎样分别看到 F2 当时的文件和 M 最后选定的内容？

**二、带着半成品去修复。** 现在换一处练习现场。原分支的 `test_file` 提交里是 `base`，索引里是 `draft one`，工作区在它下面又加了 `draft two`。还有未跟踪且未被忽略的 `new.txt`。要临时切到另一个已有分支处理任务，回来后只提交 `draft one`。假设返回时原分支没前进、工作区干净，没有人新建其他贮藏。怎样保护三份改动并验收？

**三、服务器仍是旧版。** 回到最开始的例子，分别考虑两种结果。第一种，远端 `main.py` 已经是第 3 版，服务器手里的 `origin/main` 也是第 3 版，`HEAD` 和工作区却是第 2 版。第二种，两台机器和远端都已经同步到第 3 版，打开服务仍看到第 2 版。分别该查什么？

### 参考解答

**一**　在这道题的前提下，`git log -1 --format='%h %p %s' origin/master` 的两个父号依次对应 F1、F2。用 `git show origin/master^2:test_file` 读 F2，再用 `git show origin/master:test_file` 读 M。F2 有带 666 的首行、新增行和末尾空行，课上的 M 清掉了多余空行。用 `git diff origin/master^2 origin/master -- test_file` 可看出这处差别。按课堂拓扑做的推演，不需要真的去推送。

容易错在从 `HEAD^2` 开始找。此刻本地仍在 O，O 根本没有第二个父提交。若后来主干已前进，应先在图中找到 M 再取它的第二个父提交。若团队改用压缩合并，未必留下双亲，不能套这个判据。

**二**　先用 `git status --short` 确认 `MM test_file` 和 `?? new.txt`，再执行 `git stash push -u -m 'save'`。确认工作区干净后切走。回到原分支，用 `git stash list` 核对刚才那项，再用 `git stash apply --index 'stash@{0}'`。先保留记录以便核对。

本地实测恢复后，`git diff --cached` 显示 `base` 被换成 `draft one`，`git diff` 只多出第二行，`new.txt` 仍为 `??`。执行普通的 `git commit -m 'one'` 后，`git show HEAD:test_file` 只有第一行，状态为 `·M` 和 `??`。漏了 `-u`，新文件会留在原工作区。漏了 `--index`，这次实验的两行都回到工作区，第一行不再单独暂存。误用 `-am` 则会连第二行一起交进去。

**三**　区分版本和进程。

**第一种**　在这份练习仓库里，服务器已经取回提交，尚未把它整合到当前分支。核对[[#看懂左右计数再做决定|两边各自独有的提交]]和工作区状态。如果只有远端领先、当前分支和上游正确且工作区干净，可以按同步实验尝试快进，再确认文件。

**第二种**　两台机器的 HEAD 相同，仍可能有不同的工作区改动、被忽略的配置、依赖版本、数据和进程状态。核对实际启动目录，再用[[01-课程与知识笔记/01-编程基础与开发工具/04-Linux/Linux#从端口找到进程|Linux 的端口和进程检查]]确认哪个进程还在响应请求。
