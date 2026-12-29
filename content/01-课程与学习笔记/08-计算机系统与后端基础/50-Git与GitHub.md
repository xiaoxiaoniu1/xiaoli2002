---
slug: github
aliases:
  - GitHub
  - Git常用操作
  - Git 常用操作
---
# Git 与 GitHub · 从保存一次修改到团队协作

假设你每次排查故障都要敲一遍 `grep` 查日志，想把这行命令存为脚本 `check.sh`，下次直接运行。过两天你加了行号，同伴想知道你改了哪一行，还想在另一台电脑上拿到新版。下面用同一个小项目走完这个过程。

**Git** 在电脑上记录每次选定的修改。**GitHub** 托管远程仓库，让别人能拿到代码、看差异、讨论改动。放在本地的项目可以先用 Git 管起来，等想分享时再接 GitHub。

- 第一次用 Git，从 [[#先把一个文件交给本地仓库|做一次本地提交]] 开始。在本地练习不需要 GitHub 账号。
- 已有项目，直接看 [[#接入真实 GitHub 仓库|上传或克隆]]、[[#用分支给脚本加上行号|分支与 Pull Request]]、[[#两台机器之间如何同步代码|同步代码]]。
- 遇到问题，查 [[#日常开发与排查|状态和推送]]、[[#为什么一次快进一次冲突|合并冲突]] 或 [[#要退回哪一层|撤回操作]]。

## 先把一个文件交给本地仓库

### 建一个可以放心练习的目录

先在终端运行 `git --version`。看到版本号就能继续。下文使用 Git 2.28 及以上版本，找不到命令时可以看 [Git 安装说明](https://git-scm.com/install/)。

```bash
practice=$(mktemp -d) && cd "$practice" && mkdir log-check && cd log-check && pwd
```

先确认输出以 `/log-check` 结尾。后面的示例都在这个新目录操作。这里的 **仓库** 就是 Git 能跟踪文件及其历史的地方。

```bash
git init -b main
git status
```

`git init` 在当前目录创建隐藏的 `.git`，用来保存历史和配置。`main` 是起始分支的名字。现在有了仓库，但还没有保存过任何版本。用 `ls -a` 可以看到 `.git`。

第一次提交前，看看 Git 会把谁写成作者。

```bash
git config --get user.name
git config --get user.email
```

如果输出为空或不适合这个仓库，先把下方引号里的内容换成自己的名字与愿意写入提交历史的邮箱，再运行。已有合适配置就跳过。`--local` 只改这份仓库。提交作者信息和登录 GitHub 的凭据是两回事。

```bash
git config --local user.name "你的名字"
git config --local user.email "你的提交邮箱"
```

### 写一个小脚本，先跑通再保存

```bash
echo 'grep -F " ERROR " "$1"' > check.sh
echo '09:00 INFO req=a start' > app.log
echo '09:01 ERROR req=b timeout' >> app.log
sh check.sh app.log
```

最后一行应该只输出 `09:01 ERROR req=b timeout`。`sh` 读脚本，`app.log` 是你传进去的第一个参数，在脚本里写作 `"$1"`。想了解 `grep` 如何找出错误，见 [[01-课程与知识笔记/01-编程基础与开发工具/04-Linux/Linux#如何用 Linux 查日志|按请求号查日志]]。

### 哪些文件可以放进仓库

同伴需要脚本，自己的日志和本地配置可以留在电脑上。先告诉 Git 哪些文件默认忽略。

```bash
printf '%s\n' '*.log' '.env' > .gitignore
git status --short
git check-ignore -v app.log
```

前面加 `??` 的是还没交给 Git 管理的新文件。你应该看到 `.gitignore` 和 `check.sh`。`app.log` 依然在磁盘上，最后一条命令会指出哪条规则忽略了它。

> [!tip]- 看懂已有项目中的 .gitignore
> `#` 开头是注释。`*.log` 匹配这一层以及子目录里的日志文件名。`file?.txt` 的问号匹配一个字符。`*.py[cod]` 匹配 `.pyc`、`.pyo` 或 `.pyd`。
>
> 在仓库根目录的规则里，`/build/` 只匹配根目录下的 build 目录，`build/` 也匹配更深的同名目录。`logs/**/debug.txt` 匹配 logs 下任意层级的 debug.txt。
>
> 想保留一份没有敏感内容的测试日志，可以在 `*.log` 后面写 `!sample.log`。如果父目录本身也被忽略了，先让 Git 能进入父目录。用 `git check-ignore -v 路径` 核对规则。
>
> 已经被跟踪的文件不受新加的忽略规则影响。确认要在下一次提交中停止跟踪、同时保留本地文件时，才用 `git rm --cached -- 文件名`，随后检查暂存差异。已经泄露的凭据要先撤销或轮换，过去的提交仍可能含有原文。

### 第一次提交

```bash
git add .gitignore check.sh
git diff --cached
```

`git add` 把指定文件**此刻的内容**选入下一次提交。`git diff --cached` 让你在提交前再看一次。确认只有忽略规则和脚本。看到分页器时按 `q` 返回终端。

```bash
git commit -m "增加按错误级别筛选日志的脚本"
git log -1 --oneline
git status --short
```

`git commit` 在本地记录一个版本，`-m` 后面写这次为什么改。`git log` 输出的短编号标识这次提交，你的编号会和别人不同。最后一条没有输出，表示 Git 当前没看到需要处理的改动。**此时 GitHub 上还没有这个项目。**

## 同一文件为何既已暂存又有修改

同一份文件在三个地方可能有不同的内容。工作区是你正在编辑的文件，暂存区装着你选给下一次提交的内容，`HEAD` 通常指向当前分支的最新提交。试着把两行文字分开保存。

```bash
echo '# 用法：sh check.sh app.log' >> check.sh
git add check.sh
echo '# 下一步给结果加上行号' >> check.sh
git status --short
```

应该看到 `MM check.sh`。这两个 M 来自两次比较。

| 位置 | 现在存着什么 | 怎样查看 |
| --- | --- | --- |
| 已提交的版本（HEAD） | 第一行筛选命令 | `git show HEAD:check.sh` |
| 暂存区 | 第一行和第二行用法说明 | `git show :check.sh` |
| 工作区 | 你在编辑器里能看到的全部三行 | `cat check.sh` |

```bash
git diff --cached
git diff
```

第一个 M 看 **HEAD → 暂存区**，所以第一条差异里新增了用法说明。第二个 M 看 **暂存区 → 工作区**，所以第二条差异里只新增了最后一行。

![同一个文件在提交、暂存和工作区中的内容差异](figures/P001/vG09-P001-status.svg)

先只提交已经选好的第二行。

```bash
git commit -m "补充脚本用法"
git show HEAD:check.sh
git status --short
```

提交里只有两行，终端状态变成 ` M check.sh`，M 前有一个空格。第三行还在你的电脑上。这就是有时明明点过保存，别人拉到的却少了一行的原因。

第三行只是提醒自己，暂时不准备分享。先查一下工作区里还有哪些修改。

```bash
git diff
```

下面的 `restore` 会放弃 `check.sh` 中**所有未暂存的改动**。确认上面只多出那条提醒，并且愿意丢弃它，再执行。

```bash
git restore --worktree -- check.sh
git status --short
```

**可以先停在这里。** 现在脚本有两行，本地有两次提交。能预测下一次 `git commit` 会留下哪几行，就理解了工作区和暂存区。下次可以继续用这个目录，临时目录可能被系统清理，长期项目请保存在自己的开发目录。

## 接入真实 GitHub 仓库

想先练本地分支，可以直接去 [[#用分支给脚本加上行号|给脚本加行号]]。准备使用 GitHub 时，再选下面一种情况。

**已经在电脑上写好代码就走 A。GitHub 上已经有完整项目就走 B。** 两条路只选一条。有现成的本地副本，先用 `git remote -v` 核对地址。

### A　本地有项目，第一次上传

1. 在 GitHub 创建一个空仓库，名字可以叫 `log-check`。按需要选择可见范围。已有本地提交时先留空，不额外生成 README、许可证或忽略文件，避免两个仓库各自生成第一条提交。
2. 复制自己仓库的 HTTPS 或 SSH 地址。回到刚才的目录，运行 `git remote -v`。没有 `origin` 才执行下面第一行，**把地址换成自己的**。

```bash
git remote add origin https://github.com/OWNER/log-check.git
git remote -v
git branch --show-current
git ls-files
```

`origin` 是给远程地址起的本地简称。确认地址和可见范围正确，当前分支是 `main`，练习中跟踪的文件只有 `.gitignore` 和 `check.sh`。**下面的命令会把已有提交上传到远端**，确认历史也可以分享后再执行。

```bash
git push -u origin main
```

`-u` 给当前分支记住上游，以后同一分支通常可直接 `git push`。打开 GitHub 仓库的 `main`，核对最近提交和脚本内容，确认没有上传日志。

> [!tip]- 遇到登录提示或 origin 已存在
> HTTPS 可按环境使用浏览器授权、凭据管理器或个人访问令牌。SSH 使用形如 `git@github.com:OWNER/log-check.git` 的地址，把公钥添加到 GitHub，私钥留在本机。令牌不要写进命令、脚本或笔记。
>
> `remote origin already exists` 表示这个名字已用过。先用 `git remote get-url origin` 查它指向哪里。确认地址确实写错才用 `git remote set-url origin 新地址`。远端已有独立历史时，先取回并对照。对初学者，另选目录克隆远端，再复制需要的源文件并检查差异更直观。

### B　GitHub 已有项目，下载到另一台电脑

在想存放项目的父目录里执行，确保没有同名工作目录。这里也要换成实际仓库地址。

```bash
git clone https://github.com/OWNER/log-check.git
cd log-check
git remote -v
git status -sb
```

`clone` 会下载仓库、建立本地分支并记住远端。这个目录里已经有 `.git`，不需要再初始化。被忽略的 `app.log` 不会随代码下载，测试时可以用前面两条 `echo` 重新生成模拟数据。

## 用分支给脚本加上行号

分支让你从某个提交出发，先在自己的开发线上修改。比如，同伴想知道报错出现在日志的第几行。把这项改动放在独立分支上，验证通过并被接受后再并入 `main`。

```bash
git status --short
git branch --show-current
```

确定当前分支是 `main`，没有其他改动。多人协作时先按 [[#两台机器之间如何同步代码|同步步骤]] 更新主分支，再开始修改。

```bash
git switch -c feat/show-line
```

`switch -c` 从当前位置创建并切换到新分支。打开 `check.sh`，把第一行的 `-F` 改成 `-nF`，保留第二行。文件现在应该长这样。

```sh
grep -nF " ERROR " "$1"
# 用法：sh check.sh app.log
```

回到终端，在同一目录运行下面两条。样例日志的错误出现在第二行，输出应以 `2:09:01 ERROR` 开头。

```bash
sh check.sh app.log
git diff -- check.sh
```

核对只有一行筛选命令发生变化，再提交。

```bash
git add check.sh
git diff --cached
git commit -m "在报错前显示原日志行号"
```

只想本地练习，可以直接到 [[#为什么一次快进一次冲突|本地合并]]，不用联网。如果已经接入 GitHub，想让别人审核这次改动，就推送这个分支。

```bash
git push -u origin feat/show-line
```

### 在 GitHub 上发起 Pull Request

Pull Request（PR）是一份把改动合进目标分支的请求。推送功能分支后，`main` 还保持原样。

| 要检查的地方 | 这个例子里填什么 |
| --- | --- |
| 合入哪里（base） | `main` |
| 改动来自哪里（compare） | `feat/show-line` |
| 为什么改 | 日志文件很大，看到错误后需要快速回到原行 |
| 如何验证 | 同一份两行日志，修改前只有错误文字，修改后带上行号 `2:` |

提交 PR 前查看文件差异，确认没有把日志或密钥带进去。按反馈修改时，在同一个分支继续提交并推送，PR 会跟着更新。合并后再把本地 `main` 同步到远端。

## 两台机器之间如何同步代码

假设同伴已经在 GitHub 合并了 PR，现在要更新自己的电脑。先看当前工作区。还有未完成的改动时，先提交或 [[#写到一半如何腾出工作区|临时保存]]。

```bash
git status -sb
git switch main
git fetch origin
git rev-list --left-right --count HEAD...origin/main
```

`fetch` 把远端进展取回本机，更新 `origin/main` 这份本地记录。你正在编辑的 `main` 仍可能停在旧版本。最后一条的两个数字分别表示本地独有、远端独有的提交数。

### 看懂左右计数再做决定

| 结果举例 | 含义 | 接下来做什么 |
| --- | --- | --- |
| `0 0` | 两边指向同一个提交 | 核对工作区，通常不用合并 |
| `0 1` | 远端多一个提交 | 工作区干净时可以快进 |
| `1 0` | 本地有一个未发布提交 | 先核对分支与提交内容，按协作规则推送 |
| `1 2` | 双方各自有新提交 | 先看分叉，再和团队确认用合并还是变基 |

如果是远端领先，继续执行下面几行。第一个命令只允许快进，历史分叉时会停下来。

```bash
git merge --ff-only origin/main
git log -1 --oneline
git show HEAD:check.sh
```

看到 `-nF` 才能确认当前提交已经包含行号功能。平时分支已有正确上游、工作区干净，而且只接受快进，就可用 `git pull --ff-only` 把取回和快进合成一步。

> [!question]- 有提交为什么切不出同名分支？
> `git branch` 看本地分支，`git branch -r` 看远程跟踪分支。`git fetch origin` 后若能看到 `origin/feat/show-line` 且本地还没有这个分支，可以用 `git switch --track origin/feat/show-line`。
>
> 如果同伴只推送了合并后的 `main`，你可以拿到合并结果，却未必能看到功能分支名。用 `git log --graph --oneline --decorate --all -15` 看提交关系。普通双亲合并保留两条历史，压缩合并可能只留下一条新提交。

## 日常开发与排查

### 先检查当前目录

接手已有项目时，先做下面几项检查。你需要知道现在在哪个仓库、哪个分支、有没有自己的未提交改动，再决定是否同步。

```bash
pwd
git rev-parse --show-toplevel
git status -sb
git remote -v
git branch -vv
git log -1 --oneline
```

`git rev-parse --show-toplevel` 输出仓库根目录。报 `not a git repository` 时，先核对目录。切到一个已有项目的正确目录通常就能解决，不要在不认识的位置反复初始化。

### 根据现象找命令

| 遇到的现象 | 第一步 | 读完结果再决定 |
| --- | --- | --- |
| 新文件没进提交 | `git status --short` | `??` 表示未跟踪，完全看不到就用 `git check-ignore -v 文件名` |
| 修改保存了，提交少一行 | `git diff` 和 `git diff --cached` | 看改动还在工作区，还是已选入下一次提交 |
| 找不到上次的版本 | `git log --oneline -- check.sh` | 用 `git show 提交号:check.sh` 读旧文件，不必先切分支 |
| 已推送，GitHub 页面看不到 | `git remote -v` 和 `git branch -vv` | 对照仓库地址、上游和网页选中的分支 |
| 推送提示 `non-fast-forward` | `git fetch origin` | 比较当前分支和对应上游，先理解别人的提交，避免强推覆盖 |
| 服务器代码还是旧版 | 在服务器的实际部署目录查 `git log -1 --oneline` 与 `git status -sb` | 取回过代码和更新工作区是两个动作。若提交与文件都对，查 [[01-课程与知识笔记/01-编程基础与开发工具/04-Linux/Linux#从端口找到进程\|监听进程]]、启动目录、构建产物及配置 |

### 为什么一次快进一次冲突

**只在本地练习**，且刚才已在 `feat/show-line` 提交了加行号的修改，可以在工作区干净时执行下面三条。已经完成 PR 并同步过主分支就跳过。

```bash
git switch main
git merge --ff-only feat/show-line
git show HEAD:check.sh
```

合并前先选**接收改动的分支**。如果 `main` 从分支分出去以后一直没动，Git 只要把 `main` 往前移到新提交，就能得到加行号的脚本。这个过程叫快进。

如果同伴同时改了 `main`，两边就可能各有新提交。`--ff-only` 会拒绝快进。**分叉本身不会产生文件冲突**。真正合并时，Git 会尝试合并两边的修改。改在不同文件、不同位置时，常常能自动完成。

> [!example]- 两个人都改了脚本第一行，怎么解决？
> 假设自己在功能分支上增加行号，同伴在主分支上增加忽略大小写。先确认工作区干净，再在功能分支上把更新后的 `main` 合进来。若 Git 提示冲突，先用 `git status` 找文件。打开 `check.sh` 可能看到下面的文字。
>
> ```text
> <<<<<<< HEAD
> grep -nF " ERROR " "$1"
> =======
> grep -iF " ERROR " "$1"
> >>>>>>> main
> ```
>
> 上半段来自当前分支，下半段来自正在合入的分支。这里希望同时显示行号并忽略大小写，就把这整段替换成 `grep -inF " ERROR " "$1"`，保留其余内容。去掉所有冲突标记后，分别用含 `ERROR` 和 `error` 的样例测试。确认行号和内容都对，再继续。
>
> ```bash
> git add check.sh
> git diff --cached
> git merge --continue
> ```
>
> 不准备继续这次合并时，用 `git merge --abort`。先保留需要的手工修改。如果当前进行的是变基，对应的是 `git rebase --continue` 或 `git rebase --abort`，按 `git status` 提示判断。

### 写到一半如何腾出工作区

你正在加一个筛选条件，突然要切换分支修 Bug。改动还不适合提交时，可以用 `stash` 临时收起。

```bash
git status --short
git stash push -u -m "暂存日志过滤条件"
git stash list
git status --short
```

确认收起的是预期文件后再切换。`-u` 包含未跟踪文件，默认仍不收被忽略的日志。处理完其他工作后，先切回原分支，核对 `git stash list` 里的编号。下面假设需要的是第 0 条。

```bash
git stash show -p 'stash@{0}'
git stash apply --index 'stash@{0}'
git status --short
```

`apply` 会保留那条暂存记录，`--index` 尝试恢复原先的已暂存状态。核对 `git diff` 和 `git diff --cached`，确认没有丢改动、确实不再需要那条记录，再考虑 `git stash drop 'stash@{0}'`。恢复发生冲突时先处理冲突。

### 要退回哪一层

| 真实意图 | 选什么操作 | 会影响哪里 |
| --- | --- | --- |
| 多选了一个文件，还想继续编辑 | `git restore --staged -- check.sh` | 取消对文件的暂存，工作区内容保留 |
| 放弃文件里还没暂存的改动 | 先看 `git diff -- check.sh`，确认后才用 `git restore --worktree -- check.sh` | 工作区被暂存区版本覆盖，没提交过的内容可能找不回来 |
| 只改最后一次尚未分享的提交说明 | 先确认暂存区为空，再用 `git commit --amend` | 最近提交被新提交替代，有暂存内容也会一起纳入 |
| 撤销已经共享的一次普通提交 | 工作区干净时用 `git revert 提交号` | 生成一条抵消原改动的新提交，原历史保留 |
| 分支误移，想找到以前的位置 | `git reflog`，再用 `git show 提交号` 核对 | 找到后用 `git branch rescue 提交号` 留住位置。只能找回尚有记录的对象 |

> [!warning]- 看到 reset 的三个选项，怎样判断风险？
> 假设要把自己的本地分支移回 A。`--soft` 只移动分支，`--mixed` 还重置暂存区，`--hard` 进一步覆盖已跟踪文件的工作区内容，挡住目标路径的未跟踪文件也可能丢失。只想取消暂存时，直接用上表第一行。
>
> ![从同一份工作状态出发，三种 reset 对分支、暂存区与工作区的影响](figures/P001/vG09-P001-reset.svg)

### 变基到底改写了什么

`merge` 把已有历史接起来。`rebase` 把当前分支独有的改动，依次放到另一个起点上重新提交。文件内容看起来可能一样，但父提交变了，提交编号也会变。

> [!example]- 只整理自己的未共享提交时再看
> 比如你的功能分支有两个本地提交，队友刚更新了主分支。先确认你在自己的功能分支上、工作区干净。执行 `git fetch origin` 后，可以用 `git rebase origin/main` 将本地改动依次重放到新主干上。下图用 A 表示新起点所在的分支，用 B 表示正在整理的分支。
>
> ![变基前后的分支位置与提交变化](figures/P001/vG09-P001-rebase.svg)
>
> 只想把自己最后三次普通提交中的前两次合成一次，可以在确认范围后用 `git rebase -i HEAD~3`。清单按从旧到新排列，第一条保留 `pick`，第二条改成 `squash`，第三条保留 `pick`。完成后检查提交图和测试结果。已经有别人基于这些提交开发时，优先保留共享历史。

## 下次打开项目时

先看 `git status -sb`。想更新代码，先取回上游进展，再看谁领先。想交付修改，先看 `git diff`，再选文件、检查 `git diff --cached`，最后提交。需要协作时，确认仓库和分支后再推送。

能回答下面三个问题，就能独立走完常用流程。

1. 修改了三行，只想提交其中两行，怎样确认 Git 最终会保存什么？
2. 推送功能分支以后，为什么在 GitHub 的 `main` 还看不到改动？
3. 另一台电脑已经 `fetch` 过，为什么运行脚本仍看不到行号？

> [!success]- 核对答案
> 第一题可以用 `git add -p` 按改动块选择，必要时拆分或编辑改动块，再看 `git diff --cached`。也可以像前面那样，先暂存两行，再写第三行。第二题检查选中的分支以及 PR 是否合并。第三题比较 `HEAD` 和 `origin/main`，确认本地已整合新提交，再检查运行目录与脚本内容。

> [!info]- 按命令查手册
>
> **项目与配置**　[config](https://git-scm.com/docs/git-config) · [clone](https://git-scm.com/docs/git-clone) · [gitignore](https://git-scm.com/docs/gitignore) · [check-ignore](https://git-scm.com/docs/git-check-ignore)
>
> **查看与提交**　[status](https://git-scm.com/docs/git-status) · [diff](https://git-scm.com/docs/git-diff) · [add](https://git-scm.com/docs/git-add) · [commit](https://git-scm.com/docs/git-commit) · [log](https://git-scm.com/docs/git-log) · [rm](https://git-scm.com/docs/git-rm)
>
> **分支与协作**　[switch](https://git-scm.com/docs/git-switch) · [checkout](https://git-scm.com/docs/git-checkout) · [remote](https://git-scm.com/docs/git-remote) · [push](https://git-scm.com/docs/git-push) · [fetch](https://git-scm.com/docs/git-fetch) · [pull](https://git-scm.com/docs/git-pull) · [merge](https://git-scm.com/docs/git-merge)
>
> **恢复与历史**　[restore](https://git-scm.com/docs/git-restore) · [stash](https://git-scm.com/docs/git-stash) · [reset](https://git-scm.com/docs/git-reset) · [rebase](https://git-scm.com/docs/git-rebase) · [gitrevisions](https://git-scm.com/docs/gitrevisions)
>
> **GitHub**　[入门](https://docs.github.com/zh/get-started/start-your-journey) · [上传已有项目](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github) · [登录方式](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/about-authentication-to-github) · [添加公钥](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/adding-a-new-ssh-key-to-your-github-account) · [敏感内容处理](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository)
>
> **编辑器和工具**　[VS Code](https://code.visualstudio.com/docs/sourcecontrol/overview) · [IntelliJ IDEA](https://www.jetbrains.com/help/idea/set-up-a-git-repository.html) · [Pro Git 中文版](https://git-scm.com/book/zh/v2)

[[01-课程与知识笔记/01-编程基础与开发工具/00-编程与工具导航|编程与工具导航]] · [[01-课程与知识笔记/02-后端开发与中间件/00-后端与计算机学习顺序|后端资料]] · [[00-学习路线与求职/02-后端与计算机基础/00-学习路线与进度|学习路线]]

