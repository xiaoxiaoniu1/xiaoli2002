# Git 与 GitHub 工作流

[[01-课程与知识笔记/01-编程基础与开发工具/00-编程与工具导航|编程与工具导航]]

同一份代码在笔记本上已经能跑，推送之后，服务器拉下来的为什么还是旧版？顺着四个位置查一次，通常就能定位到落下的步骤。

```mermaid
flowchart LR
    W["工作区<br/>编辑器保存的文件"] -->|"git add"| I["暂存区<br/>下一次提交的内容"]
    I -->|"git commit"| H["本地分支<br/>HEAD 指向的提交"]
    H -->|"git push"| R["远端仓库<br/>对应分支"]
    R -->|"git fetch"| O["本地的 origin/main<br/>上次获知的远端位置"]
    O -->|"git merge --ff-only<br/>能快进时"| H
```

**提交前**用 `git diff --cached` 看即将记录的改动。**提交后**用 `git log -1 --oneline` 看本地最后一条提交。**推送后**核对远端地址和分支。**另一台机器**还要同步到该提交，已启动的旧进程也可能需要按部署流程重启。

[[#先检查当前目录|检查目录]] · [[#实验一 新项目与忽略规则|忽略规则]] · [[#实验二 一份文件的三个版本|暂存区]] · [[#实验三 两台机器如何同步|多端同步]] · [[#接入真实 GitHub 仓库|首次推送]] · [[#日常开发与排查|日常排查]]

## 先检查当前目录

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

下面三个实验在**同一个终端**顺序执行，使用 Git 2.28 或更高版本。所有远端操作都指向新建的本地练习仓库，无需 GitHub 账户。真实项目从后面的「接入真实 GitHub 仓库」开始看。

## 实验一 新项目与忽略规则

### 建一个本地远端和一份工作副本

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

`remote.git` 是裸仓库，只保存版本历史和引用，扮演远端角色。`laptop` 有可编辑的工作区。`--local` 把提交者信息限制在练习仓库中。真实项目用自己愿意出现在提交历史中的名字与邮箱。Git 的提交者信息和 GitHub 的登录认证分别决定“这条提交署谁的名”和“谁有权推送”。

### 先写规则，再观察候选文件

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

### 做第一次提交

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

## 实验二 一份文件的三个版本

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

预期短状态为 `MM main.py`。左边一列比较暂存区与最近提交，右边一列比较工作区与暂存区。此时三个位置同时存在三个版本。

| 查询 | 左侧基准 | 右侧内容 | 关键差异 |
| --- | --- | --- | --- |
| `git diff` | 暂存区 | 工作区 | 2 → 3 |
| `git diff --cached` | HEAD | 暂存区 | 1 → 2 |
| `git diff HEAD` | HEAD | 工作区 | 1 → 3 |

现在直接运行普通的 `git commit -m ...`，这份文件进入提交的会是 **version 2**。`git add` 在执行时把当时选定的文件内容写进索引。随后保存 version 3，只更新了工作区。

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

## 实验三 两台机器如何同步

### 模拟服务器推送了下一版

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

### 看懂左右计数再做决定

下面假设当前分支确实应与 `origin/main` 比较，并且刚刚获取过远端信息。

| 本地独有 | 远端独有 | 判断与下一步 |
| --- | --- | --- |
| 0 | 0 | 两边提交一致。若运行结果仍旧，检查未提交修改、启动目录和进程 |
| 0 | 1 或更多 | 本地落后。检查工作区与远端差异后可以快进 |
| 1 或更多 | 0 | 本地领先。审查待推送提交，确认有权写入该分支 |
| 1 或更多 | 1 或更多 | 已分叉。先读两边提交，再按协作约定合并或整理自己的未共享提交 |

分叉时先看 `git log --oneline --graph --left-right HEAD...origin/main`。如果团队使用合并，解决冲突后的代码要重新运行测试，再把已解决文件加入暂存区并完成合并。若不确定如何取舍，在干净工作区开始的普通合并可以用 `git merge --abort` 退出。推送被拒绝时不要用强制推送掩盖别人新增的提交。

[git fetch](https://git-scm.com/docs/git-fetch)、[git merge](https://git-scm.com/docs/git-merge) 和 [git pull](https://git-scm.com/docs/git-pull) 分别说明了获取、整合和两者连用的行为。

### 在独立分支开发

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

## 日常开发与排查

| 症状 | 先查 | 常见原因 |
| --- | --- | --- |
| 修改过文件，`git diff` 却为空 | `git status --short`、`git diff --cached` | 已经暂存，或者是尚未跟踪的新文件 |
| 加了忽略规则，文件仍出现在变更里 | `git ls-files -- 路径` | 文件已被跟踪 |
| 新文件完全没出现 | `git check-ignore -v 路径` | 被某级规则排除 |
| 本地有提交，GitHub 页面上没变化 | `git branch -vv`、`git remote -v` | 未推送，推到了另一分支或另一远端 |
| `non-fast-forward` | `git fetch origin` 后比较两边提交 | 目标分支上有当前本地历史不包含的提交 |
| 上传后服务器仍然跑旧版 | 两端分别看 `git rev-parse HEAD`、`pwd`、`git status --short` | 服务器未更新，启动了其他工作副本，或进程仍加载旧代码 |

**复习时只留一个问题。** 两台机器的 HEAD 相同，能否断定运行结果相同？不能。它们仍可能有不同的工作区改动、被忽略的配置、依赖版本、数据和进程状态。先比较提交，再比较环境，最后看实际运行的程序。


