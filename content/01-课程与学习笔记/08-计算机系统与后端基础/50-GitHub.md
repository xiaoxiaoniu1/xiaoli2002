# 一、完成基础配置
在本地修改和上传到GitHub远程仓库可以理解为两部分:
```
本地 Git 仓库：负责记录你的代码版本
GitHub 远程仓库：负责在线保存、备份和协作
```

在本地修改完代码后：
```
修改文件 → 暂存 → 提交到本地仓库 → 推送到 GitHub
```

配置提交者姓名和邮箱
```bash
git config --global user.name "你的名字"
git config --global user.email "你的GitHub邮箱"
```

# 二、配置.gitignore

进入项目目录
```bash
touch .gitignore
```
.gitignore的作用是告诉git哪些文件只保留在本地，不加入版本管理，也不上传GitHub

基本写法
如果项目机构是
```
hello-agent/
├── .gitignore
├── .env
├── main.py
├── debug.log
├── __pycache__/
└── outputs/
```
.gitignore可以写成
```gitignore
.env
debug.log
__pycache__/
outputs/
```
含义是：

- `.env`：忽略名字叫 `.env` 的文件
- `debug.log`：忽略名字叫 `debug.log` 的文件
- `__pycache__/`：忽略名为 `__pycache__` 的目录
- `outputs/`：忽略名为 `outputs` 的目录

末尾的 `/` 表示这是一个**目录规则**。没有路径前缀的名称，通常可以匹配仓库中不同层级下的同名文件或目录。
## gitignore的特殊符号
### 1.#:注释
```gitignore
# Python 缓存__pycache__/
```
只是给人看的
### 2.* ：匹配任意字符的数量
```gitignore
*.log
```
表示忽略所有以 `.log` 结尾的文件，例如：

```
debug.logtrain.loglogs/error.log
```

但不会忽略：

```
log.txt
```

再例如：

```
.env.*
```

可以匹配：

```
.env.local
.env.dev
.env.production
```
### 3.！：取消前面的忽略规则
```gitignore
.env.env.*
!.env.example
```

解释如下：

```
.env
```

忽略真实的 `.env`：

```
.env
```

```
.env.*
```

忽略所有以 `.env.` 开头的文件：

```gitignore
.env.local
.env.dev
.env.example
```

但是：

```
!.env.example
```

表示把 `.env.example` 重新排除在忽略规则之外，也就是：

```
.env                 不上传
.env.local           不上传
.env.production      不上传
.env.example         可以上传
```

`.env.example` 通常只放变量名称和示例值：

```
LLM_API_KEY=your_api_key_here
LLM_BASE_URL=https://example.com
```

不能放真实密钥。

注意，规则顺序很重要：后面的匹配规则可以覆盖前面的规则。
### 4. `[cod]`：匹配括号中的任意一个字符

```
*.py[cod]
```

等价于同时忽略：

```
*.pyc
*.pyo
*.pyd
```

因为 `[cod]` 表示最后一位可以是：

```
cod
```

这些通常是 Python 运行过程中产生的编译缓存文件，不是你手写的源代码。

它**不会忽略 `.py` 源代码**。

### 5. `?`：匹配一个字符

例如：

```
temp?.txt
```

可以匹配：

```
temp1.txt
tempa.txt
```

不能匹配：

```
temp12.txt
```

因为 `?` 只代表一个字符。

### 6. `/`：指定目录关系

末尾有 `/`

```
venv/
```

表示忽略名为 `venv` 的目录。

可能匹配：

```
venv/src/
venv/tests/
venv/
```

开头有 `/`

```
/venv/
```

表示只忽略仓库根目录下的：

```
hello-agent/venv/
```

而不会忽略：

```
hello-agent/src/venv/
```

### 写具体路径

```
data/raw/
```

只忽略相对于 `.gitignore` 所在位置的：

```
data/raw/
```

不会直接忽略整个 `data/`。

Git 官方文档规定，开头或中间包含 `/` 的规则，会按照 `.gitignore` 所在目录的相对路径匹配；末尾的 `/` 则限制为目录。

---

### 7. `**`：匹配多层目录

例如：

```
**/cache/
```

表示忽略任意层级中的 `cache` 目录。

```
logs/**
```

表示忽略 `logs` 目录中的所有内容，包括任意深度的子目录。

你现在一般不需要频繁使用 `**`。
# 三、把本地项目初始化成 Git 仓库

## 1. 检查它是不是已经是 Git 仓库

运行：

```
git status
```

如果显示：

```
fatal: not a git repository
```

说明还没有初始化。

如果正常显示分支和文件状态，说明已经是 Git 仓库，不需要再次执行 `git init`。

## 2. 初始化仓库

```
git init
```

这会在项目目录中生成一个隐藏的 `.git` 文件夹：

```
my-project/├── .git/├── .gitignore├── main.py└── ...
```

`.git/` 保存提交历史、分支、暂存区、远程仓库配置等。不要手动修改，也不要删除。

## 3. 将主分支命名为 `main`

```
git branch -M main
```

其中：

- `git branch`：操作分支；
- `-M`：强制重命名；
- `main`：新的主分支名称。

---

# 四、检查并完成第一次提交

## 1. 查看当前文件状态

```
git status
```

你可能看到：

```
Untracked files:  .gitignore  README.md  main.py  requirements.txt  src/
```

注意检查列表里不应该出现：

```
.envAPI密钥文件虚拟环境目录大型模型文件个人隐私文件
```

## 2. 把文件加入暂存区

最简单的方式：

```
git add .
```

它表示将当前目录中所有未被忽略的修改加入暂存区。

不过更安全的方式是明确添加文件：

```
git add .gitignoregit add README.mdgit add requirements.txtgit add main.pygit add src/
```

GitHub 官方安全建议中也指出，涉及敏感信息时，应避免不检查就使用 `git add .`，并在提交前查看暂存内容。

## 3. 检查即将提交的内容

查看暂存状态：

```
git status
```

查看具体修改：

```
git diff --cached
```

`git diff --cached` 显示的基本就是下一次 `commit` 会记录的内容。

## 4. 创建第一次提交

```
git commit -m "Initial commit"
```

也可以写中文：

```
git commit -m "初始化项目"
```

提交可以理解为一次正式的版本快照。

查看提交记录：

```
git log --oneline
```

例如：

```
a1b2c3d 初始化项目
```

---

# 五、在 GitHub 创建一个空仓库

进入 GitHub：

```
右上角“+”→ New repository
```

填写：

- **Repository name**：仓库名称；
- **Description**：项目简介，可选；
- **Public**：所有人可见；
- **Private**：只有你和授权成员可见。

如果本地项目已经完成了 `git init` 和第一次提交，GitHub 创建仓库时不要勾选：

```
Add a README fileAdd .gitignoreChoose a license
```

也就是创建一个完全空的远程仓库，避免本地和 GitHub 各自产生不同的第一次提交，从而造成历史冲突。GitHub 官方针对“把现有本地项目上传到 GitHub”的流程也明确建议创建空仓库。

---

# 六、连接本地仓库和 GitHub 仓库

创建仓库后，GitHub 会给出仓库地址。

HTTPS 地址通常是：

```
https://github.com/你的用户名/仓库名.git
```

添加远程仓库：

```
git remote add origin https://github.com/你的用户名/仓库名.git
```

例如：

```
git remote add origin https://github.com/xiao/my-project.git
```

这里：

- `remote`：远程仓库；
- `add`：添加；
- `origin`：给远程仓库起的本地简称；
- 后面的地址：GitHub 仓库真实地址。

`origin` 不是 GitHub 的特殊仓库，只是约定俗成的远程仓库名称。

检查连接：

```
git remote -v
```

正常会看到：

```
origin  https://github.com/xiao/my-project.git (fetch)origin  https://github.com/xiao/my-project.git (push)
```

---

# 七、第一次上传到 GitHub

运行：

```
git push -u origin main
```

其中：

- `push`：把本地提交上传到远程；
- `origin`：上传到名为 `origin` 的远程仓库；
- `main`：上传本地 `main` 分支；
- `-u`：建立本地 `main` 与远程 `origin/main` 的跟踪关系。

建立跟踪关系之后，后续通常只需要：

```
git push
```

GitHub 官方文档中，推送命令的基本结构就是：

```
git push 远程仓库名 分支名
```

例如 `git push origin main`。

---

# 八、第一次推送时的登录验证

使用 HTTPS 地址推送时，GitHub 不再接受账号密码作为 Git 命令行认证密码。

通常有三种方式：

1. 浏览器授权；
2. Git Credential Manager；
3. Personal Access Token；
4. 也可以改用 SSH Key。

如果终端提示：

```
Username:Password:
```

`Username` 填 GitHub 用户名，但 `Password` 位置不能填写普通 GitHub 登录密码，需要使用 Personal Access Token。GitHub 也推荐优先使用更细粒度的 fine-grained token。

对于初学阶段，HTTPS 加浏览器授权或 Git Credential Manager 通常更直接；长期在服务器上工作时，SSH 更方便。

---

# 九、以后代码发生更改，应该怎么做

每次完成一个明确的小功能后，都可以执行一次：

```
git statusgit diffgit add 文件名git diff --cachedgit commit -m "说明本次修改"git push
```

例如你修改了 `main.py`：

```
git statusgit diff main.pygit add main.pygit diff --cachedgit commit -m "增加 DeepSeek API 调用功能"git push
```

完整的数据流是：

```
工作树  │ git add  ▼暂存区  │ git commit  ▼本地仓库  │ git push  ▼GitHub远程仓库
```

## 各命令的区别

### `git status`

查看：

- 修改了哪些文件；
- 新增了哪些文件；
- 哪些文件已进入暂存区；
- 当前位于哪个分支。

### `git diff`

查看工作树中尚未 `git add` 的修改：

```
git diff
```

### `git add`

选择哪些修改进入下一次提交：

```
git add main.py
```

或者添加全部修改：

```
git add .
```

### `git commit`

在本地创建一个版本：

```
git commit -m "修复接口调用错误"
```

### `git push`

把本地已经创建的提交上传到 GitHub：

```
git push
```

注意：**保存文件不等于提交，提交也不等于上传。**

```
Ctrl/Command + S：只保存到本地文件git commit：记录到本地 Git 历史git push：上传到 GitHub
```

---

# 十、多设备或多人协作时要先 `pull`

如果你可能在另一台电脑上改过代码，或者别人也在修改这个仓库，开始工作前先运行：

```
git pull
```

它会从 GitHub 获取远程更新，并尝试合并到当前分支。

更稳妥的日常流程：

```
git pullgit status# 修改代码git statusgit diffgit add 文件名git diff --cachedgit commit -m "修改说明"git push
```

不要在本地有大量未提交修改时随意执行 `git pull`，否则更容易遇到冲突。可以先提交，或者先使用 `git stash` 临时保存。

---

# 十一、大功能最好新建分支

小项目初期可以直接在 `main` 上学习，但稍大的功能建议新建分支：

```
git switch -c feature/deepseek-api
```

开发并提交：

```
git add .git commit -m "实现 DeepSeek API 接入"git push -u origin feature/deepseek-api
```

功能完成后，可以在 GitHub 上创建 Pull Request，再把它合并进 `main`。

回到主分支：

```
git switch maingit pull
```

一个常见的分支结构是：

```
main ├── feature/deepseek-api ├── feature/web-interface └── fix/request-timeout
```