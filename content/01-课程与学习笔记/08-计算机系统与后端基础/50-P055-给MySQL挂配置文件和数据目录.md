# P055 给MySQL挂配置文件和数据目录

- **原片标题**：14-使用Docker-数据卷挂载案例2
- **原片来源**：[黑马微服务 Docker 教程 P55（BV1LQ4y127n4）](https://www.bilibili.com/video/BV1LQ4y127n4/?p=55)
- **视频时长**：00:15:08（908 秒）
- **字幕来源**：无 CC 字幕（原声核听+原片帧核验）
- **生成日期**：2026-12-29
- **资源目录**：`figures/P055/`
- **课程导航**：[课程目录](课程目录.md) ｜ 上一讲：[P054 把网页卷挂到Nginx](P054-把网页卷挂到Nginx.md) ｜ 下一讲：[P056 镜像分层与构建复用](P056-镜像分层与构建复用.md)

## 本讲要解决什么问题

上一讲通过命名数据卷挂载 Nginx，虽然免去了手动管理宿主机目录的麻烦，但数据都藏在 `/var/lib/docker/volumes/<卷名>/_data` 这一深层路径下，每次修改配置都要先 `inspect` 再切路径，且命名卷无法精确挂载单个配置文件。

面对 MySQL 这类强有状态中间件，我们既要确保表数据落盘在清晰可控的宿主机目录里、删除重建容器不丢库，又要能按需注入自定义配置文件（例如统一字符集为 `utf8mb4`）。本讲通过 **宿主机目录与文件直接挂载（Bind Mount）** 完整跑通 MySQL 5.7 容器部署，拆解查阅 Docker Hub 官方文档组装多行 `docker run` 命令的标准方法，并在文末彻底厘清“命名卷挂载”与“宿主机目录绑定挂载”的底层差异与选型准则。

## 宿主机目录与文件直接挂载的语法规则

与命名数据卷共用同一个 `-v` 参数，Docker 靠**冒号左侧是否以 `/` 或 `./` 开头**来区分两种挂载类型：

```bash
# 1. 宿主机目录直接挂载到容器目录
-v <宿主机目录绝对路径>:<容器内目录绝对路径>

# 2. 宿主机单个文件直接挂载到容器文件
-v <宿主机文件绝对路径>:<容器内文件绝对路径>
```

只要冒号左侧写的是路径（如 `/opt/mysql/data`）而非纯卷名（如 `html`），Docker 就不会去 `/var/lib/docker/volumes/` 下建卷，而是直接把宿主机上指定的目录或单个文件映射到容器内部。

![](figures/P055/01-宿主机目录与文件直接挂载任务说明.png)
[00:00:05–00:02:40](https://www.bilibili.com/video/BV1LQ4y127n4/?p=55&t=5) — 读图提示：先看上方两条 `-v` 绑定挂载语法（支持目录到目录、文件到文件），再通读下方 1–4 步任务清单：离线加载镜像、建宿主机目录、放自定义配置、查 Docker Hub 组装启动命令。

> [!note] 关于演示路径的工程说明
> 课堂演示在 CentOS 虚拟机中为了图省事，将 `mysql/data` 与 `mysql/conf/hmy.cnf` 临时建在了根级 `tmp` 目录下（见原片各张终端与编辑截图）。在真实服务器与生产环境中，**切勿将数据库目录存放在系统临时目录中**，以免系统重启或临时目录清理策略自动抹除数据文件。下文实操命令统一使用持久化目录 `/opt/mysql` 演示完全一致的挂载机制；若对照课堂截图复刻，只需将路径前缀替换为对应目录即可。

## 案例二实战：部署并挂载 MySQL 5.7 容器

### 1. 加载离线镜像并准备宿主机目录与配置文件

课堂首先将课前提供的镜像包 `mysql.tar` 上传到虚拟机，通过 `docker load` 导入本地镜像仓库，并核对镜像名称与版本标签：

```bash
docker load -i mysql.tar
docker images
```

加载完成后，终端逐层打印 `Loading layer ...` 并提示 `Loaded image: mysql:5.7.25`。`docker images` 确认仓库中已出现 `mysql`，标签 `TAG` 为 `5.7.25`，镜像体积 `372MB`。**注意后续 `docker run` 必须显式写明 `mysql:5.7.25`**；如果省略标签直接写 `mysql`，Docker 会默认拉取 `mysql:latest`，导致与本地离线包不匹配。

![](figures/P055/02-加载MySQL离线镜像并核对版本标签.png)
[00:02:45–00:04:05](https://www.bilibili.com/video/BV1LQ4y127n4/?p=55&t=165) — 读图提示：确认 `Loaded image: mysql:5.7.25` 与下方表格中 `REPOSITORY=mysql`、`TAG=5.7.25` 一致，后续启动命令必须精确指定该标签。

接着在宿主机创建数据目录与配置目录，并将课前准备好的自定义配置文件 `hmy.cnf` 上传到 `conf` 目录下：

```bash
mkdir -p /opt/mysql/data
mkdir -p /opt/mysql/conf
# 将 hmy.cnf 上传至 /opt/mysql/conf/hmy.cnf 后核对文件存在
ls -lh /opt/mysql/conf/
```

### 2. 查阅 Docker Hub 确定环境变量、配置路径与数据目录

面对不熟悉的官方镜像，死记参数既不现实也容易出错。课堂示范了最规范的查证路径——直接打开 Docker Hub 的 `mysql` 官方镜像页面（`hub.docker.com/_/mysql`），逐项抽取启动容器所需的关键契约：

1. **设置 root 密码（`-e` 参数）**：官方文档给出的最小启动模板为 `docker run --name some-mysql -e MYSQL_ROOT_PASSWORD=my-secret-pw -d mysql:tag`。其中 `-e` 用于向容器注入环境变量，MySQL 官方入口脚本启动时会读取 `MYSQL_ROOT_PASSWORD` 来初始化 `root` 账号密码（课堂设为 `123`）。
2. **自定义配置文件挂载点（增量合并而非整文件覆盖）**：官方文档指出，MySQL 容器默认主配置位于 `/etc/mysql/my.cnf`，且该主文件内部通过 `!includedir` 自动扫描 `/etc/mysql/conf.d/` 与 `/etc/mysql/mysql.conf.d/` 两个扩展目录。因此**不需要也不应该用简短的自定义文件去覆盖整个 `/etc/mysql/my.cnf`**——只需要把宿主机的 `hmy.cnf` 挂载到 `/etc/mysql/conf.d/hmy.cnf`，MySQL 启动时便会混合加载默认配置与 `hmy.cnf`，并且后者同名配置项拥有更高优先级。

![](figures/P055/03-DockerHub查阅MySQL自定义配置目录.png)
[00:09:48–00:11:10](https://www.bilibili.com/video/BV1LQ4y127n4/?p=55&t=588) — 读图提示：重点阅读页面底部“使用自定义的MySQL配置文件”一段，理解 `/etc/mysql/my.cnf` 通过 `!includedir` 加载 `/etc/mysql/conf.d/` 的混合生效机制。

3. **数据持久化存储目录**：继续向下翻阅 Docker Hub 文档中的“数据存储位置”章节，明确写明 MySQL 容器内的数据目录为 `/var/lib/mysql`，只需将宿主机空目录绑定挂载到 `/var/lib/mysql` 即可实现数据落盘。

> [!note] 延伸解释：MySQL 容器的第三类高频挂载——初始化 SQL 脚本
> 除课堂重点演示的**数据目录**（`/var/lib/mysql`）与**自定义配置**（`/etc/mysql/conf.d/`）外，Docker Hub 同页文档还提供了第三处实用挂载点：`/docker-entrypoint-initdb.d`。
> 当宿主机数据目录首次为空、MySQL 触发初始化流程时，入口脚本会自动按文件名顺序执行挂载到 `/docker-entrypoint-initdb.d/` 下的 `.sh`、`.sql` 与 `.sql.gz` 文件，常用于自动建库、建表与导入测试数据。需注意该目录**仅在数据目录为空的首次初始化时触发**；一旦 `/var/lib/mysql` 中已有数据文件，重启或重建容器挂载旧数据目录时不会重复执行初始化脚本。

### 3. 组装多行 `docker run` 命令并验证数据落盘

由于 MySQL 启动参数多达七八项，直接拼成一行极难阅读和排错。课堂推荐先在文本编辑器里用反斜杠 `\` 分行编写，核对无误后再整体粘贴到终端执行：

```bash
docker run \
  --name mysql \
  -e MYSQL_ROOT_PASSWORD=123 \
  -p 3306:3306 \
  -v /opt/mysql/conf/hmy.cnf:/etc/mysql/conf.d/hmy.cnf \
  -v /opt/mysql/data:/var/lib/mysql \
  -d \
  mysql:5.7.25
```

逐行核对各参数职责：

- `--name mysql`：指定容器名称，便于后续 `docker logs mysql`、`docker stop mysql` 等运维操作。
- `-e MYSQL_ROOT_PASSWORD=123`：通过环境变量设置 MySQL `root` 登录密码。
- `-p 3306:3306`：将宿主机 3306 端口映射到容器内 MySQL 默认监听端口 3306。
- `-v /opt/mysql/conf/hmy.cnf:/etc/mysql/conf.d/hmy.cnf`：单文件绑定挂载，将自定义配置注入扩展配置目录，与镜像默认配置合并生效。
- `-v /opt/mysql/data:/var/lib/mysql`：目录绑定挂载，将数据库表空间、系统库与日志全部持久化到宿主机目录。
- `-d`：后台守护模式运行容器。
- `mysql:5.7.25`：精确指定刚刚 `docker load` 进来的镜像及标签。

![](figures/P055/04-组装MySQL多行挂载启动命令.png)
[00:11:15–00:12:00](https://www.bilibili.com/video/BV1LQ4y127n4/?p=55&t=675) — 读图提示：左侧为 Docker Hub 数据存储目录 `/var/lib/mysql` 说明，右侧 EditPlus 展示了完整的 8 行 `docker run` 命令；注意每一行末尾反斜杠 `\` 后不能多敲空格，否则 Shell 会把命令提前截断。

执行命令后，用 `docker ps` 核查容器状态，再刷新宿主机数据目录并尝试通过数据库客户端连接：

```bash
docker ps
ls -lh /opt/mysql/data
```

从终端与文件管理面板可以看到两项明确成功信号：第一，`docker ps` 显示 `mysql` 容器基于 `mysql:5.7.25` 运行正常（`Up 5 seconds`），端口暴露为 `0.0.0.0:3306->3306/tcp`；第二，原本空无一物的宿主机数据目录内，已经被 MySQL 初始化进程自动写入了 `performance_schema`、`sys` 系统库目录，以及 `auto.cnf`、`ibdata1`（76 MB）、`ib_logfile0`、`ib_logfile1`、`ibtmp1` 和一系列 `.pem` 证书文件，文件属主为容器内 `mysql` 用户对应的 UID/GID `999/999`。随后使用数据库图形客户端（输入宿主机 IP、端口 `3306`、用户 `root`、密码 `123`）测试连接一次通过。

![](figures/P055/05-容器启动与宿主机数据目录自动初始化.png)
[00:12:01–00:12:35](https://www.bilibili.com/video/BV1LQ4y127n4/?p=55&t=721) — 读图提示：上方 `docker ps` 证实 `mysql`、`mn`（Nginx）、`mr`（Redis）三个容器并存运行；下方文件列表展示宿主机数据目录内已落盘完整的 InnoDB 表空间与证书文件。

## 深度对比：命名数据卷 vs 宿主机目录绑定挂载

连续跑完 P54 的 Nginx 案例与本讲的 MySQL 案例后，课堂用一张架构对照图把两种 `-v` 挂载方式的底层路径和工程取舍放到了同一视角下对比。

![](figures/P055/06-数据卷挂载与宿主机目录挂载架构对比.png)
[00:12:36–00:14:10](https://www.bilibili.com/video/BV1LQ4y127n4/?p=55&t=756) — 读图提示：橙色虚线表示命名卷挂载（经由 `Volumes` 虚拟层间接映射到 `/var/lib/docker/volumes/html`），绿色虚线表示目录绑定挂载（容器路径跳过 `Volumes` 层，直连宿主机自定义目录）。

结合课堂总结与底层文件挂载语义，两种方式的核心差异可以压缩进下面这张决策对照表：

| 对比维度 | 命名数据卷挂载（Named Volume） | 宿主机目录/文件绑定挂载（Bind Mount） |
| :--- | :--- | :--- |
| **`-v` 写法识别** | `-v 卷名:容器目录`（左侧不带 `/` 或 `./`） | `-v 宿主机绝对或相对路径:容器路径`（左侧带 `/` 或 `./`） |
| **宿主机落盘位置** | 统一由 Docker 托管在 `/var/lib/docker/volumes/<卷名>/_data` | 由用户任意指定（如 `/opt/mysql/data`） |
| **目录自动创建** | 卷不存在时 Docker 自动创建，无需人工建目录 | 若宿主机路径不存在，Docker 默认按目录自动创建（挂单文件时若宿主机文件缺失会误建同名空目录导致报错） |
| **单文件挂载支持** | 不支持（只能挂载目录） | **支持**（如挂单个 `hmy.cnf` 或 `nginx.conf`） |
| **空源挂载非空容器目录** | **自动回填**：将镜像内原有文件复制到空卷中 | **直接覆盖遮蔽**：宿主机空目录会盖住容器原有文件，不回填 |
| **耦合度与日常维护** | 耦合度低、自动化高；缺点是宿主机目录较深，手工查找不便 | 目录直观易找、便于备份与编辑；缺点是耦合度高，需人工维护目录与权限 |
| **删容器后的数据归属** | `docker rm -f` 不删卷，需 `docker volume rm/prune` 清理 | `docker rm -f` 绝不触碰宿主机目录，完全由宿主机文件权限与用户管理 |

> [!important] 为什么 MySQL 空数据目录绑定挂载却“自动长出”了文件？
> 读到这里你可能产生一个非常敏锐的疑问：“刚说完绑定挂载不会把镜像里的文件回填到空宿主机目录，那为什么把空的 `/opt/mysql/data` 挂到 `/var/lib/mysql` 后，里面一下子冒出了 `ibdata1` 等几十兆文件？”
>
> 原因在于**生成机制完全不同**：
> - P54 的 Nginx 镜像在打包时就已经把静态文件 `index.html` 写死在镜像层的 `/usr/share/nginx/html` 里，命名卷靠 **Docker 存储引擎的挂载回填机制**把它拷出来；换成空的绑定挂载就会把静态文件盖死。
> - 而 MySQL 镜像的 `/var/lib/mysql` 原本就是空的，你在宿主机看到的文件是容器启动后由 **`docker-entrypoint.sh` 入口脚本检测目录为空、主动调用 `mysqld --initialize` 动态运行生成的**！因为 `/var/lib/mysql` 已经绑定到了宿主机 `/opt/mysql/data`，进程写出的初始化数据自然实时落盘到了宿主机。分清“Docker 引擎回填镜像静态文件”与“应用启动脚本动态初始化空目录”，才能真正吃透 Docker 存储挂载。

> [!warning] 单文件绑定挂载的两大经典报错
> 1. **宿主机文件尚未创建就启动容器**：如果执行 `-v /opt/mysql/conf/hmy.cnf:/etc/mysql/conf.d/hmy.cnf` 之前忘了上传 `hmy.cnf`，Docker 无法判断左侧路径是文件还是目录，会默认在宿主机自动新建一个**名为 `hmy.cnf` 的空文件夹**，进而导致容器启动报错或配置无法读取。挂载单文件前必须先确保宿主机上该文件真实存在。
> 2. **宿主机编辑器原子保存导致 inode 变化**：部分编辑器（如 `vim` 默认设置）修改单文件挂载目标时采用“写临时文件再重命名替换”的原子保存策略，会改变宿主机文件的 inode 编号，而容器内仍绑定在旧 inode 上，导致宿主机改完容器里却看不到更新。对需要频繁热编辑的配置，推荐直接挂载整个配置目录（如 `-v /opt/mysql/conf:/etc/mysql/conf.d`），或在单文件修改后重启容器加载。

## 本讲核心速记

- **三类挂载全齐备**：命名卷 `-v 卷名:容器目录`、绑定目录 `-v 宿主机目录:容器目录`、绑定单文件 `-v 宿主机文件:容器文件`。
- **MySQL 落地要点**：离线加载后核对镜像标签（`mysql:5.7.25`）；通过 `-e MYSQL_ROOT_PASSWORD` 设密；配置挂到 `/etc/mysql/conf.d/` 做增量合并；数据目录挂到 `/var/lib/mysql` 实现持久化落盘。
- **选型口诀**：数据无需频繁手改、且希望保留镜像初始内容时优先**命名数据卷**；配置文件、日志或需要明确落盘位置与备份路径的数据目录优先**宿主机目录绑定挂载**。

## 自测

1. 某同学在宿主机上刚新建了一个空目录 `/opt/mysql/conf`（**里面尚未放入 `hmy.cnf`**），就直接执行 `docker run --name mysql -e MYSQL_ROOT_PASSWORD=123 -p 3306:3306 -v /opt/mysql/conf/hmy.cnf:/etc/mysql/conf.d/hmy.cnf -v /opt/mysql/data:/var/lib/mysql -d mysql:5.7.25`。宿主机 `/opt/mysql/conf/hmy.cnf` 会变成什么类型？为什么？
2. 另一位同学把自定义配置文件错误地直接挂载到了主配置路径 `-v /opt/mysql/conf/hmy.cnf:/etc/mysql/my.cnf`，而他的 `hmy.cnf` 中只写了两行字符集配置。这与挂载到 `/etc/mysql/conf.d/hmy.cnf` 有什么本质风险差异？

## 参考解答

1. **`/opt/mysql/conf/hmy.cnf` 会被 Docker 自动创建成一个空目录（文件夹），而非普通文件。** 当绑定挂载的宿主机源路径不存在时，Docker 默认调用类似 `mkdir` 的逻辑自动创建目录。常见排错误区是直接往里拷内容或反复重启容器，正确修复方式是先 `docker rm -f mysql`，再用 `rmdir /opt/mysql/conf/hmy.cnf` 删除误建的空目录，把真正的 `hmy.cnf` 文件放就位后再重新 `docker run`。
2. **直接挂到 `/etc/mysql/my.cnf` 会彻底覆盖镜像原有的完整主配置文件**，导致原本写在主配置里的关键基础项（如 `datadir`、`socket`、`pid-file` 或 `!includedir` 引入指令）全部丢失，极易引发 MySQL 启动失败或行为异常。挂载到 `/etc/mysql/conf.d/hmy.cnf` 则是利用主配置的 `!includedir` 机制做**增量合并与局部覆盖**，既保留官方镜像的全部默认健壮配置，又只改写你需要定制的少数参数。
