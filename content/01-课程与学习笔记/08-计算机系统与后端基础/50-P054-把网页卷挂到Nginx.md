# P054 把网页卷挂到Nginx

- **原片标题**：13-使用Docker-数据卷挂载案例1
- **原片来源**：[黑马微服务 Docker 教程 P54（BV1LQ4y127n4）](https://www.bilibili.com/video/BV1LQ4y127n4/?p=54)
- **视频时长**：00:10:05（605 秒）
- **字幕来源**：无 CC 字幕（原声核听+原片帧核验）
- **生成日期**：2026-12-29
- **资源目录**：`figures/P054/`
- **课程导航**：[课程目录](课程目录.md) ｜ 上一讲：[P053 数据卷命令与数据归属](P053-数据卷命令与数据归属.md) ｜ 下一讲：[P055 给MySQL挂配置文件和数据目录](P055-给MySQL挂配置文件和数据目录.md)

## 本讲要解决什么问题

上一讲已经在宿主机上建好了名为 `html` 的空数据卷，但它和 Nginx 容器之间还没有任何关联。本讲进入第一个落地案例：**启动一个 Nginx 容器 `mn`，把数据卷 `html` 挂载到容器内默认的静态网页目录，在宿主机上直接用现代化编辑器修改 `index.html`，并在浏览器中实时验证页面生效。**

在走通操作的同时，本讲还会通过两次对照实验揭示命名数据卷的两个核心机制：其一，当**空的命名卷**挂载到**非空的容器目录**时，镜像里的默认文件会自动回填到宿主机；其二，即便提前不执行 `docker volume create`，直接用 `-v` 指定一个尚不存在的卷名，Docker 也会自动完成创建与挂载。

## 用 `-v` 参数挂载命名数据卷的语法

在 `docker run` 创建并启动容器时，通过 `-v` 参数声明数据卷与容器内部目录的绑定关系，基本格式为：

```bash
-v <volumeName>:<targetContainerPath>
```

冒号左侧是**命名数据卷名称**（例如 `html`），冒号右侧是**容器内部的绝对路径**（例如 Nginx 的静态资源根目录 `/usr/share/nginx/html`）。如果一个容器需要挂载多个目录（如同时挂载配置目录与日志目录），在一条 `docker run` 命令中重复写多个 `-v` 参数即可。

![](figures/P054/01-v参数挂载数据卷语法说明.png)
[00:00:05–00:01:00](https://www.bilibili.com/video/BV1LQ4y127n4/?p=54&t=5) — 读图提示：重点理解 `-v html:/root/html` 中冒号两侧的“卷名 : 容器内目录”映射语义；注意原片 PPT 中右侧注释把 `/root/html` 漏写了一个 `l` 且末尾 `nginx \` 多了一枚续行反斜杠，实操以终端正确命令为准。

> [!note] 容器内部目录从哪里查？
> 初学者常问：“我怎么知道 Nginx 的网页文件放在 `/usr/share/nginx/html` 而不是别的目录？”标准做法是查阅 **Docker Hub** 上对应官方镜像的文档页（例如 `hub.docker.com/_/nginx`）。官方镜像文档会明确列出该软件的静态资源路径、配置文件路径与数据目录，切忌凭经验瞎猜。

## 案例一实战：挂载 `html` 卷并在线修改 Nginx 首页

课堂需求分为四步：创建容器并挂载 `html` 卷 -> 定位宿主机 `_data` 目录 -> 在宿主机修改 `index.html` -> 浏览器刷新验证。下面结合实操截图还原每一步的状态变化。

### 1. 创建并启动挂载了 `html` 卷的 Nginx 容器

先确认上一讲创建的 `html` 卷目录当前为空（`ll /var/lib/docker/volumes/html/` 仅能看到空目录 `_data`），并通过 `docker ps -a` 确认当前宿主机仅运行着一个 `redis` 容器 `mr`。随后执行 `docker run` 启动名为 `mn` 的 Nginx 容器，映射宿主机 `80` 端口到容器 `80` 端口，并将 `html` 卷挂载到 `/usr/share/nginx/html`：

```bash
docker run --name mn -p 80:80 -v html:/usr/share/nginx/html -d nginx
docker ps
```

命令执行后返回一个 64 位容器 ID（原片输出为 `be75aeb9b1385f4ca5823af2f330be9dee691113c6741962037bd83486d800cb`），`docker ps` 可见 `mn` 状态为 `Up`，端口映射为 `0.0.0.0:80->80/tcp`。

![](figures/P054/02-启动Nginx容器并挂载html卷.png)
[00:01:54–00:03:20](https://www.bilibili.com/video/BV1LQ4y127n4/?p=54&t=114) — 读图提示：对比终端顶部 `ll /var/lib/docker/volumes/html/` 与底部 `docker run --name mn -p 80:80 -v html:/usr/share/nginx/html -d nginx`，确认端口映射与挂载目标路径均与实操一致。

### 2. 查看挂载点并观察“命名卷自动回填”现象

容器运行后，需要找到 `html` 卷在宿主机上的落盘目录。课堂在终端直接输入了 `docker inspect html`（等价于 `docker volume inspect html`；当宿主机上没有同名的容器或镜像时，`docker inspect` 会自动回退查找同名卷，但工程中更推荐写全 `docker volume inspect html` 避免歧义）：

```bash
docker volume inspect html
cd /var/lib/docker/volumes/html/_data
ls
```

此时进入 `/var/lib/docker/volumes/html/_data` 执行 `ls`，终端立刻输出了两个原本并不存在于宿主机上的文件：

```text
50x.html  index.html
```

![](figures/P054/03-查看挂载点与镜像文件自动回填.png)
[00:03:30–00:04:15](https://www.bilibili.com/video/BV1LQ4y127n4/?p=54&t=210) — 读图提示：聚焦终端底部最后两行，启动容器前 `_data` 是空目录，挂载启动后 `ls` 已经自动出现了 `50x.html` 与 `index.html`。

> [!important] 核心机制：命名卷的“空卷自动回填”规则
> 当你使用**命名数据卷**（`-v html:/usr/share/nginx/html`）且该卷首次挂载、内容为空时，Docker 会在挂载瞬间自动把**镜像内目标目录中已有的文件与权限**（此处即 Nginx 镜像自带的 `index.html` 和 `50x.html`）反向拷贝回填到宿主机的 `/var/lib/docker/volumes/html/_data` 中。
>
> 请务必记住这一行为边界：下一讲 [P055 给MySQL挂配置文件和数据目录](P055-给MySQL挂配置文件和数据目录.md) 会引入**宿主机目录直接绑定挂载（bind mount）**，绑定挂载**不会**自动回填镜像里的文件——如果用一个空的宿主机目录直接挂到 `/usr/share/nginx/html`，反而会把容器里原本的 `index.html` 完全遮盖掉，导致访问 Nginx 报 403/404。

### 3. 在宿主机用 VS Code 修改 `index.html` 并验证热生效

数据卷挂载成功后，就不再需要进入容器内部敲 `vi` 了。课堂直接通过 FinalShell 的 SFTP 文件管理窗打开 `/var/lib/docker/volumes/html/_data/index.html`，在本地 VS Code 中做了两处关键修改：

1. 将 `<body>` 中的 `<h1>Welcome to nginx!</h1>` 改为中文标题 `<h1>风里雨里，我在传智教育等你!</h1>`。
2. 在 `<head>` 内部显式补上一行 `<meta charset="UTF-8">`。

为什么必须补写 `<meta charset="UTF-8">`？因为 Nginx 镜像自带的默认 `index.html` 全是纯英文 ASCII 字符，原文件头里并没有声明字符编码。直接写入中文后，浏览器按默认编码解析会出现乱码；补上 UTF-8 声明并保存，FinalShell 会把修改后的文件自动同步回宿主机 `_data` 目录。

![](figures/P054/04-宿主机编辑index并声明UTF8编码.png)
[00:04:30–00:05:50](https://www.bilibili.com/video/BV1LQ4y127n4/?p=54&t=270) — 读图提示：重点核对第 4 行新增的 `<meta charset="UTF-8">` 与第 15 行替换后的中文 `<h1>` 标题，保存即通过卷映射直接反映到容器内。

回到宿主机终端用 `cat index.html` 确认文件内容已更新，随后打开浏览器访问虚拟机 IP（原片环境为 `http://192.168.150.101`）。**无需重启 Nginx 容器**，刷新页面即可看到中文标题清晰渲染出来。

![](figures/P054/05-浏览器验证挂载修改实时生效.png)
[00:05:55–00:06:18](https://www.bilibili.com/video/BV1LQ4y127n4/?p=54&t=355) — 读图提示：浏览器地址栏访问宿主机 80 端口，页面立刻展示“风里雨里，我在传智教育等你!”，验证了宿主机编辑到容器服务的实时双向同步。

## 实验验证：不预先建卷直接 `-v` 会发生什么？

刚才的流程中，我们是先在上一讲跑过 `docker volume create html`，再执行 `docker run -v html:...`。如果目标命名卷根本不存在，直接运行 `docker run` 会报错吗？课堂用一组干净的破坏性实验给出了直接答案：

```bash
# 1. 强制删除正在运行的 mn 容器（此时 html 卷仍被保留，解除占用）
docker rm -f mn

# 2. 清理掉不再被容器引用的 html 卷（输入 y 确认）
docker volume prune
docker volume ls

# 3. 在 html 卷完全不存在的前提下，直接启动 Nginx 容器并指定 -v html:...
docker run --name mn -p 80:80 -v html:/usr/share/nginx/html -d nginx

# 4. 核对数据卷列表
docker volume ls
```

观察终端与浏览器两处状态变化：

- 第 2 步 `docker volume prune` 顺利删除了刚解绑的 `html` 卷（回收空间 `1.152kB`，即刚才修改过的两个 HTML 文件体积），`docker volume ls` 中只剩 `redis` 容器占用的匿名卷 `e13b20b1...`。
- 第 3 步直接执行 `docker run` 并**没有报错**，而是正常返回了新容器 ID（`9bdb1ec6...`）。第 4 步执行 `docker volume ls`，可以看到名称为 `html` 的数据卷已经重新出现在列表中！
- 此时刷新浏览器，页面恢复成了英文默认欢迎页 `Welcome to nginx!`——因为旧的 `html` 卷连同中文修改记录已经被 `prune` 销毁，新创建的空 `html` 卷在挂载时再次触发了自动回填，从 Nginx 镜像中复制出了崭新的默认 `index.html`。

![](figures/P054/06-卷不存在时docker-run自动创建验证.png)
[00:06:45–00:08:15](https://www.bilibili.com/video/BV1LQ4y127n4/?p=54&t=405) — 读图提示：自上而下串联四步结果——`prune` 删除 `html` -> `ls` 确认消失 -> 直接 `docker run -v html:...` -> 再次 `ls` 出现新 `html` 卷，且下方文件窗已重新回填出 `50x.html` 与 `index.html`。

> [!warning] 避坑指南：手滑打错卷名不会报错，而是默默新建一个空卷
> Docker 的“卷不存在则自动创建”机制虽然省去了手敲 `docker volume create` 的步骤，但也埋下了一个高频排障陷阱：如果你原本把网页改在了 `html` 卷里，重建容器时不小心把 `-v html:/usr/share/nginx/html` 拼成了 `-v htm1:/usr/share/nginx/html`，Docker **不会提示卷不存在**，而是静默创建一个名为 `htm1` 的新卷并回填默认网页。遇到“改好的数据突然还原”时，第一时间执行 `docker volume ls` 核对卷名拼写。

## 本讲核心速记

- **挂载语法**：`-v volumeName:targetContainerPath`，冒号左为命名卷名、右为容器内绝对路径。
- **两条自动化机制**：命名卷不存在时 `docker run` 自动创建；首次挂载空命名卷时，镜像内目标目录的初始文件会自动回填到宿主机 `_data` 目录。
- **删除边界复盘**：`docker rm -f mn` 只删容器不删 `html` 卷；只有继续执行 `docker volume prune` 或 `docker volume rm html`，修改过的页面数据才会真正消失。

## 自测

1. 假设你已经把中文首页写入了 `html` 卷并生效，现在仅执行 `docker rm -f mn` 删除旧容器，**没有**执行 `docker volume prune` 或 `docker volume rm html`，然后立刻运行 `docker run --name mn2 -p 80:80 -v html:/usr/share/nginx/html -d nginx`。访问宿主机 80 端口时，浏览器会显示英文默认页 `Welcome to nginx!`，还是之前改好的中文页面？为什么？
2. 如果你误把上述命令写成了 `docker run --name mn2 -p 80:80 -v /opt/empty-html:/usr/share/nginx/html -d nginx`（宿主机 `/opt/empty-html` 是一个刚建好的空目录，以 `/` 开头），`/opt/empty-html` 里会自动出现 Nginx 的 `index.html` 吗？访问 80 端口会发生什么？

## 参考解答

1. **会显示之前改好的中文页面。** 因为 `docker rm -f mn` 不会删除 `html` 数据卷，宿主机 `/var/lib/docker/volumes/html/_data/index.html` 中仍保留着修改后的中文内容。当 `mn2` 挂载一个**非空**的命名卷时，Docker 会直接使用卷中已有的数据，**不会**用镜像里的默认文件去覆盖它。常见误区是把“首次空卷回填”误解为“每次启动新容器都会用镜像覆盖卷”。
2. **不会出现 `index.html`，浏览器访问 80 端口大概率返回 `403 Forbidden` 或 `404 Not Found`。** 当 `-v` 冒号左侧以 `/` 或 `./` 开头时，Docker 将其识别为**宿主机目录绑定挂载（bind mount）**而不是命名卷。绑定挂载会直接用宿主机目录覆盖遮蔽容器内目标目录，完全不触发镜像文件自动回填，空目录覆盖 `/usr/share/nginx/html` 后 Nginx 找不到入口页就会报错。下一讲 [P055 给MySQL挂配置文件和数据目录](P055-给MySQL挂配置文件和数据目录.md) 将系统拆解绑定挂载的正确用法与适用场景。
