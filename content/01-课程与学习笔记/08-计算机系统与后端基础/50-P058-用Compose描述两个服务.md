# P058 用Compose描述两个服务

[课程目录](课程目录.md) · 黑马程序员 Java 微服务 · [DockerCompose-初始Compose](https://www.bilibili.com/video/BV1LQ4y127n4/?p=58) · BV1LQ4y127n4 第 58 集  
视频 613.966 秒 · 音频 614.051474 秒 · 原片画面与关键原声核读 · 2026-12-28

每次部署都要先回忆数据库的两个挂载，接着构建 Java 镜像、映射端口、启动服务。少抄一个 `-v`，命令可能仍能运行，却用了另一份数据。[00:00:12–00:02:13](https://www.bilibili.com/video/BV1LQ4y127n4/?p=58&t=12) 课堂提出把这组决定写进一个可反复检查的文件。Dockerfile 描述**一个镜像怎样造出来**，Compose 文件描述**一组服务各用什么镜像、怎样运行**。

## 把两组命令拆到同一张表里

[00:02:34–00:05:05](https://www.bilibili.com/video/BV1LQ4y127n4/?p=58&t=154) 红框是 MySQL，[00:05:13–00:06:32](https://www.bilibili.com/video/BV1LQ4y127n4/?p=58&t=313) 蓝框是 Web。两者都放在 `services` 下，缩进相同。对着 [MySQL 的两条挂载](P055-给MySQL挂配置文件和数据目录.md) 和 [Java 的构建目录](P057-用Dockerfile打包Java服务.md) 逐项迁移。

| 单独操作时的决定 | 在 Compose 中写在哪里 | 本例含义 |
| --- | --- | --- |
| 选择已有镜像 | `mysql.image` | 直接使用 `mysql:5.7.25` |
| `-e` 传入的初始化值 | `mysql.environment` | 首次初始化时给镜像入口程序使用 |
| 两个 `-v` | `mysql.volumes` 列表 | 一项绑定数据目录，一项绑定单个配置文件 |
| `docker build … .` | `web.build` | 从本例配置文件所在目录的 Dockerfile 构建 |
| `-p` | `web.ports` | 把主机入口映射到 Web 容器端口 |

服务键 `mysql` 和 `web` 标识两个服务。它们可以作为同一默认网络里的访问名称，不要求实际容器的全名恰好叫这两个名字。

![两个服务如何各自拿到镜像和文件](figures/P058/project.svg)  
[00:05:13–00:06:32](https://www.bilibili.com/video/BV1LQ4y127n4/?p=58&t=313) **据课堂原例重绘**　沿上路看 `mysql` 直接选用已有镜像，再找两条在容器运行时才接上的挂载。镜像内容不会被这两条挂载改写。下路先经 `build` 从当前目录构建，`web` 才有可运行的镜像。两路在 `services` 下平级，图中上下位置不规定启动顺序。

## 为什么只发布 8090

[00:03:57–00:04:44](https://www.bilibili.com/video/BV1LQ4y127n4/?p=58&t=237) 讲师特意对比了旧命令里的 `-p 3306:3306`。如果只有同一项目网络里的服务要连 MySQL，它仍然在容器内监听 3306，但无须再给宿主机发布这个入口。假如 Web 需要数据库，则把它的连接地址配置为 `mysql:3306`。写成 `localhost:3306` 就会在 Web 容器自己里面找数据库。原片没有演示业务连接，Compose 也不会替应用写好连接参数。可对照 [Compose 默认网络与服务名](https://docs.docker.com/compose/how-tos/networking/)。

![主机进入 Web 与 Web 找数据库走两条路径](figures/P058/network.svg)  
[00:03:57–00:04:44](https://www.bilibili.com/video/BV1LQ4y127n4/?p=58&t=237) **补充示意**　从主机追发布的端口，再从 `web` 容器里面重新出发。绿色路径只适用于应用已配置数据源的情形。红线折回本容器，能解释地址写成 `localhost` 时的失败。

**补充排查**　先把出错的连接写成“谁从哪里连到哪个地址”。若主机上的请求能打开网页，已经通过的是蓝线。数据库尚未初始化、服务名拼错、凭据不匹配仍可能让绿线失败。

**按课堂重建**　新建独立实验目录，把 [上一讲](P057-用Dockerfile打包Java服务.md) 的 Dockerfile 与 JAR 放在根部。备好 `mysql/data` 空目录和 `mysql/conf/hmy.cnf` 文件。以下 `compose.yaml` 把主机路径改成相对路径，把示例密码改为从环境读，端口限本机。老镜像仅用于对应讲次，要求隔离环境已有与架构匹配的镜像。

```yaml
services:
  mysql:
    image: mysql:5.7.25
    environment:
      MYSQL_ROOT_PASSWORD: "${MYSQL_ROOT_PASSWORD:?set an experiment password}"
    volumes:
      - ./mysql/data:/var/lib/mysql
      - ./mysql/conf/hmy.cnf:/etc/mysql/conf.d/hmy.cnf:ro
  web:
    build: .
    ports:
      - "127.0.0.1:8090:8090"
```

> [!warning] 端口行的空格会改变类型
> [00:03:12–00:03:31](https://www.bilibili.com/video/BV1LQ4y127n4/?p=58&t=192) 课件写作 `- 8090: 8090`。**本地实测**用 PyYAML 6.0.3 离线读取，得到键和值均为整数 8090 的映射；`- "8090:8090"` 则得到字符串。这里要用[端口短语法](https://docs.docker.com/reference/compose-file/workload-spec/#ports)，双引号内的冒号两侧不加空格。课件顶部的 `version: "3.8"` 是旧文件格式标记，当前 [Compose 规范](https://docs.docker.com/reference/compose-file/version-and-name/) 已不要求它。

![冒号后的空格让列表项分出键和值](figures/P058/yaml-port.svg)  
[00:03:12–00:03:31](https://www.bilibili.com/video/BV1LQ4y127n4/?p=58&t=192) **补充示意**　两边都从 `ports` 的第一个列表项开始读。左边解析树长出两支，右边只有一个字符串值。下图用短写对比类型，上方复现代码另外加了本机地址。

如果上一道配置校验就失败，此时去查 Web 的监听日志还太早。先改成引号内无空格的端口对，再检查列表层级和类型。

**补充验证顺序**　只在自己的隔离环境、该目录下进行。预先设置非空实验变量 `MYSQL_ROOT_PASSWORD`，用 `docker compose config -q` [检查配置](https://docs.docker.com/reference/cli/docker/compose/config/)，再用 `docker compose up -d --build` 构建并创建服务，`docker compose ps` 查状态。预期主机从 `127.0.0.1:8090` 访问 Web，MySQL 无主机端口映射。配置能解析、进程已启动、数据库可接受连接是三种证据。若应用启动得早，先查数据库日志和连接重试，发布 3306 不能缩短初始化时间。

## 课堂安装演示实际验证到了哪一步

[00:07:20–00:08:45](https://www.bilibili.com/video/BV1LQ4y127n4/?p=58&t=440) 演示使用 CentOS 和旧的独立命令 `docker-compose`。讲师将预备的二进制放到 `/usr/local/bin`，再赋予执行权限。此前文件已经存在，但权限位没有 `x`，此后才具备直接执行的条件。

[00:08:53–00:09:52](https://www.bilibili.com/video/BV1LQ4y127n4/?p=58&t=533) 还有一次容易混淆的失败。下载 Bash 补全脚本时传输停住，讲师中止后调整了当时的主机名解析再试，第二次传输完成。补全只影响输入便利性，下载成功无法证明两个服务已启动。无需照搬当时的固定地址或修改系统文件。用现有插件时入口是 `docker compose`，可先通过 `docker compose version` 识别。

![命令本体和补全脚本各有自己的成功条件](figures/P058/cli-boundary.svg)  
[00:07:53–00:09:50](https://www.bilibili.com/video/BV1LQ4y127n4/?p=58&t=473) **据课堂原例重绘**　上行只看独立可执行文件的权限变化。下行跟踪另一次传输，补全重试成功并没有经过创建服务、验证网络这两步。

**自测**　主机 8090 已被占用，应用本身不改，该改几处？  
**参考解答**　把唯一的发布项改成 `"127.0.0.1:18090:8090"`，让访问者改用 18090。容器内部仍接收 8090，数据库仍是 `mysql:3306`。这也解释了 [00:09:56–00:10:13](https://www.bilibili.com/video/BV1LQ4y127n4/?p=58&t=596) 所说的集中管理，先把各服务与外界的边界写清，才容易判断一次改动会影响谁。
