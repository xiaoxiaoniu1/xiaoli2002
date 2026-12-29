# P058 用Compose描述两个服务

- **视频来源**：[黑马微服务《17-DockerCompose-初始Compose》](https://www.bilibili.com/video/BV1LQ4y127n4/?p=58)（`BV1LQ4y127n4` P58）
- **原片时长**：`00:10:15`（615 秒）
- **核验依据**：无 CC 字幕；全段原声核听 + 1080p 原片关键帧逐张视觉核验
- **整理日期**：2026-12-29
- **配图目录**：`figures/P058/`
- **课程导航**：[课程目录](课程目录.md) ｜ 上一讲：[P057 用Dockerfile打包Java服务](P057-用Dockerfile打包Java服务.md) ｜ 下一讲：[P062 同步调用的等待成本](P062-同步调用的等待成本.md)

## 从“单容器手工运行”到“多服务一键编排”

截至上一讲（[P057 用Dockerfile打包Java服务](P057-用Dockerfile打包Java服务.md)），我们已经能够通过 `docker run` 部署 MySQL、Redis 等中间件，也能通过 `Dockerfile` 和 `docker build` 将自己的 Java 微服务打包成镜像并跑起来。但请设想一个真实的生产场景：一个中等规模的微服务项目往往包含网关、注册中心、配置中心、消息队列、缓存、数据库外加几十个业务微服务，大型系统甚至上百个容器。

如果每个容器都要手工敲一遍冗长的 `docker build` 和 `docker run`（记端口、挂数据卷、配环境变量、连网络），不仅效率低下，而且极易漏参出错。为了把这一整套分布式应用的构建与部署流程“写成一份清单、一条命令拉起”，本讲引入单机多容器编排工具 **Docker Compose**，重点拆解 `docker-compose.yml` 与多条 `docker run` 命令的精确等价关系，并完成在 CentOS 7 虚拟机上的安装、授权与自动补全配置。

## Docker Compose 的本质：把多条 `docker run` 写成 YAML 清单

Docker Compose 可以基于一份文本文件（默认命名为 `docker-compose.yml`）快速构建并部署整套分布式应用，而无需逐个手动创建和启动容器 [00:01:09–00:02:35](https://www.bilibili.com/video/BV1LQ4y127n4/?p=58&t=69)。

它的思维方式非常直接：以前我们是把每个容器的运行参数写在一条条独立的 `docker run` 命令里；现在只是把这 $N$ 条命令汇总到同一份 YAML 配置文件中，把命令行短选项（如 `-e`、`-v`、`-p`）改写成语义更清晰的 YAML 字段。

![Docker Compose 概念与双服务 docker-compose.yml 模板](figures/P058/01_compose_yaml_two_services.png)
[00:02:35–00:03:05](https://www.bilibili.com/video/BV1LQ4y127n4/?p=58&t=155) 先看清这份双服务模板的整体骨架：顶层由 `version`（语法版本 `3.8`，1.x/2.x/3.x 之间存在语法差异）和 `services` 组成，`services` 下的二级键 `mysql` 和 `web` 分别描述两个容器服务。

下方给出该双服务清单的可复现 YAML 结构（注：原片截图把 MySQL 宿主机数据卷放在 Linux 临时目录，以下规范写法改用持久化目录 `/opt/mysql/` 以免宿主机重启后丢失数据，Compose 映射机制完全一致）：

```yaml
version: "3.8"

services:
  mysql:
    image: mysql:5.7.25
    environment:
      MYSQL_ROOT_PASSWORD: 123
    volumes:
      - "/opt/mysql/data:/var/lib/mysql"
      - "/opt/mysql/conf/hmy.cnf:/etc/mysql/conf.d/hmy.cnf"
  web:
    build: .
    ports:
      - "8090:8090"
```

讲师特意在同一个模板里放了 `mysql` 和 `web` 两个服务，因为它们正好代表了微服务编排中**最典型的两种部署模式**：一种基于现成镜像直接启动，另一种临时现场构建自定义镜像并启动。

## 逐项对照：`docker-compose.yml` 如何等价替代 `docker build` + `docker run`

### 1. 现成镜像型服务：`mysql` 与 `docker run` 的逐项映射

先对照左侧的 `mysql` 服务定义与右侧原本手工执行的 `docker run` 命令 [00:03:45–00:05:10](https://www.bilibili.com/video/BV1LQ4y127n4/?p=58&t=225)：

![docker-compose.yml 中 mysql 服务字段与 docker run 参数的红笔逐项对照](figures/P058/02_mysql_service_vs_docker_run.png)
[00:03:45–00:05:10](https://www.bilibili.com/video/BV1LQ4y127n4/?p=58&t=225) 顺着讲师红笔箭头逐项核对：`mysql:` 对应服务标识、`image` 对应末尾镜像名、`environment` 对应 `-e`、`volumes` 列表对应多条 `-v`，且省略了 `-d` 与 `-p 3306:3306`。

| 原始 `docker run` 参数 | `docker-compose.yml` 对应写法 | 核心差异与说明 |
| --- | --- | --- |
| `--name mysql` | 二级键 `mysql:` | 服务名直接作为服务标识（Compose 会自动生成带项目前缀的容器名，同时用服务名 `mysql` 作为集群内 DNS 主机名） |
| `-e MYSQL_ROOT_PASSWORD=123` | `environment:` 下键值项 | 传入容器启动环境变量，支持 `KEY: VALUE` 映射或 `- KEY=VALUE` 列表 |
| `-v 宿主机路径:容器路径` | `volumes:` 列表项 | 可配置多条挂载，语法与 `-v` 冒号分隔规则一致 |
| `-d` | 无需在文件内书写 | 执行 `docker-compose up -d` 时统一对所有服务生效 |
| 末尾 `mysql:5.7.25` | `image: mysql:5.7.25` | 指定直接拉取或复用本地的现成镜像 |
| `-p 3306:3306` | **刻意省略** | 仅集群内部微服务访问数据库，无需把 3306 端口暴露到宿主机外网 |

> [!important]
> **为什么 `mysql` 服务里没有写 `ports`？**
> 在微服务集群部署中，像数据库、缓存这类基础设施**只应该供同一集群内部的服务访问**，不该把 3306 端口直接暴露给外部公网或宿主机，既减小安全攻击面，也避免宿主机端口冲突。只有需要对外提供入口的服务（如网关或本例中的 `web`）才配置 `ports` 映射。

### 2. 临时构建型服务：`web` 将 `docker build` 与 `docker run` 合二为一

再看下方的 `web` 服务：它没有写 `image` 字段，而是写了 `build: .`，这是什么意思？回想上一讲启动自定义 Java 服务时，必须先后敲两条命令：
1. `docker build -t web:1.0 .`（用当前目录的 `Dockerfile` 现场构建镜像）
2. `docker run --name web -p 8090:8090 -d web:1.0`（用刚构建好的镜像运行容器）

在 Compose 中，`build: .` 把这两步无缝串了起来：先到 `.` 指向的目录里找 `Dockerfile` 临时构建出镜像，再立刻以该镜像启动名为 `web` 的容器并映射 `8090:8090` 端口 [00:05:12–00:06:28](https://www.bilibili.com/video/BV1LQ4y127n4/?p=58&t=312)。

![docker-compose.yml 中 web 服务的 build 与 ports 合并映射 docker build 与 docker run](figures/P058/03_web_build_ports_vs_docker_run.png)
[00:05:12–00:06:28](https://www.bilibili.com/video/BV1LQ4y127n4/?p=58&t=312) 观察左下角红圈与右侧 12–14 行的连线：`build: .` 对应 `docker build` 的当前上下文路径 `.`，`ports: - 8090:8090` 对应 `docker run -p 8090:8090`，一个服务块就包办了“先建镜像再起容器”。

## 延伸解释：默认同一网络、服务名 DNS 互联与 Compose V2 演进

> [!note]
> **延伸解释**（补全集群内部不映射端口却能互通的底层网络机制）：

很多初学者看到上面把 `mysql` 的 `ports` 删掉时会疑惑：**不映射 3306 端口，`web` 容器怎么连上 `mysql` 容器？**

原因在于 Docker Compose 启动项目时，会自动完成两件隐式网络配置：
1. **自动创建项目专属 Bridge 网络**：当你在一个名为 `myapp` 的目录里执行启动命令时，Compose 会自动新建一个独立的自定义网桥（例如 `myapp_default`），并把 `docker-compose.yml` 里声明的 `mysql`、`web` 等所有服务容器全部接入同一个子网；
2. **内嵌 DNS 按服务名自动解析 IP**：在这个专属自定义网络里，Docker 内置了 DNS 解析器。`web` 容器里的 Java 配置完全不需要写死容易漂移的容器内网 IP（如 `172.18.0.2`），也不用绕道宿主机 IP，只需直接把数据库地址配置为 **`jdbc:mysql://mysql:3306/db_name`**——请求发出后，Docker 内嵌 DNS 会自动把服务名 `mysql` 解析成 `mysql` 容器当前的真实内网 IP，并直接通过容器内部虚拟网桥访问其 3306 端口。

顺带提示两个实战中极易遇到的工程细节：
1. **Compose V1 与 V2 的命令演进**：课堂录制时使用的是独立下载的 **Compose V1（带连字符 `docker-compose`，顶部常写 `version: "3.8"`）**；在现代 Docker Engine / Docker Desktop 中，官方已内置 Go 重写的 **Compose V2 插件（改为空格形式 `docker compose`）**，且最新的 Compose Specification 已不再强制要求文件顶部的 `version` 字段，但核心的 `services`、`build`、`image`、`volumes`、`ports` 与默认同网服务名互联机制一脉相承。
2. **多服务常用编排动作与启动顺序陷阱**：编排文件写好后，日常通过 `docker-compose up -d` 一键创建网络、构建镜像并后台启动全部容器，用 `docker-compose ps` / `logs -f` 查看状态与聚合日志，用 `docker-compose down` 停止并回收容器与默认网络（注意 `down` 默认保留宿主机绑定目录与命名数据卷，除非额外加 `-v`）。此外，即便在 `web` 下声明 `depends_on: [mysql]`，Compose 也仅保证“先启动 `mysql` 容器进程再启动 `web`”，并**不保证 MySQL 已经完成初始化并能接受 SQL 连接**；生产环境通常还需结合 `healthcheck`（健康检查）或业务端重试机制来规避冷启动连库超时。

## 实操：在 CentOS 7 上安装 Docker Compose 与补全排错

理解了语法后，讲师在 CentOS 7 虚拟机上演示了安装 Compose V1（`1.29.1`）及配置 Bash 命令自动补全的完整步骤 [00:07:05–00:09:46](https://www.bilibili.com/video/BV1LQ4y127n4/?p=58&t=425)。

### 1. 下载或离线放置二进制文件

在 Linux 环境中可通过 `curl` 从 GitHub Releases 下载并保存到 `/usr/local/bin/docker-compose`；如果国内直连 GitHub 速度太慢或失败，也可以直接把课前准备好的二进制文件上传到同一路径：

```bash
# 在线下载方式（通过 uname 动态拼出操作系统与 CPU 架构）
curl -L https://github.com/docker/compose/releases/download/1.29.1/docker-compose-`uname -s`-`uname -m` > /usr/local/bin/docker-compose
```

![CentOS 7 安装 Docker Compose 的下载命令与离线文件指引](figures/P058/04_centos7_compose_install_doc.png)
[00:07:20–00:07:50](https://www.bilibili.com/video/BV1LQ4y127n4/?p=58&t=440) 对照安装文档：目标路径 `/usr/local/bin/` 位于系统默认 `PATH` 中，文件放入此处并赋予执行权限后，即可在任意目录直接调用 `docker-compose`。

### 2. 赋予可执行权限（`chmod +x`）

刚上传到 `/usr/local/bin/` 的 `docker-compose` 文件权限默认为 `-rw-r--r--`（无执行位 `x`），直接运行会报权限拒绝。需要用 `chmod +x` 添加可执行权限 [00:08:20–00:08:45](https://www.bilibili.com/video/BV1LQ4y127n4/?p=58&t=500)：

```bash
chmod +x /usr/local/bin/docker-compose
ll /usr/local/bin/docker-compose
```

![执行 chmod +x 前后 docker-compose 文件权限变为可执行绿色状态](figures/P058/05_compose_chmod_executable.png)
[00:08:20–00:08:45](https://www.bilibili.com/video/BV1LQ4y127n4/?p=58&t=500) 对比终端前后两次 `ll` 输出：授权前为白色 `-rw-r--r--`，执行 `chmod +x` 后变为绿色 `-rwxr-xr-x`，表明文件已具备可执行权限。

### 3. 配置 Bash 自动补全与域名解析排错

为了让终端输入 `docker-compose` 后按 `Tab` 键能自动提示子命令，讲师接着执行下载补全脚本的命令：

```bash
curl -L https://raw.githubusercontent.com/docker/compose/1.29.1/contrib/completion/bash/docker-compose > /etc/bash_completion.d/docker-compose
```

**现场故障与排查**：首次执行时，`curl` 进度条停在 `0` 字节长达 18 秒毫无反应，被迫 `Ctrl+C` 中断。原因是宿主机无法正常解析 `raw.githubusercontent.com` 域名。解决方法是向 `/etc/hosts` 追加一条静态域名映射，再重新拉取脚本 [00:09:10–00:09:44](https://www.bilibili.com/video/BV1LQ4y127n4/?p=58&t=550)：

```bash
# 修复域名解析（注意：公网 IP 可能随时间变更，实操时可查询当前可用的 raw.githubusercontent.com 解析地址）
echo "199.232.68.133 raw.githubusercontent.com" >> /etc/hosts
# 重新下载 Bash 自动补全脚本
curl -L https://raw.githubusercontent.com/docker/compose/1.29.1/contrib/completion/bash/docker-compose > /etc/bash_completion.d/docker-compose
```

![通过配置 /etc/hosts 解决 raw.githubusercontent.com 解析失败并 1 秒完成补全脚本下载](figures/P058/06_compose_bash_completion_hosts.png)
[00:09:10–00:09:44](https://www.bilibili.com/video/BV1LQ4y127n4/?p=58&t=550) 对比图中上下两次请求：上方中断前接收字节为 `0`，追加 `/etc/hosts` 记录后再次 `curl`，仅用 `1 秒`即完整下载 `13500` 字节补全脚本。

> [!warning]
> **YAML 格式与脚本易错点**：
> 1. YAML 严格依赖空格缩进表示层级，**禁止使用 Tab 键缩进**，且冒号后面必须紧跟一个空格（如 `image: mysql:5.7.25`、`build: .`）；
> 2. 往 `/etc/hosts` 追加映射时必须用双大于号 `>>`（追加），千万不要误写成单大于号 `>`，否则会清空原有 `localhost` 等系统主机映射导致网络异常。

## 自测

1. 在本文的 `docker-compose.yml` 中，如果 `web` 服务需要连接同一个文件里定义的 `mysql` 服务，而 `mysql` 服务并没有配置 `ports: - "3306:3306"`，那么在 `web` 服务的数据库连接 URL 里主机名应该填 `localhost`、宿主机 IP 还是 `mysql`？为什么？
2. 假设你修改了 `web` 服务的 Java 代码并重新生成了 `docker-demo.jar`，但 `docker-compose.yml` 中 `web` 使用的是 `build: .`。如果只运行普通的 `docker-compose up -d` 而不加构建参数，可能会遇到什么现象？应该怎么处理？

## 参考解答

1. **应该填服务名 `mysql`**（即 `mysql:3306`）。因为 Docker Compose 会自动把同一份文件里的所有服务加入同一个默认自定义 bridge 网络，并由内嵌 DNS 将服务名解析到对应容器的内网 IP；此时容器之间走容器内网直连，不需要 `mysql` 暴露宿主机端口。
   - **常见误区**：误填 `localhost` 或 `127.0.0.1`——在容器隔离网络命名空间下，`web` 容器里的 `localhost` 指向的是 `web` 自己，而不是宿主机或 `mysql` 容器，连接 3306 必然报 `Connection refused`；填宿主机 IP 也会因为 `mysql` 未做 `ports` 映射而连接失败。
2. **可能会直接复用旧镜像启动，导致新代码没有生效**。`docker-compose up -d` 只有在本地尚不存在该服务对应镜像时才会自动触发 `build`；一旦此前已经构建过一次，后续再运行 `up -d` 会默认沿用已有镜像。**正确做法**：执行 `docker-compose up -d --build`（或先 `docker-compose build` 再 `up -d`），显式强制重新依据 `Dockerfile` 构建新层并重建容器。
   - **常见误区**：以为只要 YAML 里写了 `build: .`，每次 `up` 都会自动重新执行 `docker build`。
