# P057 用Dockerfile打包Java服务

- **视频来源**：[黑马微服务《16-自定义镜像-Dockerfile》](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57)（`BV1LQ4y127n4` P57）
- **原片时长**：`00:12:59`（779 秒）
- **核验依据**：无 CC 字幕；全段原声核听 + 1080p 原片关键帧逐张视觉核验
- **整理日期**：2026-12-29
- **配图目录**：`figures/P057/`
- **课程导航**：[课程目录](课程目录.md) ｜ 上一讲：[P056 镜像分层与构建复用](P056-镜像分层与构建复用.md) ｜ 下一讲：[P058 用Compose描述两个服务](P058-用Compose描述两个服务.md)

## 从“镜像分层”到“构建说明书”

上一讲（[P056 镜像分层与构建复用](P056-镜像分层与构建复用.md)）拆解了镜像自底向上的分层结构：地基 `BaseImage`、中间若干增量 `Layer` 与顶部启动入口 `Entrypoint`。但实际打包自己的 Java 微服务时，我们不可能手动一层层拼文件系统，而是需要一份能交给 Docker 自动执行的“构建说明书”——这就是 **Dockerfile**。

本讲通过两轮递进实操带你吃透自定义镜像构建：第一轮基于空白的 `ubuntu:16.04` 从零安装 JDK 8 并打包运行一个 Spring Boot 服务，观察 `docker build` 如何把每条指令变成一层镜像以及由此暴露的体积膨胀与重复劳动问题；第二轮直接换用预装好 JDK 的 `java:8-alpine` 基础镜像，把 9 步繁琐流程压缩到 4 步，切身体会分层复用带来的效率飞跃。

## Dockerfile 的本质与六大核心指令

Dockerfile 本质上是一个纯文本文件（默认命名为 `Dockerfile`，无后缀），里面按顺序写着一条条**指令（Instruction）**，告诉 Docker 构建引擎每一步要执行什么操作。**每一条会修改文件系统或元数据的指令，都会在构建时固化为新的一层 Layer** [00:00:15–00:00:45](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57&t=15)。

![Dockerfile 常见六大核心指令对照表](figures/P057/01_dockerfile_instructions_table.png)
[00:00:40–00:03:03](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57&t=40) 结合课堂指令表逐行核对：打包 Java 服务最常用的指令就这 6 条，更完整的指令参考可查阅页面底部给出的 Docker 官方文档 `https://docs.docker.com/engine/reference/builder`。

| 指令 | 作用与机制 | 课堂示例 | 关键注意点 |
| --- | --- | --- | --- |
| `FROM` | 指定最底层基础镜像 | `FROM centos:6` | **必须是 Dockerfile 的第一条有效指令**，决定构建起点 |
| `ENV` | 定义键值对环境变量 | `ENV key value` | 既可供后续构建指令复用，也会保留到容器运行时环境中 |
| `COPY` | 将宿主机构建上下文内的文件拷贝进镜像指定目录 | `COPY ./mysql-5.7.rpm /opt/` | 只能拷贝构建上下文目录内的文件，不能越界引用上级目录 |
| `RUN` | 在构建阶段执行 Linux Shell 命令 | `RUN yum install gcc` | 常用于安装依赖、解压、创建目录；用 `&&` 串联可减少层数 |
| `EXPOSE` | 声明容器内应用监听的端口 | `EXPOSE 8080` | **仅为文档声明**，不会自动把端口映射到宿主机 |
| `ENTRYPOINT` | 指定容器启动时执行的入口命令 | `ENTRYPOINT java -jar xx.jar` | 对应上一讲的入口层，每次 `docker run` 时触发 |

> [!warning]
> **`EXPOSE` 绝不能替代 `docker run -p`**：讲师特别强调，`EXPOSE 8090` 并不是真的在宿主机上打开了 8090 端口，它只是写给“镜像使用者”看的一份声明，告诉对方“我这个容器内部进程监听的是 8090，你启动容器时 `-p 宿主机端口:容器端口` 的冒号右边就应该填 8090”。哪怕你在 Dockerfile 里写了 `EXPOSE 8090`，启动容器漏写 `-p` 外界依然访问不到服务 [00:01:58–00:02:38](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57&t=118)。

## 实战一：基于 Ubuntu 16.04 从零打包 Java 服务

课堂第一个案例的任务是：基于干净的 `ubuntu:16.04` 基础镜像，自行安装 JDK 8，将课前准备的 `docker-demo.jar` 打包成名为 `javaweb:1.0` 的镜像并启动验证 [00:03:05–00:05:45](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57&t=185)。

### 1. 准备构建材料与逐行剖析 Dockerfile

新建工作目录（例如 `/opt/docker-demo`，原片终端演示时使用的是 Linux 临时目录），将三份材料放入同一目录：
- `docker-demo.jar`（24.4 MB，内置监听 8090 端口与 `/hello/count` 计数接口的 Spring Boot 应用）
- `jdk8.tar.gz`（176.9 MB，JDK `1.8.0_144` 压缩包）
- `Dockerfile`（构建说明书）

课堂中展示的完整 `Dockerfile` 源码如下（为遵循工程规范，以下可复现清单将容器内 jar 路径写作 `/app/app.jar`；原片截图对应使用容器临时目录，构建与运行机制完全一致）：

![基于 ubuntu:16.04 安装 JDK 8 并运行 Java 服务的 Dockerfile 源码](figures/P057/02_ubuntu_java_dockerfile_source.png)
[00:04:05–00:05:40](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57&t=245) 对照编辑器中 1–22 行指令阅读：由于 `ubuntu:16.04` 是空白系统底座，第 4–17 行绝大部分篇幅都在拷贝、解压 JDK 并配置 `JAVA_HOME` 与 `PATH`。

```dockerfile
# 指定基础镜像
FROM ubuntu:16.04
# 配置环境变量，定义 JDK 的安装目录，供后续多条指令复用
ENV JAVA_DIR=/usr/local

# 拷贝 JDK 压缩包和 Java 项目 JAR 包到镜像内
COPY ./jdk8.tar.gz $JAVA_DIR/
COPY ./docker-demo.jar /app/app.jar

# 安装 JDK：进入目录 -> 解压 -> 重命名为简洁目录名 java8
RUN cd $JAVA_DIR \
 && tar -xf ./jdk8.tar.gz \
 && mv ./jdk1.8.0_144 ./java8

# 配置 Java 运行时环境变量
ENV JAVA_HOME=$JAVA_DIR/java8
ENV PATH=$PATH:$JAVA_HOME/bin

# 声明容器内服务监听端口
EXPOSE 8090
# 定义容器启动入口命令
ENTRYPOINT java -jar /app/app.jar
```

留意其中两个实用的编写技巧：
1. **用 `ENV` 提取共享路径**：第 4 行先定义 `JAVA_DIR=/usr/local`，后面 `COPY`、`RUN` 和 `JAVA_HOME` 全部引用 `$JAVA_DIR`，将来调整安装路径只需改一处；
2. **用 `&&` 和 `\` 把多条 Shell 合并为单条 `RUN`**：如果拆成 3 条独立的 `RUN`，不仅会产生 3 个多余镜像层，更致命的是**每条 `RUN` 都在全新的独立子 Shell 中执行**，前一条 `RUN cd $JAVA_DIR` 的目录切换状态根本传不到下一条 `RUN`。用 `&&` 合并在同一层内既保证了工作目录连续，也减少了层数。

### 2. 执行 `docker build` 观察逐层固化与 719MB 体积账本

进入材料所在目录，执行构建命令 [00:06:32–00:08:12](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57&t=392)：

```bash
docker build -t javaweb:1.0 .
```

拆解这条命令的两个高频易错参数：
- `-t javaweb:1.0`：`-t` 即 `--tag`，给产出的镜像命名，由两部分组成——冒号前是镜像仓库名（`REPOSITORY = javaweb`），冒号后是版本标签（`TAG = 1.0`）；
- **末尾空格加点 `.`**：切勿漏写！这个 `.` 指定的是 **Dockerfile 及其构建上下文（Build Context）所在目录**。执行时，Docker 客户端会先把当前目录下的文件打包发送给 Docker 守护进程，`Dockerfile` 里写的 `COPY ./jdk8.tar.gz` 正是相对于这个上下文目录来寻找源文件的。

观察构建终端的实时输出，可以亲眼印证上一讲的镜像分层机制：

![docker build 执行 Step 2/9 到 Step 5/9 逐层生成中间容器与层 ID 的终端日志](figures/P057/03_docker_build_layer_steps.png)
[00:07:33–00:08:00](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57&t=453) 注意每一步 `Step k/9` 下方都对应 `Running in <中间容器ID>` -> `Removing intermediate container` -> 输出一个新的 12 位十六进制镜像层 ID（如 `339df0427036`、`1e14206dac00`、`617192c1e51e`），证明每条指令确实各固化出一层只读层。

全部 9 步完成后，执行 `docker images` 查看成果：

![docker build 构建完成并执行 docker images 看到 javaweb:1.0 体积为 719MB](figures/P057/04_javaweb_v1_images_719mb.png)
[00:08:00–00:08:12](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57&t=480) 重点关注 `SIZE` 列：`ubuntu:16.04` 仅 `132MB`，但构建出的 `javaweb:1.0` 膨胀到了 **`719MB`**（镜像 ID `53c3a4b56c06`），下方文件列表可见源材料中 `jdk8.tar.gz` 占 176.9MB、`docker-demo.jar` 占 24.4MB。

> [!note]
> **补充分析：719MB 是怎么累加出来的？**
> 算一笔分层体积账就很清楚：`ubuntu:16.04`（132MB）+ `Step 3/9` 拷贝进去的 `jdk8.tar.gz` 压缩包（176.9MB）+ `Step 4/9` 拷贝的 `docker-demo.jar`（24.4MB）+ `Step 5/9` 解压展开后的完整 JDK 目录（约 385MB）$\approx 718\text{MB}$。而且因为 `Step 3/9` 已经把 176.9MB 压缩包固化成了只读层，哪怕我们在 `Step 5/9` 的 `RUN` 末尾加上 `rm -f ./jdk8.tar.gz`，也**删不掉上一层已经落盘的 176.9MB**！

### 3. 启动容器并验证 HTTP 接口

运行容器将宿主机 8090 端口映射到容器 8090 端口，并以后台模式启动 [00:08:12–00:09:08](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57&t=492)：

```bash
docker run --name web -p 8090:8090 -d javaweb:1.0
docker ps
```

容器进入 `Up` 状态后，在浏览器访问宿主机地址 `http://192.168.150.101:8090/hello/count`，页面成功返回动态计数结果，证明 Java 服务已在自定义容器内正常运行：

![浏览器访问 192.168.150.101:8090/hello/count 返回访问计数验证容器部署成功](figures/P057/05_browser_hello_count_verified.png)
[00:08:48–00:09:05](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57&t=528) 地址栏指向宿主机 `8090` 映射端口的 `/hello/count` 路径，页面输出「今天被访问了5次」，端到端验证了 `COPY` -> `ENTRYPOINT` -> `-p 8090:8090` 全链路畅通。

## 实战二：换用 `java:8-alpine` 实现分层复用与大幅瘦身

第一轮虽然跑通了，但暴露出明显的工程痛点：在真正的微服务架构里动辄有几十上百个 Java 服务。回头看刚才那份 22 行 Dockerfile，真正和当前业务有关的其实只有 `COPY ./docker-demo.jar`、`EXPOSE` 和 `ENTRYPOINT` 这几行；前面拷贝 JDK、解压、配 `JAVA_HOME` 与 `PATH` 的整套步骤，对**每一个 Java 服务来说一模一样** [00:09:11–00:10:25](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57&t=551)。

结合上一讲的分层思想，最直接的优化就是：**不要从裸操作系统开始装环境，直接把公共的“精简 Linux + JDK 8”预制成公共基础镜像，让所有 Java 微服务都以它作为 `FROM` 起点！**

DockerHub 社区已经提供了极度精简的 `java:8-alpine` 镜像（基于轻量级发行版 Alpine Linux 构建，已预装好 JDK 8 与对应环境变量；注：在现代生产环境中官方 `java` 镜像已退役，建议替换为 `eclipse-temurin:8-jre-alpine` 或 `amazoncorretto:8-alpine`，两者分层复用原理完全一致）。

将 `Dockerfile` 删繁就简，瞬间从 22 行（494 B）缩减为 4 条有效指令（181 B）：

![基于 java:8-alpine 精简后的 4 指令 Dockerfile 与左侧操作思路对照](figures/P057/06_alpine_java_dockerfile_slim.png)
[00:10:20–00:11:13](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57&t=620) 对比实战一的 22 行脚本，右侧编辑器去掉了全部 `ENV` 和 `RUN` 解压步骤，只需 `FROM java:8-alpine`、`COPY`、`EXPOSE` 与 `ENTRYPOINT` 四步。

```dockerfile
# 直接复用已预装 JDK 8 的轻量级基础镜像
FROM java:8-alpine
# 只需拷贝业务 JAR 包
COPY ./docker-demo.jar /app/app.jar
# 声明监听端口
EXPOSE 8090
# 定义启动入口
ENTRYPOINT java -jar /app/app.jar
```

覆盖旧文件后，重新构建 `javaweb:2.0` [00:11:35–00:12:25](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57&t=695)：

```bash
docker build -t javaweb:2.0 .
```

![docker build 构建 javaweb:2.0 仅需 4 步快速完成的终端输出](figures/P057/07_javaweb_v2_four_step_build.png)
[00:11:48–00:12:25](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57&t=708) 观察总步数从 `Step 9/9` 缩减到 `Step 4/4`（最终镜像 ID `e151b0ba73fb`），下方文件栏可见 `Dockerfile` 体积也从 `494 B` 降到 `181 B`；首次拉取 `java:8-alpine` 后，后续再构建其他微服务都会直接复用本地基础层。

| 对比维度 | 实战一（`FROM ubuntu:16.04`） | 实战二（`FROM java:8-alpine`） |
| --- | --- | --- |
| Dockerfile 长度 | 9 条构建指令 / 494 B | 4 条构建指令 / 181 B |
| 是否需携带 `jdk8.tar.gz` | 需要（额外 176.9 MB 构建上下文传输） | 不需要（仅需 `docker-demo.jar`） |
| 镜像体积 | 719 MB（含冗余压缩包与完整 JDK） | 约 170 MB（`java:8-alpine` 约 145 MB + 24.4 MB JAR） |
| 多微服务复用性 | 每个服务重复解压安装 JDK | 所有服务共享同一份本地 `java:8-alpine` 只读层 |

> [!important]
> **Dockerfile 的核心设计哲学**：`FROM` 既可以是空白操作系统（如 `ubuntu`、`alpine`），更应该优先选择已经固化好运行时环境的专用基础镜像（如 `eclipse-temurin:8-jre-alpine`）。凡是跨服务不变的底座，都应当下沉为基础镜像共享，让业务 Dockerfile 只保留“拷贝产物 + 声明端口 + 启动入口”这最薄的几层。

## 延伸解释：Go 二进制多阶段构建对照提示

> [!note]
> **延伸解释**（跨语言工程对照）：Java 是运行在 JVM 虚拟机上的字节码语言，因此即使精简到极致的运行镜像，也必须带着 JRE（通常仍在 100–200 MB 量级）。但如果是 **Go** 这类可以静态编译为独立原生二进制文件的语言，工程上常用 **多阶段构建（Multi-stage Build）** 把镜像压得更小：

```dockerfile
# 第一阶段（构建阶段）：使用带完整 Go 工具链的镜像编译静态二进制
FROM golang:1.22-alpine AS builder
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
RUN CGO_ENABLED=0 GOOS=linux go build -o /out/server ./cmd/server

# 第二阶段（运行阶段）：丢弃编译器和源码，只拷贝编译产物到极简底座
FROM alpine:3.19
COPY --from=builder /out/server /usr/local/bin/server
EXPOSE 8090
ENTRYPOINT ["/usr/local/bin/server"]
```

这种写法的精妙之处有两点：第一，第一阶段先单独 `COPY go.mod go.sum` 再 `go mod download`，利用了上一讲的构建缓存规则——只要依赖不变，改业务代码就不会重新下载依赖；第二，第二阶段从干净的 `alpine`（甚至空镜像 `scratch`）重新开始，只把 `/out/server` 拷进来，最终镜像通常只有 **10–25 MB**，且不包含编译器、源码和构建工具，攻击面更小。类似的思路同样适用于 Java（用 Maven 镜像在第一阶段打包 JAR，第二阶段只把 JAR 拷进 JRE 镜像）。

## 自测

1. 某同学在 `FROM ubuntu:16.04` 后写了如下三条指令，试图删掉压缩包来给镜像瘦身：
   ```dockerfile
   COPY ./jdk8.tar.gz /usr/local/
   RUN tar -xf /usr/local/jdk8.tar.gz -C /usr/local/
   RUN rm -f /usr/local/jdk8.tar.gz
   ```
   构建完成后，最终镜像里还能看到 `/usr/local/jdk8.tar.gz` 吗？它的最终磁盘体积能减少 176.9MB 吗？为什么？
2. 编写好 `Dockerfile` 后，如果在 `/opt/docker-demo` 目录执行 `docker build -t javaweb:1.0`（漏掉了末尾的 `.`），会发生什么？如果把 `ENTRYPOINT java -jar /app/app.jar` 改写成 JSON 数组形式 `ENTRYPOINT ["java", "-jar", "/app/app.jar"]`，相比 Shell 形式有什么工程优势？

## 参考解答

1. **在最终容器视图里看不到这个文件，但镜像总体积完全不会减少 176.9MB**。原因是 `COPY` 已经把 176.9MB 的压缩包永久固化在了第 2 个只读层中；后面的 `RUN rm -f` 是在第 4 个新层里写入一条“隐藏标记（whiteout）”，只能遮盖文件可见性，无法擦除前面只读层占用的磁盘数据块。若想真正不留冗余体积，要么在单条 `RUN` 内用 `curl` 下载、解压并立刻 `rm`（不经过独立 `COPY` 层），要么像本讲实战二直接换用预装好 JDK 的基础镜像，或采用多阶段构建只把解压后的目录拷入最终阶段。
   - **常见误区**：按普通 Linux 磁盘思维以为只要最后执行了 `rm`，文件空间就会立刻回收，忽略了 Docker 每一条指令层都是不可变只读快照的特性。
2. 漏掉末尾的 `.` 会直接报错 `docker build requires exactly 1 argument`，因为 `docker build` 必须接收一个构建上下文路径（或 URL）才能确定到哪里寻找 `Dockerfile` 以及 `COPY` 指令所需的本地文件。把 `ENTRYPOINT` 写成 JSON 数组（Exec 形式 `["java", "-jar", "/app/app.jar"]`）时，Docker 会直接把 `java` 作为容器的 `PID 1` 进程启动，而不会外包一层 `/bin/sh -c` 子 Shell；这样在执行 `docker stop` 发送 `SIGTERM` 信号时，Java 应用能直接收到信号执行优雅停机（Graceful Shutdown），而不是被 `/bin/sh` 吞掉信号苦等 10 秒超时后被强制 `SIGKILL`。
   - **常见误区**：把 `docker build -t name:tag .` 末尾的 `.` 误解为“仅代表 Dockerfile 文件本身”；实际上 `.` 代表整个上传给守护进程的构建上下文根目录。
