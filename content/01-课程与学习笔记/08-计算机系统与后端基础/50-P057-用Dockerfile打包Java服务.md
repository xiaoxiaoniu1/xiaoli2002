# P057 用Dockerfile打包Java服务

[课程目录](课程目录.md) · 黑马程序员 Java 微服务 · [自定义镜像-Dockerfile](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57) · BV1LQ4y127n4 第 57 集  
视频 777.866 秒 · 音频 777.937914 秒 · 原片画面与关键原声核读 · 2026-12-28

手里只有 `docker-demo.jar`，要让另一台机器接到 `/hello/count` 请求，该在做镜像时启动 Java，还是等容器启动再执行？本讲先从 Ubuntu 装 JDK，再换成已经有 Java 的镜像。两次交付给应用的条件相同，构建者要做的事却从九步降到了四步。

## 先沿文件路径写出九步

[00:00:01–00:03:05](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57&t=1) Dockerfile 是描述构建过程的文本。接上 [镜像分层](P056-镜像分层与构建复用.md)，把指令按发生时间分开。`FROM` 选起点，`ENV` 留下后续使用的环境变量，`COPY` 把构建材料送进镜像，`RUN` 在构建期间执行命令。`EXPOSE` 记录预期端口，`ENTRYPOINT` 留下容器启动时执行的命令。

[00:03:21–00:05:41](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57&t=201) 课堂新建 `docker-demo` 目录，把无扩展名的 `Dockerfile`、`docker-demo.jar`、`jdk8.tar.gz` 放在一起。以下按编辑器还原。前提是有兼容目标 Linux 架构的同版 JDK 压缩包，解包后顶层目录确为 `jdk1.8.0_144`，应用能用 Java 8 运行并监听 8090。

```dockerfile
FROM ubuntu:16.04
ENV JAVA_DIR=/usr/local
COPY ./jdk8.tar.gz $JAVA_DIR/
COPY ./docker-demo.jar /tmp/app.jar
RUN cd $JAVA_DIR \
    && tar -xf ./jdk8.tar.gz \
    && mv ./jdk1.8.0_144 ./java8
ENV JAVA_HOME=$JAVA_DIR/java8
ENV PATH=$PATH:$JAVA_HOME/bin
EXPOSE 8090
ENTRYPOINT java -jar /tmp/app.jar
```

跟着两条路径走一遍。

1. 压缩包到 `/usr/local/jdk8.tar.gz`。`cd`、解包、改名在同一个 `RUN` 中按顺序执行，前一步失败就不会继续。最终 Java 应在 `/usr/local/java8/bin/java`。如果包内目录名换了，先失败的是 `mv`，还没轮到服务启动。
2. 业务包从上下文里的 `docker-demo.jar` 变成镜像里的 `/tmp/app.jar`。加入 `PATH` 是为了让启动命令找到 `java`，`-jar` 后面则要写包的新路径。两个路径查错时分别会出现找不到程序和无法访问 JAR 的问题。

![两条 COPY 路径在容器入口汇合](figures/P057/paths.svg)  
[00:03:21–00:05:41](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57&t=201) **据课堂原例重绘**　从左找两个源文件，分别沿上路验证 `java` 在哪里、沿下路验证 `-jar` 后填什么。`PATH` 负责第一项，不会改写第二项。

## 点号决定能复制什么，端口映射决定怎么访问

[00:06:17–00:08:15](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57&t=377) 在装有三份材料的目录运行以下构建命令，仅限自建隔离环境。`-t` 后是名称与标签，空格后的 `.` 是当前目录，作为[构建上下文](https://docs.docker.com/build/concepts/context/)。本例默认从它的根部找 Dockerfile。换成其他位置的构建文件也要留心，`COPY` 的相对源仍从上下文寻找。

```bash
docker build -t javaweb:1.0 .
docker images
```

![构建时，点号框定能取到的源文件](figures/P057/context.svg)  
[00:06:17–00:08:15](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57&t=377) **补充示意**　补充一个反例。假如 `docker-demo.jar` 还留在目录外，Dockerfile 里的相对源就无法命中。先核对执行构建命令时的位置和构建上下文，再查文件名。

课堂显示 `Successfully tagged javaweb:1.0`，当时列表显示 719 MB。到此只是**产出镜像**。[00:08:20–00:09:07](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57&t=500) 继续运行并查端口，课堂使用 `-p 8090:8090`，下列复现把入口限在实验机回环地址。

```bash
docker run --name web -p 127.0.0.1:8090:8090 -d javaweb:1.0
docker ps
curl http://127.0.0.1:8090/hello/count
```

浏览器画面显示“今天被访问了5次”。计数是当时的状态，复现时观察连续两次是否递增。仅写 [EXPOSE](https://docs.docker.com/reference/dockerfile/#expose) 不会发布主机端口。容器不在运行列表时先看 `docker ps -a` 和 `docker logs web`；在运行但连不通，查进程是否监听容器网络接口的 8090、主机映射是否正确；返回 404 则已有 HTTP 应答，优先核路径。

![从运行中的 web 追到第五次访问的响应](figures/P057/http.svg)  
[00:08:20–00:09:07](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57&t=500) **据课堂原例重绘**　先沿蓝线核对两个 8090，再沿绿线读返回值。课堂的 5 是已到达应用的请求计数。镜像列表中的 719 MB 或端口声明都不能证明请求走完了全程。

## 把共同环境移到基础镜像

[00:09:25–00:11:35](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57&t=565) 第二轮换用自带 Java 的历史基础镜像。同一份应用只需以下四条，保存为新的 Dockerfile。课堂的 `java:8-alpine` 和前面的老标签用于还原案例，不能假定今天一定能拉取。练习可用自己已有、架构匹配且包含所需运行时的 Java 基础镜像替换第一行。

```dockerfile
FROM java:8-alpine
COPY ./docker-demo.jar /tmp/app.jar
EXPOSE 8090
ENTRYPOINT java -jar /tmp/app.jar
```

[00:11:38–00:12:26](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57&t=698) 换标签构建 `docker build -t javaweb:2.0 .`，终端出现 Step 1/4 到 4/4 和打标成功。**第二次只在片中核到构建结束**。补充复测时可用新名字 `web2` 和映射 `127.0.0.1:8091:8090` 并行比较，访问 8091，应用仍监听 8090。省去的五步是三个环境变量、复制 JDK 和一次安装；首次取得基础镜像仍需时间。

![从九条到四条，少做的五件事去了哪里](figures/P057/nine-four.svg)  
[00:11:38–00:12:26](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57&t=698) **据课堂原例重绘**　比较两行绿色的应用包、端口和入口。上行的三个环境变量（目录格为 `JAVA_DIR`）、JDK 包和安装步骤在下行不再单列。格子计指令条数，宽度不代表时间或镜像大小。

**补充推演**　把 `docker-demo.jar` 改一次。第一行第 4 步先变化，位于它之后的安装步骤也可能失去缓存。如果先把上行所有蓝色的准备工作做完，再复制业务包，改这个包时就有机会沿用 JDK 的安装结果。

[00:12:28–00:12:55](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57&t=748) 课堂最后强调从合适的基础镜像开始。更严谨地讲，[FROM](https://docs.docker.com/reference/dockerfile/#from) 开启构建阶段，它前面还可以有注释、解析指令或全局 `ARG`。若保留第一套方案且业务包频繁变动，可把复制业务包移到 JDK 安装之后，减少因业务包变化重做安装的机会。

## 没有课堂 JAR 时的最小复现

**补充示例**　只模拟访问计数，重启进程归零。将下面的 `Demo.java` 放到独立目录，用含 [HttpServer](https://docs.oracle.com/javase/8/docs/jre/api/net/httpserver/spec/com/sun/net/httpserver/HttpServer.html) 的 JDK 编译。`AtomicInteger` 让一次请求对应一次原子递增，响应长度取 UTF-8 字节数。

```java
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.util.concurrent.atomic.AtomicInteger;

public class Demo {
    public static void main(String[] args) throws Exception {
        AtomicInteger hits = new AtomicInteger();
        HttpServer s = HttpServer.create(new InetSocketAddress(8090), 0);
        s.createContext("/hello/count", x -> {
            byte[] b = ("今天被访问了" + hits.incrementAndGet() + "次").getBytes("UTF-8");
            x.getResponseHeaders().set("Content-Type", "text/plain; charset=utf-8");
            x.sendResponseHeaders(200, b.length);
            try (java.io.OutputStream out = x.getResponseBody()) { out.write(b); }
        });
        s.start();
    }
}
```

用 JDK 11 执行以下两行后，把产出的 JAR 放到第二套 Dockerfile 旁边。镜像需支持此 API，精简运行时请先确认。

```bash
javac --release 8 -encoding UTF-8 Demo.java
jar cfe docker-demo.jar Demo Demo.class
```

**本地实测**　在本讲独立目录使用 JDK 11.0.31 编译、打包通过。归档完整性检查通过，入口为 `Demo`，类文件主版本为 52。未启动监听或 Docker，浏览器结果来自第一轮原片。


![替代例从一个类文件走到一个计数器](figures/P057/jar.svg)  
[00:09:25–00:11:35](https://www.bilibili.com/video/BV1LQ4y127n4/?p=57&t=565) **补充示意**　对照课堂第二套配方里的业务包。左侧编译打包已验证，右侧是执行 `main` 后的推演。假设一个新进程只收到这两个请求，响应计数应是 1、2，进程重启后会重新从 0 开始。