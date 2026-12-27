# P054 把网页卷挂到Nginx

[课程目录](课程目录.md) · 黑马程序员 Java 微服务 · [使用Docker-数据卷挂载案例1](https://www.bilibili.com/video/BV1LQ4y127n4/?p=54) · BV1LQ4y127n4 第 54 集  
视频 604.833 秒 · 音频 604.902812 秒 · 原片画面与关键原声核读 · 2026-12-28

同一条 `docker run` 命令运行两次，第一次能看到自己改过的标题，第二次却回到了欢迎页。找差别时要分别看**请求去了哪里**和**文件从哪里读**。先修只需知道 [卷能独立于容器存在](P053-数据卷命令与数据归属.md)，Nginx 收到首页请求时会在配置的网页目录里找 `index.html`。

## 一个冒号管端口，另一个管文件

[00:00:22–00:01:49](https://www.bilibili.com/video/BV1LQ4y127n4/?p=54&t=22) 前一张示意页用 `8080:80` 说明端口映射，实例实际使用 `80:80`。示意目录也有不同拼法，照着抄到 `/root` 下，挂载可能成功，访问的却仍是原页。案例的目标是镜像实际使用的 `/usr/share/nginx/html`。

[00:02:12–00:03:40](https://www.bilibili.com/video/BV1LQ4y127n4/?p=54&t=132) 课堂在 Linux 上创建名为 `mn` 的容器。下面还原终端中的参数。复现仅用自己的隔离实验机，准备课堂 Nginx 镜像，确保 `mn` 和主机 80 端口空闲，卷 `html` 为空或尚不存在。

```bash
docker run --name mn -p 80:80 -v html:/usr/share/nginx/html -d nginx
docker ps
docker volume inspect html
```

- `-d` 让服务在后台运行。`-p` 左边是实验机对外接收请求的端口，右边是容器内服务监听的端口。若只把左边换成 8080，就访问实验机的 8080，Nginx 仍监听 80。
- `-v` 左边是卷名，右边是容器里的绝对目录。容器读 `/usr/share/nginx/html/index.html` 时，会从卷根目录取 `index.html`。网页路径不因宿主机换端口而变。
- 先看 `docker ps` 中 `mn` 是否运行及端口是否对应，再查卷。课堂现场用 `docker inspect html`，复习页写成 `docker volume inspect html`，后者指明只查卷，避免同名对象混淆。

## 空卷为什么立刻有两个文件

[00:03:45–00:04:46](https://www.bilibili.com/video/BV1LQ4y127n4/?p=54&t=225) 查到的 `Mountpoint` 是 `/var/lib/docker/volumes/html/_data`。列目录已能看见 `50x.html` 和 `index.html`。前者是错误页，修改它不会改变正常首页。

> [!important] 补充推演
> [Docker 卷的初始化规则](https://docs.docker.com/engine/storage/volumes/)解释了这一步。默认情况下，空卷挂到镜像中原本有内容的目录时，原文件会被复制进空卷。挂上已有内容的卷则优先看见卷里的文件，不会每次启动都把镜像的新旧首页合并进去。后续修改读写同一份文件。

[00:04:47–00:06:36](https://www.bilibili.com/video/BV1LQ4y127n4/?p=54&t=287) 课堂从远程文件面板打开该目录下的 `index.html`，修改 `<h1>`，保存回实验机，浏览器刷新后大标题变成“风里雨里，我在传智教育等你!”。下方英文段落还在，说明只改了标题。终端再读文件，能找到相同的中文。

**补充复现**　在一次性实验机中通过已挂载的路径修改，避免直接操作引擎目录。假定镜像有 `sh`、`sed`，原文件含单行 `<h1>`，文件可写。本例用短英文便于检查，命令按路径推演。

```bash
docker exec mn sh -c 'sed -i "s|<h1>.*</h1>|<h1>volume-ok</h1>|" /usr/share/nginx/html/index.html'
docker exec mn cat /usr/share/nginx/html/index.html
curl -s http://127.0.0.1/
```

在实验机上对照后两次输出。文件里没变，先查匹配行和权限；文件已变但 HTTP 响应没变，查端口是否指向 `mn`、目标是否真是当前站点目录。若 HTTP 响应也变了，再考虑浏览器缓存。

## 同名卷有两种结局

[00:06:43–00:08:33](https://www.bilibili.com/video/BV1LQ4y127n4/?p=54&t=403) 课堂刻意移除 `mn`，随后又用当时版本的卷清理操作删除 `html`。终端明确列出被删除的 `html`，再次列卷时它已不在。接着重跑开头的命令，既没有手工创建卷，也没有重新编辑文件。列表中重新出现 `html`，网页恢复为 `Welcome to nginx!`。

| 重建前状态 | 再挂 `html` 时的动作 | 首页结果 |
| --- | --- | --- |
| 只移除容器，保留有修改的同一卷（推演） | 复用非空卷 | 仍是修改后的标题 |
| 容器和卷都已移除（课堂） | 创建空卷，再从镜像初始化 | 默认标题 |

[00:09:29–00:10:02](https://www.bilibili.com/video/BV1LQ4y127n4/?p=54&t=569) 讲师强调可以省去预先建卷。它的另一面是拼错卷名也可能顺利启动。比如把 `html` 写成 `htlm`，先查 `docker inspect mn` 的 `Mounts` 中的 `Name` 和 `Destination`，再查原卷。**自动创建能保证有卷可挂，不能保证挂到了旧数据。** 课堂第二条分支只需理解，切勿在共享机器上试清理，版本差异见 [空卷删除后的列表](P053-数据卷命令与数据归属.md#空卷删除后的列表)。
