# P055 给MySQL挂配置文件和数据目录

[课程目录](课程目录.md) · 黑马程序员 Java 微服务 · [使用Docker-数据卷挂载案例2](https://www.bilibili.com/video/BV1LQ4y127n4/?p=55) · BV1LQ4y127n4 第 55 集  
视频 907.433 秒 · 音频 907.505261 秒 · 原片画面与关键原声核读 · 2026-12-28

同样是 `-v`，为什么给 MySQL 要写两遍？数据库既要**读入一份指定配置**，又要**写出一整组会增长的数据文件**。把这两件事分开，就能解释容器已经显示 `Up`，却仍然可能读错配置或打开了一个新库。

## 看左边是谁选的位置

[00:00:28–00:01:28](https://www.bilibili.com/video/BV1LQ4y127n4/?p=55&t=28) 课堂把 [上一讲的网页卷](P054-把网页卷挂到Nginx.md) 换成 Linux 宿主机上的路径。冒号右边始终是容器内路径。左边写 `html` 这样的卷名，由引擎管理背后的存储；写 `/tmp/mysql/data` 这样的绝对路径，就是直接绑定这台引擎主机上的目录。左边也可以是一个已经存在的文件。

![对照卷管理的路径与直接指定的宿主机路径](figures/P055/840.png)  
[00:13:00–00:14:08](https://www.bilibili.com/video/BV1LQ4y127n4/?p=55&t=780) 这张对照图借用 Nginx。沿橙线先经过名为 `html` 的卷，沿绿线则直接到主机上的 `conf` 和 `html`。图中的路径是示意，下面用 MySQL 的实际路径。

| 实验机上准备的对象 | 容器内目标 | 谁会使用它 |
| --- | --- | --- |
| 文件 `/tmp/mysql/conf/hmy.cnf` | `/etc/mysql/conf.d/hmy.cnf` | 启动时读取附加配置的 MySQL 服务 |
| 空目录 `/tmp/mysql/data` | `/var/lib/mysql` | 初始化和运行中持续写入文件的 MySQL 服务 |

**课堂勘误**　[00:01:40–00:02:45](https://www.bilibili.com/video/BV1LQ4y127n4/?p=55&t=100) 任务页有 `/tmp/myql` 的拼写，[00:04:46–00:05:34](https://www.bilibili.com/video/BV1LQ4y127n4/?p=55&t=286) 文件面板与 [00:11:07–00:12:00](https://www.bilibili.com/video/BV1LQ4y127n4/?p=55&t=667) 完整命令均使用 `/tmp/mysql`，文件名是 `hmy.cnf`。这两个主机目录若拼错，系统不会自动知道它们本应指向同一位置。

## 从镜像包走到能连接的实例

[00:03:02–00:04:08](https://www.bilibili.com/video/BV1LQ4y127n4/?p=55&t=182) 讲师把 `mysql.tar` 放进实验机并导入，镜像列表出现 `mysql:5.7.25`。先有镜像才能照抄末行标签。[00:05:50–00:07:02](https://www.bilibili.com/video/BV1LQ4y127n4/?p=55&t=350) 查镜像说明得出初始密码参数；[00:09:52–00:11:48](https://www.bilibili.com/video/BV1LQ4y127n4/?p=55&t=592) 再分别找附加配置目录和数据目录。把单个文件放在 `conf.d` 下，保留原有主配置及它引用的其他文件。

**补充复现**　只在有对应镜像、隔离网络、空白磁盘路径的私有 Linux 实验机使用。若拿到同版镜像归档，可在该机用 `docker load -i mysql.tar` 导入。若已有该标签便跳过。原资料的配置内容未在这段课里逐项展示，以下用一项可查询的设置替代。工作目录取新建空目录，代替课堂的 `/tmp/mysql`。密码从实验终端读入，端口只绑定本机回环。代码按原例重建，未连接数据库。

```bash
mkdir -p conf data
printf '[mysqld]\nmax_connections=173\n' > conf/hmy.cnf
test -f conf/hmy.cnf && test -d data
read -rs -p "输入本次实验密码 " MYSQL_ROOT_PASSWORD
export MYSQL_ROOT_PASSWORD
docker run --name mysql \
  -e MYSQL_ROOT_PASSWORD \
  -p 127.0.0.1:3306:3306 \
  -v "$PWD/conf/hmy.cnf:/etc/mysql/conf.d/hmy.cnf:ro" \
  -v "$PWD/data:/var/lib/mysql" \
  -d mysql:5.7.25
unset MYSQL_ROOT_PASSWORD
```

使用 Bash。检查失败就先修路径，目录应可写且为空，文件应可读。反斜杠紧跟换行，镜像名放最后。`:ro` 只用于配置，数据目录若同样只读，初始化无法落盘。课堂的端口是 `3306:3306`，上例限制了入口，所以要在实验机内部连接。`-e` 把初始密码传给镜像的入口程序，不能靠修改这个值给已有库改密码。换镜像前核对 [镜像的配置与初始化说明](https://github.com/docker-library/docs/blob/master/mysql/content.md)，尤其是主配置是否读取目标目录。

## 用三类证据辨认成功

[00:12:01–00:12:39](https://www.bilibili.com/video/BV1LQ4y127n4/?p=55&t=721) 容器列表出现 `mysql`、版本 `5.7.25` 和端口映射；主机数据目录从空变为包含 `mysql`、`performance_schema`、`sys`、`ibdata1` 等；最后 Navicat 成功连接，能展开系统库。前两项说明进程运行、文件产生，第三项才证明当时能完成客户端连接。它们都不能单独证明某个配置值生效。

**补充验证**　先看 `docker logs mysql` 等初始化完成，再用 `docker exec -it mysql mysql -uroot -p` 在容器里交互输入实验密码。以下 SQL 分别检查版本、数据路径和自行设置的值。

```sql
SELECT VERSION(), @@datadir, @@global.max_connections;
SHOW DATABASES;
```

在上述假设下，应能识别出 5.7.25、`/var/lib/mysql/` 和 173。数据路径仍是**容器内**的路径，宿主机位置要看 `docker inspect mysql` 的 `Mounts`。若能连但上限不符，先核实 `hmy.cnf` 是文件、目标目录被读取、配置段为 `[mysqld]`，再排查其他选项覆盖。

> [!warning] 最容易漏掉的分支
> [绑定挂载](https://docs.docker.com/engine/storage/bind-mounts/) 使用 `-v` 时，缺失的源路径可能被建成目录。一个拼错的配置文件会变成同名目录；拼错数据目录则可能初始化出一个空库。看到空库时先停下写入，对照源路径、目标路径和旧文件，不要把“能连接”当作“接回旧数据”。

[00:14:10–00:15:05](https://www.bilibili.com/video/BV1LQ4y127n4/?p=55&t=850) 课堂最后的选择依据是由谁管目录。要让引擎管理存储就用卷；要精确接入指定文件或目录就自己负责路径、权限和迁移。课堂的 `/tmp` 便于练习，正式数据还需持久位置和备份。
