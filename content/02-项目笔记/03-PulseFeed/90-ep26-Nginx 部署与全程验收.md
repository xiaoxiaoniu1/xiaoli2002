---
tags: [项目/Murmur, Go后端, 视频精讲]
---
# ep26 · Nginx 部署与全程验收

[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/00-原版学习地图与进度|原版学习地图]] · [[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/01-Go热身与跟练任务#D13 – D14 个性化视角与浏览器快速验收（不手敲前端）|D14 练习]] · [官网第 27 节](https://www.fiston.dev/learn/go-system-design-build-a-social-network-backend/ready-for-a-server) · [集末代码 eae2e6f](https://github.com/xiaoxiaoniu1/Murmur-Original/tree/ep26) · [对照上集](https://github.com/xiaoxiaoniu1/Murmur-Original/compare/ep25...ep26) · [先读 `deploy/nginx.conf`](https://github.com/xiaoxiaoniu1/Murmur-Original/blob/ep26/deploy/nginx.conf)

已经登录，点 Profile 能看到自己的个人页，统计栏写着 18 条帖子。把地址栏里的 `/u/user16726` 原样留着，按刷新，整页只剩 **404 Not Found**。数据还在吗？明明是同一个地址，为什么第二次连头像都画不出来？[20:08:31–20:09:53](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72511s)

先记下一个判断方法。浏览器向服务器要的可能是 **一份页面、一个程序文件或一份业务数据**。看地址栏只能知道人正在看哪里。打开开发者工具的 Network，按 Document、JS、Fetch/XHR 分开看，找到第一条收到错误内容的请求。本集用这个方法把 ep25 的应用搬出开发环境，再让一个已经点亮的心形按钮经历服务器拒绝、等待、重发和最终确认。

**快速定位**　[三类路径源码](https://github.com/xiaoxiaoniu1/Murmur-Original/blob/eae2e6f93f88e2205203c1877c99dc37a6ea8a34/deploy/nginx.conf#L49-L63) · [代理末尾的斜杠](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72407s) · [测传输字节](https://www.youtube.com/watch?v=FxtqnipBDFo&t=73055s) · [请求测试](https://www.youtube.com/watch?v=FxtqnipBDFo&t=73686s) · [两人点赞](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74232s) · [九部分回顾](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74498s)

## 一、关掉开发服务器后，谁来交付第一页

### 三个端口各自承诺什么

[19:55:27–19:56:59](https://www.youtube.com/watch?v=FxtqnipBDFo&t=71727s)　在 ep25，Vite 在 5173 提供网页。浏览器请求同源的 `/api/feed`，`web/vite.config.ts` 删去开头的 `/api`，代理给 8080 的 nginx，后者再选 Go 实例。这一集从停着的开发服务器开始。先把两个失败分开。

![同一台机器的两个入口](figures-murmur-26/m26-71793-ports.png)
[19:55:52–19:56:37](https://www.youtube.com/watch?v=FxtqnipBDFo&t=71752s) 8080 有 HTTP 正文，5173 的 curl 报连接失败，后者还没有 HTTP 状态码。

- `curl -s localhost:8080/` 得到 `404 page not found`。请求进了 nginx，又交给 Go。Go 有 `GET /feed` 等路由，却没有替网页准备的 `GET /`。补一个 Go 首页会改变原来 API 入口的职责。
- `curl -sS localhost:5173/` 返回 curl 错误 7，现场没有 Vite 在那里接连接。改 React 组件无法让一个关着的端口回答。
- 新增 8088，让浏览器用同一个协议、主机和端口取得页面和数据。前端一直写相对路径 `/api/…`。从 `http://localhost:8088` 打开网页，它就向这个来源发请求。若把脚本改成直访 8080，端口变了，浏览器就会按跨源请求处理。

### 从原版取一个可丢弃的练习目录

起点是 `origin/ep25`（`e618039`），终点是 `origin/ep26`（`eae2e6f`）。对照下面两个分支，无需切换自己正在写的分支。Go 按 `go.mod` 用 1.26.5 及兼容工具链，另备 Docker Compose、Node 24、npm、Bash、curl 和 jq。下例从含这两个远端分支的原版仓库根目录运行。请用尚未创建的练习目录名。

```bash
git diff --stat origin/ep25 origin/ep26
git worktree add --detach ../murmur-lab-26 origin/ep26
cd ../murmur-lab-26
git rev-parse --short HEAD
node -v
docker compose version
```

这个工作树已经有成品配置。想逐步重现课堂错误，可以在这个独立目录里暂时把第二个 `server` 缩成下文两行，再按章加回。想先跑通成品，可直接用第七章的三条命令，再回来看每一步的对照。**工作树只隔离文件，数据库、宿主机端口和已在运行的容器还要另查。** 练习限本机隔离环境。前六章假定已有和上集一样的种子数据，若从空库开始，请先按第七章启动并造数。特别是 `make seed` 会清空所指向的库，已有其他用途的数据库不能拿来试。

下文把课堂与本机验证分开。课堂用 Compose。本机验证用了原版前后两版网页、Chromium 151、带 gzip 的 nginx 1.30.7、Go API 和 worker 各一个、PostgreSQL 16.2 单库和 Redis 8.12。只在本机回环地址试不同配置，换掉容器路径和服务发现地址。Docker 引擎未运行，双 API、PG 17 主从及容器启动耗时以原片和配置为准。

### 把源程序编成可以按路径读取的文件

[19:56:59–19:58:31](https://www.youtube.com/watch?v=FxtqnipBDFo&t=71819s)　先看 `web/package.json`。`npm run build` 依次执行 `tsc -b && vite build`。前者按 TypeScript 项目引用检查，配置有 `noEmit`，发生错误就不会继续。后者把浏览器要执行的代码、样式和其他资源写进 `web/dist`。如果在练习目录单独做这一步，用下面这组命令。

```bash
(cd web && npm ci && npm run build && ls dist dist/assets)
```

![第一次打包的分项体积](figures-murmur-26/m26-71846-sizes.png)
[19:57:13–19:57:38](https://www.youtube.com/watch?v=FxtqnipBDFo&t=71833s) 课堂起点是 375.06 kB 的 JS 和 23.42 kB 的 CSS，右列是构建时的 gzip 估算。

![构建后的两层文件清单](figures-murmur-26/m26-71877-dist.png)
[19:57:38–19:58:22](https://www.youtube.com/watch?v=FxtqnipBDFo&t=71858s) 顶层有入口和图标，assets 下有七个字体文件、一份脚本和一份样式表，看不到独立的 gzip 文件。

从 `dist/index.html` 往下读。地址 `/assets/index-dT8lexYj.js` 来自入口里的模块脚本标签，应用启动后把 React 树挂到空的 `<div id="root">`。字体的七个分片对应不同字符范围，列出七份不代表每次访问都要下载全部。交付这批文件时，服务器按路径读字节就够了，浏览器负责执行，Node 只在构建时用到。这里的文件名来自 ep25，换版本要重新读入口。

### 文件在宿主机，nginx 在容器里

[19:58:31–20:00:39](https://www.youtube.com/watch?v=FxtqnipBDFo&t=71911s)　`deploy/nginx.conf` 中保留原来的 `http`、`upstream api` 和监听 8080 的 `server`，在它旁边起第二个。老师先试的最小版本如下。

```nginx
server {
    listen 8088;
    root /srv/web;
}
```

![端口发布和只读挂载](figures-murmur-26/m26-72037-volumes.png)
[20:00:00–20:00:43](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72000s) docker-compose.yml 原有 8080 和配置挂载都保留，新增 8088 和 web/dist 到 /srv/web 的映射。

拿一个脚本走一遍。宿主机 `8088:8088` 把连接送到容器的 8088。nginx 用 `root` 接上 URI，得到 `/srv/web/assets/index-dT8lexYj.js`。Compose 的 `./web/dist:/srv/web:ro` 让它读到宿主机 `web/dist/assets/index-dT8lexYj.js`。`:ro` 限制容器端的写入，宿主机的构建命令仍可刷新目录。无需将这份 JS 再复制进 Go 镜像。

[20:00:39–20:01:09](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72039s)　`make up` 实际执行 `docker compose up -d --build --wait`。端口和卷变了，Compose 要按新定义建 nginx 容器。老师特别说明，他课前在这台 Mac 上试时，每次构建都得到新镜像，API 和 worker 也会被重新创建。不能由此推出每改一行 nginx 配置都要重建后端。进程健康以后打开 8088，却只看见一片白。

### 自测

在隔离环境里，8080 能查到一个用户，`http://localhost:8088/dist/index.html` 可以下载，`http://localhost:8088/index.html` 却是 404。容器里有 `/srv/web/dist/index.html`，没有 `/srv/web/index.html`。配置仍是上面的 `root`。先改端口、代理还是目录？给出能排除两项的检查。

### 参考解答

先核对访问的 URL 和入口文件的相对位置。用 `curl -i localhost:8088/index.html` 和 `docker compose exec nginx ls /srv/web /srv/web/dist` 比较响应和目录。两个端口已有应答，直接索取入口也没经过 API。按路径拼接，现有配置找的是 `/srv/web/index.html`。若挂载多包了一层，把宿主机的 `web/dist` 直接挂到 `/srv/web`，改卷后再 `make up`。最后按新入口实际引用的 URL 查脚本。仅让 `/dist/index.html` 打得开仍可能让绝对路径 `/assets/…` 全部落空。

### 本章小结

从 TCP 连接、HTTP 应答、容器内文件到浏览器执行是四个检查点。现在文件能读，下一步要查浏览器为什么不执行它。


## 二、脚本能下载，为什么仍然白屏

### 先把 200 拆成状态、类型和内容

[20:01:09–20:02:28](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72069s)　页面上连登录框都没有。此时先查浏览器执行的第一个模块。`-I` 只向服务器要响应头，适合看类型和长度，不能凭它断言正文真是代码。下列命令在练习目录根部的同一个 Bash 终端执行，`W` 是网站，`A` 是网站下的 API，`J` 从这次构建的入口取，重新构建后要重算。

```bash
W=http://localhost:8088
A="$W/api"
script_url() {
  local path
  path=$(sed -n 's/.*src="\(\/assets\/[^"]*\.js\)".*/\1/p' web/dist/index.html | head -1)
  test -n "$path" && printf '%s%s\n' "$W" "$path"
}
J=$(script_url) && curl -sSI "$J"
curl -fsS --range 0-99 "$J"
```

![能取到的纯文本脚本](figures-murmur-26/m26-72102-plain.png)
[20:01:37–20:02:00](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72097s) 请求得到 200，长度为 375067，关键异常在 Content-Type 的 text/plain。

课上给镜像挂了自写的 `nginx.conf`。文件名有 `.js`，自写配置却没有包含镜像里的扩展名映射表。此时 HTML 能读到，模块响应落到了 `text/plain`。浏览器对 `type="module"` 做类型检查，拒绝执行。于是入口里用于挂载的节点一直空着。本机把这版配置单独跑在一个回环端口，Chromium 控制台明确报模块 MIME 类型错误，`#root` 的可见文字为空。这一步还轮不到数据库出错。

[20:02:28–20:03:47](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72148s)　在 8088 的 `server` 内、`root` 下加入 `include /etc/nginx/mime.types;`，让扩展名映射涵盖 JS、CSS、字体和 SVG。配置文件映射已经存在。先检查语法，再要求主进程读新配置，最后查实际响应。

```bash
docker compose exec nginx nginx -t &&
  docker compose exec nginx nginx -s reload
curl -sSI "$J"
```

![类型表生效后的脚本头](figures-murmur-26/m26-72236-javascript.png)
[20:03:28–20:04:05](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72208s) 类型改为 application/javascript，文件长度、Last-Modified 和 ETag 与上图相同。

终端的 `signal process started` 只说明发了信号。上图才说明新请求得到了正确的类型。新开一个没有旧缓存的浏览器上下文也能区分服务端错误与历史状态。

### 刷新后还是空白，检查谁在复用旧副本

[20:03:47–20:04:40](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72227s)　老师点刷新，仍白。对比上面两个头，`ETag` 都是 `"6b04125f-5b91b"`。在这份 nginx 静态文件实现里，标签来自文件修改时间和大小，后半段十六进制 `5b91b` 正好是十进制 375067。改了响应头映射，磁盘上的 JS 没变。浏览器可以带旧标签询问是否需要重新下载。

|请求|服务器答复|浏览器还需要什么|
|---|---|---|
|第一次取 JS|200，带正文和错误类型|保存过这份响应的客户端可能保留旧类型|
|普通 curl 查新头|200，带正确类型|curl 并没有带浏览器那份缓存的校验条件|
|带匹配的 `If-None-Match`|304，正文为空|复用原有正文，并用此次响应提供的字段更新缓存。若缺少新类型，旧字段可能留着|
|不使用原副本，重新完整获取|200，正确类型和正文|浏览器可以执行模块|

**这里是 304 Not Modified。** 英文字幕把两个 304 识成了 404。404 表示找不到目标，无法解释“沿用已有正文”。老师根据两次头部和刷新现象给出缓存解释，视频没有展示该次浏览器的完整网络记录。本机用同一文件先取错误类型下的标签，再向正确配置发条件 GET，确实收到 304、0 字节正文且未带 Content-Type。这个对照验证了机制。

可以在同一文件未变时用下列方法重现条件请求。先不要求 gzip，保持比较的是同一种表示。

```bash
tag=$(curl -fsSI "$J" | awk 'tolower($1)=="etag:" {sub(/\r$/, "", $2); print $2}')
test -n "$tag" && curl -sS -D - -o /dev/null -w 'body=%{size_download}\n' \
  -H "If-None-Match: $tag" "$J"
```

课堂用 `(cd web && npm run build)` 重写文件。相同源码可能得到相同文件名，写入时间变了，标签随之变，浏览器再请求可以拿到新的完整响应。若两次写入在同一秒且长度没变，标签也可能仍旧相同。排障时用禁用缓存的新请求交叉验证，别把重建当成修复 MIME 的办法。

![首次恢复的欢迎页](figures-murmur-26/m26-72289-welcome.png)
[20:04:40–20:05:10](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72280s) Join Murmur 和 Have a key 同时出现，说明入口、模块执行和前端初始路由都已经工作。

### 自测

另一次白屏时，`GET /assets/old.js` 得到 200、`text/html`，开头是 `<!doctype html>`，而当前入口里另一份脚本的类型正确。重载 MIME 映射能修好吗？如何确认？

### 参考解答

先检查 `web/dist/assets` 是否真的有 `old.js`。若不存在，比较该 200 的正文与 `index.html`。二者相同就说明服务器把失踪脚本当页面处理了。补映射无法把 HTML 变成 JS。检查旧入口从哪里来，同时让 `/assets/` 中的缺失文件返回 404。若文件实际存在、正文确实是 JS、类型却为纯文本，才回到本章的类型表检查。

### 本章小结

先对照真实正文和类型，再比较无条件请求与带校验条件的请求。欢迎页出现只验证了网页能启动。接下来按一次 Sign in，才会知道它能否和原来的后端对话。


## 三、同一个地址，谁决定它指向哪里

### 一次登录失败里有两层错误信息

[20:05:10–20:05:48](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72310s)　输入种子用户的密钥 `seed-token-16726` 并点 Sign in 后，表单下出现 Not Found。`web/src/features/auth/Welcome.tsx` 的 `signIn` 先把输入框里的值放到 Authorization 头，调用 `request<Me>('/me', …)`。`web/src/lib/api.ts` 在路径前加 `/api`。此时 nginx 只知道 `root`，就在容器里找 `/srv/web/api/me`。

![登录接口误入文件系统](figures-murmur-26/m26-72334-html-error.png)
[20:05:23–20:05:48](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72323s) 返回体里有 html 标签和 nginx 的版本号。即使不带登录头，这个响应也足以确认走错了地方。

正常的 Go 接口会返回 JSON。这里 `res.ok` 为假，`res.json()` 解析 HTML 失败，`catch` 给出空对象，拿不到 `error` 字段，只能用 `res.statusText` 构造 `ApiError`。这就解释了用户为何只看见两个英语单词。先修路径，再用同一把种子密钥验证身份。

### 给代理加一个斜杠会改变 Go 收到的请求

![代理的前缀和目标 URI](figures-murmur-26/m26-72424-uri.png)
[20:05:58–20:07:25](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72358s) 第一行匹配浏览器端前缀，选中行末尾的斜杠提供了替换用的 URI。

在 8088 的 `server` 里加下面这一段。`api` 指向既有的上游组，Compose 默认两个 API 实例各听容器内的 8081。这里没有再绕宿主机的 8080。

```nginx
location /api/ {
    proxy_pass http://api/;
    proxy_connect_timeout 1s;
    proxy_set_header Host $host;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    add_header X-Served-By $upstream_addr always;
}
```

[20:06:50–20:07:38](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72410s)　在这组普通前缀规则中，拆开 `GET /api/feed?cursor=1998692` 就能看清两种写法的差异。

|配置的结尾|如何形成上游路径|Go 收到的请求|
|---|---|---|
|`http://api/`|用 URI `/` 替换命中的 `/api/`，余下的 `feed` 接在后面|`GET /feed?cursor=1998692`|
|`http://api`|没有提供替换 URI，传原路径|`GET /api/feed?cursor=1998692`，现有路由表没有它|

同样的无尾斜杠写法在 8080 是对的，那里客户端本来就发 `/feed`。`proxy_connect_timeout 1s` 管的是向上游建连接，防止已经消失的实例让请求长时间等不到回答。它不会把正常工作的长连接每秒切断。Host 保留请求主机，转发地址链让 Go 的可信代理逻辑能按客户端 IP 限流。`X-Served-By` 把实际上游写回响应，`always` 让错误状态下也能检查。

[20:07:38–20:08:31](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72458s)　重载后按下面的次序逐步减少不确定性。`FAN` 留给后面的点赞实验。示例只用练习库公开的种子值。

```bash
FAN='Authorization: Bearer seed-token-2000'
ME='Authorization: Bearer seed-token-16726'
curl -fsS "$A/users/user16726" | jq .handle
curl -sSi "$A/me"
curl -sSi -H "$ME" "$A/me"
```

第一条走可匿名读的资料路由，课堂输出 `"user16726"`。本机只切换 `proxy_pass` 末尾斜杠，错误写法返回上游的纯文本 404，正确写法返回 200、`application/json`。后两条是跟练对照，已正确代理时预期分别是未认证 401 和含 id、handle 的 200。重载配置后，在仍保留输入的网页上再按 Sign in，成功回调将 handle 和 token 合存到 `murmur.session`，跳转首页。

### 站内点开和从收藏夹打开的顺序相反

![站内切换到个人页](figures-murmur-26/m26-72532-navigate.png)
[20:08:31–20:08:59](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72511s) 地址栏已是 /u/user16726。资料显示 18 帖、30 位粉丝、关注 10 人。

![刷新相同地址后的错误页](figures-murmur-26/m26-72555-refresh.png)
[20:08:59–20:09:53](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72539s) 地址栏没变，画面却从应用布局切换成 nginx 404。连 React 外壳都没拿到。

把开发者工具的网络记录设为跨导航保留，比较两次操作。假设登录还在，且资料未缓存。

|步骤|在已打开的首页点 Profile|粘贴地址或点浏览器刷新|
|---|---|---|
|最先工作的程序|已经运行的 React Router 拦截站内导航，更新历史记录|浏览器先请求 `GET /u/user16726` 这份 Document|
|谁解释 handle|`routes.tsx` 的 `u/:handle` 选中 Profile 组件|若 nginx 只找同名文件，404 到此结束，尚无代码解释参数|
|怎样拿到资料|`Profile.tsx` 同时准备 `/api/users/user16726` 和 `/api/users/user16726/posts?cursor=`|先要拿到入口、加载模块，路由器根据原地址恢复同一组件，之后才有这两个请求|
|谁显示“查无此人”|资料 API 回 404 时组件画出 Nothing here|入口都没拿到时只能看到 nginx 的 404|

[20:09:14–20:10:24](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72554s)　Vite 开发时已替单页应用做了入口回退。正式服务也要遵守同一约定。在 8088 里给普通页面定义下面的规则，重载后再从浏览器对同一 URL 刷新。

```nginx
location / {
    try_files $uri /index.html =404;
}
```

![修复后的同址刷新](figures-murmur-26/m26-72675-fallback.png)
[20:10:55–20:11:29](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72655s) 左侧是新增的 try_files，右侧仍是用户地址，头像与原来的统计重新出现。

[20:10:24–20:10:55](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72624s)　从左到右试。若 `$uri` 对应 `/favicon.svg` 这样的文件，就直接给文件。没有同名文件，再试 `/index.html`。它作为文件候选命中时，浏览器保留原来的用户地址，不会被 302 送回首页。两个文件都不存在就终止并返回 404。若去掉 `=404`，最后一个参数的角色变成内部重定向目标。空目录里对 `/index.html` 再跑相同规则，又转向自身，最后触发循环保护。讲者在课前试过。本机用两个空目录配置对照也分别得到 404 和 500，后者日志含 `internal redirection cycle`。

### 回退得太宽，又会吞掉哪类错误

![两条都不存在的路径](figures-murmur-26/m26-72735-two-misses.png)
[20:11:29–20:12:21](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72689s) 上方 /assets/nope.js 意外得到 200 和 HTML，下方经 /api/nope 返回 Go 的纯文本错误。

普通 `location /` 也匹配 `/assets/nope.js`。本机此时收到 776 字节的 HTML，恰好与入口一样。把这个响应传给模块加载器，又会看到类型错误。另一方面，`/api/nope` 同时匹配 `/` 和 `/api/`，这几条规则都是前缀匹配，最长的 `/api/` 胜出。请求真的到了 Go。下一章让 `/assets/` 也有自己的一条规则。

### 为什么没把所有响应的缓冲都关掉

[20:12:21–20:13:46](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72741s)　保持用户 16726 的个人页打开。找到那条播放列表帖，先确认另一个人还没赞过。下面按课堂在安静账户上取最新一条。若已有新的测试帖，先核对返回的作者和内容再选 id。

```bash
curl -fsS "$A/users/user16726/posts" | jq '.posts[0] | {id,handle,body,likes}'
P=$(curl -fsS "$A/users/user16726/posts" | jq -er '.posts[0].id')
test -n "$P" && curl -si -X POST -H "$FAN" "$A/posts/$P/like"
```

![老帖收到别人送来的赞](figures-murmur-26/m26-72756-sse.png)
[20:12:31–20:12:51](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72751s) 第一条的数量从 0 到 1，底部铃铛也到 1。心仍空着，当前登录者没有亲自点它。

此处浏览器和终端各用一条连接。user2000 的 POST 成功后结束。16726 早就打开的 `GET /api/live` 仍在接收数据。`internal/live/stream.go` 写 `Content-Type: text/event-stream`、`X-Accel-Buffering: no`，每次发送后调用 `Flush`。nginx 读这个上游响应头，单独为本次流关闭代理缓冲，其他响应仍可缓冲。课堂说他曾比较加与不加 `proxy_buffering off`，从点赞到事件都约为三分之一秒到一秒，包含后台任务轮询，不能把整段时间算作代理延迟。于是最终配置省下了影响整个 API 区域的一行。

### 自测

比较同一版网页的两个部署。第一个部署的 `/u/missing` 返回 Document 200，随后资料 API 返回 404，页面有导航和 Nothing here。第二个部署对同一地址返回的第一条 Document 就是 404，之后没有 API 请求。先让哪一位查 nginx？如何证实？

### 参考解答

先查第二位所在入口。直接索取用户地址和 `/index.html`，比较状态、类型和正文，确认服务是否有入口文件并命中了回退。第一位的路由和脚本已经运行，应用能识别资料接口的 404。用已知存在的用户再查资料，若该用户正常，先核 missing 这个名字。若所有用户都返回上游纯文本 404，再查代理替换后的路径。把业务 404 一律改发首页会让前端收到无法当作资料解析的 HTML。

### 本章小结

先分清“谁发起了什么请求”，再问“谁有权解释这个路径”。nginx 选文件或转发，浏览器路由器选组件，Go 按方法和路径选处理函数。三个地方都能出现 404，第一条失败请求最能区分它们。


## 四、浏览器能把哪个文件留一年

### 一份小入口怎样决定下一次加载哪套程序

[20:13:46–20:15:09](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72826s)　最初 `curl -I` 看得到 Last-Modified 和 ETag，这两个值能用来问“还一样吗”。没有显式新鲜期时，缓存也可能根据时间做启发式判断。老师希望明确规定，哪些东西以后可以直接用，哪些每次都要问。

![从文件名推缓存策略](figures-murmur-26/m26-72990-cache-pair.png)
[20:16:03–20:16:38](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72963s) 第一列是对象，第二列说明名字何时变，最后一列给策略。最后一行把一次部署解释为入口改指新文件。

[20:15:09–20:16:03](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72909s)　设第一次访问读到入口 H₁，里面写着 `A.js`。第二次发布入口 H₂，改指 `B.js`。如果入口在一年内都可直接复用，下一次到访仍会从 H₁ 读出 A，B 根本得不到请求。反过来，把长缓存给带构建指纹的文件，要求入口每次复用前向服务器验证，就有机会先发现 H₂，再取 B。相同的字体文件可以继续使用。

把第三章的普通页面规则改成下面这样，并在同一级加入资源规则。

```nginx
location / {
    try_files $uri /index.html =404;
    add_header Cache-Control "no-cache";
}
location /assets/ {
    add_header Cache-Control "public, max-age=31536000, immutable";
}
```

- `no-cache` 允许保存，但复用前要验证。入口没变可以得到 304，变了就再取 200。要禁止保存用的是 `no-store`。普通页面地址回退到同一个入口，也得到前一种约束。
- `public` 允许共享缓存保存。`365 × 24 × 60 × 60 = 31,536,000` 秒，`max-age` 给出新鲜期，`immutable` 表示在此期间该 URL 的内容应保持不变。它没有要求浏览器腾出空间存足一年。发布时不可把不同程序覆盖到同名的长缓存 URL。
- `/assets/` 继承 `root`，不走同级 `location /` 的 `try_files`。找不到脚本就由静态文件处理返回 404。这里没有给 `add_header` 加 `always`，不要推断一次 404 也会被这条规则缓存一年。

![两种 URL 的实测缓存头](figures-murmur-26/m26-73026-cache-headers.png)
[20:16:38–20:17:18](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72998s) 同一服务器上真实脚本给 public 和一年，用户页面给 text/html 和 no-cache。

### 构建报告里的 gzip 和线上传输相差多少

[20:17:18–20:18:26](https://www.youtube.com/watch?v=FxtqnipBDFo&t=73038s)　首先用 `curl -sSI "$W/assets/nope.js"` 确认错误资源已回到 404。然后像课堂那样，拿同一个 JS 做 GET。`-o /dev/null` 只是把已下载的正文丢弃，`size_download` 计的是响应体字节，不含响应头。不能用只查头的 `-I` 替代。

```bash
measure_js() {
  curl -sS -o /dev/null -w '%{http_code} %{size_download}\n' "$@" "$J"
}
measure_js
measure_js -H 'Accept-Encoding: gzip'
```

课堂用未开启压缩的 ep25 脚本测得两次 `200 375067`。若直接用 ep26 成品，gzip 已打开，第二次本来就应更小。客户端报“我能解 gzip”并不会启动服务端压缩。[20:18:26–20:19:15](https://www.youtube.com/watch?v=FxtqnipBDFo&t=73106s)　在 8088 的 `server` 中加入下面两行，重新检查并重载 nginx，再运行第二个 GET，同时查 `Content-Encoding`。

```nginx
gzip on;
gzip_types text/css application/javascript;
```

nginx 的 gzip 已包括 HTML，额外列出 CSS、JS。字体用 WOFF2，已经压缩，`text/event-stream` 也没有入选，实时流沿用第三章的交付方式。把设置放在这一个 `server` 内还可以保持 8080 的行为不变。

![同一文件三次下载的正文字节数](figures-murmur-26/m26-73172-wire.png)
[20:19:15–20:19:40](https://www.youtube.com/watch?v=FxtqnipBDFo&t=73155s) 读最左侧的输出。先两次 375067，重载后是 138147。上方还有错误资源修复后的 404。

原声约 13.8 万，字幕的 14.8 万与终端不符。按终端算，单次省 `375067 − 138147 = 236920` 字节，占原来的 `63.17%`，还要传约 `36.83%`。这和打包报告里的 118.06 kB 有差距。课堂指出 nginx 默认用偏重速度的第 1 级，而构建工具报告的是另一种压缩条件下的估计。对这些很少需要重新传输的资源，老师接受了这个取舍。不能拿单个脚本的比例推断整页提速 63%。

本机重复以上对照，ep25 的 JS 也得到 375067、375067、138147。用 gzip 解码最后一份，逐字节与未压缩正文相符。ep26 最终产物又单测了一次，JS 是 375235 → 138219 字节，CSS 是 23453 → 6222，抽查一份西里尔扩展字体仍是 25960 字节，没有 gzip 编码。版本变了，先看响应码，再比较同版本、同资源。

### 把构建变成一条可重复的命令

![Makefile 的构建目标](figures-murmur-26/m26-73290-make.png)
[20:19:41–20:21:38](https://www.youtube.com/watch?v=FxtqnipBDFo&t=73181s) 已有名为 web 的目录，.PHONY 明确让 make 把 web 当作每次都要执行的动作。

从项目根目录执行 `make web`，配方为 `cd web && npm ci && npm run build`。同一行的 `&&` 保证前一步成功才继续。若分成 Makefile 的几行单独执行，下一行可能又回到根目录。`npm ci` 按提交的锁文件重装依赖，依赖声明与锁不一致就应当查明原因。课堂提到与 ep19 相同的 fsevents 提示，接下来构建实际完成了。

观察这三种改动应当用什么命令。

|改了什么|为什么|怎样使改动可见|
|---|---|---|
|宿主机端口映射或卷|旧容器没有新映射|`make up` 后查实际入口|
|已挂载的 nginx 配置|运行中的进程仍用已读入的规则|容器里 `nginx -t`，再 `nginx -s reload`，再测 URL|
|网页源码|nginx 服务的仍是旧构建|`make web` 后重取入口和它的资源，刷新浏览器|

Vite 清理并重填当前项目内的输出目录，目录本身还在，挂载仍有效。课堂没有重启 nginx 就再次读到首页 200。这还不保证构建瞬间所有文件同时就位。补充考虑真实发布，先放新资源，确认可读，再切入口并留一段旧资源的可用期，可以照顾尚未更新的页面。

### 自测

浏览器已保存 H₁ 与 A，A 仍新鲜。某次部署把入口改成 H₂，但 B 上传失败。下次普通访问时 H₂ 正确返回 200，脚本地址返回 404。清浏览器缓存能修好吗？如果错误地址反而得到 200、HTML，又多暴露了什么？

### 参考解答

查 H₂ 的脚本 URL，再对着服务器上的实际文件列表找 B。A 与 B 是不同的缓存键，浏览器不会自动猜该用 A。补齐匹配的 B 或回到仍有完整资源的入口，验证脚本类型、响应体和启动结果。清缓存不会创造缺失文件。若错地址回 200 HTML，还需修复资源路径被页面回退吞掉的问题，否则监控只统计状态码会误报健康。

### 本章小结

入口负责发现新版本，指纹文件负责复用，gzip 只在确实要传正文时节省字节。页面到达以后，每一次点赞和读列表还有另一种预算。


## 五、一次点赞收到 429，重发会不会多写一条

### 先让旧界面真的失败

![用户的令牌桶](figures-murmur-26/m26-73319-budget.png)
[20:21:38–20:22:05](https://www.youtube.com/watch?v=FxtqnipBDFo&t=73298s) 三行分别给出桶容量、补充速度和取不到令牌时的响应。20 和 60 的单位不同。

`cmd/api/main.go` 为每个用户配置容量 20、每分钟补 60 的桶。满桶能连续拿走 20 个，之后平均每秒补 1 个，空闲时最多积到 20。它不会在每分钟整点重新发一批。这个“令牌”是一份请求额度，与证明身份的 Bearer token 是两个东西。用户在两个标签页发来的请求可以竞争同一份额度。

[20:22:05–20:22:41](https://www.youtube.com/watch?v=FxtqnipBDFo&t=73325s)　课堂先用还没加等待逻辑的网页登录 16726，再在另一个终端消费相同账户的预算。若要从成品配置重现旧界面，先保存自己的工作，**只在新建的、没有个人改动的练习目录**把 `web/src/lib/api.ts` 换成 ep25 的文件再构建。测试文件也可一并取 ep25 版。保留 8088 的服务器设置。做完旧版对照后用 ep26 的两个文件恢复并重新构建。若只验证最终行为，直接用 ep26。

下面是课堂循环的本机跟练写法，只对自己的隔离服务使用。在执行循环的终端单独定义变量，先让网页停在首页。一轮用来数响应，另一轮可用 Ctrl-C 提前结束。

```bash
A=http://localhost:8088/api
ME='Authorization: Bearer seed-token-16726'
for i in $(seq 600)
do
  curl -sS -o /dev/null -w '%{http_code}\n' -H "$ME" "$A/me"
  sleep 0.05
done | sort | uniq -c
```

![旧版点第一颗心](figures-murmur-26/m26-73367-undo.png)
[20:22:41–20:23:00](https://www.youtube.com/watch?v=FxtqnipBDFo&t=73361s) 指针在第一帖的空心 0 上，底部已经出现点赞没有成功的提示。乐观结果被复原。

![相同预算下打开铃铛](figures-murmur-26/m26-73389-notice.png)
[20:23:00–20:23:23](https://www.youtube.com/watch?v=FxtqnipBDFo&t=73380s) 通知读取碰到同样的限制，页面显示 Too many requests 并提供 Try again。

![从终端读两列频数](figures-murmur-26/m26-73409-totals.png)
[20:23:23–20:23:39](https://www.youtube.com/watch?v=FxtqnipBDFo&t=73403s) 左列是出现次数，右列才是 HTTP 状态码。循环中的 71 次成功和 529 次拒绝刚好合计 600。

核算一下。循环拒绝比例 `529 / 600 ≈ 88.17%`。若初始满桶、只有这一桶给这批成功请求提供额度，那么 T 秒内最多放行约 `20 + T` 次。71 次至少需要补约 51 份。`600 × 0.05 = 30` 秒只是主动睡眠总和，还有进程启动、网络、服务处理和浏览器竞争。不能拿 30 秒当成精确墙钟时间，也不能拿 71 当成固定预期。循环只统计命令行的 `/me`，没有统计那两次网页操作。

### 先查 Go 在哪里拒绝，再决定能否重试

[20:26:26–20:27:09](https://www.youtube.com/watch?v=FxtqnipBDFo&t=73586s)　点赞是 `POST /posts/{id}/like`。如果第一次已经写完，第二次再执行可能有副作用。为判断这个项目的 429 意味着什么，先在 `cmd/api/main.go` 查注册，再把包装函数由外往内展开。

![从 writes 展开到用户限流](figures-murmur-26/m26-73635-order.png)
[20:26:34–20:27:23](https://www.youtube.com/watch?v=FxtqnipBDFo&t=73594s) 第 120 行是 Auth 包着 Limit，第 124 行才把记录写者和调用业务函数的代码交给 authed。

```text
客户端 POST /api/posts/P/like
→ nginx 替换路径 → POST /posts/P/like
→ 按 IP 限流 → 路由匹配 → writes(l.Like)
→ u.Auth 认出用户 → 按用户限流
→ reads.Wrote 标记该用户接下来的读优先走主库
→ l.Like 开启事务
```

在 `internal/ratelimit/middleware.go` 中，取额度失败有两条分支。限流器本身无法作答时返回 503。成功判定为额度不足时，`math.Ceil(res.RetryAfter.Seconds())` 向上取整，设置 `Retry-After`，写 429 和 `{"error":"too many requests"}`，随即返回。比如剩 0.23 秒补足，头里给 1。只有放行才执行 `next(w,r)`。本例的 429 因而没有进点赞事务。请求本身仍可能花掉外层额度，不能解释为服务器什么也没做。

再看 `internal/likes/likes.go`。第一次有效赞在事务里写入 `likes(post_id,user_id)`、通知任务、`like_deltas` 的 +1。重复赞同一帖时，唯一约束配合 `on conflict do nothing`，若影响 0 行就直接返回，不会再投一次任务或再加 1。成功的 HTTP 响应为 204。这里有两道独立保证。限流拒绝发生在业务之前，点赞本身还对相同用户和帖子去重。后一个性质不能推广给发帖。**若是提交后网络断开，客户端没有收到响应，就不能把它当作确定未执行的 429。**

### 把等待放进一次业务调用内部

[20:23:39–20:25:22](https://www.youtube.com/watch?v=FxtqnipBDFo&t=73419s)　改 `web/src/lib/api.ts`。在文件顶部导入 `import { toast } from './toast'`。老师先写调用，出现未导入的红线，回到顶部补完。给泛型函数 `request<T>` 加第三个参数 `waits = 2`。把下面的分支放在 `await fetch` 之后、普通 `if (!res.ok)` 之前。这里复用上集按毫秒等待的 `sleep`。

![重试分支的准确位置](figures-murmur-26/m26-73533-request.png)
[20:24:29–20:25:48](https://www.youtube.com/watch?v=FxtqnipBDFo&t=73469s) 高亮行把响应头转成秒数，下一次调用保留 path、json、init，只减去一次可用等待。

```ts
if (res.status === 429 && waits > 0) {
  const wait = Number(res.headers.get('Retry-After')) || 1
  toast(`Busy moment. Trying again in ${wait}s.`)
  await sleep(wait * 1000)
  return request(path, { json, ...init }, waits - 1)
}
```

`path` 仍是 `/posts/P/like`，每次进入函数才补一次 `/api`。`init` 保留方法等选项，原有 `json` 会重新序列化，认证头由当次会话重建。`return` 将内层 Promise 的最终结果交回最外层。若漏写它，外层可能继续把第一次的 429 当最终错误抛出。这里的调用方使用可重新构造的参数，不应直接拿去重播只能消费一次的上传流。

|响应头|`Number` 结果|原代码采用的秒数|
|---|---|---|
|`"3"`|3|3|
|没有这个头，`get` 返回 `null`|0|1|
|`"0"`|0|1|
|一段 HTTP 日期文本|`NaN`|1|

实测 JavaScript 中，日期文本转数字得到 `NaN`，课堂把这个结果也口述成了零。二者都使 `|| 1` 取右边，所以这里现象相同。负数会直接穿过这个表达式，日期也没有被解析成未来时间。这段代码依赖自家服务给出向上取整的秒数。

[20:25:28–20:26:26](https://www.youtube.com/watch?v=FxtqnipBDFo&t=73528s)　重试的时间听服务端的，次数由产品决定。另一标签页可能先拿走刚补的那份额度。第一次没抢到还可以再等，第三次仍失败就让人看到原因。等待中用轻提示说明按钮没有卡死。`lib/toast.ts` 对仍在显示的相同文字去重，只留最近三条，每条约 4 秒后移除。因此两次同为 1 秒的等待，屏幕可能只有一条提示。

[20:27:09–20:27:30](https://www.youtube.com/watch?v=FxtqnipBDFo&t=73629s)　`web/src/main.tsx` 对查询仍然规定，`ApiError` 且状态码小于 500 时不由 TanStack Query 再试。这里的等待发生在 `request` 内。点赞的 `useMutation` 也只启动一次，`onMutate` 把列表里的心先改成实心、数值加一，内部多发两次 HTTP 不会再加两遍。最后失败才由 `onError` 恢复旧帖。另有 `lib/stream.ts` 自己的重连循环，长连接不受此处两次等待限制。

### 自测

一次点赞依次收到 429（头为 3）、429（无头）、204。忽略网络耗时。从点击到最后一次发出过了多久？一条原本 5 赞、自己未赞的帖子会怎样变化？把最后一次响应换成 429，再算一次。

### 参考解答

在 0、3、4 秒发出三次，进入函数时 `waits` 依次为 2、1、0。点击时本地先从 5 变成 6，等待中保持 6。204 没有正文，`request` 正常返回，页面保留 6。后台稍后汇总，立即读副本仍可能看到旧计数。若第三次也是 429，条件中的 `waits > 0` 已不成立，走 `ApiError` 和回滚，回到空心 5。这三次被限流挡住，查当前用户与帖子对应的 `likes` 应为 0 行。不要把两次等待数成总共两次发送。作为对照，假如前端和代理各自都把同一种失败最多尝试三次，那么最坏会有 `3 × 3 = 9` 次上游请求。本集没有给代理配置这样的 429 重试。

### 本章小结

重试需要知道上一次在哪一步停下。服务器用控制流确定哪些业务操作还没做，前端用剩余次数限制等待，再让界面只处理一次最终结果。


## 六、怎样证明程序等够了，又知道何时停

### 在测试里把时钟停在重发前

[20:27:30–20:29:08](https://www.youtube.com/watch?v=FxtqnipBDFo&t=73650s)　`web/src/lib/api.test.ts` 原本已经能替换全局 `fetch`。新增导入 `getToasts`，在 `afterEach` 里恢复全局对象、`vi.useRealTimers()` 并清掉 localStorage。每个新测试先 `vi.useFakeTimers()`。第一个例子给 `POST /posts/1/like` 预设两次响应，先是带 `Retry-After: 3` 的 429，再是没有正文的 204。

```ts
const busy = new Response(null, {
  status: 429,
  headers: { 'Retry-After': '3' },
})
const fetch = vi.fn()
  .mockResolvedValueOnce(busy)
  .mockResolvedValue(new Response(null, { status: 204 }))
vi.stubGlobal('fetch', fetch)
```

![保存 Promise 再拨动假时钟](figures-murmur-26/m26-73811-fake.png)
[20:29:08–20:30:26](https://www.youtube.com/watch?v=FxtqnipBDFo&t=73748s) 第 54 行先取 done。到 2900 ms 只应发过一次，读提示文本后再走 100 ms，等待完成并检查第二次调用。

这里有一个常见死等。若开头直接 `await request(…)`，它在等 `setTimeout`。假时钟又在等测试的下一行去推进，下一行到不了。正确顺序是先保存 Promise，再用 `await vi.advanceTimersByTimeAsync(2900)` 让时钟和异步回调向前走。此时 `fetch` 次数为 1，`getToasts().map(t => t.text)` 应只有 `Busy moment. Trying again in 3s.`。再推进 100 ms，等 `done`，调用总数应当为 2。

**补充实验，检查断言到底证明了什么。** 假设事件按整数毫秒调度，第二次调用发生于 t。单看这两个观测点，能推出 `2900 < t ≤ 3000`，还不能推到 `t = 3000`。在临时副本里把 `sleep(wait * 1000)` 故意写成 `sleep(wait * 999)`，其余不动。实验结果如下。

|实现和观察点|第二次调用的目标时刻|只跑 api.test.ts 的结果|
|---|---:|---|
|错实现，先 2900 后 100|2997 ms|4 项全过，提前 3 ms 未被发现|
|错实现，先 2999 后 1|2997 ms|3 过 1 失败，2999 ms 时期望 1 次，实际 2 次|
|恢复乘 1000，仍先 2999 后 1|3000 ms|4 项全过|

在练习副本中只改上述两处就能复验，运行 `(cd web && npm test -- --run src/lib/api.test.ts)`。测试后恢复原文件。这个观察只针对受控时钟，浏览器真请求还包括往返和调度开销。要排查用例间干扰也要留意，`afterEach` 没有清空模块里的 toast 数组，切回真实时钟不能代替清掉已显示的消息。

### 一直有人抢走额度时，错误会不会被隐藏

![第二个用例让每次请求都失败](figures-murmur-26/m26-73917-limit.png)
[20:30:26–20:32:00](https://www.youtube.com/watch?v=FxtqnipBDFo&t=73826s) busy 是返回新 Response 的函数。没有等待头，两次各等一秒，2000 ms 时应收到最终的 429 并记录三次 fetch。

每次都造一份新响应，避免复用已经读过的响应体。`request<never>('/feed')` 表达该测试不期待成功值。立即接上 `.catch((e: ApiError) => e.status)`，把拒绝转为一个能断言的状态码，避免假时钟推进时出现无人处理的拒绝。两次没拿到头都回退一秒，第三次拒绝不再睡。只测最终 429 会放过“第一次就报错”的实现，所以还要查总次数为 3。

![首轮全套测试结果](figures-murmur-26/m26-73928-tests.png)
[20:32:00–20:32:15](https://www.youtube.com/watch?v=FxtqnipBDFo&t=73920s) 终端给出 3 个文件，15 项通过。上集实测 13 项，本集正好增加两项。

字幕里的“以前 14 项”与分支增量不符。核对前后文件和实跑结果，`13 + 2 = 15`。再在根目录运行 `make web`。测试运行的是源码，已经打开的旧页面需要加载新构建，先核实新入口的脚本名再做下面的对照。

### 同一个页面做两次相反的实验

[20:32:14–20:32:57](https://www.youtube.com/watch?v=FxtqnipBDFo&t=73934s)　回到首页，用第五章的循环再次占用同一用户的额度。循环不停时点第二颗心，等到失败。接着点第三颗心，立刻停掉循环，让下一份额度留给网页。最后刷新。最好用尚未点过赞的两条帖子。比较等待时的画面与刷新后留下的结果。

![第二帖最终失败](figures-murmur-26/m26-73981-twice.png)
[20:32:57–20:33:22](https://www.youtube.com/watch?v=FxtqnipBDFo&t=73977s) 第二条谈到书的帖子的心已回到 0，Busy moment 和最终失败提示同时可见。较早的提示还没到自动撤下的时间。

![按第三颗心后立即停止循环](figures-murmur-26/m26-74008-short.png)
[20:33:22–20:33:40](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74002s) 播放列表这条已显示实心 1，仍有等待提示。这一刻单凭实心尚不能证明服务器接受了赞。

![从服务器重读后的结果](figures-murmur-26/m26-74031-confirmed.png)
[20:33:40–20:33:59](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74020s) 刷新后第二帖仍是 0，第三帖仍是实心 1，和上图的预测一致。

**本机对照。** 为使竞争可控，沿用前几讲的隔离库，放宽外层 IP 桶，保留用户桶的 20 和每分钟 60。在浏览器真正送出指定的点赞请求前，用同用户的真实 `GET /api/me` 消耗到 429，再放行原来的请求。对持续竞争组做三次，对短暂竞争组只做第一次。所有点赞响应都来自 Go。记录请求、`aria-pressed` 和数据库行数。这里的测试帖 id 与视频不同。

|版本与条件|真实响应序列|页面和存储证据|
|---|---|---|
|ep25 界面，第一条 2000004|429|立即提示失败。此时点铃铛，另一次读取出现 That didn't load|
|ep26，第二条 2000003 持续竞争|429 → 429 → 429|相邻响应约隔 1008、1007 ms。等待中为按下状态，最后复原，点赞记录 0 条|
|ep26，第三条 2000002 停止竞争|429 → 204|相隔约 1011 ms。点赞记录 1 条，刷新后仍按下，标签为 Like, 1 so far|

直接查关联表能绕开异步计数的延迟。若在自己的 Compose 练习库复做，先从 Network 里的 `/posts/数字/like` 取两条真实 id，再在该库里运行下面的只读查询，替换示例值。用左连接才能把“完全没有匹配的赞”显示成 0。

```sql
WITH wanted(post_id) AS (VALUES (2000003), (2000002))
SELECT w.post_id, count(l.user_id) AS mine
FROM wanted w
LEFT JOIN likes l ON l.post_id = w.post_id AND l.user_id = 16726
GROUP BY w.post_id
ORDER BY w.post_id;
```

### 自测

假设服务要求等 2 秒，测试在 1900 ms 看到一次请求，推进到 2000 ms 看到两次。若错实现总是提前 50 ms，它能通过吗？再设计一个能排除无限重试的检查。

### 参考解答

错实现会在 1950 ms 重发，两个观测点完全相符。将第一处改为 1999 ms，先检查仍是 1 次，再走 1 ms，检查 2 次。另做每次都返回带 2 秒头的 429 的用例。0、2000、4000 ms 各有一次请求，第三次应使外层 Promise 以 429 结束。再拨 2000 ms 仍是 3 次。只数到 4000 ms 的第三次而不检查 Promise，可能漏掉仍在等第四次的错误实现。

### 本章小结

假时钟检查时间边界和停止条件，真实服务检查拒绝和写入，刷新验证页面能从服务器恢复。三者回答的是不同的问题。


## 七、从一份新代码到一条可以读回的通知

### 先允许出现一次正常的 404

[20:34:00–20:34:45](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74040s)　课堂先 `make down`，模拟刚克隆下来还没有 `web/dist` 的状态。`docker compose down` 在这里保留数据卷，`web/.gitignore` 则让 `dist` 和 `node_modules` 都不随代码入库。两个状态独立。跟练时从第一章新取出的、尚未构建的 ep26 目录开始即可，不用删自己原有的目录。

原版需要宿主机的 5432、6379、8080、8088、9090 和 3000 等端口可用。检查 Compose 项目、数据库连接和网络，确保它们指向这套专用练习环境。默认配置会发布端口并启用方便教学的服务，只在隔离环境运行。若先前已用本篇做实验，另起一次全新练习时先停原练习栈，已有数据要保留就别重新灌库。

```bash
docker compose config --services
make up
make ps
curl -sSI http://localhost:8088/ | head -1
```

`make up` 拉起数据库、从库、Redis、API、worker、nginx 和监控。健康检查能过，空的挂载目录仍然没有入口，因而此时 8088 返回 404 正合预期。若已经构建过则可能直接是 200。接下来两条里，**第一条仅在已确认可清空的专用练习库执行一次**。`cmd/seed/main.go` 会截断用户、帖子、关注、任务、点赞、计数增量和通知等表。它不负责生成网页。

```bash
make seed
make web
curl -sSI http://localhost:8088/ | head -1
```

![先看空目录应答再读种子输出](figures-murmur-26/m26-74109-seed.png)
[20:34:45–20:35:28](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74085s) 终端先显示 404，再显示 seed 的三组行数和耗时。关注关系是 4772667 条。

老师用 `go run ./cmd/seed --users 100000 --seed 1`。用户 100000 行用 5.3 秒，关注 4772667 行用 125.6 秒，帖子 2000000 行用 36.4 秒。合计 167.3 秒，约 2 分 47 秒，视频把这段等待剪短了。口述 480 万是约数。

![构建完成后再查同一个地址](figures-murmur-26/m26-74140-served.png)
[20:35:28–20:35:48](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74128s) 第二次查首页变成 HTTP 200。中间没有重启 nginx。此刻的脚本名稍后还会改变。

`make up → make seed → make web` 是 README 给出的完整演示顺序。使首页从 404 变成 200 的是第三步。反过来，只做第一步和第三步，页面能画出来也无法保证有种子用户可登录。要检查浏览器是否真正脱离 Vite，确认所有请求都在 8088 下，并让 5173 保持关闭。

### 不重置数据库也能试通的两个请求

用已有的练习环境做最小验收，服务和构建就绪即可。`curl -i http://localhost:8088/u/alice` 预期先得到 200 和入口 HTML，即便没有 alice 这个用户。`curl -i http://localhost:8088/api/me` 不带认证头，按 `cmd/api/main.go` 的 `authed(pr.Me)` 应得到 401 与 JSON 错误 `missing bearer token`。若两条都连不上，先查 `make ps` 和端口映射。若只有第一条返回服务器的 404，查入口文件和回退规则。两条都符合预期再做身份相关实验。

### 新用户怎样从空首页读到第二页

[20:35:48–20:36:20](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74148s)　之前的浏览器还记着 16726。点 Sign out，删除本地会话并重新进入 `/welcome`，原页面的查询缓存和长连接随之退出。输入 `river_reads`，按 Create account。若这个名字已在自己的测试库里用过，换一个未占用的名字，后文的查询路径同步改。`POST /api/users` 成功为 201，页面展示一次新的登录密钥。保管好再点 Continue。这里不展示密钥本身。

![新账户的首屏](figures-murmur-26/m26-74178-empty.png)
[20:36:07–20:36:30](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74167s) 主栏写着 Your feed is quiet，右栏却有 Live 和三个推荐账户。实时连接正常与首页没有帖子可以同时成立。

[20:36:20–20:36:42](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74180s)　此时还没有关注关系。主栏和右栏各放一个 Suggestions 组件，查询键都是 `['suggestions']`。本机打开首页时记录到一次推荐请求。依次关注列表中的 user1、user2，查看每次点击的后果。

|动作|请求与持久状态|当前页面|
|---|---|---|
|点第一个 Follow|`POST /api/users/user1/follow` 得到 204，数据库增加一条关注边|`FollowButton.tsx` 令资料、推荐和首页查询失效，活动查询重新拉取，空态消失|
|再点下一个|`POST /api/users/user2/follow` 得到 204，自己的关注数到 2|以两人的帖子重新组成第一页，右侧推荐换为其他人|
|翻到页尾|`More.tsx` 的 IntersectionObserver 看到按钮进入视口，也可手按 Load more|以上一页 `next_cursor` 请求下一页，再把新页接到现有列表|

本机用先前同种子、后来又写入几条测试数据的库复验。新用户 id 为 100002，页面文章数依次是 0、20、20。第二次关注后重新取第一页，所以仍然 20。滚到页尾发出 `GET /api/feed?cursor=1998692`，这次变成 40。按自己的响应取游标，它表示帖子的边界，不能把页号 2 填进去。

### 让另一个人证明这条帖真的存在

![原例的首帖与余量](figures-murmur-26/m26-74210-composer.png)
[20:36:39–20:36:53](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74199s) 输入框中的原文为 `Hello, Murmur. This is my first post.`，剩余 243。下面第一、第二条分别来自 user1、user2。

正文含空格和标点共 37 个字符，`280 − 37 = 243`。点 Post，`Composer.tsx` 发送 `POST /api/posts`，JSON 中的 `body` 就是上面这句话。Go 在同一事务里保存帖子并排入分发任务，成功后回 201。浏览器清空输入框，使自己的发帖列表失效。首页读的是关注对象，作者没有关注自己。自己刚写的帖子没有插到首页最上方，完全可能已经写成功。[20:36:53–20:37:16](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74213s)

在本机练习终端恢复变量，先看列表，再取最新的帖子 id。下面假定只有这一位测试者在用新账户，且刚发的就是最新一帖。

```bash
A=http://localhost:8088/api
FAN='Authorization: Bearer seed-token-2000'
author=river_reads
curl -fsS "$A/users/$author/posts" | jq '.posts[0] | {id,handle,body}'
P=$(curl -fsS "$A/users/$author/posts" | jq -er '.posts[0].id')
test -n "$P" && curl -si -X POST "$A/posts/$P/like" -H "$FAN"
```

![当前用户留在首页时收到赞](figures-murmur-26/m26-74239-like.png)
[20:37:09–20:37:33](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74229s) 首页仍是关注对象的帖子，底部却出现 user2000 的点赞消息和数字 1，通知无需等待用户进入个人页。

本机这次写入 `P = 2000005`，从作者列表再次取到相同 id，首页中这段文字匹配数为 0。另一身份的 POST 收到 204。接下来追踪的是两类编号。点赞引用的是**帖子 id**，通知列表的阅读位置使用**通知 id**。

1. `internal/likes/likes.go` 保存赞与任务，worker 处理通知。`GET /api/live` 收到 like 事件，`useLive.ts` 用 actor 生成提示、未读缓存加一、更新已缓存的同帖计数，并让通知列表失效。
2. 点铃铛，`GET /api/notifications?cursor=` 加载列表。`Notifications.tsx` 发现最新一条仍标未读，发 `POST /api/notifications/read`，本次 JSON 为 `{"up_to":123}`。成功回 204，未读缓存清零。刚打开的那行可以继续留着底色，让人看清哪一条是新的。
3. 数据库读回的用户、已读位置、通知 id、点赞人、帖子、关注边数和该帖赞数依次为 `100002、123、123、2000、2000005、2、1`。这里只报告本次实验。新库里不要照抄 123 或 2000005。

![读过后仍能辨认新消息](figures-murmur-26/m26-74262-read.png)
[20:37:36–20:37:45](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74256s) 通知行显示点赞者和原文，左侧铃铛已无数字。底色和当前未读总数属于不同的界面状态。

可在隔离库执行下面的只读核对。若刚发帖还没有人点赞，内连接暂时没有结果，先回到作者列表确认帖存在，再查点赞、任务和通知。

```sql
SELECT u.id, u.seen_notification, n.id AS notification_id,
       n.actor_id, n.post_id,
       (SELECT count(*) FROM follows f WHERE f.follower_id = u.id) AS following,
       (SELECT count(*) FROM likes l WHERE l.post_id = n.post_id) AS likes
FROM users u JOIN notifications n ON n.user_id = u.id
WHERE u.handle = 'river_reads'
ORDER BY n.id DESC LIMIT 1;
```


### 补充排障，读者点了赞，作者没看到通知

不想造数时也可以用两个互不共享存储的浏览器会话，各注册一个测试账户。让读者关注作者，等作者发一条新帖，再让读者从作者个人页点赞。用一个此前没有发生过的“点赞人和帖子”组合。若十秒后作者没有收到消息，从下面四个位置找第一处分歧。

1. 在读者侧看 POST 的最后一次响应和 `likes` 这一行。乐观更新可以先于响应，重复赞即使也是 204，也可能没创建新任务。
2. 查通知和任务。`internal/notify/notify.go` 的 `RunLike` 不给本人点赞发通知，同一组合已经通知过也不再插入。如果本应有记录却没有，查任务写入、worker 领取、失败重试和死亡任务。若刷新后能在通知列表查到，说明至少在查询时已经落库，用创建时间判断当时是否还在等 worker。
3. 通知插入之后才向 Redis 发布，发送失败只记警告。检查 `a notification was not announced`、作者所在 API 实例的订阅、`/api/live` 是否仍连着，以及事件后有没有分隔空行。仅有一份完整的列表，不足以说明在线推送成功。
4. 若事件已经抵达，检查 `useLive` 是否更新未读缓存，是否因打开通知页而刚刚标记了已读。连接上的 `Last-Event-ID` 用于找回漏收的通知，用户的 `seen_notification` 表达读到哪里。只重连不应推进已读位置。

还有一种容易误判的现象。作者刚发帖就从匿名终端取最新 id，若副本还没赶上，先核对正文再点赞。`internal/platform/replica` 中 `Wrote` 为写者留下 10 秒标记，`For` 在有标记时让这位用户读主库。匿名请求不会继承作者的标记。若无副本或副本不可用，读也走主库。本机使用单库，这个主从时差属于源码推演。

### 最后刷新一次，检验之前所有的路由假设

![从地址栏直接请求个人页](figures-murmur-26/m26-74270-mine.png)
[20:37:43–20:38:04](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74263s) 窄屏地址是 /u/river_reads，1 帖、0 粉丝、2 关注，帖子的心为空而数量为 1。点赞者与登录者是两个人。

课堂把页面缩到像手机一样窄，重载个人页，模拟收到朋友发来的链接。这里已有登录态。未登录者会先由 `routes.tsx` 转去欢迎页，不能用他来验证登录后的恢复。本机记录 Document 请求，得到下面这条顺序。

|操作|累计出现过的文档路径|业务层证据|
|---|---|---|
|首次打开、注册、关注、翻页、点通知|`/`|地址栏在变，文档没有重下，列表按需请求|
|站内点 Profile|仍只有 `/`|新增作者资料和作者帖子两个 GET|
|缩到 530 像素再刷新|`/`、`/u/river_reads`|文档 200，重新打开 live，重取资料、作者帖子、推荐和未读数，侧栏隐藏|
|拉宽到 1440 像素，切暗色再刷新|再多一次 `/u/river_reads`|侧栏可见，根节点保留 dark，帖子和计数仍在|

![宽屏切到暗色后的个人页](figures-murmur-26/m26-74292-dark.png)
[20:38:04–20:38:20](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74284s) Theme 回到左下，Live 在右侧，正文和计数与窄屏一致。

即使右栏隐藏，`Layout.tsx` 仍挂载了侧栏组件，只是用 CSS 隐藏它，本机窄屏刷新依然观察到推荐请求。切换 Theme 时 `Settings.tsx` 修改根节点 class 并写 `localStorage.theme`。下次加载，`web/index.html` 在页面绘制前读取这个值。若没有本地选择才参考系统主题。课堂切到暗色，本机额外刷新验证了持久化。

### 为什么粘贴 README 后产物名又变了

[20:38:13–20:38:46](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74293s)　老师在 `web/README.md` 写入运行顺序、目录和设计决策。查入口读 `src/main.tsx` 与 `routes.tsx`，查普通请求读 `lib/api.ts`，查长连接读 `lib/stream.ts`，查具体页面读 `features/`。文档还解释了为何读取保持一分钟新鲜、窗口重新获得焦点不自动重取、点赞成功不马上重读而关注会重读，以及为何用可携带认证头的 fetch 建流。

[20:38:46–20:39:19](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74326s)　最后在 `web` 下检查代码、运行一次测试、构建。两个分支间没有 Go 改动，老师没有再演示 Go 测试。本机从干净目录按锁文件离线安装 112 个包并运行 `make web`，构建与此前浏览器测试使用的最终文件逐字节一致。原版的 3 个测试文件共 15 项通过，oxlint 和 Prettier 检查也通过。

```bash
(cd web && npm run lint && npm test -- --run && npm run build)
git status --short
git diff --stat origin/ep25 origin/ep26
```

![最终两份产物的名字与体积](figures-murmur-26/m26-74351-final.png)
[20:39:03–20:39:19](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74343s) 最后的 CSS 为 23.45 kB、JS 为 375.23 kB。压缩估计分别为 5.50 和 118.13 kB。

把前后终端放在一起。下表的文件名来自原屏，字节量由原版构建复算。

|阶段|脚本|样式|
|---|---|---|
|ep25 起点|`index-dT8lexYj.js`，375067 B|`index-oV-XcPMv.css`，23429 B|
|已加重试，尚未添加 README|`index-5Dr31hyK.js`，375235 B|`index-oV-XcPMv.css`，23429 B|
|ep26 最终|`index-5DNCRM3v.js`，375235 B|`index-S1Ql3s6y.css`，23453 B|

老师说新增逻辑约花五分之一 kB。精确的脚本增量是 `375235 − 375067 = 168 B`，估计压缩体积的差则是 `118.13 − 118.06 = 0.07 kB`。别把这两种口径混在一起。

**补充对照。** 在独立目录里拿掉 README 再构建，得到中间一行。恢复 README，单把其中的 `into static files` 改为 `into files`，又得到中间一行。还原原句就得到最后一行。比较 CSS，唯一增加的内容为 `.static{position:static}`，恰好 24 字节。这个项目里的 Tailwind 扫描把文档中的单词也当作候选样式。更有意思的是，后两次 JS 用 `cmp` 比较内容完全一致，名字却不同。文件名可以随构建依赖变化，不能把两个名字不同当成两份 JS 逻辑一定不同的证明。要复验应读取同一次构建的入口和依赖。

![提交前的差分与提交后的状态](figures-murmur-26/m26-74404-commit.png)
[20:39:19–20:40:07](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74359s) 前面五项 M 和一项新文件，末尾 status 没留下新改动，下一行紧接着显示 ep26 的提交。

课堂屏幕的短提交号是 `bc0c9d5`，本机原版分支是 `eae2e6f`，提交标题一致。`Makefile`、`deploy/nginx.conf`、`docker-compose.yml`、`web/src/lib/api.ts`、`web/src/lib/api.test.ts` 五处修改，新增 `web/README.md`。差分为六个文件，166 行新增、1 行删除。`web/dist` 和 `node_modules` 留在构建环境。对照时认文件、命令和行为，保留两边各自的版本号。

### 自测

一份新克隆只执行了 `make up`、`make web`。有人能打开欢迎页，但用 16726 的种子密钥登录失败。另一位直接访问自己的地址时先看见欢迎页。给出三个能区分“没种子数据”“代理错误”“这个浏览器没有会话”的检查。能否直接运行 `make seed` 试试？

### 参考解答

先对照 `/api/users/user16726` 与 `/api/me` 的状态、类型和上游响应。用户地址落到入口 HTML 或所有已知路径都成上游纯文本 404，先查代理。能到达 Go 却查无这个用户，再在目标库只读查 `SELECT id FROM users WHERE handle='user16726'`。确认是可重建的专用练习库才按需造数据，不能用清库排除猜测。最后检查这台浏览器当前来源是否已有会话，只看存在性即可。入口 200 后若前端 loader 把无会话访问者引到欢迎页，登录再试。`localhost` 和 `127.0.0.1` 即便指向同一服务，也不共享这里的浏览器存储。

### 本章小结

把“能用”拆到具体观察点。首页要能启动，写入得能被另一个身份看到，消息应到达正在看的页面，点开能推进已读位置，刷新要从服务端重建相同业务状态。


## 综合应用｜接手一次有问题的发布

[20:40:07–20:40:39](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74407s)　把网站交给下一位同学，他应能从仓库启动、造数、构建，在 8088 上完成一次关注、发帖、点赞、读通知，再用地址栏重新进入。单靠一次成功不能证明下面的问题都解决了。

![原课明确保留的六项工作](figures-murmur-26/m26-74497-limits.png)
[20:40:39–20:41:39](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74439s) 左栏是域名与 TLS、真实浏览器测试、回复和修改。右栏是静态分发、浏览器错误采集、漏掉新帖后的重放。

这里的“部署”停在本地服务。正式上网还需要域名、证书，用 HTTPS 保护认证头和流。带指纹的文件适合交给 CDN，入口仍要按不同策略处理。课堂是人手演示，仓库没有把从注册到弹出通知的浏览器流程放进每次改动的流水线，也没把用户手机上的前端异常报回来。本篇的隔离浏览器实测同样没有改动课程仓库。产品还不能回复、编辑和删除帖子。断线时错过的新帖提示没有可用的事件序号供重放，仍得靠下一次读取首页补上。另有一个小问题，宽屏的 `99+` 徽标可能压到 Notifications 字样末端。

![九部分的关系](figures-murmur-26/m26-74555-course.png)
[20:41:39–20:42:44](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74499s) 按行读每个问题和引入的机制。第七部分开始，客户端需要身份相关的数据，之前的查询和写入才变成可观察的网页状态。

不妨拿刚才的一条赞向前追溯九个部分。

|部分|沿当前案例要追的问题|
|---|---|
|1 应用与第一处瓶颈|最初一条关系查询算出关注对象发了什么。数据量变大时，读一次需要做多少工作？|
|2 首页|普通账户的时间线可在 Redis 预先维护，大账户的帖子在读时合并。关注后如何立刻读到已有帖子？|
|3 队列|作者发帖后不必在 HTTP 请求里做完所有分发。任务失败如何退避重试，耗尽后去哪里找，多个 worker 怎样分工？|
|4 限流|同一身份在两个 API 实例间来回，怎样仍共享一份额度？|
|5 实时变化|写入一条赞、汇总总数、持久化通知、推给在线用户分别发生在什么时候？|
|6 运行与测量|看请求状态、队列积压和服务指标，怎样区分读慢、任务慢与实例失效？|
|7 客户端需要的数据|怎样从令牌知道我是谁，同一帖为何能对两个人显示不同的实心状态？|
|8 网页|从入口到路由、登录、分页与乐观更新，哪一步会发新请求，哪一步只改内存？|
|9 完整产品|关注、读通知、长连接和今天的 nginx 配置，刷新以后还能恢复多少？|

[20:42:18–20:42:51](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74538s)　结课时老师回到从 ep01 到 ep26 各自的分支。前端从 ep21 起，编辑器旁边一直有请求计数。用它先测现状，找到具体失败，改一件事，再量一次。下面把这个习惯用于一次发布回归。

### 自测

已登录的测试者发来四段记录。每一段开始前都修好了上一段的问题。除题中列出的操作外，没有其他写入。作者和点赞人分别保持各自的登录态。

1. 刷新 `/u/river_reads`，文档 200，入口指向新脚本 B。B 返回 200、`text/html`，正文和入口一样，浏览器没有发出用户资料请求。去哪里找第一处错误？
2. B 可执行后，`/api/users/river_reads` 返回纯文本 404，有 `X-Served-By`，直接查 8080 的 `/users/river_reads` 却成功。如何只改一处验证判断？
3. 另一位用户在浏览器点这条原本为 0 赞的新帖，`useLike` 调用本集的 `request`，收到 429（2 秒）、429（1 秒）、204。忽略传输和处理耗时。预测发出时刻、库里点赞行数、作者与点赞人最终各看到什么。哪个观察不能只靠两条 toast 判断？
4. 作者的本次列表最新通知 id 为 123，帖子 id 为 2000005。列表返回之后、已读请求到达之前，该作者又收到另一条 id 为 124 的通知。只考察这一次已读请求，假设先前标记小于 123，且没有自动发出第二次已读。若误把帖子 id 用作 `up_to`，会发生什么？给一条验收依据。

### 参考解答

1. 浏览器连业务代码都没启动。检查入口指向的 B 在挂载目录是否存在，再查 `/assets/` 是否独立匹配。丢失的脚本被回退成了入口。先补完整资源或恢复上一套可用入口，再验证真实脚本为 JS、随便写错一个脚本名得到 404。
2. 上游可读到同一用户，说明数据存在。检查 8088 的 `proxy_pass` 末尾，若为 `http://api` 就加上替换 URI `/`，只检查和重载 nginx，再发相同请求。预期 200 和 JSON。若上游路径本来就正确，应进一步核对 `X-Served-By` 指向的实例，不能仅凭 404 下定论。
3. 在 0、2、3 秒发出。头两次没有进入点赞事务，第三次写入一条，`likes` 只有这一对用户和帖子的记录。点赞人先乐观变成实心 1，成功后保留。作者在线且收到事件时看到点赞提示和未读加一，打开自己的帖子应是空心 1。允许 worker 汇总和读取追上后再验证。等待提示只说明要重试，不能证明第三次已成功，查最后一个 HTTP 状态、关联表和刷新结果。
4. `internal/notify/notify.go` 的 Read 在该用户名下取不大于传入值的最大通知 id，再与已有标记取较大值。正确提交 123 会保留 124 未读。误传 2000005 时，按题设会连 124 一起读掉，标记变成 124。直接查 `users.seen_notification` 和该用户标记之后的行数，正确结果为 123 和 1。本机用两条模拟行在 PostgreSQL 复算，传 2000005 得到 124 和 0。只有一条通知的测试很可能漏掉这个错误。

### 本章小结

验收从一个用户可见的问题出发，沿实际的一次请求找到第一处分歧，再用另一种观察验证修复。刷新能揭露路由错误，第二个身份能揭露数据可见性问题，一条稍晚到达的通知能揭露读标记用错编号。

练习结束时，可在本次专用练习目录执行 `make down` 停止这组容器，保留数据卷。

## 目录与复习导航

- [[#一、关掉开发服务器后，谁来交付第一页|8080、5173、8088 分别由谁接请求？]]
- [[#二、脚本能下载，为什么仍然白屏|怎样用 MIME、ETag 和 304 解读白屏？]]
- [[#三、同一个地址，谁决定它指向哪里|站内跳转、刷新、业务 404 和实时推送怎样区别？]]
- [[#四、浏览器能把哪个文件留一年|入口为什么要验证，gzip 到底节约多少？]]
- [[#五、一次点赞收到 429，重发会不会多写一条|重发的安全条件和等待次数在哪里决定？]]
- [[#六、怎样证明程序等够了，又知道何时停|怎样设计能发现提前重试的测试？]]
- [[#七、从一份新代码到一条可以读回的通知|如何复做从空目录到读回一条赞的实验？]]
- [[#综合应用｜接手一次有问题的发布|怎样用一条并发到达的通知检验已读逻辑？]]


---

[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/逐集精讲/ep25-浏览器长连接与新帖提示|← ep25 浏览器长连接与新帖提示]]　·　[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/00-原版学习地图与进度#逐集进度|回到进度]]　·　[[02-项目实战笔记/PulseFeed/02-PulseFeed升级实战/00-升级版导读与实验记录|第二部分 · PulseFeed →]]
