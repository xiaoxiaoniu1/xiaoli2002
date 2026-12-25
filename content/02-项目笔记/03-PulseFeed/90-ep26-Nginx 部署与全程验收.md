---
tags: [项目/Murmur, Go后端, 视频精讲]
---
# ep26 · Nginx 部署与全程验收

[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/00-原版学习地图与进度|原版学习地图]] · [[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/01-Go热身与跟练任务#D13 – D14 个性化视角与浏览器快速验收（不手敲前端）|D14 练习]] · [官网第 27 节](https://www.fiston.dev/learn/go-system-design-build-a-social-network-backend/ready-for-a-server) · [集末代码 eae2e6f](https://github.com/xiaoxiaoniu1/Murmur-Original/tree/ep26) · [对照上集](https://github.com/xiaoxiaoniu1/Murmur-Original/compare/ep25...ep26) · [先读 `deploy/nginx.conf`](https://github.com/xiaoxiaoniu1/Murmur-Original/blob/ep26/deploy/nginx.conf)

> [!abstract] [播放本集](https://www.youtube.com/watch?v=FxtqnipBDFo&t=71727s)　19:55:27 – 20:42:51　·　47 分 24 秒
> [19:55:27 交付成品](https://www.youtube.com/watch?v=FxtqnipBDFo&t=71727s) · [19:58:31 静态文件](https://www.youtube.com/watch?v=FxtqnipBDFo&t=71911s) · [20:08:31 刷新站内地址](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72511s) · [20:17:35 传输与重试](https://www.youtube.com/watch?v=FxtqnipBDFo&t=73055s) · [20:34:00 两人验收](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74040s) · [20:41:38 全课回顾](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74498s)

朋友发来一个个人主页链接。你在站内点头像能打开，复制网址到新标签页却变成了 404。两次明明都是 `/u/alice`，究竟是谁在处理这个地址？

先理解最后一集要交付什么。开发时由 Vite 提供页面。现在希望在同一个地址打开网页、访问 Go 接口、保持实时通知，即使把开发服务器关掉也能工作。

> [!note] 从请求路径判断谁该回答
> 页面深链需要入口 HTML，带哈希的静态文件需要准确字节，API 则需要转发给后端。三者都能返回 200，但只有内容类型和正文也符合预期时才算正确。
>
> [原课 20:06:47](https://www.youtube.com/watch?v=FxtqnipBDFo&t=72407s) · [`deploy/nginx.conf` 第 49–63 行](https://github.com/xiaoxiaoniu1/Murmur-Original/blob/eae2e6f93f88e2205203c1877c99dc37a6ea8a34/deploy/nginx.conf#L49-L63)

## 一次构建，得到的是一组普通文件

打开 `Makefile`。目标 `web` 进入 `web/` 后依次执行 `npm ci`、`npm run build`。前者按锁文件重建依赖，后者生成可供浏览器读取的 `web/dist`。Go 服务仍然在自己的容器里运行。对照 [19:58:31](https://www.youtube.com/watch?v=FxtqnipBDFo&t=71911s)，在 `docker-compose.yml` 找到 `./web/dist:/srv/web:ro`。左边是 Mac 上的构建目录，右边是 Nginx 容器看到的位置，末尾的 `ro` 表示这个挂载对容器只读。

| 地址 | 谁接手 | 怎么判断自己走对了 |
| --- | --- | --- |
| `localhost:5173` | Vite 开发服务器 | 改前端源码时使用，需要单独运行开发服务 |
| `localhost:8080` | 课程原有的 API 代理 | 接口路径直接从 `/feed`、`/me` 等开始 |
| `localhost:8088` | Nginx 提供成品页面和 API 转发 | 页面访问 `/api/feed`，Go 收到 `/feed` |

## 从浏览器地址一路追到 Go

`deploy/nginx.conf` 中第二个 `server` 监听 8088。这里把三个位置的关键行摘到一起，省去了超时、请求头和缓存配置。

```nginx
location / {
    try_files $uri /index.html =404;
}
location /assets/ {
    add_header Cache-Control "public, max-age=31536000, immutable";
}
location /api/ {
    proxy_pass http://api/;
}
```

1. 站内点击头像时，已经加载的前端路由可以直接画出资料页。直接刷新则先问 Nginx 要 `/u/alice`。磁盘没有同名文件，于是尝试 `index.html`，浏览器拿到入口后再由前端路由读取地址。如果连入口也没构建出来，就会看到 404。
2. 下载脚本和样式走 `/assets/`。文件名带有随内容变化的标识，可以长时间复用。入口名长期不变，课程给普通页面设置 `no-cache`，再次使用前需向服务器确认版本。还要给脚本正确的内容类型，否则下载成功并不表示浏览器能够执行。
3. `/api/` 的代理地址以斜杠结尾，这条规则把匹配的前缀替换成 `/`。于是 `/api/users/alice` 到 Go 就是 `/users/alice`。去 `cmd/api/main.go` 找对应的 `u.Maybe(pr.Show)`。如果接口返回一整页 HTML，先查路径是不是落到了网页分支。

在 [20:17:35](https://www.youtube.com/watch?v=FxtqnipBDFo&t=73055s) 看网络传输。源码构建出的文件大小与实际传输字节数可以不同，配置里对 JavaScript、CSS 打开了压缩。记录时同时写清资源名、是否走缓存、是否启用压缩。

### 用一个具体输入验证

**补充推演**　依次请求 /u/alice、一个存在的 /assets/ 包和 /api/feed。前者交给前端，第二个取精确文件，第三个按带尾斜杠的转发配置以 /feed 到达 API。若第三个也收到入口 HTML，页面能显示外壳却加载不了帖子。

## 收到 429，为什么前端可以等两次

把 `web/src/lib/api.ts` 的 `request` 和 Go 中的限流中间件放在一起。函数参数 `waits` 默认是 2。下面的 TypeScript 可以按「判断、告知、等待、重发」四步阅读。

```ts
if (res.status === 429 && waits > 0) {
  const wait = Number(res.headers.get('Retry-After')) || 1
  toast(`Busy moment. Trying again in ${wait}s.`)
  await sleep(wait * 1000)
  return request(path, { json, ...init }, waits - 1)
}
```

课程里的服务端把等待时间写成秒数。第一次返回 429、响应头是 3，客户端提示后等待 3000 毫秒。`await` 暂停当前异步流程，用户仍能操作页面。再次调用时剩一次等待机会。若第二次还返回 429 且没有该响应头，这里按 1 秒处理。第三次再失败，交给后面的错误逻辑。**两次重试意味着最多三次请求**。

为什么要查看 Go 限流所在的位置？在这套实现里，限流器明确拒绝时，请求尚未进到点赞或发帖处理器。网络超时却可能发生在数据库提交后。不能把相同重试逻辑套到所有发帖失败上，否则同一段正文可能被保存两次。

在 [20:28:06](https://www.youtube.com/watch?v=FxtqnipBDFo&t=73686s) 对照 `web/src/lib/api.test.ts`。测试替换网络响应并控制时间。先推进 2900 毫秒，确认只发过一次，再推进 100 毫秒，确认第二次才出现。另一个测试连续返回 429，断言总共 3 次，页面最终收到错误。这比只检验「最后成功」更能抓住过早重试的缺陷。

**自测**　遇到限流后如果每层都再试两次，一个操作最多可能到达后端几次？

> [!success]- 参考解答
> 假设浏览器和代理各自最多尝试三次且都重试同一错误，最坏为 3×3=9 次。这是叠加重试的假设实验，不能把它当作本集实际进行了九次请求。需要按整条链路设定预算。

## 动手，用一个页面和一个接口验收

以下步骤适用于已切到 `ep26` 的独立课程环境，需要 Docker Desktop、Make、Node.js 和 npm。先确认没有其他项目占用端口，使用课程目录里的原版配置。

```bash
make up
make web
curl -i http://localhost:8088/u/alice
curl -i http://localhost:8088/api/me
```

第一条 GET 预期得到 HTML，即使还没有名为 Alice 的用户。第二条不带令牌，预期得到 Go 返回的 401。一个检查网页路由能不能接管刷新，另一个检查流量有没有真的转发到 API。若 8088 两个地址都连不上，先看 `make ps`。若只有网页 404，检查 `web/dist/index.html` 是否存在。

> [!warning] 复现讲师数据是单独一步
> [20:34:00](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74040s) 演示从干净环境启动时还用了 `make seed`。它会清空业务数据并重新灌入大量样本。做上面两个检查或手动注册两个用户，都无需重置已有课程库。

打开两个互不共享登录状态的浏览器窗口。用作者账号发帖，用读者账号关注作者并点赞。回到作者窗口，观察提示、通知数字和列表。最后再刷新个人页，确认新帖仍在。可以分四步定位一次没有出现的提示。

- Network 里有没有点赞请求并收到成功响应？
- 作者的通知列表有没有这条记录？找不到就检查任务和 Worker。
- `/api/live` 的长连接是否仍在？列表有记录却没推送，检查发布、订阅和断线补读。
- 流里已收到事件，页面却不变，再看前端缓存和事件处理。完成后用 `make down` 停止课程容器。

![[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/attachments/ep26-live.jpg|350]]

*[20:37:12–20:37:22](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74232s) · 页面地址是 localhost:8088。作者看到了点赞提示，底部通知数字同时变成 1。*

> [!question]- 能正常加载首页，能否证明实时通知正常？
> 首页成功只能证明页面和一部分读请求可用。点赞还要经过 Go、数据库、后台任务和实时连接。要用两名用户完成一次有因有果的交互，才真正走完这条路径。

## 从原版毕业时带走什么

[20:40:39](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74439s) 讲师明确提到尚未覆盖域名和 TLS、真实浏览器端到端自动化、客户端错误上报等问题。断线时错过的新帖提示也要等下次读取首页才能补上。把本地成品和线上运行条件分开描述。

[20:41:38 的全课回顾](https://www.youtube.com/watch?v=FxtqnipBDFo&t=74498s) 回到同一个习惯。先记一个可观察的现象，只改变一个因素，再用相同方法测一次。请用自己的话讲清三条路径，分别是「发帖到粉丝收到更新」「点赞到作者收到通知」「刚写完再读如何选库」。进入 PulseFeed 时，拿原版每条路径中最容易失败的一步，对照升级版里负责它的代码。

## 综合排查 · 点赞成功，作者的铃铛却没响

**自测**　两个浏览器分别登录作者和读者。读者已经看到爱心变红，作者过了十秒仍未收到通知。怎样区分本地乐观更新、后端写入、异步任务和实时连接的问题？如果作者刷新后能看到这条通知，排查顺序会有什么变化？

> [!success]- 参考解答
> 1. 先在读者侧确认点赞请求、响应和持久化关系。爱心可以在响应之前变红，不能据此推断后端成功。复现时使用一次全新的点赞，避免把重复请求预期成第二条通知。
> 2. 有关系记录后，查对应的异步任务是否创建、是否领取和重试，再按作者、帖子与动作查通知记录。没有记录时，重连浏览器无法产生该事实。
> 3. 刷新后能看到这条记录，说明至少查询时已经写入。对比通知落库与浏览器在线的时间，区分任务过慢和实时通知漏达。查发布记录、作者连接所在进程的订阅和分发，再查流中是否收到了带完整分隔符的事件。
> 4. 浏览器收到完整事件后再看本地列表和未读数的更新路径。断线补发用的事件编号与作者主动标记已读的位置分别回答“连接收到哪里”和“用户读到哪里”。两者混用会让重连错误地改变未读数。

## 自测与解析

上线后老用户报白屏，新窗口可用。怎样将前端资源问题与后端故障区分开？

> [!success]- 参考解答
> 对比入口 HTML 引用的哈希、实际资源路径和响应类型。旧入口若指向已删除的包，应解决版本共存与缓存问题。脚本正常而接口失败，再沿路由、身份、数据和异步任务回溯。


---

[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/逐集精讲/ep25-浏览器长连接与新帖提示|← ep25 浏览器长连接与新帖提示]]　·　[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/00-原版学习地图与进度#逐集进度|回到进度]]　·　[[02-项目实战笔记/PulseFeed/02-PulseFeed升级实战/00-升级版导读与实验记录|第二部分 · PulseFeed →]]
