
既然你已经了解了服务器端编程的目的和潜在的好处，接下来我们将非常细致地去说明当服务器接收到了来自浏览器的“动态请求”时到底发生了什么。因为大多数的服务器端代码通过相似的方式来处理请求并做出响应，这将帮助你理解当编写你自己的大量代码时你需要做什么。

|   |   |
|---|---|
|前提：|基本电脑素养、对于什么是 Web 服务器的基本了解。|
|目标：|理解在动态网站中的客户端与服务器端的交互过程，尤其是服务器端代码需要承担的工作。|

到目前为止的讨论中还没有真正的代码，因为我们还没有选择一个 web 框架来写我们的代码呢！然而这个讨论仍旧十分重要，因为我们描述的行为必须通过你的服务器端代码来实现，不管你选择什么编程语言和 web 框架。

# Web服务器和HTTP（入门）

Web 浏览器通过超文本标记语言传输协议（[HTTP](https://developer.mozilla.org/zh-CN/docs/Web/HTTP)）与 [Web 服务器](https://developer.mozilla.org/zh-CN/docs/Learn_web_development/Howto/Web_mechanics/What_is_a_web_server)。当你在网页上点击一个链接、提交一个表单、或者进行一次搜索的时候，浏览器发送一个 HTTP 请求给服务器。

这个请求包含：

- 一个用来识别目标服务器和资源（比如一个 HTML 文档、存储在服务器上的一个特定的数据、或者一个用来运行的工具等）的 URL。
    
- 一个定义了请求行为的方法（比如，获得一个文档或者上传某些数据）。不同的方法/动作以及与他们相关的行为罗列如下：
    
    - `GET`：获取一份指定（比如一个包含了一个产品或者一系列产品相关信息的 HTML 文档）。
    - `POST`：创建一份新的资源（比如给 wiki 增加一片新的文章、给数据库增加一个新的节点）。
    - `HEAD`：获取有关指定资源的元数据信息，而不会得到像 GET 的内容部分。例如，你可以使用 HEAD 请求来查找上次更新资源的时间，然后仅使用（更“昂贵”）GET 请求下载资源（如果已更改）。
    - `PUT`：更新一份已经存在的资源（或者在该资源不存在的情况下创建一份新的）。
    - `DELETE`：删除指定的资源。
    - `TRACE`、`OPTIONS`、`CONNECT、PATCH`：这些动作是为一些不常见任务设计的，因此我们在这里的讲解不会涉及到它们。

- 额外的信息可以和请求一起被编码（比如 HTML 表单数据）。信息可以被编码成如下：
    
    - URL 参数：GET 请求通过在 URL 末尾增加的键值对，来编码包含在发送给服务器的 URL 中的数据——比如，`http://mysite.com?name=Fred&age=11`，你经常会用到问号（？）来将 URL 剩余的部分和 URL 参数分隔开来，一个赋值符号（=）将名称和与之相关的值分隔开来，然后一个“&”符号分割不同的键值对。当他们被用户改变然后提交时，URL 参数具有与生俱来地“不安全性”。因此，一个 URL 参数或者 GET 请求是不会用来在服务器上更新数据的。
    - POST 数据：POST 请求会增加新的资源，这些数据将会在请求体中编码。
    - 客户端 cookie：cookie 包含与客户相关的会话数据，服务器可以用这些数据来判断用户的登录状态以及用户是否有访问资源的权限。

Web 服务器等待来自客户的请求信息，当请求到达时处理它们，然后发给浏览器 HTTP 响应消息。回应包含一个 [HTTP 响应状态码](https://developer.mozilla.org/zh-CN/docs/Web/HTTP/Reference/Status)来暗示请求是否成功（比如 [`200 OK`](https://developer.mozilla.org/zh-CN/docs/Web/HTTP/Reference/Status/200) 连接成功，[`404 Not Found`](https://developer.mozilla.org/zh-CN/docs/Web/HTTP/Reference/Status/404) 资源没有找到，[`403 Forbidden`](https://developer.mozilla.org/zh-CN/docs/Web/HTTP/Reference/Status/403) 用户没有被授权查看资源，等等）。一个成功的响应主体，会包含 GET 请求所请求的资源。

当一个 HTML 页面被返时，页面会被 Web 浏览器呈现出来。作为处理工作的一部分，浏览器会发现指向其他资源的链接（比如，一个 HTML 页面通常会参考 Javascript 和 CSS 页面），并且会发送独立的 HTTP 请求来下载这些文件。

## GET 请求/响应举例

你可以通过点击一个链接或者在网站进行一次搜索（比如搜索引擎的首页）做出一次简单的 GET 请求。比如，当你在 MDN 上进行一次对“客户端概览”词条的搜索时，HTTP 请求就被发送出去了，你将会看到正如下面一样被展示出来的文本信息（展示出来的信息不一定是相同的，因为其中一部分信息还取决于你的浏览器）。

**备注：**HTTP 消息的格式是在“Web 标准”（[RFC9110](https://httpwg.org/specs/rfc9110.html#messages "外部链接（在新标签页中打开）")）中定义的。你不需要知道这个标准的细节，但是现在你至少得知道所有这些是来自哪儿的！

### 请求

每一行请求都包含着相关信息。第一部分被称为**标头**（header），并且包含着关于这个请求的有用信息，同样地，[HTML head](https://developer.mozilla.org/zh-CN/docs/Learn_web_development/Core/Structuring_content/Webpage_metadata) 包含着关于 HTML 文档的有用信息（但是却没有自身的实际内容，内容在主体里面）。

```HTTP
GET /zh-CN/search?q=client+server+overview&topic=apps&topic=html&topic=css&topic=js&topic=api&topic=webdev HTTP/1.1
Host: developer.mozilla.org
Connection: keep-alive
Pragma: no-cache
Cache-Control: no-cache
Upgrade-Insecure-Requests: 1
User-Agent: Mozilla/5.0 (Windows NT 10.0; WOW64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/52.0.2743.116 Safari/537.36
Accept: text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8
Referer: https://developer.mozilla.org/zh-CN/
Accept-Encoding: gzip, deflate, sdch, br
Accept-Language: zh-CN,zh;q=0.8,en-US;q=0.7,en;q=0.6
Cookie: sessionid=6ynxs23n521lu21b1t136rhbv7ezngie; csrftoken=zIPUJsAZv6pcgCBJSCj1zU6pQZbfMUAT; dwf_section_edit=False; dwf_sg_task_completion=False; _gat=1; _ga=GA1.2.1688886003.1471911953; ffo=true
```

第一行和第二行包含了我们在上面讨论过的大部分信息

- 请求类型（GET）。
- 目标资源的 URL（`/zh-CN/search`）。
- URL 参数（`q=client%2Bserver%2Boverview&topic=apps&topic=html&topic=css&topic=js&topic=api&topic=webdev`）。
- 目标网站（developer.mozilla.org）。
- 第一行的末尾也包含了一个简短的包含了标识协议版本的字符串（`HTTP/1.1`）。

最后一行包括一些关于客户端 cookie 的信息——你可以看到在这种情况下 cookie 包含一个为处理远程会话准备的 ID（`Cookie: sessionid=6ynxs23n521lu21b1t136rhbv7ezngie; ...`）。

剩余几行包含着所使用的浏览器以及浏览器所能处理的回应类型等信息。比如，你可以在下面看到这些相关信息：

- 我的浏览器上（`User-Agent`）是火狐（`Mozilla/5.0`）。
- 它可以接收 gzip 压缩信息（`Accept-Encoding: gzip`）。
- 它可以接收的具体语言（`Accept-Language: zh-CN,zh;q=0.8,en-US;q=0.7,en;q=0.6`）。
- `Referer` 这一行提示包含资源链接的网页地址（或者说请求的来源是 `https://developer.mozilla.org/zh-CN/`）。

请求也可以有一个请求体，不过在这个例子中请求的请求体是空的。

### 回应

针对这个请求的回应的第一部分内容展示如下。标头包含了如下信息：

- 第一行包括了回应状态码 200 OK，这告诉我们请求是成功的。
- 我们可以看到回应是文本 `html` 格式的（`Content-Type`）。
- 我们也可以看到它使用的是 UTF-8 字符集（`Content-Type: text/html; charset=utf-8`）。
- head 也告诉我们它有多大（`Content-Length: 41823`）。

在消息的末尾我们可以看到**主体**内容——包含了针对请求返回的真实的 HTML。

```HTTP
HTTP/1.1 200 OK
Server: Apache
X-Backend-Server: developer1.webapp.scl3.mozilla.com
Vary: Accept,Cookie, Accept-Encoding
Content-Type: text/html; charset=utf-8
Date: Wed, 07 Sep 2016 00:11:31 GMT
Keep-Alive: timeout=5, max=999
Connection: Keep-Alive
X-Frame-Options: DENY
Allow: GET
X-Cache-Info: caching
Content-Length: 41823

<!DOCTYPE html>
<html lang="en-US" dir="ltr" class="redesign no-js"  data-ffo-opensanslight=false data-ffo-opensans=false >
<head prefix="og: http://ogp.me/ns#">
  <meta charset="utf-8">
  <meta http-equiv="X-UA-Compatible" content="IE=Edge">
  <script>(function(d) { d.className = d.className.replace(/\bno-js/, ''); })(document.documentElement);</script>
  ...
```

header 的剩余部分还包括一些回应的其他信息（比如回应在什么时候生成的），有关服务器的信息，还有它期望浏览器如何处理这个包（比如，`X-Frame-Options: DENY` 告诉浏览器不允许这个网页嵌入在其他网站的 HTML 元素 [`<iframe>`](https://developer.mozilla.org/zh-CN/docs/Web/HTML/Reference/Elements/iframe) 上。

## POST请求/响应举例

当你提交一个表单，并且希望表单所包含的信息存储到服务器的时候，你就生成了一次 HTTP POST 请求。

### 请求

下面的文本展示了当用户在网站上提交新的文件的时候，生成的一个 HTTP 请求的格式和之前展示的 GET 请求是非常相似的，只是第一行标识这个请求为 POST。

```HTTP
POST /zh-CN/profiles/hamishwillee/edit HTTP/1.1
Host: developer.mozilla.org
Connection: keep-alive
Content-Length: 432
Pragma: no-cache
Cache-Control: no-cache
Origin: https://developer.mozilla.org
Upgrade-Insecure-Requests: 1
User-Agent: Mozilla/5.0 (Windows NT 10.0; WOW64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/52.0.2743.116 Safari/537.36
Content-Type: application/x-www-form-urlencoded
Accept: text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8
Referer: https://developer.mozilla.org/zh-CN/profiles/hamishwillee/edit
Accept-Encoding: gzip, deflate, br
Accept-Language: zh-CN,zh;q=0.8,en-US;q=0.7,en;q=0.6
Cookie: sessionid=6ynxs23n521lu21b1t136rhbv7ezngie; _gat=1; csrftoken=zIPUJsAZv6pcgCBJSCj1zU6pQZbfMUAT; dwf_section_edit=False; dwf_sg_task_completion=False; _ga=GA1.2.1688886003.1471911953; ffo=true

csrfmiddlewaretoken=zIPUJsAZv6pcgCBJSCj1zU6pQZbfMUAT&user-username=hamishwillee&user-fullname=Hamish+Willee&user-title=&user-organization=&user-location=Australia&user-locale=zh-CN&user-timezone=Australia%2FMelbourne&user-irc_nickname=&user-interests=&user-expertise=&user-twitter_url=&user-stackoverflow_url=&user-linkedin_url=&user-mozillians_url=&user-facebook_url=
```

最主要的不同在于 URL 不再包含任何参数。正如你所见，表单提交的信息被编码后放入消息主体中了（比如：使用以下命令设置新的用户全名：`&user-fullname=Hamish+Willee`）。

### 响应

请求的响应如下。状态码 `302 FOUND` 告知浏览器，服务端已收到它提交的 post 请求，它必须再发出第二个 HTTP 请求来加载 `Location` 字段中指定的页面。对于其他方面的信息含义，则与 `GET` 请求的响应信息类似。

```HTTP
HTTP/1.1 302 FOUND
Server: Apache
X-Backend-Server: developer3.webapp.scl3.mozilla.com
Vary: Cookie
Vary: Accept-Encoding
Content-Type: text/html; charset=utf-8
Date: Wed, 07 Sep 2016 00:38:13 GMT
Location: https://developer.mozilla.org/zh-CN/profiles/hamishwillee
Keep-Alive: timeout=5, max=1000
Connection: Keep-Alive
X-Frame-Options: DENY
X-Cache-Info: not cacheable; request wasn't a GET or HEAD
Content-Length: 0
```

**备注：**上面展示的 HTTP 请求和响应式通过 Fiddler 软件来捕获的，你也可以得到相似的信息通过使用网络嗅探器（比如[http://web-sniffer.net/](http://web-sniffer.net/ "外部链接（在新标签页中打开）")）或者使用浏览器扩展例如 [HttpFox](https://addons.mozilla.org/en-US/firefox/addon/httpfox/ "外部链接（在新标签页中打开）")。你可以自己尝试一下。使用任何一个上面链接的工具，浏览一个站点并修改主要信息来观察不同的请求和响应。更多的现代浏览器拥有网络监控工具（例如，在 Firefox 上的 [Network Monitor](https://firefox-source-docs.mozilla.org/devtools-user/network_monitor/index.html "外部链接（在新标签页中打开）") 工具)。

## GET和POST的区别

GET 和 POST 是两种不同的 HTTP 请求方法，而 GET 响应和 POST 响应本质上都是 HTTP 响应。

它们的共同点是都遵循 HTTP 的请求—响应机制，区别主要在于客户端希望服务器执行什么操作。

### GET请求与响应

GET 通常用于从服务器获取数据。

例如，你想查询 ID 为 123 的用户信息。

![[Pasted image 20261009183419.png]]

这个过程中：

1. 客户端发送 GET 请求，要求获取用户信息。
2. 服务器处理请求，查询用户数据。
3. 服务器返回 HTTP 响应，包含状态码和 JSON 数据。

GET 请求按 HTTP 语义不应该要求服务器修改资源状态。

### POST请求与响应

POST 通常用于向服务器提交数据，让服务器处理，例如创建新用户。
![[Pasted image 20261009183541.png]]

这个过程中：

1. 客户端发送 POST 请求，并在请求体（Body）中提交 JSON 数据。
2. 服务器接收数据，创建用户。
3. 服务器返回 HTTP 响应，告诉客户端创建结果。

`201 Created` 表示资源创建成功。

### GET与POST核心区别

![[Pasted image 20261009183629.png]]

这里的幂等性指：重复执行相同请求，其预期的服务器资源状态效果与执行一次相同。

例如，GET 查询十次用户信息，正常情况下不会因此新增十个用户；而 POST 创建用户执行十次，可能创建十个用户。

注意，GET 也能向服务器传递参数，例如 `/users?id=123`。POST 也可以带 URL 查询参数，并不局限于 JSON 请求体。

### 在FastAPI中有什么区别

同一个应用可以同时定义两种接口：

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class User(BaseModel):
    name: str

# GET：获取用户信息
@app.get("/users/123")
def get_user():
    return {"id": 123, "name": "Tom"}

# POST：创建用户
@app.post("/users", status_code=201)
def create_user(user: User):
    return {"id": 124, "name": user.name}
```

这里：

- `@app.get()`：告诉 FastAPI，当客户端向指定路径发送 GET 请求时，执行对应函数。
- `@app.post()`：告诉 FastAPI，当客户端发送 POST 请求时，执行对应函数。
- `User(BaseModel)`：利用 Pydantic 校验 POST 请求中的 JSON 数据。

这个 POST 示例只是演示接口行为，尚未真正将用户保存到数据库。

### 需要特别理解的一点

GET 和 POST 都是请求方法，响应并没有另一套独立的 GET、POST 分类。

HTTP 响应的基本结构都是：

```http
HTTP/1.1 200 OK
Content-Type: application/json

{"message":"success"}
```

响应中包含状态码、响应头和可选的响应体。GET 或 POST 只决定客户端请求服务器执行何种操作，并不直接决定服务器必须返回什么数据格式。
## 静态站点

静态站点是指每当请求一个特定的资源时，会从服务器返回相同的硬编码内容。因此，例如，如果你在 `/static/myproduct1.html` 有一个关于产品的页面，则该页面将返回给每个用户。如果你希望添加另一个类似的产品到你的站点中，你将需要添加另一个页面（例如 `myproduct2.html`）等。这可能开始变得非常低效：当你访问数千个产品页面时会发生什么——你会在每个页面（基本的页面模板，结构等等）上重复很多代码，如果你想改变页面结构的任何东西，比如添加一个新的“相关产品”部分，必须单独更改每个页面。

**备注：**当你有少量页面时，向每个用户发送相同的内容时，静态站点是最佳选择，然而随着页面数量的增加，它们的维护成本也会很高。

让我们回顾一下在上一篇文章中看到的静态站点架构图，看看它是如何工作的。

![[Pasted image 20261009182713.png]]

当用户想要导航到页面时，浏览器会发送一个指定 HTML 页面的 URL 的 HTTP 的`GET`请求。 服务器从它的文件系统中检索所请求的文档，并返回包含文档和 HTTP 响应状态码 `200 OK`（表示成功）的 HTTP 响应。服务器可能会返回一个不同的状态码，例如，`404 Not Found` 表明文件不在服务器上，或者 `301 Moved Permanently` 表明如果文件存在，则被重定向到另一个位置。

静态站点的服务器只需要处理 GET 请求，因为服务器不存储任何可修改的数据。它也不会根据 HTTP 请求数据（例如 URL 参数或 cookie）更改响应。

了解静态站点如何工作在学习服务器端编程时非常有用，因为动态站点以完全相同的方式处理对静态文件 (CSS、JavaScript、静态图像等) 的请求。

## 动态站点

动态站点可以根据特定的请求 URL 和数据生成和返回内容 (而不是总是返回同一个 URL 的硬编码文件)。使用产品网页的示例，服务器将把产品“数据”存储在数据库中，而不是单独的 HTML 文件。当接收到一个产品的 HTTP `GET` 请求时，服务器将确定产品 ID，从数据库中获取数据，然后通过将数据插入到 HTML 模板中来构造响应的 HTML 页面。与静态站点相比，这有很大的优势

通过使用数据库，可以有效地将产品信息存储在易于扩展、可修改和可搜索的方式中。

使用 HTML 模板可以很容易地改变 HTML 结构，因为这只需要在一个模板中的某一处地方完成，而不需要跨越数千个静态页面。

### 剖析动态请求

本节将逐步概述“动态”HTTP 请求和响应周期，以更详细的内容构建我们在上一篇文章中所看到的内容。为了“让事情保持真实”，我们将使用一个体育团队经理网站的情景，在这个网站上，教练可以用 HTML 表单选择他们的球队名称和球队规模，并为他们的下一场比赛中获得建议的“最佳阵容”。

下面的图表显示了“球队教练”网站的主要元素，以及当教练访问他们的“最佳团队”列表时，操作序列的编号。使其动态的站点的部分是 _Web 应用程序_（这就是我们将如何引用处理 HTTP 请求并返回 HTTP 响应的服务器端代码）数据库，该数据库包含关于球员、球队、教练及其关系以及 HTML 模板的信息。

![[Pasted image 20261009184333.png]]

在教练提交球员名单和球员人数后，其操作顺序为：

1. Web 浏览器使用资源的基本 URL（`/best`）来创建一个 HTTP `GET`请求，将球队和球员编号附加到 URL 后面作为参数（例如 `/best?team = my_team_name&show = 11`）或作为 URL 地址的一部分（例如 `/best/my_team_name/11/`）。使用`GET`请求是因为请求只是获取数据（而不是修改数据）。
2. Web 服务器检测到请求是“动态的”，并将其转发给 Web 应用程序（Web Application）进行处理（Web 服务器根据其配置中定义的模式匹配规则确定如何处理不同的 URL）。
3. Web 应用程序（Web Application）确定请求的意图是根据 URL（`/best/`）获得“最佳团队列表”，并从 URL 中找出所需的球队名称和球员人数。然后，Web 应用程序（Web Application）从数据库中获取所需的信息（使用额外的“内部”参数来定义哪些球员是“最好”的，并且可能还从客户端 cookie 获得登录教练的身份）。
4. Web 应用程序（Web Application）通过将数据（来自数据库）放入 HTML 模板中的占位符中动态地创建 HTML 页面。
5. Web 应用程序（Web Application）将生成的 HTML（通过 Web 服务器）和 HTTP 状态代码 200（“成功”）返回到 Web 浏览器。如果有任何东西阻止 HTML 被返回，那么 Web 应用程序将返回另一个状态代码 - 例如“404”来表示球队不存在。
6. 然后，Web 浏览器将开始处理返回的 HTML，发送单独的请求以获取其引用的任何其他 CSS 或 JavaScript 文件（请参阅步骤 7）。
7. Web 服务器从文件系统加载静态文件，并直接返回到浏览器（同样，正确的文件处理基于配置规则和 URL 模式匹配）。

在服务器中，更新数据库中的记录的操作将被类似地与上述过程一样处理，但是更新数据库的这一类的操作，应该指定来自浏览器的 HTTP 请求为`POST`请求。

### 完成其他工作

Web 应用程序（Web Application）的工作是接收 HTTP 请求并返回 HTTP 响应。虽然与数据库交互以获取或更新信息是非常常见的功能，但是代码也可能同时做其他事情，甚至不与数据库交互。

一个 Web 应用程序（Web Application）可能执行的额外任务的一个很好的例子就是发送一封电子邮件给用户，以确认他们在网站上的注册。该网站也可能执行日志记录或其他操作。

### 返回HTML以外的内容

服务器端网站代码并非只能在响应中返回 HTML 代码片段/文件。它可以动态地创建和返回其他类型的文件（text，PDF，CSV 等）甚至是数据（JSON，XML 等）。

将数据返回到 Web 浏览器以便它可以动态更新自己的内容（AJAX）的想法实现已经有相当长的一段时间了。最近，“单页面应用程序”已经变得流行起来，整个网站用一个 HTML 文件编写，在需要时动态更新。使用这种风格的应用程序创建的网站将大量的计算成本从服务器推向网络浏览器，并可能导致网站表现出更像本地应用程序（高度响应等）。

### 静态站点和动态站点的区别

### 静态站点

假设你写了一个 HTML 文件：

```html
<!DOCTYPE html>
<html>
<body>
    <h1>欢迎来到我的网站</h1>
    <p>这是我的个人介绍。</p>
</body>
</html>
```

然后把它放到 Web 服务器上。

当用户访问这个网站时：

![[Pasted image 20261009184731.png]]

这里的特点是：服务器不需要在每次请求时执行程序来生成网页内容，而是直接提供已经存在的文件。

例如，个人介绍网站、产品说明页、技术文档网站等，都可以做成静态站点。

### 动态站点

假设你现在开发一个网站，用户登录后可以查看自己的个人信息。

不同用户访问同一个路径，应该看到不同的内容。

例如：

- 张三登录，显示张三的信息。
- 李四登录，显示李四的信息。
- 用户修改昵称后，再次访问应该显示新昵称。

服务器就可能需要在收到请求时，查询数据库、检查用户身份、执行程序，然后生成相应结果。

![[Pasted image 20261009184759.png]]

静态站点与动态站点的区别

![[Pasted image 20261009184837.png]]

需要注意，静态站点不代表页面不能变化。静态 HTML 也可以包含 JavaScript，实现交互，甚至调用 FastAPI 获取实时数据。

因此，现代网站经常采用混合架构：服务器提供静态的 HTML、CSS、JavaScript，浏览器再通过 API 获取动态数据。

#### FastAPI的作用

这是与你当前学习最相关的部分。

假设我们写一个 FastAPI 接口：

```python
from fastapi import FastAPI

app = FastAPI()

@app.get("/hello")
def hello(name: str):
    return {"message": f"Hello {name}"}
```

当你请求：

```
GET /hello?name=Tom
```

返回：

```
{"message": "Hello Tom"}
```

而请求：

```
GET /hello?name=Alice
```

返回：

```
{"message": "Hello Alice"}
```

同一个接口，根据传入的参数返回不同的数据。

这里 FastAPI 负责动态处理请求，生成 JSON 响应。浏览器可以使用这些 JSON 数据动态更新网页。

但 FastAPI 并不是只能做动态服务，它同样能够提供静态文件。

#### 一个容易混淆的问题

你可能会想：

「静态站点和动态站点不都是客户端发送 GET 请求，服务器返回内容吗？」

完全正确。

静态与动态的区别，不在于使用 GET 还是 POST，而在于网页内容如何产生。

- 静态站点：通常直接返回提前准备好的文件。
- 动态站点：可以根据用户请求、数据库状态等生成或获取不同的内容。
![[Pasted image 20261009185413.png]]

静态站点主要提供预先生成的网页文件，动态站点能够根据请求或数据状态提供动态内容；现代 Web 应用常常采用静态前端与动态后端 API 结合的架构。

### web框架建华服务器端的web编程

服务器端 web 框架使得编写解决我们上面描述的操作的代码变得简单得多。

web 框架可以提供的一个最重要的功能就是，提供简单的机制，以将不同的资源和页面定位到具体的处理函数。这使得保持代码和各个不同形式的资源的联系变得简单。它也非常利于代码的维护，因为你可以直接改变在一个地方用来传输特定功能的 URL，而不用改变处理函数。

举个例子，我们来思考一下下面的 Django(python) 代码，这些代码将两个 URL 地址定位到两个页面。第一个地址确保了，一个包含了 `/best/` URL 的 HTTP 请求，可以被传递到一个在`views`模块的被命名为`index()`的函数。一个含有"`/best/junior`"的请求则会被传递到`junior()`视图函数。

```python
# file: best/urls.py
#

from django.conf.urls import url
from . import views

urlpatterns = [
    # example: /best/
    url(r'^$', views.index),
    # example: /best/junior/
    url(r'^junior/$', views.junior),
]
```

**备注：**在`url()`函数中的第一个参数可能看起来有点古怪 (比如`r'^junior/$`) 因为他们使用一个叫做“正则表达式”(RegEx, or RE) 的字符匹配机制。在这里，你还不需要知道正则表达式是如何工作的，除了要知道它们是如何允许我们在 URL 中匹配到字符的 (而不是像上面的硬编码) 并且知道如何在我们的视图函数中将它们用作参数。举个例子，一个真正简单的正则表达式可能会说“匹配一个大写字母，后面跟着 4 到 7 个小写字母”。

Web 框架还可以轻松地使用查看函数，从数据库获取信息。我们的数据结构是在模型中定义的，模型是定义要存储在底层数据库中的字段的 Python 类。如果我们有一个名为 Team 的模型，其中有一个“_team_type_”字段，那么我们可以使用一个简单的查询语法来取回所有具有特定类型的球队。

下面的例子得到了所有字段 team_type（区分大小写）为“junior”的所有球队的列表 - 注意格式：字段名称（team_type），后面跟着双下划线，然后是使用的匹配类型）。还有很多其他的匹配类型，我们可以组合他们。我们也可以控制返回结果的顺序和数量。

```python
#best/views.py

from django.shortcuts import render
from .models import Team


def junior(request):
    list_teams = Team.objects.filter(team_type__exact="junior")
    context = {'list': list_teams}
    return render(request, 'best/index.html', context)
```

`unior()`函数获得少年组列表后，它调用`render()`函数，传递原始的 HttpRequest，一个 HTML 模板和一个定义要包含在模板中的信息的“context”对象。 `render()`函数是一个方便的函数，它使用上下文和 HTML 模板生成 HTML，并将其返回到 `HttpResponse` 对象中

显然地 web 框架可以帮助你解决很多问题。我们在下一篇文章里将会大量讨论这些好处和一些流行的 web 框架。

### 为什么我们已经有 Python 了，还需要学习 FastAPI、Django 这样的 Web 框架？

这部分的核心结论是：

> Web 框架把处理 HTTP 请求、URL 路由、响应构造等重复性的底层工作封装起来，让开发者能够专注于编写业务逻辑。

而 FastAPI 就是这样的 Web 框架。

### 没有Web框架时，服务器需要做什么

假设你想开发一个用户信息查询服务。

客户端发送：

```
GET /users/123 HTTP/1.1
Host: localhost:8000
```

服务器需要完成以下工作：

![[Pasted image 20261009190429.png]]

没有框架并非不能实现这些功能。Python 标准库也能用于编写 HTTP 服务器，但你必须自己处理更多协议细节、错误情况和功能组织工作。

真正重要的业务逻辑可能只是：

```python
def get_user(user_id: int):
    return {"id": user_id, "name": "Tom"}
```

如果每增加一个接口，都要重复编写 HTTP 解析、路由匹配、响应构造等代码，开发效率就会很低。

这正是 Web 框架要解决的问题。

### Web框架究竟做了什么

MDN 使用 Django 举例，是为了说明 URL 路由（Routing） 这个重要概念。

例如，Django 可以规定：

|用户请求的 URL|执行的 Python 函数|
|---|---|
|`/best/`|`index()`|
|`/best/junior/`|`junior()`|

框架根据请求的路径找到对应的处理函数。MDN 后面又介绍了使用数据库模型查询数据，以及通过模板生成 HTML 页面。

你不需要学习这段 Django 代码，直接看 FastAPI 如何实现同样的功能：

```python
from fastapi import FastAPI

app = FastAPI()


@app.get("/best/")
def index():
    return {"message": "全部球队"}


@app.get("/best/junior/")
def junior():
    return {"message": "少年组球队"}
```

当用户访问 `/best/junior/` 时，FastAPI 会自动找到并执行 `junior()`，然后把返回的 Python 字典转换成 JSON 响应。

其中最值得关注的是：

```python
@app.get("/best/junior/")
```

这叫路由装饰器，它建立了一种对应关系：

`GET 请求 + /best/junior/ 路径 → junior() 函数`

这就是 MDN 所强调的 Web 框架简化服务器端编程的一个核心机制。

另外，你可以把几个组件的职责对应起来：

![[Pasted image 20261009190947.png]]

## URL：网址的组成



### 一、URL 到底是什么？

URL（Uniform Resource Locator，统一资源定位符）用于表示网络资源的位置及访问方式。

例如，你在浏览器中输入：

```python
http://127.0.0.1:8000/users/123?detail=true
```

这个 URL 告诉浏览器：使用 HTTP 协议，访问本机 8000 端口上的 `/users/123` 路径，并携带 `detail=true` 查询参数。

我们把它拆开：
![[Pasted image 20261013111358.png]]

这五部分分别是什么意思？

![[Pasted image 20261013111427.png]]

#### 1. 协议：HTTP 和 HTTPS

```
http://example.com
https://example.com
```

HTTP 是一种应用层通信协议。HTTPS 则通过 TLS 为 HTTP 通信提供加密和身份认证。

目前你只需知道，大多数公开网站使用 HTTPS，而本地 FastAPI 开发常使用 HTTP。

#### 2. 主机地址与端口

```
127.0.0.1:8000
```

这包含两个部分：

- `127.0.0.1`：回环地址，表示本机。
- `8000`：端口号，开发环境中 FastAPI 服务常监听这个端口。

你可以把 IP 地址和端口理解成：确定要连接哪台主机上的哪个网络服务。

注意，端口并非 FastAPI 固定使用 8000，你也可以把服务配置到其他端口。

#### 3. 路径 Path

```
/users/123
```

路径是 URL 中标识目标资源位置的部分。

例如：

```
/users
/users/123
/items/456
```

FastAPI 可以根据这些路径匹配不同的处理函数。

#### 4.查询字符串 Query

```
?detail=true
```

问号 `?` 表示查询字符串的开始。

如果要传递多个参数，可以使用 `&` 分隔：

```
/items?category=book&limit=10
```

表示两个查询参数：

- `category=book`
    
- `limit=10`
    

注意，URL 中的查询参数值以文本形式传输，FastAPI 可以再根据 Python 类型注解将它们解析为 `int`、`bool` 等类型。

### 二、一个 URL 和 HTTP 请求有什么关系？

现在把前面学过的 HTTP 与 URL 联系起来。

假设你在浏览器输入：

```
http://127.0.0.1:8000/users/123?detail=true
```

浏览器会向服务器发送一个类似这样的 HTTP/1.1 请求：

```
GET /users/123?detail=true HTTP/1.1
Host: 127.0.0.1:8000
```

这里有两个重点。

第一：URL 不等于 HTTP 请求。

URL 是资源地址。HTTP 请求则是客户端发送给服务器的消息，其中包含请求方法、目标地址信息、Headers，以及可选的 Body。

第二：HTTP 请求方法不是 URL 的组成部分。

GET、POST 是 HTTP 请求方法。同一个 URL，可以根据请求方法的不同，匹配不同的服务端处理逻辑。

### 三、FastAPI 如何使用 URL？

看下面的代码：

```python
from fastapi import FastAPI

app = FastAPI()


@app.get("/users/{user_id}")
def get_user(user_id: int, detail: bool = False):
    return {
        "user_id": user_id,
        "detail": detail
    }
```

当浏览器访问

```
http://127.0.0.1:8000/users/123?detail=true
```

FastAPI 会识别：

```
user_id = 123
detail = True
```

最终返回：

```JSON
{
    "user_id": 123,
    "detail": true
}
```

这里：

- `user_id` 来自 URL 路径。
    
- `detail` 来自 URL 查询字符串。
    

这两种参数正好是我们接下来要分别学习的 Path Parameters 和 Query Parameters。

### 四、还有一个需要认识的符号：`#`

完整 URL 还可能包含 Fragment（片段标识符）：

```
https://example.com/docs?page=2#chapter3
```

其中 `#chapter3` 通常用于定位页面中的某个部分。

Fragment 不会作为 HTTP 请求目标发送给服务器，它通常由浏览器在客户端处理。FastAPI 因此不会直接从 HTTP 请求目标中获取 `#chapter3`。

## Path Parameters：路径参数

上一课我们已经学会分析 URL 的结构。这一课重点解决一个问题：

客户端通过 URL 路径传递数据时，FastAPI 如何识别、提取和校验这些数据？

本课结束后，你应该能够解释：

1. 什么是路径参数，什么时候使用？
2. `/items/{item_id}` 中的 `{item_id}` 为什么要加大括号？
3. `item_id: int` 如何实现数据类型转换与校验？
4. 为什么有时候返回 HTTP 404，有时候返回 HTTP 422？
5. 为什么 FastAPI 的路由声明顺序很重要？

### 一、什么是 Path Parameters？

假设我们要开发一个商品查询 API。

数据库里有三个商品：

![[Pasted image 20261013122518.png]]

现在客户端想查询不同的商品，可以使用不同的 URL：

```
GET /items/101
GET /items/102
GET /items/103

```

显然，这些请求具有共同的结构：

```
/items/商品ID
```

我们不可能为每个商品都手动编写一个函数：

```python
@app.get("/items/101")
def get_item_101():
    ...

@app.get("/items/102")
def get_item_102():
    ...
```

因此，FastAPI 允许我们使用一个动态的路径模板：

```
@app.get("/items/{item_id}")
```

其中 `{item_id}` 就是路径参数（Path Parameter），也可以叫做路径变量。

![[Pasted image 20261013211302.png]]

注意：`{item_id}` 是 FastAPI 的路由模板语法，不是 HTTP 协议本身规定的格式。

### 二、用FastAPI实现路径参数

创建一个 `main.py` 文件

```python
from fastapi import FastAPI

app = FastAPI()


@app.get("/items/{item_id}")
def read_item(item_id: int):
    return {
        "item_id": item_id,
        "python_type": type(item_id).__name__
    }
```

逐行理解

#### 1.@app.get("/items/{item_id}")



这句代码是在告诉 FastAPI：

当服务器收到匹配 `/items/某个值` 的 GET 请求时，就执行下面注册的函数。

例如，以下路径都可以匹配：

```
/items/1
/items/25
/items/abc
```

路由匹配成功，不代表参数校验一定成功。 比如 `abc` 可以匹配路径模板，但后面的整数校验会失败。

#### 2. def read_item(item_id: int):

这里的 `item_id` 是一个 Python 函数参数。

FastAPI 通过名称 `item_id`，把 URL 路径里的对应值与这个参数关联起来。

注意，路由模板里的名称和函数参数名称必须对应。

例如：

```
@app.get("/items/{item_id}")
def read_item(item_id: int):    ...
```

是正确的。

但是如果写成：

```
@app.get("/items/{item_id}")
def read_item(product_id: int):    ...
```

`product_id` 就不会自动得到路径里的 `item_id`。它会被当作另一个参数处理，因此不符合我们的预期。

#### 3. item_id: int 的作用

还记得之前学习的 Python 类型提示吗？

```
item_id: int
```

普通 Python 函数不会仅凭这个声明就强制转换参数，但 FastAPI 会读取该类型注解。

当收到：

```
GET /items/101 HTTP/1.1
```

时，处理过程如下：

① 客户端发送请求 `GET /items/101`

② FastAPI 匹配路由 `"/items/{item_id}"`

③ 提取路径参数 `item_id = "101"`

URL 路径中的原始文本

④ 根据类型注解解析和校验 `"101"` → `101`

str → int

⑤ 调用处理函数 `read_item(item_id=101)`

⑥ 返回 JSON 响应 `{"item_id":101,"python_type":"int"}`

这里 FastAPI 使用 Pydantic 的校验机制，把从 URL 中提取的文本解析为 Python 整数。


这也解释了为什么 FastAPI 官方教程一开始就要求你学习 Python 类型提示。

### 三、实际运行：观察校验结果

在终端中执行：

```
fastapi dev main.py
```

然后用浏览器访问以下地址：

![[Pasted image 20261013211953.png]]

这里需要重点区分两种错误。

#### HTTP 404：路由不存在

```
GET /items HTTP/1.1
```

我们只定义了：

```
@app.get("/items/{item_id}")
```

但这个请求中没有提供路径参数对应的路径段，因此没有匹配到已注册的路由。

FastAPI 默认返回 404 Not Found。

#### HTTP 422：找到了路由，但数据不符合要求

```
GET /items/abc HTTP/1.1
```

FastAPI 可以匹配到 `/items/{item_id}`，但 `abc` 不能解析为整数。

因此会返回 HTTP 422，响应体包含类似：

```JSON
{
  "detail": [
    {
      "type": "int_parsing",
      "loc": ["path", "item_id"],
      "msg": "Input should be a valid integer, unable to parse string as an integer",
      "input": "abc"
    }
  ]
}
```

这里的 `loc` 表示校验错误发生的位置：路径参数 `item_id`。

关键区别：404 通常意味着没有匹配到资源或路由；422 在这里意味着匹配了路由，但请求参数校验失败。

### 四、为什么路由声明顺序很重要？

看下面的例子：

```python
@app.get("/users/me")
def read_current_user():
    return {"user": "当前登录用户"}


@app.get("/users/{user_id}")
def read_user(user_id: int):
    return {"user_id": user_id}
```

我们注册了两个路由：

![[Pasted image 20261013212141.png]]

如果客户端访问 `/users/me`，应该执行 `read_current_user()`。

但如果把两个路由的声明顺序反过来：

```python
@app.get("/users/{user_id}")
def read_user(user_id: int):
    return {"user_id": user_id}


@app.get("/users/me")
def read_current_user():
    return {"user": "当前登录用户"}
```

那么 `/users/me` 可能先匹配到 `/users/{user_id}`，FastAPI 会尝试将 `"me"` 解析为整数，最终返回 HTTP 422，而不会继续执行第二个函数。

所以需要记住：

静态路径通常应该写在可能覆盖它的动态路径前面。

### 五、路径参数还有哪些特殊情况？

官方文档还介绍了两个进阶用法。现在只需要认识它们。

#### 1. 限定路径参数可以使用哪些值：Enum

例如，我们希望用户只能通过路径选择 `gpt` 或 `qwen`：

```python
from enum import Enum
from fastapi import FastAPI

app = FastAPI()


class ModelName(str, Enum):
    gpt = "gpt"
    qwen = "qwen"


@app.get("/models/{model_name}")
def get_model(model_name: ModelName):
    return {"model": model_name.value}
```

这里 `ModelName` 是一个枚举类型，限制了允许的参数值。

![[Pasted image 20261013212602.png]]

#### 2. 路径参数本身包含斜杠

通常 `{item_id}` 匹配的是一个路径段。但如果希望参数捕获剩余的多级路径，可以使用

```python
@app.get("/files/{file_path:path}")
def get_file(file_path: str):
    return {"file_path": file_path}
```

例如 `/files/docs/guide.md`，可以提取出 `file_path = "docs/guide.md"`。

这属于 Starlette 提供的路径转换器能力，现在理解其用途即可。

另外，路径参数在 FastAPI 中通常是必填的。即使你给函数参数设置了默认值，也不能让一个缺少对应路径段的 URL 自动匹配该路由。

## Query Parameters：查询参数

查询参数是什么、与路径参数有什么区别、如何设置默认值和可选参数，以及 FastAPI 如何进行类型校验。

### 一、什么是 Query Parameters？

上一课我们学习了 Path Parameters：

```
http://127.0.0.1:8000/items/123
```

其中 `123` 是路径参数，用于标识具体商品。

现在假设我们想获取一个商品列表，但有两个要求：

- 跳过前 5 个商品。
- 只返回接下来的 10 个商品。

这时可以使用查询参数：

```
http://127.0.0.1:8000/items/?skip=5&limit=10
```

![[Pasted image 20261013213936.png]]

这里有两个新的符号：

- `?`：表示查询字符串的开始。
- `&`：分隔多个查询参数。
- 
Query Parameters 通常以 `key=value` 的形式出现在 URL 中，例如 `skip=5`、`limit=10`。

路径参数通常用来确定访问哪个资源，查询参数通常用于过滤、搜索、排序、分页等操作。

### 二、FastAPI 如何识别查询参数？

看一个完整例子：

```python
from fastapi import FastAPI

app = FastAPI()

@app.get("/items/")
def read_items(skip: int = 0, limit: int = 10):
    return {
        "skip": skip,
        "limit": limit
    }
```

重点看这行代码：

```python
def read_items(skip: int = 0, limit: int = 10):
```

这里的 `skip` 和 `limit` 为什么是查询参数？

因为 FastAPI 会检查路由：

```python
@app.get("/items/")
```

它发现 `skip` 和 `limit` 都没有出现在路径模板里，而且都是简单类型，所以会自动将它们识别为查询参数。

对比上一课：

```python
@app.get("/items/{item_id}")
def read_item(item_id: int):
```

这里的 `item_id` 出现在路径模板里，所以被识别为路径参数。

FastAPI 主要通过参数是否出现在路径模板中，来区分简单类型的路径参数和查询参数。

*三种请求有什么区别？*

![[Pasted image 20261013214357.png]]

第一种请求没有提供参数，因此 FastAPI 使用函数定义中的默认值。

第三种请求同时提供两个参数，因此 FastAPI 使用客户端传入的值。

另外，虽然 URL 里的 `5` 和 `20` 原本是文本，但 FastAPI 会根据 `int` 类型注解，将它们解析为整数。

如果访问：

```
/items/?skip=abc
```

因为 `abc` 无法解析为整数，FastAPI 会返回 HTTP 422。

### 三、必填参数、默认值与可选参数

这是本课最容易混淆的知识点。

看下面三个函数参数声明：

```python
def search(
    keyword: str,
    page: int = 1,
    q: str | None = None
):
    ...
```

![[Pasted image 20261013214840.png]]

假设把它们放进 FastAPI：

```python
@app.get("/search")
def search(
    keyword: str,
    page: int = 1,
    q: str | None = None
):
    return {
        "keyword": keyword,
        "page": page,
        "q": q
    }
```

客户端访问：

```
/search?keyword=python
```

返回：

```JSON
{
    "keyword": "python",
    "page": 1,
    "q": null
}
```

这里 JSON 的 `null` 对应 Python 的 `None`。

如果访问：

```
/search
```

则会返回 422，因为必填参数 `keyword` 没有提供。

还有一个重要细节：

```
q: str | None
```

虽然允许 `None`，但因为没有设置默认值，在 FastAPI 中它仍然是必填参数。

只有写成：

```
q: str | None = None
```

才表示可以不传这个查询参数。

### 四、查询参数也可以是 bool 类型

```python
@app.get("/items/{item_id}")
def read_item(
    item_id: int,
    short: bool = False
):
    return {
        "item_id": item_id,
        "short": short
    }
```

这里同时使用了路径参数和查询参数。

例如：

```
/items/123?short=true
```

FastAPI 会解析为：

```
item_id = 123
short = True
```

`short=true`、`short=1`、`short=yes` 等都可以被解析为 `True`。

**为什么都会被解析为True？**
![[Pasted image 20261013220904.png]]
### 五、总结 Path 和 Query 的区别

![[Pasted image 20261013220158.png]]

## Request Body：请求体与 JSON

这是 HTTP 预备知识的最后一课。我们要把之前学习的 POST、JSON、Pydantic、BaseModel 和 Python 类型注解 联系起来。

本课目标：

1. 理解 Request Body 是什么，与 Path、Query 有什么区别。
2. 理解 JSON 数据如何传输到 FastAPI。
3. 掌握用 Pydantic `BaseModel` 接收和校验请求体。
4. 能自己编写一个接收 JSON 的 POST 接口。

### 一、为什么需要 Request Body？

假设现在开发一个实验样品管理服务，需要向服务器提交一份样品数据：

```JSON
{
  "name": "Sample_A",
  "concentration": 2.5,
  "unit": "mg/L",
  "valid": true
}
```

你之前学习的两种参数传递方式是：

**Path Parameters：通过 URL 路径传递数据。**

```
/samples/123
```

**Query Parameters：通过 URL 查询字符串传递数据。**

```
/samples?name=Sample_A&concentration=2.5
```

虽然查询参数也能传递这些数据，但如果需要提交几十个字段、复杂数组或嵌套数据结构，全部放在 URL 中就不方便了。

这时可以将数据放在 **HTTP 请求体（Request Body）** 中。

例如：

```http
POST /samples HTTP/1.1
Content-Type: application/json

{
  "name": "Sample_A",
  "concentration": 2.5,
  "unit": "mg/L",
  "valid": true
}
```

这里可以把 HTTP 请求分成三个部分：

![[Pasted image 20261013221510.png]]

核心理解：Request Body 是 HTTP 消息中用来携带数据的部分，它并不等于 JSON。 JSON 只是请求体可以采用的一种常见数据格式。

POST、PUT、PATCH 等请求经常使用 Body；GET 通常不使用请求体。

### 二、使用 Pydantic 接收 Request Body

这是本课最重要的部分。

先看完整代码，建议复制到 `main.py` 中运行：

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


class Sample(BaseModel):
    name: str
    concentration: float
    unit: str = "mg/L"
    valid: bool = True


@app.post("/samples/")
def create_sample(sample: Sample):
    return {
        "name": sample.name,
        "concentration": sample.concentration,
        "unit": sample.unit,
        "valid": sample.valid
    }
```

我们逐步拆解。

#### 1. class Sample(BaseModel) 是什么？

```python
class Sample(BaseModel):
    name: str
    concentration: float
    unit: str = "mg/L"
    valid: bool = True
```

你之前已经学过 Pydantic，这里定义了一个数据模型，规定客户端提交的数据应符合什么结构。

![[Pasted image 20261013221847.png]]

注意：这里还没有接收任何 HTTP 请求，只是在定义数据结构。

#### 2. @app.post("/samples/") 是什么？

```python
@app.post("/samples/")
```

这就是之前学过的路由装饰器。

它告诉 FastAPI：当客户端向 `/samples/` 发送 POST 请求时，执行下面的处理函数。

#### 3.sample: Sample 为什么是请求体？

```python
def create_sample(sample: Sample):
```

这里和之前的路径参数、查询参数非常相似，但是有一个重要区别。

FastAPI 会识别 `Sample` 是一个 Pydantic 模型，因此默认从 Request Body 中读取数据，用这些数据创建 `Sample` 模型实例。

![[Pasted image 20261013222345.png]]

这里有两个需要记住的知识点：

第一，函数中的 `sample` 是 Pydantic 模型实例，不是原始 JSON 字符串。

因此，可以直接使用 `sample.name`、`sample.concentration` 等方式访问字段。

第二，客户端提交的 JSON 不需要额外包一层 `"sample"` 键。对于这个只有一个 Pydantic 请求体参数的例子，FastAPI 默认直接用 JSON 对象的字段创建 `Sample` 实例。

这也是为什么之前学习 Pydantic 是必要的。

#### 4.return返回了什么？

```python
return {
    "name": sample.name,
    "concentration": sample.concentration,
    "unit": sample.unit,
    "valid": sample.valid
}
```

这里返回的是 Python 字典。

FastAPI 会把它转换成 JSON 响应，发送给客户端。

注意区分：

- Request Body：客户端发送给服务器的数据。
    
- Response Body：服务器返回给客户端的数据。
    

而且这里的示例只完成了数据接收、校验与返回，还没有将样品保存到数据库。

### 三、如果客户端发送的数据不符合要求呢？

这正是 Pydantic 发挥作用的地方。

![[Pasted image 20261013222616.png]]

![[Pasted image 20261013222629.png]]

这再次证明：

Pydantic 不只是检查数据类型，也可以根据预定义规则进行数据解析和转换。

### 四、如何实际测试 POST 请求？

之前我们测试 GET 请求，通常直接把 URL 输入浏览器。

但浏览器地址栏不能直接指定发送 POST 请求，所以这次推荐使用 FastAPI 自动生成的 API 文档。

首先，在代码所在目录运行：

```
fastapi dev main.py
```

然后访问：

![[Pasted image 20261013222716.png]]

![[Pasted image 20261013222748.png]]

### 五、Path、Query 和 Body 能同时存在吗？

完全可以。 一个 FastAPI 接口可以同时接收三种来源的数据。

例如：

```python
@app.post("/samples/{sample_id}/analyze")
def analyze_sample(
    sample_id: int,
    sample: Sample,
    detail: bool = False
):
    return {
        "sample_id": sample_id,
        "name": sample.name,
        "concentration": sample.concentration,
        "detail": detail
    }
```

客户端发送：

```http
POST /samples/123/analyze?detail=true HTTP/1.1
Content-Type: application/json

{
  "name": "Sample_A",
  "concentration": 2.5
}
```

FastAPI 会自动识别三个参数的来源：

![[Pasted image 20261013222907.png]]

这其实就是 FastAPI 最核心的设计之一：根据路由模板和 Python 类型声明，自动决定数据从哪里来，以及如何解析和校验。

如果以后需要把单个 `int`、`str` 等简单类型明确声明为请求体参数，也可以使用 `Body()`。这属于后面更深入的参数声明内容，现在暂时不需要掌握。