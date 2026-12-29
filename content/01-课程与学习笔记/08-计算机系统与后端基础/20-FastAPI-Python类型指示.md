# FastAPI · 一个请求怎样变成有类型的 Python 参数

[[01-课程与知识笔记/01-编程基础与开发工具/01-Python/Python|先看 Python 类型注解]] · [[01-课程与知识笔记/03-计算机系统基础/03-计算机网络/HTTP：客户端服务端交互概述|查看原始 HTTP 报文]]

从最小练习 `/hello/{name}` 开始。路由函数的 `name: str` 看起来像普通参数，调用点却藏在框架里。为了看清这件事，把它扩成一个文本分析接口，仍然只在内存中运行。

## 一、普通 Python 的类型提示什么时候生效

```python
def repeat(text: str, n: int) -> str:
    return text * n

assert repeat("a", 3) == "aaa"
assert repeat(3, "a") == "aaa"  # 故意传反，静态检查器会提示
```

第二次也能成功，因为运行时实际执行的是 `3 * "a"`，Python 允许这个操作。注解描述了调用约定，普通函数调用并不会因此自动校验。FastAPI 在建立路由时读取函数签名，收到请求后才按声明解析和验证输入。

| 写法 | 描述的约束 | 常见误读 |
| --- | --- | --- |
| `list[str]` | 列表里的各元素应是字符串 | 只写 `list` 不能说明元素类型 |
| `dict[str, int]` | 键为字符串，值为整数 | 类型并不保证一定存在某个键 |
| `tuple[int, int]` | 固定两个整数 | 任意长度要写 `tuple[int, ...]` |
| `str \| None` | 值可以是字符串或 None | 能取空值和能省略参数是两件事 |
| `Annotated[int, Path(gt=0)]` | 基础类型是整数，另附正数约束与参数来源 | 实际执行额外约束需要读取元数据的框架 |

对于 Pydantic v2 模型，`note: str | None` 仍要求传入字段，可以显式传 JSON 的 `null`。写成 `note: str | None = None` 才允许省略并给出默认值。URL 查询串里的 `?note=null` 通常是四个字母，和 JSON 的空值不同。

## 二、把一条 POST 拆成三份

```http
POST /samples/123/analyze?detail=true HTTP/1.1
Host: api.example.org
Content-Type: application/json
Content-Length: 23

{"text":"hi","top_k":2}
```

| 接口参数 | 数据从哪里来 | 进入函数时的值 | 传错时先看 |
| --- | --- | --- | --- |
| `sample_id` | 路由模板里同名的路径段 | `123`，整数 | `path → sample_id` |
| `detail` | 查询字符串，省略时使用默认值 | `True`，布尔值 | `query → detail` |
| `sample` | JSON 正文映射到模型 | `Sample(text="hi", top_k=2)` | `body → text` 等字段 |

路径决定处理哪条资源。查询参数控制这次展示方式。正文携带待处理的结构化数据。三者可以同时存在。单个普通标量未出现在路径里时通常按查询参数处理，需要放入正文可显式使用 `Body`。有多个正文参数时应核对生成的接口模式，外层可能多一层参数名。

## 三、写一个能跑通的最小接口

在含 FastAPI、Pydantic v2 和测试客户端依赖的 Python 3.10+ 环境中，把本节及下节代码按顺序放到同一文件。程序只返回文本的前几个字符，方便逐字段检查。它不调用模型，也不写数据库。

```python
from typing import Annotated

from fastapi import FastAPI, HTTPException, Path, Query
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

app = FastAPI()

class Sample(BaseModel):
    text: str = Field(min_length=1)
    top_k: int = Field(default=2, ge=1, le=8)

class Result(BaseModel):
    sample_id: int
    length: int
    preview: str | None = None

@app.post("/samples/{sample_id}/analyze", response_model=Result)
def analyze(
    sample_id: Annotated[int, Path(gt=0)],
    sample: Sample,
    detail: Annotated[bool, Query()] = False,
):
    if sample_id != 123:  # 用一个已知 ID 模拟资源查询
        raise HTTPException(status_code=404, detail="sample not found")
    return {
        "sample_id": sample_id,
        "length": len(sample.text),
        "preview": sample.text[:sample.top_k] if detail else None,
        "internal_counter": 17,
    }
```

先推演再运行。路径字符串 `"123"` 转成整数，`detail=true` 转为真，正文中 `top_k` 通过范围检查。返回字典有四个字段，输出模型只有三个。正常响应不会带出内部计数。真实业务中仍应从源头筛选允许返回的字段，调试日志也需要单独控制。

> [!tip] 为什么 `"false"` 没有变成真
> `bool("false")` 是 Python 的非空字符串判断，结果为真。这里的校验器按布尔文本解析，接受的值包括 `true`、`1`、`yes` 及相应的假值。无效文本会产生校验错误。需要严格 JSON 类型时另行配置严格校验，并考虑 URL 参数本身是文本。

## 四、从失败样例看分层

```python
client = TestClient(app)
path = "/samples/123/analyze"
payload = {"text": "hi", "top_k": 2}

for value in ["true", "1", "yes"]:
    response = client.post(path, params={"detail": value}, json=payload)
    assert response.status_code == 200
    assert response.json() == {"sample_id": 123, "length": 2, "preview": "hi"}

assert client.post(path, json=payload).json()["preview"] is None
assert client.post(path + "?detail=false", json=payload).json()["preview"] is None
assert client.get(path).status_code == 405
assert client.post("/unknown", json=payload).status_code == 404
missing = client.post("/samples/124/analyze", json=payload)
assert missing.status_code == 404 and missing.json()["detail"] == "sample not found"

cases = [
    ("/samples/abc/analyze", payload, ["path", "sample_id"]),
    ("/samples/0/analyze", payload, ["path", "sample_id"]),
    (path + "?detail=maybe", payload, ["query", "detail"]),
    (path, {"top_k": 3}, ["body", "text"]),
    (path, {"text": "hi", "top_k": 9}, ["body", "top_k"]),
]
for url, data, location in cases:
    result = client.post(url, json=data)
    assert result.status_code == 422
    assert result.json()["detail"][0]["loc"] == location
    print(result.status_code, location)
```

本机复算使用 Python 3.13、FastAPI 0.143.0、Pydantic 2.10.3 与 httpx 0.28.1。该环境在导入测试客户端时提示当前 httpx 适配方式将弃用。练习保留框架提供的 TestClient 入口，不依赖警告文本。

这段测试固定每次只改一项。`abc` 无法解析成整数，`0` 能解析却不满足正数约束。同一错误位置可能对应不同原因，继续读错误的 `type` 和 `msg`。生产代码可以有自定义异常处理器，测试应依据自己的接口契约。

```mermaid
flowchart TD
    A[请求] --> B{路径匹配}
    B -->|否| C[404 路由未找到]
    B -->|是| D{方法匹配}
    D -->|否| E[405]
    D -->|是| F{输入合法}
    F -->|否| G[422 定位输入]
    F -->|是| H{样本存在}
    H -->|否| I[404 业务资源不存在]
    H -->|是| J[响应模型筛选字段]
```

## 五、把旧笔记里的两个疑问做成实验

**路由次序。** 假设先注册 `/users/{user_id}`，其中函数参数声明为 `int`，后注册 `/users/me`。普通占位符可能先匹配 `me`，随后整数解析失败。把固定路径放前面，让它先有匹配机会。

**接口契约。** 从应用拿到 OpenAPI 描述，确认哪些字段属于 URL。即使前端和后端分开开发，也能以同一份契约为依据。

```python
op = app.openapi()["paths"]["/samples/{sample_id}/analyze"]["post"]
sources = {p["name"]: p["in"] for p in op["parameters"]}
assert sources == {"sample_id": "path", "detail": "query"}
assert "application/json" in op["requestBody"]["content"]

def order_status(fixed_first):
    demo = FastAPI()
    def me():
        return {"user": "me"}
    def numbered(user_id: int):
        return {"user": user_id}
    routes = [("/users/me", me), ("/users/{user_id}", numbered)]
    for route, func in (routes if fixed_first else reversed(routes)):
        demo.get(route)(func)
    return TestClient(demo).get("/users/me").status_code

assert order_status(True) == 200
assert order_status(False) == 422
```

> [!question]- 自测 · 把 `top_k=8` 放进查询串，正文只传 `{"text":"hello"}`，会截取几个字符？
> 当 `detail=true` 时只截两个。`top_k` 声明在正文模型内，这个接口没有声明对应的查询参数。把这条输入加入测试，再尝试把它改成一个显式的 Query 参数，比较两份 OpenAPI。

延伸阅读 [请求体与参数来源](https://fastapi.tiangolo.com/tutorial/body/) · [查询参数转换](https://fastapi.tiangolo.com/tutorial/query-params/) · [TestClient 测试](https://fastapi.tiangolo.com/tutorial/testing/)

