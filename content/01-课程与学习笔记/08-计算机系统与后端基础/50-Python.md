# Python 语言与工程实践

[[01-课程与知识笔记/01-编程基础与开发工具/00-编程与工具导航|编程与工具导航]]　·　[[01-课程与知识笔记/02-后端开发与中间件/01-Web开发框架/FastAPI/FastAPI-Python类型提示|FastAPI 参数与类型校验]]　·　[[01-课程与知识笔记/04-大模型与Agent/01-数学与深度学习基础/01-数学基础|深度学习中的数学基础]]　·　[[01-课程与知识笔记/04-大模型与Agent/03-Agent原理与工程实践/01-Agent基础与经典范式/02-函数调用与工具注册|工具调用实验]]

一个能调用工具的 Agent 里，工具函数被放进字典，消息被放进列表，模型的回答一小段一小段地传回来。要看懂它，先追三个问题。

1. **谁在共享同一份数据？** 复制对话历史后，改一条消息为什么会影响原来的对话？
2. **哪段代码何时执行？** 注册工具时要写 `search` 还是 `search()`？装饰器又在什么时候运行？
3. **下一步由谁推进？** 读文件、拉取生成器、等待协程，都可能分多次得到结果。它们各自把进度保存在什么地方？

用 Python 3.11 或更高版本。下面每个 Python 代码块都可以单独放进空文件执行，只用标准库。先猜 `assert` 左边会得到什么，再运行验证。没有输出且正常结束，表示示例中的断言通过。

**快速定位**　[[#数据类型与控制流|容器和循环]] · [[#赋值与复制|浅拷贝与深拷贝]] · [[#函数与参数|函数]] · [[#对象与方法|类]] · [[#作用域与闭包|闭包]] · [[#装饰器与工具注册|装饰器]] · [[#类型注解|类型]] · [[#异常处理|异常]] · [[#模块与环境|环境]] · [[#文件与目录|文件]] · [[#迭代器与生成器|迭代]] · [[#异步函数与并发|异步]] · [[#综合实验|日志实验]]

## 数据类型与控制流

### 把一条工具调用记录拆开

```python
event = {"name": "search", "ok": True, "latency_ms": 0, "tags": ["docs"]}
assert event["name"] == "search"
assert event.get("latency_ms") == 0
assert event.get("tokens") is None
assert event["tags"][0] == "docs"
```

字典把字段名映射到值，一条记录可以同时包含字符串、布尔值、整数和列表。`list`、`tuple`、`str`、`set`、`dict` 是五种常见容器或序列。遇到计数、概率、开关、缺失值，还要用到 `int`、`float`、`bool`、`None`。

| 想做什么 | 选择 | 容易忽略的约束 |
| --- | --- | --- |
| 按时间保存每条消息 | `list` | 有序、允许重复，尾部追加用 `append` |
| 组合两个字段作索引 | `tuple` | 元组长度固定，内部元素都可哈希时才能充当字典键 |
| 保存模型返回的文本 | `str` | 不可原地改字符。字节流需按约定编码解码 |
| 判断某个调用 ID 是否已处理 | `set` | 元素可哈希，去重，不能依赖遍历顺序 |
| 用工具名找到处理函数 | `dict` | 键唯一，重复赋值会覆盖旧值，迭代按插入顺序 |

`event["tokens"]` 在字段缺失时抛出 `KeyError`。`event.get("tokens")` 适合缺失时允许返回 `None` 的字段。如果要区分“键缺失”和“这个键的值就是 `None`”，先检查 `"tokens" in event`。

**一个容易高估失败率的例子。** 要计算“有耗时数据的请求中，失败占多少”。数据里有 0 毫秒的缓存命中，还有没上报耗时的请求。

```python
rows = [
    {"ok": True, "ms": 0},
    {"ok": False, "ms": 36},
    {"ok": True},
]
observed = [row for row in rows if row.get("ms") is not None]
failed = sum(not row["ok"] for row in observed)
rate = failed / len(observed) if observed else None
assert rate == 0.5
assert [row["ms"] for row in rows if row.get("ms")] == [36]
```

最后一行故意用了真值判断。`0`、`None`、空容器都被过滤，分母从 2 变成 1。统计口径决定筛选条件。若没有观测值，用 `None` 表达无法计算，和失败率为 0 有明确区别。

### 遍历、查找和排序

```python
names = ["search", "read", "search", "save"]
times = [8, 2, 5, 7]
pairs = list(zip(names, times, strict=True))
slow = sorted(pairs, key=lambda pair: pair[1], reverse=True)
assert slow[:2] == [("search", 8), ("save", 7)]
assert pairs[-1] == ("save", 7)

for index, (name, ms) in enumerate(pairs, start=1):
    if name != "search":
        continue
    if ms > 6:
        break
else:
    raise LookupError("没有发现慢查询")
assert index == 1

totals = {}
for name, ms in pairs:
    totals[name] = totals.get(name, 0) + ms
assert totals == {"search": 13, "read": 2, "save": 7}
```

- `zip` 默认在较短的一侧结束。模型回答和评分必须逐项对齐时，加 `strict=True`，长度不同时迭代会报错。
- `for ... else` 的 `else` 在循环正常耗尽时运行，空序列也会进入。上面的 `break` 让它跳过 `else`。
- `slow[:2]` 取前两个元素，不含下标 2。`sorted` 返回新列表，`pairs.sort(...)` 会原地排序并返回 `None`。
- `while` 适合事前不知道循环次数的场景，例如循环读取直到数据源结束。Agent 还需设轮数上限，避免模型持续发起工具请求。

### 输入输出与常用内置函数

| 写法 | 结果或含义 |
| --- | --- |
| `int("08")`、`float("0.25")` | 数值 8、0.25。`input()` 返回字符串，空输入和非法格式要单独处理 |
| `bool("False")` | 得到 `True`，非空字符串为真。解析开关应先约定允许的文本值 |
| `" a,b ".strip().split(",")` | 得到两个字段。若字段本身含逗号和引号，换用 `csv` 模块 |
| `"".join(["你", "好"])` | 合并成 `"你好"`。可先收集输出片段，再一次拼接 |
| `divmod(125, 60)` | 得到 `(2, 5)`，同时给出商和余数 |
| `round(2.5)`、`round(3.5)` | 分别得到 2 和 4。恰好居中才用偶数规则，会受浮点表示影响 |
| `all([])`、`any([])` | 分别为 `True`、`False`。要求至少有一项达标时要考虑空输入 |
| `isinstance(True, int)` | 得到 `True`，`bool` 是 `int` 的子类。严格限制正整数时要考虑这一点 |

终端进度条常写 `print(f"\r已完成 {i}/{n}", end="", flush=True)`。`\r` 让光标回到当前行开头，`\n` 换行。`flush=True` 请求立即刷新 Python 的输出缓冲，下一层管道或日志采集器仍可能缓冲。进度文本变短时还要覆盖旧字符。普通日志更适合每条记录独占一行。

## 赋值与复制

### 先画引用，再看程序

原来的例子用 `[10, 20, 30, [40, 50]]` 说明浅拷贝和深拷贝。把最里面的列表换成对话消息，问题就很具体了。希望分两条分支尝试不同提示词，但又不想改动原始会话。

```python
from copy import deepcopy

history = [{"role": "user", "content": "查订单"}]
alias = history
branch = history.copy()
snapshot = deepcopy(history)

assert alias is history
assert branch is not history
assert branch[0] is history[0]
assert snapshot[0] is not history[0]

branch.append({"role": "assistant", "content": "请给订单号"})
branch[0]["content"] = "查物流"
assert len(history) == 1
assert history[0]["content"] == "查物流"
assert snapshot[0]["content"] == "查订单"
```

```mermaid
flowchart LR
    h["history"] --> a["列表 A"]
    n["alias"] --> a
    b["branch"] --> c["列表 B"]
    a --> m["消息 1 · 查物流"]
    c --> m
    c --> r["消息 2 · 请给订单号"]
    s["snapshot"] --> d["列表 C"]
    d --> t["消息副本 · 查订单"]
```

`append` 改的是列表 B。`branch[0]["content"] = ...` 先从 B 取出消息 1，再改消息 1 的字段。A 的第一项也指向消息 1，所以通过 A 读到的内容跟着变了。

判断用哪种复制，先找到准备修改的对象。只向尾部追加消息，复制列表就够。只改一条消息的顶层字段，可以让 `branch[0] = {**branch[0], "content": "查物流"}` 创建并替换那一项。若另有嵌套字典要改，还得复制相应层级。`deepcopy` 适合需要隔离的普通嵌套数据，耗时与内存取决于可达对象，不适合拿来克隆网络连接等资源。

`==` 比较值，`is` 比较对象身份。`n = 1` 后执行 `n += 1`，名称 `n` 改为指向值为 2 的整数。整数本身不能被改写。不要用小整数碰巧共享身份的现象推断数值相等。

> [!question] 三行表格为什么改一行，另外两行也变了？
> `row = [0, 0]` 后写 `rows = [row] * 3` 让三个位置共享同一行。写成 `rows = [list(row) for _ in range(3)]`，每次循环才会新建一行。判断时可以直接比较 `rows[0] is rows[1]`。

[Python 文档对浅拷贝与深拷贝的说明](https://docs.python.org/zh-cn/3/library/copy.html)还解释了递归数据结构为什么需要记住已经复制过的对象。

## 函数与参数

### 斜杠、星号与多返回值

把旧例子中的 `greeting(name, /, gender, *, age, height)` 换成一次工具请求。最左边放必须给出的工具名，最右边放需要明确含义的策略参数。

```python
def request(tool, /, query, *tags, timeout=5, **options):
    return tool, query, tags, timeout, options

args = ("search", "迭代器", "python", "docs")
settings = {"timeout": 2, "limit": 3}
tool, query, tags, timeout, options = request(*args, **settings)
assert (tool, query) == ("search", "迭代器")
assert tags == ("python", "docs")
assert timeout == 2 and options == {"limit": 3}
assert request("read", query="a.txt")[2] == ()
```

定义时，从左向右看。

1. `/` 前的 `tool` 只能按位置传入。
2. `query` 可以用位置，也可以写 `query=...`。
3. `*tags` 把剩余位置参数打包成元组。若不需要收集它们，可写一个单独的 `*`。
4. 星号后的 `timeout` 只能用关键字传入。`request("search", "abc", 2)` 会把 2 收进 `tags`，超时仍为 5。
5. `**options` 收集未被其他关键字形参接收的键值对。这样能扩展配置，也可能默默接受 `timout` 等拼写错误。对外入口要校验允许的字段。

调用时方向反过来，`*args` 展开位置参数，`**settings` 展开关键字参数。逗号把返回的五项打包成一个元组，调用方再按位置解包。下游只需要头尾两项时，可以用 `first, *middle, last = result` 接住中间若干项，`middle` 是列表。

### 默认值会保存多久

```python
def record_bad(item, history=[]):
    history.append(item)
    return history

def record(item, history=None):
    if history is None:
        history = []
    history.append(item)
    return history

assert record_bad("A") == ["A"]
assert record_bad("B") == ["A", "B"]
assert record("A") == ["A"]
assert record("B") == ["B"]

shared = []
assert record("C", shared) is shared
assert shared == ["C"]
```

`def` 执行时就会计算默认表达式，第一次调用之后这个默认列表仍由函数对象引用。改成 `None` 后，只有调用方没提供列表时才新建。若写成 `history = history or []`，调用方传来的空列表也会被替换，最后两个断言就会失败。

调用函数时，形参获得指向实参对象的局部绑定。`history.append(...)` 能改变外部看到的列表，函数内写 `history = []` 只改变当前名称的指向。这与上一节的引用图是同一条规则。可查[特殊形参和默认参数](https://docs.python.org/zh-cn/3/tutorial/controlflow.html)。

## 对象与方法

### 同一段方法代码如何服务不同实例

```python
class User:
    count = 0

    def __init__(self, name):
        if not self.is_valid_name(name):
            raise ValueError("名字不能为空")
        self.name = name.strip()
        self.history = []
        User.count += 1

    def show_name(self):
        return self.name

    @classmethod
    def from_row(cls, row):
        return cls(row["name"])

    @staticmethod
    def is_valid_name(name):
        return isinstance(name, str) and bool(name.strip())

    def __str__(self):
        return self.name

    def __len__(self):
        return len(self.history)

u = User("Tom")
v = User.from_row({"name": "Li"})
u.history.append("你好")
assert u.show_name() == User.show_name(u) == "Tom"
assert str(v) == "Li"
assert len(u) == 1 and len(v) == 0
assert User.count == 2
```

`u` 和 `v` 各自保存 `name` 与 `history`。方法定义保存在类上。读取 `u.show_name` 得到绑定方法，其中带着实例 `u`，所以调用时不用再传一次 `self`。如果把 `history = []` 写进类体，实例默认会找到同一份列表，两位用户的对话就可能混在一起。

| 方法 | 自动得到什么 | 适合做什么 |
| --- | --- | --- |
| 实例方法 | 当前实例 `self` | 访问该用户的名字和历史 |
| `@classmethod` | 调用它的类 `cls` | 通过另一个入口创建对象，子类可以沿用 |
| `@staticmethod` | 不自动传实例或类 | 组织与类有关的纯函数 |

类方法和静态方法也能通过实例调用。用类名调用会把“这里不依赖特定用户”表达得更清楚。示例中的 `count` 统计累计成功初始化次数，销毁实例不会让它自动减一。

### 魔法方法把对象接入语言协议

| 表达式 | 相关方法 | 什么时候需要留意 |
| --- | --- | --- |
| `str(u)`、`print(u)` | `__str__` | 面向阅读者输出摘要，避免把完整用户数据写进日志 |
| `len(u)` | `__len__` | 要返回非负整数。没有 `__bool__` 时，长度为 0 还会让对象的真值为假 |
| `a < b`、`a > b`、`a == b` | `__lt__`、`__gt__`、`__eq__` | 自定义比较遇到不支持的类型，可返回 `NotImplemented` 让解释器继续尝试 |
| `u.missing` | `__getattr__` | 常规属性查找失败后才会调用，未知属性应抛出 `AttributeError` |
| `tool("abc")` | `__call__` | 让带配置的实例可以像函数一样被调用 |

上例里 `bool(v)` 为假，因此检查“有没有查到用户”时更适合写 `v is not None`。这和 `ms = 0` 被误筛是同一种错误。

### 让不同工具共享调用方式

```python
from abc import ABC, abstractmethod

class Tool(ABC):
    @abstractmethod
    def run(self, text: str) -> str:
        ...

    def __call__(self, text: str) -> str:
        return self.run(text.strip())

class Preview(Tool):
    def __init__(self, limit: int):
        self.limit = limit

    def run(self, text: str) -> str:
        return text[:self.limit]

tools = {"preview": Preview(3)}
assert tools["preview"]("  abcdef ") == "abc"
```

`Tool` 集中处理输入清理，`Preview` 决定如何处理清理后的文本。缺少抽象方法实现的子类无法实例化。若只需把若干函数按名称分发，直接用字典就够了。遇到实例配置、共享流程、明确的实现约束时，再选择类。参见 [Python 类与作用域](https://docs.python.org/zh-cn/3/tutorial/classes.html)。

## 作用域与闭包

### 函数名和函数调用差一个括号

```python
def beauty(char, n):
    border = char * n

    def show_msg(msg):
        return border + msg + border

    return show_msg

show = beauty("*", 3)
assert callable(show)
assert show("完成") == "***完成***"
assert show.__code__.co_freevars == ("border",)
assert show.__closure__[0].cell_contents == "***"
```

这就是 `f = outer()` 的关键。外层函数先执行，`return show_msg` 把内层函数交给调用方。稍后执行 `show("完成")`，才计算拼接表达式。若写 `return show_msg("完成")`，`show` 得到的就是一段字符串，再调用会抛出 `TypeError`。

普通函数内读一个名字时，可以按 **LEGB** 理解查找顺序。以 `show_msg` 为例，`msg` 在本次调用的局部作用域 L，`border` 在外层函数作用域 E，模块里定义的名字属于 G，`len`、`print` 等内置名来自 B。若函数体给某个名字赋值，通常整段函数都会把它当作局部名字。于是 `count = count + 1` 可能还没赋值就先读到了局部的 `count`，触发 `UnboundLocalError`。

闭包让函数保留对外层绑定的访问。例子中可以通过 `__closure__` 检查捕获的单元。函数只要还被引用，单元里的对象也可能继续存活。返回内层函数是一种保留方式，直接注册到外部工具表也能做到这一点。

### 两个闭包到底共享什么

```python
def make_counter():
    count = 0
    calls = []

    def hit(name):
        nonlocal count
        count += 1
        calls.append(name)
        return count

    def report():
        return count, tuple(calls)

    return hit, report

hit_a, report_a = make_counter()
hit_b, report_b = make_counter()
assert hit_a("search") == 1
assert hit_a("read") == 2
assert report_a() == (2, ("search", "read"))
assert report_b() == (0, ())
```

同一次 `make_counter()` 返回的两条函数共享 `count` 和 `calls`。下一次调用重新创建这两个局部绑定。`count += 1` 会重新绑定外层名字，需写 `nonlocal count`。`calls.append(...)` 只修改列表内容，无需重新绑定。若把 `calls` 改成由外部传入，两次调用传入同一个列表，两个计数器仍会共享那份列表。

还有一种常见的共享。`handlers = [lambda: i for i in range(3)]` 中，函数被调用时才读 `i`，最后三个函数都返回 2。写成 `lambda i=i: i` 会在每次创建函数时把当前值放到默认参数中。若捕获的是可变对象，保存的依然是对该对象的引用。

## 装饰器与工具注册

### 为什么直接调用有日志，工具表调用却没有

```python
from functools import wraps

registry = {}
events = []

def register(func):
    registry[func.__name__] = func
    return func

def logged(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        events.append(func.__name__)
        return func(*args, **kwargs)
    return wrapper

@register
@logged
def search(query, *, limit=2):
    return query[:limit]

assert events == []
assert registry["search"]("abc", limit=1) == "a"
assert events == ["search"]
assert registry["search"] is search
```

读到定义时，Python 会把两个装饰器由下而上应用到函数上。这里近似等于 `search = register(logged(search))`。`logged` 返回包装函数，`register` 保存这层包装，真正执行工具时才记日志。`@wraps(func)` 保留原函数的名称和文档等元数据，否则按名称注册时可能多个工具都叫 `wrapper`。

交换顺序，得到 `search = logged(register(search))`。此时注册表已经拿到了原函数，之后再包的一层只影响名字 `search`。通过字典调工具会绕过日志。遇到“函数能跑，装饰器没生效”，检查二者是否指向同一个可调用对象。

```mermaid
flowchart TD
    A["定义时 · 原函数"] --> B["logged 创建 wrapper"]
    B --> C["register 把 wrapper 存入字典"]
    C --> D["调用时 · 按名称查表"]
    D --> E["记录函数名"]
    E --> F["调用原函数并传回结果"]
```

`*args` 和 `**kwargs` 负责透传两种参数，`return` 负责透传结果。若省去 `return`，副作用仍然发生，但调用者收到 `None`。对异步函数计时，要在异步包装器里等待原协程完成，否则可能只量到创建协程对象的开销。

### 带配置的装饰器

```python
from functools import wraps

class Limit:
    def __init__(self, n):
        self.n = n

    def __call__(self, func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)[:self.n]
        return wrapper

@Limit(2)
def top_hits():
    return ["A", "B", "C"]

assert top_hits() == ["A", "B"]
```

`Limit(2)` 先构造实例，Python 再用实例的 `__call__` 处理函数。这里展示了**用类的实例装饰函数**。另一个常见说法“类装饰器”也可能指被装饰的对象本身是类。读代码时先找 `@` 下面究竟是 `def` 还是 `class`。可查 [functools.wraps](https://docs.python.org/zh-cn/3/library/functools.html#functools.wraps)。

## 类型注解

### 从参数类型读出调用契约

```python
from collections.abc import Callable, Iterable

Handler = Callable[[str], str]
registry: dict[str, Handler] = {"lower": str.lower}

def lookup(name: str) -> Handler | None:
    return registry.get(name)

def batch(texts: Iterable[str], handler: Handler) -> list[str]:
    return [handler(text) for text in texts]

tool = lookup("lower")
if tool is not None:
    assert batch(("AI", "Agent"), tool) == ["ai", "agent"]
assert lookup("unknown") is None
```

- 变量注解 `dict[str, Handler]` 说明每个名字应映射到一个接收字符串、返回字符串的函数。
- `Handler | None` 明确了查找失败。先判断返回值，后面才可以调用它。允许 `None` 和能省略参数是两件事，后者还要看有没有默认值。
- `batch` 只遍历一次输入，所以用 `Iterable[str]` 接受列表、元组或生成器。若内部还要调用 `len` 或取下标，契约就要收紧。
- 注解给编辑器、静态检查器和运行时框架提供信息。只写 `limit: int`，普通函数不会自动把 `"3"` 变成整数，也不会自动拒绝负数。

### Annotated 的附加信息是谁在用

```python
from typing import Annotated, get_args, get_type_hints

def request(limit: Annotated[int, "结果条数", "正整数"]) -> int:
    if type(limit) is not int or limit < 1:
        raise ValueError("limit 必须是正整数")
    return limit

assert get_type_hints(request)["limit"] is int
info = get_type_hints(request, include_extras=True)["limit"]
assert get_args(info) == (int, "结果条数", "正整数")
assert request(3) == 3
```

去掉中间的 `if`，即使附加信息写着“正整数”，传入负数也不会由注解自动拦截。`include_extras=True` 才让示例中的读取者保留额外信息。只对可信代码解析注解。

在 LangGraph 的状态定义里，读到 `messages: Annotated[list, add_messages]` 可以分成两层。基础类型是列表，额外放了一个可调用对象。状态管理框架读取声明时，可以把它用作合并函数。例如旧状态有用户问题，新状态只返回回答，直接给字段赋值会把旧列表替换掉。若读取者调用合并函数，就能保留旧问题，还可按消息 ID 决定追加或更新。**决定合并结果的是读取者调用的函数。** 单看 `Annotated` 无法推断两个列表一定相加。

[Python 类型注解文档](https://docs.python.org/zh-cn/3/library/typing.html#typing.Annotated)给出了元数据的读取方式。

## 异常处理

### 调用栈如何传递错误

```python
class InvalidLimit(ValueError):
    pass

def parse_limit(text):
    try:
        limit = int(text)
    except ValueError as exc:
        raise InvalidLimit("条数应写成整数") from exc
    if not 1 <= limit <= 10:
        raise InvalidLimit("条数应在 1 到 10 之间")
    return limit

def handle(text):
    try:
        limit = parse_limit(text)
    except InvalidLimit as exc:
        return {"ok": False, "reason": str(exc)}
    else:
        return {"ok": True, "limit": limit}

assert handle("3") == {"ok": True, "limit": 3}
assert handle("0")["reason"] == "条数应在 1 到 10 之间"
assert handle("x")["reason"] == "条数应写成整数"
```

`handle("x")` 调用 `parse_limit`，底层 `int` 抛出 `ValueError`。解析函数把它转换成业务能读懂的 `InvalidLimit`，用 `from exc` 保留原始原因。上层知道如何向调用者解释输入错误，就在这一层接住。若程序误传了列表，`int([])` 产生 `TypeError`，它会继续向上抛，提醒开发者查看调用代码。

| 语句 | 职责 | 典型误用 |
| --- | --- | --- |
| `try` | 只包住预期可能失败的动作 | 把解析、保存和响应全部放入，分不清谁失败 |
| `except` | 捕获能恢复或能解释的错误 | 把 `except Exception` 放在最前面，遮住更具体的分支 |
| `else` | 仅在 `try` 正常走完后执行 | 把成功后的新错误也当成解析错误处理 |
| `finally` | 退出时清理资源，包括异常传播或返回时 | 在里面写 `return`，可能覆盖前一个返回值或压掉错误 |

语法错误常在代码被解析时就暴露。同一份脚本中写坏的 `def` 不能靠下面的 `try` 补救。运行过程中，找不到文件、键不存在、网络超时又各有不同应对。需要补上下文后继续抛出原异常时，在 `except` 内直接 `raise`。不要对参数错误反复重试，涉及写操作的超时还要先判断服务端是否已经执行。[异常处理与异常链](https://docs.python.org/zh-cn/3/tutorial/errors.html)

## 模块与环境

### 导入为什么会触发一次执行

模块第一次被导入时，解释器会执行其顶层代码，之后通常按模块名从缓存中取得同一个模块。把命令行入口放在保护条件下，其他文件就能安全地导入函数而不会自动开始读日志或请求模型。

```python
def parse(line):
    return line.strip().split(maxsplit=1)

def main():
    assert parse("INFO ready\n") == ["INFO", "ready"]

if __name__ == "__main__":
    main()
```

保存为 `log_reader.py` 并直接运行时，`__name__` 为 `"__main__"`。其他文件执行 `from log_reader import parse` 时，定义会被加载，`main()` 不会自动运行。不要把自己的脚本命名为 `json.py` 或 `asyncio.py`，否则可能优先导入同名的本地文件。

### 安装成功，运行时却说找不到包

先确认运行代码的解释器，再看 pip 对应哪个环境。以下命令适用于 macOS 和 Linux 的常用 shell。在新的练习目录里操作，已存在的项目优先沿用本来的环境管理方式。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -c "import sys; print(sys.executable); print(sys.prefix != sys.base_prefix)"
python -m pip --version
python -m pip list
python -m pip check
deactivate
```

第二个打印值在常规 venv 里应为 `True`。激活脚本主要调整当前 shell 的搜索路径，也可以直接运行 `.venv/bin/python`。虚拟环境复用基础解释器的标准库，默认隔离全局安装的第三方包。命令行和 Notebook 各打印一次 `sys.executable`，通常很快能发现安装环境与内核不一致。

在有可信依赖清单的项目里，用 `python -m pip install -r requirements.txt` 安装，用 `python -m pip show 包名` 查安装位置。`pip list` 描述当前环境，`pip check` 检查已装依赖的兼容性，两者都无法证明业务代码可运行。虚拟环境目录留在本机，版本管理里保存项目的依赖声明。详见 [venv](https://docs.python.org/zh-cn/3/library/venv.html)。

## 文件与目录

### 一行空白、一条空字符串、文件结尾有什么区别

```python
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as tmp:
    folder = Path(tmp) / "runs"
    folder.mkdir()
    log = folder / "demo.log"
    log.write_text("开始\n\n结束", encoding="utf-8")

    with log.open("r", encoding="utf-8") as f:
        assert f.read(1) == "开"
        assert f.readline() == "始\n"
        assert f.readline() == "\n"
        assert f.readlines() == ["结束"]
        assert f.readline() == ""
    assert f.closed

    with log.open("a", encoding="utf-8") as f:
        f.write("\n归档\n")
    assert [p.name for p in folder.glob("*.log")] == ["demo.log"]
    assert log.read_text(encoding="utf-8").splitlines()[-1] == "归档"
```

所有读取方法都从**当前读取位置**继续。`read(1)` 在这个文本文件里读一个字符，`readline()` 读到换行或结尾，`readlines()` 收集剩余的行。空白行是 `"\n"`，到达结尾再读才是空字符串。若先 `strip()` 再判断是否读到结尾，就可能在第一条空白行中断。

`with` 进入时获取资源，退出时执行清理，即使处理中出错也会尝试关闭文件。`TemporaryDirectory` 在外层退出时清理练习目录，因此这个示例不改动现有日志。真实项目处理大文件时，直接 `for line in f`，避免同时构造全部行的列表。

| 模式 | 打开时的效果 | 适用场景 |
| --- | --- | --- |
| `r` | 已存在的文件从头读，缺失会报错 | 分析原始日志 |
| `x` | 仅创建新文件，已存在会报错 | 保存不可覆盖的实验结果 |
| `w` | 创建文件，或在打开时截断已有内容 | 明确允许重建的输出 |
| `a` | 写入位置在末尾，缺失时创建 | 追加记录，要自己处理行尾 |
| `rb` | 读取原始字节 | 图片、权重或还没解码的输入 |

路径对象的 `/` 组合父目录与文件名。`path.parent` 取父目录，`path.name` 取文件名，`path.is_file()` 检查是否为文件。`Path.cwd()` 反映进程的工作目录，和脚本所在目录可能不同。将目录作为参数传入函数更便于测试。可对照 [文件读写](https://docs.python.org/zh-cn/3/tutorial/inputoutput.html) 与 [pathlib](https://docs.python.org/zh-cn/3/library/pathlib.html)。

## 迭代器与生成器

### 到底是谁记住读到第几项

```python
data = ["A", "B", "C"]
left = iter(data)
right = iter(data)
assert left is not right
assert iter(left) is left
assert next(left) == "A"
assert next(left) == "B"
assert next(right) == "A"
assert list(left) == ["C"]
assert next(left, None) is None
assert list(left) == []
assert list(data) == ["A", "B", "C"]
```

列表提供数据。每次 `iter(data)` 都会创建一个带独立进度的列表迭代器。对这个迭代器再执行 `iter(left)`，得到它自己。`next(left)` 请求下一项，耗尽后抛出 `StopIteration`，给 `next` 第二个参数则改为返回那个默认值。

`for item in data` 会先取迭代器，接下来反复取下一项，直到耗尽。对同一个耗尽的迭代器再执行一次 `for`，循环体一次也不会运行。统计脚本若先执行 `sum(1 for _ in rows)`，之后又尝试遍历一次 `rows` 做明细，就要先看 `rows` 到底是哪种对象。

### yield 在哪一刻停下

```python
trace = []

def chunks():
    trace.append("进入")
    yield "我"
    trace.append("恢复")
    yield "懂了"
    trace.append("结束")

stream = chunks()
assert trace == []
assert next(stream) == "我"
assert trace == ["进入"]
assert next(stream) == "懂了"
assert trace == ["进入", "恢复"]
assert next(stream, None) is None
assert trace == ["进入", "恢复", "结束"]
```

```mermaid
sequenceDiagram
    participant C as 调用方
    participant G as 生成器
    C->>G: 第一次 next
    G-->>C: 交出「我」，暂停
    C->>G: 第二次 next
    G-->>C: 从暂停处继续，交出「懂了」
    C->>G: 第三次 next
    G-->>C: 运行尾部代码，迭代结束
```

生成器函数调用后返回生成器对象，第一次拉取时才进入函数体。每次 `yield` 都保留局部变量和执行位置。最后一个值交出之后，函数末尾的清理逻辑还不一定执行过。若调用方提前停止，资源最好由调用方外层的 `with` 清楚地管理。

另一种写法是生成器表达式 `squares = (x * x for x in range(5))`。只需求和可以直接 `sum(squares)`，中间不用保留五个平方值。若输入早已是装着全部数据的大列表，换成生成器也不会释放原列表。若下游再执行 `list(squares)`，所有结果又会一次性进入内存。

## 异步函数与并发

### 从调用到完成，中间发生了什么

假设要查两个互不依赖的数据源，资料库要等 80 毫秒，日志库要等 30 毫秒。服务端工作时，当前 Python 线程能做什么？关键看等待期间，其他任务有没有机会继续运行。

| 写法 | 当前拿到什么 | 下一步 |
| --- | --- | --- |
| 调用普通函数 `read()` | 函数执行后的返回值 | 同步调用期间，当前线程要等它返回 |
| 调用不含 `yield` 的 `async def read()` | 协程对象 | 用 `await` 等它，或交给事件循环调度 |
| `asyncio.create_task(read())` | 已安排运行的 Task | 保留任务引用，稍后取结果或处理异常 |
| `await task` | 成功时拿到返回值 | 失败时异常传回这里。等待未完成的任务时可以让出执行权 |
| `asyncio.run(main())` | 顶层协程完成后的结果 | 适合普通脚本入口。已有事件循环的 Notebook 通常直接 `await main()` |

生成器靠调用方主动拉取，协程可以在等结果时暂停，事件循环负责安排能继续运行的任务。`await` 的对象如果已经完成，当前协程可能立即继续执行。只是在函数名之前加上 `async`，也不会使其中的同步文件读取自动让出线程。

### 两次 await 为什么仍然是串行

```python
import asyncio
from time import perf_counter

async def query(name, delay, trace):
    trace.append("开始 " + name)
    await asyncio.sleep(delay)
    trace.append("完成 " + name)
    return name

async def main():
    trace = []
    start = perf_counter()
    a = await query("资料", 0.08, trace)
    b = await query("日志", 0.03, trace)
    print("依次等待", round(perf_counter() - start, 3), trace)
    assert trace == ["开始 资料", "完成 资料", "开始 日志", "完成 日志"]

    trace.clear()
    start = perf_counter()
    result = await asyncio.gather(
        query("资料", 0.08, trace),
        query("日志", 0.03, trace),
    )
    print("并发等待", round(perf_counter() - start, 3), trace)
    assert result == [a, b] == ["资料", "日志"]

asyncio.run(main())
```

```text
理想时间      0 ms       30 ms                80 ms       110 ms
依次等待      |------------ 资料等待 ------------|--- 日志等 ---|
并发等待      |------------ 资料等待 ------------|
              |--- 日志等 ---|
```

第一段等 A 返回之后才创建 B。第二段 `gather` 会将传入的协程安排成任务，两个等待区间能够重叠。即便日志先完成，返回列表仍按**传入顺序**排列。这里用 `asyncio.sleep` 模拟 I/O，约 110 和 80 毫秒是忽略调度开销的估计，判断代码是否正确要看事件顺序和结果，不能只看跑分。

单独使用 `create_task` 也能达到同样的安排。先各创建一个任务，之后再分别 `await` 它们。若刚创建第一个就等它结束，第二个还没有创建，依然串行。若第二步需要第一步返回的订单号，则本来就该按依赖顺序执行。

### create_task 与直接 await 差在哪一步

下面的资料查询要等日志查询发出通知才会结束。如果先直接 `await query_docs()`，这个例子会一直等待，无法执行到 `read_log()`。先把两项工作都交给事件循环，即使按“先资料，后日志”的顺序取结果，也能顺利完成。

```python
import asyncio

async def main():
    ready = asyncio.Event()
    steps = []

    async def query_docs():
        await ready.wait()
        steps.append("资料收到通知")
        return "docs"

    async def read_log():
        steps.append("日志发出通知")
        ready.set()
        return "logs"

    docs = asyncio.create_task(query_docs())
    logs = asyncio.create_task(read_log())
    first = await docs
    second = await logs
    assert (first, second) == ("docs", "logs")
    assert steps == ["日志发出通知", "资料收到通知"]

asyncio.run(main())
```

两个 Task 由调用方保留引用并负责等待。`ready` 只传递“条件已经成立”这个信号，结果仍从各自的任务取回。这里把顺序依赖写成条件，避免靠猜测哪一边先完成来安排延时。

### 如何防止一口气发出几百个请求

```python
import asyncio

async def main():
    gate = asyncio.Semaphore(2)
    active = 0
    peak = 0

    async def run_one(i):
        nonlocal active, peak
        async with gate:
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0.01)
                return i * 10
            finally:
                active -= 1

    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(run_one(i)) for i in range(5)]
    assert [task.result() for task in tasks] == [0, 10, 20, 30, 40]
    assert peak == 2 and active == 0

asyncio.run(main())
```

一共安排了 5 个任务，只有进入 `gate` 的任务才算占用外部资源。两个许可都被占用时，其余任务等待。`finally` 在结束或取消时归还计数，`async with gate` 负责释放许可。若有百万条输入，这种写法仍然会创建百万个 Task，需要改用有界队列和固定数量的消费者。限制同时执行的请求数与限制每秒请求数也需要分别设计。

### 任意一个工具失败，其他工具怎么办

- **一起成功才有用。** `TaskGroup` 中一个子任务出现普通未处理异常时，组会取消其余未结束的任务，等它们退出，再以异常组报告失败。适合一次完整计算中的相关子任务。
- **允许部分结果。** `gather` 默认会把首个异常传给等待方，其他已安排的任务通常仍可继续。`return_exceptions=True` 时，结果列表中可能直接包含异常对象，应逐项辨别。另一种做法是让每个任务只捕获预期的可恢复异常并返回清晰的失败记录。
- **到期必须收尾。** 取消是协作式的。让任务在 `finally` 内释放资源，不要吞掉 `CancelledError`。本地停止等待也不能证明远端取消了已经收到的操作。

```python
import asyncio

async def main():
    events = []
    never_set = asyncio.Event()
    try:
        async with asyncio.timeout(0.01):
            try:
                await never_set.wait()
            finally:
                events.append("释放资源")
    except TimeoutError:
        events.append("调用方收到超时")
    assert events == ["释放资源", "调用方收到超时"]

asyncio.run(main())
```

超时上下文在内部取消正在等待的任务，离开上下文时把由它触发的取消转换成 `TimeoutError`。所以在 `async with` 外部捕获它。若内部调用 `time.sleep` 长时间阻塞事件循环，超时信号本身也可能延后。同步阻塞 I/O 可以考虑 `await asyncio.to_thread(...)`。大段纯 Python 计算要另评估多进程或底层数值库，增加 `await` 的数量不会减少计算量。

### 异步流式输出如何消费

```python
import asyncio

async def tokens():
    for part in ["天", "气", "好"]:
        await asyncio.sleep(0)
        yield part

async def main():
    parts = []
    async for part in tokens():
        parts.append(part)
        print(part, end="", flush=True)
    print()
    assert "".join(parts) == "天气好"

asyncio.run(main())
```

这里的 `async def` 含有 `yield`，调用后拿到异步生成器，要用 `async for` 获取各段。真实模型流的每段可能是若干字符，也可能是工具调用参数的一部分。只有协议表明该段结构已完整时，才能按完整对象处理。例子中收集了全部分片供最后校验，若只需转发，可以不保留 `parts`。

可查 [asyncio 协程与任务](https://docs.python.org/zh-cn/3/library/asyncio-task.html)，重点关注任务组、取消与等待超时三部分。

## 综合实验

### 从一批 JSON Lines 日志计算每种工具的失败率

每一行代表一次工具尝试，字段 `tool` 是非空字符串，`ok` 必须是真正的布尔值。坏行保留行号，不计入任何工具的分母。实验故意混入了一条损坏的 JSON 和一条把布尔值写成字符串的记录。

```python
import json
from collections import Counter
from io import StringIO

def parse_events(lines, bad_lines):
    for lineno, line in enumerate(lines, start=1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            bad_lines.append((lineno, "JSON 格式"))
            continue
        if not isinstance(row, dict):
            bad_lines.append((lineno, "缺少对象"))
            continue
        name, ok = row.get("tool"), row.get("ok")
        if not isinstance(name, str) or not name.strip() or type(ok) is not bool:
            bad_lines.append((lineno, "字段类型或取值"))
            continue
        yield name.strip(), ok

def summarize(lines):
    counts = Counter()
    failures = Counter()
    bad = []
    for name, ok in parse_events(lines, bad):
        counts[name] += 1
        if not ok:
            failures[name] += 1
    return {
        name: (failures[name], total, failures[name] / total)
        for name, total in counts.items()
    }, bad

log = StringIO(
    '{"tool":"search","ok":true}\n'
    '{"tool":"read","ok":true}\n'
    'broken\n'
    '{"tool":"search","ok":false}\n'
    '{"tool":"read","ok":"false"}\n'
)
stats, bad = summarize(log)
assert stats == {"search": (1, 2, 0.5), "read": (0, 1, 0.0)}
assert bad == [(3, "JSON 格式"), (5, "字段类型或取值")]
assert summarize([]) == ({}, [])
```

按事件追一下计数变化。

| 行号 | 读取结果 | 累积计数 |
| --- | --- | --- |
| 1 | search 成功 | search 失败 0 / 总数 1 |
| 2 | read 成功 | read 失败 0 / 总数 1 |
| 3 | 无法解析 | 坏行 1 条，两组计数不变 |
| 4 | search 失败 | search 失败 1 / 总数 2 |
| 5 | `"false"` 是字符串 | 坏行 2 条，read 仍然只有 1 次有效调用 |

`StringIO` 在内存里提供文件式接口。换成真实日志时，把 `with open(...) as f` 得到的 `f` 交给 `summarize` 即可。解析器每次产出一条有效记录，统计函数无需知道文件大小。[Counter](https://docs.python.org/zh-cn/3/library/collections.html#collections.Counter) 读取不存在的键会返回 0，正好覆盖“某工具没有失败”的情况。

设总输入字节数为 $B$，不同工具数为 $K$，坏行数为 $E$，最长一行长度为 $L$。对这里的短字段、扁平记录，平均处理时间随 $B$ 线性增长。真实文件流的额外空间包括 $K$ 组计数、$E$ 条诊断和当前一行。若输入可能持续损坏，给坏行样本设上限，并单独记录坏行总数。

### 合上笔记后做三处修改

1. **一次用户请求重试了三次，统计出来几次？** 当前统计四次尝试。要算最终请求的失败率，需要请求 ID、尝试顺序和最终状态。只靠现有两个字段无法还原。
2. **如果解析器直接传回 `row.get("ok")`，移除布尔类型校验会怎样？** 缺失字段会被算作失败，字符串 `"false"` 反而会被当成成功。保留第 5 行作回归测试。
3. **把同步文件替换成网络流时，哪里需要变化？** 网络层先拼出完整的行，再交给同一套单行解析规则。异步分片不保证恰好落在换行或 UTF-8 字符边界上。统计过程只要收到合法的 `(name, ok)` 就能继续。


