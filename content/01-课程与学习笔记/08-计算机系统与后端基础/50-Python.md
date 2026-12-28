
# 函数

## 限制传参方式



```Python
#限制传参方式：/前面只能用位置参数，*后面只能用关键字参数，同时出现时/必须在*前面
def greeting(name,/,gender,*,age,height):
    print(f'{name},{gender},{age},{height}')
```

## 可变参数


```Python
#可变位置参数：定义函数时，在形参名前加*，可以接受任意数量的位置参数，并打包成一个元组
#可变关键字参数：定义函数时，在形参名前加**，可以接受任意数量的关键字参数，并打包成一个字典
#可变位置参数和可变关键字参数也能与其他类型的参数一起使用

def test1(*args,**kwargs):
    print(args)
    print(kwargs)

test1(18,19,name=18)
```

# 数据类型

共五个数据类型
列表、元组、字符串、集合、字典

![[2812e12f-3e95-4a57-9a97-a7ab3b287a8e.png]]
![[aabc316a-1d74-4dea-aa68-a8ae9d5b5cef.png]]
# 面向对象

python中常用的三种方法
- 实例方法：第一个参数为self
- 类方法：第一个参数是cls，用@classmethod
- 静态方法：没有self和cls，用@staticmethod
-
![[Pasted image 20260420154536.png]]

```Python
class User:
    count = 0

    def __init__(self, name):
        self.name = name
        User.count += 1
        
    # 实例方法
    def show_name(self):
        return self.name

    # 类方法
    @classmethod
    def get_count(cls):
        return cls.count

    # 静态方法
    @staticmethod
    def is_valid_name(name):
        return isinstance(name, str) and len(name) > 0
        
```
调用方法
```Python
u = User("Tom")  
  
u.show_name() # 实例方法  
User.get_count() # 类方法  
User.is_valid_name("A") # 静态方法
#注意调用类方法和静态方法的时候要通过类去调用，尽量不要通过实例调用
```
## 魔法方法

![[Pasted image 20260424182522.png]]
## 内存分析
![[Pasted image 20260503180608.png]]

![[Pasted image 20260503181029.png]]

![[Pasted image 20260503181105.png]]


# 高阶函数
1.函数也是对象
2.函数可以动态添加属性
3.函数可以复制给变量
![[Pasted image 20260504170827.png]]

4.可变参数 vs 不可变参数
不可变参数
![[Pasted image 20260504171008.png]]
可变参数
![[Pasted image 20260504171330.png]]
int是不可变参数，地址是不能改变的

5.函数也可以作为参数
![[Pasted image 20260504171628.png]]

6.函数也可以作为返回值
![[Pasted image 20260504171806.png]]
## 多返回值-参数的打包与解包
一.函数的多返回值

## 常用函数
### 输入与输出

![[Pasted image 20260505215158.png]]

![[Pasted image 20260505215627.png]]
![[Pasted image 20260505215817.png]]
![[Pasted image 20260505215851.png]]

flush为False，此时会把输出放在缓冲区，不一定马上显示
如果为True的情况下会强制把输出内容刷新到终端或文件中

![[Pasted image 20260505220055.png]]

![[Pasted image 20260505220207.png]]

注意转移字符/r代表什么
### 类型转换

![[Pasted image 20260505220237.png]]
### 数学相关
![[Pasted image 20260505220317.png]]

这里的奇入偶舍指的是整数位

![[Pasted image 20260505220436.png]]

![[Pasted image 20260505220501.png]]


![[Pasted image 20260505220521.png]]

![[Pasted image 20260505220531.png]]

### 数据容器相关

![[Pasted image 20260505220553.png]]

![[Pasted image 20260505220657.png]]
### 类型判断与对象相关
![[Pasted image 20260505220742.png]]

### 逻辑判断相关
![[Pasted image 20260505220833.png]]

### 字符串辅助相关
![[Pasted image 20260505220844.png]]

## 浅拷贝与深拷贝
### 浅拷贝

![[Pasted image 20260505222421.png]]
![[Pasted image 20260505222906.png]]
### 深拷贝
![[Pasted image 20260505223430.png]]

![[Pasted image 20260505223501.png]]

![[Pasted image 20260505223623.png]]

## 四种作用域
![[Pasted image 20260505223851.png]]

![[Pasted image 20260505224535.png]]
![[Pasted image 20260505224802.png]]
![[Pasted image 20260505225020.png]]

![[Pasted image 20260505225035.png]]
![[Pasted image 20260505225208.png]]
![[Pasted image 20260505225226.png]]
![[Pasted image 20260505225242.png]]

## 闭包

闭包=内层函数+被内层函数所引用的外层变量
闭包产生的条件：
1、要有函数嵌套
2、在内层函数中要访问外层函数的变量
3、并且外层函数要返回内层函数，因为只有返回了内层函数，闭包才会活下来

前置知识一
1.每次调用函数时，python都会为函数创建一个新的局部作用域
2.函数执行完毕后，这个局部作用域会被销毁

前置知识二
1.在python中，内层函数可以访问外层函数作用域中的变量
2.访问外层函数变量无需使用nonlocal；但修改外层变量时需要使用nonlocal

```python
def outer():
	num=10
	def inner():
		print(num)
	return inner
	
# 不是把outer函数本身赋值给了f，而是调用了outer（），然后把outer的返回值赋值给了f
# 而outer（）里面返回的是return inner，所以f=outer()等价于f=inner
# 所以此时f和inner的地址相同
f=outer()


```
![[Pasted image 20260506132142.png]]

outer函数中，被inner所使用的变量，会被封存到闭包单元（cell）中
这些cell会组成一个__closure__元组，最终放到了inner函数上

注意点
1、调用n次外层函数，就会得到n个不同的闭包，并且这些闭包之前互不影响
2、内层函数中用到的外层变量是可变对象，对个闭包之间依然互不影响

闭包的优点
1、可以记住状态：不用全局变量，也不用写类，就能在多次调用之间保存数据
2、可以做‘配置过的函数’：先传一部分参数，把环境固定住，得到一个定制版函数
```python
def beauty(char,n):
	def show_msg();
		print(char*n+msg+char*n)
	return show_msg
	
show1=beauty('*',3)

```
3、可以实现简单的数据隐藏：外层变量对外不可见，只能通过内层函数访问
4、是装饰器等高级用法的基础

闭包的缺点：
1、理解成本较高
2、如果闭包里引用了很大的对象，又长期不释放，可能会增加内存占用
3、很多场景下，用类+实例属性会更清晰
![[Pasted image 20260506133751.png]]
## 装饰器

### 什么是python装饰器

假设你有一个普通函数：

```python
def hello():
    print("Hello World")
```

现在你希望在执行 `hello()` 之前，先打印一句 `"开始执行"`。

可以使用装饰器：

```python
def log(func):
    def wrapper():
        print("开始执行")
        return func()

    return wrapper


@log
def hello():
    print("Hello World")


hello()
```

输出：

```python
开始执行
Hello World
```

这里发生了什么？

`@log` 相当于：

```python
def hello():
    print("Hello World")

hello = log(hello)
```

也就是说，装饰器接收一个函数，并返回一个函数或其他对象，从而改变或扩展原函数的使用方式。

这是 Python 装饰器最基本的原理。
### 函数装饰器

函数装饰器
1、接收被装饰的函数，同时返回新函数（wrapper）
2、装饰漆吐出来的是wrapper函数，以后别人调用的也是wrapper函数
3、为了保证参数的兼容性，wrapper函数要通过 \*args 和 \*kwargs接收参数
4、wrapper函数中主要做的是；调用原函数、执行其他逻辑，但要记得将原函数的值return出去

装饰器：在不改变原函数的前提下，给函数统一加上：日志、计时、校验、缓存等功能


### 类装饰器

类装饰器
1、包含__call__方法的类，就是类装饰器
2、像调用函数一样，去调用类装饰器的实例对象，就会触发__call__方法的调用
3、call__方法通常接收一个函数作为参数，并且会返回一个新函数

## 类型注解

### 变量类型注解
### 函数类型注解

# 错误与异常

错误：代码本身有语法错误，解释器无法执行代码
异常：代码在语法中没有问题，但执行过程中出现了问题

开发中常见的错误
![[Pasted image 20260506151941.png]]
![[Pasted image 20260506151959.png]]
![[Pasted image 20260506152014.png]]
![[Pasted image 20260506152043.png]]
![[Pasted image 20260506152058.png]]
![[Pasted image 20260506152129.png]]
![[Pasted image 20260506152152.png]]

异常处理

![[Pasted image 20260506153012.png]]
![[Pasted image 20260506153214.png]]
这里的except太过宽泛，这样会捕获到所有的异常

![[Pasted image 20260506153441.png]]

![[Pasted image 20260506153738.png]]
![[Pasted image 20260506153809.png]]
应该放在最下面用来兜底

![[Pasted image 20260506154019.png]]
![[Pasted image 20260506154208.png]]

![[Pasted image 20260506154300.png]]
![[Pasted image 20260506154406.png]]



```python
except Exception as e:

```

![[Pasted image 20260506154535.png]]

![[Pasted image 20260506154708.png]]
![[Pasted image 20260506154744.png]]
![[Pasted image 20260506154858.png]]
## 手动抛出异常
## 异常传递机制
![[Pasted image 20260506160020.png]]
![[Pasted image 20260506160049.png]]
![[Pasted image 20260506160335.png]]

![[Pasted image 20260506160458.png]]
## 自定义异常类
![[Pasted image 20260506160701.png]]
![[Pasted image 20260507095043.png]]
![[aabc316a-1d74-4dea-aa68-a8ae9d5b5cef.png]]

![[Pasted image 20260420154536.png]]

![[Pasted image 20260424182522.png]]

![[Pasted image 20260503180608.png]]

![[Pasted image 20260503181029.png]]

![[Pasted image 20260503181105.png]]

![[Pasted image 20260504170827.png]]

![[Pasted image 20260504171008.png]]

![[Pasted image 20260504171330.png]]

![[Pasted image 20260504171628.png]]

![[Pasted image 20260504171806.png]]

![[Pasted image 20260505215121.png]]

![[Pasted image 20260505215158.png]]

![[Pasted image 20260505215627.png]]

![[Pasted image 20260505215817.png]]

![[Pasted image 20260505215851.png]]

![[Pasted image 20260505220055.png]]

![[Pasted image 20260505220207.png]]

![[Pasted image 20260505220237.png]]

![[Pasted image 20260505220317.png]]

![[Pasted image 20260505220436.png]]

![[Pasted image 20260505220501.png]]

![[Pasted image 20260505220521.png]]

![[Pasted image 20260505220531.png]]

![[Pasted image 20260505220553.png]]

![[Pasted image 20260505220657.png]]

![[Pasted image 20260505220742.png]]

![[Pasted image 20260505220833.png]]

![[Pasted image 20260505220844.png]]

![[Pasted image 20260505222421.png]]

![[Pasted image 20260505222906.png]]

![[Pasted image 20260505223430.png]]

![[Pasted image 20260505223501.png]]

![[Pasted image 20260505223623.png]]

![[Pasted image 20260505223851.png]]

![[Pasted image 20260505224535.png]]

![[Pasted image 20260505224802.png]]

![[Pasted image 20260505224908.png]]

![[Pasted image 20260505225020.png]]

![[Pasted image 20260505225035.png]]

![[Pasted image 20260505225208.png]]

![[Pasted image 20260505225226.png]]

![[Pasted image 20260505225242.png]]

![[Pasted image 20260506132142.png]]

![[Pasted image 20260506133751.png]]

![[Pasted image 20260506151941.png]]

![[Pasted image 20260506151959.png]]

![[Pasted image 20260506152014.png]]

![[Pasted image 20260506152043.png]]

![[Pasted image 20260506152058.png]]

![[Pasted image 20260506152129.png]]

![[Pasted image 20260506152152.png]]

![[Pasted image 20260506153012.png]]

![[Pasted image 20260506153214.png]]

![[Pasted image 20260506153441.png]]

![[Pasted image 20260506153738.png]]

![[Pasted image 20260506153809.png]]

![[Pasted image 20260506154019.png]]

![[Pasted image 20260506154208.png]]

![[Pasted image 20260506154300.png]]

![[Pasted image 20260506154350.png]]

![[Pasted image 20260506154406.png]]

![[Pasted image 20260506154535.png]]

![[Pasted image 20260506154708.png]]

![[Pasted image 20260506154744.png]]

![[Pasted image 20260506154858.png]]

![[Pasted image 20260506160020.png]]

![[Pasted image 20260506160049.png]]

![[Pasted image 20260506160335.png]]

![[Pasted image 20260506160458.png]]

![[Pasted image 20260506160701.png]]

# 模块
## 全局环境——虚拟环境
![[Pasted image 20260508153314.png]]
虚拟环境可以引用全局环境的标准库包
## 常见pip命令
![[Pasted image 20260508153910.png]]

# 文件操作

![[Pasted image 20260509155904.png]]

![[Pasted image 20260509160010.png]]

## 读取文件
![[Pasted image 20260509160628.png]]

## read方法说明
![[Pasted image 20260509161828.png]]
## readline方法

![[Pasted image 20260509162800.png]]

## readlines方法

![[Pasted image 20260509163229.png]]

## 关于with方法

![[Pasted image 20260509163649.png]]

![[Pasted image 20260509163750.png]]
![[Pasted image 20260509163852.png]]

![[Pasted image 20260509164815.png]]

![[Pasted image 20260509164910.png]]

## 写入文件

![[Pasted image 20260509170004.png]]

![[Pasted image 20260509170234.png]]
## 目录操作

多数是os操作，所以要引入import os
![[Pasted image 20260509171621.png]]

![[Pasted image 20260509171849.png]]
![[Pasted image 20260509172005.png]]
![[Pasted image 20260509172049.png]]

import shutil
![[Pasted image 20260509172125.png]]

# 迭代器与生成器

Python 里的**迭代器**和**生成器**，本质上都是为了解决一个问题：

> 不一次性把所有数据都放进内存，而是“用到一个，取一个”。

这对处理大数据、文件读取、训练数据加载都很重要。
## 可迭代对象

在python中，能被for循环遍历的东西，都叫做可迭代对象
比如列表、字符串、元组、字典、集合，都是可迭代对象。

可迭代对象的特点是
```python
iter(可迭代对象)

```
```python
lst = [1, 2, 3]

it = iter(lst)

print(next(it))  # 1
print(next(it))  # 2
print(next(it))  # 3
print(next(it))  # 报错 StopIteration
```
## 迭代器
迭代器就是可以被next()一次次取值的对象，有两个核心能力
```python
iter(obj)
iter(obj)
```
也就是说，一个迭代器通常满足：
```python
iter(it) is it
```
![[Pasted image 20260515152346.png]]
![[Pasted image 20260515152359.png]]
## 可迭代对象 vs 迭代器
![[Pasted image 20260515152536.png]]
## 生成器

![[Pasted image 20260515152634.png]]
### yield到底怎么理解
![[Pasted image 20260515152805.png]]
![[Pasted image 20260515152841.png]]
### 生成器的好处：省内存
![[Pasted image 20260515153131.png]]
### 生成器函数的例子
![[Pasted image 20260515153200.png]]

### 生成器表达式
![[Pasted image 20260515153508.png]]
![[Pasted image 20260515153525.png]]
### 生成器的两种写法
![[Pasted image 20260515153819.png]]

# 异步函数

可以。Python 中的**异步函数（asynchronous function）**，你后面学 Agent、AutoGen、网络请求、并发调用多个 LLM/工具时会频繁遇到。你之前代码里出现过：

```python
asyncio.run(run_software_development_team())
```

这里的 `asyncio.run()` 就是在启动一个异步程序。

先抓住一句话：

> **异步的核心目的：当程序正在“等待”某件事情时，不要傻等，而是先去干别的事情。**

---

## 1. 先看普通同步函数

比如：

```python
import time

def task():
    print("开始")
    time.sleep(3)
    print("结束")

task()
```

执行过程：

```
开始
↓
等待 3 秒
↓
结束
```

这里：

```
time.sleep(3)
```

会把当前线程**堵住 3 秒**。

也就是说，这 3 秒程序基本什么都不能做。

这叫：

> **同步（synchronous）阻塞执行**

---

## 2. 什么是异步函数

Python 使用：

```python
async def
```

定义异步函数。

例如：

```python
import asyncio

async def task():
    print("开始")
    await asyncio.sleep(3)
    print("结束")

asyncio.run(task())
```

注意两个关键词：

```
async
await
```

这是 Python 异步编程最核心的两个关键字。

---

## 3. `async def` 是什么意思？

普通函数：

```python
def hello():
    print("hello")
```

异步函数：

```python
async def hello():
    print("hello")
```

`async def` 的含义可以暂时理解成：

> 这个函数里面可能会发生等待，并且在等待期间允许程序去执行其他任务。

更加准确地说：

```python
async def
```

定义的是一个：

> **协程函数（coroutine function）**

调用它以后产生的是：

> **协程对象（coroutine object）**

例如：

```python
async def hello():
    print("hello")

result = hello()

print(result)
```

你可能会看到类似：

```
<coroutine object hello at 0x...>
```

而不是：

```
hello
```

因为：

```
hello()
```

并没有立即真正执行函数。

它只是创建了一个**协程对象**。

---

## 4. 那怎么真正运行它？

最简单的方法：

```
asyncio.run()
```

例如：

```python
import asyncio

async def hello():
    print("hello")

asyncio.run(hello())
```

可以理解成：

```python
asyncio.run()
    ↓
创建事件循环
    ↓
运行 hello()
    ↓
等待 hello() 完成
    ↓
关闭事件循环
```

这里又出现了一个非常重要的概念：

> **Event Loop（事件循环）**

后面再详细解释。

---

## 5. `await` 又是什么意思？

看：

```python
async def task():
    print("开始")

    await asyncio.sleep(3)

    print("结束")
```

这里：

```
await
```

大致可以理解成：

> “这个操作需要等，我先暂停这个协程；如果还有其他任务，就让事件循环先运行其他任务。等这个操作完成以后，再回来继续执行。”

所以：

```python
await asyncio.sleep(3)
```

不是单纯地：

> 卡住程序 3 秒。

而是：

> 当前 task 暂停 3 秒，但其他异步任务仍然可以运行。

这个差别就是异步编程的核心。

---

## 6. 最关键的例子：同步 vs 异步

假设现在有三个任务：

```
任务 A：等待 3 秒
任务 B：等待 2 秒
任务 C：等待 1 秒
```

### 同步版本

```python
import time

def task(name, seconds):
    print(f"{name} 开始")
    time.sleep(seconds)
    print(f"{name} 完成")

task("A", 3)
task("B", 2)
task("C", 1)
```

执行顺序：

```
A 开始
等待 3 秒
A 完成

B 开始
等待 2 秒
B 完成

C 开始
等待 1 秒
C 完成
```

总时间大概：

```
3 + 2 + 1 = 6 秒
```

---

## 7. 改成异步

```
import asyncio

async def task(name, seconds):
    print(f"{name} 开始")

    await asyncio.sleep(seconds)

    print(f"{name} 完成")


async def main():

    await asyncio.gather(
        task("A", 3),
        task("B", 2),
        task("C", 1)
    )


asyncio.run(main())
```

执行效果类似：

```
A 开始
B 开始
C 开始

C 完成
B 完成
A 完成
```

总时间：

```
≈ 3 秒
```

而不是：

```
6 秒
```

为什么？

因为大概是这样的：

```
时间 0s
A ─────────────等待───────────────→
B ─────────等待────────→
C ────等待────→

时间 1s：C 完成
时间 2s：B 完成
时间 3s：A 完成
```

三个任务的等待时间**重叠了**。

---

## 8. 这就是异步最重要的用途

特别适合：

```
网络请求
数据库查询
文件 IO
LLM API 调用
工具调用
网页请求
MCP 请求
```

它们共同的特点是：

> CPU 实际上没在忙，大量时间是在“等别人返回结果”。

---

## 9. 用你现在学 Agent 的场景举例

比如一个 Agent 同时调用：

```
天气 API
搜索 API
数据库
LLM
```

假设：

```
天气 API      2 秒
搜索 API      3 秒
数据库        1 秒
```

如果同步：

```
weather = get_weather()
search = web_search()
data = query_database()
```

耗时大概：

```
2 + 3 + 1 = 6 秒
```

但如果它们互相不依赖，可以：

```python
weather, search, data = await asyncio.gather(
    get_weather(),
    web_search(),
    query_database()
)
```

那么大概：

```
max(2, 3, 1) = 3 秒
```

这也是现在 Agent 系统大量使用 async 的原因。

---

## 10. 一个更真实的例子

假设：

```python
async def call_llm(prompt):
    ...
```

调用一次 LLM 需要几秒钟。

现在我们要同时调用三个 Agent：

```python
import asyncio

async def call_agent(name):
    print(f"{name} 开始思考")

    await asyncio.sleep(2)

    print(f"{name} 完成")

    return f"{name} 的结果"


async def main():

    results = await asyncio.gather(
        call_agent("产品经理"),
        call_agent("程序员"),
        call_agent("测试工程师")
    )

    print(results)


asyncio.run(main())
```

结果类似：

```
产品经理 开始思考
程序员 开始思考
测试工程师 开始思考

产品经理 完成
程序员 完成
测试工程师 完成

['产品经理 的结果',
 '程序员 的结果',
 '测试工程师 的结果']
```

这就非常接近 Multi-Agent 系统里的情况。

---

## 11. `await` 到底在干什么？

你可以把：

```
await something()
```

理解成一句话：

> 执行这个异步操作，如果需要等待，就暂时把执行权交回事件循环。

例如：

```python
async def main():

    print("1")

    await asyncio.sleep(2)

    print("2")
```

执行到：

```python
await asyncio.sleep(2)
```

时：

```
main
 ↓
我现在需要等 2 秒
 ↓
把控制权交给 Event Loop
 ↓
Event Loop 看看有没有其他任务
 ↓
有 → 去执行
 ↓
2 秒过去
 ↓
重新回来运行 main
 ↓
print("2")
```

所以 `await` 可以粗略理解为：

> **异步版本的“等待”。**

但这里“等待”的时候，不一定阻塞整个程序。

---

## 12. Event Loop 是什么？

这是理解 async 最重要的概念之一。

可以把 Event Loop 想象成一个：

> **任务调度员**

例如现在：

```
Agent A
Agent B
Agent C
```

Event Loop：

```
执行 A
↓
A：我要等 API

那先放一边

执行 B
↓
B：我要等数据库

那先放一边

执行 C
↓
C：可以继续运行

继续 C

↓

A 的 API 返回了

继续执行 A
```

所以整个模型类似：

```
                  Event Loop
                      │
        ┌─────────────┼─────────────┐
        ↓             ↓             ↓
      Task A        Task B        Task C
        │             │             │
      await         await         await
        │             │             │
        └────── 回到 Event Loop ─────┘
```

这也是 `asyncio` 名字的来源：

```
async + IO

异步 IO
```

---

## 13. `asyncio.create_task()` 又是什么？

另一个你以后非常常见的写法：

```python
asyncio.create_task()
```

例如：

```python
import asyncio

async def task(name):
    print(f"{name} 开始")

    await asyncio.sleep(2)

    print(f"{name} 完成")


async def main():

    task1 = asyncio.create_task(task("A"))
    task2 = asyncio.create_task(task("B"))

    await task1
    await task2


asyncio.run(main())
```

这里：

```python
asyncio.create_task(...)
```

相当于告诉事件循环：

> 帮我把这个协程注册成一个可以调度执行的任务。

于是：

```
coroutine
    ↓
create_task
    ↓
Task
    ↓
Event Loop 调度
```

---

## 14. 为什么直接连续 `await` 不一定并发？

这是初学者特别容易犯的错误。

例如：

```python
async def main():

    await task("A", 3)
    await task("B", 2)
```

虽然使用了：

```
async
await
```

但是依旧是：

```
A
↓
等待 A 完成
↓
B
↓
等待 B 完成
```

所以仍然大约：

```
3 + 2 = 5 秒
```

---

如果想并发：

```
async def main():

    task1 = asyncio.create_task(task("A", 3))
    task2 = asyncio.create_task(task("B", 2))

    await task1
    await task2
```

或者更常见：

```python
await asyncio.gather(
    task("A", 3),
    task("B", 2)
)
```

此时大约：

```
3 秒
```

---

## 15. `asyncio.gather()` 可以重点记住

它的作用：

> **同时执行多个协程，并等待所有协程完成。**

格式：

```python
results = await asyncio.gather(
    func1(),
    func2(),
    func3()
)
```

返回：

```
results
```

里面就是每个函数的返回值。

比如：

```
import asyncio

async def get_user():
    await asyncio.sleep(1)
    return "用户数据"


async def get_weather():
    await asyncio.sleep(2)
    return "北京晴天"


async def main():

    user, weather = await asyncio.gather(
        get_user(),
        get_weather()
    )

    print(user)
    print(weather)


asyncio.run(main())
```

输出：

```
用户数据
北京晴天
```

耗时：

```
≈ 2 秒
```

---

## 16. 为什么 Agent 框架特别喜欢异步？

你之前学习 AutoGen 时看到了：

```python
async def run_software_development_team():
    ...
```

以及：

```python
result = asyncio.run(
    run_software_development_team()
)
```

现在就可以理解了。

Multi-Agent 系统经常是：

```
用户
 │
 ↓
Manager Agent
 │
 ├──→ Search Agent ─────→ 搜索 API
 │
 ├──→ Code Agent ───────→ LLM API
 │
 └──→ Data Agent ───────→ Database
```

如果全部同步：

```
Search 完成
↓
Code 开始
↓
Code 完成
↓
Data 开始
```

效率非常低。

如果没有数据依赖，就可以并发：

```
              ┌ Search
Manager ──────┼ Code
              └ Data
```

这就是为什么你会在：

```python
AutoGen
LangGraph
AgentScope
MCP Client
FastAPI
LLM SDK
```

里不断看到：

```
async def
await
asyncio
```

---

## 17. 一个完整小例子

你可以自己直接运行：

```python
import asyncio


async def search_web():
    print("开始搜索网页")

    await asyncio.sleep(3)

    print("网页搜索完成")

    return "搜索结果"


async def query_database():
    print("开始查询数据库")

    await asyncio.sleep(2)

    print("数据库查询完成")

    return "数据库结果"


async def call_llm():
    print("开始调用 LLM")

    await asyncio.sleep(4)

    print("LLM 调用完成")

    return "LLM 结果"


async def main():

    results = await asyncio.gather(
        search_web(),
        query_database(),
        call_llm()
    )

    print(results)


asyncio.run(main())
```

执行：

```
开始搜索网页
开始查询数据库
开始调用 LLM

数据库查询完成
网页搜索完成
LLM 调用完成

['搜索结果', '数据库结果', 'LLM 结果']
```

总时间：

```
≈ 4 秒
```

如果是同步：

```
3 + 2 + 4 = 9 秒
```

异步：

```
max(3, 2, 4) = 4 秒
```

这就是异步最直观的价值。

---

## 18. 但是异步 ≠ 多线程

这一点一定别混。

三个概念：

```
同步
异步
多线程/多进程
```

不是一回事。

异步通常还是：

```
一个线程
```

只是不断切换任务：

```
线程：

A → 等待
     ↓
     B → 等待
          ↓
          C
          ↓
     B
     ↓
A
```

它不是：

```
CPU1 → A
CPU2 → B
CPU3 → C
```

后者更接近多线程/多进程并行。

---

## 19. 所以 async 特别适合 IO，不适合纯计算

比如：

### 非常适合

```
请求 LLM API
HTTP 请求
数据库
文件读写
Socket
MCP
网页爬取
```

因为大量时间：

```
CPU：没事干，在等
```

### 不一定适合

比如：

```
for i in range(100000000000):
    x = i ** 2
```

这种纯 CPU 计算。

因为：

```
CPU 一直在计算
```

没有什么“等待时间”可以拿来切换。

这种一般考虑：

```
multiprocessing
ProcessPoolExecutor
GPU
```

而不是单纯 `asyncio`。

---

## 20. 你目前先记住这 5 个东西

你现在学习 Agent 阶段，不需要立刻把 Python 异步底层全部研究透，先掌握：

```
# ① 定义异步函数
async def func():
    pass
```

```
# ② 等待一个异步操作
await func()
```

```
# ③ 启动异步程序
asyncio.run(main())
```

```
# ④ 创建并发任务
asyncio.create_task(func())
```

```
# ⑤ 同时等待多个任务
await asyncio.gather(
    func1(),
    func2()
)
```

把它们放到一张图里：

```
async def
│
│ 定义
↓
Coroutine 协程
│
├──────── await ────────→ 等待协程完成
│
├── create_task() ──────→ Task
│                           │
│                           ↓
│                      Event Loop
│
└── gather() ───────────→ 同时调度多个协程


最外层：

asyncio.run(main())
        │
        ↓
启动 Event Loop
```

如果你后面继续看 Agent 代码，我建议你把 **“协程 Coroutine → Task → Event Loop → await → gather”** 这一条链真正搞懂。之后看到 AutoGen 里大量 `async def` / `await`，基本就不会再觉得陌生了。
# 其他
## 函数

### Annotated
给类型附加额外说明
`Annotated` 的基本语法是：

```
Annotated[原始类型, 额外信息]
```

例如：

```
age: Annotated[int, "用户年龄"]
```

这表示：

- `age` 的基本类型是 `int`
- `"用户年龄"` 是附加说明

对于普通 Python 来说，`age` 仍然是整数。附加信息具体有什么作用，取决于哪个框架读取它。

例如：

- FastAPI 可以读取附加信息进行参数校验
- Pydantic 可以读取附加信息生成数据规则
- LangGraph 可以读取附加信息决定怎样更新 State

所以 `Annotated` 自己不会主动完成什么工作，它只是把额外信息附着在类型上，等待其他框架读取。

message：Annotated[list,add_messages]
拆开看：

```
Annotated[
    list,          # messages 的数据类型
    add_messages   # LangGraph 更新这个字段的方法
]
```

它告诉 LangGraph 两件事：

1. `messages` 应该是一个列表。
2. 节点返回新消息时，使用 `add_messages` 合并新旧消息。

### 如果没有 `add_messages`

假设原状态是：

```
state = {
    "messages": [
        HumanMessage(content="LangGraph 是什么？")
    ]
}
```

某个节点返回：

```
{
    "messages": [
        AIMessage(content="LangGraph 是一个工作流框架")
    ]
}
```

普通字段的更新方式通常是覆盖，所以可能变成：

```
{
    "messages": [
        AIMessage(content="LangGraph 是一个工作流框架")
    ]
}
```

之前的用户消息消失了。

### 使用 `add_messages` 后

定义：

```
messages: Annotated[list, add_messages]
```

LangGraph 会把新消息合并进去：

```
{
    "messages": [
        HumanMessage(content="LangGraph 是什么？"),
        AIMessage(content="LangGraph 是一个工作流框架")
    ]
}
```

可以把它简单理解为：

```
旧 messages + 新 messages
```

不过 `add_messages` 比普通列表相加更智能，它还会根据消息 ID 处理消息更新等情况。

 

