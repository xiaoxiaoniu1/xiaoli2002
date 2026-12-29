# Python 与 FastAPI：面试问答

[[01-课程与知识笔记/07-双栈面试八股库/00-从这里开始|返回题目入口]] · 当前阶段按[[00-学习路线与求职/02-后端与计算机基础/资料速查/02-Python项目查阅|Python 后端路线]]读官方文档。

## 1. `async def` 就能让接口自动并行变快吗？

不能。协程只有在 `await` 可等待的 I/O 时把控制权交还事件循环；在协程里直接运行阻塞 I/O 或长时间 CPU 计算会拖住事件循环。可并发等待网络请求，但还要设置超时、并发上限，并判断依赖库是否提供真正的异步调用。排查时看请求等待时间和事件循环是否被阻塞。[Python asyncio](https://docs.python.org/3/library/asyncio.html)、[FastAPI 异步说明](https://fastapi.tiangolo.com/async/)

## 2. FastAPI 请求模型和响应模型各解决什么？

请求模型把外部输入解析成明确的类型，并在进入业务逻辑前报告不合法的数据；响应模型限定返回结构，避免把数据库对象的内部字段直接暴露。模型校验仍不能替代业务规则或授权检查，例如“订单属于当前用户”必须在服务层确认。[FastAPI 请求体](https://fastapi.tiangolo.com/tutorial/body/)、[响应模型](https://fastapi.tiangolo.com/tutorial/response-model/)

## 3. 认证、授权和 CORS 是同一件事吗？

认证回答“请求者是谁”，授权回答“他能访问什么”。CORS 是浏览器对跨源前端脚本访问的控制，不能作为后端用户权限边界。服务端应在敏感接口验证凭据及资源归属，并对错误返回合适状态。[FastAPI 安全](https://fastapi.tiangolo.com/tutorial/security/)、[CORS](https://fastapi.tiangolo.com/tutorial/cors/)

## 4. 数据库 `Session` 为什么不能随意做全局单例？

SQLAlchemy 的 `Session` 管理一次工作单元的对象状态和事务，不适合被多个并发请求共享。按请求或任务创建并在结束时关闭，成功时提交，失败时回滚；连接池与 `Session` 是不同层级。[SQLAlchemy Session 基础](https://docs.sqlalchemy.org/en/20/orm/session_basics.html)

## 5. 一个耗时任务应直接放 FastAPI `BackgroundTasks` 吗？

进程内后台任务适合轻量后处理；它与服务进程的生命周期绑定。需要跨进程执行、失败重试、持久状态和独立扩缩容时，使用 broker 与 worker，并设计重复执行时的幂等性。不要把“API 已返回”当成“任务已完成”。[FastAPI 后台任务](https://fastapi.tiangolo.com/tutorial/background-tasks/)、[Celery First Steps](https://docs.celeryq.dev/en/stable/getting-started/first-steps-with-celery.html)

## 我的复述与项目证据

我最容易混淆的问题：  
我自己的 60 秒回答：  
OpsGuard-Agent／OmniDesk (`ai-python`) 中对应的代码或日志：  
下次追问：  
