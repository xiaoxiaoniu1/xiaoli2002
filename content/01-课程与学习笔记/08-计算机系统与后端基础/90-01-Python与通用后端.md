# 项目里的 Python 与通用后端查阅

[[01-课程与知识笔记/01-编程基础与开发工具/01-Python/Python|Python]]　·　[[01-课程与知识笔记/02-后端开发与中间件/01-Web开发框架/FastAPI/FastAPI-Python类型提示|FastAPI 参数与类型校验]]　·　[[01-课程与知识笔记/03-计算机系统基础/03-计算机网络/HTTP：客户端服务端交互概述|HTTP 请求与响应]]

在 [[02-项目实战笔记/OpsGuard-Agent/00-学习路线与进度|OpsGuard-Agent]]、[[02-项目实战笔记/OmniDesk/00-学习路线与进度|OmniDesk (`ai-python`)]] 与 `ModelScope 5.1` 里练 Python，用 [[02-项目实战笔记/PulseFeed/00-学习路线与进度|PulseFeed]] 与 `OmniDesk (backend-go)` 对照 Go 实现。[[00-学习路线与求职/02-后端与计算机基础/00-学习路线与进度|总路线]] · [[00-学习路线与求职/04-项目与求职/02-投递准备与记录|学习与验收记录]] · [[01-课程与知识笔记/02-后端开发与中间件/02-数据库/02-MySQL查询与事务/课程目录|SQL、索引与事务讲义]]

**先找手上的问题。** 后端按 [[00-学习路线与求职/02-后端与计算机基础/00-学习路线与进度#跟项目学 Go 和中间件|Go 项目顺序]] 学。读 AI 代码时卡在哪里，就查下面对应的一行。已有回归能复现时，先手写预期，再运行原测试。

| 正在做什么 | 查哪部分 Python | 自己留下哪一步 |
| --- | --- | --- |
| [[02-项目实战笔记/OpsGuard-Agent/10-从告警到根因与独立核验\|OpsGuard 核验]] | 异步、异常、资源释放与 pytest | 给超时分支写一个断言。日志里工具结束，能否证明服务已恢复？ |
| [[02-项目实战笔记/ModelScope-5.1/01-从一条消息学多模态与调度\|ModelScope 调度]] | 读日志、时间戳和条件判断 | 先手算一条请求的等待时间，再和统计函数核对 |
| [[02-项目实战笔记/WSDM-2027/01-从一次错误动作学检索与策略实验\|WSDM 搜索]] | 字典、列表、筛选和结果对齐 | 固定同一个任务，分别比较检索内容、实际动作和得分 |
| [[02-项目实战笔记/OmniDesk/00-学习路线与进度\|OmniDesk AI 引擎]] | Pydantic、PGVector、异步 gRPC | 沿一条请求找校验和查询的位置，核对取消信号传到了哪里 |

下方两组资料按需查阅，保留原来的栏目名方便从旧教程跳转。已经用 Go 验证过的 SQL、缓存、消息和部署，直接复用那份记录。

## 跟哪些材料学

### 主线一 Python 工程能力

| 遇到的知识点 | 主读文档 | 在项目里做一次 |
| --- | --- | --- |
| 基础与进阶语法 | 函数、容器、模块与包，类与组合，装饰器、迭代器与生成器。[Python 官方教程](https://docs.python.org/zh-cn/3/tutorial/) · 本地 [[01-课程与知识笔记/01-编程基础与开发工具/01-Python/Python\|Python 语法速查]] | 用类封装一个工具，用装饰器加日志或计时，用生成器按需处理数据，并解释调用顺序 |
| 类型、资源与错误处理 | 类型注解、`Protocol`、异常链、`with` 与上下文管理器。[typing](https://docs.python.org/zh-cn/3/library/typing.html#typing.Protocol) · [异常](https://docs.python.org/zh-cn/3/tutorial/errors.html) · 本地 [[01-课程与知识笔记/02-后端开发与中间件/01-Web开发框架/FastAPI/FastAPI-Python类型提示\|FastAPI 类型提示笔记]] | 为工具或模型客户端定义接口。给失败路径写测试，确认 API 客户端或数据库会话能关闭 |
| 异步与并发 | `asyncio`、事件循环、`async/await`、任务、并发限制、超时与取消，再看线程、进程与常见 CPython 构建中的 GIL。[协程与任务](https://docs.python.org/zh-cn/3.11/library/asyncio-task.html) · [threading](https://docs.python.org/zh-cn/3/library/threading.html) · [multiprocessing](https://docs.python.org/zh-cn/3/library/multiprocessing.html) | 并发调用两项模拟 I/O，验证超时和取消。对照线程与进程的用途，解释阻塞调用放在事件循环里的影响 |
| 工程与调试 | 项目目录、虚拟环境、依赖配置、pytest、logging、Mock。[pytest 入门](https://docs.pytest.org/en/stable/getting-started.html) · [logging 教程](https://docs.python.org/zh-cn/3/howto/logging.html) | 先读 `OpsGuard-Agent` 的工具执行测试或 `ModelScope 5.1` 调度测试。缺少反例时再补一个 `pytest` 用例。按请求或任务 ID 串起日志，能从错误回到代码和输入 |

卡在哪一步就查对应文档，按项目使用的 Python 版本核对 API。已有用例能解释清楚时直接复用。遇到不懂的机制，可以让 AI 出反例，自己先预测结果，再用项目测试验证。

### 主线二 通用后端工程

**下表按问题查阅。** HTTP、SQL、缓存、消息和部署跟着现有项目学。已经在 Go 侧做过的实验，直接用同一条请求、执行计划或失败日志复习 CS，无需再用 Python 搭一套后端。只有项目实际用到相应 Python 库时才补它的接口。原理有缺口时，按问题查 [[00-学习路线与求职/02-后端与计算机基础/资料速查/03-中间件与项目实验#通用后端查漏|原 Java 路线的通用选段]]。

| 遇到的主题 | 文档与视频 | 在项目里怎么练 |
| --- | --- | --- |
| HTTP、REST、FastAPI 与 Pydantic | [FastAPI 教程](https://fastapi.tiangolo.com/zh/tutorial/)按路径／查询参数、请求体、响应模型、状态码与错误处理阅读。协议概念回查[[01-课程与知识笔记/07-双栈面试八股库/06-计算机网络\|网络问答]] | 给 `OmniDesk` 的 Pydantic 输入一条缺字段的数据，定位哪个边界拒绝了它。遇到 FastAPI 接口时再看错误响应 |
| SQL、MySQL、SQLAlchemy 与迁移 | [MySQL 官方教程](https://dev.mysql.com/doc/refman/8.4/en/tutorial.html) · 本地 [[01-课程与知识笔记/02-后端开发与中间件/02-数据库/02-MySQL查询与事务/课程目录\|黑马 MySQL 56 讲]]（DML/DQL [[01-课程与知识笔记/02-后端开发与中间件/02-数据库/02-MySQL查询与事务/P012-把员工数据插对列\|P012–023]]、JOIN [[01-课程与知识笔记/02-后端开发与中间件/02-数据库/02-MySQL查询与事务/P037-用外键和唯一约束表达三种表关系\|P037–041]]、事务 [[01-课程与知识笔记/02-后端开发与中间件/02-数据库/02-MySQL查询与事务/P051-转账为什么要作为一个事务\|P051–056]]）。按项目依赖选读 [SQLAlchemy 2.0](https://docs.sqlalchemy.org/en/20/orm/quickstart.html) 与 [Alembic](https://alembic.sqlalchemy.org/en/latest/tutorial.html) | 复用 `PulseFeed` D05 的关联查询。到 `OmniDesk` 时辨认 Python 的 PGVector 检索与 Go 的 MySQL 业务写入各自访问哪些表 |
| 索引、事务与排查 | [小林 MySQL](https://xiaolincoding.com/mysql/) 读索引、事务隔离和锁，卡点查本地 [[01-课程与知识笔记/02-后端开发与中间件/02-数据库/02-MySQL查询与事务/P068-手算五阶B树的查找和分裂\|黑马 P068–077 索引]]、[[01-课程与知识笔记/02-后端开发与中间件/02-数据库/02-MySQL查询与事务/P078-按查询块和访问路径读懂执行计划\|P078–088 EXPLAIN]] 及 [[01-课程与知识笔记/03-计算机系统基础/04-数据库系统/CMU-15-445-2024/P009-B+ 树索引\|CMU 15-445 P009 索引]]、[[01-课程与知识笔记/03-计算机系统基础/04-数据库系统/CMU-15-445-2024/P020-多版本并发控制\|P020 MVCC]]。自测查 [[01-课程与知识笔记/07-双栈面试八股库/04-MySQL与SQL\|MySQL 问答]] | 用 `PulseFeed` 升级版 `make lab` 的双库执行计划和锁实验复习索引与并发。事务回滚沿用原版 D07 的失败用例 |
| Redis 与缓存 | [小林 Redis](https://xiaolincoding.com/redis/)读数据类型、TTL、缓存更新和常见故障。按需看 [[00-学习路线与求职/02-后端与计算机基础/资料速查/03-中间件与项目实验#Redis 与缓存\|黑马 Redis 分集与缓存实验]]。[redis-py 文档](https://redis.io/docs/latest/develop/clients/redis-py/)供 Python 项目用到时查阅 | 用 `PulseFeed` D06 的记录区分键过期后回源与 Redis 断连。准备面试时复述[[01-课程与知识笔记/07-双栈面试八股库/05-Redis与缓存\|Redis 问答]] |
| SSE、WebSocket 与鉴权 | [MDN SSE](https://developer.mozilla.org/zh-CN/docs/Web/API/Server-sent_events/Using_server-sent_events) · [FastAPI 流式响应](https://fastapi.tiangolo.com/advanced/custom-response/) · [WebSocket](https://fastapi.tiangolo.com/advanced/websockets/) · [FastAPI 安全入门](https://fastapi.tiangolo.com/zh/tutorial/security/) | 对照 `PulseFeed` 的 SSE 流与 `OmniDesk` 的 WebSocket 双端实时流，区分单向推送与双向会话，验证无权限访问拦截 |
| 后台任务、RabbitMQ、重试与幂等 | 需要比较任务框架时再选读 [Celery 初步](https://docs.celeryq.dev/en/stable/getting-started/first-steps-with-celery.html)，对照 `OpsGuard-Agent` 的任务状态和 Worker。[RabbitMQ Python Work Queues](https://www.rabbitmq.com/tutorials/tutorial-two-python) 只查生产者、消费者、ACK 和重新投递。再按需查 [[00-学习路线与求职/02-后端与计算机基础/资料速查/03-中间件与项目实验#消息队列与任务可靠性\|消息可靠性、死信和积压选段]] | 在 `OpsGuard-Agent` 查工具超时后的状态与重试上限。到 `PulseFeed` 升级版 Part 5-02 再沿 Outbox 追踪 RabbitMQ 确认与幂等消费 |
| 限流、RPC 与 gRPC | 从 HTTP 服务间调用复习连接超时、返回错误与重试边界。[gRPC Python 基础](https://grpc.io/docs/languages/python/basics/)选 Protobuf、单次 RPC 与客户端超时。限流从一个用户、一个时间窗和 429 响应理解 | 限流复用 `PulseFeed` D09。跟一次 `OmniDesk` 的 gRPC 调用，检查 Go 端取消后 Python 协程是否停止、资源是否释放 |
| Linux、Git、Docker 与上线排错 | 本地 [[01-课程与知识笔记/01-编程基础与开发工具/06-开发工具与工程素养/MIT-Missing-Semester-2026/课程目录\|MIT Missing Semester（9 讲）]] · [[01-课程与知识笔记/01-编程基础与开发工具/05-Git与GitHub/Git与GitHub#先把一个文件交给本地仓库\|Git 常用操作]] · [[01-课程与知识笔记/01-编程基础与开发工具/04-Linux/Linux#如何用 Linux 查日志\|Linux 查日志速查]] · [[01-课程与知识笔记/02-后端开发与中间件/05-容器与部署/Docker与消息队列/P053-数据卷命令与数据归属\|Docker 与 Compose 讲义]] | 沿用下方「应用可复现启动」的一次部署和依赖故障记录 |

SQLAlchemy 版本和项目数据库按实际依赖核对。SQL 练习可用旧计划的 [牛客 SQL 入门](https://www.nowcoder.com/exam/oj/ta?tpId=199)。项目暂时跑不通时，可用模拟上游练 gRPC 超时，项目联调时再核对真实行为。

复用出处见 [[99-资料归档/后端原资料/月如风与另附路线视频索引|月如风与另附路线视频索引]] 和 [[99-资料归档/后端原资料/原02-第二阶段-后端与计算机基础|原计算机基础资料]]。需要看执行计划、锁或容器配置时，直接查 [[00-学习路线与求职/02-后端与计算机基础/资料速查/03-中间件与项目实验#SQL 与部署|SQL 与部署分集]]。具体 Python 接口查表内文档，视频按需点播。计算机原理按 [[00-学习路线与求职/02-后端与计算机基础/资料速查/01-Go与中间件#计算机基础按问题查讲次|计算机基础]]，数据库和网络共用同一次练习记录。

## JD补充：模型服务与上线运维

2026-11-26对照近期JD补充。先分清两层：**应用部署**是把FastAPI／Agent服务、数据库和任务worker稳定运行；**模型部署**是把模型权重加载为可调用的推理服务。只调用云端模型API能证明应用集成，不能写成“独立部署了模型”。下面仅在需要练部署时选做，沿用 `OpsGuard-Agent` 或 `OmniDesk (ai-python)` 的部署记录。

| 顺序 | 文档入口 | 在现有项目中做到什么才算会 |
| --- | --- | --- |
| 1 应用可复现启动 | [Docker Compose Quickstart](https://docs.docker.com/compose/gettingstarted/)、上表FastAPI部署文档 | 从现有项目的容器配置启动，核对环境变量、持久化目录、健康检查和日志。用隔离环境中的一次依赖故障记录说明恢复步骤。 |
| 2 测试与运行可观测 | [GitHub Actions Python CI](https://docs.github.com/en/actions/tutorials/build-and-test-code/python)、[OpenTelemetry Python入门](https://opentelemetry.io/docs/languages/python/getting-started/) | 提交时自动跑现有测试；至少把一次请求的request_id、错误、耗时和任务状态串起来。需要跨服务追踪时再加trace；做一次超时／失败排查，留下日志和处理记录。 |
| 3 自托管模型推理（有合适GPU时） | [vLLM Online Serving](https://docs.vllm.ai/en/latest/serving/online_serving/)、[vLLM Production Metrics](https://docs.vllm.ai/en/latest/usage/metrics/) | 用可用硬件承载的小模型启动推理API，让现有应用调用它；验证正常、超时和并发请求，记录模型版本、显存、延迟与服务指标。尚无GPU时先用现有模型API完成应用侧练习，等算力合适时再做这项实验。 |

投递前以第1项和第2项的实际证据为优先；Kubernetes、多机高可用和推理性能调优留给明确要求相关能力的岗位继续深入。配套练习见 [[00-学习路线与求职/03-LLM与Agent/07-大模型数据#JD补充：数据流转与存储建设|07 数据入库与索引更新]]、[[00-学习路线与求职/03-LLM与Agent/08-推理与部署#本轮部署与推理实验|08 部署与推理测量]]。

### GitHub项目与博客怎么选

以下星数是2026-11-26核对的约数，方便筛选已有社区实践；**每项只选与当前项目缺口对应的一份材料动手**，不按星数从头读仓库源码。

| 能力 | GitHub学习路径／项目 | 文档或博客与最小练习 |
| --- | --- | --- |
| 应用容器化 | [docker/awesome-compose](https://github.com/docker/awesome-compose)（约4.7万星）与[Made With ML](https://github.com/GokuMohandas/Made-With-ML)（约5.0万星，后续看生产ML完整案例） | 先照[Docker Compose Quickstart](https://docs.docker.com/compose/gettingstarted/)给**现有**FastAPI服务及依赖写配置；借鉴一个样例的服务、环境变量和持久化写法，不额外做完一套课程。 |
| 模型推理 | [vLLM](https://github.com/vllm-project/vllm)（约9.8万星）；[MLOps Zoomcamp](https://github.com/DataTalksClub/mlops-zoomcamp)（约1.6万星，部署／监控章节后续选读） | 用[vLLM服务文档](https://docs.vllm.ai/en/latest/serving/online_serving/)核对API与模型加载；有GPU后才做自托管实践。先把应用侧超时、重试、并发限制与成本记录做对。 |
| 观测与排障 | [Langfuse](https://github.com/langfuse/langfuse)（约3.8万星，LLM／Agent轨迹），[Prometheus](https://github.com/prometheus/prometheus)（约6.8万星，服务指标） | 先读[Google SRE监控章节](https://sre.google/sre-book/monitoring-distributed-systems/)分清请求量、错误、延迟、资源和用户可见故障；当前项目先加日志／请求ID与一组指标，需要时再接入其中一种工具。 |

FDE岗位还要把需求和环境约束转成可交付方案：用当前项目写一页“使用者目标→接入的数据／接口→部署拓扑→权限与失败处理→验收方法”。这份交付说明和部署记录比再跑一个无业务背景的模型Demo更能说明能力。

## 网络与系统先懂这些

- HTTP方法、请求／响应、常见状态码、JSON、Header；知道DNS、TCP与HTTPS在请求中各做什么。
- 进程、线程、协程与阻塞；知道ASGI服务、worker、线程池分别是什么角色。
- 知道SQL事务、连接与缓存各自解决什么问题，能区分业务失败、依赖失败与超时。

网络分层、进程与线程、虚拟内存及 I/O 的首轮文档见 [[00-学习路线与求职/02-后端与计算机基础/资料速查/01-Go与中间件#计算机基础按问题查讲次|计算机基础]]。跨到应用层时，复用同一个 HTTP 请求或数据库实验。

从 [[02-项目实战笔记/OpsGuard-Agent/00-学习路线与进度|OpsGuard 实验]] 或 [[02-项目实战笔记/OmniDesk/00-学习路线与进度|OmniDesk 路线]] 继续。阅读和验证计入对应项目的时间。

## 用现有项目练

| 练习位置 | 用来验证的内容 |
| --- | --- |
| [[02-项目实战笔记/OmniDesk/00-学习路线与进度\|OmniDesk AI 引擎]] | Python 异步 gRPC 流式服务、LangGraph 编排、PGVector 检索与上下文级联取消 |
| [[02-项目实战笔记/OpsGuard-Agent/00-学习路线与进度\|OpsGuard-Agent]] | 异步执行封装、Hooks 防护、超时／预算、独立环境验证器（防假成功）、日志与离线 `pytest` 回归 |

选一个相关项目验证即可。遇到实现差异再对照。`OmniDesk` 通过 Python 异步 gRPC 与 Go 后端通信（Outbox/Kafka 在 Go 侧闭环），`PulseFeed` 在 Go 侧使用 PostgreSQL 任务表与 RabbitMQ 仲裁队列。遇到流式接口时区分 `PulseFeed` 的 SSE 与 `OmniDesk` 的 WebSocket，不另搭重复框架。

## 后端自测

以下各项可以分别用三个项目的实际结果核对，同一次实验沿用项目记录。独立写过、亲手验证过的内容再勾选，读过示例或看过演示先留空。

- [ ] 从空白实现一个带输入校验和权限检查的接口，并解释请求与响应。
- [ ] 完成关系数据库增删改查与一次JOIN；演示事务失败后的回滚。
- [ ] 使用Redis保存缓存或任务状态，正确处理TTL与未命中。
- [ ] 提交独立后台任务并查询状态；说明超时、重试与重复执行怎样处理。
- [ ] 从终端启动服务，查看进程／端口／日志；用容器还原服务与依赖。
- [ ] 有正常路径与代表性失败路径的测试记录，能定位一次真实遇到的问题。
- [ ] 能用5—10分钟讲清项目架构、自己的代码、一个技术选择与一个失败案例。
- [ ] 把可以复现的运行步骤放进[[00-学习路线与求职/04-项目与求职/02-投递准备与记录|项目演示材料]]。
