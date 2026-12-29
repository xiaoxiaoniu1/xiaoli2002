# 08 · AI Systems & Inference Engineering｜本轮部署与长期路线

[[00-学习路线与求职/00-学习导航|本轮学习安排]] · [[00-学习路线与求职/03-LLM与Agent/04-Agent系统与工程#课程资料|Agent 两门课]] · [[00-学习路线与求职/02-后端与计算机基础/00-学习路线与进度|后端并行学习]] · [[00-学习路线与求职/04-项目与求职/02-投递准备与记录|投递准备]]

## 本轮部署与推理实验

**先手算首字延迟。** 假设用户在 0 ms 发起请求，程序在 300 ms 把请求送到模型，900 ms 收到第一个有效内容片段。用户等了多久？如果只看模型请求，少算了什么？

> [!tip]- 算完再核对
> 用户等了 900 ms。模型请求发出后到收到首段为 600 ms，之前的 300 ms 要另查排队、检索和工具调用。仅凭这几个时点，无法把后面 600 ms 全归给模型计算。这里用的是模拟时间。

有日志时，可以从 [[02-项目实战笔记/ModelScope-5.1/01-从一条消息学多模态与调度|ModelScope 的一条消息]] 选一条核对，也可以做下面的上下文实验。两者独立，沿用原项目记录。只学原理时可以跳到 [[#一、完整学习路线总览|长期路线]]。

**选做实验　跟 [[02-项目实战笔记/OmniDesk/00-学习路线与进度|OmniDesk 多轮客服任务]] 的 Part 5 做一次实测。** 一段排障对话里，最早的一张截图写着错误码，最后一句只有“还是这个问题”。把早期对话折叠成摘要后，系统还能找回错误码和相关工单号吗？缩短输入省下的时间是否抵得过生成摘要的耗时？这组对照与 06、07 独立，项目里做过就直接复用记录。

| 做到哪里 | 该怎么测 | 留下什么证据 |
| --- | --- | --- |
| 启动双端网页，读 Part 5 的 01–03 | 在测试环境跑通一条脱敏对话，跟到检索与模型，复用 [[00-学习路线与求职/02-后端与计算机基础/资料速查/02-Python项目查阅#JD补充：模型服务与上线运维\|服务日志与启动步骤]]。选一段能触发早期历史折叠、完整输入仍装得进模型窗口的对话 | 固定会话快照、问题、知识库、模型、生成参数和初始缓存状态。事先写下要保留的错误码、工单号与附件引用 |
| 读 [[02-项目实战笔记/OmniDesk/Part 5-智能客服实现/05-上下文管理与多模态处理\|05 上下文与多模态]] | 从同一快照分别跑 A 完整历史和 B `context_compactor` 预算折叠。只改变历史处理方式，确认 B 确实折叠了消息。禁用真实写入，两组不能沿用对方产生的新回答 | 每组记请求 ID、成功或失败、端到端耗时、可拆分的摘要耗时及输入和输出 token。若额外调用了摘要模型，单列它的用量，计算总成本时也要计入 |
| 读 [[02-项目实战笔记/OmniDesk/Part 5-智能客服实现/07-RAGAS评测\|07 评测]] | 逐项对照预先列出的约束与实际回答，记下丢失、误引、超时和无法核验的项。流式请求从同一计时起点记到首个有效内容片段 | 报告会话数与每组运行次数。非流式首段等待时间记“不可测”。`estimate_token_units` 是估算值，和接口返回的实际用量分列。单个案例只描述这次观察 |

**读到 [[02-项目实战笔记/OmniDesk/Part 5-智能客服实现/04-Agent编排与工具调用|04 工具调用]] 和 [[02-项目实战笔记/OmniDesk/Part 5-智能客服实现/06-客服工单系统从零读懂：发票工单与Bug工单完整教程|06 工单]] 再查超时。** 结合项目在隔离测试环境里的故障演练，跟踪 gRPC 取消、重试和恢复后查询。对同一 `operation_id` 核对写入次数与最终工单，区分超时、检索无结果和重复建单。这组记录单列，不混入折叠前后的延迟对比。

**运行环境**　直接用项目已有的模型服务。只有远程 API 时，可测应用端响应，自托管部署和服务内部耗时标为待验证。模拟响应只能检查流程。以后需要自托管再按设备选 llama.cpp、MLX 或已有 GPU 环境下的 vLLM，详见 [[#四、阶段三：AI Deployment Engineering（模型部署工程）|部署工程]]。

**结果只填一处**　在 [[02-项目实战笔记/OmniDesk/00-学习路线与进度#学习与实验打卡记录|OmniDesk 运行记录]] 写运行条件、启动与回退方法、两组结果和结论边界。遇到疑问可查 [[00-学习路线与求职/03-LLM与Agent/03-LLM原理与多模态#L06 KV Cache 与推理原理|KV Cache 与推理原理]]、[[00-学习路线与求职/03-LLM与Agent/07-大模型数据#从两条运行记录开始|07]] 的分组方法与 [[00-学习路线与求职/03-LLM与Agent/06-SFT与RL#用一次超时学后训练|06 的独立核验思路]]。对照后端分段耗时时，可看 [[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/逐集精讲/ep13-指标、仪表盘与性能分析|Murmur ep13]] 与 [[02-项目实战笔记/PulseFeed/02-PulseFeed升级实战/Part 5-推拉时间线-异步通知与只读Agent实现/04-零写权限AI选题Agent与全链路可观测|PulseFeed 升级版 Part 5-04]]，两套服务的耗时分别报告。

## 方向选择

- 短期职业入口：AI 应用开发、Agent 开发、Go 后端开发。
- 中期发展方向：Agent Infra、AI Platform、模型部署与推理服务。
- 长期发展方向：云端推理引擎、端侧推理引擎、嵌入式 AI、端云协同。

AI 课程主线见 [[00-学习路线与求职/03-LLM与Agent/01-并行学习总表#建议学习顺序|LLM 与 Agent 并行学习总表]]：以 **Stanford CS336（大模型与系统）+ 2026 多模态（理解与交互）+ Stanford CS329Z（Agent 架构）+ CMU 11-768（案例与验证）** 为主线，[[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测|飞书「大模型研习社」]] 按需补充速查；CS329A、CS336 [[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/课程/00-CS336课程总目录与知识依赖地图#二、14 讲专题讲义总览与原片映射表|Lec05–08]] 及 [[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/作业/00-CS336五大作业实战总目录与实验室集群运行指南#二、五大作业（13 篇实战笔记）全景总目录与理论课映射|A2–A5]] 作业留作进阶选修。以下路线保留长期学习顺序，投递前无需逐项完成。

# 一、完整学习路线总览

```mermaid
flowchart TD
    A["AI 四条主线<br/>CS336 模型与系统 · 多模态理解与交互<br/>CS329Z Agent 架构 · CMU 11-768 案例验证<br/>飞书大模型研习社按需补充"]
    X["独立项目实验<br/>OpsGuard · OmniDesk · WSDM · ModelScope<br/>按需查 Python"]
    B["Go 随后端项目学<br/>Murmur · PulseFeed · OmniDesk<br/>SQL · Redis · MQ · gRPC · 并发"]
    Y["算法独立练习<br/>Hot 100 · NeetCode 150 · CodeTop"]
    C["部署与推理 · 按需深入<br/>AI Deployment Engineering<br/>Linux · Docker · vLLM 专项课程 · Microsoft Edge AI<br/>llama.cpp · MLX · ONNX Runtime<br/>先学会在云端和本地设备部署模型"]
    D["阶段四<br/>Computer Systems<br/>C/C++ · Stanford CS106L · CSAPP · OSTEP · MIT 6.1810 · CS144<br/>理解程序、内存、操作系统与硬件的关系"]
    E["阶段五 A<br/>分布式系统<br/>DDIA<br/>MIT 6.5840<br/>Kubernetes<br/>可靠性、资源调度与分布式服务"]
    F["阶段五 B<br/>并行与异构计算<br/>CMU 15-418<br/>CUDA / GPU MODE<br/>CS336 Systems<br/>计算、访存与性能优化"]
    G["阶段六<br/>Efficient AI & LLM Inference<br/>MIT 6.5940 · 量化 · 蒸馏 · 剪枝 · KV Cache · Runtime<br/>云端与端侧推理的共同专业基础"]
    H["云端 AI Infra<br/>CS349E<br/>vLLM<br/>SGLang<br/>NCCL<br/>分布式推理"]
    I["端侧 AI Infra<br/>TinyChatEngine<br/>llama.cpp<br/>MLX / Metal<br/>ARM / NEON<br/>低比特推理"]
    J["嵌入式 AI<br/>Bootlin<br/>Embedded Linux<br/>Jetson AI Lab<br/>TensorRT<br/>NPU SDK"]
    K["AI Systems & Inference Engineer<br/>AI 应用 · 系统软件 · 高效推理 · 端云协同"]
    A --> C --> D
    X -.-> C
    B -.-> D
    D --> E & F
    E & F --> G
    G --> H & I & J
    H & I & J --> K
```

相比之前的路线，我做了一个重要调整：**先学习模型部署，再系统学习推理引擎和底层优化。**

你不必等 C++、CSAPP、并行计算全部学完，才第一次接触 vLLM 或 llama.cpp。先学会使用它们，知道真实的部署过程和性能问题是什么，再带着问题深入计算机系统，学习效率会更高。

# 二、并行方向一 · AI 应用开发与 Agent 工程

项目练习另选 [[02-项目实战笔记/OpsGuard-Agent/00-学习路线与进度|OpsGuard-Agent]]、[[02-项目实战笔记/OmniDesk/00-学习路线与进度|OmniDesk]] 与两项赛事（`WSDM 2027`、`ModelScope 5.1`）中的一个。`PulseFeed` 用现有公开帖子练只读引用核验、乐观锁草稿与幂等发布。

下面的原理可以单独学。项目遇到相关问题再对照，课程作业按需选做。

### 1. 大模型原理

| 课程 | 学习内容 | 学习要求 |
|---|---|---|
| [[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/课程/00-CS336课程总目录与知识依赖地图\|Stanford CS336（本地 14 讲重写教材）]] | 从零构建大模型、推理优化、后训练与多模态 | **主线主修**：投递前主读 [[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/课程/Lec01-课程总览与分词器(Tokenization)\|Lec01]]/[[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/课程/Lec02-PyTorch基础与训练资源核算\|Lec02]]/[[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/课程/Lec03-Transformer架构演进与训练细节\|Lec03]]/[[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/课程/Lec04-注意力替代方案与混合专家模型(MoE)\|Lec04]]、[[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/课程/Lec09-大模型推理加速与系统优化\|Lec09]]/[[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/课程/Lec10-预训练数据工程：采集、过滤与去重\|Lec10]]/[[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/课程/Lec11-大模型评估体系与基准测试\|Lec11]]/[[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/课程/Lec12-中期训练与后训练对齐(SFT_DPO_RLHF)\|Lec12]]/[[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/课程/Lec13-推理强化学习(RLVR)与GRPO算法深度解析\|Lec13]]/[[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/课程/Lec14-多模态大模型架构与前沿演进\|Lec14]]（共 10 讲）；[[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/课程/Lec05-GPU与TPU硬件架构及性能优化\|Lec05]]/[[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/课程/Lec06-GPU高性能编程：Kernels、Triton与XLA\|Lec06]]/[[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/课程/Lec07-分布式训练与并行策略\|Lec07]]/[[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/课程/Lec08-Scaling_Laws缩放定律与实验外推\|Lec08]] 与 [[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/作业/00-CS336五大作业实战总目录与实验室集群运行指南\|A1–A5 作业参考书]] 按阶段选读 |
| [[01-课程与知识笔记/04-大模型与Agent/07-多模态大模型/00-2026多模态四课精选总目录\|2026 多模态统一 14 讲]] | [[01-课程与知识笔记/04-大模型与Agent/07-多模态大模型/00-2026多模态四课精选总目录#第一篇 · 多模态表征、融合、VLM 理解与原生多模态（01–05）\|01–05 理解与融合]] · [[01-课程与知识笔记/04-大模型与Agent/07-多模态大模型/00-2026多模态四课精选总目录#第二篇 · 多模态生成：扩散、流匹配与大视觉模型（06–11）\|06–11 生成]] · [[01-课程与知识笔记/04-大模型与Agent/07-多模态大模型/00-2026多模态四课精选总目录#第三篇 · 多模态推理、交互 Agent 与世界模型前沿（12–14）\|12–14 推理与交互]] | **多模态专项补齐**：配合 CS336 [[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/课程/Lec14-多模态大模型架构与前沿演进\|Lec14]] 补齐融合/对齐/LMM/多模态 Agent、Diffusion/Flow Matching/MM-DiT/Flow-GRPO 与原生多模态前沿 |
| [[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测\|飞书「大模型研习社」]] | LLM、Agent 与多模态中文图解 | **按需补充速查**，不再作为主教材 |
| [DIY-LLM](https://datawhalechina.github.io/diy-llm/) | 大模型中文理论教材 | 核心章节已融合进本地 CS336 讲义，按需回查 |
| [[01-课程与知识笔记/04-大模型与Agent/01-数学与深度学习基础/00-知识地图\|数学基础与 PyTorch]] | 张量、自动微分、模型实现 | 卡在基础时查阅 |

已读过的主题，先用一个新例子说明机制、适用条件和一种失败情况。说得清楚就跳过。

CS336 的作业分配如下：

| 作业（本地均备好三层防剧透参考书） | 学习阶段 |
|---|---|
| [[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/作业/Assignment 1-Basics/A1-01-Unicode与字节级BPE分词器实战\|Assignment 1：Basics（4 篇）]] | 需要自己实现 BPE 与 Transformer 时选做 |
| [[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/作业/Assignment 2-Systems/A2-02-手写FlashAttention-2_Triton融合算子实战\|Assignment 2：Systems（3 篇）]] | 高性能计算阶段（FlashAttention-2 Triton / FSDP） |
| [[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/作业/Assignment 3-Scaling/A3-01-Chinchilla_IsoFLOPs幂律拟合与实验室集群外推实战\|Assignment 3：Scaling（1 篇）]] | 后续选学 |
| [[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/作业/Assignment 4-Data/A4-01-CommonCrawl正文提取、多级分类过滤与PII脱敏实战\|Assignment 4：Data（2 篇）]] | 配合 07 查数据清洗与 MinHash 去重，作业选做 |
| [[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/作业/Assignment 5-Alignment-RL/A5-02-On-Policy_GRPO全组件实现与双卡权重同步训练实战\|Assignment 5：Alignment & RL（3 篇）]] | 配合 06 理解 vLLM 评测、GRPO / Dr.GRPO 与 GSPO，作业选做 |

CS336 本身既涉及大模型实现，也涉及 GPU 性能优化与多机训练，因此需要拆成不同阶段学习，而不是一次性完成。
<!-- 原回复引用：turn746690view2 -->

### 2. Agent 工程与算法

| 课程 | 核心定位 |
|---|---|
| [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/课程目录\|Stanford CS329Z（本地 19 讲）]] | **主线主修**：Agent 架构设计、上下文、RAG、编排、记忆、安全、评测与主动式系统 |
| [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/课程目录\|CMU 11-768（本地 13 讲精读）]] | **主线主修**：与 CS329Z 同题配对，主学实证案例、失效分析与系统验证 |
| [[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测\|飞书「大模型研习社」]] | **按需补充**：6.2、6.3、第 11、12 章中文速查 |
| [Stanford CS329A](https://cs329a.stanford.edu/) | 进阶选读：Agent 自进化、反馈、搜索与验证 |
| [Datawhale Agentic RL Lab](https://github.com/datawhalechina/agentic-rl-lab) | 进阶选修：Agent 强化学习 |

测 `OmniDesk` 长短上下文折叠（或 `ModelScope 5.1` 事件增量归约）时可查 [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/02-大模型与上下文工程/note|P02 大模型与上下文工程]]，需要补充时再查 [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L03-长上下文与缓存/note|L03 长上下文与缓存]]。演练超时恢复时可查 [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/05-框架与编排/note|P05 框架与编排]]，需要补充时再查 [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/CMU 11-768/L15-编排与监控/note|L15 编排与监控]]，区分重新生成和重复写入。CS329A 作拓展。
<!-- 原回复引用：turn746690view3、turn746690view4 -->

需要建立的知识体系：

| 模块 | 知识点 |
|---|---|
| Agent 基础 | Agent Loop、ReAct、Tool Calling |
| Agent Harness | Hooks、Middleware、工具管理 |
| Context Engineering | 上下文压缩、Offload、Token Budget |
| Memory | 短期记忆、长期记忆、检索 |
| RAG | Embedding、召回、重排序、生成 |
| MCP | Host、Client、Server、Transport |
| Skills | 技能加载、复用、渐进式披露 |
| Agent Runtime | 状态管理、Sandbox、Checkpoint |
| Agent Eval | Benchmark、Trajectory、任务成功率 |
| Agent Training | SFT、RL、Rollout、Reward、Advantage |

优先工程、Harness 和 Eval。Agent Training 与自进化算法按需选读。

### 3. Python 后端与软件工程

| 学习顺序 | 学习内容 | 推荐资源 |
|---|---|---|
| 01 | [[01-课程与知识笔记/01-编程基础与开发工具/01-Python/Python\|Python 进阶]]、类型注解、装饰器 | Python 官方教程 |
| 02 | asyncio、线程、进程、GIL | 《流畅的 Python》相关章节 |
| 03 | [[01-课程与知识笔记/03-计算机系统基础/03-计算机网络/HTTP：客户端服务端交互概述\|HTTP]]、REST API、SSE | MDN |
| 04 | [[01-课程与知识笔记/02-后端开发与中间件/01-Web开发框架/FastAPI/FastAPI-Python类型提示\|FastAPI]]、Pydantic | [FastAPI](https://fastapi.tiangolo.com/zh/) |
| 05 | SQL、[[01-课程与知识笔记/02-后端开发与中间件/02-数据库/00-课程目录\|MySQL]]、事务、索引 | MySQL 官方文档 |
| 06 | ORM、连接池 | SQLAlchemy |
| 07 | [[01-课程与知识笔记/02-后端开发与中间件/03-缓存/00-课程目录\|Redis]]、缓存、限流 | Redis 官方文档 |
| 08 | MQ、异步任务 | [[01-课程与知识笔记/02-后端开发与中间件/04-消息队列/RabbitMQ/课程目录\|RabbitMQ]]、Celery |
| 09 | RPC、Protobuf | gRPC Python |
| 10 | [[01-课程与知识笔记/01-编程基础与开发工具/04-Linux/Linux\|Linux]]、Shell、[[01-课程与知识笔记/01-编程基础与开发工具/05-Git与GitHub/Git与GitHub\|Git 与 GitHub]] | [[01-课程与知识笔记/01-编程基础与开发工具/06-开发工具与工程素养/MIT-Missing-Semester-2026/课程目录\|MIT Missing Semester（本地 9 讲笔记）]] |
| 11 | Docker、Docker Compose | [[01-课程与知识笔记/02-后端开发与中间件/05-容器与部署/Docker与消息队列/课程目录\|Docker 与 Compose（本地选讲）]] · [官方文档](https://docs.docker.com/get-started/) |
| 12 | 测试、日志、异常处理 | pytest、Logging |

Missing Semester 主要解决开发工具、命令行、调试、性能分析及代码交付问题。Docker 需要结合官方教程和实际项目继续学习，不必再找一门大型运维课程。
<!-- 原回复引用：turn746690view1 -->

### 4. 计算机基础（第一轮）

这一轮以理解原理、满足应用开发和求职为目标。

| 学科 | 推荐主线与本地点查课程 | 当前学习重点 |
|---|---|---|
| 数据结构与算法 | 灵茶山艾府、Hello 算法 · [[01-课程与知识笔记/05-算法与ACM/00-开始这里\|本地三阶段题库]] | 使用 Python 刷题、Hot 100 / NeetCode 150 + 在线 ACM |
| 操作系统 | 小林《图解 OS》主线 + [[01-课程与知识笔记/03-计算机系统基础/02-操作系统/00-课程目录#小林图解主线 × CSAPP 核心 9 讲 × 南大/哈工大 OS 六阶段联动点查表\|CSAPP 核心 9 讲]] / [[01-课程与知识笔记/03-计算机系统基础/02-操作系统/哈工大and南大OS课程\|南大 × 哈工大 OS]] | 进程、线程与协程、锁与死锁、虚拟内存（降深度）、I/O 多路复用 `epoll` |
| 计算机网络 | 小林《图解网络》主线 + [[01-课程与知识笔记/03-计算机系统基础/03-计算机网络/湖科大and中科大计网课程\|中科大自顶向下 × 湖科大双课]] | HTTP/HTTPS、WS/SSE/RPC、TCP、UDP、DNS、IP/NAT（物理层跳过） |
| 数据库 | 小林 MySQL 主线 + [[01-课程与知识笔记/02-后端开发与中间件/02-数据库/02-MySQL查询与事务/课程目录\|黑马 MySQL 56 讲]] + [[01-课程与知识笔记/03-计算机系统基础/04-数据库系统/CMU-15-445-2024/课程目录\|CMU 15-445 索引事务专题]] | B+ 树索引、执行计划、事务隔离级别、MVCC、行锁与临键锁 |
| 分布式系统 | 基础概念（`MIT 6.5840` 留到实习后深入） | 超时、重试、幂等、Transactional Outbox、负载均衡 |
| 软件安全 | 结合后端与 Agent | 鉴权、授权、只读边界、密钥管理、容器隔离 |

不需要先学习 CSAPP 和计算机组成原理才能开始这些知识。

**实践项目**　按总导航轮换  [[02-项目实战笔记/PulseFeed/00-学习路线与进度|PulseFeed]]、[[02-项目实战笔记/OmniDesk/00-学习路线与进度|OmniDesk]]、[[02-项目实战笔记/OpsGuard-Agent/00-学习路线与进度|OpsGuard-Agent]] 以及 `WSDM 2027`、`ModelScope 5.1`。选一个项目或比赛，系统测量沿用对应的项目记录。

# 三、并行方向二 · Go 后端与基础设施开发

按 [[00-学习路线与求职/02-后端与计算机基础/资料速查/01-Go与中间件|GoClub 视频与 GoGuide 章节对照]] 选分集，练习和进度用 [[02-项目实战笔记/PulseFeed/00-学习路线与进度|PulseFeed（分两部分推进）]] 与 `OmniDesk (backend-go)`。[GoClub](https://goclub.space/docs/blog/go-backend-roadmap/) 定语法视频顺序，离线 `GoGuide` / `golang-guide` 查语法和并发。下表按主题查阅，原版 ep01–26 依次跟完，再学升级版 Part 0–6。

| 主题 | 对应资料 | 在 PulseFeed 验证 |
| --- | --- | --- |
| Go 基础 | 刘丹冰的函数、指针、切片、map、结构体和接口 | [[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/01-Go热身与跟练任务\|原版热身 D01–02]] 练中文正文边界和有序去重 |
| Web 与 SQL | 原版先看标准库和 PostgreSQL。升级版 Part 3 查 GeekHour 的 MySQL，Part 4 再看七米的 Gin 与 GORM | 原版 [[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/逐集精讲/ep01-注册、发帖与查询\|ep01 注册发帖]]、[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/逐集精讲/ep02-关注与游标分页\|ep02 关注翻页]]、[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/逐集精讲/ep03-第一次压测与慢查询\|ep03 慢查询]]，沿 net/http 和 pgx 跟到 PostgreSQL。升级时选 [[02-项目实战笔记/PulseFeed/02-PulseFeed升级实战/Part 3-整体架构设计/02-数据库Schema与双库索引设计\|Part 3-02 双库索引]] 或 [[02-项目实战笔记/PulseFeed/02-PulseFeed升级实战/Part 4-认证限流与内容发布实现/02-草稿乐观锁与幂等确认发布\|Part 4-02 草稿乐观锁]] 对照 |
| 缓存与队列 | 原版按需查 GeekHour 的 Redis，升级版 Part 5-02 再看枫枫知道的 RabbitMQ | 原版 [[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/逐集精讲/ep04-Redis 时间线与写扩散\|ep04–05 时间线]]、[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/逐集精讲/ep06-发帖事务与后台队列\|ep06–07 PG 任务队列]]。升级时对照 [[02-项目实战笔记/PulseFeed/02-PulseFeed升级实战/Part 5-推拉时间线-异步通知与只读Agent实现/01-推拉结合Timeline与二级水合缓存\|Part 5-01 推拉时间线]] 与 [[02-项目实战笔记/PulseFeed/02-PulseFeed升级实战/Part 5-推拉时间线-异步通知与只读Agent实现/02-热点点赞折叠与Outbox批量确认投递\|Part 5-02 Outbox 投递]] |
| 并发 | D08 时回看刘丹冰的并发分集，用 GoGuide 查同步和 channel | 原版 [[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/逐集精讲/ep08-并发 Worker 与优雅停机\|ep08 并发 Worker]]，指标与性能可查 [[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/逐集精讲/ep13-指标、仪表盘与性能分析\|ep13]]。升级时对照 [[02-项目实战笔记/PulseFeed/02-PulseFeed升级实战/Part 5-推拉时间线-异步通知与只读Agent实现/03-16分片SSE实时流与Nginx长连接治理\|Part 5-03 分片 SSE]]，沿一次连接断开检查清理过程 |

深入时沿同一案例补 MySQL 的 MVCC 和锁、缓存一致性、任务幂等、GMP 与 GC。需要跨语言调用时再看 RPC。性能分析和模型推理分开计时。

2027 年 2 月 15 日开始按实际项目证据投递，后续岗位以各自的开放和截止日期为准。

---

# 四、阶段三：AI Deployment Engineering（模型部署工程）

从手算首字延迟开始，按需选做 [[#本轮部署与推理实验|一次推理测量]]。以下部署课程留作长期选修，按硬件与岗位需要选择一门，再深入端云协同、模型格式和服务优化。

**云端部署入门**

**DeepLearning.AI**

[Fast & Efficient LLM Inference with vLLM](https://www.deeplearning.ai/courses/fast-and-efficient-llm-inference-with-vllm)

官方课程约1小时38分钟

- 模型部署
- Continuous Batching
- PagedAttention
- Prefix Caching
- 模型量化
- Benchmark

**端侧部署入门**

**Microsoft**

[Edge AI for Beginners](https://github.com/microsoft/edgeai-for-beginners)

官方提供中文学习材料

- SLM 小语言模型
- 本地模型部署
- 模型格式转换
- llama.cpp / MLX
- 模型优化
- 端侧 Agent

这两门课分别介绍云端推理服务和端侧 AI 部署的基本流程，非常适合从 AI 应用过渡到 AI Systems。
<!-- 原回复引用：turn854250search4、turn854250search5、turn854250search6 -->

### 需要掌握的部署技术

| 技术 | 作用 |
|---|---|
| Hugging Face Transformers | 模型加载与基础推理 |
| Ollama | 快速运行本地大模型 |
| llama.cpp | 本地高效推理与模型服务 |
| MLX-LM | Apple Silicon 本地推理 |
| vLLM | 高吞吐量推理服务 |
| ONNX Runtime | 通用模型跨平台部署 |
| Safetensors | 模型张量存储格式 |
| GGUF | llama.cpp 等生态使用的模型文件格式 |
| ONNX | 模型计算图交换格式 |
| Docker | 模型服务部署 |
| OpenAI-compatible API | 统一模型调用接口 |

这几种模型格式用途不同，并不是所有模型都需要先转换成 ONNX 或 GGUF。

### 第一个端云协同项目

```mermaid
flowchart TD
    A["现有 Python / Go Agent"] --> B["Model Gateway / Router<br/>统一接口、模型选择、超时、Fallback"]
    B --> C["云端 GPU<br/>vLLM"]
    B --> D["Mac mini<br/>llama.cpp / MLX"]
    C & D --> E["Benchmark：延迟、吞吐量、内存、准确率"]
```

完成这个项目，你就已经接触到了端侧 AI 和云端 AI 的应用及部署层。

但这还不代表你掌握了推理引擎研发，后面才开始深入系统底层。

# 五、阶段四：Computer Systems（计算机系统）

这是你作为非计算机本科学生，需要重点补齐的知识体系。

## 4.1 C/C++ 编程

**推荐主线课程：[Stanford CS106L — Standard C++ Programming](https://web.stanford.edu/class/cs106l/)**。

2026年秋季版涵盖现代 C++ 的容器、迭代器、指针、模板、移动语义、RAII 和智能指针等知识。
<!-- 原回复引用：turn854250search1 -->

| 顺序 | 内容 |
|---|---|
| 1 | C 基本语法、指针、结构体、malloc/free |
| 2 | C++ 基本语法、类、引用 |
| 3 | STL、Container、Iterator |
| 4 | RAII、智能指针 |
| 5 | 模板、Lambda、移动语义 |
| 6 | 多线程、Mutex、Atomic |
| 7 | CMake、Clang、GCC |
| 8 | GDB、LLDB、系统调试 |

CS106L 并不是零基础编程课。遇到不熟悉的 C++ 基础时，可以使用 [LearnCpp](https://www.learncpp.com/) 补充。

## 4.2 计算机核心课程（第二轮）

| 顺序 | 课程（本地讲义入口与官网） | 重点内容 |
|---|---|---|
| 1 | [[01-课程与知识笔记/03-计算机系统基础/01-计算机系统/CMU-CSAPP/课程目录\|CMU CSAPP / 15-213（本地 26 讲全）]] · [官网](https://csapp.cs.cmu.edu/) | 数据表示、汇编、Cache、内存、并发、程序性能（第二轮系统通读全课） |
| 2 | [[01-课程与知识笔记/03-计算机系统基础/02-操作系统/哈工大and南大OS课程\|南大 jyy × 哈工大 OS（本地 62 讲）]] · [OSTEP](https://pages.cs.wisc.edu/~remzi/OSTEP/) | 操作系统原理深化 |
| 3 | [MIT 6.1810](https://pdos.csail.mit.edu/6.S081/) | 操作系统实现、xv6 |
| 4 | [Stanford CS144](https://cs144.github.io/) | TCP/IP、网络编程、协议栈 |
| 5 | [[01-课程与知识笔记/03-计算机系统基础/04-数据库系统/CMU-15-445-2024/课程目录\|CMU 15-445（本地 26 讲全）]] · [官网](https://15445.courses.cs.cmu.edu/) | 数据库系统实现，选修 |

其中 CSAPP 尤其重要。

| CSAPP 章节 | 对推理工程的价值 |
|---|---|
| Ch 2：数据表示 | 浮点数、整数、模型量化 |
| Ch 3：机器级表示 | C/C++ 如何被转换成机器指令 |
| Ch 5：程序性能优化 | 算子优化 |
| Ch 6：存储器层次结构 | Cache、内存带宽 |
| Ch 7：链接 | 推理框架编译与动态库 |
| Ch 8：异常控制流 | 进程、信号 |
| Ch 9：虚拟内存 | 权重加载、mmap |
| Ch 10–11：I/O 与网络 | 模型服务、数据传输 |
| Ch 12：并发编程 | 多线程、运行时调度 |

优先完成 Data Lab、Cache Lab、Shell Lab、Malloc Lab。

操作系统和网络课程的完整实验可以逐步完成，不需要把所有实验做完才进入推理系统学习。

**计算机组成原理不单独作为必修课**，其必要内容由 CSAPP、并行计算和 GPU 体系结构课程补充。

> [!IMPORTANT] 端侧 AI 直通剪枝：拒绝“四大系统神课全刷完才碰推理”的超长前置陷阱
> 如果你的重心是 **端侧大模型推理（On-device AI）**，千万不要把 `CS106L + 全本 CSAPP + OSTEP + MIT 6.1810 + CS144 + CMU 15-418` 全部线性刷完（耗时往往超过一年）才开始学量化和推理引擎：
> - **端侧推理真正必修的底层前置（2.5 门核心）**：① **C 指针与现代 C++ 核心（`Stanford CS106L`）** → ② **本库 [[01-课程与知识笔记/03-计算机系统基础/01-计算机系统/CMU-CSAPP/课程目录|CMU CSAPP]] 的 4 个关键模块**（[[01-课程与知识笔记/03-计算机系统基础/01-计算机系统/CMU-CSAPP/课程目录#数据与程序表示|Ch2 / P002–004]] 整数与浮点表示 → 量化位宽底座；[[01-课程与知识笔记/03-计算机系统基础/01-计算机系统/CMU-CSAPP/课程目录#数据与程序表示|Ch3 & Ch5 / P005–010]] 机器指令与循环优化 + [[01-课程与知识笔记/03-计算机系统基础/01-计算机系统/CMU-CSAPP/课程目录#性能与存储器|Ch6 / P011–012]] 高速缓存 Cache 局部性 → 算子访存提速；[[01-课程与知识笔记/03-计算机系统基础/01-计算机系统/CMU-CSAPP/课程目录#链接、控制流与虚拟内存|Ch9 / P018–019]] 虚拟内存与 `mmap` → 权重零拷贝按需加载）→ ③ **`CMU 15-418` 前半部分**（SIMD 向量化、多线程同步与内存带宽，配本库 [[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/课程/Lec05-GPU与TPU硬件架构及性能优化|CS336 Lec05 Roofline]] 与 [[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/课程/Lec09-大模型推理加速与系统优化|Lec09 推理加速]]）。
> - **明确从端侧必修前置中拿掉**：`MIT 6.1810`（手写 xv6 操作系统内核）与 `Stanford CS144`（手写 TCP 协议栈）**不是端侧推理引擎研发的前置条件**，全部降为纯兴趣选修；打通上面三块后直接进入 **阶段六 `MIT 6.5940` 与阶段七 B 端侧源码三级跳**。

---
# 六、阶段五：分布式系统、并行计算、异构计算

这一阶段是整个学习路线中最重要的系统能力分叉点。

| 系统软件路线 | 高性能计算路线 |
|---|---|
| Go 为主 | C++ / Python 为主 |
| 操作系统 | 计算机体系结构 |
| 计算机网络 | 并行计算 |
| 分布式系统 | GPU 编程 |
| 云原生 | 异构计算 |
| 集群管理 | 算子优化 |
| 解决多台机器如何可靠协作的问题。 | 解决如何充分利用计算硬件的问题。 |

## 5A. 分布式系统

学习顺序：

| 课程或资源 | 学习内容 |
|---|---|
| 《数据密集型应用系统设计》DDIA | 可靠性、可扩展性、一致性 |
| [MIT 6.5840](https://pdos.csail.mit.edu/6.5840/) | MapReduce、Raft、复制、容错、分片 |
| [etcd](https://github.com/etcd-io/etcd) | 分布式一致性实践 |
| [Kubernetes](https://kubernetes.io/docs/tutorials/) | 容器编排、资源管理、服务调度 |

MIT 6.5840 是核心课程，其重点包括容错、复制和一致性，配套实验使用 Go。
<!-- 原回复引用：turn433844search2、turn433844search7 -->

这部分可以直接承接你的 Go 后端知识，不需要等待 C++ 学完。

分布式系统主要服务于云端 AI Platform、Agent Infra 和大规模推理服务。**它不是学习本地推理引擎的必要前置条件。**

## 5B. 并行计算与计算机体系结构

主线课程：[CMU 15-418 / 15-618 — Parallel Computer Architecture and Programming](https://www.cs.cmu.edu/~418/)。

这门课以 CSAPP 为先修基础，研究并行硬件和高效并行程序设计。
<!-- 原回复引用：turn854250search2 -->

需要重点掌握：

- 多核 CPU、GPU 架构、Cache 一致性、内存层次结构。
- SIMD、SIMT、向量化、OpenMP、多线程。
- 并行任务调度、同步、负载均衡、MPI。
- CUDA 基础、内存访问模式、带宽与性能分析。

Stanford CS149 可以作为替代课程，不需要两门都完整学习。

## 5C. GPU 编程与高性能计算

| 学习顺序 | 资源 | 内容 |
|---|---|---|
| 1 | [CUDA Programming Guide §1.2 编程模型](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html) | Thread、Block、Grid、Warp |
| 2 | [GPU MODE](https://github.com/gpu-mode/lectures) | GPU 性能分析与算子开发 |
| 3 | [Triton Tutorials](https://triton-lang.org/main/getting-started/tutorials/) | 使用 Triton 实现 GPU 算子 |
| 4 | Stanford [[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/作业/00-CS336五大作业实战总目录与实验室集群运行指南#2. Assignment 2 — Systems：单卡算子融合、显存重计算与多卡分布式并行（3 篇）\|CS336 Systems]] | FlashAttention、性能分析、分布式训练 |

建议亲自实现以下算子，而不是只看课程：

| 算子 | 学习目的 |
|---|---|
| Vector Add | GPU 编程基础 |
| Reduction | 并行归约 |
| Softmax | 数值稳定性与访存优化 |
| Matrix Multiplication | 分块、并行计算 |
| RMSNorm | LLM 常用算子 |
| Attention | 综合计算与内存优化 |

对于高性能推理岗位，你至少应该具备实现和优化简单算子的能力，但不必将专业 CUDA Kernel 研发作为唯一目标。

## 5D. 异构计算

异构计算不必再寻找一套非常庞大的独立课程，可以在前面的并行计算基础上，按照目标硬件分别学习。

| 硬件平台 | 专项知识 |
|---|---|
| 通用 CPU | C++、多线程、Cache |
| ARM CPU | NEON、SIMD |
| NVIDIA GPU | CUDA、Triton |
| Apple GPU | Metal、MLX |
| NPU | 厂商 Runtime、SDK、模型转换 |
| 多 GPU 集群 | NCCL、PCIe、NVLink、RDMA |

你要理解硬件的计算特征、内存结构及软件接口，不需要设计硬件电路。

---

# 七、阶段六：Efficient AI & LLM Inference Engineering

这是连接前面的通用计算机系统知识与 AI 专业知识的核心阶段。

## 核心课程：MIT 6.5940

**MIT 6.5940**

**TinyML and Efficient AI Computing**

2026 Fall

[课程官网、视频、讲义与实验](https://hanlab.mit.edu/course)

研究高效 AI 计算、模型压缩、模型部署以及训练和推理系统优化。

这门课最重要的作用，就是帮助你把已经学过的 C++、计算机体系结构、并行计算和大模型原理结合起来。

| 课程模块 | 学习优先级 |
|---|---|
| GPU Basics | 必学 |
| Pruning | 建议学 |
| Quantization | 必学 |
| Neural Architecture Search | 选修 |
| Knowledge Distillation | 建议学 |
| MCUNet / TinyML | 嵌入式方向选修 |
| TinyEngine | 重点学习 |
| LLM Quantization and Deployment | 必学 |
| Long Context LLM | 必学 |
| Distributed Training | 云端重点 |
| Efficient Inference in Production | 云端重点 |

2026 年版正式设置了五项实验。
<!-- 原回复引用：turn854250search0 -->

**MIT 6.5940 实验清单**（0/5）

- [ ] **Lab 1 · GPU Basics** — 优先完成
- [ ] **Lab 2 · Pruning** — 建议完成
- [ ] **Lab 3 · Neural Architecture Search** — 选做
- [ ] **Lab 4 · Quantization** — 优先完成
- [ ] **Lab 5 · LLM Deployment on Laptop** — 优先完成

## 需要建立的 AI 推理知识体系

| 模块 | 核心知识 |
|---|---|
| 模型架构 | Transformer、GQA、MQA、MoE |
| 推理流程 | Prefill、Decode、Sampling |
| Attention 优化 | FlashAttention |
| 缓存优化 | KV Cache、Prefix Cache、KV Cache Quantization |
| 数值精度 | FP32、FP16、BF16、FP8、INT8、INT4 |
| 量化算法 | PTQ、QAT、AWQ、GPTQ、SmoothQuant |
| 模型压缩 | 剪枝、稀疏化、蒸馏 |
| 推理加速 | Speculative Decoding |
| 内存管理 | mmap、内存池、内存布局、零拷贝 |
| 性能模型 | Roofline、Compute-bound、Memory-bound |
| 性能指标 | TTFT、TPOT、Tokens/s、Peak Memory |

完成这一阶段之后，你才真正拥有云端推理和端侧推理的共同专业基础。

---

# 八、阶段七 A：云端 AI Systems 与 AI Infra

云端 AI Infra 里面，我建议你优先发展两个方向。

## 7A.1 AI Platform & Agent Infrastructure

这部分是你从 Go 后端自然延伸的方向。

| 技术模块 | 技术栈 |
|---|---|
| 模型网关 | LiteLLM、Higress |
| Agent Runtime | Harness、任务编排、Worker |
| 持久化执行 | Temporal、Checkpoint |
| 安全隔离 | Docker、Agent Sandbox、Cgroups |
| 模型服务化 | KServe、Ray Serve |
| 资源调度 | Kubernetes、GPU Scheduling |
| 弹性扩缩容 | Autoscaling、HPA |
| 可观测性 | Prometheus、Grafana、OpenTelemetry |
| 高可用 | 负载均衡、故障恢复、容灾 |

推荐项目：

[Higress](https://github.com/higress-group/higress)、[Temporal](https://github.com/temporalio/temporal)、[Ray](https://github.com/ray-project/ray)、[Agent Sandbox](https://github.com/kubernetes-sigs/agent-sandbox)。

这部分可以在你还没有深入 CUDA 和 C++ 的时候开始学习。

## 7A.2 云端大模型推理系统

核心课程：[Stanford CS349E — Efficient ML Inference at Scale](https://cs349e.github.io/)。

这是2026年秋季开设的研究生课程，主要研究大规模分离式推理系统、异构硬件、低延迟和高吞吐服务。
<!-- 原回复引用：turn433844search5 -->

| 学习模块 | 具体知识 |
|---|---|
| 请求调度 | Continuous Batching、Chunked Prefill |
| 内存管理 | PagedAttention、KV Cache |
| 缓存复用 | Prefix Caching |
| 推理并行 | Tensor Parallelism、Pipeline Parallelism |
| MoE 推理 | Expert Parallelism |
| GPU 通信 | NCCL、AllReduce、AllGather |
| 高速互联 | PCIe、NVLink、RDMA |
| 分离式推理 | Prefill/Decode Disaggregation |
| 在线服务 | 高并发、限流、负载均衡 |
| 性能优化 | 延迟、吞吐量、服务成本 |

源码学习顺序：

1. **Nano-vLLM**：轻量化推理引擎，理解调度与缓存。[GitHub](https://github.com/GeeeekExplorer/nano-vllm)
2. **vLLM**：工业级推理系统。[GitHub](https://github.com/vllm-project/vllm)
3. **SGLang**：缓存复用、结构化生成、推理优化。[GitHub](https://github.com/sgl-project/sglang)
4. **TensorRT-LLM**：NVIDIA GPU 高性能推理。[GitHub](https://github.com/NVIDIA/TensorRT-LLM)
5. **vLLM Production Stack**：生产环境模型服务与资源管理。[GitHub](https://github.com/vllm-project/production-stack)

其中 Nano-vLLM 和 vLLM 作为主线，其他框架作为对照与进阶资源。

# 九、阶段七 B：端侧 AI Systems

这一阶段首先以你的 Apple Silicon Mac 作为端侧实验平台，配合实验室 GPU 节点完成训练后量化校准与精度对照。

## 端侧 AI 免绕弯直通路径

```mermaid
flowchart LR
    S0["Step 0 · 赛题先行借力<br/>ModelScope 5.1 接入本机<br/>llama.cpp / MLX / PolyStrata<br/>产出首份端侧 TTFT 与降本报告"] --> S1["Step 1 · 部署与格式破冰<br/>Microsoft Edge AI for Beginners<br/>Safetensors / GGUF / ONNX<br/>跑通端云协同网关"]
    S1 --> S2["Step 2 · 精准系统底座<br/>CS106L 现代 C++<br/>CSAPP 四大核心章 (浮点/优化/Cache/mmap)<br/>CMU 15-418 SIMD 与多线程"]
    S2 --> S3["Step 3 · 量化与压缩王牌课<br/>MIT 6.5940 (Lab 1 / 4 / 5)<br/>GPU 跑 AWQ / GPTQ / SmoothQuant<br/>对比 GGUF 精度—延迟—内存"]
    S3 --> S4["Step 4 · 推理引擎源码三级跳<br/>llama2.c (700行纯C)<br/>→ TinyChat Tutorial (NEON/SIMD算子)<br/>→ llama.cpp / GGML & 主流端侧框架对比"]
```

1. **Step 0 · 投递前顺手攒下第一份端侧真机证据**：无需等底层课学完，直接在 `ModelScope 5.1`（端侧低并发常驻 Personal Agent）对照实验中，把模拟接口替换为 Mac 本机运行的 `llama.cpp` / `MLX-LM` / `PolyStrata` 量化小模型，固定 `concurrency=1` 实测 **首字延迟（TTFT）、解码吞吐（TPOT）、峰值内存与 80%+ Token 节省率**。
2. **Step 1 · 部署与模型格式破冰**：跟微软 [Edge AI for Beginners](https://github.com/microsoft/edgeai-for-beginners) 理清 `Safetensors`、`GGUF`、`ONNX` 的适用边界，跑通本地量化推理服务与端云路由降级。
3. **Step 2 · 最小必要 C++ 与硬件访存底座**：只攻克 `CS106L`、`CSAPP` 四个推理相关章节与 `CMU 15-418` 的 SIMD/多线程/带宽模型，跳过 `MIT 6.1810` 与 `CS144`。
4. **Step 3 · `MIT 6.5940` + 真实量化消融实验**：精学 `MIT 6.5940` 量化、剪枝蒸馏与长文本 KV 压缩（优先做完 `Lab 1 / Lab 4 / Lab 5`），用 GPU 节点跑通一次 **`FP16` vs `INT8 SmoothQuant` vs `INT4 AWQ/GPTQ/GGUF`** 的困惑度/任务准确率、延迟与内存三维对比表。
5. **Step 4 · 源码三级跳 + 工业界移动端推理框架视野**：按下方 **`llama2.c` → `TinyChat Tutorial` → `llama.cpp (GGML)`** 逐级动手写算子优化；同时建立国内大厂与移动端主流 Runtime 的横向架构认知——除桌面/通用端侧的 `llama.cpp`、`MLX`、`ONNX Runtime` 外，理解移动端常用的阿里 **[MNN](https://github.com/alibaba/MNN)**、Meta **[ExecuTorch](https://github.com/pytorch/executorch)**、腾讯 `ncnn` 以及手机/车机 NPU 侧的 **高通 `QNN` / Apple `Core ML`** 各自解决的图优化与异构后端适配问题（深入吃透 `llama.cpp` 一套源码，其余掌握架构分工即可）。

```mermaid
flowchart TD
    A["Mac mini / Apple Silicon（假设为 M 系列）<br/>端侧 AI 实验设备"]
    B["CPU<br/>ARM · NEON · SIMD"]
    C["GPU<br/>Metal · MLX"]
    D["推理引擎<br/>llama.cpp · GGML · TinyChatEngine"]
    E["性能优化<br/>量化 · KV Cache · 内存 · 多线程 · 算子"]
    A --> B & C
    B & C --> D --> E
```

## 开源项目学习顺序

| 项目 | 学习目的 |
|---|---|
| [MLX-LM](https://github.com/ml-explore/mlx-lm) | 本地模型部署与量化 |
| [llama2.c](https://github.com/karpathy/llama2.c) | 从最小 C 实现理解完整 Transformer 推理 |
| [TinyChat Tutorial](https://github.com/mit-han-lab/tinychat-tutorial) | 矩阵乘法、循环展开、多线程、SIMD |
| [TinyChatEngine](https://github.com/mit-han-lab/TinyChatEngine) | 低比特推理引擎 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | 成熟的端侧推理 Runtime |
| [MLX](https://github.com/ml-explore/mlx) | Apple Silicon 计算框架 |
| [Metal 官方示例](https://developer.apple.com/documentation/metal/metal-sample-code-library) | GPU 算子与计算后端 |

TinyChat Tutorial 尤其适合将前面的 CSAPP、C/C++ 和并行计算应用到实际推理优化中。它要求实现多线程、循环展开与 SIMD 优化，并观察端到端推理性能的变化。
<!-- 原回复引用：turn433844search4 -->

## 实践项目路线

| 版本 | 项目内容 |
|---|---|
| V1 | 部署本地量化大模型 |
| V2 | 对比 CPU、GPU 和不同量化精度 |
| V3 | 从零实现 Mini Inference Engine |
| V4 | 优化 CPU 矩阵乘法 |
| V5 | 实现基础 KV Cache 或缓存量化 |
| V6 | 修改 llama.cpp 某一模块并验证性能 |
| V7 | 集成到端云协同 Agent 系统 |

到这一阶段，你主要对应的岗位就是端侧推理引擎工程师、端侧 AI Infra 工程师、模型部署与优化工程师。

---

# 十、阶段七 C：嵌入式 AI

> [!WARNING] 岗位边界提醒：先吃透端侧推理与量化，暂缓传统嵌入式 BSP（`Bootlin / U-Boot / 设备树`）
> 企业招聘中，**「端侧 AI 推理/算法优化岗」**（核心考察 INT4/INT8/FP8 量化校准、KV Cache 压缩、ARM NEON / Metal / CUDA / NPU 算子加速，以及 `llama.cpp / MNN / ExecuTorch / TensorRT` 推理引擎）与 **「传统嵌入式系统开发岗」**（考察 `U-Boot` 引导、`Buildroot/Yocto`、设备树 `Device Tree` 与 Linux 内核驱动）是两条职责分明的岗位线。
> **执行原则**：先把精力和产出全部集中在上面的 **阶段六 `MIT 6.5940` + 阶段七 B（Mac 端侧推理与 GPU 量化对照）**；本节的 `Bootlin Embedded Linux`、`U-Boot` 与设备树**一律延后**，仅在未来明确拿到机器人、智能汽车或边缘硬件板端适配需求时再按需选学。

这就是今天讨论的另一条路线需要额外加入的部分。

端侧 AI 和嵌入式 AI 有很大交集，但不完全相同。Mac 上的本地大模型属于端侧 AI，却不一定属于通常意义上的嵌入式开发。

如果未来希望进入汽车、机器人、工业设备和智能硬件公司，那么还需要补充设备端软件系统。

```mermaid
flowchart TD
    A["已有端侧 AI 基础<br/>C++ · 模型部署 · 量化 · Runtime"]
    B["Embedded Linux<br/>Bootlin Embedded Linux"]
    C["设备端推理与硬件适配<br/>Jetson · TensorRT · NPU SDK"]
    D["嵌入式 AI 应用<br/>机器人 · 智能汽车 · 工业视觉 · 智能终端"]
    A --> C --> D
    B -.-> D
```

## 7C.1 Bootlin Embedded Linux

**Embedded Linux System Development**

[课程官网及公开实验材料](https://bootlin.com/training/embedded-linux/)

Bootlin 提供嵌入式 Linux 的课程讲义、实验说明及实验数据，正式培训是付费的，但公开材料可以用于自学。
<!-- 原回复引用：turn746690view0 -->

| 知识 | 你的学习深度 |
|---|---|
| ARM 体系结构 | 掌握软件相关基础 |
| 交叉编译 | 熟练 |
| Toolchain | 掌握 |
| Linux Kernel | 理解内核与用户空间关系 |
| U-Boot | 理解设备启动流程 |
| Root Filesystem | 掌握基本构建 |
| Buildroot | 能够构建简单系统 |
| Device Tree | 能够理解和修改基本配置 |
| Embedded Linux 调试 | 重点掌握 |
| Linux 驱动 | 基础概念，按需深入 |
| Yocto | 根据实际岗位选学 |
| BSP | 了解作用即可 |

你不必成为嵌入式 Linux 内核或驱动工程师。学习这些知识的目的，是具备在真实设备上部署、适配和调试 AI 模型的能力。

## 7C.2 NVIDIA Jetson AI Lab

**Jetson AI Lab**

[官方学习教程](https://www.jetson-ai-lab.com/tutorials/)

面向机器人与边缘设备的实际 AI 部署，涵盖本地语言模型、视觉语言模型、性能测试、TensorRT 和量化优化。
<!-- 原回复引用：turn433844search0；原回复配图：NVIDIA Jetson Orin Nano Super developer kit embedded AI board -->

学习顺序：

| 模块 | 技术栈 |
|---|---|
| 设备环境 | JetPack、Embedded Linux |
| 工程部署 | SSH、Docker、设备环境管理 |
| 通用模型部署 | PyTorch、ONNX Runtime |
| GPU 推理 | CUDA、TensorRT |
| 大模型推理 | llama.cpp、TensorRT Edge-LLM 等 |
| 视觉模型 | Detection、Segmentation、VLM |
| 摄像头与视频 | OpenCV、GStreamer |
| 多模态应用 | ASR、LLM、VLM、TTS |
| 性能优化 | 延迟、内存、功耗、温度 |

这部分建议以后有真实 Jetson 开发板或远程设备时再完成实验。现在不需要为了学习路线而购买硬件。

## 7C.3 其他嵌入式平台

| 目标设备 | 需要额外学习 |
|---|---|
| NVIDIA Jetson | JetPack、CUDA、TensorRT |
| 瑞芯微设备 | RKNN、RKLLM、NPU Runtime |
| 高通移动平台 | QNN、Android NDK、JNI |
| Apple 设备 | Core ML、Metal、MLX |
| 工业物联网 | MQTT、Modbus、OPC UA |
| 机器人 | ROS2、传感器数据、任务通信 |
| MCU | FreeRTOS、CMSIS-NN、TinyML |

不需要同时掌握这些设备。选定一类硬件后再学习对应的 SDK。

尤其是 MCU、FreeRTOS 和单片机，不属于你当前以大模型推理为主的必修路线。

---

# 十一、长期进阶选修

| 方向 | 推荐课程或项目 | 是否必修 |
|---|---|---|
| AI Compiler | [Machine Learning Compilation](https://mlc.ai/summer22-zh/) | 否 |
| 深度学习框架 | [CMU 10-414 / 10-714](https://dlsyscourse.org/) | 否 |
| 分布式训练 | PyTorch Distributed、Megatron、DeepSpeed | 根据岗位 |
| 高级 CUDA 算子 | GPU MODE、PMPP 教材 | 根据岗位 |
| Agent Training | [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/课程目录#CMU 录像与课件\|CMU 11-768]]、Agentic RL Lab | 根据研究兴趣 |
| 端云协同 | KubeEdge、模型路由、边缘计算 | 综合进阶 |
| TinyML | MIT 6.5940 相关专题 | 根据设备 |

AI Compiler 主要研究计算图、IR、算子融合、代码生成和不同硬件的适配。如果未来确定做 MLIR、TVM 或 NPU 编译器，再系统深入。

电子工程、模拟电路、数字电路、PCB、FPGA、芯片设计都不纳入你的主线。

# 十二、完整课程学习 Checklist

这份长期目录用于选课，勾选项保留作参考。当前进度分别看 [[01-课程与知识笔记/05-算法与ACM/00-开始这里|原题卡和复习]]、[[02-项目实战笔记/PulseFeed/01-Murmur原版跟练/00-原版学习地图与进度|原版地图]]、[[00-学习路线与求职/03-LLM与Agent/01-并行学习总表#建议学习顺序|并行总表自测]] 和 [[00-学习路线与求职/04-项目与求职/01-五个项目与知识点对照#按问题选一个项目|项目记录]]，无需重复打卡。

**AI Systems & Inference Engineering**（0 / 62）

**并行方向一 · AI 应用与 Agent**（0/11）

与下方 Go 同步，按并行总表选课，飞书按需补充。

- [ ] [[01-课程与知识笔记/01-编程基础与开发工具/01-Python/Python|Python]] 工程化
- [ ] [[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/课程/00-CS336课程总目录与知识依赖地图|Stanford CS336]] 核心 10 讲（[[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/课程/00-CS336课程总目录与知识依赖地图#二、14 讲专题讲义总览与原片映射表|Lec01–04]]、[[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/课程/00-CS336课程总目录与知识依赖地图#二、14 讲专题讲义总览与原片映射表|Lec09–14]]，主修；[[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/作业/00-CS336五大作业实战总目录与实验室集群运行指南#1. Assignment 1 — Basics：从零手搓现代大模型全栈基座（4 篇）|A1]] 按需对照）
- [ ] [[01-课程与知识笔记/04-大模型与Agent/07-多模态大模型/00-2026多模态四课精选总目录|2026 多模态统一 14 讲]]（[[01-课程与知识笔记/04-大模型与Agent/07-多模态大模型/00-2026多模态四课精选总目录#第一篇 · 多模态表征、融合、VLM 理解与原生多模态（01–05）|01–05 理解与融合]] · [[01-课程与知识笔记/04-大模型与Agent/07-多模态大模型/00-2026多模态四课精选总目录#第二篇 · 多模态生成：扩散、流匹配与大视觉模型（06–11）|06–11 生成]] · [[01-课程与知识笔记/04-大模型与Agent/07-多模态大模型/00-2026多模态四课精选总目录#第三篇 · 多模态推理、交互 Agent 与世界模型前沿（12–14）|12–14 推理与交互]]。投递前先读 01–05、12–13）
- [ ] [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/课程目录|Stanford CS329Z]]（19 讲，Agent 架构设计主修）
- [ ] [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/课程目录#CMU 录像与课件|CMU 11-768]]（13 讲精读，Agent 案例与验证主修）
- [ ] [[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测|飞书]] LLM / Agent / 多模态按需补充（含 CS329A 选读）
- [ ] [[01-课程与知识笔记/02-后端开发与中间件/01-Web开发框架/FastAPI/FastAPI-Python类型提示|FastAPI]] + [[01-课程与知识笔记/02-后端开发与中间件/02-数据库/00-课程目录|MySQL]] + [[01-课程与知识笔记/02-后端开发与中间件/03-缓存/00-课程目录|Redis]] + [[01-课程与知识笔记/02-后端开发与中间件/04-消息队列/RabbitMQ/课程目录|MQ]] + RPC
- [ ] OSTEP / [[01-课程与知识笔记/03-计算机系统基础/02-操作系统/00-课程目录|小林 OS]] 第一轮
- [ ] [[01-课程与知识笔记/03-计算机系统基础/03-计算机网络/湖科大and中科大计网课程|计算机网络：自顶向下方法]] / 小林网络
- [ ] 灵茶山艾府 + [[01-课程与知识笔记/05-算法与ACM/00-开始这里|LeetCode]]
- [ ] [[01-课程与知识笔记/01-编程基础与开发工具/06-开发工具与工程素养/MIT-Missing-Semester-2026/课程目录|MIT Missing Semester]] + [[01-课程与知识笔记/02-后端开发与中间件/05-容器与部署/Docker与消息队列/课程目录|Docker]]
- [ ] [[01-课程与知识笔记/06-论文精读/00-论文阅读索引|17 篇核心论文]]按主题精读（选读）

**并行方向二 · Go 后端**（0/6）

与上方 Python 和 Agent 同步，实践跟 `PulseFeed` 与 `OmniDesk (backend-go)`。

- [ ] 按 [[01-课程与知识笔记/01-编程基础与开发工具/02-Go语言/Go语言基础与并发/课程目录|GoClub]] 视频学语法，用 GoGuide 核对类型与方法
- [ ] 七米 [[01-课程与知识笔记/02-后端开发与中间件/01-Web开发框架/Gin与GORM/课程目录|Gin、GORM]] 与原版 net/http、pgx 的对应关系
- [ ] 用 SQL 验证分页与索引，比较 [[01-课程与知识笔记/02-后端开发与中间件/03-缓存/00-课程目录|Redis]] 时间线
- [ ] 理解 [[01-课程与知识笔记/02-后端开发与中间件/04-消息队列/RabbitMQ/课程目录|RabbitMQ]] 与原版任务表，验证失败恢复
- [ ] Go 并发、运行时与 Worker 故障实验
- [ ] `PulseFeed` / `OmniDesk` Go 侧与 Python 侧对照

**Stage 3 · AI Deployment**（0/6）

[[#本轮部署与推理实验|服务复现和推理测量]] 已在 OmniDesk 记录过就跳过，下面六项按长期进度记录。

- [ ] DeepLearning.AI vLLM 专项课程
- [ ] Microsoft Edge AI for Beginners
- [ ] Hugging Face 模型部署
- [ ] llama.cpp / MLX-LM 基础
- [ ] ONNX Runtime 基础
- [ ] 端云模型部署实验

**Stage 4 · Computer Systems**（0/6）

系统基础

- [ ] C 基础 + Stanford CS106L
- [ ] [[01-课程与知识笔记/03-计算机系统基础/01-计算机系统/CMU-CSAPP/课程目录|CMU CSAPP]]
- [ ] OSTEP 第二轮
- [ ] MIT 6.1810 核心实验
- [ ] Stanford CS144
- [ ] [[01-课程与知识笔记/03-计算机系统基础/04-数据库系统/CMU-15-445-2024/课程目录|CMU 15-445]] 选修

**Stage 5A · 分布式系统**（0/4）

系统软件专项

- [ ] DDIA
- [ ] MIT 6.5840
- [ ] etcd
- [ ] Kubernetes

**Stage 5B · 并行与异构计算**（0/5）

高性能计算专项

- [ ] CMU 15-418
- [ ] CUDA Programming
- [ ] GPU MODE
- [ ] Triton
- [ ] [[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/作业/00-CS336五大作业实战总目录与实验室集群运行指南#2. Assignment 2 — Systems：单卡算子融合、显存重计算与多卡分布式并行（3 篇）|CS336 Systems]]

**Stage 6 · Efficient AI**（0/4）

推理共同基础

- [ ] MIT 6.5940
- [ ] 模型量化、剪枝、蒸馏
- [ ] KV Cache 与推理优化
- [ ] 性能评估与 Benchmark

**Stage 7A · 云端 AI Infra**（0/6）

专业方向

- [ ] Stanford CS349E
- [ ] Nano-vLLM
- [ ] vLLM / SGLang
- [ ] PyTorch Distributed / NCCL
- [ ] Ray / KServe
- [ ] 高并发推理服务项目

**Stage 7B · 端侧 AI Infra**（0/7）

专业方向

- [ ] llama2.c
- [ ] TinyChat Tutorial
- [ ] TinyChatEngine
- [ ] llama.cpp / GGML
- [ ] MLX / Metal
- [ ] ARM / NEON
- [ ] Mac mini 推理优化项目

**Stage 7C · 嵌入式 AI**（0/7）

设备端专项

- [ ] Bootlin Embedded Linux
- [ ] 交叉编译 / Buildroot / Device Tree
- [ ] NVIDIA Jetson AI Lab
- [ ] ONNX / TensorRT
- [ ] 视觉与多模态部署
- [ ] NPU SDK（按设备）
- [ ] 真实设备 AI 项目

# 十三、课程的知识依赖关系

这张图与前面的求职时间线不同，它表示各门课程之间的知识关系。

```mermaid
flowchart TD
    A["LLM + Agent 四条主线<br/>CS336 + 2026 多模态 + CS329Z + CMU 11-768 · 飞书按需补充"]
    B["Backend Engineering<br/>Go · SQL · Redis · MQ · RPC"]
    C["AI Deployment<br/>vLLM Course · Microsoft Edge AI"]
    D["Computer Systems<br/>CS106L · CSAPP · OS · Network"]
    E["Distributed Systems<br/>MIT 6.5840 · DDIA<br/>Kubernetes"]
    F["Parallel Computing<br/>CMU 15-418 · CUDA<br/>CS336 Systems"]
    G["Efficient AI Systems<br/>MIT 6.5940"]
    H["Cloud AI Infra<br/>CS349E · vLLM<br/>NCCL · Serving"]
    I["On-device AI<br/>llama.cpp · MLX<br/>Runtime · Metal"]
    J["Embedded AI<br/>Bootlin · Jetson<br/>TensorRT · NPU"]
    A --> C --> D
    B -.-> D
    D --> E & F
    F --> G
    E --> H
    G --> H & I & J
```

推荐的学习依赖关系。分布式系统可以在学完 Go、操作系统与网络后提前学习，并不要求等待整个 CSAPP 完成。

# 十四、秋招前与工作后的时间安排

| 时间节点 | 优先目标 |
| --- | --- |
| 2026.12.23–2027.02.14 | 按掌握程度练算法，Go 随项目学习，以 CS336 + 2026 多模态 + CS329Z + CMU 11-768 并行学 LLM 与 Agent（飞书按需补充）。项目实验另选已有记录准备演示和简历。06–08 按需查阅 |
| 2027.02.15 起 | 开始投递，按面试反馈继续改进项目 |
| 获得暑期实习 Offer 后 | 深入端云部署，继续 C++、CSAPP |
| 2027年秋招前 | 尽可能完成一个有深度的推理优化项目 |
| 工作后第一阶段 | 并行计算、MIT 6.5940、推理引擎 |
| 工作后第二阶段 | 云端分布式推理或嵌入式 AI 专业化 |

实际上，暑期实习期间能够投入自学的时间可能有限。因此秋招之前不应该同时要求自己精通 vLLM、llama.cpp、CUDA、Embedded Linux 和 Jetson。

**选择一个框架、一个平台、一个性能问题深入研究，比完成十个框架的部署 Demo 更有价值。**

# 十五、最终课程精简版

如果将整个学习路线中最重要的课程提取出来，得到以下核心书单和课单。

| 阶段 | 核心课程 | 领域 |
|---|---|---|
| 1 | [[01-课程与知识笔记/04-大模型与Agent/02-大模型原理与实现/CS336/课程/00-CS336课程总目录与知识依赖地图\|Stanford CS336]]（14 讲，投递前主修 10 讲） | **主线**：大模型底层原理、推理、后训练与多模态 |
| 1 | [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/Stanford CS329Z/课程目录\|Stanford CS329Z]]（19 讲） | **主线**：Agent 架构设计与工程取舍 |
| 1 | [[01-课程与知识笔记/04-大模型与Agent/04-Agent进阶课程/课程目录#CMU 录像与课件\|CMU 11-768]]（13 讲精读） | **主线**：Agent 实证案例、失效分析与验证 |
| 1 | [[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测\|飞书]] LLM、Agent 与多模态 | 按需补充中文速查 |
| 1 | Stanford CS329A | 选读 Agent 自进化 |
| 1 | [[01-课程与知识笔记/02-后端开发与中间件/01-Web开发框架/FastAPI/FastAPI-Python类型提示\|FastAPI]] | Python 后端 |
| 1 | OSTEP | 操作系统 |
| 1 | [[01-课程与知识笔记/03-计算机系统基础/03-计算机网络/湖科大and中科大计网课程\|计算机网络：自顶向下方法]] | 网络基础 |
| 1 | [[01-课程与知识笔记/01-编程基础与开发工具/06-开发工具与工程素养/MIT-Missing-Semester-2026/课程目录\|MIT Missing Semester]] | 开发工具与工程化 |
| 2 | [[00-学习路线与求职/02-后端与计算机基础/资料速查/01-Go与中间件\|GoClub 视频主线，GoGuide 文档辅助]] | Go 后端与 `PulseFeed` / `OmniDesk` 实践 |
| 3 | DeepLearning.AI vLLM | 云端部署 |
| 3 | Microsoft Edge AI | 端侧部署 |
| 4 | Stanford CS106L | C++ |
| 4 | [[01-课程与知识笔记/03-计算机系统基础/01-计算机系统/CMU-CSAPP/课程目录\|CMU CSAPP]] | 计算机系统 |
| 4 | MIT 6.1810 | 操作系统实现 |
| 4 | Stanford CS144 | 网络实现 |
| 5 | MIT 6.5840 | 分布式系统 |
| 5 | CMU 15-418 | 并行计算 |
| 5 | GPU MODE | GPU 编程 |
| 6 | MIT 6.5940 | 高效 AI 计算 |
| 7 | Stanford CS349E | 云端推理系统 |
| 7 | TinyChat Tutorial | 端侧推理优化 |
| 7 | Bootlin Embedded Linux | 嵌入式系统 |
| 7 | Jetson AI Lab | 嵌入式 AI 部署 |
| 选修 | Machine Learning Compilation | AI Compiler |

---

# 十六、最终职业定位

```mermaid
flowchart TD
    A["Python<br/>AI Application / Agent Engineer"]
    B["Go + Python<br/>Backend Engineer / Agent Infra / AI Platform"]
    C["Python + Go + C++<br/>AI Systems & Inference Engineer"]
    D["云端 AI<br/>分布式推理、AI Infra"]
    E["端侧 AI<br/>推理引擎、异构计算"]
    F["嵌入式 AI<br/>智能硬件、设备部署"]
    A & B --> C
    C --> D & E & F
```

这份整合路线的主要调整，是增加了模型部署过渡阶段、现代 C++ 专项课程，以及 Embedded Linux 和 Jetson 实战路线；同时保留了原有的分布式系统、并行计算、高性能推理与 Agent 课程。

我核对了主要新增课程的公开教学安排，但没有实际运行全部实验。Mac mini 的具体配置仍未确定，CUDA、多 GPU 和真实嵌入式设备实验需要额外环境，部分高校课程的作业也可能限制校外访问。

**我建议你把这份规划作为未来两到三年的技术发展总纲。**

算法独立练，Go 和中间件跟着后端项目学。AI 部分以 **CS336 + 2026 多模态 + CS329Z + CMU 11-768** 并行推进，飞书按需补充，项目实验单独验证，Python 随用随查。之后按岗位需要深入模型部署、计算机系统与高效推理，再选云端、端侧或嵌入式方向。

这样既保留了你当前的就业机会，也能够逐渐建立从 AI 应用层一直到 AI 计算层的完整软件系统研发能力。
