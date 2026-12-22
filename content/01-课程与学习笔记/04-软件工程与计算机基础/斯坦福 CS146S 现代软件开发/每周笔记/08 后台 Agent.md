# 第 8 周｜后台 Agent

2026 年 11 月 10 日课堂主题是异步运行 Agent，11 月 12 日由 Cloudflare 的 Rajesh Bhatia 客座。依据两堂课的正式幻灯与课程指定工程案例整理。2026 年 12 月 11 日匿名读取两份课件。客座案例的结果来自幻灯中的演练记录。 [课程日历](https://docs.google.com/document/d/1W11sWBigWIsi9wVIhhFx3wajIEnP0Qfb-ei8Ecf5VKU/edit) · [11 月 10 日课堂幻灯](https://docs.google.com/presentation/d/1R8Pr3RNAFQiw8mHKbXopOhxi_h9zuEeUKrJkxCZ5Fio/edit) · [Rajesh 客座幻灯](https://off-the-laptop.rajesh.workers.dev/) · [Cloudflare OS](https://blog.cloudflare.com/how-we-use-ai-with-cloudflare-os/)

## 把一次对话变成一份能交付的任务

交互式协作中，开发者随时补充上下文，补依赖、换分支或直接执行检查。后台执行将这些责任分给任务入口、运行环境和验证环节，开发者关闭客户端之后任务仍然有身份、进度和产物。异步描述的是用户与任务的时间关系。一个异步任务完全可以由一个 Agent 完成，同一套系统也可以并行执行多份异步任务。

入口宜把原始消息转成可执行的任务单，至少记录任务来源、仓库、基准提交、目标行为、允许改动的范围、验收方式和负责人。聊天原文与工单附件用来提供上下文，实际操作由运行端的身份和授权决定。如果任务没有可观察的验收结果，例如「帮我把性能优化到最好」，系统应该能停在需要补充信息的状态，并说明缺少什么。 [Stripe 的入口与交付方式](https://stripe.dev/blog/minions-stripes-one-shot-end-to-end-coding-agents) · [Open SWE 的触发入口](https://www.langchain.com/blog/open-swe-an-open-source-framework-for-internal-coding-agents)

## 任务状态和执行环境怎样配合

控制面记录任务、运行、重试、申请补充信息和完成事件。执行侧在独立工作区检出代码并运行构建和测试。执行环境可以预热，工作区被释放后，控制面还能查到任务的状态与日志索引。如果启动时临时查找最新代码，先记录基准提交再进入编写阶段。这样日志、改动和测试结果都能明确对应那一次运行。 [Ramp Inspect 的预热和快照](https://builders.ramp.com/post/why-we-built-our-background-agent)

一个简单状态序列是「已受理 → 排队 → 执行 → 验证 → 待审」。还需要为失败、取消与缺证据定义状态。同一工单的重复触发可按工单、任务类型和基准提交识别，重试有自己独立的运行编号。某个测试结果应该跟随对应的提交，不能把第一次尝试的绿灯写进第二次尝试。提前想清楚这三种事件如何处理，后台任务才方便接管：任务重复到达、运行器失联、仓库在运行时出现更新。 [Open SWE 的运行隔离与工作流示例](https://github.com/langchain-ai/open-swe)

### 并行是调度选择，交付仍要回到同一验收条件

可把独立的仓库扫描或证据阅读放在不同执行器中，再汇总交给一个人确认。如果两个任务改动相同接口或数据合同，先明确依赖顺序，或者让它们在独立分支工作并在合并后重跑测试。队列也要限制每个项目的在途任务数，让失败重试与用户主动取消走不同路径。下文的实例采用一项任务一个工作区，验收绑定提交，之后再考虑把同一流程拓展至多个仓库。

## 客座课精读｜执行器宕机后，任务怎样接着跑

Rajesh 的 `cs146s-demo-shop` 练习（第 3–4 张）从一条请求开始。Agent 找出结账测试偶发失败，定位到并行测试共用暂存目录，处理时相互删除收据。幻灯所示演练记录是基线 50 次中失败 21 次，补丁后 Agent 报告 50 次全通过，报告者补做的 20 次也全通过。交付物是附证据的草稿 PR，合并由人决定。数据来自这个演练仓库与这次运行。 [Rajesh 客座幻灯《Off the Laptop》](https://off-the-laptop.rajesh.workers.dev/)

第 8–16 张把笔记本承担的六项职责拆为触发、状态、计算、身份、网络和监督。Cloudflare 的示例让 workspace 状态保存在带 SQLite 的 Durable Object，容器负责可替换的执行。第 14 张演示任务 41。容器 7 崩溃后，控制面将同一任务发给容器 8，容器 7 的迟到结果保留在历史中，容器 8 的结果才能推进当前任务。唤醒时先对齐任务记录、当前执行器和已到达结果。凭据由执行器外的网关按授权处理，人的注意力留给阻塞、失败和决策。 [11 月 10 日幻灯第 6 页](https://docs.google.com/presentation/d/1R8Pr3RNAFQiw8mHKbXopOhxi_h9zuEeUKrJkxCZ5Fio/edit) · [Rajesh 客座幻灯](https://off-the-laptop.rajesh.workers.dev/)

在 OpsGuard 的只读演练中，可以让第一轮运行中断，再让它的结果晚于第二轮到达。检查任务单只采纳当前运行的报告，同时留下两次运行的状态、来源和时间。若以后增加创建工单等外部写入，需要单独验证重复投递、写入后结果丢失以及并发下的幂等行为。客座幻灯第 28 张把外部副作用的精确一次执行列为开放问题。 [Rajesh 客座幻灯](https://off-the-laptop.rajesh.workers.dev/)

## 四个案例分别解决什么问题

| 课程指定的工程案例 | 机制 | 读的时候关注什么 |
| --- | --- | --- |
| [Spotify Honk](https://engineering.atspotify.com/2025/11/spotifys-background-coding-agent-part-1) | 在已有 Fleet Management 中把复杂的变更生成交给 Agent，继续沿用选仓库、开 PR、审查和合并基础设施。内部 CLI 带检查、日志、轨迹和切换模型的接口。 | 当团队已有成熟变更流程时，可以只替换手工量最大的环节，并保留原有交付契约。 |
| [Stripe Minions](https://stripe.dev/blog/minions-stripes-one-shot-end-to-end-coding-agents) | 从 Slack 或内部入口启动，在隔离开发机运行。变更分支进入 CI，结果按 PR 模板准备好，开发者可接着核查、迭代和请求人审。 | 为 Agent 提供与人一致且可重复的开发工具，明确谁对合并负责。 |
| [Ramp Inspect](https://builders.ramp.com/post/why-we-built-our-background-agent) | 每个会话有整套开发环境。后端可以跑测试并查看遥测，前端可以附截图或预览。 | 提供能证明功能运转的接口。环境初始化、测试数据和结果回收都影响交付时间。 |
| [Open SWE](https://www.langchain.com/blog/open-swe-an-open-source-framework-for-internal-coding-agents) | 开源框架将消息入口、隔离环境、工具集和草稿 PR 串成流程。 | 看哪些步骤由工作流执行，哪些交给模型裁量。使用源码时先核对所读版本。 |

## 动手例子｜让 OpsGuard 产出待审诊断

选一份脱敏的已结工单，准备只读的时间线、服务拓扑和日志快照。允许后台任务生成诊断草稿，列出候选原因、时间戳、证据位置和一条可能推翻当前判断的反证。把联网拉取和生产写入从示例运行器中移除，用本地夹具测试报告格式与证据覆盖。结果停在待审，值班人员可以直接补证据或结束任务。

用同一工单分别测试三个场景：重复投递时只有一个任务被受理，执行节点到期后新尝试能重新取得上下文，关键证据缺失时状态显示需要补充而非完成。记录从入队到出现可审结果的时间。验收通过率用通过验收的任务数除以全部受理任务数，每项通过任务的成本用全部运行成本除以通过验收的任务数，并分别记录失败、取消和一直没有结果的任务。这是面向你的 AIOps 项目的迁移练习。

## 自查

1. Agent 生成了报告，但报告引用的是上一次运行的日志。你需要用哪些字段把结果与证据绑在一起？
2. 为什么 Stripe 的工作环境可以预热？为什么预热好的工作区仍需区分会话、仓库版本和身份？
3. 看 Spotify 和 Ramp 两个例子。你的任务最缺的是可重复的入口、运行环境还是验证接口？怎样用一次本地演练确认？
