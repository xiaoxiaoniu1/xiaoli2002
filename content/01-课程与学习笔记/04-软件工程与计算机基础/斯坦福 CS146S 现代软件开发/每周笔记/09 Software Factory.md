# 第 9 周｜Software Factory

2026 年 11 月 17 日课程讨论 Software Factory 与持续改进，11 月 19 日由 Replit 的 Michele Catasta 客座。依据 11 月 17 日正式幻灯、课程指定工程案例和作业 6 整理。2026 年 12 月 11 日核实主讲课件可匿名读取。Replit 的同期材料用于自学补充。 [11 月 17 日课堂幻灯](https://docs.google.com/presentation/d/1hxlLspHQ2WOs2tZmCN3gdDi7dfbbRorxzPr65HyyE6Y/edit) · [课程日历](https://docs.google.com/document/d/1W11sWBigWIsi9wVIhhFx3wajIEnP0Qfb-ei8Ecf5VKU/edit) · [Replit Missions 发布说明](https://replit.com/blog/introducing-replit-missions)

## 把交付过程写成可重复执行的规则

第 8 周重点是如何将一次任务交给后台 Agent。Software Factory 把范围扩大到日常软件生命周期，包含需求进入、分流、规划、实现、验证、审查与反馈。每个阶段有输入、输出、边界和负责人。一个强模型可以在多个阶段承担工作，系统需要独立知道它正在完成哪一阶段、证据是什么、谁能推进下一阶段。

Warp 的指定示例将角色、运行器、技能、评分器和事件触发写成仓库中的配置。来自 Slack、Linear 或 GitHub 的请求先经过分类，必要时生成规格。实现者生成补丁并测试，独立审查阶段检查变更，最后把 PR 交给人。示例为不同任务提供不同环境，也给审查者选了不同于实现者的模型，以减少共同盲点。这本身不保证独立判断，审查仍需接触标准、真实代码与可重复的检查结果。 [Warp 的 Issue 到 PR 示例](https://github.com/warpdotdev/warp-factory-examples/tree/main/examples/02-sdlc-issue-to-pr)

### 哪些信息应该一路保留

| 阶段 | 判断 | 必须留下的证据 |
| --- | --- | --- |
| 进入与分流 | 是否属于团队支持和授权范围？问题能否验收？ | 任务来源、负责人、范围、待补问题 |
| 规格与实现 | 用哪些行为判定功能成立？改动基于哪一提交？ | 验收行为、未触及区域、基准提交、补丁 |
| 验证与交接 | 检查跑在哪个版本？还有哪些影响未验证？ | 测试摘要、日志、失败原因、待审 PR 或报告 |
| 运行与回顾 | 发布后出现了什么偏差？如何防止再次发生？ | 现场证据、回滚或处理结果、新增评测用例 |

Ona 的公开演示给出了需求规划、功能实现、PR 审核、事故处理等协作例子。演示记录特地比较了监控系统能看到的运行时异常与必须靠用户或测试人员发现的界面、交互问题。一套系统的覆盖由收集到的信号决定。OpenInspect 的材料也可以用来区分编排状态、隔离运行环境和人工查看结果的界面。 [Ona Software Factory 演示](https://www.software-factory.dev/) · [OpenInspect](https://openinspect.dev/)

### 先判断有没有可以并行的工作

Replit 团队公开的工程文章讨论由主 Agent 按任务进展选择子 Agent、模型等级和投入程度。任务真正可拆时，独立实现、验证或证据核查可以同时进行。多个子 Agent 若共享冲突的文件、结论或验收标准，交接与综合的成本会增加。迁移到自己的项目，可以对照「单个 Agent」与「两项独立工作并行」，保持相同测试、权限和成本上限，观察结果质量、总成本以及人工回看时间。这里是根据 Replit 公开文章补充的自学例子。 [Replit Engineering，Michele Catasta 等](https://frontier.replit.com/free-the-models/)

## 用回放评价改动，再决定是否投入使用

产品或流程升级后，记录的任务既能回查事故，也能构成真实工作场景的离线样本。WarpBench 的例子从过去运行中选取不同规模的任务，恢复原始代码与对应的 factory 配置，再比较候选模型。报告中的成本和质量数据发生在 Warp 自己的工作流里。迁移时可以沿用实验方法，把样本、验收和预算按自己的业务定义。 [WarpBench](https://warp.dev/factories/benchmarks/warpbench)

建议从有基线的小实验开始。冻结仓库版本、任务集、工具权限、评测方法和记忆快照，用相同案例分别跑当前配置和一个候选版本。调参集供反复诊断，保留集保持独立，分析阶段再揭示。比较任务完成率、回归检查、证据是否准确、单次运行成本和每个成功任务的成本。最后一个指标把所有尝试的开销计入分子。如果没有通过的任务，应报告分母为零，并列出失败原因。若把失败案例写回技能，记录改动的版本与理由，再经过独立回归和人工采纳。 [WarpBench 的回放设计](https://warp.dev/factories/benchmarks/warpbench) · [作业 6 原题](https://github.com/mihail911/modern-software-dev-assignments/blob/f4f9d18834e1cd2f6d011c8931cf2ad50bcb0079/week6/assignment.md)

## 主讲课精读｜从一次补丁到可度量的交付过程

第 5 页将 Software Factory 的职责拆成生产、质控和反馈。遇到一个反复出现的 CI 失败（第 10 页），可以先把它送进隔离工作区，由 Agent 产出带验证证据的 PR，再让 CI、静态检查、测试和审查按统一规格决定是否交接。若发布后发现了一类遗漏，团队可根据成因把经验固化成文档、Skill、lint 规则或工具。第 11 页把安全、数据和支付类变更明确交给人判断，由指定负责人确认合并与上线。 [11 月 17 日课堂幻灯，第 5、10–11 页](https://docs.google.com/presentation/d/1hxlLspHQ2WOs2tZmCN3gdDi7dfbbRorxzPr65HyyE6Y/edit)

第 12–16 页把检查推进到运行层。第 12 页示意将 CI、审查 Agent 对规格的判断与自定检查一起用于评分。通过后开 PR，单次失败进入重试，重复失败触发流程改进。第 13–14 页提出回放本团队的历史 PR，对照每个 PR 的成本、周期、人工介入次数以及工厂流程覆盖的合并比例。配置可与代码一起版本化，便于审查、比较和回滚。以 OpsGuard 为例，先选择一批历史任务并固定仓库快照，比较现有流程与加入一项自动检查的流程。把收集证据、确认修改和审核结果计入人工次数，单独记录同类回归是否重现。先用测试基础清楚的任务试验，再用未参与调试的任务复查。判断只适用于这批任务与所设验收，合并和生产处置沿用现有授权。 [11 月 17 日课堂幻灯，第 12–16 页](https://docs.google.com/presentation/d/1hxlLspHQ2WOs2tZmCN3gdDi7dfbbRorxzPr65HyyE6Y/edit)

## 和作业 6 对照｜OpsGuard 怎么起步

作业让 Claude Code 或 Codex 在课程提供的 Switchyard 仓库中处理事故。一次运行交付修复和影响报告，修复按事故场景和回归测试计分，影响报告单独核对受影响集合与数字，token 按课程冻结价卡计费。课程评分包含隐藏故障，自学者可用可见练习明确记录自己的结果，隐藏评测成绩只有实际跑过课程评分才能取得。 [作业 6 原题](https://github.com/mihail911/modern-software-dev-assignments/blob/f4f9d18834e1cd2f6d011c8931cf2ad50bcb0079/week6/assignment.md)

在 OpsGuard 可以先定一个验收包：脱敏历史工单、服务或故障分类、需引用的关键证据、诊断结构、成本与处理时长。先测当前配置，再只更换一种做法，例如调整检索、增加一条排障技能或设置分流。如果诊断变便宜却漏报某一类故障，结果要分故障类型比较，修复动作保留在原有授权流程。完成小规模复测后，再考虑扩展到更多任务或并行 Agent。

## 自查

1. 如果审查 Agent 和实现 Agent 都认为补丁正确，哪类证据仍然需要独立取得？
2. 提示词调整使同一个事故通过三次，为什么还要留出未调过的事故？
3. 什么故障应产生新的评测用例，什么故障更适合修运行器、权限或任务规格？
