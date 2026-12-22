# Skill 自进化：把排障手册变成经过验证的可复用策略

选做。执行轨迹与独立验证稳定后，从 `dependency-error` 的失败案例开始，比较可回退的 Skill 候选，保持模型权重固定。

完整教学参考源码已有诊断时加载 Skills、工具约束、轮次/超时、历史工单检索及多轮评测入口；美元预算参数尚未从两角色入口接通，个人仓仍需逐模块整合。`sdk_runner.py` 主要收集最终 `ResultMessage`，还缺完整工具事件记录；`memory.py` 存取历史工单；`code_fix.py` 的 `verified` 来自 Agent 结构化结果。前两者不是经过评测的策略学习，后者也不能直接充当独立成功判据。以下均是待完成的学习任务。

**先确定实验规则。** 原有告警、日志、指标、trace 和故障注入脚本可继续作为任务材料；预期根因、正确处置和隐藏断言属于 oracle（评分答案），只能由隔离的评分器读取。检查告警描述、文件名、工单检索和工具返回是否泄露答案，不能只删一个 `rootcause` 字段。按故障模板、服务链路或生成种子分组划分 train/validation/test，避免同一场景换名字后落入不同集合。原有少量场景适合冒烟验证，不足以独自证明跨任务泛化。

train 用于轨迹分析和提出修改；validation 只返回预先约定的选择指标，并限制反复选型次数；test 封存至配置和版本确定后做最终评估。任何 test 轨迹、答案、总结都不得写回经验库或用于提案。若最终评估失败，记录失败；继续修改后，旧 test 已成为开发证据，应另备新的最终测试集。

| 实验步骤 | 学什么、做什么 | 验收与产物 |
|---|---|---|
| ① 静态加载 | 理解 Skill 的触发条件、取证步骤、工具约束与停止条件；追踪诊断入口到 SDK。记录实际加载版本和内容哈希。 | 一个任务能关联加载事件与后续工具动作；不能用“目录有文件”证明已使用。保留静态版基线。 |
| ② 轨迹与独立判定 | 记录模型可见消息、工具参数/结果、错误、耗时与成本；不要求收集隐藏思维链。将服务恢复、退出码、测试报告交给固定评分器判断。 | 能凭事件重建一次失败经过；把模型自报 `verified` 与外部判定并列保存。 |
| ③ 失败归因 | 区分 Skill 未加载、工具不可用、规则错误、规则未执行、证据不足、评分错误；每条结论绑定事件编号。 | 一份失败卡：现象→证据→原因→可改变项。只有证据支持规则问题时才改 Skill。 |
| ④ Reflexion | 根据一次执行及反馈生成具体反思，限定重试次数，将反思用于同任务下一次执行。 | 与相同预算的普通重试比较；记录反思是否改变了行动、是否改善结果。这一步只证明同任务重试。 |
| ⑤ 有限补丁 | 借鉴 SkillOpt，只允许对 Skill 做小范围增删改；从 train 轨迹提出候选，保存原文、补丁和理由。 | 用相同模型、预算、初始环境与记忆快照比较旧版/候选版；达不到预设验证门槛就拒绝。 |
| ⑥ 候选组合 | 借鉴 Harness² 的 PPC：Propose 提议两种有明确差异的策略，Probe 在匹配条件下执行，Compose 根据证据选择或组合。 | 组合版必须重新执行和评分，不能把两个单独有效的修改直接认定为有效组合。保留“维持旧版”选项。 |
| ⑦ 跨任务经验 | 把经验整理成适用条件、证据、行动规则和反例，区分事件事实与可复用策略；在新的服务或链路任务中检索使用。 | 新任务重新核验事实；经验条目不携带测试答案。对比有/无经验检索，检验收益及误用。 |
| ⑧ 晋升与回退 | 保存不可变版本和活动版本指针；任务开始时固定版本，运行中不切换。候选通过验证后晋升，回归后回退。 | 完成一次晋升、一次拒绝和一次回退演练；回退后内容哈希及配置一致，历史结果可追溯。 |

PPC 原论文研究没有标准答案验证器的开放环境：根据同任务候选的行为差异形成修改证据。这里先采用有标签、离线评分的工程适配，便于建立可信实验；不要把它写成完整复现原论文。普通工单 RAG、单次反思和跨任务策略改进也应分别评估。

**关键字段：**

- 任务：`task_id, family_id, split, input_ref, environment_snapshot, memory_snapshot`；答案路径仅由评分器持有。
- 轨迹：`run_id, event_id, parent_event_id, timestamp, event_type, tool, args, result_ref, duration_ms, error`。
- 运行清单：`model, model_config_hash, harness_version, skill_id, skill_hash, scorer_version, budget, seed_if_supported`；不支持固定 seed 时记录重复次数。
- 提案：`proposal_id, base_version, evidence_event_ids, failure_type, patch, expected_effect, applicability, risks`。
- 结果：`external_verdict, model_claim, metric_values, token_usage, cost, latency, decision, decision_reason`。
- 经验与版本：`experience_id, source_runs, conditions, procedure, counterexamples, validation_evidence, version, parent_version, status, rollback_target`。

**实验不能由优化器修改自己的标准。** 固定工具权限、评分器、隐藏断言、被测服务与评测脚本；优化器只写候选目录。每轮恢复相同环境及记忆快照，关闭隐式工单写回。先做历史轨迹回放和可控故障环境中的实验，再扩展在线流程。

主指标可以选根因定位正确率或独立验证的处置成功率；同时报告错误自动处置率、旧场景回归数、超时率、每任务工具调用/token/费用及耗时分布。先写清分母和判定规则，再跑实验。优化成本和部署成本分开统计；对照额外重试带来的预算收益，不能把“多调用模型”全部归功于自进化。

消融比较静态 Skill、同预算重试、反思、验证补丁、经验检索；PPC 稳定后比较单候选与组合。展示逐任务结果和重复运行波动。

**边读论文边实现，每篇交一页方法卡：** 优化对象、证据来源、更新规则、选择条件、数据边界、成本及对应模块。

1. [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/html/2303.11366v4)，NeurIPS 2023。读 §3、Algorithm 1、附录 C.3；产出 actor/evaluator/reflection 的接口草图和一条有证据的失败反思样例。对应步骤④。
2. [SkillOpt: Executive Strategy for Self-Evolving Agent Skills](https://arxiv.org/html/2605.23904v2)，2026 年预印本。读 §3.1–3.5、§4.2、附录 C.2–C.3；产出补丁格式、验证晋升规则和拒绝记录。对应⑤；慢更新机制可后补。
3. [Harness²: Recursive Agent Harnessing for an Open World](https://arxiv.org/html/2610.14224v1)，2026 年预印本。读 §2.1–2.3、附录 D.3/E.2/H；产出执行系统与改进系统图、候选对比记录、组合重验记录及跨任务经验条目。对应⑥–⑦。

最终交付：静态基线、候选改进链、验证与封存测试报告、消融及成本表、回退演示。没有稳定提升也保留失败和拒绝记录；简历只写实际实现与实测结论。


[[02-项目实战笔记/OpsGuard-Agent/00-学习路线与进度|AIOps 项目入口]] · [[02-项目实战笔记/OpsGuard-Agent/06-数据与评测方案|本轮数据与实验协议]]

先核对事件与数据边界、静态加载和工单。提出小补丁后依次做 Probe、晋升或拒绝、组合验证和回退。论文随问题查阅，比较前冻结版本。
