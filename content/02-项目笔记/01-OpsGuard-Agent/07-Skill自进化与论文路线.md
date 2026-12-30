# Skill 自进化 · 为什么单独有效的两条规则会一起被拒绝

[[02-项目实战笔记/OpsGuard-Agent/00-学习路线与进度|AIOps 项目入口]] · [[02-项目实战笔记/OpsGuard-Agent/06-数据与评测方案|本轮数据与实验协议]]

在 `c4d08b4`，`agent/evolution/` 已经能从开发集提取失败、生成候选、回放、拒绝或晋升并回退。这里更新的是排障手册和经验卡，模型权重保持不变。**最值得看的一次决策，是旧版本为什么被保留。**

## 一次组合失败

打开 `tests/test_stage4_evolution.py` 的 `test_compose_regression_rejected_as_one_batch`。用手盖住断言，先看它送入的两个提案，一张经验卡和一处 Skill 编辑。

| 回放 | 测试中的预期 | 判断 |
| --- | --- | --- |
| 经验卡单独用 | 目标题通过，验证集也通过 | 可以参加组合 |
| Skill 编辑单独用 | 两道检查均通过 | 可以参加组合 |
| 两项一起用 | `compose_gate2` 出现 1 个原先做对、现在做错的任务 | 整批拒绝，当前版本保留 |

五次检查依次得到四次通过和一次失败。两个候选都可能改变模型下一次查什么，两项叠加后的行为需要重新验证。这个测试用脚本构造冲突，验证的是拒绝逻辑，真实模型中的退化原因还要逐条查轨迹。

## 从一条失败找到候选

1. **取证**　读 `miner.py` 的 `mine`。按 `run_id` 关联报告、事件和评分。只有明确标为 `dev` 或 `dev_50` 的记录能参与。目录名不能替代分组证据。
2. **找对照**　按失败类型分组，优先找同一任务的成功记录，找不到再找症状相同的成功记录。轨迹分析器只提取症状、成功观测的来源和工具名等摘要，不能靠它还原所有工具返回值。
3. **提议改动**　读 `proposer.py` 的 `propose`。至少要有两个不同的开发运行 ID，且其中要有失败记录。两个不同 ID 可以来自同一任务。提案绑定父版本摘要、证据 ID、适用条件和修改理由。
4. **确定改哪里**　以 `WRONG_SERVICE_OR_KIND` 为例，入口服务报 5xx，下游先发生异常。可以建议先沿调用链核对异常起点，再决定嫌疑服务。`infer_target_skills` 只从已装手册里匹配，例如 `dependency-error`，并提供经验卡选项。通用命令行默认以经验卡为目标，OpenRCA 驱动会另做手册匹配。

**边界问题**　假如提示来自验证集上一条很典型的错误，能不能加入手册？不行。验证集的用途是检查退化，拿它反推候选会污染选择过程。[[02-项目实战笔记/OpsGuard-Agent/06-数据与评测方案#数据边界|开发、验证和封存集各自能做什么]]

## 两道检查怎样决定去留

在 `agent/evolution/gate.py` 的 `DualGateVerifier` 中，父版本与候选接收相同输入，评分答案留在评分端。

- **第一道检查**　只回放证据指向的失败目标。候选净通过数至少多一题。没有净增，返回 `no_target_gain`，无需进入验证集。
- **第二道检查**　逐题比较冻结验证集。若父版答对 A、B，候选答对 B、C，正确总数相同，仍因丢失 A 而触发 `validation_regression`。错误自动处置率也不能上升。
- **预算与组合**　门禁比较平均工具请求数、轮次和延迟。多个候选分别通过后，要在同一个父版上应用，再对组合做验证集回放。编辑互相冲突也会整批拒绝。
- **中断**　`ProbeInterrupted` 会向外传递，保留恢复机会。证据不完整导致的 `incomplete_replay` 与确定的任务退化要分开看。

**OpenRCA 还多查什么？** `scripts/server/run_openrca_ablation.py` 的 `OpenRCAGate` 只接受观测操作，无法执行修复。若目标题只是开发集的一部分，第一道检查通过后还要确认完整开发集通过数没有下降。证据支撑率和平均部分得分也不能退步。如果回放包含评分为空的有效任务记录，它不会贡献通过数，在门禁的部分得分中按零计。这里和 `summarize` 只取已知值计算均值的口径不同。

## 版本如何保留和回退

- 读 `registry.py` 的 `promote`、`load` 和 `rollback`。通过的策略连同手册、经验卡和审计材料写入版本目录。切换 `CURRENT` 前先校验快照，回退时同样校验。
- 拒绝的提案留在 `rejected/`。查 `proposals.json` 和 `gate_report.json`，看是证据不足、父版本不匹配、预算超限还是具体能力退化。
- `policy_for(ctx)` 让同一任务里的诊断和修复共用已经选定的策略。可对照 `test_pinned_policy_for_both_roles_keeps_candidate_clean` 与 `test_version_integrity_and_atomic_rollback`，解释为什么运行到一半切换全局指针不该影响这个任务。

命令入口在 `agent/evolution/cli.py`。`mine` 用于检查轨迹，`status` 查看注册表，`evolve` 可能调用模型并晋升策略，`rollback` 会改变活动版本。阅读流程时可以只看上述测试。

## 从工程问题回看论文

- [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/html/2303.11366v4)　一次任务失败后怎样反馈给下一次尝试？用相同调用预算的普通重试作对照，观察反馈有没有改变行动。
- [SkillOpt: Executive Strategy for Self-Evolving Agent Skills](https://arxiv.org/html/2605.23904v2)　怎样约束对执行策略的局部修改？对照 `SkillEdit` 的改动范围、验证条件和回退记录。
- [Harness²: Recursive Agent Harnessing for an Open World](https://arxiv.org/html/2610.14224v1)　为什么提出、探测、组合要分开？用开头的组合失败解释。仓内用有标签的离线评分验证，和开放环境中的原论文协议有差异。

要回答“进化有没有用”，需要固定题集、模型与预算，对照实际加载的版本、任务翻转和优化成本。仅完成版本切换或通过脚本测试，都不能证明跨任务提升。
