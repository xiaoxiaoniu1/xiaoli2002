---
tags:
  - 学习/项目路线
  - 赛事/WSDM2027
---

# WSDM Cup 2027 · Agentic Search 赛事路线与复盘

[[00-学习路线与求职/00-学习导航|学习总导航]] · [[00-学习路线与求职/03-LLM与Agent/01-并行学习总表#建议学习顺序|LLM 与 Agent 学习顺序]] · [[00-学习路线与求职/04-项目与求职/01-五个项目与知识点对照#五个项目怎么连起 LLM 与 Agent|五个项目对照]] · [[01-课程与知识笔记/07-双栈面试八股库/09-Agent架构与Hybrid-RAG面试|09 Agent 与 RAG 面试题库]]

**GitHub 基线**　main · 2026-12-29

**现在关注 R013。** 先想一个问题。购物时看到规格不符，检索系统提醒返回，模型就一定会换商品吗？沿着「检索到的经验 → 给模型的建议 → 实际动作 → 环境评分」往下看。哪一环没有变化，就去那里找原因。

- **看当前实现**　打开 [[02-项目实战笔记/WSDM-2027/01-从一次错误动作学检索与策略实验|从一次错误动作学检索与策略实验]]，用同一个购物页面对照两种建议。再看问答和家居任务，判断哪些经验可以迁移，哪些判断只适用于本任务。
- **看版本差异**　从 [[#本地源码目录与评测脚本地图|方法目录和对应验证脚本]] 核对三个问题。哪一版已有提交档案？打包脚本默认选哪一版？最新实现目前能用什么证据验证？三者分开记录。
- **回看历史实验**　[[#R006 到 R007 的对照实验|R006 → R007 对照]] 看同一商品在不同页面允许哪些动作。R008 看建议改变后为什么没涨分，R009 看如何只改一个条件。需要这些案例时再回查。

**按需补原理**　[[00-学习路线与求职/03-LLM与Agent/03-LLM原理与多模态#L03 Transformer 与 Attention|L03 注意力]] 帮助理解模型如何处理输入，仅凭动作日志无法推断注意力权重。[[00-学习路线与求职/03-LLM与Agent/04-Agent系统与工程#A06 任务规划与编排|A06 规划与编排]] 看建议是否合法，[[00-学习路线与求职/03-LLM与Agent/04-Agent系统与工程#A09 Agent 评测|A09 Agent 评测]] 看改动能否提高任务得分。

## 仓库与官方入口

- **本地路径**：`~/Developer/wsdm2027-agentic-search`
- **个人仓库**：[xiaoxiaoniu1/wsdm2027-agentic-search](https://github.com/xiaoxiaoniu1/wsdm2027-agentic-search)（**私有仓库**，比赛结束前严禁公开策略代码）
- **官方入口**：[赛事规则](https://wsdm2027-cup.github.io/agenticsearch/) · [官方仓库](https://github.com/wsdm2027-cup/wsdm2027-cup.github.io) · [Starter Kit](https://github.com/wsdm2027-cup/wsdm2027-cup.github.io/tree/main/starter-kit)

## 本地源码目录与评测脚本地图

| 目录 / 文件 | 职责与阅读重点 |
| --- | --- |
| `starter-kit/environments/` | 三大异构交互环境封装：`hotpotqa.py`（多跳百科问答）、`alfworld.py`（具身家居文本交互）、`webshop.py`（电商检索决策）以及官方固定 `agent.py` / `algorithm_client.py` |
| `starter-kit/algorithms/baselines/` | 官方基线算法实现（对照基准 `R000`） |
| `starter-kit/algorithms/core/` | 核心共享检索与状态模块（检索器、子轨迹去噪、证据账本 `ledger`、环境先验 `priors` 等） |
| `starter-kit/algorithms/methods/` | 从 R013 的方法入口追到 `core/`。对照 R010–R012 看各版继承了哪些行为。R001–R009 用于复查旧实验 |
| `scripts/` | `verify_methods.py`、`verify_r006.py`、`verify_r007.py`、`verify_r008.py`、`verify_r009.py`、`verify_r010.py`、`verify_r011.py`、`verify_r012.py`、`verify_r013.py`、`compare_r006.py`、`replay_guidance.py`（离线回放核验与消融对比）及 `package_submission.sh`（官方提交打包检查） |
| `docs/` | `docs/WSDM2027-项目全景与R005技术复盘-供外部评审.md`（技术演进全景复盘）与 `docs/experiments/experiment-log.md`（代码级实验台账） |

**怎样读回放**　以 R013 为例，截取 R010 运行到某一步时的历史，隐藏之后的动作、观察和结果。把这段历史交给两个版本，对比它们给出的建议。轨迹里的实际动作来自旧版。即使新版建议返回，模型也有可能继续购买。要知道模型最终会怎么做，需要让它在相同条件下重新执行任务。

**怎样读成绩**　提交档案用于确认交了哪一版，开发集实跑用于比较任务表现，离线回放用于定位行为差异。官方成绩单独核对。

## R006 到 R007 的对照实验

**同一件商品，为什么在详情页可以买，在参数子页要先返回？** 对照 `starter-kit/algorithms/methods/` 下的 [r006_grounded_guidance.py](file://~/Developer/wsdm2027-agentic-search/starter-kit/algorithms/methods/r006_grounded_guidance.py) 与 [r007_baleen_pareto.py](file://~/Developer/wsdm2027-agentic-search/starter-kit/algorithms/methods/r007_baleen_pareto.py)。两个最终版本都给 ALFWorld 用 `A3`，给 HotpotQA 用 `R005`，只有 WebShop 的默认策略从 `R005` 换成 `W5`。

在 [starter-kit/algorithms/core/r007/webshop.py](file://~/Developer/wsdm2027-agentic-search/starter-kit/algorithms/core/r007/webshop.py) 找 `webshop_w5_guidance`。`t` 是已有动作数。`t < 21` 仍用旧提示。`t ≥ 21` 时看当前页面和允许的动作。参数子页没有购买按钮，先建议 `click[< prev]` 返回。到详情页再核对可用动作。

在已装好 `rank-bm25` 和 `numpy` 的项目环境，从仓库根目录运行 [verify_r007.py](file://~/Developer/wsdm2027-agentic-search/scripts/verify_r007.py) 的两个离线回归用例。

```bash
python3 scripts/verify_r007.py \
  R007Tests.test_w5_unchanged_through_20 \
  R007Tests.test_w5_subpage_invalid_buy_and_return
```

第一个用例核对 `t=0–20` 的提示与 `R005` 一致。第二个检查误点购买后是否先建议返回，再建议购买。它们只验证提示逻辑。仓库 [实验台账](file://~/Developer/wsdm2027-agentic-search/docs/experiments/experiment-log.md) 记录的 **150 题历史对照** 中，WebShop 得分从 `0.5697` 到 `0.5790`，跨硬件汇总的三域均分从 `0.6699` 到 `0.6730`。比较后续版本时需固定硬件与推理配置。这组分数来自既有实验，不能作为本次复跑结果或官方榜单成绩。

## 协作与单变量实验纪律

1. **确定比较条件。** 固定任务、模型、推理配置和动作预算，只改变要研究的条件。先看建议是否改变，再查实际动作和结果。组合版本的变化要拆开验证。
2. **区分算法与执行环境。** 用 `algorithms/` 生成建议，用固定的官方 Agent 与环境执行任务。回放时只使用当时能看到的信息。
3. **把记录留在对应位置。** 版本、配置和分域指标见仓库 `docs/experiments/experiment-log.md`。下表保留个人对失败原因的判断与下一步问题。

## 思考与复盘记录

| 日期 | 假设与实验编号 | 核心检索/去噪改动与对照组 | 分域结果与典型失败样例归因 | 下一步要验证什么 |
| --- | --- | --- | --- | --- |
| 2026-12-25 | R008 复盘 | 单项变化与最终组合 | 同配置比较动作序列与答对题数 | 哪个机制还缺对照？ |
| 2026-12-25 | R009 本地测试 | 相同状态的单开关比较 | [[02-项目实战笔记/WSDM-2027/01-从一次错误动作学检索与策略实验\|四个边界状态]] · 离线回归通过，未测模型得分 | 怎样区分建议和实际动作？ |
| | | | | |
