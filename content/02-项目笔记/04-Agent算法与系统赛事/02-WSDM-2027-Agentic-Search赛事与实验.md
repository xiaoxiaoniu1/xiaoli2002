---
tags:
  - 学习/项目路线
  - 赛事/WSDM2027
---

# WSDM Cup 2027 · Agentic Search 赛事路线与复盘

[[00-学习路线与求职/00-学习导航|八周总导航]] · [[00-学习路线与求职/05-Agent学习与笔记入口|Agent 检索与评测课]] · [[01-课程与知识笔记/CS/后端面试/09-Agent架构与Hybrid-RAG面试|09 Agent 与 RAG 面试题库]]

## 仓库与官方入口（每周四下午固定推进）

- **本地路径**：`~/Developer/wsdm2027-agentic-search`
- **个人仓库**：[xiaoxiaoniu1/wsdm2027-agentic-search](https://github.com/xiaoxiaoniu1/wsdm2027-agentic-search)（**私有仓库**，比赛结束前严禁公开策略代码）
- **官方入口**：[赛事规则](https://wsdm2027-cup.github.io/agenticsearch/) · [官方仓库](https://github.com/wsdm2027-cup/wsdm2027-cup.github.io) · [Starter Kit](https://github.com/wsdm2027-cup/wsdm2027-cup.github.io/tree/main/starter-kit)

## 本地源码目录与评测脚本地图

| 目录 / 文件 | 职责与阅读重点 |
| --- | --- |
| `starter-kit/environments/` | 三大异构交互环境封装：`hotpotqa.py`（多跳百科问答）、`alfworld.py`（具身家居文本交互）、`webshop.py`（电商检索决策）以及官方固定 `agent.py` / `algorithm_client.py` |
| `starter-kit/algorithms/baselines/` | 官方基线算法实现（对照基准 `R000`） |
| `starter-kit/algorithms/core/` | 核心共享检索与状态模块（检索器、子轨迹去噪、证据账本 `ledger`、环境先验 `priors` 等） |
| `starter-kit/algorithms/methods/` | 单变量迭代方法族（`R001` ~ `R006+`），每轮实验保持 `protocol.py` 与 `service.py` 接口契约稳定 |
| `scripts/` | `verify_methods.py`、`verify_r006.py`、`compare_r006.py`、`replay_guidance.py`（离线回放核验与消融对比）及 `package_submission.sh`（官方提交打包检查） |
| `docs/` | `docs/WSDM2027-项目全景与R005技术复盘-供外部评审.md`（技术演进全景复盘）与 `docs/experiments/experiment-log.md`（代码级实验台账） |

## 协作与单变量实验纪律

1. **先读懂复盘，再做单变量假设**：先通读 `docs/WSDM2027-项目全景与R005技术复盘-供外部评审.md` 与 `compare_r006.py`，每次迭代只允许改动一个可解释变量（召回重写、轨迹去噪阈值、证据账本裁剪或先验注入），严禁一锅乱炖多个未验证启发式。
2. **保持官方 Agent 与环境契约零破坏**：只修改 `algorithms/` 规定参赛侧，确保 `starter-kit/docker/` 容器与 `package_submission.sh` 随时可干净打包通过。
3. **代码台账与面试复盘分离**：
   - 代码级实验台账（Git SHA、随机种子、HotpotQA / ALFWorld / WebShop 分域指标、延迟与 Token 成本）记在代码仓 `docs/experiments/experiment-log.md`；
   - 本页沉淀**高价值假设的成败归因与面试可口述的案例**（面试时严格区分离线开发集指标与官方排行榜成绩）。

## 思考与复盘记录

| 日期 | 假设与实验编号 (`R00X`) | 核心检索/去噪改动与对照组 | 分域结果与典型失败样例归因 | 下周四跟进动作 |
| --- | --- | --- | --- | --- |
| | | | | |
