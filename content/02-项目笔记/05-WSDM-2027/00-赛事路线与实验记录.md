---
tags:
  - 学习/项目路线
  - 赛事/WSDM2027
---

# WSDM Cup 2027 · Agentic Search 赛事路线与复盘

[[00-学习路线与求职/00-学习导航|总导航]] · [[00-学习路线与求职/05-Agent学习与笔记入口|Agent 检索与评测课]]

## 仓库与官方入口

- **本地路径**：`~/Developer/wsdm2027-agentic-search`
- **个人仓库**：[xiaoxiaoniu1/wsdm2027-agentic-search](https://github.com/xiaoxiaoniu1/wsdm2027-agentic-search)（**私有**）
- **官方入口**：[赛事规则](https://wsdm2027-cup.github.io/agenticsearch/) · [官方仓库](https://github.com/wsdm2027-cup/wsdm2027-cup.github.io) · [Starter Kit](https://github.com/wsdm2027-cup/wsdm2027-cup.github.io/tree/main/starter-kit)

## 协作与实验纪律

1. **双端独立提假设**：GPT 与 AGY 先各自独立写出检索假设、对照组、离线指标和失败条件，选定后再由 Codex 实现。
2. **先立基线，单变量迭代**：先跑通官方 Starter Kit 原始基线（`R000`），保持官方 Agent、模型与工具限制不变，每轮只替换一个检索策略（`exp/wsdm-r001` 等分支）。
3. **代码实验表与个人笔记分离**：
   - 代码级实验台账（SHA、随机种子、分域指标、成本）记在代码仓 `~/Developer/wsdm2027-agentic-search/docs/experiments/experiment-log.md`；
   - 本页记录论文灵感、失败样例归因与简历可复述的检索改进逻辑。严格区分离线开发集指标与官方榜单成绩。

## 思考与复盘记录

| 日期 | 假设与实验编号 | 核心思路与对照设置 | 结果与失败样例归因 | 下一步 |
| --- | --- | --- | --- | --- |
| | | | | |
