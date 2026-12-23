---
title: Dual-Gate 离线自进化与 OpenRCA 无故障基线精读
summary: 结合 OpenRCA (ICLR 2025)、Dynamic Cheatsheet 与 SkillCraft 思想，设计无泄漏 Fault-Free Profiles Z-score 抑制与双门控离线策略进化闭环。
created: 2026-12-21
updated: 2026-12-22
order: 2
featured: true
tags:
  - paper-notes
  - self-evolution
  - openrca
  - aiops
---

## 1. OpenRCA 级联故障中的“绝对峰值陷阱”与 Fault-Free Profiles

在微服务级联故障基准 *OpenRCA: Can Large Language Models Locate the Root Cause of Software Failures?*（`Bank`、`Telecom`、`Market` 三大系统共 335 道故障题，5.24 亿行遥测数据）中，下游网关或代理的延迟绝对峰值往往远高于真正的上游根因节点。直接按故障窗口内峰值排序会导致严重误判。

我们在 [[10-OpsGuard双阶段架构与Code-ACI]] 的 `OpenRCAObservationBackend` 中实现了论文倡导的 **Fault-Free Profiles（无故障基线画像）**：对每个候选 `(component, metric)` 序列，严格仅读取故障窗口起点 $t_{\text{start}}$ 之前的正常基线窗口 $[t_{\text{start}} - W, t_{\text{start}})$，计算总体均值 $\mu_0$、总体标准差 $\sigma_0$ 与 $P_{95}$，再评估故障窗口峰值偏离度与最早突破 $3\sigma_0$ 的异常时刻：

$$
\begin{aligned}
Z_{\text{peak}}(c, m) &= \frac{\max_{t \in [t_{\text{start}}, t_{\text{end}}]} x_{c,m}(t) - \mu_0}{\sigma_0} \\
t_{\text{onset}}(c, m) &= \min \left\{ t \in [t_{\text{start}}, t_{\text{end}}] \;\middle|\; |x_{c,m}(t) - \mu_0| > 3\sigma_0 \right\}
\end{aligned}
$$

排序时优先对齐最早异常起点 $t_{\text{onset}}$，其次按 $|Z_{\text{peak}}|$ 降序排列，从而把**最早失稳的根因组件**排到下游被拖累组件之前。

> [!TIP]+ 5.24 亿行遥测数据的 202 倍读取提速
> 实测单日 `2.5 GB` 原始 `trace_span.csv` 若用纯 Python `csv.DictReader` 流式扫描耗时 **88.34 秒**；将其无损转换为按时间戳稳定排序的 Zstd Parquet（行组大小 `65,536`）并在适配器层利用行组 `min/max` 统计量做时间窗下推后，逐字节输出完全一致，单次 Trace 查询降至 **0.44 秒**（磁盘占用从 `68.65 GB` 降至 `8.01 GB`）。本地 vLLM 推理吞吐配置详见 [[91-PagedAttention与vLLM显存吞吐折中]]。

## 2. 结合 *Dynamic Cheatsheet* 与 *ADAS* 的双门控离线策略自进化

对照 [[The Last AI Built by Humans Toward Genuine Recursive Self-Improvement|RSI 递归自我改进论文精读]] 与 [[07-Skill自进化与论文路线]]，线上运维 Agent 运行时**严禁边跑边改提示词或 Skill**。我们将测试时记忆演化（*Dynamic Cheatsheet*）约束在离线注册表（`SkillRegistry`）中，针对无模板泄漏的分层切分（`dev_50` / `val_35` / `test_250`）执行双门控晋升：

```mermaid
flowchart TD
    M["轨迹挖掘器 Miner (仅读取 dev_50 失败轨迹)"] --> P["候选补丁 Proposer (Skill 增量 / Dynamic Cheatsheet)"]
    P --> G1{"Gate 1: 目标簇收益门 (dev_50)"}
    G1 -->|"未净增解决或超出轮数预算"| R["归档至 rejected/ 审计台账"]
    G1 -->|"至少净修复 >=1 题"| G2{"Gate 2: 全局零回归门 (dev_50 已过题 + val_35)"}
    G2 -->|"出现任何已通过题退化或误自动处置"| R
    G2 -->|"零退化通过"| C["Compose 组合核验 & 原子晋升 CURRENT"]
```

### 自进化防作弊四条铁律

- [x] `test_250` 全程物理隔离，严禁任何测试集题目或标签进入 `Miner` / `Proposer` / `Gate`。
- [x] 同一故障模板（`fault_template`）及同一事件窗口的所有题目强制绑定在同一切分内，杜绝跨切分泄漏。
- [x] 候选经验卡必须绑定 ≥2 条可追溯轨迹证据引用，禁止把具体题号或答案组件写死进规则。
- [x] 每次晋升保留父版本 SHA-256 指纹，支持 `python -m agent.evolution.cli rollback` 一键原子回滚。
