---
title: OpsGuard 双阶段架构与语法门控 Code ACI
summary: 为什么将故障取证诊断、沙箱代码修复与外部独立验证拆为三级隔离边界，以及如何用纯标准库实现防坏编辑的 Code ACI。
created: 2026-12-20
updated: 2026-12-22
order: 10
featured: true
tags:
  - agent-harness
  - code-aci
  - aiops
repo: https://github.com/xiaoxiaoniu1/opsguard-agent
---

## 为什么单循环通用 Bash Agent 在生产排障中容易失控

在生产告警排障与代码修复闭环（详见 [[01-项目学习主线]] 与 [[02-执行底座讲解与验证]]）里，若让单一 Agent 同时持有“查线上监控 + 调线上命令 + 改仓库代码 + 自报修复成功”的权限，最常见的两类系统性失效是：

1. **取证幻觉与无证据止血**：模型尚未观测到错误指标或调用链根因，就根据告警标题猜一个组件重启，并在总结中声称“已恢复”。
2. **破坏性编辑与测试污染**：代码修复阶段使用裸 `sed` / 整文件覆盖导致括号失配（`SyntaxError`），或直接修改受保护的 `tests/` 来绕过断言。

因此 OpsGuard 在运行时将其拆解为 ==受控取证诊断 $\rightarrow$ 语法门控修复 $\rightarrow$ 外部独立核验== 三道硬边界，并与 [[Dual-Gate离线自进化与OpenRCA评测]] 共享统一的 `RunContext` 预算账本。

```mermaid
flowchart LR
    A["标准化告警接入 & TTL 去重"] --> B["Stage 1: 只读/白名单诊断 Agent"]
    B -->|"置信度分流 + 证据绑定"| C["Stage 2: 隔离副本修复 Agent (Code ACI)"]
    C -->|"按需单次调用"| D["只读子智能体 code_analyzer"]
    C --> E["外部独立验证器 (Git Diff + pytest + 健康探针)"]
```

## 零依赖语法门控 `Code ACI` 的四个核心原语

参考 *SWE-agent* 的 Agent-Computer Interface 思想，我们在 `agent/core/code_aci.py` 中用纯 Python 标准库替代高风险裸 Shell 编辑：

| ACI 工具原语 | 核心职责 | 硬性安全约束 |
| :--- | :--- | :--- |
| `locate` | 基于 `ast` 符号索引与关键词定位候选文件与行号 | 自动过滤大体积产物与隐藏目录，限制单次输出字节上限 |
| `smart_edit` | 唯一锚点替换并在落盘前对 `.py` 执行 `ast.parse` 语法门控 | **语法错误直接拒绝落盘**；禁止触碰 `tests/` 与评测配置 |
| `trace_execution` | 在受限时限与隔离环境中运行最小复现脚本并截取关键栈帧 | 超时自动回收进程组，结构化压缩长堆栈 |
| `pre_submit_check` | 提交前校验非空 diff、清理临时复现实验文件并在临时副本跑冒烟检查 | 发现残留 scratch 文件或空改动时阻断提交 |

> [!IMPORTANT] 为什么 `code_analyzer` 必须限制为“按需、单次、独立上下文”？
> 在 Gemma 4 代码修复消融实验（`v3` $\rightarrow$ `v7`）中，若无条件强制多子智能体轮询，会挤占主修复循环的轮数预算；而将 `code_analyzer` 限制为**主 Agent 遇跨文件复杂依赖时最多按需调用 1 次、仅返回精简定位摘要**，既隔离了阅读噪音，又保留了主循环充足的编辑与验证轮数。

```python
def verify_python_syntax(path: Path, candidate_source: str) -> str | None:
    """在写入工作区前拦截语法损坏，避免浪费后续推理轮次。"""
    if path.suffix != ".py":
        return None
    try:
        ast.parse(candidate_source, filename=str(path))
    except SyntaxError as exc:
        return f"syntax_error at line {exc.lineno}: {exc.msg}"
    return None
```

关于网关侧如何与高并发业务系统解耦工具回调，可进一步对照 [[34-Go-Python异构Agent网关与Outbox可靠性]]。
