#!/usr/bin/env python3
"""
Sync & curate local Obsidian notes into xiaoli2002's 4 minimalist sections
with a strict 2-level hierarchy (Section -> Topic Group -> Note.md):
  1. 01-课程与学习笔记 (/courses/)
  2. 02-项目笔记       (/projects/)
  3. 03-论文           (/papers/)
  4. 04-算法           (/algorithms/)

Guarantees:
  - Local Obsidian vault (/Users/xx/学习内容/学习资料) is strictly READ-ONLY.
  - Filters out private job-hunting logs, daily sprint check-in trackers,
    scratch drafts (杂七杂八, 素材说明), 0-byte stubs, and blank LC30 templates.
  - Flattens deep 4-5 level folders into clean 1-level Topic Groups while isolating
    each note's images under `_media/<note_stem>/` to prevent filename collisions.
  - Incrementally compresses referenced .png/.jpg/.jpeg figures to .webp (mtime cached).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.parse import unquote

from build import ASSET_EXTS, CONTENT_DIR, build, split_front_matter

DEFAULT_VAULT = Path("/Users/xx/学习内容/学习资料")

BLOCKED_SUBSTRINGS = (
    "99-资料归档",
    "_归档",
    "02-来源与范围.md",
    "03-项目与学习对照.md",
    "04-投递准备与记录.md",
    "学习配置.md",
    "Part 6-简历写法",
    "Part 7-项目八股",
    "03-服务器与复现条件.md",
    "09-验收与投递材料.md",
    "90-模板",
    "旧30天题组归档",
    # Clutter / personal check-in trackers / raw scratch drafts
    "杂七杂八.md",
    "素材说明.md",
    "学习和开发顺序.md",
    "湖科大and中科大计网课程.md",
    "课程目录-截至2026-10-30.md",
    "10 团队治理与软件判断力（预习）.md",
    "00-学习导航.md",
    "00-路线与进度.md",
    "00-学习路线与进度.md",
    "05-学习记录.md",
    "00-从这里开始.md",
    "00 章节总览.md",
    "01-阶段与周计划",
    "04-复习看板",
    "00-开始这里.md",
    "LC30-30天路线.md",
    "LC30-使用说明.md",
    "LC30-参考来源.md",
    "LC30-新题与记录说明.md",
    "LC30-本轮不做的Hard.md",
    "编程入门.md",
)

WIKI_EMBED_RE = re.compile(r"!\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]")
MD_IMG_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
RASTER_TO_WEBP = {".png", ".jpg", ".jpeg"}


SECTION_METAS: dict[str, str] = {
    "01-课程与学习笔记/_meta.yml": """name: 课程与学习笔记
slug: courses
order: 1
icon: book
color: "#0f766e"
description: Stanford CS329Z、CMU 11-768、CS336、动手学深度学习、现代软件工程与计算机系统基础。
""",
    "01-课程与学习笔记/01-Stanford-CS329Z/_meta.yml": "name: Stanford CS329Z · 生产级 Agent\norder: 1\n",
    "01-课程与学习笔记/02-CMU-11-768/_meta.yml": "name: CMU 11-768 · 大模型智能体系统\norder: 2\n",
    "01-课程与学习笔记/03-Coding-Agent与Claude-Code/_meta.yml": "name: Coding Agent 与 Claude Code 拆解\norder: 3\n",
    "01-课程与学习笔记/04-Agent框架与多智能体实战/_meta.yml": "name: Agent 框架与多智能体工程\norder: 4\n",
    "01-课程与学习笔记/05-CS336与大模型训练推理/_meta.yml": "name: Stanford CS336 · 从零构建与推理\norder: 5\n",
    "01-课程与学习笔记/06-动手学深度学习与PyTorch/_meta.yml": "name: 动手学深度学习与 PyTorch\norder: 6\n",
    "01-课程与学习笔记/07-现代软件工程/_meta.yml": "name: 现代软件工程（CS146S & 生成式软工）\norder: 7\n",
    "01-课程与学习笔记/08-计算机系统与后端基础/_meta.yml": "name: 计算机系统与后端核心机制\norder: 8\n",
    "02-项目笔记/_meta.yml": """name: 项目笔记
slug: projects
order: 2
icon: cpu
color: "#4f46e5"
description: OpsGuard-Agent、OmniDesk、PulseFeed 与 Agent 赛事项目的架构设计、边界验证与工程复盘。
""",
    "02-项目笔记/01-OpsGuard-Agent/_meta.yml": "name: OpsGuard-Agent · AIOps 诊断与自进化\norder: 1\n",
    "02-项目笔记/02-OmniDesk/_meta.yml": "name: OmniDesk · Go + Python 异构智能客服\norder: 2\n",
    "02-项目笔记/03-PulseFeed/_meta.yml": "name: PulseFeed · 高并发信息流与创作系统\norder: 3\n",
    "02-项目笔记/04-Agent算法与系统赛事/_meta.yml": "name: Agent 赛事实践（ModelScope & WSDM）\norder: 4\n",
    "03-论文/_meta.yml": """name: 论文
slug: papers
order: 3
icon: paper
color: "#b45309"
description: Agent 评测基准、递归自我改进（RSI）与大模型经典论文及前沿技术报告精读。
""",
    "03-论文/01-Agent与自进化精读/_meta.yml": "name: Agent 评测与递归自进化（RSI）\norder: 1\n",
    "03-论文/02-大模型经典与技术报告/_meta.yml": "name: 大模型核心文献与技术报告\norder: 2\n",
    "04-算法/_meta.yml": """name: 算法
slug: algorithms
order: 4
icon: code
color: "#0284c7"
description: 16 大核心算法专题推导、复杂度与不变量方法论，以及已完成图解复盘的 LeetCode / ACM 题解。
""",
    "04-算法/01-核心算法专题/_meta.yml": "name: 16 大核心算法专题\norder: 1\n",
    "04-算法/02-题目推导与图解/_meta.yml": "name: LeetCode 题目推导与图解\norder: 2\n",
    "04-算法/03-ACM模式与方法论/_meta.yml": "name: ACM 模式与复杂度方法论\norder: 3\n",
}


SUPPLEMENTAL_NOTES: dict[str, str] = {
    "01-课程与学习笔记/05-CS336与大模型训练推理/90-Transformer分词与RoPE位置编码推导.md": """---
title: BPE 分词、GQA 与 RoPE 旋转位置编码推导
summary: 从字节级 BPE 词表合并到旋转位置编码的相对距离内积不变性，串联现代 Decoder-only 大模型的关键结构演进。
created: 2026-12-10
updated: 2026-12-22
order: 90
featured: true
tags:
  - llm-principles
  - transformer
  - cs336
---

## Byte-Level BPE 为什么能消灭 `<unk>`

以 `minbpe` 与 [[Lec01&02-分词器|CS336 概述与分词]] 的实现为参照，字节级 BPE（Byte-Level Byte Pair Encoding）直接以 UTF-8 的 $256$ 个基础字节（$0 \\dots 255$）作为初始词表，并在预分词（Pre-tokenization 正则切分，防止跨标点/换行错误合并）后的词块内迭代统计最高频相邻 token 对 $(u, v) \\to w$：

- **词表大小与序列长度的权衡**：词表 $V$ 越大，单 token 压缩率越高（同样文本对应的序列长度 $S$ 更短，直接降低 [[91-PagedAttention与vLLM显存吞吐折中]] 中的注意力计算与 KV Cache 长度），但 Embedding / LM Head 参数矩阵 $2 \\times V \\times d_{\\text{model}}$ 的显存与 Softmax 开销随之线性增长。

## RoPE（旋转位置编码）的相对位置内积性质

设二维子空间上位置 $m$ 的查询向量 $\\mathbf{q}_m \\in \\mathbb{R}^2$ 与位置 $n$ 的键向量 $\\mathbf{k}_n \\in \\mathbb{R}^2$ 写成复数形式，旋转角频率为 $\\theta_i = \\text{base}^{-2i/d}$。对其施加位置相关的复平面旋转：

$$
f_q(\\mathbf{q}, m) = \\mathbf{R}_{\\Theta, m} \\mathbf{q}, \\qquad \\langle f_q(\\mathbf{q}, m), f_k(\\mathbf{k}, n) \\rangle = \\operatorname{Re}\\left( \\mathbf{q}^* \\mathbf{k} \\, e^{i(m - n)\\theta} \\right)
$$

可以看到：虽然旋转变换**独立地**作用在单侧 token（$\\mathbf{q}_m$ 只依赖绝对位置 $m$，$\\mathbf{k}_n$ 只依赖绝对位置 $n$，因此完全兼容线性缓存的 KV Cache 增量解码），但两者的注意力点积却**严格只依赖相对距离 $(m - n)$**！

> [!TIP]- GQA（Grouped-Query Attention）在训练与解码期的双重收益
> 将 $H_q$ 个查询头分为 $G$ 组共享 $H_{kv} = G$ 组键值头（介于 MHA 的 $H_{kv}=H_q$ 与 MQA 的 $H_{kv}=1$ 之间），在几乎不损失多头表达能力的前提下，把解码阶段的内存带宽瓶颈（Memory-bound KV 读取量）直接压缩为原来的 $H_{kv} / H_q$。
""",
    "01-课程与学习笔记/05-CS336与大模型训练推理/91-PagedAttention与vLLM显存吞吐折中.md": """---
title: PagedAttention 与 vLLM 本地推理显存—吞吐折中
summary: 推导多轮 Agent 场景下的 KV Cache 显存开销，梳理无 NVLink 多卡与异构架构下部署 Qwen / Gemma 的实战参数。
created: 2026-12-18
updated: 2026-12-22
order: 91
featured: true
tags:
  - llm-infra
  - vllm
  - inference
---

## 多轮 Agent 评测中的 KV Cache 显存计算

在运行 [[Dual-Gate离线自进化与OpenRCA评测]] 或 SWE-bench 多轮工具调用时，单条轨迹上下文常达 $8\\text{K} \\sim 32\\text{K}$ tokens。设模型层数为 $L$、KV 头数为 $H_{kv}$（GQA 架构下 $H_{kv} \\ll H_q$，具体结构见 [[90-Transformer分词与RoPE位置编码推导]]）、单头维度为 $d_h$、精度字节数为 $b$（FP16/BF16 为 $2$），则序列长度 $S$ 的 KV Cache 占用为：

$$
M_{\\text{KV}}(S) = 2 \\times L \\times H_{kv} \\times d_h \\times S \\times b
$$

当传统连续内存预分配按 `max_model_len` 静态预留时，内部碎片与外部碎片可浪费 $60\\%$ 以上显存；**PagedAttention** 将 KV Cache 切分为固定大小（如 $16$ tokens）的物理块（Blocks），通过逻辑块表按需映射，并使共享同一 System Prompt（如含长 Skill 说明的 Agent 系统提示词）的多轮请求可通过 **Prefix Caching** 零拷贝复用前缀物理块。

## 异构多卡集群部署实战检查清单

在无 NVLink 的多机 PCIe GPU 集群（混合 Ampere 与 Turing 架构）上拉起本地回环推理服务时，有四个极易踩坑的硬件边界：

| 硬件/架构因素 | 典型报错或隐患 | 生产脚本规避方案 |
| :--- | :--- | :--- |
| PCIe 双卡无 P2P/NVLink | 自定义 AllReduce 握手挂起或通信异常 | 显式传入 `--disable-custom-all-reduce` 走标准 NCCL |
| 多模态底座跑纯文本评测 | `Qwen3.5-9B` 默认加载视觉编码器额外占用 2~3 GB 显存 | 传入 `--language-model-only` 仅加载语言模型权重 |
| Turing 架构（SM 7.5，如 T4） | 硬件不支持原生 `bfloat16` 导致启动直接抛错 | 自动探测 Compute Capability $< 8$ 时切换 `--dtype half --enforce-eager` |
| 节点驱动与 `cu130` 轮子版本差 | `Driver version too old` | 数据中心卡挂载官方 `cuda-compat-13-0` 用户态前向兼容 `LD_LIBRARY_PATH` |

```bash
vllm serve /path/to/models/Qwen3.5-9B \\
  --served-model-name Qwen/Qwen3.5-9B \\
  --host 127.0.0.1 --port 18100 \\
  --tensor-parallel-size 2 \\
  --disable-custom-all-reduce \\
  --language-model-only \\
  --max-model-len 32768
```

> [!NOTE] 为什么评测驱动必须绑定 `127.0.0.1` 专用端口段？
> 在多租户共享集群上，将评测推理绑定在回环地址 `127.0.0.1:18100-18110` 并在 `httpx` 中强制 `trust_env=False`，既避免暴露未鉴权公网端口，又彻底阻断环境变量里的代理配置劫持本地推理流量。
""",
    "02-项目笔记/01-OpsGuard-Agent/10-OpsGuard双阶段架构与Code-ACI.md": """---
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

因此 OpsGuard 在运行时将其拆解为 ==受控取证诊断 $\\rightarrow$ 语法门控修复 $\\rightarrow$ 外部独立核验== 三道硬边界，并与 [[Dual-Gate离线自进化与OpenRCA评测]] 共享统一的 `RunContext` 预算账本。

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
> 在 Gemma 4 代码修复消融实验（`v3` $\\rightarrow$ `v7`）中，若无条件强制多子智能体轮询，会挤占主修复循环的轮数预算；而将 `code_analyzer` 限制为**主 Agent 遇跨文件复杂依赖时最多按需调用 1 次、仅返回精简定位摘要**，既隔离了阅读噪音，又保留了主循环充足的编辑与验证轮数。

```python
def verify_python_syntax(path: Path, candidate_source: str) -> str | None:
    \"\"\"在写入工作区前拦截语法损坏，避免浪费后续推理轮次。\"\"\"
    if path.suffix != ".py":
        return None
    try:
        ast.parse(candidate_source, filename=str(path))
    except SyntaxError as exc:
        return f"syntax_error at line {exc.lineno}: {exc.msg}"
    return None
```

关于网关侧如何与高并发业务系统解耦工具回调，可进一步对照 [[34-Go-Python异构Agent网关与Outbox可靠性]]。
""",
    "02-项目笔记/02-OmniDesk/34-Go-Python异构Agent网关与Outbox可靠性.md": """---
title: 3.4 Go + Python 异构网关与 Outbox 可靠性总结
summary: 总结 OmniDesk 与 PulseFeed 中为什么用 Go 独占长连接与事务边界、用 Python 承载多步 Agent 编排，以及如何消除双写不一致。
created: 2026-12-16
updated: 2026-12-22
order: 34
featured: true
tags:
  - golang
  - distributed-systems
  - agent-infra
repo: https://github.com/xiaoxiaoniu1/OmniDesk
---

## 为什么生产级 Agent 系统适合 Go + Python 异构分工

在实时交互型智能体系统（如 `OmniDesk` 智能客服与 `PulseFeed` 实时动态流）中，若用纯 Python 既跑高并发 WebSocket 长连接网关、又跑业务数据库事务与重 CPU/IO 混合检索，极易在流量突发时出现事件循环饥饿或慢连接拖垮推理流。

更清晰的职责切分（参见 [[31-整体架构与分层设计]]）是：

| 层级 | 技术选型 | 独占职责与隔离边界 |
| :--- | :--- | :--- |
| **实时网关与业务事务层** | `Go` (`Gin` / `WebSocket` / `pgx`) | 握手前一次性 Ticket 原子核销、32 分片连接表、双 Goroutine 读写分离、数据库唯一事务写入口 |
| **Agent 编排与混合检索层** | `Python` (`LangGraph` / `PGVector`) | 多步状态机路由、稠密+稀疏混合召回、重排与 `RAGAS` 离线评测；**无权直连业务 MySQL** |
| **跨语言受控工具回调** | `gRPC` (`BusinessToolService`) | Python Agent 发起创建/转派工单时，必须携带幂等键经 gRPC 回调 Go 侧统一落库，理念与 [[10-OpsGuard双阶段架构与Code-ACI]] 的工具权限收口一脉相承 |

## Transactional Outbox 消除“写库 + 发消息”双写竞态

无论是工单状态变更投递 Kafka，还是 [[03-后端改造与故障实验|PulseFeed 动态发布投递 RabbitMQ]]，业务写库与消息总线投递都不能直接做无事务双写：

```go
func PublishPostWithOutbox(ctx context.Context, db *sql.DB, post Post, evt OutboxEvent) error {
    tx, err := db.BeginTx(ctx, nil)
    if err != nil {
        return err
    }
    defer tx.Rollback()

    // 1. 乐观锁更新草稿状态为 published，天然保证确认发布幂等
    res, err := tx.ExecContext(ctx,
        `UPDATE drafts SET status = 'published', version = version + 1
         WHERE id = $1 AND status = 'draft' AND version = $2`,
        post.DraftID, post.ExpectedVersion,
    )
    if err != nil {
        return err
    }
    if rows, _ := res.RowsAffected(); rows == 0 {
        return ErrConcurrentOrDuplicatePublish
    }

    // 2. 同库同事务写入 Outbox 表，由后台 Relay Worker 批量异步投递并幂等消费
    if _, err := tx.ExecContext(ctx,
        `INSERT INTO outbox_events (event_id, topic, payload, status) VALUES ($1, $2, $3, 'pending')`,
        evt.ID, evt.Topic, evt.Payload,
    ); err != nil {
        return err
    }
    return tx.Commit()
}
```

> [!WARNING] WebSocket 升级（HTTP 101）前的路由预注册细节
> 在多实例实时推送中，必须在冲刷 `HTTP 101 Switching Protocols` 响应头**之前**完成在线路由预注册（若升级失败再执行 `defer` 回滚注销），否则握手刚完成的极短窗口内异步下行消息会出现路由空洞。
""",
    "03-论文/01-Agent与自进化精读/Dual-Gate离线自进化与OpenRCA评测.md": """---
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

我们在 [[10-OpsGuard双阶段架构与Code-ACI]] 的 `OpenRCAObservationBackend` 中实现了论文倡导的 **Fault-Free Profiles（无故障基线画像）**：对每个候选 `(component, metric)` 序列，严格仅读取故障窗口起点 $t_{\\text{start}}$ 之前的正常基线窗口 $[t_{\\text{start}} - W, t_{\\text{start}})$，计算总体均值 $\\mu_0$、总体标准差 $\\sigma_0$ 与 $P_{95}$，再评估故障窗口峰值偏离度与最早突破 $3\\sigma_0$ 的异常时刻：

$$
\\begin{aligned}
Z_{\\text{peak}}(c, m) &= \\frac{\\max_{t \\in [t_{\\text{start}}, t_{\\text{end}}]} x_{c,m}(t) - \\mu_0}{\\sigma_0} \\\\
t_{\\text{onset}}(c, m) &= \\min \\left\\{ t \\in [t_{\\text{start}}, t_{\\text{end}}] \\;\\middle|\\; |x_{c,m}(t) - \\mu_0| > 3\\sigma_0 \\right\\}
\\end{aligned}
$$

排序时优先对齐最早异常起点 $t_{\\text{onset}}$，其次按 $|Z_{\\text{peak}}|$ 降序排列，从而把**最早失稳的根因组件**排到下游被拖累组件之前。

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
""",
    "03-论文/02-大模型经典与技术报告/00-本地论文库阅读索引与脉络.md": """---
title: 大模型核心文献与技术报告阅读脉络
summary: 梳理本地知识库归档的 16 篇大模型基础架构、对齐强化学习、Agent 推理及前沿技术报告的核心贡献与对应课程/项目联动入口。
created: 2026-12-15
updated: 2026-12-22
order: 1
featured: true
tags:
  - paper-reading
  - llm
  - agent
---

> [!NOTE] 阅读与自动同步说明
> 本页汇总本地 Obsidian `01-课程与知识笔记/论文/` 书架中的核心文献与技术报告。每当在本地 `论文/` 目录补完单篇精读笔记保存后，后台自动同步服务会将其增量发布到本专栏。

## 一、Transformer 架构、扩展定律与多模态基石

| 文献 | 年份与机构 | 核心突破与关注问题 | 站内关联笔记 |
| :--- | :--- | :--- | :--- |
| **Attention Is All You Need** | NeurIPS 2017 · Google | 提出纯自注意力编码器-解码器架构、Scaled Dot-Product Attention 与多头并行表示 | [[90-Transformer分词与RoPE位置编码推导]] · [[Lec01&02-分词器]] |
| **Scaling Laws for Neural Language Models** | 2020 · OpenAI | 揭示交叉熵损失随参数量 $N$、数据量 $D$ 与算力 $C$ 的幂律下降关系 | [[Lec03-Pytorch 与资源核算]] · [[07-大模型数据学习路线]] |
| **CLIP** | ICML 2021 · OpenAI | 大规模图文对比学习实现零样本跨模态对齐，成为现代 VLM 视觉编码器底座 | [[13 注意力机制]] |
| **A Survey of Large Language Models** | RUC Survey | 系统梳理预训练数据清洗、架构变体（RoPE/GQA/SwiGLU）、指令微调与评测基准全貌 | [[08-AI_Systems_and_Inference_Engineering_完整学习路线]] |

## 二、指令微调、RLHF 对齐与推理强化学习

| 文献 | 年份与机构 | 核心突破与关注问题 | 站内关联笔记 |
| :--- | :--- | :--- | :--- |
| **InstructGPT** | NeurIPS 2022 · OpenAI | 确立 `SFT -> Reward Model -> PPO` 三阶段人类反馈强化学习（RLHF）对齐流水线 | [[06-SFT与RL学习路线]] |
| **Helpful and Harmless Assistant with RLHF** | 2022 · Anthropic | 探讨有用性与无害性的帕累托权衡与偏好数据构建 | [[06-SFT与RL学习路线]] |
| **DeepSeek-R1 Technical Report** | 2025 · DeepSeek | 基于纯可验证奖励与 `GRPO` 激发长思维链涌现，并通过蒸馏迁移推理能力 | [[11-Agentic-RL]] · [[Dual-Gate离线自进化与OpenRCA评测]] |

## 三、Agent 推理工具协同与递归自我改进（RSI）

| 文献 | 年份与机构 | 核心突破与关注问题 | 站内关联笔记 |
| :--- | :--- | :--- | :--- |
| **Chain-of-Thought Prompting** | NeurIPS 2022 · Google | 证明显式中间推理步骤能显著解锁大模型在多步推理上的能力 | [[02-Prompt工程备忘]] |
| **ReAct: Synergizing Reasoning and Acting** | ICLR 2023 · Princeton & Google | 将显式推理轨迹（Thought）与外部环境交互动作（Action / Observation）交织闭环 | [[10-OpsGuard双阶段架构与Code-ACI]] |
| **The Last AI Built by Humans: Toward Genuine RSI** | arXiv 2609.11873 | 系统界定真正递归自我改进（RSI）的四维判据与安全验证边界（**已完成全文精读**） | [[The Last AI Built by Humans Toward Genuine Recursive Self-Improvement]] |

## 四、前沿旗舰基座技术报告

| 技术报告 | 工程与系统关注重点 | 站内关联笔记 |
| :--- | :--- | :--- |
| **GPT-4 Technical Report** | 可预测扩展基础设施（Predictable Scaling）与多模态安全对齐评测体系 | [[08-AI_Systems_and_Inference_Engineering_完整学习路线]] |
| **The Llama 3 Herd of Models (`LlaMA 3.1`)** | $15\\text{T}+$ 高质量语料管线、GQA 128K 长上下文扩展与后训练防幻觉合成数据 | [[91-PagedAttention与vLLM显存吞吐折中]] |
| **DeepSeek-V4 & GLM-5 Technical Reports** | 稀疏 MoE 负载均衡、MLA 低秩键值压缩与原生 Agentic 工具调用/代码修复后训练流水线 | [[10-OpsGuard双阶段架构与Code-ACI]] |
""",
}


def is_blocked_path(rel: Path) -> bool:
    s = rel.as_posix()
    for part in rel.parts:
        if part.startswith("."):
            return True
    return any(tok in s for tok in BLOCKED_SUBSTRINGS)


def is_completed_lc_problem(text: str) -> bool:
    front, body = split_front_matter(text)
    if "![" in body:
        return True
    mastery = str(front.get("mastery") or "").strip()
    if mastery and mastery not in {"未学", "null"}:
        return True
    for key in ("r1_result", "r2_result", "hot_result", "nc_result"):
        val = str(front.get(key) or "").strip()
        if val and val not in {"未开始", "null"}:
            return True
    for code in re.findall(r"```(?:python|cpp|go|java)?\s*(.*?)```", body, re.S):
        c = code.strip()
        if not c:
            continue
        if c in (
            "# 先独立编码或关闭题解重写，再保留自己的版本。",
            "# 在这里保存包含solve()的完整程序；先参考“ACM与面试表达”。",
        ):
            continue
        if re.fullmatch(
            r"import sys\s+def solve\(\):\s+pass\s+if __name__ == [\"']__main__[\"']:\s+solve\(\)",
            c,
        ):
            continue
        return True
    return len(text) > 1350


def flat_note_filename(rel: Path, prefix: str = "") -> str:
    """Turn nested `.../01-智能体系统导论/note.md` into flat `01-智能体系统导论.md`."""
    if rel.stem.lower() in {"note", "index", "readme"} and len(rel.parts) >= 2:
        base = rel.parts[-2] + ".md"
    else:
        base = rel.name
    return f"{prefix}{base}" if prefix else base


def map_vault_note_to_section(rel: Path, raw_text: str) -> Path | None:
    """Strictly 2-level mapping: `<01-Section>/<01-TopicGroup>/<FlatNote.md>`."""
    if is_blocked_path(rel):
        return None
    _, body = split_front_matter(raw_text)
    if len(body.strip()) < 30:
        return None

    parts = rel.parts
    top = parts[0]

    # 1. 00-学习路线与求职 (technical roadmaps only; progress trackers already blocked)
    if top == "00-学习路线与求职":
        if rel.name == "01-算法与计算机基础.md":
            return Path("04-算法/03-ACM模式与方法论/01-算法与计算机基础总纲.md")
        if rel.name == "05-Agent学习与笔记入口.md":
            return Path("01-课程与学习笔记/04-Agent框架与多智能体实战/03-Agent学习与问题选课指南.md")
        if parts[1] == "后端学习":
            return Path("01-课程与学习笔记/08-计算机系统与后端基础") / f"90-{rel.name}"
        return Path("01-课程与学习笔记/05-CS336与大模型训练推理") / f"95-{rel.name}"

    # 2. 01-课程与知识笔记
    if top == "01-课程与知识笔记" and len(parts) >= 2:
        domain = parts[1]

        if domain == "论文":
            return Path("03-论文/02-大模型经典与技术报告") / flat_note_filename(rel)

        if domain == "算法与ACM" and len(parts) >= 3:
            sub_cat = parts[2]
            if sub_cat == "03-专题教程":
                return Path("04-算法/01-核心算法专题") / rel.name
            if sub_cat == "02-题目笔记":
                if not is_completed_lc_problem(raw_text):
                    return None
                return Path("04-算法/02-题目推导与图解") / rel.name
            if sub_cat == "99-使用说明":
                return Path("04-算法/03-ACM模式与方法论") / rel.name
            return None

        if domain == "LLM" and len(parts) >= 3:
            sub_llm = parts[2]
            if sub_llm == "RSI":
                return Path("03-论文/01-Agent与自进化精读") / flat_note_filename(rel)

            if sub_llm == "Agent" and len(parts) >= 4:
                ag_sub = parts[3]
                if ag_sub == "CS329Z × CMU 11-768":
                    if len(parts) >= 5 and parts[4] == "Stanford CS329Z":
                        if rel.name == "课程目录.md":
                            return Path("01-课程与学习笔记/01-Stanford-CS329Z/00-Stanford-CS329Z课程导览.md")
                        return Path("01-课程与学习笔记/01-Stanford-CS329Z") / flat_note_filename(rel)
                    if len(parts) >= 5 and parts[4] == "CMU 11-768":
                        return Path("01-课程与学习笔记/02-CMU-11-768") / flat_note_filename(rel)
                    return Path("01-课程与学习笔记/02-CMU-11-768/00-CS329Z与CMU11-768双课对照导览.md")

                if ag_sub == "Coding Agent Harness":
                    return Path("01-课程与学习笔记/03-Coding-Agent与Claude-Code") / f"01-{rel.name}"
                if ag_sub == "learn-claude-code":
                    return Path("01-课程与学习笔记/03-Coding-Agent与Claude-Code") / f"10-{rel.name}"
                if ag_sub == "Hello-agent":
                    chap_prefix = ""
                    if len(parts) >= 5 and parts[4].startswith("第四章"):
                        chap_prefix = "04-"
                    elif len(parts) >= 5 and parts[4].startswith("第六章"):
                        chap_prefix = "06-"
                    elif len(parts) >= 5 and parts[4].startswith("第七章"):
                        chap_prefix = "07-"
                    return Path("01-课程与学习笔记/04-Agent框架与多智能体实战") / f"20-{chap_prefix}{flat_note_filename(rel)}"
                return Path("01-课程与学习笔记/04-Agent框架与多智能体实战") / f"01-{flat_note_filename(rel)}"

            if sub_llm == "Prompt备忘.md":
                return Path("01-课程与学习笔记/04-Agent框架与多智能体实战/02-Prompt工程备忘.md")
            if sub_llm == "CS336":
                prefix = "10-" if "课程" in parts else "20-Assignment1-"
                return Path("01-课程与学习笔记/05-CS336与大模型训练推理") / f"{prefix}{flat_note_filename(rel)}"
            if sub_llm == "Andrej karpathy：从零构建GPT":
                return Path("01-课程与学习笔记/05-CS336与大模型训练推理/30-Karpathy-nanoGPT-model逐行解析.md")
            if sub_llm == "动手学深度学习章节笔记":
                return Path("01-课程与学习笔记/06-动手学深度学习与PyTorch") / rel.name
            if sub_llm == "数学基础与Pytorch.md":
                return Path("01-课程与学习笔记/06-动手学深度学习与PyTorch/00-数学基础与PyTorch.md")
            return Path("01-课程与学习笔记/04-Agent框架与多智能体实战") / flat_note_filename(rel)

        if domain == "CS" and len(parts) >= 3:
            sub_cs = parts[2]
            if sub_cs == "斯坦福 CS146S 现代软件开发":
                if "视频补充" in parts or "课堂录像" in parts:
                    return Path("01-课程与学习笔记/03-Coding-Agent与Claude-Code") / f"30-{flat_note_filename(rel)}"
                if rel.name == "课程目录.md":
                    return Path("01-课程与学习笔记/07-现代软件工程/00-Stanford-CS146S课程导览.md")
                if rel.name == "两门课的作业与工作应用.md":
                    return Path("01-课程与学习笔记/07-现代软件工程/15-CS146S与生成式软工作业对照.md")
                return Path("01-课程与学习笔记/07-现代软件工程") / f"01-{flat_note_filename(rel)}"

            if sub_cs == "生成式软件工程":
                if rel.name == "课程目录.md":
                    return Path("01-课程与学习笔记/07-现代软件工程/20-南大生成式软件工程课程导览.md")
                return Path("01-课程与学习笔记/07-现代软件工程") / f"21-{flat_note_filename(rel)}"

            if sub_cs == "后端面试":
                return Path("01-课程与学习笔记/08-计算机系统与后端基础") / rel.name
            if sub_cs == "FastAPI":
                return Path("01-课程与学习笔记/08-计算机系统与后端基础") / f"20-FastAPI-{rel.name}"
            if sub_cs == "计算机网络":
                return Path("01-课程与学习笔记/08-计算机系统与后端基础") / f"30-计网-{flat_note_filename(rel)}"
            if sub_cs == "操作系统":
                return Path("01-课程与学习笔记/08-计算机系统与后端基础") / f"40-OS-{flat_note_filename(rel)}"
            return Path("01-课程与学习笔记/08-计算机系统与后端基础") / f"50-{flat_note_filename(rel)}"

    # 3. 02-项目实战笔记 -> strictly 1 subfolder level under 02-项目笔记/
    if top == "02-项目实战笔记" and len(parts) >= 2:
        proj = parts[1]
        if proj == "OpsGuard-Agent":
            return Path("02-项目笔记/01-OpsGuard-Agent") / flat_note_filename(rel)
        if proj == "OmniDesk":
            # Flatten Part 1..Part 5 cleanly in numeric order (11, 12, 20, 31..33, 41..43, 51..57)
            if len(parts) == 3:
                if rel.name.startswith("Part 0"):
                    return Path("02-项目笔记/02-OmniDesk/00-前置导读-gRPC与LangGraph双栈基础.md")
                if rel.name.startswith("Part 2"):
                    return Path("02-项目笔记/02-OmniDesk/20-项目本地与容器化运行指南.md")
                return Path("02-项目笔记/02-OmniDesk") / rel.name
            part_folder = parts[2]
            part_m = re.match(r"Part\s*(\d+)", part_folder)
            p_num = part_m.group(1) if part_m else "9"
            sub_m = re.match(r"0?(\d+)[-_](.+)$", rel.name)
            if sub_m:
                return Path("02-项目笔记/02-OmniDesk") / f"{p_num}{sub_m.group(1)}-{sub_m.group(2)}"
            return Path("02-项目笔记/02-OmniDesk") / f"{p_num}0-{rel.name}"
        if proj == "PulseFeed":
            if len(parts) == 3:
                return Path("02-项目笔记/03-PulseFeed") / flat_note_filename(rel)
            part_folder = parts[2]
            part_m = re.match(r"Part\s*(\d+)", part_folder)
            p_num = part_m.group(1) if part_m else "9"
            sub_m = re.match(r"0?(\d+)[-_](.+)$", rel.name)
            if sub_m:
                return Path("02-项目笔记/03-PulseFeed") / f"{p_num}{sub_m.group(1)}-{sub_m.group(2)}"
            return Path("02-项目笔记/03-PulseFeed") / f"{p_num}0-{rel.name}"
        if proj == "ModelScope-5.1":
            return Path("02-项目笔记/04-Agent算法与系统赛事/01-ModelScope-5.1-个人智能体评测基准.md")
        if proj == "WSDM-2027":
            return Path("02-项目笔记/04-Agent算法与系统赛事/02-WSDM-2027-Agentic-Search赛事与实验.md")

    return None


def index_vault_assets(vault: Path) -> dict[str, Path]:
    by_name: dict[str, Path] = {}
    for p in sorted(vault.rglob("*")):
        if p.is_file() and p.suffix.lower() in ASSET_EXTS:
            rel = p.relative_to(vault)
            if any(part.startswith(".") for part in rel.parts) or "99-资料归档" in rel.as_posix():
                continue
            by_name.setdefault(p.name.casefold(), p)
    return by_name


def find_note_assets(src_md: Path, body: str, vault: Path, asset_map: dict[str, Path], note_stem: str) -> list[tuple[Path, Path]]:
    """Scope each note's assets under `_media/<note_stem>/...` so flattened lectures never collide."""
    pairs: list[tuple[Path, Path]] = []
    seen: set[Path] = set()
    raw_refs = [*WIKI_EMBED_RE.findall(body), *MD_IMG_RE.findall(body)]

    for raw in raw_refs:
        target = unquote(raw.strip()).split("#", 1)[0].strip()
        if not target or target.startswith(("http://", "https://", "data:")):
            continue
        local = (src_md.parent / target).resolve()
        if local.is_file() and local.is_relative_to(vault) and local.suffix.lower() in ASSET_EXTS:
            try:
                rel_to_note = local.relative_to(src_md.parent.resolve())
                dest_sub = Path("_media") / note_stem / rel_to_note
            except ValueError:
                dest_sub = Path("_media") / note_stem / local.name
        else:
            fallback = asset_map.get(Path(target).name.casefold())
            if not fallback or not fallback.is_file():
                continue
            local = fallback
            dest_sub = Path("_media") / note_stem / local.name

        if local.suffix.lower() in RASTER_TO_WEBP:
            dest_sub = dest_sub.with_suffix(".webp")

        if dest_sub not in seen:
            seen.add(dest_sub)
            pairs.append((local, dest_sub))
    return pairs


def sanitize_public_markdown(text: str) -> str:
    text = re.sub(r"/Users/xx(?=/|$|\s|\"|'|`)", "~", text)
    text = re.sub(r"/data1/xli(?=/|$|\s|\"|'|`)", "/workspace", text)
    return text


def _convert_or_copy_one(job: tuple[str, str]) -> int:
    src_str, dst_str = job
    src = Path(src_str)
    dst = Path(dst_str)
    if dst.is_file() and dst.stat().st_mtime >= src.stat().st_mtime:
        return dst.stat().st_size
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() in RASTER_TO_WEBP and dst.suffix.lower() == ".webp":
        try:
            from PIL import Image

            with Image.open(src) as im:
                if im.mode not in ("RGB", "RGBA"):
                    im = im.convert("RGBA" if "A" in im.getbands() else "RGB")
                im.thumbnail((1440, 1440), Image.Resampling.LANCZOS)
                im.save(dst, "WEBP", quality=80, method=4)
            return dst.stat().st_size
        except Exception:
            fallback = dst.with_suffix(src.suffix.lower())
            shutil.copy2(src, fallback)
            return fallback.stat().st_size
    shutil.copy2(src, dst)
    return dst.stat().st_size


def sync_all_four_sections(vault: Path, dry_run: bool = False) -> tuple[int, int]:
    asset_map = index_vault_assets(vault)
    note_plan: list[tuple[Path, Path, str]] = []
    vault_map: dict[str, list[str]] = {}
    image_jobs: dict[str, str] = {}

    for src_md in sorted(vault.rglob("*.md")):
        rel = src_md.relative_to(vault)
        if any(part.startswith(".") for part in rel.parts):
            continue
        raw_text = src_md.read_text(encoding="utf-8", errors="replace")
        front, body = split_front_matter(raw_text)
        if str(front.get("publish", "true")).lower() == "false":
            continue
        dst_rel = map_vault_note_to_section(rel, raw_text)
        if dst_rel is None:
            continue

        note_plan.append((src_md, dst_rel, sanitize_public_markdown(raw_text)))
        orig_no_ext = rel.with_suffix("").as_posix()
        keys = [orig_no_ext, src_md.stem]
        if src_md.stem.lower() in {"note", "index", "readme"} and len(rel.parts) >= 2:
            keys.append(rel.parent.as_posix())
            keys.append(rel.parts[-2])
        vault_map[dst_rel.as_posix()] = keys

        for src_asset, dest_sub in find_note_assets(src_md, body, vault, asset_map, dst_rel.stem):
            dst_asset = CONTENT_DIR / dst_rel.parent / dest_sub
            image_jobs[str(dst_asset)] = str(src_asset)

    group_counts: dict[str, int] = {}
    for _, dst_rel, _ in note_plan:
        gk = f"{dst_rel.parts[0]}/{dst_rel.parts[1]}"
        group_counts[gk] = group_counts.get(gk, 0) + 1
    for sup_rel in SUPPLEMENTAL_NOTES:
        sp = Path(sup_rel).parts
        gk = f"{sp[0]}/{sp[1]}"
        group_counts[gk] = group_counts.get(gk, 0) + 1

    total_notes = len(note_plan) + len(SUPPLEMENTAL_NOTES)
    print(f"Obsidian Vault: {vault} (read-only)")
    for gk in sorted(group_counts):
        print(f"  • {gk}: {group_counts[gk]} notes")
    print(f"  Total curated notes: {total_notes}, referenced figures: {len(image_jobs)}")

    if dry_run:
        return total_notes, len(image_jobs)

    CONTENT_DIR.mkdir(parents=True, exist_ok=True)
    expected_files: set[Path] = {CONTENT_DIR / "_vault_map.json"}
    for meta_rel in SECTION_METAS:
        expected_files.add(CONTENT_DIR / meta_rel)
    for _, dst_rel, _ in note_plan:
        expected_files.add(CONTENT_DIR / dst_rel)
    for sup_rel in SUPPLEMENTAL_NOTES:
        expected_files.add(CONTENT_DIR / sup_rel)
    for dst_asset_str in image_jobs:
        expected_files.add(Path(dst_asset_str))

    for existing in sorted(CONTENT_DIR.rglob("*"), reverse=True):
        if existing.is_file() and existing not in expected_files:
            existing.unlink()
        elif existing.is_dir() and not any(existing.iterdir()):
            existing.rmdir()

    for meta_rel, meta_body in SECTION_METAS.items():
        p = CONTENT_DIR / meta_rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(meta_body, encoding="utf-8")

    for src_md, dst_rel, sanitized_text in note_plan:
        dst_path = CONTENT_DIR / dst_rel
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_text(sanitized_text, encoding="utf-8")
        st = src_md.stat()
        os.utime(dst_path, (st.st_atime, st.st_mtime))

    for sup_rel, sup_content in SUPPLEMENTAL_NOTES.items():
        dst_path = CONTENT_DIR / sup_rel
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_text(sup_content, encoding="utf-8")

    (CONTENT_DIR / "_vault_map.json").write_text(
        json.dumps(vault_map, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    jobs_list = [(src_s, dst_s) for dst_s, src_s in image_jobs.items()]
    workers = min(8, max(1, (os.cpu_count() or 4)))
    total_bytes = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for sz in pool.map(_convert_or_copy_one, jobs_list, chunksize=32):
            total_bytes += sz

    # Clean up any empty directories remaining after pruning
    for existing in sorted(CONTENT_DIR.rglob("*"), reverse=True):
        if existing.is_dir() and not any(existing.iterdir()):
            existing.rmdir()

    print(f"Synced & compressed {len(jobs_list)} figures -> {total_bytes / (1024 * 1024):.2f} MB WebP assets.")
    return total_notes, len(jobs_list)


def list_vault(vault: Path) -> None:
    print(f"Obsidian Vault: {vault}\n")
    for top in sorted(p for p in vault.iterdir() if p.is_dir() and not is_blocked_path(p.relative_to(vault))):
        notes = [m for m in top.rglob("*.md") if not is_blocked_path(m.relative_to(vault))]
        print(f"  {top.name}/  ({len(notes)} notes)")
        for sub in sorted(s for s in top.iterdir() if s.is_dir() and not is_blocked_path(s.relative_to(vault))):
            sub_notes = [m for m in sub.rglob("*.md") if not is_blocked_path(m.relative_to(vault))]
            print(f"    └─ {sub.name}/  ({len(sub_notes)} notes)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vault", type=Path, default=DEFAULT_VAULT, help="Local Obsidian vault root (read-only)")
    parser.add_argument("--sync-all", action="store_true", help="Sync all 4 structured 2-level sections from vault")
    parser.add_argument("--list", action="store_true", help="List available Obsidian folders and note counts")
    parser.add_argument("--dry-run", action="store_true", help="Preview files without writing")
    parser.add_argument("--build", action="store_true", help="Run build.py after syncing")
    args = parser.parse_args()

    vault = args.vault.expanduser().resolve()
    if not vault.is_dir():
        raise SystemExit(f"Vault directory not found: {vault}")

    if args.list:
        list_vault(vault)
        return

    sync_all_four_sections(vault, dry_run=args.dry_run)
    if args.build and not args.dry_run:
        build()


if __name__ == "__main__":
    main()
