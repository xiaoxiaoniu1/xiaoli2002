---
tags:
  - 学习/项目路线
  - 赛事/ModelScope51
---

# ModelScope 5.1（AIHT2027）· 低并发事件驱动 Personal Agent 框架

[[00-学习路线与求职/00-学习导航|八周总导航]] · [[00-学习路线与求职/03-LLM与Agent/01-并行学习总表#建议学习顺序|LLM 与 Agent 学习顺序]] · [[00-学习路线与求职/04-项目与求职/01-五个项目与知识点对照#五个项目怎么连起 LLM 与 Agent|五个项目对照]] · [[00-学习路线与求职/02-后端与计算机基础/资料速查/01-Go与中间件|异步队列与并发参考]] · [[00-学习路线与求职/03-LLM与Agent/08-推理与部署|AI Systems 与端侧推理]]

**先做一次延迟分析**　[[02-项目实战笔记/ModelScope-5.1/01-从一条消息学多模态与调度|从一条消息学多模态与调度]]。先算首字延迟，再用 1 秒和 5 秒两种等待上限检验相关信息能否进入上下文。

**按需补原理**　用 [[00-学习路线与求职/03-LLM与Agent/03-LLM原理与多模态#L07 多模态 ViT、CLIP 与 VLM|L07 多模态输入]] 看截图和语音怎样转成事件，用 [[00-学习路线与求职/03-LLM与Agent/04-Agent系统与工程#A10 主动式 Agent|A10 主动式 Agent]] 判断何时提醒。读 [tests/test_runtime.py](file://~/Developer/modelscope51-personal-agent/tests/test_runtime.py) 的 `golden_meeting_storm` 回放，固定并发为 1，对比 `direct` 与 `matter` 的 Token 用量、关键事件召回和主对话首字延迟。

## 官方课题信息

- **课题名称**：方向五 · Personal Agent / 课题 5.1 —— 低并发模型下的事件驱动 Personal Agent 框架与高频信号处理
- **出题方 & Mentor**：Simplex AI（张博、邢哲宁）
- **参考资料**：[Linger 主仓](https://github.com/simplexai-labs/linger) · [Linger 文档](https://heylinger.com/docs) · [PolyStrata 本地推理引擎](https://github.com/simplexai-labs/PolyStrata) · [魔搭全栈生态接入指南](https://modelscope.cn/posts/440104)

## 本地仓库结构与快捷命令

- **本地路径**：`~/Developer/modelscope51-personal-agent`
- **个人仓库**：[xiaoxiaoniu1/modelscope51-personal-agent](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent)（**公开仓库 + `MIT` 协议**，决赛前同步关联魔搭 ModelScope 远端）
- **公开安全红线**：**严禁向该公开仓提交任何真实个人屏幕截图、私密聊天记录、服务器 IP 或 API Key**，所有 `benchmarks/traces/` 均使用合成/脱敏信号流！

| 目录 / 模块 | 职责与核心机制 |
| --- | --- |
| `src/pa/schema.py` & `perception.py` | 多模态统一事件信封格式与三类以上信号源适配器（外部硬件模拟/语音流、本机屏幕截图 Vision OCR 与系统状态、IM/邮件/日程高频通知） |
| `scripts/macos_vision_ocr.swift` | Apple Silicon 原生 Vision OCR 本机屏幕文本提取器（零云端泄露、低开销预处理） |
| `src/pa/reducer.py` & `policy.py` | 时间窗事件去重、同类折叠归约器（增量上下文构建）与 **Chat 自然语言动态修改关注/过滤策略并即时热生效** |
| `src/pa/scheduler.py` & `model.py` | **低并发（`concurrency=1~2`）非阻塞优先级调度器**：四级路由（立刻提醒 / 晚点汇总 / 静默记录 / 忽略）、急事插队抢占、前台提问可能需要等待相关事项，分别核对依赖等待与网关排队 |
| `src/pa/replay.py`、`store.py`、`cli.py` | 确定性高频信号流回放引擎、SQLite 状态存储与 CLI 评测对比入口（FCFS 直接推送基线 vs 事件归约调度） |
| `benchmarks/traces/` | 开发轨迹与冒烟样例（`golden_meeting_storm`、`s1` 实验室群聊风暴、`s2` 3090 机器急事抢占、`s3` 面试通知去重、`s4` 编码专注热更规则、`s5` 五路急事碰撞边界、`s6` 新领域）。`benchmarks/blind_test/` 存放 S7–S12，留作独立评测 |
| `docs/proposal/proposal.md` | 1 页开题 Proposal 稿件与 `docs/experiments/experiment-log.md` 量化对照实验台账 |

- **快速回归测试命令**：
  - `cd ~/Developer/modelscope51-personal-agent && uv run pytest -q tests/test_runtime.py`

## 三阶段任务与硬性验收标准

| 阶段 | 核心交付内容 | 关键验收红线 |
| --- | --- | --- |
| **开题 Proposal** | 提交 `docs/proposal/proposal.md`：明确 ≥3 种多模态信号源（含外部硬件 + 本机设备）、事件格式、低并发非阻塞调度架构、Chat 动态定制机制与基线评测方案 | 经 Mentor 审核确认后进入正式检查阶段 |
| **Phase 1 · 多模态接入与回放基线** | 跑通 ≥3 种不同模态信号源（外部硬件语音/眼镜模拟流 + 本机截图 OCR/系统状态 + 高频通知）与多场景回放集；跑出“来一条直接调用模型（FCFS）”基线 | 产出日常低频、突发消息风暴、重复通知、急事插队四类场景的基线延迟与 Token 消耗 |
| **Phase 2 · 低并发调度与动态定制** | 完善 `reducer.py`、`scheduler.py` 与 `policy.py`：过滤噪音、同类合并、急事插队、攒着汇总；主对话零阻塞；Chat 自然语言实时热更过滤/关注策略 | `concurrency=1~2` 持续消息风暴下，主 Chat 响应延迟不受后台队列拖累，规则即时生效 |
| **Phase 3 · 端到端 Demo 与对照报告** | 同步开源至 GitHub + ModelScope 的独立框架、一键复现多模态 Demo（含录屏）与完整对照评测报告（含失败案例归因）；**建议额外在 Mac 本机接入 `llama.cpp / MLX / PolyStrata` 量化小模型跑一组 `concurrency=1` 真机对照**（直接沉淀为 [[00-学习路线与求职/03-LLM与Agent/08-推理与部署#端侧 AI 免绕弯直通路径\|端侧 AI Step 0 代表作]]） | 同等信号流与低并发模型下，**相较直接推送基线降低 80% 以上 Token 开销**，关键急事不漏报、低误打扰，并产出端侧真机 TTFT / TPOT / 内存指标 |

## 阶段推进与评测记录

| 日期 | 推进阶段 / 场景 | 调度或归约改动 | 证据与指标口径（按实验填写） | 下一步 |
| --- | --- | --- | --- | --- |
| 2026-12-25 | S5 · 已有记录复核 | 对齐提问、提交、首字三个时刻 | [[02-项目实战笔记/ModelScope-5.1/01-从一条消息学多模态与调度\|原始日志与计算题]] · 单轮与三次均值分开 | 哪部分等待会随并发变化？ |
| 2026-12-25 | 本地模拟 | 等待上限 1 秒和 5 秒 | 两种输入快照检查通过，不计入真机运行次数 | 先预测缩短等待的代价 |
| | | | | |
