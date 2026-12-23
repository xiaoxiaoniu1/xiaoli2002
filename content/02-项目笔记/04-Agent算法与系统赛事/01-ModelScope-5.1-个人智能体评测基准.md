---
tags:
  - 学习/项目路线
  - 赛事/ModelScope51
---

# ModelScope 5.1（AIHT2027）· 低并发事件驱动 Personal Agent 框架

[[00-学习路线与求职/00-学习导航|总导航]] · [[00-学习路线与求职/05-Agent学习与笔记入口|编排与调度课]] · [[00-学习路线与求职/后端学习/02-Go后端文档与AI路线|Go 并发与通道]] · [[00-学习路线与求职/08-AI_Systems_and_Inference_Engineering_完整学习路线|AI Systems 与推理]]

## 官方课题信息（已核实）

- **课题名称**：方向五 · Personal Agent / 课题 5.1 —— 低并发模型下的事件驱动 Personal Agent 框架与高频信号处理
- **出题方 & Mentor**：Simplex AI（张博、邢哲宁）
- **参考资料**：[Linger 主仓](https://github.com/simplexai-labs/linger) · [Linger 文档](https://heylinger.com/docs) · [PolyStrata 本地推理引擎](https://github.com/simplexai-labs/PolyStrata) · [魔搭全栈生态接入指南](https://modelscope.cn/posts/440104)

## 仓库建立与开源交付规范（官方规则）

1. **必须建立「独立开源项目仓库」（无需 Fork `PolyStrata`）**：
   - 核心交付物 1 要求交付**不绑死模型、可独立安装运行的独立项目（CLI / SDK / Daemon 形态）**，推荐采用 **`MIT` 或 `Apache-2.0`** 开源许可证。
   - 向 `simplexai-labs/linger` 提 PR 属于**独立开源仓库之外的可选附加贡献**，不是主仓替代品。
2. **本地一仓、双平台同步开源**：
   - **本地路径**：`~/Developer/modelscope51-personal-agent`
   - **个人仓库**：[xiaoxiaoniu1/modelscope51-personal-agent](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent)（**公开** + `MIT` 协议，后续绑定魔搭 ModelScope 远端同步开源；注意提交前严查脱敏）。
   - **公开安全红线**：全量源码、**合成/脱敏**信号回放集、评测脚本公开；**严禁混入真实个人屏幕截图隐私、聊天记录与 API 密钥**。

## 三阶段任务与硬指标

| 阶段 | 核心交付内容 | 关键验收指标 |
| --- | --- | --- |
| **开题 Proposal** | 1 页开题报告：明确 ≥3 种多模态信号源、事件结构、低并发调度架构、Chat 动态规则机制与评测基线 | 经 Mentor 审核确认后进入开发 |
| **Phase 1 · 信号与回放集** | 接入 **≥3 种不同模态信号源**（至少 1 种外部硬件模拟/回放流如眼镜/摄像头/语音 + 至少 1 种本机设备信号如截图/系统状态 + 常见消息/日程通知）；构建高频回放基准并跑通“来一条调一次模型”基线 | 覆盖日常低频、突发消息风暴、重复通知、急事插队四类回放场景，产出基线延迟与 Token 数据 |
| **Phase 2 · 事件框架与调度** | 实现 LLM-friendly 事件结构与增量上下文；支持「过滤噪音、合并同类、急事插队、攒着汇总」及四级路由（立刻提醒 / 晚点汇总 / 静默记录 / 忽略）；主对话非阻塞；**支持通过 Chat 自然语言实时修改过滤与关注规则** | 在 `concurrency=1~2` 持续高频信号涌入下，用户主对话实时响应不卡死、规则即时生效 |
| **Phase 3 · Demo 与对照报告** | 端到端多模态可运行 Demo（含一键复现脚本与录屏）+ 完整量化对照实验报告与失败案例分析 | 同等信号流与低并发模型条件下，**相较直接推送基线降低 80% 以上 Token 开销**，主动提醒准确且低误打扰 |
