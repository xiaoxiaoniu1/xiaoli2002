---
tags:
  - 学习/项目路线
  - 赛事/ModelScope51
---

# ModelScope 5.1（AIHT2027）· 低并发事件驱动 Personal Agent 框架

[[00-学习路线与求职/00-学习导航|学习总导航]] · [[00-学习路线与求职/03-LLM与Agent/01-并行学习总表#建议学习顺序|LLM 与 Agent 学习顺序]] · [[00-学习路线与求职/04-项目与求职/01-五个项目与知识点对照#五个项目怎么连起 LLM 与 Agent|五个项目对照]] · [[00-学习路线与求职/02-后端与计算机基础/资料速查/01-Go与中间件|异步队列与并发参考]] · [[00-学习路线与求职/03-LLM与Agent/08-推理与部署|AI Systems 与端侧推理]]

**GitHub 基线**　[main · 11119f8](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/tree/11119f87ce2993390be082da2b49fa60c28c3c56) · 2026-12-28

**假设模型一次只能处理一个请求。用户在前台问“组会几点开”，后台还有一张旧截图没处理完。是马上答，还是等它？** 先查这张图是什么时候截取的，再看它是否可能改变当前答案。即使最后才识别出来，也不能让旧截图改写新决定。

[[02-项目实战笔记/ModelScope-5.1/01-从一条消息学多模态与调度|从一条消息学多模态与调度]]　从同一条提问追到模型首字，再看提醒是否准时、答案是否正确。用 [[00-学习路线与求职/03-LLM与Agent/03-LLM原理与多模态#L07 多模态 ViT、CLIP 与 VLM|L07 多模态输入]] 看截图和语音怎样转成事件，用 [[00-学习路线与求职/03-LLM与Agent/04-Agent系统与工程#A10 主动式 Agent|A10 主动式 Agent]] 判断何时提醒。

## 顺着一次组会变更读代码

当前主线是 [Go 与 Python 协作](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/blob/11119f87ce2993390be082da2b49fa60c28c3c56/docs/architecture/go-python-dualstack.md)。Python 决定消息是什么意思、要不要提醒，Go 管理谁先用模型、哪一版提醒仍能发出去。下面沿 `--runtime-engine go` 这条路径读。

| 学到哪里 | 在项目里追什么 | 代码入口 |
| --- | --- | --- |
| 多模态输入 | 日历截图经 OCR 读到 09:30。语音随后改回 10:00。区分事件发生、程序收到和识别完成三个时间，哪一条更晚发生？ | [感知](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/blob/11119f87ce2993390be082da2b49fa60c28c3c56/src/pa/perception.py) · [SignalEnvelope](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/blob/11119f87ce2993390be082da2b49fa60c28c3c56/src/pa/schema.py) |
| 状态更新与记忆 | 群里重复转发 09:30 不升版本，语音改回 10:00 要升版本。回答提问时，只能读当时可见、范围匹配的记录。 | [事项归约](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/blob/11119f87ce2993390be082da2b49fa60c28c3c56/src/pa/reducer.py) · [只读记忆](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/blob/11119f87ce2993390be082da2b49fa60c28c3c56/src/pa/memory.py) |
| 主动提醒 | 用户说“半小时内只提醒我组会变更”。哪些消息需要唤醒模型？哪些留到汇总？规则到期后怎么办？ | [唤醒判断](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/blob/11119f87ce2993390be082da2b49fa60c28c3c56/src/pa/wake_gate.py) · [策略](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/blob/11119f87ce2993390be082da2b49fa60c28c3c56/src/pa/policy.py) |
| 并发与抢占 | 先看前台是否在等相关证据，再看请求到了网关后排队多久。后台被打断后，旧任务能否续写取决于事项和策略有没有改变。 | [前台问答](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/blob/11119f87ce2993390be082da2b49fa60c28c3c56/src/pa/scheduler.py) → [跨进程调用](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/blob/11119f87ce2993390be082da2b49fa60c28c3c56/src/pa/go_bridge.py) → [Go 推理网关](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/blob/11119f87ce2993390be082da2b49fa60c28c3c56/go-daemon/internal/gateway/execute.go) |
| 事务与可靠投递 | 提醒已写入待发送表，组会时间又变了。状态与待发送记录怎样一起提交？最后谁拦住旧版本或重复投递？ | [Go 事务与投递复核](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/blob/11119f87ce2993390be082da2b49fa60c28c3c56/go-daemon/internal/store/outbox.go) |
| 评测 | 固定相同输入和时间顺序，分别看每条都处理的 `B0` 和按事项合并、调度的 `A-v23-m3`。运行结束后再读答案评分。 | [回放](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/blob/11119f87ce2993390be082da2b49fa60c28c3c56/src/pa/replay.py) · [独立评分](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/blob/11119f87ce2993390be082da2b49fa60c28c3c56/src/pa/evaluator.py) |

**三个开关各管一件事。** M1 决定提问时读哪些记录，M2 在任务取得推理槽位前检查信息是否仍有效，M3 在汇总篇幅有限时优先保留重要事项，再检查关键内容是否覆盖。M1 的记忆限于一次运行内的只读快照，跨天记忆演化仍属规划。

## 怎样读最新一批真机结果

仓库 [v1.0.1 实验报告](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/blob/11119f87ce2993390be082da2b49fa60c28c3c56/CHANGELOG.md) 中的 578 轮冻结在 [95c8656](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/tree/95c8656d8fad625cc9803bbfee3c5f529ad0c253)。使用 Qwen3.5-9B、单张 RTX 3090、单推理槽和 Go 引擎。其中 310 轮是公开评测，另 268 轮为无人工真值的观测，分开解读。下表统一按 **B0 → A-v23-m3** 阅读，后者简称 A。

| 公开范围 | 逻辑 Token 总量与节省率 | 还要看什么 |
| --- | --- | --- |
| [155 对全部公开回放](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/blob/11119f87ce2993390be082da2b49fa60c28c3c56/artifacts/experiments/qwen35_9b_v101_go_fullscale_eval/summary_all_310_public_runs.json) | 1,399,091 → 303,301，省 **78.32%** | 调用次数 5,590 → 815。A 的总量含 37,778 个估计 Token。 |
| [其中 96 条参数化轨迹](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/blob/11119f87ce2993390be082da2b49fa60c28c3c56/artifacts/experiments/qwen35_9b_v101_go_fullscale_eval/summary_batch7_parametric96_live.json) | 1,004,766 → 184,069，省 **81.68%** | 这组达到 80% 目标，不能外推到所有场景。 |
| [其中 S1–S12，三组随机种子](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/blob/11119f87ce2993390be082da2b49fa60c28c3c56/artifacts/experiments/qwen35_9b_v101_go_fullscale_eval/summary_batch7_s1_s12_all3seeds_live.json) | 157,440 → 66,464，省 **57.78%** | 首字延迟中位数 8,127 → 518 ms，但 84 次关键提醒中按时送达从 68 次减到 58 次。 |
| [其中三档五分钟压测](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/blob/11119f87ce2993390be082da2b49fa60c28c3c56/artifacts/experiments/qwen35_9b_v101_go_fullscale_eval/summary_batch3_stress_300s_live.json) | 191,846 → 35,533，省 **81.48%** | 按原评分，A 的 41 次关键提醒有 38 次准时、2 次迟到、1 次漏报。 |

**提醒最终送达，是否就够了？** S1–S12 中，A 最终送达 78 次，其中 20 次迟到。B0 最终送达 75 次，其中 7 次迟到。若只报最终召回，就看不到前台变快时，部分急事更容易迟到。逻辑 Token 按所有尝试的输入和输出合计，包含中断与重试。节省率用 `1 − A 总量 / B0 总量`，各子集无需再加到第一行。

[12 月 28 日修复](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/commit/081461b92092cc7050c274e25cf0960162f54f33) 让两端网关拒绝空回复和异常中断的流，同时保留失败尝试的用量，并修正批量事件归属和回放分片合并。仓库记录了回归测试，未重跑这批真机实验。当前主分支另补入 [PA-StreamBench 数据集入口](https://modelscope.cn/datasets/znwhyxb/PA-StreamBench)。

## 官方课题信息

- **课题名称**　方向五 · Personal Agent / 课题 5.1 —— 低并发模型下的事件驱动 Personal Agent 框架与高频信号处理
- **出题方与导师**　Simplex AI（张博、邢哲宁）
- **参考资料**　[Linger 主仓](https://github.com/simplexai-labs/linger) · [Linger 文档](https://heylinger.com/docs) · [PolyStrata 本地推理引擎](https://github.com/simplexai-labs/PolyStrata) · [魔搭全栈生态接入指南](https://modelscope.cn/posts/440104)

## 本地仓库结构与快捷命令

[xiaoxiaoniu1/modelscope51-personal-agent](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent)（公开仓库，MIT 许可） · [评测集说明](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/blob/11119f87ce2993390be082da2b49fa60c28c3c56/docs/benchmarks/pa-streambench-datacard.md) · [开题方案](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/blob/11119f87ce2993390be082da2b49fa60c28c3c56/docs/proposal/proposal.md) · [历史实验台账](https://github.com/xiaoxiaoniu1/modelscope51-personal-agent/blob/11119f87ce2993390be082da2b49fa60c28c3c56/docs/experiments/experiment-log.md)

在仓库根目录操作。`src/pa/cli.py` 默认使用 Python 引擎和模拟后端。下面显式选择 Go 和模拟后端，观察双栈如何协作。需要 Python 3.11+、Go 1.23+、uv、可用的 C 编译器和本地依赖。

```bash
uv run pa compare --trace benchmarks/traces/s1_lab_meeting_storm --runtime-engine go --backend mock --concurrency 1
```

只看 Python 侧的 `golden_meeting_storm` 回归，可以打开 [tests/test_runtime.py](file://~/Developer/modelscope51-personal-agent/tests/test_runtime.py)，比较 `direct` 与 `matter`。这里的模拟样例检验行为，真机延迟查上面的冻结报告。

- `benchmarks/traces/` 放开发样例，`benchmarks/blind_test/` 放 S7–S12，`benchmarks/streambench/` 放公开挑战与消息流。无真值的场景记为 `UNSCORED`，不计算正确率。
- `scripts/macos_vision_ocr.swift` 提供本地 OCR。公开复现使用合成或脱敏材料，真实聊天、截图、服务器信息与密钥留在本地。

## 三阶段任务与硬性验收标准

以下是原课题目标。实际完成程度以对应实验和提交为准。

- **开题与接入**　说明外部语音、本机截图、群聊通知如何统一成事件，保留直接推送基线和可回放样例。
- **调度与定制**　低并发下比较前台响应、后台急事和动态过滤规则。单独核对用户在等证据还是在排队。
- **演示与对照**　相同信号流下检验 80% 的 Token 节省目标，同时查漏报、迟到和误打扰。可选的 [[00-学习路线与求职/03-LLM与Agent/08-推理与部署#端侧 AI 免绕弯直通路径|端侧 AI Step 0 代表作]] 用于另测端侧首字延迟、逐 Token 耗时与内存。单卡 GPU 的结果不直接代表 Mac 表现。

## 阶段推进与评测记录

| 日期 | 推进阶段 / 场景 | 调度或归约改动 | 证据与指标口径（按实验填写） | 下一步 |
| --- | --- | --- | --- | --- |
| 2026-12-25 | S5 · 已有记录复核 | 对齐提问、提交、首字三个时刻 | [[02-项目实战笔记/ModelScope-5.1/01-从一条消息学多模态与调度\|原始日志与计算题]] · 单轮与三次均值分开 | 哪部分等待会随并发变化？ |
| 2026-12-25 | 本地模拟 | 等待上限 1 秒和 5 秒 | 两种输入快照检查通过，不计入真机运行次数 | 先预测缩短等待的代价 |
| | | | | |
