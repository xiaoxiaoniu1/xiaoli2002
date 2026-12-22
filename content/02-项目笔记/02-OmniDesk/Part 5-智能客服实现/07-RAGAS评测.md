---
tags:
  - 学习/项目路线
  - 项目/OmniDesk
  - RAGAS
  - AI评测
---

# 07-RAGAS 评测与线上可观测性

[[02-项目实战笔记/OmniDesk/00-学习路线与进度|返回总导读]] · [[02-项目实战笔记/OmniDesk/Part 5-智能客服实现/06-客服工单系统从零读懂：发票工单与Bug工单完整教程|上一篇：06-客服工单系统从零读懂]] · [[02-项目实战笔记/OmniDesk/Part 6-简历写法|下一篇：Part 6 简历写法]]

---

## 一、 为什么 AI 客服项目必须有自动化评测体系？

在优化提示词、调整 `SmartCN+Bleve` 直答阈值（如 `3.5` vs `4.0`）、修改父子分块大小或更换重排模型时，仅靠肉眼抽看三五个问题极易陷入“按下葫芦浮起瓢”。OmniDesk 构建了 **`Go（评测任务调度、线上 Trace 采集、批次对比） + Python（RAGAS 0.4.4 异步算分与白盒审计）`** 的完整数据飞轮。

### 支持的两种评测运行模式（`rag_eval_run`）
1. **`OFFLINE_DATASET`（离线黄金基准集回归）**：
   - 基于仓库沉淀的真实飞书检索题库（`docs/rag-retrieval-cases.jsonl` 与标准参考答案 `docs/rag-eval-references.jsonl`，支持后台导入新题集），逐题跑完真实问答链路后统一打分，检验版本迭代有无退化。
2. **`ONLINE_SAMPLE`（线上真实对话抽样与错题回流）**：
   - 线上每轮 FAQ 直答或 Agent 回答都会异步脱敏写入 `rag_eval_trace`（记录实际走的是 `FAQ_DIRECT / RAG_DOC / RAG_FAQ_BRIDGE / HANDOFF_CARD`、改写查询、命中的上下文片段、耗时及客户的点赞/点踩反馈）；
   - 运营可筛选线上**差评（点踩）或耗时异常**的真实样本抽样打分（单批上限 `50` 条），并将典型 Bad Case 一键转入离线回归题库，形成闭环。

---

## 二、 五项 RAGAS 0.4.4 核心指标与故障定位矩阵

在 `ai-python/app/eval/ragas_runner.py` 中，通过 gRPC `ScoreRagBatch` 一次性对样本计算五项核心指标（取值均在 `0.0 ~ 1.0` 之间），每一项指标低分都直接指向系统中特定的故障环节：

| 指标名称 | 是否依赖标准答案 `reference` | 衡量什么？ | 该项得分偏低时去哪排障？ |
| :--- | :---: | :--- | :--- |
| **1. 忠实度 `faithfulness`** | 否（线上无标样本也可算！） | 模型生成的每句结论是否都能从本次召回的 `retrieved_contexts` 中推导出来（**防幻觉核心指标**） | 检查 `RAG_REPLY / AGENT_REACT_SYSTEM` 提示词约束力，或模型是否在无证据时强行脑补 |
| **2. 回答相关性 `response_relevancy`** | 否（复用 `:18080` BGE-M3 向量） | 根据回答反推潜在问题，计算与用户原提问的语义贴合度（**防答非所问与废话兜圈子**） | 检查意图路由是否分错分支、多轮指代补全是否跑偏 |
| **3. 上下文精确率 `context_precision`** | 是 | 召回列表里真正有用的证据片段是否排在最前面（Top-1 / Top-2） | 检查 `0.65*Dense + 0.35*Sparse` 权重或 `:18080` `bge-reranker-v2-m3` 精排是否超时降级 |
| **4. 上下文召回率 `context_recall`** | 是 | 标准答案涵盖的关键事实点，有多少被本次检索出来的上下文成功覆盖到了 | 检查父子分块切分粒度、相似度阈值 `0.38` 是否过高、是否需启用 `DECOMPOSE / HYDE` 策略 |
| **5. 事实正确性 `factual_correctness`** | 是 | 模型最终回答与标准参考答案在事实陈述层面的 F1 重合度 | 综合检验端到端最终交付质量 |

*(注：对于预期行为本身就是“拒答追问”或“转人工”的样本，不会强套文本生成算分，而是先按预期行为分类核验通道命中准确性，避免无效算分扭曲均值。)*

---

## 三、 工程可靠性的四个关键设计

### 1. 异构裁判模型与关闭深度思考
- 为了避免“DeepSeek 自己生成答案、再由同一个 DeepSeek 给自己打高分”的同源偏置（Self-Preference Bias），`ragas_runner.py` 支持独立配置**异构裁判模型**（如火山方舟 Doubao-Pro），并在判卷时强制关闭 `thinking`、固定低温确定性输出结构化 JSON，兼顾判卷公正性与算分吞吐。

### 2. 剔除密钥的 SHA-256 裁判指纹（`judge_fingerprint`）与磁盘缓存
- 什么时候昨天的跑批结果和今天的跑批结果具有可比性？**前提是裁判没换标准！**
- `ragas_runner.py` 对 `{裁判模型名, BaseURL, 温度, RAGAS 版本, 嵌入模型名}` 计算确定性 **SHA-256 `judge_fingerprint`**（**严格剔除 `API_KEY` 明文**，换 Key 不换指纹且绝不泄密）：
  - Go 侧两批次回归对比接口（`CompareRuns`）会先核验两批次的 `judge_fingerprint` 是否一致，并对共同样本按阈值（`±0.005`）统计提升题、退化题与持平题；
  - Python 侧按 `judge_fingerprint` 分目录做本地磁盘算分缓存，重跑未变样本时直接命中缓存秒回，大幅节省评测 Token 开销。

### 3. 白盒逐句审计明细（`metric_details_json`）
- 传统评测只给一个冷冰冰的 `faithfulness = 0.50`，工程师根本不知道哪句话被扣了分。
- `ragas_runner.py` 会提取并持久化 RAGAS 内部的拆句列表（`statements`）、每句话的判定依据（`reason`）与真假裁决（`verdict: 1/0`）存入 MySQL `rag_eval_result.metric_details_json`，在管理后台点开单题即可白盒看到“第 2 句话因原文未提及被判幻觉”，实现分钟级精准调优。

### 4. 多实例互斥锁与孤儿评测批次自动回收
- Go `service/eval/` 执行跑批时通过 Redis 锁与有界并发控制防止把线上模型额度打满；若进程在 `RUNNING / SCORING` 途中意外重启，启动时及动态 Cron 定时脚本会自动扫描回收残留的孤儿评测批次，确保后台状态永不卡死。
