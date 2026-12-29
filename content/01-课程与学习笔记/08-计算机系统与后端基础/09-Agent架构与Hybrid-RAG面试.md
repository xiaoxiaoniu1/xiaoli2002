# AI Agent 架构、上下文工程与 Hybrid RAG：面试问答

[[01-课程与知识笔记/05-双栈面试八股库/00-从这里开始|返回题目入口]] · 主读 [[01-课程与知识笔记/02-大模型与Agent/Agent/CS329Z × CMU 11-768/00-双课总体知识地图|CS329Z × CMU 11-768 双课地图]] 与 [[00-学习路线与求职/03-LLM与Agent/04-Agent系统与工程#十二个主题怎么选|Agent 12 主题]] · 补充查阅 [[00-学习路线与求职/03-LLM与Agent/02-飞书原文与自测#检索与评估|飞书补充]] 与 `JavaGuide/docs/ai/`，对照 `OmniDesk`、`OpsGuard-Agent`、`PulseFeed`、`WSDM 2027` 源码。

## 1. Workflow、ReAct Loop 与 `LangGraph` 状态图怎么选？为什么不能所有请求都走重型 Agent？

- **确定性 Workflow**：步骤固定、分支明确的流程直接写代码或固定 DAG，延迟最低、零死循环风险。  
- **自由 ReAct Loop**：`Thought → Action → Observation` 循环，灵活应对未知环境探索（如 `OpsGuard` 排障、`WSDM` 多跳检索），但每轮都调大模型，延迟高、Token 贵且易发散。  
- **分级路由 + 状态图（如 `OmniDesk`）**：线上客服绝不能每句话都跑多步 Agent。先用极轻量的意图分流：高频标准 FAQ 直接走 Go 侧 `Bleve` 毫秒级命中返回；知识问答走单轮 Hybrid RAG；只有涉及查单、改单、多步核验的复杂诉求才进入 `LangGraph` 受控状态节点（带最大步数上限与人工升级兜底），兼顾 P95 延迟与复杂任务闭环率。

## 2. 为什么纯向量检索不够用，要做 Hybrid RAG（稀疏 + 稠密 + Reranker）？

1. **双路互补**：稠密向量（如 BGE Embedding + `PGVector` HNSW）擅长捕捉语义同义改写，但对**精确错误码、订单号、专有缩写、版本号**极易漂移；稀疏检索（BM25 / `Bleve` 倒排索引）恰好精确锁定关键词权重。  
2. **融合与两阶段重排**：双路各自召回 Top-K 后，因余弦相似度与 BM25 分数不在同一量纲，优先用 **RRF（倒数秩融合，$\sum \frac{1}{k + \text{rank}_i}$）** 合并去重，再送入 **Cross-Encoder Reranker**（把 Query 和候选 Chunk 拼接做全注意力交叉打分，精度远高于双塔 Bi-Encoder，但算力重所以只排前 20～50 条）精选最终 Top-5 喂给模型。

## 3. RAG 回答出错了，怎么系统定位是“分块坏了、没召回、重排挤掉了，还是模型幻觉”？

必须把检索指标与生成指标**分段拆开评测**（结合白盒测试集与 `OmniDesk` `ragas_runner.py`）：  
- **看 Recall@K（融合前/重排后）**：若标准答案所在段落根本不在召回 Top-20 里，是 **Chunking 切断了上下文**（如表格标题与行分离）或 **Query 表述模糊**（需加 Query Rewrite / 多跳拆解，对照 `WSDM 2027`）；若在召回 Top-20 却跌出 Rerank Top-5，是重排模型阈值或域适配问题。  
- **看 Context Precision 与 Faithfulness（忠实度）**：若正确证据已进入 Prompt Top-5，模型仍胡编数字或答非所问，则是**生成侧幻觉或上下文噪声干扰**（需收紧引用约束：强制标注 `[doc_id]`，无证据必须拒答，如 `PulseFeed` 只读选题评测）。

## 4. 多轮对话越来越长，怎么做 Context Compaction（上下文折叠）才不丢关键约束且不破坏缓存？

直接滑动截断最早消息会把用户第一轮交代的**硬约束（预算上限、工单号、环境禁止重启）**截丢；每轮都把全量历史重写成新摘要又会彻底破坏大模型推理引擎的 **Prefix KV Cache**（导致每轮全量重算 Prefill，TTFT 和计费飙升）。  
工程解法（对照 `OmniDesk` `context_compactor.py` 与 `CMU L03`）：  
1. **结构化状态槽位分离**：把提取出的关键实体与硬约束单独固化在结构化 State 字段中，始终保留在上下文锚点，不参与自由文本有损压缩。  
2. **低频分段折叠 + 前缀稳定**：固定 System Prompt 与静态工具定义不动以吃满 Prefix Cache；仅当历史 Token 逼近预算水位线时，才批量将早期多轮工具原始大输出折叠为紧凑观察摘要，保留最近 $N$ 轮完整原文。

## 5. 什么是 Agent 的“假成功”？`OpsGuard-Agent` 是如何从架构上拦截它的？

在真实工具调用中，经常出现命令超时、返回空输出、或者修改了配置但服务进程重启依然失败，大模型却顺着乐观倾向在回复里自报“故障已成功修复”。如果直接把模型文本输出当成任务终态，线上事故会被掩盖。  
**架构防线（Harness + 独立 Verifier）**：  
1. **执行边界与 Guardrail Hooks**（`hooks.py`）：高危写命令执行前强制走白名单/审批拦截，工具返回非零退出码或超时明确标记为 `unverified/failed` 结构化状态。  
2. **独立于 Agent 上下文的验证器**（`verification.py` / `grader.py`）：任务能否标为 `resolved`，**不由生成修复动作的那个 LLM 说了算**，而是由独立验证程序重新探测客观环境指标（健康检查 HTTP 200、关键错误日志归零、回归 `pytest` 通过）。客观证据不过关，状态一律打回重试或转人工。

---

## 主动回忆记录区（由 `go-agent-recall` 自动追加）

当前掌握进度与详细口述纠错记录在运行 `go-agent-recall` 时自动写入下方。
