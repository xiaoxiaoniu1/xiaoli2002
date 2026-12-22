---
tags:
  - 学习/项目路线
  - 项目/OmniDesk
  - Bleve
  - singleflight
---

# 02-FAQ 与 RAG 双通道问答流程

[[02-项目实战笔记/OmniDesk/00-学习路线与进度|返回总导读]] · [[02-项目实战笔记/OmniDesk/Part 5-智能客服实现/01-意图识别策略|上一篇：01-意图识别策略]] · [[02-项目实战笔记/OmniDesk/Part 5-智能客服实现/03-智能客服知识库：搭建、更新与混合检索重排全流程教程|下一篇：03-智能客服知识库]]

---

## 一、 为什么要做“Go 进程内 FAQ + Python PGVector RAG”双通道？

| 对比维度 | 第一段：Go 进程内 FAQ 快通道 | 第二段：Python Agentic RAG 慢通道 |
| :--- | :--- | :--- |
| **目标问题** | 高频标准问答及口语/错别字同义变体（占日常咨询大头） | 跨文档推理、多产品对比、长操作指南、多轮指代与看图排障 |
| **响应延迟** | 完整 `faq.Service` L1 LRU 缓存命中 **`1.96µs`（104 万+ QPS）**，无缓存内存 BM25 **`P50 = 0.76ms`** | 秒级（需经历意图分类、向量+稀疏检索、重排与流式生成） |
| **大模型消耗** | **`0 Token`**（直接返回人工审核过的确定性标准答案，零幻觉） | 按轮消耗规划与生成 Token |
| **灰区协同** | 未达直出阈值时，将 **Top-3 灰区 FAQ 候选** 作为桥接证据传给 RAG | 将桥接 FAQ 与 PGVector 文档父块放在同一精排池统一择优 |

一句话总结：**FAQ 是亚毫秒级零幻觉“快捷键”，RAG 是长尾推理“大百科”；双通道通过灰区桥接实现了速度、成本与覆盖率的兼得。**

---

## 二、 Go 进程内 FAQ 引擎的五大核心高并发设计

源码位于 `backend-go/internal/faqengine/`（`smartcn/`、`normalizer.go`、`snapshot.go`、`search.go`、`engine.go`）与 `internal/service/faq/`（`service.go`、`match.go`、`cache.go`、`index.go`、`admin.go`）。

### 1. 纯 Go 无 CGO 的 `SmartCN` 隐马尔可夫（HHMM）中文智能分词
- **痛点**：Go 社区常见的 `gojieba` 依赖 C++ CGO，破坏静态交叉编译且容器镜像臃肿；而 Bleve 默认的 `cjk` 二元分词会把 `"电子发票抬头"` 机械切成 `电子 / 子发 / 发票 / 票抬 / 抬头`，产生大量跨词伪词噪音。
- **方案**：`faqengine/smartcn/smartcn.go` 用 `//go:embed dictionary.bin.gz` 内嵌词典与二元转移频次表，用紧凑词图与纯 Go 代码实现了 **HHMM 词图构建 + Viterbi 最短路动态规划分词 + Porter 英文词干提取**（单次分词内存分配仅 `6,480 B / 77 次`），保持 `CGO_ENABLED=0` 单二进制编译的同时将真实飞书盲测直答命中率从 `84.7%` 提升至 **`94.1%`**！

### 2. L1 本地过期 LRU + `singleflight` + L2 Redis 正负二级缓存
在 `faq.Service.MatchQuestion`（`match.go` & `cache.go`）中，一次查询依次经过严密的防穿透、防击穿漏斗（缓存键均携带当前快照版本号 `ver`，索引热更新后旧缓存天然隔离失效）：
1. **L1 进程内 Expirable LRU（容量 `2048`，正负缓存独立 TTL）**：热点高频问直接内存命中（完整服务链路实测 `P50 = 1.96µs`、16 协程并发吞吐 `104 万+ QPS`），零网络 I/O；
2. **`singleflight.Group` 并发请求合并**：当某个超级热点问题缓存刚好过期的瞬间，若有 1,000 个并发协程同时发问，`singleflight` 将它们合并为 **1 次** 下游查询，彻底杜绝缓存击穿雪崩；
3. **L2 Redis 正缓存与负缓存（`faq:hit` / `faq:miss`）**：正缓存跨网关实例共享命中结果；**负缓存记录近期确认未直中的长尾问题**，防止同一句长尾问法反复穿透打满语义向量侧车。

### 3. 四重门控的多字段加权 Okapi BM25 + 可选 BGE 语义补召回
缓存未命中时，在当前不可变内存快照 `Snapshot` 上依次匹配：
- **第一关：唯一精确匹配（`Exact`）**：经全半角、大小写、标点剥离与同义短语归一化后，若字数 `>= 6` 且在标准问/同义问哈希表中**唯一命中单条 FAQ**（若两条不同 FAQ 配了相同同义问产生歧义则拒绝盲答），直接命中（`EXACT`）。
- **第二关：`SmartCN + Bleve` 多字段 Okapi BM25 四重精度门控**：
  - 对 `question`（权重 `3.0`）、`variants`（权重 `2.0`）、`keywords`（权重 `1.5`）做倒排候选召回与精确 Okapi BM25（`k1=1.2, b=0.75`）重算；
  - 必须**同时满足四道红线**才允许直接拍板直出（宁可漏答转 RAG，绝不误答）：
    $$\text{Score} \ge 3.5 \quad \land \quad \frac{\text{Score}}{\text{Top2Score}} \ge 1.10 \quad \land \quad \text{Coverage} \ge 0.45 \quad \land \quad \text{CharSim} \ge 0.30$$
- **第三关：可选 BGE-M3 内存余弦语义补召回**：若开启语义且 `:18080` 在线，当余弦相似度 `>= 0.86`（且与第 2 名分差 `>= 0.04`）或与 BM25 Top-1 双路共同指向同一词条时放行直答。
- **第四关：提取 Top-3 灰区桥接候选**：未达直出红线，但满足 `BM25 >= 2.5 & Coverage >= 0.25`（或语义 `>= 0.68`）的前 3 条 FAQ 组装为 `FaqBridgeCandidate`，交由 `ai_handler.go` 随 gRPC 传给 Python RAG 精排。

### 4. `atomic.Pointer[Snapshot]` 零锁快照热切换与延迟退役
- **读路径完全无锁**：所有在线查询协程通过 `engine.Current()` 执行一次 `atomic.Pointer.Load()` 拿到不可变 `*Snapshot` 指针即可并发检索，不加任何 `Mutex`！
- **写路径后台构建 + 延迟安全关闭**：运营在后台增删改 FAQ 或导入 CSV 时，在同一事务内将 `faq_index_state.version + 1`。各网关实例每 `10s` 巡检发现版本变化后，持 `faq:index:rebuild:lock` Watchdog 锁在后台构建好全新的 Bleve 内存索引与向量表，执行 `atomic.Pointer.Swap(next)` 瞬间完成切换；被换下的旧快照延迟 `10s` 后再调用 `Close()`，确保正在读旧快照的在途请求绝不会访问已关闭内存。

### 5. 首屏推荐、Redis ZSet 热榜混排与异步遥测
- 客户点击或直答曝光会通过非阻塞异步队列累加 Redis ZSet（`faq:hot:click` / `faq:hot:expose`，7 天滑窗）；首屏引导卡片与“换一批”推荐融合人工优先级与真实点击热度排序；
- 每次查询的耗时、得分与命中类型通过有界通道 `logCh(2048)` 后台攒批写入 `faq_query_log`，队列满时宁可丢日志并计数告警，也绝不阻塞聊天主路径。

---

## 三、 双通道完整衔接时序图

```mermaid
sequenceDiagram
    participant User as 客户端
    participant Bus as Go eventbus (ai_handler.go)
    participant FAQ as Go faq.Service (SmartCN+Bleve)
    participant Py as Python ai-python (LangGraph+PGVector)
    participant DB as MySQL

    User->>Bus: 触发 ai.reply.requested (已合并末尾连续追问)
    Bus->>FAQ: MatchQuestion (L1 LRU -> singleflight -> L2 Redis -> Exact/BM25)
    alt DirectHit == true (高置信命中)
        FAQ-->>Bus: 返回标准答案与原文来源
        Bus->>DB: 单事务写 AI im_message + message.created + ai.message.finish
        Bus-->>User: 毫秒级收到确定性答案 (0 模型调用)
    else DirectHit == false (灰区或长尾复杂问题)
        FAQ-->>Bus: 返回 Top-3 FaqBridgeCandidate
        Bus->>Py: gRPC StreamAgentReply (携带历史 + Top-3 FAQ 候选)
        Py->>Py: PGVector 稠密+稀疏检索父块 + 合并 FAQ 桥接候选 + BGE-Reranker 精排
        Py-->>Bus: 流式推送 StreamDelta -> 终态 FinalReplyResult
        Bus->>DB: 单事务落库带引用来源的 AI 消息
    end
```
