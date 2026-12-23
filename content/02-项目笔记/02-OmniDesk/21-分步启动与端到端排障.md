---
tags:
  - 学习/项目路线
  - 项目/OmniDesk
---

# Part 2 项目运行（分步启动与端到端核验）

[[02-项目实战笔记/OmniDesk/00-学习路线与进度|返回总导读]] · [[02-项目实战笔记/OmniDesk/Part 1-项目概览与运行环境/02-技术栈与运行环境|上一篇：02-技术栈与运行环境]] · [[02-项目实战笔记/OmniDesk/Part 3-整体架构设计/01-整体架构与分层设计|下一篇：Part 3 整体架构与分层设计]]

本篇提供从零拉起 OmniDesk 全栈环境的标准步骤。你可以选择 **“无外部密钥离线测试/压测”**（第 0 步）快速验证代码，也可以按 **第 1–6 步** 拉起包含 Docker 中间件、双后端服务与双端前端的完整联调环境。

---

## 第 0 步：零外部依赖一键跑通单测与压测基准（推荐第一次先跑）

即使本机未启动 Docker 或未配置大模型 API Key，仓库也内置了基于 SQLite WAL + `miniredis` + Mock 流式引擎的完整自动化测试与真实语料基准：

```bash
cd ~/Developer/OmniDesk

# 1. 运行 Go 全量 32 个包（175 项顶层测试）竞态检测 (-race) + Python 76 项异步单测
make test

# 2. 运行真实飞书 FAQ 语料盲测、WebSocket+Outbox RTT 压测与 Python 混合检索基准
make bench
```

看到 `PASS` 以及 `HitRate=94.1%`、L1 缓存 `QPS=1042313 req/s`、真实 TCP 闭环 `P50=594µs` 输出，即证明本地 Go 与 Python 工具链 100% 正常。

---

## 第 1 步：启动 Docker 基础中间件（MySQL + Redis + PGVector + Kafka）

确保 Docker Desktop 已运行，在仓库根目录执行：

```bash
make run-infra
# 等价于：cd devops && docker compose up -d mysql redis pgvector kafka
```

首次启动时，容器会自动执行初始化 SQL：
- **MySQL (`:13306`)**：自动执行 `devops/mysql/sql/final.sql`（创建全部 31 张核心业务表）与 `devops/mysql/sql/faq_import.sql`（导入清洗后的 516 条飞书 FAQ 标准问与 1,500+ 条同义问）。
- **PostgreSQL + pgvector (`:15432`)**：自动执行 `devops/postgres/init/01-rag-pgvector.sql`（启用 `vector` 扩展并创建 `rag_index_meta`、`rag_parent_chunk`、`rag_child_chunk`、`rag_child_sparse_posting` 四张检索表）。
- **Kafka 4.2 (`:9092`)**：KRaft 单节点模式启动，并由 `kafka-init` 容器自动创建 `omnidesk.im.realtime` 与 `omnidesk.ai.reply` 两个 Topic。

> [!tip] 导入预构建全量飞书知识库向量快照（可选）
> 若不想在本机重新对 3,342 篇飞书帮助文档跑一遍 BGE-M3 向量化，可按 `docs/PGVector向量库导出与复原手册.md` 用 `pg_restore` 导入预置 `customer_service_rag.dump`，导入后可核对规模：`doc_count = 3342`、`parent_count = 34707`、`child_count = 58219`、`rag_child_sparse_posting ≈ 221 万行` 以及 `idx_rag_child_dense_ivfflat` 索引就绪。

---

## 第 2 步：按需启动本地 BGE 向量与重排推理服务（`:18080`）

如果你需要体验真实的文档稠密+稀疏混合召回、FAQ 语义向量补召回以及 `BAAI/bge-reranker-v2-m3` 精排：

- **Apple Silicon Mac 推荐宿主机原生启动（自动利用 MPS GPU 加速）**：
  ```bash
  cd ~/Developer/OmniDesk/tools/rag-models
  uv sync
  uv run uvicorn app:app --host 127.0.0.1 --port 18080
  ```
- **或使用 Docker Profile 启动（CPU 模式）**：
  ```bash
  cd ~/Developer/OmniDesk/devops
  docker compose --profile rag-models up -d
  ```

验证健康状态：`curl http://127.0.0.1:18080/health`。

---

## 第 3 步：配置 `.env` 并启动 Python AI 引擎（`:50051`）

```bash
cd ~/Developer/OmniDesk
cp .env.example .env
# 编辑 .env 填入 LLM_API_KEY（以及可选的 VISION_LLM_API_KEY、RAGAS_JUDGE_API_KEY）

cd ai-python
uv sync
uv run python -m app.main
```

启动成功后日志会显示 `AiEngineService gRPC server listening on 0.0.0.0:50051`（同时内置了 LangGraph 编排器、PGVector 异步连接池与 RAGAS `0.4.4` 评测器，无需再单独启动额外的评测进程）。

---

## 第 4 步：启动 Go 核心后端（`:8091` / `:8092` / `:50052`）

新开一个终端窗口：

```bash
cd ~/Developer/OmniDesk
make run-go
# 等价于：cd backend-go && go run ./cmd/server
```

启动时 `backend-go` 会依次完成：
1. 预热 `SmartCN + Bleve` 内存 FAQ 快照（496 条已启用词条瞬间装入内存）；
2. 幂等写入内置动态 Cron 定时任务种子（排队巡检、到期会话与 Outbox 清理、未发送附件回收、FAQ 日志清理、Agent WAL 对账补偿、评测孤儿任务回收）；
3. 同时开启内部 `:50052` `BusinessToolService` gRPC、`:8092` WebSocket 网关与 `:8091` Gin HTTP API。

健康检查：`curl http://127.0.0.1:8091/healthz` 应返回 `{"code":"0000","msg":"成功","data":{"service":"omnidesk-backend-go","status":"UP","version":"v1"}}`。

---

## 第 5 步：启动双端 React 前端（`:5173` 与 `:8000`）

分别在两个终端启动客户会话端与坐席管理后台：

```bash
# 终端 A：客户聊天端 -> http://localhost:5173
cd ~/Developer/OmniDesk/frontend/api
npm install && npm run dev

# 终端 B：坐席工作台与运营后台 -> http://localhost:8000
# 注意：联调真实 Go 后端必须使用 start:no-mock，否则前端 Umi Mock 会拦截请求！
cd ~/Developer/OmniDesk/frontend/admin
npm install && npm run start:no-mock
```

---

## 第 6 步：浏览器端到端验收与 4 个常见排障点

### 端到端冒烟清单
1. 打开 `http://localhost:5173` 输入任意新用户名+密码登录（客户首次登录自动注册），观察首屏欢迎语 + 8 条热门 FAQ 引导卡片，且浏览器 DevTools Network 中 `/ws/im?ticket=...` 状态码为 `101 Switching Protocols`。
2. 点击一条 FAQ 卡片或输入高频标准问，验证毫秒级直出标准答案；输入跨产品复杂问题，观察打字机式流式思考链（`reasoning`）与正文（`ai.message.delta`）及底部引用来源链接。
3. 打开 `http://localhost:8000` 登录坐席后台，在接待台切换状态为“在线可接待”；回到客户端点击“转人工”，验证 1 秒内自动分配接入坐席，双方实时双向收发消息。

### 常见排障速查
1. **管理后台接口数据全是假数据或登录不进 Go 后端**：检查是否误用了 `npm start`，必须用 `npm run start:no-mock` 关闭前端内置 Mock。
2. **纯 CPU 机器跑本地 BGE-Reranker 精排偶尔超时**：CPU 跑 Cross-Encoder 精排 12 条长父块可能超过默认 `5000ms`，此时系统会自动安全降级为混合融合排序（状态记录为 `TIMEOUT`，不影响正常回答）；本地纯 CPU 调试也可在 `.env` 中调大 `RERANK_TIMEOUT_MS=10000` 或临时设 `RERANK_ENABLED=false`。
3. **本地没起 Kafka 容器能否启动 Go 后端？**：完全可以！`eventbus.Bus` 启动探测 Kafka 不可达时会自动打印一条 `WARN` 并无缝切换为进程内协程直投模式，业务功能 100% 可用。
4. **移动项目文件夹后 `uv` 报错找不到可执行文件**：使用 `Makefile` 中已加固的 `uv run python -m pytest` / `uv run python -m app.main`，或删掉 `ai-python/.venv` 重新执行一次 `uv sync` 即可。
