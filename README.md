# xiaoli2002 · 技术与学习笔记

极简留白风格的个人技术与学习笔记静态站点，与本地 **Obsidian** 知识库后台自动同步，通过 GitHub Actions 部署至 `https://xiaoxiaoniu1.github.io/xiaoli2002/`。

## 四大板块（两级扁平结构）

1. **课程与学习笔记**（`/courses/`）：Stanford CS329Z、CMU 11-768、Coding Agent & Claude Code 拆解、Agent 框架与多智能体工程、Stanford CS336、动手学深度学习与 PyTorch、现代软件工程（CS146S & 生成式软工）、计算机系统与后端核心机制。
2. **项目笔记**（`/projects/`）：`OpsGuard-Agent`、`OmniDesk`、`PulseFeed` 及 Agent 赛事项目架构设计与工程复盘。
3. **论文**（`/papers/`）：Agent 评测基准、递归自我改进（RSI）与大模型经典论文/技术报告精读。
4. **算法**（`/algorithms/`）：16 大核心算法专题推导、LeetCode 题目推导与图解、ACM 模式与复杂度方法论。

## 自动同步机制（macOS `launchd`）

本机后台服务 `io.github.xiaoxiaoniu1.xiaoli2002-sync` 每 60 秒轻量检查一次本地 Obsidian 知识库的时间戳指纹（耗时约 `15ms`，原库全程只读）：

- **3 分钟停笔防抖**：检测到你在 Obsidian 修改保存笔记后，会等待连续 **3 分钟（180 秒）无新改动**，再将整段编辑合并为一次增量同步（自动过滤私人草稿与空白题板、增量压缩新图片为 WebP）并自动 `git commit && git push`，触发线上页面更新。
- **不想等 3 分钟、想立刻同步上线**：
  ```bash
  python3 auto_sync.py --now
  ```
- **查看后台自动同步状态与最近日志**：
  ```bash
  python3 auto_sync.py --status
  ```
- **暂停 / 恢复后台自动同步**：
  ```bash
  # 暂停自动同步
  launchctl bootout gui/$(id -u) ~/Library/LaunchAgents/io.github.xiaoxiaoniu1.xiaoli2002-sync.plist

  # 恢复自动同步
  launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/io.github.xiaoxiaoniu1.xiaoli2002-sync.plist
  ```

## 本地构建与预览

```bash
python3 sync_obsidian.py --sync-all --build
python3 serve.py 18765
```

## 阅读与搜索

- `python3 build.py /` 生成主站、`/posts/` 年度归档和按小节切分的全文索引。笔记日期优先使用 front matter 的 `updated` 或 `lastmod`，其余取文件最近一次 Git 提交日期。用 `git archive` 构建时将 `GIT_DIR` 指向完整仓库，`SITE_REVISION` 指向导出的提交。
- 在 `backend/` 运行 `go test ./...` 与 `go run .`（Go 1.22 及以上）。服务默认读取 `../docs/search-full.json`，仅监听 `127.0.0.1:3000`。网站将同源的 `GET /api/search` 转发给它，支持 `q`、`category`、`page`，按标题和小节命中排序。部署时隐藏原始全文索引，仅在本机访问 `/api/health`。
- GitHub Pages 构建仍使用 `python3 build.py /xiaoli2002/`。子路径站点或接口不可用时，浏览器改查轻量的 `search-index.json`，只覆盖标题、部分小节与正文摘要。
- 修改 `frontend/search.ts` 后运行 `npm ci && npm run build`，将生成的 `static/js/search.js` 一起提交。日常写作不依赖 Node.js。Go 服务在下次请求时识别新索引，修改 Go 源码后需另行构建并更新服务程序。
