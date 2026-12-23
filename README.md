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
