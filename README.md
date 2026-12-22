# xiaoli2002 · Obsidian Technical Digital Garden

与本地 **Obsidian** 知识库实时联动的个人技术数字花园静态站点（纯 Python 标准库零依赖构建，GitHub Actions 自动部署至 GitHub Pages：`https://xiaoxiaoniu1.github.io/xiaoli2002/`）。

## 四大知识分区

1. **课程与学习笔记**（`content/01-课程与学习笔记`）：Stanford CS329Z、CMU 11-768、CS336、动手学深度学习、现代软件工程与计算机系统基础。
2. **项目笔记**（`content/02-项目笔记`）：`OpsGuard-Agent`、`OmniDesk`、`PulseFeed`、`ModelScope 5.1` 与 `WSDM 2027` 架构演进与工程验证记录。
3. **论文**（`content/03-论文`）：Agent 自进化、递归自我改进（RSI）、OpenRCA 无故障基线与大模型经典论文/技术报告精读。
4. **算法**（`content/04-算法`）：16 大算法专题教程、阶段周计划、复杂度与不变量推导及已完成复盘的 LeetCode / ACM 图解题解。

## 核心特性

- **原生兼容 Obsidian 语法**：支持多级嵌套目录、`[[双向链接]]`（含跨目录原路径映射 `_vault_map.json` 与 `[[笔记#章节|别名]]`）、`![[Pasted image ...]]` 与课件配图透明 `.webp` 压缩解析、反向链接（Backlinks）、可折叠 Callout、GFM 表格、`$$LaTeX$$` 数学公式（KaTeX）及 ` ```mermaid ` 架构图。
- **数字花园前端体验**：深浅双主题无缝切换、`⌘K` / `Ctrl+K` 毫秒级全文命令面板、支持滚轮缩放/拖拽与标签防重叠的四象限星群双链图谱、左侧可过滤目录树、右侧滚动跟随 TOC 与代码一键复制。
- **增量同步与自动过滤（`sync_obsidian.py`）**：只读扫描本地 Obsidian 库，自动剔除私人求职台账、空草稿与未填写的题目空模板，并将千余张关联截图并行增量压缩为高清 WebP。

## 常用命令

```bash
# 1. 一键从本地 Obsidian 同步四大分区（增量 WebP 压缩）并构建站点
python3 sync_obsidian.py --sync-all --build

# 2. 本地启动预览服务（默认 http://127.0.0.1:8080/）
python3 serve.py

# 3. 查看本地 Obsidian 知识库目录与笔记统计
python3 sync_obsidian.py --list
```

## 部署说明

向 `main` 分支 `git push` 后，`.github/workflows/deploy.yml` 会自动运行 `python build.py /xiaoli2002/` 并发布至 GitHub Pages。
