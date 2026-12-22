# xiaoli2002 · Obsidian Digital Garden

与本地 **Obsidian** 联动的个人技术数字花园静态站点（纯 Python 标准库零依赖构建，GitHub Actions 自动部署至 GitHub Pages：`https://xiaoxiaoniu1.github.io/xiaoli2002/`）。

## 核心特性

- **原生兼容 Obsidian 语法**：支持任意深度嵌套目录、`[[双向链接]]`（含 `[[笔记#章节|别名]]`）、`![[Pasted image ...]]` 附件自动解析、反向链接（Backlinks）、`> [!NOTE]` / `> [!TIP]-` 可折叠 Callout、GFM 表格、`$$LaTeX$$` 数学公式（KaTeX）、` ```mermaid ` 架构图、任务列表 `- [x]` 与 `==高亮==`。
- **数字花园前端体验**：深色（Obsidian Graphite）/ 浅色（Warm Alabaster）双主题无缝切换、`⌘K` / `Ctrl+K` 毫秒级全文与标签命令面板、首页全局与文章页局部交互式力导向关系图谱（Canvas）、左侧目录树实时过滤、右侧滚动跟随 TOC 与代码一键复制。
- **安全的本地 Obsidian 选择性同步（`sync_obsidian.py`）**：支持按目录或按 YAML Frontmatter `publish: true` 同步本地库 `/Users/xx/学习内容/学习资料`，默认自动过滤归档与私人求职记录，并自动拷贝笔记引用的图片附件。

## 常用命令

```bash
# 1. 本地构建并启动预览服务（默认 http://127.0.0.1:8080/）
python3 serve.py

# 2. 查看本地 Obsidian 知识库可同步的分区与笔记数
python3 sync_obsidian.py --list

# 3. 从本地 Obsidian 选择指定目录同步到网站专栏并重新构建
python3 sync_obsidian.py \
  --select "02-项目实战笔记/OpsGuard-Agent" \
  --to "01-Agent与Harness工程/OpsGuard" \
  --build

# 4. 仅同步在 Obsidian Frontmatter 中标记了 `publish: true` 的笔记（先预览）
python3 sync_obsidian.py --only-published --dry-run
```

## 部署说明

向 `main` 分支 `git push` 后，`.github/workflows/deploy.yml` 会自动运行 `python build.py /xiaoli2002/` 并发布至 GitHub Pages。
