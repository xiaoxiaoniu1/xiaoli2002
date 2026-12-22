---
title: 本地 Obsidian 知识库与静态数字花园联动指南
summary: 说明如何将本地 Obsidian 多级笔记、双向链接、图片附件、数学公式与架构图选择性同步到公开站点。
created: 2026-12-22
updated: 2026-12-22
order: 1
tags:
  - obsidian
  - workflow
---

## 设计目标：私密记录在本地，体系化输出上花园

日常在本地 Obsidian（`/Users/xx/学习内容/学习资料`）中记笔记时包含大量碎片草稿与私人求职记录；而公开技术站点只需要展示**经过沉淀的课程笔记、论文推导与项目架构复盘**。因此本站通过 `sync_obsidian.py` + `build.py` 实现了零外部依赖的选择性同步流水线：

```mermaid
flowchart LR
    V["本地 Obsidian 库 (/Users/xx/学习内容/学习资料)"] -->|"sync_obsidian.py (按目录或 publish: true)"| C["content/ (多级 Markdown + 自动提取图片附件)"]
    C -->|"python3 build.py"| D["docs/ (静态 HTML + search-index.json + graph-data.json)"]
    D -->|"GitHub Actions"| P["GitHub Pages 在线数字花园"]
```

## 原生支持的 Obsidian 语法一览

1. **双向链接与反向引用**：直接使用 `[[OpsGuard双阶段架构与Code-ACI]]`、`[[Dual-Gate离线自进化与OpenRCA评测|Dual-Gate 自进化]]` 或 `[[PagedAttention与vLLM显存吞吐折中]]`，构建器会自动解析跨目录跳转、生成底部**反向链接面板**并点亮右侧局部关系图谱（同样可链接至 [[Transformer分词与RoPE位置编码推导]] 与 [[Go-Python异构Agent网关与Outbox可靠性]]）。
2. **图片嵌入**：支持 Obsidian 原生 `![[Pasted image xxx.png]]` 与 `![[diagram.png|600]]` 宽度控制，同步脚本会自动检索并拷贝被引用的图片附件，点击正文图片即可放大预览。
3. **可折叠 Callout、高亮与公式**：支持 `> [!NOTE]`、`> [!TIP]+`、`> [!WARNING]-` 等折叠块，`==重点高亮==`，以及行内 `$O(N \log N)$` 与独立块级 `$$...$$` KaTeX 渲染。

## 三步同步并发布新笔记

```bash
# 1. 查看本地 Obsidian 各分区的笔记数量
python3 sync_obsidian.py --list

# 2. 将指定 Obsidian 目录同步到站点对应专栏并构建
python3 sync_obsidian.py \
  --select "02-项目实战笔记/OpsGuard-Agent" \
  --to "01-Agent与Harness工程/OpsGuard" \
  --build

# 3. 本地预览无误后推送到 GitHub 自动触发 Pages 部署
python3 serve.py
```

> [!TIP] Frontmatter 精细控制
> 在本地 Obsidian 任意笔记顶部加上 `publish: false`（或 `draft: true`）即可在同步与构建时自动跳过；也可以使用 `--only-published` 模式仅发布显式标了 `publish: true` 的精选笔记。
