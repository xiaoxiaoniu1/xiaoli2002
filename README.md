# xiaoli2002

一个用于记录学习过程的个人静态网站。

## 本地构建

```bash
python3 build.py
```

生成结果会放在 `docs/` 目录。

## 本地预览

```bash
python3 serve.py
```

然后打开 `http://127.0.0.1:8080/`。

## 写新文章

在 `content/` 目录下新增 Markdown 文件，例如：

```text
content/学习日志/每周复盘/第二周复盘.md
```

文章开头建议保留元数据：

```md
---
title: 第二周复盘
summary: 本周学习记录
created: 2026-05-15
updated: 2026-05-15
order: 1
---
```

## 部署到 GitHub Pages

1. 新建 GitHub 仓库，例如 `xiaoli2002`。
2. 把这个项目推送到仓库的 `main` 分支。
3. 在仓库设置里启用 GitHub Pages，来源选择 GitHub Actions。
4. 之后每次 push，`.github/workflows/deploy.yml` 会自动构建并发布。
