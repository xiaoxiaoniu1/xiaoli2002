---
title: Markdown 生成静态网站
summary: 了解这个网站是如何从 Markdown 文件变成网页的。
created: 2026-05-08
updated: 2026-05-08
order: 1
---

## 基本思路

个人学习网站可以不用数据库。最简单稳定的方式是：

- 用 Markdown 写内容
- 用脚本把 Markdown 转成 HTML
- 把生成好的 HTML 部署到 GitHub Pages

## 文件分工

`content/` 放学习内容，`static/` 放 CSS 和 JS，`build.py` 负责构建网页。

## 为什么适合学习笔记

这种方式维护成本低，文章可以长期保存在 Git 里，也很适合回看自己的学习轨迹。
