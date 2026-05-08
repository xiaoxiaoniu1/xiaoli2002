#!/usr/bin/env python3
"""
xiaoli2002 static site generator.

It reads Markdown notes from content/, renders static pages into docs/,
and keeps the implementation dependency-free so it works with plain Python.
"""

from __future__ import annotations

import html
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from string import Template


ROOT = Path(__file__).resolve().parent
CONTENT_DIR = ROOT / "content"
STATIC_DIR = ROOT / "static"
OUTPUT_DIR = ROOT / "docs"


def normalize_base_url(value: str) -> str:
    value = value.strip().strip("/")
    if not value:
        return "/"
    return f"/{value}/"


BASE_URL = normalize_base_url(os.environ.get("BASE_URL", ""))
if len(sys.argv) > 1:
    BASE_URL = normalize_base_url(sys.argv[1])


@dataclass
class Article:
    title: str
    summary: str
    created: str
    updated: str
    order: int
    path: Path
    slug: str
    body: str
    category: "Category | None" = None
    section: "Section | None" = None
    html: str = ""
    toc: list[tuple[int, str, str]] = field(default_factory=list)


@dataclass
class Section:
    name: str
    order: int
    slug: str
    path: Path
    articles: list[Article] = field(default_factory=list)


@dataclass
class Category:
    name: str
    description: str
    icon: str
    color: str
    order: int
    slug: str
    path: Path
    sections: list[Section] = field(default_factory=list)

    @property
    def article_count(self) -> int:
        return sum(len(section.articles) for section in self.sections)


def slugify(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\s+", "-", text)
    text = re.sub(r"[^\w\u4e00-\u9fff-]", "-", text)
    text = re.sub(r"-+", "-", text).strip("-")
    return text or "page"


def parse_meta_file(path: Path) -> dict[str, str]:
    meta_path = path / "_meta.yml"
    if not meta_path.exists():
        return {}
    return parse_key_values(meta_path.read_text(encoding="utf-8"))


def parse_key_values(text: str) -> dict[str, str]:
    meta: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip().strip('"').strip("'")
        meta[key.strip()] = value
    return meta


def split_front_matter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---"):
        return {}, text.strip()
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text.strip()
    return parse_key_values(parts[1]), parts[2].strip()


def parse_int(value: str | None, fallback: int = 0) -> int:
    try:
        return int(value or fallback)
    except ValueError:
        return fallback


def inline_markdown(text: str) -> str:
    escaped = html.escape(text)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", escaped)
    escaped = re.sub(
        r"!\[([^\]]*)\]\(([^)]+)\)",
        lambda m: f'<img src="{html.escape(m.group(2), quote=True)}" alt="{html.escape(m.group(1), quote=True)}">',
        escaped,
    )
    escaped = re.sub(
        r"\[([^\]]+)\]\(([^)]+)\)",
        lambda m: f'<a href="{html.escape(m.group(2), quote=True)}">{m.group(1)}</a>',
        escaped,
    )
    return escaped


def render_markdown(markdown_text: str, root: str) -> tuple[str, list[tuple[int, str, str]]]:
    markdown_text = markdown_text.replace("/static/", f"{root}static/")
    lines = markdown_text.splitlines()
    rendered: list[str] = []
    toc: list[tuple[int, str, str]] = []
    paragraph: list[str] = []
    list_items: list[str] = []
    quote_items: list[str] = []
    in_code = False
    code_lang = ""
    code_lines: list[str] = []

    def flush_paragraph() -> None:
        if paragraph:
            rendered.append(f"<p>{inline_markdown(' '.join(paragraph))}</p>")
            paragraph.clear()

    def flush_list() -> None:
        if list_items:
            rendered.append("<ul>" + "".join(f"<li>{item}</li>" for item in list_items) + "</ul>")
            list_items.clear()

    def flush_quote() -> None:
        if quote_items:
            rendered.append("<blockquote>" + "".join(f"<p>{item}</p>" for item in quote_items) + "</blockquote>")
            quote_items.clear()

    def flush_blocks() -> None:
        flush_paragraph()
        flush_list()
        flush_quote()

    for raw_line in lines:
        line = raw_line.rstrip()

        if line.startswith("```"):
            if in_code:
                code = html.escape("\n".join(code_lines))
                if code_lang == "mermaid":
                    mermaid_code = html.escape("\n".join(code_lines))
                    rendered.append(f'<div class="mermaid">{mermaid_code}</div>')
                else:
                    lang_class = f" language-{html.escape(code_lang)}" if code_lang else ""
                    rendered.append(f'<pre><code class="{lang_class.strip()}">{code}</code></pre>')
                in_code = False
                code_lang = ""
                code_lines.clear()
            else:
                flush_blocks()
                in_code = True
                code_lang = line[3:].strip().lower()
            continue

        if in_code:
            code_lines.append(line)
            continue

        if not line.strip():
            flush_blocks()
            continue

        heading = re.match(r"^(#{1,4})\s+(.+)$", line)
        if heading:
            flush_blocks()
            level = len(heading.group(1))
            title = heading.group(2).strip()
            anchor = slugify(title)
            toc.append((level, title, anchor))
            rendered.append(f'<h{level} id="{anchor}">{inline_markdown(title)}</h{level}>')
            continue

        if re.match(r"^[-*_]{3,}$", line.strip()):
            flush_blocks()
            rendered.append("<hr>")
            continue

        item = re.match(r"^[-*]\s+(.+)$", line)
        if item:
            flush_paragraph()
            flush_quote()
            list_items.append(inline_markdown(item.group(1)))
            continue

        quote = re.match(r"^>\s?(.+)$", line)
        if quote:
            flush_paragraph()
            flush_list()
            quote_items.append(inline_markdown(quote.group(1)))
            continue

        flush_list()
        flush_quote()
        paragraph.append(line.strip())

    if in_code:
        rendered.append(f"<pre><code>{html.escape(chr(10).join(code_lines))}</code></pre>")
    flush_blocks()
    return "\n".join(rendered), toc


def load_content() -> list[Category]:
    categories: list[Category] = []
    if not CONTENT_DIR.exists():
        return categories

    for category_path in sorted(p for p in CONTENT_DIR.iterdir() if p.is_dir()):
        meta = parse_meta_file(category_path)
        category = Category(
            name=meta.get("name", category_path.name),
            description=meta.get("description", ""),
            icon=meta.get("icon", "book-open"),
            color=meta.get("color", "#2f6f73"),
            order=parse_int(meta.get("order")),
            slug=slugify(meta.get("name", category_path.name)),
            path=category_path,
        )

        for section_path in sorted(p for p in category_path.iterdir() if p.is_dir()):
            section_meta = parse_meta_file(section_path)
            section = Section(
                name=section_meta.get("name", section_path.name),
                order=parse_int(section_meta.get("order")),
                slug=slugify(section_meta.get("name", section_path.name)),
                path=section_path,
            )

            for article_path in sorted(section_path.glob("*.md")):
                front, body = split_front_matter(article_path.read_text(encoding="utf-8"))
                title = front.get("title", article_path.stem)
                article = Article(
                    title=title,
                    summary=front.get("summary", ""),
                    created=front.get("created", ""),
                    updated=front.get("updated", ""),
                    order=parse_int(front.get("order")),
                    path=article_path,
                    slug=slugify(title),
                    body=body,
                    category=category,
                    section=section,
                )
                article.html, article.toc = render_markdown(article.body, BASE_URL)
                section.articles.append(article)

            section.articles.sort(key=lambda item: (item.order, item.title))
            category.sections.append(section)

        category.sections.sort(key=lambda item: (item.order, item.name))
        categories.append(category)

    categories.sort(key=lambda item: (item.order, item.name))
    return categories


def page_template(title: str, body: str, root: str) -> str:
    return Template(
        """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>$title</title>
  <meta name="description" content="xiaoli2002 的学习记录与知识整理">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Noto+Sans+SC:wght@400;500;700&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
  <link rel="stylesheet" href="${root}static/css/style.css">
</head>
<body>
  <header class="site-header">
    <a class="brand" href="$root" aria-label="xiaoli2002 首页">
      <span class="brand-mark">x</span>
      <span>
        <strong>xiaoli2002</strong>
        <small>learning archive</small>
      </span>
    </a>
    <nav class="top-nav" aria-label="主导航">
      <a href="${root}#notes">笔记</a>
      <a href="${root}#recent">最近</a>
      <a href="${root}#about">关于</a>
    </nav>
  </header>
  <main>
$body
  </main>
  <footer class="site-footer">
    <span>xiaoli2002</span>
    <span>Built from Markdown notes.</span>
  </footer>
  <script src="https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js"></script>
  <script src="${root}static/js/main.js"></script>
</body>
</html>
"""
    ).substitute(title=html.escape(title), body=body, root=root)


def article_url(article: Article) -> str:
    assert article.category is not None
    assert article.section is not None
    return f"{BASE_URL}{article.category.slug}/{article.section.slug}/{article.slug}/"


def render_home(categories: list[Category]) -> str:
    articles = [article for category in categories for section in category.sections for article in section.articles]
    articles.sort(key=lambda item: item.updated or item.created or "0000-00-00", reverse=True)
    total_articles = len(articles)

    category_cards = []
    for category in categories:
        category_cards.append(
            f"""
        <a class="note-card" href="{BASE_URL}{category.slug}/" style="--accent:{html.escape(category.color)}">
          <span class="card-icon">{html.escape(category.icon)}</span>
          <h3>{html.escape(category.name)}</h3>
          <p>{html.escape(category.description)}</p>
          <span>{len(category.sections)} 个分区 · {category.article_count} 篇笔记</span>
        </a>"""
        )

    recent_rows = []
    for article in articles[:6]:
        assert article.category is not None and article.section is not None
        recent_rows.append(
            f"""
        <a class="recent-row" href="{article_url(article)}">
          <span class="recent-dot" style="background:{html.escape(article.category.color)}"></span>
          <span>
            <strong>{html.escape(article.title)}</strong>
            <small>{html.escape(article.category.name)} / {html.escape(article.section.name)}</small>
          </span>
          <time>{html.escape((article.updated or article.created)[:10])}</time>
        </a>"""
        )

    body = f"""
    <section class="hero">
      <div class="hero-copy">
        <p class="eyebrow">Personal Study Notes</p>
        <h1>xiaoli2002</h1>
        <p class="hero-text">记录学习路线、项目复盘和长期积累的知识笔记。先把每天学到的东西留下来，再慢慢整理成自己的知识地图。</p>
        <div class="hero-actions">
          <a class="button primary" href="#notes">查看笔记</a>
          <a class="button secondary" href="#recent">最近更新</a>
        </div>
      </div>
      <figure class="hero-visual">
        <img src="https://images.unsplash.com/photo-1516321318423-f06f85e504b3?auto=format&fit=crop&w=1200&q=80" alt="桌面上的电脑与学习资料">
      </figure>
    </section>

    <section class="stats-strip" aria-label="站点统计">
      <div><strong>{len(categories)}</strong><span>学习主题</span></div>
      <div><strong>{total_articles}</strong><span>已整理笔记</span></div>
      <div><strong>{datetime.now().strftime("%Y-%m-%d")}</strong><span>最近构建</span></div>
    </section>

    <section class="section-block" id="notes">
      <div class="section-heading">
        <p class="eyebrow">Notes</p>
        <h2>学习分区</h2>
      </div>
      <div class="note-grid">
{''.join(category_cards)}
      </div>
    </section>

    <section class="section-block" id="recent">
      <div class="section-heading">
        <p class="eyebrow">Updates</p>
        <h2>最近更新</h2>
      </div>
      <div class="recent-list">
{''.join(recent_rows)}
      </div>
    </section>

    <section class="about-band" id="about">
      <div>
        <p class="eyebrow">About</p>
        <h2>把学习过程公开沉淀下来</h2>
      </div>
      <p>这个网站适合放课程笔记、算法题、论文阅读、项目复盘和阶段性总结。你以后只需要添加 Markdown 文件，再运行构建脚本即可更新网页。</p>
    </section>
"""
    return page_template("xiaoli2002", body, BASE_URL)


def render_category(category: Category) -> str:
    sections = []
    for section in category.sections:
        articles = []
        for article in section.articles:
            articles.append(
                f"""
              <a class="article-link" href="{article_url(article)}">
                <span>
                  <strong>{html.escape(article.title)}</strong>
                  <small>{html.escape(article.summary)}</small>
                </span>
                <time>{html.escape((article.updated or article.created)[:10])}</time>
              </a>"""
            )
        sections.append(
            f"""
        <section class="category-section">
          <h2>{html.escape(section.name)}</h2>
          <div class="article-list">
{''.join(articles)}
          </div>
        </section>"""
        )

    body = f"""
    <div class="page-shell">
      <nav class="breadcrumb"><a href="{BASE_URL}">首页</a><span>/</span><span>{html.escape(category.name)}</span></nav>
      <header class="page-title" style="--accent:{html.escape(category.color)}">
        <span class="card-icon">{html.escape(category.icon)}</span>
        <div>
          <p class="eyebrow">Category</p>
          <h1>{html.escape(category.name)}</h1>
          <p>{html.escape(category.description)}</p>
        </div>
      </header>
{''.join(sections)}
    </div>
"""
    return page_template(f"{category.name} - xiaoli2002", body, BASE_URL)


def render_article(article: Article) -> str:
    assert article.category is not None and article.section is not None
    toc_items = []
    for level, title, anchor in article.toc:
        toc_items.append(f'<a class="toc-level-{level}" href="#{anchor}">{html.escape(title)}</a>')

    body = f"""
    <div class="article-layout">
      <aside class="article-side">
        <nav class="breadcrumb">
          <a href="{BASE_URL}">首页</a><span>/</span>
          <a href="{BASE_URL}{article.category.slug}/">{html.escape(article.category.name)}</a>
        </nav>
        <div class="toc-card">
          <strong>文章目录</strong>
          {''.join(toc_items) if toc_items else '<span class="empty-toc">暂无目录</span>'}
        </div>
      </aside>
      <article class="article-page">
        <header class="article-header" style="--accent:{html.escape(article.category.color)}">
          <p class="eyebrow">{html.escape(article.category.name)} / {html.escape(article.section.name)}</p>
          <h1>{html.escape(article.title)}</h1>
          <p>{html.escape(article.summary)}</p>
          <div class="article-meta">
            <span>创建：{html.escape(article.created[:10] or "未填写")}</span>
            <span>更新：{html.escape(article.updated[:10] or "未填写")}</span>
          </div>
        </header>
        <div class="markdown-body">
{article.html}
        </div>
      </article>
    </div>
"""
    return page_template(f"{article.title} - xiaoli2002", body, BASE_URL)


def write_page(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def build() -> None:
    categories = load_content()
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True)
    if STATIC_DIR.exists():
        shutil.copytree(STATIC_DIR, OUTPUT_DIR / "static")

    write_page(OUTPUT_DIR / "index.html", render_home(categories))

    for category in categories:
        write_page(OUTPUT_DIR / category.slug / "index.html", render_category(category))
        for section in category.sections:
            for article in section.articles:
                write_page(
                    OUTPUT_DIR / category.slug / section.slug / article.slug / "index.html",
                    render_article(article),
                )

    (OUTPUT_DIR / ".nojekyll").touch()
    total_articles = sum(category.article_count for category in categories)
    print(f"Built {len(categories)} categories and {total_articles} articles into docs/")


if __name__ == "__main__":
    build()
