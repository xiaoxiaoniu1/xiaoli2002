#!/usr/bin/env python3
"""
xiaoli2002 — Minimalist Obsidian Technical Blog & Documentation Generator.

Dependency-free Python 3 static site generator with a personal landing page
and four reading collections (课程与学习笔记 / 项目笔记 / 论文 / 算法), with
strict 2-level topic navigation, Obsidian [[wikilinks]], ![[webp embeds]],
GFM tables, Callouts, KaTeX math, and Mermaid diagrams.
"""

from __future__ import annotations

import html
import json
import math
import os
import posixpath
import re
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import toolbox
from search_index import full_records


ROOT = Path(__file__).resolve().parent
CONTENT_DIR = ROOT / "content"
STATIC_DIR = ROOT / "static"
OUTPUT_DIR = ROOT / "docs"

ASSET_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".avif"}
LOCAL_DOC_EXTS = {".pdf", ".srt", ".tex", ".pptx", ".docx", ".xlsx"}
NUM_PREFIX_RE = re.compile(r"^(\d+)[-_.\s]+(.+)$")


def normalize_base_url(value: str) -> str:
    value = value.strip().strip("/")
    return f"/{value}/" if value else "/"


BASE_URL = normalize_base_url(os.environ.get("BASE_URL", ""))


SVG_ICONS: dict[str, str] = {
    "cpu": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M15 2v2M9 2v2M20 15h2M20 9h2M15 20v2M9 20v2M2 15h2M2 9h2"/></svg>',
    "book": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H19a1 1 0 0 1 1 1v18a1 1 0 0 1-1 1H6.5a1 1 0 0 1 0-5H20"/></svg>',
    "code": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg>',
    "paper": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" x2="8" y1="13" y2="13"/><line x1="16" x2="8" y1="17" y2="17"/></svg>',
    "chevron": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="9 18 15 12 9 6"/></svg>',
}

CALLOUT_META: dict[str, tuple[str, str]] = {
    "note": ("Note", '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/></svg>'),
    "info": ("Info", '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/></svg>'),
    "tip": ("Tip", '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6M10 22h4"/></svg>'),
    "hint": ("Hint", '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6M10 22h4"/></svg>'),
    "important": ("Important", '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="m3 11 18-5v12L3 14v-3z"/><path d="M11.6 16.8a3 3 0 1 1-5.8-1.6"/></svg>'),
    "summary": ("Summary", '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="8" x2="21" y1="6" y2="6"/><line x1="8" x2="21" y1="12" y2="12"/><line x1="8" x2="21" y1="18" y2="18"/><line x1="3" x2="3.01" y1="6" y2="6"/><line x1="3" x2="3.01" y1="12" y2="12"/><line x1="3" x2="3.01" y1="18" y2="18"/></svg>'),
    "abstract": ("Abstract", '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="8" x2="21" y1="6" y2="6"/><line x1="8" x2="21" y1="12" y2="12"/><line x1="8" x2="21" y1="18" y2="18"/><line x1="3" x2="3.01" y1="6" y2="6"/><line x1="3" x2="3.01" y1="12" y2="12"/><line x1="3" x2="3.01" y1="18" y2="18"/></svg>'),
    "warning": ("Warning", '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><path d="M12 9v4M12 17h.01"/></svg>'),
    "caution": ("Caution", '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="7.86 2 16.14 2 22 7.86 22 16.14 16.14 22 7.86 22 2 16.14 2 7.86 7.86 2"/><line x1="12" x2="12" y1="8" y2="12"/><line x1="12" x2="12.01" y1="16" y2="16"/></svg>'),
    "danger": ("Danger", '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="7.86 2 16.14 2 22 7.86 22 16.14 16.14 22 7.86 22 2 16.14 2 7.86 7.86 2"/><line x1="12" x2="12" y1="8" y2="12"/><line x1="12" x2="12.01" y1="16" y2="16"/></svg>'),
    "example": ("Example", '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg>'),
    "question": ("Question", '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3M12 17h.01"/></svg>'),
    "success": ("Success", '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>'),
    "quote": ("Quote", '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 21c3 0 7-1 7-8V5c0-1.25-.756-2.017-2-2H4c-1.25 0-2 .75-2 1.972V11c0 1.25.75 2 2 2 1 0 1 0 1 1v1c0 1-1 2-2 2s-1 .008-1 1.031V20c0 1 0 1 1 1z"/><path d="M15 21c3 0 7-1 7-8V5c0-1.25-.757-2.017-2-2h-4c-1.25 0-2 .75-2 1.972V11c0 1.25.75 2 2 2h.75c0 2.25.25 4-2.75 4v3c0 1 0 1 1 1z"/></svg>'),
}


def get_icon_svg(name: str) -> str:
    return SVG_ICONS.get(name.strip().lower(), SVG_ICONS["book"])


def strip_num_prefix(name: str) -> tuple[int | None, str]:
    m = NUM_PREFIX_RE.match(name.strip())
    if m:
        return int(m.group(1)), m.group(2).strip()
    return None, name.strip()


def slugify(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\s+", "-", text)
    text = re.sub(r"[^\w\u4e00-\u9fff-]", "-", text)
    text = re.sub(r"-+", "-", text).strip("-")
    return text or "note"


def clean_display_title(raw_title: str, group_display: str = "") -> str:
    """Normalize noisy Obsidian working titles into clean book-chapter titles."""
    t = raw_title.strip()
    t = t.replace("｜", " · ").replace("|", " · ")
    t = re.sub(r"\s*·\s*", " · ", t)

    # Strip redundant course prefix when already inside that course group
    if "CS329Z" in group_display:
        t = re.sub(r"^(?:Stanford\s+)?CS329Z\s+", "", t, flags=re.I)
    if "11-768" in group_display:
        t = re.sub(r"^CMU\s+11-768\s+", "", t, flags=re.I)

    # Clean LC30 prefixes: LC30-T01-Python工具与哈希 -> T01 · Python工具与哈希
    t = re.sub(r"^LC30-(T\d+)[-_:\s]+", r"\1 · ", t, flags=re.I)
    t = re.sub(r"^LC30-0*(\d+)[-_:\s]+", r"\1. ", t, flags=re.I)
    t = re.sub(r"^LC30[-_:\s]+", "", t, flags=re.I)

    # Clean learn-claude-code titles: s01_agent_loop -> S01 · Agent Loop
    m_s = re.match(r"^[sS](\d{2})[_:\s-]+(.+)$", t)
    if m_s:
        rest = m_s.group(2).replace("_", " ").strip()
        if rest.islower():
            rest = rest.title()
        t = f"S{m_s.group(1)} · {rest}"

    # Clean Part X.Y- prefix: Part 3.1-微服务拆分逻辑 -> 3.1 微服务拆分逻辑
    t = re.sub(r"^Part\s+(\d+(?:\.\d+)?)[-_:\s]+", r"\1 ", t, flags=re.I)

    # Clean internal roadmap suffixes like "08 · AI Systems ... · 本轮部署与长期路线"
    t = re.sub(r"^\d{2}\s*·\s*", "", t)
    t = re.sub(r"\s*·\s*本轮部署与长期路线$", " 学习路线", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t or raw_title.strip()


@dataclass
class FolderNode:
    name: str
    display_name: str
    order: int
    slug: str
    subfolders: dict[str, "FolderNode"] = field(default_factory=dict)
    articles: list["Article"] = field(default_factory=list)

    @property
    def total_count(self) -> int:
        return len(self.articles) + sum(sf.total_count for sf in self.subfolders.values())


@dataclass
class Article:
    id: str
    title: str
    summary: str
    created: str
    updated: str
    order: int
    featured: bool
    tags: list[str]
    aliases: list[str]
    props: dict[str, str]
    path: Path
    rel_parts: tuple[str, ...]
    url_rel: str
    body: str
    category: "Category"
    group_slug: str
    section_label: str
    vault_dir_rel: str = ""
    word_count: int = 0
    reading_minutes: int = 1
    html: str = ""
    plain_text: str = ""
    toc: list[tuple[int, str, str]] = field(default_factory=list)
    outgoing_ids: list[str] = field(default_factory=list)
    backlinks: list[tuple["Article", str]] = field(default_factory=list)


@dataclass
class Category:
    name: str
    description: str
    icon: str
    color: str
    order: int
    slug: str
    path: Path
    root_folder: FolderNode
    articles: list[Article] = field(default_factory=list)

    @property
    def article_count(self) -> int:
        return len(self.articles)


def parse_yaml_like(text: str) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    current_list_key: str | None = None
    for raw_line in text.splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        list_match = re.match(r"^\s*-\s+(.+)$", raw_line)
        if list_match and current_list_key is not None:
            val = list_match.group(1).strip().strip('"').strip("'")
            if val and val.lower() != "null":
                if not isinstance(meta.get(current_list_key), list):
                    meta[current_list_key] = []
                meta[current_list_key].append(val)
            continue
        current_list_key = None
        if ":" not in raw_line or raw_line.startswith((" ", "\t")):
            continue
        key, raw_val = raw_line.split(":", 1)
        k = key.strip()
        v = raw_val.strip()
        if k in {"publish", "draft"}:
            v = re.split(r"\s+#", v, maxsplit=1)[0].strip()
        if not v:
            current_list_key = k
            meta[k] = []
        elif v.startswith("[") and v.endswith("]"):
            items = [x.strip().strip('"').strip("'") for x in v[1:-1].split(",")]
            meta[k] = [x for x in items if x and x.lower() != "null"]
        else:
            cleaned = v.strip('"').strip("'")
            if cleaned.lower() != "null":
                meta[k] = cleaned
    return meta


def parse_meta_file(path: Path) -> dict[str, Any]:
    meta_path = path / "_meta.yml"
    if not meta_path.exists():
        return {}
    return parse_yaml_like(meta_path.read_text(encoding="utf-8"))


def split_front_matter(text: str) -> tuple[dict[str, Any], str]:
    text = text.removeprefix("\ufeff")
    if not text.startswith("---"):
        return {}, text.strip()
    m = re.match(r"^---\s*\n(.*?)\n---\s*(?:\n|$)(.*)$", text, re.S)
    if not m:
        return {}, text.strip()
    return parse_yaml_like(m.group(1)), m.group(2).strip()


def publishable(front: dict[str, Any]) -> bool:
    return str(front.get("draft", "")).lower() != "true" and str(front.get("publish", "")).lower() != "false"


def parse_int(value: Any, fallback: int = 999) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback


def estimate_reading(body: str) -> tuple[int, int]:
    cleaned = re.sub(r"```.*?```", " ", body, flags=re.S)
    cjk = len(re.findall(r"[\u4e00-\u9fff]", cleaned))
    latin_words = len(re.findall(r"[A-Za-z0-9_]+", cleaned))
    total_units = cjk + latin_words
    minutes = max(1, math.ceil(total_units / 340))
    return total_units, minutes


def extract_auto_summary(body: str) -> str:
    for line in body.splitlines():
        s = line.strip()
        if not s or s.startswith(("#", "```", ">", "|", "---", "- [", "![")):
            continue
        s = re.sub(r"\[\[([^\]|]+)\|([^\]]+)\]\]", r"\2", s)
        s = re.sub(r"\[\[([^\]]+)\]\]", r"\1", s)
        s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
        s = re.sub(r"<[^>]+>", " ", s)
        s = re.sub(r"[*_`~=]", "", s).strip()
        if len(s) >= 16:
            return s[:110] + ("…" if len(s) > 110 else "")
    return ""


class VaultIndex:
    """Global lookup for Obsidian [[wikilinks]], relative .md paths, and ![[media]]."""

    def __init__(self) -> None:
        self.articles: list[Article] = []
        self.by_id: dict[str, Article] = {}
        self.by_key: dict[str, Article] = {}
        self.assets_by_rel: dict[str, str] = {}
        self.assets_by_name: dict[str, str] = {}

    def register_article(self, article: Article, extra_keys: list[str] | None = None) -> None:
        self.articles.append(article)
        self.by_id[article.id] = article
        rel_full = "/".join(article.rel_parts)
        rel_no_ext = rel_full[:-3] if rel_full.endswith(".md") else rel_full
        stem = article.path.stem
        _, clean_stem = strip_num_prefix(stem)
        candidates: list[str] = [rel_no_ext, article.title, stem, clean_stem, *article.aliases]
        if extra_keys:
            candidates.extend(extra_keys)

        for key in candidates:
            k = key.strip().strip("/")
            if not k:
                continue
            self.by_key.setdefault(k, article)
            self.by_key.setdefault(k.casefold(), article)

    def resolve_note(self, target: str, current_dir_rel: str = "", orig_dir_rel: str = "") -> Article | None:
        clean = unquote(target).strip()
        if not clean:
            return None
        if clean.endswith(".md"):
            clean = clean[:-3]
        for base_dir in (current_dir_rel, orig_dir_rel):
            if base_dir and (clean.startswith((".", "..")) or "/" in clean):
                joined = posixpath.normpath(posixpath.join(base_dir, clean)).lstrip("/")
                if joined in self.by_key:
                    return self.by_key[joined]
                if joined.casefold() in self.by_key:
                    return self.by_key[joined.casefold()]

        clean_stripped = clean.strip("/")
        for candidate in (clean_stripped, clean_stripped.casefold()):
            if candidate in self.by_key:
                return self.by_key[candidate]

        parts = [p for p in clean_stripped.split("/") if p]
        if parts:
            last = parts[-1]
            if last.lower() in {"note", "index", "readme"} and len(parts) >= 2:
                parent = parts[-2]
                found = self.by_key.get(parent) or self.by_key.get(parent.casefold())
                if found:
                    return found
            return self.by_key.get(last) or self.by_key.get(last.casefold())
        return None

    def resolve_asset(self, target: str, current_dir_rel: str, note_stem: str = "") -> str | None:
        clean = unquote(target).strip().split("#")[0].lstrip("./")
        if not clean:
            return None
        stem_rel = posixpath.splitext(clean)[0]
        base_only = Path(clean).name
        webp_only = Path(clean).stem + ".webp"
        candidates: list[str] = []

        if current_dir_rel and note_stem:
            scoped_orig = posixpath.normpath(posixpath.join(current_dir_rel, "_media", note_stem, clean)).lstrip("/")
            scoped_webp = posixpath.splitext(scoped_orig)[0] + ".webp"
            scoped_flat_orig = posixpath.normpath(posixpath.join(current_dir_rel, "_media", note_stem, base_only)).lstrip("/")
            scoped_flat_webp = posixpath.normpath(posixpath.join(current_dir_rel, "_media", note_stem, webp_only)).lstrip("/")
            candidates.extend([scoped_orig, scoped_webp, scoped_flat_orig, scoped_flat_webp])

        if current_dir_rel:
            norm_orig = posixpath.normpath(posixpath.join(current_dir_rel, clean)).lstrip("/")
            norm_webp = posixpath.splitext(norm_orig)[0] + ".webp"
            candidates.extend([norm_orig, norm_webp])

        candidates.extend([clean, f"{stem_rel}.webp"])

        for c in candidates:
            if c in self.assets_by_rel:
                return f"{BASE_URL}{self.assets_by_rel[c]}"
            if c.casefold() in self.assets_by_rel:
                return f"{BASE_URL}{self.assets_by_rel[c.casefold()]}"

        for nm in (base_only.casefold(), webp_only.casefold()):
            if nm in self.assets_by_name:
                return f"{BASE_URL}{self.assets_by_name[nm]}"
        return None


class MarkdownRenderer:
    """Obsidian-flavored Markdown renderer with math/code/HTML-br protection."""

    def __init__(self, vault: VaultIndex, article: Article) -> None:
        self.vault = vault
        self.article = article
        self.dir_rel = "/".join(article.rel_parts[:-1])
        self.note_stem = article.path.stem
        self.outgoing: list[str] = []

    def _record_link(self, target_article: Article) -> None:
        if target_article.id != self.article.id and target_article.id not in self.outgoing:
            self.outgoing.append(target_article.id)

    def inline(self, text: str) -> str:
        tokens: list[str] = []

        def stash(fragment: str) -> str:
            idx = len(tokens)
            tokens.append(fragment)
            return f"\x00TOK{idx}END\x00"

        text = re.sub(
            r"`([^`\n]+)`",
            lambda m: stash(f"<code>{html.escape(m.group(1))}</code>"),
            text,
        )

        text = re.sub(
            r"(?<!\\)(?<!\$)\$(?!\$)([^$\n]+?)(?<!\\)\$(?!\$)",
            lambda m: stash(f'<span class="math-inline">\\({html.escape(m.group(1))}\\)</span>'),
            text,
        )

        text = re.sub(r"<br\s*/?>", lambda _: stash("<br>"), text, flags=re.I)
        text = re.sub(
            r"<strong>([^<\n]+)</strong>",
            lambda m: stash(f"<strong>{html.escape(m.group(1))}</strong>"),
            text,
            flags=re.I,
        )

        def replace_embed(m: re.Match[str]) -> str:
            inner = m.group(1).strip()
            parts = [p.strip() for p in inner.split("|", 1)]
            target = parts[0]
            opt = parts[1] if len(parts) > 1 else ""
            asset_url = self.vault.resolve_asset(target, self.dir_rel, self.note_stem)
            if asset_url:
                width_attr = f' style="max-width:{int(opt)}px"' if opt.isdigit() else ""
                alt = html.escape(opt if opt and not opt.isdigit() else Path(target).stem, quote=True)
                return stash(
                    f'<figure class="md-figure"><img src="{html.escape(asset_url, quote=True)}" alt="{alt}" loading="lazy"{width_attr}></figure>'
                )
            linked = self.vault.resolve_note(target.split("#", 1)[0], self.dir_rel, self.article.vault_dir_rel)
            if linked:
                self._record_link(linked)
                href = f"{BASE_URL}{linked.url_rel}"
                return stash(
                    f'<a class="wikilink" href="{html.escape(href, quote=True)}">{html.escape(opt or linked.title)}</a>'
                )
            return stash(f'<span class="wikilink is-muted" title="本地草稿或附件">{html.escape(opt or Path(target).name)}</span>')

        text = re.sub(r"!\[\[([^\]]+)\]\]", replace_embed, text)

        def replace_wikilink(m: re.Match[str]) -> str:
            inner = m.group(1).strip()
            left, alias = (inner.split("|", 1) + [""])[:2]
            note_part, heading_part = (left.split("#", 1) + [""])[:2]
            note_part = note_part.strip()
            heading_part = heading_part.strip()
            alias = alias.strip()

            if not note_part and heading_part:
                anchor = f"#{slugify(heading_part)}"
                return stash(f'<a class="wikilink" href="{html.escape(anchor, quote=True)}">{html.escape(alias or heading_part)}</a>')

            linked = self.vault.resolve_note(note_part, self.dir_rel, self.article.vault_dir_rel)
            fallback_name = note_part.split("/")[-1]
            label = alias or (f"{linked.title} § {heading_part}" if linked and heading_part else (linked.title if linked else fallback_name))
            if linked:
                self._record_link(linked)
                anchor = f"#{slugify(heading_part)}" if heading_part else ""
                href = f"{BASE_URL}{linked.url_rel}{anchor}"
                return stash(f'<a class="wikilink" href="{html.escape(href, quote=True)}">{html.escape(label)}</a>')
            return stash(f'<span class="wikilink is-muted" title="本地未发布笔记">{html.escape(label)}</span>')

        text = re.sub(r"\[\[([^\]]+)\]\]", replace_wikilink, text)

        def replace_img(m: re.Match[str]) -> str:
            alt = html.escape(m.group(1), quote=True)
            raw_url = m.group(2).strip()
            if not raw_url.startswith(("http://", "https://", "data:")):
                resolved = self.vault.resolve_asset(raw_url.lstrip("/"), self.dir_rel, self.note_stem)
                if resolved:
                    raw_url = resolved
                else:
                    return stash(f'<span class="local-asset-tag">{alt or html.escape(Path(unquote(raw_url)).name)}</span>')
            return stash(f'<figure class="md-figure"><img src="{html.escape(raw_url, quote=True)}" alt="{alt}" loading="lazy"></figure>')

        text = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", replace_img, text)

        def replace_link(m: re.Match[str]) -> str:
            label_html = html.escape(m.group(1))
            raw_url = m.group(2).strip()
            if raw_url.startswith("file://"):
                return stash(f'<span class="local-asset-tag" title="本地离线资料">{label_html}</span>')
            if raw_url.startswith("#"):
                return stash(f'<a href="#{html.escape(slugify(unquote(raw_url[1:])), quote=True)}">{label_html}</a>')
            if raw_url.startswith(("http://", "https://", "mailto:")):
                return stash(f'<a href="{html.escape(raw_url, quote=True)}" target="_blank" rel="noopener">{label_html}</a>')

            path_part, frag = (raw_url.split("#", 1) + [""])[:2]
            unq_path = unquote(path_part)
            ext_low = Path(unq_path).suffix.lower()
            if ext_low == ".md" or not ext_low:
                linked = self.vault.resolve_note(unq_path, self.dir_rel, self.article.vault_dir_rel)
                if linked:
                    self._record_link(linked)
                    anc = f"#{slugify(unquote(frag))}" if frag else ""
                    return stash(f'<a class="wikilink" href="{html.escape(BASE_URL + linked.url_rel + anc, quote=True)}">{label_html}</a>')
                return stash(f'<span class="wikilink is-muted">{label_html}</span>')
            if ext_low in LOCAL_DOC_EXTS:
                return stash(f'<span class="local-asset-tag" title="本地附件 ({html.escape(Path(unq_path).name, quote=True)})">{label_html}</span>')
            resolved_asset = self.vault.resolve_asset(unq_path, self.dir_rel, self.note_stem)
            if resolved_asset:
                return stash(f'<a href="{html.escape(resolved_asset, quote=True)}" target="_blank">{label_html}</a>')
            return stash(f'<span class="local-asset-tag">{label_html}</span>')

        text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", replace_link, text)

        escaped = html.escape(text)
        escaped = re.sub(r"==([^=\n]+)==", r"<mark>\1</mark>", escaped)
        escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
        escaped = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<em>\1</em>", escaped)
        escaped = re.sub(r"~~([^~\n]+)~~", r"<del>\1</del>", escaped)

        for idx in range(len(tokens) - 1, -1, -1):
            escaped = escaped.replace(f"\x00TOK{idx}END\x00", tokens[idx])
        return escaped

    def render(self, markdown_text: str) -> tuple[str, list[tuple[int, str, str]], str]:
        lines = markdown_text.splitlines()
        out: list[str] = []
        toc: list[tuple[int, str, str]] = []
        plain_chunks: list[str] = []
        seen_anchors: Counter[str] = Counter()

        i = 0
        n = len(lines)
        while i < n:
            line = lines[i]
            stripped = line.strip()

            if not stripped:
                i += 1
                continue

            fence_m = re.match(r"^\s*(`{3,}|~{3,})\s*([A-Za-z0-9_+-]*).*$", line)
            if fence_m:
                delim = fence_m.group(1)
                lang = fence_m.group(2).lower()
                code_lines: list[str] = []
                i += 1
                while i < n and not re.match(rf"^\s*{re.escape(delim)}\s*$", lines[i]):
                    code_lines.append(lines[i])
                    i += 1
                i += 1
                raw_code = "\n".join(code_lines)
                if lang == "mermaid":
                    out.append(f'<div class="mermaid-block"><pre class="mermaid">{html.escape(raw_code)}</pre></div>')
                else:
                    badge = html.escape(lang or "text")
                    lang_cls = f' class="language-{badge}"' if lang else ""
                    out.append(
                        f'<div class="code-block">'
                        f'<div class="code-bar"><span class="code-lang">{badge}</span>'
                        f'<button type="button" class="copy-btn" aria-label="复制代码">复制</button></div>'
                        f'<pre><code{lang_cls}>{html.escape(raw_code)}</code></pre></div>'
                    )
                continue

            if stripped.startswith("$$"):
                if stripped.endswith("$$") and len(stripped) > 4:
                    expr = stripped[2:-2].strip()
                    i += 1
                else:
                    math_lines: list[str] = []
                    first_rest = stripped[2:].strip()
                    if first_rest:
                        math_lines.append(first_rest)
                    i += 1
                    while i < n and not lines[i].strip().endswith("$$"):
                        math_lines.append(lines[i])
                        i += 1
                    if i < n:
                        last_part = lines[i].strip()[:-2].strip()
                        if last_part:
                            math_lines.append(last_part)
                        i += 1
                    expr = "\n".join(math_lines)
                out.append(f'<div class="math-display">\\[\n{html.escape(expr)}\n\\]</div>')
                continue

            if re.match(r"^[-*_]{3,}$", stripped):
                out.append("<hr>")
                i += 1
                continue

            heading_m = re.match(r"^(#{1,6})\s+(.+)$", stripped)
            if heading_m:
                level = len(heading_m.group(1))
                raw_h = heading_m.group(2).strip()
                clean_h = re.sub(r"\[\[([^\]|]+)\|([^\]]+)\]\]", r"\2", raw_h)
                clean_h = re.sub(r"\[\[([^\]]+)\]\]", r"\1", clean_h)
                clean_h = re.sub(r"[`*_~=]", "", clean_h).strip()
                base_anchor = slugify(clean_h)
                seen_anchors[base_anchor] += 1
                anchor = base_anchor if seen_anchors[base_anchor] == 1 else f"{base_anchor}-{seen_anchors[base_anchor]}"
                if level in (2, 3):
                    toc.append((level, clean_h, anchor))
                plain_chunks.append(clean_h)
                tag_lvl = min(level + 1, 4) if level == 1 else level
                out.append(
                    f'<h{tag_lvl} id="{anchor}">{self.inline(raw_h)}'
                    f'<a class="heading-anchor" href="#{anchor}" aria-label="章节链接">#</a></h{tag_lvl}>'
                )
                i += 1
                continue

            if "|" in stripped and i + 1 < n and re.match(r"^\s*\|?[\s:-]+\|[\s|:-]*$", lines[i + 1].strip()):
                headers = self._split_table_row(lines[i])
                aligns_raw = self._split_table_row(lines[i + 1])
                aligns: list[str] = []
                for col in aligns_raw:
                    c = col.strip()
                    if c.startswith(":") and c.endswith(":"):
                        aligns.append("center")
                    elif c.endswith(":"):
                        aligns.append("right")
                    else:
                        aligns.append("left")
                i += 2
                rows_html: list[str] = []
                while i < n and "|" in lines[i] and lines[i].strip():
                    cells = self._split_table_row(lines[i])
                    tds = []
                    for c_idx, cell in enumerate(cells):
                        al = aligns[c_idx] if c_idx < len(aligns) else "left"
                        plain_chunks.append(cell)
                        tds.append(f'<td style="text-align:{al}">{self.inline(cell)}</td>')
                    rows_html.append(f"<tr>{''.join(tds)}</tr>")
                    i += 1
                ths = []
                for c_idx, h_cell in enumerate(headers):
                    al = aligns[c_idx] if c_idx < len(aligns) else "left"
                    plain_chunks.append(h_cell)
                    ths.append(f'<th style="text-align:{al}">{self.inline(h_cell)}</th>')
                out.append(
                    f'<div class="table-wrap"><table><thead><tr>{"".join(ths)}</tr></thead>'
                    f'<tbody>{"".join(rows_html)}</tbody></table></div>'
                )
                continue

            if stripped.startswith(">"):
                q_lines: list[str] = []
                while i < n and lines[i].strip().startswith(">"):
                    q_lines.append(re.sub(r"^\s*>\s?", "", lines[i].rstrip()))
                    i += 1
                callout_m = re.match(r"^\[!([A-Za-z]+)\]([+-])?\s*(.*)$", q_lines[0].strip()) if q_lines else None
                if callout_m:
                    kind = callout_m.group(1).lower()
                    fold = callout_m.group(2) or ""
                    c_title = callout_m.group(3).strip()
                    default_label, icon_svg = CALLOUT_META.get(kind, CALLOUT_META["note"])
                    title_html = self.inline(c_title) if c_title else default_label
                    inner_md = "\n".join(q_lines[1:]).strip()
                    inner_html, _, inner_plain = self.render(inner_md) if inner_md else ("", [], "")
                    plain_chunks.append(inner_plain)
                    if fold in ("+", "-"):
                        open_attr = " open" if fold == "+" else ""
                        out.append(
                            f'<details class="callout callout-{html.escape(kind)}"{open_attr}>'
                            f'<summary class="callout-title"><span class="callout-icon">{icon_svg}</span>'
                            f'<span>{title_html}</span></summary>'
                            f'<div class="callout-body">{inner_html}</div></details>'
                        )
                    else:
                        out.append(
                            f'<div class="callout callout-{html.escape(kind)}">'
                            f'<div class="callout-title"><span class="callout-icon">{icon_svg}</span>'
                            f'<span>{title_html}</span></div>'
                            f'<div class="callout-body">{inner_html}</div></div>'
                        )
                else:
                    inner_html, _, inner_plain = self.render("\n".join(q_lines))
                    plain_chunks.append(inner_plain)
                    out.append(f"<blockquote>{inner_html}</blockquote>")
                continue

            list_m = re.match(r"^(\s*)([-*+]|\d+\.)\s+(.+)$", line)
            if list_m:
                list_html, next_i, list_plain = self._parse_list(lines, i)
                out.append(list_html)
                plain_chunks.append(list_plain)
                i = next_i
                continue

            para_buf: list[str] = []
            while i < n:
                cur = lines[i].rstrip()
                cs = cur.strip()
                if not cs:
                    break
                if para_buf and (
                    cs.startswith(("```", "~~~", "$$", "#", ">"))
                    or re.match(r"^[-*_]{3,}$", cs)
                    or re.match(r"^(\s*)([-*+]|\d+\.)\s+", cur)
                    or ("|" in cs and i + 1 < n and re.match(r"^\s*\|?[\s:-]+\|[\s|:-]*$", lines[i + 1].strip()))
                ):
                    break
                para_buf.append(cs)
                i += 1
            joined = "<br>".join(para_buf) if any(ln.endswith("  ") for ln in lines[i - len(para_buf) : i]) else " ".join(para_buf)
            plain_chunks.append(" ".join(para_buf))
            out.append(f"<p>{self.inline(joined)}</p>")

        plain_text = re.sub(r"\s+", " ", " ".join(plain_chunks)).strip()
        return "\n".join(out), toc, plain_text

    @staticmethod
    def _split_table_row(row: str) -> list[str]:
        s = row.strip()
        if s.startswith("|"):
            s = s[1:]
        if s.endswith("|"):
            s = s[:-1]
        return [c.strip().replace(r"\|", "|") for c in re.split(r"(?<!\\)\|", s)]

    def _parse_list(self, lines: list[str], start: int) -> tuple[str, int, str]:
        first_m = re.match(r"^(\s*)([-*+]|\d+\.)\s+(.+)$", lines[start])
        assert first_m is not None
        base_indent = len(first_m.group(1).expandtabs(2))
        ordered = first_m.group(2).endswith(".")
        tag = "ol" if ordered else "ul"
        items_html: list[str] = []
        plain_parts: list[str] = []
        has_tasks = False
        i = start
        n = len(lines)

        while i < n:
            if not lines[i].strip():
                if i + 1 < n:
                    peek = re.match(r"^(\s*)([-*+]|\d+\.)\s+", lines[i + 1])
                    if peek and len(peek.group(1).expandtabs(2)) > base_indent:
                        i += 1
                        continue
                break
            m = re.match(r"^(\s*)([-*+]|\d+\.)\s+(.+)$", lines[i])
            if not m:
                break
            indent = len(m.group(1).expandtabs(2))
            if indent < base_indent:
                break
            if indent > base_indent:
                sub_html, i, sub_plain = self._parse_list(lines, i)
                plain_parts.append(sub_plain)
                if items_html:
                    items_html[-1] = items_html[-1][:-5] + sub_html + "</li>"
                else:
                    items_html.append(f"<li>{sub_html}</li>")
                continue

            item_text = m.group(3).strip()
            plain_parts.append(item_text)
            task_m = re.match(r"^\[([ xX])\]\s+(.+)$", item_text)
            if task_m:
                has_tasks = True
                checked = task_m.group(1).lower() == "x"
                chk_attr = " checked" if checked else ""
                cls_attr = ' class="task-item is-done"' if checked else ' class="task-item"'
                items_html.append(
                    f'<li{cls_attr}><input type="checkbox" disabled{chk_attr}>'
                    f'<span>{self.inline(task_m.group(2))}</span></li>'
                )
            else:
                items_html.append(f"<li>{self.inline(item_text)}</li>")
            i += 1

        cls = ' class="task-list"' if has_tasks else ""
        return f"<{tag}{cls}>{''.join(items_html)}</{tag}>", i, " ".join(plain_parts)


def revision_dates() -> dict[str, str]:
    # A checkout or git archive gives unrelated notes the same filesystem date.
    if not (ROOT / ".git").exists() and not os.environ.get("SITE_REVISION"):
        return {}
    log = subprocess.check_output([
        "git", "-c", "core.quotePath=false", "log", "--pretty=@%cs", "--no-renames",
        "--name-only", os.environ.get("SITE_REVISION", "HEAD"), "--", "content/*.md",
    ], cwd=ROOT, text=True)
    dates = {}
    for line in log.splitlines():
        if line.startswith("@"):
            date = line[1:]
        elif line.startswith("content/"):
            dates.setdefault(line[8:], date)
    return dates


def load_vault() -> tuple[list[Category], VaultIndex]:
    vault = VaultIndex()
    categories: list[Category] = []
    if not CONTENT_DIR.exists():
        return categories, vault
    dates = revision_dates()

    for asset in sorted(CONTENT_DIR.rglob("*")):
        if asset.is_file() and asset.suffix.lower() in ASSET_EXTS:
            rel = asset.relative_to(CONTENT_DIR).as_posix()
            dest_rel = f"media/{rel}"
            vault.assets_by_rel[rel] = dest_rel
            vault.assets_by_rel[rel.casefold()] = dest_rel
            vault.assets_by_name.setdefault(asset.name.casefold(), dest_rel)

    vault_map_path = CONTENT_DIR / "_vault_map.json"
    vault_map: dict[str, list[str]] = {}
    if vault_map_path.is_file():
        try:
            vault_map = json.loads(vault_map_path.read_text(encoding="utf-8"))
        except Exception:
            vault_map = {}

    palette = ["#0f766e", "#4f46e5", "#b45309", "#0284c7"]

    for idx, cat_dir in enumerate(sorted(p for p in CONTENT_DIR.iterdir() if p.is_dir() and not p.name.startswith((".", "_")))):
        meta = parse_meta_file(cat_dir)
        num_order, clean_dir_name = strip_num_prefix(cat_dir.name)
        cat_name = str(meta.get("name") or clean_dir_name)
        cat_slug = slugify(str(meta.get("slug") or clean_dir_name))
        cat_order = parse_int(meta.get("order"), num_order if num_order is not None else idx + 1)
        cat_color = str(meta.get("color") or palette[idx % len(palette)])
        cat_icon = str(meta.get("icon") or "book")
        cat_desc = str(meta.get("description") or "")

        root_folder = FolderNode(name=cat_dir.name, display_name=cat_name, order=cat_order, slug=cat_slug)
        category = Category(
            name=cat_name,
            description=cat_desc,
            icon=cat_icon,
            color=cat_color,
            order=cat_order,
            slug=cat_slug,
            path=cat_dir,
            root_folder=root_folder,
        )

        for md_path in sorted(cat_dir.rglob("*.md")):
            if any(part.startswith((".", "_")) for part in md_path.relative_to(cat_dir).parts):
                continue
            raw_text = md_path.read_text(encoding="utf-8", errors="replace")
            front, body = split_front_matter(raw_text)
            if not publishable(front):
                continue

            rel_to_cat = md_path.relative_to(cat_dir)
            rel_to_content = md_path.relative_to(CONTENT_DIR)
            sub_parts = rel_to_cat.parts[:-1]

            cur_folder = root_folder
            slug_segments = [cat_slug]
            section_names: list[str] = []
            for sp in sub_parts:
                if sp.lower() in {"assets", "attachments", "figures", "_media"}:
                    continue
                if sp not in cur_folder.subfolders:
                    sp_meta = parse_meta_file(cat_dir.joinpath(*rel_to_cat.parts[: len(section_names) + 1]))
                    sp_num, sp_clean = strip_num_prefix(sp)
                    sp_disp = str(sp_meta.get("name") or sp_clean)
                    sp_order = parse_int(sp_meta.get("order"), sp_num if sp_num is not None else 50)
                    cur_folder.subfolders[sp] = FolderNode(
                        name=sp,
                        display_name=sp_disp,
                        order=sp_order,
                        slug=slugify(sp_clean),
                    )
                cur_folder = cur_folder.subfolders[sp]
                slug_segments.append(cur_folder.slug)
                section_names.append(cur_folder.display_name)

            stem_num, stem_clean = strip_num_prefix(md_path.stem)

            leading_h1 = ""
            h1_match = re.match(r"^#\s+(.+?)\s*(?:\n+|$)(.*)$", body, re.S)
            if h1_match:
                leading_h1 = re.sub(r"[`*_~]", "", h1_match.group(1).strip())
                body = h1_match.group(2).strip()

            raw_title = str(front.get("title") or leading_h1 or stem_clean)
            group_label = section_names[-1] if section_names else cat_name
            title = clean_display_title(raw_title, group_label)

            art_slug = slugify(str(front.get("slug") or stem_clean))
            base_url_rel = original = "/".join([*slug_segments, art_slug])
            suffix = 1
            while base_url_rel in vault.by_id:
                suffix += 1
                base_url_rel = f"{original}-{suffix}"
            url_rel = base_url_rel + "/"

            raw_tags = front.get("tags") or []
            if isinstance(raw_tags, str):
                tags = [t.strip().lstrip("#") for t in re.split(r"[,，\s]+", raw_tags) if t.strip()]
            elif isinstance(raw_tags, list):
                tags = [str(t).strip().lstrip("#") for t in raw_tags if str(t).strip()]
            else:
                tags = []

            raw_aliases = front.get("aliases") or []
            aliases = [str(a).strip() for a in raw_aliases] if isinstance(raw_aliases, list) else ([str(raw_aliases)] if raw_aliases else [])
            if raw_title and raw_title != title:
                aliases.append(raw_title)

            mtime = dates.get(rel_to_content.as_posix()) or datetime.fromtimestamp(md_path.stat().st_mtime).strftime("%Y-%m-%d")
            created = str(front.get("created") or front.get("date") or mtime)[:10]
            updated = str(front.get("updated") or front.get("lastmod") or mtime)[:10]
            summary = str(front.get("summary") or front.get("description") or extract_auto_summary(body))
            order = parse_int(front.get("order"), parse_int(front.get("lc_id"), stem_num if stem_num is not None else 500))
            featured = str(front.get("featured", "")).lower() == "true"
            wc, mins = estimate_reading(body)

            extra_props: dict[str, str] = {}
            for pk in ("lc_id", "difficulty", "arxiv_id", "url", "repo"):
                if front.get(pk):
                    extra_props[pk] = str(front[pk])

            v_keys = vault_map.get(rel_to_content.as_posix()) or []
            orig_vault_dir = posixpath.dirname(v_keys[0]) if v_keys else ""

            article = Article(
                id=url_rel.strip("/"),
                title=title,
                summary=summary,
                created=created,
                updated=updated,
                order=order,
                featured=featured,
                tags=tags,
                aliases=aliases,
                props=extra_props,
                path=md_path,
                rel_parts=rel_to_content.parts,
                url_rel=url_rel,
                body=body,
                category=category,
                group_slug=cur_folder.slug,
                section_label=group_label,
                vault_dir_rel=orig_vault_dir,
                word_count=wc,
                reading_minutes=mins,
            )
            cur_folder.articles.append(article)
            category.articles.append(article)
            vault.register_article(article, extra_keys=v_keys)

        def sort_folder(node: FolderNode) -> None:
            node.articles.sort(key=lambda a: (a.order, a.path.name))
            sorted_subs = sorted(node.subfolders.items(), key=lambda kv: (kv[1].order, kv[1].name))
            node.subfolders = dict(sorted_subs)
            for child in node.subfolders.values():
                sort_folder(child)

        sort_folder(root_folder)
        ordered_cat_articles: list[Article] = [*root_folder.articles]
        for sub in root_folder.subfolders.values():
            ordered_cat_articles.extend(sub.articles)
        category.articles = ordered_cat_articles
        categories.append(category)

    categories.sort(key=lambda c: (c.order, c.name))

    for article in vault.articles:
        renderer = MarkdownRenderer(vault, article)
        article.html, article.toc, article.plain_text = renderer.render(article.body)
        article.outgoing_ids = renderer.outgoing
        if not article.summary and article.plain_text:
            article.summary = article.plain_text[:110] + ("…" if len(article.plain_text) > 110 else "")

    for src in vault.articles:
        for dst_id in src.outgoing_ids:
            dst = vault.by_id.get(dst_id)
            if dst:
                dst.backlinks.append((src, src.summary))

    return categories, vault


NAV_LABELS = {"courses": "课程", "projects": "项目", "papers": "论文", "algorithms": "算法"}


def category_links(categories: list[Category], active_slug: str = "") -> str:
    links = []
    for cat in categories:
        current = ' class="is-active" aria-current="page"' if cat.slug == active_slug else ""
        label = NAV_LABELS.get(cat.slug, cat.name)
        links.append(f'<a href="{BASE_URL}{cat.slug}/"{current}>{html.escape(label)}</a>')
    current = ' class="is-active" aria-current="page"' if active_slug == "skills" else ""
    links.append(f'<a href="{BASE_URL}skills/"{current}>工具箱</a>')
    return "".join(links)


def page_shell(
    *,
    title: str,
    description: str,
    body_html: str,
    categories: list[Category],
    active_cat_slug: str = "",
    has_sidebar: bool = False,
) -> str:
    root = BASE_URL
    desc_esc = html.escape(description or "xiaoli2002 · 技术与学习笔记", quote=True)
    title_esc = html.escape(title)

    current = ' class="is-active" aria-current="page"' if active_cat_slug == "posts" else ""
    nav_links = f'<a href="{root}posts/"{current}>归档</a>' + category_links(categories, active_cat_slug)
    current = ' class="is-active" aria-current="page"' if active_cat_slug == "about" else ""
    nav_links += f'<a href="{root}about/"{current}>关于</a>'
    menu_id = "docSidebar" if has_sidebar else "topNav"
    menu_btn = (
        f'<button type="button" class="icon-btn mobile-menu-btn" id="mobileMenuBtn" aria-label="导航菜单" aria-controls="{menu_id}" aria-expanded="false">'
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><line x1="3" x2="21" y1="6" y2="6"/><line x1="3" x2="15" y1="12" y2="12"/><line x1="3" x2="21" y1="18" y2="18"/></svg>'
        "</button>"
    )
    # Keep search and navigation independent of third-party article renderers.
    extra_css = ""
    renderers = ""
    if active_cat_slug == "skills":
        extra_css = f'<link rel="stylesheet" href="{root}static/css/toolbox.css?v=3">'
        renderers = f'<script defer src="{root}static/js/toolbox.js?v=2"></script>'

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title_esc}</title>
  <meta name="description" content="{desc_esc}">
  <link rel="manifest" href="{root}manifest.webmanifest">
  <link rel="apple-touch-icon" sizes="180x180" href="{root}static/apple-touch-icon.png">
  <meta name="apple-mobile-web-app-title" content="xli 笔记">
  <meta name="apple-mobile-web-app-capable" content="yes">
  <meta name="mobile-web-app-capable" content="yes">
  <meta name="theme-color" media="(prefers-color-scheme: light)" content="#ffffff">
  <meta name="theme-color" media="(prefers-color-scheme: dark)" content="#161719">
  <script>
    (function() {{
      var saved;
      try {{ saved = localStorage.getItem("xl-theme"); }} catch (_) {{}}
      var dark = saved ? saved === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
      document.documentElement.setAttribute("data-theme", dark ? "dark" : "light");
    }})();
  </script>
  <link rel="icon" type="image/png" href="{root}static/app-192.png">
  <link rel="stylesheet" href="{root}static/css/style.css?v=ink2">
  <link rel="stylesheet" href="{root}static/css/search.css?v=1">
  {extra_css}
</head>
<body data-base="{root}" class="{'reading-page' if has_sidebar else 'index-page'}">
  <a class="skip-link" href="#main">跳到正文</a>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="topbar-left">
        <button type="button" class="icon-btn" id="appBack" aria-label="返回上一页" hidden>
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m15 5-7 7 7 7"/></svg>
        </button>
        {menu_btn}
        <a class="brand" href="{root}" aria-label="xiaoli2002 首页">
          <svg viewBox="0 0 82 48" fill="none" stroke="currentColor" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path pathLength="1" d="M5 23C18 11 23 18 25 26S29 38 37 31C54 17 58 1 51 4C45 6 31 40 43 35Q50 32 58 20C51 32 52 43 74 27M37 13Q27 26 10 37"/>
            <path pathLength="1" d="M9 44Q30 37 73 36"/>
            <circle cx="61" cy="12" r="2.2" fill="var(--sun)" stroke="none"/>
          </svg>
        </a>
      </div>

      <nav class="topnav" id="topNav" aria-label="主导航">
        {nav_links}
      </nav>

      <div class="topbar-right">
        <button type="button" class="search-btn" id="searchTrigger" aria-label="搜索笔记">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>
        </button>
        <button type="button" class="icon-btn" id="themeToggle" aria-label="切换深浅色主题" title="切换主题">
          <svg class="sun-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2m-7.07-17.07 1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>
          <svg class="moon-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></svg>
        </button>
        <a class="icon-btn" href="https://github.com/xiaoxiaoniu1" target="_blank" rel="noopener" aria-label="GitHub" title="GitHub @xiaoxiaoniu1">
          <svg viewBox="0 0 24 24" fill="currentColor"><path d="M12 2C6.48 2 2 6.58 2 12.26c0 4.53 2.87 8.37 6.84 9.73.5.09.68-.22.68-.49 0-.24-.01-.87-.01-1.71-2.78.62-3.37-1.37-3.37-1.37-.45-1.18-1.11-1.5-1.11-1.5-.91-.64.07-.63.07-.63 1 .07 1.53 1.06 1.53 1.06.9 1.57 2.35 1.12 2.92.86.09-.67.35-1.12.63-1.38-2.22-.26-4.56-1.14-4.56-5.07 0-1.12.39-2.03 1.03-2.75-.1-.26-.45-1.3.1-2.71 0 0 .84-.28 2.75 1.05A9.36 9.36 0 0 1 12 6.84c.85 0 1.71.12 2.51.35 1.91-1.33 2.75-1.05 2.75-1.05.55 1.41.2 2.45.1 2.71.64.72 1.03 1.63 1.03 2.75 0 3.94-2.34 4.81-4.57 5.06.36.32.68.94.68 1.9 0 1.37-.01 2.48-.01 2.82 0 .27.18.59.69.49A10.27 10.27 0 0 0 22 12.26C22 6.58 17.52 2 12 2Z"/></svg>
        </a>
      </div>
    </div>
  </header>

  <div id="menuBackdrop" class="menu-backdrop" hidden></div>
  <main class="page-main" id="main">
{body_html}
  </main>

  <footer class="site-footer">
    <div class="footer-inner">
      <span>© xiaoli2002</span>
      <div class="footer-links">
        <a href="{root}posts/">归档</a>
        <a href="https://github.com/xiaoxiaoniu1" target="_blank" rel="noopener">GitHub ↗</a>
        <a href="#main">回到顶部 ↑</a>
      </div>
    </div>
  </footer>

  <div id="searchApp"></div>

  <div class="lightbox" id="lightbox" hidden>
    <img id="lightboxImg" alt="">
  </div>

  <script defer src="{root}static/js/main.js?v=ink2"></script>
  <script defer src="{root}static/js/search.js?v=1"></script>{renderers}
</body>
</html>
"""


# Project introductions are editorial. Links and totals always follow the published vault.
PROJECT_SPOTLIGHTS = {
    "opsguard-agent": (
        "OpsGuard-Agent", "从告警排查到代码修复与验证",
        '<path d="M12 2 21 6v6c0 5-6 9-9 10-3-1-9-5-9-10V6z"/><path d="M6 12h3l2-4 3 8 2-4h2"/>',
    ),
    "omnidesk": (
        "OmniDesk", "用 Go 和 Python 搭建智能客服",
        '<path d="M4 13V9a8 8 0 0 1 16 0v4m-16-3h3v8H5a3 3 0 0 1-3-3v-2a3 3 0 0 1 2-3ZM20 10h-3v8h2a3 3 0 0 0 3-3v-2a3 3 0 0 0-2-3ZM19 18c0 2-2 3-4 3h-3"/>',
    ),
    "pulsefeed": (
        "PulseFeed", "高并发信息流与内容发布系统",
        '<path d="m12 2 10 5-10 5L2 7zM2 12l10 5 10-5M2 17l10 5 10-5"/>',
    ),
}


def render_projects(categories: list[Category]) -> str:
    projects = next((cat for cat in categories if cat.slug == "projects"), None)
    if not projects:
        return ""
    links = []
    for group in projects.root_folder.subfolders.values():
        if not group.total_count or group.slug not in PROJECT_SPOTLIGHTS:
            continue
        name, intro, icon = PROJECT_SPOTLIGHTS[group.slug]
        links.append(
            f'<a class="project-link" href="{BASE_URL}projects/#group-{group.slug}" title="{intro}">'
            f'<svg viewBox="0 0 24 24" stroke="currentColor" fill="none" stroke-width="1.7" '
            f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{icon}</svg>{name}</a>'
        )
    return '<div class="project-list"><span>我的项目</span>' + "".join(links) + '</div>' if links else ""


def note_row(note: Article, label: str = "") -> str:
    date = html.escape(note.updated)
    return (
        f'<a class="note-row" href="{BASE_URL}{note.url_rel}">'
        f'<span>{html.escape(label or note.title)}</span>'
        f'<small><time datetime="{date}">{date[5:].replace("-", "/")}</time>'
        f' · {note.reading_minutes} 分钟</small></a>'
    )


def render_archive(categories: list[Category], notes: list[Article]) -> str:
    years = {}
    for note in notes:
        years.setdefault(note.updated[:4], []).append(note_row(note))
    sections = "".join(
        f'<section class="year"><h2>{html.escape(year)}</h2>{"".join(rows)}</section>'
        for year, rows in years.items()
    )
    body = f"""
    <div class="home-wrap archive">
      <header><h1>笔记归档</h1>
        <p>共 {len(notes)} 篇，按更新日期排列。</p>
        <nav aria-label="按栏目浏览">{category_links(categories, "")}</nav>
      </header>
      {sections}
    </div>"""
    return page_shell(title="笔记归档 · xiaoli2002", description="按年份浏览全部公开笔记",
                      body_html=body, categories=categories, active_cat_slug="posts")


def render_about(categories: list[Category], notes: list[Article]) -> str:
    picks = {
        "courses/agent框架与多智能体实战/从模型调用到agent循环/": "用户只问了一次，模型为什么要调用两次？",
        "courses/coding-agent与claude-code/权限判断与hooks/": "一次工具调用，谁有权让它停下？",
        "projects/pulsefeed/ep07-重试-退避与任务回收/": "进程已经退出，为什么任务还在运行？",
    }
    by_url = {note.url_rel: note for note in notes}
    reading = "".join(note_row(by_url[url], label) for url, label in picks.items() if url in by_url)
    body = f"""
    <article class="home-wrap about">
      <header class="home-intro">
        <img class="landscape" src="{BASE_URL}static/study.svg" alt="">
        <h1>你好，我是 xli<span>.</span></h1>
        <p>BUPT　·　<a href="https://github.com/xiaoxiaoniu1" target="_blank" rel="noopener">GitHub ↗</a></p>
      </header>
      <p>我用 Go 和 Python 写后端，也在做 AI Agent。我经常想，如果一个 Agent 告诉我「故障修好了」，它得拿出什么证据，我才会相信？</p>
      <p>在 <a href="https://github.com/xiaoxiaoniu1/opsguard-agent" target="_blank" rel="noopener">OpsGuard-Agent</a> 里，我让一个 Agent 用只读权限排查故障，另一个在隔离的代码副本里修复。最后，由独立的验证程序运行测试，检查原来的故障能否复现。</p>
      <h2>我还在做什么</h2>
      <p>做智能客服 <a href="https://github.com/xiaoxiaoniu1/OmniDesk" target="_blank" rel="noopener">OmniDesk</a> 时，我给自己出了一道题。工单已经建好，回执却丢了，客服再试一次会怎样？我给每次建单请求分配了唯一标识，这样重试时就能找回原来的工单。</p>
      <p>在信息流项目 <a href="https://github.com/xiaoxiaoniu1/PulseFeed" target="_blank" rel="noopener">PulseFeed</a> 里，我让 AI 给出选题建议，再由后端核对它引用的帖子，附上原文。这样我就能对照着读，看看 AI 有没有误解原作者的意思。</p>
      {'<h2>从这几篇读起</h2>' + reading if reading else ''}
    </article>"""
    return page_shell(title="关于我 · xli", description="我是 xli，来自 BUPT。我用 Go 和 Python 写后端，研究怎样验证 AI Agent 的工作。",
                      body_html=body, categories=categories, active_cat_slug="about")


def render_home(categories: list[Category], notes: list[Article]) -> str:
    # Editorial labels point to existing notes. A removed article drops out automatically.
    picks = {
        "courses/agent框架与多智能体实战/从模型调用到agent循环/": "用户只问了一次，模型为什么要调用两次？",
        "projects/omnidesk/agent编排与工具调用/": "OmniDesk 的 Agent 编排与工具调用",
    }
    by_url = {note.url_rel: note for note in notes}
    selected = [note_row(by_url[url], label) for url, label in picks.items() if url in by_url]
    selected.extend(note_row(note) for note in notes if note.featured and note.url_rel not in picks)

    collections = []
    for cat in categories:
        topics = [
            f'<a href="{BASE_URL}{cat.slug}/#group-{group.slug}">{html.escape(group.display_name)}</a>'
            for group in cat.root_folder.subfolders.values() if group.total_count
        ]
        collections.append(
            f'<details class="collection"><summary>'
            f'<span class="collection-icon">{get_icon_svg(cat.icon)}</span>'
            f'{html.escape(cat.name)}<small>{cat.article_count} 篇</small>'
            f'<span class="collection-arrow">{SVG_ICONS["chevron"]}</span></summary>'
            f'<div class="collection-links"><a href="{BASE_URL}{cat.slug}/">查看全部 →</a>'
            f'{"".join(topics)}</div></details>'
        )

    landscape = (STATIC_DIR / "landscape.svg").read_text(encoding="utf-8")
    body = f"""
    <div class="home-wrap">
      <header class="home-intro">
        <div class="landscape" aria-hidden="true">{landscape}</div>
        <h1>xiaoli2002</h1>
        <p>你好，我是 <a href="{BASE_URL}about/" aria-label="关于 xli">xli</a>。</p>
        <p>我用 Go 和 Python 做后端，研究怎样让 <a href="{BASE_URL}courses/#group-stanford-cs329z">AI Agent</a> 可靠地完成任务。<br class="wide-break">这里记录我的<a href="{BASE_URL}courses/">课程笔记</a>、<a href="{BASE_URL}projects/">项目实践</a>、<a href="{BASE_URL}papers/">论文精读</a>和<a href="{BASE_URL}algorithms/">算法题解</a>。</p>
        {render_projects(categories)}
      </header>
      <button class="find-note" type="button" data-open-search>
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><circle cx="10.5" cy="10.5" r="7.5"/><path d="m16 16 5 5"/></svg>
        <span>搜索 {len(notes)} 篇笔记</span><kbd>⌘ K</kbd>
      </button>
      <section class="home-notes" aria-label="笔记">
        <div class="section-heading">
          <button aria-pressed="true" aria-controls="picks">精选</button>
          <button aria-pressed="false" aria-controls="recent">最近更新</button>
          <a href="{BASE_URL}posts/">全部笔记 <span aria-hidden="true">→</span></a>
        </div>
        <div id="picks">{''.join(selected[:8]) or ''.join(note_row(n) for n in notes[:7])}</div>
        <div id="recent" hidden>{''.join(note_row(n) for n in notes[:8])}</div>
      </section>
      <section id="collections" aria-labelledby="browse-heading">
        <h2 id="browse-heading">按主题浏览</h2>
        {''.join(collections)}
      </section>
    </div>
    """
    return page_shell(
        title="xiaoli2002 · 技术与学习笔记",
        description="AI Agent 系统、Go 后端、课程笔记、项目复盘、论文精读与算法题解",
        body_html=body, categories=categories,
    )


def render_category_page(category: Category, categories: list[Category]) -> str:
    groups = [sf for sf in category.root_folder.subfolders.values() if sf.total_count > 0]

    jump_chips = [
        f'<a class="jump-chip" href="#group-{html.escape(sf.slug, quote=True)}">'
        f'{html.escape(sf.display_name)} <em>{sf.total_count}</em></a>'
        for sf in groups
    ]

    group_sections: list[str] = []
    for sf in groups:
        rows = []
        for art in sf.articles:
            badge = ""
            if art.props.get("difficulty"):
                d = art.props["difficulty"]
                badge = f'<span class="diff-tag is-{html.escape(d.lower())}">{html.escape(d)}</span>'
            rows.append(
                f'<a class="clean-row" href="{BASE_URL}{art.url_rel}">'
                f'<div class="clean-row-left">'
                f'<span class="clean-row-title">{html.escape(art.title)}</span>'
                f'{badge}'
                f'</div>'
                f'<span class="clean-row-meta">{html.escape(art.updated[5:].replace("-", "/"))} · {art.reading_minutes} 分钟</span>'
                f'</a>'
            )
        group_sections.append(
            f'<section class="topic-block" id="group-{html.escape(sf.slug, quote=True)}">'
            f'<div class="topic-block-head">'
            f'<h2>{html.escape(sf.display_name)}</h2>'
            f'<span>{sf.total_count} 篇</span>'
            f'</div>'
            f'<div class="clean-list">{"".join(rows)}</div>'
            f'</section>'
        )

    body = f"""
    <div class="section-wrap">
      <header class="section-hero">
        <div class="section-hero-top">
          <span class="collection-icon">{get_icon_svg(category.icon)}</span>
          <span>{category.article_count} 篇笔记 · {len(groups)} 个专题</span>
        </div>
        <h1>{html.escape(category.name)}</h1>
        <p>{html.escape(category.description)}</p>
      </header>
      <nav class="jump-bar" aria-label="专题快速跳转">
        <h2>本栏专题</h2>
        {''.join(jump_chips)}
      </nav>
      <div class="topics-stack">
        {''.join(group_sections)}
      </div>
    </div>
    """
    return page_shell(
        title=f"{category.name} · xiaoli2002",
        description=category.description,
        body_html=body,
        categories=categories,
        active_cat_slug=category.slug,
    )


def render_section_sidebar(article: Article, categories: list[Category]) -> str:
    """Two levels of navigation, with the reader's current topic expanded."""
    cat = article.category
    groups = [sf for sf in cat.root_folder.subfolders.values() if sf.total_count > 0]
    blocks: list[str] = []

    for sf in groups:
        is_active_group = any(a.id == article.id for a in sf.articles)
        open_attr = " open" if is_active_group else ""
        links = [
            f'<a class="side-link{" is-active" if a.id == article.id else ""}" href="{BASE_URL}{a.url_rel}">'
            f'{html.escape(a.title)}</a>'
            for a in sf.articles
        ]
        blocks.append(
            f'<details class="side-group"{open_attr}>'
            f'<summary>'
            f'<span class="side-chevron">{SVG_ICONS["chevron"]}</span>'
            f'<span class="side-group-name">{html.escape(sf.display_name)}</span>'
            f'<span class="side-group-count">{sf.total_count}</span>'
            f'</summary>'
            f'<div class="side-group-items">{"".join(links)}</div>'
            f'</details>'
        )

    return (
        f'<aside class="doc-sidebar" id="docSidebar" aria-label="{html.escape(cat.name)}目录">'
        f'<div class="doc-sidebar-top">'
        f'<nav class="drawer-links" aria-label="主导航">{category_links(categories, cat.slug)}<a href="{BASE_URL}about/">关于</a></nav>'
        f'<a class="doc-sidebar-back" href="{BASE_URL}{cat.slug}/">← {html.escape(cat.name)}</a>'
        f'<input type="search" id="sidebarFilter" aria-label="筛选本栏目录" placeholder="筛选本栏目录…" autocomplete="off">'
        f'</div>'
        f'<nav class="doc-sidebar-nav" id="sidebarNav">{"".join(blocks)}</nav>'
        f'<p id="noSideResults" hidden>本栏没有匹配的笔记</p>'
        f'</aside>'
    )


def render_article_page(article: Article, categories: list[Category]) -> str:
    cat = article.category
    sidebar = render_section_sidebar(article, categories)

    toc_links = [
        f'<a class="toc-link level-{lvl}" href="#{anchor}">{html.escape(t)}</a>'
        for lvl, t, anchor in article.toc
    ]
    inline_toc_html = ""
    rail_toc_html = ""
    if len(article.toc) >= 2:
        inline_toc_html = (
            f'<details class="inline-toc">'
            f'<summary>本文大纲（{len(article.toc)} 节）</summary>'
            f'<nav>{"".join(toc_links)}</nav>'
            f'</details>'
        )
        rail_toc_html = (
            f'<aside class="outline-rail" aria-label="本页大纲">'
            f'<div class="outline-rail-inner">'
            f'<div class="outline-title">本页大纲</div>'
            f'<nav id="tocNav">{"".join(toc_links)}</nav>'
            f'</div></aside>'
        )

    meta_extras: list[str] = []
    if article.props.get("lc_id"):
        meta_extras.append(f'<span>LeetCode #{html.escape(article.props["lc_id"])}</span>')
    if article.props.get("difficulty"):
        d = article.props["difficulty"]
        meta_extras.append(f'<span class="diff-tag is-{html.escape(d.lower())}">{html.escape(d)}</span>')
    if article.props.get("arxiv_id"):
        aid = article.props["arxiv_id"]
        meta_extras.append(f'<a href="https://arxiv.org/abs/{html.escape(aid, quote=True)}" target="_blank" rel="noopener">arXiv:{html.escape(aid)} ↗</a>')
    if article.props.get("url") and article.props["url"].startswith(("http://", "https://")):
        meta_extras.append(f'<a href="{html.escape(article.props["url"], quote=True)}" target="_blank" rel="noopener">题目/原文链接 ↗</a>')
    if article.props.get("repo") and article.props["repo"].startswith(("http://", "https://")):
        meta_extras.append(f'<a href="{html.escape(article.props["repo"], quote=True)}" target="_blank" rel="noopener">GitHub 仓库 ↗</a>')

    backlinks_html = ""
    if article.backlinks:
        bl_links = [
            f'<a href="{BASE_URL}{src.url_rel}">{html.escape(src.title)}</a>'
            for src, _ in article.backlinks[:8]
        ]
        backlinks_html = (
            f'<div class="note-backlinks">'
            f'<span>相关引用笔记：</span>'
            f'{" · ".join(bl_links)}'
            f'</div>'
        )

    siblings = cat.articles
    idx = next((i for i, a in enumerate(siblings) if a.id == article.id), -1)
    prev_art = siblings[idx - 1] if idx > 0 else None
    next_art = siblings[idx + 1] if 0 <= idx < len(siblings) - 1 else None
    pager_parts = []
    if prev_art:
        pager_parts.append(
            f'<a class="pager-link prev" href="{BASE_URL}{prev_art.url_rel}">'
            f'<span>上一篇</span><strong>{html.escape(prev_art.title)}</strong></a>'
        )
    else:
        pager_parts.append("<div></div>")
    if next_art:
        pager_parts.append(
            f'<a class="pager-link next" href="{BASE_URL}{next_art.url_rel}">'
            f'<span>下一篇</span><strong>{html.escape(next_art.title)}</strong></a>'
        )

    extras_joined = "".join(f'<span class="meta-dot">·</span>{item}' for item in meta_extras)

    body = f"""
    <div class="doc-layout">
      {sidebar}

      <div class="doc-content-wrap">
        <article class="doc-article">
          <nav class="breadcrumbs" aria-label="路径">
            <a href="{BASE_URL}{cat.slug}/">{html.escape(cat.name)}</a>
            <span>/</span>
            <a href="{BASE_URL}{cat.slug}/#group-{html.escape(article.group_slug, quote=True)}">{html.escape(article.section_label)}</a>
          </nav>

          <header class="doc-header">
            <h1>{html.escape(article.title)}</h1>
            <div class="doc-meta">
              <time>{html.escape(article.updated)}</time>
              <span class="meta-dot">·</span>
              <span>约 {article.reading_minutes} 分钟阅读</span>
              {extras_joined}
              <button class="reading-mode" id="readingMode" type="button" aria-pressed="false">{SVG_ICONS["book"]}<span>专注阅读</span></button>
            </div>
          </header>

          {inline_toc_html}

          <div class="prose" id="noteProse">
{article.html}
          </div>

          {backlinks_html}

          <nav class="doc-pager" aria-label="上下篇">
            {''.join(pager_parts)}
          </nav>
        </article>
      </div>

      {rail_toc_html}
    </div>
    """
    return page_shell(
        title=f"{article.title} · xiaoli2002",
        description=article.summary,
        body_html=body,
        categories=categories,
        active_cat_slug=cat.slug,
        has_sidebar=True,
    )


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def build(base_url: str | None = None) -> None:
    global BASE_URL
    if base_url is not None:
        BASE_URL = normalize_base_url(base_url)
    categories, vault = load_vault()
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True)

    if STATIC_DIR.exists():
        shutil.copytree(STATIC_DIR, OUTPUT_DIR / "static")

    write_text(OUTPUT_DIR / "manifest.webmanifest", json.dumps({
        "name": "xli 笔记", "short_name": "xli 笔记", "lang": "zh-CN",
        "id": BASE_URL, "start_url": BASE_URL, "scope": BASE_URL,
        "display": "standalone", "background_color": "#ffffff", "theme_color": "#ffffff",
        "icons": [
            {"src": f"{BASE_URL}static/app-{size}.png", "sizes": f"{size}x{size}", "type": "image/png"}
            for size in (192, 512)
        ],
    }, ensure_ascii=False, indent=2))

    shutil.make_archive(
        str(OUTPUT_DIR / "paper-to-blog"), "zip", root_dir=ROOT / "skills", base_dir="paper-to-blog"
    )

    copied_srcs: set[str] = set()
    for rel, dest_rel in vault.assets_by_rel.items():
        src = CONTENT_DIR / rel
        if not src.is_file() or str(src) in copied_srcs:
            continue
        copied_srcs.add(str(src))
        dst = OUTPUT_DIR / dest_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    search_records = [
        {
            "id": a.id,
            "title": a.title,
            "category": a.category.name,
            "section": a.section_label,
            "url": f"{BASE_URL}{a.url_rel}",
            "tags": a.tags,
            "summary": a.summary,
            "headings": [t for _, t, _ in a.toc[:16]],
            "text": a.plain_text[:680],
            "updated": a.updated,
        }
        for a in vault.articles
    ]
    tools = list(toolbox.search_entries(BASE_URL))
    search_records.extend(tools)
    if BASE_URL == "/":
        with (OUTPUT_DIR / "search-full.json").open("w", encoding="utf-8") as stream:
            json.dump(full_records(vault.articles, tools, BASE_URL), stream, ensure_ascii=False, separators=(",", ":"))
    shutil.copyfile(ROOT / "frontend" / "search.css", OUTPUT_DIR / "static/css/search.css")
    write_text(OUTPUT_DIR / "skills/index.html", page_shell(
        title="学习工具箱 · xiaoli2002",
        description="用 Pair Programming 读代码，knowledge-distill 整理笔记，OfferForge 刷卡，go-agent-recall 练面试。",
        body_html=toolbox.render(BASE_URL),
        categories=categories,
        active_cat_slug="skills",
    ))
    write_text(OUTPUT_DIR / "search-index.json", json.dumps(search_records, ensure_ascii=False))

    chronological = sorted(vault.articles, key=lambda a: a.updated, reverse=True)
    write_text(OUTPUT_DIR / "index.html", render_home(categories, chronological))
    write_text(OUTPUT_DIR / "about/index.html", render_about(categories, chronological))
    write_text(OUTPUT_DIR / "posts/index.html", render_archive(categories, chronological))
    write_text(
        OUTPUT_DIR / "404.html",
        page_shell(
            title="404 · 未找到该笔记",
            description="页面不存在",
            body_html=(
                '<div class="empty-state"><h1>404</h1>'
                '<p>未找到对应的公开笔记。</p>'
                f'<a class="back-home-btn" href="{BASE_URL}">返回首页</a></div>'
            ),
            categories=categories,
        ),
    )

    for cat in categories:
        write_text(OUTPUT_DIR / cat.slug / "index.html", render_category_page(cat, categories))
        for art in cat.articles:
            write_text(OUTPUT_DIR / art.url_rel.strip("/") / "index.html", render_article_page(art, categories))

    (OUTPUT_DIR / ".nojekyll").touch()
    print(f"Built {len(categories)} sections, {len(vault.articles)} curated notes into {OUTPUT_DIR}/ (base={BASE_URL})")


if __name__ == "__main__":
    cli_base = sys.argv[1] if len(sys.argv) > 1 else None
    build(cli_base)
