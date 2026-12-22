#!/usr/bin/env python3
"""
xiaoli2002 — Obsidian-native Digital Garden & Technical Notes Generator.

Dependency-free Python 3 static site generator supporting 4 top-level domains
(课程与学习笔记 / 项目笔记 / 论文 / 算法), arbitrary nested Obsidian directories,
[[wikilinks]] (including vault-path aliases and note.md lecture folders),
![[image embeds]] with transparent .webp fallback, GFM tables with <br>,
Obsidian callouts, KaTeX math, Mermaid diagrams, and 250+ note scale.
"""

from __future__ import annotations

import html
import json
import math
import os
import posixpath
import re
import shutil
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote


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
    "cpu": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M15 2v2M9 2v2M20 15h2M20 9h2M15 20v2M9 20v2M2 15h2M2 9h2"/></svg>',
    "sparkles": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z"/><path d="M5 3v4M3 5h4M19 17v4M17 19h4"/></svg>',
    "server": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect width="20" height="8" x="2" y="2" rx="2"/><rect width="20" height="8" x="2" y="14" rx="2"/><line x1="6" x2="6.01" y1="6" y2="6"/><line x1="6" x2="6.01" y1="18" y2="18"/></svg>',
    "layers": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/><path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/><path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/></svg>',
    "book": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H19a1 1 0 0 1 1 1v18a1 1 0 0 1-1 1H6.5a1 1 0 0 1 0-5H20"/></svg>',
    "terminal": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="4 17 10 11 4 5"/><line x1="12" x2="20" y1="19" y2="19"/></svg>',
    "compass": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/></svg>',
    "code": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg>',
    "paper": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" x2="8" y1="13" y2="13"/><line x1="16" x2="8" y1="17" y2="17"/><line x1="10" x2="8" y1="9" y2="9"/></svg>',
    "folder": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M20 20a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.9a2 2 0 0 1-1.69-.9L9.6 3.9A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2Z"/></svg>',
    "file": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/></svg>',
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
    tags: list[str]
    aliases: list[str]
    props: dict[str, str]
    path: Path
    rel_parts: tuple[str, ...]
    url_rel: str
    body: str
    category: "Category"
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
    if not text.startswith("---"):
        return {}, text.strip()
    m = re.match(r"^---\s*\n(.*?)\n---\s*(?:\n|$)(.*)$", text, re.S)
    if not m:
        return {}, text.strip()
    return parse_yaml_like(m.group(1)), m.group(2).strip()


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
            return s[:115] + ("…" if len(s) > 115 else "")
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
        is_generic = stem.lower() in {"note", "index", "readme"}
        candidates: list[str] = [rel_no_ext, article.title, *article.aliases]
        if not is_generic:
            _, clean_stem = strip_num_prefix(stem)
            candidates.extend([stem, clean_stem])
        elif len(article.rel_parts) >= 2:
            parent_folder = article.rel_parts[-2]
            _, clean_parent = strip_num_prefix(parent_folder)
            candidates.extend([parent_folder, clean_parent, f"{ '/'.join(article.rel_parts[:-1]) }"])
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
        # Relative path resolution (both in content/ layout and original Obsidian vault layout)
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

    def resolve_asset(self, target: str, current_dir_rel: str) -> str | None:
        clean = unquote(target).strip().split("#")[0].lstrip("./")
        if not clean:
            return None
        stem_rel = posixpath.splitext(clean)[0]
        base_only = Path(clean).name
        webp_only = Path(clean).stem + ".webp"
        candidates = [clean, f"{stem_rel}.webp"]
        if current_dir_rel:
            norm_orig = posixpath.normpath(posixpath.join(current_dir_rel, clean)).lstrip("/")
            norm_webp = posixpath.splitext(norm_orig)[0] + ".webp"
            local_asset_orig = posixpath.normpath(posixpath.join(current_dir_rel, "assets", base_only)).lstrip("/")
            local_asset_webp = posixpath.normpath(posixpath.join(current_dir_rel, "assets", webp_only)).lstrip("/")
            candidates = [norm_orig, norm_webp, local_asset_orig, local_asset_webp, *candidates]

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

        # 1. Protect inline code `...`
        text = re.sub(
            r"`([^`\n]+)`",
            lambda m: stash(f"<code>{html.escape(m.group(1))}</code>"),
            text,
        )

        # 2. Protect inline math $...$
        text = re.sub(
            r"(?<!\\)(?<!\$)\$(?!\$)([^$\n]+?)(?<!\\)\$(?!\$)",
            lambda m: stash(f'<span class="math-inline">\\({html.escape(m.group(1))}\\)</span>'),
            text,
        )

        # 3. Allow safe Obsidian inline <br> and <strong>...</strong> inside table cells
        text = re.sub(r"<br\s*/?>", lambda _: stash("<br>"), text, flags=re.I)
        text = re.sub(
            r"<strong>([^<\n]+)</strong>",
            lambda m: stash(f"<strong>{html.escape(m.group(1))}</strong>"),
            text,
            flags=re.I,
        )

        # 4. Obsidian embeds ![[target|alt_or_width]]
        def replace_embed(m: re.Match[str]) -> str:
            inner = m.group(1).strip()
            parts = [p.strip() for p in inner.split("|", 1)]
            target = parts[0]
            opt = parts[1] if len(parts) > 1 else ""
            asset_url = self.vault.resolve_asset(target, self.dir_rel)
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
                    f'<a class="wikilink embed-link" href="{html.escape(href, quote=True)}">{html.escape(opt or linked.title)}</a>'
                )
            return stash(f'<span class="wikilink unresolved" title="本地附件或未发布草稿">{html.escape(opt or Path(target).name)}</span>')

        text = re.sub(r"!\[\[([^\]]+)\]\]", replace_embed, text)

        # 5. Obsidian wikilinks [[target#heading|alias]]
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
            return stash(f'<span class="wikilink unresolved" title="本地 Obsidian 笔记（未公开）">{html.escape(label)}</span>')

        text = re.sub(r"\[\[([^\]]+)\]\]", replace_wikilink, text)

        # 6. Standard Markdown images ![alt](url)
        def replace_img(m: re.Match[str]) -> str:
            alt = html.escape(m.group(1), quote=True)
            raw_url = m.group(2).strip()
            if not raw_url.startswith(("http://", "https://", "data:")):
                resolved = self.vault.resolve_asset(raw_url.lstrip("/"), self.dir_rel)
                if resolved:
                    raw_url = resolved
                else:
                    return stash(f'<span class="local-asset-tag">🖼 {alt or html.escape(Path(unquote(raw_url)).name)}</span>')
            return stash(f'<figure class="md-figure"><img src="{html.escape(raw_url, quote=True)}" alt="{alt}" loading="lazy"></figure>')

        text = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", replace_img, text)

        # 7. Standard Markdown links [label](url)
        def replace_link(m: re.Match[str]) -> str:
            label_html = html.escape(m.group(1))
            raw_url = m.group(2).strip()
            if raw_url.startswith("file://"):
                return stash(f'<span class="local-asset-tag" title="本地离线参考资料">📄 {label_html}</span>')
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
                return stash(f'<span class="wikilink unresolved" title="本地关联笔记">{label_html}</span>')
            if ext_low in LOCAL_DOC_EXTS:
                return stash(f'<span class="local-asset-tag" title="本地课件/附件 ({html.escape(Path(unq_path).name, quote=True)})">📎 {label_html}</span>')
            resolved_asset = self.vault.resolve_asset(unq_path, self.dir_rel)
            if resolved_asset:
                return stash(f'<a href="{html.escape(resolved_asset, quote=True)}" target="_blank">{label_html}</a>')
            return stash(f'<span class="local-asset-tag">{label_html}</span>')

        text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", replace_link, text)

        # 8. Escape remaining text safely
        escaped = html.escape(text)

        # 9. Emphasis, highlight, strike, inline tags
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
            raw = lines[i]
            line = raw.rstrip()
            stripped = line.strip()

            if not stripped:
                i += 1
                continue

            fence = re.match(r"^(`{3,}|~{3,})\s*([^\s`]*)", stripped)
            if fence:
                marker = fence.group(1)
                lang = fence.group(2).strip().lower()
                code_buf: list[str] = []
                i += 1
                while i < n and not lines[i].strip().startswith(marker):
                    code_buf.append(lines[i].rstrip("\r"))
                    i += 1
                i += 1
                raw_code = "\n".join(code_buf)
                if lang == "mermaid":
                    out.append(f'<div class="mermaid-card"><div class="mermaid">{html.escape(raw_code)}</div></div>')
                else:
                    disp_lang = html.escape(lang or "text")
                    lang_cls = f' class="language-{html.escape(lang)}"' if lang else ""
                    out.append(
                        f'<div class="code-block">'
                        f'<div class="code-bar"><span class="code-lang">{disp_lang}</span>'
                        f'<button type="button" class="copy-btn" aria-label="复制代码">复制</button></div>'
                        f'<pre><code{lang_cls}>{html.escape(raw_code)}</code></pre></div>'
                    )
                continue

            if stripped.startswith("$$"):
                if stripped.endswith("$$") and len(stripped) > 4:
                    formula = stripped[2:-2].strip()
                    out.append(f'<div class="math-block">\\[{html.escape(formula)}\\]</div>')
                    i += 1
                    continue
                math_buf: list[str] = []
                first_rest = stripped[2:].strip()
                if first_rest:
                    math_buf.append(first_rest)
                i += 1
                while i < n:
                    cur = lines[i].strip()
                    if cur.endswith("$$"):
                        before = cur[:-2].strip()
                        if before:
                            math_buf.append(before)
                        i += 1
                        break
                    math_buf.append(lines[i])
                    i += 1
                out.append(f'<div class="math-block">\\[{html.escape(chr(10).join(math_buf))}\\]</div>')
                continue

            h_match = re.match(r"^(#{1,5})\s+(.+)$", stripped)
            if h_match:
                level = min(4, len(h_match.group(1)))
                raw_title = re.sub(r"\s+#+\s*$", "", h_match.group(2).strip())
                clean_heading = re.sub(r"[`*_~\[\]]", "", raw_title)
                base_anchor = slugify(clean_heading)
                seen_anchors[base_anchor] += 1
                anchor = base_anchor if seen_anchors[base_anchor] == 1 else f"{base_anchor}-{seen_anchors[base_anchor]}"
                if level >= 2:
                    toc.append((level, clean_heading, anchor))
                plain_chunks.append(clean_heading)
                out.append(
                    f'<h{level} id="{anchor}">{self.inline(raw_title)}'
                    f'<a class="heading-anchor" href="#{anchor}" aria-label="章节链接">#</a></h{level}>'
                )
                i += 1
                continue

            if re.match(r"^[-*_]{3,}$", stripped):
                out.append("<hr>")
                i += 1
                continue

            if "|" in stripped and i + 1 < n and re.match(r"^\s*\|?[\s:-]+\|[\s|:-]*$", lines[i + 1].strip()):
                header_cells = self._split_table_row(stripped)
                align_cells = self._split_table_row(lines[i + 1].strip())
                aligns: list[str] = []
                for ac in align_cells:
                    ac = ac.strip()
                    if ac.startswith(":") and ac.endswith(":"):
                        aligns.append("center")
                    elif ac.endswith(":"):
                        aligns.append("right")
                    else:
                        aligns.append("left")
                i += 2
                body_rows: list[list[str]] = []
                while i < n and "|" in lines[i] and lines[i].strip():
                    body_rows.append(self._split_table_row(lines[i].strip()))
                    i += 1
                th_html = "".join(
                    f'<th style="text-align:{aligns[idx] if idx < len(aligns) else "left"}">{self.inline(cell)}</th>'
                    for idx, cell in enumerate(header_cells)
                )
                trs_html = []
                for r_cells in body_rows:
                    tds = "".join(
                        f'<td style="text-align:{aligns[idx] if idx < len(aligns) else "left"}">'
                        f'{self.inline(r_cells[idx] if idx < len(r_cells) else "")}</td>'
                        for idx in range(len(header_cells))
                    )
                    trs_html.append(f"<tr>{tds}</tr>")
                out.append(
                    f'<div class="table-wrap"><table><thead><tr>{th_html}</tr></thead>'
                    f'<tbody>{"".join(trs_html)}</tbody></table></div>'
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
                if (
                    not cs
                    or cs.startswith(("```", "~~~", "$$", "#", ">"))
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


def load_vault() -> tuple[list[Category], VaultIndex]:
    vault = VaultIndex()
    categories: list[Category] = []
    if not CONTENT_DIR.exists():
        return categories, vault

    # Index all media assets under content/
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

    palette = ["#0f766e", "#4f46e5", "#b45309", "#0284c7", "#be123c"]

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

        seen_urls: Counter[str] = Counter()

        for md_path in sorted(cat_dir.rglob("*.md")):
            if any(part.startswith((".", "_")) for part in md_path.relative_to(cat_dir).parts):
                continue
            raw_text = md_path.read_text(encoding="utf-8", errors="replace")
            front, body = split_front_matter(raw_text)
            if str(front.get("draft", "")).lower() == "true" or str(front.get("publish", "true")).lower() == "false":
                continue

            rel_to_cat = md_path.relative_to(cat_dir)
            rel_to_content = md_path.relative_to(CONTENT_DIR)
            sub_parts = rel_to_cat.parts[:-1]

            cur_folder = root_folder
            slug_segments = [cat_slug]
            section_names: list[str] = []
            for sp in sub_parts:
                if sp.lower() in {"assets", "attachments", "figures"}:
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
                        slug=slugify(sp_disp),
                    )
                cur_folder = cur_folder.subfolders[sp]
                slug_segments.append(cur_folder.slug)
                section_names.append(cur_folder.display_name)

            stem_num, stem_clean = strip_num_prefix(md_path.stem)
            is_generic_stem = md_path.stem.lower() in {"note", "index", "readme"}

            # Extract leading H1 if present so header & prose never duplicate H1
            leading_h1 = ""
            h1_match = re.match(r"^#\s+(.+?)\s*(?:\n+|$)(.*)$", body, re.S)
            if h1_match:
                leading_h1 = re.sub(r"[`*_~]", "", h1_match.group(1).strip())
                body = h1_match.group(2).strip()

            if front.get("title"):
                title = str(front["title"])
            elif leading_h1:
                title = leading_h1
            elif is_generic_stem and section_names:
                title = section_names[-1]
            else:
                title = stem_clean

            raw_slug_src = str(front.get("slug") or ("index-note" if is_generic_stem else stem_clean))
            art_slug = slugify(raw_slug_src)
            base_url_rel = "/".join([*slug_segments, art_slug])
            seen_urls[base_url_rel] += 1
            if seen_urls[base_url_rel] > 1:
                base_url_rel = f"{base_url_rel}-{seen_urls[base_url_rel]}"
            url_rel = base_url_rel + "/"

            raw_tags = front.get("tags") or []
            if isinstance(raw_tags, str):
                tags = [t.strip().lstrip("#") for t in re.split(r"[,，\s]+", raw_tags) if t.strip()]
            elif isinstance(raw_tags, list):
                tags = [str(t).strip().lstrip("#") for t in raw_tags if str(t).strip()]
            else:
                tags = []

            if front.get("topic") and str(front["topic"]) not in tags:
                tags.insert(0, str(front["topic"]))

            raw_aliases = front.get("aliases") or []
            aliases = [str(a).strip() for a in raw_aliases] if isinstance(raw_aliases, list) else ([str(raw_aliases)] if raw_aliases else [])

            mtime = datetime.fromtimestamp(md_path.stat().st_mtime).strftime("%Y-%m-%d")
            created = str(front.get("created") or front.get("date") or mtime)[:10]
            updated = str(front.get("updated") or front.get("lastmod") or mtime)[:10]
            summary = str(front.get("summary") or front.get("description") or extract_auto_summary(body))
            order = parse_int(front.get("order"), parse_int(front.get("lc_id"), stem_num if stem_num is not None else 500))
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
                tags=tags,
                aliases=aliases,
                props=extra_props,
                path=md_path,
                rel_parts=rel_to_content.parts,
                url_rel=url_rel,
                body=body,
                category=category,
                section_label=" / ".join(section_names) if section_names else cat_name,
                vault_dir_rel=orig_vault_dir,
                word_count=wc,
                reading_minutes=mins,
            )
            cur_folder.articles.append(article)
            category.articles.append(article)
            vault.register_article(article, extra_keys=v_keys)

        def sort_folder(node: FolderNode) -> None:
            node.articles.sort(key=lambda a: (a.order, a.title))
            sorted_subs = sorted(node.subfolders.items(), key=lambda kv: (kv[1].order, kv[1].display_name))
            node.subfolders = dict(sorted_subs)
            for child in node.subfolders.values():
                sort_folder(child)

        sort_folder(root_folder)
        category.articles.sort(key=lambda a: (a.order, a.title))
        categories.append(category)

    categories.sort(key=lambda c: (c.order, c.name))

    # Pass 2: Render Markdown, wire outgoing [[wikilinks]] & incoming Backlinks
    for article in vault.articles:
        renderer = MarkdownRenderer(vault, article)
        article.html, article.toc, article.plain_text = renderer.render(article.body)
        article.outgoing_ids = renderer.outgoing
        if not article.summary and article.plain_text:
            article.summary = article.plain_text[:115] + ("…" if len(article.plain_text) > 115 else "")

    for src in vault.articles:
        for dst_id in src.outgoing_ids:
            dst = vault.by_id.get(dst_id)
            if dst:
                dst.backlinks.append((src, src.summary))

    return categories, vault


def page_shell(
    *,
    title: str,
    description: str,
    body_html: str,
    categories: list[Category],
    active_cat_slug: str = "",
    page_id: str = "",
) -> str:
    root = BASE_URL
    desc_esc = html.escape(description or "xli — AI Agent Systems & Obsidian Digital Garden", quote=True)
    title_esc = html.escape(title)
    data_page = f' data-current-id="{html.escape(page_id, quote=True)}"' if page_id else ""

    nav_links = [
        f'<a href="{root}{cat.slug}/" class="{"is-active" if cat.slug == active_cat_slug else ""}">{html.escape(cat.name)}</a>'
        for cat in categories
    ]

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title_esc}</title>
  <meta name="description" content="{desc_esc}">
  <script>
    (function() {{
      var saved = localStorage.getItem("xl-theme");
      var dark = saved ? saved === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
      document.documentElement.setAttribute("data-theme", dark ? "dark" : "light");
    }})();
  </script>
  <link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Cdefs%3E%3ClinearGradient id='g' x1='0' y1='0' x2='1' y2='1'%3E%3Cstop offset='0%25' stop-color='%230f766e'/%3E%3Cstop offset='100%25' stop-color='%234f46e5'/%3E%3C/linearGradient%3E%3C/defs%3E%3Crect width='64' height='64' rx='14' fill='url(%23g)'/%3E%3Ctext x='50%25' y='54%25' text-anchor='middle' dominant-baseline='middle' fill='white' font-family='monospace' font-weight='700' font-size='26'%3Exli%3C/text%3E%3C/svg%3E">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Noto+Sans+SC:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
  <link rel="stylesheet" href="{root}static/css/style.css">
</head>
<body data-base="{root}"{data_page}>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="topbar-left">
        <button type="button" class="icon-btn mobile-tree-btn" id="mobileTreeBtn" aria-label="切换目录面板">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="3" x2="21" y1="6" y2="6"/><line x1="3" x2="15" y1="12" y2="12"/><line x1="3" x2="21" y1="18" y2="18"/></svg>
        </button>
        <a class="brand" href="{root}">
          <span class="brand-glyph">xli</span>
          <span class="brand-meta">
            <strong>xiaoli2002</strong>
            <small>Obsidian Garden · AI Systems</small>
          </span>
        </a>
      </div>

      <nav class="topnav" aria-label="四大知识板块">
        {''.join(nav_links)}
        <a href="{root}#graph-section">双链图谱</a>
        <a href="https://github.com/xiaoxiaoniu1" target="_blank" rel="noopener" class="ext-link">GitHub ↗</a>
      </nav>

      <div class="topbar-actions">
        <button type="button" class="search-trigger" id="searchTrigger" aria-label="打开全局搜索">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>
          <span>搜索全部笔记…</span>
          <kbd>⌘K</kbd>
        </button>
        <button type="button" class="icon-btn theme-btn" id="themeToggle" aria-label="切换深浅色主题" title="切换深浅色主题">
          <svg class="sun-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2m-7.07-17.07 1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>
          <svg class="moon-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></svg>
        </button>
      </div>
    </div>
  </header>

  <main class="main-container">
{body_html}
  </main>

  <footer class="site-footer">
    <div class="footer-inner">
      <div class="footer-brand">
        <strong>xiaoli2002 · Obsidian Digital Garden</strong>
        <span>四大板块：课程与学习笔记 · 项目笔记 · 论文阅读 · 算法与题解</span>
      </div>
      <div class="footer-links">
        <a href="https://github.com/xiaoxiaoniu1" target="_blank" rel="noopener">GitHub @xiaoxiaoniu1</a>
        <span>·</span>
        <a href="https://github.com/xiaoxiaoniu1/opsguard-agent" target="_blank" rel="noopener">OpsGuard-Agent</a>
        <span>·</span>
        <a href="https://github.com/xiaoxiaoniu1/OmniDesk" target="_blank" rel="noopener">OmniDesk</a>
        <span>·</span>
        <a href="https://github.com/xiaoxiaoniu1/PulseFeed" target="_blank" rel="noopener">PulseFeed</a>
      </div>
    </div>
  </footer>

  <!-- Cmd+K Command Palette Modal -->
  <div class="search-modal" id="searchModal" hidden aria-hidden="true">
    <div class="search-backdrop" data-close-search></div>
    <div class="search-dialog" role="dialog" aria-modal="true" aria-label="全局笔记搜索">
      <div class="search-input-row">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>
        <input type="search" id="searchInput" placeholder="搜索课程、项目、论文或算法（如 CS336 / CMU / OpsGuard / 滑动窗口）…" autocomplete="off" spellcheck="false">
        <kbd data-close-search>ESC</kbd>
      </div>
      <div class="search-results" id="searchResults"></div>
      <div class="search-footer">
        <span><kbd>↑</kbd><kbd>↓</kbd> 选择</span>
        <span><kbd>↵</kbd> 跳转</span>
        <span><kbd>ESC</kbd> 关闭</span>
      </div>
    </div>
  </div>

  <!-- Image Lightbox -->
  <div class="lightbox" id="lightbox" hidden>
    <img id="lightboxImg" alt="">
  </div>

  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/gh/highlightjs/cdn-release@11.10.0/build/highlight.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js"></script>
  <script defer src="{root}static/js/main.js"></script>
</body>
</html>
"""


def render_tree_sidebar(categories: list[Category], current_article: Article | None = None, current_cat: Category | None = None) -> str:
    cur_id = current_article.id if current_article else ""
    active_cat_slug = (current_article.category.slug if current_article else (current_cat.slug if current_cat else ""))

    def folder_contains_active(node: FolderNode) -> bool:
        if any(a.id == cur_id for a in node.articles):
            return True
        return any(folder_contains_active(sf) for sf in node.subfolders.values())

    def render_folder(node: FolderNode) -> str:
        items: list[str] = []
        for sub in node.subfolders.values():
            if sub.total_count == 0:
                continue
            is_open = " open" if folder_contains_active(sub) else ""
            items.append(
                f'<details class="tree-folder"{is_open}>'
                f'<summary><span class="tree-icon">{SVG_ICONS["folder"]}</span>'
                f'<span class="tree-label">{html.escape(sub.display_name)}</span>'
                f'<span class="tree-badge">{sub.total_count}</span></summary>'
                f'<div class="tree-children">{render_folder(sub)}</div></details>'
            )
        for art in node.articles:
            active_cls = " is-current" if art.id == cur_id else ""
            items.append(
                f'<a class="tree-note{active_cls}" href="{BASE_URL}{art.url_rel}">'
                f'<span class="tree-icon">{SVG_ICONS["file"]}</span>'
                f'<span>{html.escape(art.title)}</span></a>'
            )
        return "".join(items)

    cat_blocks: list[str] = []
    for cat in categories:
        open_attr = " open" if cat.slug == active_cat_slug else ""
        cat_blocks.append(
            f'<details class="tree-cat"{open_attr} style="--cat-color:{html.escape(cat.color)}">'
            f'<summary><span class="cat-dot"></span>'
            f'<span class="tree-cat-name">{html.escape(cat.name)}</span>'
            f'<span class="tree-badge">{cat.article_count}</span></summary>'
            f'<div class="tree-children">{render_folder(cat.root_folder)}</div>'
            f'</details>'
        )

    return (
        f'<aside class="vault-sidebar" id="vaultSidebar" aria-label="Obsidian 知识库目录">'
        f'<div class="sidebar-head">'
        f'<span class="sidebar-title">OBSIDIAN VAULT</span>'
        f'<a href="{BASE_URL}" class="sidebar-home">总览</a>'
        f'</div>'
        f'<div class="tree-filter-wrap">'
        f'<input type="search" id="treeFilter" placeholder="过滤目录树…" autocomplete="off">'
        f'</div>'
        f'<div class="vault-tree" id="vaultTree">{"".join(cat_blocks)}</div>'
        f'</aside>'
    )


def render_home(categories: list[Category], vault: VaultIndex) -> str:
    articles = sorted(
        vault.articles,
        key=lambda a: (len(a.outgoing_ids) + len(a.backlinks), a.updated or a.created or "0000-00-00"),
        reverse=True,
    )
    total_links = sum(len(a.outgoing_ids) for a in vault.articles)
    total_words = sum(a.word_count for a in vault.articles)
    words_display = f"{total_words / 10000:.1f}w" if total_words >= 10000 else str(total_words)

    domain_cards: list[str] = []
    for cat in categories:
        sub_pills = [
            f'<span class="sub-pill">{html.escape(sf.display_name)} <em>{sf.total_count}</em></span>'
            for sf in list(cat.root_folder.subfolders.values())[:6]
            if sf.total_count > 0
        ]
        featured = sorted(
            cat.articles,
            key=lambda a: (len(a.outgoing_ids) + len(a.backlinks), a.word_count),
            reverse=True,
        )[:4]
        preview_links = [
            f'<a href="{BASE_URL}{a.url_rel}" class="card-note-link">'
            f'<span>{html.escape(a.title)}</span><span class="arrow">→</span></a>'
            for a in featured
        ]
        domain_cards.append(
            f'<article class="domain-card" style="--accent:{html.escape(cat.color)}">'
            f'<div class="domain-card-top">'
            f'<div class="domain-icon">{get_icon_svg(cat.icon)}</div>'
            f'<span class="domain-count">{cat.article_count} 篇笔记</span>'
            f'</div>'
            f'<h3><a href="{BASE_URL}{cat.slug}/">{html.escape(cat.name)}</a></h3>'
            f'<p>{html.escape(cat.description)}</p>'
            f'<div class="sub-pills">{"".join(sub_pills)}</div>'
            f'<div class="card-note-list">{"".join(preview_links)}</div>'
            f'<a class="domain-enter" href="{BASE_URL}{cat.slug}/">查看全部 {cat.article_count} 篇 →</a>'
            f'</article>'
        )

    cat_filter_btns = [
        f'<button type="button" class="tag-chip is-active" data-filter-cat="all">全部 <em>{len(vault.articles)}</em></button>'
    ]
    for cat in categories:
        cat_filter_btns.append(
            f'<button type="button" class="tag-chip" data-filter-cat="{html.escape(cat.slug, quote=True)}">'
            f'{html.escape(cat.name)} <em>{cat.article_count}</em></button>'
        )

    feed_cards: list[str] = []
    for art in articles:
        tag_spans = "".join(f'<span class="mini-tag">#{html.escape(t)}</span>' for t in art.tags[:3])
        links_cnt = len(art.outgoing_ids) + len(art.backlinks)
        feed_cards.append(
            f'<a class="note-row" href="{BASE_URL}{art.url_rel}" data-cat="{html.escape(art.category.slug, quote=True)}" style="--accent:{html.escape(art.category.color)}">'
            f'<div class="note-row-main">'
            f'<div class="note-row-meta">'
            f'<span class="cat-badge">{html.escape(art.category.name)}</span>'
            f'<span class="sec-path">{html.escape(art.section_label)}</span>'
            f'<span class="read-est">{art.reading_minutes} min</span>'
            f'</div>'
            f'<h4>{html.escape(art.title)}</h4>'
            f'<p>{html.escape(art.summary)}</p>'
            f'{f"<div class=note-row-tags>{tag_spans}</div>" if tag_spans else ""}'
            f'</div>'
            f'<div class="note-row-right">'
            f'<time>{html.escape(art.updated)}</time>'
            f'{f"<span class=backlink-pill>{links_cnt} 双链</span>" if links_cnt else ""}'
            f'</div>'
            f'</a>'
        )

    body = f"""
    <section class="hero-grid">
      <div class="hero-intro">
        <div class="status-pill">
          <span class="pulse-dot"></span>
          <span>OBSIDIAN VAULT SYNCED · {len(vault.articles)} NOTES · {datetime.now().strftime("%Y-%m-%d")}</span>
        </div>
        <h1>Obsidian Technical Garden on <span class="gradient-text">AI Agents, Courses, Papers</span> &amp; Algorithms</h1>
        <p class="hero-lead">
          与本地 <strong>Obsidian</strong> 实时同步的个人知识库，划分为 <strong>课程与学习笔记</strong>（CS329Z / CMU 11-768 / CS336 / 深度学习 / 系统基础）、<strong>项目笔记</strong>（OpsGuard / OmniDesk / PulseFeed / 赛事）、<strong>论文阅读</strong> 与 <strong>算法题解</strong> 四大独立分区。
        </p>
        <div class="hero-cta">
          <a class="btn btn-primary" href="#domains">进入四大分区</a>
          <button type="button" class="btn btn-ghost" data-open-search>
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>
            <span>全局检索 {len(vault.articles)} 篇笔记</span>
            <kbd>⌘K</kbd>
          </button>
        </div>

        <div class="metrics-bar" aria-label="知识库统计">
          <div class="metric-cell"><strong>{len(vault.articles)}</strong><span>同步公开笔记</span></div>
          <div class="metric-cell"><strong>{words_display}</strong><span>累计字数规模</span></div>
          <div class="metric-cell"><strong>{total_links}</strong><span>双向知识链接</span></div>
          <div class="metric-cell"><strong>4</strong><span>独立核心板块</span></div>
        </div>
      </div>

      <div class="hero-graph-card" id="graph-section">
        <div class="graph-card-bar">
          <span class="graph-title">
            <span class="graph-dot"></span>
            Obsidian Vault Constellation
          </span>
          <span class="graph-hint">滚轮缩放 · 悬停高亮双链 · 点击跳转</span>
        </div>
        <div class="graph-canvas-wrap">
          <canvas id="globalGraphCanvas" aria-label="双链知识关系星图"></canvas>
        </div>
      </div>
    </section>

    <section class="home-section" id="domains">
      <div class="section-header">
        <div>
          <span class="section-kicker">FOUR PILLARS</span>
          <h2>四大知识分区</h2>
        </div>
        <p>课程学习、项目实战、论文精读与算法训练彼此独立建档，又通过 Obsidian 双链相互贯通。</p>
      </div>
      <div class="domain-grid">
        {''.join(domain_cards)}
      </div>
    </section>

    <section class="home-section" id="recent-notes">
      <div class="section-header">
        <div>
          <span class="section-kicker">NOTE INDEX</span>
          <h2>按板块浏览精选笔记</h2>
        </div>
      </div>
      <div class="tag-bar" role="tablist" aria-label="按板块筛选">
        {''.join(cat_filter_btns)}
      </div>
      <div class="notes-feed" id="notesFeed">
        {''.join(feed_cards)}
      </div>
      <div class="feed-more-wrap">
        <button type="button" class="btn btn-ghost" id="loadMoreBtn">展开更多笔记</button>
      </div>
    </section>
    """
    return page_shell(
        title="xiaoli2002 · Obsidian 技术数字花园",
        description="xli 的 Obsidian 技术知识库：课程与学习笔记、项目笔记、论文阅读、算法题解",
        body_html=body,
        categories=categories,
    )


def render_category_page(category: Category, categories: list[Category]) -> str:
    sidebar = render_tree_sidebar(categories, current_cat=category)

    def render_section_cards(node: FolderNode, prefix: str = "") -> str:
        blocks: list[str] = []
        if node.articles:
            heading = prefix or category.name
            rows = []
            for art in node.articles:
                tags_html = "".join(f'<span class="mini-tag">#{html.escape(t)}</span>' for t in art.tags[:3])
                diff_badge = ""
                if art.props.get("difficulty"):
                    d_low = art.props["difficulty"].lower()
                    diff_badge = f'<span class="diff-badge is-{html.escape(d_low)}">{html.escape(art.props["difficulty"])}</span>'
                rows.append(
                    f'<a class="note-row" href="{BASE_URL}{art.url_rel}" style="--accent:{html.escape(category.color)}">'
                    f'<div class="note-row-main">'
                    f'<div class="note-row-meta">{diff_badge}<span class="read-est">{art.reading_minutes} min read</span>'
                    f'<span>· {art.word_count} 字</span></div>'
                    f'<h4>{html.escape(art.title)}</h4>'
                    f'<p>{html.escape(art.summary)}</p>'
                    f'{f"<div class=note-row-tags>{tags_html}</div>" if tags_html else ""}'
                    f'</div>'
                    f'<div class="note-row-right"><time>{html.escape(art.updated)}</time></div>'
                    f'</a>'
                )
            blocks.append(
                f'<section class="cat-group">'
                f'<h2 class="cat-group-title">{html.escape(heading)} <span>{len(node.articles)}</span></h2>'
                f'<div class="notes-feed">{"".join(rows)}</div></section>'
            )
        for sub in node.subfolders.values():
            next_prefix = f"{prefix} / {sub.display_name}" if prefix else sub.display_name
            blocks.append(render_section_cards(sub, next_prefix))
        return "".join(blocks)

    body = f"""
    <div class="workspace-grid is-two-col">
      {sidebar}
      <div class="content-column">
        <nav class="breadcrumbs" aria-label="面包屑">
          <a href="{BASE_URL}">首页</a><span>/</span><span>{html.escape(category.name)}</span>
        </nav>
        <header class="cat-banner" style="--accent:{html.escape(category.color)}">
          <div class="domain-icon is-lg">{get_icon_svg(category.icon)}</div>
          <div>
            <span class="section-kicker">SECTION · {category.article_count} NOTES</span>
            <h1>{html.escape(category.name)}</h1>
            <p>{html.escape(category.description)}</p>
          </div>
        </header>
        {render_section_cards(category.root_folder)}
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


def render_article_page(article: Article, categories: list[Category]) -> str:
    sidebar = render_tree_sidebar(categories, current_article=article)
    cat = article.category

    toc_links = [
        f'<a class="toc-link level-{lvl}" href="#{anchor}">{html.escape(title)}</a>'
        for lvl, title, anchor in article.toc
    ]

    tag_pills = "".join(
        f'<span class="prop-tag">#{html.escape(t)}</span>'
        for t in article.tags
    )

    prop_badges = []
    if article.props.get("lc_id"):
        prop_badges.append(f'<span class="prop-kv"><em>LC</em> #{html.escape(article.props["lc_id"])}</span>')
    if article.props.get("difficulty"):
        d = article.props["difficulty"]
        prop_badges.append(f'<span class="diff-badge is-{html.escape(d.lower())}">{html.escape(d)}</span>')
    if article.props.get("arxiv_id"):
        aid = article.props["arxiv_id"]
        prop_badges.append(f'<a class="prop-kv" href="https://arxiv.org/abs/{html.escape(aid, quote=True)}" target="_blank" rel="noopener">arXiv:{html.escape(aid)} ↗</a>')
    if article.props.get("url") and article.props["url"].startswith(("http://", "https://")):
        prop_badges.append(f'<a class="prop-kv" href="{html.escape(article.props["url"], quote=True)}" target="_blank" rel="noopener">原题 / 原文 ↗</a>')
    if article.props.get("repo") and article.props["repo"].startswith(("http://", "https://")):
        prop_badges.append(f'<a class="prop-kv" href="{html.escape(article.props["repo"], quote=True)}" target="_blank" rel="noopener">GitHub 仓库 ↗</a>')

    if article.backlinks:
        bl_items = [
            f'<a class="backlink-card" href="{BASE_URL}{src.url_rel}">'
            f'<strong>{html.escape(src.title)}</strong>'
            f'<span>{html.escape(src.category.name)} · {html.escape(snippet[:68])}</span></a>'
            for src, snippet in article.backlinks[:12]
        ]
        backlinks_html = (
            f'<div class="context-box">'
            f'<div class="context-title">反向链接 ({len(article.backlinks)})</div>'
            f'<div class="backlink-list">{"".join(bl_items)}</div></div>'
        )
    else:
        backlinks_html = (
            '<div class="context-box">'
            '<div class="context-title">反向链接 (0)</div>'
            '<p class="context-empty">暂无其他笔记引用本篇。</p></div>'
        )

    siblings = cat.articles
    idx = next((i for i, a in enumerate(siblings) if a.id == article.id), -1)
    prev_art = siblings[idx - 1] if idx > 0 else None
    next_art = siblings[idx + 1] if 0 <= idx < len(siblings) - 1 else None
    pager_parts = []
    if prev_art:
        pager_parts.append(
            f'<a class="pager-card prev" href="{BASE_URL}{prev_art.url_rel}">'
            f'<small>← 上一篇</small><strong>{html.escape(prev_art.title)}</strong></a>'
        )
    else:
        pager_parts.append("<div></div>")
    if next_art:
        pager_parts.append(
            f'<a class="pager-card next" href="{BASE_URL}{next_art.url_rel}">'
            f'<small>下一篇 →</small><strong>{html.escape(next_art.title)}</strong></a>'
        )

    body = f"""
    <div class="workspace-grid">
      {sidebar}

      <article class="note-article">
        <nav class="breadcrumbs" aria-label="面包屑">
          <a href="{BASE_URL}">首页</a>
          <span>/</span>
          <a href="{BASE_URL}{cat.slug}/">{html.escape(cat.name)}</a>
          {f'<span>/</span><span>{html.escape(article.section_label)}</span>' if article.section_label != cat.name else ''}
        </nav>

        <header class="note-header" style="--accent:{html.escape(cat.color)}">
          <h1>{html.escape(article.title)}</h1>
          {f'<p class="note-summary">{html.escape(article.summary)}</p>' if article.summary else ''}
          <div class="note-properties">
            <span class="prop-item">更新于 {html.escape(article.updated)}</span>
            <span class="prop-sep">·</span>
            <span class="prop-item">{article.word_count} 字 / 约 {article.reading_minutes} 分钟</span>
            {''.join(prop_badges)}
          </div>
          {f'<div class="note-tags">{tag_pills}</div>' if tag_pills else ''}
        </header>

        <div class="prose" id="noteProse">
{article.html}
        </div>

        <nav class="note-pager" aria-label="上下篇导航">
          {''.join(pager_parts)}
        </nav>
      </article>

      <aside class="context-sidebar" aria-label="局部图谱与目录">
        <div class="context-box">
          <div class="context-title">局部关系图谱</div>
          <div class="local-graph-wrap">
            <canvas id="localGraphCanvas" height="190"></canvas>
          </div>
        </div>

        <div class="context-box">
          <div class="context-title">本页目录</div>
          <nav class="toc-nav" id="tocNav">
            {''.join(toc_links) if toc_links else '<span class="context-empty">本篇无二级标题</span>'}
          </nav>
        </div>

        {backlinks_html}
      </aside>
    </div>
    """
    return page_shell(
        title=f"{article.title} · xiaoli2002",
        description=article.summary,
        body_html=body,
        categories=categories,
        active_cat_slug=cat.slug,
        page_id=article.id,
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
            "text": a.plain_text[:720],
            "updated": a.updated,
        }
        for a in vault.articles
    ]
    write_text(OUTPUT_DIR / "search-index.json", json.dumps(search_records, ensure_ascii=False))

    edges: list[dict[str, str]] = []
    seen_edges: set[tuple[str, str]] = set()
    for a in vault.articles:
        for dst_id in a.outgoing_ids:
            if dst_id in vault.by_id:
                pair = (min(a.id, dst_id), max(a.id, dst_id))
                if pair not in seen_edges:
                    seen_edges.add(pair)
                    edges.append({"source": a.id, "target": dst_id, "kind": "wikilink"})

    cat_hubs: list[dict[str, Any]] = []
    for cat in categories:
        hub_id = f"__cat__/{cat.slug}"
        cat_hubs.append({
            "id": hub_id,
            "label": cat.name,
            "url": f"{BASE_URL}{cat.slug}/",
            "color": cat.color,
            "kind": "hub",
            "degree": len(cat.articles),
        })
        for a in cat.articles:
            edges.append({"source": hub_id, "target": a.id, "kind": "domain"})

    nodes = [
        *cat_hubs,
        *[
            {
                "id": a.id,
                "label": a.title,
                "category": a.category.name,
                "url": f"{BASE_URL}{a.url_rel}",
                "color": a.category.color,
                "kind": "note",
                "degree": len(a.outgoing_ids) + len(a.backlinks),
            }
            for a in vault.articles
        ],
    ]
    write_text(OUTPUT_DIR / "graph-data.json", json.dumps({"nodes": nodes, "edges": edges}, ensure_ascii=False))

    write_text(OUTPUT_DIR / "index.html", render_home(categories, vault))
    write_text(
        OUTPUT_DIR / "404.html",
        page_shell(
            title="404 · 未找到该笔记",
            description="页面不存在",
            body_html=(
                '<div class="empty-state"><h1>404</h1>'
                '<p>未找到对应的公开笔记（可能是本地 Obsidian 中尚未同步发布的草稿）。</p>'
                f'<a class="btn btn-primary" href="{BASE_URL}">返回知识库首页</a></div>'
            ),
            categories=categories,
        ),
    )

    for cat in categories:
        write_text(OUTPUT_DIR / cat.slug / "index.html", render_category_page(cat, categories))
        for art in cat.articles:
            write_text(OUTPUT_DIR / art.url_rel.strip("/") / "index.html", render_article_page(art, categories))

    (OUTPUT_DIR / ".nojekyll").touch()
    print(
        f"Built {len(categories)} sections, {len(vault.articles)} notes, "
        f"{len(seen_edges)} wikilink edges into {OUTPUT_DIR}/ (base={BASE_URL})"
    )


if __name__ == "__main__":
    cli_base = sys.argv[1] if len(sys.argv) > 1 else None
    build(cli_base)
