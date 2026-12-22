#!/usr/bin/env python3
"""
Sync selected notes & referenced attachments from a local Obsidian vault
into xiaoli2002/content/ safely (excluding private job-application / raw archives).

Examples:
  # 1. Inspect top folders in your local Obsidian vault
  python3 sync_obsidian.py --list

  # 2. Preview syncing only notes marked `publish: true` in Obsidian frontmatter
  python3 sync_obsidian.py --only-published --dry-run

  # 3. Sync a specific Obsidian subfolder into a target website domain & rebuild
  python3 sync_obsidian.py --select "02-项目实战笔记/OpsGuard-Agent" --to "01-Agent与Harness工程/OpsGuard" --build
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

from build import ASSET_EXTS, CONTENT_DIR, build, split_front_matter

DEFAULT_VAULT = Path("/Users/xx/学习内容/学习资料")
BLOCKED_PATTERNS = (
    "99-资料归档",
    "_归档",
    "04-投递准备",
    ".obsidian",
    ".trash",
    ".git",
)

WIKI_EMBED_RE = re.compile(r"!\[\[([^\]|]+)(?:\|[^\]]*)?\]\]")
MD_IMG_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")


def is_blocked(rel: Path) -> bool:
    s = rel.as_posix()
    return any(part.startswith(".") or any(tok in part for tok in BLOCKED_PATTERNS) for part in rel.parts) or any(
        tok in s for tok in BLOCKED_PATTERNS
    )


def index_vault_assets(vault: Path) -> dict[str, Path]:
    by_name: dict[str, Path] = {}
    for p in vault.rglob("*"):
        if p.is_file() and p.suffix.lower() in ASSET_EXTS and not is_blocked(p.relative_to(vault)):
            by_name.setdefault(p.name.casefold(), p)
    return by_name


def referenced_assets(md_path: Path, body: str, vault: Path, asset_map: dict[str, Path]) -> list[Path]:
    found: list[Path] = []
    candidates = [*WIKI_EMBED_RE.findall(body), *MD_IMG_RE.findall(body)]
    for raw in candidates:
        target = raw.strip()
        if target.startswith(("http://", "https://", "/")):
            continue
        local = (md_path.parent / target).resolve()
        if local.is_file() and local.is_relative_to(vault.resolve()) and local.suffix.lower() in ASSET_EXTS:
            found.append(local)
            continue
        by_base = asset_map.get(Path(target).name.casefold())
        if by_base and by_base.is_file():
            found.append(by_base)
    return found


def list_vault(vault: Path) -> None:
    print(f"Obsidian Vault: {vault}\n")
    for top in sorted(p for p in vault.iterdir() if p.is_dir() and not is_blocked(p.relative_to(vault))):
        notes = [m for m in top.rglob("*.md") if not is_blocked(m.relative_to(vault))]
        print(f"  {top.name}/  ({len(notes)} notes)")
        for sub in sorted(s for s in top.iterdir() if s.is_dir() and not is_blocked(s.relative_to(vault))):
            sub_notes = [m for m in sub.rglob("*.md") if not is_blocked(m.relative_to(vault))]
            print(f"    └─ {sub.name}/  ({len(sub_notes)} notes)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vault", type=Path, default=DEFAULT_VAULT, help="Local Obsidian vault root")
    parser.add_argument("--list", action="store_true", help="List available Obsidian folders and note counts")
    parser.add_argument("--select", nargs="+", help="Relative folder(s) or .md file(s) inside vault to sync")
    parser.add_argument("--to", default="", help="Target subdirectory under content/ (default preserves relative path)")
    parser.add_argument("--only-published", action="store_true", help="Only sync notes with `publish: true` in YAML frontmatter")
    parser.add_argument("--dry-run", action="store_true", help="Preview files without writing")
    parser.add_argument("--build", action="store_true", help="Run build.py after syncing")
    args = parser.parse_args()

    vault = args.vault.expanduser().resolve()
    if not vault.is_dir():
        raise SystemExit(f"Vault directory not found: {vault}")

    if args.list:
        list_vault(vault)
        return

    if not args.select and not args.only_published:
        parser.print_help()
        return

    sources: list[tuple[Path, Path]] = []
    if args.select:
        for item in args.select:
            src = (vault / item).resolve()
            if not src.exists() or not src.is_relative_to(vault):
                raise SystemExit(f"Invalid selection inside vault: {item}")
            if src.is_file() and src.suffix.lower() == ".md":
                rel = Path(src.name) if args.to else src.relative_to(vault)
                sources.append((src, Path(args.to) / rel if args.to else rel))
            elif src.is_dir():
                for md in sorted(src.rglob("*.md")):
                    if is_blocked(md.relative_to(vault)):
                        continue
                    rel = md.relative_to(src) if args.to else md.relative_to(vault)
                    sources.append((md, Path(args.to) / rel if args.to else rel))
    else:
        for md in sorted(vault.rglob("*.md")):
            rel = md.relative_to(vault)
            if not is_blocked(rel):
                sources.append((md, Path(args.to) / rel if args.to else rel))

    asset_map = index_vault_assets(vault)
    synced_notes = 0
    synced_assets = 0

    for src_md, dst_rel in sources:
        text = src_md.read_text(encoding="utf-8", errors="replace")
        front, body = split_front_matter(text)
        if args.only_published and str(front.get("publish", "")).lower() != "true":
            continue
        if str(front.get("publish", "true")).lower() == "false":
            continue

        dst_md = CONTENT_DIR / dst_rel
        assets = referenced_assets(src_md, body, vault, asset_map)
        print(f"{'[DRY-RUN]' if args.dry_run else '[SYNC]'} {src_md.relative_to(vault)} -> content/{dst_rel.as_posix()}")
        synced_notes += 1

        if not args.dry_run:
            dst_md.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_md, dst_md)

        for asset in assets:
            dst_asset = dst_md.parent / "assets" / asset.name
            print(f"   + asset: {asset.name} -> content/{dst_asset.relative_to(CONTENT_DIR).as_posix()}")
            synced_assets += 1
            if not args.dry_run:
                dst_asset.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(asset, dst_asset)

    print(f"\nDone: {synced_notes} notes, {synced_assets} attachments.")
    if args.build and not args.dry_run:
        build()


if __name__ == "__main__":
    main()
