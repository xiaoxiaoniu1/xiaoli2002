"""Offline checks for one paper article, with optional primary PDF page bounds."""
import argparse
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote, urlsplit

LINK = re.compile(r'(!?)\[(?:[^\[\]]|\[[^\[\]]*\])*\]\(\s*(<[^>]+>|(?:[^()\n]|\([^()\n]*\))*)\)')
ARXIV = re.compile(r'https?://arxiv\.org/pdf/(\d+\.\d+)(v\d+)?(?:\.pdf)?$')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("note", type=Path)
    parser.add_argument("--source", help="primary PDF URL or relative path, without fragment")
    parser.add_argument("--pages", type=int, help="physical page count of --source")
    args = parser.parse_args()
    if args.pages is not None and (args.pages < 1 or not args.source):
        parser.error("--pages 需要正整数和对应的 --source")
    source = unquote(args.source or "")
    arxiv = ARXIV.fullmatch(source)
    local = Path(source) if source and not urlsplit(source).scheme else None
    errors, images, pages = [], set(), set()
    found, fence, math = False, "", 0
    for i, line in enumerate(args.note.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.lstrip(" >\t").rstrip()
        if fence:
            if re.fullmatch(fence[0] + "{%d,}" % len(fence), line):
                fence = ""
            continue
        marker = re.match(r"`{3,}|~{3,}", line)
        if marker:
            fence = marker[0]
            continue
        line = re.sub(r"(`+).+?\1", "", line)
        parts = re.split(r"(?<!\\)\$\$", line)
        line = " ".join(parts[bool(math)::2])
        if len(parts) % 2 == 0:
            math = 0 if math else i
        line = re.sub(r"(?<!\\)\$[^$\n]+(?<!\\)\$", "", line)
        links = LINK.findall(line)
        links += [("!", name.split("|")[0]) for name in re.findall(r"!\[\[([^\]]+)\]\]", line)]
        for embed, raw in links:
            target = re.sub(r"""\s+(?:"[^"]*"|'[^']*')$""", "", raw.strip()).strip("<>")
            if embed and not target:
                errors.append(f"L{i} 附件路径为空")
                continue
            url = urlsplit(target)
            base = unquote(target.partition("#")[0])
            other = ARXIV.fullmatch(base)
            if arxiv and other and arxiv[1] == other[1] and arxiv[2] != other[2]:
                errors.append(f"L{i} 同一 arXiv 论文的版本不一致 {target}")
            same_paper = arxiv and other and arxiv.groups() == other.groups()
            if source and (base == source or same_paper or (local and Path(base) == local)):
                found = True
                if url.fragment.startswith("page="):
                    page = url.fragment[5:].split("&")[0]
                    if not page.isdecimal() or int(page) < 1 or (args.pages and int(page) > args.pages):
                        errors.append(f"L{i} 页码越界或格式错误 {target}")
                    else:
                        pages.add(int(page))
            if url.scheme in ("http", "https", "mailto") or not url.path:
                continue
            name = unquote(url.path)
            if url.scheme or url.netloc or Path(name).is_absolute() or name.startswith("~/"):
                errors.append(f"L{i} 请核对非相对链接 {target}")
                continue
            path = args.note.parent / name
            if not path.is_file() or not path.stat().st_size:
                errors.append(f"L{i} 附件不存在或为空 {name}")
                continue
            if embed and path.suffix.lower() != ".pdf":
                images.add(path)
                if path.suffix.lower() == ".svg":
                    try:
                        if ET.parse(path).getroot().tag.split("}")[-1] != "svg":
                            errors.append(f"L{i} 根元素不是 SVG {name}")
                    except ET.ParseError as exc:
                        errors.append(f"L{i} SVG 损坏 {name} {exc}")
    if fence:
        errors.append("代码围栏未闭合")
    if math:
        errors.append(f"L{math} 显示公式未闭合")
    if source and not found:
        errors.append(f"缺少指定原文链接 {source}")
    for error in errors:
        print("ERROR", error)
    print(f"本地图片 {len(images)}，主来源页码 {sorted(pages)}，错误 {len(errors)}")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
