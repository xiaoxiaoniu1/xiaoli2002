"""Build the search service's section index from published article HTML."""

import re
from html.parser import HTMLParser


LOCAL_PATH = re.compile(r"""(?:file://|/Users/|/data/home/|[a-zA-Z]:\\Users\\)[^\s，。、；<>"'）)]+""")
HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
VOID = {"br", "hr", "img", "input", "wbr"}


class ArticleText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.sections = []
        self.parts = []
        self.heading = self.anchor = ""
        self.skipped = 0

    def take_text(self):
        text = LOCAL_PATH.sub("", "".join(self.parts))
        self.parts.clear()
        return " ".join(text.split())

    def end_section(self):
        text = self.take_text()
        if text or self.heading:
            self.sections.append(dict(heading=self.heading, anchor=self.anchor, text=text))

    def handle_starttag(self, tag, attrs):
        if tag in VOID:
            if not self.skipped:
                self.parts.append(" ")
            return
        attr = dict(attrs)
        if (self.skipped or tag in {"script", "style", "nav", "aside", "button", "svg", "template"}
                or "hidden" in attr or attr.get("aria-hidden") == "true"
                or attr.get("class") in {"heading-anchor", "code-bar", "local-asset-tag", "wikilink is-muted"}):
            self.skipped += 1
        elif tag in HEADINGS:
            self.end_section()
            self.anchor = attr.get("id", "")
        elif tag in {"p", "pre", "div", "td", "th", "li", "summary", "blockquote"}:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        if self.skipped:
            self.skipped -= 1
        elif tag in HEADINGS:
            self.heading = self.take_text()

    def handle_data(self, data):
        if not self.skipped:
            self.parts.append(data)


def full_records(articles, tool_entries, base_url):
    records = []
    for article in articles:
        parser = ArticleText()
        parser.feed(article.html)
        parser.close()
        parser.end_section()
        records.append(dict(
            title=article.title, category=article.category.name, section=article.section_label,
            url=base_url + article.url_rel, summary=LOCAL_PATH.sub("", article.summary),
            sections=parser.sections,
        ))
    for tool in tool_entries:
        records.append(dict(
            title=tool["title"], category=tool["category"], section=tool["section"],
            url=tool["url"], summary=tool["summary"],
            sections=[dict(heading="", anchor="", text=tool["text"])],
        ))
    return records
