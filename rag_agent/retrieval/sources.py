"""Turn each supported knowledge source type into citable Markdown text.

Structured sources become Markdown with one heading per entry. Each fact sits in
a sentence that names its subject, so a quoted line can stand alone as a citation.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

MAX_ENTRIES = 2000
MAX_FIELD_CHARS = 5000
MAX_RECORD_FIELDS = 30
# Matches library.MAX_TEXT_CHARS. Checked while rendering, because a records file can
# repeat a long key in every field and render far more text than it contains.
MAX_RENDERED_CHARS = 200_000
# Record fields that hold credentials are never rendered, so they are never indexed or quoted.
SECRET_FIELD = re.compile(
    r"\b(?:pass(?:word|code|phrase)|passwd|pin|api ?key|access ?key|secret|token|credentials?|private ?key"
    r"|auth(?:orization)?)\b", re.I)
JSON_TYPES = {"faq": "FAQ", "glossary": "Glossary", "records": "Records"}
SUFFIX_KINDS = {
    ".md": "Markdown", ".txt": "Text", ".pdf": "PDF", ".docx": "Word",
    ".html": "Web page", ".htm": "Web page", ".csv": "Table",
}
SCHEMA_HELP = (
    'Use a JSON object with "type" ("faq", "glossary" or "records"), an optional "title" '
    'and an "items" list. See data/Atlas/knowledge-sources.html for examples.'
)


def _clean(value: Any, field: str, *, required: bool = True) -> str:
    if value is None and not required:
        return ""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError(f'The "{field}" field must be text or a number. {SCHEMA_HELP}')
    text = " ".join(str(value).split())
    if required and not text:
        raise ValueError(f'The "{field}" field cannot be empty.')
    if len(text) > MAX_FIELD_CHARS:
        raise ValueError(f'The "{field}" field may contain at most {MAX_FIELD_CHARS:,} characters.')
    return text


def _sentence(text: str) -> str:
    return text if text[-1:] in ".!?…:" else text + "."


def _faq(items: list[Any]) -> Iterator[str]:
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Each FAQ item needs a question and an answer.")
        question = _clean(item.get("question"), "question")
        answer = _clean(item.get("answer"), "answer")
        yield from (f"## {question}", "", _sentence(answer), "")


def _glossary(items: list[Any]) -> Iterator[str]:
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Each glossary item needs a term and a definition.")
        term = _clean(item.get("term"), "term")
        definition = _clean(item.get("definition"), "definition")
        aliases = item.get("aliases", [])
        if not isinstance(aliases, list):
            raise ValueError('The "aliases" field must be a list of names.')
        names = [_clean(alias, "aliases") for alias in aliases[:10]]
        yield from (f"## {term}", "", _sentence(f"{term}: {definition}"))
        if names:
            yield f"{term} is also called {', '.join(names)}."
        yield ""


def _records(items: list[Any], key: str) -> Iterator[str]:
    for item in items:
        if not isinstance(item, dict) or not item:
            raise ValueError("Each record must be an object of named fields.")
        if len(item) > MAX_RECORD_FIELDS:
            raise ValueError(f"Records may contain at most {MAX_RECORD_FIELDS} fields.")
        name = _clean(item.get(key), key)
        yield from (f"## {name}", "")
        for field, value in item.items():
            if field == key or value is None:
                continue
            label = _clean(field, "field name").replace("_", " ")
            if SECRET_FIELD.search(label):
                continue
            if isinstance(value, list):
                value = ", ".join(_clean(part, label) for part in value[:50])
            elif isinstance(value, bool):
                value = "yes" if value else "no"
            yield _sentence(f"{name} {label}: {_clean(value, label)}")
        yield ""


def _capped(lines: Iterable[str], total: int = 0) -> Iterator[str]:
    """Stop rendering as soon as the text would pass the library's size limit."""
    for line in lines:
        total += len(line) + 1
        if total > MAX_RENDERED_CHARS:
            raise ValueError(f"Files may contain at most {MAX_RENDERED_CHARS:,} text characters.")
        yield line


def json_kind(data: Any) -> str:
    if not isinstance(data, dict) or not isinstance(data.get("type"), str) or data["type"] not in JSON_TYPES:
        raise ValueError(f"Unsupported JSON knowledge file. {SCHEMA_HELP}")
    return JSON_TYPES[data["type"]]


def json_text(raw: str) -> str:
    """Render an FAQ, glossary or record collection as Markdown."""
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid JSON. {SCHEMA_HELP}") from exc
    kind = json_kind(data)
    items = data.get("items")
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_ENTRIES:
        raise ValueError(f'The "items" list must contain 1–{MAX_ENTRIES:,} entries.')
    title = _clean(data.get("title"), "title", required=False) or kind
    lines = [f"# {title}", ""]
    description = _clean(data.get("description"), "description", required=False)
    if description:
        lines += [_sentence(description), ""]
    if data["type"] == "faq":
        entries = _faq(items)
    elif data["type"] == "glossary":
        entries = _glossary(items)
    else:
        key = data.get("key", "name")
        if not isinstance(key, str) or not key:
            raise ValueError('The records "key" must name the field that identifies each record.')
        entries = _records(items, key)
    lines += _capped(entries, sum(len(line) + 1 for line in lines))
    return "\n".join(lines).strip() + "\n"


class _HTMLText(HTMLParser):
    """Keep visible text and headings. Skip scripts, styles and page chrome."""

    SKIP = {"script", "style", "noscript", "template", "svg", "head", "nav", "footer", "iframe", "object"}
    BLOCK = {"p", "div", "section", "article", "main", "header", "br", "tr", "table",
             "ul", "ol", "dl", "dt", "dd", "blockquote", "pre", "figure", "figcaption", "hr"}
    # Anything else ends an unclosed <head>, as it does in a browser.
    HEAD = {"title", "meta", "link", "style", "script", "base", "noscript", "template"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self.current: list[str] = []
        self.skipping: list[str] = []
        self.title = ""
        self.in_title = False

    def _flush(self, prefix: str = "") -> None:
        text = " ".join("".join(self.current).split())
        if text:
            self.lines.append(prefix + text)
        self.current = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.skipping == ["head"] and tag not in self.HEAD:
            self.skipping.pop()
        if tag == "title":
            # An <svg> or <template> can hold its own <title>; only the page's counts.
            self.in_title = not self.skipping or self.skipping == ["head"]
        if tag in self.SKIP:
            self.skipping.append(tag)
        elif not self.skipping and (tag in self.BLOCK or tag == "li" or re.fullmatch(r"h[1-6]", tag)):
            self._flush()
            if tag == "li":
                self.current.append("- ")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self.in_title = False
        if self.skipping and tag == self.skipping[-1]:
            self.skipping.pop()
        elif not self.skipping:
            heading = re.fullmatch(r"h([1-6])", tag)
            if heading:
                self.lines.append("")
                self._flush("#" * int(heading.group(1)) + " ")
                self.lines.append("")
            elif tag in self.BLOCK or tag == "li":
                self._flush()
            elif tag in {"td", "th"}:
                self.current.append(" | ")

    def handle_data(self, data: str) -> None:
        if self.in_title:
            self.title += data
        elif not self.skipping:
            self.current.append(data)


def html_text(raw: str) -> str:
    parser = _HTMLText()
    parser.feed(raw)
    parser.close()
    parser._flush()
    lines = [line.removesuffix(" |").strip() for line in parser.lines]
    if not any(line.startswith("# ") for line in lines) and parser.title.strip():
        lines.insert(0, "# " + " ".join(parser.title.split()))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip() + "\n"


def kind_of(name: str, raw: str | None = None) -> str:
    """Label a source for the library list and passage metadata."""
    suffix = Path(name).suffix.casefold()
    if suffix == ".json":
        try:
            return json_kind(json.loads(raw or ""))
        except (ValueError, RecursionError):
            return "JSON"
    return SUFFIX_KINDS.get(suffix, "Document")
