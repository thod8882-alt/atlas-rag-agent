"""Compile the local, offline guide from reviewed Markdown. No chats or library data."""

from __future__ import annotations

import html
import re
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt


BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
OUTPUT = ROOT / "output" / "Atlas-Guide.html"
DOCS = [
    ("WORKFLOW.md", "flow", "Workflow"),
    ("COMPONENTS.md", "components", "Components"),
    ("TRAINING_RESULTS.md", "quality", "Training results"),
]
DIAGRAM = re.compile(r'<pre><code class="language-mermaid">.*?</code></pre>', re.S)
md = MarkdownIt("commonmark", {"html": False}).enable("table")


def slug(text: str) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", "", text))
    return re.sub(r"[^\w -]", "", text.casefold()).replace(" ", "-")


def prepare(body: str, key: str) -> str:
    def href(match: re.Match) -> str:
        dest = html.unescape(match.group(1))
        for file, name, _ in DOCS:
            if dest in (file, "./" + file):
                return 'href="#' + name + '"'
            if dest.startswith(file + "#"):
                return 'href="#' + name + "-" + dest.split("#", 1)[1] + '"'
        if dest.startswith("#"):
            return 'href="#' + key + "-" + dest[1:] + '"'
        return match.group(0)

    body = re.sub(r'href="([^"]+)"', href, body)
    body = re.sub(
        r"<h3>(.*?)</h3>",
        lambda m: (
            '<h3 id="' + key + "-" + slug(m.group(1)) + '">' + m.group(1) + "</h3>"
        ),
        body,
    )
    body = body.replace("<table>", '<div class="table"><table>').replace(
        "</table>", "</table></div>"
    )
    return body


def journey() -> str:
    lines = [
        (
            "My files",
            "Library",
            "Local files and uploads",
            "Index",
            "Split text into passages",
            "Rank",
            "Find a few strong matches",
            "Answer",
            "Verify and cite the text",
        ),
        (
            "Chat",
            "Message",
            "A general question",
            "Route",
            "Check for local math",
            "Gemini",
            "Question and recent turns",
            "Answer",
            "Save the conversation",
        ),
        (
            "LangChain",
            "Request",
            "Selected public guides",
            "Index",
            "Read the Markdown pages",
            "Rank",
            "Find relevant passages",
            "Answer",
            "Verify and link to a guide",
        ),
        (
            "This PC",
            "Unlock",
            "Windows launcher ticket",
            "Search",
            "Local SQLite index",
            "Read",
            "Reopen matching files",
            "Answer",
            "Show excerpts in this tab",
        ),
    ]
    tabs, paths = [], []
    for i, (name, *text) in enumerate(lines):
        tabs.append(
            f'<button type="button" data-path="{i}" aria-pressed="{str(i == 0).lower()}" aria-controls="route{i}">{name}</button>'
        )
        steps = "".join(
            f"<li><span>0{j // 2 + 1}</span><b>{text[j]}</b><small>{text[j + 1]}</small></li>"
            for j in range(0, len(text), 2)
        )
        paths.append(
            f'<ol class="route" id="route{i}" aria-label="{name}"'
            + (" hidden" if i else "")
            + f">{steps}</ol>"
        )
    return (
        '<div class="paths"><div class="mode" aria-label="Choose a request path">'
        + "".join(tabs)
        + "</div>"
        + "".join(paths)
        + "</div>"
    )


def verification() -> str:
    steps = [
        ("Resolve", "Use local context to understand each question."),
        ("Retrieve", "Rank candidate passages and check for contradictions."),
        ("Select", "Choose complete sentences, or decline if support is missing."),
        ("Verify", "Check the quote, requested fields and attributed sources."),
    ]
    return (
        '<ol class="route verify">'
        + "".join(
            f"<li><span>0{i}</span><b>{a}</b><small>{b}</small></li>"
            for i, (a, b) in enumerate(steps, 1)
        )
        + "</ol>"
    )


def chapter(file: str, key: str, title: str, number: int) -> tuple[str, str]:
    raw = (BASE / file).read_text(encoding="utf-8")
    parts = re.split(r"^## (.+)$", raw, flags=re.M)
    heading, intro, *_ = parts[0].strip().split("\n\n")
    heading = heading.removeprefix("# ")
    links, sections = [], []
    for caption, text in zip(parts[1::2], parts[2::2], strict=True):
        sid = key + "-" + slug(caption)
        rendered = prepare(md.render(text.strip()), key)
        if key == "flow" and caption == "Choose a path":
            rendered = journey() + DIAGRAM.sub("", rendered)
        if key == "flow" and caption == "Verify an answer":
            rendered = DIAGRAM.sub(verification(), rendered)
        links.append(f'<a href="#{sid}">{html.escape(caption)}</a>')
        sections.append(
            f'<section id="{sid}"><h2>{html.escape(caption)}</h2>{rendered}</section>'
        )
    group = (
        f'<div class="nav-group"><a class="category" href="#{key}"><span>{number:02d}</span>{title}</a>'
        f"{''.join(links)}</div>"
    )
    article = (
        f'<article id="{key}"><header id="{key}-{slug(heading)}">'
        f'<div class="eyebrow">Chapter {number:02d} &nbsp; / &nbsp; {title}</div>'
        f"<h1>{html.escape(heading)}</h1>{prepare(md.render(intro), key)}</header>"
        f"{''.join(sections)}</article>"
    )
    return group, article


def check(page: str) -> None:
    """Catch broken links and missing sections before replacing the local copy."""
    ids = Counter(re.findall(r'\bid="([^"]+)"', page))
    issues = [f"duplicate section {name}" for name, n in ids.items() if n > 1]
    for href in re.findall(r'href="([^"]+)"', page):
        link = urlsplit(html.unescape(href))
        if link.scheme or link.netloc:
            continue
        if link.path:
            path = (OUTPUT.parent / unquote(link.path)).resolve()
            if not path.is_relative_to(ROOT) or not path.exists():
                issues.append(f"missing file {href}")
        elif link.fragment and unquote(link.fragment) not in ids:
            issues.append(f"missing section {href}")
    if DIAGRAM.search(page) or re.search(r"%%[A-Z]+%%", page):
        issues.append("unrendered content")
    if issues:
        raise ValueError("\n".join(sorted(set(issues))))


def main() -> None:
    groups, chapters = zip(
        *(chapter(*spec, number) for number, spec in enumerate(DOCS, 1)), strict=True
    )
    template = (BASE / "guide-template.html").read_text(encoding="utf-8")
    home = (ROOT / "rag_agent/web/static/index.html").read_text(encoding="utf-8")
    landscape = re.search(r'<svg class="landscape".*?</svg>', home, re.S)
    template = template.replace("%%ART%%", landscape[0] if landscape else "")
    page = template.replace("%%NAV%%", "".join(groups)).replace(
        "%%CONTENT%%", "".join(chapters)
    )
    check(page)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(page, encoding="utf-8")
    print(f"Wrote {len(chapters)} chapters to {OUTPUT}")


if __name__ == "__main__":
    main()
