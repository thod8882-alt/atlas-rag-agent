"""Compile the local, offline guide from reviewed Markdown. No chats or library data."""

from __future__ import annotations

import argparse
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
CLOUD_DOCS = [
    ("ARCHITECTURE.md", "flow", "Architecture"),
    ("HANDOVER.md", "components", "Operations"),
    ("PROJECT_STATE.md", "quality", "Audit and results"),
]
CLOUD_PATHS = [
    (
        "Question",
        "Identify",
        "Session or API key",
        "Retrieve",
        "One knowledge base",
        "Verify",
        "Check literal evidence",
        "Commit",
        "Answer and usage",
    ),
    (
        "Upload",
        "Check",
        "Name, type and size",
        "Scan",
        "Optional local antivirus",
        "Extract",
        "Plain text or PDF",
        "Store",
        "Tenant text and bytes",
    ),
    (
        "Compute",
        "Register",
        "Node and credential",
        "Report",
        "Heartbeat and metrics",
        "Reserve",
        "Healthy capacity only",
        "Drain",
        "Finish existing work",
    ),
    (
        "Finance",
        "Configure",
        "Subscription terms",
        "Measure",
        "Ledger and costs",
        "Review",
        "Revenue and coverage",
        "Compare",
        "Three demand scenarios",
    ),
]
DIAGRAM = re.compile(r'<pre><code class="language-mermaid">.*?</code></pre>', re.S)
md = MarkdownIt("commonmark", {"html": False}).enable("table")


def slug(text: str) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", "", text))
    return re.sub(r"[^\w -]", "", text.casefold()).replace(" ", "-")


def prepare(body: str, key: str, docs=DOCS) -> str:
    def href(match: re.Match) -> str:
        dest = html.unescape(match.group(1))
        for file, name, _ in docs:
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
        lambda m: '<h3 id="' + key + "-" + slug(m.group(1)) + '">' + m.group(1) + "</h3>",
        body,
    )
    body = body.replace("<table>", '<div class="table"><table>').replace("</table>", "</table></div>")
    return body


def journey(paths_spec=None) -> str:
    lines = paths_spec or [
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
        ("Plan", "Resolve follow-ups, ask for missing details and split the work."),
        ("Retrieve", "Search short excerpts and read the surrounding passages."),
        ("Decide", "Grade relevance, retry a weak search or select quotes."),
        ("Verify", "Check the quote, requested fields and attributed sources."),
    ]
    return (
        '<ol class="route verify">'
        + "".join(
            f"<li><span>0{i}</span><b>{a}</b><small>{b}</small></li>" for i, (a, b) in enumerate(steps, 1)
        )
        + "</ol>"
    )


def chapter(file: str, key: str, title: str, number: int, docs=DOCS) -> tuple[str, str]:
    raw = (BASE / file).read_text(encoding="utf-8")
    parts = re.split(r"^## (.+)$", raw, flags=re.M)
    heading, intro, *_ = parts[0].strip().split("\n\n")
    heading = heading.removeprefix("# ")
    links, sections = [], []
    for caption, text in zip(parts[1::2], parts[2::2], strict=True):
        sid = key + "-" + slug(caption)
        rendered = prepare(md.render(text.strip()), key, docs)
        if key == "flow" and caption == "Follow a request":
            rendered = journey(CLOUD_PATHS) + rendered
        if key == "flow" and caption == "Choose a path":
            rendered = journey() + DIAGRAM.sub("", rendered)
        if key == "flow" and caption == "Verify an answer":
            rendered = DIAGRAM.sub(verification(), rendered)
        links.append(f'<a href="#{sid}">{html.escape(caption)}</a>')
        sections.append(f'<section id="{sid}"><h2>{html.escape(caption)}</h2>{rendered}</section>')
    group = (
        f'<div class="nav-group"><a class="category" href="#{key}"><span>{number:02d}</span>{title}</a>'
        f"{''.join(links)}</div>"
    )
    article = (
        f'<article id="{key}"><header id="{key}-{slug(heading)}">'
        f'<div class="eyebrow">Chapter {number:02d} &nbsp; / &nbsp; {title}</div>'
        f"<h1>{html.escape(heading)}</h1>{prepare(md.render(intro), key, docs)}</header>"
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud", action="store_true", help="build the cloud operator guide")
    args = parser.parse_args()
    docs = CLOUD_DOCS if args.cloud else DOCS
    output = OUTPUT.with_name("Atlas-Cloud.html") if args.cloud else OUTPUT
    groups, chapters = zip(
        *(chapter(*spec, number, docs) for number, spec in enumerate(docs, 1)), strict=True
    )
    template = (BASE / "guide-template.html").read_text(encoding="utf-8")
    if args.cloud:
        template = (
            template.replace("Project guide", "AI Cloud")
            .replace("PROJECT GUIDE", "AI CLOUD")
            .replace("DOCUMENT SEARCH   +   CHAT", "PRIVATE PILOT   /   OPERATIONS")
            .replace("Document search &nbsp; + &nbsp; chat", "Private pilot &nbsp; / &nbsp; operations")
            .replace(r".\.venv\Scripts\python.exe", r".\output\venvs\cloud\Scripts\python.exe")
            .replace("Workflow, components and training", "Architecture, operations and verification")
            .replace("Local project guide", "AI Cloud operator guide")
            .replace("Check your installation", "Start after owner setup")
            .replace("main.py --stage check", "cloud.py serve")
            .replace(
                "Follow a question from the chat window to a cited answer, find the code behind each step and compare the results of local training.",
                "Run a private customer pilot, trace each request from sign-in to billing and review the evidence needed before a wider rollout.",
            )
        )
    home = (ROOT / "rag_agent/web/static/index.html").read_text(encoding="utf-8")
    landscape = re.search(r'<svg class="landscape".*?</svg>', home, re.S)
    template = template.replace("%%ART%%", landscape[0] if landscape else "")
    page = template.replace("%%NAV%%", "".join(groups)).replace("%%CONTENT%%", "".join(chapters))
    check(page)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")
    print(f"Wrote {len(chapters)} chapters to {output}")


if __name__ == "__main__":
    main()
