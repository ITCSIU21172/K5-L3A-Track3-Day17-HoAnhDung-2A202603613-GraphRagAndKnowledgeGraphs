"""Part 1 — Crawl the Graph Nexus documentation site into markdown (provided).

    python -m kb.crawl                 # whole site, ~110 pages, ~1 min
    python -m kb.crawl --max-pages 10  # quick smoke test

Each page becomes data/raw/<slug>.md with a YAML-like header that later parts use:

    ---
    url: https://.../graph-nexus/basics/loading-data.html
    title: Loading Data
    section: basics                 # first folder under graph-nexus/ (or examples/site)
    prev: graph-nexus-basics-layout-basics
    next: graph-nexus-basics-map-mode
    links: graph-nexus-api, graph-nexus-basics-layout-basics
    symbols: Chart.expand, Chart.load, Chart.merge, GraphNexus.create
    ---
    # Loading Data
    ...

`symbols` are the API anchors the page links to (`api.html#Chart_expand` -> `Chart.expand`).
They are free, deterministic entity mentions: Part 5 turns them into graph edges.
"""
from __future__ import annotations

import argparse
import re
import time
import urllib.request
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse

from . import config

USER_AGENT = "AICB-Lab17-crawler/1.0 (course exercise; polite, low rate)"


def slug_for(url: str) -> str:
    """https://.../graph-nexus/basics/loading-data.html -> graph-nexus-basics-loading-data"""
    path = urlparse(url).path.replace("/graph-nexus-docs/", "", 1)
    path = re.sub(r"(/index)?\.html$", "", path).strip("/")
    return re.sub(r"[^a-z0-9]+", "-", path.lower()).strip("-") or "index"


def anchor_to_symbol(anchor: str) -> str:
    """'Chart_expand_options' -> 'Chart.expand.options' (API index anchors)."""
    return anchor.replace("_", ".")


class _MarkdownExtractor(HTMLParser):
    """Turn the <main> element of a docs page into markdown.

    Keeps what retrieval needs: headings, paragraphs, lists, tables and code blocks.
    Drops navigation chrome, heading anchors ('#') and images.
    """

    BLOCK = {"p", "div", "section", "ul", "ol", "table", "tr", "br", "figure", "dl", "dt", "dd"}

    def __init__(self, page_url: str):
        super().__init__(convert_charrefs=True)
        self.page_url = page_url
        self.out: list[str] = []
        self.in_main = False
        self.in_pre = False
        self.skip = 0                # depth inside page-nav / script / style
        self.links: list[str] = []   # absolute URLs found in <main>
        self.prev = self.next = ""

    # -- helpers
    def _emit(self, text: str) -> None:
        if self.in_main and not self.skip:
            self.out.append(text)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "main":
            self.in_main = True
        if not self.in_main:
            return
        cls = a.get("class", "") or ""
        if tag in ("script", "style", "nav"):
            self.skip += 1
        if tag == "a" and a.get("href"):
            href = urljoin(self.page_url, a["href"])
            if "prev" in cls.split():
                self.prev = href
            elif "next" in cls.split():
                self.next = href
            else:
                self.links.append(href)
        if self.skip:
            return
        if re.fullmatch(r"h[1-6]", tag):
            self._emit("\n\n" + "#" * int(tag[1]) + " ")
        elif tag == "pre":
            self.in_pre = True
            self._emit("\n\n```\n")
        elif tag == "li":
            self._emit("\n- ")
        elif tag in ("td", "th"):
            self._emit(" | ")
        elif tag == "code" and not self.in_pre:
            self._emit("`")
        elif tag in self.BLOCK:
            self._emit("\n\n" if tag in ("p", "table", "ul", "ol") else "\n")

    def handle_endtag(self, tag):
        if not self.in_main:
            return
        if tag in ("script", "style", "nav"):
            self.skip -= 1
            return
        if tag == "main":
            self.in_main = False
            return
        if self.skip:
            return
        if tag == "pre":
            self.in_pre = False
            self._emit("\n```\n")
        elif tag == "code" and not self.in_pre:
            self._emit("`")
        elif re.fullmatch(r"h[1-6]", tag):
            self._emit("\n")

    def handle_data(self, data):
        if not self.in_main or self.skip:
            return
        if self.in_pre:
            self._emit(data)
        else:
            self._emit(re.sub(r"\s+", " ", data))

    def markdown(self) -> str:
        text = "".join(self.out)
        text = re.sub(r"[ \t]+\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return unescape(text).strip() + "\n"


def html_to_page(url: str, html: str) -> dict:
    """Parse one HTML page into {url, title, section, prev, next, links, symbols, markdown}."""
    # Heading anchors are <a class="heading-anchor">#</a>; strip them up front (simplest, robust).
    html = re.sub(r'<a class="heading-anchor"[^>]*>.*?</a>', "", html, flags=re.S)
    parser = _MarkdownExtractor(url)
    parser.feed(html)
    title_m = re.search(r"<h1[^>]*>(.*?)</h1>", html, re.S) or re.search(r"<title>(.*?)</title>", html, re.S)
    title = unescape(re.sub(r"<[^>]+>", "", title_m.group(1))).split(" — ")[0].strip() if title_m else slug_for(url)

    rel = urlparse(url).path.replace("/graph-nexus-docs/", "", 1).split("/")
    section = rel[1] if rel[0] == "graph-nexus" and len(rel) > 2 else rel[0]
    if section == "timeline" and len(rel) > 3:
        section = f"timeline-{rel[2]}"          # timeline-js / timeline-react

    doc_links, symbols = [], []
    for href in parser.links:
        if not href.startswith(config.SITE_ROOT):
            continue
        base, _, frag = href.partition("#")
        if base.endswith("/api.html") and frag and "timeline" not in base:
            symbols.append(anchor_to_symbol(frag))
        if base.endswith(".html") and base.split("#")[0] != url:
            doc_links.append(slug_for(base))
    return {
        "url": url, "title": title, "section": section,
        "prev": slug_for(parser.prev) if parser.prev else "",
        "next": slug_for(parser.next) if parser.next else "",
        "links": sorted(set(doc_links)), "symbols": sorted(set(symbols)),
        "markdown": parser.markdown(), "all_links": parser.links + [parser.prev, parser.next],
    }


def render(page: dict) -> str:
    head = ["---"] + [f"{k}: {page[k] if isinstance(page[k], str) else ', '.join(page[k])}"
                      for k in ("url", "title", "section", "prev", "next", "links", "symbols")] + ["---"]
    return "\n".join(head) + "\n" + page["markdown"]


def read_page(path) -> dict:
    """Inverse of render(): parse a data/raw/*.md file back into a dict."""
    text = open(path, encoding="utf-8").read()
    _, header, body = text.split("---\n", 2)
    meta = {}
    for line in header.strip().splitlines():
        key, _, value = line.partition(": ")
        meta[key.strip()] = value.strip()
    for key in ("links", "symbols"):
        meta[key] = [v for v in meta.get(key, "").split(", ") if v]
    meta["slug"] = Path(path).stem
    meta["markdown"] = body
    return meta


def load_pages() -> list[dict]:
    """All crawled pages, sorted by slug. Every later part starts here."""
    return [read_page(p) for p in sorted(config.RAW_DIR.glob("*.md"))]


def crawl(start: str, max_pages: int, delay: float) -> int:
    seen, queue, saved = set(), [start], 0
    while queue and saved < max_pages:
        url = queue.pop(0).split("#")[0]
        if url in seen or not url.startswith(config.SITE_ROOT) or not url.endswith(".html"):
            continue
        seen.add(url)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "replace")
        except Exception as exc:
            print(f"  ! {url}: {exc}")
            continue
        page = html_to_page(url, html)
        if len(page["markdown"]) < 50:
            print(f"  - skip (empty): {url}")
            continue
        (config.RAW_DIR / f"{slug_for(url)}.md").write_text(render(page), encoding="utf-8")
        saved += 1
        print(f"  [{saved:3d}] {slug_for(url)}  ({len(page['markdown'])} chars, {len(page['symbols'])} symbols)")
        queue.extend(h for h in page["all_links"] if h)
        time.sleep(delay)
    return saved


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=config.SITE_START)
    ap.add_argument("--max-pages", type=int, default=200)
    ap.add_argument("--delay", type=float, default=0.3, help="seconds between requests (be polite)")
    args = ap.parse_args()
    n = crawl(args.start, args.max_pages, args.delay)
    print(f"Saved {n} pages to {config.RAW_DIR}")


if __name__ == "__main__":
    main()
