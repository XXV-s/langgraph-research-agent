"""The two tools the researcher can call.

`@tool` turns a function's name, type hints and docstring into the schema the model
sees, so the docstrings below are written for the model: they say when to use each tool.

Both tools return {"results": [...], "notice": "..."} and raise ToolFailure when they
could not search at all. "Searched and found nothing" is an empty list, not a failure.
"""

import json
import math
import os
import re
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

from ddgs import DDGS
from langchain_core.tools import tool

MAX_RESULTS = 5
DEFAULT_DOCS = Path(__file__).parent.parent / "documents"


class ToolFailure(Exception):
    """A tool could not do its job. The message is safe to show to the user."""


# --- web search --------------------------------------------------------------

@tool
def web_search(query: str) -> dict:
    """Search the public web. Use for current facts, figures, recent developments, and
    anything the local documents are unlikely to cover. Use short, specific keywords."""
    # Yahoo was the only engine that answered reliably when this was built. About 4 in 10 of
    # its replies came in a layout the library cannot read, but asking again usually worked,
    # so ask up to three times. "auto" then tries every engine, in case Yahoo itself is down.
    for engine in ("yahoo", "yahoo", "yahoo", "auto"):
        try:
            return {"results": _search_engines(query, engine), "notice": ""}
        except Exception:  # the library raises many types, including one for "no results"
            continue
    try:
        results = _search_wikipedia(query)
    except Exception as error:
        raise ToolFailure("Web search was unavailable.") from error
    return {"results": results, "notice": "Web search failed, so Wikipedia was searched instead."}


def _search_engines(query: str, engine: str) -> list[dict]:
    """Search one public engine, or "auto" for whichever answers. No key needed."""
    hits = DDGS(timeout=5).text(query, max_results=MAX_RESULTS, backend=engine)
    results = [
        {"title": h["title"], "url": h["href"], "text": h["body"], "kind": "web"}
        for h in hits if _is_citable(h)
    ]
    if not results:
        raise ToolFailure("The search engine returned no usable results.")
    return results


def _is_citable(hit: dict) -> bool:
    """Reject two kinds of result that would make a bad source. Both were seen in testing."""
    # Site-relative redirect stubs such as "/go/v1/...", which a reader cannot open.
    has_address = hit.get("href", "").startswith(("http://", "https://"))
    # Summary boxes that run several pages together under the first page's link. Citing one
    # would credit the wrong site. Their joined-up titles give them away: in 42 live results,
    # real titles had at most 63 characters and joined ones at least 179.
    is_one_page = len(hit.get("title", "")) <= 100
    return bool(hit.get("body")) and has_address and is_one_page


def _search_wikipedia(query: str) -> list[dict]:
    """Search Wikipedia's own API and return the introduction of each match."""
    params = urllib.parse.urlencode({
        "action": "query", "format": "json", "formatversion": 2,
        "generator": "search", "gsrsearch": query, "gsrlimit": MAX_RESULTS,
        "prop": "extracts|info", "exintro": 1, "explaintext": 1, "exlimit": "max",
        "inprop": "url",
    })
    request = urllib.request.Request(
        f"https://en.wikipedia.org/w/api.php?{params}",
        headers={"User-Agent": "langgraph-research-agent/1.0"},
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        pages = json.load(response).get("query", {}).get("pages", [])
    pages.sort(key=lambda page: page["index"])  # best match first
    return [
        {"title": f"{p['title']} (Wikipedia)", "url": p["fullurl"],
         "text": p["extract"][:1500], "kind": "web"}
        for p in pages if p.get("extract")
    ]


# --- document search ---------------------------------------------------------

@tool
def search_documents(query: str) -> dict:
    """Search the user's own local documents. Use first for background, definitions and
    concepts, since these notes were chosen for the topic. Matches on keywords."""
    folder = Path(os.environ.get("RESEARCH_DOCS") or DEFAULT_DOCS)
    if not folder.is_dir():
        raise ToolFailure(f"The documents folder was not found: {folder}")
    # Files are re-read on each search, so edits show up at once. Fine for a small folder.
    sections = [s for path in sorted(folder.rglob("*")) if path.suffix in {".md", ".txt"}
                for s in _split_sections(path, folder)]
    return {"results": _rank(query, sections)[:MAX_RESULTS], "notice": ""}


def _split_sections(path: Path, folder: Path) -> list[dict]:
    """Split a file at its Markdown headings so a citation points at one section."""
    name = path.relative_to(folder).as_posix()
    title, heading, sections = path.stem, "", []
    lines: list[str] = []

    def close_section():
        text = "\n".join(lines).strip()
        if text:
            anchor = re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")
            sections.append({
                "title": f"{title}: {heading}" if heading else title,
                "url": f"{name}#{anchor}" if anchor else name,
                "text": text, "kind": "document",
            })
        lines.clear()

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            close_section()
            heading = line[3:].strip()
        else:
            lines.append(line)
    close_section()
    return sections


STOPWORDS = set("a an and are as at be by can do does for from how in is it its of on or "
                "that the their these this to vs was what when where which who why will "
                "with would you your".split())


def _words(text: str) -> list[str]:
    """Lower-case words without the common ones; a plural 's' is dropped so forms match."""
    found = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in found if w not in STOPWORDS]


def _rank(query: str, sections: list[dict]) -> list[dict]:
    """Rank sections with BM25, the standard keyword-search formula.

    A section scores higher when it contains more of the query's words, when those words
    are rare across all sections, and when the section is short.
    """
    k1, b = 1.5, 0.75  # the usual defaults: repeat-word damping and length penalty
    counts = [Counter(_words(s["title"] + " " + s["text"])) for s in sections]
    average_length = sum(c.total() for c in counts) / len(counts) if counts else 1
    scored = []
    for section, count in zip(sections, counts):
        score = 0.0
        for word in set(_words(query)):
            if not count[word]:
                continue
            containing = sum(1 for c in counts if c[word])
            rarity = math.log(1 + (len(counts) - containing + 0.5) / (containing + 0.5))
            length = 1 - b + b * count.total() / average_length
            score += rarity * count[word] * (k1 + 1) / (count[word] + k1 * length)
        if score > 0:
            scored.append((score, section))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [section for _, section in scored]


TOOLS = [web_search, search_documents]
