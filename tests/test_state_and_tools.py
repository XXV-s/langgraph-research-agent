"""State bookkeeping and the two tools. No network: the web back ends are replaced."""

import pytest

from research_agent import tools
from research_agent.state import add_sources
from research_agent.tools import ToolFailure


def hit(url, text="some text", title="A title", kind="web"):
    return {"title": title, "url": url, "text": text, "kind": kind}


# --- numbering sources -------------------------------------------------------

def test_sources_are_numbered_from_one():
    sources, ids = add_sources([], [hit("a"), hit("b")])
    assert [s["id"] for s in sources] == [1, 2]
    assert ids == [1, 2]


def test_a_source_found_again_keeps_its_number_and_gains_the_new_text():
    first, _ = add_sources([], [hit("a", "first passage"), hit("b")])
    second, ids = add_sources(first, [hit("c"), hit("a", "second passage")])
    assert ids == [3, 1]
    assert len(second) == 3
    assert "first passage" in second[0]["text"] and "second passage" in second[0]["text"]
    # The earlier list is saved in a checkpoint, so it must not change under us.
    assert "second passage" not in first[0]["text"]


def test_repeating_the_same_text_does_not_duplicate_it():
    first, _ = add_sources([], [hit("a", "same")])
    second, _ = add_sources(first, [hit("a", "same")])
    assert second[0]["text"] == "same"


# --- document search ---------------------------------------------------------

@pytest.fixture
def docs(tmp_path, monkeypatch):
    (tmp_path / "batteries.md").write_text(
        "# Batteries\n\nIntro line.\n\n## Solid state\n\nSolid electrolytes replace liquid.\n\n"
        "## Recycling\n\nLithium is recovered from old cells.\n", encoding="utf-8")
    (tmp_path / "wind.txt").write_text("Turbines turn wind into electricity.", encoding="utf-8")
    monkeypatch.setenv("RESEARCH_DOCS", str(tmp_path))
    return tmp_path


def test_document_search_returns_the_matching_section(docs):
    results = tools.search_documents.invoke({"query": "solid electrolytes"})["results"]
    assert results[0]["url"] == "batteries.md#solid-state"
    assert results[0]["title"] == "Batteries: Solid state"
    assert results[0]["kind"] == "document"


def test_document_search_with_no_match_returns_nothing(docs):
    assert tools.search_documents.invoke({"query": "medieval poetry"})["results"] == []


def test_common_words_alone_do_not_match(docs):
    assert tools.search_documents.invoke({"query": "what is the"})["results"] == []


def test_missing_documents_folder_is_a_tool_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("RESEARCH_DOCS", str(tmp_path / "nope"))
    with pytest.raises(ToolFailure):
        tools.search_documents.invoke({"query": "anything"})


# --- web search and its fallbacks --------------------------------------------

@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(tools.time, "sleep", lambda s: None)


def test_results_that_cannot_be_cited_are_rejected(monkeypatch):
    """Both seen live: links like "/go/v1/Aer_...", and several pages merged into one result."""
    merged = ("UCSI University, Kuala Lumpur Ranking 2026 from QS, THE & US NEWSUCSI University : "
              "Rankings, Fees & Courses Details | QSChinaUCSI University [2026 Rankings by topic] - "
              "EduRank.org")
    real = "How Was Islam Founded? | History, Origins, Prophet Muhammad ..."

    class FakeSearch:
        def __init__(self, timeout):
            pass

        def text(self, query, max_results, backend):
            return [{"title": "stub", "href": "/go/v1/Aer_x", "body": "b"},
                    {"title": merged, "href": "https://a.org", "body": "b"},
                    {"title": real, "href": "https://real.org", "body": "b"}][:self.keep]

    monkeypatch.setattr(tools, "DDGS", FakeSearch)
    FakeSearch.keep = 3
    assert [r["title"] for r in tools._search_engines("q", "auto")] == [real]
    FakeSearch.keep = 2  # nothing usable is left, which must count as a failed search
    with pytest.raises(ToolFailure):
        tools._search_engines("q", "auto")


def test_web_search_tries_a_second_time_before_leaving_the_search_engines(monkeypatch):
    calls = []

    def flaky(query, engine):
        calls.append(engine)
        if len(calls) == 1:
            raise RuntimeError("No results found.")
        return [hit("https://x")]

    monkeypatch.setattr(tools, "_search_engines", flaky)
    found = tools.web_search.invoke({"query": "q"})
    assert calls == ["yahoo", "auto"]
    assert found["results"][0]["url"] == "https://x"
    assert found["notice"] == ""


def test_web_search_falls_back_to_wikipedia_and_says_so(monkeypatch):
    def down(query, engine):
        raise RuntimeError("blocked")

    monkeypatch.setattr(tools, "_search_engines", down)
    monkeypatch.setattr(tools, "_search_wikipedia", lambda q: [hit("https://en.wikipedia.org/x")])
    found = tools.web_search.invoke({"query": "q"})
    assert "wikipedia" in found["results"][0]["url"]
    assert "Wikipedia" in found["notice"]


def test_web_search_raises_when_every_route_fails(monkeypatch):
    def down(*args):
        raise RuntimeError("no network")

    monkeypatch.setattr(tools, "_search_engines", down)
    monkeypatch.setattr(tools, "_search_wikipedia", down)
    with pytest.raises(ToolFailure):
        tools.web_search.invoke({"query": "q"})
