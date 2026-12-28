"""A rule-based stand-in for the language model, for running without an API key.

It does the same four jobs as ResearchModel using simple word matching, so the graph,
tools, memory and error handling all run as normal. Its answers are sentences copied
from the sources, with no reasoning behind them.
"""

import re

from langchain_core.messages import AIMessage

from .model import Plan, Review
from .tools import _rank, _words

REFERS_BACK = {"those", "them", "it", "these", "they", "above", "you", "one", "ones"}


class OfflineModel:
    def plan(self, question, history, sources) -> Plan:
        """Answer from known sources if the question points back at them, else split it up."""
        if sources and REFERS_BACK & set(re.findall(r"[a-z]+", question.lower())):
            return Plan(quote="", route="answer", sub_questions=[])
        parts = re.split(r"\?|;|, and | and (?=how|what|when|why|where|who|which)", question)
        return Plan(quote="", route="research",
                    sub_questions=[p.strip() for p in parts if _words(p)])

    def research(self, scratchpad) -> AIMessage:
        """Search both tools for each listed point, then stop once results are in."""
        task = scratchpad[-1]
        if task.type != "human":
            return AIMessage("done")
        points = [line[2:] for line in task.text.splitlines() if line.startswith("- ")]
        return AIMessage("", tool_calls=[
            {"name": name, "args": {"query": point}, "id": f"{len(scratchpad)}-{i}-{name}"}
            for i, point in enumerate(points) for name in ("search_documents", "web_search")])

    def review(self, question, sub_questions, sources) -> Review:
        """A sub-question is a gap if no single source contains at least half of its words."""
        texts = [set(_words(s["title"] + " " + s["text"])) for s in sources]
        return Review(gaps=[
            q for q in sub_questions
            if not any(2 * len(set(_words(q)) & text) >= len(set(_words(q))) for text in texts)])

    def respond(self, question, history, sources, gaps) -> str:
        """Quote the sentences that best match the question, each with its source number."""
        earlier = [m.text for m in history if m.type == "human"]
        # "Which of those is cheaper?" means little alone, so add the previous question.
        refers_back = REFERS_BACK & set(re.findall(r"[a-z]+", question.lower()))
        search_text = f"{question} {earlier[-1]}" if earlier and refers_back else question
        sentences = [
            {"title": s["title"], "text": sentence.strip(), "id": s["id"]}
            for s in sources
            for sentence in re.split(r"(?<=[.!?])\s+", " ".join(s["text"].split()))
            if len(sentence.split()) > 6 and not sentence.endswith("?")]
        best = _rank(search_text, sentences)[:5]
        if not best:
            return "The collected sources do not cover this."
        lines = "\n".join(f"- {s['text']} [{s['id']}]" for s in best)
        answer = f"(Offline mode: quoted from the sources, not written by a model.)\n{lines}"
        if gaps:
            answer += "\n\nNot covered by any source: " + "; ".join(gaps) + "."
        return answer
