"""The five graph nodes, and the decisions that choose the next one.

A node receives the whole state and returns only the fields it changed.
"""

import re

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langchain_core.runnables.config import ContextThreadPoolExecutor
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from pydantic import ValidationError

from .model import UnusableReply, format_sources
from .state import ResearchState, Source, add_sources
from .tools import ToolFailure

MAX_ROUNDS = 2  # research rounds per question: the first, plus one to fill gaps
MAX_STEPS = 4  # tool steps per round
MAX_SUB_QUESTIONS = 4
MAX_AT_ONCE = 4  # tool calls running side by side, to go easy on the free search engine


class Nodes:
    """The nodes share a model and a set of tools, so they are methods of one object."""

    def __init__(self, model, tools):
        self.model = model
        self.tools = {tool.name: tool for tool in tools}

    def planner(self, state: ResearchState) -> dict:
        """Decide between researching and answering, and clear the previous question's work."""
        question, sources = state["messages"][-1].text, state.get("sources", [])
        try:
            plan = self.model.plan(question, state["messages"][:-1], sources)
            route, sub_questions = plan.route, plan.sub_questions[:MAX_SUB_QUESTIONS]
            if plan.quote and not _is_quoted(plan.quote, sources):
                route = "research"  # the sentence it relied on is not in any source
        except UnusableReply:
            route, sub_questions = "research", []  # the safe default is to look things up
        sub_questions = sub_questions or [question]
        task = f"Question: {question}\n\nFind sources for:\n" + _bullets(sub_questions)
        return {
            "route": route, "plan": sub_questions, "sources": sources,
            "gaps": [], "rounds": 0, "steps": 0, "warnings": [],
            "scratchpad": [RemoveMessage(id=REMOVE_ALL_MESSAGES), HumanMessage(task)],
        }

    def researcher(self, state: ResearchState) -> dict:
        """Ask the model for its next tool calls, or let it say it has enough."""
        try:
            return {"scratchpad": [self.model.research(state["scratchpad"])]}
        except UnusableReply as problem:
            return {"warnings": _add(state["warnings"], str(problem))}

    def run_tools(self, state: ResearchState) -> dict:
        """Run the tool calls the model asked for, side by side, and hand back the results.

        A failing call never stops the graph. The model gets the error as the call's
        result, so it can try something else, and the reader gets a note in the answer.
        """
        calls = state["scratchpad"][-1].tool_calls
        with ContextThreadPoolExecutor(MAX_AT_ONCE) as pool:
            outcomes = list(pool.map(self._run_tool, calls))  # kept in the order of the calls
        sources, warnings, replies = state["sources"], state["warnings"], []
        for call, (found, problem, warning) in zip(calls, outcomes):
            if found:
                sources, ids = add_sources(sources, found["results"])
                text = format_sources([s for s in sources if s["id"] in ids])
            else:
                text = problem
            if warning:
                warnings = _add(warnings, warning)
            replies.append(ToolMessage(text, tool_call_id=call["id"], name=call["name"],
                                       status="success" if found else "error"))
        return {"scratchpad": replies, "sources": sources, "warnings": warnings,
                "steps": state["steps"] + 1}

    def _run_tool(self, call: dict) -> tuple[dict | None, str, str]:
        """Returns what the tool found, or None and the problem to tell the model about.
        Last comes a warning for the reader, or ""."""
        name = call["name"]
        give_up = f"Do not call {name} again for this question. Use the other tool."
        if name not in self.tools:
            return None, (f"There is no tool called {name}. "
                          f"Available: {', '.join(self.tools)}."), ""
        try:
            found = self.tools[name].invoke(call["args"])
        except ValidationError as error:
            return None, f"The arguments were not valid: {error}", ""
        except ToolFailure as failure:
            return None, f"{failure} {give_up}", str(failure)
        except Exception as error:  # a bug or a system problem inside the tool
            problem = f"{name} stopped working ({type(error).__name__})."
            return None, f"{problem} {give_up}", problem
        return found, "", found["notice"]

    def reviewer(self, state: ResearchState) -> dict:
        """Check the evidence for gaps, and pass any gaps back to the researcher."""
        question = state["messages"][-1].text
        try:
            gaps = self.model.review(question, state["plan"], state["sources"]).gaps
        except UnusableReply:
            gaps = []  # carry on with what we have rather than loop on a bad reply
        update = {"gaps": gaps, "rounds": state["rounds"] + 1, "steps": 0}
        if gaps:
            update["scratchpad"] = [HumanMessage(
                "These points still have no good source. Search again with different words:\n"
                + _bullets(gaps))]
        return update

    def responder(self, state: ResearchState) -> dict:
        """Write the answer, check its citations, and add the source list and notes."""
        sources, warnings = state["sources"], state["warnings"]
        researched = state["route"] == "research"
        cited: list[int] = []
        if researched and not sources:
            answer = ("I couldn't find any sources on this, so I haven't answered it. "
                      "Try rephrasing the question.")
        else:
            try:
                draft = self.model.respond(state["messages"][-1].text, state["messages"][:-1],
                                           sources, state["gaps"])
                answer, cited, removed = check_citations(draft, sources)
                if removed:
                    warnings = _add(warnings, "A citation was removed because it did not match "
                                              "any source.")
                if researched and not cited:
                    warnings = _add(warnings, "This answer cites no sources, so check it "
                                              "before relying on it.")
            except UnusableReply as problem:
                answer = f"I couldn't write an answer. {problem}"
        message = AIMessage(
            _with_footer(answer, [s for s in sources if s["id"] in cited], warnings),
            # The bare answer, so later prompts don't include the footer.
            additional_kwargs={"answer": answer})
        return {"messages": [message], "warnings": warnings}


# --- the conditional edges ---------------------------------------------------

def after_planner(state: ResearchState) -> str:
    """The planner's decision: look things up, or answer from what we have."""
    return "researcher" if state["route"] == "research" else "responder"


def after_researcher(state: ResearchState) -> str:
    """The researcher's decision: a reply with tool calls means it wants to search."""
    return "tools" if getattr(state["scratchpad"][-1], "tool_calls", None) else "reviewer"


def after_tools(state: ResearchState) -> str:
    """Back to the researcher, unless it has used up its steps for this round."""
    return "researcher" if state["steps"] < MAX_STEPS else "reviewer"


def after_reviewer(state: ResearchState) -> str:
    """The reviewer's decision: another round if there are gaps and a round is left."""
    return "researcher" if state["gaps"] and state["rounds"] < MAX_ROUNDS else "responder"


# --- helpers -----------------------------------------------------------------

def check_citations(text: str, sources: list[Source]) -> tuple[str, list[int], bool]:
    """Remove citations of sources that do not exist.

    Returns the text, the numbers it really cites, and whether anything was removed.
    Code is skipped, so `row[0]` is not mistaken for a citation.
    """
    known, cited, removed = {s["id"] for s in sources}, set(), False

    def check(match: re.Match) -> str:
        nonlocal removed
        numbers = [int(n) for n in match[1].split(",")]
        real = [n for n in numbers if n in known]
        cited.update(real)
        if real == numbers:
            return match[0]
        removed = True
        return match[0].replace(match[1], ", ".join(map(str, real))) if real else ""

    parts = re.split(r"(```.*?```|`[^`\n]*`)", text, flags=re.DOTALL)  # odd parts are code
    parts[::2] = [re.sub(r" ?\[(\d+(?:\s*,\s*\d+)*)\]", check, part) for part in parts[::2]]
    return "".join(parts), sorted(cited), removed


def _is_quoted(quote: str, sources: list[Source]) -> bool:
    """Whether a source contains this text, ignoring line breaks and capitals."""
    def plain(text: str) -> str:
        return " ".join(text.lower().split())
    return any(plain(quote) in plain(s["text"]) for s in sources)


def _with_footer(answer: str, cited: list[Source], warnings: list[str]) -> str:
    if cited:
        answer += "\n\nSources:\n" + "\n".join(
            f"[{s['id']}] {s['title']} - {s['url']}" for s in cited)
    if warnings:
        answer += "\n\nNotes:\n" + _bullets(warnings)
    return answer


def _add(warnings: list[str], new: str) -> list[str]:
    """Add a warning once. Returns a new list, as saved state must not be edited in place."""
    return warnings if new in warnings else [*warnings, new]


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items)
