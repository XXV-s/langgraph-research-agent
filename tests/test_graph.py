"""Every route through the graph, using a scripted model and fake tools (no key, no network)."""

import threading

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from research_agent.graph import build_graph
from research_agent.model import Plan, Review, UnusableReply
from research_agent.nodes import MAX_ROUNDS, MAX_STEPS, check_citations
from research_agent.tools import ToolFailure


class ScriptedModel:
    """Plays back prepared decisions and records what it was shown."""

    def __init__(self, plan=None, research=None, reviews=None, answer="Answer [1]."):
        self.plans = plan or [Plan(quote="", route="research", sub_questions=["q1"])]
        self.turns = research or [call("web_search"), AIMessage("done")]
        self.reviews = reviews or [Review(gaps=[])]
        self.answer = answer
        self.seen = {"plan": [], "research": [], "review": [], "respond": []}

    @staticmethod
    def _next(script, position):
        item = script[min(position, len(script) - 1)]
        if isinstance(item, Exception):
            raise item
        return item

    def plan(self, question, history, sources):
        self.seen["plan"].append((question, list(history), list(sources)))
        return self._next(self.plans, len(self.seen["plan"]) - 1)

    def research(self, scratchpad):
        self.seen["research"].append(list(scratchpad))
        reply = self._next(self.turns, len(self.seen["research"]) - 1)
        return reply.model_copy(update={"id": None})

    def review(self, question, sub_questions, sources):
        self.seen["review"].append(list(sources))
        return self._next(self.reviews, len(self.seen["review"]) - 1)

    def respond(self, question, history, sources, gaps):
        self.seen["respond"].append((question, list(history), list(sources), list(gaps)))
        return self._next([self.answer], 0)


def call(name, args=None, call_id="c1"):
    return AIMessage("", tool_calls=[{"name": name, "args": args or {"query": "x"}, "id": call_id}])


@tool
def web_search(query: str) -> dict:
    """Fake web search."""
    return {"results": [{"title": "Web page", "url": f"https://web/{query}", "text": "web text",
                         "kind": "web"}], "notice": ""}


@tool("web_search")
def broken_web_search(query: str) -> dict:
    """Fake web search that is down."""
    raise ToolFailure("Web search was unavailable.")


@tool
def search_documents(query: str) -> dict:
    """Fake document search."""
    return {"results": [{"title": "Doc", "url": "doc.md", "text": "doc text", "kind": "document"}],
            "notice": ""}


def ask(model, question="What is X?", tools=(web_search, search_documents), graph=None, thread="t"):
    graph = graph or build_graph(model, tools, InMemorySaver())
    config = {"configurable": {"thread_id": thread}}
    path = [name for step in graph.stream({"messages": [("user", question)]}, config,
                                          stream_mode="updates") for name in step]
    return graph.get_state(config).values, path


# --- routes ------------------------------------------------------------------

def test_a_research_question_visits_every_node_in_order():
    state, path = ask(ScriptedModel())
    assert path == ["planner", "researcher", "tools", "researcher", "reviewer", "responder"]
    assert "Answer [1]." in state["messages"][-1].text
    assert "[1] Web page - https://web/x" in state["messages"][-1].text


def test_the_planner_can_skip_research_when_sources_already_cover_the_question():
    model = ScriptedModel(plan=[Plan(quote="", route="answer", sub_questions=[])])
    _, path = ask(model)
    assert path == ["planner", "responder"]


@pytest.mark.parametrize("quote, skips_research", [
    ("Web\n text", True),  # line breaks and capitals do not matter
    ("Fine-tuning costs more.", False),
])
def test_research_is_only_skipped_if_the_quoted_sentence_is_in_a_source(quote, skips_research):
    """Seen live: the planner said the sources covered a question that none of them answered."""
    model = ScriptedModel(plan=[Plan(quote="", route="research", sub_questions=["q1"]),
                                Plan(quote=quote, route="answer", sub_questions=[])])
    graph = build_graph(model, (web_search,), InMemorySaver())
    ask(model, "First?", graph=graph)
    _, path = ask(model, "Second?", graph=graph)
    assert ("researcher" not in path) == skips_research


def test_gaps_send_the_researcher_back_with_the_missing_points():
    model = ScriptedModel(research=[call("web_search"), AIMessage("done"), AIMessage("done")],
                          reviews=[Review(gaps=["cost figures"]), Review(gaps=[])])
    _, path = ask(model)
    assert path.count("reviewer") == 2
    assert "cost figures" in model.seen["research"][-1][-1].text


def test_research_stops_after_the_round_limit_and_the_answer_is_told_what_is_missing():
    model = ScriptedModel(reviews=[Review(gaps=["never found"])])
    _, path = ask(model)
    assert path.count("reviewer") == MAX_ROUNDS
    assert path[-1] == "responder"
    assert model.seen["respond"][0][3] == ["never found"]


def test_a_researcher_that_never_stops_calling_tools_is_cut_off():
    _, path = ask(ScriptedModel(research=[call("web_search")]))
    assert path.count("tools") == MAX_STEPS
    assert path[-1] == "responder"


def test_searches_in_one_step_run_at_the_same_time_and_keep_their_order():
    both_running = threading.Barrier(2, timeout=5)  # breaks if one search waits for the other

    @tool("web_search")
    def waits_for_the_other(query: str) -> dict:
        """Fake."""
        both_running.wait()
        return web_search.invoke({"query": query})

    model = ScriptedModel(research=[AIMessage("", tool_calls=[
        {"name": "web_search", "args": {"query": q}, "id": q} for q in ("a", "b")]),
        AIMessage("done")])
    state, _ = ask(model, tools=(waits_for_the_other,))
    assert [(s["id"], s["url"]) for s in state["sources"]] == [(1, "https://web/a"),
                                                               (2, "https://web/b")]
    assert [m.tool_call_id for m in model.seen["research"][-1][-2:]] == ["a", "b"]


# --- errors ------------------------------------------------------------------

def test_when_web_search_is_down_the_answer_uses_documents_and_says_so():
    both = AIMessage("", tool_calls=[
        {"name": "web_search", "args": {"query": "x"}, "id": "a"},
        {"name": "search_documents", "args": {"query": "x"}, "id": "b"}])
    model = ScriptedModel(research=[both, AIMessage("done")])
    state, _ = ask(model, tools=(broken_web_search, search_documents))
    answer = state["messages"][-1].text
    assert "[1] Doc - doc.md" in answer
    assert "Web search was unavailable." in answer
    replies = model.seen["research"][-1][-2:]
    assert [r.status for r in replies] == ["error", "success"]
    # Without this the model kept calling the broken tool and used up its free requests.
    assert "Do not call web_search again" in replies[0].text


def test_with_no_sources_at_all_it_says_so_instead_of_answering_from_memory():
    model = ScriptedModel()
    state, _ = ask(model, tools=(broken_web_search,))
    assert model.seen["respond"] == []
    assert "couldn't find any sources" in state["messages"][-1].text


@pytest.mark.parametrize("bad_call", [call("no_such_tool"), call("web_search", {"wrong": 1})])
def test_a_bad_tool_call_gets_an_error_reply_and_the_turn_continues(bad_call):
    model = ScriptedModel(research=[bad_call, call("search_documents"), AIMessage("done")])
    state, _ = ask(model)
    assert model.seen["research"][1][-1].status == "error"
    assert "[1] Doc" in state["messages"][-1].text


@pytest.mark.parametrize("crash", [PermissionError("secret path"), KeyError("title")])
def test_a_tool_that_crashes_does_not_stop_the_turn(crash):
    @tool("web_search")
    def crashing(query: str) -> dict:
        """Fake."""
        raise crash

    model = ScriptedModel(research=[call("web_search"), call("search_documents"), AIMessage("ok")])
    state, _ = ask(model, tools=(crashing, search_documents))
    assert "web_search stopped working" in state["messages"][-1].text


def test_an_unusable_plan_falls_back_to_researching_the_question_itself():
    state, path = ask(ScriptedModel(plan=[UnusableReply("bad json")]), "What is X?")
    assert "researcher" in path
    assert state["plan"] == ["What is X?"]


def test_an_unusable_review_counts_as_enough_evidence():
    _, path = ask(ScriptedModel(reviews=[UnusableReply("bad json")]))
    assert path.count("reviewer") == 1 and path[-1] == "responder"


def test_a_refused_research_step_still_reaches_an_answer():
    state, path = ask(ScriptedModel(research=[UnusableReply("The model declined.")]))
    assert path[-1] == "responder"
    assert "The model declined." in state["messages"][-1].text


def test_a_refused_answer_is_reported():
    state, _ = ask(ScriptedModel(answer=UnusableReply("The model declined.")))
    assert "The model declined." in state["messages"][-1].text


# --- citations ---------------------------------------------------------------

SOURCES = [{"id": 1}, {"id": 2}]


@pytest.mark.parametrize("text, expected, cited, removed", [
    ("Fact [1]. More [2][1].", "Fact [1]. More [2][1].", [1, 2], False),
    ("Made up [7].", "Made up.", [], True),
    ("Mixed [1, 9].", "Mixed [1].", [1], True),
    ("Use `row[0]` here [2].", "Use `row[0]` here [2].", [2], False),
    ("```\na[5] = 1\n```\nSee [1].", "```\na[5] = 1\n```\nSee [1].", [1], False),
])
def test_check_citations(text, expected, cited, removed):
    assert check_citations(text, SOURCES) == (expected, cited, removed)


def test_an_invented_citation_is_removed_and_the_reader_is_told():
    state, _ = ask(ScriptedModel(answer="True [1]. Invented [42]."))
    answer = state["messages"][-1].text
    assert "[42]" not in answer and "did not match any source" in answer


def test_an_answer_without_citations_carries_a_warning():
    state, _ = ask(ScriptedModel(answer="Trust me."))
    assert "cites no sources" in state["messages"][-1].text


# --- memory ------------------------------------------------------------------

def test_a_conversation_survives_closing_the_program(tmp_path):
    database = str(tmp_path / "saved.sqlite")
    with SqliteSaver.from_conn_string(database) as saver:
        ask(ScriptedModel(), "First?", graph=build_graph(ScriptedModel(), (web_search,), saver))

    # A new connection and a new graph, as after a restart.
    later = ScriptedModel(plan=[Plan(quote="", route="answer", sub_questions=[])])
    with SqliteSaver.from_conn_string(database) as saver:
        state, path = ask(later, "Second?", graph=build_graph(later, (web_search,), saver))
    question, history, sources = later.seen["plan"][0]
    assert question == "Second?"
    assert [m.text for m in history][0] == "First?"
    assert sources[0]["id"] == 1 and sources[0]["url"] == "https://web/x"
    assert path == ["planner", "responder"]
    assert len(state["messages"]) == 4


def test_conversations_do_not_see_each_other():
    model = ScriptedModel()
    graph = build_graph(model, (web_search,), InMemorySaver())
    ask(model, "One", graph=graph, thread="a")
    ask(model, "Two", graph=graph, thread="b")
    assert model.seen["plan"][1][1] == []


def test_working_notes_and_warnings_are_cleared_for_each_question():
    model = ScriptedModel(research=[AIMessage("done")])
    graph = build_graph(model, (web_search,), InMemorySaver())
    ask(model, "One", graph=graph)
    ask(model, "Two", graph=graph)
    second = model.seen["research"][-1]
    assert len(second) == 1 and "Two" in second[0].text and "One" not in second[0].text
