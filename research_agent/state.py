"""The state that flows through the graph, and how sources are numbered.

LangGraph saves this state after every node, so it only holds plain dicts, strings
and LangChain messages. That keeps saved conversations easy to load back.
"""

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class Source(TypedDict):
    id: int  # the number used in citations; never changes within a conversation
    title: str
    url: str  # a web address, or "file.md#section" for a local document
    text: str  # the evidence the answer may rely on
    kind: Literal["web", "document"]


class ResearchState(TypedDict, total=False):
    # Kept for the whole conversation.
    messages: Annotated[list[AnyMessage], add_messages]  # what the user sees
    sources: list[Source]

    # Reset by the planner at the start of each question.
    # The scratchpad is separate from `messages` for two reasons: the user never needs
    # to see it, and the hidden reasoning inside it (Gemini and Claude both sign theirs)
    # must go back unchanged to the same prompt, so no other node is given these messages.
    scratchpad: Annotated[list[AnyMessage], add_messages]
    plan: list[str]  # sub-questions
    route: Literal["research", "answer"]  # the planner's decision
    gaps: list[str]  # the reviewer's decision: empty means "enough evidence"
    rounds: int  # research rounds finished for this question
    steps: int  # tool steps taken in the current round
    warnings: list[str]  # problems the reader should know about


def add_sources(existing: list[Source], found: list[dict]) -> tuple[list[Source], list[int]]:
    """Merge new search hits into the numbered source list.

    Returns the new list and the number of each hit. A page that turns up again keeps
    its number, so [2] means the same thing in every answer of a conversation.
    """
    sources = [dict(s) for s in existing]  # copy: the old list belongs to a saved checkpoint
    by_url = {s["url"]: s for s in sources}
    ids = []
    for hit in found:
        source = by_url.get(hit["url"])
        if source is None:
            source = {"id": len(sources) + 1, **hit}
            sources.append(source)
            by_url[hit["url"]] = source
        elif hit["text"] not in source["text"]:
            source["text"] += "\n" + hit["text"]
        ids.append(source["id"])
    return sources, ids
