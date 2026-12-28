"""The command line: ask questions, watch the graph work, and pick conversations up again."""

import argparse
import sys
from pathlib import Path

import httpx2
from anthropic import CredentialsError
from dotenv import load_dotenv
from langchain_core.exceptions import (
    ModelAPIError, ModelAuthenticationError, ModelConnectionError, ModelRateLimitError,
    ModelTimeoutError)
from langgraph.checkpoint.sqlite import SqliteSaver

from .graph import build_graph
from .tools import TOOLS

PROJECT = Path(__file__).parent.parent
DATABASE = PROJECT / "conversations.sqlite"


def main() -> int:
    parser = argparse.ArgumentParser(prog="research_agent", description=__doc__)
    parser.add_argument("question", nargs="?", help="ask one question and exit")
    parser.add_argument("--thread", default="default",
                        help="name of the conversation to start or continue (default: default)")
    parser.add_argument("--offline", action="store_true",
                        help="use the rule-based stand-in for the model; needs no API key")
    args = parser.parse_args()
    set_up_console()

    with SqliteSaver.from_conn_string(str(DATABASE)) as saver:
        graph = build_graph(make_model(args.offline), checkpointer=saver)
        if args.question:
            return 0 if ask(graph, args.thread, args.question) else 1

        earlier = graph.get_state(thread_config(args.thread)).values.get("messages", [])
        asked = sum(1 for m in earlier if m.type == "human")
        print(f"Conversation '{args.thread}'" + (f", {asked} earlier question(s)" if asked else "")
              + ". Type a question, or 'quit' to leave.")
        while True:
            try:
                question = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if question.lower() in {"quit", "exit"}:
                break
            if question:
                ask(graph, args.thread, question)
    return 0


def set_up_console() -> None:
    load_dotenv(PROJECT / ".env")
    # Web pages contain characters that older Windows consoles cannot print.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def make_model(offline: bool):
    if offline:
        from .offline import OfflineModel
        return OfflineModel()
    from .model import ResearchModel
    try:
        return ResearchModel(TOOLS)
    except Exception as error:  # Gemini checks for a key here, before any question is asked
        raise SystemExit(explain(error)) from None


def thread_config(thread: str) -> dict:
    """LangGraph saves and loads state by this id."""
    return {"configurable": {"thread_id": thread}}


def ask(graph, thread: str, question: str) -> bool:
    """Run one question, showing each node as it works. Returns False if it failed."""
    try:
        for kind, data in graph.stream({"messages": [("user", question)]}, thread_config(thread),
                                       stream_mode=["tasks", "custom", "updates"]):
            if kind == "tasks" and "input" in data:  # a node is starting
                print(f"  {data['name']:<11}", end="", flush=True)
            elif kind == "custom":  # a message sent from inside a node
                print(data, end=" ", flush=True)
            elif kind == "updates":  # a node has finished
                for node, update in data.items():
                    print(describe(node, update))
                    if node == "responder":
                        print(f"\n{update['messages'][0].text}")
    except KeyboardInterrupt:
        print("\nStopped.")
        return False
    except Exception as error:  # nothing below this can recover, so explain and carry on
        print(f"\n\n{explain(error)}")
        return False
    return True


def describe(node: str, update: dict) -> str:
    """One line on what a node decided, so the route through the graph is visible."""
    if node == "planner":
        if update["route"] == "answer":
            return "already covered, answering from saved sources"
        return "needs research:" + "".join(f"\n{'':<15}- {q}" for q in update["plan"])
    if node == "researcher":
        if "scratchpad" not in update:
            return update["warnings"][-1]
        calls = update["scratchpad"][0].tool_calls
        return "calls" + "".join(
            f"\n{'':<15}{c['name']}({c['args'].get('query', c['args'])!r})" for c in calls
        ) if calls else "has finished searching"
    if node == "tools":
        failed = [m.name for m in update["scratchpad"] if m.status == "error"]
        return f"{len(update['sources'])} sources so far" + (
            f"; failed: {', '.join(failed)}" if failed else "")
    if node == "reviewer":
        gaps = update["gaps"]
        return "gaps: " + "; ".join(gaps) if gaps else "enough evidence"
    return "answer ready"


def explain(error: Exception) -> str:
    """Turn a failure to reach the model into something the user can act on."""
    # Providers do not agree on the error type for a missing or wrong key, so check the text too.
    if (isinstance(error, (ModelAuthenticationError, CredentialsError))
            or "api key" in str(error).lower()):
        return ("The model needs a valid API key. Put it in the .env file (see .env.example), "
                "or add --offline to run without a model.")
    if isinstance(error, ModelRateLimitError):
        return ("The model provider is limiting requests. Wait a minute and ask again. "
                "If it keeps happening, today's free allowance may be used up.")
    if isinstance(error, ModelConnectionError):
        return "Could not reach the model. Check the internet connection and ask again."
    if isinstance(error, (ModelAPIError, ModelTimeoutError, httpx2.TimeoutException)):
        return ("The model is overloaded or too slow right now. Ask again in a few minutes, or "
                "name a different one in the .env file (RESEARCH_MODEL).")
    return f"The model call failed ({type(error).__name__}): {error}"
