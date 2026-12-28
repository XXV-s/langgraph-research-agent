"""The recorded demo: a multi-step question, a follow-up, a restart, and a failure.

    python demo.py              uses Gemini (needs a free API key)
    python demo.py --offline    uses the rule-based stand-in
    add --no-pause to run straight through
"""

import sys
import tempfile
from pathlib import Path

print("Starting...", flush=True)  # the imports below can take 10 to 20 seconds the first time

from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver

from research_agent.cli import ask, make_model, set_up_console
from research_agent.graph import build_graph
from research_agent.tools import ToolFailure, search_documents


@tool("web_search")
def web_search_that_is_down(query: str) -> dict:
    """Search the public web. Use for current facts, figures and recent developments."""
    raise ToolFailure("Web search was unavailable.")


def scene(title: str, question: str) -> str:
    if "--no-pause" not in sys.argv:
        input("\nPress Enter to begin..." if title.startswith("1") else
              "\nPress Enter for the next part...")
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}\nYou: {question}\n")
    return question


def main() -> None:
    set_up_console()
    model = make_model("--offline" in sys.argv)
    # A fresh database each run, so the demo always starts with an empty memory.
    with tempfile.TemporaryDirectory() as folder:
        database = str(Path(folder) / "demo.sqlite")

        with SqliteSaver.from_conn_string(database) as saver:
            graph = build_graph(model, checkpointer=saver)
            ask(graph, "demo", scene(
                "1. A multi-step question: the planner splits it and both tools are called",
                "What is retrieval-augmented generation, and when would you pick it over "
                "fine-tuning?"))

        # The first graph and its database connection are gone. Only the file is left.
        with SqliteSaver.from_conn_string(database) as saver:
            graph = build_graph(model, checkpointer=saver)
            ask(graph, "demo", scene(
                "2. After a restart: the follow-up only makes sense if the state was saved",
                "Which of those costs more to keep up to date?"))

            graph = build_graph(model, [web_search_that_is_down, search_documents], saver)
            # A new conversation, so the saved sources cannot answer this without a search.
            ask(graph, "demo-failure", scene(
                "3. Web search is switched off on purpose: the agent carries on and says so",
                "How does hybrid search work, and which vector databases support it today?"))


if __name__ == "__main__":
    main()
