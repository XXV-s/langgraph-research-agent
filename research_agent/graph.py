"""Connects the nodes. The architecture diagram shows the same graph as a picture."""

from langgraph.graph import END, START, StateGraph

from . import nodes as n
from .state import ResearchState
from .tools import TOOLS


def build_graph(model, tools=TOOLS, checkpointer=None):
    """Build the agent.

    model: ResearchModel, OfflineModel, or anything with the same four methods.
    checkpointer: where LangGraph saves the state after each node. With one, every
    `thread_id` is a separate conversation that can be picked up again later.
    """
    nodes = n.Nodes(model, tools)
    graph = StateGraph(ResearchState)
    graph.add_node("planner", nodes.planner)
    graph.add_node("researcher", nodes.researcher)
    graph.add_node("tools", nodes.run_tools)
    graph.add_node("reviewer", nodes.reviewer)
    graph.add_node("responder", nodes.responder)

    graph.add_edge(START, "planner")
    # The lists name every possible target, so the graph can be checked and drawn.
    graph.add_conditional_edges("planner", n.after_planner, ["researcher", "responder"])
    graph.add_conditional_edges("researcher", n.after_researcher, ["tools", "reviewer"])
    graph.add_conditional_edges("tools", n.after_tools, ["researcher", "reviewer"])
    graph.add_conditional_edges("reviewer", n.after_reviewer, ["researcher", "responder"])
    graph.add_edge("responder", END)
    return graph.compile(checkpointer=checkpointer)
