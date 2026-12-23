"""StateGraph builder and compiler."""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from snackstack.agents import menu_agent, orchestrator, order_agent, synthesizer_node
from snackstack.state import StackState


def build_graph(checkpointer=None):
    """START -> orchestrator -(Send)-> menu/order agents -> synthesizer_node -> END.

    Routing between nodes is done with Command(goto=...), so only the entry and
    exit edges are declared here. The checkpointer is required for interrupt().
    """
    builder = StateGraph(StackState)
    builder.add_node("orchestrator", orchestrator)
    builder.add_node("menu_agent", menu_agent)
    builder.add_node("order_agent", order_agent)
    builder.add_node("synthesizer_node", synthesizer_node)
    builder.add_edge(START, "orchestrator")
    builder.add_edge("synthesizer_node", END)
    return builder.compile(checkpointer=checkpointer or MemorySaver())


graph = build_graph()
