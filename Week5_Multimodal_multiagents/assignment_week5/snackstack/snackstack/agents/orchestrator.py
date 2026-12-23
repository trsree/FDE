"""Orchestrator: structured-output routing with parallel Send() dispatch."""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Command, Send
from pydantic import BaseModel, Field

from snackstack.agents._loop import recent
from snackstack.agents.prompts import ORCHESTRATOR_PROMPT
from snackstack.config import llm
from snackstack.logger import setup_logger
from snackstack.state import StackState

logger = setup_logger(__name__)

AgentName = Literal["menu_agent", "order_agent"]


class RouteDecision(BaseModel):
    """Which specialist(s) should handle the latest message."""

    agents: list[AgentName] = Field(
        min_length=1, max_length=2, description="Specialists to run, in any order"
    )
    reasoning: str = Field(description="One short sentence explaining the choice")


router = llm.with_structured_output(RouteDecision)


def route_query(state: StackState) -> RouteDecision:
    """Ask the LLM for a routing decision; default to the menu agent on failure."""
    history = recent(state.get("messages", []))
    try:
        decision = router.invoke([SystemMessage(content=ORCHESTRATOR_PROMPT), *history])
    except Exception:
        logger.exception("Routing failed; defaulting to menu_agent")
        return RouteDecision(agents=["menu_agent"], reasoning="Fallback: routing error")
    # Remove duplicates while keeping order.
    decision.agents = list(dict.fromkeys(decision.agents)) or ["menu_agent"]
    return decision


def orchestrator(state: StackState) -> Command[Literal["menu_agent", "order_agent"]]:
    messages = state.get("messages", [])
    query = state.get("user_query") or next(
        (m.content for m in reversed(messages) if isinstance(m, HumanMessage)), ""
    )
    decision = route_query(state)
    logger.info("Route -> %s (%s)", decision.agents, decision.reasoning)

    payload = {"messages": messages, "user_query": query, "route": decision.agents}
    return Command(
        update={
            "user_query": query,
            "route": decision.agents,
            "menu_response": "",
            "order_response": "",
            "final_answer": "",
        },
        goto=[Send(agent, payload) for agent in decision.agents],
    )
