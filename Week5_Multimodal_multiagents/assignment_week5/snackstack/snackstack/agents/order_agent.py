"""Order Agent: order lookup with human-in-the-loop for missing identifiers."""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Command, interrupt

from snackstack.agents._loop import recent, run_tool_loop, scope_note
from snackstack.agents.prompts import ORDER_AGENT_PROMPT
from snackstack.logger import setup_logger
from snackstack.state import StackState
from snackstack.tools.order_tools import extract_identifier, get_order_status

logger = setup_logger(__name__)

ORDER_TOOLS = [get_order_status]
MAX_ID_PROMPTS = 2
ID_QUESTION = (
    "I can check that for you! Please share your Order ID (e.g. ORD-201), "
    "Tracking ID (e.g. SS201TRK) or the email used for the order."
)
RETRY_QUESTION = (
    "Sorry, I couldn't spot an Order ID, Tracking ID or email in that. Could you try again?"
)


def _identifier_from_history(state: StackState) -> str | None:
    """Look in the latest few customer messages, newest first (supports follow-ups)."""
    human_texts = [
        str(m.content) for m in state.get("messages", []) if isinstance(m, HumanMessage)
    ]
    for text in reversed(human_texts[-3:]):
        if identifier := extract_identifier(text):
            return identifier
    return None


def order_agent(state: StackState) -> Command[Literal["synthesizer_node"]]:
    # NOTE: after Command(resume=...) LangGraph re-runs this node from the top, so
    # everything before interrupt() must be cheap and side-effect free (no LLM calls).
    identifier = _identifier_from_history(state)
    supplied: list[str] = []

    for attempt in range(MAX_ID_PROMPTS):
        if identifier:
            break
        logger.info("No order identifier found; asking the customer (HITL)")
        answer = interrupt({"question": ID_QUESTION if attempt == 0 else RETRY_QUESTION})
        supplied.append(str(answer))
        identifier = extract_identifier(str(answer))

    if not identifier:
        reply = (
            "I still couldn't find an Order ID, Tracking ID or email, so I can't look "
            "up the order yet. Share one whenever you're ready!"
        )
        return Command(
            update={"order_response": reply, "messages": [HumanMessage(s) for s in supplied]},
            goto="synthesizer_node",
        )

    logger.info("Order identifier: %s", identifier)
    messages = [
        SystemMessage(content=ORDER_AGENT_PROMPT),
        *recent(state.get("messages", [])),
        *[HumanMessage(s) for s in supplied],
        SystemMessage(content=f"Identifier extracted from the conversation: {identifier}"),
        *scope_note(state, "the Order Agent", "menu / food recommendation"),
    ]
    reply = run_tool_loop("order_agent", ORDER_TOOLS, messages)
    return Command(
        # Persist what the customer typed at the prompt so later turns remember it.
        update={"order_response": reply, "messages": [HumanMessage(s) for s in supplied]},
        goto="synthesizer_node",
    )
