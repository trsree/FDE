"""Synthesizer: merges parallel specialist answers into one reply."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from snackstack.agents.prompts import SYNTHESIZER_PROMPT
from snackstack.config import llm
from snackstack.logger import setup_logger
from snackstack.state import StackState

logger = setup_logger(__name__)

EMPTY_ANSWER = "Sorry, I couldn't come up with an answer. Could you try again?"


def synthesizer_node(state: StackState) -> dict:
    responses = [
        r.strip() for r in (state.get("menu_response"), state.get("order_response")) if r
    ]

    if not responses:
        answer = EMPTY_ANSWER
    elif len(responses) == 1:
        answer = responses[0]  # single agent: pass through, no extra LLM call
    else:
        logger.info("Merging %d specialist responses", len(responses))
        prompt = (
            f"Customer message: {state.get('user_query', '')}\n\n"
            f"Menu specialist answer:\n{state['menu_response']}\n\n"
            f"Order specialist answer:\n{state['order_response']}"
        )
        merged = llm.invoke([SystemMessage(content=SYNTHESIZER_PROMPT), HumanMessage(prompt)])
        answer = str(merged.content).strip() or "\n\n".join(responses)

    return {"final_answer": answer, "messages": [AIMessage(content=answer)]}
