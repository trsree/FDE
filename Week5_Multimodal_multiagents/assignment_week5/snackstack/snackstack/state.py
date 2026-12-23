"""Shared graph state."""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class StackState(TypedDict, total=False):
    """State shared by every node.

    The two specialists write to different keys, so parallel branches never
    conflict and no custom reducer is needed. The orchestrator clears both
    responses at the start of each turn.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    user_query: str
    route: list[str]
    menu_response: str
    order_response: str
    final_answer: str
