"""Menu Agent: RAG-powered dish discovery and greetings."""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import SystemMessage
from langgraph.types import Command

from snackstack.agents._loop import recent, run_tool_loop, scope_note
from snackstack.agents.prompts import MENU_AGENT_PROMPT
from snackstack.state import StackState
from snackstack.tools.menu_tools import search_menu_catalog

MENU_TOOLS = [search_menu_catalog]


def menu_agent(state: StackState) -> Command[Literal["synthesizer_node"]]:
    messages = [
        SystemMessage(content=MENU_AGENT_PROMPT),
        *recent(state.get("messages", [])),
        *scope_note(state, "the Menu Agent", "order tracking"),
    ]
    answer = run_tool_loop("menu_agent", MENU_TOOLS, messages)
    return Command(update={"menu_response": answer}, goto="synthesizer_node")
