"""The tool-calling loop shared by the Menu and Order agents."""

from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from snackstack.config import llm
from snackstack.logger import setup_logger

logger = setup_logger(__name__)

MAX_TOOL_ITERATIONS = 5
RECENT_MESSAGES = 10
FALLBACK_ANSWER = "Sorry, I couldn't finish that request. Could you try rephrasing it?"


def recent(messages: list[BaseMessage], n: int = RECENT_MESSAGES) -> list[BaseMessage]:
    """Last ``n`` conversation messages, to keep multi-turn context but bound tokens."""
    return list(messages[-n:])


def scope_note(state: dict, agent_name: str, other_topic: str) -> list[SystemMessage]:
    """In a parallel turn, tell the agent to leave the other topic to its peer."""
    if len(state.get("route", [])) < 2:
        return []
    return [
        SystemMessage(
            content=f"Another specialist is answering the {other_topic} part of this "
            f"message. As {agent_name}, answer only your part and do not mention the rest."
        )
    ]


def run_tool_loop(
    agent_name: str,
    tools: list[BaseTool],
    messages: list[BaseMessage],
    max_iterations: int = MAX_TOOL_ITERATIONS,
) -> str:
    """Let the LLM call tools until it answers in plain text (or the cap is hit)."""
    llm_with_tools = llm.bind_tools(tools)
    tools_by_name = {t.name: t for t in tools}
    convo = list(messages)

    for iteration in range(1, max_iterations + 1):
        response: AIMessage = llm_with_tools.invoke(convo)
        convo.append(response)
        if not response.tool_calls:
            logger.info("%s answered after %d LLM call(s)", agent_name, iteration)
            return str(response.content).strip()

        for call in response.tool_calls:
            tool = tools_by_name.get(call["name"])
            if tool is None:
                result = f"Unknown tool: {call['name']}"
            else:
                try:
                    result = tool.invoke(call["args"])
                except Exception as error:  # surface tool errors to the LLM, don't crash
                    logger.exception("%s tool %s failed", agent_name, call["name"])
                    result = f"Tool error: {error}"
            convo.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    logger.warning("%s hit MAX_TOOL_ITERATIONS=%d", agent_name, max_iterations)
    return FALLBACK_ANSWER
