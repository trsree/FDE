import pytest
from langchain_core.messages import HumanMessage

from tests.conftest import requires_openai

pytestmark = requires_openai


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("hi", {"menu_agent"}),
        ("Show me vegan dishes", {"menu_agent"}),
        ("Indian food under 300", {"menu_agent"}),
        ("Track order ORD-201", {"order_agent"}),
        ("Where is my order?", {"order_agent"}),
        ("Check order by email priya@example.com", {"order_agent"}),
        ("Pizza options + track ORD-203", {"menu_agent", "order_agent"}),
    ],
)
def test_orchestrator_routes(query, expected):
    from snackstack.agents.orchestrator import orchestrator

    command = orchestrator({"messages": [HumanMessage(query)], "user_query": query})
    assert set(command.update["route"]) == expected
    assert {send.node for send in command.goto} == expected
