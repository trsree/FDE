from tests.conftest import requires_openai

pytestmark = requires_openai


def _assistant(answers=()):
    from snackstack.graph import build_graph
    from snackstack.main import SnackStackAssistant

    queue = list(answers)
    asked: list[str] = []

    def fake_input(question: str) -> str:
        asked.append(question)
        return queue.pop(0)

    return SnackStackAssistant(build_graph(), input_fn=fake_input), asked


def test_direct_order_lookup():
    assistant, asked = _assistant()
    answer = assistant.ask("Track order ORD-201")
    assert not asked
    assert "Butter Chicken" in answer
    assert "out for delivery" in answer.lower()


def test_email_lookup():
    assistant, _ = _assistant()
    answer = assistant.ask("Check order by email priya@example.com")
    assert "ORD-201" in answer or "Butter Chicken" in answer


def test_hitl_interrupt_then_resume():
    assistant, asked = _assistant(["It's ORD-202"])
    answer = assistant.ask("Where is my order?")
    assert len(asked) == 1 and "Order ID" in asked[0]
    assert "Margherita Pizza" in answer
    assert "placed" in answer.lower()


def test_hitl_retries_once_on_bad_answer():
    assistant, asked = _assistant(["no idea", "SS205TRK"])
    answer = assistant.ask("Where is my order?")
    assert len(asked) == 2
    assert "Paneer Tikka" in answer


def test_parallel_menu_and_order():
    assistant, asked = _assistant()
    answer = assistant.ask("Pizza options + track ORD-203")
    state = assistant.graph.get_state(assistant.config).values
    assert set(state["route"]) == {"menu_agent", "order_agent"}
    assert state["menu_response"] and state["order_response"]
    assert "Margherita Pizza" in answer
    assert "prepar" in answer.lower()  # "Preparing" / "being prepared"
    assert not asked


def test_multi_turn_memory_and_reset():
    assistant, asked = _assistant()
    assistant.ask("Track order ORD-204")
    follow_up = assistant.ask("When was it delivered?")
    assert not asked  # identifier remembered from the previous turn
    assert "2026-10-07" in follow_up or "19:55" in follow_up or "delivered" in follow_up.lower()

    old_thread = assistant.thread_id
    assistant.reset()
    assert assistant.thread_id != old_thread
    assert assistant.graph.get_state(assistant.config).values == {}


def test_greeting():
    assistant, _ = _assistant()
    answer = assistant.ask("hello")
    state = assistant.graph.get_state(assistant.config).values
    assert state["route"] == ["menu_agent"]
    assert answer
