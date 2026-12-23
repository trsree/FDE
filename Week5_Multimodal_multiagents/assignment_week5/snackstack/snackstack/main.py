"""CLI entry point: text, voice-out and full voice modes."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from snackstack.logger import setup_logger

logger = setup_logger("snackstack.main")

BANNER = (
    "\nSnackStack - Layered Intelligence for Food\n"
    "Ask about the menu or track an order. Commands: 'reset', 'quit'.\n"
)


def _text_input(question: str) -> str:
    return input(f"\nSnackStack: {question}\nYou: ").strip()


class SnackStackAssistant:
    """Wraps the compiled graph: one thread per conversation, HITL handled in ask()."""

    def __init__(self, graph=None, input_fn: Callable[[str], str] = _text_input):
        if graph is None:
            from snackstack.graph import graph as default_graph

            graph = default_graph
        self.graph = graph
        self.input_fn = input_fn
        self.thread_id = uuid4().hex

    @property
    def config(self) -> dict:
        return {"configurable": {"thread_id": self.thread_id}}

    def ask(self, query: str) -> str:
        result = self.graph.invoke(
            {"messages": [HumanMessage(content=query)], "user_query": query}, self.config
        )
        # Resume as long as some node is paused on interrupt().
        while interrupts := self.graph.get_state(self.config).interrupts:
            payload = interrupts[0].value
            question = payload.get("question", str(payload)) if isinstance(payload, dict) else str(
                payload
            )
            answer = self.input_fn(question)
            result = self.graph.invoke(Command(resume=answer), self.config)
        return result.get("final_answer", "")

    def reset(self) -> None:
        self.thread_id = uuid4().hex
        logger.info("Started a new conversation thread %s", self.thread_id)


def run_loop(
    assistant: SnackStackAssistant,
    read_fn: Callable[[], str],
    say_fn: Callable[[str], None],
) -> None:
    """REPL shared by every mode; read_fn/say_fn decide text vs voice."""
    print(BANNER)
    while True:
        try:
            query = read_fn().strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query:
            continue
        command = query.lower().strip(" .!")
        if command in {"quit", "exit", "bye"}:
            say_fn("Goodbye! Enjoy your meal.")
            break
        if command == "reset":
            assistant.reset()
            say_fn("Fresh start! What can I get you?")
            continue
        try:
            answer = assistant.ask(query)
        except Exception:
            logger.exception("Request failed")
            answer = "Sorry, something went wrong. Please try again."
        logger.debug("Final answer: %s", answer)
        say_fn(answer)


def run_text_loop(assistant: SnackStackAssistant) -> None:
    run_loop(assistant, lambda: input("You: "), lambda text: print(f"\nSnackStack: {text}\n"))


def main() -> None:
    parser = argparse.ArgumentParser(description="SnackStack multi-agent food assistant")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--voice", action="store_true", help="Voice in (Whisper) + voice out (TTS)")
    mode.add_argument("--voice-out", action="store_true", help="Type your query, hear the reply")
    parser.add_argument("--query", help="Run a single query and exit")
    parser.add_argument("--debug", action="store_true", help="Verbose logging")
    args = parser.parse_args()

    setup_logger("snackstack", "DEBUG" if args.debug else None)

    if not (args.voice or args.voice_out):
        assistant = SnackStackAssistant()
        if args.query:
            print(assistant.ask(args.query))
        else:
            run_text_loop(assistant)
        return

    # Voice dependencies are optional, so import them only when needed.
    from snackstack.voice.recorder import listen
    from snackstack.voice.speaker import speak

    def say(text: str) -> None:
        print(f"\nSnackStack: {text}\n")
        speak(text)

    if args.voice:
        def voice_question(question: str) -> str:
            say(question)
            return listen()

        assistant = SnackStackAssistant(input_fn=voice_question)
        read_fn = listen
    else:
        def typed_question(question: str) -> str:
            say(question)
            return input("You: ").strip()

        assistant = SnackStackAssistant(input_fn=typed_question)
        read_fn = lambda: input("You: ")  # noqa: E731

    if args.query:
        say(assistant.ask(args.query))
    else:
        run_loop(assistant, read_fn, say)


if __name__ == "__main__":
    main()
