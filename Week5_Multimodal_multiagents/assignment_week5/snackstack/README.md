# SnackStack: Layered Intelligence for Food

A voice-enabled, multi-agent food delivery assistant built with LangGraph.

```
Voice / Text Input
        |
  orchestrator        structured-output routing (Pydantic RouteDecision)
        |  Send()     parallel dispatch to one or both specialists
   +----+-----+
menu_agent  order_agent   each runs its own tool-calling loop (max 5 iterations)
 (RAG)      (HITL interrupt when no ID is found)
   +----+-----+
        |
 synthesizer_node     pass-through for one answer, LLM merge for two
        |
Voice / Text Output
```

## Setup (Python 3.12)

```bash
uv sync --extra voice          # or: python -m venv .venv && pip install -e ".[voice]" pytest
cp .env.example .env           # add OPENAI_API_KEY
```

## Run

```bash
uv run snackstack              # text in, text out
uv run snackstack --voice-out  # type, hear the reply (OpenAI TTS)
uv run snackstack --voice      # speak (Whisper), hear the reply
uv run snackstack --query "Track order ORD-201"
uv run snackstack --debug      # verbose logs: routes, tool calls, iterations
```

In the REPL, type `reset` to start a new conversation thread, or `quit` to exit.

## Layout

| Path | Role |
|---|---|
| `snackstack/config.py` | `llm` (gpt-4o), `embeddings` (text-embedding-3-small), `openai_client` |
| `snackstack/state.py` | `StackState`: messages, user_query, route, menu_response, order_response, final_answer |
| `snackstack/graph.py` | `build_graph()`: StateGraph + `MemorySaver` checkpointer |
| `snackstack/agents/orchestrator.py` | `RouteDecision` structured output, then `Command(goto=[Send(...)])` |
| `snackstack/agents/_loop.py` | Shared tool-calling loop with a `MAX_TOOL_ITERATIONS` cap |
| `snackstack/agents/menu_agent.py` | Calls `search_menu_catalog` (RAG) |
| `snackstack/agents/order_agent.py` | Regex ID extraction, `interrupt()` when missing, `get_order_status` |
| `snackstack/agents/synthesizer.py` | Merges parallel answers |
| `snackstack/tools/rag.py` | In-memory ChromaDB store over the 8 dishes |
| `snackstack/voice/` | `recorder.py` (sounddevice + Whisper), `speaker.py` (TTS as WAV + sounddevice) |
| `snackstack/main.py` | `SnackStackAssistant.ask()` resumes interrupts with `Command(resume=...)` |

## Tests

```bash
uv run pytest -v
```

The order-tool tests run offline. The menu, routing and graph tests call OpenAI and are
skipped when `OPENAI_API_KEY` is not set. They cover every scenario in the assignment's
testing checklist, including the HITL interrupt → resume flow and the parallel two-agent query.

## Note on the testing checklist

The brief expects *"Indian food under 300"* to return **Paneer Tikka (199)** and **Aglio
e Olio (279)**. Aglio e Olio is listed as **Italian** in the brief's own menu, so this
assistant returns the Indian dishes under Rs 300 instead: **Paneer Tikka (199)** and
**Mango Lassi (99)**.
