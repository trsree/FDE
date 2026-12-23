"""Menu search tool backed by the RAG retriever."""

from __future__ import annotations

from langchain_core.tools import tool

from snackstack.logger import setup_logger
from snackstack.tools.rag import get_retriever

logger = setup_logger(__name__)

MAX_RESULTS = 5


@tool
def search_menu_catalog(
    query: str,
    max_price: int | None = None,
    cuisine: str | None = None,
    dietary: str | None = None,
) -> list[dict]:
    """Search the SnackStack menu by meaning.

    Args:
        query: What the customer wants, e.g. "spicy pasta" or "something light".
        max_price: Optional upper price limit in INR (inclusive).
        cuisine: Optional cuisine filter, e.g. "Indian", "Italian", "American", "Fusion".
        dietary: Optional dietary filter: "vegan", "vegetarian" or "gluten-free".
    """
    docs = get_retriever().invoke(query)
    results = []
    for doc in docs:
        meta = doc.metadata
        if max_price is not None and meta["price"] > max_price:
            continue
        if cuisine and meta["cuisine"].lower() != cuisine.strip().lower():
            continue
        if dietary and dietary.strip().lower() not in meta["dietary"].lower():
            continue
        results.append(
            {
                "name": meta["name"],
                "cuisine": meta["cuisine"],
                "category": meta["category"],
                "price_inr": meta["price"],
                "rating": meta["rating"],
                "dietary": meta["dietary"],
                "description": meta["description"],
                "available": meta["available"],
            }
        )
    # Hard filters may legitimately keep more than MAX_RESULTS; plain searches stay short.
    filtered = any(v is not None for v in (max_price, cuisine, dietary))
    results = results if filtered else results[:MAX_RESULTS]
    logger.info(
        "search_menu_catalog(query=%r, max_price=%s, cuisine=%s, dietary=%s) -> %d hits",
        query, max_price, cuisine, dietary, len(results),
    )
    return results
