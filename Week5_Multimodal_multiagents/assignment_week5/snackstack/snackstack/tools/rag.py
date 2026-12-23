"""In-memory ChromaDB vector store over the menu catalog."""

from __future__ import annotations

from functools import lru_cache

from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

from snackstack.config import embeddings
from snackstack.data.menu import MENU_ITEMS
from snackstack.logger import setup_logger

logger = setup_logger(__name__)


def _dietary_label(item: dict) -> str:
    return ", ".join(item["dietary_tags"]) or "none"


def menu_to_documents(items: list[dict] = MENU_ITEMS) -> list[Document]:
    """Turn each dish into one Document; the text is what gets embedded."""
    docs = []
    for item in items:
        text = (
            f"{item['name']} ({item['cuisine']} {item['category']}). "
            f"{item['description']}. Dietary: {_dietary_label(item)}. "
            f"Price: INR {item['price']}. Rating: {item['rating']}."
        )
        metadata = {
            "id": item["id"],
            "name": item["name"],
            "category": item["category"],
            "cuisine": item["cuisine"],
            "price": item["price"],
            "rating": item["rating"],
            "dietary": _dietary_label(item),
            "description": item["description"],
            "available": item["available"],
        }
        docs.append(Document(page_content=text, metadata=metadata, id=item["id"]))
    return docs


@lru_cache(maxsize=1)
def build_vector_store() -> Chroma:
    """Embed the catalog once per process (the store lives in memory)."""
    logger.info("Building menu vector store (%d dishes)", len(MENU_ITEMS))
    return Chroma.from_documents(
        menu_to_documents(),
        embedding=embeddings,
        collection_name="snackstack_menu",
        client_settings=Settings(anonymized_telemetry=False),
    )


def get_retriever(k: int = len(MENU_ITEMS)) -> VectorStoreRetriever:
    """Rank the whole (small) catalog so tools can filter by price or diet afterwards."""
    return build_vector_store().as_retriever(search_kwargs={"k": k})
