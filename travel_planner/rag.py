import asyncio
import functools
import json
import threading
from pathlib import Path

import chromadb
from langchain.tools import tool

from schemas import KnowledgeDocument, SearchKnowledgeRequest, SearchKnowledgeResponse
from tools import error_json, to_json

ROOT = Path(__file__).resolve().parents[1]
CHROMA_PATH = ROOT / "chroma_db"
KNOWLEDGE_PATH = Path(__file__).resolve().parent / "data" / "knowledge.json"
COLLECTION_NAME = "agency_knowledge"
TOP_K = 3

_init_lock = threading.Lock()


def load_documents() -> list[KnowledgeDocument]:
    with open(KNOWLEDGE_PATH, encoding="utf-8") as fin:
        return [KnowledgeDocument(**item) for item in json.load(fin)]


def get_knowledge_base():
    with _init_lock:
        return build_knowledge_base()


@functools.cache
def build_knowledge_base():
    collection = chromadb.PersistentClient(path=str(CHROMA_PATH)).get_or_create_collection(COLLECTION_NAME)
    documents = load_documents()

    stale_ids = set(collection.get()["ids"]) - {doc.id for doc in documents}
    if stale_ids:
        collection.delete(ids=list(stale_ids))

    collection.upsert(
        ids=[doc.id for doc in documents],
        documents=[f"{doc.title}. {doc.text}" for doc in documents],
        metadatas=[{"title": doc.title, "category": doc.category, "text": doc.text} for doc in documents],
    )
    return collection


@tool(args_schema=SearchKnowledgeRequest)
async def search_knowledge(query: str) -> str:
    """
    Search the travel agency's knowledge base of curated documents. Prefer it to search_web for these topics:

    - the agency's own rules (the only source, authoritative): apartment and flight booking,
      cancellation and refund policy, partner-airline (Demo Air, Mock Airlines) luggage allowance,
      payment methods and currencies, documents needed for a booking, travel insurance,
      loyalty discounts, apartment standards, check-in times and customer support;
    - city guides for Barcelona (top sights, a 3-day route, public transport, airport transfer,
      tourist tax) and Lisbon (top sights and transport);
    - entry rules for Ukrainian citizens to Spain and the Schengen area (visa-free 90/180 days,
      documents at the border, EES, ETIAS) and EU customs allowances;
    - practical tips for travelling in Spain (meal times, tipping, safety, emergency number).
    For other cities, events and news use search_web. Do not use it for weather, finding
    apartments or flights, currency conversion or budgets: other tools do that.
    Example: query="refund if I cancel an apartment 2 days before check-in".
    """
    try:
        found = await asyncio.to_thread(
            lambda: get_knowledge_base().query(query_texts=[query], n_results=TOP_K)
        )
    except Exception as error:
        return error_json("search_knowledge", f"Knowledge base is unavailable: {error}")

    documents = [
        KnowledgeDocument(id=doc_id, **metadata)
        for doc_id, metadata in zip(found["ids"][0], found["metadatas"][0])
    ]
    return to_json("search_knowledge", SearchKnowledgeResponse(documents=documents))
