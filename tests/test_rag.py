import asyncio
import json

import pytest

import rag
from rag import load_documents, search_knowledge


@pytest.fixture
def knowledge_base(monkeypatch, tmp_path):
    monkeypatch.setattr(rag, "CHROMA_PATH", tmp_path)
    rag.build_knowledge_base.cache_clear()
    yield
    rag.build_knowledge_base.cache_clear()


def test_knowledge_has_enough_unique_documents():
    documents = load_documents()

    assert len(documents) >= 8
    assert len({doc.id for doc in documents}) == len(documents)


@pytest.mark.parametrize(
    "query, expected_id",
    [
        ("refund if I cancel the apartment two days before arrival", "apartment-cancellation"),
        ("how many kilograms of checked baggage on Demo Air", "luggage-allowance"),
        ("can I pay in Polish zloty", "payment-methods"),
        ("what does travel insurance cover if my flight is delayed", "travel-insurance"),
        ("Sagrada Familia tickets and other must-see places in Barcelona", "barcelona-sights"),
        ("Barcelona itinerary for 3 days", "barcelona-3-day-route"),
        ("metro ticket prices in Barcelona", "barcelona-transport"),
        ("how to get from El Prat airport to the city centre", "barcelona-airport-transfer"),
        ("is there a tourist tax for hotels in Barcelona", "barcelona-tourist-tax"),
        ("do Ukrainians need a visa to enter Spain", "schengen-entry-ukrainians"),
        ("what is ETIAS and how much does it cost", "ees-etias"),
        ("how much cash can I bring into the EU without declaring it", "eu-customs-allowances"),
        ("what time do people have dinner in Spain and should I tip", "spain-travel-tips"),
        ("must-see sights in Lisbon", "lisbon-sights"),
    ],
)
async def test_search_knowledge_returns_relevant_document(knowledge_base, query, expected_id):
    response = json.loads(await search_knowledge.ainvoke({"query": query}))

    documents = response["data"]["documents"]
    assert len(documents) == rag.TOP_K
    assert documents[0]["id"] == expected_id


def test_search_knowledge_removes_stale_documents(knowledge_base):
    collection = rag.get_knowledge_base()
    collection.add(ids=["removed-doc"], documents=["Old policy"], metadatas=[{"title": "Old", "category": "old", "text": "Old policy"}])
    rag.build_knowledge_base.cache_clear()

    assert "removed-doc" not in rag.get_knowledge_base().get()["ids"]


async def test_parallel_first_searches_share_one_knowledge_base(knowledge_base):
    queries = ["apartment refund", "Demo Air luggage", "payment currencies", "travel insurance"]

    responses = await asyncio.gather(*(search_knowledge.ainvoke({"query": query}) for query in queries))

    assert all(json.loads(response)["status"] == "success" for response in responses)
