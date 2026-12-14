import json

import pytest

import rag
from rag import load_documents, search_knowledge


@pytest.fixture
def knowledge_base(monkeypatch, tmp_path):
    monkeypatch.setattr(rag, "CHROMA_PATH", tmp_path)
    rag.get_knowledge_base.cache_clear()
    yield
    rag.get_knowledge_base.cache_clear()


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
    ],
)
def test_search_knowledge_returns_relevant_document(knowledge_base, query, expected_id):
    response = json.loads(search_knowledge.invoke({"query": query}))

    documents = response["output"]["documents"]
    assert len(documents) == rag.TOP_K
    assert documents[0]["id"] == expected_id


def test_search_knowledge_removes_stale_documents(knowledge_base):
    collection = rag.get_knowledge_base()
    collection.add(ids=["removed-doc"], documents=["Old policy"], metadatas=[{"title": "Old", "category": "old", "text": "Old policy"}])
    rag.get_knowledge_base.cache_clear()

    assert "removed-doc" not in rag.get_knowledge_base().get()["ids"]
