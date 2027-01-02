
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document
from qdrant_client import QdrantClient

from paperpilot.retrieval.vector_store import (
    get_collection_name,
    ensure_collection,
    index_documents,
)


@pytest.fixture
def client():
    qdrant = QdrantClient(":memory:")
    yield qdrant
    qdrant.close()


def test_collection_names():
    name1 = get_collection_name("session1", "huggingface")
    name2 = get_collection_name("session2", "huggingface")
    name3 = get_collection_name("session1", "openai")

    assert name1 != name2
    assert name1 != name3
    assert name1 == get_collection_name(
        "session1", "huggingface"
    )


def test_ensure_collection(client):
    name = ensure_collection(
        client, "session1", "huggingface"
    )

    assert client.collection_exists(name)

    same_name = ensure_collection(
        client, "session1", "huggingface"
    )

    assert name == same_name


def test_index_documents(client):
    documents = [
        Document(
            page_content="Transformers use attention.",
            metadata={"source": "paper.pdf", "page": 1},
        )
    ]

    embeddings = Mock()
    embeddings.embed_documents.return_value = [
        [1.0] + [0.0] * 383
    ]

    ids = index_documents(
        client,
        documents,
        "session1",
        embeddings,
        "huggingface",
    )

    collection_name = get_collection_name(
        "session1", "huggingface"
    )

    assert len(ids) == 1

    assert client.count(
        collection_name=collection_name,
        exact=True,
    ).count == 1

    records = client.retrieve(
        collection_name=collection_name,
        ids=ids,
        with_payload=True,
    )

    assert records[0].payload["page_content"] == (
        "Transformers use attention."
    )

    assert records[0].payload["metadata"]["source"] == (
        "paper.pdf"
    )


def test_empty_documents(client):
    embeddings = Mock()

    ids = index_documents(
        client,
        [],
        "session1",
        embeddings,
        "huggingface",
    )

    assert ids == []
    embeddings.embed_documents.assert_not_called()
