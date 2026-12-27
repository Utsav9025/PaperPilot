from unittest.mock import Mock

import pytest

from langchain_core.documents import Document

from paperpilot.retrieval import (
    create_embeddings,
    get_embedding_dimension,
    embed_chunks,
    embed_query
)


def test_huggingface_provider(monkeypatch):

    mock_model = Mock()

    monkeypatch.setenv(
        "EMBEDDING_PROVIDER",
        "huggingface"
    )

    monkeypatch.setattr(
        "paperpilot.retrieval.embeddings.HuggingFaceEmbeddings",
        Mock(return_value=mock_model)
    )

    assert create_embeddings() == mock_model


def test_openai_provider(monkeypatch):

    monkeypatch.setenv(
        "OPENAI_API_KEY",
        "test-api-key"
    )

    mock_model = Mock()

    monkeypatch.setattr(
        "paperpilot.retrieval.embeddings.OpenAIEmbeddings",
        Mock(return_value=mock_model)
    )

    assert create_embeddings("openai") == mock_model


def test_embedding_dimensions():

    assert get_embedding_dimension("huggingface") == 384

    assert get_embedding_dimension("openai") == 1536


def test_invalid_provider():

    with pytest.raises(ValueError):

        create_embeddings("invalid-provider")


def test_embed_chunks():

    documents = [
        Document(page_content="Transformer architecture"),
        Document(page_content="Attention mechanism")
    ]

    embeddings = Mock()

    embeddings.embed_documents.return_value = [
        [0.1, 0.2],
        [0.3, 0.4]
    ]

    vectors = embed_chunks(documents, embeddings)

    assert len(vectors) == 2

    embeddings.embed_documents.assert_called_once_with([
        "Transformer architecture",
        "Attention mechanism"
    ])


def test_embed_query():

    embeddings = Mock()

    embeddings.embed_query.return_value = [
        0.1, 0.2, 0.3
    ]

    assert embed_query("What is RAG?", embeddings) == [
        0.1, 0.2, 0.3
    ]


def test_empty_documents():

    embeddings = Mock()

    assert embed_chunks([], embeddings) == []

    embeddings.embed_documents.assert_not_called()


def test_empty_query():

    with pytest.raises(ValueError):

        embed_query("", Mock())