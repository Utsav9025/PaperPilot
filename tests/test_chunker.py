import pytest

from langchain_core.documents import Document

from paperpilot.ingestion import (
    load_document,
    chunk_documents
)


def test_chunk_size():

    document = Document(
        page_content="RAG is a retrieval technique. " * 100
    )

    chunks = chunk_documents(
        [document],
        chunk_size=100,
        chunk_overlap=20
    )

    assert len(chunks) > 1

    assert all(
        len(chunk.page_content) <= 100
        for chunk in chunks
    )


def test_metadata_preservation():

    document = Document(
        page_content="Research paper content. " * 50,
        metadata={
            "source": "paper.pdf",
            "page": 5,
            "source_type": "pdf"
        }
    )

    chunks = chunk_documents(
        [document],
        chunk_size=100,
        chunk_overlap=20
    )

    for index, chunk in enumerate(chunks):

        assert chunk.metadata["page"] == 5

        assert chunk.metadata["source"] == "paper.pdf"

        assert chunk.metadata["chunk_index"] == index

        assert "start_index" in chunk.metadata

        assert chunk.metadata["chunk_size"] == len(
            chunk.page_content
        )


def test_chunk_overlap():

    document = Document(
        page_content="abcdefghijklmnopqrstuvwxyz"
    )

    chunks = chunk_documents(
        [document],
        chunk_size=10,
        chunk_overlap=3
    )

    assert chunks[0].page_content[-3:] == (
        chunks[1].page_content[:3]
    )

    assert chunks[1].metadata["start_index"] == 7


def test_invalid_chunk_overlap():

    with pytest.raises(ValueError):

        chunk_documents(
            [],
            chunk_size=100,
            chunk_overlap=150
        )


def test_markdown_pipeline(tmp_path):

    path = tmp_path / "sample.md"

    path.write_text(
        "# Introduction\n\n"
        + "Retrieval augmented generation. " * 30,
        encoding="utf-8"
    )

    documents = load_document(path)

    chunks = chunk_documents(
        documents,
        chunk_size=100,
        chunk_overlap=20
    )

    assert len(chunks) > 1

    assert all(
        chunk.metadata["source_type"] == "markdown"
        for chunk in chunks
    )