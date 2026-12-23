from langchain_core.documents import Document

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    Language
)


DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200


def chunk_documents(
    documents: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
) -> list[Document]:

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")

    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError(
            "Chunk overlap must be smaller than chunk size"
        )

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True
    )

    markdown_splitter = (
        RecursiveCharacterTextSplitter.from_language(
            language=Language.MARKDOWN,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True
        )
    )

    all_chunks = []

    for document in documents:

        source_type = document.metadata.get("source_type")

        splitter = (
            markdown_splitter
            if source_type == "markdown"
            else text_splitter
        )

        chunks = splitter.split_documents([document])

        for index, chunk in enumerate(chunks):

            chunk.metadata["chunk_index"] = index
            chunk.metadata["chunk_size"] = len(
                chunk.page_content
            )

            all_chunks.append(chunk)

    return all_chunks