import os

from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings


EMBEDDING_MODELS = {
    "huggingface": "sentence-transformers/all-MiniLM-L6-v2",
    "openai": "text-embedding-3-small"
}

EMBEDDING_DIMENSIONS = {
    "huggingface": 384,
    "openai": 1536
}


def resolve_provider(provider: str | None = None) -> str:

    load_dotenv()

    provider = provider or os.getenv(
        "EMBEDDING_PROVIDER",
        "huggingface"
    )

    provider = provider.strip().lower()

    if provider not in EMBEDDING_MODELS:
        raise ValueError(
            f"Unsupported embedding provider: {provider}"
        )

    return provider


def get_embedding_dimension(
    provider: str | None = None
) -> int:

    provider = resolve_provider(provider)

    return EMBEDDING_DIMENSIONS[provider]


def create_embeddings(
    provider: str | None = None
) -> Embeddings:

    provider = resolve_provider(provider)

    if provider == "huggingface":

        return HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODELS[provider],
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )

    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY is not configured")

    return OpenAIEmbeddings(
        model=EMBEDDING_MODELS[provider]
    )


def embed_chunks(
    documents: list[Document],
    embeddings: Embeddings
) -> list[list[float]]:

    if not documents:
        return []

    texts = [
        document.page_content
        for document in documents
    ]

    return embeddings.embed_documents(texts)


def embed_query(
    query: str,
    embeddings: Embeddings
) -> list[float]:

    query = query.strip()

    if not query:
        raise ValueError("Query cannot be empty")

    return embeddings.embed_query(query)