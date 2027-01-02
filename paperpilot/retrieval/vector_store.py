
import os
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient, models

from paperpilot.retrieval.embeddings import (
    EMBEDDING_MODELS,
    resolve_provider,
    get_embedding_dimension,
    embed_chunks,
)


def create_qdrant_client() -> QdrantClient:
    load_dotenv()

    url = os.getenv("QDRANT_URL", "").strip()
    api_key = os.getenv("QDRANT_API_KEY", "").strip()

    if url:
        return QdrantClient(
            url=url,
            api_key=api_key or None,
        )

    path = Path(os.getenv("QDRANT_PATH", "data/qdrant"))
    path.mkdir(parents=True, exist_ok=True)

    return QdrantClient(path=str(path))


def get_collection_name(
    session_id: str,
    provider: str | None = None,
) -> str:
    provider = resolve_provider(provider)

    session_id = session_id.strip()

    if not session_id:
        raise ValueError("Session ID cannot be empty")

    identifier = f"{session_id}:{EMBEDDING_MODELS[provider]}"
    digest = sha256(identifier.encode()).hexdigest()[:32]

    return f"paperpilot_{provider}_{digest}"


def ensure_collection(
    client: QdrantClient,
    session_id: str,
    provider: str | None = None,
) -> str:
    provider = resolve_provider(provider)

    collection_name = get_collection_name(
        session_id, provider
    )

    dimension = get_embedding_dimension(provider)

    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=dimension,
                distance=models.Distance.COSINE,
            ),
        )

    else:
        config = client.get_collection(
            collection_name
        ).config.params.vectors

        if (
            not isinstance(config, models.VectorParams)
            or config.size != dimension
            or config.distance != models.Distance.COSINE
        ):
            raise ValueError(
                "Collection configuration is incompatible"
            )

    return collection_name


def index_documents(
    client: QdrantClient,
    documents: list[Document],
    session_id: str,
    embeddings: Embeddings,
    provider: str | None = None,
) -> list[str]:

    if not documents:
        return []

    provider = resolve_provider(provider)

    collection_name = ensure_collection(
        client, session_id, provider
    )

    vectors = embed_chunks(documents, embeddings)

    dimension = get_embedding_dimension(provider)

    points = []
    ids = []

    for document, vector in zip(
        documents, vectors, strict=True
    ):
        if len(vector) != dimension:
            raise ValueError("Incorrect embedding dimension")

        point_id = str(uuid4())

        points.append(
            models.PointStruct(
                id=point_id,
                vector=vector,
                payload={
                    "page_content": document.page_content,
                    "metadata": document.metadata,
                },
            )
        )

        ids.append(point_id)

    client.upsert(
        collection_name=collection_name,
        points=points,
        wait=True,
    )

    return ids
