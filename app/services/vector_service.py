import uuid

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    PointStruct,
    ScoredPoint,
    VectorParams,
)

from app.core.config import settings


COLLECTION_NAME = settings.qdrant_collection
VECTOR_SIZE = settings.embedding_dimension


qdrant_client = QdrantClient(
    url=settings.qdrant_url,
    api_key=(
        settings.qdrant_api_key
        if settings.qdrant_url.lower().startswith("https://")
        else None
    ),
)


def create_collection() -> None:
    """Create the Qdrant collection if it does not already exist."""

    if COLLECTION_NAME in _collection_names():
        return

    try:
        qdrant_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=VECTOR_SIZE,
                distance=Distance.COSINE,
            ),
        )
    except UnexpectedResponse as exc:
        if exc.status_code != 409 or COLLECTION_NAME not in _collection_names():
            raise


def _collection_names() -> set[str]:
    collections = qdrant_client.get_collections()
    return {collection.name for collection in collections.collections}


def search_embeddings(
    embedding: list[float],
    limit: int = 5,
    document_ids: list[int] | None = None,
) -> list[ScoredPoint]:
    """Return the highest-scoring document chunks for an embedding."""

    query_arguments = {}
    if document_ids is not None:
        query_arguments["query_filter"] = Filter(
            must=[
                FieldCondition(
                    key="document_id",
                    match=MatchAny(any=document_ids),
                )
            ]
        )

    return qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=embedding,
        limit=limit,
        with_payload=True,
        **query_arguments,
    ).points


def store_embeddings(
    embeddings: list[list[float]],
    chunks: list[str],
    document_id: int,
    filename: str,
    chunking_strategy: str,
    page_numbers: list[int | None] | None = None,
) -> None:
    """Store document chunk embeddings and their metadata in Qdrant."""

    if len(embeddings) != len(chunks):
        raise ValueError("Each document chunk must have exactly one embedding.")
    if page_numbers is not None and len(page_numbers) != len(chunks):
        raise ValueError("Each document chunk must have exactly one page number entry.")

    points = []

    for index, (embedding, chunk) in enumerate(zip(embeddings, chunks)):
        payload = {
            "document_id": document_id,
            "filename": filename,
            "chunk_index": index,
            "chunking_strategy": chunking_strategy,
            "text": chunk,
        }
        page_number = page_numbers[index] if page_numbers is not None else None
        if page_number is not None:
            payload["page_number"] = page_number
        points.append(
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"palm-mind:{document_id}:{index}")),
                vector=embedding,
                payload=payload,
            )
        )

    if not points:
        return

    qdrant_client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
    )
