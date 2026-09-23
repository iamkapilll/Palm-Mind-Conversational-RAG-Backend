from dataclasses import dataclass

from app.core.config import settings
from app.services.embedding_service import generate_embeddings
from app.services.vector_service import search_embeddings


@dataclass(frozen=True)
class RetrievedChunk:
    document_id: int
    filename: str
    chunk_index: int
    text: str
    score: float


def retrieve_chunks(query: str, limit: int | None = None) -> list[RetrievedChunk]:
    """Embed a question and retrieve matching chunks from Qdrant."""

    query_embedding = generate_embeddings([query])[0]
    points = search_embeddings(query_embedding, limit or settings.retrieval_limit)
    chunks: list[RetrievedChunk] = []

    for point in points:
        payload = point.payload or {}
        text = payload.get("text")
        if not text:
            continue
        chunks.append(
            RetrievedChunk(
                document_id=int(payload.get("document_id", 0)),
                filename=str(payload.get("filename", "unknown")),
                chunk_index=int(payload.get("chunk_index", 0)),
                text=str(text),
                score=float(point.score),
            )
        )

    return chunks