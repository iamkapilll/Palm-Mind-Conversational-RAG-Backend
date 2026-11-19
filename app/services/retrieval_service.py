from dataclasses import dataclass
import logging

from app.core.config import settings
from app.services.embedding_service import generate_embeddings
from app.services.vector_service import search_embeddings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievedChunk:
    document_id: int
    filename: str
    chunk_index: int
    text: str
    score: float


def retrieve_chunks(query: str, limit: int | None = None) -> list[RetrievedChunk]:
    """Embed a question and retrieve matching chunks from Qdrant."""

    if limit is not None and limit <= 0:
        raise ValueError("Retrieval limit must be greater than zero.")

    query_embeddings = generate_embeddings([query])
    if len(query_embeddings) != 1:
        raise RuntimeError("Failed to generate a query embedding.")

    effective_limit = settings.retrieval_limit if limit is None else limit
    points = search_embeddings(query_embeddings[0], effective_limit)
    chunks: list[RetrievedChunk] = []

    for point in points:
        payload = point.payload or {}
        if not isinstance(payload, dict):
            logger.warning("Skipping a Qdrant point with malformed retrieval metadata.")
            continue
        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        try:
            chunks.append(
                RetrievedChunk(
                    document_id=int(payload.get("document_id", 0)),
                    filename=str(payload.get("filename", "unknown")),
                    chunk_index=int(payload.get("chunk_index", 0)),
                    text=text,
                    score=float(point.score),
                )
            )
        except (TypeError, ValueError, OverflowError):
            logger.warning("Skipping a Qdrant point with malformed retrieval metadata.")

    return chunks
