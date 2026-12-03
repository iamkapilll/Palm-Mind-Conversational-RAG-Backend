import logging
import math
from dataclasses import dataclass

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
    page_number: int | None = None


def retrieve_chunks(
    query: str,
    limit: int | None = None,
    document_ids: list[int] | None = None,
) -> list[RetrievedChunk]:
    """Embed a question and retrieve matching chunks from Qdrant."""

    if limit is not None and limit <= 0:
        raise ValueError("Retrieval limit must be greater than zero.")
    if document_ids is not None and (
        not document_ids or any(document_id <= 0 for document_id in document_ids)
    ):
        raise ValueError("Document filters must contain positive document IDs.")

    query_embeddings = generate_embeddings([query])
    if len(query_embeddings) != 1:
        raise RuntimeError("Failed to generate a query embedding.")

    effective_limit = settings.retrieval_limit if limit is None else limit
    if document_ids is None:
        points = search_embeddings(query_embeddings[0], effective_limit)
    else:
        points = search_embeddings(
            query_embeddings[0],
            effective_limit,
            document_ids=document_ids,
        )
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
            document_id = int(payload["document_id"])
            filename = payload["filename"]
            chunk_index = int(payload["chunk_index"])
            score = float(point.score)
            page_number_value = payload.get("page_number")
            page_number = (
                int(page_number_value) if page_number_value is not None else None
            )
            if (
                document_id <= 0
                or not isinstance(filename, str)
                or not filename.strip()
                or chunk_index < 0
                or not math.isfinite(score)
                or (page_number is not None and page_number < 1)
            ):
                raise ValueError("Retrieved source metadata is invalid.")
            chunks.append(
                RetrievedChunk(
                    document_id=document_id,
                    filename=filename,
                    chunk_index=chunk_index,
                    text=text,
                    score=score,
                    page_number=page_number,
                )
            )
        except (KeyError, TypeError, ValueError, OverflowError):
            logger.warning("Skipping a Qdrant point with malformed retrieval metadata.")

    return chunks


def format_source_reference(chunk: RetrievedChunk) -> str:
    """Build a stable source marker that can be cited by the answer model."""

    reference = f"[document={chunk.document_id}; chunk={chunk.chunk_index}"
    if chunk.page_number is not None:
        reference += f"; page={chunk.page_number}"
    return reference + "]"


def assemble_context(chunks: list[RetrievedChunk]) -> tuple[str, set[str]]:
    """Format retrieved text and return the exact source markers it contains."""

    references = {format_source_reference(chunk) for chunk in chunks}
    context = "\n\n".join(
        f"{format_source_reference(chunk)} {chunk.text}"
        for chunk in chunks
    )
    return context, references
