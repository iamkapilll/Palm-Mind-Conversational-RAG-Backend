from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING

from app.core.config import settings

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

MODEL_NAME = settings.embedding_model


@lru_cache(maxsize=1)
def _get_embedding_model() -> SentenceTransformer:
    """Load the embedding model only when an embedding is first requested."""

    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


def generate_embeddings(chunks: list[str]) -> list[list[float]]:
    """Generate an embedding vector for each text chunk."""

    if not chunks:
        return []

    embeddings = _get_embedding_model().encode(
        chunks,
        convert_to_numpy=True,
    )
    vectors = embeddings.tolist()

    if len(vectors) != len(chunks):
        raise RuntimeError("The embedding model returned an unexpected number of vectors.")
    if any(len(vector) != settings.embedding_dimension for vector in vectors):
        raise RuntimeError(
            "The embedding dimension does not match EMBEDDING_DIMENSION."
        )
    if any(not math.isfinite(float(value)) for vector in vectors for value in vector):
        raise RuntimeError("The embedding model returned a non-finite vector value.")

    return vectors
