from sentence_transformers import SentenceTransformer

from app.core.config import settings

MODEL_NAME = settings.embedding_model

embedding_model = SentenceTransformer(MODEL_NAME)


def generate_embeddings(chunks: list[str]) -> list[list[float]]:
    """Generate an embedding vector for each text chunk."""

    embeddings = embedding_model.encode(
        chunks,
        convert_to_numpy=True,
    )

    return embeddings.tolist()