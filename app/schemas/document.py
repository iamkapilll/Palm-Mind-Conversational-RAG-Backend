from typing import Literal

from pydantic import BaseModel


ChunkingStrategy = Literal["fixed", "recursive"]


class DocumentUploadResponse(BaseModel):
    """Response returned after processing a document."""

    document_id: int
    filename: str
    file_type: str
    chunking_strategy: ChunkingStrategy
    chunk_count: int
    message: str