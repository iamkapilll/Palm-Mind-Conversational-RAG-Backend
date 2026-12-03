import logging
from hashlib import sha256

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.database import get_db
from app.models.document import Document
from app.schemas.document import (
    ChunkingStrategy,
    DocumentUploadResponse,
)
from app.services.chunking_service import chunk_text
from app.services.document_service import extract_pages
from app.services.embedding_service import generate_embeddings
from app.services.vector_service import (
    create_collection,
    store_embeddings,
)


router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)


ALLOWED_EXTENSIONS = {".pdf", ".txt"}
MAX_FILENAME_LENGTH = 255
logger = logging.getLogger(__name__)


def _upload_response(document: Document, message: str) -> DocumentUploadResponse:
    return DocumentUploadResponse(
        document_id=document.id,
        filename=document.filename,
        file_type=document.file_type,
        chunking_strategy=document.chunking_strategy,
        chunk_count=document.chunk_count,
        message=message,
    )


def _find_document_by_fingerprint(db: Session, content_sha256: str) -> Document | None:
    try:
        return db.scalar(
            select(Document).where(Document.content_sha256 == content_sha256)
        )
    except Exception as exc:
        logger.exception("Document fingerprint lookup failed.")
        raise HTTPException(
            status_code=503,
            detail="Document metadata is unavailable.",
        ) from exc


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
)
async def upload_document(
    file: UploadFile = File(...),
    chunking_strategy: ChunkingStrategy = Form("recursive"),
    db: Session = Depends(get_db),
) -> DocumentUploadResponse:
    """Upload, process, embed, and store a document."""

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is missing.",
        )

    filename = file.filename
    if len(filename) > MAX_FILENAME_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"Filename must be {MAX_FILENAME_LENGTH} characters or fewer.",
        )

    extension = f".{filename.lower().rsplit('.', 1)[-1]}"

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are supported.",
        )

    file_content = await file.read()

    if not file_content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )

    try:
        pages = extract_pages(
            file_content=file_content,
            file_type=extension.removeprefix("."),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail="Failed to extract text from the document.",
        ) from exc

    text = "\n".join(page_text for _, page_text in pages)
    if not text.strip():
        raise HTTPException(
            status_code=400,
            detail="No text could be extracted from the document.",
        )

    content_sha256 = sha256(
        extension.encode("utf-8") + b"\0" + file_content
    ).hexdigest()
    existing_document = _find_document_by_fingerprint(db, content_sha256)
    if existing_document is not None:
        return _upload_response(existing_document, "Document already ingested.")

    try:
        chunks: list[str] = []
        page_numbers: list[int | None] = []
        for page_number, page_text in pages:
            page_chunks = chunk_text(
                text=page_text,
                strategy=chunking_strategy,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
            chunks.extend(page_chunks)
            page_numbers.extend([page_number] * len(page_chunks))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not chunks:
        raise HTTPException(status_code=400, detail="No chunks could be created from the document.")

    try:
        embeddings = generate_embeddings(chunks)
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Failed to generate embeddings.") from exc

    document = Document(
        filename=filename,
        file_type=extension.removeprefix("."),
        chunking_strategy=chunking_strategy,
        chunk_count=len(chunks),
        content_sha256=content_sha256,
    )

    try:
        db.add(document)
        db.flush()
        create_collection()
        store_embeddings(
            embeddings=embeddings,
            chunks=chunks,
            document_id=document.id,
            filename=filename,
            chunking_strategy=chunking_strategy,
            page_numbers=page_numbers,
        )
        db.commit()
        db.refresh(document)
    except IntegrityError as exc:
        db.rollback()
        duplicate = _find_document_by_fingerprint(db, content_sha256)
        if duplicate is not None:
            return _upload_response(duplicate, "Document already ingested.")
        raise HTTPException(
            status_code=503,
            detail="Document metadata is unavailable.",
        ) from exc
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=503, detail="Vector storage is unavailable.") from exc

    return _upload_response(document, "Document processed and stored successfully.")
