from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.database.database import get_db
from app.models.document import Document
from app.schemas.document import (
    ChunkingStrategy,
    DocumentUploadResponse,
)
from app.services.chunking_service import chunk_text
from app.services.document_service import extract_text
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
        text = extract_text(
            file_content=file_content,
            file_type=extension.removeprefix("."),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail="Failed to extract text from the document.",
        ) from exc

    if not text.strip():
        raise HTTPException(
            status_code=400,
            detail="No text could be extracted from the document.",
        )

    try:
        chunks = chunk_text(text=text, strategy=chunking_strategy)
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
        )
        db.commit()
        db.refresh(document)
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=503, detail="Vector storage is unavailable.") from exc

    return DocumentUploadResponse(
        document_id=document.id,
        filename=filename,
        file_type=extension.removeprefix("."),
        chunking_strategy=chunking_strategy,
        chunk_count=len(chunks),
        message="Document processed and stored successfully.",
    )
