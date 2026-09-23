from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database.database import get_db
from app.schemas.chat import BookingResponse, ChatRequest, ChatResponse, Source
from app.services.booking_service import BookingData, create_booking
from app.services.llm_service import extract_booking, generate_answer
from app.services.memory_service import append_message, get_history
from app.services.retrieval_service import retrieve_chunks

router = APIRouter(
    prefix="/chat",
    tags=["Chat"],
)


@router.post("", response_model=ChatResponse)
def chat(request: ChatRequest, db: Session = Depends(get_db)) -> ChatResponse:
    """Answer a question with retrieved context and conversation memory."""

    try:
        history = get_history(request.conversation_id)
        booking = None
        booking_data = extract_booking(request.message)

        if booking_data is not None:
            required_fields = ("name", "email", "interview_date", "interview_time")
            missing_fields = [field for field in required_fields if not booking_data.get(field)]
            if missing_fields:
                answer = "Please provide: " + ", ".join(missing_fields) + "."
                append_message(request.conversation_id, "user", request.message)
                append_message(request.conversation_id, "assistant", answer)
                return ChatResponse(answer=answer)
            try:
                booking = create_booking(db, BookingData.model_validate(booking_data))
            except ValueError:
                answer = "The booking details were invalid. Please check the name, email, date, and time."
                append_message(request.conversation_id, "user", request.message)
                append_message(request.conversation_id, "assistant", answer)
                return ChatResponse(answer=answer)

        chunks = retrieve_chunks(request.message)
        context = "\n\n".join(
            f"[{chunk.filename}#{chunk.chunk_index}] {chunk.text}"
            for chunk in chunks
        ) or "No relevant document context was found."
        answer = generate_answer(request.message, history, context)
        append_message(request.conversation_id, "user", request.message)
        append_message(request.conversation_id, "assistant", answer)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Chat dependencies are unavailable.") from exc

    return ChatResponse(
        answer=answer,
        sources=[
            Source(
                document_id=chunk.document_id,
                filename=chunk.filename,
                chunk_index=chunk.chunk_index,
                score=chunk.score,
            )
            for chunk in chunks
        ],
        booking=(
            BookingResponse(
                id=booking.id,
                name=booking.name,
                email=booking.email,
                interview_date=booking.interview_date,
                interview_time=booking.interview_time,
            )
            if booking
            else None
        ),
    )