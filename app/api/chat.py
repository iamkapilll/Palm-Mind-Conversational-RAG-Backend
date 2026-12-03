import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database.database import get_db
from app.schemas.chat import BookingResponse, ChatRequest, ChatResponse, Source
from app.services.booking_service import BookingData, create_booking
from app.services.llm_service import (
    INSUFFICIENT_EVIDENCE_ANSWER,
    extract_booking,
    generate_answer,
)
from app.services.memory_service import (
    append_message,
    clear_booking_state,
    get_booking_state,
    get_history,
    set_booking_state,
)
from app.services.retrieval_service import assemble_context, retrieve_chunks

router = APIRouter(
    prefix="/chat",
    tags=["Chat"],
)
logger = logging.getLogger(__name__)


@router.post("", response_model=ChatResponse)
def chat(request: ChatRequest, db: Session = Depends(get_db)) -> ChatResponse:
    """Answer a question with retrieved context and conversation memory."""

    try:
        history = get_history(request.conversation_id)
        booking = None
        previous_booking_data = get_booking_state(request.conversation_id)
        booking_data = extract_booking(
            request.message,
            is_follow_up=bool(previous_booking_data),
        )

        if booking_data is not None:
            booking_data = {
                **previous_booking_data,
                **{
                    key: value
                    for key, value in booking_data.items()
                    if value not in (None, "")
                },
            }
            required_fields = ("name", "email", "interview_date", "interview_time")
            missing_fields = [field for field in required_fields if not booking_data.get(field)]
            if missing_fields:
                set_booking_state(request.conversation_id, booking_data)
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
            clear_booking_state(request.conversation_id)
            answer = (
                f"Your interview is booked for {booking.interview_date} "
                f"at {booking.interview_time}."
            )
            append_message(request.conversation_id, "user", request.message)
            append_message(request.conversation_id, "assistant", answer)
            return ChatResponse(
                answer=answer,
                booking=BookingResponse(
                    id=booking.id,
                    name=booking.name,
                    email=booking.email,
                    interview_date=booking.interview_date,
                    interview_time=booking.interview_time,
                ),
            )

        chunks = retrieve_chunks(
            request.message,
            document_ids=request.document_ids,
        )
        if not chunks:
            answer = INSUFFICIENT_EVIDENCE_ANSWER
        else:
            context, valid_references = assemble_context(chunks)
            answer = generate_answer(
                request.message,
                history,
                context,
                valid_references=valid_references,
            )
        append_message(request.conversation_id, "user", request.message)
        append_message(request.conversation_id, "assistant", answer)
    except RuntimeError as exc:
        logger.exception("Chat dependency failed.")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error while processing chat request.")
        raise HTTPException(status_code=503, detail="Chat dependencies are unavailable.") from exc

    return ChatResponse(
        answer=answer,
        sources=[
            Source(
                document_id=chunk.document_id,
                filename=chunk.filename,
                chunk_index=chunk.chunk_index,
                score=chunk.score,
                page_number=getattr(chunk, "page_number", None),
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
