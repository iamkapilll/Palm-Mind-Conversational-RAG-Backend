from datetime import date, time

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    """Message sent to a conversation."""

    conversation_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=10_000)

    @field_validator("conversation_id", "message", mode="before")
    @classmethod
    def strip_required_text(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value


class Source(BaseModel):
    document_id: int
    filename: str
    chunk_index: int
    score: float


class BookingResponse(BaseModel):
    id: int
    name: str
    email: str
    interview_date: date
    interview_time: time

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        if "@" not in value or value.startswith("@") or value.endswith("@"):
            raise ValueError("A valid email address is required.")
        return value


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source] = []
    booking: BookingResponse | None = None
