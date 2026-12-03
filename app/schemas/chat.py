from datetime import date, time

from pydantic import (
    BaseModel,
    Field,
    FiniteFloat,
    NonNegativeInt,
    PositiveInt,
    field_validator,
)

from app.core.validation import normalize_email_address


class ChatRequest(BaseModel):
    """Message sent to a conversation."""

    conversation_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=10_000)
    document_ids: list[PositiveInt] | None = Field(
        default=None,
        min_length=1,
        max_length=100,
    )

    @field_validator("conversation_id", "message", mode="before")
    @classmethod
    def strip_required_text(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("document_ids")
    @classmethod
    def remove_duplicate_document_ids(
        cls,
        value: list[int] | None,
    ) -> list[int] | None:
        return list(dict.fromkeys(value)) if value is not None else None


class Source(BaseModel):
    document_id: PositiveInt
    filename: str = Field(min_length=1)
    chunk_index: NonNegativeInt
    score: FiniteFloat
    page_number: PositiveInt | None = None


class BookingResponse(BaseModel):
    id: int
    name: str
    email: str
    interview_date: date
    interview_time: time

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        return normalize_email_address(value)


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source] = Field(default_factory=list)
    booking: BookingResponse | None = None
