from datetime import date, time

from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from app.models.booking import Booking


class BookingData(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    email: str = Field(max_length=320)
    interview_date: date
    interview_time: time

    @field_validator("name", "email", mode="before")
    @classmethod
    def strip_text_fields(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        if "@" not in value or value.startswith("@") or value.endswith("@"):
            raise ValueError("A valid email address is required.")
        return value


def create_booking(db: Session, data: BookingData) -> Booking:
    booking = Booking(
        name=data.name,
        email=data.email,
        interview_date=data.interview_date,
        interview_time=data.interview_time,
    )
    try:
        db.add(booking)
        db.commit()
        db.refresh(booking)
    except Exception:
        db.rollback()
        raise

    return booking
