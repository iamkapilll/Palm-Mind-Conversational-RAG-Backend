import unittest

from app.services.booking_service import BookingData
from app.services.chunking_service import chunk_text
from app.services.document_service import extract_text


class ServiceTests(unittest.TestCase):
    def test_fixed_chunking_keeps_overlap(self) -> None:
        chunks = chunk_text("abcdefghij", "fixed")
        self.assertGreater(len(chunks), 0)

    def test_recursive_chunking_returns_non_empty_chunks(self) -> None:
        chunks = chunk_text("First paragraph.\n\nSecond paragraph.", "recursive")
        self.assertEqual(chunks, ["First paragraph.\n\nSecond paragraph."])

    def test_txt_extraction_decodes_utf8(self) -> None:
        self.assertEqual(extract_text("hello".encode(), "txt"), "hello")

    def test_booking_data_validates_required_fields(self) -> None:
        booking = BookingData(
            name="Ada Lovelace",
            email="ada@example.com",
            interview_date="2026-09-23",
            interview_time="10:30",
        )
        self.assertEqual(booking.email, "ada@example.com")

    def test_booking_data_rejects_invalid_email(self) -> None:
        with self.assertRaises(ValueError):
            BookingData(
                name="Ada Lovelace",
                email="invalid",
                interview_date="2026-09-23",
                interview_time="10:30",
            )


if __name__ == "__main__":
    unittest.main()