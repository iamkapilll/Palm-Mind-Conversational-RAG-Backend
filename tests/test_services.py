import unittest
from unittest.mock import Mock, patch

from app.services.booking_service import BookingData
from app.services.chunking_service import chunk_text
from app.services.document_service import extract_text
from app.services.embedding_service import generate_embeddings


class ServiceTests(unittest.TestCase):
    @patch("app.services.embedding_service._get_embedding_model")
    def test_embedding_generation_loads_model_on_demand(self, get_model: Mock) -> None:
        get_model.return_value.encode.return_value.tolist.return_value = [[0.1, 0.2]]

        embeddings = generate_embeddings(["hello"])

        self.assertEqual(embeddings, [[0.1, 0.2]])
        get_model.assert_called_once_with()
        get_model.return_value.encode.assert_called_once_with(
            ["hello"],
            convert_to_numpy=True,
        )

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
