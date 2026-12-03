import unittest
from unittest.mock import Mock, patch

from pydantic import ValidationError

from app.core.config import Settings
from app.schemas.chat import BookingResponse
from app.services.booking_service import BookingData, create_booking
from app.services.chunking_service import chunk_text, fixed_size_chunking, recursive_chunking
from app.services.document_service import extract_pages, extract_text
from app.services.embedding_service import generate_embeddings


class ServiceTests(unittest.TestCase):
    def test_settings_reject_nonpositive_runtime_limits(self) -> None:
        for field in ("redis_conversation_ttl", "retrieval_limit"):
            with self.subTest(field=field):
                with self.assertRaises(ValidationError):
                    Settings(**{field: 0})

    @patch("app.services.embedding_service.settings.embedding_dimension", 2)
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

    @patch("app.services.embedding_service._get_embedding_model")
    def test_embedding_generation_rejects_dimension_mismatch(self, get_model: Mock) -> None:
        get_model.return_value.encode.return_value.tolist.return_value = [[0.1, 0.2]]

        with self.assertRaisesRegex(RuntimeError, "EMBEDDING_DIMENSION"):
            generate_embeddings(["hello"])

    @patch("app.services.embedding_service._get_embedding_model")
    def test_embedding_generation_rejects_nonfinite_values(self, get_model: Mock) -> None:
        get_model.return_value.encode.return_value.tolist.return_value = [[float("nan")] * 384]

        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            generate_embeddings(["hello"])

    def test_fixed_chunking_returns_short_text_as_one_chunk(self) -> None:
        chunks = chunk_text("abcdefghij", "fixed")
        self.assertEqual(chunks, ["abcdefghij"])

    def test_chunking_empty_or_whitespace_text_returns_no_chunks(self) -> None:
        for strategy in ("fixed", "recursive"):
            with self.subTest(strategy=strategy):
                self.assertEqual(chunk_text("", strategy), [])
                self.assertEqual(chunk_text("   \n", strategy), [])

    def test_chunk_text_rejects_unsupported_strategy(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported chunking strategy"):
            chunk_text("some text", "semantic")  # type: ignore[arg-type]

    def test_fixed_chunking_applies_overlap_at_boundaries(self) -> None:
        self.assertEqual(
            fixed_size_chunking("abcdefghij", chunk_size=4, chunk_overlap=1),
            ["abcd", "defg", "ghij"],
        )

    def test_recursive_chunking_applies_configured_overlap(self) -> None:
        chunks = recursive_chunking("abcdefghij", chunk_size=6, chunk_overlap=2)

        self.assertEqual(chunks, ["abcd", "cdefgh", "ghij"])
        self.assertTrue(all(len(chunk) <= 6 for chunk in chunks))

    def test_fixed_chunking_rejects_invalid_size_and_overlap(self) -> None:
        for chunk_size, overlap in ((0, 0), (-1, 0), (4, -1), (4, 4)):
            with self.subTest(chunk_size=chunk_size, overlap=overlap):
                with self.assertRaises(ValueError):
                    fixed_size_chunking(
                        "text",
                        chunk_size=chunk_size,
                        chunk_overlap=overlap,
                    )

    def test_recursive_chunking_returns_non_empty_chunks(self) -> None:
        chunks = chunk_text("First paragraph.\n\nSecond paragraph.", "recursive")
        self.assertEqual(chunks, ["First paragraph.\n\nSecond paragraph."])

    def test_recursive_chunking_respects_requested_size(self) -> None:
        chunks = recursive_chunking("abcdefghijk", chunk_size=4)

        self.assertTrue(all(len(chunk) <= 4 for chunk in chunks))
        self.assertEqual("".join(chunks), "abcdefghijk")

    def test_recursive_chunking_preserves_sentence_punctuation(self) -> None:
        self.assertEqual(
            recursive_chunking("Alpha. Beta. Gamma.", chunk_size=8),
            ["Alpha.", "Beta.", "Gamma."],
        )

    def test_recursive_chunking_rejects_nonpositive_size(self) -> None:
        for chunk_size in (0, -1):
            with self.subTest(chunk_size=chunk_size):
                with self.assertRaises(ValueError):
                    recursive_chunking("text", chunk_size=chunk_size)

    def test_txt_extraction_decodes_utf8(self) -> None:
        self.assertEqual(extract_text("hello".encode(), "txt"), "hello")

    def test_txt_extraction_removes_utf8_bom(self) -> None:
        self.assertEqual(extract_text(b"\xef\xbb\xbfhello", "txt"), "hello")

    def test_text_extraction_normalizes_whitespace_and_newlines(self) -> None:
        text = "  hello \t world\r\n\r\n  next\n\n\nline "

        self.assertEqual(
            extract_text(text.encode(), "txt"),
            "hello world\n\nnext\n\nline",
        )

    @patch("app.services.document_service.PdfReader")
    def test_pdf_extraction_joins_text_from_nonempty_pages(self, pdf_reader) -> None:
        first_page = Mock()
        first_page.extract_text.return_value = "First page"
        blank_page = Mock()
        blank_page.extract_text.return_value = None
        last_page = Mock()
        last_page.extract_text.return_value = "Last page"
        pdf_reader.return_value.pages = [first_page, blank_page, last_page]

        self.assertEqual(extract_text(b"pdf bytes", "pdf"), "First page\nLast page")
        pdf_reader.assert_called_once()

    @patch("app.services.document_service.PdfReader")
    def test_pdf_extraction_preserves_original_page_numbers(self, pdf_reader) -> None:
        first_page = Mock()
        first_page.extract_text.return_value = "First page"
        blank_page = Mock()
        blank_page.extract_text.return_value = None
        last_page = Mock()
        last_page.extract_text.return_value = "Last page"
        pdf_reader.return_value.pages = [first_page, blank_page, last_page]

        self.assertEqual(
            extract_pages(b"pdf bytes", "pdf"),
            [(1, "First page"), (3, "Last page")],
        )

    def test_booking_data_validates_required_fields(self) -> None:
        booking = BookingData(
            name="Ada Lovelace",
            email="ada@example.com",
            interview_date="2026-09-23",
            interview_time="10:30",
        )
        self.assertEqual(booking.email, "ada@example.com")

    def test_booking_data_strips_surrounding_whitespace(self) -> None:
        booking = BookingData(
            name="  Ada Lovelace  ",
            email=" ada@example.com ",
            interview_date="2026-09-23",
            interview_time="10:30",
        )

        self.assertEqual(booking.name, "Ada Lovelace")
        self.assertEqual(booking.email, "ada@example.com")

    def test_booking_data_rejects_whitespace_only_name(self) -> None:
        with self.assertRaises(ValueError):
            BookingData(
                name="   ",
                email="ada@example.com",
                interview_date="2026-09-23",
                interview_time="10:30",
            )

    def test_booking_data_rejects_invalid_email(self) -> None:
        with self.assertRaises(ValueError):
            BookingData(
                name="Ada Lovelace",
                email="invalid",
                interview_date="2026-09-23",
                interview_time="10:30",
            )

    def test_booking_models_reject_multiple_at_signs_and_whitespace(self) -> None:
        for email in ("ada@@example.com", "ada @example.com"):
            with self.subTest(email=email):
                with self.assertRaises(ValueError):
                    BookingData(
                        name="Ada Lovelace",
                        email=email,
                        interview_date="2026-09-23",
                        interview_time="10:30",
                    )

        with self.assertRaises(ValueError):
            BookingResponse(
                id=1,
                name="Ada Lovelace",
                email="ada@example.com@other.example",
                interview_date="2026-09-23",
                interview_time="10:30",
            )

    def test_booking_data_rejects_invalid_date_and_time(self) -> None:
        common = {
            "name": "Ada Lovelace",
            "email": "ada@example.com",
            "interview_date": "2026-09-23",
            "interview_time": "10:30",
        }
        for overrides in (
            {"interview_date": "not-a-date"},
            {"interview_time": "25:00"},
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    BookingData(**{**common, **overrides})

    def test_booking_commit_failure_rolls_back_transaction(self) -> None:
        db = Mock()
        db.commit.side_effect = RuntimeError("commit failed")
        booking_data = BookingData(
            name="Ada Lovelace",
            email="ada@example.com",
            interview_date="2026-09-23",
            interview_time="10:30",
        )

        with self.assertRaisesRegex(RuntimeError, "commit failed"):
            create_booking(db, booking_data)

        db.rollback.assert_called_once_with()
        db.refresh.assert_not_called()


if __name__ == "__main__":
    unittest.main()
