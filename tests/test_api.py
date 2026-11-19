import unittest
from datetime import date, time
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from app.database.database import get_db
from app.main import app


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_health(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "healthy"})

    def test_upload_rejects_unsupported_file_type(self) -> None:
        response = self.client.post(
            "/documents/upload",
            files={"file": ("notes.csv", b"a,b", "text/csv")},
        )
        self.assertEqual(response.status_code, 400)

    def test_upload_rejects_unsupported_chunking_strategy(self) -> None:
        response = self.client.post(
            "/documents/upload",
            files={"file": ("notes.txt", b"text", "text/plain")},
            data={"chunking_strategy": "semantic"},
        )

        self.assertEqual(response.status_code, 422)

    def test_upload_rejects_empty_file(self) -> None:
        response = self.client.post(
            "/documents/upload",
            files={"file": ("empty.txt", b"", "text/plain")},
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "Uploaded file is empty.")

    def test_upload_rejects_filename_longer_than_database_column(self) -> None:
        filename = f"{'a' * 252}.txt"
        response = self.client.post(
            "/documents/upload",
            files={"file": (filename, b"text", "text/plain")},
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.json()["detail"],
            "Filename must be 255 characters or fewer.",
        )

    def test_upload_rejects_invalid_txt_encoding(self) -> None:
        response = self.client.post(
            "/documents/upload",
            files={"file": ("notes.txt", b"\xff", "text/plain")},
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.json()["detail"],
            "Failed to extract text from the document.",
        )

    @patch("app.api.documents.extract_text", return_value="  \n")
    def test_upload_rejects_documents_without_extractable_text(self, _extract_text) -> None:
        response = self.client.post(
            "/documents/upload",
            files={"file": ("blank.txt", b"   ", "text/plain")},
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.json()["detail"],
            "No text could be extracted from the document.",
        )

    def test_upload_rejects_malformed_pdf(self) -> None:
        response = self.client.post(
            "/documents/upload",
            files={"file": ("notes.pdf", b"not a PDF", "application/pdf")},
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.json()["detail"],
            "Failed to extract text from the document.",
        )

    def test_upload_returns_consistent_document_metadata(self) -> None:
        filename = "NOTES.TXT"
        db = Mock()
        db.flush.side_effect = lambda: setattr(db.add.call_args.args[0], "id", 42)
        app.dependency_overrides[get_db] = lambda: db
        self.addCleanup(app.dependency_overrides.pop, get_db, None)

        with (
            patch("app.api.documents.extract_text", return_value="Document text"),
            patch("app.api.documents.chunk_text", return_value=["Document text"]),
            patch("app.api.documents.generate_embeddings", return_value=[[0.1, 0.2]]),
            patch("app.api.documents.create_collection") as create_collection,
            patch("app.api.documents.store_embeddings") as store_embeddings,
        ):
            response = self.client.post(
                "/documents/upload",
                files={"file": (filename, b"Document text", "text/plain")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "document_id": 42,
                "filename": filename,
                "file_type": "txt",
                "chunking_strategy": "recursive",
                "chunk_count": 1,
                "message": "Document processed and stored successfully.",
            },
        )
        create_collection.assert_called_once_with()
        store_embeddings.assert_called_once()
        self.assertEqual(store_embeddings.call_args.kwargs["document_id"], 42)
        db.commit.assert_called_once_with()

    def test_upload_rolls_back_metadata_when_vector_storage_fails(self) -> None:
        db = Mock()
        app.dependency_overrides[get_db] = lambda: db
        self.addCleanup(app.dependency_overrides.pop, get_db, None)

        with (
            patch("app.api.documents.extract_text", return_value="Document text"),
            patch("app.api.documents.chunk_text", return_value=["Document text"]),
            patch("app.api.documents.generate_embeddings", return_value=[[0.1, 0.2]]),
            patch(
                "app.api.documents.create_collection",
                side_effect=RuntimeError("Qdrant unavailable"),
            ),
        ):
            response = self.client.post(
                "/documents/upload",
                files={"file": ("notes.txt", b"Document text", "text/plain")},
            )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"], "Vector storage is unavailable.")
        db.rollback.assert_called_once_with()
        db.commit.assert_not_called()

    def test_chat_rejects_empty_message(self) -> None:
        response = self.client.post(
            "/chat",
            json={"conversation_id": "test", "message": ""},
        )
        self.assertEqual(response.status_code, 422)

    def test_chat_rejects_whitespace_only_required_fields(self) -> None:
        invalid_requests = [
            {"conversation_id": "test", "message": "   "},
            {"conversation_id": "  ", "message": "hello"},
        ]

        for payload in invalid_requests:
            with self.subTest(payload=payload):
                response = self.client.post("/chat", json=payload)
                self.assertEqual(response.status_code, 422)

    @patch(
        "app.api.chat.get_history",
        side_effect=RuntimeError("Redis is unavailable."),
    )
    def test_chat_logs_dependency_failure_and_returns_service_unavailable(
        self,
        _get_history,
    ) -> None:
        with self.assertLogs("app.api.chat", level="ERROR") as logs:
            response = self.client.post(
                "/chat",
                json={"conversation_id": "failure-test", "message": "hello"},
            )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"], "Redis is unavailable.")
        self.assertIn("Chat dependency failed.", logs.output[0])

    @patch("app.api.chat.append_message")
    @patch("app.api.chat.generate_answer", return_value="Grounded answer")
    @patch(
        "app.api.chat.retrieve_chunks",
        return_value=[
            SimpleNamespace(
                document_id=7,
                filename="guide.txt",
                chunk_index=2,
                text="Useful context",
                score=0.91,
            )
        ],
    )
    @patch("app.api.chat.extract_booking", return_value=None)
    @patch("app.api.chat.get_booking_state", return_value={})
    @patch("app.api.chat.get_history", return_value=[])
    def test_chat_returns_retrieved_source_metadata(
        self,
        get_history,
        _get_booking_state,
        _extract_booking,
        retrieve_chunks,
        generate_answer,
        append_message,
    ) -> None:
        response = self.client.post(
            "/chat",
            json={"conversation_id": "rag-test", "message": "What is useful?"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "answer": "Grounded answer",
                "sources": [
                    {
                        "document_id": 7,
                        "filename": "guide.txt",
                        "chunk_index": 2,
                        "score": 0.91,
                    }
                ],
                "booking": None,
            },
        )
        get_history.assert_called_once_with("rag-test")
        retrieve_chunks.assert_called_once_with("What is useful?")
        generate_answer.assert_called_once_with(
            "What is useful?",
            [],
            "[guide.txt#2] Useful context",
        )
        self.assertEqual(append_message.call_count, 2)

    @patch("app.api.chat.append_message")
    @patch("app.api.chat.clear_booking_state")
    @patch("app.api.chat.create_booking")
    @patch("app.api.chat.extract_booking")
    @patch("app.api.chat.get_booking_state")
    @patch("app.api.chat.get_history", return_value=[])
    def test_booking_fields_are_preserved_across_turns(
        self,
        _get_history,
        get_booking_state,
        extract_booking,
        create_booking,
        _clear_booking_state,
        _append_message,
    ) -> None:
        get_booking_state.side_effect = [
            {},
            {"name": "Kapil Dev Chaudhary"},
        ]
        extract_booking.side_effect = [
            {"name": "Kapil Dev Chaudhary"},
            {
                "name": None,
                "email": "kapil@example.com",
                "interview_date": "2026-09-25",
                "interview_time": "10:00",
            },
        ]
        create_booking.return_value = SimpleNamespace(
            id=1,
            name="Kapil Dev Chaudhary",
            email="kapil@example.com",
            interview_date=date(2026, 9, 25),
            interview_time=time(10, 0),
        )

        first = self.client.post(
            "/chat",
            json={
                "conversation_id": "booking-test",
                "message": "I want to book an interview. My name is Kapil Dev Chaudhary.",
            },
        )
        second = self.client.post(
            "/chat",
            json={
                "conversation_id": "booking-test",
                "message": "My email is kapil@example.com. I want September 25, 2026 at 10 AM.",
            },
        )

        self.assertEqual(first.status_code, 200)
        self.assertIn("email", first.json()["answer"])
        self.assertEqual(second.status_code, 200)
        self.assertIn("booked", second.json()["answer"])
        self.assertEqual(second.json()["booking"]["name"], "Kapil Dev Chaudhary")
        create_booking.assert_called_once()

    @patch("app.api.chat.append_message")
    @patch("app.api.chat.set_booking_state")
    @patch("app.api.chat.create_booking")
    @patch("app.api.chat.extract_booking", return_value={"name": "Ada Lovelace"})
    @patch("app.api.chat.get_booking_state", return_value={})
    @patch("app.api.chat.get_history", return_value=[])
    def test_incomplete_booking_requests_missing_fields(
        self,
        _get_history,
        _get_booking_state,
        _extract_booking,
        create_booking,
        set_booking_state,
        append_message,
    ) -> None:
        response = self.client.post(
            "/chat",
            json={
                "conversation_id": "booking-partial",
                "message": "I want to book an interview.",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("email", response.json()["answer"])
        self.assertIn("interview_date", response.json()["answer"])
        self.assertIn("interview_time", response.json()["answer"])
        self.assertIsNone(response.json()["booking"])
        set_booking_state.assert_called_once_with(
            "booking-partial",
            {"name": "Ada Lovelace"},
        )
        create_booking.assert_not_called()
        self.assertEqual(append_message.call_count, 2)


if __name__ == "__main__":
    unittest.main()
