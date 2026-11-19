import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.services.retrieval_service import RetrievedChunk, retrieve_chunks


class RetrievalTests(unittest.TestCase):
    @patch("app.services.retrieval_service.search_embeddings", return_value=[])
    @patch("app.services.retrieval_service.generate_embeddings", return_value=[[0.2]])
    def test_retrieval_uses_configured_limit_when_omitted(
        self,
        _generate_embeddings,
        search_embeddings,
    ) -> None:
        with patch("app.services.retrieval_service.settings.retrieval_limit", 3):
            self.assertEqual(retrieve_chunks("question"), [])

        search_embeddings.assert_called_once_with([0.2], 3)

    def test_retrieval_rejects_nonpositive_limit(self) -> None:
        for limit in (0, -1):
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    retrieve_chunks("question", limit=limit)

    @patch("app.services.retrieval_service.search_embeddings", return_value=[])
    @patch("app.services.retrieval_service.generate_embeddings", return_value=[])
    def test_retrieval_rejects_missing_query_embedding(
        self,
        _generate_embeddings,
        search_embeddings,
    ) -> None:
        with self.assertRaisesRegex(RuntimeError, "query embedding"):
            retrieve_chunks("question")

        search_embeddings.assert_not_called()

    def test_retrieval_keeps_valid_points_and_skips_malformed_metadata(self) -> None:
        points = [
            SimpleNamespace(
                payload={
                    "document_id": 7,
                    "filename": "guide.txt",
                    "chunk_index": 2,
                    "text": "Useful context",
                },
                score=0.91,
            ),
            SimpleNamespace(
                payload={"document_id": "invalid", "text": "Bad context"},
                score=0.5,
            ),
            SimpleNamespace(payload=["not", "a", "mapping"], score=0.3),
            SimpleNamespace(payload={"text": "   "}, score=0.1),
        ]

        with (
            patch(
                "app.services.retrieval_service.generate_embeddings",
                return_value=[[0.2]],
            ),
            patch(
                "app.services.retrieval_service.search_embeddings",
                return_value=points,
            ),
            self.assertLogs("app.services.retrieval_service", level="WARNING") as logs,
        ):
            chunks = retrieve_chunks("question")

        self.assertEqual(
            chunks,
            [
                RetrievedChunk(
                    document_id=7,
                    filename="guide.txt",
                    chunk_index=2,
                    text="Useful context",
                    score=0.91,
                )
            ],
        )
        self.assertEqual(len(logs.output), 2)


if __name__ == "__main__":
    unittest.main()
