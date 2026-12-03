import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.services.retrieval_service import (
    RetrievedChunk,
    assemble_context,
    retrieve_chunks,
)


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

    def test_retrieval_rejects_empty_or_nonpositive_document_filters(self) -> None:
        for document_ids in ([], [0], [-1, 2]):
            with self.subTest(document_ids=document_ids):
                with self.assertRaisesRegex(ValueError, "positive document IDs"):
                    retrieve_chunks("question", document_ids=document_ids)

    @patch("app.services.retrieval_service.search_embeddings", return_value=[])
    @patch("app.services.retrieval_service.generate_embeddings", return_value=[[0.2]])
    def test_retrieval_passes_document_filter_to_vector_search(
        self,
        _generate_embeddings,
        search_embeddings,
    ) -> None:
        self.assertEqual(retrieve_chunks("question", document_ids=[4, 8]), [])

        search_embeddings.assert_called_once_with(
            [0.2],
            5,
            document_ids=[4, 8],
        )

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
                    "page_number": 3,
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
                    page_number=3,
                )
            ],
        )
        self.assertEqual(len(logs.output), 2)

    def test_retrieval_skips_nonfinite_scores(self) -> None:
        point = SimpleNamespace(
            payload={
                "document_id": 7,
                "filename": "guide.pdf",
                "chunk_index": 0,
                "text": "Useful context",
            },
            score=float("nan"),
        )
        with (
            patch(
                "app.services.retrieval_service.generate_embeddings",
                return_value=[[0.2]],
            ),
            patch(
                "app.services.retrieval_service.search_embeddings",
                return_value=[point],
            ),
            self.assertLogs("app.services.retrieval_service", level="WARNING"),
        ):
            self.assertEqual(retrieve_chunks("question"), [])

    def test_context_assembly_formats_page_aware_source_references(self) -> None:
        chunks = [
            RetrievedChunk(
                document_id=7,
                filename="guide.pdf",
                chunk_index=2,
                text="Useful context",
                score=0.91,
                page_number=4,
            )
        ]

        context, references = assemble_context(chunks)

        self.assertEqual(context, "[document=7; chunk=2; page=4] Useful context")
        self.assertEqual(references, {"[document=7; chunk=2; page=4]"})


if __name__ == "__main__":
    unittest.main()
