import unittest
from types import SimpleNamespace
from unittest.mock import patch

from httpx import Headers
from qdrant_client.http.exceptions import UnexpectedResponse

from app.services.vector_service import (
    COLLECTION_NAME,
    create_collection,
    search_embeddings,
    store_embeddings,
)


class VectorServiceTests(unittest.TestCase):
    @patch("app.services.vector_service.qdrant_client")
    def test_reingestion_reuses_stable_point_ids(self, qdrant_client) -> None:
        for _ in range(2):
            store_embeddings(
                embeddings=[[0.1, 0.2]],
                chunks=["A useful chunk"],
                document_id=7,
                filename="guide.txt",
                chunking_strategy="recursive",
            )

        first_point = qdrant_client.upsert.call_args_list[0].kwargs["points"][0]
        second_point = qdrant_client.upsert.call_args_list[1].kwargs["points"][0]
        self.assertEqual(first_point.id, second_point.id)
        self.assertEqual(
            first_point.payload,
            {
                "document_id": 7,
                "filename": "guide.txt",
                "chunk_index": 0,
                "chunking_strategy": "recursive",
                "text": "A useful chunk",
            },
        )

    @patch("app.services.vector_service.qdrant_client")
    def test_collection_creation_tolerates_concurrent_creation(self, qdrant_client) -> None:
        qdrant_client.get_collections.side_effect = [
            SimpleNamespace(collections=[]),
            SimpleNamespace(collections=[SimpleNamespace(name=COLLECTION_NAME)]),
        ]
        qdrant_client.create_collection.side_effect = UnexpectedResponse(
            status_code=409,
            reason_phrase="Conflict",
            content=b"collection already exists",
            headers=Headers(),
        )

        create_collection()

        qdrant_client.create_collection.assert_called_once()
        self.assertEqual(qdrant_client.get_collections.call_count, 2)

    @patch("app.services.vector_service.qdrant_client")
    def test_collection_creation_propagates_unrelated_qdrant_errors(
        self,
        qdrant_client,
    ) -> None:
        qdrant_client.get_collections.return_value = SimpleNamespace(collections=[])
        qdrant_client.create_collection.side_effect = UnexpectedResponse(
            status_code=500,
            reason_phrase="Server Error",
            content=b"failed",
            headers=Headers(),
        )

        with self.assertRaises(UnexpectedResponse):
            create_collection()

    @patch("app.services.vector_service.qdrant_client")
    def test_store_embeddings_rejects_mismatched_input_counts(self, qdrant_client) -> None:
        with self.assertRaisesRegex(ValueError, "exactly one embedding"):
            store_embeddings(
                embeddings=[[0.1, 0.2]],
                chunks=["first", "second"],
                document_id=1,
                filename="notes.txt",
                chunking_strategy="fixed",
            )

        qdrant_client.upsert.assert_not_called()

    @patch("app.services.vector_service.qdrant_client")
    def test_store_embeddings_persists_pdf_page_number(self, qdrant_client) -> None:
        store_embeddings(
            embeddings=[[0.1, 0.2]],
            chunks=["Page content"],
            document_id=7,
            filename="guide.pdf",
            chunking_strategy="recursive",
            page_numbers=[3],
        )

        payload = qdrant_client.upsert.call_args.kwargs["points"][0].payload
        self.assertEqual(payload["page_number"], 3)

    @patch("app.services.vector_service.qdrant_client")
    def test_search_embeddings_filters_by_document_ids(self, qdrant_client) -> None:
        qdrant_client.query_points.return_value.points = []

        self.assertEqual(search_embeddings([0.1], limit=3, document_ids=[2, 9]), [])

        query_filter = qdrant_client.query_points.call_args.kwargs["query_filter"]
        self.assertEqual(query_filter.must[0].match.any, [2, 9])


if __name__ == "__main__":
    unittest.main()
