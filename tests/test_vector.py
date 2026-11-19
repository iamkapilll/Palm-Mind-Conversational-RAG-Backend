import unittest
from unittest.mock import patch

from app.services.vector_service import store_embeddings


class VectorServiceTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
