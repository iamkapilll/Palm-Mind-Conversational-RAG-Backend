import unittest

from app.schemas.chat import ChatResponse, Source


class ChatSchemaTests(unittest.TestCase):
    def test_sources_default_to_independent_empty_lists(self) -> None:
        first = ChatResponse(answer="First")
        second = ChatResponse(answer="Second")

        first.sources.append(
            Source(document_id=1, filename="guide.txt", chunk_index=0, score=0.9)
        )

        self.assertEqual(len(first.sources), 1)
        self.assertEqual(second.sources, [])
        self.assertIsNone(second.booking)


if __name__ == "__main__":
    unittest.main()
