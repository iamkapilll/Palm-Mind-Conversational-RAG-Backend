import unittest

from app.schemas.chat import ChatRequest, ChatResponse, Source


class ChatSchemaTests(unittest.TestCase):
    def test_chat_request_deduplicates_document_filters(self) -> None:
        request = ChatRequest(
            conversation_id="rag-test",
            message="Question",
            document_ids=[7, 7, 2],
        )

        self.assertEqual(request.document_ids, [7, 2])

    def test_chat_request_rejects_invalid_document_filters(self) -> None:
        for document_ids in ([], [0], [1] * 101):
            with self.subTest(document_ids=document_ids):
                with self.assertRaises(ValueError):
                    ChatRequest(
                        conversation_id="rag-test",
                        message="Question",
                        document_ids=document_ids,
                    )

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
