import json
import unittest
from unittest.mock import patch

from app.core.config import settings
from app.services.memory_service import (
    append_message,
    clear_booking_state,
    get_booking_state,
    get_history,
    set_booking_state,
)


class MemoryServiceTests(unittest.TestCase):
    @patch("app.services.memory_service.redis_client")
    def test_missing_history_returns_empty_list(self, redis_client) -> None:
        redis_client.get.return_value = None

        self.assertEqual(get_history("conversation-1"), [])
        redis_client.get.assert_called_once_with("conversation:conversation-1")

    @patch("app.services.memory_service.redis_client")
    def test_loaded_history_is_bounded_to_latest_twenty_messages(self, redis_client) -> None:
        redis_client.get.return_value = json.dumps(
            [{"role": "user", "content": str(index)} for index in range(25)]
        )

        history = get_history("conversation-1")

        self.assertEqual(len(history), 20)
        self.assertEqual(history[0]["content"], "5")
        self.assertEqual(history[-1]["content"], "24")

    @patch("app.services.memory_service.redis_client")
    def test_append_keeps_latest_twenty_messages_and_refreshes_ttl(self, redis_client) -> None:
        previous_history = [
            {"role": "user", "content": str(index)}
            for index in range(20)
        ]
        redis_client.get.return_value = json.dumps(previous_history)

        append_message("conversation-1", "assistant", "latest")

        redis_client.set.assert_called_once()
        key, encoded_history = redis_client.set.call_args.args
        history = json.loads(encoded_history)
        self.assertEqual(key, "conversation:conversation-1")
        self.assertEqual(len(history), 20)
        self.assertEqual(history[0]["content"], "1")
        self.assertEqual(history[-1], {"role": "assistant", "content": "latest"})
        self.assertEqual(redis_client.set.call_args.kwargs["ex"], settings.redis_conversation_ttl)

    @patch("app.services.memory_service.redis_client")
    def test_booking_state_uses_ttl_and_can_be_cleared(self, redis_client) -> None:
        state = {"name": "Ada Lovelace"}

        set_booking_state("conversation-1", state)
        clear_booking_state("conversation-1")

        redis_client.set.assert_called_once_with(
            "booking:conversation-1",
            json.dumps(state),
            ex=settings.redis_conversation_ttl,
        )
        redis_client.delete.assert_called_once_with("booking:conversation-1")

    @patch("app.services.memory_service.redis_client")
    def test_malformed_redis_json_returns_empty_memory(self, redis_client) -> None:
        redis_client.get.side_effect = ["{invalid", "[]"]

        with self.assertLogs("app.services.memory_service", level="WARNING") as logs:
            self.assertEqual(get_history("conversation-1"), [])
            self.assertEqual(get_booking_state("conversation-1"), {})

        self.assertEqual(len(logs.output), 2)

    @patch("app.services.memory_service.redis_client")
    def test_wrong_shaped_redis_values_are_ignored(self, redis_client) -> None:
        redis_client.get.side_effect = [
            json.dumps({"role": "user", "content": "not a list"}),
            json.dumps({"name": None}),
        ]

        with self.assertLogs("app.services.memory_service", level="WARNING") as logs:
            self.assertEqual(get_history("conversation-1"), [])
            self.assertEqual(get_booking_state("conversation-1"), {})

        self.assertEqual(len(logs.output), 2)


if __name__ == "__main__":
    unittest.main()
