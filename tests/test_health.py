import unittest
from unittest.mock import Mock, patch

from app.main import dependency_health_check


class DependencyHealthTests(unittest.TestCase):
    @patch("app.main.Redis.from_url")
    @patch("app.main.qdrant_client")
    def test_dependency_probe_closes_temporary_redis_client(
        self,
        qdrant_client,
        redis_from_url,
    ) -> None:
        redis_client = Mock()
        redis_from_url.return_value = redis_client

        result = dependency_health_check()

        self.assertEqual(result["qdrant"], "ready")
        self.assertEqual(result["redis"], "ready")
        redis_client.ping.assert_called_once_with()
        redis_client.close.assert_called_once_with()

    @patch("app.main.Redis.from_url")
    @patch("app.main.qdrant_client")
    def test_dependency_probe_logs_unavailable_services(
        self,
        qdrant_client,
        redis_from_url,
    ) -> None:
        qdrant_client.get_collection.side_effect = RuntimeError("unavailable")
        redis_client = Mock()
        redis_client.ping.side_effect = ConnectionError("unavailable")
        redis_from_url.return_value = redis_client

        with self.assertLogs("app.main", level="ERROR") as logs:
            result = dependency_health_check()

        self.assertEqual(result["qdrant"], "unavailable")
        self.assertEqual(result["redis"], "unavailable")
        self.assertEqual(len(logs.output), 2)
        redis_client.close.assert_called_once_with()

    @patch("app.main.Redis.from_url")
    @patch("app.main.qdrant_client")
    def test_dependency_health_reports_key_presence_without_exposing_key(
        self,
        _qdrant_client,
        redis_from_url,
    ) -> None:
        redis_from_url.return_value = Mock()

        with patch("app.main.settings.llm_api_key", "test-secret-value"):
            result = dependency_health_check()

        self.assertIs(result["llm_api_key_configured"], True)
        self.assertNotIn("test-secret-value", repr(result))


if __name__ == "__main__":
    unittest.main()
