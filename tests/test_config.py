import os
import unittest
from unittest.mock import patch

from app.core.config import Settings


class SettingsTests(unittest.TestCase):
    def test_debug_is_disabled_by_default_and_can_be_enabled_explicitly(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            settings = Settings(_env_file=None)

        self.assertFalse(settings.debug)
        self.assertTrue(Settings(_env_file=None, debug=True).debug)

    def test_blank_model_settings_use_documented_defaults(self) -> None:
        settings = Settings(
            llm_model="  ",
            embedding_provider="",
            embedding_model="\t",
        )

        self.assertEqual(settings.llm_model, "openai/gpt-oss-20b")
        self.assertEqual(settings.embedding_provider, "sentence-transformers")
        self.assertEqual(
            settings.embedding_model,
            "sentence-transformers/all-MiniLM-L6-v2",
        )


if __name__ == "__main__":
    unittest.main()
