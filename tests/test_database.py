import unittest
from sqlalchemy import create_engine, inspect, text
from unittest.mock import Mock, patch

from app.database.database import Base, ensure_document_fingerprint_schema, get_db
from app.models.booking import Booking
from app.models.document import Document


class DatabaseSessionTests(unittest.TestCase):
    def test_fingerprint_migration_upgrades_legacy_sqlite_table(self) -> None:
        legacy_engine = create_engine("sqlite://")
        try:
            with legacy_engine.begin() as connection:
                connection.execute(
                    text(
                        "CREATE TABLE documents "
                        "(id INTEGER PRIMARY KEY, filename VARCHAR(255))"
                    )
                )

            Base.metadata.create_all(bind=legacy_engine)
            ensure_document_fingerprint_schema(legacy_engine)
            ensure_document_fingerprint_schema(legacy_engine)

            columns = {
                column["name"]
                for column in inspect(legacy_engine).get_columns("documents")
            }
            indexes = inspect(legacy_engine).get_indexes("documents")
            self.assertIn("content_sha256", columns)
            self.assertTrue(
                any(
                    index["unique"]
                    and index["column_names"] == ["content_sha256"]
                    for index in indexes
                )
            )
        finally:
            legacy_engine.dispose()

    def test_model_timestamp_defaults_remain_naive_utc(self) -> None:
        for model in (Booking, Document):
            with self.subTest(model=model.__name__):
                created_at = model.__table__.c.created_at.default.arg(None)
                self.assertIsNone(created_at.tzinfo)

    @patch("app.database.database.SessionLocal")
    def test_request_error_rolls_back_and_closes_session(self, session_factory) -> None:
        db = Mock()
        session_factory.return_value = db
        dependency = get_db()

        self.assertIs(next(dependency), db)
        with self.assertRaisesRegex(RuntimeError, "request failed"):
            dependency.throw(RuntimeError("request failed"))

        db.rollback.assert_called_once_with()
        db.close.assert_called_once_with()

    @patch("app.database.database.SessionLocal")
    def test_normal_request_closes_session(self, session_factory) -> None:
        db = Mock()
        session_factory.return_value = db
        dependency = get_db()

        self.assertIs(next(dependency), db)
        dependency.close()

        db.rollback.assert_not_called()
        db.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
