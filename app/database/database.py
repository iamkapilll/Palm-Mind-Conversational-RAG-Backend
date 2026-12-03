from collections.abc import Generator

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings


engine = create_engine(
    settings.database_url,
    connect_args={"check_same_thread": False},
)


SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
)


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy models."""

    pass


def ensure_document_fingerprint_schema(database_engine: Engine = engine) -> None:
    """Add the fingerprint column and uniqueness index to existing SQLite databases."""

    if database_engine.dialect.name != "sqlite":
        return

    inspector = inspect(database_engine)
    if "documents" not in inspector.get_table_names():
        return

    columns = {column["name"] for column in inspector.get_columns("documents")}
    if "content_sha256" not in columns:
        with database_engine.begin() as connection:
            connection.execute(
                text("ALTER TABLE documents ADD COLUMN content_sha256 VARCHAR(64)")
            )

    inspector = inspect(database_engine)
    unique_columns = {
        tuple(constraint.get("column_names") or [])
        for constraint in inspector.get_unique_constraints("documents")
    }
    unique_columns.update(
        tuple(index.get("column_names") or [])
        for index in inspector.get_indexes("documents")
        if index.get("unique")
    )
    if ("content_sha256",) not in unique_columns:
        with database_engine.begin() as connection:
            connection.execute(
                text(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_documents_content_sha256 "
                    "ON documents (content_sha256) WHERE content_sha256 IS NOT NULL"
                )
            )


def get_db() -> Generator[Session, None, None]:
    """Provide a database session for a request."""

    db = SessionLocal()

    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
