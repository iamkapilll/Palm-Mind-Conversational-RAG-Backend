import logging

from fastapi import FastAPI
from redis import Redis

from app.api.chat import router as chat_router
from app.api.documents import router as documents_router
from app.core.config import settings
from app.database.database import Base, engine, ensure_document_fingerprint_schema
from app.models.booking import Booking
from app.models.document import Document
from app.services.vector_service import qdrant_client

logger = logging.getLogger(__name__)


Base.metadata.create_all(bind=engine)
ensure_document_fingerprint_schema(engine)


app = FastAPI(
    title=settings.app_name,
    description="Conversational RAG backend for the Palm Mind AI/ML Intern assignment.",
    version=settings.app_version,
    debug=settings.debug,
)


app.include_router(documents_router)
app.include_router(chat_router)


@app.get("/health", tags=["Health"])
def health_check() -> dict[str, str]:
    """Return the health status of the API."""
    return {"status": "healthy"}


@app.get("/health/dependencies", tags=["Health"])
def dependency_health_check() -> dict[str, object]:
    """Report external dependency readiness without exposing credentials."""

    qdrant_status = "ready"
    try:
        qdrant_client.get_collection(settings.qdrant_collection)
    except Exception:
        logger.exception("Qdrant dependency health check failed.")
        qdrant_status = "unavailable"

    redis_status = "ready"
    redis_client: Redis | None = None
    try:
        redis_client = Redis.from_url(
            settings.redis_url,
            socket_connect_timeout=2,
        )
        redis_client.ping()
    except Exception:
        logger.exception("Redis dependency health check failed.")
        redis_status = "unavailable"
    finally:
        if redis_client is not None:
            try:
                redis_client.close()
            except Exception:
                logger.exception("Could not close the Redis health-check client.")

    return {
        "qdrant": qdrant_status,
        "redis": redis_status,
        "llm_api_key_configured": bool(settings.llm_api_key),
    }
