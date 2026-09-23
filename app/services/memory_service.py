import json

import redis

from app.core.config import settings


redis_client = redis.Redis.from_url(settings.redis_url, decode_responses=True)


def get_history(conversation_id: str) -> list[dict[str, str]]:
    """Load the bounded conversation history from Redis."""

    value = redis_client.get(f"conversation:{conversation_id}")
    return json.loads(value) if value else []


def append_message(
    conversation_id: str,
    role: str,
    content: str,
) -> None:
    """Append a message and refresh the conversation expiry."""

    history = get_history(conversation_id)
    history.append({"role": role, "content": content})
    redis_client.set(
        f"conversation:{conversation_id}",
        json.dumps(history[-20:]),
        ex=settings.redis_conversation_ttl,
    )


def get_booking_state(conversation_id: str) -> dict[str, str]:
    """Load partially collected booking fields for a conversation."""

    value = redis_client.get(f"booking:{conversation_id}")
    return json.loads(value) if value else {}


def set_booking_state(
    conversation_id: str,
    fields: dict[str, str],
) -> None:
    """Store incomplete booking fields using the conversation expiry."""

    redis_client.set(
        f"booking:{conversation_id}",
        json.dumps(fields),
        ex=settings.redis_conversation_ttl,
    )


def clear_booking_state(conversation_id: str) -> None:
    """Remove booking fields after a booking has been created."""

    redis_client.delete(f"booking:{conversation_id}")