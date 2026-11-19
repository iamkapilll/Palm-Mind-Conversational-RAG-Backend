import json
import logging

import redis

from app.core.config import settings

logger = logging.getLogger(__name__)


redis_client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
MAX_HISTORY_MESSAGES = 20


def get_history(conversation_id: str) -> list[dict[str, str]]:
    """Load the bounded conversation history from Redis."""

    value = redis_client.get(f"conversation:{conversation_id}")
    if not value:
        return []

    try:
        history = json.loads(value)
    except json.JSONDecodeError:
        logger.warning("Ignoring malformed conversation history in Redis.")
        return []

    if not isinstance(history, list) or any(
        not isinstance(message, dict)
        or not isinstance(message.get("role"), str)
        or not isinstance(message.get("content"), str)
        for message in history
    ):
        logger.warning("Ignoring malformed conversation history in Redis.")
        return []

    return history[-MAX_HISTORY_MESSAGES:]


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
        json.dumps(history[-MAX_HISTORY_MESSAGES:]),
        ex=settings.redis_conversation_ttl,
    )


def get_booking_state(conversation_id: str) -> dict[str, str]:
    """Load partially collected booking fields for a conversation."""

    value = redis_client.get(f"booking:{conversation_id}")
    if not value:
        return {}

    try:
        state = json.loads(value)
    except json.JSONDecodeError:
        logger.warning("Ignoring malformed booking state in Redis.")
        return {}

    if not isinstance(state, dict) or any(
        not isinstance(key, str) or not isinstance(field_value, str)
        for key, field_value in state.items()
    ):
        logger.warning("Ignoring malformed booking state in Redis.")
        return {}

    return state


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
