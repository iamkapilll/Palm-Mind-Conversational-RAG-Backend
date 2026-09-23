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
    redis_client.setex(
        f"conversation:{conversation_id}",
        settings.redis_conversation_ttl,
        json.dumps(history[-20:]),
    )