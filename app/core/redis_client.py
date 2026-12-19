"""Redis 连接和日志脱敏的公共约定。"""
from urllib.parse import urlsplit, urlunsplit

from app.config import settings


def create_redis_client():
    from redis.asyncio import Redis

    return Redis.from_url(settings.redis_url, decode_responses=True,
                          socket_connect_timeout=2.0, socket_timeout=3.0)


def _redact_redis_url(url: str) -> str:
    """日志用脱敏:去掉 userinfo/password/query,只保留 scheme://host:port/path。"""
    try:
        parts = urlsplit(url)
        netloc = parts.hostname or ""
        if parts.port is not None:
            netloc = f"{netloc}:{parts.port}"
        return urlunsplit((parts.scheme, netloc, parts.path, "", ""))
    except ValueError:
        return "<unparseable-redis-url>"
