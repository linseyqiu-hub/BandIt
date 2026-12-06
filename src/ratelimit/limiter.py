"""
ratelimit/limiter.py — talks to Redis; knows nothing about HTTP.

One method per route builds that route's KEYS and ARGV and runs
limit.lua once. The script does read → decide → write atomically, so
there is no separate "check" step: one call = one decision.

    acquire_feedback(key)  token bucket + per-client daily + global daily
    acquire_score(key)     token bucket only

Errors:
    Redis unreachable / hung / pool exhausted → LimiterUnavailable(reason)
        (the dependency applies the per-route fail open / closed policy)
        reason tells the three apart for the logs — see _reason().
    Anything else (e.g. a bug in limit.lua → ResponseError) is NOT caught:
        our bug should be a loud 500 with a traceback, not "Redis is down".

After a Redis restart the server's script cache is empty. redis-py's
AsyncScript catches NOSCRIPT, runs SCRIPT LOAD and retries (verified in
redis-py 8.2.0).
"""

from dataclasses import dataclass
from pathlib import Path

from fastapi import Request
from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from core.settings import RateLimitSettings
from ratelimit.identity import client_key

LUA_TEXT = (Path(__file__).parent / "limit.lua").read_text(encoding="utf-8")

# Key prefixes. Every key is derived from the request; nothing keeps a list.
BUCKET_PREFIX = "rl"        # rl:<route>:<client key>         hash: tokens, last_ts
QUOTA_PREFIX = "quota"      # quota:feedback:<client key>     int, expires 00:00 UTC
GLOBAL_FEEDBACK_KEY = "quota:feedback:global"


class LimiterUnavailable(Exception):
    """Could not ask Redis. .reason is one of: pool_busy | timeout | connect."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _reason(e: Exception) -> str:
    """Which stage of the Redis call failed (verified on redis-py 8.2.0).

    Every failure arrives as a redis ConnectionError or TimeoutError; the
    error underneath (__cause__, set by redis-py's `raise ... from err`)
    tells the stages apart:

        TimeoutError (redis)                         → "timeout"    hung / too slow
        ConnectionError, __cause__ = TimeoutError    → "pool_busy"  all pooled connections
                                                                    in use for REDIS_POOL_TIMEOUT_S;
                                                                    Redis itself may be fine
        ConnectionError, anything else               → "connect"    down / refused / unreachable
    """
    if isinstance(e, RedisTimeoutError):
        return "timeout"
    if isinstance(e.__cause__, TimeoutError):
        return "pool_busy"
    return "connect"


@dataclass(frozen=True)
class Decision:
    allowed: bool
    bucket: str | None = None        # client_burst | client_daily | global_daily | score_burst
    retry_after_s: int | None = None


ALLOWED = Decision(allowed=True)


class RateLimiter:
    """Built once in lifespan and shared on app.state (safe: no per-request state)."""

    def __init__(self, redis_client: Redis, settings: RateLimitSettings):
        self._s = settings
        # The only place the secret is turned into bytes.
        self._secret = settings.rate_limit_hmac_secret.get_secret_value().encode()
        self._redis = redis_client
        # AsyncScript: computes the SHA locally; EVALSHA on every call.
        self._script = redis_client.register_script(LUA_TEXT)

    def key_for(self, request: Request) -> str:
        return client_key(request, self._secret)

    async def acquire_feedback(self, key: str) -> Decision:
        s = self._s
        return await self._eval(
            keys=[
                f"{BUCKET_PREFIX}:feedback:{key}",
                f"{QUOTA_PREFIX}:feedback:{key}",
                GLOBAL_FEEDBACK_KEY,
            ],
            args=[
                s.feedback_burst, s.feedback_refill_s, "client_burst",
                s.feedback_client_daily, "client_daily",
                s.feedback_global_daily, "global_daily",
            ],
        )

    async def acquire_score(self, key: str) -> Decision:
        s = self._s
        return await self._eval(
            keys=[f"{BUCKET_PREFIX}:score:{key}"],
            args=[s.score_burst, s.score_refill_s, "score_burst"],
        )

    async def ping(self) -> bool:
        """For /ready. Raises LimiterUnavailable instead of returning False."""
        try:
            return bool(await self._redis.ping())
        except (RedisConnectionError, RedisTimeoutError) as e:
            raise LimiterUnavailable(_reason(e)) from e

    async def _eval(self, keys: list[str], args: list) -> Decision:
        try:
            reply = await self._script(keys=keys, args=args)
        except (RedisConnectionError, RedisTimeoutError) as e:
            raise LimiterUnavailable(_reason(e)) from e

        if reply[0] == 1:
            return ALLOWED
        bucket = reply[1].decode() if isinstance(reply[1], bytes) else reply[1]
        return Decision(allowed=False, bucket=bucket, retry_after_s=int(reply[2]))