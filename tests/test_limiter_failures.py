"""
Decisions 7-8: when Redis breaks, fail FAST and say WHY.

    down       nothing listening          → reason=connect
    hung       accepts, never answers     → reason=timeout   (< 1 s, not ~60 s)
    pool busy  all connections in use     → reason=pool_busy (needs redis-test)

Uses the real client settings from settings.py (0.25 s timeouts, 1 retry,
BlockingConnectionPool) via lifespan's _connect_redis.
"""

import sys
import time

import pytest

from conftest import REDIS_TEST_URL, closed_port_url, rate_limit_settings
from core.lifespan import _connect_redis
from core.settings import RedisSettings
from ratelimit.limiter import LimiterUnavailable, RateLimiter

pytestmark = pytest.mark.anyio


def limiter_for(url: str, **redis_overrides) -> RateLimiter:
    client = _connect_redis(RedisSettings(redis_url=url, **redis_overrides))
    return RateLimiter(client, rate_limit_settings())


async def test_redis_down_fails_fast_with_reason_connect():
    """Linux (production, CI): a closed port is refused instantly → "connect".

    Windows retries a refused connection for ~2 s, so our 0.25 s connect
    timeout fires first → "timeout". Both still fail fast; only the label
    differs, and only on a Windows dev machine.
    """
    limiter = limiter_for(closed_port_url())
    t0 = time.perf_counter()

    with pytest.raises(LimiterUnavailable) as exc:
        await limiter.acquire_feedback("a")

    expected = {"connect", "timeout"} if sys.platform == "win32" else {"connect"}
    assert exc.value.reason in expected
    assert time.perf_counter() - t0 < 1.0


async def test_hung_redis_gives_up_within_a_second(hung_redis_url):
    """Decision 7's promise: ~0.5 s (0.25 s timeout + 1 retry), not 59.6 s."""
    limiter = limiter_for(hung_redis_url)
    t0 = time.perf_counter()

    with pytest.raises(LimiterUnavailable) as exc:
        await limiter.acquire_feedback("a")

    elapsed = time.perf_counter() - t0
    assert exc.value.reason == "timeout"
    assert elapsed < 1.0


async def test_pool_busy_is_told_apart_from_down(redis_client):
    """redis_client only ensures redis-test is up; the limiter has its own pool."""
    limiter = limiter_for(REDIS_TEST_URL, redis_max_connections=2)
    pool = limiter._redis.connection_pool
    held = [await pool.get_connection() for _ in range(2)]      # every connection busy
    try:
        t0 = time.perf_counter()
        with pytest.raises(LimiterUnavailable) as exc:
            await limiter.acquire_score("a")
        elapsed = time.perf_counter() - t0
    finally:
        for conn in held:
            await pool.release(conn)

    assert exc.value.reason == "pool_busy"
    assert 0.2 <= elapsed < 0.6            # waited REDIS_POOL_TIMEOUT_S (0.25 s), no retry