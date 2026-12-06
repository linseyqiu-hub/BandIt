"""
Decisions 2-6: limit.lua against a REAL Redis (redis-test).

These test OUR rule — the script, the keys and numbers we pass — not Redis.
Skipped when redis-test isn't running (see conftest.py).
"""

import math

import anyio
import pytest

from conftest import make_limiter

pytestmark = pytest.mark.anyio


async def test_concurrent_requests_never_exceed_the_burst(redis_client):
    """The race from Lesson 4: 20 at once vs 5 tokens → exactly 5."""
    limiter = make_limiter(redis_client, feedback_burst=5)
    results = []

    async def one():
        results.append(await limiter.acquire_feedback("client-a"))

    async with anyio.create_task_group() as tg:
        for _ in range(20):
            tg.start_soon(one)

    assert sum(d.allowed for d in results) == 5
    refused = [d for d in results if not d.allowed]
    assert all(d.bucket == "client_burst" for d in refused)


async def test_missing_key_means_a_full_bucket(redis_client):
    limiter = make_limiter(redis_client, score_burst=3, score_refill_s=3600)

    decisions = [await limiter.acquire_score("new-client") for _ in range(4)]

    assert [d.allowed for d in decisions] == [True, True, True, False]
    assert decisions[3].bucket == "score_burst"
    assert decisions[3].retry_after_s >= 1


async def test_tokens_refill_over_time(redis_client):
    limiter = make_limiter(redis_client, score_burst=1, score_refill_s=0.2)

    assert (await limiter.acquire_score("c")).allowed
    assert not (await limiter.acquire_score("c")).allowed
    await anyio.sleep(0.25)
    assert (await limiter.acquire_score("c")).allowed


async def test_client_daily_cap(redis_client):
    limiter = make_limiter(redis_client, feedback_burst=10, feedback_client_daily=3)

    decisions = [await limiter.acquire_feedback("c") for _ in range(4)]

    assert [d.allowed for d in decisions] == [True, True, True, False]
    assert decisions[3].bucket == "client_daily"
    assert 0 < decisions[3].retry_after_s <= 86400      # seconds until 00:00 UTC


async def test_global_daily_cap_is_shared_by_all_clients(redis_client):
    limiter = make_limiter(redis_client, feedback_burst=10, feedback_global_daily=3)

    assert (await limiter.acquire_feedback("a")).allowed
    assert (await limiter.acquire_feedback("a")).allowed
    assert (await limiter.acquire_feedback("b")).allowed
    refused = await limiter.acquire_feedback("c")         # a brand-new client

    assert not refused.allowed and refused.bucket == "global_daily"


async def test_a_refused_request_changes_nothing(redis_client):
    """All-or-nothing: blocked requests can't eat the global cap."""
    limiter = make_limiter(redis_client, feedback_burst=1, feedback_refill_s=3600)

    assert (await limiter.acquire_feedback("a")).allowed
    assert not (await limiter.acquire_feedback("a")).allowed   # bucket empty

    assert await redis_client.get("quota:feedback:a") == b"1"
    assert await redis_client.get("quota:feedback:global") == b"1"


async def test_global_refusal_creates_no_bucket_for_the_client(redis_client):
    limiter = make_limiter(redis_client, feedback_global_daily=1)
    await redis_client.set("quota:feedback:global", 1)

    assert not (await limiter.acquire_feedback("new")).allowed
    assert not await redis_client.exists("rl:feedback:new")


async def test_ttls(redis_client):
    """Buckets: time to refill fully. Daily counters: next 00:00 UTC."""
    limiter = make_limiter(redis_client, feedback_burst=5, feedback_refill_s=180)
    await limiter.acquire_feedback("a")

    bucket_ttl = await redis_client.ttl("rl:feedback:a")
    assert math.ceil(5 * 180) - 2 <= bucket_ttl <= math.ceil(5 * 180)

    now_s = int((await redis_client.time())[0])
    to_midnight = (now_s // 86400 + 1) * 86400 - now_s
    for key in ("quota:feedback:a", "quota:feedback:global"):
        assert abs(await redis_client.ttl(key) - to_midnight) <= 2
