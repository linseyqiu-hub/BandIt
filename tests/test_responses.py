"""
Decision 10 (+ 8): what clients see, through the REAL routers and dependency.

App built by conftest.make_app: real routers, limiter, gate and Redis
client settings; fake model / Chroma / Claude (no lifespan, nothing heavy).
"""

import httpx
import pytest

from conftest import (
    ESSAY, QUESTION, REDIS_TEST_URL, SCORES, closed_port_url, make_app, rate_limit_settings,
)

pytestmark = pytest.mark.anyio


def client_for(app, ip="203.0.113.7"):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=(ip, 1234)),
        base_url="http://test",
    )


@pytest.fixture
def fake_feedback(monkeypatch):
    """Replace the RAG + Claude service; the router itself stays real."""
    monkeypatch.setattr("routers.feedback.generate_feedback", lambda **kw: "Nice essay.")


async def post_feedback(c):
    return await c.post("/feedback", json={"question": QUESTION, "essay": ESSAY, "scores": SCORES})


async def test_burst_exhausted_gives_429_with_retry_after(redis_client, fake_feedback):
    app = make_app(REDIS_TEST_URL, rate_limit=rate_limit_settings(feedback_burst=2))
    async with client_for(app) as c:
        codes = [(await post_feedback(c)).status_code for _ in range(2)]
        third = await post_feedback(c)
    await app.state.redis.aclose()

    assert codes == [200, 200]
    assert third.status_code == 429
    assert third.json()["detail"]["code"] == "RATE_LIMITED"
    assert int(third.headers["retry-after"]) >= 1


async def test_client_daily_cap_gives_429_daily_limit(redis_client, fake_feedback):
    app = make_app(REDIS_TEST_URL, rate_limit=rate_limit_settings(
        feedback_burst=10, feedback_client_daily=1,
    ))
    async with client_for(app) as c:
        await post_feedback(c)
        second = await post_feedback(c)
    await app.state.redis.aclose()

    assert second.status_code == 429
    assert second.json()["detail"]["code"] == "DAILY_LIMIT"


async def test_global_cap_looks_exactly_like_redis_down(redis_client, fake_feedback):
    """Never reveal the global cap: same status + body as Redis down."""
    await redis_client.set("quota:feedback:global", 100)
    capped = make_app(REDIS_TEST_URL)
    down = make_app(closed_port_url())

    async with client_for(capped) as c:
        global_cap = await post_feedback(c)
    async with client_for(down) as c:
        redis_down = await post_feedback(c)
    await capped.state.redis.aclose()
    await down.state.redis.aclose()

    assert global_cap.status_code == redis_down.status_code == 503
    assert global_cap.json() == redis_down.json()
    assert global_cap.headers["retry-after"] == "3600"     # generic, not "until midnight"
    assert redis_down.headers["retry-after"] == "5"


async def test_redis_down_score_fails_open(fake_feedback):
    app = make_app(closed_port_url())
    async with client_for(app) as c:
        score = await c.post("/score", json={"question": QUESTION, "essay": ESSAY})
    await app.state.redis.aclose()

    assert score.status_code == 200


async def test_ready_stays_200_when_redis_is_down():
    app = make_app(closed_port_url())
    async with client_for(app) as c:
        ready = await c.get("/ready")
    await app.state.redis.aclose()

    assert ready.status_code == 200
    assert ready.json()["redis"] == "down"


async def test_cors_exposes_retry_after(monkeypatch):
    """The browser hides Retry-After from frontend JS unless it's exposed."""
    monkeypatch.setenv("HF_TOKEN", "test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("RATE_LIMIT_HMAC_SECRET", "t" * 32)
    monkeypatch.setenv("CORS_ORIGINS", "http://localhost:5173")
    from main import create_app

    app = create_app()          # no lifespan under ASGITransport: nothing loads
    async with client_for(app) as c:
        r = await c.get("/health", headers={"Origin": "http://localhost:5173"})

    exposed = r.headers.get("access-control-expose-headers", "")
    assert "retry-after" in exposed.lower()
