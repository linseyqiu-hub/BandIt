"""
Shared fixtures for the Step 3 tests (rate limiter + score gate).

Real Redis for the tests that need a WORKING Redis:
    docker compose --profile test up -d redis-test     # 127.0.0.1:6380
    python -m pytest -q
    docker compose --profile test down
If it isn't running, those tests SKIP with a message; everything else runs.
Override the address with REDIS_TEST_URL. Database 15 is emptied before
and after every test — never point this at real data.

Failure tests (Redis down / hung / pool busy) don't need redis-test:
"down" is a closed port, "hung" is a socket that never answers.

Async tests use anyio's built-in pytest plugin (@pytest.mark.anyio):
no extra dependency.
"""

import os
import socket
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from core.lifespan import _connect_redis
from core.settings import RateLimitSettings, RedisSettings, ScoreGateSettings
from ratelimit.limiter import RateLimiter
from ratelimit.score_gate import ScoreGate

REDIS_TEST_URL = os.environ.get("REDIS_TEST_URL", "redis://127.0.0.1:6380/15")
TEST_SECRET = "t" * 32

QUESTION = "Some people think technology makes life more complicated. Discuss both views."
ESSAY = " ".join(["word"] * 260)          # valid: 50..1200 words
SCORES = {
    "task_response": 6.5, "coherence_cohesion": 6.5, "lexical_resource": 6.5,
    "grammatical_range_accuracy": 6.5, "overall": 6.5,
}


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def redis_client():
    """A WORKING Redis (redis-test). Skips the test if it isn't running."""
    client = Redis.from_url(REDIS_TEST_URL, socket_connect_timeout=0.5, socket_timeout=0.5)
    try:
        await client.ping()
    except (RedisConnectionError, RedisTimeoutError, OSError):
        await client.aclose()
        pytest.skip(
            f"redis-test not reachable at {REDIS_TEST_URL} — "
            "run: docker compose --profile test up -d redis-test"
        )
    await client.flushdb()
    yield client
    await client.flushdb()
    await client.aclose()


def rate_limit_settings(**overrides) -> RateLimitSettings:
    return RateLimitSettings(rate_limit_hmac_secret=TEST_SECRET, **overrides)


def make_limiter(redis_client, **overrides) -> RateLimiter:
    return RateLimiter(redis_client, rate_limit_settings(**overrides))


def closed_port_url() -> str:
    """A Redis URL where nothing listens → connection refused ("down")."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return f"redis://127.0.0.1:{port}/0"


@pytest.fixture
def hung_redis_url():
    """A server that accepts connections and never answers ("hung")."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(50)
    port = srv.getsockname()[1]
    accepted = []
    stop = threading.Event()

    def accept_forever():
        srv.settimeout(0.1)
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
                accepted.append(conn)          # keep it open, never reply
            except OSError:
                continue

    t = threading.Thread(target=accept_forever, daemon=True)
    t.start()
    yield f"redis://127.0.0.1:{port}/0"
    stop.set()
    t.join(timeout=1)
    for c in accepted:
        c.close()
    srv.close()


class FakeEngine:
    """Stands in for BandItInferenceEngine: sleeps instead of a forward pass,
    and records how many 'passes' ran at the same time."""

    def __init__(self, pass_s: float = 0.2):
        self.pass_s = pass_s
        self.running = 0
        self.peak = 0
        self._lock = threading.Lock()

    def score_with_metadata(self, question, essay):
        with self._lock:
            self.running += 1
            self.peak = max(self.peak, self.running)
        time.sleep(self.pass_s)
        with self._lock:
            self.running -= 1
        scores = {k: 6.5 for k in (
            "Task_Response", "Coherence_Cohesion", "Lexical_Resource",
            "Range_Accuracy", "Overall",
        )}
        return {"scores": scores, "word_count": 260, "token_count": 300, "truncated": False}


MIN_ROWS = 100                            # CHROMA_MIN_ROWS in the test app


class FakeChroma:
    """rows: collection name -> row count. A name that is not in rows does
    not exist, and get_collection raises, like the real client."""

    def __init__(self, rows=None):
        self.rows = {"essays": MIN_ROWS, "questions": MIN_ROWS} if rows is None else rows

    def heartbeat(self):
        return 1

    def get_collection(self, name, embedding_function=None):
        if name not in self.rows:
            raise ValueError(f"Collection {name} does not exist")
        return SimpleNamespace(count=lambda: self.rows[name])


def make_app(
    redis_url: str, *, rate_limit=None, gate_settings=None, engine=None, rate_limited=True,
    chroma_rows=None,
) -> FastAPI:
    """A FastAPI app with the REAL routers, limiter and gate, but fake
    model/Chroma/LLM objects. No lifespan, so nothing heavy loads.

    rate_limited=False switches the per-client rate-limit dependencies off
    (FastAPI dependency_overrides), for tests that measure only the score
    gate and must not depend on Redis at all.
    """
    from ratelimit.dependency import limit_feedback, limit_score
    from routers import feedback, health, scoring   # import here: routers import the model module

    app = FastAPI()
    rl = rate_limit or rate_limit_settings()
    app.state.settings = SimpleNamespace(
        rate_limit=rl, chroma=SimpleNamespace(min_rows=MIN_ROWS),
    )
    app.state.redis = _connect_redis(RedisSettings(redis_url=redis_url))
    app.state.rate_limiter = RateLimiter(app.state.redis, rl)
    app.state.score_gate = ScoreGate(gate_settings or ScoreGateSettings(
        score_permits=1, score_max_waiting=2, score_max_wait_s=5,
    ))
    app.state.inference_engine = engine or FakeEngine()
    app.state.embedding_model = object()
    app.state.llm_client = object()
    app.state.chroma_client = FakeChroma(chroma_rows)
    for r in (scoring, feedback, health):
        app.include_router(r.router)
    if not rate_limited:
        async def no_limit():
            return None
        app.dependency_overrides[limit_score] = no_limit
        app.dependency_overrides[limit_feedback] = no_limit
    return app