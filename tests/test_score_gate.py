"""
Decision 11: the /score gate — "is the CPU free right now?"

No Redis involved: the router test switches the per-client rate limiter
off (rate_limited=False), so ONLY the gate acts and timings measure only
the gate. (Earlier version relied on "Redis down → fail open", but on
Windows a refused connection takes ~0.5 s to fail, which leaked into the
timings.) The model is a FakeEngine that sleeps instead of computing.
"""

import threading
import time

import anyio
import httpx
import pytest

from conftest import ESSAY, QUESTION, FakeEngine, closed_port_url, make_app
from core.settings import ScoreGateSettings
from ratelimit.score_gate import ScoreBusy, ScoreGate

pytestmark = pytest.mark.anyio


def gate(permits=1, max_waiting=5, max_wait_s=5.0) -> ScoreGate:
    return ScoreGate(ScoreGateSettings(
        score_permits=permits, score_max_waiting=max_waiting, score_max_wait_s=max_wait_s,
    ))


def slow_pass(seconds, record=None):
    def fn(wait_ms):                        # the gate passes wait_ms last
        if record is not None:
            record.append(wait_ms)
        time.sleep(seconds)
        return "ok"
    return fn


async def test_never_more_than_n_passes_at_once():
    engine = FakeEngine(pass_s=0.1)
    g = gate(permits=2, max_waiting=10)

    async with anyio.create_task_group() as tg:
        for _ in range(6):
            tg.start_soon(g.run, lambda wait_ms: engine.score_with_metadata("q", "e"))

    assert engine.peak == 2


async def test_queue_full_is_rejected_immediately():
    g = gate(permits=1, max_waiting=1)
    results = []

    async def call():
        try:
            results.append(await g.run(slow_pass(0.3)))
        except ScoreBusy as busy:
            results.append(busy)

    async with anyio.create_task_group() as tg:
        tg.start_soon(call)                 # runs
        await anyio.sleep(0.02)
        tg.start_soon(call)                 # waits (line = 1)
        await anyio.sleep(0.02)
        t0 = time.perf_counter()
        with pytest.raises(ScoreBusy) as exc:
            await g.run(slow_pass(0.3))     # line full
        rejected_in = time.perf_counter() - t0

    assert exc.value.reason == "queue_full"
    assert rejected_in < 0.05
    assert results == ["ok", "ok"]


async def test_wait_timeout_covers_only_the_wait():
    g = gate(permits=1, max_waiting=5, max_wait_s=0.15)
    outcome = {}

    async def first():
        outcome["first"] = await g.run(slow_pass(0.3))     # longer than max_wait_s: never cut

    async with anyio.create_task_group() as tg:
        tg.start_soon(first)
        await anyio.sleep(0.02)
        with pytest.raises(ScoreBusy) as exc:
            await g.run(slow_pass(0.3))

    assert exc.value.reason == "wait_timeout"
    assert 140 <= exc.value.wait_ms < 300
    assert outcome["first"] == "ok"


async def test_wait_ms_is_passed_to_the_function():
    g = gate(permits=1)
    waits = []

    async with anyio.create_task_group() as tg:
        tg.start_soon(g.run, slow_pass(0.2, waits))
        await anyio.sleep(0.02)
        tg.start_soon(g.run, slow_pass(0.2, waits))

    assert waits[0] < 50 and 150 <= waits[1] < 400


async def test_bulkhead_score_runs_while_the_shared_40_are_full():
    """/score has its own thread counter: blocked `def` work can't starve it."""
    release = threading.Event()
    g = gate(permits=1)

    async with anyio.create_task_group() as tg:
        for _ in range(40):                  # fill anyio's shared limiter (the 40)
            tg.start_soon(anyio.to_thread.run_sync, release.wait)
        await anyio.sleep(0.1)
        assert anyio.to_thread.current_default_thread_limiter().borrowed_tokens == 40

        with anyio.fail_after(2):
            assert await g.run(slow_pass(0.05)) == "ok"
        release.set()


async def test_router_busy_gives_503_score_busy_and_invalid_essay_skips_the_line():
    app = make_app(
        closed_port_url(),                                   # never contacted: limiter is off
        gate_settings=ScoreGateSettings(score_permits=1, score_max_waiting=0, score_max_wait_s=5),
        engine=FakeEngine(pass_s=0.3),
        rate_limited=False,
    )
    transport = httpx.ASGITransport(app=app, client=("203.0.113.7", 1))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        async def first_request():
            await c.post("/score", json={"question": QUESTION, "essay": ESSAY})

        async with anyio.create_task_group() as tg:
            tg.start_soon(first_request)
            await anyio.sleep(0.05)                          # the permit is taken

            busy = await c.post("/score", json={"question": QUESTION, "essay": ESSAY})
            t0 = time.perf_counter()
            invalid = await c.post("/score", json={"question": QUESTION, "essay": "too short"})
            invalid_in = time.perf_counter() - t0
    await app.state.redis.aclose()

    assert busy.status_code == 503
    assert busy.json()["detail"]["code"] == "SCORE_BUSY"
    assert busy.headers["retry-after"] == "10"
    assert invalid.status_code == 400                        # checked before the gate
    assert invalid_in < 0.1