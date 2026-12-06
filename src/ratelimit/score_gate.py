"""
ratelimit/score_gate.py — the /score inference limiter (decision 11).

The rate limiter (limit.lua) asks "has THIS CLIENT used too much over time?"
This gate asks a different question: "is THIS CPU too busy RIGHT NOW?"
It doesn't care who you are; every /score request shares one line.
State lives in this process's memory, not in Redis.

    gate.run(fn, *args)
      a. line already full?           → ScoreBusy("queue_full")    quick reject
      b. wait for a permit (≤ max)    → ScoreBusy("wait_timeout")  safety net
      c. run fn in a worker thread    (the forward pass; never times out)
      d. give the permit back

Two limiters, same size N:
    _permits  the waiting line: who may compute now. Acquired by hand, so
              the timeout covers ONLY the wait, never the forward pass.
    _threads  which counter pays for the worker thread: /score's own, not
              the shared 40 that `def` routes like /feedback use (bulkhead).
              Only permit holders reach it, so it never makes anyone wait.
              (Passing _permits to run_sync instead raises RuntimeError:
              the task already holds one of its tokens.)

Waiting tasks are parked on the event loop (anyio's wait queue): no thread,
loop not blocked. Async object — use only from the event loop.
"""

import time
from collections.abc import Callable
from typing import Any

import anyio
from anyio import to_thread

from core.settings import ScoreGateSettings


class ScoreBusy(Exception):
    """Rejected by the gate. reason: queue_full | wait_timeout."""

    def __init__(self, reason: str, waiting: int, wait_ms: int):
        super().__init__(reason)
        self.reason = reason
        self.waiting = waiting
        self.wait_ms = wait_ms


class ScoreGate:
    def __init__(self, settings: ScoreGateSettings):
        self._permits = anyio.CapacityLimiter(settings.score_permits)
        self._threads = anyio.CapacityLimiter(settings.score_permits)
        self._max_waiting = settings.score_max_waiting
        self._max_wait_s = settings.score_max_wait_s

    async def run(self, fn: Callable[..., Any], *args: Any) -> Any:
        """Run fn(*args, wait_ms) in a worker thread once a permit is free.

        wait_ms (time spent in line) is passed as the LAST argument so the
        function can put it on its log line.
        """
        t0 = time.perf_counter()

        # a. Quick reject: no free permit and the line is already at the cap.
        stats = self._permits.statistics()
        if stats.borrowed_tokens >= stats.total_tokens and stats.tasks_waiting >= self._max_waiting:
            raise ScoreBusy("queue_full", stats.tasks_waiting, 0)

        # b. Wait for a permit. fail_after wraps ONLY the wait.
        try:
            with anyio.fail_after(self._max_wait_s):
                await self._permits.acquire()
        except TimeoutError:
            raise ScoreBusy(
                "wait_timeout",
                self._permits.statistics().tasks_waiting,
                _ms_since(t0),
            ) from None

        wait_ms = _ms_since(t0)

        # c + d. Run the pass in a thread from /score's own counter; always
        # give the permit back, even if the pass raises.
        try:
            return await to_thread.run_sync(fn, *args, wait_ms, limiter=self._threads)
        finally:
            self._permits.release()


def _ms_since(t0: float) -> int:
    return int((time.perf_counter() - t0) * 1000)