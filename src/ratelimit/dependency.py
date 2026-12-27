"""
ratelimit/dependency.py — the guard at the door (decisions 8, 10).

A FastAPI dependency runs BEFORE the route. Returning normally lets the
route run; raising HTTPException stops the request there and the route
never runs. Attached per route:

    @router.post("/feedback", dependencies=[Depends(limit_feedback)])

Flow for one request:
    key      = limiter.key_for(request)          who is this (HMAC of IP)
    decision = await limiter.acquire_<route>()   one atomic trip to Redis
    allowed            → return, route runs
    refused            → 429 / 503 with Retry-After, route never runs
    Redis unreachable  → per-route policy: open (continue) or closed (503)

`async def` on purpose: it only awaits redis.asyncio, so a rejected
request never takes a worker thread. Never call blocking code here.

Logging (agreed design): accepted and rejected requests INFO, limiter
unavailable WARNING, client = first 8 hex chars of the key — never the raw IP.
Accepted lines let us count users: the number of different client values.
"""

import logging

from fastapi import HTTPException, Request

from ratelimit.identity import log_id
from ratelimit.limiter import Decision, LimiterUnavailable

logger = logging.getLogger(__name__)

# Same code + message for "global cap reached" and "Redis down on /feedback":
# from outside the two are indistinguishable (don't reveal the global cap).
FEEDBACK_UNAVAILABLE = {
    "code": "FEEDBACK_UNAVAILABLE",
    "message": "Feedback is temporarily unavailable, please try again later. "
               "Scoring still works.",
}
REDIS_DOWN_RETRY_AFTER_S = 5
GLOBAL_CAP_RETRY_AFTER_S = 3600   # generic on purpose: midnight would reveal a daily cap


async def limit_feedback(request: Request) -> None:
    await _enforce(request, "feedback")


async def limit_score(request: Request) -> None:
    await _enforce(request, "score")


async def _enforce(request: Request, route: str) -> None:
    state = request.app.state
    limiter = state.rate_limiter
    key = limiter.key_for(request)

    try:
        if route == "feedback":
            decision = await limiter.acquire_feedback(key)
        else:
            decision = await limiter.acquire_score(key)
    except LimiterUnavailable as e:
        policy = getattr(state.settings.rate_limit, f"{route}_on_redis_down")
        # reason: pool_busy | timeout | connect — each needs a different fix
        logger.warning(
            "limiter unavailable route=%s policy=%s reason=%s",
            route, policy, e.reason,
        )
        if policy == "open":
            _log_accepted(route, key)
            return
        raise HTTPException(
            status_code=503,
            detail=FEEDBACK_UNAVAILABLE if route == "feedback" else _score_unavailable(),
            headers={"Retry-After": str(REDIS_DOWN_RETRY_AFTER_S)},
        )

    if decision.allowed:
        _log_accepted(route, key)
        return

    logger.info(
        "rate limited route=%s bucket=%s retry_after_s=%d client=%s",
        route, decision.bucket, decision.retry_after_s, log_id(key),
    )
    raise _rejection(decision)


def _log_accepted(route: str, key: str) -> None:
    logger.info("request accepted route=%s client=%s", route, log_id(key))


def _rejection(decision: Decision) -> HTTPException:
    if decision.bucket == "global_daily":
        return HTTPException(
            status_code=503,
            detail=FEEDBACK_UNAVAILABLE,
            headers={"Retry-After": str(GLOBAL_CAP_RETRY_AFTER_S)},
        )

    retry = decision.retry_after_s
    if decision.bucket == "client_daily":
        detail = {
            "code": "DAILY_LIMIT",
            "message": "Daily feedback limit reached, try again tomorrow.",
        }
    else:  # client_burst, score_burst
        detail = {
            "code": "RATE_LIMITED",
            "message": f"Too many requests, try again in {retry} seconds.",
        }
    return HTTPException(status_code=429, detail=detail, headers={"Retry-After": str(retry)})


def _score_unavailable() -> dict:
    # Only reached if SCORE_ON_REDIS_DOWN=closed (default is open).
    return {
        "code": "SCORE_UNAVAILABLE",
        "message": "Scoring is temporarily unavailable, please try again later.",
    }