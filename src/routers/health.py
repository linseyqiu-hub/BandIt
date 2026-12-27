"""
BandIt health router — liveness and readiness probes.

Two endpoints, two different questions, two different consequences:

  /health  (liveness)  — "is this process alive?"
                         Cheap, no dependencies, no I/O.
                         Failing means the process is wedged → restart it.

  /ready   (readiness) — "can this process serve a request right now?"
                         Checks loaded models + reachable dependencies +
                         that Chroma really holds our data.
                         Failing means stop routing traffic here, but do
                         NOT restart — restarting the API cannot fix Chroma.
                         Redis is reported in the body but never fails it.
Logging:
  /health  never logged — success is noise, and a hung process cannot log its
           own failure; Docker records failed probes (docker ps / inspect).
  /ready   logged ONLY when it fails, with which checks failed and the error
           TYPE (never the message). The request middleware skips both paths.

The HTTP STATUS CODE is the contract. Docker HEALTHCHECK, ALB target
groups and Kubernetes probes read the status code and never parse the
body. The body exists for humans debugging with curl.
"""

import logging
from anyio import to_thread
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from core.chroma import count_rows
from core.constants import MODEL_NAME
from ratelimit.limiter import LimiterUnavailable

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/")
async def root():
    return {"status": "ok"}


@router.get("/health")
async def health():
    """
    Liveness probe. Returns 200 if the process can respond at all.

    Deliberately does not check models or dependencies: a failure here
    should mean "restart this container", and restarting never fixes a
    downstream service.
    """
    return {"status": "alive"}


@router.get("/ready")
async def ready(request: Request):
    """
    Readiness probe. Returns 200 only if every resource needed to serve
    a scoring or feedback request is available; 503 otherwise.

    Reports the result of EVERY check rather than short-circuiting on the
    first failure, so one curl tells you the whole picture.

    `async def`: the Redis check uses the async client, which must stay on
    the event loop. Chroma's heartbeat() is still a BLOCKING network call,
    so it is sent to a worker thread (to_thread.run_sync) — a slow Chroma
    can't freeze the loop.

    Redis is REPORTED but does NOT decide readiness (decision 10): with
    Redis down, /score still works (fail open). Failing readiness would make
    a load balancer pull the whole api out of service, /score included.
    """
    state = request.app.state

    checks = {
        "model":      getattr(state, "inference_engine", None) is not None,
        "embeddings": getattr(state, "embedding_model", None) is not None,
        "llm":        getattr(state, "llm_client", None) is not None,
    }

    # Dependency checks: any failure is a failed check, not a 500 from this
    # endpoint. The error TYPE is kept for the log.
    errors: dict[str, str] = {}

    # Chroma lives in another container. Blocking call → worker thread.
    try:
        await to_thread.run_sync(state.chroma_client.heartbeat)
        checks["chroma"] = True
    except Exception as exc:
        checks["chroma"] = False
        errors["chroma"] = type(exc).__name__

    # Reachable is not enough: an empty Chroma answers heartbeat() too, and
    # /feedback would then run without example essays and without an error.
    # If heartbeat() failed, don't ask: a stuck Chroma would cost a second timeout.
    checks["chroma_data"] = False
    if checks["chroma"]:
        min_rows = state.settings.chroma.min_rows
        try:
            rows = await to_thread.run_sync(count_rows, state)
            checks["chroma_data"] = all(n >= min_rows for n in rows.values())
            if not checks["chroma_data"]:
                errors["chroma_data"] = (
                    f"essays={rows['essays']} questions={rows['questions']} min={min_rows}"
                )
        except Exception as exc:       # collection missing, or Chroma just died
            errors["chroma_data"] = type(exc).__name__

    # Redis: reported only. Uses the decision-7 timeouts (~0.5 s worst case).
    try:
        await state.rate_limiter.ping()
        redis_status = "ok"
    except LimiterUnavailable as exc:
        redis_status = "down"
        logger.warning("ready degraded redis=down reason=%s", exc.reason)

    ok = all(checks.values())
    if not ok:
        failed = [name for name, passed in checks.items() if not passed]
        logger.warning(
            "not ready failed_checks=%s errors=%s",
            ",".join(failed),
            ",".join(f"{name}:{err}" for name, err in errors.items()) or "-",
        )


    return JSONResponse(
        status_code=200 if ok else 503,
        content={
            "status": "ready" if ok else "not_ready",
            "model":  MODEL_NAME,
            "checks": checks,
            "redis":  redis_status,   # informational: never changes the status code
        },
    )