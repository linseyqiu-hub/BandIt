"""
BandIt app lifespan — phase 2 of startup: RESOURCES.

Phase 1 (create_app in main.py) has already loaded and validated settings
onto app.state.settings. This module turns those settings into live,
heavy resources once at startup, stores them on app.state, and releases
them on shutdown. It never reads the environment itself.

Shared-resource contract — read before adding anything to app.state
---------------------------------------------------------------------
Every object stored on app.state is created ONCE per process and shared by
every request. /feedback is a plain `def` endpoint, so FastAPI runs it on
worker threads (shared limiter of 40); /score's forward pass also runs on
worker threads (via the score gate, its own limiter). So these objects are
used from many threads AT THE SAME TIME.

Anything added here must therefore be:
  1. THREAD-SAFE for concurrent use — or guarded with a lock, or replaced
     with per-thread instances. Check the library SOURCE for the pinned
     version; do not assume, and do not rely on a concurrency test passing:
     races depend on timing, so a test can show a bug but never prove its
     absence. "We only read it" is not enough: some objects mutate hidden
     internal state when called (Hugging Face fast tokenizers store
     truncation/padding settings on a shared Rust object).
  2. CLOSED ON SHUTDOWN if it holds connections, sockets or files
     (HTTP clients, DB/Redis clients) — add it to the shutdown block.

Current resources on app.state:
  inference_engine  DeBERTa scorer       FAST tokenizer (Rust, transformers 5.x):
                                         guarded by a lock inside the engine around
                                         tokenization only. Forward pass (no_grad,
                                         read-only) runs unlocked. No close.
  embedding_model   MiniLM               FAST tokenizer: wrapped in ThreadSafeEmbedder
                                         (core/embedding.py), which locks encode().
                                         No close.
  chroma_client     Chroma HttpClient    wraps one httpx.Client (thread-safe pool).
                                         No public close; released with the process.
  llm_client        Anthropic            wraps one httpx.Client (thread-safe pool).
                                         timeout / max_retries from LLMSettings
                                         (SDK default is 600 s + 2 retries).
                                         Closed on shutdown.

ASYNC resources (Step 3) — a different rule:
  These belong to the event loop that created them (redis-py 8.2.0 asyncio
  client). Use them ONLY from the event loop — async dependencies and
  `async def` routes — NEVER from a worker thread or a `def` route.
  Thread-safety does not apply: everything on the loop runs one at a time.

  redis             redis.asyncio.Redis  owns a BlockingConnectionPool (decision 7).
                                         Closed on shutdown (aclose closes the pool).
  rate_limiter      RateLimiter          per-client limits via limit.lua. No close.
  score_gate        ScoreGate            in-memory /score permits + bulkhead. No close.
"""

import asyncio
from contextlib import asynccontextmanager
import logging

from anthropic import Anthropic
from chromadb import HttpClient
from chromadb.api import ClientAPI
from fastapi import FastAPI
from redis.asyncio import BlockingConnectionPool, Redis
from redis.asyncio.retry import Retry          # the ASYNC Retry — not redis.retry
from redis.backoff import NoBackoff
from sentence_transformers import SentenceTransformer
import torch

from core.constants import EMBEDDING_MODEL
from core.embedding import ThreadSafeEmbedder
from inference import BandItInferenceEngine
from ratelimit.limiter import LimiterUnavailable, RateLimiter
from ratelimit.score_gate import ScoreGate

logger = logging.getLogger(__name__)

CHROMA_CONNECT_ATTEMPTS = 15
CHROMA_MAX_BACKOFF_S = 8.0


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = app.state.settings   # ServingSettings, built by create_app()

    # ------------------------------------------------------------------ #
    # STARTUP                                                              #
    # ------------------------------------------------------------------ #
    # Order: the slow model load runs first, which also gives a freshly
    # started Chroma time to boot — so the retry below usually succeeds on
    # the first attempt. (compose's depends_on: service_healthy is the
    # primary guard; the retry is the safety net.)

    # 0. PyTorch threads per forward pass (decision 11b). FIRST: it must be
    #    set before any model code runs. Explicit, so the benchmark math has
    #    a known input instead of a machine-dependent default.
    torch.set_num_threads(settings.score_gate.torch_threads)
    logger.info("torch threads=%d", torch.get_num_threads())

    # 1. scoring model — checkpoint source passed in from settings
    logger.info("loading inference engine")
    registry = settings.registry
    app.state.inference_engine = BandItInferenceEngine(
        repo=registry.model_repo,
        version=registry.model_version,
        hf_token=registry.hf_token.get_secret_value(),   # unwrapped at point of use
    )
    # Warm-up: one request through the full path, single-threaded, before any
    # traffic — absorbs lazy first-call init so real users don't pay for it.
    app.state.inference_engine.warm_up()
    logger.info("inference engine ready")

    # 2. embedding model — same constant ingest and eval use, so the vectors
    #    we query with match the vectors Chroma was built with
    logger.info("loading embedding model model=%s", EMBEDDING_MODEL)
    #    Wrapped: its fast tokenizer is not safe to call from several threads.
    app.state.embedding_model = ThreadSafeEmbedder(SentenceTransformer(EMBEDDING_MODEL))
    app.state.embedding_model.encode("warm-up")      # same warm-up idea as above
    logger.info("embedding model ready")

    # 3. vector store
    app.state.chroma_client = await _connect_chroma(
        settings.chroma.host, settings.chroma.port, settings.chroma.timeout_s
    )

    # 4. LLM client — ONE per process, reused by every /feedback request.
    #    Reuses pooled TLS connections instead of a fresh handshake per call.
    #    timeout + max_retries (decision 11d): the SDK default (600 s, 2
    #    retries) could hold a /feedback thread for ~30 min on a hung call.
    app.state.llm_client = Anthropic(
        api_key=settings.llm.anthropic_api_key.get_secret_value(),
        timeout=settings.llm.llm_timeout_s,
        max_retries=settings.llm.llm_max_retries,
    )
    logger.info("llm client ready")

    # 5. Redis + rate limiter + score gate (Step 3).
    #    Every Redis failure fails FAST (decision 7); each timeout limits one
    #    stage of a call: wait for a pooled connection → connect → reply.
    app.state.redis = _connect_redis(settings.redis)
    app.state.rate_limiter = RateLimiter(app.state.redis, settings.rate_limit)
    app.state.score_gate = ScoreGate(settings.score_gate)
    #    One check at startup, WARNING only: Redis being down must not stop
    #    the api (per-route fail open / closed handles requests, decision 8).
    try:
        await app.state.rate_limiter.ping()
        logger.info("redis connected")
    except LimiterUnavailable as exc:
        logger.warning("redis not reachable at startup reason=%s", exc.reason)

    logger.info("all resources loaded, app ready")

    yield

    # ------------------------------------------------------------------ #
    # SHUTDOWN                                                             #
    # ------------------------------------------------------------------ #
    logger.info("shutting down")
    app.state.llm_client.close()   # release its HTTP connection pool
    await app.state.redis.aclose() # from_pool → also disconnects the pool
    # inference_engine / embedding_model: plain in-memory objects, nothing to close.
    # chroma_client: no public close() in chromadb 1.5.9; freed with the process.
    logger.info("shutdown complete")

def _connect_redis(redis_settings) -> Redis:
    """
    Build the async Redis client (decision 7). Lazy: no network I/O here;
    the first command opens the first connection.

    BlockingConnectionPool, not ConnectionPool: when all connections are
    busy, a request WAITS (up to redis_pool_timeout_s) instead of failing at
    once — the plain pool would make a traffic spike skip the limiter.

    Redis.from_pool: the client OWNS the pool, so aclose() at shutdown
    disconnects it too (Redis(connection_pool=pool) would not).
    """
    s = redis_settings
    pool = BlockingConnectionPool.from_url(
        s.redis_url,
        max_connections=s.redis_max_connections,
        timeout=s.redis_pool_timeout_s,               # stage 1: wait for a free connection
        socket_connect_timeout=s.redis_connect_timeout_s,  # stage 2: TCP connect
        socket_timeout=s.redis_socket_timeout_s,      # stage 3: wait for the reply
        retry=Retry(NoBackoff(), s.redis_retries),
    )
    return Redis.from_pool(pool)


async def _connect_chroma(host: str, port: int, timeout_s: float) -> ClientAPI:
    """
    Connect to Chroma with exponential backoff and return a client that has
    PROVEN it works (heartbeat succeeded).

    A client is only returned after its heartbeat passes, so a half-working
    client from a failed attempt can never leak out. (The previous version
    assigned the client before the heartbeat, so a flapping Chroma could
    leave a stale, unreachable client behind and startup would report
    success.)

    Uses await asyncio.sleep, not time.sleep: lifespan is async, and a
    blocking sleep would freeze the event loop for its whole duration.
    """
    logger.info("connecting to chroma host=%s port=%d", host, port)

    for attempt in range(1, CHROMA_CONNECT_ATTEMPTS + 1):
        try:
            candidate = HttpClient(host=host, port=port)
            # chromadb-client 1.5.9 has no setting for this (it uses
            # timeout=None), so we change its internal httpx client.
            # tests/test_chroma_timeout.py fails if an update breaks it.
            candidate._server._session.timeout = timeout_s
            candidate.heartbeat()
            logger.info("chroma connected attempt=%d", attempt)
            return candidate                      # only a proven client leaves
        except Exception as exc:
            if attempt == CHROMA_CONNECT_ATTEMPTS:
                break                             # no pointless sleep after the last try
            wait = min(0.5 * 2 ** (attempt - 1), CHROMA_MAX_BACKOFF_S)   # 0.5, 1, 2, 4, 8, 8, ...
            logger.warning(
                    "chroma not ready error=%s retry_in_s=%.1f attempt=%d/%d",
                    type(exc).__name__, wait, attempt, CHROMA_CONNECT_ATTEMPTS,
                )
            await asyncio.sleep(wait)

    raise RuntimeError(
        f"ChromaDB not reachable at {host}:{port} "
        f"after {CHROMA_CONNECT_ATTEMPTS} attempts"
    )