"""
core/settings.py — environment-dependent configuration, grouped by subsystem.

Contract:
    - Importing this module reads NOTHING. It only defines classes.
    - A group reads and validates its env vars when it is instantiated,
      e.g. ChromaSettings(). Entrypoints do that once, at startup.
    - Each entrypoint loads only the groups it needs:

          serving : ServingSettings.load()   (chroma, registry, llm, redis, api,
                                              rate_limit, score_gate)
          ingest  : load_groups(ChromaSettings)
          eval    : load_groups(ChromaSettings, EvalLLMSettings)

Where values come from (highest priority first):
    1. Real environment variables  — what compose / ECS inject into a container
    2. env/<group>.env files        — read on the host; silently skipped if absent,
                                      so the same code works inside a container
    3. Field defaults below

Secrets are typed SecretStr: they print as '**********' in logs, reprs and
tracebacks. Call .get_secret_value() only at the point of use.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


# ── Env file locations ──────────────────────────────────────────────────
# Anchored to the repo root (this file is src/core/settings.py), NOT the
# current working directory — so host runs find env/ no matter where you
# launch from. In a container env/ does not exist and the files are skipped.
REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_DIR = REPO_ROOT / "env"

CONFIG_ENV = ENV_DIR / "config.env"   # non-secret, shared by every group
HF_ENV = ENV_DIR / "hf.env"           # HF_TOKEN
LLM_ENV = ENV_DIR / "llm.env"         # ANTHROPIC_API_KEY
EVAL_ENV = ENV_DIR / "eval.env"       # GROQ_API_KEY, GEMINI_API_KEY
RATELIMIT_ENV = ENV_DIR / "ratelimit.env"   # RATE_LIMIT_HMAC_SECRET


# Required values must be non-empty. Without this, a blank line like
# "ANTHROPIC_API_KEY=" in an env file yields "" — which passes a plain
# "required" check and only fails later as a confusing 401 at request time.
NonEmptySecret = Annotated[SecretStr, Field(min_length=1)]
NonEmptyStr = Annotated[str, Field(min_length=1)]


class _GroupSettings(BaseSettings):
    """Common behaviour for every settings group."""

    model_config = SettingsConfigDict(
        env_file=(CONFIG_ENV,),
        env_file_encoding="utf-8",
        case_sensitive=False,
        # A group only claims the vars it declares; anything else in an env
        # file or the environment belongs to another group and is ignored.
        extra="ignore",
    )


# ── Groups ──────────────────────────────────────────────────────────────

class ChromaSettings(_GroupSettings):
    """Vector store connection. Used by serving, ingest and eval."""

    model_config = SettingsConfigDict(env_prefix="CHROMA_")

    host: str = "localhost"   # CHROMA_HOST
    port: int = 8000          # CHROMA_PORT — "8000" is coerced to int, "abc" fails

    # CHROMA_MIN_ROWS — /ready fails if a collection has fewer rows than this.
    # Set by hand from the CSV, NEVER by ingest: the process that writes the
    # data must not also set the number it is checked against.
    min_rows: int = Field(1, ge=1)

    # CHROMA_TIMEOUT_S — how long one call may wait without any answer.
    # The library's default is NO limit: a stuck Chroma would hold a worker
    # thread forever, and /score uses the same threads.
    # 5 is a placeholder until the benchmark.
    timeout_s: float = Field(5.0, gt=0)


class ModelRegistrySettings(_GroupSettings):
    """Where the scoring checkpoint comes from. Serving only."""

    model_config = SettingsConfigDict(env_file=(CONFIG_ENV, HF_ENV))

    model_repo: str = "burgerFlipperF/bandit-scorer"   # MODEL_REPO
    model_version: NonEmptyStr                         # MODEL_VERSION — required:
                                                       # a wrong default is worse than crashing
    hf_token: NonEmptySecret                           # HF_TOKEN — required: a cold start
                                                       # (empty cache) needs it for the private repo


class LLMSettings(_GroupSettings):
    """Production feedback LLM. Serving only."""

    model_config = SettingsConfigDict(env_file=(CONFIG_ENV, LLM_ENV))

    anthropic_api_key: NonEmptySecret           # ANTHROPIC_API_KEY — required
    llm_model: str = "claude-sonnet-4-6"        # LLM_MODEL
    llm_max_tokens: int = 600                   # LLM_MAX_TOKENS

    # Decision 11d. Placeholder until the latency benchmark script:
    # final value = slowest observed llm_ms x 1.5-2.
    llm_timeout_s: float = Field(120.0, gt=0)   # LLM_TIMEOUT_S
    # 1 retry: worst case one user request = 2 Claude calls (accepted, option A).
    llm_max_retries: int = Field(1, ge=0)       # LLM_MAX_RETRIES


class EvalLLMSettings(_GroupSettings):
    """Generator + judge models for the eval harness. Eval only — never serving."""

    model_config = SettingsConfigDict(env_file=(CONFIG_ENV, EVAL_ENV))

    groq_api_key: NonEmptySecret      # GROQ_API_KEY — required
    gemini_api_key: NonEmptySecret    # GEMINI_API_KEY — required


class RedisSettings(_GroupSettings):
    """Rate limiter backend. Serving only."""

    redis_url: str = "redis://localhost:6379/0"   # REDIS_URL

    # Decision 7. redis-py 8.2.0 defaults (5 s timeouts, 10 retries) make a
    # hung Redis cost ~60 s per call; these make every failure fail fast.
    # Each one limits a different stage of one call:
    redis_pool_timeout_s: float = Field(0.25, gt=0)     # REDIS_POOL_TIMEOUT_S — wait for a free pooled connection (busy)
    redis_connect_timeout_s: float = Field(0.25, gt=0)  # REDIS_CONNECT_TIMEOUT_S — TCP connect (down)
    redis_socket_timeout_s: float = Field(0.25, gt=0)   # REDIS_SOCKET_TIMEOUT_S — wait for the reply (hung)
    redis_retries: int = Field(1, ge=0)                 # REDIS_RETRIES — absorbs one stale pooled connection
    redis_max_connections: int = Field(20, gt=0)        # REDIS_MAX_CONNECTIONS — BlockingConnectionPool size


class RateLimitSettings(_GroupSettings):
    """Per-client and global request limits (decisions 1, 2, 8). Serving only."""

    model_config = SettingsConfigDict(env_file=(CONFIG_ENV, RATELIMIT_ENV))

    # Key for HMAC-SHA256(secret, ip). Secret: lives in env/ratelimit.env,
    # never in config.env. Changing it resets every bucket (new keys).
    rate_limit_hmac_secret: NonEmptySecret       # RATE_LIMIT_HMAC_SECRET — required

    # /feedback: token bucket + per-client daily cap + global daily cap
    feedback_burst: int = Field(5, ge=1)          # FEEDBACK_BURST — bucket capacity
    feedback_refill_s: float = Field(180, gt=0)   # FEEDBACK_REFILL_S — seconds per token
    feedback_client_daily: int = Field(30, ge=1)  # FEEDBACK_CLIENT_DAILY
    feedback_global_daily: int = Field(100, ge=1) # FEEDBACK_GLOBAL_DAILY — ~$1.50/day

    # /score: token bucket only
    score_burst: int = Field(10, ge=1)            # SCORE_BURST
    score_refill_s: float = Field(30, gt=0)       # SCORE_REFILL_S

    # What a route does when Redis can't be reached (decision 8)
    feedback_on_redis_down: Literal["open", "closed"] = "closed"   # FEEDBACK_ON_REDIS_DOWN
    score_on_redis_down: Literal["open", "closed"] = "open"        # SCORE_ON_REDIS_DOWN

    @field_validator("rate_limit_hmac_secret")
    @classmethod
    def _long_enough(cls, value: SecretStr) -> SecretStr:
        # A short secret is guessable, and then the hashed IPs can be brute-forced.
        if len(value.get_secret_value()) < 32:
            raise ValueError("must be at least 32 characters")
        return value


class ScoreGateSettings(_GroupSettings):
    """/score inference limiter (decision 11). Serving only.

    Placeholders until the m7i-flex.large benchmark (PyTorch threads {1,2} x permits
    {1,2,3}). Queue cap and wait timeout come from patience B and pass time T:
        score_max_waiting = floor(B / T) - 1
        score_max_wait_s  = B - T
    (B = 15 s, T = 2 s estimate.)
    """

    score_permits: int = Field(1, ge=1)            # SCORE_PERMITS — forward passes at once
    score_max_waiting: int = Field(6, ge=0)        # SCORE_MAX_WAITING — queue cap (0 = never wait)
    score_max_wait_s: float = Field(13.0, gt=0)    # SCORE_MAX_WAIT_S — safety-net timeout
    torch_threads: int = Field(2, ge=1)            # TORCH_THREADS — PyTorch threads inside one pass


class ApiSettings(_GroupSettings):
    """HTTP-layer behaviour. Serving only."""

    # NoDecode: by default pydantic-settings parses list fields as JSON, so
    # "a,b" would fail. We take the raw string and split it ourselves.
    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["*"])

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_comma_list(cls, value):
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value
    # LOG_LEVEL — root logger level, applied by core/logging_setup.py.
    # A typo (LOG_LEVEL=INFOO) fails at startup like any other bad setting.
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_log_level(cls, value):
        return value.strip().upper() if isinstance(value, str) else value


# ── Loading ─────────────────────────────────────────────────────────────

class SettingsError(RuntimeError):
    """Raised when one or more settings groups fail validation."""


_EMPTY_ERRORS = {"too_short", "string_too_short"}


def _env_var_name(group: type[BaseSettings], field: str) -> str:
    prefix = group.model_config.get("env_prefix", "")
    return f"{prefix}{field}".upper()


def load_groups(*groups: type[BaseSettings]) -> tuple[BaseSettings, ...]:
    """
    Instantiate each group, collecting EVERY validation error before failing,
    so one crash reports all missing/invalid vars instead of one per restart.

    The error message names env vars only — never their values. (pydantic's
    own error text includes the offending input, which could be a secret.)
    """
    loaded, problems = [], []

    for group in groups:
        try:
            loaded.append(group())
        except ValidationError as exc:
            for err in exc.errors(include_input=False, include_url=False):
                field = str(err["loc"][0]) if err["loc"] else "?"
                msg = "is set but empty" if err["type"] in _EMPTY_ERRORS else err["msg"]
                problems.append(
                    f"  {group.__name__}: {_env_var_name(group, field)} — {msg}"
                )

    if problems:
        raise SettingsError(
            "invalid configuration — fix these env vars and restart:\n"
            + "\n".join(problems)
        )
    return tuple(loaded)


@dataclass(frozen=True)
class ServingSettings:
    """Typed bundle for the api process, so code can write settings.llm.llm_model."""

    chroma: ChromaSettings
    registry: ModelRegistrySettings
    llm: LLMSettings
    redis: RedisSettings
    api: ApiSettings
    rate_limit: RateLimitSettings
    score_gate: ScoreGateSettings

    @classmethod
    def load(cls) -> "ServingSettings":
        return cls(*load_groups(
            ChromaSettings,
            ModelRegistrySettings,
            LLMSettings,
            RedisSettings,
            ApiSettings,
            RateLimitSettings,
            ScoreGateSettings,
        ))