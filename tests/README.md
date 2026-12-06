# Tests

## Run

```
docker compose --profile test up -d redis-test   # throwaway Redis on 127.0.0.1:6380
python -m pytest -q
docker compose --profile test down
```

Without `redis-test`, the tests that need a working Redis **skip** with a
message; everything else still runs. Use another address with
`REDIS_TEST_URL` (database 15 is emptied before and after every test —
never point it at real data).

| File | What it proves | Needs redis-test |
| --- | --- | --- |
| `test_identity.py` | Client key = HMAC of the IP; IPv6 by /64; no IP in the key | No |
| `test_limit_script.py` | `limit.lua`: burst under concurrency, refill, daily caps, all-or-nothing, TTLs | Yes |
| `test_limiter_failures.py` | Redis down / hung / pool busy → fail fast with the right `reason` | Pool busy only |
| `test_responses.py` | 429 / 503 bodies and `Retry-After`; global cap = Redis down; fail open/closed; `/ready`; CORS | Partly |
| `test_score_gate.py` | `/score` gate: max N passes, queue full, wait timeout, bulkhead, invalid essay skips the line | No |
| `test_feedback_logging.py`, `test_logging_redaction.py` | Logging guarantees (Step 4b) | No |

## Manual check: Redis persistence (AOF)

Not a pytest test — it needs the real compose Redis:

```
docker compose exec redis redis-cli config get appendonly   # → appendonly yes
docker compose exec redis redis-cli set quota:aof-check 7
docker compose restart redis
docker compose exec redis redis-cli get quota:aof-check      # → "7"  (survived the restart)
docker compose exec redis redis-cli del quota:aof-check
```
