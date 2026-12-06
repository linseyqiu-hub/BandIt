-- ratelimit/limit.lua — all-or-nothing rate-limit check (decisions 2-6)
--
-- One token bucket + zero or more daily counters, checked together.
-- Every check passes → take a token, count the request, return {1}.
-- Any check fails    → change NOTHING, return {0, bucket_name, retry_after_s}.
-- Runs atomically: Redis executes the whole script before any other command.
--
-- KEYS[1]       token bucket (hash: tokens, last_ts)     e.g. rl:feedback:<key>
-- KEYS[2..n]    daily counters (string ints)             e.g. quota:feedback:<key>
--
-- ARGV[1]       capacity      (burst, tokens)
-- ARGV[2]       refill_s      (seconds per token)
-- ARGV[3]       name of the bucket for logs   ("client_burst" / "score_burst")
-- ARGV[4..]     one pair per counter, in KEYS order: cap, name
--               e.g. 30, "client_daily", 100, "global_daily"
--
-- Rules kept:
--   - key names come only from KEYS (never built here)
--   - time comes only from Redis TIME (one clock for every api container)
--   - return values are integers / strings (Lua numbers are cut to integers)

local t = redis.call('TIME')                    -- {seconds, microseconds}, as strings
local now_s = tonumber(t[1])
local now = now_s + tonumber(t[2]) / 1000000
-- Daily counters expire at the next 00:00 UTC (fixed window, same for everyone)
local next_midnight = (math.floor(now_s / 86400) + 1) * 86400

local capacity = tonumber(ARGV[1])
local refill_s = tonumber(ARGV[2])
local bucket_name = ARGV[3]

-- 1. Token bucket: lazy refill. Missing key = full bucket.
local state = redis.call('HMGET', KEYS[1], 'tokens', 'last_ts')
local tokens = tonumber(state[1])
local last_ts = tonumber(state[2])
if tokens == nil or last_ts == nil then
  tokens = capacity
  last_ts = now
end
local elapsed = math.max(0, now - last_ts)      -- clamp: never refill backwards
tokens = math.min(capacity, tokens + elapsed / refill_s)

if tokens < 1 then
  return {0, bucket_name, math.max(1, math.ceil((1 - tokens) * refill_s))}
end

-- 2. Daily counters: read only, nothing written yet.
local n_counters = #KEYS - 1
for i = 1, n_counters do
  local cap = tonumber(ARGV[2 + 2 * i])
  local name = ARGV[3 + 2 * i]
  local count = tonumber(redis.call('GET', KEYS[i + 1]) or '0')
  if count >= cap then
    return {0, name, math.max(1, next_midnight - now_s)}
  end
end

-- 3. Every check passed: now write.
tokens = tokens - 1
redis.call('HSET', KEYS[1],
  'tokens', string.format('%.6f', tokens),
  'last_ts', string.format('%.6f', now))
redis.call('EXPIRE', KEYS[1], math.ceil(capacity * refill_s))   -- time to refill fully

for i = 1, n_counters do
  redis.call('INCR', KEYS[i + 1])
  redis.call('EXPIREAT', KEYS[i + 1], next_midnight)
end

return {1}