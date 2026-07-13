# prompt-cache-cost-simulator

A from-scratch simulation of how prompt (KV) caching actually works and
why it matters economically for LLM agents: what gets cached, what
doesn't, how the discount is priced, how the cache silently breaks, and
what that's worth in dollars over a long agent session.

## Why this exists

Every time an agent takes a step, it resends its entire conversation so
far to the model: system instructions, tool definitions, project
context, and everything that happened in every previous turn. All of it
gets re-read and re-billed on every single turn. A 20,000-token system
prompt running over 50 turns is a million tokens of redundant computation
that produces zero new value, unless the redundant part is served from
cache instead of recomputed.

That's what prompt caching does, and it works because every agent
request has two fundamentally different parts:

- **The static prefix** - system instructions, tool definitions, project
  context. Identical across turns.
- **The dynamic suffix** - user messages, assistant responses, tool
  outputs. New every turn.

Inference infrastructure stores the computed state (the Key/Value
tensors from the attention mechanism) for the static prefix, indexed by
a hash of its exact token sequence. The next request with that same
prefix skips recomputing it entirely and reads the stored state instead,
dropping the compute cost for those tokens from O(n²) to O(n). This
project simulates that mechanism directly: hashing, a cache store with
TTL, a pricing model with the real cached-read / cache-write / extended-
TTL multipliers, and a worked long-session example with a dollar total.

The economics only work if the prefix hash is stable. This project also
reproduces the three concrete ways that hash quietly breaks in
production - a timestamp in the system prompt, a JSON serializer that
reorders tool-schema keys, and a tool definition mutated mid-session -
each shown as a direct before/after hash comparison.

This is a simulation for building intuition, with synthetic token counts
and illustrative example pricing (see `promptcache/pricing.py`) - it
does not call any real LLM APIs, and it isn't a byte-for-byte replay of
any specific real session's bill.

## How the pieces fit together

```mermaid
flowchart TD
    T[AgentTurn: StaticPrefix + DynamicSuffix] --> H[hasher.hash_prefix]
    H --> L{cache_store.lookup}
    L -->|hit| TTL[touch_ttl: reset expiry]
    L -->|miss| W[cache_store.write]
    TTL --> P
    W --> P[pricing.price_turn]
    P --> M[metrics.accumulate]
    M --> TOTALS[UsageTotals: cost, cache_efficiency, savings_pct]
```

`promptcache/simulator.py` wires this loop together for the simple case
(one fixed prefix reused all session). `examples/thirty_minute_session.py`
runs a variant of the same loop where the prefix itself grows every turn
(incremental caching), which is what real long agent sessions look like.

## Code map

| Path                                    | Responsibility                                                                    |
|-------------------------------------------|-------------------------------------------------------------------------------------|
| `promptcache/message.py`                  | `StaticPrefix` / `DynamicSuffix` / `AgentTurn` data model + token estimation        |
| `promptcache/hasher.py`                   | Hashes a prefix into a cache key; `stable_json` vs `unstable_json` reproduce a real serialization bug |
| `promptcache/cache_store.py`              | In-memory `KVCacheStore` - hash-keyed lookup/write with TTL                          |
| `promptcache/pricing.py`                  | `PricingModel` + `price_turn` / `price_turn_no_cache` cost functions                 |
| `promptcache/metrics.py`                  | `UsageTotals` - cache efficiency and savings-percent formulas                        |
| `promptcache/simulator.py`                | `run_session()` - runs a list of `AgentTurn`s through the store + pricing model       |
| `examples/thirty_minute_session.py`       | Worked example: a growing 50-turn session, printed cost breakdown + totals           |
| `examples/cache_invalidation_demo.py`     | The three cache-breaking failure modes as before/after hash comparisons              |
| `tests/test_simulator.py`                 | Hit/miss, hashing, and efficiency-formula tests                                      |

## Running it

```bash
pip install -r requirements.txt   # stdlib only; installs pytest for the test suite

# Worked long-session example with a full cost breakdown:
python examples/thirty_minute_session.py

# The three cache-invalidation failure modes:
python examples/cache_invalidation_demo.py

# Test suite:
pytest tests/ -v
```

`examples/thirty_minute_session.py` prints a per-turn table (prefix size,
new tokens, hit/miss, cost) followed by totals: hit rate, cache
efficiency (`cache_read_input_tokens / (cache_read_input_tokens +
cache_creation_input_tokens)`), cost with vs. without caching, and the
resulting savings percentage.

## Applying the underlying pattern to a real agent

The failure modes this project simulates map directly onto three rules
for structuring real agent prompts:

1. Put system instructions and tool definitions first, and don't change
   them mid-session.
2. Keep retrieved context and reference documents stable for the
   session's duration.
3. Put conversation history and tool outputs last - that's the dynamic
   part that's expected to change every turn.

And, separately: never switch models mid-session. Caches are
model-specific, so switching models means throwing away the entire
accumulated cache and rebuilding it from scratch - which is also the
subject of a companion project, `model-affinity-router`.
