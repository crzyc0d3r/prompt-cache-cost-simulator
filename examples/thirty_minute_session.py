"""Reproduces the shape of a long agentic coding session: a large static
prefix (system prompt + tool definitions + project instructions) that
stays in cache while conversation history accumulates on top of it.

Real inference providers cache incrementally: each request's full input
gets cached, so the next request's overlapping prefix is served from
cache, and only the newest increment is billed at the full rate. This
script models that incremental-extension behavior explicitly - the core
`promptcache.simulator` module models the simpler fixed-prefix case.

A couple of turns simulate a real cache-invalidation event (e.g. a
mutated tool schema), forcing the whole accumulated prefix to be
rewritten at full price, exactly like the failure modes in
cache_invalidation_demo.py.

The dollar figures here are illustrative, generated from synthetic
per-turn token counts chosen to land in the same order of magnitude as
the walkthrough this project is modeled on (multi-million cumulative
input tokens, 90%+ cache efficiency, majority cost reduction from
caching). Exact numbers will differ from any specific real session - the
point is the mechanism and the shape of the savings, not a byte-for-byte
replay.

Run:
    python examples/thirty_minute_session.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from promptcache.metrics import UsageTotals
from promptcache.pricing import PricingModel, price_turn, price_turn_no_cache

BASE_PREFIX_TOKENS = 20_000
NUM_TURNS = 50

# Cache-invalidation events, chosen so that together with the mandatory
# first-turn miss, exactly 4 of the 50 turns are cold (46 warm / 50 =
# 92% hit rate, matching a 92% cache efficiency scenario).
INVALIDATE_AT = {12, 24, 36}


def new_content_tokens(turn_index: int) -> int:
    """This turn's *new* content only (tool call + result + a bit of
    reasoning) - small relative to the accumulated prefix, growing
    mildly as the session goes on."""
    return 800 + turn_index * 40


def main() -> None:
    pricing = PricingModel(input_price_per_mtok=3.00, output_price_per_mtok=15.00)
    totals = UsageTotals()

    accumulated_prefix_tokens = BASE_PREFIX_TOKENS
    cache_written = False
    hits = 0
    misses = 0

    print(f"{'turn':<6}{'prefix_tok':>12}{'new_tok':>10}{'hit?':>7}{'cost($)':>10}")
    for i in range(NUM_TURNS):
        new_tokens = new_content_tokens(i)
        output_tokens = 300 + (i % 5) * 100

        cache_hit = cache_written and (i not in INVALIDATE_AT)

        cost = price_turn(
            pricing,
            prefix_tokens=accumulated_prefix_tokens,
            suffix_tokens=new_tokens,
            output_tokens=output_tokens,
            cache_hit=cache_hit,
        )
        baseline = price_turn_no_cache(
            pricing,
            prefix_tokens=accumulated_prefix_tokens,
            suffix_tokens=new_tokens,
            output_tokens=output_tokens,
        )

        if cache_hit:
            hits += 1
            totals.cache_read_input_tokens += accumulated_prefix_tokens
        else:
            misses += 1
            totals.cache_creation_input_tokens += accumulated_prefix_tokens
            cache_written = True  # this turn's (re)write succeeds

        totals.input_tokens += new_tokens
        totals.output_tokens += output_tokens
        totals.cost_with_caching += cost.total
        totals.cost_without_caching += baseline.total

        print(f"{i:<6}{accumulated_prefix_tokens:>12}{new_tokens:>10}{str(cache_hit):>7}{cost.total:>10.4f}")

        # This turn's full input (prefix + new content) becomes next
        # turn's cached prefix - incremental caching extends the
        # boundary forward, which is why efficiency stays high over a
        # long session instead of degrading as history grows.
        accumulated_prefix_tokens += new_tokens

    print()
    print(f"Turns: {NUM_TURNS}  (hits={hits}, misses={misses}, hit rate={hits / NUM_TURNS:.0%})")
    print(f"Cache efficiency (cache_read / (cache_read + cache_creation)): {totals.cache_efficiency:.0%}")
    print(f"Cost without caching: ${totals.cost_without_caching:.2f}")
    print(f"Cost with caching:    ${totals.cost_with_caching:.2f}")
    print(f"Savings:              {totals.savings_pct:.0f}%")


if __name__ == "__main__":
    main()
