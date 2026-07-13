"""Runs a sequence of AgentTurns through the cache store + pricing model,
producing a per-turn cost breakdown and running totals.

This models the simple case: one fixed static prefix reused across every
turn in the session. That's enough to demonstrate the core hit/miss/
pricing mechanics and is easy to unit test. examples/thirty_minute_session.py
layers a more realistic *growing* prefix (incremental caching, where each
turn's full input becomes part of the next turn's cached prefix) on top
of these same pricing utilities.
"""

from dataclasses import dataclass
from typing import List, Tuple

from .cache_store import KVCacheStore
from .hasher import hash_prefix
from .message import AgentTurn
from .metrics import UsageTotals, accumulate
from .pricing import PricingModel, TurnCost, price_turn, price_turn_no_cache


@dataclass
class TurnResult:
    turn_index: int
    cache_hit: bool
    cost: TurnCost
    baseline_cost: TurnCost


def run_session(turns: List[AgentTurn], pricing: PricingModel,
                 ttl_seconds: float = 300.0) -> Tuple[List[TurnResult], UsageTotals]:
    store = KVCacheStore()
    totals = UsageTotals()
    results: List[TurnResult] = []

    for i, turn in enumerate(turns):
        prefix_hash = hash_prefix(turn.prefix)
        prefix_tokens = turn.prefix.token_estimate()
        suffix_tokens = turn.suffix.token_estimate()
        output_tokens = turn.output_token_estimate()

        cache_hit = store.lookup(prefix_hash)
        if cache_hit:
            store.touch_ttl(prefix_hash)
        else:
            store.write(prefix_hash, prefix_tokens, ttl_seconds=ttl_seconds)

        cost = price_turn(pricing, prefix_tokens, suffix_tokens, output_tokens, cache_hit=cache_hit)
        baseline = price_turn_no_cache(pricing, prefix_tokens, suffix_tokens, output_tokens)

        accumulate(totals, cost, baseline)
        results.append(TurnResult(turn_index=i, cache_hit=cache_hit, cost=cost, baseline_cost=baseline))

    return results, totals
