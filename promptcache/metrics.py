"""Cache efficiency metrics, matching the monitoring fields used by real
prompt-caching APIs: cache_creation_input_tokens, cache_read_input_tokens,
and input_tokens, plus the efficiency ratio computed from the first two.
"""

from dataclasses import dataclass

from .pricing import TurnCost


@dataclass
class UsageTotals:
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_without_caching: float = 0.0
    cost_with_caching: float = 0.0

    @property
    def cache_efficiency(self) -> float:
        """cache_read_input_tokens / (cache_read_input_tokens + cache_creation_input_tokens)"""
        denom = self.cache_read_input_tokens + self.cache_creation_input_tokens
        if denom == 0:
            return 0.0
        return self.cache_read_input_tokens / denom

    @property
    def savings_pct(self) -> float:
        if self.cost_without_caching == 0:
            return 0.0
        return (self.cost_without_caching - self.cost_with_caching) / self.cost_without_caching * 100


def accumulate(totals: UsageTotals, turn_cost: TurnCost, baseline_turn_cost: TurnCost) -> None:
    """Folds one turn's costs into the running totals. `baseline_turn_cost`
    is the same turn priced as if caching didn't exist, for the
    'without caching' comparison column."""
    if turn_cost.cache_hit:
        totals.cache_read_input_tokens += turn_cost.prefix_tokens
    else:
        totals.cache_creation_input_tokens += turn_cost.prefix_tokens
    totals.input_tokens += turn_cost.suffix_tokens
    totals.output_tokens += turn_cost.output_tokens
    totals.cost_with_caching += turn_cost.total
    totals.cost_without_caching += baseline_turn_cost.total
