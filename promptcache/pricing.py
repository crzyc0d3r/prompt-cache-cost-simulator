"""Cost model for cached vs. uncached inference.

The multipliers below are the discount/premium structure described for
prompt-cached inference: cache reads cost a fraction of the base input
price, cache writes cost a premium over it, and an extended TTL write
costs more still. The default absolute rates ($3.00 / MTok input,
$0.30 / MTok cached-read - exactly the 0.1x ratio) are the example
figures used in the worked walkthrough this project models
(examples/thirty_minute_session.py). They are illustrative defaults for
the simulation, not live vendor pricing - pass your own PricingModel to
model a different provider or model.
"""

from dataclasses import dataclass

CACHE_READ_MULTIPLIER = 0.1          # cache reads: ~90% discount on cached tokens
CACHE_WRITE_MULTIPLIER = 1.25        # cache writes: ~25% premium to store the KV tensors
EXTENDED_TTL_WRITE_MULTIPLIER = 2.0  # extended (e.g. one-hour) cache TTL write


@dataclass
class PricingModel:
    input_price_per_mtok: float = 3.00
    output_price_per_mtok: float = 15.00
    cache_read_multiplier: float = CACHE_READ_MULTIPLIER
    cache_write_multiplier: float = CACHE_WRITE_MULTIPLIER
    extended_ttl_write_multiplier: float = EXTENDED_TTL_WRITE_MULTIPLIER

    @property
    def cache_read_price(self) -> float:
        return self.input_price_per_mtok * self.cache_read_multiplier

    @property
    def cache_write_price(self) -> float:
        return self.input_price_per_mtok * self.cache_write_multiplier

    @property
    def extended_cache_write_price(self) -> float:
        return self.input_price_per_mtok * self.extended_ttl_write_multiplier


@dataclass
class TurnCost:
    prefix_tokens: int
    suffix_tokens: int
    output_tokens: int
    cache_hit: bool
    prefix_cost: float
    suffix_cost: float
    output_cost: float

    @property
    def total(self) -> float:
        return self.prefix_cost + self.suffix_cost + self.output_cost


MTOK = 1_000_000


def price_turn(pricing: PricingModel, prefix_tokens: int, suffix_tokens: int,
               output_tokens: int, cache_hit: bool, extended_ttl: bool = False) -> TurnCost:
    """Prices one turn with caching in effect: the prefix is billed at the
    cache-read rate on a hit, or the (extended-TTL or normal) write rate
    on a miss. The suffix and output are never cached, so they're always
    billed at the model's plain rates."""
    if cache_hit:
        prefix_rate = pricing.cache_read_price
    elif extended_ttl:
        prefix_rate = pricing.extended_cache_write_price
    else:
        prefix_rate = pricing.cache_write_price

    prefix_cost = (prefix_tokens / MTOK) * prefix_rate
    suffix_cost = (suffix_tokens / MTOK) * pricing.input_price_per_mtok
    output_cost = (output_tokens / MTOK) * pricing.output_price_per_mtok

    return TurnCost(
        prefix_tokens=prefix_tokens, suffix_tokens=suffix_tokens, output_tokens=output_tokens,
        cache_hit=cache_hit, prefix_cost=prefix_cost, suffix_cost=suffix_cost, output_cost=output_cost,
    )


def price_turn_no_cache(pricing: PricingModel, prefix_tokens: int, suffix_tokens: int,
                         output_tokens: int) -> TurnCost:
    """Prices a turn as if prompt caching didn't exist: the prefix is
    billed at the plain input rate every single turn. Used as the
    baseline for savings comparisons."""
    prefix_cost = (prefix_tokens / MTOK) * pricing.input_price_per_mtok
    suffix_cost = (suffix_tokens / MTOK) * pricing.input_price_per_mtok
    output_cost = (output_tokens / MTOK) * pricing.output_price_per_mtok

    return TurnCost(
        prefix_tokens=prefix_tokens, suffix_tokens=suffix_tokens, output_tokens=output_tokens,
        cache_hit=False, prefix_cost=prefix_cost, suffix_cost=suffix_cost, output_cost=output_cost,
    )
