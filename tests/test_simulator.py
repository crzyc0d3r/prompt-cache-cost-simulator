import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from promptcache.cache_store import KVCacheStore
from promptcache.hasher import hash_prefix, stable_json, unstable_json
from promptcache.message import AgentTurn, DynamicSuffix, StaticPrefix
from promptcache.metrics import UsageTotals
from promptcache.pricing import PricingModel, price_turn, price_turn_no_cache
from promptcache.simulator import run_session


def make_prefix(text="SYSTEM PROMPT"):
    return StaticPrefix(system_instructions=text, tool_definitions=["tool_a", "tool_b"], project_context="ctx")


def test_identical_prefix_is_cache_hit_on_second_lookup():
    store = KVCacheStore()
    h = hash_prefix(make_prefix())
    assert store.lookup(h) is False
    store.write(h, token_count=100)
    assert store.lookup(h) is True


def test_changed_prefix_produces_a_different_hash():
    h1 = hash_prefix(make_prefix("SYSTEM A"))
    h2 = hash_prefix(make_prefix("SYSTEM B"))
    assert h1 != h2


def test_json_key_reorder_breaks_unstable_but_not_stable():
    a = {"name": "search", "params": {"q": "string", "k": "int"}}
    b = {"params": {"k": "int", "q": "string"}, "name": "search"}
    assert stable_json(a) == stable_json(b)
    assert unstable_json(a) != unstable_json(b)


def test_cache_efficiency_formula():
    totals = UsageTotals(cache_read_input_tokens=920, cache_creation_input_tokens=80)
    assert totals.cache_efficiency == 0.92


def test_cache_efficiency_is_zero_with_no_data():
    totals = UsageTotals()
    assert totals.cache_efficiency == 0.0


def test_run_session_first_turn_is_a_miss_rest_are_hits():
    prefix = make_prefix()
    turns = [
        AgentTurn(prefix=prefix, suffix=DynamicSuffix(f"turn {i} content"), output_text="ok")
        for i in range(5)
    ]
    results, totals = run_session(turns, PricingModel())
    assert results[0].cache_hit is False
    assert all(r.cache_hit for r in results[1:])
    assert totals.cache_efficiency > 0


def test_changing_prefix_mid_session_forces_a_new_miss():
    turns = [
        AgentTurn(prefix=make_prefix("A"), suffix=DynamicSuffix("turn 0"), output_text="ok"),
        AgentTurn(prefix=make_prefix("A"), suffix=DynamicSuffix("turn 1"), output_text="ok"),
        AgentTurn(prefix=make_prefix("CHANGED"), suffix=DynamicSuffix("turn 2"), output_text="ok"),
    ]
    results, _ = run_session(turns, PricingModel())
    assert [r.cache_hit for r in results] == [False, True, False]


def test_price_turn_cache_hit_is_cheaper_than_no_cache():
    pricing = PricingModel()
    hit = price_turn(pricing, prefix_tokens=20000, suffix_tokens=500, output_tokens=300, cache_hit=True)
    nocache = price_turn_no_cache(pricing, prefix_tokens=20000, suffix_tokens=500, output_tokens=300)
    assert hit.total < nocache.total
