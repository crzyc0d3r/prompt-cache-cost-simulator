"""Reproduces three real cache-invalidation failure modes as minimal
before/after comparisons, so you can see exactly why the cache broke:

  1. A timestamp injected into the system prompt.
  2. A JSON tool-schema serialized with a different key order between
     requests.
  3. A tool's parameters mutated mid-session.

Run:
    python examples/cache_invalidation_demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from promptcache.hasher import hash_prefix, stable_json, unstable_json
from promptcache.message import StaticPrefix


def demo(title: str, before: str, after: str) -> None:
    h_before = hash_prefix(StaticPrefix(system_instructions=before))
    h_after = hash_prefix(StaticPrefix(system_instructions=after))
    verdict = "CACHE HIT (unchanged)" if h_before == h_after else "CACHE MISS (prefix changed)"
    print(f"\n{title}")
    print(f"  before hash: {h_before[:16]}...")
    print(f"  after hash:  {h_after[:16]}...")
    print(f"  -> {verdict}")


def main() -> None:
    demo(
        "Failure 1: timestamp injected into the system prompt",
        before="You are a helpful assistant. Current time: 14:00:00",
        after="You are a helpful assistant. Current time: 14:00:01",
    )

    tool_schema = {"name": "search", "parameters": {"query": "string", "top_k": "int"}}
    reordered_schema = {"parameters": {"top_k": "int", "query": "string"}, "name": "search"}
    stable_before = stable_json(tool_schema)
    stable_after = stable_json(reordered_schema)
    unstable_before = unstable_json(tool_schema)
    unstable_after = unstable_json(reordered_schema)
    print("\nFailure 2: JSON serializer sorts tool-schema keys differently between requests")
    print(f"  sort_keys=True  -> before == after: {stable_before == stable_after}  (safe)")
    print(f"  sort_keys=False -> before == after: {unstable_before == unstable_after}  (breaks the cache)")

    demo(
        "Failure 3: a tool's parameters updated mid-session",
        before="TOOLS: [{'name': 'search', 'params': ['query']}]",
        after="TOOLS: [{'name': 'search', 'params': ['query', 'top_k']}]",
    )

    print("\nRules of thumb:")
    print("  1. Don't modify tool definitions during a session.")
    print("  2. Never switch models mid-session (caches are model-specific).")
    print("  3. Never mutate the prefix to update state - append instead.")


if __name__ == "__main__":
    main()
