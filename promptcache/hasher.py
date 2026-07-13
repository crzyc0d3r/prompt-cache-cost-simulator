"""Cache-key hashing for the static prefix.

Real inference infrastructure hashes the full token sequence of the
prefix. If anything in that sequence changes - even just the order of
two elements - the hash changes and the entire prefix gets recomputed at
full price. This module reproduces that fragility on purpose, including
the specific failure mode where a JSON serializer sorts a tool schema's
keys differently between requests (see `stable_json` vs `unstable_json`,
and examples/cache_invalidation_demo.py).
"""

import hashlib
import json
from typing import Any, Dict

from .message import StaticPrefix

_FIELD_SEP = "␟"
_TOOL_SEP = "␞"


def hash_prefix(prefix: StaticPrefix) -> str:
    """Stable hash of a StaticPrefix's content. Two prefixes with the
    exact same content hash identically; any difference (including
    ordering of tool_definitions) changes the hash."""
    payload = _FIELD_SEP.join([
        prefix.system_instructions,
        _TOOL_SEP.join(prefix.tool_definitions),
        prefix.project_context,
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def stable_json(tool_schema: Dict[str, Any]) -> str:
    """Serializes with sorted keys - identical output regardless of the
    dict's insertion order. This is the safe way to serialize a schema
    that will be hashed as part of a cache key."""
    return json.dumps(tool_schema, sort_keys=True)


def unstable_json(tool_schema: Dict[str, Any]) -> str:
    """Serializes with Python's natural (insertion) key order. This
    reproduces a real production bug: a JSON serializer that sorts (or
    simply preserves) keys differently between two logically-identical
    requests produces two different strings - and therefore two
    different cache keys - even though nothing meaningful changed."""
    return json.dumps(tool_schema, sort_keys=False)
