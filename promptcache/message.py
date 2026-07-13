"""Splits an agent request into the static prefix (system instructions,
tool definitions, project context) and the dynamic suffix (this turn's
new user/assistant/tool content) - the two fundamentally different parts
of every agent request.

The static prefix is the part that should stay byte-for-byte identical
across turns so it can be served from cache. The dynamic suffix is new
every turn by definition, so it's never cached.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class StaticPrefix:
    system_instructions: str
    tool_definitions: List[str] = field(default_factory=list)
    project_context: str = ""

    def token_estimate(self) -> int:
        # Simple 4-chars-per-token heuristic - good enough for a simulation.
        text = self.system_instructions + "".join(self.tool_definitions) + self.project_context
        return max(1, len(text) // 4)


@dataclass
class DynamicSuffix:
    turn_text: str

    def token_estimate(self) -> int:
        return max(1, len(self.turn_text) // 4)


@dataclass
class AgentTurn:
    prefix: StaticPrefix
    suffix: DynamicSuffix
    output_text: str = ""

    def output_token_estimate(self) -> int:
        return max(1, len(self.output_text) // 4)
