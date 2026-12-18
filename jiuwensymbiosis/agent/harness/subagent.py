"""Configuration only. Multi-robot delegation requires separate Runtime admission."""

from dataclasses import dataclass
from typing import Any

from jiuwensymbiosis.agent.abstractions import AgentCard, AgentRail, Tool


@dataclass
class SubAgentConfig:
    agent_card: AgentCard
    system_prompt: str | None
    tools: list[Tool]
    rails: list[AgentRail]
    model: Any
    max_iterations: int
    parallel_tool_calls: bool = False
