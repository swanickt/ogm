from __future__ import annotations

from collections.abc import Iterable

from pydantic_ai import Agent, Tool
from pydantic_ai.models import Model


def create_agent(
    *,
    model: str | Model,
    instructions: str,
    extra_tools: Iterable[Tool] | None = None,
) -> Agent:
    """Build the agent used inside an LLM-backed graph node."""
    return Agent(
        model=model,
        instructions=instructions,
        tools=list(extra_tools or ()),
    )


def build_router_agent(
    *,
    model: str | Model,
    instructions: str,
) -> Agent:
    """Build the small agent responsible for structured graph routing."""
    return Agent(
        model=model,
        instructions=instructions,
        model_settings={"temperature": 0.1, "parallel_tool_calls": False},
    )
