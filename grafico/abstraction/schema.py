from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Literal
from pydantic import BaseModel, Field


@dataclass
class GraficoState:
    message: str
    working_memory: Dict[str, BaseModel] = field(default_factory=dict)
    mermaid_graph: str = Field(
        ..., description="Mermaid graph code of the graph workflow"
    )

    def get_working_memory_summary(self) -> str:
        if not self.working_memory:
            return "(Empty)"
        return "\n".join(
            [
                f"- {k}\n```markdown\n{v.summary}\n```"
                for k, v in self.working_memory.items()
            ]
        )

    def get_working_memory_description(self) -> str:
        if not self.working_memory:
            return "(Empty)"
        return "\n".join(
            [
                f"## {k}\n```json\n{v.model_dump_json()}\n```"
                for k, v in self.working_memory.items()
            ]
        )

    def clear_working_memory(self) -> None:
        self.working_memory.clear()


class GraficoNodeBaseConfig(BaseModel):
    """
    Base class for all routing decisions.

    Each subclass represents the configuration for a single grafico node.
    """

    node_name: str = Field(description="Name of the node this config corresponds to.")
    reasoning: str = Field(
        description="1-3 sentence justification for choosing this node.",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Estimated confidence in [0, 1] that this is the right next step.",
    )


class EndConfig(GraficoNodeBaseConfig):
    """Synthetic config object representing 'End' of the workflow."""

    node_name: Literal["End"] = "End"


class GraficoNodeBaseResult(BaseModel):
    """
    Base class for all grafico node results.

    Each subclass represents the result of a single grafico node.
    """

    summary: str
