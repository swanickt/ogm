from __future__ import annotations

from dataclasses import KW_ONLY, dataclass, field
from typing import Any, Literal
from pydantic import BaseModel, Field

import logfire


@dataclass
class GraficoState:
    summarised_user_query: str
    _: KW_ONLY
    workflow_summary: list[str] = field(default_factory=list)
    node_config_history: list[dict[str, Any]] = field(default_factory=list)
    frontend_notifications: bool = (
        True  # Quick global toggle for frontend notifications
    )

    def add_to_workflow_summary(self, step_summary: str) -> None:
        self.workflow_summary.append(step_summary)
        # Use a literal template so braces inside `message` are treated as data, not fields
        logfire.info("{message}", message=step_summary)

    def record_routing_decision(
        self,
        *,
        from_node: str,
        decision: GraficoNodeBaseConfig,
    ) -> None:
        raw_config = decision.model_dump(mode="json")
        config_payload = {
            key: value
            for key, value in raw_config.items()
            if key not in {"node_name", "reasoning", "confidence"}
        }
        self.node_config_history.append(
            {
                "from_node": from_node,
                "next_node_name": decision.node_name,
                "reasoning": decision.reasoning,
                "confidence": decision.confidence,
                "config": config_payload,
            }
        )

    def clear_workflow_summary(self) -> None:
        self.workflow_summary.clear()
        logfire.info("Cleared workflow summary.")


class GraficoNodeBaseConfig(BaseModel):
    """
    Base class for all routing decisions.

    Each subclass represents the configuration for a single grafico node.

    For discriminated-union routing across multiple targets, subclasses should
    declare `node_name` as `Literal["<TargetNodeName>"]`.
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
