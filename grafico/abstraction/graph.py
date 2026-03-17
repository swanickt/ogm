from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import (
    Annotated,
    Any,
    ClassVar,
    Generic,
    Optional,
    get_args,
    get_origin,
    get_type_hints,
)
import logfire
from pydantic import Field
from pydantic_graph import BaseNode, End, GraphRunContext, GraphSetupError
from typing_inspection.introspection import is_union_origin
from typing_extensions import Never, TypeVar

from grafico.abstraction.schema import (
    EndConfig,
    GraficoNodeBaseConfig,
    GraficoState,
)
from grafico.abstraction.graph_end import GraficoGraphEndBase
from grafico.agents.router_agent import build_router_agent

ROUTING_SYSTEM_PROMPT = """You are a workflow router.
Choose exactly one next node config from the provided schema.
Prefer ending only when the request is satisfied or no useful action remains.
"""

ROUTING_USER_PROMPT = """Current node: {current_node}
Summarised user request: {original_request}

Working memory summary:
{working_memory}

Result from current node:
{result_of_current_node}{state_snapshot_section}

Available next nodes:
{available_next_nodes}

Return the best next-node config.
"""


StateT = TypeVar("StateT", bound=GraficoState)
DepsT = TypeVar("DepsT")
NodeRunEndT = TypeVar("NodeRunEndT", covariant=True, default=Never)


def _flatten_annotation_types(tp: Any) -> list[Any]:
    """Flatten Annotated/Optional/Union wrappers and return concrete members."""
    if tp in (None, type(None)):
        return []

    origin = get_origin(tp)
    if origin is Annotated:
        args = get_args(tp)
        return _flatten_annotation_types(args[0]) if args else []

    if is_union_origin(origin):
        result: list[Any] = []
        for arg in get_args(tp):
            result.extend(_flatten_annotation_types(arg))
        return result

    return [origin or tp]


def _is_end_target(target: Any) -> bool:
    return target is End or (
        isinstance(target, type) and issubclass(target, GraficoGraphEndBase)
    )


@dataclass
class GraficoNodeBase(
    Generic[StateT, DepsT, NodeRunEndT], BaseNode[StateT, DepsT, NodeRunEndT]
):
    """Reusable base node with optional structured routing support."""

    routing_model: ClassVar[str] = "openai-responses:gpt-4.1"
    routing_system_prompt: ClassVar[str] = ROUTING_SYSTEM_PROMPT
    structured_hard_exit_field: ClassVar[str | None] = None

    config: Optional[GraficoNodeBaseConfig] = field(default=None, init=False)

    @classmethod
    @lru_cache(maxsize=None)
    def _resolve_run_return_targets(cls) -> list[tuple[str, Any]]:
        hints = get_type_hints(cls.run, include_extras=True)
        return_annotation = hints.get("return")
        if return_annotation is None:
            return []

        dedup: list[tuple[str, Any]] = []
        seen: set[str] = set()
        for target in _flatten_annotation_types(return_annotation):
            if target is End:
                label = "End"
            elif target is BaseNode:
                raise GraphSetupError(
                    f"Node {cls.__name__} return type hint includes a plain `BaseNode`. "
                    "Structured routing requires each possible returned `BaseNode` subclass "
                    "to be listed explicitly."
                )
            elif isinstance(target, type) and issubclass(target, BaseNode):
                label = "End" if _is_end_target(target) else target.__name__
            else:
                raise GraphSetupError(
                    f"Invalid return type for structured routing on {cls.__name__}: {target!r}"
                )

            if label in seen:
                raise GraphSetupError(
                    f"Duplicate routing target label `{label}` on {cls.__name__}. "
                    "Each structured-routing return target must map to a unique label."
                )
            seen.add(label)
            dedup.append((label, target))
        return dedup

    @classmethod
    def _routing_target_map(cls) -> dict[str, Any]:
        return {label: target for label, target in cls._resolve_run_return_targets()}

    @classmethod
    def _target_config_model(cls, target: Any) -> type[GraficoNodeBaseConfig]:
        """Infer routing config model for one candidate target node."""
        if _is_end_target(target):
            return EndConfig

        try:
            type_hints = get_type_hints(target, include_extras=True)
        except Exception:
            type_hints = {}

        config_hint = type_hints.get("config")
        for config_model in _flatten_annotation_types(config_hint):
            if isinstance(config_model, type) and issubclass(
                config_model, GraficoNodeBaseConfig
            ):
                return config_model

        return GraficoNodeBaseConfig

    @classmethod
    @lru_cache(maxsize=None)
    def _routing_output_type(cls) -> Any:
        target_map = cls._routing_target_map()
        if not target_map:
            return EndConfig

        classes = [cls._target_config_model(target) for target in target_map.values()]
        if len(classes) == 1:
            return classes[0]

        union_type: Any = classes[0]
        for config_cls in classes[1:]:
            union_type = union_type | config_cls  # type: ignore[operator]
        return Annotated[union_type, Field(discriminator="node_name")]

    @classmethod
    @lru_cache(maxsize=None)
    def _routing_target_descriptions(cls) -> str:
        target_descriptions: list[str] = []
        for node_id, node_cls in cls._routing_target_map().items():
            if node_cls is End:
                desc = "End the workflow and return the accumulated output."
            else:
                desc = (node_cls.__doc__ or "").strip()
            target_descriptions.append(
                f"- {node_id}: {desc or 'No description provided.'}"
            )
        return "\n".join(target_descriptions)

    def _routing_working_memory(self, state: StateT) -> str:
        entries = state.workflow_summary
        if not entries:
            return "(Empty)"
        return "\n".join(f"- {entry}" for entry in entries)

    def _routing_state_snapshot(self, ctx: GraphRunContext[StateT, DepsT]) -> str:
        """Optional domain-specific structured state summary for routing."""
        return ""

    def _routing_prompt(self, ctx: GraphRunContext, result_of_current_node: str) -> str:
        state: GraficoState = ctx.state
        state_snapshot = self._routing_state_snapshot(ctx).strip()

        return ROUTING_USER_PROMPT.format(
            current_node=self.__class__.__name__,
            original_request=state.summarised_user_query,
            working_memory=self._routing_working_memory(state),
            result_of_current_node=result_of_current_node,
            state_snapshot_section=(
                f"\n\nAdditional workflow state:\n{state_snapshot}"
                if state_snapshot
                else ""
            ),
            available_next_nodes=self._routing_target_descriptions(),
        )

    def _on_structured_routing_decision(
        self,
        *,
        ctx: GraphRunContext[StateT, DepsT],
        decision: GraficoNodeBaseConfig,
    ) -> None:
        """Record a routing decision in state and emit a structured log line."""
        logfire.info(
            "Router decision: {from_node} -> {node_name} "
            "(confidence: {confidence:.2f}) | {reasoning}",
            from_node=self.__class__.__name__,
            node_name=decision.node_name,
            confidence=decision.confidence,
            reasoning=decision.reasoning,
        )

        summary_message = (
            f"[AI Routing]: {self.__class__.__name__} -> "
            f"{decision.node_name} | {decision.reasoning}"
        )
        state = ctx.state
        state.add_to_workflow_summary(summary_message)
        state.record_routing_decision(
            from_node=self.__class__.__name__,
            decision=decision,
        )

    async def route_structured(self, *, ctx: GraphRunContext[StateT, DepsT]) -> Any:
        """Single routing entry point: optional hard-exit + structured next-node routing."""
        target_map = self.__class__._routing_target_map()
        if not target_map:
            return End(None)

        with logfire.span(
            "route after {node_name}",
            node_name=self.__class__.__name__,
        ):
            end_target = target_map.get("End")
            end_factory = (
                end_target if end_target not in (None, End) else lambda: End(None)
            )
            if (
                self.structured_hard_exit_field
                and getattr(ctx.state, self.structured_hard_exit_field, None)
                == self.__class__.__name__
            ):
                return end_factory()

            default_label = next(iter(target_map))
            result_of_current_node = (
                str(ctx.state.workflow_summary[-1])
                if ctx.state.workflow_summary
                else ""
            )
            prompt = self._routing_prompt(ctx, result_of_current_node)
            routing_agent = build_router_agent(
                model=self.routing_model,
                instructions=self.routing_system_prompt,
                output_type=self.__class__._routing_output_type(),
            )
            selected = default_label
            next_node_config: GraficoNodeBaseConfig | None = None
            fallback_reason: str | None = None
            candidate: Any = None

            try:
                candidate = (await routing_agent.run(prompt)).output
            except Exception as e:
                fallback_reason = f"Fallback to default due to routing failure: {e}"
            else:
                if not isinstance(candidate, GraficoNodeBaseConfig):
                    fallback_reason = (
                        "Fallback to default due to unexpected routing payload type: "
                        f"{type(candidate)}."
                    )
                else:
                    candidate_name = candidate.node_name
                    if isinstance(candidate_name, str) and candidate_name in target_map:
                        next_node_config = candidate
                        selected = candidate_name
                    else:
                        fallback_reason = (
                            "Fallback to default due to unavailable target "
                            f"{candidate_name!r}."
                        )

            if next_node_config is None:
                fallback_reason = (
                    fallback_reason
                    or "Fallback to default due to unknown routing state."
                )
                logfire.warning(
                    "Routing fallback for {node}, default '{default}': {reason}",
                    node=self.__class__.__name__,
                    default=default_label,
                    reason=fallback_reason,
                )
                next_node_config = GraficoNodeBaseConfig(
                    node_name=default_label,
                    reasoning=fallback_reason,
                    confidence=0.1,
                )

            self.config = next_node_config
            try:
                self._on_structured_routing_decision(ctx=ctx, decision=next_node_config)
            except Exception as hook_error:
                logfire.warning(
                    "Structured-routing post hook failed for {node}: {error}",
                    node=self.__class__.__name__,
                    error=str(hook_error),
                )

            if selected == "End":
                return end_factory()

            node_cls = target_map[selected]
            return node_cls(config=next_node_config)
