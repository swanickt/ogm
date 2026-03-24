from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import inspect
from typing import (
    Annotated,
    Any,
    Callable,
    ClassVar,
    Generic,
    Literal,
    Optional,
    get_args,
    get_origin,
    get_type_hints,
)
import logfire
from pydantic import BaseModel, Field, ValidationError, create_model
from pydantic_ai import Agent, AgentRunResultEvent
from pydantic_graph import BaseNode, End, GraphRunContext
from pydantic_graph.nodes import Edge, NodeDef
from typing_inspection.introspection import is_union_origin
from typing_extensions import Never, TypeVar

from grafico.abstraction.schema import (
    EndConfig,
    GraficoNodeBaseConfig,
    GraficoState,
)
from grafico.abstraction.graph_end import GraficoGraphEndBase
from grafico.agents.router_agent import build_router_agent
from grafico.agents.factory import create_agent

INPUT_PROMPT = """**Main Input**:
{main_input}

**Last node result**:
{last_node_result}

**Routed input**:
{routed_inputs}{routing_context_section}
"""

ROUTING_SYSTEM_PROMPT = """You are a workflow router.
Choose exactly one next node config from the provided schema.
Prefer ending only when the request is satisfied or no useful action remains.
"""

ROUTING_USER_PROMPT = """**Current node**: {current_node}

**Summarised user request**:
{original_request}

**Working memory summary**:
{working_memory}

**Result from current node**:
{result_of_current_node}
{state_snapshot_section}

**Available next nodes**:
{available_next_nodes}

Return the best next-node config.
"""

LLM_ROUTING_CONTEXT_PROMPT = """

**Current node**: {current_node}

**Working memory summary**:
{working_memory}
{state_snapshot_section}

**Available next nodes**:
{available_next_nodes}

Return both the node result and the best next-node config for what should happen next.
"""


StateT = TypeVar("StateT", bound=GraficoState)
DepsT = TypeVar("DepsT")
NodeRunEndT = TypeVar("NodeRunEndT", covariant=True, default=Never)


class GraficoNodeDefinitionError(ValueError):
    """Raised when a Grafico node declares an invalid structured-routing schema."""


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
        try:
            hints = get_type_hints(cls.run, include_extras=True)
        except Exception as exc:
            raise GraficoNodeDefinitionError(
                "Failed to resolve return type hints for structured-routing node "
                f"{cls.__name__}: {exc}"
            ) from exc
        return_annotation = hints.get("return")
        if return_annotation is None:
            return []

        dedup: list[tuple[str, Any]] = []
        seen: set[str] = set()
        for target in _flatten_annotation_types(return_annotation):
            if target is End:
                label = "End"
            elif target is BaseNode:
                raise GraficoNodeDefinitionError(
                    f"Node {cls.__name__} return type hint includes a plain `BaseNode`. "
                    "Structured routing requires each possible returned `BaseNode` subclass "
                    "to be listed explicitly."
                )
            elif isinstance(target, type) and issubclass(target, BaseNode):
                if _is_end_target(target):
                    label = "End"
                elif issubclass(target, GraficoNodeBase):
                    label = target.__name__
                else:
                    raise GraficoNodeDefinitionError(
                        "Invalid return type for structured routing on "
                        f"{cls.__name__}: {target.__name__}. "
                        "Non-end routing targets must subclass `GraficoNodeBase`."
                    )
            else:
                raise GraficoNodeDefinitionError(
                    f"Invalid return type for structured routing on {cls.__name__}: {target!r}"
                )

            if label in seen:
                raise GraficoNodeDefinitionError(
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

        annotations = inspect.get_annotations(target, eval_str=True)
        config_hint = annotations.get("config")
        if config_hint is None:
            return GraficoNodeBaseConfig

        resolved_config_models = _flatten_annotation_types(config_hint)
        if len(resolved_config_models) != 1:
            raise GraficoNodeDefinitionError(
                "Structured-routing target "
                f"{target.__name__} must declare exactly one `config` model. "
                "Use a single `GraficoNodeBaseConfig` subclass, optionally unioned with `None`."
            )

        config_model = resolved_config_models[0]
        if not isinstance(config_model, type) or not issubclass(
            config_model, GraficoNodeBaseConfig
        ):
            raise GraficoNodeDefinitionError(
                "Invalid `config` type hint for structured-routing target "
                f"{target.__name__}: {config_model!r}. Declare a "
                "`GraficoNodeBaseConfig` subclass, optionally unioned with `None`."
            )

        return config_model

    @classmethod
    @lru_cache(maxsize=None)
    def _routing_output_type(cls) -> Any:
        target_map = cls._routing_target_map()
        if not target_map:
            return EndConfig

        config_models: list[type[GraficoNodeBaseConfig]] = []
        for label, target in target_map.items():
            config_model = cls._target_config_model(target)
            node_name_annotation = config_model.model_fields["node_name"].annotation
            node_name_origin = get_origin(node_name_annotation)
            node_name_values = get_args(node_name_annotation)
            if node_name_origin is not Literal or node_name_values != (label,):
                raise GraficoNodeDefinitionError(
                    "Structured-routing target "
                    f"{target.__name__} on {cls.__name__} must declare "
                    "`node_name` as an exact Literal matching the target label. "
                    f"Expected `Literal[{label!r}]`, got {node_name_annotation!r}."
                )
            config_models.append(config_model)

        if len(config_models) == 1:
            return config_models[0]

        union_type: Any = config_models[0]
        for config_cls in config_models[1:]:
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

    @classmethod
    def _routing_agent(cls):
        return build_router_agent(
            model=cls.routing_model,
            instructions=cls.routing_system_prompt,
        )

    def _routing_state_snapshot(self, ctx: GraphRunContext[StateT, DepsT]) -> str:
        """Optional domain-specific structured state summary for routing."""
        return ""

    def _routing_result_of_current_node(
        self, ctx: GraphRunContext[StateT, DepsT]
    ) -> str:
        if ctx.state.workflow_summary:
            return str(ctx.state.workflow_summary[-1])
        return ""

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

    @classmethod
    def _structured_routing_end_factory(
        cls,
        target_map: dict[str, Any],
    ) -> Callable[[], Any]:
        end_target = target_map.get("End")
        return end_target if end_target not in (None, End) else lambda: End(None)

    def _route_from_structured_candidate(
        self,
        *,
        ctx: GraphRunContext[StateT, DepsT],
        candidate: Any,
        fallback_reason: str | None = None,
    ) -> Any:
        """Normalize one routing candidate and materialize the next node."""
        target_map = self.__class__._routing_target_map()
        if not target_map:
            return End(None)

        end_factory = self.__class__._structured_routing_end_factory(target_map)
        if (
            self.structured_hard_exit_field
            and getattr(ctx.state, self.structured_hard_exit_field, None)
            == self.__class__.__name__
        ):
            return end_factory()

        default_label = next(iter(target_map))
        default_target = target_map[default_label]
        selected = default_label
        next_node_config: GraficoNodeBaseConfig | None = None

        if candidate is not None:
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
                fallback_reason or "Fallback to default due to unknown routing state."
            )
            if len(target_map) > 1:
                message = (
                    "Structured routing for "
                    f"{self.__class__.__name__} failed: {fallback_reason}; "
                    "automatic fallback is disabled when multiple routing targets exist: "
                    f"{', '.join(target_map.keys())}. Ending workflow instead."
                )
                logfire.error("{message}", message=message)
                selected = "End"
                next_node_config = EndConfig(
                    reasoning=message,
                    confidence=0.0,
                )
            else:
                logfire.warning(
                    "Routing fallback for {node}, default '{default}': {reason}",
                    node=self.__class__.__name__,
                    default=default_label,
                    reason=fallback_reason,
                )
                default_config_model = self.__class__._target_config_model(
                    default_target
                )
                try:
                    next_node_config = default_config_model(
                        node_name=default_label,
                        reasoning=fallback_reason,
                        confidence=0.1,
                    )
                except ValidationError as exc:
                    raise GraficoNodeDefinitionError(
                        "Cannot build fallback config for structured-routing target "
                        f"{default_target.__name__} using {default_config_model.__name__}. "
                        "The config model requires additional non-default fields. "
                        "Provide defaults for all target-specific fields or avoid relying "
                        "on fallback routing for this target."
                    ) from exc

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
        next_node = node_cls()
        next_node.config = next_node_config
        return next_node

    async def route_structured(self, *, ctx: GraphRunContext[StateT, DepsT]) -> Any:
        """Single routing entry point: optional hard-exit + structured next-node routing."""
        target_map = self.__class__._routing_target_map()
        if not target_map:
            return End(None)

        with logfire.span(
            "route after {node_name}",
            node_name=self.__class__.__name__,
        ):
            state: GraficoState = ctx.state
            state_snapshot = self._routing_state_snapshot(ctx).strip()
            result_of_current_node = self._routing_result_of_current_node(ctx)
            routing_working_memory_lines = [
                # assuming the latest entry is for the current node
                f"- {entry}"
                for entry in state.workflow_summary[:-1]
            ]
            routing_working_memory = (
                "\n".join(routing_working_memory_lines)
                if routing_working_memory_lines
                else "(Empty)"
            )
            prompt = ROUTING_USER_PROMPT.format(
                current_node=self.__class__.__name__,
                original_request=state.summarised_user_query,
                working_memory=routing_working_memory,
                result_of_current_node=result_of_current_node,
                state_snapshot_section=(
                    f"\n\nAdditional workflow state:\n{state_snapshot}"
                    if state_snapshot
                    else ""
                ),
                available_next_nodes=self._routing_target_descriptions(),
            )
            fallback_reason: str | None = None
            candidate: Any = None

            try:
                candidate = (
                    await self.__class__._routing_agent().run(
                        prompt,
                        output_type=self.__class__._routing_output_type(),
                    )
                ).output
                logfire.info(
                    "Raw routing agent output for {node}: {output}",
                    node=self.__class__.__name__,
                    output=candidate,
                )
            except Exception as e:
                fallback_reason = f"Fallback to default due to routing failure: {e}"

            return self._route_from_structured_candidate(
                ctx=ctx,
                candidate=candidate,
                fallback_reason=fallback_reason,
            )


class LLMGraficoNodeBase(GraficoNodeBase[StateT, DepsT, NodeRunEndT]):
    """Convenience base node with built-in LLM-inside-node agent."""

    llm_agent_instructions: ClassVar[str | list[str]] = []
    llm_agent_model: ClassVar[str] = "openai-responses:gpt-5.4"
    llm_output_type: ClassVar[Any] = str
    list_of_tools: ClassVar[list[Callable[..., Any]]] = []
    next_nodes: ClassVar[tuple[Any, ...]] = tuple()
    final_output: Any = None
    routing_decision: GraficoNodeBaseConfig | None = None

    @classmethod
    def _declared_next_targets(cls) -> list[tuple[str, Any]]:
        dedup: list[tuple[str, Any]] = []
        seen: set[str] = set()
        for target in cls.next_nodes:
            if target is End:
                label = "End"
            elif isinstance(target, type) and issubclass(target, BaseNode):
                if _is_end_target(target):
                    label = "End"
                elif issubclass(target, GraficoNodeBase):
                    label = target.__name__
                else:
                    raise GraficoNodeDefinitionError(
                        "Invalid declared successor for LLM node "
                        f"{cls.__name__}: {target.__name__}. "
                        "Non-end successors must subclass `GraficoNodeBase`."
                    )
            else:
                raise GraficoNodeDefinitionError(
                    f"Invalid declared successor for LLM node {cls.__name__}: {target!r}"
                )

            if label in seen:
                raise GraficoNodeDefinitionError(
                    f"Duplicate declared successor label `{label}` on {cls.__name__}."
                )
            seen.add(label)
            dedup.append((label, target))
        return dedup

    @classmethod
    def get_node_def(
        cls, local_ns: dict[str, Any] | None
    ) -> NodeDef[StateT, DepsT, NodeRunEndT]:
        del local_ns

        next_node_edges: dict[str, Edge] = {}
        end_edge: Edge | None = Edge(None) if not cls.next_nodes else None
        for label, target in cls._declared_next_targets():
            if label == "End":
                end_edge = Edge(None)
            else:
                next_node_edges[target.get_node_id()] = Edge(None)

        return NodeDef(
            node=cls,
            node_id=cls.get_node_id(),
            note=cls.get_note(),
            next_node_edges=next_node_edges,
            end_edge=end_edge,
            returns_base_node=False,
        )

    @classmethod
    def _routing_target_map(cls) -> dict[str, Any]:
        return {label: target for label, target in cls._declared_next_targets()}

    @classmethod
    def _llm_agent(cls) -> Agent:
        return create_agent(
            model=cls.llm_agent_model,
            instructions=cls.llm_agent_instructions,
            extra_tools=cls.list_of_tools,
        )

    @classmethod
    @lru_cache(maxsize=None)
    def _llm_envelope_output_type(cls) -> type[BaseModel]:
        return create_model(
            f"{cls.__name__}EnvelopeOutput",
            __module__=__name__,
            result=(
                cls.llm_output_type,
                Field(description="Primary task result produced by this node."),
            ),
            next_node=(
                cls._routing_output_type(),
                Field(description="Structured routing config for the next node."),
            ),
        )

    @classmethod
    @lru_cache(maxsize=None)
    def _llm_agent_output_type(cls) -> Any:
        if not cls._routing_target_map():
            return cls.llm_output_type
        return cls._llm_envelope_output_type()

    @classmethod
    def _split_llm_agent_output(
        cls,
        raw_output: Any,
    ) -> tuple[Any, GraficoNodeBaseConfig | None]:
        if not cls._routing_target_map():
            return raw_output, None

        envelope_type = cls._llm_envelope_output_type()
        if not isinstance(raw_output, envelope_type):
            raise RuntimeError(
                "LLMGraficoNodeBase expected an envelope output containing both "
                "`result` and `next_node`."
            )
        return raw_output.result, raw_output.next_node

    def _llm_routing_context_section(
        self,
        ctx: GraphRunContext[StateT, DepsT],
    ) -> str:
        if not self.__class__._routing_target_map():
            return ""

        state_snapshot = self._routing_state_snapshot(ctx).strip()
        routing_working_memory_lines = [
            f"- {entry}" for entry in ctx.state.workflow_summary[:-1]
        ]
        routing_working_memory = (
            "\n".join(routing_working_memory_lines)
            if routing_working_memory_lines
            else "(Empty)"
        )
        return LLM_ROUTING_CONTEXT_PROMPT.format(
            current_node=self.__class__.__name__,
            working_memory=routing_working_memory,
            state_snapshot_section=(
                f"\n\nAdditional workflow state:\n{state_snapshot}"
                if state_snapshot
                else ""
            ),
            available_next_nodes=self._routing_target_descriptions(),
        )

    def _llm_agent_user_prompt(self, ctx: GraphRunContext[StateT, DepsT]) -> str:
        return INPUT_PROMPT.format(
            main_input=ctx.state.summarised_user_query,
            last_node_result=(
                ctx.state.workflow_summary[-1]
                if ctx.state.workflow_summary
                else "(No previous nodes)"
            ),
            routed_inputs=(
                self.config.model_dump_json(
                    exclude={"node_name", "reasoning", "confidence"}
                )
                if self.config
                else "(No config)"
            ),
            routing_context_section=self._llm_routing_context_section(ctx),
        )

    def _routing_result_of_current_node(
        self, ctx: GraphRunContext[StateT, DepsT]
    ) -> str:
        del ctx
        final_output = getattr(self, "final_output", None)
        if final_output is None:
            return "No result yet"
        if hasattr(final_output, "model_dump_json"):
            return final_output.model_dump_json()
        return str(final_output)

    def _consume_llm_stream_event(
        self,
        *,
        ctx: GraphRunContext[StateT, DepsT],
        event: Any,
    ) -> None:
        # Default hook is a no-op. `del` only removes local bindings here;
        # objects stay alive while referenced elsewhere, and final cleanup follows Python refcounting/GC.
        del ctx, event

    def _consume_llm_agent_final_output(
        self,
        *,
        ctx: GraphRunContext[StateT, DepsT],
        final_output: Any,
    ) -> None:
        del ctx, final_output

    async def run(
        self, ctx: GraphRunContext[StateT, DepsT]
    ) -> BaseNode[StateT, DepsT, Any] | End[NodeRunEndT]:
        raw_output = None

        async for event in self.__class__._llm_agent().run_stream_events(
            user_prompt=self._llm_agent_user_prompt(ctx),
            deps=ctx.deps,
            # Routed LLM nodes return a single envelope so task output and routing
            # stay consistent without paying for a second model call.
            output_type=self.__class__._llm_agent_output_type(),
        ):
            self._consume_llm_stream_event(ctx=ctx, event=event)
            if isinstance(event, AgentRunResultEvent):
                raw_output = event.result.output

        if raw_output is None:
            raise RuntimeError("stream finished without producing a result")

        final_output, routing_decision = self.__class__._split_llm_agent_output(
            raw_output
        )
        self.final_output = final_output
        self.routing_decision = routing_decision
        self._consume_llm_agent_final_output(ctx=ctx, final_output=final_output)
        ctx.state.add_to_workflow_summary(
            f"[{self.__class__.__name__}]: {final_output}"
        )

        if routing_decision is not None:
            logfire.info(
                "Raw routed envelope output for {node}: {output}",
                node=self.__class__.__name__,
                output=routing_decision,
            )
            with logfire.span(
                "route after {node_name}",
                node_name=self.__class__.__name__,
            ):
                return self._route_from_structured_candidate(
                    ctx=ctx,
                    candidate=routing_decision,
                )

        return End(final_output)

    def route_structured(self, *, ctx):
        raise Exception(
            "LLMGraficoNodeBase resolves routing from the main agent envelope output "
            "during run(). Manual route_structured() calls are not supported."
        )
