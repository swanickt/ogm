from __future__ import annotations

from dataclasses import dataclass, field
from types import UnionType
from typing import (
    Annotated,
    Any,
    Awaitable,
    Callable,
    ClassVar,
    Generic,
    List,
    Optional,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)
import sys

import logfire
from pydantic import BaseModel
from pydantic_ai import Agent, AgentRunResultEvent, RunContext, Tool
from pydantic_graph import BaseNode, Edge, End, GraphRunContext
from typing_extensions import Never, TypeVar

from grafico.abstraction.schema import (
    EndConfig,
    GraficoNodeBaseConfig,
    GraficoNodeBaseResult,
    GraficoState,
)
from grafico.agents.router_agent import (
    build_discriminated_output_type,
    build_router_agent,
    route_with_dynamic_config,
)


INPUT_PROMPT = """Here is the original user request:
{main_input}

Routing config for this node:
{routed_inputs}
"""

ROUTING_SYSTEM_PROMPT = """You are a workflow router.
Choose exactly one next node config from the provided schema.
Prefer ending only when the request is satisfied or no useful action remains.
"""

ROUTING_USER_PROMPT = """Current node: {current_node}
Original request: {original_request}

Working memory summary:
{working_memory}

Result from current node:
{result_of_current_node}

Available next nodes:
{available_next_nodes}

Return the best next-node config.
"""


def load_working_memory(ctx: RunContext, agent_name: str) -> str:
    """Load working memory for one agent name."""
    wm = ctx.deps.working_memory
    if agent_name not in wm:
        return f"No working memory found for the agent: {agent_name}"
    return wm[agent_name].model_dump_json()


RunInputT = TypeVar("RunInputT", contravariant=True, default=GraficoNodeBaseConfig)
RunOutputT = TypeVar("RunOutputT", covariant=True, default=GraficoNodeBaseResult)
StateT = TypeVar("StateT")
DepsT = TypeVar("DepsT")
NodeRunEndT = TypeVar("NodeRunEndT", covariant=True, default=Never)


def _extract_node_target_from_annotation(tp: Any) -> list[tuple[str, Any]]:
    """Extract ordered (label, target) pairs from a run() return annotation."""
    origin = get_origin(tp)

    if origin is Annotated:
        args = get_args(tp)
        inner = args[0]
        label = None
        for meta in args[1:]:
            if isinstance(meta, Edge):
                label = meta.label
                break
        extracted = _extract_node_target_from_annotation(inner)
        if label and extracted:
            first_label, first_target = extracted[0]
            return [(label or first_label, first_target)]
        return extracted

    if origin in (UnionType, tuple) or str(origin) == "typing.Union":
        result: list[tuple[str, Any]] = []
        for arg in get_args(tp):
            result.extend(_extract_node_target_from_annotation(arg))
        return result

    if origin is End:
        return [("End", End)]

    if isinstance(tp, type) and issubclass(tp, BaseNode):
        return [(tp.__name__, tp)]

    return []


def _normalize_target_label(label: str, target: Any) -> str:
    if target is End:
        return "End"
    if isinstance(target, type) and target.__name__.endswith("GraphEnd"):
        return "End"
    return label


@dataclass
class GraficoNodeBase(
    Generic[StateT, DepsT, NodeRunEndT], BaseNode[StateT, DepsT, NodeRunEndT]
):
    """Reusable base node with optional structured routing support."""

    routing_model: ClassVar[str] = "openai-responses:gpt-5.2"
    routing_system_prompt: ClassVar[str] = ROUTING_SYSTEM_PROMPT
    routing_agent: ClassVar[Agent | None] = None

    routed_input: Optional[GraficoNodeBaseConfig] = field(default=None, init=False)

    @classmethod
    def _resolve_run_return_targets(cls) -> list[tuple[str, Any]]:
        module_ns = vars(sys.modules[cls.__module__])
        local_ns = {cls.__name__: cls, "End": End, "BaseNode": BaseNode}
        hints = get_type_hints(
            cls.run, globalns=module_ns, localns=local_ns, include_extras=True
        )
        return_annotation = hints.get("return")
        if return_annotation is None:
            return []

        extracted = _extract_node_target_from_annotation(return_annotation)

        dedup: list[tuple[str, Any]] = []
        seen: set[str] = set()
        for label, target in extracted:
            label = _normalize_target_label(label, target)
            if label in seen:
                continue
            seen.add(label)
            dedup.append((label, target))
        return dedup

    @classmethod
    def _routing_target_map(cls) -> dict[str, Any]:
        return {label: target for label, target in cls._resolve_run_return_targets()}

    @classmethod
    def _routing_output_type(cls) -> Any:
        target_map = cls._routing_target_map()
        node_name_to_config: dict[str, type[GraficoNodeBaseConfig]] = {}
        available_nodes: list[str] = []
        for label, target in target_map.items():
            if target is End:
                node_name_to_config[label] = EndConfig
            else:
                node_name_to_config[label] = getattr(
                    target, "input_type", GraficoNodeBaseConfig
                )
            available_nodes.append(label)

        if not available_nodes:
            node_name_to_config["End"] = EndConfig
            available_nodes = ["End"]

        return build_discriminated_output_type(
            available_nodes=available_nodes,
            node_name_to_config=node_name_to_config,
            fallback=EndConfig,
        )

    @classmethod
    def _get_or_create_routing_agent(cls) -> Agent:
        if cls.routing_agent is not None:
            return cls.routing_agent

        cls.routing_agent = build_router_agent(
            model=cls.routing_model,
            system_prompt=cls.routing_system_prompt,
            deps_type=GraficoState,
            output_type=cls._routing_output_type(),
            tools=[Tool(load_working_memory, max_retries=3, takes_ctx=True)],
        )

        @cls.routing_agent.system_prompt(dynamic=True)
        def mermaid_graph_prompt(ctx: GraphRunContext) -> str:
            mermaid = getattr(ctx.state, "mermaid_graph", "")
            if not mermaid:
                return ""
            return (
                "Here is the Mermaid graph code of the grafico workflow: "
                f"\n```mermaid\n{mermaid}\n```"
            )

        return cls.routing_agent

    def _routing_prompt(self, ctx: GraphRunContext, result_of_current_node: str) -> str:
        target_descriptions: list[str] = []
        for node_id, node_cls in self.__class__._routing_target_map().items():
            if node_cls is End:
                desc = "End the workflow and return the accumulated output."
            else:
                desc = (node_cls.__doc__ or "").strip()
            target_descriptions.append(
                f"- {node_id}: {desc or 'No description provided.'}"
            )

        return ROUTING_USER_PROMPT.format(
            current_node=self.__class__.__name__,
            original_request=getattr(ctx.state, "message", ""),
            working_memory=getattr(
                ctx.state, "get_working_memory_summary", lambda: "(Empty)"
            )(),
            result_of_current_node=result_of_current_node,
            available_next_nodes="\n".join(target_descriptions),
        )

    def _instantiate_next_node(
        self, next_node_config: GraficoNodeBaseConfig, end_value: Any
    ) -> Any:
        targets = self.__class__._routing_target_map()
        next_cls = targets.get(next_node_config.node_name)
        if next_cls is End:
            return End(end_value)
        if next_cls is None:
            return None

        try:
            next_instance = next_cls(config=next_node_config)
        except TypeError:
            next_instance = next_cls()

        if hasattr(next_instance, "routed_input"):
            setattr(next_instance, "routed_input", next_node_config)
        return next_instance

    async def route_next_via_structured_output(
        self,
        *,
        ctx: GraphRunContext,
        result_of_current_node: str,
        end_value: Any,
    ) -> Any:
        """Route to the next node by treating route decision as structured output."""
        target_map = self.__class__._routing_target_map()
        if not target_map:
            return End(end_value)

        default_label = next(iter(target_map.keys()))
        prompt = self._routing_prompt(ctx, result_of_current_node)

        try:
            routing_result = await self.__class__._get_or_create_routing_agent().run(
                prompt, deps=ctx.state
            )
            next_node_config = routing_result.output
            if not isinstance(next_node_config, GraficoNodeBaseConfig):
                raise TypeError(
                    f"Unexpected routing payload type: {type(next_node_config)}"
                )
        except Exception as e:
            logfire.warning(
                "Routing failed for {node}, fallback to default '{default}': {error}",
                node=self.__class__.__name__,
                default=default_label,
                error=str(e),
            )
            next_node_config = GraficoNodeBaseConfig(
                node_name=default_label,
                reasoning=f"Fallback to default due to routing failure: {e}",
                confidence=0.1,
            )

        self.routed_input = next_node_config
        routed = self._instantiate_next_node(next_node_config, end_value=end_value)
        if routed is not None:
            return routed

        # Fallback to first candidate to keep graph progressing.
        fallback_target = target_map[default_label]
        if fallback_target is End:
            return End(end_value)
        return fallback_target()

    async def route_next_auto(
        self,
        *,
        ctx: GraphRunContext[StateT, DepsT],
        dynamic_router: Callable[[Any, str, list[str]], Awaitable[BaseModel]],
        default_node: str | None = None,
        end_factory: Callable[[], Any] | None = None,
        end_node: str = "End",
        config_arg_name: str = "config",
    ) -> Any:
        """Route using candidates inferred from run() type hints."""
        target_map = self.__class__._routing_target_map()
        if not target_map:
            raise RuntimeError(
                f"No reachable next nodes inferred from {self.__class__.__name__}.run return type hint."
            )

        inferred_end_factory = end_factory
        if inferred_end_factory is None and end_node in target_map:
            end_target = target_map[end_node]
            if end_target is not End:
                inferred_end_factory = end_target

        chosen_default = default_node or next(iter(target_map.keys()))
        return await route_with_dynamic_config(
            ctx=ctx,
            current_node=self.__class__.__name__,
            available_node_classes=target_map,
            dynamic_router=dynamic_router,
            default_node=chosen_default,
            end_factory=inferred_end_factory,
            end_node=end_node,
            config_arg_name=config_arg_name,
        )

    def should_hard_exit(
        self,
        *,
        ctx: GraphRunContext[StateT, DepsT],
        field: str = "exit_node",
        expected_value: str | None = None,
    ) -> bool:
        """Return True when state requests this node to hard-exit the graph."""
        state_value = getattr(ctx.state, field, None)
        return state_value == (expected_value or self.__class__.__name__)

    async def route_or_end(
        self,
        *,
        ctx: GraphRunContext[StateT, DepsT],
        dynamic_router: Callable[[Any, str, list[str]], Awaitable[BaseModel]],
        end_factory: Callable[[], Any],
        hard_exit_field: str | None = "exit_node",
        hard_exit_value: str | None = None,
        default_node: str | None = None,
        end_node: str = "End",
        config_arg_name: str = "config",
    ) -> Any:
        """Hard-exit to end_factory when requested; otherwise route to next node."""
        if hard_exit_field and self.should_hard_exit(
            ctx=ctx,
            field=hard_exit_field,
            expected_value=hard_exit_value,
        ):
            return end_factory()

        return await self.route_next_auto(
            ctx=ctx,
            dynamic_router=dynamic_router,
            default_node=default_node,
            end_node=end_node,
            config_arg_name=config_arg_name,
        )


@dataclass
class LLMGraficoNode(
    GraficoNodeBase[GraficoState, RunInputT, RunOutputT], Generic[RunInputT, RunOutputT]
):
    """Grafico node with optional internal LLM execution and structured-output routing."""

    model: ClassVar[str] = "openai-responses:gpt-5.2"
    agent: ClassVar[Agent] = None
    context: ClassVar[str] = ""
    list_of_tools: ClassVar[List[Callable[..., Any]] | None] = None
    dynamic_content: ClassVar[Optional[callable]] = None

    input_type: ClassVar[RunInputT] = GraficoNodeBaseConfig
    output_type: ClassVar[Optional[RunOutputT]] = GraficoNodeBaseResult
    event_consumer: Optional[Callable[[PartDeltaEvent], None]] = None

    node_result: Optional[RunOutputT] = field(default=None, init=False)

    def __init_subclass__(cls, **kwargs: Any) -> None:  # type: ignore[override]
        super().__init_subclass__(**kwargs)

        for base in getattr(cls, "__orig_bases__", ()):
            if get_origin(base) is LLMGraficoNode:
                _run_input_type, _run_output_type = get_args(base)
                if _run_input_type is not Any:
                    cls.input_type = _run_input_type
                if _run_output_type is not Any:
                    cls.output_type = _run_output_type
                break

        cls.agent = Agent(
            model=cls.model,
            instructions=cls.context,
            output_type=cls.output_type,
            deps_type=GraficoState,
            tools=[Tool(t, max_retries=3) for t in cls.list_of_tools or []],
        )

        if cls.dynamic_content:

            @cls.agent.instructions()
            def dynamic_content_prompt(ctx: RunContext) -> str:
                return cls.dynamic_content(ctx)

    async def run(
        self, ctx: GraphRunContext
    ) -> End[RunOutputT] | BaseNode[GraficoState, None, Any]:
        async for event in self.__class__.agent.run_stream_events(
            user_prompt=INPUT_PROMPT.format(
                main_input=ctx.state.message,
                routed_inputs=self.routed_input,
            ),
            deps=ctx.state,
        ):
            if self.event_consumer:
                self.event_consumer(event)
            if isinstance(event, AgentRunResultEvent):
                self.node_result = cast(RunOutputT, event.result.output)
                ctx.state.working_memory[self.__class__.__name__] = event.result.output

        if self.node_result is None:
            raise RuntimeError("stream finished without producing a result")

        # If there are no next nodes, return current node result directly.
        if not self.__class__._routing_target_map():
            return End(self.node_result)

        result_text = (
            f"```json\n{self.node_result.model_dump_json()}\n```"
            if isinstance(self.node_result, BaseModel)
            else str(self.node_result)
        )
        return await self.route_next_via_structured_output(
            ctx=ctx,
            result_of_current_node=result_text,
            end_value=self.node_result,
        )
