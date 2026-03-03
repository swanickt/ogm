from dataclasses import dataclass, field
from typing import (
    Annotated,
    Any,
    Callable,
    ClassVar,
    Generic,
    List,
    Optional,
    Tuple,
    cast,
    get_origin,
    get_args,
)
import logfire
from typing_extensions import TypeVar  # to support default= in Generic
from types import FunctionType

from pydantic_ai import Agent, AgentRunResultEvent, PartDeltaEvent, RunContext, Tool
from pydantic_graph import BaseNode, Edge, End, GraphRunContext

from grafico.abstraction.schema import (
    GraficoState,
    GraficoNodeBaseConfig,
    GraficoNodeBaseResult,
    EndConfig,
)
from grafico.agents.router_agent import (
    build_discriminated_output_type,
    build_router_agent,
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
    """Load the working memory for the given agent name. If you want to examine each agent's results in detail, use this function."""

    wm = ctx.deps.working_memory
    if agent_name not in wm:
        return f"No working memory found for the agent: {agent_name}"
    return wm[agent_name].model_dump_json()


def log_event(event: PartDeltaEvent) -> None:
    # print("stream event ->", event)
    buffer = getattr(log_event, "_buffer", "")
    if isinstance(event, PartDeltaEvent):
        delta = getattr(event, "delta", None)
        content_delta = getattr(delta, "content_delta", None)
        if not content_delta:
            return
        buffer += content_delta
        while True:
            newline_index = buffer.find("\n")
            if newline_index == -1:
                break
            logfire.info(buffer[:newline_index])
            buffer = buffer[newline_index + 1 :]
        setattr(log_event, "_buffer", buffer)
        return

    if isinstance(event, AgentRunResultEvent):
        if buffer:
            logfire.info(buffer)
            buffer = ""
        setattr(log_event, "_buffer", buffer)


def _clone_function(fn: Callable[..., Any]) -> FunctionType:
    new_fn = FunctionType(
        fn.__code__,
        fn.__globals__,
        name=fn.__name__,
        argdefs=fn.__defaults__,
        closure=fn.__closure__,
    )
    new_fn.__kwdefaults__ = getattr(fn, "__kwdefaults__", None)
    new_fn.__annotations__ = dict(getattr(fn, "__annotations__", {}))
    new_fn.__doc__ = fn.__doc__
    new_fn.__qualname__ = fn.__qualname__
    return new_fn


RunInputT = TypeVar("RunInputT", contravariant=True, default=GraficoNodeBaseConfig)
RunOutputT = TypeVar("RunOutputT", covariant=True, default=GraficoNodeBaseResult)


# TODO we can try if we can make this a GraphBaseModel
@dataclass
class GraficoNode(
    Generic[RunInputT, RunOutputT], BaseNode[GraficoState, RunInputT, RunOutputT]
):
    """Generic node whose subclasses can advertise different successors without redefining `run`."""

    model: str = "openai-responses:gpt-5.2"
    agent: ClassVar[Agent] = None
    routing_agent: ClassVar[Agent] = (
        None  # TODO this can be a standalone agent for routing
    )
    context: ClassVar[str] = ""
    list_of_tools: ClassVar[List[Callable[..., Any]]] = None
    dynamic_content: ClassVar[Optional[callable]] = None

    input_type: ClassVar[RunInputT] = GraficoNodeBaseConfig
    output_type: ClassVar[Optional[RunOutputT]] = GraficoNodeBaseResult
    event_consumer: Optional[Callable[[PartDeltaEvent], None]] = None

    routed_input: Optional[GraficoNodeBaseConfig] = field(
        default=None, init=False
    )  # will be set by the routing agent
    final_output: Optional[RunOutputT] = field(
        default=None, init=False
    )  # produced by agent

    # Each subclass can declare which node classes might come next.
    next_node_ids: ClassVar[Tuple[str, ...]] = tuple()
    next_nodes: ClassVar[Tuple[type[BaseNode[GraficoState, RunInputT, Any]], ...]] = (
        tuple()
    )

    def __init_subclass__(cls, **kwargs: Any) -> None:  # type: ignore[override]
        super().__init_subclass__(**kwargs)
        # Infer the input_type and output_type from the generic parameter
        for base in getattr(cls, "__orig_bases__", ()):
            if get_origin(base) is GraficoNode:
                (
                    _run_input_type,
                    _run_output_type,
                ) = get_args(base)
                if _run_input_type is not Any:
                    cls.input_type = _run_input_type
                if _run_output_type is not Any:
                    cls.output_type = _run_output_type
                break
        if "run" not in cls.__dict__:
            base_run = next(
                (
                    base.__dict__["run"]
                    for base in cls.__mro__[1:]
                    if "run" in base.__dict__
                ),
                None,
            )
            if base_run is not None:
                cls.run = _clone_function(base_run)  # type: ignore[assignment]
                cls.run.__qualname__ = f"{cls.__name__}.run"

        cls.agent = Agent(
            model=cls.model,  # "gpt-5.2",
            # TODO: changed instructions to cls.context. Test it and see if it works.
            instructions=cls.context,  # f"{cls.__doc__}"
            output_type=cls.output_type,
            deps_type=GraficoState,
            tools=[Tool(t, max_retries=3) for t in cls.list_of_tools]
            if bool(cls.list_of_tools)
            else [],
        )

        if cls.dynamic_content:

            @cls.agent.instructions()
            def dynamic_content_prompt(ctx: RunContext) -> str:
                return cls.dynamic_content(ctx)

        cls._refresh_return_annotation()

    @classmethod
    def _refresh_return_annotation(cls) -> None:
        """Refresh the run() return annotation using resolved successor classes."""
        if cls.next_nodes:
            annotated_next = tuple(
                Annotated[next_node, Edge(f"{cls.__name__} to {label}")]
                for next_node, label in zip(
                    cls.next_nodes, cls.next_node_ids, strict=False
                )
                if next_node is not End
            )
        else:
            annotated_next = tuple()

        return_hint: Any = End[
            RunOutputT
        ]  # NOTE here we assume any node can exit the graph
        for option in annotated_next:
            return_hint = return_hint | option  # type: ignore[operator]
        cls.run.__annotations__["return"] = return_hint

        routing_output_type = cls._routing_output_type()

        # Here we also prepare the routing agent
        cls.routing_agent = build_router_agent(
            model=cls.model,
            system_prompt=ROUTING_SYSTEM_PROMPT,
            deps_type=GraficoState,
            output_type=routing_output_type,
            tools=[
                Tool(load_working_memory, max_retries=3, takes_ctx=True),
            ],
        )

        @cls.routing_agent.system_prompt(dynamic=True)
        def mermaid_graph_prompt(ctx: GraphRunContext) -> str:
            return f"Here is the Mermaid graph code of the grafico workflow: \n```mermaid\n{ctx.state.mermaid_graph}\n```"

    @classmethod
    def _routing_output_type(cls) -> Any:
        node_name_to_config: dict[str, type[GraficoNodeBaseConfig]] = {}
        available_nodes: list[str] = []
        if cls.next_nodes:
            for node_id, next_node in zip(
                cls.next_node_ids, cls.next_nodes, strict=False
            ):
                if next_node is End:
                    node_name_to_config[node_id or "End"] = EndConfig
                    available_nodes.append(node_id or "End")
                    continue
                input_type = getattr(next_node, "input_type", GraficoNodeBaseConfig)
                if node_id:
                    node_name_to_config[node_id] = input_type
                    available_nodes.append(node_id)

        if not available_nodes:
            node_name_to_config["End"] = EndConfig
            available_nodes = ["End"]

        return build_discriminated_output_type(
            available_nodes=available_nodes,
            node_name_to_config=node_name_to_config,
            fallback=EndConfig,
        )

    @classmethod
    def _routing_target_map(
        cls,
    ) -> dict[str, type[BaseNode[GraficoState, RunInputT, Any]] | type[End]]:
        targets: dict[
            str, type[BaseNode[GraficoState, RunInputT, Any]] | type[End]
        ] = {}
        for node_id, node_cls in zip(cls.next_node_ids, cls.next_nodes, strict=False):
            if not node_id or node_cls is None:
                continue
            targets[node_id] = node_cls
        return targets

    def _routing_prompt(self, ctx: GraphRunContext) -> str:
        target_descriptions: list[str] = []
        for node_id, node_cls in self._routing_target_map().items():
            if node_cls is End:
                desc = "End the workflow and return the accumulated output."
            else:
                desc = (node_cls.__doc__ or "").strip()
            target_descriptions.append(
                f"- {node_id}: {desc or 'No description provided.'}"
            )

        result_of_current_node = (
            f"```json\n{self.final_output.model_dump_json()}\n```"
            if self.final_output
            else "No result yet"
        )

        return ROUTING_USER_PROMPT.format(
            current_node=self.__class__.__name__,
            original_request=ctx.state.message,
            working_memory=ctx.state.get_working_memory_summary(),
            result_of_current_node=result_of_current_node,
            available_next_nodes="\n".join(target_descriptions),
        )

    async def _route_next_node(
        self, ctx: GraphRunContext
    ) -> BaseNode[GraficoState, RunInputT, Any] | End[RunOutputT] | None:
        prompt = self._routing_prompt(ctx)
        # NOTE since `output_type=routing_output_type`
        # the output types will be registered as `final_results__...` tools
        routing_result = await self.__class__.routing_agent.run(prompt, deps=ctx.state)

        next_node_config = routing_result.output
        if not isinstance(next_node_config, GraficoNodeBaseConfig):
            logfire.warning(
                "Routing agent returned unexpected payload type: %s",
                type(next_node_config),
            )
            return None

        self.routed_input = next_node_config

        if next_node_config.node_name == "End":
            if self.final_output is None:
                raise RuntimeError(
                    "Routing agent chose 'End' before node produced output"
                )
            # TODO do we return only final_output? or do we return working_memory as well?
            return End(self.final_output)

        targets = self._routing_target_map()
        next_cls = targets.get(next_node_config.node_name)
        if next_cls is None:
            logfire.warning(
                "Routing agent selected unknown node '%s'", next_node_config.node_name
            )
            return None

        next_instance = next_cls()
        if isinstance(next_instance, GraficoNode):
            next_instance.routed_input = next_node_config
        return next_instance

    async def run(
        self, ctx: GraphRunContext
    ) -> End[RunOutputT] | BaseNode[GraficoState, None, Any]:
        if self.context is not None:
            async for event in self.__class__.agent.run_stream_events(
                user_prompt=INPUT_PROMPT.format(
                    main_input=ctx.state.message,
                    routed_inputs=self.routed_input,
                ),
                deps=ctx.state,
            ):
                # TODO image handling are completely ignored for now, need to bring it back
                if self.event_consumer:
                    self.event_consumer(event)
                if isinstance(event, AgentRunResultEvent):
                    self.final_output = cast(RunOutputT, event.result.output)
                    # we just append the final output to the working memory
                    ctx.state.working_memory[self.__class__.__name__] = (
                        event.result.output
                    )

        if self.next_nodes:
            routed = await self._route_next_node(ctx)
            if routed is not None:
                return routed

            fallback = self.next_nodes[0] if self.next_nodes else None
            if fallback is End and self.final_output is not None:
                return End(self.final_output)
            if fallback and fallback is not End:
                return fallback()
        if self.final_output is None:
            raise RuntimeError("stream finished without producing a result")
        return End(self.final_output)
