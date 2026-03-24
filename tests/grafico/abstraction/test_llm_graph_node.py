from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Literal

import pytest
from pydantic_ai import AgentRunResultEvent
from pydantic_graph import End, Graph

from grafico.abstraction.graph import GraficoNodeBase, LLMGraficoNodeBase
from grafico.abstraction.graph_end import GraficoGraphEndBase
from grafico.abstraction.schema import GraficoNodeBaseConfig, GraficoState


class _NextNodeConfig(GraficoNodeBaseConfig):
    node_name: Literal["_NextNode"] = "_NextNode"
    routed_value: str = ""


@dataclass
class _NextNode(GraficoNodeBase[Any, Any, str]):
    config: _NextNodeConfig | None = None

    async def run(self, ctx) -> End[str]:
        raise NotImplementedError


@dataclass
class _GraphEndNode(GraficoGraphEndBase[GraficoState, Any, str]):
    async def build_result(self, ctx) -> str:
        return "done"


class _LeafLLMNode(LLMGraficoNodeBase[GraficoState, Any, str]):
    llm_agent_instructions = "leaf instructions"
    llm_agent_model = "test-leaf-model"


class _RoutingLLMNode(LLMGraficoNodeBase[GraficoState, Any, str]):
    llm_agent_instructions = "routing instructions"
    llm_agent_model = "test-routing-model"
    next_nodes = (_NextNode, _GraphEndNode)


def _ctx() -> SimpleNamespace:
    return SimpleNamespace(
        state=GraficoState(summarised_user_query="hello"),
        deps=None,
    )


@pytest.mark.unit
def test_llm_graph_node_leaf_registers_end_edge_for_graph_construction():
    graph = Graph(nodes=[_LeafLLMNode], auto_instrument=False)

    node_def = graph.node_defs[_LeafLLMNode.get_node_id()]
    assert node_def.next_node_edges == {}
    assert node_def.end_edge is not None


@pytest.mark.unit
def test_llm_graph_node_declared_next_nodes_define_graph_connectivity():
    graph = Graph(
        nodes=[_RoutingLLMNode, _NextNode, _GraphEndNode], auto_instrument=False
    )

    node_def = graph.node_defs[_RoutingLLMNode.get_node_id()]
    assert set(node_def.next_node_edges.keys()) == {_NextNode.get_node_id()}
    assert node_def.end_edge is not None


@pytest.mark.asyncio
@pytest.mark.unit
async def test_llm_graph_node_routes_from_envelope_output_without_router_agent(
    monkeypatch,
):
    recorded: dict[str, Any] = {}

    class _LLMAgent:
        async def run_stream_events(self, *args, **kwargs):
            recorded["llm_prompt"] = kwargs["user_prompt"]
            recorded["output_type"] = kwargs["output_type"]
            envelope_type = kwargs["output_type"]
            yield SimpleNamespace()
            yield AgentRunResultEvent(
                result=SimpleNamespace(
                    output=envelope_type(
                        result="llm output",
                        next_node=_NextNodeConfig(
                            node_name="_NextNode",
                            reasoning="next",
                            confidence=0.9,
                        ),
                    )
                )
            )

    monkeypatch.setattr(
        "grafico.abstraction.graph.create_agent", lambda **_: _LLMAgent()
    )
    monkeypatch.setattr(
        "grafico.abstraction.graph.build_router_agent",
        lambda **_: pytest.fail("LLMGraficoNodeBase should not build a router agent"),
    )

    ctx = _ctx()
    routed = await _RoutingLLMNode().run(ctx=ctx)

    assert isinstance(routed, _NextNode)
    assert routed.config is not None
    assert routed.config.node_name == "_NextNode"
    assert set(recorded["output_type"].model_fields) == {"result", "next_node"}
    assert "Available next nodes" in recorded["llm_prompt"]
    assert "**Current node**:" not in recorded["llm_prompt"]
    assert "- _NextNode:" in recorded["llm_prompt"]
    assert "- End:" in recorded["llm_prompt"]
    assert ctx.state.workflow_summary[0] == "[_RoutingLLMNode]: llm output"
    assert ctx.state.workflow_summary[1].startswith(
        "[AI Routing]: _RoutingLLMNode -> _NextNode"
    )


@pytest.mark.asyncio
@pytest.mark.unit
async def test_llm_graph_node_returns_end_when_no_successors(monkeypatch):
    recorded: dict[str, Any] = {}

    class _LLMAgent:
        async def run_stream_events(self, *args, **kwargs):
            recorded["output_type"] = kwargs["output_type"]
            yield AgentRunResultEvent(result=SimpleNamespace(output="leaf output"))

    monkeypatch.setattr(
        "grafico.abstraction.graph.create_agent", lambda **_: _LLMAgent()
    )

    routed = await _LeafLLMNode().run(ctx=_ctx())

    assert isinstance(routed, End)
    assert routed.data == "leaf output"
    assert recorded["output_type"] is str


@pytest.mark.asyncio
@pytest.mark.unit
async def test_llm_graph_node_stream_hook_consumes_all_events(monkeypatch):
    seen_event_types: list[str] = []

    class _HookedLeafLLMNode(_LeafLLMNode):
        def _consume_llm_stream_event(self, *, ctx, event) -> None:
            assert ctx.state.summarised_user_query == "hello"
            seen_event_types.append(type(event).__name__)

    class _LLMAgent:
        async def run_stream_events(self, *args, **kwargs):
            yield SimpleNamespace(marker="first")
            yield AgentRunResultEvent(result=SimpleNamespace(output="hooked output"))

    monkeypatch.setattr(
        "grafico.abstraction.graph.create_agent", lambda **_: _LLMAgent()
    )

    routed = await _HookedLeafLLMNode().run(ctx=_ctx())

    assert isinstance(routed, End)
    assert routed.data == "hooked output"
    assert seen_event_types == ["SimpleNamespace", "AgentRunResultEvent"]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_llm_graph_node_raises_when_stream_finishes_without_result(monkeypatch):
    class _LLMAgent:
        async def run_stream_events(self, *args, **kwargs):
            if False:
                yield None

    monkeypatch.setattr(
        "grafico.abstraction.graph.create_agent", lambda **_: _LLMAgent()
    )

    with pytest.raises(
        RuntimeError, match="stream finished without producing a result"
    ):
        await _LeafLLMNode().run(ctx=_ctx())


@pytest.mark.unit
def test_llm_graph_node_builds_agent_from_classvars(monkeypatch):
    recorded: dict[str, Any] = {}

    def _fake_create_agent(**kwargs):
        recorded.update(kwargs)
        return object()

    monkeypatch.setattr("grafico.abstraction.graph.create_agent", _fake_create_agent)

    _RoutingLLMNode._llm_agent()

    assert recorded == {
        "model": _RoutingLLMNode.llm_agent_model,
        "instructions": _RoutingLLMNode.llm_agent_instructions,
        "extra_tools": _RoutingLLMNode.list_of_tools,
    }
