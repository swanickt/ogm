from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Literal

import pytest
from pydantic_graph import End

from grafico.abstraction.graph import (
    GraficoNodeBase,
    GraficoNodeDefinitionError,
)
from grafico.abstraction.schema import GraficoNodeBaseConfig, GraficoState


@dataclass
class _TestNode(GraficoNodeBase[Any, Any, Any]):
    async def run(self, ctx) -> End[Any] | "_NextNode":
        raise NotImplementedError


@dataclass
class _SingleTargetNode(GraficoNodeBase[Any, Any, Any]):
    async def run(self, ctx) -> "_NextNode":
        raise NotImplementedError


class _NextNodeConfig(GraficoNodeBaseConfig):
    node_name: Literal["_NextNode"] = "_NextNode"


@dataclass
class _NextNode(GraficoNodeBase[Any, Any, Any]):
    config: _NextNodeConfig | None = None

    async def run(self, ctx) -> End[Any]:
        raise NotImplementedError


class _ConfiguredNextNodeConfig(GraficoNodeBaseConfig):
    node_name: Literal["_ConfiguredNextNode"] = "_ConfiguredNextNode"
    max_steps: int = 7


@dataclass
class _ConfiguredNextNode(GraficoNodeBase[Any, Any, Any]):
    config: _ConfiguredNextNodeConfig | None = None

    async def run(self, ctx) -> End[Any]:
        raise NotImplementedError


class _RequiredConfiguredNextNodeConfig(GraficoNodeBaseConfig):
    node_name: Literal["_RequiredConfiguredNextNode"] = "_RequiredConfiguredNextNode"
    required_value: str


@dataclass
class _RequiredConfiguredNextNode(GraficoNodeBase[Any, Any, Any]):
    config: _RequiredConfiguredNextNodeConfig | None = None

    async def run(self, ctx) -> End[Any]:
        raise NotImplementedError


@dataclass
class _ConfiguredDefaultNode(GraficoNodeBase[Any, Any, Any]):
    async def run(self, ctx) -> "_ConfiguredNextNode":
        raise NotImplementedError


@dataclass
class _RequiredConfigDefaultNode(GraficoNodeBase[Any, Any, Any]):
    async def run(self, ctx) -> "_RequiredConfiguredNextNode":
        raise NotImplementedError


def _ctx(**state_overrides: Any) -> SimpleNamespace:
    state = GraficoState(summarised_user_query="hello")
    for key, value in state_overrides.items():
        setattr(state, key, value)
    return SimpleNamespace(state=state, deps=None)


def _next_node_decision(*, reasoning: str, confidence: float) -> _NextNodeConfig:
    return _NextNodeConfig(reasoning=reasoning, confidence=confidence)


@pytest.mark.asyncio
@pytest.mark.unit
async def test_route_structured_routes_to_selected_node(monkeypatch):
    class _Agent:
        async def run(self, prompt, *, output_type=None, **kwargs):
            return SimpleNamespace(
                output=_next_node_decision(reasoning="ok", confidence=1.0)
            )

    monkeypatch.setattr(
        "grafico.abstraction.graph.build_router_agent", lambda **_: _Agent()
    )

    node = _TestNode()
    routed = await node.route_structured(ctx=_ctx())

    assert isinstance(routed, _NextNode)
    assert node.config is None
    assert isinstance(routed.config, _NextNodeConfig)
    assert routed.config.node_name == "_NextNode"


@pytest.mark.asyncio
@pytest.mark.unit
async def test_route_structured_records_decision_on_state(monkeypatch):
    class _Agent:
        async def run(self, prompt, *, output_type=None, **kwargs):
            return SimpleNamespace(
                output=_next_node_decision(reasoning="ok", confidence=0.7)
            )

    monkeypatch.setattr(
        "grafico.abstraction.graph.build_router_agent", lambda **_: _Agent()
    )

    ctx = _ctx()
    node = _TestNode()
    routed = await node.route_structured(ctx=ctx)

    assert isinstance(routed, _NextNode)
    assert isinstance(routed.config, _NextNodeConfig)
    assert ctx.state.workflow_summary == ["[AI Routing]: _TestNode -> _NextNode | ok"]
    assert ctx.state.node_config_history == [
        {
            "from_node": "_TestNode",
            "next_node_name": "_NextNode",
            "reasoning": "ok",
            "confidence": 0.7,
            "config": {},
        }
    ]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_route_structured_builds_router_agent_from_class_settings_and_passes_output_type_to_run(
    monkeypatch,
):
    recorded: dict[str, Any] = {}

    class _Agent:
        async def run(self, prompt, *, output_type=None, **kwargs):
            recorded["prompt"] = prompt
            recorded["run_output_type"] = output_type
            return SimpleNamespace(
                output=_next_node_decision(reasoning="ok", confidence=1.0)
            )

    def _build_router_agent(**kwargs):
        recorded["build_kwargs"] = kwargs
        return _Agent()

    monkeypatch.setattr(
        "grafico.abstraction.graph.build_router_agent", _build_router_agent
    )

    node = _TestNode()
    routed = await node.route_structured(ctx=_ctx())

    assert isinstance(routed, _NextNode)
    assert isinstance(routed.config, _NextNodeConfig)
    assert recorded["build_kwargs"] == {
        "model": _TestNode.routing_model,
        "instructions": _TestNode.routing_system_prompt,
    }
    assert recorded["run_output_type"] == _TestNode._routing_output_type()


@pytest.mark.asyncio
@pytest.mark.unit
async def test_route_structured_falls_back_to_default_target_when_selection_is_invalid(
    monkeypatch,
):
    class _Agent:
        async def run(self, prompt, *, output_type=None, **kwargs):
            return SimpleNamespace(
                output=GraficoNodeBaseConfig(
                    node_name="Missing",
                    reasoning="nope",
                    confidence=0.2,
                )
            )

    monkeypatch.setattr(
        "grafico.abstraction.graph.build_router_agent", lambda **_: _Agent()
    )

    node = _SingleTargetNode()
    routed = await node.route_structured(ctx=_ctx())

    assert isinstance(routed, _NextNode)
    assert isinstance(routed.config, _NextNodeConfig)
    assert routed.config.node_name == "_NextNode"
    assert node.config is None


@pytest.mark.asyncio
@pytest.mark.unit
async def test_route_structured_ends_on_invalid_selection_when_multiple_targets_exist(
    monkeypatch,
):
    class _Agent:
        async def run(self, prompt, *, output_type=None, **kwargs):
            return SimpleNamespace(
                output=GraficoNodeBaseConfig(
                    node_name="Missing",
                    reasoning="nope",
                    confidence=0.2,
                )
            )

    monkeypatch.setattr(
        "grafico.abstraction.graph.build_router_agent", lambda **_: _Agent()
    )

    ctx = _ctx()
    node = _TestNode()
    routed = await node.route_structured(ctx=ctx)

    assert isinstance(routed, End)
    assert routed.data is None
    assert ctx.state.workflow_summary == [
        "[AI Routing]: _TestNode -> End | Structured routing for _TestNode failed: "
        "Fallback to default due to unavailable target 'Missing'.; automatic fallback "
        "is disabled when multiple routing targets exist: End, _NextNode. Ending "
        "workflow instead."
    ]
    assert ctx.state.node_config_history == [
        {
            "from_node": "_TestNode",
            "next_node_name": "End",
            "reasoning": (
                "Structured routing for _TestNode failed: "
                "Fallback to default due to unavailable target 'Missing'.; automatic "
                "fallback is disabled when multiple routing targets exist: End, "
                "_NextNode. Ending workflow instead."
            ),
            "confidence": 0.0,
            "config": {},
        }
    ]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_route_structured_fallback_uses_default_target_config_model(
    monkeypatch,
):
    class _Agent:
        async def run(self, prompt, *, output_type=None, **kwargs):
            return SimpleNamespace(
                output=GraficoNodeBaseConfig(
                    node_name="Missing",
                    reasoning="nope",
                    confidence=0.2,
                )
            )

    monkeypatch.setattr(
        "grafico.abstraction.graph.build_router_agent", lambda **_: _Agent()
    )

    node = _ConfiguredDefaultNode()
    routed = await node.route_structured(ctx=_ctx())

    assert isinstance(routed, _ConfiguredNextNode)
    assert node.config is None
    assert isinstance(routed.config, _ConfiguredNextNodeConfig)
    assert routed.config.max_steps == 7


@pytest.mark.asyncio
@pytest.mark.unit
async def test_route_structured_fallback_raises_when_default_target_config_requires_extra_fields(
    monkeypatch,
):
    class _Agent:
        async def run(self, prompt, *, output_type=None, **kwargs):
            return SimpleNamespace(
                output=GraficoNodeBaseConfig(
                    node_name="Missing",
                    reasoning="nope",
                    confidence=0.2,
                )
            )

    monkeypatch.setattr(
        "grafico.abstraction.graph.build_router_agent", lambda **_: _Agent()
    )

    node = _RequiredConfigDefaultNode()

    with pytest.raises(
        GraficoNodeDefinitionError,
        match="Cannot build fallback config for structured-routing target",
    ):
        await node.route_structured(ctx=_ctx())


@pytest.mark.asyncio
@pytest.mark.unit
async def test_route_structured_uses_end_factory_on_hard_exit():
    @dataclass
    class _HardExitNode(_TestNode):
        structured_hard_exit_field = "exit_node"

    node = _HardExitNode()
    routed = await node.route_structured(ctx=_ctx(exit_node="_HardExitNode"))

    assert isinstance(routed, End)
    assert routed.data is None


@pytest.mark.asyncio
@pytest.mark.unit
async def test_route_structured_routes_when_hard_exit_not_set(monkeypatch):
    class _Agent:
        async def run(self, prompt, *, output_type=None, **kwargs):
            return SimpleNamespace(
                output=_next_node_decision(reasoning="ok", confidence=1.0)
            )

    @dataclass
    class _HardExitNode(_TestNode):
        structured_hard_exit_field = "exit_node"

    monkeypatch.setattr(
        "grafico.abstraction.graph.build_router_agent", lambda **_: _Agent()
    )

    node = _HardExitNode()
    routed = await node.route_structured(ctx=_ctx(exit_node=None))

    assert isinstance(routed, _NextNode)
    assert node.config is None
    assert isinstance(routed.config, _NextNodeConfig)
    assert routed.config.node_name == "_NextNode"
