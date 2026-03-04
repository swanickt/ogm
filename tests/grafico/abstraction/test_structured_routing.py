from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic_graph import BaseNode, End

from grafico.abstraction.graph import GraficoNodeBase
from grafico.abstraction.schema import GraficoNodeBaseConfig


@dataclass
class _NodeA(BaseNode[Any, Any, Any]):
    async def run(self, ctx):
        raise NotImplementedError


@dataclass
class _NodeB(BaseNode[Any, Any, Any]):
    async def run(self, ctx):
        raise NotImplementedError


@dataclass
class _ChoiceNode(GraficoNodeBase[Any, Any, Any]):
    async def run(self, ctx) -> _NodeB | _NodeA | End[str]:
        raise NotImplementedError


def _ctx():
    return SimpleNamespace(
        state=SimpleNamespace(
            message="test message",
            get_working_memory_summary=lambda: "(Empty)",
            mermaid_graph="",
        ),
        deps=None,
    )


@pytest.mark.unit
def test_resolve_targets_from_run_type_hints_keeps_order():
    targets = _ChoiceNode._routing_target_map()
    assert list(targets.keys()) == ["_NodeB", "_NodeA", "End"]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_structured_routing_fallbacks_to_first_target_on_router_error(
    monkeypatch,
):
    class _FailingAgent:
        async def run(self, prompt, deps):
            raise RuntimeError("router down")

    monkeypatch.setattr(
        _ChoiceNode, "_get_or_create_routing_agent", lambda: _FailingAgent()
    )

    node = _ChoiceNode()
    routed = await node.route_next_via_structured_output(
        ctx=_ctx(),
        result_of_current_node="result",
        end_value="done",
    )
    assert isinstance(routed, _NodeB)
    assert node.routed_input is not None
    assert node.routed_input.node_name == "_NodeB"


@pytest.mark.asyncio
@pytest.mark.unit
async def test_structured_routing_can_choose_end(monkeypatch):
    class _Agent:
        async def run(self, prompt, deps):
            return SimpleNamespace(
                output=GraficoNodeBaseConfig(
                    node_name="End",
                    reasoning="finished",
                    confidence=0.9,
                )
            )

    monkeypatch.setattr(_ChoiceNode, "_get_or_create_routing_agent", lambda: _Agent())

    node = _ChoiceNode()
    routed = await node.route_next_via_structured_output(
        ctx=_ctx(),
        result_of_current_node="result",
        end_value="done",
    )
    assert isinstance(routed, End)
    assert routed.data == "done"


@pytest.mark.asyncio
@pytest.mark.unit
async def test_route_next_auto_uses_type_hints_and_first_target_as_default(monkeypatch):
    captured = {}

    async def _fake_route_with_dynamic_config(**kwargs):
        captured.update(kwargs)
        return "ok"

    monkeypatch.setattr(
        "grafico.abstraction.graph.route_with_dynamic_config",
        _fake_route_with_dynamic_config,
    )

    node = _ChoiceNode()
    routed = await node.route_next_auto(
        ctx=_ctx(),
        dynamic_router=lambda *_args, **_kwargs: None,  # never called in this test
    )
    assert routed == "ok"
    assert list(captured["available_node_classes"].keys()) == [
        "_NodeB",
        "_NodeA",
        "End",
    ]
    assert captured["default_node"] == "_NodeB"
