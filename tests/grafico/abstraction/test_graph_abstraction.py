from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic_graph import End

from grafico.abstraction.graph import GraficoNodeBase


@dataclass
class _TestNode(GraficoNodeBase[Any, Any, Any]):
    async def run(self, ctx) -> End[Any] | "_NextNode":
        raise NotImplementedError


@dataclass
class _NextNode(GraficoNodeBase[Any, Any, Any]):
    async def run(self, ctx) -> End[Any]:
        raise NotImplementedError


@pytest.mark.asyncio
@pytest.mark.unit
async def test_route_next_auto_delegates_to_router_helper(monkeypatch):
    captured: dict[str, Any] = {}
    expected_result = object()

    async def fake_route_with_dynamic_config(**kwargs):
        captured.update(kwargs)
        return expected_result

    monkeypatch.setattr(
        "grafico.abstraction.graph.route_with_dynamic_config",
        fake_route_with_dynamic_config,
    )

    ctx = SimpleNamespace()
    node = _TestNode()

    async def dynamic_router(_ctx, _current_node, _available_nodes):
        raise AssertionError("Should not be called directly in this unit test")

    routed = await node.route_next_auto(
        ctx=ctx,
        dynamic_router=dynamic_router,
        default_node="_NextNode",
        end_node="End",
        config_arg_name="config",
    )

    assert routed is expected_result
    assert captured["ctx"] is ctx
    assert captured["current_node"] == "_TestNode"
    assert set(captured["available_node_classes"].keys()) == {"_NextNode", "End"}
    assert captured["dynamic_router"] is dynamic_router
    assert captured["default_node"] == "_NextNode"
    assert captured["end_node"] == "End"
    assert captured["config_arg_name"] == "config"


@pytest.mark.asyncio
@pytest.mark.unit
async def test_route_or_end_uses_end_factory_on_hard_exit():
    ctx = SimpleNamespace(state=SimpleNamespace(exit_node="_TestNode"))
    node = _TestNode()
    sentinel = object()

    routed = await node.route_or_end(
        ctx=ctx,
        dynamic_router=lambda *_args, **_kwargs: None,
        end_factory=lambda: sentinel,
    )

    assert routed is sentinel


@pytest.mark.asyncio
@pytest.mark.unit
async def test_route_or_end_routes_when_hard_exit_not_set(monkeypatch):
    captured: dict[str, Any] = {}
    expected_result = object()

    async def fake_route_with_dynamic_config(**kwargs):
        captured.update(kwargs)
        return expected_result

    monkeypatch.setattr(
        "grafico.abstraction.graph.route_with_dynamic_config",
        fake_route_with_dynamic_config,
    )

    ctx = SimpleNamespace(state=SimpleNamespace(exit_node=None))
    node = _TestNode()

    async def dynamic_router(_ctx, _current_node, _available_nodes):
        raise AssertionError("Should not be called directly in this unit test")

    routed = await node.route_or_end(
        ctx=ctx,
        dynamic_router=dynamic_router,
        end_factory=lambda: object(),
        default_node="_NextNode",
    )

    assert routed is expected_result
    assert captured["current_node"] == "_TestNode"
    assert set(captured["available_node_classes"].keys()) == {"_NextNode", "End"}
