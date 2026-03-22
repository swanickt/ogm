from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic_graph import End

from grafico.abstraction.graph_end import GraficoGraphEndBase


@dataclass
class _EndNode(GraficoGraphEndBase[Any, Any, str]):
    result: str = "ok"
    pushed: bool = False

    async def build_result(self, ctx):
        return self.result

    async def push_result_to_kg(self, ctx, result):
        self.pushed = True


@dataclass
class _HookedEndNode(GraficoGraphEndBase[Any, Any, str]):
    events: list[str]

    async def before_build_result(self, ctx):
        self.events.append("before_build")

    async def build_result(self, ctx):
        self.events.append("build")
        return "ok"

    async def after_build_result(self, ctx, result):
        self.events.append(f"after_build:{result}")

    async def before_push_result(self, ctx, result):
        self.events.append(f"before_push:{result}")

    async def push_result_to_kg(self, ctx, result):
        self.events.append(f"push:{result}")

    async def after_push_result(self, ctx, result):
        self.events.append(f"after_push:{result}")


@pytest.mark.asyncio
@pytest.mark.unit
async def test_graph_end_base_builds_result_without_push():
    node = _EndNode(result="done")
    ctx = SimpleNamespace(state=SimpleNamespace(update_graph=False), deps=None)
    out = await node.run(ctx)
    assert isinstance(out, End)
    assert out.data == "done"
    assert node.pushed is False


@pytest.mark.asyncio
@pytest.mark.unit
async def test_graph_end_base_pushes_when_enabled_and_deps_present():
    node = _EndNode(result="done")
    ctx = SimpleNamespace(state=SimpleNamespace(update_graph=True), deps=object())
    out = await node.run(ctx)
    assert isinstance(out, End)
    assert out.data == "done"
    assert node.pushed is True


@pytest.mark.asyncio
@pytest.mark.unit
async def test_graph_end_base_raises_without_deps_by_default():
    node = _EndNode(result="done")
    ctx = SimpleNamespace(state=SimpleNamespace(update_graph=True), deps=None)
    with pytest.raises(RuntimeError, match="GraficoDeps"):
        await node.run(ctx)


@pytest.mark.asyncio
@pytest.mark.unit
async def test_graph_end_base_hooks_run_in_expected_order():
    events: list[str] = []
    node = _HookedEndNode(events=events)
    ctx = SimpleNamespace(state=SimpleNamespace(update_graph=True), deps=object())
    out = await node.run(ctx)
    assert isinstance(out, End)
    assert out.data == "ok"
    assert events == [
        "before_build",
        "build",
        "after_build:ok",
        "before_push:ok",
        "push:ok",
        "after_push:ok",
    ]
