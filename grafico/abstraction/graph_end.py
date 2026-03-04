from __future__ import annotations

from dataclasses import dataclass
from typing import Generic

import logfire
from pydantic_graph import BaseNode, End, GraphRunContext
from typing_extensions import TypeVar


StateT = TypeVar("StateT")
DepsT = TypeVar("DepsT")
ResultT = TypeVar("ResultT")


@dataclass
class GraficoGraphEndBase(
    Generic[StateT, DepsT, ResultT], BaseNode[StateT, DepsT, ResultT]
):
    """Reusable graph-end template: build result, optionally push to KG, then return End."""

    def should_update_graph(self, ctx: GraphRunContext[StateT, DepsT]) -> bool:
        return bool(getattr(ctx.state, "update_graph", False))

    def require_deps_for_push(self) -> bool:
        return True

    async def build_result(self, ctx: GraphRunContext[StateT, DepsT]) -> ResultT:
        raise NotImplementedError

    async def before_build_result(self, ctx: GraphRunContext[StateT, DepsT]) -> None:
        return None

    async def after_build_result(
        self, ctx: GraphRunContext[StateT, DepsT], result: ResultT
    ) -> None:
        return None

    async def before_push_result(
        self, ctx: GraphRunContext[StateT, DepsT], result: ResultT
    ) -> None:
        return None

    async def push_result_to_kg(
        self,
        ctx: GraphRunContext[StateT, DepsT],
        result: ResultT,
    ) -> None:
        return None

    async def after_push_result(
        self, ctx: GraphRunContext[StateT, DepsT], result: ResultT
    ) -> None:
        return None

    async def run(self, ctx: GraphRunContext[StateT, DepsT]) -> End[ResultT]:
        node_name = self.__class__.__name__
        logfire.info("[graph_end] {node} start", node=node_name)
        await self.before_build_result(ctx)
        result = await self.build_result(ctx)
        await self.after_build_result(ctx, result)

        if self.should_update_graph(ctx):
            logfire.info("[graph_end] {node} push_to_kg enabled", node=node_name)
            if ctx.deps is None and self.require_deps_for_push():
                raise RuntimeError("No GraficoDeps available to push to KG.")
            await self.before_push_result(ctx, result)
            await self.push_result_to_kg(ctx, result)
            await self.after_push_result(ctx, result)
        else:
            logfire.info("[graph_end] {node} push_to_kg skipped", node=node_name)

        logfire.info("[graph_end] {node} complete", node=node_name)
        return End(result)
