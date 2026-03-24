from dataclasses import dataclass
from types import SimpleNamespace
from typing import Annotated, Any, Literal, Union

import pytest
from pydantic_graph import BaseNode, Edge, End

from grafico.abstraction.graph import (
    GraficoNodeBase,
    GraficoNodeDefinitionError,
)
from grafico.abstraction.graph_end import GraficoGraphEndBase
from grafico.abstraction.schema import EndConfig, GraficoNodeBaseConfig, GraficoState


class _NodeAConfig(GraficoNodeBaseConfig):
    node_name: Literal["_NodeA"] = "_NodeA"


class _NodeBConfig(GraficoNodeBaseConfig):
    node_name: Literal["_NodeB"] = "_NodeB"


@dataclass
class _NodeA(GraficoNodeBase[Any, Any, Any]):
    config: _NodeAConfig | None = None

    async def run(self, ctx) -> End[Any]:
        raise NotImplementedError


@dataclass
class _NodeB(GraficoNodeBase[Any, Any, Any]):
    config: _NodeBConfig | None = None

    async def run(self, ctx) -> End[Any]:
        raise NotImplementedError


@dataclass
class _ChoiceNode(GraficoNodeBase[Any, Any, Any]):
    def _routing_result_of_current_node(self, ctx) -> str:
        return "result"

    async def run(self, ctx) -> _NodeB | _NodeA | End[str]:
        raise NotImplementedError


@dataclass
class _SingleTargetChoiceNode(GraficoNodeBase[Any, Any, Any]):
    def _routing_result_of_current_node(self, ctx) -> str:
        return "result"

    async def run(self, ctx) -> _NodeB:
        raise NotImplementedError


@dataclass
class _SnapshotChoiceNode(_ChoiceNode):
    def _routing_state_snapshot(self, ctx) -> str:
        return "domain-specific context"


@dataclass
class _LabeledChoiceNode(GraficoNodeBase[Any, Any, Any]):
    async def run(self, ctx) -> Annotated[_NodeA, Edge(label="go_a")] | End[str]:
        raise NotImplementedError


@dataclass
class _GraphEndNode(GraficoGraphEndBase[Any, Any, str]):
    async def build_result(self, ctx) -> str:
        return "done"


@dataclass
class _GraphEndChoiceNode(GraficoNodeBase[Any, Any, Any]):
    async def run(self, ctx) -> _NodeA | _GraphEndNode:
        raise NotImplementedError


@dataclass
class _InvalidReturnChoiceNode(GraficoNodeBase[Any, Any, Any]):
    async def run(self, ctx) -> _NodeA | str | End[str]:
        raise NotImplementedError


@dataclass
class _NonGraficoNode(BaseNode[Any, Any, Any]):
    config: GraficoNodeBaseConfig | None = None

    async def run(self, ctx) -> End[Any]:
        raise NotImplementedError


@dataclass
class _NonGraficoReturnChoiceNode(GraficoNodeBase[Any, Any, Any]):
    async def run(self, ctx) -> _NonGraficoNode | End[str]:
        raise NotImplementedError


@dataclass
class _UnresolvableReturnChoiceNode(GraficoNodeBase[Any, Any, Any]):
    async def run(self, ctx) -> "MissingTarget" | End[str]:
        raise NotImplementedError


@dataclass
class _BareBaseNodeChoiceNode(GraficoNodeBase[Any, Any, Any]):
    async def run(self, ctx) -> BaseNode[Any, Any, Any] | End[str]:
        raise NotImplementedError


@dataclass
class _DuplicateLabelNode(GraficoNodeBase[Any, Any, Any]):
    config: GraficoNodeBaseConfig | None = None

    async def run(self, ctx) -> End[Any]:
        raise NotImplementedError


_DuplicateLabelNode.__name__ = "_NodeA"


@dataclass
class _DuplicateLabelChoiceNode(GraficoNodeBase[Any, Any, Any]):
    async def run(self, ctx) -> _NodeA | _DuplicateLabelNode | End[str]:
        raise NotImplementedError


class _ConfiguredNodeConfig(GraficoNodeBaseConfig):
    node_name: Literal["_ConfiguredNode"] = "_ConfiguredNode"
    extra: int = 7


class _AnotherConfiguredNodeConfig(GraficoNodeBaseConfig):
    node_name: Literal["_AnotherConfiguredNode"] = "_AnotherConfiguredNode"
    other: str = "x"


@dataclass
class _ConfiguredNode(GraficoNodeBase[Any, Any, Any]):
    config: _ConfiguredNodeConfig | None = None

    async def run(self, ctx) -> End[str]:
        raise NotImplementedError


@dataclass
class _ConfiguredNodeTypingUnion(GraficoNodeBase[Any, Any, Any]):
    config: Union[_ConfiguredNodeConfig, None] = None

    async def run(self, ctx) -> End[str]:
        raise NotImplementedError


@dataclass
class _ConfiguredNodeStringForwardRef(GraficoNodeBase[Any, Any, Any]):
    config: "_ConfiguredNodeConfig | None" = None

    async def run(self, ctx) -> End[str]:
        raise NotImplementedError


@dataclass
class _InvalidConfigTypeNode(GraficoNodeBase[Any, Any, Any]):
    config: str | None = None

    async def run(self, ctx) -> End[str]:
        raise NotImplementedError


@dataclass
class _InvalidConfigUnionNode(GraficoNodeBase[Any, Any, Any]):
    config: _ConfiguredNodeConfig | str | None = None

    async def run(self, ctx) -> End[str]:
        raise NotImplementedError


@dataclass
class _MultipleConfigModelsNode(GraficoNodeBase[Any, Any, Any]):
    config: _ConfiguredNodeConfig | _AnotherConfiguredNodeConfig | None = None

    async def run(self, ctx) -> End[str]:
        raise NotImplementedError


@dataclass
class _LegacyConfiguredNode(GraficoNodeBase[Any, Any, Any]):
    input_type = _ConfiguredNodeConfig

    async def run(self, ctx) -> End[str]:
        raise NotImplementedError


@dataclass
class _UnresolvableConfigHintNode(GraficoNodeBase[Any, Any, Any]):
    config: "MissingConfig | None" = None

    async def run(self, ctx) -> End[str]:
        raise NotImplementedError


@dataclass
class _ConfiguredNodeWithInvalidUnrelatedAnnotation(GraficoNodeBase[Any, Any, Any]):
    config: _ConfiguredNodeConfig | None = None
    unrelated_field: "MissingOtherAnnotation | None" = None

    async def run(self, ctx) -> End[str]:
        raise NotImplementedError


def _ctx():
    state = GraficoState(summarised_user_query="test message")
    state.mermaid_graph = ""
    return SimpleNamespace(
        state=state,
        deps=None,
    )


@pytest.mark.unit
def test_resolve_targets_from_run_type_hints_keeps_order():
    targets = _ChoiceNode._routing_target_map()
    assert list(targets.keys()) == ["_NodeB", "_NodeA", "End"]


@pytest.mark.unit
def test_resolve_targets_uses_node_name_from_annotated_return():
    targets = _LabeledChoiceNode._routing_target_map()
    assert list(targets.keys()) == ["_NodeA", "End"]
    assert targets["_NodeA"] is _NodeA


@pytest.mark.unit
def test_resolve_targets_normalizes_graph_end_base_to_end():
    targets = _GraphEndChoiceNode._routing_target_map()
    assert list(targets.keys()) == ["_NodeA", "End"]
    assert targets["End"] is _GraphEndNode


@pytest.mark.unit
def test_resolve_targets_raises_on_invalid_return_type_member():
    with pytest.raises(GraficoNodeDefinitionError, match="Invalid return type"):
        _InvalidReturnChoiceNode._routing_target_map()


@pytest.mark.unit
def test_resolve_targets_raises_on_non_grafico_node_return_type():
    with pytest.raises(
        GraficoNodeDefinitionError,
        match="Non-end routing targets must subclass `GraficoNodeBase`",
    ):
        _NonGraficoReturnChoiceNode._routing_target_map()


@pytest.mark.unit
def test_resolve_targets_raises_on_unresolvable_return_type_hints():
    with pytest.raises(
        GraficoNodeDefinitionError,
        match="Failed to resolve return type hints for structured-routing node",
    ):
        _UnresolvableReturnChoiceNode._routing_target_map()


@pytest.mark.unit
def test_resolve_targets_raises_on_plain_basenode_return_type():
    with pytest.raises(GraficoNodeDefinitionError, match="plain `BaseNode`"):
        _BareBaseNodeChoiceNode._routing_target_map()


@pytest.mark.unit
def test_resolve_targets_raises_on_duplicate_non_end_labels():
    with pytest.raises(
        GraficoNodeDefinitionError, match="Duplicate routing target label"
    ):
        _DuplicateLabelChoiceNode._routing_target_map()


@pytest.mark.unit
def test_target_config_model_prefers_config_field_annotation():
    resolved = _ChoiceNode._target_config_model(_ConfiguredNode)
    assert resolved is _ConfiguredNodeConfig


@pytest.mark.unit
def test_target_config_model_supports_string_forward_ref_annotation():
    resolved = _ChoiceNode._target_config_model(_ConfiguredNodeStringForwardRef)
    assert resolved is _ConfiguredNodeConfig


@pytest.mark.unit
def test_target_config_model_supports_typing_union_annotation():
    resolved = _ChoiceNode._target_config_model(_ConfiguredNodeTypingUnion)
    assert resolved is _ConfiguredNodeConfig


@pytest.mark.unit
def test_target_config_model_raises_on_invalid_config_annotation():
    with pytest.raises(GraficoNodeDefinitionError, match="Invalid `config` type hint"):
        _ChoiceNode._target_config_model(_InvalidConfigTypeNode)


@pytest.mark.unit
def test_target_config_model_raises_on_invalid_config_union_member():
    with pytest.raises(
        GraficoNodeDefinitionError,
        match="must declare exactly one `config` model",
    ):
        _ChoiceNode._target_config_model(_InvalidConfigUnionNode)


@pytest.mark.unit
def test_target_config_model_raises_on_multiple_config_models():
    with pytest.raises(
        GraficoNodeDefinitionError,
        match="must declare exactly one `config` model",
    ):
        _ChoiceNode._target_config_model(_MultipleConfigModelsNode)


@pytest.mark.unit
def test_target_config_model_naturally_exposes_invalid_unrelated_annotations():
    with pytest.raises(NameError, match="MissingOtherAnnotation"):
        _ChoiceNode._target_config_model(_ConfiguredNodeWithInvalidUnrelatedAnnotation)


@pytest.mark.unit
def test_target_config_model_naturally_exposes_unresolvable_type_hints():
    with pytest.raises(NameError, match="MissingConfig"):
        _ChoiceNode._target_config_model(_UnresolvableConfigHintNode)


@pytest.mark.unit
def test_target_config_model_does_not_use_legacy_input_type():
    resolved = _ChoiceNode._target_config_model(_LegacyConfiguredNode)
    assert resolved is GraficoNodeBaseConfig


@pytest.mark.unit
def test_target_config_model_uses_end_config_for_graph_end_base():
    resolved = _ChoiceNode._target_config_model(_GraphEndNode)
    assert resolved is EndConfig


@pytest.mark.asyncio
@pytest.mark.unit
async def test_structured_routing_prompt_includes_domain_snapshot_and_full_working_memory(
    monkeypatch,
):
    captured: dict[str, str] = {}

    class _Agent:
        async def run(self, prompt, *, output_type=None, **kwargs):
            captured["prompt"] = prompt
            return SimpleNamespace(
                output=GraficoNodeBaseConfig(
                    node_name="End",
                    reasoning="finished",
                    confidence=0.9,
                )
            )

    monkeypatch.setattr(
        "grafico.abstraction.graph.build_router_agent", lambda **_: _Agent()
    )

    node = _SnapshotChoiceNode()
    state = GraficoState(summarised_user_query="build a MOF")
    state.workflow_summary = ["step one", "step two", "step three"]
    ctx = SimpleNamespace(state=state, deps=None)

    routed = await node.route_structured(ctx=ctx)

    assert isinstance(routed, End)
    prompt = captured["prompt"]
    assert "Additional workflow state:\ndomain-specific context" in prompt
    assert "**Result from current node**:\nresult" in prompt
    assert "- step one" in prompt
    assert "- step two" in prompt
    assert "- step three" not in prompt


@pytest.mark.asyncio
@pytest.mark.unit
async def test_structured_routing_prompt_uses_empty_placeholder_when_working_memory_is_empty(
    monkeypatch,
):
    captured: dict[str, str] = {}

    class _Agent:
        async def run(self, prompt, *, output_type=None, **kwargs):
            captured["prompt"] = prompt
            return SimpleNamespace(
                output=GraficoNodeBaseConfig(
                    node_name="End",
                    reasoning="finished",
                    confidence=0.9,
                )
            )

    monkeypatch.setattr(
        "grafico.abstraction.graph.build_router_agent", lambda **_: _Agent()
    )

    node = _ChoiceNode()
    state = GraficoState(summarised_user_query="build a MOF")
    ctx = SimpleNamespace(state=state, deps=None)

    routed = await node.route_structured(ctx=ctx)

    assert isinstance(routed, End)
    assert "**Working memory summary**:\n(Empty)" in captured["prompt"]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_structured_routing_fallbacks_to_first_target_on_router_error(
    monkeypatch,
):
    class _FailingAgent:
        async def run(self, prompt, *, output_type=None, **kwargs):
            raise RuntimeError("router down")

    monkeypatch.setattr(
        "grafico.abstraction.graph.build_router_agent", lambda **_: _FailingAgent()
    )

    node = _SingleTargetChoiceNode()
    routed = await node.route_structured(ctx=_ctx())
    assert isinstance(routed, _NodeB)
    assert node.config is None
    assert routed.config is not None
    assert routed.config.node_name == "_NodeB"


@pytest.mark.asyncio
@pytest.mark.unit
async def test_structured_routing_ends_on_router_error_when_multiple_targets_exist(
    monkeypatch,
):
    class _FailingAgent:
        async def run(self, prompt, *, output_type=None, **kwargs):
            raise RuntimeError("router down")

    monkeypatch.setattr(
        "grafico.abstraction.graph.build_router_agent", lambda **_: _FailingAgent()
    )

    ctx = _ctx()
    node = _ChoiceNode()
    routed = await node.route_structured(ctx=ctx)
    assert isinstance(routed, End)
    assert routed.data is None
    assert ctx.state.workflow_summary == [
        "[AI Routing]: _ChoiceNode -> End | Structured routing for _ChoiceNode failed: "
        "Fallback to default due to routing failure: router down; automatic fallback "
        "is disabled when multiple routing targets exist: _NodeB, _NodeA, End. "
        "Ending workflow instead."
    ]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_structured_routing_can_choose_end(monkeypatch):
    class _Agent:
        async def run(self, prompt, *, output_type=None, **kwargs):
            return SimpleNamespace(
                output=GraficoNodeBaseConfig(
                    node_name="End",
                    reasoning="finished",
                    confidence=0.9,
                )
            )

    monkeypatch.setattr(
        "grafico.abstraction.graph.build_router_agent", lambda **_: _Agent()
    )

    node = _ChoiceNode()
    routed = await node.route_structured(ctx=_ctx())
    assert isinstance(routed, End)
    assert routed.data is None


@pytest.mark.asyncio
@pytest.mark.unit
async def test_structured_routing_falls_back_to_first_target_on_invalid_selection(
    monkeypatch,
):
    class _Agent:
        async def run(self, prompt, *, output_type=None, **kwargs):
            return SimpleNamespace(
                output=GraficoNodeBaseConfig(
                    node_name="Missing",
                    reasoning="not available",
                    confidence=0.3,
                )
            )

    monkeypatch.setattr(
        "grafico.abstraction.graph.build_router_agent", lambda **_: _Agent()
    )

    node = _SingleTargetChoiceNode()
    routed = await node.route_structured(ctx=_ctx())
    assert isinstance(routed, _NodeB)
    assert node.config is None
    assert routed.config is not None
    assert routed.config.node_name == "_NodeB"


@pytest.mark.asyncio
@pytest.mark.unit
async def test_structured_routing_ends_on_invalid_selection_when_multiple_targets_exist(
    monkeypatch,
):
    class _Agent:
        async def run(self, prompt, *, output_type=None, **kwargs):
            return SimpleNamespace(
                output=GraficoNodeBaseConfig(
                    node_name="Missing",
                    reasoning="not available",
                    confidence=0.3,
                )
            )

    monkeypatch.setattr(
        "grafico.abstraction.graph.build_router_agent", lambda **_: _Agent()
    )

    ctx = _ctx()
    node = _ChoiceNode()
    routed = await node.route_structured(ctx=ctx)
    assert isinstance(routed, End)
    assert routed.data is None
    assert ctx.state.workflow_summary == [
        "[AI Routing]: _ChoiceNode -> End | Structured routing for _ChoiceNode failed: "
        "Fallback to default due to unavailable target 'Missing'.; automatic fallback "
        "is disabled when multiple routing targets exist: _NodeB, _NodeA, End. "
        "Ending workflow instead."
    ]


@pytest.mark.unit
def test_resolve_targets_loses_annotated_label_without_include_extras(monkeypatch):
    from grafico.abstraction import graph as graph_module

    original_get_type_hints = graph_module.get_type_hints

    def _get_type_hints_without_extras(*args, **kwargs):
        kwargs["include_extras"] = False
        return original_get_type_hints(*args, **kwargs)

    monkeypatch.setattr(
        graph_module,
        "get_type_hints",
        _get_type_hints_without_extras,
    )

    @dataclass
    class _LabeledChoiceNodeNoExtras(GraficoNodeBase[Any, Any, Any]):
        async def run(self, ctx) -> Annotated[_NodeA, Edge(label="go_a")] | End[str]:
            raise NotImplementedError

    targets = _LabeledChoiceNodeNoExtras._routing_target_map()
    assert "go_a" not in targets
    assert list(targets.keys()) == ["_NodeA", "End"]
