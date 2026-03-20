from __future__ import annotations

import inspect
from typing import ClassVar

import pytest
from pydantic import PrivateAttr, TypeAdapter, ValidationError, computed_field
from pydantic.errors import PydanticUndefinedAnnotation
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS

import grafico.akg.ogm.utils as ogm_utils
import grafico.akg.ogm.core as ogm_core
from grafico.akg.ogm import (
    BaseOntology,
    DatatypeProperty,
    GraphBaseModel,
    KnowledgeGraph,
    ObjectProperty,
    TransitiveProperty,
)
from grafico.akg.ogm.field_spec import ResolvedFieldSpec


class Stage43b2CoreOntology(BaseOntology):
    base_url: ClassVar[str] = "https://example.org/"
    namespace: ClassVar[str] = "stage43b2_core"


Stage43b2ChildProp = ObjectProperty.create_from_base(
    "Stage43b2ChildProp",
    Stage43b2CoreOntology,
)
Stage43b2TransitiveLinkProp = TransitiveProperty.create_from_base(
    "Stage43b2TransitiveLinkProp",
    Stage43b2CoreOntology,
)


@Stage43b2CoreOntology.irirefs(child=Stage43b2ChildProp)
class Stage43b2CoreNode(GraphBaseModel):
    child: "Stage43b2CoreNode | None" = None


@Stage43b2CoreOntology.irirefs(children=Stage43b2ChildProp)
class Stage43b2CoreHolder(GraphBaseModel):
    children: list[Stage43b2CoreNode] = []


@Stage43b2CoreOntology.irirefs(links=Stage43b2TransitiveLinkProp)
class Stage43b2TransitiveNode(GraphBaseModel):
    links: set["Stage43b2TransitiveNode"] = set()


Stage43b2UnionProp = DatatypeProperty.create_from_base(
    "Stage43b2UnionProp",
    Stage43b2CoreOntology,
)

Stage43b2TagsProp = DatatypeProperty.create_from_base(
    "Stage43b2TagsProp",
    Stage43b2CoreOntology,
)
Stage43b2ComputedStatusProp = DatatypeProperty.create_from_base(
    "Stage43b2ComputedStatusProp",
    Stage43b2CoreOntology,
)
Stage43b2TupleProp = DatatypeProperty.create_from_base(
    "Stage43b2TupleProp",
    Stage43b2CoreOntology,
)
Stage43b2OverrideProp = ObjectProperty.create_from_base(
    "Stage43b2OverrideProp",
    Stage43b2CoreOntology,
)
Stage43b2DataOverrideProp = DatatypeProperty.create_from_base(
    "Stage43b2DataOverrideProp",
    Stage43b2CoreOntology,
)


@Stage43b2CoreOntology.irirefs(value=Stage43b2UnionProp)
class Stage43b2UnionModel(GraphBaseModel):
    value: str | int | bool


@Stage43b2CoreOntology.irirefs(tags=Stage43b2TagsProp)
class Stage43b2DataHolder(GraphBaseModel):
    tags: set[str] = set()


@Stage43b2CoreOntology.irirefs(status=Stage43b2ComputedStatusProp)
class Stage43b2ComputedSetterBoom(GraphBaseModel):
    _status: str = PrivateAttr(default="pending")

    @computed_field(return_type=str)
    @property
    def status(self) -> str:
        return self._status

    @status.setter
    def status(self, _value: str) -> None:
        raise RuntimeError("boom")


@Stage43b2CoreOntology.irirefs(status=Stage43b2ComputedStatusProp)
class Stage43b2ComputedSetterAttributeBoom(GraphBaseModel):
    _status: str = PrivateAttr(default="pending")

    @computed_field(return_type=str)
    @property
    def status(self) -> str:
        return self._status

    @status.setter
    def status(self, _value: str) -> None:
        raise AttributeError("boom")


@Stage43b2CoreOntology.irirefs(coords=Stage43b2TupleProp)
class Stage43b2TupleHolder(GraphBaseModel):
    coords: tuple[int, int] = (1, 2)


@Stage43b2CoreOntology.irirefs()
class Stage43b2RdfsOnlyModel(GraphBaseModel):
    pass


class _AmbiguousTruthiness:
    def __bool__(self) -> bool:
        raise ValueError("ambiguous truthiness")


class _BrokenTerm:
    def toPython(self) -> object:
        raise ValueError("boom")


@Stage43b2CoreOntology.irirefs()
class Stage43b2OverrideParentTarget(GraphBaseModel):
    pass


@Stage43b2CoreOntology.irirefs()
class Stage43b2OverrideChildTarget(GraphBaseModel):
    pass


@Stage43b2CoreOntology.irirefs(value=Stage43b2OverrideProp)
class Stage43b2OverrideParent(GraphBaseModel):
    value: Stage43b2OverrideParentTarget | None = None


@Stage43b2CoreOntology.irirefs(value=Stage43b2OverrideProp)
class Stage43b2OverrideChild(Stage43b2OverrideParent):
    value: Stage43b2OverrideChildTarget | None = None


@Stage43b2CoreOntology.irirefs(value=Stage43b2DataOverrideProp)
class Stage43b2DataOverrideParent(GraphBaseModel):
    value: str | None = None


@Stage43b2CoreOntology.irirefs(value=Stage43b2DataOverrideProp)
class Stage43b2DataOverrideChild(Stage43b2DataOverrideParent):
    value: int | float | None = None


def _object_field_spec_for_test(
    *, type_adapter, is_container=False, container_origin=None
):
    resolved_container_origin = container_origin
    if resolved_container_origin is None and is_container:
        resolved_container_origin = list

    return ResolvedFieldSpec(
        field_name="children",
        property_iri="https://example.org/stage43b2_core/children",
        property_kind="object",
        property_cls=Stage43b2ChildProp,
        object_target_classes=(Stage43b2CoreNode,),
        ndarray_validation_targets=(),
        is_computed=False,
        is_optional=False,
        container_origin=resolved_container_origin,
        tuple_element_type=None,
        resolved_value_type=Stage43b2CoreNode,
        cardinality_min=0,
        cardinality_max=float("inf"),
        constraint_metadata=(),
        data_range_datatype_iris=(),
        codec_kind="object",
        type_adapter=type_adapter,
    )


def _ndarray_field_spec_for_test():
    return ResolvedFieldSpec(
        field_name="array",
        property_iri="https://example.org/stage43b2_core/array",
        property_kind="data",
        property_cls=None,
        object_target_classes=(),
        ndarray_validation_targets=("cached-target",),
        is_computed=False,
        is_optional=False,
        container_origin=None,
        tuple_element_type=None,
        resolved_value_type=object,
        cardinality_min=0,
        cardinality_max=1,
        constraint_metadata=(),
        data_range_datatype_iris=(),
        codec_kind="ndarray",
        type_adapter=None,
    )


def test_stage43b2_materialize_graph_object_recursion_does_not_use_to_set(
    monkeypatch,
):
    def _raise_on_to_set(_value):
        raise AssertionError(
            "_materialize_graph should normalize object fields locally"
        )

    monkeypatch.setattr(ogm_utils, "to_set", _raise_on_to_set)

    child = Stage43b2CoreNode()
    parent = Stage43b2CoreNode(child=child)

    g = parent._materialize_graph(recursive_depth=1)

    assert (
        URIRef(parent.instance_iri),
        URIRef(Stage43b2ChildProp.predicate_iri),
        URIRef(child.instance_iri),
    ) in g
    assert (
        URIRef(child.instance_iri),
        RDF.type,
        URIRef(Stage43b2CoreNode.rdf_type),
    ) in g


def test_stage43b2_update_according_to_fetch_object_fields_do_not_use_to_set(
    monkeypatch,
):
    child = Stage43b2CoreNode()
    holder = Stage43b2CoreHolder(children=[child])
    holder._latest_cache_graph = holder._materialize_graph(0)

    def _raise_on_to_set(_value):
        raise AssertionError(
            "_update_according_to_fetch should normalize object fields locally"
        )

    monkeypatch.setattr(ogm_utils, "to_set", _raise_on_to_set)

    holder._update_according_to_fetch(
        {"children": [child]},
        flag_connect_object=False,
        force_overwrite_local=False,
    )

    assert [obj.instance_iri for obj in holder.children] == [child.instance_iri]


def test_stage43b2_update_according_to_fetch_data_fields_do_not_use_to_set():
    source = inspect.getsource(GraphBaseModel._update_according_to_fetch)
    assert "ogm_utils.to_set(" not in source

    holder = Stage43b2DataHolder(tags={"cached"})
    holder._latest_cache_graph = holder._materialize_graph(0)

    holder._update_according_to_fetch(
        {"tags": {"remote"}},
        flag_connect_object=False,
        force_overwrite_local=False,
    )

    assert holder.tags == {"remote"}


def test_stage43b2_iter_object_property_values_surface_ambiguous_truthiness():
    value = _AmbiguousTruthiness()

    with pytest.raises(ValueError, match="ambiguous truthiness"):
        ogm_core._iter_object_property_values(value)


def test_stage43b2_iter_data_property_values_surface_ambiguous_truthiness():
    value = _AmbiguousTruthiness()

    with pytest.raises(ValueError, match="ambiguous truthiness"):
        ogm_core._iter_data_property_values(value)


def test_stage43b2_field_values_equal_surfaces_ndarray_comparison_failures(
    monkeypatch,
):
    def wrapped(_left, _right):
        raise ValueError("boom")

    monkeypatch.setattr(ogm_core.np, "array_equal", wrapped)

    with pytest.raises(ValueError, match="boom"):
        ogm_core._field_values_equal(
            object(),
            object(),
            spec=_ndarray_field_spec_for_test(),
        )


def test_stage43b2_shape_object_property_value_surfaces_validation_errors():
    spec = _object_field_spec_for_test(
        type_adapter=TypeAdapter(tuple[int, int]),
        is_container=True,
        container_origin=tuple,
    )

    with pytest.raises(ValidationError):
        GraphBaseModel._shape_object_property_value(spec, [1])


def test_stage43b2_shape_object_property_value_propagates_non_validation_errors():
    class _BoomAdapter:
        def validate_python(self, _candidate):
            raise RuntimeError("boom")

    spec = _object_field_spec_for_test(type_adapter=_BoomAdapter())

    with pytest.raises(RuntimeError, match="boom"):
        GraphBaseModel._shape_object_property_value(spec, [Stage43b2CoreNode()])


def test_stage43b2_field_type_override_export_propagates_child_readiness_errors(
    monkeypatch,
):
    def wrapped(cls):
        raise PydanticUndefinedAnnotation("MissingType", "boom")

    monkeypatch.setattr(
        Stage43b2OverrideChild,
        "_ensure_model_ready",
        classmethod(wrapped),
    )

    with pytest.raises(PydanticUndefinedAnnotation, match="boom"):
        Stage43b2OverrideChild._export_field_type_overrides_to_owl(Graph())


def test_stage43b2_field_type_override_export_propagates_current_spec_errors(
    monkeypatch,
):
    original = Stage43b2OverrideChild.get_field_spec.__func__

    def wrapped(cls, field_name: str):
        if field_name == "value":
            raise ValueError("boom")
        return original(cls, field_name)

    monkeypatch.setattr(
        Stage43b2OverrideChild,
        "get_field_spec",
        classmethod(wrapped),
    )

    with pytest.raises(ValueError, match="boom"):
        Stage43b2OverrideChild._export_field_type_overrides_to_owl(Graph())


def test_stage43b2_field_type_override_export_propagates_parent_spec_errors(
    monkeypatch,
):
    original = Stage43b2OverrideParent.get_field_spec.__func__

    def wrapped(cls, field_name: str):
        if field_name == "value":
            raise ValueError("boom")
        return original(cls, field_name)

    monkeypatch.setattr(
        Stage43b2OverrideParent,
        "get_field_spec",
        classmethod(wrapped),
    )

    with pytest.raises(ValueError, match="boom"):
        Stage43b2OverrideChild._export_field_type_overrides_to_owl(Graph())


def test_stage43b2_field_type_override_export_propagates_range_minimization_type_errors(
    monkeypatch,
):
    monkeypatch.setattr(
        ogm_core.KnowledgeGraph,
        "_construct_property_domain_range_lookup",
        classmethod(
            lambda cls: {
                Stage43b2OverrideProp.predicate_iri: {
                    "rdfs_range": {
                        Stage43b2OverrideChildTarget.rdf_type,
                        "https://example.org/stage43b2_core/not-a-class",
                    }
                }
            }
        ),
    )
    monkeypatch.setattr(
        ogm_core.KnowledgeGraph,
        "class_lookup",
        {
            Stage43b2OverrideChildTarget.rdf_type: Stage43b2OverrideChildTarget,
            "https://example.org/stage43b2_core/not-a-class": object(),
        },
    )

    with pytest.raises(TypeError):
        Stage43b2OverrideChild._export_field_type_overrides_to_owl(Graph())


def test_stage43b2_datatype_field_override_export_uses_spec_datatype_union(
    monkeypatch,
):
    calls = []
    original = ogm_utils.build_owl_union_node

    def wrapped(g, items, *, is_datatype=False):
        calls.append((tuple(items), is_datatype))
        return original(g, items, is_datatype=is_datatype)

    monkeypatch.setattr(ogm_utils, "build_owl_union_node", wrapped)

    g = Stage43b2DataOverrideChild._export_field_type_overrides_to_owl(Graph())
    restriction = g.value(
        URIRef(Stage43b2DataOverrideChild.rdf_type),
        RDFS.subClassOf,
    )
    target_node = g.value(restriction, OWL.allValuesFrom)
    expected_datatypes = {
        URIRef(iri)
        for iri in Stage43b2DataOverrideChild.get_field_spec(
            "value"
        ).data_range_datatype_iris
    }

    assert len(calls) == 1
    assert calls[0][1] is True
    assert set(calls[0][0]) == expected_datatypes
    assert target_node is not None


def test_stage43b2_field_type_override_export_stays_spec_driven():
    source = inspect.getsource(GraphBaseModel._export_field_type_overrides_to_owl)

    assert "__irirefs__" not in source
    assert "model_fields" not in source
    assert "resolved_value_type" not in source
    assert "cast_python_to_xsd" not in source


def test_stage43b2_domain_range_lookup_preserves_readiness_error_types(
    monkeypatch,
):
    monkeypatch.setattr(
        ogm_core.KnowledgeGraph,
        "class_lookup",
        {Stage43b2CoreNode.rdf_type: Stage43b2CoreNode},
    )

    def wrapped(cls):
        raise PydanticUndefinedAnnotation("MissingType", "boom")

    monkeypatch.setattr(Stage43b2CoreNode, "_ensure_model_ready", classmethod(wrapped))

    with pytest.raises(PydanticUndefinedAnnotation, match="boom"):
        KnowledgeGraph._construct_property_domain_range_lookup()


def test_stage43b2_export_paths_do_not_unpack_spec_annotations():
    lookup_source = inspect.getsource(
        KnowledgeGraph._construct_property_domain_range_lookup
    )
    export_source = inspect.getsource(GraphBaseModel._export_to_owl)

    assert "union_member_annotations" not in lookup_source
    assert "_unwrap_container_element_type" not in lookup_source
    assert "process_literal_annotation" not in lookup_source
    assert "union_member_annotations" not in export_source


def test_stage43b2_create_cache_propagates_materialize_graph_failures(monkeypatch):
    node = Stage43b2CoreNode()

    def wrapped(self, recursive_depth=0, traversed_iris=None):
        raise ValueError("boom")

    monkeypatch.setattr(Stage43b2CoreNode, "_materialize_graph", wrapped)

    with pytest.raises(ValueError, match="boom"):
        node._create_cache()


def test_stage43b2_collect_diff_surfaces_graph_diff_failure(monkeypatch):
    inst = Stage43b2UnionModel(value="cached")
    inst._latest_cache_graph = inst._materialize_graph(0)
    inst.value = "updated"

    def _boom(_cache_level, _now_level):
        raise ValueError("boom")

    monkeypatch.setattr(ogm_core, "graph_diff", _boom)

    with pytest.raises(ValueError, match="boom"):
        inst._collect_diff_to_graph(Graph(), Graph(), 0)


def test_stage43b2_collect_diff_blank_node_failures_stay_visible(monkeypatch):
    inst = Stage43b2TupleHolder(coords=(1, 2))
    inst._latest_cache_graph = inst._materialize_graph(0)

    def _boom(_cache_level, _now_level):
        raise ValueError("boom")

    monkeypatch.setattr(ogm_core, "graph_diff", _boom)

    with pytest.raises(ValueError, match="boom"):
        inst._collect_diff_to_graph(Graph(), Graph(), 0)


def test_stage43b2_recursive_diff_reads_cached_child_iris_via_graph_objects(
    monkeypatch,
):
    calls = []
    original = ogm_core.Graph.objects

    def wrapped(self, subject=None, predicate=None, unique=False):
        calls.append((subject, predicate, unique))
        yield from original(self, subject, predicate, unique)

    monkeypatch.setattr(ogm_core.Graph, "objects", wrapped)

    child = Stage43b2CoreNode()
    child._latest_cache_graph = child._materialize_graph(0)

    holder = Stage43b2CoreHolder(children=[child])
    holder._latest_cache_graph = holder._materialize_graph(0)
    holder.children = []

    g_to_remove, g_to_add = holder._collect_diff_to_graph(Graph(), Graph(), 1)

    assert (
        URIRef(holder.instance_iri),
        URIRef(Stage43b2ChildProp.predicate_iri),
        URIRef(child.instance_iri),
    ) in g_to_remove
    assert len(g_to_add) == 0
    assert any(
        subject == URIRef(holder.instance_iri)
        and predicate == URIRef(Stage43b2ChildProp.predicate_iri)
        for subject, predicate, _unique in calls
    )


def test_stage43b2_recursive_diff_accepts_bracketed_child_iri_strings():
    KnowledgeGraph.clear_object_lookup()

    child = Stage43b2CoreNode()
    child._latest_cache_graph = child._materialize_graph(0)

    holder = Stage43b2CoreHolder(children=[child])
    holder._latest_cache_graph = holder._materialize_graph(0)
    object.__setattr__(holder, "children", [f"<{child.instance_iri}>"])

    g_to_remove, g_to_add = holder._collect_diff_to_graph(Graph(), Graph(), 1)

    assert len(g_to_remove) == 0
    assert len(g_to_add) == 0


def test_stage43b2_recursive_diff_propagates_field_spec_errors(monkeypatch):
    child = Stage43b2CoreNode()
    child._latest_cache_graph = child._materialize_graph(0)

    holder = Stage43b2CoreHolder(children=[child])
    holder._latest_cache_graph = holder._materialize_graph(0)
    holder.children = []
    original = Stage43b2CoreHolder.get_field_spec.__func__

    def wrapped(cls, field_name: str):
        if field_name == "children":
            raise ValueError("boom")
        return original(cls, field_name)

    monkeypatch.setattr(
        Stage43b2CoreHolder,
        "get_field_spec",
        classmethod(wrapped),
    )

    with pytest.raises(ValueError, match="boom"):
        holder._collect_diff_to_graph(Graph(), Graph(), 1)


def test_stage43b2_all_triples_of_nodes_uses_triples_choices(monkeypatch):
    calls = []
    original = ogm_core.Graph.triples_choices

    def wrapped(self, triple, context=None):
        calls.append(triple)
        yield from original(self, triple, context)

    monkeypatch.setattr(ogm_core.Graph, "triples_choices", wrapped)

    child = Stage43b2CoreNode()
    parent = Stage43b2CoreNode(child=child)
    holder = Stage43b2CoreHolder(children=[child])

    g = KnowledgeGraph.all_triples_of_nodes([parent.instance_iri, child.instance_iri])

    expected_iris = {URIRef(parent.instance_iri), URIRef(child.instance_iri)}

    assert (
        URIRef(parent.instance_iri),
        URIRef(Stage43b2ChildProp.predicate_iri),
        URIRef(child.instance_iri),
    ) in g
    assert (
        URIRef(holder.instance_iri),
        URIRef(Stage43b2ChildProp.predicate_iri),
        URIRef(child.instance_iri),
    ) in g
    assert len(calls) == 2
    assert set(calls[0][0]) == expected_iris
    assert calls[0][1:] == (None, None)
    assert calls[1][0] is None
    assert calls[1][1] is None
    assert set(calls[1][2]) == expected_iris


def test_stage43b2_resolve_object_target_class_reads_rdf_type_via_graph_objects(
    monkeypatch,
):
    KnowledgeGraph.clear_object_lookup()

    calls = []
    child_iri = "https://example.org/stage43b2_core/resolved-child"
    g = Graph()
    g.add((URIRef(child_iri), RDF.type, URIRef(Stage43b2CoreNode.rdf_type)))

    original_objects = g.objects

    def wrapped_objects(subject=None, predicate=None, unique=False):
        calls.append((subject, predicate, unique))
        yield from original_objects(subject, predicate, unique)

    monkeypatch.setattr(g, "objects", wrapped_objects)

    resolved = Stage43b2CoreHolder._resolve_object_property_target_class(
        _object_field_spec_for_test(type_adapter=TypeAdapter(Stage43b2CoreNode)),
        child_iri,
        graph=g,
    )

    assert resolved is Stage43b2CoreNode
    assert calls == [(URIRef(child_iri), RDF.type, False)]


def test_stage43b2_transitive_property_uses_rdflib_traversal(monkeypatch):
    calls = {"count": 0}
    original = ogm_core.Graph.transitive_objects

    def wrapped(self, subject, predicate, remember=None):
        calls["count"] += 1
        yield from original(self, subject, predicate, remember)

    monkeypatch.setattr(ogm_core.Graph, "transitive_objects", wrapped)

    node_a = Stage43b2TransitiveNode()
    node_b = Stage43b2TransitiveNode()
    node_c = Stage43b2TransitiveNode()

    node_a.links = {node_b}
    node_b.links = {node_c}
    node_c.links = {node_a}

    assert Stage43b2TransitiveLinkProp.obtain_transitive_objects(node_a) == {
        node_b,
        node_c,
    }
    assert calls["count"] >= 1


def test_stage43b2_decode_subject_graph_scalar_uses_graph_value(monkeypatch):
    calls = {"value": 0}
    original = ogm_core.Graph.value

    def wrapped(
        self,
        subject=None,
        predicate=RDF.value,
        object=None,
        default=None,
        any=True,
    ):
        calls["value"] += 1
        return original(self, subject, predicate, object, default, any)

    monkeypatch.setattr(ogm_core.Graph, "value", wrapped)

    inst = Stage43b2UnionModel(value="local")
    g = Graph()
    g.add(
        (
            URIRef(inst.instance_iri),
            URIRef(Stage43b2UnionProp.predicate_iri),
            Literal("remote"),
        )
    )

    decoded = inst._decode_subject_graph_data_property(
        g, Stage43b2UnionModel.get_field_spec("value")
    )

    assert decoded == "remote"
    assert calls["value"] >= 1


def test_stage43b2_decode_subject_graph_container_uses_graph_objects(monkeypatch):
    calls = {"objects": 0}
    original = ogm_core.Graph.objects

    def wrapped(self, subject=None, predicate=None, unique=False):
        calls["objects"] += 1
        yield from original(self, subject, predicate, unique)

    monkeypatch.setattr(ogm_core.Graph, "objects", wrapped)

    inst = Stage43b2DataHolder()
    g = Graph()
    subject = URIRef(inst.instance_iri)
    predicate = URIRef(Stage43b2TagsProp.predicate_iri)
    g.add((subject, predicate, Literal("remote-a")))
    g.add((subject, predicate, Literal("remote-b")))

    decoded = inst._decode_subject_graph_data_property(
        g, Stage43b2DataHolder.get_field_spec("tags")
    )

    assert set(decoded) == {"remote-a", "remote-b"}
    assert calls["objects"] >= 1


def test_stage43b2_apply_subject_graph_rdfs_values_use_graph_objects(monkeypatch):
    inst = Stage43b2RdfsOnlyModel()
    g = ogm_core.ogm_graph_views.build_subject_graph_from_mapping(
        {
            "rdfs_label": {"label-a", "label-b"},
            "rdfs_comment": {"comment-a"},
        },
        inst.instance_iri,
        {},
        inst.rdf_type,
    )

    subject = URIRef(inst.instance_iri)
    calls: list[tuple[object, object, bool]] = []
    original = g.objects

    def wrapped(subject=None, predicate=None, unique=False):
        calls.append((subject, predicate, unique))
        yield from original(subject, predicate, unique)

    monkeypatch.setattr(g, "objects", wrapped)

    inst._apply_subject_graph_to_local(g, flag_connect_object=False)

    assert inst.rdfs_label == {"label-a", "label-b"}
    assert inst.rdfs_comment == {"comment-a"}
    assert calls == [
        (subject, RDFS.label, False),
        (subject, RDFS.comment, False),
    ]


def test_stage43b2_apply_subject_graph_rdfs_values_propagate_term_errors(
    monkeypatch,
):
    inst = Stage43b2RdfsOnlyModel()
    g = Graph()

    def wrapped(subject=None, predicate=None, unique=False):
        if predicate == RDFS.label:
            yield _BrokenTerm()
            return
        if False:
            yield None

    monkeypatch.setattr(g, "objects", wrapped)

    with pytest.raises(ValueError, match="boom"):
        inst._apply_subject_graph_to_local(g, flag_connect_object=False)


def test_stage43b2_export_to_owl_preserves_readiness_error_types(monkeypatch):
    def wrapped(cls):
        raise PydanticUndefinedAnnotation("MissingType", "boom")

    monkeypatch.setattr(
        Stage43b2UnionModel, "_ensure_model_ready", classmethod(wrapped)
    )

    with pytest.raises(PydanticUndefinedAnnotation, match="boom"):
        Stage43b2UnionModel._export_to_owl(Graph())


def test_stage43b2_export_to_owl_preserves_parent_attribute_errors(monkeypatch):
    original_uri_ref = ogm_core.URIRef

    def wrapped(value):
        if value == Stage43b2OverrideParent.rdf_type:
            raise AttributeError("boom")
        return original_uri_ref(value)

    monkeypatch.setattr(ogm_core, "URIRef", wrapped)

    with pytest.raises(AttributeError, match="boom"):
        Stage43b2OverrideChild._export_to_owl(Graph())


def test_stage43b2_union_export_uses_shared_union_builder(monkeypatch):
    calls = []
    original = ogm_utils.build_owl_union_node

    def wrapped(g, items, *, is_datatype=False):
        calls.append((tuple(items), is_datatype))
        return original(g, items, is_datatype=is_datatype)

    monkeypatch.setattr(ogm_utils, "build_owl_union_node", wrapped)

    g = Stage43b2UnionModel._export_to_owl(Graph())
    restriction = g.value(URIRef(Stage43b2UnionModel.rdf_type), RDFS.subClassOf)
    union_node = g.value(restriction, OWL.onDataRange)
    expected_datatypes = {
        URIRef(iri)
        for iri in Stage43b2UnionModel.get_field_spec("value").data_range_datatype_iris
    }

    assert len(calls) == 1
    assert calls[0][1] is True
    assert set(calls[0][0]) == expected_datatypes
    assert union_node is not None


def test_stage43b2_apply_subject_graph_propagates_computed_setter_errors():
    inst = Stage43b2ComputedSetterBoom()
    g = ogm_core.ogm_graph_views.build_subject_graph_from_mapping(
        {"status": "done"},
        inst.instance_iri,
        Stage43b2ComputedSetterBoom.get_field_specs(),
        Stage43b2ComputedSetterBoom.rdf_type,
    )

    with pytest.raises(RuntimeError, match="boom"):
        inst._apply_subject_graph_to_local(g, flag_connect_object=False)


def test_stage43b2_apply_subject_graph_propagates_computed_attribute_errors():
    inst = Stage43b2ComputedSetterAttributeBoom()
    g = ogm_core.ogm_graph_views.build_subject_graph_from_mapping(
        {"status": "done"},
        inst.instance_iri,
        Stage43b2ComputedSetterAttributeBoom.get_field_specs(),
        Stage43b2ComputedSetterAttributeBoom.rdf_type,
    )

    with pytest.raises(AttributeError, match="boom"):
        inst._apply_subject_graph_to_local(g, flag_connect_object=False)


def test_stage43b2_push_to_kg_does_not_retry_local_cache_refresh_failures(
    monkeypatch,
):
    class _QueryClient:
        def __init__(self):
            self.calls = 0

        def delete_and_insert_graphs(self, _g_remove, _g_add):
            self.calls += 1

    child = Stage43b2CoreNode()
    child._latest_cache_graph = child._materialize_graph(0)
    holder = Stage43b2CoreHolder(children=[child])
    holder._latest_cache_graph = holder._materialize_graph(0)
    client = _QueryClient()
    original_materialize = Stage43b2CoreNode._materialize_graph

    def wrapped_collect_diff_to_graph(
        self, g_to_remove, g_to_add, recursive_depth=0, traversed_iris=None
    ):
        traversed_iris.add(holder.instance_iri)
        traversed_iris.add(child.instance_iri)
        return g_to_remove, g_to_add

    def wrapped_materialize(self, recursive_depth=0, traversed_iris=None):
        if self.instance_iri == child.instance_iri:
            raise ValueError("boom")
        return original_materialize(self, recursive_depth, traversed_iris)

    def wrapped_create_cache(self, recursive_depth=0, traversed_iris=None):
        return None

    def fail_sleep(_delay):
        raise AssertionError("local cache refresh failures should not retry transport")

    monkeypatch.setattr(Stage43b2CoreNode, "_materialize_graph", wrapped_materialize)
    monkeypatch.setattr(Stage43b2CoreHolder, "_create_cache", wrapped_create_cache)
    monkeypatch.setattr(
        Stage43b2CoreHolder,
        "_collect_diff_to_graph",
        wrapped_collect_diff_to_graph,
    )
    monkeypatch.setattr(ogm_core.time, "sleep", fail_sleep)

    with pytest.raises(ValueError, match="boom"):
        holder.push_to_kg(client, recursive_depth=1, maximum_retry=2)

    assert client.calls == 1


def test_stage43b2_datatype_property_add_to_graph_delegates_to_rdflib_literal(
    monkeypatch,
):
    def _raise_on_cast(_python_type):
        raise AssertionError("_add_to_graph should not consult cast_python_to_xsd")

    monkeypatch.setattr(ogm_utils, "cast_python_to_xsd", _raise_on_cast)

    g = Graph()
    subject = "https://example.org/stage43b2_core/node"

    Stage43b2UnionProp._add_to_graph(g, subject, 7)

    assert (
        URIRef(subject),
        URIRef(Stage43b2UnionProp.predicate_iri),
        Literal(7),
    ) in g


@pytest.mark.parametrize("value", [True, 3.14, "ready"])
def test_stage43b2_datatype_property_add_to_graph_matches_rdflib_literal(value):
    g = Graph()
    subject = "https://example.org/stage43b2_core/node"

    Stage43b2UnionProp._add_to_graph(g, subject, value)

    literal = g.value(URIRef(subject), URIRef(Stage43b2UnionProp.predicate_iri))
    assert literal == Literal(value)
    assert isinstance(literal, Literal)


def test_stage43b2_datatype_property_add_to_graph_preserves_rdflib_error_types(
    monkeypatch,
):
    def wrapped(_value):
        raise ValueError("boom")

    monkeypatch.setattr(ogm_core, "Literal", wrapped)

    with pytest.raises(ValueError, match="boom"):
        Stage43b2UnionProp._add_to_graph(
            Graph(),
            "https://example.org/stage43b2_core/node",
            object(),
        )
