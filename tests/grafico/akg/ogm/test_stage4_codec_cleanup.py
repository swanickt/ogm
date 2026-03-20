from __future__ import annotations

import builtins
import inspect

import pytest
from rdflib import Graph, Literal, URIRef
from rdflib.collection import Collection
from rdflib.namespace import RDF, XSD

import grafico.akg.ogm.utils as ogm_utils
from grafico.akg.ogm.codecs import (
    LiteralValueCodec,
    NDArrayCodec,
    ObjectReferenceCodec,
    TupleRdfListCodec,
)
from grafico.akg.ogm.field_spec import ResolvedFieldSpec


class _DummyObject:
    def __init__(self, instance_iri: str):
        self.instance_iri = instance_iri


class _AmbiguousTruthinessObject(_DummyObject):
    def __bool__(self) -> bool:
        raise ValueError("ambiguous truthiness")


class _BrokenTerm:
    def toPython(self) -> object:
        raise ValueError("boom")


def _tuple_field_spec_for_test():
    return ResolvedFieldSpec(
        field_name="coords",
        property_iri="https://example.org/stage43b2_codec/coords",
        property_kind="data",
        property_cls=None,
        object_target_classes=(),
        ndarray_validation_targets=(),
        is_computed=False,
        is_optional=False,
        container_origin=tuple,
        tuple_element_type=int,
        resolved_value_type=int,
        cardinality_min=1,
        cardinality_max=float("inf"),
        constraint_metadata=(),
        data_range_datatype_iris=(str(XSD.integer),),
        codec_kind="tuple_rdf_list",
        type_adapter=None,
    )


def _object_field_spec_for_test():
    return ResolvedFieldSpec(
        field_name="children",
        property_iri="https://example.org/stage43b2_codec/children",
        property_kind="object",
        property_cls=None,
        object_target_classes=(),
        ndarray_validation_targets=(),
        is_computed=False,
        is_optional=False,
        container_origin=list,
        tuple_element_type=None,
        resolved_value_type=str,
        cardinality_min=0,
        cardinality_max=float("inf"),
        constraint_metadata=(),
        data_range_datatype_iris=(),
        codec_kind="object",
        type_adapter=None,
    )


def _literal_field_spec_for_test():
    return ResolvedFieldSpec(
        field_name="tags",
        property_iri="https://example.org/stage43b2_codec/tags",
        property_kind="data",
        property_cls=None,
        object_target_classes=(),
        ndarray_validation_targets=(),
        is_computed=False,
        is_optional=False,
        container_origin=set,
        tuple_element_type=None,
        resolved_value_type=str,
        cardinality_min=0,
        cardinality_max=float("inf"),
        constraint_metadata=(),
        data_range_datatype_iris=(str(XSD.string),),
        codec_kind="literal",
        type_adapter=None,
    )


def _ndarray_field_spec_for_test():
    return ResolvedFieldSpec(
        field_name="array",
        property_iri="https://example.org/stage43b2_codec/array",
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


def test_stage43b2_tuple_codec_uses_normalized_tuple_element_type():
    source = inspect.getsource(TupleRdfListCodec._tuple_element_type)

    assert "element_annotation" not in source
    assert "_unwrap_container_element_type" not in source


def test_stage43b2_object_reference_codec_does_not_use_to_set(monkeypatch):
    def _raise_on_to_set(_value):
        raise AssertionError("ObjectReferenceCodec should normalize values locally")

    monkeypatch.setattr(ogm_utils, "to_set", _raise_on_to_set)

    g = Graph()
    subject = URIRef("https://example.org/stage43b2_codec/subject")
    predicate = URIRef("https://example.org/stage43b2_codec/predicate")
    codec = ObjectReferenceCodec()

    codec.encode_subject_value(
        g,
        subject,
        predicate,
        None,
        [
            _DummyObject("https://example.org/stage43b2_codec/child-a"),
            "https://example.org/stage43b2_codec/child-b",
        ],
    )

    assert set(g.objects(subject, predicate)) == {
        URIRef("https://example.org/stage43b2_codec/child-a"),
        URIRef("https://example.org/stage43b2_codec/child-b"),
    }


def test_stage43b2_object_reference_codec_extract_uses_graph_objects(monkeypatch):
    g = Graph()
    subject = URIRef("https://example.org/stage43b2_codec/subject")
    predicate = URIRef("https://example.org/stage43b2_codec/predicate")
    g.add((subject, predicate, URIRef("https://example.org/stage43b2_codec/child-a")))
    g.add((subject, predicate, URIRef("https://example.org/stage43b2_codec/child-b")))

    calls: list[tuple[object, object, bool]] = []
    original = g.objects

    def wrapped(subject=None, predicate=None, unique=False):
        calls.append((subject, predicate, unique))
        yield from original(subject, predicate, unique)

    monkeypatch.setattr(g, "objects", wrapped)

    extracted = ObjectReferenceCodec().extract_subject_value(
        g,
        subject,
        predicate,
        _object_field_spec_for_test(),
    )

    assert extracted == {
        "https://example.org/stage43b2_codec/child-a",
        "https://example.org/stage43b2_codec/child-b",
    }
    assert calls == [(subject, predicate, False)]


def test_stage43b2_object_reference_codec_keeps_ambiguous_truthiness_singleton():
    g = Graph()
    subject = URIRef("https://example.org/stage43b2_codec/subject")
    predicate = URIRef("https://example.org/stage43b2_codec/predicate")
    child = _AmbiguousTruthinessObject("https://example.org/stage43b2_codec/child-a")

    ObjectReferenceCodec().encode_subject_value(
        g,
        subject,
        predicate,
        _object_field_spec_for_test(),
        child,
    )

    assert set(g.objects(subject, predicate)) == {
        URIRef("https://example.org/stage43b2_codec/child-a")
    }


def test_stage43b2_literal_codec_extract_uses_graph_objects(monkeypatch):
    g = Graph()
    subject = URIRef("https://example.org/stage43b2_codec/subject")
    predicate = URIRef("https://example.org/stage43b2_codec/predicate")
    g.add((subject, predicate, Literal("alpha")))
    g.add((subject, predicate, Literal("beta")))

    calls: list[tuple[object, object, bool]] = []
    original = g.objects

    def wrapped(subject=None, predicate=None, unique=False):
        calls.append((subject, predicate, unique))
        yield from original(subject, predicate, unique)

    monkeypatch.setattr(g, "objects", wrapped)

    extracted = LiteralValueCodec().extract_subject_value(
        g,
        subject,
        predicate,
        _literal_field_spec_for_test(),
    )

    assert extracted == {"alpha", "beta"}
    assert calls == [(subject, predicate, False)]


def test_stage43b2_ndarray_codec_validates_with_cached_targets(monkeypatch):
    calls: list[tuple[object, tuple[object, ...]]] = []

    def fake_validate(decoded, validation_targets):
        calls.append((decoded, tuple(validation_targets)))

    monkeypatch.setattr(ogm_utils, "validate_ndarray_shape_dtype", fake_validate)

    arr = Literal(
        ogm_utils.encode_ndarray(__import__("numpy").arange(6).reshape(2, 3)),
        datatype=ogm_utils.AKG_NDARRAY_DATATYPE_IRI,
    )

    result = NDArrayCodec().decode_pulled_values(
        _ndarray_field_spec_for_test(),
        [str(arr)],
    )

    assert result.shape == (2, 3)
    assert calls == [(result, ("cached-target",))]


def test_stage43b2_ndarray_codec_decode_surfaces_invalid_payload_errors():
    with pytest.raises(ValueError, match="Invalid NDArray JSON"):
        NDArrayCodec().decode_pulled_values(
            _ndarray_field_spec_for_test(),
            ["not-json"],
        )


def test_stage43b2_ndarray_codec_extract_uses_graph_objects(monkeypatch):
    g = Graph()
    subject = URIRef("https://example.org/stage43b2_codec/subject")
    predicate = URIRef("https://example.org/stage43b2_codec/predicate")
    ndarray_literal = Literal(
        "[1, 2, 3]",
        datatype=ogm_utils.AKG_NDARRAY_DATATYPE_IRI,
    )
    g.add((subject, predicate, ndarray_literal))

    calls: list[tuple[object, object, bool]] = []
    original = g.objects

    def wrapped(subject=None, predicate=None, unique=False):
        calls.append((subject, predicate, unique))
        yield from original(subject, predicate, unique)

    monkeypatch.setattr(g, "objects", wrapped)

    extracted = NDArrayCodec().extract_subject_value(
        g,
        subject,
        predicate,
        _ndarray_field_spec_for_test(),
    )

    assert extracted == {ndarray_literal}
    assert calls == [(subject, predicate, False)]


def test_stage43b2_literal_codec_decode_surfaces_term_conversion_errors():
    with pytest.raises(ValueError, match="boom"):
        LiteralValueCodec().decode_pulled_values(
            _literal_field_spec_for_test(),
            [_BrokenTerm()],
        )


def test_stage43b2_ndarray_codec_encode_surfaces_numpy_import_errors(monkeypatch):
    subject = URIRef("https://example.org/stage43b2_codec/subject")
    predicate = URIRef("https://example.org/stage43b2_codec/predicate")
    original_import = builtins.__import__

    def wrapped_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "numpy":
            raise ImportError("boom")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", wrapped_import)

    with pytest.raises(ImportError, match="boom"):
        NDArrayCodec().encode_subject_value(
            Graph(),
            subject,
            predicate,
            _ndarray_field_spec_for_test(),
            "not-an-array",
        )


def test_stage43b2_tuple_codec_item_coercion_surfaces_invalid_casts():
    with pytest.raises(ValueError, match="invalid literal"):
        TupleRdfListCodec()._coerce_tuple_item("not-an-int", int)


def test_stage43b2_tuple_codec_local_pull_uses_graph_value_and_items(monkeypatch):
    g = Graph()
    subject = URIRef("https://example.org/stage43b2_codec/subject")
    predicate = URIRef("https://example.org/stage43b2_codec/predicate")
    head = URIRef("https://example.org/stage43b2_codec/list-head")
    g.add((subject, predicate, head))
    Collection(g, head, [Literal(1), Literal(2)])

    value_calls: list[tuple[object, object, object]] = []
    items_calls: list[object] = []
    original_value = g.value
    original_items = g.items

    def wrapped_value(
        subject=None,
        predicate=RDF.value,
        object=None,
        default=None,
        any=True,
    ):
        value_calls.append((subject, predicate, object))
        return original_value(subject, predicate, object, default, any)

    def wrapped_items(list_head):
        items_calls.append(list_head)
        return original_items(list_head)

    monkeypatch.setattr(g, "value", wrapped_value)
    monkeypatch.setattr(g, "items", wrapped_items)

    codec = TupleRdfListCodec()
    pulled = codec.decode_pulled_values(
        _tuple_field_spec_for_test(),
        (),
        subject_iri=str(subject),
        predicate_iri=str(predicate),
        query_client=type("Client", (), {"store": g})(),
    )

    assert pulled == (1, 2)
    assert items_calls == [head]
    assert (subject, predicate, None) in value_calls
    assert (head, RDF.first, None) in value_calls
    assert (head, RDF.rest, None) in value_calls


def test_stage43b2_tuple_codec_local_pull_surfaces_term_conversion_errors(
    monkeypatch,
):
    g = Graph()
    subject = URIRef("https://example.org/stage43b2_codec/subject")
    predicate = URIRef("https://example.org/stage43b2_codec/predicate")
    broken = _BrokenTerm()

    def wrapped_value(
        subject=None,
        predicate=RDF.value,
        object=None,
        default=None,
        any=True,
    ):
        if subject == URIRef(
            "https://example.org/stage43b2_codec/subject"
        ) and predicate == URIRef("https://example.org/stage43b2_codec/predicate"):
            return broken
        return None

    monkeypatch.setattr(g, "value", wrapped_value)

    with pytest.raises(ValueError, match="boom"):
        TupleRdfListCodec().decode_pulled_values(
            _tuple_field_spec_for_test(),
            (),
            subject_iri=str(subject),
            predicate_iri=str(predicate),
            query_client=type("Client", (), {"store": g})(),
        )


def test_stage43b2_tuple_codec_extract_uses_graph_value_and_items(monkeypatch):
    g = Graph()
    subject = URIRef("https://example.org/stage43b2_codec/subject")
    predicate = URIRef("https://example.org/stage43b2_codec/predicate")
    head = URIRef("https://example.org/stage43b2_codec/list-head")
    g.add((subject, predicate, head))
    Collection(g, head, [Literal(3), Literal(4)])

    value_calls: list[tuple[object, object, object]] = []
    items_calls: list[object] = []
    original_value = g.value
    original_items = g.items

    def wrapped_value(
        subject=None,
        predicate=RDF.value,
        object=None,
        default=None,
        any=True,
    ):
        value_calls.append((subject, predicate, object))
        return original_value(subject, predicate, object, default, any)

    def wrapped_items(list_head):
        items_calls.append(list_head)
        return original_items(list_head)

    monkeypatch.setattr(g, "value", wrapped_value)
    monkeypatch.setattr(g, "items", wrapped_items)

    codec = TupleRdfListCodec()
    extracted = codec.extract_subject_value(
        g,
        subject,
        predicate,
        _tuple_field_spec_for_test(),
    )

    assert extracted == (3, 4)
    assert items_calls == [head]
    assert (subject, predicate, None) in value_calls
    assert (head, RDF.first, None) in value_calls
    assert (head, RDF.rest, None) in value_calls
