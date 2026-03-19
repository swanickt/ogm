from __future__ import annotations

from rdflib import Graph, URIRef
from rdflib.collection import Collection
from rdflib.namespace import RDF

import grafico.akg.ogm.utils as ogm_utils
from grafico.akg.ogm.codecs import ObjectReferenceCodec, TupleRdfListCodec
from grafico.akg.ogm.field_spec import ResolvedFieldSpec


class _DummyObject:
    def __init__(self, instance_iri: str):
        self.instance_iri = instance_iri


def _tuple_field_spec_for_test():
    return ResolvedFieldSpec(
        field_name="coords",
        property_iri="https://example.org/stage43b2_codec/coords",
        property_kind="data",
        declared_annotation=tuple[int, ...],
        runtime_annotation=tuple[int, ...],
        is_computed=False,
        is_optional=False,
        is_container=True,
        container_origin=tuple,
        element_annotation=int,
        python_type=int,
        object_target_cls=None,
        cardinality_min=1,
        cardinality_max=float("inf"),
        constraint_metadata=(),
        union_member_annotations=(),
        uses_rdf_list=True,
        uses_ndarray_codec=False,
        type_adapter=None,
    )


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


def test_stage43b2_tuple_codec_local_pull_uses_graph_value_and_items(monkeypatch):
    g = Graph()
    subject = URIRef("https://example.org/stage43b2_codec/subject")
    predicate = URIRef("https://example.org/stage43b2_codec/predicate")
    head = URIRef("https://example.org/stage43b2_codec/list-head")
    g.add((subject, predicate, head))
    Collection(g, head, [ogm_utils.make_literal(1), ogm_utils.make_literal(2)])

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


def test_stage43b2_tuple_codec_extract_uses_graph_value_and_items(monkeypatch):
    g = Graph()
    subject = URIRef("https://example.org/stage43b2_codec/subject")
    predicate = URIRef("https://example.org/stage43b2_codec/predicate")
    head = URIRef("https://example.org/stage43b2_codec/list-head")
    g.add((subject, predicate, head))
    Collection(g, head, [ogm_utils.make_literal(3), ogm_utils.make_literal(4)])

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
