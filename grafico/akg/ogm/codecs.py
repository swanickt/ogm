from __future__ import annotations

from typing import Any, Iterable, Protocol

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.collection import Collection
from rdflib.namespace import RDF

import grafico.akg.ogm.utils as ogm_utils
from grafico.akg.ogm.field_spec import ResolvedFieldSpec


MISSING = object()


class FieldCodec(Protocol):
    def extract_subject_value(
        self,
        g: Graph,
        subject: URIRef,
        predicate: URIRef,
        spec: ResolvedFieldSpec,
    ) -> Any: ...

    def encode_subject_value(
        self,
        g: Graph,
        subject: URIRef,
        predicate: URIRef,
        spec: ResolvedFieldSpec,
        value: Any,
    ) -> None: ...


def _iter_python_values(items: Iterable[Any]) -> list[Any]:
    values: list[Any] = []
    for item in items:
        try:
            values.append(item.toPython())
        except Exception:
            values.append(item)
    return values


def _tuple_sequence(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, list):
        return list(value)
    if isinstance(value, set):
        return list(value)
    return [value]


class ObjectReferenceCodec:
    def extract_subject_value(
        self,
        g: Graph,
        subject: URIRef,
        predicate: URIRef,
        spec: ResolvedFieldSpec,
    ) -> set[str]:
        iris: set[str] = set()
        for _, _, obj in g.triples((subject, predicate, None)):
            if isinstance(obj, URIRef):
                iris.add(str(obj))
        return iris

    def encode_subject_value(
        self,
        g: Graph,
        subject: URIRef,
        predicate: URIRef,
        spec: ResolvedFieldSpec,
        value: Any,
    ) -> None:
        if value is None:
            return
        for obj in ogm_utils.to_set(value):
            iri = getattr(obj, "instance_iri", None) or str(obj)
            g.add((subject, predicate, URIRef(ogm_utils.trim_iri(iri))))


class LiteralValueCodec:
    def extract_subject_value(
        self,
        g: Graph,
        subject: URIRef,
        predicate: URIRef,
        spec: ResolvedFieldSpec,
    ) -> set[Any]:
        values: set[Any] = set()
        for _, _, obj in g.triples((subject, predicate, None)):
            try:
                values.add(obj.toPython())
            except Exception:
                values.add(obj)
        return values

    def encode_subject_value(
        self,
        g: Graph,
        subject: URIRef,
        predicate: URIRef,
        spec: ResolvedFieldSpec,
        value: Any,
    ) -> None:
        if value is None:
            return
        for item in ogm_utils.to_set(value):
            g.add((subject, predicate, ogm_utils.make_literal(item)))


class TupleRdfListCodec:
    def decode_list_head(self, g: Graph, head: Any) -> tuple[Any, ...]:
        if head is None or head == RDF.nil:
            return tuple()
        try:
            return tuple(_iter_python_values(Collection(g, head)))
        except Exception:
            values: list[Any] = []
            node = head
            seen: set[Any] = set()
            while node and node != RDF.nil and node not in seen:
                seen.add(node)
                first = g.value(node, RDF.first)
                if first is not None:
                    try:
                        values.append(first.toPython())
                    except Exception:
                        values.append(first)
                node = g.value(node, RDF.rest)
                if node is None:
                    break
            return tuple(values)

    def encode_list(
        self,
        g: Graph,
        subject: URIRef,
        predicate: URIRef,
        items: Iterable[Any],
    ) -> None:
        seq = list(items)
        if not seq:
            g.add((subject, predicate, RDF.nil))
            return
        head = BNode()
        g.add((subject, predicate, head))
        Collection(g, head, [ogm_utils.make_literal(item) for item in seq])

    def extract_subject_value(
        self,
        g: Graph,
        subject: URIRef,
        predicate: URIRef,
        spec: ResolvedFieldSpec,
    ) -> Any:
        heads = [obj for _, _, obj in g.triples((subject, predicate, None))]
        if not heads:
            return MISSING
        head = heads[0]
        if isinstance(head, BNode) or head == RDF.nil:
            return self.decode_list_head(g, head)
        try:
            return (head.toPython(),)
        except Exception:
            return (head,)

    def encode_subject_value(
        self,
        g: Graph,
        subject: URIRef,
        predicate: URIRef,
        spec: ResolvedFieldSpec,
        value: Any,
    ) -> None:
        self.encode_list(g, subject, predicate, _tuple_sequence(value))


class NDArrayCodec:
    def extract_subject_value(
        self,
        g: Graph,
        subject: URIRef,
        predicate: URIRef,
        spec: ResolvedFieldSpec,
    ) -> set[Any]:
        values: set[Any] = set()
        for _, _, obj in g.triples((subject, predicate, None)):
            try:
                if getattr(obj, "datatype", None) == ogm_utils.AKG_NDARRAY_DATATYPE_IRI:
                    values.add(obj)
                else:
                    values.add(obj.toPython())
            except Exception:
                values.add(obj)
        return values

    def encode_subject_value(
        self,
        g: Graph,
        subject: URIRef,
        predicate: URIRef,
        spec: ResolvedFieldSpec,
        value: Any,
    ) -> None:
        if value is None:
            return
        try:
            import numpy as np  # local import, keep codec optional

            if isinstance(value, np.ndarray):
                payload = ogm_utils.encode_ndarray(value)
                g.add(
                    (
                        subject,
                        predicate,
                        Literal(payload, datatype=ogm_utils.AKG_NDARRAY_DATATYPE_IRI),
                    )
                )
                return
        except Exception:
            pass

        for item in ogm_utils.to_set(value):
            g.add((subject, predicate, ogm_utils.make_literal(item)))


def select_field_codec(spec: ResolvedFieldSpec) -> FieldCodec:
    if spec.property_kind == "object":
        return ObjectReferenceCodec()
    if spec.uses_rdf_list:
        return TupleRdfListCodec()
    if spec.uses_ndarray_codec:
        return NDArrayCodec()
    return LiteralValueCodec()
