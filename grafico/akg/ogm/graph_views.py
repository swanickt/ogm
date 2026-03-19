from __future__ import annotations

from typing import Any, Dict, Iterable, Set, Tuple

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import RDF, RDFS
from grafico.akg.ogm.codecs import MISSING, TupleRdfListCodec, select_field_codec
from grafico.akg.ogm.field_spec import ResolvedFieldSpec


# This module provides pure helpers used by GraphBaseModel to avoid circular imports.
# It now routes mapped-field RDF behavior through ResolvedFieldSpec + codecs so
# reconciliation uses the same tuple/object/literal/NDArray field choice logic
# as the rest of Stage 2.

_TUPLE_CODEC = TupleRdfListCodec()


def parse_rdf_list_to_tuple(g: Graph, head: Any) -> Tuple[Any, ...]:
    return _TUPLE_CODEC.decode_list_head(g, head)


def build_rdf_list(
    g: Graph, subject: URIRef, predicate: URIRef, seq: Iterable[Any]
) -> None:
    _TUPLE_CODEC.encode_list(g, subject, predicate, seq)


def _coerce_rdfs_term_value(term: Any) -> Any:
    try:
        return term.toPython()
    except (AttributeError, TypeError, ValueError):
        return str(term)


def _iter_rdfs_values(values: Any) -> tuple[Any, ...]:
    """Keep RDFS label/comment shaping local to graph_views."""
    if values is None:
        return ()
    if isinstance(values, (set, frozenset)):
        return tuple(values)
    if isinstance(values, (list, tuple)):
        return tuple(values)
    try:
        if not values:
            return ()
    except (TypeError, ValueError):
        # Ambiguous truthiness should still serialize as a singleton here.
        pass
    return (values,)


def scope_graph_for_depth(g: Graph, root_iri: str, recursive_depth: int) -> Graph:
    scoped = Graph()

    visited_bnodes: Set[BNode] = set()

    def include_bnode_closure(node: Any):
        stack = [node]
        while stack:
            bn = stack.pop()
            if not isinstance(bn, BNode) or bn in visited_bnodes:
                continue
            visited_bnodes.add(bn)
            for s, p, o in g.triples((bn, None, None)):
                scoped.add((s, p, o))
                if isinstance(o, BNode):
                    stack.append(o)

    current_level: Set[URIRef] = {URIRef(root_iri)}
    visited_uris: Set[URIRef] = set(current_level)
    depth = recursive_depth

    while current_level:
        next_level: Set[URIRef] = set()
        for s in current_level:
            for _s, p, o in g.triples((s, None, None)):
                scoped.add((_s, p, o))
                if isinstance(o, BNode):
                    include_bnode_closure(o)
                elif isinstance(o, URIRef):
                    if depth != 0 and o not in visited_uris:
                        next_level.add(o)
                        visited_uris.add(o)
        if depth == 0:
            break
        if depth > 0:
            depth -= 1
        current_level = next_level

    return scoped


def extract_field_values_from_subject_graph(
    g: Graph,
    subject_iri: str,
    field_specs: Dict[str, ResolvedFieldSpec],
) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    s = URIRef(subject_iri)
    for f, spec in (field_specs or {}).items():
        if spec is None:
            continue
        pred = URIRef(spec.property_iri)
        codec = select_field_codec(spec)
        value = codec.extract_subject_value(g, s, pred, spec)
        if value is not MISSING:
            result[f] = value
    labels: Set[str] = set()
    for _, _, o in g.triples((s, RDFS.label, None)):
        labels.add(_coerce_rdfs_term_value(o))
    if labels:
        result["rdfs_label"] = labels

    comments: Set[str] = set()
    for _, _, o in g.triples((s, RDFS.comment, None)):
        comments.add(_coerce_rdfs_term_value(o))
    if comments:
        result["rdfs_comment"] = comments

    return result


def build_subject_graph_from_mapping(
    fetched: Dict[str, Any],
    subject_iri: str,
    field_specs: Dict[str, ResolvedFieldSpec],
    rdf_type_iri: str,
) -> Graph:
    g = Graph()
    s = URIRef(subject_iri)
    g.add((s, RDF.type, URIRef(rdf_type_iri)))

    for f, spec in (field_specs or {}).items():
        if f not in fetched:
            continue
        pred = URIRef(spec.property_iri)
        val = fetched.get(f)
        codec = select_field_codec(spec)
        codec.encode_subject_value(g, s, pred, spec, val)

    labels = fetched.get("rdfs_label")
    if labels is not None:
        for lab in _iter_rdfs_values(labels):
            g.add((s, RDFS.label, Literal(lab)))
    comments = fetched.get("rdfs_comment")
    if comments is not None:
        for com in _iter_rdfs_values(comments):
            g.add((s, RDFS.comment, Literal(com)))

    return g
