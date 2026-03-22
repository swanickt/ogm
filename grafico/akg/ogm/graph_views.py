from __future__ import annotations

from typing import Any, Dict, List, Set, Tuple

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import RDF, RDFS

import grafico.akg.ogm.utils as ogm_utils


# This module provides pure helpers used by GraphBaseModel to avoid circular imports.
# It relies on shared utils for literal creation and IRI handling; no callback injection required.


def parse_rdf_list_to_tuple(g: Graph, head: Any) -> Tuple[Any, ...]:
    values: List[Any] = []
    node = head
    seen: Set[Any] = set()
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


def build_rdf_list(
    g: Graph, subject: URIRef, predicate: URIRef, seq: List[Any]
) -> None:
    head = BNode()
    g.add((subject, predicate, head))
    current = head
    for i, item in enumerate(seq):
        lit = ogm_utils.make_literal(item)
        g.add((current, RDF.first, lit))
        if i < len(seq) - 1:
            nxt = BNode()
            g.add((current, RDF.rest, nxt))
            current = nxt
        else:
            g.add((current, RDF.rest, RDF.nil))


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
    irirefs: Dict[str, str],
    property_lookup,
    is_tuple_field,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    s = URIRef(subject_iri)
    for f, prop_iri in (irirefs or {}).items():
        pred = URIRef(prop_iri)
        prop = property_lookup.get(prop_iri)
        if prop is None:
            continue
        if hasattr(prop, "__mro__") and any(
            c.__name__ == "ObjectProperty" for c in prop.__mro__
        ):
            iris: Set[str] = set()
            for _, _, o in g.triples((s, pred, None)):
                if isinstance(o, URIRef):
                    iris.add(str(o))
            result[f] = iris
        else:
            if is_tuple_field(f):
                heads = [o for _, _, o in g.triples((s, pred, None))]
                if heads:
                    head = heads[0]
                    if isinstance(head, BNode) or head == RDF.nil:
                        result[f] = parse_rdf_list_to_tuple(g, head)
                    else:
                        # Unexpected literal/object, fallback to single-element tuple
                        try:
                            result[f] = (head.toPython(),)
                        except Exception:
                            result[f] = (head,)
                # else leave missing
            else:
                vals: Set[Any] = set()
                for _, _, o in g.triples((s, pred, None)):
                    # Preserve NDArray custom datatype literals verbatim (avoid rdflib decoding oddities)
                    try:
                        if (
                            getattr(o, "datatype", None)
                            == ogm_utils.AKG_NDARRAY_DATATYPE_IRI
                        ):
                            vals.add(o)  # keep Literal
                        else:
                            vals.add(o.toPython())
                    except Exception:
                        vals.add(o)
                result[f] = vals
    labels: Set[str] = set()
    for _, _, o in g.triples((s, RDFS.label, None)):
        try:
            labels.add(o.toPython())
        except Exception:
            labels.add(str(o))
    if labels:
        result["rdfs_label"] = labels

    comments: Set[str] = set()
    for _, _, o in g.triples((s, RDFS.comment, None)):
        try:
            comments.add(o.toPython())
        except Exception:
            comments.add(str(o))
    if comments:
        result["rdfs_comment"] = comments

    return result


def build_subject_graph_from_mapping(
    fetched: Dict[str, Any],
    subject_iri: str,
    irirefs: Dict[str, str],
    property_lookup,
    rdf_type_iri: str,
    is_tuple_field,
) -> Graph:
    g = Graph()
    s = URIRef(subject_iri)
    g.add((s, RDF.type, URIRef(rdf_type_iri)))

    for f, prop_iri in (irirefs or {}).items():
        if f not in fetched:
            continue
        pred = URIRef(prop_iri)
        prop = property_lookup.get(prop_iri)
        val = fetched.get(f)
        if (
            prop
            and hasattr(prop, "__mro__")
            and any(c.__name__ == "ObjectProperty" for c in prop.__mro__)
        ):
            objs = ogm_utils.to_set(val)
            for o in objs:
                iri = getattr(o, "instance_iri", None) or str(o)
                g.add((s, pred, URIRef(ogm_utils.trim_iri(iri))))
        else:
            if is_tuple_field(f):
                seq = None
                if isinstance(val, tuple):
                    seq = list(val)
                elif isinstance(val, list):
                    seq = val
                elif isinstance(val, set):
                    seq = list(val)
                else:
                    seq = [val]
                if seq is None:
                    continue
                build_rdf_list(g, s, pred, seq)
            else:
                # Direct NDArray handling (avoid hashing numpy arrays in to_set)
                try:
                    import numpy as _np  # local import, lazy

                    if isinstance(val, _np.ndarray):
                        # Use dedicated NDArray JSON encoding with custom datatype
                        payload = ogm_utils.encode_ndarray(val)
                        from rdflib import Literal as _Lit

                        g.add(
                            (
                                s,
                                pred,
                                _Lit(
                                    payload, datatype=ogm_utils.AKG_NDARRAY_DATATYPE_IRI
                                ),
                            )
                        )
                        continue
                except Exception:
                    pass
                for item in ogm_utils.to_set(val):
                    g.add((s, pred, ogm_utils.make_literal(item)))

    labels = fetched.get("rdfs_label")
    if labels is not None:
        for lab in ogm_utils.to_set(labels):
            g.add((s, RDFS.label, Literal(lab)))
    comments = fetched.get("rdfs_comment")
    if comments is not None:
        for com in ogm_utils.to_set(comments):
            g.add((s, RDFS.comment, Literal(com)))

    return g
