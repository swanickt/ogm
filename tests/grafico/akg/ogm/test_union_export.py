from __future__ import annotations

from typing import Union

import pytest
from rdflib import RDF, RDFS, OWL, XSD, URIRef, Literal

from grafico.akg.ogm import BaseOntology, DatatypeProperty, GraphBaseModel


# Reproduce in pytest style
# see GitHub issue https://github.com/jb2197/akg4pyscf/issues/22
class OpenMathOntology(BaseOntology):
    base_url = "https://akg/"
    namespace = "OpenMathOntology"
    rdfs_comment = {
        "Merged ontology for OpenMath objects, symbols, and meta-annotations, combining math and meta vocabularies."
    }
    owl_versionInfo = "1.0.0"


class value(DatatypeProperty):
    rdfs_isDefinedBy = OpenMathOntology
    rdfs_comment_clz = {"Represents the value of a literal or a foreign object."}


class Object(GraphBaseModel):
    rdfs_isDefinedBy = OpenMathOntology
    rdfs_label_clz = {"Object"}
    rdfs_comment_clz = {"Component of a mathematical expression."}


@OpenMathOntology.irirefs(value=value)
class Literal(Object):
    rdfs_label_clz = {"Literal"}
    rdfs_comment_clz = {
        "An OpenMath literal (integer, float, character string, bytearray)."
    }
    value: Union[str, float, int, bool]


def test_union_export_basic(tmp_path):
    # Should not raise on export
    g = OpenMathOntology.export_to_graph()
    assert len(g) > 0

    # Export to a file using tmp_path
    out = tmp_path / "test_openmath.ttl"
    OpenMathOntology.export_to_owl(str(out))
    assert out.exists() and out.stat().st_size > 0


def test_union_export_content_exact_union_structure():
    # The data property "value" has a Union[str, float, int, bool] range.
    # We assert that ontology export yields a single rdfs:range node that is a datatype union (owl:unionOf)
    # containing exactly the four expected XSD types.
    g = OpenMathOntology.export_to_graph()

    # Assert domain includes the class Literal
    prop_iri = URIRef(value.predicate_iri)
    assert (URIRef(prop_iri), RDFS.domain, URIRef(Literal.rdf_type)) in g

    # Fetch the range
    ranges = list(g.objects(prop_iri, RDFS.range))
    assert len(ranges) == 1, "Expected a single rdfs:range node for union"
    r = ranges[0]

    # The range node should be a datatype node with owl:unionOf
    union_list = g.value(r, OWL.unionOf)
    assert union_list is not None, "Expected owl:unionOf on the rdfs:range node"

    # Traverse the RDF list and collect members
    members = []
    current = union_list
    visited = set()
    while current and current not in visited:
        visited.add(current)
        first = g.value(current, RDF.first)
        if first is not None:
            members.append(first)
        current = g.value(current, RDF.rest)
        if current is None or current == RDF.nil:
            break

    # Python float maps to xsd:double under rdflib; accept double
    expected = {XSD.string, XSD.double, XSD.integer, XSD.boolean}
    assert set(members) == expected, (
        f"Expected union members {expected}, got {set(members)}"
    )


def test_union_instance_push_pull_roundtrip(initialise_sparql_client):
    # Create instances covering all primitive types in the union
    s = Literal(value="hello")
    i = Literal(value=42)
    f = Literal(value=3.14)
    b = Literal(value=True)

    client = initialise_sparql_client
    # Push all
    for inst in (s, i, f, b):
        inst.push_to_kg(client)

    # Check triples exist with correct typing policy in store
    assert client.query(
        f"ASK {{ <{s.instance_iri}> <{value.predicate_iri}> 'hello' }}", ask=True
    )
    assert client.check_if_triple_exist(
        i.instance_iri, value.predicate_iri, 42, XSD.integer.toPython()
    )
    # NOTE rdflib maps Python float to xsd:double by default
    assert client.check_if_triple_exist(
        f.instance_iri, value.predicate_iri, 3.14, XSD.double.toPython()
    )
    assert client.check_if_triple_exist(
        b.instance_iri, value.predicate_iri, True, XSD.boolean.toPython()
    )

    # Clear local registry and pull back
    from grafico.akg.ogm import KnowledgeGraph

    KnowledgeGraph.clear_object_lookup()
    s2 = Literal.pull_from_kg(s.instance_iri, client)[0]
    i2 = Literal.pull_from_kg(i.instance_iri, client)[0]
    f2 = Literal.pull_from_kg(f.instance_iri, client)[0]
    b2 = Literal.pull_from_kg(b.instance_iri, client)[0]

    assert s2.value == "hello"
    # Union fields may parse as strings; coerce if needed
    assert (i2.value == 42) or (isinstance(i2.value, str) and int(i2.value) == 42)
    fv = f2.value
    fv_num = float(fv) if isinstance(fv, str) else fv
    assert pytest.approx(fv_num, rel=1e-6) == 3.14
    assert (b2.value is True) or (
        isinstance(b2.value, str) and b2.value.strip().lower() in ("true", "1")
    )
