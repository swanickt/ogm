from __future__ import annotations

from rdflib import Graph, RDF, URIRef

from grafico.akg.ogm import (
    GraphBaseModel,
    BaseOntology,
    ObjectProperty,
    DatatypeProperty,
)


# Minimal ontology for testing
class TestOnto(BaseOntology):
    base_url: str = "https://example.org/"
    namespace: str = "diffrec"


ParentToChild = ObjectProperty.create_from_base("ParentToChild", TestOnto)
ChildName = DatatypeProperty.create_from_base("ChildName", TestOnto)


@TestOnto.irirefs(children=ParentToChild)
class Parent(GraphBaseModel):
    children: list["Child"] | None = None


@TestOnto.irirefs(name=ChildName)
class Child(GraphBaseModel):
    name: str | None = None


def test_collect_diff_no_child_when_depth_zero():
    # Arrange: one parent with a child
    child = Child(name="x")
    parent = Parent(children=[child])

    # Act: compute diff at depth 0
    g_rm = Graph()
    g_add = Graph()
    g_rm, g_add = parent._collect_diff_to_graph(g_rm, g_add, recursive_depth=0)

    # Assert: should include only parent subject triples, not child triples
    # parent type must be present
    assert (
        URIRef(parent.instance_iri),
        RDF.type,
        URIRef(parent.rdf_type),
    ) in g_add
    # object property triple to child should be present at depth 0, but child's own type triple should not
    assert (
        URIRef(parent.instance_iri),
        URIRef(ParentToChild.predicate_iri),
        URIRef(child.instance_iri),
    ) in g_add
    assert (
        URIRef(child.instance_iri),
        RDF.type,
        URIRef(Child.rdf_type),
    ) not in g_add


def test_collect_diff_traverses_child_when_depth_one():
    # Arrange: one parent with a child
    child = Child(name="y")
    parent = Parent(children=[child])

    # Act: compute diff at depth 1 (should descend once) and capture both parent and child subjects
    g_rm = Graph()
    g_add = Graph()
    g_rm, g_add = parent._collect_diff_to_graph(g_rm, g_add, recursive_depth=1)

    # Assert: parent and child type triples should be included; also child name data triple
    assert (
        URIRef(parent.instance_iri),
        RDF.type,
        URIRef(parent.rdf_type),
    ) in g_add
    assert (
        URIRef(parent.instance_iri),
        URIRef(ParentToChild.predicate_iri),
        URIRef(child.instance_iri),
    ) in g_add
    # child subject triples included due to recursion depth 1
    assert (
        URIRef(child.instance_iri),
        RDF.type,
        URIRef(Child.rdf_type),
    ) in g_add
    assert any(
        s == URIRef(child.instance_iri) and p == URIRef(ChildName.predicate_iri)
        for s, p, o in g_add
    )
