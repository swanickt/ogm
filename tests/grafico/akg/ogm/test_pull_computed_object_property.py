from __future__ import annotations

from typing import List

from rdflib import Graph, URIRef
from rdflib.namespace import RDF
from pydantic import computed_field, PrivateAttr

from grafico.akg.ogm import BaseOntology, GraphBaseModel, KnowledgeGraph
from grafico.akg.query import RdflibClient


def test_pull_computed_object_property_round_trip():
    """
    Define an ontology with a computed field returning list[Node] mapped to an object property,
    then create KG triples (subject --hasChild--> nodes) and pull into Python.

    Expectation: the computed field is populated on pull with shallow Node objects.
    """
    KnowledgeGraph.clear_object_lookup()

    class TestOnt(BaseOntology):
        base_url = "https://example.com/"
        namespace = "comp-obj-ont"

    HasChild = TestOnt.create_object_property("hasChild")

    @TestOnt.irirefs()
    class Node(GraphBaseModel):
        pass

    @TestOnt.irirefs(children=HasChild)
    class Holder(GraphBaseModel):
        _children: List[Node] = PrivateAttr(default_factory=list)

        # computed field backed by a private attribute; allow setter for ingestion on pull
        @computed_field(return_type=List[Node])
        @property
        def children(self) -> List[Node]:  # type: ignore[override]
            return self._children

        @children.setter
        def children(self, value: List[Node]):  # type: ignore[override]
            self._children = value or []

    # Build minimal KG with one Holder and two Nodes linked by hasChild
    holder_iri = TestOnt.base_url + "h1"
    node1_iri = TestOnt.base_url + "n1"
    node2_iri = TestOnt.base_url + "n2"

    g = Graph()
    g.add((URIRef(holder_iri), RDF.type, URIRef(Holder.rdf_type)))
    g.add((URIRef(node1_iri), RDF.type, URIRef(Node.rdf_type)))
    g.add((URIRef(node2_iri), RDF.type, URIRef(Node.rdf_type)))
    g.add((URIRef(holder_iri), URIRef(HasChild.predicate_iri), URIRef(node1_iri)))
    g.add((URIRef(holder_iri), URIRef(HasChild.predicate_iri), URIRef(node2_iri)))

    client = RdflibClient(g)

    # Act: pull Holder by IRI
    pulled = Holder.pull_from_kg(holder_iri, client, recursive_depth=0)
    assert isinstance(pulled, list) and len(pulled) == 1
    h = pulled[0]
    assert isinstance(h, Holder)

    # Verify computed object property populated with shallow Node references
    kids = h.children
    assert isinstance(kids, list)
    assert len(kids) == 2
    assert all(isinstance(k, Node) for k in kids)
    assert set(k.instance_iri for k in kids) == {node1_iri, node2_iri}


def test_pull_computed_object_property_without_setter_does_not_raise_and_populates_graph_only():
    """
    Same as computed object property pull, but the computed field exposes no setter.
    Expectation: pull does not raise; attribute access yields a list (may be empty or default),
    and the underlying object registry contains shallow children constructed from KG.
    """
    KnowledgeGraph.clear_object_lookup()

    class Ont(BaseOntology):
        base_url = "https://example.com/"
        namespace = "comp-obj-nosetter"

    HasChild = Ont.create_object_property("hasChild")

    @Ont.irirefs()
    class Node(GraphBaseModel):
        pass

    @Ont.irirefs(children=HasChild)
    class Holder(GraphBaseModel):
        @computed_field(return_type=List[Node])
        @property
        def children(self) -> List[Node]:  # type: ignore[override]
            # No explicit backing store or setter provided
            return []

    # Graph with one holder and one child
    h_iri = Ont.base_url + "h"
    n_iri = Ont.base_url + "n"

    g = Graph()
    g.add((URIRef(h_iri), RDF.type, URIRef(Holder.rdf_type)))
    g.add((URIRef(n_iri), RDF.type, URIRef(Node.rdf_type)))
    g.add((URIRef(h_iri), URIRef(HasChild.predicate_iri), URIRef(n_iri)))

    client = RdflibClient(g)

    pulled = Holder.pull_from_kg(h_iri, client, recursive_depth=0)
    assert isinstance(pulled, list) and len(pulled) == 1
    inst = pulled[0]

    # Accessing children should not raise, but may not reflect KG due to no setter.
    # The important part is that the Node exists in object lookup as shallow.
    _ = inst.children  # ensure no exception

    child = KnowledgeGraph.get_object_from_lookup(n_iri)
    assert child is not None
    assert isinstance(child, Node)
    # Shallow by default after pull when not recursively loaded
    assert child.is_shallow() or child.is_loaded()
