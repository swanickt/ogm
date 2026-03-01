from __future__ import annotations

from typing import List

from rdflib import URIRef
from rdflib.namespace import RDF, RDFS, OWL
from pydantic import computed_field

from grafico.akg.ogm import BaseOntology, GraphBaseModel


def test_tbox_export_with_computed_list_field_range_and_domain():
    """
    Define an ontology with a computed field returning list[Node] mapped to an object property,
    and ensure export_to_graph() emits a valid TBox with correct domain and range.
    """

    class TestOnt(BaseOntology):
        base_url = "https://example.com/"
        namespace = "comp-list-ont"

    # Create an object property in the ontology
    HasChild = TestOnt.create_object_property("hasChild")

    @TestOnt.irirefs()
    class Node(GraphBaseModel):
        pass

    @TestOnt.irirefs(children=HasChild)
    class Holder(GraphBaseModel):
        # computed field returning a container of Node
        @computed_field(return_type=List[Node])
        @property
        def children(self):  # type: ignore[no-untyped-def]
            return []

    # Export the ontology TBox
    g = TestOnt.export_to_graph()

    # Basic ontology triple
    onto_iri = URIRef(TestOnt.namespace_iri)
    assert (onto_iri, RDF.type, OWL.Ontology) in g

    # Property should have object property type
    prop_iri = URIRef(HasChild.predicate_iri)
    assert (prop_iri, RDF.type, OWL.ObjectProperty) in g

    # Range should point to the element class (Node), not the python list type
    node_iri = URIRef(Node.rdf_type)
    assert (prop_iri, RDFS.range, node_iri) in g

    # Domain should include Holder
    holder_iri = URIRef(Holder.rdf_type)
    # Direct domain triple must exist
    assert (prop_iri, RDFS.domain, holder_iri) in g
