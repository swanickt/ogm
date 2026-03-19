from __future__ import annotations

from typing import ClassVar, Optional

import numpy as np
from numpydantic import NDArray, Shape
from rdflib import Graph, URIRef
from rdflib.namespace import RDF

import grafico.akg.ogm.graph_views as ogm_graph_views
from grafico.akg.ogm import BaseOntology, DatatypeProperty, GraphBaseModel


class Stage31Ontology(BaseOntology):
    base_url: ClassVar[str] = "https://example.org/"
    namespace: ClassVar[str] = "stage31"


Stage31NameProp = DatatypeProperty.create_from_base("Stage31NameProp", Stage31Ontology)
Stage31TupleProp = DatatypeProperty.create_from_base(
    "Stage31TupleProp", Stage31Ontology
)
Stage31ArrayProp = DatatypeProperty.create_from_base(
    "Stage31ArrayProp", Stage31Ontology
)


@Stage31Ontology.irirefs(
    name=Stage31NameProp,
    coords=Stage31TupleProp,
    array=Stage31ArrayProp,
)
class Stage31Model(GraphBaseModel):
    name: Optional[str] = None
    coords: tuple[int, ...] = ()
    array: Optional[NDArray[Shape["*"], np.float32]] = None  # type: ignore[valid-type]


def test_stage31_graph_matches_subject_graph_builder():
    arr = np.array([1.0, 2.0], dtype=np.float32)
    inst = Stage31Model(
        name="alpha",
        coords=tuple(),
        array=arr,
        rdfs_label={"graph label"},
        rdfs_comment={"graph comment"},
    )

    expected = ogm_graph_views.build_subject_graph_from_mapping(
        {
            "name": "alpha",
            "coords": tuple(),
            "array": arr,
            "rdfs_label": {"graph label"},
            "rdfs_comment": {"graph comment"},
        },
        inst.instance_iri,
        Stage31Model.get_field_specs(),
        Stage31Model.rdf_type,
    )

    assert set(inst.graph()) == set(expected)


def test_stage31_graph_empty_tuple_is_encoded_as_rdf_nil():
    inst = Stage31Model(coords=tuple())

    heads = list(
        inst.graph().objects(
            URIRef(inst.instance_iri),
            URIRef(Stage31TupleProp.predicate_iri),
        )
    )
    assert heads == [RDF.nil]


def test_stage31_graph_appends_to_existing_graph():
    inst = Stage31Model(array=np.array([3.0], dtype=np.float32))
    g = Graph()
    sentinel = (
        URIRef("https://example.org/s"),
        URIRef("https://example.org/p"),
        URIRef("https://example.org/o"),
    )
    g.add(sentinel)

    inst.graph(g)

    assert sentinel in g
