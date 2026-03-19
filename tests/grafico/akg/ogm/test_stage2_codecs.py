from __future__ import annotations

from typing import ClassVar, Optional

import numpy as np
from numpydantic import NDArray, Shape
from rdflib import Literal, URIRef
from rdflib.namespace import RDF, RDFS

import grafico.akg.ogm.graph_views as ogm_graph_views
import grafico.akg.ogm.utils as ogm_utils
from grafico.akg.ogm import (
    BaseOntology,
    DatatypeProperty,
    GraphBaseModel,
    ObjectProperty,
)
from grafico.akg.ogm.codecs import (
    LiteralValueCodec,
    NDArrayCodec,
    ObjectReferenceCodec,
    TupleRdfListCodec,
    select_field_codec,
)


class Stage2Ontology(BaseOntology):
    base_url: ClassVar[str] = "https://example.org/"
    namespace: ClassVar[str] = "stage2"


Stage2NameProp = DatatypeProperty.create_from_base("Stage2NameProp", Stage2Ontology)
Stage2ChildrenProp = ObjectProperty.create_from_base(
    "Stage2ChildrenProp", Stage2Ontology
)
Stage2TupleProp = DatatypeProperty.create_from_base("Stage2TupleProp", Stage2Ontology)
Stage2ArrayProp = DatatypeProperty.create_from_base("Stage2ArrayProp", Stage2Ontology)


@Stage2Ontology.irirefs()
class Stage2Node(GraphBaseModel):
    label: Optional[str] = None


@Stage2Ontology.irirefs(
    name=Stage2NameProp,
    children=Stage2ChildrenProp,
    coords=Stage2TupleProp,
    array=Stage2ArrayProp,
)
class Stage2Model(GraphBaseModel):
    name: Optional[str] = None
    children: Optional[list[Stage2Node]] = None
    coords: tuple[int, ...] = ()
    array: Optional[NDArray[Shape["*"], np.float32]] = None  # type: ignore[valid-type]


def test_stage2_select_field_codec_from_resolved_field_spec():
    specs = Stage2Model.get_field_specs()

    assert isinstance(select_field_codec(specs["children"]), ObjectReferenceCodec)
    assert isinstance(select_field_codec(specs["name"]), LiteralValueCodec)
    assert isinstance(select_field_codec(specs["coords"]), TupleRdfListCodec)
    assert isinstance(select_field_codec(specs["array"]), NDArrayCodec)


def test_stage2_graph_views_build_and_extract_round_trip():
    child = Stage2Node.shallow_construct("https://example.org/stage2/child-1")
    subject_iri = "https://example.org/stage2/model-1"
    arr = np.array([1.5, 2.5, 3.5], dtype=np.float32)

    g = ogm_graph_views.build_subject_graph_from_mapping(
        {
            "name": "alpha",
            "children": [child],
            "coords": (1, 2, 3),
            "array": arr,
            "rdfs_label": {"stage2 label"},
            "rdfs_comment": {"stage2 comment"},
        },
        subject_iri,
        Stage2Model.get_field_specs(),
        Stage2Model.rdf_type,
    )

    extracted = ogm_graph_views.extract_field_values_from_subject_graph(
        g,
        subject_iri,
        Stage2Model.get_field_specs(),
    )

    assert extracted["name"] == {"alpha"}
    assert extracted["children"] == {child.instance_iri}
    assert extracted["coords"] == (1, 2, 3)

    ndarray_values = extracted["array"]
    assert isinstance(ndarray_values, set)
    assert len(ndarray_values) == 1
    ndarray_literal = next(iter(ndarray_values))
    assert isinstance(ndarray_literal, Literal)
    assert ndarray_literal.datatype == ogm_utils.AKG_NDARRAY_DATATYPE_IRI
    decoded = ogm_utils.decode_ndarray(str(ndarray_literal))
    assert isinstance(decoded, np.ndarray)
    assert np.array_equal(decoded, arr)

    coords_heads = list(
        g.objects(URIRef(subject_iri), URIRef(Stage2TupleProp.predicate_iri))
    )
    assert len(coords_heads) == 1
    assert ogm_graph_views.parse_rdf_list_to_tuple(g, coords_heads[0]) == (1, 2, 3)

    assert extracted["rdfs_label"] == {"stage2 label"}
    assert extracted["rdfs_comment"] == {"stage2 comment"}
    assert (
        URIRef(subject_iri),
        RDFS.label,
        Literal("stage2 label"),
    ) in g
    assert (
        URIRef(subject_iri),
        RDFS.comment,
        Literal("stage2 comment"),
    ) in g


def test_stage2_empty_tuple_is_encoded_as_rdf_nil():
    subject_iri = "https://example.org/stage2/model-empty-tuple"

    g = ogm_graph_views.build_subject_graph_from_mapping(
        {"coords": tuple()},
        subject_iri,
        Stage2Model.get_field_specs(),
        Stage2Model.rdf_type,
    )

    heads = list(g.objects(URIRef(subject_iri), URIRef(Stage2TupleProp.predicate_iri)))
    assert heads == [RDF.nil]

    extracted = ogm_graph_views.extract_field_values_from_subject_graph(
        g,
        subject_iri,
        Stage2Model.get_field_specs(),
    )
    assert extracted["coords"] == ()
