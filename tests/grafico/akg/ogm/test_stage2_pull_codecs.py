from __future__ import annotations

from typing import Any, ClassVar, Optional

import numpy as np
from numpydantic import NDArray, Shape
from rdflib import RDF, Graph

import grafico.akg.ogm.codecs as ogm_codecs
from grafico.akg.ogm import (
    BaseOntology,
    DatatypeProperty,
    GraphBaseModel,
    KnowledgeGraph,
)
from grafico.akg.query import QueryClient, RdflibClient


class Stage22Ontology(BaseOntology):
    base_url: ClassVar[str] = "https://example.org/"
    namespace: ClassVar[str] = "stage22"


Stage22NameProp = DatatypeProperty.create_from_base("Stage22NameProp", Stage22Ontology)
Stage22TupleProp = DatatypeProperty.create_from_base(
    "Stage22TupleProp", Stage22Ontology
)
Stage22ArrayProp = DatatypeProperty.create_from_base(
    "Stage22ArrayProp", Stage22Ontology
)


@Stage22Ontology.irirefs(
    name=Stage22NameProp,
    coords=Stage22TupleProp,
    array=Stage22ArrayProp,
)
class Stage22PullModel(GraphBaseModel):
    name: Optional[str] = None
    coords: tuple[int, ...] = ()
    array: Optional[NDArray[Shape["*"], np.float32]] = None  # type: ignore[valid-type]


@Stage22Ontology.irirefs(coords=Stage22TupleProp)
class Stage22RemoteTupleModel(GraphBaseModel):
    coords: tuple[int, int] | None = None


class Stage22RemoteTupleClient(QueryClient):
    def __init__(self, subject_iri: str, rdf_type: str, predicate_iri: str):
        self.subject_iri = subject_iri
        self.rdf_type = rdf_type
        self.predicate_iri = predicate_iri

    def query(self, q: str, ask: bool = False):
        if ask:
            return False
        if "SELECT ?cell ?first ?rest WHERE" in q:
            return [
                {
                    "cell": "https://example.org/stage22/cell-1",
                    "first": "10",
                    "rest": "https://example.org/stage22/cell-2",
                },
                {
                    "cell": "https://example.org/stage22/cell-2",
                    "first": "20",
                    "rest": RDF.nil.toPython(),
                },
            ]
        if "SELECT ?first ?rest WHERE" in q:
            return []
        raise AssertionError(f"Unexpected query: {q}")

    def update(self, u: str) -> None:
        raise NotImplementedError

    def upload(self, graph: Graph) -> None:
        raise NotImplementedError

    def get_outgoing_and_attributes(
        self, node_iris: set[str]
    ) -> dict[str, dict[str, set[Any]]]:
        return {
            self.subject_iri: {
                RDF.type.toPython(): {self.rdf_type},
                self.predicate_iri: {"https://example.org/stage22/list-head"},
            }
        }


def test_stage22_pull_helpers_exist():
    for helper_name in (
        "_resolve_target_class",
        "_pull_object_properties",
        "_pull_data_properties",
        "_pull_rdfs_properties",
        "_instantiate_or_update",
    ):
        assert hasattr(GraphBaseModel, helper_name)


def test_stage22_pull_from_kg_routes_data_properties_through_codecs(monkeypatch):
    calls = {"literal": 0, "tuple": 0, "ndarray": 0}

    original_literal = ogm_codecs.LiteralValueCodec.decode_pulled_values
    original_tuple = ogm_codecs.TupleRdfListCodec.decode_pulled_values
    original_ndarray = ogm_codecs.NDArrayCodec.decode_pulled_values

    def wrapped_literal(self, spec, raw_values, **kwargs):
        calls["literal"] += 1
        return original_literal(self, spec, raw_values, **kwargs)

    def wrapped_tuple(self, spec, raw_values, **kwargs):
        calls["tuple"] += 1
        return original_tuple(self, spec, raw_values, **kwargs)

    def wrapped_ndarray(self, spec, raw_values, **kwargs):
        calls["ndarray"] += 1
        return original_ndarray(self, spec, raw_values, **kwargs)

    monkeypatch.setattr(
        ogm_codecs.LiteralValueCodec, "decode_pulled_values", wrapped_literal
    )
    monkeypatch.setattr(
        ogm_codecs.TupleRdfListCodec, "decode_pulled_values", wrapped_tuple
    )
    monkeypatch.setattr(
        ogm_codecs.NDArrayCodec, "decode_pulled_values", wrapped_ndarray
    )

    KnowledgeGraph.clear_object_lookup()
    inst = Stage22PullModel(
        name="alpha",
        coords=(1, 2, 3),
        array=np.array([1.5, 2.5, 3.5], dtype=np.float32),
    )
    g = inst.graph()
    client = RdflibClient(g)
    inst_iri = inst.instance_iri

    KnowledgeGraph.clear_object_lookup()
    pulled = Stage22PullModel.pull_from_kg(inst_iri, client, recursive_depth=0)[0]

    assert pulled.name == "alpha"
    assert pulled.coords == (1, 2, 3)
    assert np.array_equal(
        pulled.array,
        np.array([1.5, 2.5, 3.5], dtype=np.float32),
    )
    assert calls["literal"] >= 1
    assert calls["tuple"] >= 1
    assert calls["ndarray"] >= 1


def test_stage22_pull_tuple_remote_without_store_uses_fallback_query_path():
    KnowledgeGraph.clear_object_lookup()
    inst_iri = "https://example.org/stage22/remote-tuple"
    client = Stage22RemoteTupleClient(
        inst_iri,
        Stage22RemoteTupleModel.rdf_type,
        Stage22TupleProp.predicate_iri,
    )

    pulled = Stage22RemoteTupleModel.pull_from_kg(inst_iri, client, recursive_depth=0)[
        0
    ]

    assert pulled.coords == (10, 20)
    assert isinstance(pulled.coords, tuple)
