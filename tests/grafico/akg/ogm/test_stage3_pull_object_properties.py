from __future__ import annotations

from typing import ClassVar

from pydantic import PrivateAttr, computed_field
from rdflib import Graph, URIRef
from rdflib.namespace import RDF

import grafico.akg.ogm.codecs as ogm_codecs
import grafico.akg.ogm.utils as ogm_utils
from grafico.akg.ogm import (
    BaseOntology,
    DatatypeProperty,
    GraphBaseModel,
    KnowledgeGraph,
    ObjectProperty,
    ObjectState,
)
from grafico.akg.query import RdflibClient


class Stage33Ontology(BaseOntology):
    base_url: ClassVar[str] = "https://example.org/"
    namespace: ClassVar[str] = "stage33"


Stage33ChildProp = ObjectProperty.create_from_base("Stage33ChildProp", Stage33Ontology)
Stage33BestFriendProp = ObjectProperty.create_from_base(
    "Stage33BestFriendProp", Stage33Ontology
)
Stage33PetProp = ObjectProperty.create_from_base("Stage33PetProp", Stage33Ontology)
Stage33BreedProp = DatatypeProperty.create_from_base(
    "Stage33BreedProp", Stage33Ontology
)


@Stage33Ontology.irirefs()
class Stage33Node(GraphBaseModel):
    pass


@Stage33Ontology.irirefs(
    children=Stage33ChildProp,
    best_friend=Stage33BestFriendProp,
)
class Stage33Holder(GraphBaseModel):
    children: list[Stage33Node] = []
    best_friend: Stage33Node | None = None


@Stage33Ontology.irirefs(children=Stage33ChildProp)
class Stage33ComputedHolder(GraphBaseModel):
    _children: list[Stage33Node] = PrivateAttr(default_factory=list)

    @computed_field(return_type=list[Stage33Node])
    @property
    def children(self) -> list[Stage33Node]:
        return self._children

    @children.setter
    def children(self, value: list[Stage33Node]):
        self._children = value or []


@Stage33Ontology.irirefs()
class Stage33Cat(GraphBaseModel):
    pass


@Stage33Ontology.irirefs(breed=Stage33BreedProp)
class Stage33Dog(GraphBaseModel):
    breed: str | None = None


@Stage33Ontology.irirefs(pet=Stage33PetProp)
class Stage33UnionHolder(GraphBaseModel):
    pet: Stage33Cat | Stage33Dog | None = None


def test_stage33_pull_object_properties_route_through_codec_not_shape_helper(
    monkeypatch,
):
    calls = {"object": 0}
    original_decode = ogm_codecs.ObjectReferenceCodec.decode_pulled_values

    def wrapped_decode(self, spec, raw_values, **kwargs):
        calls["object"] += 1
        return original_decode(self, spec, raw_values, **kwargs)

    monkeypatch.setattr(
        ogm_codecs.ObjectReferenceCodec, "decode_pulled_values", wrapped_decode
    )
    assert not hasattr(ogm_utils, "shape_object_property")

    KnowledgeGraph.clear_object_lookup()
    holder_iri = "https://example.org/stage33/holder"
    child_1_iri = "https://example.org/stage33/child-1"
    child_2_iri = "https://example.org/stage33/child-2"

    g = Graph()
    g.add((URIRef(holder_iri), RDF.type, URIRef(Stage33Holder.rdf_type)))
    g.add((URIRef(child_1_iri), RDF.type, URIRef(Stage33Node.rdf_type)))
    g.add((URIRef(child_2_iri), RDF.type, URIRef(Stage33Node.rdf_type)))
    g.add(
        (
            URIRef(holder_iri),
            URIRef(Stage33ChildProp.predicate_iri),
            URIRef(child_1_iri),
        )
    )
    g.add(
        (
            URIRef(holder_iri),
            URIRef(Stage33ChildProp.predicate_iri),
            URIRef(child_2_iri),
        )
    )
    g.add(
        (
            URIRef(holder_iri),
            URIRef(Stage33BestFriendProp.predicate_iri),
            URIRef(child_1_iri),
        )
    )

    pulled = Stage33Holder.pull_from_kg(
        holder_iri,
        RdflibClient(g),
        recursive_depth=0,
    )[0]

    assert calls["object"] >= 2
    assert {child.instance_iri for child in pulled.children} == {
        child_1_iri,
        child_2_iri,
    }
    assert pulled.best_friend is not None
    assert pulled.best_friend.instance_iri == child_1_iri


def test_stage33_pull_computed_object_property_preserves_container_shape():
    assert not hasattr(ogm_utils, "shape_object_property")
    KnowledgeGraph.clear_object_lookup()
    holder_iri = "https://example.org/stage33/computed-holder"
    child_iri = "https://example.org/stage33/computed-child"

    g = Graph()
    g.add((URIRef(holder_iri), RDF.type, URIRef(Stage33ComputedHolder.rdf_type)))
    g.add((URIRef(child_iri), RDF.type, URIRef(Stage33Node.rdf_type)))
    g.add(
        (URIRef(holder_iri), URIRef(Stage33ChildProp.predicate_iri), URIRef(child_iri))
    )

    pulled = Stage33ComputedHolder.pull_from_kg(
        holder_iri,
        RdflibClient(g),
        recursive_depth=0,
    )[0]

    assert isinstance(pulled.children, list)
    assert len(pulled.children) == 1
    assert pulled.children[0].instance_iri == child_iri


def test_stage33_pull_object_union_preserves_shallow_target_type():
    KnowledgeGraph.clear_object_lookup()
    holder_iri = "https://example.org/stage33/union-holder"
    dog_iri = "https://example.org/stage33/dog"

    g = Graph()
    g.add((URIRef(holder_iri), RDF.type, URIRef(Stage33UnionHolder.rdf_type)))
    g.add((URIRef(dog_iri), RDF.type, URIRef(Stage33Dog.rdf_type)))
    g.add((URIRef(holder_iri), URIRef(Stage33PetProp.predicate_iri), URIRef(dog_iri)))

    pulled = Stage33UnionHolder.pull_from_kg(
        holder_iri,
        RdflibClient(g),
        recursive_depth=0,
    )[0]

    assert isinstance(pulled.pet, Stage33Dog)
    assert pulled.pet.instance_iri == dog_iri
    assert pulled.pet._state == ObjectState.SHALLOW


def test_stage33_pull_object_union_recurses_through_concrete_target_type():
    KnowledgeGraph.clear_object_lookup()
    holder_iri = "https://example.org/stage33/union-holder-recursive"
    dog_iri = "https://example.org/stage33/dog-recursive"

    g = Graph()
    g.add((URIRef(holder_iri), RDF.type, URIRef(Stage33UnionHolder.rdf_type)))
    g.add((URIRef(dog_iri), RDF.type, URIRef(Stage33Dog.rdf_type)))
    g.add((URIRef(holder_iri), URIRef(Stage33PetProp.predicate_iri), URIRef(dog_iri)))
    g.add((URIRef(dog_iri), URIRef(Stage33BreedProp.predicate_iri), URIRef("akita")))

    pulled = Stage33UnionHolder.pull_from_kg(
        holder_iri,
        RdflibClient(g),
        recursive_depth=1,
    )[0]

    assert isinstance(pulled.pet, Stage33Dog)
    assert pulled.pet.instance_iri == dog_iri
    assert pulled.pet.breed == "akita"
    assert pulled.pet._state == ObjectState.LOADED
