from __future__ import annotations

from typing import ClassVar

from pydantic import Field, PrivateAttr, computed_field

import grafico.akg.ogm.codecs as ogm_codecs
import grafico.akg.ogm.graph_views as ogm_graph_views
from grafico.akg.ogm import BaseOntology, GraphBaseModel, ObjectProperty


class Stage32bOntology(BaseOntology):
    base_url: ClassVar[str] = "https://example.org/"
    namespace: ClassVar[str] = "stage32b"


Stage32bChildProp = ObjectProperty.create_from_base(
    "Stage32bChildProp", Stage32bOntology
)
Stage32bBestFriendProp = ObjectProperty.create_from_base(
    "Stage32bBestFriendProp", Stage32bOntology
)
Stage32bPrimaryChildProp = ObjectProperty.create_from_base(
    "Stage32bPrimaryChildProp", Stage32bOntology
)


@Stage32bOntology.irirefs()
class Stage32bNode(GraphBaseModel):
    pass


@Stage32bOntology.irirefs(
    children=Stage32bChildProp,
    best_friend=Stage32bBestFriendProp,
)
class Stage32bHolder(GraphBaseModel):
    children: list[Stage32bNode] = []
    best_friend: Stage32bNode | None = None


@Stage32bOntology.irirefs(primary_child=Stage32bPrimaryChildProp)
class Stage32bDefaultHolder(GraphBaseModel):
    primary_child: Stage32bNode = Field(default_factory=Stage32bNode)


@Stage32bOntology.irirefs(children=Stage32bChildProp)
class Stage32bComputedHolder(GraphBaseModel):
    _children: list[Stage32bNode] = PrivateAttr(default_factory=list)

    @computed_field(return_type=list[Stage32bNode])
    @property
    def children(self) -> list[Stage32bNode]:
        return self._children

    @children.setter
    def children(self, value: list[Stage32bNode]):
        self._children = value or []


def test_stage32b_apply_object_property_routes_through_codec(monkeypatch):
    calls = {"object": 0}
    original_extract = ogm_codecs.ObjectReferenceCodec.extract_subject_value

    def wrapped_extract(self, g, subject, predicate, spec):
        calls["object"] += 1
        return original_extract(self, g, subject, predicate, spec)

    monkeypatch.setattr(
        ogm_codecs.ObjectReferenceCodec, "extract_subject_value", wrapped_extract
    )

    child_1 = Stage32bNode.shallow_construct("https://example.org/stage32b/child-1")
    child_2 = Stage32bNode.shallow_construct("https://example.org/stage32b/child-2")
    holder = Stage32bHolder()
    g = ogm_graph_views.build_subject_graph_from_mapping(
        {
            "children": [child_1, child_2],
            "best_friend": child_1,
        },
        holder.instance_iri,
        Stage32bHolder.get_field_specs(),
        Stage32bHolder.rdf_type,
    )

    holder._apply_subject_graph_to_local(g, flag_connect_object=False)

    assert calls["object"] >= 2
    assert {child.instance_iri for child in holder.children} == {
        child_1.instance_iri,
        child_2.instance_iri,
    }
    assert holder.best_friend is not None
    assert holder.best_friend.instance_iri == child_1.instance_iri


def test_stage32b_apply_computed_object_property_preserves_container_shape():
    child = Stage32bNode.shallow_construct("https://example.org/stage32b/child-only")
    holder = Stage32bComputedHolder()
    g = ogm_graph_views.build_subject_graph_from_mapping(
        {"children": [child]},
        holder.instance_iri,
        Stage32bComputedHolder.get_field_specs(),
        Stage32bComputedHolder.rdf_type,
    )

    holder._apply_subject_graph_to_local(g, flag_connect_object=False)

    assert isinstance(holder.children, list)
    assert len(holder.children) == 1
    assert holder.children[0].instance_iri == child.instance_iri


def test_stage32b_apply_missing_object_property_preserves_default_value():
    holder = Stage32bDefaultHolder()
    original_child = holder.primary_child
    g = ogm_graph_views.build_subject_graph_from_mapping(
        {},
        holder.instance_iri,
        Stage32bDefaultHolder.get_field_specs(),
        Stage32bDefaultHolder.rdf_type,
    )

    holder._apply_subject_graph_to_local(g, flag_connect_object=False)

    assert holder.primary_child is original_child
