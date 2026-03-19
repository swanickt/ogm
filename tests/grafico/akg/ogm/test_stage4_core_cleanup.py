from __future__ import annotations

from typing import ClassVar

from rdflib import URIRef
from rdflib.namespace import RDF

import grafico.akg.ogm.utils as ogm_utils
from grafico.akg.ogm import BaseOntology, GraphBaseModel, ObjectProperty


class Stage43b2CoreOntology(BaseOntology):
    base_url: ClassVar[str] = "https://example.org/"
    namespace: ClassVar[str] = "stage43b2_core"


Stage43b2ChildProp = ObjectProperty.create_from_base(
    "Stage43b2ChildProp",
    Stage43b2CoreOntology,
)


@Stage43b2CoreOntology.irirefs(child=Stage43b2ChildProp)
class Stage43b2CoreNode(GraphBaseModel):
    child: "Stage43b2CoreNode | None" = None


@Stage43b2CoreOntology.irirefs(children=Stage43b2ChildProp)
class Stage43b2CoreHolder(GraphBaseModel):
    children: list[Stage43b2CoreNode] = []


def test_stage43b2_materialize_graph_object_recursion_does_not_use_to_set(
    monkeypatch,
):
    def _raise_on_to_set(_value):
        raise AssertionError(
            "_materialize_graph should normalize object fields locally"
        )

    monkeypatch.setattr(ogm_utils, "to_set", _raise_on_to_set)

    child = Stage43b2CoreNode()
    parent = Stage43b2CoreNode(child=child)

    g = parent._materialize_graph(recursive_depth=1)

    assert (
        URIRef(parent.instance_iri),
        URIRef(Stage43b2ChildProp.predicate_iri),
        URIRef(child.instance_iri),
    ) in g
    assert (
        URIRef(child.instance_iri),
        RDF.type,
        URIRef(Stage43b2CoreNode.rdf_type),
    ) in g


def test_stage43b2_update_according_to_fetch_object_fields_do_not_use_to_set(
    monkeypatch,
):
    child = Stage43b2CoreNode()
    holder = Stage43b2CoreHolder(children=[child])
    holder._latest_cache_graph = holder._materialize_graph(0)

    def _raise_on_to_set(_value):
        raise AssertionError(
            "_update_according_to_fetch should normalize object fields locally"
        )

    monkeypatch.setattr(ogm_utils, "to_set", _raise_on_to_set)

    holder._update_according_to_fetch(
        {"children": [child]},
        flag_connect_object=False,
        force_overwrite_local=False,
    )

    assert [obj.instance_iri for obj in holder.children] == [child.instance_iri]
