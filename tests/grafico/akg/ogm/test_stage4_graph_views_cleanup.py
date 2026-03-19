from __future__ import annotations

import inspect
from typing import ClassVar

from rdflib import Literal, URIRef
from rdflib.namespace import RDF, RDFS

import grafico.akg.ogm.graph_views as ogm_graph_views
from grafico.akg.ogm import BaseOntology


class Stage43b2GraphViewsOntology(BaseOntology):
    base_url: ClassVar[str] = "https://example.org/"
    namespace: ClassVar[str] = "stage43b2_graph_views"


def test_stage43b2_graph_views_rdfs_values_do_not_use_to_set():
    source = inspect.getsource(ogm_graph_views.build_subject_graph_from_mapping)
    assert "to_set(" not in source

    subject_iri = "https://example.org/stage43b2_graph_views/node"
    g = ogm_graph_views.build_subject_graph_from_mapping(
        {
            "rdfs_label": "single label",
            "rdfs_comment": ("comment-a", "comment-b"),
        },
        subject_iri,
        {},
        f"{Stage43b2GraphViewsOntology.namespace_iri}/Node",
    )

    subject = URIRef(subject_iri)
    assert (
        subject,
        RDF.type,
        URIRef(f"{Stage43b2GraphViewsOntology.namespace_iri}/Node"),
    ) in g
    assert (subject, RDFS.label, Literal("single label")) in g
    assert set(g.objects(subject, RDFS.comment)) == {
        Literal("comment-a"),
        Literal("comment-b"),
    }
