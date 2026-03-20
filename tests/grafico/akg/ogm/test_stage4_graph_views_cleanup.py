from __future__ import annotations

import inspect
from typing import ClassVar

import pytest
from rdflib import BNode, Literal, URIRef
from rdflib.namespace import RDF, RDFS

import grafico.akg.ogm.graph_views as ogm_graph_views
from grafico.akg.ogm import BaseOntology


class Stage43b2GraphViewsOntology(BaseOntology):
    base_url: ClassVar[str] = "https://example.org/"
    namespace: ClassVar[str] = "stage43b2_graph_views"


class _BrokenTerm:
    def toPython(self) -> object:
        raise ValueError("boom")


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


def test_stage43b2_graph_views_extract_rdfs_values_uses_graph_objects(monkeypatch):
    subject_iri = "https://example.org/stage43b2_graph_views/node"
    g = ogm_graph_views.build_subject_graph_from_mapping(
        {
            "rdfs_label": {"label-a", "label-b"},
            "rdfs_comment": {"comment-a"},
        },
        subject_iri,
        {},
        f"{Stage43b2GraphViewsOntology.namespace_iri}/Node",
    )

    subject = URIRef(subject_iri)
    calls: list[tuple[object, object, bool]] = []
    original = g.objects

    def wrapped(subject=None, predicate=None, unique=False):
        calls.append((subject, predicate, unique))
        yield from original(subject, predicate, unique)

    monkeypatch.setattr(g, "objects", wrapped)

    extracted = ogm_graph_views.extract_field_values_from_subject_graph(
        g,
        subject_iri,
        {},
    )

    assert extracted["rdfs_label"] == {"label-a", "label-b"}
    assert extracted["rdfs_comment"] == {"comment-a"}
    assert calls == [
        (subject, RDFS.label, False),
        (subject, RDFS.comment, False),
    ]


def test_stage43b2_graph_views_extract_rdfs_values_propagates_term_errors(
    monkeypatch,
):
    g = ogm_graph_views.Graph()

    def wrapped(subject=None, predicate=None, unique=False):
        if predicate == RDFS.label:
            yield _BrokenTerm()
            return
        if False:
            yield None

    monkeypatch.setattr(g, "objects", wrapped)

    with pytest.raises(ValueError, match="boom"):
        ogm_graph_views.extract_field_values_from_subject_graph(
            g,
            "https://example.org/stage43b2_graph_views/node",
            {},
        )


def test_stage43b2_scope_graph_for_depth_uses_predicate_objects(monkeypatch):
    subject_iri = "https://example.org/stage43b2_graph_views/node"
    child_iri = "https://example.org/stage43b2_graph_views/child"
    bnode_object = BNode()
    predicate = URIRef("https://example.org/stage43b2_graph_views/rel")
    nested_predicate = URIRef("https://example.org/stage43b2_graph_views/nested")
    g = ogm_graph_views.Graph()

    subject = URIRef(subject_iri)
    child = URIRef(child_iri)
    g.add((subject, predicate, child))
    g.add((subject, nested_predicate, bnode_object))
    g.add((bnode_object, nested_predicate, Literal("leaf")))

    calls: list[tuple[object, bool]] = []
    original = g.predicate_objects

    def wrapped(subject=None, unique=False):
        calls.append((subject, unique))
        yield from original(subject, unique)

    monkeypatch.setattr(g, "predicate_objects", wrapped)

    scoped = ogm_graph_views.scope_graph_for_depth(g, subject_iri, 0)

    assert (subject, predicate, child) in scoped
    assert (subject, nested_predicate, bnode_object) in scoped
    assert (bnode_object, nested_predicate, Literal("leaf")) in scoped
    assert calls == [(subject, False)]
