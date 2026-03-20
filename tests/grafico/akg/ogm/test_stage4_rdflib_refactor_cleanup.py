from __future__ import annotations

import inspect
from typing import ClassVar

import pytest
from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import Namespace

import grafico.akg.ogm.codecs as ogm_codecs
import grafico.akg.ogm.core as ogm_core
import grafico.akg.ogm.graph_views as ogm_graph_views
import grafico.akg.ogm.utils as ogm_utils
from grafico.akg.ogm import BaseOntology, DatatypeProperty, ObjectProperty
from grafico.akg.ogm.core import GraphBaseModel


class Stage43cRdflibOntology(BaseOntology):
    base_url: ClassVar[str] = "https://example.org/"
    namespace: ClassVar[str] = "stage43c_rdflib"


class Stage43cNode(GraphBaseModel):
    rdfs_isDefinedBy = Stage43cRdflibOntology


class Stage43cObjectProperty(ObjectProperty):
    rdfs_isDefinedBy = Stage43cRdflibOntology


class Stage43cDatatypeProperty(DatatypeProperty):
    rdfs_isDefinedBy = Stage43cRdflibOntology


Stage43cUnionProp = DatatypeProperty.create_from_base(
    "Stage43cUnionProp", Stage43cRdflibOntology
)


@Stage43cRdflibOntology.irirefs(value=Stage43cUnionProp)
class Stage43cUnionNode(GraphBaseModel):
    value: str | int | bool


def test_stage43c_utils_retire_redundant_namespace_and_literal_helpers():
    assert not hasattr(ogm_utils, "make_literal")
    assert not hasattr(ogm_utils, "check_valid_url")
    assert not hasattr(ogm_utils, "construct_namespace_iri")
    assert not hasattr(ogm_utils, "construct_rdf_type")
    assert not hasattr(ogm_utils, "init_instance_iri")


def test_stage43c_registration_uses_rdflib_namespace_primitives():
    term_namespace = Namespace(f"{Stage43cRdflibOntology.namespace_iri}/")

    assert not hasattr(ogm_core, "_namespace_iri_from_base")
    assert not hasattr(ogm_core, "_term_namespace")
    assert "construct_namespace_iri" not in inspect.getsource(
        ogm_core.BaseOntology.__pydantic_init_subclass__
    )
    assert "_namespace_iri_from_base" not in inspect.getsource(
        ogm_core.BaseOntology.__pydantic_init_subclass__
    )
    assert "_term_namespace" not in inspect.getsource(
        ogm_core.BaseOntology.__pydantic_init_subclass__
    )
    assert "construct_rdf_type" not in inspect.getsource(
        ogm_core.GraphBaseModel.__pydantic_init_subclass__
    )
    assert "construct_rdf_type" not in inspect.getsource(
        ogm_core.ObjectProperty.__init_subclass__
    )
    assert "construct_rdf_type" not in inspect.getsource(
        ogm_core.DatatypeProperty.__init_subclass__
    )

    assert Stage43cNode.rdf_type == str(term_namespace["Stage43cNode"])
    assert Stage43cObjectProperty.predicate_iri == str(
        term_namespace["Stage43cObjectProperty"]
    )
    assert Stage43cDatatypeProperty.predicate_iri == str(
        term_namespace["stage43cDatatypeProperty"]
    )
    assert Stage43cNode().instance_iri.startswith(f"{Stage43cNode.rdf_type}_")


def test_stage43c_builtin_owl_terms_use_rdflib_namespace_terms():
    assert not hasattr(ogm_core, "RDFS_BASE_URL")
    assert not hasattr(ogm_core, "RDF_BASE_URL")
    assert not hasattr(ogm_core, "XSD_BASE_URL")
    assert not hasattr(ogm_core, "OWL_BASE_URL")
    assert ogm_core.Owl.base_url == str(ogm_core.OWL)
    assert ogm_core.GraphBaseModel.rdf_type == str(ogm_core.OWL.Class)
    assert ogm_core.ObjectProperty.predicate_iri == str(ogm_core.OWL.ObjectProperty)
    assert ogm_core.TransitiveProperty.predicate_iri == str(
        ogm_core.OWL.TransitiveProperty
    )
    assert ogm_core.DatatypeProperty.predicate_iri == str(ogm_core.OWL.DatatypeProperty)


def test_stage43c_model_export_uses_shared_union_builder(monkeypatch):
    calls = []
    original = ogm_utils.build_owl_union_node

    def wrapped(g, items, *, is_datatype=False):
        calls.append((tuple(items), is_datatype))
        return original(g, items, is_datatype=is_datatype)

    monkeypatch.setattr(ogm_utils, "build_owl_union_node", wrapped)

    g = Stage43cUnionNode._export_to_owl(Graph())
    restriction = g.value(URIRef(Stage43cUnionNode.rdf_type), ogm_core.RDFS.subClassOf)
    union_node = g.value(restriction, ogm_core.OWL.onDataRange)
    expected_datatypes = {
        URIRef(iri)
        for iri in Stage43cUnionNode.get_field_spec("value").data_range_datatype_iris
    }

    assert len(calls) == 1
    assert calls[0][1] is True
    assert set(calls[0][0]) == expected_datatypes
    assert union_node is not None


def test_stage43c_scope_graph_for_depth_uses_graph_cbd(monkeypatch):
    subject_iri = "https://example.org/stage43c_rdflib/node"
    child_iri = "https://example.org/stage43c_rdflib/child"
    predicate = URIRef("https://example.org/stage43c_rdflib/rel")
    nested_predicate = URIRef("https://example.org/stage43c_rdflib/nested")
    subject = URIRef(subject_iri)
    child = URIRef(child_iri)
    bnode_object = BNode()
    g = Graph()

    g.add((subject, predicate, child))
    g.add((subject, nested_predicate, bnode_object))
    g.add((bnode_object, nested_predicate, Literal("leaf")))

    calls: list[URIRef] = []
    original = ogm_graph_views.Graph.cbd

    def wrapped(self, resource, *args, **kwargs):
        calls.append(resource)
        return original(self, resource, *args, **kwargs)

    monkeypatch.setattr(ogm_graph_views.Graph, "cbd", wrapped)

    scoped = ogm_graph_views.scope_graph_for_depth(g, subject_iri, 0)

    assert (subject, predicate, child) in scoped
    assert (subject, nested_predicate, bnode_object) in scoped
    assert (bnode_object, nested_predicate, Literal("leaf")) in scoped
    assert calls == [subject]


def test_stage43c_codecs_construct_literals_directly():
    assert "make_literal" not in inspect.getsource(
        ogm_codecs.LiteralValueCodec.encode_subject_value
    )
    assert "make_literal" not in inspect.getsource(
        ogm_codecs.TupleRdfListCodec.encode_list
    )
    assert "make_literal" not in inspect.getsource(
        ogm_codecs.NDArrayCodec.encode_subject_value
    )


def test_stage43c_iter_rdfs_values_surfaces_ambiguous_truthiness():
    class _AmbiguousTruthiness:
        def __bool__(self) -> bool:
            raise ValueError("ambiguous truthiness")

    value = _AmbiguousTruthiness()

    with pytest.raises(ValueError, match="ambiguous truthiness"):
        ogm_graph_views._iter_rdfs_values(value)


def test_stage43c_collect_diff_surfaces_graph_diff_failure(monkeypatch):
    assert not hasattr(ogm_core, "_raw_triple_set_graph_diff")
    assert not hasattr(ogm_core, "_graph_diff_with_explicit_fallback")

    node = Stage43cNode()
    node._latest_cache_graph = node._materialize_graph(0)
    node.rdfs_label = {"updated"}

    def _boom(_left, _right):
        raise ValueError("boom")

    monkeypatch.setattr(ogm_core, "graph_diff", _boom)

    with pytest.raises(ValueError, match="boom"):
        node._collect_diff_to_graph(Graph(), Graph(), 0)
