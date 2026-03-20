from __future__ import annotations

import inspect
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from fractions import Fraction
from xml.dom.minidom import Document

from pydantic import BaseModel
from rdflib import Graph, Literal
from rdflib.namespace import Namespace, OWL, RDF, XSD

import grafico.akg.ogm.utils as ogm_utils
from grafico.akg.ogm import BaseOntology, DatatypeProperty, ObjectProperty
from grafico.akg.ogm.core import GraphBaseProperty


def test_stage43b_cast_python_to_xsd_uses_explicit_public_mapping():
    assert not hasattr(ogm_utils, "_PY_TO_XSD_RULES")

    expected = {
        str: XSD.string,
        int: XSD.integer,
        float: XSD.double,
        bool: XSD.boolean,
        Decimal: XSD.decimal,
        datetime: XSD.dateTime,
        date: XSD.date,
        time: XSD.time,
        timedelta: XSD.dayTimeDuration,
        Fraction: OWL.rational,
        Document: RDF.XMLLiteral,
    }

    for python_type, datatype in expected.items():
        assert ogm_utils.cast_python_to_xsd(python_type) == datatype

    assert ogm_utils.cast_python_to_xsd(list) is None


class Stage43b2Ontology(BaseOntology):
    namespace = "stage43b2_cleanup"


def test_stage43b2_property_classes_do_not_need_custom_metaclass():
    assert type(GraphBaseProperty) is type(BaseModel)

    class Stage43b2ObjectProperty(ObjectProperty):
        rdfs_isDefinedBy = Stage43b2Ontology

    class Stage43b2DatatypeProperty(DatatypeProperty):
        rdfs_isDefinedBy = Stage43b2Ontology

    dynamic_object_prop = Stage43b2ObjectProperty.create_from_base(
        "Stage43b2DynamicObjectProperty",
        Stage43b2Ontology,
    )
    dynamic_data_prop = Stage43b2DatatypeProperty.create_from_base(
        "Stage43b2DynamicDataProperty",
        Stage43b2Ontology,
    )

    term_namespace = Namespace(f"{Stage43b2Ontology.namespace_iri}/")
    expected_object_iri = str(term_namespace["Stage43b2ObjectProperty"])
    expected_data_iri = str(term_namespace["stage43b2DatatypeProperty"])

    assert Stage43b2ObjectProperty.predicate_iri == expected_object_iri
    assert Stage43b2DatatypeProperty.predicate_iri == expected_data_iri
    assert dynamic_object_prop.predicate_iri != Stage43b2ObjectProperty.predicate_iri
    assert dynamic_data_prop.predicate_iri != Stage43b2DatatypeProperty.predicate_iri

    assert not hasattr(Stage43b2ObjectProperty, "_domain_range_map")
    assert not hasattr(Stage43b2DatatypeProperty, "_domain_range_map")
    assert not hasattr(dynamic_object_prop, "_domain_range_map")
    assert not hasattr(dynamic_data_prop, "_domain_range_map")

    assert (
        Stage43b2Ontology.object_property_lookup[Stage43b2ObjectProperty.predicate_iri]
        is Stage43b2ObjectProperty
    )
    assert (
        Stage43b2Ontology.data_property_lookup[Stage43b2DatatypeProperty.predicate_iri]
        is Stage43b2DatatypeProperty
    )
    assert (
        Stage43b2Ontology.object_property_lookup[dynamic_object_prop.predicate_iri]
        is dynamic_object_prop
    )
    assert (
        Stage43b2Ontology.data_property_lookup[dynamic_data_prop.predicate_iri]
        is dynamic_data_prop
    )


def test_stage43b2_datatype_restriction_uses_rdflib_collection(monkeypatch):
    calls = {"count": 0}
    original = Graph.collection

    def wrapped(self, uri):
        calls["count"] += 1
        return original(self, uri)

    monkeypatch.setattr(Graph, "collection", wrapped)

    class _GtConstraint:
        gt = 0

    class _LtConstraint:
        lt = 10

    g = Graph()
    restriction = ogm_utils.create_owl_datatype_restriction(
        g,
        XSD.integer,
        [_GtConstraint(), _LtConstraint()],
    )

    assert calls["count"] == 1
    restrictions = g.value(restriction, OWL.withRestrictions)
    assert restrictions is not None
    assert g.value(g.value(restrictions, RDF.rest), RDF.rest) == RDF.nil


def test_stage43b2_data_one_of_uses_rdflib_collection(monkeypatch):
    calls = {"count": 0}
    original = Graph.collection

    def wrapped(self, uri):
        calls["count"] += 1
        return original(self, uri)

    monkeypatch.setattr(Graph, "collection", wrapped)

    g = Graph()
    data_range = ogm_utils.create_owl_data_one_of(g, [True, False, True])

    assert calls["count"] == 1
    one_of = g.value(data_range, OWL.oneOf)
    assert one_of is not None
    assert set(g.items(one_of)) == {Literal(True), Literal(False)}


def test_stage43d_union_helper_uses_graph_collection(monkeypatch):
    calls = {"count": 0}
    original = Graph.collection

    def wrapped(self, uri):
        calls["count"] += 1
        return original(self, uri)

    monkeypatch.setattr(Graph, "collection", wrapped)

    g = Graph()
    node = ogm_utils.build_owl_union_node(
        g,
        [XSD.string, XSD.integer],
        is_datatype=True,
    )

    assert calls["count"] == 1
    head = g.value(node, OWL.unionOf)
    assert head is not None
    assert list(g.items(head)) == [XSD.string, XSD.integer]


def test_stage43b2_to_set_is_explicit_container_shaper():
    source = inspect.getsource(ogm_utils.to_set)
    assert "np.ndarray" not in source
    assert "numpy" not in source

    token = object()

    assert ogm_utils.to_set(None) == set()
    assert ogm_utils.to_set(0) == set()
    assert ogm_utils.to_set(False) == set()
    assert ogm_utils.to_set("") == set()
    assert ogm_utils.to_set("alpha") == {"alpha"}
    assert ogm_utils.to_set(("a", "b")) == {"a", "b"}
    assert ogm_utils.to_set(token) == {token}
