from __future__ import annotations

from datetime import date, datetime, time, timedelta
from decimal import Decimal
from fractions import Fraction
from xml.dom.minidom import Document

from pydantic import BaseModel
from rdflib.namespace import OWL, RDF, XSD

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

    expected_object_iri = ogm_utils.construct_rdf_type(
        Stage43b2Ontology.namespace_iri,
        "Stage43b2ObjectProperty",
    )
    expected_data_iri = ogm_utils.construct_rdf_type(
        Stage43b2Ontology.namespace_iri,
        "stage43b2DatatypeProperty",
    )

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
