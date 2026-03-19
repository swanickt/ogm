from __future__ import annotations

from datetime import date, datetime, time, timedelta
from decimal import Decimal
from fractions import Fraction
from xml.dom.minidom import Document

from rdflib.namespace import OWL, RDF, XSD

import grafico.akg.ogm.utils as ogm_utils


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
