"""
Auto-generated Pydantic/OGM models from OWL ontologies or RDF Knowledge Graph
Generated from input file: datatypes_test
Generated (UTC): 2025-07-22T20:14:11.217294+00:00

Ontologies:
  - test: http://example.org/test
"""

from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import Field

from grafico.akg.ogm import (
    BaseOntology,
    DatatypeProperty,
    GraphBaseModel,
    ObjectProperty,
)

# ==========================================================================================
#                                       ONTOLOGIES
# ==========================================================================================


class test(BaseOntology):
    base_url = "http://example.org/"
    namespace = "test"


# ==========================================================================================
#                                OBJECT PROPERTIES
# ==========================================================================================


class hasFriend(ObjectProperty):
    rdfs_isDefinedBy = test


# ==========================================================================================
#                               DATATYPE PROPERTIES
# ==========================================================================================


class propToken(DatatypeProperty):
    rdfs_isDefinedBy = test


class propShort(DatatypeProperty):
    rdfs_isDefinedBy = test


class propUnsignedLong(DatatypeProperty):
    rdfs_isDefinedBy = test


class propUnsignedByte(DatatypeProperty):
    rdfs_isDefinedBy = test


class propLangEn(DatatypeProperty):
    rdfs_isDefinedBy = test


class propLangFr(DatatypeProperty):
    rdfs_isDefinedBy = test


class propTime(DatatypeProperty):
    rdfs_isDefinedBy = test


class propNonNegativeInteger(DatatypeProperty):
    rdfs_isDefinedBy = test


class propString(DatatypeProperty):
    rdfs_isDefinedBy = test


class age(DatatypeProperty):
    rdfs_isDefinedBy = test


class propLong(DatatypeProperty):
    rdfs_isDefinedBy = test


class propDate(DatatypeProperty):
    rdfs_isDefinedBy = test


class propNonPositiveInteger(DatatypeProperty):
    rdfs_isDefinedBy = test


class propHTMLFragment(DatatypeProperty):
    rdfs_isDefinedBy = test


class propByte(DatatypeProperty):
    rdfs_isDefinedBy = test


class propBoolTrue(DatatypeProperty):
    rdfs_isDefinedBy = test


class propXMLLiteral(DatatypeProperty):
    rdfs_isDefinedBy = test


class hasRating(DatatypeProperty):
    rdfs_isDefinedBy = test
    rdfs_label_clz = {"hasRating"}


class propNorm(DatatypeProperty):
    rdfs_isDefinedBy = test


class hasAge(DatatypeProperty):
    rdfs_isDefinedBy = test


class propURI(DatatypeProperty):
    rdfs_isDefinedBy = test


class propFloat(DatatypeProperty):
    rdfs_isDefinedBy = test


class hasPriority(DatatypeProperty):
    rdfs_isDefinedBy = test
    rdfs_label_clz = {"hasPriority"}


class propInteger(DatatypeProperty):
    rdfs_isDefinedBy = test


class propBoolFalse(DatatypeProperty):
    rdfs_isDefinedBy = test


class propBase64(DatatypeProperty):
    rdfs_isDefinedBy = test


class propPositiveInteger(DatatypeProperty):
    rdfs_isDefinedBy = test


class propDateTime(DatatypeProperty):
    rdfs_isDefinedBy = test


class propInt(DatatypeProperty):
    rdfs_isDefinedBy = test


class hasStatus(DatatypeProperty):
    rdfs_isDefinedBy = test
    rdfs_label_clz = {"hasStatus"}


class propDouble(DatatypeProperty):
    rdfs_isDefinedBy = test


class hasStatus_2(DatatypeProperty):
    rdfs_isDefinedBy = test
    rdfs_label_clz = {"hasStatus2"}


class hasStatus_3(DatatypeProperty):
    rdfs_isDefinedBy = test
    rdfs_label_clz = {"hasStatus3"}


class propUnsignedInt(DatatypeProperty):
    rdfs_isDefinedBy = test


class propDecimal(DatatypeProperty):
    rdfs_isDefinedBy = test


class propUnsignedShort(DatatypeProperty):
    rdfs_isDefinedBy = test


class propNegativeInteger(DatatypeProperty):
    rdfs_isDefinedBy = test


class email(DatatypeProperty):
    rdfs_isDefinedBy = test


# ==========================================================================================
#                                  CLASSES AND INSTANCES
# ==========================================================================================


class Color(GraphBaseModel):
    """
    Enumeration Members:
      - http://example.org/test#Red
      - http://example.org/test#Green
      - http://example.org/test#Blue
    """

    rdfs_isDefinedBy = test
    rdfs_label_clz = {"Color"}


class BaseColor(GraphBaseModel):
    rdfs_isDefinedBy = test


@test.irirefs(email=email)
class ValidEmail(GraphBaseModel):
    email: list[
        Annotated[
            str,
            Field(pattern="^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"),
        ]
    ] = []


@test.irirefs(age=age)
class Adult(GraphBaseModel):
    """
    Extra Metadata/Annotations/Semantics for Adult:
        Unsupported OWL Restrictions (documented for reference):
            Property 'age':
                - owl:someValuesFrom: int
    """

    age: list[int] = []


@test.irirefs(
    propString=propString,
    propNorm=propNorm,
    propToken=propToken,
    propLangEn=propLangEn,
    propLangFr=propLangFr,
    propURI=propURI,
    propBoolTrue=propBoolTrue,
    propBoolFalse=propBoolFalse,
    propDecimal=propDecimal,
    propFloat=propFloat,
    propDouble=propDouble,
    propInteger=propInteger,
    propInt=propInt,
    propLong=propLong,
    propShort=propShort,
    propByte=propByte,
    propUnsignedLong=propUnsignedLong,
    propUnsignedInt=propUnsignedInt,
    propUnsignedShort=propUnsignedShort,
    propUnsignedByte=propUnsignedByte,
    propPositiveInteger=propPositiveInteger,
    propNonNegativeInteger=propNonNegativeInteger,
    propNegativeInteger=propNegativeInteger,
    propNonPositiveInteger=propNonPositiveInteger,
    propDateTime=propDateTime,
    propDate=propDate,
    propTime=propTime,
    propBase64=propBase64,
    propXMLLiteral=propXMLLiteral,
    propHTMLFragment=propHTMLFragment,
)
class Resource(GraphBaseModel):
    propString: list[str] = []
    propNorm: list[str] = []
    propToken: list[str] = []
    propLangEn: list[str] = []
    propLangFr: list[str] = []
    propURI: list[str] = []
    propBoolTrue: list[bool] = []
    propBoolFalse: list[bool] = []
    propDecimal: list[float] = []
    propFloat: list[float] = []
    propDouble: list[float] = []
    propInteger: list[int] = []
    propInt: list[int] = []
    propLong: list[int] = []
    propShort: list[int] = []
    propByte: list[int] = []
    propUnsignedLong: list[int] = []
    propUnsignedInt: list[int] = []
    propUnsignedShort: list[int] = []
    propUnsignedByte: list[int] = []
    propPositiveInteger: list[int] = []
    propNonNegativeInteger: list[int] = []
    propNegativeInteger: list[int] = []
    propNonPositiveInteger: list[int] = []
    propDateTime: list[str] = []
    propDate: list[str] = []
    propTime: list[str] = []
    propBase64: list[str] = []
    propXMLLiteral: list[str] = []
    propHTMLFragment: list[str] = []


@test.irirefs(hasRating=hasRating)
class Review(GraphBaseModel):
    hasRating: list[Annotated[Literal[1, 2, 3], Field(gt=0, lt=5)]] = []


@test.irirefs(
    hasAge=hasAge,
    hasFriend=hasFriend,
    propBoolTrue=propBoolTrue,
    propString=propString,
)
class Person(GraphBaseModel):
    hasAge: list[Annotated[int, Field(ge=0, le=150)]] = []
    hasFriend: list[Person] = []
    propBoolTrue: list[bool] = []
    propString: list[str] = []


@test.irirefs(
    hasPriority=hasPriority,
    hasStatus=hasStatus,
    hasStatus_2=hasStatus_2,
    hasStatus_3=hasStatus_3,
)
class Task(GraphBaseModel):
    hasPriority: list[Literal[1, 2, 3]] = []
    hasStatus: list[Union[str, int]] = []
    hasStatus_2: list[Literal["new", "in-progress", "closed"]] = []
    hasStatus_3: list[Literal["low", "medium", "high"]] = []


Blue = BaseColor(
    instance_iri="http://example.org/test#Blue",
    rdfs_label={"Blue"},
)

Red = BaseColor(
    instance_iri="http://example.org/test#Red",
    rdfs_label={"Red"},
)

Green = BaseColor(
    instance_iri="http://example.org/test#Green",
    rdfs_label={"Green"},
)

Resource1 = Resource(
    instance_iri="http://example.org/test#Resource1",
    propString=["Hello, world!"],
    propNorm=["  trimmed  "],
    propToken=["token_value"],
    propLangEn=["colour"],
    propLangFr=["couleur"],
    propURI=["http://example.org/foobar"],
    propBoolTrue=[True],
    propBoolFalse=[False],
    propDecimal=[3.1415926535],
    propFloat=[2.71828],
    propDouble=[1.2345678901234567],
    propInteger=[42],
    propInt=[-7],
    propLong=[9000000000000000000],
    propShort=[123],
    propByte=[127],
    propUnsignedLong=[9000000000000000000],
    propUnsignedInt=[4294967295],
    propUnsignedShort=[65535],
    propUnsignedByte=[255],
    propPositiveInteger=[5],
    propNonNegativeInteger=[0],
    propNegativeInteger=[-5],
    propNonPositiveInteger=[0],
    propDateTime=["2025-06-16 19:20:30"],
    propDate=["2025-06-16"],
    propTime=["19:20:30"],
    propBase64=["b'Hello world'"],
    propXMLLiteral=["<note><to>User</to><from>Bot</from></note>"],
    propHTMLFragment=["<p>Hello <b>world</b>!</p>"],
)

Alice = Person(
    instance_iri="http://example.org/test#Alice",
    hasAge=[30],
    propBoolTrue=[False],
    propString=["Alice in Wonderland"],
)

Bob = Person(
    instance_iri="http://example.org/test#Bob",
    hasFriend=[Alice],
    hasAge=[28],
)
