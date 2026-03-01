from __future__ import annotations

from typing import Annotated

from pydantic import Field

from grafico.akg.ogm import BaseOntology, DatatypeProperty, GraphBaseModel


class ontofruit(BaseOntology):
    """
    Date: 2025-06-10T11:07:07.534429
    """

    base_url = "https://www.theworldavatar.com/kg/"
    namespace = "ontofruit"
    rdfs_comment = {"An ontology to represent fruits."}
    owl_versionInfo = "1.0.0"


class color(DatatypeProperty):
    rdfs_isDefinedBy = ontofruit


class averageWeight(DatatypeProperty):
    rdfs_isDefinedBy = ontofruit


class seedCount(DatatypeProperty):
    rdfs_isDefinedBy = ontofruit


class variety(DatatypeProperty):
    rdfs_isDefinedBy = ontofruit


class acidityLevel(DatatypeProperty):
    rdfs_isDefinedBy = ontofruit


class isEdible(DatatypeProperty):
    rdfs_isDefinedBy = ontofruit


class segmentCount(DatatypeProperty):
    rdfs_isDefinedBy = ontofruit


@ontofruit.irirefs(
    color=color,
    averageWeight=averageWeight,
)
class Fruit(GraphBaseModel):
    rdfs_comment_clz = {"A class representing all types of fruits."}
    color: Annotated[list[str], Field(min_length=1)]
    averageWeight: list[float] = []


@ontofruit.irirefs(acidityLevel=acidityLevel)
class Citrus(Fruit):
    rdfs_comment_clz = {"A subclass of Fruit representing citrus fruits."}
    acidityLevel: list[float] = []


@ontofruit.irirefs(isEdible=isEdible)
class Berry(Fruit):
    rdfs_comment_clz = {"A subclass of Fruit representing berries."}
    isEdible: list[bool] = []


@ontofruit.irirefs(variety=variety)
class Apple(Fruit):
    rdfs_comment_clz = {"A subclass of Fruit representing apples."}
    variety: list[str] = []


@ontofruit.irirefs(segmentCount=segmentCount)
class Orange(Citrus):
    rdfs_comment_clz = {"A subclass of Citrus representing oranges."}
    segmentCount: list[int] = []


@ontofruit.irirefs(seedCount=seedCount)
class Strawberry(Berry):
    rdfs_comment_clz = {"A subclass of Berry representing strawberries."}
    seedCount: list[int] = []
