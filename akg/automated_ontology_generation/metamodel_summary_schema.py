"""
LLM-Facing Summary Models for Metamodel (TBox Snapshot)
======================================================
This module defines compact Pydantic models that summarize a post-processed `akg.parser`
metamodel (classes, properties, and ontology metadata) for use in LLM prompts and tool calls.

Key Concepts & Purpose:
-----------------------
- Provides a token-efficient view of the metamodel for the LLM.
- Serves as the ground truth summary the patch agent reads before proposing additive changes.

Main Components:
----------------
- **ClassSummary**: Lean summary of an existing class/type in the knowledge base.
- **ObjectPropertySummary***: Lean summary of an existing object property in the knowledge base.
- **DatatypePropertySummary**: Lean summary of an existing datatype property in the knowledge base.
- **OntologySummary**: Lean summary of metadata for a single ontology in the knowledge base.
- **MetamodelSummary**: Lean summary of all TBox elements in the knowledge base.

Intended Use:
-------------
Serialize an instance of `MetamodelSummary` (e.g., via `.model_dump()`) and pass it to the LLM as part of the patch workflow.
"""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, ConfigDict, Field

# ==========================================================
# ==================== Summary Containers ==================
# ==========================================================


class ObjectPropertySummary(BaseModel):
    """
    Summary of an object property in the knowledge base.
    """

    name: str
    ontology: str = Field(
        ..., description="Name of the ontology this property belongs to"
    )
    domains: List[str] = Field(default_factory=list)
    ranges: List[str] = Field(default_factory=list)
    comments: List[str] = Field(default_factory=list)
    is_transitive: bool = Field(
        default=False,
        description="True if the property is transitive (i.e. if A->B and B->C, then A->C)",
    )

    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"description": __doc__}
    )


class DatatypePropertySummary(BaseModel):
    """
    Summary of a datatype property in the knowledge base.
    """

    name: str
    ontology: str = Field(
        ..., description="Name of the ontology this property belongs to"
    )
    domains: List[str] = Field(default_factory=list)
    ranges: List[str] = Field(default_factory=list)
    comments: List[str] = Field(default_factory=list)

    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"description": __doc__}
    )


class ClassSummary(BaseModel):
    """
    Summary of a class/type in the knowledge base.
    """

    name: str
    ontology: str = Field(..., description="Name of the ontology this class belongs to")
    superclasses: List[str] = Field(default_factory=list)
    comments: List[str] = Field(default_factory=list)

    object_properties: List[str] = Field(default_factory=list)
    datatype_properties: List[str] = Field(default_factory=list)
    restricted_properties: List[str] = Field(
        default_factory=list,
        description="Properties for which this class has class‑specific restrictions",
    )

    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"description": __doc__}
    )


class OntologySummary(BaseModel):
    """
    Summary of a single ontology in the knowledge base.
    """

    name: str
    comments: List[str] = Field(default_factory=list)
    labels: List[str] = Field(default_factory=list)

    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"description": __doc__}
    )


class MetamodelSummary(BaseModel):
    """
    Summary of all schema (TBox) elements in the knowledge base.
    """

    ontologies: List[OntologySummary]
    classes: List[ClassSummary]
    object_properties: List[ObjectPropertySummary]
    datatype_properties: List[DatatypePropertySummary]

    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"description": __doc__}
    )
