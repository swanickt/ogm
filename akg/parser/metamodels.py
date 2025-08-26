"""
Metamodel Data Structures for OGM Ontology Mapping
==================================================
This module defines the core Python dataclasses and validation logic for representing a parsed and post-processed
OWL ontology or RDF knowledge graph in memory, prior to code generation.

Key Concepts & Purpose:
-----------------------
- Encodes ontology classes, properties, datatypes, restrictions, instances, and metadata as strongly-typed Pydantic models.
- Enforces ontology and OWL structural rules at the model level using Pydantic validators.
- Serves as the fundamental "metamodel" used by downstream code generation (to OGM classes).

Main Components:
----------------
- **DatatypeFacet**: Represents an individual datatype facet (e.g., minInclusive, pattern).
- **DatatypeRestriction**: A restriction on a datatype, including allowed values (facets) and enumerations.
- **RestrictionNode**: Models a blank-node restriction on a property (e.g., OWL cardinalities, value restrictions).
- **TypeInfo**: Describes the type (class or datatype) for property ranges and restrictions.
- **PropertyInfo**: Stores metadata and OWL characteristics for a property (object or datatype), including range/domain, labels, and functional/transitive flags.
- **ClassInfo**: Describes a class with its name, IRI, inheritance (superclasses), associated properties, and restrictions.
- **InstanceInfo**: Represents an individual (ABox instance) with property values and references.
- **OntologyInfo**: Captures ontology-level metadata: names, namespaces, creators, version info, and custom annotations.
- **Metamodel**: The top-level container aggregating all ontologies, classes, properties, and instances.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Self, Set, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# ---- Datatype Restriction Support ----
class DatatypeFacet(BaseModel):
    facet: str  # e.g., "minInclusive", "pattern"
    value: Any  # e.g., 0, "[A-Z]"
    value_datatype: Optional[str] = None  # e.g., "xsd:integer"

    model_config = ConfigDict(
        validate_assignment=True
    )  # validate_assignment=True re-validates the instance every time it is mutated


class DatatypeRestriction(BaseModel):
    base: str  # e.g. "int"
    facets: List[DatatypeFacet] = Field(default_factory=list)
    # optional: Enumerated literals (for owl:oneOf on datatypes)
    literal_enumeration: Optional[List[Any]] = None

    model_config = ConfigDict(validate_assignment=True)


# ---- Restriction Node ----
class RestrictionNode(BaseModel):
    """
    Represents an OWL blank-node restriction, attached to a specific class.
    """

    on_property: str  # the local Python identifier for the property being restricted
    bnode_id: Optional[str] = None  # Blank node id for this restriction

    # Value restrictions
    some_values_from: Optional[Union[str, List[str]]] = None
    all_values_from: Optional[Union[str, List[str]]] = None
    has_value: Optional[Any] = None

    # Cardinality restrictions
    min_cardinality: Optional[int] = None  # must have at least this many fillers
    max_cardinality: Optional[int] = None  # must have at most this many fillers
    exact_cardinality: Optional[int] = None  # must have exactly this many fillers

    # Qualified cardinality restrictions
    min_qualified_cardinality: Optional[int] = None
    max_qualified_cardinality: Optional[int] = None
    exact_qualified_cardinality: Optional[int] = None
    qualified_cardinality_on_class: Optional[str] = None  # For onClass OR onDataRange

    # For datatype restrictions on property
    datatype_restriction: Optional[DatatypeRestriction] = None

    model_config = ConfigDict(validate_assignment=True)

    @field_validator("min_cardinality", "max_cardinality", "exact_cardinality")
    def _non_negative(cls, v, info):
        field_name = info.field_name
        if v is not None and v < 0:
            raise ValueError(f"{field_name} must be >= 0")
        return v

    @model_validator(mode="after")
    def _validate_cardinality_exclusivity(self):
        unqualified = any(
            [
                self.min_cardinality is not None,
                self.max_cardinality is not None,
                self.exact_cardinality is not None,
            ]
        )
        qualified = any(
            [
                self.min_qualified_cardinality is not None,
                self.max_qualified_cardinality is not None,
                self.exact_qualified_cardinality is not None,
            ]
        )

        if qualified and not self.qualified_cardinality_on_class:
            raise ValueError(
                "Qualified cardinality specified but no 'qualified_cardinality_on_class' given."
            )
        if unqualified and qualified:
            raise ValueError(
                "Cannot mix qualified and unqualified cardinalities in one RestrictionNode."
            )

        # Additional validation: exact cardinality conflicts
        if self.exact_cardinality is not None:
            if self.min_cardinality is not None or self.max_cardinality is not None:
                raise ValueError(
                    "Cannot specify exact_cardinality with min/max cardinality."
                )

        if self.exact_qualified_cardinality is not None:
            if (
                self.min_qualified_cardinality is not None
                or self.max_qualified_cardinality is not None
            ):
                raise ValueError(
                    "Cannot specify exact_qualified_cardinality with min/max qualified cardinality."
                )

        return self


# ---- Type Info ----
class TypeInfo(BaseModel):
    """
    Represents a datatype or class reference for a property or restriction.
    """

    name: str  # Python-friendly type name (e.g. "str", "int", "Employee")
    iri: Optional[str] = None  # Full IRI, if available
    is_datatype: bool = False  # True if this is an XSD/literal type
    # Only for datatypes
    datatype_restriction: Optional[DatatypeRestriction] = None

    model_config = ConfigDict(validate_assignment=True)


# ---- Property Info ----
class PropertyInfo(BaseModel):
    """
    Represents a property (object or datatype) with its metadata and any restrictions.
    """

    name: str  # Python attribute name (e.g. "hasAddress")
    iri: str  # Full IRI of the property

    # Property classification
    is_object_property: bool = False
    is_datatype_property: bool = False

    # Domain and range
    domains: List[str] = Field(
        default_factory=list
    )  # Python class names of domains (unions flattened at parsing time)
    ranges: List[TypeInfo] = Field(
        default_factory=list
    )  # TypeInfo for ranges (unions flattened at parsing time)

    # Annotations
    labels: List[str] = Field(default_factory=list)  # rdfs:label
    comments: List[str] = Field(default_factory=list)  # rdfs:comment
    is_defined_by: str  # rdfs:isDefinedBy

    # Store additional OWL semantics for documentation
    owl_metadata: Dict[str, Any] = Field(default_factory=dict)

    # OWL property characteristics
    is_functional: bool = False  # FunctionalProperty
    is_inverse_functional: bool = False  # InverseFunctionalProperty
    is_transitive: bool = False  # TransitiveProperty
    is_symmetric: bool = False  # SymmetricProperty
    is_asymmetric: bool = False  # AsymmetricProperty
    is_reflexive: bool = False  # ReflexiveProperty
    is_irreflexive: bool = False  # IrreflexiveProperty
    sub_property_of: List[str] = Field(default_factory=list)  # Parent properties
    inverse_of: Optional[str] = None  # Python name of inverse property

    model_config = ConfigDict(validate_assignment=True)

    @field_validator("name")
    def _valid_property_name(cls, v: str) -> str:
        if not v.isidentifier():
            raise ValueError(f"Property name '{v}' is not a valid Python identifier")
        return v

    @model_validator(mode="after")
    def _check_property_classification(self) -> Self:
        obj = self.is_object_property
        dt = self.is_datatype_property
        if obj and dt:
            raise ValueError(
                "A property cannot be both object_property and datatype_property"
            )
        if not obj and not dt:
            raise ValueError(
                "A property must be marked object_property or datatype_property"
            )

        # If datatype_property, ensure all ranges are XSD datatypes
        if dt:
            for ti in self.ranges:
                if not ti.is_datatype:
                    raise ValueError(
                        f"Range {ti.name} is not a datatype for a datatype_property"
                    )
        # If object_property, ensure none of the ranges are marked as datatype
        if obj:
            for ti in self.ranges:
                if ti.is_datatype:
                    raise ValueError(
                        f"Range {ti.name} is a datatype for an object_property"
                    )
        return self


# ---- Class Info ----
class ClassInfo(BaseModel):
    """
    Represents a class with its metadata, superclasses, and associated properties.
    """

    name: str  # Python class name (e.g. "Employee")
    iri: str  # Full IRI string of the class
    enumeration_members: List[str] = Field(
        default_factory=list
    )  # For owl:oneOf (named individuals)
    superclasses: List[str] = Field(default_factory=list)  # Parent classes

    # Annotations
    labels: List[str] = Field(default_factory=list)  # rdfs:label
    comments: List[str] = Field(default_factory=list)  # rdfs:comment
    is_defined_by: str  # rdfs:isDefinedBy

    # Store additional OWL semantics for documentation
    owl_metadata: Dict[str, Any] = Field(default_factory=dict)

    # Properties and restrictions
    properties: List[str] = Field(default_factory=list)  # Properties this class has
    restrictions: List[RestrictionNode] = Field(
        default_factory=list
    )  # Restrictions on this class

    model_config = ConfigDict(validate_assignment=True)

    @field_validator("name")
    def _valid_class_name(cls, v: str) -> str:
        if not v:
            raise ValueError("Class name must not be empty")
        if not v.isidentifier():
            raise ValueError(f"Class name '{v}' is not a valid Python identifier")
        return v


# ---- Instance Info ----
class InstanceInfo(BaseModel):
    """
    Represents an individual (instance) in the ontology.
    """

    name: str  # Python identifier (e.g. "john_doe")
    iri: str  # Full IRI

    types: List[str]  # List of class names

    # Property values
    property_values: Dict[str, List[Any]] = Field(default_factory=dict)
    # Maps property name to list of values (either IRIs or literals)

    # Annotations
    labels: List[str] = Field(default_factory=list)  # rdfs:label
    comments: List[str] = Field(default_factory=list)  # rdfs:comment

    # Store additional OWL semantics for documentation
    owl_metadata: Dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(validate_assignment=True)

    @field_validator("name")
    def _valid_instance_name(cls, v: str) -> str:
        if not v.isidentifier():
            raise ValueError(f"Instance name '{v}' is not a valid Python identifier")
        return v


# ---- Ontology Info ----
class OntologyInfo(BaseModel):
    """
    Top-level ontology metadata.
    """

    python_name: str
    namespace: str
    namespace_iri: Optional[str] = None
    base_url: Optional[str] = None
    owl_version_info: Optional[str] = None
    title: Optional[str] = None
    description: Optional[str] = None
    date: Optional[str] = None
    labels: List[str] = Field(default_factory=list)  # rdfs:label
    comments: List[str] = Field(default_factory=list)  # rdfs:comment
    creators: List[str] = Field(default_factory=list)
    imports: List[str] = Field(default_factory=list)
    identifiers: List[str] = Field(
        default_factory=list
    )  # points to documentation, etc.

    # Store additional OWL semantics for documentation
    owl_metadata: Dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(validate_assignment=True)


# ---- Metamodel ----
class Metamodel(BaseModel):
    """
    Top-level container for all classes, properties, individuals, and ontology metadata.
    """

    # Core components
    ontologies: Dict[str, OntologyInfo] = Field(
        default_factory=dict
    )  # name -> OntologyInfo
    classes: Dict[str, ClassInfo] = Field(default_factory=dict)  # name -> ClassInfo
    properties: Dict[str, PropertyInfo] = Field(
        default_factory=dict
    )  # name -> PropertyInfo
    instances: Dict[str, InstanceInfo] = Field(
        default_factory=dict
    )  # name -> InstanceInfo

    model_config = ConfigDict(validate_assignment=True)

    @model_validator(mode="after")
    def _check_inheritance_cycle(self) -> Self:
        def _has_cycle(name: str, _visited: Set[str]) -> bool:
            if name in _visited:
                return True
            _visited.add(name)
            class_info = self.classes.get(name)
            if class_info is None:
                return False
            for parent in class_info.superclasses:
                # copy visited so siblings don’t share state
                if _has_cycle(parent, set(_visited)):
                    return True
            return False

        for class_name in self.classes:
            if _has_cycle(class_name, set()):
                raise ValueError(
                    f"Circular inheritance detected at class '{class_name}'"
                )
        return self

    @model_validator(mode="after")
    def _validate_property_references(self) -> Self:
        # Check that all property names in classes exist
        for class_info in self.classes.values():
            for prop_name in class_info.properties:
                if prop_name not in self.properties:
                    raise ValueError(
                        f"Class {class_info.name} references unknown property: {prop_name}"
                    )
        return self

    @model_validator(mode="after")
    def _check_is_defined_by_namespaces(self) -> Self:
        # Collect all allowed namespace IRIs from the ontologies
        allowed_namespaces = set(
            ont.namespace_iri for ont in self.ontologies.values() if ont.namespace_iri
        )
        # Check all classes
        for cl in self.classes.values():
            if cl.is_defined_by not in allowed_namespaces:
                raise ValueError(
                    f"Class '{cl.name}' has is_defined_by='{cl.is_defined_by}' which does not match any ontology namespace."
                )
        # Check all properties
        for prop in self.properties.values():
            if prop.is_defined_by not in allowed_namespaces:
                raise ValueError(
                    f"Property '{prop.name}' has is_defined_by='{prop.is_defined_by}' which does not match any ontology namespace."
                )
        return self
