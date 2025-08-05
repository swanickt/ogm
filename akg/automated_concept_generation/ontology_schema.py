import json
import warnings
from typing import List, Optional, Self, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# ==========================================================
# ==================== Custom Exception ====================
# ==========================================================

class OntologySchemaValidationError(ValueError):
    """Custom error for failed ontology schema validation."""
    pass

# ==========================================================
# ==================== Helper Functions ====================
# ==========================================================

def _ontology_range_to_python_type(ont_range: str) -> str:
    """
    Map common ontology‐style literal types the LLM may produce to actual Python type strings.
    Raises ValueError if no match is found.
    """
    mapping = {
        # ── STRING‐TYPE VARIANTS ────────────────────────────
        "str": "str",
        "string": "str",
        "text": "str",
        "uri": "str",
        "url": "str",
        "identifier": "str",
        "email": "str",
        "uuid": "str",
        "uid": "str",
        "anyuri": "str",
        "language": "str",
        "normalizedstring": "str",
        "token": "str",
        "nmtoken": "str",
        "ncname": "str",
        "duration": "str",
        "gyearmonth": "str",
        "gmonthday": "str",

        # ── INTEGER‐TYPE VARIANTS ──────────────────────────
        "int": "int",
        "integer": "int",
        "long": "int",
        "smallint": "int",
        "bigint": "int",
        "positiveinteger": "int",
        "nonnegativeinteger": "int",
        "negativeinteger": "int",
        "nonpositiveinteger": "int",
        "unsignedint": "int",
        "unsignedlong": "int",
        "gyear": "int",
        "gmonth": "int",
        "gday": "int",

        # ── FLOAT/DECIMAL‐TYPE VARIANTS ────────────────────
        "float": "float",
        "double": "float",
        "decimal": "float",
        "number": "float",

        # ── BOOLEAN‐TYPE VARIANTS ─────────────────────────
        "bool": "bool",
        "boolean": "bool",
        "truefalse": "bool",

        # ── DATE/TIME‐TYPE VARIANTS ───────────────────────
        "date": "str",
        "datetime": "str",
        "tmpdatetime": "str",
        "time": "str",
        "timestamp": "str",

        # ── COLLECTION‐TYPE VARIANTS ──────────────────────
        "list": "list",
        "array": "list",
        "set": "set",
        "tuple": "tuple",
        "map": "dict",
        "dict": "dict",
        "object": "dict",
        "json": "dict",

        # ── BINARY‐TYPE VARIANTS ──────────────────────────
        "bytes": "str",
        "binary": "str",
        "blob": "str",

        # ── NULL‐TYPE VARIANTS ────────────────────────────
        "null": "None",
        "nil": "None",
        "none": "None",

    }

    key = ont_range.strip().lower()
    if key not in mapping:
        raise OntologySchemaValidationError(f"Unknown ontology range: '{ont_range}'. Please extend the mapping if needed.")
    return mapping[key]

# ===================================================================================
# ==================== Fresh Ontology Generation Schema =============================
# ===================================================================================

# ---------------- String and Numeric Facets ----------------

class StringFacets(BaseModel):
    """'str' value restrictions."""
    pattern: Optional[str] = Field(
        default=None,
        description="Regex pattern.",
        examples=['^[A-Z][0-9][A-Z] [0-9][A-Z][0-9]$']
    )
    length: Optional[int] = Field(None, description="Exact string length.")
    minLength: Optional[int] = Field(None, description="Minimum string length.")
    maxLength: Optional[int] = Field(None, description="Maximum string length.")

class NumericFacets(BaseModel):
    """Numeric value restrictions ('int' or 'float')."""
    minInclusive: Optional[float] = Field(None, description="Minimum value (inclusive).")
    maxInclusive: Optional[float] = Field(None, description="Maximum value (inclusive).")
    minExclusive: Optional[float] = Field(None, description="Minimum value (exclusive).")
    maxExclusive: Optional[float] = Field(None, description="Maximum value (exclusive).")

# ---------------- Property Definitions ----------------

class ObjectPropertyDefinition(BaseModel):
    """
    Relationship linking instances of one class to instances of another class.
    """
    name: str = Field(
        ...,
        description="Python-safe property name in lowerCamelCase.",
        examples=["reactsWith", "containsAtom"]
    )

    range: Union[str, List[str]] = Field(
        ...,
        description="Target class name(s).",
        examples=["Atom", ["Atom", "Molecule"]]
    )

    is_transitive: bool = Field(
        default=False,
        description="True if the property is transitive (i.e. if A→B and B→C, then A→C)."
    )

    label: Optional[str] = Field(
        None,
        description="Short label.",
        examples=["Contains Atom"]
    )

    comment: Optional[str] = Field(
        None,
        description="Short description/comment.",
        examples=["Links a molecule to its constituent atoms."]
    )

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"description": __doc__}
    )

class DatatypePropertyDefinition(BaseModel):
    """
    Relationships linking class instances to literal values (strings, numbers, etc.).
    """
    name: str = Field(
        ...,
        description="Python-safe property name in lowerCamelCase.",
        examples=["hasAtomicNumber", "name"]
    )

    datatype_range: Union[str, List[str]] = Field(
        ...,
        description="Allowed Python type(s): 'int', 'str', 'float', 'bool', or a list thereof.",
        examples=["int", ["str", "float"]]
    )

    string_facets: Optional[StringFacets] = Field(
        default=None,
        description="String constraints (if datatype_range is 'str')."
    )
    numeric_facets: Optional[NumericFacets] = Field(
        default=None,
        description="Numeric constraints (if datatype_range is 'int' or 'float', but NOT a list of both.)."
    )

    label: Optional[str] = Field(
        None,
        description="Short label.",
        examples=["Atomic Number"]
    )

    comment: Optional[str] = Field(
        None,
        description="Short description/comment.",
        examples=["An element's atomic number."]
    )

    @field_validator('datatype_range', mode='before')
    @classmethod
    def _normalize_range_to_python(cls, raw_range: Union[str, List[str]]) -> Union[str, List[str]]:
        """
        Before validation, convert any synonym into the actual Python literal.
        e.g. "string" → "str", "double" -> "float", etc.
        """
        if isinstance(raw_range, list):
            return [_ontology_range_to_python_type(value) for value in raw_range]

        return _ontology_range_to_python_type(raw_range)

    @model_validator(mode="after")
    def _validate_facets(self) -> Self:
        # 1. Facets only if datatype_range is a single type (str, not list)
        if isinstance(self.datatype_range, list) and (self.string_facets or self.numeric_facets):
            raise OntologySchemaValidationError(
                "Facets may only be set when 'datatype_range' is a single type (not a list)."
            )
        # 2. Facet-Type Cross-Checks
        if self.string_facets and self.datatype_range != "str":
            raise OntologySchemaValidationError(
                "string_facets may only be set when 'datatype_range' is 'str'."
            )
        if self.numeric_facets and self.datatype_range not in {"int", "float"}:
            raise OntologySchemaValidationError(
                "numeric_facets may only be set when 'datatype_range' is 'int' or 'float'."
            )
        # 3. Both Facet Fields Set (invalid)
        if self.string_facets and self.numeric_facets:
            raise OntologySchemaValidationError(
                "Only one of 'string_facets' or 'numeric_facets' may be set for a property."
            )
        return self

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"description": __doc__}
    )


class PropertyUsageRestriction(BaseModel):
    """
    Defines restrictions on how a specific class uses a property.

    This allows the same property to have different constraints for different classes.
    For example, 'hasWheel' might have exact_cardinality 4 for class Car but exact_cardinality 2 for class Bicycle.
    """
    property_name: str = Field(
        ...,
        description="Name of the property being restricted. MUST match an ObjectPropertyDefinition or DatatypePropertyDefinition name."
    )

    # Range override (allValuesFrom)
    range_override: Optional[Union[str, List[str]]] = Field(
        default=None,
        description="Class-specific range (set this ONLY if the class requires a more specific range than the property's global range). ",
        examples=["CarbonAtom", ["int", "str"], "float"]
    )

    # Restriction/constraint fields (all optional, LLM can leave blank if not needed):
    min_cardinality: Optional[int] = Field(
        default=None,
        description="Minimum number of values per instance (e.g., every Matrix must have at least 1 row).",
        ge=0
    )
    max_cardinality: Optional[int] = Field(
        default=None,
        description="Maximum number of values per instance (e.g., an Atom may have at most 1 charge value).",
        ge=1
    )
    exact_cardinality: Optional[int] = Field(
        None,
        description="Exact number of values required (exclusive with min/max).",
        ge=1
    )

    @model_validator(mode='after')
    def _validate_cardinalities(self) -> Self:
        """Ensure cardinality constraints are consistent."""
        # If exact is set, it overrides min/max
        if self.exact_cardinality is not None:
            if self.min_cardinality is not None:
                self.min_cardinality = None
            if self.max_cardinality is not None:
                self.max_cardinality = None

        # If min and max are both set, min must not exceed max
        if self.min_cardinality is not None and self.max_cardinality is not None:
            if self.min_cardinality > self.max_cardinality:
                raise OntologySchemaValidationError(
                    f"Property '{self.property_name}': min_cardinality ({self.min_cardinality}) "
                    f"cannot exceed max_cardinality ({self.max_cardinality})"
                )
        return self

class ClassDefinition(BaseModel):
    """
    Defines a class (entity type) in the ontology.
    """
    name: str = Field(
        ...,
        description="Python-safe class name in UpperCamelCase.",
        examples=["Molecule", "Atom", "Polynomial"]
    )

    superclasses: List[str] = Field(
        default_factory=list,
        description="Parent class Names (model 'is-a' relationships).",
        examples=[[], ["ChemicalEntity"], ["Tensor"]]
    )

    object_properties: List[str] = Field(
        default_factory=list,
        description="Object properties used. MUST match ObjectPropertyDefinition names."
    )

    datatype_properties: List[str] = Field(
        default_factory=list,
        description="Datatype properties used. MUST match DatatypePropertyDefinition names."
    )

    property_usage_restrictions: List[PropertyUsageRestriction] = Field(
        default_factory=list,
        description="Class-specific property constraints."
    )

    label: Optional[str] = Field(
        None,
        description="Short label.",
    )

    comment: Optional[str] = Field(
        None,
        description="Short description/comment."
    )

    @model_validator(mode='after')
    def validate_no_self_inheritance(self) -> Self:
        """A class cannot inherit from itself."""
        if self.name and self.name in self.superclasses:
            raise OntologySchemaValidationError(f"Class '{self.name}' cannot inherit from itself")
        return self

    @model_validator(mode='after')
    def _validate_property_usage_restrictions_in_lists(self) -> Self:
        """Ensure properties in usage are also in the property lists."""
        all_props = set(self.object_properties + self.datatype_properties)
        for usage in self.property_usage_restrictions:
            if usage.property_name not in all_props:
                raise OntologySchemaValidationError(
                    f"Class '{self.name}' has cardinality for '{usage.property_name}' "
                    f"but doesn't list it in object_properties or datatype_properties"
                )
        return self

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"description": __doc__}
    )

class OntologySchema(BaseModel):
    """
    Complete ontology/domain schema.
    """
    name: str = Field(
        ...,
        description="Python-safe ontology name in UpperCamelCase.",
        examples=['LinearAlgebraOntology', 'OntoPyscf']
    )

    classes: List[ClassDefinition] = Field(
        default_factory=list,
        description="Classes in the ontology."
    )

    object_properties: List[ObjectPropertyDefinition] = Field(
        default_factory=list,
        description="Object properties in the ontology."
    )

    datatype_properties: List[DatatypePropertyDefinition] = Field(
        default_factory=list,
        description="Datatype properties in the ontology."
    )

    comment: Optional[str] = Field(
        None,
        description="Short description/comment for the ontology."
    )

    @model_validator(mode="after")
    def validate_unique_names(self) -> Self:
        """Ensure that all class/property names are unique across their respective lists."""
        # Validate unique class names
        class_names = [c.name for c in self.classes]
        if len(class_names) != len(set(class_names)):
            raise OntologySchemaValidationError(f"Duplicate class names detected: {class_names}")
        # Validate unique property names (object, transitive, datatype)
        prop_names = [p.name for p in self.object_properties + self.datatype_properties]
        if len(prop_names) != len(set(prop_names)):
            raise OntologySchemaValidationError(f"Duplicate property names detected: {prop_names}")
        return self

    @model_validator(mode="after")
    def validate_case_insensitive_uniqueness(self) -> Self:
        """Check for case-insensitive collisions in class/property names."""
        lower_classes = [c.name.lower() for c in self.classes]
        if len(lower_classes) != len(set(lower_classes)):
            raise OntologySchemaValidationError(f"Case-insensitive duplicate class names detected: {lower_classes}")
        lower_props = [p.name.lower() for p in self.object_properties + self.datatype_properties]
        if len(lower_props) != len(set(lower_props)):
            raise OntologySchemaValidationError(f"Case-insensitive duplicate property names detected: {lower_props}")
        return self

    @model_validator(mode="after")
    def validate_inheritance_references(self) -> Self:
        """Ensure that every class in superclasses refers to another defined class."""
        defined = {c.name for c in self.classes}
        for c in self.classes:
            for parent in c.superclasses:
                if parent not in defined:
                    raise OntologySchemaValidationError(f"Class '{c.name}' inherits from undefined class '{parent}'")
        return self

    @model_validator(mode="after")
    def validate_range_overrides(self) -> Self:
        """Validate that range overrides in PropertyUsageRestriction are valid."""
        # Build lookup maps
        obj_props = {p.name: p for p in self.object_properties}
        dt_props = {p.name: p for p in self.datatype_properties}
        defined_classes = {c.name for c in self.classes}

        for cls in self.classes:
            for usage in cls.property_usage_restrictions:
                prop_name = usage.property_name

                if usage.range_override is not None:
                    # Check if it's an object or datatype property
                    if prop_name in obj_props:
                        # For object properties, range must be defined classes
                        ranges = [usage.range_override] if isinstance(usage.range_override, str) else usage.range_override
                        for range_class in ranges:
                            if range_class not in defined_classes:
                                raise OntologySchemaValidationError(
                                    f"Class '{cls.name}' overrides range of object property '{prop_name}' "
                                    f"with undefined class '{range_class}'"
                                )

                    elif prop_name in dt_props:
                        # For datatype properties, ranges are already normalized
                        # Just validate they're valid Python types
                        ranges = [usage.range_override] if isinstance(usage.range_override, str) else usage.range_override
                        for dtype in ranges:
                            if dtype not in ["str", "int", "float", "bool", "list", "dict", "set", "tuple", "None"]:
                                # Check if it's a special type like datetime (this will be handled by akg.parser, either way)
                                if not dtype.startswith("datetime."):
                                    warnings.warn(
                                        f"Class '{cls.name}' uses potentially unsupported datatype '{dtype}' "
                                        f"for property '{prop_name}'"
                                    )

        return self

    @model_validator(mode="after")
    def validate_object_property_ranges(self) -> Self:
        """The range of every object property must refer to a defined class."""
        defined = {c.name for c in self.classes}
        for prop in self.object_properties:
            rng = prop.range
            if isinstance(rng, list):
                for cls_name in rng:
                    if cls_name not in defined:
                        raise OntologySchemaValidationError(f"Object property '{prop.name}' refers to undefined range class '{cls_name}'")
            elif isinstance(rng, str):
                if rng not in defined:
                    raise OntologySchemaValidationError(f"Object property '{prop.name}' refers to undefined range class '{rng}'")
        return self

    @model_validator(mode="after")
    def validate_class_property_references(self) -> Self:
        obj_defs = {p.name for p in self.object_properties}
        dt_defs = {p.name for p in self.datatype_properties}
        for c in self.classes:
            for p in c.object_properties:
                if p not in obj_defs:
                    raise OntologySchemaValidationError(f"Class '{c.name}' uses undefined object property '{p}'")
            for p in c.datatype_properties:
                if p not in dt_defs:
                    raise OntologySchemaValidationError(f"Class '{c.name}' uses undefined datatype property '{p}'")
        return self

    @model_validator(mode="after")
    def validate_no_inheritance_cycles(self) -> Self:
        """Ensure there are no cycles in the superclasses graph (A→B→…→A). Uses a basic depth-first-search algorithm."""
        # build adjacency: class -> its parents
        graph = {cls.name: cls.superclasses[:] for cls in self.classes}

        visited: set[str] = set()
        stack: list[str] = []

        def dfs(node: str):
            if node in stack:
                idx = stack.index(node)
                cycle_path = " -> ".join(stack[idx:] + [node])
                raise OntologySchemaValidationError(f"Inheritance cycle detected: {cycle_path}")
            if node in visited:
                return
            stack.append(node)
            for parent in graph.get(node, []):
                dfs(parent)
            stack.pop()
            visited.add(node)

        for cls in self.classes:
            dfs(cls.name)

        return self

    @model_validator(mode="after")
    def validate_pipeline_compatibility(self) -> Self:
        """
        Validate that this schema can successfully pass through the metamodel conversion
        and post-processing pipeline without errors.
        """
        try:
            from akg.automated_concept_generation.ontology_schema_to_parser_metamodels import ontology_schema_to_metamodel
            from akg.parser.metamodel_post_processor import post_process_metamodel

            # Test conversion to metamodel
            metamodel = ontology_schema_to_metamodel(self)

            # Test post-processing
            ordered_ontology_data, sorted_instances_and_classes = post_process_metamodel(metamodel)

            # Validate that post-processing didn't break anything
            if not metamodel.ontologies:
                raise OntologySchemaValidationError("Pipeline validation failed: No ontologies in metamodel")

            if not metamodel.classes and self.classes:
                raise OntologySchemaValidationError("Pipeline validation failed: Classes lost during conversion")

            if not metamodel.properties and (self.object_properties or self.datatype_properties):
                raise OntologySchemaValidationError("Pipeline validation failed: Properties lost during conversion")

            # Validate ordering results
            if not ordered_ontology_data:
                raise OntologySchemaValidationError("Pipeline validation failed: No ontology ordering data generated")

            # All validations passed
            return self

        except ImportError as e:
            # If imports fail, skip validation (during development/testing)
            import warnings
            warnings.warn(f"Pipeline validation skipped due to import error: {e}", UserWarning)
            return self
        except Exception as e:
            raise OntologySchemaValidationError(f"Pipeline validation failed: {str(e)}") from e


    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"description": __doc__}
    )

# ===================================================================================
# ==================== Existing Ontology Patch Schema ===============================
# ===================================================================================

class ClassExtension(BaseModel):
    class_name: str = Field(..., description="Name of existing class to extend")

    add_object_properties: List[str] = Field(
        default_factory=list,
        description="List of object property definitions used by this class. MUST match ObjectPropertyDefinition names in OntologyPatchSchema or object property name in existing MetamodelSchema."
    )

    add_datatype_properties: List[str] = Field(
        default_factory=list,
        description="List of datatype property definitions used by this class. MUST match DatatypePropertyDefinition names OntologyPatchSchema or datatype property name in existing MetamodelSchema."
    )

    property_usage_restrictions: List[PropertyUsageRestriction] = Field(
        default_factory=list,
        description="Class-specific cardinality constraints on a new property for this class extension."
                    " Only instantiate PropertyUsageRestriction for a given property if its use by this class requires cardinality restrictions."
    )

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"description": __doc__}
    )

class OntologyPatchSchema(BaseModel):
    """
    Patch for additions/extensions to an existing ontology.
    """
    # To support deletions or modifications in the future, we could add:
    #   delete_classes: List[str]
    #   delete_properties: List[str]
    #   modify_classes: List[ClassDefinition]
    #   modify_object_properties: List[ObjectPropertyDefinition]
    #   modify_datatype_properties: List[DatatypePropertyDefinition]

    add_classes: List[ClassDefinition] = Field(default_factory=list, description="New classes to add")
    add_object_properties: List[ObjectPropertyDefinition] = Field(default_factory=list, description="New object properties to add")
    add_datatype_properties: List[DatatypePropertyDefinition] = Field(default_factory=list, description="New datatype properties to add")
    extend_classes: List[ClassExtension] = Field(default_factory=list, description="List of extensions for existing classes")

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"description": __doc__}
    )

if __name__ == "__main__":
    # view the json for the OntologySchema and OntologyPatchSchema models
    print("\nOntologySchema JSON schema:\n")
    print(json.dumps(OntologySchema.model_json_schema(), indent=3))
    print("\nOntologyPatchSchema JSON schema:\n")
    print(json.dumps(OntologyPatchSchema.model_json_schema(), indent=3))
