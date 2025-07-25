import json
from typing import List, Optional, Self, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, \
    model_validator


# ─── Helper Functions ──────────────────────────────────────────────────────────────────────────────────────────────

def _ontology_range_to_python_type(ont_range: str) -> str:
    """
    Map common ontology‐style literal types the LLM may produce to actual Python type strings.
    Raises ValueError if no match is found.

    Examples:
      - "string", "str", "text"   → "str"
      - "uri", "url", "email"     → "str"
      - "integer", "int", "long"  → "int"
      - "float", "double", "number", "decimal" → "float"
      - "boolean", "bool"         → "bool"
      - "date"                    → "datetime.date"
      - "datetime", "dateTime"    → "datetime.datetime"
      - "time"                    → "datetime.time"
      - "list", "array"           → "list"
      - "dict", "object", "map"   → "dict"
      - "null", "none", "nil"     → "None"
      - "uuid"                    → "str"  (often UIDs are represented as strings)
      - "json"                    → "dict"
      - "binary", "bytes"         → "bytes"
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
        "duration": "str",  # ISO 8601 duration as string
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
        raise ValueError(f"Unknown ontology range: '{ont_range}'. Please extend the mapping if needed.")
    return mapping[key]

# ─── models ────────────────────────────────────────────────────────────────

class ObjectPropertyDefinition(BaseModel):
    """
    Object-to-object relationship which links one class instance to another.
    Defines a relationship between two classes, such as bonds between Atoms in chemistry or mappings between mathematical structures.

    Examples:
    - Molecule 'hasAtom' (object property) linking Molecule to Atom.
    - Matrix 'hasRow' linking Matrix to Row.

    """
    name: str = Field(
        ...,
        description="Python-safe object property name. Must follow lowerCamelCase.",
        examples=["hasAtom", "reactsWith", "mapsTo"]
    )

    range: Union[str, List[str]] = Field(
        ...,
        description="Name(s) of the target class(es) this property points to. MUST match ClassDefinition names.",
        examples=["Atom", ["Reactant", "Product"], "Row"]
    )

    # Restriction/constraint fields (all optional, LLM can leave blank if not needed):
    min_cardinality: Optional[int] = Field(
        default=None,
        description="Minimum number of targets (e.g., every Molecule must have at least 1 Atom).",

    )
    max_cardinality: Optional[int] = Field(
        default=None,
        description="Maximum number of targets (e.g., every WaterMolecule has at most 3 Atoms)."
    )
    exact_cardinality: Optional[int] = Field(
        None,
        description="Exact number of targets required (exclusive with min/max)."
    )

    is_transitive: bool = Field(
        default=False,
        description="True if the property is transitive (e.g., 'isConnectedTo' in a reaction network)."
    )

    label: Optional[str] = Field(
        None,
        description="Short human-readable label for UI or docs (e.g., 'Contains Atom')."
    )

    comment: Optional[str] = Field(
        None,
        description="One-sentence description/documentation for the property (e.g., 'Links a molecule to its constituent atoms.')."
    )

    @model_validator(mode="after")
    def _validate_cardinality_constraints(self) -> Self:
        """Check that the combination of constraints makes sense semantically."""

        # Ensure cardinality bounds make sense
        if self.min_cardinality is not None and self.max_cardinality is not None:
            if self.min_cardinality > self.max_cardinality:
                raise ValueError(f"min_cardinality ({self.min_cardinality}) cannot exceed max_cardinality ({self.max_cardinality})")

        return self

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"description": __doc__}
    )

class DatatypePropertyDefinition(BaseModel):
    """
    Object-to-data relationship which links a class instance to a data value (e.g., an atom's charge or a matrix's dimension).

    Example:
    - Atom 'hasAtomicNumber' (int)
    - Matrix 'numRows' (int)
    """
    name: str = Field(
        ...,
        description="Python-safe datatype property name. Must follow lowerCamelCase.",
        examples=["hasAtomicNumber", "numRows"]
    )

    datatype_range: Union[str, List[str]] = Field(
        ...,
        description="Allowed data type(s) for this property (e.g. 'int', 'str', 'float', or a list thereof).",
        examples=["str", "int", ["int", "float"]]
    )

    # Restriction/constraint fields (all optional, LLM can leave blank if not needed):
    min_cardinality: Optional[int] = Field(
        default=None,
        description="Minimum number of values per instance (e.g., every Matrix must have at least 1 row)."
    )
    max_cardinality: Optional[int] = Field(
        default=None,
        description="Maximum number of values per instance (e.g., an Atom may have at most 1 charge value)."
    )
    exact_cardinality: Optional[int] = Field(
        None,
        description="Exact number of values required (exclusive with min/max)."
    )

    label: Optional[str] = Field(
        None,
        description="Short label for the property (e.g., 'Atomic Number', 'Matrix Rank')."
    )

    comment: Optional[str] = Field(
        None,
        description="One-sentence description/documentation for the property (e.g., 'The atomic number (number of protons).')."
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

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"description": __doc__}
    )

class ClassDefinition(BaseModel):
    """
    Defines a class/type representing a concept in the ontology.

    Examples:
    - Chemistry: 'Molecule', 'Atom', 'Ion'
    - Mathematics: 'Matrix', 'Polynomial'
    """
    name: str = Field(
        ...,
        description="Python-safe class name. Must follow UpperCamelCase.",
        examples=["Molecule", "Atom", "Matrix", "Polynomial"]
    )

    superclasses: List[str] = Field(
        default_factory=list,
        description="List of parent class names for inheritance (e.g., ['ChemicalEntity'], ['Tensor']). MUST match ClassDefinition names.",
        examples=[[], ["ChemicalEntity"], ["Tensor"]]
    )

    class_comment: Optional[str] = Field(
        None,
        description="Optional one-sentence description of the class."
    )

    object_properties: List[str] = Field(
        default_factory=list,
        description="List of object property definitions used by this class. MUST match ObjectPropertyDefinition names."
    )

    datatype_properties: List[str] = Field(
        default_factory=list,
        description="List of datatype property definitions used by this class. MUST match DatatypePropertyDefinition names."
    )

    @model_validator(mode='after')
    def validate_no_self_inheritance(self) -> Self:
        """A class cannot inherit from itself."""
        if self.name and self.name in self.superclasses:
            raise ValueError(f"Class '{self.name}' cannot inherit from itself")
        return self

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"description": __doc__}
    )

class OntologySchema(BaseModel):
    """
    Container for a full ontology/domain schema describing all relevant classes/concepts and properties/relationships.

    A single property definition may be used by multiple classes.

    Example Names: QuantumChemistryOntology, LinearAlgebraOntology.
    """
    name: str = Field(
        ...,
        description="Python-safe ontology name. Must follow UpperCamelCase.",
        examples=['QuantumChemistryOntology', 'LinearAlgebraOntology', 'OntoPyscf']
    )

    classes: List[ClassDefinition] = Field(
        default_factory=list,
        description="List of all class definitions within this ontology/domain."
    )

    object_properties: List[ObjectPropertyDefinition] = Field(
        default_factory=list,
        description="List of all object property definitions within this ontology/domain."
    )

    datatype_properties: List[DatatypePropertyDefinition] = Field(
        default_factory=list,
        description="List of all datatype property definitions within this ontology/domain."
    )

    @model_validator(mode="after")
    def validate_unique_names(self) -> Self:
        """Ensure that all class/property names are unique across their respective lists."""
        # Validate unique class names
        class_names = [c.name for c in self.classes]
        if len(class_names) != len(set(class_names)):
            raise ValueError(f"Duplicate class names detected: {class_names}")
        # Validate unique property names (object, transitive, datatype)
        prop_names = [p.name for p in self.object_properties + self.datatype_properties]
        if len(prop_names) != len(set(prop_names)):
            raise ValueError(f"Duplicate property names detected: {prop_names}")
        return self

    @model_validator(mode="after")
    def validate_inheritance_references(self) -> Self:
        """Ensure that every class in superclasses refers to another defined class."""
        defined = {c.name for c in self.classes}
        for c in self.classes:
            for parent in c.superclasses:
                if parent not in defined:
                    raise ValueError(f"Class '{c.name}' inherits from undefined class '{parent}'")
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
                        raise ValueError(f"Object property '{prop.name}' refers to undefined range class '{cls_name}'")
            elif isinstance(rng, str):
                if rng not in defined:
                    raise ValueError(f"Object property '{prop.name}' refers to undefined range class '{rng}'")
        return self

    @model_validator(mode="after")
    def validate_class_property_references(self) -> Self:
        obj_defs = {p.name for p in self.object_properties}
        dt_defs = {p.name for p in self.datatype_properties}
        for c in self.classes:
            for p in c.object_properties:
                if p not in obj_defs:
                    raise ValueError(f"Class '{c.name}' uses undefined object property '{p}'")
            for p in c.datatype_properties:
                if p not in dt_defs:
                    raise ValueError(f"Class '{c.name}' uses undefined datatype property '{p}'")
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
                cycle_path = " → ".join(stack[idx:] + [node])
                raise ValueError(f"Inheritance cycle detected: {cycle_path}")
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

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"description": __doc__}
    )

if __name__ == "__main__":
    # view the json for the OntologySchema model
    print(json.dumps(OntologySchema.model_json_schema(), indent=3))
