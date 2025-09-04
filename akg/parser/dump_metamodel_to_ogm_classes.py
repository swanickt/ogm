"""
Metamodel Dumper for OGM/Pydantic Code Generation
=================================================
Generates executable Python code from a post-processed ontology metamodel,
producing OGM-compatible (see akg/ogm.py) Pydantic classes, property definitions, and instance data.

Key Features of Generated Scripts:
----------------------------------
- **Conditional Imports:** Only imports the modules and libraries actually needed by the produced Python script.
- **Metadata Preservation:** Propagates rich OWL/RDF metadata—including titles, creators, annotations, comments, and custom properties—into Python docstrings and class attributes.
- **Topological Ordering:** Classes and properties are emitted in an order that respects all inheritance and dependency constraints, ensuring valid Python and OGM code.
- **Cardinality & Facets:** Properly encodes OWL cardinality (min/max/exact), functional characteristics, and datatype facet restrictions using Pydantic's Annotated/Field system.
- **Ontology Class Generation:** Each ontology is represented as a Python class with static metadata attributes, reflecting IRIs, labels, version info, and more.
- **Robust Python Identifier Handling:** Ensures all generated class/property/instance names are valid Python identifiers.
- **Instance Instantiation:** Emits code to construct each named instance in the ontology, initializing with datatype and object property values where appropriate.
- **Optional Generation Styles:** Supports both explicit (class-based) and compact (factory-method) code generation for properties.

Functions are grouped by utility:
---------------------------------
1. Docstrings and Imports
   - **format_extra_metadata_for_docstring**: Formats extra OWL metadata as a readable, indented docstring section.
   - **generate_imports**: Emits only the imports actually required, based on ConditionalImports.
   - **generate_script_docstring**: Produces a multi-line docstring with generation time (UTC), ontology IRIs, and other key metadata.

2. Ontologies
   - **generate_ontologies**: Emits Python ontology classes with rich metadata docstrings and attributes for each ontology in the metamodel.

3. Properties
   - **generate_object_properties**: Emits Python code for all object properties in either explicit (class-based) or compact (factory-based) style, with full metadata and conditional imports.
   - **generate_datatype_properties**: Emits Python code for all datatype properties in explicit or compact style, including all OWL annotations and conditional import handling.

4. Classes and Instances
   - **create_annotated_field**: Generates property fields for classes, encoding type, cardinality, and constraints.
   - **generate_classes_and_instances**: Emits class definitions and instance objects in topological order, handling all constraints and initial values.

5. Main Entry Point
   - **dump_to_py**: Loads, parses, post-processes, and emits the final Python script.
"""

from copy import copy
from dataclasses import dataclass, field
from datetime import date, datetime, time, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from akg.parser.metamodels import Metamodel, OntologyInfo, PropertyInfo, RestrictionNode


@dataclass
class ConditionalImports:
    ogm_imports: List[str] = field(default_factory=list)
    pydantic_imports: List[str] = field(default_factory=list)
    typing_imports: List[str] = field(default_factory=list)
    other_imports: List[str] = field(default_factory=list)


# Global registry mapping (class_name, property_name) -> is_list_type (boolean helper for annotated field generation)
PROPERTY_LISTNESS_REGISTRY = {}

# ============================================================================================================================================================================================================================================================
# ============================== Dumping Logic: Docstrings and Imports =======================================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def generate_imports(conditional_imports: ConditionalImports) -> List[str]:
    """
    Generate deduplicated import lines for all needed libraries.
    """
    lines = ["from __future__ import annotations", ""]

    # Helper to add a single import line
    def _emit_import(module: str, names: List[str]) -> None:
        names = sorted(set(names))
        if names:
            lines.append(f"from {module} import {', '.join(names)}")

    _emit_import("typing", sorted(set(conditional_imports.typing_imports)))
    _emit_import("pydantic", sorted(set(conditional_imports.pydantic_imports)))
    _emit_import("akg.ogm", sorted(set(conditional_imports.ogm_imports)))

    lines.append("")

    return lines


def generate_script_docstring(
    metamodel: Metamodel, input_file: str, fresh_llm_generation: bool = False
) -> List[str]:
    """
    Generate file header with metadata.
    """
    # UTC‐aware "now" time
    now_utc = datetime.now(tz=timezone.utc)
    # ISO8601 timestamp with +00:00 UTC offset
    timestamp = now_utc.isoformat()

    if fresh_llm_generation:
        lines = [
            '"""',
            "Auto-generated Pydantic/OGM models from the LLM-based Ontology Generation Agent in `akg/automated_ontology_generation`",
            f"Generated (UTC): {timestamp}",
            "",
            "Ontologies:",
        ]

    else:
        lines = [
            '"""',
            "Auto-generated Pydantic/OGM models from OWL ontologies or RDF Knowledge Graph",
            f"Generated from input file: {Path(input_file).name}",
            f"Generated (UTC): {timestamp}",
            "",
            "Ontologies:",
        ]

    for ont in sorted(metamodel.ontologies.values(), key=lambda o: o.python_name):
        lines.append(f"  - {ont.python_name}: {ont.namespace_iri}")
        if ont.title:
            lines.append(f"    Title: {ont.title!r}")
        if ont.creators:
            lines.append(f"    Creators: {', '.join(ont.creators)!r}")

    lines.append('"""')
    lines.append("")
    return lines


def format_extra_metadata_for_docstring(
    owl_metadata: dict, indent: int = 4
) -> list[str]:
    """
    Formats owl_metadata for human-readable docstring output, avoiding dict syntax.
    """
    lines = []
    IND = " " * indent
    for key, value in owl_metadata.items():
        if key == "unsupported_restrictions":
            lines.append(
                f"{IND}Unsupported OWL Restrictions (documented for reference):"
            )
            for prop_name, restrictions in value.items():
                lines.append(f"{IND * 2}Property '{prop_name}':")
                for restriction in restrictions:
                    if "someValuesFrom" in restriction:
                        lines.append(
                            f"{IND * 3}- owl:someValuesFrom: {restriction['someValuesFrom']}"
                        )
                    elif "allValuesFrom" in restriction:
                        lines.append(
                            f"{IND * 3}- owl:allValuesFrom: {restriction['allValuesFrom']}"
                        )
                    # Add other restriction types as needed
                    for k, v in restriction.items():
                        if k not in [
                            "on_property",
                            "someValuesFrom",
                            "allValuesFrom",
                        ]:
                            lines.append(f"{IND * 3}- {k}: {v}")

        # Title-case and pretty print the key
        elif key == "custom_annotations" and isinstance(value, list):
            # lines.append("")
            lines.append(f"{IND}Custom Annotations:")
            for annotation in value:
                lines.append(f"{IND * 2}- annotation: {annotation.get('annotation')!r}")
                if "label" in annotation:
                    lines.append(f"{IND * 3}annotation label: {annotation['label']!r}")
                if "description" in annotation:
                    lines.append(
                        f"{IND * 3}annotation description: {annotation['description']!r}"
                    )
                if "comment" in annotation:
                    lines.append(
                        f"{IND * 3}annotation comment: {annotation['comment']!r}"
                    )
                if "values" in annotation:
                    lines.append(
                        f"{IND * 3}value(s): {', '.join(map(str, annotation['values']))!r}"
                    )
        elif isinstance(value, list):
            joined = ", ".join(str(v) for v in value)
            lines.append(f"{IND}{key}: {joined}")
        else:
            lines.append(f"{IND}{key}: {value}")
    return lines


# ============================================================================================================================================================================================================================================================
# ============================== Dumping Logic: Ontologies ===================================================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def generate_ontologies(metamodel: Metamodel, ctx: ConditionalImports) -> List[str]:
    """
    Generate ontology classes with metadata for each ontology.
    """
    lines = [
        "",
        "# ==========================================================================================",
        "#                                       ONTOLOGIES",
        "# ==========================================================================================",
    ]

    has_some_ontology = False

    def _ontology_docstring(ont: OntologyInfo) -> List[str]:
        docstring_lines = []
        if ont.title:
            docstring_lines.append(f"Title: {ont.title!r}")
        if ont.labels:
            docstring_lines.append(f"Label(s): {', '.join(ont.labels)!r}")
        if ont.description:
            docstring_lines.append(f"Description: {ont.description!r}")
        if ont.creators:
            docstring_lines.append(f"Creator(s): {', '.join(ont.creators)!r}")
        if ont.date:
            docstring_lines.append(f"Date: {ont.date!r}")
        if ont.imports:
            docstring_lines.append(f"Import(s): {', '.join(ont.imports)!r}")
        if ont.identifiers:
            docstring_lines.append(f"Identifier(s): {', '.join(ont.identifiers)!r}")
        if ont.owl_metadata:
            docstring_lines.append(
                f"Extra Metadata/Annotations/Semantics for {ont.python_name}:"
            )
            docstring_lines.extend(
                format_extra_metadata_for_docstring(ont.owl_metadata, indent=4)
            )
        return docstring_lines

    for ont in sorted(
        metamodel.ontologies.values(), key=lambda o: o.python_name
    ):  # sort alphabetically for consistency
        if "BaseOntology" not in ctx.ogm_imports:
            ctx.ogm_imports.append("BaseOntology")

        lines.append(f"\nclass {ont.python_name}(BaseOntology):")  # header
        ### DOCSTRING ###
        docstring = _ontology_docstring(ont)
        if docstring:
            lines.append('    """')
            for line in docstring:
                lines.append(f"    {line}")
            lines.append('    """')

        has_some_ontology = True

        ### Attributes ###
        if ont.base_url:
            lines.append(f'    base_url = "{ont.base_url}"')
        if ont.namespace:
            lines.append(f'    namespace = "{ont.namespace}"')
        # if ont.namespace_iri:
        #     lines.append(f'    namespace_iri = "{ont.namespace_iri}"')
        if ont.comments:
            lines.append(f"    rdfs_comment = {repr(set(ont.comments))}")
        if ont.owl_version_info:
            lines.append(f"    owl_versionInfo = {ont.owl_version_info!r}")

        lines.append("")  # blank line after each ontology class

    if has_some_ontology:
        return lines
    else:
        return []


# ============================================================================================================================================================================================================================================================
# ============================== Dumping Logic: Properties ===================================================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def _property_docstring(prop_info: PropertyInfo) -> list[str]:
    """
    Format property-level OWL metadata for use in a generated Python docstring.
    """
    lines = []
    if prop_info.is_functional:
        lines.append("FunctionalProperty: True")
    if prop_info.is_inverse_functional:
        lines.append("InverseFunctionalProperty: True")
    if prop_info.is_symmetric:
        lines.append("SymmetricProperty: True")
    if prop_info.is_asymmetric:
        lines.append("AsymmetricProperty: True")
    if prop_info.is_reflexive:
        lines.append("ReflexiveProperty: True")
    if prop_info.is_irreflexive:
        lines.append("IrreflexiveProperty: True")
    if prop_info.inverse_of:
        lines.append(f"Inverse of: {prop_info.inverse_of}")
    if prop_info.owl_metadata:
        lines.append(f"Extra Metadata/Annotations/Semantics for {prop_info.name}:")
        lines.extend(
            format_extra_metadata_for_docstring(prop_info.owl_metadata, indent=4)
        )
    return lines


def generate_object_properties(
    metamodel: Metamodel,
    ordered_ontology_data: dict,
    ctx: ConditionalImports,
    style: str = "explicit",
) -> list[str]:
    """
    Supports two styles for property generation:
    - explicit (default): Each property as a Python class with metadata.
    - compact: Properties registered via the ontology object's factory method for conciseness.
    """
    lines = [
        "",
        "# ==========================================================================================",
        "#                                OBJECT PROPERTIES",
        "# ==========================================================================================",
        "",
    ]

    has_some_object_property = False

    for onto_info in sorted(
        metamodel.ontologies.values(), key=lambda o: o.namespace_iri
    ):
        prop_names = ordered_ontology_data[onto_info.namespace_iri][1]
        for prop_name in prop_names:
            prop_info = metamodel.properties[prop_name]

            if not (prop_info.is_transitive or prop_info.is_object_property):
                continue

            has_some_object_property = True

            if (
                style == "compact"
            ):  # e.g.) hasDenominator = Ontology.create_object_property('hasDenominator')
                ont_python_name = metamodel.ontologies[
                    prop_info.is_defined_by
                ].python_name
                base_classes = []
                for super_prop in prop_info.sub_property_of:
                    super_info = metamodel.properties[super_prop]
                    if super_info.is_object_property or super_info.is_transitive:
                        base_classes.append(super_prop)
                if base_classes:
                    lines.append(
                        f"{prop_name} = {base_classes[0]}.create_from_base('{prop_name}', {ont_python_name})"
                    )
                elif prop_info.is_transitive:
                    lines.append(
                        f"{prop_name} = {ont_python_name}.create_transitive_property('{prop_name}')"
                    )
                else:
                    lines.append(
                        f"{prop_name} = {ont_python_name}.create_object_property('{prop_name}')"
                    )
                if prop_info.labels:
                    lines.append(
                        f"{prop_name}.rdfs_label_clz = {repr(set(prop_info.labels))}"
                    )
                if prop_info.comments:
                    lines.append(
                        f"{prop_name}.rdfs_comment_clz = {repr(set(prop_info.comments))}"
                    )
                # lines.append(f"{prop_name}.predicate_iri = {repr(prop_info.iri)}")
                docstring_lines = _property_docstring(prop_info)
                if docstring_lines:
                    lines.append(f'{prop_name}.__doc__ = """')
                    for line in docstring_lines:
                        lines.append(f"{line}")
                    lines.append('"""')
                lines.append("")  # blank line after each property

            else:  # Explicit/class-based (default)
                if prop_info.is_transitive:
                    if "TransitiveProperty" not in ctx.ogm_imports:
                        ctx.ogm_imports.append("TransitiveProperty")
                elif prop_info.is_object_property:
                    if "ObjectProperty" not in ctx.ogm_imports:
                        ctx.ogm_imports.append("ObjectProperty")

                base_classes = []
                for super_prop in prop_info.sub_property_of:
                    super_info = metamodel.properties[super_prop]
                    if super_info.is_object_property or super_info.is_transitive:
                        base_classes.append(super_prop)
                if not base_classes:
                    base_classes.append(
                        "TransitiveProperty"
                        if prop_info.is_transitive
                        else "ObjectProperty"
                    )
                bases_str = ", ".join(base_classes)

                lines.append(f"class {prop_name}({bases_str}):")
                docstring_lines = _property_docstring(prop_info)
                if docstring_lines:
                    lines.append('    """')
                    for line in docstring_lines:
                        lines.append(f"    {line}")
                    lines.append('    """')

                ont_python_name = metamodel.ontologies[
                    prop_info.is_defined_by
                ].python_name
                lines.append(f"    rdfs_isDefinedBy = {ont_python_name}")
                # lines.append(f'    predicate_iri = {repr(prop_info.iri)}')
                if prop_info.comments:
                    lines.append(
                        f"    rdfs_comment_clz = {repr(set(prop_info.comments))}"
                    )
                if prop_info.labels:
                    lines.append(f"    rdfs_label_clz = {repr(set(prop_info.labels))}")
                lines.append("")

    if has_some_object_property:
        return lines
    else:
        return []


def generate_datatype_properties(
    metamodel: Metamodel,
    ordered_ontology_data: dict,
    ctx: ConditionalImports,
    style: str = "explicit",
) -> list[str]:
    """
    Supports two styles for property generation:
    - explicit (default): Each property as a Python class with metadata.
    - compact: Properties registered via the ontology object's factory method for conciseness.
    """
    lines = [
        "",
        "# ==========================================================================================",
        "#                               DATATYPE PROPERTIES",
        "# ==========================================================================================",
        "",
    ]

    has_some_datatype_property = False

    for onto_info in sorted(
        metamodel.ontologies.values(), key=lambda o: o.namespace_iri
    ):
        prop_names = ordered_ontology_data[onto_info.namespace_iri][1]
        for prop_name in prop_names:
            prop_info = metamodel.properties[prop_name]
            if not prop_info.is_datatype_property:
                continue

            has_some_datatype_property = True

            base_classes = []
            for super_prop in prop_info.sub_property_of:
                super_info = metamodel.properties[super_prop]
                if super_info.is_datatype_property:
                    base_classes.append(super_prop)

            if (
                style == "compact"
            ):  # e.g.) hasDenominator = Ontology.create_object_property('hasDenominator')
                ont_python_name = metamodel.ontologies[
                    prop_info.is_defined_by
                ].python_name
                if base_classes:
                    lines.append(
                        f"{prop_name} = {base_classes[0]}.create_from_base('{prop_name}', {ont_python_name})"
                    )
                else:
                    lines.append(
                        f"{prop_name} = {ont_python_name}.create_datatype_property('{prop_name}')"
                    )
                if prop_info.labels:
                    lines.append(
                        f"{prop_name}.rdfs_label_clz = {repr(set(prop_info.labels))}"
                    )
                if prop_info.comments:
                    lines.append(
                        f"{prop_name}.rdfs_comment_clz = {repr(set(prop_info.comments))}"
                    )
                # lines.append(f"{prop_name}.predicate_iri = {repr(prop_info.iri)}")
                docstring_lines = _property_docstring(prop_info)
                if docstring_lines:
                    lines.append(f'{prop_name}.__doc__ = """')
                    for line in docstring_lines:
                        lines.append(f"{line}")
                    lines.append('"""')
                lines.append("")  # blank line after each property

            else:  # Explicit/class-based (default)
                if not base_classes:
                    base_classes.append("DatatypeProperty")
                    if "DatatypeProperty" not in ctx.ogm_imports:
                        ctx.ogm_imports.append("DatatypeProperty")

                bases_str = ", ".join(base_classes)

                lines.append(f"class {prop_name}({bases_str}):")
                docstring_lines = _property_docstring(prop_info)
                if docstring_lines:
                    lines.append('    """')
                    for line in docstring_lines:
                        lines.append(f"    {line}")
                    lines.append('    """')

                ont_python_name = metamodel.ontologies[
                    prop_info.is_defined_by
                ].python_name
                lines.append(f"    rdfs_isDefinedBy = {ont_python_name}")
                # lines.append(f'    predicate_iri = {repr(prop_info.iri)}')
                if prop_info.comments:
                    lines.append(
                        f"    rdfs_comment_clz = {repr(set(prop_info.comments))}"
                    )
                if prop_info.labels:
                    lines.append(f"    rdfs_label_clz = {repr(set(prop_info.labels))}")
                lines.append("")

    if has_some_datatype_property:
        return lines
    else:
        return []


# ============================================================================================================================================================================================================================================================
# ============================== Dumping Logic: Classes and Instances ========================================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def _get_is_list_type(class_name: str, prop_name: str, metamodel: Metamodel) -> bool:
    """
    Look up whether a property should be a list for this class or any superclass.
    """
    # Traverse up the inheritance chain (class_name and all its superclasses)
    checked = set()
    queue = [class_name]
    while queue:
        cname = queue.pop(0)
        if (cname, prop_name) in PROPERTY_LISTNESS_REGISTRY:
            return PROPERTY_LISTNESS_REGISTRY[(cname, prop_name)]
        # Avoid cycles or redundant checks
        if cname in checked:
            continue
        checked.add(cname)
        # Get superclasses from metamodel
        class_info = metamodel.classes.get(cname)
        if class_info:
            queue.extend(class_info.superclasses)
    # Not found: default to False (scalar)
    return False


def _map_to_supported_datatypes(datatype: str) -> str:
    """
    Map ontology datatype to corresponding OGM-supported Python type string.
    """
    mapping = {
        "str": "str",
        "int": "int",
        "float": "float",
        "bool": "bool",
        "datetime": "str",  # OGM uses str for datetime
        "date": "str",
        "time": "str",
        "datetime.datetime": "str",
        "datetime.time": "str",
        "datetime.date": "str",
        "Decimal": "float",
        "bytes": "str",
        "Any": "str",
    }

    # Handle xsd: prefixed types
    if datatype.startswith("xsd:"):
        return "str"  # Fallback for unknown XSD types

    return mapping.get(datatype, "str")


def _is_property_functional(
    prop_info: PropertyInfo, restrictions: List[RestrictionNode]
) -> bool:
    """Returns True if this property is functional, including class-level restrictions."""
    # Start with the property-level assertion
    is_func = getattr(prop_info, "is_functional", False)
    for r in restrictions:
        if (
            getattr(r, "exact_cardinality", None) == 1
            or getattr(r, "max_cardinality", None) == 1
        ):
            return True
        if (
            getattr(r, "exact_cardinality", None)
            and r.exact_cardinality
            and r.exact_cardinality == 1
        ):
            is_func = True
        if (
            getattr(r, "max_cardinality", None)
            and r.max_cardinality
            and r.max_cardinality <= 1
        ):
            is_func = True
        if (
            getattr(r, "exact_qualified_cardinality", None)
            and r.exact_qualified_cardinality
            and r.exact_qualified_cardinality == 1
        ):
            is_func = True
        if (
            getattr(r, "max_qualified_cardinality", None)
            and r.max_qualified_cardinality
            and r.max_qualified_cardinality == 1
        ):
            is_func = True
    return is_func


def _add_facet_constraints(facets: List, constraint_map: Dict[str, Any]) -> None:
    """Helper to add facet constraints to a map, avoiding duplicates."""
    for facet in facets:
        if facet.facet == "minInclusive" and "ge" not in constraint_map:
            constraint_map["ge"] = facet.value
        elif facet.facet == "maxInclusive" and "le" not in constraint_map:
            constraint_map["le"] = facet.value
        elif facet.facet == "minExclusive" and "gt" not in constraint_map:
            constraint_map["gt"] = facet.value
        elif facet.facet == "maxExclusive" and "lt" not in constraint_map:
            constraint_map["lt"] = facet.value
        elif facet.facet == "minLength" and "min_length" not in constraint_map:
            constraint_map["min_length"] = facet.value
        elif facet.facet == "maxLength" and "max_length" not in constraint_map:
            constraint_map["max_length"] = facet.value
        elif facet.facet == "pattern" and "pattern" not in constraint_map:
            constraint_map["pattern"] = f'"{facet.value}"'


def _format_property_value(
    value: Any, prop_info: PropertyInfo, metamodel: Metamodel
) -> Optional[str]:
    """
    Format a property value for Python code generation.

    Args:
        value: The value to format
        prop_info: Information about the property
        metamodel: The complete metamodel for reference lookups

    Returns:
        Formatted string representation of the value, or None if it should be skipped
    """
    if value is None:
        return None

    # Handle different value types
    if isinstance(value, Decimal):
        return repr(float(value))
    if isinstance(value, date):
        return repr(str(value))
    if isinstance(value, datetime):
        return repr(str(value))
    if isinstance(value, time):
        return repr(str(value))
    if isinstance(value, bytes):
        return repr(str(value))
    elif isinstance(value, (int, float, bool)):
        return repr(value)
    elif isinstance(value, str):
        # Check if it's a datatype property (literal value)
        if prop_info.is_datatype_property:
            return repr(value)
        # Check if it's an object property
        elif prop_info.is_object_property:
            # Instance references are handled specially in the calling code
            # For other strings (like IRIs), return as quoted strings
            if metamodel.classes.get(value):
                return f"{value}()"  # Class instantiation
            elif metamodel.instances.get(value):
                return value  # Instance reference
            else:
                return None  # Fallback to None
        else:
            # Other string values
            return repr(value)
    else:
        # Fallback for other types
        return repr(value)


def _get_has_value_default(
    restrictions: List[RestrictionNode],
    prop_info: PropertyInfo,
    metamodel: Metamodel,
) -> List[Any]:
    """
    Extract all hasValue restriction values if present.
    Returns the values formatted for Python code generation.
    """
    defaults = []

    for restriction in restrictions:
        if restriction.has_value is not None:
            value = restriction.has_value
            # Format the value appropriately
            if prop_info.is_datatype_property:
                # Handle different Python types
                if isinstance(value, str):
                    defaults.append(repr(value))
                elif isinstance(value, (int, float, bool)):
                    defaults.append(repr(value))
                elif isinstance(value, (date, datetime, time)):
                    defaults.append(
                        repr(str(value))
                    )  # OGM currently uses strings for dates
                else:
                    defaults.append(repr(str(value)))
            else:  # Object property
                # Check if it's an instance reference
                if isinstance(value, str) and value in metamodel.instances:
                    defaults.append(value)  # Instance name
                elif isinstance(value, str) and value in metamodel.classes:
                    defaults.append(f"{value}()")  # Class instantiation
    return defaults


def create_annotated_field(
    class_name: str,
    prop_name: str,
    restrictions: List[RestrictionNode],
    metamodel: Metamodel,
    ctx: ConditionalImports,
) -> str:
    """
    Create an Annotated field definition following Pydantic standards.

    Type precedence:
    1. Literal enumerations (oneOf) - most specific for datatypes
    2. Qualified cardinality (onClass/onDataRange) - most specific constraint
    3. allValuesFrom - general type constraint
    4. Property range - default fallback
    """
    prop_info = metamodel.properties.get(prop_name)
    if not prop_info:
        return ""

    # Ensure property name is a valid Python identifier
    if not prop_name.isidentifier():
        # This shouldn't happen if parsing was done correctly, but just in case
        return ""

    # Collect type constraints from restrictions
    qualified_types = []  # From onClass/onDataRange with cardinality
    all_values_types = []  # From allValuesFrom
    has_value_defaults = []  # From hasValue
    literal_enumerations = []  # From oneOf

    # Also track datatype restrictions for qualified types
    datatype_restrictions_map = {}

    for r in restrictions:
        # Qualified cardinality types (onClass or onDataRange)
        if r.qualified_cardinality_on_class:
            qualified_types.append(r.qualified_cardinality_on_class)
            # Check if this qualified type has datatype restrictions
            if r.datatype_restriction:
                datatype_restrictions_map[r.qualified_cardinality_on_class] = (
                    r.datatype_restriction
                )

        # allValuesFrom types
        if r.all_values_from:
            if isinstance(r.all_values_from, list):
                all_values_types.extend(r.all_values_from)
            else:
                all_values_types.append(r.all_values_from)

        # hasValue defaults
        if r.has_value is not None:
            formatted_value = _format_property_value(r.has_value, prop_info, metamodel)
            if formatted_value:
                has_value_defaults.append(formatted_value)

        # Literal enumerations from restrictions
        if r.datatype_restriction and r.datatype_restriction.literal_enumeration:
            literal_enumerations.extend(r.datatype_restriction.literal_enumeration)

    # Check property-level literal enumerations
    for rt in prop_info.ranges:
        if (
            hasattr(rt, "datatype_restriction")
            and rt.datatype_restriction
            and rt.datatype_restriction.literal_enumeration
        ):
            literal_enumerations.extend(rt.datatype_restriction.literal_enumeration)

    # Determine the inner type based on precedence
    if literal_enumerations:
        # Literal enumeration takes highest precedence for datatypes
        unique_literals = list(dict.fromkeys(literal_enumerations))  # Remove duplicates
        if "Literal" not in ctx.typing_imports:
            ctx.typing_imports.append("Literal")
        inner_type = f"Literal[{', '.join(repr(v) for v in unique_literals)}]"

    elif qualified_types:
        # Qualified types have high precedence
        base_types = []
        for qt in qualified_types:
            if qt in metamodel.classes:
                base_types.append(qt)
            elif qt == "Class":  # Handle owl:Class
                base_types.append("GraphBaseModel")
                if "GraphBaseModel" not in ctx.ogm_imports:
                    ctx.ogm_imports.append("GraphBaseModel")
            else:
                # It's a datatype - check for custom restrictions
                if qt in datatype_restrictions_map:
                    # Has custom datatype restrictions - for now just use base type
                    base_types.append(_map_to_supported_datatypes(qt))
                else:
                    base_types.append(_map_to_supported_datatypes(qt))

        # Remove duplicates
        base_types = list(set(base_types))

        if len(base_types) == 1:
            inner_type = base_types[0]
        else:
            inner_type = f"Union[{', '.join(base_types)}]"
            if "Union" not in ctx.typing_imports:
                ctx.typing_imports.append("Union")

    elif all_values_types:
        # allValuesFrom has medium precedence
        base_types = []
        for avt in all_values_types:
            if avt in metamodel.classes:
                base_types.append(avt)
            elif avt == "Class":  # Handle owl:Class
                base_types.append("GraphBaseModel")
                if "GraphBaseModel" not in ctx.ogm_imports:
                    ctx.ogm_imports.append("GraphBaseModel")
            else:
                base_types.append(_map_to_supported_datatypes(avt))

        # Remove duplicates
        base_types = list(set(base_types))

        if len(base_types) == 1:
            inner_type = base_types[0]
        else:
            inner_type = f"Union[{', '.join(base_types)}]"
            if "Union" not in ctx.typing_imports:
                ctx.typing_imports.append("Union")

    else:
        # Fall back to property range
        # Detect unionOf facet on any restriction
        union_vals = None
        for r in restrictions:
            dr = getattr(r, "datatype_restriction", None)
            if dr:
                for facet in dr.facets:
                    if facet.facet == "unionOf" and isinstance(facet.value, list):
                        union_vals = facet.value
                        break
            if union_vals:
                break

        # named DataRange level
        if union_vals is None:
            for rt in prop_info.ranges:
                dr = rt.datatype_restriction
                if dr:
                    for f in dr.facets:
                        if f.facet == "unionOf" and isinstance(f.value, list):
                            union_vals = f.value
                            break
                if union_vals:
                    break

        # Build base_types either from unionOf or from ranges
        if union_vals is not None:
            base_types = [_map_to_supported_datatypes(v) for v in union_vals]

        # Get base element types
        else:
            base_types = []
            for range_type in prop_info.ranges:
                if range_type.is_datatype:
                    if range_type.datatype_restriction:
                        base_types.append(
                            _map_to_supported_datatypes(
                                range_type.datatype_restriction.base
                            )
                        )
                    else:
                        base_types.append(_map_to_supported_datatypes(range_type.name))
                else:
                    if range_type.name == "Class":
                        base_types.append("GraphBaseModel")
                        if "GraphBaseModel" not in ctx.ogm_imports:
                            ctx.ogm_imports.append("GraphBaseModel")
                    else:
                        base_types.append(range_type.name)

            if not base_types or base_types == ["Any"]:
                if prop_info.is_datatype_property:
                    base_types = ["str"]
                else:
                    base_types = ["GraphBaseModel"]
                    if "GraphBaseModel" not in ctx.ogm_imports:
                        ctx.ogm_imports.append("GraphBaseModel")

        # Remove duplicates and create type
        base_types = list(set(base_types))

        if len(base_types) == 1:
            inner_type = base_types[0]
        else:
            inner_type = f"Union[{', '.join(base_types)}]"
            if "Union" not in ctx.typing_imports:
                ctx.typing_imports.append("Union")

    # inner_type constraints
    # Add numeric and string constraints from datatype restrictions
    inner_constraint_map = {}  # To avoid duplicates

    for restriction in restrictions:
        if restriction.datatype_restriction:
            _add_facet_constraints(
                restriction.datatype_restriction.facets, inner_constraint_map
            )

    # Also check range type restrictions
    for range_type in prop_info.ranges:
        if range_type.datatype_restriction:
            _add_facet_constraints(
                range_type.datatype_restriction.facets, inner_constraint_map
            )

    # Build inner field constraints
    inner_field_constraints = []
    for key, value in inner_constraint_map.items():
        inner_field_constraints.append(f"{key}={value}")

    # Get all hasValue defaults if present
    has_value_defaults = _get_has_value_default(restrictions, prop_info, metamodel)

    # Determine cardinality from restrictions and property characteristics
    is_functional = _is_property_functional(prop_info, restrictions)
    is_required = False
    min_items = None
    max_items = None

    # Process restrictions
    for restriction in restrictions:
        if (
            (restriction.min_cardinality and restriction.min_cardinality >= 1)
            or (
                restriction.min_qualified_cardinality
                and restriction.min_qualified_cardinality >= 1
            )
            or (restriction.exact_cardinality and restriction.exact_cardinality >= 1)
            or (
                restriction.exact_qualified_cardinality
                and restriction.exact_qualified_cardinality >= 1
            )
        ):
            is_required = True

        # For lists (non-functional properties)
        if not is_functional:
            if restriction.min_cardinality is not None:
                min_items = max(min_items or 0, restriction.min_cardinality)
            elif restriction.min_qualified_cardinality is not None:
                min_items = max(min_items or 0, restriction.min_qualified_cardinality)
            if restriction.max_cardinality is not None:
                max_items = min(max_items or float("inf"), restriction.max_cardinality)
            elif restriction.max_qualified_cardinality is not None:
                max_items = min(
                    max_items or float("inf"),
                    restriction.max_qualified_cardinality,
                )
            if restriction.exact_cardinality is not None:
                min_items = restriction.exact_cardinality
                max_items = restriction.exact_cardinality
            elif restriction.exact_qualified_cardinality is not None:
                min_items = restriction.exact_qualified_cardinality
                max_items = restriction.exact_qualified_cardinality

    # Handle functional vs non-functional properties
    if is_functional:
        # Single value property
        PROPERTY_LISTNESS_REGISTRY[(class_name, prop_name)] = False

        if is_required and not has_value_defaults:
            if inner_field_constraints:
                if "Field" not in ctx.pydantic_imports:
                    ctx.pydantic_imports.append("Field")
                return f"{prop_name}: {inner_type} = Field({', '.join(inner_field_constraints)})"
            else:
                return f"{prop_name}: {inner_type}"
        else:
            # has default value or is optional
            if has_value_defaults:
                has_value_default = (
                    has_value_defaults[0] if has_value_defaults else None
                )
                if inner_field_constraints:
                    if "Field" not in ctx.pydantic_imports:
                        ctx.pydantic_imports.append("Field")
                    new_inner_field_constraints = copy(inner_field_constraints)
                    new_inner_field_constraints.insert(
                        0, f"default={has_value_default}"
                    )
                    return f"{prop_name}: {inner_type} = Field({', '.join(new_inner_field_constraints)})"
                else:
                    return f"{prop_name}: {inner_type} = {has_value_default}"
            else:
                # Optional without default
                if "Optional" not in ctx.typing_imports:
                    ctx.typing_imports.append("Optional")
                if inner_field_constraints:
                    if "Field" not in ctx.pydantic_imports:
                        ctx.pydantic_imports.append("Field")
                    new_inner_field_constraints = copy(inner_field_constraints)
                    new_inner_field_constraints.insert(0, "default=None")
                    return f"{prop_name}: Optional[{inner_type}] = Field({', '.join(new_inner_field_constraints)})"
                else:
                    return f"{prop_name}: Optional[{inner_type}] = None"

    else:  # List property
        PROPERTY_LISTNESS_REGISTRY[(class_name, prop_name)] = True

        default_value = (
            f"[{', '.join(has_value_defaults)}]" if has_value_defaults else None
        )

        outer_list_constraint = []
        if min_items is not None and min_items > 0:
            outer_list_constraint.append(f"min_length={min_items}")
        if max_items is not None and (0 < max_items < float("inf")):
            outer_list_constraint.append(f"max_length={max_items}")

        if inner_field_constraints:
            if "Field" not in ctx.pydantic_imports:
                ctx.pydantic_imports.append("Field")
            if "Annotated" not in ctx.typing_imports:
                ctx.typing_imports.append("Annotated")
            inner_type_str = (
                f"Annotated[{inner_type}, Field({', '.join(inner_field_constraints)})]"
            )
        else:
            inner_type_str = inner_type

        if outer_list_constraint:
            if "Field" not in ctx.pydantic_imports:
                ctx.pydantic_imports.append("Field")
            if "Annotated" not in ctx.typing_imports:
                ctx.typing_imports.append("Annotated")
            if default_value:
                new_outer_list_constraint = copy(outer_list_constraint)
                new_outer_list_constraint.insert(0, f"default={default_value}")
                return f"{prop_name}: Annotated[list[{inner_type_str}], Field({', '.join(new_outer_list_constraint)})]"
            elif min_items is not None and min_items > 0:
                return f"{prop_name}: Annotated[list[{inner_type_str}], Field({', '.join(outer_list_constraint)})]"
            else:
                return f"{prop_name}: Annotated[list[{inner_type_str}], Field({', '.join(outer_list_constraint)})] = []"
        else:
            if default_value:
                return f"{prop_name}: list[{inner_type_str}] = {default_value}"
            else:
                return f"{prop_name}: list[{inner_type_str}] = []"
                # return f"{prop_name}: Annotated[List[{inner_type_str}], Field(default_factory=list)]"


def generate_classes_and_instances(
    metamodel: Metamodel,
    ordered_classes_and_instances: List[str],
    ctx: ConditionalImports,
) -> List[str]:
    """
    Emits Python code for all ontology classes and instance skeletons
    in topological order (no instance property values yet).
    """
    lines = [
        "",
        "# ==========================================================================================",
        "#                                  CLASSES AND INSTANCES",
        "# ==========================================================================================",
        "",
    ]

    has_some_entity = False

    # Collect all property mappings for @irirefs decorator
    property_mappings = {}
    for class_name, class_info in metamodel.classes.items():
        mappings = {}
        for prop_name in class_info.properties:
            if prop_name in metamodel.properties:
                mappings[prop_name] = prop_name
        if mappings:
            property_mappings[class_name] = mappings

    # Helper to check if any ancestor has properties (and thus would have @irirefs), to know whether to include rdfs_isDefinedBy
    def _class_or_ancestors_have_properties(class_name: str) -> bool:
        """Check if this class or any of its ancestors have properties."""
        if class_name in property_mappings:
            return True

        class_info = metamodel.classes.get(class_name)
        if class_info:
            for parent in class_info.superclasses:
                if _class_or_ancestors_have_properties(parent):
                    return True
        return False

    for entity_name in ordered_classes_and_instances:
        if entity_name in metamodel.classes:
            # Generate class
            class_info = metamodel.classes[entity_name]

            # Generate @irirefs decorator if this class has properties
            if entity_name in property_mappings:
                related_ontology = metamodel.classes[entity_name].is_defined_by
                ont_python_name = metamodel.ontologies[related_ontology].python_name

                mappings = property_mappings[entity_name]
                if len(mappings) == 1:
                    for prop_name, prop_class_name in mappings.items():
                        lines.append(
                            f"@{ont_python_name}.irirefs({prop_name}={prop_class_name})"
                        )
                else:
                    lines.append(f"@{ont_python_name}.irirefs(")
                    for prop_name, prop_class_name in mappings.items():
                        lines.append(f"    {prop_name}={prop_class_name},")
                    lines.append(")")

            if class_info.superclasses:
                base_classes = class_info.superclasses
            else:
                base_classes = ["GraphBaseModel"]
                if "GraphBaseModel" not in ctx.ogm_imports:
                    ctx.ogm_imports.append("GraphBaseModel")

            lines.append(f"class {entity_name}({', '.join(base_classes)}):")
            has_some_entity = True

            class_has_lines = False

            # Docstring
            docstring_lines = []
            if class_info.owl_metadata:
                docstring_lines.append(
                    f"Extra Metadata/Annotations/Semantics for {entity_name}:"
                )
                docstring_lines.extend(
                    format_extra_metadata_for_docstring(
                        class_info.owl_metadata, indent=4
                    )
                )

            # Add enumeration members if any
            if getattr(class_info, "enumeration_members", None):
                enum_list = []
                for member in class_info.enumeration_members:
                    if member in metamodel.instances:
                        enum_list.append(str(metamodel.instances[member].iri))
                    else:
                        enum_list.append(str(member))
                if enum_list:
                    docstring_lines.append("Enumeration Members:")
                    for m in enum_list:
                        docstring_lines.append(f"  - {m}")

            if docstring_lines:
                lines.append('    """')
                for line in docstring_lines:
                    lines.append(f"    {(line)}")
                lines.append('    """')

                class_has_lines = True

            # Only add rdfs_isDefinedBy if this class and its ancestors don't have @irirefs
            if not _class_or_ancestors_have_properties(entity_name):
                lines.append(
                    f"    rdfs_isDefinedBy = {metamodel.ontologies[class_info.is_defined_by].python_name}"
                )
                class_has_lines = True
            if class_info.labels:
                lines.append(f"    rdfs_label_clz = {repr(set(class_info.labels))}")
                class_has_lines = True
            if class_info.comments:
                lines.append(f"    rdfs_comment_clz = {repr(set(class_info.comments))}")
                class_has_lines = True

            # Add properties
            for prop_name in class_info.properties:
                prop_info = metamodel.properties.get(prop_name)
                if prop_info:
                    restrictions = [
                        r for r in class_info.restrictions if r.on_property == prop_name
                    ]
                    field_def = create_annotated_field(
                        class_info.name,
                        prop_name,
                        restrictions,
                        metamodel,
                        ctx,
                    )
                    if field_def:
                        lines.append(f"    {field_def}")
                        class_has_lines = True
            if not class_has_lines:
                lines.append("    pass")

            lines.append("")

        elif entity_name in metamodel.instances:
            # generate instance (without object property values)
            instance_info = metamodel.instances[entity_name]

            if not instance_info.types:
                continue

            has_some_entity = True

            # Add docstring if there's metadata
            docstring_lines = []
            if instance_info.owl_metadata:
                docstring_lines.append(
                    f"Extra Metadata/Annotations/Semantics for {entity_name}:"
                )
                docstring_lines.extend(
                    format_extra_metadata_for_docstring(
                        instance_info.owl_metadata, indent=4
                    )
                )

            if docstring_lines:
                lines.append('"""')
                for line in docstring_lines:
                    lines.append(line)
                lines.append('"""')

            class_type = instance_info.types[0]
            lines.append(f"{entity_name} = {class_type}(")
            lines.append(f'    instance_iri="{instance_info.iri}",')

            if instance_info.labels:
                lines.append(f"    rdfs_label={repr(set(instance_info.labels))},")
            if instance_info.comments:
                lines.append(f"    rdfs_comment={repr(set(instance_info.comments))},")

            # Only add datatype properties in initial creation
            for prop_name, values in instance_info.property_values.items():
                prop_info = metamodel.properties.get(prop_name)
                if prop_info and (
                    prop_info.is_datatype_property
                    or prop_info.is_object_property
                    or prop_info.is_transitive
                ):
                    class_name = instance_info.types[0]
                    is_list_type = _get_is_list_type(class_name, prop_name, metamodel)

                    if is_list_type:
                        formatted_values = []
                        for v in values:
                            if isinstance(v, str) and v in metamodel.instances:
                                formatted_values.append(v)
                            else:
                                fv = _format_property_value(v, prop_info, metamodel)
                                if fv is not None:
                                    formatted_values.append(fv)
                        if formatted_values:
                            joined = ", ".join(formatted_values)
                            lines.append(f"    {prop_name}=[{joined}],")
                    else:
                        v = values[0] if values else None
                        if v is not None:
                            if isinstance(v, str) and v in metamodel.instances:
                                lines.append(f"    {prop_name}={v},")
                            else:
                                formatted = _format_property_value(
                                    v, prop_info, metamodel
                                )
                                if formatted is not None:
                                    lines.append(f"    {prop_name}={formatted},")
            lines.append(")\n")

    if has_some_entity:
        return lines
    else:
        return []


# ============================================================================================================================================================================================================================================================
# ============================== Dumping Logic: Main Entry Point =============================================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def dump_to_py(
    metamodel: Metamodel,
    ordered_ontology_data: Dict[str, Tuple[List[str], List[str]]],
    sorted_instances_and_classes: List[str],
    input_file: str,
    output_file: str,
    property_style: str = "explicit",
    fresh_llm_generation: bool = False,
):
    """
    Orchestrator which calls all line generation functions and compiles them to produce the final script.
    """
    ctx = ConditionalImports()

    lines = []
    lines.extend(generate_script_docstring(metamodel, input_file, fresh_llm_generation))
    lines_two = []
    lines_two.extend(generate_ontologies(metamodel, ctx))
    lines_two.extend(
        generate_object_properties(
            metamodel, ordered_ontology_data, ctx, property_style
        )
    )
    lines_two.extend(
        generate_datatype_properties(
            metamodel, ordered_ontology_data, ctx, property_style
        )
    )
    lines_two.extend(
        generate_classes_and_instances(metamodel, sorted_instances_and_classes, ctx)
    )

    lines.extend(generate_imports(ctx))

    lines.extend(lines_two)

    # Write to file
    with open(output_file, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")
