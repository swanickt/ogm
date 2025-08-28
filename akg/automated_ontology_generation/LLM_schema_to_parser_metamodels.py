"""
LLM Schema → Parser Metamodel Conversion (for OGM pipeline)
===========================================================
Converts validated, LLM-authored ontology schemas into the internal metamodel
used by the parser/post-processor and OGM code generator.

Key Concepts & Purpose:
-----------------------
- Translates `OntologySchema` / `OntologyPatchSchema` (LLM-facing schemas from `ontology_schema.py`) into `akg.parser` Metamodel structures.
- Preserves OWL-aligned semantics needed for OGM generation: domains, ranges, per-class property restrictions (cardinality, allValuesFrom), labels/comments, and basic property characteristics (e.g., transitivity).

Main Components:
----------------
- **ontology_schema_to_metamodel**: Build a fresh `Metamodel` (TBox only) from a complete `OntologySchema`.
- **apply_ontology_patch**: Deep-copy and extend a metamodel with new properties/classes and class extensions (additive; no edits/removals).
- **apply_ontology_patch_with_validation**: Non-raising variant of the above function that returns an accumulated list of errors and validation issues upon failure.
- **validate_ontology_patch**: Apply the patch and run the metamodel post-processor.
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional

from akg.automated_ontology_generation.ontology_schema import (
    ClassDefinition,
    DatatypePropertyDefinition,
    ObjectPropertyDefinition,
    OntologyPatchSchema,
    OntologySchema,
)
from akg.parser.metamodels import (
    DatatypeFacet,
    DatatypeRestriction,
    Metamodel,
    OntologyInfo,
    ClassInfo,
    PropertyInfo,
    TypeInfo,
    RestrictionNode,
)

# ==========================================================
# ==================== Custom Exception ====================
# ==========================================================


class ConversionError(Exception):
    """Raised when schema -> metamodel conversion or patching fails."""


# =====================================================================
# ======================== Conversion Helpers =========================
# =====================================================================

# Facet metadata
_STRING_FACET_MAPPINGS = (
    ("pattern", "xsd:string"),
    ("length", "xsd:nonNegativeInteger"),
    ("minLength", "xsd:nonNegativeInteger"),
    ("maxLength", "xsd:nonNegativeInteger"),
)

_NUMERIC_FACET_FIELDS = ("minInclusive", "maxInclusive", "minExclusive", "maxExclusive")


def _convert_object_property(
    prop: ObjectPropertyDefinition, ontology_namespace_iri: str
) -> PropertyInfo:
    """
    Convert an LLM schema `ObjectPropertyDefinition` to a `PropertyInfo` instance for the metamodel.
    """
    range_type_infos = []
    if isinstance(prop.range, list):
        for cls_name in prop.range:
            range_type_infos.append(TypeInfo(name=cls_name, is_datatype=False))
    else:
        range_type_infos.append(TypeInfo(name=prop.range, is_datatype=False))

    labels = [prop.label] if prop.label else []
    comments = [prop.comment] if prop.comment else []

    return PropertyInfo(
        name=prop.name,
        iri=f"{ontology_namespace_iri}/{prop.name}",
        is_object_property=True,
        is_datatype_property=False,
        domains=[],  # populated below per class
        ranges=range_type_infos,
        labels=labels,
        comments=comments,
        is_defined_by=ontology_namespace_iri,
        is_transitive=prop.is_transitive,
    )


def _convert_datatype_property(
    prop: DatatypePropertyDefinition, ontology_namespace_iri: str
) -> PropertyInfo:
    """
    Convert an LLM schema `DatatypePropertyDefinition` to a `PropertyInfo` instance for the metamodel.
    """
    facets: List[DatatypeFacet] = []
    # String facets
    if prop.string_facets is not None:
        for facet_name, facet_datatype in _STRING_FACET_MAPPINGS:
            value = getattr(prop.string_facets, facet_name, None)
            if value is not None:
                facets.append(
                    DatatypeFacet(
                        facet=facet_name, value=value, value_datatype=facet_datatype
                    )
                )

    # Numeric facets
    if prop.numeric_facets is not None:
        xsd_type = "xsd:integer" if prop.datatype_range == "int" else "xsd:float"
        for facet_name in _NUMERIC_FACET_FIELDS:
            value = getattr(prop.numeric_facets, facet_name, None)
            if value is not None:
                facets.append(
                    DatatypeFacet(
                        facet=facet_name, value=value, value_datatype=xsd_type
                    )
                )

    # Only single-type datatypes can carry a restriction
    restriction: Optional[DatatypeRestriction] = None
    if facets and isinstance(prop.datatype_range, str):
        restriction = DatatypeRestriction(base=prop.datatype_range, facets=facets)

    # Build ranges
    range_type_infos: List[TypeInfo] = []
    if isinstance(prop.datatype_range, list):
        for type_name in prop.datatype_range:
            range_type_infos.append(TypeInfo(name=type_name, is_datatype=True))
    else:
        range_type_infos.append(
            TypeInfo(
                name=prop.datatype_range,
                is_datatype=True,
                datatype_restriction=restriction,
            )
        )

    labels = [prop.label] if prop.label else []
    comments = [prop.comment] if prop.comment else []

    return PropertyInfo(
        name=prop.name,
        iri=f"{ontology_namespace_iri}/{prop.name}",
        is_object_property=False,
        is_datatype_property=True,
        domains=[],  # populated below per class
        ranges=range_type_infos,
        labels=labels,
        comments=comments,
        is_defined_by=ontology_namespace_iri,
    )


def _ensure_known_props(
    cls_name: str,
    obj_props: list[str],
    dt_props: list[str],
    properties: dict[str, PropertyInfo],
) -> None:
    """
    Ensure all properties referenced by a class exist in the global property map.
    """
    missing_obj = [p for p in obj_props if p not in properties]
    missing_dt = [p for p in dt_props if p not in properties]
    if missing_obj or missing_dt:
        problems = []
        if missing_obj:
            problems.append(f"unknown object properties: {missing_obj}")
        if missing_dt:
            problems.append(f"unknown datatype properties: {missing_dt}")
        raise ConversionError(
            f"[OntologySchema -> Metamodel] Class '{cls_name}' references "
            + "; ".join(problems)
        )


def _process_class_property_usage_restrictions(
    cls_name: str, schema: OntologySchema, properties: Dict[str, PropertyInfo]
) -> List[RestrictionNode]:
    """
    Convert class-level property usage entries into `RestrictionNode`s.
    """
    cls = next((c for c in schema.classes if c.name == cls_name), None)
    if not cls:
        raise ConversionError(f"Class '{cls_name}' not found in schema")

    restrictions: List[RestrictionNode] = []
    used_property_names = set(cls.object_properties + cls.datatype_properties)

    for usage in cls.property_usage_restrictions:
        prop_name = usage.property_name

        # Add class as domain for that property
        if prop_name in properties and cls.name not in properties[prop_name].domains:
            properties[prop_name].domains.append(cls.name)

        # Handle range override (allValuesFrom)
        if usage.range_override is not None:
            # Create a restriction for the range override
            range_list = (
                usage.range_override
                if isinstance(usage.range_override, list)
                else [usage.range_override]
            )
            restrictions.append(
                RestrictionNode(
                    on_property=prop_name,
                    all_values_from=range_list
                    if len(range_list) > 1
                    else range_list[0],
                )
            )

        # If there's any cardinality facets, add restriction
        has_cardinality = (
            usage.min_cardinality is not None
            or usage.max_cardinality is not None
            or usage.exact_cardinality is not None
        )
        if has_cardinality:
            restrictions.append(
                RestrictionNode(
                    on_property=prop_name,
                    min_cardinality=usage.min_cardinality,
                    max_cardinality=usage.max_cardinality,
                    exact_cardinality=usage.exact_cardinality,
                )
            )
        # Remove from used_property_names so that later we only add domains for props not in usage
        used_property_names.discard(prop_name)

    # Also set domain for properties used by this class but without restrictions
    for prop_name in used_property_names:
        if prop_name in properties and cls.name not in properties[prop_name].domains:
            properties[prop_name].domains.append(cls.name)

    return restrictions


def _sort_patch_classes_by_inheritance(
    classes: List[ClassDefinition], existing_metamodel: Metamodel
) -> List[ClassDefinition]:
    """
    Sort new classes so that parent classes come before child classes.
    Handles both inheritance within the patch and from existing classes.
    """
    if not classes:
        return []

    # Build dependency graph
    new_class_names = {cls.name for cls in classes}
    class_map = {cls.name: cls for cls in classes}

    # Perform topological sort
    sorted_list: List[ClassDefinition] = []
    remaining = set(class_map.keys())

    while remaining:
        # Find classes with no unprocessed dependencies
        ready = []
        for class_name in remaining:
            cls = class_map[class_name]
            # Check if all parent classes in the patch have been processed
            parents_in_patch = [p for p in cls.superclasses if p in new_class_names]
            if all(p in [c.name for c in sorted_list] for p in parents_in_patch):
                # Also verify external parents exist
                external_parents = [
                    p for p in cls.superclasses if p not in new_class_names
                ]

                for parent in external_parents:
                    if parent not in existing_metamodel.classes:
                        raise ConversionError(
                            f"Class '{class_name}' inherits from unknown class '{parent}'"
                        )
                ready.append(class_name)

        if not ready:
            # Circular dependency among remaining classes
            raise ConversionError(
                f"Circular inheritance detected among classes: {list(remaining)}"
            )

        # Add ready classes to sorted list
        for class_name in ready:
            sorted_list.append(class_map[class_name])
            remaining.remove(class_name)

    return sorted_list


# ==========================================================
# ==================== Main Conversion =====================
# ==========================================================


def ontology_schema_to_metamodel(schema: OntologySchema) -> Metamodel:
    """
    Convert a validated `OntologySchema` into a `Metamodel` for the `akg.parser` OGM pipeline.
    """
    # Ontology Metadata
    comments = [schema.comment] if schema.comment else []

    ontology = OntologyInfo(
        python_name=schema.name,
        namespace=schema.name,
        namespace_iri=f"https://akg/{schema.name}",
        base_url="https://akg/",
        owl_version_info="0.0.1",
        comments=comments,
    )

    ontologies = {ontology.namespace_iri: ontology}

    # Property Metadata
    properties = {}

    for prop in schema.object_properties:
        prop_info = _convert_object_property(prop, ontology.namespace_iri)
        properties[prop.name] = prop_info

    for prop in schema.datatype_properties:
        prop_info = _convert_datatype_property(prop, ontology.namespace_iri)
        properties[prop.name] = prop_info

    # Class Metadata
    classes = {}
    for cls in schema.classes:
        _ensure_known_props(
            cls.name, cls.object_properties, cls.datatype_properties, properties
        )
        restrictions = _process_class_property_usage_restrictions(
            cls.name, schema, properties
        )

        labels = [cls.label] if cls.label else []
        comments = [cls.comment] if cls.comment else []

        # Build the ClassInfo instance
        class_info = ClassInfo(
            name=cls.name,
            iri=f"{ontology.namespace_iri}/{cls.name}",
            superclasses=cls.superclasses,
            labels=labels,
            comments=comments,
            is_defined_by=ontology.namespace_iri,
            properties=cls.object_properties + cls.datatype_properties,
            restrictions=restrictions,
        )
        classes[cls.name] = class_info

    # final metamodel
    return Metamodel(ontologies=ontologies, classes=classes, properties=properties)


def apply_ontology_patch(
    base_metamodel: Metamodel, patch: OntologyPatchSchema, ontology_namespace_iri: str
) -> Metamodel:
    """
    Apply an `OntologyPatchSchema` to an existing `Metamodel`.
    """
    # Deep copy to avoid mutating original
    metamodel = copy.deepcopy(base_metamodel)

    ontologies = metamodel.ontologies
    classes = metamodel.classes
    properties = metamodel.properties

    # Get primary ontology for namespace
    if ontology_namespace_iri not in ontologies:
        raise ConversionError(
            f"Base metamodel does not contain the relevant ontology: {ontology_namespace_iri}"
        )

    new_class_names = set()

    # 1. Add new object properties
    for prop in patch.add_object_properties:
        if prop.name in properties:
            raise ConversionError(f"Property '{prop.name}' already exists in metamodel")

        prop_info = _convert_object_property(prop, ontology_namespace_iri)
        properties[prop.name] = prop_info

    # 2. Add new datatype properties
    for prop in patch.add_datatype_properties:
        if prop.name in properties:
            raise ConversionError(f"Property '{prop.name}' already exists in metamodel")

        prop_info = _convert_datatype_property(prop, ontology_namespace_iri)
        properties[prop.name] = prop_info

    # 3. Add new classes (sorted)
    sorted_classes = _sort_patch_classes_by_inheritance(patch.add_classes, metamodel)

    for cls in sorted_classes:
        _ensure_known_props(
            cls.name, cls.object_properties, cls.datatype_properties, properties
        )

        if cls.name in classes:
            raise ConversionError(f"Class '{cls.name}' already exists in metamodel")

        # Validate superclasses exist
        for parent in cls.superclasses:
            if parent not in classes and parent not in new_class_names:
                raise ConversionError(
                    f"Class '{cls.name}' inherits from unknown class '{parent}'"
                )

        # Validate properties exist
        for prop_name in cls.object_properties:
            if prop_name not in properties:
                raise ConversionError(
                    f"Class '{cls.name}' uses unknown object property '{prop_name}'"
                )

        for prop_name in cls.datatype_properties:
            if prop_name not in properties:
                raise ConversionError(
                    f"Class '{cls.name}' uses unknown datatype property '{prop_name}'"
                )

        restrictions: List[RestrictionNode] = []
        used_property_names = set(cls.object_properties + cls.datatype_properties)

        for usage in cls.property_usage_restrictions:
            prop_name = usage.property_name

            # Validate property is declared
            if prop_name not in used_property_names:
                raise ConversionError(
                    f"Class '{cls.name}' has restriction for '{prop_name}' but doesn't declare using it"
                )

            # Add class as domain for property
            if prop_name in properties:
                if cls.name not in properties[prop_name].domains:
                    properties[prop_name].domains.append(cls.name)

            # Create restriction nodes
            if usage.range_override is not None:
                range_list = (
                    usage.range_override
                    if isinstance(usage.range_override, list)
                    else [usage.range_override]
                )
                restrictions.append(
                    RestrictionNode(
                        on_property=prop_name,
                        all_values_from=range_list
                        if len(range_list) > 1
                        else range_list[0],
                    )
                )

            has_cardinality = (
                usage.min_cardinality is not None
                or usage.max_cardinality is not None
                or usage.exact_cardinality is not None
            )
            if has_cardinality:
                restrictions.append(
                    RestrictionNode(
                        on_property=prop_name,
                        min_cardinality=usage.min_cardinality,
                        max_cardinality=usage.max_cardinality,
                        exact_cardinality=usage.exact_cardinality,
                    )
                )

            # Remove from set so we don't add domain twice
            used_property_names.discard(prop_name)

        # Add domains for properties without restrictions
        for prop_name in used_property_names:
            if prop_name in properties:
                if cls.name not in properties[prop_name].domains:
                    properties[prop_name].domains.append(cls.name)

        labels = [cls.label] if cls.label else []
        comments = [cls.comment] if cls.comment else []

        # Build the ClassInfo instance
        class_info = ClassInfo(
            name=cls.name,
            iri=f"{ontology_namespace_iri}/{cls.name}",
            superclasses=cls.superclasses,
            labels=labels,
            comments=comments,
            is_defined_by=ontology_namespace_iri,
            properties=cls.object_properties + cls.datatype_properties,
            restrictions=restrictions,
        )
        classes[cls.name] = class_info
        new_class_names.add(cls.name)

    # 4. Extend existing classes
    for ext in patch.extend_classes:
        if ext.class_name not in classes:
            raise ConversionError(
                f"Cannot extend non-existent class '{ext.class_name}'"
            )

        cls = classes[ext.class_name]

        # Add labels and comments
        if ext.add_labels:
            cls.labels.extend(ext.add_labels)
        if ext.add_comments:
            cls.comments.extend(ext.add_comments)

        # Validate and add properties
        for prop_name in ext.add_object_properties:
            if prop_name not in properties:
                raise ConversionError(
                    f"Cannot add unknown object property '{prop_name}' to class '{ext.class_name}'"
                )

            prop = properties[prop_name]
            if not prop.is_object_property:
                raise ConversionError(
                    f"Property '{prop_name}' is not an object property"
                )

            # Add to class if not already present
            if prop_name in cls.properties:
                raise ConversionError(
                    f"Class '{ext.class_name}' already has property '{prop_name}' "
                    f"(do not repeat existing properties)."
                )

            cls.properties.append(prop_name)
            if cls.name not in prop.domains:
                prop.domains.append(cls.name)

        for prop_name in ext.add_datatype_properties:
            if prop_name not in properties:
                raise ConversionError(
                    f"Cannot add unknown datatype property '{prop_name}' to class '{ext.class_name}'"
                )

            prop = properties[prop_name]
            if not prop.is_datatype_property:
                raise ConversionError(
                    f"Property '{prop_name}' is not a datatype property"
                )

            # Add to class if not already present
            if prop_name in cls.properties:
                raise ConversionError(
                    f"Class '{ext.class_name}' already has property '{prop_name}' "
                    f"(do not repeat existing properties)."
                )

            cls.properties.append(prop_name)
            if cls.name not in prop.domains:
                prop.domains.append(cls.name)

        # Add property usage restrictions
        for usage in ext.property_usage_restrictions:
            # Validate property is being added
            if usage.property_name not in properties:
                raise ConversionError(
                    f"Restriction for unknown property '{usage.property_name}' on class '{ext.class_name}'"
                )

            if usage.property_name not in (
                ext.add_object_properties + ext.add_datatype_properties
            ):
                raise ConversionError(
                    f"Restriction for '{usage.property_name}' on '{ext.class_name}' is not allowed "
                    f"(only properties added in this extend block may be restricted)."
                )

            if usage.range_override is not None:
                range_list = (
                    usage.range_override
                    if isinstance(usage.range_override, list)
                    else [usage.range_override]
                )

                cls.restrictions.append(
                    RestrictionNode(
                        on_property=usage.property_name,
                        all_values_from=range_list
                        if len(range_list) > 1
                        else range_list[0],
                    )
                )

            if any(
                [usage.min_cardinality, usage.max_cardinality, usage.exact_cardinality]
            ):
                cls.restrictions.append(
                    RestrictionNode(
                        on_property=usage.property_name,
                        min_cardinality=usage.min_cardinality,
                        max_cardinality=usage.max_cardinality,
                        exact_cardinality=usage.exact_cardinality,
                    )
                )

    return Metamodel(
        ontologies=ontologies,
        classes=classes,
        properties=properties,
        instances=metamodel.instances,
    )


# Non-raising patch apply (collect errors/warnings)
def apply_ontology_patch_with_validation(
    base_metamodel: Metamodel, patch: OntologyPatchSchema, ontology_namespace_iri: str
) -> tuple[Optional[Metamodel], List[str], List[str]]:
    """
    Apply patch and collect all errors/warnings instead of raising.
    Returns: (patched_metamodel or None, errors, warnings)
    """
    errors: List[str] = []
    warnings: List[str] = []

    # Deep copy to avoid mutating original
    metamodel = copy.deepcopy(base_metamodel)
    ontologies = metamodel.ontologies
    classes = metamodel.classes
    properties = metamodel.properties

    # Check primary ontology
    if ontology_namespace_iri not in ontologies:
        errors.append(
            f"Base metamodel does not contain the relevant ontology: {ontology_namespace_iri}"
        )
        return None, errors, warnings

    new_class_names = set()

    # 1. Add new object properties
    for prop in patch.add_object_properties:
        if prop.name in properties:
            errors.append(f"Property '{prop.name}' already exists in metamodel")
            continue
        try:
            prop_info = _convert_object_property(prop, ontology_namespace_iri)
            properties[prop.name] = prop_info
        except Exception as e:
            errors.append(f"Failed to convert object property '{prop.name}': {e}")

    # 2. Add new datatype properties
    for prop in patch.add_datatype_properties:
        if prop.name in properties:
            errors.append(f"Property '{prop.name}' already exists in metamodel")
            continue
        try:
            prop_info = _convert_datatype_property(prop, ontology_namespace_iri)
            properties[prop.name] = prop_info
        except Exception as e:
            errors.append(f"Failed to convert datatype property '{prop.name}': {e}")

    # 3. Add new classes (sorted)
    try:
        sorted_classes = _sort_patch_classes_by_inheritance(
            patch.add_classes, metamodel
        )
    except Exception as e:
        errors.append(f"Failed to sort classes by inheritance: {e}")
        sorted_classes = patch.add_classes  # Fall back to unsorted

    for cls in sorted_classes:
        if cls.name in classes:
            errors.append(f"Class '{cls.name}' already exists in metamodel")
            continue

        # Validate superclasses
        for parent in cls.superclasses:
            if parent not in classes and parent not in new_class_names:
                warnings.append(
                    f"Class '{cls.name}' inherits from unknown class '{parent}'"
                )

        # Validate properties
        for prop_name in cls.object_properties:
            if prop_name not in properties:
                errors.append(
                    f"Class '{cls.name}' uses unknown object property '{prop_name}'"
                )

        for prop_name in cls.datatype_properties:
            if prop_name not in properties:
                errors.append(
                    f"Class '{cls.name}' uses unknown datatype property '{prop_name}'"
                )

        # Process restrictions
        restrictions: List[RestrictionNode] = []
        used_property_names = set(cls.object_properties + cls.datatype_properties)

        for usage in cls.property_usage_restrictions:
            prop_name = usage.property_name
            if prop_name not in used_property_names:
                warnings.append(
                    f"Class '{cls.name}' has restriction for '{prop_name}' but doesn't declare using it"
                )

            # Continue building even with warnings
            if prop_name in properties:
                if cls.name not in properties[prop_name].domains:
                    properties[prop_name].domains.append(cls.name)

            # Create restriction nodes
            if usage.range_override is not None:
                range_list = (
                    usage.range_override
                    if isinstance(usage.range_override, list)
                    else [usage.range_override]
                )
                restrictions.append(
                    RestrictionNode(
                        on_property=prop_name,
                        all_values_from=range_list
                        if len(range_list) > 1
                        else range_list[0],
                    )
                )

            if any(
                [usage.min_cardinality, usage.max_cardinality, usage.exact_cardinality]
            ):
                restrictions.append(
                    RestrictionNode(
                        on_property=prop_name,
                        min_cardinality=usage.min_cardinality,
                        max_cardinality=usage.max_cardinality,
                        exact_cardinality=usage.exact_cardinality,
                    )
                )

            used_property_names.discard(prop_name)

        # Add domains for remaining properties
        for prop_name in used_property_names:
            if prop_name in properties:
                if cls.name not in properties[prop_name].domains:
                    properties[prop_name].domains.append(cls.name)

        # Build ClassInfo even if there were warnings
        labels = [cls.label] if cls.label else []
        comments = [cls.comment] if cls.comment else []

        class_info = ClassInfo(
            name=cls.name,
            iri=f"{ontology_namespace_iri}/{cls.name}",
            superclasses=cls.superclasses,
            labels=labels,
            comments=comments,
            is_defined_by=ontology_namespace_iri,
            properties=cls.object_properties + cls.datatype_properties,
            restrictions=restrictions,
        )
        classes[cls.name] = class_info
        new_class_names.add(cls.name)

    # 4. Extend existing classes
    for ext in patch.extend_classes:
        if ext.class_name not in classes:
            errors.append(f"Cannot extend non-existent class '{ext.class_name}'")
            continue

        cls = classes[ext.class_name]

        # Add labels and comments
        if ext.add_labels:
            cls.labels.extend(ext.add_labels)
        if ext.add_comments:
            cls.comments.extend(ext.add_comments)

        # Process object properties
        for prop_name in ext.add_object_properties:
            if prop_name not in properties:
                errors.append(
                    f"Cannot add unknown object property '{prop_name}' to class '{ext.class_name}'"
                )
                continue

            prop = properties[prop_name]
            if not prop.is_object_property:
                errors.append(f"Property '{prop_name}' is not an object property")
                continue

            if prop_name in cls.properties:
                warnings.append(
                    f"Class '{ext.class_name}' already has property '{prop_name}'"
                )
                continue

            cls.properties.append(prop_name)
            if cls.name not in prop.domains:
                prop.domains.append(cls.name)

        # Process datatype properties
        for prop_name in ext.add_datatype_properties:
            if prop_name not in properties:
                errors.append(
                    f"Cannot add unknown datatype property '{prop_name}' to class '{ext.class_name}'"
                )
                continue

            prop = properties[prop_name]
            if not prop.is_datatype_property:
                errors.append(f"Property '{prop_name}' is not a datatype property")
                continue

            if prop_name in cls.properties:
                warnings.append(
                    f"Class '{ext.class_name}' already has property '{prop_name}'"
                )
                continue

            cls.properties.append(prop_name)
            if cls.name not in prop.domains:
                prop.domains.append(cls.name)

        # Process restrictions
        for usage in ext.property_usage_restrictions:
            if usage.property_name not in properties:
                errors.append(
                    f"Restriction for unknown property '{usage.property_name}' on class '{ext.class_name}'"
                )
                continue

            if usage.property_name not in (
                ext.add_object_properties + ext.add_datatype_properties
            ):
                warnings.append(
                    f"Restriction for '{usage.property_name}' on '{ext.class_name}' - property not being added in this extension"
                )

            # Add restrictions anyway
            if usage.range_override is not None:
                range_list = (
                    usage.range_override
                    if isinstance(usage.range_override, list)
                    else [usage.range_override]
                )
                cls.restrictions.append(
                    RestrictionNode(
                        on_property=usage.property_name,
                        all_values_from=range_list
                        if len(range_list) > 1
                        else range_list[0],
                    )
                )

            if any(
                [usage.min_cardinality, usage.max_cardinality, usage.exact_cardinality]
            ):
                cls.restrictions.append(
                    RestrictionNode(
                        on_property=usage.property_name,
                        min_cardinality=usage.min_cardinality,
                        max_cardinality=usage.max_cardinality,
                        exact_cardinality=usage.exact_cardinality,
                    )
                )

    if errors:
        return None, errors, warnings

    return (
        Metamodel(
            ontologies=ontologies,
            classes=classes,
            properties=properties,
            instances=metamodel.instances,
        ),
        errors,
        warnings,
    )


# ==========================================================
# ==================== Patch Validation ====================
# ==========================================================


def validate_ontology_patch(
    base_metamodel: Metamodel, patch: OntologyPatchSchema, ontology_namespace_iri: str
) -> None:
    """
    Build a tentative patched metamodel and run the post-processor to catch issues
    (e.g., ordering problems) before persisting changes.
    """
    patched_metamodel = apply_ontology_patch(
        base_metamodel, patch, ontology_namespace_iri
    )
    try:
        from akg.parser.metamodel_post_processor import post_process_metamodel

        # Test post-processing
        _ = post_process_metamodel(patched_metamodel)

    except Exception as e:
        raise ConversionError(f"Patch validation failed: {str(e)}") from e
