import copy
from dataclasses import dataclass
from typing import Dict, List, Set

from akg.automated_concept_generation.ontology_schema import DatatypePropertyDefinition, ObjectPropertyDefinition, OntologyPatchSchema, OntologySchema
from akg.parser.metamodels import DatatypeFacet, DatatypeRestriction, Metamodel, OntologyInfo, ClassInfo, PropertyInfo, TypeInfo, RestrictionNode

class ConversionError(Exception):
    """Raised when conversion fails."""
    pass

def _convert_object_property(prop: ObjectPropertyDefinition, ontology_namespace_iri: str) -> PropertyInfo:
    """
    Converts an ObjectPropertyDefinition to a PropertyInfo instance for the metamodel.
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
        is_transitive=prop.is_transitive
    )

def _convert_datatype_property(prop: DatatypePropertyDefinition, ontology_namespace_iri: str) -> PropertyInfo:
    """
    Converts a DatatypePropertyDefinition to a PropertyInfo instance for the metamodel.
    """
    range_type_infos = []
    # Compose facets into a DatatypeRestriction if present
    restriction = None

    # Collect facets from prop.string_facets or prop.numeric_facets
    facets = []
    if prop.string_facets is not None:

        facet_mappings = [
            ('pattern', 'xsd:string'),
            ('length', 'xsd:nonNegativeInteger'),
            ('minLength', 'xsd:nonNegativeInteger'),
            ('maxLength', 'xsd:nonNegativeInteger')
        ]

        for facet_name, facet_datatype in facet_mappings:
            value = getattr(prop.string_facets, facet_name, None)
            if value is not None:
                facets.append(DatatypeFacet(facet=facet_name, value=value, value_datatype=facet_datatype))

    if prop.numeric_facets is not None:

        xsd_type = "xsd:integer" if prop.datatype_range == "int" else "xsd:float"

        for facet_name in ['minInclusive', 'maxInclusive', 'minExclusive', 'maxExclusive']:
            value = getattr(prop.numeric_facets, facet_name, None)
            if value is not None:
                facets.append(DatatypeFacet(
                    facet=facet_name,
                    value=value,
                    value_datatype=xsd_type
                ))

    # Only single-type datatypes can have facets/restriction
    if facets and isinstance(prop.datatype_range, str):
        restriction = DatatypeRestriction(base=prop.datatype_range, facets=facets)

    if isinstance(prop.datatype_range, list):
        for type_name in prop.datatype_range:
            range_type_infos.append(TypeInfo(name=type_name, is_datatype=True))
    else:
        range_type_infos.append(TypeInfo(name=prop.datatype_range, is_datatype=True, datatype_restriction=restriction))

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
        is_defined_by=ontology_namespace_iri
    )

def _process_class_property_usage_restrictions(cls_name: str, schema: OntologySchema, properties: Dict[str, PropertyInfo]) -> List[RestrictionNode]:
    """Process property usage for a class, returning restrictions."""
    cls = next((c for c in schema.classes if c.name == cls_name), None)
    if not cls:
        raise ConversionError(f"Class '{cls_name}' not found in schema")

    restrictions = []
    used_property_names = set(cls.object_properties + cls.datatype_properties)

    for usage in cls.property_usage_restrictions:
        prop_name = usage.property_name
        # Add class as domain for that property
        if prop_name in properties and cls.name not in properties[prop_name].domains:
            properties[prop_name].domains.append(cls.name)

        # Handle range override (allValuesFrom)
        if usage.range_override is not None:
            # Create a restriction for the range override
            range_list = usage.range_override if isinstance(
                usage.range_override, list) else [usage.range_override]

            restrictions.append(
                RestrictionNode(
                    on_property=prop_name,
                    all_values_from=range_list if len(range_list) > 1 else range_list[0]
                )
            )

        # If there's any cardinality facets, add restriction
        has_cardinality = usage.min_cardinality is not None or usage.max_cardinality is not None or usage.exact_cardinality is not None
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

    # Also set domain for properties used by this class (but without restrictions)
    for prop_name in used_property_names:
        if prop_name in properties and cls.name not in properties[prop_name].domains:
            properties[prop_name].domains.append(cls.name)

    return restrictions

def ontology_schema_to_metamodel(schema: OntologySchema) -> Metamodel:
    """
    Convert a validated OntologySchema into a Metamodel for the `akg.parser` OGM pipeline.
    """
    # Ontology Metadata
    comments = [schema.comment] if schema.comment else []

    ontology = OntologyInfo(
        python_name=schema.name,
        namespace=schema.name,
        namespace_iri=f"https://akg/{schema.name}",
        base_url='https://akg/',
        owl_version_info="1.0.0",
        comments=comments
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
        restrictions = _process_class_property_usage_restrictions(cls.name, schema, properties)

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
            restrictions=restrictions
        )

        classes[cls.name] = class_info


    # final metamodel
    return Metamodel(
        ontologies=ontologies,
        classes=classes,
        properties=properties
    )

def apply_ontology_patch(base_metamodel: Metamodel, patch: OntologyPatchSchema, ontology_namespace_iri: str) -> Metamodel:
    """
    Apply an OntologyPatchSchema to an existing Metamodel.
    """
    # Deep copy to avoid mutating original
    metamodel = copy.deepcopy(base_metamodel)

    # Get primary ontology for namespace
    if ontology_namespace_iri not in metamodel.ontologies:
        raise ConversionError("Base metamodel does not contain the relevant ontology")

    # 1. Add new object properties
    for prop in patch.add_object_properties:
        prop_info = _convert_object_property(prop, ontology_namespace_iri)
        metamodel.properties[prop.name] = prop_info

    # 2. Add new datatype properties
    for prop in patch.add_datatype_properties:
        prop_info = _convert_datatype_property(prop, ontology_namespace_iri)
        metamodel.properties[prop.name] = prop_info

    # 3. Add new classes
    for cls in patch.add_classes:

        temp_schema = OntologySchema(
            name="temp",
            classes=[cls],
            object_properties=[],
            datatype_properties=[]
        )

        restrictions = _process_class_property_usage_restrictions(cls.name, temp_schema, metamodel.properties)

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
            restrictions=restrictions
        )

        metamodel.classes[cls.name] = class_info

    # 4. Extend existing classes
    for ext in patch.extend_classes:
        if ext.class_name not in metamodel.classes:
            raise ConversionError(f"Cannot extend non-existent class '{ext.class_name}'")

        cls = metamodel.classes[ext.class_name]

        # Add new properties
        for prop_name in ext.add_object_properties + ext.add_datatype_properties:
            if prop_name not in cls.properties:
                cls.properties.append(prop_name)
            # Set domain for new property to this class
            if prop_name in metamodel.properties:
                if cls.name not in metamodel.properties[prop_name].domains:
                    metamodel.properties[prop_name].domains.append(cls.name)

        # Add property usage restrictions
        for usage in ext.property_usage_restrictions:
            rn = RestrictionNode(
                on_property=usage.property_name,
                min_cardinality=usage.min_cardinality,
                max_cardinality=usage.max_cardinality,
                exact_cardinality=usage.exact_cardinality,
                all_values_from=usage.range_override if usage.range_override else None
            )
            cls.restrictions.append(rn)

    return metamodel
