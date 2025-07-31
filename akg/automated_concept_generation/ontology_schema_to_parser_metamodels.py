from ontology_schema import OntologySchema
from akg.parser.metamodels import DatatypeFacet, DatatypeRestriction, Metamodel, OntologyInfo, ClassInfo, PropertyInfo, TypeInfo, RestrictionNode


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
        range_type_infos = []
        if isinstance(prop.range, list):
            for cls_name in prop.range:
                range_type_infos.append(TypeInfo(name=cls_name, is_datatype=False))
        else:
            range_type_infos.append(TypeInfo(name=prop.range, is_datatype=False))

        labels = [prop.label] if prop.label else []
        comments = [prop.comment] if prop.comment else []

        properties[prop.name] = PropertyInfo(
            name=prop.name,
            iri=f"{ontology.namespace_iri}/{prop.name}",
            is_object_property=True,
            is_datatype_property=False,
            domains=[], # populated below per class
            ranges=range_type_infos,
            labels=labels,
            comments=comments,
            is_defined_by=ontology.namespace_iri,
            is_transitive=prop.is_transitive
        )

    for prop in schema.datatype_properties:
        range_type_infos = []
        # Compose facets into a DatatypeRestriction if present
        restriction = None

        # Collect facets from prop.string_facets or prop.numeric_facets
        facets = []
        if prop.string_facets is not None:
            for facet_name in ['pattern', 'length', 'minLength', 'maxLength']:
                value = getattr(prop.string_facets, facet_name)
                if value is not None:
                    facets.append(DatatypeFacet(facet=facet_name, value=value, value_datatype="xsd:string"))
        if prop.numeric_facets is not None:
            for facet_name in ['minInclusive', 'maxInclusive', 'minExclusive', 'maxExclusive']:
                value = getattr(prop.numeric_facets, facet_name)
                if value is not None:
                    if prop.datatype_range == 'float':
                        facets.append(DatatypeFacet(facet=facet_name, value=value, value_datatype="xsd:float"))
                    elif prop.datatype_range == 'int':
                        facets.append(DatatypeFacet(facet=facet_name, value=value, value_datatype="xsd:integer"))

        # Create DatatypeRestriction if any facets
        if facets and isinstance(prop.datatype_range, str):
            restriction = DatatypeRestriction(base=prop.datatype_range, facets=facets)

        if isinstance(prop.datatype_range, list):
            for type_name in prop.datatype_range:
                range_type_infos.append(TypeInfo(name=type_name, is_datatype=True))
        else:
            range_type_infos.append(TypeInfo(name=prop.datatype_range, is_datatype=True, datatype_restriction=restriction))

        labels = [prop.label] if prop.label else []
        comments = [prop.comment] if prop.comment else []

        properties[prop.name] = PropertyInfo(
            name=prop.name,
            iri=f"{ontology.namespace_iri}/{prop.name}",
            is_object_property=False,
            is_datatype_property=True,
            domains=[],  # populated below per class
            ranges=range_type_infos,
            labels=labels,
            comments=comments,
            is_defined_by=ontology.namespace_iri
        )

    # Class Metadata
    classes = {}
    for cls in schema.classes:
        restrictions = []
        used_property_names = set(cls.object_properties + cls.datatype_properties)

        for usage in cls.property_usage:
            prop_name = usage.property_name
            # Add class as domain for that property
            if prop_name in properties and cls.name not in properties[prop_name].domains:
                properties[prop_name].domains.append(cls.name)

            # Handle range override (allValuesFrom)
            if usage.range_override is not None:
                # Create a restriction for the range override
                range_list = usage.range_override if isinstance(usage.range_override, list) else [usage.range_override]

                # Determine if it's an object or datatype property
                if prop_name in [p.name for p in schema.object_properties]:
                    # Object property - use all_values_from
                    restrictions.append(
                        RestrictionNode(
                            on_property=prop_name,
                            all_values_from=range_list if len(range_list) > 1 else range_list[0]
                        )
                    )
                else:
                    # Datatype property - could use all_values_from or datatype_restriction
                    restrictions.append(
                        RestrictionNode(
                            on_property=prop_name,
                            all_values_from=range_list if len(range_list) > 1 else range_list[0]
                        )
                    )

            # If there's any cardinality facets, add restriction
            has_cardinality = (
                    usage.min_cardinality is not None or
                    usage.max_cardinality is not None or
                    usage.exact_cardinality is not None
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
        # Also set domain for properties used by this class (but without restrictions)
        for prop_name in used_property_names:
            if prop_name in properties and cls.name not in properties[prop_name].domains:
                properties[prop_name].domains.append(cls.name)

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
    model = Metamodel(
        ontologies=ontologies,
        classes=classes,
        properties=properties
    )

    return model
