"""
Metamodel -> LLM Summary
========================
Converts a processed `Metamodel` into the lean `MetamodelSummary` for view by the LLM
- Summarizes TBox (ontologies, classes, properties)
- Adds minimal restriction signal (restricted_properties) for classes
- Produces deterministic ordering (sorted by name)
"""

from __future__ import annotations

from akg.automated_concept_generation.metamodel_summary_schema import ClassSummary, DatatypePropertySummary, MetamodelSummary, ObjectPropertySummary, OntologySummary
from akg.parser.metamodels import Metamodel


def metamodel_to_summary(metamodel: Metamodel) -> MetamodelSummary:
    """
    Convert a full `Metamodel` into a lean `MetamodelSummary` for LLM context.
    Excludes instances; only summarizes TBox.
    """
    # 1) ontologies
    ont_summaries = []
    iri_to_python_name = {}
    for ont in sorted(metamodel.ontologies.values(), key=lambda o: (o.python_name or "")):
        if ont.namespace_iri:
            iri_to_python_name[ont.namespace_iri] = ont.python_name
        ont_summaries.append(OntologySummary(name=ont.python_name, comments=ont.comments or [], labels=ont.labels or []))

    # 2) Object Properties
    obj_prop_summaries = []
    for prop in sorted(metamodel.properties.values(), key=lambda p: p.name):
        if prop.is_object_property or prop.is_transitive:
            obj_prop_summaries.append(ObjectPropertySummary(
                name=prop.name,
                ontology=iri_to_python_name.get(prop.is_defined_by, ""),
                domains=prop.domains,
                ranges=sorted({t.name for t in (prop.ranges or [])}),
                is_transitive=prop.is_transitive,
                comments=prop.comments or []
            ))

    # 3) Datatype Properties
    dt_prop_summaries = []
    for prop in sorted(metamodel.properties.values(), key=lambda p: p.name):
        if prop.is_datatype_property:
            dt_prop_summaries.append(DatatypePropertySummary(
                name=prop.name,
                ontology=iri_to_python_name.get(prop.is_defined_by, ""),
                domains=prop.domains,
                ranges=sorted({t.name for t in (prop.ranges or [])}),
                comments=prop.comments or []
            ))

    # 4) Classes
    class_summaries = []
    for cls in sorted(metamodel.classes.values(), key=lambda c: c.name):
        # Partition class.properties into object vs datatype (names)
        obj_props = [
            p for p in cls.properties
            if p in metamodel.properties and getattr(metamodel.properties[p], "is_object_property", False)
        ]
        dt_props = [
            p for p in cls.properties
            if p in metamodel.properties and getattr(metamodel.properties[p], "is_datatype_property", False)
        ]

        # Minimal restriction signal: list of property names that are restricted
        restricted = sorted({
            r.on_property for r in cls.restrictions if getattr(r, "on_property", None)
        })

        class_summaries.append(ClassSummary(
            name=cls.name,
            ontology=iri_to_python_name.get(cls.is_defined_by, ""),
            superclasses=cls.superclasses or [],
            object_properties=obj_props,
            datatype_properties=dt_props,
            restricted_properties=restricted,
            comments=cls.comments or []
        ))

    # 5) Build summary
    return MetamodelSummary(
        ontologies=ont_summaries,
        classes=class_summaries,
        object_properties=obj_prop_summaries,
        datatype_properties=dt_prop_summaries
    )
