"""
RDFLib Ontology Parsing Helpers
===============================
A comprehensive set of utility functions for extracting, normalizing, and analyzing RDF/OWL ontologies using rdflib.
This module supports robust, lossless conversion of OWL ontologies into structured Python objects.

Functions are grouped by utility:
-------------------------------
- Literal Extraction & Normalization
- RDF List/Collection Utilities
- Class and Datatype Expression Parsing
- Annotation and Metadata Extraction
- Sanitization and Naming
- Class/Property Hierarchy Extraction
- Property Characteristic Checkers and Utilities
- Type and Range Conversion
- Instance Extraction Utilities
- Ontology Extraction
- Class Extraction
- Property Extraction
- Instance Extraction
- Main Assembly

Main entry point:
-------------------------------
   - extract_complete_ontology(graph: Graph) -> Metamodel:

Function Groups and Their Purposes:
-----------------------------------
1. Literal Extraction and Normalization
   - **normalize_literal**: Convert an RDFLib Literal to its most appropriate Python native type (int, float, bool, datetime, etc.).
   - **prioritize_literals_by_language**: Partition a list of Literals by language preference: exact English, English variants, no-language, and other.
   - **get_english_from_list**: Return the single best label string from a list of Literals, prioritizing English, then variants, then no-language, then other.

2. RDF List/Collection Utilities
   - **is_rdf_list**: Detect whether a node is the head of an RDF collection (rdf:List).
   - **parse_rdf_list**: Parse RDF collection/list into standard Python list.

3. Class and Datatype Expression Parsing
    - **parse_class_expression**: Parse an OWL class expression node (IRI or blank node) into a structured Python dictionary representing named classes, intersections, unions, enumerations, or restrictions.
    - **parse_restriction_dict**: Extracts all relevant fields from an OWL Restriction blank node into a dictionary that can be used to instantiate a RestrictionNode.
    - **parse_datatype_restriction**: Parses an OWL datatype restriction node (e.g., xsd:integer with min/max facets) into a dictionary of base type, facets, and possible literal enumeration.
    - **parse_facet_node**: Converts a facet blank node (e.g., xsd:minInclusive 5) into a Python dictionary representing the facet name, its value, and optional value datatype.
    - **parse_type_info**: Analyzes a type node (class, datatype, or datatype restriction) and returns a dictionary describing its Python name, IRI, datatype status, and possible restriction.
    - **restriction_dict_to_kwargs**: Converts a parsed restriction dictionary—including any nested datatype restrictions—into a plain kwargs dict suitable for initializing a RestrictionNode.

4. Annotation and Metadata Extraction
   - **extract_standard_annotations**: Extract standard annotations (labels, comments, version info, Dublin Core, etc.) for a node.
   - **extract_custom_annotations**: Extract all non-standard annotation properties for a node, keyed by predicate URI, including only declared owl:AnnotationProperty.
   - **extract_all_annotations**: Merge standard and custom annotations for a node, returning a unified dictionary with an 'other_annotations' field for custom entries.
   - **describe_annotation_property**: Returns a dictionary containing the English label, comment, and description (if available) for a given annotation property in the RDF graph.
   - **extract_ontology_metadata**: Extract all ontology-level metadata (labels, comments, etc.) for each ontology node in the graph, ready to populate OntologyInfo.
   - **list_owl_imports**: Return a dictionary mapping each ontology URI (whether explicitly or implicitly defined) to its list of imported ontology IRIs.

5. Sanitization and Naming
   - **sanitize_identifier**: Transform any string into a safe, valid Python identifier, handling digits, keywords, and illegal characters.
   - **iri_to_python_name**: Generate a concise, valid Python identifier from an IRI, blank node, or string.
   - **get_base_namespace_iri**: Extract the base namespace IRI from a full IRI, removing any trailing # or /.
   - **make_unique_pyname**: Generate a valid Python identifier from an IRI by first sanitizing its local fragment, then on name collisions falling back to prefixing with the given namespace, and finally appending a numeric suffix if needed.

6. Class/Property Hierarchy Extraction
   - **get_all_superclasses**: Return all (transitive) superclasses of a class, optionally including the class itself; handles cycles.
   - **get_direct_superclasses**: Return the immediate (direct) superclasses of a class, following blank nodes one level deep.
   - **get_all_subclasses**: Return all (transitive) subclasses of a class, optionally including the class itself; handles cycles.
   - **get_superproperties**: Return all (transitive) super-properties of a property, optionally including itself; handles cycles.
   - **get_subproperties**:  Return all (transitive) sub-properties of a property, optionally including itself; handles cycles.

7. Property Characteristic Checkers and Utilities
   - **_property_has_type:**: Return True if a property or any of its super-properties is of a given OWL rdf:type.
   - **is_functional_property**: Check if the property is an owl:FunctionalProperty (including super-properties).
   - **is_inverse_functional_property**: Check if the property is an owl:InverseFunctionalProperty (including super-properties).
   - **is_transitive_property**: Check if the property is an owl:TransitiveProperty (including super-properties).
   - **is_symmetric_property**: Check if the property is an owl:SymmetricProperty (including super-properties).
   - **is_asymmetric_property**: Check if the property is an owl:AsymmetricProperty (including super-properties).
   - **is_reflexive_property**: Check if the property is an owl:ReflexiveProperty (including super-properties).
   - **is_irreflexive_property**: Check if the property is an owl:IrreflexiveProperty (including super-properties).
   - **is_object_property**: Check if the property is an owl:ObjectProperty (including super-properties).
   - **is_datatype_property**: Check if the property is an owl:DatatypeProperty (including super-properties).

8. Type and Range Conversion
   - **XSD_TO_PYTHON_TYPE**: Maps XSD datatype IRIs to their corresponding Python types or type names (e.g. datetime).
   - **PYTHON_TYPE_TO_XSD**: Maps Python types and temporal type names to XSD datatype IRIs.
   - **xsd_to_python_type**: Returns the Python type or type name corresponding to the given XSD datatype URI, or None if not found.
   - **xsd_to_python_type_name**: Converts an XSD datatype IRI to a Python type name string, or a namespaced fallback for unknown types.
   - **python_type_to_xsd**: Maps a Python type or type name to its corresponding XSD datatype URI, or returns None if not recognized.

9. Instance Extraction Utilities
   - **get_types**: Return all rdf:type IRIs (classes or datatypes) for a given RDF node.
   - **get_property_values**: Return all values for a given subject and property, with optional filtering for object or literal types.
   - **get_all_instance_properties**: Return all types, properties, and annotation fields for an RDF individual as a structured dictionary.
   - **find_instances_of_class**: Return all named individuals (URIRefs) of a class, optionally including instances of its subclasses.

10. Ontology Extraction
   - **ensure_ontology_registered**: Ensure that an ontology with the given IRI is present in known_ontologies, creating and registering an OntologyInfo if necessary.
   - **generate_namespace**: Generate a unique, valid Python identifier to serve as a namespace for an ontology IRI, avoiding naming collisions.
   - **collect_explicit_ontologies**: Parse all explicitly declared owl:Ontology nodes in the graph into OntologyInfo objects, extracting all standard annotations and returning them in a dictionary keyed by ontology IRI.
   - **infer_ontology_iri**: Given a node IRI and the known ontologies, infer the appropriate ontology IRI by exact match, prefix, or base namespace, and if needed, create a stub OntologyInfo using available annotations for undeclared ontologies.

11. Class Extraction
    - **extract_classes**: Extracts all named OWL/RDFS classes from the RDF graph and builds a mapping from Python class names to 'ClassInfo' objects, including labels, comments, superclasses, restrictions, and enumerations.

12. Property Extraction
    - **extract_properties**: Extract all named object and datatype properties from the RDFLib graph, returning a mapping from Python property name to PropertyInfo, including type, labels, comments, domain(s), range(s), characteristics, and relationships.
    - **associate_properties_with_classes**: Add each property name to the properties list of its domain classes in the ClassInfo dictionary.

13. Instance Extraction
    - **extract_instances**: Extract all named individuals (instances) from the RDFLib graph, returning a mapping from Python instance name to InstanceInfo, including types, labels, comments, and property values.

14. Main Assembly
    - **extract_owl_metadata**: Extract OWL properties that don't have direct Python representations for documentation purposes (disjointWith, equivalentClass, propertyChains, etc.)
    - **create_all_mappings**: Scans the RDF graph to register all ontologies and assign unique Python identifiers to every class, property, and instance, returning the ontology info map and the populated extraction context.
    - **extract_complete_ontology**: Extract a complete Metamodel from the RDFLib graph, including ontologies, classes, properties, and instances.
"""

import base64
import builtins
import keyword
import re
import unicodedata
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, time
from decimal import Decimal
from typing import Any, Dict, List, Optional, Set, Tuple, Union
from urllib.parse import urlparse

from rdflib import (
    OWL,
    RDF,
    RDFS,
    XSD,
    BNode,
    Graph,
    IdentifiedNode,
    Literal,
    Namespace,
    URIRef,
)

from grafico.akg.parser.metamodels import (
    ClassInfo,
    InstanceInfo,
    Metamodel,
    OntologyInfo,
    PropertyInfo,
    RestrictionNode,
    TypeInfo,
)


@dataclass
class ExtractionContext:
    iri2name_cls: Dict[str, str] = field(default_factory=dict)
    iri2name_prop: Dict[str, str] = field(default_factory=dict)
    iri2name_inst: Dict[str, str] = field(default_factory=dict)
    used_names: Set[str] = field(default_factory=set)


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: Literal Extraction and Normalization ======================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def normalize_literal(lit: Optional[Literal]) -> Any:
    """
    Convert an rdflib Literal to its appropriate Python native type by parsing its lexical form based on datatype or language.
    """
    if lit is None:
        return None
    if not isinstance(lit, Literal):
        return lit

    # get the raw text and datatype IRI
    lit_str = str(lit)
    dt_iri = str(lit.datatype) if lit.datatype else None

    # Language-tagged literals are always Python strings
    if lit.language is not None:
        return lit_str

    # if untyped, return str
    if dt_iri is None:
        return lit_str

    # xsd to python lookip
    py_type = XSD_TO_PYTHON_TYPE.get(dt_iri)
    if py_type:
        try:
            # booleans need custom logic
            if py_type is bool:
                lv = lit_str.lower()
                if lv in ("1", "true"):
                    return True
                if lv in ("0", "false"):
                    return False
                # malformed boolean, so fallback to raw string
                return lit_str

            # date/time ISO parsing
            if py_type is date:
                return date.fromisoformat(lit_str)
            if py_type is time:
                return time.fromisoformat(lit_str)
            if py_type is datetime:
                return datetime.fromisoformat(lit_str)

            # Special numeric types
            if py_type in (int, float, Decimal):
                # Check for special XML Schema values
                if lit_str in ("INF", "+INF"):
                    return float("inf") if py_type is float else lit_str
                elif lit_str == "-INF":
                    return float("-inf") if py_type is float else lit_str
                elif lit_str == "NaN":
                    return float("nan") if py_type is float else lit_str
                else:
                    return py_type(lit_str)

            # all other mapped types
            return py_type(lit_str)

        except Exception:
            # in case of malformed literal string, just return the raw string
            return lit_str

    # unknown datatype -> fallback to raw string
    return lit_str


def prioritize_literals_by_language(
    literals: List[Literal],
) -> List[List[Literal]]:
    """
    Partition literals into lists by priority: [exact English, English variant, no-language, other].
    """
    english = []
    english_variant = []
    no_lang = []
    other = []
    for lit in literals:
        if not isinstance(lit, Literal):
            continue
        lang = lit.language
        if lang is None:
            no_lang.append(lit)
        else:
            lang = lang.lower()
            if lang == "en":
                english.append(lit)
            elif lang.startswith("en-") or lang.startswith("en_"):
                english_variant.append(lit)
            else:
                other.append(lit)
    return [english, english_variant, no_lang, other]


def get_english_from_list(literals: List[Literal]) -> Optional[str]:
    """
    Return the "best" English (or fallback) string from a list of literals.

    Priority order:
        1. exact 'en'
        2. 'en-*' variants
        3. no-language
        4. any
    """
    prioritized = prioritize_literals_by_language(literals)
    for group in prioritized:
        if group:
            return str(group[0])
    return None


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: RDF List/Collection Utilities =============================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def is_rdf_list(node: IdentifiedNode, graph: Graph) -> bool:
    """
    Determine whether the given node is the head of an RDF collection (rdf:List).
    Returns True if the node is the start of an RDF list or is rdf:nil, else False.
    """
    if (
        (node, RDF.first, None) in graph
        or (node, RDF.type, RDF.List) in graph
        or node == RDF.nil
    ):
        return True
    return False


def parse_rdf_list(
    node: IdentifiedNode, graph: Graph, _max_len: int = 10000
) -> List[Union[IdentifiedNode, Literal]]:
    """
    Parse an RDF list (rdf:List) into a standard Python list of elements.

    Traverses the linked structure beginning at `node`, collecting the value of each
    rdf:first property and following rdf:rest pointers until rdf:nil is reached.

    _max_len: Maximum allowed list length to guard against malformed lists.
    """
    items = []
    seen = set()
    current = node

    for _ in range(_max_len):
        if current == RDF.nil:
            return items  # End of list reached

        if current in seen:
            raise ValueError(f"Cycle detected in RDF list at node: {current}")

        seen.add(current)
        first = graph.value(current, RDF.first)

        if first is None:
            # Not a valid list node, abort and return what we have
            break

        items.append(first)
        rest = graph.value(current, RDF.rest)
        if rest is None:
            break
        current = rest
    else:  # if the for loop completes all _max_len iterations without breaking
        raise ValueError(
            f"RDF list is too long or cyclic (max length {_max_len} exceeded)"
        )
    return items


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: Class and Datatype Expression Parsing =====================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def parse_class_expression(
    node: IdentifiedNode,
    graph: Graph,
    ctx: ExtractionContext,
    context: str = "general",
) -> Optional[Dict[str, Any]]:
    """
    Parse class expressions, returning structured dicts for all cases.

    Context determines how to handle the expression:
    - "superclass": Return class or restriction info
    - "equivalent": Parse equivalent class definitions
    - "domain"/"range": Flatten unions to list of class names
    - "enumeration": Extract member IRIs
    - "general": Basic parsing

    Returns dict with 'type' field indicating the kind of expression:
        - {"type": "NamedClass", "iri": str}
        - {"type": "Union", "members": [iris]} (for domain/range)
        - {"type": "Restriction", ...restriction fields...}
        - {"type": "Intersection", "restrictions": [restriction dicts]}
        - {"type": "Enumeration", "members": [iris]}
        - None: For unsupported or unrecognized expressions.
    """
    # Handle named class IRIs
    if isinstance(node, URIRef):
        iri = str(node)
        # Skip datatypes
        if iri.startswith(str(XSD)) or iri == str(RDFS.Literal):
            return None
        # Return named class dict
        return {"type": "NamedClass", "iri": iri}

    # Only handle blank nodes from here on
    if not isinstance(node, BNode):
        return None

    # Single Restriction (in allowed contexts)
    if (node, RDF.type, OWL.Restriction) in graph and context in [
        "superclass",
        "equivalent",
    ]:
        restriction = parse_restriction_dict(node, graph, ctx)
        if restriction:
            restriction["type"] = "Restriction"
            return restriction
        return None

    # Intersection (as list of restrictions/classes)
    intersection_list = graph.value(node, OWL.intersectionOf)
    if intersection_list and context in ["superclass", "equivalent"]:
        members = parse_rdf_list(intersection_list, graph)
        restrictions = []
        classes = set()

        for member in members:
            if (
                isinstance(member, BNode)
                and (member, RDF.type, OWL.Restriction) in graph
            ):
                restriction = parse_restriction_dict(member, graph, ctx)
                if restriction:
                    restrictions.append(restriction)
            if isinstance(member, URIRef):
                classes.add(str(member))

        # Return intersection if we found anything (classes or restrictions)
        if restrictions or classes:
            return {
                "type": "Intersection",
                "restrictions": restrictions,
                "classes": list(classes),
            }
        return None

    # Union (flatten in domain/range context)
    union_list = graph.value(node, OWL.unionOf)
    if union_list and context in ["domain", "range"]:
        members = parse_rdf_list(union_list, graph)
        result = []
        for member in members:
            parsed = parse_class_expression(member, graph, ctx, context)
            if parsed:
                if parsed["type"] == "NamedClass":
                    result.append(parsed["iri"])
                elif parsed["type"] == "Union":
                    result.extend(parsed["members"])
        if result:
            return {"type": "Union", "members": result}
        return None

    # Enumeration (i.e. owl:oneOf)
    one_of = graph.value(node, OWL.oneOf)
    if one_of and context in ["enumeration", "equivalent"]:
        members = parse_rdf_list(one_of, graph)
        # Return IRIs of named individuals only
        member_iris = [str(m) for m in members if isinstance(m, URIRef)]
        if member_iris:
            return {"type": "Enumeration", "members": member_iris}
        return None

    # Skip other unsupported or unrecognized complex expressions
    # Warn for ignored/unsupported complex expressions
    # if (node, OWL.complementOf, None) in graph:
    #     warnings.warn(f"OWL complementOf expression at {node} is not parsed and will be ignored.")
    # elif (node, OWL.intersectionOf, None) in graph and context not in ["superclass", "equivalent"]:
    #     warnings.warn(f"OWL intersectionOf at {node} in context '{context}' is not parsed.")
    # elif (node, OWL.unionOf, None) in graph and context not in ["domain", "range"]:
    #     warnings.warn(f"OWL unionOf at {node} in context '{context}' is not parsed.")
    # elif (node, OWL.oneOf, None) in graph and context not in ["enumeration","equivalent"]:
    #     warnings.warn(f"OWL oneOf at {node} in context '{context}' is not parsed.")

    return None


def parse_restriction_dict(
    node: BNode, graph: Graph, ctx: ExtractionContext
) -> Optional[Dict[str, Any]]:
    """
    Parse an OWL restriction (blank node) to a dictionary that can be converted to RestrictionNode.

    Handles OWL restriction types:
      - someValuesFrom / allValuesFrom (object or data)
      - hasValue
      - (min|max|exact) Cardinality, qualified or unqualified
      - Datatype restrictions (onDatatype, withRestrictions)
      - Qualified cardinality (onClass or onDataRange)

    Returns dict with the restriction information or None if the node is not a restriction.
    """

    # --- Helper: Class/Datatype Parsing ----------------------------------------------------------------------------------------------------
    def _handle_datatype_or_class(value_node: IdentifiedNode, ctx: ExtractionContext):
        """
        Resolve an RDF node representing a class, datatype, or restriction.
        Returns (python type/class name(s), optional datatype restriction dict).
        """
        # Direct reference - could be class or datatype
        if isinstance(value_node, URIRef):
            # Check if this URIRef itself is defined as a union via equivalentClass
            union_members = _check_if_union_class(value_node, graph)
            if union_members:
                return union_members, None

            iri = str(value_node)
            if iri.startswith(str(XSD)) or iri == str(RDFS.Literal):
                return (
                    xsd_to_python_type_name(iri),
                    None,
                )  # It's a simple datatype
            else:
                return (
                    ctx.iri2name_cls.get(str(iri), iri_to_python_name(iri)),
                    None,
                )  # It's a class

        elif isinstance(
            value_node, BNode
        ):  # Blank node (complex expressions or datatype restriction)
            # Check if it's a union of classes
            union_list = graph.value(value_node, OWL.unionOf)
            if union_list is not None:
                members = parse_rdf_list(union_list, graph)
                class_names = []
                for member in members:
                    if isinstance(member, URIRef):
                        iri = str(member)
                        if iri.startswith(str(XSD)) or iri == str(RDFS.Literal):
                            class_names.append(xsd_to_python_type_name(iri))
                        else:
                            class_names.append(
                                ctx.iri2name_cls.get(str(iri), iri_to_python_name(iri))
                            )

                # Always return list for unions, even if single member
                return class_names, None

            # Check if it's a datatype restriction
            if (value_node, OWL.onDatatype, None) in graph or (
                value_node,
                RDF.type,
                RDFS.Datatype,
            ) in graph:
                on_datatype = graph.value(
                    value_node, OWL.onDatatype
                )  # First, get the base datatype before parsing
                if on_datatype is not None:
                    python_type = xsd_to_python_type_name(str(on_datatype))
                else:
                    python_type = "Any"
                # Now parse the full restriction
                dt_restriction = parse_datatype_restriction(value_node, graph)
                if dt_restriction:
                    return python_type, dt_restriction
            else:
                # Try parsing as class expression
                class_expr = parse_class_expression(
                    value_node, graph, ctx, context="general"
                )
                if class_expr and class_expr["type"] == "NamedClass":
                    return (
                        ctx.iri2name_cls.get(
                            class_expr["iri"],
                            iri_to_python_name(class_expr["iri"]),
                        ),
                        None,
                    )

        # Fallback
        return None, None

    # --- Helper: Union Checker -----------------------------------------------------------------------------------------------------------
    def _check_if_union_class(class_uri: URIRef, graph: Graph) -> Optional[List[str]]:
        """
        If a named class is defined as equivalent to a union, return list of class names.
        """
        for equiv in graph.objects(class_uri, OWL.equivalentClass):
            if isinstance(equiv, BNode):
                union_list = graph.value(equiv, OWL.unionOf)
                if union_list is not None:
                    members = parse_rdf_list(union_list, graph)
                    class_names = []
                    for member in members:
                        if isinstance(member, URIRef):
                            class_names.append(
                                ctx.iri2name_cls.get(
                                    str(member), iri_to_python_name(member)
                                )
                            )
                    if class_names:
                        return class_names
        return None

    # ----------------------------------------------------------------------------------------------------------------------------------------

    # Extract the property being restricted (required for all OWL restrictions)
    on_property = graph.value(node, OWL.onProperty)
    if not on_property:
        return None

    # check that the node is actually typed as a restriction
    if (node, RDF.type, OWL.Restriction) not in graph:
        return None

    restriction = {
        "on_property": ctx.iri2name_prop.get(
            str(on_property), iri_to_python_name(on_property)
        ),  # Convert to Python name
        "bnode_id": str(node),
    }

    # someValuesFrom
    some_values = graph.value(node, OWL.someValuesFrom)
    if some_values is not None:
        type_name, dt_restriction = _handle_datatype_or_class(some_values, ctx)
        if type_name is not None:
            restriction["some_values_from"] = type_name
        if dt_restriction:
            restriction["datatype_restriction"] = dt_restriction

    # allValuesFrom
    all_values = graph.value(node, OWL.allValuesFrom)
    if all_values is not None:
        type_name, dt_restriction = _handle_datatype_or_class(all_values, ctx)
        if type_name is not None:
            restriction["all_values_from"] = type_name
        if dt_restriction:
            restriction["datatype_restriction"] = dt_restriction

    # hasValue (individual or literal)
    has_value = graph.value(node, OWL.hasValue)
    if isinstance(has_value, Literal):
        restriction["has_value"] = normalize_literal(has_value)
    elif isinstance(has_value, URIRef):
        restriction["has_value"] = ctx.iri2name_cls.get(
            str(has_value), iri_to_python_name(has_value)
        )

    # Cardinality restrictions
    cardinality_props = [
        (OWL.minCardinality, "min_cardinality"),
        (OWL.maxCardinality, "max_cardinality"),
        (OWL.cardinality, "exact_cardinality"),
        (OWL.minQualifiedCardinality, "min_qualified_cardinality"),
        (OWL.maxQualifiedCardinality, "max_qualified_cardinality"),
        (OWL.qualifiedCardinality, "exact_qualified_cardinality"),
    ]

    for owl_prop, field_name in cardinality_props:
        value = graph.value(node, owl_prop)
        if value is not None:  # Changed from 'if value:' because 0 is falsy!
            try:
                normalized_value = normalize_literal(value)
                restriction[field_name] = int(normalized_value)
            except Exception:
                # Try direct string conversion as fallback
                try:
                    restriction[field_name] = int(str(value))
                except Exception:
                    pass  # Silently skip

    # Qualified cardinality class
    on_class = graph.value(node, OWL.onClass)
    if on_class is not None:
        class_name, _ = _handle_datatype_or_class(on_class, ctx)
        if class_name is not None:
            restriction["qualified_cardinality_on_class"] = class_name

    # onDataRange (for qualified cardinality on datatypes)
    on_datarange = graph.value(node, OWL.onDataRange)
    if on_datarange is not None:
        type_name, dt_restriction = _handle_datatype_or_class(on_datarange, ctx)
        if type_name:
            restriction["qualified_cardinality_on_class"] = type_name
        if dt_restriction:
            restriction["datatype_restriction"] = dt_restriction

    return restriction


def parse_datatype_restriction(
    node: IdentifiedNode, graph: Graph
) -> Optional[Dict[str, Any]]:
    """
    Parse an OWL datatype restriction (e.g., xsd:integer[>=5]) into a structured dict matching the DatatypeRestriction metaclass.

    Returns:
        A dict with keys:
          - 'base': Python type name for the restricted datatype (e.g., "int", "str")
          - 'facets': List of restriction facet dicts
          - 'literal_enumeration' (optional): List of allowed literal values, if owl:oneOf is present
        Returns None if the node is not a valid datatype restriction.
    """
    # Only parse blank node datatype restrictions
    if not isinstance(node, BNode):
        return None

    # Skip complex datatype expressions we don't support
    for pred in [OWL.unionOf, OWL.intersectionOf, OWL.complementOf]:
        if (node, pred, None) in graph:
            return None

    # Get the restricted base datatype (e.g., xsd:integer)
    on_datatype = graph.value(node, OWL.onDatatype)
    if not on_datatype:
        return None

    restriction = {
        "base": xsd_to_python_type_name(str(on_datatype)),
        "facets": [],
    }

    # Parse facet restrictions (withRestrictions)
    with_restrictions = graph.value(node, OWL.withRestrictions)
    if with_restrictions is not None:
        if is_rdf_list(with_restrictions, graph):
            restriction_nodes = parse_rdf_list(with_restrictions, graph)
        else:
            restriction_nodes = [with_restrictions]

        for facet_node in restriction_nodes:
            if isinstance(facet_node, BNode):
                facet_dict = parse_facet_node(facet_node, graph)
                if facet_dict:
                    restriction["facets"].append(facet_dict)

    # Also check for enumerated values (oneOf)
    one_of = graph.value(node, OWL.oneOf)
    if one_of is not None:
        if is_rdf_list(one_of, graph):
            literals = parse_rdf_list(one_of, graph)
        elif isinstance(one_of, Literal):
            literals = [one_of]
        else:
            literals = []
        literal_values = [
            normalize_literal(lit) for lit in literals if isinstance(lit, Literal)
        ]
        if literal_values:
            restriction["literal_enumeration"] = literal_values

    return restriction


def parse_facet_node(node: BNode, graph: Graph) -> Optional[Dict[str, Any]]:
    """
    Parse a single facet restriction blank node for an OWL datatype restriction.

    Each facet node encodes a restriction on a value (e.g., xsd:minInclusive 5).

    Returns:
        A dict matching DatatypeFacet:
            - 'facet': Name of the facet (e.g., "minInclusive")
            - 'value': Python value for the restriction (int, float, str, etc.)
            - 'value_datatype': Datatype IRI, if present
        Returns None if the node does not encode a recognized XSD facet.
    """
    if node is None or not isinstance(node, BNode):
        return None

    XSD_FACETS = {
        XSD.minInclusive: "minInclusive",
        XSD.maxInclusive: "maxInclusive",
        XSD.minExclusive: "minExclusive",
        XSD.maxExclusive: "maxExclusive",
        XSD.pattern: "pattern",
        XSD.length: "length",
        XSD.minLength: "minLength",
        XSD.maxLength: "maxLength",
        XSD.totalDigits: "totalDigits",
        XSD.fractionDigits: "fractionDigits",
    }

    for pred, obj in graph.predicate_objects(node):
        facet_name = XSD_FACETS.get(pred)
        if facet_name:
            # Normalize the value if it's a literal, otherwise string representation (iri)
            facet = {
                "facet": facet_name,
                "value": (
                    normalize_literal(obj) if isinstance(obj, Literal) else str(obj)
                ),
            }
            if isinstance(obj, Literal) and obj.datatype:
                facet["value_datatype"] = str(obj.datatype)
            return facet

    # No recognized facet found
    return None


def parse_type_info(
    node: IdentifiedNode,
    graph: Graph,
    ctx: ExtractionContext,
    is_range: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Parse a node representing a type (for example, a property range/domain)
    and convert it to a dictionary matching the TypeInfo metaclass.

    Handles both named classes/datatypes (URIRefs) and datatype restrictions (BNodes).

        Returns:
        A dictionary with keys matching TypeInfo fields:
          - name: Python name for the type (class or datatype)
          - iri: IRI string for the type
          - is_datatype: True if this is a datatype
          - datatype_restriction: (optional) dict with restriction info if present

        Returns None if the node does not represent a valid type.
    """
    # 1) URIRef: Named datatype, class, or complex DataRange
    if isinstance(node, URIRef):
        iri = str(node)

        # 1a) Enumeration via owl:oneOf
        if (node, RDF.type, OWL.DataRange) in graph or (
            node,
            RDF.type,
            RDFS.Datatype,
        ) in graph:
            one_of = graph.value(node, OWL.oneOf)
            if one_of is not None:
                if is_rdf_list(one_of, graph):
                    list = parse_rdf_list(one_of, graph)
                elif isinstance(one_of, Literal):
                    list = [one_of]
                else:
                    list = []
                enum_vals = [
                    normalize_literal(l) for l in list if isinstance(l, Literal)
                ]
                return {
                    "name": ctx.iri2name_cls.get(iri, iri_to_python_name(iri)),
                    "iri": iri,
                    "is_datatype": True,
                    "datatype_restriction": {
                        "base": xsd_to_python_type_name(str(XSD.string)),
                        "facets": [
                            {
                                "facet": "oneOf",
                                "value": enum_vals,
                                "value_datatype": None,
                            },
                            {
                                "facet": "customDataRange",
                                "value": True,
                                "value_datatype": None,
                            },
                        ],
                        "literal_enumeration": enum_vals,
                    },
                }

            # 1b) Union via owl:unionOf
            union_list = graph.value(node, OWL.unionOf)
            if union_list is not None:
                raw = parse_rdf_list(union_list, graph)
                members = []
                for m in raw:
                    if isinstance(m, URIRef):
                        m_iri = str(m)
                        # normalize built-in XSD types to their Python names
                        if m_iri.startswith(str(XSD)):
                            members.append(xsd_to_python_type_name(m_iri))
                        else:
                            members.append(
                                ctx.iri2name_cls.get(m_iri, iri_to_python_name(m))
                            )
                return {
                    "name": ctx.iri2name_cls.get(iri, iri_to_python_name(iri)),
                    "iri": iri,
                    "is_datatype": True,
                    "datatype_restriction": {
                        "base": xsd_to_python_type_name(str(XSD.string)),
                        "facets": [
                            {
                                "facet": "unionOf",
                                "value": members,
                                "value_datatype": None,
                            },
                            {
                                "facet": "customDataRange",
                                "value": True,
                                "value_datatype": None,
                            },
                        ],
                        "literal_enumeration": None,
                    },
                }

        # 2) Named class or built-in datatype
        # Detect built-in XSD, rdfs:Literal or RDF langString
        is_datatype = (
            iri.startswith(str(XSD))
            or iri == str(RDFS.Literal)
            or (iri.startswith(str(RDF)) and iri.endswith("langString"))
        )
        name = (
            xsd_to_python_type_name(iri)
            if is_datatype
            else ctx.iri2name_cls.get(iri, iri_to_python_name(iri))
        )

        return {"name": name, "iri": iri, "is_datatype": is_datatype}

    # 3) Blank-node: handle unionOf and then datatype restrictions (only in range contexts)
    if isinstance(node, BNode) and is_range:
        # Handle blank-node unionOf
        # Handle blank-node unionOf - return special union marker
        union_list = graph.value(node, OWL.unionOf)
        if union_list is not None:
            raw = parse_rdf_list(union_list, graph)
            member_types = []
            for m in raw:
                if isinstance(m, URIRef):
                    # Parse each union member as a separate type
                    member_info = parse_type_info(m, graph, ctx, is_range=True)
                    if member_info:
                        member_types.append(member_info)

            # Return special union result that calling code can handle
            return {"type": "Union", "members": member_types}
        # Handle blank-node datatype restriction
        on_dt = graph.value(node, OWL.onDatatype)
        dr = parse_datatype_restriction(node, graph)
        if dr:
            return {
                "name": dr.get("base", ""),
                "iri": str(on_dt) if on_dt else "",
                "is_datatype": True,
                "datatype_restriction": dr,
            }

    # 4) All other cases: Not a recognized type node
    return None


def restriction_dict_to_kwargs(parsed: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert a parsed restriction dictionary into a dictionary of kwargs suitable for initializing a RestrictionNode.
    All nested DatatypeRestrictions and DatatypeFacets are represented as dicts, not model instances.
    """
    rn_kwargs = {
        "on_property": parsed.get("on_property", ""),
        "bnode_id": parsed.get("bnode_id"),
        "some_values_from": parsed.get("some_values_from"),
        "all_values_from": parsed.get("all_values_from"),
        "has_value": parsed.get("has_value"),
        "min_cardinality": parsed.get("min_cardinality"),
        "max_cardinality": parsed.get("max_cardinality"),
        "exact_cardinality": parsed.get("exact_cardinality"),
        "min_qualified_cardinality": parsed.get("min_qualified_cardinality"),
        "max_qualified_cardinality": parsed.get("max_qualified_cardinality"),
        "exact_qualified_cardinality": parsed.get("exact_qualified_cardinality"),
        "qualified_cardinality_on_class": parsed.get("qualified_cardinality_on_class"),
    }

    # If there's a nested datatype restriction, ensure all facets are dicts
    if parsed.get("datatype_restriction"):
        dr = parsed["datatype_restriction"]
        facets = []
        for facet in dr.get("facets", []):
            # Ensure each facet is a dict
            if isinstance(facet, dict):
                facets.append(
                    {
                        "facet": facet.get("facet"),
                        "value": facet.get("value"),
                        "value_datatype": facet.get("value_datatype"),
                    }
                )
            elif hasattr(facet, "facet"):
                # fallback in case it's already a DatatypeFacet pydantic model
                facets.append(
                    {
                        "facet": getattr(facet, "facet", None),
                        "value": getattr(facet, "value", None),
                        "value_datatype": getattr(facet, "value_datatype", None),
                    }
                )
            else:
                # Defensive fallback: just convert to dict if possible
                try:
                    facets.append(dict(facet))
                except Exception:
                    pass
        dr_dict = {
            "base": dr.get("base"),
            "facets": facets,
        }
        # Only add literal_enumeration if present (and not None)
        if "literal_enumeration" in dr and dr["literal_enumeration"] is not None:
            dr_dict["literal_enumeration"] = dr["literal_enumeration"]
        rn_kwargs["datatype_restriction"] = dr_dict

    return rn_kwargs


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: Annotation and Metadata Extraction ========================================================================================================================================================================
# ============================================================================================================================================================================================================================================================

DC_TERMS = Namespace("http://purl.org/dc/terms/")
DC_ELEMENTS = Namespace("http://purl.org/dc/elements/1.1/")

STANDARD_ANNOTATION_MAP = {
    RDFS.label: "labels",
    RDFS.comment: "comments",
    RDFS.isDefinedBy: "is_defined_by",
    OWL.versionInfo: "owl_version_info",
    # Dublin Core
    DC_TERMS.title: "dc:title",
    DC_TERMS.date: "dc:date",
    DC_TERMS.description: "dc:description",
    DC_TERMS.creator: "dc:creator",
    DC_TERMS.contributor: "dc:contributor",
    DC_TERMS.identifier: "dc:identifier",
    DC_ELEMENTS.title: "dc:title",
    DC_ELEMENTS.description: "dc:description",
    DC_ELEMENTS.creator: "dc:creator",
    DC_ELEMENTS.date: "dc:date",
    DC_ELEMENTS.identifier: "dc:identifier",
}


def extract_standard_annotations(
    graph: Graph, node: IdentifiedNode
) -> Dict[str, List[Any]]:
    """
    Extract standard annotations for a node based on STANDARD_ANNOTATION_MAP.
    All values are lists (empty if no annotation present).
    """
    annotations = defaultdict(list)
    for pred, attr in STANDARD_ANNOTATION_MAP.items():
        for val in graph.objects(node, pred):
            annotations[attr].append(val)
    return dict(annotations)


def extract_custom_annotations(
    graph: Graph, node: IdentifiedNode
) -> Dict[str, List[Any]]:
    """
    Extract all non-standard annotation properties for a node.
    Returns a dict keyed by predicate URI string, all values are lists.
    Only includes predicates that are declared owl:AnnotationProperty in the graph.
    """
    # Skip all predicates already covered
    skip = set(STANDARD_ANNOTATION_MAP.keys())
    # Add common structural predicates (subClassOf, etc.) that are not annotations to skip set
    skip.update(
        {
            RDF.type,
            RDFS.subClassOf,
            RDFS.subPropertyOf,
            RDFS.domain,
            RDFS.range,
            OWL.imports,
            OWL.equivalentClass,
            OWL.disjointWith,
            OWL.complementOf,
            OWL.unionOf,
            OWL.intersectionOf,
            OWL.oneOf,
            OWL.allValuesFrom,
            OWL.someValuesFrom,
            OWL.hasValue,
            OWL.cardinality,
            OWL.minCardinality,
            OWL.maxCardinality,
            OWL.onProperty,
            OWL.onClass,
            OWL.onDatatype,
            OWL.withRestrictions,
            OWL.inverseOf,
            OWL.sameAs,
            OWL.differentFrom,
            OWL.distinctMembers,
        }
    )

    annotations = defaultdict(list)
    for pred, val in graph.predicate_objects(node):
        if pred in skip:
            continue
        # Only include if it's an annotation property
        if (pred, RDF.type, OWL.AnnotationProperty) in graph:
            key = str(pred)
            annotations[key].append(val)
    return dict(annotations)


def extract_all_annotations(graph: Graph, node: IdentifiedNode) -> Dict[str, Any]:
    """
    Extract all annotation fields for a node, merging standard and custom (non-standard) annotations.
    Returns a dict with keys for standard fields and a sub-dict 'other_annotations' for everything else.
    """
    out = extract_standard_annotations(graph, node)
    custom = extract_custom_annotations(graph, node)
    if custom:
        out["other_annotations"] = custom
    return out


def describe_annotation_property(graph: Graph, prop: URIRef) -> dict:
    """
    Summarize label, comment, and description (Dublin Core) for a given annotation property.
    """
    labels = [v for v in graph.objects(prop, RDFS.label) if isinstance(v, Literal)]
    comments = [v for v in graph.objects(prop, RDFS.comment) if isinstance(v, Literal)]
    descriptions = [
        v for v in graph.objects(prop, DC_TERMS.description) if isinstance(v, Literal)
    ]

    return {
        "label": get_english_from_list(labels) if labels else None,
        "comment": get_english_from_list(comments) if comments else None,
        "description": (get_english_from_list(descriptions) if descriptions else None),
    }


def extract_ontology_metadata(graph: Graph) -> List[Dict[str, Any]]:
    """
    Extract all ontology-level metadata for each owl:Ontology node in the graph.
    Returns a list of dicts to populate OntologyInfo instances.
    """
    ontologies = []
    for node in graph.subjects(RDF.type, OWL.Ontology):
        if isinstance(node, URIRef):
            meta = extract_all_annotations(graph, node)
            meta["namespace"] = iri_to_python_name(node)
            meta["namespace_iri"] = str(node)
            ontologies.append(meta)
    return ontologies


def list_owl_imports(graph: Graph) -> Dict[str, List[str]]:
    """
    Returns a dict mapping each ontology URI to its list of owl:imports IRIs (not recursive).
    """
    imports_map = {}
    # Collect all subjects that are either owl:Ontology or have owl:imports triples
    ontology_subjects = set(graph.subjects(RDF.type, OWL.Ontology))
    ontology_subjects.update(graph.subjects(predicate=OWL.imports))

    for ont in ontology_subjects:
        imports = []
        for imported in graph.objects(ont, OWL.imports):
            imports.append(str(imported))
        imports_map[str(ont)] = imports
    return imports_map


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: Sanitization and Naming ===================================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def sanitize_identifier(s: str) -> str:
    """
    Convert any string into a valid Python identifier:
      - Replaces non-alphanumeric chars with underscores.
      - Removes leading/trailing underscores.
      - Prepends '_' if it starts with a digit or if it's a Python keyword.
      - Returns 'unnamed' if result is empty.
    """

    def is_valid_char(c):
        # Alnum (unicode), or mark
        return c.isalnum() or unicodedata.category(c).startswith(("M",))

    chars = []
    for c in s:
        if is_valid_char(c):
            chars.append(c)
        else:
            chars.append("_")
    s_clean = "".join(chars).strip("_")
    # Cannot start with digit
    if s_clean and s_clean[0].isdigit():
        s_clean = "_" + s_clean
    # If keyword, add trailing underscore
    if keyword.iskeyword(s_clean):
        s_clean = "_" + s_clean
    # If empty, fallback
    if not s_clean:
        s_clean = "unnamed"
    return s_clean


def iri_to_python_name(iri: Union[IdentifiedNode, str]) -> str:
    """
    Convert an IRI or blank node into a concise, valid Python identifier.
    Works for URIRef, BNode, or str.
    """
    if isinstance(iri, BNode):
        name = f"BNode_{str(iri)}"
    elif isinstance(iri, (URIRef, str)):
        uri_str = str(iri)
        if "#" in uri_str:
            name = uri_str.rsplit("#", 1)[-1]
        else:
            name = uri_str.rstrip("/").rsplit("/", 1)[-1]
    else:
        name = str(iri)
    return sanitize_identifier(name)


def get_base_namespace_iri(node_iri: str) -> str:
    """
    Return the base namespace IRI for a given IRI, removing any trailing # or /
    and, if there is no trailing slash, drop the last segment after '/'.
    Examples:
        'http://foo.org/ontology#Person'   -> 'http://foo.org/ontology'
        'http://foo.org/ontology/'         -> 'http://foo.org/ontology'
        'http://foo.org/ontology'          -> 'http://foo.org'
    """
    if not node_iri or node_iri in ("/", "#"):
        return ""
    if "#" in node_iri:
        return node_iri.split("#", 1)[0]
    if node_iri.endswith("/"):
        return node_iri.rstrip("/")
    if "/" in node_iri:
        return node_iri.rsplit("/", 1)[0]
    return node_iri


def make_unique_pyname(iri: str, prefix: str, ctx: ExtractionContext) -> str:
    """
    Generate a unique Python identifier for an IRI using:
      1) Local name alone
      2) Prefix_name if collision
      3) Prefix_name_N if still collision
    """
    # Extract the local name
    name = iri.rsplit("#", 1)[-1] if "#" in iri else iri.rstrip("/").rsplit("/", 1)[-1]
    base = sanitize_identifier(name)

    # 1) Try base
    if base not in ctx.used_names:
        ctx.used_names.add(base)
        return base

    # 2) Try prefix_base
    prefixed = sanitize_identifier(f"{prefix}_{name}")
    if prefixed not in ctx.used_names:
        ctx.used_names.add(prefixed)
        return prefixed

    # 3) Fallback with numeric suffix
    i = 1
    candidate = f"{prefixed}_{i}"
    while candidate in ctx.used_names:
        i += 1
        candidate = f"{prefixed}_{i}"
    ctx.used_names.add(candidate)
    return candidate


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: Class/Property Hierarchy Extraction =======================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def get_all_superclasses(graph: Graph, class_uri: URIRef, include_self=True) -> set:
    """
    Return the transitive closure of all superclasses of a class, optionally including itself.
    Handles cycles in the class hierarchy.
    """
    superclasses = set()
    if include_self:
        superclasses.add(class_uri)

    visited = set()
    to_visit = [class_uri]

    while to_visit:
        current = to_visit.pop()
        if current in visited:
            continue
        visited.add(current)

        # Get direct superclasses
        for super_cls in get_direct_superclasses(graph, current):
            superclasses.add(super_cls)
            if super_cls not in visited:
                to_visit.append(super_cls)

    return superclasses


def get_direct_superclasses(graph: Graph, class_uri: URIRef) -> List[URIRef]:
    """
    Return the immediate superclasses (RDFS.subClassOf) of a class.
    Handles blank nodes by following their RDFS.subClassOf links if present.
    """
    supers = []
    for sup in graph.objects(class_uri, RDFS.subClassOf):
        if isinstance(sup, URIRef):
            supers.append(sup)
        elif isinstance(sup, BNode):
            for b_sup in graph.objects(sup, RDFS.subClassOf):
                if isinstance(b_sup, URIRef):
                    supers.append(b_sup)
    return supers


def get_all_subclasses(graph: Graph, class_uri: URIRef, include_self=True) -> set:
    """
    Return the transitive closure of all subclasses of a class, optionally including itself.
    Handles cycles in the class hierarchy.
    """
    subclasses = set()
    if include_self:
        subclasses.add(class_uri)

    visited = set()
    to_visit = [class_uri]

    while to_visit:
        current = to_visit.pop()
        if current in visited:
            continue
        visited.add(current)

        # Get direct subclasses
        for sub_cls in graph.subjects(RDFS.subClassOf, current):
            if isinstance(sub_cls, URIRef):
                subclasses.add(sub_cls)
                if sub_cls not in visited:
                    to_visit.append(sub_cls)

    return subclasses


def get_superproperties(graph: Graph, prop: URIRef, include_self: bool = True) -> set:
    """
    Return the transitive closure of all super-properties (RDFS.subPropertyOf), optionally including the property itself.
    Handles cycles.
    """
    supers = set()
    to_visit = [prop] if include_self else list(graph.objects(prop, RDFS.subPropertyOf))
    visited = set()
    while to_visit:
        current = to_visit.pop()
        if current in visited:
            continue
        visited.add(current)
        supers.add(current)
        # Get direct super properties
        for sup in graph.objects(current, RDFS.subPropertyOf):
            if sup not in visited:
                to_visit.append(sup)
    return supers


def get_subproperties(graph: Graph, prop: URIRef, include_self: bool = True) -> set:
    """
    Return the transitive closure of all sub-properties (RDFS.subPropertyOf), optionally including the property itself.
    Handles cycles.
    """
    subs = set()
    to_visit = (
        [prop] if include_self else list(graph.subjects(RDFS.subPropertyOf, prop))
    )
    visited = set()
    while to_visit:
        current = to_visit.pop()
        if current in visited:
            continue
        visited.add(current)
        subs.add(current)
        # Get direct sub properties
        for sub in graph.subjects(RDFS.subPropertyOf, current):
            if sub not in visited:
                to_visit.append(sub)
    return subs


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: Property Characteristic Checkers and Utilities ============================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def _property_has_type(graph: Graph, prop: URIRef, owl_type: URIRef) -> bool:
    """
    Return True if 'prop' or any of its super-properties is of rdf:type 'owl_type'.
    """
    if (prop, RDF.type, owl_type) in graph:
        return True
    if (prop, RDFS.subPropertyOf, owl_type) in graph:
        return True
    for superprop in get_superproperties(graph, prop):
        if (superprop, RDF.type, owl_type) in graph:
            return True
    return False


def is_functional_property(graph: Graph, prop: URIRef) -> bool:
    """Return True if the property is an owl:FunctionalProperty (directly or via its super-properties)."""
    return _property_has_type(graph, prop, OWL.FunctionalProperty)


def is_inverse_functional_property(graph: Graph, prop: URIRef) -> bool:
    """Return True if the property is an owl:InverseFunctionalProperty (directly or via its super-properties)."""
    return _property_has_type(graph, prop, OWL.InverseFunctionalProperty)


def is_transitive_property(graph: Graph, prop: URIRef) -> bool:
    """Return True if the property is an owl:TransitiveProperty (directly or via its super-properties)."""
    if _property_has_type(
        graph, prop, URIRef("http://www.w3.org/2002/07/owl#transitiveProperty")
    ):
        raise ValueError(
            f"{prop} is typed as owl:transitiveProperty (lowercase). "
            "OWL terms are case-sensitive; use owl:TransitiveProperty."
        )
    return _property_has_type(graph, prop, OWL.TransitiveProperty)


def is_symmetric_property(graph: Graph, prop: URIRef) -> bool:
    """Return True if the property is an owl:SymmetricProperty (directly or via its super-properties)."""
    return _property_has_type(graph, prop, OWL.SymmetricProperty)


def is_asymmetric_property(graph: Graph, prop: URIRef) -> bool:
    """Return True if the property is an owl:AsymmetricProperty (directly or via its super-properties)."""
    return _property_has_type(graph, prop, OWL.AsymmetricProperty)


def is_reflexive_property(graph: Graph, prop: URIRef) -> bool:
    """Return True if the property is an owl:ReflexiveProperty (directly or via its super-properties)."""
    return _property_has_type(graph, prop, OWL.ReflexiveProperty)


def is_irreflexive_property(graph: Graph, prop: URIRef) -> bool:
    """Return True if the property is an owl:IrreflexiveProperty (directly or via its super-properties)."""
    return _property_has_type(graph, prop, OWL.IrreflexiveProperty)


def is_object_property(graph: Graph, prop: URIRef) -> bool:
    """Return True if the property is an owl:ObjectProperty (directly or via its super-properties)."""
    return _property_has_type(graph, prop, OWL.ObjectProperty)


def is_datatype_property(graph: Graph, prop: URIRef) -> bool:
    """Return True if the property is an owl:DatatypeProperty (directly or via its super-properties)."""
    return _property_has_type(graph, prop, OWL.DatatypeProperty)


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: Type and Range Conversion =================================================================================================================================================================================
# ============================================================================================================================================================================================================================================================

XSD_TO_PYTHON_TYPE = {
    str(XSD.string): str,
    str(XSD.normalizedString): str,
    str(XSD.token): str,
    str(XSD.language): str,
    str(XSD.anyURI): str,
    str(XSD.boolean): bool,
    # use Decimal for exactness (will be needed for scientific ontologies used for computation)
    str(XSD.decimal): Decimal,
    # ints
    str(XSD.integer): int,
    str(XSD.int): int,
    str(XSD.long): int,
    str(XSD.short): int,
    str(XSD.byte): int,
    str(XSD.unsignedLong): int,
    str(XSD.unsignedInt): int,
    str(XSD.unsignedShort): int,
    str(XSD.unsignedByte): int,
    str(XSD.positiveInteger): int,
    str(XSD.nonNegativeInteger): int,
    str(XSD.negativeInteger): int,
    str(XSD.nonPositiveInteger): int,
    # floats
    str(XSD.float): float,
    str(XSD.double): float,
    # base64Binary to bytes
    str(XSD.base64Binary): lambda s: base64.b64decode(s),
    # date/time
    str(XSD.dateTime): datetime,
    str(XSD.date): date,
    str(XSD.time): time,
    # Partial date/time types are turned to strings since Python doesn't have natives
    str(XSD.gYear): str,  # e.g., "2023"
    str(XSD.gYearMonth): str,  # e.g., "2023-10"
    str(XSD.gMonth): str,  # e.g., "--10"
    str(XSD.gMonthDay): str,  # e.g., "--10-15"
    str(XSD.gDay): str,  # e.g., "---15"
    str(XSD.duration): str,
    # XML name types are all strings
    str(XSD.Name): str,
    str(XSD.NCName): str,  # Non-colonized name
    str(XSD.NMTOKEN): str,  # Name token
    str(XSD.NMTOKENS): str,  # Space-separated tokens
    str(XSD.ID): str,  # XML ID
    str(XSD.IDREF): str,  # XML ID reference
    str(XSD.IDREFS): str,  # Space-separated ID references
    str(XSD.ENTITY): str,  # XML entity
    str(XSD.ENTITIES): str,  # Space-separated entities
    # Other types
    str(XSD.QName): str,  # Qualified name
    str(XSD.NOTATION): str,  # XML notation
}

PYTHON_TYPE_TO_XSD = {
    str: str(XSD.string),
    int: str(XSD.integer),
    float: str(XSD.float),
    bool: str(XSD.boolean),
    Decimal: str(XSD.decimal),
    date: str(XSD.date),
    time: str(XSD.time),
    datetime: str(XSD.dateTime),
    bytes: str(XSD.base64Binary),
}


def xsd_to_python_type(uri: str):
    """
    Map an XSD datatype URI to its Python type (str, int, float, bool, Decimal, datetime, date, time, or a decoding function for bytes).
    Returns None if not found.
    """
    return XSD_TO_PYTHON_TYPE.get(str(uri))


def xsd_to_python_type_name(xsd_iri: str) -> str:
    """
    Convert an XSD datatype IRI to its Python type name as a string ("str", "int", "float", etc.).
    If not recognized, tries to extract a local name for unknown XSD types; otherwise returns "Any".
    """
    # Explicit mapping for rdfs:Literal
    if xsd_iri == str(RDFS.Literal):
        return "str"

    python_type = xsd_to_python_type(xsd_iri)
    if python_type is None:
        xsd_ns = str(XSD)
        xsd_iri_str = str(xsd_iri)
        if xsd_iri_str.startswith(xsd_ns):
            type_name = xsd_iri_str.replace(xsd_ns, "")
            return f"xsd:{type_name}"
        return "Any"
    if python_type == str:
        return "str"
    if python_type == int:
        return "int"
    if python_type == float:
        return "float"
    if python_type == bool:
        return "bool"
    if isinstance(python_type, str):
        return python_type
    return str(python_type.__name__)


def python_type_to_xsd(pytype: Any) -> Optional[str]:
    """
    Map a Python type or string ("datetime", etc.) to its XSD datatype URI string.
    Returns None if the type is not recognized.
    """
    return PYTHON_TYPE_TO_XSD.get(pytype)


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: Instance Extraction Utilities =============================================================================================================================================================================
# ============================================================================================================================================================================================================================================================

# Define OWL properties that should be excluded from property_values
OWL_METADATA_PREDICATES = {
    # Individual assertions
    OWL.sameAs,
    OWL.differentFrom,
    # Class relationships
    OWL.equivalentClass,
    OWL.disjointWith,
    OWL.complementOf,
    OWL.unionOf,
    OWL.intersectionOf,
    OWL.oneOf,
    OWL.disjointUnionOf,
    # Property relationships
    OWL.equivalentProperty,
    OWL.propertyDisjointWith,
    OWL.propertyChainAxiom,
    OWL.inverseOf,
    # Restrictions (these are handled in class parsing, not as properties)
    OWL.onProperty,
    OWL.onClass,
    OWL.onDatatype,
    OWL.onDataRange,
    OWL.someValuesFrom,
    OWL.allValuesFrom,
    OWL.hasValue,
    OWL.cardinality,
    OWL.minCardinality,
    OWL.maxCardinality,
    OWL.qualifiedCardinality,
    OWL.minQualifiedCardinality,
    OWL.maxQualifiedCardinality,
    OWL.withRestrictions,
    # Keys
    OWL.hasKey,
    # Versioning
    OWL.versionIRI,
    OWL.versionInfo,
    OWL.priorVersion,
    OWL.backwardCompatibleWith,
    OWL.incompatibleWith,
    OWL.deprecated,
    # Imports
    OWL.imports,
    # Datatype restrictions
    OWL.datatypeComplementOf,
    # Collections
    OWL.members,
    OWL.distinctMembers,
    # Property characteristics (these are type assertions, not property values)
    OWL.FunctionalProperty,
    OWL.InverseFunctionalProperty,
    OWL.TransitiveProperty,
    OWL.SymmetricProperty,
    OWL.AsymmetricProperty,
    OWL.ReflexiveProperty,
    OWL.IrreflexiveProperty,
    # Class/Property/Individual declarations (type assertions)
    OWL.Class,
    OWL.ObjectProperty,
    OWL.DatatypeProperty,
    OWL.AnnotationProperty,
    OWL.NamedIndividual,
    OWL.Ontology,
    # Annotation properties
    OWL.annotatedSource,
    OWL.annotatedProperty,
    OWL.annotatedTarget,
    # Other OWL constructs
    OWL.AllDifferent,
    OWL.AllDisjointClasses,
    OWL.AllDisjointProperties,
    OWL.Restriction,
    OWL.Thing,
    OWL.Nothing,
}


def get_types(graph: Graph, node: IdentifiedNode) -> List[URIRef]:
    """
    Return all rdf:type IRIs (classes or datatypes) for a given node.
    """
    return [t for t in graph.objects(node, RDF.type) if isinstance(t, URIRef)]


def get_property_values(
    graph: Graph,
    subject: IdentifiedNode,
    property_: URIRef,
    object_only: bool = False,
    literal_only: bool = False,
) -> List[Any]:
    """
    Return all values for a given subject and property.
    - If object_only is True: returns only URIRef/BNode values (object properties).
    - If literal_only is True: returns only Literal values (data properties).
    If both flags are False, returns all values.
    """
    values = list(graph.objects(subject, property_))
    if object_only and literal_only:
        # Nothing can be both a URIRef/BNode and a Literal
        return []
    if object_only:
        return [v for v in values if isinstance(v, (URIRef, BNode))]
    if literal_only:
        return [v for v in values if isinstance(v, Literal)]
    return values


def get_all_instance_properties(
    graph: Graph, instance_uri: IdentifiedNode, ctx: ExtractionContext
) -> Dict[str, Any]:
    """
    Return a dictionary with all properties, annotation fields, and types for an RDF ABox individual.
    Keys:
        - 'uri': String URI of the instance.
        - 'types': List of Python-style type names.
        - 'properties': Dict mapping sanitized predicate names to lists of values.
        - 'annotations': Dict of annotation fields (as per STANDARD_ANNOTATION_MAP).
    """
    data = {
        "uri": str(instance_uri),
        "types": [
            ctx.iri2name_cls.get(str(t), iri_to_python_name(t))
            for t in get_types(graph, instance_uri)
        ],
        "properties": {},
        "annotations": {},
    }

    for pred, obj in graph.predicate_objects(instance_uri):
        if pred == RDF.type:
            continue  # Skip type predicate
        if pred in OWL_METADATA_PREDICATES:
            continue  # Skip: anything we need from here is handled by extract_owl_metadata
        if pred in STANDARD_ANNOTATION_MAP:
            key = STANDARD_ANNOTATION_MAP[pred]
            data["annotations"].setdefault(key, []).append(obj)
            continue
        # skip custom AnnotationProperty predicates
        if (pred, RDF.type, OWL.AnnotationProperty) in graph:
            continue
        # if str(pred) not in ctx.iri2name_prop:
        #     continue # skip things we don't have listed as properties
        else:
            data["properties"].setdefault(
                ctx.iri2name_prop.get(str(pred), iri_to_python_name(pred)), []
            ).append(obj)

    return data


def find_instances_of_class(
    graph: Graph, cls: URIRef, include_subclasses: bool = False
) -> List[URIRef]:
    """
    Find all named individuals (URIRefs) that are rdf:type of a class (optionally including subclasses).
    Does not include blank nodes.
    """
    instances = set(graph.subjects(RDF.type, cls))
    if include_subclasses:
        # Get all subclasses
        subclasses = get_all_subclasses(graph, cls, include_self=False)
        for subclass in subclasses:
            instances.update(graph.subjects(RDF.type, subclass))
    # Only include named (URIRef) individuals, skip BNodes
    return [s for s in instances if isinstance(s, URIRef)]


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: Ontology Extraction =======================================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def ensure_ontology_registered(
    namespace_iri: str,
    known_ontologies: Dict[str, OntologyInfo],
    graph: Graph,
    ctx: ExtractionContext,
) -> None:
    """
    Ensure the ontology with the given IRI is registered in known_ontologies.
    If not present, create and register an OntologyInfo instance for it.
    """
    if namespace_iri not in known_ontologies:
        node = URIRef(namespace_iri)
        meta = extract_all_annotations(graph, node)

        def _collect_lang_groups(key):
            prioritized = prioritize_literals_by_language(meta.get(key, []))
            return [str(l) for group in prioritized[:3] for l in group]

        labels = _collect_lang_groups("labels")
        comments = _collect_lang_groups("comments")
        identifiers = _collect_lang_groups("dc:identifier")
        creators_raw = _collect_lang_groups("dc:creator")
        creators = []
        for creator in creators_raw:
            creators.extend([c.strip() for c in creator.split(",") if c.strip()])

        # Generate the raw namespace part that will be appended to base_url
        raw_namespace_part = generate_namespace(namespace_iri, known_ontologies)

        # UPDATED: Calculate base_url to satisfy: base_url + raw_namespace_part = namespace_iri
        if raw_namespace_part:
            base_url = namespace_iri

            # Check all possible ways the namespace could appear at the end
            if namespace_iri.endswith(raw_namespace_part):
                # Direct match (e.g., "om-2" at end of ".../om-2")
                base_url = namespace_iri[: -len(raw_namespace_part)]
            elif namespace_iri.endswith("/" + raw_namespace_part.rstrip("/")):
                # With added slash (e.g., "/foaf/0.1" at end of ".../foaf/0.1")
                base_url = namespace_iri[: -len(raw_namespace_part) - 1]
            elif namespace_iri.endswith("#" + raw_namespace_part.rstrip("#")):
                # With added hash (e.g., "#ontology" at end of "...#ontology")
                base_url = namespace_iri[: -len(raw_namespace_part) - 1]
        else:
            # Fallback: entire IRI as base_url, empty namespace
            base_url = namespace_iri
            raw_namespace_part = ""

        # Generate Python identifier from the raw namespace part
        python_name = sanitize_identifier(raw_namespace_part.rstrip("#/")) or "ontology"
        ctx.used_names.add(python_name)

        known_ontologies[namespace_iri] = OntologyInfo(
            python_name=python_name,
            base_url=base_url,
            namespace=raw_namespace_part,
            namespace_iri=namespace_iri,
            owl_version_info=get_english_from_list(meta.get("owl_version_info", [])),
            title=get_english_from_list(meta.get("dc:title", [])),
            description=get_english_from_list(meta.get("dc:description", [])),
            date=get_english_from_list(meta.get("dc:date", [])),
            labels=labels,
            comments=comments,
            creators=creators,
            imports=[],
            identifiers=identifiers,
        )


def generate_namespace(base_iri: str, known_ontologies: Dict[str, OntologyInfo]) -> str:
    """
    Generate the raw namespace part that satisfies: base_url + namespace = namespace_iri
    Returns the namespace suffix (e.g., "ontology#", "vocab/ontology/", "om-2")
    """
    # Collect existing namespaces to avoid duplicates
    existing_namespaces = set()
    for ont in known_ontologies.values():
        if hasattr(ont, "namespace") and ont.namespace:
            existing_namespaces.add(ont.namespace)

    def _is_valid_identifier(s):
        clean_s = s.replace("-", "_").replace(".", "_")
        return (
            re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", clean_s)
            and not clean_s.replace("_", "").isdigit()
        )

    parsed = urlparse(base_iri)
    path_parts = [p for p in parsed.path.split("/") if p]

    # Find a meaningful part to use as namespace
    namespace_base = None
    if path_parts:
        # Try last part first (check if cleaned version is valid)
        if _is_valid_identifier(path_parts[-1]):
            namespace_base = path_parts[-1]
        else:
            # Look backwards for valid part and keep everything after it
            for i, part in enumerate(reversed(path_parts)):
                if _is_valid_identifier(part):  # This checks the cleaned version
                    # Found valid part, now include everything from this part to the end
                    valid_index = (
                        len(path_parts) - 1 - i
                    )  # Convert back to forward index
                    namespace_base = "/".join(
                        path_parts[valid_index:]
                    )  # Include valid part + everything after
                    break

    # Fallback if nothing found
    if not namespace_base:
        domain = parsed.netloc.replace(".", "_").replace("-", "_")
        namespace_base = domain if _is_valid_identifier(domain) else "ontology"

    # Determine separator from original IRI
    if base_iri.endswith("#"):
        namespace_candidate = f"{namespace_base}#"
    elif base_iri.endswith("/"):
        namespace_candidate = f"{namespace_base}/"
    else:
        namespace_candidate = namespace_base

    # Check if namespace conflicts with keywords or builtins
    builtin_names = set(dir(builtins))
    namespace_base_clean = namespace_candidate.rstrip("#/")
    if keyword.iskeyword(namespace_base_clean) or namespace_base_clean in builtin_names:
        if namespace_candidate.endswith("#"):
            namespace_candidate = f"ont_{namespace_base_clean}#"
        elif namespace_candidate.endswith("/"):
            namespace_candidate = f"ont_{namespace_base_clean}/"
        else:
            namespace_candidate = f"ont_{namespace_base_clean}"

    # Handle collisions with existing namespaces
    if namespace_candidate in existing_namespaces:
        # Try adding more path parts from the beginning
        if path_parts and len(path_parts) > 1:
            # Find where our namespace_base starts in the original path
            base_parts = namespace_base.split("/")
            start_index = -1
            for i in range(len(path_parts) - len(base_parts) + 1):
                if path_parts[i : i + len(base_parts)] == base_parts:
                    start_index = i
                    break

            # Try progressively longer paths from earlier in the path
            if start_index > 0:
                for length in range(start_index, 0, -1):  # Go backwards to include more
                    extended_parts = path_parts[length - 1 :]  # Include one more part
                    extended_base = "/".join(extended_parts)

                    if base_iri.endswith("#"):
                        candidate = f"{extended_base}#"
                    elif base_iri.endswith("/"):
                        candidate = f"{extended_base}/"
                    else:
                        candidate = extended_base

                    # Check that candidate doesn't conflict with keywords/builtins
                    candidate_base_clean = candidate.rstrip("#/")
                    if (
                        candidate not in existing_namespaces
                        and not keyword.iskeyword(candidate_base_clean)
                        and candidate_base_clean not in builtin_names
                    ):
                        namespace_candidate = candidate
                        break

        # If still conflicting, try numeric suffixes
        if namespace_candidate in existing_namespaces:
            base = namespace_candidate.rstrip("#/")
            separator = (
                "#"
                if base_iri.endswith("#")
                else ("/" if base_iri.endswith("/") else "")
            )
            counter = 2

            while counter < 1000:  # Safety limit
                candidate_base = f"{base}_{counter}"
                candidate = f"{candidate_base}{separator}"

                if (
                    candidate not in existing_namespaces
                    and not keyword.iskeyword(candidate_base)
                    and candidate_base not in builtin_names
                ):
                    namespace_candidate = candidate
                    break
                counter += 1
            else:
                # Final fallback: use hash
                hash_suffix = abs(hash(base_iri)) % 10000
                candidate_base = f"{base}_{hash_suffix}"
                namespace_candidate = f"{candidate_base}{separator}"

    return namespace_candidate


def collect_explicit_ontologies(
    graph: Graph, ctx: ExtractionContext
) -> Dict[str, OntologyInfo]:
    """
    Parse all owl:Ontology nodes into OntologyInfo objects and return a dictionary keyed by ontology IRI.
    """
    # Get metadata for all ontology nodes
    ontology_metas = extract_ontology_metadata(graph)
    ontology_imports = list_owl_imports(graph)
    ont_infos = {}

    def _collect_lang_groups(key, meta):
        prioritized = prioritize_literals_by_language(meta.get(key, []))
        return [str(l) for group in prioritized[:3] for l in group]

    for meta in ontology_metas:
        # Prioritize labels, comments, identifiers, and creators by language
        labels = _collect_lang_groups("labels", meta)
        comments = _collect_lang_groups("comments", meta)
        identifiers = _collect_lang_groups("dc:identifier", meta)
        creators_raw = _collect_lang_groups("dc:creator", meta)

        # Split comma-separated creators, strip whitespace
        creators = []
        for creator in creators_raw:
            creators.extend([c.strip() for c in creator.split(",") if c.strip()])

        namespace_iri = meta["namespace_iri"]
        # Generate the raw namespace part that will be appended to base_url
        raw_namespace_part = generate_namespace(namespace_iri, ont_infos)

        # UPDATED: Calculate base_url to satisfy: base_url + raw_namespace_part = namespace_iri
        # UPDATED: Calculate base_url to satisfy: base_url + raw_namespace_part = namespace_iri
        if raw_namespace_part:
            base_url = namespace_iri

            # Check all possible ways the namespace could appear at the end
            if namespace_iri.endswith(raw_namespace_part):
                # Direct match (e.g., "om-2" at end of ".../om-2")
                base_url = namespace_iri[: -len(raw_namespace_part)]
            elif namespace_iri.endswith("/" + raw_namespace_part.rstrip("/")):
                # With added slash (e.g., "/foaf/0.1" at end of ".../foaf/0.1")
                base_url = namespace_iri[: -len(raw_namespace_part) - 1]
            elif namespace_iri.endswith("#" + raw_namespace_part.rstrip("#")):
                # With added hash (e.g., "#ontology" at end of "...#ontology")
                base_url = namespace_iri[: -len(raw_namespace_part) - 1]
        else:
            # Fallback: entire IRI as base_url, empty namespace
            base_url = namespace_iri
            raw_namespace_part = ""

        # Generate Python identifier from the raw namespace part
        python_name = sanitize_identifier(raw_namespace_part.rstrip("#/")) or "ontology"
        ctx.used_names.add(python_name)

        ont_info = OntologyInfo(
            python_name=python_name,
            base_url=base_url,
            namespace=raw_namespace_part,
            namespace_iri=namespace_iri,
            owl_version_info=get_english_from_list(meta.get("owl_version_info", [])),
            title=get_english_from_list(meta.get("dc:title", [])),
            description=get_english_from_list(meta.get("dc:description", [])),
            date=get_english_from_list(meta.get("dc:date", [])),
            labels=labels,
            comments=comments,
            creators=creators,
            imports=ontology_imports.get(meta["namespace_iri"], []),
            identifiers=identifiers,
        )

        # Extract extra OWL metadata
        ont_node = URIRef(meta["namespace_iri"])
        owl_metadata = extract_owl_metadata(graph, ont_node, ctx, node_type="ontology")
        if owl_metadata:
            ont_info.owl_metadata = owl_metadata

        ont_infos[ont_info.namespace_iri] = ont_info

    return ont_infos


def infer_ontology_iri(
    node_iri: str,
    known_ontologies: Dict[str, OntologyInfo],
    graph: Graph,
    ctx: ExtractionContext,
    create_stub: bool = True,
) -> str:
    """
    Infers the ontology IRI for a class/property node IRI, always omitting the trailing # or /.
    """
    # 1. Exact match
    if node_iri in known_ontologies:
        return node_iri

    # 2. Longest prefix match (without trailing / or #)
    matches = [ont_iri for ont_iri in known_ontologies if node_iri.startswith(ont_iri)]
    if matches:
        return max(matches, key=len)

    # 3. Use base namespace IRI (and optionally register a stub OntologyInfo)
    base_iri = get_base_namespace_iri(node_iri)

    if create_stub and base_iri not in known_ontologies:
        # Try to extract annotations for this base IRI (even if not explicitly owl:Ontology)
        node = URIRef(base_iri)
        meta = extract_all_annotations(graph, node)

        def _collect_lang_groups(key):
            prioritized = prioritize_literals_by_language(meta.get(key, []))
            return [str(l) for group in prioritized[:3] for l in group]

        labels = _collect_lang_groups("labels")
        comments = _collect_lang_groups("comments")
        identifiers = _collect_lang_groups("dc:identifier")
        creators_raw = _collect_lang_groups("dc:creator")
        creators = []
        for creator in creators_raw:
            creators.extend([c.strip() for c in creator.split(",") if c.strip()])

        namespace_iri = base_iri
        # Generate the raw namespace part that will be appended to base_url
        raw_namespace_part = generate_namespace(namespace_iri, known_ontologies)

        # UPDATED: Calculate base_url to satisfy: base_url + raw_namespace_part = namespace_iri
        # UPDATED: Calculate base_url to satisfy: base_url + raw_namespace_part = namespace_iri
        if raw_namespace_part:
            base_url = namespace_iri

            # Check all possible ways the namespace could appear at the end
            if namespace_iri.endswith(raw_namespace_part):
                # Direct match (e.g., "om-2" at end of ".../om-2")
                base_url = namespace_iri[: -len(raw_namespace_part)]
            elif namespace_iri.endswith("/" + raw_namespace_part.rstrip("/")):
                # With added slash (e.g., "/foaf/0.1" at end of ".../foaf/0.1")
                base_url = namespace_iri[: -len(raw_namespace_part) - 1]
            elif namespace_iri.endswith("#" + raw_namespace_part.rstrip("#")):
                # With added hash (e.g., "#ontology" at end of "...#ontology")
                base_url = namespace_iri[: -len(raw_namespace_part) - 1]
        else:
            # Fallback: entire IRI as base_url, empty namespace
            base_url = namespace_iri
            raw_namespace_part = ""

        # Generate Python identifier from the raw namespace part
        python_name = sanitize_identifier(raw_namespace_part.rstrip("#/")) or "ontology"
        ctx.used_names.add(python_name)

        known_ontologies[base_iri] = OntologyInfo(
            python_name=python_name,
            base_url=base_url,
            namespace=raw_namespace_part,
            namespace_iri=base_iri,
            owl_version_info=get_english_from_list(meta.get("owl_version_info", [])),
            title=get_english_from_list(meta.get("dc:title", [])),
            description=get_english_from_list(meta.get("dc:description", [])),
            date=get_english_from_list(meta.get("dc:date", [])),
            labels=labels,
            comments=comments,
            creators=creators,
            imports=[],
            identifiers=identifiers,
        )

    return base_iri


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: Class Extraction ==========================================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def extract_classes(
    graph: Graph,
    known_ontologies: Dict[str, OntologyInfo],
    ctx: ExtractionContext,
) -> Dict[str, ClassInfo]:
    """
    Extract all named classes (owl:Class or rdfs:Class) from the RDFLib graph and return a mapping from
    Python class name to ClassInfo, including labels, comments, superclasses, restrictions, and enumerations.
    """
    classes = {}

    def _collect_lang_groups(key, annotations):
        prioritized = prioritize_literals_by_language(annotations.get(key, []))
        return [str(l) for group in prioritized[:3] for l in group]

    # First pass: create skeletons and basic info
    for class_iri, py_name in ctx.iri2name_cls.items():
        class_node = URIRef(class_iri)

        # Annotations
        annotations = extract_standard_annotations(graph, class_node)
        if annotations.get("is_defined_by"):
            is_defined_by = str(annotations["is_defined_by"][0])
            ensure_ontology_registered(is_defined_by, known_ontologies, graph, ctx)
        else:
            # Fallback: infer from IRI and known ontologies
            is_defined_by = infer_ontology_iri(class_iri, known_ontologies, graph, ctx)

        labels = _collect_lang_groups("labels", annotations)
        comments = _collect_lang_groups("comments", annotations)

        # create a skeleton ClassInfo
        class_info = ClassInfo(
            name=py_name,
            iri=class_iri,
            is_defined_by=is_defined_by,
            labels=labels,
            comments=comments,
        )
        classes[py_name] = class_info

    # Second pass: fill in hierarchy, restrictions, enumerations, equivalent classes, and metadata
    for class_iri, py_name in ctx.iri2name_cls.items():
        class_node = URIRef(class_iri)
        class_info = classes[py_name]

        # Extract superclasses and restrictions
        for sup in graph.objects(class_node, RDFS.subClassOf):
            if isinstance(sup, URIRef):
                sup_name = ctx.iri2name_cls.get(str(sup))
                if sup_name:
                    if sup_name not in class_info.superclasses and sup_name != py_name:
                        class_info.superclasses.append(sup_name)
                else:
                    # Superclass not found in current context
                    sup_iri = str(sup)

                    # Check if this is a known OWL/RDFS built-in class we should ignore
                    builtin_classes = {
                        str(OWL.Thing),
                        str(RDFS.Resource),
                        str(OWL.Nothing),
                    }

                    if sup_iri not in builtin_classes:
                        # This is an external class reference
                        warning_msg = (
                            f"Class '{py_name}' has superclass '{sup_iri}' which is not defined "
                            "in the file or endpoint being parsed. This superclass will be ignored. "
                            "Consider including the external ontology or defining the class locally."
                            "In this current version, owl:imports statements are parsed and documented in ontology class docstrings but not fetched or dereferenced."
                        )
                        warnings.warn(warning_msg, UserWarning)

            elif isinstance(sup, BNode):
                # Attach property name from restriction even if parsed complex expression is not kept
                on_prop = graph.value(sup, OWL.onProperty)
                if on_prop is not None:
                    prop_name = ctx.iri2name_prop.get(str(on_prop))
                    if prop_name and prop_name not in class_info.properties:
                        class_info.properties.append(prop_name)

                parsed = parse_class_expression(sup, graph, ctx, context="superclass")
                if parsed:
                    # Named class reference
                    if parsed["type"] == "NamedClass":
                        sup_name = ctx.iri2name_cls.get(str(parsed["iri"]))
                        if (
                            sup_name
                            and sup_name not in class_info.superclasses
                            and sup_name != py_name
                        ):
                            class_info.superclasses.append(sup_name)
                    # Property restriction
                    elif parsed["type"] == "Restriction":
                        # Build and add RestrictionNode
                        rn = restriction_dict_to_kwargs(parsed)
                        # see if there's any "real" data in rn beyond the two metadata fields
                        real_fields = {
                            k: v
                            for k, v in rn.items()
                            if k not in ("on_property", "bnode_id") and v is not None
                        }
                        if real_fields:
                            class_info.restrictions.append(RestrictionNode(**rn))
                    # Intersection
                    elif parsed["type"] == "Intersection":
                        # Add any named classes in the intersection
                        for cls in parsed.get("classes", []):
                            name = ctx.iri2name_cls.get(str(cls))
                            if (
                                name
                                and name not in class_info.superclasses
                                and name != py_name
                            ):
                                class_info.superclasses.append(name)
                        # Add any property restrictions in the intersection
                        for rest in parsed.get("restrictions", []):
                            rn = restriction_dict_to_kwargs(rest)
                            # see if there's any "real" data in rn beyond the two metadata fields
                            real_fields = {
                                k: v
                                for k, v in rn.items()
                                if k not in ("on_property", "bnode_id")
                                and v is not None
                            }
                            if real_fields:
                                class_info.restrictions.append(RestrictionNode(**rn))

        # Enumerations (owl:oneOf)
        one_of = graph.value(class_node, OWL.oneOf)
        if one_of is not None:
            members = parse_rdf_list(one_of, graph)
            for m in members:
                if isinstance(m, URIRef):
                    mem_name = ctx.iri2name_inst.get(str(m), iri_to_python_name(m))
                    if mem_name and mem_name not in class_info.enumeration_members:
                        class_info.enumeration_members.append(mem_name)

        # Handle owl:equivalentClass (can be restrictions/intersections/enumerations)
        for equiv in graph.objects(class_node, OWL.equivalentClass):
            # Attach property name from restriction even if parsed complex expression is not kept
            if isinstance(equiv, BNode):
                on_prop = graph.value(equiv, OWL.onProperty)
                if on_prop is not None:
                    prop_name = ctx.iri2name_prop.get(str(on_prop))
                    if prop_name and prop_name not in class_info.properties:
                        class_info.properties.append(prop_name)

            parsed = parse_class_expression(equiv, graph, ctx, context="equivalent")
            if parsed:
                if parsed["type"] == "Restriction":
                    # Build and add RestrictionNode
                    rn = restriction_dict_to_kwargs(parsed)
                    # see if there's any "real" data in rn beyond the two metadata fields
                    real_fields = {
                        k: v
                        for k, v in rn.items()
                        if k not in ("on_property", "bnode_id") and v is not None
                    }
                    if real_fields:
                        class_info.restrictions.append(RestrictionNode(**rn))
                elif parsed["type"] == "Intersection":
                    # Add any property restrictions in the intersection
                    for rest in parsed.get("restrictions", []):
                        rn = restriction_dict_to_kwargs(rest)
                        # see if there's any "real" data in rn beyond the two metadata fields
                        real_fields = {
                            k: v
                            for k, v in rn.items()
                            if k not in ("on_property", "bnode_id") and v is not None
                        }
                        if real_fields:
                            class_info.restrictions.append(RestrictionNode(**rn))
                    for cls in parsed.get("classes", []):
                        name = ctx.iri2name_cls.get(str(cls))
                        if name not in class_info.superclasses and name != py_name:
                            class_info.superclasses.append(name)
                elif parsed["type"] == "Enumeration":
                    for m in parsed["members"]:
                        if m not in class_info.enumeration_members:
                            class_info.enumeration_members.append(m)

        # Extract extra OWL metadata
        owl_metadata = extract_owl_metadata(graph, class_node, ctx, node_type="class")
        if owl_metadata:
            class_info.owl_metadata = owl_metadata

    return classes


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: Property Extraction =======================================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def extract_properties(
    graph: Graph,
    known_ontologies: Dict[str, OntologyInfo],
    ctx: ExtractionContext,
) -> Dict[str, PropertyInfo]:
    """
    Extract all named object and datatype properties from the RDFLib graph and return a mapping from
    Python property name to PropertyInfo, including labels, comments, domain, range, and characteristics.
    """
    properties = {}

    def _collect_lang_groups(key, annotations):
        prioritized = prioritize_literals_by_language(annotations.get(key, []))
        return [str(l) for group in prioritized[:3] for l in group]

    # Pass 1: Gather property skeletons and infer property type
    for prop_iri, py_name in ctx.iri2name_prop.items():
        prop_node = URIRef(prop_iri)

        # Extract annotations
        annotations = extract_standard_annotations(graph, prop_node)
        if annotations.get("is_defined_by"):
            is_defined_by = str(annotations["is_defined_by"][0])
            ensure_ontology_registered(is_defined_by, known_ontologies, graph, ctx)
        else:
            is_defined_by = infer_ontology_iri(prop_iri, known_ontologies, graph, ctx)

        labels = _collect_lang_groups("labels", annotations)
        comments = _collect_lang_groups("comments", annotations)

        # Determine property type
        is_object_prop = is_object_property(graph, prop_node)
        is_datatype_prop = is_datatype_property(graph, prop_node)

        # If neither is explicitly declared, infer from usage
        if not is_object_prop and not is_datatype_prop:
            # Try to infer from explicit range
            for range_node in graph.objects(prop_node, RDFS.range):
                if isinstance(range_node, URIRef):
                    if str(range_node).startswith(str(XSD)) or str(range_node) == str(
                        RDFS.Literal
                    ):
                        is_datatype_prop = True
                    else:
                        is_object_prop = True
                    break

            # If still unknown, check property usage in data
            if not is_object_prop and not is_datatype_prop:
                # Check if it has any literal values in the graph
                has_literals = False
                has_objects = False

                for s, p, o in graph.triples((None, prop_node, None)):
                    if isinstance(o, Literal):
                        has_literals = True
                    elif isinstance(o, (URIRef, BNode)):
                        has_objects = True

                if has_literals and not has_objects:
                    is_datatype_prop = True
                elif has_objects and not has_literals:
                    is_object_prop = True
                else:
                    # Default to object property if still unknown
                    is_object_prop = True

        # Create PropertyInfo
        prop_info = PropertyInfo(
            name=py_name,
            iri=prop_iri,
            is_object_property=is_object_prop,
            is_datatype_property=is_datatype_prop,
            labels=labels,
            comments=comments,
            is_defined_by=is_defined_by,
            is_functional=is_functional_property(
                graph, prop_node
            ),  # Extract property characteristics
            is_inverse_functional=is_inverse_functional_property(graph, prop_node),
            is_transitive=is_transitive_property(graph, prop_node),
            is_symmetric=is_symmetric_property(graph, prop_node),
            is_asymmetric=is_asymmetric_property(graph, prop_node),
            is_reflexive=is_reflexive_property(graph, prop_node),
            is_irreflexive=is_irreflexive_property(graph, prop_node),
            domains=[],
            ranges=[],
            sub_property_of=[],
            inverse_of=None,
        )

        properties[py_name] = prop_info

    # Pass 2: Extract domains, ranges, superproperties, inverse, metadata
    for prop_iri, py_name in ctx.iri2name_prop.items():
        prop_node = URIRef(prop_iri)
        prop_info = properties[py_name]

        # Extract domains (handling unions)
        for domain_node in graph.objects(prop_node, RDFS.domain):
            parsed_domain = parse_class_expression(
                domain_node, graph, ctx, context="domain"
            )
            if parsed_domain:
                if parsed_domain["type"] == "NamedClass":
                    domain_name = ctx.iri2name_cls.get(str(parsed_domain["iri"]))
                    if domain_name and domain_name not in prop_info.domains:
                        prop_info.domains.append(domain_name)
                elif parsed_domain["type"] == "Union":
                    for member_iri in parsed_domain["members"]:
                        domain_name = ctx.iri2name_cls.get(str(member_iri))
                        if domain_name and domain_name not in prop_info.domains:
                            prop_info.domains.append(domain_name)

        # Extract ranges (handling unions and datatype restrictions)
        for range_node in graph.objects(prop_node, RDFS.range):
            type_info_dict = parse_type_info(range_node, graph, ctx, is_range=True)
            if type_info_dict:
                if type_info_dict.get("type") == "Union":
                    # Handle union of types - add each member separately
                    for member_info in type_info_dict.get("members", []):
                        if (
                            member_info and "type" not in member_info
                        ):  # Regular TypeInfo, not another union
                            try:
                                type_info = TypeInfo(**member_info)
                                # Check for duplicates before adding
                                if not any(
                                    existing.name == type_info.name
                                    and existing.iri == type_info.iri
                                    for existing in prop_info.ranges
                                ):
                                    prop_info.ranges.append(type_info)
                            except Exception:
                                # Skip malformed type info
                                continue
                else:
                    # Handle single type
                    if (
                        "type" not in type_info_dict
                    ):  # Ensure it's a regular TypeInfo dict
                        try:
                            type_info = TypeInfo(**type_info_dict)
                            # Check for duplicates before adding
                            if not any(
                                existing.name == type_info.name
                                and existing.iri == type_info.iri
                                for existing in prop_info.ranges
                            ):
                                prop_info.ranges.append(type_info)
                        except Exception:
                            # Skip malformed type info
                            continue

        if not prop_info.ranges and is_datatype_property(
            graph, prop_node
        ):  # try to find some range for datatypes
            literal_types = set()
            # Iterate all triples using this property as predicate
            for s, p, o in graph.triples((None, prop_node, None)):
                if isinstance(o, Literal):
                    if o.datatype:
                        literal_types.add(str(o.datatype))
                    else:
                        # No explicit datatype, treat as xsd:string
                        literal_types.add("http://www.w3.org/2001/XMLSchema#string")
            if literal_types:
                if "http://www.w3.org/2001/XMLSchema#string" in literal_types:
                    chosen_type_iri = "http://www.w3.org/2001/XMLSchema#string"
                elif "http://www.w3.org/2001/XMLSchema#float" in literal_types:
                    chosen_type_iri = "http://www.w3.org/2001/XMLSchema#float"
                elif "http://www.w3.org/2001/XMLSchema#double" in literal_types:
                    chosen_type_iri = "http://www.w3.org/2001/XMLSchema#double"
                elif "http://www.w3.org/2001/XMLSchema#integer" in literal_types:
                    chosen_type_iri = "http://www.w3.org/2001/XMLSchema#integer"
                else:
                    chosen_type_iri = sorted(literal_types)[0]
                inferred_type = TypeInfo(
                    name=xsd_to_python_type_name(chosen_type_iri),
                    iri=chosen_type_iri,
                    is_datatype=True,
                )
                if not any(
                    existing.name == inferred_type.name
                    and existing.iri == inferred_type.iri
                    for existing in prop_info.ranges
                ):
                    prop_info.ranges.append(inferred_type)

        # Extract subPropertyOf
        for super_prop in graph.objects(prop_node, RDFS.subPropertyOf):
            if isinstance(super_prop, URIRef):
                super_name = ctx.iri2name_prop.get(str(super_prop))
                if super_name and super_name not in prop_info.sub_property_of:
                    prop_info.sub_property_of.append(super_name)

        # Extract inverseOf
        for inverse in graph.objects(prop_node, OWL.inverseOf):
            if isinstance(inverse, URIRef):
                prop_info.inverse_of = ctx.iri2name_prop.get(str(inverse))
                break  # Only one inverse

        # Extract extra OWL metadata
        owl_metadata = extract_owl_metadata(graph, prop_node, ctx, node_type="property")
        if owl_metadata:
            prop_info.owl_metadata = owl_metadata

    return properties


def associate_properties_with_classes(
    classes: Dict[str, ClassInfo], properties: Dict[str, PropertyInfo]
) -> None:
    """
    Add property names to the ClassInfo.properties list for all domain classes specified by each property.
    Mutates the 'classes' dictionary in place.
    """
    for prop_name, prop_info in properties.items():
        # Add property to each of its domain classes
        for domain_class_name in prop_info.domains:
            if domain_class_name in classes:
                if prop_name not in classes[domain_class_name].properties:
                    classes[domain_class_name].properties.append(prop_name)

    # Add properties based on restrictions
    for class_name, class_info in classes.items():
        for restriction in class_info.restrictions:
            prop_name = restriction.on_property
            if prop_name in properties and prop_name not in class_info.properties:
                class_info.properties.append(prop_name)


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: Instance Extraction =======================================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def extract_instances(
    graph: Graph,
    known_classes: Dict[str, ClassInfo],
    known_ontologies: Dict[str, OntologyInfo],
    ctx: ExtractionContext,
) -> Dict[str, InstanceInfo]:
    """
    Extract all named individuals (instances) from the RDFLib graph and return a mapping from
    Python instance name to InstanceInfo, including types, labels, comments, and property values.
    """
    instances = {}

    def _collect_lang_groups(key, annotations):
        prioritized = prioritize_literals_by_language(annotations.get(key, []))
        return [str(l) for group in prioritized[:3] for l in group]

    for inst_iri, py_name in ctx.iri2name_inst.items():
        inst_node = URIRef(inst_iri)

        # Get types (classes this individual belongs to)
        type_iris = get_types(graph, inst_node)
        types = []
        for type_iri in type_iris:
            type_iri_str = str(type_iri)
            # Exclude meta-types (e.g. NamedIndividual, Thing, any RDF class)
            if (
                type_iri_str != str(OWL.NamedIndividual)
                and type_iri_str != str(OWL.Thing)
                and not type_iri_str.startswith(str(RDF))
            ):
                type_name = ctx.iri2name_cls.get(type_iri_str)
                if type_name and type_name not in types:
                    types.append(type_name)

        # Create InstanceInfo
        inst_info = InstanceInfo(name=py_name, iri=inst_iri, types=types)

        instances[py_name] = inst_info

        # Annotations
        annotations = extract_standard_annotations(graph, inst_node)
        labels = _collect_lang_groups("labels", annotations)
        comments = _collect_lang_groups("comments", annotations)

        inst_info.labels = labels
        inst_info.comments = comments

        # Extract property values
        prop_dict = get_all_instance_properties(graph, inst_node, ctx)
        # We only want "properties" (non-annotation, non-type) fields as property_values
        property_values = {}
        for k, v in prop_dict.get("properties", {}).items():
            property_values[k] = []
            for val in v:
                if isinstance(val, Literal):
                    property_values[k].append(normalize_literal(val))
                elif isinstance(val, URIRef):
                    property_values[k].append(
                        ctx.iri2name_inst.get(str(val), iri_to_python_name(val))
                    )
                else:
                    property_values[k].append(str(val))
        inst_info.property_values = property_values

        # Extract extra OWL metadata
        owl_metadata = extract_owl_metadata(
            graph, inst_node, ctx, node_type="individual"
        )
        if owl_metadata:
            inst_info.owl_metadata = owl_metadata

    return instances


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: Main Assembly =============================================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def extract_owl_metadata(
    graph: Graph,
    node: IdentifiedNode,
    ctx: ExtractionContext,
    node_type: str = "class",
) -> Dict[str, Any]:
    """
    Extract OWL properties that don't have direct Python representations
    but should be documented.

    node_type: "class", "property", "individual", or "ontology"
    """
    metadata = {}

    def _parse_simple_class_expr(
        expr_node: IdentifiedNode, depth: int = 0
    ) -> Optional[Union[str, Dict[str, Any]]]:
        """
        Parse class expressions with limited depth, skipping what we handle elsewhere.
        """
        if depth > 2:  # Limit nesting depth
            return None

        if isinstance(expr_node, URIRef):
            return ctx.iri2name_cls.get(str(expr_node), iri_to_python_name(expr_node))

        if isinstance(expr_node, BNode):
            # Skip restrictions - we handle these elsewhere
            if (expr_node, RDF.type, OWL.Restriction) in graph:
                return None
            if graph.value(expr_node, OWL.oneOf):
                # Parse enumerations in equivalent classes
                one_of = graph.value(expr_node, OWL.oneOf)
                if one_of is not None:
                    members = parse_rdf_list(one_of, graph)
                    member_names = []
                    for m in members:
                        if isinstance(m, URIRef):
                            member_names.append(str(m))
                    if member_names:
                        return {"type": "owl:oneOf", "members": member_names}
                return None

            # Union
            union_of = graph.value(expr_node, OWL.unionOf)
            if union_of is not None:
                members = parse_rdf_list(union_of, graph)
                parsed_members = []
                for m in members:
                    parsed = _parse_simple_class_expr(m, depth + 1)
                    if parsed:
                        parsed_members.append(parsed)
                if len(parsed_members) > 1:
                    return {"type": "owl:unionOf", "members": parsed_members}
                elif len(parsed_members) == 1:
                    return parsed_members[0]

            # Intersection
            intersection_of = graph.value(expr_node, OWL.intersectionOf)
            if intersection_of is not None:
                members = parse_rdf_list(intersection_of, graph)
                parsed_members = []
                has_restriction = False
                for m in members:
                    if isinstance(m, BNode) and (m, RDF.type, OWL.Restriction) in graph:
                        has_restriction = True
                        continue  # Skip restrictions
                    parsed = _parse_simple_class_expr(m, depth + 1)
                    if parsed:
                        parsed_members.append(parsed)

                # Only return if it's not just classes + restrictions (which we handle)
                if parsed_members and not (
                    has_restriction and all(isinstance(p, str) for p in parsed_members)
                ):
                    if len(parsed_members) > 1:
                        return {
                            "type": "owl:intersectionOf",
                            "members": parsed_members,
                        }
                    elif len(parsed_members) == 1:
                        return parsed_members[0]

            # Complement
            complement_of = graph.value(expr_node, OWL.complementOf)
            if complement_of is not None:
                parsed = _parse_simple_class_expr(complement_of, depth + 1)
                if parsed:
                    return {"type": "owl:complementOf", "operand": parsed}

        return None

    if node_type == "ontology":
        # Version IRI
        version_iri = graph.value(node, OWL.versionIRI)
        if version_iri is not None:
            metadata["owl:versionIri"] = str(version_iri)

        # Prior versions
        prior_versions = []
        for prior in graph.objects(node, OWL.priorVersion):
            prior_versions.append(str(prior))
        if prior_versions:
            metadata["owl:priorVersion"] = prior_versions

        # Backward compatible with
        backward_compatible = []
        for compat in graph.objects(node, OWL.backwardCompatibleWith):
            backward_compatible.append(str(compat))
        if backward_compatible:
            metadata["owl:backwardCompatibleWith"] = backward_compatible

        # Incompatible with
        incompatible = []
        for incompat in graph.objects(node, OWL.incompatibleWith):
            incompatible.append(str(incompat))
        if incompatible:
            metadata["owl:incompatibleWith"] = incompatible

        # Deprecated
        deprecated = graph.value(node, OWL.deprecated)
        if deprecated is not None:
            metadata["owl:deprecated"] = (
                normalize_literal(deprecated)
                if isinstance(deprecated, Literal)
                else bool(deprecated)
            )

    elif node_type == "class":
        # Disjoint classes
        disjoint_with = []
        for disjoint in graph.objects(node, OWL.disjointWith):
            parsed = _parse_simple_class_expr(disjoint)
            if parsed:
                disjoint_with.append(parsed)
        if disjoint_with:
            metadata["owl:disjointWith"] = disjoint_with

        # Equivalent classes (capture only non-definitional equivalences - only those we don't use for inheritance)
        equivalent_classes = []
        for equiv in graph.objects(node, OWL.equivalentClass):
            # For named classes, just add the name
            if isinstance(equiv, URIRef):
                equiv_name = ctx.iri2name_cls.get(str(equiv), iri_to_python_name(equiv))
                equivalent_classes.append(equiv_name)
            elif isinstance(equiv, BNode):
                # if this eq-node defines a oneOf, it's already handled as enumeration_members
                if (equiv, OWL.oneOf, None) in graph:
                    continue
                # Check if this is a definitional pattern (intersection of only classes)
                intersection_of = graph.value(equiv, OWL.intersectionOf)
                if intersection_of is not None:
                    members = parse_rdf_list(intersection_of, graph)
                    # Check if ALL members are named classes (no restrictions)
                    all_named_classes = all(isinstance(m, URIRef) for m in members)
                    if all_named_classes:
                        # This is a definitional pattern - skip it (handled in extract_classes)
                        continue

                # For all other complex expressions, parse and include
                parsed = _parse_simple_class_expr(equiv)
                if parsed:
                    equivalent_classes.append(parsed)

        if equivalent_classes:
            metadata["owl:equivalentClass"] = equivalent_classes

        # Complement of
        complement = graph.value(node, OWL.complementOf)
        if complement is not None:
            parsed = _parse_simple_class_expr(complement)
            if parsed:
                metadata["owl:complementOf"] = parsed

        # DisjointUnion - parse the union structure
        disjoint_union = graph.value(node, OWL.disjointUnionOf)
        if disjoint_union is not None:
            members = parse_rdf_list(disjoint_union, graph)
            parsed_members = []
            for m in members:
                parsed = _parse_simple_class_expr(m)
                if parsed:
                    parsed_members.append(parsed)
            if parsed_members:
                metadata["owl:disjointUnionOf"] = parsed_members

        # Check if part of AllDisjointClasses
        for adj_node in graph.subjects(RDF.type, OWL.AllDisjointClasses):
            members_node = graph.value(adj_node, OWL.members)
            if members_node is not None:
                members = parse_rdf_list(members_node, graph)
                if node in members:
                    other_members = [
                        ctx.iri2name_cls.get(str(m), iri_to_python_name(m))
                        for m in members
                        if m != node and isinstance(m, URIRef)
                    ]
                    if other_members:
                        metadata["owl:AllDisjointClasses"] = other_members
                        break

        # Has key (for identification)
        has_keys = []
        for key in graph.objects(node, OWL.hasKey):
            if isinstance(key, BNode) and is_rdf_list(key, graph):
                key_props = parse_rdf_list(key, graph)
                key_names = [
                    ctx.iri2name_prop.get(str(p), iri_to_python_name(p))
                    for p in key_props
                    if isinstance(p, URIRef)
                ]
                if key_names:
                    has_keys.append(key_names)
        if has_keys:
            metadata["owl:hasKey"] = has_keys

        # Deprecated
        deprecated = graph.value(node, OWL.deprecated)
        if deprecated is not None:
            metadata["owl:deprecated"] = (
                normalize_literal(deprecated)
                if isinstance(deprecated, Literal)
                else bool(deprecated)
            )

    elif node_type == "property":
        # Property chains
        prop_chain = graph.value(node, OWL.propertyChainAxiom)
        if prop_chain and is_rdf_list(prop_chain, graph):
            chain = parse_rdf_list(prop_chain, graph)
            chain_names = [
                ctx.iri2name_prop.get(str(p), iri_to_python_name(p))
                for p in chain
                if isinstance(p, URIRef)
            ]
            if chain_names:
                metadata["owl:propertyChainAxiom"] = chain_names

        # Equivalent properties
        equivalent_props = []
        for equiv in graph.objects(node, OWL.equivalentProperty):
            if isinstance(equiv, URIRef):
                equiv_name = ctx.iri2name_prop.get(
                    str(equiv), iri_to_python_name(equiv)
                )
                equivalent_props.append(equiv_name)
        if equivalent_props:
            metadata["owl:equivalentProperty"] = equivalent_props

        # Disjoint properties
        disjoint_props = []
        for disjoint in graph.objects(node, OWL.propertyDisjointWith):
            if isinstance(disjoint, URIRef):
                disjoint_name = ctx.iri2name_prop.get(
                    str(disjoint), iri_to_python_name(disjoint)
                )
                disjoint_props.append(disjoint_name)
        if disjoint_props:
            metadata["owl:propertyDisjointWith"] = disjoint_props

        # Check if part of AllDisjointProperties
        for adj_node in graph.subjects(RDF.type, OWL.AllDisjointProperties):
            members_node = graph.value(adj_node, OWL.members)
            if members_node is not None:
                members = parse_rdf_list(members_node, graph)
                if node in members:
                    other_members = [
                        ctx.iri2name_prop.get(str(m), iri_to_python_name(m))
                        for m in members
                        if m != node and isinstance(m, URIRef)
                    ]
                    if other_members:
                        metadata["owl:AllDisjointProperties"] = other_members
                        break

        # Deprecated
        deprecated = graph.value(node, OWL.deprecated)
        if deprecated is not None:
            metadata["owl:deprecated"] = (
                normalize_literal(deprecated)
                if isinstance(deprecated, Literal)
                else bool(deprecated)
            )

    elif node_type == "individual":
        # Same as
        same_as = []
        for same in graph.objects(node, OWL.sameAs):
            if isinstance(same, URIRef):
                same_name = ctx.iri2name_inst.get(str(same), iri_to_python_name(same))
                same_as.append(same_name)
        if same_as:
            metadata["owl:sameAs"] = same_as

        # Different from
        different_from = []
        for diff in graph.objects(node, OWL.differentFrom):
            if isinstance(diff, URIRef):
                diff_name = ctx.iri2name_inst.get(str(diff), iri_to_python_name(diff))
                different_from.append(diff_name)
        if different_from:
            metadata["owl:differentFrom"] = different_from

        # Check if part of AllDifferent
        for adj_node in graph.subjects(RDF.type, OWL.AllDifferent):
            members_node = graph.value(adj_node, OWL.distinctMembers)
            if not members_node:
                members_node = graph.value(adj_node, OWL.members)
            if members_node is not None:
                members = parse_rdf_list(members_node, graph)
                if node in members:
                    other_members = [
                        ctx.iri2name_inst.get(str(m), iri_to_python_name(m))
                        for m in members
                        if m != node and isinstance(m, URIRef)
                    ]
                    if other_members:
                        metadata["owl:AllDifferent"] = other_members
                        break

        # Deprecated
        deprecated = graph.value(node, OWL.deprecated)
        if deprecated is not None:
            metadata["owl:deprecated"] = (
                normalize_literal(deprecated)
                if isinstance(deprecated, Literal)
                else bool(deprecated)
            )

    COMMON_PREFIXES = {
        str(OWL): "owl",
        str(RDF): "rdf",
        str(RDFS): "rdfs",
        "http://www.w3.org/2004/02/skos/core#": "skos",
        "http://purl.org/dc/elements/1.1/": "dc",
        "http://purl.org/dc/terms/": "dcterms",
        "http://purl.org/ontology/bibo/": "bibo",
        "http://www.wurvoc.org/bibliography/om-2/": "ombibo",
        "http://www.wurvoc.org/vocabularies/WV/": "wv",
        "http://xmlns.com/foaf/0.1/": "foaf",
        "http://schema.org/": "schema",
        "http://usefulinc.com/ns/doap#": "doap",
        "http://www.w3.org/ns/prov#": "prov",
    }

    # For all types: custom annotation properties (and rdfs.seeAlso)
    see_also_vals = {str(o) for o in graph.objects(node, RDFS.seeAlso)}
    if see_also_vals:
        metadata.setdefault("rdfs:seeAlso", []).extend(list(see_also_vals))

    skip = set(STANDARD_ANNOTATION_MAP.keys())
    # Add common structural predicates that are not annotations
    skip.update(
        {
            RDF.type,
            RDFS.subClassOf,
            RDFS.subPropertyOf,
            RDFS.domain,
            RDFS.range,
            OWL.imports,
            OWL.equivalentClass,
            OWL.disjointWith,
            OWL.complementOf,
            OWL.unionOf,
            OWL.intersectionOf,
            OWL.oneOf,
            OWL.allValuesFrom,
            OWL.someValuesFrom,
            OWL.hasValue,
            OWL.cardinality,
            OWL.minCardinality,
            OWL.maxCardinality,
            OWL.onProperty,
            OWL.onClass,
            OWL.onDatatype,
            OWL.withRestrictions,
            OWL.inverseOf,
            OWL.sameAs,
            OWL.differentFrom,
            OWL.distinctMembers,
        }
    )

    custom_annotations = []
    for pred, obj in graph.predicate_objects(node):
        if pred in skip:
            continue

        is_annotation = (
            (pred, RDF.type, OWL.AnnotationProperty) in graph
            or str(pred).startswith("http://purl.org/dc/elements/1.1/")
            or str(pred).startswith("http://purl.org/dc/terms/")
            or str(pred).startswith("http://www.w3.org/2004/02/skos/core#")
            or str(pred).startswith("http://xmlns.com/foaf/0.1/")
            or str(pred).startswith("http://purl.org/vocab/vann/")
            or str(pred).startswith("http://www.w3.org/ns/prov#")
            or str(pred).startswith("http://usefulinc.com/ns/doap#")
            or str(pred).startswith("http://purl.org/ontology/bibo/")
            or str(pred).startswith("http://schema.org/")
            or str(pred).startswith("http://www.wurvoc.org/bibliography/om-2/")
        )

        if is_annotation:
            pred_iri = str(pred)
            prop_name = iri_to_python_name(pred_iri)

            # Try to replace with CURIE if in COMMON_PREFIXES
            for base, prefix in COMMON_PREFIXES.items():
                if pred_iri.startswith(base):
                    local = pred_iri[len(base) :].lstrip("#/")
                    prop_name = f"{prefix}:{local}"
                    break  # Stop after first match

            # Check if we already have this annotation
            existing_annotation = None
            for ann in custom_annotations:
                if ann["annotation"] == prop_name or ann["annotation"] == pred_iri:
                    existing_annotation = ann
                    break

            if existing_annotation:
                # Add to existing annotation
                value = normalize_literal(obj) if isinstance(obj, Literal) else str(obj)
                if value not in existing_annotation["values"]:
                    existing_annotation["values"].append(value)
            else:
                prop_uri = URIRef(pred_iri)
                desc = describe_annotation_property(graph, prop_uri)
                ann_dict = {
                    "annotation": pred_iri,  # changed from prop_name
                    "values": [
                        (
                            normalize_literal(obj)
                            if isinstance(obj, Literal)
                            else str(obj)
                        )
                    ],
                }
                if desc.get("label") is not None:
                    ann_dict["label"] = desc["label"]
                if desc.get("comment") is not None:
                    ann_dict["comment"] = desc["comment"]
                if desc.get("description") is not None:
                    ann_dict["description"] = desc["description"]
                custom_annotations.append(ann_dict)

    if custom_annotations:
        metadata["custom_annotations"] = custom_annotations

    return metadata


def create_all_mappings(
    graph: Graph,
) -> Tuple[Dict[str, OntologyInfo], ExtractionContext]:
    """
    Create all IRI to Python name mappings in a single pass.
    Returns ontologies dict and populated context.
    """
    ctx = ExtractionContext()

    # 1. Extract ontologies first
    ontologies = collect_explicit_ontologies(graph, ctx)

    # 2. Map all classes
    all_class_nodes = set(graph.subjects(RDF.type, OWL.Class)) | set(
        graph.subjects(RDF.type, RDFS.Class)
    )
    for class_node in all_class_nodes:
        if isinstance(class_node, URIRef):
            iri = str(class_node)
            if iri not in ctx.iri2name_cls:  # Avoid duplicates
                annotations = extract_standard_annotations(graph, class_node)
                if annotations.get("is_defined_by"):
                    is_defined_by = str(annotations["is_defined_by"][0])
                    ensure_ontology_registered(is_defined_by, ontologies, graph, ctx)
                else:
                    # Fallback: infer from IRI and known ontologies
                    is_defined_by = infer_ontology_iri(iri, ontologies, graph, ctx)

                prefix = ontologies[is_defined_by].namespace
                py_name = make_unique_pyname(iri, prefix, ctx)
                ctx.iri2name_cls[iri] = py_name

    # 3. Map all properties
    all_property_nodes = set(graph.subjects(RDF.type, OWL.ObjectProperty)) | set(
        graph.subjects(RDF.type, OWL.DatatypeProperty)
    )
    for prop_node in all_property_nodes:
        if isinstance(prop_node, URIRef):
            iri = str(prop_node)
            if iri not in ctx.iri2name_prop:
                annotations = extract_standard_annotations(graph, prop_node)
                if annotations.get("is_defined_by"):
                    is_defined_by = str(annotations["is_defined_by"][0])
                    ensure_ontology_registered(is_defined_by, ontologies, graph, ctx)
                else:
                    is_defined_by = infer_ontology_iri(iri, ontologies, graph, ctx)

                prefix = ontologies[is_defined_by].namespace
                py_name = make_unique_pyname(iri, prefix, ctx)
                ctx.iri2name_prop[iri] = py_name

    all_individuals = set()

    # Get explicit NamedIndividuals
    for ind in graph.subjects(RDF.type, OWL.NamedIndividual):
        if isinstance(ind, URIRef):
            all_individuals.add(ind)

    # Get instances of known classes
    for class_iri, class_name in ctx.iri2name_cls.items():
        class_uri = URIRef(class_iri)
        for inst in graph.subjects(RDF.type, class_uri):
            if isinstance(inst, URIRef):
                all_individuals.add(inst)

    for inst_node in all_individuals:
        iri = str(inst_node)
        if iri not in ctx.iri2name_inst:
            # Get types (classes this individual belongs to)
            type_iris = get_types(graph, inst_node)
            types = []
            for type_iri in type_iris:
                type_iri_str = str(type_iri)
                if (
                    type_iri_str != str(OWL.NamedIndividual)
                    and type_iri_str != str(OWL.Thing)
                    and not type_iri_str.startswith(str(RDF))
                ):
                    type_name = ctx.iri2name_cls.get(type_iri_str)
                    if type_name not in types and type_name:
                        types.append(type_name)

            # Generate unique Python instance name
            class_prefix = None
            if types:
                # Find the first type that exists in known_classes
                for type_name in types:
                    if type_name in ctx.iri2name_cls.values():
                        for k, v in ctx.iri2name_cls.items():
                            if ctx.iri2name_cls[k] == type_name:
                                class_node = URIRef(k)
                                annotations = extract_standard_annotations(
                                    graph, class_node
                                )
                                is_defined_by = None
                                if annotations.get("is_defined_by"):
                                    is_defined_by = str(annotations["is_defined_by"][0])
                                else:
                                    # Fallback: infer from IRI and known ontologies
                                    is_defined_by = infer_ontology_iri(
                                        iri, ontologies, graph, ctx
                                    )
                                if is_defined_by:
                                    class_prefix = ontologies[is_defined_by].namespace

            if not class_prefix:
                class_prefix = "inst"

            py_name = make_unique_pyname(iri, class_prefix, ctx)
            ctx.iri2name_inst[iri] = py_name

    return ontologies, ctx


def extract_complete_ontology(graph: Graph) -> Metamodel:
    """
    Extract a complete ontology model from an RDFLib graph, including ontologies, classes, properties, and instances.
    """
    # Create all mappings first
    ontologies, ctx = create_all_mappings(graph)

    # Extract classes
    classes = extract_classes(graph, ontologies, ctx)

    # Extract properties
    properties = extract_properties(graph, ontologies, ctx)

    # Associate properties with their domain classes
    associate_properties_with_classes(classes, properties)

    # Extract instances
    instances = extract_instances(graph, classes, ontologies, ctx)

    metamodel = Metamodel(
        ontologies=ontologies,
        classes=classes,
        properties=properties,
        instances=instances,
    )
    return metamodel
