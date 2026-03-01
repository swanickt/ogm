"""
Metamodel Post-Processor
========================
Post-processes the parsed metamodel to resolve inheritance, remove duplicates,
and clean up the data structure before code generation.

Key Features & Purpose:
-----------------------
- Resolves inheritance and reference order
- Detects and handles cycles in class/property dependency graphs
- Removes redundant or inherited class properties/restrictions
- Cleans instance types and properties to ensure model validity
- Removes unreferenced ontologies
- Produces topologically sorted lists for safe code generation

Functions are grouped by utility:
-------------------------------
1. Inheritance and Reference Resolution
    - **find_strongly_connected_components**: Detect cycles in dependency graphs using Tarjan's algorithm.
    - **find_cycle_path**: Find an actual cycle path starting from a given node within a set of cycle nodes.
    - **topological_sort_by_dependency**: Core topological sorting algorithm with cycle detection.
    - **topological_sort_classes_and_properties**: Sort classes and properties within ontologies by inheritance.
    - **analyze_class_instance_references**: Detect which classes reference instances in their definitions.
    - **topological_sort_classes_and_instances_combined**: Unified sorting of classes and instances by dependencies.
    - **build_instance_dependencies**: Build a dependency graph for instances based on their property references.

2. Class Cleaning and Hierarchy Analysis
    - **get_all_class_ancestors**: Recursively collects all ancestor classes for a given class (including itself), supporting deep inheritance resolution.
    - **get_class_depth**: Calculates the inheritance depth of a class, measuring its distance from the root ancestor.
    - **restrictions_are_equivalent / datatype_restrictions_are_equivalent**: Determine whether two property or datatype restrictions are semantically equivalent.
    - **build_class_restriction_maps**: Builds dictionaries of property restrictions, separating those introduced by the class from those inherited.
    - **restriction_is_redundant**: Checks if a restriction is already present in inherited restrictions, for redundancy removal.
    - **collect_inherited_properties**: Gathers all properties inherited from ancestor classes.
    - **clean_class_properties_and_restrictions**: Removes redundant properties and restrictions from classes, ensuring each class has only the minimal necessary set.

3. Clean Instances
   - **clean_instance_types**: Cleans each instance's type list by removing invalid references, eliminating redundant supertypes, and keeping only the most specific (deepest) type.
   - **collect_class_properties**: Aggregates all properties available to a class, including those inherited from ancestors.
   - **clean_instance_properties**: Removes invalid property assignments from instances, keeping only those properties that exist in the metamodel and are allowed by the instance's type.
   - **infer_class_properties_from_instance_usage**: Infers class properties by analyzing instance usage, and adds any property used by an instance to its class's property list if not already present.

4. Clean Ontologies
   - **remove_unreferenced_ontologies**: Removes any ontology from the metamodel that is not referenced by at least one class or property, ensuring that only actively used ontologies are retained in the final output.

5. Main Entry
   - **post_process_metamodel**: The top-level function orchestrating all post-processing steps—class/property cleaning, instance validation, dependency sorting, etc. Returning all sorted inheritance and instance orders required for OGM-aligned code generation.
"""

from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Set, Tuple

from grafico.akg.parser.metamodels import (
    ClassInfo,
    DatatypeRestriction,
    Metamodel,
    OntologyInfo,
    PropertyInfo,
    RestrictionNode,
)

# ============================================================================================================================================================================================================================================================
# ============================== Post Processing: Inheritance and Reference Order Resolution =================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


class CircularReferenceError(Exception):
    """Raised when an unsupported circular dependency is found during code generation."""

    pass


def find_strongly_connected_components(
    dependencies: Dict[str, Set[str]],
) -> List[Set[str]]:
    """
    Find strongly connected components (cycles) in a dependency graph using Tarjan's algorithm.

    Args:
        dependencies: Dict mapping node to set of nodes it depends on

    Returns:
        List of sets, where each set contains nodes that form a cycle
        (SCCs with more than 1 node or self-loops)
    """
    index_counter = [0]
    stack = []
    lowlinks = {}
    index = {}
    on_stack = {}
    cycles = []

    def _strongconnect(node):
        index[node] = index_counter[0]
        lowlinks[node] = index_counter[0]
        index_counter[0] += 1
        stack.append(node)
        on_stack[node] = True

        for dep in dependencies.get(node, set()):
            if dep not in index:
                _strongconnect(dep)
                lowlinks[node] = min(lowlinks[node], lowlinks[dep])
            elif on_stack.get(dep, False):
                lowlinks[node] = min(lowlinks[node], index[dep])

        if lowlinks[node] == index[node]:
            component = set()
            while True:
                w = stack.pop()
                on_stack[w] = False
                component.add(w)
                if w == node:
                    break
            # Keep cycles with multiple nodes OR self-loops
            if len(component) > 1 or any(
                node in dependencies.get(node, set()) for node in component
            ):
                cycles.append(component)

    # Visit all nodes (both keys and all dependencies) to catch all cycles
    all_nodes = set(dependencies) | {d for deps in dependencies.values() for d in deps}
    # ensure every node is in dependencies, even if with an empty set
    for n in all_nodes:
        dependencies.setdefault(n, set())
    for deps in dependencies.values():
        all_nodes.update(deps)

    for node in all_nodes:
        if node not in index:
            _strongconnect(node)

    return cycles


def find_cycle_path(
    start_node: str, dependencies: Dict[str, Set[str]], cycle_nodes: Set[str]
) -> List[str]:
    """
    Find an actual cycle path starting from start_node within the given cycle_nodes.
    Uses backtracking DFS to guarantee finding a cycle if one exists.

    Args:
        start_node: Node to start the search from
        dependencies: Dict mapping node to set of nodes it depends on
        cycle_nodes: Set of nodes that form the strongly connected component

    Returns:
        A list representing the cycle path (e.g., [A, B, C, A]), or empty list if no path found.
    """

    def _dfs(current: str, path: List[str], visited: Set[str]) -> Optional[List[str]]:
        """Depth-first search with backtracking to find cycle."""
        # Check all neighbors
        for neighbor in dependencies.get(current, set()):
            if neighbor not in cycle_nodes:
                continue

            # Found cycle back to start (and path has more than just start)
            if neighbor == start_node and len(path) > 1:
                return path + [start_node]

            # Skip already visited nodes in current path
            if neighbor in visited:
                continue

            # Recursively explore this neighbor
            result = _dfs(neighbor, path + [neighbor], visited | {neighbor})
            if result:
                return result

        return None

    # Special case: check for self-loop
    if start_node in dependencies.get(start_node, set()):
        return [start_node, start_node]

    # Start DFS from the start_node
    result = _dfs(start_node, [start_node], {start_node})
    return result if result else []


def topological_sort_by_dependency(dependencies: Dict[str, Set[str]]) -> List[str]:
    """
    Perform a topological sort on a dependency graph.
    Return a list of node names sorted so that dependencies come before dependents.

    Raises CircularReferenceError if cycles are detected (including self-loops).
    """
    # First check for cycles
    cycles = find_strongly_connected_components(dependencies)
    if cycles:
        # Format cycle information for error message
        cycle_descriptions = []
        for cycle in cycles:
            # Handle self-loops specially
            if len(cycle) == 1:
                node = next(iter(cycle))
                if node in dependencies.get(node, set()):
                    cycle_descriptions.append(f"{node} -> {node} (self-loop)")
                continue

            # For multi-node cycles, try each node as a starting point
            cycle_path = []
            for start_node in cycle:
                cycle_path = find_cycle_path(start_node, dependencies, cycle)
                if cycle_path:
                    break

            if cycle_path:
                cycle_descriptions.append(" -> ".join(cycle_path))
            else:
                # Fallback: just show the nodes involved
                cycle_descriptions.append(
                    f"Nodes involved: {{{', '.join(sorted(cycle))}}}"
                )

        error_msg = f"Unsupported circular references detected (found {len(cycles)} cycle(s)):\n"
        for i, desc in enumerate(cycle_descriptions, 1):
            error_msg += f"    Cycle {i}: {desc}\n"
        error_msg += (
            "\n"
            "•  Inheritance cycles (e.g. A → B → A) cannot be represented in Python and must be removed before code generation.\n"
            "•  Object-property cycles are currently not supported, but may be in the future, as we plan to add richer circular-reference support.\n"
            "   (see https://github.com/jb2197/akg4pyscf/issues/3)."
        )

        raise CircularReferenceError(error_msg)

    # Make a copy of dependencies to avoid mutating caller's dict
    dependencies = {node: set(deps) for node, deps in dependencies.items()}

    # Build reverse dependency map: node -> nodes that depend on it
    dependents: Dict[str, List[str]] = defaultdict(list)
    for node, node_deps in dependencies.items():
        for dep in node_deps:
            dependents[dep].append(node)

    # Initialize queue with nodes that have no dependencies
    ready = deque([node for node, node_deps in dependencies.items() if not node_deps])
    ordered = []

    # Process nodes in topological order
    while ready:
        current = ready.popleft()
        ordered.append(current)

        # Remove this node from dependencies of its dependents
        for dependent in dependents.get(current, []):
            dependencies[dependent].discard(current)
            if not dependencies[dependent]:
                ready.append(dependent)

    return ordered


def topological_sort_classes_and_properties(
    metamodel: Metamodel, ontology: OntologyInfo
) -> Tuple[List[str], List[str]]:
    """
    Return two lists of strings
        - first: all the class names in inheritance dependency order (parents before subclasses)
        - second: all the property names in inheritance dependency order (super-properties before sub-properties)
    """
    # 1) Grab only the ClassInfo objects in this ontology
    onto_classes: List[ClassInfo] = [
        ci
        for ci in metamodel.classes.values()
        if ci.is_defined_by == ontology.namespace_iri
    ]

    # 2) Build dependency map: class name -> set of its parent names
    class_deps: Dict[str, Set[str]] = {
        cls.name: {
            parent
            for parent in cls.superclasses
            if parent in metamodel.classes  # Validate parent exists
        }
        for cls in onto_classes
    }

    # 3) Topologically sort classes by inheritance
    try:
        sorted_classes = topological_sort_by_dependency(class_deps)
    except CircularReferenceError as e:
        # Provide more context in error
        raise CircularReferenceError(f"In ontology {ontology.namespace}: {e}")

    # 1) Grab only the PropertyInfo objects in this ontology
    onto_properties: List[PropertyInfo] = [
        pi
        for pi in metamodel.properties.values()
        if pi.is_defined_by == ontology.namespace_iri
    ]

    # 2) Build dependency map: class name -> set of its parent names
    property_deps: Dict[str, Set[str]] = {
        prop.name: {
            parent
            for parent in prop.sub_property_of
            if parent in metamodel.properties  # Validate parent exists
        }
        for prop in onto_properties
    }

    # 3) Topologically sort properties by inheritance
    try:
        sorted_properties = topological_sort_by_dependency(property_deps)
    except CircularReferenceError as e:
        # Provide more context in error
        raise CircularReferenceError(f"In ontology {ontology.namespace}: {e}")

    return sorted_classes, sorted_properties


def analyze_class_instance_references(
    metamodel: Metamodel,
) -> Dict[str, Set[str]]:
    """
    Analyze which classes reference which instances in their definitions.
    Returns mapping of class_name -> set of instance names referenced.
    """
    class_instance_refs = {}

    for class_name, class_info in metamodel.classes.items():
        referenced_instances = set()

        # Check owl:hasValue restrictions
        for restriction in class_info.restrictions:
            if restriction.has_value:
                if (
                    restriction.has_value in metamodel.instances
                    or restriction.has_value in metamodel.classes
                ):
                    referenced_instances.add(restriction.has_value)

        # TODO: Update this if the OGM begins supporting enumerations
        # https://github.com/jb2197/akg4pyscf/issues/5

        # Check enumeration members (owl:oneOf)
        # for member in class_info.enumeration_members:
        #     if member in metamodel.instances:
        #         referenced_instances.add(member)

        class_instance_refs[class_name] = referenced_instances

    return class_instance_refs


def topological_sort_classes_and_instances_combined(
    metamodel: Metamodel,
) -> List[str]:
    """
    Build a single dependency graph over both classes and instances.

    - Every class depends on its superclasses.
    - Every class also depends on any instances it "uses" as default fillers
      (owl:hasValue restrictions) or enumeration members.
    - Every instance depends on:
      1. its (primary) class,
      2. any other instances it points to via object-properties.
    """
    combined_deps: Dict[str, Set[str]] = {}

    # Get class-instance reference analysis
    class_instance_refs = analyze_class_instance_references(metamodel)

    # 1) Classes → super-classes + instance references + optionally classes referenced in property annotations (to avoid forwardref)
    for cls in metamodel.classes.values():
        deps = {parent for parent in cls.superclasses if parent in metamodel.classes}

        # Add dependencies on instances referenced by this class
        deps.update(class_instance_refs.get(cls.name, set()))

        # references to other classes in type annotations
        # for prop_name in cls.properties:
        #     prop_info = metamodel.properties.get(prop_name)
        #     if not prop_info:
        #         continue
        #     for rng in prop_info.ranges:
        #         # If this property points to another class, add dependency
        #         if not rng.is_datatype and rng.name in metamodel.classes:
        #             deps.add(rng.name)

        combined_deps[cls.name] = deps

    # 2) Instances → their type class + reference to other instances or classes
    inst_deps = build_instance_dependencies(metamodel)
    for inst_name, deps in inst_deps.items():
        inst_info = metamodel.instances[inst_name]
        deps = set(deps)  # copy
        if inst_info.types:
            primary_type = inst_info.types[0]
            if primary_type in metamodel.classes:
                deps.add(primary_type)
        combined_deps[inst_name] = deps

    return topological_sort_by_dependency(combined_deps)


def build_instance_dependencies(metamodel: Metamodel) -> Dict[str, Set[str]]:
    """
    Build a dependency graph for instances based on their property references.

    Returns:
        Dict mapping instance name to set of instance names it depends on
    """
    dependencies = {}

    for inst_name, inst_info in metamodel.instances.items():
        deps = set()

        # Check all property values for references to other instances
        for prop_name, values in inst_info.property_values.items():
            # Get the property info to check if it's an object property
            prop_info = metamodel.properties.get(prop_name)
            if prop_info and (prop_info.is_object_property or prop_info.is_transitive):
                # These values might be references to other instances
                for value in values:
                    if isinstance(value, str) and (
                        value in metamodel.instances or value in metamodel.classes
                    ):
                        deps.add(value)

        dependencies[inst_name] = deps

    return dependencies


# ============================================================================================================================================================================================================================================================
# ============================== Post Processing: Class Cleaning and Hierarchy Analysis ======================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def get_all_class_ancestors(
    metamodel: Metamodel, cls_name: str, _seen: Set[str] | None = None
) -> List[str]:
    """
    Get all ancestor classes names (including cls_name itself).
    """
    if _seen is None:
        _seen = set()
    if cls_name not in metamodel.classes or cls_name in _seen:
        return []
    _seen.add(cls_name)

    result = [cls_name]
    class_info = metamodel.classes[cls_name]
    for parent in class_info.superclasses:
        result.extend(get_all_class_ancestors(metamodel, parent, _seen))

    return result


def get_class_depth(
    metamodel: Metamodel, class_name: str, _visited: Optional[Set[str]] = None
) -> int:
    """
    Calculate the inheritance depth of a class (distance from root).
    """

    if _visited is None:
        _visited = set()

    if class_name in _visited or class_name not in metamodel.classes:
        return 0

    _visited.add(class_name)

    class_info = metamodel.classes.get(class_name)
    if not class_info or not class_info.superclasses:
        return 0

    # Return 1 + maximum depth of all parents
    max_parent_depth = 0
    for parent in class_info.superclasses:
        parent_depth = get_class_depth(metamodel, parent, _visited.copy())
        max_parent_depth = max(max_parent_depth, parent_depth)

    return 1 + max_parent_depth


def restrictions_are_equivalent(r1: RestrictionNode, r2: RestrictionNode) -> bool:
    """
    Check if two property restrictions are equivalent.
    """
    # Must be on same property
    if r1.on_property != r2.on_property:
        return False

    # Check value restrictions
    if r1.some_values_from != r2.some_values_from:
        return False
    if r1.all_values_from != r2.all_values_from:
        return False
    if r1.has_value != r2.has_value:
        return False

    # Check cardinalities and qualified cardinalities
    if r1.min_cardinality != r2.min_cardinality:
        return False
    if r1.max_cardinality != r2.max_cardinality:
        return False
    if r1.exact_cardinality != r2.exact_cardinality:
        return False
    if r1.min_qualified_cardinality != r2.min_qualified_cardinality:
        return False
    if r1.max_qualified_cardinality != r2.max_qualified_cardinality:
        return False
    if r1.qualified_cardinality_on_class != r2.qualified_cardinality_on_class:
        return False

    # Check datatype restrictions
    if not datatype_restrictions_are_equivalent(
        r1.datatype_restriction, r2.datatype_restriction
    ):
        return False

    return True


def datatype_restrictions_are_equivalent(
    dr1: DatatypeRestriction, dr2: DatatypeRestriction
) -> bool:
    """
    Check if two datatype restrictions are equivalent.
    """
    if dr1 is None and dr2 is None:
        return True
    if dr1 is None or dr2 is None:
        return False

    if dr1.base != dr2.base:
        return False

    facets1 = {(f.facet, f.value) for f in getattr(dr1, "facets", [])}
    facets2 = {(f.facet, f.value) for f in getattr(dr2, "facets", [])}
    if facets1 != facets2:
        return False

    enum1 = set(dr1.literal_enumeration or [])
    enum2 = set(dr2.literal_enumeration or [])

    return enum1 == enum2


def build_class_restriction_maps(
    metamodel: Metamodel, class_name: str
) -> Tuple[Dict[str, List[RestrictionNode]], Dict[str, List[RestrictionNode]]]:
    """
    Build restriction maps for a class and its ancestors.

    Returns:
        Tuple of (own_restrictions, inherited_restrictions) where each is
        a dict mapping property name to list of restrictions
    """
    own_restrictions: Dict[str, List[RestrictionNode]] = defaultdict(list)
    inherited_restrictions: Dict[str, List[RestrictionNode]] = defaultdict(list)

    class_info = metamodel.classes.get(class_name)
    if not class_info:
        return dict(own_restrictions), dict(inherited_restrictions)

    # Collect own restrictions
    for restriction in class_info.restrictions:
        own_restrictions[restriction.on_property].append(restriction)

    # Collect inherited restrictions from all ancestors
    ancestors = get_all_class_ancestors(metamodel, class_name)
    for ancestor_name in ancestors:
        if ancestor_name != class_name:
            ancestor = metamodel.classes.get(ancestor_name)
            if ancestor:
                for restriction in ancestor.restrictions:
                    inherited_restrictions[restriction.on_property].append(restriction)

    return dict(own_restrictions), dict(inherited_restrictions)


def restriction_is_redundant(
    restriction: RestrictionNode, inherited: List[RestrictionNode]
) -> Tuple[bool, bool]:
    """
    Check if a restriction is redundant given inherited restrictions.

    Returns:
        Tuple[bool, bool]: (is_redundant, should_document_in_metadata)
    """
    if restriction.some_values_from:  # Currently not supported by OGM
        return (
            True,
            True,
        )  # Redundant for code generation, but should be documented
    # # all_values_from is set to redundant for om use case
    # if restriction.all_values_from:
    #     return True, True
    return (
        any(
            restrictions_are_equivalent(restriction, inherited_r)
            for inherited_r in inherited
        ),
        False,
    )


def collect_inherited_properties(metamodel: Metamodel, class_name: str) -> Set[str]:
    """
    Collect all properties inherited from ancestor classes.
    """
    inherited = set()
    ancestors = get_all_class_ancestors(metamodel, class_name)

    for ancestor_name in ancestors:
        if ancestor_name != class_name:
            ancestor = metamodel.classes.get(ancestor_name)
            if ancestor:
                inherited.update(ancestor.properties)

    return inherited


def clean_class_properties_and_restrictions(metamodel: Metamodel) -> None:
    """
    Remove redundant properties and restrictions from all classes.

    A property is redundant if:
    - It's inherited from a parent with no new restrictions
    - All its restrictions are identical to inherited ones
    """
    for class_name, class_info in metamodel.classes.items():
        # if not class_info.superclasses:
        #     continue # No cleanup needed for root classes

        inherited_properties = collect_inherited_properties(metamodel, class_name)
        own_restrictions, inherited_restrictions = build_class_restriction_maps(
            metamodel, class_name
        )

        # Properties to keep
        properties_to_keep = []

        # Restrictions to document in metadata
        restrictions_for_metadata = []

        # Helper function to add restriction if not duplicate
        def _add_restriction_for_metadata(prop_name: str, restriction: RestrictionNode):
            # Check if equivalent restriction already exists
            for (
                existing_prop,
                existing_restriction,
            ) in restrictions_for_metadata:
                if prop_name == existing_prop and restrictions_are_equivalent(
                    restriction, existing_restriction
                ):
                    return  # Skip duplicate
            restrictions_for_metadata.append((prop_name, restriction))

        for prop_name in class_info.properties:
            # Check if property has new restrictions
            own_prop_restrictions = own_restrictions.get(prop_name, [])
            inherited_prop_restrictions = inherited_restrictions.get(prop_name, [])

            # Check if property has any new restrictions
            has_new_restrictions = False
            for r in own_prop_restrictions:
                is_redundant, should_document = restriction_is_redundant(
                    r, inherited_prop_restrictions
                )
                if should_document:
                    _add_restriction_for_metadata(prop_name, r)
                if not is_redundant:
                    has_new_restrictions = True

            # Keep if: new restrictions OR not inherited at all
            if has_new_restrictions or prop_name not in inherited_properties:
                properties_to_keep.append(prop_name)

        # Clean restrictions: remove redundant ones
        cleaned_restrictions = []
        for restriction in class_info.restrictions:
            inherited_for_prop = inherited_restrictions.get(restriction.on_property, [])
            is_redundant, should_document = restriction_is_redundant(
                restriction, inherited_for_prop
            )

            if should_document:
                _add_restriction_for_metadata(restriction.on_property, restriction)

            if not is_redundant:
                cleaned_restrictions.append(restriction)

        # Update owl_metadata with unsupported restrictions
        if restrictions_for_metadata:
            if class_info.owl_metadata is None:
                class_info.owl_metadata = {}

            # Group restrictions by property
            unsupported_restrictions = {}
            for prop_name, restriction in restrictions_for_metadata:
                if prop_name not in unsupported_restrictions:
                    unsupported_restrictions[prop_name] = []

                # Format the restriction for documentation
                restriction_desc = _format_restriction_for_metadata(
                    restriction, metamodel
                )
                unsupported_restrictions[prop_name].append(restriction_desc)

            class_info.owl_metadata["unsupported_restrictions"] = (
                unsupported_restrictions
            )

        class_info.properties = properties_to_keep
        class_info.restrictions = cleaned_restrictions


def _format_restriction_for_metadata(
    restriction: RestrictionNode, metamodel: Metamodel
) -> Dict[str, Any]:
    """
    Format a restriction for inclusion in owl_metadata documentation.
    """
    metadata = {
        "on_property": restriction.on_property,
    }

    if restriction.some_values_from:
        # Handle both single values and lists
        if isinstance(restriction.some_values_from, list):
            values = []
            for val in restriction.some_values_from:
                # Try to get a user-friendly name
                if val in metamodel.classes:
                    values.append(metamodel.classes[val].name)
                else:
                    values.append(val)
            metadata["someValuesFrom"] = values
        else:
            val = restriction.some_values_from
            if val in metamodel.classes:
                metadata["someValuesFrom"] = metamodel.classes[val].name
            else:
                metadata["someValuesFrom"] = val

    # Support for allValuesFrom
    if restriction.all_values_from:
        metadata["allValuesFrom"] = restriction.all_values_from

    return metadata


# ============================================================================================================================================================================================================================================================
# ============================== Post Processing: Clean Instances ============================================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def clean_instance_types(metamodel: Metamodel) -> None:
    """
    Clean up instance types by:
    1. Removing invalid type references
    2. Removing redundant supertypes
    3. Resolving to most specific type when multiple remain
    """
    instances_to_remove = []

    for inst_name, inst in metamodel.instances.items():
        # Remove invalid types
        valid_types = [t for t in inst.types if t in metamodel.classes]

        if not valid_types:
            instances_to_remove.append(inst_name)
            continue

        # Remove redundant supertypes
        specific_types = []
        for type_name in valid_types:
            # Check if any other type is a subclass of this one
            is_supertype_of_another = False
            for other_type in valid_types:
                if other_type != type_name:
                    other_ancestors = get_all_class_ancestors(metamodel, other_type)
                    if type_name in other_ancestors:
                        is_supertype_of_another = True
                        break

            if not is_supertype_of_another:
                specific_types.append(type_name)

        # If multiple specific types remain, choose the deepest
        if len(specific_types) > 1:
            depths = {t: get_class_depth(metamodel, t) for t in specific_types}
            primary_type = max(depths, key=depths.get)
            inst.types = [primary_type]
        else:
            inst.types = specific_types

    # Remove untyped instances
    for inst_name in instances_to_remove:
        del metamodel.instances[inst_name]


def collect_class_properties(metamodel: Metamodel, class_name: str) -> Set[str]:
    """
    Collect all properties available to a class (own + inherited).
    """
    properties = set()
    ancestors = get_all_class_ancestors(metamodel, class_name)

    for ancestor_name in ancestors:
        ancestor = metamodel.classes.get(ancestor_name)
        if ancestor:
            properties.update(ancestor.properties)

    return properties


def clean_instance_properties(metamodel: Metamodel) -> None:
    """
    Remove invalid properties from instances.

    A property is invalid if:
    - It doesn't exist in the metamodel
    - It's not available to the instance's type
    """
    for inst in metamodel.instances.values():
        if not inst.types:
            continue

        # Collect all allowed properties for this instance's type
        allowed_properties = set()
        for type_name in inst.types:
            allowed_properties.update(collect_class_properties(metamodel, type_name))

        # Filter property values
        valid_properties = {}
        for prop_name, values in inst.property_values.items():
            # Check if property exists and is allowed for this type
            if prop_name in metamodel.properties and prop_name in allowed_properties:
                valid_properties[prop_name] = values

        inst.property_values = valid_properties


def infer_class_properties_from_instance_usage(metamodel):
    """
    For each instance, add any used properties to the .properties of its class(es).
    """
    # Cache effective props (own + inherited) for every class
    effective_props = {
        cls_name: collect_class_properties(metamodel, cls_name)
        for cls_name in metamodel.classes
    }

    for inst in metamodel.instances.values():
        for cls_name in inst.types:
            cls_info = metamodel.classes.get(cls_name)
            if not cls_info:
                continue
            for prop in inst.property_values:
                # Skip unknown properties
                if prop not in metamodel.properties:
                    continue
                # Only add if truly absent from the effective set
                if prop not in effective_props[cls_name]:
                    cls_info.properties.append(prop)
                    effective_props[cls_name].add(prop)  # keep cache in sync


# ============================================================================================================================================================================================================================================================
# ============================== Post Processing: Clean Ontologies ===========================================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def remove_unreferenced_ontologies(metamodel: Metamodel) -> None:
    """
    Remove ontologies that are not referenced by any class or property in the metamodel.
    """
    referenced_ontologies = set()

    # Check classes
    for class_info in metamodel.classes.values():
        referenced_ontologies.add(class_info.is_defined_by)

    # Check properties
    for prop_info in metamodel.properties.values():
        referenced_ontologies.add(prop_info.is_defined_by)

    # Remove unreferenced ontologies
    ontologies_to_remove = [
        ont_iri
        for ont_iri in metamodel.ontologies
        if ont_iri not in referenced_ontologies
    ]

    for ont_iri in ontologies_to_remove:
        del metamodel.ontologies[ont_iri]


# ============================================================================================================================================================================================================================================================
# ============================== Post Processing: Main Entry =================================================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def post_process_metamodel(
    metamodel: Metamodel,
) -> Tuple[Dict[str, Tuple[List[str], List[str]]], List[str]]:
    """
    Cleans and post-processes the metamodel for OGM code generation.
    """

    def _cleaning_pipeline(meta: Metamodel):
        clean_class_properties_and_restrictions(meta)
        clean_instance_types(meta)
        infer_class_properties_from_instance_usage(meta)
        clean_instance_properties(meta)
        remove_unreferenced_ontologies(meta)

    # 1) Clean everything
    _cleaning_pipeline(metamodel)

    # 2) Sort classes, properties, and instances for code generation
    sorted_classes_and_props_by_ontology = {}
    for ontology_iri, ontology_info in metamodel.ontologies.items():
        sorted_classes, sorted_properties = topological_sort_classes_and_properties(
            metamodel, ontology_info
        )
        sorted_classes_and_props_by_ontology[ontology_iri] = (
            sorted_classes,
            sorted_properties,
        )

    all_instances_and_classes_sorted = topological_sort_classes_and_instances_combined(
        metamodel
    )

    return (
        sorted_classes_and_props_by_ontology,
        all_instances_and_classes_sorted,
    )
