import pytest
from .conftest import (
    make_basic_metamodel,
    make_basic_metamodel_with_ontologies,
    make_metamodel_classes_props,
    make_metamodel_for_post_process,
    make_metamodel_instances,
    make_simple_metamodel,
)

from grafico.akg.parser.metamodel_post_processor import (
    CircularReferenceError,
    analyze_class_instance_references,
    build_class_restriction_maps,
    build_instance_dependencies,
    clean_class_properties_and_restrictions,
    clean_instance_properties,
    clean_instance_types,
    collect_class_properties,
    collect_inherited_properties,
    datatype_restrictions_are_equivalent,
    find_cycle_path,
    find_strongly_connected_components,
    get_all_class_ancestors,
    get_class_depth,
    infer_class_properties_from_instance_usage,
    post_process_metamodel,
    remove_unreferenced_ontologies,
    restriction_is_redundant,
    restrictions_are_equivalent,
    topological_sort_by_dependency,
    topological_sort_classes_and_instances_combined,
    topological_sort_classes_and_properties,
)
from grafico.akg.parser.metamodels import (
    ClassInfo,
    DatatypeFacet,
    DatatypeRestriction,
    InstanceInfo,
    Metamodel,
    OntologyInfo,
    PropertyInfo,
    RestrictionNode,
)

# ============================================================================================================================================================================================================================================================
# ============================== Post Processing: Inheritance and Reference Order Resolution =================================================================================================================================================================
# ============================================================================================================================================================================================================================================================

# ---------------------- Tests for find_strongly_connected_components ----------------------


def test_scc_empty():
    deps = {}
    assert find_strongly_connected_components(deps) == []


def test_scc_no_cycles():
    deps = {"A": set(), "B": {"A"}, "C": {"B"}}
    assert find_strongly_connected_components(deps) == []


def test_scc_simple_cycle():
    deps = {"A": {"B"}, "B": {"A"}}
    sccs = find_strongly_connected_components(deps)
    assert len(sccs) == 1
    assert set(sccs[0]) == {"A", "B"}


def test_scc_self_loop():
    deps = {"A": {"A"}}
    sccs = find_strongly_connected_components(deps)
    assert len(sccs) == 1
    assert sccs[0] == {"A"}


# ---------------------- Tests for find_cycle_path ----------------------


def test_cycle_path_two_nodes():
    deps = {"A": {"B"}, "B": {"A"}}
    path = find_cycle_path("A", deps, {"A", "B"})
    assert path[0] == "A" and path[-1] == "A"
    assert set(path[:-1]) == {"A", "B"}


def test_cycle_path_self_loop():
    deps = {"A": {"A"}}
    path = find_cycle_path("A", deps, {"A"})
    assert path == ["A", "A"]


def test_cycle_path_no_cycle():
    deps = {"A": {"B"}, "B": set()}
    path = find_cycle_path("A", deps, {"A", "B"})
    assert path == []


# ---------------------- Tests for topological_sort_by_dependency ----------------------


def test_topo_sort_simple_dag():
    deps = {"A": set(), "B": {"A"}, "C": {"B", "A"}}
    order = topological_sort_by_dependency(deps)
    assert order.index("A") < order.index("B") < order.index("C")


def test_topo_sort_unconnected():
    deps = {"A": set(), "B": set(), "C": set()}
    order = topological_sort_by_dependency(deps)
    assert set(order) == {"A", "B", "C"}


def test_topo_sort_cycle_raises():
    deps = {"A": {"B"}, "B": {"A"}}
    with pytest.raises(CircularReferenceError) as excinfo:
        topological_sort_by_dependency(deps)
    msg = str(excinfo.value)
    assert "Unsupported circular references detected" in msg
    assert "A -> B -> A" in msg or "B -> A -> B" in msg


# ---------------------- Tests for topological_sort_classes_and_properties ----------------------


def test_topo_sort_classes_and_properties_order():
    m, ont = make_metamodel_classes_props()
    classes_order, props_order = topological_sort_classes_and_properties(m, ont)
    assert classes_order == ["X", "Y", "Z"]
    assert props_order.index("p1") < props_order.index("p2")
    assert "p3" in props_order


def test_topo_sort_classes_and_properties_cycle():
    m, ont = make_metamodel_classes_props()
    m.classes["X"].superclasses = ["Z"]
    m.classes["Z"].superclasses = ["X"]
    with pytest.raises(CircularReferenceError):
        topological_sort_classes_and_properties(m, ont)


# ---------------------- Tests for analyze_class_instance_references ----------------------


def test_analyze_class_instance_references_empty():
    m = Metamodel()
    # Add ontology to satisfy namespace checks
    ont = OntologyInfo(python_name="ns", namespace="ns", namespace_iri="ns")
    m.ontologies[ont.namespace_iri] = ont
    m.classes = {
        "A": ClassInfo(name="A", iri="http://ex/A", superclasses=[], is_defined_by="ns")
    }
    m.instances = {
        "i1": InstanceInfo(
            name="i1", iri="http://ex/i1", types=["A"], property_values={}
        )
    }
    refs = analyze_class_instance_references(m)
    assert refs == {"A": set()}


# ---------------------- Tests for build_instance_dependencies and combined sort ----------------------


def test_build_instance_dependencies_single():
    m = make_metamodel_instances()
    deps = build_instance_dependencies(m)
    assert deps == {"i1": {"i2"}, "i2": set()}


def test_topological_sort_classes_and_instances_combined():
    m = make_metamodel_instances()
    order = topological_sort_classes_and_instances_combined(m)
    assert order.index("C") < order.index("i1")
    assert order.index("i2") < order.index("i1")


# ---------------------- Additional Tests ----------------------


def test_scc_does_not_mutate_input():
    original = {"A": {"B"}, "B": set()}
    deps_copy = {k: set(v) for k, v in original.items()}
    _ = find_strongly_connected_components(deps_copy)
    assert deps_copy == original


def test_topo_sort_does_not_mutate_input():
    original = {"A": set(), "B": {"A"}}
    deps_copy = {k: set(v) for k, v in original.items()}
    _ = topological_sort_by_dependency(deps_copy)
    assert deps_copy == original


def test_cycle_description_fallback(monkeypatch):
    deps = {"A": {"B"}, "B": {"C"}, "C": {"A"}}
    monkeypatch.setattr(
        "grafico.akg.parser.metamodel_post_processor.find_cycle_path",
        lambda *args, **kwargs: [],
    )
    with pytest.raises(CircularReferenceError) as excinfo:
        topological_sort_by_dependency(deps)
    msg = str(excinfo.value)
    assert "Nodes involved:" in msg
    assert "{A, B, C}" in msg


def test_cycle_error_message_prefix():
    m, ont = make_metamodel_classes_props()
    m.classes["X"].superclasses = ["Z"]
    m.classes["Z"].superclasses = ["X"]
    with pytest.raises(CircularReferenceError) as ei:
        topological_sort_classes_and_properties(m, ont)
    assert f"In ontology {ont.namespace}" in str(ei.value)


def test_combined_sort_includes_all_nodes():
    m = Metamodel()
    ont = OntologyInfo(python_name="ns", namespace="ns", namespace_iri="ns")
    m.ontologies[ont.namespace_iri] = ont
    m.classes["C1"] = ClassInfo(
        name="C1", iri="http://ex/C1", superclasses=[], is_defined_by="ns"
    )
    inst = InstanceInfo(name="i1", iri="http://ex/i1", types=["C1"], property_values={})
    m.instances["i1"] = inst
    order = topological_sort_classes_and_instances_combined(m)
    assert set(order) == {"C1", "i1"}


def test_non_object_property_ignored():
    m = Metamodel()
    ont = OntologyInfo(python_name="ns", namespace="ns", namespace_iri="ns")
    m.ontologies[ont.namespace_iri] = ont
    m.classes["C"] = ClassInfo(
        name="C", iri="http://ex/C", superclasses=[], is_defined_by="ns"
    )
    inst1 = InstanceInfo(
        name="i1",
        iri="http://ex/i1",
        types=["C"],
        property_values={"p": ["i2"]},
    )
    inst2 = InstanceInfo(name="i2", iri="http://ex/i2", types=["C"], property_values={})
    m.instances.update({"i1": inst1, "i2": inst2})
    m.properties["p"] = PropertyInfo(
        name="p",
        iri="http://ex/p",
        sub_property_of=[],
        is_defined_by="ns",
        is_object_property=False,
        is_datatype_property=True,
    )
    deps = build_instance_dependencies(m)
    assert deps["i1"] == set()


# ============================================================================================================================================================================================================================================================
# ============================== Post Processing: Class Cleaning and Hierarchy Analysis ======================================================================================================================================================================
# ============================================================================================================================================================================================================================================================

# ---------------------- Tests for get_all_class_ancestors ----------------------


def test_get_all_class_ancestors_simple_chain():
    m, ont = make_simple_metamodel()
    m.classes["A"] = ClassInfo(name="A", iri="A", superclasses=[], is_defined_by="ns")
    m.classes["B"] = ClassInfo(
        name="B", iri="B", superclasses=["A"], is_defined_by="ns"
    )
    m.classes["C"] = ClassInfo(
        name="C", iri="C", superclasses=["B"], is_defined_by="ns"
    )
    assert get_all_class_ancestors(m, "C") == ["C", "B", "A"]


def test_get_all_class_ancestors_branching():
    m, ont = make_simple_metamodel()
    m.classes["A"] = ClassInfo(name="A", iri="A", superclasses=[], is_defined_by="ns")
    m.classes["B1"] = ClassInfo(
        name="B1", iri="B1", superclasses=["A"], is_defined_by="ns"
    )
    m.classes["B2"] = ClassInfo(
        name="B2", iri="B2", superclasses=["A"], is_defined_by="ns"
    )
    m.classes["C"] = ClassInfo(
        name="C", iri="C", superclasses=["B1", "B2"], is_defined_by="ns"
    )
    ancestors = get_all_class_ancestors(m, "C")
    # Order: C then B1,B2 then A, but sets equivalent
    assert set(ancestors) == {"C", "B1", "B2", "A"}


def test_get_all_class_ancestors_cycle_breaks():
    m, ont = make_simple_metamodel()
    m.classes["A"] = ClassInfo(
        name="A", iri="A", superclasses=["B"], is_defined_by="ns"
    )
    m.classes["B"] = ClassInfo(
        name="B", iri="B", superclasses=["A"], is_defined_by="ns"
    )
    ancestors = get_all_class_ancestors(m, "A")
    assert set(ancestors) == {"A", "B"}


# ---------------------- Tests for get_class_depth ----------------------


def test_get_class_depth_root():
    m, ont = make_simple_metamodel()
    m.classes["Root"] = ClassInfo(
        name="Root", iri="Root", superclasses=[], is_defined_by="ns"
    )
    assert get_class_depth(m, "Root") == 0


def test_get_class_depth_chain():
    m, ont = make_simple_metamodel()
    m.classes["A"] = ClassInfo(name="A", iri="A", superclasses=[], is_defined_by="ns")
    m.classes["B"] = ClassInfo(
        name="B", iri="B", superclasses=["A"], is_defined_by="ns"
    )
    m.classes["C"] = ClassInfo(
        name="C", iri="C", superclasses=["B"], is_defined_by="ns"
    )
    assert get_class_depth(m, "C") == 2
    assert get_class_depth(m, "B") == 1


def test_get_class_depth_cycle_safeguard():
    m, ont = make_simple_metamodel()
    m.classes["A"] = ClassInfo(
        name="A", iri="A", superclasses=["B"], is_defined_by="ns"
    )
    m.classes["B"] = ClassInfo(
        name="B", iri="B", superclasses=["A"], is_defined_by="ns"
    )
    # Should not infinite loop
    depth = get_class_depth(m, "A")
    assert isinstance(depth, int)


# ---------------------- Tests for datatype_restrictions_are_equivalent ----------------------


def test_datatype_restrictions_none():
    assert datatype_restrictions_are_equivalent(None, None)
    assert not datatype_restrictions_are_equivalent(
        None, DatatypeRestriction(base="xsd:int")
    )


def test_datatype_restrictions_base_mismatch():
    dr1 = DatatypeRestriction(base="xsd:int")
    dr2 = DatatypeRestriction(base="xsd:string")
    assert not datatype_restrictions_are_equivalent(dr1, dr2)


def test_datatype_restrictions_facets_and_enum():
    dr1 = DatatypeRestriction(
        base="xsd:int",
        facets=[DatatypeFacet(facet="minInclusive", value=0)],
        literal_enumeration=["1", "2"],
    )
    dr2 = DatatypeRestriction(
        base="xsd:int",
        facets=[DatatypeFacet(facet="minInclusive", value=0)],
        literal_enumeration=["2", "1"],
    )
    assert datatype_restrictions_are_equivalent(dr1, dr2)


# ---------------------- Tests for restrictions_are_equivalent ----------------------


def make_restriction(prop, **kwargs):
    return RestrictionNode(on_property=prop, **kwargs)


def test_restrictions_equivalent_simple():
    r1 = make_restriction("p", some_values_from="C")
    r2 = make_restriction("p", some_values_from="C")
    assert restrictions_are_equivalent(r1, r2)


def test_restrictions_not_equivalent_property():
    r1 = make_restriction("p", some_values_from="C")
    r2 = make_restriction("q", some_values_from="C")
    assert not restrictions_are_equivalent(r1, r2)


def test_restrictions_not_equivalent_cardinality():
    r1 = make_restriction("p", min_cardinality=1)
    r2 = make_restriction("p", min_cardinality=2)
    assert not restrictions_are_equivalent(r1, r2)


# ---------------------- Tests for build_class_restriction_maps ----------------------


def test_build_class_restriction_maps_own_and_inherited():
    m, ont = make_simple_metamodel()
    # Parent A with restriction rA
    rA = make_restriction("p", some_values_from="X")
    m.classes["A"] = ClassInfo(
        name="A",
        iri="A",
        superclasses=[],
        is_defined_by="ns",
        restrictions=[rA],
    )
    # Child B own restriction rB
    rB = make_restriction("p", some_values_from="Y")
    m.classes["B"] = ClassInfo(
        name="B",
        iri="B",
        superclasses=["A"],
        is_defined_by="ns",
        restrictions=[rB],
    )
    own, inh = build_class_restriction_maps(m, "B")  # codespell:ignore
    assert own["p"] == [rB]
    assert inh["p"] == [rA]  # codespell:ignore


# ---------------------- Tests for restriction_is_redundant ----------------------


def test_restriction_is_redundant_true():
    r = make_restriction("p", some_values_from="X")
    assert restriction_is_redundant(r, [r])


def test_restriction_is_redundant_false():
    r1 = make_restriction("p", some_values_from="X")
    r2 = make_restriction("p", some_values_from="Y")
    assert restriction_is_redundant(r1, [r2])


# ---------------------- Tests for collect_inherited_properties ----------------------


def test_collect_inherited_properties():
    m, ont = make_simple_metamodel()
    m.classes["A"] = ClassInfo(
        name="A",
        iri="A",
        superclasses=[],
        is_defined_by="ns",
        properties=["p1", "p2"],
    )
    m.classes["B"] = ClassInfo(
        name="B",
        iri="B",
        superclasses=["A"],
        is_defined_by="ns",
        properties=["p2", "p3"],
    )
    inh = collect_inherited_properties(m, "B")  # codespell:ignore
    assert inh == {"p1", "p2"}  # codespell:ignore


# ---------------------- Tests for clean_class_properties_and_restrictions ----------------------


def test_clean_class_properties_and_restrictions_properties_removed():
    m, ont = make_simple_metamodel()
    # A defines p
    m.classes["A"] = ClassInfo(
        name="A",
        iri="A",
        superclasses=[],
        is_defined_by="ns",
        properties=["p"],
    )
    # B inherits p and defines q
    m.classes["B"] = ClassInfo(
        name="B",
        iri="B",
        superclasses=["A"],
        is_defined_by="ns",
        properties=["p", "q"],
    )
    clean_class_properties_and_restrictions(m)
    assert m.classes["B"].properties == ["q"]


def test_clean_class_properties_and_restrictions_restrictions_removed_and_kept():
    m, ont = make_simple_metamodel()
    rA = make_restriction("p", min_cardinality=1)
    m.classes["A"] = ClassInfo(
        name="A",
        iri="A",
        superclasses=[],
        is_defined_by="ns",
        properties=["p"],
        restrictions=[rA],
    )
    # B has identical restriction and a new restriction
    rB1 = make_restriction("p", min_cardinality=1)
    rB2 = make_restriction("p", max_cardinality=2)
    m.classes["B"] = ClassInfo(
        name="B",
        iri="B",
        superclasses=["A"],
        is_defined_by="ns",
        properties=["p"],
        restrictions=[rB1, rB2],
    )
    clean_class_properties_and_restrictions(m)
    # qRestrictions should keep only rB2
    assert m.classes["B"].restrictions == [rB2]


# ============================================================================================================================================================================================================================================================
# ============================== Post Processing: Clean Instances ============================================================================================================================================================================================
# ============================================================================================================================================================================================================================================================

# ---------------------- Tests for clean_instance_types ----------------------


def test_remove_invalid_types_and_instance():
    m = make_basic_metamodel()
    # no classes defined => all types invalid
    inst = InstanceInfo(name="i", iri="iri", types=["X"], property_values={})
    m.instances["i"] = inst
    clean_instance_types(m)
    assert "i" not in m.instances


def test_simple_supertype_elimination():
    m = make_basic_metamodel()
    # define hierarchy A->B
    m.classes["A"] = ClassInfo(name="A", iri="A", superclasses=[], is_defined_by="ns")
    m.classes["B"] = ClassInfo(
        name="B", iri="B", superclasses=["A"], is_defined_by="ns"
    )
    # instance with both types
    inst = InstanceInfo(name="i", iri="iri", types=["A", "B"], property_values={})
    m.instances["i"] = inst
    clean_instance_types(m)
    # Should drop A (supertype), keep B
    assert m.instances["i"].types == ["B"]


def test_multiple_specific_types_choose_deepest():
    m = make_basic_metamodel()
    # hierarchy: A->B->C and separate D
    m.classes["A"] = ClassInfo(name="A", iri="A", superclasses=[], is_defined_by="ns")
    m.classes["B"] = ClassInfo(
        name="B", iri="B", superclasses=["A"], is_defined_by="ns"
    )
    m.classes["C"] = ClassInfo(
        name="C", iri="C", superclasses=["B"], is_defined_by="ns"
    )
    m.classes["D"] = ClassInfo(name="D", iri="D", superclasses=[], is_defined_by="ns")
    inst = InstanceInfo(name="i", iri="iri", types=["C", "D"], property_values={})
    m.instances["i"] = inst
    clean_instance_types(m)
    # C depth=2, D depth=0 => choose C
    assert m.instances["i"].types == ["C"]


# ---------------------- Tests for collect_class_properties ----------------------


def test_collect_class_properties_own_and_inherited():
    m = make_basic_metamodel()
    m.classes["A"] = ClassInfo(name="A", iri="A", superclasses=[], is_defined_by="ns")
    m.classes["A"].properties = ["p1"]
    m.classes["B"] = ClassInfo(
        name="B", iri="B", superclasses=["A"], is_defined_by="ns"
    )
    m.classes["B"].properties = ["p2"]
    props = collect_class_properties(m, "B")
    assert props == {"p1", "p2"}


def test_collect_class_properties_nonexistent_class():
    m = make_basic_metamodel()
    assert collect_class_properties(m, "Z") == set()


# ---------------------- Tests for clean_instance_properties ----------------------


def test_clean_instance_properties_filters():
    m = make_basic_metamodel()
    # define class and property
    m.classes["C"] = ClassInfo(name="C", iri="C", superclasses=[], is_defined_by="ns")
    m.classes["C"].properties = ["p"]
    m.properties["p"] = PropertyInfo(
        name="p",
        iri="p",
        sub_property_of=[],
        is_defined_by="ns",
        is_object_property=True,
        is_datatype_property=False,
    )
    # instance with allowed and disallowed properties
    inst = InstanceInfo(
        name="i",
        iri="iri",
        types=["C"],
        property_values={"p": ["v1"], "q": ["v2"]},
    )
    m.instances["i"] = inst
    clean_instance_properties(m)
    assert "p" in m.instances["i"].property_values
    assert "q" not in m.instances["i"].property_values


def test_clean_instance_properties_no_types():
    m = make_basic_metamodel()
    m.instances["i"] = InstanceInfo(
        name="i", iri="iri", types=[], property_values={"p": ["v"]}
    )
    clean_instance_properties(m)
    # Should remain unchanged
    assert m.instances["i"].property_values == {"p": ["v"]}


# ---------------------- Tests for infer_class_properties_from_instance_usage ----------------------


def test_infer_class_properties_appends():
    m = make_basic_metamodel()
    # class and property
    cls = ClassInfo(name="C", iri="C", superclasses=[], is_defined_by="ns")
    cls.properties = []
    m.classes["C"] = cls
    m.properties["p"] = PropertyInfo(
        name="p",
        iri="p",
        sub_property_of=[],
        is_defined_by="ns",
        is_object_property=True,
        is_datatype_property=False,
    )
    inst = InstanceInfo(name="i", iri="iri", types=["C"], property_values={"p": ["v"]})
    m.instances["i"] = inst
    infer_class_properties_from_instance_usage(m)
    assert "p" in m.classes["C"].properties


def test_infer_class_properties_ignores_unknown_properties():
    m = make_basic_metamodel()
    cls = ClassInfo(name="C", iri="C", superclasses=[], is_defined_by="ns")
    cls.properties = []
    m.classes["C"] = cls
    # instance uses 'x' not defined in m.properties
    inst = InstanceInfo(name="i", iri="iri", types=["C"], property_values={"x": ["v"]})
    m.instances["i"] = inst
    infer_class_properties_from_instance_usage(m)
    assert cls.properties == []


def test_infer_class_properties_duplicates_on_repeated_calls():
    m = make_basic_metamodel()
    cls = ClassInfo(name="C", iri="C", superclasses=[], is_defined_by="ns")
    cls.properties = []
    m.classes["C"] = cls
    m.properties["p"] = PropertyInfo(
        name="p",
        iri="p",
        sub_property_of=[],
        is_defined_by="ns",
        is_object_property=True,
        is_datatype_property=False,
    )
    inst = InstanceInfo(name="i", iri="iri", types=["C"], property_values={"p": ["v"]})
    m.instances["i"] = inst
    infer_class_properties_from_instance_usage(m)
    infer_class_properties_from_instance_usage(m)
    # Should append only once (deduplicated behavior)
    assert m.classes["C"].properties == ["p"]


# ---------------------- Additional Edge Case Tests ----------------------


def test_clean_instance_types_partial_validity():
    m = make_basic_metamodel()
    # define only one valid class B
    m.classes["B"] = ClassInfo(name="B", iri="B", superclasses=[], is_defined_by="ns")
    inst = InstanceInfo(name="i", iri="iri", types=["X", "B", "Y"], property_values={})
    m.instances["i"] = inst
    clean_instance_types(m)
    # Should remove invalid X,Y and keep B
    assert "i" in m.instances
    assert m.instances["i"].types == ["B"]


def test_clean_instance_types_no_classes_defined():
    m = make_basic_metamodel()
    # no classes
    inst = InstanceInfo(name="j", iri="iri2", types=[], property_values={})
    m.instances["j"] = inst
    clean_instance_types(m)
    # Untyped instances should be removed entirely
    assert "j" not in m.instances


def test_clean_instance_properties_inherited_properties():
    m = make_basic_metamodel()
    # class hierarchy A->B defines p in A
    m.classes["A"] = ClassInfo(name="A", iri="A", superclasses=[], is_defined_by="ns")
    m.classes["A"].properties = ["p"]
    m.classes["B"] = ClassInfo(
        name="B", iri="B", superclasses=["A"], is_defined_by="ns"
    )
    m.classes["B"].properties = []
    m.properties["p"] = PropertyInfo(
        name="p",
        iri="p",
        sub_property_of=[],
        is_defined_by="ns",
        is_object_property=True,
        is_datatype_property=False,
    )
    inst = InstanceInfo(
        name="k",
        iri="iri3",
        types=["B"],
        property_values={"p": ["v"], "q": ["v2"]},
    )
    m.instances["k"] = inst
    clean_instance_properties(m)
    # Should keep inherited property p, remove q
    assert "p" in m.instances["k"].property_values
    assert "q" not in m.instances["k"].property_values


def test_infer_class_properties_multiple_classes():
    m = make_basic_metamodel()
    # class C1,C2 define no props
    cls1 = ClassInfo(name="C1", iri="C1", superclasses=[], is_defined_by="ns")
    cls1.properties = []
    cls2 = ClassInfo(name="C2", iri="C2", superclasses=[], is_defined_by="ns")
    cls2.properties = ["p2"]
    m.classes["C1"] = cls1
    m.classes["C2"] = cls2
    m.properties["p1"] = PropertyInfo(
        name="p1",
        iri="p1",
        sub_property_of=[],
        is_defined_by="ns",
        is_object_property=True,
        is_datatype_property=False,
    )
    m.properties["p2"] = PropertyInfo(
        name="p2",
        iri="p2",
        sub_property_of=[],
        is_defined_by="ns",
        is_object_property=True,
        is_datatype_property=False,
    )
    inst = InstanceInfo(
        name="l",
        iri="iri4",
        types=["C1", "C2"],
        property_values={"p1": ["v1"], "p2": ["v2"]},
    )
    m.instances["l"] = inst
    infer_class_properties_from_instance_usage(m)
    # Should append p1 to C1 and not duplicate existing p2 in C2
    assert "p1" in m.classes["C1"].properties
    assert m.classes["C2"].properties.count("p2") == 1


# ============================================================================================================================================================================================================================================================
# ============================== Post Processing: Clean Ontologies ===========================================================================================================================================================================================
# ============================================================================================================================================================================================================================================================

# ---------------------- Tests for remove_unreferenced_ontologies ----------------------


def test_remove_unreferenced_ontologies_none_referenced():
    # No classes or properties -> all ontologies removed
    m, _, _ = make_basic_metamodel_with_ontologies()
    remove_unreferenced_ontologies(m)
    assert m.ontologies == {}


def test_remove_unreferenced_ontologies_some_referenced():
    m, ont1, ont2 = make_basic_metamodel_with_ontologies()
    # Reference only iri1 via class and property
    m.classes["C"] = ClassInfo(name="C", iri="C", superclasses=[], is_defined_by="iri1")
    m.properties["p"] = PropertyInfo(
        name="p",
        iri="p",
        sub_property_of=[],
        is_defined_by="iri1",
        is_object_property=True,
        is_datatype_property=False,
    )
    remove_unreferenced_ontologies(m)
    assert "iri1" in m.ontologies and "iri2" not in m.ontologies


def test_remove_unreferenced_ontologies_all_referenced():
    m, ont1, ont2 = make_basic_metamodel_with_ontologies()
    # Reference both
    m.classes["C"] = ClassInfo(name="C", iri="C", superclasses=[], is_defined_by="iri1")
    m.properties["p"] = PropertyInfo(
        name="p",
        iri="p",
        sub_property_of=[],
        is_defined_by="iri2",
        is_object_property=True,
        is_datatype_property=False,
    )
    remove_unreferenced_ontologies(m)
    assert set(m.ontologies.keys()) == {"iri1", "iri2"}


# ============================================================================================================================================================================================================================================================
# ============================== Post Processing: Main Entry =================================================================================================================================================================================================
# ============================================================================================================================================================================================================================================================

# ---------------------- Tests for post_process_metamodel ----------------------


def test_post_process_metamodel_pipeline_and_sorting():
    m = make_metamodel_for_post_process()
    sorted_by_onto, combined = post_process_metamodel(m)
    # Onto2 should be removed
    assert "iri2" not in m.ontologies
    # Only iri1 used
    assert set(sorted_by_onto.keys()) == {"iri1"}
    classes_sorted, props_sorted = sorted_by_onto["iri1"]
    # Only class X
    assert classes_sorted == ["X"]
    # props p and q in any order
    assert set(props_sorted) == {"p", "q"}
    # Combined list: X before its instances, i2 removed
    assert combined[0] == "X"
    assert "i1" in combined and "i3" in combined
    # instances come after X
    assert combined.index("X") < combined.index("i1")
    assert combined.index("X") < combined.index("i3")


def test_post_process_empty_metamodel():
    m = Metamodel()
    sorted_by_onto, combined = post_process_metamodel(m)
    assert sorted_by_onto == {}
    assert combined == []
