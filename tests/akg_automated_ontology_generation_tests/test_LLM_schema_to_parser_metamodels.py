from types import SimpleNamespace

import pytest

from pydantic import ValidationError

import akg.automated_ontology_generation.LLM_schema_to_parser_metamodels as conv

from akg.automated_ontology_generation.LLM_schema_to_parser_metamodels import (
    ConversionError,
    _convert_datatype_property,
    _convert_object_property,
    _ensure_known_props,
    _process_class_property_usage_restrictions,
    _sort_patch_classes_by_inheritance,
    apply_ontology_patch,
    apply_ontology_patch_with_validation,
    ontology_schema_to_metamodel,
)
from akg.automated_ontology_generation.ontology_schema import (
    ClassDefinition,
    ClassExtension,
    DatatypePropertyDefinition,
    NumericFacets,
    ObjectPropertyDefinition,
    OntologySchema,
    PropertyUsageRestriction,
    StringFacets,
)
from akg.parser.metamodels import Metamodel, PropertyInfo, TypeInfo
from tests.akg_automated_ontology_generation_tests.conftest import (
    BASE_IRI,
    _base_metamodel,
    _install_fake_postprocessor,
    _ns_classes_dict,
    _patch,
)

from conftest import _FakeClass, _FakePropertyUsageRestriction, _FakeSchema


# =====================================================================
# ======================== Conversion Helpers =========================
# =====================================================================

# ------------------------- _convert_object_property -------------------------


def test_convert_object_property_single_range_and_annotations_and_transitivity():
    base_iri = "http://ex.org/core"
    op = ObjectPropertyDefinition(
        name="hasChild",
        range="Person",
        is_transitive=True,
        label="Has child",
        comment="Links parent to child.",
    )
    pi: PropertyInfo = _convert_object_property(op, base_iri)

    assert pi.name == "hasChild"
    assert pi.iri == f"{base_iri}/hasChild"
    assert pi.is_object_property is True
    assert pi.is_datatype_property is False
    assert pi.is_transitive is True
    assert pi.domains == []  # filled later per-class
    assert [t.name for t in pi.ranges] == ["Person"]
    assert all(t.is_datatype is False for t in pi.ranges)
    assert pi.labels == ["Has child"]
    assert pi.comments == ["Links parent to child."]
    assert pi.is_defined_by == base_iri


def test_convert_object_property_union_range_list():
    base_iri = "http://ex.org/chem"
    op = ObjectPropertyDefinition(
        name="interactsWith",
        range=["Protein", "Ligand"],
        is_transitive=False,
    )
    pi: PropertyInfo = _convert_object_property(op, base_iri)

    assert pi.is_object_property is True and pi.is_datatype_property is False
    assert [t.name for t in pi.ranges] == ["Protein", "Ligand"]
    assert all(t.is_datatype is False for t in pi.ranges)
    assert pi.labels == [] and pi.comments == []  # None -> []


# ------------------------ _convert_datatype_property ------------------------


def test_convert_datatype_property_single_str_with_string_facets_restriction():
    base_iri = "http://ex.org/core"
    dp = DatatypePropertyDefinition(
        name="symbol",
        datatype_range="str",
        string_facets=StringFacets(
            pattern=r"^[A-Z]{1,3}$",
            length=None,
            minLength=1,
            maxLength=3,
        ),
        label="Symbol",
        comment="Short string symbol",
    )
    pi: PropertyInfo = _convert_datatype_property(dp, base_iri)

    assert pi.name == "symbol"
    assert pi.iri == f"{base_iri}/symbol"
    assert pi.is_object_property is False
    assert pi.is_datatype_property is True
    assert pi.domains == []

    # Single range TypeInfo with attached DatatypeRestriction
    assert len(pi.ranges) == 1
    t: TypeInfo = pi.ranges[0]
    assert t.is_datatype is True
    assert t.name == "str"
    assert t.datatype_restriction is not None
    dr = t.datatype_restriction
    assert dr.base == "str"
    # Facets should include pattern + minLength + maxLength with expected value_datatype
    facets = {(f.facet, f.value, f.value_datatype) for f in dr.facets}
    assert ("pattern", r"^[A-Z]{1,3}$", "xsd:string") in facets
    assert ("minLength", 1, "xsd:nonNegativeInteger") in facets
    assert ("maxLength", 3, "xsd:nonNegativeInteger") in facets

    assert pi.labels == ["Symbol"]
    assert pi.comments == ["Short string symbol"]
    assert pi.is_defined_by == base_iri


def test_convert_datatype_property_single_int_with_numeric_facets_integer_datatype():
    base_iri = "http://ex.org/core"
    dp = DatatypePropertyDefinition(
        name="age",
        datatype_range="int",
        numeric_facets=NumericFacets(
            minInclusive=0,
            maxExclusive=150,  # any numeric ok; conversion should choose xsd:integer
        ),
        label=None,
        comment=None,
    )
    pi: PropertyInfo = _convert_datatype_property(dp, base_iri)

    assert pi.is_datatype_property is True and pi.is_object_property is False
    assert [t.name for t in pi.ranges] == ["int"]
    t: TypeInfo = pi.ranges[0]
    assert t.is_datatype is True
    assert t.datatype_restriction is not None
    dr = t.datatype_restriction
    facets = {(f.facet, f.value_datatype) for f in dr.facets}
    # For int, value_datatype must be xsd:integer
    assert ("minInclusive", "xsd:integer") in facets
    assert ("maxExclusive", "xsd:integer") in facets
    # Labels/comments should default to []
    assert pi.labels == [] and pi.comments == []


def test_convert_datatype_property_single_float_with_numeric_facets_float_datatype():
    base_iri = "http://ex.org/core"
    dp = DatatypePropertyDefinition(
        name="ratio",
        datatype_range="float",
        numeric_facets=NumericFacets(
            minExclusive=0.0,
            maxInclusive=1.0,
        ),
    )
    pi: PropertyInfo = _convert_datatype_property(dp, base_iri)
    t: TypeInfo = pi.ranges[0]
    assert t.datatype_restriction is not None
    facets = {(f.facet, f.value_datatype) for f in t.datatype_restriction.facets}
    # For float, value_datatype must be xsd:float
    assert ("minExclusive", "xsd:float") in facets
    assert ("maxInclusive", "xsd:float") in facets


def test_convert_datatype_property_union_list_no_restriction_and_all_ranges_datatypes():
    base_iri = "http://ex.org/core"
    dp = DatatypePropertyDefinition(
        name="valueOrFlag",
        datatype_range=[
            "int",
            "bool",
        ],  # list => no facets allowed by schema; conv must attach no restriction
    )
    pi: PropertyInfo = _convert_datatype_property(dp, base_iri)

    assert pi.is_datatype_property is True and pi.is_object_property is False
    assert [t.name for t in pi.ranges] == ["int", "bool"]
    assert all(t.is_datatype is True for t in pi.ranges)
    assert all(
        t.datatype_restriction is None for t in pi.ranges
    )  # list => no restriction


# --------------------------- _ensure_known_props ----------------------------


def test_ensure_known_props_raises_for_missing_object_and_datatype_props():
    properties = {
        "knownObj": PropertyInfo(
            name="knownObj",
            iri="http://ex/knownObj",
            is_object_property=True,
            is_datatype_property=False,
            domains=[],
            ranges=[TypeInfo(name="X", is_datatype=False)],
            labels=[],
            comments=[],
            is_defined_by="http://ex",
        ),
        "knownDt": PropertyInfo(
            name="knownDt",
            iri="http://ex/knownDt",
            is_object_property=False,
            is_datatype_property=True,
            domains=[],
            ranges=[TypeInfo(name="int", is_datatype=True)],
            labels=[],
            comments=[],
            is_defined_by="http://ex",
        ),
    }

    with pytest.raises(ConversionError) as ei:
        _ensure_known_props(
            cls_name="SomeClass",
            obj_props=["knownObj", "missingObj"],
            dt_props=["missingDt", "knownDt"],
            properties=properties,
        )

    msg = str(ei.value)
    assert "Class 'SomeClass' references" in msg
    assert "unknown object properties: ['missingObj']" in msg
    assert "unknown datatype properties: ['missingDt']" in msg


def test_ensure_known_props_passes_when_all_referenced_properties_exist():
    properties = {
        "p1": PropertyInfo(
            name="p1",
            iri="http://ex/p1",
            is_object_property=True,
            is_datatype_property=False,
            domains=[],
            ranges=[TypeInfo(name="X", is_datatype=False)],
            labels=[],
            comments=[],
            is_defined_by="http://ex",
        ),
        "p2": PropertyInfo(
            name="p2",
            iri="http://ex/p2",
            is_object_property=False,
            is_datatype_property=True,
            domains=[],
            ranges=[TypeInfo(name="str", is_datatype=True)],
            labels=[],
            comments=[],
            is_defined_by="http://ex",
        ),
    }

    # Should not raise
    _ensure_known_props(
        cls_name="C",
        obj_props=["p1"],
        dt_props=["p2"],
        properties=properties,
    )


# --------------------------------- Tests: _process_class_property_usage_restrictions -------------------------------


def test_process_restrictions_raises_when_class_missing():
    schema = _FakeSchema(classes=[_FakeClass(name="A")])
    properties = {}
    with pytest.raises(ConversionError) as ei:
        _process_class_property_usage_restrictions("Missing", schema, properties)
    assert "Class 'Missing' not found in schema" in str(ei.value)


def test_process_restrictions_happy_path_domains_range_override_cardinality_and_unknown_prop():
    """
    Covers:
      - domain added for properties in usage
      - range_override list -> allValuesFrom is a list
      - cardinality facets -> separate RestrictionNode
      - used-but-unrestricted property gets domain set after the loop
      - unknown property in usage: restriction emitted, no domain added
      - no duplicate domains if already present
    """
    # properties: domains are simple lists; values don't matter beyond having 'domains'
    properties = {
        "hasPart": SimpleNamespace(domains=[]),
        "age": SimpleNamespace(
            domains=["Thing"]
        ),  # already has 'C' -> ensure not duplicated later
        "unrestricted": SimpleNamespace(domains=[]),
    }

    cls = _FakeClass(
        name="C",
        object_properties=["hasPart", "unrestricted"],
        datatype_properties=["age"],  # used but not restricted
        property_usage_restrictions=[
            _FakePropertyUsageRestriction(
                property_name="hasPart",
                range_override=["Component", "Piece"],
                min_cardinality=1,
            ),
            _FakePropertyUsageRestriction(property_name="age", exact_cardinality=1),
            _FakePropertyUsageRestriction(
                property_name="unknownProp", range_override="X"
            ),  # not in properties
        ],
    )
    schema = _FakeSchema(classes=[cls])

    restrictions = _process_class_property_usage_restrictions("C", schema, properties)

    # Domains:
    assert "C" in properties["hasPart"].domains  # from usage loop
    assert "C" in properties["unrestricted"].domains  # from "no restrictions" tail loop
    # 'age' already had a domain "Thing"; ensure adding "C" happens because it wasn't present
    assert "C" in properties["age"].domains

    # Restrictions produced:
    # 1) hasPart: range override (list)  2) hasPart: cardinality(min=1)
    # 3) age: exact_cardinality=1        4) unknownProp: range override (scalar)
    assert len(restrictions) == 4

    # Helper to find by property
    def by_prop(p):
        return [r for r in restrictions if r.on_property == p]

    r_hasPart = by_prop("hasPart")
    r_age = by_prop("age")
    r_unknown = by_prop("unknownProp")

    # hasPart: one with list range override, one with min_cardinality
    assert any(
        getattr(r, "all_values_from", None) == ["Component", "Piece"] for r in r_hasPart
    )
    assert any(getattr(r, "min_cardinality", None) == 1 for r in r_hasPart)

    # age: exact_cardinality only
    assert len(r_age) == 1 and getattr(r_age[0], "exact_cardinality", None) == 1

    # unknownProp: scalar override
    assert len(r_unknown) == 1 and getattr(r_unknown[0], "all_values_from", None) == "X"


def test_process_restrictions_range_override_single_item_becomes_scalar():
    properties = {"p": SimpleNamespace(domains=[])}
    cls = _FakeClass(
        name="A",
        object_properties=["p"],
        property_usage_restrictions=[
            _FakePropertyUsageRestriction(property_name="p", range_override=["Y"])
        ],
    )
    schema = _FakeSchema(classes=[cls])

    restrictions = _process_class_property_usage_restrictions("A", schema, properties)
    assert len(restrictions) == 1
    assert restrictions[0].on_property == "p"
    # Single-item list -> scalar according to implementation
    assert getattr(restrictions[0], "all_values_from", None) == "Y"
    # Domain added for 'p'
    assert "A" in properties["p"].domains


def test_process_restrictions_no_usage_entries_still_sets_domains_for_used_props():
    properties = {"p": SimpleNamespace(domains=[]), "q": SimpleNamespace(domains=["A"])}
    cls = _FakeClass(
        name="A", object_properties=["p", "q"], datatype_properties=["p"]
    )  # 'p' appears twice -> set only once
    schema = _FakeSchema(classes=[cls])

    restrictions = _process_class_property_usage_restrictions("A", schema, properties)
    assert restrictions == []  # no usage entries -> no restrictions
    assert "A" in properties["p"].domains
    # 'q' domain already had "A" -> should not duplicate
    assert properties["q"].domains.count("A") == 1


def test_process_restrictions_usage_for_prop_not_in_properties_does_not_crash_and_no_domain_added():
    properties = {}  # empty
    cls = _FakeClass(
        name="A",
        object_properties=[],
        datatype_properties=[],
        property_usage_restrictions=[
            _FakePropertyUsageRestriction(property_name="missing", range_override="Z")
        ],
    )
    schema = _FakeSchema(classes=[cls])

    restrictions = _process_class_property_usage_restrictions("A", schema, properties)
    assert len(restrictions) == 1
    assert restrictions[0].on_property == "missing"
    # And still no domains dictionary entries were created
    assert properties == {}


# --------------------------------- Tests: _sort_patch_classes_by_inheritance ---------------------------------


def test_sort_patch_classes_empty_list_returns_empty():
    result = _sort_patch_classes_by_inheritance([], _ns_classes_dict([]))
    assert result == []


def test_sort_patch_classes_simple_chain_out_of_order():
    # C -> B -> A
    A = _FakeClass(name="A", superclasses=[])
    B = _FakeClass(name="B", superclasses=["A"])
    C = _FakeClass(name="C", superclasses=["B"])
    existing = _ns_classes_dict([])

    sorted_list = _sort_patch_classes_by_inheritance([C, A, B], existing)
    assert [c.name for c in sorted_list] == ["A", "B", "C"]


def test_sort_patch_classes_external_parent_ok_when_present_in_existing_metamodel():
    Ext = "ExternalBase"
    D = _FakeClass(name="D", superclasses=[Ext])
    existing = _ns_classes_dict([Ext])

    sorted_list = _sort_patch_classes_by_inheritance([D], existing)
    assert [c.name for c in sorted_list] == ["D"]


def test_sort_patch_classes_raises_when_external_parent_missing():
    D = _FakeClass(name="D", superclasses=["ExternalBase"])
    existing = _ns_classes_dict([])

    with pytest.raises(ConversionError) as ei:
        _sort_patch_classes_by_inheritance([D], existing)
    assert "inherits from unknown class 'ExternalBase'" in str(ei.value)


def test_sort_patch_classes_detects_cycle():
    A = _FakeClass(name="A", superclasses=["B"])
    B = _FakeClass(name="B", superclasses=["A"])
    existing = _ns_classes_dict([])

    with pytest.raises(ConversionError) as ei:
        _sort_patch_classes_by_inheritance([A, B], existing)
    assert "Circular inheritance detected among classes" in str(ei.value)


def test_sort_patch_classes_diamond_shape_ordering():
    #   A
    #  / \
    # B   C
    #  \ /
    #   D
    A = _FakeClass(name="A", superclasses=[])
    B = _FakeClass(name="B", superclasses=["A"])
    C = _FakeClass(name="C", superclasses=["A"])
    D = _FakeClass(name="D", superclasses=["B", "C"])
    existing = _ns_classes_dict([])

    sorted_list = _sort_patch_classes_by_inheritance([D, C, B, A], existing)
    names = [c.name for c in sorted_list]

    # A must be first, D must be last
    assert names[0] == "A" and names[-1] == "D"
    # Middle two are B and C in any order
    assert set(names[1:3]) == {"B", "C"}


# ==========================================================
# ==================== Main Conversion =====================
# ==========================================================


def test_ontology_metadata_and_property_and_class_conversion_happy_path():
    # Define properties
    op = ObjectPropertyDefinition(
        name="hasPart",
        range="Component",
        is_transitive=False,
        label="Has part",
        comment="Relates product to its component",
    )
    dp = DatatypePropertyDefinition(
        name="age",
        datatype_range="int",
        numeric_facets=NumericFacets(minInclusive=0, maxExclusive=200),
    )

    # Define classes with usage restrictions
    product = ClassDefinition(
        name="Product",
        superclasses=[],
        object_properties=["hasPart"],
        datatype_properties=["age"],
        property_usage_restrictions=[
            PropertyUsageRestriction(
                property_name="hasPart",
                range_override="Component",  # single item -> scalar in restriction
                min_cardinality=1,
            ),
            PropertyUsageRestriction(
                property_name="age",
                exact_cardinality=1,
            ),
        ],
        label="Product",
        comment="A sellable thing.",
    )
    component = ClassDefinition(
        name="Component",
        object_properties=[],
        datatype_properties=[],
    )

    schema = OntologySchema(
        name="Demo",
        comment="Top-level ontology",
        classes=[product, component],
        object_properties=[op],
        datatype_properties=[dp],
    )

    mm: Metamodel = ontology_schema_to_metamodel(schema)

    # Ontology metadata
    iri = "https://akg/Demo"
    assert iri in mm.ontologies
    ont = mm.ontologies[iri]
    assert ont.python_name == "Demo"
    assert ont.namespace == "Demo"
    assert ont.namespace_iri == iri
    assert ont.base_url == "https://akg/"
    assert ont.comments == ["Top-level ontology"]

    # Properties created with proper IRIs and flags
    assert set(mm.properties.keys()) == {"hasPart", "age"}
    has_part = mm.properties["hasPart"]
    age = mm.properties["age"]

    assert has_part.iri == f"{iri}/hasPart"
    assert has_part.is_object_property is True
    assert has_part.is_datatype_property is False
    assert [t.name for t in has_part.ranges] == ["Component"]
    assert has_part.is_defined_by == iri

    assert age.iri == f"{iri}/age"
    assert age.is_object_property is False
    assert age.is_datatype_property is True
    assert [t.name for t in age.ranges] == ["int"]
    assert age.is_defined_by == iri

    # Domains should include the class using them (from usage & tail domain logic)
    assert "Product" in has_part.domains
    assert "Product" in age.domains

    # Classes created
    assert set(mm.classes.keys()) == {"Product", "Component"}
    prod_cls = mm.classes["Product"]
    comp_cls = mm.classes["Component"]

    assert prod_cls.iri == f"{iri}/Product"
    assert comp_cls.iri == f"{iri}/Component"
    assert prod_cls.properties == ["hasPart", "age"]
    assert prod_cls.labels == ["Product"]
    assert prod_cls.comments == ["A sellable thing."]

    # Restrictions attached to class: hasPart(allValuesFrom="Component" + min_cardinality=1), age(exact=1)
    r_by_prop = {}
    for r in prod_cls.restrictions:
        r_by_prop.setdefault(r.on_property, []).append(r)

    assert "hasPart" in r_by_prop and "age" in r_by_prop
    assert any(
        getattr(r, "all_values_from", None) == "Component" for r in r_by_prop["hasPart"]
    )
    assert any(getattr(r, "min_cardinality", None) == 1 for r in r_by_prop["hasPart"])
    assert len(r_by_prop["age"]) == 1
    assert getattr(r_by_prop["age"][0], "exact_cardinality", None) == 1


def test_unknown_property_reference_raises():
    # OntologySchema itself enforces that classes only use declared properties.
    # So the failure should occur at schema construction time, not during conversion.

    bad_cls = ClassDefinition(
        name="X",
        object_properties=["missingObj"],  # not declared below
        datatype_properties=[],
        property_usage_restrictions=[],
    )
    # No object_properties declared -> schema validation should fail
    with pytest.raises(ValidationError) as e:
        _ = OntologySchema(
            name="Demo",
            classes=[bad_cls],
            object_properties=[],  # intentionally missing 'missingObj'
            datatype_properties=[],
        )
    assert "uses undefined object property 'missingObj'" in str(e.value)


def test_unrestricted_property_still_sets_domain():
    # Declare the range class 'Y' to satisfy OntologySchema validation.
    op = ObjectPropertyDefinition(name="freeProp", range="Y")
    cls_A = ClassDefinition(
        name="A",
        object_properties=["freeProp"],  # used, but no usage restrictions
        datatype_properties=[],
        property_usage_restrictions=[],
    )
    cls_Y = ClassDefinition(name="Y", object_properties=[], datatype_properties=[])

    schema = OntologySchema(
        name="Onto",
        classes=[cls_A, cls_Y],
        object_properties=[op],
        datatype_properties=[],
    )
    mm = ontology_schema_to_metamodel(schema)
    assert "A" in mm.properties["freeProp"].domains
    # No restrictions attached to class A
    assert mm.classes["A"].restrictions == []


def test_range_override_list_remains_list_in_restriction():
    # Declare all range classes to satisfy schema validation, and make the override a strict subset.
    op = ObjectPropertyDefinition(
        name="rel", range=["B", "C", "D"]
    )  # declared union (3)
    cls_A = ClassDefinition(
        name="A",
        object_properties=["rel"],
        property_usage_restrictions=[
            # strict subset of declared range -> validator keeps it
            PropertyUsageRestriction(property_name="rel", range_override=["B", "C"])
        ],
    )
    cls_B = ClassDefinition(name="B")
    cls_C = ClassDefinition(name="C")
    cls_D = ClassDefinition(name="D")

    schema = OntologySchema(
        name="Onto",
        classes=[cls_A, cls_B, cls_C, cls_D],
        object_properties=[op],
        datatype_properties=[],
    )
    mm = ontology_schema_to_metamodel(schema)
    rs = mm.classes["A"].restrictions
    assert len(rs) == 1
    assert rs[0].on_property == "rel"
    # The override was a list of two values; ensure it remains a list in the RestrictionNode
    assert getattr(rs[0], "all_values_from", None) == ["B", "C"]


def test_schema_comment_none_yields_empty_ontology_comments():
    # Provide a minimal valid schema (at least one class) to satisfy validators.
    schema = OntologySchema(
        name="NoComment",
        classes=[ClassDefinition(name="Stub")],
        object_properties=[],
        datatype_properties=[],
        comment=None,
    )
    mm = ontology_schema_to_metamodel(schema)
    ont = mm.ontologies["https://akg/NoComment"]
    assert ont.comments == []


def test_datatype_property_union_no_restriction_in_ranges():
    dp = DatatypePropertyDefinition(name="value", datatype_range=["int", "bool"])
    c = ClassDefinition(name="C", datatype_properties=["value"])
    schema = OntologySchema(
        name="Onto",
        classes=[c],
        object_properties=[],
        datatype_properties=[dp],
    )
    mm = ontology_schema_to_metamodel(schema)
    rngs = mm.properties["value"].ranges
    assert [t.name for t in rngs] == ["int", "bool"]
    assert all(getattr(t, "datatype_restriction", None) is None for t in rngs)


def test_raises_if_ontology_namespace_missing():
    mm = _base_metamodel()
    p = _patch()
    with pytest.raises(ConversionError) as ei:
        apply_ontology_patch(mm, p, "https://akg/NotBase")
    assert "does not contain the relevant ontology" in str(ei.value)


def test_add_new_object_property_success():
    mm = _base_metamodel()
    op = ObjectPropertyDefinition(name="supervises", range="Existing")
    p = _patch(add_obj=[op])
    out = apply_ontology_patch(mm, p, BASE_IRI)
    assert "supervises" in out.properties
    prop = out.properties["supervises"]
    assert prop.is_object_property and not prop.is_datatype_property
    assert [t.name for t in prop.ranges] == ["Existing"]
    assert prop.is_defined_by == BASE_IRI


def test_add_new_object_property_duplicate_name_error():
    mm = _base_metamodel()
    # "knows" already exists
    op = ObjectPropertyDefinition(name="knows", range="Existing")
    p = _patch(add_obj=[op])
    with pytest.raises(ConversionError) as ei:
        apply_ontology_patch(mm, p, BASE_IRI)
    assert "Property 'knows' already exists" in str(ei.value)


def test_add_new_datatype_property_success_and_duplicate_error():
    mm = _base_metamodel()
    dp = DatatypePropertyDefinition(name="score", datatype_range="float")
    p = _patch(add_dt=[dp])
    out = apply_ontology_patch(mm, p, BASE_IRI)
    assert "score" in out.properties
    assert out.properties["score"].is_datatype_property

    # Duplicate attempt
    p2 = _patch(add_dt=[dp])
    with pytest.raises(ConversionError) as ei:
        apply_ontology_patch(out, p2, BASE_IRI)
    assert "Property 'score' already exists" in str(ei.value)


def test_add_classes_sorted_with_existing_and_inside_patch_parents():
    mm = _base_metamodel()
    # Add new object property used by child to ensure known props
    interacts = ObjectPropertyDefinition(name="interactsWith", range="Existing")
    # Two new classes: BaseChild (inherits from Existing), Mid (inherits from BaseChild)
    # Provide properties usage + labels/comments to verify set
    BaseChild = ClassDefinition(
        name="BaseChild",
        superclasses=["Existing"],
        object_properties=["interactsWith"],
        datatype_properties=[],
        property_usage_restrictions=[
            PropertyUsageRestriction(property_name="interactsWith", min_cardinality=1)
        ],
        label="BC",
        comment="child of Existing",
    )
    Mid = ClassDefinition(
        name="Mid",
        superclasses=["BaseChild"],
        object_properties=[],
        datatype_properties=["age"],  # 'age' exists in base
        property_usage_restrictions=[
            PropertyUsageRestriction(property_name="age", exact_cardinality=1)
        ],
        label="M",
        comment="child of BaseChild",
    )

    p = _patch(
        add_obj=[interacts], add_classes=[Mid, BaseChild]
    )  # out of order on purpose
    out = apply_ontology_patch(mm, p, BASE_IRI)

    # Classes exist and were sorted (BaseChild must be processed before Mid)
    assert "BaseChild" in out.classes and "Mid" in out.classes
    bc = out.classes["BaseChild"]
    md = out.classes["Mid"]

    # Labels/comments carried
    assert bc.labels == ["BC"] and bc.comments == ["child of Existing"]
    assert md.labels == ["M"] and md.comments == ["child of BaseChild"]

    # Domains were set by usage and "tail" pass
    assert "BaseChild" in out.properties["interactsWith"].domains
    assert "Mid" in out.properties["age"].domains

    # Restrictions attached appropriately
    r_bc = {r.on_property: r for r in bc.restrictions}
    r_md = {r.on_property: r for r in md.restrictions}
    assert r_bc["interactsWith"].min_cardinality == 1
    assert r_md["age"].exact_cardinality == 1


def test_add_class_inherits_unknown_parent_error():
    mm = _base_metamodel()
    # No such parent in base, and not added in patch
    New = ClassDefinition(
        name="New", superclasses=["Ghost"], object_properties=[], datatype_properties=[]
    )
    p = _patch(add_classes=[New])
    with pytest.raises(ConversionError) as ei:
        apply_ontology_patch(mm, p, BASE_IRI)
    assert "inherits from unknown class 'Ghost'" in str(ei.value)


def test_add_class_uses_unknown_object_property_error():
    mm = _base_metamodel()
    C = ClassDefinition(
        name="C", object_properties=["missingObj"], datatype_properties=[]
    )
    p = _patch(add_classes=[C])
    with pytest.raises(ConversionError) as ei:
        apply_ontology_patch(mm, p, BASE_IRI)
    msg = str(ei.value)
    assert (
        "uses unknown object property 'missingObj'" in msg
        or "references unknown object properties: ['missingObj']" in msg
    )


def test_add_class_uses_unknown_datatype_property_error():
    mm = _base_metamodel()
    C = ClassDefinition(
        name="C", object_properties=[], datatype_properties=["missingDt"]
    )
    p = _patch(add_classes=[C])
    with pytest.raises(ConversionError) as ei:
        apply_ontology_patch(mm, p, BASE_IRI)
    msg = str(ei.value)
    assert (
        "uses unknown datatype property 'missingDt'" in msg
        or "references unknown datatype properties: ['missingDt']" in msg
    )


def test_add_class_restriction_for_undeclared_property_error():
    # ClassDefinition schema itself forbids adding a restriction for a property the class didn't declare.
    try:
        from pydantic_core import ValidationError as PydanticValidationError
    except Exception:  # pragma: no cover
        from pydantic import ValidationError as PydanticValidationError

    # Property 'p' is referenced in a restriction but not listed in object/datatype properties -> schema error on construct
    with pytest.raises(PydanticValidationError) as ei:
        _ = ClassDefinition(
            name="C",
            object_properties=[],
            datatype_properties=[],
            property_usage_restrictions=[
                PropertyUsageRestriction(property_name="p", min_cardinality=1)
            ],
        )
    assert "doesn't list it in object_properties or datatype_properties" in str(
        ei.value
    )


def test_add_class_restrictions_domains_and_scalar_vs_list_range_override():
    mm = _base_metamodel()
    op = ObjectPropertyDefinition(name="p", range="Existing")
    dp = DatatypePropertyDefinition(name="q", datatype_range="int")
    C = ClassDefinition(
        name="C",
        object_properties=["p"],
        datatype_properties=["q"],
        property_usage_restrictions=[
            PropertyUsageRestriction(
                property_name="p", range_override=["Existing", "Y"], min_cardinality=1
            ),
            PropertyUsageRestriction(
                property_name="q", range_override="int", max_cardinality=5
            ),
        ],
    )
    # NOTE: helper takes `add_dt`, not `add_datatype_properties`
    pch = _patch(add_obj=[op], add_dt=[dp], add_classes=[C])
    out = apply_ontology_patch(mm, pch, BASE_IRI)
    cinfo = out.classes["C"]

    # Domains set for both properties
    assert "C" in out.properties["p"].domains
    assert "C" in out.properties["q"].domains

    # Collect all restrictions per property (there will be two per prop)
    p_restrs = [r for r in cinfo.restrictions if r.on_property == "p"]
    q_restrs = [r for r in cinfo.restrictions if r.on_property == "q"]

    # For p: one list-typed all_values_from and one min_cardinality
    assert any(
        getattr(r, "all_values_from", None) == ["Existing", "Y"] for r in p_restrs
    )
    assert any(getattr(r, "min_cardinality", None) == 1 for r in p_restrs)

    # For q: one scalar all_values_from and one max_cardinality
    assert any(getattr(r, "all_values_from", None) == "int" for r in q_restrs)
    assert any(getattr(r, "max_cardinality", None) == 5 for r in q_restrs)


def test_extend_non_existent_class_error():
    mm = _base_metamodel()
    ext = ClassExtension(class_name="Nope", add_object_properties=[])
    p = _patch(extend_classes=[ext])
    with pytest.raises(ConversionError) as ei:
        apply_ontology_patch(mm, p, BASE_IRI)
    assert "Cannot extend non-existent class 'Nope'" in str(ei.value)


def test_extend_add_object_property_success_and_domain_update_and_duplicate_error():
    mm = _base_metamodel()
    # Add a new object property to the metamodel first via patch
    op = ObjectPropertyDefinition(name="reportsTo", range="Existing")
    p1 = _patch(add_obj=[op])
    mm = apply_ontology_patch(mm, p1, BASE_IRI)

    # Now extend Existing to add 'reportsTo'
    ext = ClassExtension(
        class_name="Existing",
        add_object_properties=["reportsTo"],
        add_datatype_properties=[],
        add_labels=["friendly"],
        add_comments=["now has manager"],
        property_usage_restrictions=[],
    )
    p2 = _patch(extend_classes=[ext])
    out = apply_ontology_patch(mm, p2, BASE_IRI)

    cls = out.classes["Existing"]
    assert "reportsTo" in cls.properties
    assert "friendly" in cls.labels and "now has manager" in cls.comments
    # Domain of new property updated
    assert "Existing" in out.properties["reportsTo"].domains

    # Try to add it again -> duplicate error
    with pytest.raises(ConversionError) as ei:
        apply_ontology_patch(out, p2, BASE_IRI)
    assert "already has property 'reportsTo'" in str(ei.value)


def test_extend_add_datatype_property_success_and_wrong_type_error():
    mm = _base_metamodel()
    # Add a new datatype property
    dp = DatatypePropertyDefinition(name="height", datatype_range="float")
    mm = apply_ontology_patch(mm, _patch(add_dt=[dp]), BASE_IRI)

    # Extend Existing to add datatype property
    ext_ok = ClassExtension(class_name="Existing", add_datatype_properties=["height"])
    out = apply_ontology_patch(mm, _patch(extend_classes=[ext_ok]), BASE_IRI)
    assert "height" in out.classes["Existing"].properties
    assert "Existing" in out.properties["height"].domains

    # Wrong-type error: try adding datatype prop via add_object_properties
    ext_bad = ClassExtension(class_name="Existing", add_object_properties=["height"])
    with pytest.raises(ConversionError) as ei:
        apply_ontology_patch(out, _patch(extend_classes=[ext_bad]), BASE_IRI)
    assert "is not an object property" in str(ei.value)


def test_extend_add_object_property_wrong_type_error():
    mm = _base_metamodel()
    # 'age' is a datatype property in base; try adding it as object prop
    ext = ClassExtension(class_name="Existing", add_object_properties=["age"])
    with pytest.raises(ConversionError) as ei:
        apply_ontology_patch(mm, _patch(extend_classes=[ext]), BASE_IRI)
    assert "is not an object property" in str(ei.value)


def test_extend_restriction_unknown_property_and_not_in_added_lists_errors():
    # First case: completely unknown property in restriction -> schema rejects at construction
    with pytest.raises(ValidationError) as ei:
        _ = ClassExtension(
            class_name="Existing",
            add_object_properties=[],
            add_datatype_properties=[],
            property_usage_restrictions=[
                PropertyUsageRestriction(property_name="missing", min_cardinality=1)
            ],
        )
    assert "Restriction for 'missing' but this property is not being added" in str(
        ei.value
    )

    # Second case: known property in metamodel, but NOT listed in this extend block's add_* -> also schema-level error
    mm2 = apply_ontology_patch(
        _base_metamodel(),
        _patch(add_obj=[ObjectPropertyDefinition(name="p", range="Existing")]),
        BASE_IRI,
    )

    with pytest.raises(ValidationError) as ei2:
        _ = ClassExtension(
            class_name="Existing",
            add_object_properties=[],  # 'p' is not being added in this block
            add_datatype_properties=[],
            property_usage_restrictions=[
                PropertyUsageRestriction(property_name="p", exact_cardinality=1)
            ],
        )

    msg2 = str(ei2.value)
    # Be resilient to exact phrasing across versions
    assert (
        "not being added" in msg2
        or "only properties added in this extend block may be restricted" in msg2
    )


def test_extend_restrictions_success_scalar_and_list_with_cardinalities():
    mm = _base_metamodel()
    # Add an object property and extend Existing adding it + restrictions
    op = ObjectPropertyDefinition(name="manages", range=["Existing", "Y"])
    mm2 = apply_ontology_patch(mm, _patch(add_obj=[op]), BASE_IRI)

    ext = ClassExtension(
        class_name="Existing",
        add_object_properties=["manages"],
        property_usage_restrictions=[
            PropertyUsageRestriction(
                property_name="manages", range_override="Existing"
            ),
            PropertyUsageRestriction(
                property_name="manages", min_cardinality=1, max_cardinality=5
            ),
        ],
    )
    out = apply_ontology_patch(mm2, _patch(extend_classes=[ext]), BASE_IRI)

    cls = out.classes["Existing"]
    # Should have two restrictions appended
    ms = [r for r in cls.restrictions if r.on_property == "manages"]
    assert len(ms) == 2
    # One is scalar allValuesFrom, one is cardinality range
    assert any(getattr(r, "all_values_from", None) == "Existing" for r in ms)
    assert any(
        getattr(r, "min_cardinality", None) == 1
        and getattr(r, "max_cardinality", None) == 5
        for r in ms
    )


def test_instances_preserved_in_return_metamodel():
    mm = _base_metamodel()
    op = ObjectPropertyDefinition(name="p", range="Existing")
    out = apply_ontology_patch(mm, _patch(add_obj=[op]), BASE_IRI)

    # The dict is preserved and still contains a valid InstanceInfo (not a raw string)
    assert "keep" in out.instances
    inst = out.instances["keep"]
    assert inst.name == "keep"
    assert inst.iri == f"{BASE_IRI}#keep"
    assert inst.types == ["Existing"]


def test_missing_ontology_returns_none_and_error():
    mm = _base_metamodel()
    p = _patch()
    out, errors, warnings = apply_ontology_patch_with_validation(
        mm, p, "https://akg/NotBase"
    )
    assert out is None
    assert any("does not contain the relevant ontology" in e for e in errors)
    assert warnings == []


def test_add_properties_success_duplicate_and_convert_failures(monkeypatch):
    mm = _base_metamodel()
    # Force converter failures for named props
    def boom_obj(prop, iri):
        if prop.name == "badObj":
            raise ValueError("boomO")
        return (
            _convert_object_property.__wrapped__(prop, iri)
            if hasattr(_convert_object_property, "__wrapped__")
            else _convert_object_property(prop, iri)
        )

    def boom_dt(prop, iri):
        if prop.name == "badDt":
            raise ValueError("boomD")
        return (
            _convert_datatype_property.__wrapped__(prop, iri)
            if hasattr(_convert_datatype_property, "__wrapped__")
            else _convert_datatype_property(prop, iri)
        )

    monkeypatch.setattr(conv, "_convert_object_property", boom_obj)
    monkeypatch.setattr(conv, "_convert_datatype_property", boom_dt)

    p = _patch(
        add_obj=[
            ObjectPropertyDefinition(name="newObj", range="Existing"),
            ObjectPropertyDefinition(name="knows", range="Existing"),  # duplicate
            ObjectPropertyDefinition(name="badObj", range="Existing"),  # will fail
        ],
        add_dt=[
            DatatypePropertyDefinition(name="newDt", datatype_range="float"),
            DatatypePropertyDefinition(name="age", datatype_range="int"),  # duplicate
            DatatypePropertyDefinition(name="badDt", datatype_range="int"),  # will fail
        ],
    )
    out, errors, warnings = apply_ontology_patch_with_validation(mm, p, BASE_IRI)
    assert out is None
    # Duplicate errors
    assert any("Property 'knows' already exists" in e for e in errors)
    assert any("Property 'age' already exists" in e for e in errors)
    # Conversion failure errors
    assert any("Failed to convert object property 'badObj': boomO" in e for e in errors)
    assert any(
        "Failed to convert datatype property 'badDt': boomD" in e for e in errors
    )
    # No warnings in this step
    assert warnings == []


def test_successful_patch_with_warnings_and_instances_preserved(monkeypatch):
    mm = _base_metamodel()

    # Avoid sort-time error for unknown parent; we want to test the warning path instead.
    monkeypatch.setattr(
        conv, "_sort_patch_classes_by_inheritance", lambda classes, existing: classes
    )

    # 1) First patch: add prop 'p' and class 'New' with unknown superclass -> WARNING (not error)
    patch1 = _patch(
        add_obj=[ObjectPropertyDefinition(name="p", range="Existing")],
        add_classes=[
            ClassDefinition(
                name="New",
                superclasses=["Ghost"],  # unknown -> should yield a warning
                object_properties=["p"],
                datatype_properties=[],
                label="N",
                comment="new class",
            )
        ],
    )
    out1, errors1, warnings1 = conv.apply_ontology_patch_with_validation(
        mm, patch1, BASE_IRI
    )
    assert errors1 == []
    assert out1 is not None
    assert any("inherits from unknown class 'Ghost'" in w for w in warnings1)

    # 2) Second patch: extend 'New' and try to add 'p' again -> duplicate WARNING
    patch2 = _patch(
        extend_classes=[ClassExtension(class_name="New", add_object_properties=["p"])]
    )
    out2, errors2, warnings2 = conv.apply_ontology_patch_with_validation(
        out1, patch2, BASE_IRI
    )
    assert errors2 == []
    assert out2 is not None
    assert any("already has property 'p'" in w for w in warnings2)

    # Instances preserved
    assert "keep" in out2.instances and out2.instances["keep"].types == ["Existing"]

    # Sanity: artifacts exist
    assert "New" in out2.classes
    assert "p" in out2.properties


def test_add_classes_with_unknown_props_causes_errors_and_none_return():
    mm = _base_metamodel()
    p = _patch(
        add_classes=[
            ClassDefinition(
                name="C1",
                object_properties=["missingObj"],
                datatype_properties=["missingDt"],
            )
        ]
    )
    out, errors, warnings = apply_ontology_patch_with_validation(mm, p, BASE_IRI)
    assert out is None
    assert any("uses unknown object property 'missingObj'" in e for e in errors)
    assert any("uses unknown datatype property 'missingDt'" in e for e in errors)


def test_sort_classes_failure_adds_error_and_falls_back(monkeypatch):
    mm = _base_metamodel()
    # ensure properties referenced exist to avoid additional errors
    p = _patch(
        add_obj=[ObjectPropertyDefinition(name="p", range="Existing")],
        add_classes=[
            ClassDefinition(name="C", object_properties=["p"], datatype_properties=[])
        ],
    )

    def boom_sort(*args, **kwargs):
        raise RuntimeError("cycle")

    monkeypatch.setattr(conv, "_sort_patch_classes_by_inheritance", boom_sort)
    out, errors, warnings = apply_ontology_patch_with_validation(mm, p, BASE_IRI)
    assert out is None
    assert any("Failed to sort classes by inheritance: cycle" in e for e in errors)


def test_add_class_duplicate_name_yields_error_and_none():
    mm = _base_metamodel()
    p = _patch(add_classes=[ClassDefinition(name="Existing")])  # already in base
    out, errors, warnings = apply_ontology_patch_with_validation(mm, p, BASE_IRI)
    assert out is None
    assert any("Class 'Existing' already exists in metamodel" in e for e in errors)


def test_extend_nonexistent_class_error():
    mm = _base_metamodel()
    p = _patch(extend_classes=[ClassExtension(class_name="Nope")])
    out, errors, warnings = apply_ontology_patch_with_validation(mm, p, BASE_IRI)
    assert out is None
    assert any("Cannot extend non-existent class 'Nope'" in e for e in errors)


def test_extend_add_object_property_unknown_wrong_type_and_success():
    mm = _base_metamodel()
    # Add a new object property 'reportsTo' we can successfully add
    p1 = _patch(add_obj=[ObjectPropertyDefinition(name="reportsTo", range="Existing")])
    out1, e1, w1 = apply_ontology_patch_with_validation(mm, p1, BASE_IRI)
    assert e1 == [] and out1 is not None
    mm2 = out1

    # Now extend 'Existing' with:
    # - unknown object prop 'unknown' -> error
    # - wrong type (add 'age' as object prop) -> error
    # - success adding 'reportsTo'
    ext = ClassExtension(
        class_name="Existing",
        add_object_properties=["unknown", "age", "reportsTo"],
    )
    out2, errors, warnings = apply_ontology_patch_with_validation(
        mm2, _patch(extend_classes=[ext]), BASE_IRI
    )
    assert out2 is None
    assert any(
        "Cannot add unknown object property 'unknown' to class 'Existing'" in e
        for e in errors
    )
    assert any("Property 'age' is not an object property" in e for e in errors)


def test_extend_add_datatype_property_wrong_type_and_success_and_duplicate_warning():
    mm = _base_metamodel()
    # Add dt prop 'height'
    out1, e1, _ = apply_ontology_patch_with_validation(
        mm,
        _patch(
            add_dt=[DatatypePropertyDefinition(name="height", datatype_range="float")]
        ),
        BASE_IRI,
    )
    assert e1 == [] and out1 is not None
    mm2 = out1

    # Extend Existing to add 'height'
    ext_ok = ClassExtension(class_name="Existing", add_datatype_properties=["height"])
    out2, e2, w2 = apply_ontology_patch_with_validation(
        mm2, _patch(extend_classes=[ext_ok]), BASE_IRI
    )
    assert e2 == [] and out2 is not None
    assert "height" in out2.classes["Existing"].properties
    assert "Existing" in out2.properties["height"].domains

    # Wrong-type: try adding 'knows' (object prop) as datatype
    ext_bad = ClassExtension(class_name="Existing", add_datatype_properties=["knows"])
    out3, e3, _ = apply_ontology_patch_with_validation(
        out2, _patch(extend_classes=[ext_bad]), BASE_IRI
    )
    assert out3 is None
    assert any("Property 'knows' is not a datatype property" in e for e in e3)

    # Duplicate add triggers warning
    ext_dup = ClassExtension(class_name="Existing", add_datatype_properties=["height"])
    out4, e4, w4 = apply_ontology_patch_with_validation(
        out2, _patch(extend_classes=[ext_dup]), BASE_IRI
    )
    assert e4 == [] and out4 is not None
    assert any("already has property 'height'" in w for w in w4)


def test_class_restrictions_build_and_domains_tail_logic_and_warning_for_undeclared():
    mm = _base_metamodel()
    # Add object prop 'p' and datatype prop 'score'
    out1, e1, _ = conv.apply_ontology_patch_with_validation(
        mm,
        _patch(
            add_obj=[ObjectPropertyDefinition(name="p", range="Existing")],
            add_dt=[DatatypePropertyDefinition(name="score", datatype_range="float")],
        ),
        BASE_IRI,
    )
    assert e1 == [] and out1 is not None

    # Valid class: declares both properties it will restrict
    cls = ClassDefinition(
        name="C",
        object_properties=["p"],
        datatype_properties=["score"],
        property_usage_restrictions=[
            PropertyUsageRestriction(
                property_name="p", range_override=["Existing", "Y"], min_cardinality=1
            ),
            PropertyUsageRestriction(property_name="score", exact_cardinality=1),
        ],
    )
    out2, e2, w2 = conv.apply_ontology_patch_with_validation(
        out1, _patch(add_classes=[cls]), BASE_IRI
    )
    assert e2 == [] and out2 is not None
    # No warnings expected (all restrictions target declared props)
    assert w2 == []

    cinfo = out2.classes["C"]

    # Domains set for used props (tail-logic runs)
    assert "C" in out2.properties["p"].domains
    assert "C" in out2.properties["score"].domains

    # Restrictions: list override + cardinality on 'p', exact on 'score'
    p_restrs = [r for r in cinfo.restrictions if r.on_property == "p"]
    assert any(
        getattr(r, "all_values_from", None) == ["Existing", "Y"] for r in p_restrs
    )
    assert any(getattr(r, "min_cardinality", None) == 1 for r in p_restrs)

    s_restrs = [r for r in cinfo.restrictions if r.on_property == "score"]
    assert any(getattr(r, "exact_cardinality", None) == 1 for r in s_restrs)


def test_extend_restrictions_unknown_property_error_and_not_added_warning_and_nodes_appended():
    mm = _base_metamodel()
    # Introduce a real object property 'm' first
    out1, e1, _ = conv.apply_ontology_patch_with_validation(
        mm,
        _patch(add_obj=[ObjectPropertyDefinition(name="m", range=["Existing", "Y"])]),
        BASE_IRI,
    )
    assert e1 == [] and out1 is not None

    # A) Unknown property: include in add_object_properties so schema builds,
    #    but it's not in metamodel.properties -> should error and return None.
    ext_err = ClassExtension(
        class_name="Existing",
        add_object_properties=["missing"],  # not in metamodel
        property_usage_restrictions=[
            PropertyUsageRestriction(property_name="missing", min_cardinality=1)
        ],
    )
    out2, e2, w2 = conv.apply_ontology_patch_with_validation(
        out1, _patch(extend_classes=[ext_err]), BASE_IRI
    )
    assert out2 is None
    # Depending on order, function may report unknown to add, or restriction unknown — accept either
    emsg = "\n".join(e2)
    assert (
        "Cannot add unknown object property 'missing' to class 'Existing'" in emsg
    ) or ("Restriction for unknown property 'missing' on class 'Existing'" in emsg)

    # B) Known property 'm' being added in this extension: nodes should append, no errors
    ext_ok = ClassExtension(
        class_name="Existing",
        add_object_properties=["m"],
        property_usage_restrictions=[
            PropertyUsageRestriction(property_name="m", range_override="Existing"),
            PropertyUsageRestriction(
                property_name="m", min_cardinality=1, max_cardinality=5
            ),
        ],
    )
    out3, e3, w3 = conv.apply_ontology_patch_with_validation(
        out1, _patch(extend_classes=[ext_ok]), BASE_IRI
    )
    assert e3 == [] and out3 is not None

    ms = [r for r in out3.classes["Existing"].restrictions if r.on_property == "m"]
    assert any(getattr(r, "all_values_from", None) == "Existing" for r in ms)
    assert any(
        getattr(r, "min_cardinality", None) == 1
        and getattr(r, "max_cardinality", None) == 5
        for r in ms
    )


def test_success_no_warnings_domains_tail_sets_for_unrestricted_props():
    mm = _base_metamodel()
    # Add object prop 'rel' and class that uses it without any usage entries
    p = _patch(
        add_obj=[ObjectPropertyDefinition(name="rel", range="Existing")],
        add_classes=[
            ClassDefinition(name="A", object_properties=["rel"], datatype_properties=[])
        ],
    )
    out, errors, warnings = apply_ontology_patch_with_validation(mm, p, BASE_IRI)
    assert errors == []
    assert warnings == []
    assert out is not None
    assert "A" in out.properties["rel"].domains


def test_validate_patch_happy_path_calls_postprocessor_with_patched_model(monkeypatch):
    """
    Ensures validate_ontology_patch passes the *patched* metamodel into the post-processor.
    If it mistakenly passes the base, our assertion inside the fake post-processor will fail.
    """
    mm = _base_metamodel()
    patch = _patch(
        add_obj=[ObjectPropertyDefinition(name="p", range="Existing")],
        add_classes=[
            ClassDefinition(
                name="New",
                object_properties=["p"],
                datatype_properties=[],
            )
        ],
    )

    seen = {"called": False}

    def postproc_assert_patched(m):
        # Must contain the newly added class
        assert "New" in m.classes
        # Must contain the new property
        assert "p" in m.properties
        seen["called"] = True
        return m  # return value doesn't matter

    _install_fake_postprocessor(monkeypatch, postproc_assert_patched)

    # Should not raise
    conv.validate_ontology_patch(mm, patch, BASE_IRI)
    assert seen["called"] is True


def test_validate_patch_propagates_apply_errors():
    """
    If apply_ontology_patch raises (e.g., unknown superclass), validate_ontology_patch
    should propagate that ConversionError (not wrap it).
    """
    mm = _base_metamodel()
    patch = _patch(
        add_classes=[
            ClassDefinition(
                name="Child",
                superclasses=["Ghost"],  # not in base
                object_properties=[],
                datatype_properties=[],
            )
        ]
    )

    with pytest.raises(conv.ConversionError) as ei:
        conv.validate_ontology_patch(mm, patch, BASE_IRI)

    assert "inherits from unknown class 'Ghost'" in str(ei.value)


def test_validate_patch_wraps_postprocessor_errors(monkeypatch):
    """
    Post-processor exceptions are wrapped as ConversionError("Patch validation failed: ...").
    """
    mm = _base_metamodel()
    patch = _patch(
        add_obj=[ObjectPropertyDefinition(name="p", range="Existing")],
        add_classes=[
            ClassDefinition(
                name="New",
                object_properties=["p"],
                datatype_properties=[],
            )
        ],
    )

    def postproc_boom(_m):
        raise RuntimeError("pp broke")

    _install_fake_postprocessor(monkeypatch, postproc_boom)

    with pytest.raises(conv.ConversionError) as ei:
        conv.validate_ontology_patch(mm, patch, BASE_IRI)

    msg = str(ei.value)
    assert msg.startswith("Patch validation failed:")
    assert "pp broke" in msg


def test_validate_patch_dynamic_import_per_call(monkeypatch):
    """
    Demonstrates that the function imports the post-processor at call time:
    - First call installs a failing post-processor -> raises wrapped error.
    - Second call installs a no-op post-processor -> succeeds.
    """
    mm = _base_metamodel()
    patch = _patch(
        add_obj=[ObjectPropertyDefinition(name="p", range="Existing")],
        add_classes=[
            ClassDefinition(name="New", object_properties=["p"], datatype_properties=[])
        ],
    )

    # First: failing post-processor
    _install_fake_postprocessor(
        monkeypatch, lambda m: (_ for _ in ()).throw(ValueError("first fail"))
    )
    with pytest.raises(conv.ConversionError) as ei1:
        conv.validate_ontology_patch(mm, patch, BASE_IRI)
    assert "first fail" in str(ei1.value)

    # Second: succeeding post-processor
    called = {"ok": False}

    def ok(m):
        called["ok"] = True
        return m

    _install_fake_postprocessor(monkeypatch, ok)
    conv.validate_ontology_patch(mm, patch, BASE_IRI)
    assert called["ok"] is True
