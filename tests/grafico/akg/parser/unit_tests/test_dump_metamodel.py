from datetime import date
from decimal import Decimal

from .conftest import make_basic_metamodel_with_ontologies, make_prop_info

import grafico.akg.parser.dump_metamodel_to_ogm_classes as dumper
from grafico.akg.parser.metamodel_post_processor import remove_unreferenced_ontologies
from grafico.akg.parser.metamodels import (
    ClassInfo,
    DatatypeFacet,
    DatatypeRestriction,
    InstanceInfo,
    Metamodel,
    OntologyInfo,
    PropertyInfo,
    RestrictionNode,
    TypeInfo,
)

# --- Tests for imports and docstrings ---


def test_generate_imports_empty():
    ctx = dumper.ConditionalImports()
    lines = dumper.generate_imports(ctx)
    assert lines[0] == "from __future__ import annotations"
    # only future import and blank
    assert lines == ["from __future__ import annotations", "", ""]


def test_generate_imports_contains_all_imports_without_order_dependency():
    ctx = dumper.ConditionalImports()
    ctx.typing_imports = ["Optional", "Union", "List"]
    ctx.pydantic_imports = ["Field", "validator"]
    ctx.ogm_imports = ["GraphBaseModel", "ObjectProperty"]
    lines = dumper.generate_imports(ctx)
    # find typing import line
    typing_line = next(l for l in lines if l.startswith("from typing import"))
    for name in ["Optional", "Union", "List"]:
        assert name in typing_line
    # pydantic import
    pyd_line = next(l for l in lines if l.startswith("from pydantic import"))
    assert "Field" in pyd_line and "validator" in pyd_line
    # ogm import
    ogm_line = next(l for l in lines if l.startswith("from grafico.akg.ogm import"))
    assert "GraphBaseModel" in ogm_line and "ObjectProperty" in ogm_line


# --- Tests for script docstring ---


def test_generate_script_docstring_and_ontologies_listed():
    m = Metamodel()
    ont = OntologyInfo(
        python_name="MyOnt",
        namespace="ex",
        namespace_iri="http://example/",
    )
    ont.title = "Example"
    ont.creators = ["A"]
    m.ontologies[ont.namespace_iri] = ont

    lines = dumper.generate_script_docstring(m, "input.ttl")
    print(lines)
    assert any("Generated from input file: input.ttl" in l for l in lines)
    assert any("- MyOnt: http://example/" in l for l in lines)
    assert any("Title: 'Example'" in l for l in lines)
    assert any("Creators: 'A'" in l for l in lines)


# --- Tests for metadata formatting ---


def test_format_extra_metadata_for_docstring_simple_and_custom_annotations():
    meta = {
        "foo": [1, 2],
        "bar": "x",
        "custom_annotations": [
            {"annotation": "ann1", "label": "L1", "values": ["v1"]},
        ],
    }
    out = dumper.format_extra_metadata_for_docstring(meta, indent=2)
    assert any(line.strip().startswith("foo: 1, 2") for line in out)
    assert any(line.strip().startswith("bar: x") for line in out)
    assert any("Custom Annotations:" in line for line in out)
    assert any("- annotation: 'ann1'" in line for line in out)
    assert any("annotation label: 'L1'" in line for line in out)
    assert any("value(s): 'v1'" in line for line in out)


# --- Tests for ontology generation ---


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


def test_generate_ontologies_no_ontologies():
    m = Metamodel()
    ctx = dumper.ConditionalImports()
    assert dumper.generate_ontologies(m, ctx) == []


def test_generate_ontologies_minimal_and_attributes():
    m = Metamodel()
    ont = OntologyInfo(
        python_name="OntA",
        namespace="nsA",
        namespace_iri="iriA",
        base_url="http://b",
        owl_version_info="v1",
    )
    ont.labels = ["lab"]
    ont.comments = ["com"]
    m.ontologies["iriA"] = ont
    ctx = dumper.ConditionalImports()
    lines = dumper.generate_ontologies(m, ctx)
    assert any("class OntA(BaseOntology):" in l for l in lines)
    assert any('base_url = "http://b"' in l for l in lines)
    assert any("owl_versionInfo = 'v1'" in l for l in lines)
    assert "BaseOntology" in ctx.ogm_imports


# --- Tests for datatype mapping & functional detection ---


def test_map_to_supported_datatypes_known_and_fallback():
    assert dumper._map_to_supported_datatypes("int") == "int"
    assert dumper._map_to_supported_datatypes("xsd:anyType") == "str"
    assert dumper._map_to_supported_datatypes("foo") == "str"


def test_is_property_functional_from_restrictions_and_flag():
    class Stub:
        is_functional = False

    r1 = RestrictionNode(on_property="p", exact_cardinality=1)
    assert dumper._is_property_functional(Stub, [r1])
    Stub2 = type("S2", (), {"is_functional": True})
    assert dumper._is_property_functional(Stub2, [])


# --- Tests for facet constraints ---


def test_add_facet_constraints_and_idempotence():
    cm = {}
    facets = [
        DatatypeFacet(facet="minInclusive", value=0),
        DatatypeFacet(facet="minExclusive", value=5),
    ]
    dumper._add_facet_constraints(facets, cm)
    assert cm["ge"] == 0
    assert cm["gt"] == 5


# --- Tests for value formatting & hasValue ---


def test_format_property_value_various_types():
    pi = make_prop_info(datatype=True)
    assert dumper._format_property_value(None, pi, None) is None
    assert dumper._format_property_value(Decimal("2.5"), pi, None) == "2.5"
    assert dumper._format_property_value(date(2021, 1, 1), pi, None) == repr(
        "2021-01-01"
    )
    assert dumper._format_property_value("foo", pi, None) == repr("foo")
    pi2 = make_prop_info(datatype=False)
    m = Metamodel()
    inst = InstanceInfo(name="i1", iri="i1", types=[], property_values={})
    m.instances["i1"] = inst
    assert dumper._format_property_value("i1", pi2, m) == "i1"


def test_get_has_value_default_datatype_and_object():
    pi = make_prop_info(datatype=True)
    r = RestrictionNode(on_property="p", has_value="bar")
    assert dumper._get_has_value_default([r], pi, None) == [repr("bar")]
    pi2 = make_prop_info(datatype=False)
    m = Metamodel()
    inst = InstanceInfo(name="i2", iri="i2", types=[], property_values={})
    m.instances["i2"] = inst
    r2 = RestrictionNode(on_property="p", has_value="i2")
    assert dumper._get_has_value_default([r2], pi2, m) == ["i2"]


# --- Tests for listness lookup ---


def test_get_is_list_type_direct_and_inherited():
    m = Metamodel()
    m.classes["A"] = ClassInfo(
        name="A",
        iri="A",
        superclasses=[],
        labels=[],
        comments=[],
        is_defined_by="iri",
        properties=[],
        restrictions=[],
    )
    m.classes["B"] = ClassInfo(
        name="B",
        iri="B",
        superclasses=["A"],
        labels=[],
        comments=[],
        is_defined_by="iri",
        properties=[],
        restrictions=[],
    )
    dumper.PROPERTY_LISTNESS_REGISTRY[("A", "p")] = True
    assert dumper._get_is_list_type("A", "p", m)
    assert dumper._get_is_list_type("B", "p", m)
    assert not dumper._get_is_list_type("B", "q", m)


# --- Tests for create_annotated_field ---


def test_create_annotated_field_required_singleton():
    # one datatype range, min_cardinality =1
    pi = make_prop_info(datatype=True)
    r = RestrictionNode(on_property="x", min_cardinality=1)
    m = Metamodel()
    m.properties["x"] = pi
    line = dumper.create_annotated_field("C", "x", [r], m, dumper.ConditionalImports())
    assert line == "x: Annotated[list[str], Field(min_length=1)]"


def test_create_annotated_field_default_list():
    # non‐functional, no restrictions => list[str] = []
    pi = make_prop_info(datatype=True)
    # force functional flag off
    pi.is_functional = False
    # but also ranges yields default base_types = ["str"]
    m = Metamodel()
    m.properties["y"] = pi
    ctx = dumper.ConditionalImports()
    line = dumper.create_annotated_field("C", "y", [], m, ctx)
    assert line == "y: list[str] = []"


def test_create_annotated_field_list_cardinality():
    # non-functional property with min/max cardinality for list
    pi = make_prop_info(datatype=True)
    pi.is_functional = False
    m = Metamodel()
    m.properties["x"] = pi
    r = RestrictionNode(on_property="x", min_cardinality=2, max_cardinality=3)
    ctx = dumper.ConditionalImports()
    line = dumper.create_annotated_field("C", "x", [r], m, ctx)
    # Expect Annotated[list[str], Field(min_length=2, max_length=3)]
    assert "min_length=2" in line
    assert "max_length=3" in line
    assert line.startswith("x: Annotated[list[")


def test_create_annotated_field_required_list():
    # non-functional with min_card=1 -> list with min_length
    pi = make_prop_info(datatype=True)
    pi.is_functional = False
    m = Metamodel()
    m.properties["x"] = pi
    r = RestrictionNode(on_property="x", min_cardinality=1)
    ctx = dumper.ConditionalImports()
    line = dumper.create_annotated_field("C", "x", [r], m, ctx)
    assert line.startswith("x: Annotated[list[")
    assert "min_length=1" in line


def test_create_annotated_field_optional_list():
    # no restrictions, non-functional default list
    pi = make_prop_info(datatype=True)
    pi.is_functional = False
    m = Metamodel()
    m.properties["y"] = pi
    ctx = dumper.ConditionalImports()
    line = dumper.create_annotated_field("C", "y", [], m, ctx)
    assert line == "y: list[str] = []"


def test_create_annotated_field_optional_singleton():
    # no restrictions, functional default Optional
    pi = make_prop_info(datatype=True)
    pi.is_functional = True
    m = Metamodel()
    m.properties["z"] = pi
    ctx = dumper.ConditionalImports()
    line = dumper.create_annotated_field("C", "z", [], m, ctx)
    assert line == "z: Optional[str] = None"
    assert "Optional" in ctx.typing_imports


def test_create_annotated_field_with_facet_constraints():
    pi = make_prop_info(datatype=True)
    m = Metamodel()
    m.properties["f"] = pi
    facet = DatatypeFacet(facet="minInclusive", value=10)
    dr = DatatypeRestriction(base="int", facets=[facet], literal_enumeration=None)
    rnode = RestrictionNode(on_property="f", datatype_restriction=dr)
    ctx = dumper.ConditionalImports()
    line = dumper.create_annotated_field("C", "f", [rnode], m, ctx)
    assert "ge=10" in line


def test_create_annotated_field_multi_range_union():
    # union of two datatype ranges
    ti1 = TypeInfo(name="int", is_datatype=True)
    ti2 = TypeInfo(name="float", is_datatype=True)
    pi = PropertyInfo(
        name="u",
        iri="iri",
        sub_property_of=[],
        is_defined_by="iri",
        is_object_property=False,
        is_datatype_property=True,
        domains=[],
        ranges=[ti1, ti2],
        labels=[],
        comments=[],
    )
    m = Metamodel()
    m.properties["u"] = pi
    ctx = dumper.ConditionalImports()
    line = dumper.create_annotated_field("C", "u", [], m, ctx)
    assert "Union[int, float]" in line or "Union[float, int]"
    assert "Union" in ctx.typing_imports


def test_create_annotated_field_min_qualified_cardinality():
    # non-functional with minQualifiedCard=2 -> list with min_length
    pi = make_prop_info(datatype=True)
    pi.is_functional = False
    m = Metamodel()
    m.properties["x"] = pi
    r = RestrictionNode(
        on_property="x",
        min_qualified_cardinality=2,
        qualified_cardinality_on_class="C",
    )
    ctx = dumper.ConditionalImports()
    line = dumper.create_annotated_field("C", "x", [r], m, ctx)
    assert line.startswith("x: Annotated[list[")
    assert "min_length=2" in line


def test_create_annotated_field_max_qualified_cardinality():
    # non-functional with maxQualifiedCard=3 -> list with max_length
    pi = make_prop_info(datatype=True)
    pi.is_functional = False
    m = Metamodel()
    m.properties["x"] = pi
    r = RestrictionNode(
        on_property="x",
        max_qualified_cardinality=3,
        qualified_cardinality_on_class="C",
    )
    ctx = dumper.ConditionalImports()
    line = dumper.create_annotated_field("C", "x", [r], m, ctx)
    assert line.startswith("x: Annotated[list[")
    assert "max_length=3" in line


def test_create_annotated_field_exact_qualified_cardinality():
    # exactQualifiedCard=1 -> functional single-value
    pi = make_prop_info(datatype=True)
    pi.is_functional = False
    m = Metamodel()
    m.properties["x"] = pi
    r = RestrictionNode(
        on_property="x",
        exact_qualified_cardinality=1,
        qualified_cardinality_on_class="C",
    )
    ctx = dumper.ConditionalImports()
    line = dumper.create_annotated_field("C", "x", [r], m, ctx)
    # should be a single value field (functional)
    assert line == "x: str"


# --- Tests for property docstring edge case ---


def test__property_docstring_all_flags():
    pi = PropertyInfo(
        name="p",
        iri="iri",
        sub_property_of=[],
        is_defined_by="iri",
        is_object_property=True,
        is_datatype_property=False,
        is_functional=True,
        is_inverse_functional=True,
        is_symmetric=True,
        is_asymmetric=True,
        is_reflexive=True,
        is_irreflexive=True,
        inverse_of="q",
    )
    pi.owl_metadata = {"note": "test"}
    lines = dumper._property_docstring(pi)
    for lbl in [
        "FunctionalProperty: True",
        "InverseFunctionalProperty: True",
        "SymmetricProperty: True",
        "AsymmetricProperty: True",
        "ReflexiveProperty: True",
        "IrreflexiveProperty: True",
        "Inverse of: q",
    ]:
        assert lbl in lines
    assert any("note: test" in l for l in lines)


# --- Tests for object and datatype property generation ---


def test_generate_object_properties_explicit_and_compact():
    m = Metamodel()
    ont = OntologyInfo(python_name="Ont", namespace="ns", namespace_iri="iri")
    m.ontologies["iri"] = ont
    pi = make_prop_info(datatype=False)
    pi.name = "p"
    m.properties["p"] = pi
    ordered = {"iri": ([], ["p"])}
    ctx1 = dumper.ConditionalImports()
    lines1 = dumper.generate_object_properties(m, ordered, ctx1, style="explicit")
    assert any("class p" in l and "ObjectProperty" in l for l in lines1)
    ctx2 = dumper.ConditionalImports()
    lines2 = dumper.generate_object_properties(m, ordered, ctx2, style="compact")
    assert any("p = Ont.create_object_property('p')" in l for l in lines2)


def test_generate_datatype_properties_explicit_and_compact():
    m = Metamodel()
    ont = OntologyInfo(python_name="Ont", namespace="ns", namespace_iri="iri")
    m.ontologies["iri"] = ont
    pi = make_prop_info(datatype=True)
    pi.name = "d"
    m.properties["d"] = pi
    ordered = {"iri": ([], ["d"])}
    ctx1 = dumper.ConditionalImports()
    lines1 = dumper.generate_datatype_properties(m, ordered, ctx1, style="explicit")
    assert any("class d" in l and "DatatypeProperty" in l for l in lines1)
    ctx2 = dumper.ConditionalImports()
    lines2 = dumper.generate_datatype_properties(m, ordered, ctx2, style="compact")
    assert any("d = Ont.create_datatype_property('d')" in l for l in lines2)


# --- Tests for class and instance generation ---


def test_generate_classes_and_instances_simple_and_enum():
    m = Metamodel()
    ont = OntologyInfo(python_name="Ont", namespace="ns", namespace_iri="iri")
    m.ontologies["iri"] = ont
    ci = ClassInfo(
        name="C",
        iri="C",
        superclasses=[],
        labels=[],
        comments=[],
        is_defined_by="iri",
        properties=["p"],
        restrictions=[],
    )
    ci.enumeration_members = ["i"]
    m.classes["C"] = ci
    pi = make_prop_info(datatype=True)
    pi.name = "p"
    m.properties["p"] = pi
    inst = InstanceInfo(name="i", iri="i", types=["C"], property_values={"p": [5]})
    m.instances["i"] = inst
    ctx = dumper.ConditionalImports()
    lines = dumper.generate_classes_and_instances(m, ["C", "i"], ctx)
    assert any("class C(" in l for l in lines)
    assert any("Enumeration Members:" in l for l in lines)
    assert any("- i" in l for l in lines)
    assert any("i = C(" in l for l in lines)
    assert any("p=[5]," in l for l in lines)


def test_create_annotated_field_invalid_identifier():
    pi = make_prop_info(datatype=True)
    m = Metamodel()
    m.properties["not-valid"] = pi
    ctx = dumper.ConditionalImports()
    assert dumper.create_annotated_field("C", "not-valid", [], m, ctx) == ""


def test_generate_imports_with_everything():
    ctx = dumper.ConditionalImports()
    ctx.typing_imports = ["Optional", "Union", "List"]
    ctx.pydantic_imports = ["Field", "validator"]
    ctx.ogm_imports = ["GraphBaseModel", "ObjectProperty"]
    out = dumper.generate_imports(ctx)
    print(out)
    # from __future__
    assert out[0] == "from __future__ import annotations"
    # typing import, alphabetical
    assert "from typing import List, Optional, Union" in out
    assert "from pydantic import Field, validator" in out
    assert "from grafico.akg.ogm import GraphBaseModel, ObjectProperty" in out
    # ends with blank
    assert out[-1] == ""
