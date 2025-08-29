import pytest
from pydantic import ValidationError

import akg.automated_ontology_generation.metamodel_summary_schema as mss

# -------------------- ObjectPropertySummary --------------------


def test_objectprop_summary_minimal_and_roundtrip():
    op = mss.ObjectPropertySummary(name="hasPart", ontology="Core")
    dumped = op.model_dump()
    assert dumped == {
        "name": "hasPart",
        "ontology": "Core",
        "domains": [],
        "ranges": [],
        "comments": [],
        "is_transitive": False,
    }
    op2 = mss.ObjectPropertySummary.model_validate(dumped)
    assert op2 == op


def test_objectprop_summary_full_values_and_bool_coercion():
    op = mss.ObjectPropertySummary(
        name="hasAncestor",
        ontology="Bio",
        domains=["Person", "Organism"],
        ranges=["Person"],
        comments=["Transitive property"],
        is_transitive=True,
    )
    d = op.model_dump()
    assert d["domains"] == ["Person", "Organism"]
    assert d["ranges"] == ["Person"]
    assert d["comments"] == ["Transitive property"]
    assert d["is_transitive"] is True

    # bool coercion (ints)
    op2 = mss.ObjectPropertySummary(name="relatedTo", ontology="Math", is_transitive=1)
    assert op2.is_transitive is True


def test_objectprop_summary_list_coercions_and_isolation():
    # tuple->list, set->list; ensure each instance gets its own list objects
    op1 = mss.ObjectPropertySummary(
        name="connects",
        ontology="Graph",
        domains=("Node", "Vertex"),
        ranges={"Node"},
        comments=("edge-based",),
    )
    assert op1.domains == ["Node", "Vertex"]
    assert set(op1.ranges) == {"Node"}
    assert op1.comments == ["edge-based"]

    op2 = mss.ObjectPropertySummary(name="connects", ontology="Graph")
    op1.domains.append("Thing")
    op1.comments.append("extra")
    # op2 lists must be independent
    assert op2.domains == []
    assert op2.comments == []


@pytest.mark.parametrize(
    "field,bad",
    [
        ("domains", ["A", 1]),
        ("ranges", [None]),
        ("comments", [True]),
    ],
)
def test_objectprop_summary_list_element_type_errors(field, bad):
    with pytest.raises(ValidationError) as e:
        mss.ObjectPropertySummary(name="x", ontology="Ont", **{field: bad})
    # Error should refer to the offending field (possibly with an index)
    assert any(err["loc"][0] == field for err in e.value.errors())


def test_objectprop_summary_required_fields_and_forbid_extra():
    # Missing required 'ontology'
    with pytest.raises(ValidationError) as e:
        mss.ObjectPropertySummary(name="y")
    assert e.value.errors()[0]["loc"] == ("ontology",)

    # Unknown extra field
    with pytest.raises(ValidationError) as e:
        mss.ObjectPropertySummary(name="y", ontology="Ont", unknown="nope")
    assert "Extra inputs are not permitted" in str(e.value)


def test_objectprop_summary_json_schema_description_present():
    s = mss.ObjectPropertySummary.model_json_schema()
    assert "description" in s and "Summary of an object property" in s["description"]


# -------------------- DatatypePropertySummary --------------------


def test_dataprop_summary_minimal_and_roundtrip():
    dp = mss.DatatypePropertySummary(name="label", ontology="Core")
    dumped = dp.model_dump()
    assert dumped == {
        "name": "label",
        "ontology": "Core",
        "domains": [],
        "ranges": [],
        "comments": [],
    }
    dp2 = mss.DatatypePropertySummary.model_validate(dumped)
    assert dp2 == dp


def test_dataprop_summary_list_coercions_and_type_errors():
    dp = mss.DatatypePropertySummary(
        name="mass",
        ontology="Chem",
        domains=("Substance",),
        ranges={"float"},
        comments=("SI units",),
    )
    assert dp.domains == ["Substance"]
    assert set(dp.ranges) == {"float"}
    assert dp.comments == ["SI units"]

    with pytest.raises(ValidationError) as e:
        mss.DatatypePropertySummary(name="k", ontology="Ont", ranges=[1])
    assert e.value.errors()[0]["loc"][0] == "ranges"


def test_dataprop_summary_required_forbid_extra_and_schema():
    with pytest.raises(ValidationError) as e:
        mss.DatatypePropertySummary(name="d")
    assert e.value.errors()[0]["loc"] == ("ontology",)

    with pytest.raises(ValidationError) as e:
        mss.DatatypePropertySummary(name="d", ontology="Ont", unknown=1)
    assert "Extra inputs are not permitted" in str(e.value)

    s = mss.DatatypePropertySummary.model_json_schema()
    assert "description" in s and "Summary of a datatype property" in s["description"]


# -------------------- ClassSummary --------------------


def test_class_summary_minimal_and_roundtrip():
    cs = mss.ClassSummary(name="Person", ontology="Core")
    dumped = cs.model_dump()
    assert dumped == {
        "name": "Person",
        "ontology": "Core",
        "superclasses": [],
        "comments": [],
        "object_properties": [],
        "datatype_properties": [],
        "restricted_properties": [],
    }
    cs2 = mss.ClassSummary.model_validate(dumped)
    assert cs2 == cs


def test_class_summary_all_lists_coercions_and_isolation():
    cs1 = mss.ClassSummary(
        name="Employee",
        ontology="HR",
        superclasses=("Person",),
        comments=("paid worker",),
        object_properties={"worksAt", "reportsTo"},
        datatype_properties=("employeeId",),
        restricted_properties={"reportsTo"},
    )
    assert cs1.superclasses == ["Person"]
    assert cs1.comments == ["paid worker"]
    assert set(cs1.object_properties) == {"worksAt", "reportsTo"}
    assert cs1.datatype_properties == ["employeeId"]
    assert set(cs1.restricted_properties) == {"reportsTo"}

    cs2 = mss.ClassSummary(name="Employee", ontology="HR")
    cs1.superclasses.append("Agent")
    cs1.comments.append("extra")
    assert cs2.superclasses == []
    assert cs2.comments == []


@pytest.mark.parametrize(
    "field,bad",
    [
        ("superclasses", [1]),
        ("comments", [None]),
        ("object_properties", [True]),
        ("datatype_properties", [0.5]),
        ("restricted_properties", [object()]),
    ],
)
def test_class_summary_list_element_type_errors(field, bad):
    with pytest.raises(ValidationError) as e:
        mss.ClassSummary(name="X", ontology="Ont", **{field: bad})
    assert any(err["loc"][0] == field for err in e.value.errors())


def test_class_summary_forbid_extra_and_schema_desc():
    with pytest.raises(ValidationError) as e:
        mss.ClassSummary(name="X", ontology="Ont", unknown="nope")
    assert "Extra inputs are not permitted" in str(e.value)

    s = mss.ClassSummary.model_json_schema()
    assert "description" in s and "Summary of a class/type" in s["description"]


# -------------------- OntologySummary --------------------


def test_ontology_summary_minimal_and_roundtrip_and_isolation():
    o1 = mss.OntologySummary(name="Core")
    dumped = o1.model_dump()
    assert dumped == {"name": "Core", "comments": [], "labels": []}
    o2 = mss.OntologySummary.model_validate(dumped)
    assert o2 == o1

    # ensure default_factory lists are independent
    o3 = mss.OntologySummary(name="Core")
    o1.comments.append("hello")
    o1.labels.append("LBL")
    assert o3.comments == []
    assert o3.labels == []


def test_ontology_summary_list_coercions_and_forbid_extra():
    o = mss.OntologySummary(name="Bio", comments=("ok",), labels={"BIO"})
    assert o.comments == ["ok"]
    assert set(o.labels) == {"BIO"}

    with pytest.raises(ValidationError) as e:
        mss.OntologySummary(name="X", unknown="nope")
    assert "Extra inputs are not permitted" in str(e.value)


def test_ontology_summary_json_schema_description_present():
    s = mss.OntologySummary.model_json_schema()
    assert "description" in s and "Summary of a single ontology" in s["description"]


# -------------------- MetamodelSummary (root container) --------------------


def test_metamodel_summary_minimal_empty_lists_and_roundtrip():
    mm = mss.MetamodelSummary(
        ontologies=[],
        classes=[],
        object_properties=[],
        datatype_properties=[],
    )
    dumped = mm.model_dump()
    assert dumped == {
        "ontologies": [],
        "classes": [],
        "object_properties": [],
        "datatype_properties": [],
    }
    mm2 = mss.MetamodelSummary.model_validate(dumped)
    assert mm2 == mm


def test_metamodel_summary_with_nested_items_and_roundtrip():
    ont = mss.OntologySummary(name="Core", comments=["base"], labels=["LBL"])
    cls = mss.ClassSummary(
        name="Person",
        ontology="Core",
        superclasses=["Agent"],
        comments=["human"],
        object_properties=["hasName"],
        datatype_properties=["age"],
        restricted_properties=["age"],
    )
    op = mss.ObjectPropertySummary(
        name="hasName",
        ontology="Core",
        domains=["Person"],
        ranges=["str"],
        comments=["not transitive"],
        is_transitive=False,
    )
    dp = mss.DatatypePropertySummary(
        name="age",
        ontology="Core",
        domains=["Person"],
        ranges=["int"],
        comments=["positive"],
    )

    mm = mss.MetamodelSummary(
        ontologies=[ont],
        classes=[cls],
        object_properties=[op],
        datatype_properties=[dp],
    )
    dumped = mm.model_dump()
    # round-trip
    mm2 = mss.MetamodelSummary.model_validate(dumped)
    assert mm2 == mm


def test_metamodel_summary_forbid_extra_and_json_schema_desc():
    with pytest.raises(ValidationError) as e:
        mss.MetamodelSummary(
            ontologies=[],
            classes=[],
            object_properties=[],
            datatype_properties=[],
            unknown="nope",
        )
    assert "Extra inputs are not permitted" in str(e.value)

    s = mss.MetamodelSummary.model_json_schema()
    assert (
        "description" in s
        and "Summary of all schema (TBox) elements" in s["description"]
    )
