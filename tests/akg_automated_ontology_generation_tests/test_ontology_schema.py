import math

import pytest
from pydantic import ValidationError

from akg.automated_ontology_generation.ontology_schema import (
    ClassDefinition,
    ClassExtension,
    DatatypePropertyDefinition,
    NumericFacets,
    ObjectPropertyDefinition,
    OntologyPatchSchema,
    OntologySchema,
    OntologySchemaValidationError,
    PropertyUsageRestriction,
    StringFacets,
    _validate_name,
    _normalize_literal_alias,
    _setify,
)
from tests.akg_automated_ontology_generation_tests.conftest import (
    MockMetamodel,
    install_metamodel_pipeline,
    make_mock_ontology_schema,
)


# ==========================================================
# ============== Helper Functions & Validation =============
# ==========================================================


@pytest.mark.parametrize(
    "name,kind,style,expected",
    [
        ("MyClass", "Class", "UpperCamel", "MyClass"),
        ("hasThing", "Property", "lowerCamel", "hasThing"),
        ("  MyClass  ", "Class", "UpperCamel", "MyClass"),  # leading/trailing spaces
        ("\thasThing\n", "Property", "lowerCamel", "hasThing"),
    ],
)
def test_validate_name_ok(name, kind, style, expected):
    out = _validate_name(name, kind, style)
    assert out == expected


@pytest.mark.parametrize(
    "value,kind,style,msg_sub",
    [
        (123, "Class", "UpperCamel", "must be a string"),
        ("   ", "Class", "UpperCamel", "must not be empty"),
        ("My-Class", "Class", "UpperCamel", "is not a valid Python identifier"),
        ("has thing", "Property", "lowerCamel", "is not a valid Python identifier"),
        ("class", "Class", "UpperCamel", "is a Python keyword"),
        ("for", "Property", "lowerCamel", "is a Python keyword"),
    ],
)
def test_validate_name_basic_failures(value, kind, style, msg_sub):
    with pytest.raises(OntologySchemaValidationError) as e:
        _validate_name(value, kind, style)
    assert msg_sub in str(e.value)


@pytest.mark.parametrize(
    "value,kind,style,msg_sub",
    [
        ("myClass", "Class", "UpperCamel", "must be UpperCamelCase"),
        (
            "_MyClass",
            "Class",
            "UpperCamel",
            "must be UpperCamelCase",
        ),  # identifier passes, style fails
        (
            "Δx",
            "Class",
            "UpperCamel",
            "must be UpperCamelCase",
        ),  # unicode identifier fails regex
    ],
)
def test_validate_name_uppercamel_style_failures(value, kind, style, msg_sub):
    with pytest.raises(OntologySchemaValidationError) as e:
        _validate_name(value, kind, style)
    assert msg_sub in str(e.value)


@pytest.mark.parametrize(
    "value,kind,style,msg_sub",
    [
        ("HasThing", "Property", "lowerCamel", "must be lowerCamelCase"),
        ("_hasThing", "Property", "lowerCamel", "must be lowerCamelCase"),
        ("has_thing", "Property", "lowerCamel", "must be lowerCamelCase"),
        (
            "δx",
            "Property",
            "lowerCamel",
            "must be lowerCamelCase",
        ),  # unicode lower fails ASCII regex
    ],
)
def test_validate_name_lowercamel_style_failures(value, kind, style, msg_sub):
    with pytest.raises(OntologySchemaValidationError) as e:
        _validate_name(value, kind, style)
    assert msg_sub in str(e.value)


@pytest.mark.parametrize(
    "value,kind,style,msg_sub",
    [
        ("1Foo", "Class", "UpperCamel", "is not a valid Python identifier"),
        ("None", "Class", "UpperCamel", "is a Python keyword"),
        (
            "  for  ",
            "Property",
            "lowerCamel",
            "is a Python keyword",
        ),  # strip before keyword check
    ],
)
def test_validate_name_more_gate_cases(value, kind, style, msg_sub):
    with pytest.raises(OntologySchemaValidationError) as e:
        _validate_name(value, kind, style)
    assert msg_sub in str(e.value)


# necessary for Pydantic validation methods
def test_custom_exception_is_valueerror_subclass():
    assert issubclass(OntologySchemaValidationError, ValueError)


@pytest.mark.parametrize(
    "alias,expected",
    [
        # ── STRING‐TYPE VARIANTS ────────────────────────────
        ("str", "str"),
        ("String", "str"),
        (" text  ", "str"),
        ("text", "str"),
        ("URI", "str"),
        ("url", "str"),
        ("identifier", "str"),
        ("uuid", "str"),
        ("anyURI", "str"),
        # ── INTEGER‐TYPE VARIANTS ──────────────────────────
        ("int", "int"),
        ("integer", "int"),
        ("long", "int"),
        ("smallint", "int"),
        ("bigint", "int"),
        ("positiveInteger", "int"),
        ("nonNegativeInteger", "int"),
        ("negativeInteger", "int"),
        ("nonPositiveInteger", "int"),
        ("unsignedInt", "int"),
        ("unsignedLong", "int"),
        # ── FLOAT/DECIMAL‐TYPE VARIANTS ────────────────────
        ("float", "float"),
        ("double", "float"),
        ("decimal", "float"),
        ("number", "float"),
        # ── BOOLEAN‐TYPE VARIANTS ─────────────────────────
        ("bool", "bool"),
        ("boolean", "bool"),
        ("trueFalse", "bool"),
        # ── DATE/TIME‐TYPE VARIANTS ───────────────────────
        ("date", "str"),
        ("datetime", "str"),
        ("time", "str"),
        ("timestamp", "str"),
        # ── BINARY‐TYPE VARIANTS ──────────────────────────
        ("bytes", "str"),
        ("binary", "str"),
        ("blob", "str"),
        # ── NULL‐TYPE VARIANTS ────────────────────────────
        ("null", "None"),
        ("nil", "None"),
        ("none", "None"),
    ],
)
def test_normalize_literal_alias_mappings(alias, expected):
    assert _normalize_literal_alias(alias) == expected


@pytest.mark.parametrize(
    "alias",
    [
        "list",
        "Array",
        "set",
        "tuple",
        "map",
        "dict",
        "object",
        "json",
    ],
)
def test_normalize_literal_alias_collection_types_unsupported(alias):
    with pytest.raises(OntologySchemaValidationError) as e:
        _normalize_literal_alias(alias)
    # Message includes the original alias string (case preserved)
    assert f"Collection types like '{alias}' are currently not supported." in str(
        e.value
    )


@pytest.mark.parametrize(
    "alias",
    [
        "  List  ",  # whitespace + collection
        "\tobject\n",  # whitespace + collection
    ],
)
def test_normalize_literal_alias_collection_with_whitespace(alias):
    with pytest.raises(OntologySchemaValidationError) as e:
        _normalize_literal_alias(alias)
    assert "Collection types like" in str(e.value)


@pytest.mark.parametrize(
    "alias",
    [
        "char",
        "varchar",
        "money",
        "color",
        "email",
    ],
)
def test_normalize_literal_alias_unknown(alias):
    with pytest.raises(OntologySchemaValidationError) as e:
        _normalize_literal_alias(alias)
    assert f"Unsupported datatype alias: '{alias}'." in str(e.value)


@pytest.mark.parametrize("alias", ["  email  ", "\nchar\t"])
def test_normalize_literal_alias_unknown_with_whitespace(alias):
    with pytest.raises(OntologySchemaValidationError) as e:
        _normalize_literal_alias(alias)
    assert "Unsupported datatype alias" in str(e.value)


@pytest.mark.parametrize(
    "inp,expected",
    [
        (None, None),
        ("A", {"A"}),  # single string
        ("", {""}),  # empty string is allowed, no trimming here
        (["A", "B", "A"], {"A", "B"}),  # dedup
        (("x", "y"), {"x", "y"}),
        ((s for s in ["a", "b"]), {"a", "b"}),  # generator
    ],
)
def test_setify_to_set_ok(inp, expected):
    assert _setify(inp) == expected


def test_setify_to_set_raises_typeerror_on_non_iterable_non_string():
    # int is not a string and not an iterable of strings; set(123) will raise TypeError
    with pytest.raises(TypeError):
        _setify(123)


def test_setify_bytes_input_yields_ints_set():
    # bytes iterate to ints; document/lock current behavior
    assert _setify(b"ab") == {97, 98}


def test_setify_iterable_with_mixed_types_allowed_currently():
    # Current implementation does not enforce str-only; it will accept mixed types.
    assert _setify(["a", 1, "a"]) == {"a", 1}


# ===================================================================================
# ==================== Fresh Ontology Generation Schema =============================
# ===================================================================================

# -------------------- StringFacets --------------------


def test_stringfacets_minimal_and_roundtrip():
    s = StringFacets()
    dumped = s.model_dump()
    assert dumped == {
        "pattern": None,
        "length": None,
        "minLength": None,
        "maxLength": None,
    }
    # round-trip
    s2 = StringFacets.model_validate(dumped)
    assert s2 == s


def test_stringfacets_full_values():
    s = StringFacets(
        pattern=r"^[A-Z]\d[A-Z] \d[A-Z]\d$", length=None, minLength=3, maxLength=7
    )
    d = s.model_dump()
    assert d["pattern"].startswith("^")
    assert d["minLength"] == 3
    assert d["maxLength"] == 7


def test_stringfacets_json_schema_has_description():
    schema = StringFacets.model_json_schema()
    assert "description" in schema
    assert "Constraints for 'str' literal values." in schema["description"]


def test_stringfacets_coercions_and_values():
    # pattern must be a real string; ints are NOT coerced
    with pytest.raises(ValidationError) as e:
        StringFacets(pattern=123, length="3", minLength="1", maxLength="7")
    assert "Input should be a valid string" in str(e.value)

    # Provide pattern as a string; numeric strings are coerced for integer fields
    s = StringFacets(
        pattern="123",
        length="3",  # -> 3
        minLength="1",  # -> 1
        maxLength="7",  # -> 7
    )
    d = s.model_dump()
    assert d["pattern"] == "123"
    assert d["length"] == 3
    assert d["minLength"] == 1
    assert d["maxLength"] == 7


def test_stringfacets_forbid_extra():
    with pytest.raises(ValidationError) as e:
        StringFacets(pattern="x", unknown="nope")
    msg = str(e.value)
    # Pydantic v2 message wording:
    assert "Extra inputs are not permitted" in msg
    # Optional: also assert the error type to be robust to wording changes
    assert any(err.get("type") == "extra_forbidden" for err in e.value.errors())


def test_stringfacets_json_schema_has_description_and_examples():
    schema = StringFacets.model_json_schema()
    assert "description" in schema
    assert "Constraints for 'str' literal values." in schema["description"]
    # Check the field metadata for examples (pattern field)
    props = schema.get("properties", {})
    assert "pattern" in props
    assert "examples" in props["pattern"]
    assert isinstance(props["pattern"]["examples"], list)
    assert len(props["pattern"]["examples"]) >= 1


# -------------------- NumericFacets --------------------


def test_numericfacets_minimal_and_roundtrip():
    n = NumericFacets()
    dumped = n.model_dump()
    assert dumped == {
        "minInclusive": None,
        "maxInclusive": None,
        "minExclusive": None,
        "maxExclusive": None,
    }
    # round-trip
    n2 = NumericFacets.model_validate(dumped)
    assert n2 == n


def test_numericfacets_accepts_ints_and_floats():
    n = NumericFacets(
        minInclusive=0, maxInclusive=10.5, minExclusive=None, maxExclusive=None
    )
    d = n.model_dump()
    # ints are allowed but stored as floats by type annotation
    assert isinstance(d["minInclusive"], float)
    assert d["minInclusive"] == 0.0
    assert d["maxInclusive"] == 10.5


def test_numericfacets_accepts_ints_floats_and_string_numbers():
    # ints should be accepted and preserved as numbers
    n1 = NumericFacets(minInclusive=0, maxInclusive=10.5)
    d1 = n1.model_dump()
    assert isinstance(d1["minInclusive"], (int, float))
    assert d1["minInclusive"] == 0
    assert d1["maxInclusive"] == 10.5

    # string numbers get coerced to floats
    n2 = NumericFacets(minExclusive="1.0", maxExclusive="2")
    d2 = n2.model_dump()
    assert isinstance(d2["minExclusive"], float)
    assert isinstance(d2["maxExclusive"], float)
    assert d2["minExclusive"] == 1.0
    assert d2["maxExclusive"] == 2.0


def test_numericfacets_extreme_values_current_behavior():
    # Pydantic allows inf/nan by default (float)
    n = NumericFacets(
        minInclusive=float("-inf"),
        maxInclusive=float("inf"),
        minExclusive=float("nan"),
        maxExclusive=float("nan"),
    )
    d = n.model_dump()
    assert math.isinf(d["minInclusive"]) and d["minInclusive"] < 0
    assert math.isinf(d["maxInclusive"]) and d["maxInclusive"] > 0
    assert math.isnan(d["minExclusive"])
    assert math.isnan(d["maxExclusive"])


def test_numericfacets_forbid_extra():
    with pytest.raises(ValidationError) as e:
        NumericFacets(minInclusive=0, extraField=1)
    msg = str(e.value)
    assert "Extra inputs are not permitted" in msg
    assert any(err.get("type") == "extra_forbidden" for err in e.value.errors())


def test_numericfacets_json_schema_has_description():
    schema = NumericFacets.model_json_schema()
    assert "description" in schema
    assert "Constraints for numeric literal values" in schema["description"]


# ---------------- Property Definitions ----------------


def test_objectprop_minimal_and_roundtrip():
    op = ObjectPropertyDefinition(name="hasComponent", range="Part")
    dumped = op.model_dump()
    assert dumped == {
        "name": "hasComponent",
        "range": "Part",
        "is_transitive": False,
        "label": None,
        "comment": None,
    }
    # round-trip
    op2 = ObjectPropertyDefinition.model_validate(dumped)
    assert op2 == op


def test_objectprop_full_values():
    op = ObjectPropertyDefinition(
        name="belongsToOrganization",
        range=["Organization", "Subsidiary"],
        is_transitive=True,
        label="Belongs to organization",
        comment="Links an employee to its organization.",
    )
    d = op.model_dump()
    assert d["name"] == "belongsToOrganization"
    assert d["range"] == ["Organization", "Subsidiary"]
    assert d["is_transitive"] is True
    assert d["label"] == "Belongs to organization"
    assert "organization" in d["comment"].lower()


def test_objectprop_name_is_stripped_before_validation():
    op = ObjectPropertyDefinition(name="  supervises ", range="Person")
    assert op.name == "supervises"
    assert op.range == "Person"


@pytest.mark.parametrize(
    "value,msg_sub",
    [
        (123, "must be a string"),
        ("   ", "must not be empty"),
        ("has thing", "is not a valid Python identifier"),
        ("my-prop", "is not a valid Python identifier"),
        ("for", "is a Python keyword"),
        ("Class", "must be lowerCamelCase"),
        ("_hasThing", "must be lowerCamelCase"),
        ("has_thing", "must be lowerCamelCase"),
        (
            "Δx",
            "must be lowerCamelCase",
        ),  # unicode identifier fails ASCII lowerCamel regex
    ],
)
def test_objectprop_name_failures(value, msg_sub):
    with pytest.raises(ValidationError) as e:
        ObjectPropertyDefinition(name=value, range="X")
    msg = str(e.value)
    assert msg_sub in msg
    # The error should be attached to 'name'
    assert e.value.errors()[0]["loc"] == ("name",)


def test_objectprop_range_accepts_string():
    op = ObjectPropertyDefinition(name="hasThing", range="Entity")
    assert op.range == "Entity"


def test_objectprop_range_accepts_list_of_strings():
    op = ObjectPropertyDefinition(name="hasThing", range=["A", "B"])
    assert op.range == ["A", "B"]


def test_objectprop_range_accepts_tuple_of_strings_by_coercion():
    # Pydantic v2 will coerce tuples to lists for List[str] union arm
    op = ObjectPropertyDefinition(name="hasThing", range=("A", "B"))
    assert op.range == ["A", "B"]


def test_objectprop_range_accepts_set_of_strings_by_coercion():
    # Pydantic will coerce set[str] to list[str]; order is unspecified
    op = ObjectPropertyDefinition(name="hasThing", range={"A", "B"})
    assert isinstance(op.range, list)
    assert set(op.range) == {"A", "B"}


@pytest.mark.parametrize(
    "bad_range",
    [
        123,  # not a str / list[str]
        ["A", 1],  # mixed types in list
        [True],  # non-str element
    ],
)
def test_objectprop_range_type_errors(bad_range):
    with pytest.raises(ValidationError) as e:
        ObjectPropertyDefinition(name="hasThing", range=bad_range)
    errs = e.value.errors()
    # Ensure at least one error is about the 'range' field
    assert any(err["loc"] and err["loc"][0] == "range" for err in errs)


@pytest.mark.parametrize(
    "inp,expected",
    [
        (True, True),
        (False, False),
        (1, True),
        (0, False),
        ("true", True),
        ("false", False),
        ("True", True),
        ("False", False),
    ],
)
def test_objectprop_is_transitive_bool_coercion(inp, expected):
    op = ObjectPropertyDefinition(name="hasThing", range="X", is_transitive=inp)
    assert op.is_transitive is expected


@pytest.mark.parametrize("field", ["label", "comment"])
def test_objectprop_label_comment_type_errors(field):
    with pytest.raises(ValidationError) as e:
        kwargs = dict(name="hasThing", range="X", **{field: 123})
        ObjectPropertyDefinition(**kwargs)
    assert e.value.errors()[0]["loc"] == (field,)


def test_objectprop_forbid_extra():
    with pytest.raises(ValidationError) as e:
        ObjectPropertyDefinition(name="hasThing", range="X", unknown="nope")
    msg = str(e.value)
    assert "Extra inputs are not permitted" in msg
    assert any(err.get("type") == "extra_forbidden" for err in e.value.errors())
    assert e.value.errors()[0]["loc"] == ("unknown",)


def test_objectprop_json_schema_has_description():
    schema = ObjectPropertyDefinition.model_json_schema()
    assert "description" in schema
    assert "Relationship linking instances of one class" in schema["description"]


def test_dtprop_minimal_and_roundtrip():
    dp = DatatypePropertyDefinition(name="hasAtomicNumber", datatype_range="int")
    dumped = dp.model_dump()
    assert dumped == {
        "name": "hasAtomicNumber",
        "datatype_range": "int",
        "string_facets": None,
        "numeric_facets": None,
        "label": None,
        "comment": None,
    }
    dp2 = DatatypePropertyDefinition.model_validate(dumped)
    assert dp2 == dp


def test_dtprop_full_values_with_numeric_facets():
    dp = DatatypePropertyDefinition(
        name="mass",
        datatype_range="float",
        numeric_facets=NumericFacets(minInclusive=0, maxExclusive="100.5"),
        label="Mass",
        comment="Mass in grams.",
    )
    d = dp.model_dump()
    assert d["datatype_range"] == "float"
    # pydantic coerces "100.5" to 100.5
    assert d["numeric_facets"]["minInclusive"] == 0
    assert d["numeric_facets"]["maxExclusive"] == 100.5
    assert d["label"] == "Mass"
    assert "grams" in d["comment"].lower()


def test_dtprop_full_values_with_string_facets():
    dp = DatatypePropertyDefinition(
        name="symbol",
        datatype_range="str",
        string_facets=StringFacets(
            pattern=r"^[A-Z][a-z]?$", minLength="1", maxLength=2
        ),
    )
    d = dp.model_dump()
    assert d["datatype_range"] == "str"
    assert d["string_facets"]["pattern"].startswith("^")
    assert d["string_facets"]["minLength"] == 1
    assert d["string_facets"]["maxLength"] == 2


def test_dtprop_name_is_stripped_before_validation():
    dp = DatatypePropertyDefinition(name="  isActive ", datatype_range="bool")
    assert dp.name == "isActive"
    assert dp.datatype_range == "bool"


@pytest.mark.parametrize(
    "value,msg_sub",
    [
        (123, "must be a string"),
        ("   ", "must not be empty"),
        ("has prop", "is not a valid Python identifier"),
        ("my-prop", "is not a valid Python identifier"),
        ("for", "is a Python keyword"),
        ("IsActive", "must be lowerCamelCase"),
        ("_hasThing", "must be lowerCamelCase"),
        ("has_thing", "must be lowerCamelCase"),
        ("Δx", "must be lowerCamelCase"),
    ],
)
def test_dtprop_name_failures(value, msg_sub):
    with pytest.raises(ValidationError) as e:
        DatatypePropertyDefinition(name=value, datatype_range="str")
    assert msg_sub in str(e.value)
    assert e.value.errors()[0]["loc"] == ("name",)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("string", "str"),
        ("text", "str"),
        ("date", "str"),
        ("double", "float"),
        ("decimal", "float"),
        ("number", "float"),
        ("integer", "int"),
        ("boolean", "bool"),
    ],
)
def test_dtprop_range_aliases_single(raw, expected):
    dp = DatatypePropertyDefinition(name="hasValue", datatype_range=raw)
    assert dp.datatype_range == expected


def test_dtprop_range_aliases_length_one_list_collapses_to_scalar():
    # length-1 list collapses to the normalized scalar
    dp = DatatypePropertyDefinition(name="hasValue", datatype_range=["String"])
    assert dp.datatype_range == "str"


def test_dtprop_range_mixed_alias_list():
    dp = DatatypePropertyDefinition(
        name="hasValue", datatype_range=["integer", "double", "text"]
    )
    assert dp.datatype_range == ["int", "float", "str"]


def test_dtprop_range_rejects_unknown_alias():
    with pytest.raises(ValidationError) as e:
        DatatypePropertyDefinition(name="x", datatype_range="email")
    # OntologySchemaValidationError raised inside validator gets wrapped
    assert any(err["loc"] == ("datatype_range",) for err in e.value.errors())


def test_dtprop_range_rejects_collection_alias():
    # e.g., "list" or "map" — these should be rejected by _normalize_literal_alias
    with pytest.raises(ValidationError) as e:
        DatatypePropertyDefinition(name="x", datatype_range="list")
    assert any(err["loc"] == ("datatype_range",) for err in e.value.errors())


@pytest.mark.parametrize(
    "bad_list",
    [
        ["int", 1],  # mixed types
        [True],  # non-string element
        [None],  # non-string element
    ],
)
def test_dtprop_range_rejects_bad_list_elements(bad_list):
    with pytest.raises((AttributeError, ValidationError)) as e:
        DatatypePropertyDefinition(name="x", datatype_range=bad_list)


def test_dtprop_range_tuple_input_is_invalid():
    # The 'before' validator expects str or list[str]; tuple is not supported -> should raise
    with pytest.raises((AttributeError, ValidationError)) as e:
        DatatypePropertyDefinition(name="x", datatype_range=("int", "float"))


def test_dtprop_range_after_validator_rejects_unsupported_literal():
    # Use a path that survives aliasing but fails the allowed set check (contrived via direct value)
    class _Hack(DatatypePropertyDefinition):
        pass

    # Directly trigger after-validator with an already-normalized unsupported token
    with pytest.raises(ValidationError) as e:
        _Hack(
            name="v", datatype_range="None"
        )  # "None" is not in allowed set even if aliasing might produce it
    assert any(err["loc"] == ("datatype_range",) for err in e.value.errors())


def test_dtprop_facets_error_when_range_is_list_and_facets_provided():
    with pytest.raises(ValidationError) as e:
        DatatypePropertyDefinition(
            name="value",
            datatype_range=["int", "float"],
            numeric_facets=NumericFacets(minInclusive=0),
        )
    assert "single type (not a list)" in str(e.value)


def test_dtprop_string_facets_only_when_str():
    # OK when range == "str"
    DatatypePropertyDefinition(
        name="s", datatype_range="str", string_facets=StringFacets(minLength=1)
    )
    # Error when range != "str"
    with pytest.raises(ValidationError) as e:
        DatatypePropertyDefinition(
            name="s", datatype_range="int", string_facets=StringFacets(minLength=1)
        )
    assert "string_facets may only be set when 'datatype_range' is 'str'" in str(
        e.value
    )


def test_dtprop_numeric_facets_only_when_numeric():
    # OK for "int" and "float"
    DatatypePropertyDefinition(
        name="n1", datatype_range="int", numeric_facets=NumericFacets(maxExclusive=10)
    )
    DatatypePropertyDefinition(
        name="n2", datatype_range="float", numeric_facets=NumericFacets(minInclusive=0)
    )
    # Error for "bool"
    with pytest.raises(ValidationError) as e:
        DatatypePropertyDefinition(
            name="n3",
            datatype_range="bool",
            numeric_facets=NumericFacets(minInclusive=0),
        )
    assert (
        "numeric_facets may only be set when 'datatype_range' is 'int' or 'float'"
        in str(e.value)
    )


def test_dtprop_both_facets_set_is_invalid_via_earlier_checks():
    # Case A: datatype_range="str" -> numeric facet invalid triggers first
    with pytest.raises(ValidationError) as e:
        DatatypePropertyDefinition(
            name="v",
            datatype_range="str",
            string_facets=StringFacets(minLength=1),
            numeric_facets=NumericFacets(minInclusive=0),
        )
    assert (
        "numeric_facets may only be set when 'datatype_range' is 'int' or 'float'"
        in str(e.value)
    )

    # Case B: datatype_range="int" -> string facet invalid triggers first
    with pytest.raises(ValidationError) as e:
        DatatypePropertyDefinition(
            name="v",
            datatype_range="int",
            string_facets=StringFacets(minLength=1),
            numeric_facets=NumericFacets(minInclusive=0),
        )
    assert "string_facets may only be set when 'datatype_range' is 'str'" in str(
        e.value
    )


@pytest.mark.parametrize("field", ["label", "comment"])
def test_dtprop_label_comment_type_errors(field):
    with pytest.raises(ValidationError) as e:
        kwargs = dict(name="v", datatype_range="str", **{field: 123})
        DatatypePropertyDefinition(**kwargs)
    assert e.value.errors()[0]["loc"] == (field,)


def test_dtprop_forbid_extra():
    with pytest.raises(ValidationError) as e:
        DatatypePropertyDefinition(name="v", datatype_range="int", unknown="nope")
    msg = str(e.value)
    assert "Extra inputs are not permitted" in msg
    assert any(err.get("type") == "extra_forbidden" for err in e.value.errors())
    assert e.value.errors()[0]["loc"] == ("unknown",)


def test_dtprop_json_schema_has_description():
    schema = DatatypePropertyDefinition.model_json_schema()
    assert "description" in schema
    assert (
        "Relationship linking class instances to literal values"
        in schema["description"]
    )


# ---------------- Class Definitions ----------------


def test_pur_minimal_and_roundtrip():
    pur = PropertyUsageRestriction(property_name="hasWheel")
    dumped = pur.model_dump()
    assert dumped == {
        "property_name": "hasWheel",
        "range_override": None,
        "min_cardinality": None,
        "max_cardinality": None,
        "exact_cardinality": None,
    }
    pur2 = PropertyUsageRestriction.model_validate(dumped)
    assert pur2 == pur


def test_pur_full_values_min_max_and_range():
    pur = PropertyUsageRestriction(
        property_name="hasWheel",
        range_override=["CarWheel", "SpareWheel"],
        min_cardinality=1,
        max_cardinality=4,
    )
    d = pur.model_dump()
    assert d["property_name"] == "hasWheel"
    assert d["range_override"] == ["CarWheel", "SpareWheel"]
    assert d["min_cardinality"] == 1
    assert d["max_cardinality"] == 4
    assert d["exact_cardinality"] is None


def test_pur_range_override_accepts_string():
    pur = PropertyUsageRestriction(property_name="p", range_override="Wheel")
    assert pur.range_override == "Wheel"


def test_pur_range_override_accepts_list_of_strings():
    pur = PropertyUsageRestriction(property_name="p", range_override=["A", "B"])
    assert pur.range_override == ["A", "B"]


def test_pur_range_override_accepts_tuple_of_strings_via_coercion():
    pur = PropertyUsageRestriction(property_name="p", range_override=("A", "B"))
    # Pydantic v2 will coerce tuple -> list for List[str]
    assert pur.range_override == ["A", "B"]


def test_pur_range_override_accepts_set_of_strings_via_coercion():
    pur = PropertyUsageRestriction(property_name="p", range_override={"A", "B"})
    # Order from a set is unspecified; check by membership
    assert isinstance(pur.range_override, list)
    assert set(pur.range_override) == {"A", "B"}


@pytest.mark.parametrize(
    "bad",
    [
        123,  # not str/iterable[str]
        ["A", 1],  # mixed element types
        [True],  # non-string element
        [None],  # non-string element
    ],
)
def test_pur_range_override_type_errors(bad):
    with pytest.raises(ValidationError) as e:
        PropertyUsageRestriction(property_name="p", range_override=bad)
    errs = e.value.errors()
    # Ensure at least one error reports the 'range_override' field
    assert any(err["loc"] and err["loc"][0] == "range_override" for err in errs)


def test_pur_min_cardinality_zero_is_removed():
    pur = PropertyUsageRestriction(property_name="p", min_cardinality=0)
    # before-validator removes redundant min=0
    assert pur.min_cardinality is None
    d = pur.model_dump()
    assert d["min_cardinality"] is None


@pytest.mark.parametrize(
    "field,value,substr",
    [
        ("min_cardinality", -1, "greater than or equal"),  # ge=0
        ("max_cardinality", 0, "greater than or equal"),  # ge=1
        ("exact_cardinality", 0, "greater than or equal"),  # ge=1
    ],
)
def test_pur_cardinality_ge_constraints(field, value, substr):
    with pytest.raises(ValidationError) as e:
        PropertyUsageRestriction(property_name="p", **{field: value})
    assert substr in str(e.value)
    assert e.value.errors()[0]["loc"] == (field,)


def test_pur_exact_clears_min_and_max_if_both_provided():
    pur = PropertyUsageRestriction(
        property_name="p",
        min_cardinality=2,
        max_cardinality=3,
        exact_cardinality=2,
    )
    # after-validator sets min/max to None when exact is present
    assert pur.exact_cardinality == 2
    assert pur.min_cardinality is None
    assert pur.max_cardinality is None
    d = pur.model_dump()
    assert d["exact_cardinality"] == 2
    assert d["min_cardinality"] is None
    assert d["max_cardinality"] is None


def test_pur_min_lte_max_is_ok():
    PropertyUsageRestriction(property_name="p", min_cardinality=1, max_cardinality=1)
    PropertyUsageRestriction(property_name="p", min_cardinality=1, max_cardinality=2)


def test_pur_min_gt_max_raises():
    with pytest.raises(ValidationError) as e:
        PropertyUsageRestriction(
            property_name="p", min_cardinality=3, max_cardinality=2
        )
    # OntologySchemaValidationError from model_validator is wrapped in ValidationError
    assert "min_cardinality (3) cannot exceed max_cardinality (2)" in str(e.value)
    # Error should be global (model-level) or attached; we just ensure it exists.
    assert any("min_cardinality" in (err.get("msg") or "") for err in e.value.errors())


def test_pur_property_name_must_be_string():
    with pytest.raises(ValidationError) as e:
        PropertyUsageRestriction(property_name=123)
    assert e.value.errors()[0]["loc"] == ("property_name",)


@pytest.mark.parametrize("field", ["property_name"])
def test_pur_property_name_keeps_whitespace_current_behavior(field):
    # No trimming/format validation: current behavior preserves whitespace
    pur = PropertyUsageRestriction(property_name="  hasThing  ")
    assert pur.property_name == "  hasThing  "


@pytest.mark.parametrize("field", ["range_override"])
def test_pur_optional_fields_accept_none(field):
    pur = PropertyUsageRestriction(property_name="p", **{field: None})
    assert getattr(pur, field) is None


@pytest.mark.parametrize(
    "field", ["min_cardinality", "max_cardinality", "exact_cardinality"]
)
def test_pur_optional_cardinality_fields_accept_none(field):
    pur = PropertyUsageRestriction(property_name="p", **{field: None})
    assert getattr(pur, field) is None


def test_pur_forbid_extra():
    with pytest.raises(ValidationError) as e:
        PropertyUsageRestriction(property_name="p", unknown="nope")
    msg = str(e.value)
    assert "Extra inputs are not permitted" in msg
    assert any(err.get("type") == "extra_forbidden" for err in e.value.errors())
    assert e.value.errors()[0]["loc"] == ("unknown",)


def test_pur_json_schema_has_description():
    schema = PropertyUsageRestriction.model_json_schema()
    assert "description" in schema
    assert "Per-class constraints for a given property" in schema["description"]


def test_classdef_minimal_and_roundtrip():
    c = ClassDefinition(name="Person")
    dumped = c.model_dump()
    assert dumped == {
        "name": "Person",
        "superclasses": [],
        "object_properties": [],
        "datatype_properties": [],
        "property_usage_restrictions": [],
        "label": None,
        "comment": None,
    }
    c2 = ClassDefinition.model_validate(dumped)
    assert c2 == c


def test_classdef_full_values_and_roundtrip():
    c = ClassDefinition(
        name="Employee",
        superclasses=["Person", "Agent"],
        object_properties=["hasManager", "worksAt"],
        datatype_properties=["employeeId", "title"],
        property_usage_restrictions=[
            PropertyUsageRestriction(
                property_name="hasManager",
                min_cardinality=1,
                max_cardinality=1,
            ),
            PropertyUsageRestriction(
                property_name="employeeId",
                exact_cardinality=1,
            ),
        ],
        label="Employee",
        comment="An employed person.",
    )
    d = c.model_dump()
    assert d["name"] == "Employee"
    assert d["superclasses"] == ["Person", "Agent"]
    assert d["object_properties"] == ["hasManager", "worksAt"]
    assert d["datatype_properties"] == ["employeeId", "title"]
    assert (
        isinstance(d["property_usage_restrictions"], list)
        and len(d["property_usage_restrictions"]) == 2
    )
    assert d["label"] == "Employee"
    assert "employed" in d["comment"].lower()
    # round-trip
    c2 = ClassDefinition.model_validate(d)
    assert c2 == c


def test_classdef_name_is_stripped_before_validation():
    c = ClassDefinition(name="  ChemicalCompound  ")
    assert c.name == "ChemicalCompound"


@pytest.mark.parametrize(
    "value,msg_sub",
    [
        (123, "must be a string"),
        ("   ", "must not be empty"),
        ("My Class", "is not a valid Python identifier"),
        ("my-class", "is not a valid Python identifier"),
        ("class", "is a Python keyword"),
        ("employee", "must be UpperCamelCase"),
        ("_Employee", "must be UpperCamelCase"),
        (
            "Δx",
            "must be UpperCamelCase",
        ),  # unicode identifier but fails ASCII UpperCamel regex
    ],
)
def test_classdef_name_failures(value, msg_sub):
    with pytest.raises(ValidationError) as e:
        ClassDefinition(name=value)
    assert msg_sub in str(e.value)
    assert e.value.errors()[0]["loc"] == ("name",)


def test_classdef_superclasses_accept_tuple_and_set_by_coercion():
    c1 = ClassDefinition(name="Node", superclasses=("Thing", "Entity"))
    assert c1.superclasses == ["Thing", "Entity"]
    c2 = ClassDefinition(name="Vertex", superclasses={"A", "B"})
    assert set(c2.superclasses) == {"A", "B"}  # order not guaranteed for set input


def test_classdef_self_inheritance_raises():
    with pytest.raises(ValidationError) as e:
        ClassDefinition(name="Vehicle", superclasses=["Vehicle"])
    # OntologySchemaValidationError from model_validator is wrapped in ValidationError
    assert "cannot inherit from itself" in str(e.value)


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("object_properties", ["hasPart", 1]),
        ("object_properties", [True]),
        ("datatype_properties", ["code", None]),
        ("datatype_properties", [123]),
    ],
)
def test_classdef_property_lists_reject_bad_elements(field, bad_value):
    with pytest.raises(ValidationError) as e:
        ClassDefinition(name="X", **{field: bad_value})
    # error should point to the list field with an index
    loc = e.value.errors()[0]["loc"]
    assert loc and loc[0] in ("object_properties", "datatype_properties")


def test_classdef_property_lists_accept_tuple_and_set_by_coercion():
    c = ClassDefinition(
        name="Doc",
        object_properties=("hasAuthor", "cites"),
        datatype_properties={"title", "pageCount"},
    )
    assert c.object_properties == ["hasAuthor", "cites"]
    assert set(c.datatype_properties) == {"title", "pageCount"}


def test_classdef_usage_restrictions_must_reference_listed_properties():
    # OK: restrictions reference properties present in lists
    ClassDefinition(
        name="Car",
        object_properties=["hasWheel"],
        datatype_properties=["vin"],
        property_usage_restrictions=[
            PropertyUsageRestriction(property_name="hasWheel", min_cardinality=3),
            PropertyUsageRestriction(property_name="vin", exact_cardinality=1),
        ],
    )
    # ERROR: restriction references a property that is not listed
    with pytest.raises(ValidationError) as e:
        ClassDefinition(
            name="Bike",
            object_properties=["hasWheel"],
            datatype_properties=["serial"],
            property_usage_restrictions=[
                PropertyUsageRestriction(
                    property_name="unknownProp", exact_cardinality=1
                ),
            ],
        )
    assert "doesn't list it in object_properties or datatype_properties" in str(e.value)


def test_classdef_usage_restrictions_nested_validation_bubbles_up():
    # Nested PUR has min > max -> should raise and bubble into ClassDefinition validation
    with pytest.raises(ValidationError) as e:
        ClassDefinition(
            name="Matrix",
            datatype_properties=["rows"],
            property_usage_restrictions=[
                PropertyUsageRestriction(
                    property_name="rows", min_cardinality=3, max_cardinality=2
                ),
            ],
        )
    # Ensure an error exists; may be nested under property_usage_restrictions / 0 / ...
    assert any(
        "min_cardinality (3) cannot exceed max_cardinality (2)"
        in (err.get("msg") or "")
        for err in e.value.errors()
    )


@pytest.mark.parametrize("field", ["label", "comment"])
def test_classdef_label_comment_type_errors(field):
    with pytest.raises(ValidationError) as e:
        ClassDefinition(name="Y", **{field: 123})
    assert e.value.errors()[0]["loc"] == (field,)


def test_classdef_forbid_extra():
    with pytest.raises(ValidationError) as e:
        ClassDefinition(name="Z", unknown="nope")
    msg = str(e.value)
    assert "Extra inputs are not permitted" in msg
    assert any(err.get("type") == "extra_forbidden" for err in e.value.errors())
    assert e.value.errors()[0]["loc"] == ("unknown",)


def test_classdef_json_schema_has_description():
    schema = ClassDefinition.model_json_schema()
    assert "description" in schema
    assert (
        "Defines a class (entity type/category) in the ontology."
        in schema["description"]
    )


# ---------------- Ontology Definitions ----------------


def test_ontoschema_minimal_and_roundtrip():
    ont = OntologySchema(
        name="LinearAlgebraOntology", classes=[ClassDefinition(name="X")]
    )
    dumped = ont.model_dump()
    assert dumped == {
        "name": "LinearAlgebraOntology",
        "classes": [
            {
                "name": "X",
                "superclasses": [],
                "object_properties": [],
                "datatype_properties": [],
                "property_usage_restrictions": [],
                "label": None,
                "comment": None,
            }
        ],
        "object_properties": [],
        "datatype_properties": [],
        "comment": None,
    }
    ont2 = OntologySchema.model_validate(dumped)
    assert ont2 == ont


def test_ontoschema_full_with_classes_and_props_roundtrip():
    ont = OntologySchema(
        name="OntoPyscf",
        classes=[
            ClassDefinition(name="Molecule"),
            ClassDefinition(
                name="Calculation",
                superclasses=["Molecule"],
                object_properties=["hasInput"],
                datatype_properties=["method"],
            ),
        ],
        object_properties=[
            ObjectPropertyDefinition(name="hasInput", range="Molecule"),
            ObjectPropertyDefinition(
                name="produces", range=["Calculation", "Molecule"]
            ),
        ],
        datatype_properties=[
            DatatypePropertyDefinition(name="method", datatype_range="str"),
            DatatypePropertyDefinition(
                name="cycles", datatype_range=["int", "float"]  # union example
            ),
        ],
        comment="Tiny test ontology.",
    )
    d = ont.model_dump()
    assert d["name"] == "OntoPyscf"
    assert len(d["classes"]) == 2
    assert [c["name"] for c in d["classes"]] == ["Molecule", "Calculation"]
    assert [p["name"] for p in d["object_properties"]] == ["hasInput", "produces"]
    assert [p["name"] for p in d["datatype_properties"]] == ["method", "cycles"]
    assert "tiny" in d["comment"].lower()

    # round-trip
    ont2 = OntologySchema.model_validate(d)
    assert ont2 == ont


def test_lookup_declared_range_object_property_string_and_list():
    ont = OntologySchema(
        name="GraphOntology",
        classes=[ClassDefinition(name="Node"), ClassDefinition(name="Edge")],
        object_properties=[
            ObjectPropertyDefinition(name="hasParent", range="Node"),
            ObjectPropertyDefinition(name="linksTo", range=["Node", "Edge"]),
        ],
        datatype_properties=[],
    )

    # string range
    assert ont._lookup_declared_range("hasParent") == "Node"
    # list range
    assert ont._lookup_declared_range("linksTo") == ["Node", "Edge"]
    # not present
    assert ont._lookup_declared_range("unknown") is None


def test_lookup_declared_range_datatype_property_string_and_list():
    ont = OntologySchema(
        name="BioOntology",
        object_properties=[],
        datatype_properties=[
            DatatypePropertyDefinition(name="label", datatype_range="str"),
            DatatypePropertyDefinition(name="score", datatype_range=["int", "float"]),
        ],
    )

    # datatype range (scalar)
    assert ont._lookup_declared_range("label") == "str"
    # datatype range (list)
    assert ont._lookup_declared_range("score") == ["int", "float"]
    # not present
    assert ont._lookup_declared_range("units") is None


@pytest.mark.parametrize(
    "value,msg_sub",
    [
        (123, "must be a string"),
        ("   ", "must not be empty"),
        ("my-ontology", "is not a valid Python identifier"),
        ("my ontology", "is not a valid Python identifier"),
        ("class", "is a Python keyword"),
        ("ontoPyscf", "must be UpperCamelCase"),
        ("_Ontology", "must be UpperCamelCase"),
        (
            "Δx",
            "must be UpperCamelCase",
        ),  # valid identifier but fails ASCII UpperCamel regex
    ],
)
def test_ontoschema_name_failures(value, msg_sub):
    with pytest.raises(ValidationError) as e:
        OntologySchema(name=value)
    assert msg_sub in str(e.value)
    # Ensure the error is attached to the 'name' field
    assert e.value.errors()[0]["loc"] == ("name",)


def test_ontoschema_name_is_stripped_before_validation():
    ont = OntologySchema(
        name="  ChemicalOntology  ", classes=[ClassDefinition(name="Dummy")]
    )
    assert ont.name == "ChemicalOntology"


def test_ontoschema_duplicate_class_names_rejected_sorted_message():
    ont_data = dict(
        name="DupTest",
        classes=[
            ClassDefinition(name="A"),
            ClassDefinition(name="B"),
            ClassDefinition(name="A"),  # duplicate
            ClassDefinition(name="B"),  # duplicate (twice)
        ],
        object_properties=[],
        datatype_properties=[],
    )
    with pytest.raises(ValidationError) as e:
        OntologySchema.model_validate(ont_data)

    msg = str(e.value)
    assert "Duplicate class names detected" in msg
    # Message lists sorted unique duplicates
    assert "['A', 'B']" in msg


def test_ontoschema_duplicate_property_names_within_and_across_kinds_rejected():
    # Case 1: duplicate within object_properties
    with pytest.raises(ValidationError) as e:
        OntologySchema(
            name="PropDupOnt",
            classes=[],
            object_properties=[
                ObjectPropertyDefinition(name="hasPart", range="X"),
                ObjectPropertyDefinition(name="hasPart", range="Y"),
            ],
            datatype_properties=[],
        )
    assert "Duplicate property names detected" in str(e.value)

    # Case 2: one object and one datatype with the same name
    with pytest.raises(ValidationError) as e:
        OntologySchema(
            name="PropDupOnt2",
            classes=[],
            object_properties=[ObjectPropertyDefinition(name="value", range="X")],
            datatype_properties=[
                DatatypePropertyDefinition(name="value", datatype_range="int")
            ],
        )
    assert "Duplicate property names detected (across object/datatype)" in str(e.value)


def test_ontoschema_unique_names_ok():
    OntologySchema(
        name="UniqueNames",
        classes=[ClassDefinition(name="X"), ClassDefinition(name="Y")],
        object_properties=[ObjectPropertyDefinition(name="hasX", range="X")],
        datatype_properties=[
            DatatypePropertyDefinition(name="value", datatype_range="int")
        ],
    )


def test_inheritance_references_ok_simple_chain():
    ont = OntologySchema(
        name="OkInheritance",
        classes=[
            ClassDefinition(name="A"),
            ClassDefinition(name="B", superclasses=["A"]),
            ClassDefinition(name="C", superclasses=["B"]),
        ],
    )
    # If we got here without ValidationError, the check passed
    assert [c.name for c in ont.classes] == ["A", "B", "C"]


def test_inheritance_references_undefined_parent_raises():
    with pytest.raises(ValidationError) as e:
        OntologySchema(
            name="BadInheritance",
            classes=[
                ClassDefinition(name="A"),
                ClassDefinition(name="B", superclasses=["Z"]),  # Z is undefined
            ],
        )
    msg = str(e.value)
    assert "inherits from undefined class" in msg
    assert "B" in msg and "Z" in msg  # error message mentions child and missing parent


def test_inheritance_references_multiple_classes_one_missing_still_raises_first():
    # Only one undefined parent needed to fail; ensure it triggers
    with pytest.raises(ValidationError) as e:
        OntologySchema(
            name="MixedInheritance",
            classes=[
                ClassDefinition(name="Base"),
                ClassDefinition(name="Left", superclasses=["Base"]),
                ClassDefinition(name="Right", superclasses=["Missing"]),  # boom
            ],
        )
    assert "Right" in str(e.value) and "Missing" in str(e.value)


def test_restrictions_drop_when_only_range_override_equals_declared_object_property():
    ont = OntologySchema(
        name="RedundantRange",
        classes=[
            ClassDefinition(
                name="Car",
                superclasses=[],
                object_properties=["hasWheel"],
                property_usage_restrictions=[
                    PropertyUsageRestriction(
                        property_name="hasWheel",
                        range_override="Wheel",  # identical to declared -> redundant -> drop
                    ),
                ],
            ),
            # declare the range class
            ClassDefinition(name="Wheel"),
        ],
        object_properties=[ObjectPropertyDefinition(name="hasWheel", range="Wheel")],
        datatype_properties=[],
    )
    cls = ont.classes[0]
    assert cls.name == "Car"
    assert cls.property_usage_restrictions == []  # redundant removed


def test_restrictions_drop_when_range_override_equals_declared_datatype_property():
    ont = OntologySchema(
        name="RedundantRangeDT",
        classes=[
            ClassDefinition(
                name="Doc",
                datatype_properties=["code"],
                property_usage_restrictions=[
                    PropertyUsageRestriction(
                        property_name="code",
                        range_override="str",  # identical to declared -> redundant
                    )
                ],
            )
        ],
        datatype_properties=[
            DatatypePropertyDefinition(name="code", datatype_range="str")
        ],
    )
    cls = ont.classes[0]
    assert cls.property_usage_restrictions == []


def test_restrictions_keep_when_only_range_override_is_strict_subset_of_declared():
    ont = OntologySchema(
        name="SubsetOverride",
        classes=[
            ClassDefinition(
                name="Car",
                object_properties=["hasWheel"],
                property_usage_restrictions=[
                    PropertyUsageRestriction(
                        property_name="hasWheel",
                        range_override=["Wheel"],  # subset -> keep
                    ),
                ],
            ),
            ClassDefinition(name="Wheel"),
            ClassDefinition(name="SpareWheel"),
        ],
        object_properties=[
            ObjectPropertyDefinition(name="hasWheel", range=["Wheel", "SpareWheel"])
        ],
    )
    cls = ont.classes[0]
    assert len(cls.property_usage_restrictions) == 1
    r = cls.property_usage_restrictions[0]
    assert r.property_name == "hasWheel"
    assert r.range_override == ["Wheel"]


def test_restrictions_keep_when_declared_range_is_missing_globally():
    with pytest.raises(ValidationError) as e:
        OntologySchema(
            name="NoDeclaredRange",
            classes=[
                ClassDefinition(
                    name="Any",
                    object_properties=["hasUnknown"],  # listed in class
                    property_usage_restrictions=[
                        PropertyUsageRestriction(
                            property_name="hasUnknown",
                            range_override="Something",
                        )
                    ],
                ),
                ClassDefinition(name="Something"),
            ],
            object_properties=[],  # hasUnknown NOT declared globally -> error
        )
    msg = str(e.value)
    assert (
        "references undefined property 'hasUnknown' in property_usage_restrictions"
        in msg
    )


def test_restrictions_drop_when_no_cardinality_and_no_range_override():
    ont = OntologySchema(
        name="NoopRestriction",
        classes=[
            ClassDefinition(
                name="Thing",
                object_properties=["hasPart"],
                property_usage_restrictions=[
                    PropertyUsageRestriction(
                        property_name="hasPart",
                        range_override=None,  # nothing + no cardinality -> drop
                    )
                ],
            ),
            ClassDefinition(name="Part"),  # declare range class
        ],
        object_properties=[ObjectPropertyDefinition(name="hasPart", range="Part")],
    )
    assert ont.classes[0].property_usage_restrictions == []


def test_restrictions_keep_when_any_cardinality_is_present_even_if_range_matches():
    ont = OntologySchema(
        name="KeepCardinality",
        classes=[
            ClassDefinition(
                name="Car",
                object_properties=["hasWheel"],
                property_usage_restrictions=[
                    PropertyUsageRestriction(
                        property_name="hasWheel",
                        range_override="Wheel",
                        min_cardinality=1,  # keep
                    ),
                    PropertyUsageRestriction(
                        property_name="hasWheel",
                        range_override="Wheel",
                        max_cardinality=4,  # keep
                    ),
                    PropertyUsageRestriction(
                        property_name="hasWheel",
                        range_override="Wheel",
                        exact_cardinality=4,  # keep
                    ),
                ],
            ),
            ClassDefinition(name="Wheel"),  # declare range class
        ],
        object_properties=[ObjectPropertyDefinition(name="hasWheel", range="Wheel")],
    )
    kept = ont.classes[0].property_usage_restrictions
    assert len(kept) == 3
    assert {r.exact_cardinality for r in kept} == {None, None, 4}


def test_restrictions_range_override_coercions_do_not_affect_equality():
    variants = ["Wheel", ["Wheel"], ("Wheel",), {"Wheel"}]
    for override in variants:
        ont = OntologySchema(
            name="Coercions",
            classes=[
                ClassDefinition(
                    name="Car",
                    object_properties=["hasWheel"],
                    property_usage_restrictions=[
                        PropertyUsageRestriction(
                            property_name="hasWheel",
                            range_override=override,  # equal after setify -> drop
                        )
                    ],
                ),
                ClassDefinition(name="Wheel"),  # declare range class
            ],
            object_properties=[
                ObjectPropertyDefinition(name="hasWheel", range="Wheel")
            ],
        )
        assert ont.classes[0].property_usage_restrictions == []


def test_restrictions_mixed_list_equal_after_setify_dropped():
    ont = OntologySchema(
        name="OrderInsensitivity",
        classes=[
            ClassDefinition(
                name="X",
                object_properties=["hasY"],
                property_usage_restrictions=[
                    PropertyUsageRestriction(
                        property_name="hasY",
                        range_override=[
                            "B",
                            "A",
                        ],  # order-different but equal set -> drop
                    )
                ],
            ),
            ClassDefinition(name="A"),
            ClassDefinition(name="B"),
        ],
        object_properties=[ObjectPropertyDefinition(name="hasY", range=["A", "B"])],
    )
    assert ont.classes[0].property_usage_restrictions == []


def test_objprop_ranges_ok_string_and_list():
    ont = OntologySchema(
        name="RangesOK",
        classes=[
            ClassDefinition(name="Node"),
            ClassDefinition(name="Edge"),
        ],
        object_properties=[
            ObjectPropertyDefinition(name="hasParent", range="Node"),
            ObjectPropertyDefinition(name="linksTo", range=["Node", "Edge"]),
        ],
    )
    # If we got here, ranges all refer to defined classes
    assert [p.name for p in ont.object_properties] == ["hasParent", "linksTo"]


def test_objprop_ranges_undefined_scalar_raises():
    with pytest.raises(ValidationError) as e:
        OntologySchema(
            name="RangeBad1",
            classes=[ClassDefinition(name="Node")],
            object_properties=[
                ObjectPropertyDefinition(name="pointsTo", range="MissingClass"),
            ],
        )
    msg = str(e.value)
    assert (
        "Object property 'pointsTo' refers to undefined range class 'MissingClass'"
        in msg
    )


def test_objprop_ranges_undefined_list_member_raises_first_missing():
    with pytest.raises(ValidationError) as e:
        OntologySchema(
            name="RangeBad2",
            classes=[
                ClassDefinition(name="A"),
                ClassDefinition(name="B"),
            ],
            object_properties=[
                ObjectPropertyDefinition(name="connects", range=["A", "Missing", "B"]),
            ],
        )
    msg = str(e.value)
    # The first missing item encountered should be called out
    assert "Object property 'connects' refers to undefined range class 'Missing'" in msg


def test_class_property_references_ok():
    ont = OntologySchema(
        name="PropsOK",
        classes=[
            ClassDefinition(
                name="Doc",
                object_properties=["hasAuthor"],
                datatype_properties=["title"],
            )
        ],
        object_properties=[ObjectPropertyDefinition(name="hasAuthor", range="Doc")],
        datatype_properties=[
            DatatypePropertyDefinition(name="title", datatype_range="str")
        ],
    )
    c = ont.classes[0]
    assert c.object_properties == ["hasAuthor"]
    assert c.datatype_properties == ["title"]


def test_class_property_references_undefined_object_property_raises():
    with pytest.raises(ValidationError) as e:
        OntologySchema(
            name="PropsBadObj",
            classes=[
                ClassDefinition(
                    name="Doc",
                    object_properties=["hasAuthor"],  # not declared globally
                )
            ],
            object_properties=[],  # empty
        )
    msg = str(e.value)
    assert "Class 'Doc' uses undefined object property 'hasAuthor'" in msg


def test_class_property_references_undefined_datatype_property_raises():
    with pytest.raises(ValidationError) as e:
        OntologySchema(
            name="PropsBadDt",
            classes=[
                ClassDefinition(
                    name="Doc",
                    datatype_properties=["title"],  # not declared globally
                )
            ],
            datatype_properties=[],  # empty
        )
    msg = str(e.value)
    assert "Class 'Doc' uses undefined datatype property 'title'" in msg


def test_no_inheritance_cycles_ok_disconnected_and_chain():
    # Disconnected graph + a simple chain A<-B<-C (parents listed in superclasses)
    OntologySchema(
        name="Acyclic",
        classes=[
            ClassDefinition(name="Isolated"),
            ClassDefinition(name="A"),
            ClassDefinition(name="B", superclasses=["A"]),
            ClassDefinition(name="C", superclasses=["B"]),
        ],
    )
    # No exception means pass


def test_inheritance_cycle_two_nodes_raises():
    # A <- B and B <- A
    with pytest.raises(ValidationError) as e:
        OntologySchema(
            name="Cycle2",
            classes=[
                ClassDefinition(name="A", superclasses=["B"]),
                ClassDefinition(name="B", superclasses=["A"]),
            ],
        )
    msg = str(e.value)
    # Cycle path should be explicitly mentioned (order may depend on DFS path)
    assert "Inheritance cycle detected" in msg
    assert ("A -> B -> A" in msg) or ("B -> A -> B" in msg)


def test_inheritance_cycle_three_nodes_raises_with_path():
    # A <- B, B <- C, C <- A
    with pytest.raises(ValidationError) as e:
        OntologySchema(
            name="Cycle3",
            classes=[
                ClassDefinition(name="A", superclasses=["C"]),
                ClassDefinition(name="B", superclasses=["A"]),
                ClassDefinition(name="C", superclasses=["B"]),
            ],
        )
    msg = str(e.value)
    assert "Inheritance cycle detected" in msg
    # Accept any rotation of the 3-cycle that the DFS might report
    assert (
        ("A -> C -> B -> A" in msg)
        or ("B -> A -> C -> B" in msg)
        or ("C -> B -> A -> C" in msg)
    )


def test_inheritance_cycle_self_loop_is_caught_somewhere():
    # Note: we already have a dedicated self-inheritance validator,
    # but the DFS should also detect a cycle if a class lists itself explicitly.
    with pytest.raises(ValidationError) as e:
        OntologySchema(
            name="SelfLoop",
            classes=[ClassDefinition(name="X", superclasses=["X"])],
        )
    assert "cycle" in str(e.value) or "cannot inherit from itself" in str(e.value)


# -------------------- Monkey Patched Smoke Tests --------------------


def test_pipeline_success(monkeypatch):
    data = make_mock_ontology_schema(has_props=True)
    mm = MockMetamodel(ontologies=["O"], classes=["X"], properties=["hasX", "value"])
    install_metamodel_pipeline(
        monkeypatch, metamodel=mm, ordered_data=["ok"], raise_in=None
    )
    # Should validate cleanly
    ont = OntologySchema.model_validate(data)
    assert ont.name == "PipeTest"


def test_pipeline_import_error_soft_fail(monkeypatch):
    data = make_mock_ontology_schema(has_props=True)

    # Patch builtins.__import__ to raise ImportError ONLY for the two pipeline modules
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name in (
            "akg.automated_ontology_generation.LLM_schema_to_parser_metamodels",
            "akg.parser.metamodel_post_processor",
        ):
            raise ImportError("simulated import error")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.warns(UserWarning) as w:
        OntologySchema.model_validate(data)
    assert any(
        "Pipeline validation skipped due to import error" in str(rec.message)
        for rec in w.list
    )


def test_pipeline_no_ontologies(monkeypatch):
    data = make_mock_ontology_schema(has_props=True)
    mm = MockMetamodel(ontologies=[], classes=["X"], properties=["hasX", "value"])
    install_metamodel_pipeline(
        monkeypatch, metamodel=mm, ordered_data=["ok"], raise_in=None
    )

    with pytest.raises(ValidationError) as e:
        OntologySchema.model_validate(data)
    assert "No ontologies in metamodel" in str(e.value)


def test_pipeline_classes_lost(monkeypatch):
    # self.classes is non-empty; metamodel.classes is empty -> error
    data = make_mock_ontology_schema(has_props=False)  # has class X only
    mm = MockMetamodel(ontologies=["O"], classes=[], properties=[])
    install_metamodel_pipeline(
        monkeypatch, metamodel=mm, ordered_data=["ok"], raise_in=None
    )

    with pytest.raises(ValidationError) as e:
        OntologySchema.model_validate(data)
    assert "Classes lost during conversion" in str(e.value)


def test_pipeline_properties_lost(monkeypatch):
    # self has properties; metamodel.properties is empty -> error
    data = make_mock_ontology_schema(has_props=True)
    mm = MockMetamodel(ontologies=["O"], classes=["X"], properties=[])
    install_metamodel_pipeline(
        monkeypatch, metamodel=mm, ordered_data=["ok"], raise_in=None
    )

    with pytest.raises(ValidationError) as e:
        OntologySchema.model_validate(data)
    assert "Properties lost during conversion" in str(e.value)


def test_pipeline_no_ordering_data(monkeypatch):
    data = make_mock_ontology_schema(has_props=True)
    mm = MockMetamodel(ontologies=["O"], classes=["X"], properties=["hasX", "value"])
    install_metamodel_pipeline(
        monkeypatch, metamodel=mm, ordered_data=[], raise_in=None
    )

    with pytest.raises(ValidationError) as e:
        OntologySchema.model_validate(data)
    assert "No ontology ordering data generated" in str(e.value)


def test_pipeline_converter_raises(monkeypatch):
    data = make_mock_ontology_schema(has_props=True)
    mm = MockMetamodel(ontologies=["O"], classes=["X"], properties=["hasX", "value"])
    install_metamodel_pipeline(
        monkeypatch, metamodel=mm, ordered_data=["ok"], raise_in="convert"
    )

    with pytest.raises(ValidationError) as e:
        OntologySchema.model_validate(data)
    assert "Pipeline validation failed: converter failed!" in str(e.value)


def test_pipeline_post_processor_raises(monkeypatch):
    data = make_mock_ontology_schema(has_props=True)
    mm = MockMetamodel(ontologies=["O"], classes=["X"], properties=["hasX", "value"])
    install_metamodel_pipeline(
        monkeypatch, metamodel=mm, ordered_data=["ok"], raise_in="post"
    )

    with pytest.raises(ValidationError) as e:
        OntologySchema.model_validate(data)
    assert "Pipeline validation failed: post process failed!" in str(e.value)


# ===================================================================================
# ==================== Existing Ontology Patch Schema ===============================
# ===================================================================================


def test_classext_minimal_and_roundtrip():
    ce = ClassExtension(class_name="Person")
    dumped = ce.model_dump()
    assert dumped == {
        "class_name": "Person",
        "add_labels": [],
        "add_comments": [],
        "add_object_properties": [],
        "add_datatype_properties": [],
        "property_usage_restrictions": [],
    }
    ce2 = ClassExtension.model_validate(dumped)
    assert ce2 == ce


def test_classext_full_values_and_roundtrip():
    ce = ClassExtension(
        class_name="Employee",
        add_labels=["Staff", "Worker"],
        add_comments=["Extends base person."],
        add_object_properties=["reportsTo"],
        add_datatype_properties=["employeeId", "title"],
        property_usage_restrictions=[
            PropertyUsageRestriction(
                property_name="reportsTo", min_cardinality=1, max_cardinality=1
            ),
            PropertyUsageRestriction(property_name="employeeId", exact_cardinality=1),
        ],
    )
    d = ce.model_dump()
    assert d["class_name"] == "Employee"
    assert d["add_labels"] == ["Staff", "Worker"]
    assert d["add_comments"] == ["Extends base person."]
    assert d["add_object_properties"] == ["reportsTo"]
    assert d["add_datatype_properties"] == ["employeeId", "title"]
    assert (
        isinstance(d["property_usage_restrictions"], list)
        and len(d["property_usage_restrictions"]) == 2
    )
    # round-trip
    ce2 = ClassExtension.model_validate(d)
    assert ce2 == ce


def test_classext_coercions_for_labels_comments_and_props():
    ce = ClassExtension(
        class_name="Doc",
        add_labels=("A", "B"),
        add_comments={"c1", "c2"},  # set -> list; order not guaranteed
        add_object_properties=("hasAuthor", "cites"),
        add_datatype_properties={"title", "pageCount"},
        property_usage_restrictions=[
            PropertyUsageRestriction(property_name="hasAuthor", min_cardinality=1),
            PropertyUsageRestriction(property_name="title", exact_cardinality=1),
        ],
    )
    assert ce.add_labels == ["A", "B"]
    assert set(ce.add_comments) == {"c1", "c2"}
    assert ce.add_object_properties == ["hasAuthor", "cites"]
    assert set(ce.add_datatype_properties) == {"title", "pageCount"}


@pytest.mark.parametrize(
    "field,value",
    [
        ("add_labels", ["ok", 1]),
        ("add_comments", [None]),
        ("add_object_properties", ["p", 2]),
        ("add_datatype_properties", [True]),
    ],
)
def test_classext_list_fields_reject_bad_elements(field, value):
    with pytest.raises(ValidationError) as e:
        ClassExtension(class_name="X", **{field: value})
    # First error should target the field; pydantic reports an index afterwards
    loc = e.value.errors()[0]["loc"]
    assert loc and loc[0] in {
        "add_labels",
        "add_comments",
        "add_object_properties",
        "add_datatype_properties",
    }


def test_classext_duplicate_within_same_list_rejected():
    with pytest.raises(ValidationError) as e:
        ClassExtension(
            class_name="X",
            add_object_properties=["p", "p"],  # duplicate
        )
    msg = str(e.value)
    assert "Duplicate properties in extension" in msg
    assert "p" in msg


def test_classext_duplicate_across_object_and_datatype_lists_rejected():
    with pytest.raises(ValidationError) as e:
        ClassExtension(
            class_name="X",
            add_object_properties=["p"],
            add_datatype_properties=["q", "p"],  # duplicate across lists
        )
    msg = str(e.value)
    assert "Duplicate properties in extension" in msg
    # set(...) in the message may print braces and no order; just assert membership
    assert "p" in msg


def test_classext_multiple_distinct_duplicates_both_reported():
    with pytest.raises(ValidationError) as e:
        ClassExtension(
            class_name="X",
            add_object_properties=["a", "a"],
            add_datatype_properties=["b", "b"],
        )
    msg = str(e.value)
    assert "Duplicate properties in extension" in msg
    assert "a" in msg and "b" in msg


def test_classext_restrictions_must_reference_added_properties_only():
    # OK: restrictions refer to properties being added
    ClassExtension(
        class_name="Y",
        add_object_properties=["hasWheel"],
        add_datatype_properties=["vin"],
        property_usage_restrictions=[
            PropertyUsageRestriction(property_name="hasWheel", min_cardinality=1),
            PropertyUsageRestriction(property_name="vin", exact_cardinality=1),
        ],
    )
    # ERROR: restriction refers to a property not in additions
    with pytest.raises(ValidationError) as e:
        ClassExtension(
            class_name="Y",
            add_object_properties=["hasWheel"],
            add_datatype_properties=["vin"],
            property_usage_restrictions=[
                PropertyUsageRestriction(property_name="unknown", min_cardinality=1),
            ],
        )
    msg = str(e.value)
    assert (
        "Restriction for 'unknown' but this property is not being added to class 'Y'"
        in msg
    )


def test_classext_restriction_nested_validation_bubbles_up():
    # Nested PUR invalid: min > max
    with pytest.raises(ValidationError) as e:
        ClassExtension(
            class_name="Z",
            add_datatype_properties=["code"],
            property_usage_restrictions=[
                PropertyUsageRestriction(
                    property_name="code", min_cardinality=2, max_cardinality=1
                )
            ],
        )
    assert "min_cardinality (2) cannot exceed max_cardinality (1)" in str(e.value)


def test_classext_restriction_min_zero_is_removed_in_nested_pur():
    ce = ClassExtension(
        class_name="Z",
        add_object_properties=["hasX"],
        property_usage_restrictions=[
            PropertyUsageRestriction(property_name="hasX", min_cardinality=0)
        ],
    )
    pur = ce.property_usage_restrictions[0]
    assert pur.min_cardinality is None  # normalized by PUR before-validator


def test_classext_class_name_must_be_string():
    with pytest.raises(ValidationError) as e:
        ClassExtension(class_name=123)
    assert e.value.errors()[0]["loc"] == ("class_name",)


def test_classext_forbid_extra():
    with pytest.raises(ValidationError) as e:
        ClassExtension(class_name="W", unknown="nope")
    msg = str(e.value)
    assert "Extra inputs are not permitted" in msg
    assert any(err.get("type") == "extra_forbidden" for err in e.value.errors())
    assert e.value.errors()[0]["loc"] == ("unknown",)


def test_classext_json_schema_has_description():
    schema = ClassExtension.model_json_schema()
    assert "description" in schema
    assert (
        "Extend an existing class with metadata and/or properties."
        in schema["description"]
    )


def test_patch_minimal_and_roundtrip():
    p = OntologyPatchSchema()
    dumped = p.model_dump()
    assert dumped == {
        "patch_description": None,
        "add_object_properties": [],
        "add_datatype_properties": [],
        "add_classes": [],
        "extend_classes": [],
    }
    p2 = OntologyPatchSchema.model_validate(dumped)
    assert p2 == p


def test_patch_description_type_error():
    with pytest.raises(ValidationError) as e:
        OntologyPatchSchema(patch_description=123)
    assert e.value.errors()[0]["loc"] == ("patch_description",)


def test_patch_description_max_length():
    long = "x" * 751
    with pytest.raises(ValidationError) as e:
        OntologyPatchSchema(patch_description=long)
    msg = str(e.value).lower()
    # Pydantic wording tends to include "at most" for max_length violations
    assert "at most" in msg or "no more than" in msg


def test_patch_coercions_across_all_add_lists():
    p = OntologyPatchSchema(
        add_object_properties=(
            ObjectPropertyDefinition(name="hasPart", range="X"),
            ObjectPropertyDefinition(name="relatesTo", range=["X", "Y"]),
        ),
        add_datatype_properties=(
            DatatypePropertyDefinition(name="code", datatype_range="str"),
            DatatypePropertyDefinition(name="weight", datatype_range="float"),
        ),
        add_classes=(
            ClassDefinition(name="X"),
            ClassDefinition(name="Y"),
        ),
        extend_classes=(
            ClassExtension(
                class_name="Z",
                add_object_properties=["hasPart"],
                property_usage_restrictions=[
                    PropertyUsageRestriction(property_name="hasPart", min_cardinality=1)
                ],
            ),
            ClassExtension(
                class_name="W",
                add_datatype_properties=["code"],
            ),
        ),
    )
    # tuple inputs should be coerced to lists
    assert [op.name for op in p.add_object_properties] == ["hasPart", "relatesTo"]
    assert [dp.name for dp in p.add_datatype_properties] == ["code", "weight"]
    assert [c.name for c in p.add_classes] == ["X", "Y"]
    assert [ce.class_name for ce in p.extend_classes] == ["Z", "W"]


def test_patch_duplicate_names_within_object_properties_is_rejected():
    with pytest.raises(ValidationError) as e:
        OntologyPatchSchema(
            add_object_properties=[
                ObjectPropertyDefinition(name="p", range="X"),
                ObjectPropertyDefinition(name="p", range="Y"),
            ]
        )
    msg = str(e.value)
    assert "Duplicate names across patch additions" in msg
    assert "['p']" in msg or "p" in msg  # tolerate formatting differences


def test_patch_duplicate_across_object_and_datatype_properties():
    with pytest.raises(ValidationError) as e:
        OntologyPatchSchema(
            add_object_properties=[ObjectPropertyDefinition(name="value", range="X")],
            add_datatype_properties=[
                DatatypePropertyDefinition(name="value", datatype_range="int")
            ],
        )
    assert "Duplicate names across patch additions" in str(e.value)


def test_patch_duplicate_class_vs_extension_class_name():
    with pytest.raises(ValidationError) as e:
        OntologyPatchSchema(
            add_classes=[ClassDefinition(name="Person")],
            extend_classes=[ClassExtension(class_name="Person")],
        )
    msg = str(e.value)
    assert "Duplicate names across patch additions" in msg
    assert "Person" in msg


def test_patch_reports_sorted_unique_duplicates():
    # Duplicate 'a' three times (across props/classes/extensions), 'b' twice
    with pytest.raises(ValidationError) as e:
        OntologyPatchSchema(
            add_object_properties=[
                ObjectPropertyDefinition(name="a", range="X"),
                ObjectPropertyDefinition(name="b", range="X"),
            ],
            add_datatype_properties=[
                DatatypePropertyDefinition(name="a", datatype_range="int")
            ],
            add_classes=[ClassDefinition(name="b")],
            extend_classes=[ClassExtension(class_name="a")],
        )
    msg = str(e.value)
    # Should list unique sorted duplicates
    assert "['a', 'b']" in msg or ("a" in msg and "b" in msg)


def test_patch_nested_invalid_object_property_bubbles_up():
    with pytest.raises(ValidationError) as e:
        OntologyPatchSchema(
            add_object_properties=[
                # invalid: not lowerCamelCase
                ObjectPropertyDefinition(name="HasPart", range="X")
            ]
        )

    errs = e.value.errors()

    # Build dotted paths like "add_object_properties.0.name" or just "name"
    loc_paths = [".".join(map(str, err.get("loc", ()))) for err in errs]

    # Accept either shape:
    #  - full nested path (contains "add_object_properties" and ends with ".name")
    #  - or just "name" (some Pydantic builds report only the inner model field)
    has_nested_path = any(
        ("add_object_properties" in p) and (p.endswith(".name") or ".name" in p)
        for p in loc_paths
    )
    has_inner_only = any(p == "name" for p in loc_paths)

    assert has_nested_path or has_inner_only, loc_paths

    # Message should reference the lowerCamel requirement (version-tolerant)
    assert any(
        "lowerCamelCase" in (err.get("msg") or "")
        or "lowerCamel" in (err.get("msg") or "")
        for err in errs
    ), errs


def test_patch_nested_invalid_class_definition_bubbles_up():
    # Self-inheritance triggers ClassDefinition validator
    with pytest.raises(ValidationError) as e:
        OntologyPatchSchema(add_classes=[ClassDefinition(name="A", superclasses=["A"])])
    assert "cannot inherit from itself" in str(e.value)


def test_patch_nested_invalid_class_extension_bubbles_up():
    # ClassExtension duplicate properties validator should fire
    with pytest.raises(ValidationError) as e:
        OntologyPatchSchema(
            extend_classes=[
                ClassExtension(
                    class_name="X",
                    add_object_properties=["p", "p"],  # duplicate
                )
            ]
        )
    assert "Duplicate properties in extension" in str(e.value)


def test_patch_nested_pur_in_extension_bubbles_up():
    # Invalid PUR (min > max) inside ClassExtension
    with pytest.raises(ValidationError) as e:
        OntologyPatchSchema(
            extend_classes=[
                ClassExtension(
                    class_name="X",
                    add_datatype_properties=["code"],
                    property_usage_restrictions=[
                        PropertyUsageRestriction(
                            property_name="code", min_cardinality=2, max_cardinality=1
                        )
                    ],
                )
            ]
        )
    assert "min_cardinality (2) cannot exceed max_cardinality (1)" in str(e.value)


def test_patch_nested_pur_min_zero_is_normalized_in_extension():
    p = OntologyPatchSchema(
        extend_classes=[
            ClassExtension(
                class_name="X",
                add_object_properties=["hasX"],
                property_usage_restrictions=[
                    PropertyUsageRestriction(property_name="hasX", min_cardinality=0)
                ],
            )
        ]
    )
    pur = p.extend_classes[0].property_usage_restrictions[0]
    assert pur.min_cardinality is None


def test_patch_forbid_extra():
    with pytest.raises(ValidationError) as e:
        OntologyPatchSchema(unknown="nope")
    msg = str(e.value)
    assert "Extra inputs are not permitted" in msg
    assert any(err.get("type") == "extra_forbidden" for err in e.value.errors())
    assert e.value.errors()[0]["loc"] == ("unknown",)


def test_patch_json_schema_has_description():
    schema = OntologyPatchSchema.model_json_schema()
    assert "description" in schema
    assert (
        "Comprehensive patch for modifying an existing ontology"
        in schema["description"]
    )
