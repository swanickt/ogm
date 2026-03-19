import collections
import math
from enum import Enum
from typing import (
    Annotated,
    Any,
    Dict,
    List,
    Literal,
    Optional,
    Self,
    Set,
    Tuple,
    Union,
    get_args,
    get_origin,
)

import pytest
import rdflib
from annotated_types import Gt, Le, Len, MaxLen, MinLen
from pydantic import Field
from pydantic import BaseModel
from pydantic.fields import FieldInfo
from pydantic import computed_field
from rdflib import URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

from grafico.akg.ogm import (
    BaseOntology,
    DatatypeProperty,
    GraphBaseModel,
)
from grafico.akg.ogm.exceptions import (
    FieldProcessingError,
    UnsupportedFieldTypeError,
)
from grafico.akg.ogm.utils import (
    EnumConstraint,
)
from grafico.akg.ogm import utils
from tests.grafico.akg.ogm.field_spec_test_helpers import (
    unpack_field_info_via_field_spec as unpack_field_info,
)

# ----------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------


def make_fieldinfo(annotation, **constraints):
    """Helper to create FieldInfo with metadata constraints."""
    metadata = []
    if "min_length" in constraints and "max_length" in constraints:
        if (
            constraints["min_length"] is not None
            and constraints["max_length"] is not None
        ):
            metadata.append(
                Len(
                    min_length=constraints["min_length"],
                    max_length=constraints["max_length"],
                )
            )
        elif constraints["min_length"] is not None:
            metadata.append(MinLen(min_length=constraints["min_length"]))
        elif constraints["max_length"] is not None:
            metadata.append(MaxLen(max_length=constraints["max_length"]))
    elif "min_length" in constraints and constraints["min_length"] is not None:
        metadata.append(MinLen(min_length=constraints["min_length"]))
    elif "max_length" in constraints and constraints["max_length"] is not None:
        metadata.append(MaxLen(max_length=constraints["max_length"]))

    fi = FieldInfo()
    fi.annotation = annotation
    fi.metadata = metadata
    return fi


class Colour(Enum):
    RED = "red"
    GREEN = "green"
    BLUE = "blue"


class DummyOntology(BaseOntology):
    pass


class Foo(GraphBaseModel):
    rdfs_isDefinedBy = DummyOntology
    id: int


class PydanticTestModel(GraphBaseModel):
    rdfs_isDefinedBy = DummyOntology
    # basic types
    basic_int: int
    basic_str: str
    basic_float: float
    basic_bool: bool
    basic_enum: Colour

    # container types
    list_int: List[int]
    set_float: Set[float]
    native_list_str: list[str]  # native Python list
    native_set_str: set[str]  # native Python set
    tuple_str_ellipsis: Tuple[str, ...]
    tuple_foo_ellipsis: Tuple[Foo, ...]
    collections_abc_sequence_str: collections.abc.Sequence[str]
    collections_abc_set_int: collections.abc.Set[int]

    # custom types
    foo_field: Foo
    list_foo: List[Foo]
    set_foo: Set[Foo]

    # annotated types
    annotated_int: Annotated[int, "some annotation"]
    annotated_list_str: Annotated[List[str], "list annotation"]
    annotated_union: Annotated[int | str, Field(gt=0)]
    annotated_union_int_none: Annotated[Union[int, None], Field(gt=0)]
    annotated_union_int_str_none: Annotated[int | str | None, Field(gt=0)]

    # nested annotated containers with constraints
    annotated_list_str_len: Annotated[List[str], Len(min_length=1, max_length=1)]
    annotated_optional_list_len: Annotated[
        Optional[List[str]], Len(min_length=0, max_length=5)
    ]

    # Optional / Union types
    optional_int: Optional[int]
    optional_list_str: Optional[List[str]]
    optional_union: Optional[int | str]
    union_int_str: Union[int, str]
    union_int_or_str: int | str
    union_int_none: Union[int, None] = Field(ge=0)
    union_int_str_none: Union[int, str, None]

    # tuple types that won't work yet
    tuple_int_str: Tuple[int, str]
    tuple_int_ellipsis: Tuple[int, ...]
    tuple_foo_str: Tuple[Foo, str]

    # dict-like types that won't work yet
    collections_abc_mapping_str_int: collections.abc.Mapping[str, int]
    complex_dict: Annotated[Optional[List[Dict[str, Union[int, str]]]], "complex"]

    # literal types
    literal_int: Literal[1, 2, 3]
    literal_str: Literal["example", "another"]
    literal_bool: Literal[True, False]

    # Any type (not supported yet)
    any_type: Any

    # Self type (not supported yet)
    self_type: Self


# ----------------------------------------------------------------------------------
# Basic type processing tests
# ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "annotation, expected_type, expected_card",
    [
        (int, int, (1, 1)),
        (str, str, (1, 1)),
        (float, float, (1, 1)),
        (bool, bool, (1, 1)),
        (Colour, Colour, (1, 1)),
        (Foo, Foo, (1, 1)),
    ],
)
def test_basic_types(annotation, expected_type, expected_card):
    """Test processing of basic primitive types, enums, and models."""
    fi = make_fieldinfo(annotation)
    resolved_type, min_card, max_card, constraint_metadata = unpack_field_info(
        "test_field", fi
    )

    assert resolved_type is expected_type
    assert (min_card, max_card) == expected_card


# ----------------------------------------------------------------------------------
# Optional and Union type tests
# ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "annotation, expected_type, expected_card",
    [
        (Optional[int], int, (0, 1)),
        (Optional[str], str, (0, 1)),
        (Optional[Foo], Foo, (0, 1)),
        (Union[int, None], int, (0, 1)),
        (Optional[Colour], Colour, (0, 1)),
    ],
)
def test_optional_types(annotation, expected_type, expected_card):
    """Test processing of Optional types."""
    fi = make_fieldinfo(annotation)
    resolved_type, min_card, max_card, constraint_metadata = unpack_field_info(
        "test_field", fi
    )

    assert resolved_type is expected_type
    assert (min_card, max_card) == expected_card


@pytest.mark.parametrize(
    "annotation, expected_args, expected_card",
    [
        (Union[int, str], {int, str}, (1, 1)),
        (Union[int, float], {int, float}, (1, 1)),
        (Union[str, Foo], {str, Foo}, (1, 1)),
        (Union[int, str, None], {int, str}, (0, 1)),
        (Union[Colour, str], {Colour, str}, (1, 1)),
    ],
)
def test_union_types(annotation, expected_args, expected_card):
    """Test processing of Union types."""
    fi = make_fieldinfo(annotation)
    resolved_type, min_card, max_card, constraint_metadata = unpack_field_info(
        "union_field", fi
    )

    assert get_origin(resolved_type) is Union
    assert set(get_args(resolved_type)) == expected_args
    assert (min_card, max_card) == expected_card


# ----------------------------------------------------------------------------------
# Container type tests
# ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "annotation, expected_type, expected_min, expected_max",
    [
        (list[str], str, 0, math.inf),
        (List[int], int, 0, math.inf),
        (List[float], float, 0, math.inf),
        (List[Foo], Foo, 0, math.inf),
        (set[int], int, 0, math.inf),
        (Set[str], str, 0, math.inf),
        (Set[Colour], Colour, 0, math.inf),
        (frozenset[int], int, 0, math.inf),
    ],
)
def test_container_types(annotation, expected_type, expected_min, expected_max):
    """Test processing of container types."""
    fi = make_fieldinfo(annotation)
    resolved_type, min_card, max_card, constraint_metadata = unpack_field_info(
        "container_field", fi
    )

    assert resolved_type is expected_type
    assert min_card == expected_min
    if math.isinf(expected_max):
        assert math.isinf(max_card)
    else:
        assert max_card == expected_max


@pytest.mark.xfail(
    raises=UnsupportedFieldTypeError,
    reason="TODO: add support for Tuple[int, str] and similar types",
)
@pytest.mark.parametrize(
    "annotation, expected_args, expected_card",
    [
        (Tuple[int, str], (int, str), (2, 2)),
        (Tuple[Foo, str], (Foo, str), (2, 2)),
        (Tuple[int, float], (int, float), (2, 2)),
        (Tuple[Colour, str], (Colour, str), (2, 2)),
    ],
)
def test_fixed_tuple_types(annotation, expected_args, expected_card):
    """Test processing of fixed-length tuple types."""
    fi = make_fieldinfo(annotation)
    resolved_type, min_card, max_card, constraint_metadata = unpack_field_info(
        "tuple_field", fi
    )

    assert get_origin(resolved_type) is tuple
    assert get_args(resolved_type) == expected_args
    assert (min_card, max_card) == expected_card


@pytest.mark.parametrize(
    "annotation, expected_type, expected_min, expected_max",
    [
        (Tuple[int, ...], int, 1, math.inf),
        (Tuple[str, ...], str, 1, math.inf),
        (Tuple[Foo, ...], Foo, 1, math.inf),
        (Tuple[Colour, ...], Colour, 1, math.inf),
    ],
)
def test_variable_tuple_types(annotation, expected_type, expected_min, expected_max):
    """Test processing of variable-length tuple types."""
    fi = make_fieldinfo(annotation)
    resolved_type, min_card, max_card, constraint_metadata = unpack_field_info(
        "tuple_var_field", fi
    )

    assert resolved_type is expected_type
    assert min_card == expected_min
    assert math.isinf(max_card)


# ----------------------------------------------------------------------------------
# Constraint processing tests
# ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "annotation, constraints, expected_type, expected_card",
    [
        (List[int], {"min_length": 1, "max_length": 5}, int, (1, 5)),
        (List[str], {"min_length": 2}, str, (2, math.inf)),
        (Set[int], {"max_length": 10}, int, (0, 10)),
        (List[Foo], {"min_length": 1, "max_length": 1}, Foo, (1, 1)),
        (Set[Colour], {"min_length": 3, "max_length": 7}, Colour, (3, 7)),
        (List[float], {"min_length": 0, "max_length": 100}, float, (0, 100)),
    ],
)
def test_length_constraints(annotation, constraints, expected_type, expected_card):
    """Test processing of length constraints."""
    fi = make_fieldinfo(annotation, **constraints)
    resolved_type, min_card, max_card, constraint_metadata = unpack_field_info(
        "constrained_field", fi
    )

    assert resolved_type is expected_type
    assert min_card == expected_card[0]
    if math.isinf(expected_card[1]):
        assert math.isinf(max_card)
    else:
        assert max_card == expected_card[1]


@pytest.mark.parametrize(
    "annotation, min_len, max_len",
    [
        (List[int], 10, 5),
        (Set[str], 15, 3),
        (List[Foo], 7, 2),
    ],
)
def test_conflicting_constraints(annotation, min_len, max_len):
    """Test handling of conflicting constraints."""
    fi = make_fieldinfo(annotation, min_length=min_len, max_length=max_len)

    with pytest.raises(FieldProcessingError, match="Invalid cardinality"):
        unpack_field_info("bad_field", fi)


# ----------------------------------------------------------------------------------
# Error handling tests
# ----------------------------------------------------------------------------------


class NotAModel:
    """Custom class that's not a Pydantic/GraphBase model."""

    pass


@pytest.mark.parametrize(
    "bad_annotation, error_message",
    [
        (NotAModel, "Unsupported type"),
        (object, "Unsupported type"),
        (type, "Unsupported type"),
        (lambda x: x, "Unsupported type"),
    ],
)
def test_unsupported_basic_types(bad_annotation, error_message):
    """Test error handling for unsupported basic types."""
    fi = make_fieldinfo(bad_annotation)

    with pytest.raises(FieldProcessingError, match=error_message):
        unpack_field_info("bad_field", fi)


@pytest.mark.parametrize(
    "container_type, error_message",
    [
        (list, "Unparameterised container type"),
        (set, "Unparameterised container type"),
        (tuple, "Unparameterised container type"),
    ],
)
def test_unparameterized_containers(container_type, error_message):
    """Test error handling for unparameterized container types."""
    fi = make_fieldinfo(container_type)

    with pytest.raises(FieldProcessingError, match=error_message):
        unpack_field_info("bad_field", fi)


@pytest.mark.xfail(
    raises=UnsupportedFieldTypeError,
    reason="TODO: add support for Dict and similar types",
)
@pytest.mark.parametrize(
    "dict_annotation",
    [
        Dict[str, int],
        Dict[str, Foo],
        List[Dict[str, int]],
        Set[Dict[int, str]],
        Optional[Dict[str, Colour]],
    ],
)
def test_dict_not_implemented(dict_annotation):
    """Test that Dict types raise UnsupportedFieldTypeError."""
    fi = make_fieldinfo(dict_annotation)

    with pytest.raises(UnsupportedFieldTypeError, match="dict type"):
        unpack_field_info("dict_field", fi)


@pytest.mark.xfail(
    raises=UnsupportedFieldTypeError,
    reason="TODO: add support for complex tuples",
)
@pytest.mark.parametrize(
    "complex_tuple_annotation",
    [
        Tuple[int, str, float],  # More than 2 elements
        Tuple[int, str, bool],
        Tuple[Foo, str, int, Colour],
    ],
)
def test_complex_tuple_not_implemented(complex_tuple_annotation):
    """Test that complex tuple types raise UnsupportedFieldTypeError."""
    fi = make_fieldinfo(complex_tuple_annotation)

    with pytest.raises(
        UnsupportedFieldTypeError,
        match="heterogeneous fixed-length tuple not supported; use homogeneous types",
    ):
        unpack_field_info("complex_tuple_field", fi)


@pytest.mark.parametrize(
    "union_annotation",
    [
        Union[None],
        type(None),  # Just None type
    ],
)
def test_union_with_only_none(union_annotation):
    """Test error handling for Union with only None."""
    fi = make_fieldinfo(union_annotation)

    with pytest.raises(FieldProcessingError):
        unpack_field_info("none_union_field", fi)


# ----------------------------------------------------------------------------------
# Special types tests
# ----------------------------------------------------------------------------------


@pytest.mark.xfail(
    raises=UnsupportedFieldTypeError,
    reason="TODO: add support for special types like Any, Self",
)
@pytest.mark.parametrize(
    "field_name, expected_type, expected_card",
    [
        ("any_type", Any, (0, math.inf)),
        ("self_type", Self, (1, 1)),
    ],
)
def test_special_types(field_name, expected_type, expected_card):
    """Test special non-Literal special types."""
    model = PydanticTestModel
    field_info = model.model_fields[field_name]
    resolved_type, min_card, max_card, constraint_metadata = unpack_field_info(
        field_name, field_info
    )

    assert resolved_type is expected_type
    assert min_card == expected_card[0]
    if math.isinf(expected_card[1]):
        assert math.isinf(max_card)
    else:
        assert max_card == expected_card[1]


def test_literal_field_processing_integration():
    """Ensure Literal[...] fields resolve to base type and carry EnumConstraint values."""
    model = PydanticTestModel
    for field_name, expected_type, expected_values in [
        ("literal_int", int, (1, 2, 3)),
        ("literal_str", str, ("example", "another")),
        ("literal_bool", bool, (True, False)),
    ]:
        fi = model.model_fields[field_name]
        resolved_type, min_card, max_card, constraint_metadata = unpack_field_info(
            field_name, fi
        )
        assert resolved_type is expected_type
        assert (min_card, max_card) == (1, 1)
        # find EnumConstraint and verify values
        enums = [c for c in constraint_metadata if isinstance(c, EnumConstraint)]
        assert enums, f"Expected EnumConstraint in metadata for {field_name}"
        assert tuple(enums[0].values) == tuple(expected_values)


def test_literal_bool_owl_export_and_instance_normalization():
    """Boolean Literal should export owl:oneOf with xsd:boolean and instances use xsd:boolean."""

    class BoolOnt(BaseOntology):
        base_url = "https://example.org/"
        namespace = "boolont"

    class HasFlag(DatatypeProperty):
        rdfs_isDefinedBy = BoolOnt

    @BoolOnt.irirefs(flag=HasFlag)
    class Flagged(GraphBaseModel):
        flag: Literal[True, False]

    # TBox: owl:oneOf with boolean typed literals
    g = BoolOnt.export_to_graph()
    # example:
    # <https://example.org/boolont/Flagged> a owl:Class ;
    #     rdfs:isDefinedBy <https://example.org/boolont> ;
    #     rdfs:subClassOf [ a owl:Restriction ;
    #             owl:onClass xsd:boolean ;
    #             owl:onProperty <https://example.org/boolont/hasFlag> ;
    #             owl:qualifiedCardinality "1"^^xsd:nonNegativeInteger ] .
    # <https://example.org/boolont/hasFlag> a owl:DatatypeProperty ;
    #     rdfs:domain <https://example.org/boolont/Flagged> ;
    #     rdfs:isDefinedBy <https://example.org/boolont> ;
    #     rdfs:range [ a rdfs:Datatype ;
    #             owl:oneOf ( true false ) ] .
    # <https://example.org/boolont> a owl:Ontology ;
    #     dc:date "2025-09-16T21:51:47.603808" .
    ranges = list(g.triples((URIRef(HasFlag.predicate_iri), RDFS.range, None)))
    assert len(ranges) == 1
    data_range = ranges[0][2]
    assert (data_range, OWL.oneOf, None) in g
    one_of_list = g.value(data_range, OWL.oneOf)
    # Collect all members of the list
    lst = []
    node = one_of_list
    while node and node != RDF.nil:
        lit = g.value(node, RDF.first)
        lst.append(lit)
        node = g.value(node, RDF.rest)
    assert set(lst) == {
        rdflib.Literal(True, datatype=XSD.boolean),
        rdflib.Literal(False, datatype=XSD.boolean),
    }

    # ABox: instance graph should carry xsd:boolean for booleans
    f = Flagged(flag=True)
    ig = f.graph()
    triples = list(
        ig.triples((URIRef(f.instance_iri), URIRef(HasFlag.predicate_iri), None))
    )
    assert len(triples) == 1
    lit = triples[0][2]
    assert isinstance(lit, rdflib.Literal)
    assert lit.datatype == XSD.boolean


def test_literal_owl_export_and_instance_normalization():
    """Define a minimal ontology with a Literal field and validate owl:oneOf and instance literal datatypes."""

    class LitOnt(BaseOntology):
        base_url = "https://example.org/"
        namespace = "litont"

    class HasStatus(DatatypeProperty):
        rdfs_isDefinedBy = LitOnt

    @LitOnt.irirefs(status=HasStatus)
    class Task(GraphBaseModel):
        rdfs_isDefinedBy = LitOnt
        status: Literal["pending", "done"]

    # TBox: expect owl:oneOf for HasStatus range
    g = LitOnt.export_to_graph()
    ranges = list(g.triples((URIRef(HasStatus.predicate_iri), RDFS.range, None)))
    assert len(ranges) == 1
    data_range = ranges[0][2]
    # Should be a data range with owl:oneOf list
    assert (data_range, OWL.oneOf, None) in g
    one_of_list = g.value(data_range, OWL.oneOf)
    # First element should be a typed literal of string, and list terminates at RDF.nil
    first_lit = g.value(one_of_list, RDF.first)
    assert isinstance(first_lit, rdflib.Literal)
    assert first_lit.datatype == XSD.string
    assert g.value(g.value(one_of_list, RDF.rest), RDF.first) in {
        rdflib.Literal("pending", datatype=XSD.string),
        rdflib.Literal("done", datatype=XSD.string),
    }

    # ABox: instance graph should carry explicit XSD datatypes for literals
    t = Task(status="pending")
    ig = t.graph()
    triples = list(
        ig.triples((URIRef(t.instance_iri), URIRef(HasStatus.predicate_iri), None))
    )
    assert len(triples) == 1
    lit = triples[0][2]
    assert isinstance(lit, rdflib.Literal)
    assert lit.datatype is None  # str is untyped in rdflib
    assert lit.value == "pending"


# ------------------------------------------------------------------------------
# Literal processing unit tests (moved from test_literal_processing.py)
# ------------------------------------------------------------------------------


def test_process_literal_annotation_basic():
    base_type, enum_constraint = utils.process_literal_annotation(Literal[1, 2, 3], "x")
    assert base_type is int
    assert tuple(enum_constraint.values) == (1, 2, 3)

    base_type, enum_constraint = utils.process_literal_annotation(
        Literal["a", "b"], "x"
    )
    assert base_type is str
    assert tuple(enum_constraint.values) == ("a", "b")

    base_type, enum_constraint = utils.process_literal_annotation(
        Literal[True, False], "x"
    )
    assert base_type is bool
    assert tuple(enum_constraint.values) == (True, False)

    base_type, enum_constraint = utils.process_literal_annotation(
        Literal[1.0, 2.5], "x"
    )
    assert base_type is float
    assert tuple(enum_constraint.values) == (1.0, 2.5)


def test_process_literal_annotation_heterogeneous_raises():
    with pytest.raises(Exception):
        utils.process_literal_annotation(Literal[1, "a"], "x")


class M(BaseModel):
    # Container-level Field with element-level Literal via Annotated
    tags: Annotated[list[Literal["x", "y"]], Field(min_length=1)]


def test_unpack_field_info_annotated_literal_merges_constraints():
    # Get FieldInfo from model
    field_info = M.model_fields["tags"]
    # Invoke unpack_field_info
    base_type, min_card, max_card, element_metadata = unpack_field_info(
        "tags", field_info
    )

    # Container is list[...] so base_type should resolve to element type (str)
    assert base_type is str
    # Container-level min_length=1 -> min_card should be at least 1
    assert min_card >= 1
    # Max card for list defaults to inf when not constrained
    assert max_card == float("inf")
    # Element metadata should include EnumConstraint with values ("x", "y")
    enums = [m for m in element_metadata if isinstance(m, EnumConstraint)]
    assert enums, "EnumConstraint not found in element metadata"
    assert tuple(enums[0].values) == ("x", "y")


# ----------------------------------------------------------------------------------
# Integration tests with real GraphBaseModel models
# ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field_name, expected_type, expected_card",
    [
        ("basic_int", int, (1, 1)),
        ("basic_str", str, (1, 1)),
        ("basic_float", float, (1, 1)),
        ("basic_bool", bool, (1, 1)),
        ("basic_enum", Colour, (1, 1)),
        ("list_int", int, (0, math.inf)),
        ("set_float", float, (0, math.inf)),
        ("native_list_str", str, (0, math.inf)),
        ("native_set_str", str, (0, math.inf)),
        ("tuple_int_ellipsis", int, (1, math.inf)),
        ("tuple_str_ellipsis", str, (1, math.inf)),
        ("tuple_foo_ellipsis", Foo, (1, math.inf)),
        ("collections_abc_sequence_str", str, (0, math.inf)),
        ("collections_abc_set_int", int, (0, math.inf)),
        ("foo_field", Foo, (1, 1)),
        ("list_foo", Foo, (0, math.inf)),
        ("set_foo", Foo, (0, math.inf)),
    ],
)
def test_basic_and_simple_container_types(field_name, expected_type, expected_card):
    """Test integration with actual Pydantic model fields."""
    model = PydanticTestModel
    field_info = model.model_fields[field_name]
    resolved_type, min_card, max_card, constraint_metadata = unpack_field_info(
        field_name, field_info
    )

    assert resolved_type is expected_type
    assert min_card == expected_card[0]
    if math.isinf(expected_card[1]):
        assert math.isinf(max_card)
    else:
        assert max_card == expected_card[1]


@pytest.mark.parametrize(
    "field_name, expected_type, expected_card",
    [
        ("annotated_int", int, (1, 1)),
        ("annotated_list_str", str, (0, math.inf)),
        ("annotated_union", Union[int, str], (1, 1)),
        ("annotated_union_int_none", int, (0, 1)),
        ("annotated_union_int_str_none", Union[int, str], (0, 1)),
        ("annotated_list_str_len", str, (1, 1)),
        ("annotated_optional_list_len", str, (0, 5)),
    ],
)
def test_annotated_types(field_name, expected_type, expected_card):
    """Test processing of Annotated types."""
    model = PydanticTestModel
    field_info = model.model_fields[field_name]
    resolved_type, min_card, max_card, constraint_metadata = unpack_field_info(
        field_name, field_info
    )
    # TODO NOTE: typing.Union alias identity can differ across a long full-suite run
    # even when the semantic type is the same. Use equality instead of identity here
    # to avoid brittle failures (see Python typing alias caching rules).
    assert resolved_type == expected_type
    assert min_card == expected_card[0]
    if math.isinf(expected_card[1]):
        assert math.isinf(max_card)
    else:
        assert max_card == expected_card[1]


@pytest.mark.parametrize(
    "field_name, expected_union_args, expected_card",
    [
        ("optional_int", int, (0, 1)),
        ("optional_list_str", str, (0, math.inf)),
        ("optional_union", Union[int, str], (0, 1)),
        ("union_int_str", Union[int, str], (1, 1)),
        ("union_int_or_str", Union[int, str], (1, 1)),
        ("union_int_none", int, (0, 1)),
        ("union_int_str_none", Union[int, str], (0, 1)),
    ],
)
def test_optional_and_union_fields(field_name, expected_union_args, expected_card):
    """Test Union fields from Pydantic model."""
    model = PydanticTestModel
    field_info = model.model_fields[field_name]
    resolved_type, min_card, max_card, constraint_metadata = unpack_field_info(
        field_name, field_info
    )
    print(f"Resolved type: {resolved_type}, min_card: {min_card}, max_card: {max_card}")

    assert resolved_type == expected_union_args
    assert (min_card, max_card) == expected_card


@pytest.mark.xfail(
    raises=UnsupportedFieldTypeError,
    reason="TODO: add support for complex tuple types",
)
@pytest.mark.parametrize(
    "field_name, expected_tuple_args, expected_card",
    [
        ("tuple_int_str", (int, str), (2, 2)),
        ("tuple_foo_str", (Foo, str), (2, 2)),
    ],
)
def test_complex_tuple_fields(field_name, expected_tuple_args, expected_card):
    """Test Tuple fields from Pydantic model."""
    model = PydanticTestModel
    field_info = model.model_fields[field_name]
    resolved_type, min_card, max_card, constraint_metadata = unpack_field_info(
        field_name, field_info
    )

    assert get_origin(resolved_type) is tuple
    assert get_args(resolved_type) == expected_tuple_args
    assert (min_card, max_card) == expected_card


@pytest.mark.xfail(
    raises=UnsupportedFieldTypeError, reason="TODO: add support for dict types"
)
@pytest.mark.parametrize(
    "field_name",
    [
        "collections_abc_mapping_str_int",
        "complex_dict",
    ],
)
def test_complex_dict_field(field_name):
    """Test Dict fields from Pydantic model."""
    model = PydanticTestModel
    field_info = model.model_fields[field_name]
    with pytest.raises(UnsupportedFieldTypeError, match="dict type"):
        unpack_field_info("complex_dict", field_info)


# ----------------------------------------------------------------------------------
# Comprehensive parametrized tests
# ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "annotation, constraints, expected_type, expected_card",
    [
        # Basic types
        (int, {}, int, (1, 1)),
        (str, {}, str, (1, 1)),
        (Colour, {}, Colour, (1, 1)),
        (Foo, {}, Foo, (1, 1)),
        # Optional types
        (Optional[int], {}, int, (0, 1)),
        (Optional[str], {}, str, (0, 1)),
        (Optional[Colour], {}, Colour, (0, 1)),
        # Container types without constraints
        (List[int], {}, int, (0, math.inf)),
        (Set[str], {}, str, (0, math.inf)),
        (List[Foo], {}, Foo, (0, math.inf)),
        # Container types with constraints
        (List[int], {"min_length": 1, "max_length": 5}, int, (1, 5)),
        (Set[str], {"min_length": 2}, str, (2, math.inf)),
        (List[Colour], {"max_length": 10}, Colour, (0, 10)),
        # Variable tuple types
        (Tuple[int, ...], {}, int, (1, math.inf)),
        (Tuple[str, ...], {}, str, (1, math.inf)),
        (Tuple[Foo, ...], {}, Foo, (1, math.inf)),
        # Nested optional containers
        (Optional[List[int]], {}, int, (0, math.inf)),
        (Optional[Set[str]], {}, str, (0, math.inf)),
        (Optional[List[Foo]], {}, Foo, (0, math.inf)),
    ],
)
def test_comprehensive_field_processing(
    annotation, constraints, expected_type, expected_card
):
    """Comprehensive parametrized test for field processing."""
    fi = make_fieldinfo(annotation, **constraints)
    resolved_type, min_card, max_card, constraint_metadata = unpack_field_info(
        "test_field", fi
    )

    assert resolved_type is expected_type
    assert min_card == expected_card[0]
    if math.isinf(expected_card[1]):
        assert math.isinf(max_card)
    else:
        assert max_card == expected_card[1]


@pytest.mark.parametrize(
    "bad_annotation, exception_type, error_message",
    [
        # Unparameterised containers
        (list, FieldProcessingError, "Unparameterised container type"),
        (set, FieldProcessingError, "Unparameterised container type"),
        (tuple, FieldProcessingError, "Unparameterised container type"),
        # Dict types (not implemented)
        (Dict[str, int], UnsupportedFieldTypeError, "dict type"),
        (List[Dict[str, int]], UnsupportedFieldTypeError, "dict type"),
        (Optional[Dict[str, Foo]], UnsupportedFieldTypeError, "dict type"),
        (Dict[str, List[int]], UnsupportedFieldTypeError, "dict type"),
        (
            Optional[List[Dict[str, Optional[int]]]],
            UnsupportedFieldTypeError,
            "dict type",
        ),
        # Complex tuples (not implemented)
        (
            Tuple[int, str, float],
            UnsupportedFieldTypeError,
            "heterogeneous fixed-length tuple not supported; use homogeneous types",
        ),
        (
            Tuple[Foo, str, int, Colour],
            UnsupportedFieldTypeError,
            "heterogeneous fixed-length tuple not supported; use homogeneous types",
        ),
        # Unsupported types
        (NotAModel, FieldProcessingError, "Unsupported type"),
        (object, FieldProcessingError, "Unsupported type"),
    ],
)
def test_comprehensive_error_cases(bad_annotation, exception_type, error_message):
    """Comprehensive parametrized test for error cases."""
    fi = make_fieldinfo(bad_annotation)

    with pytest.raises(exception_type, match=error_message):
        unpack_field_info("bad_field", fi)


# ----------------------------------------------------------------------------------
# Edge cases and boundary conditions
# ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "annotation, constraints, expected_min, expected_max",
    [
        # Zero constraints
        (List[int], {"min_length": 0, "max_length": 0}, 0, 0),
        (Set[str], {"min_length": 0, "max_length": 0}, 0, 0),
        # Large constraints
        (List[int], {"min_length": 100, "max_length": 1000}, 100, 1000),
        (Set[Foo], {"min_length": 50}, 50, math.inf),
        # Equal min/max
        (List[Colour], {"min_length": 5, "max_length": 5}, 5, 5),
        (Set[int], {"min_length": 1, "max_length": 1}, 1, 1),
    ],
)
def test_constraint_edge_cases(annotation, constraints, expected_min, expected_max):
    """Test edge cases for constraint processing."""
    fi = make_fieldinfo(annotation, **constraints)
    resolved_type, min_card, max_card, constraint_metadata = unpack_field_info(
        "edge_case_field", fi
    )

    assert min_card == expected_min
    if math.isinf(expected_max):
        assert math.isinf(max_card)
    else:
        assert max_card == expected_max


# ----------------------------------------------------------------------------------
# Nested Annotated types tests
# ----------------------------------------------------------------------------------


class NestedAnnotatedModel(GraphBaseModel):
    """Test model with nested Annotated types for comprehensive testing."""

    rdfs_isDefinedBy = DummyOntology
    constrained_list: list[Annotated[int, Field(gt=0, le=100)]]
    annotated_container: Annotated[
        list[Annotated[str, Field(min_length=1, max_length=50)]],
        Field(min_length=1, max_length=10),
    ]
    optional_nested: Optional[list[Annotated[float, Field(ge=0.0, le=1.0)]]]
    deeply_nested: Annotated[
        set[Annotated[int, Field(gt=0)]], Field(min_length=1, max_length=5)
    ]
    union_annotated: Union[
        Annotated[int, Field(gt=0)], Annotated[str, Field(min_length=1)]
    ]
    optional_annotated: Optional[
        Annotated[list[int], Field(min_length=2, max_length=8)]
    ]


@pytest.mark.parametrize(
    "field_name, expected_type, expected_card",
    [
        ("constrained_list", int, (0, math.inf)),
        ("annotated_container", str, (1, 10)),
        ("optional_nested", float, (0, math.inf)),
        ("deeply_nested", int, (1, 5)),
        ("union_annotated", Union[int, str], (1, 1)),
        ("optional_annotated", int, (2, 8)),
    ],
)
def test_nested_annotated_field_processing(field_name, expected_type, expected_card):
    """Test processing of nested Annotated types with various constraint combinations."""
    field_info = NestedAnnotatedModel.model_fields[field_name]
    unpacked_type, min_card, max_card, constraint_metadata = unpack_field_info(
        field_name, field_info
    )

    assert unpacked_type == expected_type
    assert min_card == expected_card[0]
    if math.isinf(expected_card[1]):
        assert math.isinf(max_card)
    else:
        assert max_card == expected_card[1]


@pytest.mark.parametrize(
    "annotation, expected_type, expected_card",
    [
        # simple nested annotations
        (list[Annotated[int, Field(gt=0)]], int, (0, math.inf)),
        (set[Annotated[str, Field(min_length=1)]], str, (0, math.inf)),
        # container with constraints and nested annotations
        (
            Annotated[list[Annotated[int, Field(gt=0)]], Field(min_length=1)],
            int,
            (1, math.inf),
        ),
        (
            Annotated[set[Annotated[str, Field(min_length=1)]], Field(max_length=5)],
            str,
            (0, 5),
        ),
        (
            Annotated[
                list[Annotated[float, Field(ge=0.0)]],
                Field(min_length=2, max_length=8),
            ],
            float,
            (2, 8),
        ),
        # optional with nested annotations
        (Optional[list[Annotated[int, Field(gt=0)]]], int, (0, math.inf)),
        (
            Optional[Annotated[list[int], Field(min_length=1, max_length=3)]],
            int,
            (1, 3),
        ),
        # tuple with nested annotations
        (Tuple[Annotated[int, Field(gt=0)], ...], int, (1, math.inf)),
        # union with nested annotations - should extract union of base types
        (
            Union[
                Annotated[int, Field(gt=0)],
                Annotated[str, Field(min_length=1)],
            ],
            Union[int, str],
            (1, 1),
        ),
        (
            Optional[
                Union[
                    Annotated[int, Field(gt=0)],
                    Annotated[str, Field(min_length=1)],
                ]
            ],
            Union[int, str],
            (0, 1),
        ),
    ],
)
def test_nested_annotated_parametrized(annotation, expected_type, expected_card):
    """Parametrized test for various nested Annotated type combinations."""
    fi = make_fieldinfo(annotation)
    resolved_type, min_card, max_card, constraint_metadata = unpack_field_info(
        "test_field", fi
    )

    assert resolved_type == expected_type
    assert min_card == expected_card[0]
    if math.isinf(expected_card[1]):
        assert math.isinf(max_card)
    else:
        assert max_card == expected_card[1]


def test_complex_nested_constraint_scenarios():
    """Test complex scenarios with multiple levels of constraints."""

    # test 1: conflicting constraints at different levels
    # container says min=1, max=5, but element has length constraints too
    # NOTE TODO the element length constraints are not processed in the current implementation
    annotation = Annotated[
        list[Annotated[str, Field(min_length=3, max_length=20)]],
        Field(min_length=1, max_length=5),
    ]
    fi = make_fieldinfo(annotation)
    resolved_type, min_card, max_card, constraint_metadata = unpack_field_info(
        "complex_field", fi
    )

    # container constraints should be used for cardinality
    assert resolved_type == str
    assert min_card == 1
    assert max_card == 5

    # test 2: deeply nested with multiple constraint types
    # Annotated[Optional[list[Annotated[int, Field(gt=0, le=100)]]], Field(min_length=2, max_length=10)]
    annotation = Annotated[
        Optional[list[Annotated[int, Field(gt=0, le=100)]]],
        Field(min_length=2, max_length=10),
    ]
    fi = make_fieldinfo(annotation)
    resolved_type, min_card, max_card, constraint_metadata = unpack_field_info(
        "deep_field", fi
    )

    # NOTE TODO Optional would mean min_card = 0, but here we take the container constraint in the current implementation
    assert resolved_type == int
    assert min_card == 2
    assert max_card == 10

    # test 3: set with complex nested constraints
    annotation = Annotated[
        set[Annotated[Colour, Field(description="Color choice")]],
        Field(min_length=1, max_length=3),
    ]
    fi = make_fieldinfo(annotation)
    resolved_type, min_card, max_card, constraint_metadata = unpack_field_info(
        "enum_set_field", fi
    )

    assert resolved_type == Colour
    assert min_card == 1
    assert max_card == 3


def test_nested_annotated_error_cases():
    """Test error handling with nested Annotated types."""

    # Invalid constraint combination in nested context
    annotation = Annotated[
        list[Annotated[int, Field(gt=0)]], Field(min_length=10, max_length=5)
    ]
    fi = make_fieldinfo(annotation, min_length=10, max_length=5)

    with pytest.raises(FieldProcessingError, match="Invalid cardinality"):
        unpack_field_info("bad_nested_field", fi)


@pytest.mark.xfail(
    raises=UnsupportedFieldTypeError, reason="TODO: add support for dict types"
)
def test_unsupported_nested_types():
    # Unsupported nested type
    annotation = list[Annotated[Dict[str, int], Field(description="Not supported")]]
    fi = make_fieldinfo(annotation)
    unpack_field_info("unsupported_nested", fi)


# ----------------------------------------------------------------------------------
# Constraint metadata processing tests
# ----------------------------------------------------------------------------------


def test_constraint_metadata_extraction():
    class TestOntology(BaseOntology):
        pass

    class TestModel(GraphBaseModel):
        rdfs_isDefinedBy = TestOntology
        constrained_int: Annotated[int, Field(gt=0, le=10)]
        constrained_list: List[Annotated[int, Field(gt=0, le=10)]]

    # test 1: basic constraint on integer
    fi = TestModel.model_fields["constrained_int"]
    unpacked_type, min_card, max_card, constraint_metadata = unpack_field_info(
        "constrained_int", fi
    )

    assert unpacked_type == int
    assert min_card == 1 and max_card == 1
    # should have constraint metadata for gt and le
    assert len(constraint_metadata) == 2, "Expected two constraints for the integer"
    assert constraint_metadata[0] == Gt(0)
    assert constraint_metadata[1] == Le(10)

    # test 2: List with constrained elements
    fi2 = TestModel.model_fields["constrained_list"]
    print(unpack_field_info("constrained_list", fi2))
    unpacked_type2, min_card2, max_card2, constraint_metadata2 = unpack_field_info(
        "constrained_list", fi2
    )

    assert unpacked_type2 == int
    assert min_card2 == 0 and max_card2 == math.inf
    # should have constraint metadata from the inner Annotated[int, Field(gt=0, le=10)]
    assert len(constraint_metadata2) == 2, (
        "Expected two constraints for the list elements"
    )
    assert constraint_metadata2[0] == Gt(0)
    assert constraint_metadata2[1] == Le(10)


@pytest.mark.parametrize(
    "annotation, expected_constraints_present",
    [
        (Annotated[int, Field(gt=0, le=10)], True),
        (Annotated[float, Field(ge=0.0, le=100.0)], True),
        (Annotated[str, Field(min_length=1, max_length=50)], True),
        (List[Annotated[int, Field(gt=0, le=10)]], True),
        (Set[Annotated[str, Field(min_length=1)]], True),
        (Optional[List[Annotated[float, Field(ge=0.0)]]], True),
        (int, False),  # No constraints
        (List[int], False),  # No constraints
    ],
)
def test_constraint_metadata_parametrized(annotation, expected_constraints_present):
    fi = make_fieldinfo(annotation)
    unpacked_type, min_card, max_card, constraint_metadata = unpack_field_info(
        "test_field", fi
    )

    if expected_constraints_present:
        assert len(constraint_metadata) > 0, f"Expected constraints for {annotation}"
    else:
        assert len(constraint_metadata) == 0, (
            f"Expected no constraints for {annotation}"
        )


# ----------------------------------------------------------------------------------
# OWL export tests with constraint metadata
# ----------------------------------------------------------------------------------


class ConstraintTestOntology(BaseOntology):
    base_url = "https://example.org/"
    namespace = "constraint_test"


class HasAge(DatatypeProperty):
    rdfs_isDefinedBy = ConstraintTestOntology


class HasScore(DatatypeProperty):
    rdfs_isDefinedBy = ConstraintTestOntology


class HasName(DatatypeProperty):
    rdfs_isDefinedBy = ConstraintTestOntology


@ConstraintTestOntology.irirefs(hasAge=HasAge, hasScore=HasScore, hasName=HasName)
class TestEntity(GraphBaseModel):
    rdfs_isDefinedBy = ConstraintTestOntology
    hasAge: List[Annotated[int, Field(gt=0, lt=120)]]  # Age between 0 and 120
    hasScore: List[
        Annotated[float, Field(ge=0.0, le=100.0)]
    ]  # Score between 0.0 and 100.0
    hasName: List[
        Annotated[str, Field(min_length=1, max_length=50)]
    ]  # Name with length constraints


def test_constraint_metadata_extraction_and_owl_export():
    g = ConstraintTestOntology.export_to_graph()
    turtle_output = g.serialize(format="ttl")
    print("Generated OWL:")
    print(turtle_output)

    # test 1: hasAge has correct datatype restriction
    hasAge_triples = list(g.triples((URIRef(HasAge.predicate_iri), RDFS.range, None)))
    assert len(hasAge_triples) == 1, "hasAge should have exactly one range"

    age_range = hasAge_triples[
        0
    ][
        2
    ]  # should be a restriction node, e.g. rdflib.term.BNode('N386c1b4db35c468cb9598a7ff35820cc')
    # check it's a restriction
    assert (age_range, RDF.type, OWL.Restriction) in g
    assert (age_range, OWL.onDatatype, XSD.integer) in g

    # check for withRestrictions
    with_restrictions = list(g.triples((age_range, OWL.withRestrictions, None)))
    assert len(with_restrictions) == 1, "Should have withRestrictions"

    # check for specific constraints
    with_restriction_node = with_restrictions[0][2]
    assert g.value(
        g.value(with_restriction_node, RDF.first), XSD.minExclusive
    ) == rdflib.Literal(0)
    assert g.value(
        g.value(g.value(with_restriction_node, RDF.rest), RDF.first),
        XSD.maxExclusive,
    ) == rdflib.Literal(120)
    assert g.value(g.value(with_restriction_node, RDF.rest), RDF.rest) == RDF.nil

    # test 2: hasScore has correct datatype restriction
    hasScore_triples = list(
        g.triples((URIRef(HasScore.predicate_iri), RDFS.range, None))
    )
    assert len(hasScore_triples) == 1, "hasScore should have exactly one range"
    score_range = hasScore_triples[0][2]
    assert (score_range, RDF.type, OWL.Restriction) in g
    assert (score_range, OWL.onDatatype, XSD.double) in g
    with_restrictions = list(g.triples((score_range, OWL.withRestrictions, None)))
    assert len(with_restrictions) == 1, "Should have withRestrictions"
    with_restriction_node = with_restrictions[0][2]
    assert g.value(
        g.value(with_restriction_node, RDF.first), XSD.minInclusive
    ) == rdflib.Literal(0.0)
    assert g.value(
        g.value(g.value(with_restriction_node, RDF.rest), RDF.first),
        XSD.maxInclusive,
    ) == rdflib.Literal(100.0)
    assert g.value(g.value(with_restriction_node, RDF.rest), RDF.rest) == RDF.nil

    # test 3: hasName has correct datatype restriction
    hasName_triples = list(g.triples((URIRef(HasName.predicate_iri), RDFS.range, None)))
    assert len(hasName_triples) == 1, "hasName should have exactly one range"
    name_range = hasName_triples[0][2]
    assert (name_range, RDF.type, OWL.Restriction) in g
    assert (name_range, OWL.onDatatype, XSD.string) in g
    with_restrictions = list(g.triples((name_range, OWL.withRestrictions, None)))
    assert len(with_restrictions) == 1, "Should have withRestrictions"
    with_restriction_node = with_restrictions[0][2]
    assert g.value(
        g.value(with_restriction_node, RDF.first), XSD.minLength
    ) == rdflib.Literal(1, datatype=XSD.nonNegativeInteger)
    assert g.value(
        g.value(g.value(with_restriction_node, RDF.rest), RDF.first),
        XSD.maxLength,
    ) == rdflib.Literal(50, datatype=XSD.nonNegativeInteger)
    assert g.value(g.value(with_restriction_node, RDF.rest), RDF.rest) == RDF.nil


def test_constraint_metadata_without_constraints():
    class SimpleTestOntology(BaseOntology):
        base_url = "https://example.org/"
        namespace = "simple_test"

    class HasValue(DatatypeProperty):
        rdfs_isDefinedBy = SimpleTestOntology

    @SimpleTestOntology.irirefs(hasValue=HasValue)
    class SimpleEntity(GraphBaseModel):
        rdfs_isDefinedBy = SimpleTestOntology
        hasValue: List[int]  # No constraints

    g = SimpleTestOntology.export_to_graph()

    # check that hasValue has a simple range (no restriction blank node)
    hasValue_triples = list(
        g.triples((URIRef(HasValue.predicate_iri), RDFS.range, None))
    )
    assert len(hasValue_triples) == 1

    value_range = hasValue_triples[0][2]
    # should be XSD.integer directly, not a restriction
    assert value_range == XSD.integer


# ----------------------------------------------------------------------------------
# Computed field handling tests (generic OGM tests)
# ----------------------------------------------------------------------------------


class CfOnt(BaseOntology):
    base_url = "https://example.org/"
    namespace = "cf"


class HasCompInt(DatatypeProperty):
    rdfs_isDefinedBy = CfOnt


class HasCompOptStr(DatatypeProperty):
    rdfs_isDefinedBy = CfOnt


class HasCompListFloat(DatatypeProperty):
    rdfs_isDefinedBy = CfOnt


class HasCompSetInt(DatatypeProperty):
    rdfs_isDefinedBy = CfOnt


class HasCompTuple2(DatatypeProperty):
    rdfs_isDefinedBy = CfOnt


class HasCompTupleVar(DatatypeProperty):
    rdfs_isDefinedBy = CfOnt


class HasCompUnionNum(DatatypeProperty):
    rdfs_isDefinedBy = CfOnt


class HasCompNoAnnot(DatatypeProperty):
    rdfs_isDefinedBy = CfOnt


@CfOnt.irirefs(
    comp_int=HasCompInt,
    comp_opt_str=HasCompOptStr,
    comp_list_float=HasCompListFloat,
    comp_set_int=HasCompSetInt,
    comp_tuple2=HasCompTuple2,
    comp_tuple_var=HasCompTupleVar,
    comp_union_num=HasCompUnionNum,
    comp_no_annot=HasCompNoAnnot,
)
class ComputedModel(GraphBaseModel):
    rdfs_isDefinedBy = CfOnt

    # include at least one regular field so model_fields exists
    idx: int

    @computed_field
    @property
    def comp_int(self) -> int:
        return 1

    @computed_field
    @property
    def comp_opt_str(self) -> Optional[str]:
        return None

    @computed_field
    @property
    def comp_list_float(self) -> List[float]:
        return [1.0, 2.0]

    @computed_field
    @property
    def comp_set_int(self) -> Set[int]:
        return {1, 2}

    @computed_field
    @property
    def comp_tuple2(self) -> Tuple[int, int]:
        return (1, 2)

    @computed_field
    @property
    def comp_tuple_var(self) -> Tuple[str, ...]:
        return ("a", "b")

    @computed_field
    @property
    def comp_union_num(self) -> Union[int, float]:
        return 1

    # intentionally omit return annotation but provide return_type to decorator
    @computed_field(return_type=str)
    @property
    def comp_no_annot(self):  # type: ignore[no-untyped-def]
        return "x"


@pytest.mark.parametrize(
    "field_name, type_check, expected_card",
    [
        ("comp_int", lambda t: t is int, (0, 1)),
        (
            "comp_opt_str",
            lambda t: get_origin(t) is Union and set(get_args(t)) == {str, type(None)},
            (0, 1),
        ),
        (
            "comp_list_float",
            lambda t: get_origin(t) is list and get_args(t) == (float,),
            (0, math.inf),
        ),
        (
            "comp_set_int",
            lambda t: get_origin(t) is set and get_args(t) == (int,),
            (0, math.inf),
        ),
        (
            "comp_tuple2",
            lambda t: get_origin(t) is tuple and get_args(t) == (int, int),
            (0, 1),
        ),
        (
            "comp_tuple_var",
            lambda t: get_origin(t) is tuple and get_args(t) == (str, Ellipsis),
            (0, 1),
        ),
        (
            "comp_union_num",
            lambda t: get_origin(t) is Union and set(get_args(t)) == {int, float},
            (0, 1),
        ),
        ("comp_no_annot", lambda t: t is str, (0, 1)),
    ],
)
def test_computed_field_cardinality_and_type(field_name, type_check, expected_card):
    """Ensure get_field_spec resolves computed-field types and cardinality."""
    spec = ComputedModel.get_field_spec(field_name)
    assert type_check(spec.resolved_value_type), (
        f"Type check failed for {field_name}: got {spec.resolved_value_type}"
    )
    assert spec.cardinality_min == expected_card[0]
    if math.isinf(expected_card[1]):
        assert math.isinf(spec.cardinality_max)
    else:
        assert spec.cardinality_max == expected_card[1]
