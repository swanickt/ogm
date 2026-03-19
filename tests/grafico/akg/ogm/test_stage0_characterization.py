from __future__ import annotations

import math
from typing import (
    Annotated,
    ClassVar,
    ForwardRef,
    Literal,
    Optional,
    Union,
    get_args,
    get_origin,
)

import numpy as np
import pytest
from annotated_types import Gt
from numpydantic import NDArray, Shape
from pydantic import Field
from pydantic.fields import FieldInfo
from rdflib import URIRef

from grafico.akg.ogm import (
    BaseOntology,
    DatatypeProperty,
    GraphBaseModel,
    KnowledgeGraph,
    ObjectProperty,
)
from grafico.akg.ogm.utils import (
    _coerce_scalar_legacy,
    _shape_from_annotation_legacy,
    AKG_NDARRAY_DATATYPE_IRI,
    EnumConstraint,
    analyze_annotation,
)
from grafico.akg.query import RdflibClient
from tests.grafico.akg.ogm.field_spec_test_helpers import (
    unpack_field_info_via_field_spec as unpack_field_info,
)


def make_field_info(annotation):
    field_info = FieldInfo()
    field_info.annotation = annotation
    field_info.metadata = []
    return field_info


def assert_cardinality(actual_min, actual_max, expected_min, expected_max):
    assert actual_min == expected_min
    if math.isinf(expected_max):
        assert math.isinf(actual_max)
    else:
        assert actual_max == expected_max


def assert_enum_constraint(metadata, expected_values):
    enum_constraints = [item for item in metadata if isinstance(item, EnumConstraint)]
    assert enum_constraints, "Expected EnumConstraint in constraint metadata"
    assert tuple(enum_constraints[0].values) == tuple(expected_values)


def assert_gt_zero_constraint(metadata):
    assert Gt(0) in metadata


def assert_no_constraints(metadata):
    assert metadata == []


@pytest.mark.parametrize(
    "annotation, expected_type, expected_cardinality, constraint_check",
    [
        (int, int, (1, 1), None),
        (str, str, (1, 1), None),
        (float, float, (1, 1), None),
        (bool, bool, (1, 1), None),
        (Optional[int], int, (0, 1), None),
        (Optional[str], str, (0, 1), None),
        (list[int], int, (0, math.inf), None),
        (set[str], str, (0, math.inf), None),
        (frozenset[int], int, (0, math.inf), None),
        (tuple[int, ...], int, (1, math.inf), None),
        (tuple[int, int, int], int, (3, 3), None),
        (Optional[list[int]], int, (0, math.inf), None),
        (Optional[set[str]], str, (0, math.inf), None),
        (Union[int, str], Union[int, str], (1, 1), None),
        (Union[int, str, None], Union[int, str], (0, 1), None),
        (
            Literal["a", "b"],
            str,
            (1, 1),
            lambda metadata: assert_enum_constraint(metadata, ("a", "b")),
        ),
        (
            Literal[1, 2, 3],
            int,
            (1, 1),
            lambda metadata: assert_enum_constraint(metadata, (1, 2, 3)),
        ),
        (Annotated[int, Field(gt=0)], int, (1, 1), assert_gt_zero_constraint),
        (
            Annotated[list[int], Field(min_length=1, max_length=5)],
            int,
            (1, 5),
            assert_no_constraints,
        ),
        (
            Annotated[list[Annotated[int, Field(gt=0)]], Field(min_length=1)],
            int,
            (1, math.inf),
            assert_gt_zero_constraint,
        ),
        (
            NDArray[Shape["2,3"], np.float64],
            AKG_NDARRAY_DATATYPE_IRI,
            (1, 1),
            assert_no_constraints,
        ),  # type: ignore
        (
            Optional[NDArray[Shape["*"], np.float32]],  # type: ignore
            AKG_NDARRAY_DATATYPE_IRI,
            (0, 1),
            assert_no_constraints,
        ),  # type: ignore
    ],
)
def test_stage0_unpack_field_info_characterization(
    annotation,
    expected_type,
    expected_cardinality,
    constraint_check,
):
    field_info = make_field_info(annotation)

    resolved_type, min_card, max_card, constraint_metadata = unpack_field_info(
        "stage0_field", field_info
    )

    assert resolved_type == expected_type
    assert_cardinality(min_card, max_card, *expected_cardinality)
    if constraint_check is not None:
        constraint_check(constraint_metadata)


def is_literal_annotation(value, expected_args):
    return get_origin(value) is Literal and get_args(value) == expected_args


def is_annotated_int(value):
    return get_origin(value) is Annotated and get_args(value)[0] is int


@pytest.mark.parametrize(
    "annotation, expected_flags",
    [
        (
            int,
            {
                "is_container": False,
                "container_origin": None,
                "is_optional": False,
                "union_args": (),
                "element_check": lambda value: value is int,
                "is_ndarray": False,
            },
        ),
        (
            Optional[int],
            {
                "is_container": False,
                "container_origin": None,
                "is_optional": True,
                "union_args": (int,),
                "element_check": lambda value: value is int,
                "is_ndarray": False,
            },
        ),
        (
            list[int],
            {
                "is_container": True,
                "container_origin": list,
                "is_optional": False,
                "union_args": (),
                "element_check": lambda value: value is int,
                "is_ndarray": False,
            },
        ),
        (
            set[str],
            {
                "is_container": True,
                "container_origin": set,
                "is_optional": False,
                "union_args": (),
                "element_check": lambda value: value is str,
                "is_ndarray": False,
            },
        ),
        (
            frozenset[int],
            {
                "is_container": True,
                "container_origin": frozenset,
                "is_optional": False,
                "union_args": (),
                "element_check": lambda value: value is int,
                "is_ndarray": False,
            },
        ),
        (
            tuple[int, ...],
            {
                "is_container": True,
                "container_origin": tuple,
                "is_optional": False,
                "union_args": (),
                "element_check": lambda value: value is int,
                "is_ndarray": False,
            },
        ),
        (
            tuple[int, int, int],
            {
                "is_container": True,
                "container_origin": tuple,
                "is_optional": False,
                "union_args": (),
                "element_check": lambda value: value is int,
                "is_ndarray": False,
            },
        ),
        (
            Optional[list[int]],
            {
                "is_container": True,
                "container_origin": list,
                "is_optional": True,
                "union_args": (list[int],),
                "element_check": lambda value: value is int,
                "is_ndarray": False,
            },
        ),
        (
            Optional[set[str]],
            {
                "is_container": True,
                "container_origin": set,
                "is_optional": True,
                "union_args": (set[str],),
                "element_check": lambda value: value is str,
                "is_ndarray": False,
            },
        ),
        (
            Union[int, str],
            {
                "is_container": False,
                "container_origin": None,
                "is_optional": False,
                "union_args": (int, str),
                "element_check": lambda value: value is int,
                "is_ndarray": False,
            },
        ),
        (
            Union[int, str, None],
            {
                "is_container": False,
                "container_origin": None,
                "is_optional": True,
                "union_args": (int, str),
                "element_check": lambda value: value is int,
                "is_ndarray": False,
            },
        ),
        (
            Literal["a", "b"],
            {
                "is_container": False,
                "container_origin": None,
                "is_optional": False,
                "union_args": (),
                "element_check": lambda value: is_literal_annotation(value, ("a", "b")),
                "is_ndarray": False,
            },
        ),
        (
            Annotated[int, Field(gt=0)],
            {
                "is_container": False,
                "container_origin": None,
                "is_optional": False,
                "union_args": (),
                "element_check": lambda value: value is int,
                "is_ndarray": False,
            },
        ),
        (
            Annotated[list[int], Field(min_length=1, max_length=5)],
            {
                "is_container": True,
                "container_origin": list,
                "is_optional": False,
                "union_args": (),
                "element_check": lambda value: value is int,
                "is_ndarray": False,
            },
        ),
        (
            Annotated[list[Annotated[int, Field(gt=0)]], Field(min_length=1)],
            {
                "is_container": True,
                "container_origin": list,
                "is_optional": False,
                "union_args": (),
                "element_check": is_annotated_int,
                "is_ndarray": False,
            },
        ),
        (
            NDArray[Shape["2,3"], np.float64],  # type: ignore
            {
                "is_container": False,
                "container_origin": None,
                "is_optional": False,
                "union_args": (),
                "element_check": lambda value: "NDArray[" in repr(value),
                "is_ndarray": True,
            },
        ),
        (
            Optional[NDArray[Shape["*"], np.float32]],  # type: ignore
            {
                "is_container": False,
                "container_origin": None,
                "is_optional": True,
                "union_args": (
                    NDArray[Shape["*"], np.float32],  # type: ignore
                ),
                "element_check": lambda value: "NDArray[" in repr(value),
                "is_ndarray": True,
            },
        ),
    ],
)
def test_stage0_analyze_annotation_characterization(annotation, expected_flags):
    analysis = analyze_annotation(annotation)

    assert analysis.is_container is expected_flags["is_container"]
    assert analysis.container_origin is expected_flags["container_origin"]
    assert analysis.is_optional is expected_flags["is_optional"]
    assert tuple(repr(arg) for arg in analysis.union_args) == tuple(
        repr(arg) for arg in expected_flags["union_args"]
    )
    assert expected_flags["element_check"](analysis.element_type)
    assert analysis.is_ndarray is expected_flags["is_ndarray"]


@pytest.mark.parametrize(
    "values, annotation, expected",
    [
        ([1], int, 1),
        ([1, 2], int, [1, 2]),
        ([1, 2], list[int], [1, 2]),
        (["a", "b"], set[str], {"a", "b"}),
        ([1, 2], frozenset[int], frozenset({1, 2})),
        ([1, 2, 3], tuple[int, ...], (1, 2, 3)),
        ([1, 2, 3], tuple[int, int, int], (1, 2, 3)),
        ([], Optional[list[int]], []),
        ([], Optional[set[str]], set()),
        ([1], Union[int, str], 1),
        ([1, 2], Union[int, str], None),
        (["a"], Literal["a", "b"], "a"),
    ],
)
def test_stage0_shape_from_annotation_characterization(values, annotation, expected):
    assert _shape_from_annotation_legacy(values, annotation) == expected


@pytest.mark.parametrize(
    "value, target_type, expected",
    [
        ("true", bool, True),
        ("0", bool, False),
        ("42", int, 42),
        (3, float, 3.0),
        (5, str, "5"),
        ("42", Union[int, str], "42"),
    ],
)
def test_stage0_coerce_scalar_characterization(value, target_type, expected):
    assert _coerce_scalar_legacy(value, target_type) == expected


class Stage0StructuralOntology(BaseOntology):
    base_url: ClassVar[str] = "https://example.org/"
    namespace: ClassVar[str] = "stage0-structural"


Stage0ForwardProp = ObjectProperty.create_from_base(
    "Stage0ForwardProp", Stage0StructuralOntology
)
Stage0OverrideProp = ObjectProperty.create_from_base(
    "Stage0OverrideProp", Stage0StructuralOntology
)


class Stage0ForwardRefA(GraphBaseModel):
    children: "Optional[list[Stage0ForwardRefB]]" = None


class Stage0ForwardRefB(GraphBaseModel):
    name: Optional[str] = None


Stage0ForwardRefA = Stage0StructuralOntology.irirefs(children=Stage0ForwardProp)(
    Stage0ForwardRefA
)
Stage0ForwardRefB = Stage0StructuralOntology.irirefs()(Stage0ForwardRefB)


@Stage0StructuralOntology.irirefs()
class Stage0TypeX(GraphBaseModel):
    pass


@Stage0StructuralOntology.irirefs()
class Stage0TypeY(GraphBaseModel):
    pass


@Stage0StructuralOntology.irirefs(has=Stage0OverrideProp)
class Stage0Parent(GraphBaseModel):
    has: Optional[list[Stage0TypeX]] = None


@Stage0StructuralOntology.irirefs()
class Stage0OtherParent(GraphBaseModel):
    pass


@Stage0StructuralOntology.irirefs()
class Stage0MultiInheritanceChild(Stage0OtherParent, Stage0Parent):
    has: Optional[list[Stage0TypeY]] = None


def test_stage0_forward_reference_characterization():
    annotation = Stage0ForwardRefA.model_fields["children"].annotation
    assert isinstance(annotation, ForwardRef) or get_origin(annotation) in (
        Union,
        list,
    )

    Stage0ForwardRefA.model_rebuild()
    spec = Stage0ForwardRefA.get_field_spec("children")

    assert spec.python_type is Stage0ForwardRefB
    assert_cardinality(spec.cardinality_min, spec.cardinality_max, 0, math.inf)
    assert spec.annotation_analysis.is_container is True
    assert spec.annotation_analysis.container_origin is list


def test_stage0_multi_inheritance_override_characterization():
    parent_spec = Stage0Parent.get_field_spec("has")
    child_spec = Stage0MultiInheritanceChild.get_field_spec("has")

    assert parent_spec.python_type is Stage0TypeX
    assert child_spec.python_type is Stage0TypeY
    assert_cardinality(
        child_spec.cardinality_min, child_spec.cardinality_max, 0, math.inf
    )
    assert child_spec.annotation_analysis.is_container is True
    assert child_spec.annotation_analysis.container_origin is list


class Stage0RoundTripOntology(BaseOntology):
    base_url: ClassVar[str] = "https://example.org/"
    namespace: ClassVar[str] = "stage0-roundtrip"


Stage0IntProp = DatatypeProperty.create_from_base(
    "Stage0IntProp", Stage0RoundTripOntology
)
Stage0StrProp = DatatypeProperty.create_from_base(
    "Stage0StrProp", Stage0RoundTripOntology
)
Stage0FloatProp = DatatypeProperty.create_from_base(
    "Stage0FloatProp", Stage0RoundTripOntology
)
Stage0BoolProp = DatatypeProperty.create_from_base(
    "Stage0BoolProp", Stage0RoundTripOntology
)
Stage0TagsProp = DatatypeProperty.create_from_base(
    "Stage0TagsProp", Stage0RoundTripOntology
)
Stage0CoordsProp = DatatypeProperty.create_from_base(
    "Stage0CoordsProp", Stage0RoundTripOntology
)
Stage0ArrayProp = DatatypeProperty.create_from_base(
    "Stage0ArrayProp", Stage0RoundTripOntology
)


@Stage0RoundTripOntology.irirefs(
    an_int=Stage0IntProp,
    a_str=Stage0StrProp,
    a_float=Stage0FloatProp,
    a_bool=Stage0BoolProp,
    tags=Stage0TagsProp,
    coords=Stage0CoordsProp,
    array=Stage0ArrayProp,
)
class Stage0RoundTripCarrier(GraphBaseModel):
    an_int: int
    a_str: str
    a_float: float
    a_bool: bool
    tags: set[str]
    coords: tuple[int, int, int]
    array: NDArray[Shape["2,3"], np.float64]  # type: ignore


def round_trip(instance: GraphBaseModel):
    graph = instance.graph()
    instance_iri = instance.instance_iri
    model_cls = type(instance)
    client = RdflibClient(graph)

    KnowledgeGraph.clear_object_lookup()
    pulled = model_cls.pull_from_kg(instance_iri, client, recursive_depth=0)
    assert isinstance(pulled, list) and len(pulled) == 1
    return pulled[0]


def test_stage0_round_trip_characterization():
    KnowledgeGraph.clear_object_lookup()
    payload = Stage0RoundTripCarrier(
        an_int=7,
        a_str="stage0",
        a_float=3.25,
        a_bool=True,
        tags={"alpha", "beta"},
        coords=(1, 2, 3),
        array=np.arange(6, dtype=np.float64).reshape(2, 3),
    )

    pulled = round_trip(payload)

    assert pulled.an_int == 7
    assert pulled.a_str == "stage0"
    assert pulled.a_float == 3.25
    assert pulled.a_bool is True
    assert pulled.tags == {"alpha", "beta"}
    assert pulled.coords == (1, 2, 3)
    assert isinstance(pulled.array, np.ndarray)
    assert pulled.array.shape == (2, 3)
    assert np.allclose(pulled.array, np.arange(6, dtype=np.float64).reshape(2, 3))

    instance_graph = payload.graph()
    assert any(
        instance_graph.triples(
            (URIRef(payload.instance_iri), URIRef(Stage0ArrayProp.predicate_iri), None)
        )
    )
