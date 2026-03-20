from __future__ import annotations

from typing import Annotated, ClassVar, List, Optional, get_args, get_origin

import numpy as np
import pytest
from numpydantic import NDArray, Shape
from pydantic import Field, PrivateAttr, computed_field, create_model
from rdflib.namespace import XSD

from grafico.akg.ogm import (
    BaseOntology,
    DatatypeProperty,
    GraphBaseModel,
    ObjectProperty,
    ResolvedFieldSpec,
)


class Stage1Ontology(BaseOntology):
    base_url: ClassVar[str] = "https://example.org/"
    namespace: ClassVar[str] = "stage1"


Stage1NameProp = DatatypeProperty.create_from_base("Stage1NameProp", Stage1Ontology)
Stage1ChildrenProp = ObjectProperty.create_from_base(
    "Stage1ChildrenProp", Stage1Ontology
)
Stage1TupleProp = DatatypeProperty.create_from_base("Stage1TupleProp", Stage1Ontology)
Stage1ArrayProp = DatatypeProperty.create_from_base("Stage1ArrayProp", Stage1Ontology)
Stage1ComputedProp = DatatypeProperty.create_from_base(
    "Stage1ComputedProp", Stage1Ontology
)
Stage1InheritedForwardProp = ObjectProperty.create_from_base(
    "Stage1InheritedForwardProp", Stage1Ontology
)
Stage1LateInheritedForwardProp = ObjectProperty.create_from_base(
    "Stage1LateInheritedForwardProp", Stage1Ontology
)
Stage1UnionTargetProp = ObjectProperty.create_from_base(
    "Stage1UnionTargetProp", Stage1Ontology
)


@Stage1Ontology.irirefs()
class Stage1Child(GraphBaseModel):
    label: Optional[str] = None


@Stage1Ontology.irirefs(
    name=Stage1NameProp,
    children=Stage1ChildrenProp,
    coords=Stage1TupleProp,
    array=Stage1ArrayProp,
)
class Stage1Model(GraphBaseModel):
    name: Annotated[str, Field(min_length=1)]
    children: Optional[list[Stage1Child]] = None
    coords: tuple[int, ...]
    array: Optional[NDArray[Shape["*"], np.float32]] = None  # type: ignore


@Stage1Ontology.irirefs(comp_values=Stage1ComputedProp)
class Stage1ComputedModel(GraphBaseModel):
    _values: List[float] = PrivateAttr(default_factory=lambda: [1.0, 2.0])

    @computed_field(return_type=List[float])
    @property
    def comp_values(self) -> List[float]:
        return self._values


@Stage1Ontology.irirefs(targets=Stage1InheritedForwardProp)
class Stage1InheritedForwardBase(GraphBaseModel):
    targets: "Optional[list[Stage1InheritedForwardTarget]]" = None


@Stage1Ontology.irirefs()
class Stage1InheritedForwardChild(Stage1InheritedForwardBase):
    pass


@Stage1Ontology.irirefs()
class Stage1InheritedForwardTarget(GraphBaseModel):
    label: Optional[str] = None


@Stage1Ontology.irirefs(late_targets=Stage1LateInheritedForwardProp)
class Stage1LateInheritedForwardBase(GraphBaseModel):
    late_targets: "Optional[list[Stage1LateInheritedForwardTarget]]" = None


@Stage1Ontology.irirefs()
class Stage1LateInheritedForwardTarget(GraphBaseModel):
    label: Optional[str] = None


@Stage1Ontology.irirefs()
class Stage1LateInheritedForwardChild(Stage1LateInheritedForwardBase):
    pass


@Stage1Ontology.irirefs()
class Stage1UnionLeft(GraphBaseModel):
    label: Optional[str] = None


@Stage1Ontology.irirefs()
class Stage1UnionRight(GraphBaseModel):
    label: Optional[str] = None


@Stage1Ontology.irirefs(target=Stage1UnionTargetProp)
class Stage1UnionHolder(GraphBaseModel):
    target: Stage1UnionLeft | Stage1UnionRight | None = None


def test_stage1_get_field_spec_for_declared_fields():
    name_spec = Stage1Model.get_field_spec("name")
    children_spec = Stage1Model.get_field_spec("children")
    tuple_spec = Stage1Model.get_field_spec("coords")
    ndarray_spec = Stage1Model.get_field_spec("array")

    assert isinstance(name_spec, ResolvedFieldSpec)
    assert name_spec.field_name == "name"
    assert name_spec.property_iri == Stage1NameProp.predicate_iri
    assert name_spec.property_kind == "data"
    assert "python_type" not in type(name_spec).__dataclass_fields__
    assert "element_annotation" not in type(name_spec).__dataclass_fields__
    assert "union_member_annotations" not in type(name_spec).__dataclass_fields__
    assert name_spec.resolved_value_type is str
    assert name_spec.data_range_datatype_iris == (str(XSD.string),)
    assert name_spec.cardinality_min == 1
    assert name_spec.cardinality_max == 1
    assert name_spec.is_computed is False
    assert name_spec.is_container is False
    assert name_spec.codec_kind == "literal"
    assert name_spec.ndarray_validation_targets == ()

    assert children_spec.property_kind == "object"
    assert children_spec.is_optional is True
    assert children_spec.is_container is True
    assert children_spec.codec_kind == "object"
    assert children_spec.ndarray_validation_targets == ()
    assert children_spec.container_origin is list
    assert children_spec.property_cls is Stage1ChildrenProp
    assert children_spec.resolved_value_type is Stage1Child
    assert children_spec.object_target_classes == (Stage1Child,)
    assert children_spec.object_target_cls is Stage1Child
    assert children_spec.data_range_datatype_iris == ()
    assert children_spec.cardinality_min == 0
    assert children_spec.cardinality_max == float("inf")

    assert tuple_spec.container_origin is tuple
    assert tuple_spec.codec_kind == "tuple_rdf_list"
    assert tuple_spec.ndarray_validation_targets == ()
    assert tuple_spec.tuple_element_type is int
    assert tuple_spec.data_range_datatype_iris == (str(XSD.integer),)
    assert tuple_spec.type_adapter.validate_python([1, 2, 3]) == (1, 2, 3)

    assert ndarray_spec.property_kind == "data"
    assert ndarray_spec.codec_kind == "ndarray"
    assert len(ndarray_spec.ndarray_validation_targets) == 1
    assert ndarray_spec.data_range_datatype_iris == ()
    assert ndarray_spec.cardinality_min == 0
    assert ndarray_spec.cardinality_max == 1


def test_stage1_get_field_spec_for_computed_field():
    spec = Stage1ComputedModel.get_field_spec("comp_values")

    assert isinstance(spec, ResolvedFieldSpec)
    assert spec.field_name == "comp_values"
    assert spec.property_iri == Stage1ComputedProp.predicate_iri
    assert spec.is_computed is True
    assert spec.property_kind == "data"
    assert spec.is_container is True
    assert spec.container_origin is list
    assert get_origin(spec.resolved_value_type) is list
    assert get_args(spec.resolved_value_type) == (float,)
    assert spec.data_range_datatype_iris == (str(XSD.double),)
    assert spec.cardinality_min == 0
    assert spec.cardinality_max == float("inf")
    assert spec.type_adapter.validate_python([1, 2.5]) == [1.0, 2.5]


def test_stage1_get_field_specs_expose_canonical_values():
    specs = Stage1Model.get_field_specs()

    assert set(specs) == {"name", "children", "coords", "array"}
    assert specs["name"] is Stage1Model.get_field_spec("name")

    spec = specs["children"]
    assert spec.resolved_value_type is Stage1Child
    assert spec.cardinality_min == 0
    assert spec.cardinality_max == float("inf")
    assert spec.is_container is True
    assert spec.data_range_datatype_iris == ()


def test_stage1_object_union_field_spec_exposes_target_metadata():
    spec = Stage1UnionHolder.get_field_spec("target")

    assert spec.property_kind == "object"
    assert spec.property_iri == Stage1UnionTargetProp.predicate_iri
    assert spec.property_cls is Stage1UnionTargetProp
    assert spec.is_optional is True
    assert spec.is_container is False
    assert spec.object_target_classes == (Stage1UnionLeft, Stage1UnionRight)
    assert spec.object_target_cls is None
    assert spec.data_range_datatype_iris == ()


def test_stage1_ensure_model_ready_rebuilds_once(monkeypatch):
    calls = {"count": 0, "kwargs": []}
    original = Stage1Model.model_rebuild.__func__

    def wrapped(cls, *args, **kwargs):
        calls["count"] += 1
        calls["kwargs"].append(dict(kwargs))
        return original(cls, *args, **kwargs)

    monkeypatch.setattr(Stage1Model, "model_rebuild", classmethod(wrapped))

    Stage1Model._model_ready = False
    Stage1Model.__field_spec_cache__ = {}

    Stage1Model._ensure_model_ready()
    Stage1Model._ensure_model_ready()

    assert calls["count"] == 1
    assert calls["kwargs"] == [{"force": True}]
    assert Stage1Model.get_field_spec("name").resolved_value_type is str


def test_stage1_irirefs_does_not_eagerly_build_inherited_field_specs(monkeypatch):
    calls: list[tuple[str, str]] = []
    original = GraphBaseModel._build_field_spec.__func__

    def wrapped(cls, field_name: str):
        calls.append((cls.__name__, field_name))
        return original(cls, field_name)

    monkeypatch.setattr(GraphBaseModel, "_build_field_spec", classmethod(wrapped))

    eager_parent_prop = DatatypeProperty.create_from_base(
        "Stage1EagerParentProp", Stage1Ontology
    )
    eager_child_prop = DatatypeProperty.create_from_base(
        "Stage1EagerChildProp", Stage1Ontology
    )

    @Stage1Ontology.irirefs(parent_name=eager_parent_prop)
    class Stage1EagerParent(GraphBaseModel):
        parent_name: str

    calls.clear()

    @Stage1Ontology.irirefs(child_name=eager_child_prop)
    class Stage1EagerChild(Stage1EagerParent):
        child_name: str

    assert calls == []

    specs = Stage1EagerChild.get_field_specs()

    assert set(specs) == {"parent_name", "child_name"}
    assert calls == [
        ("Stage1EagerChild", "parent_name"),
        ("Stage1EagerChild", "child_name"),
    ]


def test_stage1_dynamic_create_model_get_field_spec():
    DynStage1 = create_model(  # type: ignore[call-overload]
        "DynStage1",
        dyn_name=(Optional[str], None),
        __base__=GraphBaseModel,
    )
    DynStage1Prop = DatatypeProperty.create_from_base("DynStage1Prop", Stage1Ontology)
    DynStage1 = Stage1Ontology.irirefs(dyn_name=DynStage1Prop)(DynStage1)

    spec = DynStage1.get_field_spec("dyn_name")

    assert isinstance(spec, ResolvedFieldSpec)
    assert spec.field_name == "dyn_name"
    assert spec.property_iri == DynStage1Prop.predicate_iri
    assert spec.resolved_value_type is str
    assert spec.is_optional is True
    assert spec.cardinality_min == 0
    assert spec.cardinality_max == 1


def test_stage1_inherited_forward_ref_resolves_for_subclass_field_lookup():
    # Pydantic may or may not leave the inherited annotation as a raw ForwardRef
    # depending on class creation timing. The behavior we need is that OGM field
    # lookup resolves the inherited target type without a manual rebuild step.
    parent_spec = Stage1InheritedForwardBase.get_field_spec("targets")
    child_spec = Stage1InheritedForwardChild.get_field_spec("targets")

    assert parent_spec.property_kind == "object"
    assert child_spec.property_kind == "object"
    assert parent_spec.object_target_cls is Stage1InheritedForwardTarget
    assert child_spec.object_target_cls is Stage1InheritedForwardTarget
    assert parent_spec.resolved_value_type is Stage1InheritedForwardTarget
    assert child_spec.resolved_value_type is Stage1InheritedForwardTarget
    assert parent_spec.cardinality_min == 0
    assert child_spec.cardinality_min == 0
    assert parent_spec.cardinality_max == float("inf")
    assert child_spec.cardinality_max == float("inf")


def test_stage1_inherited_forward_ref_resolves_when_subclass_defined_after_target():
    # This mirrors the inherited ForwardRef shape behind the force=True rebuild:
    # the base class is declared before the target exists, but the subclass is
    # declared only after the target is in scope.
    spec = Stage1LateInheritedForwardChild.get_field_spec("late_targets")

    assert spec.property_kind == "object"
    assert spec.container_origin is list
    assert spec.object_target_cls is Stage1LateInheritedForwardTarget
    assert spec.resolved_value_type is Stage1LateInheritedForwardTarget
    assert spec.cardinality_min == 0
    assert spec.cardinality_max == float("inf")


def test_stage1_field_spec_hydration_surfaces_build_errors(monkeypatch):
    original = Stage1Model._build_field_spec.__func__

    def wrapped(cls, field_name: str):
        if field_name == "name":
            raise ValueError("boom")
        return original(cls, field_name)

    monkeypatch.setattr(Stage1Model, "_build_field_spec", classmethod(wrapped))
    Stage1Model._model_ready = False
    Stage1Model.__field_spec_cache__ = {}

    with pytest.raises(ValueError, match="boom"):
        Stage1Model.get_field_specs()

    assert Stage1Model._model_ready is False
    assert Stage1Model.__field_spec_cache__ == {}
