from __future__ import annotations

import inspect
import math
from typing import Annotated, ClassVar, Literal, Optional, get_args, get_origin

import pytest
from annotated_types import Gt, Le
from pydantic import Field, PrivateAttr, TypeAdapter, computed_field
from rdflib.namespace import XSD

import grafico.akg.ogm.core as ogm_core
import grafico.akg.ogm.utils as ogm_utils
from grafico.akg.ogm import (
    BaseOntology,
    DatatypeProperty,
    GraphBaseModel,
    ObjectProperty,
)
from grafico.akg.ogm.core import _translate_core_schema_to_field_spec_components


class Stage42Ontology(BaseOntology):
    base_url: ClassVar[str] = "https://example.org/"
    namespace: ClassVar[str] = "stage42"


Stage42ChildrenProp = ObjectProperty.create_from_base(
    "Stage42ChildrenProp", Stage42Ontology
)
Stage42ComputedProp = DatatypeProperty.create_from_base(
    "Stage42ComputedProp", Stage42Ontology
)
Stage42UnionProp = DatatypeProperty.create_from_base(
    "Stage42UnionProp", Stage42Ontology
)


@Stage42Ontology.irirefs()
class Stage42Node(GraphBaseModel):
    pass


@Stage42Ontology.irirefs(children=Stage42ChildrenProp)
class Stage42Holder(GraphBaseModel):
    children: list[Stage42Node] = []


@Stage42Ontology.irirefs(values=Stage42ComputedProp)
class Stage42Computed(GraphBaseModel):
    _values: list[float] = PrivateAttr(default_factory=lambda: [1.0, 2.0])

    @computed_field(return_type=list[float])
    @property
    def values(self) -> list[float]:
        return self._values


@Stage42Ontology.irirefs(status=Stage42UnionProp)
class Stage42UnionHolder(GraphBaseModel):
    status: str | int | bool


def test_stage42_public_unpack_helpers_removed_from_utils():
    assert not hasattr(ogm_utils, "unpack_field_info")
    assert not hasattr(ogm_utils, "unpack_computed_field_info")
    assert not hasattr(ogm_utils, "_unpack_field_info_legacy")
    assert not hasattr(ogm_utils, "_unpack_computed_field_info_legacy")


def test_stage42_split_core_schema_walk_helpers_removed_from_core():
    assert not hasattr(ogm_core, "_translate_core_schema_python_type")
    assert not hasattr(ogm_core, "_translate_core_schema_cardinality")

    source = inspect.getsource(_translate_core_schema_to_field_spec_components)
    assert "_translate_core_schema_python_type" not in source
    assert "_translate_core_schema_cardinality" not in source


def test_stage42_get_field_spec_replaces_legacy_field_info_facade():
    assert not hasattr(GraphBaseModel, "get_field_info_for_ogm")
    assert not hasattr(GraphBaseModel, "_process_field_info_cache")
    assert callable(getattr(GraphBaseModel, "_hydrate_field_spec_cache", None))
    assert "__field_info_cache__" not in Stage42Holder.__dict__

    spec = Stage42Holder.get_field_spec("children")
    assert "python_type" not in type(spec).__dataclass_fields__
    assert spec.resolved_value_type is Stage42Node
    assert spec.cardinality_min == 0
    assert math.isinf(spec.cardinality_max)
    assert spec.is_container is True
    assert spec.container_origin is list

    computed_spec = Stage42Computed.get_field_spec("values")
    assert get_origin(computed_spec.resolved_value_type) is list
    assert get_args(computed_spec.resolved_value_type) == (float,)
    assert computed_spec.cardinality_min == 0
    assert math.isinf(computed_spec.cardinality_max)


def test_stage42_field_spec_exposes_stable_shape_without_annotation_analysis():
    spec = Stage42Holder.get_field_spec("children")
    union_spec = Stage42UnionHolder.get_field_spec("status")

    assert not hasattr(spec, "annotation_analysis")
    assert not hasattr(spec, "declared_annotation")
    assert not hasattr(spec, "runtime_annotation")
    assert not hasattr(spec, "python_type")
    assert "is_container" not in type(spec).__dataclass_fields__
    assert "uses_rdf_list" not in type(spec).__dataclass_fields__
    assert "uses_ndarray_codec" not in type(spec).__dataclass_fields__
    assert "object_target_cls" not in type(spec).__dataclass_fields__
    assert "python_type" not in type(spec).__dataclass_fields__
    assert "element_annotation" not in type(spec).__dataclass_fields__
    assert "union_member_annotations" not in type(spec).__dataclass_fields__
    assert "ndarray_annotation" not in type(spec).__dataclass_fields__
    assert spec.is_container is True
    assert spec.codec_kind == "object"
    assert spec.ndarray_validation_targets == ()
    assert spec.container_origin is list
    assert spec.tuple_element_type is None
    assert spec.object_target_cls is Stage42Node
    assert spec.resolved_value_type is Stage42Node
    assert spec.data_range_datatype_iris == ()

    assert not hasattr(union_spec, "annotation_analysis")
    assert not hasattr(union_spec, "declared_annotation")
    assert not hasattr(union_spec, "runtime_annotation")
    assert not hasattr(union_spec, "python_type")
    assert "element_annotation" not in type(union_spec).__dataclass_fields__
    assert "union_member_annotations" not in type(union_spec).__dataclass_fields__
    assert "ndarray_annotation" not in type(union_spec).__dataclass_fields__
    assert union_spec.is_container is False
    assert union_spec.codec_kind == "literal"
    assert union_spec.ndarray_validation_targets == ()
    assert union_spec.tuple_element_type is None
    assert union_spec.data_range_datatype_iris == (
        str(XSD.string),
        str(XSD.integer),
        str(XSD.boolean),
    )


def test_stage42_canonical_field_spec_still_resolves_after_unpack_helper_removal():
    spec = Stage42Holder._build_field_spec("children")
    computed_spec = Stage42Computed._build_field_spec("values")

    assert spec.resolved_value_type is Stage42Node
    assert get_origin(computed_spec.resolved_value_type) is list


def test_stage42_core_schema_translator_handles_nested_annotated_container():
    annotation = Annotated[
        Optional[list[Annotated[int, Field(gt=0, le=100)]]],
        Field(min_length=2, max_length=10),
    ]
    adapter = TypeAdapter(annotation)

    python_type, min_card, max_card, constraint_metadata = (
        _translate_core_schema_to_field_spec_components(
            field_name="scores",
            runtime_annotation=annotation,
            core_schema=adapter.core_schema,
            is_computed=False,
        )
    )

    assert python_type is int
    assert min_card == 2
    assert max_card == 10
    assert Gt(0) in constraint_metadata
    assert Le(100) in constraint_metadata


def test_stage42_core_schema_translator_handles_literal_enum_constraints():
    annotation = Literal["draft", "done"]
    adapter = TypeAdapter(annotation)

    python_type, min_card, max_card, constraint_metadata = (
        _translate_core_schema_to_field_spec_components(
            field_name="status",
            runtime_annotation=annotation,
            core_schema=adapter.core_schema,
            is_computed=False,
        )
    )

    assert python_type is str
    assert min_card == 1
    assert max_card == 1
    enum_constraints = [
        item
        for item in constraint_metadata
        if isinstance(item, ogm_utils.EnumConstraint)
    ]
    assert len(enum_constraints) == 1
    assert tuple(enum_constraints[0].values) == ("draft", "done")


def test_stage42_core_schema_literal_translation_reuses_literal_parser(
    monkeypatch: pytest.MonkeyPatch,
):
    annotation = Literal["draft", "done"]
    adapter = TypeAdapter(annotation)
    sentinel = ogm_utils.EnumConstraint(["patched"])
    calls: list[tuple[object, str]] = []

    def fake_process_literal_annotation(ann: object, field_name: str):
        calls.append((ann, field_name))
        return str, sentinel

    monkeypatch.setattr(
        ogm_utils, "process_literal_annotation", fake_process_literal_annotation
    )

    python_type, _, _, constraint_metadata = (
        _translate_core_schema_to_field_spec_components(
            field_name="status",
            runtime_annotation=annotation,
            core_schema=adapter.core_schema,
            is_computed=False,
        )
    )

    assert calls == [(annotation, "status")]
    assert python_type is str
    assert constraint_metadata == [sentinel]


def test_stage42_field_spec_builder_no_longer_reunwraps_annotation_outputs():
    build_source = inspect.getsource(GraphBaseModel._build_field_spec)
    normalize_source = inspect.getsource(ogm_core._normalize_data_range_datatype_iris)

    assert "_unwrap_container_element_type" not in build_source
    assert "_unwrap_container_element_type" not in normalize_source


def test_stage42_core_schema_translator_no_longer_uses_public_ndarray_helper():
    source = inspect.getsource(ogm_core._translate_core_schema_node)

    assert "is_ndarray_annotation" not in source
