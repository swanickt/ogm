from __future__ import annotations

import math
from typing import ClassVar, get_args, get_origin

from pydantic import PrivateAttr, computed_field

import grafico.akg.ogm.utils as ogm_utils
from grafico.akg.ogm import (
    BaseOntology,
    DatatypeProperty,
    GraphBaseModel,
    ObjectProperty,
)


class Stage42Ontology(BaseOntology):
    base_url: ClassVar[str] = "https://example.org/"
    namespace: ClassVar[str] = "stage42"


Stage42ChildrenProp = ObjectProperty.create_from_base(
    "Stage42ChildrenProp", Stage42Ontology
)
Stage42ComputedProp = DatatypeProperty.create_from_base(
    "Stage42ComputedProp", Stage42Ontology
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


def test_stage42_public_unpack_helpers_removed_from_utils():
    assert not hasattr(ogm_utils, "unpack_field_info")
    assert not hasattr(ogm_utils, "unpack_computed_field_info")
    assert callable(getattr(ogm_utils, "_unpack_field_info_legacy", None))
    assert callable(getattr(ogm_utils, "_unpack_computed_field_info_legacy", None))


def test_stage42_get_field_spec_replaces_legacy_field_info_facade():
    assert not hasattr(GraphBaseModel, "get_field_info_for_ogm")
    assert not hasattr(GraphBaseModel, "_process_field_info_cache")
    assert callable(getattr(GraphBaseModel, "_hydrate_field_spec_cache", None))
    assert "__field_info_cache__" not in Stage42Holder.__dict__

    spec = Stage42Holder.get_field_spec("children")
    assert spec.python_type is Stage42Node
    assert spec.cardinality_min == 0
    assert math.isinf(spec.cardinality_max)
    assert spec.annotation_analysis.is_container is True
    assert spec.annotation_analysis.container_origin is list

    computed_spec = Stage42Computed.get_field_spec("values")
    assert get_origin(computed_spec.python_type) is list
    assert get_args(computed_spec.python_type) == (float,)
    assert computed_spec.cardinality_min == 0
    assert math.isinf(computed_spec.cardinality_max)


def test_stage42_canonical_field_spec_does_not_call_legacy_unpack_helpers(
    monkeypatch,
):
    def fail(*args, **kwargs):
        raise AssertionError("legacy unpack helper should not be used")

    monkeypatch.setattr(ogm_utils, "_unpack_field_info_legacy", fail)
    monkeypatch.setattr(ogm_utils, "_unpack_computed_field_info_legacy", fail)

    spec = Stage42Holder._build_field_spec("children")
    computed_spec = Stage42Computed._build_field_spec("values")

    assert spec.python_type is Stage42Node
    assert get_origin(computed_spec.python_type) is list
