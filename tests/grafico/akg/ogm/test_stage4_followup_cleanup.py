from __future__ import annotations

from typing import ClassVar, Literal

import numpy as np
import pytest
from numpydantic import NDArray, Shape
from pydantic import PrivateAttr, computed_field

import grafico.akg.ogm.graph_views as ogm_graph_views
from grafico.akg.ogm import (
    BaseOntology,
    DatatypeProperty,
    GraphBaseModel,
    KnowledgeGraph,
)
from grafico.akg.query import RdflibClient


class Stage4FollowupOntology(BaseOntology):
    base_url: ClassVar[str] = "https://example.org/"
    namespace: ClassVar[str] = "stage4_followup"


Stage4FollowupTupleProp = DatatypeProperty.create_from_base(
    "Stage4FollowupTupleProp",
    Stage4FollowupOntology,
)
Stage4FollowupArrayProp = DatatypeProperty.create_from_base(
    "Stage4FollowupArrayProp",
    Stage4FollowupOntology,
)
Stage4FollowupUnionProp = DatatypeProperty.create_from_base(
    "Stage4FollowupUnionProp",
    Stage4FollowupOntology,
)
Stage4FollowupLiteralProp = DatatypeProperty.create_from_base(
    "Stage4FollowupLiteralProp",
    Stage4FollowupOntology,
)
Stage4FollowupStatusProp = DatatypeProperty.create_from_base(
    "Stage4FollowupStatusProp",
    Stage4FollowupOntology,
)


@Stage4FollowupOntology.irirefs(coords=Stage4FollowupTupleProp)
class Stage4FollowupComputedTupleHolder(GraphBaseModel):
    _coords: tuple[int, int] = PrivateAttr(default=(9, 9))

    @computed_field(return_type=tuple[int, int])
    @property
    def coords(self) -> tuple[int, int]:
        return self._coords

    @coords.setter
    def coords(self, value: tuple[int, int]) -> None:
        self._coords = value


@Stage4FollowupOntology.irirefs(array_val=Stage4FollowupArrayProp)
class Stage4FollowupComputedArrayHolder(GraphBaseModel):
    _array: np.ndarray = PrivateAttr(
        default_factory=lambda: np.full((2, 3), 9.0, dtype=np.float64)
    )

    @computed_field
    @property
    def array_val(self) -> NDArray[Shape["2,3"], np.float64]:  # type: ignore[valid-type]
        return self._array

    @array_val.setter
    def array_val(self, value) -> None:
        self._array = value


@Stage4FollowupOntology.irirefs(value=Stage4FollowupUnionProp)
class Stage4FollowupUnionHolder(GraphBaseModel):
    value: str | int | bool


@Stage4FollowupOntology.irirefs(value=Stage4FollowupLiteralProp)
class Stage4FollowupLiteralHolder(GraphBaseModel):
    value: Literal[41, 42]


@Stage4FollowupOntology.irirefs(status=Stage4FollowupStatusProp)
class Stage4FollowupSetterFailureHolder(GraphBaseModel):
    _status: str = PrivateAttr(default="local")

    @computed_field(return_type=str)
    @property
    def status(self) -> str:
        return self._status

    @status.setter
    def status(self, value: str) -> None:
        raise ValueError("setter-failed")


def _client_for_subject(
    model_cls: type[GraphBaseModel],
    instance_iri: str,
    values: dict[str, object],
) -> RdflibClient:
    g = ogm_graph_views.build_subject_graph_from_mapping(
        values,
        instance_iri,
        model_cls.get_field_specs(),
        model_cls.rdf_type,
    )
    return RdflibClient(g)


def test_stage4_followup_pull_existing_instance_updates_computed_tuple():
    KnowledgeGraph.clear_object_lookup()
    local = Stage4FollowupComputedTupleHolder(
        instance_iri="https://example.org/stage4_followup/tuple-existing"
    )

    pulled = Stage4FollowupComputedTupleHolder.pull_from_kg(
        local.instance_iri,
        _client_for_subject(
            Stage4FollowupComputedTupleHolder,
            local.instance_iri,
            {"coords": (1, 2)},
        ),
        recursive_depth=0,
    )[0]

    assert pulled is local
    assert pulled.coords == (1, 2)


def test_stage4_followup_pull_existing_instance_updates_computed_ndarray():
    KnowledgeGraph.clear_object_lookup()
    local = Stage4FollowupComputedArrayHolder(
        instance_iri="https://example.org/stage4_followup/array-existing"
    )
    remote = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)

    pulled = Stage4FollowupComputedArrayHolder.pull_from_kg(
        local.instance_iri,
        _client_for_subject(
            Stage4FollowupComputedArrayHolder,
            local.instance_iri,
            {"array_val": remote},
        ),
        recursive_depth=0,
    )[0]

    assert pulled is local
    assert np.array_equal(pulled.array_val, remote)


def test_stage4_followup_pull_new_instance_applies_computed_ndarray_remote_value():
    KnowledgeGraph.clear_object_lookup()
    instance_iri = "https://example.org/stage4_followup/array-new"
    remote = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)

    pulled = Stage4FollowupComputedArrayHolder.pull_from_kg(
        instance_iri,
        _client_for_subject(
            Stage4FollowupComputedArrayHolder,
            instance_iri,
            {"array_val": remote},
        ),
        recursive_depth=0,
    )[0]

    assert np.array_equal(pulled.array_val, remote)


@pytest.mark.parametrize(
    ("value", "expected_type"),
    [
        (42, int),
        (True, bool),
    ],
)
def test_stage4_followup_literal_codec_defers_union_coercion_to_type_adapter(
    value,
    expected_type,
):
    KnowledgeGraph.clear_object_lookup()
    inst = Stage4FollowupUnionHolder(value=value)
    client = RdflibClient(inst.graph())

    KnowledgeGraph.clear_object_lookup()
    pulled = Stage4FollowupUnionHolder.pull_from_kg(
        inst.instance_iri,
        client,
        recursive_depth=0,
    )[0]

    assert pulled.value == value
    assert type(pulled.value) is expected_type


def test_stage4_followup_literal_codec_preserves_literal_value_type():
    KnowledgeGraph.clear_object_lookup()
    inst = Stage4FollowupLiteralHolder(value=42)
    client = RdflibClient(inst.graph())

    KnowledgeGraph.clear_object_lookup()
    pulled = Stage4FollowupLiteralHolder.pull_from_kg(
        inst.instance_iri,
        client,
        recursive_depth=0,
    )[0]

    assert pulled.value == 42
    assert type(pulled.value) is int


def test_stage4_followup_new_instance_reconciliation_failures_are_visible():
    KnowledgeGraph.clear_object_lookup()
    instance_iri = "https://example.org/stage4_followup/failure-new"

    with pytest.raises(ValueError, match="setter-failed"):
        Stage4FollowupSetterFailureHolder.pull_from_kg(
            instance_iri,
            _client_for_subject(
                Stage4FollowupSetterFailureHolder,
                instance_iri,
                {"status": "remote"},
            ),
            recursive_depth=0,
        )
