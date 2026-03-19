from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import TypeAdapter


@dataclass(frozen=True)
class ResolvedFieldSpec:
    field_name: str
    property_iri: str
    property_kind: Literal["object", "data"]
    declared_annotation: Any
    runtime_annotation: Any
    is_computed: bool
    is_optional: bool
    is_container: bool
    container_origin: type | None
    element_annotation: Any
    python_type: Any
    object_target_cls: type[Any] | None
    cardinality_min: int
    cardinality_max: int | float
    constraint_metadata: tuple[Any, ...]
    union_member_annotations: tuple[Any, ...]
    uses_rdf_list: bool
    uses_ndarray_codec: bool
    type_adapter: TypeAdapter[Any]
