from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import TypeAdapter

FieldCodecKind = Literal["object", "literal", "tuple_rdf_list", "ndarray"]


@dataclass(frozen=True)
class ResolvedFieldSpec:
    field_name: str
    property_iri: str
    property_kind: Literal["object", "data"]
    ndarray_annotation: Any | None
    is_computed: bool
    is_optional: bool
    container_origin: type | None
    element_annotation: Any
    python_type: Any
    object_target_cls: type[Any] | None
    cardinality_min: int
    cardinality_max: int | float
    constraint_metadata: tuple[Any, ...]
    union_member_annotations: tuple[Any, ...]
    codec_kind: FieldCodecKind
    type_adapter: TypeAdapter[Any]

    @property
    def is_container(self) -> bool:
        return self.container_origin is not None
