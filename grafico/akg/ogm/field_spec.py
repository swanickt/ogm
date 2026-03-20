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
    property_cls: type[Any] | None
    object_target_classes: tuple[type[Any], ...]
    ndarray_validation_targets: tuple[Any, ...]
    is_computed: bool
    is_optional: bool
    container_origin: type | None
    tuple_element_type: Any | None
    resolved_value_type: Any
    cardinality_min: int
    cardinality_max: int | float
    constraint_metadata: tuple[Any, ...]
    data_range_datatype_iris: tuple[str, ...]
    codec_kind: FieldCodecKind
    type_adapter: TypeAdapter[Any]

    @property
    def is_container(self) -> bool:
        return self.container_origin is not None

    @property
    def object_target_cls(self) -> type[Any] | None:
        if self.property_kind != "object":
            return None
        if len(self.object_target_classes) != 1:
            return None
        return self.object_target_classes[0]
