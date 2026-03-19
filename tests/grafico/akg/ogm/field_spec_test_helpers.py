from __future__ import annotations

from itertools import count

from pydantic.fields import FieldInfo

from grafico.akg.ogm import BaseOntology, DatatypeProperty, GraphBaseModel


class FieldSpecTestOntology(BaseOntology):
    base_url = "https://example.org/"
    namespace = "field_spec_test"


_TEMP_MODEL_COUNTER = count()


def unpack_field_info_via_field_spec(field_name: str, field_info: FieldInfo):
    """Test helper that routes legacy tuple expectations through `_build_field_spec()`."""

    index = next(_TEMP_MODEL_COUNTER)
    prop_cls = DatatypeProperty.create_from_base(
        f"FieldSpecTestProp{index}", FieldSpecTestOntology
    )
    temp_cls = type(
        f"FieldSpecTestModel{index}",
        (GraphBaseModel,),
        {"__module__": __name__},
    )
    temp_cls.__irirefs__ = {field_name: prop_cls.predicate_iri}
    temp_cls.model_fields = {field_name: field_info}
    temp_cls.model_computed_fields = {}

    spec = temp_cls._build_field_spec(field_name)
    return (
        spec.resolved_value_type,
        spec.cardinality_min,
        spec.cardinality_max,
        list(spec.constraint_metadata),
    )
