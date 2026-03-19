from __future__ import annotations

from typing import Annotated, ClassVar, Literal

import pytest
from pydantic import Field, ValidationError

import grafico.akg.ogm.graph_views as ogm_graph_views
from grafico.akg.ogm import BaseOntology, DatatypeProperty, GraphBaseModel


class Stage32Ontology(BaseOntology):
    base_url: ClassVar[str] = "https://example.org/"
    namespace: ClassVar[str] = "stage32"


Stage32StatusProp = DatatypeProperty.create_from_base(
    "Stage32StatusProp", Stage32Ontology
)
Stage32QtyProp = DatatypeProperty.create_from_base("Stage32QtyProp", Stage32Ontology)


@Stage32Ontology.irirefs(status=Stage32StatusProp, qty=Stage32QtyProp)
class Stage32Model(GraphBaseModel):
    status: Literal["pending", "done"] = "pending"
    qty: Annotated[int, Field(gt=0)] = 1


def _build_subject_graph(subject_iri: str, fetched: dict):
    return ogm_graph_views.build_subject_graph_from_mapping(
        fetched,
        subject_iri,
        Stage32Model.get_field_specs(),
        Stage32Model.rdf_type,
    )


def test_stage32_apply_subject_graph_validates_literal_constraint():
    inst = Stage32Model()
    g = _build_subject_graph(inst.instance_iri, {"status": "invalid"})

    with pytest.raises(ValidationError):
        inst._apply_subject_graph_to_local(g, flag_connect_object=False)


def test_stage32_apply_subject_graph_validates_annotated_constraint():
    inst = Stage32Model()
    g = _build_subject_graph(inst.instance_iri, {"qty": -1})

    with pytest.raises(ValidationError):
        inst._apply_subject_graph_to_local(g, flag_connect_object=False)


def test_stage32_apply_subject_graph_accepts_valid_values():
    inst = Stage32Model()
    g = _build_subject_graph(inst.instance_iri, {"status": "done", "qty": 3})

    inst._apply_subject_graph_to_local(g, flag_connect_object=False)

    assert inst.status == "done"
    assert inst.qty == 3
