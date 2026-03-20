from __future__ import annotations

from typing import Annotated, get_args, get_origin

import numpy as np
from numpydantic import NDArray, Shape
from pydantic import Field

import grafico.akg.ogm.utils as ogm_utils


def test_stage41_legacy_public_shape_helpers_removed_from_utils():
    assert not hasattr(ogm_utils, "shape_object_property")
    assert not hasattr(ogm_utils, "shape_from_annotation")
    assert not hasattr(ogm_utils, "coerce_scalar")
    assert not hasattr(ogm_utils, "unwrap_container_element_type")


def test_stage43b2_private_legacy_shape_helpers_removed_from_utils():
    assert not hasattr(ogm_utils, "_shape_from_annotation_legacy")
    assert not hasattr(ogm_utils, "_coerce_scalar_legacy")
    assert not hasattr(ogm_utils, "_unwrap_container_element_type")
    assert not hasattr(ogm_utils, "_annotation_element_type")
    assert not hasattr(ogm_utils, "_collect_object_target_types")


def test_stage4_followup_tuple_shape_rediscovery_helpers_removed_from_utils():
    assert not hasattr(ogm_utils, "build_fetched_mapping")
    assert not hasattr(ogm_utils, "is_tuple_field")
    assert not hasattr(ogm_utils, "is_tuple_annotation")
    assert not hasattr(ogm_utils, "tuple_element_type_from_args")


def test_stage4_unused_container_error_helpers_removed_from_utils():
    assert not hasattr(ogm_utils, "raise_unparameterised_container_error")
    assert not hasattr(ogm_utils, "raise_container_generic_alias_error")
    assert not hasattr(ogm_utils, "raise_dict_mapping_unsupported_error")


def test_stage4_test_only_ndarray_parser_and_logger_removed_from_utils():
    assert not hasattr(ogm_utils, "parse_ndarray_annotation")
    assert not hasattr(ogm_utils, "is_ndarray_annotation")
    assert not hasattr(ogm_utils, "logger")


def _raise_if_called(*_args, **_kwargs):
    raise AssertionError("helper should not be called")


def test_stage4_annotation_analysis_derives_element_type_without_unwrap_helper():
    analysis = ogm_utils.analyze_annotation(
        Annotated[list[Annotated[int, Field(gt=0)]], Field(min_length=1)]
    )

    assert analysis.is_container is True
    assert analysis.container_origin is list
    assert get_origin(analysis.element_type) is Annotated
    assert get_args(analysis.element_type)[0] is int


def test_stage4_annotation_analysis_derives_ndarray_targets_internally():
    analysis = ogm_utils.analyze_annotation(
        Annotated[NDArray[Shape["2,3"], np.float32] | None, "meta"]  # type: ignore[valid-type]
    )

    assert analysis.is_optional is True
    assert analysis.is_ndarray is True
    assert len(analysis.ndarray_validation_targets) == 1


def test_stage4_annotation_analysis_routes_through_single_tree_inspector(
    monkeypatch,
):
    annotation = Annotated[
        NDArray[Shape["2,3"], np.float32] | None, "meta"  # type: ignore[valid-type]
    ]
    calls: list[object] = []
    original = ogm_utils._inspect_annotation_tree

    def wrapped(ann: object):
        calls.append(ann)
        return original(ann)

    monkeypatch.setattr(ogm_utils, "_inspect_annotation_tree", wrapped)

    analysis = ogm_utils.analyze_annotation(annotation)

    assert calls == [annotation]
    assert analysis.is_optional is True
    assert analysis.is_ndarray is True
    assert len(analysis.ndarray_validation_targets) == 1
