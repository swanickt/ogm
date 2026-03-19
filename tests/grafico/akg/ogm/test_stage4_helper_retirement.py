import grafico.akg.ogm.utils as ogm_utils


def test_stage41_legacy_public_shape_helpers_removed_from_utils():
    assert not hasattr(ogm_utils, "shape_object_property")
    assert not hasattr(ogm_utils, "shape_from_annotation")
    assert not hasattr(ogm_utils, "coerce_scalar")
    assert not hasattr(ogm_utils, "unwrap_container_element_type")


def test_stage43b2_private_legacy_shape_helpers_removed_from_utils():
    assert not hasattr(ogm_utils, "_shape_from_annotation_legacy")
    assert not hasattr(ogm_utils, "_coerce_scalar_legacy")
    assert callable(getattr(ogm_utils, "_unwrap_container_element_type", None))
