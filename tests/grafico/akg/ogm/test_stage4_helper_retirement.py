import grafico.akg.ogm.utils as ogm_utils


def test_stage41_legacy_public_shape_helpers_removed_from_utils():
    assert not hasattr(ogm_utils, "shape_object_property")
    assert not hasattr(ogm_utils, "shape_from_annotation")
    assert not hasattr(ogm_utils, "coerce_scalar")


def test_stage41_private_legacy_shape_helpers_still_exist():
    assert callable(getattr(ogm_utils, "_shape_from_annotation_legacy", None))
    assert callable(getattr(ogm_utils, "_coerce_scalar_legacy", None))
