from __future__ import annotations

import json
import numpy as np
import pytest
from typing import Annotated, ClassVar, Optional, Union
from numpydantic import NDArray, Shape
from rdflib import Literal as RDFLiteral
from rdflib import RDFS, URIRef

from grafico.akg.ogm import (
    BaseOntology,
    GraphBaseModel,
    DatatypeProperty,
    KnowledgeGraph,
)
from grafico.akg.query import RdflibClient
import grafico.akg.ogm.utils as ogm_utils
from pydantic import BaseModel, ValidationError, create_model, computed_field


# ============================================================================
# 1D Any-length positive test
# ============================================================================
BASE_URL = "https://example.org/"


class NdArrayTestOntology(BaseOntology):
    """Unified ontology for all NDArray tests (Scheme A)."""

    base_url: ClassVar[str] = BASE_URL
    namespace: ClassVar[str] = "ndarray-test"


# Data properties (positive)
ArrayDataProp = DatatypeProperty.create_from_base("Array1DProp", NdArrayTestOntology)
Array2DDataProp = DatatypeProperty.create_from_base(
    "Array2DFixedProp", NdArrayTestOntology
)
Array2DVarDataProp = DatatypeProperty.create_from_base(
    "Array2DVarProp", NdArrayTestOntology
)

# Data properties (negative / tampering scenarios)
ArrayInvalidDataProp = DatatypeProperty.create_from_base(
    "ArrayFixedShapeProp", NdArrayTestOntology
)
ArrayRangeProp = DatatypeProperty.create_from_base(
    "ArrayRangeProp", NdArrayTestOntology
)
ArrayEllipsisProp = DatatypeProperty.create_from_base(
    "ArrayEllipsisProp", NdArrayTestOntology
)


# Models (positive)
@NdArrayTestOntology.irirefs(array_field=ArrayDataProp)
class ArrayHolder(GraphBaseModel):
    array_field: Optional[NDArray[Shape["*"], np.float64]] = (  # type: ignore
        None  # any length 1D
    )


def test_ndarray_push_pull_round_trip():
    KnowledgeGraph.clear_object_lookup()
    g_client = RdflibClient()
    arr = np.arange(6, dtype=np.float64)
    inst = ArrayHolder(array_field=arr)
    inst.push_to_kg(g_client)
    triples = list(g_client.store.triples((None, None, None)))
    lit_triples = [t for t in triples if t[1].toPython() == ArrayDataProp.predicate_iri]
    assert len(lit_triples) == 1
    lit_obj = lit_triples[0][2]
    assert getattr(lit_obj, "datatype", None) == ogm_utils.AKG_NDARRAY_DATATYPE_IRI
    KnowledgeGraph.clear_object_lookup()
    pulled = ArrayHolder.pull_from_kg(inst.instance_iri, g_client)[0]
    assert isinstance(pulled.array_field, np.ndarray)
    assert pulled.array_field.shape == (6,)
    assert pulled.array_field.dtype == np.float64
    assert np.allclose(pulled.array_field, arr)
    pulled.array_field[0] = 999.0
    pulled.push_to_kg(g_client)
    KnowledgeGraph.clear_object_lookup()
    pulled2 = ArrayHolder.pull_from_kg(inst.instance_iri, g_client)[0]
    assert pulled2.array_field[0] == 999.0


# ============================================================================
# 2D Fixed positive test
# ============================================================================
@NdArrayTestOntology.irirefs(array2d_field=Array2DDataProp)
class Array2DHolder(GraphBaseModel):
    array2d_field: Optional[NDArray[Shape["3,2"], np.float64]] = None  # type: ignore


def test_ndarray_2d_round_trip():
    KnowledgeGraph.clear_object_lookup()
    g_client = RdflibClient()
    arr = np.arange(6, dtype=np.float64).reshape(3, 2)
    inst = Array2DHolder(array2d_field=arr)
    inst.push_to_kg(g_client)
    triples = list(g_client.store.triples((None, None, None)))
    lit_triples = [
        t for t in triples if t[1].toPython() == Array2DDataProp.predicate_iri
    ]
    assert len(lit_triples) == 1
    lit_obj = lit_triples[0][2]
    assert getattr(lit_obj, "datatype", None) == ogm_utils.AKG_NDARRAY_DATATYPE_IRI
    KnowledgeGraph.clear_object_lookup()
    pulled = Array2DHolder.pull_from_kg(inst.instance_iri, g_client)[0]
    assert pulled.array2d_field.shape == (3, 2)
    assert pulled.array2d_field.dtype == np.float64
    assert np.allclose(pulled.array2d_field, arr)
    pulled.array2d_field[1, 1] = 123.45
    pulled.push_to_kg(g_client)
    KnowledgeGraph.clear_object_lookup()
    pulled2 = Array2DHolder.pull_from_kg(inst.instance_iri, g_client)[0]
    assert pulled2.array2d_field[1, 1] == 123.45


# ============================================================================
# 2D Variable positive test
# ============================================================================
@NdArrayTestOntology.irirefs(array2d_field=Array2DVarDataProp)
class Array2DVarHolder(GraphBaseModel):
    array2d_field: Optional[NDArray[Shape["*,*"], np.float64]] = (  # type: ignore
        None  # any 2D shape
    )


def test_ndarray_2d_variable_round_trip():
    KnowledgeGraph.clear_object_lookup()
    g_client = RdflibClient()
    arr = np.arange(20, dtype=np.float64).reshape(4, 5) * 0.5
    inst = Array2DVarHolder(array2d_field=arr)
    inst.push_to_kg(g_client)
    triples = list(g_client.store.triples((None, None, None)))
    lit_triples = [
        t for t in triples if t[1].toPython() == Array2DVarDataProp.predicate_iri
    ]
    assert len(lit_triples) == 1
    lit_obj = lit_triples[0][2]
    assert getattr(lit_obj, "datatype", None) == ogm_utils.AKG_NDARRAY_DATATYPE_IRI
    KnowledgeGraph.clear_object_lookup()
    pulled = Array2DVarHolder.pull_from_kg(inst.instance_iri, g_client)[0]
    assert pulled.array2d_field.shape == (4, 5)
    assert np.allclose(pulled.array2d_field, arr)
    new_arr = np.arange(12, dtype=np.float64).reshape(3, 4)
    pulled.array2d_field = new_arr
    pulled.push_to_kg(g_client)
    KnowledgeGraph.clear_object_lookup()
    pulled2 = Array2DVarHolder.pull_from_kg(inst.instance_iri, g_client)[0]
    assert pulled2.array2d_field.shape == (3, 4)
    assert np.allclose(pulled2.array2d_field, new_arr)


# ============================================================================
# Negative tests (shape/dtype tampering)
# ============================================================================
@NdArrayTestOntology.irirefs(array_field=ArrayInvalidDataProp)
class FixedArray(GraphBaseModel):
    array_field: Optional[NDArray[Shape["3,2"], np.float64]] = None  # type: ignore


@NdArrayTestOntology.irirefs(range_field=ArrayRangeProp)
class RangeArray(GraphBaseModel):
    range_field: Optional[NDArray[Shape["2-4,3"], np.float64]] = (
        None  # first dim 2-4 inclusive  # type: ignore
    )


@NdArrayTestOntology.irirefs(lead_field=ArrayEllipsisProp)
class EllipsisArray(GraphBaseModel):
    lead_field: Optional[NDArray[Shape["2,..."], np.float64]] = (
        None  # first dim fixed at 2  # type: ignore
    )


def _find_literal(graph, predicate_iri: str):
    triples = list(graph.triples((None, None, None)))
    for s, p, o in triples:
        if p.toPython() == predicate_iri:
            return s, p, o
    return None


def test_shape_mismatch_on_pull():
    KnowledgeGraph.clear_object_lookup()
    g_client = RdflibClient()
    arr = np.arange(6, dtype=np.float64).reshape(3, 2)
    inst = FixedArray(array_field=arr)
    inst.push_to_kg(g_client)
    spo = _find_literal(g_client.store, ArrayInvalidDataProp.predicate_iri)
    assert spo is not None
    s, p, o = spo
    payload = json.loads(o.toPython())
    payload["value"] = np.arange(6, dtype=np.float64).reshape(2, 3).tolist()
    tampered = json.dumps(payload, separators=(",", ":"))
    g_client.store.remove((s, p, o))
    g_client.store.add(
        (s, p, RDFLiteral(tampered, datatype=ogm_utils.AKG_NDARRAY_DATATYPE_IRI))
    )
    KnowledgeGraph.clear_object_lookup()
    with pytest.raises(ValidationError):
        FixedArray.pull_from_kg(inst.instance_iri, g_client)


def test_dtype_mismatch_on_pull():
    KnowledgeGraph.clear_object_lookup()
    g_client = RdflibClient()
    arr = np.arange(6, dtype=np.float64).reshape(3, 2)
    inst = FixedArray(array_field=arr)
    inst.push_to_kg(g_client)
    spo = _find_literal(g_client.store, ArrayInvalidDataProp.predicate_iri)
    assert spo is not None
    s, p, o = spo
    payload = json.loads(o.toPython())
    payload["dtype"] = "int64"
    tampered = json.dumps(payload, separators=(",", ":"))
    g_client.store.remove((s, p, o))
    g_client.store.add(
        (s, p, RDFLiteral(tampered, datatype=ogm_utils.AKG_NDARRAY_DATATYPE_IRI))
    )
    KnowledgeGraph.clear_object_lookup()
    with pytest.raises(ValidationError):
        FixedArray.pull_from_kg(inst.instance_iri, g_client)


def test_rank_mismatch_on_pull():
    KnowledgeGraph.clear_object_lookup()
    g_client = RdflibClient()
    arr = np.arange(6, dtype=np.float64).reshape(3, 2)
    inst = FixedArray(array_field=arr)
    inst.push_to_kg(g_client)
    spo = _find_literal(g_client.store, ArrayInvalidDataProp.predicate_iri)
    assert spo is not None
    s, p, o = spo
    payload = json.loads(o.toPython())
    payload["value"] = list(range(6))  # 1D list now
    tampered = json.dumps(payload, separators=(",", ":"))
    g_client.store.remove((s, p, o))
    g_client.store.add(
        (s, p, RDFLiteral(tampered, datatype=ogm_utils.AKG_NDARRAY_DATATYPE_IRI))
    )
    KnowledgeGraph.clear_object_lookup()
    with pytest.raises(ValidationError):
        FixedArray.pull_from_kg(inst.instance_iri, g_client)


def test_shape_range_mismatch_on_pull():
    KnowledgeGraph.clear_object_lookup()
    g_client = RdflibClient()
    arr = np.arange(9, dtype=np.float64).reshape(3, 3)
    inst = RangeArray(range_field=arr)
    inst.push_to_kg(g_client)
    spo = _find_literal(g_client.store, ArrayRangeProp.predicate_iri)
    assert spo is not None
    s, p, o = spo
    payload = json.loads(o.toPython())
    payload["value"] = (
        np.arange(15, dtype=np.float64).reshape(5, 3).tolist()
    )  # first dim 5 invalid
    tampered = json.dumps(payload, separators=(",", ":"))
    g_client.store.remove((s, p, o))
    g_client.store.add(
        (s, p, RDFLiteral(tampered, datatype=ogm_utils.AKG_NDARRAY_DATATYPE_IRI))
    )
    KnowledgeGraph.clear_object_lookup()
    with pytest.raises(ValidationError):
        RangeArray.pull_from_kg(inst.instance_iri, g_client)


def test_shape_ellipsis_mismatch_on_pull():
    KnowledgeGraph.clear_object_lookup()
    g_client = RdflibClient()
    arr = np.arange(24, dtype=np.float64).reshape(2, 3, 4)  # valid first dim 2
    inst = EllipsisArray(lead_field=arr)
    inst.push_to_kg(g_client)
    spo = _find_literal(g_client.store, ArrayEllipsisProp.predicate_iri)
    assert spo is not None
    s, p, o = spo
    payload = json.loads(o.toPython())
    payload["value"] = (
        np.arange(36, dtype=np.float64).reshape(3, 3, 4).tolist()
    )  # first dim 3 invalid
    tampered = json.dumps(payload, separators=(",", ":"))
    g_client.store.remove((s, p, o))
    g_client.store.add(
        (s, p, RDFLiteral(tampered, datatype=ogm_utils.AKG_NDARRAY_DATATYPE_IRI))
    )
    KnowledgeGraph.clear_object_lookup()
    with pytest.raises(ValidationError):
        EllipsisArray.pull_from_kg(inst.instance_iri, g_client)


# ==========================================================================
# Equivalence test: encode_ndarray vs pydantic round_trip nested payload
# ==========================================================================
def test_encode_ndarray_matches_round_trip():
    class MyModel(BaseModel):
        array: NDArray[Shape["2,3"], np.float64]  # type: ignore

    model = MyModel(array=[[1, 2, 3], [4, 5, 6.23]])
    # Canonical path: encode -> decode and compare directly to original array
    encoded = ogm_utils.encode_ndarray(model.array)
    decoded = ogm_utils.decode_ndarray(encoded)
    assert isinstance(decoded, np.ndarray)
    assert decoded.shape == (2, 3)
    assert str(decoded.dtype) == "float64"
    assert np.allclose(decoded, model.array)


# ==========================================================================
# Parameterized random arrays encode/decode equivalence test
# ==========================================================================
@pytest.mark.parametrize(
    "shape_expr,shape,dtype_name",
    [
        ("*", (10,), "float64"),
        ("3,2", (3, 2), "float32"),
        ("*,*", (5, 7), "int64"),
        ("*,*,*", (2, 3, 4), "float32"),
    ],
)
def test_random_arrays_encode_decode_equivalence(shape_expr, shape, dtype_name):
    # Build NDArray annotation dynamically via eval so we can parametrize shape/dtype
    env = {"NDArray": NDArray, "Shape": Shape, "np": np}
    ann = eval(f"NDArray[Shape['{shape_expr}'], np.{dtype_name}]")  # type: ignore
    DynModel = create_model("DynModel", array=(ann, ...))  # type: ignore

    rng = np.random.default_rng(12345 + len(shape) * 17)
    if dtype_name.startswith("float"):
        arr = rng.standard_normal(shape).astype(getattr(np, dtype_name))
    elif dtype_name.startswith("int"):
        arr = rng.integers(
            low=-1000, high=1000, size=shape, dtype=getattr(np, dtype_name)
        )
    else:  # fallback (should not happen)
        arr = rng.standard_normal(shape).astype(getattr(np, dtype_name))

    # Validate via pydantic (ensures annotation + shape/dtype accepted)
    m = DynModel(array=arr)
    assert np.allclose(m.array, arr)

    # Canonical serialization round-trip
    encoded = ogm_utils.encode_ndarray(arr)
    decoded = ogm_utils.decode_ndarray(encoded)
    assert isinstance(decoded, np.ndarray)
    assert decoded.shape == arr.shape
    assert str(decoded.dtype) == str(arr.dtype)
    assert np.allclose(decoded, arr)

    # Revalidate through model using decoded array
    m2 = DynModel(array=decoded)
    assert np.allclose(m2.array, arr)


# ==========================================================================
# Shape parsing tests
# ==========================================================================
def test_parse_shape_fixed_and_dtype():
    ann = NDArray[Shape["3,2"], np.float64]  # type: ignore
    shape_spec, dtype_spec = ogm_utils.parse_ndarray_annotation(ann)
    # Current parser preserves the combined token '3, 2'
    assert shape_spec == ("3, 2",)
    assert str(dtype_spec) == "float64"


def test_parse_shape_wildcard():
    ann = NDArray[Shape["*"], np.float32]  # type: ignore
    shape_spec, dtype_spec = ogm_utils.parse_ndarray_annotation(ann)
    assert shape_spec == ("*",)
    assert str(dtype_spec) == "float32"


def test_parse_shape_with_whitespace_normalization():
    ann = NDArray[Shape["3, 2"], np.float32]  # type: ignore
    shape_spec, dtype_spec = ogm_utils.parse_ndarray_annotation(ann)
    # Whitespace is preserved inside the single token currently
    assert shape_spec == ("3, 2",)
    assert str(dtype_spec) == "float32"


def test_parse_invalid_annotation_returns_none():
    # Non NDArray annotation should yield (None, None)
    shape_spec, dtype_spec = ogm_utils.parse_ndarray_annotation(int)
    assert shape_spec is None and dtype_spec is None


def test_parse_invalid_shape_component_graceful():
    # Attempt to trigger unsupported shape component by crafting a fake NDArray-like object.
    class Fake:  # minimal object to bypass is_ndarray_annotation = False
        pass

    shape_spec, dtype_spec = ogm_utils.parse_ndarray_annotation(Fake)  # type: ignore[arg-type]
    assert shape_spec is None and dtype_spec is None


def test_is_ndarray_annotation_positive():
    ann = NDArray[Shape["2,3"], np.float32]  # type: ignore
    assert ogm_utils.is_ndarray_annotation(ann) is True


def test_is_ndarray_annotation_negative():
    assert ogm_utils.is_ndarray_annotation(list[int]) is False  # type: ignore[arg-type]


def test_is_ndarray_annotation_optional_annotated_and_numpy_positive():
    ann = Annotated[Optional[NDArray[Shape["2,3"], np.float32]], "meta"]  # type: ignore
    assert ogm_utils.is_ndarray_annotation(ann) is True
    assert ogm_utils.is_ndarray_annotation(np.ndarray) is True


def test_is_ndarray_annotation_does_not_use_repr_fallback():
    class FakeNdArrayLike:
        def __repr__(self) -> str:
            return "NDArray[Shape['2, 3'], <class 'numpy.float32'>]"

    assert ogm_utils.is_ndarray_annotation(FakeNdArrayLike()) is False


def test_parse_ndarray_annotation_supports_annotated_pep604_optional():
    ann = Annotated[NDArray[Shape["3,2"], np.float64] | None, "meta"]  # type: ignore

    shape_spec, dtype_spec = ogm_utils.parse_ndarray_annotation(ann)

    assert shape_spec == ("3, 2",)
    assert str(dtype_spec) == "float64"


# ==========================================================================
# Direct tests for validate_ndarray_shape_dtype
# ==========================================================================
def test_validate_ndarray_shape_dtype_success():
    ann = NDArray[Shape["3,2"], np.float64]  # type: ignore
    arr = np.arange(6, dtype=np.float64).reshape(3, 2)
    # Should not raise
    ogm_utils.validate_ndarray_shape_dtype(arr, ann)


def test_validate_ndarray_shape_dtype_shape_failure():
    ann = NDArray[Shape["3,2"], np.float64]  # type: ignore
    bad_arr = np.arange(6, dtype=np.float64).reshape(2, 3)  # wrong shape
    with pytest.raises(ValueError):
        ogm_utils.validate_ndarray_shape_dtype(bad_arr, ann)


def test_validate_ndarray_shape_dtype_dtype_failure():
    ann = NDArray[Shape["3,2"], np.float64]  # type: ignore
    bad_arr = np.arange(6, dtype=np.float32).reshape(3, 2)  # wrong dtype
    with pytest.raises(ValueError):
        ogm_utils.validate_ndarray_shape_dtype(bad_arr, ann)


def test_validate_ndarray_shape_dtype_optional_annotation():
    ann = Optional[NDArray[Shape["3,2"], np.float64]]  # type: ignore
    arr = np.arange(6, dtype=np.float64).reshape(3, 2)
    ogm_utils.validate_ndarray_shape_dtype(arr, ann)  # should pass


def test_validate_ndarray_shape_dtype_union_annotation():
    # Now supports exhaustive Union matching: any NDArray alternative may satisfy validation.
    ann = Union[NDArray[Shape["3,2"], np.float64], NDArray[Shape["4,3"], np.float32]]  # type: ignore
    arr_ok = np.arange(6, dtype=np.float64).reshape(3, 2)
    arr_alt = np.arange(12, dtype=np.float32).reshape(4, 3)
    # Both should validate under different alternatives
    ogm_utils.validate_ndarray_shape_dtype(arr_ok, ann)
    ogm_utils.validate_ndarray_shape_dtype(arr_alt, ann)


def test_validate_ndarray_shape_dtype_pep604_union_annotation():
    ann = NDArray[Shape["3,2"], np.float64] | NDArray[Shape["4,3"], np.float32]  # type: ignore
    bad_arr = np.arange(6, dtype=np.float32).reshape(2, 3)

    with pytest.raises(ValueError):
        ogm_utils.validate_ndarray_shape_dtype(bad_arr, ann)


def test_validate_ndarray_shape_dtype_non_ndarray_skip():
    # Passing a non-NDArray annotation should silently no-op
    arr = np.arange(6)
    ogm_utils.validate_ndarray_shape_dtype(arr, int)  # should not raise


# ==========================================================================
# TBox export test: NDArray datatype property range
# ==========================================================================
def test_tbox_export_includes_ndarray_datatype_range():
    """Ensure that when an NDArray field is mapped via irirefs, export_to_graph emits
    an rdfs:range triple pointing to the custom NDArray datatype IRI.
    """

    # Reuse the ontology and property defined above (ArrayDataProp on ArrayHolder)
    g = NdArrayTestOntology.export_to_graph()
    # Expect a triple: <ArrayDataProp.predicate_iri> rdfs:range <AKG_NDARRAY_DATATYPE_IRI>
    assert (
        URIRef(ArrayDataProp.predicate_iri),
        RDFS.range,
        ogm_utils.AKG_NDARRAY_DATATYPE_IRI,
    ) in g, "NDArray data property should declare custom ndarray JSON datatype as range"


# ==========================================================================
# Computed field NDArray tests
# ==========================================================================


class CompNdArrayOntology(BaseOntology):
    base_url: ClassVar[str] = BASE_URL
    namespace: ClassVar[str] = "comp-ndarray"


CompArrayProp = DatatypeProperty.create_from_base("CompArrayProp", CompNdArrayOntology)


@CompNdArrayOntology.irirefs(array_val=CompArrayProp)
class WithComputedArray(GraphBaseModel):
    @computed_field
    @property
    def array_val(self) -> NDArray[Shape["2,3"], np.float64]:  # type: ignore
        return np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)


def test_computed_ndarray_push_and_tbox_range():
    KnowledgeGraph.clear_object_lookup()
    inst = WithComputedArray()
    g = inst.graph()
    pred = URIRef(CompArrayProp.predicate_iri)
    lst = [o for (_, p, o) in g.triples((URIRef(inst.instance_iri), pred, None))]
    assert len(lst) == 1
    lit = lst[0]
    assert getattr(lit, "datatype", None) == ogm_utils.AKG_NDARRAY_DATATYPE_IRI
    tbox = CompNdArrayOntology.export_to_graph()
    assert (pred, RDFS.range, ogm_utils.AKG_NDARRAY_DATATYPE_IRI) in tbox


def test_computed_ndarray_pull_round_trip():
    KnowledgeGraph.clear_object_lookup()
    inst = WithComputedArray()
    g = inst.graph()
    pred = URIRef(CompArrayProp.predicate_iri)
    subj = URIRef(inst.instance_iri)
    lst = [o for (_s, _p, o) in g.triples((subj, pred, None))]
    assert len(lst) == 1
    lit = lst[0]
    assert getattr(lit, "datatype", None) == ogm_utils.AKG_NDARRAY_DATATYPE_IRI

    client = RdflibClient()
    for triple in g.triples((None, None, None)):
        client.store.add(triple)
    KnowledgeGraph.clear_object_lookup()
    pulled = WithComputedArray.pull_from_kg(inst.instance_iri, client)[0]
    arr = pulled.array_val
    assert isinstance(arr, np.ndarray)
    assert arr.shape == (2, 3)
    assert np.allclose(arr, np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
