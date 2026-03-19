from __future__ import annotations

from typing import (
    Any,
    Dict,
    List,
    Union,
    get_args,
    get_origin,
    Optional,
    Callable,
    Set,
    Tuple,
    Annotated,
)
import uuid
import copy
import logging

import rdflib
import base64
import json

import numpy as np  # type: ignore
from numpydantic import NDArray  # type: ignore
from numpydantic.ndarray import NDArrayMeta  # type: ignore
from rdflib.namespace import XSD, RDF, RDFS, OWL
from typing_inspection import typing_objects
from typing_inspection import introspection

from rdflib import Literal, Graph, BNode
from rdflib.collection import Collection  # type: ignore
from pydantic import BaseModel

from grafico.akg.ogm.exceptions import (
    FieldProcessingError,
    UnsupportedFieldTypeError,
)

# Configure logger for utils module
logger = logging.getLogger(__name__)


class EnumConstraint:
    """Lightweight constraint to represent typing.Literal enumerations.

    Stored in constraint metadata so that OWL export can emit owl:oneOf for datatypes.
    """

    __slots__ = ("values",)

    def __init__(self, values: List[Any]):
        # store as tuple for immutability during export/aggregation
        self.values = tuple(values)


def process_literal_annotation(
    ann: Any, field_name: str
) -> Tuple[type, EnumConstraint]:
    """Given a typing.Literal[...] annotation, return (base_type, EnumConstraint).

    Supports homogeneous Literal of str/int/float/bool. Raises UnsupportedFieldTypeError
    when values are empty or heterogeneous.
    """
    allowed = list(get_args(ann))
    if not allowed:
        raise UnsupportedFieldTypeError(field_name or "<unknown>", ann, "Empty Literal")
    base_types = {type(v) for v in allowed}
    if base_types <= {bool}:
        base_type = bool
    elif base_types <= {str}:
        base_type = str
    elif base_types <= {int} or base_types <= {bool, int}:
        # allow mix of bool/int since bool is subclass of int
        base_type = int
    elif base_types <= {float}:
        base_type = float
    else:
        raise UnsupportedFieldTypeError(
            field_name or "<unknown>",
            ann,
            "Literal must be homogeneous of str/int/float/bool",
        )
    return base_type, EnumConstraint(allowed)


# ---------------------------------------------------------------------------
# Unified helpers for container-related error messages
# ---------------------------------------------------------------------------


def raise_unparameterised_container_error(field_name: str, annotation: Any) -> None:
    """Raise a consistent error for bare container types like list/set/tuple/dict."""
    raise FieldProcessingError(
        f"Unparameterised container type for field (name: {field_name}, annotation: {annotation}) in OGM. "
        "If it's a built-in container type (e.g. `list`, `set`, etc.), please consider adding a type hint like `list[int]`, `set[str]`, etc."
    )


def raise_container_generic_alias_error(field_name: str, annotation: Any) -> None:
    """Raise an error for unsupported bare typing aliases like Tuple, List, Set, Dict without parameters."""
    raise FieldProcessingError(
        f"Unsupported type as annotation for field (name: {field_name}, annotation: {annotation}) in OGM. "
        "If it's a container type (e.g. `Tuple`, `List`, `Set`, `Dict`, etc.), please consider adding a type hint like `List[int]`, `Set[str]`, etc."
    )


def raise_dict_mapping_unsupported_error(field_name: str, annotation: Any) -> None:
    """Raise a consistent error for Mapping/Dict container annotations which are currently unsupported."""
    # Preserve the original exception type to avoid breaking callers/tests
    raise UnsupportedFieldTypeError(field_name, annotation, "dict type")


def make_literal(
    item: Any, cast_python_to_xsd: Optional[Callable[[type], Any]] = None
) -> Literal:
    """Create an rdflib Literal with an appropriate datatype when possible.

    - Strings are emitted without explicit xsd datatype.
    - Non-strings try to map to XSD via provided cast_python_to_xsd; fallback to default Literal.
    - On failure, fallback to string representation.
    """
    try:
        if isinstance(item, str):
            return Literal(item)
        if cast_python_to_xsd is not None:
            try:
                dt = cast_python_to_xsd(type(item))
            except Exception:
                dt = None
            return Literal(item, datatype=dt) if dt else Literal(item)
        # no caster provided: rely on rdflib's default inference
        return Literal(item)
    except Exception:
        return Literal(str(item))


# ============================================================================
# NDArray (numpydantic.NDArray) helpers (single JSON literal)
# ============================================================================

# Custom datatype IRI for JSON-encoded ndarray payload
# TODO this needs to be moved to a common location
AKG_NDARRAY_DATATYPE_IRI = rdflib.URIRef(
    "https://elagente.com/grafico/datatype/ndarray"
)


def is_ndarray_annotation(ann: Any) -> bool:
    """Heuristically determine whether an annotation denotes a numpydantic NDArray (or plain numpy.ndarray).

    Supports:
    - NDArray (parameterised or bare) e.g. NDArray[Shape['*'], np.float64]
    - Optional/Union wrapping NDArray
    - Plain numpy.ndarray (treated as supported for serialization path)
    Detection Strategy (short-circuit order):
        1. Unwrap Annotated
        2. If Union/Optional: recurse quickly
        3. Type/meta-class check via NDArrayMeta when available
        4. Direct identity (ann is NDArray)
        5. repr()/string prefix ("NDArray[" / "NDArray") fallback
        6. Plain numpy ndarray identity
    """
    try:
        # 1. Union / Optional early
        origin = get_origin(ann)
        if origin is Union:
            return any(
                is_ndarray_annotation(a) for a in get_args(ann) if a is not type(None)
            )

        # 2. Unwrap Annotated after removing Union wrapper; typical pattern Annotated[NDArray[...], ...]
        if get_origin(ann) is Annotated:
            ann = get_args(ann)[0]

        # 3. Meta-class detection (parameterised NDArray annotations are instances of NDArrayMeta)
        # this is due to the fact that NDArray we import is from the ndarray.pyi stub file, i.e.
        # `NDArray = TShape | TDtype | H5ArrayPath | typing.Tuple[typing.Union[pathlib.Path, str], str] | H5Proxy | Numpyndarray`
        # this is different from the actual NDArray class in numpydantic.ndarray.py
        try:
            # Parameterised NDArray object itself is NOT a class, but its type is NDArrayMeta
            if isinstance(ann, NDArrayMeta):  # type: ignore[arg-type]
                return True
        except Exception as e:
            logger.debug(f"NDArrayMeta instance check failed: {e}")

        # 4. Direct identity (bare NDArray generic)
        try:
            if ann is NDArray:  # type: ignore[comparison-overlap]
                return True
        except Exception as e:
            logger.debug(f"NDArray identity check failed: {e}")

        # 5. Repr-based fallback (covers cases where origin/meta detection fails silently)
        # `NDArray[Shape["2,3"], np.float32]` would look like this when repr()'d
        # NDArray[Shape['2, 3'], <class 'numpy.float32'>]
        try:
            ann_str = repr(ann)
            if ann_str.startswith("NDArray[") or ann_str == "NDArray":
                return True
        except Exception as e:
            logger.debug(f"NDArray repr check failed: {e}")

        # 6. Plain numpy ndarray annotation
        try:
            if ann is np.ndarray:
                return True
        except Exception as e:
            logger.debug(f"numpy.ndarray identity check failed: {e}")
        return False
    except Exception as e:
        logger.warning(f"is_ndarray_annotation failed for {ann}: {e}")
        return False


def parse_ndarray_annotation(
    ann: Any,
) -> Tuple[Optional[Tuple[Any, ...]], Optional[Any]]:
    """Parse an NDArray annotation returning (shape_spec, dtype_spec).

    shape_spec: tuple of shape elements (may include symbolic strings) or None
    dtype_spec: numpy dtype object or Python type / None
    """
    if not is_ndarray_annotation(ann):
        return None, None
    try:
        # Unwrap Annotated -> first arg
        if get_origin(ann) is Annotated:
            ann = get_args(ann)[0]
        # Unwrap Optional/Union by selecting first NDArray-like member
        if get_origin(ann) is Union:
            for a in get_args(ann):
                if a is type(None):
                    continue
                if is_ndarray_annotation(a):
                    ann = a
                    break

        # Direct NDArrayMeta path: parameterised NDArray objects carry __args__ = (ShapeSpec, DTypeSpec)
        if isinstance(ann, NDArrayMeta):  # type: ignore[name-defined]
            raw_args = getattr(ann, "__args__", ()) or ()
        else:
            # Fallback: typing.get_args for any residual generic-like wrappers (usually empty for NDArray)
            raw_args = get_args(ann) or ()

        if len(raw_args) < 2:
            return None, None
        shape_arg, dtype_arg = raw_args[0], raw_args[1]

        # Extract shape elements (restricted semantics):
        # Only two accepted patterns for shape_arg:
        #   1. Shape["2,2"] (or similar) -> an object exposing __args__ with the dimension tokens
        #   2. A plain string literal "2,2" (after Literal[...] evaluation) -> split on ','
        # Any other form now raises to surface unexpected annotation forms early.
        shape_spec: Optional[Tuple[Any, ...]] = None
        try:
            if hasattr(shape_arg, "__args__") and getattr(shape_arg, "__args__"):
                raw_parts = tuple(getattr(shape_arg, "__args__"))  # type: ignore
                shape_spec = tuple(str(p).strip() for p in raw_parts)
            elif isinstance(shape_arg, str):
                if "," in shape_arg:
                    shape_spec = tuple(part.strip() for part in shape_arg.split(","))
                else:
                    shape_spec = (shape_arg,)
            else:
                raise ValueError(
                    f"Unsupported NDArray shape annotation component: {shape_arg!r}. Expected Shape[\"a,b\"] or string literal 'a,b'."
                )
        except Exception as e:
            raise ValueError(
                f"Failed parsing NDArray shape annotation: {shape_arg!r} ({e})"
            ) from e

        # DType resolution: try numpy dtype coercion first
        dtype_spec: Optional[Any] = None
        try:
            if dtype_arg is not None:
                try:
                    dtype_spec = np.dtype(dtype_arg)  # type: ignore
                except Exception:
                    dtype_spec = dtype_arg
        except Exception:
            dtype_spec = None
        return shape_spec, dtype_spec
    except Exception:
        return None, None


def encode_ndarray(arr) -> str:
    """Encode numpy ndarray to canonical JSON (base64 value form).

    New canonical form (v2):
        {"type":"numpy","dtype":"<dtype>","shape":[d1,d2,...],"value":"<base64-bytes>"}

    Rationale:
      - Reduces JSON size for large, dense arrays (compared to nested lists)
      - Avoids Python float -> JSON number expansion overhead
      - Preserves dtype exactly (no coercion via JSON parser)
    """
    if not isinstance(arr, np.ndarray):  # type: ignore
        arr = np.asarray(arr)
    try:
        raw = base64.b64encode(arr.tobytes()).decode("ascii")
        payload = {
            "type": "numpy",
            "dtype": str(arr.dtype),
            "shape": list(arr.shape),
            "value": raw,
        }
        return json.dumps(payload, separators=(",", ":"))
    except Exception as e:  # pragma: no cover
        raise RuntimeError(f"Failed NDArray base64 serialization: {e}") from e


def decode_ndarray(json_str: str):
    """Decode NDArray JSON supporting base64 format.

    Accepted forms:
      {"type":"numpy","dtype":"float64","shape":[...],"value":"<base64>"}
    """
    try:
        payload = json.loads(json_str)
    except Exception as e:  # pragma: no cover
        raise ValueError(f"Invalid NDArray JSON: {e}") from e

    if not isinstance(payload, dict):
        raise ValueError("NDArray JSON payload must be an object")

    dtype = payload.get("dtype")
    if dtype is None:
        raise ValueError("NDArray JSON missing 'dtype'")
    try:
        np.dtype(dtype)  # validate dtype
    except Exception as e:
        raise ValueError(f"Invalid dtype '{dtype}': {e}") from e

    value = payload.get("value")
    shape = payload.get("shape")

    # New base64 path
    if isinstance(value, str):
        if shape is None:
            raise ValueError("Base64 NDArray form requires 'shape'")
        if not isinstance(shape, (list, tuple)) or not all(
            isinstance(d, int) and d >= 0 for d in shape
        ):
            raise ValueError("Invalid 'shape' in NDArray JSON")
        try:
            raw = base64.b64decode(value)
            arr = np.frombuffer(raw, dtype=dtype)
            expected_size = int(np.prod(shape)) if shape else 1
            if arr.size != expected_size:
                raise ValueError(
                    f"Byte length does not match expected size (got {arr.size}, expected {expected_size})"
                )
            arr = arr.reshape(tuple(shape))
            if not arr.flags.writeable:  # type: ignore
                arr = arr.copy()
            return arr
        except Exception as e:  # pragma: no cover
            raise ValueError(f"Failed base64 NDArray decode: {e}") from e

    raise ValueError("Unsupported NDArray JSON 'value' form")


def validate_ndarray_shape_dtype(arr: np.ndarray, ann: Any) -> None:  # type: ignore
    """Validate ndarray via numpydantic's own NDArray meta validation.

    Instead of replicating shape/dtype checks, delegate to the NDArrayMeta
    callable which internally invokes interface validation (shape + dtype).

    Falls back silently when annotation isn't an NDArray; raises ValueError
    with a concise message on failure.
    """
    if not is_ndarray_annotation(ann):
        return

    # Unwrap Annotated / Optional[NDArray]/Union[...] to find the NDArray spec object
    target = ann
    origin = get_origin(target)
    if origin is Annotated:
        target = get_args(target)[0]
        origin = get_origin(target)

    # Collect candidate NDArrayMeta validators (support Union of NDArray variants)
    candidates: list[Any] = []
    if get_origin(target) is Union:
        for a in get_args(target):
            if a is type(None):  # Optional component
                continue
            if isinstance(a, NDArrayMeta):
                candidates.append(a)
    elif isinstance(target, NDArrayMeta):  # single NDArray spec
        candidates.append(target)

    if not candidates:
        return  # no concrete NDArray meta to validate against

    errors: list[str] = []
    for cand in candidates:
        try:
            cand(arr)  # NDArrayMeta.__call__ performs validation
            return  # success on first matching alternative
        except Exception as e:  # collect and continue trying other alternatives
            errors.append(str(e))

    # If none succeeded, raise aggregated error
    raise ValueError(
        "NDArray validation failed for all Union alternatives: "
        + " | ".join(errors[:3])  # limit size in message
        + (" (truncated)" if len(errors) > 3 else "")
    )


# TODO think about a design that stores the hashed base64? might save space for large molecules?
# def ndarray_hash(arr) -> str:
#     try:
#         if not isinstance(arr, np.ndarray):  # type: ignore
#             arr = np.asarray(arr)
#         h = hashlib.sha256(arr.tobytes()).hexdigest()
#         return h
#     except Exception:
#         return ""


def _coerce_scalar_legacy(v: Any, tp: Any) -> Any:
    """Coerce a single scalar value v to type tp, with boolean-friendly handling.

    If tp is not a type, returns v or str(v) as best effort.
    """
    try:
        if tp is bool:
            if isinstance(v, bool):
                return v
            return str(v).strip().lower() in ("true", "1")
        if isinstance(tp, type):
            return tp(v)
        return str(v)
    except Exception:
        return v


def _shape_from_annotation_legacy(values: List[Any], ann: Any) -> Any:
    """Shape a list of values into the correct container/scalar according to the annotation.

    - If annotation is List/Set/etc., construct that container from values.
    - If Union[T, ...], shape using the first alternative's container when it has one.
    - Otherwise, reduce to single value or keep list when multiple.
    """
    # Prefer centralized analysis to avoid scattered get_origin/get_args logic
    try:
        # Treat typing.Literal[...] as scalar, not a container
        if typing_objects.is_literal(get_origin(ann)):
            return values[0] if len(values) == 1 else (None if not values else values)

        analysis = analyze_annotation(ann)

        # Empty input handling
        if not values:
            # If the chosen/main shape is a container, return an empty container of that type
            if analysis.is_container:
                if analysis.container_origin is list:
                    return list()
                if analysis.container_origin is set:
                    return set()
                if analysis.container_origin is tuple:
                    return tuple()
                if analysis.container_origin is frozenset:
                    return frozenset()
            # For Union[...] prefer an empty container if any alternative is a container; else None
            if analysis.union_args:
                for alt in analysis.union_args:
                    alt_origin = get_origin(alt)
                    if alt_origin is list:
                        return list()
                    if alt_origin is set:
                        return set()
                    if alt_origin is tuple:
                        return tuple()
                    if alt_origin is frozenset:
                        return frozenset()
            # Optional[Scalar] or plain Scalar
            return None

        # Non-empty input
        if analysis.is_container:
            if analysis.container_origin is list:
                return list(values)
            if analysis.container_origin is set:
                return set(values)
            if analysis.container_origin is tuple:
                return tuple(values)
            if analysis.container_origin is frozenset:
                return frozenset(values)
            # Fallback to original values if unknown container type
            return values

        # Scalar or Union with scalar-first semantics
        origin = get_origin(ann)
        if origin is Union:
            args = get_args(ann) or ()
            inner = args[0] if args else Any
            inner_origin = get_origin(inner)
            # Literal first alt -> scalar semantics
            try:
                if typing_objects.is_literal(inner_origin):
                    return values[0] if len(values) == 1 else None
            except Exception as e:
                logger.debug(
                    f"Failed to check Literal type for Union first alternative: {e}"
                )
            # If first alt is a container, construct that container type
            if inner_origin is not None:
                try:
                    return inner_origin(values)
                except Exception:
                    return values
            # First alt scalar -> single value or None on multiplicity
            return values[0] if len(values) == 1 else None

        # Plain scalar: single value; preserve original behavior for multi-valued
        return values[0] if len(values) == 1 else (values if values else None)
    except Exception:
        # Conservative fallback mirroring legacy behavior
        return values[0] if len(values) == 1 else (None if not values else values)


# --- Shared helpers moved from core to avoid duplication ---

# Copy rdflib's python->XSD mapping and normalize string mapping
_PY_TO_XSD_RULES = copy.deepcopy(rdflib.term._GenericPythonToXSDRules)
for pType, (castFunc, dType) in list(_PY_TO_XSD_RULES):
    if pType == str:
        _PY_TO_XSD_RULES.remove((pType, (castFunc, dType)))
        # Keep original cast function but ensure XSD string datatype
        _PY_TO_XSD_RULES.append((pType, (castFunc, XSD.string)))


def cast_python_to_xsd(python_clz):
    """Map a Python class to an rdflib XSD datatype URIRef when known.

    Falls back to None when not found.
    """
    for pType, (castFunc, dType) in _PY_TO_XSD_RULES:
        if python_clz == pType:
            return dType
    return None


def trim_iri(iri: Union[str, List[str]]) -> Union[str, List[str]]:
    """Trim angle brackets and whitespace from IRI strings (or list of them)."""
    if isinstance(iri, list):
        return [trim_iri(i) for i in iri]
    if isinstance(iri, str):
        return iri.strip().lstrip("<").rstrip(">")
    return iri


def to_set(p: Any) -> Set[Any]:
    """Coerce a value into a set with the project's existing semantics.

    - Falsy values (None, 0, False, "", empty containers) yield an empty set.
    - set/frozenset returns a new set with the same elements.
    - list/tuple returns a set of its items.
    - Otherwise, wrap the value in a singleton set.
    """
    # Special-case numpy arrays: their truth value is ambiguous; treat empty size==0 as falsy
    try:
        if isinstance(p, np.ndarray) or (
            getattr(p, "__class__", None)
            and getattr(p.__class__, "__module__", "").startswith("numpy")
            and hasattr(p, "shape")
        ):
            size = 0
            try:
                size = int(getattr(p, "size", 0))
            except Exception as e:
                # If no size available, assume non-empty singleton
                logger.debug(f"Failed to get numpy array size, assuming singleton: {e}")
                size = 1
            return set() if size == 0 else {p}
    except Exception as e:
        # Fall through to standard truthiness semantics
        logger.debug(f"Exception during numpy array special handling in to_set: {e}")
    # Standard truthiness for scalars/containers
    if p:  # rely on normal truthiness for everything else
        if isinstance(p, (set, frozenset)):
            return set(p)
        if isinstance(p, (list, tuple)):
            return set(p)
        return {p}
    return set()


def build_fetched_mapping(
    owner_cls: Any,
    object_properties_dict: Dict[str, Any],
    data_properties_dict: Dict[str, Any],
    rdfs_properties_dict: Dict[str, Any],
) -> Dict[str, Any]:
    """Assemble the unified 'fetched' mapping used by reconciliation.

    Normalizes data properties to set semantics except for:
    - tuple-annotated fields (kept as tuple)
    - NDArray-annotated fields (kept as ndarray)

    Object properties and rdfs properties are passed through as-is.

    This mirrors the shaping performed in core.pull_from_kg to avoid code duplication
    and keep both existing-instance and new-instance paths consistent.
    """
    dp_shaped: Dict[str, Any] = {}
    for k, v in (data_properties_dict or {}).items():
        try:
            # Inspect field annotation, if available, to decide shaping
            try:
                field_info = getattr(owner_cls, "model_fields", {}).get(k)  # type: ignore[attr-defined]
                ann = field_info.annotation if field_info else None
            except Exception:
                ann = None

            if ann is not None:
                analysis = analyze_annotation(ann)
                # Keep tuple-annotated fields as-is (tuple semantics)
                if analysis.is_container and analysis.container_origin is tuple:
                    dp_shaped[k] = copy.deepcopy(v)
                    continue
                # Preserve NDArray-annotated fields directly (no set wrapping)
                if analysis.is_ndarray:
                    dp_shaped[k] = copy.deepcopy(v)
                    continue

            # Default: coerce to set semantics
            dp_shaped[k] = to_set(copy.deepcopy(v))
        except Exception:
            dp_shaped[k] = to_set(copy.deepcopy(v))

    fetched: Dict[str, Any] = {}
    fetched.update(object_properties_dict or {})
    fetched.update(dp_shaped)
    fetched.update(rdfs_properties_dict or {})
    return fetched


def check_valid_url(url: str) -> str:
    """Ensure URL starts with http(s) and ends with '/' or '#'."""
    if url.startswith("http://") or url.startswith("https://"):
        return url if url[-1] in ["/", "#"] else url + "/"
    else:
        raise Exception(
            "The provide url for namespace should start with either 'http://' or 'https://'."
        )


def construct_namespace_iri(base_url: str, namespace: Optional[str]) -> str:
    return (
        f"{check_valid_url(base_url)}{namespace}" if namespace is not None else base_url
    )


def construct_rdf_type(namespace_iri: str, class_name: str) -> str:
    return f"{check_valid_url(namespace_iri)}{class_name}"


def init_instance_iri(namespace_iri: str, class_name: str) -> str:
    return f"{construct_rdf_type(namespace_iri, class_name)}_{str(uuid.uuid4())}"


def is_tuple_annotation(ann: Any) -> Tuple[bool, Optional[Tuple[Any, ...]]]:
    """Detect whether a type annotation denotes a tuple (possibly wrapped in Optional/Union).

    Returns (True, tuple_args) where tuple_args are the args of the tuple annotation when detected,
    otherwise (False, None).
    """
    try:
        origin = get_origin(ann)
        if origin is tuple:
            return True, get_args(ann)
        if introspection.is_union_origin(origin):
            for arg in get_args(ann):
                if get_origin(arg) is tuple:
                    return True, get_args(arg)
        return False, None
    except Exception:
        return False, None


def tuple_element_type_from_args(tuple_args: Tuple[Any, ...]) -> Optional[Any]:
    """Given typing.get_args() of a tuple annotation, infer a single element type for coercion.

    For Tuple[T, ...] or Tuple[T, T, ...] we return the first element type; for empty, None.
    """
    if not tuple_args:
        return None
    # Variable-length tuple like Tuple[T, ...]
    if len(tuple_args) == 2 and tuple_args[1] is Ellipsis:
        return tuple_args[0]
    # Fixed-length: assume homogeneous and use first
    return tuple_args[0]


def is_tuple_field(owner_cls: Any, field_name: str) -> bool:
    """Return True if the given field on the owner class is annotated as a tuple container.

    Unwraps Annotated[...] and leverages _is_tuple_annotation to detect tuple types.
    """
    try:
        model_fields = getattr(owner_cls, "model_fields", {}) or {}
        field_info = model_fields.get(field_name)
        if field_info is None:
            return False
        ann = field_info.annotation
        analysis = analyze_annotation(ann)
        return bool(analysis.is_container and analysis.container_origin is tuple)
    except Exception:
        return False


def create_owl_datatype_restriction(
    g: Graph, base_datatype: rdflib.term.Identifier, constraints: List[Any]
):
    if not constraints:
        return base_datatype

    # create blank node for the restriction
    restriction = BNode()
    g.add((restriction, RDF.type, RDFS.Datatype))
    g.add((restriction, RDF.type, OWL.Restriction))
    g.add((restriction, OWL.onDatatype, base_datatype))

    # create list of restrictions
    restrictions_list = BNode()
    g.add((restriction, OWL.withRestrictions, restrictions_list))

    restriction_nodes = []
    for constraint in constraints:
        constraint_node = BNode()
        restriction_nodes.append(constraint_node)

        # handle different types of constraints
        if hasattr(constraint, "gt"):
            # greater than (exclusive)
            g.add(
                (
                    constraint_node,
                    XSD.minExclusive,
                    Literal(constraint.gt, datatype=base_datatype),
                )
            )
        elif hasattr(constraint, "ge"):
            # greater than or equal (inclusive)
            g.add(
                (
                    constraint_node,
                    XSD.minInclusive,
                    Literal(constraint.ge, datatype=base_datatype),
                )
            )
        elif hasattr(constraint, "lt"):
            # less than (exclusive)
            g.add(
                (
                    constraint_node,
                    XSD.maxExclusive,
                    Literal(constraint.lt, datatype=base_datatype),
                )
            )
        elif hasattr(constraint, "le"):
            # less than or equal (inclusive)
            g.add(
                (
                    constraint_node,
                    XSD.maxInclusive,
                    Literal(constraint.le, datatype=base_datatype),
                )
            )
        elif hasattr(constraint, "min_length"):
            # string minimum length
            g.add(
                (
                    constraint_node,
                    XSD.minLength,
                    Literal(constraint.min_length, datatype=XSD.nonNegativeInteger),
                )
            )
        elif hasattr(constraint, "max_length"):
            # string maximum length
            g.add(
                (
                    constraint_node,
                    XSD.maxLength,
                    Literal(constraint.max_length, datatype=XSD.nonNegativeInteger),
                )
            )
        elif hasattr(constraint, "pattern"):
            # regular expression pattern
            g.add((constraint_node, XSD.pattern, Literal(constraint.pattern)))

    # create rdf list for restrictions
    if restriction_nodes:
        current_list_node = restrictions_list
        for i, node in enumerate(restriction_nodes):
            g.add((current_list_node, RDF.first, node))
            if i < len(restriction_nodes) - 1:
                next_list_node = BNode()
                g.add((current_list_node, RDF.rest, next_list_node))
                current_list_node = next_list_node
            else:
                g.add((current_list_node, RDF.rest, RDF.nil))
    else:
        g.add((restrictions_list, RDF.rest, RDF.nil))

    return restriction


def create_owl_data_one_of(g: Graph, values: List[Any]):
    """Create an OWL data range node using owl:oneOf over given Python values.

    Returns a blank node representing the rdfs:Datatype with an owl:oneOf RDF list
    of typed literals. The literals are deduplicated by (type, value) while preserving
    first-seen order.
    """
    # blank node for data range
    data_range = BNode()
    g.add((data_range, RDF.type, RDFS.Datatype))

    # create rdf:List of literals
    one_of_list = BNode()
    g.add((data_range, OWL.oneOf, one_of_list))

    seen = set()
    literal_nodes = []
    for v in values:
        key = (type(v), v)
        if key in seen:
            continue
        seen.add(key)
        dtype = cast_python_to_xsd(type(v))
        # rdflib Literal accepts None datatype; for consistency, booleans/ints/floats/str
        # get explicit XSD types via cast_python_to_xsd
        literal_nodes.append(Literal(v, datatype=dtype))

    # build the RDF list
    if literal_nodes:
        current = one_of_list
        for i, lit in enumerate(literal_nodes):
            g.add((current, RDF.first, lit))
            if i < len(literal_nodes) - 1:
                nxt = BNode()
                g.add((current, RDF.rest, nxt))
                current = nxt
            else:
                g.add((current, RDF.rest, RDF.nil))
    else:
        g.add((one_of_list, RDF.rest, RDF.nil))

    return data_range


def build_owl_union_node(
    g: Graph, items: List[rdflib.term.Identifier], *, is_datatype: bool = False
) -> rdflib.term.Identifier:
    """Build an OWL unionOf node for the given items.

    - Returns the single item directly when len(items) == 1
    - Otherwise creates a blank node of OWL.Class (or RDFS.Datatype) with an owl:unionOf RDF list
    """
    if not items:
        raise ValueError("Cannot build union node for empty items.")
    if len(items) == 1:
        return items[0]

    holder = BNode()
    head = BNode()
    g.add((holder, RDF.type, RDFS.Datatype if is_datatype else OWL.Class))
    g.add((holder, OWL.unionOf, head))
    Collection(g, head, items)
    return holder


# ----------------------------------------------------------------------------
# Minimal shared type helpers to reduce boilerplate in core
# ----------------------------------------------------------------------------


def unwrap_container_element_type(tp: Any) -> Any:
    """Return the element type T from common container annotations, else the type itself.

    Handles:
    - List[T], Set[T], FrozenSet[T]
    - Tuple[T, ...] and homogeneous fixed-length Tuple[T, T, ...] -> T
    - Optional[Container[T]] / Union[Container[T], None] -> T
    - Annotated[<above>, ...] -> unwraps and recurses

    If no element type can be determined, returns the input type unchanged.
    """
    try:
        # Unwrap Annotated[...] first
        if get_origin(tp) is Annotated:
            args = get_args(tp)
            if args:
                return unwrap_container_element_type(args[0])

        origin = get_origin(tp)
        args = get_args(tp) or ()

        if origin in (list, set, frozenset):
            return args[0] if args else tp

        if origin is tuple:
            if len(args) == 2 and args[1] is Ellipsis:
                return args[0]
            if len(args) >= 1:
                # Assume homogeneous tuple and use first arg
                return args[0]
            return tp

        if origin is Union:
            # Prefer a container alternative if present; otherwise first non-None
            non_none = [a for a in args if a is not type(None)]
            if not non_none:
                return tp
            # Try to find a container among non-none args
            for alt in non_none:
                alt_origin = get_origin(alt)
                if alt_origin in (list, set, frozenset, tuple):
                    return unwrap_container_element_type(alt)
            # Otherwise, fall back to unwrapping the first alternative
            return unwrap_container_element_type(non_none[0])

        return tp
    except Exception:
        return tp


# ----------------------------------------------------------------------------
# Small, central annotation analyzer to reduce container vs scalar branching
# ----------------------------------------------------------------------------


class AnnotationAnalysis(BaseModel):
    """Lightweight summary of an annotation's container/scalar shape.

    Fields:
    - is_container: True if the main shape is a container (list/set/frozenset/tuple)
    - container_origin: the typing origin (list, set, frozenset, tuple) or None
    - element_type: the element type for containers, else the scalar/base type
    - is_optional: True if Union[..., None]
    - union_args: the non-None args for Union; empty tuple otherwise
    - is_ndarray: True if the annotation denotes an NDArray
    """

    is_container: bool
    container_origin: Optional[Any]
    element_type: Any
    is_optional: bool
    union_args: Tuple[Any, ...]
    is_ndarray: bool


def analyze_annotation(ann: Any) -> AnnotationAnalysis:
    """Analyze an annotation to extract container/scalar shape and flags.

    - Unwrap Annotated
    - Detect Optional/Union and collect non-None args
    - Prefer a container alternative for container checks; else first non-None arg
    - Derive element_type via unwrap_container_element_type
    - Flag NDArray annotations
    """
    try:
        original = ann
        # Unwrap Annotated first for structural analysis
        if get_origin(ann) is Annotated:
            args = get_args(ann)
            if args:
                ann = args[0]

        is_optional = False
        chosen = ann
        union_args: Tuple[Any, ...] = ()
        origin = get_origin(ann)
        # Handle both typing.Union and PEP 604 unions (e.g., T | None)
        if introspection.is_union_origin(origin):
            args = tuple(get_args(ann))
            non_none = tuple(a for a in args if a is not type(None))
            union_args = non_none
            is_optional = len(non_none) != len(args)
            # Choose a representative: prefer a container alt if any
            chosen = non_none[0] if non_none else ann
            for a in non_none:
                a_origin = get_origin(a)
                if a_origin in (list, set, frozenset, tuple):
                    chosen = a
                    break

        chosen_origin = get_origin(chosen)
        is_container = chosen_origin in (list, set, frozenset, tuple)
        container_origin = chosen_origin if is_container else None
        element_type = unwrap_container_element_type(chosen)

        # If no top-level union was found but the container's element type is a Union
        # (e.g., list[Union[X, Z]]), treat those union members as union_args for analysis.
        if not union_args and is_container:
            et_origin = get_origin(element_type)
            if introspection.is_union_origin(et_origin):
                et_args = tuple(
                    a for a in get_args(element_type) if a is not type(None)
                )
                if et_args:
                    union_args = et_args
        ndarray_flag = is_ndarray_annotation(original)

        return AnnotationAnalysis(
            is_container=is_container,
            container_origin=container_origin,
            element_type=element_type,
            is_optional=is_optional,
            union_args=union_args,
            is_ndarray=ndarray_flag,
        )
    except Exception:
        # Conservative fallback: scalar, non-optional, not ndarray
        return AnnotationAnalysis(
            is_container=False,
            container_origin=None,
            element_type=ann,
            is_optional=False,
            union_args=(),
            is_ndarray=is_ndarray_annotation(ann),
        )
