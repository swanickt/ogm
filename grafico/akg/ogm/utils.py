from __future__ import annotations

from dataclasses import dataclass
from typing import (
    Any,
    List,
    get_args,
    get_origin,
    Optional,
    Set,
    Tuple,
    Annotated,
)
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from fractions import Fraction
from xml.dom.minidom import Document

import rdflib
import base64
import json

import numpy as np  # type: ignore
from numpydantic import NDArray  # type: ignore
from numpydantic.ndarray import NDArrayMeta  # type: ignore
from rdflib.namespace import XSD, RDF, RDFS, OWL
from typing_inspection import introspection

from rdflib import Literal, Graph, BNode, URIRef
from pydantic import BaseModel
from rdflib.util import from_n3

from grafico.akg.ogm.exceptions import (
    UnsupportedFieldTypeError,
)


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


# ============================================================================
# NDArray (numpydantic.NDArray) helpers (single JSON literal)
# ============================================================================

# Custom datatype IRI for JSON-encoded ndarray payload
# TODO this needs to be moved to a common location
AKG_NDARRAY_DATATYPE_IRI = rdflib.URIRef(
    "https://elagente.com/grafico/datatype/ndarray"
)


def _inspect_ndarray_annotation(ann: Any) -> Tuple[bool, Tuple[Any, ...]]:
    found_ndarray = False
    validation_targets: list[Any] = []

    def visit(current: Any) -> None:
        nonlocal found_ndarray

        if get_origin(current) is Annotated:
            args = get_args(current) or ()
            if args:
                visit(args[0])
            return

        if introspection.is_union_origin(get_origin(current)):
            for arg in get_args(current):
                if arg is type(None):
                    continue
                visit(arg)
            return

        if isinstance(current, NDArrayMeta):
            found_ndarray = True
            if current not in validation_targets:
                validation_targets.append(current)
            return

        if current is NDArray or current is np.ndarray:
            found_ndarray = True

    visit(ann)
    return found_ndarray, tuple(validation_targets)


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
    except (
        AttributeError,
        OverflowError,
        TypeError,
        ValueError,
    ) as e:  # pragma: no cover
        raise RuntimeError(f"Failed NDArray base64 serialization: {e}") from e


def decode_ndarray(json_str: str):
    """Decode NDArray JSON supporting base64 format.

    Accepted forms:
      {"type":"numpy","dtype":"float64","shape":[...],"value":"<base64>"}
    """
    try:
        payload = json.loads(json_str)
    except (TypeError, json.JSONDecodeError) as e:  # pragma: no cover
        raise ValueError(f"Invalid NDArray JSON: {e}") from e

    if not isinstance(payload, dict):
        raise ValueError("NDArray JSON payload must be an object")

    dtype = payload.get("dtype")
    if dtype is None:
        raise ValueError("NDArray JSON missing 'dtype'")
    try:
        np.dtype(dtype)  # validate dtype
    except (TypeError, ValueError) as e:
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
        except (TypeError, ValueError) as e:  # pragma: no cover
            raise ValueError(f"Failed base64 NDArray decode: {e}") from e

    raise ValueError("Unsupported NDArray JSON 'value' form")


def validate_ndarray_shape_dtype(
    arr: np.ndarray, validation_targets: Tuple[Any, ...]
) -> None:  # type: ignore
    """Validate ndarray against cached numpydantic NDArray targets.

    Runtime validation should consume the normalized field spec, not reopen
    raw annotations. Each target is an NDArrayMeta alternative extracted during
    field-spec construction.
    """
    if not validation_targets:
        return

    errors: list[str] = []
    for cand in validation_targets:
        try:
            cand(arr)  # NDArrayMeta.__call__ performs validation
            return  # success on first matching alternative
        except (
            TypeError,
            ValueError,
        ) as e:  # collect and continue trying other alternatives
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


# --- Shared helpers moved from core to avoid duplication ---

_PYTHON_TO_XSD: dict[type[Any], Any] = {
    str: XSD.string,
    float: XSD.double,
    bool: XSD.boolean,
    int: XSD.integer,
    Decimal: XSD.decimal,
    datetime: XSD.dateTime,
    date: XSD.date,
    time: XSD.time,
    timedelta: XSD.dayTimeDuration,
    Document: RDF.XMLLiteral,
    Fraction: OWL.rational,
}


def cast_python_to_xsd(python_clz):
    """Map a Python class to an rdflib datatype URIRef when known."""
    return _PYTHON_TO_XSD.get(python_clz)


def as_uri_ref(value: str | URIRef) -> URIRef:
    """Build a URIRef from either a raw IRI string or an already-bracketed N3 IRI."""
    if isinstance(value, URIRef):
        return value

    if not isinstance(value, str):
        raise TypeError(f"Expected str or URIRef, got {type(value)!r}.")

    candidate = value.strip()
    if candidate.startswith("<") and candidate.endswith(">"):
        term = from_n3(candidate)
        if not isinstance(term, URIRef):
            raise TypeError(f"Expected IRI term, got {type(term)!r}.")
        return term
    return URIRef(candidate)


def iri_n3(value: str | URIRef) -> str:
    """Return the canonical N3 form for an IRI value."""
    return as_uri_ref(value).n3()


def append_rdf_list(
    g: Graph,
    head: rdflib.term.Node,
    items: List[rdflib.term.Identifier],
) -> None:
    """Delegate RDF list cell wiring to Graph.collection() for non-empty lists."""
    if items:
        collection = g.collection(head)
        collection += items
    else:
        g.add((head, RDF.rest, RDF.nil))


def to_set(p: Any) -> Set[Any]:
    """Coerce scalar/container inputs into a set after ndarray ownership moved to codecs."""
    if not p:
        return set()
    if isinstance(p, (set, frozenset)):
        return set(p)
    if isinstance(p, (list, tuple)):
        return set(p)
    return {p}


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

    append_rdf_list(g, restrictions_list, restriction_nodes)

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

    append_rdf_list(g, one_of_list, literal_nodes)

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
    append_rdf_list(g, head, items)
    return holder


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
    - ndarray_validation_targets: concrete NDArrayMeta branches cached for runtime validation
    - object_target_types: Graph-model target branches discovered from the annotation
    """

    is_container: bool
    container_origin: Optional[Any]
    element_type: Any
    is_optional: bool
    union_args: Tuple[Any, ...]
    is_ndarray: bool
    ndarray_validation_targets: Tuple[Any, ...]
    object_target_types: Tuple[type[Any], ...]


@dataclass(frozen=True)
class _InspectedAnnotationTree:
    normalized_root: Any
    is_ndarray: bool
    ndarray_validation_targets: Tuple[Any, ...]
    object_target_types: Tuple[type[Any], ...]


def _inspect_annotation_tree(ann: Any) -> _InspectedAnnotationTree:
    object_target_types: list[type[Any]] = []
    ndarray_validation_targets: list[Any] = []
    found_ndarray = False

    def inspect(current: Any) -> Any:
        nonlocal found_ndarray

        origin = get_origin(current)
        if origin is Annotated:
            args = get_args(current) or ()
            if args:
                return inspect(args[0])
            return current

        if introspection.is_union_origin(origin):
            for arg in get_args(current):
                if arg is type(None):
                    continue
                inspect(arg)
            return current

        if origin in (list, set, frozenset):
            args = get_args(current) or ()
            if args:
                inspect(args[0])
            return current

        if origin is tuple:
            for arg in get_args(current):
                if arg is Ellipsis:
                    continue
                inspect(arg)
            return current

        if (
            isinstance(current, NDArrayMeta)
            or current is NDArray
            or current is np.ndarray
        ):
            found_ndarray = True
            if (
                isinstance(current, NDArrayMeta)
                and current not in ndarray_validation_targets
            ):
                ndarray_validation_targets.append(current)

        if (
            isinstance(current, type)
            and issubclass(current, BaseModel)
            and hasattr(current, "rdf_type")
            and current not in object_target_types
        ):
            object_target_types.append(current)

        return current

    normalized_root = inspect(ann)
    return _InspectedAnnotationTree(
        normalized_root=normalized_root,
        is_ndarray=found_ndarray,
        ndarray_validation_targets=tuple(ndarray_validation_targets),
        object_target_types=tuple(object_target_types),
    )


def analyze_annotation(ann: Any) -> AnnotationAnalysis:
    """Analyze an annotation to extract container/scalar shape and flags.

    - Unwrap Annotated
    - Detect Optional/Union and collect non-None args
    - Prefer a container alternative for container checks; else first non-None arg
    - Derive container element type directly from the chosen structural branch
    - Collect NDArray/object-target branches while walking the same annotation tree
    """
    try:
        inspected = _inspect_annotation_tree(ann)
        ann = inspected.normalized_root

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
        chosen_args = tuple(get_args(chosen) or ())
        if chosen_origin in (list, set, frozenset):
            element_type = chosen_args[0] if chosen_args else chosen
        elif chosen_origin is tuple:
            if len(chosen_args) == 2 and chosen_args[1] is Ellipsis:
                element_type = chosen_args[0]
            elif chosen_args:
                element_type = chosen_args[0]
            else:
                element_type = chosen
        else:
            element_type = chosen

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

        return AnnotationAnalysis(
            is_container=is_container,
            container_origin=container_origin,
            element_type=element_type,
            is_optional=is_optional,
            union_args=union_args,
            is_ndarray=inspected.is_ndarray,
            ndarray_validation_targets=inspected.ndarray_validation_targets,
            object_target_types=inspected.object_target_types,
        )
    except (AttributeError, TypeError, ValueError):
        # Conservative fallback: scalar, non-optional, not ndarray
        is_ndarray, validation_targets = _inspect_ndarray_annotation(ann)
        return AnnotationAnalysis(
            is_container=False,
            container_origin=None,
            element_type=ann,
            is_optional=False,
            union_args=(),
            is_ndarray=is_ndarray,
            ndarray_validation_targets=validation_targets,
            object_target_types=(),
        )
