from __future__ import annotations

from typing import Any, List, Union, get_args, get_origin, Optional, Callable
from typing_inspection import typing_objects

from rdflib import Literal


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


def coerce_scalar(v: Any, tp: Any) -> Any:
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


def shape_from_annotation(values: List[Any], ann: Any) -> Any:
    """Shape a list of values into the correct container/scalar according to the annotation.

    - If annotation is List/Set/etc., construct that container from values.
    - If Union[T, ...], shape using the first alternative's container when it has one.
    - Otherwise, reduce to single value or keep list when multiple.
    """
    # Treat typing.Literal[...] as scalar, not a container
    try:
        if typing_objects.is_literal(get_origin(ann)):
            return values[0] if len(values) == 1 else (None if not values else values)
    except Exception:
        pass
    origin = get_origin(ann)
    if origin is not None and origin is not Union:
        try:
            return origin(values)
        except Exception:
            return values
    if origin is Union:
        args = get_args(ann)
        inner = args[0] if args else Any
        inner_origin = get_origin(inner)
        # If inner is Literal[...] treat as scalar
        try:
            if typing_objects.is_literal(inner_origin):
                return (
                    values[0] if len(values) == 1 else (None if not values else values)
                )
        except Exception:
            pass
        if inner_origin is not None:
            try:
                return inner_origin(values)
            except Exception:
                return values
        return values[0] if len(values) == 1 else None
    return values[0] if len(values) == 1 else (None if not values else values)
