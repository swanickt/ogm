from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Callable,
    ClassVar,
    Dict,
    List,
    Optional,
    Set,
    Tuple,
    Type,
    TypeVar,
    Union,
    _GenericAlias,
    _SpecialGenericAlias,
    _TupleType,
    _UnionGenericAlias,
    get_args,
    get_origin,
)

# =====================================================================================================================================================================
# The content of this file is modified from the following repository (twa - The World Avatar, see https://github.com/TheWorldAvatar/baselib):
# https://github.com/TheWorldAvatar/baselib/blob/cfcc8cce114fff05dcec5845678d450cd272ac36/python_wrapper/twa/data_model/base_ontology.py
# The purpose of modification is to:
# - Improve Pythonic design
# - Remove dependencies on Java libraries
# - Ensure compatibility with the latest version of Pydantic AI
# - Make it more lightweight
# The implemented modifications introduce breaking changes to the original code, so the development is done separately here
# In the future, this file could be opened as a pull request to the original repository
# Or as a pull request to the pydantic-ai repository
# =====================================================================================================================================================================
# The original license is reproduced below (https://github.com/TheWorldAvatar/baselib/blob/5427154546c08a3c6e5219f8c84016ae8ccc9db6/LICENSE.txt):
#   Copyright (C) Prof. Markus Kraft (mk306@cam.ac.uk), Cambridge CARES (https://www.cares.cam.ac.uk/), the Computational Modelling Group (https://como.ceb.cam.ac.uk/),
#   and Computational Modelling Cambridge Ltd. (https://cmcl.io).
#   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"),
#   to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,
#   and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
#   The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
#   WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
# =====================================================================================================================================================================


try:
    from typing_extensions import ParamSpec, Self
except ImportError:
    ParamSpec = TypeVar
import collections
import types

from annotated_types import Len, MaxLen, MinLen
from typing_inspection import introspection, typing_objects

# Type variables for better type inference
GraphBaseModelT = TypeVar("GraphBaseModelT", bound="GraphBaseModel")
PropertyT = TypeVar("PropertyT", bound="GraphBaseProperty")

import base64
import copy
import enum
import hashlib
import math
import time
import uuid
import warnings
from datetime import datetime

import rdflib
from pydantic import (
    BaseModel,
    Field,
    PrivateAttr,
    ValidationInfo,
    create_model,
)
from pydantic.errors import PydanticUndefinedAnnotation
from pydantic.fields import FieldInfo
from pydantic.json_schema import SkipJsonSchema
from rdflib import BNode, Graph, Literal, URIRef
from rdflib.compare import graph_diff
from rdflib.namespace import DC, OWL, RDF, RDFS, XSD

from akg.exceptions import (
    FieldProcessingError,
    ShallowObjectError,
    UnsupportedFieldTypeError,
)
from akg.query import QueryClient


class EnumConstraint:
    """Lightweight constraint to represent typing.Literal enumerations.

    Stored in constraint metadata so that OWL export can emit owl:oneOf for datatypes.
    """

    __slots__ = ("values",)

    def __init__(self, values: List[Any]):
        # store as tuple for immutability during export/aggregation
        self.values = tuple(values)


class ObjectState(enum.Enum):
    """Enum representing the state of a GraphBaseModel object."""

    SHALLOW = "shallow"  # object exists but data not loaded
    LOADING = "loading"  # object is currently being loaded from KG
    LOADED = "loaded"  # object is fully loaded with data


###--- Common Base URL ---###
RDFS_BASE_URL = "http://www.w3.org/2000/01/rdf-schema#"
RDF_BASE_URL = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
XSD_BASE_URL = "http://www.w3.org/2001/XMLSchema#"
OWL_BASE_URL = "http://www.w3.org/2002/07/owl#"
UNITS_OF_MEASURE = "http://www.ontology-of-units-of-measure.org/resource/om-2/"
W3C_TIME = "http://www.w3.org/2006/time#"


T = TypeVar("T")
""" A type variable to represent any type in Python. This is used as placeholder for any concept in the ontologies. """


def _check_valid_url(url: str) -> str:
    if url.startswith("http://") or url.startswith("https://"):
        return url if url[-1] in ["/", "#"] else url + "/"
    else:
        raise Exception(
            "The provide url for namespace should start with either 'http://' or 'https://'."
        )


def _construct_namespace_iri(base_url: str, namespace: str) -> str:
    return (
        f"{_check_valid_url(base_url)}{namespace}"
        if namespace is not None
        else base_url
    )


def _construct_rdf_type(namespace_iri: str, class_name: str) -> str:
    return f"{_check_valid_url(namespace_iri)}{class_name}"


def _init_instance_iri(namespace_iri: str, class_name: str) -> str:
    return f"{_construct_rdf_type(namespace_iri, class_name)}_{str(uuid.uuid4())}"


def _trim_iri(iri: Union[str, List[str]]) -> Union[str, List[str]]:
    if isinstance(iri, list):
        for i in range(len(iri)):
            iri[i] = _trim_iri(iri[i])
    else:
        iri = iri.strip().lstrip("<").rstrip(">")
    return iri


def _to_set(p):
    if bool(p):
        if isinstance(p, (set, frozenset)):
            p_set = set(p)
        elif isinstance(p, (list, tuple)):
            p_set = set(p)
        else:
            p_set = set([p])
    else:
        p_set = set()
    return p_set


_list = copy.deepcopy(rdflib.term._GenericPythonToXSDRules)
for pType, (castFunc, dType) in _list:
    if pType == str:
        _list.remove((pType, (castFunc, dType)))
        _list.append((pType, (castFunc, XSD.string.toPython())))


def _castPythonToXSD(python_clz):
    for pType, (castFunc, dType) in _list:
        if python_clz == pType:
            return dType


def _is_tuple_annotation(ann: Any) -> Tuple[bool, Optional[Tuple[Any, ...]]]:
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


def _tuple_element_type_from_args(tuple_args: Tuple[Any, ...]) -> Optional[Any]:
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


def create_owl_datatype_restriction(
    g: Graph, base_datatype: URIRef, constraints: List[Any]
) -> URIRef:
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


def create_owl_data_one_of(g: Graph, values: List[Any]) -> URIRef:
    """Create an OWL data range using owl:oneOf with the given literal values.

    Returns a blank node representing the data range that can be used as rdfs:range.
    """
    # blank node for data range
    data_range = BNode()
    g.add((data_range, RDF.type, RDFS.Datatype))

    # create rdf:List of literals
    one_of_list = BNode()
    g.add((data_range, OWL.oneOf, one_of_list))

    # ensure uniqueness while preserving order
    seen = set()
    literal_nodes = []
    for v in values:
        key = (type(v), v)
        if key in seen:
            continue
        seen.add(key)
        dtype = _castPythonToXSD(type(v))
        literal_nodes.append(Literal(v, datatype=dtype))

    # build RDF list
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
        # empty enumeration should not happen; still close the list properly
        g.add((one_of_list, RDF.rest, RDF.nil))

    return data_range


def unpack_field_info(field_name: str, field_info: FieldInfo):
    # TODO handle:
    # [] default values
    annotation = field_info.annotation

    def extract_annotated_metadata(
        ann: Any,
    ) -> Tuple[Any, List[Any], List[Any]]:
        """
        Extract metadata from Annotated types, separating container-level and element-level metadata.

        Returns:
            Tuple[Any, List[Any], List[Any]]: (unwrapped_type, container_metadata, element_metadata)
            - unwrapped_type: The base type with all Annotated wrappers removed
            - container_metadata: Metadata that applies to the container (e.g., list length constraints)
            - element_metadata: Metadata that applies to the elements (e.g., string length constraints)
        """
        container_metadata = []
        element_metadata = []

        # check if this is an Annotated type
        if get_origin(ann) is Annotated:
            args = get_args(ann)
            if len(args) >= 2:
                # first arg is the actual type, rest are metadata
                inner_type = args[0]
                current_metadata = []

                # process metadata items, extracting from FieldInfo objects
                for metadata_item in args[1:]:
                    if isinstance(metadata_item, FieldInfo):
                        # extract metadata from FieldInfo object
                        current_metadata.extend(metadata_item.metadata)
                    else:
                        current_metadata.append(metadata_item)

                # check if inner_type is a container type
                inner_origin = get_origin(inner_type)
                if inner_origin in (list, set, tuple, frozenset):
                    # this is a container-level annotation like Annotated[list[...], Field(...)]
                    # the metadata applies to the container itself (cardinality constraints)
                    container_metadata.extend(current_metadata)

                    # recursively process the container's inner type
                    container_args = get_args(inner_type)
                    if len(container_args) == 1:
                        (
                            inner_unwrapped,
                            inner_container_meta,
                            inner_element_meta,
                        ) = extract_annotated_metadata(container_args[0])
                        element_metadata.extend(inner_element_meta)
                        # NOTE we don't extend container_metadata with inner_container_meta
                        # because inner containers would be treated as elements at this level

                        # reconstruct the container type with unwrapped inner type
                        if inner_origin is list:
                            unwrapped_type = list[inner_unwrapped]
                        elif inner_origin is set:
                            unwrapped_type = set[inner_unwrapped]
                        elif inner_origin is tuple:
                            if (
                                len(container_args) == 2
                                and container_args[1] is Ellipsis
                            ):
                                unwrapped_type = tuple[inner_unwrapped, ...]
                            else:
                                unwrapped_type = tuple[inner_unwrapped]
                        elif inner_origin is frozenset:
                            unwrapped_type = frozenset[inner_unwrapped]

                        return (
                            unwrapped_type,
                            container_metadata,
                            element_metadata,
                        )
                    else:
                        # container without type args or complex tuple
                        return inner_type, container_metadata, element_metadata
                else:
                    # this is an element-level annotation like Annotated[int, Field(...)]
                    # the metadata applies to the element itself
                    element_metadata.extend(current_metadata)

                    # recursively process the inner type
                    (
                        inner_unwrapped,
                        inner_container_meta,
                        inner_element_meta,
                    ) = extract_annotated_metadata(inner_type)
                    element_metadata.extend(inner_element_meta)
                    container_metadata.extend(inner_container_meta)

                    return (
                        inner_unwrapped,
                        container_metadata,
                        element_metadata,
                    )

        # check if this is a container type that might contain Annotated types
        origin = get_origin(ann)
        if origin in (list, set, tuple, frozenset) and hasattr(ann, "__args__"):
            args = get_args(ann)
            if len(args) == 1:
                # container with single type argument
                (
                    inner_unwrapped,
                    inner_container_meta,
                    inner_element_meta,
                ) = extract_annotated_metadata(args[0])
                element_metadata.extend(inner_element_meta)
                # NOTE inner_container_meta would apply to nested containers, which we treat as elements

                # reconstruct the container type with unwrapped inner type
                if origin is list:
                    return (
                        list[inner_unwrapped],
                        container_metadata,
                        element_metadata,
                    )
                elif origin is set:
                    return (
                        set[inner_unwrapped],
                        container_metadata,
                        element_metadata,
                    )
                elif origin is tuple:
                    if len(args) == 2 and args[1] is Ellipsis:
                        return (
                            tuple[inner_unwrapped, ...],
                            container_metadata,
                            element_metadata,
                        )
                    else:
                        return (
                            tuple[inner_unwrapped],
                            container_metadata,
                            element_metadata,
                        )
                elif origin is frozenset:
                    return (
                        frozenset[inner_unwrapped],
                        container_metadata,
                        element_metadata,
                    )

        # check Union types (including Optional)
        elif introspection.is_union_origin(origin):
            args = get_args(ann)
            unwrapped_args = []
            for arg in args:
                (
                    unwrapped_arg,
                    arg_container_meta,
                    arg_element_meta,
                ) = extract_annotated_metadata(arg)
                unwrapped_args.append(unwrapped_arg)
                container_metadata.extend(arg_container_meta)
                element_metadata.extend(arg_element_meta)
            return (
                Union[tuple(unwrapped_args)],
                container_metadata,
                element_metadata,
            )

        # Literal type, e.g. Literal[1,2], Literal['a','b']
        elif typing_objects.is_literal(origin):
            allowed = list(get_args(ann))
            if not allowed:
                raise UnsupportedFieldTypeError("<unknown>", ann, "Empty Literal")
            base_types = {type(v) for v in allowed}
            if base_types <= {bool}:
                base_type = bool
            elif base_types <= {str}:
                base_type = str
            elif base_types <= {int} or base_types <= {bool, int}:
                base_type = int
            elif base_types <= {float}:
                base_type = float
            else:
                raise UnsupportedFieldTypeError(
                    "<unknown>",
                    ann,
                    "Literal must be homogeneous of str/int/float/bool",
                )
            element_metadata.append(EnumConstraint(allowed))
            return base_type, container_metadata, element_metadata

        # not an Annotated type or container with Annotated
        return ann, container_metadata, element_metadata

    def process_annotation(ann: Any) -> Type:
        # first, extract any Annotated metadata recursively
        (
            unwrapped_ann,
            container_metadata,
            element_metadata,
        ) = extract_annotated_metadata(ann)

        # process the unwrapped annotation
        ann_type = type(unwrapped_ann)

        # bare types: int, str, float, bool
        if ann_type is type:
            if unwrapped_ann in (int, str, float, bool):
                return unwrapped_ann
            else:
                # this is most likely a `set`, `list`, `tuple`, `dict` or a `NoneType` by themselves
                if unwrapped_ann in (set, list, tuple, dict):
                    raise FieldProcessingError(
                        f"Unparameterised container type for field (name: {field_name}, annotation: {unwrapped_ann}) in OGM. If it's a built-in container type (e.g. `list`, `set`, etc.), please consider adding a type hint like `list[int]`, `set[str]`, etc."
                    )
                else:
                    raise FieldProcessingError(
                        f"Unsupported type as annotation for field (name: {field_name}, annotation: {unwrapped_ann}) in OGM. Please provide a valid type hint. Or if you think this is a bug, please contact the developers."
                    )

        # GraphBaseModel subclasses and pydantic.BaseModel subclasses
        if ann_type in (type(GraphBaseModel), type(BaseModel)):
            return unwrapped_ann

        # enum.EnumType
        if ann_type is enum.EnumType:
            return unwrapped_ann

        # special types: Any, Self, Literal
        # TODO Any type, in theory should be handled as a Union of GraphBaseModel and primitive types
        if typing_objects.is_any(unwrapped_ann):
            raise UnsupportedFieldTypeError(field_name, unwrapped_ann, "Any type")
        # TODO Self type, which is a special case of ForwardRef
        # it means that the field is a reference to the same class
        if typing_objects.is_self(unwrapped_ann):
            raise UnsupportedFieldTypeError(field_name, unwrapped_ann, "Self type")

        # generic types: Union, List, Set, Tuple, Dict, etc.
        origin = get_origin(unwrapped_ann)
        # Union type, e.g. Union[int, str], Optional[int], Union[int, str, None], etc.
        # `Union[int, str, None]` is the same as `Optional[Union[int, str]]`
        if introspection.is_union_origin(origin):
            args = get_args(unwrapped_ann)
            none_type = type(None)
            non_none_args = tuple([arg for arg in args if arg is not none_type])
            has_none = len(non_none_args) != len(args)
            if non_none_args:
                if len(non_none_args) == 1:
                    # single type but could be container type, so we need to process it again
                    return process_annotation(non_none_args[0])
                else:
                    # this is a union of multiple types, e.g. Union[int, str]
                    return Union[non_none_args]

        # Literal type, e.g. Literal[1, 2, 3], Literal['a', 'b', 'c'], etc.
        if typing_objects.is_literal(origin):
            # Extract allowed values and ensure homogeneous base type
            allowed = list(get_args(unwrapped_ann))
            if not allowed:
                raise UnsupportedFieldTypeError(
                    field_name, unwrapped_ann, "Empty Literal"
                )
            base_types = {type(v) for v in allowed}
            # Allow bool/int/float/str; note bool is subclass of int, so check bool first
            if base_types <= {bool}:
                base_type = bool
            elif base_types <= {str}:
                base_type = str
            elif base_types <= {int} or base_types <= {bool, int}:
                base_type = int
            elif base_types <= {float}:
                base_type = float
            else:
                raise UnsupportedFieldTypeError(
                    field_name,
                    unwrapped_ann,
                    "Literal must be homogeneous of str/int/float/bool",
                )
            # Attach enumeration constraint to element metadata; caller will merge this upward
            element_metadata.append(EnumConstraint(allowed))
            return base_type

        # supposedly, we have a container type here
        # types.GenericAlias: list[...], set[...], tuple[...], dict[...], collections.abc.Sequence[...], collections.abc.Set[...]
        if ann_type in (_GenericAlias, types.GenericAlias):
            # they are all container types
            # typing._GenericAlias: List[...], Set[...], Tuple[...]
            # TODO handle dict and complex tuple
            # TODO handle non-set as rdf:List or rdf:Seq
            if get_origin(unwrapped_ann) in (dict, collections.abc.Mapping):
                raise UnsupportedFieldTypeError(field_name, unwrapped_ann, "dict type")
            elif get_origin(unwrapped_ann) is tuple:
                args = get_args(unwrapped_ann)
                # Allow Tuple[T, ...] (variable length) and Tuple[T] (singleton)
                if len(args) == 2 and args[1] is Ellipsis:
                    pass  # supported
                elif len(args) >= 1:
                    # Support fixed-length homogeneous tuples like Tuple[T, T, T]
                    # Ensure all element annotations unify to the same processed base type
                    processed_first = process_annotation(args[0])
                    for a in args[1:]:
                        if process_annotation(a) is not processed_first:
                            raise UnsupportedFieldTypeError(
                                field_name,
                                unwrapped_ann,
                                "heterogeneous fixed-length tuple not supported; use homogeneous types",
                            )
                    # supported homogeneous fixed-length tuple
                else:
                    # No args implies bare 'tuple' which should have been caught earlier
                    raise UnsupportedFieldTypeError(
                        field_name,
                        unwrapped_ann,
                        "bare tuple type",
                    )
            # if no exceptions are raised, we can assume this is a container type that only has one type argument
            return process_annotation(get_args(unwrapped_ann)[0])
        if ann_type in (_SpecialGenericAlias, _TupleType):
            # this is also a container type, but it is not provided with a type hint
            # _SpecialGenericAlias: List, Set, Dict
            # _TupleType: Tuple
            raise FieldProcessingError(
                f"Unsupported type as annotation for field (name: {field_name}, annotation: {unwrapped_ann}) in OGM. If it's a container type (e.g. `Tuple`, `List`, `Set`, `Dict`, etc.), please consider adding a type hint like `List[int]`, `Set[str]`, etc."
            )

        # if the code reaches here, it means that the annotation is not processed correctly
        raise FieldProcessingError(
            f"Unsupported type as annotation for field (name: {field_name}, annotation: {unwrapped_ann}) in OGM. Please provide a valid type hint. Or if you think this is a bug, please contact the developers."
        )

    # parse the metadata for cardinality
    # example: FieldInfo(annotation=int, required=True, metadata=[MinLen(min_length=1), MaxLen(max_length=5), Len(min_length=0, max_length=6)])
    def process_metadata(
        metadata: List[Any], min_card: int = 0, max_card: int = float("inf")
    ) -> Tuple[int, int]:
        for item in metadata:
            if isinstance(item, Len):
                # this is a length constraint
                if item.min_length is not None:
                    min_card = max(min_card, item.min_length)
                if item.max_length is not None:
                    max_card = min(max_card, item.max_length)
            elif isinstance(item, MinLen):
                # this is a minimum length constraint
                if item.min_length is not None:
                    min_card = max(min_card, item.min_length)
            elif isinstance(item, MaxLen):
                # this is a maximum length constraint
                if item.max_length is not None:
                    max_card = min(max_card, item.max_length)
            else:
                # this is not a cardinality constraint, so we ignore it
                pass
        if min_card > max_card:
            raise FieldProcessingError(
                f"Invalid cardinality constraints for field '{field_name}': min_cardinality ({min_card}) cannot be greater than max_cardinality ({max_card}). Metadata: {metadata}"
            )
        return min_card, max_card

    # extract all metadata from nested Annotated types
    (
        unwrapped_annotation,
        container_metadata,
        element_metadata,
    ) = extract_annotated_metadata(annotation)

    # check if the original annotation (before unwrapping) represents a container type
    # We need to look at the structure to determine if we have a container
    original_is_container = False

    # check if the original annotation is an Annotated container
    if get_origin(annotation) is Annotated:
        # get the first argument which is the actual type
        args = get_args(annotation)
        if len(args) >= 1:
            inner_type = args[0]
            if get_origin(inner_type) in (
                list,
                set,
                tuple,
                frozenset,
                List,
                Set,
                Tuple,
            ):
                original_is_container = True
    # check if the original annotation is directly a container type
    elif get_origin(annotation) in (
        list,
        set,
        tuple,
        frozenset,
        List,
        Set,
        Tuple,
    ):
        original_is_container = True
    # check if the unwrapped annotation is a container type
    elif get_origin(unwrapped_annotation) in (
        list,
        set,
        tuple,
        frozenset,
        List,
        Set,
        Tuple,
    ):
        original_is_container = True
    # check if this is a Union/Optional containing a container type
    elif introspection.is_union_origin(get_origin(unwrapped_annotation)):
        # check if any of the Union arguments (after unwrapping) is a container
        union_args = get_args(unwrapped_annotation)
        for union_arg in union_args:
            if union_arg is not type(None):  # skip None type
                if get_origin(union_arg) in (
                    list,
                    set,
                    tuple,
                    frozenset,
                    List,
                    Set,
                    Tuple,
                ):
                    original_is_container = True
                    break

    # for container types, use container_metadata for cardinality constraints
    # for non-container types, combine field metadata with element metadata
    # NOTE element_metadata contains constraints for the elements inside containers
    if original_is_container:
        # this is a container type - use container metadata for cardinality
        cardinality_metadata = list(field_info.metadata) + container_metadata
    else:
        # this is not a container type - use field metadata plus element metadata
        cardinality_metadata = list(field_info.metadata) + element_metadata
        # for non-container types, field_info.metadata should also be included in element_metadata
        # this handles cases like Annotated[int, Field(gt=0, le=10)] where Pydantic has
        # unwrapped the annotation to int and moved constraints to field_info.metadata
        element_metadata.extend(field_info.metadata)

    # process the unwrapped annotation to get the base type
    unpacked_type = process_annotation(unwrapped_annotation)

    # default cardinality is [1, 1] for basic types and models
    min_card, max_card = 1, 1
    if type(unwrapped_annotation) in (_GenericAlias, types.GenericAlias):
        # this is a container type, so we need to process the metadata and the type hint
        # the default cardinality for container types is [0, infinity]
        if get_origin(unwrapped_annotation) is tuple:
            args = get_args(unwrapped_annotation)
            if len(args) == 2 and args[1] is Ellipsis:
                # Tuple[T, ...]: variable length, use container constraints if any (default 1..inf)
                min_card, max_card = 1, float("inf")
            elif len(args) >= 1:
                # Fixed-length tuple: exact length
                min_card = max_card = len(args)
            else:
                raise FieldProcessingError(
                    f"Unsupported bare tuple for field (name: {field_name}, annotation: {unwrapped_annotation}). Provide type arguments, e.g. tuple[int, ...] or tuple[int, int]."
                )
        elif get_origin(unwrapped_annotation) is dict:
            # TODO handle dict
            raise UnsupportedFieldTypeError(
                field_name, unwrapped_annotation, "dict type"
            )
        else:
            # this is a container type with a single type argument, e.g. List[int], Set[str], etc.
            # so we process from the combined metadata
            min_card, max_card = process_metadata(cardinality_metadata)
    elif type(unwrapped_annotation) in (_UnionGenericAlias, types.UnionType):
        # this is a union type, so we need to process the metadata and the type hint
        # the default cardinality for union types is [0, 1]
        if type(None) in get_args(unwrapped_annotation):
            # this is an Optional type, e.g. Optional[int] or Union[int, None, str]
            # TODO better handling of Optional[list[str]] with metadata that includes cardinality constraints
            # e.g. Optional[List[str]] with metadata [MinLen(min_length=1), MaxLen(max_length=5)]
            # means that the field can be None or a list of strings with cardinality constraints
            args = get_args(unwrapped_annotation)
            non_none_args = tuple([arg for arg in args if arg is not type(None)])

            # check if the non-None part is a container type
            if len(non_none_args) == 1:
                inner_arg = non_none_args[0]
                inner_origin = get_origin(inner_arg)

                if inner_origin in (list, set, tuple, frozenset):
                    # this is Optional[Container[Type]], so use the container metadata we already extracted
                    # the metadata was extracted in the first call to extract_annotated_metadata
                    min_card, max_card = process_metadata(cardinality_metadata)
                else:
                    # this is Optional[Type] where Type is not a container
                    min_card, max_card = 0, 1
            else:
                # multiple non-None types with None: Union[int, str, None]
                # this represents an optional field that can be one of multiple types
                # default cardinality is (0, 1) - can be None or one of the types
                min_card, max_card = 0, 1
        else:
            # this is a union of multiple types, e.g. Union[int, str]
            min_card, max_card = 1, 1
    else:
        min_card, max_card = 1, 1

    return unpacked_type, min_card, max_card, element_metadata


class KnowledgeGraph(BaseModel):
    """
    This class is used to represent a knowledge graph consists of Pydantic objects in the Python memory.

    Attributes:
        ontology_lookup: A class variable to store the lookup dictionary of ontologies
        class_lookup: A class variable to store the lookup dictionary of classes
        property_lookup: A class variable to store the lookup dictionary of properties
    """

    # NOTE the ClassVar is initialised as None and assigned as empty dict when it is first used
    # this is to avoid the problem of mutable default arguments which is then shared across all subclasses
    ontology_lookup: ClassVar[Dict[str, Type[BaseOntology]]] = None
    class_lookup: ClassVar[Dict[str, Type[GraphBaseModel]]] = None
    property_lookup: ClassVar[Dict[str, Type[GraphBaseProperty]]] = None
    iri_loading_in_progress: ClassVar[Dict[str, GraphBaseModel]] = None

    @classmethod
    def graph(cls) -> Graph:
        """
        This method is used to retrieve the knowledge graph in Python memory.

        Returns:
            Graph: The rdflib.Graph object of the knowledge graph
        """
        g = Graph()
        for iri, o in cls.construct_object_lookup().items():
            g += o.graph()
        return g

    @classmethod
    def all_triples_of_nodes(cls, iris: Union[str, list]) -> Graph:
        """
        This method is used to retrieve all (in-coming and out-going) triples of the given nodes in the knowledge graph.

        Args:
            iris (str or list): The IRI of the nodes to be retrieved

        Returns:
            Graph: The rdflib.Graph object of the triples of the given nodes
        """
        # ensure iris is a list
        if isinstance(iris, str):
            iris = [iris]

        # convert strings to URIRef if necessary
        iris = [URIRef(iri) if isinstance(iri, str) else iri for iri in iris]

        source_g = cls.graph()
        result_g = Graph()

        # add triples to result_graph
        for iri in iris:
            for triple in source_g.triples((iri, None, None)):
                result_g.add(triple)
            for triple in source_g.triples((None, None, iri)):
                result_g.add(triple)
        return result_g

    @classmethod
    def construct_object_lookup(cls) -> Dict[str, GraphBaseModel]:
        """
        This method is used to retrieve all GraphBaseModel (pydantic) objects created in Python memory.

        Returns:
            A dictionary of GraphBaseModel (pydantic) objects with their IRIs as keys
        """
        if cls.class_lookup is None:
            return {}
        return {
            i: o
            for clz in cls.class_lookup.values()
            if bool(clz.object_lookup)
            for i, o in clz.object_lookup.items()
        }

    @classmethod
    def get_object_from_lookup(cls, iri: str) -> Union[GraphBaseModel, None]:
        """
        This method is used to retrieve an object from Python memory given its IRI.

        Args:
            iri (str): IRI of the object to be retrieved

        Returns:
            The pydantic object of the given IRI if exist, otherwise return None.
        """
        return cls.construct_object_lookup().get(iri, None)

    @classmethod
    def clear_object_lookup(cls):
        """This method is used to clear the object lookup dictionary in Python memory."""
        if cls.class_lookup:
            for cls in cls.class_lookup.values():
                cls.clear_object_lookup()

    @classmethod
    def _add_iri_to_loading(cls, iri_placeholder: GraphBaseModel):
        """
        This method temporarily stores the IRI of the object that is loading into Python.
        This is to prevent circular graph patterns causing infinite recursion when pulling from the knowledge graph.

        Args:
            iri_placeholder: The object that is being loaded into Python memory
        """
        if cls.iri_loading_in_progress is None:
            cls.iri_loading_in_progress = dict()
        cls.iri_loading_in_progress[iri_placeholder.instance_iri] = iri_placeholder

    @classmethod
    def _is_iri_been_loading(cls, iri: str) -> bool:
        """
        This method detects whether a given IRI is being loaded into Python by other process.

        Args:
            iri (str): The IRI of the object that is of interest

        Returns:
            bool: Boolean value whether the given IRI is being loaded
        """
        if cls.iri_loading_in_progress is None:
            cls.iri_loading_in_progress = dict()
        return iri in cls.iri_loading_in_progress

    @classmethod
    def _remove_iri_from_loading(cls, iri: str):
        """
        This method removes the IRI of the object that is loaded into Python.

        Args:
            iri (str): The IRI of the object that is loaded into Python memory
        """
        if cls.iri_loading_in_progress is None:
            cls.iri_loading_in_progress = dict()
        else:
            cls.iri_loading_in_progress.pop(iri, None)

    @classmethod
    def _register_ontology(cls, ontology: BaseOntology):
        """
        This method registers an ontology to the knowledge graph in Python memory.

        Args:
            ontology (BaseOntology): The ontology object to be registered
        """
        if cls.ontology_lookup is None:
            cls.ontology_lookup = {}
        cls.ontology_lookup[ontology.namespace_iri] = ontology

    @classmethod
    def _register_class(cls, ontology_class: GraphBaseModel, dev_mode: bool = False):
        """
        This method registers a GraphBaseModel (the Pydantic class itself) to the knowledge graph in Python memory.

        Args:
            ontology_class (GraphBaseModel): The class to be registered
        """
        if cls.class_lookup is None:
            cls.class_lookup = {}

        if ontology_class.rdf_type in cls.class_lookup and not dev_mode:
            raise ValueError(
                f"Class with rdf_type {ontology_class.rdf_type} already exists in the knowledge graph: {cls.class_lookup[ontology_class.rdf_type]}."
            )
        cls.class_lookup[ontology_class.rdf_type] = ontology_class

    @classmethod
    def _register_property(cls, prop: GraphBaseProperty, dev_mode: bool = False):
        """
        This method registers a GraphBaseProperty (the Pydantic class itself) to the knowledge graph in Python memory.

        Args:
            prop (GraphBaseProperty): The property to be registered
        """
        if cls.property_lookup is None:
            cls.property_lookup = {}

        if prop.predicate_iri in cls.property_lookup and not dev_mode:
            raise ValueError(
                f"Property with predicate IRI {prop.predicate_iri} already exists in the knowledge graph: {cls.property_lookup[prop.predicate_iri]}."
            )
        cls.property_lookup[prop.predicate_iri] = prop

    @classmethod
    def _construct_property_domain_range_lookup(
        cls,
    ) -> Dict[str, Dict[str, str]]:
        """
        This method constructs a dictionary of property domain and range lookup.

        Raises:
            Exception: Some classes are not fully built with ForwardRef as fields

        Returns:
            Dict[str, Dict[str, str]]: The dictionary of property domain and range lookup,
                in the format of {predicate_iri: {'rdfs_domain': set, 'rdfs_range': set, 'constraint_metadata': dict}}
        """
        property_domain_range_lookup = {}
        for onto_cls in cls.class_lookup.values():
            try:
                # force=True is used to ensure that the model is rebuilt to accommodate inherited ForwardRefs
                # see https://github.com/pydantic/pydantic/issues/12075
                onto_cls.model_rebuild(force=True)
                # rebuild field cache after model rebuild to handle any newly resolved forward references
                onto_cls._process_field_info_cache()
            except Exception as e:
                raise Exception(
                    f"Constructing property_domain_range_lookup failed, class {onto_cls} is not fully built: {onto_cls.model_fields}"
                ) from e
            for (
                p_iri,
                info,
            ) in onto_cls.get_object_and_data_properties().items():
                if p_iri not in property_domain_range_lookup:
                    property_domain_range_lookup[p_iri] = {
                        "rdfs_domain": set(),
                        "rdfs_range": set(),
                        "constraint_metadata": {},
                    }
                property_domain_range_lookup[p_iri]["rdfs_domain"].add(
                    onto_cls.rdf_type
                )
                (
                    tp,
                    min_card,
                    max_card,
                    constraint_metadata,
                ) = onto_cls.get_field_info_for_ogm(info["field"])

                # store constraint metadata for this property and domain
                if constraint_metadata:
                    property_domain_range_lookup[p_iri]["constraint_metadata"][
                        onto_cls.rdf_type
                    ] = constraint_metadata
                try:
                    origin = get_origin(tp)
                    if introspection.is_union_origin(origin):
                        for union_member in get_args(tp):
                            property_domain_range_lookup[p_iri]["rdfs_range"].add(
                                union_member.rdf_type
                                if issubclass(info["type"], ObjectProperty)
                                else _castPythonToXSD(union_member)
                            )
                    else:
                        property_domain_range_lookup[p_iri]["rdfs_range"].add(
                            tp.rdf_type
                            if issubclass(info["type"], ObjectProperty)
                            else _castPythonToXSD(tp)
                        )
                except Exception as e:
                    raise Exception(
                        f"Error constructing property domain/range for {p_iri} and field {tp}: {e}"
                    )
        return property_domain_range_lookup


class BaseOntology(BaseModel):
    """
    This class is used to represent an ontology which consists of a list of GraphBaseModel and ObjectProperty/DatatypeProperty.

    Attributes:
        base_url: The base URL to be used to construct the namespace IRI, the default value is 'https://akg/'
        namespace: The namespace of the ontology, e.g. 'ontopyscf'
        namespace_iri: The namespace IRI of the ontology, e.g. 'https://akg/ontopyscf'
        class_lookup: A dictionary of GraphBaseModel classes with their rdf:type as keys
        object_property_lookup: A dictionary of ObjectProperty classes with their predicate IRI as keys
        data_property_lookup: A dictionary of DatatypeProperty classes with their predicate IRI as keys
        rdfs_comment: The comment of the ontology
        owl_versionInfo: The version of the ontology
    """

    base_url: ClassVar[str] = "https://akg/"
    namespace: ClassVar[str] = None
    namespace_iri: ClassVar[str] = None
    class_lookup: ClassVar[Dict[str, GraphBaseModel]] = None
    object_property_lookup: ClassVar[Dict[str, ObjectProperty]] = None
    data_property_lookup: ClassVar[Dict[str, DatatypeProperty]] = None
    rdfs_comment: ClassVar[Set[str]] = None
    owl_versionInfo: ClassVar[str] = None
    _dev_mode: ClassVar[bool] = False

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs):
        """
        This method is used to initialise the subclass of the BaseOntology.
        It sets the `namespace_iri` as a concatenation of the `base_url` and the `namespace` provided as ClassVar of the ontology.
        It registers the ontology to the KnowledgeGraph.
        """
        # set the namespace_iri
        cls.namespace_iri = _construct_namespace_iri(cls.base_url, cls.namespace)

        # register the ontology to the knowledge graph
        KnowledgeGraph._register_ontology(cls)

    @classmethod
    def is_dev_mode(cls):
        """This method returns whether the KnowledgeGraph is in development mode."""
        return cls._dev_mode

    @classmethod
    def set_dev_mode(cls):
        """This method sets the KnowledgeGraph to development mode, where duplicate class or property registration will be allowed that the existing ones will be overwritten."""
        cls._dev_mode = True

    @classmethod
    def set_prod_mode(cls):
        """This method sets the KnowledgeGraph to production mode, where duplicate class or property registration will raise an error."""
        cls._dev_mode = False

    @classmethod
    def _register_class(cls, ontolgy_class: GraphBaseModel):
        """
        This method registers a GraphBaseModel (the Pydantic class itself) to the BaseOntology class.
        It also registers the GraphBaseModel to the KnowledgeGraph class.

        Args:
            ontolgy_class (GraphBaseModel): The GraphBaseModel class to be registered
        """
        # register with rdf:type as key
        if cls.class_lookup is None:
            cls.class_lookup = {}

        if ontolgy_class.rdf_type in cls.class_lookup and not cls.is_dev_mode():
            raise ValueError(
                f"Class with rdf_type {ontolgy_class.rdf_type} already exists in {cls}: {cls.class_lookup[ontolgy_class.rdf_type]}."
            )
        cls.class_lookup[ontolgy_class.rdf_type] = ontolgy_class

        # also register with knowledge graph
        KnowledgeGraph._register_class(ontolgy_class, cls.is_dev_mode())

    @classmethod
    def _register_object_property(cls, prop: ObjectProperty):
        """
        This method registers an ObjectProperty (the Pydantic class itself) to the BaseOntology class.
        It also registers the ObjectProperty to the KnowledgeGraph class.

        Args:
            prop (ObjectProperty): The ObjectProperty class to be registered
        """
        # register with iri as key
        if cls.object_property_lookup is None:
            cls.object_property_lookup = {}

        if prop.predicate_iri in cls.object_property_lookup and not cls.is_dev_mode():
            raise ValueError(
                f"Object property with predicate IRI {prop.predicate_iri} already exists in {cls}: {cls.object_property_lookup[prop.predicate_iri]}."
            )
        cls.object_property_lookup[prop.predicate_iri] = prop

        # also register with knowledge graph
        KnowledgeGraph._register_property(prop, cls.is_dev_mode())

    @classmethod
    def _register_data_property(cls, prop: DatatypeProperty):
        """
        This method registers a DatatypeProperty (the Pydantic class itself) to the BaseOntology class.
        It also registers the DatatypeProperty to the KnowledgeGraph class.

        Args:
            prop (DatatypeProperty): The DatatypeProperty class to be registered
        """
        # register with iri as key
        if cls.data_property_lookup is None:
            cls.data_property_lookup = {}

        if prop.predicate_iri in cls.data_property_lookup and not cls.is_dev_mode():
            raise ValueError(
                f"Data property with predicate IRI {prop.predicate_iri} already exists in {cls}: {cls.data_property_lookup[prop.predicate_iri]}."
            )
        cls.data_property_lookup[prop.predicate_iri] = prop

        # also register with knowledge graph
        KnowledgeGraph._register_property(prop, cls.is_dev_mode())

    @classmethod
    def export_to_graph(cls, g: Graph = None) -> Graph:
        """
        This method is used to export the ontology to a rdflib.Graph object.
        It operates at the TBox level, i.e. it only exports the classes and properties of the ontology.

        Args:
            g (Graph): The rdflib.Graph object to which the ontology will be exported
        """
        if g is None:
            g = Graph()
        # metadata
        g.add((URIRef(cls.namespace_iri), RDF.type, OWL.Ontology))
        g.add(
            (
                URIRef(cls.namespace_iri),
                DC.date,
                Literal(datetime.now().isoformat()),
            )
        )
        if bool(cls.rdfs_comment):
            if isinstance(cls.rdfs_comment, str):
                g.add(
                    (
                        URIRef(cls.namespace_iri),
                        RDFS.comment,
                        Literal(cls.rdfs_comment),
                    )
                )
            elif isinstance(cls.rdfs_comment, set):
                for comment in cls.rdfs_comment:
                    g.add(
                        (
                            URIRef(cls.namespace_iri),
                            RDFS.comment,
                            Literal(comment),
                        )
                    )
        if bool(cls.owl_versionInfo):
            g.add(
                (
                    URIRef(cls.namespace_iri),
                    OWL.versionInfo,
                    Literal(cls.owl_versionInfo),
                )
            )
        # handle all classes
        if bool(cls.class_lookup):
            for clz in cls.class_lookup.values():
                g = clz._export_to_owl(g)
        # handle all object and data properties
        property_domain_range_lookup = (
            KnowledgeGraph._construct_property_domain_range_lookup()
        )
        if bool(cls.object_property_lookup):
            for prop in cls.object_property_lookup.values():
                prop_lookup = property_domain_range_lookup.get(
                    prop.predicate_iri,
                    {
                        "rdfs_domain": set(),
                        "rdfs_range": set(),
                        "constraint_metadata": {},
                    },
                )
                g = prop._export_to_owl(
                    g,
                    prop_lookup["rdfs_domain"],
                    prop_lookup["rdfs_range"],
                    prop_lookup["constraint_metadata"],
                )
        # handle all data properties
        if bool(cls.data_property_lookup):
            for prop in cls.data_property_lookup.values():
                prop_lookup = property_domain_range_lookup.get(
                    prop.predicate_iri,
                    {
                        "rdfs_domain": set(),
                        "rdfs_range": set(),
                        "constraint_metadata": {},
                    },
                )
                g = prop._export_to_owl(
                    g,
                    prop_lookup["rdfs_domain"],
                    prop_lookup["rdfs_range"],
                    prop_lookup["constraint_metadata"],
                )

        return g

    @classmethod
    def export_to_triple_store(cls, query_client: QueryClient):
        """
        This method is used to export the ontology to a triplestore.
        It operates at the TBox level, i.e. it only exports the classes and properties of the ontology.

        Args:
            query_client (QueryClient): The QueryClient object that connects to the triplestore
        """
        g = cls.export_to_graph()

        # upload to triplestore
        query_client.upload(g)

    @classmethod
    def export_to_owl(cls, file_path: str, format: str = "ttl"):
        """
        This method is used to export the ontology to an ontology file.
        It operates at the TBox level, i.e. it only exports the classes and properties of the ontology.

        Args:
            file_path (str): The path of the ontology file to be exported to
            format (str): The format of the ontology file, the default value is 'ttl'
        """
        g = cls.export_to_graph()
        g.serialize(destination=file_path, format=format)

    @classmethod
    def create_object_property(cls, property_name: str) -> Type[ObjectProperty]:
        """
        This method is used to create a new ObjectProperty class that is registered to the ontology.

        Returns:
            Type[ObjectProperty]: The newly created ObjectProperty class
        """
        return ObjectProperty.create_from_base(class_name=property_name, ontology=cls)

    @classmethod
    def create_transitive_property(cls, property_name: str) -> Type[TransitiveProperty]:
        """
        This method is used to create a new TransitiveProperty class that is registered to the ontology.

        Returns:
            Type[TransitiveProperty]: The newly created TransitiveProperty class
        """
        return TransitiveProperty.create_from_base(
            class_name=property_name, ontology=cls
        )

    @classmethod
    def create_datatype_property(cls, property_name: str) -> Type[DatatypeProperty]:
        """
        This method is used to create a new DatatypeProperty class that is registered to the ontology.

        Returns:
            Type[DatatypeProperty]: The newly created DatatypeProperty class
        """
        return DatatypeProperty.create_from_base(class_name=property_name, ontology=cls)

    @classmethod
    def irirefs(
        cls, **iri_mappings: Type["GraphBaseProperty"]
    ) -> Callable[[Type[GraphBaseModelT]], Type[GraphBaseModelT]]:
        """
        Decorator to map fields to their corresponding property classes (IRIs).

        Args:
            **iri_mappings: Mapping of field names to their property classes (IRIs)

        Returns:
            A decorator function that preserves the original class type for better IDE support

        Example:
            ```python
            class MyObjectProperty(ObjectProperty):
                rdfs_isDefinedBy = MyOntology

            class MyDatatypeProperty(DatatypeProperty):
                rdfs_isDefinedBy = MyOntology

            @irirefs(
                my_field=MyObjectProperty,
                my_data=MyDatatypeProperty
            )
            class MyClass(GraphBaseModel):
                my_field: MyOtherClass
                my_data: str
                my_pydantic_field: int # this field will be ignored when exporting to OWL
            ```
        """

        def decorator(
            model_clz: Type[GraphBaseModelT],
        ) -> Type[GraphBaseModelT]:
            # ensure the class is a subclass of GraphBaseModel
            if not issubclass(model_clz, GraphBaseModel):
                raise TypeError(
                    f"Class {model_clz.__qualname__} {type(model_clz)} is not a subclass of GraphBaseModel. irirefs decorator can only be used on GraphBaseModel subclasses."
                )

            # set the rdfs_isDefinedBy to the ontology class if not already set
            # the assumption is that both decorator and the model_clz can register the class to the ontology
            # but the model_clz itself takes precedence
            if (
                not hasattr(model_clz, "rdfs_isDefinedBy")
                or model_clz.rdfs_isDefinedBy is None
            ):
                model_clz.rdfs_isDefinedBy = cls
                # set the rdf_type
                model_clz.rdf_type = _construct_rdf_type(
                    cls.namespace_iri, model_clz.__name__
                )
                # register the class to the ontology
                cls._register_class(model_clz)

            # collect irirefs from all parent classes using MRO
            combined_irirefs = {}
            for base in reversed(model_clz.__mro__):
                if hasattr(base, "__irirefs__") and base.__irirefs__ is not None:
                    combined_irirefs.update(base.__irirefs__)

            # initialise iri mappings in class with inherited values
            model_clz.__irirefs__ = combined_irirefs.copy()

            # process each field
            for field_name, prop_class in iri_mappings.items():
                # if the mapping is not a subclass of GraphBaseProperty, raise an error
                if not issubclass(prop_class, GraphBaseProperty):
                    raise TypeError(
                        f"Property class {prop_class.__qualname__} <{type(prop_class)}> is not a subclass of GraphBaseProperty."
                    )

                # if the field is not defined in the model_fields, raise an error
                if field_name not in model_clz.model_fields:
                    raise ValueError(
                        f"Field '{field_name}' is not defined in model_fields of {model_clz.__qualname__}, existing fields are: {list(model_clz.model_fields.keys())}."
                    )

                # store the mapping iri to clz for later adding cardinality
                model_clz.__irirefs__[field_name] = prop_class.predicate_iri

                # register the domain and range pair to the property class
                # here we are only storing {iri: field_name} in the domain-range mapping
                # the actual domain and range classes will be loaded when exporting to OWL
                prop_class.add_to_rdfs_domain_range_pairs(
                    rdfs_domain=model_clz.rdf_type, range_key=field_name
                )

            return model_clz

        return decorator


class Owl(BaseOntology):
    # This is to enable TransitiveProperty so that it can be registered
    # It is not intended to be used as a standalone ontology
    base_url: ClassVar[str] = OWL_BASE_URL


class Cardinality(BaseModel):
    domain: str
    range: Union[str, tuple[str, ...]]
    min_cardinality: int = 0
    max_cardinality: Optional[int] = None


class RelationshipMetaclass(type(BaseModel)):
    """Metaclass for property definitions to handle class creation and registration."""

    def __new__(mcs, name, bases, namespace, **kwargs):
        cls = super().__new__(mcs, name, bases, namespace, **kwargs)

        # skip registration for base classes
        if name in ("GraphBaseProperty", "ObjectProperty", "DatatypeProperty"):
            return cls

        # ensure ontology is defined
        if not hasattr(cls, "rdfs_isDefinedBy"):
            raise ValueError(f"Property class {name} must define 'rdfs_isDefinedBy'")

        # generate predicate IRI if not provided
        if not hasattr(cls, "predicate_iri"):
            cls.predicate_iri = _construct_rdf_type(
                cls.rdfs_isDefinedBy.namespace_iri, name[:1].lower() + name[1:]
            )

        # initialise domain-range mappings
        cls._domain_range_map = {}

        # register with ontology
        # cls._register_with_ontology()

        return cls


class GraphBaseProperty(BaseModel, metaclass=RelationshipMetaclass):
    """Base class that is inherited by ObjectProperty and DatatypeProperty."""

    rdfs_isDefinedBy: ClassVar[Type[BaseOntology]] = None
    predicate_iri: ClassVar[str] = None
    rdfs_comment_clz: ClassVar[Set[str]] = None
    rdfs_label_clz: ClassVar[Set[str]] = None
    rdfs_domain_range_pairs: ClassVar[Dict[str, Set[str]]] = None
    _domain_range_cardinality: ClassVar[
        Dict[Tuple[str, str], Tuple[int, Optional[int]]]
    ] = None

    @classmethod
    def add_to_rdfs_domain_range_pairs(cls, rdfs_domain: str, range_key: str):
        """Add a domain-range mapping."""
        if cls.rdfs_domain_range_pairs is None:
            cls.rdfs_domain_range_pairs = {}
        if rdfs_domain not in cls.rdfs_domain_range_pairs:
            cls.rdfs_domain_range_pairs[rdfs_domain] = set()
        cls.rdfs_domain_range_pairs[rdfs_domain].add(range_key)

    @classmethod
    def add_cardinality(cls, cardinality: Cardinality):
        """Add a domain-range mapping with cardinality constraints."""
        if cls._domain_range_cardinality is None:
            cls._domain_range_cardinality = {}
        if (
            cardinality.domain,
            cardinality.range,
        ) in cls._domain_range_cardinality and not cls._domain_range_cardinality[
            (cardinality.domain, cardinality.range)
        ] == (
            cardinality.min_cardinality,
            cardinality.max_cardinality,
        ):
            raise ValueError(
                f"Cardinality for domain {cardinality.domain} and range {cardinality.range} already exists with different values {cls._domain_range_cardinality[(cardinality.domain, cardinality.range)]}."
            )
        cls._domain_range_cardinality[(cardinality.domain, cardinality.range)] = (
            cardinality.min_cardinality,
            cardinality.max_cardinality,
        )

    @classmethod
    def create_from_base(
        cls,
        property_name: str,
        ontology: Type[BaseOntology],
    ) -> Type["GraphBaseProperty"]:
        """
        Create a new property class from the base class.

        Args:
            property_name: Name of the property (will be used in the IRI)
            ontology: Ontology that defines the property

        Returns:
            A new property class
        """
        return create_model(
            property_name,
            __base__=cls,
            **{
                "rdfs_isDefinedBy": (ClassVar[Type[BaseOntology]], ontology),
            },
        )

    @classmethod
    def _add_to_graph(cls, g: Graph, s: str, o: Any) -> Graph:
        """
        This method is used to add the property to a rdflib.Graph object.
        The method is abstract and should be implemented by the subclasses.
        The triple to be added is in the format of (s, predicate_iri, o).

        Args:
            g (Graph): The rdflib.Graph object to which the property will be added
            s (str): The subject of the property
            o (Any): The object of the property, could be an IRI or a literal value

        Raises:
            NotImplementedError: This method is abstract and should be implemented by the subclasses

        Returns:
            Graph: The rdflib.Graph object with the added property
        """
        raise NotImplementedError("This is an abstract method.")

    @classmethod
    def _export_to_owl(
        cls,
        g: Graph,
        rdfs_domain: set,
        rdfs_range: set,
        constraint_metadata: dict = None,
        is_object_property: bool = True,
    ) -> Graph:
        """
        This method is used to export the triples of the property to an OWL file.
        It operates at the TBox level.

        Args:
            g (Graph): The rdflib.Graph object to which the property will be added
            is_object_property (bool): Whether the property is an object property or a data property

        Returns:
            Graph: The rdflib.Graph object with the added triples
        """
        property_iri = cls.predicate_iri
        g.add(
            (
                URIRef(property_iri),
                RDFS.isDefinedBy,
                URIRef(cls.rdfs_isDefinedBy.namespace_iri),
            )
        )
        # add rdf:type and super properties
        if is_object_property:
            g.add((URIRef(property_iri), RDF.type, OWL.ObjectProperty))
            idx = cls.__mro__.index(ObjectProperty)
        else:
            g.add((URIRef(property_iri), RDF.type, OWL.DatatypeProperty))
            idx = cls.__mro__.index(DatatypeProperty)
        for i in range(1, idx):
            g.add(
                (
                    URIRef(property_iri),
                    RDFS.subPropertyOf,
                    URIRef(cls.__mro__[i].predicate_iri),
                )
            )
        # add rdfs_comment_clz and rdfs_label_clz for class
        if bool(cls.rdfs_comment_clz):
            for comment in cls.rdfs_comment_clz:
                g.add((URIRef(property_iri), RDFS.comment, Literal(comment)))
        if bool(cls.rdfs_label_clz):
            for label in cls.rdfs_label_clz:
                g.add((URIRef(property_iri), RDFS.label, Literal(label)))
        # add domain
        if len(rdfs_domain) == 0:
            # it is possible that a property is defined without specifying its domain, so we only print a warning
            warnings.warn(
                f"Warning: property {cls} has no domain to be added, i.e. it is not used by any classes!"
            )
        elif len(rdfs_domain) > 1:
            # union of class as domain
            bn = BNode()
            bn_union = BNode()
            g.add((bn, RDF.type, OWL.Class))
            g.add((bn, OWL.unionOf, bn_union))
            bn_union_lst = [bn_union]
            for d in rdfs_domain:
                g.add((bn_union_lst[-1], RDF.first, URIRef(d)))
                if len(bn_union_lst) < len(rdfs_domain):
                    bn_union_new = BNode()
                    g.add((bn_union_lst[-1], RDF.rest, bn_union_new))
                    bn_union_lst.append(bn_union_new)
                else:
                    g.add((bn_union_lst[-1], RDF.rest, RDF.nil))
            g.add((URIRef(property_iri), RDFS.domain, bn))
        else:
            # single class as domain
            for d in rdfs_domain:
                g.add((URIRef(property_iri), RDFS.domain, URIRef(d)))
        # add range
        if len(rdfs_range) == 0:
            # it is possible that a property is defined without specifying its range, so we only print a warning
            warnings.warn(
                f"Warning: property {cls} has no range to be added, i.e. it is not used by any classes!"
            )
        elif len(rdfs_range) == 1:
            for r in rdfs_range:
                # check if this is a data property with constraints
                if not is_object_property and constraint_metadata:
                    # for data properties, check constraints across domains
                    domain_constraints = [
                        constraint_metadata.get(domain, []) for domain in rdfs_domain
                    ]
                    has_constraints = any(domain_constraints)

                    if has_constraints:
                        # flatten constraints and detect enumeration constraints
                        all_constraints = []
                        enum_values = []
                        for domain in rdfs_domain:
                            cons = constraint_metadata.get(domain, [])
                            if cons:
                                for c in cons:
                                    if isinstance(c, EnumConstraint):
                                        enum_values.extend(list(c.values))
                                    else:
                                        all_constraints.append(c)

                        if enum_values:
                            # enumeration takes precedence and is represented via owl:oneOf
                            data_range = create_owl_data_one_of(g, enum_values)
                            g.add((URIRef(property_iri), RDFS.range, data_range))
                        elif all_constraints:
                            # numeric/string facets via restriction
                            restriction = create_owl_datatype_restriction(
                                g, URIRef(r), all_constraints
                            )
                            g.add((URIRef(property_iri), RDFS.range, restriction))
                        else:
                            # constraints were present but only enums got filtered out and none left
                            g.add((URIRef(property_iri), RDFS.range, URIRef(r)))
                    else:
                        g.add((URIRef(property_iri), RDFS.range, URIRef(r)))
                else:
                    g.add((URIRef(property_iri), RDFS.range, URIRef(r)))
        else:
            # union of class as range
            # TODO union of union won't work for now
            # TODO handle constraints for union ranges
            bn = BNode()
            bn_union = BNode()
            g.add((bn, RDF.type, OWL.Class))
            g.add((bn, OWL.unionOf, bn_union))
            bn_union_lst = [bn_union]
            for r in rdfs_range:
                g.add((bn_union_lst[-1], RDF.first, URIRef(r)))
                if len(bn_union_lst) < len(rdfs_range):
                    bn_union_new = BNode()
                    g.add((bn_union_lst[-1], RDF.rest, bn_union_new))
                    bn_union_lst.append(bn_union_new)
                else:
                    g.add((bn_union_lst[-1], RDF.rest, RDF.nil))
            g.add((URIRef(property_iri), RDFS.range, bn))
        return g

    @classmethod
    def _validate_before(cls, value: Any, info: ValidationInfo) -> Any:
        """
        Developer can overwrite this method to add custom validation.

        Args:
            value (Any): The value to be assigned to the field
            info (ValidationInfo): Additional information can be used for validation,
                e.g. info.field_name is the name of the field being validated

        Returns:
            Any: The validated value
        """
        # this makes sure the value is a list or set
        # converting list to set and validating all the elements will be done by the validation process of pydantic
        if not isinstance(value, set) and not isinstance(value, list):
            value = [value]
        return value


class GraphModelMetaclass(type(BaseModel)):
    def __new__(mcs, name, bases, namespace, **kwargs):
        # store original fields before class creation
        original_fields = namespace.get("__annotations__", {})

        # create the class
        cls = super().__new__(mcs, name, bases, namespace, **kwargs)

        # store original field definitions for later reference
        cls._original_fields = original_fields

        # initialise field validators dictionary
        cls._field_validators = {}

        # apply any existing validators from the namespace
        for key, value in namespace.items():
            if hasattr(value, "_is_field_validator"):
                field_name = getattr(value, "_field_name", None)
                if field_name:
                    cls._field_validators[field_name] = value

        return cls

    @staticmethod
    def field_validator(field_name: str):
        """
        Decorator to mark a method as a field validator.

        Args:
            field_name: Name of the field to validate

        Returns:
            callable: Decorated validator function
        """

        def decorator(func):
            func._is_field_validator = True
            func._field_name = field_name
            return func

        return decorator

    @classmethod
    def _validate_field_name(cls, name: str) -> bool:
        """Validate field name according to Python identifier rules."""
        if not name.isidentifier():
            raise ValueError(
                f"Invalid field name '{name}'. Must be a valid Python identifier."
            )
        if name.startswith("_"):
            raise ValueError(f"Field name '{name}' cannot start with underscore.")
        return True

    @classmethod
    def _validate_field_type(cls, field_type: Any) -> bool:
        """Validate that the field type is supported."""

        # check if it's a supported property type
        if issubclass(field_type, (ObjectProperty, DatatypeProperty)):
            return True

        # check if it's an Optional type
        if get_origin(field_type) is Union:
            args = get_args(field_type)
            if len(args) == 2 and type(None) in args:
                return cls._validate_field_type(args[0])

        raise ValueError(f"Unsupported field type: {field_type}")


class GraphBaseModel(BaseModel, metaclass=GraphModelMetaclass):
    """
    Base class for all the Python classes that are used to define the classes in ontology.

    Attributes:
        rdfs_isDefinedBy (BaseOntology): The ontology that defines the class
        rdf_type (str): The rdf:type of the class
        object_lookup (Dict[str, GraphBaseModel]): A dictionary that maps the IRI of the object to the object
        rdfs_comment (str): The comment of the instance
        rdfs_label (str): The label of the instance
        instance_iri (str): The IRI of the instance

    Example:
        ```python
        @MyOntology.irirefs(myObjectProperty=MyObjectProperty, myDatatypeProperty=MyDatatypeProperty)
        class MyClass(GraphBaseModel):
            myObjectProperty: MyOtherClass
            myDatatypeProperty: str
        ```
    """

    if TYPE_CHECKING:
        # type hints for better IDE support - these are only used by type checkers
        rdfs_isDefinedBy: ClassVar[Optional[BaseOntology]]
        rdf_type: ClassVar[str]
        object_lookup: ClassVar[Optional[Dict[str, "GraphBaseModel"]]]
        __irirefs__: ClassVar[Optional[Dict[str, str]]]
        __field_info_cache__: ClassVar[
            Optional[Dict[str, Tuple[Type, int, int, List[Any]]]]
        ]

    class Config:
        validate_assignment = (
            True  # to make sure the validation is triggered when range is updated
        )
        validate_default = True
        extra = "allow"

    # The initialisation and validator sequence:
    # (I) start to run GraphBaseModel.__init__(__pydantic_self__, **data) with **data as the raw input arguments;
    # (II) run until super().__init__(**data), note data is updated within GraphBaseModel before sending to super().init(**data);
    # (III) now within BaseModel __init__:
    #     (i) run root_validator (for those pre=True), in order of how the root_validators are listed in codes;
    #     (ii) in order of how the fields are listed in codes:
    #         (1) run validator (for those pre=True) in order of how the validators (for the same field) are listed in codes;
    #         (2) run validator (for those pre=False) in order of how the validators (for the same field) are listed in codes;
    #     (iii) (if we are instantiating a child class of GraphBaseModel) load default values in the child class (if they are provided)
    #             and run root_validator (for those pre=False) in order of how the root_validators are listed in codes,
    #             e.g. clz='clz provided in the child class' will be added to 'values' of the input argument of root_validator;
    # (IV) end BaseModel __init__;
    # (V) end GraphBaseModel __init__

    rdfs_isDefinedBy: ClassVar[BaseOntology] = None
    """ > NOTE for all subclasses, one can just use `rdfs_isDefinedBy = MyOntology`,
        see [this discussion in Pydantic](https://github.com/pydantic/pydantic/issues/2061)"""
    rdf_type: ClassVar[str] = OWL_BASE_URL + "Class"
    """ > NOTE rdf_type is the automatically generated IRI of the class which can also be accessed at the instance level. """
    object_lookup: ClassVar[Dict[str, GraphBaseModel]] = None
    rdfs_comment_clz: ClassVar[Set[str]] = None
    rdfs_label_clz: ClassVar[Set[str]] = None
    rdfs_comment: SkipJsonSchema[Optional[Set[str]]] = Field(default_factory=set)
    rdfs_label: SkipJsonSchema[Optional[Set[str]]] = Field(default_factory=set)
    instance_iri: SkipJsonSchema[str] = Field(default="")
    __irirefs__: ClassVar[Dict[str, str]] = None
    # __field_info_cache__ - cache for processed field information: {field_name: (unpacked_type, min_cardinality, max_cardinality, constraint_metadata)}
    __field_info_cache__: ClassVar[Dict[str, Tuple[Type, int, int, List[Any]]]] = None
    # Graph snapshot cache of last-known state (full materialized graph)
    _latest_cache_graph: Graph = PrivateAttr(default_factory=Graph)
    _exist_in_kg: bool = PrivateAttr(default=False)

    # state management attribute
    _state: ObjectState = PrivateAttr(default=ObjectState.LOADED)

    def __getattribute__(self, name: str):
        """
        Override attribute access to prevent access to fields on shallow objects.
        Shallow objects can only access instance_iri and internal attributes.
        """
        # always allow access to internal attributes, methods, and instance_iri
        if (
            name.startswith("_")
            or name.startswith("__")
            or name == "instance_iri"
            or name
            in {
                "model_fields",
                "model_config",
                "model_validate",
                "model_dump",
                "model_construct",
            }
        ):
            return super().__getattribute__(name)

        # always allow access to methods (but not fields)
        try:
            attr = super().__getattribute__(name)
            if callable(attr):
                return attr
        except AttributeError:
            pass

        # check if this is a shallow object trying to access a field
        try:
            # get the private attributes dict to access _state safely
            private_attrs = super().__getattribute__("__pydantic_private__")
            if private_attrs and "_state" in private_attrs:
                state = private_attrs["_state"]
                if state == ObjectState.SHALLOW:
                    raise ShallowObjectError(
                        f"Cannot access field '{name}' on shallow object. "
                        f"Object with IRI '{super().__getattribute__('instance_iri')}' "
                        f"needs to be loaded from the knowledge graph first."
                    )
        except (AttributeError, KeyError):
            # if _state doesn't exist yet (during initialisation), allow access
            pass

        return super().__getattribute__(name)

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs):
        """
        This method is used to initialise the subclass of the GraphBaseModel.
        It checks whether the `rdfs_isDefinedBy` is set for the subclass.
        It sets the `rdf_type` of the subclass based on the `rdfs_isDefinedBy`.
        It registers the subclass to the ontology.
        See https://github.com/pydantic/pydantic/blob/dac3c437870a056839c0a485ae3112c76d5e4a7f/pydantic/main.py#L818

        Raises:
            AttributeError: The `rdfs_isDefinedBy` is not set for the subclass
        """
        # call parent implementation first
        super().__pydantic_init_subclass__(**kwargs)

        # if the field rdfs_isDefinedBy is defined in the class already, do the registration here
        if cls.rdfs_isDefinedBy is not None:
            # set the rdf_type
            cls.rdf_type = _construct_rdf_type(
                cls.rdfs_isDefinedBy.namespace_iri, cls.__name__
            )
            # register the class to the ontology
            cls.rdfs_isDefinedBy._register_class(cls)

        # initialise __irirefs__ for this class if not already set
        if not hasattr(cls, "__irirefs__") or cls.__irirefs__ is None:
            # collect irirefs from all parent classes using MRO
            combined_irirefs = {}
            for base in reversed(cls.__mro__):
                if (
                    hasattr(base, "__irirefs__")
                    and base.__irirefs__ is not None
                    and base is not GraphBaseModel
                ):
                    combined_irirefs.update(base.__irirefs__)
            cls.__irirefs__ = combined_irirefs

        # initialise field info cache - ensure each class has its own cache
        # use __dict__ to check if this specific class defines the cache, not inherited
        if (
            "__field_info_cache__" not in cls.__dict__
            or cls.__field_info_cache__ is None
        ):
            cls.__field_info_cache__ = {}

        # preserve the original class for better type checking support
        if TYPE_CHECKING:
            return cls

    def __init_subclass__(cls, **kwargs):
        """Enhanced subclass initialization for better IDE support."""
        super().__init_subclass__(**kwargs)

        # add class-level type information for better IDE support
        if not hasattr(cls, "__module__"):
            cls.__module__ = cls.__module__

        # ensure the class has proper documentation for IDE hover
        if not cls.__doc__ and hasattr(cls, "rdfs_isDefinedBy"):
            ontology_name = (
                cls.rdfs_isDefinedBy.__name__ if cls.rdfs_isDefinedBy else "Unknown"
            )
            cls.__doc__ = f"""
{cls.__name__}: A semantic model class defined in {ontology_name} ontology.

IRI: {getattr(cls, "rdf_type", "Not yet determined")}

Inherits from: GraphBaseModel
            """.strip()

        # clear irirefs so that it does not directly inherit from the parent class (in the sense that it is not a shallow copy)
        idx = cls.__mro__.index(GraphBaseModel)
        __irirefs__ = {}
        for i in range(1, idx):
            __irirefs__.update(
                cls.__mro__[i].__irirefs__
                if hasattr(cls.__mro__[i], "__irirefs__")
                and cls.__mro__[i].__irirefs__ is not None
                else {}
            )
        cls.__irirefs__ = __irirefs__

        # ensure each subclass has its own field cache, this fixes cache inheritance issue
        # check if field cache is being inherited from parent
        for parent_cls in cls.__bases__:
            if (
                hasattr(parent_cls, "__field_info_cache__")
                and hasattr(cls, "__field_info_cache__")
                and cls.__field_info_cache__ is parent_cls.__field_info_cache__
            ):
                # cache is shared with parent - create new one
                cls.__field_info_cache__ = {}
                break

        # process and cache field information for performance optimisation
        cls._process_field_info_cache()

    @classmethod
    def _init_instance_iri(cls) -> str:
        return _init_instance_iri(cls.rdfs_isDefinedBy.namespace_iri, cls.__name__)

    @classmethod
    def _process_field_info_cache(cls):
        """
        Process and cache field information for all model fields to avoid repeated computation.
        This method is called during class initialisation to pre-compute expensive field processing.
        """
        # ensure each class has its own field cache (not inherited from parent)
        # check if cache is shared with parent, regardless of whether it's in __dict__
        needs_new_cache = False

        if not hasattr(cls, "__field_info_cache__") or cls.__field_info_cache__ is None:
            needs_new_cache = True
        else:
            # check if cache is shared with any parent class
            for parent_cls in cls.__bases__:
                if (
                    hasattr(parent_cls, "__field_info_cache__")
                    and cls.__field_info_cache__ is parent_cls.__field_info_cache__
                ):
                    needs_new_cache = True
                    break

        if needs_new_cache:
            cls.__field_info_cache__ = {}

        # process fields, including overridden fields from parent classes
        if hasattr(cls, "model_fields") and cls.model_fields:
            try:
                # get all field names that should be processed (from irirefs)
                fields_to_process = getattr(cls, "__irirefs__", {})

                for field_name in fields_to_process:
                    # check if field exists in model_fields, skip if not (this should be resolved later)
                    # this is possible to happen for multi-inheritance scenarios
                    # where a field is defined in the second parent class and here we are only at initialising the first parent class
                    if field_name not in cls.model_fields:
                        continue

                    field_info = cls.model_fields[field_name]

                    # check if this field is overridden in this class
                    is_overridden = False
                    if field_name in cls.__field_info_cache__:
                        # field exists in cache - check if type annotation is different in this class
                        # by comparing with parent classes
                        for parent_cls in cls.__bases__:
                            if (
                                hasattr(parent_cls, "model_fields")
                                and field_name in parent_cls.model_fields
                            ):
                                parent_annotation = parent_cls.model_fields[
                                    field_name
                                ].annotation
                                current_annotation = field_info.annotation
                                if parent_annotation != current_annotation:
                                    is_overridden = True
                                    break

                    # process field if not in cache OR if it's overridden
                    if field_name not in cls.__field_info_cache__ or is_overridden:
                        try:
                            (
                                unpacked_type,
                                min_card,
                                max_card,
                                constraint_metadata,
                            ) = unpack_field_info(field_name, field_info)
                            cls.__field_info_cache__[field_name] = (
                                unpacked_type,
                                min_card,
                                max_card,
                                constraint_metadata,
                            )
                        except Exception:
                            # log the error but don't fail class creation
                            # some fields might have forward references that aren't resolved yet
                            pass
            except Exception:
                # if processing fails, we'll try again later in get_field_info_for_ogm
                pass
        else:
            # model_fields not ready yet - this is normal during class creation for complex inheritance
            pass

    @classmethod
    def get_field_info_for_ogm(
        cls, field_name: str
    ) -> Tuple[Type, int, int, List[Any]]:
        """
        Get cached field information of a given field name for used by OGM.

        Args:
            field_name: Name of the field to get information for

        Returns:
            Tuple of (unpacked_type, min_cardinality, max_cardinality, constraint_metadata)

        Raises:
            KeyError: If field is not found
            ValueError: If field info could not be processed
        """
        if (
            "__field_info_cache__" not in cls.__dict__
            or cls.__field_info_cache__ is None
        ):
            cls._process_field_info_cache()

        # check if we need to reprocess this specific field due to potential override
        if field_name in cls.__field_info_cache__:
            # check if this field is overridden by comparing with parent classes
            for parent_cls in cls.__bases__:
                if (
                    hasattr(parent_cls, "model_fields")
                    and field_name in parent_cls.model_fields
                    and field_name in cls.model_fields
                ):
                    parent_annotation = parent_cls.model_fields[field_name].annotation
                    current_annotation = cls.model_fields[field_name].annotation
                    if parent_annotation != current_annotation:
                        # field is overridden, reprocess it
                        try:
                            (
                                unpacked_type,
                                min_card,
                                max_card,
                                constraint_metadata,
                            ) = unpack_field_info(
                                field_name, cls.model_fields[field_name]
                            )
                            cls.__field_info_cache__[field_name] = (
                                unpacked_type,
                                min_card,
                                max_card,
                                constraint_metadata,
                            )
                            break
                        except Exception as e:
                            raise ValueError(
                                f"Could not process overridden field '{field_name} ({cls.model_fields[field_name].annotation})' in class {cls.__name__}: {e}"
                            )

        if field_name in cls.__field_info_cache__:
            return cls.__field_info_cache__[field_name]

        # if not in cache, try to process it now (might be a new field or forward ref now resolved)
        if field_name in cls.__irirefs__:
            # ensure model_fields are available
            if not hasattr(cls, "model_fields") or not cls.model_fields:
                # try to rebuild the model to populate model_fields
                try:
                    cls.model_rebuild(force=True)
                except Exception:
                    pass  # continue anyway

            if hasattr(cls, "model_fields") and field_name in cls.model_fields:
                try:
                    (
                        unpacked_type,
                        min_card,
                        max_card,
                        constraint_metadata,
                    ) = unpack_field_info(field_name, cls.model_fields[field_name])
                    cls.__field_info_cache__[field_name] = (
                        unpacked_type,
                        min_card,
                        max_card,
                        constraint_metadata,
                    )
                    return (
                        unpacked_type,
                        min_card,
                        max_card,
                        constraint_metadata,
                    )
                except Exception as e:
                    raise ValueError(
                        f"Could not process field '{field_name}' ({cls.model_fields[field_name].annotation}) in class {cls.__name__}: {e}"
                    )
            else:
                raise KeyError(
                    f"Field '{field_name}' not found in model_fields for class {cls.__name__}"
                )

        raise KeyError(
            f"Field '{field_name}' not found in __irirefs__ for class {cls.__name__}"
        )

    def __new__(cls, **data):
        """
        Handle object creation with simplified state management:
        1. Normal construction: if shallow object exists with same IRI,
           replace its fields and return the existing object
        2. If loaded object exists with same IRI, check type compatibility:
           - If same type, return existing object
           - If different type, create new object (for multi-inheritance view switching)
        """
        iri = data.get("instance_iri")
        is_shallow_construct = data.get("_shallow_construct", False)

        if iri and cls.object_lookup and iri in cls.object_lookup:
            existing_obj = cls.object_lookup[iri]

            if is_shallow_construct:
                # shallow construction - just return existing object regardless of state
                return existing_obj
            else:
                # normal construction - check type compatibility
                if existing_obj.is_shallow():
                    # existing object is shallow - we'll replace its fields in __init__
                    # but return the existing object to maintain references
                    return existing_obj
                else:
                    # existing object is already loaded - check if it's the same type
                    if type(existing_obj) == cls:
                        # same type - return existing object
                        return existing_obj
                    else:
                        # different type - create new object for view switching
                        # this supports multi-inheritance instances in knowledge graphs
                        # where the same IRI can be viewed as different types
                        pass  # fall through to create new object

        # no existing object or different class - create new object
        return super().__new__(cls)

    def __init__(self, **data):
        """
        Initialise the object. Handle field replacement for shallow objects.
        """
        # check if this is a case where we are replacing a shallow object's fields
        iri = data.get("instance_iri")
        is_shallow_construct = data.get("_shallow_construct", False)

        # if this object already exists and is loaded, and we are doing normal construction,
        # skip initialisation to preserve existing data
        if (
            iri
            and hasattr(self, "_state")
            and self._state == ObjectState.LOADED
            and not is_shallow_construct
        ):
            # this is an existing loaded object - don't reinitialise
            return

        # if this object already exists and is shallow, and we are doing normal construction,
        # we need to replace its fields
        if (
            iri
            and hasattr(self, "_state")
            and self._state == ObjectState.SHALLOW
            and not is_shallow_construct
        ):
            # this is an existing shallow object being populated with data
            # set the _replacing_shallow flag to indicate field replacement
            data["_replacing_shallow"] = True

        # handle the case when rdfs_comment and rdfs_label are provided as a non-set value
        if "rdfs_comment" in data and not isinstance(data["rdfs_comment"], set):
            if isinstance(data["rdfs_comment"], list):
                data["rdfs_comment"] = set(data["rdfs_comment"])
            else:
                data["rdfs_comment"] = {data["rdfs_comment"]}
        if "rdfs_label" in data and not isinstance(data["rdfs_label"], set):
            if isinstance(data["rdfs_label"], list):
                data["rdfs_label"] = set(data["rdfs_label"])
            else:
                data["rdfs_label"] = {data["rdfs_label"]}
        try:
            super().__init__(**data)
        except Exception as e:
            print(
                f"Error occurred while initialising {self.__class__} with data:",
                data,
            )
            raise e

    def __str__(self) -> str:
        return self.instance_iri

    def __repr__(self) -> str:
        """
        Improved string representation that shows object state.
        This helps with debugging and understanding object lifecycle.
        Safe against circular references.
        """
        # use getattr with default to safely access _state without triggering recursion
        # check if we're already in a repr call to prevent infinite recursion
        if hasattr(self, "_in_repr") and self._in_repr:
            return f"{self.__class__.__name__}(instance_iri='{getattr(self, 'instance_iri', 'UNKNOWN')}')"

        try:
            # set flag to prevent recursive calls
            object.__setattr__(self, "_in_repr", True)

            # safely get state
            state = None
            try:
                state = self._state
            except (AttributeError, RecursionError):
                # try accessing through private dict
                try:
                    if (
                        hasattr(self, "__pydantic_private__")
                        and self.__pydantic_private__
                    ):
                        state = self.__pydantic_private__.get("_state")
                except (AttributeError, RecursionError):
                    pass

            state_indicator = {
                ObjectState.SHALLOW: "SHALLOW",
                ObjectState.LOADING: "LOADING",
                ObjectState.LOADED: "LOADED",
            }.get(state, "UNKNOWN")

            # create a safe representation
            try:
                # get the base repr and filter out internal flags
                base_repr = super().__repr__()

                # remove internal flags from the representation
                internal_flags = [
                    "_shallow_construct=True",
                    "_replacing_shallow=True",
                ]
                for flag in internal_flags:
                    base_repr = (
                        base_repr.replace(f", {flag}", "")
                        .replace(f"{flag}, ", "")
                        .replace(flag, "")
                    )

                return f"[{state_indicator}] {base_repr}"
            except RecursionError:
                # fallback for circular references
                return f"[{state_indicator}] {self.__class__.__name__}(instance_iri='{getattr(self, 'instance_iri', 'UNKNOWN')}')"

        finally:
            # clean up the flag so it can still appear in other contexts
            if hasattr(self, "_in_repr"):
                object.__delattr__(self, "_in_repr")

    def model_post_init(self, __context: Any) -> None:
        """
        The post init process of the GraphBaseModel.
        It sets the instance_iri if it is not set.
        It also registers the object to the lookup dictionary of the class.

        Args:
            __context (Any): Any other context that is needed for the post init process

        Returns:
            None: It calls the super().model_post_init(__context) to finish the post init process
        """
        if not bool(self.instance_iri):
            self.instance_iri = self.__class__._init_instance_iri()

        _shallow_construct = self.model_extra.get("_shallow_construct", False)
        _replacing_shallow = self.model_extra.get("_replacing_shallow", False)

        if _shallow_construct:
            # this is a shallow object construction
            self._state = ObjectState.SHALLOW
        elif _replacing_shallow:
            # this is an existing shallow object being populated with data
            self._state = ObjectState.LOADED
        else:
            # this is normal object construction - everything gets initialised normally
            self._state = ObjectState.LOADED

        # register the object
        self._register_object()

        return super().model_post_init(__context)

    def _register_object(self):
        """
        This function registers the object to the lookup dictionary of the class.
        With simplified state management, most logic is handled in __new__.
        Supports view switching for multi-inheritance instances.
        """
        if self.__class__.object_lookup is None:
            self.__class__.object_lookup = {}

        # check if any object with the same IRI exists across all classes (for view switching warning)
        existing_obj_global = KnowledgeGraph.get_object_from_lookup(self.instance_iri)
        existing_obj_local = self.__class__.object_lookup.get(self.instance_iri)

        if existing_obj_local is None:
            # no existing object in this class's lookup
            if existing_obj_global is not None and type(existing_obj_global) != type(
                self
            ):
                # different type exists globally - this is a view switch, issue warning
                warnings.warn(
                    f"An object with the same IRI {self.instance_iri} has already been instantiated and registered with type {type(existing_obj_global).__name__}. "
                    f"Replacing its registration now with type {type(self).__name__}.",
                    UserWarning,
                    stacklevel=3,
                )
            # register this object
            self.__class__.object_lookup[self.instance_iri] = self
        elif type(existing_obj_local) != type(self):
            # different type in local lookup - this shouldn't happen with current __new__ logic, but handle it
            warnings.warn(
                f"An object with the same IRI {self.instance_iri} has already been instantiated and registered with type {type(existing_obj_local).__name__}. "
                f"Replacing its registration now with type {type(self).__name__}.",
                UserWarning,
                stacklevel=3,
            )
            self.__class__.object_lookup[self.instance_iri] = self
        # if same type, don't register again (existing object should be used)

    def is_shallow(self) -> bool:
        """Check if this object is shallow (not fully loaded)."""
        return self._state == ObjectState.SHALLOW

    def is_loaded(self) -> bool:
        """Check if this object is fully loaded."""
        return self._state == ObjectState.LOADED

    @classmethod
    def shallow_construct(cls, instance_iri: str) -> Type["GraphBaseModel"]:
        """
        This function constructs a shallow instance of the class.
        It creates an object with only IRI provided, state will be SHALLOW.
        If an object with the same IRI already exists in registry, return the existing object.

        Args:
            instance_iri (str): The IRI of the instance to construct

        Returns:
            Type[GraphBaseModel]: A shallow instance of the class or existing object
        """
        # check if object already exists in registry - return it instead of creating duplicates
        if cls.object_lookup and instance_iri in cls.object_lookup:
            existing_obj = cls.object_lookup[instance_iri]
            return existing_obj

        # create new shallow object using model_construct to bypass validation
        obj = cls.model_construct(instance_iri=instance_iri, _shallow_construct=True)

        return obj

    @classmethod
    def get_by_iri(cls, iri: str) -> Optional["GraphBaseModel"]:
        """
        Get an object by IRI from the registry.

        Args:
            iri: The IRI of the object to retrieve

        Returns:
            The object if found, None otherwise
        """
        if cls.object_lookup and iri in cls.object_lookup:
            return cls.object_lookup[iri]
        return None

    @classmethod
    def retrieve_subclass(cls, iri: str) -> Type[GraphBaseModel]:
        """
        This function retrieves the subclass of the current class based on the IRI.
        If the IRI is the same as the rdf:type of the current class, it will return the current class itself.

        Args:
            iri (str): The IRI of the subclass

        Returns:
            Type[GraphBaseModel]: The subclass of the GraphBaseModel
        """
        if iri == cls.rdf_type:
            return cls
        return cls.construct_subclass_dictionary()[iri]

    @classmethod
    def construct_subclass_dictionary(cls) -> Dict[str, Type[GraphBaseModel]]:
        """
        This function constructs a dictionary that maps the rdf:type to the subclass of the GraphBaseModel.

        Returns:
            Dict[str, Type[GraphBaseModel]]: The dictionary that maps the rdf:type to the subclass of the GraphBaseModel
        """
        subclass_dict = {}
        for clz in cls.__subclasses__():
            subclass_dict[clz.rdf_type] = clz
            # recursively add the subclass of the subclass
            subclass_dict.update(clz.construct_subclass_dictionary())
        return subclass_dict

    @classmethod
    def push_all_instances_to_kg(
        cls,
        query_client: QueryClient,
        recursive_depth: int = 0,
        force_overwrite_local: bool = False,
    ):
        """
        This function pushes all the instances of the class to the knowledge graph.

        Args:
            query_client (QueryClient): The SPARQL client that is used to push the data to the KG
            recursive_depth (int): The depth of the recursion, 0 means no recursion, -1 means infinite recursion, n means n-level recursion
            force_overwrite_local (bool): Whether to force overwrite the local values with the remote values
        """
        g_to_remove = Graph()
        g_to_add = Graph()
        cls.pull_from_kg(
            cls.object_lookup.keys(),
            query_client,
            recursive_depth,
            force_overwrite_local,
        )
        for obj in cls.object_lookup.values():
            g_to_remove, g_to_add = obj._collect_diff_to_graph(
                g_to_remove, g_to_add, recursive_depth
            )
        query_client.delete_and_insert_graphs(g_to_remove, g_to_add)
        # TODO this doesn't update the cache
        return g_to_remove, g_to_add

    @classmethod
    def clear_object_lookup(cls):
        """
        This function clears the lookup dictionary of the class.
        """
        if cls.object_lookup is not None:
            iris = list(cls.object_lookup.keys())
            for i in iris:
                del cls.object_lookup[i]

    @classmethod
    def pull_from_kg(
        cls,
        iris: List[str],
        query_client: QueryClient,
        recursive_depth: int = 0,
        force_overwrite_local: bool = False,
    ) -> List[GraphBaseModel]:
        """
        This function pulls the objects from the KG based on the given IRIs.

        Args:
            iris (List[str]): The list of IRIs of the objects that one wants to pull from the KG
            query_client (QueryClient): The SPARQL client that is used to pull the data from the KG
            recursive_depth (int): The depth of the recursion, 0 means no recursion, -1 means infinite recursion, n means n-level recursion
            force_overwrite_local (bool): Whether to force overwrite the local values with the remote values

        Raises:
            ValueError: The rdf:type of the IRI provided does not match the calling class

        Returns:
            List[GraphBaseModel]: A list of objects that are pulled from the KG
        """
        if isinstance(iris, str):
            iris = [iris]
        iris = set(iris)
        # if the iris are not provided, then just return empty list
        if not bool(iris):
            return []
        # prepare the list to be returned
        instance_lst = []

        # check if any of the iris are loading
        i_loading = set()
        for i in iris:
            if KnowledgeGraph._is_iri_been_loading(i):
                # for those that are loading, use string here and remove it from query
                instance_lst.append(KnowledgeGraph.iri_loading_in_progress[i])
                i_loading.add(i)
            # else:
            #     # for those that are not loading, indicate they are to be loaded now
            #     KnowledgeGraph._add_iri_to_loading(i)
        iris = iris - i_loading

        # behaviour of recursive_depth: 0 means no recursion, -1 means infinite recursion, n means n-level recursion
        flag_pull = abs(recursive_depth) > 0
        recursive_depth = (
            max(recursive_depth - 1, 0)
            if recursive_depth > -1
            else max(recursive_depth - 1, -1)
        )
        # TODO what do we do with undefined properties in python class? - write a warning message or we can add them to extra_fields https://docs.pydantic.dev/latest/concepts/models/#extra-fields
        # return format: {iri: {predicate: {object}}}
        node_dct = query_client.get_outgoing_and_attributes(iris)
        for iri, props in node_dct.items():
            # TODO optimise the time complexity of the following code when the number of instances is large
            # check if the rdf:type of the instance matches the calling class or any of its subclasses
            target_clz_rdf_types = set(
                props.get(RDF.type.toPython(), [])
            )  # NOTE this supports instance instantiated with multiple rdf:type
            if not target_clz_rdf_types:
                raise ValueError(
                    f"The instance {iri} has no rdf:type, retrieved outgoing links and attributes: {props}."
                )
            cls_subclasses = set(cls.construct_subclass_dictionary().keys())
            cls_subclasses.add(cls.rdf_type)
            intersection = target_clz_rdf_types & cls_subclasses
            if intersection:
                if len(intersection) == 1:
                    target_clz_rdf_type = next(iter(intersection))
                else:
                    # NOTE instead of using the first element of the intersection
                    # we find the deepest subclass as target_clz_rdf_type
                    # so that the created object could inherite all the properties of its parent classes
                    # which prevents the loss of information
                    parent_classes = set()
                    for c in intersection:
                        if c in parent_classes:
                            # skip if it's already a parent class
                            continue
                        for other in intersection:
                            if other != c and issubclass(
                                cls.retrieve_subclass(c),
                                cls.retrieve_subclass(other),
                            ):
                                parent_classes.add(other)
                    deepest_subclasses = intersection - parent_classes
                    if len(deepest_subclasses) > 1:
                        # TODO [future] add support for allowing users to specify the target class
                        # KnowledgeGraph._remove_iri_from_loading(iri) # TODO remove this line
                        raise ValueError(
                            f"""The instance {iri} is of type {target_clz_rdf_types}.
                            Amongst the pulling class {cls.__name__} <{cls.rdf_type}>
                            and its subclasses: {cls.construct_subclass_dictionary()},
                            there exist classes that are not in the same branch of the inheritance tree,
                            including {deepest_subclasses},
                            therefore it cannot be instantiated by pulling with class {cls.__name__}.
                            Please consider pulling the instance directly with one of the class in {deepest_subclasses}
                            Alternatively, please check the inheritance tree is correctly defined in Python."""
                        )
                    else:
                        target_clz_rdf_type = next(iter(deepest_subclasses))
            else:
                # if there's any error, remove the iri from the loading status
                # otherwise it will block any further pulling of the same object
                # KnowledgeGraph._remove_iri_from_loading(iri) # TODO remove this line
                raise ValueError(
                    f"""The instance {iri} is of type {target_clz_rdf_types},
                    it doesn't match the rdf:type of class {cls.__name__} <{cls.rdf_type}>,
                    nor any of its subclasses ({cls.construct_subclass_dictionary()}),
                    therefore it cannot be instantiated."""
                )
            inst = KnowledgeGraph.get_object_from_lookup(iri)
            # obtain the target class in case it is a subclass
            target_clz = cls.retrieve_subclass(target_clz_rdf_type)
            # rebuild the model in case there're any ForwardRef that were not resolved previously
            # force=True is used to ensure that the model is rebuilt to accommodate inherited ForwardRefs
            # see https://github.com/pydantic/pydantic/issues/12075
            target_clz.model_rebuild(force=True)
            # rebuild field cache after model rebuild to handle any newly resolved forward references
            target_clz._process_field_info_cache()
            KnowledgeGraph._add_iri_to_loading(
                target_clz.shallow_construct(instance_iri=iri)
            )

            # instead of calling cls.get_object_properties() and cls.get_data_properties()
            # calling methods of target_clz ensures that all properties are correctly inherited
            ops = target_clz.get_object_properties()
            dps = target_clz.get_data_properties()
            # handle object properties (where the recursion happens)
            # the situation where two instances pointing to each other (or if there's circular nodes)
            #   is enabled by stopping pulling at KnowledgeGraph.iri_loading_in_progress
            # here object_properties_dict is a fetch of the remote KG
            object_properties_dict = {}
            for op_iri, op_dct in ops.items():
                # TODO NOTE optimise below, it's very ugly now...
                # fetch object property values from props if present
                if op_iri in props:
                    c_tp: GraphBaseModel = target_clz.get_field_info_for_ogm(
                        op_dct["field"]
                    )[0]
                    if flag_pull:
                        # recursively pull connected objects
                        _op_field = c_tp.pull_from_kg(
                            props[op_iri],
                            query_client,
                            recursive_depth,
                            force_overwrite_local,
                        )
                    else:
                        # create shallow objects or use cached ones
                        _op_field = [
                            (
                                KnowledgeGraph.get_object_from_lookup(_o_i)
                                if bool(KnowledgeGraph.get_object_from_lookup(_o_i))
                                else c_tp.shallow_construct(instance_iri=_o_i)
                            )
                            for _o_i in props[op_iri]
                        ]

                    # cast to appropriate container or scalar based on annotation
                    annotation = target_clz.model_fields[op_dct["field"]].annotation
                    if bool(get_origin(annotation)):
                        if get_origin(annotation) is not Union:
                            # container type, e.g. list[MyClass], set[MyClass]
                            _op_field = get_origin(annotation)(_op_field)
                        else:
                            _inner_type = get_args(annotation)[0]
                            if bool(get_origin(_inner_type)):
                                # inner container type, e.g. list[MyClass]
                                _op_field = get_origin(_inner_type)(_op_field)
                            else:
                                # inner scalar, expect single value
                                if len(_op_field) == 1:
                                    _op_field = _op_field[0]
                                else:
                                    raise ValueError(
                                        f"Error: the object property {op_dct['field']} of class {target_clz.__name__} has multiple values, but it is expected to have only one value as FieldInfo: {target_clz.model_fields[op_dct['field']]}."
                                    )
                    else:
                        # Non-container annotation: treat as scalar, collapse list
                        if len(_op_field) == 1:
                            _op_field = _op_field[0]
                        elif len(_op_field) == 0:
                            _op_field = None
                        else:
                            raise ValueError(
                                f"Error: the object property {op_dct['field']} of class {target_clz.__name__} has multiple values, but it is expected to have only one value as FieldInfo: {target_clz.model_fields[op_dct['field']]} ."
                            )
                    object_properties_dict[op_dct["field"]] = _op_field
            # here we handle data properties (data_properties_dict is a fetch of the remote KG)
            # TODO NOTE optimise below, it's very ugly now...
            data_properties_dict = {}
            for dp_iri, dp_dct in dps.items():
                if dp_iri in props:
                    # If this field is a tuple-annotated data property, directly query rdf:List via a single
                    # property-path SPARQL to retrieve ordered elements (works for local and remote clients).
                    try:
                        _ann_check = target_clz.model_fields[dp_dct["field"]].annotation
                        is_tuple_ann, tuple_args = _is_tuple_annotation(_ann_check)
                        if is_tuple_ann:
                            elem_type = _tuple_element_type_from_args(tuple_args or ())

                            # If a local rdflib Graph store is available, traverse directly (fast path)
                            g = getattr(query_client, "store", None)
                            if g is not None:
                                subj = URIRef(_trim_iri(iri))
                                pred = URIRef(_trim_iri(dp_iri))
                                heads = [o for _, _, o in g.triples((subj, pred, None))]
                                if heads:
                                    head = heads[0]
                                    values_local: List[Any] = []
                                    node = head
                                    seen_nodes = set()
                                    while (
                                        node
                                        and node != RDF.nil
                                        and node not in seen_nodes
                                    ):
                                        seen_nodes.add(node)
                                        first = g.value(node, RDF.first)
                                        if first is not None:
                                            v = first.toPython()
                                            # coerce
                                            if isinstance(elem_type, type):
                                                try:
                                                    if elem_type is bool:
                                                        v = (
                                                            v
                                                            if isinstance(v, bool)
                                                            else (
                                                                str(v).strip().lower()
                                                                in ("true", "1")
                                                            )
                                                        )
                                                    else:
                                                        v = elem_type(v)
                                                except Exception:
                                                    pass
                                            values_local.append(v)
                                        node = g.value(node, RDF.rest)
                                        if node is None:
                                            break
                                    data_properties_dict[dp_dct["field"]] = tuple(
                                        values_local
                                    )
                                    continue

                            # Prepare a placeholder to satisfy validation (especially for fixed-length tuples)
                            def _default_for(t):
                                try:
                                    if t is bool:
                                        return False
                                    if t is int:
                                        return 0
                                    if t is float:
                                        return 0.0
                                    if t is str:
                                        return ""
                                except Exception:
                                    pass
                                return None

                            if (
                                len(tuple_args or ()) == 2
                                and (tuple_args or ())[1] is Ellipsis
                            ):
                                placeholder: Tuple[Any, ...] = tuple()
                            elif tuple_args:
                                base_t = (
                                    elem_type if isinstance(elem_type, type) else Any
                                )
                                dv = _default_for(base_t)
                                if dv is None:
                                    dv = False
                                placeholder = tuple(dv for _ in range(len(tuple_args)))
                            else:
                                placeholder = tuple()
                            data_properties_dict[dp_dct["field"]] = placeholder

                            def _coerce_elem(v: Any):
                                try:
                                    if elem_type is bool:
                                        if isinstance(v, bool):
                                            return v
                                        if v is None:
                                            return False
                                        s = str(v).strip().lower()
                                        if s in ("true", "1", "yes", "y", "t"):
                                            return True
                                        if s in ("false", "0", "no", "n", "f"):
                                            return False
                                        return bool(v)
                                    if elem_type is int:
                                        return int(v)
                                    if elem_type is float:
                                        return float(v)
                                    if elem_type is str or elem_type is None:
                                        return str(v)
                                except Exception:
                                    return v
                                return v

                            s_iri = iri
                            p_iri = dp_iri
                            rdf_first = RDF.first.toPython()
                            rdf_rest = RDF.rest.toPython()
                            rdf_nil = RDF.nil.toPython()
                            # Single property-path query anchored at subject/predicate to reach all list cells
                            q_list = (
                                "SELECT ?cell ?first ?rest WHERE { "
                                f"VALUES (?s ?p) {{ (<{_trim_iri(s_iri)}> <{_trim_iri(p_iri)}>) }} "
                                f"?s ?p ?x . FILTER(?x != <{rdf_nil}>) "
                                f"?x (<{rdf_rest}>)* ?cell . "
                                f"OPTIONAL {{ ?cell <{rdf_first}> ?first }} "
                                f"OPTIONAL {{ ?cell <{rdf_rest}> ?rest }} "
                                "}"
                            )
                            rows = query_client.query(q_list)
                            if not rows:
                                # Try a direct rdflib traversal fallback when available
                                g = getattr(query_client, "store", None)
                                if g is not None:
                                    subj = URIRef(_trim_iri(s_iri))
                                    pred = URIRef(_trim_iri(p_iri))
                                    heads = [
                                        o for _, _, o in g.triples((subj, pred, None))
                                    ]
                                    if not heads:
                                        continue
                                    head = heads[0]
                                    if head == RDF.nil:
                                        # explicit empty list
                                        data_properties_dict[dp_dct["field"]] = tuple()
                                        continue
                                    values_fallback: List[Any] = []
                                    node = head
                                    seen_nodes = set()
                                    while (
                                        node
                                        and node != RDF.nil
                                        and node not in seen_nodes
                                    ):
                                        seen_nodes.add(node)
                                        first = g.value(node, RDF.first)
                                        if first is not None:
                                            values_fallback.append(
                                                _coerce_elem(first.toPython())
                                            )
                                        node = g.value(node, RDF.rest)
                                        if node is None:
                                            break
                                    data_properties_dict[dp_dct["field"]] = tuple(
                                        values_fallback
                                    )
                                # Otherwise, leave placeholder as-is (empty or fixed-length defaults)
                                continue
                            cell_first: Dict[Any, Any] = {}
                            cell_rest: Dict[Any, Any] = {}
                            for r in rows:
                                if not isinstance(r, dict):
                                    continue
                                c = r.get("cell")
                                if c is None:
                                    continue
                                if r.get("first") is not None:
                                    cell_first[c] = r["first"]
                                if r.get("rest") is not None:
                                    cell_rest[c] = r["rest"]

                            # Determine head cell: a cell that is not referenced by any other cell's rest
                            cells = set(cell_first.keys()) | set(cell_rest.keys())
                            rest_targets = set(cell_rest.values())
                            head_cell = None
                            for c in cells:
                                if c not in rest_targets:
                                    head_cell = c
                                    break

                            items: List[Any] = []
                            current = head_cell
                            # Safety guard against malformed cycles
                            for _ in range(len(cell_first) + 2):
                                if current is None:
                                    break
                                if current in cell_first:
                                    items.append(_coerce_elem(cell_first[current]))
                                nxt = cell_rest.get(current)
                                if nxt is None or str(nxt) == rdf_nil:
                                    break
                                current = nxt
                            # Fallback: if we couldn't reconstruct via property-path rows, iteratively follow rest
                            expected_len = None
                            if tuple_args and not (
                                len(tuple_args) == 2 and tuple_args[1] is Ellipsis
                            ):
                                expected_len = len(tuple_args)
                            if (expected_len is None and len(items) == 0) or (
                                expected_len is not None and len(items) < expected_len
                            ):
                                items = []
                                node = head_cell
                                seen = set()
                                while node and node not in seen:
                                    seen.add(node)
                                    q_step = (
                                        "SELECT ?first ?rest WHERE { "
                                        f"VALUES ?n {{ <{_trim_iri(node)}> }} "
                                        f"OPTIONAL {{ ?n <{rdf_first}> ?first }} "
                                        f"OPTIONAL {{ ?n <{rdf_rest}> ?rest }} "
                                        "} LIMIT 1"
                                    )
                                    step = query_client.query(q_step)
                                    if not step:
                                        break
                                    r = step[0] if isinstance(step[0], dict) else {}
                                    f_val = r.get("first")
                                    r_val = r.get("rest")
                                    if f_val is None and r_val is None:
                                        break
                                    if f_val is not None:
                                        items.append(_coerce_elem(f_val))
                                    if r_val is None or str(r_val) == rdf_nil:
                                        break
                                    node = r_val

                            data_properties_dict[dp_dct["field"]] = tuple(items)
                            continue
                    except Exception:
                        # Keep placeholder; skip generic literal handling for tuple fields
                        continue
                    # here we need to convert the data property to the correct type
                    _dp_tp = target_clz.get_field_info_for_ogm(dp_dct["field"])[0]
                    # Cast RDF literal values to appropriate Python types.
                    # Some annotations (e.g., typing.Literal) are not directly callable; fallback to str in such cases.
                    cast_type = _dp_tp
                    try:
                        # If cast_type is not a plain type (e.g., typing.Literal), prefer str casting
                        from typing import Literal as _TypingLiteral  # type: ignore

                        if (
                            not isinstance(cast_type, type)
                            or cast_type is _TypingLiteral
                        ):
                            cast_type = str
                    except Exception:
                        cast_type = str

                    # TODO NOTE optimise below, it's very ugly now...
                    _dp_field = [cast_type(_) for _ in props[dp_iri]]
                    if bool(
                        get_origin(target_clz.model_fields[dp_dct["field"]].annotation)
                    ):
                        # Field is annotated with a typing construct (e.g., List[str], Union[str, ...], Literal['a','b']).
                        _ann = target_clz.model_fields[dp_dct["field"]].annotation
                        _ann_origin = get_origin(_ann)
                        # Import locally to compare identity with typing.Literal
                        try:
                            from typing import Literal as _TypingLiteral  # type: ignore
                        except Exception:
                            _TypingLiteral = None  # type: ignore

                        if _ann_origin == _TypingLiteral:
                            # Literal[...] → treat as scalar, not a container
                            if len(_dp_field) == 1:
                                _dp_field = _dp_field[0]
                            else:
                                raise ValueError(
                                    f"Error: the data property {dp_dct['field']} of class {target_clz.__name__} has multiple values, but it is expected to have only one value as FieldInfo: {target_clz.model_fields[dp_dct['field']]}."
                                )
                        elif _ann_origin is not Union:
                            # Container type like list[str], set[str] - cast list to container
                            _dp_field = _ann_origin(_dp_field)
                        else:
                            # Union[...] - inspect the first inner type
                            _inner_type = get_args(_ann)[0]
                            _inner_origin = get_origin(_inner_type)
                            if bool(_inner_origin):
                                if _inner_origin == _TypingLiteral:
                                    # Union[Literal[...], T] - treat as scalar
                                    if len(_dp_field) == 1:
                                        _dp_field = _dp_field[0]
                                    else:
                                        raise ValueError(
                                            f"Error: the data property {dp_dct['field']} of class {target_clz.__name__} has multiple values, but it is expected to have only one value as FieldInfo: {target_clz.model_fields[dp_dct['field']]}."
                                        )
                                else:
                                    # Inner type is a container (e.g., list[str])
                                    _dp_field = _inner_origin(_dp_field)
                            else:
                                # Inner type is scalar - expect single value
                                if len(_dp_field) == 1:
                                    _dp_field = _dp_field[0]
                                else:
                                    raise ValueError(
                                        f"Error: the data property {dp_dct['field']} of class {target_clz.__name__} has multiple values, but it is expected to have only one value as FieldInfo: {target_clz.model_fields[dp_dct['field']]}."
                                    )
                    else:
                        # meaning that the field is simply the subclass of GraphBaseModel, e.g. MyClass
                        if len(_dp_field) == 1:
                            _dp_field = _dp_field[0]
                        else:
                            raise ValueError(
                                f"Error: the data property {dp_dct['field']} of class {target_clz.__name__} has multiple values, but it is expected to have only one value as FieldInfo: {target_clz.model_fields[dp_dct['field']]}."
                            )
                    data_properties_dict[dp_dct["field"]] = _dp_field
            # handle rdfs:label and rdfs:comment (also fetch of the remote KG)
            rdfs_properties_dict = {}
            if RDFS.label.toPython() in props:
                rdfs_properties_dict["rdfs_label"] = set(
                    list(props[RDFS.label.toPython()])
                )
            if RDFS.comment.toPython() in props:
                rdfs_properties_dict["rdfs_comment"] = set(
                    list(props[RDFS.comment.toPython()])
                )
            # instantiate the object
            if inst is not None and type(inst) is target_clz:
                for op_iri, op_dct in ops.items():
                    if flag_pull:
                        # below lines pull those object properties that are NOT connected in the remote KG,
                        # but are connected in the local python memory
                        # e.g. object `a` has a field `to_b` that points to object `b`
                        # but triple <a> <to_b> <b> does not exist in the KG
                        # this code then ensures the cache of object `b` is accurate
                        # TODO [future] below query can be combined with those connected in the KG to save amount of queries
                        c_tp: GraphBaseModel = target_clz.get_field_info_for_ogm(
                            op_dct["field"]
                        )[0]
                        _o = getattr(inst, op_dct["field"])
                        _o = _to_set(_o) if _o is not None else set()
                        c_tp.pull_from_kg(
                            set([o.instance_iri for o in _o])
                            - set(props.get(op_iri, [])),
                            query_client,
                            recursive_depth,
                            force_overwrite_local,
                        )
                # now collect all fetched values
                try:
                    fetched = {
                        # k: _to_set([o.instance_iri for o in v] if not isinstance(v, GraphBaseModel) else v)
                        k: v
                        for k, v in object_properties_dict.items()
                    }  # object properties
                except Exception as e:
                    print("error")
                    raise ValueError(
                        f"Error while pulling object properties for {inst.instance_iri}: {e} \n Queried object properties: {object_properties_dict}"
                    )
                fetched.update(
                    {
                        k: _to_set(copy.deepcopy(v))
                        for k, v in data_properties_dict.items()
                    }
                )  # data properties
                fetched.update(rdfs_properties_dict)  # rdfs properties
                # compare it with cached values and local values for all object/data/rdfs properties
                # if the object is already in the lookup, then update the object for those fields that are not modified in the python
                try:
                    # TODO model update based on json?
                    # TODO for diff between fetch and local etc. iterate over the triples' differences in graph, then assign setattr
                    # TODO maybe can also add sync lock?
                    # TODO after fetch, how to generate graph object? does rdflib sparqlstore able to do this?
                    inst._update_according_to_fetch(
                        fetched, flag_pull, force_overwrite_local
                    )
                    # state management
                    inst._state = ObjectState.LOADED
                except Exception as e:
                    # if there's any error, remove the iri from the loading status
                    # otherwise it will block any further pulling of the same object
                    KnowledgeGraph._remove_iri_from_loading(inst.instance_iri)
                    raise e
            else:
                # if the object is not in the lookup, create a new object
                inst = target_clz(
                    instance_iri=iri,
                    **rdfs_properties_dict,
                    **object_properties_dict,
                    **data_properties_dict,
                )
                inst._create_cache()
                # state management
                inst._state = ObjectState.LOADED

            inst._exist_in_kg = True
            # update cache here
            instance_lst.append(inst)
            # remote inst from the loading status
            KnowledgeGraph._remove_iri_from_loading(inst.instance_iri)
        return instance_lst

    @classmethod
    def pull_all_instances_from_kg(
        cls,
        query_client: QueryClient,
        recursive_depth: int = 0,
        force_overwrite_local: bool = False,
    ) -> Set[GraphBaseModel]:
        """
        This function pulls all instances of the calling class from the knowledge graph (triplestore).
        It calls the pull_from_kg function with the IRIs of all instances of the calling class.
        By default, it pulls the instances with no recursion.

        Args:
            query_client (QueryClient): The SPARQL client that is used to pull the data from the KG
            recursive_depth (int): The depth of the recursion, 0 means no recursion, -1 means infinite recursion, n means n-level recursion
            force_overwrite_local (bool): Whether to force overwrite the local values with the remote values

        Returns:
            Set[GraphBaseModel]: A set of objects that are pulled from the KG
        """
        iris = query_client.get_all_instances_of_class(cls.rdf_type)
        return cls.pull_from_kg(
            iris, query_client, recursive_depth, force_overwrite_local
        )

    @classmethod
    def get_object_and_data_properties(
        cls,
    ) -> Dict[str, Dict[str, Union[str, Type[GraphBaseProperty]]]]:
        """
        This function returns the object and data properties of the calling class.
        This method calls the get_object_properties and get_data_properties functions and returns the combined dictionary.

        Returns:
            Dict[str, Dict[str, Union[str, Type[GraphBaseProperty]]]]: A dictionary containing the object and data properties of the calling class
        """
        return {**cls.get_object_properties(), **cls.get_data_properties()}

    @classmethod
    def get_object_properties(
        cls,
    ) -> Dict[str, Dict[str, Union[str, Type[ObjectProperty]]]]:
        """
        This function returns the object properties of the calling class.

        Returns:
            Dict[str, Union[str, Type[ObjectProperty]]]]: A dictionary containing the object properties of the calling class
                in the format of {predicate_iri: {'field': field_name, 'type': field_clz}}
                e.g. {'https://twa.com/myObjectProperty': {'field': 'myObjectProperty', 'type': MyObjectProperty}}
        """
        dct_op = {}
        if cls.__irirefs__ is None:
            return dct_op
        for f, prop_iri in cls.__irirefs__.items():
            prop_clz = KnowledgeGraph.property_lookup[prop_iri]
            if issubclass(prop_clz, ObjectProperty):
                dct_op[prop_iri] = {"field": f, "type": prop_clz}
        return dct_op

    @classmethod
    def get_data_properties(
        cls,
    ) -> Dict[str, Dict[str, Union[str, Type[DatatypeProperty]]]]:
        """
        This function returns the data properties of the calling class.

        Returns:
            Dict[str, Dict[str, Union[str, Type[DatatypeProperty]]]]: A dictionary containing the data properties of the calling class
                in the format of {predicate_iri: {'field': field_name, 'type': field_clz}}
                e.g. {'https://twa.com/myDatatypeProperty': {'field': 'myDatatypeProperty', 'type': MyDatatypeProperty}}
        """
        dct_dp = {}
        if cls.__irirefs__ is None:
            return dct_dp
        for f, prop_iri in cls.__irirefs__.items():
            prop_clz = KnowledgeGraph.property_lookup[prop_iri]
            if issubclass(prop_clz, DatatypeProperty):
                dct_dp[prop_clz.predicate_iri] = {"field": f, "type": prop_clz}
        return dct_dp

    @classmethod
    def _export_to_owl(cls, g: Graph) -> Graph:
        """
        This function exports the triples of the calling class to an RDF graph in OWL format.
        It operates at the TBox level.

        Args:
            g (Graph): The rdflib.Graph object to which the property will be added

        Returns:
            Graph: The rdflib.Graph object with the added triples
        """
        # rebuild model to resolve any ForwardRef
        try:
            # force=True is used to ensure that the model is rebuilt to accommodate inherited ForwardRefs
            # see https://github.com/pydantic/pydantic/issues/12075
            cls.model_rebuild(force=True)
        except PydanticUndefinedAnnotation as e:
            raise Exception(
                f"Class {cls.__qualname__} not fully initialised: {cls.model_fields}"
            ) from e
        cls_iri = cls.rdf_type
        g.add((URIRef(cls_iri), RDF.type, OWL.Class))
        g.add(
            (
                URIRef(cls_iri),
                RDFS.isDefinedBy,
                URIRef(cls.rdfs_isDefinedBy.namespace_iri),
            )
        )
        # add rdfs_comment_clz and rdfs_label_clz for class
        if bool(cls.rdfs_comment_clz):
            for comment in cls.rdfs_comment_clz:
                g.add((URIRef(cls_iri), RDFS.comment, Literal(comment)))
        if bool(cls.rdfs_label_clz):
            for label in cls.rdfs_label_clz:
                g.add((URIRef(cls_iri), RDFS.label, Literal(label)))
        # add direct super classes only (not transitive inheritance)
        for base_cls in cls.__bases__:
            # only add subClassOf relationships for direct parent classes that are GraphBaseModel subclasses
            # and are not GraphBaseModel itself -- issubclass(GraphBaseModel, GraphBaseModel) is True
            # if it doesn't have rdf_type, here should throw an error
            if issubclass(base_cls, GraphBaseModel) and base_cls is not GraphBaseModel:
                try:
                    g.add(
                        (
                            URIRef(cls_iri),
                            RDFS.subClassOf,
                            URIRef(base_cls.rdf_type),
                        )
                    )
                except AttributeError:
                    raise Exception(
                        f"Class {base_cls.__name__} not fully initialised as it lacks rdf_type."
                    )
        # add cardinality for object and data properties
        for prop_iri, prop_dct in cls.get_object_and_data_properties().items():
            prop = prop_dct["type"]
            tp, min_car, max_car, constraint_metadata = cls.get_field_info_for_ogm(
                prop_dct["field"]
            )
            if any([bool(min_car), max_car not in (None, math.inf, float("inf"))]):
                restriction = BNode()
                flag_qualified_cardinality = False
                if bool(min_car):
                    if min_car == max_car:
                        g.add(
                            (
                                restriction,
                                OWL.qualifiedCardinality,
                                Literal(min_car, datatype=XSD.nonNegativeInteger),
                            )
                        )
                        flag_qualified_cardinality = True
                    else:
                        g.add(
                            (
                                restriction,
                                OWL.minQualifiedCardinality,
                                Literal(min_car, datatype=XSD.nonNegativeInteger),
                            )
                        )
                if (
                    bool(max_car)
                    and max_car not in (math.inf, float("inf"))
                    and not flag_qualified_cardinality
                ):
                    g.add(
                        (
                            restriction,
                            OWL.maxQualifiedCardinality,
                            Literal(max_car, datatype=XSD.nonNegativeInteger),
                        )
                    )
                g.add((restriction, RDF.type, OWL.Restriction))
                if issubclass(prop, ObjectProperty):
                    g.add((restriction, OWL.onClass, URIRef(tp.rdf_type)))
                else:
                    g.add(
                        (
                            restriction,
                            OWL.onClass,
                            URIRef(_castPythonToXSD(tp)),
                        )
                    )
                g.add((restriction, OWL.onProperty, URIRef(prop_iri)))
                g.add((URIRef(cls_iri), RDFS.subClassOf, restriction))

        # add restrictions for overridden field types in subclasses
        g = cls._export_field_type_overrides_to_owl(g)

        return g

    @classmethod
    def _export_field_type_overrides_to_owl(cls, g: Graph) -> Graph:
        """
        Export OWL restrictions for fields that override their type annotation from parent classes.

        When a subclass overrides a field with a different type (e.g., B.has: list[Z] overriding A.has: list[X]),
        this creates an owl:allValuesFrom restriction to capture the type constraint.

        Args:
            g: The RDF graph to add restrictions to
        """
        if not cls.__irirefs__:
            return g

        cls_iri = cls.rdf_type

        for field_name, prop_iri in cls.__irirefs__.items():
            # check if this field exists in current class's model_fields
            if field_name not in cls.model_fields:
                continue

            # get the current class's field type
            try:
                current_type, _, _, _ = cls.get_field_info_for_ogm(field_name)
            except (ValueError, KeyError):
                # skip fields that can't be processed (might have forward refs or other issues)
                continue

            # check parent classes to see if this field is overridden
            parent_type = None
            for parent_cls in cls.__bases__:
                if (
                    hasattr(parent_cls, "__irirefs__")
                    and parent_cls.__irirefs__
                    and field_name in parent_cls.__irirefs__
                    and hasattr(parent_cls, "model_fields")
                    and field_name in parent_cls.model_fields
                ):
                    try:
                        parent_type, _, _, _ = parent_cls.get_field_info_for_ogm(
                            field_name
                        )
                        break  # use the first parent that defines this field
                    except (ValueError, KeyError):
                        continue

            # if we found a parent type and it's different from current type, create restriction
            if (
                parent_type is not None
                and current_type != parent_type
                and hasattr(current_type, "rdf_type")
            ):
                prop_cls = KnowledgeGraph.property_lookup.get(prop_iri)
                if prop_cls and issubclass(prop_cls, ObjectProperty):
                    # create owl:allValuesFrom restriction for object properties
                    restriction = BNode()
                    g.add((restriction, RDF.type, OWL.Restriction))
                    g.add((restriction, OWL.onProperty, URIRef(prop_iri)))
                    g.add(
                        (
                            restriction,
                            OWL.allValuesFrom,
                            URIRef(current_type.rdf_type),
                        )
                    )
                    g.add((URIRef(cls_iri), RDFS.subClassOf, restriction))
                elif prop_cls and issubclass(prop_cls, DatatypeProperty):
                    # create owl:allValuesFrom restriction for data properties
                    restriction = BNode()
                    g.add((restriction, RDF.type, OWL.Restriction))
                    g.add((restriction, OWL.onProperty, URIRef(prop_iri)))
                    g.add(
                        (
                            restriction,
                            OWL.allValuesFrom,
                            URIRef(_castPythonToXSD(current_type)),
                        )
                    )
                    g.add((URIRef(cls_iri), RDFS.subClassOf, restriction))

        return g

    def _create_cache(self, recursive_depth: int = 0, traversed_iris: set = None):
        """
        This function creates a cache of the instance of the calling class.
        The recursion stops when the IRI is traversed already.

        Args:
            recursive_depth (int): The depth of the recursion, 0 means no recursion, -1 means infinite recursion, n means n-level recursion
            traversed_iris (set): A set of IRIs that were already traversed in recursion
        """
        # Update only graph-based cache and propagate to connected objects to refresh their caches.
        if traversed_iris is None:
            traversed_iris = set()
        if self.instance_iri in traversed_iris:
            return
        traversed_iris.add(self.instance_iri)

        # Recurse to connected, non-shallow children to update their caches when depth allows
        next_depth = max(recursive_depth - 1, 0) if recursive_depth > -1 else -1
        for f, prop_iri in self.__irirefs__.items():
            prop = KnowledgeGraph.property_lookup[prop_iri]
            if issubclass(prop, ObjectProperty):
                objs = (
                    _to_set(getattr(self, f)) if getattr(self, f) is not None else set()
                )
                for o in objs:
                    if (
                        isinstance(o, GraphBaseModel)
                        and (next_depth == -1 or next_depth > -1)
                        and not o.is_shallow()
                    ):
                        o._create_cache(next_depth, traversed_iris)

        # update graph snapshot cache (best-effort)
        try:
            # Cache only the subject's own triples (depth=0) but include full
            # blank-node closures (e.g., rdf:List) via graph(). This mirrors the
            # previous dict-based _latest_cache semantics: one-hop view without
            # recursively embedding children, avoiding duplicated cross-subgraphs.
            self._latest_cache_graph = self._materialize_graph(0)
        except Exception:
            # if graph materialization fails for any reason, fall back to empty graph
            self._latest_cache_graph = Graph()

    def revert_local_changes(self):
        """This function reverts the local changes made to the python object to cached values."""
        # TODO: implement revert using _latest_cache_graph-derived field views
        # see https://github.com/jb2197/akg4pyscf/issues/15
        raise NotImplementedError("This function is not implemented yet.")

    def _update_according_to_fetch(
        self,
        fetched: dict,
        flag_connect_object: bool,
        force_overwrite_local: bool = False,
    ):
        """
        Graph-based reconciliation of fetched vs cached vs local at subject level.

        - Build subject-only graphs for fetched and cached, derive per-field sets
        - Resolve conflicts similarly to old logic; apply merged values to local
        - Update subject cache graph to fetched state
        """
        # Build graphs
        fetched_graph = self._build_subject_graph_from_fetched(fetched)
        cached_graph = self._latest_cache_graph  # already depth-0
        local_graph = self._materialize_graph(0)

        # Extract per-field sets
        fv_fetched = self._extract_field_values_from_subject_graph(fetched_graph)
        fv_cached = self._extract_field_values_from_subject_graph(cached_graph)
        fv_local = self._extract_field_values_from_subject_graph(local_graph)

        resolved: Dict[str, Set[Any]] = {}

        def resolve_field(field: str):
            fetched_set = (
                _to_set(fv_fetched.get(field))
                if fv_fetched.get(field) is not None
                else set()
            )
            cached_set = (
                _to_set(fv_cached.get(field))
                if fv_cached.get(field) is not None
                else set()
            )
            local_set = (
                _to_set(fv_local.get(field))
                if fv_local.get(field) is not None
                else set()
            )

            if fetched_set == cached_set:
                # no remote changes; keep local as-is
                resolved[field] = local_set
                return
            # remote changed
            if local_set == cached_set:
                # no local changes; accept remote
                resolved[field] = fetched_set
                return
            # both changed; check conflict
            if local_set != fetched_set:
                local_removed = cached_set - local_set
                local_kept = local_set.intersection(cached_set)
                fetched_removed = cached_set - fetched_set
                fetched_kept = fetched_set.intersection(cached_set)
                conflict = bool(
                    (local_kept & fetched_removed) or (local_removed & fetched_kept)
                )
                if conflict and not force_overwrite_local:
                    # include predicate IRI in message to match test expectations
                    prop_iri = None
                    if (
                        hasattr(self.__class__, "__irirefs__")
                        and self.__class__.__irirefs__
                    ):
                        prop_iri = self.__class__.__irirefs__.get(field)
                    iri_part = prop_iri if prop_iri else field
                    # compute diagnostics matching legacy tests
                    objs_appear_remote = fetched_set
                    objs_appear_local = local_set
                    objs_removed_remote = cached_set - fetched_set
                    objs_removed_local = cached_set - local_set
                    objs_kept_remote = fetched_set.intersection(cached_set)
                    objs_kept_local = local_set.intersection(cached_set)
                    msg = (
                        f"The remote changes in knowledge graph conflicts with local changes for {self.instance_iri} {iri_part}.\n"
                        f"Remote: {fetched_set}\nLocal : {local_set}\nCached: {cached_set}\n"
                        f"Objects appear in the remote: {objs_appear_remote}\n"
                        f"Objects appear in the local: {objs_appear_local}\n"
                        f"Objects removed in the remote: {objs_removed_remote}\n"
                        f"Objects removed in the local: {objs_removed_local}\n"
                        f"Objects intended to be kept in the remote: {objs_kept_remote}\n"
                        f"Objects intended to be kept in the local: {objs_kept_local}\n"
                        f"Objects cached in the local: {cached_set}"
                    )
                    raise Exception(msg)
                if conflict and force_overwrite_local:
                    prop_iri = None
                    if (
                        hasattr(self.__class__, "__irirefs__")
                        and self.__class__.__irirefs__
                    ):
                        prop_iri = self.__class__.__irirefs__.get(field)
                    iri_part = prop_iri if prop_iri else field
                    # detailed warning matching tests
                    objs_appear_remote = fetched_set
                    objs_appear_local = local_set
                    cached_set_local = cached_set
                    warnings.warn(
                        "The remote changes in knowledge graph conflicts with local changes "
                        f"for {self.instance_iri} {iri_part} but is now overwritten by the remote changes:\n"
                        f"Objects appear in the remote: {objs_appear_remote}\n"
                        f"Objects appeared in the local BUT ARE NOW OVERWRITTEN BY THE REMOTE VALUES: {objs_appear_local}\n"
                        f"Objects cached in the local BUT ARE NOW OVERWRITTEN BY THE REMOTE VALUES: {cached_set_local}"
                    )
                    resolved[field] = fetched_set
                else:
                    # no conflict; merge
                    resolved[field] = local_set.union(fetched_set)
            else:
                # local equals remote, keep either
                resolved[field] = local_set

        # Resolve for all declared fields
        for f_name in self.__irirefs__.keys():
            resolve_field(f_name)
        # comments/labels
        for r in ["rdfs_comment", "rdfs_label"]:
            resolve_field(r)

        # Apply resolved values to local
        self._apply_subject_graph_to_local(
            self._build_subject_graph_from_fetched(resolved), flag_connect_object
        )

        # Update cache graph to fetched state
        self._latest_cache_graph = fetched_graph

    def get_object_property_by_iri(self, iri: str) -> ObjectProperty:
        """
        This function returns the object property by the IRI of the property.

        Args:
            iri (str): IRI of the object property

        Returns:
            ObjectProperty: The object property
        """
        dct = self.__class__.get_object_properties()
        field_name = dct.get(iri, {}).get("field", None)
        if field_name is not None:
            return getattr(self, field_name)
        else:
            return None

    def delete_in_kg(self, query_client: QueryClient):
        # TODO implement this method
        raise NotImplementedError

    # --- Computed data properties hook ---
    def _computed_data_property_values(self) -> Dict[str, Set[Any]]:
        """Computed data properties for this instance.

        Subclasses can override to return a mapping from data property field name
        to a set of literal Python values to emit. These are respected by both
        graph() and _collect_diff_to_graph() so computed triples are consistently
        included in export and diff-based push.
        """
        return {}

    def push_to_kg(
        self,
        query_client: QueryClient,
        recursive_depth: int = 0,
        pull_first: bool = False,
        maximum_retry: int = 0,
        force_overwrite_if_pull_first: bool = False,
    ) -> Tuple[Graph, Graph]:
        """
        This function pushes the triples of the calling object to the knowledge graph (triplestore).

        Args:
            query_client (QueryClient): The SPARQL client object to be used to push the triples
            recursive_depth (int): The depth of the recursion, 0 means no recursion, -1 means infinite recursion, n means n-level recursion
            pull_first (bool): Whether to pull the latest triples from the KG before pushing the triples
            maximum_retry (int): The number of retries if any exception was raised during SPARQL update
            force_overwrite_if_pull_first (bool): Whether to force overwrite the local values with the remote values if `pull_first` is `True`

        Returns:
            Tuple[Graph, Graph]: A tuple of two rdflib.Graph objects containing the triples to be removed and added
        """
        # TODO [future] what happens when KG changed during processing in the python side? race conditions...
        # NOTE when push, the objects in memory are loaded to collect diff and only stops when it's string (i.e. no object cached)
        # this supports the situation where recursive_depth specified here is greater than the value used to pull the object

        # pull the latest triples from the KG if needed
        if pull_first:
            self.__class__.pull_from_kg(
                self.instance_iri,
                query_client,
                recursive_depth,
                force_overwrite_if_pull_first,
            )
        # type of changes: remove old triples, add new triples
        g_to_remove = Graph()
        g_to_add = Graph()
        traversed: set = set()
        g_to_remove, g_to_add = self._collect_diff_to_graph(
            g_to_remove, g_to_add, recursive_depth, traversed
        )

        # retry push if any exception is raised
        retry_delay = 2
        for attempt in range(0, maximum_retry + 1):
            try:
                query_client.delete_and_insert_graphs(g_to_remove, g_to_add)
                # if no exception was thrown, update cache
                self._create_cache(recursive_depth)
                # also refresh caches for all traversed objects involved in diff to ensure consistency
                for iri in traversed:
                    obj = KnowledgeGraph.get_object_from_lookup(iri)
                    if isinstance(obj, GraphBaseModel):
                        try:
                            obj._latest_cache_graph = obj._materialize_graph(0)
                        except Exception:
                            pass
                return g_to_remove, g_to_add
            except Exception as e:
                if attempt < maximum_retry:
                    time.sleep(retry_delay)
                else:
                    raise e

    def _collect_diff_to_graph(
        self,
        g_to_remove: Graph,
        g_to_add: Graph,
        recursive_depth: int = 0,
        traversed_iris: set = None,
    ) -> Tuple[Graph, Graph]:
        """
        Graph-based diff with single-layer caching:
        - Compare only the subject's own triples (depth=0) between cache and now.
        - Then, if recursion is requested, traverse connected objects via
          KnowledgeGraph and recursively accumulate their diffs.
        This mirrors the old dict cache behavior while handling rdf:List/BNodes.
        """
        if traversed_iris is None:
            traversed_iris = set()

        # Avoid cycles across recursive traversal
        if self.instance_iri in traversed_iris:
            return g_to_remove, g_to_add
        traversed_iris.add(self.instance_iri)

        # 1) Depth-0 diff at this subject (include BNode closures)
        try:
            cache_level = self._scope_graph_for_depth(
                self._latest_cache_graph, self.instance_iri, 0
            )
            now_level = self._materialize_graph(0)

            _both, only_in_cache, only_in_now = graph_diff(cache_level, now_level)
        except Exception:
            # Fallback: simple set subtraction
            cache_set = set(
                self._scope_graph_for_depth(
                    self._latest_cache_graph, self.instance_iri, 0
                )
            )
            now_set = set(self._materialize_graph(0))
            only_in_cache = Graph()
            only_in_now = Graph()
            for t in cache_set - now_set:
                only_in_cache.add(t)
            for t in now_set - cache_set:
                only_in_now.add(t)

        for t in only_in_cache:
            g_to_remove.add(t)
        for t in only_in_now:
            g_to_add.add(t)

        # 2) Recurse into connected objects if requested
        if recursive_depth != 0:
            next_depth = max(recursive_depth - 1, 0) if recursive_depth > -1 else -1
            for f, prop_iri in self.__irirefs__.items():
                prop = KnowledgeGraph.property_lookup.get(prop_iri)
                if not prop or not issubclass(prop, ObjectProperty):
                    continue
                # union of current and cached child IRIs
                current_vals = (
                    _to_set(getattr(self, f)) if getattr(self, f) is not None else set()
                )
                current_iris: Set[str] = set()
                for v in current_vals:
                    if isinstance(v, GraphBaseModel):
                        current_iris.add(v.instance_iri)
                    elif isinstance(v, str):
                        current_iris.add(_trim_iri(v))
                # cached edges from subject graph
                cached_iris: Set[str] = set()
                try:
                    subj = URIRef(self.instance_iri)
                    pred = URIRef(prop_iri)
                    for _, _, o in self._latest_cache_graph.triples((subj, pred, None)):
                        if isinstance(o, URIRef):
                            cached_iris.add(str(o))
                except Exception:
                    pass
                all_iris = current_iris | cached_iris
                # get declared target class for this field
                try:
                    target_cls, _, _, _ = self.__class__.get_field_info_for_ogm(f)
                except Exception:
                    target_cls = None
                for iri in all_iris:
                    child = KnowledgeGraph.get_object_from_lookup(iri)
                    if (
                        child is None
                        and isinstance(target_cls, type)
                        and issubclass(target_cls, GraphBaseModel)
                    ):
                        child = target_cls.shallow_construct(iri)
                    if isinstance(child, GraphBaseModel):
                        g_to_remove, g_to_add = child._collect_diff_to_graph(
                            g_to_remove, g_to_add, next_depth, traversed_iris
                        )

        return g_to_remove, g_to_add

    def _materialize_graph(
        self, recursive_depth: int = 0, traversed_iris: Optional[Set[str]] = None
    ) -> Graph:
        """
        Build an RDF graph of this instance and, optionally, its reachable objects
        according to the given recursive_depth.

        Depth semantics:
        - 0: only include triples where subject is this instance (plus BNode closures)
        - n>0: include subjects up to n hops away (only for loaded child objects)
        - -1: unlimited depth (but only traverses loaded objects)
        """
        g = Graph()
        if traversed_iris is None:
            traversed_iris = set()

        # prevent cycles
        if self.instance_iri in traversed_iris:
            return g
        traversed_iris.add(self.instance_iri)

        # always add this subject's triples
        self.graph(g)

        # manage depth for recursion
        if recursive_depth == 0:
            return g
        next_depth = max(recursive_depth - 1, 0) if recursive_depth > -1 else -1

        # recurse into object properties when allowed and available in memory
        for f, prop_iri in self.__irirefs__.items():
            prop = KnowledgeGraph.property_lookup.get(prop_iri)
            if not prop or not issubclass(prop, ObjectProperty):
                continue
            objs = _to_set(getattr(self, f)) if getattr(self, f) is not None else set()
            for o in objs:
                if isinstance(o, GraphBaseModel):
                    # only traverse into non-shallow children
                    if recursive_depth == -1 or (
                        recursive_depth > 0 and not o.is_shallow()
                    ):
                        child_g = o._materialize_graph(next_depth, traversed_iris)
                        for t in child_g:
                            g.add(t)
                # if it's a string IRI or shallow object, the edge from parent was already added by self.graph()

        return g

    def _scope_graph_for_depth(
        self, g: Graph, root_iri: str, recursive_depth: int
    ) -> Graph:
        """
        Return a subgraph scoped to the root_iri up to the given depth, including
        closures of any blank nodes (e.g., rdf:List) reachable from included triples.

        - Depth 0: only triples with subject=root_iri (plus blank node closures)
        - Depth n>0: include subjects up to n hops away
        - Depth -1: unlimited hops
        """
        scoped = Graph()

        # helper to include full closure for a bnode
        visited_bnodes: Set[BNode] = set()

        def include_bnode_closure(node: Any):
            stack = [node]
            while stack:
                bn = stack.pop()
                if not isinstance(bn, BNode) or bn in visited_bnodes:
                    continue
                visited_bnodes.add(bn)
                for s, p, o in g.triples((bn, None, None)):
                    scoped.add((s, p, o))
                    if isinstance(o, BNode):
                        stack.append(o)

        # BFS over URI subjects with depth control
        current_level: Set[URIRef] = {URIRef(root_iri)}
        visited_uris: Set[URIRef] = set(current_level)
        depth = recursive_depth

        while current_level:
            next_level: Set[URIRef] = set()
            for s in current_level:
                for _s, p, o in g.triples((s, None, None)):
                    scoped.add((_s, p, o))
                    if isinstance(o, BNode):
                        include_bnode_closure(o)
                    elif isinstance(o, URIRef):
                        # follow to next level if permitted
                        if depth != 0 and o not in visited_uris:
                            next_level.add(o)
                            visited_uris.add(o)

            if depth == 0:
                break
            if depth > 0:
                depth -= 1
            # depth == -1: do not decrement; traverse entire reachable component
            current_level = next_level

        return scoped

    # --- Helpers for graph-only cache reconciliation ---
    def _is_tuple_field(self, field_name: str) -> bool:
        """Check if a data property field is annotated as a tuple (possibly Optional/Union/Annotated).

        Returns True if the original field annotation denotes a tuple container.
        """
        try:
            field_info = self.__class__.model_fields.get(field_name)
            if field_info is None:
                return False
            ann = field_info.annotation
            origin = get_origin(ann)
            if origin is Annotated:
                args = get_args(ann)
                if args:
                    ann = args[0]
            is_tuple, _ = _is_tuple_annotation(ann)
            return is_tuple
        except Exception:
            return False

    def _parse_rdf_list_to_tuple(self, g: Graph, head: Any) -> Tuple[Any, ...]:
        """Parse an rdf:List starting at head node into a Python tuple of values.

        Attempts to preserve order by following RDF.first/rest until RDF.nil.
        """
        values: List[Any] = []
        node = head
        seen: Set[Any] = set()
        while node and node != RDF.nil and node not in seen:
            seen.add(node)
            first = g.value(node, RDF.first)
            if first is not None:
                try:
                    values.append(first.toPython())
                except Exception:
                    values.append(first)
            node = g.value(node, RDF.rest)
            if node is None:
                break
        return tuple(values)

    def _extract_field_values_from_subject_graph(self, g: Graph) -> Dict[str, Any]:
        """Extract per-field Python values from a subject-scoped graph.

        For object properties: returns set of object IRIs (strings).
        For data properties: returns set of literal values; for tuple-annotated fields, returns a tuple.
        Also extracts rdfs_label and rdfs_comment as sets of strings.
        """
        result: Dict[str, Any] = {}
        s = URIRef(self.instance_iri)
        # object and data properties
        for f, prop_iri in (self.__irirefs__ or {}).items():
            pred = URIRef(prop_iri)
            # object or data is determined by the registered property class
            prop = KnowledgeGraph.property_lookup.get(prop_iri)
            if prop is None:
                continue
            if issubclass(prop, ObjectProperty):
                iris: Set[str] = set()
                for _, _, o in g.triples((s, pred, None)):
                    if isinstance(o, URIRef):
                        iris.add(str(o))
                result[f] = iris
            else:
                # data property
                if self._is_tuple_field(f):
                    # expect a single head node for the list
                    heads = [o for _, _, o in g.triples((s, pred, None))]
                    if heads:
                        head = heads[0]
                        if isinstance(head, BNode) or head == RDF.nil:
                            result[f] = self._parse_rdf_list_to_tuple(g, head)
                        else:
                            # Unexpected literal/object, fallback to single-element tuple
                            try:
                                result[f] = (head.toPython(),)
                            except Exception:
                                result[f] = (head,)
                else:
                    vals: Set[Any] = set()
                    for _, _, o in g.triples((s, pred, None)):
                        try:
                            vals.add(o.toPython())
                        except Exception:
                            vals.add(o)
                    result[f] = vals

        # rdfs:label and rdfs:comment
        labels: Set[str] = set()
        for _, _, o in g.triples((s, RDFS.label, None)):
            try:
                labels.add(o.toPython())
            except Exception:
                labels.add(str(o))
        if labels:
            result["rdfs_label"] = labels

        comments: Set[str] = set()
        for _, _, o in g.triples((s, RDFS.comment, None)):
            try:
                comments.add(o.toPython())
            except Exception:
                comments.add(str(o))
        if comments:
            result["rdfs_comment"] = comments

        return result

    def _build_subject_graph_from_fetched(self, fetched: Dict[str, Any]) -> Graph:
        """Construct a subject-only graph from a fetched-per-field mapping.

        Handles object properties, normal literals, and tuple-annotated fields (rdf:List).
        """
        g = Graph()
        s = URIRef(self.instance_iri)
        # always type triple
        g.add((s, RDF.type, URIRef(self.rdf_type)))

        # object/data properties
        for f, prop_iri in (self.__irirefs__ or {}).items():
            if f not in fetched:
                continue
            pred = URIRef(prop_iri)
            prop = KnowledgeGraph.property_lookup.get(prop_iri)
            val = fetched.get(f)
            # normalise to a set for iteration (except tuple-annotated fields)
            if prop and issubclass(prop, ObjectProperty):
                objs = _to_set(val)
                for o in objs:
                    iri = o.instance_iri if isinstance(o, GraphBaseModel) else str(o)
                    g.add((s, pred, URIRef(_trim_iri(iri))))
            elif prop and issubclass(prop, DatatypeProperty):
                if self._is_tuple_field(f):
                    # Build rdf:List from tuple/list; if a set was passed, order is arbitrary
                    seq = None
                    if isinstance(val, tuple):
                        seq = list(val)
                    elif isinstance(val, list):
                        seq = val
                    elif isinstance(val, set):
                        seq = list(val)
                    else:
                        # scalar -> single-element tuple
                        seq = [val]
                    if seq is None:
                        continue
                    head = BNode()
                    g.add((s, pred, head))
                    current = head
                    for i, item in enumerate(seq):
                        lit = self._make_literal(item)
                        g.add((current, RDF.first, lit))
                        if i < len(seq) - 1:
                            nxt = BNode()
                            g.add((current, RDF.rest, nxt))
                            current = nxt
                        else:
                            g.add((current, RDF.rest, RDF.nil))
                else:
                    for item in _to_set(val):
                        lit = self._make_literal(item)
                        g.add((s, pred, lit))

        # rdfs fields
        labels = fetched.get("rdfs_label")
        if labels is not None:
            for lab in _to_set(labels):
                g.add((s, RDFS.label, Literal(lab)))
        comments = fetched.get("rdfs_comment")
        if comments is not None:
            for com in _to_set(comments):
                g.add((s, RDFS.comment, Literal(com)))

        return g

    def _apply_subject_graph_to_local(self, g: Graph, flag_connect_object: bool):
        """Apply subject-scoped graph values back to local fields.

        Respects container vs scalar annotations and tuple-annotated data properties.
        """
        s = URIRef(self.instance_iri)

        # object and data properties
        for f, prop_iri in (self.__irirefs__ or {}).items():
            pred = URIRef(prop_iri)
            prop = KnowledgeGraph.property_lookup.get(prop_iri)
            if prop is None:
                continue

            if issubclass(prop, ObjectProperty):
                iris = [
                    str(o)
                    for _, _, o in g.triples((s, pred, None))
                    if isinstance(o, URIRef)
                ]
                # determine target container/scalar shape from annotation
                ann = self.__class__.model_fields[f].annotation
                origin = get_origin(ann)
                # resolve the target class type for this field
                try:
                    target_cls, _, _, _ = self.__class__.get_field_info_for_ogm(f)
                except Exception:
                    target_cls = GraphBaseModel  # fallback
                objs: List[Any] = []
                for iri in iris:
                    obj = KnowledgeGraph.get_object_from_lookup(iri)
                    if (
                        obj is None
                        and isinstance(target_cls, type)
                        and issubclass(target_cls, GraphBaseModel)
                    ):
                        obj = target_cls.shallow_construct(iri)
                    if obj is None:
                        # last resort: keep IRI string (should not happen for validated fields)
                        obj = iri
                    objs.append(obj)
                # cast to appropriate container/scalar
                value = self._shape_from_annotation(objs, ann)
                setattr(self, f, value)
            else:
                # DatatypeProperty
                if self._is_tuple_field(f):
                    heads = [o for _, _, o in g.triples((s, pred, None))]
                    if not heads:
                        setattr(self, f, None)
                    else:
                        tup = self._parse_rdf_list_to_tuple(g, heads[0])
                        # cast elements to base type if known
                        try:
                            tuple_ann = self.__class__.model_fields[f].annotation
                            is_tuple, args = _is_tuple_annotation(tuple_ann)
                            elem_type = (
                                _tuple_element_type_from_args(args or ())
                                if is_tuple
                                else None
                            )
                        except Exception:
                            elem_type = None
                        if elem_type is not None and isinstance(elem_type, type):
                            coerced = [self._coerce_scalar(v, elem_type) for v in tup]
                            tup = tuple(coerced)
                        setattr(self, f, tup)
                else:
                    vals: List[Any] = []
                    for _, _, o in g.triples((s, pred, None)):
                        try:
                            vals.append(o.toPython())
                        except Exception:
                            vals.append(o)
                    # cast to base type
                    try:
                        base_tp = self.__class__.get_field_info_for_ogm(f)[0]
                    except Exception:
                        base_tp = str
                    casted = [self._coerce_scalar(v, base_tp) for v in vals]
                    # shape according to annotation
                    ann = self.__class__.model_fields[f].annotation
                    value = self._shape_from_annotation(casted, ann)
                    setattr(self, f, value)

        # rdfs fields
        labels = set()
        for _, _, o in g.triples((s, RDFS.label, None)):
            try:
                labels.add(o.toPython())
            except Exception:
                labels.add(str(o))
        if labels:
            self.rdfs_label = labels
        else:
            self.rdfs_label = set()

        comments = set()
        for _, _, o in g.triples((s, RDFS.comment, None)):
            try:
                comments.add(o.toPython())
            except Exception:
                comments.add(str(o))
        if comments:
            self.rdfs_comment = comments
        else:
            self.rdfs_comment = set()

    # --- small reusable helpers to reduce duplication ---
    def _make_literal(self, item: Any) -> Literal:
        """Create an rdflib Literal with an appropriate datatype when possible.

        Strings are emitted without explicit xsd datatype; non-strings try to map to XSD via
        _castPythonToXSD; fallback to string representation on failure.
        """
        try:
            if isinstance(item, str):
                return Literal(item)
            dt = _castPythonToXSD(type(item))
            return Literal(item, datatype=dt) if dt else Literal(item)
        except Exception:
            return Literal(str(item))

    def _coerce_scalar(self, v: Any, tp: Any) -> Any:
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
            # unknown target type shape
            return str(v)
        except Exception:
            return v

    def _shape_from_annotation(self, values: List[Any], ann: Any) -> Any:
        """Shape a list of values into the correct container/scalar according to the annotation.

        - If annotation is List/Set/etc., construct that container from values.
        - If Union[T, ...], shape using the first alternative's container when it has one.
        - Otherwise, reduce to single value or keep list when multiple.
        """
        origin = get_origin(ann)
        if origin is not None and origin is not Union:
            try:
                return origin(values)
            except Exception:
                # best effort when origin is not directly callable
                return values
        if origin is Union:
            args = get_args(ann)
            inner = args[0] if args else Any
            inner_origin = get_origin(inner)
            if inner_origin is not None:
                try:
                    return inner_origin(values)
                except Exception:
                    return values
            return values[0] if len(values) == 1 else None
        # no container hint
        return values[0] if len(values) == 1 else (None if not values else values)

    def graph(self, g: Graph = None) -> Graph:
        """
        This method adds all the outgoing triples of the calling object.

        Args:
            g (Graph, optional): The rdflib.Graph object to which the triples should be added

        Returns:
            Graph: The rdflib.Graph object containing the triples added
        """
        if g is None:
            g = Graph()
        g.add((URIRef(self.instance_iri), RDF.type, URIRef(self.rdf_type)))
        computed_map = self._computed_data_property_values() or {}
        for f, prop_iri in self.__class__.__irirefs__.items():
            prop = KnowledgeGraph.property_lookup.get(prop_iri)
            if issubclass(prop, ObjectProperty):
                prop_field = (
                    _to_set(getattr(self, f)) if getattr(self, f) is not None else set()
                )
                for o in prop_field:
                    g.add(
                        (
                            URIRef(self.instance_iri),
                            URIRef(prop.predicate_iri),
                            URIRef(o.instance_iri),
                        )
                    )
            elif issubclass(prop, DatatypeProperty):
                # Determine if this data property is annotated as a tuple (rdf:List)
                # Inspect original annotation (unwrap Annotated) to detect tuple containers
                ann_to_check = None
                try:
                    field_info = self.__class__.model_fields.get(f)
                    if field_info is not None:
                        ann = field_info.annotation
                        origin = get_origin(ann)
                        if origin is Annotated:
                            args = get_args(ann)
                            if args:
                                ann_to_check = args[0]
                        else:
                            ann_to_check = ann
                except Exception:
                    ann_to_check = None

                is_tuple, _tuple_args = (
                    _is_tuple_annotation(ann_to_check)
                    if ann_to_check is not None
                    else (False, None)
                )

                if is_tuple:
                    # Emit a single rdf:List node connected via the predicate
                    val = getattr(self, f)
                    if val is not None:
                        items = list(val) if isinstance(val, (tuple, list)) else [val]
                        head = BNode()
                        g.add(
                            (
                                URIRef(self.instance_iri),
                                URIRef(prop.predicate_iri),
                                head,
                            )
                        )
                        current = head
                        for i, item in enumerate(items):
                            if isinstance(item, str):
                                lit = Literal(item)
                            else:
                                dtype = _castPythonToXSD(type(item))
                                lit = (
                                    Literal(item, datatype=dtype)
                                    if dtype
                                    else Literal(item)
                                )
                            g.add((current, RDF.first, lit))
                            if i < len(items) - 1:
                                nxt = BNode()
                                g.add((current, RDF.rest, nxt))
                                current = nxt
                            else:
                                g.add((current, RDF.rest, RDF.nil))
                    # no computed values for tuple-annotated fields
                else:
                    # Merge explicit values (if any) with computed ones for this field
                    prop_field = (
                        _to_set(getattr(self, f))
                        if getattr(self, f) is not None
                        else set()
                    )
                    if f in computed_map:
                        prop_field = prop_field.union(_to_set(computed_map.get(f)))
                    for o in prop_field:
                        # emit explicit XSD datatypes for non-strings (e.g., numbers, booleans)
                        if isinstance(o, str):
                            lit = Literal(o)
                        else:
                            dtype = _castPythonToXSD(type(o))
                            lit = Literal(o, datatype=dtype) if dtype else Literal(o)
                        g.add(
                            (
                                URIRef(self.instance_iri),
                                URIRef(prop.predicate_iri),
                                lit,
                            )
                        )
        if bool(self.rdfs_comment):
            for comment in self.rdfs_comment:
                g.add((URIRef(self.instance_iri), RDFS.comment, Literal(comment)))
        if bool(self.rdfs_label):
            for label in self.rdfs_label:
                g.add((URIRef(self.instance_iri), RDFS.label, Literal(label)))
        return g

    def triples(self) -> str:
        """
        This method generates the turtle representation for all outgoing triples of the calling object.

        Returns:
            str: The outgoing triples in turtle format
        """
        return self.graph().serialize(format="ttl")

    def _exclude_keys_for_compare_(self, *keys_to_exclude):
        list_keys_to_exclude = (
            list(keys_to_exclude)
            if not isinstance(keys_to_exclude, list)
            else keys_to_exclude
        )
        list_keys_to_exclude.append("instance_iri")
        list_keys_to_exclude.append("rdfs_comment")
        return set(tuple(list_keys_to_exclude))

    def __eq__(self, other: Any) -> bool:
        return self.__hash__() == other.__hash__()

    def __hash__(self):
        # using instance_iri for hash so that iri and object itself are treated the same in set operations
        return self.instance_iri.__hash__()
        # TODO [future] do we want to provide the method to compare if the content of two instances are the same?
        # a use case would be to compare if the chemicals in the two bottles are the same concentration
        # return self._make_hash_sha256_(self.dict(exclude=self._exclude_keys_for_compare_()))

    def _make_hash_sha256_(self, o):
        # adapted from https://stackoverflow.com/a/42151923
        hasher = hashlib.sha256()
        hasher.update(repr(self._make_hashable_(o)).encode())
        return base64.b64encode(hasher.digest()).decode()

    def _make_hashable_(self, o):
        # adapted from https://stackoverflow.com/a/42151923

        if isinstance(o, (tuple, list)):
            # see https://stackoverflow.com/questions/5884066/hashing-a-dictionary/42151923#comment101432942_42151923
            # NOTE here we sort the list as we assume the order of the range for object/data properties should not matter
            return tuple(sorted((self._make_hashable_(e) for e in o)))

        if isinstance(o, dict):
            # TODO [future] below is a shortcut for the implementation, the specific _exclude_keys_for_compare_ of nested classes are not called
            # but for OntoCAPE_SinglePhase this is sufficient for the comparison (as 'instance_iri' and 'namespace_for_init' are excluded by default)
            # to do it properly, we might need recursion that calls all _exclude_keys_for_compare_ while iterate the nested classes
            for key in self._exclude_keys_for_compare_():
                if key in o:
                    o.pop(key)
            return tuple(sorted((k, self._make_hashable_(v)) for k, v in o.items()))

        if isinstance(o, (set, frozenset)):
            return tuple(sorted(self._make_hashable_(e) for e in o))

        return o


class ObjectProperty(GraphBaseProperty):
    """
    Base class for object properties. It inherits the BaseProperty class.

    Attributes:
        rdfs_isDefinedBy: The ontology that defines the property
        predicate_iri: The predicate IRI of the property
    """

    predicate_iri: ClassVar[str] = "http://www.w3.org/2002/07/owl#ObjectProperty"

    @classmethod
    def __init_subclass__(cls, **kwargs):
        """
        This function is called when the subclass of ObjectProperty is created.
        It checks if the `rdfs_isDefinedBy` is set for the subclass.
        It sets the predicate IRI of the object property and registers the class to the ontology.

        Raises:
            AttributeError: The `rdfs_isDefinedBy` is not set for the subclass
        """
        # ensure that the cls already has field rdfs_isDefinedBy
        if cls.rdfs_isDefinedBy is None:
            raise AttributeError(
                f"Did you forget to specify `rdfs_isDefinedBy` for your object property {cls}?"
            )

        # set the predicate_iri
        cls.predicate_iri = _construct_rdf_type(
            cls.rdfs_isDefinedBy.namespace_iri, cls.__name__
        )

        # register the class to the ontology
        cls.rdfs_isDefinedBy._register_object_property(cls)

    @classmethod
    def _export_to_owl(
        cls,
        g: Graph,
        rdfs_domain: set,
        rdfs_range: set,
        constraint_metadata: dict = None,
    ) -> Graph:
        """
        This function exports the triples of the object property to an OWL ontology.
        It calls the super class function with the flag 'is_object_property' set to True.

        Args:
            g (Graph): The rdflib.Graph object to which the triples will be added
            rdfs_domain (set): The set of IRIs that are the domain of the property
            rdfs_range (set): The set of IRIs that are the range of the property
            constraint_metadata (dict): Constraint metadata for the property (not used for object properties)

        Returns:
            Graph: The rdflib.Graph object with the added triples
        """
        return super()._export_to_owl(
            g, rdfs_domain, rdfs_range, constraint_metadata, True
        )

    @classmethod
    def _add_to_graph(cls, g: Graph, s: str, o: Any) -> Graph:
        """
        This function adds the triples to the graph for the object property.
        The triple to be added is in the format of (s, predicate_iri, o).

        Args:
            g (Graph): The rdflib.Graph object to which the property will be added
            s (str): The subject of the property
            o (Any): The object of the property, in this case should be an IRI str or GraphBaseModel

        Returns:
            Graph: The rdflib.Graph object with the added property
        """
        g.add(
            (
                URIRef(s),
                URIRef(cls.predicate_iri),
                URIRef(o.instance_iri if isinstance(o, GraphBaseModel) else o),
            )
        )
        return g

    @classmethod
    def create_from_base(
        cls,
        class_name: str,
        ontology: Type[BaseOntology],
    ) -> Type[ObjectProperty]:
        """
        This method is used to create a new property class from the calling property class.
        The new property class will inherit the min and max cardinality from the calling class if not specified.

        Args:
            class_name (str): The name of the new property class
            ontology (Type[BaseOntology]): The ontology that defines the property

        Returns:
            Type[ObjectProperty]: The new property class
        """
        # NOTE we inherit cardinality from the calling cls if not specified
        return super().create_from_base(class_name, ontology)


class TransitiveProperty(ObjectProperty):
    """
    Base class for transitive object properties. It inherits the ObjectProperty class.

    Attributes:
        rdfs_isDefinedBy: The ontology that defines the property
        predicate_iri: The predicate IRI of the property
    """

    rdfs_isDefinedBy = Owl
    predicate_iri: ClassVar[str] = "http://www.w3.org/2002/07/owl#TransitiveProperty"

    @classmethod
    def obtain_transitive_objects(cls, instance: Union[GraphBaseModel, str]) -> Set:
        """
        This function obtains the transitive objects of the instance for the transitive object property.

        Args:
            instance (Union[GraphBaseModel, str]): The instance for which the transitive objects are to be obtained

        Returns:
            Set: The set that contains the transitive objects
        """
        # check if instance is a string and look it up in the knowledge graph
        if instance.is_shallow():
            # warn if the instance is not found
            # there could be further transitive objects in the remote knowledge graph
            # but they are not looked up here
            warnings.warn(
                f"Transitive objects for object property {cls.predicate_iri} not looked up beyond instance {instance} as it is not found in the Python memory."
            )
            return set()

        # get the transitive objects from the instance using the predicate IRI
        _transitive_objects = instance.get_object_property_by_iri(cls.predicate_iri)
        # initialise the transitive objects set with a deep copy of _transitive_objects, or an empty set if it's None
        transitive_objects = (
            set(copy.deepcopy(_transitive_objects)) if _transitive_objects else set()
        )

        # if there are no transitive objects, return the initialised set (which is an empty set)
        if not _transitive_objects:
            return transitive_objects

        # recursively find and accumulate transitive objects for each object in _transitive_objects
        for o in _transitive_objects:
            transitive_objects = transitive_objects.union(
                cls.obtain_transitive_objects(o)
            )

        return transitive_objects


class DatatypeProperty(GraphBaseProperty):
    """
    Base class for data properties. It inherits the BaseProperty class.

    Attributes:
        rdfs_isDefinedBy: The ontology that defines the property
        predicate_iri: The predicate IRI of the property
    """

    predicate_iri: ClassVar[str] = "http://www.w3.org/2002/07/owl#DatatypeProperty"

    @classmethod
    def __init_subclass__(cls, **kwargs):
        """
        This function is called when the subclass of DatatypeProperty is created.
        It checks if the `rdfs_isDefinedBy` is set for the subclass.
        It sets the predicate IRI of the object property and registers the class to the ontology.

        Raises:
            AttributeError: The `rdfs_isDefinedBy` is not set for the subclass
        """
        # ensure that the cls already has field rdfs_isDefinedBy
        if cls.rdfs_isDefinedBy is None:
            raise AttributeError(
                f"Did you forget to specify `rdfs_isDefinedBy` for your data property {cls}?"
            )

        # set the predicate_iri
        cls.predicate_iri = _construct_rdf_type(
            cls.rdfs_isDefinedBy.namespace_iri,
            cls.__name__[:1].lower() + cls.__name__[1:],
        )

        # register the class to the ontology
        cls.rdfs_isDefinedBy._register_data_property(cls)

    @classmethod
    def _export_to_owl(
        cls,
        g: Graph,
        rdfs_domain: set,
        rdfs_range: set,
        constraint_metadata: dict = None,
    ) -> Graph:
        """
        This function exports the triples of the data property to an OWL ontology.
        It calls the super class function with the flag 'is_object_property' set to False.

        Args:
            g (Graph): The rdflib.Graph object to which the triples will be added
            rdfs_domain (set): The set of IRIs that are the domain of the property
            rdfs_range (set): The set of IRIs that are the range of the property
            constraint_metadata (dict): Constraint metadata for the property

        Returns:
            Graph: The rdflib.Graph object with the added triples
        """
        return super()._export_to_owl(
            g, rdfs_domain, rdfs_range, constraint_metadata, False
        )

    @classmethod
    def _add_to_graph(cls, g: Graph, s: str, o: Any) -> Graph:
        """
        This function adds the triples to the graph for the object property.
        The triple to be added is in the format of (s, predicate_iri, o).

        Args:
            g (Graph): The rdflib.Graph object to which the property will be added
            s (str): The subject of the property
            o (Any): The object of the property, in this case should be a literal value

        Raises:
            TypeError: The type of the object is not supported by rdflib as a data property

        Returns:
            Graph: The rdflib.Graph object with the added property
        """
        try:
            # type non-strings explicitly
            if isinstance(o, str):
                lit = Literal(o)
            else:
                dtype = _castPythonToXSD(type(o))
                lit = Literal(o, datatype=dtype) if dtype else Literal(o)
            g.add((URIRef(s), URIRef(cls.predicate_iri), lit))
        except Exception as e:
            raise TypeError(
                f"Type of {o} {type(o)} is not supported by rdflib as a data property for {cls.predicate_iri}.",
                e,
            )
        return g

    @classmethod
    def create_from_base(
        cls,
        class_name: str,
        ontology: Type[BaseOntology],
    ) -> Type[DatatypeProperty]:
        """
        This method is used to create a new property class from the calling property class.
        The new property class will inherit the min and max cardinality from the calling class if not specified.

        Args:
            class_name (str): The name of the new property class
            ontology (Type[BaseOntology]): The ontology that defines the property

        Returns:
            Type[DatatypeProperty]: The new property class
        """
        # NOTE we inherit cardinality from the calling cls if not specified
        return super().create_from_base(class_name, ontology)
