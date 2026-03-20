from __future__ import annotations

from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ClassVar,
    Dict,
    Iterable,
    List,
    Optional,
    Set,
    Tuple,
    Type,
    TypeVar,
    Union,
    cast,
    get_args,
    get_origin,
)
from typing import Literal as TypingLiteral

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


# Type variables for better type inference
GraphBaseModelT = TypeVar("GraphBaseModelT", bound="GraphBaseModel")
PropertyT = TypeVar("PropertyT", bound="GraphBaseProperty")

import base64
import enum
import hashlib
import logging
import math
import threading
import time
import types
import uuid
import warnings
from datetime import datetime
from urllib.parse import urlsplit
import numpy as np

# Configure logger for OGM module
logger = logging.getLogger(__name__)

from pydantic import (
    BaseModel,
    Field,
    PrivateAttr,
    TypeAdapter,
    create_model,
)
from pydantic.errors import (
    PydanticSchemaGenerationError,
    PydanticUndefinedAnnotation,
    PydanticUserError,
)
from pydantic.json_schema import SkipJsonSchema
from pydantic_core import PydanticUndefined, ValidationError
from rdflib import BNode, Graph, Literal, URIRef
from rdflib.collection import Collection
from rdflib.namespace import DC, Namespace, OWL, RDF, RDFS, XSD
from rdflib.compare import graph_diff
from annotated_types import Ge, Gt, Le, Lt, MaxLen, MinLen

from grafico.akg.ogm.exceptions import (
    FieldProcessingError,
    ShallowObjectError,
    UnsupportedFieldTypeError,
)
from grafico.akg.query import QueryClient
import grafico.akg.ogm.utils as ogm_utils
import grafico.akg.ogm.codecs as ogm_codecs
import grafico.akg.ogm.graph_views as ogm_graph_views
from grafico.akg.ogm.field_spec import FieldCodecKind, ResolvedFieldSpec


_MODEL_READINESS_ERRORS = (
    PydanticSchemaGenerationError,
    PydanticUndefinedAnnotation,
    PydanticUserError,
)

# Field-spec hydration is intentionally tolerant of unresolved refs and
# partially built classes during import-time registration.
_FIELD_SPEC_RECOVERY_ERRORS = (
    FieldProcessingError,
    KeyError,
    PydanticSchemaGenerationError,
    PydanticUndefinedAnnotation,
    PydanticUserError,
    TypeError,
    UnsupportedFieldTypeError,
    ValueError,
)

_BEST_EFFORT_GRAPH_ERRORS = (
    AttributeError,
    KeyError,
    TypeError,
    ValidationError,
    ValueError,
)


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


def _iter_object_property_values(value: Any) -> tuple[Any, ...]:
    if value is None:
        return ()
    if isinstance(value, (set, frozenset)):
        return tuple(value)
    if isinstance(value, (list, tuple)):
        return tuple(value)
    try:
        if not value:
            return ()
    except (TypeError, ValueError):
        # Ambiguous truthiness should still be treated as a singleton here.
        pass
    return (value,)


def _iter_data_property_values(value: Any) -> tuple[Any, ...]:
    """Normalize data-property reconciliation inputs without ndarray special-casing."""
    if value is None:
        return ()
    if isinstance(value, (set, frozenset)):
        return tuple(value)
    if isinstance(value, (list, tuple)):
        return tuple(value)
    try:
        if not value:
            return ()
    except (TypeError, ValueError):
        # Ambiguous truthiness should still reconcile as a singleton here.
        pass
    return (value,)


def _merge_pulled_field_mappings(*mappings: Dict[str, Any]) -> Dict[str, Any]:
    """Keep pulled field values in their codec-decoded shape across pull stages."""
    merged: Dict[str, Any] = {}
    for mapping in mappings:
        if mapping:
            merged.update(mapping)
    return merged


def _constructor_kwargs_from_pulled_fields(
    owner_cls: type["GraphBaseModel"], fetched: Dict[str, Any]
) -> Dict[str, Any]:
    """Only send declared model fields through __init__; computed fields apply later."""
    model_fields = getattr(owner_cls, "model_fields", {}) or {}
    return {
        field_name: value
        for field_name, value in fetched.items()
        if field_name in model_fields
    }


def _field_values_equal(
    left: Any,
    right: Any,
    *,
    spec: Optional[ResolvedFieldSpec] = None,
) -> bool:
    if left is ogm_codecs.MISSING or right is ogm_codecs.MISSING:
        return left is right
    if spec is not None and spec.codec_kind == "ndarray":
        if left is None or right is None:
            return left is right
        try:
            return bool(np.array_equal(left, right))
        except (TypeError, ValueError):
            return False
    return left == right


def _validated_namespace_base(url: str, *, ensure_delimiter: bool = False) -> str:
    candidate = url.strip()
    if urlsplit(candidate).scheme not in {"http", "https"}:
        raise ValueError(
            "Namespace base URL must start with either 'http://' or 'https://'."
        )
    if ensure_delimiter and not candidate.endswith(("/", "#")):
        return f"{candidate}/"
    return candidate


def _namespace_iri_from_base(base_url: str, namespace: str | None) -> str:
    base = _validated_namespace_base(base_url)
    if namespace is None:
        return base
    return str(
        Namespace(_validated_namespace_base(base, ensure_delimiter=True))[namespace]
    )


def _term_namespace(namespace_iri: str) -> Namespace:
    return Namespace(_validated_namespace_base(namespace_iri, ensure_delimiter=True))


def _merge_constraint_metadata(*groups: list[Any]) -> list[Any]:
    merged: list[Any] = []
    for group in groups:
        for item in group:
            if item not in merged:
                merged.append(item)
    return merged


def _unwrap_core_schema(
    schema: dict[str, Any], definitions: dict[str, dict[str, Any]] | None = None
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    definitions = dict(definitions or {})
    current = schema

    while isinstance(current, dict) and current.get("type") == "definitions":
        for definition in current.get("definitions", []):
            if isinstance(definition, dict) and definition.get("ref"):
                definitions[definition["ref"]] = definition
        current = current["schema"]

    while isinstance(current, dict) and current.get("type") == "definition-ref":
        current = definitions[current["schema_ref"]]
        while isinstance(current, dict) and current.get("type") == "definitions":
            for definition in current.get("definitions", []):
                if isinstance(definition, dict) and definition.get("ref"):
                    definitions[definition["ref"]] = definition
            current = current["schema"]

    return current, definitions


def _schema_constraints(schema: dict[str, Any], *, include_length: bool) -> list[Any]:
    constraint_metadata: list[Any] = []
    sources = [schema]

    metadata = schema.get("metadata")
    if isinstance(metadata, dict):
        updates = metadata.get("pydantic_js_updates")
        if isinstance(updates, dict):
            sources.append(updates)

    for source in sources:
        if source.get("gt") is not None:
            constraint_metadata.append(Gt(source["gt"]))
        if source.get("ge") is not None:
            constraint_metadata.append(Ge(source["ge"]))
        if source.get("lt") is not None:
            constraint_metadata.append(Lt(source["lt"]))
        if source.get("le") is not None:
            constraint_metadata.append(Le(source["le"]))
        if include_length and source.get("min_length") is not None:
            constraint_metadata.append(MinLen(source["min_length"]))
        if include_length and source.get("max_length") is not None:
            constraint_metadata.append(MaxLen(source["max_length"]))

    return _merge_constraint_metadata(constraint_metadata)


def _translate_literal_expected(
    field_name: str, expected: list[Any]
) -> tuple[type, Any]:
    if not expected:
        raise UnsupportedFieldTypeError(field_name, expected, "Empty Literal")
    literal_annotation = TypingLiteral.__getitem__(tuple(expected))
    return ogm_utils.process_literal_annotation(literal_annotation, field_name)


def _select_structural_inner_schema(schema: dict[str, Any]) -> dict[str, Any] | None:
    schema_type = schema.get("type")
    if schema_type in {"function-before", "function-after", "function-wrap"}:
        return schema.get("schema")
    if schema_type == "chain":
        steps = schema.get("steps") or []
        return steps[-1] if steps else None
    if schema_type == "json-or-python":
        return schema.get("python_schema") or schema.get("json_schema")
    if schema_type == "lax-or-strict":
        return schema.get("lax_schema") or schema.get("strict_schema")
    return None


def _schema_is_any(
    schema: dict[str, Any], definitions: dict[str, dict[str, Any]]
) -> bool:
    schema, _ = _unwrap_core_schema(schema, definitions)
    return schema.get("type") == "any"


@dataclass(frozen=True)
class _CoreSchemaTranslation:
    python_type: Any
    min_cardinality: int
    max_cardinality: int | float
    constraint_metadata: list[Any]
    is_container_shape: bool


def _default_cardinality(*, is_computed: bool) -> tuple[int, int | float]:
    return (0, 1) if is_computed else (1, 1)


def _translate_core_schema_node(
    *,
    field_name: str,
    runtime_annotation: Any,
    is_ndarray: bool,
    schema: dict[str, Any],
    definitions: dict[str, dict[str, Any]],
    is_computed: bool,
) -> _CoreSchemaTranslation:
    schema, definitions = _unwrap_core_schema(schema, definitions)
    schema_type = schema.get("type")

    if schema_type == "nullable":
        inner_translation = _translate_core_schema_node(
            field_name=field_name,
            runtime_annotation=runtime_annotation,
            is_ndarray=is_ndarray,
            schema=schema["schema"],
            definitions=definitions,
            is_computed=is_computed,
        )
        if is_computed:
            return _CoreSchemaTranslation(
                python_type=inner_translation.python_type,
                min_cardinality=0,
                max_cardinality=1,
                constraint_metadata=inner_translation.constraint_metadata,
                is_container_shape=False,
            )
        if inner_translation.is_container_shape:
            return inner_translation
        return _CoreSchemaTranslation(
            python_type=inner_translation.python_type,
            min_cardinality=0,
            max_cardinality=1,
            constraint_metadata=inner_translation.constraint_metadata,
            is_container_shape=False,
        )

    if schema_type in {"function-before", "function-after", "function-wrap"}:
        inner_translation = _translate_core_schema_node(
            field_name=field_name,
            runtime_annotation=runtime_annotation,
            is_ndarray=is_ndarray,
            schema=schema["schema"],
            definitions=definitions,
            is_computed=is_computed,
        )
        return _CoreSchemaTranslation(
            python_type=inner_translation.python_type,
            min_cardinality=inner_translation.min_cardinality,
            max_cardinality=inner_translation.max_cardinality,
            constraint_metadata=_merge_constraint_metadata(
                _schema_constraints(schema, include_length=True),
                inner_translation.constraint_metadata,
            ),
            is_container_shape=inner_translation.is_container_shape,
        )

    inner = _select_structural_inner_schema(schema)
    if inner is not None:
        return _translate_core_schema_node(
            field_name=field_name,
            runtime_annotation=runtime_annotation,
            is_ndarray=is_ndarray,
            schema=inner,
            definitions=definitions,
            is_computed=is_computed,
        )

    default_min, default_max = _default_cardinality(is_computed=is_computed)

    if schema_type == "function-plain":
        if is_ndarray:
            return _CoreSchemaTranslation(
                python_type=ogm_utils.AKG_NDARRAY_DATATYPE_IRI,
                min_cardinality=default_min,
                max_cardinality=default_max,
                constraint_metadata=[],
                is_container_shape=False,
            )
        raise UnsupportedFieldTypeError(
            field_name, runtime_annotation, f"Unsupported schema type {schema_type}"
        )

    if schema_type in {"int", "str", "float", "bool"}:
        return _CoreSchemaTranslation(
            python_type={
                "int": int,
                "str": str,
                "float": float,
                "bool": bool,
            }[schema_type],
            min_cardinality=default_min,
            max_cardinality=default_max,
            constraint_metadata=_schema_constraints(schema, include_length=True),
            is_container_shape=False,
        )

    if schema_type == "enum":
        return _CoreSchemaTranslation(
            python_type=schema["cls"],
            min_cardinality=default_min,
            max_cardinality=default_max,
            constraint_metadata=[],
            is_container_shape=False,
        )

    if schema_type == "model":
        return _CoreSchemaTranslation(
            python_type=schema["cls"],
            min_cardinality=default_min,
            max_cardinality=default_max,
            constraint_metadata=[],
            is_container_shape=False,
        )

    if schema_type in {"list", "set", "frozenset"}:
        if _schema_is_any(schema["items_schema"], definitions):
            raise FieldProcessingError("Unparameterised container type")
        item_translation = _translate_core_schema_node(
            field_name=field_name,
            runtime_annotation=runtime_annotation,
            is_ndarray=is_ndarray,
            schema=schema["items_schema"],
            definitions=definitions,
            is_computed=False,
        )
        if is_computed:
            min_card, max_card = 0, math.inf
        else:
            min_card = schema.get("min_length", 0)
            max_card = schema.get("max_length", math.inf)
        return _CoreSchemaTranslation(
            python_type=item_translation.python_type,
            min_cardinality=min_card,
            max_cardinality=max_card,
            constraint_metadata=item_translation.constraint_metadata,
            is_container_shape=True,
        )

    if schema_type == "tuple":
        item_schemas = schema.get("items_schema") or []
        if any(
            _schema_is_any(item_schema, definitions) for item_schema in item_schemas
        ):
            raise FieldProcessingError("Unparameterised container type")
        translated_items = [
            _translate_core_schema_node(
                field_name=field_name,
                runtime_annotation=runtime_annotation,
                is_ndarray=is_ndarray,
                schema=item_schema,
                definitions=definitions,
                is_computed=False,
            )
            for item_schema in item_schemas
        ]
        if not translated_items:
            return _CoreSchemaTranslation(
                python_type=tuple,
                min_cardinality=default_min,
                max_cardinality=default_max,
                constraint_metadata=[],
                is_container_shape=True,
            )

        first_translation = translated_items[0]
        for item_translation in translated_items[1:]:
            if item_translation.python_type != first_translation.python_type:
                raise UnsupportedFieldTypeError(
                    field_name,
                    runtime_annotation,
                    "heterogeneous fixed-length tuple not supported; use homogeneous types",
                )
        if is_computed:
            min_card, max_card = 0, 1
        else:
            variadic_index = schema.get("variadic_item_index")
            if variadic_index is not None:
                min_card, max_card = (
                    max(len(item_schemas), variadic_index + 1),
                    math.inf,
                )
            else:
                min_card, max_card = len(item_schemas), len(item_schemas)
        return _CoreSchemaTranslation(
            python_type=first_translation.python_type,
            min_cardinality=min_card,
            max_cardinality=max_card,
            constraint_metadata=first_translation.constraint_metadata,
            is_container_shape=True,
        )

    if schema_type == "union":
        translated_choices = []
        for choice in schema.get("choices", []):
            choice_schema = choice[0] if isinstance(choice, tuple) else choice
            translated_choices.append(
                _translate_core_schema_node(
                    field_name=field_name,
                    runtime_annotation=runtime_annotation,
                    is_ndarray=is_ndarray,
                    schema=choice_schema,
                    definitions=definitions,
                    is_computed=False,
                )
            )
        unique_choice_types: list[Any] = []
        for choice in translated_choices:
            if choice.python_type not in unique_choice_types:
                unique_choice_types.append(choice.python_type)
        python_type = (
            unique_choice_types[0]
            if len(unique_choice_types) == 1
            else Union[tuple(unique_choice_types)]
        )
        return _CoreSchemaTranslation(
            python_type=python_type,
            min_cardinality=default_min,
            max_cardinality=default_max,
            constraint_metadata=_merge_constraint_metadata(
                *[choice.constraint_metadata for choice in translated_choices]
            ),
            is_container_shape=False,
        )

    if schema_type == "literal":
        base_type, enum_constraint = _translate_literal_expected(
            field_name, list(schema.get("expected", []))
        )
        return _CoreSchemaTranslation(
            python_type=base_type,
            min_cardinality=default_min,
            max_cardinality=default_max,
            constraint_metadata=[enum_constraint],
            is_container_shape=False,
        )

    if schema_type == "dict":
        raise UnsupportedFieldTypeError(field_name, runtime_annotation, "dict type")

    if schema_type == "any":
        if runtime_annotation is Any:
            raise UnsupportedFieldTypeError(field_name, runtime_annotation, "Any type")
        raise FieldProcessingError("Unsupported type")

    if schema_type in {"call", "custom-error", "none"}:
        raise FieldProcessingError("Unsupported type")

    raise UnsupportedFieldTypeError(
        field_name, runtime_annotation, f"Unsupported schema type {schema_type}"
    )


def _translate_core_schema_to_field_spec_components(
    *,
    field_name: str,
    runtime_annotation: Any,
    core_schema: dict[str, Any],
    is_computed: bool,
    is_ndarray: bool = False,
) -> tuple[Any, int, int | float, list[Any]]:
    core_schema, definitions = _unwrap_core_schema(core_schema)
    translation = _translate_core_schema_node(
        field_name=field_name,
        runtime_annotation=runtime_annotation,
        is_ndarray=is_ndarray,
        schema=core_schema,
        definitions=definitions,
        is_computed=is_computed,
    )
    python_type = translation.python_type
    min_card = translation.min_cardinality
    max_card = translation.max_cardinality
    constraint_metadata = translation.constraint_metadata
    if min_card > max_card:
        raise FieldProcessingError("Invalid cardinality")
    if is_computed:
        constraint_metadata = []
    return python_type, min_card, max_card, constraint_metadata


def _normalize_tuple_element_type(
    *,
    codec_kind: FieldCodecKind,
    resolved_value_type: Any,
) -> Any | None:
    if codec_kind != "tuple_rdf_list":
        return None
    return resolved_value_type


def _normalize_data_range_datatype_iris(
    *,
    property_kind: TypingLiteral["object", "data"],
    codec_kind: FieldCodecKind,
    resolved_value_type: Any,
) -> tuple[str, ...]:
    if property_kind != "data" or codec_kind == "ndarray":
        return ()

    origin = get_origin(resolved_value_type)
    candidates = (
        tuple(arg for arg in get_args(resolved_value_type) if arg is not type(None))
        if origin in (Union, types.UnionType)
        else (resolved_value_type,)
    )
    datatype_iris: list[str] = []
    for candidate in candidates:
        datatype = ogm_utils.cast_python_to_xsd(candidate)
        if datatype is None:
            continue
        datatype_iri = str(datatype)
        if datatype_iri not in datatype_iris:
            datatype_iris.append(datatype_iri)
    return tuple(datatype_iris)


def _build_field_spec_type_adapter(
    field_name: str, annotation: Any
) -> TypeAdapter[Any]:
    try:
        return TypeAdapter(annotation)
    except PydanticSchemaGenerationError as exc:
        raise FieldProcessingError("Unsupported type") from exc
    except PydanticUserError as exc:
        if "`typing.Self` is invalid in this context" in str(exc):
            raise UnsupportedFieldTypeError(
                field_name, annotation, "Self type"
            ) from exc
        raise


@dataclass
class _IriPullReservation:
    ready: threading.Event
    error: BaseException | None = None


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
    iri_pull_reservations: ClassVar[Dict[str, _IriPullReservation]] = None
    iri_loading_in_progress: ClassVar[Dict[str, GraphBaseModel]] = None
    _registry_lock: ClassVar[Any] = threading.RLock()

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

        iris = [URIRef(iri) if isinstance(iri, str) else iri for iri in iris]

        source_g = cls.graph()
        result_g = Graph()

        # Batched subject/object lookups keep the intent aligned with RDFLib's
        # public graph API instead of manually looping over one node at a time.
        for triple in source_g.triples_choices((iris, None, None)):
            result_g.add(triple)
        for triple in source_g.triples_choices((None, None, iris)):
            result_g.add(triple)
        return result_g

    @classmethod
    def construct_object_lookup(cls) -> Dict[str, GraphBaseModel]:
        """
        This method is used to retrieve all GraphBaseModel (pydantic) objects created in Python memory.

        Returns:
            A dictionary of GraphBaseModel (pydantic) objects with their IRIs as keys
        """
        with cls._registry_lock:
            if cls.class_lookup is None:
                return {}

            lookup_snapshots: List[Dict[str, GraphBaseModel]] = []
            for model_cls in cls.class_lookup.values():
                lookup = model_cls.object_lookup
                if lookup:
                    lookup_snapshots.append(lookup.copy())

        object_lookup: Dict[str, GraphBaseModel] = {}
        for lookup in lookup_snapshots:
            object_lookup.update(lookup)
        return object_lookup

    @classmethod
    def get_object_from_lookup(cls, iri: str) -> Optional[GraphBaseModel]:
        """
        Retrieve a pydantic object by its IRI from the in-memory lookup.

        Args:
            iri (str): IRI of the object to be retrieved

        Returns:
            Optional[GraphBaseModel]: The object if it exists, otherwise None.
        """
        with cls._registry_lock:
            if cls.class_lookup is None:
                return None
            for model_cls in cls.class_lookup.values():
                lookup = model_cls.object_lookup
                if lookup and iri in lookup:
                    return lookup[iri]
        return None

    @classmethod
    def clear_object_lookup(cls):
        """This method is used to clear the object lookup dictionary in Python memory."""
        with cls._registry_lock:
            if cls.class_lookup:
                for model_cls in cls.class_lookup.values():
                    if model_cls.object_lookup is not None:
                        model_cls.object_lookup.clear()

    @classmethod
    def _claim_iri_pull_reservation(cls, iri: str) -> tuple[bool, _IriPullReservation]:
        """
        Claim ownership of a top-level KG pull for one IRI.

        Only the owner should perform the remote fetch. Other callers wait for
        the owner to finish and then reuse the loaded object from the lookup.
        """
        with cls._registry_lock:
            if cls.iri_pull_reservations is None:
                cls.iri_pull_reservations = dict()

            reservation = cls.iri_pull_reservations.get(iri)
            if reservation is None:
                reservation = _IriPullReservation(ready=threading.Event())
                cls.iri_pull_reservations[iri] = reservation
                return True, reservation
            return False, reservation

    @classmethod
    def _finish_iri_pull_reservation(
        cls,
        iri: str,
        reservation: _IriPullReservation,
        error: BaseException | None = None,
    ):
        """
        Publish the completion of an owned top-level KG pull.
        """
        with cls._registry_lock:
            if cls.iri_pull_reservations is None:
                cls.iri_pull_reservations = dict()

            if cls.iri_pull_reservations.get(iri) is reservation:
                reservation.error = error
                cls.iri_pull_reservations.pop(iri, None)
            elif error is not None and reservation.error is None:
                reservation.error = error

            reservation.ready.set()

    @classmethod
    def _wait_for_iri_pull_reservation(
        cls, iri: str, reservation: _IriPullReservation
    ) -> Optional[GraphBaseModel]:
        """
        Wait for the owner of a top-level KG pull to finish and reuse its result.
        """
        reservation.ready.wait()
        if reservation.error is not None:
            raise reservation.error
        return cls.get_object_from_lookup(iri)

    @classmethod
    def _add_iri_to_loading(cls, iri_placeholder: GraphBaseModel):
        """
        This method temporarily stores the IRI of the object that is loading into Python.
        This is to prevent circular graph patterns causing infinite recursion when pulling from the knowledge graph.

        Args:
            iri_placeholder: The object that is being loaded into Python memory
        """
        with cls._registry_lock:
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
        with cls._registry_lock:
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
        with cls._registry_lock:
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
        with cls._registry_lock:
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
        with cls._registry_lock:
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
        with cls._registry_lock:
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
        with cls._registry_lock:
            registered_classes = (
                tuple(cls.class_lookup.values()) if cls.class_lookup else tuple()
            )

        property_domain_range_lookup = {}
        for onto_cls in registered_classes:
            try:
                # Resolve inherited ForwardRefs and hydrate caches before reading
                # mapped field info for OWL domain/range export.
                onto_cls._ensure_model_ready()
            except _MODEL_READINESS_ERRORS as e:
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
                spec = onto_cls.get_field_spec(info["field"])
                tp = spec.resolved_value_type
                min_card = spec.cardinality_min
                max_card = spec.cardinality_max
                constraint_metadata = list(spec.constraint_metadata)
                # store constraint metadata for this property and domain
                if constraint_metadata:
                    property_domain_range_lookup[p_iri]["constraint_metadata"][
                        onto_cls.rdf_type
                    ] = constraint_metadata
                try:
                    # Use the stable spec contract here rather than carrying a
                    # separate analysis object through the field-spec cache.
                    if spec.codec_kind == "ndarray" and not issubclass(
                        info["type"], ObjectProperty
                    ):
                        property_domain_range_lookup[p_iri]["rdfs_range"].add(
                            ogm_utils.AKG_NDARRAY_DATATYPE_IRI
                        )
                        continue

                    if issubclass(info["type"], ObjectProperty):
                        target_classes = spec.object_target_classes
                        if (
                            not target_classes
                            and isinstance(tp, type)
                            and issubclass(tp, GraphBaseModel)
                        ):
                            target_classes = (tp,)
                        for target_cls in target_classes:
                            property_domain_range_lookup[p_iri]["rdfs_range"].add(
                                target_cls.rdf_type
                            )
                    else:
                        for datatype_iri in spec.data_range_datatype_iris:
                            property_domain_range_lookup[p_iri]["rdfs_range"].add(
                                datatype_iri
                            )
                except _FIELD_SPEC_RECOVERY_ERRORS as e:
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
    term_namespace: ClassVar[Namespace] = None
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
        cls.namespace_iri = _namespace_iri_from_base(cls.base_url, cls.namespace)
        cls.term_namespace = _term_namespace(cls.namespace_iri)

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
        with KnowledgeGraph._registry_lock:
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
        with KnowledgeGraph._registry_lock:
            if cls.object_property_lookup is None:
                cls.object_property_lookup = {}

            if (
                prop.predicate_iri in cls.object_property_lookup
                and not cls.is_dev_mode()
            ):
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
        with KnowledgeGraph._registry_lock:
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
        with KnowledgeGraph._registry_lock:
            ontology_classes = (
                tuple(cls.class_lookup.values()) if cls.class_lookup else tuple()
            )
            object_properties = (
                tuple(cls.object_property_lookup.values())
                if cls.object_property_lookup
                else tuple()
            )
            data_properties = (
                tuple(cls.data_property_lookup.values())
                if cls.data_property_lookup
                else tuple()
            )

        # handle all classes
        for clz in ontology_classes:
            g = clz._export_to_owl(g)
        # handle all object and data properties
        property_domain_range_lookup = (
            KnowledgeGraph._construct_property_domain_range_lookup()
        )
        for prop in object_properties:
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
        for prop in data_properties:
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
                model_clz.rdf_type = str(cls.term_namespace[model_clz.__name__])
                # register the class to the ontology
                cls._register_class(model_clz)

            # collect irirefs from all parent classes using MRO
            combined_irirefs = {}
            for base in reversed(model_clz.__mro__):
                if hasattr(base, "__irirefs__") and base.__irirefs__ is not None:
                    combined_irirefs.update(base.__irirefs__)

            # initialise iri mappings in class with inherited values
            model_clz.__irirefs__ = combined_irirefs.copy()

            # Validate declared/computed field names against the current pydantic
            # view before mutating the final iri mapping set.
            try:
                model_clz._ensure_model_ready()
            except _MODEL_READINESS_ERRORS as e:
                logger.warning(
                    f"Failed to rebuild model for class {model_clz.__name__}: {e}. "
                    f"This may cause issues with field introspection."
                )

            # process each field
            for field_name, prop_class in iri_mappings.items():
                # if the mapping is not a subclass of GraphBaseProperty, raise an error
                if not issubclass(prop_class, GraphBaseProperty):
                    raise TypeError(
                        f"Property class {prop_class.__qualname__} <{type(prop_class)}> is not a subclass of GraphBaseProperty."
                    )

                # Accept either declared model fields or pydantic computed fields
                if field_name not in model_clz.model_fields:
                    if field_name not in model_clz.model_computed_fields:
                        raise ValueError(
                            f"Field '{field_name}' not found in model_fields or model_computed_fields of {model_clz.__qualname__}. Existing fields: {list(model_clz.model_fields.keys())}, computed: {model_clz.model_computed_fields.keys()}."
                        )

                # store the mapping iri to clz for later adding cardinality
                model_clz.__irirefs__[field_name] = prop_class.predicate_iri

                # register the domain and range pair to the property class
                # here we are only storing {iri: field_name} in the domain-range mapping
                # the actual domain and range classes will be loaded when exporting to OWL
                prop_class.add_to_rdfs_domain_range_pairs(
                    rdfs_domain=model_clz.rdf_type, range_key=field_name
                )

            # Mapping updates happen after the readiness check above, so mark the
            # class dirty and rebuild lazily on the next spec lookup/export.
            model_clz._invalidate_model_ready()

            return model_clz

        return decorator


class Owl(BaseOntology):
    # This is to enable TransitiveProperty so that it can be registered
    # It is not intended to be used as a standalone ontology
    base_url: ClassVar[str] = OWL_BASE_URL


class GraphBaseProperty(BaseModel):
    """Base class that is inherited by ObjectProperty and DatatypeProperty."""

    rdfs_isDefinedBy: ClassVar[Type[BaseOntology]] = None
    predicate_iri: ClassVar[str] = None
    rdfs_comment_clz: ClassVar[Set[str]] = None
    rdfs_label_clz: ClassVar[Set[str]] = None
    rdfs_domain_range_pairs: ClassVar[Dict[str, Set[str]]] = None

    @classmethod
    def __init_subclass__(cls, **kwargs):
        # Property classes now rely on the ordinary Pydantic subclass hook.
        # Concrete property types own predicate IRI derivation and registration.
        super().__init_subclass__(**kwargs)

    @classmethod
    def add_to_rdfs_domain_range_pairs(cls, rdfs_domain: str, range_key: str):
        """Add a domain-range mapping."""
        if cls.rdfs_domain_range_pairs is None:
            cls.rdfs_domain_range_pairs = {}
        if rdfs_domain not in cls.rdfs_domain_range_pairs:
            cls.rdfs_domain_range_pairs[rdfs_domain] = set()
        cls.rdfs_domain_range_pairs[rdfs_domain].add(range_key)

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
            warnings.warn(
                f"Warning: property {cls} has no domain to be added, i.e. it is not used by any classes!"
            )
        else:
            # sorted and unionized deterministically
            domain_nodes = sorted((URIRef(d) for d in rdfs_domain), key=str)
            domain_node = (
                domain_nodes[0]
                if len(domain_nodes) == 1
                else ogm_utils.build_owl_union_node(g, domain_nodes, is_datatype=False)
            )
            g.add((URIRef(property_iri), RDFS.domain, domain_node))

        # add range
        if len(rdfs_range) == 0:
            warnings.warn(
                f"Warning: property {cls} has no range to be added, i.e. it is not used by any classes!"
            )
        elif len(rdfs_range) == 1:
            # single range value
            r = next(iter(rdfs_range))
            # default to the plain range IRI; override if enum/restriction applies
            range_node = URIRef(r)
            if not is_object_property and constraint_metadata:
                domain_constraints = [
                    constraint_metadata.get(domain, []) for domain in rdfs_domain
                ]
                if any(domain_constraints):
                    all_constraints = []
                    enum_values = []
                    for domain in rdfs_domain:
                        for c in constraint_metadata.get(domain, []):
                            if isinstance(c, ogm_utils.EnumConstraint):
                                enum_values.extend(list(c.values))
                            else:
                                all_constraints.append(c)
                    if enum_values:
                        range_node = ogm_utils.create_owl_data_one_of(g, enum_values)
                    elif all_constraints:
                        range_node = ogm_utils.create_owl_datatype_restriction(
                            g, URIRef(r), all_constraints
                        )
            g.add((URIRef(property_iri), RDFS.range, range_node))
        else:
            range_nodes = sorted((URIRef(r) for r in rdfs_range), key=str)
            range_node = ogm_utils.build_owl_union_node(
                g, range_nodes, is_datatype=True
            )
            g.add((URIRef(property_iri), RDFS.range, range_node))
        return g


class GraphBaseModel(BaseModel):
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
        __field_spec_cache__: ClassVar[Optional[Dict[str, ResolvedFieldSpec]]]
        _model_ready: ClassVar[bool]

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
    __field_spec_cache__: ClassVar[Dict[str, ResolvedFieldSpec]] = None
    _model_ready: ClassVar[bool] = False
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
            # Not a method, continue to field check
            logger.debug(f"Attribute '{name}' is not a method or doesn't exist")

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
            logger.debug(
                f"State check skipped for attribute '{name}' "
                f"(_state not yet initialized, likely during object construction)"
            )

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
            cls.rdf_type = str(cls.rdfs_isDefinedBy.term_namespace[cls.__name__])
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

        # Use __dict__ so we only initialize caches owned by this concrete
        # class, not an inherited alias from a parent model.
        if (
            "__field_spec_cache__" not in cls.__dict__
            or cls.__field_spec_cache__ is None
        ):
            cls.__field_spec_cache__ = {}
        cls._model_ready = False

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

        # Each subclass owns its own readiness and cache state. Parent/child
        # classes must not share these dicts because field overrides and merged
        # iri mappings diverge per subclass.
        cls.__field_spec_cache__ = {}
        cls._model_ready = False

    @classmethod
    def _invalidate_model_ready(cls) -> None:
        # Specs depend on both pydantic field resolution and the final __irirefs__
        # mapping set, so invalidation must clear both caches together.
        cls._model_ready = False
        cls.__field_spec_cache__ = {}

    @classmethod
    def _ensure_model_ready(cls) -> None:
        if cls._model_ready:
            return
        # This is the single rebuild boundary for OGM internals. force=True is
        # still required to accommodate inherited ForwardRefs before either
        # cache is hydrated. See https://github.com/pydantic/pydantic/issues/12075.
        cls.model_rebuild(force=True)
        cls._hydrate_field_spec_cache()
        cls._model_ready = True

    @classmethod
    def _init_instance_iri(cls) -> str:
        return f"{cls.rdf_type}_{uuid.uuid4()}"

    @classmethod
    def _hydrate_field_spec_cache(cls):
        """
        Hydrate the canonical field-spec cache.

        Iterate mapped fields only so declared fields and computed fields share
        one resolution path keyed by the final iri mapping set.
        """
        cls.__field_spec_cache__ = {}

        fields_to_process = dict(getattr(cls, "__irirefs__", {}) or {})
        if not fields_to_process:
            return

        for field_name in fields_to_process:
            try:
                spec = cls._build_field_spec(field_name)
            except _FIELD_SPEC_RECOVERY_ERRORS as e:
                # Keep class creation/export tolerant of temporarily unresolved
                # forward refs or decorator ordering; a later readiness rebuild
                # will regenerate the full cache from scratch.
                logger.debug(
                    f"Failed to build field spec for '{field_name}' in class '{cls.__name__}': {e}. "
                    f"Field-spec cache will be incomplete for this field."
                )
                continue

            cls.__field_spec_cache__[field_name] = spec

    @classmethod
    def _build_field_spec(cls, field_name: str) -> ResolvedFieldSpec:
        if not cls.__irirefs__ or field_name not in cls.__irirefs__:
            raise KeyError(
                f"Field '{field_name}' not found in __irirefs__ for class {cls.__name__}"
            )

        model_fields = getattr(cls, "model_fields", {}) or {}
        computed_fields = getattr(cls, "model_computed_fields", {}) or {}

        if field_name not in model_fields and field_name not in computed_fields:
            raise KeyError(
                f"Field '{field_name}' not found in model_fields or model_computed_fields for class {cls.__name__}"
            )

        prop_iri = cls.__irirefs__[field_name]
        prop_cls = (
            KnowledgeGraph.property_lookup.get(prop_iri)
            if prop_iri and KnowledgeGraph.property_lookup
            else None
        )

        is_computed = field_name in computed_fields and field_name not in model_fields

        property_kind: TypingLiteral["object", "data"] = (
            "object"
            if prop_cls is not None and issubclass(prop_cls, ObjectProperty)
            else "data"
        )

        if is_computed:
            computed_info = computed_fields[field_name]
            declared_annotation = computed_info.return_type
            runtime_annotation = computed_info.return_type
        else:
            field_info = model_fields[field_name]
            declared_annotation = field_info.annotation
            # FieldInfo.annotation drops Annotated/Field metadata such as
            # gt/min_length constraints. rebuild_annotation() preserves the
            # full annotation so spec.type_adapter can validate with those
            # constraints on the apply/export paths.
            runtime_annotation = field_info.rebuild_annotation()
        adapter_target = (
            runtime_annotation
            if runtime_annotation is not None
            and runtime_annotation is not PydanticUndefined
            else declared_annotation
        )
        analysis = ogm_utils.analyze_annotation(adapter_target)
        # Use the same TypeAdapter-backed core schema that Pydantic itself
        # validates against instead of reimplementing typing unpack logic here.
        type_adapter = _build_field_spec_type_adapter(field_name, adapter_target)
        translated_value_type, min_card, max_card, constraint_metadata = (
            _translate_core_schema_to_field_spec_components(
                field_name=field_name,
                runtime_annotation=adapter_target,
                core_schema=type_adapter.core_schema,
                is_computed=is_computed,
                is_ndarray=analysis.is_ndarray,
            )
        )
        python_type = translated_value_type
        if is_computed:
            python_type = adapter_target
        if property_kind == "object" and analysis.object_target_types:
            # Object-property callers expect the spec to expose a concrete
            # target model type, not the outer container wrapper.
            python_type = analysis.object_target_types[0]

        if property_kind == "object":
            codec_kind: FieldCodecKind = "object"
        elif analysis.is_ndarray:
            codec_kind = "ndarray"
        elif analysis.container_origin is tuple:
            codec_kind = "tuple_rdf_list"
        else:
            codec_kind = "literal"

        tuple_element_type = _normalize_tuple_element_type(
            codec_kind=codec_kind,
            resolved_value_type=translated_value_type,
        )
        data_range_datatype_iris = _normalize_data_range_datatype_iris(
            property_kind=property_kind,
            codec_kind=codec_kind,
            resolved_value_type=translated_value_type,
        )

        return ResolvedFieldSpec(
            field_name=field_name,
            property_iri=prop_iri,
            property_kind=property_kind,
            property_cls=prop_cls,
            object_target_classes=tuple(analysis.object_target_types),
            ndarray_validation_targets=tuple(analysis.ndarray_validation_targets),
            is_computed=is_computed,
            is_optional=bool(analysis.is_optional),
            container_origin=analysis.container_origin,
            tuple_element_type=tuple_element_type,
            resolved_value_type=python_type,
            cardinality_min=min_card,
            cardinality_max=max_card,
            constraint_metadata=tuple(constraint_metadata),
            data_range_datatype_iris=data_range_datatype_iris,
            codec_kind=codec_kind,
            type_adapter=type_adapter,
        )

    @classmethod
    def get_field_spec(cls, field_name: str) -> ResolvedFieldSpec:
        cls._ensure_model_ready()
        if field_name in cls.__field_spec_cache__:
            return cls.__field_spec_cache__[field_name]
        if field_name in (cls.__irirefs__ or {}):
            raise KeyError(
                f"Field '{field_name}' not found in model_fields or model_computed_fields for class {cls.__name__}"
            )
        raise KeyError(
            f"Field '{field_name}' not found in __irirefs__ for class {cls.__name__}"
        )

    @classmethod
    def get_field_specs(cls) -> Dict[str, ResolvedFieldSpec]:
        cls._ensure_model_ready()
        return dict(cls.__field_spec_cache__)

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

        with KnowledgeGraph._registry_lock:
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
        except (TypeError, ValidationError) as e:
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
            # Attempt to remove the marker flag. It's possible a nested repr
            # call already removed the attribute (race during recursive repr),
            # so ignore AttributeError if it's missing.
            try:
                object.__delattr__(self, "_in_repr")
            except AttributeError:
                # already removed by nested/recursive repr - nothing to do
                pass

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
        with KnowledgeGraph._registry_lock:
            if self.__class__.object_lookup is None:
                self.__class__.object_lookup = {}

            # check if any object with the same IRI exists across all classes (for view switching warning)
            existing_obj_global = KnowledgeGraph.get_object_from_lookup(
                self.instance_iri
            )
            existing_obj_local = self.__class__.object_lookup.get(self.instance_iri)

            if existing_obj_local is None:
                # no existing object in this class's lookup
                if existing_obj_global is not None and type(
                    existing_obj_global
                ) != type(self):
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
        with KnowledgeGraph._registry_lock:
            if cls.object_lookup and instance_iri in cls.object_lookup:
                existing_obj = cls.object_lookup[instance_iri]
                return existing_obj

            # create new shallow object using model_construct to bypass validation
            obj = cls.model_construct(
                instance_iri=instance_iri, _shallow_construct=True
            )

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
        with KnowledgeGraph._registry_lock:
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
        with KnowledgeGraph._registry_lock:
            object_iris = (
                tuple(cls.object_lookup.keys()) if cls.object_lookup else tuple()
            )
            objects = (
                tuple(cls.object_lookup.values()) if cls.object_lookup else tuple()
            )

        cls.pull_from_kg(
            object_iris,
            query_client,
            recursive_depth,
            force_overwrite_local,
        )
        for obj in objects:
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
        with KnowledgeGraph._registry_lock:
            if cls.object_lookup is not None:
                cls.object_lookup.clear()

    @classmethod
    def _resolve_target_class(
        cls,
        iri: str,
        props: Dict[str, Set[Any]],
        *,
        allowed_roots: Optional[Iterable[Type[GraphBaseModel]]] = None,
    ) -> Type[GraphBaseModel]:
        target_clz_rdf_types = set(props.get(RDF.type.toPython(), []))
        if not target_clz_rdf_types:
            raise ValueError(
                f"The instance {iri} has no rdf:type, retrieved outgoing links and attributes: {props}."
            )

        allowed_root_classes = tuple(allowed_roots) if allowed_roots else (cls,)
        allowed_classes_by_rdf_type: Dict[str, Type[GraphBaseModel]] = {}
        for root_cls in allowed_root_classes:
            root_cls._ensure_model_ready()
            allowed_classes_by_rdf_type[root_cls.rdf_type] = root_cls
            allowed_classes_by_rdf_type.update(root_cls.construct_subclass_dictionary())

        intersection = target_clz_rdf_types & set(allowed_classes_by_rdf_type)
        if not intersection:
            if allowed_roots:
                raise ValueError(
                    f"""The instance {iri} is of type {target_clz_rdf_types},
                    it doesn't match the allowed root classes {[root.__name__ for root in allowed_root_classes]}
                    nor any of their subclasses ({allowed_classes_by_rdf_type}),
                    therefore it cannot be instantiated."""
                )
            raise ValueError(
                f"""The instance {iri} is of type {target_clz_rdf_types},
                    it doesn't match the rdf:type of class {cls.__name__} <{cls.rdf_type}>,
                    nor any of its subclasses ({cls.construct_subclass_dictionary()}),
                    therefore it cannot be instantiated."""
            )

        if len(intersection) == 1:
            target_clz_rdf_type = next(iter(intersection))
        else:
            parent_classes = set()
            for candidate in intersection:
                if candidate in parent_classes:
                    continue
                for other in intersection:
                    if other != candidate and issubclass(
                        allowed_classes_by_rdf_type[candidate],
                        allowed_classes_by_rdf_type[other],
                    ):
                        parent_classes.add(other)
            deepest_subclasses = intersection - parent_classes
            if len(deepest_subclasses) > 1:
                if allowed_roots:
                    raise ValueError(
                        f"""The instance {iri} is of type {target_clz_rdf_types}.
                            Amongst the allowed root classes {[root.__name__ for root in allowed_root_classes]}
                            and their subclasses: {allowed_classes_by_rdf_type},
                            there exist classes that are not in the same branch of the inheritance tree,
                            including {deepest_subclasses},
                            therefore it cannot be instantiated."""
                    )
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
            target_clz_rdf_type = next(iter(deepest_subclasses))

        target_clz = allowed_classes_by_rdf_type[target_clz_rdf_type]
        # Pull may switch to a subclass view; resolve its forward refs/spec
        # cache before decoding mapped fields.
        target_clz._ensure_model_ready()
        return target_clz

    @classmethod
    def _resolve_object_property_target_class(
        cls,
        spec: ResolvedFieldSpec,
        iri: str,
        *,
        props: Optional[Dict[str, Set[Any]]] = None,
        graph: Optional[Graph] = None,
    ) -> Type[GraphBaseModel] | None:
        allowed_roots = spec.object_target_classes
        existing_obj = KnowledgeGraph.get_object_from_lookup(iri)
        if isinstance(existing_obj, GraphBaseModel):
            existing_cls = type(existing_obj)
            if not allowed_roots or any(
                issubclass(existing_cls, root) for root in allowed_roots
            ):
                return existing_cls

        if props is None and graph is not None:
            graph_types = {
                str(obj)
                for obj in graph.objects(URIRef(iri), RDF.type)
                if isinstance(obj, URIRef)
            }
            if graph_types:
                props = {RDF.type.toPython(): graph_types}

        if not allowed_roots:
            return spec.object_target_cls

        if len(allowed_roots) == 1 and props is None:
            target_clz = allowed_roots[0]
            target_clz._ensure_model_ready()
            return target_clz

        if props is None:
            return None

        return cls._resolve_target_class(
            iri,
            props,
            allowed_roots=allowed_roots,
        )

    @classmethod
    def _pull_object_properties(
        cls,
        target_clz: Type[GraphBaseModel],
        props: Dict[str, Set[Any]],
        query_client: QueryClient,
        recursive_depth: int,
        force_overwrite_local: bool,
        flag_pull: bool,
        prefetched_target_props: Dict[str, Dict[str, Set[Any]]] | None = None,
    ) -> Dict[str, Any]:
        object_properties_dict: Dict[str, Any] = {}
        for op_iri, op_dct in target_clz.get_object_properties().items():
            if op_iri not in props:
                continue

            field_name = op_dct["field"]
            spec = target_clz.get_field_spec(field_name)
            target_iris = set(props[op_iri])
            if not target_iris:
                continue

            if flag_pull:
                # Nested pull_from_kg calls still terminate through
                # KnowledgeGraph.iri_loading_in_progress; extracting this helper
                # must not change the old recursion guard behaviour.
                if len(spec.object_target_classes) <= 1:
                    c_tp = spec.object_target_cls
                    if c_tp is None:
                        continue
                    pulled_values = c_tp.pull_from_kg(
                        target_iris,
                        query_client,
                        recursive_depth,
                        force_overwrite_local,
                    )
                else:
                    target_groups: Dict[Type[GraphBaseModel], Set[str]] = {}
                    for obj_iri in target_iris:
                        resolved_cls = target_clz._resolve_object_property_target_class(
                            spec,
                            obj_iri,
                            props=(prefetched_target_props or {}).get(obj_iri),
                        )
                        if resolved_cls is None:
                            continue
                        target_groups.setdefault(resolved_cls, set()).add(obj_iri)

                    pulled_values = []
                    for resolved_cls, grouped_iris in target_groups.items():
                        pulled_values.extend(
                            resolved_cls.pull_from_kg(
                                grouped_iris,
                                query_client,
                                recursive_depth,
                                force_overwrite_local,
                            )
                        )
            else:
                # When recursion is disabled we preserve the old shaping semantics:
                # reuse the cached object when available, otherwise keep a shallow
                # placeholder so the relation is still materialized locally.
                pulled_values = []
                for obj_iri in target_iris:
                    existing_obj = KnowledgeGraph.get_object_from_lookup(obj_iri)
                    if existing_obj is not None:
                        pulled_values.append(existing_obj)
                        continue

                    resolved_cls = target_clz._resolve_object_property_target_class(
                        spec,
                        obj_iri,
                        props=(prefetched_target_props or {}).get(obj_iri),
                    )
                    if resolved_cls is not None:
                        pulled_values.append(
                            resolved_cls.shallow_construct(instance_iri=obj_iri)
                        )
                    else:
                        pulled_values.append(obj_iri)

            # Stage 3.3 boundary: pull-time object-property shaping now goes
            # through the same spec -> codec -> TypeAdapter path as apply-time
            # reconciliation, removing the last main-path dependency on the
            # legacy public shape helpers.
            codec = ogm_codecs.select_field_codec(spec)
            decoded_values = codec.decode_pulled_values(
                spec,
                pulled_values,
                owner_cls=target_clz,
                field_name=field_name,
            )
            object_properties_dict[field_name] = (
                target_clz._shape_object_property_value(
                    spec,
                    decoded_values,
                )
            )

        return object_properties_dict

    @classmethod
    def _pull_data_properties(
        cls,
        target_clz: Type[GraphBaseModel],
        iri: str,
        props: Dict[str, Set[Any]],
        query_client: QueryClient,
    ) -> Dict[str, Any]:
        data_properties_dict: Dict[str, Any] = {}
        for dp_iri, dp_dct in target_clz.get_data_properties().items():
            if dp_iri not in props:
                continue

            field_name = dp_dct["field"]
            # Stage 2.2 boundary: every pulled data property now goes through the
            # same ResolvedFieldSpec + codec selection path used elsewhere, so
            # pull-time tuple/ndarray/literal semantics stay centralized.
            spec = target_clz.get_field_spec(field_name)
            codec = ogm_codecs.select_field_codec(spec)
            data_properties_dict[field_name] = codec.decode_pulled_values(
                spec,
                props[dp_iri],
                owner_cls=target_clz,
                subject_iri=iri,
                predicate_iri=dp_iri,
                query_client=query_client,
            )

        return data_properties_dict

    @classmethod
    def _pull_rdfs_properties(
        cls,
        props: Dict[str, Set[Any]],
    ) -> Dict[str, Any]:
        rdfs_properties_dict: Dict[str, Any] = {}
        if RDFS.label.toPython() in props:
            rdfs_properties_dict["rdfs_label"] = set(list(props[RDFS.label.toPython()]))
        if RDFS.comment.toPython() in props:
            rdfs_properties_dict["rdfs_comment"] = set(
                list(props[RDFS.comment.toPython()])
            )
        return rdfs_properties_dict

    @classmethod
    def _instantiate_or_update(
        cls,
        target_clz: Type[GraphBaseModelT],
        iri: str,
        existing_inst: Optional[GraphBaseModel],
        props: Dict[str, Set[Any]],
        object_properties_dict: Dict[str, Any],
        data_properties_dict: Dict[str, Any],
        rdfs_properties_dict: Dict[str, Any],
        query_client: QueryClient,
        recursive_depth: int,
        force_overwrite_local: bool,
        flag_pull: bool,
    ) -> GraphBaseModelT:
        ops = target_clz.get_object_properties()
        fetched = _merge_pulled_field_mappings(
            object_properties_dict,
            data_properties_dict,
            rdfs_properties_dict,
        )

        # existing_inst must be captured before _add_iri_to_loading() registers a
        # shallow placeholder. Otherwise lookup would hand us the placeholder and
        # this branch would try to reconcile a ShallowObjectError sentinel as if
        # it were the real cached object.
        if existing_inst is not None and type(existing_inst) is target_clz:
            inst = existing_inst
            for op_iri, op_dct in ops.items():
                if not flag_pull:
                    continue
                spec = target_clz.get_field_spec(op_dct["field"])
                c_tp = spec.object_target_cls or GraphBaseModel
                existing_values = getattr(inst, op_dct["field"])
                existing_values = set(_iter_object_property_values(existing_values))
                missing_iris = set([obj.instance_iri for obj in existing_values]) - set(
                    props.get(op_iri, [])
                )
                if not missing_iris:
                    continue
                # Also pull objects that are only connected in local Python state
                # but are absent from the remote edge set. That keeps related
                # objects' caches accurate after the parent object is refreshed.
                c_tp.pull_from_kg(
                    missing_iris,
                    query_client,
                    recursive_depth,
                    force_overwrite_local,
                )
            inst._update_according_to_fetch(fetched, flag_pull, force_overwrite_local)
            inst._state = ObjectState.LOADED
            inst._exist_in_kg = True
            return cast(GraphBaseModelT, inst)

        inst = target_clz(
            instance_iri=iri,
            **_constructor_kwargs_from_pulled_fields(target_clz, fetched),
        )
        fetched_graph = ogm_graph_views.build_subject_graph_from_mapping(
            fetched,
            iri,
            target_clz.get_field_specs(),
            target_clz.rdf_type,
        )
        # A new object has no remote baseline yet, so the first pull should
        # apply fetched graph values directly instead of reconciling against
        # constructor defaults or computed accessors.
        inst._apply_subject_graph_to_local(fetched_graph, flag_pull)
        inst._create_cache()
        inst._state = ObjectState.LOADED
        inst._exist_in_kg = True
        return inst

    @classmethod
    def pull_from_kg(
        cls: type[GraphBaseModelT],
        iris: Union[str, Iterable[str]],
        query_client: QueryClient,
        recursive_depth: int = 0,
        force_overwrite_local: bool = False,
    ) -> List[GraphBaseModelT]:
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
        instance_lst: List[GraphBaseModelT] = []
        owned_iris: Set[str] = set()
        owned_reservations: Dict[str, _IriPullReservation] = {}
        waited_reservations: Dict[str, _IriPullReservation] = {}

        # Coordinate top-level same-IRI pulls before the remote fetch starts.
        # Typed shallow placeholders are still published later, after the
        # concrete target class is known, so recursive cycle termination keeps
        # its old behaviour.
        for i in iris:
            if KnowledgeGraph._is_iri_been_loading(i):
                # Recursive callers should still see the typed shallow
                # placeholder instead of waiting on the top-level reservation.
                instance_lst.append(
                    cast(GraphBaseModelT, KnowledgeGraph.iri_loading_in_progress[i])
                )
                continue

            owns_reservation, reservation = KnowledgeGraph._claim_iri_pull_reservation(
                i
            )
            if owns_reservation:
                owned_iris.add(i)
                owned_reservations[i] = reservation
            else:
                waited_reservations[i] = reservation
        iris = owned_iris

        if not iris:
            for iri, reservation in waited_reservations.items():
                loaded_inst = KnowledgeGraph._wait_for_iri_pull_reservation(
                    iri, reservation
                )
                if loaded_inst is None:
                    continue
                instance_lst.append(cast(GraphBaseModelT, loaded_inst))
            return instance_lst

        # behaviour of recursive_depth: 0 means no recursion, -1 means infinite recursion, n means n-level recursion
        flag_pull = abs(recursive_depth) > 0
        recursive_depth = (
            max(recursive_depth - 1, 0)
            if recursive_depth > -1
            else max(recursive_depth - 1, -1)
        )
        pending_owned_reservations = dict(owned_reservations)

        def finish_owned_iri(iri: str, error: BaseException | None = None):
            reservation = pending_owned_reservations.pop(iri, None)
            if reservation is not None:
                KnowledgeGraph._finish_iri_pull_reservation(iri, reservation, error)

        try:
            # TODO what do we do with undefined properties in python class? - write a warning message or we can add them to extra_fields https://docs.pydantic.dev/latest/concepts/models/#extra-fields
            # return format: {iri: {predicate: {object}}}
            node_dct = query_client.get_outgoing_and_attributes(iris)
            resolved_target_classes: Dict[str, Type[GraphBaseModel]] = {}
            union_target_iris: Set[str] = set()

            for iri, props in node_dct.items():
                target_clz = cls._resolve_target_class(iri, props)
                resolved_target_classes[iri] = target_clz
                for op_iri, op_dct in target_clz.get_object_properties().items():
                    spec = target_clz.get_field_spec(op_dct["field"])
                    if len(spec.object_target_classes) > 1:
                        union_target_iris.update(set(props.get(op_iri, ())))

            prefetched_target_props: Dict[str, Dict[str, Set[Any]]] = dict(node_dct)
            missing_union_target_iris = union_target_iris - set(node_dct)
            if missing_union_target_iris:
                prefetched_target_props.update(
                    query_client.get_outgoing_and_attributes(missing_union_target_iris)
                )

            for iri in iris - set(node_dct):
                finish_owned_iri(iri)

            for iri, props in node_dct.items():
                target_clz = resolved_target_classes[iri]
                # Capture any real cached object before registering the loading
                # placeholder for this IRI; after registration the lookup returns the
                # placeholder instead of the fully-fledged instance.
                existing_inst = KnowledgeGraph.get_object_from_lookup(iri)
                KnowledgeGraph._add_iri_to_loading(
                    target_clz.shallow_construct(instance_iri=iri)
                )

                try:
                    object_properties_dict = cls._pull_object_properties(
                        target_clz,
                        props,
                        query_client,
                        recursive_depth,
                        force_overwrite_local,
                        flag_pull,
                        prefetched_target_props,
                    )
                    data_properties_dict = cls._pull_data_properties(
                        target_clz,
                        iri,
                        props,
                        query_client,
                    )
                    rdfs_properties_dict = cls._pull_rdfs_properties(props)
                    inst = cls._instantiate_or_update(
                        target_clz,
                        iri,
                        existing_inst,
                        props,
                        object_properties_dict,
                        data_properties_dict,
                        rdfs_properties_dict,
                        query_client,
                        recursive_depth,
                        force_overwrite_local,
                        flag_pull,
                    )
                    instance_lst.append(cast(GraphBaseModelT, inst))
                finally:
                    KnowledgeGraph._remove_iri_from_loading(iri)
                finish_owned_iri(iri)
        except BaseException as exc:
            for iri in tuple(pending_owned_reservations):
                finish_owned_iri(iri, exc)
            raise

        for iri, reservation in waited_reservations.items():
            loaded_inst = KnowledgeGraph._wait_for_iri_pull_reservation(
                iri, reservation
            )
            if loaded_inst is None:
                continue
            instance_lst.append(cast(GraphBaseModelT, loaded_inst))
        return instance_lst

    @classmethod
    def pull_all_instances_from_kg(
        cls: type[GraphBaseModelT],
        query_client: QueryClient,
        recursive_depth: int = 0,
        force_overwrite_local: bool = False,
    ) -> List[GraphBaseModelT]:
        """
        This function pulls all instances of the calling class from the knowledge graph (triplestore).
        It calls the pull_from_kg function with the IRIs of all instances of the calling class.
        By default, it pulls the instances with no recursion.

        Args:
            query_client (QueryClient): The SPARQL client that is used to pull the data from the KG
            recursive_depth (int): The depth of the recursion, 0 means no recursion, -1 means infinite recursion, n means n-level recursion
            force_overwrite_local (bool): Whether to force overwrite the local values with the remote values

        Returns:
            List[GraphBaseModelT]: A list of objects that are pulled from the KG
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
        for field_name, spec in cls.get_field_specs().items():
            prop_clz = spec.property_cls
            if (
                spec.property_kind == "object"
                and prop_clz is not None
                and issubclass(prop_clz, ObjectProperty)
            ):
                dct_op[spec.property_iri] = {"field": field_name, "type": prop_clz}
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
        for field_name, spec in cls.get_field_specs().items():
            prop_clz = spec.property_cls
            if (
                spec.property_kind == "data"
                and prop_clz is not None
                and issubclass(prop_clz, DatatypeProperty)
            ):
                dct_dp[spec.property_iri] = {"field": field_name, "type": prop_clz}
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
        # Export consumes resolved field specs, so go through the single
        # readiness boundary before inspecting annotations.
        try:
            cls._ensure_model_ready()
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
            spec = cls.get_field_spec(prop_dct["field"])
            tp = spec.resolved_value_type
            min_car = spec.cardinality_min
            max_car = spec.cardinality_max
            constraint_metadata = list(spec.constraint_metadata)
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
                    # Object property: qualify onClass with the object range class
                    g.add((restriction, OWL.onClass, URIRef(tp.rdf_type)))
                else:
                    # Datatype property: qualify onDataRange with the field-spec
                    # datatypes computed during the one-time build step.
                    dtype_node = None
                    dtype_uris = [
                        URIRef(datatype_iri)
                        for datatype_iri in spec.data_range_datatype_iris
                    ]
                    if len(dtype_uris) == 1:
                        dtype_node = dtype_uris[0]
                    elif len(dtype_uris) > 1:
                        bn = BNode()
                        bn_union = BNode()
                        # data range union
                        g.add((bn, RDF.type, RDFS.Datatype))
                        g.add((bn, OWL.unionOf, bn_union))
                        Collection(g, bn_union, dtype_uris)
                        dtype_node = bn

                    if dtype_node is not None:
                        # Backward-compat: tests expect owl:onClass for single XSD datatype
                        if isinstance(dtype_node, URIRef):
                            g.add((restriction, OWL.onClass, dtype_node))
                        else:
                            # Union data range via owl:onDataRange
                            g.add((restriction, OWL.onDataRange, dtype_node))
                    else:
                        # As a safety net, skip adding onDataRange when no valid datatype could be determined
                        # to avoid invalid URIRefs; the restriction will still carry cardinality and onProperty
                        pass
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
        # Forward refs and inherited overrides must be resolved before comparing
        # this class's field types against parent declarations.
        try:
            cls._ensure_model_ready()
        except _MODEL_READINESS_ERRORS as e:
            logger.warning(
                f"Failed to rebuild model for class {cls.__name__}: {e}.\n\nFor further information visit https://errors.pydantic.dev/2.11/u/undefined-annotation. This may cause issues with field introspection."
            )

        if not cls.__irirefs__:
            return g

        cls_iri = cls.rdf_type

        for field_name, prop_iri in cls.__irirefs__.items():
            # check if this field exists in current class's model_fields
            if field_name not in cls.model_fields:
                continue

            # get the current class's field type
            try:
                current_type = cls.get_field_spec(field_name).resolved_value_type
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
                    # Parent override comparisons must use the same readiness
                    # boundary as the child view.
                    try:
                        parent_cls._ensure_model_ready()
                    except _MODEL_READINESS_ERRORS as e:
                        logger.warning(
                            f"Failed to rebuild model for class {parent_cls.__name__}: {e}.\n\nFor further information visit https://errors.pydantic.dev/2.11/u/undefined-annotation. This may cause issues with field introspection."
                        )
                    try:
                        parent_type = parent_cls.get_field_spec(
                            field_name
                        ).resolved_value_type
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
                    # If the global property range minimizes to the child's type, skip redundant restriction
                    try:
                        pr_lookup = (
                            KnowledgeGraph._construct_property_domain_range_lookup()
                        )
                        rr: set[str] = pr_lookup.get(prop_iri, {}).get(
                            "rdfs_range", set()
                        )

                        def _minimize(ranges: set[str]) -> list[str]:
                            mapping = {}
                            for iri in ranges:
                                cobj = (
                                    KnowledgeGraph.class_lookup.get(iri)
                                    if KnowledgeGraph.class_lookup
                                    else None
                                )
                                mapping[iri] = cobj
                            keep = set(mapping.keys())
                            for ia, ca in mapping.items():
                                if ca is None:
                                    continue
                                for ib, cb in mapping.items():
                                    if ia == ib or cb is None:
                                        continue
                                    try:
                                        if issubclass(cb, ca):
                                            if ia in keep and ib in keep:
                                                keep.discard(ia)
                                    except TypeError:
                                        pass
                            return sorted(keep, key=str)

                        minimized = _minimize(rr) if rr else []
                        if (
                            len(minimized) == 1
                            and minimized[0] == current_type.rdf_type
                        ):
                            # Redundant with property-level range; do not emit
                            continue
                    except _FIELD_SPEC_RECOVERY_ERRORS:
                        # On any issue, fall back to emitting restriction
                        pass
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
                            URIRef(ogm_utils.cast_python_to_xsd(current_type)),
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
                field_value = getattr(self, f)
                objs = _iter_object_property_values(field_value)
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
        except _BEST_EFFORT_GRAPH_ERRORS as e:
            # if graph materialization fails for any reason, fall back to empty graph
            logger.warning(
                f"Failed to materialize graph cache for {self.instance_iri}: {e}. "
                f"Cache will be empty, which may affect change detection."
            )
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
        """
        field_specs = self.__class__.get_field_specs()

        # Build graphs
        fetched_graph = ogm_graph_views.build_subject_graph_from_mapping(
            fetched,
            self.instance_iri,
            field_specs,
            self.rdf_type,
        )
        cached_graph = self._latest_cache_graph  # already depth-0
        local_graph = self._materialize_graph(0)

        # Extract per-field sets
        fv_fetched = ogm_graph_views.extract_field_values_from_subject_graph(
            fetched_graph,
            self.instance_iri,
            field_specs,
        )
        fv_cached = ogm_graph_views.extract_field_values_from_subject_graph(
            cached_graph,
            self.instance_iri,
            field_specs,
        )
        fv_local = ogm_graph_views.extract_field_values_from_subject_graph(
            local_graph,
            self.instance_iri,
            field_specs,
        )

        resolved: Dict[str, Any] = {}

        def decoded_data_value(
            graph: Graph,
            extracted: Dict[str, Any],
            field: str,
            spec: Optional[ResolvedFieldSpec],
        ) -> Any:
            if field not in extracted:
                return ogm_codecs.MISSING
            if spec is None or spec.property_kind != "data":
                return extracted[field]
            if spec.codec_kind in {"tuple_rdf_list", "ndarray"}:
                return self._decode_subject_graph_data_property(graph, spec)
            return extracted[field]

        def resolve_field(field: str):
            spec = field_specs.get(field)
            if (
                spec is not None
                and spec.property_kind == "data"
                and spec.codec_kind in {"tuple_rdf_list", "ndarray"}
            ):
                fetched_val = decoded_data_value(fetched_graph, fv_fetched, field, spec)
                cached_val = decoded_data_value(cached_graph, fv_cached, field, spec)
                local_val = decoded_data_value(local_graph, fv_local, field, spec)

                # If the fetched KG has no value for this tuple field, leave local unchanged
                if fetched_val is ogm_codecs.MISSING:
                    return

                # Without a cached remote view there is no trustworthy baseline
                # for scalar-like data properties, so the first pull should
                # adopt the fetched value directly.
                if cached_val is ogm_codecs.MISSING:
                    resolved[field] = fetched_val
                    return

                if _field_values_equal(fetched_val, cached_val, spec=spec):
                    if local_val is not ogm_codecs.MISSING:
                        resolved[field] = local_val
                    return
                if _field_values_equal(local_val, cached_val, spec=spec):
                    resolved[field] = fetched_val
                    return
                if not _field_values_equal(local_val, fetched_val, spec=spec):
                    if not force_overwrite_local:
                        # include predicate IRI in message if available
                        prop_iri = None
                        if (
                            hasattr(self.__class__, "__irirefs__")
                            and self.__class__.__irirefs__
                        ):
                            prop_iri = self.__class__.__irirefs__.get(field)
                        iri_part = prop_iri if prop_iri else field
                        msg = (
                            f"The remote changes in knowledge graph conflicts with local changes for {self.instance_iri} {iri_part}.\n"
                            f"Remote: {fetched_val}\nLocal : {local_val}\nCached: {cached_val}"
                        )
                        raise Exception(msg)
                    prop_iri = None
                    if (
                        hasattr(self.__class__, "__irirefs__")
                        and self.__class__.__irirefs__
                    ):
                        prop_iri = self.__class__.__irirefs__.get(field)
                    iri_part = prop_iri if prop_iri else field
                    warnings.warn(
                        "The remote changes in knowledge graph conflicts with local changes "
                        f"for {self.instance_iri} {iri_part} but is now overwritten by the remote changes:\n"
                        f"Objects appeared in the local BUT ARE NOW OVERWRITTEN BY THE REMOTE VALUES: {local_val}\n"
                        f"Objects cached in the local BUT ARE NOW OVERWRITTEN BY THE REMOTE VALUES: {cached_val}"
                    )
                    resolved[field] = fetched_val
                elif local_val is not ogm_codecs.MISSING:
                    resolved[field] = local_val
                return

            # Default set-based reconciliation for non-tuple fields
            if spec is not None and spec.property_kind == "object":
                fetched_set = (
                    set(_iter_object_property_values(fv_fetched.get(field)))
                    if fv_fetched.get(field) is not None
                    else set()
                )
                cached_set = (
                    set(_iter_object_property_values(fv_cached.get(field)))
                    if fv_cached.get(field) is not None
                    else set()
                )
                local_set = (
                    set(_iter_object_property_values(fv_local.get(field)))
                    if fv_local.get(field) is not None
                    else set()
                )
            else:
                fetched_set = (
                    set(_iter_data_property_values(fv_fetched.get(field)))
                    if fv_fetched.get(field) is not None
                    else set()
                )
                cached_set = (
                    set(_iter_data_property_values(fv_cached.get(field)))
                    if fv_cached.get(field) is not None
                    else set()
                )
                local_set = (
                    set(_iter_data_property_values(fv_local.get(field)))
                    if fv_local.get(field) is not None
                    else set()
                )

            if fetched_set == cached_set:
                resolved[field] = local_set
                return
            if local_set == cached_set:
                resolved[field] = fetched_set
                return
            if local_set != fetched_set:
                local_removed = cached_set - local_set
                local_kept = local_set.intersection(cached_set)
                fetched_removed = cached_set - fetched_set
                fetched_kept = fetched_set.intersection(cached_set)
                conflict = bool(
                    (local_kept & fetched_removed) or (local_removed & fetched_kept)
                )
                if conflict and not force_overwrite_local:
                    # include predicate IRI in message if available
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
        for f_name in getattr(self.__class__, "__irirefs__", {}).keys():
            resolve_field(f_name)
        # comments/labels
        for r in ["rdfs_comment", "rdfs_label"]:
            resolve_field(r)

        # Apply resolved values to local
        self._apply_subject_graph_to_local(
            ogm_graph_views.build_subject_graph_from_mapping(
                resolved,
                self.instance_iri,
                field_specs,
                self.rdf_type,
            ),
            flag_connect_object,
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
                        except _BEST_EFFORT_GRAPH_ERRORS as e:
                            logger.warning(
                                f"Failed to refresh graph cache for object {iri} after push: {e}. "
                                f"Cache may be stale."
                            )
                return g_to_remove, g_to_add
            except Exception as e:
                # Keep retries at the transport boundary broad: different query
                # client backends surface store/network failures via unrelated
                # exception classes, and the retry loop should treat them the same.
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
        Graph-based diff with single-layer caching for a GraphBaseModel object.
        """
        if traversed_iris is None:
            traversed_iris = set()

        # Avoid cycles across recursive traversal
        if self.instance_iri in traversed_iris:
            return g_to_remove, g_to_add
        traversed_iris.add(self.instance_iri)

        # 1) Depth-0 diff at this subject (include BNode closures)
        cache_level = ogm_graph_views.scope_graph_for_depth(
            self._latest_cache_graph, self.instance_iri, 0
        )
        now_level = self._materialize_graph(0)
        _both, only_in_cache, only_in_now = graph_diff(cache_level, now_level)

        for t in only_in_cache:
            g_to_remove.add(t)
        for t in only_in_now:
            g_to_add.add(t)

        # 2) Recurse into connected objects if requested
        if recursive_depth != 0:
            next_depth = max(recursive_depth - 1, 0) if recursive_depth > -1 else -1
            for f, prop_iri in (self.__class__.__irirefs__ or {}).items():
                prop = KnowledgeGraph.property_lookup.get(prop_iri)
                if not prop or not issubclass(prop, ObjectProperty):
                    continue
                # union of current and cached child IRIs
                field_value = getattr(self, f)
                current_vals = _iter_object_property_values(field_value)
                current_iris: Set[str] = set()
                for v in current_vals:
                    # Handle either object instances with instance_iri or raw IRI strings
                    if hasattr(v, "instance_iri") and isinstance(v.instance_iri, str):
                        current_iris.add(v.instance_iri)
                    elif isinstance(v, str):
                        current_iris.add(ogm_utils.trim_iri(v))
                # cached edges from subject graph
                subj = URIRef(self.instance_iri)
                pred = URIRef(prop_iri)
                cached_iris: Set[str] = {
                    str(obj)
                    for obj in self._latest_cache_graph.objects(subj, pred)
                    if isinstance(obj, URIRef)
                }
                all_iris = current_iris | cached_iris
                spec = None
                try:
                    spec = self.__class__.get_field_spec(f)
                except (
                    KeyError,
                    PydanticSchemaGenerationError,
                    PydanticUndefinedAnnotation,
                    PydanticUserError,
                    ValueError,
                ):
                    spec = None
                for iri in all_iris:
                    child = KnowledgeGraph.get_object_from_lookup(iri)
                    if child is None and spec is not None:
                        target_cls = (
                            self.__class__._resolve_object_property_target_class(
                                spec,
                                iri,
                                graph=self._latest_cache_graph,
                            )
                        )
                    else:
                        target_cls = None
                    if child is None and isinstance(target_cls, type):
                        # Create shallow child if possible
                        child = target_cls.shallow_construct(iri)
                    if child is None:
                        continue
                    # Recurse: invoke on child instance
                    g_to_remove, g_to_add = child._collect_diff_to_graph(
                        g_to_remove,
                        g_to_add,
                        next_depth,
                        traversed_iris,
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
            field_value = getattr(self, f)
            objs = _iter_object_property_values(field_value)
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

    def _decode_subject_graph_data_property(
        self,
        g: Graph,
        spec: ResolvedFieldSpec,
    ) -> Any:
        class _LocalGraphQueryClient:
            def __init__(self, store: Graph):
                self.store = store

            def query(self, query: str) -> list[Any]:
                return []

        s = URIRef(self.instance_iri)
        pred = URIRef(spec.property_iri)

        if spec.codec_kind in {"ndarray", "tuple_rdf_list"} or not spec.is_container:
            first_object = g.value(s, pred, any=False)
            objects = [] if first_object is None else [first_object]
        else:
            objects = list(g.objects(s, pred))

        if not objects:
            return ogm_codecs.MISSING

        raw_values: list[Any] = []
        for obj in objects:
            if (
                spec.codec_kind == "ndarray"
                and getattr(obj, "datatype", None) == ogm_utils.AKG_NDARRAY_DATATYPE_IRI
            ):
                raw_values.append(str(obj))
                continue
            try:
                raw_values.append(obj.toPython())
            except AttributeError:
                raw_values.append(obj)

        codec = ogm_codecs.select_field_codec(spec)
        return codec.decode_pulled_values(
            spec,
            raw_values,
            owner_cls=self.__class__,
            subject_iri=self.instance_iri,
            predicate_iri=spec.property_iri,
            query_client=_LocalGraphQueryClient(g),
        )

    def _decode_subject_graph_object_property(
        self,
        g: Graph,
        spec: ResolvedFieldSpec,
    ) -> Any:
        s = URIRef(self.instance_iri)
        pred = URIRef(spec.property_iri)
        # Stage 3.2b: object-property apply should cross the same
        # spec -> codec boundary as pull/export before any container shaping or
        # TypeAdapter validation happens.
        codec = ogm_codecs.select_field_codec(spec)
        raw_iris = codec.extract_subject_value(g, s, pred, spec)
        if not raw_iris:
            return ogm_codecs.MISSING

        objects: list[Any] = []
        for iri in raw_iris:
            obj = KnowledgeGraph.get_object_from_lookup(iri)
            target_cls = None
            if obj is None:
                target_cls = self.__class__._resolve_object_property_target_class(
                    spec,
                    iri,
                    graph=g,
                )
            if obj is None and isinstance(target_cls, type):
                obj = target_cls.shallow_construct(iri)
            if obj is None:
                obj = iri
            objects.append(obj)

        return self.__class__._shape_object_property_value(spec, objects)

    @staticmethod
    def _shape_object_property_value(
        spec: ResolvedFieldSpec,
        values: Iterable[Any],
    ) -> Any:
        objects = list(values)

        if spec.is_container:
            if spec.container_origin is tuple:
                candidate: Any = tuple(objects)
            elif spec.container_origin is set:
                candidate = set(objects)
            elif spec.container_origin is frozenset:
                candidate = frozenset(objects)
            else:
                candidate = list(objects)
        else:
            if not objects:
                candidate = None
            elif len(objects) == 1:
                candidate = objects[0]
            else:
                candidate = None if spec.is_optional else list(objects)

        try:
            return spec.type_adapter.validate_python(candidate)
        except ValidationError:
            # Preserve legacy compatibility for object-property edge cases that
            # previously relied on shape_from_annotation(), such as empty or
            # partial fixed-length tuples and multi-value scalar fallbacks.
            return candidate

    # --- Helpers for graph-only cache reconciliation ---
    def _apply_subject_graph_to_local(self, g: Graph, flag_connect_object: bool):
        """Apply subject-scoped graph values back to local fields.

        Respects container vs scalar annotations and tuple-annotated data properties.
        """
        s = URIRef(self.instance_iri)
        field_specs = self.__class__.get_field_specs()

        # Batch NDArray assignment collection
        # We first collect all NDArray payloads instead of setattr immediately to avoid
        # triggering model-level validators with half-populated dependent arrays (e.g. two interdependent arrays).
        pending_ndarrays: Dict[str, np.ndarray] = {}
        # Track which fields are NDArray-annotated for a quick second pass
        ndarray_fields: Set[str] = set()

        # object and data properties
        for f, prop_iri in (self.__irirefs__ or {}).items():
            prop = KnowledgeGraph.property_lookup.get(prop_iri)
            if prop is None:
                continue

            if issubclass(prop, ObjectProperty):
                spec = field_specs.get(f)
                if spec is None:
                    continue
                value = self._decode_subject_graph_object_property(g, spec)
                if value is ogm_codecs.MISSING:
                    # skip assignment if no value for this property in the graph
                    # then we don't set it as None which overrides the default value
                    continue

                # For computed object properties without a setter, do not assign
                # to avoid AttributeError. We still materialized/shallow-
                # constructed target objects above, which is sufficient.
                if spec.is_computed and f not in self.__class__.model_fields:
                    prop_obj = getattr(self.__class__, f, None)
                    if (
                        isinstance(prop_obj, property)
                        and getattr(prop_obj, "fset", None) is None
                    ):
                        # skip assignment for read-only computed property
                        continue
                setattr(self, f, value)
            else:
                # Stage 3.2a: data-property ingestion now goes through the same
                # spec + codec boundary as pull/export before field-level
                # TypeAdapter validation/assignment.
                spec = field_specs.get(f)
                if spec is None:
                    continue

                value = self._decode_subject_graph_data_property(g, spec)
                if value is ogm_codecs.MISSING:
                    continue

                validated = spec.type_adapter.validate_python(value)
                if spec.codec_kind == "ndarray":
                    ndarray_fields.add(f)
                    pending_ndarrays[f] = validated
                    continue

                if spec.is_computed and f not in self.__class__.model_fields:
                    prop_obj = getattr(self.__class__, f, None)
                    if isinstance(prop_obj, property) and prop_obj.fset is None:
                        continue
                    try:
                        setattr(self, f, validated)
                    except AttributeError:
                        pass
                    continue

                setattr(self, f, validated)

        # ----- Batch assign NDArray fields (ensuring inter-field consistency) -----
        if pending_ndarrays:
            # Deterministic generic ordering: simply sort field names.
            ordered = sorted(pending_ndarrays.keys())
            # Internal attribute mutation (bypass per-field validation) – full model validation after.
            for f in ordered:
                try:
                    object.__setattr__(self, f, pending_ndarrays[f])
                except (AttributeError, TypeError):
                    # Read-only or computed property without setter. Stash into a private backing dict
                    try:
                        backing = getattr(self, "_kg_computed_backing", None)
                        if backing is None:
                            object.__setattr__(self, "_kg_computed_backing", {})
                            backing = getattr(self, "_kg_computed_backing")
                        backing[f] = pending_ndarrays[f]
                    except (AttributeError, TypeError) as e2:
                        raise ValueError(
                            f"Failed bulk-setting NDArray field {f} and stashing to backing store: {e2}"
                        ) from e2
            # Trigger full validation once all dependent arrays are in place.
            try:
                data = self.model_dump()
                for f in pending_ndarrays:
                    data[f] = pending_ndarrays[f]
                refreshed = self.__class__(**data)
                for f in pending_ndarrays:
                    try:
                        object.__setattr__(self, f, getattr(refreshed, f))
                    except (AttributeError, TypeError):
                        # keep backing store value for read-only computed fields
                        pass
            except (TypeError, ValidationError) as e:
                raise ValueError(
                    f"Failed validating batched NDArray assignment: {e}"
                ) from e

        # rdfs fields
        labels = set()
        for o in g.objects(s, RDFS.label):
            try:
                labels.add(o.toPython())
            except AttributeError:
                labels.add(str(o))
        if labels:
            self.rdfs_label = labels
        else:
            self.rdfs_label = set()

        comments = set()
        for o in g.objects(s, RDFS.comment):
            try:
                comments.add(o.toPython())
            except AttributeError:
                comments.add(str(o))
        if comments:
            self.rdfs_comment = comments
        else:
            self.rdfs_comment = set()

    def _build_subject_mapping_for_graph_export(self) -> Dict[str, Any]:
        field_specs = self.__class__.get_field_specs()
        exported: Dict[str, Any] = {}

        for field_name, spec in field_specs.items():
            value = getattr(self, field_name, None)

            # Computed ndarray fields pulled from KG may only exist in the
            # private backing store when the property is read-only.
            if value is None and spec.codec_kind == "ndarray":
                backing = getattr(self, "_kg_computed_backing", None) or {}
                if field_name in backing:
                    value = backing[field_name]

            if value is not None:
                exported[field_name] = value

        if self.rdfs_label is not None:
            exported["rdfs_label"] = self.rdfs_label
        if self.rdfs_comment is not None:
            exported["rdfs_comment"] = self.rdfs_comment

        return exported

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
        # Stage 3.1 export path: reuse the same subject-graph builder used by
        # reconciliation so tuple/ndarray/object encoding stays centralized.
        field_specs = self.__class__.get_field_specs()
        subject_graph = ogm_graph_views.build_subject_graph_from_mapping(
            self._build_subject_mapping_for_graph_export(),
            self.instance_iri,
            field_specs,
            self.rdf_type,
        )
        for triple in subject_graph:
            g.add(triple)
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
        super().__init_subclass__(**kwargs)

        # ensure that the cls already has field rdfs_isDefinedBy
        if cls.rdfs_isDefinedBy is None:
            raise AttributeError(
                f"Did you forget to specify `rdfs_isDefinedBy` for your object property {cls}?"
            )

        # set the predicate_iri
        cls.predicate_iri = str(cls.rdfs_isDefinedBy.term_namespace[cls.__name__])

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
        if isinstance(instance, str):
            instance_iri = instance
            instance = KnowledgeGraph.get_object_from_lookup(instance_iri)
            if instance is None:
                warnings.warn(
                    f"Transitive objects for object property {cls.predicate_iri} not looked up beyond instance {instance_iri} as it is not found in the Python memory."
                )
                return set()

        if instance.is_shallow():
            # warn if the instance is not found
            # there could be further transitive objects in the remote knowledge graph
            # but they are not looked up here
            warnings.warn(
                f"Transitive objects for object property {cls.predicate_iri} not looked up beyond instance {instance} as it is not found in the Python memory."
            )
            return set()

        local_graph = instance._materialize_graph(-1)
        subject = URIRef(instance.instance_iri)
        predicate = URIRef(cls.predicate_iri)
        transitive_objects = set()
        unresolved_terms = set()

        # RDFLib already provides cycle-safe transitive traversal over the
        # materialized local graph; the OGM layer only maps terms back to
        # registered objects when they exist in memory.
        for term in local_graph.transitive_objects(subject, predicate):
            if term is None or term == subject:
                continue
            if isinstance(term, URIRef):
                iri = str(term)
                obj = KnowledgeGraph.get_object_from_lookup(iri)
                if obj is not None:
                    transitive_objects.add(obj)
                    if obj.is_shallow():
                        unresolved_terms.add(iri)
                    continue

                transitive_objects.add(iri)
                unresolved_terms.add(iri)
                continue

            transitive_objects.add(term)

        if unresolved_terms:
            warnings.warn(
                f"Transitive objects for object property {cls.predicate_iri} are limited to the local graph rooted at {instance.instance_iri}; some reachable objects are only shallow or unresolved in Python memory."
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
        super().__init_subclass__(**kwargs)

        # ensure that the cls already has field rdfs_isDefinedBy
        if cls.rdfs_isDefinedBy is None:
            raise AttributeError(
                f"Did you forget to specify `rdfs_isDefinedBy` for your data property {cls}?"
            )

        # set the predicate_iri
        cls.predicate_iri = str(
            cls.rdfs_isDefinedBy.term_namespace[
                cls.__name__[:1].lower() + cls.__name__[1:]
            ]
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
            # RDFLib already owns runtime Python-value to literal coercion.
            lit = Literal(o)
            g.add((URIRef(s), URIRef(cls.predicate_iri), lit))
        except (TypeError, ValueError) as e:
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
