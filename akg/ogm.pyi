"""Type stubs for akg.ogm module to improve IDE support."""

from typing import (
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
)

from pydantic import BaseModel
from rdflib import Graph
from typing_extensions import Self
from akg.query import QueryClient

GraphBaseModelT = TypeVar("GraphBaseModelT", bound="GraphBaseModel")
PropertyT = TypeVar("PropertyT", bound="GraphBaseProperty")

class BaseOntology:
    """Base class for ontology definitions."""

    base_url: ClassVar[str]
    namespace: ClassVar[str]
    namespace_iri: ClassVar[str]

    @classmethod
    def irirefs(
        cls, **iri_mappings: Type["GraphBaseProperty"]
    ) -> Callable[[Type[GraphBaseModelT]], Type[GraphBaseModelT]]: ...
    @classmethod
    def _register_class(cls, model_class: Type[GraphBaseModel]) -> None: ...
    @classmethod
    def export_to_graph(cls, g: Graph = None) -> Graph: ...
    @classmethod
    def create_datatype_property(
        cls, property_name: str
    ) -> Type["DatatypeProperty"]: ...
    @classmethod
    def create_object_property(cls, property_name: str) -> Type["ObjectProperty"]: ...
    @classmethod
    def create_transitive_property(
        cls, property_name: str
    ) -> Type["TransitiveProperty"]: ...

class GraphBaseProperty(BaseModel):
    """Base class for all property definitions."""

    rdfs_isDefinedBy: ClassVar[BaseOntology]
    predicate_iri: ClassVar[str]

    @classmethod
    def create_from_base(
        cls, class_name: str, ontology: BaseOntology
    ) -> Type[Self]: ...

class ObjectProperty(GraphBaseProperty):
    """Property class for object properties (relationships between objects)."""

    pass

class DatatypeProperty(GraphBaseProperty):
    """Property class for datatype properties (relationships to literals)."""

    pass

class TransitiveProperty(ObjectProperty):
    """Property class for transitive object properties."""

    pass

class GraphBaseModel(BaseModel):
    """
    Base class for all semantic model classes.

    This class provides the foundation for creating ontology-backed data models
    with automatic RDF serialization and knowledge graph integration.
    """

    # Class-level attributes for type checking
    rdfs_isDefinedBy: ClassVar[Optional[BaseOntology]]
    rdf_type: ClassVar[str]
    object_lookup: ClassVar[Optional[Dict[str, Self]]]
    __irirefs__: ClassVar[Optional[Dict[str, str]]]

    # Instance attributes
    rdfs_comment: Optional[Set[str]]
    rdfs_label: Optional[Set[str]]
    instance_iri: str

    def __init__(self, **data: Any) -> None: ...
    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None: ...
    def __init_subclass__(cls, **kwargs: Any) -> None: ...
    @classmethod
    def shallow_construct(cls, instance_iri: str) -> Type["GraphBaseModel"]: ...
    @classmethod
    def pull_from_kg(
        cls,
        iris: Union[str, List[str]],
        query_client: QueryClient,
        recursive_depth: int = ...,
        force_overwrite_local: bool = ...,
    ) -> List["GraphBaseModel"]: ...
    def push_to_kg(
        self,
        query_client: QueryClient,
        recursive_depth: int = ...,
        pull_first: bool = ...,
        maximum_retry: int = ...,
        force_overwrite_if_pull_first: bool = ...,
    ) -> Tuple[Graph, Graph]: ...
