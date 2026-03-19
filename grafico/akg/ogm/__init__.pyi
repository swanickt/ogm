from typing import (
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
)

from pydantic import BaseModel
from rdflib import Graph
from typing_extensions import Self
from grafico.akg.query import QueryClient
from grafico.akg.ogm.field_spec import ResolvedFieldSpec

GraphBaseModelT = TypeVar("GraphBaseModelT", bound="GraphBaseModel")
PropertyT = TypeVar("PropertyT", bound="GraphBaseProperty")

class BaseOntology:
    """
    This class is used to represent an ontology which consists of a list of
    GraphBaseModel and ObjectProperty/DatatypeProperty.

    Attributes:
        base_url: The base URL to be used to construct the namespace IRI,
            the default value is 'https://akg/'.
        namespace: The namespace of the ontology, e.g. 'ontopyscf'.
        namespace_iri: The namespace IRI of the ontology, e.g. 'https://akg/ontopyscf'.
        class_lookup: A dictionary of GraphBaseModel classes with their rdf:type as keys.
        object_property_lookup: A dictionary of ObjectProperty classes with their predicate IRI as keys.
        data_property_lookup: A dictionary of DatatypeProperty classes with their predicate IRI as keys.
        rdfs_comment: The comment of the ontology.
        owl_versionInfo: The version of the ontology.
    """

    base_url: ClassVar[str]
    namespace: ClassVar[str]
    namespace_iri: ClassVar[str]

    @classmethod
    def irirefs(
        cls, **iri_mappings: Type["GraphBaseProperty"]
    ) -> Callable[[Type[GraphBaseModelT]], Type[GraphBaseModelT]]: ...
    @classmethod
    def _register_class(cls, model_class: Type["GraphBaseModel"]) -> None: ...
    @classmethod
    def export_to_graph(cls, g: Graph | None = ...) -> Graph: ...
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
    """Base class that is inherited by ObjectProperty and DatatypeProperty."""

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

class KnowledgeGraph(BaseModel):
    """
    This class is used to represent a knowledge graph consisting of Pydantic
    objects in Python memory.

    Attributes:
        ontology_lookup: A class variable to store the lookup dictionary of ontologies.
        class_lookup: A class variable to store the lookup dictionary of classes.
        property_lookup: A class variable to store the lookup dictionary of properties.
    """

    ontology_lookup: ClassVar[Dict[str, Type[BaseOntology]] | None]
    class_lookup: ClassVar[Dict[str, Type[GraphBaseModel]] | None]
    property_lookup: ClassVar[Dict[str, Type[GraphBaseProperty]] | None]

    @classmethod
    def graph(cls) -> Graph: ...
    @classmethod
    def all_triples_of_nodes(cls, iris: Union[str, List[str]]) -> Graph: ...
    @classmethod
    def construct_object_lookup(cls) -> Dict[str, "GraphBaseModel"]: ...
    @classmethod
    def get_object_from_lookup(cls, iri: str) -> Optional["GraphBaseModel"]: ...
    @classmethod
    def clear_object_lookup(cls) -> None: ...

class GraphBaseModel(BaseModel):
    """
    Base class for all the Python classes that are used to define the classes
    in an ontology.

    Attributes:
        rdfs_isDefinedBy (BaseOntology): The ontology that defines the class.
        rdf_type (str): The rdf:type of the class.
        object_lookup (Dict[str, GraphBaseModel]): A dictionary that maps the IRI of the object to the object.
        rdfs_comment (str): The comment of the instance.
        rdfs_label (str): The label of the instance.
        instance_iri (str): The IRI of the instance.

    Example:
        ```python
        @MyOntology.irirefs(
            myObjectProperty=MyObjectProperty,
            myDatatypeProperty=MyDatatypeProperty,
        )
        class MyClass(GraphBaseModel):
            myObjectProperty: MyOtherClass
            myDatatypeProperty: str
        ```
    """

    # Class-level attributes for type checking
    rdfs_isDefinedBy: ClassVar[BaseOntology | None]
    rdf_type: ClassVar[str]
    object_lookup: ClassVar[Dict[str, "GraphBaseModel"] | None]
    __irirefs__: ClassVar[Dict[str, str] | None]

    # Instance attributes
    rdfs_comment: Optional[Set[str]]
    rdfs_label: Optional[Set[str]]
    instance_iri: str

    def __init__(self, **data: Any) -> None: ...
    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None: ...
    def __init_subclass__(cls, **kwargs: Any) -> None: ...
    @classmethod
    def _ensure_model_ready(cls) -> None: ...
    @classmethod
    def get_field_spec(cls, field_name: str) -> ResolvedFieldSpec: ...
    @classmethod
    def get_field_specs(cls) -> Dict[str, ResolvedFieldSpec]: ...
    @classmethod
    def shallow_construct(cls, instance_iri: str) -> Type["GraphBaseModel"]: ...
    @classmethod
    def pull_all_instances_from_kg(
        cls: Type[GraphBaseModelT],
        query_client: QueryClient,
        recursive_depth: int = ...,
        force_overwrite_local: bool = ...,
    ) -> List[GraphBaseModelT]: ...
    @classmethod
    def pull_from_kg(
        cls: Type[GraphBaseModelT],
        iris: Union[str, Iterable[str]],
        query_client: QueryClient,
        recursive_depth: int = ...,
        force_overwrite_local: bool = ...,
    ) -> List[GraphBaseModelT]: ...
    def push_to_kg(
        self,
        query_client: QueryClient,
        recursive_depth: int = ...,
        pull_first: bool = ...,
        maximum_retry: int = ...,
        force_overwrite_if_pull_first: bool = ...,
    ) -> Tuple[Graph, Graph]: ...

class ObjectState:
    """Enum representing the state of a GraphBaseModel object."""

    SHALLOW: str
    LOADING: str
    LOADED: str
