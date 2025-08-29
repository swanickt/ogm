import sys
import types

from rdflib import Graph


# ==========================================================
# ========== Helpers for test_ontology_schema.py ===========
# ==========================================================


class MockMetamodel:
    def __init__(self, ontologies, classes, properties):
        self.ontologies = list(ontologies)
        self.classes = list(classes)
        self.properties = list(properties)


def make_mock_ontology_schema(has_props: bool) -> dict:
    """
    Build a dict suitable for OntologySchema.model_validate that passes
    all earlier validators (inheritance, ranges, refs, etc.).
    """
    data = {
        "name": "PipeTest",
        "classes": [
            {"name": "X"},
        ],
        "object_properties": [],
        "datatype_properties": [],
        "comment": None,
    }
    if has_props:
        # Declare a global object prop and a datatype prop; the class uses them
        data["object_properties"] = [{"name": "hasX", "range": "X"}]
        data["datatype_properties"] = [{"name": "value", "datatype_range": "int"}]
        # Add usage to the class
        data["classes"][0]["object_properties"] = ["hasX"]
        data["classes"][0]["datatype_properties"] = ["value"]
    return data


def install_metamodel_pipeline(
    monkeypatch,
    *,
    metamodel: MockMetamodel,
    ordered_data: list | tuple,
    raise_in: str | None = None,
):
    """
    Install fake pipeline modules so the OntologySchema validator imports them.
    - metamodel: object returned by ontology_schema_to_metamodel
    - ordered_data: first element of the tuple returned by post_process_metamodel
    - raise_in: "convert" | "post" | None
    """
    # Fake converter module
    mod_convert = types.ModuleType(
        "akg.automated_ontology_generation.LLM_schema_to_parser_metamodels"
    )

    def _conv(_schema):
        if raise_in == "convert":
            raise RuntimeError("converter failed!")
        return metamodel

    mod_convert.ontology_schema_to_metamodel = _conv

    # Fake post-processor module
    mod_post = types.ModuleType("akg.parser.metamodel_post_processor")

    def _post(mm):
        if raise_in == "post":
            raise ValueError("post process failed!")
        # The real returns: (ordered_ontology_data, sorted_instances_and_classes)
        return ordered_data, ("instances", "classes")

    mod_post.post_process_metamodel = _post

    # Publish into sys.modules at the exact import paths the validator uses
    monkeypatch.setitem(
        sys.modules,
        "akg.automated_ontology_generation.LLM_schema_to_parser_metamodels",
        mod_convert,
    )
    monkeypatch.setitem(
        sys.modules,
        "akg.parser.metamodel_post_processor",
        mod_post,
    )


# ==========================================================
# ========= Helpers for test_metamodel_summarizer.py =======
# ==========================================================


class _FakeOntologyInfo:
    def __init__(
        self,
        *,
        python_name: str | None,
        namespace_iri: str | None,
        comments: list[str] | None = None,
        labels: list[str] | None = None,
    ):
        self.python_name = python_name
        self.namespace_iri = namespace_iri
        self.comments = comments
        self.labels = labels


class _FakeTypeRef:
    def __init__(self, name: str):
        self.name = name


class _FakePropertyInfo:
    def __init__(
        self,
        *,
        name: str,
        is_object_property: bool = False,
        is_datatype_property: bool = False,
        is_transitive: bool = False,
        is_defined_by: str | None = None,  # ontology namespace IRI
        domains: list[str] | None = None,
        ranges: list[_FakeTypeRef] | None = None,
        comments: list[str] | None = None,
    ):
        self.name = name
        self.is_object_property = is_object_property
        self.is_datatype_property = is_datatype_property
        self.is_transitive = is_transitive
        self.is_defined_by = is_defined_by
        self.domains = domains or []
        self.ranges = ranges
        self.comments = comments


class _FakeRestriction:
    def __init__(self, on_property: str | None):
        self.on_property = on_property


class _FakeClassInfo:
    def __init__(
        self,
        *,
        name: str,
        is_defined_by: str | None = None,  # ontology namespace IRI
        superclasses: list[str] | None = None,
        properties: list[str] | None = None,
        restrictions: list[_FakeRestriction] | None = None,
        comments: list[str] | None = None,
    ):
        self.name = name
        self.is_defined_by = is_defined_by
        self.superclasses = superclasses or []
        self.properties = properties or []
        self.restrictions = restrictions or []
        self.comments = comments


class _FakeMetamodel:
    """
    Matches the attributes accessed by metamodel_summarizer:
      - ontologies: dict[str, OntologyInfo]
      - properties: dict[str, PropertyInfo]
      - classes: dict[str, ClassInfo]
    """

    def __init__(self, *, ontologies: dict, properties: dict, classes: dict):
        self.ontologies = ontologies
        self.properties = properties
        self.classes = classes


# Factory helpers for readability in tests
def mk_ontology(*, pyname: str | None, iri: str | None, comments=None, labels=None):
    return _FakeOntologyInfo(
        python_name=pyname, namespace_iri=iri, comments=comments, labels=labels
    )


def mk_obj_prop(
    *,
    name: str,
    iri: str | None,
    domains=None,
    ranges=None,
    transitive: bool = False,
    comments=None,
):
    return _FakePropertyInfo(
        name=name,
        is_object_property=True,
        is_transitive=transitive,
        is_defined_by=iri,
        domains=list(domains or []),
        ranges=[_FakeTypeRef(r) for r in (ranges or [])]
        if ranges is not None
        else None,
        comments=comments,
    )


def mk_dt_prop(*, name: str, iri: str | None, domains=None, ranges=None, comments=None):
    return _FakePropertyInfo(
        name=name,
        is_datatype_property=True,
        is_defined_by=iri,
        domains=list(domains or []),
        ranges=[_FakeTypeRef(r) for r in (ranges or [])]
        if ranges is not None
        else None,
        comments=comments,
    )


def mk_class(
    *,
    name: str,
    iri: str | None,
    superclasses=None,
    props=None,
    restricted=None,
    comments=None,
):
    return _FakeClassInfo(
        name=name,
        is_defined_by=iri,
        superclasses=list(superclasses or []),
        properties=list(props or []),
        restrictions=[_FakeRestriction(p) for p in (restricted or [])],
        comments=comments,
    )


def mk_metamodel(*, ontologies: dict, properties: dict, classes: dict):
    return _FakeMetamodel(ontologies=ontologies, properties=properties, classes=classes)


TINY_TTL = """
@prefix ex:  <http://example.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl:  <http://www.w3.org/2002/07/owl#> .
@prefix xsd:  <http://www.w3.org/2001/XMLSchema#> .

ex:  a owl:Ontology ;
     rdfs:label "Example Ontology" .

# Classes
ex:Molecule a owl:Class ; rdfs:label "Molecule" .
ex:Atom     a owl:Class ; rdfs:label "Atom" .

# Object property
ex:hasAtom a owl:ObjectProperty ;
  rdfs:domain ex:Molecule ;
  rdfs:range  ex:Atom ;
  rdfs:label "has atom" .

# Datatype property
ex:symbol a owl:DatatypeProperty ;
  rdfs:domain ex:Atom ;
  rdfs:range  xsd:string ;
  rdfs:label "symbol" .
"""


def _parse_ttl_to_graph(ttl: str) -> Graph:
    g = Graph()
    g.parse(data=ttl, format="turtle")
    return g
