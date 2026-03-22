"""
Pytest fixtures and helpers for the Ontology→OGM pipeline tests (testing the grafico.akg.parser folder).

Defines:
  - Test-data constants (TURTLE_MIN, NTRIPLES_MIN, …)
  - File/graph factory functions (temp_rdf_file, make_simple_graph, …)
  - Mock contexts (DummyCtx, ExtractionContext, …)
  - Metamodel factory helpers (make_metamodel_classes_props, …)
  - pytest fixtures (ex, ctx, minimal_graph, clear_registry, …)
"""

import os
from contextlib import contextmanager
from tempfile import NamedTemporaryFile

import pytest
from rdflib import (
    DCTERMS,
    OWL,
    RDF,
    RDFS,
    SKOS,
    XSD,
    BNode,
    Graph,
    Literal,
    Namespace,
    URIRef,
)

import grafico.akg.parser.dump_metamodel_to_ogm_classes as dumper
from grafico.akg.parser.metamodels import (
    ClassInfo,
    InstanceInfo,
    Metamodel,
    OntologyInfo,
    PropertyInfo,
    TypeInfo,
)

# ===================
# TEST DATA CONSTANTS
# ===================

TURTLE_MIN = """
@prefix : <http://example.org/> .
:foo a :Bar .
"""

NTRIPLES_MIN = "<http://ex.org/foo> <http://ex.org/type> <http://ex.org/Bar> .\n"

RDFXML_MIN = """<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
         xmlns:ex="http://example.org/">
  <rdf:Description rdf:about="http://example.org/foo">
    <ex:type rdf:resource="http://example.org/Bar"/>
  </rdf:Description>
</rdf:RDF>
"""

JSONLD_MIN = """
{
  "@context": {"@vocab": "http://example.org/"},
  "@id": "foo",
  "@type": "Bar"
}
"""

TRIG_MIN = """
@prefix : <http://example.org/> .
:foo a :Bar .
"""

N3_MIN = """
@prefix : <http://example.org/> .
:foo a :Bar .
"""

# ========================
# NAMESPACES AND CONSTANTS
# ========================

# Test namespaces and constants used across tests
EX = Namespace("http://example.org/test#")
EX_BASE = "http://foo.org/ontology"
EXV = Namespace("http://example.org/vocab#")
EXINST = Namespace("http://example.org/inst#")


def EX_two(x):
    """Quick namespace helper."""
    return URIRef(f"http://example.org/{x}")


# =================
# UTILITY FUNCTIONS
# =================


@contextmanager
def temp_rdf_file(content, suffix):
    """
    Context manager for creating temporary RDF files with automatic cleanup.

    Args:
        content (str): The RDF content to write to the file
        suffix (str): File extension (e.g., '.ttl', '.rdf')

    Yields:
        str: Path to the temporary file
    """
    with NamedTemporaryFile("w+", suffix=suffix, delete=False) as tmp:
        tmp.write(content)
        tmp.flush()
        path = tmp.name
    try:
        yield path
    finally:
        if os.path.exists(path):
            os.remove(path)


# ============
# MOCK CLASSES
# ============


class DummyCtx:
    """Mock context for tests that need IRI to name mappings."""

    def __init__(self, cls_map=None, prop_map=None, inst_map=None):
        self.iri2name_cls = cls_map or {}
        self.iri2name_prop = prop_map or {}
        self.iri2name_inst = inst_map or {}
        self.used_names = set()


class ExtractionContext:
    """Mock extraction context for name mapping tests."""

    def __init__(self):
        self.iri2name_inst = {}
        self.iri2name_prop = {}
        self.iri2name_cls = {}


class MockCtx:
    """Alternative mock context with specific mappings."""

    def __init__(self, iri2name_prop=None, iri2name_cls=None):
        self.iri2name_prop = iri2name_prop or {}
        self.iri2name_cls = iri2name_cls or {}


# ========================
# CONTEXT HELPER FUNCTIONS
# ========================


def make_ctx(prop_map=None, cls_map=None):
    """Helper for consistent prop/class mapping in test outputs."""
    ctx = ExtractionContext()
    ctx.iri2name_prop = prop_map or {}
    ctx.iri2name_cls = cls_map or {}
    return ctx


def make_ctx_two(props=None, clss=None):
    """Alternative context maker."""
    return MockCtx(iri2name_prop=props or {}, iri2name_cls=clss or {})


def add_class(ctx, iri, py_name):
    """Add class mapping to context."""
    ctx.iri2name_cls[str(iri)] = py_name


def add_property(ctx, iri, py_name):
    """Add property mapping to context."""
    ctx.iri2name_prop[str(iri)] = py_name


def add_instance(ctx, iri, py_name):
    """Add instance mapping to context."""
    ctx.iri2name_inst[str(iri)] = py_name


# Aliases for consistency (these duplicate the above functions)
add_property_to_ctx = add_property
add_class_to_ctx = add_class
add_instance_to_ctx = add_instance


# ========================
# RDF CONSTRUCTION HELPERS
# ========================


def make_min_inclusive_facet(graph, min_val):
    """Create a minInclusive facet node."""
    facet = BNode()
    graph.add((facet, XSD.minInclusive, Literal(min_val)))
    return facet


def make_pattern_facet(graph, pattern):
    """Create a pattern facet node."""
    facet = BNode()
    graph.add((facet, XSD.pattern, Literal(pattern)))
    return facet


def make_enum_list(graph, values):
    """Create an RDF list of enumeration values."""
    if not values:
        return RDF.nil

    head = BNode()
    current = head
    for i, val in enumerate(values):
        next_node = BNode() if i < len(values) - 1 else RDF.nil
        graph.add((current, RDF.first, Literal(val)))
        graph.add((current, RDF.rest, next_node))
        current = next_node
    return head


# =======================
# GRAPH FACTORY FUNCTIONS
# =======================


def make_simple_graph():
    """Create a simple class hierarchy: A -> B -> C."""
    g = Graph()
    g.add((EX_two("A"), RDFS.subClassOf, EX_two("B")))
    g.add((EX_two("B"), RDFS.subClassOf, EX_two("C")))
    return g


def make_cycle_graph():
    """Create a cyclic class hierarchy."""
    g = Graph()
    g.add((EX_two("X"), RDFS.subClassOf, EX_two("Y")))
    g.add((EX_two("Y"), RDFS.subClassOf, EX_two("Z")))
    g.add((EX_two("Z"), RDFS.subClassOf, EX_two("X")))  # cycle
    return g


def make_branching_graph():
    """Create a branching class hierarchy."""
    g = Graph()
    g.add((EX_two("A"), RDFS.subClassOf, EX_two("B")))
    g.add((EX_two("A"), RDFS.subClassOf, EX_two("C")))
    g.add((EX_two("B"), RDFS.subClassOf, EX_two("D")))
    g.add((EX_two("C"), RDFS.subClassOf, EX_two("D")))
    return g


def make_blanknode_graph():
    """Create a graph with blank node in hierarchy."""
    g = Graph()
    bn = BNode()
    g.add((EX_two("A"), RDFS.subClassOf, bn))
    g.add((bn, RDFS.subClassOf, EX_two("B")))
    return g


def make_property_graph():
    """Create a simple property hierarchy."""
    g = Graph()
    g.add((EX_two("p"), RDFS.subPropertyOf, EX_two("q")))
    g.add((EX_two("q"), RDFS.subPropertyOf, EX_two("r")))
    return g


def make_property_cycle_graph():
    """Create a cyclic property hierarchy."""
    g = Graph()
    g.add((EX_two("p"), RDFS.subPropertyOf, EX_two("q")))
    g.add((EX_two("q"), RDFS.subPropertyOf, EX_two("p")))
    return g


def make_property_branching_graph():
    """Create a branching property hierarchy."""
    g = Graph()
    g.add((EX_two("p1"), RDFS.subPropertyOf, EX_two("p3")))
    g.add((EX_two("p2"), RDFS.subPropertyOf, EX_two("p3")))
    g.add((EX_two("p3"), RDFS.subPropertyOf, EX_two("p4")))
    return g


def make_property_hierarchy_graph(ex):
    """Create property hierarchy for characteristic testing."""
    g = Graph()
    # Directly typed
    g.add((ex.direct_func, RDF.type, OWL.FunctionalProperty))
    # Inherited via superproperty
    g.add((ex.inherit_func, RDFS.subPropertyOf, ex.direct_func))
    # Not typed at all
    g.add((ex.untyped, RDFS.subPropertyOf, ex.direct_func))
    return g


# =================
# METAMODEL HELPERS
# =================


def make_prop_info(datatype=True):
    """
    Build a minimal PropertyInfo with one range of either a datatype or a class.
    """
    rng = TypeInfo(name="str" if datatype else "OtherClass", is_datatype=datatype)
    return PropertyInfo(
        name="p",
        iri="iri",
        sub_property_of=[],
        is_defined_by="iri",
        is_object_property=not datatype,
        is_datatype_property=datatype,
        domains=[],
        ranges=[rng],
        labels=[],
        comments=[],
    )


# ===========================
# METAMODEL FACTORY FUNCTIONS
# ===========================


def make_metamodel_classes_props():
    m = Metamodel()
    # OntologyInfo requires python_name, namespace, namespace_iri
    ont = OntologyInfo(python_name="ex", namespace="ex", namespace_iri="http://ex/")
    m.ontologies[ont.namespace_iri] = ont
    # Classes: X<-Y<-Z
    clsX = ClassInfo(
        name="X",
        iri="http://ex/X",
        superclasses=[],
        is_defined_by=ont.namespace_iri,
    )
    clsY = ClassInfo(
        name="Y",
        iri="http://ex/Y",
        superclasses=["X"],
        is_defined_by=ont.namespace_iri,
    )
    clsZ = ClassInfo(
        name="Z",
        iri="http://ex/Z",
        superclasses=["Y"],
        is_defined_by=ont.namespace_iri,
    )
    m.classes.update({c.name: c for c in (clsX, clsY, clsZ)})
    # Properties: p1<-p2, p3 unconstrained. Provide classification flags
    p1 = PropertyInfo(
        name="p1",
        iri="http://ex/p1",
        sub_property_of=[],
        is_defined_by=ont.namespace_iri,
        is_object_property=True,
        is_datatype_property=False,
    )
    p2 = PropertyInfo(
        name="p2",
        iri="http://ex/p2",
        sub_property_of=["p1"],
        is_defined_by=ont.namespace_iri,
        is_object_property=True,
        is_datatype_property=False,
    )
    p3 = PropertyInfo(
        name="p3",
        iri="http://ex/p3",
        sub_property_of=[],
        is_defined_by=ont.namespace_iri,
        is_object_property=True,
        is_datatype_property=False,
    )
    m.properties.update({p.name: p for p in (p1, p2, p3)})
    return m, ont


def make_metamodel_instances():
    m = Metamodel()
    # Add ontology for 'ns'
    ont = OntologyInfo(python_name="ns", namespace="ns", namespace_iri="ns")
    m.ontologies[ont.namespace_iri] = ont
    # Classes
    m.classes["C"] = ClassInfo(
        name="C", iri="http://ex/C", superclasses=[], is_defined_by="ns"
    )
    # Instances
    inst1 = InstanceInfo(name="i1", iri="http://ex/i1", types=["C"], property_values={})
    inst2 = InstanceInfo(name="i2", iri="http://ex/i2", types=["C"], property_values={})
    m.instances.update({"i1": inst1, "i2": inst2})
    # Object property mapping
    prop_obj = PropertyInfo(
        name="pObj",
        iri="http://ex/pObj",
        sub_property_of=[],
        is_defined_by="ns",
        is_object_property=True,
        is_datatype_property=False,
    )
    m.properties["pObj"] = prop_obj
    inst1.property_values["pObj"] = ["i2"]
    return m


def make_simple_metamodel():
    m = Metamodel()
    ont = OntologyInfo(python_name="ns", namespace="ns", namespace_iri="ns")
    m.ontologies[ont.namespace_iri] = ont
    return m, ont


def make_basic_metamodel():
    m = Metamodel()
    ont = OntologyInfo(python_name="ns", namespace="ns", namespace_iri="ns")
    m.ontologies[ont.namespace_iri] = ont
    return m


def make_basic_metamodel_with_ontologies():
    m = Metamodel()
    ont1 = OntologyInfo(python_name="o1", namespace="o1", namespace_iri="iri1")
    ont2 = OntologyInfo(python_name="o2", namespace="o2", namespace_iri="iri2")
    m.ontologies = {"iri1": ont1, "iri2": ont2}
    return m, ont1, ont2


def make_metamodel_for_post_process():
    m = Metamodel()
    # two ontologies
    ont1 = OntologyInfo(python_name="o1", namespace="o1", namespace_iri="iri1")
    ont2 = OntologyInfo(python_name="o2", namespace="o2", namespace_iri="iri2")
    m.ontologies = {"iri1": ont1, "iri2": ont2}
    # classes: X in iri1
    clsX = ClassInfo(name="X", iri="http://x", superclasses=[], is_defined_by="iri1")
    m.classes["X"] = clsX
    # define properties p and q in iri1
    p = PropertyInfo(
        name="p",
        iri="http://p",
        sub_property_of=[],
        is_defined_by="iri1",
        is_object_property=True,
        is_datatype_property=False,
    )
    q = PropertyInfo(
        name="q",
        iri="http://q",
        sub_property_of=[],
        is_defined_by="iri1",
        is_object_property=True,
        is_datatype_property=False,
    )
    m.properties["p"] = p
    m.properties["q"] = q
    # instances: i1 valid of X, with no properties
    i1 = InstanceInfo(name="i1", iri="http://i1", types=["X"], property_values={})
    # i2 invalid type
    i2 = InstanceInfo(
        name="i2", iri="http://i2", types=["Y"], property_values={"p": ["v"]}
    )
    # i3 uses q (should be inferred to class and kept)
    i3 = InstanceInfo(
        name="i3",
        iri="http://i3",
        types=["X"],
        property_values={"q": ["v3"], "z": ["v4"]},
    )
    m.instances = {"i1": i1, "i2": i2, "i3": i3}
    return m


# =======================
# PYTEST FIXTURES - BASIC
# =======================


@pytest.fixture
def ex():
    """Example namespace fixture."""
    return Namespace("http://example.org/")


@pytest.fixture
def sample_ns():
    """Sample namespace fixture."""
    return Namespace("http://example.org/")


# ==========================
# PYTEST FIXTURES - CONTEXTS
# ==========================


@pytest.fixture
def ctx():
    """Basic context fixture."""
    return DummyCtx()


@pytest.fixture
def minimal_ctx():
    """Minimal context fixture."""
    return DummyCtx()


@pytest.fixture
def minimal_ctx_two():
    """Alternative minimal context fixture."""
    return ExtractionContext()


@pytest.fixture
def context():
    """Context with predefined mappings."""
    ctx = DummyCtx()
    ctx.iri2name_cls = {str(EX.Type1): "MyType", str(EX.Type2): "AltType"}
    ctx.iri2name_prop = {str(EX.p1): "foo", str(EX.p2): "bar"}
    return ctx


@pytest.fixture
def context_and_ont():
    """Provide a minimal ExtractionContext and ontology mapping."""
    ctx = DummyCtx()
    known_ontologies = {}
    return ctx, known_ontologies


@pytest.fixture
def known_ontologies():
    """Empty ontologies dict fixture."""
    return {}


@pytest.fixture
def known_classes():
    """Empty classes dict fixture."""
    return {}


# ========================
# PYTEST FIXTURES - GRAPHS
# ========================


@pytest.fixture
def minimal_graph():
    """Empty graph fixture."""
    return Graph()


@pytest.fixture
def basic_graph():
    """Basic graph with common namespaces."""
    g = Graph()
    g.bind("ex", EX)
    return g


@pytest.fixture
def graph_with_ns():
    """Graph with bound namespaces."""
    g = Graph()
    g.bind("ex", Namespace("http://example.org/"))
    g.bind("foo", Namespace("http://foo.org/ns#"))
    return g


@pytest.fixture
def graph_with_ontology_imports():
    """Graph with ontology import statements."""
    g = Graph()
    g.bind("ex", EX)

    # Two ontologies, with and without imports
    onto1 = URIRef("http://example.org/onto1")
    onto2 = URIRef("http://example.org/onto2")
    g.add((onto1, RDF.type, OWL.Ontology))
    g.add((onto2, RDF.type, OWL.Ontology))
    g.add((onto1, OWL.imports, URIRef("http://imported.org/other1")))
    g.add((onto1, OWL.imports, URIRef("http://imported.org/other2")))
    # Duplicate import for testing deduplication
    g.add((onto1, OWL.imports, URIRef("http://imported.org/other1")))
    # No imports for onto2
    # Add an edge-case: import as a BNode
    bnode_import = BNode()
    g.add((onto2, OWL.imports, bnode_import))
    return g


@pytest.fixture
def ontology_graph():
    """Graph with ontology metadata."""
    g = Graph()
    ont = URIRef(EX_BASE)
    g.add((ont, RDF.type, OWL.Ontology))
    g.add((ont, DCTERMS.title, Literal("Foo Ontology", lang="en")))
    g.add((ont, DCTERMS.title, Literal("Ontologie Foo", lang="fr")))
    g.add((ont, DCTERMS.creator, Literal("Alice, Bob")))
    g.add((ont, DCTERMS.identifier, Literal("ID1234")))
    g.add((ont, DCTERMS.description, Literal("Description EN", lang="en")))
    g.add((ont, DCTERMS.description, Literal("Description FR", lang="fr")))
    return g


@pytest.fixture
def full_anno_graph(sample_ns):
    """Graph with comprehensive annotation examples."""
    g = Graph()
    node = sample_ns["MyResource"]

    # RDFS annotations
    g.add((node, RDFS.label, Literal("Label EN", lang="en")))
    g.add((node, RDFS.label, Literal("Label FR", lang="fr")))
    g.add((node, RDFS.comment, Literal("A comment.")))
    g.add((node, RDFS.seeAlso, URIRef("http://see.also/thing")))
    g.add((node, RDFS.isDefinedBy, URIRef("http://is.defined.by/ontology")))

    # OWL annotations
    g.add((node, OWL.versionInfo, Literal("1.0.2")))
    g.add((node, OWL.priorVersion, Literal("1.0.1")))
    g.add((node, OWL.backwardCompatibleWith, sample_ns["Older"]))
    g.add((node, OWL.incompatibleWith, sample_ns["Incomp"]))
    g.add((node, OWL.deprecated, Literal(True)))

    # SKOS annotations
    g.add((node, SKOS.prefLabel, Literal("Preferred", lang="en")))
    g.add((node, SKOS.altLabel, Literal("AltLabel1")))
    g.add((node, SKOS.altLabel, Literal("AltLabel2")))
    g.add((node, SKOS.definition, Literal("A SKOS definition.")))

    # Dublin Core annotations
    g.add((node, DCTERMS.title, Literal("The Title")))
    g.add((node, DCTERMS.description, Literal("The description.")))
    g.add((node, DCTERMS.creator, Literal("Alice")))
    g.add((node, DCTERMS.creator, Literal("Bob")))
    g.add((node, DCTERMS.contributor, Literal("Carol")))

    return g, node


@pytest.fixture
def node_with_custom_annos(sample_ns):
    """Graph with custom annotation properties."""
    g = Graph()
    node = sample_ns["Res"]
    g.add((node, URIRef("http://example.org/custom"), Literal("custom-val")))
    g.add((node, URIRef("http://example.org/other"), Literal(123)))
    # Add a standard annotation (should be ignored)
    g.add((node, RDFS.label, Literal("lbl")))
    return g, node


@pytest.fixture(autouse=True)
def clear_registry():
    # ensure PROPERTY_LISTNESS_REGISTRY is fresh each test
    dumper.PROPERTY_LISTNESS_REGISTRY.clear()
    yield
    dumper.PROPERTY_LISTNESS_REGISTRY.clear()
