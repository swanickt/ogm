import pytest
from .conftest import (
    JSONLD_MIN,
    N3_MIN,
    NTRIPLES_MIN,
    RDFXML_MIN,
    TRIG_MIN,
    TURTLE_MIN,
    temp_rdf_file,
)
from rdflib import Graph

from grafico.akg.parser.load_ontology import load_ontology_graph


# Parametrize file types/extensions/contents/expected format
@pytest.mark.parametrize(
    "ext,content,expected_format",
    [
        (".ttl", TURTLE_MIN, "turtle"),
        (".nt", NTRIPLES_MIN, "nt"),
        (".rdf", RDFXML_MIN, "xml"),
        (".owl", RDFXML_MIN, "xml"),
        (".jsonld", JSONLD_MIN, "json-ld"),
        (".trig", TRIG_MIN, "trig"),
        (".n3", N3_MIN, "n3"),
    ],
)
def test_load_success_auto(ext, content, expected_format):
    """Test that ontology files can be loaded successfully with auto-detection."""
    with temp_rdf_file(content, ext) as path:
        g = load_ontology_graph(path)
        assert isinstance(g, Graph)
        # Test that we parsed at least one triple (for minimal files)
        assert len(g) > 0


def test_file_not_found():
    """Test that FileNotFoundError is raised for non-existent files."""
    with pytest.raises(FileNotFoundError):
        load_ontology_graph("nonexistent.ttl")


def test_extension_not_supported():
    """Test that ValueError is raised for unsupported file extensions."""
    with temp_rdf_file(TURTLE_MIN, ".xyz") as path:
        with pytest.raises(ValueError) as e:
            load_ontology_graph(path)
        assert "Could not auto-detect" in str(e.value)


def test_parse_error_invalid_rdf():
    """Test that RuntimeError is raised for invalid RDF content."""
    with temp_rdf_file("this is not turtle", ".ttl") as path:
        with pytest.raises(RuntimeError) as e:
            load_ontology_graph(path)
        assert "Failed to parse ontology file" in str(e.value)


def test_explicit_format_override_works():
    """Test that explicit format parameter works even with unsupported extensions."""
    with temp_rdf_file(TURTLE_MIN, ".xyz") as path:
        g = load_ontology_graph(path, rdf_format="turtle")
        assert isinstance(g, Graph)
        assert len(g) > 0


def test_explicit_format_override_bad_format():
    """Test that RuntimeError is raised for invalid explicit formats."""
    with temp_rdf_file(TURTLE_MIN, ".ttl") as path:
        with pytest.raises(RuntimeError) as e:
            load_ontology_graph(path, rdf_format="not-a-format")
        assert "Failed to parse ontology file" in str(e.value)


def test_uppercase_extensions_work():
    """Test that uppercase file extensions are handled correctly."""
    with temp_rdf_file(TURTLE_MIN, ".TTL") as path:
        g = load_ontology_graph(path)
        assert isinstance(g, Graph)
        assert len(g) > 0


def test_multiple_triples_loaded():
    """Test that files with multiple triples are loaded correctly."""
    data = TURTLE_MIN + "\n:bar a :Baz ."
    with temp_rdf_file(data, ".ttl") as path:
        g = load_ontology_graph(path)
        assert len(g) == 2


def test_load_ontology_graph_unsupported(tmp_path):
    f = tmp_path / "data.foo"
    f.write_text("irrelevant")
    with pytest.raises(ValueError):
        load_ontology_graph(str(f))
