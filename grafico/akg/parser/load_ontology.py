"""
Ontology Loader
===============
Utility for loading OWL/RDF ontology files into rdflib Graph objects.
Supports auto-detection of common RDF serialization formats based on file extension.
Raises exceptions for missing files and parsing errors.
"""

from pathlib import Path
from typing import Optional

from rdflib import Graph


def load_ontology_graph(file_path: str, rdf_format: Optional[str] = None) -> Graph:
    """
    Loads an OWL/RDF ontology from a file into an rdflib Graph.

    Args:
        file_path (str): Path to the ontology file
        rdf_format (str, optional): RDFLib format string, e.g. 'turtle', 'xml', 'n3', 'nt', 'json-ld', etc.
                                    If None, will try to auto-detect from file extension.

    Returns:
        rdflib.Graph: The parsed RDF graph

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If no RDF format could be inferred and none was provided.
        RuntimeError: If rdflib fails to parse the file.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Ontology file not found: {file_path}")

    if rdf_format is None:
        suffix = path.suffix.lower()
        rdf_format = {
            ".ttl": "turtle",
            ".rdf": "xml",
            ".owl": "xml",
            ".n3": "n3",
            ".nt": "nt",
            ".jsonld": "json-ld",
            ".trig": "trig",
            ".xml": "xml",
        }.get(suffix)
        if rdf_format is None:
            raise ValueError(
                f"Could not auto-detect RDF format for file '{file_path}'. Please specify rdf_format explicitly."
            )

    g = Graph()
    try:
        g.parse(file_path, format=rdf_format)
        return g
    except Exception as e:
        raise RuntimeError(f"Failed to parse ontology file '{file_path}': {e}")
